//! Reach rain parameters, per-view motion and GPU draw.

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;

use blam_sim::effects::rain_reach::{RainDefinition, ReachWeather};
use blam_sim::effects::weather_particle_systems::WeatherOcclusion;
use blam_sim::render::camera_fx_settings::ExposureStops;
use blam_sim::render::render_view::{View, view_frame_of};
use blam_sim::render_methods::render_method_forms::{BitmapUse, DefaultImage};
use blam_sim::scenario::scenario_constants::BspIndex;
use blam_sim::scenario::scenario_zone_state::LoadedLevel;
use blam_sim::sky_atm::atmosphere::setting_weights;
use blam_sim::tag_files::Tags;
use blam_shade::interface::TextureKind;
use blam_tags::TagStruct;
use blam_tags::game::GameId;
use blam_tags::math::real_math::length;
use blam_tags_definitions::runtime::TagReference;

use crate::cache::texture_cache::{CachedTexture, TextureKey, TextureLevels, TextureShape};
use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::rasterizer::rasterizer::Gpu;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_textures::{GpuTexture, create_texture};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::ReachSlot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, ViewContext};
use crate::render::render_layer_filter::Layer;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{FrameHook, HookContext, Read, StageDesc, TargetDesc, TargetRef, TargetSet};
use crate::render::render_structure::InstanceOrigin;
use crate::render::views::game_views::{ReachGame, ReachView, ReachViewState};
use crate::render_methods::engine_rows::Wetness;
use crate::render_methods::render_method_submit::MaterialTexture;

use super::weather::{ShelterMap, WeatherDraw, WetnessEase};

const OCCLUSION_SIZE_SCALE: f32 = 2.03;
const DROP_COUNT: u32 = 16_384;
const SPLASH_COUNT: u32 = 512;
const SHELTER_SIDE: u32 = WeatherOcclusion::RESOLUTION;
const SHELTER_TARGET: TargetRef = TargetRef::Frame(TargetId::RainShelter);
const SHELTER_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// `s_rain_parameters` (296 bytes; X `reset` `0x827947B8`, `accum`
/// `0x82794870`, M `accum` `0x140800740`): every definition's values summed
/// at its weight × rain amount, the handles taken from the strongest.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RainParameters {
    pub normalized: bool,
    /// +4: the rain amount, the drops' and the occlusion map's gate.
    pub amount: f32,
    /// +8: the weight accumulated.
    pub weight: f32,
    pub effect: Option<TagReference>,
    pub screen_effect: Option<TagReference>,
    pub screen_effect_secondary: Option<TagReference>,
    pub screen_effect_weight: f32,
    pub screen_effect_weight_secondary: f32,
    pub camera_fx: Option<TagReference>,
    pub alpha_blend: bool,
    pub disable_collision: bool,
    pub drop_texture: Option<TagReference>,
    pub splash_texture: Option<TagReference>,
    /// +52: the drop cube's size (after [`Self::sum`], divided by the amount).
    pub density: f32,
    /// +56: the blended direction.
    pub direction: [f32; 3],
    pub fall_speed: f32,
    pub size: f32,
    pub max_vertical_motion: f32,
    pub max_aspect: f32,
    pub min_aspect: f32,
    /// +88: tint × intensity.
    pub tint: [f32; 3],
    pub alpha_scale: f32,
    pub drop_near_fade: f32,
    pub collision_range: f32,
    pub splash_size: f32,
    pub splash_height: f32,
    pub splash_lifetime: f32,
    pub splash_near_fade: f32,
    /// +128: splash tint × splash intensity.
    pub splash_tint: [f32; 3],
    pub splash_alpha: f32,
    pub ripple_max_size: f32,
    pub ripple_initial_size: f32,
    pub ripple_lifetime: f32,
    pub ripple_intensity: f32,
    pub sheet_texture: Option<TagReference>,
    pub sheet_speed: f32,
    pub sheet_intervals: f32,
    pub sheet_min_distance: f32,
    pub sheet_intensity: f32,
    pub sheet_tile_scale: f32,
    pub sheet_parallax: f32,
    pub sheet_depth_fade: f32,
    pub sort_distance: f32,
    pub sort_layer: f32,
    pub light_volume_texture: Option<TagReference>,
    pub light_volume_intensity: f32,
    pub light_volume_texture_scale: f32,
    pub particle_intensity: f32,
    pub farthest_particle_distance: f32,
    pub closest_sheet_distance: f32,
    pub drop_length_compensation: f32,
    pub wetness_fade_in: f32,
    pub wetness_fade_out: f32,
    /// +276..284: accumulated as `1 − dim`, normalized back to the dim.
    pub dim_point_light: f32,
    pub dim_imposters: f32,
    pub dim_decorators: f32,
    /// +288: the strongest weighted amount so far.
    pub strongest: f32,
    /// +292: the weighted amounts' sum.
    pub amount_weight: f32,
    /// `normalize`'s occlusion square size (X `0x8520F124`, M `0x142056C58`).
    pub occlusion_size: f32,
}

#[derive(Default)]
pub(super) struct ReachRainState {
    wetness: WetnessEase,
    motion: RainMotion,
}

#[derive(Default)]
struct RainMotion {
    time: Option<f64>,
    inverse_side: Option<f32>,
    offset: [f32; 3],
    stretch_dt: f32,
}

impl RainMotion {
    fn advance(&mut self, view: &View, time: f64, side: f32, velocity: [f32; 3]) -> ([f32; 3], [f32; 3], f32) {
        let dt = match self.time.replace(time) {
            None => 1.0 / 60.0,
            Some(previous) if time >= previous => (time - previous) as f32,
            Some(_) => {
                self.inverse_side = None;
                self.offset = [0.0; 3];
                1.0 / 60.0
            }
        };
        let inverse = side.recip();
        if dt > 0.0 {
            self.stretch_dt = dt;
        }
        let change = inverse - self.inverse_side.replace(inverse).unwrap_or(1.0);
        for axis in 0..3 {
            // MCC 0x140B6A240 rescales the virtual offset around the view
            // when the cube changes size, then integrates in cube units.
            let anchor = view.position[axis] + view.forward[axis] * 0.15;
            self.offset[axis] = wrap(self.offset[axis] + anchor * change + velocity[axis] * dt * inverse);
        }
        let center = std::array::from_fn(|axis| view.position[axis] + view.forward[axis] * side * 0.45);
        let offset = std::array::from_fn(|axis| wrap(self.offset[axis] - center[axis] * inverse));
        (center, offset, dt)
    }

    fn pause(&mut self, time: f64) {
        if self.time.is_some_and(|previous| time < previous) {
            *self = Self::default();
        }
        self.time = Some(time);
    }
}

fn wrap(value: f32) -> f32 {
    value - value.floor()
}

pub struct ReachRain {
    level: LoadedLevel,
    rows: Vec<Option<Arc<ReachWeather>>>,
    textures: Vec<Option<RainImages>>,
    noise: Option<RainImage>,
    splash_ripples: Option<RainImage>,
    ripples: Option<MaterialTexture>,
    ripple_settings: [f32; 2],
    surface: Arc<SurfaceWetness>,
    blockers: Arc<[[f32; 3]]>,
}

/// Baked shelter from the scenario lightmap, indexed by authored BSP and piece.
/// The camera-relative shelter depth is used by the drop and splash passes.
#[derive(Debug, Default)]
pub struct SurfaceWetness {
    pub(crate) bsps: Box<[Option<BspWetness>]>,
}

#[derive(Debug)]
pub(crate) struct BspWetness {
    pub(crate) atlas: Option<WetnessAtlas>,
    pub(crate) clusters: Box<[Option<u32>]>,
    pub(crate) instances: Box<[Option<PieceWetness>]>,
}

#[derive(Debug)]
pub(crate) struct WetnessAtlas {
    pub(crate) texture: MaterialTexture,
    pub(crate) width: u32,
    pub(crate) height: u32,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum PieceWetness {
    Vertices(u32),
    Probe(f32),
}

impl SurfaceWetness {
    fn load(cx: &LoadCx<'_>, level: &LoadedLevel) -> Result<Self, LoadError> {
        let Some(lightmap) = level.scenario.settings.lightmap.as_ref().and_then(|tag| cx.tags.noted(cx.tags.tag(tag))) else {
            return Ok(Self::default());
        };
        let textures = &cx.materials()?.textures;
        // MCC 0x140649E20 selects the `wetn` reference by BSP number.
        let rows = lightmap.root().elements("lightmap BSP references");
        let selected: Vec<_> = rows.iter().enumerate().collect();
        let bsps = cx.map(&selected, |&(index, row)| {
            if BspIndex::try_from(index).ok().and_then(|bsp| level.bsp(bsp)).is_none() {
                return Ok(None);
            }
            let Some(tag) = row.reference("wetness bsp reference").and_then(|tag| cx.tags.noted(cx.tags.tag(tag))) else {
                return Ok(None);
            };
            let root = tag.root();
            let atlas = reference(&root, "wetness pervertrex texture reference").and_then(|tag| {
                let [width, height] = textures.size(cx.tags, &tag, 0)?;
                if width == 0 || height == 0 {
                    return None;
                }
                let key = cx.tags.noted(cx.tags.key(&tag))?;
                let texture = textures.get(cx.tags, &BitmapUse::Tag(key.clone()), 0, TextureKind::D2, SamplerState::point_clamp())?;
                (texture.key.tag() == Some(&key)).then_some(WetnessAtlas { texture, width, height })
            });
            let probes = root.field("wetness in bytes").and_then(|field| field.as_block());
            let offset = |row: &TagStruct<'_>| u32::try_from(row.int_or("cluster offset", -1)).ok();
            let clusters = root.elements("cluster_offset").iter().map(offset).collect();
            let instances = root.elements("instance_offset").iter().map(|row| {
                let at = offset(row)?;
                // MCC 0x140B67A70 uses the byte index for single-probe
                // instances and the packed vertex index for other instances.
                if row.int("single probe") == 0 {
                    return Some(PieceWetness::Vertices(at));
                }
                let probe = probes.as_ref()?.element(at as usize)?;
                Some(PieceWetness::Probe(probe.int("bytes") as f32 / 127.0))
            }).collect();
            Ok(Some(BspWetness { atlas, clusters, instances }))
        })?;
        Ok(Self { bsps: bsps.into_boxed_slice() })
    }

    fn bsp(&self, bsp: BspIndex) -> Option<&BspWetness> {
        self.bsps.get(usize::from(bsp))?.as_ref()
    }

    pub(crate) fn piece(&self, origin: InstanceOrigin) -> Option<(PieceWetness, Option<&WetnessAtlas>)> {
        match origin {
            InstanceOrigin::Cluster { bsp, cluster } => {
                let bsp = self.bsp(bsp)?;
                let offset = (*bsp.clusters.get(usize::from(cluster))?)?;
                Some((PieceWetness::Vertices(offset), bsp.atlas.as_ref()))
            }
            InstanceOrigin::Instance { bsp, index } => {
                let bsp = self.bsp(bsp)?;
                let piece = (*bsp.instances.get(usize::from(index))?)?;
                Some((piece, bsp.atlas.as_ref()))
            }
            InstanceOrigin::Layer { .. } => None,
        }
    }
}

impl WetnessAtlas {
    /// MCC 0x140B69910 and `wetness.hlsl_include`: four vertices per
    /// texel; y indexes a vertex, not a texel.
    pub(crate) fn row(&self, offset: u32) -> Option<[f32; 4]> {
        let capacity = 4 * u64::from(self.width) * u64::from(self.height);
        (u64::from(offset) < capacity).then_some([self.width as f32, offset as f32, 0.0, 1.0])
    }
}

#[derive(Clone)]
struct RainImages {
    drop: Option<RainImage>,
    splash: Option<RainImage>,
}

#[derive(Clone)]
struct RainImage {
    key: TextureKey,
    kind: TextureKind,
    pixels: Arc<TextureLevels>,
}

impl std::fmt::Debug for RainImage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&self.key, f)
    }
}

fn read_image(cx: &LoadCx<'_>, reference: Option<&TagReference>) -> Result<Option<RainImage>, LoadError> {
    let Some(reference) = reference else { return Ok(None) };
    let texture = cx.materials()?.textures.bitmap(cx.tags, Some(reference), DefaultImage::White, TextureKind::D2, SamplerState::LINEAR_CLAMP);
    Ok(read_pixels(cx, reference, texture, TextureKind::D2))
}

fn read_pixels(cx: &LoadCx<'_>, reference: &TagReference, texture: MaterialTexture, kind: TextureKind) -> Option<RainImage> {
    match texture.source.load() {
        // TextureTable shares the flat backing of a one-slice array.
        // Keep the binding dimension separate from the uploaded shape.
        Ok(pixels) if pixels.shape == TextureShape::of(kind)
            || (kind == TextureKind::D2Array && pixels.shape == TextureShape::D2 && pixels.layers == 1) =>
        {
            Some(RainImage { key: texture.key, kind, pixels: Arc::new(pixels) })
        }
        Ok(_) => {
            cx.note(format!("{}: rain needs a {kind:?} texture view", reference.path));
            None
        }
        Err(error) => {
            cx.note(format!("{}: {error:?}", reference.path));
            None
        }
    }
}

fn reference(root: &TagStruct<'_>, field: &str) -> Option<TagReference> {
    let at = root.reference(field)?;
    Some(TagReference { group: Some(at.group), path: at.name.to_owned() })
}

fn load_blockers(tags: &Tags, level: &LoadedLevel) -> Arc<[[f32; 3]]> {
    use blam_tags::geometry::{CompressionBounds, read_compression_bounds_at};
    use blam_tags::render_model::{IndexFormatPolicy, extract_render_geometry_meshes_at_with};

    let mut vertices = Vec::new();
    for row in &level.scenario.settings.structure_designs {
        if row.tag.path.is_empty() {
            continue;
        }
        let Some(design) = tags.noted(tags.tag(&row.tag)) else { continue };
        let root = design.root();
        let blockers: Vec<_> = root.elements("instanced geometry instances").into_iter()
            .filter(|row| row.has_flag("flags", "rain blocker"))
            .collect();
        if blockers.is_empty() {
            continue;
        }
        let mut compression = HashMap::new();
        for blocker in &blockers {
            if let (Some(mesh), Some(index)) = (blocker.index("mesh_index"), blocker.index("compression_index")) {
                compression.entry(mesh).or_insert(index);
            }
        }
        let bounds = |mesh| compression.get(&mesh).map_or_else(CompressionBounds::identity, |&index| {
            let bounds = read_compression_bounds_at(&root, index);
            if bounds.pos_compressed || bounds.uv_compressed { bounds } else { CompressionBounds::identity() }
        });
        let meshes = match extract_render_geometry_meshes_at_with(&root, "render geometry", bounds, IndexFormatPolicy::ForceTriangleList) {
            Ok(meshes) => meshes,
            Err(error) => {
                tags.note(format!("rain blocker geometry: {error:?}"));
                continue;
            }
        };
        for blocker in blockers {
            let Some(mesh) = blocker.index("mesh_index").and_then(|index| meshes.get(index)) else { continue };
            let origin = blocker.read_point3d("position");
            let axes = ["forward", "left", "up"].map(|axis| blocker.read_vec3(axis));
            let scale = blocker.real_or("scale", 1.0);
            let parts = mesh.parts.iter().map(|part| {
                let start = part.index_start as usize;
                let end = start.saturating_add(part.index_count as usize).min(mesh.indices.len());
                start..end
            });
            let whole = mesh.parts.is_empty().then_some(0..mesh.indices.len());
            for range in whole.into_iter().chain(parts) {
                let Some(indices) = mesh.indices.get(range) else { continue };
                for triangle in indices.as_chunks::<3>().0 {
                    let [Some(a), Some(b), Some(c)] = triangle.map(|index| mesh.vertices.get(index as usize)) else { continue };
                    vertices.extend([a, b, c].map(|vertex| {
                        let position = vertex.position;
                        [
                            origin.x + scale * (axes[0].i * position.x + axes[1].i * position.y + axes[2].i * position.z),
                            origin.y + scale * (axes[0].j * position.x + axes[1].j * position.y + axes[2].j * position.z),
                            origin.z + scale * (axes[0].k * position.x + axes[1].k * position.y + axes[2].k * position.z),
                        ]
                    }));
                }
            }
        }
    }
    vertices.into()
}

impl LayerOutput for ReachRain {
    fn rebase(&mut self, _: SceneBase) {}
}

impl ReachRain {
    pub fn load(cx: &LoadCx<'_>, _: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        if cx.game != Some(GameId::HaloReach) {
            return Ok(None);
        }
        let Some(level) = cx.level else { return Ok(None) };
        let rows = cx.map(&level.scenario.acoustics.rain, |row| Ok(row.as_ref().and_then(|tag| cx.tags.noted(cx.tags.runtime::<ReachWeather>(tag, &())))))?;
        if !rows.iter().flatten().any(|rain| rain.definition.amount > 0.0) {
            return Ok(None);
        }
        let textures = cx.map(&rows, |row| {
            let Some(row) = row else { return Ok(None) };
            let rain = &row.definition;
            Ok(Some(RainImages { drop: read_image(cx, rain.drop_texture.as_ref())?, splash: read_image(cx, rain.splash_texture.as_ref())? }))
        })?;
        let globals = cx.tags.noted(cx.tags.tag(("globals", r"globals\globals")));
        let weather = globals.as_ref().and_then(|globals| globals.root().reference("weather globals"));
        let weather = weather.and_then(|tag| cx.tags.noted(cx.tags.tag(tag)));
        let noise = weather.as_ref().and_then(|tag| tag.root().descend("global textures[0]")).and_then(|row| reference(&row, "texture"));
        let noise = read_image(cx, noise.as_ref())?;
        let setting = weather.as_ref().and_then(|tag| tag.root().descend("rain ripple setting"));
        let ripple_texture = setting.as_ref().and_then(|row| reference(row, "rain ripple texture"));
        let ripple_settings = setting.as_ref().map_or([0.0; 2], |row| {
            [row.real("group period time"), row.real("reflection intensify")]
        });
        let mut splash_ripples = None;
        let mut ripples = None;
        if let Some(tag) = &ripple_texture {
            let textures = &cx.materials()?.textures;
            if let Some(key) = cx.tags.noted(cx.tags.key(tag)) {
                // MCC 0x140BAA250 binds the weather-global bitmap to
                // render_splash_ripples, whose DX11 slot is a 2D array.
                // The shipped flat bitmap supplies its single layer.
                let kind = TextureKind::D2Array;
                splash_ripples = textures.get(cx.tags, &BitmapUse::Tag(key.clone()), 0, kind, SamplerState::LINEAR_CLAMP)
                    .filter(|image| image.key.tag() == Some(&key))
                    .and_then(|image| read_pixels(cx, tag, image, kind));
            }
            if ripple_settings[0] > 0.0 {
                // MCC 0x140B69AF0 uses the same reference for the wetness
                // slot, but wetness.hlsl_include really samples a volume.
                ripples = Some(textures.bitmap(cx.tags, Some(tag), DefaultImage::Black, TextureKind::D3, SamplerState::LINEAR_CLAMP));
            }
        }
        let surface = Arc::new(SurfaceWetness::load(cx, level)?);
        let blockers = load_blockers(cx.tags, level);
        Ok(Some(Self { level: level.clone(), rows, textures, noise, splash_ripples, ripples, ripple_settings, surface, blockers }))
    }

    fn images(&self, rain: &RainParameters) -> Option<&RainImages> {
        self.rows.iter().zip(&self.textures).find_map(|(row, images)| {
            let definition = &row.as_ref()?.definition;
            (definition.drop_texture == rain.drop_texture && definition.splash_texture == rain.splash_texture).then_some(images.as_ref()).flatten()
        })
    }
}

impl FrameFeature<ReachGame> for ReachRain {
    fn view(&self, cx: &ViewContext<'_>, state: &mut ReachViewState, out: &mut ReachView) {
        let view = &cx.input.view;
        let cluster = cx.visible.and_then(|visible| visible.start);
        let weights = setting_weights(&self.level, view.position, cluster);
        let rain = RainParameters::sum(&self.rows, &weights.weather);
        let state = &mut state.light.rain.reach;
        let wetness = state.wetness.advance(cx.time, &rain);
        // MCC 0x140B69AF0: the two ripple channels unpack a signed normal;
        // the third varies with rain strength and the weather globals.
        let [period, reflect] = self.ripple_settings;
        let amplitude = (3.0 * reflect + 1.0) * rain.ripple_intensity * (5.0 * rain.amount).clamp(0.0, 1.0);
        let ripples = if wetness > 0.0001 { self.ripples.clone() } else { None };
        out.wetness = Wetness {
            amount: if wetness > 0.0001 { wetness } else { 0.0 },
            rows: [
                Wetness::NO_VERTEX_TEXTURE,
                [wetness, cx.time as f32, 0.0, rain.amount],
                if ripples.is_some() { [2.0 * amplitude, -amplitude, amplitude, period.recip()] } else { [0.0; 4] },
            ],
            ripples,
            surface: Some(Arc::clone(&self.surface)),
            dim_point_light: rain.dim_point_light,
            dim_imposters: rain.dim_imposters,
            dim_decorators: rain.dim_decorators,
        };
        if !rain.raining() || rain.density <= 0.0 || rain.size <= 0.0 || !cx.input.layers.shown(Layer::Weather) {
            state.motion.pause(cx.time);
            return;
        }

        let velocity = rain.velocity();
        let (center, offset, dt) = state.motion.advance(view, cx.time, rain.density, velocity);
        let mut motion = velocity.map(|component| component * state.motion.stretch_dt);
        if length(motion) < 0.01 {
            motion = view_frame_of(view).up.map(|component| -0.01 * component);
        }
        let exposure = ExposureStops { stops: cx.exposure.stops, ..Default::default() }.exposure()[0];
        let bounds = WeatherOcclusion::reach(view.position, rain.occlusion_size / OCCLUSION_SIZE_SCALE, 0.0).bounds;
        out.weather.rain = Some(WeatherDraw::Rain {
            count: DROP_COUNT,
            constants: [
                [center[0], center[1], center[2], rain.density],
                [offset[0], offset[1], offset[2], rain.amount],
                [motion[0], motion[1], motion[2], rain.size],
                [rain.tint[0] * exposure, rain.tint[1] * exposure, rain.tint[2] * exposure, rain.alpha_scale],
                [view.position[0], view.position[1], view.position[2], rain.drop_near_fade.max(0.0001)],
                [rain.max_aspect, rain.min_aspect, rain.collision_range, if rain.disable_collision { 0.0 } else { 1.0 }],
                [view.position[0], view.position[1], bounds.max[2], rain.occlusion_size.max(0.001)],
                [cx.time as f32, dt, 0.0, 0.0],
            ],
        });
        out.weather.shelter = Some(ShelterMap::Gpu(TargetId::RainShelter));
    }

    fn targets(&self, cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        if cx.game.reach().is_some_and(|view| view.weather.rain.is_some()) {
            out.push(TargetDesc::sized(TargetId::RainShelter, SHELTER_FORMAT, [SHELTER_SIDE; 2]));
        }
    }

    fn images(&self, cx: &FrameContext<'_>, visit: &mut dyn FnMut(MaterialTexture, TextureKind)) {
        for atlas in self.surface.bsps.iter().flatten().filter_map(|bsp| bsp.atlas.as_ref()) {
            visit(atlas.texture.clone(), TextureKind::D2);
        }
        if let Some(ripples) = cx.game.reach().and_then(|view| view.wetness.ripples.as_ref()) {
            visit(ripples.clone(), TextureKind::D3);
        }
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<ReachGame>) {
        let Some(WeatherDraw::Rain { constants, count }) = cx.game.reach().and_then(|view| view.weather.rain.as_ref()) else { return };
        let weights = setting_weights(&self.level, cx.input.view.position, cx.visible.start);
        let rain = RainParameters::sum(&self.rows, &weights.weather);
        let Some(images) = self.images(&rain) else { return };
        let shelter = ShelterPass { box_row: constants[6], blockers: self.blockers.clone() };
        out.push(ReachSlot::Transparents, StageDesc {
            targets: TargetSet { depth: Some(SHELTER_TARGET), ..TargetSet::default() },
            content: crate::render::render_stages::Content::Overwrite,
            ..StageDesc::hook(StageId::RainShelter, Arc::new(shelter))
        });
        if let (Some(image), Some(noise)) = (&images.drop, &self.noise) {
            out.push(ReachSlot::Splashes, StageDesc {
                targets: TargetSet { color: vec![TargetRef::Hdr], depth: Some(TargetRef::Depth), inputs: vec![] },
                reads: vec![(SHELTER_TARGET, Read::Sample), (TargetRef::Depth, Read::Sample)],
                depth_read_only: true,
                ..StageDesc::hook(StageId::Rain, Arc::new(DropPass { constants: *constants, count: *count, image: image.clone(), noise: noise.clone(), alpha_blend: rain.alpha_blend }))
            });
        }
        if let Some(image) = &images.splash
            && !rain.disable_collision && rain.splash_lifetime > 0.0
        {
            let splash = SplashPass::new(*constants, &rain, image.clone(), cx.exposure.stops);
            if rain.ripple_intensity > 0.0 && let Some(ripples) = &self.splash_ripples {
                out.push(ReachSlot::DecalsBump, splash.rings(ripples.clone()));
            }
            out.push(ReachSlot::Splashes, splash.stage());
        }
    }
}

#[derive(Debug)]
struct ShelterPass {
    box_row: [f32; 4],
    blockers: Arc<[[f32; 3]]>,
}

#[derive(Debug)]
struct DropPass {
    constants: [[f32; 4]; 8],
    count: u32,
    image: RainImage,
    noise: RainImage,
    alpha_blend: bool,
}

#[derive(Default)]
struct RainGpu {
    images: HashMap<TextureKey, Arc<CachedTexture>>,
    shelter: Option<wgpu::RenderPipeline>,
    shelter_blit: Option<wgpu::RenderPipeline>,
    covered: Option<CachedShelter>,
    blockers: Option<(Arc<[[f32; 3]]>, wgpu::Buffer)>,
    drops: HashMap<(wgpu::TextureFormat, wgpu::TextureFormat, bool), wgpu::RenderPipeline>,
    update_drops: Option<wgpu::ComputePipeline>,
    drop_life: Option<DropLife>,
    splash: SplashGpu,
}

struct CachedShelter {
    bounds: [u32; 4],
    mesh: Arc<[[f32; 3]]>,
    depth: wgpu::TextureView,
}

struct DropLife {
    world: crate::render::render_world::WorldId,
    app_frame: u64,
    time: f32,
    buffer: wgpu::Buffer,
}

impl RainGpu {
    fn image(&mut self, gpu: &Gpu, source: &RainImage) -> Result<Arc<GpuTexture>, String> {
        use std::collections::hash_map::Entry;
        let backing = match self.images.entry(source.key.clone()) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                let image = create_texture(gpu, &source.pixels)
                    .and_then(|texture| CachedTexture::uploaded(gpu, texture, source.pixels.shape))
                    .map_err(|error| format!("{error:?}"))?;
                entry.insert(Arc::new(image))
            }
        };
        backing.bound_as(source.kind).map(|image| Arc::clone(&image.texture))
            .ok_or_else(|| format!("rain image cannot bind as {:?}", source.kind))
    }
}

struct RainPipeline<'a> {
    label: &'a str,
    shader: &'a str,
    vertex: &'a str,
    buffers: &'a [Option<wgpu::VertexBufferLayout<'a>>],
    fragment: Option<(&'a str, &'a [Option<wgpu::ColorTargetState>])>,
    depth: Option<(wgpu::TextureFormat, bool, wgpu::CompareFunction)>,
    topology: wgpu::PrimitiveTopology,
}

fn pipeline(gpu: &Gpu, desc: &RainPipeline<'_>) -> wgpu::RenderPipeline {
    let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(desc.label), source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(desc.shader)),
    });
    gpu.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(desc.label),
        layout: None,
        vertex: wgpu::VertexState { module: &module, entry_point: Some(desc.vertex), buffers: desc.buffers, compilation_options: Default::default() },
        fragment: desc.fragment.map(|(entry, targets)| wgpu::FragmentState { module: &module, entry_point: Some(entry), targets, compilation_options: Default::default() }),
        primitive: wgpu::PrimitiveState { topology: desc.topology, ..Default::default() },
        depth_stencil: desc.depth.map(|(format, write, compare)| wgpu::DepthStencilState {
            format, depth_write_enabled: Some(write), depth_compare: Some(compare), stencil: Default::default(), bias: Default::default(),
        }),
        multisample: Default::default(), multiview_mask: None, cache: None,
    })
}

fn bind(gpu: &Gpu, layout: &wgpu::BindGroupLayout, resources: &[wgpu::BindingResource<'_>]) -> wgpu::BindGroup {
    let entries: Vec<_> = resources.iter().enumerate().map(|(binding, resource)| wgpu::BindGroupEntry { binding: binding as u32, resource: resource.clone() }).collect();
    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("rain bindings"), layout, entries: &entries })
}

fn image_sampler(gpu: &Gpu) -> wgpu::Sampler {
    gpu.device.create_sampler(&wgpu::SamplerDescriptor { mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default() })
}

fn color_attachment(view: &wgpu::TextureView) -> wgpu::RenderPassColorAttachment<'_> {
    wgpu::RenderPassColorAttachment { view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store } }
}

fn readonly_depth(view: &wgpu::TextureView) -> wgpu::RenderPassDepthStencilAttachment<'_> {
    wgpu::RenderPassDepthStencilAttachment { view, depth_ops: None, stencil_ops: None }
}

impl FrameHook for ShelterPass {
    fn record(&self, cx: &mut HookContext<'_>) -> Result<(), String> {
        let target = cx.texture(SHELTER_TARGET).view.clone();
        let gpu = cx.gpu;
        let cache = cx.cached(|_| RainGpu::default());
        let blit = cache.shelter_blit.get_or_insert_with(|| pipeline(gpu, &RainPipeline {
            label: "rain shelter blit",
            shader: SHELTER_BLIT_WGSL,
            vertex: "triangle",
            buffers: &[],
            fragment: Some(("blit", &[])),
            depth: Some((SHELTER_FORMAT, true, wgpu::CompareFunction::Always)),
            topology: wgpu::PrimitiveTopology::TriangleList,
        })).clone();
        let bounds = self.box_row.map(f32::to_bits);
        let refresh = cache.covered.as_ref().is_none_or(|covered| covered.bounds != bounds || !Arc::ptr_eq(&covered.mesh, &self.blockers));
        let (map, rebuild) = if refresh {
            let map = cache.covered.as_ref().map_or_else(|| {
                gpu.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("rain shelter of this view"),
                    size: wgpu::Extent3d { width: SHELTER_SIDE, height: SHELTER_SIDE, depth_or_array_layers: 1 },
                    mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: SHELTER_FORMAT,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                }).create_view(&Default::default())
            }, |covered| covered.depth.clone());
            cache.covered = Some(CachedShelter { bounds, mesh: self.blockers.clone(), depth: map.clone() });
            (map, true)
        } else {
            let Some(covered) = &cache.covered else { return Ok(()) };
            (covered.depth.clone(), false)
        };
        let rebuild_draw = if rebuild {
            let pass = cache.shelter.get_or_insert_with(|| pipeline(gpu, &RainPipeline {
                label: "rain shelter",
                shader: SHELTER_WGSL,
                vertex: "shelter",
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 12,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x3],
                })],
                fragment: None,
                depth: Some((SHELTER_FORMAT, true, wgpu::CompareFunction::LessEqual)),
                topology: wgpu::PrimitiveTopology::TriangleList,
            })).clone();
            let vertices = if self.blockers.is_empty() {
                None
            } else {
                if cache.blockers.as_ref().is_none_or(|(vertices, _)| !Arc::ptr_eq(vertices, &self.blockers)) {
                    let vertices = gpu.buffer_with_contents("rain blockers", bytemuck::cast_slice(&self.blockers), wgpu::BufferUsages::VERTEX);
                    cache.blockers = Some((self.blockers.clone(), vertices));
                }
                cache.blockers.as_ref().map(|(_, vertices)| vertices.clone())
            };
            let row = gpu.buffer_with_contents("rain shelter box", bytemuck::bytes_of(&self.box_row), wgpu::BufferUsages::UNIFORM);
            let group = bind(gpu, &pass.get_bind_group_layout(0), &[row.as_entire_binding()]);
            Some((pass, vertices, group))
        } else {
            None
        };
        // The frame graph can lease a different texture to later readers;
        // only rebuild the view's actual top-down depth when the box moves.
        if let Some((pass, vertices, group)) = rebuild_draw {
            let mut draw = cx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("rain shelter"),
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &map, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }), stencil_ops: None,
                }),
                ..Default::default()
            });
            if let Some(vertices) = vertices {
                draw.set_pipeline(&pass);
                draw.set_bind_group(0, &group, &[]);
                draw.set_vertex_buffer(0, vertices.slice(..));
                draw.draw(0..self.blockers.len() as u32, 0..1);
            }
        }
        let group = bind(gpu, &blit.get_bind_group_layout(0), &[wgpu::BindingResource::TextureView(&map)]);
        let mut draw = cx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("publish rain shelter"),
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &target, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }), stencil_ops: None,
            }),
            ..Default::default()
        });
        draw.set_pipeline(&blit);
        draw.set_bind_group(0, &group, &[]);
        draw.draw(0..3, 0..1);
        Ok(())
    }
}

impl FrameHook for DropPass {
    fn record(&self, cx: &mut HookContext<'_>) -> Result<(), String> {
        let color = cx.texture(TargetRef::Hdr).clone();
        let depth = cx.texture(TargetRef::Depth).clone();
        let surface = depth.texture.create_view(&wgpu::TextureViewDescriptor { aspect: wgpu::TextureAspect::DepthOnly, ..Default::default() });
        let shelter = cx.texture(SHELTER_TARGET).view.clone();
        let gpu = cx.gpu;
        let matrix = cx.frame.view.view_projection();
        let depth_to_distance = cx.frame.view.depth_to_distance();
        let world = cx.frame.world;
        let app_frame = cx.frame.app_frame;
        let time = self.constants[7][0];
        let cache = cx.cached(|_| RainGpu::default());
        let image = cache.image(gpu, &self.image)?;
        let noise = cache.image(gpu, &self.noise)?;
        let pass = cache.drops.entry((color.format, depth.format, self.alpha_blend)).or_insert_with(|| {
            // 0x14087F410: blend 5 for alpha blend; blend 4 on the HQ target otherwise.
            let (entry, blend) = if self.alpha_blend {
                ("drop_alpha", wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING)
            } else {
                ("drop_multiply", wgpu::BlendState {
                    color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Dst, dst_factor: wgpu::BlendFactor::Src, operation: wgpu::BlendOperation::Add },
                    alpha: wgpu::BlendComponent::REPLACE,
                })
            };
            pipeline(gpu, &RainPipeline {
                label: "rain drops",
                shader: &[DROP_ROWS_WGSL, DROPS_WGSL].concat(),
                vertex: "drop",
                buffers: &[],
                fragment: Some((entry, &[Some(wgpu::ColorTargetState {
                    format: color.format, blend: Some(blend), write_mask: wgpu::ColorWrites::COLOR,
                })])),
                depth: Some((depth.format, false, crate::rasterizer::DEPTH_COMPARE)),
                topology: wgpu::PrimitiveTopology::TriangleStrip,
            })
        }).clone();
        let mut rows = [[0.0; 4]; 13];
        rows[..4].copy_from_slice(&matrix);
        rows[4..12].copy_from_slice(&self.constants);
        rows[12] = depth_to_distance;
        let uniform = gpu.buffer_with_contents("rain drop rows", bytemuck::bytes_of(&rows), wgpu::BufferUsages::UNIFORM);
        if cache.drop_life.as_ref().is_none_or(|life| life.world != world || time < life.time || app_frame.saturating_sub(life.app_frame) > 1) {
            cache.drop_life = Some(DropLife {
                world, app_frame, time,
                buffer: gpu.buffer_with_contents("rain drop life", bytemuck::cast_slice(&vec![0u32; self.count as usize]), wgpu::BufferUsages::STORAGE),
            });
        }
        let Some(life) = &mut cache.drop_life else { return Ok(()) };
        life.app_frame = app_frame;
        life.time = time;
        let live = life.buffer.clone();
        let update = cache.update_drops.get_or_insert_with(|| {
            let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("rain drop life"), source: wgpu::ShaderSource::Wgsl(Cow::Owned([DROP_ROWS_WGSL, UPDATE_DROPS_WGSL].concat())),
            });
            gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("rain drop life"), layout: None, module: &module, entry_point: Some("update_drops"),
                compilation_options: Default::default(), cache: None,
            })
        }).clone();
        let update_group = bind(gpu, &update.get_bind_group_layout(0), &[
            uniform.as_entire_binding(), wgpu::BindingResource::TextureView(&noise.view),
            wgpu::BindingResource::TextureView(&shelter), live.as_entire_binding(),
            wgpu::BindingResource::TextureView(&surface),
        ]);
        {
            let mut compute = cx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("rain drop life"), timestamp_writes: None });
            compute.set_pipeline(&update);
            compute.set_bind_group(0, &update_group, &[]);
            compute.dispatch_workgroups(self.count.div_ceil(64), 1, 1);
        }
        let sampler = image_sampler(gpu);
        let group = bind(gpu, &pass.get_bind_group_layout(0), &[
            uniform.as_entire_binding(), wgpu::BindingResource::TextureView(&noise.view), wgpu::BindingResource::TextureView(&shelter),
            wgpu::BindingResource::TextureView(&image.view), wgpu::BindingResource::Sampler(&sampler), live.as_entire_binding(),
        ]);
        let mut draw = cx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("rain drops"), color_attachments: &[Some(color_attachment(&color.view))],
            depth_stencil_attachment: Some(readonly_depth(&depth.view)), ..Default::default()
        });
        draw.set_pipeline(&pass);
        draw.set_bind_group(0, &group, &[]);
        draw.draw(0..4, 0..self.count);
        Ok(())
    }
}

const SHELTER_WGSL: &str = r"
@group(0) @binding(0) var<uniform> box: vec4f;
@vertex fn shelter(@location(0) point: vec3f) -> @builtin(position) vec4f {
    return vec4f((point.xy - box.xy) * (2.0 / box.w), (box.z - point.z) / 180.0, 1.0);
}
";

const SHELTER_BLIT_WGSL: &str = r"
@group(0) @binding(0) var shelter: texture_depth_2d;

@vertex fn triangle(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4f {
    return vec4f(f32(vertex & 1u) * 4.0 - 1.0, f32(vertex >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

@fragment fn blit(@builtin(position) position: vec4f) -> @builtin(frag_depth) f32 {
    return textureLoad(shelter, vec2i(position.xy), 0);
}
";

const DROP_ROWS_WGSL: &str = r"
struct Rain {
    clip: mat4x4f,
    center: vec4f,
    offset: vec4f,
    motion: vec4f,
    tint: vec4f,
    eye: vec4f,
    fades: vec4f,
    shelter: vec4f,
    clock: vec4f,
    depth_to_distance: vec4f,
}
@group(0) @binding(0) var<uniform> rain: Rain;
@group(0) @binding(1) var noise: texture_2d<f32>;
@group(0) @binding(2) var shelter: texture_depth_2d;

fn roof(point: vec2f) -> f32 {
    let xy = (point - rain.shelter.xy) / rain.shelter.w;
    let uv = xy * vec2f(1.0, -1.0) + 0.5;
    let size = vec2f(textureDimensions(shelter));
    let depth = textureLoad(shelter, vec2i(clamp(uv * size, vec2f(0.0), size - 1.0)), 0);
    return rain.shelter.z - depth * 180.0;
}

fn cube_place(instance: u32) -> vec3f {
    let texel = vec2u(instance % 128u, instance / 128u);
    let height = textureLoad(noise, vec2i(min(texel, textureDimensions(noise) - 1u)), 0).r;
    return fract(vec3f(vec2f(texel) / 128.0, height) + rain.offset.xyz);
}
";

const UPDATE_DROPS_WGSL: &str = r"
@group(0) @binding(3) var<storage, read_write> live: array<u32>;
@group(0) @binding(4) var surface: texture_depth_2d;

fn view_distance(depth: f32) -> f32 {
    let row = rain.depth_to_distance;
    return (row.x + row.y * depth) / (row.z + row.w * depth);
}

fn touched(point: vec3f) -> bool {
    let clip = rain.clip * vec4f(point, 1.0);
    if clip.w <= 0.0 {
        return false;
    }
    let ndc = clip.xyz / clip.w;
    if any(abs(ndc.xy) >= vec2f(1.0)) || ndc.z <= 0.0 || ndc.z >= 1.0 {
        return false;
    }
    let uv = ndc.xy * vec2f(0.5, -0.5) + 0.5;
    let pixel = vec2i(uv * vec2f(textureDimensions(surface)));
    let z = textureLoad(surface, pixel, 0);
    return z > 0.0 && abs(view_distance(z) - view_distance(ndc.z)) < rain.fades.z * 0.5;
}

@compute @workgroup_size(64)
fn update_drops(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&live) {
        return;
    }
    let cube = cube_place(id.x);
    let center = rain.center.xyz + rain.center.w * (cube - 0.5);
    let blocked = rain.fades.w != 0.0 && (center.z < roof(center.xy) || touched(center));
    // update_rain_particles: a dead drop is born again in the upper band.
    let born = live[id.x] != 2u || cube.z > 0.8;
    live[id.x] = select(2u, 1u, !blocked && born);
}
";

const DROPS_WGSL: &str = r"
@group(0) @binding(3) var image: texture_2d<f32>;
@group(0) @binding(4) var linear_sampler: sampler;
@group(0) @binding(5) var<storage, read> live: array<u32>;

struct Drop {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
    @location(1) alpha: f32,
}

@vertex fn drop(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> Drop {
    let cube = cube_place(instance);
    let center = rain.center.xyz + rain.center.w * (cube - 0.5);
    let q = vec2f(f32(vertex & 1u), f32(vertex >> 1u));
    let to_eye = center - rain.eye.xyz;
    let speed = length(rain.motion.xyz);
    let direction = rain.motion.xyz / max(speed, 0.00001);
    let right = cross(direction, to_eye);
    let facing = right / max(length(right), 0.00001);
    let aspect = min(max(speed / rain.motion.w, 1.0), rain.fades.x);
    let distance = length(to_eye);
    var alpha = 0.5 * rain.tint.w * clamp(distance / rain.eye.w - 1.0, 0.0, 1.0) / max(max(rain.fades.y, aspect), 0.00001);
    if live[instance] != 1u || (rain.fades.w != 0.0 && center.z < roof(center.xy) + 0.5 * rain.fades.z) {
        alpha = 0.0;
    }
    let point = center + rain.motion.w * ((q.x - 0.5) * aspect * direction + (q.y - 0.5) * facing);
    let clip = select(vec4f(2.0, 2.0, 2.0, 1.0), rain.clip * vec4f(point, 1.0), alpha > 0.0);
    return Drop(clip, q.yx, alpha);
}

@fragment fn drop_alpha(input: Drop) -> @location(0) vec4f {
    let sample = textureSample(image, linear_sampler, input.uv);
    let alpha = sample.a * input.alpha;
    return vec4f(sample.rgb * rain.tint.rgb * alpha, alpha);
}

@fragment fn drop_multiply(input: Drop) -> @location(0) vec4f {
    let sample = textureSample(image, linear_sampler, input.uv);
    return vec4f(mix(vec3f(0.5), sample.rgb * rain.tint.rgb, sample.a * input.alpha), 1.0);
}
";

#[derive(Debug, Clone)]
struct SplashPass {
    /// Eye and elapsed time, splash dimensions and rates, tint and alpha,
    /// and ring radius, growth, inverse relative life and strength.
    rows: [[f32; 4]; 4],
    shelter: [f32; 4],
    image: RainImage,
    ring: bool,
}

#[derive(Default)]
struct SplashGpu {
    hits: Option<wgpu::Buffer>,
    previous: Option<(wgpu::Texture, View)>,
    update: Option<wgpu::ComputePipeline>,
    capture: Option<wgpu::RenderPipeline>,
    draws: HashMap<(wgpu::TextureFormat, wgpu::TextureFormat, bool), wgpu::RenderPipeline>,
    last: Option<(crate::render::render_world::WorldId, u64)>,
}

impl SplashPass {
    fn new(constants: [[f32; 4]; 8], rain: &RainParameters, image: RainImage, stops: f32) -> Self {
        let [x, y, z, _] = constants[4];
        let exposure = ExposureStops { stops, ..Default::default() }.exposure()[0];
        let tint = rain.splash_tint.map(|channel| channel * exposure);
        Self {
            rows: [
                [x, y, z, constants[7][1]],
                [rain.splash_size, rain.splash_height, rain.splash_lifetime, rain.splash_near_fade],
                [tint[0], tint[1], tint[2], rain.splash_alpha],
                [rain.ripple_initial_size, rain.ripple_max_size, rain.ripple_lifetime, rain.ripple_intensity],
            ],
            shelter: constants[6],
            image,
            ring: false,
        }
    }

    fn stage(&self) -> StageDesc {
        StageDesc {
            targets: TargetSet { color: vec![TargetRef::Hdr], depth: Some(TargetRef::Depth), inputs: vec![] },
            reads: vec![(SHELTER_TARGET, Read::Sample), (TargetRef::Depth, Read::Sample)],
            depth_read_only: true,
            ..StageDesc::hook(StageId::Splashes, Arc::new(self.clone()))
        }
    }

    fn rings(&self, image: RainImage) -> StageDesc {
        let mut pass = self.clone();
        pass.image = image;
        pass.ring = true;
        StageDesc {
            targets: TargetSet { color: vec![TargetRef::Frame(TargetId::Normal)], depth: Some(TargetRef::Depth), inputs: vec![] },
            depth_read_only: true,
            ..StageDesc::hook(StageId::Splashes, Arc::new(pass))
        }
    }
}

impl FrameHook for SplashPass {
    fn record(&self, cx: &mut HookContext<'_>) -> Result<(), String> {
        let color = cx.texture(if self.ring { TargetRef::Frame(TargetId::Normal) } else { TargetRef::Hdr }).clone();
        let depth = cx.texture(TargetRef::Depth).clone();
        let shelter = (!self.ring).then(|| cx.texture(SHELTER_TARGET).view.clone());
        let gpu = cx.gpu;
        let view = cx.frame.view;
        let world = cx.frame.world;
        let app_frame = cx.frame.app_frame;
        let cache = cx.cached(|_| RainGpu::default());
        let image = cache.image(gpu, &self.image)?;
        let state = &mut cache.splash;
        if state.last.is_some_and(|(old, frame)| old != world || frame > app_frame || app_frame - frame > 1) {
            state.previous = None;
            state.hits = None;
        }
        let hits = state.hits.get_or_insert_with(|| gpu.buffer_with_contents(
            "rain surface hits", bytemuck::cast_slice(&[[0.0f32; 8]; SPLASH_COUNT as usize]), wgpu::BufferUsages::STORAGE,
        )).clone();
        let previous = state.previous.clone();
        let update = shelter.as_ref().zip(previous.as_ref()).filter(|_| state.last != Some((world, app_frame))).map(|(shelter, (previous, camera))| {
            let pipeline = state.update.get_or_insert_with(|| {
                let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("update rain surface hits"), source: wgpu::ShaderSource::Wgsl(Cow::Owned([HIT_WGSL, UPDATE_HITS_WGSL].concat())),
                });
                gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("update rain surface hits"), layout: None, module: &module, entry_point: Some("update"),
                    compilation_options: Default::default(), cache: None,
                })
            }).clone();
            let eye = [camera.position[0], camera.position[1], camera.position[2], 0.0];
            let mut update_rows = Vec::from(camera.relative_world());
            update_rows.extend([eye, self.rows[0], self.rows[1], self.rows[3], self.shelter]);
            let uniform = gpu.buffer_with_contents("rain hit rows", bytemuck::cast_slice(&update_rows), wgpu::BufferUsages::UNIFORM);
            let last_depth = previous.create_view(&Default::default());
            let group = bind(gpu, &pipeline.get_bind_group_layout(0), &[
                uniform.as_entire_binding(), hits.as_entire_binding(), wgpu::BindingResource::TextureView(&last_depth),
                wgpu::BindingResource::TextureView(shelter),
            ]);
            (pipeline, group)
        });
        let (shader, entry, fragment) = if self.ring {
            (SPLASH_RIPPLES_WGSL, "ring", "ring_pixel")
        } else {
            (SPLASH_WGSL, "splash", "splash_pixel")
        };
        let pass = state.draws.entry((color.format, depth.format, self.ring)).or_insert_with(|| {
            let blend = if self.ring { wgpu::BlendState::ALPHA_BLENDING } else {
                wgpu::BlendState { color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add }, alpha: wgpu::BlendComponent::REPLACE }
            };
            pipeline(gpu, &RainPipeline {
                label: "rain on surfaces",
                shader: &[HIT_WGSL, SPLASH_ROWS_WGSL, shader].concat(),
                vertex: entry,
                buffers: &[],
                fragment: Some((fragment, &[Some(wgpu::ColorTargetState {
                    format: color.format, blend: Some(blend), write_mask: wgpu::ColorWrites::COLOR,
                })])),
                depth: Some((depth.format, false, crate::rasterizer::DEPTH_COMPARE)),
                topology: wgpu::PrimitiveTopology::TriangleStrip,
            })
        }).clone();
        let capture = (!self.ring).then(|| {
            let pipeline = state.capture.get_or_insert_with(|| pipeline(gpu, &RainPipeline {
                label: "rain previous depth",
                shader: CAPTURE_DEPTH_WGSL,
                vertex: "fullscreen",
                buffers: &[],
                fragment: Some(("depth_pixel", &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::R32Float, blend: None, write_mask: wgpu::ColorWrites::RED,
                })])),
                depth: None,
                topology: wgpu::PrimitiveTopology::TriangleList,
            })).clone();
            let size = wgpu::Extent3d { width: depth.size[0], height: depth.size[1], depth_or_array_layers: 1 };
            let target = state.previous.as_ref().filter(|(texture, _)| texture.size() == size).map_or_else(|| {
                gpu.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("rain previous depth"), size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::R32Float, usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[],
                })
            }, |(texture, _)| texture.clone());
            state.previous = Some((target.clone(), view));
            state.last = Some((world, app_frame));
            let depth_view = depth.texture.create_view(&wgpu::TextureViewDescriptor { aspect: wgpu::TextureAspect::DepthOnly, ..Default::default() });
            let group = bind(gpu, &pipeline.get_bind_group_layout(0), &[wgpu::BindingResource::TextureView(&depth_view)]);
            (pipeline, target.create_view(&Default::default()), group)
        });

        if let Some((pipeline, group)) = update {
            let mut compute = cx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("update rain surface hits"), timestamp_writes: None });
            compute.set_pipeline(&pipeline);
            compute.set_bind_group(0, &group, &[]);
            compute.dispatch_workgroups(SPLASH_COUNT / 64, 1, 1);
        }
        let right = view_frame_of(&view).right;
        let matrix = view.view_projection();
        let mut rows = Vec::from(matrix);
        rows.extend(self.rows);
        rows.push([right[0], right[1], right[2], 0.0]);
        let uniform = gpu.buffer_with_contents("rain surface rows", bytemuck::cast_slice(&rows), wgpu::BufferUsages::UNIFORM);
        let sampler = image_sampler(gpu);
        let layout = pass.get_bind_group_layout(0);
        let group = bind(gpu, &layout, &[
            uniform.as_entire_binding(), hits.as_entire_binding(),
            wgpu::BindingResource::TextureView(&image.view), wgpu::BindingResource::Sampler(&sampler),
        ]);
        {
            let mut draw = cx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("rain on surfaces"), color_attachments: &[Some(color_attachment(&color.view))],
                depth_stencil_attachment: Some(readonly_depth(&depth.view)), ..Default::default()
            });
            draw.set_pipeline(&pass);
            draw.set_bind_group(0, &group, &[]);
            draw.draw(0..4, 0..SPLASH_COUNT);
        }
        if let Some((pipeline, target, group)) = capture {
            let mut draw = cx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("rain previous depth"), color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target, depth_slice: None, resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                })], ..Default::default()
            });
            draw.set_pipeline(&pipeline);
            draw.set_bind_group(0, &group, &[]);
            draw.draw(0..3, 0..1);
        }
        Ok(())
    }
}

const HIT_WGSL: &str = r"
struct Hit {
    place: vec3f,
    age: f32,
    normal: vec3f,
    seed: u32,
}
";

const UPDATE_HITS_WGSL: &str = r"
struct History {
    relative_world: mat4x4f,
    eye: vec4f,
    camera: vec4f,
    splash: vec4f,
    ring: vec4f,
    shelter: vec4f,
}
@group(0) @binding(0) var<uniform> history: History;
@group(0) @binding(1) var<storage, read_write> history_hits: array<Hit>;
@group(0) @binding(2) var previous_depth: texture_2d<f32>;
@group(0) @binding(3) var blocker_depth: texture_depth_2d;

fn random(seed: u32) -> f32 {
    var bits = (seed ^ 61u) ^ (seed >> 16u);
    bits = bits * 9u;
    bits = (bits ^ (bits >> 4u)) * 0x27d4eb2du;
    return f32((bits ^ (bits >> 15u)) & 0x00ffffffu) / 16777216.0;
}

fn point(pixel: vec2i, encoded: f32) -> vec3f {
    let sample = vec3f(f32(pixel.x) + 0.5, f32(textureDimensions(previous_depth).y) - f32(pixel.y) - 0.5, encoded);
    let relative = history.relative_world * vec4f(sample, 1.0);
    return history.eye.xyz + relative.xyz / relative.w;
}

@compute @workgroup_size(64)
fn update(@builtin(global_invocation_id) id: vec3u) {
    var hit = history_hits[id.x];
    let age = hit.age + history.camera.w * history.splash.z;
    let life = max(1.0, 1.0 / max(history.ring.z, 0.0001));
    if length(hit.normal) > 0.0 && age < life {
        hit.age = age;
        history_hits[id.x] = hit;
        return;
    }
    if history.camera.w <= 0.0 {
        return;
    }
    hit.seed += 1u;
    hit.normal = vec3f(0.0);
    let seed = id.x * 0x9e3779b9u + hit.seed * 2u;
    let size = textureDimensions(previous_depth);
    if all(size > vec2u(2u)) {
        let pixel = vec2i(vec2f(random(seed), random(seed + 1u)) * vec2f(size - 2u));
        let z = textureLoad(previous_depth, pixel, 0).r;
        let dx = textureLoad(previous_depth, pixel + vec2i(1, 0), 0).r;
        let dy = textureLoad(previous_depth, pixel + vec2i(0, 1), 0).r;
        if min(min(z, dx), dy) > 0.0 {
            let center = point(pixel, z);
            let cross_normal = cross(point(pixel + vec2i(0, 1), dy) - center, point(pixel + vec2i(1, 0), dx) - center);
            let normal = normalize(cross_normal);
            let uv = (center.xy - history.shelter.xy) * vec2f(1.0, -1.0) / history.shelter.w + 0.5;
            let blocked = textureLoad(blocker_depth, vec2i(clamp(uv * 512.0, vec2f(0.0), vec2f(511.0))), 0);
            let roof = history.shelter.z - 180.0 * blocked;
            if normal.z > 0.15 && center.z >= roof && length(center - history.camera.xyz) < history.shelter.w {
                hit = Hit(center, random(seed ^ 0xe35u) * 0.5, normal, hit.seed);
            }
        }
    }
    history_hits[id.x] = hit;
}
";

const CAPTURE_DEPTH_WGSL: &str = r"
@group(0) @binding(0) var current_depth: texture_depth_2d;

@vertex fn fullscreen(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4f {
    return vec4f(f32(vertex & 1u) * 4.0 - 1.0, f32(vertex >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

@fragment fn depth_pixel(@builtin(position) pixel: vec4f) -> @location(0) f32 {
    return textureLoad(current_depth, vec2i(pixel.xy), 0);
}
";

const SPLASH_ROWS_WGSL: &str = r"
struct Splash {
    clip: mat4x4f,
    camera: vec4f,
    shape: vec4f,
    tint: vec4f,
    ring_shape: vec4f,
    right: vec4f,
}
@group(0) @binding(0) var<uniform> rows: Splash;
@group(0) @binding(1) var<storage, read> hits: array<Hit>;
@group(0) @binding(3) var linear_sampler: sampler;

struct Sprite {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
    @location(1) alpha: f32,
}
fn corner(vertex: u32) -> vec2f {
    return vec2f(f32(vertex & 1u), f32(vertex >> 1u));
}
";

const SPLASH_WGSL: &str = r"
@group(0) @binding(2) var image: texture_2d<f32>;

@vertex fn splash(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> Sprite {
    let hit = hits[instance];
    let uv = corner(vertex);
    let point = hit.place + (uv.x - 0.5) * rows.shape.x * rows.right.xyz + uv.y * rows.shape.y * hit.normal;
    let fade = clamp(length(point - rows.camera.xyz) / max(rows.shape.w, 0.0001) - 1.0, 0.0, 1.0);
    let alpha = select(0.0, (1.0 - hit.age) * fade * rows.tint.w, length(hit.normal) > 0.0 && hit.age < 1.0);
    return Sprite(rows.clip * vec4f(point, 1.0), vec2f(uv.x, 1.0 - uv.y), alpha);
}
@fragment fn splash_pixel(sprite: Sprite) -> @location(0) vec4f {
    let sample = textureSample(image, linear_sampler, sprite.uv);
    return vec4f(rows.tint.rgb * sample.rgb * sample.a * sprite.alpha, 0.0);
}
";

const SPLASH_RIPPLES_WGSL: &str = r"
@group(0) @binding(2) var image: texture_2d_array<f32>;

struct Ripple {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
    @location(1) alpha: f32,
    @location(2) phase: f32,
}

@vertex fn ring(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> Ripple {
    let hit = hits[instance];
    let uv = corner(vertex);
    let right = normalize(cross(vec3f(0.0, 1.0, 0.0), hit.normal));
    let forward = cross(hit.normal, right);
    let phase = hit.age * rows.ring_shape.z;
    let radius = rows.ring_shape.x + rows.ring_shape.y * min(phase, 1.0);
    let point = hit.place + (uv.x - 0.5) * radius * right + (uv.y - 0.5) * radius * forward + hit.normal * 0.002;
    let alpha = select(0.0, (1.0 - phase) * rows.ring_shape.w, length(hit.normal) > 0.0 && phase < 1.0);
    return Ripple(select(vec4f(2.0, 2.0, 2.0, 1.0), rows.clip * vec4f(point, 1.0), alpha > 0.0), uv, alpha, phase);
}
@fragment fn ring_pixel(ripple: Ripple) -> @location(0) vec4f {
    let offset = ripple.uv * 2.0 - 1.0;
    let radius = length(offset);
    // render_splash_ripples samples slice zero, with radius and age as UV.
    let sample = textureSample(image, linear_sampler, vec2f(radius, ripple.phase), 0);
    let slope = sample.g - 127.0 / 255.0;
    return vec4f(vec2f(0.5) + offset * slope, 1.0, ripple.alpha * sample.a);
}
";

impl RainParameters {
    /// The rain definitions at this camera share one drop box. Missing palette entries
    /// are dry, and still contribute to the normalization weight.
    pub fn sum(rows: &[Option<Arc<ReachWeather>>], weights: &[(u16, f32)]) -> Self {
        let mut parameters = Self::default();
        for &(row, weight) in weights {
            if weight > 0.0 {
                let definition = rows.get(usize::from(row)).and_then(Option::as_deref).map(|rain| &rain.definition);
                parameters.accum(definition, weight);
            }
        }
        parameters.normalize();
        parameters.density /= parameters.amount.max(0.0001);
        parameters
    }

    /// `s_rain_parameters::accum(definition, weight)`.
    pub fn accum(&mut self, definition: Option<&RainDefinition>, weight: f32) {
        self.weight += weight;
        let Some(d) = definition else { return };
        self.amount += d.amount * weight;
        let w = weight * d.amount;
        self.amount_weight += w;
        if w > self.strongest {
            self.effect.clone_from(&d.effect);
            self.camera_fx.clone_from(&d.camera_fx);
            self.alpha_blend = d.alpha_blend;
            self.disable_collision = d.disable_collision;
            self.drop_texture.clone_from(&d.drop_texture);
            self.splash_texture.clone_from(&d.splash_texture);
            self.sheet_texture.clone_from(&d.sheet_texture);
            self.sort_layer = d.sort_layer;
            self.light_volume_texture.clone_from(&d.light_volume_texture);
            self.strongest = w;
        }
        if w > 0.0 && d.screen_effect.is_some() && w > self.screen_effect_weight_secondary {
            if w <= self.screen_effect_weight {
                self.screen_effect_secondary.clone_from(&d.screen_effect);
                self.screen_effect_weight_secondary = w;
            } else {
                self.screen_effect_secondary = self.screen_effect.take();
                self.screen_effect_weight_secondary = self.screen_effect_weight;
                self.screen_effect.clone_from(&d.screen_effect);
                self.screen_effect_weight = w;
            }
        }
        self.density += w * d.density;
        self.direction = std::array::from_fn(|k| self.direction[k] + w * d.direction[k]);
        self.tint = std::array::from_fn(|k| self.tint[k] + w * d.tint[k] * d.intensity);
        self.splash_tint = std::array::from_fn(|k| self.splash_tint[k] + w * d.splash_tint[k] * d.splash_intensity);
        self.fall_speed += w * d.fall_speed;
        self.size += w * d.size;
        self.max_vertical_motion += w * d.max_vertical_motion;
        self.max_aspect += w * d.max_aspect;
        self.min_aspect += w * d.min_aspect;
        self.alpha_scale += w * d.alpha_scale;
        self.drop_near_fade += w * d.drop_near_fade;
        self.collision_range += w * d.collision_range;
        self.splash_size += w * d.splash_size;
        self.splash_height += w * d.splash_height;
        self.splash_lifetime += w * d.splash_lifetime;
        self.splash_near_fade += w * d.splash_near_fade;
        self.splash_alpha += w * d.splash_alpha;
        self.ripple_max_size += w * d.ripple_max_size;
        self.ripple_initial_size += w * d.ripple_initial_size;
        self.ripple_lifetime += w * d.ripple_lifetime;
        self.ripple_intensity += w * d.ripple_intensity;
        self.sheet_speed += w * d.sheet_speed;
        self.sheet_intervals += w * d.sheet_intervals;
        self.sheet_min_distance += w * d.sheet_min_distance;
        self.sheet_intensity += w * d.sheet_intensity;
        self.sheet_tile_scale += w * d.sheet_tile_scale;
        self.sheet_parallax += w * d.sheet_parallax;
        self.sheet_depth_fade += w * d.sheet_depth_fade;
        self.sort_distance += w * d.sort_distance;
        self.light_volume_intensity += w * d.light_volume_intensity;
        self.light_volume_texture_scale += w * d.light_volume_texture_scale;
        self.particle_intensity += w * d.particle_intensity;
        self.farthest_particle_distance += w * d.farthest_particle_distance;
        self.closest_sheet_distance += w * d.closest_sheet_distance;
        self.drop_length_compensation += w * d.drop_length_compensation;
        self.wetness_fade_in += w * d.wetness_fade_in;
        self.wetness_fade_out += w * d.wetness_fade_out;
        self.dim_point_light += w * (1.0 - d.dim_point_light);
        self.dim_imposters += w * (1.0 - d.dim_imposters);
        self.dim_decorators += w * (1.0 - d.dim_decorators);
    }

    /// `s_rain_parameters::normalize`: the amount and dims over the weight,
    /// the values over the weighted amounts, then the occlusion size. Once.
    pub fn normalize(&mut self) {
        if self.normalized {
            return;
        }
        let over = 1.0 / self.weight.max(1.0e-4);
        self.amount = (self.amount * over).clamp(0.0, 1.0);
        self.dim_point_light = (1.0 - self.dim_point_light * over).clamp(0.0, 1.0);
        self.dim_imposters = (1.0 - self.dim_imposters * over).clamp(0.0, 1.0);
        self.dim_decorators = (1.0 - self.dim_decorators * over).clamp(0.0, 1.0);
        self.weight = 1.0;
        if self.amount_weight > 0.0 {
            let s = 1.0 / self.amount_weight;
            if s != 1.0 {
                self.density *= s;
                for v in self.direction.iter_mut().chain(self.tint.iter_mut()).chain(self.splash_tint.iter_mut()) {
                    *v *= s;
                }
                for v in [
                    &mut self.fall_speed,
                    &mut self.size,
                    &mut self.max_vertical_motion,
                    &mut self.max_aspect,
                    &mut self.min_aspect,
                    &mut self.alpha_scale,
                    &mut self.drop_near_fade,
                    &mut self.collision_range,
                    &mut self.splash_size,
                    &mut self.splash_height,
                    &mut self.splash_lifetime,
                    &mut self.splash_near_fade,
                    &mut self.splash_alpha,
                    &mut self.ripple_max_size,
                    &mut self.ripple_initial_size,
                    &mut self.ripple_lifetime,
                    &mut self.ripple_intensity,
                    &mut self.sheet_speed,
                    &mut self.sheet_intervals,
                    &mut self.sheet_min_distance,
                    &mut self.sheet_intensity,
                    &mut self.sheet_tile_scale,
                    &mut self.sheet_parallax,
                    &mut self.sheet_depth_fade,
                    &mut self.sort_distance,
                    &mut self.light_volume_intensity,
                    &mut self.light_volume_texture_scale,
                    &mut self.particle_intensity,
                    &mut self.farthest_particle_distance,
                    &mut self.closest_sheet_distance,
                    &mut self.drop_length_compensation,
                    &mut self.wetness_fade_in,
                    &mut self.wetness_fade_out,
                ] {
                    *v *= s;
                }
            }
        }
        self.occlusion_size = self.sheet_min_distance.max(self.density) * OCCLUSION_SIZE_SCALE;
        self.amount_weight = 1.0;
        self.normalized = true;
    }

    /// The rain's velocity, world units a second: direction × fall speed
    /// (M `0x140815240`'s `dword_144D63D48`).
    pub fn velocity(&self) -> [f32; 3] {
        self.direction.map(|c| c * self.fall_speed)
    }

    /// Whether the drops draw: rain amount above 0 (`render_rain_particles`).
    pub fn raining(&self) -> bool {
        self.amount > 0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splash_ripples_use_an_array_view_instead_of_the_splash_sprite_view() {
        for (shader, arrayed) in [(SPLASH_WGSL, false), (SPLASH_RIPPLES_WGSL, true)] {
            let text = [HIT_WGSL, SPLASH_ROWS_WGSL, shader].concat();
            let module = naga::front::wgsl::parse_str(&text).unwrap_or_else(|error| panic!("{}", error.emit_to_string(&text)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module).unwrap();
            let (_, image) = module.global_variables.iter().find(|(_, var)| {
                var.binding.as_ref().is_some_and(|binding| binding.group == 0 && binding.binding == 2)
            }).unwrap();
            assert!(matches!(&module.types[image.ty].inner,
                naga::TypeInner::Image { dim: naga::ImageDimension::D2, arrayed: actual, .. } if *actual == arrayed));
        }
    }

    #[test]
    fn dry_rows_thin_the_rain_and_enlarge_the_finished_box() {
        let rain = Arc::new(ReachWeather {
            definition: RainDefinition { amount: 1.0, density: 28.62, dim_decorators: 0.6, ..RainDefinition::default() },
        });
        let parameters = RainParameters::sum(&[Some(rain), None], &[(0, 0.5), (1, 0.25), (9, 0.25)]);
        assert_eq!(parameters.amount, 0.5);
        assert!((parameters.density - 57.24).abs() < 1.0e-5);
        assert!((parameters.dim_decorators - 0.8).abs() < 1.0e-5);
        assert!(!RainParameters::sum(&[], &[(0, 1.0)]).raining());
    }

    #[test]
    fn a_fixed_camera_sees_the_drop_cube_move_only_when_its_clock_advances() {
        let view = View::default();
        let mut motion = RainMotion::default();
        let velocity = [2.0, 0.0, -10.0];
        let (_, first, _) = motion.advance(&view, 4.0, 20.0, velocity);
        let (_, next, _) = motion.advance(&view, 4.1, 20.0, velocity);
        for axis in 0..3 {
            let expected = wrap(first[axis] + velocity[axis] * 0.1 / 20.0);
            assert!((next[axis] - expected).abs() < 1.0e-6);
        }
        let (_, held, delta) = motion.advance(&view, 4.1, 20.0, velocity);
        assert_eq!(held, next);
        assert_eq!(delta, 0.0);
        assert!((motion.stretch_dt - 0.1).abs() < 1.0e-6);
    }
}
