//! Reach's rain: its parameters, its motion in each view, and its draw by the
//! kit's own shaders. `player_view_render` (Sapien `0x140B71A30`) moves the
//! drops and draws the rings before the lighting (`0x140B73B90`), and the drops
//! and splashes after the transparents (`0x140BA9E60`).
//!
//! The kit's `rain_sheet` and `rain_light_volume` have no pass here because the
//! game draws neither: nothing calls the sheets' draw (`0x140BB8CB0`), and
//! `rasterizer_globals` names no shader for the light volumes (place 151).

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_shade::shader_library::engine_shaders::{
    EngineShaderId, REACH_INITIALIZE_RAIN_PARTICLES, REACH_INITIALIZE_SPLASH_PARTICLES, REACH_RENDER_RAIN_PARTICLES,
    REACH_RENDER_SPLASH_PARTICLES, REACH_RENDER_SPLASH_RIPPLES, REACH_UPDATE_RAIN_PARTICLES, REACH_UPDATE_RAIN_PARTICLES_ALBEDO,
    REACH_UPDATE_SPLASH_PARTICLES,
};
use blam_shade::uniform_writer::UniformValue;
use blam_sim::effects::rain_reach::{RainDefinition, ReachWeather};
use blam_sim::effects::weather_particle_systems::WeatherOcclusion;
use blam_sim::render::camera_fx_settings::ExposureStops;
use blam_sim::render::rasterizer_performance_throttles::ThrottleFlags;
use blam_sim::render::render_view::{MAT4_IDENTITY, Mat4, View, invert, look_along, mat_mul, view_frame_of};
use blam_sim::render_methods::render_method_forms::{BitmapUse, DefaultImage, MethodPlace};
use blam_sim::scenario::scenario_constants::BspIndex;
use blam_sim::scenario::scenario_zone_state::LoadedLevel;
use blam_sim::sky_atm::atmosphere::setting_weights;
use blam_sim::visibility::visibility_collection::FadeRange;
use blam_tags::TagStruct;
use blam_tags::game::GameId;
use blam_tags::math::RealMatrix4x3;
use blam_tags::math::real_math::{Aabb, length};
use blam_tags::render_geometry::{GeometryMeshes, GeometryParams, RenderGeometry};
use blam_tags::render_model::RenderMeshPart;
use blam_tags_definitions::runtime::TagReference;

use crate::cache::texture_cache::{CachedTexture, TextureKey, TextureLevels, TextureShape};
use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::rasterizer::DEPTH_COMPARE;
use crate::rasterizer::rasterizer::Gpu;
use crate::rasterizer::rasterizer_sampler_state_cache::{Filter, SamplerCache, SamplerState};
use crate::rasterizer::rasterizer_states::{CompareKey, CullKey, PassState};
use crate::rasterizer::rasterizer_textures::{GpuTexture, create_texture};
use crate::render::render_frame_graph::GraphCaps;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::ReachSlot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, ViewContext};
use crate::render::render_instance::{DrawableTags, Instance, InstanceLighting, PartChoice, PickId};
use crate::render::render_layer_filter::Layer;
use crate::render::render_mesh::{MeshDesc, MeshId, MeshPart};
use crate::render::render_object_model::PrtKind;
use crate::render::render_objects_reach::surface_material;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_shadow_pass::{SHADOW_GENERATE, casts_itself};
use crate::render::render_stages::{
    ClearValues, DrawStage, FrameHook, HookContext, PassFilter, Read, Select, StageDesc, StageParts, StageView, TargetDesc, TargetRef, TargetSet,
};
use crate::render::render_structure::{InstanceOrigin, LightKind, transform_of};
use crate::render::render_surface_library::{SurfaceKey, SurfaceLibrary};
use crate::render::render_visibility::VisibleSet;
use crate::render::render_world::WorldId;
use crate::render::views::game_views::{ReachGame, ReachView, ReachViewState};
use crate::render_methods::engine_rows::Wetness;
use crate::render_methods::gen3_entries::REACH_RAIN_BLOCKER;
use crate::render_methods::hook_shader::{HookCompute, HookShader, HookState, HookValues};
use crate::render_methods::material_build::{SurfaceInputs, guarded_material};
use crate::render_methods::render_method_submit::MaterialTexture;

use super::weather::{ShelterMap, WeatherDraw, WetnessEase};

/// The shelter map, the drops' step and the rings end `render_shadow_buffer`
/// (Sapien `0x140B73B90`), after the ambient occlusion: a shadow falls by the
/// normals without rings, the baked light by those with them.
const RAIN_SLOT: ReachSlot = ReachSlot::Ssao;
const OCCLUSION_SIZE_SCALE: f32 = 2.03;
/// One drop a texel of its state.
const DROP_SIDE: u32 = 128;
const DROP_COUNT: u32 = DROP_SIDE * DROP_SIDE;
const DROP_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const SPLASH_COUNT: u32 = 512;
/// The thread groups that reach every splash: the kit's have 64 threads.
const SPLASH_GROUPS: [u32; 3] = [SPLASH_COUNT / 64, 1, 1];
const SHELTER_SIDE: u32 = WeatherOcclusion::RESOLUTION;
/// The shelter map holds this much height.
const SHELTER_RANGE: f32 = 180.0;
const SHELTER_TARGET: TargetRef = TargetRef::Frame(TargetId::RainShelter);
const SHELTER_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const NORMAL_TARGET: TargetRef = TargetRef::Frame(TargetId::Normal);
const NORMAL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgb10a2Unorm;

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
    /// The camera of the frame before.
    previous: Option<View>,
    inverse_side: Option<f32>,
    offset: [f32; 3],
    /// The fall in the last frame that took time: it draws the streaks, which
    /// stay while the clock is held.
    streak: [f32; 3],
    /// The world of this camera to that of the one before, less the fall.
    to_previous: Mat4,
}

impl RainMotion {
    /// MCC 0x140B6A240. The box round the drops, how far they are wrapped in
    /// it, and the seconds since the last frame.
    fn advance(&mut self, view: &View, time: f64, side: f32, velocity: [f32; 3], max_vertical_motion: f32) -> ([f32; 3], [f32; 3], f32) {
        let dt = match self.time.replace(time) {
            None => 1.0 / 60.0,
            Some(previous) if time >= previous => (time - previous) as f32,
            Some(_) => {
                self.inverse_side = None;
                self.previous = None;
                self.offset = [0.0; 3];
                1.0 / 60.0
            }
        };
        let before = self.previous.replace(*view).unwrap_or(*view);
        let mut motion = velocity.map(|component| component * dt);
        if dt > 0.001 {
            // The rain keeps up with a camera that climbs or falls faster than
            // the tag's most.
            let climb = view.position[2] - before.position[2];
            let most = max_vertical_motion;
            motion[2] += climb - if most > 0.01 { (climb / most).atan() * most } else { 0.0 };
        }
        if dt > 0.0 {
            self.streak = motion;
        }
        let inverse = side.recip();
        let change = inverse - self.inverse_side.replace(inverse).unwrap_or(1.0);
        for axis in 0..3 {
            // The virtual offset is rescaled around the view when the cube
            // changes size, then integrated in cube units.
            let anchor = view.position[axis] + view.forward[axis] * 0.15;
            self.offset[axis] = wrap(self.offset[axis] + anchor * change + motion[axis] * inverse);
        }
        let [x, y, z] = if length(self.streak) < 0.01 { view_frame_of(view).up.map(|component| -0.01 * component) } else { self.streak };
        let mut fall = MAT4_IDENTITY;
        fall[3] = [x, y, z, 1.0];
        let camera = invert(&before.view).map_or(MAT4_IDENTITY, |to_world| mat_mul(&to_world, &view.view));
        self.to_previous = mat_mul(&fall, &camera);
        let center = std::array::from_fn(|axis| view.position[axis] + view.forward[axis] * side * 0.45);
        let offset = std::array::from_fn(|axis| wrap(self.offset[axis] - center[axis] * inverse));
        (center, offset, dt)
    }

    fn pause(&mut self, time: f64) {
        if self.time.is_some_and(|previous| time < previous) {
            *self = Self::default();
        }
        self.time = Some(time);
        self.previous = None;
    }
}

fn wrap(value: f32) -> f32 {
    value - value.floor()
}

/// One frame's rain in one view.
#[derive(Debug, Default)]
pub struct RainFrame {
    rain: RainParameters,
    center: [f32; 3],
    offset: [f32; 3],
    to_previous: Mat4,
    /// The highest point of the shelter map.
    shelter_top: f32,
    exposure: f32,
    time: f64,
    dt: f32,
}

impl RainFrame {
    /// The side of the shelter map's square.
    fn shelter_size(&self) -> f32 {
        self.rain.occlusion_size.max(0.001)
    }
}

pub struct ReachRain {
    level: LoadedLevel,
    rows: Vec<Option<Arc<ReachWeather>>>,
    textures: Vec<Option<RainImages>>,
    noise: Option<RainImage>,
    splash_ripples: Option<RainImage>,
    /// `group period time` and `reflection intensify`, with a ripple texture set
    /// and a period above 0.
    ripple_settings: Option<[f32; 2]>,
    surface: Arc<SurfaceWetness>,
    /// By slot.
    blockers: Vec<Blocker>,
    shaders: Arc<RainShaders>,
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
pub(super) struct RainImage {
    key: TextureKey,
    kind: TextureKind,
    pixels: Arc<TextureLevels>,
}

impl RainImage {
    pub(super) fn layers(&self) -> u32 {
        self.pixels.layers
    }

    /// On the device, from `images` once it is there.
    pub(super) fn uploaded(&self, gpu: &Gpu, images: &mut HashMap<TextureKey, Arc<CachedTexture>>) -> Result<Arc<GpuTexture>, String> {
        use std::collections::hash_map::Entry;
        let backing = match images.entry(self.key.clone()) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                let image = create_texture(gpu, &self.pixels)
                    .and_then(|texture| CachedTexture::uploaded(gpu, texture, self.pixels.shape))
                    .map_err(|error| format!("{error:?}"))?;
                entry.insert(Arc::new(image))
            }
        };
        backing.bound_as(self.kind).map(|image| Arc::clone(&image.texture))
            .ok_or_else(|| format!("{:?} cannot bind as {:?}", self.key, self.kind))
    }
}

impl std::fmt::Debug for RainImage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&self.key, f)
    }
}

pub(super) fn read_image(cx: &LoadCx<'_>, reference: Option<&TagReference>, kind: TextureKind) -> Result<Option<RainImage>, LoadError> {
    let Some(reference) = reference else { return Ok(None) };
    let texture = cx.materials()?.textures.bitmap(cx.tags, Some(reference), DefaultImage::White, kind, SamplerState::LINEAR_CLAMP);
    Ok(read_pixels(cx, reference, texture, kind))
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
            cx.note(format!("{}: a {kind:?} texture is needed", reference.path));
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

/// What keeps the rain off: a piece of a structure design flagged `rain blocker`.
#[derive(Debug, Clone)]
struct Blocker {
    slot: u32,
    /// The parts whose material casts.
    parts: Arc<[u16]>,
}

/// The meshes of one mesh number, and the materials of the parts of each.
type BlockerMeshes = Vec<(MeshId, Arc<[u16]>)>;

/// The blockers with their own materials. A part without a material, or with one
/// that casts nothing, is left out as the game leaves it out (`0x140B66590`).
fn load_blockers(cx: &LoadCx<'_>, level: &LoadedLevel, sink: &mut SceneSink) -> Result<Vec<Blocker>, LoadError> {
    let materials = cx.materials()?;
    let mut blockers = Vec::new();
    let mut library = SurfaceLibrary::default();
    for row in &level.scenario.settings.structure_designs {
        if row.tag.path.is_empty() {
            continue;
        }
        let Some(design) = cx.tags.noted(cx.tags.tag(&row.tag)) else { continue };
        let root = design.root();
        let placed: Vec<(u16, [f32; 12])> = root.elements("instanced geometry instances").iter()
            .filter(|row| row.has_flag("flags", "rain blocker"))
            .filter_map(|row| {
                let mesh = u16::try_from(row.index("mesh_index")?).ok()?;
                let [forward, left, up] = ["forward", "left", "up"].map(|axis| row.read_vec3(axis));
                let placement = RealMatrix4x3 { scale: row.real_or("scale", 1.0), forward, left, up, position: row.read_point3d("position") };
                Some((mesh, transform_of(&placement)))
            })
            .collect();
        let numbers: Arc<[u16]> = placed.iter().map(|(mesh, _)| *mesh).collect::<BTreeSet<_>>().into_iter().collect();
        if numbers.is_empty() {
            continue;
        }
        let params = GeometryParams { meshes: GeometryMeshes::Of(numbers.clone()), ..GeometryParams::level() };
        let Some(geometry) = cx.tags.noted(cx.tags.runtime::<RenderGeometry>(&row.tag, &params)) else { continue };
        let shaders = root.elements("materials");
        let drawn = |part: &RenderMeshPart| part.index_count > 0 && !part.flags.is_water_surface;
        let mut asked: HashMap<u16, Option<usize>> = HashMap::new();
        for part in numbers.iter().filter_map(|&mesh| geometry.mesh(usize::from(mesh))).flat_map(|mesh| &mesh.pieces).flat_map(|piece| &piece.parts) {
            if drawn(part) {
                asked.entry(part.material_index).or_insert_with(|| {
                    let shader = reference(shaders.get(usize::from(part.material_index))?, "render method")?;
                    let shader = cx.tags.noted(cx.tags.key(&shader))?;
                    Some(library.request(SurfaceKey { shader: Some(shader), at: MethodPlace::Tag, place: 0 }))
                });
            }
        }
        let made = library.build(cx, sink, |key| {
            guarded_material(cx.tags, key.shader.as_ref(), || {
                surface_material(materials, key, REACH_RAIN_BLOCKER, LightKind::None, PrtKind::None, &SurfaceInputs::default()).into_iter().collect()
            })
        })?;
        let mut meshes: HashMap<u16, BlockerMeshes> = HashMap::new();
        for &number in numbers.iter() {
            let Some(mesh) = geometry.mesh(usize::from(number)) else { continue };
            let bounds = Aabb { min: mesh.bounds[0], max: mesh.bounds[1] };
            for piece in &mesh.pieces {
                let parts: Vec<MeshPart> = piece.parts.iter().filter(|part| drawn(part)).filter_map(|part| {
                    let place = asked.get(&part.material_index).copied().flatten()?;
                    let material = *made.get(place)?.first()?;
                    let casts = sink.material_entry(material, None).is_some_and(casts_itself);
                    casts.then(|| MeshPart::new(part.index_start, part.index_count, material))
                }).collect();
                if parts.is_empty() {
                    continue;
                }
                let every: Arc<[u16]> = (0..).take(parts.len()).collect();
                // Unlit, the shaders take no coordinates of a lightmap.
                let mesh = sink.mesh(MeshDesc::of_piece(piece, bounds, parts).with_streams(Vec::new()));
                meshes.entry(number).or_default().push((mesh, every));
            }
        }
        for (number, transform) in placed {
            for (mesh, parts) in meshes.get(&number).into_iter().flatten() {
                let slot = sink.instance(Instance {
                    mesh: *mesh,
                    transform,
                    lighting: InstanceLighting::None,
                    cubemap: None,
                    fade: FadeRange::default(),
                    cluster: None,
                    tags: DrawableTags::SHADOW_CASTER.union(DrawableTags::INSTANCE),
                    pick: PickId::NONE,
                    object: None,
                    // A stage that names no parts of its own must not draw it.
                    parts: PartChoice::None,
                    layer: Layer::Weather,
                });
                blockers.push(Blocker { slot, parts: parts.clone() });
            }
        }
    }
    Ok(blockers)
}

/// The camera of the shelter map (`0x140BB3540`): from its highest point
/// straight down, the square of the rain round `eye`.
fn shelter_view(rain: &RainFrame, [x, y, _]: [f32; 3]) -> View {
    let position = [x, y, rain.shelter_top];
    let forward = [0.0, 0.0, -1.0];
    let scale = 2.0 / rain.shelter_size();
    View {
        position,
        forward,
        view: look_along(position, forward, [0.0, 1.0, 0.0]),
        projection: [[scale, 0.0, 0.0, 0.0], [0.0, scale, 0.0, 0.0], [0.0, 0.0, -SHELTER_RANGE.recip(), 0.0], [0.0, 0.0, 0.0, 1.0]],
        size: [SHELTER_SIDE; 2],
        ..View::default()
    }
}

/// What stands over the camera, from above, each blocker with the shadow stage
/// of its own material and both faces (`0x140BB39D0`, entry 3 of `0x140B66590`).
/// Without a blocker the map is only cleared: the drops read it.
fn shelter_stage<'a>(view: View, blockers: impl Iterator<Item = &'a Blocker>) -> StageDesc {
    // A slot a blocker, so ascending.
    let parts: Vec<(u32, Arc<[u16]>)> = blockers.map(|blocker| (blocker.slot, blocker.parts.clone())).collect();
    let visible = VisibleSet::new(parts.iter().map(|(slot, _)| (*slot, 1.0)).collect(), Vec::new());
    StageDesc {
        targets: TargetSet { depth: Some(SHELTER_TARGET), ..TargetSet::default() },
        clear: Some(ClearValues { depth: Some(1.0), ..ClearValues::default() }),
        view: Some(Arc::new(StageView { view, visible: Some(visible), viewport: Some([0, 0, SHELTER_SIDE, SHELTER_SIDE]) })),
        ..StageDesc::draw(
            StageId::RainShelter,
            DrawStage {
                select: Select { tags: DrawableTags::ALL, pass: PassFilter::All },
                entry: SHADOW_GENERATE,
                state_override: Some(PassState {
                    depth_write: true,
                    depth_compare: CompareKey::new(wgpu::CompareFunction::LessEqual),
                    cull: CullKey::NONE,
                    ..PassState::default()
                }),
                parts: Some(Arc::new(StageParts(parts))),
                ..DrawStage::default()
            },
        )
    }
}

impl LayerOutput for ReachRain {
    fn rebase(&mut self, at: SceneBase) {
        for blocker in &mut self.blockers {
            blocker.slot += at.instance;
        }
    }
}

impl ReachRain {
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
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
            Ok(Some(RainImages {
                drop: read_image(cx, rain.drop_texture.as_ref(), TextureKind::D2)?,
                splash: read_image(cx, rain.splash_texture.as_ref(), TextureKind::D2Array)?,
            }))
        })?;
        let globals = cx.tags.noted(cx.tags.tag(("globals", r"globals\globals")));
        let weather = globals.as_ref().and_then(|globals| globals.root().reference("weather globals"));
        let weather = weather.and_then(|tag| cx.tags.noted(cx.tags.tag(tag)));
        let noise = weather.as_ref().and_then(|tag| tag.root().descend("global textures[0]")).and_then(|row| reference(&row, "texture"));
        let noise = read_image(cx, noise.as_ref(), TextureKind::D2)?;
        let setting = weather.as_ref().and_then(|tag| tag.root().descend("rain ripple setting"));
        let ripple_texture = setting.as_ref().and_then(|row| reference(row, "rain ripple texture"));
        let ripple_settings = setting.as_ref().map_or([0.0; 2], |row| {
            [row.real("group period time"), row.real("reflection intensify")]
        });
        let mut splash_ripples = None;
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
        }
        let ripple_settings = Some(ripple_settings).filter(|&[period, _]| ripple_texture.is_some() && period > 0.0);
        let surface = Arc::new(SurfaceWetness::load(cx, level)?);
        let blockers = load_blockers(cx, level, sink)?;
        let shaders = Arc::new(RainShaders::load(cx)?);
        Ok(Some(Self { level: level.clone(), rows, textures, noise, splash_ripples, ripple_settings, surface, blockers, shaders }))
    }

    fn images(&self, rain: &RainParameters) -> Option<&RainImages> {
        self.rows.iter().zip(&self.textures).find_map(|(row, images)| {
            let definition = &row.as_ref()?.definition;
            (definition.drop_texture == rain.drop_texture && definition.splash_texture == rain.splash_texture).then_some(images.as_ref()).flatten()
        })
    }
}

/// Whether drops, splashes and rings run. The throttle asks here alone
/// (Sapien 0x140BAABF0, 0x140BAA250, 0x140BA9E60): what the rain wets stays wet.
fn drops_fall(rain: &RainParameters, flags: &ThrottleFlags) -> bool {
    !flags.disable_rain && rain.raining() && rain.density > 0.0 && rain.size > 0.0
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
        let ripples = self.ripple_settings.filter(|_| wetness > 0.0001).map_or([0.0; 4], |[period, reflect]| {
            let amplitude = (3.0 * reflect + 1.0) * rain.ripple_intensity * (5.0 * rain.amount).clamp(0.0, 1.0);
            [2.0 * amplitude, -amplitude, amplitude, period.recip()]
        });
        out.wetness = Wetness {
            amount: if wetness > 0.0001 { wetness } else { 0.0 },
            rows: [
                Wetness::NO_VERTEX_TEXTURE,
                [wetness, cx.time as f32, 0.0, rain.amount],
                ripples,
            ],
            surface: Some(Arc::clone(&self.surface)),
            dim_point_light: rain.dim_point_light,
            dim_imposters: rain.dim_imposters,
            dim_decorators: rain.dim_decorators,
        };
        if !drops_fall(&rain, &self.level.throttles.set.flags) || !cx.input.layers.shown(Layer::Weather) {
            state.motion.pause(cx.time);
            return;
        }

        let (center, offset, dt) = state.motion.advance(view, cx.time, rain.density, rain.velocity(), rain.max_vertical_motion);
        let shelter = WeatherOcclusion::reach(view.position, rain.occlusion_size / OCCLUSION_SIZE_SCALE, 0.0).bounds;
        out.weather.rain = Some(WeatherDraw::Rain {
            frame: Arc::new(RainFrame {
                center,
                offset,
                to_previous: state.motion.to_previous,
                shelter_top: shelter.max[2],
                exposure: ExposureStops { stops: cx.exposure.stops, ..Default::default() }.exposure()[0],
                time: cx.time,
                dt,
                rain,
            }),
        });
        out.weather.shelter = Some(ShelterMap::Gpu(TargetId::RainShelter));
    }

    fn targets(&self, _: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        out.push(TargetDesc::sized(TargetId::RainShelter, SHELTER_FORMAT, [SHELTER_SIDE; 2]));
    }

    fn images(&self, _: &FrameContext<'_>, visit: &mut dyn FnMut(MaterialTexture, TextureKind)) {
        for atlas in self.surface.bsps.iter().flatten().filter_map(|bsp| bsp.atlas.as_ref()) {
            visit(atlas.texture.clone(), TextureKind::D2);
        }
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<ReachGame>) {
        let Some(WeatherDraw::Rain { frame }) = cx.game.reach().and_then(|view| view.weather.rain.as_ref()) else { return };
        let view = shelter_view(frame, cx.input.view.position);
        let half = 0.5 * frame.shelter_size();
        let under = self.blockers.iter().filter(|blocker| {
            let sphere = cx.world.sphere(blocker.slot);
            (0..2).all(|axis| (sphere.center[axis] - view.position[axis]).abs() <= half + sphere.radius)
        });
        out.push(RAIN_SLOT, shelter_stage(view, under));
        self.push(frame, out);
    }

    /// The camera may start in a dry cluster: a frame for each kind of rain that
    /// the level has.
    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<ReachGame>) {
        let mut seen = HashSet::new();
        for (row, images) in self.rows.iter().zip(&self.textures) {
            let (Some(row), Some(images)) = (row, images) else { continue };
            let definition = &row.definition;
            let kind = (definition.alpha_blend, definition.disable_collision, images.drop.is_some(), images.splash.is_some());
            if definition.amount <= 0.0 || !seen.insert(kind) {
                continue;
            }
            let mut rain = RainParameters::default();
            rain.accum(Some(definition), 1.0);
            rain.normalize();
            let frame = Arc::new(RainFrame { rain, ..RainFrame::default() });
            if seen.len() == 1 {
                out.push(RAIN_SLOT, shelter_stage(shelter_view(&frame, cx.input.view.position), self.blockers.iter()));
            }
            self.push(&frame, out);
        }
    }
}

impl ReachRain {
    /// The drops and what they do, after the shelter map.
    fn push(&self, frame: &Arc<RainFrame>, out: &mut StageList<ReachGame>) {
        let images = self.images(&frame.rain);
        let pass = Arc::new(RainPass {
            frame: Arc::clone(frame),
            shaders: Arc::clone(&self.shaders),
            noise: self.noise.clone(),
            drop: images.and_then(|images| images.drop.clone()),
            splash: images.and_then(|images| images.splash.clone()),
            rings: self.splash_ripples.clone(),
        });
        let hook = |id, step| StageDesc::hook(id, Arc::new(RainHook { step, pass: Arc::clone(&pass) }));
        if pass.noise.is_none() || self.shaders.simulation.is_none() {
            return;
        }
        out.push(RAIN_SLOT, StageDesc {
            reads: vec![(SHELTER_TARGET, Read::Sample), (NORMAL_TARGET, Read::Sample), (TargetRef::Depth, Read::Sample)],
            ..hook(StageId::Rain, RainStep::Update)
        });
        let over = |color, id, step| StageDesc {
            targets: TargetSet { color: vec![color], depth: Some(TargetRef::Depth), inputs: vec![] },
            depth_read_only: true,
            ..hook(id, step)
        };
        if pass.rings.is_some() && self.shaders.rings.is_some() {
            out.push(RAIN_SLOT, StageDesc {
                reads: vec![(TargetRef::Depth, Read::Sample)],
                ..over(NORMAL_TARGET, StageId::Splashes, RainStep::Rings)
            });
        }
        if pass.drop.is_some() && self.shaders.drops.is_some() {
            out.push(ReachSlot::Splashes, over(TargetRef::Hdr, StageId::Rain, RainStep::Drops));
        }
        if pass.splash.is_some() && self.shaders.splashes.is_some() {
            out.push(ReachSlot::Splashes, over(TargetRef::Hdr, StageId::Splashes, RainStep::Splashes));
        }
    }
}

/// The kit's shaders of the rain. One that is missing leaves its pass out, with
/// a note.
#[derive(Debug)]
struct RainShaders {
    simulation: Option<RainSimulation>,
    drops: Option<HookShader>,
    splashes: Option<HookShader>,
    rings: Option<HookShader>,
}

/// What moves the drops and the splashes (`0x140BAABF0`).
#[derive(Debug)]
struct RainSimulation {
    initialize_drops: HookShader,
    update_drops: HookShader,
    /// For rain that collides with nothing.
    update_open_drops: HookShader,
    initialize_splashes: HookCompute,
    update_splashes: HookCompute,
}

impl RainShaders {
    fn load(cx: &LoadCx<'_>) -> Result<Self, LoadError> {
        let materials = cx.materials()?;
        let noted = |why: String| cx.note(format!("rain: {why}"));
        let shader = |row: EngineShaderId, unfiltered: &'static [&'static str]| HookShader::engine(materials, row, unfiltered).map_err(noted).ok();
        let compute = |shader| HookCompute::engine(materials, shader, &[]).map_err(noted).ok();
        let initialize_drops = shader(REACH_INITIALIZE_RAIN_PARTICLES, &[]);
        let update_drops = shader(REACH_UPDATE_RAIN_PARTICLES, &["shadow_texture", "depth_buffer"]);
        let update_open_drops = shader(REACH_UPDATE_RAIN_PARTICLES_ALBEDO, &[]);
        let initialize_splashes = compute(&REACH_INITIALIZE_SPLASH_PARTICLES);
        let update_splashes = compute(&REACH_UPDATE_SPLASH_PARTICLES);
        let simulation = match (initialize_drops, update_drops, update_open_drops, initialize_splashes, update_splashes) {
            (Some(initialize_drops), Some(update_drops), Some(update_open_drops), Some(initialize_splashes), Some(update_splashes)) => {
                Some(RainSimulation { initialize_drops, update_drops, update_open_drops, initialize_splashes, update_splashes })
            }
            _ => None,
        };
        Ok(Self {
            simulation,
            drops: shader(REACH_RENDER_RAIN_PARTICLES, &[]),
            splashes: shader(REACH_RENDER_SPLASH_PARTICLES, &[]),
            rings: shader(REACH_RENDER_SPLASH_RIPPLES, &["depth_texture"]),
        })
    }
}

/// `m` with its rows as columns: the rain's shaders transpose their matrices.
fn turned(m: &Mat4) -> [f32; 16] {
    std::array::from_fn(|at| m[at % 4][at / 4])
}

/// The constants that `0x140BAA460` makes for all of the rain's shaders.
struct RainConstants {
    center: [f32; 4],
    offset: [f32; 4],
    shadow_proj: [f32; 4],
    shadow_depth: [f32; 4],
    depth: [f32; 4],
    collision: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
    back: [f32; 4],
    eye: [f32; 4],
    drop_tint: [f32; 4],
    splash_tint: [f32; 4],
    ripple: [f32; 4],
    drop: [f32; 4],
    drop_fade: [f32; 4],
    splash: [f32; 4],
    alpha_blend: bool,
    clip: [f32; 16],
    to_previous: [f32; 16],
    to_world: [f32; 16],
    camera: [f32; 16],
}

impl RainConstants {
    fn new(frame: &RainFrame, view: &View) -> Self {
        let rain = &frame.rain;
        let axes = view_frame_of(view);
        let row = |[x, y, z]: [f32; 3], w| [x, y, z, w];
        let [x, y, z] = view.position;
        let [rx, ry, rz] = axes.right;
        let [ux, uy, uz] = axes.up;
        let back = axes.forward.map(|component| -component);
        let [bx, by, bz] = back;
        let size = frame.shelter_size();
        // The targets hold the picture's bottom row first, and these shaders
        // look places up by a clip position: y is turned here.
        let mut clip = view.view_projection();
        for column in &mut clip {
            column[1] = -column[1];
        }
        // A place in the picture and its depth to clip space.
        let from_picture = [[2.0, 0.0, 0.0, 0.0], [0.0, -2.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [-1.0, 1.0, 0.0, 1.0]];
        let to_world = invert(&clip).map_or(MAT4_IDENTITY, |inverse| mat_mul(&inverse, &from_picture));
        let drop_tint = if rain.alpha_blend { rain.tint.map(|channel| channel * rain.alpha_scale * frame.exposure) } else { rain.tint };
        Self {
            center: row(frame.center, rain.density),
            offset: row(frame.offset, 0.0),
            // The map's first row lies at the lowest y, as in all our targets.
            shadow_proj: [size.recip(), size.recip(), 0.5 - x / size, 0.5 - y / size],
            shadow_depth: [-SHELTER_RANGE, frame.shelter_top, 0.0, 0.0],
            // They read a depth that is 0 at the near plane.
            depth: view.inverse_distance().map_or([0.0; 4], |[constant, slope]| [constant + slope, -slope, 0.0, 0.0]),
            collision: [0.5 * rain.collision_range, rain.splash_height, frame.dt * rain.splash_lifetime, 0.0],
            right: row(axes.right, 0.0),
            up: row(axes.up, 0.0),
            back: row(back, 0.0),
            eye: row(view.position, 0.0),
            drop_tint: row(drop_tint, rain.alpha_scale),
            splash_tint: row(rain.splash_tint, rain.splash_alpha),
            ripple: [rain.ripple_max_size, rain.ripple_initial_size, rain.ripple_lifetime, rain.ripple_intensity],
            drop: [rain.size, -0.5 * rain.size, rain.min_aspect, rain.max_aspect],
            drop_fade: [rain.drop_near_fade.max(1.0e-4).recip(), -1.0, 0.5, 0.0],
            splash: [rain.splash_size, -0.5 * rain.splash_size, rain.splash_near_fade.max(1.0e-4).recip(), -1.0],
            alpha_blend: rain.alpha_blend,
            clip: turned(&clip),
            to_previous: turned(&frame.to_previous),
            to_world: turned(&to_world),
            camera: [rx, ux, bx, x, ry, uy, by, y, rz, uz, bz, z, 0.0, 0.0, 0.0, 1.0],
        }
    }

    /// By the shaders' names; the pixel and the vertex stages have their own.
    fn values(&self) -> [(&'static str, UniformValue<'_>); 28] {
        use UniformValue::{Bool, Matrix, Vec4};
        // A corner that the game moves to NaN is not drawn. wgpu may take a NaN
        // for anything: here all four meet in one point far outside the picture.
        const NOWHERE: [f32; 4] = [1.0e30; 4];
        [
            ("center", Vec4(self.center)),
            ("vs_center", Vec4(self.center)),
            ("virtual_offset", Vec4(self.offset)),
            ("vs_virtual_offset", Vec4(self.offset)),
            ("shadow_proj", Vec4(self.shadow_proj)),
            ("vs_shadow_proj", Vec4(self.shadow_proj)),
            ("shadow_depth", Vec4(self.shadow_depth)),
            ("vs_shadow_depth", Vec4(self.shadow_depth)),
            ("rain_depth_constants", Vec4(self.depth)),
            ("splash_collision", Vec4(self.collision)),
            ("camera_x", Vec4(self.right)),
            ("camera_y", Vec4(self.up)),
            ("camera_z", Vec4(self.back)),
            ("camera_position", Vec4(self.eye)),
            ("particle_tint", Vec4(self.drop_tint)),
            ("splash_tint", Vec4(self.splash_tint)),
            ("ripple_constants", Vec4(self.ripple)),
            ("vs_ripple_constants", Vec4(self.ripple)),
            ("particle_alpha_blend", Bool(self.alpha_blend)),
            ("drop_constants", Vec4(self.drop)),
            ("drop_constants2", Vec4(self.drop_fade)),
            ("splash_constants", Vec4(self.splash)),
            ("NaN", Vec4(NOWHERE)),
            ("view_projection", Matrix(&self.clip)),
            ("vs_view_projection", Matrix(&self.clip)),
            ("position_to_previous_position", Matrix(&self.to_previous)),
            ("texcoord_to_world", Matrix(&self.to_world)),
            ("Camera_To_World", Matrix(&self.camera)),
        ]
    }
}

/// What the rain's shaders call the splashes: a place and an age.
const SPLASHES: &str = "g_splash_particle_buffer";

/// The stages of a frame's rain, in their order.
#[derive(Debug, Clone, Copy)]
enum RainStep {
    /// The drops and the splashes one frame on (`0x140BAABF0`).
    Update,
    /// The splashes' rings, into the normals (`0x140BAA250`).
    Rings,
    /// `0x140BA9E60`.
    Drops,
    /// `0x140BA9E60`.
    Splashes,
}

#[derive(Debug)]
struct RainPass {
    frame: Arc<RainFrame>,
    shaders: Arc<RainShaders>,
    noise: Option<RainImage>,
    drop: Option<RainImage>,
    splash: Option<RainImage>,
    rings: Option<RainImage>,
}

#[derive(Debug)]
struct RainHook {
    step: RainStep,
    pass: Arc<RainPass>,
}

/// What a view keeps of its rain.
#[derive(Default)]
struct RainGpu {
    images: HashMap<TextureKey, Arc<CachedTexture>>,
    samplers: SamplerCache,
    particles: Option<RainParticles>,
}

struct RainParticles {
    world: WorldId,
    app_frame: u64,
    time: f64,
    /// The state of the drops, read from one and written to the other: the
    /// height in the box, and whether it falls.
    drops: [wgpu::TextureView; 2],
    current: usize,
    splashes: wgpu::Buffer,
}

impl RainParticles {
    fn new(gpu: &Gpu, world: WorldId) -> Self {
        let drops = || {
            let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("rain drops' state"),
                size: wgpu::Extent3d { width: DROP_SIDE, height: DROP_SIDE, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: DROP_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            texture.create_view(&Default::default())
        };
        let splashes = vec![0_u8; SPLASH_COUNT as usize * size_of::<[f32; 4]>()];
        Self {
            world,
            app_frame: 0,
            time: 0.0,
            drops: [drops(), drops()],
            current: 0,
            splashes: gpu.buffer_with_contents("rain splashes", &splashes, wgpu::BufferUsages::STORAGE),
        }
    }
}

/// The depth alone, to be read by a shader.
pub(super) fn depth_view(depth: &GpuTexture) -> wgpu::TextureView {
    depth.texture.create_view(&wgpu::TextureViewDescriptor { aspect: wgpu::TextureAspect::DepthOnly, ..Default::default() })
}

/// Blend 0 and no depth.
fn drop_state() -> HookState {
    HookState {
        color: Some(wgpu::ColorTargetState { format: DROP_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL }),
        depth: None,
        topology: wgpu::PrimitiveTopology::TriangleStrip,
    }
}

/// The engine's blend 4, a double multiply: what `0x140BA9E60` sets for drops
/// whose rain has no `alpha blend` (blend table `0x140B3FCA0`; the main menu's
/// `rain_title` and `rain_theater`, and `m70_bonus_heavy_rain`). The kit's pixel
/// stage divides such a drop by 32, for a target of the Xbox that multiplied by
/// 32. MCC's target has no scale (`0x140B82960`) and its compiled shader still
/// divides, so there a drop darkens what is behind it to a 32nd, as here.
const DOUBLE_MULTIPLY: wgpu::BlendState = wgpu::BlendState {
    color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Dst, dst_factor: wgpu::BlendFactor::Src, operation: wgpu::BlendOperation::Add },
    alpha: wgpu::BlendComponent::REPLACE,
};

/// Filter mode 6, clamped.
const DROP_SAMPLER: SamplerState = SamplerState { filter: Filter::Anisotropic, anisotropy: 4, ..SamplerState::point_clamp() };
/// Filter mode 0, clamped.
const SPLASH_SAMPLER: SamplerState = SamplerState { filter: Filter::Trilinear, ..SamplerState::point_clamp() };

impl RainPass {
    fn update(&self, cx: &mut HookContext<'_>) -> Result<(), String> {
        let (Some(simulation), Some(noise)) = (&self.shaders.simulation, &self.noise) else { return Ok(()) };
        let shelter = cx.texture(SHELTER_TARGET).view.clone();
        let normal = cx.texture(NORMAL_TARGET).view.clone();
        let depth = depth_view(cx.texture(TargetRef::Depth));
        let gpu = cx.gpu;
        let (world, app_frame, time) = (cx.frame.world, cx.frame.app_frame, self.frame.time);
        let constants = RainConstants::new(&self.frame, &cx.frame.view);
        let uniforms = constants.values();

        let cache = cx.cached(|_| RainGpu::default());
        let noise = noise.uploaded(gpu, &mut cache.images)?;
        let point = cache.samplers.get(gpu, SamplerState::point_clamp());
        let linear = cache.samplers.get(gpu, SamplerState::LINEAR_CLAMP);
        let goes_on = cache.particles.as_ref().is_some_and(|known| {
            known.world == world && known.time <= time && app_frame.checked_sub(known.app_frame).is_some_and(|frames| frames <= 1)
        });
        let particles = cache.particles.get_or_insert_with(|| RainParticles::new(gpu, world));
        if goes_on && particles.app_frame == app_frame {
            return Ok(());
        }
        let before = particles.drops[particles.current].clone();
        particles.current = 1 - particles.current;
        let after = particles.drops[particles.current].clone();
        particles.world = world;
        particles.app_frame = app_frame;
        particles.time = time;
        let splashes = particles.splashes.clone();
        let buffers = [(SPLASHES, &splashes)];

        if !goes_on {
            let textures = [("drop_texture", &noise.view, &*point)];
            fill_drops(gpu, cx.encoder, &simulation.initialize_drops, &before, HookValues { uniforms: &uniforms, textures: &textures, buffers: &[] })?;
        }
        let shader = if self.frame.rain.disable_collision { &simulation.update_open_drops } else { &simulation.update_drops };
        let textures = [
            ("drop_texture", &before, &*point),
            ("shadow_texture", &shelter, &*point),
            ("screen_normal_texture", &normal, &*linear),
            ("depth_buffer", &depth, &*point),
        ];
        let values = HookValues { uniforms: &uniforms, textures: &textures, buffers: &buffers };
        if !goes_on {
            simulation.initialize_splashes.dispatch(gpu, cx.encoder, SPLASH_GROUPS, values)?;
        }
        fill_drops(gpu, cx.encoder, shader, &after, values)?;
        simulation.update_splashes.dispatch(gpu, cx.encoder, SPLASH_GROUPS, values)
    }

    /// What a step draws over the picture; `None` without its shader or its
    /// bitmap.
    fn quads(&self, step: RainStep) -> Option<Quads<'_>> {
        let blend = |alpha_blend| if alpha_blend { wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING } else { DOUBLE_MULTIPLY };
        Some(match step {
            RainStep::Update => return None,
            RainStep::Rings => Quads {
                shader: self.shaders.rings.as_ref()?,
                image: ("splash_texture", self.rings.as_ref()?, SPLASH_SAMPLER),
                target: NORMAL_TARGET,
                blend: wgpu::BlendState::ALPHA_BLENDING,
                write_mask: wgpu::ColorWrites::GREEN.union(wgpu::ColorWrites::BLUE),
                count: SPLASH_COUNT,
            },
            RainStep::Drops => Quads {
                shader: self.shaders.drops.as_ref()?,
                image: ("raindrop_texture", self.drop.as_ref()?, DROP_SAMPLER),
                target: TargetRef::Hdr,
                blend: blend(self.frame.rain.alpha_blend),
                write_mask: wgpu::ColorWrites::COLOR,
                count: DROP_COUNT,
            },
            RainStep::Splashes => Quads {
                shader: self.shaders.splashes.as_ref()?,
                image: ("splash_texture", self.splash.as_ref()?, SPLASH_SAMPLER),
                target: TargetRef::Hdr,
                blend: blend(false),
                write_mask: wgpu::ColorWrites::COLOR,
                count: SPLASH_COUNT,
            },
        })
    }

    fn over(&self, cx: &mut HookContext<'_>, quads: &Quads<'_>) -> Result<(), String> {
        let color = cx.texture(quads.target).clone();
        let depth = cx.texture(TargetRef::Depth).clone();
        let scene = depth_view(&depth);
        let gpu = cx.gpu;
        let constants = RainConstants::new(&self.frame, &cx.frame.view);
        let cache = cx.cached(|_| RainGpu::default());
        let (name, image, sampler) = quads.image;
        let image = image.uploaded(gpu, &mut cache.images)?;
        let sampler = cache.samplers.get(gpu, sampler);
        let point = cache.samplers.get(gpu, SamplerState::point_clamp());
        let Some(particles) = &cache.particles else { return Ok(()) };
        let drops = particles.drops[particles.current].clone();
        let splashes = particles.splashes.clone();
        let values = HookValues {
            uniforms: &constants.values(),
            textures: &[(name, &image.view, &*sampler), ("drop_texture", &drops, &*point), ("depth_texture", &scene, &*point)],
            buffers: &[(SPLASHES, &splashes)],
        };
        let draw = quads.shader.draw(gpu, &quads.state(color.format, depth.format), values)?;
        let mut pass = cx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("rain over the picture"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &color.view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &depth.view, depth_ops: None, stencil_ops: None }),
            ..Default::default()
        });
        draw.set(&mut pass);
        pass.draw(0..4, 0..quads.count);
        Ok(())
    }
}

/// A quad for each particle.
struct Quads<'a> {
    shader: &'a HookShader,
    image: (&'static str, &'a RainImage, SamplerState),
    target: TargetRef,
    blend: wgpu::BlendState,
    write_mask: wgpu::ColorWrites,
    count: u32,
}

impl Quads<'_> {
    /// Tested against the picture's depth, which stays.
    fn state(&self, format: wgpu::TextureFormat, depth: wgpu::TextureFormat) -> HookState {
        HookState {
            color: Some(wgpu::ColorTargetState { format, blend: Some(self.blend), write_mask: self.write_mask }),
            depth: Some(wgpu::DepthStencilState {
                format: depth,
                depth_write_enabled: Some(false),
                depth_compare: Some(DEPTH_COMPARE),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            topology: wgpu::PrimitiveTopology::TriangleStrip,
        }
    }
}

/// Draws the state of every drop into `target`.
fn fill_drops(
    gpu: &Gpu,
    encoder: &mut wgpu::CommandEncoder,
    shader: &HookShader,
    target: &wgpu::TextureView,
    values: HookValues<'_>,
) -> Result<(), String> {
    let draw = shader.draw(gpu, &drop_state(), values)?;
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("rain drops' state"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
        })],
        ..Default::default()
    });
    draw.set(&mut pass);
    pass.draw(0..4, 0..1);
    Ok(())
}

impl FrameHook for RainHook {
    fn warm(&self, gpu: &Gpu, caps: &GraphCaps) {
        let shaders = &self.pass.shaders;
        match self.step {
            RainStep::Update => {
                if let Some(simulation) = &shaders.simulation {
                    simulation.initialize_drops.warm(gpu, &drop_state());
                    let open = self.pass.frame.rain.disable_collision;
                    let update = if open { &simulation.update_open_drops } else { &simulation.update_drops };
                    update.warm(gpu, &drop_state());
                    simulation.initialize_splashes.warm(gpu);
                    simulation.update_splashes.warm(gpu);
                }
            }
            RainStep::Rings | RainStep::Drops | RainStep::Splashes => {
                if let Some(quads) = self.pass.quads(self.step) {
                    let color = if quads.target == NORMAL_TARGET { NORMAL_FORMAT } else { caps.hdr };
                    quads.shader.warm(gpu, &quads.state(color, caps.depth));
                }
            }
        }
    }

    fn record(&self, cx: &mut HookContext<'_>) -> Result<(), String> {
        match self.step {
            RainStep::Update => self.pass.update(cx),
            RainStep::Rings | RainStep::Drops | RainStep::Splashes => match self.pass.quads(self.step) {
                Some(quads) => self.pass.over(cx, &quads),
                None => Ok(()),
            },
        }
    }
}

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
    use blam_shade::interface::{BlockLifetime, texture_binding_name};
    use blam_shade::shader_library::{PassRequest, ShaderLibrary, ShaderLibraryConfig};
    use blam_sim::render::render_view::{mat_vec, reversed_projection};
    use blam_sim::render_methods::shader_files::TagShaderFiles;
    use blam_sim::tag_files::test_kits;

    use super::*;

    /// What the kit's shaders bind is what the passes give them.
    #[test]
    fn the_kits_rain_shaders_take_the_values_of_the_passes() {
        let Some(kit) = test_kits::kit(GameId::HaloReach) else { return };
        let tags = kit.tags();
        let session = ShaderLibrary::new(ShaderLibraryConfig::default()).session(TagShaderFiles::new(&tags));
        let constants = RainConstants::new(&RainFrame::default(), &View::default());
        let given = constants.values().map(|(name, _)| name);
        let shaders: [(EngineShaderId, &[&str]); 6] = [
            (REACH_INITIALIZE_RAIN_PARTICLES, &["drop_texture"]),
            (REACH_UPDATE_RAIN_PARTICLES, &["depth_buffer", "drop_texture", "screen_normal_texture", "shadow_texture"]),
            (REACH_UPDATE_RAIN_PARTICLES_ALBEDO, &["drop_texture"]),
            (REACH_RENDER_RAIN_PARTICLES, &["drop_texture", "raindrop_texture"]),
            (REACH_RENDER_SPLASH_PARTICLES, &["splash_texture"]),
            (REACH_RENDER_SPLASH_RIPPLES, &["depth_texture", "splash_texture"]),
        ];
        for (shader, textures) in shaders {
            let file = shader.row().file;
            let pass = session.pass(&PassRequest::Engine { shader, case: 0 }).unwrap_or_else(|fault| panic!("{file}: {fault:?}"));
            for (_, member) in pass.interface.members().filter(|(lifetime, _)| *lifetime != BlockLifetime::View) {
                assert!(given.contains(&member.name.as_str()), "{file}: nothing gives {}", member.name);
            }
            let mut bound: Vec<&str> = pass.interface.textures.iter().map(|texture| texture_binding_name(&texture.name).1).collect();
            bound.sort_unstable();
            assert_eq!(bound, textures, "{file}");
            assert_eq!(pass.interface.written.len(), usize::from(shader == REACH_UPDATE_RAIN_PARTICLES), "{file}: the splashes");
        }
        for shader in [REACH_INITIALIZE_SPLASH_PARTICLES, REACH_UPDATE_SPLASH_PARTICLES] {
            let program = session.compute(&shader).unwrap_or_else(|fault| panic!("{}: {fault:?}", shader.file));
            assert_eq!(program.interface.written.len(), 1, "{}", shader.file);
            assert_eq!(program.interface.buffers[0].name, SPLASHES);
            for (_, member) in program.interface.members() {
                assert!(given.contains(&member.name.as_str()), "{}: nothing gives {}", shader.file, member.name);
            }
        }
    }

    /// `mul(v, transpose(m))` as the shaders read `m`.
    fn through(m: &[f32; 16], v: [f32; 4]) -> [f32; 4] {
        std::array::from_fn(|row| (0..4).map(|column| m[4 * row + column] * v[column]).sum())
    }

    fn near(a: f32, b: f32, within: f32) {
        assert!((a - b).abs() < within, "{a} is not {b}");
    }

    /// A place in the picture leads back to the point drawn there, and the
    /// targets' first row is the bottom one.
    #[test]
    fn a_point_is_found_again_by_its_place_in_the_picture() {
        let position = [3.0, -2.0, 1.5];
        let forward = [1.0, 0.0, 0.0];
        let view = View {
            position,
            forward,
            view: look_along(position, forward, [0.0, 0.0, 1.0]),
            projection: reversed_projection(1.0, 1.6, 0.1, Some(500.0)),
            size: [800, 500],
            ..View::default()
        };
        let constants = RainConstants::new(&RainFrame::default(), &view);
        let point = [13.0, -1.0, 3.5];
        let [x, y, z, w] = through(&constants.clip, [point[0], point[1], point[2], 1.0]);
        let [u, v] = [0.5 * x / w + 0.5, -0.5 * y / w + 0.5];
        assert!(v > 0.5, "above the middle is past the middle row");
        let back = through(&constants.to_world, [u, v, z / w, 1.0]);
        for axis in 0..3 {
            near(back[axis] / back[3], point[axis], 0.01);
        }
        let distance = (constants.depth[0] + (1.0 - z / w) * constants.depth[1]).recip();
        near(distance, 10.0, 0.01);
    }

    /// The shelter map is drawn where the drops look it up.
    #[test]
    fn the_shelter_map_and_its_look_up_agree() {
        let view = View { position: [10.0, 20.0, 5.0], ..View::default() };
        let rain = RainParameters { occlusion_size: 40.0, ..RainParameters::default() };
        let frame = RainFrame { rain, shelter_top: 165.0, ..RainFrame::default() };
        let constants = RainConstants::new(&frame, &view);
        let [px, py, pz] = [15.0, 32.0, 50.0];
        let [x, y, depth, w] = mat_vec(&shelter_view(&frame, view.position).view_projection(), [px, py, pz, 1.0]);
        assert_eq!(w, 1.0);
        // The first row of a target is the lowest one.
        let drawn = [0.5 + 0.5 * x, 0.5 + 0.5 * y];
        let [sx, sy, ox, oy] = constants.shadow_proj;
        near(drawn[0], px * sx + ox, 1.0e-5);
        near(drawn[1], py * sy + oy, 1.0e-5);
        near(depth * constants.shadow_depth[0] + constants.shadow_depth[1], pz, 1.0e-3);
    }

    #[test]
    fn a_throttled_level_has_no_drops() {
        let rain = RainParameters { amount: 1.0, density: 1.0, size: 1.0, ..RainParameters::default() };
        assert!(drops_fall(&rain, &ThrottleFlags::default()));
        assert!(!drops_fall(&rain, &ThrottleFlags { disable_rain: true, ..ThrottleFlags::default() }));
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
        let (_, first, _) = motion.advance(&view, 4.0, 20.0, velocity, 0.0);
        let (_, next, _) = motion.advance(&view, 4.1, 20.0, velocity, 0.0);
        for axis in 0..3 {
            let expected = wrap(first[axis] + velocity[axis] * 0.1 / 20.0);
            assert!((next[axis] - expected).abs() < 1.0e-6);
        }
        let (_, held, delta) = motion.advance(&view, 4.1, 20.0, velocity, 0.0);
        assert_eq!(held, next);
        assert_eq!(delta, 0.0);
        for axis in 0..3 {
            assert!((motion.streak[axis] - velocity[axis] * 0.1).abs() < 1.0e-5, "the streaks stay");
        }
    }

    /// Past the tag's most the rain keeps up with a camera that falls.
    #[test]
    fn a_falling_camera_takes_the_rain_along() {
        let at = |height: f32| View { position: [0.0, 0.0, height], ..View::default() };
        let fall = |most: f32| {
            let mut motion = RainMotion::default();
            motion.advance(&at(100.0), 1.0, 20.0, [0.0; 3], most);
            motion.advance(&at(95.0), 1.1, 20.0, [0.0; 3], most);
            motion.streak[2]
        };
        near(fall(0.0), -5.0, 1.0e-5);
        near(fall(0.5), -5.0 + 0.5 * 10.0_f32.atan(), 1.0e-5);
        near(fall(1000.0), 0.0, 1.0e-3);
    }
}
