//! Halo 2 atmospheric, sky and patchy fog. The translated pixel shaders share
//! the view's depth-as-color target with weather plates.
//!
//! Vertex side, by the texture coordinates of each pass: `screen_4_stage` for
//! the atmospheric fog (`0x934A40`) and the patchy layers, `screen_3_stage` for
//! the patchy composite (`0x934AD0`), `screen_0_stage` for the sky's.

use std::sync::Arc;

use blam_shade::dxbc::{Library, Role};
use blam_shade::interface::TextureKind;
use blam_shade::shader_library::ShaderSources;
use blam_sim::render::render_patchy_fog_halo2::{PatchyFogDefinition, PatchyFogView, halo2_patchy_fog_load, patchy_fog_draws, render_patchy_fog};
use blam_sim::render::render_view::{View, view_frame_of};
use blam_sim::render_methods::render_method_forms::BitmapUse;
use blam_sim::render_methods::shader_files::TagShaderFiles;
use blam_sim::scenario::scenario_fog_halo2::{Halo2FogLevel, Halo2RenderFog, PatchyFog, fog_rows};
use blam_sim::scenario::scenario_level_assembly::LevelAssembly;
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_tags::math::RealPoint3d;

use crate::cache::texture_table::TextureTable;
use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::rasterizer::rasterizer_sampler_state_cache::{Filter, SamplerState};
use crate::rasterizer::rasterizer_states::BlendKey;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::Halo2Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, ViewContext};
use crate::render::render_layer_filter::Layer;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{Content, DrawOverrides, StageDesc, StageKind, TargetDesc, TargetRef, TextureSlot};
use crate::render::render_view_features::{H2FogView, H2ScreenFog};
use crate::render::screen_postprocess_halo2::{
    BlobQuad, BlobRecipe, BlobVertex, H2BlobMaterial, ScreenCoord, ScreenVertex, TARGET_FORMAT,
    depth_digits, gradient_texture, into_color, into_picture, screen_state, screen_vertex, view_planes,
};
use crate::render::views::game_views::{Halo2Game, Halo2View, Halo2ViewState};
use crate::render_methods::render_method_submit::{DrawContext, EntryName, MaterialPasses, MaterialTexture};

const DEPTH_DIGITS: TargetRef = TargetRef::Frame(TargetId::DepthAsColor);
const PATCHY_LAYERS: TargetRef = TargetRef::Frame(TargetId::PatchyColor);
const ATMOSPHERE: EntryName = EntryName("h2 atmospheric fog");
const SKY: EntryName = EntryName("h2 sky fog");
const NOISE_SAMPLER: SamplerState = SamplerState { filter: Filter::Bilinear, ..SamplerState::wrap() };

const PATCHY_PASSES: [[(Role, EntryName); 2]; 2] = [
    [(Role::FogPatchyLayersUnion, EntryName("h2 patchy fog layers")), (Role::FogPatchyComposite, EntryName("h2 patchy fog"))],
    [(Role::FogPatchyLayersSeparate, EntryName("h2 patchy fog layers separate")), (Role::FogPatchyCompositeLayerDepths, EntryName("h2 patchy fog separate"))],
];

pub(super) fn fog_blend() -> (BlendKey, [f64; 4]) {
    let over = wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::Constant,
        dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
        operation: wgpu::BlendOperation::Add,
    };
    (BlendKey::new(Some(wgpu::BlendState { color: over, alpha: over })), [1.0, 1.0, 1.0, 0.0])
}

pub(super) fn view_fog(cx: &ViewContext<'_>, assembly: &LevelAssembly) -> Option<Halo2RenderFog> {
    fog_at(assembly, cx.visible?.start?, &cx.input.view)
}

pub(super) fn fog_at(assembly: &LevelAssembly, cluster: ClusterReference, view: &View) -> Option<Halo2RenderFog> {
    let level = assembly.halo2()?;
    let [x, y, z] = view.position;
    Some(level.fog.render_fog(cluster.bsp, Some(cluster.cluster), RealPoint3d { x, y, z }, view.forward))
}

fn layers_size([width, height]: [u32; 2]) -> ([u32; 2], [u32; 4]) {
    let size = [(width / 2).max(1), (height / 2).max(1)];
    (size, [0, 0, (size[0] / 2).max(1), (size[1] / 2).max(1)])
}

fn patchy_view(view: &View, time: f32, bounds: (f32, f32)) -> PatchyFogView {
    let (p00, p11) = (view.projection[0][0], view.projection[1][1]);
    PatchyFogView {
        camera: view_frame_of(view),
        forward_z: view.forward[2],
        time,
        z_near: view_planes(view)[0],
        frustum_right: if p00 != 0.0 { 1.0 / p00 } else { 1.0 },
        aspect: if p11 != 0.0 { p00 / p11 } else { 1.0 },
        near: bounds.0,
        far: bounds.1,
    }
}

fn distance_coord([near, far]: [f32; 2], z_far: f32) -> ScreenCoord {
    let range = (far - near).max(1e-4);
    ScreenCoord::constant([z_far / range, 0.0, -near / range])
}

fn composite_vertex(fog: &PatchyFog, z_far: f32, size: [u32; 2]) -> ScreenVertex {
    let mut vertex = ScreenVertex::default();
    vertex.coords[1] = distance_coord([fog.distance.0, fog.distance.1], z_far);
    let half = ScreenCoord::half_texel(size);
    vertex.coords[2] = ScreenCoord { a: half.a.map(|x| x * 0.5), b: half.b.map(|x| x * 0.5), k: half.k.map(|x| x * 0.5) };
    vertex
}

fn screen_fog(fog: &Halo2RenderFog, sky: bool) -> H2ScreenFog {
    H2ScreenFog {
        color: fog.atmospheric.color,
        density: fog.atmospheric.max_density,
        distance: [fog.atmospheric.start, fog.atmospheric.opaque],
        secondary_color: fog.secondary.color,
        secondary_density: fog.secondary.max_density,
        secondary_distance: [fog.secondary.start, fog.secondary.opaque],
        sky_color: if sky { fog.sky_fog_color } else { [0.0; 3] },
        sky_alpha: if sky { fog.sky_fog_alpha } else { 0.0 },
    }
}

fn layer_color(color: [f32; 3], density: f32) -> [f32; 4] {
    let [r, g, b] = color.map(|channel| (channel * density).clamp(0.0, 1.0));
    [r, g, b, density.clamp(0.0, 1.0)]
}

fn sky_color(fog: &H2ScreenFog) -> [f32; 4] {
    let [r, g, b] = fog.sky_color.map(|channel| channel.clamp(0.0, 1.0));
    [r, g, b, fog.sky_alpha.clamp(0.0, 1.0)]
}

struct Noise {
    definition: PatchyFogDefinition,
    images: Vec<MaterialTexture>,
}

pub struct Halo2Fog {
    assembly: Arc<LevelAssembly>,
    quad: Option<BlobQuad>,
    noise: Vec<Noise>,
    atmosphere: bool,
    sky: bool,
    patchy: [Option<[Option<u32>; 4]>; 2],
}

impl Halo2Fog {
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let Some(assembly) = cx.level.map(|level| &level.assembly) else { return Ok(None) };
        let Some(level) = assembly.halo2() else { return Ok(None) };
        let textures = cx.materials()?.textures;
        let noise = load_noise(cx, &level.fog, textures);
        let mut feature = Self { assembly: Arc::clone(assembly), quad: None, noise, atmosphere: false, sky: false, patchy: [None; 2] };
        if let Some(library) = H2BlobMaterial::library(cx) {
            let sources = TagShaderFiles::new(cx.tags);
            let mut passes = Vec::new();
            feature.atmosphere = add(cx, &mut passes, atmosphere_material(&library, &*sources, textures, false)).is_some();
            feature.sky = add(cx, &mut passes, atmosphere_material(&library, &*sources, textures, true)).is_some();
            if let Some(fallback) = feature.noise.first().and_then(|noise| noise.images.first()) {
                for (i, roles) in PATCHY_PASSES.into_iter().enumerate() {
                    let [layers, composite] = roles;
                    let layers = add(cx, &mut passes, patchy_material(&library, &*sources, layers, fallback, false, i != 0));
                    let composite = add(cx, &mut passes, patchy_material(&library, &*sources, composite, fallback, true, i != 0));
                    if let (Some(layers), Some(_)) = (layers, composite) {
                        feature.patchy[i] = Some(std::array::from_fn(|slot| layers.texture_index(slot as u32)));
                    }
                }
            }
            if !passes.is_empty() {
                feature.quad = Some(BlobQuad::new(sink, Layer::Fog, passes));
            }
        }
        Ok(Some(feature))
    }

    fn noise_for(&self, fog: &PatchyFog) -> Option<&Noise> {
        let tag = fog.tag.as_ref()?;
        self.noise.iter().find(|noise| noise.definition.tag.path.eq_ignore_ascii_case(&tag.path))
    }

    fn atmospheric_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo2Game>, warm: bool) {
        let (Some(quad), Some(view)) = (&self.quad, cx.game.halo2()) else { return };
        if self.atmosphere && (warm || view.fog.screen.is_some()) {
            let stage = quad.stage(StageId::AtmosphericFog, ATMOSPHERE, &cx.input.view, into_color(TargetRef::Ldr), &[DEPTH_DIGITS]);
            out.push(Halo2Slot::AtmosphericFog, stage);
        }
        if self.sky && (warm || view.sky.is_some() && view.fog.render.as_ref().is_some_and(|fog| fog.draw_sky_fog)) {
            let stage = quad.stage(StageId::FogScreen, SKY, &cx.input.view, into_picture(), &[]);
            out.push(Halo2Slot::AtmosphericFog, StageDesc { depth_read_only: true, ..stage });
        }
    }

    fn patchy_stages(&self, view: &View, out: &mut StageList<Halo2Game>, slot: Halo2Slot, kind: usize, images: Option<&[MaterialTexture; 4]>) {
        let (Some(quad), Some(bindings)) = (&self.quad, self.patchy[kind]) else { return };
        let [(_, layers), (_, composite)] = PATCHY_PASSES[kind];
        let (_, viewport) = layers_size(view.size);
        let mut stage = quad.stage_within(StageId::PatchyFogLayers, layers, view, Some(viewport), into_color(PATCHY_LAYERS), &[]);
        if let (Some(images), StageKind::Draw(draw)) = (images, &mut stage.kind) {
            let textures = bindings.into_iter().zip(images).filter_map(|(binding, image)| Some((None, TextureSlot::Index(binding?), image.clone()))).collect();
            draw.overrides = Some(Arc::new(DrawOverrides { textures, ..DrawOverrides::default() }));
        }
        out.push(slot, StageDesc { content: Content::Overwrite, ..stage });
        out.push(slot, quad.stage(StageId::PatchyFog, composite, view, into_color(TargetRef::Ldr), &[DEPTH_DIGITS, PATCHY_LAYERS]));
    }
}

impl LayerOutput for Halo2Fog {
    fn rebase(&mut self, at: SceneBase) {
        if let Some(quad) = &mut self.quad {
            quad.rebase(at);
        }
    }
}

impl FrameFeature<Halo2Game> for Halo2Fog {
    fn view(&self, cx: &ViewContext<'_>, state: &mut Halo2ViewState, out: &mut Halo2View) {
        let (Some(mut fog), Some(level)) = (view_fog(cx, &self.assembly), self.assembly.halo2()) else { return };
        let view = &cx.input.view;
        let layer = fog_rows(&fog, view.position, view.forward);
        let eye = (-fog.planar.eye_distance / fog.planar.max_depth.max(1e-4)).clamp(0.0, 1.0);
        let [primary, _, planar_distance, planar_depth] = layer;
        let atmosphere = [primary, planar_depth, planar_distance, [eye, 0.0, fog.atmospheric.max_density, fog.planar.max_density]];
        let screen = fog.screen_fog().then(|| screen_fog(&fog, out.sky.is_some()));
        fog.patchy = render_patchy_fog(&fog, &level.fog);
        if let Some(noise) = self.noise_for(&fog.patchy).filter(|noise| patchy_fog_draws(&fog.patchy) && self.patchy[usize::from(noise.definition.separate_layer_depths)].is_some()) {
            out.patchy.layers = Some(Arc::new(state.light.patchy.update(&noise.definition, &patchy_view(view, cx.time as f32, fog.patchy.distance))));
            out.patchy.below_plane = noise.definition.sort_behind_transparents;
        }
        out.fog = Arc::new(H2FogView {
            atmosphere,
            layer,
            z_far: view_planes(view)[1],
            sky_alpha: if out.sky.is_some() { fog.sky_fog_alpha } else { 0.0 },
            screen,
            render: Some(Arc::new(fog)),
            assembly: Some(Arc::clone(&self.assembly)),
        });
    }

    fn targets(&self, cx: &FrameContext<'_>, targets: &mut Vec<TargetDesc>) {
        if self.patchy.iter().any(Option::is_some) {
            targets.push(TargetDesc::sized(TargetId::PatchyColor, TARGET_FORMAT, layers_size(cx.input.view.size).0));
        }
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo2Game>) {
        self.atmospheric_stages(cx, out, false);
        let Some(view) = cx.game.halo2() else { return };
        let Some(layers) = &view.patchy.layers else { return };
        let Some(noise) = view.fog.render.as_ref().and_then(|fog| self.noise_for(&fog.patchy)) else { return };
        let images = layers.layers.map(|layer| noise.images[layer.frame % noise.images.len()].clone());
        let slot = if view.patchy.below_plane { Halo2Slot::PatchyFogEarly } else { Halo2Slot::PatchyFog };
        self.patchy_stages(&cx.input.view, out, slot, usize::from(noise.definition.separate_layer_depths), Some(&images));
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo2Game>) {
        self.atmospheric_stages(cx, out, true);
        for kind in 0..PATCHY_PASSES.len() {
            self.patchy_stages(&cx.input.view, out, Halo2Slot::PatchyFog, kind, None);
        }
    }

    fn images(&self, _: &FrameContext<'_>, visit: &mut dyn FnMut(MaterialTexture, TextureKind)) {
        for image in self.noise.iter().flat_map(|noise| &noise.images) {
            visit(image.clone(), TextureKind::D2);
        }
    }
}

fn load_noise(cx: &LoadCx<'_>, fog: &Halo2FogLevel, textures: &TextureTable) -> Vec<Noise> {
    let mut noise: Vec<Noise> = Vec::new();
    let atmospheric = fog.palette.iter().filter_map(|row| row.patchy.tag.as_ref());
    let skies = fog.skies.iter().flatten().filter_map(|sky| sky.patchy.as_ref()?.tag.as_ref());
    let planar = fog.planar_palette.iter().flatten().filter_map(|row| row.patchy.as_ref()?.0.tag.as_ref());
    for tag in atmospheric.chain(skies).chain(planar) {
        if noise.iter().any(|noise| noise.definition.tag.path.eq_ignore_ascii_case(&tag.path)) {
            continue;
        }
        let Some(definition) = cx.tags.noted(halo2_patchy_fog_load(cx.tags, tag)) else { continue };
        let map = definition.noise_map.as_ref().and_then(|reference| cx.tags.key(reference).ok())
            .or_else(|| cx.tags.key((b"bitm", r"rasterizer\patchy_fog")).ok());
        let images = map.map(|key| {
            let bitmap = BitmapUse::Tag(key);
            (0..definition.noise_images.max(1) as u32).filter_map(|image| textures.get(cx.tags, &bitmap, image, TextureKind::D2, NOISE_SAMPLER)).collect::<Vec<_>>()
        }).unwrap_or_default();
        if !images.is_empty() {
            noise.push(Noise { definition, images });
        }
    }
    noise
}

fn add(cx: &LoadCx<'_>, passes: &mut Vec<Arc<dyn MaterialPasses>>, material: Result<Arc<H2BlobMaterial>, String>) -> Option<Arc<H2BlobMaterial>> {
    match material {
        Ok(material) => {
            passes.push(material.clone());
            Some(material)
        }
        Err(why) => {
            cx.note(why);
            None
        }
    }
}

fn atmosphere_material(library: &Library, sources: &dyn ShaderSources, textures: &TextureTable, sky: bool) -> Result<Arc<H2BlobMaterial>, String> {
    let vertex = screen_vertex(sources, if sky { 0 } else { 4 })?;
    let (blend, constant) = fog_blend();
    let (role, entry, compare, constants): (_, _, _, &[_]) = if sky {
        (Role::FogSky, SKY, wgpu::CompareFunction::GreaterEqual, &["fog_sky_color"])
    } else {
        (Role::FogAtmospheric, ATMOSPHERE, wgpu::CompareFunction::Always, &["fog_atmospheric_color", "fog_atmospheric_secondary_color", "fog_sky_color"])
    };
    H2BlobMaterial::new(library, role, BlobRecipe {
        entry,
        vertex: BlobVertex::Screen(&vertex),
        state: screen_state(blend, compare),
        blend_constant: Some(constant),
        texture: &|slot| if slot == 0 { depth_digits() } else { gradient_texture(textures) },
        constants,
        values: Arc::new(move |draw, rows| {
            let Some(view) = draw.frame.game.halo2() else { return };
            if sky {
                if let Some(fog) = &view.fog.render {
                    rows.constant(0, &sky_color(&screen_fog(fog, true)));
                }
                rows.screen(&ScreenVertex::default());
            } else if let Some(fog) = &view.fog.screen {
                rows.constant(0, &layer_color(fog.color, fog.density));
                rows.constant(1, &layer_color(fog.secondary_color, fog.secondary_density));
                rows.constant(2, &sky_color(fog));
                let mut vertex = ScreenVertex::default();
                vertex.coords[1] = distance_coord(fog.distance, view.fog.z_far);
                vertex.coords[2] = distance_coord(fog.secondary_distance, view.fog.z_far);
                vertex.coords[3] = ScreenCoord::half_texel(draw.view.size);
                rows.screen(&vertex);
            }
        }),
    })
}

fn patchy_material(library: &Library, sources: &dyn ShaderSources, (role, entry): (Role, EntryName), noise: &MaterialTexture, composite: bool, separate: bool) -> Result<Arc<H2BlobMaterial>, String> {
    let vertex = screen_vertex(sources, if composite { 3 } else { 4 })?;
    let (blend, constant) = fog_blend();
    let constants: &[_] = match (composite, separate) {
        (false, _) => &["layers"],
        (true, false) => &["patchy_color", "min_density", "max_density"],
        (true, true) => &["patchy_color", "min_density", "max_density", "layer_depths"],
    };
    H2BlobMaterial::new(library, role, BlobRecipe {
        entry,
        vertex: BlobVertex::Screen(&vertex),
        state: screen_state(if composite { blend } else { BlendKey::NONE }, wgpu::CompareFunction::Always),
        blend_constant: composite.then_some(constant),
        texture: &|slot| match (composite, slot) {
            (false, _) => noise.clone(),
            (true, 0) => depth_digits(),
            (true, _) => MaterialTexture::frame(PATCHY_LAYERS, SamplerState::LINEAR_CLAMP),
        },
        constants,
        values: Arc::new(move |draw: &DrawContext<'_>, rows| {
            let Some(view) = draw.frame.game.halo2() else { return };
            let (Some(fog), Some(layers)) = (&view.fog.render, &view.patchy.layers) else { return };
            let fog = &fog.patchy;
            if composite {
                let [r, g, b] = fog.color;
                rows.constant(0, &[r, g, b, 1.0]);
                rows.constant(1, &[fog.density.0.clamp(0.0, 1.0)]);
                rows.constant(2, &[fog.density.1.clamp(0.0, 1.0)]);
                if separate {
                    rows.constant(3, &layers.layer_depths());
                }
                rows.screen(&composite_vertex(fog, view.fog.z_far, draw.view.size));
            } else {
                let mut vertex = ScreenVertex::default();
                for (i, coord) in vertex.coords.iter_mut().take(4).enumerate() {
                    let (a, b, k) = layers.texcoord(i);
                    *coord = ScreenCoord { a: [a[0], a[1], 0.0], b: [b[0], b[1], 0.0], k: [k[0], k[1], 0.0] };
                }
                rows.constant(0, layers.layers.map(|layer| layer.constant).as_flattened());
                rows.screen(&vertex);
            }
        }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::camera::camera_rules::CameraRules;
    use blam_sim::camera::flying_camera::FlyingCamera;
    use blam_sim::render::render_patchy_fog_halo2::PatchyFogState;

    #[test]
    fn composite_samples_the_drawn_quarter_and_the_views_depth_range() {
        assert_eq!(layers_size([1280, 720]), ([640, 360], [0, 0, 320, 180]));
        let fog = PatchyFog { distance: (10.0, 110.0), ..PatchyFog::default() };
        let vertex = composite_vertex(&fog, 1024.0, [1280, 720]);
        let uv = vertex.coords[2].at([1.0, 1.0]);
        assert!((uv[0] - (0.5 + 0.25 / 1280.0)).abs() < 1e-6);
        let depth = vertex.coords[1].at([0.3, 0.6]);
        assert!(((60.0 / 1024.0) * depth[0] + depth[2] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn a_level_yaw_does_not_rotate_patchy_noise() {
        let camera = FlyingCamera { pitch: 0.0, ..FlyingCamera::default() };
        let turned = FlyingCamera { yaw: camera.yaw + 0.4, ..camera };
        let def = PatchyFogDefinition { rotation_multiplier: 1.0, ..PatchyFogDefinition::default() };
        let mut state = PatchyFogState::default();
        for camera in [camera, turned] {
            let view = camera.view(&CameraRules::HALO2, [640, 480]);
            let input = patchy_view(&view, 0.0, (2.0, 40.0));
            assert!((input.z_near - CameraRules::HALO2.near).abs() < 1e-5);
            state.update(&def, &input);
        }
        assert!(state.angle.abs() < 1e-4);
    }

    /// 06a's `sentinelhq_1b`: its clusters take `interior_atmos_fog_med` or
    /// `_short`, whose patchy fog is `research_indoor_fog`. From the first
    /// structure centre whose fog draws patchy fog, the frame draws the
    /// layers right before the composite, on the side of the transparents
    /// the tag names, and the fog changes the picture. The control: the
    /// composite with no quad gives the picture without patchy fog back.
    mod kit {
        use std::sync::Arc;

        use blam_sim::camera::flying_camera::FlyingCamera;
        use blam_sim::game::game_rules::GameRules;
        use blam_sim::scenario::scenario_zone_sets::BspSelection;
        use blam_sim::structures::cluster_partitions::engine_point;
        use blam_tags::game::GameId;

        use crate::harness::gates::compare;
        use crate::harness::world_shot::WorldShot;
        use crate::render::render_frame_ids::StageId;
        use crate::render::render_instance::DrawableTags;
        use crate::render::render_stages::StageView;
        use crate::render::render_visibility::VisibleSet;
        use crate::render::render_world::WorldRef;

        const SIZE: [u32; 2] = [640, 360];
        const LSB: f32 = 1.0 / 255.0;
        const PATCHY: [StageId; 2] = [StageId::PatchyFogLayers, StageId::PatchyFog];

        #[test]
        fn sentinelwalls_06a_draws_its_patchy_fog() {
            let game = GameId::Halo2;
            let scenario = r"scenarios\solo\06a_sentinelwalls\06a_sentinelwalls";
            let Some(mut shot) = WorldShot::level(game, scenario, Some(BspSelection::SingleBsp(1))) else { return };
            let centres: Vec<[f32; 3]> = {
                let world = &shot.preview.world;
                let world = WorldRef { assets: &world.assets, instances: &world.instances, objects: &world.objects };
                (0..world.instances.len() as u32)
                    .filter(|&slot| world.instance(slot).tags.intersects(DrawableTags::STRUCTURE))
                    .map(|slot| world.sphere(slot).center)
                    .collect()
            };
            let rules = GameRules::of(Some(game)).camera;
            let chosen = centres.into_iter().take(400).find_map(|centre| {
                let camera = FlyingCamera { position: engine_point(centre), ..FlyingCamera::default() };
                let input = shot.input(camera.view(rules, SIZE));
                let frame = shot.frame(&input);
                frame.stages.stages.iter().any(|stage| stage.id == StageId::PatchyFog).then_some(input)
            });
            let input = chosen.unwrap_or_else(|| panic!("{scenario}: no structure centre sees patchy fog"));
            let with = shot.draw(&input);
            assert!(with.stats.pipelines_failed == 0 && with.stats.errors.is_empty(), "{scenario}: {:?}", with.stats.errors);
            let ids: Vec<StageId> = with.frame.stages.stages.iter().map(|stage| stage.id).collect();
            let at = |id: StageId| ids.iter().position(|known| *known == id);
            let (layers, composite) = (at(StageId::PatchyFogLayers).expect("the layers"), at(StageId::PatchyFog).expect("the composite"));
            assert_eq!(composite, layers + 1, "{scenario}: {ids:?}");
            let behind = with.frame.game.halo2().expect("a Halo 2 view").patchy.below_plane;
            if let Some(transparents) = at(StageId::Transparents) {
                assert_eq!(composite < transparents, behind, "{scenario}: the patchy fog is on the wrong side of the transparents: {ids:?}");
            }

            let without = shot.draw_changed(&input, |frame| frame.stages.stages.retain(|stage| !PATCHY.contains(&stage.id)));
            assert!(compare(&with.ldr, &without.ldr, LSB).differing > 0, "{scenario}: the patchy fog changed nothing");
            let empty = shot.draw_changed(&input, |frame| {
                for stage in frame.stages.stages.iter_mut().filter(|stage| stage.id == StageId::PatchyFog) {
                    if let Some(own) = stage.view.as_mut() {
                        *own = Arc::new(StageView { view: own.view, visible: Some(VisibleSet::default()), viewport: own.viewport });
                    }
                }
            });
            assert_eq!(compare(&empty.ldr, &without.ldr, LSB).differing, 0, "{scenario}: a composite with nothing to draw changed the picture");
        }
    }
}
