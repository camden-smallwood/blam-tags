//! A world without game shader programs: structure, placed models, loose meshes
//! and the level's diagnostic colorings all use the same frame. The models of
//! the 1999 Halo CE tools have it with their game's look too, which is a matter
//! of its passes alone ([`render_speartest`](crate::render::render_speartest)).

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_sim::animations::animation_pose::WeightRule;
use blam_sim::models::models::{BatchOutline, LoadedRenderModel, RenderModelBatch, RenderModelLayer};
use blam_sim::models::render_models::render_model_geometry;
use blam_sim::objects::object_placement::ObjectIndex;
use blam_sim::render_methods::material_resolve::slots::TextureSlot as SurfaceSlot;
use blam_sim::render_methods::material_resolve::textures::MaterialTextures;
use blam_sim::render_methods::material_speartest::{SpeartestMap, SpeartestMaterials};
use blam_sim::render_methods::surface_shader::surface_slots;
use blam_sim::scenario::scenario_sky::visible_sky;
use blam_sim::scenario::scenario_zone_state::Level;
use blam_sim::structures::instance_collector::CollectorRules;
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::tag_files::object_load::{LayerMask, visible_batches};
use blam_sim::visibility::visibility_collection::{CameraClusterState, FadeRange};
use blam_tags::game::GameId;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use blam_tags::math::real_math::Aabb;
use blam_tags::{TagLoadError, TagReferenceAt};

use crate::cache::texture_table::TextureTable;
use crate::main::preview_load::{GameLoad, LayerOutput, LayerOutputs, LayerSpec, LoadCx, LoadError, ScenePart};
use crate::objects::cloth::ClothLayer;
use crate::rasterizer::rasterizer_states::CullKey;
use crate::rasterizer::{DEPTH_CLEAR, PassState};
use crate::render::render_debug::{overlay_stages, overlay_target};
use crate::render::render_debug_structure::{DebugColor, material_color};
use crate::effects::effect_feed::EffectLayer;
use crate::objects::antennas::antenna_layer;
use crate::render::render_flares::FlareFeature;
use crate::render::render_frame_ids::StageId;
use crate::render::render_game_frame::{ExposureRule, FrameContext, GameFrame, StepContext, ViewContext};
use crate::render::render_instance::{DrawableTags, Instance, InstanceLighting, PartChoice, PickId};
use crate::render::render_layer_filter::{AvailableLayers, Layer, LevelLayers, hide_layers};
use crate::render::render_mesh::{MeshDesc, MeshId, MeshPart, PartKind, SortPoint};
use crate::render::render_object_model::place_instanced_preview;
use crate::render::render_plain::{
    BACKGROUND, DARK_WIRE, DEPTH, ENCODE, LINES, MATERIAL, NativePlainPasses, PALETTE, PlainMaterial, SOLID, TEXTURED_DEPTH, WIRE, depth_state,
    level_layout, object_layout, opaque_state, transparent_state, wire_state,
};
use crate::render::render_scene::Scene;
use crate::render::render_speartest::{MAPS, STORED_DARK_WIRE, STORED_WIRE, SpeartestPasses};
use crate::render::render_scene_patch::{EditReport, WorldEditor};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_sky::{keep_visible_sky, skies_of};
use crate::render::render_stages::{
    ClearValues, Content, DrawOrder, DrawOverrides, DrawStage, FrameDesc, FullScreenShader, FullScreenStage, HdrFormat,
    PassFilter, Select, StageDesc, TargetRef, TargetSet, TextureSlot,
};
use crate::render::render_structure::{InstanceOrigin, MeshOrigin, SceneOrigins, StructureCluster, StructureLayer, transform_of};
use crate::render::render_studio::{Backdrop, RenderMode};
use crate::render::render_visibility::{VisibleLevel, WalkLimit, walk_level};
use crate::render::render_world::{SimWorld, WorldKind};
use crate::render::views::game_views::Halo4View;
use crate::render::views::render_view_frame::{ExposureValue, GameView, GameViewState};
use crate::render_methods::material_build::baked_sampler;
use crate::render_methods::render_method_submit::{EntryName, MaterialEntry, MaterialId, MaterialPasses, MaterialTexture};

pub(crate) struct PlainLoad;
pub(crate) static PLAIN_LOAD: PlainLoad = PlainLoad;

const STRUCTURE: LayerSpec = LayerSpec { name: "structure", needs: &[], build: build_structure };
const MODELS: LayerSpec = LayerSpec { name: "objects", needs: &[], build: build_objects };
const CARRIED: LayerSpec = LayerSpec { name: "carried", needs: &[], build: build_carried };
const FLARES: LayerSpec = LayerSpec { name: "flares", needs: &[], build: build_flares };

impl GameLoad for PlainLoad {
    fn layers(&self, kind: WorldKind) -> &'static [LayerSpec] {
        match kind {
            WorldKind::Level => &[STRUCTURE, MODELS],
            WorldKind::Object => &[MODELS, CARRIED, FLARES],
        }
    }

    fn finish(&self, cx: &LoadCx<'_>, scene: &mut Scene, mut outputs: LayerOutputs) -> Result<Box<dyn GameFrame>, LoadError> {
        let mask = scene.instances.iter().fold(0, |mask, row| mask | row.layer.bit());
        let transparent = scene.meshes.iter().any(|mesh| mesh.desc.parts.iter().any(|part| part.kind != PartKind::Opaque));
        let mask = if transparent { mask | Layer::Transparents.bit() } else { mask };
        let skies = cx.level.and_then(|loaded| PlainSkies::of(&loaded.level, cx, scene));
        let cloth = outputs.take::<ClothLayer>(MODELS.name);
        let flares = outputs.take::<FlareFeature>(FLARES.name);
        let carried = outputs.take::<EffectLayer>(CARRIED.name);
        Ok(Box::new(PlainFrame { game: cx.game, kind: cx.kind, speartest: draws_speartest(cx), layers: AvailableLayers { mask, visr: false }, skies, cloth, sprites: SpeartestSprites { flares, carried } }))
    }
}

pub struct PlainFrame {
    game: Option<GameId>,
    kind: WorldKind,
    layers: AvailableLayers,
    /// The textured looks are the 1999 Halo CE's own.
    speartest: bool,
    skies: Option<PlainSkies>,
    /// The sheets objects wear, moved as with game shaders.
    cloth: Option<ClothLayer>,
    sprites: SpeartestSprites,
}

/// What hangs on an object, where the textured looks are the 1999 Halo CE's.
struct SpeartestSprites {
    /// Of its lights.
    flares: Option<FlareFeature>,
    /// Its glows and what its effects let go of.
    carried: Option<EffectLayer>,
}

struct PlainSkies {
    level: Level,
    slots: Vec<(u16, Vec<u32>)>,
}

impl PlainSkies {
    fn of(level: &Level, cx: &LoadCx<'_>, scene: &Scene) -> Option<Self> {
        let skies = skies_of(level, cx.states.objects());
        if skies.is_empty() {
            return None;
        }
        let mut by_object = HashMap::<ObjectIndex, Vec<u32>>::new();
        for (slot, row) in (0u32..).zip(&scene.instances) {
            if let Some(object) = row.object.filter(|_| row.layer == Layer::Sky) {
                by_object.entry(object).or_default().push(slot);
            }
        }
        let slots = skies.into_iter().map(|(sky, objects)| {
            let slots = objects.into_iter().filter_map(|object| by_object.remove(&object)).flatten().collect();
            (sky, slots)
        }).collect();
        Some(Self { level: level.clone(), slots })
    }

    fn keep(&self, cx: &ViewContext<'_>, visible: &mut VisibleLevel) {
        let scenario = &self.level.scenario;
        let sky = match scenario.game {
            GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach => visible_sky(&self.level, &visible.clusters),
            GameId::Halo4 | GameId::Halo2Amp => visible
                .start
                .map(|cluster| cluster.bsp)
                .or_else(|| self.level.bsps.first().map(|bsp| bsp.index))
                .and_then(|bsp| scenario.bsps.get(usize::from(bsp))?.default_sky),
            GameId::HaloCe | GameId::Halo2 | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => return,
        };
        let filter = visible.set.occluder_filter.clone();
        keep_visible_sky(&mut visible.set, &self.slots, sky);
        visible.set.occluder_filter = filter;
        visible.set.instances.retain(|(slot, _)| cx.input.shows(cx.world, *slot));
    }
}

impl GameFrame for PlainFrame {
    fn step(&mut self, cx: &StepContext<'_>, sim: &mut SimWorld) {
        if let Some(cloth) = &mut self.cloth {
            cloth.follow(cx.world, sim);
        }
    }

    fn visible(&self, cx: &ViewContext<'_>, cluster: &mut CameraClusterState, _: &mut GameViewState) -> VisibleLevel {
        let mut visible = walk_level(cx, cluster, |_| WalkLimit::default());
        if let Some(skies) = &self.skies {
            skies.keep(cx, &mut visible);
        }
        cx.world.assets.sheets.leave_out(&mut visible.set.instances, cx.world.objects);
        hide_layers(&mut visible, cx.world, cx.input.layers);
        visible
    }

    fn view(&self, cx: &ViewContext<'_>, _: &VisibleLevel, _: &mut GameViewState, _: ExposureValue) -> GameView {
        match self.game {
            Some(GameId::HaloCe) => GameView::Halo1(Box::default()),
            Some(GameId::Halo2) => GameView::Halo2(Box::default()),
            Some(GameId::Halo3 | GameId::Halo3Odst) => GameView::Halo3(Box::default()),
            Some(GameId::HaloReach) => GameView::Reach(Box::default()),
            Some(GameId::Halo4 | GameId::Halo2Amp | GameId::Halo5 | GameId::HaloCeSpeartest | GameId::CampaignEvolved) | None => {
                let flares = self.sprites.flares.as_ref().map(|flares| flares.view_of(cx, None, 0.0, None)).unwrap_or_default();
                GameView::Halo4(Box::new(Halo4View { flares, ..Halo4View::default() }))
            }
        }
    }

    fn frame(&self, cx: &FrameContext<'_>) -> FrameDesc {
        match self.kind {
            WorldKind::Level => plain_level_frame(cx, cx.input.color.unwrap_or_default()),
            WorldKind::Object => {
                let mode = cx.input.studio.as_ref().map_or(RenderMode::Textured, |studio| studio.mode);
                if self.speartest && mode.uses_textures() {
                    speartest_picture(cx, &self.sprites, mode.draws_wireframe(), false)
                } else {
                    picture(cx, SOLID, mode, false)
                }
            }
        }
    }

    fn warm(&self, cx: &FrameContext<'_>, _: &mut dyn FnMut(MaterialTexture, TextureKind)) -> FrameDesc {
        match (self.kind, cx.input.color) {
            (WorldKind::Level, Some(color)) if color != DebugColor::Game => plain_level_frame(cx, color),
            (WorldKind::Level, _) => picture(cx, MATERIAL, RenderMode::Solid, true),
            (WorldKind::Object, _) => {
                let mut frame = picture(cx, SOLID, RenderMode::TexturedWireframe, true);
                if self.speartest {
                    frame.stages.extend(speartest_picture(cx, &self.sprites, true, true).stages);
                }
                frame
            }
        }
    }

    fn exposure_rule(&self) -> Option<Box<dyn ExposureRule>> { None }

    fn new_view_state(&self) -> GameViewState {
        match self.game {
            Some(GameId::HaloCe) => GameViewState::Halo1(Box::default()),
            Some(GameId::Halo2) => GameViewState::Halo2(Box::default()),
            Some(GameId::Halo3 | GameId::Halo3Odst) => GameViewState::Halo3(Box::default()),
            Some(GameId::HaloReach) => GameViewState::Reach(Box::default()),
            Some(GameId::Halo4 | GameId::Halo2Amp | GameId::Halo5 | GameId::HaloCeSpeartest | GameId::CampaignEvolved) | None => GameViewState::Halo4(Box::default()),
        }
    }

    fn editor(&self) -> Option<Arc<dyn WorldEditor>> { None }
    fn layers(&self) -> AvailableLayers { self.layers }
    fn edited(&mut self, _: &StepContext<'_>, _: &EditReport) {}
    fn notes(&self) -> Vec<String> { Vec::new() }
}

pub fn plain_level_frame(cx: &FrameContext<'_>, color: DebugColor) -> FrameDesc {
    let entry = match color {
        DebugColor::Game => MATERIAL,
        DebugColor::FlatPart => SOLID,
        DebugColor::Palette(_) | DebugColor::Pvs => PALETTE,
        DebugColor::LightmapChecker | DebugColor::Cluster => color.plain().entry(),
    };
    picture(cx, entry, RenderMode::Solid, false)
}

/// Opaque geometry covers the grid; transparent geometry blends over it.
fn picture(cx: &FrameContext<'_>, entry: EntryName, mode: RenderMode, warm: bool) -> FrameDesc {
    let studio = cx.input.studio.as_deref();
    let (background, dark_wire) = match studio.map(|studio| studio.backdrop) {
        Some(Backdrop::Theme([r, g, b])) => {
            let light = [r, g, b].map(linear);
            ([f64::from(light[0]), f64::from(light[1]), f64::from(light[2]), 0.0], r * 0.2126 + g * 0.7152 + b * 0.0722 > 0.5)
        }
        Some(Backdrop::Clear) => ([0.0; 4], false),
        None => (BACKGROUND, false),
    };
    let entries = if warm { &[MATERIAL, SOLID][..] } else if mode.uses_textures() { &[MATERIAL] } else { std::slice::from_ref(&entry) };
    let layers = if warm { LevelLayers::ALL_ON } else { cx.input.layers };
    let cull = if studio.is_some_and(|studio| !studio.switches.back_faces) { CullKey::BACK } else { CullKey::NONE };
    let with_cull = |state| Some(PassState { cull, ..state });
    let depth = TargetSet { depth: Some(TargetRef::Depth), ..TargetSet::default() };
    let light = TargetSet { color: vec![TargetRef::Hdr], ..depth.clone() };
    let mut stages = Vec::new();
    let overlays = overlay_stages(cx, TargetRef::Hdr);
    let depth_entry = if entries.contains(&MATERIAL) { TEXTURED_DEPTH } else { DEPTH };
    // The wireframe shading has no fill to hide the far side: its depth is
    // only cleared, so every edge it does not cull draws.
    let mut prepass = if warm || mode.draws_shading() {
        draw(StageId::PlainDepth, depth_entry, PassFilter::Opaque, DrawOrder::FrontToBack, depth, with_cull(depth_state()), None)
    } else {
        StageDesc { targets: depth, ..StageDesc::clear(StageId::PlainDepth) }
    };
    prepass.clear = Some(ClearValues { depth: Some(DEPTH_CLEAR), ..ClearValues::default() });
    stages.push(prepass);
    if warm && depth_entry == TEXTURED_DEPTH {
        let targets = TargetSet { depth: Some(TargetRef::Depth), ..TargetSet::default() };
        stages.push(draw(StageId::PlainDepth, DEPTH, PassFilter::Opaque, DrawOrder::FrontToBack, targets, with_cull(depth_state()), None));
    }
    stages.push(StageDesc {
        targets: TargetSet { depth: None, ..light.clone() },
        clear: Some(ClearValues { color: Some(background), ..ClearValues::default() }),
        ..StageDesc::clear(StageId::PlainOpaque)
    });
    let palette = (entry == PALETTE).then(|| palette_override(cx)).flatten();
    if mode.draws_shading() {
        for &entry in entries {
            stages.push(draw(StageId::PlainOpaque, entry, PassFilter::Opaque, DrawOrder::StateSorted, light.clone(), with_cull(opaque_state()), palette.clone()));
        }
    }
    stages.extend(overlays.under);
    if layers.shown(Layer::Transparents) && mode.draws_shading() {
        for kind in [PartKind::TransparentAsDecal, PartKind::Transparent, PartKind::ShadowedTransparent] {
            for &entry in entries {
                stages.push(draw(StageId::PlainTransparents, entry, PassFilter::Only(kind), DrawOrder::BackToFront, light.clone(), with_cull(transparent_state()), palette.clone()));
            }
        }
    }
    if mode.draws_wireframe() {
        let pass = if layers.shown(Layer::Transparents) { PassFilter::All } else { PassFilter::Opaque };
        if warm || !dark_wire {
            stages.push(draw(StageId::Wireframe, WIRE, pass, DrawOrder::StateSorted, light.clone(), with_cull(wire_state()), None));
        }
        if warm || dark_wire {
            stages.push(draw(StageId::Wireframe, DARK_WIRE, pass, DrawOrder::StateSorted, light.clone(), with_cull(wire_state()), None));
        }
    }
    if cx.world.assets.kind == WorldKind::Object {
        stages.push(draw(StageId::Wireframe, LINES, PassFilter::Opaque, DrawOrder::StateSorted, light, None, None));
    }
    stages.push(StageDesc {
        targets: TargetSet { color: vec![TargetRef::Ldr], depth: None, inputs: vec![TargetRef::Hdr] },
        content: Content::Overwrite,
        ..StageDesc::full_screen(StageId::PlainEncode, FullScreenStage { shader: FullScreenShader::One(ENCODE.id()), constants: None })
    });
    stages.extend(overlays.over);
    FrameDesc { targets: overlay_target(cx).into_iter().collect(), stages, shaders: vec![Arc::clone(&ENCODE)], hdr: HdrFormat::Wide, ..FrameDesc::default() }
}

/// Without game shaders nothing an object's light does is drawn, in any game.
fn build_flares(cx: &LoadCx<'_>) -> Result<ScenePart, LoadError> {
    let mut sink = SceneSink::default();
    let flares = if draws_speartest(cx) { FlareFeature::load(cx, &mut sink)? } else { None };
    Ok(sink.into_part(flares.map(|flares| Box::new(flares) as Box<dyn LayerOutput>)))
}

fn build_carried(cx: &LoadCx<'_>) -> Result<ScenePart, LoadError> {
    let mut sink = SceneSink::default();
    let carried = if draws_speartest(cx) { antenna_layer(cx, &mut sink) } else { None };
    Ok(sink.into_part(carried.map(|carried| Box::new(carried) as Box<dyn LayerOutput>)))
}

/// Whether the world's models draw as the 1999 Halo CE draws them.
fn draws_speartest(cx: &LoadCx<'_>) -> bool {
    cx.game == Some(GameId::HaloCeSpeartest) && cx.kind == WorldKind::Object && cx.options.game_shaders
}

/// The 1999 Halo CE's picture of a model: the maps of what is opaque one over
/// the other, then what blends, from the back to the front, the glows and
/// particles, and the flares of its lights. It draws stored values into the 8-bit picture.
fn speartest_picture(cx: &FrameContext<'_>, sprites: &SpeartestSprites, wireframe: bool, warm: bool) -> FrameDesc {
    let background = match cx.input.studio.as_ref().map(|studio| studio.backdrop) {
        Some(Backdrop::Theme(color)) => color,
        Some(Backdrop::Clear) => [0.0; 3],
        None => BACKGROUND.first_chunk::<3>().map_or([0.0; 3], |light| light.map(|light| encoded(light as f32))),
    };
    let [red, green, blue] = background;
    let dark_wire = red * 0.2126 + green * 0.7152 + blue * 0.0722 > 0.5;
    let layers = if warm { LevelLayers::ALL_ON } else { cx.input.layers };
    let targets = TargetSet { color: vec![TargetRef::Ldr], depth: Some(TargetRef::Depth), ..TargetSet::default() };
    let overlays = overlay_stages(cx, TargetRef::Ldr);
    let mut stages = vec![StageDesc {
        targets: targets.clone(),
        clear: Some(ClearValues {
            color: Some([f64::from(red), f64::from(green), f64::from(blue), 0.0]),
            depth: Some(DEPTH_CLEAR),
            ..ClearValues::default()
        }),
        ..StageDesc::clear(StageId::PlainOpaque)
    }];
    for map in MAPS {
        stages.push(draw(StageId::PlainOpaque, map, PassFilter::Opaque, DrawOrder::StateSorted, targets.clone(), None, None));
    }
    stages.extend(overlays.under);
    if layers.shown(Layer::Transparents) {
        stages.push(draw(StageId::PlainTransparents, MAPS[0], PassFilter::Only(PartKind::Transparent), DrawOrder::BackToFront, targets.clone(), None, None));
    }
    if layers.shown(Layer::Particles) {
        stages.extend(sprites.carried.as_ref().and_then(|carried| carried.plain_stage(cx)));
    }
    if layers.shown(Layer::Flares)
        && let (Some(flares), GameView::Halo4(view)) = (&sprites.flares, cx.game)
    {
        stages.extend(flares.draw_stage(&view.flares, &cx.input.view, TargetRef::Ldr, warm));
    }
    if wireframe {
        let pass = if layers.shown(Layer::Transparents) { PassFilter::All } else { PassFilter::Opaque };
        for (entry, dark) in [(STORED_WIRE, false), (STORED_DARK_WIRE, true)] {
            if warm || dark == dark_wire {
                stages.push(draw(StageId::Wireframe, entry, pass, DrawOrder::StateSorted, targets.clone(), None, None));
            }
        }
    }
    stages.extend(overlays.over);
    FrameDesc { targets: overlay_target(cx).into_iter().collect(), stages, ..FrameDesc::default() }
}

fn draw(
    id: StageId, entry: EntryName, pass: PassFilter, order: DrawOrder, targets: TargetSet, state_override: Option<PassState>,
    overrides: Option<Arc<DrawOverrides>>,
) -> StageDesc {
    let tags = DrawableTags::STRUCTURE.union(DrawableTags::INSTANCE).union(DrawableTags::OBJECT).union(DrawableTags::SKY);
    StageDesc { targets, ..StageDesc::draw(id, DrawStage { select: Select { tags, pass }, entry, order, state_override, overrides, ..DrawStage::default() }) }
}

fn linear(channel: f32) -> f32 {
    if channel <= 0.04045 { channel / 12.92 } else { ((channel + 0.055) / 1.055).powf(2.4) }
}

fn encoded(light: f32) -> f32 {
    if light <= 0.0031308 { light * 12.92 } else { 1.055 * light.powf(1.0 / 2.4) - 0.055 }
}

fn palette_override(cx: &FrameContext<'_>) -> Option<Arc<DrawOverrides>> {
    let colors = cx.input.overlay.cluster_colors.as_ref()?;
    let map = crate::render::render_plain::cluster_map(colors);
    Some(Arc::new(DrawOverrides { textures: vec![(None, TextureSlot::Index(0), map)], ..DrawOverrides::default() }))
}

/// Where a surface's material is.
#[derive(Clone, Copy)]
enum SurfaceReference<'a> {
    /// A shader or material tag.
    Shader(TagReferenceAt<'a>),
    /// A material that stands in its model (the 1999 Halo CE tools').
    InModel { model: TagReferenceAt<'a>, material: u16 },
}

/// What the plain picture takes of a material in its model besides its bitmaps.
#[derive(Debug, Clone, Default)]
struct InModelLook {
    transparent: bool,
    /// By the alpha of its base bitmap.
    alpha: bool,
    change_color: Option<u8>,
    two_sided: bool,
    /// Another map whose alpha goes into the surface's.
    second: Option<SpeartestMap>,
}

/// Material definitions are read only when a real batch first asks for them.
struct Materials<'a> {
    cx: &'a LoadCx<'a>,
    textures: TextureTable,
}

impl<'a> Materials<'a> {
    fn new(cx: &'a LoadCx<'a>) -> Self {
        Self { cx, textures: TextureTable::new(cx.tags.kit().clone()) }
    }

    fn surface(&self, reference: Option<SurfaceReference<'_>>, color: [f32; 4], level: bool, lines: bool) -> (MaterialEntry, PartKind) {
        let (material, kind) = self.surface_material(reference, color, lines);
        let material = if level { material.level() } else { material.object() };
        (self.entry(material), kind)
    }

    fn surface_material(&self, reference: Option<SurfaceReference<'_>>, color: [f32; 4], lines: bool) -> (PlainMaterial, PartKind) {
        let mut material = PlainMaterial::new(color);
        let mut kind = PartKind::Opaque;
        // Of a surface of the 1999 Halo CE.
        let mut look = None;
        if !lines && let Some(reference) = reference {
            let (transparent, slots) = match reference {
                SurfaceReference::Shader(reference) => {
                    let shader = surface_slots(self.cx.tags, Some(reference));
                    (shader.sort().transparent, shader.slots())
                }
                SurfaceReference::InModel { model, material } => {
                    let (found, slots) = self.model_material(model, material);
                    let found = found.unwrap_or_default();
                    let transparent = found.transparent;
                    look = Some(found);
                    (transparent, slots)
                }
            };
            if transparent {
                material.color[3] = 0.5;
                kind = PartKind::Transparent;
            }
            let map = |slot| {
                let slot = slots.get(slot)?;
                let map = &slot.map;
                let sampler = baked_sampler(map.sampler, self.cx.game, 0.0);
                Some((self.textures.get(self.cx.tags, &map.bitmap, map.image, TextureKind::D2, sampler)?, slot.scale))
            };
            let detail = map(SurfaceSlot::Detail);
            let mask = (detail.is_some() && slots.detail.mask != 0).then(|| map(SurfaceSlot::Multipurpose)).flatten();
            let second = look.as_ref().and_then(|look: &InModelLook| {
                let map = look.second.as_ref()?;
                let sampler = baked_sampler(map.sampler, self.cx.game, 0.0);
                Some((self.textures.get(self.cx.tags, map.bitmap.as_ref()?, 0, TextureKind::D2, sampler)?, map.scale, map.offset))
            });
            let maps = [map(SurfaceSlot::Base), map(SurfaceSlot::AlphaTest), detail, mask, map(SurfaceSlot::Bump), map(SurfaceSlot::BumpDetail)];
            material = material.maps(maps, slots.detail);
            if let Some(look) = look {
                material = material.stored().blended(look.alpha, look.change_color, look.two_sided).second_alpha(second);
            }
        }
        if lines {
            material = material.lines();
        }
        (material, kind)
    }

    /// How material `index` of `model` looks, and its bitmaps.
    fn model_material(&self, model: TagReferenceAt<'_>, index: u16) -> (Option<InModelLook>, MaterialTextures) {
        match self.cx.tags.runtime::<SpeartestMaterials>(model, &()) {
            Ok(materials) => match materials.0.get(usize::from(index)) {
                Some(material) => {
                    let look = InModelLook {
                        transparent: material.transparent(),
                        alpha: material.blends_by_alpha(),
                        change_color: material.change_color,
                        two_sided: material.double_sided,
                        second: material.second_alpha().cloned(),
                    };
                    (Some(look), material.slots())
                }
                None => (None, MaterialTextures::failed(format!("the model has no material {index}"))),
            },
            Err(error) => (None, MaterialTextures::failed(error.to_string())),
        }
    }

    /// The materials that draw a model's surface, in order: one, but for a
    /// surface of the 1999 Halo CE that blends, which has one for each pass.
    fn model_surface(&self, reference: Option<SurfaceReference<'_>>, color: [f32; 4], lines: bool) -> (Vec<MaterialEntry>, PartKind) {
        if !lines
            && draws_speartest(self.cx)
            && let Some(SurfaceReference::InModel { model, material }) = reference
            && let Ok(materials) = self.cx.tags.runtime::<SpeartestMaterials>(model, &())
            && let Some(material) = materials.0.get(usize::from(material))
            && !material.maps.is_empty()
        {
            let (plain, kind) = self.surface_material(reference, color, false);
            let passes = SpeartestPasses::of(material, plain.object(), |map| {
                let sampler = baked_sampler(map.sampler, self.cx.game, 0.0);
                self.textures.get(self.cx.tags, map.bitmap.as_ref()?, 0, TextureKind::D2, sampler)
            });
            return (passes.into_iter().map(|passes| self.entry(passes)).collect(), kind);
        }
        let (entry, kind) = self.surface(reference, color, false, lines);
        (vec![entry], kind)
    }

    fn entry(&self, material: impl MaterialPasses + 'static) -> MaterialEntry {
        material.images(&mut |texture, kind| self.cx.sink.texture(texture, kind));
        MaterialEntry { passes: Arc::new(material), origin: None, wants_scope_camera: false }
    }
}

fn build_structure(cx: &LoadCx<'_>) -> Result<ScenePart, LoadError> {
    let mut sink = SceneSink::default();
    let mut origins = SceneOrigins::default();
    let mut clusters = Vec::new();
    let materials = Materials::new(cx);
    if let Some(level) = cx.level {
        for bsp in &level.level.bsps {
            cx.cancel.check()?;
            let start = clusters.len();
            origins.cluster_counts.push((bsp.index, bsp.structure.clusters.len()));
            let mut pieces = vec![None; bsp.geometry.len()];
            let mut bsp_materials = HashMap::new();
            let mut meshes = |number: u16, sink: &mut SceneSink, origins: &mut SceneOrigins| {
                let Some((cell, geometry)) = pieces.get_mut(usize::from(number)).zip(bsp.geometry.mesh(usize::from(number))) else {
                    return Vec::new();
                };
                cell.get_or_insert_with(|| {
                    let [min, max] = geometry.bounds;
                    let mut built = Vec::new();
                    for piece in &geometry.pieces {
                        let parts: Vec<_> = piece.parts.iter().filter(|part| !part.part_type.is_for_lightmapper(bsp.structure.game) && part.index_count != 0).map(|part| {
                            let index = part.material_index;
                            let (material, kind) = *bsp_materials.entry(index).or_insert_with(|| {
                                let reference = bsp.structure.materials.get(usize::from(index)).and_then(|tag| Some(SurfaceReference::Shader(TagReferenceAt { group: tag.group?, name: &tag.path })));
                                let (entry, kind) = materials.surface(reference, material_color(u32::from(bsp.index) * 65536 + u32::from(index)), true, false);
                                origins.materials.push(Some((bsp.index, index)));
                                (sink.material(entry), kind)
                            });
                            let mut mesh_part = MeshPart::new(part.index_start, part.index_count, material);
                            mesh_part.kind = if part.flags.transparent { PartKind::Transparent } else { kind };
                            mesh_part.sort = part.sort_position.map(|sort| SortPoint {
                                position: sort.position.to_array(), farther: 0.0, plane: None,
                            });
                            mesh_part
                        }).collect();
                        if parts.is_empty() {
                            continue;
                        }
                        let view = piece.view();
                        let layout = level_layout();
                        let mut vertices = Vec::with_capacity(piece.vertex_count as usize * layout.stride as usize);
                        for i in 0..piece.vertex_count {
                            push_vertex(&mut vertices, view.position(i), view.normal(i), view.texcoord(i), view.tangent(i), view.binormal(i));
                            vertices.extend(view.lightmap_texcoord(i).into_iter().flat_map(f32::to_le_bytes));
                        }
                        let desc = MeshDesc::new(layout, vertices, piece.indices.clone(), parts, Aabb { min, max });
                        built.push(sink.mesh(desc));
                        origins.meshes.push(MeshOrigin { bsp: bsp.index, mesh: number, layer: None });
                    }
                    built
                }).clone()
            };
            for (cluster, source) in (0..=u16::MAX).zip(&bsp.structure.clusters) {
                let cluster = ClusterReference { bsp: bsp.index, cluster };
                let mut slots = StructureCluster { cluster, parts: Vec::new(), instances: Vec::new() };
                let layer = if source.flags.is_the_sky { Layer::Sky } else { Layer::Structure };
                let cluster_meshes = source.mesh.map_or_else(Vec::new, |number| meshes(number, &mut sink, &mut origins));
                for mesh in cluster_meshes {
                    let mut row = instance(mesh, layer, IDENTITY_TRANSFORM);
                    row.cluster = Some((cluster.bsp, cluster.cluster));
                    row.pick = PickId::instance(sink.scene.instances.len() as u32);
                    slots.parts.push(sink.instance(row));
                    origins.instances.push(InstanceOrigin::Cluster { bsp: bsp.index, cluster: cluster.cluster });
                }
                clusters.push(slots);
            }
            let mut membership = vec![Vec::new(); bsp.structure.instances.len()];
            for cluster in &clusters[start..] {
                let source = &bsp.structure.clusters[usize::from(cluster.cluster.cluster)];
                for &placed in source.instance_buckets.iter().flat_map(|bucket| &bucket.instances) {
                    if let Some(membership) = membership.get_mut(usize::from(placed))
                        && membership.last() != Some(&cluster.cluster.cluster)
                    {
                        membership.push(cluster.cluster.cluster);
                    }
                }
            }
            for (index, placed) in (0..=u16::MAX).zip(&bsp.structure.instances) {
                if CollectorRules::hides(&placed.flags) {
                    continue;
                }
                let definition = placed.definition.and_then(|index| bsp.structure.definitions.get(usize::from(index)));
                let Some(number) = definition.and_then(|definition| definition.mesh).or(placed.mesh) else { continue };
                let membership = &membership[usize::from(index)];
                for mesh in meshes(number, &mut sink, &mut origins) {
                    let mut row = instance(mesh, Layer::Instances, transform_of(&placed.transform));
                    row.cluster = membership.first().map(|&index| (bsp.index, index));
                    row.pick = PickId::instance(sink.scene.instances.len() as u32);
                    let slot = sink.instance(row);
                    for &index in membership {
                        clusters[start + usize::from(index)].instances.push(slot);
                    }
                    origins.instances.push(InstanceOrigin::Instance { bsp: bsp.index, index });
                }
            }
        }
    }
    Ok(sink.into_part(Some(Box::new(StructureLayer { origins, clusters, cluster_parts: None }))))
}

fn instance(mesh: MeshId, layer: Layer, transform: [f32; 12]) -> Instance {
    let tags = match layer {
        Layer::Sky => DrawableTags::SKY,
        Layer::Instances => DrawableTags::INSTANCE,
        Layer::Structure => DrawableTags::STRUCTURE,
        _ => DrawableTags::OBJECT,
    };
    Instance {
        mesh, transform, layer, tags, lighting: InstanceLighting::None, cubemap: None, fade: FadeRange::default(),
        cluster: None, pick: PickId::NONE, object: None, parts: PartChoice::All,
    }
}

fn build_objects(cx: &LoadCx<'_>) -> Result<ScenePart, LoadError> {
    let mut sink = SceneSink::default();
    let materials = Materials::new(cx);
    let objects = cx.states.objects();
    let skies: HashSet<_> = cx.level.into_iter().flat_map(|level| skies_of(&level.level, objects)).flat_map(|(_, objects)| objects).collect();
    let loose = cx.object.and_then(|loaded| loaded.mesh.as_deref());
    let mut definitions = HashMap::new();
    for (index, _) in objects.iter() {
        cx.cancel.check()?;
        if index == ObjectIndex(0) && loose.is_some() {
            continue;
        }
        let Some(definition) = objects.model_of(index) else { continue };
        let Some(key) = cx.tags.noted(cx.tags.key(&definition.render_model)) else { continue };
        let model = match definitions.entry(key) {
            std::collections::hash_map::Entry::Occupied(known) => known.into_mut(),
            std::collections::hash_map::Entry::Vacant(room) => {
                match render_model_geometry(&definition.render_model, None, cx.tags) {
                    Ok(model) => room.insert(BuiltModel::new(model)),
                    Err(TagLoadError::Cancelled) => return Err(LoadError::Cancelled),
                    Err(error) => {
                        cx.note(error.to_string());
                        room.insert(BuiltModel::new(LoadedRenderModel::default()))
                    }
                }
            }
        };
        let state = cx.states.row(index);
        let parts = model.build(&materials, &mut sink, &state.permutations, state.instances, false);
        let layer = if skies.contains(&index) { Layer::Sky } else { Layer::Objects };
        place(&mut sink, cx, index, parts, layer);
    }
    if let Some(loose) = loose {
        let root = ObjectIndex(0);
        let root_row = objects.get(root);
        let all = root_row.is_none_or(|_| objects.model_of(root).is_none());
        let permutations = root_row.map_or(&[][..], |_| cx.states.row(root).permutations.as_ref());
        let instances = root_row.map_or(u128::MAX, |_| cx.states.row(root).instances);
        let mut model = BuiltModel::new(loose.clone());
        let parts = model.build(&materials, &mut sink, permutations, instances, all);
        place(&mut sink, cx, root, parts, Layer::Objects);
        let owner = root_row.map(|_| root);
        let transform = owner.map_or(IDENTITY_TRANSFORM, |object| cx.states.row(object).transform);
        let mut passes = HashMap::new();
        let mut entries = HashMap::new();
        place_instanced_preview(&mut sink, loose, owner, &transform, |sink, source, mesh, batch| {
            if !all && !matches!(batch.layer, RenderModelLayer::Render | RenderModelLayer::LodModel | RenderModelLayer::Imposter) {
                return None;
            }
            if let Some((index, region)) = loose.regions.iter().enumerate().find(|(_, region)| region.name == batch.region_name) {
                let choice = permutations.get(index).copied().unwrap_or(Some(0))?;
                if region.permutations.get(usize::from(choice)).is_none_or(|name| *name != batch.permutation_name) {
                    return None;
                }
            }
            let layout = mesh.layout_id();
            let native = passes.entry(layout).or_insert_with(|| Arc::new(NativePlainPasses::new(source.layout, layout)));
            let lines = batch.outline == BatchOutline::Lines;
            Some(*entries.entry((layout, batch.material_index, batch.flat_color, lines)).or_insert_with(|| {
                let (reference, color) = preview_surface(&materials, loose, batch);
                let (material, kind) = materials.surface_material(reference, color, lines);
                (sink.material(materials.entry(material.native(Arc::clone(native)))), kind)
            }))
        });
    }
    // The sheets the objects wear, in the plain materials of their shaders.
    let mut sheet_material = |sink: &mut SceneSink, reference: Option<TagReferenceAt<'_>>| {
        // A flag of the 1999 Halo CE is its own material.
        let reference = reference.map(|tag| match tag.group.to_be_bytes() {
            [b'f', b'l', b'a', b'g'] => SurfaceReference::InModel { model: tag, material: 0 },
            _ => SurfaceReference::Shader(tag),
        });
        let (mut entries, kind) = materials.model_surface(reference, material_color(0), false);
        (sink.material(entries.swap_remove(0)), kind)
    };
    let cloth = ClothLayer::build_plain(cx, &mut sink, &mut sheet_material);
    Ok(sink.into_part(cloth.map(|cloth| Box::new(cloth) as Box<dyn LayerOutput>)))
}

fn place(sink: &mut SceneSink, cx: &LoadCx<'_>, index: ObjectIndex, mesh: Option<MeshId>, layer: Layer) {
    let Some(mesh) = mesh else { return };
    let has_object = cx.states.objects().get(index).is_some();
    let transform = if has_object { cx.states.row(index).transform } else { IDENTITY_TRANSFORM };
    let mut row = instance(mesh, layer, transform);
    if has_object {
        row.object = Some(index);
        row.pick = PickId::object(index.0);
        if layer != Layer::Sky {
            row.cluster = cx.states.row(index).cluster.map(|at| (at.bsp, at.cluster));
        }
    }
    sink.instance(row);
}

/// Material index, flat color, and whether the batch draws lines.
type BatchMaterialKey = (u16, Option<[u8; 3]>, bool);

struct BuiltModel {
    model: LoadedRenderModel,
    vertices: blam_tags::render_geometry::VertexRange,
    indices: blam_tags::render_geometry::IndexRange,
    nodes: Arc<[u16]>,
    materials: HashMap<BatchMaterialKey, (Vec<MaterialId>, PartKind)>,
    choices: HashMap<Vec<u32>, Option<MeshId>>,
}

impl BuiltModel {
    fn new(model: LoadedRenderModel) -> Self {
        let nodes: Arc<[u16]> = (0..model.nodes.len()).map_while(|node| u16::try_from(node).ok()).collect();
        let rule = model.game.map_or(WeightRule::Normalized, WeightRule::of);
        let mut vertices = Vec::with_capacity(model.vertices.len() * object_layout().stride as usize);
        for vertex in model.vertices.iter() {
            push_vertex(&mut vertices, vertex.position, vertex.normal, vertex.texcoord, vertex.tangent, vertex.binormal);
            let weights = if nodes.is_empty() { [0.0; 4] } else { model_weights(rule, vertex.node_weights) };
            vertices.extend(vertex.node_indices.into_iter().chain(weights).flat_map(f32::to_le_bytes));
        }
        Self { vertices: vertices.into(), indices: Arc::clone(&model.indices).into(), nodes, model, materials: HashMap::new(), choices: HashMap::new() }
    }

    fn build(&mut self, materials: &Materials<'_>, sink: &mut SceneSink, permutations: &[Option<u16>], instances: u128, all: bool) -> Option<MeshId> {
        let mask = if all { LayerMask(u32::MAX) } else { LayerMask::RENDER };
        let chosen = if self.model.regions.is_empty() {
            (0..self.model.batches.len() as u32).collect()
        } else {
            visible_batches(&self.model, permutations, instances, mask)
        };
        if let Some(known) = self.choices.get(&chosen) {
            return *known;
        }
        let mut parts = Vec::new();
        for &number in &chosen {
            let batch = &self.model.batches[number as usize];
            let lines = batch.outline == BatchOutline::Lines;
            let group = if lines { 2 } else { 3 };
            let start = batch.index_start as usize;
            let count = (batch.index_count as usize).min(self.model.indices.len().saturating_sub(start));
            let count = count - count % group;
            if count == 0 || self.model.indices[start..start + count].iter().any(|&at| at as usize >= self.model.vertices.len()) {
                continue;
            }
            let index = batch.material_index;
            let (drawn, kind) = self.materials.entry((index, batch.flat_color, lines)).or_insert_with(|| {
                let (reference, color) = preview_surface(materials, &self.model, batch);
                let (entries, kind) = materials.model_surface(reference, color, lines);
                (entries.into_iter().map(|entry| sink.material(entry)).collect(), kind)
            });
            // Parts at one place keep this order when they are sorted.
            for &material in drawn.iter() {
                let mut part = MeshPart::new(batch.index_start, count as u32, material);
                part.sort = batch.sort_position.map(|point| SortPoint::of_batch(point, None));
                part.kind = *kind;
                parts.push(part);
            }
        }
        let bounds = Aabb { min: self.model.bounds_min, max: self.model.bounds_max };
        let mesh = (!parts.is_empty()).then(|| {
            sink.mesh(MeshDesc::new(object_layout(), self.vertices.clone(), self.indices.clone(), parts, bounds).with_nodes(Arc::clone(&self.nodes)))
        });
        self.choices.insert(chosen, mesh);
        mesh
    }
}

fn preview_surface<'a>(materials: &Materials<'_>, model: &'a LoadedRenderModel, batch: &RenderModelBatch) -> (Option<SurfaceReference<'a>>, [f32; 4]) {
    let index = batch.material_index;
    let shader = model.materials.get(usize::from(index)).filter(|shader| !shader.shader_path.is_empty() && materials.cx.game.is_some());
    let reference = shader.map(|shader| {
        let tag = TagReferenceAt { group: shader.shader_group, name: &shader.shader_path };
        shader.in_model.map_or(SurfaceReference::Shader(tag), |material| SurfaceReference::InModel { model: tag, material })
    });
    let color = batch.flat_color.map_or_else(|| material_color(u32::from(index)), |[r, g, b]| {
        [linear(f32::from(r) / 255.0), linear(f32::from(g) / 255.0), linear(f32::from(b) / 255.0), 1.0]
    });
    (reference, color)
}

fn push_vertex(bytes: &mut Vec<u8>, position: [f32; 3], normal: [f32; 3], uv: [f32; 2], tangent: [f32; 3], binormal: [f32; 3]) {
    bytes.extend(position.into_iter().chain(normal).chain(uv).chain(tangent).chain(binormal).flat_map(f32::to_le_bytes));
}

fn model_weights(rule: WeightRule, mut weights: [f32; 4]) -> [f32; 4] {
    match rule {
        WeightRule::AsStored => weights.map(|weight| weight.max(0.0)),
        WeightRule::FirstIsRest => {
            weights[0] = 1.0 - weights[1..].iter().sum::<f32>();
            weights
        }
        WeightRule::Normalized => {
            let weights = weights.map(|weight| weight.max(0.0));
            let sum = weights.iter().sum::<f32>();
            if sum > 0.0001 { weights.map(|weight| weight / sum) } else { [0.0; 4] }
        }
    }
}

#[cfg(test)]
mod tests {
    use blam_shade::shader_library::{ShaderLibrary, ShaderLibraryConfig};
    use blam_shade::stage::StageSource;
    use blam_sim::models::models::{RenderModelBatch, RenderModelVertex};
    use blam_sim::tag_files::test_kits;
    use blam_tags::{StoreId, TagKey};

    use crate::main::load_pool::{Cancel, LoadPool};
    use crate::main::preview_load::{LevelRequest, LoadOptions, LoadServices, ObjectRequest, PreviewLoad};

    use super::*;

    fn assert_plain_materials(world: &crate::render::render_world::RenderWorld) {
        assert!(!world.assets.meshes.is_empty());
        assert!(!world.assets.materials.is_empty());
        for material in &world.assets.materials {
            material.passes.passes(&mut |_, _, pass| {
                assert!(matches!(pass.vertex.source(), StageSource::Wgsl(_)));
                assert!(pass.fragment.as_ref().is_some_and(|stage| matches!(stage.source(), StageSource::Wgsl(_))));
            });
        }
    }

    /// A model's vertices are 88-byte records in the object layout's order:
    /// position, normal, texcoord, tangent, binormal, then the node indices
    /// and the weights the shader reads.
    #[test]
    fn object_vertices_keep_the_preview_layout() {
        let vertex = RenderModelVertex {
            position: [1.0, 2.0, 3.0],
            normal: [0.0, 0.0, 1.0],
            texcoord: [0.5, 0.25],
            tangent: [1.0, 0.0, 0.0],
            binormal: [0.0, 1.0, 0.0],
            node_indices: [3.0, 0.0, 0.0, 0.0],
            node_weights: [1.0, 0.0, 0.0, 0.0],
        };
        let model = LoadedRenderModel {
            game: Some(GameId::HaloCe),
            vertices: Arc::from([vertex]),
            nodes: vec![Default::default(); 4],
            ..LoadedRenderModel::default()
        };
        let built = BuiltModel::new(model);
        let bytes = built.vertices.bytes();
        let layout = object_layout();
        assert_eq!((bytes.len(), layout.stride), (88, 88));
        let float = |at: u32| f32::from_le_bytes(bytes[at as usize..at as usize + 4].try_into().unwrap());
        let offset = |location: u32| layout.attributes.iter().find(|attribute| attribute.location == location).map(|attribute| attribute.offset);
        assert_eq!(offset(2), Some(24), "the texcoord");
        assert_eq!((float(0), float(24), float(28)), (1.0, 0.5, 0.25), "position and texcoord");
        assert_eq!((float(56), float(72)), (3.0, 1.0), "first index, first weight");
    }

    #[test]
    fn a_mesh_without_a_kit_has_one_drawable_and_no_shader_programs() {
        let store = StoreId::of(std::path::Path::new("plain frame test"), None, None);
        let key = TagKey::kit_file(store, "test triangle");
        let model = LoadedRenderModel {
            vertices: Arc::from([
                RenderModelVertex { position: [0.0, 0.0, 0.0], ..RenderModelVertex::default() },
                RenderModelVertex { position: [1.0, 0.0, 0.0], ..RenderModelVertex::default() },
                RenderModelVertex { position: [0.0, 1.0, 0.0], ..RenderModelVertex::default() },
            ]),
            indices: Arc::from([0, 1, 2]),
            batches: vec![RenderModelBatch { index_count: 3, ..RenderModelBatch::default() }],
            bounds_max: [1.0, 1.0, 0.0],
            ..LoadedRenderModel::default()
        };
        let loaded = PreviewLoad::mesh(&key, Arc::new(model), &Cancel::default()).expect("standalone triangle");
        assert!(loaded.level.is_none() && loaded.object.is_none() && loaded.world.assets.stores.is_none());
        assert_eq!(loaded.world.instances.len(), 1);
        assert!(matches!(loaded.world.game.new_view_state(), GameViewState::Halo4(_)));
        assert_plain_materials(&loaded.world);
    }

    #[test]
    fn standalone_bsp_placements_share_native_buffers_beside_the_collision_batches() {
        use blam_sim::models::models::{InstancedRenderMesh, RenderMeshPlacement};
        use blam_tags::math::matrix_math::translation;
        use blam_tags::math::real_math::IDENTITY3;
        use blam_tags::render_geometry::{LevelVertexLayout, VertexRange};

        let corners = [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let bounds = Aabb { min: [0.0; 3], max: [1.0, 1.0, 0.0] };
        let vertices: Vec<u8> = corners.into_iter()
            .flat_map(|position| position.into_iter().chain([0.0, 0.0, 1.0, 0.0, 0.0]))
            .flat_map(f32::to_le_bytes)
            .collect();
        let vertices = VertexRange::from(vertices);
        let native = InstancedRenderMesh {
            layout: LevelVertexLayout::Plain,
            vertices: vertices.clone(),
            indices: vec![0u32, 1, 2].into(),
            streams: Box::default(),
            batches: vec![RenderModelBatch { index_count: 3, ..RenderModelBatch::default() }],
            bounds,
            placements: Arc::from([2.0, 4.0].map(|x| RenderMeshPlacement { transform: translation([x, 0.0, 0.0]), normal_axes: IDENTITY3 })),
            source_piece: None,
        };
        let store = StoreId::of(std::path::Path::new("plain BSP test"), None, None);
        let key = TagKey::kit_file(store, "test bsp");
        let model = LoadedRenderModel {
            vertices: corners.map(|position| RenderModelVertex { position, ..RenderModelVertex::default() }).into(),
            indices: Arc::from([0, 1, 2]),
            batches: vec![RenderModelBatch { index_count: 3, layer: RenderModelLayer::Collision, ..RenderModelBatch::default() }],
            instanced_meshes: vec![native],
            bounds_max: [5.0, 1.0, 0.0],
            ..LoadedRenderModel::default()
        };
        let opened = PreviewLoad::mesh(&key, Arc::new(model), &Cancel::default()).expect("standalone BSP");
        let world = &opened.world;
        let rows: Vec<_> = world.instances.iter().map(|(_, row)| row).collect();
        assert_eq!(rows.len(), 3);
        assert_eq!(world.assets.meshes.len(), 2);
        assert_eq!(rows[1].mesh, rows[2].mesh);
        assert_ne!(rows[0].mesh, rows[1].mesh);
        assert_eq!((rows[1].transform[9], rows[2].transform[9]), (2.0, 4.0));
        let mesh = &world.assets.meshes[rows[1].mesh.0 as usize].desc;
        assert_eq!(mesh.vertices.buffer.id(), vertices.buffer.id());
        assert_plain_materials(world);
    }

    #[test]
    fn plain_flag_draws_its_sheet_with_plain_materials() {
        use crate::objects::cloth::CLOTH;
        let Some(kit) = test_kits::kit(GameId::Halo3) else { return };
        let tag = kit.tags().key((b"weap", r"objects\weapons\multiplayer\flag\flag")).expect("flag");
        let shaders = ShaderLibrary::new(ShaderLibraryConfig::default());
        let services = LoadServices {
            kit, shaders: shaders.clone(), sink: None, cancel: Cancel::default(), progress: Arc::default(),
            pool: LoadPool::single(),
        };
        let options = LoadOptions { game_shaders: false, ..LoadOptions::default() };
        let object = PreviewLoad::new(services).object(ObjectRequest {
            tag, settings: Default::default(), decorators: Default::default(), options, foreign: None,
        }).expect("plain flag");
        let sheets = object.world.instances.iter().filter(|(_, row)| row.tags.intersects(CLOTH)).count();
        assert_eq!(sheets, 1, "the flag's sheet has its instance");
        assert_eq!(object.world.sim.effects.carried().cloths.len(), 1, "the world runs the sheet");
        assert_eq!(object.world.sim.effects.started.iter().count(), 0, "no effect starts");
        assert_plain_materials(&object.world);
        assert_eq!(shaders.stats().asked, 0);
    }

    #[test]
    fn turning_off_game_shaders_requests_no_game_shader_programs() {
        let Some(kit) = test_kits::kit(GameId::Halo3) else { return };
        let tag = kit.tags().key((b"vehi", r"objects\vehicles\warthog\warthog")).expect("warthog");
        let shaders = ShaderLibrary::new(ShaderLibraryConfig::default());
        let services = || LoadServices {
            kit: kit.clone(), shaders: shaders.clone(), sink: None, cancel: Cancel::default(), progress: Arc::default(),
            pool: LoadPool::single(),
        };
        let options = LoadOptions { game_shaders: false, ..LoadOptions::default() };
        let object = PreviewLoad::new(services()).object(ObjectRequest {
            tag, settings: Default::default(), decorators: Default::default(), options, foreign: None,
        }).expect("plain warthog");
        let level = PreviewLoad::new(services()).level(LevelRequest {
            scenario: Arc::from(r"levels\multi\construct\construct"), selection: None, creation: Default::default(), previous: None, options,
        }).expect("plain construct");
        assert_plain_materials(&object.world);
        assert_plain_materials(&level.world);
        assert_eq!(shaders.stats().asked, 0);
        assert!(!object.world.game.layers().has(Layer::Post));
        assert!(!level.world.game.layers().has(Layer::Post));
    }

    /// Game Shaders on and off, each a load of its own of the same object,
    /// give different pictures; two loads with them off (the control) give
    /// the same bytes.
    #[test]
    fn the_game_shaders_choice_changes_the_picture() {
        use crate::harness::world_shot::WorldShot;
        use blam_sim::game::game_rules::GameRules;
        let Some(kit) = test_kits::kit(GameId::Halo3) else { return };
        if crate::harness::device::gpu_for("the_game_shaders_choice_changes_the_picture").is_none() {
            return;
        }
        let tag = kit.tags().key((b"bipd", r"objects\characters\masterchief\masterchief")).expect("the chief");
        let shaders = ShaderLibrary::new(ShaderLibraryConfig::default());
        let draw = |game_shaders: bool| {
            let services = LoadServices {
                kit: kit.clone(), shaders: shaders.clone(), sink: None, cancel: Cancel::default(), progress: Arc::default(),
                pool: LoadPool::single(),
            };
            let options = LoadOptions { game_shaders, ..LoadOptions::default() };
            let loaded = PreviewLoad::new(services).object(ObjectRequest {
                tag: tag.clone(), settings: Default::default(), decorators: Default::default(), options, foreign: None,
            }).expect("the chief loads");
            let mut shot = WorldShot::of(loaded.world);
            let view = shot.opening_camera().view(GameRules::of(Some(GameId::Halo3)).camera, [320, 240]);
            let input = shot.input(view);
            shot.draw(&input).ldr
        };
        let (plain, again, shaded) = (draw(false), draw(false), draw(true));
        let changed = |a: &[u8], b: &[u8]| a.chunks(4).zip(b.chunks(4)).filter(|(x, y)| x.iter().zip(*y).any(|(p, q)| p.abs_diff(*q) > 2)).count();
        let (noise, toggled) = (changed(&plain, &again), changed(&plain, &shaded));
        eprintln!("Game Shaders: {toggled} pixels changed; two plain loads differ at {noise}");
        assert_eq!(noise, 0, "two plain loads agree");
        assert!(toggled > 320 * 240 / 100, "Game Shaders changed only {toggled} pixels");
    }

    /// The frame of a lone triangle on its page, with the page's switches as
    /// `change` leaves them.
    fn triangle_frame(change: impl FnOnce(&mut crate::render::render_studio::StudioInput)) -> Arc<crate::render::views::render_view_frame::ViewFrame> {
        use crate::harness::world_shot::WorldShot;
        use blam_sim::game::game_rules::GameRules;
        let store = StoreId::of(std::path::Path::new("plain frame switches"), None, None);
        let key = TagKey::kit_file(store, "test triangle");
        let model = LoadedRenderModel {
            vertices: Arc::from([
                RenderModelVertex { position: [0.0, 0.0, 0.0], ..RenderModelVertex::default() },
                RenderModelVertex { position: [1.0, 0.0, 0.0], ..RenderModelVertex::default() },
                RenderModelVertex { position: [0.0, 1.0, 0.0], ..RenderModelVertex::default() },
            ]),
            indices: Arc::from([0, 1, 2]),
            batches: vec![RenderModelBatch { index_count: 3, ..RenderModelBatch::default() }],
            bounds_max: [1.0, 1.0, 0.0],
            ..LoadedRenderModel::default()
        };
        let loaded = PreviewLoad::mesh(&key, Arc::new(model), &Cancel::default()).expect("standalone triangle");
        let mut shot = WorldShot::of(loaded.world);
        let view = shot.opening_camera().view(GameRules::of(shot.preview.world.assets.game).camera, [64, 64]);
        let mut input = shot.input(view);
        let mut studio = (*input.studio.clone().expect("an object's page")).clone();
        change(&mut studio);
        input.studio = Some(Arc::new(studio));
        shot.frame(&input)
    }

    /// `(stage, entry, cull)` of each draw stage.
    fn draws(frame: &crate::render::views::render_view_frame::ViewFrame) -> Vec<(StageId, EntryName, Option<CullKey>)> {
        frame.stages.stages.iter()
            .filter_map(|stage| match &stage.kind {
                crate::render::render_stages::StageKind::Draw(draw) => Some((stage.id, draw.entry, draw.state_override.as_ref().map(|state| state.cull))),
                _ => None,
            })
            .collect()
    }

    /// The background and Render Backfaces are read by the frame: on a dark
    /// background the wire is light and back faces are culled; on a light
    /// one the wire is dark, and with back faces shown nothing is culled.
    #[test]
    fn the_background_and_backfaces_are_read_live() {
        let wire = |draws: &[(StageId, EntryName, Option<CullKey>)]| -> Vec<EntryName> {
            draws.iter().filter(|(id, entry, _)| *id == StageId::Wireframe && *entry != LINES).map(|(_, entry, _)| *entry).collect()
        };
        let opaque_cull = |draws: &[(StageId, EntryName, Option<CullKey>)]| draws.iter().find(|(id, ..)| *id == StageId::PlainOpaque).and_then(|(.., cull)| *cull);
        let dark = draws(&triangle_frame(|studio| {
            studio.backdrop = Backdrop::Theme([0.1; 3]);
            studio.switches.back_faces = false;
            studio.mode = RenderMode::TexturedWireframe;
        }));
        assert_eq!(wire(&dark), [WIRE]);
        assert_eq!(opaque_cull(&dark), Some(CullKey::BACK));
        let light = draws(&triangle_frame(|studio| {
            studio.backdrop = Backdrop::Theme([0.9; 3]);
            studio.switches.back_faces = true;
            studio.mode = RenderMode::TexturedWireframe;
        }));
        assert_eq!(wire(&light), [DARK_WIRE]);
        assert_eq!(opaque_cull(&light), Some(CullKey::NONE));
    }

    /// The stages follow the render mode: a depth pass that clears depth
    /// first, then the background's clear; Wireframe shades nothing, Solid
    /// shades flat, Textured Wireframe shades with the material and lays the
    /// wire over it; the picture is encoded after all of them.
    #[test]
    fn the_frame_follows_the_render_mode() {
        let of = |mode: RenderMode| triangle_frame(|studio| {
            studio.backdrop = Backdrop::Theme([0.1, 0.2, 0.3]);
            studio.mode = mode;
        });
        let shaded = |frame: &crate::render::views::render_view_frame::ViewFrame| -> Vec<EntryName> {
            draws(frame).into_iter().filter(|(id, ..)| *id == StageId::PlainOpaque).map(|(_, entry, _)| entry).collect()
        };
        let wired = |frame: &crate::render::views::render_view_frame::ViewFrame| draws(frame).iter().any(|(id, entry, _)| *id == StageId::Wireframe && *entry != LINES);

        let wireframe = of(RenderMode::Wireframe);
        assert!(shaded(&wireframe).is_empty() && wired(&wireframe));
        // No fill hides the far side of the wireframe: its depth is only
        // cleared, never drawn.
        assert!(!draws(&wireframe).iter().any(|(id, ..)| *id == StageId::PlainDepth), "the wireframe writes no depth");
        let first = &wireframe.stages.stages[0];
        assert!(first.id == StageId::PlainDepth && matches!(first.kind, crate::render::render_stages::StageKind::Clear));
        assert_eq!(first.clear.and_then(|clear| clear.depth), Some(DEPTH_CLEAR));
        let solid = of(RenderMode::Solid);
        assert_eq!(shaded(&solid), [SOLID]);
        assert!(!wired(&solid));
        let textured = of(RenderMode::TexturedWireframe);
        assert_eq!(shaded(&textured), [MATERIAL]);
        assert!(wired(&textured));

        let stages = &textured.stages.stages;
        assert_eq!(stages[0].id, StageId::PlainDepth);
        assert_eq!(stages[0].clear.and_then(|clear| clear.depth), Some(DEPTH_CLEAR));
        let clear = stages.iter().find(|stage| stage.id == StageId::PlainOpaque && matches!(stage.kind, crate::render::render_stages::StageKind::Clear)).expect("the background's clear");
        let expected = [0.1, 0.2, 0.3].map(linear);
        assert_eq!(clear.clear.and_then(|clear| clear.color), Some([f64::from(expected[0]), f64::from(expected[1]), f64::from(expected[2]), 0.0]));
        let encode = stages.iter().position(|stage| stage.id == StageId::PlainEncode).expect("the encode");
        assert!(stages[encode + 1..].iter().all(|stage| !matches!(stage.id, StageId::PlainDepth | StageId::PlainOpaque | StageId::PlainTransparents | StageId::Wireframe)));
    }
}
