//! [`Halo3Frame`]: how Halo 3 and ODST draw a level and an object of its own.
//! The list of the frame's features, what a view sees of the world, the values
//! all of them read, and the passes that belong to no feature: the surfaces,
//! camouflaged objects, the see-through parts and the picture in a scope's
//! glass. What a feature draws is in its own file; [`Halo3Slot`] orders them
//! all.
//!
//! `c_player_view::render` (Halo 3 Sapien `0x1407EA350`, ODST Sapien
//! `0x140936930`) draws in this order:
//!
//! 1. Albedo and normal of every opaque part (`render_albedo`, `0x1407EB7E0`):
//!    decorators, objects, structure, sky, then the decals of objects and of the
//!    level into both.
//! 2. The albedo once more into the lit picture (`copy_albedo_pc`, MCC
//!    `0x180670DB0`), and over it the baked light of the same parts, which reads
//!    both targets and tests the depth they left.
//! 3. Shadows, moving lights and water.
//! 4. See-through parts: the sky's own first, then everybody else's in one sort
//!    with the effects.
//! 5. What lies over all of it, and the end of the picture.
//!
//! What only ODST does is in
//! [`render_player_view_odst`](crate::render::views::render_player_view_odst).

use std::collections::BTreeMap;
use std::sync::{Arc, LazyLock};

use blam_shade::interface::TextureKind;
use blam_sim::game::game_rules::GameRules;
use blam_sim::objects::object_placement::ObjectIndex;
use blam_sim::render::camera_fx_settings::{CameraFxTable, CameraFxValues, ExposureRules};
use blam_sim::scenario::scenario_constants::BspIndex;
use blam_sim::scenario::scenario_sky::{default_light_sky, visible_sky};
use blam_sim::scenario::scenario_zone_state::LoadedLevel;
use blam_sim::sky_atm::atmosphere::{AtmosphereConstants, DISABLED, custom_constants, fog_view, setting_weights};
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::visibility::visibility_collection::CameraClusterState;
use blam_tags::game::GameId;

use crate::decorators::decorator_layer::DecoratorLayer;
use crate::decorators::decorator_wind::DecoratorWind;
use crate::decorators::decorators::Halo3DecoratorPass;
use crate::effects::decals::{DecalLayer, Halo3DecalRules};
use crate::effects::effect_feed::{EffectLayer, effect_pvs_row};
use crate::effects::effect_scenery::EffectFeatures;
use crate::effects::weather::Halo3Weather;
use crate::main::preview_load::{LoadCx, LoadError};
use crate::rasterizer::rasterizer_render_targets::DEPTH_CLEAR;
use crate::rasterizer::rasterizer_stipple_halo3::{clear_under_shadow_volumes, pattern_shaders, pattern_stages};
use crate::render::camera_fx_settings::CameraExposure;
use crate::render::render_debug::OverlayFeature;
use crate::render::render_debug_structure::DebugColor;
use crate::render::render_flares::FlareFeature;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::Halo3Slot;
use crate::render::render_game_frame::{ExposureRule, FrameContext, FrameFeature, GameFrame, StageList, StepContext, ViewContext};
use crate::render::render_instance::{DrawableTags, Instance, PartChoice};
use crate::render::render_layer_filter::{AvailableLayers, FeatureList, Layer, available, hide_layers};
use crate::render::render_lightmap_shadows::{Halo3SelfShadow, Halo3Shadows};
use crate::render::render_lights::Halo3Lights;
use crate::render::render_mesh::{MeshEntry, PartKind};
use crate::render::render_object_layer::{ObjectLayer, ObjectView};
use crate::render::render_objects_halo3::Halo3ModelRules;
use crate::render::render_patchy_fog::PatchyFog;
use crate::render::render_scene::Scene;
use crate::render::render_scene_patch::{EditReport, LevelEditor, WorldEditor};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_shields::{Halo3ShieldRules, ShieldLayer};
use crate::render::render_ssao::Halo3Ssao;
use crate::render::render_stages::{
    ClearValues, DrawOrder, DrawStage, FrameDesc, HdrFormat, PassFilter, Read, Select, SortedGroup, StageDesc, StageKind, StageParts, StageView,
    StippleDraw, StippleMode, TargetDesc, TargetRef, TargetSet,
};
use crate::render::render_structure::StructureLayer;
use crate::render::render_transparents::{TRANSPARENT_ENTRY, transparents_stage};
use crate::render::render_visibility::{VisibleLevel, VisibleSet, WalkLimit, walk_level};
use crate::render::render_water::WaterFeature;
use crate::render::render_world::{SimWorld, WorldKind, WorldRef};
use crate::render::screen_picture_end::PictureEnd;
use crate::render::studio_camouflage::show_backdrop_through;
use crate::render::screen_postprocess::ScreenPass;
use crate::render::views::game_views::{DefaultLight, Halo3Game, Halo3View, Halo3ViewState, ScopePicture, SunLight};
use crate::render::views::render_plain_frame::plain_level_frame;
use crate::render::views::render_player_view_load::is_odst;
use crate::render::views::render_player_view_odst::{LAST_PICTURE, LastPicture, lit_faded_stages, lit_faded_warm_stages, without_faded};
use crate::render::views::render_view_frame::{ExposureValue, GameView, GameViewState};
use crate::render::vision_mode_odst::Visr;
use crate::render_methods::gen3_entries::{ALBEDO, CAMO, DECAL, LIT};
use crate::render_methods::render_method_submit::{EntryName, MaterialEntry, MaterialTexture};

const ALBEDO_TARGET: TargetRef = TargetRef::Frame(TargetId::Albedo);
const NORMAL_TARGET: TargetRef = TargetRef::Frame(TargetId::Normal);
// The view supplies these externs after the material plan is built.
const SURFACE_READS: [(TargetRef, Read); 2] = [(ALBEDO_TARGET, Read::Sample), (NORMAL_TARGET, Read::Sample)];
/// The light above 1, which the 8-bit picture beside it cannot hold.
const DARK_TARGET: TargetRef = TargetRef::Frame(TargetId::Dark);
/// The picture behind a camouflaged object.
const BEHIND: TargetRef = TargetRef::Frame(TargetId::Behind);
const SCOPE_SCREEN: TargetRef = TargetRef::Frame(TargetId::ScopeScreen);

/// Clusters and what is placed in them.
const LEVEL: DrawableTags = DrawableTags::STRUCTURE.union(DrawableTags::INSTANCE);
/// What sorts with the see-through parts and is hidden by layers of its own.
const EFFECTS: DrawableTags = DrawableTags::PARTICLES.union(DrawableTags::PATCHY_FOG);

/// The stencil bit of an object's pixels. It keeps the level's decals off them,
/// and an object's own decals on them.
const OBJECT_BIT: u32 = 0x20;

/// The opaque parts in the order they draw, with the stencil reference of each:
/// objects mark their pixels, everything else takes the mark away.
pub(super) const SURFACES: [(DrawableTags, u32); 2] = [(DrawableTags::OBJECT, OBJECT_BIT), (LEVEL.union(DrawableTags::SKY), 0)];

/// What the layers of a load made. An object of its own has none of a level's.
pub(super) struct Halo3Layers {
    pub structure: Option<StructureLayer>,
    pub objects: Option<ObjectLayer<Halo3ModelRules>>,
    pub skies: Option<ObjectLayer<Halo3ModelRules>>,
    pub water: Option<WaterFeature>,
    pub decals: Option<DecalLayer<Halo3DecalRules>>,
    pub decorators: Option<DecoratorLayer<Halo3DecoratorPass>>,
    pub patchy_fog: Option<PatchyFog>,
    pub antennas: Option<EffectLayer>,
    pub effects: Option<EffectFeatures>,
    pub weather: Option<Halo3Weather>,
    pub flares: Option<FlareFeature>,
    pub lights: Option<Halo3Lights>,
}

/// A level's own part of the frame. The level is shared, not copied.
struct Halo3Level {
    level: LoadedLevel,
    structure: StructureLayer,
    camera_effects: CameraFxTable,
    wind: DecoratorWind,
    /// By BSP, whose sun they take: the fog of each setting alone.
    custom_fog: Vec<(BspIndex, Arc<[AtmosphereConstants]>)>,
}

impl Halo3Level {
    fn load(cx: &LoadCx<'_>, level: &LoadedLevel, structure: StructureLayer) -> Self {
        let mut notes = Vec::new();
        let camera_effects = CameraFxTable::load(cx.tags, level, &mut notes);
        for note in notes {
            cx.note(note);
        }
        let atmosphere = level.assembly.halo3().and_then(|own| own.atmosphere.as_deref());
        let custom_fog = atmosphere.map_or_else(Vec::new, |atmosphere| {
            let of_bsp = |sun: Option<([f32; 3], [f32; 3])>| {
                let sun = sun.map(|(toward, color)| (color, toward));
                (0i32..).zip(&atmosphere.settings).map(|(setting, _)| custom_constants(atmosphere, setting, sun)).collect()
            };
            level.assembly.bsps.iter().map(|bsp| (bsp.index, of_bsp(bsp.sun))).collect()
        });
        let wind = DecoratorWind::load(cx, &level.wind, cx.tags.rules().decorators.wind_rule);
        Self { level: level.clone(), structure, camera_effects, wind, custom_fog }
    }

    /// The camera effects that `cluster` asks for.
    fn camera_effects_row(&self, cluster: Option<ClusterReference>) -> Option<u16> {
        let cluster = cluster?;
        *self.level.assembly.bsp(cluster.bsp)?.camera_fx.get(usize::from(cluster.cluster))?
    }

    /// The values that come from where the camera is.
    fn fill(&self, cx: &ViewContext<'_>, visible: &VisibleLevel, odst: bool, state: &mut Halo3ViewState, out: &mut Halo3View) {
        let level = &self.level;
        let cluster = visible.start;
        let bsp = cluster.map(|cluster| cluster.bsp);
        let eye = cx.input.view.position;

        // A portal walk can still start at the last valid cluster while
        // outside. Wind there is the global wind, not that BSP's.
        let wind_bsp = if visible.outside { None } else { bsp };
        out.wind = self.wind.view(&level.wind, wind_bsp, cx.time, &mut state.wind);

        let rules = if odst { &ExposureRules::ODST } else { &ExposureRules::HALO3 };
        // A camera that was in no cluster yet is exposed as one at the start.
        let start = || level.start.as_ref().and_then(|start| level.cluster_at(start.position));
        let row = self.camera_effects_row(cluster.or_else(start));
        let vision = odst && (cx.input.layers.visr || cx.sim.effects.screens.sample(&cx.input.view).settings.vision() > 0.9);
        let values = self.camera_effects.values_with_vision(row, rules, vision);
        let values = if odst { values.without_halo3_post() } else { values };
        let game_dt = (cx.time - state.game_time).clamp(0.0, 0.25) as f32;
        state.game_time = cx.time;
        out.camera_effects = state.light.camera_fx.step(&values, rules, cx.dt, game_dt).with_view(&cx.input.view);

        let fog = fog_view(level, &setting_weights(level, eye, cluster), eye, bsp);
        if let Some((toward, intensity)) = fog.sun {
            out.sun = SunLight { intensity, toward };
        }
        // A material whose own setting is not there takes the view's fog, so
        // hidden fog needs no table.
        if cx.input.layers.shown(Layer::Fog) {
            out.fog = fog.constants;
            let own = self.custom_fog.iter().find(|(index, _)| Some(*index) == bsp).or(self.custom_fog.first());
            out.custom_fog = own.map(|(_, constants)| constants.clone()).unwrap_or_default();
        }

        out.sky = visible_sky(level, &visible.clusters);
        // `effect_update` marks an effect unseen when its location's cluster
        // is not in the camera cluster's stored row (Halo 3 Sapien
        // 0x1404FB36F, ODST 0x140562FAF).
        out.effect_pvs = effect_pvs_row(&level.portals, cluster, cx.input.all_clusters);
        // Halo 3 lights by the sky in view (`0x14082C570`), ODST by the
        // scenario's first wherever the camera is (`0x1408B9420`).
        let rule = GameRules::of(Some(game_of(odst))).sky.default_light;
        let sky = default_light_sky(level, rule, bsp.unwrap_or_default(), cluster, out.sky);
        if let Some(sky) = sky.and_then(|sky| level.assembly.skies.get(usize::from(sky))) {
            out.default_light = DefaultLight(sky.default_lighting());
        }
    }
}

fn game_of(odst: bool) -> GameId {
    if odst { GameId::Halo3Odst } else { GameId::Halo3 }
}

/// How Halo 3 and ODST draw a world.
pub struct Halo3Frame {
    odst: bool,
    level: Option<Halo3Level>,
    objects: Option<ObjectLayer<Halo3ModelRules>>,
    skies: Option<ObjectLayer<Halo3ModelRules>>,
    /// Everything else, in the order in which stages of one slot run.
    features: FeatureList<Halo3Game>,
    layers: AvailableLayers,
    editor: Option<Arc<dyn WorldEditor>>,
}

/// The features while they are listed, and which layers they belong to.
struct Listing {
    features: FeatureList<Halo3Game>,
    layers: Vec<Layer>,
}

/// Level wind is prepared with the camera. A standalone decorator patch still
/// uses the layer's preview clock and gust texture.
struct Decorators(DecoratorLayer<Halo3DecoratorPass>);

impl FrameFeature<Halo3Game> for Decorators {
    fn view(&self, cx: &ViewContext<'_>, state: &mut Halo3ViewState, out: &mut Halo3View) {
        if cx.world.assets.kind == WorldKind::Object {
            FrameFeature::<Halo3Game>::view(&self.0, cx, state, out);
        }
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo3Game>) {
        FrameFeature::<Halo3Game>::stages(&self.0, cx, out);
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo3Game>) {
        FrameFeature::<Halo3Game>::warm_stages(&self.0, cx, out);
    }

    fn images(&self, cx: &FrameContext<'_>, visit: &mut dyn FnMut(MaterialTexture, TextureKind)) {
        if cx.world.assets.kind == WorldKind::Object {
            FrameFeature::<Halo3Game>::images(&self.0, cx, visit);
        }
    }

    fn edited(&mut self, cx: &StepContext<'_>, edit: &EditReport) {
        FrameFeature::<Halo3Game>::edited(&mut self.0, cx, edit);
    }
}

impl Listing {
    fn push(&mut self, layer: Option<Layer>, feature: impl FrameFeature<Halo3Game> + 'static) {
        self.layers.extend(layer);
        self.features.push(layer, feature);
    }

    fn push_some(&mut self, layer: Option<Layer>, feature: Option<impl FrameFeature<Halo3Game> + 'static>) {
        if let Some(feature) = feature {
            self.push(layer, feature);
        }
    }
}

impl Halo3Frame {
    /// `scene`: all layers merged, every id final.
    pub(super) fn new(cx: &LoadCx<'_>, scene: &mut Scene, layers: Halo3Layers) -> Result<Self, LoadError> {
        let odst = is_odst(cx);
        let Halo3Layers {
            structure,
            mut objects,
            mut skies,
            water,
            decals,
            decorators,
            patchy_fog,
            antennas,
            effects,
            weather,
            flares,
            mut lights,
        } = layers;

        // These name rows of other layers, so they come after the merge.
        let shields = match &objects {
            Some(objects) => Some(SceneSink::over(scene, |sink| ShieldLayer::build(cx, sink, &Halo3ShieldRules { odst }, objects))?),
            None => None,
        };
        let shadows = SceneSink::over(scene, |sink| Halo3Shadows::load(cx, sink))?;
        if let (Some(lights), Some(shadows)) = (&mut lights, &shadows) {
            lights.use_casters(shadows.caster_set());
        }
        let self_shadow = SceneSink::over(scene, |sink| Halo3SelfShadow::load(cx, sink))?;
        let ssao = if odst { None } else { SceneSink::over(scene, |sink| Halo3Ssao::load(cx, sink))? };
        let visr = if odst { SceneSink::over(scene, |sink| Visr::load(cx, sink))? } else { None };
        let picture = SceneSink::over(scene, |sink| PictureEnd::load(cx, sink))?;
        let last_picture = if odst { LastPicture::of(cx.tags, &scene.materials) } else { None };

        let editor = objects.as_ref().map(|objects| {
            let sets = decorators.as_ref().map(DecoratorLayer::sets_builder);
            Arc::new(LevelEditor::new(game_of(odst), objects, sets)) as Arc<dyn WorldEditor>
        });
        let cloth = [objects.as_mut(), skies.as_mut()].map(|layer| layer.and_then(|layer| layer.cloth.take()));
        let level = cx.level.zip(structure).map(|(level, structure)| Halo3Level::load(cx, level, structure));

        let mut list = Listing { features: FeatureList::new(), layers: vec![Layer::Transparents] };
        if level.is_some() {
            // The materials fog themselves.
            list.layers.push(Layer::Fog);
        }
        list.push(None, Surfaces { odst });
        for cloth in cloth {
            list.push_some(Some(Layer::Objects), cloth);
        }
        list.push(None, ScopeScreen::load(cx, scene, odst));
        list.push_some(Some(Layer::Decals), decals);
        list.push_some(Some(Layer::Decorators), decorators.map(Decorators));
        list.push_some(Some(Layer::Post), ssao);
        list.push_some(Some(Layer::Shadows), shadows);
        list.push_some(Some(Layer::Shadows), self_shadow);
        list.push_some(Some(Layer::Lights), lights);
        list.push_some(Some(Layer::Water), water);
        list.push_some(Some(Layer::Objects), shields);
        list.push_some(Some(Layer::Objects), antennas);
        if let Some(EffectFeatures { particles, trails, distortion, .. }) = effects {
            if let Some(pass) = &distortion {
                cx.sink.stage(&pass.shader());
            }
            list.push_some(Some(Layer::Particles), particles);
            list.push_some(Some(Layer::Particles), trails);
            list.push_some(Some(Layer::Particles), distortion);
        }
        list.push_some(Some(Layer::Weather), weather);
        list.push_some(Some(Layer::Fog), patchy_fog);
        list.push_some(Some(Layer::Flares), flares);
        // Before the end of the picture: its blur lies over the VISR
        // (`0x1408757A7`, then `0x140875930`).
        list.push_some(None, visr);
        list.push(None, picture);
        list.push(None, OverlayFeature);
        list.push_some(None, last_picture);

        let layers = available(cx.game, scene.instances.iter().map(|row| row.layer).chain(list.layers));
        Ok(Self { odst, level, objects, skies, features: list.features, layers, editor })
    }

    fn stages(&self, cx: &FrameContext<'_>, warm: bool) -> FrameDesc {
        let mut list = StageList::new();
        self.features.stages(cx, warm, &mut list);
        let mut stages = list.finish();
        sort_effects_with_glass(&mut stages);
        let mut targets = self.features.targets(cx);
        let mut shaders = Vec::new();
        if stages.iter().any(|stage| stage.id == StageId::ScopeScreen && matches!(stage.kind, StageKind::FullScreen(_))) {
            let format = if cx.caps.unorm16 { wgpu::TextureFormat::Rg16Unorm } else { wgpu::TextureFormat::Rg16Float };
            targets.push(TargetDesc::sized(TargetId::ScopeScreen, format, SCOPE_SIZE));
            shaders.push(SCOPE_PASS.stage().clone());
        }
        if any_stage(&stages, &|stage| stage.id == StageId::BehindCopy && matches!(stage.kind, StageKind::Copy { to: BEHIND, .. })) {
            let target = TargetDesc::full(TargetId::Behind, cx.caps.hdr);
            if !targets.contains(&target) {
                targets.push(target);
            }
        }
        let has_history = targets.iter().any(|target| target.id == TargetId::PreviousPicture);
        surface_picture_reads(&mut stages, has_history);
        if !self.odst && stages.iter().any(|stage| stage.id == StageId::StipplePattern) {
            shaders.extend(pattern_shaders());
        }
        let mut frame = FrameDesc { targets, stages, shaders, hdr: HdrFormat::Srgb8, occlusion: None, coverage: cx.input.studio.is_some() };
        if !self.odst {
            clear_under_shadow_volumes(&mut frame);
        }
        show_backdrop_through(&mut frame, cx.world, &cx.visible.set);
        frame
    }

    /// The features that [`Self::features`] does not hold, because the walk asks
    /// them for more than a feature gives.
    fn held(&self) -> impl Iterator<Item = &dyn FrameFeature<Halo3Game>> {
        [&self.objects, &self.skies].into_iter().flatten().map(|layer| layer as &dyn FrameFeature<Halo3Game>)
    }

    fn held_mut(&mut self) -> impl Iterator<Item = &mut dyn FrameFeature<Halo3Game>> {
        let Self { objects, skies, .. } = self;
        [objects, skies].into_iter().flatten().map(|layer| layer as &mut dyn FrameFeature<Halo3Game>)
    }
}

/// Whether `test` holds for one of `stages` or of the stages of their sorted
/// groups.
fn any_stage(stages: &[StageDesc], test: &dyn Fn(&StageDesc) -> bool) -> bool {
    stages.iter().any(|stage| {
        test(stage)
            || matches!(&stage.kind, StageKind::Draw(draw) if draw.sorted_groups.iter().any(|group| any_stage(&group.stages, test)))
    })
}

/// Particles, weather and glass share the see-through sort. Of several such
/// stages, the last owns the effects.
fn sort_effects_with_glass(stages: &mut Vec<StageDesc>) {
    let is_glass_sort = |stage: &StageDesc| {
        stage.id == StageId::Transparents
            && matches!(&stage.kind, StageKind::Draw(draw) if draw.select.tags != DrawableTags::default())
    };
    if !stages.iter().any(is_glass_sort) {
        return;
    }
    let mut effects = Vec::new();
    let mut reads = Vec::new();
    stages.retain_mut(|stage| {
        if !matches!(stage.id, StageId::Transparents | StageId::Weather) {
            return true;
        }
        let StageKind::Draw(draw) = &mut stage.kind else { return true };
        if draw.select.tags != DrawableTags::default() || draw.effects.is_empty() {
            return true;
        }
        effects.append(&mut draw.effects);
        reads.append(&mut stage.reads);
        false
    });
    if let Some(stage) = stages.iter_mut().rfind(|stage| is_glass_sort(stage))
        && let StageKind::Draw(draw) = &mut stage.kind
    {
        draw.effects.extend(effects);
        for read in reads {
            if !stage.reads.contains(&read) {
                stage.reads.push(read);
            }
        }
    }
}

impl GameFrame for Halo3Frame {
    fn step(&mut self, cx: &StepContext<'_>, sim: &mut SimWorld) {
        for feature in self.held_mut() {
            feature.step(cx, sim);
        }
        self.features.step(cx, sim);
    }

    fn visible(&self, cx: &ViewContext<'_>, cluster: &mut CameraClusterState, state: &mut GameViewState) -> VisibleLevel {
        let mut visible = walk_level(cx, cluster, |_| WalkLimit::default());
        if let Some(level) = &self.level {
            if !cx.input.all_clusters && let Some(parts) = &level.structure.cluster_parts {
                parts.narrow(&mut visible);
            }
            // A sky draws only while a visible cluster names it, and of several
            // the first met.
            if let Some(skies) = &self.skies {
                let sky = visible_sky(&level.level, &visible.clusters);
                skies.show_sky(&mut visible, sky);
            }
        }
        if let (Some(objects), Some(state)) = (&self.objects, state.halo3_mut()) {
            state.objects = ObjectView::choose(cx, objects, &state.objects, &mut visible);
        }
        hide_layers(&mut visible, cx.world, cx.input.layers);
        visible
    }

    fn view(&self, cx: &ViewContext<'_>, visible: &VisibleLevel, state: &mut GameViewState, _exposure: ExposureValue) -> GameView {
        let mut view = Box::new(Halo3View {
            // White from above, what a level without a sun has.
            sun: SunLight { intensity: [1.0; 3], toward: [0.0, 0.0, -1.0] },
            fog: DISABLED,
            camera_effects: CameraFxValues::default().with_view(&cx.input.view),
            ..Halo3View::default()
        });
        if let Some(state) = state.halo3_mut() {
            if let Some(level) = &self.level {
                level.fill(cx, visible, self.odst, state, &mut view);
            }
            for feature in self.held() {
                feature.view(cx, state, &mut view);
            }
            self.features.view(cx, state, &mut view);
        }
        GameView::Halo3(view)
    }

    fn frame(&self, cx: &FrameContext<'_>) -> FrameDesc {
        match cx.input.color {
            Some(color) if color != DebugColor::Game => plain_level_frame(cx, color),
            _ => self.stages(cx, false),
        }
    }

    fn warm(&self, cx: &FrameContext<'_>, images: &mut dyn FnMut(MaterialTexture, TextureKind)) -> FrameDesc {
        for feature in self.held() {
            feature.images(cx, images);
        }
        if let Some(level) = &self.level {
            for (_, gust) in &level.wind.gusts {
                images(gust.clone(), TextureKind::D2);
            }
        }
        self.features.images(cx, images);
        self.stages(cx, true)
    }

    fn exposure_rule(&self) -> Option<Box<dyn ExposureRule>> {
        CameraExposure::of(game_of(self.odst)).map(|rule| Box::new(rule) as Box<dyn ExposureRule>)
    }

    fn new_view_state(&self) -> GameViewState {
        GameViewState::Halo3(Box::default())
    }

    fn editor(&self) -> Option<Arc<dyn WorldEditor>> {
        self.editor.clone()
    }

    fn layers(&self) -> AvailableLayers {
        self.layers
    }

    fn edited(&mut self, cx: &StepContext<'_>, edit: &EditReport) {
        for feature in self.held_mut() {
            feature.edited(cx, edit);
        }
        self.features.edited(cx, edit);
    }

    fn notes(&self) -> Vec<String> {
        Vec::new()
    }
}

// ---------------------------------------------------------------------------
// The surfaces and the see-through parts

/// Scope and history are view externs, bound by the material at draw time.
/// Keep their pixels for the surface stages that can bind them.
fn surface_picture_reads(stages: &mut [StageDesc], has_history: bool) {
    picture_reads_in(stages, has_history, &mut false, &mut false);
}

/// [`surface_picture_reads`] on `stages`, the stages of their sorted groups
/// first: those are drawn inside the list that holds them.
fn picture_reads_in(stages: &mut [StageDesc], has_history: bool, scope_ready: &mut bool, behind_ready: &mut bool) {
    for stage in stages {
        if let StageKind::Draw(draw) = &mut stage.kind
            && !draw.sorted_groups.is_empty()
        {
            let mut groups = draw.sorted_groups.to_vec();
            for group in &mut groups {
                picture_reads_in(&mut group.stages, has_history, scope_ready, behind_ready);
            }
            draw.sorted_groups = groups.into();
        }
        match (stage.id, &stage.kind) {
            (StageId::ScopeScreen, StageKind::Clear | StageKind::FullScreen(_)) => *scope_ready = true,
            (_, StageKind::Copy { to: BEHIND, .. }) => *behind_ready = true,
            (
                StageId::Albedo | StageId::ObjectAlbedoDecals | StageId::StaticLighting | StageId::StaticLightingFaded
                | StageId::SkyTransparents | StageId::Transparents,
                StageKind::Draw(_),
            ) => {
                if *scope_ready {
                    stage.reads.push((SCOPE_SCREEN, Read::Sample));
                }
                if has_history {
                    stage.reads.push((LAST_PICTURE, Read::Sample));
                }
                if *behind_ready && !stage.reads.iter().any(|(target, _)| *target == BEHIND) {
                    stage.reads.push((BEHIND, Read::Material));
                }
            }
            _ => {}
        }
    }
}

/// The passes of the structure, the objects and the sky.
struct Surfaces {
    odst: bool,
}

/// Fade bytes of what is not whole, by slot: cut, not rounded.
fn fade_bytes(cx: &FrameContext<'_>) -> Arc<[(u32, u8)]> {
    let kinds = SURFACES[0].0.union(SURFACES[1].0);
    let faded = cx.visible.set.instances.iter().map(|&(slot, fade)| (slot, (fade.clamp(0.0, 1.0) * 255.0) as u8));
    let mut faded: Vec<_> = faded.filter(|&(slot, byte)| {
        let row = cx.world.instance(slot);
        byte < u8::MAX && row.tags.intersects(kinds) && match cx.visible.set.parts_of(slot) {
            Some(parts) => !parts.is_empty(),
            None => match &row.parts {
                PartChoice::All => !cx.world.mesh(row.mesh).desc.parts.is_empty(),
                PartChoice::Some(parts) => !parts.is_empty(),
                PartChoice::None => false,
            },
        }
    }).collect();
    faded.sort_unstable();
    faded.into()
}

/// The light on opaque parts, over the albedo and the depth they left. `with`
/// fills in what differs.
pub(super) fn lit_stage(id: StageId, tags: DrawableTags, with: impl FnOnce(DrawStage) -> DrawStage) -> StageDesc {
    let draw = with(DrawStage { order: DrawOrder::ClusterTwoPass, ..opaque(tags, LIT) });
    StageDesc {
        targets: TargetSet { color: vec![TargetRef::Hdr, DARK_TARGET], depth: Some(TargetRef::Depth), inputs: Vec::new() },
        reads: SURFACE_READS.into(),
        depth_read_only: true,
        ..StageDesc::draw(id, draw)
    }
}

/// Albedo and normal of opaque parts.
fn albedo_stage(tags: DrawableTags, stencil_reference: u32, with: impl FnOnce(DrawStage) -> DrawStage) -> StageDesc {
    let draw = with(DrawStage { order: DrawOrder::ClusterTwoPass, ..opaque(tags, ALBEDO) });
    StageDesc { targets: surface_targets(), stencil_reference, ..StageDesc::draw(StageId::Albedo, draw) }
}

fn surface_targets() -> TargetSet {
    TargetSet { color: vec![ALBEDO_TARGET, NORMAL_TARGET], depth: Some(TargetRef::Depth), inputs: Vec::new() }
}

fn opaque(tags: DrawableTags, entry: EntryName) -> DrawStage {
    DrawStage { select: Select { tags, pass: PassFilter::Opaque }, entry, ..DrawStage::default() }
}

/// The view's camera on `slots` alone, with the parts the view chose of them.
pub(super) fn only(cx: &FrameContext<'_>, slots: Vec<(u32, f32)>) -> Arc<StageView> {
    let parts = slots.iter().filter_map(|(slot, _)| Some((*slot, cx.visible.set.parts_of(*slot)?.clone())));
    let mut parts: Vec<_> = parts.collect();
    parts.sort_unstable_by_key(|(slot, _)| *slot);
    Arc::new(StageView { view: cx.input.view, visible: Some(VisibleSet::new(slots, parts)), viewport: None })
}

impl Surfaces {
    fn push(&self, cx: &FrameContext<'_>, camouflaged: &[Camouflaged], warm: bool, out: &mut StageList<Halo3Game>) {
        let fades = if warm { Arc::from([]) } else { fade_bytes(cx) };
        let is_faded = !fades.is_empty();
        let hidden = nothing_of(camouflaged);

        out.push(
            Halo3Slot::Clear,
            StageDesc {
                targets: TargetSet { color: vec![ALBEDO_TARGET, NORMAL_TARGET, DARK_TARGET], depth: Some(TargetRef::Depth), inputs: Vec::new() },
                clear: Some(ClearValues { color: Some([0.0; 4]), depth: Some(DEPTH_CLEAR), stencil: Some(0) }),
                ..StageDesc::clear(StageId::Clear)
            },
        );
        if !self.odst && (warm || is_faded) {
            for stage in pattern_stages() {
                out.push(Halo3Slot::StipplePattern, stage);
            }
        }

        // A warm frame asks for whole and faded parts alike, and only a stage
        // that can fade has the second.
        let mode = if self.odst { StippleMode::OdstPairs } else { StippleMode::Halo3 };
        let stipple = (warm || is_faded).then(|| StippleDraw { mode, bytes: fades.clone() });
        let later = if self.odst { without_faded(&fades) } else { stipple.clone() };

        for (tags, reference) in SURFACES {
            let with = |draw| DrawStage { parts: hidden.clone(), stipple: stipple.clone(), ..draw };
            out.push(Halo3Slot::Albedo, albedo_stage(tags, reference, with));
        }
        // `render_albedo_decals` (`0x14085D870`): the parts of a model that are
        // decals, on the depth of its others.
        let decals = Select { tags: DrawableTags::OBJECT, pass: PassFilter::All };
        out.push(
            Halo3Slot::ObjectAlbedoDecals,
            StageDesc {
                targets: surface_targets(),
                stencil_reference: OBJECT_BIT,
                depth_read_only: true,
                ..StageDesc::draw(
                    StageId::ObjectAlbedoDecals,
                    DrawStage { select: decals, entry: DECAL, parts: hidden.clone(), stipple: later.clone(), ..DrawStage::default() },
                )
            },
        );
        out.push(Halo3Slot::AlbedoCopy, StageDesc::copy(StageId::AlbedoCopy, ALBEDO_TARGET, TargetRef::Hdr));
        for (tags, stencil_reference) in SURFACES {
            let with = |draw| DrawStage { parts: hidden.clone(), stipple: later.clone(), ..draw };
            out.push(Halo3Slot::StaticLighting, StageDesc { stencil_reference, ..lit_stage(StageId::StaticLighting, tags, with) });
        }
        if self.odst {
            let faded = match (warm, is_faded) {
                (true, _) => lit_faded_warm_stages(),
                (false, true) => lit_faded_stages(cx, &fades, hidden.as_ref()),
                (false, false) => Vec::new(),
            };
            for stage in faded {
                out.push(Halo3Slot::StaticLighting, stage);
            }
        }
    }
}

/// A sort of see-through parts of `tags`; `view`: not of all that the camera
/// sees.
fn see_through_stage(id: StageId, tags: DrawableTags, view: Option<Arc<StageView>>) -> StageDesc {
    let targets = TargetSet { color: vec![TargetRef::Hdr, DARK_TARGET], depth: Some(TargetRef::Depth), inputs: Vec::new() };
    let mut stage = transparents_stage(id, targets, TRANSPARENT_ENTRY);
    stage.reads.extend(SURFACE_READS);
    if let StageKind::Draw(draw) = &mut stage.kind {
        draw.select = Select { tags, pass: PassFilter::Transparent };
    }
    stage.view = view;
    stage
}

/// `c_player_view::render_transparents`: the blended parts of the sky in a sort
/// of their own, because the sky's origin is nobody's distance; then one list of
/// everybody else's, with the effects. `parts`: whether the see-through parts
/// show, or the effects alone.
///
/// A camouflaged object is one element of that list (Halo 3 Sapien
/// `0x1408603D7`, ODST `0x1408D5246`): `add_element` (`0x14084ADB0`) gets the
/// normal layer, no offset and the object's middle, so the list's own layer and
/// distance order place it among the parts of everybody else, part by part. Its
/// own parts, glass too, are not elements: `0x140860DC0` hands every one of them
/// to the object's context, which the element's callback (`0x14085D560`) draws.
fn push_see_through(cx: &FrameContext<'_>, parts: bool, camouflaged: &[Camouflaged], out: &mut StageList<Halo3Game>) {
    if parts {
        out.push(Halo3Slot::SkyTransparents, see_through_stage(StageId::SkyTransparents, DrawableTags::SKY, None));
    }
    let geometry = if parts { LEVEL.union(DrawableTags::OBJECT) } else { DrawableTags::default() };
    let mut list = see_through_stage(StageId::Transparents, geometry.union(EFFECTS), None);
    if let StageKind::Draw(draw) = &mut list.kind
        && !camouflaged.is_empty()
    {
        draw.parts = nothing_of(camouflaged);
        draw.sorted_groups = camouflaged.iter().enumerate().map(|(at, object)| camouflage_group(cx, object, at == 0)).collect();
    }
    out.push(Halo3Slot::Transparents, list);
}

/// What the sort draws at a camouflaged object's place. The picture behind is
/// resolved once, by the first element of camouflage the sort reaches
/// (`0x14084BDD0`, armed at the start of the see-through parts by
/// `0x14084BDA0`). Its copy leads the `first` group listed, and the planner
/// moves it to whichever group the sort draws first
/// (`render_plan::splice_groups`): layers and planes may put a nearer object
/// before the farthest.
fn camouflage_group(cx: &FrameContext<'_>, object: &Camouflaged, first: bool) -> SortedGroup {
    let view = only(cx, object.slots.clone());
    let mut stages = Vec::new();
    if first {
        stages.push(behind_copy());
    }
    stages.extend(camouflage_stages(Some(&view), object.is_whole));
    SortedGroup { center: object.center, offset: 0.0, stages }
}

impl FrameFeature<Halo3Game> for Surfaces {
    /// Halo 3 Sapien `0x141610F20`, ODST `0x1416F7790`: the tables of surfaces;
    /// only the second light differs. The lit picture is 8-bit sRGB in both
    /// (`0x140810950`, `0x14089AC90`).
    fn targets(&self, _cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        use wgpu::TextureFormat::{Rgb10a2Unorm, Rgba8UnormSrgb};
        out.push(TargetDesc::full(TargetId::Albedo, Rgba8UnormSrgb));
        out.push(TargetDesc::full(TargetId::Normal, Rgb10a2Unorm));
        out.push(TargetDesc::full(TargetId::Dark, if self.odst { Rgb10a2Unorm } else { Rgba8UnormSrgb }));
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo3Game>) {
        let camouflaged = camouflaged(cx);
        self.push(cx, &camouflaged, false, out);
        push_see_through(cx, cx.input.layers.shown(Layer::Transparents), &camouflaged, out);
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo3Game>) {
        self.push(cx, &[], true, out);
        push_see_through(cx, true, &[], out);
        match cx.world.assets.kind {
            WorldKind::Object => {
                out.push(Halo3Slot::Transparents, behind_copy());
                for stage in camouflage_stages(None, false) {
                    out.push(Halo3Slot::Transparents, stage);
                }
            }
            WorldKind::Level => {}
        }
    }
}

// ---------------------------------------------------------------------------
// Active camouflage

/// The instances of one family of objects that is camouflaged alike.
///
/// Such an object is not in the opaque passes. It is one element of the
/// see-through sort, by the middle of its root (`render_active_camo_object_context`,
/// MCC `0x1806E4150`): what lies behind it draws, then the object bends the
/// picture that is there (`active_camo`, which samples nothing but that
/// picture).
#[derive(Debug)]
struct Camouflaged {
    /// The root's middle, where it sorts.
    center: [f32; 3],
    /// Nothing of its own look is left.
    is_whole: bool,
    /// In the order of the view, with their fades.
    slots: Vec<(u32, f32)>,
}

/// How camouflaged an object is, as the byte the engine packs it into: as its
/// own state says with what its effects' camo parts add
/// ([`EffectWorld::effect_camo_amount`](blam_sim::effects::effect_world::EffectWorld::effect_camo_amount)),
/// else as much as what it hangs on.
fn camouflage_of(cx: &FrameContext<'_>, object: ObjectIndex) -> u8 {
    if cx.input.camouflaged() {
        return u8::MAX;
    }
    let states = cx.world.objects;
    let mut next = Some(object);
    while let Some(object) = next.filter(|object| object.at() < states.len()) {
        let amount = cx.sim.effects.effect_camo_amount(object, states.row(object).camo);
        let byte = (amount.clamp(0.0, 1.0) * 255.0) as u8;
        if byte > 0 {
            return byte;
        }
        next = states.objects().get(object).and_then(|row| row.parent);
    }
    0
}

/// The camouflaged objects in view, the farthest first.
fn camouflaged(cx: &FrameContext<'_>) -> Vec<Camouflaged> {
    let mut families: BTreeMap<(ObjectIndex, bool), Camouflaged> = BTreeMap::new();
    for &(slot, fade) in &cx.visible.set.instances {
        let row = cx.world.instance(slot);
        let Some(object) = row.object.filter(|_| row.tags.intersects(DrawableTags::OBJECT)) else { continue };
        let amount = camouflage_of(cx, object);
        if amount == 0 {
            continue;
        }
        let is_whole = amount == u8::MAX;
        let root = cx.world.objects.objects().get(object).map_or(object, |row| row.root);
        let family = families.entry((root, is_whole)).or_insert_with(|| Camouflaged {
            center: cx.world.sphere(slot).center,
            is_whole,
            slots: Vec::new(),
        });
        family.slots.push((slot, fade));
    }
    let mut found: Vec<Camouflaged> = families.into_values().collect();
    let depth = |object: &Camouflaged| cx.input.view.depth_of(object.center);
    found.sort_by(|a, b| depth(b).total_cmp(&depth(a)));
    found
}

/// The part lists of a stage that leaves camouflaged objects out. `None`: there
/// are none.
fn nothing_of(camouflaged: &[Camouflaged]) -> Option<Arc<StageParts>> {
    if camouflaged.is_empty() {
        return None;
    }
    let nothing: Arc<[u16]> = Arc::from([]);
    let mut parts: Vec<_> = camouflaged.iter().flat_map(|object| &object.slots).map(|(slot, _)| (*slot, nothing.clone())).collect();
    parts.sort_unstable_by_key(|(slot, _)| *slot);
    Some(Arc::new(StageParts(parts)))
}

fn behind_copy() -> StageDesc {
    StageDesc::copy(StageId::BehindCopy, TargetRef::Hdr, BEHIND)
}

/// An object under camouflage. Its albedo gives the depth, so that only the
/// nearest surface bends the picture. One that is not wholly camouflaged is lit
/// first and covered by as much as the amount says; the shader blends by it.
/// `view`: its instances; `None` for all objects.
fn camouflage_stages(view: Option<&Arc<StageView>>, is_whole: bool) -> Vec<StageDesc> {
    let objects = DrawableTags::OBJECT;
    let mut stages = vec![albedo_stage(objects, OBJECT_BIT, |draw| draw)];
    if !is_whole {
        stages.push(lit_stage(StageId::StaticLighting, objects, |draw| draw));
    }
    stages.push(StageDesc {
        targets: TargetSet { color: vec![TargetRef::Hdr, DARK_TARGET], depth: Some(TargetRef::Depth), inputs: Vec::new() },
        reads: vec![(BEHIND, Read::Sample)],
        depth_read_only: true,
        ..StageDesc::draw(StageId::Camo, DrawStage { select: Select { tags: objects, pass: PassFilter::All }, entry: CAMO, ..DrawStage::default() })
    });
    for stage in &mut stages {
        stage.view = view.cloned();
    }
    stages
}

// ---------------------------------------------------------------------------
// The picture in a scope's glass

/// The size of the picture (Halo 3 Sapien `0x140861530`, ODST `0x1408E4D00`).
const SCOPE_SIZE: [u32; 2] = [576, 320];
const SCOPE_ASPECT: f32 = 1.8;

/// The engine's shader 60, `sniper_scope`: edges of the depth in red. Each
/// texel compares the depths round one texel of the view. The game's shader
/// also puts into green where the stencil holds a thing that lives; a stage
/// cannot read the stencil, so green stays 0.
///
/// The pass moved past shader 60 in `render_albedo` is `first_person_albedo`
/// (Halo 3 `0x1407EBF30`, ODST `0x1408764D0`).
static SCOPE_PASS: LazyLock<ScreenPass> = LazyLock::new(|| {
    ScreenPass::new(
        "scope screen",
        1,
        1,
        r"
fn depth_at(p: vec2<i32>) -> f32 {
    return textureLoad(input0, clamp(p, vec2<i32>(0), vec2<i32>(textureDimensions(input0)) - vec2<i32>(1)), 0).r;
}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let uv = frag.xy / vec2<f32>(576.0, 320.0);
    let p = vec2<i32>(floor(rows[0].xy + uv * rows[0].zw));
    let line0 = vec3<f32>(depth_at(p + vec2<i32>(-1, -1)), depth_at(p + vec2<i32>(0, -1)), depth_at(p + vec2<i32>(1, -1)));
    let line1 = vec3<f32>(depth_at(p + vec2<i32>(-1, 0)), depth_at(p), depth_at(p + vec2<i32>(1, 0)));
    let line2 = vec2<f32>(depth_at(p + vec2<i32>(-1, 1)), depth_at(p + vec2<i32>(0, 1)));
    let across = vec4<f32>(line0.yz - line0.xy, line1.yz - line1.xy);
    let down = vec4<f32>(line1.xy - line0.xy, line2.xy - line1.xy);
    let edges = clamp(sqrt(across * across + down * down), vec4<f32>(0.0), vec4<f32>(1.0));
    return vec4<f32>(min(dot(edges, vec4<f32>(1.0)) * 500.0, 1.0), 0.0, 0.0, 0.0);
}
",
    )
});

/// The part of a view of `size` pixels that a scope shows, `[x, y, width,
/// height]`: the middle half each way, made as wide as the picture by cutting
/// the longer side (`c_tron_effect::resolve_and_process_z_camera`, MCC
/// `0x1806F9760`).
fn scope_window(size: [u32; 2]) -> [f32; 4] {
    let [width, height] = size.map(|side| side.max(1) as i32);
    let middle_half = |side: i32| {
        let (middle, quarter) = (side as f32 * 0.5, (side / 4) as f32);
        ((middle - quarter) as i32, (middle + quarter) as i32)
    };
    let ((mut x0, mut x1), (mut y0, mut y1)) = (middle_half(width), middle_half(height));
    let aspect = width as f32 / height as f32;
    if aspect > SCOPE_ASPECT + 0.001 {
        let wanted = ((y1 - y0) as f32 * SCOPE_ASPECT + 0.5).floor() as i32;
        let cut = (x1 - x0 - wanted) / 2;
        (x0, x1) = (x0 + cut, x1 - cut);
    } else if aspect < SCOPE_ASPECT - 0.001 {
        let wanted = ((x1 - x0) as f32 * (1.0 / SCOPE_ASPECT) + 0.5).floor() as i32;
        let cut = (y1 - y0 - wanted) / 2;
        (y0, y1) = (y0 + cut, y1 - cut);
    }
    [x0 as f32, y0 as f32, (x1 - x0) as f32, (y1 - y0) as f32]
}

/// The live screens on the Ghost's dashboard, the Gauss turret and scopes: a
/// shader with the flag `calculate Z camera` shows the depth of the middle of
/// the view. In ODST the request raised while drawing a material passes
/// through `0x140885D60` to the following frame's albedo pass.
struct ScopeScreen {
    odst: bool,
    asking: Vec<(u32, Arc<[ScopePart]>)>,
}

/// A mesh part that asks for the scope camera.
struct ScopePart {
    index: u16,
    kind: PartKind,
}

impl ScopeScreen {
    fn load(cx: &LoadCx<'_>, scene: &Scene, odst: bool) -> Self {
        let asking = asking((0u32..).zip(&scene.instances), &scene.meshes, &scene.materials);
        if !asking.is_empty() {
            cx.sink.stage(SCOPE_PASS.stage());
        }
        Self { odst, asking }
    }

    fn visible(&self, world: WorldRef<'_>, visible: &VisibleSet, transparents: bool) -> Option<ScopePicture> {
        let mut picture = None;
        for (slot, parts) in self.asking.iter().filter(|(slot, _)| visible.contains(*slot)) {
            let selected = visible.parts_of(*slot);
            let rest = &world.instance(*slot).parts;
            for part in parts.iter().filter(|part| {
                (transparents || part.kind == PartKind::Opaque)
                    && selected.map_or_else(|| match rest {
                        PartChoice::All => true,
                        PartChoice::Some(indices) => indices.contains(&part.index),
                        PartChoice::None => false,
                    }, |indices| indices.contains(&part.index))
            }) {
                if part.kind == PartKind::Opaque {
                    return Some(ScopePicture { opaque_reader: true });
                }
                picture = Some(ScopePicture { opaque_reader: false });
            }
        }
        picture
    }
}

/// The instances that show the picture, by slot.
fn asking<'a>(
    rows: impl Iterator<Item = (u32, &'a Instance)>,
    meshes: &[MeshEntry],
    materials: &[MaterialEntry],
) -> Vec<(u32, Arc<[ScopePart]>)> {
    let of_mesh: Vec<Arc<[ScopePart]>> = meshes.iter().map(|mesh| {
        mesh.desc.parts.iter().enumerate().filter_map(|(index, part)| {
            let index = u16::try_from(index).ok()?;
            materials.get(part.material.0 as usize)?.wants_scope_camera.then_some(ScopePart { index, kind: part.kind })
        }).collect()
    }).collect();
    rows.filter_map(|(slot, row)| {
        let parts = of_mesh.get(row.mesh.0 as usize)?;
        (!parts.is_empty()).then(|| (slot, parts.clone()))
    }).collect()
}

fn push_scope_screen(size: [u32; 2], is_opaque: bool, out: &mut StageList<Halo3Game>) {
    if is_opaque {
        out.push(
            Halo3Slot::Clear,
            StageDesc {
                targets: TargetSet { color: vec![SCOPE_SCREEN], ..TargetSet::default() },
                clear: Some(ClearValues { color: Some([0.0; 4]), depth: None, stencil: None }),
                ..StageDesc::clear(StageId::ScopeScreen)
            },
        );
    }
    out.push(Halo3Slot::ScopeScreen, SCOPE_PASS.draw(StageId::ScopeScreen, &[TargetRef::Depth], SCOPE_SCREEN, &[scope_window(size)]));
}

impl FrameFeature<Halo3Game> for ScopeScreen {
    fn view(&self, cx: &ViewContext<'_>, state: &mut Halo3ViewState, out: &mut Halo3View) {
        let game_picture = cx.input.color.is_none_or(|color| color == DebugColor::Game);
        let current = cx.visible.filter(|_| game_picture)
            .and_then(|visible| self.visible(cx.world, &visible.set, cx.input.layers.shown(Layer::Transparents)));
        out.scope_screen = if self.odst {
            state.scope_request.collect(cx.input.app_frame, current.is_some())
                .then(|| ScopePicture { opaque_reader: current.is_some_and(|picture| picture.opaque_reader) })
        } else {
            current
        };
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo3Game>) {
        if let Some(picture) = cx.game.halo3().and_then(|view| view.scope_screen.as_ref()) {
            push_scope_screen(cx.input.view.size, picture.opaque_reader, out);
        }
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo3Game>) {
        if !self.asking.is_empty() {
            push_scope_screen(cx.input.view.size, true, out);
        }
    }

    fn edited(&mut self, cx: &StepContext<'_>, edit: &EditReport) {
        if !edit.moved_only {
            self.asking = asking(cx.world.instances.iter(), &cx.world.assets.meshes, &cx.world.assets.materials);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What Sapien draws between two passes is only right in this order.
    #[test]
    fn the_slots_keep_the_games_order() {
        let mut list: StageList<Halo3Game> = StageList::new();
        for (slot, id) in [
            (Halo3Slot::Visr, StageId::Visr),
            (Halo3Slot::Transparents, StageId::Transparents),
            (Halo3Slot::SkyTransparents, StageId::SkyTransparents),
            (Halo3Slot::DecalsLit, StageId::DecalsLit),
            (Halo3Slot::StaticLighting, StageId::StaticLighting),
            (Halo3Slot::AlbedoCopy, StageId::AlbedoCopy),
            (Halo3Slot::Ssao, StageId::SsaoApply),
            (Halo3Slot::ScopeScreen, StageId::ScopeScreen),
            (Halo3Slot::DecalsAlbedo, StageId::DecalsAlbedo),
            (Halo3Slot::ObjectAlbedoDecals, StageId::ObjectAlbedoDecals),
            (Halo3Slot::Albedo, StageId::Albedo),
            (Halo3Slot::StipplePattern, StageId::StipplePattern),
        ] {
            list.push(slot, StageDesc::clear(id));
        }
        let order: Vec<_> = list.finish().iter().map(|stage| stage.id).collect();
        assert_eq!(
            order,
            [
                StageId::StipplePattern,
                StageId::Albedo,
                StageId::ObjectAlbedoDecals,
                StageId::DecalsAlbedo,
                StageId::ScopeScreen,
                StageId::SsaoApply,
                StageId::AlbedoCopy,
                StageId::StaticLighting,
                StageId::DecalsLit,
                StageId::SkyTransparents,
                StageId::Transparents,
                StageId::Visr,
            ]
        );
    }

    #[test]
    fn surface_reads_follow_the_pictures_this_recipe_makes() {
        let draw = || StageDesc::draw(StageId::Transparents, DrawStage::default());
        let mut object = [draw()];
        surface_picture_reads(&mut object, false);
        assert!(object[0].reads.is_empty());

        let mut scope = StageList::new();
        push_scope_screen([576, 320], true, &mut scope);
        let mut level = vec![draw()];
        level.extend(scope.finish());
        level.extend([draw(), behind_copy(), draw()]);
        surface_picture_reads(&mut level, true);
        assert_eq!(level[0].reads, [(LAST_PICTURE, Read::Sample)]);
        assert_eq!(level[3].reads, [(SCOPE_SCREEN, Read::Sample), (LAST_PICTURE, Read::Sample)]);
        assert_eq!(level[5].reads, [(SCOPE_SCREEN, Read::Sample), (LAST_PICTURE, Read::Sample), (BEHIND, Read::Material)]);
    }

    /// The window has the shape of the picture whatever the view's is.
    #[test]
    fn a_scope_shows_the_middle_of_the_view() {
        assert_eq!(scope_window([1800, 1000]), [450.0, 250.0, 900.0, 500.0]);
        // Too wide: 270 rows ask for 486 columns.
        assert_eq!(scope_window([1920, 540]), [717.0, 135.0, 486.0, 270.0]);
        // Too high: 500 columns ask for 278 rows.
        assert_eq!(scope_window([1000, 1000]), [250.0, 361.0, 500.0, 278.0]);
    }

    #[test]
    fn odst_scope_request_is_delayed_once_per_view_frame() {
        use crate::render::views::game_views::ScopeRequest;

        let mut view = ScopeRequest::default();
        let mut other_view = ScopeRequest::default();
        assert!(!view.collect(10, true));
        assert!(!view.collect(10, true), "rebuilding the same frame must not advance the request");
        assert!(view.collect(11, false), "the previous frame requested it");
        assert!(!other_view.collect(11, false), "another camera has no request");
        assert!(view.collect(11, false));
        assert!(!view.collect(12, false), "there was no request in the previous frame");
    }

    #[test]
    fn the_text_of_the_scope_is_valid() {
        SCOPE_PASS.assert_valid();
    }

    /// A camouflaged object is in none of the ordinary stages.
    #[test]
    fn the_stages_leave_camouflaged_objects_out() {
        assert_eq!(nothing_of(&[]), None);
        let object = |slots: &[u32]| Camouflaged { center: [0.0; 3], is_whole: true, slots: slots.iter().map(|slot| (*slot, 1.0)).collect() };
        let parts = nothing_of(&[object(&[9, 4]), object(&[7])]).expect("a list");
        assert_eq!(parts.0.iter().map(|(slot, _)| *slot).collect::<Vec<_>>(), [4, 7, 9]);
        assert!(parts.0.iter().all(|(_, parts)| parts.is_empty()));
    }

    /// Its own look stays under the camouflage unless that is complete, and the
    /// camouflage tests the depth its own surface left.
    #[test]
    fn a_half_camouflaged_object_is_lit_first() {
        let ids = |is_whole| camouflage_stages(None, is_whole).iter().map(|stage| stage.id).collect::<Vec<_>>();
        assert_eq!(ids(false), [StageId::Albedo, StageId::StaticLighting, StageId::Camo]);
        assert_eq!(ids(true), [StageId::Albedo, StageId::Camo]);
        let stages = camouflage_stages(None, true);
        assert!(!stages[0].depth_read_only && stages[1].depth_read_only);
        assert_eq!(stages[1].reads, [(BEHIND, Read::Sample)]);
    }

    /// Every switch of an object's page on, each feature's stages in the
    /// place `c_player_view::render` (Halo 3 Sapien `0x1407EA350`) draws them
    /// ([`Halo3Slot`]): albedo and decals, the static lighting, the shadows'
    /// apply and the lights after it, the see-through parts, the shield over
    /// them, then the bloom before the composite. With the switches off, none
    /// of the switched stages is there (the control).
    #[test]
    fn features_take_the_games_places() {
        use crate::harness::world_shot::WorldShot;
        use crate::render::render_studio::StudioSwitches;
        let Some(mut shot) = WorldShot::object(GameId::Halo3, (b"bipd", r"objects\characters\masterchief\masterchief")) else { return };
        let view = shot.opening_camera().view(GameRules::of(Some(GameId::Halo3)).camera, [640, 360]);
        let mut ids = |on: bool| {
            let mut input = shot.input(view);
            let switches = &mut Arc::make_mut(input.studio.as_mut().expect("an object's page")).switches;
            *switches = StudioSwitches { shield: on, self_shadow: on, bloom: on, lights: on, effects: on, ..*switches };
            shot.frame(&input).stages.stages.iter().map(|stage| stage.id).collect::<Vec<_>>()
        };
        let (on, off) = (ids(true), ids(false));
        // In draw order; a feature with nothing to draw for this object has no stage.
        let order: [&[StageId]; 9] = [
            &[StageId::Albedo],
            &[StageId::ObjectAlbedoDecals],
            &[StageId::StaticLighting],
            &[StageId::ShadowMap, StageId::ShadowApply, StageId::SelfShadowApply],
            &[StageId::RerenderLight, StageId::ObjectLights],
            &[StageId::Transparents],
            &[StageId::Shield],
            &[StageId::BloomSource, StageId::BloomThreshold, StageId::BloomDown, StageId::BloomBlurAcross, StageId::BloomBlurDown, StageId::BloomAdd],
            &[StageId::Composite],
        ];
        let places: Vec<(usize, usize)> = order.iter().enumerate()
            .flat_map(|(rank, ids)| on.iter().enumerate().filter(|(_, id)| ids.contains(id)).map(move |(at, _)| (rank, at)))
            .collect();
        for (rank, at) in &places {
            for (later, after) in &places {
                assert!(later <= rank || after > at, "{:?} at {at} before {:?} at {after}: {on:?}", on[*at], on[*after]);
            }
        }
        for required in [StageId::Albedo, StageId::StaticLighting, StageId::Transparents] {
            assert!(on.contains(&required), "no {required:?} in {on:?}");
        }
        for switched in [StageId::Shield, StageId::SelfShadowApply, StageId::RerenderLight] {
            assert!(!off.contains(&switched), "{switched:?} with its switch off: {off:?}");
        }
    }
}
