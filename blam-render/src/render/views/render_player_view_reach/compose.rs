//! [`ReachFrame`]: Reach's frame for a level and for an object of its own. The
//! list of its features, what a view sees of the world, and the values all of
//! them read. What a feature draws is in its own file; the frame's own surfaces
//! are in [`super::frame`].

use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_sim::render::camera_fx_settings::{CameraFxTable, ExposureRules};
use blam_sim::render::render_active_camo_reach::ReachCamo;
use blam_sim::scenario::scenario_sky::visible_sky;
use blam_sim::scenario::scenario_zone_state::LoadedLevel;
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::visibility::visibility_collection::CameraClusterState;
use blam_tags::game::GameId;

use super::frame::{Shadows, Surfaces};
use crate::decorators::decorator_layer::DecoratorLayer;
use crate::decorators::decorators_reach::ReachDecoratorPass;
use crate::effects::decals::{DecalLayer, ReachDecalRules};
use crate::effects::decals_reach::EffectDecalLayer;
use crate::effects::effect_feed::EffectLayer;
use crate::effects::effect_scenery::EffectFeatures;
use crate::effects::rain_reach::ReachRain;
use crate::main::preview_load::{LoadCx, LoadError};
use crate::rasterizer::rasterizer_stipple_reach::{StipplePattern, fade_byte};
use crate::render::camera_fx_settings::CameraExposure;
use crate::render::lighting_interface_reach::gel::ReachGel;
use crate::render::render_debug::OverlayFeature;
use crate::render::render_debug_structure::DebugColor;
use crate::render::render_flares::FlareFeature;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_game_frame::{ExposureRule, FrameContext, FrameFeature, GameFrame, StageList, StepContext, ViewContext};
use crate::render::render_layer_filter::{AvailableLayers, FeatureList, Layer, available, hide_layers};
use crate::render::render_lightmap_shadows_reach::ReachShadows;
use crate::render::render_lights_reach::ReachLights;
use crate::render::render_object_imposters::ObjectImposters;
use crate::render::render_object_layer::{ObjectLayer, ObjectView};
use crate::render::render_objects_reach::ReachModelRules;
use crate::render::render_patchy_fog::PatchyFog;
use crate::render::render_planar_fog_reach::ReachPlanarFogs;
use crate::render::render_scene::Scene;
use crate::render::render_scene_patch::{EditReport, LevelEditor, WorldEditor};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_scope_screen::{SCOPE_SCREEN, ScopeScreen, scope_target};
use crate::render::render_shields::{ReachShieldRules, ShieldLayer};
use crate::render::render_ssao_reach::ReachSsao;
use crate::render::render_stages::{FrameDesc, HdrFormat, Read, StageKind, TargetRef};
use crate::render::render_structure::StructureLayer;
use crate::render::render_visibility::{VisibleLevel, WalkLimit, cull_all, walk_level};
use crate::render::render_visibility_reach::ReachInstanceOrder;
use crate::render::render_water::WaterFeature;
use crate::render::render_world::SimWorld;
use crate::render::screen_picture_end::PictureEnd;
use crate::render::studio_camouflage::show_backdrop_through;
use crate::render::views::game_views::{ReachGame, ReachView};
use crate::render::views::render_plain_frame::plain_level_frame;
use crate::render::views::render_view_frame::{ExposureValue, GameView, GameViewState};
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::sky_atm::screen_fog::ScreenFog;
use crate::structures::structure_instance_imposters::InstanceImposters;

/// What the layers of a load made. An object of its own has none of a level's.
pub(in crate::render::views) struct ReachLayers {
    pub structure: Option<StructureLayer>,
    pub objects: Option<ObjectLayer<ReachModelRules>>,
    pub skies: Option<ObjectLayer<ReachModelRules>>,
    pub screen_fog: Option<ScreenFog>,
    pub planar_fog: Option<ReachPlanarFogs>,
    pub patchy_fog: Option<PatchyFog>,
    pub decorators: Option<DecoratorLayer<ReachDecoratorPass>>,
    pub instance_imposters: Option<InstanceImposters>,
    pub object_imposters: Option<ObjectImposters>,
    pub decals: Option<DecalLayer<ReachDecalRules>>,
    pub effect_decals: Option<EffectDecalLayer>,
    pub water: Option<WaterFeature>,
    pub rain: Option<ReachRain>,
    pub antennas: Option<EffectLayer>,
    pub effects: Option<EffectFeatures>,
    pub flares: Option<FlareFeature>,
    pub lights: Option<ReachLights>,
}

/// A level's own part of the frame. The level is shared, not copied.
struct ReachLevel {
    level: LoadedLevel,
    /// In which order a view collects its placed instances, and which of them
    /// it asks the GPU about.
    order: Arc<ReachInstanceOrder>,
    camera_effects: CameraFxTable,
}

/// How Halo: Reach draws a world.
pub struct ReachFrame {
    level: Option<ReachLevel>,
    /// Clouds of the scenario's skies.
    gel: Option<ReachGel>,
    objects: Option<ObjectLayer<ReachModelRules>>,
    skies: Option<ObjectLayer<ReachModelRules>>,
    instance_imposters: Option<InstanceImposters>,
    object_imposters: Option<ObjectImposters>,
    /// Everything else, in the order in which stages of one slot run.
    features: FeatureList<ReachGame>,
    layers: AvailableLayers,
    editor: Option<Arc<dyn WorldEditor>>,
}

/// The features while they are listed, and which layers they belong to.
struct Listing {
    features: FeatureList<ReachGame>,
    layers: Vec<Layer>,
}

impl Listing {
    fn push(&mut self, layer: Option<Layer>, feature: impl FrameFeature<ReachGame> + 'static) {
        self.layers.extend(layer);
        self.features.push(layer, feature);
    }

    fn push_some(&mut self, layer: Option<Layer>, feature: Option<impl FrameFeature<ReachGame> + 'static>) {
        if let Some(feature) = feature {
            self.push(layer, feature);
        }
    }
}

impl ReachFrame {
    /// `scene`: all layers merged, every id final.
    pub(in crate::render::views) fn new(cx: &LoadCx<'_>, scene: &mut Scene, layers: ReachLayers) -> Result<Self, LoadError> {
        let ReachLayers {
            structure,
            mut objects,
            mut skies,
            screen_fog,
            planar_fog,
            patchy_fog,
            decorators,
            instance_imposters,
            object_imposters,
            decals,
            effect_decals,
            water,
            rain,
            antennas,
            effects,
            flares,
            lights,
        } = layers;

        // These name rows of other layers, so they come after the merge.
        let shields = match &objects {
            Some(objects) => Some(SceneSink::over(scene, |sink| ShieldLayer::build(cx, sink, &ReachShieldRules, objects))?),
            None => None,
        };
        let shadows = SceneSink::over(scene, |sink| ReachShadows::load(cx, sink))?;
        let ssao = SceneSink::over(scene, |sink| ReachSsao::load(cx, sink))?;
        let picture = SceneSink::over(scene, |sink| PictureEnd::load(cx, sink))?;
        let stipple = SceneSink::over(scene, |sink| StipplePattern::load(cx, sink))?;

        let editor = objects.as_ref().map(|objects| {
            let sets = decorators.as_ref().map(DecoratorLayer::sets_builder);
            Arc::new(LevelEditor::new(GameId::HaloReach, objects, sets)) as Arc<dyn WorldEditor>
        });
        let cloth = [objects.as_mut(), skies.as_mut()].map(|layer| layer.and_then(|layer| layer.cloth.take()));
        let level = match (cx.level, &structure) {
            (Some(level), Some(structure)) => {
                let mut notes = Vec::new();
                let camera_effects = CameraFxTable::load(cx.tags, level, &mut notes);
                for note in notes {
                    cx.note(note);
                }
                let order = Arc::new(ReachInstanceOrder::load(level, &structure.origins));
                Some(ReachLevel { level: level.clone(), order, camera_effects })
            }
            _ => None,
        };

        let mut list = Listing { features: FeatureList::new(), layers: vec![Layer::Transparents] };
        let camouflage = objects.as_ref().and_then(|_| {
            cx.tags.noted(cx.tags.runtime::<ReachCamo>((b"matg", r"globals\globals"), &()))
        });
        list.push(None, Surfaces::new(scene, cx.level.zip(structure.as_ref()), camouflage, stipple));
        for cloth in cloth {
            list.push_some(Some(Layer::Objects), cloth);
        }
        list.push(None, ScopeScreen::<ReachGame>::load(cx, scene)?);
        list.push_some(Some(Layer::Decorators), decorators);
        list.push_some(Some(Layer::Decals), decals);
        // In every pass after the level's own (Sapien 0x1404FDE90).
        list.push_some(Some(Layer::Decals), effect_decals);
        list.push_some(Some(Layer::Post), ssao);
        if let Some(shadows) = shadows {
            // Its mask is cleared and the single pass laid through it in every
            // frame, with or without shadows; the wrapper hides the shadows.
            list.push(None, Shadows(shadows));
            list.layers.push(Layer::Shadows);
        }
        list.push_some(Some(Layer::Lights), lights);
        list.push_some(Some(Layer::Water), water);
        list.push_some(Some(Layer::Fog), screen_fog);
        list.push_some(Some(Layer::Fog), planar_fog);
        list.push_some(Some(Layer::Fog), patchy_fog);
        list.push_some(Some(Layer::Objects), shields);
        list.push_some(Some(Layer::Objects), antennas);
        if let Some(EffectFeatures { particles, trails, cheap, distortion, .. }) = effects {
            list.push_some(Some(Layer::Particles), particles);
            list.push_some(Some(Layer::Particles), trails);
            list.push_some(Some(Layer::Particles), cheap);
            list.push_some(Some(Layer::Particles), distortion);
        }
        list.push_some(Some(Layer::Weather), rain);
        list.push_some(Some(Layer::Flares), flares);
        list.push(None, picture);
        list.push(None, OverlayFeature);

        let layers = available(cx.game, scene.instances.iter().map(|row| row.layer).chain(list.layers));
        Ok(Self {
            level,
            gel: ReachGel::load(cx)?,
            objects,
            skies,
            instance_imposters,
            object_imposters,
            features: list.features,
            layers,
            editor,
        })
    }

    /// What the camera sees, before anything is left out or put in the place of
    /// something else.
    fn walk(&self, cx: &ViewContext<'_>, cluster: &mut CameraClusterState) -> VisibleLevel {
        let Some(level) = &self.level else {
            return VisibleLevel { set: cull_all(cx, &cx.input.view), clusters: Vec::new(), start: None, outside: false, overflowed: false, walk: None };
        };
        let mut visible = walk_level(cx, cluster, |_| WalkLimit::default());
        if cx.input.all_clusters {
            visible.set = cull_all(cx, &cx.input.view);
        } else {
            level.order.arrange(cx.world, &cx.input.view, &mut visible);
        }
        visible
    }

    /// The camera effects that `cluster` asks for.
    fn camera_effects_row(&self, cluster: Option<ClusterReference>) -> Option<u16> {
        let cluster = cluster?;
        let level = &self.level.as_ref()?.level;
        *level.assembly.bsp(cluster.bsp)?.camera_fx.get(usize::from(cluster.cluster))?
    }

    fn stages(&self, cx: &FrameContext<'_>, warm: bool) -> FrameDesc {
        let mut list = StageList::new();
        self.features.stages(cx, warm, &mut list);
        let mut targets = self.features.targets(cx);
        for feature in self.stand_ins() {
            feature.targets(cx, &mut targets);
            if warm {
                feature.warm_stages(cx, &mut list);
            } else if cx.input.layers.shown(Layer::Imposters) {
                feature.stages(cx, &mut list);
            }
        }
        let mut stages = list.finish();
        // Blended sky and world materials sample the atmosphere table through
        // a view extern. Without a table pass they use their empty texture.
        if stages.iter().any(|stage| stage.id == StageId::FogTable) {
            for stage in stages.iter_mut().filter(|stage| matches!(stage.id, StageId::SkyTransparents | StageId::Transparents | StageId::CheapParticles | StageId::DistortionAccumulate)) {
                let table = TargetRef::Frame(TargetId::FogTable);
                if !stage.reads.iter().any(|(read, _)| *read == table) {
                    stage.reads.push((table, Read::Sample));
                }
            }
        } else {
            targets.retain(|target| target.id != TargetId::FogTable);
        }
        // Patchy fog has two entries on one material: the prepass writes
        // both sheets, then the sorted draw reads them.
        if stages.iter().any(|stage| stage.id == StageId::PatchyFogLayers) {
            for stage in stages.iter_mut().filter(|stage| stage.id == StageId::Transparents) {
                stage.reads.extend([TargetId::PatchyOpticalDepth, TargetId::PatchyColor].map(|id| (TargetRef::Frame(id), Read::Sample)));
            }
        }
        // The shadow feature clears the mask even when shadows are hidden.
        // Only recipes that include that feature bind it in the lit passes.
        if targets.iter().any(|target| target.id == TargetId::ShadowMask) {
            for stage in stages.iter_mut().filter(|stage| matches!(stage.id, StageId::StaticLighting | StageId::CamoLight)) {
                stage.reads.push((TargetRef::Frame(TargetId::ShadowMask), Read::Sample));
            }
        }
        // The shaders with a scope's glass read it through a view extern.
        if let Some(target) = scope_target::<ReachGame>(&stages, cx.caps) {
            targets.push(target);
            let ready = stages.iter().position(|stage| stage.id == StageId::ScopeScreen).unwrap_or(stages.len());
            let shows_glass = |id: StageId| {
                matches!(
                    id,
                    StageId::SinglePassObjects | StageId::SinglePass | StageId::SinglePassFar | StageId::Albedo
                        | StageId::ObjectAlbedoDecals | StageId::StaticLighting | StageId::CamoLight | StageId::SkyTransparents | StageId::Transparents
                )
            };
            for stage in stages.iter_mut().skip(ready + 1).filter(|stage| shows_glass(stage.id) && matches!(stage.kind, StageKind::Draw(_))) {
                stage.reads.push((SCOPE_SCREEN, Read::Sample));
            }
        }
        let mut frame = FrameDesc {
            targets,
            stages,
            shaders: Vec::new(),
            // The level's picture has no alpha to keep. An object's has: the
            // backdrop shows where nothing was drawn.
            hdr: if cx.input.studio.is_some() { HdrFormat::Wide } else { HdrFormat::Packed },
            coverage: cx.input.studio.is_some(),
            occlusion: if warm { None } else { self.level.as_ref().map(|level| level.order.clone()) },
        };
        show_backdrop_through(&mut frame, cx.world, &cx.visible.set);
        frame
    }

    /// Imposters of instances, then of objects (`c_imposter_renderer::render`,
    /// MCC `0x18025AFFC`).
    fn stand_ins(&self) -> impl Iterator<Item = &dyn FrameFeature<ReachGame>> {
        let instances = self.instance_imposters.as_ref().map(|feature| feature as &dyn FrameFeature<ReachGame>);
        let objects = self.object_imposters.as_ref().map(|feature| feature as &dyn FrameFeature<ReachGame>);
        instances.into_iter().chain(objects)
    }

    /// The features that [`Self::features`] does not hold, because the walk asks
    /// them for more than a feature gives.
    fn held(&self) -> impl Iterator<Item = &dyn FrameFeature<ReachGame>> {
        let layers = [&self.objects, &self.skies].into_iter().flatten().map(|layer| layer as &dyn FrameFeature<ReachGame>);
        layers.chain(self.stand_ins())
    }

    fn held_mut(&mut self) -> impl Iterator<Item = &mut dyn FrameFeature<ReachGame>> {
        let Self { objects, skies, instance_imposters, object_imposters, .. } = self;
        let layers = [objects, skies].into_iter().flatten().map(|layer| layer as &mut dyn FrameFeature<ReachGame>);
        let instances = instance_imposters.as_mut().map(|feature| feature as &mut dyn FrameFeature<ReachGame>);
        let stand_ins = object_imposters.as_mut().map(|feature| feature as &mut dyn FrameFeature<ReachGame>);
        layers.chain(instances).chain(stand_ins)
    }
}

impl GameFrame for ReachFrame {
    fn step(&mut self, cx: &StepContext<'_>, sim: &mut SimWorld) {
        for feature in self.held_mut() {
            feature.step(cx, sim);
        }
        self.features.step(cx, sim);
    }

    fn visible(&self, cx: &ViewContext<'_>, cluster: &mut CameraClusterState, state: &mut GameViewState) -> VisibleLevel {
        let mut visible = self.walk(cx, cluster);
        // A sky draws only while a visible cluster names it, and of several the
        // first met (MCC reach_tag_test `0x180252100`).
        if let (Some(level), Some(skies)) = (&self.level, &self.skies)
            && !cx.input.all_clusters
        {
            let sky = visible_sky(&level.level, &visible.clusters);
            skies.show_sky(&mut visible, sky);
        }
        if let Some(state) = state.reach_mut() {
            if let Some(objects) = &self.objects {
                state.objects = ObjectView::choose(cx, objects, &state.objects, &mut visible);
            }
            state.imposters = Default::default();
            if cx.input.layers.shown(Layer::Imposters) {
                let view = &cx.input.view;
                state.imposters = self.instance_imposters.as_ref().map(|imposters| imposters.select(view, &mut visible)).unwrap_or_default();
                if let Some(imposters) = &self.object_imposters {
                    state.imposters.objects = imposters.select(&state.objects, &mut visible);
                }
            }
        }
        hide_layers(&mut visible, cx.world, cx.input.layers);
        // A byte of zero submits neither opaque nor see-through pieces
        // (Sapien 0x140B628E0 and 0x140B64350).
        visible.set.instances.retain(|&(slot, fade)| {
            cx.world.instance(slot).layer != Layer::Instances || fade_byte(fade) != 0
        });
        visible
    }

    fn view(&self, cx: &ViewContext<'_>, visible: &VisibleLevel, state: &mut GameViewState, _exposure: ExposureValue) -> GameView {
        let mut view = Box::new(ReachView::default());
        if let Some(state) = state.reach_mut() {
            view.objects = state.objects.clone();
            view.imposters = std::mem::take(&mut state.imposters);
            view.gel = self.gel.as_ref().map(|gel| Arc::new(gel.at(cx.time)));
            if let Some(level) = &self.level {
                view.instance_order = Some(level.order.clone());
                view.sky = visible_sky(&level.level, &visible.clusters);
                // Sapien's `effect_update` (0x1405C49D0) marks an effect unseen
                // when its location's cluster is not in the PVS (0x140432420,
                // 0x140432520), the camera cluster's stored row (0x1404BB6C0).
                view.effect_pvs = cx.world.assets.visibility.as_ref().and_then(|level| level.effect_pvs_row(visible.start, cx.input.all_clusters));
                let start = || level.level.start.as_ref().and_then(|start| level.level.cluster_at(start.position));
                let row = self.camera_effects_row(visible.start.or_else(start));
                let rules = &ExposureRules::REACH;
                view.camera_effects = state.light.camera_fx.step(&level.camera_effects.values(row, rules), rules, cx.dt, cx.dt);
            }
            for feature in self.held() {
                feature.view(cx, state, &mut view);
            }
            self.features.view(cx, state, &mut view);
        }
        GameView::Reach(view)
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
        self.features.images(cx, images);
        // A cloud picture is bound by the lights and decorators that it falls on;
        // the first of them may come into view later.
        if let Some(gel) = &self.gel {
            for image in gel.images.iter().flatten() {
                images(image.clone(), TextureKind::D2);
            }
        }
        self.stages(cx, true)
    }

    fn exposure_rule(&self) -> Option<Box<dyn ExposureRule>> {
        CameraExposure::of(GameId::HaloReach).map(|rule| Box::new(rule) as Box<dyn ExposureRule>)
    }

    fn new_view_state(&self) -> GameViewState {
        GameViewState::Reach(Box::default())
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::render_frame_slots::ReachSlot;
    use crate::render::render_stages::StageDesc;

    /// What Sapien draws between two passes is only right in this order.
    #[test]
    fn the_slots_keep_the_games_order() {
        let mut list: StageList<ReachGame> = StageList::new();
        for (slot, id) in [
            (ReachSlot::Transparents, StageId::Transparents),
            (ReachSlot::SkyTransparents, StageId::SkyTransparents),
            (ReachSlot::ScreenLights, StageId::ScreenLights),
            (ReachSlot::PreTransparentScreenEffects, StageId::ScreenShaders),
            (ReachSlot::StaticLighting, StageId::StaticLighting),
            (ReachSlot::SinglePassMask, StageId::SinglePassMask),
            (ReachSlot::ObjectAlbedoDecals, StageId::ObjectAlbedoDecals),
            (ReachSlot::Albedo, StageId::Albedo),
            (ReachSlot::SinglePassFar, StageId::SinglePassFar),
            (ReachSlot::SinglePass, StageId::SinglePass),
            (ReachSlot::DepthPrepass, StageId::DepthPrepass),
        ] {
            list.push(slot, StageDesc::clear(id));
        }
        let order: Vec<_> = list.finish().iter().map(|stage| stage.id).collect();
        assert_eq!(
            order,
            [
                StageId::DepthPrepass,
                StageId::SinglePass,
                StageId::SinglePassFar,
                StageId::Albedo,
                StageId::ObjectAlbedoDecals,
                StageId::SinglePassMask,
                StageId::StaticLighting,
                StageId::ScreenShaders,
                StageId::ScreenLights,
                StageId::SkyTransparents,
                StageId::Transparents,
            ]
        );
    }
}
