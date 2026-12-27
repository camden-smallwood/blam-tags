//! [`Halo4Frame`]: how Halo 4 and Halo 2 Anniversary's multiplayer draw a level
//! and an object of its own. The list of the frame's features, what a view sees
//! of the world, and the passes that belong to no feature: the surfaces, the
//! stipple pattern, the single-pass composite and the see-through parts. What a
//! feature draws is in its own file; [`Halo4Slot`] orders them all.
//!
//! `c_player_view::render` (360 `0x82A3A9E0`, Halo 4 tag_test `0x1408B63C0`,
//! Halo 2 Anniversary tag_test `0x1408B3240`) draws in this order:
//!
//! 1. The stipple pattern, then what is lit in one pass: decorators, imposters
//!    of instances, imposters of objects. They leave a finished picture in the
//!    albedo target and mark their pixels in the stencil.
//! 2. Albedo and normal of every opaque part (360 `0x82B1AC70`), and the parts
//!    and decals that lie on them.
//! 3. The shadow mask.
//! 4. The baked light, which reads all three, then the marked pixels of the
//!    first step through the shadow mask into the same picture.
//! 5. See-through parts that take the shadow mask, in the order of the walk.
//! 6. Lights, decals on the lit picture, water and fog.
//! 7. The other see-through parts: the sky's own first, then everybody else's in
//!    one sort with the effects.
//! 8. What lies over all of it, and the end of the picture.

mod instance_visibility;
#[cfg(test)]
mod kit_tests;

use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_shade::shader_library::engine_shaders::{HALO4_SHADOW_SINGLE_PASS_APPLY, HALO4_STENCIL_STIPPLE};
use blam_shade::uniform_writer::UniformValue;
use blam_sim::render::camera_fx_settings::{CameraFxTable, ExposureRules};
use blam_sim::render::lighting_interface_halo4::zone_set_lit_clear;
use blam_sim::render::render_view::View;
use blam_sim::scenario::scenario_zone_sets::BspSelection;
use blam_sim::scenario::scenario_zone_state::LoadedLevel;
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::visibility::visibility_collection::{CameraClusterState, FadeRange};
use blam_tags::game::GameId;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use blam_tags::math::real_math::Aabb;

use self::instance_visibility::InstanceVisibility;
use crate::decorators::decorator_layer::DecoratorLayer;
use crate::decorators::decorators_halo4::H4DecoratorPass;
use crate::effects::decals::DecalLayer;
use crate::effects::decals_halo4::H4DecalRules;
use crate::effects::effect_feed::EffectLayer;
use crate::effects::effect_scenery::EffectFeatures;
use crate::main::preview_load::{LoadCx, LoadError};
use crate::rasterizer::rasterizer_render_targets::DEPTH_CLEAR;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::{CompareKey, CullKey, PassState};
use crate::rasterizer::rasterizer_stencil_modes::{StencilMode, pattern_state};
use crate::rasterizer::rasterizer_vertex_definitions::{VertexFormat, VertexLayout, attribute};
use crate::render::camera_fx_settings::CameraExposure;
use crate::render::color_grading_halo4::LevelGrading;
use crate::render::render_debug::OverlayFeature;
use crate::render::render_debug_structure::DebugColor;
use crate::render::render_flares::FlareFeature;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::Halo4Slot;
use crate::render::render_game_frame::{ExposureRule, FrameContext, FrameFeature, GameFrame, StageList, StepContext, ViewContext};
use crate::render::render_holograms_halo4::H4Holograms;
use crate::render::render_instance::{DrawableTags, Instance, InstanceLighting, PartChoice, PickId};
use crate::render::render_layer_filter::{AvailableLayers, FeatureList, Layer, available, hide_layers};
use crate::render::render_light_cones_halo4::H4LightCones;
use crate::render::render_lightmap_shadows_halo4::H4ObjectShadows;
use crate::render::render_lightmap_shadows_halo4::self_shadow::H4SelfShadow;
use crate::render::render_lightmap_shadows_halo4::sun::H4SunShadows;
use crate::render::render_lights_halo4::forward::H4ForwardLights;
use crate::render::render_lights_halo4::screen::H4ScreenLights;
use crate::render::render_mesh::{MeshDesc, MeshPart, PartKind};
use crate::render::render_object_imposters::ObjectImposters;
use crate::render::render_object_layer::{ObjectLayer, ObjectView};
use crate::render::render_objects_halo4::active_camo::H4ActiveCamo;
use crate::render::render_objects_halo4::{H4ModelRules, H4ObjectDecals};
use crate::render::render_patchy_fog_halo4::H4PatchyDraw;
use crate::render::render_scene::Scene;
use crate::render::render_scene_patch::{EditReport, LevelEditor, WorldEditor};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_shields::{Halo4ShieldRules, ShieldLayer};
use crate::render::render_stages::{
    ClearValues, DrawOrder, DrawStage, FrameDesc, HdrFormat, PassFilter, Read, Select, SortedGroup, StageDesc, StageKind, StageView, StippleDraw,
    StippleMode, TargetDesc, TargetRef, TargetSet,
};
use crate::render::render_structure::StructureLayer;
use crate::render::render_transparents::{TRANSPARENT_ENTRY, transparents_stage};
use crate::render::render_visibility::{VisibleLevel, VisibleSet, WalkLimit, cull_all, walk_level};
use crate::render::render_water::WaterFeature;
use crate::render::render_world::SimWorld;
use crate::render::screen_picture_end::PictureEnd;
use crate::render::studio_camouflage::show_backdrop_through;
use crate::render::screen_postprocess_halo4::h2a_gbuffer_clears;
use crate::render::views::game_views::{Halo4Game, Halo4View};
use crate::render::views::render_plain_frame::plain_level_frame;
use crate::render::views::render_view_frame::{ExposureValue, GameView, GameViewState};
use crate::render_methods::gen3_entries::{ALBEDO, ALBEDO_AS_DECAL, LIT, SHADOWED_TRANSPARENT};
use crate::render_methods::render_method_submit::{EntryName, MaterialEntry, MaterialId, MaterialTexture};
use crate::render_methods::shader_pass::ShaderPass;
use crate::sky_atm::atmosphere_fog_halo4::sample_h4_fog;
use crate::sky_atm::light_shafts_halo4::H4LightShafts;
use crate::sky_atm::screen_fog::ScreenFog;
use crate::sky_atm::volume_fog_halo4::H4VolumeFog;
use crate::structures::structure_instance_imposters::{InstanceImposters, fade_byte};

const ALBEDO_TARGET: TargetRef = TargetRef::Frame(TargetId::Albedo);
const NORMAL_TARGET: TargetRef = TargetRef::Frame(TargetId::Normal);
const SHADOW_MASK_TARGET: TargetRef = TargetRef::Frame(TargetId::ShadowMask);

/// Everything with parts of its own.
const SCENE: DrawableTags = DrawableTags::STRUCTURE.union(DrawableTags::INSTANCE).union(DrawableTags::OBJECT).union(DrawableTags::SKY);
/// Whose see-through parts sort together. The sky has a sort of its own.
const SORTED: DrawableTags = DrawableTags::STRUCTURE.union(DrawableTags::INSTANCE).union(DrawableTags::OBJECT);
/// What sorts with them and is hidden by layers of its own.
const SORTED_EFFECTS: DrawableTags = DrawableTags::PARTICLES.union(DrawableTags::PATCHY_FOG);

/// The stencil reference of the surfaces: a whole part passes every value of the
/// stipple pattern (Halo 4 tag_test `0x14088BAD0`).
const SURFACE_REFERENCE: u32 = 0x0F;
/// How many parts that lie on others the game queues in a view.
const AS_DECAL_CAPACITY: u32 = 256;

/// Where the two games differ.
struct Differences {
    exposure: &'static ExposureRules,
    /// What the light starts from where the zone set names no color.
    lit_clear: [f64; 4],
    /// The shadow mask where nothing casts.
    shadow_mask: [f64; 4],
    /// How many see-through parts take the shadow mask in a view.
    shadowed_capacity: u32,
    /// A part that is queued instead of drawn at once takes the fade of its
    /// instance as well. Halo 4 sets none for it: it stays whole while the
    /// opaque parts dissolve.
    queued_parts_fade: bool,
}

/// Light clear ARGB `0x00010408` (tag_test `0x1408B8930`), mask `0xFF00FFFF`
/// (`0x1408B8210`), queue of 64 (`0x1408F0000`, Sapien `0x140C76BB0`).
const HALO4: Differences = Differences {
    exposure: &ExposureRules::HALO4,
    lit_clear: [1.0 / 255.0, 4.0 / 255.0, 8.0 / 255.0, 0.0],
    shadow_mask: [0.0, 1.0, 1.0, 1.0],
    shadowed_capacity: 64,
    queued_parts_fade: false,
};

/// Light clear ARGB `0x002080FF` (Sapien `0x140C71050`, tag_test `0x1408B5770`),
/// mask `0xFFFFFFFF` (`0x140C70950`, `0x1408B5070`), queue of 96 (`0x1408ED740`).
const H2A: Differences = Differences {
    exposure: &ExposureRules::H2A,
    lit_clear: [32.0 / 255.0, 128.0 / 255.0, 1.0, 0.0],
    shadow_mask: [1.0; 4],
    shadowed_capacity: 96,
    queued_parts_fade: true,
};

impl Differences {
    fn of(game: GameId) -> &'static Self {
        match game {
            GameId::Halo2Amp => &H2A,
            GameId::Halo4
            | GameId::HaloCe
            | GameId::Halo2
            | GameId::Halo3
            | GameId::Halo3Odst
            | GameId::HaloReach
            | GameId::CampaignEvolved
            | GameId::Halo5
            | GameId::HaloCeSpeartest => &HALO4,
        }
    }
}

/// What the layers of a load made. An object of its own has none of a level's.
pub(in crate::render::views) struct Halo4Layers {
    pub structure: Option<StructureLayer>,
    pub objects: Option<ObjectLayer<H4ModelRules>>,
    pub skies: Option<ObjectLayer<H4ModelRules>>,
    pub object_imposters: Option<ObjectImposters>,
    pub flares: Option<FlareFeature>,
    pub screen_lights: Option<H4ScreenLights>,
    pub forward_lights: Option<H4ForwardLights>,
    pub water: Option<WaterFeature>,
    pub screen_fog: Option<ScreenFog>,
    pub decorators: Option<DecoratorLayer<H4DecoratorPass>>,
    pub decals: Option<DecalLayer<H4DecalRules>>,
    pub instance_imposters: Option<InstanceImposters>,
    pub light_cones: Option<H4LightCones>,
    pub antennas: Option<EffectLayer>,
    pub effects: Option<EffectFeatures>,
    pub patchy_fog: Option<H4PatchyDraw>,
    pub shafts: Option<H4LightShafts>,
}

/// A level's own part of the frame. The level is shared, not copied.
struct Halo4Level {
    level: LoadedLevel,
    pieces: InstanceVisibility,
    camera_effects: CameraFxTable,
}

/// How Halo 4 and Halo 2 Anniversary's multiplayer draw a world.
pub struct Halo4Frame {
    game: GameId,
    level: Option<Halo4Level>,
    grading: LevelGrading,
    objects: Option<ObjectLayer<H4ModelRules>>,
    skies: Option<ObjectLayer<H4ModelRules>>,
    instance_imposters: Option<InstanceImposters>,
    object_imposters: Option<ObjectImposters>,
    camo: Option<H4ActiveCamo>,
    /// Everything else, in the order in which stages of one slot run.
    features: FeatureList<Halo4Game>,
    layers: AvailableLayers,
    editor: Option<Arc<dyn WorldEditor>>,
}

/// The features while they are listed, and which layers they belong to.
struct Listing {
    features: FeatureList<Halo4Game>,
    layers: Vec<Layer>,
}

impl Listing {
    fn push(&mut self, layer: Option<Layer>, feature: impl FrameFeature<Halo4Game> + 'static) {
        self.layers.extend(layer);
        self.features.push(layer, feature);
    }

    fn push_some(&mut self, layer: Option<Layer>, feature: Option<impl FrameFeature<Halo4Game> + 'static>) {
        if let Some(feature) = feature {
            self.push(layer, feature);
        }
    }
}

impl Halo4Frame {
    /// `scene`: all layers merged, every id final.
    pub(in crate::render::views) fn new(cx: &LoadCx<'_>, scene: &mut Scene, layers: Halo4Layers) -> Result<Self, LoadError> {
        let game = cx.known_game()?;
        let Halo4Layers {
            structure,
            mut objects,
            mut skies,
            object_imposters,
            flares,
            screen_lights,
            forward_lights,
            water,
            screen_fog,
            decorators,
            decals,
            instance_imposters,
            light_cones,
            antennas,
            effects,
            patchy_fog,
            shafts,
        } = layers;

        // These name rows of other layers, so they come after the merge.
        let shields = match &objects {
            Some(objects) => Some(SceneSink::over(scene, |sink| {
                ShieldLayer::build_with_imposters(cx, sink, &Halo4ShieldRules, objects, object_imposters.as_ref())
            })?),
            None => None,
        };
        let sun_shadows = SceneSink::over(scene, |sink| H4SunShadows::load(cx, sink))?;
        let object_shadows = SceneSink::over(scene, |sink| H4ObjectShadows::load(cx, sink))?;
        let self_shadow = SceneSink::over(scene, |sink| H4SelfShadow::load(cx, sink))?;
        let holograms = SceneSink::over(scene, |sink| H4Holograms::load(cx, sink))?;
        let volume_fog = SceneSink::over(scene, |sink| {
            H4VolumeFog::from_scene(cx, sink, structure.as_ref().map(|structure| &structure.origins))
        })?;
        let camo = match &objects {
            Some(objects) => H4ActiveCamo::load(cx, objects)?,
            None => None,
        };
        let pattern = SceneSink::over(scene, |sink| StipplePattern::load(cx, sink))?;
        // Only what is lit in one pass goes through the composite.
        let composite = if cx.level.is_some() || decorators.is_some() || object_imposters.is_some() {
            SceneSink::over(scene, |sink| SinglePassComposite::load(cx, sink))?
        } else {
            None
        };
        let picture = SceneSink::over(scene, |sink| PictureEnd::load(cx, sink))?;

        let editor = objects.as_ref().map(|objects| {
            let sets = decorators.as_ref().map(DecoratorLayer::sets_builder);
            Arc::new(LevelEditor::new(game, objects, sets)) as Arc<dyn WorldEditor>
        });
        let cloth = [objects.as_mut(), skies.as_mut()].map(|layer| layer.and_then(|layer| layer.cloth.take()));
        let level = match (cx.level, &structure) {
            (Some(level), Some(structure)) => {
                let mut notes = Vec::new();
                let camera_effects = CameraFxTable::load(cx.tags, level, &mut notes);
                for note in notes {
                    cx.note(note);
                }
                Some(Halo4Level { level: level.clone(), pieces: InstanceVisibility::new(level, structure), camera_effects })
            }
            _ => None,
        };
        let grading = LevelGrading::load_world(cx, level.as_ref().map(|level| &level.camera_effects))?;

        let mut list = Listing { features: FeatureList::new(), layers: vec![Layer::Transparents] };
        list.push(None, Surfaces { game, lit_clear: cx.level.map_or([0.0; 4], |level| lit_clear(game, level)) });
        list.push(Some(Layer::Transparents), PartsAsDecals { game });
        for cloth in cloth {
            list.push_some(Some(Layer::Objects), cloth);
        }
        list.push_some(Some(Layer::Decorators), decorators);
        list.push_some(Some(Layer::Decals), decals);
        if objects.is_some() {
            list.push(Some(Layer::Objects), H4ObjectDecals);
        }
        list.push_some(None, pattern);
        list.push_some(Some(Layer::Shadows), sun_shadows);
        list.push_some(Some(Layer::Shadows), object_shadows);
        list.push_some(Some(Layer::Shadows), self_shadow);
        list.push_some(Some(Layer::Fog), volume_fog);
        list.push_some(None, composite);
        list.push_some(Some(Layer::Lights), screen_lights);
        list.push_some(Some(Layer::Lights), forward_lights);
        list.push_some(Some(Layer::LightVolumes), light_cones);
        list.push_some(Some(Layer::Water), water);
        list.push_some(Some(Layer::Fog), screen_fog);
        list.push_some(Some(Layer::Fog), patchy_fog);
        list.push(None, Transparents { game });
        list.push_some(Some(Layer::Objects), holograms);
        list.push_some(Some(Layer::Objects), shields);
        list.push_some(Some(Layer::Objects), antennas);
        if let Some(EffectFeatures { trails, cheap, distortion, native_particles, native_trails, .. }) = effects {
            list.push_some(Some(Layer::Particles), trails);
            list.push_some(Some(Layer::Particles), native_particles);
            list.push_some(Some(Layer::Particles), native_trails);
            list.push_some(Some(Layer::Particles), cheap);
            list.push_some(Some(Layer::Particles), distortion);
        }
        list.push_some(Some(Layer::Flares), flares);
        list.push_some(Some(Layer::Flares), shafts);
        list.push(None, picture);
        list.push(None, OverlayFeature);

        let layers = available(cx.game, scene.instances.iter().map(|row| row.layer).chain(list.layers));
        Ok(Self { game, level, grading, objects, skies, instance_imposters, object_imposters, camo, features: list.features, layers, editor })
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
        } else if let Some(walk) = visible.walk.clone() {
            level.pieces.arrange(cx.world.instances, &walk.region, &cx.input.view, &mut visible.set);
        }
        visible
    }

    /// The sky of a view: the `default sky` of the BSP the camera is in
    /// (`collect_objects_and_lights_from_regions`, 360 `0x82B13B94`,
    /// `0x83299688`). Outside of every BSP that of the last cluster stays (Halo 4
    /// Sapien `0x140BFC510`); a camera that was in none yet sees the first BSP's.
    fn sky(&self, start: Option<ClusterReference>) -> Option<u16> {
        let level = &self.level.as_ref()?.level;
        let bsp = start.map(|cluster| cluster.bsp).or_else(|| level.bsps.first().map(|bsp| bsp.index))?;
        let sky = level.scenario.bsps.get(usize::from(bsp))?.default_sky?;
        (usize::from(sky) < level.scenario.skies.len()).then_some(sky)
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
        let stand_ins = self.stand_ins().map(|feature| (Layer::Imposters, feature));
        let camo = self.camo.as_ref().map(|camo| (Layer::Objects, camo as &dyn FrameFeature<Halo4Game>));
        for (layer, feature) in stand_ins.chain(camo) {
            let mut wanted = Vec::new();
            feature.targets(cx, &mut wanted);
            wanted.retain(|target| !targets.contains(target));
            targets.append(&mut wanted);
            if warm {
                feature.warm_stages(cx, &mut list);
            } else if cx.input.layers.shown(layer) {
                feature.stages(cx, &mut list);
            }
        }
        let mut stages = list.finish();
        sort_effects_with_geometry(&mut stages);
        // With fog hidden there is no table producer. Transparent shaders
        // must use their empty extern in that case, even on a foggy BSP.
        if stages.iter().any(|stage| stage.id == StageId::FogTable) {
            // Blended sky and world materials sample the table through a view
            // extern, whether or not the screen apply draws: the table is
            // theirs too, as in Reach's frame.
            for stage in stages.iter_mut().filter(|stage| matches!(stage.id, StageId::SkyTransparents | StageId::Transparents | StageId::DistortionAccumulate)) {
                let table = TargetRef::Frame(TargetId::FogTable);
                if !stage.reads.iter().any(|(read, _)| *read == table) {
                    stage.reads.push((table, Read::Sample));
                }
            }
        } else {
            targets.retain(|target| target.id != TargetId::FogTable);
        }
        read_earlier_pictures(&mut stages);
        let mut frame = FrameDesc {
            targets,
            stages,
            shaders: Vec::new(),
            hdr: if cx.input.studio.is_some() { HdrFormat::Wide } else { HdrFormat::Packed },
            occlusion: None,
            coverage: cx.input.studio.is_some(),
        };
        show_backdrop_through(&mut frame, cx.world, &cx.visible.set);
        frame
    }

    /// Imposters of instances, then of objects (tag_test `0x1408A2900`,
    /// `0x1408A2AD0`).
    fn stand_ins(&self) -> impl Iterator<Item = &dyn FrameFeature<Halo4Game>> {
        let instances = self.instance_imposters.as_ref().map(|feature| feature as &dyn FrameFeature<Halo4Game>);
        let objects = self.object_imposters.as_ref().map(|feature| feature as &dyn FrameFeature<Halo4Game>);
        instances.into_iter().chain(objects)
    }

    /// The features that [`Self::features`] does not hold, because the walk asks
    /// them for more than a feature gives.
    fn held(&self) -> impl Iterator<Item = &dyn FrameFeature<Halo4Game>> {
        let layers = [&self.objects, &self.skies].into_iter().flatten().map(|layer| layer as &dyn FrameFeature<Halo4Game>);
        let camo = self.camo.as_ref().map(|feature| feature as &dyn FrameFeature<Halo4Game>);
        layers.chain(self.stand_ins()).chain(camo)
    }

    fn held_mut(&mut self) -> impl Iterator<Item = &mut dyn FrameFeature<Halo4Game>> {
        let Self { objects, skies, instance_imposters, object_imposters, camo, .. } = self;
        let layers = [objects, skies].into_iter().flatten().map(|layer| layer as &mut dyn FrameFeature<Halo4Game>);
        let instances = instance_imposters.as_mut().map(|feature| feature as &mut dyn FrameFeature<Halo4Game>);
        let stand_ins = object_imposters.as_mut().map(|feature| feature as &mut dyn FrameFeature<Halo4Game>);
        let camo = camo.as_mut().map(|feature| feature as &mut dyn FrameFeature<Halo4Game>);
        layers.chain(instances).chain(stand_ins).chain(camo)
    }
}

impl GameFrame for Halo4Frame {
    fn step(&mut self, cx: &StepContext<'_>, sim: &mut SimWorld) {
        for feature in self.held_mut() {
            feature.step(cx, sim);
        }
        self.features.step(cx, sim);
    }

    fn visible(&self, cx: &ViewContext<'_>, cluster: &mut CameraClusterState, state: &mut GameViewState) -> VisibleLevel {
        let mut visible = self.walk(cx, cluster);
        if let Some(skies) = &self.skies {
            let sky = self.sky(visible.start);
            skies.show_sky(&mut visible, sky);
        }
        if let Some(state) = state.halo4_mut() {
            if let Some(objects) = &self.objects {
                state.objects = ObjectView::choose(cx, objects, &state.objects, &mut visible);
            }
            let view = &cx.input.view;
            state.imposters = self.instance_imposters.as_ref().map(|imposters| imposters.select(view, &mut visible)).unwrap_or_default();
            if let Some(imposters) = &self.object_imposters {
                state.imposters.objects = imposters.select(&state.objects, &mut visible);
            }
        }
        if let Some(camo) = &self.camo {
            camo.hide_bases(cx, &mut visible);
        }
        hide_layers(&mut visible, cx.world, cx.input.layers);
        visible
    }

    fn view(&self, cx: &ViewContext<'_>, visible: &VisibleLevel, state: &mut GameViewState, _exposure: ExposureValue) -> GameView {
        let mut view = Box::new(Halo4View::default());
        if let Some(state) = state.halo4_mut() {
            view.imposters = std::mem::take(&mut state.imposters);
            let game_dt = (cx.time - state.game_time).clamp(0.0, 0.25) as f32;
            state.game_time = cx.time;
            let mut camera_row = None;
            if let Some(level) = &self.level {
                view.sky = self.sky(visible.start);
                // `effect_update` marks an effect unseen when its location's
                // cluster is not in the camera cluster's stored row (Halo 4
                // Sapien 0x140653B2D, Halo 2 Anniversary 0x140651A0D).
                view.effect_pvs = cx.world.assets.visibility.as_ref().and_then(|level| level.effect_pvs_row(visible.start, cx.input.all_clusters));
                let start = || level.level.start.as_ref().and_then(|start| level.level.cluster_at(start.position));
                camera_row = self.camera_effects_row(visible.start.or_else(start));
                let rules = Differences::of(self.game).exposure;
                view.camera_effects = state.light.camera_fx.step(&level.camera_effects.values(camera_row, rules), rules, cx.dt, game_dt);
                if cx.input.layers.shown(Layer::Fog) {
                    let (mut fog, extras) = sample_h4_fog(&level.level, cx);
                    fog.extras = extras;
                    view.fog = fog;
                }
            }
            for feature in self.held() {
                feature.view(cx, state, &mut view);
            }
            self.features.view(cx, state, &mut view);
            let effect = view.screen.sample.grading.as_ref().map(|(tag, weight)| (tag, *weight));
            view.grading = match &self.level {
                Some(level) => self.grading.camera_view(
                    &mut state.light.camera_fx,
                    level.camera_effects.h4_grading(camera_row),
                    effect,
                    view.camera_effects.h4.filmic,
                    cx.input.view.position,
                    game_dt,
                ),
                None => self.grading.studio_view(effect),
            };
        }
        GameView::Halo4(view)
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
        if self.grading.all().next().is_none() {
            return self.stages(cx, true);
        }
        // The view again, with every grading volume of the level: another
        // cluster's camera may grade with one the opening camera does not.
        let warm = ViewContext {
            grain_frame: 0,
            world: cx.world, sim: cx.sim, input: cx.input, time: f64::from(cx.time), dt: 0.0, visible: Some(cx.visible), exposure: cx.exposure,
        };
        let mut game = self.view(&warm, cx.visible, &mut self.new_view_state(), cx.exposure);
        if let GameView::Halo4(view) = &mut game {
            view.grading.warm = self.grading.all().cloned().collect();
        }
        self.stages(&FrameContext { game: &game, ..*cx }, true)
    }

    fn exposure_rule(&self) -> Option<Box<dyn ExposureRule>> {
        CameraExposure::of(self.game).map(|rule| Box::new(rule) as Box<dyn ExposureRule>)
    }

    fn new_view_state(&self) -> GameViewState {
        GameViewState::Halo4(Box::default())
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

/// What the light of a level starts from (`render_static_lighting`, Halo 4
/// tag_test `0x1408B8930`, Halo 2 Anniversary Sapien `0x140C71050`): the sky
/// clear color of the zone set in use, else black on two maps, else the game's
/// own. A single BSP is in no zone set.
fn lit_clear(game: GameId, level: &LoadedLevel) -> [f64; 4] {
    let zone_set = match level.selection {
        BspSelection::ZoneSet(zone_set) => level.scenario.zone_sets.get(usize::from(zone_set)),
        BspSelection::SingleBsp(_) => None,
    };
    zone_set_lit_clear(Differences::of(game).lit_clear, zone_set.and_then(|zone_set| zone_set.clear_color), level.scenario.settings.map_id)
}

/// Effects contribute their records to the same sort as the geometry. If the
/// underwater draw replaced that sort, the records have no stage either.
fn sort_effects_with_geometry(stages: &mut Vec<StageDesc>) {
    let mut effects = Vec::new();
    let mut reads = Vec::new();
    stages.retain_mut(|stage| {
        if stage.id != StageId::Transparents {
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
    if let Some(stage) = stages.iter_mut().find(|stage| stage.id == StageId::Transparents)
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

/// See-through materials can sample any picture of the frame (the fog table, the
/// scene behind them), so their stages declare all that are there by then. Only
/// what a material in view reads is kept.
fn read_earlier_pictures(stages: &mut [StageDesc]) {
    let mut made: Vec<TargetRef> = Vec::new();
    for stage in stages {
        if matches!(stage.id, StageId::SkyTransparents | StageId::Transparents) {
            let unread = made.iter().filter(|picture| !stage.reads.iter().any(|(read, _)| read == *picture));
            let unread: Vec<_> = unread.map(|picture| (*picture, Read::Material)).collect();
            stage.reads.extend(unread);
        }
        let copied = match &stage.kind {
            StageKind::Copy { to, .. } => Some(*to),
            _ => None,
        };
        for picture in stage.targets.color.iter().copied().chain(stage.targets.depth).chain(copied) {
            if matches!(picture, TargetRef::Frame(_)) && !made.contains(&picture) {
                made.push(picture);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Surfaces

/// Color, normal and depth, without a clear: the pixels of what was lit in one
/// pass stay.
fn surface_targets() -> TargetSet {
    TargetSet { color: vec![ALBEDO_TARGET, NORMAL_TARGET], depth: Some(TargetRef::Depth), inputs: Vec::new() }
}

fn lit_targets() -> TargetSet {
    TargetSet { color: vec![TargetRef::Hdr], depth: Some(TargetRef::Depth), inputs: Vec::new() }
}

/// The fade of every structure instance that is not whole, by slot: its byte
/// stays whether or not an imposter fills the rest (Halo 4 Sapien `0x140B452E0`,
/// Halo 2 Anniversary `0x140B499E0`). An object's goes with its draw.
fn instance_fades(cx: &FrameContext<'_>) -> Option<StippleDraw> {
    let mut bytes = Vec::new();
    for &(slot, fade) in &cx.visible.set.instances {
        if fade < 1.0 && cx.world.instance(slot).tags.intersects(DrawableTags::INSTANCE) {
            bytes.push((slot, fade_byte(fade)));
        }
    }
    bytes.sort_unstable_by_key(|(slot, _)| *slot);
    (!bytes.is_empty()).then(|| dissolve(bytes))
}

fn dissolve(bytes: Vec<(u32, u8)>) -> StippleDraw {
    StippleDraw { mode: StippleMode::Halo4 { inverted: false }, bytes: bytes.into() }
}

/// The fades of a stage that draws queued parts.
fn queued_fades(game: GameId, fades: Option<StippleDraw>) -> Option<StippleDraw> {
    fades.filter(|_| Differences::of(game).queued_parts_fade)
}

/// The passes of everything opaque: color and normal, then the baked light.
struct Surfaces {
    game: GameId,
    /// Transparent black for an object of its own: its backdrop comes later.
    lit_clear: [f64; 4],
}

impl Surfaces {
    fn push(&self, stipple: Option<StippleDraw>, out: &mut StageList<Halo4Game>) {
        let clear = |color, depth, stencil| Some(ClearValues { color: Some(color), depth, stencil });
        let opaque = |entry, stipple| DrawStage {
            select: Select { tags: SCENE, pass: PassFilter::Opaque },
            entry,
            order: DrawOrder::StateSorted,
            stipple,
            ..DrawStage::default()
        };
        let mut targets = surface_targets();
        let gbuffer_clears = if self.game == GameId::Halo2Amp {
            targets.color.truncate(1);
            Some(h2a_gbuffer_clears())
        } else {
            None
        };
        out.push(
            Halo4Slot::Clear,
            StageDesc {
                targets,
                clear: clear(gbuffer_clears.map_or([0.0; 4], |[albedo, _]| albedo), Some(DEPTH_CLEAR), Some(0)),
                ..StageDesc::clear(StageId::Clear)
            },
        );
        if let Some([_, normal]) = gbuffer_clears {
            out.push(
                Halo4Slot::Clear,
                StageDesc {
                    targets: TargetSet { color: vec![NORMAL_TARGET], ..TargetSet::default() },
                    clear: clear(normal, None, None),
                    ..StageDesc::clear(StageId::ClearNormal)
                },
            );
        }
        out.push(
            Halo4Slot::Albedo,
            StageDesc {
                targets: surface_targets(),
                stencil_reference: SURFACE_REFERENCE,
                ..StageDesc::draw(StageId::Albedo, opaque(ALBEDO, stipple.clone()))
            },
        );
        out.push(
            Halo4Slot::ShadowMaskClear,
            StageDesc {
                targets: TargetSet { color: vec![SHADOW_MASK_TARGET], ..TargetSet::default() },
                clear: clear(Differences::of(self.game).shadow_mask, None, None),
                ..StageDesc::clear(StageId::ShadowMaskClear)
            },
        );
        out.push(
            Halo4Slot::StaticLighting,
            StageDesc {
                targets: lit_targets(),
                // The kit's static_lighting.fxh loads these as engine textures.
                // They are bound at draw time and don't appear in the
                // material's image list that the graph uses for optional reads.
                reads: vec![(SHADOW_MASK_TARGET, Read::Sample), (ALBEDO_TARGET, Read::Sample), (NORMAL_TARGET, Read::Sample)],
                clear: clear(self.lit_clear, None, None),
                stencil_reference: SURFACE_REFERENCE,
                depth_read_only: true,
                ..StageDesc::draw(StageId::StaticLighting, opaque(LIT, stipple))
            },
        );
    }
}

impl FrameFeature<Halo4Game> for Surfaces {
    /// The sizes and formats are those of a level in an object's preview too
    /// (Halo 4 Sapien `0x1427831B0`).
    fn targets(&self, _cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        out.push(TargetDesc::full(TargetId::Albedo, wgpu::TextureFormat::Rgba8UnormSrgb));
        out.push(TargetDesc::full(TargetId::Normal, wgpu::TextureFormat::Rgb10a2Unorm));
        out.push(TargetDesc::full(TargetId::ShadowMask, wgpu::TextureFormat::Rgb10a2Unorm));
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        self.push(instance_fades(cx), out);
    }

    /// Any instance may fade later.
    fn warm_stages(&self, _cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        self.push(Some(dissolve(Vec::new())), out);
    }
}

/// See-through parts that lie on others like a decal. They blend into the color
/// and the normal, so the baked light falls on them.
struct PartsAsDecals {
    game: GameId,
}

impl PartsAsDecals {
    fn push(&self, stipple: Option<StippleDraw>, out: &mut StageList<Halo4Game>) {
        let draw = DrawStage {
            select: Select { tags: SCENE, pass: PassFilter::Only(PartKind::TransparentAsDecal) },
            entry: ALBEDO_AS_DECAL,
            order: DrawOrder::ShadowedTransparents { capacity: AS_DECAL_CAPACITY },
            stipple: queued_fades(self.game, stipple),
            ..DrawStage::default()
        };
        out.push(
            Halo4Slot::Decals,
            StageDesc {
                targets: surface_targets(),
                stencil_reference: SURFACE_REFERENCE,
                ..StageDesc::draw(StageId::AlbedoDecals, draw)
            },
        );
    }
}

impl FrameFeature<Halo4Game> for PartsAsDecals {
    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        self.push(instance_fades(cx), out);
    }

    fn warm_stages(&self, _cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        self.push(Some(dissolve(Vec::new())), out);
    }
}

// ---------------------------------------------------------------------------
// See-through parts

/// `RenderShadowedTransparents` (360 `0x82B1E248`, `0x83AF3FD8`), and
/// `c_player_view::render_transparents` (360 `0x82B15340`, Halo 4 tag_test
/// `0x1408B8DB0`, Halo 2 Anniversary `0x1408B5BF0`).
///
/// The latter first draws the sky's blended parts in a sort of their own
/// (`submit_and_render_sky`, 360 `0x82A12848`, `0x1408F7BC0`, `0x1408F5310`): a
/// sky's origin is nobody's distance, and among the others its clouds would
/// cover the effects in front of them. Then one list takes the parts of
/// structure and objects, the effects and the patchy fog.
struct Transparents {
    game: GameId,
}

impl Transparents {
    /// `parts`: whether the parts themselves show; the effects that sort with
    /// them have layers of their own. `sorted`: neither sort is drawn under water.
    fn push(&self, stipple: Option<StippleDraw>, parts: bool, sorted: bool, out: &mut StageList<Halo4Game>) {
        let stipple = queued_fades(self.game, stipple);
        if parts {
            let draw = DrawStage {
                select: Select { tags: SCENE, pass: PassFilter::Only(PartKind::ShadowedTransparent) },
                entry: SHADOWED_TRANSPARENT,
                order: DrawOrder::ShadowedTransparents { capacity: Differences::of(self.game).shadowed_capacity },
                stipple: stipple.clone(),
                ..DrawStage::default()
            };
            out.push(
                Halo4Slot::ShadowedTransparents,
                StageDesc {
                    targets: lit_targets(),
                    // The shadowed single-pass entries shade their own surface
                    // while sampling the deferred shadow mask.
                    reads: vec![(SHADOW_MASK_TARGET, Read::Sample), (ALBEDO_TARGET, Read::Material), (NORMAL_TARGET, Read::Material)],
                    stencil_reference: SURFACE_REFERENCE,
                    ..StageDesc::draw(StageId::ShadowedTransparents, draw)
                },
            );
        }
        if !sorted {
            return;
        }
        let sort = |id, tags, stipple| {
            // Patchy fog compares against and samples this same depth.
            // Keep it read-only in the sky sort too, which warms fog passes.
            let mut stage = transparents_stage(id, lit_targets(), TRANSPARENT_ENTRY);
            stage.stencil_reference = SURFACE_REFERENCE;
            // The kit's lit transparent passes `Load` `ps_view_shadow_mask` at
            // their pixel, as the shadowed ones do. The material's image list
            // does not name an engine texture, so the stage keeps the mask: on
            // a page with no opaque part nothing else would.
            stage.reads.push((SHADOW_MASK_TARGET, Read::Sample));
            if let StageKind::Draw(draw) = &mut stage.kind {
                draw.select = Select { tags, pass: PassFilter::Transparent };
                draw.stipple = stipple;
            }
            stage
        };
        if parts {
            out.push(Halo4Slot::SkyTransparents, sort(StageId::SkyTransparents, DrawableTags::SKY, None));
        }
        let tags = if parts { SORTED.union(SORTED_EFFECTS) } else { SORTED_EFFECTS };
        out.push(Halo4Slot::Transparents, sort(StageId::Transparents, tags, stipple));
    }
}

/// Puts `group` into the list that [`Transparents`] made, as `add_element` does
/// with what is no part (Halo 4 Sapien `0x140C77330`, Halo 2 Anniversary
/// `0x140C759A0`). Without the list, under water, nothing draws the queue.
pub(crate) fn queue_transparent(group: SortedGroup, out: &mut StageList<Halo4Game>) {
    let list = out.find_mut(|stage| {
        stage.id == StageId::Transparents && matches!(&stage.kind, StageKind::Draw(draw) if draw.select.tags != DrawableTags::default())
    });
    if let Some(StageDesc { kind: StageKind::Draw(draw), .. }) = list {
        draw.sorted_groups = draw.sorted_groups.iter().cloned().chain([group]).collect();
    }
}

impl FrameFeature<Halo4Game> for Transparents {
    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        let under_water = self.game == GameId::Halo2Amp && cx.game.halo4().is_some_and(|view| view.water.underwater.is_some());
        self.push(instance_fades(cx), cx.input.layers.shown(Layer::Transparents), !under_water, out);
    }

    fn warm_stages(&self, _cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        self.push(Some(dissolve(Vec::new())), true, true, out);
    }
}

// ---------------------------------------------------------------------------
// Passes over the whole screen

/// Draws one screen row and nothing else.
fn screen_view(view: View, row: u32) -> Option<Arc<StageView>> {
    let mut visible = VisibleSet::default();
    visible.instances.push((row, 1.0));
    Some(Arc::new(StageView { view, visible: Some(visible), viewport: None }))
}

fn screen_draw(entry: EntryName) -> DrawStage {
    DrawStage { select: Select { tags: DrawableTags::SCREEN, pass: PassFilter::All }, entry, order: DrawOrder::AsListed, ..DrawStage::default() }
}

fn screen_material(sink: &mut SceneSink, pass: Arc<ShaderPass>) -> MaterialId {
    sink.material(MaterialEntry { passes: pass, origin: None, wants_scope_camera: false })
}

fn screen_row(sink: &mut SceneSink, mesh: MeshDesc) -> u32 {
    let mesh = sink.mesh(mesh);
    sink.instance(Instance {
        mesh,
        transform: IDENTITY_TRANSFORM,
        lighting: InstanceLighting::None,
        cubemap: None,
        fade: FadeRange::default(),
        cluster: None,
        tags: DrawableTags::SCREEN,
        pick: PickId::NONE,
        object: None,
        parts: PartChoice::All,
        layer: Layer::Post,
    })
}

const STIPPLE_PATTERN: EntryName = EntryName("halo4 stipple pattern");

/// `(stencil write mask, ps_block_size, ps_odd_bits)` of the four draws that lay
/// the pattern into the low four bits of the stencil.
const PATTERN_PASSES: [(u32, f32, bool); 4] = [(1, 2.0, false), (2, 2.0, true), (4, 1.0, false), (8, 1.0, true)];

/// What the fades of a view are tested against (`rasterizer_stipple_initialize`,
/// Halo 4 tag_test `0x140909420`, Halo 2 Anniversary `0x1408B37A2`): explicit
/// shader 45 keeps the pixels of one bit, four times.
struct StipplePattern {
    row: u32,
}

impl StipplePattern {
    fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let build = cx.materials()?;
        let layout = screen_layout();
        let passes: Result<Vec<Arc<ShaderPass>>, String> = PATTERN_PASSES
            .iter()
            .map(|&(mask, block_size, odd_bits)| {
                ShaderPass::engine(build, HALO4_STENCIL_STIPPLE, 0)?
                    .entry(STIPPLE_PATTERN)
                    .layout(layout.id())
                    .state(pattern_state(mask))
                    .value("ps_block_size", UniformValue::Float(block_size))
                    .value("ps_odd_bits", UniformValue::Bool(odd_bits))
                    .build()
            })
            .collect();
        match passes {
            Ok(passes) => {
                let materials: Vec<MaterialId> = passes.into_iter().map(|pass| screen_material(sink, pass)).collect();
                Ok(Some(Self { row: screen_row(sink, screen_quad(layout, &materials)) }))
            }
            Err(why) => {
                cx.note(format!("stencil stipple (explicit 45): {why}"));
                Ok(None)
            }
        }
    }

    fn stage(&self, view: View) -> StageDesc {
        StageDesc {
            targets: TargetSet { color: vec![ALBEDO_TARGET], depth: Some(TargetRef::Depth), inputs: Vec::new() },
            view: screen_view(view, self.row),
            stencil_reference: 0xFF,
            ..StageDesc::draw(StageId::StipplePattern, screen_draw(STIPPLE_PATTERN))
        }
    }

    /// Whether anything of the view divides its pixels by the pattern: an
    /// instance or object that is not whole, a stand-in that fills one, and every
    /// decorator, whose two levels share their pixels.
    fn is_tested(cx: &FrameContext<'_>) -> bool {
        const FADING: DrawableTags = DrawableTags::INSTANCE.union(DrawableTags::OBJECT);
        let stand_ins = cx.input.layers.shown(Layer::Imposters)
            && cx.game.halo4().is_some_and(|view| {
                view.imposters.instances.iter().any(|(_, alpha)| *alpha > 0.0 && *alpha < 1.0)
                    || view.imposters.objects.iter().any(|(_, draw)| fade_byte(draw.alpha) < u8::MAX)
            });
        stand_ins
            || cx.visible.set.instances.iter().any(|&(slot, fade)| {
                let tags = cx.world.instance(slot).tags;
                tags.intersects(DrawableTags::DECORATOR) || (fade < 1.0 && tags.intersects(FADING))
            })
    }
}

impl FrameFeature<Halo4Game> for StipplePattern {
    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        if Self::is_tested(cx) {
            out.push(Halo4Slot::StipplePattern, self.stage(cx.input.view));
        }
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        out.push(Halo4Slot::StipplePattern, self.stage(cx.input.view));
    }
}

/// `s_screen_vertex`: position, texture coordinate, color.
fn screen_layout() -> VertexLayout {
    VertexLayout {
        stride: 32,
        attributes: vec![
            attribute("POSITION0", VertexFormat::Float32x2, 0),
            attribute("TEXCOORD0", VertexFormat::Float32x2, 8),
            attribute("COLOR0", VertexFormat::Float32x4, 16),
        ],
    }
}

/// The whole screen once for each of `materials`, in their order.
fn screen_quad(layout: VertexLayout, materials: &[MaterialId]) -> MeshDesc {
    let mut vertices = Vec::with_capacity(4 * 32);
    for [x, y] in [[-1.0_f32, -1.0], [1.0, -1.0], [-1.0, 1.0], [1.0, 1.0]] {
        for value in [x, y, (1.0 + x) / 2.0, (1.0 + y) / 2.0, 1.0, 1.0, 1.0, 1.0] {
            vertices.extend_from_slice(&value.to_le_bytes());
        }
    }
    let parts = materials.iter().map(|material| MeshPart::new(0, 6, *material)).collect();
    MeshDesc::new(layout, vertices, vec![0u32, 1, 2, 2, 1, 3], parts, Aabb { min: [-1.0, -1.0, 0.0], max: [1.0, 1.0, 0.0] })
}

const SINGLE_PASS_COMPOSITE: EntryName = EntryName("halo4 single-pass composite");

/// The stencil bit that marks what was lit in one pass.
const SINGLE_PASS_BIT: u32 = 0x80;

/// Lays what was lit in one pass through the shadow mask into the light, after
/// the baked light (`apply_lightmap_shadows_to_single_pass`, tag_test
/// `0x1408B55C0`): explicit shader 144 on the marked pixels alone (stencil mode
/// 25).
struct SinglePassComposite {
    row: u32,
}

impl SinglePassComposite {
    fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let layout = screen_layout();
        let picture = |target| MaterialTexture::frame(target, SamplerState::point_clamp());
        let pass = ShaderPass::engine(cx.materials()?, HALO4_SHADOW_SINGLE_PASS_APPLY, 0).and_then(|pass| {
            pass.entry(SINGLE_PASS_COMPOSITE)
                .layout(layout.id())
                .state(composite_state())
                .texture("shadow_samplerTexture", picture(SHADOW_MASK_TARGET))
                .texture("image_samplerTexture", picture(ALBEDO_TARGET))
                .build()
        });
        match pass {
            Ok(pass) => {
                let material = screen_material(sink, pass);
                Ok(Some(Self { row: screen_row(sink, screen_quad(layout, &[material])) }))
            }
            Err(why) => {
                cx.note(format!("single-pass composite (explicit 144): {why}"));
                Ok(None)
            }
        }
    }
}

fn composite_state() -> PassState {
    PassState {
        depth_write: false,
        depth_compare: CompareKey::new(wgpu::CompareFunction::Always),
        stencil: StencilMode::Halo4(25).key(),
        cull: CullKey::NONE,
        // Explicit 144 writes unpacked RGBk with alpha zero. Stencil mode
        // 25 selects the single-pass pixels; replace the accumulation there.
        write_mask: [wgpu::ColorWrites::ALL.bits() as u8; 4],
        ..PassState::default()
    }
}

impl FrameFeature<Halo4Game> for SinglePassComposite {
    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        out.push(
            Halo4Slot::SinglePassComposite,
            StageDesc {
                targets: lit_targets(),
                reads: vec![(SHADOW_MASK_TARGET, Read::Material), (ALBEDO_TARGET, Read::Material)],
                view: screen_view(cx.input.view, self.row),
                stencil_reference: SINGLE_PASS_BIT,
                depth_read_only: true,
                ..StageDesc::draw(StageId::SinglePassComposite, screen_draw(SINGLE_PASS_COMPOSITE))
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn draw(stage: &StageDesc) -> &DrawStage {
        match &stage.kind {
            StageKind::Draw(draw) => draw,
            _ => panic!("{:?} draws no meshes", stage.id),
        }
    }

    fn surfaces(game: GameId) -> Vec<StageDesc> {
        let mut list = StageList::new();
        Transparents { game }.push(Some(dissolve(vec![(3, 100)])), true, true, &mut list);
        PartsAsDecals { game }.push(Some(dissolve(vec![(3, 100)])), &mut list);
        Surfaces { game, lit_clear: [0.0; 4] }.push(Some(dissolve(vec![(3, 100)])), &mut list);
        list.finish()
    }

    fn stage(stages: &[StageDesc], id: StageId) -> &StageDesc {
        stages.iter().find(|stage| stage.id == id).expect("the stage is in the frame")
    }

    /// A second element joins the first, and an effect's own stage takes none.
    #[test]
    fn a_queued_element_joins_the_sorted_list_and_goes_with_it() {
        let group = |id| SortedGroup { center: [0.0; 3], offset: 0.0, stages: vec![StageDesc::clear(id)] };
        for (sorted, ids) in [(true, vec![StageId::Hologram, StageId::Shield]), (false, Vec::new())] {
            let mut list = StageList::new();
            list.push(Halo4Slot::Transparents, transparents_stage(StageId::Transparents, lit_targets(), TRANSPARENT_ENTRY));
            Transparents { game: GameId::Halo2Amp }.push(None, true, sorted, &mut list);
            queue_transparent(group(StageId::Hologram), &mut list);
            queue_transparent(group(StageId::Shield), &mut list);
            let stages = list.finish();
            let queued: Vec<StageId> = stages
                .iter()
                .filter(|stage| stage.id == StageId::Transparents)
                .flat_map(|stage| draw(stage).sorted_groups.iter().flat_map(|group| &group.stages).map(|stage| stage.id))
                .collect();
            assert_eq!(queued, ids);
        }
    }

    #[test]
    fn the_light_starts_from_the_zone_set_then_the_map_then_the_game() {
        let own = Differences::of(GameId::Halo4).lit_clear;
        let rgb = [0.5, 0.25, 1.0];
        assert_eq!(zone_set_lit_clear(own, Some(rgb), 12000), [0.5_f64.powf(2.2), 0.25_f64.powf(2.2), 1.0, 0.0]);
        assert_eq!(zone_set_lit_clear(own, None, 12000), [0.0; 4]);
        assert_eq!(zone_set_lit_clear(own, None, 12100), [0.0; 4]);
        assert_eq!(zone_set_lit_clear(own, None, 12001), [1.0 / 255.0, 4.0 / 255.0, 8.0 / 255.0, 0.0]);
    }

    /// Red says how much of the sun's own mask counts, so Halo 4 starts with none
    /// of it.
    #[test]
    fn the_shadow_mask_starts_as_each_game_leaves_it() {
        let color = |game| stage(&surfaces(game), StageId::ShadowMaskClear).clear.as_ref().and_then(|clear| clear.color);
        assert_eq!(color(GameId::Halo4), Some([0.0, 1.0, 1.0, 1.0]));
        assert_eq!(color(GameId::Halo2Amp), Some([1.0; 4]));
    }

    #[test]
    fn h2a_clears_albedo_and_normal_separately() {
        let stages = surfaces(GameId::Halo2Amp);
        assert_eq!(stages.iter().take(2).map(|stage| stage.id).collect::<Vec<_>>(), [StageId::Clear, StageId::ClearNormal]);
        let albedo = stage(&stages, StageId::Clear);
        let normal = stage(&stages, StageId::ClearNormal);
        let [albedo_color, normal_color] = h2a_gbuffer_clears();
        let albedo_values = albedo.clear.as_ref().expect("albedo clear values");
        let normal_values = normal.clear.as_ref().expect("normal clear values");
        assert_eq!(albedo.targets.color, [ALBEDO_TARGET]);
        assert_eq!(normal.targets.color, [NORMAL_TARGET]);
        assert_eq!((albedo.targets.depth, albedo_values.depth, albedo_values.stencil), (Some(TargetRef::Depth), Some(DEPTH_CLEAR), Some(0)));
        assert_eq!((normal.targets.depth, normal_values.depth, normal_values.stencil), (None, None, None));
        assert_eq!((albedo_values.color, normal_values.color), (Some(albedo_color), Some(normal_color)));
        assert_ne!(albedo_color, normal_color);
    }

    #[test]
    fn surfaces_are_lit_before_anything_shows_through() {
        let order: Vec<StageId> = surfaces(GameId::Halo4).iter().map(|stage| stage.id).collect();
        let expected = [
            StageId::Clear,
            StageId::Albedo,
            StageId::AlbedoDecals,
            StageId::ShadowMaskClear,
            StageId::StaticLighting,
            StageId::ShadowedTransparents,
            StageId::SkyTransparents,
            StageId::Transparents,
        ];
        assert_eq!(order, expected);
        assert!(Halo4Slot::Decals < Halo4Slot::AlbedoDecals, "scenario decals precede painted markings");
        assert!(Halo4Slot::StaticLighting < Halo4Slot::SinglePassComposite && Halo4Slot::SinglePassComposite < Halo4Slot::ShadowedTransparents);
        assert!(Halo4Slot::ScreenFog < Halo4Slot::SkyTransparents, "the sky's parts are not fogged twice");
    }

    #[test]
    fn deferred_lighting_keeps_the_engine_textures_live() {
        for game in [GameId::Halo4, GameId::Halo2Amp] {
            let stages = surfaces(game);
            let lit = stage(&stages, StageId::StaticLighting);
            for target in [ALBEDO_TARGET, NORMAL_TARGET, SHADOW_MASK_TARGET] {
                assert!(lit.reads.contains(&(target, Read::Sample)), "{game:?}: {target:?}");
            }
            let transparent = stage(&stages, StageId::ShadowedTransparents);
            assert!(transparent.reads.contains(&(SHADOW_MASK_TARGET, Read::Sample)), "{game:?}");
        }
    }

    #[test]
    fn queues_are_as_long_as_the_games() {
        let capacity = |game, id| match draw(stage(&surfaces(game), id)).order {
            DrawOrder::ShadowedTransparents { capacity } => capacity,
            _ => 0,
        };
        for (game, shadowed) in [(GameId::Halo4, 64), (GameId::Halo2Amp, 96)] {
            assert_eq!(capacity(game, StageId::AlbedoDecals), 256);
            assert_eq!(capacity(game, StageId::ShadowedTransparents), shadowed);
        }
    }

    /// Only Halo 2 Anniversary fades the queued parts of an instance.
    #[test]
    fn opaque_parts_fade_in_both_games() {
        for (game, queued) in [(GameId::Halo4, false), (GameId::Halo2Amp, true)] {
            let stages = surfaces(game);
            let fades = |id| draw(stage(&stages, id)).stipple.is_some();
            assert!(fades(StageId::Albedo) && fades(StageId::StaticLighting));
            for id in [StageId::AlbedoDecals, StageId::ShadowedTransparents, StageId::Transparents] {
                assert_eq!(fades(id), queued, "{id:?}");
            }
            assert!(!fades(StageId::SkyTransparents));
        }
    }

    #[test]
    fn the_sky_has_a_sort_of_its_own() {
        let stages = surfaces(GameId::Halo4);
        assert_eq!(draw(stage(&stages, StageId::SkyTransparents)).select.tags, DrawableTags::SKY);
        assert!(!draw(stage(&stages, StageId::Transparents)).select.tags.intersects(DrawableTags::SKY));
    }

    /// Hiding the see-through parts leaves the effects that sort with them; under
    /// water neither is drawn.
    #[test]
    fn effects_stay_without_the_see_through_parts() {
        let push = |parts, sorted| {
            let mut list = StageList::new();
            Transparents { game: GameId::Halo2Amp }.push(None, parts, sorted, &mut list);
            list.finish()
        };
        let hidden = push(false, true);
        assert_eq!(hidden.len(), 1);
        assert_eq!(draw(&hidden[0]).select.tags, SORTED_EFFECTS);
        let under_water: Vec<StageId> = push(true, false).iter().map(|stage| stage.id).collect();
        assert_eq!(under_water, [StageId::ShadowedTransparents]);
    }

    /// The fog table is drawn before the sorts, a bloom level after them.
    #[test]
    fn sorted_parts_may_read_what_was_drawn_before_them() {
        let picture = |id| TargetSet { color: vec![TargetRef::Frame(id)], ..TargetSet::default() };
        let mut stages = surfaces(GameId::Halo4);
        let fog = StageDesc { targets: picture(TargetId::FogTable), ..StageDesc::clear(StageId::Clear) };
        stages.insert(stages.len() - 2, fog);
        stages.push(StageDesc { targets: picture(TargetId::BloomFull), ..StageDesc::clear(StageId::Clear) });
        read_earlier_pictures(&mut stages);
        for id in [StageId::SkyTransparents, StageId::Transparents] {
            let sorted = stage(&stages, id);
            assert_eq!(sorted.targets.depth, Some(TargetRef::Depth));
            assert!(sorted.depth_read_only);
            let reads = &sorted.reads;
            let times = |target| reads.iter().filter(|(read, _)| *read == target).count();
            assert_eq!(times(TargetRef::Depth), 1);
            assert!(reads.contains(&(TargetRef::Depth, Read::Material)));
            assert_eq!(times(TargetRef::Frame(TargetId::FogTable)), 1);
            assert_eq!(times(ALBEDO_TARGET), 1);
            assert_eq!(times(TargetRef::Frame(TargetId::BloomFull)), 0);
        }
    }

    /// Explicit 45 keeps a pixel where bit `ps_block_size - 1` of y, or with odd
    /// bits of x ^ y, is set. Together the four passes give each of the sixteen
    /// values once in every tile.
    #[test]
    fn the_pattern_holds_each_level_once() {
        let value = |x: u32, y: u32| {
            PATTERN_PASSES.iter().fold(0, |value, &(mask, block_size, odd_bits)| {
                let of = if odd_bits { x ^ y } else { y };
                value | if of & block_size as u32 != 0 { mask } else { 0 }
            })
        };
        let mut values: Vec<u32> = (0..16).map(|at| value(at % 4, at / 4)).collect();
        assert_eq!(value(1, 0), 8);
        assert_eq!(value(0, 2), 3);
        values.sort_unstable();
        assert_eq!(values, (0..16).collect::<Vec<u32>>());
    }

    #[test]
    fn the_pattern_covers_the_screen_once_for_each_bit() {
        let materials: Vec<MaterialId> = (0..4).map(MaterialId).collect();
        let mesh = screen_quad(screen_layout(), &materials);
        assert_eq!(mesh.vertices.bytes().len(), 4 * mesh.layout.stride as usize);
        let parts: Vec<_> = mesh.parts.iter().map(|part| (part.index_start, part.index_count, part.material)).collect();
        assert_eq!(parts, materials.iter().map(|material| (0, 6, *material)).collect::<Vec<_>>());
    }

    /// It writes over marked pixels and leaves depth and stencil to the lights.
    #[test]
    fn the_composite_only_draws_over_what_was_lit_in_one_pass() {
        let state = composite_state();
        assert!(!state.depth_write);
        assert!(state.blend[0].state().is_none());
        assert_eq!(state.stencil, StencilMode::Halo4(25).key());
    }
}
