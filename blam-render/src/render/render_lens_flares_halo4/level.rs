//! The H4 flare passes on the level camera, before bloom.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use blam_sim::effects::lens_flares_halo4::{H4FlareView, Projection};
use crate::render::render_objects::Halo3LevelObjects;
use blam_sim::render::render_lens_flares::FlareOwner;
use blam_sim::render::render_lens_flares_halo4::{FLAG_OWNER_OBJECT, H4LevelFlareSource};
use blam_sim::render::render_view::{DepthConvention, View, view_frame_of};
use blam_sim::render_methods::render_method_types::Gen3Value;
use blam_sim::scenario::scenario_zone_state::Level;
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::visibility::hidden_objects::HiddenObjects;
use blam_tags::math::matrix_math::{IDENTITY_TRANSFORM, transform_point, transform_vector};
use blam_tags::math::real_math::unit_unless_under_micro;

use crate::rasterizer::Gpu;
use crate::rasterizer::rasterizer_occlusion_queries::{FlarePatch, result_target};
use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use crate::render::render_instance::{DrawableTags, PickId};
use crate::render::render_picking::Picked;
use crate::render::render_scene::Scene;
use crate::render::render_stages::{FrameDesc, StageDesc, StageKind, StageView, TargetDesc, TargetRef};
use crate::render::render_visibility::{VisibilityRegionView, VisibleSet};
use crate::render::views::render_player_view_halo4::{H4Exposure, H4_SKY_PICK_KIND};
use crate::render_methods::render_method_submit_reach::sky_follow_transform;

use super::collection::{FlareCollection, FlareRegion};
use super::{FlareBlock, FlareCounting, H4ObjectFlares, flare_stage};

pub const LEVEL_FLARE_STAGE: &str = "halo4 level flares";

pub struct H4LevelFlares {
    sources: Vec<H4LevelFlareSource>,
    /// Each reflection's instance carries its owner object's pick and stands
    /// at the identity: what an editor does to the object (a move, a
    /// deletion, a filter) it does to the flare, drawn mesh or not, and a
    /// moved one's transform is the move itself.
    draws: H4ObjectFlares,
    objects: Arc<Halo3LevelObjects>,
    collection: FlareCollection,
}

impl H4LevelFlares {
    /// `result` is the frame index where the caller appends [`Self::target`].
    pub fn attach(sources: Vec<H4LevelFlareSource>, objects: Arc<Halo3LevelObjects>, scene: &mut Scene, result: TargetRef, notes: &mut Vec<String>) -> Option<Self> {
        let draws = H4ObjectFlares::attach_lenses(sources.iter().map(|source| source.flare.as_ref()), FlareCounting::Expected, scene, result, notes)?;
        for (&instance, material) in draws.instances.iter().zip(&draws.materials) {
            if let Some(owner) = object_owner(sources[material.flare].owner) {
                scene.instances[instance as usize].pick = PickId::object(owner);
            }
        }
        let collection = FlareCollection::new(&sources, &objects);
        Some(Self { sources, draws, objects, collection })
    }

    /// The clusters `view`'s walk reached from the camera's cluster
    /// `camera`, which decide the objects, lights and effects whose flares
    /// it submits; `None` with every cluster shown.
    pub(crate) fn set_region(&self, level: &Level, view: &View, camera: Option<ClusterReference>, region: Option<&VisibilityRegionView>) {
        self.collection.set_region(level, view, camera, region);
    }

    pub fn target() -> TargetDesc {
        result_target()
    }

    pub fn reflections(&self) -> usize {
        self.draws.materials.len()
    }

    pub fn shaders(&self) -> [ShaderStage; 2] {
        let shared = &self.draws.materials[0].shared;
        [shared.vertex.clone(), shared.fragment.clone()]
    }

    pub fn sources(&self) -> &[H4LevelFlareSource] {
        &self.sources
    }

    /// A replacement of this placement needs to rediscover its emitters.
    /// Moving or hiding it can reuse the current emitter table.
    pub fn owns_placement(&self, placement: u32) -> bool {
        self.sources.iter().any(|source| {
            object_owner(source.owner).and_then(|object| self.objects.objects.get(object as usize))
                .is_some_and(|object| object.placement == placement)
        })
    }

    /// The presentation's view, sky selection and adapted exposure. The
    /// executor supplies the final visible set and the edited/timed scene.
    pub fn stage(self: &Arc<Self>, view: View, active_sky: Option<u16>, exposure: &H4Exposure) -> StageDesc {
        let Some(Gen3Value::Floats(exposure)) = exposure.value("ps_view_self_illum_exposure") else {
            unreachable!("H4Exposure supplies ps_view_self_illum_exposure");
        };
        let visible = VisibleSet { instances: self.draws.instances(), objects: Vec::new() };
        StageDesc {
            name: LEVEL_FLARE_STAGE,
            kind: StageKind::H4LevelFlares(Arc::new(H4LevelFlareFrame {
                layer: self.clone(),
                active_sky,
                exposure: exposure[1],
                region: self.collection.region(&view),
                baked: None,
            })),
            view: Some(Arc::new(StageView { view, visible: Some(visible), viewport: None })),
            ..flare_stage()
        }
    }
}

/// The object a flare's owner is, or is on.
pub(super) fn object_owner(owner: FlareOwner) -> Option<u32> {
    match owner {
        FlareOwner::Object { object, .. } | FlareOwner::ObjectLight { object, .. } => Some(object),
        FlareOwner::Effect { object, .. } if object != FLAG_OWNER_OBJECT => Some(object),
        _ => None,
    }
}

/// Whether the object a flare is of or on is hidden, and the flare with it.
fn owner_hidden(owner: FlareOwner, hidden: &HiddenObjects) -> bool {
    object_owner(owner).is_some_and(|object| hidden.hides(object))
}

#[derive(Debug)]
struct BakedFlares {
    patches: Vec<FlarePatch>,
    blocks: HashMap<u32, FlareBlock>,
}

/// A frame-local snapshot: preparing one view cannot replace the constants
/// or depth patches queued for a different view.
#[derive(Clone)]
pub struct H4LevelFlareFrame {
    layer: Arc<H4LevelFlares>,
    active_sky: Option<u16>,
    exposure: f32,
    /// What the view's walk found ([`FlareCollection::region`]).
    region: Option<FlareRegion>,
    baked: Option<Arc<BakedFlares>>,
}

impl std::fmt::Debug for H4LevelFlareFrame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("H4LevelFlareFrame")
            .field("active_sky", &self.active_sky)
            .field("exposure", &self.exposure)
            .field("baked", &self.baked)
            .finish_non_exhaustive()
    }
}

impl H4LevelFlareFrame {
    fn bake(&self, scene: &Scene, visible: &VisibleSet, allowed: &VisibleSet, view: &View) -> BakedFlares {
        let projector = |position| project_level(view, position);
        let flare_view = level_flare_view(view, &projector);
        let allowed: HashSet<_> = allowed.instances.iter().map(|&(index, _)| index).collect();
        let sky = self.active_sky.filter(|&sky| visible.instances.iter().any(|&(index, _)| {
            scene.instances.get(index as usize).is_some_and(|instance| {
                instance.tags.intersects(DrawableTags::SKY)
                    && matches!(instance.pick.decode(), Picked::Other(H4_SKY_PICK_KIND, index) if index >> 16 == u32::from(sky))
            })
        }));
        let layer = &self.layer;
        // Each emitter with a reflection to draw, by the first of them: a
        // deleted owner's have lost their tags.
        let mut emitters = HashMap::new();
        for (&instance, material) in layer.draws.instances.iter().zip(&layer.draws.materials) {
            let Some(drawn) = scene.instances.get(instance as usize) else { continue };
            if allowed.contains(&instance) && drawn.tags.intersects(DrawableTags::FLARE) {
                emitters.entry(material.flare).or_insert(drawn.transform);
            }
        }
        let (patches, blocks) = layer.draws.bake_inputs(layer.sources.iter().map(|source| source.flare.as_ref()), view, &flare_view, self.exposure, |index| {
            let source = &layer.sources[index];
            let owner_delta = emitters.get(&index).map(|&transform| (transform != IDENTITY_TRANSFORM).then_some(transform))?;
            if owner_hidden(source.owner, &layer.objects.hidden) {
                return None;
            }
            if !source.admitted(view, sky, owner_delta.as_ref())
                || !layer.collection.keeps(index, owner_delta.as_ref(), self.region.as_ref(), view)
            {
                return None;
            }
            let (mut input, values) = source.input_at(&layer.objects, scene.constants.view.time);
            if let Some(delta) = owner_delta {
                input.position = transform_point(&delta, input.position);
                input.forward = unit_unless_under_micro(transform_vector(&delta, input.forward));
            }
            if let Some((root, parallax)) = source.sky_follow {
                let mut transform = IDENTITY_TRANSFORM;
                transform[9..].copy_from_slice(&input.position);
                let transform = sky_follow_transform(transform, root, parallax, view.position);
                input.position = [transform[9], transform[10], transform[11]];
            }
            Some((input, values))
        });
        let blocks = layer.draws.instances.iter().copied().zip(blocks)
            .filter(|(instance, block)| block.misc[2] > 0.5 && allowed.contains(instance)).collect();
        BakedFlares { patches, blocks }
    }

    pub(crate) fn block(&self, instance: u32) -> Option<Vec<u8>> {
        self.baked.as_ref()?.blocks.get(&instance).map(FlareBlock::bytes)
    }

    pub(crate) fn result(&self) -> TargetRef {
        self.layer.draws.result()
    }

    pub(crate) fn encode_occlusion(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        depth: &wgpu::Texture,
        result: &wgpu::Texture,
        convention: DepthConvention,
    ) -> Result<(), String> {
        let Some(baked) = &self.baked else { return Err("level flares were not prepared".to_owned()) };
        if baked.blocks.is_empty() {
            return Ok(());
        }
        self.layer.draws.resolve.encode_patches(gpu, encoder, depth, result, convention, &baked.patches)
    }
}

/// Called after editor and layer filtering, before the common frame planner.
/// The returned frame keeps only admitted draws and owns their constants.
pub(crate) fn prepare_level_flare_stages(frame: &FrameDesc, scene: &Scene, visible: &VisibleSet) -> Option<FrameDesc> {
    if !frame.stages.iter().any(|stage| matches!(&stage.kind, StageKind::H4LevelFlares(flares) if flares.baked.is_none())) {
        return None;
    }
    let mut frame = frame.clone();
    for stage in &mut frame.stages {
        let StageKind::H4LevelFlares(flares) = &stage.kind else { continue };
        if flares.baked.is_some() {
            continue;
        }
        let Some(view) = &stage.view else { continue };
        let Some(allowed) = &view.visible else { continue };
        let empty = VisibleSet::default();
        let allowed = if stage.select.tags.intersects(DrawableTags::FLARE) { allowed } else { &empty };
        let baked = flares.bake(scene, visible, allowed, &view.view);
        let mut own_view = (**view).clone();
        own_view.visible = Some(VisibleSet {
            instances: allowed.instances.iter().copied().filter(|(index, _)| baked.blocks.contains_key(index)).collect(),
            objects: Vec::new(),
        });
        stage.view = Some(Arc::new(own_view));
        stage.kind = StageKind::H4LevelFlares(Arc::new(H4LevelFlareFrame { baked: Some(Arc::new(baked)), ..(**flares).clone() }));
    }
    Some(frame)
}

/// A level's `view` as its flares read it, projecting by `project`
/// ([`project_level`]).
pub(crate) fn level_flare_view<'a>(view: &View, project: Projection<'a>) -> H4FlareView<'a> {
    let axes = view_frame_of(view);
    H4FlareView {
        eye: axes.eye,
        forward: axes.forward,
        right: axes.right,
        up: axes.up,
        viewport: view.size.map(|side| side as f32),
        project,
    }
}

/// Use the level's own perspective matrix (including an off-centre view),
/// and pass the focal scale separately for the flare's billboard.
pub(crate) fn project_level(view: &View, position: [f32; 3]) -> Option<([f32; 2], [f32; 2])> {
    let clip = view.clip(position);
    let depth = view.depth_of(position);
    if clip[3] <= 1e-6 || depth <= 1e-6 {
        return None;
    }
    let focal = [0, 1].map(|axis| view.projection[axis][axis] * depth / clip[3]);
    Some(([clip[0] / clip[3], clip[1] / clip[3]], focal))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::render::render_visibility_publish::HidingProbe;
    use blam_sim::game::game_rules::HALO2AMP_SIM_RULES;
    use blam_sim::objects::object_placement::CreationOptions;
    use blam_sim::render::render_lens_flares::FlareOwner;
    use blam_sim::render::render_lens_flares_halo4::h4_level_flare_sources;
    use blam_sim::render::render_view::{DepthConvention, look_along, reversed_infinite_projection};
    use blam_sim::scenario::scenario_zone_state::level_load;
    use blam_sim::tag_files::BackendTags;
    use blam_sim::tag_files::tag_loader::TagLoader;
    use blam_tags::game::GameId;
    use blam_tags::math::real_math::unit_unless_under_micro;
    use blam_tags::tag_file_backends::TagSource;

    /// The flares of objects 0's and 1's attachments, and those of their
    /// lights.
    pub(crate) fn hiding_probes(hidden: &HiddenObjects) -> Vec<HidingProbe> {
        let own = [0, 1].map(|object| FlareOwner::Object { object, attachment: 0 });
        let lit = [0, 1].map(|object| FlareOwner::ObjectLight { object, light: 0 });
        [("lens flares", own), ("lens flares of lights", lit)]
            .into_iter()
            .map(|(name, owners)| {
                let hidden = hidden.clone();
                HidingProbe::new(name, move |_| owners.into_iter().filter(|&owner| !owner_hidden(owner, &hidden)).filter_map(object_owner).collect())
            })
            .collect()
    }

    fn zanzibar_sun() -> Option<(Arc<H4LevelFlares>, Scene, View)> {
        let game = GameId::Halo2Amp;
        let tags = blam_tags::test_kits::game_kit_tags(game)?;
        let definitions = blam_tags::test_kits::definitions_root();
        let mut provider = BackendTags::kit_folder(game, tags.clone(), definitions.clone());
        let reader = TagLoader::new(
            Arc::new(TagSource::LooseFolder { root: tags, game: Some(game), definitions_root: definitions.clone() }),
            definitions, &HALO2AMP_SIM_RULES, true,
        );
        let level = level_load(&provider, r"levels\sway\ca_zanzibar\ca_zanzibar", None, &CreationOptions::default())
            .expect("installed Zanzibar scenario");
        let objects = Arc::new(Halo3LevelObjects::default());
        let sources = h4_level_flare_sources(&level, &objects, &[], &[], &mut provider, &reader);
        let sun: Vec<_> = sources.sources.into_iter().filter(|source| {
            source.owner == FlareOwner::Sky { sky: 0, attachment: 0 }
        }).collect();
        assert_eq!(sun.len(), 1, "the sky effect emits once: {:?}", sources.warnings);
        let source = &sun[0];
        assert!(source.rest.position.iter().zip([-2424.4585, 2721.6052, 1329.6736])
            .all(|(&actual, expected)| (actual - expected).abs() < 0.001));
        assert!(!source.rest.object_attached, "the lens is an effect part, not the sky's own lens attachment");
        assert_eq!(source.rest.effect_autofades, Some(false));
        assert_eq!(source.rest.scale, 1.0, "the effect supplies radius separately from the marker's 0.1 scale");
        assert!(source.sky_follow.is_none());
        assert_eq!(source.flare.reflections.len(), 18);
        assert_eq!(source.flare.images.len(), 8);
        assert_eq!(source.flare.occlusion_reflection, Some(0));
        assert_eq!(source.flare.inner_scale, 1.0);
        assert_eq!((source.flare.reflections[4].axis_offset, source.flare.reflections[16].axis_offset), (0.05, 1.0));
        assert!(source.flare.reflections[16].flags.lock_x);

        let [x, y, z] = source.rest.position;
        let forward = unit_unless_under_micro([x - 200.0, y - 200.0, z]);
        let eye = [0.0; 3];
        let view = View {
            position: eye,
            view: look_along(eye, forward, [0.0, 0.0, 1.0]),
            projection: reversed_infinite_projection(std::f32::consts::FRAC_PI_2, 16.0 / 9.0, 0.05),
            size: [1280, 720],
            forward,
            depth: DepthConvention::Direct,
        };
        // The stage must see the owning sky in the final visibility set.
        let mut scene = Scene::default();
        let mut sky = crate::render::screen_postprocess_halo2::screen_instance(crate::render::render_mesh::MeshId(0));
        sky.tags = DrawableTags::SKY;
        sky.pick = PickId::new(H4_SKY_PICK_KIND, 0);
        scene.instances.push(sky);
        let flares = H4LevelFlares::attach(sun, objects, &mut scene, TargetRef::Frame(0), &mut Vec::new())
            .expect("the sun's reflection materials");
        Some((Arc::new(flares), scene, view))
    }

    /// Reads the installed sky effect, including its actual marker and maps.
    /// Exercise the common executor's preparation without a GPU device.
    #[test]
    fn zanzibar_sky_effect_bakes_all_reflections_with_one_depth_patch_and_live_exposure() {
        let Some((flares, scene, view)) = zanzibar_sun() else { return };
        let exposure = H4Exposure::new(0.0, 1.0);
        let visible = VisibleSet { instances: vec![(0, 1.0)], objects: Vec::new() };
        let prepare = |view, active_sky, visible: &VisibleSet, exposure: &H4Exposure| {
            let stage = flares.stage(view, active_sky, exposure);
            let frame = FrameDesc { stages: vec![stage], ..Default::default() };
            let prepared = prepare_level_flare_stages(&frame, &scene, visible).unwrap();
            assert_eq!(prepared.stages[0].name, LEVEL_FLARE_STAGE);
            let StageKind::H4LevelFlares(frame) = &prepared.stages[0].kind else { panic!("flare stage") };
            frame.baked.clone().expect("flare stage baked")
        };
        let active = |baked: &BakedFlares| {
            flares.draws.materials.iter().zip(&flares.draws.instances)
                .filter_map(|(material, instance)| baked.blocks.contains_key(instance).then_some(material.reflection))
                .collect::<Vec<_>>()
        };
        let all_reflections: Vec<_> = (0..18).collect();
        assert_eq!(flares.draws.materials.iter().map(|material| material.reflection).collect::<Vec<_>>(), all_reflections);
        let baked = prepare(view, Some(0), &visible, &exposure);
        assert_eq!(active(&baked), (0..16).collect::<Vec<_>>());
        assert_eq!(baked.patches.len(), 1, "the reflection siblings share their emitter's depth query");
        let count = |depth| crate::rasterizer::rasterizer_occlusion_queries::count_patch(
            |_| depth, view.size, &baked.patches[0], view.depth,
        ).unwrap();
        assert!(count(0.0).passed > 0);
        assert_eq!(count(0.99).passed, 0, "foreground depth hides the sun's patch");
        assert!(baked.blocks.values().all(|block| block.occlusion[0] == 0.0));
        let block = |baked: &BakedFlares, reflection: usize| baked.blocks[&flares.draws.instances[reflection]];
        let star = block(&baked, 0);
        let ghost = block(&baked, 4);
        assert_eq!(star.modulation[..2], [1.0, 16.0]);
        assert_eq!(ghost.modulation[..2], [0.0, 16.0]);
        assert_ne!(star.center_rotation[0], ghost.center_rotation[0]);

        // Move the sun away from the image centre without changing the
        // eye, depth, or focal scale. The two anamorphic reflections use
        // brightness proportional to clamp(1 - 3 * proximity^2, 0, 1).
        let mut off_center = view;
        off_center.projection[2][0] = -0.7;
        let offset = prepare(off_center, Some(0), &visible, &exposure);
        assert_eq!(active(&offset), all_reflections);
        assert_eq!(offset.patches.len(), 1);
        assert!(offset.blocks.values().all(|block| block.occlusion[0] == 0.0));
        let source = &flares.sources()[0];
        let proximity = |view: &View| {
            let ([x, y], _) = project_level(view, source.rest.position).unwrap();
            1.0 - x.hypot(y) / std::f32::consts::SQRT_2
        };
        let (near, away) = (proximity(&view), proximity(&off_center));
        let cutoff = (1.0_f32 / 3.0).sqrt();
        assert!(near > cutoff && away < cutoff, "the views straddle the authored brightness cutoff");
        for (index, maximum) in [(16, 0.33), (17, 0.1)] {
            let reflection = &source.flare.reflections[index];
            assert!(reflection.flags.proximity_input);
            assert_eq!(reflection.radius.evaluate(near, 0.0), 25.0);
            assert_eq!(reflection.brightness.evaluate(near, 0.0), 0.0, "reflection {index} is suppressed by brightness, not radius");
            let expected = maximum * (1.0 - 3.0 * away * away);
            assert!((reflection.brightness.evaluate(away, 0.0) - expected).abs() < 1e-6);
            assert!((block(&offset, index).modulation[2] - expected).abs() < 1e-6);
        }
        assert_eq!(block(&offset, 16).center_rotation[0], block(&offset, 0).center_rotation[0], "the streak locks X to the flare");

        exposure.set(0.0, 2.0);
        let brighter = prepare(view, Some(0), &visible, &exposure);
        assert_eq!(active(&brighter), active(&baked));
        assert_eq!(block(&brighter, 0).misc[0], star.misc[0] * 2.0);
        assert_eq!(block(&baked, 0), star, "preparing a second view leaves queued constants intact");
        for hidden in [
            prepare(view, Some(1), &visible, &exposure),
            prepare(view, None, &visible, &exposure),
            prepare(view, Some(0), &VisibleSet::default(), &exposure),
        ] {
            assert!(hidden.patches.is_empty() && hidden.blocks.is_empty());
        }
        let restored = prepare(view, Some(0), &visible, &exposure);
        assert_eq!(restored.patches, brighter.patches);
        assert_eq!(restored.blocks, brighter.blocks);
    }

    #[test]
    fn zanzibar_composes_the_sun_before_bloom() {
        use blam_sim::render::render_cameras::{default_horizontal_fov_degrees, game_vertical_fov};
        use blam_sim::structures::cluster_partitions::engine_point;
        use blam_sim::visibility::visibility_collection::CameraClusterState;
        use crate::main::main_game::{LevelRequest, load_level};
        use crate::render::render_visibility::visible_level;
        use crate::render::screen_postprocess_halo4::is_bloom_stage;

        const SIZE: [u32; 2] = [1230, 784];
        let game = GameId::Halo2Amp;
        let Some(tags_root) = blam_tags::test_kits::game_kit_tags(game) else { return };
        let loaded = load_level(LevelRequest {
            host: crate::host::test_host(), tags_root, kit_root: None, game,
            definitions_root: blam_tags::test_kits::definitions_root(),
            scenario: r"levels\sway\ca_zanzibar\ca_zanzibar".to_owned(), document: None, selection: None,
        }).expect("Zanzibar's real level assembly");
        let part = loaded.scene.halo4.as_ref().expect("H2AMP level view");
        let flares = part.flares.as_ref().expect("composed H4 flares");
        let sun = flares.sources().iter().position(|source| source.owner == FlareOwner::Sky { sky: 0, attachment: 0 })
            .expect("one sun on the Zanzibar sky");
        let mut camera = loaded.start_camera();
        camera.position = engine_point([-25.57, -6.25, 7.62]);
        (camera.yaw, camera.pitch) = (1.886, 0.057);
        camera.fov_y = game_vertical_fov(game, default_horizontal_fov_degrees(game), SIZE[0] as f32 / SIZE[1] as f32);
        let mut walk = CameraClusterState::default();
        let visible = visible_level(&loaded.level, &loaded.scene, &camera, SIZE, false, &mut walk);
        let frame = part.frame_now();
        let at = |predicate: fn(&StageDesc) -> bool| frame.stages.iter().position(predicate).unwrap();
        let flare_stage = at(|stage| stage.name == LEVEL_FLARE_STAGE);
        assert!(at(|stage| stage.name == "transparents") < flare_stage);
        assert!(flare_stage < at(|stage| is_bloom_stage(stage.name)));
        let prepared = prepare_level_flare_stages(&frame, &loaded.scene.scene, &visible.visible).unwrap();
        let StageKind::H4LevelFlares(flare) = &prepared.stages[flare_stage].kind else { panic!("production flare stage") };
        let TargetRef::Frame(target) = flare.result() else { panic!("flare occlusion must have a frame target") };
        assert_eq!(frame.targets[target as usize].name, "flare occlusion");
        let baked = flare.baked.as_ref().unwrap();
        let count = flares.draws.materials.iter().zip(&flares.draws.instances)
            .filter(|(material, index)| material.flare == sun && baked.blocks.contains_key(*index)).count();
        assert_eq!(count, 18);
        let star = flares.draws.materials.iter().zip(&flares.draws.instances)
            .find(|(material, _)| material.flare == sun && material.reflection == 0).unwrap().1;
        let [x, y, ..] = baked.blocks[star].center_rotation;
        let px = (1.0 + x) * SIZE[0] as f32 / 2.0;
        let py = (1.0 - y) * SIZE[1] as f32 / 2.0;
        assert!((px - 253.51).abs() < 0.2 && (py - 107.40).abs() < 0.2, "view D projects the sun at ({px}, {py})");

        // D reversed looks away from the emitter, even though its owning
        // sky is still selected.
        (camera.yaw, camera.pitch) = (-0.83775804, -0.34906585);
        let visible = visible_level(&loaded.level, &loaded.scene, &camera, SIZE, false, &mut walk);
        let reversed = prepare_level_flare_stages(&part.frame_now(), &loaded.scene.scene, &visible.visible).unwrap();
        let stage = reversed.stages.iter().find(|stage| stage.name == LEVEL_FLARE_STAGE).unwrap();
        let StageKind::H4LevelFlares(flare) = &stage.kind else { panic!("reversed flare stage") };
        assert!(flare.block(*star).is_none(), "behind the view, the star has no draw");
    }

    /// An object's attachment and its light flare with no mesh of the object
    /// in the scene, as at its imposter's distance. Each follows an edit of
    /// the object, and goes with it when it is deleted, filtered out, or in
    /// no cluster the view reached.
    #[test]
    fn an_object_flare_follows_its_object_not_the_objects_mesh() {
        use blam_sim::objects::light_locations::LightSearch;
        use blam_sim::objects::object_placement::{LevelObjects, test_placed_object};
        use blam_sim::render::render_lens_flares_reach::ListedLight;
        use blam_tags::math::real_math::BoundingSphere;
        let Some((sun, _, view)) = zanzibar_sun() else { return };
        let original = &sun.sources()[0];
        let position = original.rest.position;
        let mut transform = IDENTITY_TRANSFORM;
        transform[9..].copy_from_slice(&position);
        let objects = Arc::new(Halo3LevelObjects::from_list(LevelObjects { objects: vec![test_placed_object(0, "", transform)], ..Default::default() }));
        for owner in [FlareOwner::Object { object: 0, attachment: 0 }, FlareOwner::ObjectLight { object: 0, light: 0 }] {
            let mut scene = Scene::default();
            let mut source = H4LevelFlareSource::new(owner, original.flare.clone(), original.rest);
            if matches!(owner, FlareOwner::ObjectLight { .. }) {
                let sphere = BoundingSphere { center: position, radius: 10.0 };
                source.listed_light = Some(ListedLight { sphere, priority: None });
                source.light_search = Some(LightSearch { point: position, bounds: sphere, falls_back: true, owner: objects.light_owner(0), end: None });
            }
            let flares = Arc::new(H4LevelFlares::attach(
                vec![source], objects.clone(), &mut scene, TargetRef::Frame(0), &mut Vec::new(),
            ).unwrap());
            assert!(scene.instances.iter().all(|instance| instance.pick == PickId::object(0)), "every reflection is the object's to edit and filter");
            let exposure = H4Exposure::new(0.0, 1.0);
            let bake = |stage: StageDesc, scene: &Scene| {
                let frame = FrameDesc { stages: vec![stage], ..Default::default() };
                let prepared = prepare_level_flare_stages(&frame, scene, &VisibleSet::default()).unwrap();
                let StageKind::H4LevelFlares(frame) = &prepared.stages[0].kind else { panic!("flare stage") };
                frame.baked.clone().unwrap()
            };
            let stage = || flares.stage(view, None, &exposure);
            let start = bake(stage(), &scene);
            let star = &flares.draws.instances[0];
            assert_eq!(start.blocks[star].center_rotation[..2], project_level(&view, position).unwrap().0, "{owner:?}");

            let untouched = scene.instances.clone();
            for instance in &mut scene.instances {
                instance.transform[9] += 200.0;
            }
            let moved = bake(stage(), &scene);
            let [x, y, z] = position;
            assert_eq!(moved.blocks[star].center_rotation[..2], project_level(&view, [x + 200.0, y, z]).unwrap().0, "{owner:?}");
            assert_ne!(moved.blocks[star].center_rotation, start.blocks[star].center_rotation);

            for instance in &mut scene.instances {
                instance.tags = DrawableTags(0);
            }
            assert!(bake(stage(), &scene).blocks.is_empty(), "a deleted object's {owner:?}");
            scene.instances = untouched;

            objects.hidden.set(HashSet::from([0]));
            assert!(bake(stage(), &scene).blocks.is_empty(), "the level's hidden object's {owner:?}");
            objects.hidden.set(HashSet::new());
            assert!(!bake(stage(), &scene).blocks.is_empty(), "shown again, {owner:?}");

            let mut filtered = stage();
            let mut own = (**filtered.view.as_ref().unwrap()).clone();
            own.visible = Some(VisibleSet::default());
            filtered.view = Some(Arc::new(own));
            assert!(bake(filtered, &scene).blocks.is_empty(), "a hidden object's {owner:?}");

            let mut elsewhere = stage();
            let StageKind::H4LevelFlares(frame) = &elsewhere.kind else { panic!("flare stage") };
            let unreached = H4LevelFlareFrame { region: Some(FlareRegion::nowhere()), ..(**frame).clone() };
            elsewhere.kind = StageKind::H4LevelFlares(Arc::new(unreached));
            assert!(bake(elsewhere, &scene).blocks.is_empty(), "no cluster the view reached lists {owner:?}");
        }
    }

    /// The real kit flare through the ordinary frame runner and GPU depth
    /// resolve. Isolate the flare before bloom with a controlled depth
    /// target; draw the same stage and materials after a device replacement.
    #[test]
    fn zanzibar_level_flare_resolves_depth_and_recovers_on_a_new_device() {
        use crate::cache::{ResourceCaches, cache_budget::Budget};
        use crate::rasterizer::rasterizer_readback::read_back_rgba16f;
        use crate::rasterizer::rasterizer_render_targets::SceneTargets;
        use crate::render::render::draw_until_ready;
        use crate::render::render_stages::{ClearValues, TargetSet};

        const NAME: &str = "zanzibar_level_flare_resolves_depth_and_recovers_on_a_new_device";
        let Some((flares, scene, view)) = zanzibar_sun() else { return };
        let Some(first) = crate::harness::device::own_gpu_for(NAME) else { return };
        let Some(second) = crate::harness::device::own_gpu_for(NAME) else { return };
        let exposure = H4Exposure::new(0.0, 1.0);
        let visible = VisibleSet { instances: vec![(0, 1.0)], objects: Vec::new() };
        let clear = |depth| StageDesc {
            targets: TargetSet { color: vec![TargetRef::Hdr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
            clear: Some(ClearValues { color: Some([0.0, 0.0, 0.0, 0.5]), depth: Some(depth), ..Default::default() }),
            ..Default::default()
        };
        let frame = |depth| FrameDesc {
            targets: vec![H4LevelFlares::target()],
            stages: vec![clear(depth), flares.stage(view, Some(0), &exposure)],
            shaders: flares.shaders().into(),
        };
        let open = frame(0.0);
        let covered = frame(0.99);
        let shoot = |gpu: &Gpu, frame: &FrameDesc, visible: &VisibleSet| {
            let targets = SceneTargets::new(gpu, view.size);
            let stats = draw_until_ready(gpu, frame, &scene, visible, &mut ResourceCaches::new(gpu, Budget::default()), &view, &targets);
            assert!(stats.errors.is_empty(), "{:?}", stats.errors);
            assert_eq!(stats.draws_waiting, 0);
            read_back_rgba16f(gpu, &targets.hdr)
        };
        let present = shoot(&first, &open, &visible);
        let covered = shoot(&first, &covered, &visible);
        assert!(present.as_chunks::<4>().0.iter().any(|p| p[..3].iter().any(|&channel| channel != 0)));
        assert!(covered.as_chunks::<4>().0.iter().all(|p| *p == [0, 0, 0, 0x3800]));
        assert!(present.as_chunks::<4>().0.iter().all(|p| p[3] == 0x3800), "an additive RGB draw leaves alpha untouched");
        assert_eq!(shoot(&first, &open, &VisibleSet::default()), covered, "a hidden sky contributes no flare");

        crate::harness::device::lose_device(&first);
        assert_eq!(shoot(&second, &open, &visible), present, "the kept scene rebuilds its resolver and reflection resources");
    }
}
