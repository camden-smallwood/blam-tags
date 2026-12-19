//! A loaded level's scene moved to what the scenario document now says,
//! without a reload (PLAN §3.4). Owned by P3-C.
//!
//! The editor's sync (`editor::sync`) diffs the document against the loaded
//! level and hands this module the placements that changed, each as a
//! transform change or a rebuild; this module builds the patched scene:
//!
//! - **Transform.** Every instance of the subject (all that carry its pick:
//!   the object, its attachments, variant children, lights, flares, shadow
//!   mirrors) and of the placements parented to it (Halo 3 on, by object
//!   name, through the chain) is moved by `T(new) ∘ T(loaded)⁻¹`, where `T`
//!   is the game's placement matrix (`placement_transform_of`: Halo 2's
//!   `rotate_euler`, everyone else's `euler_basis`). The instance's own
//!   transform need not be `T` (a vehicle at rest, a child at a marker): the
//!   move is relative.
//! - **Rebuild.** The subject's instances are retired in place and the
//!   single-object builder's appended ([`ObjectBuilder`], P3-F;
//!   `scene_build::replace_instances`).
//! - Patches start from the loaded scene every time and are never
//!   compounded, so a document back at the loaded values gives the loaded
//!   transforms bit for bit.
//! - **Clusters.** The walk's object partition was built once from the
//!   loaded scene, so the moved and appended instances get their own:
//!   grouped by object pick, the group's sphere located and its reached
//!   clusters taken (the partition's rule: `partition_objects`, i.e. the
//!   engine's `cluster_partition_reconnect` → `structure_clusters_in_sphere`).
//!   [`fix_visible`] then corrects a walked set: retired and moved instances
//!   out, moved and appended ones back in when a cluster they reach was
//!   reached, they meet the frustum and they have not faded. The portal
//!   volumes are not re-tested for them (they may draw where the walk would
//!   cull them, never the reverse).
//! - **Drag overrides.** While a gizmo drag is in flight the view draws
//!   [`override_scene`]: the same move from a [`PlacementPose`] per subject,
//!   on a copy of the (patched) scene, frustum-tested only.

use std::collections::{HashMap, HashSet};

use blam_sim::objects::object_placement::{CreatedObject, ObjectType};
use blam_sim::objects::lights::LightSource;
use blam_sim::physics::collisions::LeafLocator as _;
use blam_sim::render::render_lens_flares::FlareOwner;
use blam_sim::scenario::scenario::Placement;
pub use blam_sim::scenario::scenario_edit_sync::{PatchKind, PlacedChange};
use blam_sim::scenario::scenario_zone_state::Level;
use blam_sim::structures::cluster_partitions::structure_clusters_in_sphere;
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_tags::math::{RealEulerAngles3d, RealPoint3d};

use blam_sim::structures::cluster_partitions::{MAXIMUM_CLUSTERS_PER_OBJECT, ObjectLocationRetry};
use crate::render::render_visibility::VisibleLevel;
use blam_sim::structures::cluster_partitions::engine_point;
use crate::render::render::scene_at;
use crate::main::main_game::LoadedLevel;
use crate::render::render_structure::{LevelScene, ReplacedInstances, SceneParts, replace_instances};
use blam_sim::render::render_view::View;
use crate::render::render_picking_placements::{PlacementIndex, halo3_list_placements, object_pick_placements};
use blam_sim::scenario::scenario_subjects::SubjectRef;
use blam_sim::effects::effect_scenery::placement_transform_of;
use blam_tags::math::matrix_math::{compose, affine_inverse};
use blam_tags::math::real_math::BoundingSphere;
use blam_tags::math::real_math::SphereTest;
use blam_tags::math::matrix_math::max_axis_scale;
use blam_tags::math::real_math::sphere_test;
use blam_tags::math::matrix_math::transform_point;
use crate::render::render_visibility::instance_sphere;
use crate::render::render_picking::Picked;
use crate::render::render_instance::{DrawableTags, PickId};
use crate::render::render_objects_halo4::H4ReflectionEdits;
use crate::render::render_scene::Scene;
use crate::render::views::render_player_view::{HALO3_EFFECT_OBJECTS, Halo3Frame, LevelRig};
use blam_tags::game::GameId;
use blam_tags_definitions::runtime::TagReference;

/// A placement's stored pose: what a gizmo drag changes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlacementPose {
    pub position: [f32; 3],
    /// Radians, as stored.
    pub rotation: RealEulerAngles3d,
    /// As stored (0 and below draw as 1, `Placement::scale_or_one`).
    pub scale: f32,
}

impl PlacementPose {
    pub fn of(p: &Placement) -> Self {
        PlacementPose { position: p.position.to_array(), rotation: p.rotation, scale: p.scale }
    }

    /// `p` with this pose.
    pub fn applied(&self, p: &Placement) -> Placement {
        let mut out = p.clone();
        out.position = RealPoint3d { x: self.position[0], y: self.position[1], z: self.position[2] };
        out.rotation = self.rotation;
        out.scale = self.scale;
        out
    }
}

/// What moves an object's instances from `from` to `to`, in `game`'s
/// placement matrices: `T(to) ∘ T(from)⁻¹`.
pub fn placement_delta(game: GameId, from: &Placement, to: &Placement) -> [f32; 12] {
    compose(&placement_transform_of(game, to), &affine_inverse(&placement_transform_of(game, from)))
}

/// By `PickId::object` index, the placement that made the object: the rule
/// `PlacementIndex::build` uses (the Halo 3 rig's own list where the level
/// keeps one).
pub fn object_placements(level: &Level, scene: &LevelScene) -> Vec<Option<u32>> {
    match scene.halo3.as_ref().and_then(|h| h.rig.as_ref()) {
        Some(rig) => halo3_list_placements(&rig.objects, &level.objects),
        None => object_pick_placements(level.scenario.family, &level.objects, &level.scenario.placements),
    }
}

// ---------------------------------------------------------------------------
// The single-object builder (P3-F)

/// One object to build alone.
pub struct ObjectBuildRequest<'a> {
    /// The document's value (palette resolved in `definition`).
    pub placement: &'a Placement,
    /// Its `ScenarioModel::placements` index (the loaded one's too).
    pub placement_index: u32,
    /// Its `Level::objects` index (creation order).
    pub created: u32,
    /// The pick its instances must carry, as the level build numbered it.
    pub pick: PickId,
    /// Its creation over the document (BSP mask, device position at rest).
    pub object: &'a CreatedObject,
    /// Every placement with the document's values (the loaded list's order).
    pub placements: &'a [Placement],
    /// `objects_create_from_scenario` over the document: `Level::objects`
    /// in its order, less any the edit no longer creates (retired).
    pub objects: &'a [CreatedObject],
}

/// A game's single-object build: the call a rebuild patch makes (P3-F1:
/// Halo CE and Halo 2; P3-F2: Halo 3, ODST, Reach, Halo 4). Methods take
/// `&mut self`: the adapters keep tag caches and the lighting context.
/// What a game keeps per object beyond the scene's instances (CE's value
/// table, Halo 2's instance data keyed by scene index, Halo 3's spliced
/// object table) is the adapter's to update in [`Self::commit`], once the
/// instances' final indices are known.
pub trait ObjectBuilder {
    /// The object's instances alone. Mesh ids in the instances index the
    /// parts' meshes; material ids in each mesh's parts index the parts'
    /// materials (both are rebased when appended).
    fn build(&mut self, request: &ObjectBuildRequest<'_>) -> Result<SceneParts, String>;

    /// Resample the object lighting of an object that moved (its instances
    /// in `scene` already moved). The default keeps the lighting as built.
    fn relight(&mut self, _request: &ObjectBuildRequest<'_>, _scene: &mut Scene, _instances: &[u32]) -> Result<(), String> {
        Ok(())
    }

    /// The built object's instances are in `scene` where `replaced` says
    /// (its old ones retired): update the game's per-object tables. The
    /// default has none.
    fn commit(&mut self, _request: &ObjectBuildRequest<'_>, _replaced: &ReplacedInstances, _scene: &mut Scene) -> Result<(), String> {
        Ok(())
    }
}

/// The level's single-object builder; `None` where its game has none yet
/// (a rebuild then falls back to a reload, saying so).
///
/// - Halo CE and Halo 2 (P3-F1): the game's own one-object build
///   (`ce_build_level_object`, `h2_build_level_object`, the very function
///   the level build loops over) with a fresh object-lighting sample of the
///   document's placement.
/// - Halo 3 and ODST (round 16b): `halo3_single_object`, the level's own
///   object pass run over the edited placement's family against the
///   loaded table, meshed as the level meshes its objects ([`H3Adapter`]).
/// - Reach and Halo 4 place their objects through the same table but mesh
///   and light them through their own composers: none yet (a rebuild
///   reloads; their moves patch).
pub fn object_builder(loaded: &LoadedLevel) -> Option<Box<dyn ObjectBuilder + '_>> {
    if loaded.scene.ce.is_some() {
        return Some(Box::new(CeAdapter::new(loaded)));
    }
    if loaded.scene.halo2.is_some() {
        return Some(Box::new(H2Adapter::new(loaded)));
    }
    if loaded.scene.halo3.as_ref().is_some_and(|part| part.rig.is_some()) && loaded.assembly.is_some() {
        return Some(Box::new(H3Adapter::new(loaded)));
    }
    None
}

/// Halo CE's single-object builder over a loaded level.
struct CeAdapter<'l> {
    loaded: &'l LoadedLevel,
    tag_source: blam_tags::tag_file_backends::TagSource,
    provider: blam_sim::tag_files::BackendTags,
    /// The object-lighting context, made on the first rebuild.
    lighting: Option<blam_sim::render::render_objects_static_lighting_halo1::CeObjectLighting>,
    /// The last build, for [`ObjectBuilder::commit`]: the object and the
    /// materials its build made.
    pending: Option<(
        crate::render::render_objects_halo1::CeObjectBuild,
        Vec<std::sync::Arc<crate::render_methods::render_method_submit_halo1::CePassMaterial>>,
    )>,
}

impl<'l> CeAdapter<'l> {
    fn new(loaded: &'l LoadedLevel) -> Self {
        let source = &loaded.source;
        CeAdapter {
            loaded,
            tag_source: source.tag_source(),
            provider: source.tags(),
            lighting: None,
            pending: None,
        }
    }
}

impl ObjectBuilder for CeAdapter<'_> {
    fn build(&mut self, request: &ObjectBuildRequest<'_>) -> Result<SceneParts, String> {
        use crate::render::render_objects_halo1::{CeObjectBuilder, CeObjectCaches, ce_build_level_object};
        use blam_sim::render::render_objects_static_lighting_halo1::CeObjectLighting;
        let level = &self.loaded.level;
        let ce = self.loaded.scene.ce.as_ref().ok_or("not a Halo CE level")?;
        let assembly = &ce.view.assembly;
        let lighting = self.lighting.get_or_insert_with(|| CeObjectLighting::new(level, &self.provider));
        let light = lighting.sample(level, assembly, &self.provider, request.placement, request.object);
        // A fresh builder: the object built alone, as the level build builds it.
        let mut builder = CeObjectBuilder::in_kit(&self.loaded.source.host, &self.tag_source, self.loaded.source.kit_root.clone());
        builder.fog = Some(std::sync::Arc::clone(&ce.view));
        let mut caches = CeObjectCaches::default();
        let mut scratch = Scene::default();
        let mut notes = Vec::new();
        let build = ce_build_level_object(
            level,
            assembly,
            request.created as usize,
            Some(request.placement),
            request.object,
            Some(&light),
            &mut builder,
            &mut self.provider,
            &mut caches,
            &mut scratch,
            &mut notes,
        );
        let instances: Vec<_> = build.instance.iter().map(|instance| crate::render::render_instance::Instance { pick: request.pick, ..instance.clone() }).collect();
        if instances.is_empty() {
            notes.extend(builder.notes.iter().cloned());
            return Err(if notes.is_empty() { "nothing of it draws".to_owned() } else { notes.join("; ") });
        }
        self.pending = Some((build, builder.materials.clone()));
        Ok(SceneParts { meshes: scratch.meshes, materials: scratch.materials, instances })
    }

    /// The rebuilt object's values (lighting, change colours, functions,
    /// the dynamic lights reaching it) go to its new materials only: the
    /// loaded level's materials keep the loaded table, so an undo shows the
    /// level as loaded. Its shadow, light flares and dynamic lights' effect
    /// on other objects keep the loaded values until a reload.
    fn commit(&mut self, _request: &ObjectBuildRequest<'_>, _replaced: &ReplacedInstances, _scene: &mut Scene) -> Result<(), String> {
        use crate::render::render_objects_halo1::{CeLevelObjects, ce_apply_object_build};
        let Some((build, materials)) = self.pending.take() else { return Ok(()) };
        let ce = self.loaded.scene.ce.as_ref().ok_or("not a Halo CE level")?;
        let mut objects = CeLevelObjects {
            values: std::sync::Arc::clone(&ce.objects.values),
            lights: ce.objects.lights.clone(),
            spheres: ce.objects.spheres.clone(),
            ..CeLevelObjects::default()
        };
        ce_apply_object_build(&mut objects, build, &materials);
        Ok(())
    }
}

/// Halo 2's single-object builder over a loaded level.
#[allow(clippy::type_complexity, reason = "a one-off type, spelled where it is used")]
struct H2Adapter<'l> {
    loaded: &'l LoadedLevel,
    tag_source: blam_tags::tag_file_backends::TagSource,
    provider: blam_sim::tag_files::BackendTags,
    /// The object-lighting context, made on the first rebuild (the load
    /// drops the assembly's).
    lighting: Option<blam_sim::render::render_objects_static_lighting_halo2::H2ObjectLighting>,
    /// The last build's instance data, for [`ObjectBuilder::commit`].
    pending: Option<crate::render::render_structure_halo2::H2InstanceData>,
    /// The last build's cloth (its preview and rest pose), for
    /// [`ObjectBuilder::commit`] to step in its new mesh.
    pending_cloth: Option<(std::sync::Arc<blam_sim::models::models::LoadedRenderModel>, Option<std::sync::Arc<[[f32; 4]]>>)>,
}

impl<'l> H2Adapter<'l> {
    fn new(loaded: &'l LoadedLevel) -> Self {
        let source = &loaded.source;
        H2Adapter {
            loaded,
            tag_source: source.tag_source(),
            provider: source.tags(),
            lighting: None,
            pending: None,
            pending_cloth: None,
        }
    }
}

impl ObjectBuilder for H2Adapter<'_> {
    fn build(&mut self, request: &ObjectBuildRequest<'_>) -> Result<SceneParts, String> {
        use blam_sim::render::render_objects_static_lighting_halo2::H2ObjectLighting;
        use crate::render::views::render_player_view_halo2::{H2ObjectBuilder, h2_build_level_object};
        let level = &self.loaded.level;
        let part = self.loaded.scene.halo2.as_ref().ok_or("not a Halo 2 level")?;
        let lighting = self.lighting.get_or_insert_with(|| H2ObjectLighting::new(level, &self.provider));
        let light = lighting.sample(level, &self.provider, request.placement, request.object);
        // As the app composes Halo 2 levels: objects in their rest poses.
        let mut builder = H2ObjectBuilder::for_patch(&self.tag_source, &self.loaded.source, std::sync::Arc::clone(&part.instances), &self.loaded.scene, true);
        let mut scratch = LevelScene {
            scene: Scene::default(),
            meshes: Vec::new(),
            origins: Vec::new(),
            material_base: Vec::new(),
            cluster_counts: Vec::new(),
            bucket_instances: HashMap::new(),
            halo3: None,
            reach: None,
            halo4: None,
            halo2: None,
            ce: None,
            walk: Default::default(),
            cloth: Default::default(),
        };
        let build = h2_build_level_object(&mut builder, level, request.created as usize, request.placement, request.object, Some(&light), &mut scratch);
        let Some(instance) = build.instance.clone() else {
            let notes = builder.notes();
            return Err(if notes.is_empty() { "nothing of it draws".to_owned() } else { notes.join("; ") });
        };
        self.pending = Some(build.data);
        self.pending_cloth = build.cloth.map(|(_, preview, rows)| (preview, rows));
        Ok(SceneParts {
            meshes: scratch.scene.meshes,
            materials: scratch.scene.materials,
            instances: vec![crate::render::render_instance::Instance { pick: request.pick, ..instance }],
        })
    }

    /// The rebuilt object's instance data (lighting record, change colours,
    /// functions) under its new instance's index in the level's table, which
    /// its new materials read; the loaded instances' entries are untouched.
    /// Its dynamic lights, shadows and flares keep the loaded values until a
    /// reload.
    fn commit(&mut self, request: &ObjectBuildRequest<'_>, replaced: &ReplacedInstances, scene: &mut Scene) -> Result<(), String> {
        // Its cloth steps in its new mesh (`effects::cloth`), in place of
        // the sheet a rebuild before this one added.
        if let Some((preview, rows)) = self.pending_cloth.take() {
            for instance in replaced.added.clone() {
                let Some(mesh) = scene.instances.get(instance as usize).map(|instance| instance.mesh) else { continue };
                let Some(entry) = scene.meshes.get(mesh.0 as usize) else { continue };
                let stride = u64::from(crate::render::render_structure_halo2::H2_LEVEL_STRIDE);
                let vertices = std::sync::Arc::clone(&entry.desc.vertices);
                self.loaded.scene.cloth.add_rebuilt(request.created, mesh, vertices, std::sync::Arc::clone(&preview), rows.clone(), stride, crate::render::views::render_player_view_halo2::h2_cloth_encoder());
            }
        }
        let Some(data) = self.pending.take() else { return Ok(()) };
        let part = self.loaded.scene.halo2.as_ref().ok_or("not a Halo 2 level")?;
        let mut table = part.instances.write().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut next = (**table).clone();
        for instance in replaced.added.clone() {
            next.insert(instance, data.clone());
        }
        *table = std::sync::Arc::new(next);
        Ok(())
    }
}

/// Halo 3's and ODST's single-object builder over a loaded level.
struct H3Adapter<'l> {
    loaded: &'l LoadedLevel,
    tag_source: blam_tags::tag_file_backends::TagSource,
    provider: blam_sim::tag_files::BackendTags,
    /// The last build's object table (the loaded one with the family
    /// spliced in) and the family's slots in it, for [`ObjectBuilder::commit`].
    pending: Option<(crate::render::render_objects::Halo3LevelObjects, Vec<u32>)>,
}

impl<'l> H3Adapter<'l> {
    fn new(loaded: &'l LoadedLevel) -> Self {
        let source = &loaded.source;
        H3Adapter {
            loaded,
            tag_source: source.tag_source(),
            provider: source.tags(),
            pending: None,
        }
    }
}

impl ObjectBuilder for H3Adapter<'_> {
    /// The placement's family (it, its model variant children) built by the
    /// level's object pass over the document's placements and creation
    /// (`halo3_single_object`, refused when indices would move), its dead
    /// and device rest poses as the level takes them, then meshed as
    /// `compose_halo3_layers` meshes the placed objects: one
    /// `Halo3ObjectMeshes` lit by the table's lights and reading the
    /// table's per-object values, its materials wrapped as the level's
    /// object entries. Its lighting is the load's sample of the object:
    /// blam-sim's sampler reads the placement from the loaded `Level`.
    fn build(&mut self, request: &ObjectBuildRequest<'_>) -> Result<SceneParts, String> {
        use blam_sim::render::render_view::DepthConvention;
        use crate::render::render_objects::halo3_device_poses;
        use crate::render_methods::render_method_submit::Halo3LevelObjectState;
        use crate::render::views::object_view::Halo3ObjectMeshes;
        use crate::render::render_objects::{halo3_dead_rest_poses, halo3_place_object_meshes, halo3_single_object};
        use blam_sim::objects::object_placement::{Halo3ObjectInputs, ObjectsLevel};
        use crate::rasterizer::rasterizer_shader_definitions::Halo3Shaders;
        use blam_sim::scenario::scenario_sky::sky_children;
        let level = &self.loaded.level;
        let part = self.loaded.scene.halo3.as_ref().ok_or("not a Halo 3 level")?;
        let rig = part.rig.as_ref().ok_or("the level has no object table")?;
        let assembly = self.loaded.assembly.as_ref().ok_or("the level has no assembly")?;
        let mut scenario = level.scenario.clone();
        scenario.placements = request.placements.to_vec();
        let mut created = level.objects.clone();
        if let Some(slot) = created.get_mut(request.created as usize) {
            *slot = *request.object;
        }
        let lighting: Vec<_> = assembly.object_lights.iter().map(|l| l.light).collect();
        let cubemaps: Vec<_> = assembly.bsps.iter().map(|b| b.cubemaps.clone()).collect();
        let inputs = Halo3ObjectInputs { lighting: &lighting, cubemaps: &cubemaps };
        let edited = ObjectsLevel { level, scenario: &scenario, objects: &created };
        let mut single = halo3_single_object(edited, &inputs, request.placement_index, &rig.objects, &self.provider).map_err(|why| why.to_string())?;
        // A sky's children are meshed with their sky (`sky::place_sky_objects`).
        let under_sky = sky_children(level, &rig.objects);
        if single.family.iter().any(|object| under_sky.iter().any(|&(child, _)| child == *object)) {
            return Err("it hangs from a sky".to_owned());
        }
        let mut notes = Vec::new();
        halo3_dead_rest_poses(&self.loaded.source.host, &self.tag_source, self.loaded.source.game, &scenario, &mut single.objects, &mut notes);
        let animations = halo3_device_poses(&self.loaded.source.host, &self.tag_source, &self.provider, &mut single.objects, &mut notes);
        let mut table = rig.objects.clone();
        single.splice_into(&mut table);
        let slots = single.instance_slots(&rig.objects);
        let mut shaders = Halo3Shaders::new(&self.loaded.source.host, &self.tag_source);
        let mut meshes = Halo3ObjectMeshes::new(&self.loaded.source.host, &self.tag_source, &mut shaders, DepthConvention::Direct, Some(std::sync::Arc::from(table.lights.clone())))
            .with_objects(Halo3LevelObjectState::of_animated(&table, &animations))
            .with_level(std::sync::Arc::clone(&part.state));
        let mut scratch = Scene::default();
        let mut build = |s: &mut Scene, m: &_, r: &_, pose: Option<&[[f32; 4]]>| meshes.build_posed(s, m, r, pose);
        halo3_place_object_meshes(&mut scratch, &single.objects, &mut build);
        notes.extend(meshes.notes.iter().cloned());
        // A family with no model draws nothing, as the level drew it; a
        // model that would not build says why.
        if scratch.instances.is_empty() && !notes.is_empty() {
            return Err(notes.join("; "));
        }
        for entry in &mut scratch.materials {
            entry.passes = std::sync::Arc::new(crate::render::views::render_player_view::ObjectEntries { inner: std::sync::Arc::clone(&entry.passes), sort_bias: 0.0, sky: false });
        }
        self.pending = Some((table, slots));
        Ok(SceneParts { meshes: scratch.meshes, materials: scratch.materials, instances: scratch.instances })
    }

    /// The family's objects (`Scene::objects`, by the loaded table's slots
    /// after the level's first placed object) take the rebuilt values.
    ///
    /// The rig's casters are listed by the loaded mirrors (its per-view
    /// shadow stages draw those), so when the object keeps its model and
    /// regions (its type, variant and device are the loaded ones: a scale,
    /// colours or flags), its retired mirrors cast again, moved by the
    /// placement's delta as a transform patch moves them. Another model
    /// casts nothing until a reload; the rig's lights and flares keep the
    /// loaded object.
    fn commit(&mut self, request: &ObjectBuildRequest<'_>, replaced: &ReplacedInstances, scene: &mut Scene) -> Result<(), String> {
        use crate::render::render_lightmap_shadows::SHADOW_CASTER;
        let Some((table, slots)) = self.pending.take() else { return Ok(()) };
        let part = self.loaded.scene.halo3.as_ref().ok_or("not a Halo 3 level")?;
        let loaded = self.loaded.level.scenario.placements.get(request.placement_index as usize).ok_or("not in the loaded placements")?;
        let document = request.placement;
        if loaded.definition == document.definition && loaded.variant == document.variant && same_device(loaded, document) {
            let delta = placement_delta(self.loaded.level.scenario.game, loaded, document);
            let base = &self.loaded.scene.scene;
            for &i in &replaced.retired {
                let (Some(from), Some(to)) = (base.instances.get(i as usize), scene.instances.get_mut(i as usize)) else { continue };
                if from.tags == SHADOW_CASTER {
                    to.tags = SHADOW_CASTER;
                    to.transform = compose(&delta, &from.transform);
                }
            }
        }
        let first = part.placed.first_object;
        for slot in slots.into_iter().filter(|&slot| slot != u32::MAX) {
            let (Some(object), Some(to)) = (table.instances.get(slot as usize), scene.objects.get_mut((first + slot) as usize)) else { continue };
            let mut object = object.clone();
            for attachment in &mut object.attachments {
                attachment.0 += first;
            }
            *to = object;
        }
        Ok(())
    }
}

/// Whether two placements' device values are the same (the engine's
/// device type has no `PartialEq`).
fn same_device(a: &Placement, b: &Placement) -> bool {
    format!("{:?}", a.device) == format!("{:?}", b.device)
}

// ---------------------------------------------------------------------------
// Patching

/// What a patch reads.
pub struct PatchInput<'a> {
    pub game: GameId,
    /// The loaded scene.
    pub base: &'a Scene,
    /// `Level::objects`.
    pub created: &'a [CreatedObject],
    /// `objects_create_from_scenario` over the document.
    pub edited_created: &'a [CreatedObject],
    /// The loaded placements.
    pub placements: &'a [Placement],
    /// [`object_placements`].
    pub by_placement: &'a [Option<u32>],
    /// The loaded level's placement index.
    pub index: &'a PlacementIndex,
    /// The cluster holding a point.
    pub locate: &'a dyn Fn([f32; 3]) -> Option<ClusterReference>,
    /// The clusters a sphere (centre, radius) reaches from a start, at most
    /// `max`.
    pub reach: &'a dyn Fn(ClusterReference, [f32; 3], f32, usize) -> Vec<ClusterReference>,
}

/// A patched scene and what it changed.
pub struct PatchedScene {
    pub scene: Scene,
    /// Previous reference-point choices for the next H4/H2AMP edit.
    pub reflections: H4ReflectionEdits,
    /// The loaded placements with the document's values where they changed.
    pub placements: Vec<Placement>,
    /// The placement index over the patched scene.
    pub index: PlacementIndex,
    /// Instances moved or appended (sorted, once each).
    pub touched: Vec<u32>,
    /// Instances retired by a rebuild.
    pub retired: Vec<u32>,
    /// The clusters each touched instance is listed in.
    pub clusters: HashMap<u32, Vec<(u8, u16)>>,
    /// What did not apply (a relight that failed).
    pub notes: Vec<String>,
    /// Wall time per step, in order.
    pub timings: Vec<(&'static str, std::time::Duration)>,
}

/// The patch of `loaded` for `changes`.
pub fn patch_level(
    loaded: &LoadedLevel,
    index: &PlacementIndex,
    by_placement: &[Option<u32>],
    changes: &[PlacedChange],
    edited_created: &[CreatedObject],
    builder: Option<&mut (dyn ObjectBuilder + '_)>,
) -> Result<PatchedScene, String> {
    patch_level_with_reflections(loaded, index, by_placement, changes, edited_created, builder, None)
}

/// Like [`patch_level`], retaining object cubemap sampling history across
/// consecutive edits. The base meshes and transforms are still the load's.
pub fn patch_level_with_reflections(
    loaded: &LoadedLevel,
    index: &PlacementIndex,
    by_placement: &[Option<u32>],
    changes: &[PlacedChange],
    edited_created: &[CreatedObject],
    builder: Option<&mut (dyn ObjectBuilder + '_)>,
    previous: Option<&H4ReflectionEdits>,
) -> Result<PatchedScene, String> {
    let level = &loaded.level;
    let odst = level.scenario.game == GameId::Halo3Odst;
    if odst && changes.iter().any(|change| change.kind == PatchKind::Rebuild) {
        use crate::effects::effect_scenery::EffectSceneryLoader;
        let source = loaded.source.tag_source();
        let provider = loaded.source.tags();
        let mut definitions = blam_sim::objects::object_definitions::ObjectTables::default();
        let mut effects = EffectSceneryLoader::new(&loaded.source.host, &source, level.scenario.game).with_objects(HALO3_EFFECT_OBJECTS);
        for change in changes.iter().filter(|change| change.kind == PatchKind::Rebuild) {
            if let Some(definition) = &change.document.definition {
                let object = edited_created.iter().enumerate().find_map(|(index, edited)| {
                    (edited.placement == change.placement && level.objects.get(index) == Some(edited)).then_some(index)
                });
                if effects.placement_has_level_effects(level, &change.document, object) != Some(false) {
                    return Err(format!("{} needs its replacement effects recomposed", placement_label(&level.scenario.placements, change.placement)));
                }
                if change.document.kind != ObjectType::SoundScenery
                    && replacement_has_rig_effects(&provider, &mut definitions, definition, change.document.variant.as_deref().unwrap_or_default()) != Some(false)
                {
                    return Err(format!("{} needs its replacement lights or flares recomposed", placement_label(&level.scenario.placements, change.placement)));
                }
            }
        }
    }
    let locate = |p: [f32; 3]| level.collision.cluster_at(level.active, engine_point(p));
    let reach = |start: ClusterReference, centre: [f32; 3], radius: f32, max: usize| {
        structure_clusters_in_sphere(&level.portals, start, engine_point(centre), radius, max)
    };
    let input = PatchInput {
        game: level.scenario.game,
        base: &loaded.scene.scene,
        created: &level.objects,
        edited_created,
        placements: &level.scenario.placements,
        by_placement,
        index,
        locate: &locate,
        reach: &reach,
    };
    let halo3 = loaded.scene.halo3.as_ref().filter(|_| odst);
    let frame = halo3.map(|halo3| &halo3.frame);
    let rig = halo3.and_then(|halo3| halo3.rig.as_deref());
    let mut patch = patch_scene_with_effects(&input, changes, builder, frame, rig)?;
    patch.reflections = H4ReflectionEdits::for_scene(loaded, &mut patch.scene, &patch.touched, previous);
    Ok(patch)
}

/// The rig captured by the frame submits lights and flares independently of
/// the patched scene's object picks and visible instances.
fn rig_effect_placements(rig: &LevelRig) -> HashSet<u32> {
    let light_owner = |source| match source {
        LightSource::Object { object, .. } | LightSource::Effect { object, .. } => Some(object),
        LightSource::Scenario(_) | LightSource::Marker { .. } => None,
    };
    let lights = rig.lights.lights.iter().filter_map(|light| light_owner(light.source));
    let flares = rig.flares.sources.iter().filter_map(|flare| match flare.owner {
        FlareOwner::Object { object, .. } | FlareOwner::ObjectLight { object, .. } | FlareOwner::Effect { object, .. } => Some(object),
        // Light flares are covered by their lights, and projectile flares
        // are already recorded in the frame's placement_frame_effects.
        FlareOwner::Light(_) | FlareOwner::Projectile { .. } | FlareOwner::Sky { .. } => None,
    });
    lights.chain(flares).filter_map(|mut index| {
        loop {
            let object = rig.objects.objects.get(index as usize)?;
            if object.placement != u32::MAX {
                return Some(object.placement);
            }
            // Variant children follow the placement that created them. Its
            // own parent may be a separately editable scenario placement.
            index = object.parent?;
        }
    }).collect()
}

/// A rebuild can introduce rig sources even when the old placement had
/// none. Check the replacement's own attachments and selected variant's
/// children; an ordinary effect without light or flare parts is harmless
/// to the rig.
fn replacement_has_rig_effects(
    provider: &blam_sim::tag_files::BackendTags,
    tables: &mut blam_sim::objects::object_definitions::ObjectTables,
    definition: &TagReference,
    variant: &str,
) -> Option<bool> {
    use blam_sim::objects::object_definitions::{elements, tag_ref};
    use blam_sim::render::render_lens_flares::read_effect_flare_parts;

    let mut pending = vec![(definition.clone(), variant.to_owned())];
    let mut seen = HashSet::new();
    while let Some((tag, variant)) = pending.pop() {
        if !seen.insert((tag.clone(), variant.clone())) {
            continue;
        }
        let index = tables.definition(provider, &tag)?;
        let definition = &tables.definitions[index as usize];
        for attachment in &definition.attachments {
            match attachment.kind.group.map(u32::to_be_bytes).as_ref() {
                Some(b"ligh" | b"lens") => return Some(true),
                Some(b"effe") => {
                    let effect = provider.read_reference(&attachment.kind).ok()?;
                    let root = effect.root();
                    if !read_effect_flare_parts(&root).is_empty()
                        || elements(&root, "events").iter().flat_map(|event| elements(event, "parts")).any(|part| {
                            tag_ref(&part, "type").is_some_and(|part| part.group == Some(u32::from_be_bytes(*b"ligh")))
                        })
                    {
                        return Some(true);
                    }
                }
                _ => {}
            }
        }
        pending.extend(definition.variant_children(&variant).iter().map(|child| (child.child.clone(), child.child_variant.clone())));
    }
    Some(false)
}

/// For each placement, the placements parented to it (Halo 3 on: a
/// child's `parent` names its parent's object name).
fn children_of(placements: &[Placement]) -> HashMap<u32, Vec<u32>> {
    let mut by_name: HashMap<u16, u32> = HashMap::new();
    for (i, p) in placements.iter().enumerate() {
        if let Some(name) = p.name {
            by_name.entry(name).or_insert(i as u32);
        }
    }
    let mut out: HashMap<u32, Vec<u32>> = HashMap::new();
    for (i, p) in placements.iter().enumerate() {
        if let Some(parent) = &p.parent
            && let Some(&owner) = by_name.get(&parent.name)
            && owner != i as u32
        {
            out.entry(owner).or_default().push(i as u32);
        }
    }
    out
}

/// The full object pass resolves names only among live objects (and omits
/// sound scenery). If a live child loses its direct parent, its world pose
/// and those of its descendants may change. When a whole branch retires no
/// surviving attachment needs recomposition.
fn retirement_orphans_child(placements: &[Placement], created: &[CreatedObject], retired: &[u32]) -> Option<u32> {
    if retired.is_empty() {
        return None;
    }
    let retired: HashSet<_> = retired.iter().copied().collect();
    let live = created.iter().filter_map(|object| {
        let placement = placements.get(object.placement as usize)?;
        (placement.kind != ObjectType::SoundScenery).then_some((object.placement, placement))
    });
    let by_name: HashMap<_, _> = live.clone().filter_map(|(i, p)| Some((p.name?, i))).collect();
    live.filter(|(i, _)| !retired.contains(i)).find_map(|(i, p)| {
        let parent = by_name.get(&p.parent.as_ref()?.name)?;
        retired.contains(parent).then_some(i)
    })
}

/// A placement's name for a reason.
fn placement_label(placements: &[Placement], i: u32) -> String {
    placements.get(i as usize).map_or_else(|| format!("placement {i}"), |p| SubjectRef::of_placement(p).label())
}

/// `deltas` spread from each moved placement to the placements parented to
/// it, through the chain; a child that changed itself refuses the patch.
fn spread_to_children(deltas: &mut HashMap<u32, [f32; 12]>, children: &HashMap<u32, Vec<u32>>, changed: &HashSet<u32>, placements: &[Placement]) -> Result<(), String> {
    let moved: Vec<(u32, [f32; 12])> = deltas.iter().map(|(&p, &d)| (p, d)).collect();
    for (parent, delta) in moved {
        let mut seen = HashSet::from([parent]);
        let mut stack = children.get(&parent).cloned().unwrap_or_default();
        while let Some(child) = stack.pop() {
            if !seen.insert(child) {
                continue;
            }
            if changed.contains(&child) {
                return Err(format!("{} changed together with the object it is attached to", placement_label(placements, child)));
            }
            deltas.entry(child).or_insert(delta);
            if let Some(more) = children.get(&child) {
                stack.extend(more.iter().copied());
            }
        }
    }
    Ok(())
}

/// Move the instances of each placement in `deltas` (and their objects)
/// from `base`'s transforms into `scene`; the instances moved. Retired
/// instances (no tags) are left alone.
fn apply_deltas(scene: &mut Scene, base: &Scene, index: &PlacementIndex, placements: &[Placement], deltas: &HashMap<u32, [f32; 12]>) -> Vec<u32> {
    let mut touched = Vec::new();
    let mut by_pick: HashMap<PickId, [f32; 12]> = HashMap::new();
    for (&placement, delta) in deltas {
        let Some(p) = placements.get(placement as usize) else { continue };
        for &i in index.instances_of(&SubjectRef::of_placement(p)) {
            let (Some(instance), Some(from)) = (scene.instances.get_mut(i as usize), base.instances.get(i as usize)) else { continue };
            if from.tags == DrawableTags(0) {
                continue;
            }
            instance.transform = compose(delta, &from.transform);
            by_pick.insert(instance.pick, *delta);
            touched.push(i);
        }
    }
    for (object, from) in scene.objects.iter_mut().zip(&base.objects) {
        if let Some(delta) = by_pick.get(&object.pick) {
            object.transform = compose(delta, &from.transform);
            object.sphere = BoundingSphere { center: transform_point(delta, from.sphere.center), radius: from.sphere.radius * max_axis_scale(delta) };
        }
    }
    touched.sort_unstable();
    touched.dedup();
    touched
}

/// What a builder is asked for `placement` (its document value in
/// `placements`).
fn build_request<'a>(input: &PatchInput<'a>, placements: &'a [Placement], placement: u32) -> Result<ObjectBuildRequest<'a>, String> {
    let label = || placement_label(placements, placement);
    let p = placements.get(placement as usize).ok_or_else(|| format!("{}: not in the placements", label()))?;
    let created = input.created.iter().position(|o| o.placement == placement).ok_or_else(|| format!("{}: not created", label()))?;
    let objects = if input.edited_created.is_empty() { input.created } else { input.edited_created };
    let object = objects.iter().find(|o| o.placement == placement).ok_or_else(|| format!("{}: not created", label()))?;
    // The object it made (a Halo 3 variant child, listed after the placed
    // objects, names the same placement: the first is its root), else the
    // object pick its drawn instances carry.
    let pick = input
        .by_placement
        .iter()
        .position(|&made| made == Some(placement))
        .map(|object| PickId::object(object as u32))
        .or_else(|| {
            input
                .index
                .instances_of(&SubjectRef::of_placement(&input.placements[placement as usize]))
                .iter()
                .filter_map(|&i| input.base.instances.get(i as usize))
                .map(|instance| instance.pick)
                .find(|pick| matches!(pick.decode(), Picked::Object(_)))
        })
        .ok_or_else(|| format!("{}: no object pick", label()))?;
    Ok(ObjectBuildRequest { placement: p, placement_index: placement, created: created as u32, pick, object, placements, objects })
}

/// A sphere holding both (the partition's merge).
fn merge_spheres(a: BoundingSphere, b: BoundingSphere) -> BoundingSphere {
    let d: [f32; 3] = std::array::from_fn(|k| b.center[k] - a.center[k]);
    let distance = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    if distance + b.radius <= a.radius {
        return a;
    }
    if distance + a.radius <= b.radius {
        return b;
    }
    let radius = (distance + a.radius + b.radius) * 0.5;
    let t = (radius - a.radius) / distance.max(f32::MIN_POSITIVE);
    BoundingSphere { center: std::array::from_fn(|k| a.center[k] + d[k] * t), radius }
}

/// The clusters each of `touched` is listed in, by the object partition's
/// rule (`partition_objects`): instances with no cluster of their own are
/// grouped by object pick, the group's sphere located (retried
/// as [`ObjectLocationRetry`] says) and the clusters it reaches taken,
/// at most [`MAXIMUM_CLUSTERS_PER_OBJECT`] (an object's own location cluster
/// is relocated and it is grouped too); any other instance with a cluster of
/// its own gets the cluster now holding its centre. An object in no
/// cluster is listed nowhere.
fn touched_clusters(
    scene: &mut Scene,
    touched: &[u32],
    retry: ObjectLocationRetry,
    locate: &dyn Fn([f32; 3]) -> Option<ClusterReference>,
    reach: &dyn Fn(ClusterReference, [f32; 3], f32, usize) -> Vec<ClusterReference>,
) -> HashMap<u32, Vec<(u8, u16)>> {
    let mut out: HashMap<u32, Vec<(u8, u16)>> = HashMap::new();
    let mut groups: Vec<(BoundingSphere, [f32; 3], Vec<u32>)> = Vec::new();
    let mut by_object: HashMap<u32, usize> = HashMap::new();
    for &i in touched {
        let Some(sphere) = instance_sphere(scene, i) else { continue };
        let Some(instance) = scene.instances.get_mut(i as usize) else { continue };
        if instance.tags.intersects(DrawableTags::RIG.union(DrawableTags::SKY)) {
            continue;
        }
        if instance.cluster.is_some() {
            instance.cluster = locate(sphere.center).map(|c| (c.bsp, c.cluster));
            // An object keeps its location cluster and is partitioned
            // with its group, as `partition_objects` does.
            if !instance.tags.intersects(DrawableTags::OBJECT) {
                out.insert(i, instance.cluster.into_iter().collect());
                continue;
            }
        }
        let group = match instance.pick.decode() {
            Picked::Object(object) => by_object.get(&object).copied(),
            _ => None,
        };
        match group {
            Some(g) => {
                groups[g].0 = merge_spheres(groups[g].0, sphere);
                groups[g].2.push(i);
            }
            None => {
                if let Picked::Object(object) = instance.pick.decode() {
                    by_object.insert(object, groups.len());
                }
                let t = &instance.transform;
                groups.push((sphere, [t[9], t[10], t[11]], vec![i]));
            }
        }
    }
    for (sphere, position, instances) in groups {
        let Some(start) = retry.locate(locate, sphere.center, position) else { continue };
        let mut clusters = reach(start, sphere.center, sphere.radius, MAXIMUM_CLUSTERS_PER_OBJECT + 1);
        clusters.truncate(MAXIMUM_CLUSTERS_PER_OBJECT);
        let clusters: Vec<(u8, u16)> = clusters.into_iter().map(|c| (c.bsp, c.cluster)).collect();
        for i in instances {
            out.insert(i, clusters.clone());
        }
    }
    out
}

/// The scene `changes` make of the loaded one. Refused (the reason, for a
/// fallback reload) when a rebuild has no builder or fails, when a placement
/// changed together with the object it is attached to, or when a rebuilt
/// object has objects attached to it, or in ODST when a retired parent
/// leaves a live child.
pub fn patch_scene(input: &PatchInput<'_>, changes: &[PlacedChange], builder: Option<&mut (dyn ObjectBuilder + '_)>) -> Result<PatchedScene, String> {
    patch_scene_with_effects(input, changes, builder, None, None)
}

fn patch_scene_with_effects(
    input: &PatchInput<'_>,
    changes: &[PlacedChange],
    mut builder: Option<&mut (dyn ObjectBuilder + '_)>,
    frame: Option<&Halo3Frame>,
    rig: Option<&LevelRig>,
) -> Result<PatchedScene, String> {
    let mut timings = Vec::new();
    let mut since = std::time::Instant::now();
    let mut step = |timings: &mut Vec<(&'static str, std::time::Duration)>, name: &'static str| {
        timings.push((name, since.elapsed()));
        since = std::time::Instant::now();
    };
    let mut scene = scene_at(input.base, input.base.constants.view.time);
    step(&mut timings, "scene copied");
    let mut placements = input.placements.to_vec();
    let changed: HashSet<u32> = changes.iter().map(|c| c.placement).collect();
    let children = children_of(input.placements);
    let mut deltas: HashMap<u32, [f32; 12]> = HashMap::new();
    let mut rebuilds = Vec::new();
    let mut gone = Vec::new();
    let odst_frame = frame.filter(|_| input.game == GameId::Halo3Odst);
    let particles = odst_frame.and_then(|frame| frame.effects.as_ref()).map(|effects| &effects.placement_particles);
    let owns_particles = |placement| particles.is_some_and(|particles| particles.contains_key(&placement));
    let rig_effects = rig.map(rig_effect_placements).unwrap_or_default();
    let owns_frame_effects = |placement| odst_frame.is_some_and(|frame| frame.placement_frame_effects.contains(&placement));
    for change in changes {
        let i = change.placement as usize;
        let loaded = input.placements.get(i).ok_or_else(|| format!("placement {i} is past the loaded level's"))?;
        let mut document = change.document.clone();
        // What the load computed and a document read does not: the attach
        // pass's flags and the definition's bounding sphere.
        document.stored_can_attach = loaded.stored_can_attach;
        if document.definition == loaded.definition {
            document.bounds = loaded.bounds;
        }
        if rig_effects.contains(&change.placement) {
            return Err(format!("{} needs its lights or flares recomposed", placement_label(input.placements, change.placement)));
        }
        match change.kind {
            PatchKind::Transform => {
                deltas.insert(change.placement, placement_delta(input.game, loaded, &document));
            }
            PatchKind::Rebuild => {
                if odst_frame.is_some() && (owns_particles(change.placement) || owns_frame_effects(change.placement) || loaded.kind == ObjectType::EffectScenery)
                {
                    return Err(format!("{} needs its effects recomposed", placement_label(input.placements, change.placement)));
                }
                if children.contains_key(&change.placement) {
                    return Err(format!("{} changed with objects attached to it", placement_label(input.placements, change.placement)));
                }
                rebuilds.push(change.placement);
            }
            PatchKind::Retire => {
                if owns_frame_effects(change.placement) {
                    return Err(format!("{} owns effects wired into the level frame", placement_label(input.placements, change.placement)));
                }
                gone.push(change.placement);
            }
        }
        placements[i] = document;
    }
    if input.game == GameId::Halo3Odst
        && let Some(child) = retirement_orphans_child(input.placements, input.created, &gone)
    {
        return Err(format!("{} needs its attachment recomposed after its parent retired", placement_label(input.placements, child)));
    }
    spread_to_children(&mut deltas, &children, &changed, input.placements)?;
    if let Some(placement) = deltas.keys().copied().filter(|placement| rig_effects.contains(placement)).min() {
        return Err(format!("{} needs its lights or flares recomposed at the new pose", placement_label(input.placements, placement)));
    }
    if let Some(placement) = deltas.keys().copied().filter(|&placement| {
        owns_particles(placement) || owns_frame_effects(placement)
            || (odst_frame.is_some() && input.placements[placement as usize].kind == ObjectType::EffectScenery)
    }).min() {
        return Err(format!("{} needs its effects recomposed at the new pose", placement_label(input.placements, placement)));
    }
    let mut touched = apply_deltas(&mut scene, input.base, input.index, input.placements, &deltas);
    step(&mut timings, "instances moved");
    let mut retired = Vec::new();
    for &placement in &gone {
        let mut old = input.index.instances_of(&SubjectRef::of_placement(&input.placements[placement as usize])).to_vec();
        if let Some(instances) = particles.and_then(|particles| particles.get(&placement)) {
            old.extend_from_slice(instances);
        }
        retired.extend(replace_instances(&mut scene, &old, SceneParts::default()).retired);
    }
    if !rebuilds.is_empty() {
        let Some(builder) = builder.as_mut() else {
            return Err(format!("no single-object builder for {} yet", input.game.as_str()));
        };
        for &placement in &rebuilds {
            let old = input.index.instances_of(&SubjectRef::of_placement(&input.placements[placement as usize])).to_vec();
            // Nothing of it drew (sound scenery, a model-less object) and it
            // keeps its type and variant: nothing draws now either.
            let (loaded, edited) = (&input.placements[placement as usize], &placements[placement as usize]);
            if old.is_empty() && loaded.definition == edited.definition && loaded.variant == edited.variant {
                continue;
            }
            let request = build_request(input, &placements, placement)?;
            let label = || placement_label(&placements, placement);
            let parts = builder.build(&request).map_err(|why| format!("{}: {why}", label()))?;
            let replaced = replace_instances(&mut scene, &old, parts);
            builder.commit(&request, &replaced, &mut scene).map_err(|why| format!("{}: {why}", label()))?;
            touched.extend(replaced.added.clone());
            retired.extend(replaced.retired);
        }
    }
    step(&mut timings, "objects rebuilt");
    let mut notes = Vec::new();
    if let Some(builder) = builder.as_mut() {
        let mut moved: Vec<u32> = deltas.keys().copied().collect();
        moved.sort_unstable();
        for placement in moved {
            let instances = input.index.instances_of(&SubjectRef::of_placement(&input.placements[placement as usize])).to_vec();
            let relit = build_request(input, &placements, placement).and_then(|request| builder.relight(&request, &mut scene, &instances));
            if let Err(why) = relit {
                notes.push(format!("{}: lighting kept: {why}", placement_label(&placements, placement)));
            }
        }
    }
    touched.retain(|i| !retired.contains(i));
    touched.sort_unstable();
    touched.dedup();
    retired.sort_unstable();
    step(&mut timings, "objects relit");
    let clusters = touched_clusters(&mut scene, &touched, ObjectLocationRetry::for_game(input.game), input.locate, input.reach);
    step(&mut timings, "clusters located");
    let index = PlacementIndex::from_parts(input.created, &placements, input.by_placement, &scene);
    step(&mut timings, "placement index");
    Ok(PatchedScene { scene, reflections: H4ReflectionEdits::default(), placements, index, touched, retired, clusters, notes, timings })
}

/// `base` with each subject in `overrides` (and the placements attached to
/// it) moved to its pose; the instances moved. `placements` and `index` are
/// `base`'s (the patched ones while a patch shows).
pub fn override_scene(
    game: GameId,
    base: &Scene,
    index: &PlacementIndex,
    placements: &[Placement],
    overrides: &HashMap<SubjectRef, PlacementPose>,
) -> (Scene, Vec<u32>) {
    let mut scene = scene_at(base, base.constants.view.time);
    let mut deltas: HashMap<u32, [f32; 12]> = HashMap::new();
    for (subject, pose) in overrides {
        let Some(placement) = index.placement_of(subject) else { continue };
        let Some(p) = placements.get(placement as usize) else { continue };
        deltas.insert(placement, placement_delta(game, p, &pose.applied(p)));
    }
    let changed: HashSet<u32> = deltas.keys().copied().collect();
    // A dragged child of a dragged parent keeps its own drag.
    let children = children_of(placements);
    let mut spread = deltas.clone();
    if spread_to_children(&mut spread, &children, &HashSet::new(), placements).is_ok() {
        for (placement, delta) in spread {
            if !changed.contains(&placement) {
                deltas.insert(placement, delta);
            }
        }
    }
    let touched = apply_deltas(&mut scene, base, index, placements, &deltas);
    (scene, touched)
}

/// Correct `visible` (walked over the loaded scene) for a patched `scene`:
/// `retired` and `touched` instances out, then each touched instance back
/// in when it meets the frustum, has not faded, and (unless every cluster
/// draws, or it is a sky) one of its `clusters` was reached. With no
/// `clusters` (a drag's preview) the frustum alone decides. A walk that
/// started nowhere (Halo CE and Halo 2 outside the level) adds nothing.
pub fn fix_visible(
    scene: &Scene,
    visible: &mut VisibleLevel,
    view: &View,
    touched: &[u32],
    retired: &[u32],
    clusters: Option<&HashMap<u32, Vec<(u8, u16)>>>,
    all_clusters: bool,
) {
    let out: HashSet<u32> = touched.iter().chain(retired).copied().collect();
    if out.is_empty() {
        return;
    }
    visible.visible.instances.retain(|(i, _)| !out.contains(i));
    if !all_clusters && visible.start.is_none() {
        return;
    }
    let reached: HashSet<(u8, u16)> = visible.clusters.iter().map(|c| (c.bsp, c.cluster)).collect();
    let retired: HashSet<u32> = retired.iter().copied().collect();
    let frustum = view.frustum();
    for &i in touched {
        if retired.contains(&i) {
            continue;
        }
        let Some(instance) = scene.instances.get(i as usize) else { continue };
        if instance.tags == DrawableTags(0) || instance.tags.intersects(DrawableTags::RIG) {
            continue;
        }
        let Some(sphere) = instance_sphere(scene, i) else { continue };
        let sky = instance.tags.intersects(DrawableTags::SKY);
        if !sky && sphere_test(&frustum, &sphere) == SphereTest::Outside {
            continue;
        }
        if !all_clusters
            && !sky
            && let Some(clusters) = clusters
            && !clusters.get(&i).is_some_and(|listed| listed.iter().any(|c| reached.contains(c)))
        {
            continue;
        }
        let alpha = instance.fade.drawn(view, &sphere);
        if alpha > 0.0 {
            visible.visible.instances.push((i, alpha));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use blam_sim::objects::object_placement::ObjectType;
    use blam_sim::scenario::scenario::{ParentRef, PlacementSource};
    use blam_sim::geometry::geometry_definitions::MeshOwner;
    use blam_tags_definitions::runtime::TagReference;
    use blam_tags::render_model::GeometryPartType;

    use crate::render::render_structure::{aim_at_bounds, test_triangle, vertex_bytes};
    use blam_tags::math::real_math::Aabb;
    use blam_sim::visibility::visibility_collection::FadeRange;
    use crate::render::render_instance::Instance;
    use crate::render::render_instance::InstanceLighting;
    use crate::render::render_mesh::MeshDesc;
    use crate::render::render_mesh::MeshEntry;
    use crate::render::render_mesh::MeshId;
    use crate::rasterizer::rasterizer_vertex_definitions::VertexLayout;
    use crate::render::render_visibility::VisibleSet;

    fn placement(kind: ObjectType, block_index: u32, at: [f32; 3]) -> Placement {
        Placement {
            kind,
            definition: Some(TagReference { group: Some(u32::from_be_bytes(*b"scen")), path: "a".to_owned() }),
            name: None,
            position: RealPoint3d { x: at[0], y: at[1], z: at[2] },
            rotation: Default::default(),
            scale: 1.0,
            flags: Default::default(),
            stored_can_attach: Default::default(),
            manual_bsps: Default::default(),
            origin_bsp: None,
            unique_id: 0,
            source: PlacementSource::Scenario,
            editor_folder: None,
            parent: None,
            variant: None,
            change_colors: None,
            device: None,
            multiplayer: None,
            id_source: None,
            bsp_policy: Default::default(),
            block_index,
            bounds: None,
        }
    }

    fn mesh() -> MeshEntry {
        let mesh = test_triangle(MeshOwner::Cluster(0), 0, 0.0, GeometryPartType::OpaqueNonShadowing);
        let bounds = Aabb::from_points(mesh.vertices.iter().map(|v| [v.position.x, v.position.y, v.position.z]));
        MeshEntry {
            desc: MeshDesc {
                layout: VertexLayout::plain(),
                vertices: Arc::from(vertex_bytes(&mesh)),
                indices: Arc::from(mesh.indices.as_slice()),
                parts: Vec::new(),
                streams: Vec::new(),
                bounds,
            },
        }
    }

    fn instance(transform: [f32; 12], pick: PickId) -> Instance {
        Instance {
            mesh: MeshId(0),
            transform,
            lighting: InstanceLighting::None,
            cubemap: None,
            fade: FadeRange::default(),
            cluster: None,
            tags: DrawableTags::OBJECT,
            pick,
        }
    }

    /// Three placements: A (two instances: its root at its placement and an
    /// attachment one unit up), B, and C parented to A by name; each its
    /// own object pick.
    struct Fixture {
        scene: Scene,
        placements: Vec<Placement>,
        created: Vec<CreatedObject>,
        by_placement: Vec<Option<u32>>,
        index: PlacementIndex,
    }

    fn fixture() -> Fixture {
        let game = GameId::Halo3;
        let mut a = placement(ObjectType::Scenery, 0, [10.0, 0.0, 0.0]);
        a.name = Some(0);
        let b = placement(ObjectType::Scenery, 1, [-10.0, 5.0, 0.0]);
        let mut c = placement(ObjectType::Scenery, 2, [0.0, 0.0, 0.0]);
        c.parent = Some(ParentRef { name: 0, ..Default::default() });
        let placements = vec![a, b, c];
        let t = |p: &Placement| placement_transform_of(game, p);
        let up = compose(&t(&placements[0]), &blam_tags::math::matrix_math::translation([0.0, 0.0, 1.0]));
        let child = compose(&t(&placements[0]), &blam_tags::math::matrix_math::translation([2.0, 0.0, 0.0]));
        let scene = Scene {
            meshes: vec![mesh()],
            instances: vec![
                instance(t(&placements[0]), PickId::object(0)),
                instance(t(&placements[1]), PickId::object(1)),
                instance(up, PickId::object(0)),
                instance(child, PickId::object(2)),
            ],
            ..Default::default()
        };
        let created: Vec<CreatedObject> = (0..3).map(|p| CreatedObject { placement: p, bsps: Default::default(), device_position: None }).collect();
        let by_placement = vec![Some(0), Some(1), Some(2)];
        let index = PlacementIndex::from_parts(&created, &placements, &by_placement, &scene);
        Fixture { scene, placements, created, by_placement, index }
    }

    fn input<'a>(f: &'a Fixture, locate: &'a dyn Fn([f32; 3]) -> Option<ClusterReference>, reach: &'a dyn Fn(ClusterReference, [f32; 3], f32, usize) -> Vec<ClusterReference>) -> PatchInput<'a> {
        PatchInput {
            game: GameId::Halo3,
            base: &f.scene,
            created: &f.created,
            edited_created: &f.created,
            placements: &f.placements,
            by_placement: &f.by_placement,
            index: &f.index,
            locate,
            reach,
        }
    }

    fn nowhere(_: [f32; 3]) -> Option<ClusterReference> {
        None
    }

    fn no_reach(_: ClusterReference, _: [f32; 3], _: f32, _: usize) -> Vec<ClusterReference> {
        Vec::new()
    }

    fn near(a: &[f32; 12], b: &[f32; 12]) -> bool {
        a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-4)
    }

    fn moved_a(f: &Fixture) -> Placement {
        let mut a = f.placements[0].clone();
        a.position.x += 2.0;
        a.rotation.yaw = 0.5;
        a
    }

    fn sc130_smoke_fixture() -> Option<(Arc<LoadedLevel>, u32, u32)> {
        use crate::main::main_game::{LevelRequest, load_level_cancellable};
        use blam_sim::objects::object_placement::CreationOptions;
        use blam_sim::scenario::scenario_zone_sets::BspSelection;

        let game = GameId::Halo3Odst;
        let tags_root = blam_tags::test_kits::game_kit_tags(game)?;
        let loaded = load_level_cancellable(LevelRequest {
            tags_root,
            kit_root: None,
            game,
            definitions_root: blam_tags::test_kits::definitions_root(),
            scenario: r"levels\atlas\sc130\sc130".into(),
            document: None,
            selection: Some(BspSelection::ZoneSet(0)),
            host: crate::host::test_host(),
        }, &CreationOptions::default(), &std::sync::atomic::AtomicBool::new(false)).expect("compose sc130");
        let placement = |row| loaded.level.objects.iter().find(|object| {
            let p = &loaded.level.scenario.placements[object.placement as usize];
            p.kind == ObjectType::EffectScenery && p.block_index == row
                && p.definition.as_ref().is_some_and(|tag| tag.path.ends_with("ground_smoke"))
        }).expect("created ground smoke").placement;
        let (smoke, neighbor) = (placement(2), placement(3));
        Some((loaded, smoke, neighbor))
    }

    #[test]
    fn odst_refresh_retires_the_sc130_smoke_particle_draws() {
        use blam_sim::objects::object_placement::CreationOptions;
        use blam_sim::scenario::scenario_edit_sync::{plan_sync, read_document_model};

        let Some((loaded, smoke, neighbor)) = sc130_smoke_fixture() else { return };
        let effects = loaded.scene.halo3.as_ref().unwrap().frame.effects.as_ref().unwrap();
        let draws = &effects.placement_particles[&smoke];
        let other_draws = &effects.placement_particles[&neighbor];
        assert!(!draws.is_empty() && !other_draws.is_empty());
        assert!(draws.iter().all(|&i| loaded.scene.scene.instances[i as usize].pick == PickId::NONE));

        let mut document = read_document_model(&loaded.source.tags(), &loaded.level.scenario.path).expect("read sc130 document");
        document.placements[smoke as usize].position = RealPoint3d { x: 100_000.0, y: 100_000.0, z: 100_000.0 };
        let plan = plan_sync(&loaded.level, &document, &CreationOptions::default());
        assert!(plan.reload.is_none(), "{:?}", plan.reload);
        assert!(plan.changes.iter().any(|edit| edit.placement == smoke && edit.kind == PatchKind::Retire));
        let index = PlacementIndex::build(&loaded.level, &loaded.scene);
        let by_placement = object_placements(&loaded.level, &loaded.scene);
        let patched = patch_level(&loaded, &index, &by_placement, &plan.changes, &plan.created, None).expect("patch the composed scene");
        let mut visible = VisibleLevel::default();
        visible.visible.instances = effects.drawn(None);
        assert!(draws.iter().all(|i| visible.visible.instances.contains(&(*i, 1.0))));
        let view = crate::render::render_structure::starting_camera(&loaded.scene.scene).view([640, 360]);
        fix_visible(&patched.scene, &mut visible, &view, &patched.touched, &patched.retired, Some(&patched.clusters), true);
        assert!(draws.iter().all(|i| patched.retired.contains(i)
            && patched.scene.instances[*i as usize].tags == DrawableTags(0)
            && !visible.visible.instances.contains(&(*i, 1.0))));
        assert!(other_draws.iter().all(|i| visible.visible.instances.contains(&(*i, 1.0))
            && patched.scene.instances[*i as usize].tags.intersects(DrawableTags::PARTICLES)));
        assert!(draws.iter().all(|&i| loaded.scene.scene.instances[i as usize].tags.intersects(DrawableTags::PARTICLES)),
            "the unedited scene can still draw its particles");
    }

    #[test]
    fn odst_sc130_smoke_reload_recomposes_moved_effects_without_reviving_retired_ones() {
        use crate::main::main_game::{LevelRequest, load_level_through_refresh};
        use blam_sim::objects::object_placement::CreationOptions;
        use blam_sim::scenario::scenario_edit::{EditTag, address_of, placement_paths, role_of};
        use blam_sim::scenario::scenario_edit_sync::{OdstPlacementRefresh, plan_sync, read_document_model};
        use blam_sim::scenario::scenario_zone_state::level_load;
        use blam_tags::TagFieldData;

        let Some((loaded, smoke, neighbor)) = sc130_smoke_fixture() else { return };
        let scenario = &loaded.level.scenario;
        let address = address_of(&scenario.placements[smoke as usize], &scenario.merges).expect("smoke resource address");
        let EditTag::Merged { group, path } = &address.tag else { panic!("stock smoke is merged from a resource") };
        let role = role_of(&address.tag).expect("effect scenery resource role");
        let index = PlacementIndex::build(&loaded.level, &loaded.scene);
        let by_placement = object_placements(&loaded.level, &loaded.scene);
        let options = CreationOptions::default();
        let inside = scenario.placements[neighbor as usize].position;
        let outside = RealPoint3d { x: 100_000.0, y: 100_000.0, z: 100_000.0 };
        let neighbor_address = address_of(&scenario.placements[neighbor as usize], &scenario.merges).expect("neighbor resource address");
        assert_eq!(neighbor_address.tag, address.tag);
        for (position, kind, move_neighbor) in [
            (inside, PatchKind::Transform, false),
            (outside, PatchKind::Retire, false),
            (outside, PatchKind::Retire, true),
        ] {
            let provider = loaded.source.tags();
            let mut resource = provider.read_tag(group, path).expect("read the merged resource");
            let paths = placement_paths(resource.root().definition(), scenario.game, address.kind, role).expect("effect scenery paths");
            resource.root_mut().field_path_mut(&paths.field_path(address.index, paths.position)).expect("smoke position field")
                .set(TagFieldData::RealPoint3d(position)).expect("edit the resource in memory");
            if move_neighbor {
                resource.root_mut().field_path_mut(&paths.field_path(neighbor_address.index, paths.position)).expect("neighbor position field")
                    .set(TagFieldData::RealPoint3d(scenario.placements[smoke as usize].position)).expect("move the neighboring smoke inside the BSP");
            }
            let provider = provider.with_document(group, path, resource);
            let document = read_document_model(&provider, &scenario.path).expect("read edited sc130 document");
            assert_eq!(document.placements[smoke as usize].position, position);
            let plan = plan_sync(&loaded.level, &document, &options);
            assert!(plan.reload.is_none(), "{:?}", plan.reload);
            let mut expected_changes = vec![(smoke, kind)];
            if move_neighbor {
                expected_changes.push((neighbor, PatchKind::Transform));
            }
            let mut changes: Vec<_> = plan.changes.iter().map(|change| (change.placement, change.kind)).collect();
            changes.sort_by_key(|(p, _)| *p);
            expected_changes.sort_by_key(|(p, _)| *p);
            assert_eq!(changes, expected_changes);

            let patched = patch_level(&loaded, &index, &by_placement, &plan.changes, &plan.created, None);
            let ordinary = level_load(&provider, &scenario.path, loaded.selection, &options).expect("initial-load control");
            if kind == PatchKind::Transform {
                assert!(matches!(patched, Err(ref why) if why.contains("effects recomposed at the new pose")));
                assert_eq!(ordinary.objects, plan.created);
            } else {
                assert_eq!(patched.is_ok(), !move_neighbor, "retirement alone can patch; the combined move needs a reload");
                assert_ne!(ordinary.objects, plan.created);
                assert!(ordinary.objects.iter().any(|o| o.placement == smoke), "the startup rules alone would bring back retired smoke");
            }
            let refresh = OdstPlacementRefresh::capture(&loaded.level, None).expect("ODST placement snapshot");
            let request = LevelRequest {
                tags_root: loaded.source.tags_root.clone(), kit_root: loaded.source.kit_root.clone(),
                game: scenario.game, definitions_root: loaded.source.definitions_root.clone(),
                scenario: scenario.path.clone(), selection: loaded.selection,
                document: None, host: loaded.source.host.clone(),
            };
            let updated = load_level_through_refresh(request, &options, &std::sync::atomic::AtomicBool::new(false), provider, true, Some(&refresh))
                .expect("editor refresh and scene composition");
            assert_eq!(updated.level.objects, plan.created, "assembly uses precisely the edit result");
            let particles = &updated.scene.halo3.as_ref().unwrap().frame.effects.as_ref().unwrap().placement_particles;
            assert_eq!(particles.contains_key(&smoke), kind == PatchKind::Transform);
            assert!(!particles[&neighbor].is_empty());
            let moved = if move_neighbor { neighbor } else { smoke };
            assert_eq!(updated.level.scenario.placements[moved as usize].position, document.placements[moved as usize].position);
        }
    }

    #[test]
    fn odst_retirement_refuses_to_leave_frame_owned_effects_in_the_scene() {
        let f = fixture();
        let mut input = input(&f, &nowhere, &no_reach);
        input.game = GameId::Halo3Odst;
        let frame = Halo3Frame { placement_frame_effects: HashSet::from([0]), ..Default::default() };
        let retire_a = PlacedChange { placement: 0, document: f.placements[0].clone(), kind: PatchKind::Retire };
        assert!(matches!(patch_scene_with_effects(&input, &[retire_a], None, Some(&frame), None), Err(why) if why.contains("wired into the level frame")));
        let retire_b = PlacedChange { placement: 1, document: f.placements[1].clone(), kind: PatchKind::Retire };
        let patched = patch_scene_with_effects(&input, &[retire_b], None, Some(&frame), None).expect("unrelated retirement still patches");
        assert_eq!(patched.retired, [1]);
    }

    #[test]
    fn odst_retiring_a_parent_reloads_only_if_an_attachment_survives() {
        let mut f = fixture();
        // B is attached to C, which in turn is attached to A.
        f.placements[2].name = Some(1);
        f.placements[1].parent = Some(ParentRef { name: 1, ..Default::default() });
        f.index = PlacementIndex::from_parts(&f.created, &f.placements, &f.by_placement, &f.scene);
        let retire = [0, 2, 1].map(|placement| PlacedChange {
            placement,
            document: f.placements[placement as usize].clone(),
            kind: PatchKind::Retire,
        });
        for (count, survivor) in [(1, 2), (2, 1)] {
            let edited_created: Vec<_> = f.created.iter().copied()
                .filter(|object| !retire[..count].iter().any(|edit| edit.placement == object.placement))
                .collect();
            let input = PatchInput { game: GameId::Halo3Odst, edited_created: &edited_created, ..input(&f, &nowhere, &no_reach) };
            let expected = format!("{} needs its attachment recomposed after its parent retired", placement_label(&f.placements, survivor));
            assert!(matches!(patch_scene(&input, &retire[..count], None), Err(why) if why == expected));
        }

        let input = PatchInput { game: GameId::Halo3Odst, edited_created: &[], ..input(&f, &nowhere, &no_reach) };
        let patched = patch_scene(&input, &retire, None).expect("a wholly retired chain can patch");
        assert_eq!(patched.retired, [0, 1, 2, 3]);
    }

    #[test]
    fn odst_sc100_biped_replacement_excludes_preview_only_effects() {
        use crate::effects::effect_scenery::EffectSceneryLoader;
        use blam_sim::effects::effect_scenery::EffectScenery;
        use blam_sim::objects::object_definitions::ObjectTables;
        use blam_sim::objects::object_placement::CreationOptions;
        use blam_sim::scenario::scenario_zone_state::level_load;
        use blam_sim::tag_files::BackendTags;
        use blam_tags::tag_file_backends::TagSource;

        let game = GameId::Halo3Odst;
        let Some(tags_root) = blam_tags::test_kits::game_kit_tags(game) else { return };
        let definitions_root = blam_tags::test_kits::definitions_root();
        let tags = BackendTags::kit_folder(game, &tags_root, &definitions_root);
        let level = level_load(&tags, r"levels\atlas\sc100\sc100", None, &CreationOptions::default()).expect("load sc100");
        let (object, mut replacement) = level.objects.iter().enumerate().find_map(|(object, row)| {
            let p = &level.scenario.placements[row.placement as usize];
            (p.kind == ObjectType::Biped && p.block_index == 24).then(|| (object, p.clone()))
        }).expect("the live Elite in sc100's biped block");
        let old = replacement.definition.as_ref().expect("Elite definition");
        assert!(old.path.ends_with(r"\elite\elite"));

        // The strict editor gate retypes this row to the first palette entry.
        let brute = TagReference { group: old.group, path: r"objects\characters\brute\brute".into() };
        replacement.definition = Some(brute.clone());
        let host = crate::host::test_host();
        let source = TagSource::LooseFolder { root: tags_root, game: Some(game), definitions_root };
        let mut preview = EffectSceneryLoader::new(&host, &source, game);
        let preview = EffectScenery::definition(&mut preview, &crate::host::RenderObjects(&host), &brute.path, "biped").expect("Brute object preview");
        assert!(!preview.systems.is_empty(), "the raw object preview includes particle systems");
        let mut effects = EffectSceneryLoader::new(&host, &source, game).with_objects(HALO3_EFFECT_OBJECTS);
        assert_eq!(effects.placement_has_level_effects(&level, &replacement, Some(object)), Some(false));
        assert_eq!(replacement_has_rig_effects(&tags, &mut ObjectTables::default(), &brute, ""), Some(false));
    }

    #[test]
    fn odst_sc100_submitted_scenery_light_requires_recomposition() {
        use crate::main::main_game::{LevelRequest, load_level_cancellable};
        use blam_sim::camera::flying_camera::FlyingCamera;
        use blam_sim::objects::object_placement::CreationOptions;
        use blam_sim::render::render_lights::LightCaps;

        let game = GameId::Halo3Odst;
        let Some(tags_root) = blam_tags::test_kits::game_kit_tags(game) else { return };
        let loaded = load_level_cancellable(LevelRequest {
            tags_root,
            kit_root: None,
            game,
            definitions_root: blam_tags::test_kits::definitions_root(),
            scenario: r"levels\atlas\sc100\sc100".into(),
            document: None,
            selection: None,
            host: crate::host::test_host(),
        }, &CreationOptions::default(), &std::sync::atomic::AtomicBool::new(false)).expect("compose sc100/set_060");
        let level = &loaded.level;
        let halo3 = loaded.scene.halo3.as_ref().unwrap();
        let rig = halo3.rig.as_ref().unwrap();
        let placements = &level.scenario.placements;
        let (lit, light_index) = rig.lights.lights.iter().enumerate().find_map(|(light_index, light)| {
            let LightSource::Object { object, attachment } = light.source else { return None };
            let definition = rig.objects.definition_of(object as usize)?;
            if !definition.tag.path.ends_with(r"\interior_ceiling_light_square_flicker")
                || definition.attachments[attachment as usize].kind.group != Some(u32::from_be_bytes(*b"ligh"))
            {
                return None;
            }
            let row = rig.objects.objects[object as usize].placement;
            let p = placements.get(row as usize)?;
            if p.kind != ObjectType::Scenery || halo3.frame.placement_frame_effects.contains(&row)
                || halo3.frame.effects.as_ref().is_some_and(|effects| effects.placement_particles.contains_key(&row))
            {
                return None;
            }

            let [x, y, z] = light.sphere().center;
            let camera = FlyingCamera { position: RealPoint3d { x: x - 0.5, y, z }, ..Default::default() };
            let view = camera.view([640, 360]);
            let submitted = (0..60).any(|tick| {
                let lights = rig.lights.for_view(&view, &LightCaps { time: tick as f32 / 30.0, ..Default::default() });
                lights.simple.iter().any(|light| light.light as usize == light_index)
                    || (rig.rig.light_volumes.contains_key(&(light_index as u32))
                        && lights.expensive.iter().any(|light| light.light as usize == light_index))
            });
            submitted.then_some((row, light_index))
        }).expect("stock sc100 ceiling scenery submits a direct light without any tracked effects");
        let index = PlacementIndex::build(level, &loaded.scene);
        let by_placement = object_placements(level, &loaded.scene);
        let children = children_of(placements);
        let unlit = rig.objects.objects.iter().enumerate().find_map(|(object, row)| {
            let placement = placements.get(row.placement as usize)?;
            let definition = rig.objects.definition_of(object)?;
            (placement.kind == ObjectType::Scenery && placement.parent.is_none() && !children.contains_key(&row.placement)
                && definition.attachments.is_empty() && definition.tag != *placements[lit as usize].definition.as_ref().unwrap()
                && definition.variant_children(&row.variant).is_empty()).then_some(row.placement)
        }).expect("an ordinary effect-free scenery control");
        let edit = |placement, kind, definition| {
            let mut document = placements[placement as usize].clone();
            document.position.x += 1.0;
            document.definition = definition;
            PlacedChange { placement, kind, document }
        };
        let patch = |change: PlacedChange| {
            let created: Vec<_> = level.objects.iter().copied()
                .filter(|object| change.kind != PatchKind::Retire || change.placement != object.placement)
                .collect();
            patch_level(&loaded, &index, &by_placement, &[change], &created, Some(&mut OneMesh))
        };
        let lit_definition = placements[lit as usize].definition.clone();
        let unlit_definition = placements[unlit as usize].definition.clone();
        for (kind, definition) in [
            (PatchKind::Transform, lit_definition.clone()),
            (PatchKind::Rebuild, unlit_definition.clone()),
            (PatchKind::Retire, lit_definition.clone()),
        ] {
            assert!(matches!(patch(edit(lit, kind, definition)), Err(why) if why.contains("needs its lights or flares recomposed")), "{kind:?} of submitted light {light_index}");
        }
        assert!(matches!(patch(edit(unlit, PatchKind::Rebuild, lit_definition)), Err(why) if why.contains("needs its replacement lights or flares recomposed")));
        for kind in [PatchKind::Transform, PatchKind::Rebuild, PatchKind::Retire] {
            assert!(patch(edit(unlit, kind, unlit_definition.clone())).is_ok(), "{kind:?} of effect-free scenery");
        }
    }

    /// Moving A moves both its instances (its root to A's new placement
    /// matrix) and C, attached to it, by the same move; B is untouched, bit
    /// for bit (the control). With no change the scene is the loaded one.
    #[test]
    fn a_move_patches_its_instances_and_its_children_only() {
        let f = fixture();
        let moved = moved_a(&f);
        let change = PlacedChange { placement: 0, document: moved.clone(), kind: PatchKind::Transform };
        let patched = patch_scene(&input(&f, &nowhere, &no_reach), &[change], None).expect("a transform needs no builder");
        let delta = placement_delta(GameId::Halo3, &f.placements[0], &moved);
        assert!(near(&patched.scene.instances[0].transform, &placement_transform_of(GameId::Halo3, &moved)), "the root sits at the new placement");
        assert!(near(&patched.scene.instances[2].transform, &compose(&delta, &f.scene.instances[2].transform)));
        assert!(near(&patched.scene.instances[3].transform, &compose(&delta, &f.scene.instances[3].transform)), "the child follows");
        assert_eq!(patched.scene.instances[1].transform, f.scene.instances[1].transform, "B unchanged");
        assert_eq!(patched.touched, vec![0, 2, 3]);
        assert!(patched.retired.is_empty());
        assert_eq!(patched.index.position_of(&SubjectRef::of_placement(&moved)), Some(moved.position.to_array()));
        let unchanged = patch_scene(&input(&f, &nowhere, &no_reach), &[], None).expect("nothing to do");
        for (a, b) in unchanged.scene.instances.iter().zip(&f.scene.instances) {
            assert_eq!(a.transform, b.transform);
        }
        assert!(unchanged.touched.is_empty());
    }

    /// A child that changed together with its parent is refused (a reload
    /// places it), as is a rebuild of a parent; a lone child's move is a
    /// patch.
    #[test]
    fn a_child_that_changed_with_its_parent_is_refused() {
        let f = fixture();
        let mut c = f.placements[2].clone();
        c.position.z = 3.0;
        let both = [
            PlacedChange { placement: 0, document: moved_a(&f), kind: PatchKind::Transform },
            PlacedChange { placement: 2, document: c, kind: PatchKind::Transform },
        ];
        let refused = patch_scene(&input(&f, &nowhere, &no_reach), &both, None).err().expect("refused");
        assert!(refused.contains("attached"), "{refused}");
        let alone = patch_scene(&input(&f, &nowhere, &no_reach), &both[1..], None).expect("a child alone moves");
        assert_eq!(alone.touched, vec![3]);
        let mut retyped = f.placements[0].clone();
        retyped.definition = Some(TagReference { group: Some(u32::from_be_bytes(*b"scen")), path: "b".to_owned() });
        let rebuild = [PlacedChange { placement: 0, document: retyped, kind: PatchKind::Rebuild }];
        assert!(patch_scene(&input(&f, &nowhere, &no_reach), &rebuild, None).is_err());
    }

    /// A builder that builds one instance of a new mesh.
    struct OneMesh;

    impl ObjectBuilder for OneMesh {
        fn build(&mut self, request: &ObjectBuildRequest<'_>) -> Result<SceneParts, String> {
            Ok(SceneParts {
                meshes: vec![mesh()],
                materials: Vec::new(),
                instances: vec![instance(placement_transform_of(GameId::Halo3, request.placement), request.pick)],
            })
        }
    }

    /// A rebuild without a builder is refused; with one, B's instance is
    /// retired in place and the new one appended with B's pick, the placement
    /// index naming it; A is untouched (the control).
    #[test]
    fn a_rebuild_replaces_the_objects_instances_through_the_builder() {
        let f = fixture();
        let mut retyped = f.placements[1].clone();
        retyped.definition = Some(TagReference { group: Some(u32::from_be_bytes(*b"scen")), path: "b".to_owned() });
        let change = [PlacedChange { placement: 1, document: retyped.clone(), kind: PatchKind::Rebuild }];
        let refused = patch_scene(&input(&f, &nowhere, &no_reach), &change, None).err().expect("no builder");
        assert!(refused.contains("builder"), "{refused}");
        let patched = patch_scene(&input(&f, &nowhere, &no_reach), &change, Some(&mut OneMesh)).expect("built");
        assert_eq!(patched.retired, vec![1]);
        assert_eq!(patched.scene.instances[1].tags, DrawableTags(0));
        assert_eq!(patched.touched, vec![4]);
        assert_eq!(patched.scene.instances[4].pick, PickId::object(1));
        assert_eq!(patched.scene.instances[4].mesh, MeshId(1), "a new mesh");
        let subject = SubjectRef::of_placement(&retyped);
        assert!(patched.index.instances_of(&subject).contains(&4));
        assert_eq!(patched.scene.instances[0].transform, f.scene.instances[0].transform);
        assert_eq!(patched.placements[1].definition, retyped.definition);
    }

    /// The fix-up drops retired and moved instances, then takes a moved one
    /// back when a cluster it is listed in was reached, and not when none
    /// was (the control); a walk that started nowhere adds nothing.
    #[test]
    fn the_visible_set_takes_moved_instances_by_their_clusters() {
        let f = fixture();
        let view = aim_at_bounds(&Aabb { min: [-20.0; 3], max: [20.0; 3] }).view([320, 200]);
        let walked = || VisibleLevel {
            visible: VisibleSet { instances: vec![(0, 1.0), (1, 1.0), (2, 1.0)], objects: Vec::new() },
            clusters: vec![ClusterReference { bsp: 0, cluster: 5 }],
            start: Some(ClusterReference { bsp: 0, cluster: 5 }),
            overflowed: false,
        };
        let listed = |cluster: u16| HashMap::from([(0u32, vec![(0u8, cluster)]), (2, vec![(0, cluster)])]);
        let mut seen = walked();
        fix_visible(&f.scene, &mut seen, &view, &[0, 2], &[1], Some(&listed(5)), false);
        let mut drawn: Vec<u32> = seen.visible.instances.iter().map(|&(i, _)| i).collect();
        drawn.sort_unstable();
        assert_eq!(drawn, vec![0, 2], "moved back in, retired out");
        let mut elsewhere = walked();
        fix_visible(&f.scene, &mut elsewhere, &view, &[0, 2], &[], Some(&listed(9)), false);
        assert_eq!(elsewhere.visible.instances, vec![(1, 1.0)], "listed only in a cluster the walk did not reach");
        let mut every = walked();
        fix_visible(&f.scene, &mut every, &view, &[0, 2], &[], Some(&listed(9)), true);
        assert_eq!(every.visible.instances.len(), 3, "every cluster drawn: the frustum decides");
        let mut outside = VisibleLevel { start: None, ..walked() };
        fix_visible(&f.scene, &mut outside, &view, &[0, 2], &[], Some(&listed(5)), false);
        assert_eq!(outside.visible.instances, vec![(1, 1.0)]);
    }

    /// The partition rule: one object's instances share the clusters their
    /// merged sphere reaches; an object in no cluster is listed nowhere.
    #[test]
    fn moved_instances_are_listed_in_the_clusters_they_reach() {
        let mut f = fixture();
        let start = ClusterReference { bsp: 0, cluster: 3 };
        let locate = |p: [f32; 3]| (p[0] > 0.0).then_some(start);
        let reach = |s: ClusterReference, _: [f32; 3], _: f32, _: usize| vec![s, ClusterReference { bsp: 0, cluster: 4 }];
        let listed = touched_clusters(&mut f.scene, &[0, 1, 2], ObjectLocationRetry::SoftSurfaceSink, &locate, &reach);
        assert_eq!(listed.get(&0), Some(&vec![(0, 3), (0, 4)]));
        assert_eq!(listed.get(&2), listed.get(&0), "A's two instances are one object");
        assert_eq!(listed.get(&1), None, "B (x < 0) is in no cluster");
    }

    /// A drag's override moves its subject and the child attached to it on
    /// a copy; no override moves nothing.
    #[test]
    fn a_drag_override_moves_a_copy() {
        let f = fixture();
        let subject = SubjectRef::of_placement(&f.placements[0]);
        let mut pose = PlacementPose::of(&f.placements[0]);
        pose.position[2] += 4.0;
        let (scene, touched) = override_scene(GameId::Halo3, &f.scene, &f.index, &f.placements, &HashMap::from([(subject, pose)]));
        assert_eq!(touched, vec![0, 2, 3]);
        assert!((scene.instances[0].transform[11] - 4.0).abs() < 1e-5);
        assert!((scene.instances[3].transform[11] - f.scene.instances[3].transform[11] - 4.0).abs() < 1e-5);
        assert_eq!(scene.instances[1].transform, f.scene.instances[1].transform);
        let (_, none) = override_scene(GameId::Halo3, &f.scene, &f.index, &f.placements, &HashMap::new());
        assert!(none.is_empty());
    }
}
