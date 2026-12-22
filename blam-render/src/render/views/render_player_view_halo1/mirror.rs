//! The mirror's reflected window and shared render stages.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, PoisonError, RwLock};

use blam_sim::camera::flying_camera::FLYING_CAMERA_NEAR;
use blam_sim::render::render_view::View;
use blam_sim::visibility::hidden_objects::HiddenObjects;
use blam_sim::visibility::visibility_collection::PortalGraph;
use blam_sim::visibility::visibility_portal_traversal_halo1::{mirrored_visibility, visible_mirror};
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use blam_tags::math::real_math::Aabb;
use blam_tags::math::real_math::BoundingSphere;
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::structures::cluster_partitions::{engine_point, structure_clusters_in_sphere};
use crate::render::render_picking::Picked;

use crate::rasterizer::rasterizer_states::TargetSetId;
use crate::render::render::pipeline_key;
use crate::render::render_instance::DrawableTags;
use crate::render::render_mesh::PartKind;
use crate::render::render_scene::Scene;
use crate::render::render_stages::{DrawOrder, StageDesc, StageKind, StageView, TargetRef};
use crate::render::render_structure_halo1::{MIRROR_COLOR, MIRROR_DEPTH, ce_level_frame, structure_layout};
use crate::render::render_visibility::{CeVisibility, VisibleSet, WorldClipVolume, instance_sphere};
use crate::render::render_visibility_publish::SceneEdits;
use crate::render_methods::render_method_submit::VertexKind;

use super::{CeLevelView, CeViewValues, WindowVisibility, mirror_view, mirror_clip_plane};

pub(super) struct Reflection {
    pub(super) view: View,
    pub(super) visibility: WindowVisibility,
}

impl Reflection {
    pub(super) fn find(level_view: &CeLevelView, graph: &PortalGraph, values: CeViewValues) -> Option<Self> {
        let camera = values.cluster?;
        let bsp = level_view.assembly.bsp(camera.bsp)?;
        let (start, mirror) = visible_mirror(&bsp.clusters, graph, camera, &values.view, FLYING_CAMERA_NEAR)?;
        let view = mirror_view(&values.view, mirror.plane);
        let near = mirror_clip_plane(&values.view, mirror.plane).map(|v| -v);
        let z_far = level_view.fog(&values.view).z_far;
        let region = mirrored_visibility(graph, start, &view, near, z_far, level_view.visible_sky().is_some());
        let visibility = WindowVisibility::new(level_view, region);
        Some(Self { view, visibility })
    }
}

#[derive(Default)]
pub(super) struct MirrorStructure {
    /// Index aligned with the BSP instance prefix; `None` always draws.
    bounds: Vec<Option<Aabb>>,
    receivers: Vec<u32>,
    no_receiver: AtomicBool,
    object_of: HashMap<u32, u32>,
    objects: HashMap<ClusterReference, Vec<(u32, BoundingSphere)>>,
    decal_clusters: HashMap<u32, ClusterReference>,
    /// The objects kept out of the view.
    hidden: HiddenObjects,
    edits: RwLock<MirrorEdits>,
}

/// The objects live edits moved or rebuilt, which the lists above still
/// hold as loaded.
#[derive(Default)]
struct MirrorEdits {
    /// Each edited instance now, with its object.
    object_of: HashMap<u32, u32>,
    objects: HashSet<u32>,
    retired: HashSet<u32>,
    /// The edited objects by the clusters listing them, and those not
    /// located yet (a drag's), which any rendered cluster may show.
    located: HashMap<ClusterReference, Vec<(u32, BoundingSphere)>>,
    unlocated: Vec<(u32, BoundingSphere)>,
}

impl MirrorEdits {
    fn new(scene: &Scene, edits: &SceneEdits) -> Self {
        let mut out = Self { retired: edits.retired.iter().copied().collect(), ..Self::default() };
        for &index in &edits.touched {
            let Some(instance) = scene.instances.get(index as usize) else { continue };
            let (Picked::Object(object), Some(sphere)) = (instance.pick.decode(), instance_sphere(scene, index)) else { continue };
            if !instance.tags.intersects(DrawableTags::OBJECT) {
                continue;
            }
            out.object_of.insert(index, object);
            out.objects.insert(object);
            match edits.clusters.get(&index) {
                Some(clusters) => {
                    for &(bsp, cluster) in clusters {
                        out.located.entry(ClusterReference { bsp, cluster }).or_default().push((object, sphere));
                    }
                }
                None => out.unlocated.push((object, sphere)),
            }
        }
        out
    }
}

impl MirrorStructure {
    pub(super) fn new(scene: &Scene, structure_instances: u32) -> Self {
        // These are the world-space opaque BSP meshes from `ce_cluster_group`.
        // The editor changes placed objects; BSP mesh changes rebuild the
        // level. The prefix excludes scenery, sky, and runtime effects.
        let layout = structure_layout().id();
        let mut bounds: Vec<_> = scene.instances.iter().take(structure_instances as usize).enumerate().map(|(index, instance)| {
            let mesh = &scene.meshes.get(instance.mesh.0 as usize)?.desc;
            let bounds = mesh.bounds;
            (instance.tags == DrawableTags::STRUCTURE
                && instance.transform == IDENTITY_TRANSFORM
                && !scene.moving.contains_key(&(index as u32))
                && mesh.layout_id() == layout
                && mesh.parts.iter().all(|part| part.kind == PartKind::Opaque)
                && !bounds.is_empty()
                && bounds.min.into_iter().chain(bounds.max).all(f32::is_finite))
                .then_some(bounds)
        }).collect();

        // State sorting ranks pipelines by first appearance. Keep that
        // first instance for each opaque structure pass so culling can't
        // reorder the surviving draws (e.g. at coincident depths).
        for stage in ce_level_frame([0.0; 3]).stages.into_iter().filter(|stage| {
            stage.order == DrawOrder::StateSorted
                && stage.select.tags == DrawableTags::STRUCTURE
                && stage.select.pass.admits(PartKind::Opaque)
        }) {
            let mut first = HashSet::new();
            for (instance, bounds) in scene.instances.iter().zip(&mut bounds) {
                if instance.tags != DrawableTags::STRUCTURE {
                    continue;
                }
                let Some(mesh) = scene.meshes.get(instance.mesh.0 as usize).map(|mesh| &mesh.desc) else { continue };
                let layout = mesh.layout_id();
                for part in mesh.parts.iter().filter(|part| stage.select.pass.admits(part.kind)) {
                    let Some(pass) = scene.materials.get(part.material.0 as usize).and_then(|material| material.passes.pass(stage.entry, VertexKind::World)) else { continue };
                    // All draws in this stage share the same targets.
                    if pass.layout == layout && first.insert(pipeline_key(&pass, TargetSetId(0), stage.state_override.as_ref())) {
                        *bounds = None;
                    }
                }
            }
        }
        // The main camera must draw at least one material that can read
        // the mirror. The mirrored camera can still see different clusters.
        use crate::render::render_structure_halo1::{MIRROR, MIRROR_GLASS};
        let receivers = scene.instances.iter().enumerate().filter_map(|(i, instance)| {
            if !instance.tags.intersects(DrawableTags::STRUCTURE) {
                return None;
            }
            let mesh = &scene.meshes.get(instance.mesh.0 as usize)?.desc;
            let vertex = crate::render::render::vertex_kind(instance.tags);
            mesh.parts.iter().any(|part| {
                scene.materials.get(part.material.0 as usize).is_some_and(|m| {
                    [MIRROR, MIRROR_GLASS].into_iter().any(|entry| m.passes.pass(entry, vertex).is_some())
                })
            }).then_some(i as u32)
        }).collect();
        let decal_clusters = scene.instances.iter().enumerate().filter_map(|(index, instance)| {
            let (bsp, cluster) = instance.cluster?;
            instance.tags.intersects(DrawableTags::DECAL).then_some((index as u32, ClusterReference { bsp, cluster }))
        }).collect();
        Self { bounds, receivers, decal_clusters, ..Self::default() }
    }

    pub(super) fn with_objects(mut self, level: &super::Level, scene: &Scene, objects: &super::CeLevelObjects) -> Self {
        use blam_sim::scenario::scenario_level_assembly_halo1::halo1_camera_cluster;
        self.hidden = objects.hidden.clone();
        let mut placed = HashSet::new();
        for index in objects.instances.clone() {
            let instance = &scene.instances[index as usize];
            let Picked::Object(object) = instance.pick.decode() else { continue };
            let Some(&(center, radius)) = objects.spheres.get(object as usize) else { continue };
            self.object_of.insert(index, object);
            if !placed.insert(object) { continue; }
            let t = instance.transform;
            let Some(seed) = halo1_camera_cluster(level, center).or_else(|| halo1_camera_cluster(level, [t[9], t[10], t[11]])) else { continue };
            for cluster in structure_clusters_in_sphere(&level.portals, seed, engine_point(center), radius, 64) {
                self.objects.entry(cluster).or_default().push((object, BoundingSphere { center, radius }));
            }
        }
        self
    }

    /// What `scene`, the scene drawn now, has that the loaded one had not.
    pub(super) fn set_edits(&self, scene: &Scene, edits: &SceneEdits) {
        *self.edits.write().unwrap_or_else(PoisonError::into_inner) = MirrorEdits::new(scene, edits);
    }

    /// The reflected window collects objects and decal batches from its
    /// rendered clusters, independently of the main window.
    pub(super) fn retain_window_instances(&self, visible: &mut VisibleSet, region: &CeVisibility) -> HashSet<u32> {
        let edits = self.edits.read().unwrap_or_else(PoisonError::into_inner);
        let hidden = self.hidden.current();
        let mut rendered = HashSet::new();
        for hit in &region.clusters {
            // The native list prepends each newly linked object, so an
            // edited one comes first.
            let edited = edits.unlocated.iter().chain(edits.located.get(&hit.cluster).into_iter().flatten());
            let loaded = self.objects.get(&hit.cluster).into_iter().flatten().rev().filter(|(object, _)| !edits.objects.contains(object));
            for (object, sphere) in edited.chain(loaded) {
                if rendered.len() == 512 { break; }
                if !hidden.contains(object) && hit.sphere_visible(sphere) {
                    rendered.insert(*object);
                }
            }
        }
        visible.instances.retain(|(i, _)| {
            edits.object_of.get(i).or_else(|| self.object_of.get(i)).is_none_or(|object| rendered.contains(object))
                // MCC render_window (0x827110) dispatches decals by rendered
                // cluster. They don't take the objects' sphere test.
                && self.decal_clusters.get(i).is_none_or(|&cluster| region.cluster(cluster).is_some())
        });
        rendered
    }

    pub(super) fn set_main_view(&self, visible: Option<&VisibleSet>) {
        let absent = visible.is_some_and(|v| self.receivers.is_empty() || !v.instances.iter().any(|(i, _)| self.receivers.binary_search(i).is_ok()));
        self.no_receiver.store(absent, Ordering::Relaxed);
    }

    pub(super) fn may_reflect(&self) -> bool {
        !self.no_receiver.load(Ordering::Relaxed)
    }

    pub(super) fn receivers(&self) -> &[u32] {
        &self.receivers
    }

    pub(super) fn visible(&self, view: &View, instance_count: u32, native_surfaces: bool) -> VisibleSet {
        // In the native path, the surface flags pick triangles across all
        // the cluster meshes, including surfaces shared by several clusters.
        let clip = (!native_surfaces).then(|| WorldClipVolume::new(view)).flatten();
        let edits = self.edits.read().unwrap_or_else(PoisonError::into_inner);
        let mut added: Vec<u32> = edits.object_of.keys().copied().filter(|&index| index >= instance_count).collect();
        added.sort_unstable();
        let instances = (0..instance_count).filter(|index| !edits.retired.contains(index)).filter(|&index| {
            let Some((clip, Some(bounds))) = clip.as_ref().zip(self.bounds.get(index as usize)) else { return true };
            !clip.excludes(bounds)
        }).chain(added).map(|index| (index, 1.0)).collect();
        VisibleSet { instances, objects: Vec::new() }
    }
}

pub(super) fn stages(stages: &[StageDesc], mirrored: View, visible: VisibleSet) -> Vec<StageDesc> {
    let shared = Arc::new(StageView { view: mirrored, visible: Some(visible), viewport: None });
    stages.iter().filter(|stage| !matches!(stage.kind, StageKind::Copy { .. }) && stage.name != "weather").map(|stage| {
        let mut copy = stage.clone();
        copy.name = "mirror view";
        // The shadow map and its blur stay in their own targets; only
        // their receiver stage draws from the mirrored camera.
        if !copy.targets.color.contains(&TargetRef::Ldr) && copy.targets.depth != Some(TargetRef::Depth) {
            return copy;
        }
        for target in &mut copy.targets.color {
            if *target == TargetRef::Ldr {
                *target = MIRROR_COLOR;
            }
        }
        if copy.targets.depth == Some(TargetRef::Depth) {
            copy.targets.depth = Some(MIRROR_DEPTH);
        }
        copy.view = Some(match stage.view.as_ref().and_then(|view| view.visible.as_ref()) {
            Some(visible) => Arc::new(StageView { view: mirrored, visible: Some(visible.clone()), viewport: None }),
            None => Arc::clone(&shared),
        });
        copy
    }).collect()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::render::render_visibility_publish::HidingProbe;
    use blam_sim::camera::flying_camera::FlyingCamera;
    use blam_sim::render::render_view::DepthConvention;
    use blam_tags::math::RealPoint3d;
    use crate::render::render_instance::{Instance, InstanceLighting, PickId};
    use crate::render::render_mesh::{MeshDesc, MeshEntry, MeshId, MeshPart};
    use crate::render::render_scene::InstanceMotion;
    use crate::render::render_stages::TargetSet;
    use crate::render::render_structure_halo1::{LIGHTMAP, SHADOW_MAP};
    use crate::render::views::render_player_view_halo1::mirror_view;
    use crate::render_methods::render_method_submit::{MaterialEntry, MaterialId};
    use crate::render_methods::render_method_submit_halo1::plain_fallback::CePlainFallback;

    struct MotionIntoView;

    impl InstanceMotion for MotionIntoView {
        fn transform_at(&self, _time: f32) -> Option<[f32; 12]> {
            let mut transform = IDENTITY_TRANSFORM;
            transform[10] = -30.0;
            Some(transform)
        }
    }

    #[test]
    fn a_mirror_needs_a_receiver_in_the_main_view() {
        let mirrors = MirrorStructure { receivers: vec![3, 12], ..Default::default() };
        let mut visible = VisibleSet { instances: vec![(2, 1.0)], objects: Vec::new() };
        mirrors.set_main_view(Some(&visible));
        assert!(!mirrors.may_reflect());
        visible.instances.push((12, 1.0));
        mirrors.set_main_view(Some(&visible));
        assert!(mirrors.may_reflect());
        mirrors.set_main_view(None);
        assert!(mirrors.may_reflect());
    }

    #[test]
    fn mirror_decals_use_only_the_reflected_windows_rendered_clusters() {
        use blam_sim::visibility::visibility_collection::{VisibilityRegion, VisibleCluster};
        use blam_sim::visibility::visibility_projections_and_volumes::VisibilityProjection;
        use blam_tags::math::RealVector3d;

        let mut scene = Scene::default();
        for (tags, cluster) in [
            (DrawableTags::DECAL, Some((0, 4))),
            (DrawableTags::DECAL, Some((0, 7))),
            (DrawableTags::DECAL, Some((1, 4))),
            (DrawableTags::DECAL, None), // Fallback batch for unprobed live decals.
            (DrawableTags::STRUCTURE, Some((0, 7))), // Structure has its own surface flags.
        ] {
            scene.instances.push(Instance {
                mesh: MeshId(0), transform: IDENTITY_TRANSFORM, lighting: InstanceLighting::None, cubemap: None,
                fade: Default::default(), cluster, tags, pick: PickId::NONE,
            });
        }
        let mut region = VisibilityRegion::default();
        region.clusters.push(VisibleCluster {
            cluster: ClusterReference { bsp: 0, cluster: 4 }, first_volume: 0, volume_count: 0,
        });
        let projection = VisibilityProjection {
            position: RealPoint3d::default(),
            forward: RealVector3d { i: 1.0, j: 0.0, k: 0.0 },
            up: RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
            tan_half: [1.0; 2],
            z_near: 1.0,
            z_far: None,
        };
        let region = CeVisibility::from_region(&region, &projection, 20.0);
        let mirror = MirrorStructure::new(&scene, 0);
        let view = FlyingCamera::default().view([640, 480]);
        let mut visible = mirror.visible(&view, scene.instances.len() as u32, true);
        assert!(mirror.retain_window_instances(&mut visible, &region).is_empty());
        assert_eq!(visible.instances, [(0, 1.0), (3, 1.0), (4, 1.0)]);
    }

    /// A mirror over the objects of instances 0 and 1, both in the cluster
    /// its reflected view shows.
    fn mirror_over(objects: [u32; 2]) -> (MirrorStructure, CeVisibility) {
        use blam_sim::visibility::visibility_collection::{VisibilityRegion, VisibleCluster};
        use blam_sim::visibility::visibility_projections_and_volumes::VisibilityProjection;
        use blam_tags::math::RealVector3d;

        let here = ClusterReference { bsp: 0, cluster: 4 };
        let sphere = BoundingSphere { center: [4.0, 0.0, 0.0], radius: 1.0 };
        let mirror = MirrorStructure {
            object_of: HashMap::from([(0, objects[0]), (1, objects[1])]),
            objects: HashMap::from([(here, objects.map(|object| (object, sphere)).to_vec())]),
            ..Default::default()
        };
        let region = VisibilityRegion { clusters: vec![VisibleCluster { cluster: here, first_volume: 0, volume_count: 0 }], ..Default::default() };
        let projection = VisibilityProjection {
            position: RealPoint3d::default(),
            forward: RealVector3d { i: 1.0, j: 0.0, k: 0.0 },
            up: RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
            tan_half: [1.0; 2],
            z_near: 1.0,
            z_far: None,
        };
        (mirror, CeVisibility::from_region(&region, &projection, 20.0))
    }

    /// The reflected window's objects 0 and 1.
    pub(crate) fn hiding_probe(hidden: &HiddenObjects) -> HidingProbe {
        let (mut mirror, region) = mirror_over([0, 1]);
        mirror.hidden = hidden.clone();
        HidingProbe::new("mirror", move |_| {
            let mut visible = mirror.visible(&FlyingCamera::default().view([640, 480]), 2, true);
            mirror.retain_window_instances(&mut visible, &region);
            visible.instances.iter().map(|&(index, _)| index).collect()
        })
    }

    /// Objects 7 and 8 stand in the reflected cluster: hiding one takes it
    /// from the mirror, and an edited one shows where it is now.
    #[test]
    fn a_mirror_leaves_out_hidden_objects_and_follows_edited_ones() {
        let (mirror, region) = mirror_over([7, 8]);
        let view = FlyingCamera::default().view([640, 480]);
        let drawn = || {
            let mut visible = mirror.visible(&view, 2, true);
            let mut rendered: Vec<u32> = mirror.retain_window_instances(&mut visible, &region).into_iter().collect();
            rendered.sort_unstable();
            (visible.instances.iter().map(|&(i, _)| i).collect::<Vec<_>>(), rendered)
        };
        assert_eq!(drawn(), (vec![0, 1], vec![7, 8]));
        mirror.hidden.set(HashSet::from([7]));
        assert_eq!(drawn(), (vec![1], vec![8]));
        mirror.hidden.set(HashSet::new());

        // Object 7 is rebuilt as instance 2, and 8 moves off to one side.
        let mesh = MeshEntry {
            desc: MeshDesc {
                layout: structure_layout(),
                bounds: Aabb { min: [-0.5; 3], max: [0.5; 3] },
                parts: Vec::new(),
                vertices: Arc::from([]),
                indices: Arc::from([]),
                streams: Vec::new(),
            },
        };
        let mut scene = Scene { meshes: vec![mesh], ..Scene::default() };
        for (object, at) in [(7, [4.0, 0.0, 0.0]), (8, [4.0, 60.0, 0.0]), (7, [6.0, 0.0, 0.0])] {
            let mut transform = IDENTITY_TRANSFORM;
            transform[9..12].copy_from_slice(&at);
            scene.instances.push(Instance {
                mesh: MeshId(0), transform, lighting: InstanceLighting::None, cubemap: None,
                fade: Default::default(), cluster: None, tags: DrawableTags::OBJECT, pick: PickId::object(object),
            });
        }
        let mut edits = SceneEdits { touched: vec![1, 2], retired: vec![0], clusters: HashMap::from([(1, vec![(0, 4)]), (2, vec![(0, 4)])]), deleted: Vec::new() };
        mirror.set_edits(&scene, &edits);
        assert_eq!(drawn(), (vec![2], vec![7]), "the replacement in, the moved one out of view");
        // Moved into a cluster the mirror does not see.
        edits.clusters.insert(2, vec![(0, 5)]);
        mirror.set_edits(&scene, &edits);
        assert_eq!(drawn(), (vec![], vec![]));
        // A drag has located nothing: its sphere alone decides.
        edits.clusters.clear();
        mirror.set_edits(&scene, &edits);
        assert_eq!(drawn(), (vec![2], vec![7]));
        mirror.set_edits(&scene, &SceneEdits::default());
        assert_eq!(drawn(), (vec![0, 1], vec![7, 8]), "the edits undone");
    }

    #[test]
    fn the_mirror_culls_only_offscreen_opaque_bsp_and_shares_its_view() {
        let layout = structure_layout();
        let material = CePlainFallback::new(LIGHTMAP, layout.id(), None);
        let mut scene = Scene { materials: vec![MaterialEntry { passes: Arc::new(material) }], ..Scene::default() };
        let inside = Aabb { min: [1.0, -0.1, -0.1], max: [2.0, 0.1, 0.1] };
        let beside = Aabb { min: [1.0, 30.0, -0.1], max: [2.0, 31.0, 0.1] };
        let behind_mirror = Aabb { min: [-1.0, -0.1, -0.1], max: [-0.5, 0.1, 0.1] };
        let crossing = Aabb { min: [-0.5, -0.1, -0.1], max: [0.5, 0.1, 0.1] };
        for (bounds, tags, kind) in [
            (beside, DrawableTags::STRUCTURE, PartKind::Opaque), // First pipeline occurrence.
            (beside, DrawableTags::STRUCTURE, PartKind::Opaque),
            (behind_mirror, DrawableTags::STRUCTURE, PartKind::Opaque),
            (crossing, DrawableTags::STRUCTURE, PartKind::Opaque),
            (inside, DrawableTags::STRUCTURE, PartKind::Opaque),
            (Aabb::EMPTY, DrawableTags::STRUCTURE, PartKind::Opaque),
            (beside, DrawableTags::STRUCTURE, PartKind::Transparent),
            (beside, DrawableTags::STRUCTURE, PartKind::Opaque),
            (beside, DrawableTags::OBJECT, PartKind::Opaque),
            (beside, DrawableTags::SKY, PartKind::Opaque),
        ] {
            let mesh = MeshId(scene.meshes.len() as u32);
            scene.meshes.push(MeshEntry {
                desc: MeshDesc {
                    layout: layout.clone(),
                    bounds,
                    parts: vec![MeshPart { index_start: 0, index_count: 3, material: MaterialId(0), kind, sort: None }],
                    vertices: Arc::from([]),
                    indices: Arc::from([]),
                    streams: Vec::new(),
                },
            });
            scene.instances.push(Instance {
                mesh, transform: IDENTITY_TRANSFORM, lighting: InstanceLighting::None, cubemap: None,
                fade: Default::default(), cluster: None, tags, pick: PickId::NONE,
            });
        }
        scene.moving.insert(7, Arc::new(MotionIntoView));
        let camera = FlyingCamera {
            position: RealPoint3d { x: 2.0, y: 0.0, z: 0.0 },
            yaw: std::f32::consts::PI,
            fov_y: 1.2,
            ..Default::default()
        };
        let main = camera.view([640, 480]);
        let reflected = mirror_view(&main, [1.0, 0.0, 0.0, 0.0]);
        // The point behind the mirror is in front of the reflected eye and
        // within the XY frustum; it is only the oblique plane that clips it.
        let [x, y, z, w] = reflected.clip(behind_mirror.center());
        assert!(x.abs() < w && y.abs() < w && z > w);
        let cull = MirrorStructure::new(&scene, 8);
        let visible = cull.visible(&reflected, 10, false);
        assert_eq!(visible.instances, [0, 3, 4, 5, 6, 7, 8, 9].map(|index| (index, 1.0)));
        let unsupported = View { depth: DepthConvention::GlFixup, ..reflected };
        assert_eq!(cull.visible(&unsupported, 10, false).instances.len(), 10);
        assert_eq!(cull.visible(&reflected, 10, true).instances.len(), 10);

        let ordinary = StageDesc { targets: TargetSet { color: vec![TargetRef::Ldr], depth: Some(TargetRef::Depth), inputs: Vec::new() }, ..StageDesc::default() };
        let own = Arc::new(StageView {
            view: main,
            visible: Some(VisibleSet { instances: vec![(9, 0.5)], objects: Vec::new() }),
            viewport: None,
        });
        let special = StageDesc { view: Some(Arc::clone(&own)), ..ordinary.clone() };
        let shadow = StageDesc {
            targets: TargetSet { color: vec![SHADOW_MAP], depth: None, inputs: Vec::new() },
            view: Some(Arc::clone(&own)),
            ..StageDesc::default()
        };
        let stages = stages(&[ordinary.clone(), ordinary, special, shadow], reflected, visible);
        let shared = |index: usize| stages[index].view.as_ref().unwrap();
        assert!(Arc::ptr_eq(shared(0), shared(1)));
        assert!(stages[0].targets.color.contains(&MIRROR_COLOR));
        assert_eq!(stages[0].targets.depth, Some(MIRROR_DEPTH));
        assert_eq!(shared(2).view, reflected);
        assert_eq!(shared(2).visible.as_ref().unwrap().instances, [(9, 0.5)]);
        assert!(Arc::ptr_eq(shared(3), &own));
    }
}
