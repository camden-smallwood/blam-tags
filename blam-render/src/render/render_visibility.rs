//! Culling: frustum, fades, and the portal walk's cluster volumes.
//! Owned by B-2.
//!
//! With a visibility region the rules are the engine's (5-h3-visibility-sapien
//! §A4, `c_visibility_collection`, MCC `0x180250E14`):
//! - Reaching a cluster admits its structure mesh. The Halo 3/ODST game
//!   frame uses the cluster's part MOPP to narrow its main-view passes.
//! - In Halo 2 and Halo 3 a placed BSP instance is reached only through a
//!   visible cluster's list. Its stored world bounding sphere is tested
//!   against **that cluster's** volumes, then faded; alpha 0 is not drawn.
//!   A successful instance is drawn once however many clusters list it.
//! - An object is reached through a visible cluster's partition, sphere
//!   against that cluster's volumes, then faded by its model fade (its
//!   ultimate parent's in Halo 3 and ODST, `object_fades_from_itself`). An
//!   object in no visible cluster is not drawn.
//! - An instance a visible cluster lists `whole` (Halo 2, Halo 3 and Reach
//!   decals), or a decal that belongs to that cluster (Halo CE's), is drawn
//!   with no volume test, then faded. Halo 4 and H2AMP draw every decal.
//! - The sky draws when any cluster is visible (the engine collects it
//!   through the clusters' attached sky; the region given here is already
//!   the active BSPs').
//!
//! Without a region every instance and object is tested against the view
//! frustum instead.
//!
//! Instances tagged [`DrawableTags::RIG`] (Halo 3's caster mirrors, shadow
//! boxes, light volumes, flare quads) are never culled in: only the stages
//! that draw them do, each with its own visible set.
//!
//! Ares `render/render_visibility`: the visible level and its walk.
//!
//! The level's visibility (moved from Baboon's `next::level::debug_frame`):
//! [`visible_level`] is what the level view draws: the portal walk from the
//! free camera (`starting_cluster`, then `visibility_build_region`) handed to
//! `cull` as a `VisibilityRegionView`, or every cluster (the frustum alone)
//! when asked.
//!
//! The walk (W12) reads the level's door state and its object partition
//! ([`LevelWalk`], kept on the scene):
//! - Doors: the portals the placed machines leave open at rest
//!   (`visibility_doors_level::level_doors`, read at load). A level loaded
//!   without it walks every portal open.
//! - Objects: an object belongs to every cluster its bounding sphere reaches
//!   from the cluster holding its centre (`object_reconnect_to_map` →
//!   `cluster_partition_reconnect` → `structure_clusters_in_sphere`, Ares
//!   `objects.cpp:8462`, `cluster_partitions.cpp:118`), at most 256
//!   (`MAXIMUM_CLUSTERS_PER_DATUM`); one outside the map is in none and is
//!   not drawn by the walk. A visible cluster lists its objects' instances
//!   beside its instance buckets, so `cull` tests them against that
//!   cluster's volumes.
//!
//! `cull`, `VisibleSet`, `VisibilityRegionView`, `RegionCluster`,
//! `ClusterVolume` and `instance_sphere` are this module's own (Baboon's
//! `next::scene::cull`, moved here by another stage-7 area).

use std::collections::HashMap;

use crate::render::render_scene::Scene;
use blam_tags::math::real_math::Aabb;
use blam_tags::math::real_math::BoundingSphere;
use blam_tags::math::real_math::Plane;
use blam_tags::math::real_math::SphereTest;
use blam_tags::math::real_math::sphere_test;
use crate::render::render_instance::DrawableTags;
use blam_sim::render::render_view::{DepthConvention, View};

/// One volume of a visible cluster: a convex pyramid from the eye through a
/// portal, its planes facing out.
#[derive(Debug, Clone, Default)]
pub struct ClusterVolume {
    pub planes: Vec<Plane>,
}

/// A visible cluster as culling reads it.
#[derive(Debug, Clone, Default)]
pub struct RegionCluster {
    /// BSP and cluster.
    pub cluster: (u8, u16),
    /// The volumes the cluster is seen through. None: the whole cluster is
    /// seen (a PVS region).
    pub volumes: Vec<ClusterVolume>,
    /// The scene instances its mesh's instance buckets list.
    pub instances: Vec<u32>,
    /// The scene objects in its partition.
    pub objects: Vec<u32>,
    /// Scene instances drawn whenever the cluster is visible, with no
    /// volume test: Halo 3 and Reach decal systems (`c_decal_system::submit`, MCC
    /// halo3.dll `0x1801C0DEC`: any of the system's clusters visible), and
    /// Halo 2's decals (MCC Sapien `0x5E14B0` files one under each).
    pub whole: Vec<u32>,
}

/// The portal walk's result as culling reads it: the visible clusters in
/// the order the walk reached them.
#[derive(Debug, Clone, Default)]
pub struct VisibilityRegionView {
    pub clusters: Vec<RegionCluster>,
}

/// What survives culling.
#[derive(Debug, Clone, Default)]
pub struct VisibleSet {
    /// Instance index and fade.
    pub instances: Vec<(u32, f32)>,
    pub objects: Vec<u32>,
}

struct ClipPlane {
    outward: [f64; 4],
    error: [f64; 4],
}

/// Homogeneous clipping for world-space geometry projected directly by the
/// view matrix. In particular, this includes CE's oblique mirror plane.
pub(crate) struct WorldClipVolume([ClipPlane; 6]);

impl WorldClipVolume {
    pub(crate) fn new(view: &View) -> Option<Self> {
        let matrix = view.view_projection();
        if view.depth != DepthConvention::Direct || !matrix.iter().flatten().all(|v| v.is_finite()) {
            return None;
        }
        let [x, y, z, w] = [0, 1, 2, 3].map(|row| matrix.map(|column| f64::from(column[row])));
        Some(Self([(x, w), (x.map(|v| -v), w), (y, w), (y.map(|v| -v), w), (z, w), (z.map(|v| -v), [0.0; 4])].map(|(a, b)| {
            let outward = std::array::from_fn(|i| a[i] - b[i]);
            // Allow for f32 vertex dot products, including cancellation between clip rows.
            let error = std::array::from_fn(|i| (a[i].abs() + b[i].abs()) * f64::from(32.0 * f32::EPSILON));
            ClipPlane { outward, error }
        })))
    }

    /// A box is definitely clipped only when its nearest point is outside
    /// one plane, with room for rounding error.
    pub(crate) fn excludes(&self, bounds: &Aabb) -> bool {
        self.0.iter().any(|plane| {
            let nearest = (0..3).map(|axis| {
                let edge = if plane.outward[axis] < 0.0 { bounds.max[axis] } else { bounds.min[axis] };
                plane.outward[axis] * f64::from(edge)
            });
            let distance = plane.outward[3] + nearest.sum::<f64>();
            let margin = plane.error[3] + (0..3).map(|axis| plane.error[axis] * f64::from(bounds.min[axis].abs().max(bounds.max[axis].abs()))).sum::<f64>();
            distance > margin
        })
    }
}

/// An instance's world bounding sphere: its mesh's sphere placed by its
/// transform.
pub fn instance_sphere(scene: &Scene, index: u32) -> Option<BoundingSphere> {
    let instance = scene.instances.get(index as usize)?;
    let mesh = scene.meshes.get(instance.mesh.0 as usize)?;
    Some(mesh.local_sphere().transformed(&scene.placed(index)?))
}

pub(crate) fn seen_through(volumes: &[ClusterVolume], sphere: &BoundingSphere) -> bool {
    volumes.is_empty() || volumes.iter().any(|volume| sphere_test(&volume.planes, sphere) != SphereTest::Outside)
}

/// Each object's ultimate parent, through the attachment lists.
pub fn ultimate_parents(scene: &Scene) -> Vec<u32> {
    let mut parent: Vec<u32> = (0..scene.objects.len() as u32).collect();
    for (index, object) in scene.objects.iter().enumerate() {
        for child in &object.attachments {
            if let Some(slot) = parent.get_mut(child.0 as usize) {
                *slot = index as u32;
            }
        }
    }
    (0..parent.len())
        .map(|mut at| {
            // Bounded, in case attachments form a loop.
            for _ in 0..parent.len() {
                let up = parent[at] as usize;
                if up == at {
                    break;
                }
                at = up;
            }
            at as u32
        })
        .collect()
}

/// The instances and objects of `scene` visible from `view`, within
/// `region` where given.
pub fn cull(scene: &Scene, view: &View, region: Option<&VisibilityRegionView>) -> VisibleSet {
    cull_with(scene, view, region, &|_| None)
}

/// [`cull`], testing an instance by the sphere `live` gives it where it gives
/// one, in place of its mesh's ([`instance_sphere`]): what moves from frame
/// to frame while its mesh's bounds stay put (Halo 2's particle locations,
/// [`Halo2Part::effect_sphere`](crate::render::views::render_player_view_halo2::Halo2Part::effect_sphere)).
pub fn cull_with(scene: &Scene, view: &View, region: Option<&VisibilityRegionView>, live: &dyn Fn(u32) -> Option<BoundingSphere>) -> VisibleSet {
    cull_with_buckets(scene, view, region, live, None, None)
}

/// Static membership lives as long as the loaded level's object partition.
/// The ordered lists contain no view, transform, fade or visibility state.
#[derive(Debug, Default)]
struct WalkIndex {
    by_cluster: HashMap<(u8, u16), Vec<u32>>,
    sky: Vec<u32>,
}

impl WalkIndex {
    fn build(scene: &Scene, bucket_only_origins: &[InstanceOrigin]) -> Self {
        let mut out = Self::default();
        for (index, instance) in scene.instances.iter().enumerate() {
            if instance.tags.intersects(DrawableTags::RIG) {
                continue;
            }
            if let Some(cluster) = instance.cluster {
                // Halo 3 admits placed BSP meshes only through explicit buckets.
                if !matches!(bucket_only_origins.get(index), Some(InstanceOrigin::Instance { .. })) {
                    out.by_cluster.entry(cluster).or_default().push(index as u32);
                }
            } else if instance.tags.intersects(DrawableTags::SKY) {
                out.sky.push(index as u32);
            }
        }
        out
    }
}

/// Decal draws, whichever pass draws them.
const DECALS: DrawableTags = DrawableTags::DECAL.union(DrawableTags::DECAL_LIT).union(DrawableTags::DECAL_BUMP);

fn cull_with_buckets(
    scene: &Scene,
    view: &View,
    region: Option<&VisibilityRegionView>,
    live: &dyn Fn(u32) -> Option<BoundingSphere>,
    index: Option<&WalkIndex>,
    membership: Option<&LevelMembership<'_>>,
) -> VisibleSet {
    let sphere_of = |index: u32| live(index).or_else(|| instance_sphere(scene, index));
    let mut visible = VisibleSet::default();
    let object_alpha = |index: u32| {
        let object = &scene.objects[index as usize];
        object.fade.drawn(view, &object.sphere)
    };
    let Some(region) = region else {
        let frustum = view.frustum();
        for (index, instance) in scene.instances.iter().enumerate() {
            if instance.tags.intersects(DrawableTags::RIG) {
                continue;
            }
            let Some(sphere) = sphere_of(index as u32) else { continue };
            if !instance.tags.intersects(DrawableTags::SKY) && sphere_test(&frustum, &sphere) == SphereTest::Outside {
                continue;
            }
            let alpha = instance.fade.drawn(view, &sphere);
            if alpha > 0.0 {
                visible.instances.push((index as u32, alpha));
            }
        }
        for (index, object) in scene.objects.iter().enumerate() {
            if sphere_test(&frustum, &object.sphere) != SphereTest::Outside && object_alpha(index as u32) > 0.0 {
                visible.objects.push(index as u32);
            }
        }
        return visible;
    };

    // Instances that belong to a cluster: structure draws with it, others
    // are tested against its volumes.
    let temporary;
    let index = match index {
        Some(index) => index,
        None => {
            temporary = WalkIndex::build(scene, &[]);
            &temporary
        }
    };
    let mut marked = vec![false; scene.instances.len()];
    let mut object_marked = vec![false; scene.objects.len()];
    let mut add = |visible: &mut VisibleSet, index: u32, volumes: &[ClusterVolume]| {
        let i = index as usize;
        if marked.get(i).is_none_or(|&m| m) {
            return;
        }
        let Some(sphere) = sphere_of(index) else { return };
        let instance = &scene.instances[i];
        if instance.tags.intersects(DrawableTags::RIG) {
            return;
        }
        if !instance.tags.intersects(DrawableTags::STRUCTURE) && !seen_through(volumes, &sphere) {
            return;
        }
        marked[i] = true;
        let alpha = instance.fade.drawn(view, &sphere);
        if alpha > 0.0 {
            visible.instances.push((index, alpha));
        }
    };
    for cluster in &region.clusters {
        for &index in index.by_cluster.get(&cluster.cluster).into_iter().flatten() {
            // Every decal of a rendered cluster draws, with no sphere test
            // (Halo CE `rasterizer_decals_draw`, haloce_mcc tag_test
            // `0x842B50`; Halo 2 MCC Sapien `0xA711E0`). Halo 4 and H2AMP
            // draw those of every cluster (`draw_every_decal`).
            let decal = scene.instances[index as usize].tags.intersects(DECALS);
            add(&mut visible, index, if decal { &[][..] } else { cluster.volumes.as_slice() });
        }
        let (buckets, object_instances, whole) = membership.map_or_else(
            || (cluster.instances.as_slice(), &[][..], cluster.whole.as_slice()),
            |membership| membership.lists(cluster.cluster),
        );
        for &index in buckets.iter().chain(object_instances) {
            add(&mut visible, index, &cluster.volumes);
        }
        for &index in whole {
            add(&mut visible, index, &[]);
        }
        for &index in &cluster.objects {
            let i = index as usize;
            if object_marked.get(i).is_none_or(|&m| m) {
                continue;
            }
            if seen_through(&cluster.volumes, &scene.objects[i].sphere) {
                object_marked[i] = true;
                if object_alpha(index) > 0.0 {
                    visible.objects.push(index);
                }
            }
        }
    }
    if !region.clusters.is_empty() {
        for &sky in &index.sky {
            add(&mut visible, sky, &[]);
        }
    }
    visible
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use blam_sim::camera::flying_camera::FlyingCamera;
    use blam_tags::math::real_math::Aabb;
    use blam_tags::math::matrix_math::translation;
    use blam_sim::visibility::visibility_collection::FadeRange;
    use crate::render::render_instance::Instance;
    use crate::render::render_instance::InstanceLighting;
    use crate::render::render_instance::PickId;
    use crate::render::render_mesh::MeshDesc;
    use crate::render::render_mesh::MeshEntry;
    use crate::render::render_mesh::MeshId;
    use crate::rasterizer::rasterizer_vertex_definitions::VertexLayout;
    use crate::render::render_objects::FunctionSlot;
    use crate::render::render_objects::ModelId;
    use crate::render::render_objects::ObjectId;
    use crate::render::render_objects::ObjectInstance;
    use crate::render::render_objects::ObjectLighting;
    use crate::render::render_objects::RegionMask;
    use blam_tags::math::RealPoint3d;

    /// A unit box mesh (radius √3/2 · 2 = √3 about its centre).
    fn unit_mesh() -> MeshEntry {
        MeshEntry {
            desc: MeshDesc {
                layout: VertexLayout::plain(),
                vertices: Arc::from(vec![0u8; 32]),
                indices: Arc::from(vec![0u32; 3]),
                parts: Vec::new(),
                streams: Vec::new(),
                bounds: Aabb { min: [-1.0; 3], max: [1.0; 3] },
            },
        }
    }

    fn instance(at: [f32; 3], tags: DrawableTags, cluster: Option<(u8, u16)>) -> Instance {
        Instance {
            mesh: MeshId(0),
            transform: translation(at),
            lighting: InstanceLighting::None,
            cubemap: None,
            fade: FadeRange::default(),
            cluster,
            tags,
            pick: PickId::NONE,
        }
    }

    fn object(at: [f32; 3], fade: FadeRange, attachments: Vec<ObjectId>) -> ObjectInstance {
        ObjectInstance {
            model: ModelId(0),
            transform: translation(at),
            pose: None,
            regions: RegionMask::default(),
            change_colors: [[1.0; 3]; 4],
            functions: FunctionSlot(0),
            lighting: ObjectLighting::None,
            attachments,
            pick: PickId::NONE,
            sphere: BoundingSphere { center: at, radius: 1.0 },
            fade,
        }
    }

    /// From the origin looking down +x, 90° vertical, 16:9.
    fn view() -> View {
        FlyingCamera { position: RealPoint3d::default(), fov_y: std::f32::consts::FRAC_PI_2, speed: 1.0, ..FlyingCamera::default() }
            .view([1280, 720])
    }

    fn ids(set: &VisibleSet) -> Vec<u32> {
        set.instances.iter().map(|(i, _)| *i).collect()
    }

    #[test]
    fn frustum_cull_keeps_what_the_view_sees() {
        let mut scene = Scene { meshes: vec![unit_mesh()], ..Scene::default() };
        let s = DrawableTags::INSTANCE;
        scene.instances = vec![
            instance([10.0, 0.0, 0.0], s, None),   // ahead
            instance([-10.0, 0.0, 0.0], s, None),  // behind
            instance([10.0, 0.0, 30.0], s, None),  // above the top plane
            instance([10.0, 0.0, 11.5], s, None),  // straddles the top plane
            instance([-10.0, 0.0, 0.0], DrawableTags::SKY, None), // the sky is never frustum culled
            instance([1.0e5, 0.0, 0.0], s, None),  // far: no far plane
        ];
        let visible = cull(&scene, &view(), None);
        assert_eq!(ids(&visible), vec![0, 3, 4, 5]);
        assert!(visible.instances.iter().all(|(_, a)| *a == 1.0));
    }

    #[test]
    fn halo2_and_halo3_walks_admit_placed_instances_only_through_their_buckets() {
        let tags = DrawableTags::INSTANCE;
        let mut scene = Scene {
            meshes: vec![unit_mesh()],
            instances: vec![
                instance([10.0, 0.0, 0.0], tags, Some((0, 0))),
                instance([10.0, 0.0, 0.0], tags, Some((0, 0))),
                instance([10.0, 0.0, 0.0], tags, Some((0, 0))),
                instance([10.0, 0.0, 0.0], tags, Some((0, 0))),
                instance([10.0, 0.0, 0.0], tags, Some((0, 0))),
            ],
            ..Scene::default()
        };
        scene.instances[1].fade = FadeRange::halo3_instance((95, 45), (0, 0));
        let origins = [
            InstanceOrigin::Instance { bsp: 0, index: 0 },
            InstanceOrigin::Instance { bsp: 0, index: 1 },
            InstanceOrigin::Instance { bsp: 0, index: 2 },
            InstanceOrigin::Instance { bsp: 0, index: 3 },
            InstanceOrigin::Layer { layer: 0, pick: PickId::NONE },
        ];
        let positive_y = ClusterVolume { planes: vec![[0.0, -1.0, 0.0, 0.0]] };
        let negative_y = ClusterVolume { planes: vec![[0.0, 1.0, 0.0, 0.0]] };
        let region = VisibilityRegionView {
            clusters: vec![
                RegionCluster { cluster: (0, 0), volumes: vec![negative_y], instances: vec![2, 3], ..RegionCluster::default() },
                RegionCluster { cluster: (0, 1), volumes: vec![positive_y.clone()], instances: vec![3, 1], ..RegionCluster::default() },
                RegionCluster { cluster: (0, 2), volumes: vec![positive_y], instances: vec![1, 3], ..RegionCluster::default() },
            ],
        };
        let stored_sphere = |index| {
            assert_ne!(index, 0, "the unlisted placement never needs a sphere test");
            (index < 4).then_some(BoundingSphere { center: [10.0, 10.0, 0.0], radius: 1.0 })
        };
        let view = view();
        for family in [GameFamily::Halo2, GameFamily::Halo3] {
            let index = WalkIndex::build(&scene, listed_only_origins(family, &origins));
            let visible = cull_with_buckets(&scene, &view, Some(&region), &stored_sphere, Some(&index), None);
            // 0 is unlisted; 2 only sees a volume outside its stored sphere.
            // 3 fails in cluster 0 but is accepted in 1; neither 3 nor 1 repeats in 2.
            // 4 is a layer, despite having the same drawable tag as the placements.
            assert_eq!(ids(&visible), [4, 3, 1], "{family:?}");
            assert!((0.5..0.6).contains(&visible.instances[2].1), "fade uses the ~72-pixel stored sphere");
        }
        // The control: the other games collect theirs elsewhere, so here an
        // unlisted one is found by its own cluster.
        for family in [GameFamily::Halo1, GameFamily::Reach, GameFamily::Halo4] {
            let index = WalkIndex::build(&scene, listed_only_origins(family, &origins));
            assert_eq!(index.by_cluster[&(0, 0)], [0, 1, 2, 3, 4], "{family:?}");
        }
        let all = cull(&scene, &view, None);
        assert_eq!(ids(&all), [0, 1, 2, 3, 4], "all-clusters view uses the frustum");
        assert_eq!(all.instances[1].1, 1.0, "the larger mesh sphere would be opaque");
    }

    #[test]
    fn a_zero_fade_byte_drops_placed_instances_and_objects() {
        let layer = InstanceOrigin::Layer { layer: 0, pick: PickId::NONE };
        let origins = [
            InstanceOrigin::Instance { bsp: 0, index: 0 },
            InstanceOrigin::Instance { bsp: 0, index: 1 },
            InstanceOrigin::Instance { bsp: 0, index: 2 },
            layer,
            InstanceOrigin::Cluster { bsp: 0, cluster: 0 },
            layer,
            layer,
        ];
        let at = |tags| instance([10.0, 0.0, 0.0], tags, None);
        let scene = Scene {
            // 3 is a decal; 5 and 6 are objects, and 7 one a live edit added
            // after the level's own instances.
            instances: vec![
                at(DrawableTags::INSTANCE),
                at(DrawableTags::INSTANCE),
                at(DrawableTags::INSTANCE),
                at(DrawableTags::DECAL),
                at(DrawableTags::STRUCTURE),
                at(DrawableTags::OBJECT),
                at(DrawableTags::OBJECT),
                at(DrawableTags::OBJECT),
            ],
            ..Scene::default()
        };
        let below_one = 0.5 / 255.0;
        let byte_one = 1.5 / 255.0;
        let walked = VisibleSet {
            instances: vec![(0, below_one), (1, byte_one), (2, 0.0), (3, below_one), (4, 1.0), (5, below_one), (6, byte_one), (7, below_one)],
            objects: vec![7],
        };
        for game in GameId::ALL {
            let mut visible = walked.clone();
            drop_zero_fades(game, &scene, &origins, &mut visible);
            if matches!(game, GameId::Halo3 | GameId::Halo3Odst | GameId::Halo4 | GameId::Halo2Amp) {
                assert_eq!(visible.instances, [(1, byte_one), (3, below_one), (4, 1.0), (6, byte_one)], "{game:?}");
            } else {
                assert_eq!(visible.instances, walked.instances, "{game:?} has rules of its own");
            }
            assert_eq!(visible.objects, [7]);
        }
    }

    /// The rig's instances are left to their own stages, with or without a
    /// region; the same instance tagged as an object is culled in (control).
    #[test]
    fn rig_instances_are_never_culled_in() {
        let mut scene = Scene { meshes: vec![unit_mesh()], ..Scene::default() };
        scene.instances = vec![
            instance([10.0, 0.0, 0.0], DrawableTags::OBJECT, Some((0, 1))),
            instance([10.0, 0.0, 0.0], DrawableTags::SHADOW_CASTER, Some((0, 1))),
            instance([10.0, 0.0, 0.0], DrawableTags::FLARE, None),
        ];
        assert_eq!(ids(&cull(&scene, &view(), None)), vec![0]);
        let region = VisibilityRegionView {
            clusters: vec![RegionCluster { cluster: (0, 1), volumes: Vec::new(), instances: vec![1, 2], ..RegionCluster::default() }],
        };
        assert_eq!(ids(&cull(&scene, &view(), Some(&region))), vec![0]);
        scene.instances[1].tags = DrawableTags::OBJECT;
        assert_eq!(ids(&cull(&scene, &view(), None)), vec![0, 1]);
    }

    #[test]
    fn fades_drop_instances_and_attachments_fade_by_what_their_fade_measures() {
        let mut scene = Scene { meshes: vec![unit_mesh()], ..Scene::default() };
        let mut faded = instance([500.0, 0.0, 0.0], DrawableTags::INSTANCE, None);
        faded.fade = FadeRange::transition(100.0);
        let mut half = instance([98.5, 0.0, 0.0], DrawableTags::INSTANCE, None);
        half.fade = FadeRange::transition(100.0);
        scene.instances = vec![faded, half];
        // A parent with a 120/130 fade gone at 140, and what it carries at
        // 80 (a LOD distance of 115 in this 90 degree view): one that fades by
        // the parent's sphere (Halo 3), one by its own (Reach on).
        let gone = [140.0, 0.0, 0.0];
        let fade = FadeRange::halo3_object(120.0, 130.0);
        let by_root = FadeRange { root: Some(BoundingSphere { center: gone, radius: 1.0 }), ..fade };
        scene.objects = vec![
            object(gone, fade, vec![ObjectId(1), ObjectId(2)]),
            object([80.0, 0.0, 0.0], by_root, Vec::new()),
            object([80.0, 0.0, 0.0], fade, Vec::new()),
        ];
        let visible = cull(&scene, &view(), None);
        assert_eq!(ids(&visible), vec![1]);
        assert!((visible.instances[0].1 - 0.5).abs() < 1e-3);
        assert_eq!(visible.objects, vec![2], "one goes with its parent; the other keeps its own");
    }

    /// A decal system draws when a cluster lists it, whatever the
    /// cluster's volumes (`c_decal_system::submit`); the same instance in
    /// the cluster's buckets is held to the volume (the control).
    #[test]
    fn whole_listed_instances_skip_the_volume_test() {
        let mut scene = Scene { meshes: vec![unit_mesh()], ..Scene::default() };
        scene.instances = vec![instance([10.0, 8.0, 0.0], DrawableTags::DECAL, None)];
        let narrow = ClusterVolume { planes: vec![[0.0, 1.0, 0.0, 2.0], [0.0, -1.0, 0.0, 2.0]] };
        let listed = |whole: bool| VisibilityRegionView {
            clusters: vec![RegionCluster {
                cluster: (0, 0),
                volumes: vec![narrow.clone()],
                instances: if whole { Vec::new() } else { vec![0] },
                whole: if whole { vec![0] } else { Vec::new() },
                ..RegionCluster::default()
            }],
        };
        assert_eq!(ids(&cull(&scene, &view(), Some(&listed(true)))), vec![0]);
        assert!(ids(&cull(&scene, &view(), Some(&listed(false)))).is_empty(), "the control: a bucket instance outside the volume");
    }

    /// A decal draws with the cluster it belongs to, wherever that cluster's
    /// volumes are; anything else of the cluster's is held to them.
    #[test]
    fn a_clusters_own_decals_skip_the_volume_test() {
        let narrow = ClusterVolume { planes: vec![[0.0, 1.0, 0.0, 2.0], [0.0, -1.0, 0.0, 2.0]] };
        let region = VisibilityRegionView {
            clusters: vec![RegionCluster { cluster: (0, 0), volumes: vec![narrow], ..RegionCluster::default() }],
        };
        for (tags, cluster, drawn) in [
            (DrawableTags::DECAL, 0, true),
            (DrawableTags::DECAL_LIT, 0, true),
            (DrawableTags::DECAL_BUMP, 0, true),
            (DrawableTags::DECAL, 1, false),
            (DrawableTags::OBJECT, 0, false),
        ] {
            let instances = vec![instance([10.0, 8.0, 0.0], tags, Some((0, cluster)))];
            let scene = Scene { meshes: vec![unit_mesh()], instances, ..Scene::default() };
            assert_eq!(!ids(&cull(&scene, &view(), Some(&region))).is_empty(), drawn, "{tags:?} of cluster {cluster}");
        }
    }

    /// A decorator block is tested by its baked sphere, not the box of its
    /// expanded mesh; what is no block keeps its own (the control).
    #[test]
    fn decorator_blocks_are_tested_by_their_baked_sphere() {
        use crate::decorators::{decorators_halo4, decorators_reach};
        let narrow = ClusterVolume { planes: vec![[0.0, 1.0, 0.0, 2.0], [0.0, -1.0, 0.0, 2.0]] };
        let region = VisibilityRegionView {
            clusters: vec![RegionCluster { cluster: (0, 0), volumes: vec![narrow], ..RegionCluster::default() }],
        };
        // Blocks 0 and 1 stand outside the volume with their meshes' boxes
        // reaching in; only block 1's sphere does.
        let spheres = [BoundingSphere { center: [10.0, 3.5, 0.0], radius: 0.5 }, BoundingSphere { center: [10.0, 3.5, 0.0], radius: 2.0 }];
        for kind in [decorators_reach::DECORATOR_PICK_KIND, decorators_halo4::DECORATOR_PICK_KIND] {
            let block = |k: u32| Instance { pick: PickId::new(kind, k), ..instance([10.0, 3.5, 0.0], DrawableTags::DECORATOR, Some((0, 0))) };
            let other = instance([10.0, 3.5, 0.0], DrawableTags::OBJECT, Some((0, 0)));
            let scene = Scene { meshes: vec![unit_mesh()], instances: vec![block(0), block(1), other], ..Scene::default() };
            assert_eq!(ids(&cull(&scene, &view(), Some(&region))), [0, 1, 2], "by the meshes' boxes");
            let by_block = cull_with(&scene, &view(), Some(&region), &|i| decorator_block_sphere(&scene, &spheres, i));
            assert_eq!(ids(&by_block), [1, 2]);
        }
    }

    #[test]
    fn region_cull_follows_clusters_buckets_and_volumes() {
        let mut scene = Scene { meshes: vec![unit_mesh()], ..Scene::default() };
        scene.instances = vec![
            instance([10.0, 0.0, 0.0], DrawableTags::STRUCTURE, Some((0, 0))),  // 0: cluster 0's mesh
            instance([10.0, 50.0, 0.0], DrawableTags::STRUCTURE, Some((0, 1))), // 1: cluster 1's mesh, not visible
            instance([10.0, 0.0, 0.0], DrawableTags::INSTANCE, None),          // 2: bucket of cluster 0, inside
            instance([10.0, 8.0, 0.0], DrawableTags::INSTANCE, None),          // 3: bucket of cluster 0, outside its volume
            instance([10.0, 8.0, 0.0], DrawableTags::INSTANCE, None),          // 4: bucket of 0 (outside) and 2 (inside)
            instance([10.0, 0.0, 0.0], DrawableTags::INSTANCE, None),          // 5: in no bucket
            instance([0.0, 0.0, 0.0], DrawableTags::SKY, None),                // 6: sky
        ];
        // Cluster 0 is seen through a narrow volume |y| < 2; cluster 2 is
        // seen whole (no volumes).
        let narrow = ClusterVolume { planes: vec![[0.0, 1.0, 0.0, 2.0], [0.0, -1.0, 0.0, 2.0]] };
        scene.objects = vec![
            object([10.0, 0.0, 0.0], FadeRange::default(), Vec::new()),
            object([10.0, 9.0, 0.0], FadeRange::default(), Vec::new()),
            object([10.0, 0.0, 0.0], FadeRange::default(), Vec::new()),
        ];
        let region = VisibilityRegionView {
            clusters: vec![
                RegionCluster { cluster: (0, 0), volumes: vec![narrow], instances: vec![2, 3, 4], objects: vec![0, 1], ..RegionCluster::default() },
                RegionCluster { cluster: (0, 2), volumes: Vec::new(), instances: vec![4, 2], ..RegionCluster::default() },
            ],
        };
        let visible = cull(&scene, &view(), Some(&region));
        assert_eq!(ids(&visible), vec![0, 2, 4, 6], "instance 2 once, 4 through cluster 2, 3 and 5 not, the sky");
        assert_eq!(visible.objects, vec![0], "object 1 is outside the volume, object 2 in no partition");
        let index = WalkIndex::build(&scene, &[]);
        let cached = cull_with_buckets(&scene, &view(), Some(&region), &|_| None, Some(&index), None);
        assert_eq!(cached.instances, visible.instances);
        assert_eq!(cached.objects, visible.objects);
        let moved = cull_with_buckets(&scene, &view(), Some(&region), &|i| (i == 3).then_some(BoundingSphere { center: [10.0, 0.0, 0.0], radius: 1.0 }), Some(&index), None);
        assert_eq!(ids(&moved), vec![0, 2, 3, 4, 6], "the index never caches dynamic sphere tests");
        // No visible cluster: nothing, not even the sky.
        let empty = cull(&scene, &view(), Some(&VisibilityRegionView::default()));
        assert!(empty.instances.is_empty() && empty.objects.is_empty());
    }
}


use std::borrow::Cow;
use std::sync::{Arc, OnceLock};

use blam_sim::camera::flying_camera::{FLYING_CAMERA_FOV_Y, FLYING_CAMERA_NEAR, FlyingCamera};
use blam_sim::objects::light_locations::LightPartition;
use blam_sim::physics::collisions::LeafLocator;
use blam_sim::scenario::scenario_constants::BspIndex;
use blam_sim::scenario::scenario_zone_state::Level;
use blam_sim::structures::cluster_partitions::{
    ObjectGroup, ObjectLocationRetry, ObjectPartition, engine_point, merge_spheres,
    partition_object_groups, structure_clusters_in_sphere,
};
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::visibility::visibility_collection::{CameraClusterState, PortalGraph, VisibilityRegion, VisibilityRules, starting_cluster};
use blam_sim::visibility::visibility_doors_level::LevelDoors;
use blam_sim::visibility::visibility_portal_activation::PortalActivity;
use blam_sim::visibility::visibility_portal_traversal::visibility_build_region;
pub use blam_sim::visibility::visibility_portal_traversal_halo1::{CeClusterHit, CeVisibility};
use blam_sim::visibility::visibility_projections_and_volumes::VisibilityProjection;
use blam_tags::game::{GameFamily, GameId};
use blam_tags::math::RealVector3d;

use crate::render::render_picking::Picked as PickedKind;
use crate::render::render_structure::{InstanceOrigin, LevelScene};
use crate::render::render_visibility_publish::{SceneEdits, ShownScene, publish_visible};

/// The camera's vertical field of view (B-2's default when unset).
pub fn fov_y(camera: &FlyingCamera) -> f32 {
    if camera.fov_y > 0.0 { camera.fov_y } else { FLYING_CAMERA_FOV_Y }
}

/// Tangents of the camera's half angles for a `size` pixel view.
pub fn tan_half(camera: &FlyingCamera, size: [u32; 2]) -> [f32; 2] {
    let aspect = size[0].max(1) as f32 / size[1].max(1) as f32;
    let v = (fov_y(camera) * 0.5).tan();
    [v * aspect, v]
}

/// The camera as the portal walk sees it: no far plane.
pub fn walk_projection(camera: &FlyingCamera, size: [u32; 2]) -> VisibilityProjection {
    let [f, u] = [camera.forward(), camera.up()];
    VisibilityProjection {
        position: camera.position,
        forward: RealVector3d { i: f[0], j: f[1], k: f[2] },
        up: RealVector3d { i: u[0], j: u[1], k: u[2] },
        tan_half: tan_half(camera, size),
        z_near: FLYING_CAMERA_NEAR,
        z_far: None,
    }
}

/// The ray through the viewport point `ndc` (−1..1, y up) of a `size` pixel
/// view: its origin and unit direction.
pub fn camera_ray(camera: &FlyingCamera, size: [u32; 2], ndc: [f32; 2]) -> ([f32; 3], [f32; 3]) {
    let [tx, ty] = tan_half(camera, size);
    let [f, u, r] = [camera.forward(), camera.up(), camera.right()];
    let d: [f32; 3] = std::array::from_fn(|i| f[i] + r[i] * ndc[0] * tx + u[i] * ndc[1] * ty);
    let length = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(f32::MIN_POSITIVE);
    let p = camera.position;
    ([p.x, p.y, p.z], [d[0] / length, d[1] / length, d[2] / length])
}

/// What the camera sees of the level.
#[derive(Debug, Clone, Default)]
pub struct VisibleLevel {
    /// B-2's culled set: scene instances and their fades.
    pub visible: VisibleSet,
    /// The clusters the walk reached (every cluster when all are shown).
    pub clusters: Vec<ClusterReference>,
    /// The cluster the walk started from; `None` when the camera has never
    /// been in a leaf (Halo CE and Halo 2 then draw nothing).
    pub start: Option<ClusterReference>,
    /// The walk hit a family limit: the region is incomplete.
    pub overflowed: bool,
}

impl VisibleLevel {
    /// The scene instances drawn.
    pub fn instance_indices(&self) -> Vec<u32> {
        self.visible.instances.iter().map(|&(i, _)| i).collect()
    }
}

/// What `camera` sees of `level` in a `size` pixel view: the clusters the
/// portal walk reaches, each with the volumes it is seen through (outward
/// planes, `visibility_volume_test_sphere`'s) and the placed instances its
/// buckets list and the objects its partition holds, culled and faded by
/// B-2's `cull`; the walk crosses only the portals the level's doors leave
/// open ([`LevelWalk`]). With `all_clusters`, the frustum alone.
pub fn visible_level(
    level: &Level,
    scene: &LevelScene,
    camera: &FlyingCamera,
    size: [u32; 2],
    all_clusters: bool,
    state: &mut CameraClusterState,
) -> VisibleLevel {
    let (mut visible, ce_visibility) = walk_level(level, scene, camera, size, all_clusters, state);
    drop_zero_fades(level.scenario.game, &scene.scene, &scene.origins, &mut visible.visible);
    // Reach's rain follows the camera: its drops join every visible set.
    if let Some(reach) = &scene.reach {
        visible.visible.instances.retain(|(i, _)| !reach.rain.iter().any(|(r, _)| r == i));
        visible.visible.instances.extend(reach.rain.iter().copied());
    }
    if let Some(halo2) = &scene.halo2 {
        // H2-FX-AUDIT: `expensive visibility` systems are drawn wherever the
        // view sees them, not by cluster: `particle_system::submit` (H2 MCC
        // tool `sub_815E80`) tests the location's bounding sphere against the
        // view's frustum (`sub_8B06F0`) in place of the cluster's volumes.
        let frustum = camera.view(size).frustum();
        for &instance in &halo2.expensive_effects {
            let seen = halo2.effect_sphere(instance).or_else(|| instance_sphere(&scene.scene, instance)).is_none_or(|sphere| sphere_test(&frustum, &sphere) != SphereTest::Outside);
            if seen && !visible.visible.instances.iter().any(|&(i, _)| i == instance) {
                visible.visible.instances.push((instance, 1.0));
            }
        }
    }
    if let Some(ce) = &scene.ce {
        ce.update(level, &camera.view(size));
        ce.set_visibility(ce_visibility);
    }
    if let Some(reach) = &scene.reach {
        reach.set_frame_view(camera.view(size));
        reach.set_frame_cluster(visible.start);
        // FALLS-3: the effects by the game's PVS and frustum rule, not the walk.
        if !all_clusters {
            reach.keep_visible_effects(level, &scene.scene, &mut visible.visible, visible.start, &camera.view(size));
        }
        // Patchy fog's apply, drawn in the sorted transparents.
        reach.add_frame_drawables(&mut visible.visible);
        // Only the view's `skies[0]` draws (`expand_sky_object_into_real_object`).
        reach.keep_visible_sky(level, &mut visible.visible, &visible.clusters);
        reach.set_frame_clusters((!all_clusters).then(|| visible.clusters.iter().map(|c| (c.bsp, c.cluster)).collect()));
    }
    if let Some(halo4) = &scene.halo4 {
        halo4.set_frame_view(camera.view(size));
        halo4.set_frame_cluster(visible.start.map(|c| (c.bsp, c.cluster)));
        // The instance imposters follow the walk's clusters, as Reach's;
        // the object imposters too, through the clusters the object
        // partition lists their models in.
        halo4.set_frame_clusters((!all_clusters).then(|| visible.clusters.iter().map(|c| (c.bsp, c.cluster)).collect()));
        if !all_clusters && let Some(imposters) = &halo4.object_imposters {
            imposters.link_partition(scene.walk.objects(level, &scene.scene));
        }
        // The effects and patchy fog's apply, drawn in the sorted transparents.
        halo4.add_frame_drawables(&mut visible.visible);
        // Only the camera BSP's `default sky` draws (`GetSkyObjectFromBspIndex`).
        halo4.keep_visible_sky(level, &mut visible.visible, visible.start.map(|c| (c.bsp, c.cluster)));
    }
    // The game frame's per-view values follow the camera's cluster and the
    // sky its clusters see.
    if let Some(halo3) = &scene.halo3 {
        let eye = camera.position;
        halo3.state.update_view_at(level, visible.start, &visible.clusters, Some([eye.x, eye.y, eye.z]));
        // Only the view's `skies[0]` draws (`expand_sky_object`).
        halo3.frame.keep_visible_sky(&mut visible.visible, &halo3.state);
        // The effects the view draws, in the shared transparent sort.
        halo3.frame.add_effects(&mut visible.visible, &halo3.state);
        if let Some(odst) = &halo3.odst {
            // ODST's camera fx (the vision overlay first while VISR shows,
            // no palette bloom override).
            use crate::render::views::render_player_view_odst::odst_view_camera_fx;
            let overlay = odst.overlay.as_ref().filter(|_| odst.visr_shown() && odst.visr.as_ref().is_some_and(|v| v.overlays_camera_fx()));
            halo3.state.set_camera_fx(odst_view_camera_fx(&halo3.state, visible.start, overlay));
        }
        let view = camera.view(size);
        halo3.state.set_frame_view(view);
        halo3.frame.update(&halo3.state, &view);
    }
    // The level as it loaded, nothing hidden: an editor publishes its own
    // corrections over this.
    let loaded = ShownScene { scene: &scene.scene, edits: &SceneEdits::default(), hidden: &[] };
    publish_visible(level, scene, loaded, &mut visible, camera.view(size), all_clusters);
    visible
}

/// Leave out the placed instances and objects of a Halo 3, ODST, Halo 4 or
/// H2AMP level whose fade byte is zero, which the float alpha can miss by up
/// to 1/255. The lowest dither level would still draw a pixel of them here
/// and there.
///
/// An instance part returns before any draw (halo3_sapien `0x1407F4F00`,
/// ODST atlas_tag_test `0x1409403D0`), its sorted transparents by the same
/// function (`0x1407F59F0`, `0x140940CD0`). An object is collected only with
/// a model alpha byte above zero. Halo 4 and H2AMP skip the instance (Halo 4
/// Sapien `0x140C30D50`, H2AMP Sapien `0x140C39A50`) and the object
/// (`0x140C7C6A0`, `0x140C7AD10`) before their parts. Call it again on
/// instances put back into the set after the walk.
pub fn drop_zero_fades(game: GameId, scene: &Scene, origins: &[InstanceOrigin], visible: &mut VisibleSet) {
    use crate::rasterizer::rasterizer_stipple_odst::fade_byte;
    if !matches!(game, GameId::Halo3 | GameId::Halo3Odst | GameId::Halo4 | GameId::Halo2Amp) {
        return;
    }
    let fades = |id: usize| {
        matches!(origins.get(id), Some(InstanceOrigin::Instance { .. }))
            || scene.instances.get(id).is_some_and(|instance| instance.tags.intersects(DrawableTags::OBJECT))
    };
    visible.instances.retain(|&(id, alpha)| fade_byte(alpha) != 0 || !fades(id as usize));
}

fn walk_level(
    level: &Level,
    scene: &LevelScene,
    camera: &FlyingCamera,
    size: [u32; 2],
    all_clusters: bool,
    state: &mut CameraClusterState,
) -> (VisibleLevel, Option<CeVisibility>) {
    let view = camera.view(size);
    let start = starting_cluster(&level.collision, &level.portals, level.active, camera.position, state);
    if let Some(reach) = &scene.reach {
        *reach.frame_imposters.lock().unwrap() = None;
    }
    if let Some(halo4) = &scene.halo4 && (all_clusters || start.is_none()) {
        halo4.collect_instance_visibility(&view, None);
    }
    if let Some(halo3) = &scene.halo3 && (all_clusters || start.is_none()) {
        halo3.cluster_parts.update(None);
    }
    if all_clusters {
        let clusters = scene
            .cluster_counts
            .iter()
            .flat_map(|&(bsp, count)| (0..count).map(move |cluster| ClusterReference { bsp, cluster }))
            .collect();
        let mut visible = cull_with(&scene.scene, &view, None, &|index| live_sphere(level, scene, index));
        // Reach: each cluster's instances (by their own cluster), then its
        // structure, as `DrawOrder::ClusterTwoPass` reads the list.
        if scene.reach.as_ref().is_some_and(|reach| reach.instance_order.is_some()) {
            let own: Vec<((u8, u16), u32)> = visible.instances.iter().filter_map(|&(i, _)| scene.scene.instances[i as usize].cluster.map(|c| (c, i))).collect();
            let order: Vec<(u8, u16)> = scene.cluster_counts.iter().flat_map(|&(bsp, count)| (0..count).map(move |c| (bsp, c))).collect();
            crate::render::render_visibility_reach::ReachInstanceOrder::arrange(&scene.scene, &mut visible, &own, &order);
        }
        halo3_shadow_collection_of(level, scene, None);
        light_collection_of(scene, None);
        flare_region_of(level, scene, &view, start, None);
        return (VisibleLevel { visible, clusters, start, overflowed: false }, None);
    }
    let Some(start) = start else {
        halo3_shadow_collection_of(level, scene, Some(&VisibilityRegionView::default()));
        light_collection_of(scene, Some(&VisibilityRegionView::default()));
        flare_region_of(level, scene, &view, None, Some(&VisibilityRegionView::default()));
        return (VisibleLevel::default(), scene.ce.as_ref().map(|_| CeVisibility::default()));
    };
    let (projection, ce_far) = level_walk_projection(scene, camera, &view, start);
    let region = walk_region_projected(level, scene, &projection, start);
    let ce_visibility = ce_far.map(|z_far| CeVisibility::from_region(&region, &projection, z_far));
    let objects = scene.walk.objects(level, &scene.scene);
    // The shadow and cluster-part collectors read only keys and volumes.
    // For culling, borrow the existing lists instead of copying them into
    // the per-frame region, in bucket, object, then whole-instance order.
    let membership = LevelMembership { scene, objects };
    let copy_membership = crate::render::render::frame_caches_off("campaign_plan");
    let region_view = build_region_view(&region, copy_membership.then_some(&membership));
    let borrowed = (!copy_membership).then_some(&membership);
    halo3_shadow_collection_of(level, scene, Some(&region_view));
    light_collection_of(scene, Some(&region_view));
    flare_region_of(level, scene, &view, Some(start), Some(&region_view));
    let halo3 = level.scenario.family == GameFamily::Halo3;
    let index = scene.walk.index.get_or_init(|| WalkIndex::build(&scene.scene, listed_only_origins(level.scenario.family, &scene.origins)));
    let mut visible = if halo3 {
        if let Some(halo3) = &scene.halo3 {
            halo3.cluster_parts.update(Some(&region_view));
        }
        cull_with_buckets(&scene.scene, &view, Some(&region_view), &|index| halo3_placement_sphere(level, scene, index), Some(index), borrowed)
    } else if let Some(spheres) = decorator_block_spheres(scene) && !crate::render::render::frame_caches_off("block_spheres") {
        // render_decorators tests the baked block against the cluster's
        // portal volumes (Halo 4 Sapien 0x140BED7A0). The padded mesh box is
        // for editing/All Clusters.
        cull_with_buckets(&scene.scene, &view, Some(&region_view), &|i| decorator_block_sphere(&scene.scene, spheres, i), Some(index), borrowed)
    } else {
        cull_with_buckets(&scene.scene, &view, Some(&region_view), &|index| live_sphere(level, scene, index), Some(index), borrowed)
    };
    if let Some(halo4) = &scene.halo4 {
        halo4.collect_instance_visibility(&view, Some((&region, &mut visible)));
    }
    // Reach: instanced geometry in the order the game collects it (the
    // static lighting's `ClusterTwoPass` keeps it; `games::reach::instance_order`).
    #[cfg(test)]
    let arranged = !crate::render::render::OWN_CLUSTER_KEYS.with(std::cell::Cell::get);
    #[cfg(not(test))]
    let arranged = true;
    if arranged && let Some(reach) = &scene.reach && let Some(order) = reach.instance_order.as_deref() {
        let mut imposters = crate::render::render_visibility_reach::CollectedImposters::default();
        let collected = order.collect_meshes(&region, &view, Some((&scene.scene, &mut visible, &mut imposters)));
        *reach.frame_imposters.lock().unwrap() = Some((view, imposters));
        let clusters: Vec<(u8, u16)> = region.clusters.iter().map(|c| (c.cluster.bsp, c.cluster.cluster)).collect();
        crate::render::render_visibility_reach::ReachInstanceOrder::arrange(&scene.scene, &mut visible, &collected, &clusters);
    }
    let visible = VisibleLevel {
        visible,
        clusters: region.clusters.iter().map(|c| c.cluster).collect(),
        start: Some(start),
        overflowed: region.overflowed,
    };
    (visible, ce_visibility)
}

/// The baked decorator blocks' spheres of a Reach or Halo 4 level. H2AMP
/// draws no placed decorators, so its list is empty.
fn decorator_block_spheres(scene: &LevelScene) -> Option<&[BoundingSphere]> {
    let reach = scene.reach.as_ref().map(|reach| reach.decorator_spheres.as_slice());
    reach.or_else(|| scene.halo4.as_ref().map(|halo4| halo4.decorator_spheres.as_slice()))
}

/// The sphere of the decorator block instance `index` draws; `None` for what
/// is no block.
fn decorator_block_sphere(scene: &Scene, spheres: &[BoundingSphere], index: u32) -> Option<BoundingSphere> {
    use crate::decorators::decorators_reach::DECORATOR_PICK_KIND;
    let instance = scene.instances.get(index as usize)?;
    match instance.pick.decode() {
        PickedKind::Other(DECORATOR_PICK_KIND, block) if instance.tags == DrawableTags::DECORATOR => spheres.get(block as usize).copied(),
        _ => None,
    }
}

/// The origins of the placed structure instances that draw only from the list
/// of a cluster the walk reached, so one no cluster lists never draws: Halo
/// 2's (MCC Sapien `0x671BE0`, `cluster+172`) and Halo 3's. The games after
/// them collect their own.
fn listed_only_origins(family: GameFamily, origins: &[InstanceOrigin]) -> &[InstanceOrigin] {
    if matches!(family, GameFamily::Halo2 | GameFamily::Halo3) { origins } else { &[] }
}

/// The sphere Halo 2 tests in place of an instance's mesh box: a particle
/// location's where it is this frame ([`Halo2Part::effect_sphere`](crate::render::views::render_player_view_halo2::Halo2Part::effect_sphere)),
/// and a placed structure instance's own, against the cluster's volumes (MCC
/// Sapien `0x671BE0`, its `+60` and `+72`).
fn live_sphere(level: &Level, scene: &LevelScene, index: u32) -> Option<BoundingSphere> {
    let halo2 = scene.halo2.as_ref()?;
    halo2.effect_sphere(index).or_else(|| match scene.origins.get(index as usize) {
        Some(&InstanceOrigin::Instance { bsp, index: placement }) => placed_sphere(level, bsp, placement),
        _ => None,
    })
}

/// Halo 3 MCC `0x180250E14` uses the world sphere from the placement for
/// both the bucket's volume test and projected instance fade. Decorator
/// groups use their own sphere for the cluster volume test.
fn halo3_placement_sphere(level: &Level, scene: &LevelScene, index: u32) -> Option<BoundingSphere> {
    match scene.origins.get(index as usize) {
        Some(&InstanceOrigin::Instance { bsp, index: placement }) => placed_sphere(level, bsp, placement),
        _ => crate::decorators::decorators::halo3_decorator_sphere(&scene.scene, index),
    }
}

/// The world sphere kept with a BSP's placed structure instance.
fn placed_sphere(level: &Level, bsp: BspIndex, placement: u16) -> Option<BoundingSphere> {
    let bsp = level.bsps.iter().find(|entry| entry.index == bsp)?;
    let placement = bsp.structure.instances.get(usize::from(placement))?;
    Some(BoundingSphere { center: [placement.world_sphere_center.x, placement.world_sphere_center.y, placement.world_sphere_center.z], radius: placement.world_sphere_radius })
}

/// Halo 2, Halo 4 and H2AMP: hand the level's flares the clusters `view`'s
/// walk reached (`None`: every cluster shown), which collect the objects and
/// lights whose flares it submits; and Halo 2's dynamic lights, collected by
/// the same walk. `camera` is the camera's cluster, whose PVS shows Halo 4's
/// and H2AMP's effects.
fn flare_region_of(level: &Level, scene: &LevelScene, view: &View, camera: Option<ClusterReference>, region: Option<&VisibilityRegionView>) {
    if let Some(halo2) = &scene.halo2 {
        halo2.collect(region);
    }
    if let Some(flares) = scene.halo4.as_ref().and_then(|halo4| halo4.flares.as_ref()) {
        flares.set_region(level, view, camera, region);
    }
}

/// Collect the level's lights from the clusters the walk reached (`None`:
/// every cluster shown): the lights a view picks its nearest or most
/// important from (`visibility_collection_collect_objects_and_lights`).
fn light_collection_of(scene: &LevelScene, region: Option<&VisibilityRegionView>) {
    if let Some(rig) = scene.halo3.as_ref().and_then(|halo3| halo3.rig.as_ref()) {
        collect_lights(&rig.shown.or(rig).lights.partition, region);
    }
    if let Some(lighting) = scene.reach.as_ref().and_then(|reach| reach.lighting.as_ref()) {
        lighting.shown.or(lighting).light_partitions().into_iter().for_each(|lights| collect_lights(lights, region));
    }
    if let Some(halo4) = &scene.halo4 {
        collect_lights(&halo4.light_lists, region);
        // An edited object's lights are in lists of their own.
        if let Some(edited) = halo4.edited.get() {
            collect_lights(&edited.moved_lists, region);
        }
    }
}

/// Collect `lights` from `region`'s clusters (`None`: every cluster shown),
/// each light by the volumes of a cluster that lists it.
pub fn collect_lights(lights: &LightPartition, region: Option<&VisibilityRegionView>) {
    let clusters: Option<Vec<(u8, u16)>> = region.map(|region| region.clusters.iter().map(|cluster| cluster.cluster).collect());
    lights.collect(clusters.as_deref(), &|at, sphere| region.is_some_and(|region| seen_through(&region.clusters[at].volumes, sphere)));
}

/// Halo 3 and ODST: hand the level state the root casters the camera's
/// visibility collection keeps in `region` (`None`: every cluster shown,
/// no collection), each found through the clusters the object partition
/// lists it in, by its attached sphere
/// ([`crate::render::render_objects::AttachedBounds`]).
fn halo3_shadow_collection_of(level: &Level, scene: &LevelScene, region: Option<&VisibilityRegionView>) {
    use crate::render::render_lightmap_shadows::halo3_shadow_collection;
    use crate::render::render_instance::PickId;
    let Some(halo3) = &scene.halo3 else { return };
    let Some(rig) = &halo3.rig else { return };
    // An edited caster is found where the edit put it.
    let rig = rig.shown.or(rig);
    let collected = region.map(|region| {
        let mut by_object: HashMap<u32, Vec<(u8, u16)>> = HashMap::new();
        let partition = scene.walk.objects(level, &scene.scene);
        // MCC 0x180252100 traverses only the walked cluster partitions.
        for cluster in &region.clusters {
            let key = cluster.cluster;
            for &i in partition.clusters.get(&key).into_iter().flatten() {
                if let PickedKind::Object(object) = scene.scene.instances[i as usize].pick.decode() {
                    let clusters = by_object.entry(object).or_default();
                    if !clusters.contains(&key) {
                        clusters.push(key);
                    }
                }
            }
        }
        if by_object.is_empty() && rig.casters.is_empty() {
            return Arc::from([]);
        }
        let bounds = crate::render::render_objects::AttachedBounds::of(&scene.scene);
        let listed = |object: u32| {
            if let Some(edited) = rig.casters.get(&object) {
                return Some(edited.clone());
            }
            let clusters = by_object.get(&object)?;
            let (_, sphere, _) = bounds.root_of(&scene.scene, PickId::object(object))?;
            Some((sphere, clusters.clone()))
        };
        Arc::from(halo3_shadow_collection(&rig.objects, &region.clusters, &listed))
    });
    halo3.state.set_shadow_collection(collected);
}

/// The portal walk's region from `camera` in a `size` pixel view, starting
/// in `start`, across the portals the level's doors leave open.
pub fn walk_region(level: &Level, scene: &LevelScene, camera: &FlyingCamera, size: [u32; 2], start: ClusterReference) -> VisibilityRegion {
    let (projection, _) = level_walk_projection(scene, camera, &camera.view(size), start);
    walk_region_projected(level, scene, &projection, start)
}

fn walk_region_projected(level: &Level, scene: &LevelScene, projection: &VisibilityProjection, start: ClusterReference) -> VisibilityRegion {
    let rules = VisibilityRules::for_family(level.scenario.family);
    let activity = scene.walk.activity(&level.portals);
    visibility_build_region(&level.portals, &rules, projection, start, &activity)
}

fn level_walk_projection(scene: &LevelScene, camera: &FlyingCamera, view: &View, start: ClusterReference) -> (VisibilityProjection, Option<f32>) {
    use crate::render::views::render_player_view_halo1::CE_Z_FAR;

    let mut projection = walk_projection(camera, view.size);
    let Some(ce) = &scene.ce else { return (projection, None) };
    let assembly = &ce.view.assembly;
    let z_far = assembly.view_fog(Some(start), view.position, view.forward, projection.z_near, CE_Z_FAR).z_far;
    // `traverse_cluster` (MCC 0x896530) skips the portal far test only
    // when the starting cluster's sky has a model.
    if !assembly.visible_sky(start).is_some_and(|sky| sky.model.is_some()) {
        projection.z_far = Some(z_far);
    }
    (projection, Some(z_far))
}

/// The walk's region as B-2's `cull` reads it: each reached cluster with
/// the volumes it is seen through (outward planes,
/// `visibility_volume_test_sphere`'s), the placed instances its buckets
/// list, and the object instances its partition holds.
pub fn region_view(region: &VisibilityRegion, scene: &LevelScene, objects: &ObjectPartition) -> VisibilityRegionView {
    build_region_view(region, Some(&LevelMembership { scene, objects }))
}

struct LevelMembership<'a> {
    scene: &'a LevelScene,
    objects: &'a ObjectPartition,
}

impl LevelMembership<'_> {
    fn lists(&self, key: (u8, u16)) -> (&[u32], &[u32], &[u32]) {
        let buckets = self.scene.bucket_instances.get(&key).map_or(&[][..], Vec::as_slice);
        let objects = self.objects.clusters.get(&key).map_or(&[][..], Vec::as_slice);
        // Decal systems are submitted when any listing cluster is visible.
        let whole = self.scene.halo3.as_ref().and_then(|h| h.whole_instances.get(&key))
            .or_else(|| self.scene.reach.as_ref()?.instance_order.as_ref()?.decal_clusters.get(&key))
            .or_else(|| self.scene.halo2.as_ref()?.decal_clusters.get(&key))
            .map_or(&[][..], Vec::as_slice);
        (buckets, objects, whole)
    }
}

fn build_region_view(region: &VisibilityRegion, membership: Option<&LevelMembership<'_>>) -> VisibilityRegionView {
    VisibilityRegionView {
        clusters: region
            .clusters
            .iter()
            .map(|reached| {
                let key = (reached.cluster.bsp, reached.cluster.cluster);
                let (instances, whole) = membership.map_or_else(Default::default, |membership| {
                    let (buckets, objects, whole) = membership.lists(key);
                    let mut instances = buckets.to_vec();
                    instances.extend_from_slice(objects);
                    (instances, whole.to_vec())
                });
                RegionCluster {
                    cluster: key,
                    volumes: region
                        .cluster_volumes(reached)
                        .iter()
                        .map(|volume| ClusterVolume { planes: volume.planes.iter().map(|p| [p.i, p.j, p.k, p.d]).collect() })
                        .collect(),
                    instances,
                    // The scene's own object list is unused: objects are
                    // drawn as instances tagged `OBJECT` (above).
                    objects: Vec::new(),
                    whole,
                }
            })
            .collect(),
    }
}

/// What the portal walk keeps per level beside the scene.
#[derive(Debug, Default)]
pub struct LevelWalk {
    /// The doors' state at rest, read at load (`level_doors`); `None`: every
    /// portal open (Halo 2's `no-way` ones closed).
    pub doors: Option<LevelDoors>,
    /// The object partition, built at the first walk (the scene's objects
    /// do not move in the still view).
    objects: OnceLock<ObjectPartition>,
    index: OnceLock<WalkIndex>,
}

impl LevelWalk {
    /// A walk with the level's door state.
    pub fn with_doors(doors: LevelDoors) -> Self {
        LevelWalk { doors: Some(doors), ..Self::default() }
    }

    /// A walk with its object partition already built.
    #[cfg(any(test, feature = "test-support"))]
    pub fn with_objects(doors: Option<LevelDoors>, objects: ObjectPartition) -> Self {
        LevelWalk { doors, objects: OnceLock::from(objects), ..Self::default() }
    }

    /// The portals the walk may cross.
    pub fn activity<'a>(&'a self, g: &PortalGraph) -> Cow<'a, PortalActivity> {
        match &self.doors {
            Some(doors) => Cow::Borrowed(&doors.activity),
            None => Cow::Owned(PortalActivity::all_open(g)),
        }
    }

    /// The object partition of `scene` in `level`, built once.
    pub fn objects(&self, level: &Level, scene: &Scene) -> &ObjectPartition {
        self.objects.get_or_init(|| level_object_partition(level, scene))
    }

    /// An object instance's location cluster, once the partition is built.
    pub fn object_location(&self, instance: u32) -> Option<ClusterReference> {
        self.objects.get()?.location.get(&instance).copied()
    }
}


/// [`partition_objects`] over the level's leaves and portals.
pub fn level_object_partition(level: &Level, scene: &Scene) -> ObjectPartition {
    let contact = |centre: [f32; 3], radius: f32| {
        blam_sim::objects::objects::sphere_contact_cluster(&level.collision, level.active, centre, radius)
    };
    let retry = ObjectLocationRetry::for_game(level.scenario.game);
    partition_objects(
        scene,
        retry,
        // Halo 3's `object_new` (MCC Sapien `0x14094F080`) looks for the
        // first location before the reconnect's retry. Halo 4 and H2AMP do
        // the same: `object_new` (360 `midnight_tag_debug` X 0x84A2C430,
        // MCC `halo2a_tag_test` 0x140E47120) calls
        // `object_find_initial_location` (X 0x84A502F0, M 0x140E41780):
        // the attached sphere's centre (object +80, which
        // `object_compute_bounding_sphere` X 0x84A487B8 grows over the
        // descendants and widens by 0.1), then
        // `object_placement_find_initial_location` (X 0x84A63B38, M
        // 0x140E29570: `collision_bsp_test_sphere` flags 5 per active BSP,
        // the first leaf), then the position (+100). So ca_ascension's
        // floating rocks and Halo ring, centred in the void beyond the
        // structure, are found from the surfaces their spheres touch.
        // Reach the same: `object_new` (360 `haloreach_tag_debug` X
        // 0x82B3F830; with the placement's location invalid) calls
        // `object_find_initial_location` (X 0x82B660D0, MCC `reach_tag_test`
        // 0x140D45E40): the attached sphere's centre (object +48, which
        // `object_compute_bounding_sphere` X 0x82B5F4D0 grows over the
        // descendants and widens by 0.1), then
        // `object_placement_find_initial_location` (X 0x82BD9B18, M
        // 0x140D32630: `collision_bsp_test_sphere` flags 5 per active BSP
        // in lowest-bit order, the first surface's
        // `surface_leaf_indices[0]`), then the position (+68). So
        // 45_aftship's hall doors, centred just outside the hull, are found
        // from the hull their spheres touch.
        // ODST the same: `object_new` (MCC Sapien 0x1409EA890) calls
        // `object_find_initial_location` (0x1409E6A30: the centre +44, then
        // `object_placement_find_initial_location` 0x1409FB400, then the
        // position +80).
        retry.finds_by_contact().then_some(&contact as &dyn Fn([f32; 3], f32) -> Option<ClusterReference>),
        &|p| level.collision.cluster_at(level.active, engine_point(p)),
        &|start, centre, radius, max| structure_clusters_in_sphere(&level.portals, start, engine_point(centre), radius, max),
    )
}

/// The object partition of `scene`: every instance tagged `OBJECT` (not the
/// rig's, not the sky's; its own location cluster aside), grouped by its object
/// pick id (an instance without one stands alone). A group's sphere holds
/// its instances' spheres and its position is its first instance's origin;
/// the groups are located and listed by blam-sim's
/// `cluster_partitions::partition_object_groups` (`locate`, `retry`,
/// `reach`, `contact`).
///
/// With `contact` (a sphere's contact cluster,
/// `blam_sim::objects::objects::sphere_contact_cluster`), Halo 3's rule: an
/// instance of a scene object goes with its ultimate parent, whose
/// [`crate::render::render_objects::attached_sphere`] locates and lists the
/// group (`object_reconnect_to_map`, MCC Sapien `0x140951580`), and the
/// group is first located as `object_find_initial_location`
/// (`0x14094B5E0`) does, before `retry`. A cannon whose centre is buried
/// in the ground is so found from the ground it stands on.
pub fn partition_objects(
    scene: &Scene,
    retry: ObjectLocationRetry,
    contact: Option<&dyn Fn([f32; 3], f32) -> Option<ClusterReference>>,
    locate: &dyn Fn([f32; 3]) -> Option<ClusterReference>,
    reach: &dyn Fn(ClusterReference, [f32; 3], f32, usize) -> Vec<ClusterReference>,
) -> ObjectPartition {
    let mut groups: Vec<ObjectGroup> = Vec::new();
    // Keyed by the object pick, or (Halo 3) by the ultimate parent.
    let mut by_object: HashMap<(bool, u32), usize> = HashMap::new();
    let attached = contact.map(|_| crate::render::render_objects::AttachedBounds::of(scene));
    for (index, instance) in scene.instances.iter().enumerate() {
        // An object's cluster (Halo 3's location cluster, which its
        // lighting and cubemap read) does not confine it: the game lists an
        // object in every cluster its sphere reaches
        // (`cluster_partition_reconnect`), so a door leaf on a closed portal
        // still draws from the near side.
        if !instance.tags.intersects(DrawableTags::OBJECT) || instance.tags.intersects(DrawableTags::RIG.union(DrawableTags::SKY)) {
            continue;
        }
        if let Some((root, sphere, position)) = attached.as_ref().and_then(|a| a.root_of(scene, instance.pick)) {
            match by_object.get(&(true, root)) {
                Some(&g) => groups[g].instances.push(index as u32),
                None => {
                    by_object.insert((true, root), groups.len());
                    groups.push(ObjectGroup { sphere, position, instances: vec![index as u32] });
                }
            }
            continue;
        }
        let Some(sphere) = instance_sphere(scene, index as u32) else { continue };
        let group = match instance.pick.decode() {
            PickedKind::Object(object) => by_object.get(&(false, object)).copied(),
            _ => None,
        };
        match group {
            Some(g) => {
                groups[g].sphere = merge_spheres(groups[g].sphere, sphere);
                groups[g].instances.push(index as u32);
            }
            None => {
                if let PickedKind::Object(object) = instance.pick.decode() {
                    by_object.insert((false, object), groups.len());
                }
                let t = &instance.transform;
                groups.push(ObjectGroup { sphere, position: [t[9], t[10], t[11]], instances: vec![index as u32] });
            }
        }
    }
    partition_object_groups(groups, retry, contact, locate, reach)
}

#[cfg(test)]
mod tests_level {
    use super::*;
    use crate::render::render::{level_animates, scene_at};
    use crate::render::render_debug_structure::DebugColour;
    use blam_sim::structures::cluster_partitions::MAXIMUM_CLUSTERS_PER_OBJECT;
    use blam_tags::math::RealPoint3d;

    /// The scene at a time shares the level's meshes and materials and sets
    /// only the view's time; the level's own is untouched.
    #[test]
    fn a_scene_at_a_time_differs_only_in_its_time() {
        use crate::render::render_instance::PickId;
        let scene = Scene {
            meshes: vec![unit_mesh()],
            instances: vec![placed([1.0, 2.0, 3.0], DrawableTags::STRUCTURE, PickId::NONE, Some((0, 1)))],
            ..Scene::default()
        };
        let later = scene_at(&scene, 4.5);
        assert_eq!(later.constants.view.time, 4.5);
        assert_eq!(scene.constants.view.time, 0.0, "the level's own scene keeps its moment");
        assert_eq!(later.constants.view.exposure, scene.constants.view.exposure);
        assert!(Arc::ptr_eq(&later.meshes[0].desc.vertices, &scene.meshes[0].desc.vertices), "the meshes are shared (the caches key them by address)");
        assert_eq!(later.instances.len(), 1);
        assert_eq!(later.instances[0].transform, scene.instances[0].transform);
        // Control: two times give two view times.
        assert_ne!(scene_at(&scene, 1.0).constants.view.time, scene_at(&scene, 2.0).constants.view.time);
    }

    /// A level with no game frame, and every debug colouring, is still.
    #[test]
    fn debug_colourings_and_frameless_levels_do_not_animate() {
        let scene = door_scene(Scene::default());
        for colour in DebugColour::ALL {
            assert!(!level_animates(&scene, colour), "{colour:?}");
        }
    }

    #[test]
    fn the_centre_ray_is_forward_and_the_edge_leans_by_the_half_angle() {
        let camera = FlyingCamera { position: engine_point([1.0, 2.0, 3.0]), yaw: 0.8, pitch: -0.3, fov_y: 1.0, speed: 1.0 };
        use blam_tags::math::real_math::dot;
        let size = [300, 200];
        let (origin, dir) = camera_ray(&camera, size, [0.0, 0.0]);
        assert_eq!(origin, [1.0, 2.0, 3.0]);
        assert!((dot(dir, camera.forward()) - 1.0).abs() < 1e-5);
        let (_, edge) = camera_ray(&camera, size, [1.0, 0.0]);
        let r = camera.right();
        assert!((dot(edge, r) / dot(edge, camera.forward()) - tan_half(&camera, size)[0]).abs() < 1e-4);
        assert!((tan_half(&camera, size)[0] / tan_half(&camera, size)[1] - 1.5).abs() < 1e-5);
    }

    /// A unit box mesh (sphere radius √3).
    fn unit_mesh() -> crate::render::render_mesh::MeshEntry {
        use blam_tags::math::real_math::Aabb;
        use crate::render::render_mesh::MeshDesc;
        use crate::render::render_mesh::MeshEntry;
        use crate::rasterizer::rasterizer_vertex_definitions::VertexLayout;
        MeshEntry {
            desc: MeshDesc {
                layout: VertexLayout::plain(),
                vertices: std::sync::Arc::from(vec![0u8; 32]),
                indices: std::sync::Arc::from(vec![0u32; 3]),
                parts: Vec::new(),
                streams: Vec::new(),
                bounds: Aabb { min: [-1.0; 3], max: [1.0; 3] },
            },
        }
    }

    fn placed(at: [f32; 3], tags: DrawableTags, pick: crate::render::render_instance::PickId, cluster: Option<(u8, u16)>) -> crate::render::render_instance::Instance {
        use blam_sim::visibility::visibility_collection::FadeRange;
        use crate::render::render_instance::{Instance, InstanceLighting};
        use crate::render::render_mesh::MeshId;
        Instance {
            mesh: MeshId(0),
            transform: blam_tags::math::matrix_math::translation(at),
            lighting: InstanceLighting::None,
            cubemap: None,
            fade: FadeRange::default(),
            cluster,
            tags,
            pick,
        }
    }

    /// Cluster `floor(x)` of BSP 0 within |y| < 10 and z ≥ 0.
    fn strip_locate(p: [f32; 3]) -> Option<ClusterReference> {
        (p[1].abs() < 10.0 && p[2] >= 0.0 && p[0] >= 0.0).then(|| ClusterReference { bsp: 0, cluster: p[0].floor() as u16 })
    }

    /// The clusters `floor(c − r) ..= floor(c + r)` along x.
    fn strip_reach(_start: ClusterReference, c: [f32; 3], r: f32, max: usize) -> Vec<ClusterReference> {
        let (lo, hi) = ((c[0] - r).floor().max(0.0) as u16, (c[0] + r).floor() as u16);
        (lo..=hi).map(|cluster| ClusterReference { bsp: 0, cluster }).take(max).collect()
    }

    fn listed(p: &ObjectPartition, cluster: u16) -> Vec<u32> {
        p.clusters.get(&(0, cluster)).cloned().unwrap_or_default()
    }

    /// An object's instances share one sphere and its clusters; a lone
    /// object instance stands alone; one outside the map is listed nowhere;
    /// one a little under the floor is found by the sink retry; the rig's,
    /// the sky's and clustered structure are not objects, and an object's
    /// own location cluster does not keep it out.
    #[test]
    fn objects_join_every_cluster_their_sphere_reaches() {
        use crate::render::render_instance::PickId;
        let object = DrawableTags::OBJECT;
        let build = |second: PickId| Scene {
            meshes: vec![unit_mesh()],
            instances: vec![
                placed([2.5, 0.0, 0.0], object, PickId::object(1), None),   // 0: object 1
                placed([6.5, 0.0, 0.0], object, second, None),              // 1: object 1
                placed([20.5, 0.0, 0.0], object, PickId::NONE, None),       // 2: alone
                placed([2.5, 50.0, 0.0], object, PickId::object(2), None),  // 3: outside
                placed([30.5, 0.0, -0.1], object, PickId::object(3), None), // 4: under the floor
                placed([2.5, 0.0, 0.0], DrawableTags::SHADOW_CASTER, PickId::object(1), None),
                placed([2.5, 0.0, 0.0], DrawableTags::STRUCTURE, PickId::object(4), Some((0, 2))),
                placed([2.5, 0.0, 0.0], object.union(DrawableTags::SKY), PickId::object(5), None),
                placed([12.5, 0.0, 0.0], object, PickId::object(6), Some((0, 12))), // 8: Halo 3's location cluster
            ],
            ..Scene::default()
        };
        let p = partition_objects(&build(PickId::object(1)), ObjectLocationRetry::SoftSurfaceSink, None, &strip_locate, &strip_reach);
        assert_eq!((p.objects, p.outside, p.overflowed), (5, 1, 0));
        // Object 1's sphere holds both boxes: centre 4.5, radius 2 + √3.
        for cluster in 0..=8 {
            assert_eq!(listed(&p, cluster), vec![0, 1], "cluster {cluster}");
        }
        assert!(listed(&p, 9).is_empty());
        assert_eq!(p.location.get(&0), Some(&ClusterReference { bsp: 0, cluster: 4 }));
        assert_eq!(listed(&p, 20), vec![2]);
        assert!(listed(&p, 17).is_empty() && listed(&p, 23).is_empty());
        assert!(strip_locate([30.5, 0.0, -0.1]).is_none(), "the centre itself is in no cluster");
        assert_eq!(listed(&p, 30), vec![4], "found 0.2 higher");
        assert!(!p.clusters.values().flatten().any(|i| [3, 5, 6, 7].contains(i)));
        // An object with its own location cluster (Deadlock's closed gate
        // in cluster 14) is listed wherever its sphere reaches, not only
        // there: 12.5 ± √3 is clusters 10 to 14.
        for cluster in 10..=14 {
            assert_eq!(listed(&p, cluster), vec![8], "cluster {cluster}");
        }
        assert!(listed(&p, 9).is_empty() && listed(&p, 15).is_empty());
        // Disagreeing twin: as two objects, the first box no longer reaches
        // cluster 8.
        let q = partition_objects(&build(PickId::object(9)), ObjectLocationRetry::SoftSurfaceSink, None, &strip_locate, &strip_reach);
        assert_eq!(q.objects, 6);
        assert_eq!(listed(&q, 8), vec![1]);
        assert_eq!(listed(&q, 0), vec![0]);
    }

    /// Halo CE and Halo 2 locate an object whose sphere centre is in no
    /// cluster from its position (cyclotron's elevator: the model's sphere
    /// centre sits under the shaft's floor, its origin in the shaft); the
    /// control, the soft-surface retry 0.2 up the centre, still finds
    /// nothing and lists the object nowhere.
    #[test]
    fn an_object_is_located_from_its_position_when_its_centre_is_outside() {
        use blam_tags::math::real_math::Aabb;
        use crate::render::render_mesh::MeshDesc;
        use crate::render::render_mesh::MeshEntry;
        use crate::render::render_instance::PickId;
        use crate::rasterizer::rasterizer_vertex_definitions::VertexLayout;
        // A box 2 under its origin: centre z −2, radius √3.
        let sunk = MeshEntry {
            desc: MeshDesc {
                layout: VertexLayout::plain(),
                vertices: std::sync::Arc::from(vec![0u8; 32]),
                indices: std::sync::Arc::from(vec![0u32; 3]),
                parts: Vec::new(),
                streams: Vec::new(),
                bounds: Aabb { min: [-1.0, -1.0, -3.0], max: [1.0, 1.0, -1.0] },
            },
        };
        let scene = Scene { meshes: vec![sunk], instances: vec![placed([30.5, 0.0, 0.5], DrawableTags::OBJECT, PickId::object(0), None)], ..Scene::default() };
        assert!(strip_locate([30.5, 0.0, -1.5]).is_none() && strip_locate([30.5, 0.0, -1.3]).is_none(), "the centre and 0.2 above it are outside");
        let p = partition_objects(&scene, ObjectLocationRetry::Position, None, &strip_locate, &strip_reach);
        assert_eq!((p.objects, p.outside), (1, 0));
        assert_eq!(p.location.get(&0), Some(&ClusterReference { bsp: 0, cluster: 30 }));
        for cluster in 28..=32 {
            assert_eq!(listed(&p, cluster), vec![0], "cluster {cluster}");
        }
        let control = partition_objects(&scene, ObjectLocationRetry::SoftSurfaceSink, None, &strip_locate, &strip_reach);
        assert_eq!((control.objects, control.outside), (1, 1));
        assert!(control.clusters.is_empty());
    }

    #[test]
    fn an_object_touching_too_many_clusters_keeps_the_first_256() {
        use crate::render::render_instance::PickId;
        let scene = Scene { meshes: vec![unit_mesh()], instances: vec![placed([0.5, 0.0, 0.0], DrawableTags::OBJECT, PickId::object(0), None)], ..Scene::default() };
        let wide = |_: ClusterReference, _: [f32; 3], _: f32, max: usize| -> Vec<ClusterReference> {
            (0..1000u16).map(|cluster| ClusterReference { bsp: 0, cluster }).take(max).collect()
        };
        let p = partition_objects(&scene, ObjectLocationRetry::SoftSurfaceSink, None, &strip_locate, &wide);
        assert_eq!(p.overflowed, 1);
        assert_eq!(p.clusters.len(), MAXIMUM_CLUSTERS_PER_OBJECT);
        let narrow = partition_objects(&scene, ObjectLocationRetry::SoftSurfaceSink, None, &strip_locate, &strip_reach);
        assert_eq!(narrow.overflowed, 0, "control");
    }

    /// A six-cluster tunnel along +x (Halo 3's portal facing: the normal
    /// points into the front, higher cluster), portal 2 a door of device 77.
    fn door_tunnel() -> PortalGraph {
        use blam_tags::game::GameFamily;
        use blam_sim::visibility::visibility_collection::{BspPortals, ClusterPortals, Portal, PortalFlags};
        use blam_sim::visibility::visibility_portal_activation::DoorPortals;
        let mut b = BspPortals { index: 0, ..BspPortals::default() };
        for _ in 0..6 {
            b.clusters.push(ClusterPortals { attached_sky: None, visible_sky: None, ..ClusterPortals::default() });
        }
        for i in 0..5usize {
            let x0 = i as f32 + 1.0;
            let v = |y: f32, z: f32| RealPoint3d { x: x0, y, z };
            b.portals.push(Portal {
                back: i as u16,
                front: i as u16 + 1,
                plane: blam_tags::math::RealPlane3d { i: 1.0, j: 0.0, k: 0.0, d: x0 },
                vertices: vec![v(-1.0, -1.0), v(1.0, -1.0), v(1.0, 1.0), v(-1.0, 1.0)],
                flags: PortalFlags { door: i == 2, ..PortalFlags::default() },
                centroid: v(0.0, 0.0),
                radius: 2f32.sqrt(),
            });
            b.clusters[i].portals.push(i as u16);
            b.clusters[i + 1].portals.push(i as u16);
        }
        let mut g = PortalGraph { family: Some(GameFamily::Halo3), bsps: vec![b], ..PortalGraph::default() };
        g.doors.push(DoorPortals { bsp: 0, portals: vec![2], device_id: Some(77) });
        g
    }

    fn door_scene(scene: Scene) -> LevelScene {
        LevelScene {
            scene,
            meshes: Vec::new(),
            origins: Vec::new(),
            material_base: Vec::new(),
            cluster_counts: vec![(0, 6)],
            bucket_instances: Default::default(),
            halo3: None,
            reach: None,
            halo4: None,
            halo2: None,
            ce: None,
            walk: LevelWalk::default(),
            cloth: Default::default(),
        }
    }

    /// The walk from cluster 0 crosses only the portals the door state
    /// leaves open, and draws an object through its partition: behind a
    /// door at rest closed it is hidden, behind the same door open it is
    /// drawn, and without the partition (the old empty object list) it is
    /// not drawn even with the door open.
    #[test]
    fn a_closed_door_hides_the_object_behind_it() {
        use blam_tags::game::GameFamily;
        use blam_sim::visibility::visibility_doors_level::{LevelMachine, level_doors_from};
        use crate::render::render_instance::PickId;
        let g = door_tunnel();
        let scene = door_scene(Scene {
            meshes: vec![unit_mesh()],
            instances: vec![placed([5.5, 0.0, 0.0], DrawableTags::OBJECT, PickId::object(0), None)],
            ..Scene::default()
        });
        let locate = |p: [f32; 3]| (p[0] >= 0.0 && p[0] < 6.0).then(|| ClusterReference { bsp: 0, cluster: p[0].floor() as u16 });
        let partition = partition_objects(&scene.scene, ObjectLocationRetry::SoftSurfaceSink, None, &locate, &|start, c, r, max| structure_clusters_in_sphere(&g, start, engine_point(c), r, max));
        assert!(!listed(&partition, 5).is_empty() && listed(&partition, 2).is_empty(), "{:?}", partition.clusters);
        let camera = FlyingCamera { position: engine_point([0.5, 0.0, 0.0]), yaw: 0.0, pitch: 0.0, fov_y: std::f32::consts::FRAC_PI_2, speed: 1.0 };
        let size = [1280, 720];
        let machine = |position: f32| LevelMachine {
            created: 0,
            placement: 0,
            unique_id: 77,
            position,
            center: engine_point([3.0, 0.0, 0.0]),
            radius: 1.0,
            door: true,
            cluster: Some(ClusterReference { bsp: 0, cluster: 2 }),
        };
        let draws = |walk: &LevelWalk, partition: &ObjectPartition| {
            let activity = walk.activity(&g);
            let region = visibility_build_region(&g, &VisibilityRules::for_family(GameFamily::Halo3), &walk_projection(&camera, size), ClusterReference { bsp: 0, cluster: 0 }, &activity);
            let seen = cull(&scene.scene, &camera.view(size), Some(&region_view(&region, &scene, partition)));
            (region.clusters.len(), seen.instances.iter().any(|(i, _)| *i == 0))
        };
        let closed = LevelWalk::with_doors(level_doors_from(&g, vec![machine(0.0)], Vec::new()));
        let open = LevelWalk::with_doors(level_doors_from(&g, vec![machine(1.0)], Vec::new()));
        assert_eq!(draws(&closed, &partition), (3, false), "the door at rest closed stops the walk at cluster 2");
        assert_eq!(draws(&open, &partition), (6, true), "open, the object is drawn through its cluster");
        assert_eq!(draws(&open, &ObjectPartition::default()), (6, false), "control: no partition, no object");
        // Without door state every portal is open.
        assert_eq!(draws(&LevelWalk::default(), &partition), (6, true));
        assert_eq!(*LevelWalk::default().activity(&g), PortalActivity::all_open(&g));
        assert_ne!(*closed.activity(&g), PortalActivity::all_open(&g));
        // The partition built once answers the object's location.
        let built = LevelWalk::with_objects(None, partition.clone());
        assert_eq!(built.object_location(0), partition.location.get(&0).copied());
        assert!(built.object_location(0).is_some() && LevelWalk::default().object_location(0).is_none());
    }
}
