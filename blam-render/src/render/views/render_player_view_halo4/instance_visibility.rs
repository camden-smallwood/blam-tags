//! Which placed pieces of the structure a view draws in Halo 4 and Halo 2
//! Anniversary (Halo 4 tag_test 0x14077D4F0, Halo 2 Anniversary Sapien
//! 0x140B480C0).
//!
//! The walk finds the pieces that the visible clusters list. The games ask the
//! instance groups of those clusters instead, with all six planes of each volume
//! a cluster is seen through, and take the pieces of the groups that are hit, in
//! that order ([`InstanceCollector`]). [`InstanceVisibility::arrange`] puts that
//! answer in the place of the walk's.
//!
//! No group ever gives way to its stand-ins as a whole. Each piece fades by its
//! own distance (Halo 4 Sapien 0x140495D10, Halo 2 Anniversary 0x140496E00), and
//! its imposter draws what it leaves.
//!
//! What the groups do not speak for keeps the walk's answer: a piece in no group,
//! one whose group a cluster that lists the piece does not know (the groups are
//! older than the clusters), and one that an edit has touched.

use std::sync::Arc;

use blam_sim::render::render_view::View;
use blam_sim::scenario::scenario_constants::BspIndex;
use blam_sim::scenario::scenario_zone_state::Level;
use blam_sim::structures::instance_collector::{CollectorRules, InstanceCollector};
use blam_sim::structures::structure_instance_group_visibility_reach::CollectorView;
use blam_sim::structures::structure_instance_groups_halo4::InstanceGroups;
use blam_sim::structures::structures::StructureBspModel;
use blam_sim::visibility::visibility_collection::{VisibilityRegion, VisibleCluster};
use blam_tags::math::real_math::BoundingSphere;

use crate::render::render_instance::InstanceTable;
use crate::render::render_structure::{InstanceOrigin, StructureCluster, StructureLayer};
use crate::render::render_visibility::VisibleSet;

/// The pieces of a level that are found through their groups.
#[derive(Default)]
pub(super) struct InstanceVisibility {
    bsps: Vec<GroupedBsp>,
    /// By scene slot; `None` for all that is not found through a group.
    pieces: Vec<Option<Piece>>,
}

/// A BSP whose groups fit its instances and clusters.
struct GroupedBsp {
    index: BspIndex,
    structure: Arc<StructureBspModel>,
    groups: Arc<InstanceGroups>,
    /// `(instance, scene slot)` of its pieces, ascending.
    slots: Vec<(u16, u32)>,
}

#[derive(Debug, Clone, Copy)]
struct Piece {
    /// Into [`InstanceVisibility::bsps`].
    bsp: usize,
    /// `world bounding sphere` of the tag: what the game measures the distance
    /// of a piece to.
    sphere: BoundingSphere,
}

impl InstanceVisibility {
    pub(super) fn new(level: &Level, structure: &StructureLayer) -> Self {
        let bsps = level.bsps.iter().filter_map(|bsp| Some((bsp.index, &bsp.structure, bsp.instance_groups.as_ref()?)));
        Self::of(bsps, &structure.origins.instances, &structure.clusters)
    }

    fn of<'a>(
        bsps: impl Iterator<Item = (BspIndex, &'a Arc<StructureBspModel>, &'a Arc<InstanceGroups>)>,
        origins: &[InstanceOrigin],
        clusters: &[StructureCluster],
    ) -> Self {
        let mut out = Self::default();
        for (index, structure, groups) in bsps {
            if groups.groups.is_empty()
                || groups.instance_group.len() != structure.instances.len()
                || groups.cluster_groups.len() != structure.clusters.len()
            {
                continue;
            }
            let instance_at = |slot: u32| match origins.get(slot as usize) {
                Some(&InstanceOrigin::Instance { bsp, index: instance }) if bsp == index => Some(instance),
                _ => None,
            };
            let group_of = |instance: u16| groups.instance_group.get(usize::from(instance)).copied().flatten();

            // Dropping what a query does not find is only right where the groups
            // of a cluster hold everything the cluster lists.
            let mut fits = vec![true; structure.instances.len()];
            for cluster in clusters.iter().filter(|cluster| cluster.cluster.bsp == index) {
                let known = groups.cluster_groups.get(usize::from(cluster.cluster.cluster)).map_or(&[][..], Vec::as_slice);
                for instance in cluster.instances.iter().filter_map(|slot| instance_at(*slot)) {
                    if let (Some(group), Some(fits)) = (group_of(instance), fits.get_mut(usize::from(instance))) {
                        *fits &= known.contains(&group);
                    }
                }
            }

            let mut slots = Vec::new();
            for slot in 0..origins.len() as u32 {
                let Some(instance) = instance_at(slot) else { continue };
                let Some(info) = structure.instances.get(usize::from(instance)) else { continue };
                let of_a_group = group_of(instance)
                    .and_then(|group| groups.groups.get(usize::from(group)))
                    .is_some_and(|group| group.instances.contains(&instance));
                let center = info.world_sphere_center;
                let sphere = BoundingSphere { center: [center.x, center.y, center.z], radius: info.world_sphere_radius };
                let measurable = sphere.radius.is_finite() && sphere.center.iter().all(|at| at.is_finite());
                if !of_a_group || !fits[usize::from(instance)] || !measurable {
                    continue;
                }
                slots.push((instance, slot));
                if out.pieces.len() <= slot as usize {
                    out.pieces.resize(slot as usize + 1, None);
                }
                out.pieces[slot as usize] = Some(Piece { bsp: out.bsps.len(), sphere });
            }
            if !slots.is_empty() {
                slots.sort_unstable();
                out.bsps.push(GroupedBsp { index, structure: structure.clone(), groups: groups.clone(), slots });
            }
        }
        out
    }

    /// Replaces the pieces that `set` has from the walk of `region` by those that
    /// their groups find, with their fades. A BSP that cannot be asked keeps the
    /// walk's, and so does everything when the walk stopped early.
    pub(super) fn arrange(&self, instances: &InstanceTable, region: &VisibilityRegion, view: &View, set: &mut VisibleSet) {
        if region.overflowed || !view.position.iter().all(|at| at.is_finite()) {
            return;
        }
        let found: Vec<Option<Vec<u16>>> = self.bsps.iter().map(|bsp| bsp.collect(region, view)).collect();
        if found.iter().all(Option::is_none) {
            return;
        }
        // A row that an edit wrote no longer stands where its group has it.
        let piece_at = |slot: u32| {
            let piece = self.pieces.get(slot as usize).copied().flatten()?;
            (found[piece.bsp].is_some() && instances.row_revision(slot) == 0).then_some(piece)
        };

        let before = std::mem::take(set);
        set.parts = before.parts;
        set.instances = before.instances;
        set.occluder_filter = before.occluder_filter;
        set.instances.retain(|(slot, _)| piece_at(*slot).is_none());
        for (bsp, found) in self.bsps.iter().zip(&found) {
            for &instance in found.iter().flatten() {
                for slot in bsp.slots_of(instance) {
                    let Some(piece) = piece_at(slot) else { continue };
                    let fade = instances.get(slot).fade.drawn(view, &piece.sphere);
                    if fade > 0.0 {
                        set.instances.push((slot, fade));
                    }
                }
            }
        }
    }
}

impl GroupedBsp {
    fn slots_of(&self, instance: u16) -> impl Iterator<Item = u32> + '_ {
        let first = self.slots.partition_point(|(other, _)| *other < instance);
        self.slots[first..].iter().take_while(move |(other, _)| *other == instance).map(|(_, slot)| *slot)
    }

    /// The instances that the volumes of `region` reach, each once, in the order
    /// the game reaches them. `None`: a cluster of the region is not one of this
    /// BSP, or its volumes are not complete.
    fn collect(&self, region: &VisibilityRegion, view: &View) -> Option<Vec<u16>> {
        let reached = || region.clusters.iter().filter(|reached| reached.cluster.bsp == self.index);
        if !reached().copied().all(|reached| self.can_ask(region, reached)) {
            return None;
        }
        // Spheres are asked by no distance, and no group is left out: these
        // throttles have no `disable decorator type instances`, and the query
        // asks no flag of a group (Halo 4 Sapien 0x140B439C0, H2A 0x140B480C0).
        let camera = CollectorView { camera: view.position, distance_scale: 1.0, flag_mask: 0 };
        let mut collector = InstanceCollector::new(&self.structure, CollectorRules::Spheres(&self.groups), camera);
        for reached in reached() {
            let volumes: Vec<Vec<[f32; 4]>> = region
                .cluster_volumes(reached)
                .iter()
                .map(|volume| volume.planes.iter().map(|plane| [plane.i, plane.j, plane.k, plane.d]).collect())
                .collect();
            collector.collect_cluster(reached.cluster.cluster, &volumes);
        }
        Some(collector.finish().instances)
    }

    fn can_ask(&self, region: &VisibilityRegion, reached: VisibleCluster) -> bool {
        let volumes = region.cluster_volumes(&reached);
        usize::from(reached.cluster.cluster) < self.structure.clusters.len()
            && !volumes.is_empty()
            && volumes.len() == usize::from(reached.volume_count)
            && volumes.iter().flat_map(|volume| &volume.planes).all(|plane| [plane.i, plane.j, plane.k, plane.d].iter().all(|part| part.is_finite()))
    }
}

#[cfg(test)]
mod tests {
    use blam_sim::camera::camera_rules::CameraRules;
    use blam_sim::camera::flying_camera::FlyingCamera;
    use blam_sim::structures::structure_bsp_constants::ClusterReference;
    use blam_sim::structures::structure_instance_groups_halo4::InstanceGroup;
    use blam_sim::structures::structures::{InstanceInfo, MeshInfo, StructureClusterInfo};
    use blam_sim::visibility::visibility_collection::FadeRange;
    use blam_sim::visibility::visibility_projections_and_volumes::VisibilityVolume;
    use blam_tags::game::GameId;
    use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
    use blam_tags::math::{RealPlane3d, RealPoint3d};

    use super::*;
    use crate::render::render_instance::{DrawableTags, Instance, InstanceLighting, PartChoice, PickId};
    use crate::render::render_layer_filter::Layer;
    use crate::render::render_mesh::MeshId;

    const BSP: BspIndex = 0;

    fn plane(i: f32, j: f32, k: f32, d: f32) -> RealPlane3d {
        RealPlane3d { i, j, k, d }
    }

    /// Along x from `near` to `far`, one unit to each side.
    fn volume(near: f32, far: f32) -> VisibilityVolume {
        let planes = [
            plane(0.0, -1.0, 0.0, 1.0),
            plane(0.0, 1.0, 0.0, 1.0),
            plane(0.0, 0.0, -1.0, 1.0),
            plane(0.0, 0.0, 1.0, 1.0),
            plane(-1.0, 0.0, 0.0, -near),
            plane(1.0, 0.0, 0.0, far),
        ];
        VisibilityVolume { planes, ..VisibilityVolume::default() }
    }

    fn region(volumes: Vec<VisibilityVolume>) -> VisibilityRegion {
        let cluster = VisibleCluster { cluster: ClusterReference { bsp: BSP, cluster: 0 }, first_volume: 0, volume_count: volumes.len() as u16 };
        VisibilityRegion { clusters: vec![cluster], volumes, overflowed: false }
    }

    fn view() -> View {
        FlyingCamera::default().view(&CameraRules::HALO4, [1280, 720])
    }

    /// Pieces along x, one cluster that lists them all and the groups `groups`,
    /// of which the cluster knows the first `known`.
    struct Level {
        structure: Arc<StructureBspModel>,
        groups: Arc<InstanceGroups>,
        rows: InstanceTable,
    }

    impl Level {
        /// `at`: place, radius and the distance past which the piece is gone.
        fn new(at: &[(f32, f32, Option<f32>)], groups: &[&[u16]], known: usize) -> Self {
            let mut structure = StructureBspModel::empty(GameId::Halo4, 0);
            let point = |x| RealPoint3d { x, y: 0.0, z: 0.0 };
            structure.instances = at
                .iter()
                .map(|&(x, radius, _)| InstanceInfo { world_sphere_center: point(x), world_sphere_radius: radius, ..InstanceInfo::default() })
                .collect();
            structure.meshes = vec![MeshInfo::default()];
            structure.clusters = vec![StructureClusterInfo { mesh: Some(0), ..StructureClusterInfo::default() }];

            let mut instance_group = vec![None; at.len()];
            let mut made = Vec::new();
            for (group, members) in (0u16..).zip(groups) {
                members.iter().for_each(|&member| instance_group[usize::from(member)] = Some(group));
                let ends = |end: f32| members.iter().map(move |&member| (at[usize::from(member)].0, end * at[usize::from(member)].1));
                let low = ends(-1.0).map(|(x, radius)| x + radius).fold(f32::MAX, f32::min);
                let high = ends(1.0).map(|(x, radius)| x + radius).fold(f32::MIN, f32::max);
                made.push(InstanceGroup {
                    center: point((low + high) / 2.0),
                    radius: (high - low) / 2.0,
                    cluster_count: 1,
                    decorator_type: false,
                    maximum_imposter_distance: 0.0,
                    minimum_centrifugal_distance: 0.0,
                    instances: members.to_vec(),
                });
            }
            let cluster_groups = vec![(0..known as u16).collect()];
            let groups = InstanceGroups { groups: made, cluster_groups, instance_group };
            let rows = at
                .iter()
                .map(|&(_, _, gone)| Instance {
                    mesh: MeshId(0),
                    transform: IDENTITY_TRANSFORM,
                    lighting: InstanceLighting::None,
                    cubemap: None,
                    fade: gone.map_or_else(FadeRange::default, |gone| FadeRange::transition_lod(gone, 1.0)),
                    cluster: None,
                    tags: DrawableTags::INSTANCE,
                    pick: PickId::NONE,
                    object: None,
                    parts: PartChoice::All,
                    layer: Layer::Instances,
                })
                .collect();
            Self { structure: Arc::new(structure), groups: Arc::new(groups), rows: InstanceTable::from_rows(rows) }
        }

        /// The slots of the pieces that a view draws after the walk found all.
        fn drawn(&self, region: &VisibilityRegion) -> Vec<u32> {
            let count = self.structure.instances.len() as u16;
            let origins: Vec<_> = (0..count).map(|index| InstanceOrigin::Instance { bsp: BSP, index }).collect();
            let everything: Vec<u32> = (0..u32::from(count)).collect();
            let cluster = StructureCluster { cluster: ClusterReference { bsp: BSP, cluster: 0 }, parts: Vec::new(), instances: everything.clone() };
            let pieces = InstanceVisibility::of([(BSP, &self.structure, &self.groups)].into_iter(), &origins, &[cluster]);
            let mut set = VisibleSet::new(everything.into_iter().map(|slot| (slot, 1.0)).collect(), Vec::new());
            pieces.arrange(&self.rows, region, &view(), &mut set);
            set.instances.iter().map(|(slot, _)| *slot).collect()
        }
    }

    /// The far plane counts like the sides, and a group that is hit in part gives
    /// only the pieces that are hit themselves.
    #[test]
    fn all_six_planes_leave_pieces_out() {
        let level = Level::new(&[(5.0, 0.5, None), (15.0, 0.5, None), (25.0, 0.5, None)], &[&[0, 1], &[2]], 2);
        assert_eq!(level.drawn(&region(vec![volume(1.0, 10.0)])), [0]);
        assert_eq!(level.drawn(&region(vec![volume(12.0, 30.0)])), [2, 1], "a group inside comes before one that is cut");
    }

    /// A group cut by one volume is asked again through the next.
    #[test]
    fn a_later_volume_adds_the_rest_of_a_group() {
        let level = Level::new(&[(5.0, 0.5, None), (15.0, 0.5, None)], &[&[0, 1]], 1);
        assert_eq!(level.drawn(&region(vec![volume(1.0, 10.0), volume(10.0, 20.0)])), [0, 1]);
    }

    /// Past its own distance a piece is gone, and its neighbor in the group stays.
    #[test]
    fn each_piece_fades_by_its_own_distance() {
        let level = Level::new(&[(100.0, 0.5, Some(10.0)), (101.0, 0.5, None)], &[&[0, 1]], 1);
        assert_eq!(level.drawn(&region(vec![volume(1.0, 200.0)])), [1]);
    }

    #[test]
    fn a_walk_that_cannot_be_asked_keeps_its_pieces() {
        let level = Level::new(&[(5.0, 0.5, None), (15.0, 0.5, None)], &[&[0, 1]], 1);
        let near = || region(vec![volume(1.0, 10.0)]);
        assert_eq!(level.drawn(&near()), [0]);
        assert_eq!(level.drawn(&VisibilityRegion { overflowed: true, ..near() }), [0, 1], "the walk stopped early");
        let mut fewer = near();
        fewer.clusters[0].volume_count = 2;
        assert_eq!(level.drawn(&fewer), [0, 1], "a volume is missing");
        let mut broken = near();
        broken.volumes[0].planes[5].d = f32::NAN;
        assert_eq!(level.drawn(&broken), [0, 1], "a plane is no plane");
        let mut elsewhere = near();
        elsewhere.clusters[0].cluster.cluster = 7;
        assert_eq!(level.drawn(&elsewhere), [0, 1], "the BSP has no such cluster");
    }

    /// Groups that do not hold what the clusters list say nothing of it.
    #[test]
    fn pieces_outside_the_groups_keep_the_walks_answer() {
        let pieces = [(5.0, 0.5, None), (15.0, 0.5, None)];
        let near = region(vec![volume(1.0, 10.0)]);
        assert_eq!(Level::new(&pieces, &[&[0]], 1).drawn(&near), [1, 0], "in no group");
        assert_eq!(Level::new(&pieces, &[&[0], &[1]], 1).drawn(&near), [1, 0], "the cluster does not know its group");
    }

    /// Test support for the camera-path pop reproduction: every jump of a
    /// grouped piece's fade by `jump` or more between two views that follow
    /// each other, `(slot, step, before, after)`. The fade is the one
    /// [`InstanceVisibility::arrange`] gives the piece (its own rule over the
    /// tag's world sphere); a piece that an edit moved is left out, as there.
    fn path_pops(pieces: &InstanceVisibility, instances: &InstanceTable, views: &[View], jump: f32) -> Vec<(u32, usize, f32, f32)> {
        let mut out = Vec::new();
        for (slot, piece) in (0u32..).zip(&pieces.pieces) {
            let Some(piece) = piece else { continue };
            let fade = instances.get(slot).fade;
            if fade == FadeRange::default() || instances.row_revision(slot) != 0 {
                continue;
            }
            let mut before: Option<f32> = None;
            for (step, view) in views.iter().enumerate() {
                let alpha = fade.drawn(view, &piece.sphere);
                if let Some(last) = before.filter(|last| (alpha - last).abs() >= jump) {
                    out.push((slot, step, last, alpha));
                }
                before = Some(alpha);
            }
        }
        out
    }

    /// Test support: how far (world units along the distance it reads) `fade`
    /// takes from whole to gone for `view`; `None` for the pixel rule alone. A
    /// cut has a band of 0.
    fn fade_band(fade: &FadeRange, view: &View) -> Option<f32> {
        use blam_sim::visibility::visibility_collection::{DistanceFade, collection_lod_scale, instance_lod_scale};
        Some(match fade.distance? {
            DistanceFade::Transition { complete, lod } => (0.15 * complete * lod.map_or(1.0, |lod| instance_lod_scale(view, lod))).min(3.0),
            DistanceFade::Linear { begin, disappear } | DistanceFade::LinearFrom { begin, disappear, .. } => disappear - begin,
            DistanceFade::ObjectInstance { band, .. } => band / collection_lod_scale(view),
        })
    }

    /// Test support: a straight camera path of `steps` views from `from` to
    /// `to`, looking along it, at the game's own field of view.
    fn straight_path(rules: &CameraRules, from: [f32; 3], to: [f32; 3], steps: usize, size: [u32; 2]) -> Vec<View> {
        let d: [f32; 3] = std::array::from_fn(|axis| to[axis] - from[axis]);
        let yaw = d[1].atan2(d[0]);
        (0..=steps)
            .map(|k| {
                let t = k as f32 / steps.max(1) as f32;
                let position = RealPoint3d { x: from[0] + d[0] * t, y: from[1] + d[1] * t, z: from[2] + d[2] * t };
                FlyingCamera { position, yaw, pitch: 0.0, ..FlyingCamera::default() }.view(rules, size)
            })
            .collect()
    }

    /// The pop detector: a piece cut at 10 wu (begin = disappear) jumps from
    /// whole to gone on a path that walks away from it in 0.25 wu steps; one
    /// with the transition rule at 10 wu (a band of 1.5 wu before the view's
    /// scale) never jumps by half over the same path.
    #[test]
    fn the_path_detector_finds_a_cut_and_not_a_band() {
        use blam_sim::visibility::visibility_collection::DistanceFade;
        let mut level = Level::new(&[(0.0, 0.5, Some(10.0)), (0.0, 0.5, Some(10.0))], &[&[0, 1]], 1);
        let mut rows: Vec<Instance> = (0..2).map(|slot| level.rows.get(slot).clone()).collect();
        rows[0].fade = FadeRange { distance: Some(DistanceFade::Linear { begin: 10.0, disappear: 10.0001 }), ..FadeRange::default() };
        level.rows = InstanceTable::from_rows(rows);
        let count = level.structure.instances.len() as u16;
        let origins: Vec<_> = (0..count).map(|index| InstanceOrigin::Instance { bsp: BSP, index }).collect();
        let cluster = StructureCluster { cluster: ClusterReference { bsp: BSP, cluster: 0 }, parts: Vec::new(), instances: (0..u32::from(count)).collect() };
        let pieces = InstanceVisibility::of([(BSP, &level.structure, &level.groups)].into_iter(), &origins, &[cluster]);
        let views = straight_path(&CameraRules::HALO4, [-2.0, 0.0, 0.0], [-20.0, 0.0, 0.0], 72, [640, 360]);
        let pops = path_pops(&pieces, &level.rows, &views, 0.5);
        assert_eq!(pops.len(), 1, "{pops:?}");
        assert_eq!(pops[0].0, 0, "the cut pops, the band does not");
        assert!(fade_band(&level.rows.get(0).fade, &views[0]).is_some_and(|band| band < 0.001), "the cut has no band");
        assert!(fade_band(&level.rows.get(1).fade, &views[0]).is_some_and(|band| band > 1.0), "the transition has one");
    }

    /// With the Halo 4 kit (a GPU for the load): a camera at the game's own
    /// field of view walks straight across `z11_valhalla` and `ca_gore_valley`
    /// (corner to corner of the grouped pieces, mid height) in 0.25 wu steps.
    /// Every piece whose fade jumps by half or more between two steps is a pop;
    /// a pop whose rule has a band of at least 1 wu (four steps) at that view
    /// cannot happen and fails the test. Cuts the game makes too (a band under
    /// 1 wu) are printed. The control is
    /// [`the_path_detector_finds_a_cut_and_not_a_band`].
    #[test]
    fn level_camera_paths_pop_only_where_the_game_cuts() {
        use crate::harness::world_shot::WorldShot;
        use crate::render::render_structure::StructureCluster;
        const SIZE: [u32; 2] = [1920, 1080];
        const STEP: f32 = 0.25;
        for scenario in [r"levels\multi\z11_valhalla\z11_valhalla", r"levels\multi\ca_gore_valley\ca_gore_valley"] {
            let Some(shot) = WorldShot::level(GameId::Halo4, scenario, None) else { return };
            let level = &shot.preview.level.as_ref().expect("a level").level;
            let assets = &shot.preview.world.assets;
            let clusters: Vec<StructureCluster> = assets
                .clusters
                .starts
                .iter()
                .map(|(cluster, _)| StructureCluster { cluster: *cluster, parts: Vec::new(), instances: assets.clusters.of(*cluster).to_vec() })
                .collect();
            let bsps = level.bsps.iter().filter_map(|bsp| Some((bsp.index, &bsp.structure, bsp.instance_groups.as_ref()?)));
            let pieces = InstanceVisibility::of(bsps, &assets.origins.instances, &clusters);
            let spheres: Vec<BoundingSphere> = pieces.pieces.iter().flatten().map(|piece| piece.sphere).collect();
            assert!(!spheres.is_empty(), "{scenario}: no piece is found through its group");
            let [mut low, mut high] = [[f32::MAX; 3], [f32::MIN; 3]];
            for sphere in &spheres {
                for axis in 0..3 {
                    low[axis] = low[axis].min(sphere.center[axis] - sphere.radius);
                    high[axis] = high[axis].max(sphere.center[axis] + sphere.radius);
                }
            }
            let z = 0.5 * (low[2] + high[2]);
            let (from, to) = ([low[0], low[1], z], [high[0], high[1], z]);
            let length = ((to[0] - from[0]).powi(2) + (to[1] - from[1]).powi(2)).sqrt();
            let steps = (length / STEP).ceil() as usize;
            let views = straight_path(&CameraRules::HALO4, from, to, steps, SIZE);
            let instances = &shot.preview.world.instances;
            let pops = path_pops(&pieces, instances, &views, 0.5);
            let unexpected: Vec<_> = pops
                .iter()
                .filter_map(|&(slot, step, before, after)| {
                    let band = fade_band(&instances.get(slot).fade, &views[step])?;
                    (band >= 4.0 * STEP).then_some((slot, step, before, after, band))
                })
                .collect();
            println!("{scenario}: {steps} steps of {STEP} wu: {} pops, {} inside a band", pops.len(), unexpected.len());
            for pop in unexpected.iter().take(10) {
                println!("  unexpected: {pop:?}");
            }
            assert!(unexpected.is_empty(), "{scenario}: {} pops inside a fade band", unexpected.len());
        }
    }

    #[test]
    fn a_piece_that_was_moved_keeps_the_walks_answer() {
        let mut level = Level::new(&[(5.0, 0.5, None), (15.0, 0.5, None)], &[&[0, 1]], 1);
        let mut moved = IDENTITY_TRANSFORM;
        moved[9] = 2.0;
        level.rows.set_transform(1, moved);
        assert_eq!(level.drawn(&region(vec![volume(1.0, 10.0)])), [1, 0]);
    }
}
