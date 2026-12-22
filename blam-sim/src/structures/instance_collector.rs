//! Which placed instances of a structure BSP a camera reaches: the instance
//! groups of each visible cluster, tested against the cluster's view volumes,
//! and the pieces of those groups. One collector for Halo: Reach, Halo 4 and
//! Halo 2 Anniversary's multiplayer; the games differ in how a volume finds
//! the groups ([`CollectorRules`]).
//!
//! # Reach (`s_visibility_structure_collector`, Sapien `0x140A553A0`)
//!
//! For each visible cluster in the region's order, if the BSP has `has
//! instance groups` and the cluster a MOPP: for each of the cluster's volumes
//! in order, its first [`COLLECTOR_PLANE_COUNT`] planes (outward, `n·x − d`)
//! query the cluster's MOPP ([`mopp_query_planes`]). The query's lists are not
//! cleared between volumes; after each volume they are read from the start
//! again (`collect_cluster_instanced_geometry_from_projections`
//! `0x140A55770`):
//!
//! 1. the groups wholly inside (optimized: ranges of the cluster's list) are
//!    added inline: a group already seen this frame is skipped; a group whose
//!    flags meet the mask is not drawn; one farther than `maximum imposter
//!    distance · s + minimum centrifugal distance` from the camera, in a BSP
//!    with an `instance imposters` tag, draws its imposter; otherwise each
//!    member in stored order (`sub_140A54EA0`); then the group is marked seen;
//! 2. the groups partly inside (optimized: looked up through the cluster's
//!    list) through `sub_140A56100`: skipped if seen or masked; imposter-far
//!    as above (and then marked seen); otherwise the group's own MOPP is
//!    queried with the same planes and its wholly-inside members, then its
//!    partly-inside members, are added. The group is not marked seen;
//! 3. optimized clusters only: the partial list's raw values again through
//!    `sub_140A56100`, as group indices. The optimized path falls through into
//!    the flag-clear path's loop (`0x140A55DBF`); that is the game's behavior
//!    and is kept.
//!
//! `s` is the throttle's `structure instance lod modifier` over the view's
//! collection LOD. The game stops at 4,096 drawn pieces; a piece that its
//! distance has faded out does not count, so that limit belongs to whoever
//! works out the fades.
//!
//! # Halo 4 and Halo 2 Anniversary
//!
//! Halo 4 tag_test `0x14077D4F0`, H2AMP Sapien `0x140B480C0`. A cluster
//! without a render mesh reaches nothing. For each volume, all six planes test
//! the spheres of the cluster's groups in list order: the groups wholly inside
//! come first with every member, then those partly inside, whose members are
//! tested by their own spheres. A group of one member is not tested twice. The
//! game asks a MOPP it compiled over the same spheres; a prefab merge rebuilds
//! the groups and leaves no such code to run.
//!
//! No imposter takes the place of a whole group: the switch for it starts at
//! 1, which turns it off, and nothing writes it (Halo 4 Sapien `0x14277DDD4`,
//! read at `0x140B44013` and `0x140B441E5`; H2AMP Sapien `0x142782264`, read
//! at `0x140B48713`). Each piece gives way to its imposter by its own distance
//! (Halo 4 Sapien `0x140B44CA0`).
//!
//! # In every game
//!
//! An instance is added once a frame per BSP (`sub_140A56A40`'s marker): the
//! first add wins. The flags mask is `is decorator type` when the performance
//! throttle sets `disable decorator type instances`, else 0 (`0x140A564E0`).

use blam_tags::math::RealPoint3d;
use blam_tags::math::real_math::{BoundingSphere, SphereTest, sphere_test};

use crate::structures::structure_instance_group_visibility_reach::{
    COLLECTOR_PLANE_COUNT, CollectorView, GROUP_DECORATOR_TYPE, GROUP_OPTIMIZED_MOPP, GroupRecord, InstanceGroupTree, MoppError,
    MoppHits, MoppVariant, mopp_query_planes,
};
use crate::structures::structure_instance_groups_halo4::InstanceGroups;
use crate::structures::structures::{InstanceFlagsByName, StructureBspModel};

/// How a game finds the groups a volume reaches.
#[derive(Clone, Copy, Debug)]
pub enum CollectorRules<'a> {
    /// Reach: the MOPP trees, `StructureVisibility::group_tree`.
    Mopp(&'a InstanceGroupTree),
    /// Halo 4, Halo 2 Anniversary: group and piece spheres,
    /// `LoadedBsp::instance_groups`. No imposter takes the place of a whole
    /// group.
    Spheres(&'a InstanceGroups),
}

impl CollectorRules<'_> {
    /// Whether a piece with `flags` is never drawn in a preview, in any game:
    /// `not for render`, and `cinema only`, because no cinematic runs here.
    /// `exclude from cinema` is drawn for the same reason (H2AMP tag_test
    /// `0x140775960` and `0x1407761A0`, Halo 4 M `0x14077E7D0`: `!cinematic &&
    /// flags & 0x800`, `cinematic && flags & 0x1000`).
    pub fn hides(flags: &InstanceFlagsByName) -> bool {
        flags.not_for_render || flags.cinema_only
    }
}

/// What the collector found in one BSP.
#[derive(Clone, Debug, Default)]
pub struct CollectedInstances {
    /// Rows of the BSP's instance list, each once, in the order reached.
    pub instances: Vec<u16>,
    /// Groups drawn as their imposters, in that order. Reach only.
    pub imposter_groups: Vec<u16>,
    /// Queries that stopped on bad MOPP code.
    pub errors: Vec<MoppError>,
}

/// The groups and pieces a walk reaches, for one BSP and one frame: the marks
/// live across its clusters. It never yields a piece that
/// [`CollectorRules::hides`] names: that is asked here, when drawing, not when
/// the tag is read. The fades are the caller's (`FadeRange` of the instance).
pub struct InstanceCollector<'a> {
    structure: &'a StructureBspModel,
    rules: CollectorRules<'a>,
    view: CollectorView,
    group_seen: Vec<bool>,
    instance_marked: Vec<bool>,
    out: CollectedInstances,
}

impl<'a> InstanceCollector<'a> {
    pub fn new(structure: &'a StructureBspModel, rules: CollectorRules<'a>, view: CollectorView) -> Self {
        let groups = match rules {
            CollectorRules::Mopp(tree) => tree.groups.len(),
            CollectorRules::Spheres(groups) => groups.groups.len(),
        };
        Self {
            structure,
            rules,
            view,
            group_seen: vec![false; groups],
            instance_marked: vec![false; structure.instances.len()],
            out: CollectedInstances::default(),
        }
    }

    /// Collect `cluster` seen through `volumes`: each volume's outward planes,
    /// `n·x − d`, in the region's order (left, right, bottom, top, near, far).
    pub fn collect_cluster(&mut self, cluster: u16, volumes: &[Vec<[f32; 4]>]) {
        match self.rules {
            CollectorRules::Mopp(tree) => self.collect_mopps(tree, usize::from(cluster), volumes),
            CollectorRules::Spheres(groups) => self.collect_spheres(groups, usize::from(cluster), volumes),
        }
    }

    pub fn finish(self) -> CollectedInstances {
        self.out
    }

    /// Adds a piece unless it is there already or never drawn. A stored list
    /// can name a row the BSP does not have; that one is left out.
    fn add_instance(&mut self, instance: u16) {
        let i = usize::from(instance);
        let Some(info) = self.structure.instances.get(i) else { return };
        if self.instance_marked[i] || CollectorRules::hides(&info.flags) {
            return;
        }
        self.instance_marked[i] = true;
        self.out.instances.push(instance);
    }

    fn collect_mopps(&mut self, tree: &InstanceGroupTree, cluster: usize, volumes: &[Vec<[f32; 4]>]) {
        if !tree.has_instance_groups {
            return;
        }
        let Some(code) = tree.cluster_mopp.get(cluster).copied().flatten().and_then(|m| tree.cluster_mopps.get(usize::from(m))) else {
            return;
        };
        let Some((optimized, list)) = tree.cluster_groups.get(cluster) else { return };
        let variant = if *optimized { MoppVariant::Ranges } else { MoppVariant::Flat };
        let mut hits = MoppHits::default();
        for volume in volumes {
            let planes = &volume[..volume.len().min(COLLECTOR_PLANE_COUNT)];
            if let Err(error) = mopp_query_planes(code, planes, variant, &mut hits) {
                self.out.errors.push(error);
            }
            if *optimized {
                for &[first, last] in &hits.ranges {
                    for k in first..=last {
                        if let Some(&g) = list.get(k as usize) {
                            self.add_group_whole(tree, g);
                        }
                    }
                }
                for &k in &hits.partial {
                    if let Some(&g) = list.get(k as usize) {
                        self.add_group_partial(tree, g, planes);
                    }
                }
            } else {
                for &g in &hits.whole {
                    self.add_group_whole(tree, g as u16);
                }
            }
            // Both paths: the partial list's raw values as group indices (for
            // an optimized cluster a second pass, `0x140A55DBF`).
            for &g in &hits.partial {
                self.add_group_partial(tree, g as u16, planes);
            }
        }
    }

    /// `dist > maximum imposter distance · s + minimum centrifugal distance`,
    /// with the BSP's imposters.
    fn draws_imposter(&self, tree: &InstanceGroupTree, group: &GroupRecord) -> bool {
        let c = group.center;
        let p = self.view.camera;
        let d = ((p[1] - c[1]) * (p[1] - c[1]) + (p[0] - c[0]) * (p[0] - c[0]) + (p[2] - c[2]) * (p[2] - c[2])).sqrt();
        tree.has_imposters && d > self.view.distance_scale * group.maximum_imposter_distance + group.minimum_centrifugal_distance
    }

    /// A group wholly inside, added inline (the collector's own loop).
    fn add_group_whole(&mut self, tree: &InstanceGroupTree, g: u16) {
        let index = usize::from(g);
        let Some(group) = tree.groups.get(index) else { return };
        if self.group_seen[index] {
            return;
        }
        if group.flags & self.view.flag_mask == 0 {
            if self.draws_imposter(tree, group) {
                self.out.imposter_groups.push(g);
            } else {
                for &member in &group.members {
                    self.add_instance(member);
                }
            }
        }
        self.group_seen[index] = true;
    }

    /// A group partly inside, through its own MOPP (`sub_140A56100`).
    fn add_group_partial(&mut self, tree: &InstanceGroupTree, g: u16, planes: &[[f32; 4]]) {
        let index = usize::from(g);
        let Some(group) = tree.groups.get(index) else { return };
        if self.group_seen[index] || group.flags & self.view.flag_mask != 0 {
            return;
        }
        if self.draws_imposter(tree, group) {
            self.group_seen[index] = true;
            self.out.imposter_groups.push(g);
            return;
        }
        let Some(code) = tree.group_mopps.get(index) else { return };
        let optimized = group.flags & GROUP_OPTIMIZED_MOPP != 0;
        let variant = if optimized { MoppVariant::Ranges } else { MoppVariant::Flat };
        let mut hits = MoppHits::default();
        if let Err(error) = mopp_query_planes(code, planes, variant, &mut hits) {
            self.out.errors.push(error);
        }
        if optimized {
            let ranges = hits.ranges.iter().flat_map(|&[first, last]| first..=last);
            for k in ranges.chain(hits.partial.iter().copied()) {
                if let Some(&member) = group.members.get(k as usize) {
                    self.add_instance(member);
                }
            }
        } else {
            for &instance in hits.whole.iter().chain(&hits.partial) {
                self.add_instance(instance as u16);
            }
        }
    }

    fn collect_spheres(&mut self, groups: &InstanceGroups, cluster: usize, volumes: &[Vec<[f32; 4]>]) {
        let structure = self.structure;
        let has_mesh = structure
            .clusters
            .get(cluster)
            .and_then(|c| c.mesh)
            .is_some_and(|mesh| structure.meshes.get(usize::from(mesh)).is_some());
        let Some(list) = groups.cluster_groups.get(cluster).filter(|_| has_mesh) else { return };
        let mut partial: Vec<u16> = Vec::new();
        for planes in volumes {
            partial.clear();
            for &g in list {
                let index = usize::from(g);
                let Some(group) = groups.groups.get(index) else { continue };
                if self.group_seen[index] || (group.decorator_type && self.view.flag_mask & GROUP_DECORATOR_TYPE != 0) {
                    continue;
                }
                match sphere_test(planes, &sphere_of(group.center, group.radius)) {
                    SphereTest::Outside => {}
                    SphereTest::Partial => partial.push(g),
                    SphereTest::Inside => {
                        self.group_seen[index] = true;
                        for &member in &group.instances {
                            self.add_instance(member);
                        }
                    }
                }
            }
            // The game visits a volume's complete hits before its partial
            // ones. A partial hit does not close the group: another volume can
            // reach its other members.
            for &g in &partial {
                let index = usize::from(g);
                let members = &groups.groups[index].instances;
                let whole = members.len() == 1;
                self.group_seen[index] |= whole;
                for &member in members {
                    let Some(info) = structure.instances.get(usize::from(member)) else { continue };
                    let sphere = sphere_of(info.world_sphere_center, info.world_sphere_radius);
                    if whole || sphere_test(planes, &sphere) != SphereTest::Outside {
                        self.add_instance(member);
                    }
                }
            }
        }
    }
}

fn sphere_of(center: RealPoint3d, radius: f32) -> BoundingSphere {
    BoundingSphere { center: [center.x, center.y, center.z], radius }
}

#[cfg(test)]
mod tests {
    use blam_tags::game::GameId;

    use super::*;
    use crate::structures::structure_instance_group_visibility_reach::MoppCode;
    use crate::structures::structure_instance_groups_halo4::InstanceGroup;
    use crate::structures::structures::{InstanceInfo, MeshInfo, StructureClusterInfo};

    const VIEW: CollectorView = CollectorView { camera: [0.0; 3], distance_scale: 1.0, flag_mask: 0 };

    /// `spheres`' instances, all of them drawn, and one cluster with a mesh
    /// and one without.
    fn structure(game: GameId, spheres: &[(f32, f32)]) -> StructureBspModel {
        let mut structure = StructureBspModel::empty(game, 0);
        structure.instances = spheres
            .iter()
            .map(|&(x, radius)| InstanceInfo {
                world_sphere_center: RealPoint3d { x, y: 0.0, z: 0.0 },
                world_sphere_radius: radius,
                ..InstanceInfo::default()
            })
            .collect();
        structure.meshes = vec![MeshInfo::default()];
        structure.clusters = vec![StructureClusterInfo { mesh: Some(0), ..Default::default() }, StructureClusterInfo::default()];
        structure
    }

    fn collected(structure: &StructureBspModel, rules: CollectorRules<'_>, view: CollectorView, volumes: &[Vec<[f32; 4]>]) -> CollectedInstances {
        let mut collector = InstanceCollector::new(structure, rules, view);
        collector.collect_cluster(0, volumes);
        collector.finish()
    }

    #[test]
    fn only_pieces_that_no_preview_shows_are_hidden() {
        let hides = |flags: InstanceFlagsByName| CollectorRules::hides(&flags);
        assert!(hides(InstanceFlagsByName { not_for_render: true, ..Default::default() }));
        assert!(hides(InstanceFlagsByName { cinema_only: true, ..Default::default() }));
        assert!(!hides(InstanceFlagsByName { exclude_from_cinema: true, ..Default::default() }));
        assert!(!hides(InstanceFlagsByName { render_only: true, not_in_lightprobes: true, ..Default::default() }));
    }

    /// Scale 65536: a split byte `v` is `v` world units, the root box
    /// [0, 256]³. Root: x split at 128 (above: terminal 2); below it: x split
    /// at 64 (terminal 0 below, 1 above).
    fn three_leaves() -> MoppCode {
        MoppCode { offset: [0.0; 3], scale: 65_536.0, data: vec![16, 128, 128, 6, 16, 64, 64, 1, 48, 49, 50] }
    }

    fn tree(cluster_code: MoppCode, optimized: bool, groups: Vec<GroupRecord>) -> InstanceGroupTree {
        InstanceGroupTree {
            has_instance_groups: true,
            has_imposters: true,
            cluster_mopp: vec![Some(0)],
            cluster_groups: vec![(optimized, vec![0, 1, 2])],
            cluster_mopps: vec![cluster_code],
            group_mopps: vec![MoppCode::default(); groups.len()],
            groups,
            single_pass_distances: Vec::new(),
        }
    }

    fn group(center: [f32; 3], members: &[u16]) -> GroupRecord {
        GroupRecord { center, radius: 1.0, maximum_imposter_distance: 1000.0, members: members.to_vec(), ..GroupRecord::default() }
    }

    fn reach() -> StructureBspModel {
        structure(GameId::HaloReach, &[(0.0, 1.0); 10])
    }

    /// Whole groups' members come in stored order, groups in the walk's order,
    /// each instance once.
    #[test]
    fn reach_orders_by_the_walk_then_members() {
        let t = tree(three_leaves(), false, vec![group([10.0, 0.0, 0.0], &[5, 3]), group([70.0, 0.0, 0.0], &[4, 5]), group([200.0, 0.0, 0.0], &[1])]);
        let mut structure = reach();
        let mut c = InstanceCollector::new(&structure, CollectorRules::Mopp(&t), VIEW);
        c.collect_cluster(0, &[Vec::new()]);
        // The same cluster again adds nothing, one the tree lacks neither.
        c.collect_cluster(0, &[Vec::new()]);
        c.collect_cluster(9, &[Vec::new()]);
        let found = c.finish();
        assert_eq!(found.instances, vec![1, 5, 3, 4]);
        assert!(found.errors.is_empty());

        structure.instances[5].flags.not_for_render = true;
        assert_eq!(collected(&structure, CollectorRules::Mopp(&t), VIEW, &[Vec::new()]).instances, vec![1, 3, 4]);
    }

    /// Past its imposter distance (with imposters) a group draws its imposter;
    /// without the BSP's imposters it draws its members. Masked groups draw
    /// nothing.
    #[test]
    fn reach_imposters_and_mask() {
        let mut far = group([200.0, 0.0, 0.0], &[1]);
        far.maximum_imposter_distance = 50.0;
        far.minimum_centrifugal_distance = 10.0;
        let mut decorator = group([10.0, 0.0, 0.0], &[5]);
        decorator.flags = GROUP_DECORATOR_TYPE;
        let mut t = tree(three_leaves(), false, vec![decorator, group([70.0, 0.0, 0.0], &[4]), far]);
        let structure = reach();
        let masked = CollectorView { flag_mask: GROUP_DECORATOR_TYPE, ..VIEW };
        let found = collected(&structure, CollectorRules::Mopp(&t), masked, &[Vec::new()]);
        assert_eq!(found.instances, vec![4]);
        assert_eq!(found.imposter_groups, vec![2]);
        t.has_imposters = false;
        assert_eq!(collected(&structure, CollectorRules::Mopp(&t), VIEW, &[Vec::new()]).instances, vec![1, 5, 4]);
    }

    /// An optimized cluster: ranges are looked up through the cluster's list;
    /// a partial group is queried through its own MOPP, and the raw partial
    /// values are passed again as group indices (the game's fall-through).
    #[test]
    fn reach_optimized_cluster_partial_groups_and_the_raw_second_pass() {
        // Cluster list [2, 0, 1]: terminal k names group list[k].
        let mut t = tree(three_leaves(), true, vec![group([10.0, 0.0, 0.0], &[7]), group([70.0, 0.0, 0.0], &[8, 9]), group([200.0, 0.0, 0.0], &[6])]);
        t.cluster_groups = vec![(true, vec![2, 0, 1])];
        // Group 0's own MOPP (optimized: terminals index its members): its one
        // member, terminal 0, always reached.
        t.groups[0].flags = GROUP_OPTIMIZED_MOPP;
        t.group_mopps[0] = MoppCode { offset: [0.0; 3], scale: 65_536.0, data: vec![48] };
        // Group 1's: flat (not optimized), terminals are instance indices.
        t.group_mopps[1] = MoppCode { offset: [0.0; 3], scale: 65_536.0, data: vec![16, 128, 128, 1, 48 + 8, 48 + 9] };
        // x ≤ 100: terminal 0 (list[0] = group 2) whole, terminal 1 (list[1]
        // = group 0) partial.
        let found = collected(&reach(), CollectorRules::Mopp(&t), VIEW, &[vec![[1.0, 0.0, 0.0, 100.0]]]);
        // Group 2 whole: 6. Group 0 partial: its MOPP gives terminal 0,
        // member 7. Raw second pass: group 1 through its MOPP: x ≤ 100 reaches
        // its A side (instance 8) only.
        assert_eq!(found.instances, vec![6, 7, 8]);
    }

    /// `near ≤ x ≤ far`, one unit to each side.
    fn volume(near: f32, far: f32) -> Vec<[f32; 4]> {
        vec![[0.0, -1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, -1.0, 1.0], [0.0, 0.0, 1.0, 1.0], [-1.0, 0.0, 0.0, -near], [1.0, 0.0, 0.0, far]]
    }

    fn spheres(groups: &[(f32, f32, &[u16])]) -> InstanceGroups {
        InstanceGroups {
            groups: groups
                .iter()
                .map(|&(x, radius, members)| InstanceGroup {
                    center: RealPoint3d { x, y: 0.0, z: 0.0 },
                    radius,
                    cluster_count: 2,
                    maximum_imposter_distance: 10.0,
                    instances: members.to_vec(),
                    ..InstanceGroup::default()
                })
                .collect(),
            cluster_groups: vec![(0..groups.len() as u16).collect(); 2],
            ..InstanceGroups::default()
        }
    }

    #[test]
    fn halo4_tests_six_planes_and_keeps_later_partial_hits() {
        let structure = structure(GameId::Halo4, &[(0.0, 0.25), (4.0, 0.25)]);
        let groups = spheres(&[(2.0, 2.25, &[0, 1])]);
        let found = |volumes: &[Vec<[f32; 4]>]| collected(&structure, CollectorRules::Spheres(&groups), VIEW, volumes).instances;
        assert_eq!(found(&[volume(-1.0, 1.0)]), [0], "the far plane rejects piece 1");
        assert_eq!(found(&[volume(3.0, 5.0)]), [1], "the near plane rejects piece 0");
        assert_eq!(found(&[volume(-1.0, 1.0), volume(3.0, 5.0), volume(-1.0, 1.0)]), [0, 1], "a partial hit does not close the group");

        let mut meshless = InstanceCollector::new(&structure, CollectorRules::Spheres(&groups), VIEW);
        meshless.collect_cluster(1, &[volume(-1.0, 5.0)]);
        assert!(meshless.finish().instances.is_empty(), "a cluster without a mesh reaches nothing");
    }

    #[test]
    fn halo4_complete_groups_come_first_and_a_group_of_one_is_not_tested_twice() {
        let structure = structure(GameId::Halo2Amp, &[(0.0, 0.25), (4.0, 0.25), (0.0, 0.25), (1.4, 0.25)]);
        let groups = spheres(&[(2.0, 2.25, &[0, 1]), (0.0, 0.5, &[2]), (1.0, 0.5, &[3])]);
        let found = collected(&structure, CollectorRules::Spheres(&groups), VIEW, &[volume(-1.0, 1.0)]);
        assert_eq!(found.instances, [2, 0, 3]);
    }

    /// Far past the group's imposter distance its pieces still come one by one.
    #[test]
    fn halo4_leaves_far_groups_hidden_pieces_and_decorators_to_their_own_rules() {
        let mut structure = structure(GameId::Halo4, &[(0.0, 0.25), (0.5, 0.25), (0.0, 0.25)]);
        let mut groups = spheres(&[(0.0, 0.9, &[0, 1]), (0.0, 0.5, &[2])]);
        groups.groups[1].decorator_type = true;
        let far = CollectorView { camera: [-1000.0, 0.0, 0.0], ..VIEW };
        let found = collected(&structure, CollectorRules::Spheres(&groups), far, &[volume(-1.0, 1.0)]);
        assert_eq!(found.instances, [0, 1, 2]);
        assert!(found.imposter_groups.is_empty());

        structure.instances[1].flags.cinema_only = true;
        let masked = CollectorView { flag_mask: GROUP_DECORATOR_TYPE, ..far };
        assert_eq!(collected(&structure, CollectorRules::Spheres(&groups), masked, &[volume(-1.0, 1.0)]).instances, [0]);
    }
}
