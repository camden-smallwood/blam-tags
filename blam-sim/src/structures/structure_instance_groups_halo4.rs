//! Halo 4's instance groups, rebuilt over a BSP's instances after the prefab
//! merge (Halo 4's `structures/structure_instance_groups.cpp`; Halo 3 has no
//! instance groups, so Ares has no counterpart). The loose tags' groups are
//! stale: they name none of the prefab instances and miss some of the
//! level's own (5-h4 §A.1).
//!
//! `structure_bsp_build_instance_groups` (M `0x1402FE700`, forced by the
//! prefab merge):
//!
//! 1. per instance (M `0x1402FD620`): the clusters whose mesh's instance
//!    buckets list it (a bit set); "decorator type" when not `collidable` and
//!    its sphere's radius is under 0.4; a budget from its definition mesh's
//!    parts and its `imposter policy`; excluded when the definition has no
//!    mesh, or its parts have no indices or no budget vertices;
//! 2. working sets (M `0x1402FB890`): first the decorator-type instances,
//!    then the rest, each set an instance and every later one in the same
//!    clusters, split by M `0x1402FC7C0` (a two-means bisection weighing
//!    radius 40 times, until a set is small enough or one instance);
//! 3. each group's members in instance order (M `0x1402FB420`; the MOPP
//!    reordering never runs: a group always has fewer than `0x20000000`
//!    members), the clusters' group lists in group order (M `0x1402FBC90`);
//! 4. the instances' imposter distances fixed and the groups' spheres
//!    (M `0x1402FDA10`, `recalculate_instance_group_bounding_spheres`).
//!
//! Checked against the kit: built over the level's own instances, the 61
//! level BSPs that place no prefabs get their stored groups back, member for
//! member and in order, and their spheres within 1e-4.

use blam_tags::TagStruct;
use blam_tags::math::RealPoint3d;
use blam_tags::math::real_math::distance;
use blam_tags::math::real_math::plus as add3;

use crate::structures::structure_prefabs_halo4::StructurePrefabMerge;
use crate::structures::structures::{ImposterPolicy, StructureBspModel, block_len, index_rows};

/// The clusters a group's instances lie in: one bit per cluster below 256
/// (`MAXIMUM_CLUSTERS_PER_STRUCTURE`).
pub type ClusterBits = [u32; 8];

/// One `instance group to instance spheres` element.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct InstanceGroup {
    pub center: RealPoint3d,
    pub radius: f32,
    pub cluster_count: u16,
    /// `is decorator type`: the members are small and not collidable.
    pub decorator_type: bool,
    /// `maximum imposter distance`: the members' largest `imposter
    /// transition complete distance`.
    pub maximum_imposter_distance: f32,
    /// `minimum centrifugal distance from group center`: the largest
    /// distance from the center to a member's sphere center.
    pub minimum_centrifugal_distance: f32,
    /// Member instances, ascending.
    pub instances: Vec<u16>,
}

/// A BSP's instance groups.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct InstanceGroups {
    pub groups: Vec<InstanceGroup>,
    /// Per cluster, its groups (`cluster to instance group spheres`), in
    /// group order. A cluster with any gets a MOPP index; its order is the
    /// order of clusters with groups.
    pub cluster_groups: Vec<Vec<u16>>,
    /// Per instance, its group; `None` for one that is left out (no mesh, or
    /// nothing to draw).
    pub instance_group: Vec<Option<u16>>,
}

/// The bisection's limits (M `0x142233398`).
const MINIMUM_GROUP_SIZE: usize = 1;
const MAXIMUM_GROUP_SIZE: i32 = 32;
const SIZE_SCALE: f32 = 50.0;
const ASPECT_LIMIT: f32 = 1.8;
const RADIUS_RATIO_LIMIT: f32 = 2.5;
const SPREAD_LIMIT: f32 = 14.0;
const MINIMUM_EXTENT: f32 = 0.1;
/// A set whose members' budgets sum past this is split whatever its size.
const MAXIMUM_SET_BUDGET: i32 = 55535;
/// Radius counts this many times a distance in the bisection's metric.
const RADIUS_WEIGHT: f32 = 40.0;
/// A bisection gives up after this many rounds.
const MAXIMUM_ROUNDS: u32 = 500;
/// The sphere fit's slack per pass (M `0x1419A83F0`).
const SPHERE_SLACK: [f32; 9] = [1e-4, 1e-4, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0];

/// One instance's record (56 bytes in the engine).
#[derive(Debug, Clone, Copy, Default)]
struct Record {
    clusters: ClusterBits,
    group: Option<u16>,
    budget: i32,
    /// Taken into a working set, or excluded.
    done: bool,
    decorator_type: bool,
}

/// One working-set entry (32 bytes in the engine).
#[derive(Debug, Clone, Copy)]
struct Entry {
    instance: usize,
    p: [f32; 3],
    radius: f32,
    budget: i32,
    label: u32,
}

/// The bisection's distance: squared distance plus 40 × squared radius
/// difference, in the engine's operation order.
fn metric(c: [f32; 3], cr: f32, e: &Entry) -> f32 {
    let (dy, dx, dz) = (c[1] - e.p[1], c[0] - e.p[0], c[2] - e.p[2]);
    let dr = e.radius - cr;
    ((dy * dy + dx * dx) + dz * dz) + (dr * RADIUS_WEIGHT) * dr
}

fn xyz(p: RealPoint3d) -> [f32; 3] {
    [p.x, p.y, p.z]
}

struct Builder {
    entries: Vec<Entry>,
    labels: u32,
}

impl Builder {
    /// M `0x1402FD080`: the entry of `label` farthest from (`c`, `cr`); the
    /// first one wins a tie.
    fn farthest(&self, c: [f32; 3], cr: f32, label: u32) -> Option<usize> {
        let mut best: Option<(usize, f32)> = None;
        for (k, e) in self.entries.iter().enumerate().filter(|(_, e)| e.label == label) {
            let d = metric(c, cr, e);
            if best.is_none_or(|(_, bd)| d > bd) {
                best = Some((k, d));
            }
        }
        best.map(|(k, _)| k)
    }

    /// M `0x1402FC7C0`: split the entries of `label` until each part is
    /// small enough.
    fn split(&mut self, label: u32) {
        loop {
            let mut n = 0usize;
            let (mut sum, mut sum_radius, mut budget) = ([0f32; 3], 0f32, 0i32);
            let (mut max_r, mut min_r) = (-f32::MAX, f32::MAX);
            let (mut lo, mut hi) = ([f32::MAX; 3], [-f32::MAX; 3]);
            for e in self.entries.iter().filter(|e| e.label == label) {
                n += 1;
                let r = 0.0001f32.max(e.radius);
                sum = add3(sum, e.p);
                hi = [0, 1, 2].map(|k| (r + e.p[k]).max(hi[k]));
                lo = [0, 1, 2].map(|k| (e.p[k] - r).min(lo[k]));
                sum_radius += r;
                budget = budget.wrapping_add(e.budget);
                max_r = r.max(max_r);
                min_r = r.min(min_r);
            }
            if n <= MINIMUM_GROUP_SIZE {
                return;
            }
            let (ex, ey, ez) = (hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
            let mut largest = if ez <= ey { ey } else { ez };
            if largest <= ex {
                largest = ex;
            }
            let mut smallest = if ey <= ez { ey } else { ez };
            if ex <= smallest {
                smallest = ex;
            }
            let floor = if MINIMUM_EXTENT <= smallest { smallest } else { MINIMUM_EXTENT };
            let inv = 1.0 / n as f32;
            let centroid = [sum[0] * inv, sum[1] * inv, sum[2] * inv];
            let mean_radius = sum_radius / n as f32;
            let x = ((((SIZE_SCALE / max_r).ceil() + 8.0) / 1f32.max((largest / floor) / ASPECT_LIMIT)) / 1f32.max((max_r / min_r) / RADIUS_RATIO_LIMIT))
                / 1f32.max((largest / mean_radius) / SPREAD_LIMIT);
            let mut limit = x.ceil();
            if MAXIMUM_GROUP_SIZE as f32 <= limit.max(MINIMUM_GROUP_SIZE as f32) {
                limit = MAXIMUM_GROUP_SIZE as f32;
            } else if limit <= MINIMUM_GROUP_SIZE as f32 {
                limit = MINIMUM_GROUP_SIZE as f32;
            }
            if (budget <= MAXIMUM_SET_BUDGET || n < 2) && n as f32 <= limit {
                return;
            }
            let Some(a) = self.farthest(centroid, mean_radius, label) else { return };
            let ea = self.entries[a];
            let Some(b) = self.farthest(ea.p, ea.radius, label) else { return };
            if a == b {
                return;
            }
            let eb = self.entries[b];
            let (mut ca, mut ra, mut cb, mut rb) = (ea.p, ea.radius, eb.p, eb.radius);
            let mut rounds = 0;
            loop {
                let (mut na, mut nb) = (0u32, 0u32);
                let (mut sa, mut sb, mut sra, mut srb) = ([0f32; 3], [0f32; 3], 0f32, 0f32);
                for e in self.entries.iter().filter(|e| e.label == label) {
                    if metric(cb, rb, e) <= metric(ca, ra, e) {
                        nb += 1;
                        sb = add3(sb, e.p);
                        srb += e.radius;
                    } else {
                        na += 1;
                        sa = add3(sa, e.p);
                        sra += e.radius;
                    }
                }
                rounds += 1;
                let (ia, ib) = (1.0 / na as f32, 1.0 / nb as f32);
                let (new_ra, new_rb) = (sra / na as f32, srb / nb as f32);
                let new_ca = [ia * sa[0], ia * sa[1], ia * sa[2]];
                let new_cb = [ib * sb[0], ib * sb[1], ib * sb[2]];
                if rounds >= MAXIMUM_ROUNDS {
                    break;
                }
                let moved = |o: [f32; 3], n: [f32; 3]| {
                    let (dy, dx, dz) = (o[1] - n[1], o[0] - n[0], o[2] - n[2]);
                    (dy * dy + dx * dx) + dz * dz
                };
                if moved(ca, new_ca) < 0.001 && moved(cb, new_cb) < 0.001 && (new_ra - ra).abs() < 0.001 && (new_rb - rb).abs() < 0.001 {
                    break;
                }
                (ca, ra, cb, rb) = (new_ca, new_ra, new_cb, new_rb);
            }
            // B's side keeps the label; A's side takes a new one.
            self.labels += 1;
            let new = self.labels;
            let (mut kept, mut moved) = (0usize, 0usize);
            for e in self.entries.iter_mut().filter(|e| e.label == label) {
                if metric(cb, rb, e) <= metric(ca, ra, e) {
                    kept += 1;
                } else {
                    e.label = new;
                    moved += 1;
                }
            }
            if moved == 0 {
                self.labels -= 1;
            }
            if moved > 1 {
                self.split(new);
            }
            if kept <= 1 {
                return;
            }
        }
    }
}

/// The instance-group budget of an instance with `budget_vertices` from its
/// mesh's parts and `imposter_policy` (M `0x1402FD620`).
fn instance_budget(budget_vertices: u32, imposter_policy: ImposterPolicy) -> i32 {
    let v = budget_vertices as f32;
    match imposter_policy.stored() {
        1 => ((v * 0.4 + 1.0) as i32).min(30),
        2 | 3 => 24,
        4 | 5 => 0,
        _ => {
            let n = (v * 0.1 + 1.0) as i32;
            if n <= 30 { 30 } else { n.min(300) }
        }
    }
}

/// Rebuild `model`'s instance groups after `structure_prefab_merge_halo4`,
/// whose result has the meshes' budgets. Also fixes each instance's `imposter
/// transition complete distance` as the engine does: policy 5 →
/// max(10, 400 r); an unset one → 10 (r + 1)^0.85.
pub fn structure_instance_groups_build_halo4(model: &mut StructureBspModel, merge: &StructurePrefabMerge) -> InstanceGroups {
    let n = model.instances.len();
    let mut records = vec![Record::default(); n];

    // 1. Records.
    for (inst, rec) in model.instances.iter().zip(records.iter_mut()) {
        rec.decorator_type = !inst.flags.collidable && inst.world_sphere_radius < 0.4;
        let mesh = inst.definition.and_then(|d| model.definitions.get(d as usize)).and_then(|d| d.mesh);
        let Some(budget) = mesh.and_then(|m| merge.mesh_budgets.get(m as usize)) else {
            rec.done = true;
            continue;
        };
        rec.budget = instance_budget(budget.budget_vertex_count, inst.imposter_policy);
        if budget.budget_vertex_count == 0 || budget.index_count == 0 {
            rec.done = true;
        }
    }
    for (c, cluster) in model.clusters.iter().enumerate().take(256) {
        for bucket in &cluster.instance_buckets {
            for &i in &bucket.instances {
                if let Some(r) = records.get_mut(i as usize) {
                    r.clusters[c >> 5] |= 1 << (c & 31);
                }
            }
        }
    }

    // 2. Working sets: decorator-type instances first, then the rest.
    let mut group_count = 0u32;
    for decorators_only in [true, false] {
        for v in 0..n {
            if records[v].done || (decorators_only && !records[v].decorator_type) {
                continue;
            }
            let mut b = Builder { entries: Vec::new(), labels: 0 };
            let take = |j: usize, records: &mut [Record], b: &mut Builder| {
                let inst = &model.instances[j];
                let r = if inst.world_sphere_radius >= 0.0001 { inst.world_sphere_radius } else { 0.0001 };
                b.entries.push(Entry { instance: j, p: xyz(inst.world_sphere_center), radius: r, budget: records[j].budget, label: 0 });
                records[j].done = true;
            };
            take(v, &mut records, &mut b);
            let clusters = records[v].clusters;
            for j in v + 1..n {
                if !records[j].done && (!decorators_only || records[j].decorator_type) && records[j].clusters == clusters {
                    take(j, &mut records, &mut b);
                }
            }
            b.split(0);
            for e in &b.entries {
                records[e.instance].group = Some((group_count + e.label) as u16);
            }
            group_count += b.labels + 1;
        }
    }

    // 3. Members, cluster lists.
    let mut groups = vec![InstanceGroup::default(); group_count as usize];
    let mut group_clusters: Vec<ClusterBits> = vec![[0; 8]; group_count as usize];
    let mut instance_group = vec![None; n];
    for (i, rec) in records.iter().enumerate() {
        let Some(g) = rec.group else { continue };
        let group = &mut groups[g as usize];
        if group.instances.is_empty() {
            group.cluster_count = rec.clusters.iter().map(|w| w.count_ones()).sum::<u32>() as u16;
            group.decorator_type = rec.decorator_type;
        }
        group.instances.push(i as u16);
        group_clusters[g as usize] = rec.clusters;
        instance_group[i] = Some(g);
    }
    let cluster_groups = (0..model.clusters.len())
        .map(|c| {
            if c >= 256 {
                return Vec::new();
            }
            (0..group_count as usize).filter(|&g| (group_clusters[g][c >> 5] >> (c & 31)) & 1 == 1).map(|g| g as u16).collect()
        })
        .collect();

    // 4. Imposter distances, then spheres.
    for inst in &mut model.instances {
        if inst.imposter_policy == ImposterPolicy::Never {
            inst.imposter_transition_distance = 10f32.max(inst.world_sphere_radius * 400.0);
        } else if inst.imposter_transition_distance < 0.0001 {
            inst.imposter_transition_distance = (inst.world_sphere_radius + 1.0).powf(0.85) * 10.0;
        }
    }
    for group in &mut groups {
        let spheres: Vec<([f32; 3], f32, f32)> = group
            .instances
            .iter()
            .map(|&i| {
                let inst = &model.instances[i as usize];
                (xyz(inst.world_sphere_center), inst.world_sphere_radius, inst.imposter_transition_distance)
            })
            .collect();
        let (center, radius, centrifugal) = group_sphere(&spheres);
        group.center = RealPoint3d { x: center[0], y: center[1], z: center[2] };
        group.radius = radius;
        group.minimum_centrifugal_distance = centrifugal;
        group.maximum_imposter_distance = spheres.iter().fold(0f32, |m, s| s.2.max(m));
    }

    InstanceGroups { groups, cluster_groups, instance_group }
}

/// `recalculate_instance_group_bounding_spheres` (Reach Sapien `0x140723660`,
/// Halo 4 MCC `0x1402FDA10`) for one group: grow over the members in order
/// with increasing slack until a pass changes nothing (at most nine), then
/// shrink three times toward the member that grew it last, then add 0.001 of
/// margin. Returns the center, radius and the largest member center distance.
pub fn group_sphere(members: &[([f32; 3], f32, f32)]) -> ([f32; 3], f32, f32) {
    let Some(first) = members.first() else { return ([0.0; 3], -1.0, 0.0) };
    let (mut c, mut r) = (first.0, 0f32);
    let mut last: Option<usize> = None;
    for slack in SPHERE_SLACK {
        let mut changed = false;
        for (k, &(mc, mr, _)) in members.iter().enumerate() {
            let mut d = [mc[0] - c[0], mc[1] - c[1], mc[2] - c[2]];
            let mut len = ((d[1] * d[1] + d[0] * d[0]) + d[2] * d[2]).sqrt();
            if (len - 0.0).abs() < 0.0001 {
                len = 0.0;
            } else {
                let inv = 1.0 / len;
                d = [inv * d[0], inv * d[1], inv * d[2]];
            }
            if mr < r + len {
                let grow = (mr + len) - r;
                if grow <= 0.0 {
                    continue;
                }
                last = Some(k);
                let half = grow * 0.5;
                c = [d[0] * half + c[0], d[1] * half + c[1], d[2] * half + c[2]];
                r += (slack + 0.5) * grow;
            } else {
                c = mc;
                r = (slack + 1.0) * mr;
                last = None;
            }
            changed = true;
        }
        if !changed {
            break;
        }
    }
    let outside = members.iter().any(|&(mc, mr, _)| distance(mc, c) + mr > r * 1.0001);
    if !outside && let Some(k) = last {
        let (mc, mr, _) = members[k];
        let mut d = [mc[0] - c[0], mc[1] - c[1], mc[2] - c[2]];
        let len = ((d[1] * d[1] + d[0] * d[0]) + d[2] * d[2]).sqrt();
        if len.abs() >= 0.0001 {
            let inv = 1.0 / len;
            d = [inv * d[0], inv * d[1], inv * d[2]];
        }
        for _ in 0..3 {
            let mut best: Option<usize> = None;
            let mut best_slack = f32::MAX;
            let mut inside = 0usize;
            for (q, &(oc, or, _)) in members.iter().enumerate() {
                if q == k {
                    continue;
                }
                if mr + 0.001 < distance(oc, mc) + or {
                    let s = (r - distance(oc, c)) - or;
                    if best_slack > s {
                        best_slack = s;
                        best = Some(q);
                    }
                } else {
                    inside += 1;
                }
            }
            if inside == members.len() - 1 {
                c = mc;
                r = mr;
            } else if best.is_some() && best_slack > 0.001 {
                let t = (best_slack * 0.99) * 0.5;
                c = [d[0] * t + c[0], d[1] * t + c[1], d[2] * t + c[2]];
                r -= t;
            }
        }
    }
    let r = r.max(0.0) + 0.001;
    let centrifugal = members.iter().fold(0f32, |m, &(mc, _, _)| distance(mc, c).max(m));
    (c, r, centrifugal)
}

/// The groups a structure tag stores, `None` when it has none. They stand
/// where no prefab was merged; a merge rebuilds them.
pub(super) fn structure_instance_groups_read(root: &TagStruct<'_>) -> Option<InstanceGroups> {
    let indices = |element: &TagStruct<'_>, name: &str| index_rows(element, name).into_iter().map(|index| index as u16).collect::<Vec<u16>>();
    let groups: Vec<InstanceGroup> = root
        .elements("instance group to instance spheres")
        .iter()
        .map(|group| InstanceGroup {
            center: group.read_point3d("center"),
            radius: group.real("radius"),
            cluster_count: group.int("cluster count") as u16,
            decorator_type: group.has_flag("flags", "is decorator type"),
            maximum_imposter_distance: group.real("maximum imposter distance"),
            minimum_centrifugal_distance: group.real("minimum centrifugal distance from group center"),
            instances: indices(group, "instance indices"),
        })
        .collect();
    if groups.is_empty() {
        return None;
    }
    let cluster_groups =
        root.elements("cluster to instance group spheres").iter().map(|cluster| indices(cluster, "instance group indices")).collect();
    let mut instance_group = vec![None; block_len(root, "instanced geometry instances")];
    for (g, group) in groups.iter().enumerate() {
        for &instance in &group.instances {
            if let Some(slot) = instance_group.get_mut(usize::from(instance)) {
                *slot = Some(g as u16);
            }
        }
    }
    Some(InstanceGroups { groups, cluster_groups, instance_group })
}
