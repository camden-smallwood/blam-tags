//! The seams between a level's BSPs: matched by center within 0.2 units, and
//! the root clusters (Ares `structures/structure_seams.cpp`). Halo 3 onward.
//!
//! Each BSP lists, per seam slot, the seam's identifier and the clusters on
//! it with their centers (sbsp `seam identifiers[]`). As BSPs activate in
//! index order, a seam's two slots take the first two BSPs that name it;
//! the second BSP's clusters pair with the first's whose center lies within
//! 0.2 world units (`structure_seams_connect`, H3 MCC `0x180336110`; ODST
//! `0x1405088B0`). The `stse` tag only checks that each BSP was imported
//! against the current seams (`structure_seams_initialize_for_new_structure_bsp`).
//!
//! Reach and Halo 4 walk portals over *root* clusters: every seam-connected
//! set of clusters has one root, the lowest active BSP's lowest cluster of
//! the set (Halo 4 `build_zone_set_cluster_mappings`, 360 `0x82ED2AE0`,
//! read through `structure_seams_root_cluster_reference_get` `0x82D26A68`;
//! Reach `0x8300CB40`).

use std::collections::HashMap;

use blam_tags::math::RealPoint3d;
use blam_tags::TagStruct;

use crate::scenario::scenario_constants::BspIndex;
use crate::structures::structure_bsp_constants::ClusterReference;

/// `k_runtime_cluster_center_matching_distance` (H3 MCC `0x180CB73FC`).
pub const RUNTIME_CLUSTER_CENTER_MATCHING_DISTANCE: f32 = 0.2;

/// `k_structure_seam_maximum_clusters_on_seam_count`.
pub const MAXIMUM_CLUSTERS_ON_SEAM: usize = 32;

/// `k_maximum_seam_connected_cluster_references`: the MCC tools keep 64 in
/// every game (Halo 3 Sapien `0x140618670`). A reference is added once,
/// whether its entry has a partner or not.
pub const MAXIMUM_SEAM_CONNECTED_CLUSTER_REFERENCES: usize = 64;

/// One BSP's seam data, as the sbsp stores it.
#[derive(Debug, Clone, Default)]
pub struct SeamBspInput {
    pub bsp: BspIndex,
    /// Per seam slot: the seam's identifier (`seams identifier`) and its
    /// clusters with their centers (`cluster mapping[]`).
    pub seams: Vec<SeamIdentifierInput>,
    /// Per cluster: the seam slots it lies on (`clusters[].seam indices`).
    pub cluster_seam_indices: Vec<Vec<u8>>,
}

#[derive(Debug, Clone, Default)]
pub struct SeamIdentifierInput {
    pub identifier: [i32; 4],
    pub clusters: Vec<(u16, RealPoint3d)>,
}

/// The two directions of the collision edge lookup in a Halo 3/ODST BSP.
#[derive(Debug, Clone, Default)]
pub struct CollisionSeamEdges {
    /// By structure collision edge: `(seam index, edge index within the seam)`.
    pub(crate) to_seam: Box<[[i16; 2]]>,
    /// The `edge mapping` table in each of this BSP's `seam identifiers`.
    pub(crate) to_structure: Box<[Box<[i32]>]>,
}

impl CollisionSeamEdges {
    pub(crate) fn read(root: &TagStruct<'_>) -> Self {
        let to_seam = root.field("edge to seam edge").and_then(|field| field.as_block()).map(|edges| {
            edges.iter().map(|edge| {
                ["seam_index", "seam_edge_index"].map(|name| edge.read_int_any(name).unwrap_or(-1) as i16)
            }).collect()
        }).unwrap_or_default();
        let to_structure = root.elements("seam identifiers").iter().map(|seam| {
            seam.field("edge mapping").and_then(|field| field.as_block()).map(|edges| {
                edges.iter().map(|edge| edge.read_int_any("structure edge index").unwrap_or(-1) as i32).collect()
            }).unwrap_or_default()
        }).collect();
        Self { to_seam, to_structure }
    }

    pub(crate) fn heap_bytes(&self) -> usize {
        size_of_val(&*self.to_seam) + size_of_val(&*self.to_structure)
            + self.to_structure.iter().map(|edges| size_of_val(&**edges)).sum::<usize>()
    }
}

/// One seam slot at run time (`s_seam_mapping`).
#[derive(Debug, Clone, Default)]
pub struct SeamMapping {
    /// The two BSPs on the seam, in the order they connected.
    pub bsps: [Option<BspIndex>; 2],
    pub clusters: Vec<SeamClusterMapping>,
}

/// One cluster pairing on a seam (`s_seam_cluster_mapping`).
#[derive(Debug, Clone, Copy, Default)]
pub struct SeamClusterMapping {
    pub center: RealPoint3d,
    /// The cluster on each side; `None` where unmatched.
    pub clusters: [Option<u16>; 2],
}

/// Each seam's clusters in every BSP that shares it, the clusters' seam
/// slots, and the seam-connected sets with their roots.
#[derive(Debug, Clone, Default)]
pub struct SeamMap {
    pub seams: Vec<SeamMapping>,
    /// Per BSP (by index), per cluster: its seam slots.
    pub cluster_seam_indices: HashMap<BspIndex, Vec<Vec<u8>>>,
    /// Each cluster on a seam: its set's root. Clusters on no seam are their
    /// own root and are not listed.
    roots: HashMap<ClusterReference, ClusterReference>,
    /// Each root of a set of more than one cluster: the set, root first.
    members: HashMap<ClusterReference, Vec<ClusterReference>>,
    /// What `structure_seams_connect` and the `stse` check reported.
    pub errors: Vec<String>,
}

impl SeamMap {
    /// Halo 3 `0x140618DB0` / ODST `0x1406A07D0`: use the source edge's seam
    /// slot and row, then read the same row from the active partner BSP.
    pub(crate) fn connected_collision_edge<'a>(
        &self,
        bsp: BspIndex,
        edge: u32,
        source: &CollisionSeamEdges,
        edges_for: impl FnOnce(BspIndex) -> Option<&'a CollisionSeamEdges>,
    ) -> Option<(BspIndex, usize)> {
        let [seam, row] = *source.to_seam.get(edge as usize)?;
        let seam = usize::try_from(seam).ok()?;
        let row = usize::try_from(row).ok()?;
        let [a, b] = self.seams.get(seam)?.bsps;
        let (a, b) = (a?, b?);
        let other = if bsp == a { b } else if bsp == b { a } else { return None };
        let edge = *edges_for(other)?.to_structure.get(seam)?.get(row)?;
        Some((other, usize::try_from(edge).ok()?))
    }

    /// Whether `seam` joins two active BSPs (its bit in the game's mask of
    /// active seams, Halo 3 Sapien `0x140617DA0`).
    pub fn is_connected(&self, seam: usize) -> bool {
        self.seams.get(seam).is_some_and(|mapping| mapping.bsps.iter().all(Option::is_some))
    }

    /// The seams between `bsps` (given in activation order, lowest index
    /// first), checked against the `stse` tag's identifiers when given.
    pub fn build(bsps: &[SeamBspInput], stse_identifiers: Option<&[[i32; 4]]>) -> SeamMap {
        let mut map = SeamMap::default();
        for bsp in bsps {
            map.cluster_seam_indices.insert(bsp.bsp, bsp.cluster_seam_indices.clone());
        }
        for (i, bsp) in bsps.iter().enumerate() {
            map.connect(bsp, &bsps[..i]);
            if let Some(stse) = stse_identifiers {
                for (s, seam) in bsp.seams.iter().enumerate() {
                    if !seam.clusters.is_empty() && stse.get(s) != Some(&seam.identifier) {
                        map.errors.push(format!(
                            "bsp {} needs to be reimported.  It was not imported with the current structure seams file.",
                            bsp.bsp
                        ));
                        break;
                    }
                }
            }
        }
        map.build_sets(bsps);
        map
    }

    /// `structure_seams_connect`.
    fn connect(&mut self, bsp: &SeamBspInput, earlier: &[SeamBspInput]) {
        let b = bsp.bsp;
        if self.seams.len() < bsp.seams.len() {
            self.seams.resize_with(bsp.seams.len(), SeamMapping::default);
        }
        for (seam_index, seam) in bsp.seams.iter().enumerate() {
            let mapping = &mut self.seams[seam_index];
            for &(cluster, center) in &seam.clusters {
                let mut connected = false;
                if mapping.bsps[0] != Some(b) && mapping.bsps[1] != Some(b) {
                    if mapping.bsps[0].is_none() {
                        mapping.bsps[0] = Some(b);
                    } else if mapping.bsps[1].is_none() {
                        mapping.bsps[1] = Some(b);
                    } else {
                        self.errors.push("structure_seams_connect failed.  can only connect 2 bsps to one seam at a time".into());
                        break;
                    }
                }
                let above = usize::from(mapping.bsps[1] == Some(b));
                if let Some(other) = mapping.bsps[1 - above] {
                    let other_identifier =
                        earlier.iter().find(|e| e.bsp == other).and_then(|e| e.seams.get(seam_index)).map(|s| s.identifier);
                    if other_identifier != Some(seam.identifier) {
                        self.errors.push(format!(
                            "seam {seam_index} not matched.  structures {b} and {other} have mismatched seam identifiers"
                        ));
                        mapping.bsps[above] = None;
                        break;
                    }
                    for runtime in mapping.clusters.iter_mut() {
                        if runtime.clusters[above].is_none()
                            && runtime.center.distance_squared_to(center)
                                < RUNTIME_CLUSTER_CENTER_MATCHING_DISTANCE * RUNTIME_CLUSTER_CENTER_MATCHING_DISTANCE
                        {
                            runtime.clusters[above] = Some(cluster);
                            connected = true;
                        }
                    }
                    if !connected {
                        self.errors.push(format!("structure bsp {b} has unmatched cluster {cluster} on seam {seam_index}"));
                    }
                }
                if !connected {
                    if mapping.clusters.len() == MAXIMUM_CLUSTERS_ON_SEAM {
                        self.errors.push(format!("too many clusters adjacent to seam {seam_index}"));
                    } else {
                        let mut clusters = [None, None];
                        clusters[above] = Some(cluster);
                        mapping.clusters.push(SeamClusterMapping { center, clusters });
                    }
                }
            }
        }
    }

    /// The clusters across a seam from `c` (`structure_seams_connected_cluster_references_get`,
    /// H3 MCC `0x180169D8C`, Ares `structure_seams.cpp:433`): for each seam
    /// slot of `c` whose other side is connected, its matched clusters; where
    /// `c`'s entry has no partner, every partnerless entry of the other side.
    pub fn connected_cluster_references(&self, c: ClusterReference, include_initial: bool) -> Vec<ClusterReference> {
        let mut out = Vec::new();
        if include_initial {
            out.push(c);
        }
        let Some(seam_indices) = self.cluster_seam_indices.get(&c.bsp).and_then(|v| v.get(c.cluster as usize)) else {
            return out;
        };
        for &seam_index in seam_indices {
            let Some(mapping) = self.seams.get(seam_index as usize) else { continue };
            let above = usize::from(mapping.bsps[1] == Some(c.bsp));
            if mapping.bsps[above] != Some(c.bsp) {
                continue;
            }
            let Some(other_bsp) = mapping.bsps[1 - above] else { continue };
            let mut unmatched = false;
            for m in &mapping.clusters {
                if m.clusters[above] == Some(c.cluster) {
                    match m.clusters[1 - above] {
                        Some(o) => push_unique(&mut out, ClusterReference { bsp: other_bsp, cluster: o }),
                        None => unmatched = true,
                    }
                }
            }
            if unmatched {
                for m in &mapping.clusters {
                    if m.clusters[above].is_none()
                        && let Some(o) = m.clusters[1 - above]
                    {
                        push_unique(&mut out, ClusterReference { bsp: other_bsp, cluster: o });
                    }
                }
            }
        }
        out
    }

    /// The clusters matched to `c` across seam slot `seam` (Reach Sapien
    /// `0x1405D6FE0`): `c`'s BSP must be on the seam and the other side
    /// connected; then each entry with `c` on its side gives its partner.
    /// Unlike [`Self::connected_cluster_references`] an entry without a
    /// partner gives nothing.
    pub fn clusters_across_seam(&self, c: ClusterReference, seam: usize) -> Vec<ClusterReference> {
        let Some(mapping) = self.seams.get(seam) else { return Vec::new() };
        let side = usize::from(mapping.bsps[1] == Some(c.bsp));
        if mapping.bsps[side] != Some(c.bsp) {
            return Vec::new();
        }
        let Some(other) = mapping.bsps[1 - side] else { return Vec::new() };
        mapping
            .clusters
            .iter()
            .filter(|m| m.clusters[side] == Some(c.cluster))
            .filter_map(|m| m.clusters[1 - side])
            .map(|cluster| ClusterReference { bsp: other, cluster })
            .take(MAXIMUM_SEAM_CONNECTED_CLUSTER_REFERENCES)
            .collect()
    }

    /// The root of `c`'s seam-connected set: `c` itself when it is on no
    /// seam.
    pub fn root(&self, c: ClusterReference) -> ClusterReference {
        self.roots.get(&c).copied().unwrap_or(c)
    }

    /// Every cluster of `root`'s set, root first: `[root]` when it is on no
    /// seam.
    pub fn members(&self, root: ClusterReference) -> Vec<ClusterReference> {
        self.members.get(&root).cloned().unwrap_or_else(|| vec![root])
    }

    /// The seam-connected sets: the closure of each cluster through
    /// [`Self::connected_cluster_references`], rooted at its lowest BSP's
    /// lowest cluster.
    fn build_sets(&mut self, bsps: &[SeamBspInput]) {
        let mut seen: HashMap<ClusterReference, ()> = HashMap::new();
        for bsp in bsps {
            for (c, seams) in bsp.cluster_seam_indices.iter().enumerate() {
                if seams.is_empty() {
                    continue;
                }
                let start = ClusterReference { bsp: bsp.bsp, cluster: c as u16 };
                if seen.contains_key(&start) {
                    continue;
                }
                let mut set = vec![start];
                let mut i = 0;
                while i < set.len() {
                    for next in self.connected_cluster_references(set[i], false) {
                        if !set.contains(&next) {
                            set.push(next);
                        }
                    }
                    i += 1;
                }
                for &m in &set {
                    seen.insert(m, ());
                }
                if set.len() < 2 {
                    continue;
                }
                set.sort_by_key(|r| (r.bsp, r.cluster));
                let root = set[0];
                for &m in &set {
                    self.roots.insert(m, root);
                }
                self.members.insert(root, set);
            }
        }
    }
}

/// `structure_seams_connected_cluster_references_add`: a cluster is listed
/// once, up to [`MAXIMUM_SEAM_CONNECTED_CLUSTER_REFERENCES`].
fn push_unique(out: &mut Vec<ClusterReference>, r: ClusterReference) {
    if out.len() < MAXIMUM_SEAM_CONNECTED_CLUSTER_REFERENCES && !out.contains(&r) {
        out.push(r);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(x: f32) -> RealPoint3d {
        RealPoint3d { x, y: 0.0, z: 0.0 }
    }

    fn bsp(index: BspIndex, identifier: [i32; 4], on_seam: &[(u16, f32)], clusters: usize) -> SeamBspInput {
        let mut cluster_seam_indices = vec![Vec::new(); clusters];
        for &(c, _) in on_seam {
            cluster_seam_indices[c as usize].push(0);
        }
        SeamBspInput {
            bsp: index,
            seams: vec![SeamIdentifierInput { identifier, clusters: on_seam.iter().map(|&(c, x)| (c, at(x))).collect() }],
            cluster_seam_indices,
        }
    }

    #[test]
    fn clusters_pair_by_center_within_two_tenths_and_the_set_roots_at_the_lowest_bsp() {
        let a = bsp(0, [1, 2, 3, 4], &[(3, 10.0), (5, 20.0)], 6);
        // Cluster 1 is 0.15 from a's cluster 3; cluster 2 is 0.5 from a's 5.
        let b = bsp(2, [1, 2, 3, 4], &[(1, 10.15), (2, 20.5)], 3);
        let map = SeamMap::build(&[a, b], None);
        let r = |bsp, cluster| ClusterReference { bsp, cluster };
        assert_eq!(map.connected_cluster_references(r(0, 3), false), [r(2, 1)]);
        assert_eq!(map.connected_cluster_references(r(2, 1), false), [r(0, 3)]);
        // b's cluster 2 matched nothing: it sees every partnerless entry of a.
        assert_eq!(map.connected_cluster_references(r(2, 2), false), [r(0, 5)]);
        assert_eq!(map.root(r(2, 1)), r(0, 3));
        assert_eq!(map.members(r(0, 3)), [r(0, 3), r(2, 1)]);
        assert_eq!(map.root(r(0, 0)), r(0, 0));
        assert!(map.errors.iter().any(|e| e.contains("unmatched cluster 2")));
    }

    /// A cluster whose entry has no partner sees every partnerless entry of
    /// the other side, but a cluster behind two such entries (or behind two
    /// seams) is listed once.
    #[test]
    fn a_partnerless_entry_lists_no_cluster_twice() {
        let a = bsp(0, [1, 2, 3, 4], &[(3, 10.0), (3, 12.0), (5, 20.0)], 6);
        let b = bsp(1, [1, 2, 3, 4], &[(1, 50.0)], 2);
        let map = SeamMap::build(&[a, b], None);
        let r = |bsp, cluster| ClusterReference { bsp, cluster };
        assert_eq!(map.connected_cluster_references(r(1, 1), false), [r(0, 3), r(0, 5)]);
    }

    #[test]
    fn mismatched_identifiers_connect_nothing() {
        let a = bsp(0, [1, 2, 3, 4], &[(3, 10.0)], 4);
        let b = bsp(1, [9, 9, 9, 9], &[(1, 10.0)], 2);
        let map = SeamMap::build(&[a, b], None);
        let r = |bsp, cluster| ClusterReference { bsp, cluster };
        assert!(map.connected_cluster_references(r(0, 3), false).is_empty());
        assert!(map.errors.iter().any(|e| e.contains("mismatched seam identifiers")));
    }
}
