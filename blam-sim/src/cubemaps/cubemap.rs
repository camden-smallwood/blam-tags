//! Each structure cluster's cubemap list, built from the scenario's
//! `cubemaps[]` as tool builds it when it loads a BSP (Halo 3 MCC
//! `tool.exe` `structure_bsp_build_cubemaps_from_scenario` `0x140AB84B0`,
//! called unconditionally from the BSP-load wrapper `0x140938160`).
//!
//! Loose sbsps hold empty `cluster cubemaps` in every cluster; the game
//! reads entry 0's `cubemap bitmap index` for structure (image *n* of the
//! BSP's `cubemap bitmap group reference`) and searches the list for
//! objects. ODST builds the lists by the same rule at BSP activation
//! (`atlas_tag_test.exe` `0x140728680`; tool `0x140B225C0`).

use blam_tags::math::RealPoint3d;

use crate::structures::structure_cluster_palettes::ClusterBounds;

/// `k_max_cubemaps_per_cluster`: the `cluster cubemaps` block's maximum.
pub const MAX_CUBEMAPS_PER_CLUSTER: usize = 32;

/// One `cluster cubemaps` element (16 bytes in the tag).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClusterCubemap {
    /// `cubemap position`: the scenario cubemap's position.
    pub position: RealPoint3d,
    /// `scenario cubemap index`.
    pub scenario_cubemap_index: u16,
    /// `cubemap bitmap index`: the image of the BSP's cubemap bitmap.
    pub cubemap_bitmap_index: u16,
}

/// The cubemap lists of one BSP's clusters.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ClusterCubemaps {
    /// Per sbsp cluster, in order.
    pub clusters: Vec<Vec<ClusterCubemap>>,
    /// Per scenario cubemap: its bitmap index when it was assigned to this
    /// BSP (it lies in one of its clusters and the list had room).
    pub assigned: Vec<Option<u16>>,
    /// Cubemaps inside a cluster whose list was full (tool warns "exceeded
    /// the maximum number of cubemaps in a cluster; some will be dropped").
    pub dropped: usize,
}

impl ClusterCubemaps {
    /// How many cubemaps this BSP took: the image count its cubemap bitmap
    /// should have.
    pub fn assigned_count(&self) -> usize {
        self.assigned.iter().filter(|a| a.is_some()).count()
    }
}

/// `structure_bsp_build_cubemaps_from_scenario` (tool `0x140AB84B0`) for one
/// BSP. `cubemaps` are the scenario's `cubemaps[]/cubemap position`s (the
/// cubemap resource's, where the scenario has one); `bounds` the sbsp's
/// clusters; `cluster_at` the sbsp's point query: the leaf holding a point
/// (`structure_bsp3d_leaf_from_point` from node 0 of its collision BSP) and
/// that leaf's `cluster`, or `None` outside.
///
/// Returns `None` when the scenario has no cubemaps: tool then leaves the
/// lists as the sbsp holds them. Otherwise every list is cleared and:
///
/// 1. scenario cubemaps are walked in order; one whose position lies in a
///    cluster of this BSP is appended to that cluster's list with the next
///    bitmap index (a running count of the cubemaps appended to this BSP);
///    a full list (32) drops it and the count does not advance;
/// 2. if any were appended, every cluster whose list is still empty gets
///    one entry: the appended cubemap nearest the centre of its bounds
///    (squared distance summed y, x, z; first strictly smallest wins), with
///    that cubemap's bitmap index. A cluster with a bound of magnitude
///    1.8e19 or more measures from the origin instead.
pub fn structure_bsp_build_cubemaps_from_scenario(
    cubemaps: &[RealPoint3d],
    bounds: &[ClusterBounds],
    cluster_at: &dyn Fn(RealPoint3d) -> Option<u16>,
) -> Option<ClusterCubemaps> {
    if cubemaps.is_empty() {
        return None;
    }
    let mut out = ClusterCubemaps { clusters: vec![Vec::new(); bounds.len()], assigned: vec![None; cubemaps.len()], dropped: 0 };
    let mut next: u16 = 0;
    for (i, &position) in cubemaps.iter().enumerate() {
        let Some(cluster) = cluster_at(position).map(usize::from).filter(|&c| c < bounds.len()) else {
            continue;
        };
        let list = &mut out.clusters[cluster];
        if list.len() >= MAX_CUBEMAPS_PER_CLUSTER {
            out.dropped += 1;
            continue;
        }
        list.push(ClusterCubemap { position, scenario_cubemap_index: i as u16, cubemap_bitmap_index: next });
        out.assigned[i] = Some(next);
        next += 1;
    }
    if next == 0 {
        return Some(out);
    }
    for (cluster, b) in bounds.iter().enumerate() {
        if !out.clusters[cluster].is_empty() {
            continue;
        }
        let c = if b.values().iter().any(|v| v.abs() >= 1.8e19) { RealPoint3d { x: 0.0, y: 0.0, z: 0.0 } } else { b.centre() };
        let mut best = f32::MAX;
        let mut nearest = None;
        for (i, p) in cubemaps.iter().enumerate() {
            if out.assigned[i].is_none() {
                continue;
            }
            let d = (c.y - p.y) * (c.y - p.y) + (c.x - p.x) * (c.x - p.x) + (c.z - p.z) * (c.z - p.z);
            if best > d {
                best = d;
                nearest = Some(i);
            }
        }
        // Tool asserts one was found; with an appended cubemap and finite
        // distances there always is.
        if let Some(i) = nearest {
            out.clusters[cluster].push(ClusterCubemap {
                position: cubemaps[i],
                scenario_cubemap_index: i as u16,
                cubemap_bitmap_index: out.assigned[i].unwrap_or(0),
            });
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(x: f32) -> RealPoint3d {
        RealPoint3d { x, y: 0.0, z: 0.0 }
    }

    fn b(lo: f32, hi: f32) -> ClusterBounds {
        ClusterBounds { x: (lo, hi), y: (-1.0, 1.0), z: (-1.0, 1.0) }
    }

    #[test]
    fn running_index_and_nearest_fill() {
        // Clusters [0,10), [10,20), [20,30); cubemaps at 15, 100 (outside),
        // 5, 16.
        let bounds = [b(0.0, 10.0), b(10.0, 20.0), b(20.0, 30.0)];
        let at = |q: RealPoint3d| (q.x >= 0.0 && q.x < 30.0).then(|| (q.x / 10.0) as u16);
        let r = structure_bsp_build_cubemaps_from_scenario(&[p(15.0), p(100.0), p(5.0), p(16.0)], &bounds, &at).unwrap();
        assert_eq!(r.assigned, [Some(0), None, Some(1), Some(2)]);
        assert_eq!(r.assigned_count(), 3);
        assert_eq!(r.clusters[1].iter().map(|c| c.scenario_cubemap_index).collect::<Vec<_>>(), [0, 3]);
        assert_eq!(r.clusters[0][0].cubemap_bitmap_index, 1);
        // Cluster 2 (centre 25) holds none: it takes the nearest appended
        // cubemap, 16 (index 3, bitmap 2), not the unassigned one at 100.
        assert_eq!(r.clusters[2].len(), 1);
        assert_eq!((r.clusters[2][0].scenario_cubemap_index, r.clusters[2][0].cubemap_bitmap_index), (3, 2));
        assert!(structure_bsp_build_cubemaps_from_scenario(&[], &bounds, &at).is_none());
    }

    #[test]
    fn a_full_list_drops_without_advancing_the_count() {
        let bounds = [b(0.0, 10.0)];
        let at = |_: RealPoint3d| Some(0u16);
        let cubemaps = vec![p(1.0); MAX_CUBEMAPS_PER_CLUSTER + 2];
        let r = structure_bsp_build_cubemaps_from_scenario(&cubemaps, &bounds, &at).unwrap();
        assert_eq!(r.clusters[0].len(), MAX_CUBEMAPS_PER_CLUSTER);
        assert_eq!(r.dropped, 2);
        assert_eq!(r.assigned_count(), MAX_CUBEMAPS_PER_CLUSTER);
    }
}
