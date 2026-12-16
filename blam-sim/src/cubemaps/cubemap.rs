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

// ---------------------------------------------------------------------------
// The dynamic cubemaps a level's draws bind (Halo 3's
// `render_method_submit_dynamic_cubemap` extern): each loaded BSP's bitmap,
// what a part or an instance resolves to.

use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_zone_state::Level;
use crate::structures::structures::{InstanceInfo, StructureClusterInfo};
use crate::tag_files::BackendTags;
use blam_tags_definitions::runtime::TagReference;
use blam_tags::bitmap::Bitmap;

/// `rasterizer_globals` `default bitmaps[2]`: the default dynamic cube map.
pub const DEFAULT_DYNAMIC_CUBE_MAP: &str = "shaders\\default_bitmaps\\bitmaps\\default_dynamic_cube_map";

/// One loaded BSP's cubemap bitmap.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BspCubemaps {
    pub bsp: BspIndex,
    /// The scenario BSP reference's `cubemap bitmap group reference`.
    pub bitmap: Option<TagReference>,
    /// Its image count, once read ([`Halo3Cubemaps::read_image_counts`]).
    pub images: Option<usize>,
}

/// What a drawn thing binds as its two dynamic cubemaps.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CubemapChoice {
    /// Image `image` of the bitmap at `path`.
    Bitmap { path: String, image: u32 },
    /// The default cube texture.
    Default,
}

/// The level's cubemap bitmaps, per `Level::bsps` entry.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Halo3Cubemaps {
    pub bsps: Vec<BspCubemaps>,
}

impl Halo3Cubemaps {
    pub fn new(level: &Level) -> Self {
        let bsps = level
            .bsps
            .iter()
            .map(|b| BspCubemaps {
                bsp: b.index,
                bitmap: level.scenario.bsps.get(usize::from(b.index)).and_then(|s| s.cubemap_bitmaps.clone()),
                images: None,
            })
            .collect();
        Self { bsps }
    }

    /// Read each bitmap's image count (a bitmap that will not read keeps
    /// `None`, and every index into it resolves to the default).
    pub fn read_image_counts(&mut self, p: &BackendTags) -> Vec<String> {
        let mut warnings = Vec::new();
        for b in &mut self.bsps {
            let Some(r) = &b.bitmap else { continue };
            match p.read_reference(r) {
                Ok(tag) => match Bitmap::new(&tag) {
                    Ok(bitmap) => b.images = Some(bitmap.len()),
                    Err(error) => warnings.push(format!("{}: {error}", r.path)),
                },
                Err(error) => warnings.push(format!("{}: {error}", r.path)),
            }
        }
        warnings
    }

    /// `render_method_submit_dynamic_cubemap`'s resolve: `index` of `bsp`'s
    /// bitmap if the BSP is loaded, has a bitmap and `index` is below its
    /// image count (unknown counts accept any index ≥ 0); else the default.
    pub fn resolve(&self, bsp: BspIndex, index: Option<u16>) -> CubemapChoice {
        let Some(index) = index else { return CubemapChoice::Default };
        let Some(b) = self.bsps.iter().find(|b| b.bsp == bsp) else { return CubemapChoice::Default };
        let Some(r) = &b.bitmap else { return CubemapChoice::Default };
        if b.images.is_some_and(|n| usize::from(index) >= n) {
            return CubemapChoice::Default;
        }
        CubemapChoice::Bitmap { path: r.path.clone(), image: u32::from(index) }
    }
}

/// A cluster part's cubemap: entry 0 of the cluster's list (E-F's rebuilt
/// lists when the scenario has cubemaps, else the sbsp's own); `None` for
/// an empty list.
pub fn structure_part_cubemap(lists: Option<&ClusterCubemaps>, cluster: &StructureClusterInfo, cluster_index: u16) -> Option<u16> {
    match lists {
        Some(lists) => lists.clusters.get(usize::from(cluster_index))?.first().map(|e| e.cubemap_bitmap_index),
        None => cluster.cubemaps.first().and_then(|&(_, bitmap)| u16::try_from(bitmap).ok()),
    }
}

/// An instance's cubemap: its stored `cubemap 0 bitmap index` as stored
/// (a missing or negative one is 0, as the importer writes 0).
pub fn instance_cubemap(instance: &InstanceInfo) -> u16 {
    instance.cubemap_index.and_then(|i| u16::try_from(i).ok()).unwrap_or(0)
}

// ---------------------------------------------------------------------------
// A placed object's dynamic cubemap

/// An object's dynamic cubemap: both maps the same entry, blend 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ObjectCubemap {
    pub bsp: BspIndex,
    pub cluster: u16,
    /// The image of the BSP's `cubemap bitmap group reference`.
    pub bitmap_index: u16,
    pub scenario_cubemap: u16,
}

/// The cluster holding `p`: the first active BSP with a leaf there
/// (`scenario_cluster_reference_from_point`).
pub fn cluster_at(level: &Level, p: [f32; 3]) -> Option<(BspIndex, u16)> {
    let point = RealPoint3d { x: p[0], y: p[1], z: p[2] };
    let (bsp, leaf) = level.collision.leaf_at(level.active, point)?;
    let cluster = level.collision.bsp(bsp)?.cluster_of_leaf(leaf)?;
    Some((bsp, cluster))
}

/// The nearest entry of `cluster`'s list (squared distance, first strictly
/// smallest), as `c_dynamic_cubemap_sample` searches it.
pub fn nearest_cluster_cubemap(lists: &ClusterCubemaps, cluster: u16, at: [f32; 3]) -> Option<(u16, u16)> {
    let list = lists.clusters.get(usize::from(cluster))?;
    let mut best: Option<(f32, u16, u16)> = None;
    for entry in list {
        let p = entry.position.to_array();
        let d = (0..3).map(|i| (p[i] - at[i]) * (p[i] - at[i])).sum::<f32>();
        if best.is_none_or(|(b, _, _)| d < b) {
            best = Some((d, entry.cubemap_bitmap_index, entry.scenario_cubemap_index));
        }
    }
    best.map(|(_, bitmap, scenario)| (bitmap, scenario))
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

#[cfg(test)]
mod halo3_tests {
    use super::*;

    fn cubemaps() -> Halo3Cubemaps {
        Halo3Cubemaps {
            bsps: vec![
                BspCubemaps { bsp: 0, bitmap: Some(TagReference { group: Some(u32::from_be_bytes(*b"bitm")), path: "a_000_cubemaps".into() }), images: Some(3) },
                BspCubemaps { bsp: 1, bitmap: None, images: None },
                BspCubemaps { bsp: 2, bitmap: Some(TagReference { group: Some(u32::from_be_bytes(*b"bitm")), path: "a_002_cubemaps".into() }), images: None },
            ],
        }
    }

    #[test]
    fn the_extern_resolves_as_the_engine_does() {
        let c = cubemaps();
        assert_eq!(c.resolve(0, Some(2)), CubemapChoice::Bitmap { path: "a_000_cubemaps".into(), image: 2 });
        assert_eq!(c.resolve(0, Some(3)), CubemapChoice::Default, "past the image count");
        assert_eq!(c.resolve(0, None), CubemapChoice::Default, "an empty list");
        assert_eq!(c.resolve(1, Some(0)), CubemapChoice::Default, "no bitmap on the BSP");
        assert_eq!(c.resolve(5, Some(0)), CubemapChoice::Default, "a BSP not loaded");
        assert_eq!(c.resolve(2, Some(9)), CubemapChoice::Bitmap { path: "a_002_cubemaps".into(), image: 9 }, "an unread count accepts it");
    }

    #[test]
    fn parts_take_entry_zero_and_instances_their_stored_index() {
        use crate::cubemaps::cubemap::ClusterCubemap;
        use blam_tags::math::RealPoint3d;
        let entry = |bitmap: u16| ClusterCubemap { position: RealPoint3d { x: 0.0, y: 0.0, z: 0.0 }, scenario_cubemap_index: 0, cubemap_bitmap_index: bitmap };
        let lists = ClusterCubemaps { clusters: vec![vec![entry(4), entry(1)], vec![]], assigned: Vec::new(), dropped: 0 };
        let stored = StructureClusterInfo { cubemaps: vec![(7, 6)], ..Default::default() };
        assert_eq!(structure_part_cubemap(Some(&lists), &stored, 0), Some(4), "entry 0, not the smallest");
        assert_eq!(structure_part_cubemap(Some(&lists), &stored, 1), None);
        assert_eq!(structure_part_cubemap(None, &stored, 0), Some(6), "without rebuilt lists, the sbsp's own");
        let instance = InstanceInfo { cubemap_index: Some(5), ..Default::default() };
        assert_eq!(instance_cubemap(&instance), 5);
        assert_eq!(instance_cubemap(&InstanceInfo::default()), 0);
    }
}
