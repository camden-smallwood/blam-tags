//! Each structure cluster's cubemap list, built from the scenario's
//! `cubemaps[]` as the games build it when they load a BSP
//! (`structure_bsp_build_cubemaps_from_scenario`): Halo 3 tool `0x140AB84B0`,
//! called unconditionally from the BSP-load wrapper `0x140938160`; ODST tool
//! `0x140B225C0`; Reach `0x140356DF0`; Halo 4 `0x14044CCC0`; H2AMP
//! `0x14044B9B0`.
//!
//! Loose sbsps hold empty `cluster cubemaps` in every cluster; the game
//! reads entry 0's `cubemap bitmap index` for structure (image *n* of the
//! BSP's `cubemap bitmap group reference`) and searches the list for
//! objects.

use std::collections::BTreeMap;
use std::sync::Arc;

use blam_tags::bitmap::BitmapHeader;
use blam_tags::game::GameId;
use blam_tags::math::RealPoint3d;
use blam_tags_definitions::runtime::TagReference;

use crate::cubemaps::cubemap_reach::{
    MAX_REFERENCE_POINTS, ReachClusterCubemap, ReachClusterCubemaps, ReachReferencePoint, cubemap_position_checksum, registration_point,
};
use crate::scenario::scenario::ScenarioCubemap;
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_zone_state::Level;
use crate::structures::structure_cluster_palettes::ClusterBounds;
use crate::structures::structures::{InstanceInfo, StructureClusterInfo};
use crate::tag_files::Tags;

/// `k_max_cubemaps_per_cluster`: the `cluster cubemaps` block's maximum. The
/// builder warns "exceeded the maximum number of cubemaps in a cluster; some
/// will be dropped".
pub const MAX_CUBEMAPS_PER_CLUSTER: usize = 32;

/// How a scenario cubemap finds its image in the BSP's cubemap bitmap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageRule {
    /// Halo 3, ODST: the images lie in the order the cubemaps are placed. One
    /// that lands in no cluster, or in a full list, takes no image.
    RunningCount,
    /// Reach on: the image whose registration point is the checksum of the
    /// cubemap's position; a cubemap without one is left out.
    PositionChecksum,
}

/// What one BSP's lists are made of.
pub struct CubemapSources<'a> {
    pub bsp: BspIndex,
    /// The scenario's, in its order.
    pub cubemaps: &'a [ScenarioCubemap],
    /// The registration points of the images of the BSP's cubemap bitmap, for
    /// [`ImageRule::PositionChecksum`]; `None` without a bitmap: the lists
    /// stay empty.
    pub registrations: Option<&'a [(i16, i16)]>,
    /// Halo 4 and H2AMP: a bitmap's only image is every cubemap's, whatever
    /// its registration point.
    pub sole_image_is_shared: bool,
    /// Per cluster of the BSP.
    pub bounds: &'a [ClusterBounds],
    /// The BSP's own point query: the leaf holding a point
    /// (`structure_bsp3d_leaf_from_point` from node 0 of its collision BSP)
    /// and that leaf's `cluster`, or `None` outside.
    pub cluster_at: &'a dyn Fn(RealPoint3d) -> Option<u16>,
}

/// One entry of a cluster's list: a cubemap at one of its points.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClusterCubemap {
    /// `cubemap position`: the scenario cubemap's position; from Reach on the
    /// reference point that lies in the cluster.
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
    /// Cubemaps, and from Reach on reference points, that met a full list.
    pub dropped: usize,
    /// Reach onward: the same lists with per-cubemap reference-point indices
    /// for the BSP's instance samples.
    pub reach: Option<Arc<ReachClusterCubemaps>>,
}

impl ClusterCubemaps {
    /// `None` in Halo 3 and ODST when the scenario has no cubemaps: the lists
    /// then stay as the sbsp holds them.
    pub fn build(sources: &CubemapSources<'_>, rule: ImageRule) -> Option<Self> {
        if rule == ImageRule::RunningCount && sources.cubemaps.is_empty() {
            return None;
        }
        let lists = place_cubemaps(sources, rule);
        let mut common = Self::from(&lists);
        if rule == ImageRule::PositionChecksum {
            common.reach = Some(Arc::new(lists));
        }
        Some(common)
    }
}

impl From<&ReachClusterCubemaps> for ClusterCubemaps {
    /// One entry for each cubemap and reference point, in the lists' order:
    /// the nearest entry is the nearest reference point.
    fn from(lists: &ReachClusterCubemaps) -> Self {
        let entries = |list: &Vec<ReachClusterCubemap>| -> Vec<ClusterCubemap> {
            list.iter()
                .flat_map(|element| {
                    element.reference_points.iter().map(|reference| ClusterCubemap {
                        position: reference.point,
                        scenario_cubemap_index: element.scenario_cubemap_index,
                        cubemap_bitmap_index: element.cubemap_bitmap_index,
                    })
                })
                .collect()
        };
        Self {
            clusters: lists.clusters.iter().map(entries).collect(),
            assigned: lists.images.iter().zip(&lists.placed).map(|(&image, &placed)| image.filter(|_| placed)).collect(),
            dropped: lists.dropped,
            reach: None,
        }
    }
}

/// `structure_bsp_build_cubemaps_from_scenario`. Every list is cleared; then:
///
/// 1. scenario cubemaps are walked in order, from Reach on only those whose
///    `manual bsp flags` are empty or name this BSP. Each takes its image by
///    `rule` and gives its points (the position, from Reach on also each
///    reference point) to the clusters holding them. Its first point in a
///    cluster appends an element, later ones in the same cluster join it;
/// 2. if any was placed, every cluster whose list is still empty gets one
///    element: the placed cubemap with the point nearest the center of its
///    bounds (first strictly smallest wins). A cluster with a bound of
///    magnitude 1.8e19 or more measures from the origin instead.
pub(super) fn place_cubemaps(sources: &CubemapSources<'_>, rule: ImageRule) -> ReachClusterCubemaps {
    let CubemapSources { bsp, cubemaps, registrations, sole_image_is_shared, bounds, cluster_at } = *sources;
    let mut out = ReachClusterCubemaps {
        clusters: vec![Vec::new(); bounds.len()],
        images: vec![None; cubemaps.len()],
        placed: vec![false; cubemaps.len()],
        ..ReachClusterCubemaps::default()
    };
    // The first image with a registration point is the one it names.
    let mut registered: BTreeMap<(i16, i16), u16> = BTreeMap::new();
    let mut sole_image = false;
    if rule == ImageRule::PositionChecksum {
        let Some(registrations) = registrations else { return out };
        for (image, &registration) in registrations.iter().enumerate() {
            registered.entry(registration).or_insert(image as u16);
        }
        sole_image = sole_image_is_shared && registrations.len() == 1;
    }
    let mut next = 0u16;
    for (index, cubemap) in cubemaps.iter().enumerate() {
        let image = match rule {
            ImageRule::RunningCount => Some(next),
            ImageRule::PositionChecksum if !cubemap.manual_bsps.is_empty() && !cubemap.manual_bsps.contains(bsp) => continue,
            ImageRule::PositionChecksum if sole_image => Some(0),
            ImageRule::PositionChecksum => registered.get(&registration_point(cubemap_position_checksum(cubemap.position))).copied(),
        };
        let Some(image) = image else {
            out.unmatched += 1;
            continue;
        };
        for reference in points(cubemap, rule) {
            if !reference.point.to_array().into_iter().all(f32::is_finite) {
                continue;
            }
            let Some(cluster) = cluster_at(reference.point).map(usize::from).filter(|&c| c < bounds.len()) else { continue };
            let list = &mut out.clusters[cluster];
            match list.iter().position(|element| usize::from(element.scenario_cubemap_index) == index) {
                Some(at) if list[at].reference_points.len() < MAX_REFERENCE_POINTS => list[at].reference_points.push(reference),
                None if list.len() < MAX_CUBEMAPS_PER_CLUSTER => {
                    list.push(ReachClusterCubemap {
                        scenario_cubemap_index: index as u16,
                        cubemap_bitmap_index: image,
                        reference_points: vec![reference],
                    });
                    out.placed[index] = true;
                }
                Some(_) | None => out.dropped += 1,
            }
        }
        match rule {
            ImageRule::RunningCount if out.placed[index] => {
                out.images[index] = Some(image);
                next += 1;
            }
            ImageRule::RunningCount => {}
            ImageRule::PositionChecksum => out.images[index] = Some(image),
        }
    }
    if !out.placed.contains(&true) {
        return out;
    }
    for (cluster, b) in bounds.iter().enumerate() {
        if !out.clusters[cluster].is_empty() {
            continue;
        }
        let center = if b.values().iter().any(|v| v.abs() >= 1.8e19) { RealPoint3d { x: 0.0, y: 0.0, z: 0.0 } } else { b.center() };
        let mut best = None;
        let mut best_distance = f32::MAX;
        for (index, cubemap) in cubemaps.iter().enumerate().filter(|&(index, _)| out.placed[index]) {
            for reference in points(cubemap, rule) {
                let distance = distance_squared(center, reference.point);
                if distance < best_distance {
                    best_distance = distance;
                    best = Some((index, reference));
                }
            }
        }
        // Tool asserts one was found; with a placed cubemap and finite
        // distances there always is.
        if let Some((index, reference)) = best {
            out.clusters[cluster].push(ReachClusterCubemap {
                scenario_cubemap_index: index as u16,
                cubemap_bitmap_index: out.images[index].unwrap_or(0),
                reference_points: vec![reference],
            });
            out.fallback_clusters += 1;
        }
    }
    out
}

/// The points that place `cubemap`, with their indices: 0 is its position.
fn points(cubemap: &ScenarioCubemap, rule: ImageRule) -> impl Iterator<Item = ReachReferencePoint> + '_ {
    let references: &[RealPoint3d] = match rule {
        ImageRule::RunningCount => &[],
        ImageRule::PositionChecksum => &cubemap.reference_points,
    };
    std::iter::once(cubemap.position)
        .chain(references.iter().copied())
        .enumerate()
        .map(|(index, point)| ReachReferencePoint { point, point_index: index as u32 })
}

/// Summed y, x, z, as every one of the builders and searches does.
pub(super) fn distance_squared(a: RealPoint3d, b: RealPoint3d) -> f32 {
    let (dx, dy, dz) = (a.x - b.x, a.y - b.y, a.z - b.z);
    (dy * dy + dx * dx) + dz * dz
}

/// The cluster of `bsp` alone that holds `point`.
pub(super) fn bsp_cluster_at(level: &Level, bsp: BspIndex, point: RealPoint3d) -> Option<u16> {
    let collision = level.collision.bsp(bsp)?;
    collision.cluster_of_leaf(collision.structure.bsp3d_test_point(point)?)
}

/// The lists of every active BSP, by `Level::bsps`: what objects search.
/// `None` where a cluster has no list of its own to search: before Halo 3, and
/// in Halo 3 and ODST when the scenario has no cubemaps.
pub fn level_cubemaps(level: &Level, tags: &Tags) -> Vec<Option<ClusterCubemaps>> {
    level
        .bsps
        .iter()
        .map(|bsp| match level.scenario.game {
            GameId::HaloCe | GameId::Halo2 | GameId::CampaignEvolved | GameId::Halo5 => None,
            GameId::Halo3 | GameId::Halo3Odst => {
                let cluster_at = |point| bsp_cluster_at(level, bsp.index, point);
                let sources = CubemapSources {
                    bsp: bsp.index,
                    cubemaps: &level.scenario.cubemaps,
                    registrations: None,
                    sole_image_is_shared: false,
                    bounds: &bsp.structure.parts.palettes.bounds,
                    cluster_at: &cluster_at,
                };
                ClusterCubemaps::build(&sources, ImageRule::RunningCount)
            }
            GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp => {
                let lists = ReachClusterCubemaps::build(level, bsp, tags);
                let mut common = ClusterCubemaps::from(&lists);
                common.reach = Some(Arc::new(lists));
                Some(common)
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// The dynamic cubemaps a level's draws bind (Halo 3's
// `render_method_submit_dynamic_cubemap` extern): each loaded BSP's bitmap,
// what a part or an instance resolves to.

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
    pub fn read_image_counts(&mut self, tags: &Tags) -> Vec<String> {
        let mut warnings = Vec::new();
        for b in &mut self.bsps {
            let Some(r) = &b.bitmap else { continue };
            match tags.runtime::<BitmapHeader>(r, &()) {
                Ok(bitmap) => b.images = Some(bitmap.images.len()),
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

/// A cluster part's cubemap: entry 0 of the cluster's list (the rebuilt lists
/// when the scenario has cubemaps, else the sbsp's own); `None` for an empty
/// list.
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

/// The image an object at `at` in `cluster` reflects, and the scenario cubemap
/// it is of. Halo 4 and Halo 2 Anniversary take image 0 of the BSP's bitmap
/// where the cluster's list is empty, as in all of Halo 2 Anniversary's kit
/// (`c_dynamic_cubemap_sample::search_for_cubemap_sample_in_cluster`, Halo 4 X
/// `0x82B96F30`); its scenario cubemap is then `u16::MAX`.
pub fn object_cluster_cubemap(game: GameId, lists: &ClusterCubemaps, cluster: u16, at: [f32; 3]) -> Option<(u16, u16)> {
    let first_image = || matches!(game, GameId::Halo4 | GameId::Halo2Amp).then_some((0, u16::MAX));
    nearest_cluster_cubemap(lists, cluster, at).or_else(first_image)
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

    fn build(positions: &[RealPoint3d], bounds: &[ClusterBounds], cluster_at: &dyn Fn(RealPoint3d) -> Option<u16>) -> Option<ClusterCubemaps> {
        let cubemaps: Vec<ScenarioCubemap> = positions.iter().map(|&position| ScenarioCubemap { position, ..Default::default() }).collect();
        let sources = CubemapSources { bsp: 0, cubemaps: &cubemaps, registrations: None, sole_image_is_shared: false, bounds, cluster_at };
        ClusterCubemaps::build(&sources, ImageRule::RunningCount)
    }

    #[test]
    fn running_index_and_nearest_fill() {
        // Clusters [0,10), [10,20), [20,30); cubemaps at 15, 100 (outside),
        // 5, 16.
        let bounds = [b(0.0, 10.0), b(10.0, 20.0), b(20.0, 30.0)];
        let at = |q: RealPoint3d| (q.x >= 0.0 && q.x < 30.0).then_some((q.x / 10.0) as u16);
        let r = build(&[p(15.0), p(100.0), p(5.0), p(16.0)], &bounds, &at).unwrap();
        assert_eq!(r.assigned, [Some(0), None, Some(1), Some(2)]);
        assert_eq!(r.clusters[1].iter().map(|c| c.scenario_cubemap_index).collect::<Vec<_>>(), [0, 3]);
        assert_eq!(r.clusters[0][0].cubemap_bitmap_index, 1);
        // Cluster 2 (center 25) holds none: it takes the nearest appended
        // cubemap, 16 (index 3, bitmap 2), not the unassigned one at 100.
        assert_eq!(r.clusters[2].len(), 1);
        assert_eq!((r.clusters[2][0].scenario_cubemap_index, r.clusters[2][0].cubemap_bitmap_index), (3, 2));
        assert!(build(&[], &bounds, &at).is_none());
    }

    #[test]
    fn a_full_list_drops_without_advancing_the_count() {
        let bounds = [b(0.0, 10.0)];
        let at = |_: RealPoint3d| Some(0u16);
        let cubemaps = vec![p(1.0); MAX_CUBEMAPS_PER_CLUSTER + 2];
        let r = build(&cubemaps, &bounds, &at).unwrap();
        assert_eq!(r.clusters[0].len(), MAX_CUBEMAPS_PER_CLUSTER);
        assert_eq!(r.dropped, 2);
        assert_eq!(r.assigned.iter().flatten().count(), MAX_CUBEMAPS_PER_CLUSTER);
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
        let entry = |bitmap: u16| ClusterCubemap { position: RealPoint3d { x: 0.0, y: 0.0, z: 0.0 }, scenario_cubemap_index: 0, cubemap_bitmap_index: bitmap };
        let lists = ClusterCubemaps { clusters: vec![vec![entry(4), entry(1)], vec![]], ..Default::default() };
        let stored = StructureClusterInfo { cubemaps: vec![(7, 6)], ..Default::default() };
        assert_eq!(structure_part_cubemap(Some(&lists), &stored, 0), Some(4), "entry 0, not the smallest");
        assert_eq!(structure_part_cubemap(Some(&lists), &stored, 1), None);
        assert_eq!(structure_part_cubemap(None, &stored, 0), Some(6), "without rebuilt lists, the sbsp's own");
        let instance = InstanceInfo { cubemap_index: Some(5), ..Default::default() };
        assert_eq!(instance_cubemap(&instance), 5);
        assert_eq!(instance_cubemap(&InstanceInfo::default()), 0);
    }
}
