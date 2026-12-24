//! Reach and Halo 4-family cluster cubemaps, built from the scenario's
//! `cubemaps[]` at BSP connect, and the samples drawn from those lists.
//! `structure_bsp_build_cubemaps_from_scenario`: Reach MCC `0x140356DF0`,
//! Halo 4 MCC `0x14044CCC0`, H2AMP `0x14044B9B0`, Halo 4 360 `0x833B3D60`.
//!
//! They differ from Halo 3 in three ways ([`super::cubemap`] builds the lists
//! of all):
//!
//! - a scenario cubemap's image is found by checksum, not by a running
//!   count: image *k* of the BSP's `cubemap bitmap group reference` is the
//!   one whose `registration point` equals the lookup3 checksum of the
//!   cubemap's position ×10 ([`cubemap_position_checksum`]); a cubemap with
//!   no such image is skipped, except that Halo 4 and H2AMP always use a
//!   bitmap's sole image;
//! - every `reference points[]` element is placed too, so a cubemap can land
//!   in several clusters, each element listing the points it holds;
//! - `manual bsp flags` restricts a cubemap to the BSPs it names.
//!
//! Loose sbsps hold empty lists and empty instance samples: both are built
//! again here, as the engine does.

use blam_tags::bitmap::BitmapHeader;
use blam_tags::game::GameId;
use blam_tags::math::RealPoint3d;

use crate::cubemaps::cubemap::{CubemapSources, ImageRule, bsp_cluster_at, distance_squared, place_cubemaps};
use crate::scenario::scenario_zone_state::{Level, LoadedBsp};
use crate::tag_files::Tags;

/// `reference points` per `cluster cubemaps` element (block maximum).
pub const MAX_REFERENCE_POINTS: usize = 15;

/// The seed `build_cubemap_position_checksum` passes to `fast_checksum_3`
/// (Reach 360 `0x8306E2E0`).
const CHECKSUM_SEED: u32 = 0x0621_2010;

/// `fast_checksum_3`: Bob Jenkins' lookup3 final mix over three words
/// (Reach MCC `0x1401B5750`, Halo 4 MCC `0x1401E6940`, H2AMP `0x1401E22F0`).
pub fn fast_checksum_3(seed: u32, k: [u32; 3]) -> u32 {
    let init = 0xDEAD_BEEFu32.wrapping_add(12).wrapping_add(seed);
    let (mut a, mut b, mut c) = (init.wrapping_add(k[0]), init.wrapping_add(k[1]), init.wrapping_add(k[2]));
    c ^= b;
    c = c.wrapping_sub(b.rotate_left(14));
    a ^= c;
    a = a.wrapping_sub(c.rotate_left(11));
    b ^= a;
    b = b.wrapping_sub(a.rotate_left(25));
    c ^= b;
    c = c.wrapping_sub(b.rotate_left(16));
    a ^= c;
    a = a.wrapping_sub(c.rotate_left(4));
    b ^= a;
    b = b.wrapping_sub(a.rotate_left(14));
    c ^= b;
    c = c.wrapping_sub(b.rotate_left(24));
    c
}

/// `build_cubemap_position_checksum` (Reach 360 `0x8306E2E0`, inlined in MCC
/// `0x140356DF0`): each coordinate ×10 in single precision, truncated toward
/// zero to a 32-bit integer, through [`fast_checksum_3`].
pub fn cubemap_position_checksum(p: RealPoint3d) -> u32 {
    // `as i32` truncates toward zero (and saturates, where C would be
    // undefined; no level coordinate comes near ±2^31 / 10).
    let k = |v: f32| (v * 10.0) as i32 as u32;
    fast_checksum_3(CHECKSUM_SEED, [k(p.x), k(p.y), k(p.z)])
}

/// The `registration point` an image carries for checksum `c`: the low and
/// high halves as signed 16-bit.
pub fn registration_point(c: u32) -> (i16, i16) {
    ((c & 0xFFFF) as u16 as i16, (c >> 16) as u16 as i16)
}

/// One reference point of a `cluster cubemaps` element.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReachReferencePoint {
    pub point: RealPoint3d,
    /// 0 = the cubemap's position, i + 1 = `reference points[i]`.
    pub point_index: u32,
}

/// One `cluster cubemaps` element.
#[derive(Debug, Clone, PartialEq)]
pub struct ReachClusterCubemap {
    pub scenario_cubemap_index: u16,
    /// Image of the BSP's cubemap bitmap.
    pub cubemap_bitmap_index: u16,
    pub reference_points: Vec<ReachReferencePoint>,
}

/// A cluster's reference selected by an instance or object.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReachCubemapSample {
    pub cluster: u16,
    /// Index into that cluster's list.
    pub cluster_cubemap: u16,
    /// Index into that element's reference points.
    pub reference_point: u16,
    pub bitmap_index: u16,
}

/// One BSP's lists.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ReachClusterCubemaps {
    /// Per sbsp cluster.
    pub clusters: Vec<Vec<ReachClusterCubemap>>,
    /// Per scenario cubemap: its image in this BSP's bitmap, when the
    /// checksum found one (whether or not a point landed here).
    pub images: Vec<Option<u16>>,
    /// Per scenario cubemap: it added an element to some cluster (a fallback
    /// candidate).
    pub placed: Vec<bool>,
    /// Cubemaps eligible for this BSP with no matching image.
    pub unmatched: usize,
    /// Elements or points dropped on a full block.
    pub dropped: usize,
    /// Clusters filled by the nearest-cubemap fallback.
    pub fallback_clusters: usize,
}

impl ReachClusterCubemaps {
    /// The lists of one BSP of the level.
    pub fn build(level: &Level, bsp: &LoadedBsp, tags: &Tags) -> Self {
        let cubemaps = level.scenario.cubemaps.as_slice();
        let sole_image_is_shared = match level.scenario.game {
            GameId::Halo4 | GameId::Halo2Amp => true,
            GameId::HaloCe | GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::CampaignEvolved | GameId::Halo5 => false,
        };
        // Reach names its bitmap `cubemap bitmap group reference`, Halo 4
        // `bsp specific cubemap`.
        let bitmap = level.scenario.bsps.get(usize::from(bsp.index)).and_then(|entry| entry.cubemap_bitmaps.as_ref().or(entry.cubemap.as_ref()));
        let registrations: Option<Vec<(i16, i16)>> = bitmap
            .filter(|_| !cubemaps.is_empty())
            .and_then(|bitmap| tags.noted(tags.runtime::<BitmapHeader>(bitmap, &())))
            .map(|bitmap| bitmap.images.iter().map(|image| (image.registration_point.x, image.registration_point.y)).collect());
        let cluster_at = |point| bsp_cluster_at(level, bsp.index, point);
        let sources = CubemapSources {
            bsp: bsp.index,
            cubemaps,
            registrations: registrations.as_deref(),
            sole_image_is_shared,
            bounds: &bsp.structure.parts.palettes.bounds,
            cluster_at: &cluster_at,
        };
        place_cubemaps(&sources, ImageRule::PositionChecksum)
    }

    /// The image a cluster part binds: its first element's bitmap index
    /// (`render_method_submit_dynamic_cubemap`, Reach `0x140809250` →
    /// `0x14081F2C0`); `None` draws the default cubemap.
    pub fn cluster_image(&self, cluster: usize) -> Option<u16> {
        self.clusters.get(cluster)?.first().map(|c| c.cubemap_bitmap_index)
    }
}

/// An instance's `cubemap sample 0` (`c_dynamic_cubemap_sample::update` Reach
/// `0x14081F390`, from `structure_bsp_connect_to_scenario_resources_locked`
/// `0x140128A20`): the reference point nearest `center` (the instance's
/// `world bounding sphere center`) over every element of the cluster holding
/// the center, or of `walked` when the center is in no cluster. `None` when
/// that cluster has no cubemaps.
pub fn instance_cubemap_sample(lists: &ReachClusterCubemaps, center: RealPoint3d, at_center: Option<u16>, walked: Option<u16>) -> Option<ReachCubemapSample> {
    let cluster = at_center.or(walked)?;
    nearest_reference(lists, center, cluster).map(|(_, sample)| sample)
}

/// [`instance_cubemap_sample`] for every instance of a BSP, by its index.
pub fn instance_cubemap_samples(level: &Level, bsp: &LoadedBsp, lists: &ReachClusterCubemaps) -> Vec<Option<ReachCubemapSample>> {
    let structure = &bsp.structure;
    // The game's `walked` is the cluster whose instance-group spheres it was
    // walking; here the first cluster whose mesh lists the instance in its
    // `instance buckets` `[inferred]`.
    let mut walked: Vec<Option<u16>> = vec![None; structure.instances.len()];
    for (cluster, info) in structure.clusters.iter().enumerate() {
        for &instance in info.instance_buckets.iter().flat_map(|bucket| &bucket.instances) {
            if let Some(first) = walked.get_mut(usize::from(instance)) {
                first.get_or_insert(cluster as u16);
            }
        }
    }
    structure
        .instances
        .iter()
        .zip(walked)
        .map(|(instance, walked)| {
            let center = instance.world_sphere_center;
            instance_cubemap_sample(lists, center, bsp_cluster_at(level, bsp.index, center), walked)
        })
        .collect()
}

fn nearest_reference(lists: &ReachClusterCubemaps, center: RealPoint3d, cluster: u16) -> Option<(f32, ReachCubemapSample)> {
    let list = lists.clusters.get(usize::from(cluster))?;
    let mut best = None;
    let mut best_distance = f32::MAX;
    for (e, element) in list.iter().enumerate() {
        for (r, reference) in element.reference_points.iter().enumerate() {
            let d = distance_squared(center, reference.point);
            if d < best_distance {
                best_distance = d;
                best = Some((
                    d,
                    ReachCubemapSample { cluster, cluster_cubemap: e as u16, reference_point: r as u16, bitmap_index: element.cubemap_bitmap_index },
                ));
            }
        }
    }
    best
}

/// A Halo 4/H2AMP object's sample at its world bounding-sphere center
/// (H4 MCC `0x1408A95B0` → `0x1408A9620`; H2AMP `0x1408A63B0` → `0x1408A6420`).
/// The caller locates the cluster and passes a previous sample only from this
/// BSP. `None` for an empty search binds image 0 of that BSP. A rejected
/// switch also binds image 0, retaining the prior reference ordinals.
pub fn halo4_object_cubemap_sample(
    lists: &ReachClusterCubemaps,
    center: RealPoint3d,
    cluster: u16,
    previous: Option<ReachCubemapSample>,
) -> Option<ReachCubemapSample> {
    let (distance, best) = nearest_reference(lists, center, cluster)?;
    if let Some(previous) = previous.filter(|sample| sample.cluster == cluster)
        && let Some(point) = lists.clusters[usize::from(cluster)]
            .get(usize::from(previous.cluster_cubemap))
            .and_then(|element| element.reference_points.get(usize::from(previous.reference_point)))
    {
        // Both the ordinary and first-person object-lighting callers pass 0.1f.
        let margin = 1.0_f32 - 0.1;
        let threshold = distance_squared(center, point.point) * (margin * margin);
        return Some(if distance < threshold { best } else { ReachCubemapSample { bitmap_index: 0, ..previous } });
    }
    Some(best)
}

/// A Reach level's cubemaps by checksum ([`ReachClusterCubemaps`]), as a draw
/// chooses among them: per BSP its cubemap bitmap and each cluster's image. A
/// draw's image is its instance's own (`cubemap sample 0` of a placed instance,
/// a cluster's first list element), else its cluster's; with no bitmap or
/// image, the default cube.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ReachCubemapChoices {
    /// `(bsp, bitmap path, image per cluster)`.
    pub bsps: Vec<(u8, Option<String>, Vec<Option<u16>>)>,
}

impl ReachCubemapChoices {
    /// The bitmap and image `instance` binds, `None` for the default cube.
    pub fn choice(&self, cluster: Option<(u8, u16)>, own: Option<u16>) -> Option<(&str, u16)> {
        let (bsp, cluster) = cluster?;
        let (_, path, clusters) = self.bsps.iter().find(|(b, _, _)| *b == bsp)?;
        let image = own.or_else(|| clusters.get(usize::from(cluster)).copied().flatten())?;
        Some((path.as_deref()?, image))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cubemaps::cubemap::{ClusterCubemap, ClusterCubemaps, MAX_CUBEMAPS_PER_CLUSTER};
    use crate::scenario::scenario::ScenarioCubemap;
    use crate::scenario::scenario_constants::{BspIndex, BspMask};
    use crate::structures::structure_cluster_palettes::ClusterBounds;

    fn place(
        bsp: BspIndex,
        cubemaps: &[ScenarioCubemap],
        registrations: Option<&[(i16, i16)]>,
        bounds: &[ClusterBounds],
        cluster_at: &dyn Fn(RealPoint3d) -> Option<u16>,
        sole_image_is_shared: bool,
    ) -> ReachClusterCubemaps {
        place_cubemaps(&CubemapSources { bsp, cubemaps, registrations, sole_image_is_shared, bounds, cluster_at }, ImageRule::PositionChecksum)
    }

    fn p(x: f32, y: f32, z: f32) -> RealPoint3d {
        RealPoint3d { x, y, z }
    }

    fn b(lo: f32, hi: f32) -> ClusterBounds {
        ClusterBounds { x: (lo, hi), y: (-1.0, 1.0), z: (-1.0, 1.0) }
    }

    #[test]
    fn the_checksum_is_lookup3_over_tenths() {
        // The same mix over the same keys gave 25 of 25 registration points of
        // forge_halo's cubemap bitmap.
        let zero = fast_checksum_3(CHECKSUM_SEED, [0, 0, 0]);
        assert_eq!(cubemap_position_checksum(p(0.0, 0.0, 0.0)), zero);
        // Truncation toward zero: 0.19 ×10 = 1.9 → 1 and −0.19 → −1.
        assert_eq!(cubemap_position_checksum(p(0.19, 0.0, 0.0)), fast_checksum_3(CHECKSUM_SEED, [1, 0, 0]));
        assert_eq!(cubemap_position_checksum(p(-0.19, 0.0, 0.0)), fast_checksum_3(CHECKSUM_SEED, [(-1i32) as u32, 0, 0]));
        // Positions a tenth apart give different points; within a tenth the
        // same.
        assert_ne!(cubemap_position_checksum(p(1.0, 2.0, 3.0)), cubemap_position_checksum(p(1.1, 2.0, 3.0)));
        assert_eq!(cubemap_position_checksum(p(1.01, 2.0, 3.0)), cubemap_position_checksum(p(1.05, 2.0, 3.0)));
        let (x, y) = registration_point(0x8001_7FFF);
        assert_eq!((x, y), (0x7FFF, -0x7FFF));
    }

    #[test]
    fn images_come_by_checksum_and_points_spread_over_clusters() {
        let bounds = [b(0.0, 10.0), b(10.0, 20.0), b(20.0, 30.0)];
        let at = |q: RealPoint3d| (q.x >= 0.0 && q.x < 30.0).then_some((q.x / 10.0) as u16);
        let a = ScenarioCubemap { position: p(5.0, 0.0, 0.0), reference_points: vec![p(15.0, 0.0, 0.0), p(6.0, 0.0, 0.0)], ..ScenarioCubemap::default() };
        let unmatched = ScenarioCubemap { position: p(25.0, 0.0, 0.0), ..ScenarioCubemap::default() };
        let other_bsp = ScenarioCubemap { position: p(25.0, 0.0, 0.0), manual_bsps: BspMask(0b10), ..ScenarioCubemap::default() };
        let c = ScenarioCubemap { position: p(16.0, 0.0, 0.0), ..ScenarioCubemap::default() };
        // The bitmap holds c's image first and a's second: images follow the
        // checksum, not the scenario order.
        let regs = [registration_point(cubemap_position_checksum(c.position)), registration_point(cubemap_position_checksum(a.position))];
        let r = place(0, &[a, unmatched, other_bsp, c], Some(&regs), &bounds, &at, false);
        assert_eq!(r.images, [Some(1), None, None, Some(0)]);
        assert_eq!(r.unmatched, 1);
        // Cluster 0: a with points 0 and 2; cluster 1: a (point 1), then c.
        assert_eq!(r.clusters[0].len(), 1);
        assert_eq!(r.clusters[0][0].reference_points.iter().map(|x| x.point_index).collect::<Vec<_>>(), [0, 2]);
        assert_eq!(r.clusters[1].iter().map(|e| e.scenario_cubemap_index).collect::<Vec<_>>(), [0, 3]);
        assert_eq!(r.cluster_image(1), Some(1));
        // Searched by objects, every reference point is an entry of its own.
        let entry = |x, scenario_cubemap_index, cubemap_bitmap_index| ClusterCubemap { position: p(x, 0.0, 0.0), scenario_cubemap_index, cubemap_bitmap_index };
        let entries = ClusterCubemaps::from(&r);
        assert_eq!(entries.clusters, [vec![entry(5.0, 0, 1), entry(6.0, 0, 1)], vec![entry(15.0, 0, 1), entry(16.0, 3, 0)], vec![entry(16.0, 3, 0)]]);
        assert_eq!(entries.assigned, [Some(1), None, None, Some(0)]);
        // Cluster 2 is empty: it takes the nearest placed point to x = 25,
        // c at 16 (not a's 15, and not the unmatched cubemap at 25).
        assert_eq!(r.clusters[2][0].scenario_cubemap_index, 3);
        assert_eq!(r.fallback_clusters, 1);
        // Without a bitmap nothing is placed.
        let none = place(0, &[ScenarioCubemap::default()], None, &bounds, &at, false);
        assert_eq!(none.placed, [false]);
        assert!(none.clusters.iter().all(Vec::is_empty));
    }

    #[test]
    fn halo4_single_image_does_not_require_a_registration_match() {
        let sources = [ScenarioCubemap::default()];
        let registered = registration_point(cubemap_position_checksum(sources[0].position));
        let wrong = (registered.0 ^ 1, registered.1);
        let bounds = [b(-1.0, 1.0), b(1.0, 3.0)];
        let at = |_| Some(0);
        let build = |images: Option<&[(i16, i16)]>, halo4| place(0, &sources, images, &bounds, &at, halo4);

        assert_eq!(build(Some(&[wrong]), false).images, [None]);
        let single = build(Some(&[wrong]), true);
        assert_eq!(single.images, [Some(0)]);
        assert_eq!((single.cluster_image(0), single.cluster_image(1)), (Some(0), Some(0)));
        assert_eq!(single.fallback_clusters, 1);

        for images in [None, Some(&[][..])] {
            let empty = build(images, true);
            assert_eq!(empty.images, [None]);
            assert_eq!(empty.clusters.len(), bounds.len());
            assert!(empty.clusters.iter().all(Vec::is_empty));
        }
        let empty = place(0, &[], Some(&[wrong]), &bounds, &at, true);
        assert_eq!(empty.clusters.len(), bounds.len());
        assert!(empty.clusters.iter().all(Vec::is_empty));
        assert!(empty.images.is_empty());
    }

    #[test]
    fn halo4_multiple_images_use_first_registration_match_and_respect_bsp_flags() {
        let allowed = ScenarioCubemap { position: p(1.0, 0.0, 0.0), manual_bsps: BspMask(1 << 2), ..ScenarioCubemap::default() };
        let unrestricted = ScenarioCubemap { position: p(2.0, 0.0, 0.0), ..ScenarioCubemap::default() };
        let unmatched = ScenarioCubemap { position: p(3.0, 0.0, 0.0), ..ScenarioCubemap::default() };
        let registration = |source: &ScenarioCubemap| registration_point(cubemap_position_checksum(source.position));
        let registrations = [registration(&unrestricted), registration(&allowed), registration(&allowed)];
        let sources = [allowed, unrestricted, unmatched];
        let build = |bsp| place(bsp, &sources, Some(&registrations), &[b(0.0, 4.0)], &|_| Some(0), true);
        let lists = build(2);
        assert_eq!(lists.images, [Some(1), Some(0), None]);
        assert_eq!(lists.unmatched, 1);
        assert_eq!(lists.clusters[0].iter().map(|e| e.scenario_cubemap_index).collect::<Vec<_>>(), [0, 1]);
        assert_eq!(build(1).images, [None, Some(0), None]);
    }

    #[test]
    fn cluster_and_reference_caps_keep_the_first_entries_and_points() {
        let source = ScenarioCubemap { reference_points: vec![p(1.0, 0.0, 0.0); MAX_REFERENCE_POINTS], ..ScenarioCubemap::default() };
        let sources = vec![source; MAX_CUBEMAPS_PER_CLUSTER + 1];
        let registration = registration_point(cubemap_position_checksum(sources[0].position));
        let lists = place(0, &sources, Some(&[registration]), &[b(-1.0, 2.0)], &|_| Some(0), false);

        assert_eq!(lists.placed.iter().filter(|&&placed| placed).count(), MAX_CUBEMAPS_PER_CLUSTER);
        assert!(!lists.placed[MAX_CUBEMAPS_PER_CLUSTER]);
        assert_eq!(lists.dropped, MAX_CUBEMAPS_PER_CLUSTER + MAX_REFERENCE_POINTS + 1);
        for (index, entry) in lists.clusters[0].iter().enumerate() {
            assert_eq!(usize::from(entry.scenario_cubemap_index), index);
            assert_eq!(entry.reference_points.len(), MAX_REFERENCE_POINTS);
            assert!(entry.reference_points.iter().enumerate().all(|(index, p)| p.point_index == index as u32));
        }
    }

    #[test]
    fn cluster_fallback_uses_all_source_points_and_keeps_the_first_tie() {
        let sources = [
            ScenarioCubemap { position: p(-10.0, 0.0, 0.0), reference_points: vec![p(-1.0, 0.0, 0.0), p(1.0, 0.0, 0.0)], ..ScenarioCubemap::default() },
            ScenarioCubemap { position: p(10.0, 0.0, 0.0), reference_points: vec![p(1.0, 0.0, 0.0)], ..ScenarioCubemap::default() },
        ];
        let bounds = [b(-11.0, -9.0), b(9.0, 11.0), b(-1.0, 1.0), b(1.8e19, 2.0e19)];
        let at = |q: RealPoint3d| {
            if q.x == -10.0 { Some(0) } else if q.x == 10.0 { Some(1) } else { None }
        };
        let registrations = sources.each_ref().map(|c| registration_point(cubemap_position_checksum(c.position)));
        let lists = place(0, &sources, Some(&registrations), &bounds, &at, true);

        assert_eq!(lists.fallback_clusters, 2);
        for index in [2, 3] {
            let fallback = &lists.clusters[index][0];
            assert_eq!(fallback.scenario_cubemap_index, 0);
            assert_eq!(fallback.reference_points, [ReachReferencePoint { point: p(-1.0, 0.0, 0.0), point_index: 1 }]);
        }
    }

    #[test]
    fn cubemap_distances_add_xy_before_z_and_ignore_nonfinite_candidates() {
        let origin = p(0.0, 0.0, 0.0);
        assert_eq!(distance_squared(origin, p(4096.0, 1.0, 1.0)), 16_777_216.0);
        let source = ScenarioCubemap {
            reference_points: vec![p(f32::NAN, 0.0, 0.0), p(f32::INFINITY, 0.0, 0.0), p(f32::MAX, 0.0, 0.0), p(8.0, 0.0, 0.0)],
            ..ScenarioCubemap::default()
        };
        let bounds = [b(0.0, 0.0), b(9.0, 9.0)];
        let at = |q: RealPoint3d| {
            assert!(q.x.is_finite(), "do not query collision with a nonfinite point");
            (q == origin).then_some(0)
        };
        let lists = place(0, &[source], Some(&[(0, 0)]), &bounds, &at, true);
        assert_eq!(lists.clusters[1][0].reference_points, [ReachReferencePoint { point: p(8.0, 0.0, 0.0), point_index: 4 }]);
        assert_eq!(halo4_object_cubemap_sample(&lists, p(f32::NAN, 0.0, 0.0), 0, None), None);
        assert_eq!(halo4_object_cubemap_sample(&lists, p(f32::MAX, 0.0, 0.0), 0, None), None);
        assert_eq!(instance_cubemap_sample(&lists, p(f32::INFINITY, 0.0, 0.0), Some(0), None), None);
    }

    #[test]
    fn halo4_object_repeats_zero_the_image_until_a_closer_reference_passes_the_margin() {
        let first = ReachClusterCubemap {
            scenario_cubemap_index: 3,
            cubemap_bitmap_index: 4,
            reference_points: vec![ReachReferencePoint { point: p(1.0, 0.0, 0.0), point_index: 7 }],
        };
        let mut lists = ReachClusterCubemaps { clusters: vec![vec![first], Vec::new()], ..ReachClusterCubemaps::default() };
        let origin = p(0.0, 0.0, 0.0);
        let old_point = p(1.0, 0.0, 0.0);
        let old = halo4_object_cubemap_sample(&lists, old_point, 0, None).unwrap();
        assert_eq!(old, ReachCubemapSample { cluster: 0, cluster_cubemap: 0, reference_point: 0, bitmap_index: 4 });
        let rejected = ReachCubemapSample { bitmap_index: 0, ..old };
        assert_eq!(halo4_object_cubemap_sample(&lists, old_point, 0, Some(old)), Some(rejected), "zero distance does not beat zero");
        assert_eq!(halo4_object_cubemap_sample(&lists, origin, 0, Some(old)), Some(rejected), "the same point still wins but cannot pass the margin");
        assert_eq!(halo4_object_cubemap_sample(&lists, origin, 1, Some(old)), None, "empty cluster");

        lists.clusters[0].push(ReachClusterCubemap {
            scenario_cubemap_index: 2,
            cubemap_bitmap_index: 6,
            reference_points: vec![ReachReferencePoint { point: p(0.9, 0.0, 0.0), point_index: 8 }],
        });
        let new = ReachCubemapSample { cluster: 0, cluster_cubemap: 1, reference_point: 0, bitmap_index: 6 };
        assert_eq!(halo4_object_cubemap_sample(&lists, origin, 0, None), Some(new));
        assert_eq!(halo4_object_cubemap_sample(&lists, origin, 0, Some(old)), Some(rejected), "exactly 90% of the distance is rejected");
        assert_eq!(halo4_object_cubemap_sample(&lists, origin, 0, Some(rejected)), Some(rejected), "image zero still carries a usable previous reference");
        assert_eq!(halo4_object_cubemap_sample(&lists, origin, 0, Some(ReachCubemapSample { cluster: 1, ..old })), Some(new));
        assert_eq!(halo4_object_cubemap_sample(&lists, origin, 0, Some(ReachCubemapSample { reference_point: 1, ..old })), Some(new));

        lists.clusters[0][1].reference_points[0].point.x = 0.89;
        assert_eq!(halo4_object_cubemap_sample(&lists, origin, 0, Some(rejected)), Some(new), "use the retained ordinal, even when the previous bitmap index is zero");
    }

    #[test]
    fn object_nearest_search_skips_bad_points_and_keeps_the_first_tie() {
        let first = ReachClusterCubemap {
            scenario_cubemap_index: 7,
            cubemap_bitmap_index: 2,
            reference_points: [f32::NAN, f32::INFINITY, f32::MAX, -2.0, 2.0]
                .into_iter()
                .enumerate()
                .map(|(index, x)| ReachReferencePoint { point: p(x, 0.0, 0.0), point_index: index as u32 })
                .collect(),
        };
        let second = ReachClusterCubemap {
            scenario_cubemap_index: 8,
            cubemap_bitmap_index: 1,
            reference_points: vec![ReachReferencePoint { point: p(2.0, 0.0, 0.0), point_index: 0 }],
        };
        let lists = ReachClusterCubemaps { clusters: vec![vec![first, second]], ..ReachClusterCubemaps::default() };
        let center = p(0.0, 0.0, 0.0);
        let expected = ReachCubemapSample { cluster: 0, cluster_cubemap: 0, reference_point: 3, bitmap_index: 2 };
        assert_eq!(halo4_object_cubemap_sample(&lists, center, 0, None), Some(expected));
        assert_eq!(instance_cubemap_sample(&lists, center, Some(0), None), Some(expected));
    }

    #[test]
    fn an_instance_takes_the_nearest_reference_point_of_its_cluster() {
        let bounds = [b(0.0, 10.0), b(10.0, 20.0)];
        let at = |q: RealPoint3d| (q.x >= 0.0 && q.x < 20.0).then_some((q.x / 10.0) as u16);
        let a = ScenarioCubemap { position: p(1.0, 0.0, 0.0), reference_points: vec![p(9.0, 0.0, 0.0)], ..ScenarioCubemap::default() };
        let c = ScenarioCubemap { position: p(11.0, 0.0, 0.0), ..ScenarioCubemap::default() };
        let regs = [registration_point(cubemap_position_checksum(a.position)), registration_point(cubemap_position_checksum(c.position))];
        let lists = place(0, &[a, c], Some(&regs), &bounds, &at, false);
        let s = instance_cubemap_sample(&lists, p(8.0, 0.0, 0.0), Some(0), None).unwrap();
        assert_eq!((s.cluster, s.cluster_cubemap, s.reference_point, s.bitmap_index), (0, 0, 1, 0));
        // At x = 10.5 the nearer point (9) is in cluster 0, but the instance
        // is in cluster 1: only that cluster's list is searched.
        let s = instance_cubemap_sample(&lists, p(10.5, 0.0, 0.0), Some(1), None).unwrap();
        assert_eq!(s.bitmap_index, 1);
        assert!(instance_cubemap_sample(&lists, p(0.0, 0.0, 0.0), None, None).is_none());
    }

    /// A draw takes its instance's own image, else its cluster's; another
    /// BSP, a cluster with no list, or a BSP with no bitmap take the default
    /// cube (the control: the cluster fallback is not the instance's image).
    #[test]
    fn cubemaps_follow_the_instance_then_the_cluster() {
        let table = ReachCubemapChoices { bsps: vec![(0, Some("c".to_owned()), vec![Some(4), None]), (1, None, vec![Some(2)])] };
        assert_eq!(table.choice(Some((0, 0)), Some(7)), Some(("c", 7)));
        assert_eq!(table.choice(Some((0, 0)), None), Some(("c", 4)));
        assert_ne!(table.choice(Some((0, 0)), None), table.choice(Some((0, 0)), Some(7)));
        assert_eq!(table.choice(Some((0, 1)), None), None, "no list");
        assert_eq!(table.choice(Some((1, 0)), Some(1)), None, "no bitmap");
        assert_eq!(table.choice(Some((5, 0)), Some(1)), None, "unknown BSP");
        assert_eq!(table.choice(None, Some(1)), None, "no cluster");
    }
}
