//! Reach and Halo 4-family cluster cubemaps, built from the scenario's
//! `cubemaps[]` at BSP connect, and the samples drawn from those lists.
//! `structure_bsp_build_cubemaps_from_scenario`: Reach MCC `0x140356DF0`,
//! Halo 4 MCC `0x14044CCC0`, H2AMP `0x14044B9B0`, Halo 4 360 `0x833B3D60`.
//!
//! Both differ from Halo 3 ([`super::cubemap`]) in three ways:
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
//! Loose sbsps hold empty lists and empty instance samples (3-reach §1.2):
//! the previewer rebuilds both, as the engine does.

use blam_tags::game::GameId;
use blam_tags::math::RealPoint3d;
use blam_tags::tag_files::tag_fields::TagFieldData;
use blam_tags_definitions::runtime::TagReference;

use crate::scenario::scenario::ScenarioCubemap;
use crate::scenario::scenario_constants::{BspIndex, BspMask};
use crate::scenario::scenario_zone_state::{Level, LoadedBsp};
use crate::structures::structure_cluster_palettes::ClusterBounds;
use crate::tag_files::BackendTags;

/// `cluster cubemaps` per cluster (block maximum; the builder warns
/// "exceeded the maximum number of cubemaps in a cluster; some will be
/// dropped").
pub const MAX_CUBEMAPS_PER_CLUSTER: usize = 32;
/// `reference points` per `cluster cubemaps` element (block maximum).
pub const MAX_REFERENCE_POINTS: usize = 15;

/// The seed `build_cubemap_position_checksum` passes to `fast_checksum_3`
/// (X `0x8306E2E0`; 3-reach §1.1).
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

/// `build_cubemap_position_checksum` (X `0x8306E2E0`, inlined in M
/// `0x140356DF0`): each coordinate ×10 in single precision, truncated toward
/// zero to a 32-bit integer, through [`fast_checksum_3`].
pub fn cubemap_position_checksum(p: RealPoint3d) -> u32 {
    // `as i32` truncates toward zero (and saturates, where C would be
    // undefined; no level coordinate comes near ±2^31 / 10).
    let k = |v: f32| (v * 10.0) as i32 as u32;
    fast_checksum_3(CHECKSUM_SEED, [k(p.x), k(p.y), k(p.z)])
}

/// The `registration point` an image carries for checksum `c`: the low and
/// high halves as signed 16-bit (3-reach §1.1).
pub fn registration_point(c: u32) -> (i16, i16) {
    ((c & 0xFFFF) as u16 as i16, (c >> 16) as u16 as i16)
}

/// One scenario cubemap as the builder reads it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ReachCubemapSource {
    /// `cubemap position` (point index 0).
    pub position: RealPoint3d,
    /// `reference points[i]/reference point` (point index i + 1).
    pub reference_points: Vec<RealPoint3d>,
    /// `manual bsp flags`: empty means every BSP.
    pub manual_bsps: BspMask,
}

pub(crate) fn cubemap_sources(cubemaps: &[ScenarioCubemap]) -> Vec<ReachCubemapSource> {
    cubemaps
        .iter()
        .map(|c| ReachCubemapSource { position: c.position, reference_points: c.reference_points.clone(), manual_bsps: c.manual_bsps })
        .collect()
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
    /// The image a cluster part binds: its first element's bitmap index
    /// (`render_method_submit_dynamic_cubemap`, M `0x140809250` →
    /// `0x14081F2C0`); `None` draws the default cubemap.
    pub fn cluster_image(&self, cluster: usize) -> Option<u16> {
        self.clusters.get(cluster)?.first().map(|c| c.cubemap_bitmap_index)
    }

    /// How many scenario cubemaps were placed in this BSP.
    pub fn placed_count(&self) -> usize {
        self.placed.iter().filter(|&&p| p).count()
    }
}

/// `structure_bsp_build_cubemaps_from_scenario` (M `0x140356DF0`; 3-reach
/// §1.2) for BSP `bsp`.
///
/// `registration_points` are the BSP's cubemap bitmap's images' points, in
/// image order; `None` when the BSP has no cubemap bitmap (the lists stay
/// empty). `cluster_at` is the BSP's leaf query (`scenario_leaf_index_from_point`
/// → sbsp `leaves[leaf]/cluster`).
///
/// 1. Every list is cleared; nothing more without a bitmap.
/// 2. Each scenario cubemap in order whose manual flags are empty or name
///    this BSP: its image by checksum (none → skipped); its points (position,
///    then each reference point) each to the cluster holding it (none →
///    dropped). The first point of the cubemap in a cluster appends an
///    element with that point; later points of it in the same cluster append
///    to that element.
/// 3. If any cubemap was placed, every cluster still empty takes the placed
///    cubemap whose point is nearest the centre of its bounds (the origin
///    when a bound is 1.8e19 or more), with that one point.
pub fn structure_bsp_build_cubemaps_from_scenario_reach(
    bsp: BspIndex,
    cubemaps: &[ReachCubemapSource],
    registration_points: Option<&[(i16, i16)]>,
    bounds: &[ClusterBounds],
    cluster_at: &dyn Fn(RealPoint3d) -> Option<u16>,
) -> ReachClusterCubemaps {
    structure_bsp_build_cubemaps(bsp, cubemaps, registration_points, bounds, cluster_at, false)
}

pub(crate) fn bsp_cubemap_cluster_query(level: &Level, bsp: BspIndex) -> impl Fn(RealPoint3d) -> Option<u16> + '_ {
    let collision = level.collision.bsp(bsp);
    move |point| collision.and_then(|c| c.structure.bsp3d_test_point(point).and_then(|leaf| c.cluster_of_leaf(leaf)))
}

/// Read the BSP's image registration points once, keeping their image ordinals.
fn bitmap_registrations(p: &BackendTags, r: &TagReference, warnings: &mut Vec<String>) -> Option<Vec<(i16, i16)>> {
    let t = match p.read_reference_shared(r) {
        Ok(t) => t,
        Err(e) => {
            warnings.push(format!("cubemap bitmap {}: {e}", r.path));
            return None;
        }
    };
    let images = t.root().field("bitmaps").and_then(|f| f.as_block())?;
    Some(
        images
            .iter()
            .map(|image| match image.field("registration point").and_then(|f| f.value()) {
                Some(TagFieldData::Point2d(q)) => (q.x, q.y),
                _ => (i16::MIN, i16::MIN),
            })
            .collect(),
    )
}

pub(crate) fn build_bsp_cubemaps(
    p: &BackendTags,
    level: &Level,
    bsp: &LoadedBsp,
    cubemaps: &[ReachCubemapSource],
    bitmap: Option<&TagReference>,
    warnings: &mut Vec<String>,
) -> ReachClusterCubemaps {
    let bounds: Vec<ClusterBounds> = bsp
        .structure
        .clusters
        .iter()
        .map(|c| ClusterBounds { x: (c.bounds[0].lower, c.bounds[0].upper), y: (c.bounds[1].lower, c.bounds[1].upper), z: (c.bounds[2].lower, c.bounds[2].upper) })
        .collect();
    let halo4 = matches!(level.scenario.game, GameId::Halo4 | GameId::Halo2Amp);
    let registrations = if halo4 && cubemaps.is_empty() { None } else { bitmap.and_then(|r| bitmap_registrations(p, r, warnings)) };
    structure_bsp_build_cubemaps(bsp.index, cubemaps, registrations.as_deref(), &bounds, &bsp_cubemap_cluster_query(level, bsp.index), halo4)
}

fn structure_bsp_build_cubemaps(
    bsp: BspIndex,
    cubemaps: &[ReachCubemapSource],
    registration_points: Option<&[(i16, i16)]>,
    bounds: &[ClusterBounds],
    cluster_at: &dyn Fn(RealPoint3d) -> Option<u16>,
    halo4: bool,
) -> ReachClusterCubemaps {
    let mut out = ReachClusterCubemaps {
        clusters: vec![Vec::new(); bounds.len()],
        images: vec![None; cubemaps.len()],
        placed: vec![false; cubemaps.len()],
        ..ReachClusterCubemaps::default()
    };
    let Some(registrations) = registration_points else { return out };
    for (j, cubemap) in cubemaps.iter().enumerate() {
        if !cubemap.manual_bsps.is_empty() && !cubemap.manual_bsps.contains(bsp) {
            continue;
        }
        // H4/H2AMP use the sole image regardless of its registration point.
        let image = if halo4 && registrations.len() == 1 {
            Some(0)
        } else {
            let key = registration_point(cubemap_position_checksum(cubemap.position));
            registrations.iter().position(|&r| r == key)
        };
        let Some(k) = image else {
            out.unmatched += 1;
            continue;
        };
        let k = k as u16;
        out.images[j] = Some(k);
        let points = std::iter::once(cubemap.position).chain(cubemap.reference_points.iter().copied());
        for (point_index, point) in points.enumerate() {
            if !point.to_array().into_iter().all(f32::is_finite) {
                continue;
            }
            let Some(cluster) = cluster_at(point).map(usize::from).filter(|&c| c < bounds.len()) else { continue };
            let list = &mut out.clusters[cluster];
            let reference = ReachReferencePoint { point, point_index: point_index as u32 };
            match list.iter().position(|e| e.scenario_cubemap_index == j as u16) {
                Some(at) if list[at].reference_points.len() < MAX_REFERENCE_POINTS => list[at].reference_points.push(reference),
                Some(_) => out.dropped += 1,
                None if list.len() < MAX_CUBEMAPS_PER_CLUSTER => {
                    list.push(ReachClusterCubemap { scenario_cubemap_index: j as u16, cubemap_bitmap_index: k, reference_points: vec![reference] });
                    out.placed[j] = true;
                }
                None => out.dropped += 1,
            }
        }
    }
    if !out.placed.iter().any(|&p| p) {
        return out;
    }
    for (cluster, b) in bounds.iter().enumerate() {
        if !out.clusters[cluster].is_empty() {
            continue;
        }
        let c = if b.values().iter().any(|v| v.abs() >= 1.8e19) { RealPoint3d { x: 0.0, y: 0.0, z: 0.0 } } else { b.centre() };
        let mut best = None;
        let mut best_distance = f32::MAX;
        for (j, cubemap) in cubemaps.iter().enumerate() {
            if !out.placed[j] {
                continue;
            }
            let points = std::iter::once(cubemap.position).chain(cubemap.reference_points.iter().copied());
            for (point_index, point) in points.enumerate() {
                let d = distance_squared(c, point);
                if d < best_distance {
                    best_distance = d;
                    best = Some((j, ReachReferencePoint { point, point_index: point_index as u32 }));
                }
            }
        }
        if let Some((j, reference)) = best {
            out.clusters[cluster].push(ReachClusterCubemap {
                scenario_cubemap_index: j as u16,
                cubemap_bitmap_index: out.images[j].unwrap_or(0),
                reference_points: vec![reference],
            });
            out.fallback_clusters += 1;
        }
    }
    out
}

fn distance_squared(a: RealPoint3d, b: RealPoint3d) -> f32 {
    let (dx, dy, dz) = (a.x - b.x, a.y - b.y, a.z - b.z);
    (dy * dy + dx * dx) + dz * dz
}

/// An instance's `cubemap sample 0` (`c_dynamic_cubemap_sample::update` M
/// `0x14081F390`, from `structure_bsp_connect_to_scenario_resources_locked`
/// M `0x140128A20`; 3-reach §1.2): the reference point nearest `centre` (the
/// instance's `world bounding sphere center`) over every element of the
/// cluster holding the centre, or of `walked` when the centre is in no
/// cluster. `None` when that cluster has no cubemaps.
///
/// The game's `walked` is the cluster whose instance-group spheres it was
/// walking; the caller passes the first cluster whose mesh lists the
/// instance in its `instance buckets` `[inferred]`.
pub fn instance_cubemap_sample(lists: &ReachClusterCubemaps, centre: RealPoint3d, at_centre: Option<u16>, walked: Option<u16>) -> Option<ReachCubemapSample> {
    let cluster = at_centre.or(walked)?;
    nearest_reference(lists, centre, cluster).map(|(_, sample)| sample)
}

fn nearest_reference(lists: &ReachClusterCubemaps, centre: RealPoint3d, cluster: u16) -> Option<(f32, ReachCubemapSample)> {
    let list = lists.clusters.get(usize::from(cluster))?;
    let mut best = None;
    let mut best_distance = f32::MAX;
    for (e, element) in list.iter().enumerate() {
        for (r, reference) in element.reference_points.iter().enumerate() {
            let d = distance_squared(centre, reference.point);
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

/// A Halo 4/H2AMP object's sample at its world bounding-sphere centre
/// (H4 MCC `0x1408A95B0` → `0x1408A9620`; H2AMP `0x1408A63B0` → `0x1408A6420`).
/// The caller locates the cluster and passes a previous sample only from this
/// BSP. `None` for an empty search binds image 0 of that BSP. A rejected
/// switch also binds image 0, retaining the prior reference ordinals.
pub fn halo4_object_cubemap_sample(
    lists: &ReachClusterCubemaps,
    centre: RealPoint3d,
    cluster: u16,
    previous: Option<ReachCubemapSample>,
) -> Option<ReachCubemapSample> {
    let (distance, best) = nearest_reference(lists, centre, cluster)?;
    if let Some(previous) = previous.filter(|sample| sample.cluster == cluster)
        && let Some(point) = lists.clusters[usize::from(cluster)]
            .get(usize::from(previous.cluster_cubemap))
            .and_then(|element| element.reference_points.get(usize::from(previous.reference_point)))
    {
        // Both the ordinary and first-person object-lighting callers pass 0.1f.
        let margin = 1.0_f32 - 0.1;
        let threshold = distance_squared(centre, point.point) * (margin * margin);
        return Some(if distance < threshold { best } else { ReachCubemapSample { bitmap_index: 0, ..previous } });
    }
    Some(best)
}

/// A Reach level's cubemaps by checksum, as a draw chooses among them
/// ([`structure_bsp_build_cubemaps_from_scenario_reach`]): per BSP its
/// cubemap bitmap and each cluster's image. A draw's image is its
/// instance's own (`cubemap sample 0` of a placed instance, a cluster's
/// first list element), else its cluster's; with no bitmap or image, the
/// default cube.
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

    fn p(x: f32, y: f32, z: f32) -> RealPoint3d {
        RealPoint3d { x, y, z }
    }

    fn b(lo: f32, hi: f32) -> ClusterBounds {
        ClusterBounds { x: (lo, hi), y: (-1.0, 1.0), z: (-1.0, 1.0) }
    }

    #[test]
    fn the_checksum_is_lookup3_over_tenths() {
        // Hand-checked against the script that matched forge_halo's 25 of 25
        // registration points (todo/scenario-preview/reach/cubesum.py): the
        // mix on all-zero keys.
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
        let at = |q: RealPoint3d| (q.x >= 0.0 && q.x < 30.0).then(|| (q.x / 10.0) as u16);
        let a = ReachCubemapSource { position: p(5.0, 0.0, 0.0), reference_points: vec![p(15.0, 0.0, 0.0), p(6.0, 0.0, 0.0)], manual_bsps: BspMask(0) };
        let unmatched = ReachCubemapSource { position: p(25.0, 0.0, 0.0), ..ReachCubemapSource::default() };
        let other_bsp = ReachCubemapSource { position: p(25.0, 0.0, 0.0), manual_bsps: BspMask(0b10), ..ReachCubemapSource::default() };
        let c = ReachCubemapSource { position: p(16.0, 0.0, 0.0), ..ReachCubemapSource::default() };
        // The bitmap holds c's image first and a's second: images follow the
        // checksum, not the scenario order.
        let regs = [registration_point(cubemap_position_checksum(c.position)), registration_point(cubemap_position_checksum(a.position))];
        let r = structure_bsp_build_cubemaps_from_scenario_reach(0, &[a, unmatched, other_bsp, c], Some(&regs), &bounds, &at);
        assert_eq!(r.images, [Some(1), None, None, Some(0)]);
        assert_eq!(r.unmatched, 1);
        // Cluster 0: a with points 0 and 2; cluster 1: a (point 1), then c.
        assert_eq!(r.clusters[0].len(), 1);
        assert_eq!(r.clusters[0][0].reference_points.iter().map(|x| x.point_index).collect::<Vec<_>>(), [0, 2]);
        assert_eq!(r.clusters[1].iter().map(|e| e.scenario_cubemap_index).collect::<Vec<_>>(), [0, 3]);
        assert_eq!(r.cluster_image(1), Some(1));
        // Cluster 2 is empty: it takes the nearest placed point to x = 25,
        // c at 16 (not a's 15, and not the unmatched cubemap at 25).
        assert_eq!(r.clusters[2][0].scenario_cubemap_index, 3);
        assert_eq!(r.fallback_clusters, 1);
        // Without a bitmap nothing is placed.
        let none = structure_bsp_build_cubemaps_from_scenario_reach(0, &[ReachCubemapSource::default()], None, &bounds, &at);
        assert_eq!(none.placed_count(), 0);
        assert!(none.clusters.iter().all(Vec::is_empty));
    }

    #[test]
    fn halo4_single_image_does_not_require_a_registration_match() {
        let sources = [ReachCubemapSource::default()];
        let registered = registration_point(cubemap_position_checksum(sources[0].position));
        let wrong = (registered.0 ^ 1, registered.1);
        let bounds = [b(-1.0, 1.0), b(1.0, 3.0)];
        let at = |_| Some(0);
        let build = |images: Option<&[(i16, i16)]>, halo4| structure_bsp_build_cubemaps(0, &sources, images, &bounds, &at, halo4);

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
        let empty = structure_bsp_build_cubemaps(0, &[], Some(&[wrong]), &bounds, &at, true);
        assert_eq!(empty.clusters.len(), bounds.len());
        assert!(empty.clusters.iter().all(Vec::is_empty));
        assert!(empty.images.is_empty());
    }

    #[test]
    fn halo4_multiple_images_use_first_registration_match_and_respect_bsp_flags() {
        let allowed = ReachCubemapSource { position: p(1.0, 0.0, 0.0), manual_bsps: BspMask(1 << 2), ..ReachCubemapSource::default() };
        let unrestricted = ReachCubemapSource { position: p(2.0, 0.0, 0.0), ..ReachCubemapSource::default() };
        let unmatched = ReachCubemapSource { position: p(3.0, 0.0, 0.0), ..ReachCubemapSource::default() };
        let registration = |source: &ReachCubemapSource| registration_point(cubemap_position_checksum(source.position));
        let registrations = [registration(&unrestricted), registration(&allowed), registration(&allowed)];
        let sources = [allowed, unrestricted, unmatched];
        let build = |bsp| structure_bsp_build_cubemaps(bsp, &sources, Some(&registrations), &[b(0.0, 4.0)], &|_| Some(0), true);
        let lists = build(2);
        assert_eq!(lists.images, [Some(1), Some(0), None]);
        assert_eq!(lists.unmatched, 1);
        assert_eq!(lists.clusters[0].iter().map(|e| e.scenario_cubemap_index).collect::<Vec<_>>(), [0, 1]);
        assert_eq!(build(1).images, [None, Some(0), None]);
    }

    #[test]
    fn cluster_and_reference_caps_keep_the_first_entries_and_points() {
        let source = ReachCubemapSource { reference_points: vec![p(1.0, 0.0, 0.0); MAX_REFERENCE_POINTS], ..ReachCubemapSource::default() };
        let sources = vec![source; MAX_CUBEMAPS_PER_CLUSTER + 1];
        let registration = registration_point(cubemap_position_checksum(sources[0].position));
        let lists = structure_bsp_build_cubemaps_from_scenario_reach(0, &sources, Some(&[registration]), &[b(-1.0, 2.0)], &|_| Some(0));

        assert_eq!(lists.placed_count(), MAX_CUBEMAPS_PER_CLUSTER);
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
            ReachCubemapSource { position: p(-10.0, 0.0, 0.0), reference_points: vec![p(-1.0, 0.0, 0.0), p(1.0, 0.0, 0.0)], ..ReachCubemapSource::default() },
            ReachCubemapSource { position: p(10.0, 0.0, 0.0), reference_points: vec![p(1.0, 0.0, 0.0)], ..ReachCubemapSource::default() },
        ];
        let bounds = [b(-11.0, -9.0), b(9.0, 11.0), b(-1.0, 1.0), b(1.8e19, 2.0e19)];
        let at = |q: RealPoint3d| {
            if q.x == -10.0 { Some(0) } else if q.x == 10.0 { Some(1) } else { None }
        };
        let registrations = sources.each_ref().map(|c| registration_point(cubemap_position_checksum(c.position)));
        let lists = structure_bsp_build_cubemaps(0, &sources, Some(&registrations), &bounds, &at, true);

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
        let source = ReachCubemapSource {
            reference_points: vec![p(f32::NAN, 0.0, 0.0), p(f32::INFINITY, 0.0, 0.0), p(f32::MAX, 0.0, 0.0), p(8.0, 0.0, 0.0)],
            ..ReachCubemapSource::default()
        };
        let bounds = [b(0.0, 0.0), b(9.0, 9.0)];
        let at = |q: RealPoint3d| {
            assert!(q.x.is_finite(), "do not query collision with a nonfinite point");
            (q == origin).then_some(0)
        };
        let lists = structure_bsp_build_cubemaps(0, &[source], Some(&[(0, 0)]), &bounds, &at, true);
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
        let centre = p(0.0, 0.0, 0.0);
        let expected = ReachCubemapSample { cluster: 0, cluster_cubemap: 0, reference_point: 3, bitmap_index: 2 };
        assert_eq!(halo4_object_cubemap_sample(&lists, centre, 0, None), Some(expected));
        assert_eq!(instance_cubemap_sample(&lists, centre, Some(0), None), Some(expected));
    }

    #[test]
    fn an_instance_takes_the_nearest_reference_point_of_its_cluster() {
        let bounds = [b(0.0, 10.0), b(10.0, 20.0)];
        let at = |q: RealPoint3d| (q.x >= 0.0 && q.x < 20.0).then(|| (q.x / 10.0) as u16);
        let a = ReachCubemapSource { position: p(1.0, 0.0, 0.0), reference_points: vec![p(9.0, 0.0, 0.0)], manual_bsps: BspMask(0) };
        let c = ReachCubemapSource { position: p(11.0, 0.0, 0.0), ..ReachCubemapSource::default() };
        let regs = [registration_point(cubemap_position_checksum(a.position)), registration_point(cubemap_position_checksum(c.position))];
        let lists = structure_bsp_build_cubemaps_from_scenario_reach(0, &[a, c], Some(&regs), &bounds, &at);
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
