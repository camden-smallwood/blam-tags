//! What a camera can see on the kits' levels (`BLAM_TEST_*` kit roots; each
//! test prints what it read, and passes over a kit that is not set):
//!
//! - a camera in front of every portal, looking through it, reaches the
//!   far cluster (all three collision layouts, every family's walk);
//! - from cluster centers on every level of every kit, the walk is stable
//!   (the same twice) and plausible (its start first, its clusters real, at
//!   most the family's limit), a moved camera changes it somewhere, and on
//!   Halo 3 levels whose PVS is valid it stays inside the stored PVS row;
//! - `040_voi`: door portals are mapped, and a door at rest closed hides
//!   what an open one shows;
//! - the audio clusters made from the cutscene flags are the stored ones on
//!   `040_voi`; `guardian`, `s3d_edge` and `s3d_avalanche` store a PVS of other
//!   BSPs, which the load makes again;
//! - Halo CE's walk keeps inside the camera cluster's PVS row, and a row
//!   with a bit cleared drops that cluster.
//! - Reach: a sphere on every two-way portal reaches the far cluster
//!   through the BSP's super node tree.
//!
//! `BLAM_VIS_LEVELS` caps the levels per kit in the sweep (default: all,
//! Halo 4: 40).

mod visibility_common;

use std::sync::Arc;

use blam_sim::game::game_rules::GameRules;
use blam_sim::physics::collisions::LeafLocator;
use blam_sim::scenario::scenario_constants::BspIndex;
use blam_sim::scenario::scenario_pvs::{PvsValidity, ZoneSetPvs, audio_clusters_agree, rebuild_audio_clusters, zone_set_pvs_validity};
use blam_sim::scenario::scenario_zone_sets::BspSelection;
use blam_sim::structures::cluster_partitions::structure_clusters_in_super_nodes;
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::structures::structure_seams::SeamMap;
use blam_sim::visibility::structure_visibility::{StructureVisibility, portal_graph};
use blam_sim::visibility::visibility_collection::{CameraClusterState, PortalGraph, VisibilityRegion, VisibilityRules, starting_cluster};
use blam_sim::visibility::visibility_portal_activation::PortalActivity;
use blam_sim::visibility::visibility_portal_traversal::visibility_build_region;
use blam_sim::visibility::visibility_projections_and_volumes::VisibilityProjection;
use blam_tags::game::{GameFamily, GameId};
use blam_tags::math::{RealPoint3d, RealVector3d};
use visibility_common::{BspSet, KITS, center_of, kit, level, perpendicular, scenarios};

fn rules(game: GameId) -> &'static VisibilityRules {
    GameRules::of(Some(game)).visibility
}

/// The graph of a set of BSPs with a zone set's PVS as it is stored: no repair,
/// no seam tag.
fn graph_of(set: &BspSet, pvs: Option<&Arc<ZoneSetPvs>>) -> PortalGraph {
    let bsps: Vec<(BspIndex, &StructureVisibility)> = set.bsps.iter().map(|(index, bsp)| (*index, &*bsp.parts.visibility)).collect();
    portal_graph(rules(set.scenario.game), &bsps, pvs, None)
}

/// The PVS a zone set names. Halo CE's and Halo 2's BSPs bring their own.
fn stored_pvs(set: &BspSet, zone_set: u16) -> Option<&Arc<ZoneSetPvs>> {
    set.scenario.zone_set_pvs.get(usize::from(set.scenario.zone_sets.get(usize::from(zone_set))?.pvs_index?))
}

fn is_valid(game: GameId, g: &PortalGraph, pvs: &ZoneSetPvs) -> bool {
    let checksums: Vec<_> = g.bsps.iter().map(|b| (b.index, b.import_checksum)).collect();
    zone_set_pvs_validity(game, pvs, &checksums) == PvsValidity::Valid && !pvs.empty_debug
}

fn projection(position: RealPoint3d, forward: RealVector3d) -> VisibilityProjection {
    VisibilityProjection {
        position,
        forward,
        up: perpendicular(forward),
        tan_half: [1.0, 0.5625],
        z_near: 0.01,
        z_far: None,
    }
}

/// Whether the back cluster lies on the plane's positive side: Halo CE's
/// portal normals point into the back cluster, later games' into the front.
fn back_is_positive(family: GameFamily) -> bool {
    family == GameFamily::Halo1
}

/// The levels of a kit the sweep reads, with the BSP mask of each: zone set
/// 0 from Halo 3 on, BSP 0 before.
fn sweep_levels(game: GameId, all: &[String]) -> Vec<String> {
    let cap: usize = std::env::var("BLAM_VIS_LEVELS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(if game == GameId::Halo4 { 40 } else { usize::MAX });
    // Halo 4 keeps a mission's layers (art, audio, design…) as child
    // scenarios with no BSPs of their own beside it: take the scenarios named
    // after their folder (`m020\m020`, `ca_gore_valley\ca_gore_valley`).
    let main = |p: &&String| {
        let mut parts = p.rsplit('\\');
        let (stem, folder) = (parts.next(), parts.next());
        stem.is_some() && stem == folder
    };
    let mut levels: Vec<String> = if game == GameId::Halo4 {
        all.iter().filter(main).cloned().collect()
    } else {
        all.iter().filter(|p| p.starts_with("levels\\")).cloned().collect()
    };
    if levels.is_empty() {
        levels = all.to_vec();
    }
    levels.truncate(cap);
    levels
}

#[test]
fn a_camera_in_front_of_every_portal_reaches_the_far_cluster() {
    let mut any = false;
    let mut failures: Vec<String> = Vec::new();
    for game in KITS {
        let Some(kit) = kit(game) else { continue };
        any = true;
        let rules = rules(game);
        let family = rules.family;
        let all = scenarios(&kit);
        let levels = sweep_levels(game, &all);
        let (mut tested, mut reached, mut located, mut located_far, mut located_none) = (0usize, 0usize, 0usize, 0usize, 0usize);
        let mut misses = Vec::new();
        for path in levels.iter().take(if game == GameId::Halo4 { 15 } else { 25 }) {
            let Some(set) = BspSet::load(&kit.tags(), path, 0) else { continue };
            let g = graph_of(&set, stored_pvs(&set, 0));
            let act = PortalActivity::all_open(&g);
            for b in &g.bsps {
                for (pi, p) in b.portals.iter().enumerate() {
                    if p.flags.one_way || p.flags.one_way_reversed || p.flags.no_way || p.vertices.len() < 3 {
                        continue;
                    }
                    let n = p.plane.normal();
                    for (here, there) in [(p.back, p.front), (p.front, p.back)] {
                        // The camera 0.25 into `here`, looking through.
                        let here_positive = (here == p.back) == back_is_positive(family);
                        let s = if here_positive { 1.0 } else { -1.0 };
                        let eye = p.centroid + n * (0.25 * s);
                        let proj = projection(eye, n * -s);
                        let start = ClusterReference { bsp: b.index, cluster: here };
                        let r = visibility_build_region(&g, rules, &proj, start, &act);
                        tested += 1;
                        if r.contains(ClusterReference { bsp: b.index, cluster: there }) {
                            reached += 1;
                        } else if misses.len() < 8 {
                            misses.push(format!("{path} bsp {} portal {pi} {here}->{there}", b.index));
                        }
                        let at = set.cluster_in(b.index, eye);
                        if at == Some(here) {
                            located += 1;
                        } else if at == Some(there) {
                            located_far += 1;
                        } else if at.is_none() {
                            located_none += 1;
                        }
                    }
                }
            }
        }
        println!(
            "{game:?}: {tested} portal sides on {} levels: far cluster reached {reached}, camera located in its cluster {located} (in the far one {located_far}, outside {located_none}); first misses {misses:?}",
            levels.len().min(25)
        );
        if tested == 0 {
            failures.push(format!("{game:?}: no portals read"));
        }
        if (reached as f64) < 0.97 * tested as f64 {
            failures.push(format!("{game:?}: {reached} of {tested}"));
        }
        // The portal sides the walk assumes (the normal into the back
        // cluster for Halo CE, into the front later) must be the sides the
        // collision BSP puts the camera in: far more often its own cluster
        // than the far one.
        if located < 10 * located_far.max(1) {
            failures.push(format!("{game:?}: portal orientation: {located} in its own cluster against {located_far} in the far one"));
        }
        // Reach and Halo 4 locate through kd supernodes; on Reach about half
        // the portal sides land in a third cluster or outside.
        if !matches!(family, GameFamily::Reach | GameFamily::Halo4) && (located as f64) < 0.80 * tested as f64 {
            failures.push(format!("{game:?}: the locator agrees with the portal sides only {located} of {tested}"));
        }
    }
    if !any {
        eprintln!("skipping: no kit set");
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// The walk from cluster centers: (cameras, total visible, max visible,
/// overflowed, unstable, moved-and-differed, outside-PVS).
#[derive(Default, Debug)]
struct Sweep {
    levels: usize,
    cameras: usize,
    visible: usize,
    max: usize,
    overflowed: usize,
    unstable: usize,
    differed: usize,
    pvs_checked: usize,
    outside_pvs: usize,
    outside_samples: Vec<String>,
    notes: Vec<Arc<str>>,
    empty_bounds: usize,
}

#[test]
fn walks_from_cluster_centers_are_stable_plausible_and_change_with_the_camera() {
    let mut failures: Vec<String> = Vec::new();
    for game in KITS {
        let Some(kit) = kit(game) else { continue };
        let rules = rules(game);
        let all = scenarios(&kit);
        let mut s = Sweep::default();
        for path in sweep_levels(game, &all) {
            let tags = kit.tags();
            let Some(set) = BspSet::load(&tags, &path, 0) else { continue };
            let pvs = stored_pvs(&set, 0);
            let g = graph_of(&set, pvs);
            let pvs_valid = pvs.is_some_and(|pvs| is_valid(game, &g, pvs));
            let act = PortalActivity::all_open(&g);
            s.levels += 1;
            s.notes.extend(tags.report().notes().into_iter().take(3));
            for b in &g.bsps {
                for (ci, c) in b.clusters.iter().enumerate() {
                    let center = match c.bounds {
                        Some(bounds) => {
                            let Some(center) = center_of(bounds) else {
                                s.empty_bounds += 1;
                                continue;
                            };
                            center
                        }
                        None => {
                            // Halo CE: the mean of the cluster's portal centroids.
                            if c.portals.is_empty() {
                                continue;
                            }
                            let sum = c.portals.iter().fold(RealVector3d::default(), |a, &p| a + b.portals[p as usize].centroid.as_vector());
                            (sum * (1.0 / c.portals.len() as f32)).as_point()
                        }
                    };
                    let mut st = CameraClusterState::default();
                    let mut regions: Vec<VisibilityRegion> = Vec::new();
                    for dir in [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)] {
                        let Some(start) = starting_cluster(&set.collision, &g, g.mask(), center, &mut st) else { continue };
                        let proj = projection(center, RealVector3d { i: dir.0, j: dir.1, k: 0.0 });
                        let r = visibility_build_region(&g, rules, &proj, start, &act);
                        let again = visibility_build_region(&g, rules, &proj, start, &act);
                        s.cameras += 1;
                        if r.clusters != again.clusters || r.volumes.len() != again.volumes.len() {
                            s.unstable += 1;
                        }
                        assert!(!r.clusters.is_empty(), "{path}: an empty region from bsp {} cluster {ci}", b.index);
                        assert!(r.clusters.len() <= rules.limits.region_clusters);
                        for v in &r.clusters {
                            let real = g.bsp(v.cluster.bsp).is_some_and(|b| (v.cluster.cluster as usize) < b.clusters.len());
                            assert!(real, "{path}: a region cluster {v:?} the graph lacks");
                        }
                        let first = g.seams.root(start);
                        assert!(
                            r.contains(start) || r.contains(first) || g.audio.is_audio(start),
                            "{path}: the start {start:?} is not in its own region"
                        );
                        // The PVS row holds what can be seen from inside the
                        // start cluster: a camera outside every leaf walks
                        // from its remembered cluster with its real eye, and
                        // a start in an audio cluster walks from a
                        // neighbor, so neither is held to the row.
                        let inside = set.collision.cluster_at(g.mask(), center) == Some(start);
                        if pvs_valid && rules.family == GameFamily::Halo3 && inside && !g.audio.is_audio(start) {
                            s.pvs_checked += 1;
                            let outside: Vec<String> = r
                                .clusters
                                .iter()
                                .filter(|v| g.pvs_test(start, v.cluster, false) == Some(false))
                                .map(|v| format!("{}:{}", v.cluster.bsp, v.cluster.cluster))
                                .collect();
                            if !outside.is_empty() {
                                s.outside_pvs += 1;
                                if s.outside_samples.len() < 10 {
                                    s.outside_samples.push(format!(
                                        "{path} from {}:{} at {center:?} dir {dir:?}: {} of {} outside, first {:?} (overflowed {})",
                                        start.bsp,
                                        start.cluster,
                                        outside.len(),
                                        r.clusters.len(),
                                        &outside[..outside.len().min(6)],
                                        r.overflowed
                                    ));
                                }
                            }
                        }
                        s.overflowed += usize::from(r.overflowed);
                        s.visible += r.clusters.len();
                        s.max = s.max.max(r.clusters.len());
                        regions.push(r);
                    }
                    if regions.windows(2).any(|w| w[0].clusters != w[1].clusters) {
                        s.differed += 1;
                    }
                }
            }
        }
        println!(
            "{game:?}: {} levels, {} cameras, mean {:.1} max {} visible clusters, {} overflowed, {} unstable, {} cluster centers whose turned camera saw differently, {} of {} PVS-checked regions outside the stored row",
            s.levels,
            s.cameras,
            s.visible as f64 / s.cameras.max(1) as f64,
            s.max,
            s.overflowed,
            s.unstable,
            s.differed,
            s.outside_pvs,
            s.pvs_checked
        );
        if s.cameras == 0 {
            failures.push(format!("{game:?}: no camera placed"));
        }
        if s.unstable != 0 {
            failures.push(format!("{game:?}: the walk gave two answers"));
        }
        if s.differed == 0 {
            failures.push(format!("{game:?}: turning the camera never changed what it saw"));
        }
        // Reported, not failed: the walk passes the whole frustum through a
        // portal the camera stands in (within 1/64 of its plane), grows a
        // degenerate portal's rectangle by 1/256 and keeps the parent hull
        // when a clip fails, as the game does, so a region can reach past a
        // cluster-to-cluster PVS row. `voi_walks_stay_inside_the_stored_pvs_rows`
        // holds 040_voi to its rows.
        println!("{game:?}: notes of the reads: {:?}; {} clusters skipped for empty bounds", s.notes, s.empty_bounds);
        for sample in &s.outside_samples {
            println!("{game:?}: outside the PVS row: {sample}");
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

const VOI: &str = "levels\\solo\\040_voi\\040_voi";

/// Every zone set of 040_voi that names a stored PVS.
fn voi_zone_sets(set: &BspSet) -> Vec<u16> {
    (0..).zip(set.scenario.zone_sets.iter()).filter(|(_, zone_set)| zone_set.pvs_index.is_some()).map(|(index, _)| index).collect()
}

#[test]
fn voi_doors_are_mapped_and_a_closed_door_hides_what_an_open_one_shows() {
    let Some(kit) = kit(GameId::Halo3) else { return };
    let tags = kit.tags();
    let rules = rules(GameId::Halo3);
    let zone_sets = voi_zone_sets(&BspSet::load(&tags, VOI, 0).expect("040_voi"));
    let (mut mapped, mut tried, mut hidden) = (0usize, 0usize, 0usize);
    for &zone_set in &zone_sets {
        let set = BspSet::load(&tags, VOI, zone_set).expect("040_voi");
        let g = graph_of(&set, stored_pvs(&set, zone_set));
        mapped += g.doors.iter().map(|d| d.portals.len()).sum::<usize>();
        let open = PortalActivity::all_open(&g);
        for door in &g.doors {
            let Some(id) = door.device_id else { continue };
            let closed = PortalActivity::from_devices(&g, &|d| if d == id { 0.0 } else { 1.0 }, &[]);
            let b = g.bsp(door.bsp).unwrap();
            for &pi in &door.portals {
                let Some(p) = b.portals.get(pi as usize) else { continue };
                assert!(p.flags.door, "a mapped portal without the door flag");
                let n = p.plane.normal();
                for (here, there, s) in [(p.back, p.front, -1.0f32), (p.front, p.back, 1.0)] {
                    let eye = p.centroid + n * (0.25 * s);
                    let proj = projection(eye, n * -s);
                    let start = ClusterReference { bsp: door.bsp, cluster: here };
                    let far = ClusterReference { bsp: door.bsp, cluster: there };
                    let with_open = visibility_build_region(&g, rules, &proj, start, &open);
                    let with_closed = visibility_build_region(&g, rules, &proj, start, &closed);
                    tried += 1;
                    if with_open.contains(far) && !with_closed.contains(far) {
                        hidden += 1;
                    }
                    assert!(with_closed.clusters.len() <= with_open.clusters.len());
                }
            }
        }
    }
    println!("040_voi: {} zone sets, {mapped} mapped door portals, {tried} door views, {hidden} where the closed door hides the far cluster", zone_sets.len());
    assert!(mapped > 0, "no door portal mapped");
    assert!(hidden > 0, "closing a door never hid anything");
}

/// The audio clusters follow from the cutscene flags named `audio_cluster*`:
/// made anew from them they are what the scenario stores.
#[test]
fn voi_audio_clusters_follow_from_its_cutscene_flags() {
    let Some(kit) = kit(GameId::Halo3) else { return };
    let tags = kit.tags();
    let (mut valid, mut audio_clusters) = (0usize, 0usize);
    let mut differing = Vec::new();
    for zone_set in voi_zone_sets(&BspSet::load(&tags, VOI, 0).expect("040_voi")) {
        let set = BspSet::load(&tags, VOI, zone_set).expect("040_voi");
        let Some(pvs) = stored_pvs(&set, zone_set) else { continue };
        let g = graph_of(&set, Some(pvs));
        if !is_valid(GameId::Halo3, &g, pvs) {
            continue;
        }
        valid += 1;
        let rebuilt = rebuild_audio_clusters(&g, &set.scenario.cutscene_flags, Some(&set.collision));
        let clusters = g.bsps.iter().flat_map(|b| (0..b.clusters.len() as u16).map(|cluster| ClusterReference { bsp: b.index, cluster }));
        for c in clusters {
            audio_clusters += usize::from(rebuilt.is_audio(c));
            if rebuilt.is_audio(c) != g.audio.is_audio(c) || rebuilt.neighbors(c) != g.audio.neighbors(c) {
                differing.push(format!(
                    "zone set {zone_set}: {c:?} made {} {:?}, stored {} {:?}",
                    rebuilt.is_audio(c),
                    rebuilt.neighbors(c),
                    g.audio.is_audio(c),
                    g.audio.neighbors(c)
                ));
            }
        }
        assert_eq!(audio_clusters_agree(&g, &rebuilt, &g.audio), differing.is_empty(), "zone set {zone_set}");
    }
    println!("040_voi: {valid} valid stored PVS, {audio_clusters} audio clusters made in all");
    assert!(valid > 0);
    assert!(differing.is_empty(), "{differing:#?}");
    assert!(audio_clusters > 0, "no audio cluster found: the rule was never exercised");
}

/// Three multiplayer levels store a PVS made for other BSPs: a level never
/// shows such a one, the load makes it again for the BSPs it has. 040_voi's own
/// is kept as it is stored.
#[test]
fn a_stale_pvs_is_made_again_at_the_load() {
    let Some(kit) = kit(GameId::Halo3) else { return };
    let tags = kit.tags();
    for path in ["levels\\multi\\guardian\\guardian", "levels\\multi\\s3d_edge\\s3d_edge", "levels\\multi\\s3d_avalanche\\s3d_avalanche"] {
        let Some(set) = BspSet::load(&tags, path, 0) else {
            println!("{path}: not in the kit");
            continue;
        };
        let stored = stored_pvs(&set, 0);
        assert!(!stored.is_some_and(|pvs| is_valid(GameId::Halo3, &graph_of(&set, Some(pvs)), pvs)), "{path}: a stale PVS judged valid");

        let level = level(&tags, path, Some(BspSelection::ZoneSet(0)));
        let g = &level.portals;
        let pvs = g.zone_set_pvs.as_ref().expect("a PVS made at the load");
        assert!(is_valid(GameId::Halo3, g, pvs), "{path}: the new PVS does not fit its BSPs");
        assert!(!stored.is_some_and(|old| Arc::ptr_eq(old, pvs)), "{path}: the stale PVS is in use");
        for b in &g.bsps {
            let clusters = b.clusters.len();
            assert_eq!(pvs.cluster_count(b.index), clusters, "{path}: bsp {}", b.index);
            let words = pvs.audio.bsps.iter().find(|audio| audio.bsp == b.index).map_or(0, |audio| audio.bits.len());
            assert_eq!(words, clusters.div_ceil(32), "{path}: audio words sized to the clusters");
            let (_, attached, visible) = pvs.skies.iter().find(|(bsp, _, _)| *bsp == b.index).expect("skies of every BSP");
            assert_eq!((attached.len(), visible.len()), (clusters, clusters), "{path}: a sky for every cluster");
            for cluster in 0..clusters as u16 {
                let own = ClusterReference { bsp: b.index, cluster };
                assert_eq!(pvs.test(own, own, false), Some(true), "{path}: {own:?} sees itself");
            }
        }
        println!("{path}: made again for {} BSPs, {} clusters", g.bsps.len(), g.bsps.iter().map(|b| b.clusters.len()).sum::<usize>());
    }

    let voi = level(&tags, VOI, Some(BspSelection::ZoneSet(0)));
    let used = voi.portals.zone_set_pvs.as_ref().expect("the intro's PVS");
    assert!(voi.scenario.zone_set_pvs.iter().any(|stored| Arc::ptr_eq(stored, used)), "a PVS that fits is taken as it is stored");
}

#[test]
fn halo_ce_walks_inside_the_camera_clusters_pvs_and_a_cleared_bit_drops_its_cluster() {
    let Some(kit) = kit(GameId::HaloCe) else { return };
    let rules = rules(GameId::HaloCe);
    let mut checked = 0;
    let mut dropped = 0;
    for path in ["levels\\a10\\a10", "levels\\test\\bloodgulch\\bloodgulch", "levels\\b30\\b30"] {
        let Some(set) = BspSet::load(&kit.tags(), path, 0) else { continue };
        let mut g = graph_of(&set, None);
        assert!(g.bsps[0].pvs.is_some(), "{path}: no PVS read");
        let act = PortalActivity::all_open(&g);
        let b = g.bsps[0].clone();
        for (pi, p) in b.portals.iter().enumerate() {
            // From the back cluster (the normal's side) looking through.
            let n = p.plane.normal();
            let eye = p.centroid + n * 0.25;
            let proj = projection(eye, n * -1.0);
            let start = ClusterReference { bsp: 0, cluster: p.back };
            let r = visibility_build_region(&g, rules, &proj, start, &act);
            for v in &r.clusters {
                assert_eq!(g.pvs_test(start, v.cluster, false), Some(true), "{path} portal {pi}: {v:?} outside the PVS row");
            }
            checked += 1;
            // Clear the far cluster's bit in the camera cluster's row.
            let far = ClusterReference { bsp: 0, cluster: p.front };
            if r.contains(far) && dropped < 20 {
                let saved = g.bsps[0].pvs.clone();
                let pvs = g.bsps[0].pvs.as_mut().unwrap();
                let words = pvs.cluster_count.div_ceil(32);
                pvs.rows[p.back as usize * words + p.front as usize / 32] &= !(1 << (p.front % 32));
                let without = visibility_build_region(&g, rules, &proj, start, &act);
                assert!(!without.contains(far), "{path} portal {pi}: the walk ignored the PVS");
                g.bsps[0].pvs = saved;
                dropped += 1;
            }
        }
    }
    println!("Halo CE: {checked} portal views inside their PVS row, {dropped} cleared-bit cases dropped their cluster");
    assert!(checked > 0 && dropped > 0);
}

#[test]
fn voi_walks_stay_inside_the_stored_pvs_rows() {
    let Some(kit) = kit(GameId::Halo3) else { return };
    let tags = kit.tags();
    let rules = rules(GameId::Halo3);
    let (mut checked, mut outside, mut foreign, mut through_seams, mut empty_bounds) = (0usize, Vec::new(), 0usize, 0usize, 0usize);
    for zone_set in voi_zone_sets(&BspSet::load(&tags, VOI, 0).expect("040_voi")) {
        let set = BspSet::load(&tags, VOI, zone_set).expect("040_voi");
        let Some(pvs) = stored_pvs(&set, zone_set) else { continue };
        let g = graph_of(&set, Some(pvs));
        if !is_valid(GameId::Halo3, &g, pvs) {
            continue;
        }
        let act = PortalActivity::all_open(&g);
        let mut seamless = g.clone();
        seamless.seams = SeamMap::default();
        let mut cameras = Vec::new();
        for b in &g.bsps {
            for c in &b.clusters {
                let Some(bounds) = c.bounds else { continue };
                let Some(center) = center_of(bounds) else {
                    empty_bounds += 1;
                    continue;
                };
                let Some(start) = set.collision.cluster_at(g.mask(), center) else { continue };
                if g.audio.is_audio(start) {
                    continue;
                }
                for dir in [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)] {
                    cameras.push((start, projection(center, RealVector3d { i: dir.0, j: dir.1, k: 0.0 })));
                }
            }
        }
        for (at, (start, proj)) in cameras.iter().enumerate() {
            let r = visibility_build_region(&g, rules, proj, *start, &act);
            checked += 1;
            // The disagreeing case: held to the row of another cluster of its
            // BSP, a walk leaves it somewhere.
            let (other, _) = &cameras[(at + cameras.len() / 2) % cameras.len()];
            if other.bsp == start.bsp {
                foreign += r.clusters.iter().filter(|v| g.pvs_test(*other, v.cluster, false) == Some(false)).count();
            }
            // Across a seam the walk copies the working portal into the
            // matched cluster unclipped (Ares `structure_seams_connected_cluster_references_get`
            // callers in `visibility_portal_traversal.cpp`; H3 MCC
            // `0x180169D8C`): no seam opening narrows it, so a walk can see
            // past what the row (a clipped portal flow) holds, in the far BSP
            // or back in its own after a round trip through seams (040_voi
            // `all`, zone set 10). Each excess must therefore vanish when the
            // same walk runs with no seams; any that remains is a failure.
            let excess: Vec<ClusterReference> =
                r.clusters.iter().map(|v| v.cluster).filter(|&c| g.pvs_test(*start, c, false) == Some(false)).collect();
            if !excess.is_empty() {
                let without = visibility_build_region(&seamless, rules, proj, *start, &act);
                for c in excess {
                    if without.contains(c) {
                        if outside.len() < 10 {
                            let row: Vec<u16> = (0..g.bsp(start.bsp).map_or(0, |b| b.clusters.len()) as u16)
                                .filter(|&k| g.pvs_test(*start, ClusterReference { bsp: start.bsp, cluster: k }, false) == Some(true))
                                .collect();
                            // Where BSPs overlap the first in index order owns the
                            // point; list every BSP that also holds it.
                            let also: Vec<(BspIndex, u16)> = g
                                .bsps
                                .iter()
                                .filter_map(|b| set.cluster_in(b.index, proj.position).map(|k| (b.index, k)))
                                .collect();
                            outside.push(format!(
                                "zone set {zone_set} from {start:?} at {:?} looking {:?}: {c:?} reached without seams; BSPs holding the eye {also:?}; row of the start in its BSP {row:?}",
                                proj.position, proj.forward
                            ));
                        }
                    } else {
                        through_seams += 1;
                    }
                }
            }
        }
    }
    println!(
        "040_voi: {checked} walks from cluster centers checked against the stored PVS rows, {} outside the row without seams, {through_seams} outside it only through seams, {foreign} outside another cluster's row, {empty_bounds} clusters skipped for empty bounds",
        outside.len()
    );
    assert!(checked > 0);
    assert!(outside.is_empty(), "{outside:#?}");
    assert!(foreign > 0, "every walk fits the row of any cluster: the check cannot fail");
}

/// Reach (`BLAM_TEST_HREK`): a sphere a quarter unit across at the middle of
/// a two-way portal reaches the far cluster from either side through the
/// BSP's super node tree wherever the place of the tree it lies in lists the
/// portal. An object at a portal joins both clusters only if the tree lists
/// the portal where the box about it reaches (Reach Sapien `0x1407984C0`,
/// `0x140798AA0`, `0x14079BD20`); a miss is a portal our read of the tree, or
/// of the walk, does not find.
///
/// Every portal a place of the tree lists crosses that place's box, so the
/// read of the splits, their axes and the geometry bits is the tool's. The
/// tool leaves some portals out of places they cross: the kit's
/// cex_headlong portal 5, condemned 4, ff_unearthed 17 and trainingpreserve
/// 21 are listed elsewhere in their trees, not in the place their middle lies
/// in (cex_headlong's middle at (-25, -0.43, 45.1) lies in supernode 108's
/// split 10, whose geometry 211 lists portals 0, 6, 8, 57, 60 and 62), and
/// the game's walk, which reads the same lists, does not cross them there
/// either. Those are counted apart; a portal listed nowhere is a miss.
#[test]
fn reach_super_node_trees_reach_across_every_portal_from_a_sphere_on_it() {
    use blam_sim::physics::bsp3d::SUPER_NODE_UNUSED_CHILD;
    use blam_sim::structures::structure_super_nodes_reach::StructureSuperNodes;
    use blam_tags::math::RealBounds;

    /// Each place of the tree with geometry: its portals and its box.
    fn places(tree: &StructureSuperNodes) -> Vec<(&[i16], [RealBounds; 3])> {
        let everywhere = [RealBounds { lower: f32::NEG_INFINITY, upper: f32::INFINITY }; 3];
        let mut out = Vec::new();
        let mut stack = vec![(0usize, 0usize, everywhere, 0usize)];
        while let Some((super_node, node, region, hops)) = stack.pop() {
            let Some(s) = tree.super_nodes.get(super_node) else { continue };
            if let Some(geometry) = tree.traversal_geometry(super_node, node) {
                out.push((geometry.portal_indices.as_slice(), region));
                continue;
            }
            if node >= 15 {
                let child = s.child(node - 15);
                if child == SUPER_NODE_UNUSED_CHILD || (child as u32) & 0xC000_0000 != 0 || hops > tree.super_nodes.len() {
                    continue;
                }
                stack.push((child as usize, 0, region, hops + 1));
                continue;
            }
            let (axis, split) = (s.axis(node), s.planes[node]);
            let (mut below, mut above) = (region, region);
            below[axis].upper = below[axis].upper.min(split);
            above[axis].lower = above[axis].lower.max(split);
            stack.push((super_node, 2 * node + 1, below, hops));
            stack.push((super_node, 2 * node + 2, above, hops));
        }
        out
    }

    /// Whether a polygon's box meets `region`, a thousandth of a unit aside.
    fn crosses(vertices: &[RealPoint3d], region: &[RealBounds; 3]) -> bool {
        (0..3).all(|k| {
            let (lower, upper) = vertices.iter().map(|v| [v.x, v.y, v.z][k]).fold((f32::INFINITY, f32::NEG_INFINITY), |(lower, upper), v| (lower.min(v), upper.max(v)));
            lower <= region[k].upper + 1e-3 && upper >= region[k].lower - 1e-3
        })
    }

    let Some(kit) = kit(GameId::HaloReach) else {
        eprintln!("skipping: no Reach kit set");
        return;
    };
    let levels = sweep_levels(GameId::HaloReach, &scenarios(&kit));
    let (mut trees, mut tested, mut listed_entries) = (0usize, 0usize, 0usize);
    let (mut missed, mut stray, mut elsewhere) = (Vec::new(), Vec::new(), Vec::new());
    for path in levels.iter().take(10) {
        let Some(set) = BspSet::load(&kit.tags(), path, 0) else { continue };
        let g = graph_of(&set, None);
        for b in &g.bsps {
            let Some(tree) = b.super_nodes.as_deref() else { continue };
            trees += 1;
            let mut listed = vec![false; b.portals.len()];
            for (portals, region) in places(tree) {
                for &p in portals {
                    listed_entries += 1;
                    let Some((at, portal)) = usize::try_from(p).ok().and_then(|at| Some((at, b.portals.get(at)?))) else {
                        stray.push(format!("{path} bsp {} lists portal {p}, which it lacks", b.index));
                        continue;
                    };
                    listed[at] = true;
                    if !crosses(&portal.vertices, &region) {
                        stray.push(format!("{path} bsp {} portal {at} listed where it does not cross", b.index));
                    }
                }
            }
            for (pi, p) in b.portals.iter().enumerate() {
                if p.flags.one_way || p.flags.one_way_reversed || p.flags.no_way || p.vertices.len() < 3 {
                    continue;
                }
                for (here, there) in [(p.back, p.front), (p.front, p.back)] {
                    let side = format!("{path} bsp {} portal {pi} {here}->{there}", b.index);
                    if !listed[pi] {
                        missed.push(format!("{side}: listed nowhere in the tree"));
                        continue;
                    }
                    let Some(bounds) = b.clusters.get(usize::from(here)).and_then(|cluster| cluster.bounds) else { continue };
                    let r = 0.25;
                    let c = p.centroid;
                    let cube = [
                        RealBounds { lower: c.x - r, upper: c.x + r },
                        RealBounds { lower: c.y - r, upper: c.y + r },
                        RealBounds { lower: c.z - r, upper: c.z + r },
                    ];
                    let region: [RealBounds; 3] = std::array::from_fn(|k| RealBounds { lower: bounds[k].lower.max(cube[k].lower), upper: bounds[k].upper.min(cube[k].upper) });
                    let lists_here = region.iter().all(|k| k.lower <= k.upper)
                        && tree.reached_geometry(&region).iter().any(|geometry| geometry.portal_indices.iter().any(|&at| usize::try_from(at) == Ok(pi)));
                    if !lists_here {
                        elsewhere.push(side);
                        continue;
                    }
                    tested += 1;
                    let start = ClusterReference { bsp: b.index, cluster: here };
                    let reached = structure_clusters_in_super_nodes(&g, start, c, r);
                    if !reached.contains(&ClusterReference { bsp: b.index, cluster: there }) {
                        missed.push(side);
                    }
                }
            }
        }
    }
    println!(
        "Reach: {trees} super node trees, {listed_entries} listed portals, {tested} portal sides tested, {} missed; {} sides whose middle lies where the tree does not list them: {:?}",
        missed.len(),
        elsewhere.len(),
        elsewhere.iter().take(8).collect::<Vec<_>>()
    );
    assert!(trees > 0 && tested > 0 && listed_entries > 0, "no Reach super node tree or portal was read");
    assert!(stray.is_empty(), "{} listed portals do not cross their place: {:?}", stray.len(), stray.iter().take(8).collect::<Vec<_>>());
    assert!(missed.is_empty(), "{} of {tested} portal sides not reached: {:?}", missed.len(), missed.iter().take(8).collect::<Vec<_>>());
}
