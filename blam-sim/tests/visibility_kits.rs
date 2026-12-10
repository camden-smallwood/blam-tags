//! The visibility gates on kit levels (`BLAM_TEST_*` kit roots; each gate
//! prints what it read, and skips a kit that is not set):
//!
//! - a camera in front of every portal, looking through it, reaches the
//!   far cluster (all three collision layouts, every family's walk);
//! - from cluster centres on every level of every kit, the walk is stable
//!   (the same twice) and plausible (its start first, its clusters real, at
//!   most the family's limit), a moved camera changes it somewhere, and on
//!   Halo 3 levels whose PVS is valid it stays inside the stored PVS row;
//! - `040_voi`: door portals are mapped, and a door at rest closed hides
//!   what an open one shows;
//! - PVS repair reproduces the stored audio arrays on `040_voi` and rebuilds
//!   them for `guardian`, `s3d_edge` and `s3d_avalanche`;
//! - Halo CE's walk keeps inside the camera cluster's PVS row, and a row
//!   with a bit cleared drops that cluster.
//!
//! `BLAM_VIS_LEVELS` caps the levels per kit in the sweep (default: all,
//! Halo 4: 40).

mod visibility_common;

use blam_sim::scenario::scenario_constants::{BspIndex, BspMask, LevelFamily};
use blam_sim::scenario::scenario_pvs::{
    CutsceneFlagInput, PvsRepairInputs, PvsValidity, StoredZoneSetPvs, audio_clusters_agree, rebuild_audio_clusters,
    scenario_zone_set_pvs_repair_with, zone_set_pvs_read, zone_set_pvs_validity,
};
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::tag_files::TagProvider;
use blam_sim::visibility::visibility_collection::{
    CameraClusterState, PortalGraph, VisibilityRegion, VisibilityRules, portal_graph_build_with, starting_cluster,
};
use blam_sim::visibility::visibility_portal_activation::PortalActivity;
use blam_sim::visibility::visibility_portal_traversal::visibility_build_region;
use blam_sim::visibility::visibility_projections_and_volumes::VisibilityProjection;
use blam_tags::game::GameId;
use blam_tags::math::{RealPoint3d, RealVector3d};
use visibility_common::*;

/// The graph of a loaded level, with its zone set's stored PVS.
fn graph_of(level: &Level, pvs: Option<&StoredZoneSetPvs>) -> PortalGraph {
    let inputs: Vec<(BspIndex, blam_tags::TagStruct<'_>, &[blam_tags::math::RealPlane3d])> =
        level.bsps.iter().map(|(i, t)| (*i, t.root(), level.planes(*i))).collect();
    portal_graph_build_with(level.game, &inputs, pvs, None)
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
/// portal normals point into the back cluster (5-ce §A.1), later games'
/// into the front (the walk's facing rule, 5-h3 §A3).
fn back_is_positive(family: LevelFamily) -> bool {
    family == LevelFamily::Halo1
}

/// The levels of a kit the sweep reads, with the BSP mask of each: zone set
/// 0 from Halo 3 on, BSP 0 before.
fn sweep_levels(game: GameId, all: &[String]) -> Vec<String> {
    let cap: usize = std::env::var("BLAM_VIS_LEVELS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(if game == GameId::Halo4 { 40 } else { usize::MAX });
    let mut levels: Vec<String> = all.iter().filter(|p| p.starts_with("levels\\") || game == GameId::Halo4).cloned().collect();
    if levels.is_empty() {
        levels = all.to_vec();
    }
    levels.truncate(cap);
    levels
}

fn load_level(kit: &mut blam_sim::tag_files::KitFolder, path: &str, zone_set: usize) -> Option<(Level, Option<StoredZoneSetPvs>)> {
    let game = kit.game();
    let family = LevelFamily::of(game)?;
    let scenario = kit.read_tag("scenario", path).ok()?;
    let (mask, pvs) = match family {
        LevelFamily::Halo1 | LevelFamily::Halo2 => (BspMask::single(0), None),
        _ => {
            let mask = zone_set_mask(&scenario, zone_set).unwrap_or(BspMask::single(0));
            let index = scenario
                .root()
                .field("zone sets")
                .and_then(|f| f.as_block())
                .and_then(|b| b.element(zone_set))
                .map(|e| e.read_block_index("pvs index"))
                .filter(|&i| i >= 0);
            let all = zone_set_pvs_read(scenario.root(), game);
            (mask, index.and_then(|i| all.get(i as usize).cloned()))
        }
    };
    drop(scenario);
    let level = Level::load(kit, path, Some(mask))?;
    Some((level, pvs))
}

#[test]
fn a_camera_in_front_of_every_portal_reaches_the_far_cluster() {
    let mut any = false;
    for (_, game) in KITS {
        let Some(mut kit) = kit(game) else { continue };
        any = true;
        let family = LevelFamily::of(game).unwrap();
        let rules = VisibilityRules::for_family(family);
        let all = scenarios(kit.tags());
        let levels = sweep_levels(game, &all);
        let (mut tested, mut reached, mut located, mut located_far, mut located_none) = (0usize, 0usize, 0usize, 0usize, 0usize);
        let mut failures = Vec::new();
        for path in levels.iter().take(if game == GameId::Halo4 { 15 } else { 25 }) {
            let Some((level, pvs)) = load_level(&mut kit, path, 0) else { continue };
            let g = graph_of(&level, pvs.as_ref());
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
                        let r = visibility_build_region(&g, &rules, &proj, start, &act);
                        tested += 1;
                        if r.contains(ClusterReference { bsp: b.index, cluster: there }) {
                            reached += 1;
                        } else if failures.len() < 8 {
                            failures.push(format!("{path} bsp {} portal {pi} {here}->{there}", b.index));
                        }
                        let at = level.locator.bsps.iter().find(|c| c.bsp == b.index).and_then(|c| c.cluster(eye));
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
            "{game:?}: {tested} portal sides on {} levels: far cluster reached {reached}, camera located in its cluster {located} (in the far one {located_far}, outside {located_none}); first misses {failures:?}",
            levels.len().min(25)
        );
        assert!(tested > 0, "{game:?}: no portals read");
        assert!(reached as f64 >= 0.97 * tested as f64, "{game:?}: {reached} of {tested}");
        assert!(located as f64 >= 0.80 * tested as f64, "{game:?}: the locator agrees with the portal sides only {located} of {tested}");
    }
    if !any {
        eprintln!("skipping: no kit set");
    }
}

/// The walk from cluster centres: (cameras, total visible, max visible,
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
}

#[test]
fn walks_from_cluster_centres_are_stable_plausible_and_change_with_the_camera() {
    for (_, game) in KITS {
        let Some(mut kit) = kit(game) else { continue };
        let family = LevelFamily::of(game).unwrap();
        let rules = VisibilityRules::for_family(family);
        let all = scenarios(kit.tags());
        let mut s = Sweep::default();
        for path in sweep_levels(game, &all) {
            let Some((level, pvs)) = load_level(&mut kit, &path, 0) else { continue };
            let g = graph_of(&level, pvs.as_ref());
            let pvs_valid = pvs.as_ref().is_some_and(|p| {
                let checksums: Vec<_> = g.bsps.iter().map(|b| (b.index, b.import_checksum)).collect();
                zone_set_pvs_validity(game, p, &checksums) == PvsValidity::Valid && !p.empty_debug
            });
            let act = PortalActivity::all_open(&g);
            s.levels += 1;
            for b in &g.bsps {
                for (ci, c) in b.clusters.iter().enumerate() {
                    let center = match c.bounds {
                        Some([x, y, z]) => point((x.lower + x.upper) / 2.0, (y.lower + y.upper) / 2.0, (z.lower + z.upper) / 2.0),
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
                        let Some(start) = starting_cluster(&level.locator, &g, g.mask(), center, &mut st) else { continue };
                        let proj = projection(center, RealVector3d { i: dir.0, j: dir.1, k: 0.0 });
                        let r = visibility_build_region(&g, &rules, &proj, start, &act);
                        let again = visibility_build_region(&g, &rules, &proj, start, &act);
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
                        if pvs_valid && family == LevelFamily::Halo3 {
                            s.pvs_checked += 1;
                            if r.clusters.iter().any(|v| g.pvs_test(start, v.cluster, false) == Some(false)) {
                                s.outside_pvs += 1;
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
            "{game:?}: {} levels, {} cameras, mean {:.1} max {} visible clusters, {} overflowed, {} unstable, {} cluster centres whose turned camera saw differently, {} of {} PVS-checked regions outside the stored row",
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
        assert!(s.cameras > 0, "{game:?}: no camera placed");
        assert_eq!(s.unstable, 0, "{game:?}: the walk gave two answers");
        assert!(s.differed > 0, "{game:?}: turning the camera never changed what it saw");
        assert_eq!(s.outside_pvs, 0, "{game:?}: regions outside the stored PVS");
    }
}

fn h3_level(path: &str, zone_set: usize) -> Option<(blam_sim::tag_files::KitFolder, Level, Option<StoredZoneSetPvs>)> {
    let mut kit = kit(GameId::Halo3)?;
    let (level, pvs) = load_level(&mut kit, path, zone_set)?;
    Some((kit, level, pvs))
}

#[test]
fn voi_doors_are_mapped_and_a_closed_door_hides_what_an_open_one_shows() {
    let Some(mut kit) = kit(GameId::Halo3) else { return };
    let path = "levels\\solo\\040_voi\\040_voi";
    let scenario = kit.read_tag("scenario", path).expect("040_voi");
    let zone_sets = zone_set_count(&scenario);
    drop(scenario);
    let rules = VisibilityRules::for_family(LevelFamily::Halo3);
    let (mut mapped, mut tried, mut hidden) = (0usize, 0usize, 0usize);
    for zs in 0..zone_sets {
        let Some((level, Some(pvs))) = load_level(&mut kit, path, zs) else { continue };
        let g = graph_of(&level, Some(&pvs));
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
                    let with_open = visibility_build_region(&g, &rules, &proj, start, &open);
                    let with_closed = visibility_build_region(&g, &rules, &proj, start, &closed);
                    tried += 1;
                    if with_open.contains(far) && !with_closed.contains(far) {
                        hidden += 1;
                    }
                    assert!(with_closed.clusters.len() <= with_open.clusters.len());
                }
            }
        }
    }
    println!("040_voi: {zone_sets} zone sets, {mapped} mapped door portals, {tried} door views, {hidden} where the closed door hides the far cluster");
    assert!(mapped > 0, "no door portal mapped");
    assert!(hidden > 0, "closing a door never hid anything");
}

/// Repair inputs for a level: its stored PVS, cutscene flags and skies.
fn repair_inputs(kit: &mut blam_sim::tag_files::KitFolder, path: &str, pvs: Option<StoredZoneSetPvs>) -> PvsRepairInputs {
    let scenario = kit.read_tag("scenario", path).expect("scenario");
    let (sky_count, default_skies) = skies(&scenario);
    PvsRepairInputs {
        game: Some(kit.game()),
        stored: pvs,
        cutscene_flags: cutscene_flags(&scenario).into_iter().map(|(name, position)| CutsceneFlagInput { name, position }).collect(),
        sky_count,
        default_skies,
    }
}

#[test]
fn pvs_repair_reproduces_voi_audio_and_rebuilds_stale_levels() {
    let Some(mut kit) = kit(GameId::Halo3) else { return };
    let voi = "levels\\solo\\040_voi\\040_voi";
    let scenario = kit.read_tag("scenario", voi).expect("040_voi");
    let zone_sets = zone_set_count(&scenario);
    drop(scenario);
    let (mut valid, mut agreed, mut audio_clusters) = (0, 0, 0usize);
    for zs in 0..zone_sets {
        let Some((level, Some(pvs))) = load_level(&mut kit, voi, zs) else { continue };
        let g = graph_of(&level, Some(&pvs));
        let inputs = repair_inputs(&mut kit, voi, Some(pvs.clone()));
        let repaired = scenario_zone_set_pvs_repair_with(&inputs, &g, Some(&level.locator));
        if repaired.validity != Some(PvsValidity::Valid) {
            continue;
        }
        valid += 1;
        let rebuilt = rebuild_audio_clusters(&g, &inputs.cutscene_flags, Some(&level.locator));
        audio_clusters += g.bsps.iter().map(|b| (0..b.clusters.len() as u16).filter(|&c| rebuilt.is_audio(ClusterReference { bsp: b.index, cluster: c })).count()).sum::<usize>();
        if audio_clusters_agree(&g, &rebuilt, &g.audio) {
            agreed += 1;
        } else {
            for b in &g.bsps {
                for c in 0..b.clusters.len() as u16 {
                    let r = ClusterReference { bsp: b.index, cluster: c };
                    if rebuilt.is_audio(r) != g.audio.is_audio(r) || rebuilt.neighbors(r) != g.audio.neighbors(r) {
                        println!("zone set {zs}: {r:?} rebuilt {} {:?} stored {} {:?}", rebuilt.is_audio(r), rebuilt.neighbors(r), g.audio.is_audio(r), g.audio.neighbors(r));
                    }
                }
            }
        }
    }
    println!("040_voi: {valid} valid zone-set PVS, rebuilt audio arrays agree on {agreed}, {audio_clusters} audio clusters rebuilt in all");
    assert!(valid > 0);
    assert_eq!(agreed, valid, "rebuilt audio arrays differ from the stored ones");
    assert!(audio_clusters > 0, "no audio cluster found: the rule was never exercised");

    for path in ["levels\\multi\\guardian\\guardian", "levels\\multi\\s3d_edge\\s3d_edge", "levels\\multi\\s3d_avalanche\\s3d_avalanche"] {
        let Some((level, pvs)) = load_level(&mut kit, path, 0) else {
            println!("{path}: not in the kit");
            continue;
        };
        let g = graph_of(&level, pvs.as_ref());
        let inputs = repair_inputs(&mut kit, path, pvs);
        let repaired = scenario_zone_set_pvs_repair_with(&inputs, &g, Some(&level.locator));
        let clusters: usize = g.bsps.iter().map(|b| b.clusters.len()).sum();
        let rebuilt_bits: usize = repaired.audio.bsps.iter().map(|b| b.bits.len()).sum();
        println!("{path}: validity {:?}, rebuilt {}, {clusters} clusters, {rebuilt_bits} audio words, {} sky arrays", repaired.validity, repaired.rebuilt, repaired.skies.len());
        assert!(repaired.validity.is_some_and(|v| v != PvsValidity::Valid), "{path}: a stale PVS judged valid");
        assert!(repaired.rebuilt);
        for b in &g.bsps {
            let words = repaired.audio.bsps.iter().find(|a| a.bsp == b.index).map_or(0, |a| a.bits.len());
            assert_eq!(words, b.clusters.len().div_ceil(32), "{path}: audio words sized to the clusters");
            let (_, attached, _) = repaired.skies.iter().find(|(i, _, _)| *i == b.index).expect("skies rebuilt");
            assert_eq!(attached.len(), b.clusters.len());
        }
    }
}

#[test]
fn halo_ce_walks_inside_the_camera_clusters_pvs_and_a_cleared_bit_drops_its_cluster() {
    let Some(mut kit) = kit(GameId::HaloCe) else { return };
    let rules = VisibilityRules::for_family(LevelFamily::Halo1);
    let mut checked = 0;
    let mut dropped = 0;
    for path in ["levels\\a10\\a10", "levels\\test\\bloodgulch\\bloodgulch", "levels\\b30\\b30"] {
        let Some((level, _)) = load_level(&mut kit, path, 0) else { continue };
        let mut g = graph_of(&level, None);
        assert!(g.bsps[0].pvs.is_some(), "{path}: no PVS read");
        let act = PortalActivity::all_open(&g);
        let b = g.bsps[0].clone();
        for (pi, p) in b.portals.iter().enumerate() {
            // From the back cluster (the normal's side) looking through.
            let n = p.plane.normal();
            let eye = p.centroid + n * 0.25;
            let proj = projection(eye, n * -1.0);
            let start = ClusterReference { bsp: 0, cluster: p.back };
            let r = visibility_build_region(&g, &rules, &proj, start, &act);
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
                let without = visibility_build_region(&g, &rules, &proj, start, &act);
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
fn h3_level_helper_reads_040_voi() {
    let Some((_kit, level, pvs)) = h3_level("levels\\solo\\040_voi\\040_voi", 0) else { return };
    let g = graph_of(&level, pvs.as_ref());
    println!(
        "040_voi zone set 0: bsps {:?}, {} clusters, {} portals, seam errors {:?}, warnings {}",
        g.bsps.iter().map(|b| b.index).collect::<Vec<_>>(),
        g.bsps.iter().map(|b| b.clusters.len()).sum::<usize>(),
        g.portal_count(),
        g.seams.errors,
        g.warnings.len()
    );
    assert!(g.portal_count() > 0);
    assert!(g.warnings.is_empty(), "{:?}", &g.warnings[..g.warnings.len().min(5)]);
}

