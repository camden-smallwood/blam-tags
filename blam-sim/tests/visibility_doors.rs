//! Door state for the still view (`visibility_doors_level`): which door
//! portals the level's machines close, on hand-built graphs (every case with
//! its disagreeing twin) and on one level per game.
//!
//! Kit cases read `BLAM_TEST_H2EK`, `BLAM_TEST_H3EK`, `BLAM_TEST_ODSTEK`,
//! `BLAM_TEST_HREK`, `BLAM_TEST_H4EK` (kit roots) through
//! `blam_tags::test_kits`; a kit that is not set prints that it was skipped.
//! Release only.

use blam_sim::objects::object_placement::CreationOptions;
use blam_sim::scenario::scenario_constants::LevelFamily;
use blam_sim::scenario::scenario_zone_sets::BspSelection;
use blam_sim::scenario::scenario_zone_state::level_load;
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::tag_files::BackendTags;
use blam_sim::visibility::visibility_collection::{BspPortals, ClusterPortals, Portal, PortalFlags, PortalGraph, VisibilityRules};
use blam_sim::visibility::visibility_doors_level::{LevelMachine, level_door_activity, level_doors, level_doors_from};
use blam_sim::visibility::visibility_portal_activation::{DoorPortals, PortalActivity};
use blam_sim::visibility::visibility_portal_traversal::visibility_build_region;
use blam_sim::visibility::visibility_projections_and_volumes::VisibilityProjection;
use blam_tags::game::GameId;
use blam_tags::math::{RealPlane3d, RealPoint3d, RealVector3d};
use blam_tags::test_kits::{definitions_root, kit_tags};

fn at(x: f32, y: f32, z: f32) -> RealPoint3d {
    RealPoint3d { x, y, z }
}

/// A tunnel of `n` clusters along +x (cluster `i` spans `[i, i + 1]`,
/// portal `i` at `x = i + 1`, normal +x into the front cluster: Halo 2 on).
fn tunnel(family: LevelFamily, n: usize) -> PortalGraph {
    let mut b = BspPortals { index: 0, ..BspPortals::default() };
    for _ in 0..n {
        b.clusters.push(ClusterPortals { attached_sky: None, visible_sky: None, ..ClusterPortals::default() });
    }
    for i in 0..n - 1 {
        let x0 = i as f32 + 1.0;
        let v = |y: f32, z: f32| at(x0, y, z);
        b.portals.push(Portal {
            back: i as u16,
            front: i as u16 + 1,
            plane: RealPlane3d { i: 1.0, j: 0.0, k: 0.0, d: x0 },
            vertices: vec![v(-1.0, -1.0), v(1.0, -1.0), v(1.0, 1.0), v(-1.0, 1.0)],
            flags: PortalFlags::default(),
            centroid: v(0.0, 0.0),
            radius: 2f32.sqrt(),
        });
        b.clusters[i].portals.push(i as u16);
        b.clusters[i + 1].portals.push(i as u16);
    }
    PortalGraph { family: Some(family), bsps: vec![b], ..PortalGraph::default() }
}

/// The clusters seen from `x = 0.5` looking down +x.
fn seen(g: &PortalGraph, family: LevelFamily, act: &PortalActivity) -> usize {
    let camera = VisibilityProjection {
        position: at(0.5, 0.0, 0.0),
        forward: RealVector3d { i: 1.0, j: 0.0, k: 0.0 },
        up: RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
        tan_half: [1.0, 1.0],
        z_near: 0.01,
        z_far: None,
    };
    visibility_build_region(g, &VisibilityRules::for_family(family), &camera, ClusterReference { bsp: 0, cluster: 0 }, act).clusters.len()
}

fn machine(unique_id: u32, position: f32, x: f32, door: bool, cluster: u16) -> LevelMachine {
    LevelMachine {
        created: 0,
        placement: 0,
        unique_id,
        position,
        center: at(x, 0.0, 0.0),
        radius: 1.0,
        door,
        cluster: Some(ClusterReference { bsp: 0, cluster }),
    }
}

/// Halo 3 and ODST: the association's device id names the machine; a
/// machine at 0 closes its portal, at 1 leaves it open, and an id no machine
/// has leaves it open.
#[test]
fn halo_3_doors_close_by_device_id() {
    let mut g = tunnel(LevelFamily::Halo3, 6);
    g.bsps[0].portals[2].flags.door = true;
    g.doors.push(DoorPortals { bsp: 0, portals: vec![2], device_id: Some(77) });
    let closed = level_doors_from(&g, vec![machine(77, 0.0, 3.0, false, 2)], Vec::new());
    assert_eq!((closed.door_portals, closed.owned, closed.closed), (1, 1, 1));
    assert_eq!(seen(&g, LevelFamily::Halo3, &closed.activity), 3, "the walk stops at the closed door");
    // Disagreeing twins: the same door open; a machine of another id.
    let open = level_doors_from(&g, vec![machine(77, 1.0, 3.0, false, 2)], Vec::new());
    assert_eq!((open.owned, open.closed), (1, 0));
    assert_eq!(seen(&g, LevelFamily::Halo3, &open.activity), 6);
    let other = level_doors_from(&g, vec![machine(78, 0.0, 3.0, false, 2)], Vec::new());
    assert_eq!((other.owned, other.closed), (0, 0), "no machine of that id: the portal stays open");
    assert_eq!(other.activity, PortalActivity::all_open(&g));
}

/// Halo 2, Reach, Halo 4: the nearest door machine owns the portal; a
/// machine whose tag is not a door (nor a portal blocker) owns nothing.
#[test]
fn nearest_door_machines_close_their_portal() {
    for family in [LevelFamily::Halo2, LevelFamily::Reach, LevelFamily::Halo4] {
        let mut g = tunnel(family, 6);
        g.bsps[0].portals[2].flags.door = true;
        g.doors.push(DoorPortals { bsp: 0, portals: vec![2], device_id: None });
        let closed = level_doors_from(&g, vec![machine(1, 0.0, 3.0, true, 2)], Vec::new());
        assert_eq!((closed.door_portals, closed.owned, closed.closed), (1, 1, 1), "{family:?}");
        assert_eq!(seen(&g, family, &closed.activity), 3, "{family:?}");
        let open = level_doors_from(&g, vec![machine(1, 1.0, 3.0, true, 2)], Vec::new());
        assert_eq!((open.owned, open.closed), (1, 0), "{family:?}");
        assert_eq!(seen(&g, family, &open.activity), 6, "{family:?}");
        let platform = level_doors_from(&g, vec![machine(1, 0.0, 3.0, false, 2)], Vec::new());
        assert_eq!((platform.owned, platform.closed), (0, 0), "{family:?}: not a door");
        assert_eq!(seen(&g, family, &platform.activity), 6, "{family:?}");
        // Two doors: the nearer one decides.
        let pair = [machine(1, 1.0, 3.0, true, 2), machine(2, 0.0, 3.4, true, 3)];
        assert_eq!(seen(&g, family, &level_door_activity(&g, &pair)), 6, "{family:?}: the nearer door is open");
        let pair = [machine(1, 0.0, 3.0, true, 2), machine(2, 1.0, 3.4, true, 3)];
        assert_eq!(seen(&g, family, &level_door_activity(&g, &pair)), 3, "{family:?}: the nearer door is closed");
    }
}

/// Halo CE has no door portals: whatever its machines, every portal is open.
#[test]
fn halo_ce_portals_stay_open() {
    let g = tunnel(LevelFamily::Halo1, 6);
    let doors = level_doors_from(&g, vec![machine(1, 0.0, 3.0, true, 2)], Vec::new());
    assert_eq!(doors.activity, PortalActivity::all_open(&g));
    assert_eq!(doors.door_portals, 0);
}

/// Per game, one level's machines and door portals. Each kit checks the
/// control pair: every machine forced open closes nothing, every machine
/// forced shut closes exactly the owned portals. Halo 3's 040_voi must own
/// door portals, so its pair disagrees. It loads zone set 1 (`intro_faa`,
/// BSPs 0 and 1): its PVS (`zone set pvs[2]`) maps BSP 0's portal 2 to
/// unique id 9880809, `machines[42]` (`voi_door_arms_new`, origin BSP 1).
/// Sapien's first zone set (`intro`, BSP 0 alone) lists the same
/// association, but the door stands outside BSP 0, so it is not created
/// there (`halo3_bsps`: its sphere touches no active BSP) and nothing owns
/// the portal: that zone set cannot tell open from shut.
#[test]
fn every_game_reads_its_doors() {
    let cases: [(&str, GameId, &str, Option<BspSelection>); 5] = [
        ("BLAM_TEST_H2EK", GameId::Halo2, "scenarios\\solo\\07a_highcharity\\07a_highcharity", None),
        ("BLAM_TEST_H3EK", GameId::Halo3, "levels\\solo\\040_voi\\040_voi", Some(BspSelection::ZoneSet(1))),
        ("BLAM_TEST_ODSTEK", GameId::Halo3Odst, "levels\\atlas\\h100\\h100", None),
        ("BLAM_TEST_HREK", GameId::HaloReach, "levels\\solo\\m50\\m50", None),
        ("BLAM_TEST_H4EK", GameId::Halo4, "environments\\solo\\m60_rescue\\m60_rescue", None),
    ];
    for (var, game, path, selection) in cases {
        let Some(tags) = kit_tags(var) else {
            eprintln!("{var} not set: {path} skipped");
            continue;
        };
        let mut k = BackendTags::kit_folder(game, tags, definitions_root());
        let level = level_load(&mut k, path, selection, &CreationOptions::default()).unwrap_or_else(|e| panic!("{path}: {e:?}"));
        let doors = level_doors(&level, &mut k);
        let door_machines = doors.machines.iter().filter(|m| m.door).count();
        let located = doors.machines.iter().filter(|m| m.cluster.is_some()).count();
        let at_zero = doors.machines.iter().filter(|m| m.position == 0.0).count();
        eprintln!(
            "{path} ({:?}): {} machines ({door_machines} doors or blockers, {located} in a cluster, {at_zero} at rest at 0); {} door portals, {} owned, {} closed; {} warnings {:?}",
            level.selection,
            doors.machines.len(),
            doors.door_portals,
            doors.owned,
            doors.closed,
            doors.warnings.len(),
            doors.warnings.iter().take(3).collect::<Vec<_>>()
        );
        let forced = |position: f32| {
            let machines = doors.machines.iter().map(|m| LevelMachine { position, ..m.clone() }).collect();
            level_doors_from(&level.portals, machines, Vec::new())
        };
        let open = forced(1.0);
        let shut = forced(0.0);
        assert_eq!(open.closed, 0, "{path}: every machine open closes nothing");
        assert_eq!(open.activity, PortalActivity::all_open(&level.portals), "{path}");
        assert_eq!(shut.closed, shut.owned, "{path}: every machine shut closes every owned portal");
        assert!(doors.closed <= doors.owned && doors.owned <= doors.door_portals, "{path}");
        if game == GameId::Halo3 {
            assert!(doors.owned > 0, "{path}: the portal=>device map names created machines");
            assert_ne!(open.activity, shut.activity, "{path}: the control pair must disagree");
        }
    }
}
