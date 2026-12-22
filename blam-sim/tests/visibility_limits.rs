//! The portal walk on hand-built graphs: each family's limits, the portal
//! flags, doors, audio clusters and seams. Every case has its disagreeing
//! twin (the same graph with the rule's input changed).

use blam_sim::scenario::scenario_constants::BspIndex;
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::structures::structure_seams::{SeamBspInput, SeamIdentifierInput, SeamMap};
use blam_sim::visibility::visibility_collection::{
    AudioClusters, BspAudioClusters, BspPortals, ClusterPortals, Portal, PortalFlags, PortalGraph, VisibilityRegion,
    VisibilityRules,
};
use blam_sim::visibility::visibility_portal_activation::{DoorPortals, PortalActivity};
use blam_sim::visibility::visibility_portal_traversal::visibility_build_region;
use blam_sim::visibility::visibility_projections_and_volumes::VisibilityProjection;
use blam_tags::game::GameFamily;
use blam_tags::math::{RealPlane3d, RealPoint3d, RealVector3d};

/// The rules of a family's oldest game.
fn rules(family: GameFamily) -> VisibilityRules {
    match family {
        GameFamily::Halo1 => VisibilityRules::HALO1,
        GameFamily::Halo2 => VisibilityRules::HALO2,
        GameFamily::Halo3 => VisibilityRules::HALO3,
        GameFamily::Reach => VisibilityRules::REACH,
        GameFamily::Halo4 => VisibilityRules::HALO4,
    }
}

fn at(x: f32, y: f32, z: f32) -> RealPoint3d {
    RealPoint3d { x, y, z }
}

/// A 2×2 square portal in the plane `x = x0`, normal +x.
fn portal_at(x0: f32, back: u16, front: u16, normal_sign: f32) -> Portal {
    let v = |y: f32, z: f32| at(x0, y, z);
    Portal {
        back,
        front,
        plane: RealPlane3d { i: normal_sign, j: 0.0, k: 0.0, d: normal_sign * x0 },
        vertices: vec![v(-1.0, -1.0), v(1.0, -1.0), v(1.0, 1.0), v(-1.0, 1.0)],
        flags: PortalFlags::default(),
        centroid: v(0.0, 0.0),
        radius: 2f32.sqrt(),
    }
}

/// A straight tunnel of `n` clusters along +x: cluster `i` spans
/// `[i, i + 1]`, portal `i` joins clusters `i` and `i + 1` at `x = i + 1`.
/// From Halo 2 on the normal points into the front cluster, so the back is
/// the lower cluster; Halo CE's normal points into the back cluster.
fn tunnel(n: usize, family: GameFamily, bsp: BspIndex) -> BspPortals {
    let mut b = BspPortals { index: bsp, ..BspPortals::default() };
    for i in 0..n {
        b.clusters.push(ClusterPortals { attached_sky: None, visible_sky: None, ..ClusterPortals::default() });
        let _ = i;
    }
    for i in 0..n - 1 {
        let (lo, hi) = (i as u16, i as u16 + 1);
        let p = if family == GameFamily::Halo1 { portal_at(i as f32 + 1.0, hi, lo, 1.0) } else { portal_at(i as f32 + 1.0, lo, hi, 1.0) };
        b.portals.push(p);
        b.clusters[i].portals.push(i as u16);
        b.clusters[i + 1].portals.push(i as u16);
    }
    b
}

fn graph(family: GameFamily, bsps: Vec<BspPortals>) -> PortalGraph {
    let mut g = PortalGraph { family: Some(family), ..PortalGraph::default() };
    let mut base = 0;
    for mut b in bsps {
        b.portal_base = base;
        base += b.portals.len();
        g.bsps.push(b);
    }
    g
}

fn camera(x: f32, forward_x: f32) -> VisibilityProjection {
    VisibilityProjection {
        position: at(x, 0.0, 0.0),
        forward: RealVector3d { i: forward_x, j: 0.0, k: 0.0 },
        up: RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
        tan_half: [1.0, 1.0],
        z_near: 0.01,
        z_far: None,
    }
}

fn walk(g: &PortalGraph, family: GameFamily, proj: &VisibilityProjection, start: u16, act: &PortalActivity) -> VisibilityRegion {
    visibility_build_region(g, &rules(family), proj, ClusterReference { bsp: 0, cluster: start }, act)
}

fn clusters(r: &VisibilityRegion) -> Vec<u16> {
    let mut c: Vec<u16> = r.clusters.iter().map(|v| v.cluster.cluster).collect();
    c.sort_unstable();
    c
}

#[test]
fn each_family_stops_at_its_region_cluster_limit() {
    for (family, limit) in [
        (GameFamily::Halo1, 128),
        (GameFamily::Halo2, 128),
        (GameFamily::Halo3, 128),
        (GameFamily::Reach, 75),
        (GameFamily::Halo4, 75),
    ] {
        // Under the limit the whole tunnel is seen.
        let short = graph(family, vec![tunnel(60, family, 0)]);
        let r = walk(&short, family, &camera(0.5, 1.0), 0, &PortalActivity::all_open(&short));
        println!("{family:?}: 60-cluster tunnel → {} clusters, overflowed {}", r.clusters.len(), r.overflowed);
        assert_eq!(r.clusters.len(), 60, "{family:?}");
        assert!(!r.overflowed);
        // Past it the region holds exactly the limit and says it overflowed.
        let long = graph(family, vec![tunnel(200, family, 0)]);
        let r = walk(&long, family, &camera(0.5, 1.0), 0, &PortalActivity::all_open(&long));
        println!("{family:?}: 200-cluster tunnel → {} clusters, overflowed {}", r.clusters.len(), r.overflowed);
        assert_eq!(r.clusters.len(), limit, "{family:?}");
        assert!(r.overflowed, "{family:?}");
        assert!(r.volumes.len() <= rules(family).limits.volumes);
    }
}

#[test]
fn the_working_portal_limit_cuts_the_walk_where_halo_2s_larger_one_does_not() {
    // 300 clusters: 299 working portals past the seed. Halo 3's 256 overflow
    // during the walk; Halo 2's 1,024 do not (only its 128-cluster region
    // does).
    let h3 = graph(GameFamily::Halo3, vec![tunnel(300, GameFamily::Halo3, 0)]);
    let r3 = walk(&h3, GameFamily::Halo3, &camera(0.5, 1.0), 0, &PortalActivity::all_open(&h3));
    let h2 = graph(GameFamily::Halo2, vec![tunnel(100, GameFamily::Halo2, 0)]);
    let r2 = walk(&h2, GameFamily::Halo2, &camera(0.5, 1.0), 0, &PortalActivity::all_open(&h2));
    assert!(r3.overflowed);
    assert_eq!(r3.clusters.len(), 128);
    assert!(!r2.overflowed);
    assert_eq!(r2.clusters.len(), 100);
}

#[test]
fn a_camera_looking_away_sees_only_its_cluster() {
    for family in [GameFamily::Halo1, GameFamily::Halo2, GameFamily::Halo3, GameFamily::Reach, GameFamily::Halo4] {
        let g = graph(family, vec![tunnel(10, family, 0)]);
        let act = PortalActivity::all_open(&g);
        let ahead = walk(&g, family, &camera(4.5, 1.0), 4, &act);
        let behind = walk(&g, family, &camera(4.5, -1.0), 4, &act);
        assert_eq!(clusters(&ahead), (4..10).collect::<Vec<_>>(), "{family:?}");
        assert_eq!(clusters(&behind), (0..5).collect::<Vec<_>>(), "{family:?}");
        // Looking sideways through a narrow frustum (tangent 0.3), the
        // portals 0.5 ahead and behind are out of view.
        let mut side = camera(4.5, 0.0);
        side.forward = RealVector3d { i: 0.0, j: 1.0, k: 0.0 };
        side.tan_half = [0.3, 0.3];
        assert_eq!(clusters(&walk(&g, family, &side, 4, &act)), [4], "{family:?}");
    }
}

#[test]
fn one_way_and_no_way_portals_block_by_family() {
    for family in [GameFamily::Halo2, GameFamily::Halo3, GameFamily::Reach, GameFamily::Halo4] {
        let mut g = graph(family, vec![tunnel(6, family, 0)]);
        // Portal 2 one-way: crossed from its front (cluster 3) only.
        g.bsps[0].portals[2].flags.one_way = true;
        let act = PortalActivity::all_open(&g);
        let forward = walk(&g, family, &camera(0.5, 1.0), 0, &act);
        let backward = walk(&g, family, &camera(5.5, -1.0), 5, &act);
        assert_eq!(clusters(&forward), [0, 1, 2], "{family:?} one-way from the back");
        assert_eq!(clusters(&backward), [0, 1, 2, 3, 4, 5], "{family:?} one-way from the front");
        // Reversed: crossed from its back only.
        g.bsps[0].portals[2].flags = PortalFlags { one_way_reversed: true, ..PortalFlags::default() };
        assert_eq!(clusters(&walk(&g, family, &camera(0.5, 1.0), 0, &act)).len(), 6, "{family:?}");
        assert_eq!(clusters(&walk(&g, family, &camera(5.5, -1.0), 5, &act)), [3, 4, 5], "{family:?}");
        // No-way: never crossed (Halo 2 through its activation). Halo 4
        // crosses a no-way portal that is also a door.
        g.bsps[0].portals[2].flags = PortalFlags { no_way: true, ..PortalFlags::default() };
        let act = PortalActivity::all_open(&g);
        assert_eq!(clusters(&walk(&g, family, &camera(0.5, 1.0), 0, &act)), [0, 1, 2], "{family:?} no-way");
        g.bsps[0].portals[2].flags.door = true;
        let act = PortalActivity::all_open(&g);
        let door_too = clusters(&walk(&g, family, &camera(0.5, 1.0), 0, &act));
        if family == GameFamily::Halo4 {
            assert_eq!(door_too.len(), 6);
        } else {
            assert_eq!(door_too, [0, 1, 2], "{family:?} no-way door");
        }
    }
}

#[test]
fn a_door_at_rest_closed_hides_what_lies_behind_it_and_an_open_one_does_not() {
    let mut g = graph(GameFamily::Halo3, vec![tunnel(6, GameFamily::Halo3, 0)]);
    g.bsps[0].portals[2].flags.door = true;
    g.doors.push(DoorPortals { bsp: 0, portals: vec![2], device_id: Some(77) });
    let closed = PortalActivity::from_devices(&g, &|id| if id == 77 { 0.0 } else { 1.0 }, &[]);
    let open = PortalActivity::from_devices(&g, &|_| 1.0, &[]);
    assert_eq!(clusters(&walk(&g, GameFamily::Halo3, &camera(0.5, 1.0), 0, &closed)), [0, 1, 2]);
    assert_eq!(clusters(&walk(&g, GameFamily::Halo3, &camera(0.5, 1.0), 0, &open)).len(), 6);
}

#[test]
fn the_nearest_door_machine_owns_a_door_portal_in_halo_2_reach_and_halo_4() {
    use blam_sim::visibility::visibility_portal_activation::MachineSphere;
    for family in [GameFamily::Halo2, GameFamily::Reach, GameFamily::Halo4] {
        let mut g = graph(family, vec![tunnel(6, family, 0)]);
        g.bsps[0].portals[2].flags.door = true;
        g.doors.push(DoorPortals { bsp: 0, portals: vec![2], device_id: None });
        let door = |id: u32, x: f32, cluster: u16| MachineSphere {
            id,
            center: at(x, 0.0, 0.0),
            radius: 1.0,
            door: true,
            cluster: Some(ClusterReference { bsp: 0, cluster }),
        };
        // Machine 1 sits in the portal, machine 2 a little off it: 1 owns it.
        let machines = [door(1, 3.0, 2), door(2, 3.4, 3)];
        let r = |closed_id: u32| {
            let act = PortalActivity::from_devices(&g, &|id| if id == closed_id { 0.0 } else { 1.0 }, &machines);
            clusters(&walk(&g, family, &camera(0.5, 1.0), 0, &act))
        };
        assert_eq!(r(1), [0, 1, 2], "{family:?}: the owner closed");
        assert_eq!(r(2).len(), 6, "{family:?}: the other closed");
        // A machine too far from the portal owns nothing.
        let far = [door(1, 0.3, 0)];
        let act = PortalActivity::from_devices(&g, &|_| 0.0, &far);
        assert_eq!(clusters(&walk(&g, family, &camera(0.5, 1.0), 0, &act)).len(), 6, "{family:?}");
    }
}

#[test]
fn halo_3_audio_clusters_are_not_entered_from_outside_and_seed_their_neighbors() {
    let mut g = graph(GameFamily::Halo3, vec![tunnel(6, GameFamily::Halo3, 0)]);
    let act = PortalActivity::all_open(&g);
    assert_eq!(clusters(&walk(&g, GameFamily::Halo3, &camera(0.5, 1.0), 0, &act)).len(), 6);
    // Cluster 3 is an audio cluster: the walk from 0 stops at 2, and 2's
    // audio neighbor 3 is listed without being walked through.
    g.audio = AudioClusters {
        bsps: vec![BspAudioClusters { bsp: 0, bits: vec![1 << 3], neighbors: vec![vec![], vec![], vec![3], vec![], vec![3], vec![]] }],
    };
    assert_eq!(clusters(&walk(&g, GameFamily::Halo3, &camera(0.5, 1.0), 0, &act)), [0, 1, 2, 3]);
    // Reach has no audio clusters: the same graph walks through.
    let mut reach = g.clone();
    reach.family = Some(GameFamily::Reach);
    assert_eq!(clusters(&walk(&reach, GameFamily::Reach, &camera(0.5, 1.0), 0, &act)).len(), 6);
    // A start in an audio cluster moves to a non-audio neighbor.
    let from_audio = walk(&g, GameFamily::Halo3, &camera(3.5, 1.0), 3, &act);
    assert_eq!(from_audio.clusters[0].cluster.cluster, 2);
}

#[test]
fn seams_carry_the_walk_into_the_next_bsp() {
    // BSP 0: clusters 0..4 along x 0..4; BSP 1: clusters 0..4 along x 4..8.
    // Cluster 3 of BSP 0 and cluster 0 of BSP 1 meet on seam 0.
    let mut b1 = tunnel(4, GameFamily::Halo3, 1);
    for p in &mut b1.portals {
        let x = p.centroid.x + 4.0;
        *p = portal_at(x, p.back, p.front, 1.0);
    }
    let center = at(4.0, 0.0, 0.0);
    let seam = |bsp, cluster, clusters: usize| {
        let mut idx = vec![Vec::new(); clusters];
        idx[cluster as usize].push(0u8);
        SeamBspInput { bsp, seams: vec![SeamIdentifierInput { identifier: [7, 7, 7, 7], clusters: vec![(cluster, center)] }], cluster_seam_indices: idx }
    };
    for family in [GameFamily::Halo3, GameFamily::Reach] {
        let mut g = graph(family, vec![tunnel(4, family, 0), b1.clone()]);
        let act = PortalActivity::all_open(&g);
        let r = walk(&g, family, &camera(0.5, 1.0), 0, &act);
        assert!(r.clusters.iter().all(|c| c.cluster.bsp == 0), "{family:?}: no seams, no BSP 1");
        g.seams = SeamMap::build(&[seam(0, 3, 4), seam(1, 0, 4)], None);
        let r = walk(&g, family, &camera(0.5, 1.0), 0, &act);
        let in_b1 = r.clusters.iter().filter(|c| c.cluster.bsp == 1).count();
        println!("{family:?}: {} clusters, {in_b1} in BSP 1", r.clusters.len());
        assert_eq!(in_b1, 4, "{family:?}: the whole second BSP through the seam");
    }
}
