//! Clusters within a sphere, found through portals (Ares
//! `structures/cluster_partitions.cpp`, whose `cluster_partition_reconnect`
//! calls `structure_clusters_in_sphere` from `structures/structures.cpp`).
//!
//! An object, light or fog volume belongs to every cluster its bounding
//! sphere reaches from the cluster holding its location: the walk crosses a
//! portal when the sphere cuts the portal's plane inside the portal's polygon,
//! and crosses seams freely. One rule serves every game: Halo CE
//! (`structure_clusters_in_sphere`, MCC `0x8976B0`, portal test `0x896F50`),
//! Halo 2 (MCC `0x529710`), Halo 3 (Ares, MCC `0x1801BD724`), ODST
//! (`0x1406380F0`, portal test `0x140637620`), Reach and Halo 4.

use std::collections::HashMap;

use blam_tags::game::GameId;
use blam_tags::math::real_math::BoundingSphere;
use blam_tags::math::{RealPoint2d, RealPoint3d};

use crate::scenario::scenario_constants::BspIndex;
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::visibility::visibility_collection::{Portal, PortalGraph};
use crate::visibility::visibility_projections_and_volumes::plane_distance;

/// At most `max` clusters a sphere at `c` of radius `r` touches, walking
/// portals from `start`.
///
/// The walk starts from `start` and the clusters across its seams, takes
/// clusters off a stack, adds each cluster's seam partners, and pushes the
/// far cluster of every portal [`sphere_intersects_cluster_portal`] accepts.
/// Each cluster is visited once; the result lists them in visiting order.
/// A sphere of radius 0 gives `start` and its seam partners.
pub fn structure_clusters_in_sphere(g: &PortalGraph, start: ClusterReference, c: RealPoint3d, r: f32, max: usize) -> Vec<ClusterReference> {
    let initial = g.seams.connected_cluster_references(start, true);
    if r <= 0.0 {
        return initial.into_iter().take(max).collect();
    }
    let mut marked = std::collections::HashSet::new();
    let mut stack = Vec::new();
    for i in initial {
        if marked.insert(i) {
            stack.push(i);
        }
    }
    let mut out = Vec::new();
    while let Some(cluster) = stack.pop() {
        if out.len() >= max {
            break;
        }
        out.push(cluster);
        for next in g.seams.connected_cluster_references(cluster, false) {
            if marked.insert(next) {
                stack.push(next);
            }
        }
        let Some(b) = g.bsp(cluster.bsp) else { continue };
        let Some(k) = b.clusters.get(cluster.cluster as usize) else { continue };
        for &p in &k.portals {
            let Some(portal) = b.portals.get(usize::from(p)) else { continue };
            let other = if portal.back == cluster.cluster { portal.front } else { portal.back };
            let next = ClusterReference { bsp: cluster.bsp, cluster: other };
            if !marked.contains(&next) && sphere_intersects_cluster_portal(portal, c, r) {
                marked.insert(next);
                stack.push(next);
            }
        }
    }
    out
}

/// Whether a sphere touches a portal (`sphere_intersects_cluster_portal_internal`,
/// H3 MCC via Ares `structures.cpp:680`, ODST `0x140637620`): the center lies
/// within `r` of the portal's plane, the sphere meets the portal's bounding
/// sphere, and the circle the sphere cuts from the plane meets the portal's
/// polygon, tested in the plane's dominant projection.
pub fn sphere_intersects_cluster_portal(portal: &Portal, c: RealPoint3d, r: f32) -> bool {
    let plane = &portal.plane;
    let planar_distance = plane_distance(plane, c);
    let reach = r + portal.radius;
    if planar_distance.abs() >= r || c.distance_squared_to(portal.centroid) >= reach * reach {
        return false;
    }
    let n = [plane.i, plane.j, plane.k];
    let axis = projection_from_vector3d(n);
    let sign = n[axis] > 0.0;
    let on_plane = RealPoint3d { x: c.x - n[0] * planar_distance, y: c.y - n[1] * planar_distance, z: c.z - n[2] * planar_distance };
    let center = project_point3d(on_plane, axis, sign);
    let points: Vec<RealPoint2d> = portal.vertices.iter().map(|&v| project_point3d(v, axis, sign)).collect();
    let radius = (r * r - planar_distance * planar_distance).max(0.0).sqrt();
    convex_hull2d_test_circle(&points, center, radius)
}

/// The dominant axis of a normal: z, then y, then x on ties
/// (`projection_from_vector3d`).
pub(crate) fn projection_from_vector3d(n: [f32; 3]) -> usize {
    let (i, j, k) = (n[0].abs(), n[1].abs(), n[2].abs());
    if k >= j && k >= i {
        2
    } else if j >= i {
        1
    } else {
        0
    }
}

/// `global_projection3d_mappings[axis][sign]`: the two kept coordinates.
const PROJECTION_MAPPINGS: [[[usize; 2]; 2]; 3] = [[[2, 1], [1, 2]], [[0, 2], [2, 0]], [[1, 0], [0, 1]]];

/// A point dropped onto the plane of `axis` (`project_point3d`).
pub(crate) fn project_point3d(p: RealPoint3d, axis: usize, sign: bool) -> RealPoint2d {
    let v = [p.x, p.y, p.z];
    let m = PROJECTION_MAPPINGS[axis][usize::from(sign)];
    RealPoint2d { x: v[m[0]], y: v[m[1]] }
}

/// Whether a circle meets a convex polygon: rejected only when the center
/// lies outside some edge by more than the radius (`convex_hull2d_test_circle`,
/// H3 MCC `0x1804E0830`; ODST `0x140740020`).
pub(crate) fn convex_hull2d_test_circle(points: &[RealPoint2d], p: RealPoint2d, radius: f32) -> bool {
    let radius_squared = radius * radius;
    let n = points.len();
    for i in 0..n {
        let p0 = points[i];
        let p1 = points[(i + 1) % n];
        let (ex, ey) = (p1.x - p0.x, p1.y - p0.y);
        let (tx, ty) = (p.x - p0.x, p.y - p0.y);
        let magnitude_squared = ex * ex + ey * ey;
        if magnitude_squared != 0.0 {
            // `cross_product2d(p0p, p0p1)`.
            let cross = tx * ey - ty * ex;
            if cross > 0.0 && cross * cross > radius_squared * magnitude_squared {
                return false;
            }
        }
    }
    true
}

/// The most clusters one object joins (`MAXIMUM_CLUSTERS_PER_DATUM`, Ares
/// `cluster_partitions.cpp:42`).
pub const MAXIMUM_CLUSTERS_PER_OBJECT: usize = 256;

/// How far an object's center is raised when it lies in no cluster
/// (`k_soft_surface_maximum_sink`, Ares `objects.cpp:636`; the retry in
/// `object_reconnect_to_map`).
pub const SOFT_SURFACE_MAXIMUM_SINK: f32 = 0.2;

/// `p` as the engine's point.
pub fn engine_point(p: [f32; 3]) -> RealPoint3d {
    RealPoint3d { x: p[0], y: p[1], z: p[2] }
}

/// Where an object is looked for when its bounding sphere's center is in
/// no cluster (`object_reconnect_to_map`, the location it hands
/// `cluster_partition_reconnect`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObjectLocationRetry {
    /// Halo CE and Halo 2: at the object's position (MCC haloce_tag_test
    /// `0x8059F0` and halo2_tag_test `0x8733E0`:
    /// `scenario_location_from_point(object->bounding_sphere_center)`, and
    /// on no cluster again from the position `object_set_position` stores).
    /// An elevator whose sphere center sinks into the floor under it is
    /// still found from its origin in the shaft.
    Position,
    /// The center raised [`SOFT_SURFACE_MAXIMUM_SINK`] (Ares
    /// `objects.cpp:8417`, Halo 3 on).
    SoftSurfaceSink,
}

impl ObjectLocationRetry {
    /// The rule `game`'s `object_reconnect_to_map` follows.
    pub fn for_game(game: GameId) -> Self {
        match game {
            GameId::HaloCe | GameId::Halo2 => ObjectLocationRetry::Position,
            GameId::Halo3
            | GameId::Halo3Odst
            | GameId::HaloReach
            | GameId::Halo4
            | GameId::Halo2Amp
            | GameId::CampaignEvolved
            | GameId::Halo5 => ObjectLocationRetry::SoftSurfaceSink,
        }
    }

    /// Whether the games with this rule also look for a new object where its
    /// sphere touches the structure (`object_find_initial_location`: Halo 3
    /// Sapien `0x14094B5E0`, ODST Sapien `0x1409E6A30`, Reach and Halo 4).
    /// Halo CE and Halo 2 have no such step.
    pub fn finds_by_contact(self) -> bool {
        self == ObjectLocationRetry::SoftSurfaceSink
    }

    /// The cluster an object with this sphere `center` and `position` is
    /// located in, by `locate` (the cluster holding a point).
    pub fn locate(self, locate: &dyn Fn([f32; 3]) -> Option<ClusterReference>, center: [f32; 3], position: [f32; 3]) -> Option<ClusterReference> {
        locate(center).or_else(|| match self {
            ObjectLocationRetry::Position => locate(position),
            ObjectLocationRetry::SoftSurfaceSink => locate([center[0], center[1], center[2] + SOFT_SURFACE_MAXIMUM_SINK]),
        })
    }
}

/// The cluster an object's stored location names: what `object_get_location`
/// answers for it, and where its attached lights are looked for. By `retry`'s
/// rule over the sphere's center and the object's `position`; with `contact`
/// (a sphere's contact cluster, `objects::objects::sphere_contact_cluster`)
/// first as `object_find_initial_location` finds a new object: the center,
/// else where the sphere touches the structure, else the position.
pub fn object_stored_location(
    retry: ObjectLocationRetry,
    contact: Option<&dyn Fn([f32; 3], f32) -> Option<ClusterReference>>,
    locate: &dyn Fn([f32; 3]) -> Option<ClusterReference>,
    sphere: &BoundingSphere,
    position: [f32; 3],
) -> Option<ClusterReference> {
    let initial = contact.and_then(|contact| {
        locate(sphere.center).or_else(|| contact(sphere.center, sphere.radius)).or_else(|| locate(position))
    });
    initial.or_else(|| retry.locate(locate, sphere.center, position))
}

/// Which clusters list each object's instances.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ObjectPartition {
    /// Per cluster, the object instances it lists (scene instance indices,
    /// in scene order).
    pub clusters: HashMap<(BspIndex, u16), Vec<u32>>,
    /// Each placed object instance's location cluster.
    pub location: HashMap<u32, ClusterReference>,
    /// Objects partitioned (instances sharing an object pick id are one).
    pub objects: usize,
    /// Objects whose center is in no cluster: listed nowhere.
    pub outside: usize,
    /// Objects that reached more than [`MAXIMUM_CLUSTERS_PER_OBJECT`]
    /// clusters (the engine's "touched too many clusters").
    pub overflowed: usize,
}

/// A sphere holding both.
pub fn merge_spheres(a: BoundingSphere, b: BoundingSphere) -> BoundingSphere {
    let d: [f32; 3] = std::array::from_fn(|k| b.center[k] - a.center[k]);
    let distance = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    if distance + b.radius <= a.radius {
        return a;
    }
    if distance + a.radius <= b.radius {
        return b;
    }
    let radius = (distance + a.radius + b.radius) * 0.5;
    let t = (radius - a.radius) / distance.max(f32::MIN_POSITIVE);
    BoundingSphere { center: std::array::from_fn(|k| a.center[k] + d[k] * t), radius }
}

/// One object to partition: its sphere, its position (its first
/// instance's origin, or its ultimate parent's) and the scene instances
/// that draw it.
#[derive(Debug, Clone)]
pub struct ObjectGroup {
    pub sphere: BoundingSphere,
    pub position: [f32; 3],
    pub instances: Vec<u32>,
}

/// Locate and list each of `groups` (`object_reconnect_to_map` →
/// `cluster_partition_reconnect`): each starts from its
/// [`object_stored_location`], and `reach(start, center, radius, max)` gives
/// the clusters the sphere reaches from there, at most
/// [`MAXIMUM_CLUSTERS_PER_OBJECT`].
pub fn partition_object_groups(
    groups: Vec<ObjectGroup>,
    retry: ObjectLocationRetry,
    contact: Option<&dyn Fn([f32; 3], f32) -> Option<ClusterReference>>,
    locate: &dyn Fn([f32; 3]) -> Option<ClusterReference>,
    reach: &dyn Fn(ClusterReference, [f32; 3], f32, usize) -> Vec<ClusterReference>,
) -> ObjectPartition {
    let mut out = ObjectPartition { objects: groups.len(), ..ObjectPartition::default() };
    for ObjectGroup { sphere, position, instances } in groups {
        let Some(start) = object_stored_location(retry, contact, locate, &sphere, position) else {
            out.outside += 1;
            continue;
        };
        let mut clusters = reach(start, sphere.center, sphere.radius, MAXIMUM_CLUSTERS_PER_OBJECT + 1);
        if clusters.len() > MAXIMUM_CLUSTERS_PER_OBJECT {
            out.overflowed += 1;
            clusters.truncate(MAXIMUM_CLUSTERS_PER_OBJECT);
        }
        for &i in &instances {
            out.location.insert(i, start);
        }
        for c in clusters {
            out.clusters.entry((c.bsp, c.cluster)).or_default().extend_from_slice(&instances);
        }
    }
    for list in out.clusters.values_mut() {
        list.sort_unstable();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::visibility::visibility_collection::PortalFlags;
    use blam_tags::math::RealPlane3d;

    fn square_portal_at_x(x: f32) -> Portal {
        // A 2×2 square in the plane x = `x`, normal +x, wound so it is
        // counter-clockwise in the plane's projection (y, z).
        let v = |y: f32, z: f32| RealPoint3d { x, y, z };
        Portal {
            back: 0,
            front: 1,
            plane: RealPlane3d { i: 1.0, j: 0.0, k: 0.0, d: x },
            vertices: vec![v(-1.0, -1.0), v(1.0, -1.0), v(1.0, 1.0), v(-1.0, 1.0)],
            flags: PortalFlags::default(),
            centroid: v(0.0, 0.0),
            radius: 2f32.sqrt(),
        }
    }

    #[test]
    fn a_sphere_touches_a_portal_it_cuts_inside_the_polygon_and_not_one_it_misses() {
        let p = square_portal_at_x(5.0);
        let at = |x: f32, y: f32, z: f32| RealPoint3d { x, y, z };
        assert!(sphere_intersects_cluster_portal(&p, at(5.5, 0.0, 0.0), 1.0));
        // Too far from the plane.
        assert!(!sphere_intersects_cluster_portal(&p, at(7.0, 0.0, 0.0), 1.0));
        // In the plane but beside the polygon by more than the cut circle.
        assert!(!sphere_intersects_cluster_portal(&p, at(5.0, 0.0, 3.5), 1.0));
        // Beside it by less than the circle.
        assert!(sphere_intersects_cluster_portal(&p, at(5.0, 0.0, 1.5), 1.0));
    }

    /// Where each game finds an object, best place first: each place is a
    /// cluster of its own, and taking the first away leaves the next, until
    /// the object is nowhere. A game that never looks at a place does not
    /// find an object that is only there.
    #[test]
    fn each_game_finds_an_object_in_its_own_order() {
        const CENTER: u16 = 1;
        const POSITION: u16 = 2;
        const RAISED: u16 = 3;
        const TOUCHED: u16 = 4;
        let sphere = BoundingSphere { center: [0.0; 3], radius: 2.0 };
        let position = [0.0, 0.0, 10.0];
        let find = |game: GameId, holds: &[u16]| {
            let at = |cluster: u16| holds.contains(&cluster).then_some(ClusterReference { bsp: 0, cluster });
            let locate = |p: [f32; 3]| {
                at(if p == sphere.center {
                    CENTER
                } else if p == position {
                    POSITION
                } else {
                    assert_eq!(p, [0.0, 0.0, SOFT_SURFACE_MAXIMUM_SINK], "{game:?}");
                    RAISED
                })
            };
            let contact = |center: [f32; 3], radius: f32| {
                assert_eq!((center, radius), (sphere.center, sphere.radius), "{game:?}");
                at(TOUCHED)
            };
            let retry = ObjectLocationRetry::for_game(game);
            let contact = retry.finds_by_contact().then_some(&contact as &dyn Fn([f32; 3], f32) -> Option<ClusterReference>);
            object_stored_location(retry, contact, &locate, &sphere, position).map(|found| found.cluster)
        };
        let gen3: &[u16] = &[CENTER, TOUCHED, POSITION, RAISED];
        for (game, order) in [
            (GameId::HaloCe, &[CENTER, POSITION][..]),
            (GameId::Halo2, &[CENTER, POSITION]),
            (GameId::Halo3, gen3),
            (GameId::Halo3Odst, gen3),
            (GameId::HaloReach, gen3),
            (GameId::Halo4, gen3),
            (GameId::Halo2Amp, gen3),
        ] {
            let mut holds = vec![CENTER, POSITION, RAISED, TOUCHED];
            for &next in order {
                assert_eq!(find(game, &holds), Some(next), "{game:?} with {holds:?}");
                holds.retain(|&place| place != next);
            }
            assert_eq!(find(game, &holds), None, "{game:?} looks nowhere else");
        }
    }
}
