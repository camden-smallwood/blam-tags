//! Clusters within a sphere, found through portals (Ares
//! `structures/cluster_partitions.cpp`, whose `cluster_partition_reconnect`
//! calls `structure_clusters_in_sphere` from `structures/structures.cpp`).
//! Owned by package E-D.
//!
//! An object, light or fog volume belongs to every cluster its bounding
//! sphere reaches from the cluster holding its location: the walk crosses a
//! portal when the sphere cuts the portal's plane inside the portal's polygon,
//! and crosses seams freely. One rule serves every game: Halo CE
//! (`structure_clusters_in_sphere`, MCC `0x8976B0`, portal test `0x896F50`),
//! Halo 2 (MCC `0x529710`), Halo 3 (Ares, MCC `0x1801BD724`), ODST
//! (`0x1406380F0`, portal test `0x140637620`), Reach and Halo 4.

use blam_tags::math::{RealPoint2d, RealPoint3d};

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
        if out.len() < max {
            out.push(cluster);
        }
        for next in g.seams.connected_cluster_references(cluster, false) {
            if marked.insert(next) {
                stack.push(next);
            }
        }
        let Some(b) = g.bsp(cluster.bsp) else { continue };
        let Some(k) = b.clusters.get(cluster.cluster as usize) else { continue };
        for &p in &k.portals {
            let portal = &b.portals[p as usize];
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
/// H3 MCC via Ares `structures.cpp:680`, ODST `0x140637620`): the centre lies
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

/// Whether a circle meets a convex polygon: rejected only when the centre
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
}
