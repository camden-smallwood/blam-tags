//! The camera's projection, the volumes the portal walk narrows it into, and
//! sphere tests against them (Ares
//! `visibility/visibility_projections_and_volumes.cpp`).
//!
//! The projection's basis is the one Ares's `render_visibility_build_projection`
//! (H3 MCC `0x1806950F0`) builds: x to the camera's right, y up, z backwards,
//! so a point in front of the camera has z < 0 and its tangent-space
//! coordinates are `(x / −z, y / −z)`. Planes follow the engine's
//! `plane3d_distance_to_point` convention, `n·p − d`, with outward normals:
//! a point inside a volume is at a negative distance from every plane.

use blam_tags::math::real_math::Aabb;
use blam_tags::math::{RealPlane3d, RealPoint2d, RealPoint3d, RealRectangle2d, RealVector3d};

use crate::scenario::scenario_constants::BspIndex;

/// The camera, as the portal walk sees it.
#[derive(Debug, Clone, Copy)]
pub struct VisibilityProjection {
    pub position: RealPoint3d,
    pub forward: RealVector3d,
    pub up: RealVector3d,
    /// Tangents of the half angles, horizontal and vertical.
    pub tan_half: [f32; 2],
    pub z_near: f32,
    pub z_far: Option<f32>,
}

/// The far distance used where the projection has none: far enough that the
/// far plane never rejects anything a level holds.
pub(crate) const UNBOUNDED_FAR_DISTANCE: f32 = 1.0e30;

/// The orthonormal basis of a projection: right, up and back (camera space
/// x, y, z), and its origin.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ProjectionBasis {
    pub right: RealVector3d,
    pub up: RealVector3d,
    pub back: RealVector3d,
    pub origin: RealPoint3d,
    pub forward: RealVector3d,
    pub near_distance: f32,
    /// `None`: the projection has no far plane.
    pub far_distance: Option<f32>,
    /// The projection's tangent-space bounds (`frustum bounds`).
    pub bounds: RealRectangle2d,
}

impl ProjectionBasis {
    pub fn new(p: &VisibilityProjection) -> Self {
        let forward = p.forward.normalized();
        let right = forward.cross(p.up).normalized();
        let up = right.cross(forward).normalized();
        let back = RealVector3d { i: -forward.i, j: -forward.j, k: -forward.k };
        let bounds = RealRectangle2d { x0: -p.tan_half[0], x1: p.tan_half[0], y0: -p.tan_half[1], y1: p.tan_half[1] };
        ProjectionBasis { right, up, back, origin: p.position, forward, near_distance: p.z_near, far_distance: p.z_far, bounds }
    }

    /// A world point in camera space.
    pub fn to_basis(self, p: RealPoint3d) -> RealPoint3d {
        let v = p - self.origin;
        RealPoint3d { x: v.dot(self.right), y: v.dot(self.up), z: v.dot(self.back) }
    }

    /// A camera-space point in the world.
    pub fn to_world(self, p: RealPoint3d) -> RealPoint3d {
        self.origin + self.right * p.x + self.up * p.y + self.back * p.z
    }

    /// A camera-space plane in the world (`matrix4x3_transform_plane`).
    pub fn plane_to_world(&self, n: RealVector3d, d: f32) -> RealPlane3d {
        let w = self.right * n.i + self.up * n.j + self.back * n.k;
        RealPlane3d { i: w.i, j: w.j, k: w.k, d: d + w.dot(self.origin.as_vector()) }
    }

    /// The projection's hull: its bounds as a counter-clockwise quadrilateral
    /// (`polygon2d_from_bounds`).
    pub fn hull(&self) -> Vec<RealPoint2d> {
        polygon2d_from_bounds(&self.bounds)
    }

    pub fn far(&self) -> f32 {
        self.far_distance.unwrap_or(UNBOUNDED_FAR_DISTANCE)
    }
}

/// A volume narrowed through portals: a pyramid from the camera through a
/// tangent-space rectangle, cut by the near and far planes
/// (`visibility_volume`).
#[derive(Debug, Clone, Default)]
pub struct VisibilityVolume {
    /// Left, right, bottom, top, near, far; outward.
    pub planes: [RealPlane3d; 6],
    /// The tangent-space rectangle the volume was built from.
    pub frustum_bounds: RealRectangle2d,
    /// The four far corners, then the camera (debug drawing). Where the
    /// projection has no far plane, the corners are at unit distance.
    pub world_vertices: [RealPoint3d; 5],
    /// The region cluster the volume belongs to.
    pub region_cluster: u16,
    /// The nearest camera-space depth of the portal it came through.
    pub portal_nearest_z: f32,
    /// The plane of the portal it came through: BSP and collision plane
    /// index; `None` for the camera's own cluster.
    pub portal_plane: Option<(BspIndex, u32)>,
    /// The box about [`Self::world_vertices`], which a sphere has to touch as
    /// well. Halo CE alone tests it (Sapien `0x541780`, MCC tag_test
    /// `0x82AB20`); `None` elsewhere.
    pub world_bounds: Option<Aabb>,
}

/// Where a sphere lies against a volume.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SphereTest {
    Outside,
    Partial,
    Inside,
}

/// Where a sphere at `c` of radius `r` lies against `v`: outside when some
/// plane is farther than `r`, inside when every plane is nearer than `−r`
/// (Ares `visibility_volume_test_sphere`, the scalar form of
/// `IntersectSphere6Planes2`, H3 MCC `0x18049AC30`; Reach
/// `0x82766668` on 360 returns the same three answers).
pub fn visibility_volume_test_sphere(v: &VisibilityVolume, c: RealPoint3d, r: f32) -> SphereTest {
    if v.world_bounds.is_some_and(|bounds| {
        [c.x, c.y, c.z].iter().enumerate().any(|(axis, at)| at - r > bounds.max[axis] || at + r < bounds.min[axis])
    }) {
        return SphereTest::Outside;
    }
    let mut result = SphereTest::Inside;
    for plane in &v.planes {
        let distance = plane_distance(plane, c);
        if distance > r {
            return SphereTest::Outside;
        }
        // Not fully inside this plane (a NaN distance counts as not inside).
        if distance >= -r || distance.is_nan() {
            result = SphereTest::Partial;
        }
    }
    result
}

/// The volume through `bounds` (`visibility_volume_build`, H3 MCC
/// `0x18050C8F0`); `None` when the rectangle is empty.
pub(crate) fn visibility_volume_build(basis: &ProjectionBasis, bounds: &RealRectangle2d) -> Option<VisibilityVolume> {
    if !(bounds.x0 < bounds.x1 && bounds.y0 < bounds.y1) {
        return None;
    }
    let far = basis.far();
    let corner_distance = basis.far_distance.unwrap_or(1.0);
    let corner = |x: f32, y: f32| basis.to_world(RealPoint3d { x: x * corner_distance, y: y * corner_distance, z: -corner_distance });
    let world_vertices = [
        corner(bounds.x0, bounds.y1),
        corner(bounds.x0, bounds.y0),
        corner(bounds.x1, bounds.y1),
        corner(bounds.x1, bounds.y0),
        basis.origin,
    ];
    let side = |i: f32, j: f32, k: f32| basis.plane_to_world(RealVector3d { i, j, k }.normalized(), 0.0);
    let planes = [
        side(-1.0, 0.0, -bounds.x0),
        side(1.0, 0.0, bounds.x1),
        side(0.0, -1.0, -bounds.y0),
        side(0.0, 1.0, bounds.y1),
        // The camera's near plane negated: n = −forward,
        // d = −(forward·position + near).
        RealPlane3d {
            i: -basis.forward.i,
            j: -basis.forward.j,
            k: -basis.forward.k,
            d: -(basis.forward.dot(basis.origin.as_vector()) + basis.near_distance),
        },
        basis.plane_to_world(RealVector3d { i: 0.0, j: 0.0, k: -1.0 }, far),
    ];
    Some(VisibilityVolume {
        planes,
        frustum_bounds: *bounds,
        world_vertices,
        region_cluster: 0,
        portal_nearest_z: 0.0,
        portal_plane: None,
        world_bounds: None,
    })
}

/// `plane3d_distance_to_point`: `n·p − d`.
pub(crate) fn plane_distance(plane: &RealPlane3d, p: RealPoint3d) -> f32 {
    plane.i * p.x + plane.j * p.y + plane.k * p.z - plane.d
}

/// The rectangle as a counter-clockwise quadrilateral (`polygon2d_from_bounds`,
/// H3 MCC `0x1801921B0`).
pub(crate) fn polygon2d_from_bounds(b: &RealRectangle2d) -> Vec<RealPoint2d> {
    vec![
        RealPoint2d { x: b.x0, y: b.y0 },
        RealPoint2d { x: b.x1, y: b.y0 },
        RealPoint2d { x: b.x1, y: b.y1 },
        RealPoint2d { x: b.x0, y: b.y1 },
    ]
}

/// An empty rectangle, which any enclosed point replaces
/// (`global_null_rectangle2d`).
pub(crate) const NULL_RECTANGLE2D: RealRectangle2d =
    RealRectangle2d { x0: f32::MAX, x1: -f32::MAX, y0: f32::MAX, y1: -f32::MAX };

pub(crate) fn rectangle_enclose_point(r: &mut RealRectangle2d, p: RealPoint2d) {
    r.x0 = r.x0.min(p.x);
    r.x1 = r.x1.max(p.x);
    r.y0 = r.y0.min(p.y);
    r.y1 = r.y1.max(p.y);
}

pub(crate) fn rectangle_enclose_rectangle(r: &mut RealRectangle2d, o: &RealRectangle2d) {
    r.x0 = r.x0.min(o.x0);
    r.x1 = r.x1.max(o.x1);
    r.y0 = r.y0.min(o.y0);
    r.y1 = r.y1.max(o.y1);
}

/// `real_rectangle2d_area`: zero for an empty rectangle.
pub(crate) fn rectangle_area(r: &RealRectangle2d) -> f32 {
    if r.x1 < r.x0 || r.y1 < r.y0 { 0.0 } else { (r.x1 - r.x0) * (r.y1 - r.y0) }
}

/// `rectangle_intersects_rectangle2d`: inclusive.
pub(crate) fn rectangles_intersect(a: &RealRectangle2d, b: &RealRectangle2d) -> bool {
    a.x0 <= b.x1 && b.x0 <= a.x1 && a.y0 <= b.y1 && b.y0 <= a.y1
}

pub(crate) fn rectangle_expand(r: &RealRectangle2d, by: f32) -> RealRectangle2d {
    RealRectangle2d { x0: r.x0 - by, x1: r.x1 + by, y0: r.y0 - by, y1: r.y1 + by }
}

pub(crate) fn bounds_of(points: &[RealPoint2d]) -> RealRectangle2d {
    let mut r = NULL_RECTANGLE2D;
    for &p in points {
        rectangle_enclose_point(&mut r, p);
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    fn camera() -> ProjectionBasis {
        // Looking down +x (Halo's forward), +z up, a 90° square frustum.
        ProjectionBasis::new(&VisibilityProjection {
            position: RealPoint3d { x: 0.0, y: 0.0, z: 0.0 },
            forward: RealVector3d { i: 1.0, j: 0.0, k: 0.0 },
            up: RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
            tan_half: [1.0, 1.0],
            z_near: 0.1,
            z_far: Some(100.0),
        })
    }

    #[test]
    fn the_basis_puts_points_ahead_at_negative_z_and_the_right_at_positive_x() {
        let b = camera();
        let ahead = b.to_basis(RealPoint3d { x: 5.0, y: 0.0, z: 0.0 });
        assert!((ahead.z + 5.0).abs() < 1e-6);
        // Halo's +y is left, so the right is −y.
        let right = b.to_basis(RealPoint3d { x: 1.0, y: -1.0, z: 0.0 });
        assert!(right.x > 0.0);
        let up = b.to_basis(RealPoint3d { x: 1.0, y: 0.0, z: 1.0 });
        assert!(up.y > 0.0);
        let back = b.to_world(ahead);
        assert!((back.x - 5.0).abs() < 1e-6);
    }

    #[test]
    fn a_sphere_ahead_is_inside_one_behind_or_beyond_far_is_outside_and_one_on_an_edge_is_partial() {
        let b = camera();
        let v = visibility_volume_build(&b, &b.bounds).unwrap();
        let at = |x: f32, y: f32, z: f32| RealPoint3d { x, y, z };
        assert_eq!(visibility_volume_test_sphere(&v, at(10.0, 0.0, 0.0), 1.0), SphereTest::Inside);
        assert_eq!(visibility_volume_test_sphere(&v, at(-5.0, 0.0, 0.0), 1.0), SphereTest::Outside);
        assert_eq!(visibility_volume_test_sphere(&v, at(150.0, 0.0, 0.0), 1.0), SphereTest::Outside);
        // On the left edge (y = x at 45°): partly inside.
        assert_eq!(visibility_volume_test_sphere(&v, at(10.0, 10.0, 0.0), 1.0), SphereTest::Partial);
        // Beyond the left edge by more than the radius.
        assert_eq!(visibility_volume_test_sphere(&v, at(10.0, 13.0, 0.0), 1.0), SphereTest::Outside);
    }

    #[test]
    fn a_narrowed_volume_rejects_what_the_full_frustum_holds() {
        let b = camera();
        let narrow = RealRectangle2d { x0: 0.5, x1: 1.0, y0: -1.0, y1: 1.0 };
        let v = visibility_volume_build(&b, &narrow).unwrap();
        // Straight ahead is left of the narrowed rectangle.
        assert_eq!(visibility_volume_test_sphere(&v, RealPoint3d { x: 10.0, y: 0.0, z: 0.0 }, 0.5), SphereTest::Outside);
        // To the right (−y) at tangent 0.75: inside.
        assert_eq!(visibility_volume_test_sphere(&v, RealPoint3d { x: 10.0, y: -7.5, z: 0.0 }, 0.5), SphereTest::Inside);
        // An empty rectangle builds no volume.
        assert!(visibility_volume_build(&b, &RealRectangle2d { x0: 1.0, x1: 1.0, y0: 0.0, y1: 1.0 }).is_none());
    }
}
