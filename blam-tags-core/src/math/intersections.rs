//! Where a line meets a triangle or a box, and how a point lies to a segment,
//! a quad or an outline: what picking and gizmos ask on the CPU.
//!
//! Not the engines' code: a query that Sapien answers itself (collision,
//! water, clusters) is ported where it belongs.

use super::real_math::{Aabb, cross, dot, minus};

/// The smallest determinant, or part of a direction, that counts as not
/// parallel.
const PARALLEL: f32 = 1e-12;

/// Where the line `origin + t * direction` meets the triangle, for any `t` and
/// any length of `direction`: `(t, front)`. `front`: whoever looks along the
/// line sees its corners counter-clockwise. `None`: missed, or parallel to it.
/// A ray asks for `t > 0`.
pub fn line_triangle(origin: [f32; 3], direction: [f32; 3], triangle: [[f32; 3]; 3]) -> Option<(f32, bool)> {
    // Möller and Trumbore's.
    let [a, b, c] = triangle;
    let (ab, ac) = (minus(b, a), minus(c, a));
    let p = cross(direction, ac);
    let determinant = dot(ab, p);
    if determinant.abs() <= PARALLEL {
        return None;
    }
    let from_a = minus(origin, a);
    let u = dot(from_a, p) / determinant;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = cross(from_a, ab);
    let v = dot(direction, q) / determinant;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    Some((dot(ac, q) / determinant, determinant > 0.0))
}

/// Where the line `origin + t * direction` enters the box, not before `near`
/// (`near` itself from inside). `None`: missed, or all of the box lies before
/// `near`.
pub fn line_box(origin: [f32; 3], direction: [f32; 3], near: f32, bounds: &Aabb) -> Option<f32> {
    let (mut enter, mut leave) = (near, f32::INFINITY);
    for axis in 0..3 {
        let (low, high) = (bounds.min[axis] - origin[axis], bounds.max[axis] - origin[axis]);
        if direction[axis].abs() < PARALLEL {
            if low > 0.0 || high < 0.0 {
                return None;
            }
            continue;
        }
        let (one, other) = (low / direction[axis], high / direction[axis]);
        enter = enter.max(one.min(other));
        leave = leave.min(one.max(other));
        if enter > leave {
            return None;
        }
    }
    Some(enter)
}

/// How far `point` is from the segment between `a` and `b`.
pub fn point_segment_distance(point: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let along = [b[0] - a[0], b[1] - a[1]];
    let from_a = [point[0] - a[0], point[1] - a[1]];
    let length_squared = along[0] * along[0] + along[1] * along[1];
    let t = if length_squared <= f32::EPSILON {
        0.0
    } else {
        ((from_a[0] * along[0] + from_a[1] * along[1]) / length_squared).clamp(0.0, 1.0)
    };
    (from_a[0] - along[0] * t).hypot(from_a[1] - along[1] * t)
}

/// Whether `point` is in the convex `quad`, of either winding; a point on an
/// edge is.
pub fn point_in_quad(point: [f32; 2], quad: &[[f32; 2]; 4]) -> bool {
    let sides: [f32; 4] = std::array::from_fn(|i| {
        let (a, b) = (quad[i], quad[(i + 1) % 4]);
        (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0])
    });
    sides.iter().all(|side| *side >= 0.0) || sides.iter().all(|side| *side <= 0.0)
}

/// Whether `point` is in the outline, by the even-odd rule; an edge belongs to
/// one of its sides only. Fewer than three points hold none.
pub fn point_in_polygon(point: [f32; 2], polygon: impl IntoIterator<Item = [f32; 2]>) -> bool {
    let [x, y] = point;
    // Whether the edge from `p` to `q` crosses the line to the right of it.
    let crosses = |p: [f32; 2], q: [f32; 2]| {
        (p[1] > y) != (q[1] > y) && x < (q[0] - p[0]) * (y - p[1]) / (q[1] - p[1]) + p[0]
    };
    let mut points = polygon.into_iter();
    let Some(first) = points.next() else {
        return false;
    };
    let (mut last, mut count, mut inside) = (first, 1, false);
    for next in points {
        inside ^= crosses(next, last);
        last = next;
        count += 1;
    }
    inside ^= crosses(first, last);
    count >= 3 && inside
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_meets_a_triangle_from_either_side() {
        let triangle = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let down = [0.0, 0.0, -2.0];
        assert_eq!(line_triangle([0.25, 0.25, 4.0], down, triangle), Some((2.0, true)));
        assert_eq!(line_triangle([0.25, 0.25, -4.0], down, triangle), Some((-2.0, true)), "behind the origin");
        assert_eq!(line_triangle([0.25, 0.25, -4.0], [0.0, 0.0, 2.0], triangle), Some((2.0, false)));
        assert_eq!(line_triangle([0.75, 0.75, 4.0], down, triangle), None);
        assert_eq!(line_triangle([0.25, 0.25, 4.0], [1.0, 0.0, 0.0], triangle), None, "parallel");
    }

    #[test]
    fn a_line_enters_a_box_no_earlier_than_near() {
        let bounds = Aabb { min: [-1.0; 3], max: [1.0; 3] };
        let forward = [1.0, 0.0, 0.0];
        assert_eq!(line_box([-3.0, 0.0, 0.0], forward, 0.0, &bounds), Some(2.0));
        assert_eq!(line_box([0.0; 3], forward, 0.25, &bounds), Some(0.25), "from inside");
        assert_eq!(line_box([3.0, 0.0, 0.0], forward, 0.0, &bounds), None, "behind");
        assert_eq!(line_box([-3.0, 2.0, 0.0], forward, 0.0, &bounds), None);
    }

    #[test]
    fn a_point_lies_to_segments_and_outlines() {
        assert_eq!(point_segment_distance([0.0, 2.0], [-1.0, 0.0], [1.0, 0.0]), 2.0);
        assert_eq!(point_segment_distance([4.0, 4.0], [0.0, 0.0], [1.0, 0.0]), 5.0);
        assert_eq!(point_segment_distance([3.0, 4.0], [0.0, 0.0], [0.0, 0.0]), 5.0);

        let quad = [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]];
        let mut turned = quad;
        turned.reverse();
        for quad in [&quad, &turned] {
            assert!(point_in_quad([1.0, 1.0], quad) && point_in_quad([2.0, 1.0], quad));
            assert!(!point_in_quad([2.5, 1.0], quad));
        }
        // An L: the notch is outside.
        let outline = [[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [1.0, 1.0], [1.0, 2.0], [0.0, 2.0]];
        assert!(point_in_polygon([0.5, 1.5], outline) && !point_in_polygon([1.5, 1.5], outline));
        assert!(!point_in_polygon([0.5, 0.0], outline[..2].iter().copied()));
    }
}
