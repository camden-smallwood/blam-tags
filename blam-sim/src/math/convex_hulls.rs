//! Convex polygons in the plane, clipped the way the first two games clip the
//! quads of their decals to a surface.

use crate::physics::bsp2d::plane2d_distance;
use blam_tags::math::RealPlane2d;

/// `convex_polygon2d_clip_to_plane` (Halo CE MCC `0x7AE9D0`, Halo 2 Sapien
/// `0x737BB0`): keeps the side where `n·p − d >= 0`. `(polygon, edge flags,
/// clipped)`; `None` when the result would pass `maximum` vertices.
///
/// A polygon that reaches no further than `epsilon` over the line is left
/// alone, one that reaches no further than that inside is empty, and a vertex
/// within `epsilon` of the first or the previous one is left out.
pub fn clip_polygon(polygon: &[[f32; 2]], flags: u32, line: &RealPlane2d, epsilon: f32, maximum: usize) -> Option<(Vec<[f32; 2]>, u32, bool)> {
    let mut out: Vec<[f32; 2]> = Vec::with_capacity(maximum);
    let mut out_flags = 0u32;
    let mut push = |point: [f32; 2], flagged: bool| {
        if out.len() == maximum {
            return None;
        }
        let near = |other: &[f32; 2]| (0..2).all(|axis| (point[axis] - other[axis]).abs() < epsilon);
        if !out.first().is_some_and(near) && !out.last().is_some_and(near) {
            out_flags |= u32::from(flagged) << out.len();
            out.push(point);
        }
        Some(())
    };
    let (mut clipped, mut any_in, mut any_out) = (false, false, false);
    let mut previous = *polygon.last()?;
    let mut previous_in = plane2d_distance(line, previous) >= 0.0;
    for (i, &current) in polygon.iter().enumerate() {
        let distance = plane2d_distance(line, current);
        let current_in = distance >= 0.0;
        any_in |= distance > epsilon;
        any_out |= distance < -epsilon;
        if current_in != previous_in {
            clipped = true;
            let back = [previous[0] - current[0], previous[1] - current[1]];
            let along = line.j * back[1] + line.i * back[0];
            let t = if along == 0.0 { 0.0 } else { (-(distance / along)).clamp(0.0, 1.0) };
            push([current[0] + back[0] * t, current[1] + back[1] * t], true)?;
        }
        if current_in {
            push(current, flags & (1 << i) != 0)?;
        }
        previous = current;
        previous_in = current_in;
    }
    Some(if !any_in {
        (Vec::new(), 0, clipped)
    } else if !any_out {
        (polygon.to_vec(), flags, clipped)
    } else if out.len() >= 3 {
        (out, out_flags, clipped)
    } else {
        (Vec::new(), 0, clipped)
    })
}

/// An edge shorter than this clips nothing (`0x7370D0`).
const SHORTEST_EDGE: f32 = 1e-4;

/// What of `polygon` lies in the counterclockwise `hull` (Halo 2 Sapien
/// `0x7370D0`). Empty when nothing does, or when it would pass `maximum`
/// vertices.
pub fn clip_polygon_to_hull(polygon: &[[f32; 2]], hull: &[[f32; 2]], epsilon: f32, maximum: usize) -> Vec<[f32; 2]> {
    let mut out = polygon.to_vec();
    let Some(&last) = hull.last() else { return Vec::new() };
    let mut from = last;
    for &to in hull {
        let inward = [from[1] - to[1], to[0] - from[0]];
        from = to;
        let length = (inward[0] * inward[0] + inward[1] * inward[1]).sqrt();
        if length < SHORTEST_EDGE {
            continue;
        }
        let [i, j] = inward.map(|c| c / length);
        let line = RealPlane2d { i, j, d: i * to[0] + j * to[1] };
        match clip_polygon(&out, 0, &line, epsilon, maximum) {
            Some((clipped, ..)) if !clipped.is_empty() => out = clipped,
            Some(_) | None => return Vec::new(),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const SQUARE: [[f32; 2]; 4] = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];

    /// Keeps `x <= most`.
    fn at_most(most: f32) -> RealPlane2d {
        RealPlane2d { i: -1.0, j: 0.0, d: -most }
    }

    #[test]
    fn a_square_is_cut_at_a_line() {
        let (out, flags, clipped) = clip_polygon(&SQUARE, 0, &at_most(0.5), 0.0, 12).unwrap();
        assert!(clipped);
        assert_eq!(out.len(), 4);
        assert_eq!(out.iter().filter(|p| p[0] == 0.5).count(), 2);
        assert_eq!(flags.count_ones(), 2);
        assert!(clip_polygon(&SQUARE, 0, &at_most(-5.0), 0.0, 12).unwrap().0.is_empty());
        assert!(clip_polygon(&SQUARE, 0, &at_most(0.5), 0.0, 3).is_none(), "a fourth vertex past the maximum");
    }

    #[test]
    fn within_epsilon_of_the_line_nothing_is_cut_or_kept() {
        assert_eq!(clip_polygon(&SQUARE, 0, &at_most(0.9995), 0.001, 7).unwrap().0, SQUARE);
        assert_ne!(clip_polygon(&SQUARE, 0, &at_most(0.9995), 0.0, 7).unwrap().0, SQUARE);
        assert!(clip_polygon(&SQUARE, 0, &at_most(-0.9995), 0.001, 7).unwrap().0.is_empty());
    }

    #[test]
    fn a_vertex_beside_another_is_left_out() {
        // The line passes 0.0005 from the corner (1, 1), so the crossing
        // stands beside it.
        let half = std::f32::consts::FRAC_1_SQRT_2;
        let line = RealPlane2d { i: half, j: -half, d: -0.0005 * half };
        assert_eq!(clip_polygon(&SQUARE, 0, &line, 0.0, 7).unwrap().0.len(), 5);
        assert_eq!(clip_polygon(&SQUARE, 0, &line, 0.001, 7).unwrap().0.len(), 3);
    }

    #[test]
    fn a_hull_keeps_what_lies_in_it() {
        let inside = [[-3.0, -3.0], [9.0, -3.0], [-3.0, 9.0]];
        assert_eq!(clip_polygon_to_hull(&SQUARE, &inside, 0.001, 7), SQUARE);
        let corner = clip_polygon_to_hull(&SQUARE, &[[0.0, 0.0], [5.0, 0.0], [0.0, 5.0]], 0.001, 7);
        assert_eq!(corner.len(), 4);
        assert!(corner.iter().all(|p| p.iter().all(|c| (0.0..=1.0).contains(c))));
        assert!(clip_polygon_to_hull(&SQUARE, &[[3.0, 3.0], [5.0, 3.0], [3.0, 5.0]], 0.001, 7).is_empty());
    }
}
