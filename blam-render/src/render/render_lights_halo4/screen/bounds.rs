//! Screen bounds for explicit shaders 187 and 204. A pixel is shaded from
//! `h = M * (pixel.x, pixel.y, depth, 1)` and has zero radial falloff once
//! `length(h.xyz / h.w)` reaches the cutoff. Keep the quad and its original
//! pixel coordinates; bound only rasterization.

use blam_tags::math::matrix_math::{Rows, rows4_inverse};

/// `None` keeps full coverage. Use the uploaded matrix, including its
/// rounding and row orientation. A forward projection of the authored
/// position alone can disagree at large map coordinates.
pub(super) fn project(matrix: Rows<4>, radius: f32, size: [u32; 2]) -> Option<[u32; 4]> {
    if !radius.is_finite() || radius <= 0.0 || size.contains(&0) { return None; }
    let inv = rows4_inverse(&matrix)?.map(|row| row.map(f64::from));
    let m = matrix.map(|row| row.map(f64::from));
    let limits = [f64::from(size[0]), f64::from(size[1]), 1.0, 1.0];
    let r = f64::from(radius) * 1.001 + 1e-4;
    // Bound the error in h's four float dot products, including unfused
    // multiply-adds. Account separately for the inverse's residual, rather
    // than assuming the two single-precision matrices cancel exactly.
    let error = m.map(|row| {
        row.iter().zip(limits).map(|(a, b)| a.abs() * b).sum::<f64>() * 32.0 * f64::from(f32::EPSILON)
    });
    let residual = |i: usize| {
        let row = inv[i];
        let residual = (0..4).map(|j| {
            let p = (0..4).map(|k| row[k] * m[k][j]).sum::<f64>();
            (p - f64::from(i == j)).abs() * limits[j]
        }).sum::<f64>();
        residual + row.iter().zip(error).map(|(a, e)| a.abs() * e).sum::<f64>()
    };
    // For contributing pixels w must be positive. The last row maps h
    // back to 1, giving a lower bound on w even for lights crossing the
    // eye plane. Use full coverage if the depth convention or conditioning
    // doesn't support that argument.
    if !m[3].iter().all(|&v| v >= 0.0) { return None; }
    let length = |row: [f64; 4]| (row[0] * row[0] + row[1] * row[1] + row[2] * row[2]).sqrt();
    let pad = residual(3);
    let far = inv[3][3] + r * length(inv[3]);
    if !far.is_finite() || !pad.is_finite() || pad >= 0.25 { return None; }
    if far <= 0.0 { return Some([0; 4]); }
    let inv_min_w = far / (1.0 - pad);
    let axis = |i| {
        let err = residual(i);
        if !err.is_finite() { return None; }
        // The sign of pixel[i] - q is the sign of (row_i - q*row_w)
        // dotted with the light-relative point, within the residual. Find
        // two separating pixel planes. Only move a bound when the *whole*
        // sphere is on the retained side, then leave a one-pixel guard.
        let side = |q: u32| {
            let q = f64::from(q);
            let plane = std::array::from_fn(|j| inv[i][j] - q * inv[3][j]);
            let tolerance = r * length(plane) + (err + q * pad) * inv_min_w;
            (plane[3] > tolerance, plane[3] < -tolerance)
        };
        let limit = size[i];
        if side(0).1 || side(limit).0 { return Some((0, 0)); }
        let mut start = 0;
        let mut end = limit;
        let mut step = limit.next_power_of_two() / 2;
        while step > 0 {
            if start + step < end && side(start + step).0 { start += step; }
            if start + step < end && side(end - step).1 { end -= step; }
            step /= 2;
        }
        let start = start.saturating_sub(1);
        let end = (end + 1).min(limit);
        Some((start, end.saturating_sub(start)))
    };
    let (x, w) = axis(0)?;
    let (y, h) = axis(1)?;
    Some([x, y, w, h])
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::camera::flying_camera::FlyingCamera;

    #[test]
    fn projected_bounds_contains_every_reconstructed_lit_pixel() {
        for size in [[91, 65], [40, 100]] {
            let view = FlyingCamera { fov_y: 1.0, ..Default::default() }.view(size);
            for turned in [true, false] {
                for origin in [[8.0, 0.0, 2.0], [18.0, 4.0, -1.0], [22.0, -4.0, 3.0]] {
                    let m = super::super::pixel_to_relative_world(&view.view_projection(), size, origin, turned).unwrap();
                    let [x, y, w, h] = project(m, 1.0, size).expect("bounded");
                    assert!(w * h < size[0] * size[1]);
                    let mut lit = 0;
                    for i in 0..size[0] {
                        for j in 0..size[1] {
                            for distance in [origin[0] - 0.5, origin[0], origin[0] + 0.5] {
                                let z = view.projection[3][2] / distance - view.projection[2][2];
                                let a = m.map(|r| r[0] * (i as f32 + 0.5) + r[1] * (j as f32 + 0.5) + r[2] * z + r[3]);
                                if a[..3].iter().map(|&v| (v / a[3]).powi(2)).sum::<f32>() < 1.0 {
                                    assert!(i >= x && i < x + w && j >= y && j < y + h);
                                    lit += 1;
                                }
                            }
                        }
                    }
                    assert!(lit > 0);
                }
            }
        }
    }

    #[test]
    fn invalid_transforms_keep_the_full_screen_and_behind_eye_lights_are_empty() {
        let size = [2460, 1568];
        let view = FlyingCamera { fov_y: 1.0, ..Default::default() }.view(size);
        assert!(project([[0.0; 4]; 4], 5.0, size).is_none());
        for origin in [[-50., 0., 0.], [5., 300., 2.], [0.2, 40., 1.]] {
            let matrix = super::super::wgpu_pixel_to_relative_world(&view.view_projection(), size, origin).unwrap();
            assert!(project(matrix, 3.0, size).is_some_and(|[_, _, w, h]| w == 0 || h == 0));
            assert!(project(matrix, f32::NAN, size).is_none());
        }
    }
}
