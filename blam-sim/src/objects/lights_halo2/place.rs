//! Where a Halo 2 light reaches: the rows a frustum's gel pass reads, the
//! sphere a view looks for a light with, and the one it fades out by.

use crate::objects::lights_halo2::light::{H2Frustum, H2GelRows};
use blam_tags::math::real_math::{BoundingSphere, cross, distance, distance_squared, length, plus, plus_scaled, scaled};

/// `sub_946960`'s divisor for the near plane's edge, `dword_EB9D38`.
const NEAR_EDGE_DIVISOR: f32 = 40.0;

/// What `sub_946960` leaves between the apex and the near plane's edge.
const NEAR_EDGE_BIAS: f32 = 0.0078125;

/// How far from the size sphere each distance setting starts to fade it
/// (MCC Sapien `0xE18BC4` and `0xE18BD8`).
pub(super) const ILLUMINATION_FADE_BEGINS: [f32; 5] = [20.0, 15.0, 10.0, 5.0, 0.0];
pub(super) const SHADOW_FADE_BEGINS: [f32; 5] = [15.0, 10.0, 7.0, 3.0, 0.0];
/// The width of each fade (MCC Sapien `0x9F94D0`).
pub(super) const ILLUMINATION_FADE_LENGTH: f32 = 10.0;
pub(super) const SHADOW_FADE_LENGTH: f32 = 5.0;

impl H2Frustum {
    /// Its width and height `along` its way from the near plane (MCC Sapien
    /// `0x9F5EC0`).
    fn size_at(&self, along: f32) -> [f32; 2] {
        let width = self.near_width + 2.0 * self.half_view.tan() * along;
        [width, width * self.stretch]
    }

    /// `sub_8E84F0` and `sub_946960` at `size`, for a light at `position`.
    /// `falloff geometry` directional; gel animation rests at no offset.
    /// None with no distance between falloff and cutoff, which the rows
    /// divide by: the light reaches nothing then.
    pub fn rows(&self, position: [f32; 3], forward: [f32; 3], up: [f32; 3], size: f32) -> Option<H2GelRows> {
        let tan_x = self.half_view.tan();
        let tan_y = tan_x * self.stretch;
        let (falloff, cutoff) = (self.falloff * size, self.cutoff * size);
        if !((cutoff > falloff) && cutoff > 1e-4 && tan_x > 0.0 && tan_y > 0.0) {
            return None;
        }
        let behind = self.near_width / tan_x * 0.5;
        let apex = plus_scaled(position, forward, -behind);
        let left = cross(forward, up);
        let scale = -1.0 / (cutoff - falloff);
        let across = |axis: usize| (forward[axis] - left[axis] / tan_x) * scale * 0.5;
        let along = |axis: usize| (forward[axis] + up[axis] / tan_y) * scale * 0.5;
        let reach = forward.map(|axis| axis * scale);
        let edge = (cutoff - falloff) * 0.5 / NEAR_EDGE_DIVISOR;
        Some(H2GelRows {
            apex,
            rows: [
                [across(0), across(1), across(2), 0.0],
                [along(0), along(1), along(2), 0.0],
                [reach[0], reach[1], reach[2], (behind + falloff) * scale],
                [reach[0] * edge, reach[1] * edge, reach[2] * edge, edge * scale * (behind + NEAR_EDGE_BIAS) + 0.5],
            ],
        })
    }

    /// How far the corners of its far end are from the light (MCC Sapien
    /// `0x9F8120`).
    pub(super) fn farthest(&self) -> f32 {
        let [width, height] = self.size_at(self.cutoff);
        length([self.cutoff, width * 0.5, height * 0.5])
    }

    /// The sphere round its eight corners, for a light at `position`.
    pub(super) fn sphere(&self, position: [f32; 3], forward: [f32; 3], up: [f32; 3], size: f32) -> BoundingSphere {
        let right = cross(forward, up);
        let end = |along: f32| {
            let [width, height] = self.size_at(along);
            let middle = plus_scaled(position, forward, along);
            [(-0.5, -0.5), (0.5, -0.5), (-0.5, 0.5), (0.5, 0.5)].map(|(x, y)| plus_scaled(plus_scaled(middle, right, x * width), up, y * height))
        };
        // MCC 0x9F3A30 scales the distances but leaves the near width alone.
        let ([a, b, c, d], [e, f, g, h]) = (end(0.0), end(self.cutoff * size));
        sphere_round(&[a, b, c, d, e, f, g, h])
    }
}

/// The sphere round `points` (MCC Sapien `0xB5EC00`): its center halfway
/// between the two farthest apart, out to the point farthest from there.
fn sphere_round(points: &[[f32; 3]; 8]) -> BoundingSphere {
    let mut ends = (points[0], points[0]);
    for (index, &a) in points.iter().enumerate() {
        for &b in &points[index + 1..] {
            if distance_squared(a, b) > distance_squared(ends.0, ends.1) {
                ends = (a, b);
            }
        }
    }
    let center = scaled(plus(ends.0, ends.1), 0.5);
    BoundingSphere { center, radius: points.iter().map(|&point| distance(point, center)).fold(0.0, f32::max) }
}

/// How far past its sphere a light of this `illumination fade` begins to fade
/// out (MCC Sapien `0xE18BC4`).
pub(super) fn fade_begins(option: &str, [very_far, far, medium, close, very_close]: [f32; 5]) -> f32 {
    match option {
        "fade far" => far,
        "fade medium" => medium,
        "fade close" => close,
        "fade very close" => very_close,
        // `fade very far`.
        _ => very_far,
    }
}

/// How much is left at its distance from `eye` of a light that shines in
/// `sphere` and begins to fade `begins` past it (MCC Sapien `0x9F94D0`).
pub(super) fn left_at(sphere: &BoundingSphere, begins: f32, length: f32, eye: [f32; 3]) -> f32 {
    let past = distance(sphere.center, eye) - sphere.radius - begins;
    1.0 - (past / length).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::math::real_math::{dot, minus};

    const FORWARD: [f32; 3] = [1.0, 0.0, 0.0];
    const UP: [f32; 3] = [0.0, 0.0, 1.0];

    fn frustum() -> H2Frustum {
        H2Frustum { near_width: 0.6, stretch: 0.8, half_view: 65f32.to_radians() * 0.5, falloff: 3.0, cutoff: 6.0, gel: None }
    }

    /// What `lightaccum_frustum_no_specular_gel` gives a point: gel u, v,
    /// falloff and near plane colors, before they clamp.
    fn gel_at(rows: &H2GelRows, point: [f32; 3]) -> [f32; 4] {
        let to_light = minus(rows.apex, point);
        let [u, v, falloff, near] = rows.rows.map(|[x, y, z, w]| (dot(to_light, [x, y, z]), w));
        [(u.0 + u.1) / falloff.0, (v.0 + v.1) / falloff.0, falloff.0 + falloff.1, near.0 + near.1]
    }

    #[test]
    fn a_frustum_projects_its_gel_from_a_point_behind_the_near_plane() {
        let frustum = frustum();
        let rows = frustum.rows([2.0, 0.0, 0.0], FORWARD, UP, 1.0).expect("it reaches");
        let behind = 0.3 / frustum.half_view.tan();
        assert!((rows.apex[0] - (2.0 - behind)).abs() < 1e-5);
        let ahead = |distance: f32| [2.0 - behind + distance, 0.0, 0.0];
        // The axis lands in the middle of the gel, at every distance.
        for distance in [1.0, 4.0] {
            let [u, v, ..] = gel_at(&rows, ahead(distance));
            assert!((u - 0.5).abs() < 1e-5 && (v - 0.5).abs() < 1e-5);
        }
        // The frustum's edges land on the gel's. `sub_8E84F0` crosses forward
        // into up, so u climbs toward +Y on a +X, +Z light.
        let tan_x = frustum.half_view.tan();
        let left = [2.0 - behind + 4.0, 4.0 * tan_x, 0.0];
        let right = [2.0 - behind + 4.0, -4.0 * tan_x, 0.0];
        assert!((gel_at(&rows, left)[0] - 1.0).abs() < 1e-4);
        assert!(gel_at(&rows, right)[0].abs() < 1e-4);
        let top = [2.0 - behind + 4.0, 0.0, 4.0 * tan_x * frustum.stretch];
        assert!((gel_at(&rows, top)[1] - 1.0).abs() < 1e-4);
        // Full up to the falloff distance, dark from the far end.
        assert!(gel_at(&rows, ahead(behind + 3.0))[2].abs() < 1e-4);
        assert!((gel_at(&rows, ahead(behind + 6.0))[2] - 1.0).abs() < 1e-4);
        // The near edge takes a surface past it and leaves one behind it.
        assert!(gel_at(&rows, ahead(behind + 0.1))[3] > 0.5);
        assert!(gel_at(&rows, ahead(behind - 0.1))[3] < 0.5);
    }

    /// Falloff and cutoff at one distance (both left at 0, say) leave nothing to
    /// divide by: the light is out, rather than infinite rows reaching the pass.
    #[test]
    fn a_frustum_with_no_falloff_span_lights_nothing() {
        let frustum = frustum();
        assert!(frustum.rows([0.0; 3], FORWARD, UP, 0.0).is_none());
        let short = H2Frustum { cutoff: frustum.falloff, ..frustum };
        assert!(short.rows([0.0; 3], FORWARD, UP, 1.0).is_none());
    }

    /// A light is gone 10 past where its fade begins, a frustum measured from
    /// the sphere round its corners: here about the middle of its far end.
    #[test]
    fn a_light_fades_out_past_its_sphere() {
        let beam = H2Frustum { near_width: 0.0, stretch: 1.0, half_view: std::f32::consts::FRAC_PI_4, falloff: 1.0, cutoff: 3.0, gel: None };
        assert!((beam.farthest() - 27.0f32.sqrt()).abs() < 1e-4);
        let round = beam.sphere([0.0; 3], FORWARD, UP, 1.0);
        let ball = BoundingSphere { center: [0.0; 3], radius: 4.0 };
        for (sphere, begins, gone) in [(ball, fade_begins("fade close", ILLUMINATION_FADE_BEGINS), 4.0 + 5.0 + 10.0), (round, fade_begins("fade very close", ILLUMINATION_FADE_BEGINS), 3.0 + 18.0f32.sqrt() + 10.0)] {
            let left = |x: f32| left_at(&sphere, begins, ILLUMINATION_FADE_LENGTH, [x, 0.0, 0.0]);
            assert_eq!(left(gone + 0.1), 0.0);
            assert_eq!(left(gone - 10.1), 1.0);
            assert!((left(gone - 2.5) - 0.25).abs() < 1e-4, "{sphere:?}");
        }
        assert_eq!(fade_begins("", ILLUMINATION_FADE_BEGINS), 20.0);
        assert_eq!(fade_begins("fade medium", SHADOW_FADE_BEGINS), 7.0);
    }

    #[test]
    fn a_shortened_pyramid_fades_from_its_shortened_footprint() {
        let beam = H2Frustum { near_width: 0.0, stretch: 1.0, half_view: std::f32::consts::FRAC_PI_4, falloff: 1.0, cutoff: 4.0, gel: None };
        let full = beam.sphere([0.0; 3], FORWARD, UP, 1.0);
        let half = beam.sphere([0.0; 3], FORWARD, UP, 0.5);
        assert_eq!(full.center, [4.0, 0.0, 0.0]);
        assert_eq!(half.center, [2.0, 0.0, 0.0]);
        assert!((half.radius * 2.0 - full.radius).abs() < 1e-5);
    }
}
