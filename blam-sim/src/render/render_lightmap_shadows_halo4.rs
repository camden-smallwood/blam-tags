//! Halo 4 and Halo 2 Anniversary object and floating-shadow cameras.

use blam_tags::math::real_math::{cross, dot, unit_above};

use crate::render::rasterizer_performance_throttles::DistanceRange;
use crate::render::render_lightmap_shadows::ShadowBox;
use crate::render::render_objects_static_lighting_halo4::Halo4ObjectLight;
use crate::render::render_view::View;

pub const DEPTH_BIAS: f32 = 1e-4;
pub const SLOPE_BIAS: f32 = 1.414;
pub const MOST_PIXELS: u32 = 512;
pub const VSM: [f32; 3] = [0.002, 1.51, 4.0];
pub const FADE: [f32; 2] = [2.0, -0.5];
/// [`FADE`] of a blob, which fades on both sides of its middle (Sapien
/// 0x140C3AD90).
pub const BLOB_FADE: [f32; 2] = [2.0, -1.0];
pub const DIRECT_FLOOR: f32 = 0.3;
pub const DOWN: [f32; 3] = [0.0, 0.0, -1.0];
pub const SHADOW_APPLY_SHADERS: [u16; 13] = [76, 79, 77, 78, 161, 162, 53, 84, 84, 87, 86, 181, 182];

/// An object's size on the screen as a share of the largest map.
pub fn object_shadow_share(diameter: f32, quality: f32) -> f32 {
    diameter.round() * quality / MOST_PIXELS as f32
}

/// `shadow_generate_variance.fx`'s `ps_gaussian_parameters` for the two blurs
/// of a map whose object has this share ([`object_shadow_share`]) of a surface
/// `surface` texels wide: the weights of the outer, the next and the middle tap
/// across, then where the four taps down are (Sapien 0x140C3BA00). A smaller
/// share narrows both.
pub fn variance_blur(share: f32, surface: u32) -> [[f32; 4]; 2] {
    let narrow = (1.0 - share.min(1.0)) * 10.0;
    let middle = (1.0 - narrow) * 6.0 + narrow * 16.0;
    let side = (16.0 - middle) * 0.5;
    let texel = (1.0 - narrow) / surface.max(1) as f32;
    [[side * 0.2 / 16.0, side * 0.8 / 16.0, middle / 16.0, 0.0], [-1.5 * texel, -0.5 * texel, 0.5 * texel, 1.5 * texel]]
}

/// The game's mode number and active side. The backing surface is rounded
/// separately; in particular, the blob uses 66 of its 72 texels.
pub fn object_shadow_resolution(diameter: f32, quality: f32, blob: bool, bounds_test: bool, cinematic: bool) -> (u8, u32) {
    let resolution = object_shadow_share(diameter, quality);
    let (mode, scale) = if blob {
        (10, 0.13)
    } else if cinematic {
        (3, resolution)
    } else if bounds_test {
        (9, resolution)
    } else if resolution >= 0.9 {
        (8, resolution.min(1.0) * 0.5)
    } else if resolution > 0.4 {
        (7, 0.5)
    } else if resolution > 0.2 {
        (1, resolution)
    } else {
        (0, resolution)
    };
    (mode, ((scale * MOST_PIXELS as f32) as u32).clamp(16, MOST_PIXELS))
}

/// The sun knockout (`submit_visibility_and_render`), using the baked
/// analytic visibility when no sun query ran.
pub fn knockout(light: &Halo4ObjectLight) -> f32 {
    if light.sun.is_none() {
        return 0.0;
    }
    let sample = light.sample.as_ref();
    let visibility = sample.and_then(|sample| sample.sun_visibility)
        .unwrap_or_else(|| sample.map_or(light.vmf, |sample| sample.vmf)[1][3]);
    (visibility / 0.95).clamp(0.0, 1.0)
}

fn light_axes(direction: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let side = if direction[1].abs() >= 0.9 { [-1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let up = unit_above(cross(direction, side), 1e-6).unwrap_or([1.0, 0.0, 0.0]);
    (up, cross(up, direction))
}

/// `object_shadow_visible` (Sapien 0x140C398A0): the common map and apply
/// volume start at the light plane, except for the BSP-forced blob case.
pub fn shadow_box(direction: [f32; 3], center: [f32; 3], across: f32, along: f32, on_blob_bsp: bool) -> (View, ShadowBox) {
    let direction = unit_above(direction, 1e-6).filter(|axis| axis[2] < -1e-4).unwrap_or(DOWN);
    let across = across.max(2e-4);
    let along = along.max(2e-4);
    let (up, left) = light_axes(direction);
    let (start, length) = if on_blob_bsp {
        (0.0, 3.0 * along)
    } else {
        (-along, 1.2 * along * (1.0 + (1.0 + left[2].abs()) / -direction[2]))
    };
    let half = 0.5 * length;
    let bounds = ShadowBox {
        forward: direction,
        left,
        up,
        center: std::array::from_fn(|axis| center[axis] + direction[axis] * (start + half)),
        extents: [half, across, across],
    };
    (bounds.camera(MOST_PIXELS), bounds)
}

pub struct SunCascades {
    pub views: Vec<View>,
    pub splits: Vec<f32>,
    pub direction: [f32; 3],
    pub side: u32,
}

impl SunCascades {
    /// Longitudinal and transverse half lengths of the outer cascade.
    pub fn receiver_extents(&self) -> Option<[f32; 2]> {
        let view = self.views.last()?;
        Some([0.5 / view.projection[2][2], *self.splits.last()?])
    }

    /// The box a cascade's camera sees, for the draws that reach the pixels in
    /// it.
    pub fn box_of(view: &View) -> ShadowBox {
        let along = 0.5 / view.projection[2][2];
        let across = |axis: usize| 1.0 / view.projection[axis][axis];
        let up = [view.view[0][1], view.view[1][1], view.view[2][1]];
        ShadowBox {
            forward: view.forward,
            left: cross(up, view.forward),
            up,
            center: std::array::from_fn(|axis| view.position[axis] + 2.0 * along * view.forward[axis]),
            extents: [along, across(0), across(1)],
        }
    }

    /// The outer cascade's world-to-frustum rows (in world units), then
    /// the longitudinal and transverse half lengths. The receiver blends
    /// into baked sun within one unit of these edges (`vmf.fxh`).
    pub fn receiver_frustum(&self) -> Option<([[f32; 4]; 3], [f32; 2])> {
        let view = self.views.last()?;
        let extents = self.receiver_extents()?;
        let [along, _] = extents;
        let center: [f32; 3] = std::array::from_fn(|axis| view.position[axis] + 2.0 * along * view.forward[axis]);
        let axes = [
            view.forward,
            [view.view[0][0], view.view[1][0], view.view[2][0]],
            [view.view[0][1], view.view[1][1], view.view[2][1]],
        ];
        Some((axes.map(|axis| [axis[0], axis[1], axis[2], -dot(axis, center)]), extents))
    }
}

pub struct SunShadowSettings {
    pub splits: Vec<f32>,
    pub extents: Vec<f32>,
    pub softness: f32,
    pub fade: DistanceRange,
}

pub fn sun_cascades(settings: &SunShadowSettings, view: &View, sun: [f32; 3]) -> Option<SunCascades> {
    sun_cascades_at(settings, view.position, sun, 512)
}

/// The camera BSP can request the 800-texel surface independently of the
/// camera. Snap in the light plane, not in world axes (Sapien 0x140C37660).
pub fn sun_cascades_at(settings: &SunShadowSettings, focus: [f32; 3], sun: [f32; 3], side: u32) -> Option<SunCascades> {
    let direction = unit_above(sun, 1e-6)?;
    let mut views = Vec::new();
    let mut splits = Vec::new();
    for (&extent, &length) in settings.splits.iter().zip(&settings.extents).take(4) {
        if let Some(view) = sun_cascade(focus, direction, extent, length, side) {
            views.push(view);
            splits.push(extent);
        }
    }
    (!views.is_empty()).then_some(SunCascades { views, splits, direction, side })
}

/// Snap to the current map's texel grid (Sapien 0x140C37660).
pub fn sun_cascade(focus: [f32; 3], direction: [f32; 3], extent: f32, length: f32, side: u32) -> Option<View> {
    if !extent.is_finite() || !length.is_finite() || extent <= 0.0 || length <= 0.0 || side == 0 {
        return None;
    }
    let (up, left) = light_axes(direction);
    let texel = 2.0 * extent / side as f32;
    let left_shift = -(dot(focus, left) % texel);
    let up_shift = -(dot(focus, up) % texel);
    let center = std::array::from_fn(|axis| focus[axis] + left_shift * left[axis] + up_shift * up[axis]);
    Some(ShadowBox { forward: direction, left, up, center, extents: [0.5 * length, extent, extent] }.camera(side))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn object_modes_keep_the_active_texels_and_explicit_indices() {
        for (diameter, expected) in [(0.0, (0, 16)), (102.0, (0, 102)), (103.0, (1, 103)), (205.0, (7, 256)), (461.0, (8, 230)), (600.0, (8, 256))] {
            assert_eq!(object_shadow_resolution(diameter, 1.0, false, false, false), expected);
        }
        assert_eq!(object_shadow_resolution(100.0, 2.0, false, false, false), (1, 200));
        assert_eq!(object_shadow_resolution(100.0, 1.0, true, false, false), (10, 66));
        assert_eq!(object_shadow_resolution(100.0, 1.0, false, true, true), (3, 100));
        assert_eq!(SHADOW_APPLY_SHADERS[10], 86);
    }

    #[test]
    fn a_whole_share_blurs_by_the_five_tap_kernel_and_a_smaller_one_less() {
        let close = |found: [f32; 4], expected: [f32; 4]| found.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-6);
        let [across, down] = variance_blur(1.4, 512);
        assert!(close(across, [1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 0.0]), "{across:?}");
        assert!(close(down.map(|offset| offset * 512.0), [-1.5, -0.5, 0.5, 1.5]), "{down:?}");
        let [across, down] = variance_blur(0.9, 512);
        assert!(close(across.map(|weight| weight * 0.1), [0.0, 0.0, 0.1, 0.0]), "{across:?}");
        assert!(close(down, [0.0; 4]), "{down:?}");
        assert!(close([variance_blur(0.95, 512)[0].iter().zip([2.0, 2.0, 1.0, 0.0]).map(|(a, b)| a * b).sum(), 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]));
    }

    #[test]
    fn a_cascades_box_is_what_its_camera_was_made_of() {
        let made = sun_cascade([4.0, -2.0, 1.0], [0.0, 0.6, -0.8], 3.0, 20.0, 512).expect("a cascade");
        let found = SunCascades::box_of(&made);
        assert!((found.extents[0] - 10.0).abs() < 1e-3 && (found.extents[1] - 3.0).abs() < 1e-4 && (found.extents[2] - 3.0).abs() < 1e-4);
        for corner in [[1.0, 1.0, 1.0], [-1.0, 1.0, -1.0], [1.0, -1.0, 1.0]] {
            let clip = made.clip(found.world(corner));
            let expected = [-corner[1], corner[2], 0.5 - 0.5 * corner[0]];
            assert!((0..3).all(|axis| (clip[axis] - expected[axis]).abs() < 1e-3), "{clip:?} for {corner:?}");
        }
    }

    #[test]
    fn only_the_bsp_box_starts_at_the_object_center() {
        let center = [1.0, 2.0, 3.0];
        let (view, bounds) = shadow_box(DOWN, center, 2.0, 1.0, false);
        assert_eq!(bounds.extents, [1.2, 2.0, 2.0]);
        assert!((view.clip([1.0, 2.0, 4.0])[2] - 1.0).abs() < 1e-5);
        assert!(view.clip([1.0, 2.0, 1.6])[2].abs() < 1e-5);
        let lean = [0.0, 0.6, -0.8];
        let (_, leaning) = shadow_box(lean, center, 2.0, 1.0, false);
        assert!((leaning.extents[0] - 1.8).abs() < 1e-5);
        let (_, blob) = shadow_box(DOWN, center, 2.0, 1.0, true);
        assert_eq!(blob.extents, [1.5, 2.0, 2.0]);
        assert_eq!(blob.center, [1.0, 2.0, 1.5]);
    }
}
