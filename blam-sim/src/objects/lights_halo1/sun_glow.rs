//! Halo CE's sun glow's square and fade: `rasterizer_sun_glow_draw` MCC
//! 0x850360 (`rasterizer_dx9_lights.c`), drawn last by
//! `rasterizer_lens_flares_draw` (MCC 0x839E40) for each submitted flare whose
//! tag is a sun's. The renderer draws the mask, copy, blur and glow passes.

use blam_tags::math::real_math::{dot, minus, plus, scaled, unit_unless_tiny};

use crate::camera::camera_rules::CameraRules;
use crate::effects::lens_flares::{FlareCamera, FlareInput, LensFlareDefinition, OcclusionSize};
use crate::render::render_view::View;

/// Whether a flare draws a sun glow: its `sun` flag, or an `occlusion radius`
/// of 50.
pub fn draws_sun_glow(flare: &LensFlareDefinition) -> bool {
    flare.flags.sun
}

/// The glow's square as 0x850360 works it out for a view.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SunGlowSquare {
    /// `(left, top, right, bottom)` in the game's pixels (y down), floored.
    pub rect: [f32; 4],
    /// Half its width and height in pixels, unfloored (the draw grows the
    /// quads by them).
    pub half: [f32; 2],
    /// Its depth, wgpu's `0..1` reversed.
    pub depth: f32,
    /// [`sun_glow_fade`].
    pub fade: f32,
}

/// The fade of a flare at `to_flare` from the eye. The view counts by the
/// observer's half field of view up, whatever the picture's shape: the render
/// camera's over 0.785 (Sapien 0x756D63).
pub fn sun_glow_fade(view: &View, to_flare: [f32; 3]) -> f32 {
    let sine = dot(unit_unless_tiny(to_flare), unit_unless_tiny(view.forward)).clamp(-1.0, 1.0).acos().sin();
    let reference = |a: f32, divide: bool| {
        let other = if divide { (a.tan() / (4.0 / 3.0)).atan() } else { (a.tan() * (4.0 / 3.0)).atan() };
        (a.sin() * a.sin() + other.sin() * other.sin()).sqrt()
    };
    let camera = FlareCamera::of(view);
    let half_up = (1.0 / camera.focal[1].max(1e-6)).atan() / CameraRules::HALO1.render_factor;
    let [w, h] = camera.size;
    let x = sine * (reference(40f32.to_radians(), true) / reference(half_up, false)) * ((4.0 / 3.0) / (w / h));
    if x.is_nan() || x > 1.0 {
        return 0.0;
    }
    let cos45 = std::f32::consts::FRAC_PI_4.cos();
    ((x.asin().cos() - cos45) / (1.0 - cos45)).clamp(0.0, 1.0)
}

/// 0x850360's square of `flare` at `input` in `view`; `None` where the game
/// draws none (no size, or the sun's point behind the eye).
pub fn sun_glow_square(flare: &LensFlareDefinition, input: &FlareInput, view: &View) -> Option<SunGlowSquare> {
    let radius = match flare.occlusion.size {
        OcclusionSize::Radius(radius) => radius,
        OcclusionSize::Reflection(_) => return None,
    };
    let size = radius * 1.25;
    if size <= 0.0 {
        return None;
    }
    let camera = FlareCamera::of(view);
    let sun = plus(input.position, scaled(input.forward, radius));
    let ([x, y], clip_w) = camera.on_screen(sun)?;
    let [w, h] = camera.size;
    let cx = ((x + 1.0) * w - 1.0) * 0.5;
    let cy = ((1.0 - y) * h - 1.0) * 0.5;
    let depth = (view.clip(sun)[2] / clip_w).min(1.0);
    let hw = camera.focal[0] * size * 0.5 / clip_w * w;
    let hh = camera.focal[1] * size * 0.5 / clip_w * h;
    let side = |v: f32| v.clamp(-32767.0, 32767.0).floor();
    Some(SunGlowSquare {
        rect: [side(cx - hw), side(cy - hh), side(cx + hw), side(cy + hh)],
        half: [hw, hh],
        depth,
        fade: sun_glow_fade(view, minus(input.position, view.position)),
    })
}

/// Quad `i` of the draw: the square grown by `((i/16 × 80) − 4)/32` of its
/// half size on each side, and its vertex alpha.
pub fn sun_glow_quad(square: &SunGlowSquare, i: u32) -> ([f32; 4], f32) {
    let grow = ((i as f32 * 0.0625 * 80.0) - 4.0) * 0.03125;
    let [l, t, r, b] = square.rect;
    let [hw, hh] = square.half;
    let alpha = ((square.fade / (i as f32 + 1.0)) * 255.0).trunc().clamp(0.0, 255.0) / 255.0;
    ([l - hw * grow, t - hh * grow, r + hw * grow, b + hh * grow], alpha)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effects::lens_flares::{FlareRules, view_ahead};

    fn sun() -> LensFlareDefinition {
        let mut sun = LensFlareDefinition::bare(&FlareRules::HALO1, Vec::new());
        sun.occlusion.size = OcclusionSize::Radius(50.0);
        sun.postprocess();
        sun
    }

    /// The flare of a sky's light, 1023.875 out along `direction` and facing
    /// the eye.
    fn sky(direction: [f32; 3]) -> FlareInput {
        FlareInput {
            position: scaled(direction, 1023.875),
            forward: direction.map(|axis| -axis),
            up: [0.0, 0.0, 1.0],
            color: [1.0; 3],
            scale: 1.0,
            age: 0.0,
            light_scale: 1.0,
        }
    }

    /// A sun straight ahead: its square is centered (the game's half-pixel
    /// rule), `R = 62.5` at `1023.875 − 50` across `R p₀₀ W / w` pixels,
    /// fade 1, depth `near / distance`. The `sun` flag or radius 50 draws a
    /// glow; another radius without the flag does not (the control).
    #[test]
    fn a_sun_ahead_is_centered_at_full_fade() {
        let v = view_ahead();
        let square = sun_glow_square(&sun(), &sky([1.0, 0.0, 0.0]), &v).expect("in front");
        let distance = 1023.875 - 50.0;
        let p00 = v.projection[0][0].abs();
        let hw = p00 * 62.5 * 0.5 / distance * 640.0;
        assert!((square.half[0] - hw).abs() < 1e-3, "{square:?} vs {hw}");
        let [l, t, r, b] = square.rect;
        assert_eq!([l, r], [(319.5 - hw).floor(), (319.5 + hw).floor()]);
        assert_eq!([t, b], [(239.5 - square.half[1]).floor(), (239.5 + square.half[1]).floor()]);
        assert!((square.fade - 1.0).abs() < 1e-5, "{}", square.fade);
        assert!((square.depth - 0.05 / distance).abs() < 1e-6, "{}", square.depth);
        assert!(draws_sun_glow(&sun()), "its radius is 50");
        let small = LensFlareDefinition::bare(&FlareRules::HALO1, Vec::new());
        assert!(!draws_sun_glow(&small), "a radius of 1 without `sun`");
        assert!(sun_glow_square(&sun(), &sky([-1.0, 0.0, 0.0]), &v).is_none(), "behind the eye");
    }

    /// The usual camera's sun 30 degrees to the side, 4:3 and 16:9.
    #[test]
    fn the_fade_goes_by_the_height_of_the_view() {
        let camera = crate::camera::flying_camera::FlyingCamera {
            position: blam_tags::math::RealPoint3d { x: 0.0, y: 0.0, z: 0.0 },
            yaw: 0.0,
            pitch: 0.0,
            field_of_view: 70.0,
            speed: 1.0,
        };
        let to_sun = [30f32.to_radians().cos(), 30f32.to_radians().sin(), 0.0];
        for (size, expected) in [([960, 720], 0.402), ([1280, 720], 0.678)] {
            let fade = sun_glow_fade(&camera.view(&CameraRules::HALO1, size), to_sun);
            assert!((fade - expected).abs() < 1e-3, "{size:?}: {fade}");
        }
    }

    /// The fade falls off the view axis and is 0 well before the edge of a
    /// 4:3 view; the quads grow from −1/8 to 71/32 of the half size, their
    /// alpha the fade over `i + 1`, truncated to 8 bits.
    #[test]
    fn the_fade_falls_off_the_axis_and_the_quads_grow() {
        let v = view_ahead();
        let angle = |degrees: f32| sun_glow_fade(&v, [degrees.to_radians().cos(), degrees.to_radians().sin(), 0.0]);
        assert!((angle(0.0) - 1.0).abs() < 1e-5);
        let (a, b, c) = (angle(10.0), angle(20.0), angle(70.0));
        assert!(a > b && b >= c, "{a} {b} {c}");
        assert!(a < 1.0 && c == 0.0, "{a} {c}");
        let square = SunGlowSquare { rect: [100.0, 50.0, 140.0, 90.0], half: [20.0, 20.0], depth: 0.0, fade: 1.0 };
        let (first, alpha0) = sun_glow_quad(&square, 0);
        assert_eq!(first, [102.5, 52.5, 137.5, 87.5]);
        assert_eq!(alpha0, 1.0);
        let (last, alpha15) = sun_glow_quad(&square, 15);
        assert!((last[0] - (100.0 - 20.0 * 71.0 / 32.0)).abs() < 1e-4);
        assert_eq!(alpha15, (255.0f32 / 16.0).trunc() / 255.0);
    }
}
