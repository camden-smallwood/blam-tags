//! Halo CE's sun glow's square and fade (G-CE2): `rasterizer_sun_glow_draw`
//! MCC `0x850360` (`rasterizer_dx9_lights.c`), drawn last by
//! `rasterizer_lens_flares_draw` (MCC `0x839E40`) for each queued flare
//! whose lens flare has `occlusion radius` 50 or the `sun` flag. The host
//! draws the mask, copy, blur and glow passes.

use blam_tags::math::real_math::dot;
use crate::objects::lights_halo1::level_flare::{CeFlareTag, FlareSource};
use crate::render::render_view::{DepthConvention, View};

/// Whether `tag` draws a sun glow (`occlusion radius == 50` or `sun`).
pub fn draws_sun_glow(tag: &CeFlareTag) -> bool {
    tag.occlusion_radius == 50.0 || tag.sun
}

/// The glow's square as `0x850360` works it out for a view.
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

/// The fade of a flare at `to_flare` from the eye (module doc).
pub fn sun_glow_fade(view: &View, to_flare: [f32; 3]) -> f32 {
    let length = dot(to_flare, to_flare).sqrt();
    let direction = if length < 0.0001 { to_flare } else { to_flare.map(|c| c / length) };
    let forward = {
        let f = view.forward;
        let l = dot(f, f).sqrt();
        if l < 0.0001 { f } else { f.map(|c| c / l) }
    };
    let sine = dot(direction, forward).clamp(-1.0, 1.0).acos().sin();
    let reference = |a: f32, divide: bool| {
        let other = if divide { (a.tan() / (4.0 / 3.0)).atan() } else { (a.tan() * (4.0 / 3.0)).atan() };
        (a.sin() * a.sin() + other.sin() * other.sin()).sqrt()
    };
    let p00 = view.projection[0][0].abs().max(1e-6);
    let half_fov = (1.0 / p00).atan();
    let [w, h] = view.size.map(|side| side.max(1) as f32);
    let x = sine * (reference(40f32.to_radians(), true) / reference(half_fov, false)) * ((4.0 / 3.0) / (w / h));
    if x.is_nan() || x > 1.0 {
        return 0.0;
    }
    let cos45 = std::f32::consts::FRAC_PI_4.cos();
    ((x.asin().cos() - cos45) / (1.0 - cos45)).clamp(0.0, 1.0)
}

/// `0x850360`'s square of `source` (its tag `tag`) in `view`; `None` where
/// the game draws none (no size, or the sun point behind the eye).
pub fn sun_glow_square(tag: &CeFlareTag, source: &FlareSource, view: &View) -> Option<SunGlowSquare> {
    let size = tag.occlusion_radius * 1.25;
    if size <= 0.0 {
        return None;
    }
    let (position, forward) = source.at(view.position);
    let sun: [f32; 3] = std::array::from_fn(|k| position[k] + forward[k] * tag.occlusion_radius);
    let c = view.clip(sun);
    if c[3] <= 0.0 {
        return None;
    }
    let [w, h] = view.size.map(|side| side.max(1) as f32);
    let (x, y) = (c[0] / c[3], c[1] / c[3]);
    let cx = ((x + 1.0) * w - 1.0) * 0.5;
    let cy = ((1.0 - y) * h - 1.0) * 0.5;
    let z = c[2] / c[3];
    let depth = if view.depth == DepthConvention::GlFixup { (z + 1.0) * 0.5 } else { z }.min(1.0);
    let hw = view.projection[0][0].abs() * size * 0.5 / c[3] * w;
    let hh = view.projection[1][1].abs() * size * 0.5 / c[3] * h;
    let side = |v: f32| v.clamp(-32767.0, 32767.0).floor();
    let to_flare: [f32; 3] = std::array::from_fn(|k| position[k] - view.position[k]);
    Some(SunGlowSquare { rect: [side(cx - hw), side(cy - hh), side(cx + hw), side(cy + hh)], half: [hw, hh], depth, fade: sun_glow_fade(view, to_flare) })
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
    use crate::render::render_view::{look_along, reversed_infinite_projection};
    use crate::objects::lights_halo1::level_flare::{CeCoronaRotation, CeOcclusionOffset, FlarePlace};

    fn view(forward: [f32; 3]) -> View {
        View {
            position: [0.0; 3],
            view: look_along([0.0; 3], forward, [0.0, 0.0, 1.0]),
            projection: reversed_infinite_projection(1.2, 640.0 / 480.0, 0.05),
            size: [640, 480],
            forward,
            depth: DepthConvention::Direct,
        }
    }

    fn sun_tag() -> CeFlareTag {
        CeFlareTag {
            path: "sun".to_owned(),
            cos_falloff: 1.0,
            cos_cutoff: 0.0,
            occlusion_radius: 50.0,
            occlusion_offset: CeOcclusionOffset::TowardViewer,
            near_fade: 0.0,
            far_fade: 0.0,
            no_occlusion_test: false,
            first_person_only: false,
            sun: false,
            scale_by_marker: false,
            rotation_function: CeCoronaRotation::None,
            rotation_scale: std::f32::consts::TAU,
            corona_scale: [1.0, 1.0],
            reflections: Vec::new(),
            images: Vec::new(),
        }
    }

    fn sky(direction: [f32; 3]) -> FlareSource {
        FlareSource { place: FlarePlace::Sky { direction }, tag: 0, color: [1.0; 4], value: 1.0, scale: 1.0, sky: Some(0) }
    }

    /// A sun straight ahead: its square is centred (the game's half-pixel
    /// rule), `R = 62.5` at `1023.875 − 50` across `R p₀₀ W / w` pixels,
    /// fade 1, depth `near / distance`. The `sun` flag or radius 50 draws a
    /// glow; another radius without the flag does not (the control).
    #[test]
    fn a_sun_ahead_is_centred_at_full_fade() {
        let v = view([1.0, 0.0, 0.0]);
        let tag = sun_tag();
        let square = sun_glow_square(&tag, &sky([1.0, 0.0, 0.0]), &v).expect("in front");
        let distance = 1023.875 - 50.0;
        let p00 = v.projection[0][0].abs();
        let hw = p00 * 62.5 * 0.5 / distance * 640.0;
        assert!((square.half[0] - hw).abs() < 1e-3, "{square:?} vs {hw}");
        let [l, t, r, b] = square.rect;
        assert_eq!([l, r], [(319.5 - hw).floor(), (319.5 + hw).floor()]);
        assert_eq!([t, b], [(239.5 - square.half[1]).floor(), (239.5 + square.half[1]).floor()]);
        assert!((square.fade - 1.0).abs() < 1e-5, "{}", square.fade);
        assert!((square.depth - 0.05 / distance).abs() < 1e-6, "{}", square.depth);
        assert!(draws_sun_glow(&tag));
        let mut small = sun_tag();
        small.occlusion_radius = 0.25;
        assert!(!draws_sun_glow(&small), "radius 0.25 without `sun`");
        small.sun = true;
        assert!(draws_sun_glow(&small));
        // Behind the eye: none.
        assert!(sun_glow_square(&tag, &sky([-1.0, 0.0, 0.0]), &v).is_none());
    }

    /// The fade falls off the view axis and is 0 well before the edge of a
    /// 4:3 view; the quads grow from −1/8 to 71/32 of the half size, their
    /// alpha the fade over `i + 1`, truncated to 8 bits.
    #[test]
    fn the_fade_falls_off_the_axis_and_the_quads_grow() {
        let v = view([1.0, 0.0, 0.0]);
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
