//! The ripple picture of Halo CE's `shader_transparent_water`
//! (`rasterizer_water_build_bumpmap`, MCC Sapien 0x622740).
//!
//! Before the first water of a frame draws, the game draws one picture of 128
//! by 128 pixels out of that water's four ripples, and every water of the
//! frame reads it (0x623200; the flag is cleared at the frame's start,
//! 0x4C0AE0). A level whose sky holds water therefore has the sky's ripples on
//! its rivers too.
//!
//! The picture has up to four levels ([`Halo1WaterShader::ripple_levels`]), and
//! the game draws each of them from the ripple maps themselves (effect 104,
//! `convolution.vsh` and `transparent_water_bumpmap_convolution.psh`): a
//! smaller one is not the larger one shrunk, it is flatter by the shader's
//! `ripple mipmap fade factor`.

use crate::render_methods::halo1_shader::{Halo1Ripple, Halo1WaterShader};

/// Pixels a side of the picture's largest level.
pub const RIPPLE_SIDE: u32 = 128;

/// Stage 0's reflection-only MipLODBias (MCC Sapien 0x624558–0x6245C9).
pub fn reflection_mip_bias(view_height: u32, detail_bias: f32) -> f32 {
    ((view_height.max(1) as f32 / 480.0).log2() - detail_bias).min(3.0)
}

/// What one level of the picture is drawn with.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RippleLevel {
    /// By ripple: how often its map repeats over the picture, and how far it
    /// has moved in u and v (vertex constants 13 to 20).
    pub places: [[f32; 3]; 4],
    /// The alpha of the pixel constants 0, 1 and 2: how far the shader goes from
    /// the first ripple to the second, from the third to the fourth, and from
    /// the first pair to the second. The game puts the share of the *nearer* one
    /// there, so a ripple takes part by its partner's `contribution factor`.
    pub shares: [f32; 3],
    /// How far the level is drawn toward a flat surface, the alpha of the pixel
    /// constant 3.
    pub flatness: f32,
}

impl RippleLevel {
    /// Level `level` of the picture made of `water`'s ripples, `time` seconds
    /// into the level.
    pub fn new(water: &Halo1WaterShader, level: u8, time: f64) -> Self {
        let [c0, c1, c2, c3] = water.ripples.map(|ripple| ripple.contribution);
        Self {
            places: water.ripples.map(|ripple| place(&ripple, time)),
            shares: [share(c0, c1), share(c2, c3), share(c0 + c1, c2 + c3)],
            flatness: match water.ripple_levels {
                0 | 1 => 0.0,
                levels => f32::from(level) / f32::from(levels - 1) * water.ripple_fade,
            },
        }
    }
}

/// `a / (a + b)`. The reader leaves no pair at 0; what a tag can still hold is a
/// pair that cancels out.
fn share(a: f32, b: f32) -> f32 {
    let both = a + b;
    if both == 0.0 { 0.0 } else { a / both }
}

fn place(ripple: &Halo1Ripple, time: f64) -> [f32; 3] {
    let moved = f64::from(ripple.velocity) * time;
    let (sin, cos) = f64::from(ripple.angle).sin_cos();
    // Whole repeats of a wrapped map look the same; without them the fraction
    // stays exact however long the level runs.
    let along = |way: f64, offset: f32| (moved * way + f64::from(offset)).rem_euclid(1.0) as f32;
    [ripple.repeats, along(cos, ripple.offset[0]), along(sin, ripple.offset[1])]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::pass_animation_halo1::CeWaterScroll;
    use crate::render_methods::render_method_forms::{BitmapUse, DefaultImage};

    fn ripple(contribution: f32, velocity: f32) -> Halo1Ripple {
        Halo1Ripple { contribution, angle: 0.0, velocity, offset: [0.25, 0.5], repeats: 3.0, image: 0 }
    }

    fn water(ripples: [Halo1Ripple; 4], ripple_levels: u8) -> Halo1WaterShader {
        Halo1WaterShader {
            alpha_modulates_reflection: false,
            color_modulates_background: false,
            atmospheric_fog: false,
            draw_before_fog: false,
            base_map: BitmapUse::Empty(DefaultImage::White),
            perpendicular: [0.0; 4],
            parallel: [0.0; 4],
            reflection_map: BitmapUse::Empty(DefaultImage::Black),
            scroll: CeWaterScroll { scale: 1.0, angle: 0.0, velocity: 0.0 },
            ripple_maps: BitmapUse::Empty(DefaultImage::FlatNormal),
            ripples,
            ripple_levels,
            ripple_fade: 0.5,
            ripple_detail_bias: 0.0,
            missing: Box::default(),
        }
    }

    /// The last level is flat by the fade factor, the first not at all, and a
    /// picture of one level never is.
    #[test]
    fn smaller_levels_are_flatter() {
        let ripples = [ripple(1.0, 0.0), ripple(3.0, 0.0), ripple(1.0, 0.0), ripple(1.0, 0.0)];
        let four = water(ripples, 4);
        assert_eq!([0, 3].map(|level| RippleLevel::new(&four, level, 0.0).flatness), [0.0, 0.5]);
        assert_eq!(RippleLevel::new(&water(ripples, 1), 0, 0.0).flatness, 0.0);
    }

    #[test]
    fn reflection_bias_uses_view_height_and_only_caps_the_top() {
        assert_eq!(reflection_mip_bias(480, 2.0), -2.0);
        assert_eq!(reflection_mip_bias(960, 0.25), 0.75);
        assert_eq!(reflection_mip_bias(3840, -1.0), 3.0);
    }

    #[test]
    fn the_shares_are_the_nearer_ones() {
        let ripples = [ripple(1.0, 0.0), ripple(3.0, 0.0), ripple(1.0, 0.0), ripple(1.0, 0.0)];
        let level = RippleLevel::new(&water(ripples, 1), 0, 0.0);
        assert_eq!(level.shares, [0.25, 0.5, 4.0 / 6.0]);
    }

    /// A map moves by its speed on top of its offset; what is left of whole
    /// repeats is exact after hours.
    #[test]
    fn a_ripple_moves_along_its_angle() {
        let ripples = [ripple(1.0, 0.5), ripple(1.0, 0.0), ripple(1.0, 0.0), ripple(1.0, 0.0)];
        let water = water(ripples, 1);
        assert_eq!(RippleLevel::new(&water, 0, 0.5).places[0], [3.0, 0.5, 0.5]);
        assert_eq!(RippleLevel::new(&water, 0, 20_000.5).places[0], [3.0, 0.5, 0.5]);
        assert_eq!(RippleLevel::new(&water, 0, 0.5).places[1], [3.0, 0.25, 0.5]);
    }
}
