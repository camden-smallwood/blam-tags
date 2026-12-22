//! The rules by which Halo CE finishes a shader's maps when it loads one
//! (`shader_postprocess`, sapien 0x5A6780), and which image of a bitmap a
//! material draws.

use blam_tags::bitmap::BitmapHeader;

/// The image a material's permutation picks of a bitmap:
/// `rasterizer_set_texture` wraps it at the bitmap's count.
pub fn halo1_image_index(bitmap: &BitmapHeader, permutation: usize) -> usize {
    permutation % bitmap.images.len().max(1)
}

/// A map's `map u-scale` and `map v-scale` after the load step: a 0 takes the
/// other axis's scale, and both 0 are 1. So for a transparent shader's maps
/// (`shader_transparent_generic_postprocess` 0x5A63F0, chicago's case in
/// 0x5A6780, `shader_transparent_chicago_extended_postprocess` 0x5A6530) and
/// for a `shader_model`'s own pair (`shader_model_postprocess` 0x5A6250). b30's
/// `waves` detail map stores `(0, 18)`, drawn `(18, 18)`; read as `(1, 18)` it
/// smears the surf into streaks.
pub fn map_scale(u: f32, v: f32) -> [f32; 2] {
    let u = if u == 0.0 { v } else { u };
    let v = if v == 0.0 { u } else { v };
    if u == 0.0 && v == 0.0 { [1.0, 1.0] } else { [u, v] }
}

/// A `shader_model`'s `reflection falloff distance` and `reflection cutoff
/// distance` after the load step (0x5A6250): both 0, which is no fade, when
/// the falloff is not below the cutoff or the cutoff is not above 0.
pub fn reflection_distances(falloff: f32, cutoff: f32) -> [f32; 2] {
    if falloff >= cutoff || cutoff <= 0.0 { [0.0, 0.0] } else { [falloff, cutoff] }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 0 takes the other axis's scale, both 0 are 1, and set scales are
    /// kept (the control).
    #[test]
    fn a_zero_map_scale_takes_the_other_axis() {
        assert_eq!(map_scale(0.0, 18.0), [18.0, 18.0], "b30's waves detail map");
        assert_eq!(map_scale(2.0, 0.0), [2.0, 2.0]);
        assert_eq!(map_scale(0.0, 0.0), [1.0, 1.0]);
        assert_eq!(map_scale(3.0, 4.0), [3.0, 4.0], "control: both set");
    }

    /// A falloff at or past the cutoff, or a cutoff of 0 or less, turns the
    /// fade off. Control: a falloff below a positive cutoff is kept.
    #[test]
    fn a_reflection_fade_the_game_drops_is_dropped() {
        assert_eq!(reflection_distances(5.0, 3.0), [0.0, 0.0], "falloff past the cutoff");
        assert_eq!(reflection_distances(3.0, 3.0), [0.0, 0.0], "falloff at the cutoff");
        assert_eq!(reflection_distances(-2.0, -1.0), [0.0, 0.0], "a cutoff below 0");
        assert_eq!(reflection_distances(0.0, 0.0), [0.0, 0.0]);
        assert_eq!(reflection_distances(2.0, 6.0), [2.0, 6.0], "control: a falloff below a positive cutoff");
    }
}
