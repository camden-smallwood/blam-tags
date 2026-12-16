//! Ares `gpu_particle/common_gpu`: the packings every Halo 4 effect's state
//! buffer shares (particles, tracers, light volumes), as HLSL's `f32tof16`,
//! `PackUShort2N`, `PackDec3N` and `PackARGB8` write them.

use blam_tags::math::floating_point_tools::f32_to_half;

pub fn pack_half2(x: f32, y: f32) -> u32 {
    u32::from(f32_to_half(x)) | (u32::from(f32_to_half(y)) << 16)
}

pub fn pack_ushort2n(x: f32, y: f32) -> u32 {
    let unit = |value: f32| (value.clamp(0.0, 1.0) * 65535.0) as u32;
    unit(x) | (unit(y) << 16)
}

pub fn pack_argb8([r, g, b, a]: [f32; 4]) -> u32 {
    let byte = |value: f32| (value.clamp(0.0, 1.0) * 255.0) as u32;
    byte(b) | (byte(g) << 8) | (byte(r) << 16) | (byte(a) << 24)
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::math::unit_vector_quantization::pack_dec3n;

    #[test]
    fn halves_round_to_nearest_even_and_keep_their_extremes() {
        assert_eq!(f32_to_half(1.0), 0x3C00);
        assert_eq!(f32_to_half(0.5), 0x3800);
        assert_eq!(f32_to_half(-2.0), 0xC000);
        assert_eq!(f32_to_half(65504.0), 0x7BFF);
        assert_eq!(f32_to_half(1e6), 0x7C00, "past the largest half is infinite");
        assert_eq!(f32_to_half(0.0), 0);
        // 1 + 2^-11 lies halfway between 1 and the next half: even wins.
        assert_eq!(f32_to_half(1.0 + 2f32.powi(-11)), 0x3C00);
        assert_eq!(f32_to_half(1.0 + 3.0 * 2f32.powi(-11)), 0x3C02);
        assert_eq!(f32_to_half(2f32.powi(-24)), 1, "the smallest subnormal");
    }

    /// Every cast truncates: a black point of 0.2 packs to 102/511, which picks
    /// set 0, not 1; an alpha under 1/255 packs to nothing.
    #[test]
    fn packing_truncates() {
        let black = pack_dec3n(0.2, 0.0, 0.0) & 0x3FF;
        assert_eq!(black, 102);
        assert_eq!(((black as f32 / 511.0) * 5.0) as i32, 0);
        assert_eq!(pack_argb8([0.0, 0.0, 0.0, 0.003]) >> 24, 0);
        assert_eq!(pack_dec3n(-1.0, 0.0, 0.0) & 0x3FF, (-511i32 as u32) & 0x3FF);
        assert_eq!(pack_ushort2n(1.0, 0.5), 0xFFFF | (32767 << 16));
    }
}
