//! Ares `gpu_particle/common_gpu`: the packings every Halo 4 effect's state
//! buffer shares (particles, tracers, light volumes), as HLSL's `f32tof16`,
//! `PackUShort2N`, `PackDec3N` and `PackARGB8` write them.

/// f32 to f16, rounding to nearest even (HLSL `f32tof16` \[inferred\]).
pub fn f32_to_f16(value: f32) -> u32 {
    let bits = value.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exponent = ((bits >> 23) & 0xFF) as i32;
    let mantissa = bits & 0x7F_FFFF;
    if exponent == 0xFF {
        return sign | 0x7C00 | if mantissa != 0 { 0x200 } else { 0 };
    }
    let half_exponent = exponent - 127 + 15;
    if half_exponent >= 0x1F {
        return sign | 0x7C00;
    }
    if half_exponent <= 0 {
        if half_exponent < -10 {
            return sign;
        }
        let full = mantissa | 0x80_0000;
        let shift = (14 - half_exponent) as u32;
        let half = full >> shift;
        let rest = full & ((1 << shift) - 1);
        let middle = 1 << (shift - 1);
        let rounded = if rest > middle || (rest == middle && half & 1 != 0) {
            half + 1
        } else {
            half
        };
        return sign | rounded;
    }
    let half = ((half_exponent as u32) << 10) | (mantissa >> 13);
    let rest = mantissa & 0x1FFF;
    let rounded = if rest > 0x1000 || (rest == 0x1000 && half & 1 != 0) {
        half + 1
    } else {
        half
    };
    sign | rounded
}

pub fn pack_half2(x: f32, y: f32) -> u32 {
    f32_to_f16(x) | (f32_to_f16(y) << 16)
}

pub fn pack_ushort2n(x: f32, y: f32) -> u32 {
    let unit = |value: f32| (value.clamp(0.0, 1.0) * 65535.0) as u32;
    unit(x) | (unit(y) << 16)
}

pub fn pack_dec3n(x: f32, y: f32, z: f32) -> u32 {
    let signed = |value: f32| ((value.clamp(-1.0, 1.0) * 511.0) as i32 as u32) & 0x3FF;
    signed(x) | (signed(y) << 10) | (signed(z) << 20)
}

pub fn pack_argb8([r, g, b, a]: [f32; 4]) -> u32 {
    let byte = |value: f32| (value.clamp(0.0, 1.0) * 255.0) as u32;
    byte(b) | (byte(g) << 8) | (byte(r) << 16) | (byte(a) << 24)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halves_round_to_nearest_even_and_keep_their_extremes() {
        assert_eq!(f32_to_f16(1.0), 0x3C00);
        assert_eq!(f32_to_f16(0.5), 0x3800);
        assert_eq!(f32_to_f16(-2.0), 0xC000);
        assert_eq!(f32_to_f16(65504.0), 0x7BFF);
        assert_eq!(f32_to_f16(1e6), 0x7C00, "past the largest half is infinite");
        assert_eq!(f32_to_f16(0.0), 0);
        // 1 + 2^-11 lies halfway between 1 and the next half: even wins.
        assert_eq!(f32_to_f16(1.0 + 2f32.powi(-11)), 0x3C00);
        assert_eq!(f32_to_f16(1.0 + 3.0 * 2f32.powi(-11)), 0x3C02);
        assert_eq!(f32_to_f16(2f32.powi(-24)), 1, "the smallest subnormal");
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
