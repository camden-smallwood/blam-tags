//! Floating-point formats the games store (Ares `math/floating_point_tools`).

/// IEEE 754 binary16 → binary32, exactly: zero, subnormals, infinity, and
/// NaN with its payload kept. Built from the bits rather than through `powi`,
/// which the bitmap and texture decoders each used to spell out their own way —
/// `half::f16::to_f32` gives the same value for every one of the 65,536
/// inputs, but quiets NaNs, and geometry read from a tag may be written back.
pub fn half_to_f32(h: u16) -> f32 {
    let sign = (h as u32 & 0x8000) << 16;
    let exp = (h as u32 >> 10) & 0x1F;
    let mant = h as u32 & 0x3FF;
    let bits = match exp {
        0 => {
            if mant == 0 { sign }
            else {
                // Subnormal: shift the mantissa up until it is normalized, and
                // let the exponent walk DOWN with it — one step per leading
                // zero, so it goes negative for all but the largest subnormals.
                //
                // Signed because it is signed: as a `u32` this counted down
                // through `wrapping_sub`, and `e + 127` then overflowed for any
                // half needing two or more shifts. Release builds wrapped
                // straight back to the intended value and never noticed;
                // overflow-checked (dev/test) builds panicked. Reading a Halo 4
                // monolithic build's render geometry is what found it.
                let mut m = mant;
                let mut e = 1i32;
                while (m & 0x400) == 0 { m <<= 1; e -= 1; }
                sign | (((e + 127 - 15) as u32) << 23) | ((m & 0x3FF) << 13)
            }
        }
        0x1F => sign | 0x7F800000 | (mant << 13),
        _    => sign | ((exp + 127 - 15) << 23) | (mant << 13),
    };
    f32::from_bits(bits)
}

/// The RGBE colour of a lit instance (T `0x140C4AF00` step 7): `m = max`;
/// `E = floor(4·log2 m) + 1`; rgb `trunc(clamp(c·255/2^(E/4), 0, 255))`;
/// a `clamp(E + 127, 0, 255)`; zeros when `m ≤ 1e-32`. The shader reads
/// `rgb/255 · 2^(a/4 − 31.75)`.
pub fn encode_rgbe_halo3(c: [f32; 3]) -> [u8; 4] {
    let m = c[0].max(c[1]).max(c[2]);
    if m <= 1e-32 {
        return [0; 4];
    }
    let e = (4.0 * m.log2()).floor() + 1.0;
    let scale = 255.0 / 2f32.powf(e / 4.0);
    let ch = |v: f32| (v * scale).clamp(0.0, 255.0) as u8;
    [ch(c[0]), ch(c[1]), ch(c[2]), (e + 127.0).clamp(0.0, 255.0) as u8]
}


/// What the shader reads back from an RGBE colour.
pub fn decode_rgbe(b: [u8; 4]) -> [f32; 3] {
    let k = 2f32.powf(f32::from(b[3]) / 4.0 - 31.75);
    [0, 1, 2].map(|i| f32::from(b[i]) / 255.0 * k)
}


/// The game's RGBE packing of a lit colour (`0x14092B010`'s tail): `m` the
/// largest channel; zeros when `m ≤ 1e-32` (compared as a double);
/// else from `frexp(m) = f·2^e`, `t = 2^e` and `E = 4e`, then `t ×=
/// 2^-¼` once and, while `t > m`, again with `E −= 1` (so
/// `E = ⌊4·log₂ m⌋ + 1` reached by float steps); rgb `trunc(clamp(c·255/2^(E/4), 0, 255))`,
/// a `trunc(clamp(E + 127, 0, 255))`. The shader reads `rgb/255 ·
/// 2^(a·63.75/255·… − 31.75)` = `rgb/255 · 2^(E/4)`.
pub fn encode_rgbe_odst(c: [f32; 3]) -> [u8; 4] {
    let m = c[0].max(c[1].max(c[2]));
    if f64::from(m) <= 1e-32 {
        return [0; 4];
    }
    let mut e = 0i32;
    // frexp: m = f·2^e with f in [0.5, 1).
    let mut f = f64::from(m);
    while f >= 1.0 {
        f *= 0.5;
        e += 1;
    }
    while f < 0.5 {
        f *= 2.0;
        e -= 1;
    }
    let mut t = if e == 2 { 4.0f32 } else { 2f32.powf(e as f32) };
    let mut big_e = 4 * e;
    let step = 0.5f32.powf(0.25);
    t *= step;
    while t > m {
        t *= step;
        big_e -= 1;
    }
    let k = 255.0 / 2f32.powf(big_e as f32 * 0.25);
    let ch = |v: f32| {
        let v = (v * k).max(0.0);
        (if 255.0 > v { v } else { 255.0 }) as i32 as u8
    };
    let a = ((big_e + 127) as f32).max(0.0);
    [ch(c[0]), ch(c[1]), ch(c[2]), (if 255.0 > a { a } else { 255.0 }) as i32 as u8]
}


/// The RGBk colour bytes: `K = floor(clamp(max, 0, 31.75)·8 + 1)/8`; RGB
/// `c·255/K`, the fourth `K·8`.
pub fn encode_rgbk_halo4(c: [f32; 3]) -> [u8; 4] {
    let m = c[0].max(c[1]).max(c[2]).clamp(0.0, 31.75);
    let k = (m * 8.0 + 1.0).floor() / 8.0;
    let b = |v: f32| (v * 255.0 / k).clamp(0.0, 255.0) as u8;
    [b(c[0]), b(c[1]), b(c[2]), (k * 8.0) as u8]
}


/// One colour as MCC's per-vertex buffer stores it, the bytes `R8G8B8A8`
/// reads (r, g, b, exponent): `real_rgb_color_to_pixel32_RGBE` with
/// `values_can_be_negative` (Ares `math/color_math.cpp`, `0x1803ECAD0`:
/// quarter-stop exponents, `r = round(|r| · 127 / 2^(e/4)) · sgn r`, the
/// exponent `e` stored as `e`), then `pixel32_RGBE_platform_swizzle`'s PC
/// branch (`0x1803ECFD0`: each signed byte + 127, wrapping). Below
/// `1e-32` every channel and the exponent are 0 before the swizzle.
pub fn encode_rgbe_signed_pc(color: [f32; 3]) -> [u8; 4] {
    let magnitude = color.map(f32::abs);
    let max_channel = magnitude[0].max(magnitude[1]).max(magnitude[2]);
    let (rgb, e) = if max_channel <= 1.0e-32 {
        ([0i8; 3], 0i32 - 127)
    } else {
        // `frexp`: max = m · 2^exponent with m in [0.5, 1).
        let (_, exponent) = frexp(max_channel);
        let mut multiplier = 2f32.powi(exponent);
        let mut exponent = exponent << 2;
        let step = 0.5f32.powf(0.25);
        while multiplier * step >= max_channel {
            exponent -= 1;
            multiplier *= step;
        }
        let scale = 127.0 / 2f32.powf(exponent as f32 / 4.0);
        let channel = |k: usize| {
            let c = (magnitude[k] * scale).clamp(0.0, 127.0);
            let sign = if color[k] == 0.0 { 0.0 } else { color[k].signum() };
            (c * sign + 0.5).floor() as i32 as i8
        };
        let e = (exponent as f32 + 127.0).clamp(0.0, 255.0) as i32 - 127;
        ([channel(0), channel(1), channel(2)], e)
    };
    let swizzle = |b: i8| b.wrapping_add(127) as u8;
    [swizzle(rgb[0]), swizzle(rgb[1]), swizzle(rgb[2]), swizzle(e as u8 as i8)]
}


/// C's `frexp` for a positive finite `x`: `(m, e)` with `x = m · 2^e`,
/// `m` in `[0.5, 1)`.
pub fn frexp(x: f32) -> (f32, i32) {
    let bits = x.to_bits();
    let biased = ((bits >> 23) & 0xFF) as i32;
    if biased == 0 {
        // Subnormal: scale into the normal range first.
        let (m, e) = frexp(x * 2f32.powi(64));
        return (m, e - 64);
    }
    let m = f32::from_bits((bits & 0x807F_FFFF) | (126 << 23));
    (m, biased - 126)
}


/// `real_to_half`: binary32 → binary16, rounding to nearest even (NaN keeps
/// a quiet payload, overflow goes to infinity). Reach's lightmap `hdr scale`
/// and Halo 4's GPU particle state (HLSL `f32tof16`).
pub fn f32_to_half(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x7F_FFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if mant != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1F {
        return sign | 0x7C00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = mant | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = m >> shift;
        let rem = m & ((1 << shift) - 1);
        let mid = 1 << (shift - 1);
        let round = u32::from(rem > mid || (rem == mid && half & 1 == 1));
        return sign | (half + round) as u16;
    }
    let half = ((e as u32) << 10) | (mant >> 13);
    let rem = mant & 0x1FFF;
    let round = u32::from(rem > 0x1000 || (rem == 0x1000 && half & 1 == 1));
    sign | (half + round) as u16
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_to_f32_known_values() {
        assert!((half_to_f32(0x3C00) - 1.0).abs() < 1e-6);
        assert!((half_to_f32(0xBC00) + 1.0).abs() < 1e-6);
        assert_eq!(half_to_f32(0x0000), 0.0);
    }

    /// Every subnormal half, against the closed form `mantissa * 2^-24`.
    ///
    /// The old exponent accumulator was unsigned and counted downwards, so any
    /// half needing two or more normalizing shifts — 0x01FF and below, three
    /// quarters of the subnormal range — overflowed `e + 127` and panicked
    /// under `debug-assertions`. Reading a Halo 4 monolithic build's render
    /// geometry hit it; release builds wrapped back to the right answer, which
    /// is exactly why it survived. Exhaustive because the range is 1023 values
    /// wide and the failure was a function of the shift count, not of any one
    /// value.
    #[test]
    fn every_subnormal_half_converts() {
        let scale = 2f32.powi(-24);
        for mant in 1..=0x3FFu16 {
            let expected = mant as f32 * scale;
            assert_eq!(half_to_f32(mant), expected, "half 0x{mant:04X}");
            assert_eq!(
                half_to_f32(mant | 0x8000),
                -expected,
                "negative half 0x{mant:04X}"
            );
        }
        // The extremes: ten shifts (the deepest, and the first to panic) and
        // one shift (the largest subnormal, which always worked).
        assert_eq!(half_to_f32(0x0001), scale);
        assert_eq!(half_to_f32(0x03FF), 1023.0 * scale);
    }

    /// Exponent 31 is infinity with a zero mantissa and NaN with any other,
    /// each keeping its sign.
    #[test]
    fn a_half_reads_its_infinities_and_nans_apart() {
        assert_eq!(half_to_f32(0x7C00), f32::INFINITY);
        assert_eq!(half_to_f32(0xFC00), f32::NEG_INFINITY);
        assert!(half_to_f32(0x7E00).is_nan());
        assert!(half_to_f32(0xFE00).is_nan());
        // The payload is kept, not quieted.
        assert_eq!(half_to_f32(0x7C01).to_bits(), 0x7F80_2000);
        assert_eq!(half_to_f32(0x3C00), 1.0);
    }

    /// Halo 4 Sapien's decorator light write (`0x140BEB9CB`–`0x140BEBAF1`):
    /// the largest channel clamped to 31.75 (`0x141DE5174`), × 8 (`0x141A79D8C`)
    /// plus 1, floored, × 0.125 (`0x141A875D8`) is K; each channel `c·255/K`
    /// clamped to 0..255 and truncated; the fourth byte `K·8`.
    #[test]
    fn rgbk_packs_as_halo_4_sapien_writes_it() {
        // max 1: K = floor(9)/8 = 1.125, 255/1.125 = 226.7 and 113.3.
        assert_eq!(encode_rgbk_halo4([1.0, 0.5, 0.0]), [226, 113, 0, 9]);
        // max 20: K = floor(161)/8, the fourth byte 161; the ratio holds.
        let bright = encode_rgbk_halo4([20.0, 10.0, 0.0]);
        assert_eq!(bright[3], 161);
        assert_eq!(bright[1], 126);
        // Past 31.75 K stops at 31.875: the fourth byte is 255 and the
        // channel saturates.
        assert_eq!(encode_rgbk_halo4([100.0, 0.0, 0.0]), [255, 0, 0, 255]);
        // Negative and zero: K = 1/8 and every channel 0.
        assert_eq!(encode_rgbk_halo4([-1.0, 0.0, 0.0]), [0, 0, 0, 1]);
    }
}
