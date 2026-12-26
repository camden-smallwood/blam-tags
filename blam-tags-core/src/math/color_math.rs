//! Colour maths (Ares `math/color_math`): `rgb_colors_interpolate` and its
//! HSV conversions, and a channel to a byte.

/// Clamp a linear float channel to `[0, 1]` and scale to 8 bits, NaN to 0.
///
/// HDR formats have no single correct 8-bit answer; the classic bitmap
/// decoders and the Campaign Evolved texture decoder share this one so the
/// two viewers agree.
pub fn clamp_unit_to_u8(value: f32) -> u8 {
    let clamped = if value.is_nan() { 0.0 } else { value.clamp(0.0, 1.0) };
    (clamped * 255.0 + 0.5) as u8
}

/// Halo 2's `real_rgb_color_to_pixel32` (MCC Sapien `0x5C7E40`, tag_test
/// `0x4B7E50`), as its red, green and blue bytes: each channel times 255 on
/// the x87 stack (exact there, so in an `f64`), stored by `fistp` in the
/// default rounding (to nearest, ties to even), and its low byte kept
/// (`and 0FFh`). A channel past 0 to 1 (which the function's
/// `assert_valid_real_rgb_color` complains of) wraps round rather than holding
/// at the end. A product past what an `i32` holds is stored as the integer
/// indefinite, 0x80000000, whose low byte is 0.
pub fn rgb_color_to_pixel32_halo2(color: [f32; 3]) -> [u8; 3] {
    color.map(|channel| {
        let scaled = (f64::from(channel) * 255.0).round_ties_even();
        let stored = if (-2_147_483_648.0..2_147_483_648.0).contains(&scaled) { scaled as i32 } else { i32::MIN };
        stored as u8
    })
}

/// `rgb_colors_interpolate`'s flags, from a tag's two options: whether to
/// blend in HSV (the game's bit 0), and whether the long way round the hue
/// wheel (bit 1, which only counts in HSV).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RgbInterpolation {
    pub hsv: bool,
    pub long_way: bool,
}

/// `real_rgb_color_to_real_hsv_color`, the same in Halo CE (tag_test
/// `0x4E6B80`, Sapien `sub_578280`) and Halo 2 (`0x4B7F40`): hue in 0..1,
/// 0 when the saturation is 0; a tiny negative hue can round to exactly 1
/// after its `+ 1`, as in the games.
pub fn rgb_to_hsv([r, g, b]: [f32; 3]) -> [f32; 3] {
    let max = r.max(g.max(b));
    let min = r.min(g.min(b));
    let delta = max - min;
    let s = if max == 0.0 { 0.0 } else { delta / max };
    if s == 0.0 {
        return [0.0, 0.0, max];
    }
    let h = if r == max {
        (g - b) / delta
    } else if g == max {
        (b - r) / delta + 2.0
    } else {
        (r - g) / delta + 4.0
    } / 6.0;
    [if h < 0.0 { h + 1.0 } else { h }, s, max]
}

/// The games' hsv→rgb up to its sector switch: `Err(())` for sector 6 (a
/// hue of exactly 1, which the games do not wrap), where they part.
fn hsv_to_rgb_sector([h, s, v]: [f32; 3]) -> Result<[f32; 3], [f32; 3]> {
    if s == 0.0 {
        return Ok([v; 3]);
    }
    let h6 = h * 6.0;
    let mut sector = h6 as i32 - 1;
    if (h6 as i32) as f32 <= h6 {
        sector = h6 as i32;
    }
    let f = h6 - sector as f32;
    let p = (1.0 - s) * v;
    let q = (1.0 - s * f) * v;
    let t = (1.0 - (1.0 - f) * s) * v;
    match sector {
        0 => Ok([v, t, p]),
        1 => Ok([q, v, p]),
        2 => Ok([p, v, t]),
        3 => Ok([p, q, v]),
        4 => Ok([t, p, v]),
        5 => Ok([v, p, q]),
        // Case 5's arithmetic, which Halo 2 falls into.
        _ => Err([v, p, q]),
    }
}

/// Halo CE's hsv→rgb (inlined in tag_test's `rgb_colors_interpolate`
/// `0x4E6DC0`; Sapien `sub_5783C0`): `None` at a hue of exactly 1 (sector
/// 6), where the game's switch has no case and writes nothing, so the
/// caller's colour keeps the value it held.
pub fn hsv_to_rgb_halo1(hsv: [f32; 3]) -> Option<[f32; 3]> {
    hsv_to_rgb_sector(hsv).ok()
}

/// Halo 2's `hsv_to_rgb` (`0x4B7BE0`), which Halo 3 shares
/// (ida_change_colors.md): at a hue of exactly 1 it asserts `unreachable`
/// and falls through into case 5 with f = 0, giving (v, p, v).
pub fn hsv_to_rgb_halo2(hsv: [f32; 3]) -> [f32; 3] {
    hsv_to_rgb_sector(hsv).unwrap_or_else(|case_5| case_5)
}

/// `rgb_colors_interpolate`'s HSV blend, the same in Halo CE (`0x4E6DC0`)
/// and Halo 2 (`0x4B80C0`): the hue the short way round unless
/// `long_way` (`hb <= ha` gets the `+ 1`), each channel `a*(1-t) + b*t`,
/// and a hue past 1 (not at it) brought back by one.
fn hsv_blend(lower: [f32; 3], upper: [f32; 3], t: f32, long_way: bool) -> [f32; 3] {
    let u = 1.0 - t;
    let a = rgb_to_hsv(lower);
    let b = rgb_to_hsv(upper);
    let (mut ha, mut hb) = (a[0], b[0]);
    if ((ha - hb).abs() > 0.5) != long_way {
        if hb <= ha {
            hb += 1.0;
        } else {
            ha += 1.0;
        }
    }
    let mut h = ha * u + hb * t;
    if h > 1.0 {
        h -= 1.0;
    }
    [h, a[1] * u + b[1] * t, a[2] * u + b[2] * t]
}

/// `rgb_colors_interpolate`'s RGB blend: `a*(1-t) + b*t`, as both games
/// round it.
pub fn rgb_blend(lower: [f32; 3], upper: [f32; 3], t: f32) -> [f32; 3] {
    std::array::from_fn(|k| lower[k] * (1.0 - t) + upper[k] * t)
}

/// Halo CE's `rgb_colors_interpolate` (tag_test `0x4E6DC0`, Sapien
/// `sub_578670`): `lower` to `upper` by `t` into `out`, in HSV when
/// `flags.hsv`. An HSV blend landing on a hue of exactly 1 writes nothing in
/// the game (ida_q_halo1.md §1), so `out` then keeps what it held: each
/// caller hands in its own buffer, whose value there is the call site's
/// (`ida_q2_ce_hsv.md`: a light's colour of the frame before, an object's
/// placement change colour, a loop's previous colour).
pub fn rgb_colors_interpolate_halo1(
    flags: RgbInterpolation,
    lower: [f32; 3],
    upper: [f32; 3],
    t: f32,
    out: &mut [f32; 3],
) {
    if !flags.hsv {
        *out = rgb_blend(lower, upper, t);
    } else if let Some(rgb) = hsv_to_rgb_halo1(hsv_blend(lower, upper, t, flags.long_way)) {
        *out = rgb;
    }
}

/// Halo 2's `rgb_colors_interpolate` (`0x4B80C0`), which Halo 3 shares:
/// `lower` to `upper` by `t`, in HSV when `flags.hsv`, the hue the short way
/// round unless `flags.long_way`.
pub fn rgb_colors_interpolate_halo2(
    flags: RgbInterpolation,
    lower: [f32; 3],
    upper: [f32; 3],
    t: f32,
) -> [f32; 3] {
    if !flags.hsv {
        return rgb_blend(lower, upper, t);
    }
    hsv_to_rgb_halo2(hsv_blend(lower, upper, t, flags.long_way))
}

//================================================================================
// Brightness, luminance and gamma
//================================================================================

/// Rec. 601 luma, `0.299 R + 0.587 G + 0.114 B` summed red first: Reach's
/// chocolate mountain and its lightmap shadows' direction weight.
pub fn luma_601(c: [f32; 3]) -> f32 {
    c[0] * 0.299 + c[1] * 0.587 + c[2] * 0.114
}

/// `real_rgb_color_brightness` (Halo CE MCC `0x4E6B40`): the Rec. 601
/// weights summed green first, which rounds apart from [`luma_601`].
pub fn rgb_brightness_halo1(c: [f32; 3]) -> f32 {
    c[1] * 0.587 + c[0] * 0.299 + c[2] * 0.114
}

/// Halo 2's object-lighting luminance, `0.3 R + 0.59 G + 0.11 B`.
pub fn rgb_luminance_halo2(c: [f32; 3]) -> f32 {
    c[0] * 0.3 + c[1] * 0.59 + c[2] * 0.11
}

/// `0.212656 R + 0.715158 G + 0.0721856 B`: Halo 3's light probes.
pub fn rgb_luminance_halo3(c: [f32; 3]) -> f32 {
    0.212656 * c[0] + 0.715158 * c[1] + 0.0721856 * c[2]
}

/// Halo 4's luminance weights (`linear_color_luminance`, M `0x140416BB0`).
pub const LUMINANCE_HALO4: [f32; 3] = [0.212671, 0.71516, 0.072169];

/// Halo 4's luminance: [`LUMINANCE_HALO4`] summed red first.
pub fn rgb_luminance_halo4(c: [f32; 3]) -> f32 {
    c[0] * LUMINANCE_HALO4[0] + c[1] * LUMINANCE_HALO4[1] + c[2] * LUMINANCE_HALO4[2]
}

/// sRGB's piecewise encode of a linear channel, clamped to 0..1 first.
pub fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.0031308 { 12.92 * c } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

/// sRGB's piecewise decode of a channel, clamped to 0..1 first: the
/// inverse of [`linear_to_srgb`].
pub fn srgb_to_linear(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

/// ODST's linear → sRGB (`0x14062E4B0`), clamped to [0, 1].
pub fn linear_to_srgb_odst(a: f32) -> f32 {
    let x = a.max(0.0);
    if x >= 1.0 {
        // pow(1, k) = 1.
        return 1.055 - 0.055;
    }
    if x < 0.003_130_8 {
        return x * 12.92;
    }
    x.powf(0.416_666_66) * 1.055 - 0.055
}

/// `color_degamma` (MCC `sub_14041A4E0`): clamped to 0..1, then x^2.2.
pub fn color_degamma(value: f32) -> f32 {
    value.clamp(0.0, 1.0).powf(2.2)
}

#[cfg(test)]
mod tests {
    use super::*;

    const HSV: RgbInterpolation = RgbInterpolation { hsv: true, long_way: false };
    const LONG: RgbInterpolation = RgbInterpolation { hsv: true, long_way: true };

    /// 0.5 is 127.5, a tie, so 128; 0.3 as an `f32` is a hair over 76.5, so
    /// 77 (an `f32` product would round to the tie, and so to 76).
    #[test]
    fn halo_2_color_bytes_round_to_even_and_wrap() {
        assert_eq!(rgb_color_to_pixel32_halo2([0.0, 0.5, 1.0]), [0, 128, 255]);
        assert_eq!(rgb_color_to_pixel32_halo2([0.3, 1.5, -0.5]), [77, 126, 128]);
        assert_eq!(rgb_color_to_pixel32_halo2([f32::NAN, f32::INFINITY, 1e30]), [0; 3]);
    }

    #[test]
    fn ce_colors_blend_the_short_way_round_the_hue() {
        let blend = |lower, upper, flags| {
            let mut out = [-1.0; 3];
            rgb_colors_interpolate_halo1(flags, lower, upper, 0.5, &mut out);
            out
        };
        // Red and a red just shy of the wrap meet near red, not across cyan.
        let mixed = blend([1.0, 0.0, 0.0], [1.0, 0.0, 0.2], HSV);
        assert!(mixed[0] > 0.99 && mixed[1] < 0.01, "{mixed:?}");
        // Unlike an RGB blend, yellow keeps its brightness between red and green.
        let middle = blend([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], HSV);
        assert!((middle[0] - 1.0).abs() < 1e-5 && (middle[1] - 1.0).abs() < 1e-5, "{middle:?}");
        // The long way from red to green goes through blue.
        let long = blend([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], LONG);
        assert!(long[2] > 0.99 && long[1] < 0.01, "{long:?}");
        // A color survives the trip.
        let color = [0.34, 0.4, 0.15];
        let back = hsv_to_rgb_halo2(rgb_to_hsv(color));
        assert!(color.iter().zip(back).all(|(a, b)| (a - b).abs() < 1e-5), "{back:?}");
    }

    /// A hue of exactly 1: Halo CE writes
    /// nothing (tag_test `0x4E6DC0`, Sapien `0x5783C0`), Halo 2 gives
    /// case 5's (v, p, v) (`0x4B7BE0`).
    #[test]
    fn a_hue_of_exactly_one_is_each_games_own() {
        assert_eq!(hsv_to_rgb_halo1([1.0, 1.0, 1.0]), None);
        assert_eq!(hsv_to_rgb_halo2([1.0, 1.0, 0.5]), [0.5, 0.0, 0.5]);
        // Magenta (hue 5/6) and yellow (1/6) meet the short way at 1.
        let (magenta, yellow) = ([1.0, 0.0, 1.0], [1.0, 1.0, 0.0]);
        assert_eq!(hsv_blend(magenta, yellow, 0.5, false)[0], 1.0);
        let mut held = [0.25; 3];
        rgb_colors_interpolate_halo1(HSV, magenta, yellow, 0.5, &mut held);
        assert_eq!(held, [0.25; 3], "nothing written: the buffer keeps its value");
        rgb_colors_interpolate_halo1(HSV, magenta, yellow, 0.25, &mut held);
        assert_ne!(held, [0.25; 3], "control: any other hue is written");
        assert_eq!(rgb_colors_interpolate_halo2(HSV, magenta, yellow, 0.5), [1.0, 0.0, 1.0]);
    }

    /// ODST's encode against numbers, not against itself: below zero is 0,
    /// at or past 1 is 1, the linear toe `12.92·x` below 0.0031308, and
    /// `1.055·x^(1/2.4) − 0.055` above.
    #[test]
    fn odst_srgb_matches_the_engine_curve() {
        assert_eq!(linear_to_srgb_odst(-1.0), 0.0);
        assert!((linear_to_srgb_odst(2.0) - 1.0).abs() < 1e-6);
        assert!((linear_to_srgb_odst(0.002) - 0.02584).abs() < 1e-6);
        assert!((linear_to_srgb_odst(0.5) - 0.735_356_6).abs() < 1e-4);
        assert!((linear_to_srgb_odst(0.5) - linear_to_srgb(0.5)).abs() < 1e-5);
    }
}
