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

pub fn rgb_to_hsv([red, green, blue]: [f32; 3]) -> [f32; 3] {
    let high = red.max(green).max(blue);
    let span = high - red.min(green).min(blue);
    let hue = if span == 0.0 {
        0.0
    } else if high == red {
        ((green - blue) / span).rem_euclid(6.0)
    } else if high == green {
        (blue - red) / span + 2.0
    } else {
        (red - green) / span + 4.0
    };
    [hue / 6.0, if high == 0.0 { 0.0 } else { span / high }, high]
}

pub fn hsv_to_rgb([hue, saturation, value]: [f32; 3]) -> [f32; 3] {
    let sector = hue.rem_euclid(1.0) * 6.0;
    let whole = sector.floor();
    let part = sector - whole;
    let (low, falling, rising) = (
        value * (1.0 - saturation),
        value * (1.0 - saturation * part),
        value * (1.0 - saturation * (1.0 - part)),
    );
    match whole as u8 {
        0 => [value, rising, low],
        1 => [falling, value, low],
        2 => [low, value, rising],
        3 => [low, falling, value],
        4 => [rising, low, value],
        _ => [value, low, falling],
    }
}

/// `rgb_colors_interpolate` with its HSV flag: the short way round the hue,
/// or the long way with its `...more colors` flag.
pub fn hsv_interpolate(
    lower: [f32; 3],
    upper: [f32; 3],
    u: f32,
    long_way: bool,
) -> [f32; 3] {
    let (mut from, mut to) = (rgb_to_hsv(lower), rgb_to_hsv(upper));
    if ((from[0] - to[0]).abs() > 0.5) != long_way {
        if from[0] >= to[0] {
            to[0] += 1.0;
        } else {
            from[0] += 1.0;
        }
    }
    hsv_to_rgb(std::array::from_fn(|channel| {
        from[channel] * (1.0 - u) + to[channel] * u
    }))
}

/// `rgb_colors_interpolate`'s flags, from a tag's two options: whether to
/// blend in HSV (the game's bit 0), and whether the long way round the hue
/// wheel (bit 1, which only counts in HSV).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RgbInterpolation {
    pub hsv: bool,
    pub long_way: bool,
}

/// `rgb_colors_interpolate`: in HSV, the short or long way round the hue, as
/// `flags` say, or straight across RGB.
pub fn rgb_colors_interpolate(
    flags: RgbInterpolation,
    lower: [f32; 3],
    upper: [f32; 3],
    u: f32,
) -> [f32; 3] {
    if flags.hsv {
        hsv_interpolate(lower, upper, u, flags.long_way)
    } else {
        std::array::from_fn(|channel| lower[channel] * (1.0 - u) + upper[channel] * u)
    }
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

//================================================================================
// Per-game HSV (not merged: the games' edge cases are being read in the binaries)
//================================================================================

/// `real_rgb_color_to_real_hsv_color` (MCC `0x4E6B80`).
pub fn rgb_to_hsv_halo1(c: [f32; 3]) -> [f32; 3] {
    let max = c[0].max(c[1]).max(c[2]);
    let min = c[0].min(c[1]).min(c[2]);
    let s = if max == 0.0 { 0.0 } else { (max - min) / max };
    if s == 0.0 {
        return [0.0, 0.0, max];
    }
    let delta = max - min;
    let sector = if max == c[0] {
        (c[1] - c[2]) / delta
    } else if max == c[1] {
        (c[2] - c[0]) / delta + 2.0
    } else {
        (c[0] - c[1]) / delta + 4.0
    };
    let mut h = sector / 6.0;
    if h < 0.0 {
        h += 1.0;
    }
    [h, s, max]
}

/// `real_hsv_color_to_real_rgb_color` (MCC Halo CE).
pub fn hsv_to_rgb_halo1(c: [f32; 3]) -> [f32; 3] {
    let [h, s, v] = c;
    if s == 0.0 {
        return [v; 3];
    }
    let i = (6.0 * h).floor();
    let f = 6.0 * h - i;
    let p = (1.0 - s) * v;
    let q = (1.0 - s * f) * v;
    let w = (1.0 - (1.0 - f) * s) * v;
    match (i as i32).rem_euclid(6) {
        0 => [v, w, p],
        1 => [q, v, p],
        2 => [p, v, w],
        3 => [p, q, v],
        4 => [w, p, v],
        _ => [v, p, q],
    }
}

/// `rgb_colors_interpolate` (MCC `0x4E6DC0`, 3-ce §E.4.8).
pub fn rgb_colors_interpolate_halo1(hsv: bool, more_colors: bool, lower: [f32; 3], upper: [f32; 3], t: f32) -> [f32; 3] {
    if !hsv {
        return [0, 1, 2].map(|k| lower[k] * (1.0 - t) + upper[k] * t);
    }
    let (mut a, mut b) = (rgb_to_hsv_halo1(lower), rgb_to_hsv_halo1(upper));
    if ((a[0] - b[0]).abs() > 0.5) != more_colors {
        if a[0] < b[0] {
            a[0] += 1.0;
        } else {
            b[0] += 1.0;
        }
    }
    let mut c = [0, 1, 2].map(|k| a[k] + (b[k] - a[k]) * t);
    if c[0] > 1.0 {
        c[0] -= 1.0;
    }
    hsv_to_rgb_halo1(c)
}


/// `rgb_to_hsv` (M `0x4B7F40`): hue in 0..1.
pub fn rgb_to_hsv_halo2(c: [f32; 3]) -> [f32; 3] {
    let [r, g, b] = c;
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

/// `hsv_to_rgb` (M `0x4B7BE0`).
pub fn hsv_to_rgb_halo2(c: [f32; 3]) -> [f32; 3] {
    let [h, s, v] = c;
    if s == 0.0 {
        return [v; 3];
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
        0 => [v, t, p],
        1 => [q, v, p],
        2 => [p, v, t],
        3 => [p, q, v],
        4 => [t, p, v],
        _ => [v, p, q],
    }
}

/// `rgb_colors_interpolate` (M `0x4B80C0`): `lower` to `upper` by `t`; in
/// HSV when `hsv`, the hue the short way round unless `more_colors`.
pub fn rgb_colors_interpolate_halo2(lower: [f32; 3], upper: [f32; 3], t: f32, hsv: bool, more_colors: bool) -> [f32; 3] {
    let u = 1.0 - t;
    if !hsv {
        return std::array::from_fn(|k| lower[k] * u + upper[k] * t);
    }
    let a = rgb_to_hsv_halo2(lower);
    let b = rgb_to_hsv_halo2(upper);
    let (mut ha, mut hb) = (a[0], b[0]);
    if ((ha - hb).abs() > 0.5) != more_colors {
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
    hsv_to_rgb_halo2([h, a[1] * u + b[1] * t, a[2] * u + b[2] * t])
}


/// Halo CE Sapien's RGB to HSV, for its detail objects.
pub fn rgb_to_hsv_halo1_sapien([r, g, b]: [f32; 3]) -> [f32; 3] {
    let most = r.max(g).max(b);
    let least = r.min(g).min(b);
    let span = most - least;
    let hue = if span <= 0.0 {
        0.0
    } else if most == r {
        ((g - b) / span).rem_euclid(6.0) / 6.0
    } else if most == g {
        ((b - r) / span + 2.0) / 6.0
    } else {
        ((r - g) / span + 4.0) / 6.0
    };
    [hue, if most > 0.0 { span / most } else { 0.0 }, most]
}

/// Halo CE Sapien's HSV to RGB, for its detail objects.
pub fn hsv_to_rgb_halo1_sapien([hue, saturation, value]: [f32; 3]) -> [f32; 3] {
    let sixth = (hue * 6.0).rem_euclid(6.0);
    let chroma = value * saturation;
    let x = chroma * (1.0 - ((sixth % 2.0) - 1.0).abs());
    let [r, g, b] = match sixth as u32 {
        0 => [chroma, x, 0.0],
        1 => [x, chroma, 0.0],
        2 => [0.0, chroma, x],
        3 => [0.0, x, chroma],
        4 => [x, 0.0, chroma],
        _ => [chroma, 0.0, x],
    };
    let least = value - chroma;
    [r + least, g + least, b + least]
}

/// `sub_578670` in HSV: the hue the short way round the wheel, or with
/// `...more colors` the long way.
pub fn rgb_colors_interpolate_halo1_sapien(colors: [[f32; 3]; 2], along: f32, more_colors: bool) -> [f32; 3] {
    let [mut first, mut second] = colors.map(rgb_to_hsv_halo1_sapien);
    if ((first[0] - second[0]).abs() > 0.5) != more_colors {
        if first[0] < second[0] {
            first[0] += 1.0;
        } else {
            second[0] += 1.0;
        }
    }
    let mut mixed: [f32; 3] =
        std::array::from_fn(|at| first[at] + (second[at] - first[at]) * along);
    if mixed[0] > 1.0 {
        mixed[0] -= 1.0;
    }
    hsv_to_rgb_halo1_sapien(mixed)
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ce_colors_blend_the_short_way_round_the_hue() {
        // Red and a red just shy of the wrap meet near red, not across cyan.
        let mixed = hsv_interpolate([1.0, 0.0, 0.0], [1.0, 0.0, 0.2], 0.5, false);
        assert!(mixed[0] > 0.99 && mixed[1] < 0.01, "{mixed:?}");
        // Unlike an RGB blend, yellow keeps its brightness between red and green.
        let middle = hsv_interpolate([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], 0.5, false);
        assert!(
            (middle[0] - 1.0).abs() < 1e-5 && (middle[1] - 1.0).abs() < 1e-5,
            "{middle:?}"
        );
        // The long way from red to green goes through blue.
        let long = hsv_interpolate([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], 0.5, true);
        assert!(long[2] > 0.99 && long[1] < 0.01, "{long:?}");
        // A color survives the trip.
        let color = [0.34, 0.4, 0.15];
        let back = hsv_to_rgb(rgb_to_hsv(color));
        assert!(
            color.iter().zip(back).all(|(a, b)| (a - b).abs() < 1e-5),
            "{back:?}"
        );
    }
}
