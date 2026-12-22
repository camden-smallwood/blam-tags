//! Colour grading (Ares `render/color_grading.cpp`): a `camera_fx_settings`
//! tag's grading struct as the LUT reads it, and `update_color_grading`'s
//! 16³ LUT built from it.

use crate::render::camera_fx_settings::{CameraFxSettings, ENABLE, Param, USE_DEFAULT, parameter_flag};

/// A curves editor element, its curves sampled where the LUT reads them:
/// the engine evaluates each curve only at a lattice input `i/16` (curves
/// come first in `update_color_grading`, so their input is the lattice).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GradingCurves {
    /// Per channel (R, G, B), `curve.evaluate_scalar(i/16, 1)` for `i` in
    /// 0..16; in `Brightness` mode (`m_mode == 1`) the brightness curve
    /// stands in all three.
    pub samples: [[f32; 16]; 3],
}

/// `s_color_grading_parameter` as the LUT reads it: each block's first
/// element when the block has one and its flags are not zero (the engine's
/// `p != nullptr && p->m_flags != 0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColorGrading {
    /// Flag bit 1, `enable`.
    pub enabled: bool,
    pub curves: Option<GradingCurves>,
    /// Brightness, contrast.
    pub brightness_contrast: Option<[f32; 2]>,
    /// Hue (degrees), saturation, lightness, vibrance.
    pub hslv: Option<[f32; 4]>,
    /// Blend factor, hue, saturation, lightness.
    pub colorize: Option<[f32; 4]>,
    /// Reds, yellows, greens, cyans, blues, magentas, whites, neutrals,
    /// blacks: each (cyan, magenta, yellow, black).
    pub selective: Option<[[f32; 4]; 9]>,
    /// Shadows, midtones, highlights: each (cyan-red, magenta-green,
    /// yellow-blue).
    pub balance: Option<[[f32; 3]; 3]>,
}

impl ColorGrading {
    /// `set_defaults(flags, 0.5)` with no blocks: grading off.
    pub const OFF: Self = Self { enabled: false, curves: None, brightness_contrast: None, hslv: None, colorize: None, selective: None, balance: None };
}

/// The curves of a curves editor element, sampled at the lattice
/// (`c_function_definition::evaluate_scalar(x, 1)`); a curve that does not
/// parse leaves its channel the identity.
fn sample_curve(data: &[u8]) -> [f32; 16] {
    let identity: [f32; 16] = std::array::from_fn(|i| i as f32 / 16.0);
    match blam_tags::BlobFunction::parse(data) {
        Ok(curve) => identity.map(|x| curve.evaluate(x, 1.0)),
        Err(_) => identity,
    }
}

/// The colour grading struct of a decoded tag (module doc).
pub fn grading_from_tag(cfxs: &CameraFxSettings) -> Param<ColorGrading> {
    let Some(g) = &cfxs.color_grading else { return Param::new(true, ColorGrading::OFF) };
    fn first<T>(block: &Option<Vec<T>>, on: impl Fn(&T) -> bool) -> Option<&T> {
        block.as_ref().and_then(|b| b.first()).filter(|e| on(e))
    }
    let curves = first(&g.m_curves_editor, |e| e.flags.bits != 0).map(|e| {
        let brightness = e.mode.name().is_some_and(|m| m.eq_ignore_ascii_case("brightness"));
        let samples = if brightness {
            [sample_curve(&e.brightness_curve.mapping.data.0); 3]
        } else {
            [sample_curve(&e.red_curve.mapping.data.0), sample_curve(&e.green_curve.mapping.data.0), sample_curve(&e.blue_curve.mapping.data.0)]
        };
        GradingCurves { samples }
    });
    let cmyb = |c: &blam_tags_definitions::render::color_grading::ColorGradingCmybStruct| [c.cyan, c.magenta, c.yellow, c.black];
    let cmy = |c: &blam_tags_definitions::render::color_grading::ColorGradingCmyStruct| [c.cyan_red, c.magenta_green, c.yellow_blue];
    let grading = ColorGrading {
        enabled: parameter_flag(&g.m_flags, ENABLE),
        curves,
        brightness_contrast: first(&g.m_brightness_contrast, |e| e.flags.bits != 0).map(|e| [e.brightness, e.contrast]),
        hslv: first(&g.hue_saturation_lightness_vibrance, |e| e.flags.bits != 0)
            .map(|e| [e.hue, e.saturation, e.lightness, e.vibrance]),
        colorize: first(&g.m_colorize_effect, |e| e.flags.bits != 0).map(|e| [e.blendfactor, e.hue, e.saturation, e.lightness]),
        selective: first(&g.m_selective_color, |e| e.flags.bits != 0).map(|e| {
            [
                cmyb(&e.reds),
                cmyb(&e.yellows),
                cmyb(&e.greens),
                cmyb(&e.cyans),
                cmyb(&e.blues),
                cmyb(&e.magentas),
                cmyb(&e.whites),
                cmyb(&e.neutrals),
                cmyb(&e.blacks),
            ]
        }),
        balance: first(&g.m_color_balance, |e| e.flags.bits != 0).map(|e| [cmy(&e.shadows), cmy(&e.midtones), cmy(&e.highlights)]),
    };
    Param::new(parameter_flag(&g.m_flags, USE_DEFAULT), grading)
}

// ---------------------------------------------------------------------------
// Colour grading (Ares `render/color_grading.cpp`)

/// `M3D_EPSILON`.
const M3D_EPSILON: f32 = 1.0e-6;

/// `FromRGBToHSL`: hue in degrees.
fn rgb_to_hsl(r: f32, g: f32, b: f32) -> [f32; 3] {
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let diff = max - min;
    let l = (min + max) / 2.0;
    if diff.abs() < M3D_EPSILON {
        return [0.0, 0.0, l];
    }
    let s = if l <= 0.5 { diff / (min + max) } else { diff / (2.0 - max - min) };
    let (rd, gd, bd) = ((max - r) / diff, (max - g) / diff, (max - b) / diff);
    #[allow(clippy::float_cmp)]
    let mut h = if r == max {
        bd - gd
    } else if g == max {
        2.0 + rd - bd
    } else {
        4.0 + gd - rd
    };
    h *= 60.0;
    if h < 0.0 {
        h += 360.0;
    }
    [h, s, l]
}

/// `QqhToRgb`.
fn qqh_to_rgb(q1: f32, q2: f32, hue: f32) -> f32 {
    let hue = if hue > 360.0 {
        hue - 360.0
    } else if hue < 0.0 {
        hue + 360.0
    } else {
        hue
    };
    if hue < 60.0 {
        (q2 - q1) * hue / 60.0 + q1
    } else if hue < 180.0 {
        q2
    } else if hue < 240.0 {
        (q2 - q1) * (240.0 - hue) / 60.0 + q1
    } else {
        q1
    }
}

/// `FromHSLtoRGB`.
fn hsl_to_rgb([h, s, l]: [f32; 3]) -> [f32; 3] {
    let p2 = if l <= 0.5 { l * (1.0 + s) } else { l + s - l * s };
    let p1 = 2.0 * l - p2;
    if s.abs() < M3D_EPSILON {
        [l; 3]
    } else {
        [qqh_to_rgb(p1, p2, h + 120.0), qqh_to_rgb(p1, p2, h), qqh_to_rgb(p1, p2, h - 120.0)]
    }
}

/// `FromRGBToCMYK` (pull-out 0.5).
fn rgb_to_cmyk(r: f32, g: f32, b: f32) -> [f32; 4] {
    let (c, m, y) = (1.0 - r, 1.0 - g, 1.0 - b);
    let k = 1.0f32.min(c).min(m).min(y) * 0.5;
    if k < 1.0 { [(c - k) / (1.0 - k), (m - k) / (1.0 - k), (y - k) / (1.0 - k), k] } else { [0.0, 0.0, 0.0, k] }
}

/// `FromCMYKToRGB`.
fn cmyk_to_rgb([c, m, y, k]: [f32; 4]) -> [f32; 3] {
    if k < 1.0 {
        [1.0 - ((1.0 - k) * c + k), 1.0 - ((1.0 - k) * m + k), 1.0 - ((1.0 - k) * y + k)]
    } else {
        [0.0; 3]
    }
}

/// `ProcessSelectiveColor`: `cmyk` moved by each range's weight at `rgb`.
fn selective_color(cmyk: &mut [f32; 4], r: f32, g: f32, b: f32, colors: &[[f32; 4]; 9]) {
    let mut d = [0.0f32; 9];
    if r > g && g > b {
        d[0] = r - g;
        d[1] = g - b;
    } else if g > r && r > b {
        d[2] = g - r;
        d[1] = r - b;
    } else if g > b && b > r {
        d[2] = g - b;
        d[3] = b - r;
    } else if b > g && g > r {
        d[4] = b - g;
        d[3] = g - r;
    } else if b > r && r > g {
        d[4] = b - r;
        d[5] = r - g;
    } else if r > b && b > g {
        d[0] = r - b;
        d[5] = b - g;
    }
    let l = (r * 0.24 + g * 0.686 + b * 0.075) * 0.94117;
    let lum_scaled = l * 0.3 * 2.5;
    let lum = ((1.0 - lum_scaled) * lum_scaled / (1.09 * 1.09) - 0.15).max(0.0);
    let black_scaled = (0.94117 - l).abs() * 0.175;
    let black = (black_scaled / 0.567 / (0.99 * 0.99) - 0.225).max(0.0);
    let gray_scaled = (1.0 - (0.470585 - l).abs() / 0.94117) * 0.19;
    let gray = (gray_scaled / 0.567 / 0.49 - 0.115).max(0.0);
    d[6] = lum * 3.6 / (lum + 1.0);
    d[7] = gray * 2.0 / (gray + 1.0);
    d[8] = black * 1.8 / (black + 1.0);
    for (factor, color) in d.iter().zip(colors) {
        let scale_k = if color[3] < 0.0 { 2.0 } else { 1.0 };
        cmyk[0] += factor * color[0];
        cmyk[1] += factor * color[1];
        cmyk[2] += factor * color[2];
        cmyk[3] += factor * scale_k * color[3] * 2.0;
    }
    for v in cmyk.iter_mut() {
        *v = v.clamp(0.0, 1.0);
    }
}

/// `VibranceBias`.
fn vibrance_bias(sat: f32, hue: f32) -> f32 {
    let threshold = if hue > 127.5 || hue < 25.5 { 0.55 } else { 0.9 };
    if sat > threshold { 0.1 } else { 0.48 }
}

/// `SetColorBalanceParams`: per channel (R, G, B) its (low, gamma, high).
fn color_balance_tones(balance: &[[f32; 3]; 3]) -> [[f32; 3]; 3] {
    const MAIN: f32 = 0.8;
    const OTHER: f32 = 0.7;
    const HL_SCALE: f32 = 0.333;
    let [shadows, midtones, highlights] = *balance;
    // Gamma from the midtones.
    let mut gamma = [0.0f32; 3];
    for (channel, &tone) in midtones.iter().enumerate() {
        let (own, others) = if tone >= 0.0 { (MAIN, OTHER) } else { (OTHER, MAIN) };
        for (k, g) in gamma.iter_mut().enumerate() {
            if k == channel {
                *g += tone * own;
            } else {
                *g -= tone * others;
            }
        }
    }
    let gamma = gamma.map(|g| g + 1.0);
    // Lows from the shadows, turned to the opposite hue.
    let mut low = [0.0f32; 3];
    for (channel, &tone) in shadows.iter().enumerate() {
        if tone > 0.0 {
            low[channel] += tone;
        } else {
            for (k, l) in low.iter_mut().enumerate() {
                if k != channel {
                    *l -= tone;
                }
            }
        }
    }
    let mut hsl = rgb_to_hsl(low[0], low[1], low[2]);
    hsl[0] = if hsl[0] > 180.0 { hsl[0] - 180.0 } else { hsl[0] + 180.0 };
    let low = hsl_to_rgb(hsl);
    // Highs from the highlights.
    let mut high = [0.0f32; 3];
    for (channel, &tone) in highlights.iter().enumerate() {
        if tone > 0.0 {
            high[channel] += tone * 1.2;
        } else {
            for (k, h) in high.iter_mut().enumerate() {
                if k != channel {
                    *h -= tone;
                }
            }
        }
    }
    let high = high.map(|h| (1.0 - h).max(0.001));
    std::array::from_fn(|c| [low[c] * HL_SCALE, gamma[c], high[c]])
}

/// `SetColorBalance`.
fn color_balance(tones: &[[f32; 3]; 3], rgb: &mut [f32; 3]) {
    for (v, t) in rgb.iter_mut().zip(tones) {
        let span = t[2] - t[0];
        let mut inten = if span.abs() >= M3D_EPSILON { (*v - t[0]) / span } else { *v - t[0] };
        inten = inten.clamp(0.0, 1.0);
        if t[1].abs() >= M3D_EPSILON {
            inten = inten.powf(1.0 / t[1]);
        }
        *v = inten;
    }
}

/// One LUT entry of `update_color_grading` (Ares `color_grading.cpp:727`):
/// lattice point `(r, g, b)`, each in `0..16`, before the byte store.
pub fn grade_entry(grading: &ColorGrading, r: usize, g: usize, b: usize) -> [f32; 3] {
    let tones = grading.balance.as_ref().map(color_balance_tones);
    grade_lattice(grading, tones.as_ref(), r, g, b)
}

fn grade_lattice(grading: &ColorGrading, tones: Option<&[[f32; 3]; 3]>, r: usize, g: usize, b: usize) -> [f32; 3] {
    let mut c = [r as f32 / 16.0, g as f32 / 16.0, b as f32 / 16.0];
    if grading.enabled {
        if let Some(curves) = &grading.curves {
            c = [curves.samples[0][r & 15], curves.samples[1][g & 15], curves.samples[2][b & 15]];
        }
        if let Some([brightness, contrast]) = grading.brightness_contrast {
            for v in &mut c {
                *v = if brightness < 0.0 { *v * (1.0 + brightness) } else { *v + (1.0 - *v) * brightness };
                *v = (1.0 + contrast) * (*v - 0.5) + 0.5;
            }
        }
        if let Some(tones) = tones {
            color_balance(tones, &mut c);
        }
        let mut hsl = rgb_to_hsl(c[0], c[1], c[2]);
        if let Some([hue, sat, light, vibrance]) = grading.hslv {
            hsl[0] += hue;
            hsl[1] = (hsl[1] + sat).max(0.0);
            hsl[1] *= vibrance_bias(hsl[1], hsl[0]) * vibrance + 1.0;
            hsl[2] += light;
        }
        if let Some([blend, hue, sat, light]) = grading.colorize {
            let orig = hsl;
            hsl[0] = (orig[0] - hue) * (1.0 - blend) + hue;
            hsl[1] = (orig[1] - sat) * (1.0 - blend) + sat;
            let mut lum = (c[0] + c[1] + c[2]) * 0.333;
            if light > 0.0 {
                lum = (1.0 - light) * lum + light;
            } else if light < 0.0 {
                lum *= light + 1.0;
            }
            hsl[2] = (orig[2] - lum) * (1.0 - blend) + lum;
        }
        c = hsl_to_rgb(hsl);
        if let Some(colors) = &grading.selective {
            let mut cmyk = rgb_to_cmyk(c[0], c[1], c[2]);
            selective_color(&mut cmyk, c[0], c[1], c[2], colors);
            c = cmyk_to_rgb(cmyk);
        }
    }
    c.map(|v| v.clamp(0.0, 1.0))
}

/// The 16³ LUT `update_color_grading` writes: index `r + 16·g + 256·b`,
/// each channel `(v·255)` truncated to a byte.
pub fn grading_lut(grading: &ColorGrading) -> Vec<[u8; 3]> {
    let mut out = Vec::with_capacity(4096);
    let tones = grading.balance.as_ref().map(color_balance_tones);
    for b in 0..16 {
        for g in 0..16 {
            for r in 0..16 {
                out.push(grade_lattice(grading, tones.as_ref(), r, g, b).map(|v| (v * 255.0) as u8));
            }
        }
    }
    out
}

/// The CPU twin of the composite's LUT read: the 16³ texture filtered
/// trilinearly at `c·15/16 + 1/32` (`final_composite_base`), so lattice
/// coordinate `c·15`.
#[cfg(any(test, feature = "test-support"))]
pub fn grade(lut: &[[u8; 3]], c: [f32; 3]) -> [f32; 3] {
    let t = c.map(|v| v.clamp(0.0, 1.0) * 15.0);
    let i0 = t.map(|v| (v.floor() as usize).min(15));
    let i1 = i0.map(|i| (i + 1).min(15));
    let f: [f32; 3] = std::array::from_fn(|k| t[k] - t[k].floor());
    let at = |r: usize, g: usize, b: usize| lut.get(r + g * 16 + b * 256).map_or([0.0; 3], |e| e.map(|v| f32::from(v) / 255.0));
    let mix = |a: [f32; 3], b: [f32; 3], t: f32| -> [f32; 3] { std::array::from_fn(|k| a[k] + (b[k] - a[k]) * t) };
    let x00 = mix(at(i0[0], i0[1], i0[2]), at(i1[0], i0[1], i0[2]), f[0]);
    let x10 = mix(at(i0[0], i1[1], i0[2]), at(i1[0], i1[1], i0[2]), f[0]);
    let x01 = mix(at(i0[0], i0[1], i1[2]), at(i1[0], i0[1], i1[2]), f[0]);
    let x11 = mix(at(i0[0], i1[1], i1[2]), at(i1[0], i1[1], i1[2]), f[0]);
    mix(mix(x00, x10, f[1]), mix(x01, x11, f[1]), f[2])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The HSL conversions are each other's inverse on a hue wheel, and the
    /// engine's hue convention holds (red 0°, green 120°, blue 240°).
    #[test]
    fn hsl_round_trips_with_the_engines_hues() {
        assert_eq!(rgb_to_hsl(1.0, 0.0, 0.0), [0.0, 1.0, 0.5]);
        assert!((rgb_to_hsl(0.0, 1.0, 0.0)[0] - 120.0).abs() < 1e-4);
        assert!((rgb_to_hsl(0.0, 0.0, 1.0)[0] - 240.0).abs() < 1e-4);
        for c in [[0.2, 0.5, 0.9], [0.7, 0.1, 0.3], [0.4, 0.4, 0.4]] {
            let back = hsl_to_rgb(rgb_to_hsl(c[0], c[1], c[2]));
            assert!((0..3).all(|k| (back[k] - c[k]).abs() < 1e-4), "{c:?} → {back:?}");
        }
    }

    #[test]
    fn the_grading_lut_follows_update_color_grading() {
        let off = grading_lut(&ColorGrading::OFF);
        assert_eq!(off.len(), 4096);
        assert_eq!(off[15], [239, 0, 0], "r = 15/16, truncated");
        assert_eq!(off[8 + 8 * 16 + 8 * 256], [127; 3]);
        let plain = grading_lut(&ColorGrading { enabled: true, ..ColorGrading::OFF });
        assert!(plain.iter().zip(&off).all(|(a, b)| (0..3).all(|k| a[k].abs_diff(b[k]) <= 1)), "the round trip changes at most a byte");
        let bright = ColorGrading { enabled: true, brightness_contrast: Some([0.5, 0.0]), ..ColorGrading::OFF };
        let grey = 8 + 8 * 16 + 8 * 256;
        assert_eq!(grading_lut(&bright)[grey], [191; 3]);
        let contrast = ColorGrading { enabled: true, brightness_contrast: Some([0.5, 0.5]), ..ColorGrading::OFF };
        assert_eq!(grading_lut(&contrast)[grey], [223; 3], "(1 + 0.5)·(0.75 − 0.5) + 0.5 = 0.875");
        assert_eq!(grading_lut(&ColorGrading { enabled: false, ..bright })[grey], [127; 3], "the control: enable clear");
        // Desaturation by HSLV: a red lattice point loses chroma.
        let grey_out = ColorGrading { enabled: true, hslv: Some([0.0, -1.0, 0.0, 0.0]), ..ColorGrading::OFF };
        let e = grade_entry(&grey_out, 12, 0, 0);
        assert!((e[0] - e[1]).abs() < 1e-5 && (e[1] - e[2]).abs() < 1e-5, "{e:?}");
        // Selective colour's whites push cyan into a bright pixel (less red).
        let mut colors = [[0.0; 4]; 9];
        colors[6] = [0.5, 0.0, 0.0, 0.0];
        let sel = ColorGrading { enabled: true, selective: Some(colors), ..ColorGrading::OFF };
        assert!(grade_entry(&sel, 15, 15, 15)[0] < grade_entry(&ColorGrading { enabled: true, ..ColorGrading::OFF }, 15, 15, 15)[0]);
    }

    /// The CPU twin of the LUT read: the identity LUT gives about `c·15/16`
    /// (the old composite's factor), a graded LUT moves it.
    #[test]
    fn the_lut_read_is_trilinear_at_c_times_15() {
        let off = grading_lut(&ColorGrading::OFF);
        for c in [0.0, 0.3, 0.5, 1.0] {
            let g = grade(&off, [c; 3]);
            assert!((g[0] - c * 15.0 / 16.0).abs() < 2.0 / 255.0, "{c}: {g:?}");
        }
        let bright = grading_lut(&ColorGrading { enabled: true, brightness_contrast: Some([0.5, 0.0]), ..ColorGrading::OFF });
        assert!(grade(&bright, [0.5; 3])[0] > grade(&off, [0.5; 3])[0] + 0.1);
    }
}
