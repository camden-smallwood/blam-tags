//! Wwise signal controls in the units the voice and mixer use: the bank's
//! attenuation tables evaluated at the emitter's distance
//! (`wwise-runtime.md` §5), the cone, the LPF control's cutoff and its
//! two-pole filter (`wwise-dsp.md` §1), and the pitch clamp
//! (m10-graph.md "Pitch").
//!
//! Distances are the world units the session's [`VoiceSpatial`] carries: H4
//! and H2AMP submit their emitter and listener positions untransformed but
//! for the X reflection (wwise.md "Listener, emitters and control inputs"),
//! so the bank curves' X axis is in world units.
//!
//! [`VoiceSpatial`]: blam_sim::sound::sound_commands::VoiceSpatial

use blam_tags::audio::wwise::hirc_records::{Attenuation, CurveScaling, CurveShape, ScaledCurve};

use super::curves::{evaluate, fraction};

/// The voice pitch the resampler accepts, cents either way
/// (`0x141413dc0`, m10-graph.md: "clamps to ±2,400 cents").
pub const PITCH_LIMIT_CENTS: f32 = 2400.0;

/// The attenuation slots of a v88 `AkCurveToUse` row: three volume tables
/// (dry, game-defined auxiliary, user-defined auxiliary), the LPF and the
/// spread. v88 has no high-pass slot.
pub const SLOT_DRY: usize = 0;
pub const SLOT_GAME_WET: usize = 1;
pub const SLOT_USER_WET: usize = 2;
pub const SLOT_LPF: usize = 3;
pub const SLOT_SPREAD: usize = 4;

/// What an attenuation gives a voice at one distance and cone angle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AttenuationOutputs {
    /// Linear amplitude of the direct path (cone included).
    pub dry: f32,
    /// Linear amplitude of the game-defined auxiliary sends.
    pub game_wet: f32,
    /// Linear amplitude of the user-defined auxiliary sends.
    pub user_wet: f32,
    /// LPF control units (0–100), distance and cone merged by maximum.
    pub lpf: f32,
    /// Spread percent, when the attenuation has a spread table.
    pub spread: Option<f32>,
}

impl Default for AttenuationOutputs {
    fn default() -> Self {
        AttenuationOutputs { dry: 1.0, game_wet: 1.0, user_wet: 1.0, lpf: 0.0, spread: None }
    }
}

/// A volume table's amplitude at `x` after the load-time conversion of
/// `wwise-runtime.md` §5 (`0x1413F23C0`): a scale-2 table is shifted by +1
/// and interpolated directly in amplitude; a scale-0 table is interpolated
/// in dB and then converted. A missing table is unity (`0x1413EF7E0`).
///
/// The scale-0 conversion is the exact `10^(dB/20)`, not the fast
/// [`db_to_amplitude`]: the native evaluation of the M10 voice's −18 dB
/// game-auxiliary table gave `.12589252` (`m10-graph.md` "Position",
/// `verify_m10_graph.py`), where the fast conversion gives `.12575`.
pub fn volume_table(curve: Option<&ScaledCurve>, x: f32) -> f32 {
    let Some(curve) = curve else { return 1.0 };
    if curve.points.is_empty() {
        return 1.0;
    }
    match curve.scaling {
        CurveScaling::Db => (evaluate(&curve.points, x) + 1.0).max(0.0),
        _ => {
            let db = evaluate(&curve.points, x);
            if db.is_finite() { 10f32.powf(db.min(200.0) / 20.0) } else if db > 0.0 { 1.0 } else { 0.0 }
        }
    }
}

/// dB to linear amplitude as the H4 and H2AMP middleware computes it
/// (`AkMath` fast `10^(dB/20)`; read from `halo4_tag_test` `0x141395AF0`,
/// `0x14139E710` and their 33 other users of the constant `27866352`; the
/// H2AMP executable carries the same four constants with the same
/// reference counts). In single precision:
/// `x = dB·0.05`; below `−37` silence; else
/// `i = trunc(x·27866352 + 1065353200)`, `m = bits((i & 0x7FFFFF) | 1.0)`,
/// `e = bits(i & 0xFF800000)`,
/// `((m·0.32518977 + 0.020805772)·m + 0.65304345)·e`.
/// An exponent-bit approximation of `2^(x·log2 10)`: within 0.23% of the
/// exact value (0 dB is 0.99904, −6 dB 0.50067). Infinities map to unity
/// (+∞) and silence (−∞, NaN); the input is held to at most +200 dB,
/// inside the integer range of the trick.
pub fn db_to_amplitude(db: f32) -> f32 {
    if !db.is_finite() {
        return if db > 0.0 { 1.0 } else { 0.0 };
    }
    let x = db.clamp(-1000.0, 200.0) * 0.05;
    if x < -37.0 {
        return 0.0;
    }
    let i = (x * 27_866_352.0 + 1_065_353_200.0) as i64 as u32;
    let m = f32::from_bits((i & 0x007f_ffff) + 0x3f80_0000);
    let e = f32::from_bits(i & 0xff80_0000);
    ((m * 0.325_189_77 + 0.020_805_772) * m + 0.653_043_45) * e
}

/// Linear amplitude to dB as the H4 and H2AMP middleware computes it
/// (`AkMath` fast `20·log10`; `halo4_tag_test` `0x1413CDC50`, `0x1413EF2E0`,
/// `0x14141A6D0`): with `m` the mantissa as a float in `[1, 2)`,
/// `y = (m − 1)/(m + 1)`, `ln ≈ 2y + (2/3)y³ + (exponent − 127)·ln 2`,
/// `dB = ln·8.6858902`. Non-positive and non-finite amplitudes (whose bits
/// the native would read as a large negative exponent) and amplitudes
/// below `1e-10` floor at −200 dB.
pub fn amplitude_to_db(a: f32) -> f32 {
    if !(a.is_finite() && a > 1e-10) {
        return -200.0;
    }
    let bits = a.to_bits();
    let m = f32::from_bits((bits & 0x007f_ffff) + 0x3f80_0000);
    let y = (m - 1.0) / (m + 1.0);
    let exponent = ((bits >> 23) & 0xff) as f32 - 127.0;
    ((y * y * y * 0.666_666_7 + (y + y)) + exponent * std::f32::consts::LN_2) * 8.685_89
}

/// A per-listener obstruction or occlusion control as Wwise holds it: a
/// byte, read as `byte·100/255` on the ENVS curves' 0–100 axis
/// (acoustic-dsp.md §4 "H4 shared package"); returned normalized.
fn envs_input(control: f32) -> f32 {
    let c = if control.is_finite() { control.clamp(0.0, 1.0) } else { 0.0 };
    (c * 255.0).round() / 255.0
}

/// The obstruction ENVS graphs of H4's shared package (`sfxbank.pck` bank
/// 1355168291, acoustic-dsp.md §4; loaders `0x1413E7D70` / `0x1413E5420`):
/// the direct-path volume factor `1 − .28985506·Log1(t)` and the LPF
/// control `31·Sine(t)` (Wwise LPF units, not Hz; wwise-dsp.md "31, H4
/// obstruction endpoint"). The bank's ENVS chunk is not read; these are its
/// measured curves. H2AMP's own package was unavailable: the research used
/// H4's chunk for it too.
pub fn envs_obstruction(obstruction: f32) -> (f32, f32) {
    let t = envs_input(obstruction);
    (1.0 - 0.289_855_06 * fraction(t, CurveShape::Log1), 31.0 * fraction(t, CurveShape::Sine))
}

/// The occlusion ENVS graphs (see [`envs_obstruction`]): volume factor
/// `1 − .32367101·SineRecip(t)` (direct and auxiliary paths alike) and the
/// LPF control `24.15459·Exp1(t)` (wwise-dsp.md "24.1545906, H4 occlusion
/// endpoint").
pub fn envs_occlusion(occlusion: f32) -> (f32, f32) {
    let t = envs_input(occlusion);
    (1.0 - 0.323_671 * fraction(t, CurveShape::SineRecip), 24.154_59 * fraction(t, CurveShape::Exp1))
}

/// The cone factor for `angle` radians off the emitter's axis
/// (`wwise-runtime.md` §5): the stored inside/outside angles are full
/// angles, halved; 0 inside, 1 outside, linear between.
pub fn cone_factor(inside_degrees: f32, outside_degrees: f32, angle: f32) -> f32 {
    let inside = (inside_degrees * 0.5).to_radians();
    let outside = (outside_degrees * 0.5).to_radians();
    let angle = angle.abs();
    if !angle.is_finite() || angle <= inside {
        0.0
    } else if angle >= outside || outside <= inside {
        1.0
    } else {
        (angle - inside) / (outside - inside)
    }
}

/// Evaluate an attenuation at `distance` (and, when known, `angle` radians
/// off the emitter's facing): the three volume outputs, the LPF and the
/// spread (`0x1413EF7E0`, `0x1413ED890`). The cone acts on the dry output
/// only, its outside volume scaled by the cone factor; its LPF merges with
/// the distance LPF by maximum (acoustic-dsp.md #34).
pub fn evaluate_attenuation(att: &Attenuation, distance: f32, angle: Option<f32>) -> AttenuationOutputs {
    let x = if distance.is_finite() { distance.max(0.0) } else { 0.0 };
    let mut out = AttenuationOutputs {
        dry: volume_table(att.curve(SLOT_DRY), x),
        game_wet: volume_table(att.curve(SLOT_GAME_WET), x),
        user_wet: volume_table(att.curve(SLOT_USER_WET), x),
        lpf: att.curve(SLOT_LPF).map_or(0.0, |c| evaluate(&c.points, x)),
        spread: att.curve(SLOT_SPREAD).map(|c| evaluate(&c.points, x)),
    };
    if let (Some(cone), Some(angle)) = (att.cone, angle) {
        let f = cone_factor(cone.inside_degrees, cone.outside_degrees, angle);
        out.dry *= db_to_amplitude(cone.outside_volume_db * f);
        out.lpf = out.lpf.max(cone.low_pass * f);
    }
    out.lpf = out.lpf.clamp(0.0, 100.0);
    out
}

/// The attenuation's reach: the last key of its dry table (the "maximum
/// radius" the priority distance offset divides by, `wwise-runtime.md` §6).
pub fn max_radius(att: &Attenuation) -> Option<f32> {
    att.curve(SLOT_DRY).and_then(|c| c.points.last()).map(|p| p.from).filter(|r| r.is_finite() && *r > 0.0)
}

/// The priority with its distance offset: `clamp(base + offset·min(1,
/// d / r), 0, 100)` on the positive-radius path; the base otherwise
/// (`0x1413A9D10`, `wwise-runtime.md` §6).
pub fn priority_at_distance(base: f32, offset: f32, distance: f32, radius: Option<f32>) -> f32 {
    match radius {
        Some(r) if r > 0.0 && distance.is_finite() => (base + offset * (distance.max(0.0) / r).min(1.0)).clamp(0.0, 100.0),
        _ => base,
    }
}

/// One rounding to single precision (the native filter's arithmetic is
/// `float`; `verify_filters.py` `f32`).
#[inline]
fn f(x: f64) -> f32 {
    x as f32
}

/// The cutoff in Hz the LPF control `l` selects, `None` when the filter is
/// bypassed (`l ≤ 0.1`). Below 30: `7000 + (30 − l)·433.3333435`; from 30
/// up the engine's approximate exponential, ported operation by operation
/// from the oracle (`wwise-dsp.md` §1, `0x14141DF60`; `verify_filters.py`
/// `cutoff`: 50 → 1,246.517 Hz, 100 → 16.781 Hz, 30 → about 7,015.96 Hz:
/// no continuity is forced at 30).
pub fn lpf_cutoff_hz(l: f32) -> Option<f32> {
    if !l.is_finite() || l <= 0.1 {
        return None;
    }
    let l = l.min(100.0);
    if l < 30.0 {
        return Some(f(f64::from(f(f64::from(30.0 - l) * f64::from(433.333_34_f32))) + 7000.0));
    }
    let encoded = f(f64::from(f(f64::from(100.0 - l) * f64::from(1_042_939.94_f32))) + 1_065_353_216.0) as u32;
    let a = f32::from_bits((encoded & 0x007f_ffff) + 0x3f80_0000);
    let b = f32::from_bits(encoded & 0xff80_0000);
    let p = f(f64::from(f(f64::from(a) * f64::from(0.325_189_77f32))) + f64::from(0.020_805_772f32));
    let p = f(f64::from(f(f64::from(a) * f64::from(p))) + f64::from(0.653_043_45f32));
    Some(f(f64::from(f(f64::from(p) * f64::from(b))) * f64::from(16.797_443_f32)))
}

/// The two-pole Butterworth low-pass for cutoff `hz` at `rate`
/// (`wwise-dsp.md` §1, `0x1414136F0`): `[b0, b1, b2, r1, r2]` with `r1`,
/// `r2` signed for addition:
/// `y[n] = b0 x[n] + b1 x[n−1] + b2 x[n−2] + r1 y[n−1] + r2 y[n−2]`.
pub fn lowpass_biquad(hz: f32, rate: f32) -> [f32; 5] {
    let ratio = if rate > 0.0 { (hz / rate).clamp(0.0, 0.45) } else { 0.45 };
    let c = 1.0 / (ratio * std::f32::consts::PI).tan().max(f32::MIN_POSITIVE);
    let cc = c * c;
    let q = c * std::f32::consts::SQRT_2;
    let b = 1.0 / (1.0 + q + cc);
    [b, 2.0 * b, b, 2.0 * (cc - 1.0) * b, -((1.0 - q) + cc) * b]
}

/// One channel's filter history (16 bytes per channel natively,
/// `0x141413130`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct BiquadState {
    x1: f32,
    x2: f32,
    y1: f32,
    y2: f32,
}

impl BiquadState {
    /// Filter one sample.
    #[inline]
    pub fn process(&mut self, k: &[f32; 5], x: f32) -> f32 {
        let [b0, b1, b2, r1, r2] = *k;
        let y = b0 * x + b1 * self.x1 + b2 * self.x2 + r1 * self.y1 + r2 * self.y2;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }

    /// Clear the history (`0x1414136A0`).
    pub fn reset(&mut self) {
        *self = BiquadState::default();
    }

    /// Whether every input and output in the history is at most `epsilon`
    /// in magnitude (a filter fed silence has rung out).
    pub fn is_settled(&self, epsilon: f32) -> bool {
        [self.x1, self.x2, self.y1, self.y2].iter().all(|v| v.abs() <= epsilon)
    }
}

/// The LPF control along a block: the engine interpolates the control (not
/// the cutoff) in steps of 128 frames (`wwise-dsp.md` §1: 10 → 90 over
/// 1,024 frames reads 20, 30, … 90). The control at 128-frame step `i` of
/// `steps` from `from` to `to`.
pub fn lpf_control_step(from: f32, to: f32, i: usize, steps: usize) -> f32 {
    if steps == 0 {
        return to;
    }
    from + (to - from) * ((i + 1).min(steps) as f32 / steps as f32)
}

/// Clamp a Wwise voice's pitch to the resampler's range.
pub fn clamp_pitch(cents: f32) -> f32 {
    if cents.is_finite() { cents.clamp(-PITCH_LIMIT_CENTS, PITCH_LIMIT_CENTS) } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::audio::wwise::hirc_records::{Cone, CurveShape, GraphPoint};

    fn p(from: f32, to: f32) -> GraphPoint {
        GraphPoint { from, to, interpolation: CurveShape::Linear }
    }

    /// wwise-dsp.md §1's table: the cutoffs, and the first three impulse
    /// samples of the biquad at 48 kHz.
    #[test]
    fn the_lpf_control_maps_to_the_measured_cutoffs() {
        assert_eq!(lpf_cutoff_hz(0.1), None);
        assert_eq!(lpf_cutoff_hz(0.0), None);
        for (l, hz, first) in [
            (24.154_59_f32, 9533.011f32, [0.204_319_72f32, 0.486_266_02, 0.348_772_26]),
            (31.0, 6434.304, [0.109_391_41, 0.314_136_68, 0.349_388_4]),
            (50.0, 1246.517, [0.005_957, 0.022_458_52, 0.040_981_55]),
            (100.0, 16.781, [0.000_001_204_5, 0.000_004_814_1, 0.000_009_617]),
        ] {
            let got = lpf_cutoff_hz(l).expect("filtered");
            assert!((got - hz).abs() < hz * 1e-4 + 0.01, "{l}: {got} vs {hz}");
            let k = lowpass_biquad(got, 48_000.0);
            let mut s = BiquadState::default();
            let ys: Vec<f32> = (0..3).map(|i| s.process(&k, if i == 0 { 1.0 } else { 0.0 })).collect();
            for (y, want) in ys.iter().zip(first) {
                assert!((y - want).abs() < 2e-6 + want.abs() * 1e-3, "{l}: {ys:?} vs {first:?}");
            }
        }
        // No continuity is forced at 30.
        let at30 = lpf_cutoff_hz(30.0).expect("filtered");
        assert!((at30 - 7015.96).abs() < 1.0, "{at30}");
    }

    #[test]
    fn the_control_moves_in_128_frame_steps() {
        let steps: Vec<f32> = (0..8).map(|i| lpf_control_step(10.0, 90.0, i, 8)).collect();
        assert_eq!(steps, vec![20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0]);
    }

    /// wwise-runtime.md §5: a scale-2 table is +1 linear; a scale-0 table
    /// is dB; a missing table is unity; the cone only touches the dry path.
    #[test]
    fn attenuation_tables_convert_by_their_scaling() {
        let dry = ScaledCurve { scaling: CurveScaling::Db, points: vec![p(0.0, 0.0), p(10.0, -1.0)] };
        let wet = ScaledCurve { scaling: CurveScaling::None, points: vec![p(0.0, -18.0), p(10.0, -38.0)] };
        let lpf = ScaledCurve { scaling: CurveScaling::None, points: vec![p(0.0, 0.0), p(10.0, 50.0)] };
        let att = Attenuation { id: 1, cone: Some(Cone { inside_degrees: 90.0, outside_degrees: 270.0, outside_volume_db: -12.0, low_pass: 40.0 }), curve_to_use: [0, 1, -1, 2, -1], curves: vec![dry, wet, lpf], rtpcs: Vec::new() };
        let near = evaluate_attenuation(&att, 0.0, None);
        assert!((near.dry - 1.0).abs() < 1e-6);
        // −18 dB converted exactly, as the native table evaluation gave it
        // (m10-graph.md "Position": .12589252), not the fast .1257451.
        assert!((near.game_wet - 0.125_892_52).abs() < 2e-6, "−18 dB");
        assert_eq!(near.user_wet, 1.0, "slot −1 is no table, not the last one");
        assert_eq!(near.spread, None);
        let mid = evaluate_attenuation(&att, 5.0, None);
        assert!((mid.dry - 0.5).abs() < 1e-6, "scale-2 interpolates in amplitude");
        assert!((mid.game_wet - 10f32.powf(-28.0 / 20.0)).abs() < 1e-6, "scale-0 interpolates in dB");
        assert!((mid.lpf - 25.0).abs() < 1e-5);
        assert_eq!(evaluate_attenuation(&att, 50.0, None).dry, 0.0);
        // Behind the emitter: outside the 135° half-angle.
        let behind = evaluate_attenuation(&att, 0.0, Some(std::f32::consts::PI));
        assert!((behind.dry - db_to_amplitude(-12.0)).abs() < 1e-5);
        assert!((behind.game_wet - near.game_wet).abs() < 1e-7, "the cone acts on the dry output only");
        assert_eq!(behind.lpf, 40.0);
        assert_eq!(cone_factor(90.0, 270.0, 0.5f32.to_radians()), 0.0);
        assert!((cone_factor(90.0, 270.0, 90f32.to_radians()) - 0.5).abs() < 1e-5);
        assert_eq!(max_radius(&att), Some(10.0));
    }

    #[test]
    fn the_priority_offset_scales_with_distance() {
        assert_eq!(priority_at_distance(50.0, -20.0, 5.0, Some(10.0)), 40.0);
        assert_eq!(priority_at_distance(50.0, -20.0, 50.0, Some(10.0)), 30.0);
        assert_eq!(priority_at_distance(90.0, 40.0, 50.0, Some(10.0)), 100.0);
        assert_eq!(priority_at_distance(50.0, -20.0, 5.0, None), 50.0);
        assert_eq!(clamp_pitch(3000.0), 2400.0);
        assert_eq!(clamp_pitch(-3000.0), -2400.0);
    }

    /// The native fast conversions (`0x141395AF0`, `0x1413CDC50`): within
    /// 0.23% of `10^(dB/20)`, 0 dB slightly under unity, a round trip near
    /// the input, silence under −740 dB.
    #[test]
    fn db_conversion_follows_the_native_approximation() {
        assert!((db_to_amplitude(0.0) - 0.999_039).abs() < 1e-5);
        assert!((db_to_amplitude(-6.0) - 0.500_668_4).abs() < 1e-6);
        assert!((db_to_amplitude(-20.0) - 0.100_229_07).abs() < 1e-7);
        for k in -960..=120 {
            let db = k as f32 / 10.0;
            let exact = 10f32.powf(db / 20.0);
            assert!((db_to_amplitude(db) / exact - 1.0).abs() < 0.0024, "{db}");
        }
        assert_eq!(db_to_amplitude(-800.0), 0.0);
        assert_eq!(amplitude_to_db(1.0), 0.0);
        assert!((amplitude_to_db(0.5) + 6.0206).abs() < 0.01);
        assert!((amplitude_to_db(0.1) + 20.0).abs() < 0.01);
        assert_eq!(amplitude_to_db(0.0), -200.0);
    }

    /// acoustic-dsp.md §4: at full controls the direct path takes both
    /// volume factors (≈ .480292) and the auxiliary paths the occlusion
    /// factor alone (≈ .676329); the LPF endpoints are 31 and 24.15459.
    #[test]
    fn the_envs_curves_match_the_measured_endpoints() {
        let (obstruction, obstruction_lpf) = envs_obstruction(1.0);
        let (occlusion, occlusion_lpf) = envs_occlusion(1.0);
        assert!((obstruction * occlusion - 0.480_292).abs() < 1e-5);
        assert!((occlusion - 0.676_329).abs() < 1e-5);
        assert!((obstruction_lpf - 31.0).abs() < 1e-4);
        assert!((occlusion_lpf - 24.154_59).abs() < 1e-3);
        assert_eq!(envs_obstruction(0.0), (1.0, 0.0));
        assert_eq!(envs_occlusion(0.0).0, 1.0);
    }
}
