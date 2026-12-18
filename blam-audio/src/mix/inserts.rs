//! Wwise bus inserts (spec §8.2; research `effect-chains.md`,
//! `wwise-dsp.md` §3, `master-effects.md`, `flanger.md`, `meter-ducking.md`,
//! `convolution.md`, `control-pcm.md`).
//!
//! A bus with effect slots is a mixer of its own: the voices routed to it
//! (and, for the bus the auxiliary returns reach first, the room returns)
//! are summed into its submix, its slots run in `uFXIndex` order on that one
//! buffer (`0x14140BB40` walks four 40-byte slots; holes do not move the
//! bypass bits), and the result is added into the next mixer up the chain at
//! the bus's own output gain, ramped across the block from the previous gain
//! (`meter-ducking.md` §4: `parent += child × (previous + i·step)`). The
//! master bus's chain (H4: ML1, then the bypassed FutzBox) runs on the
//! world's whole mix before the master gain (`control-pcm.md`: the master
//! parameter applies after the limiter; `master-effects.md`).
//!
//! Bypass: bits `0x01`–`0x08` bypass slots 0–3 and `0x10` every slot. When
//! a slot's bypass first becomes active its reset runs once (latched); a
//! sustained bypass does not reset again, and a bypassed slot does not
//! process (its state, such as the flanger's oscillator phase, holds).
//!
//! What runs, by plug-in:
//!
//! - **Parametric EQ** (`0x00690003`): the measured coefficient designs
//!   (high-pass Butterworth, peaking) and the cascaded biquad recurrence
//!   (`verify_inserts.py` `check_eq`). Verified.
//! - **Peak Limiter** (`0x006E0003`): lookahead delay, linked hard-knee gain
//!   computer and output level as measured (`wwise-dsp.md` §3); its release
//!   curve is a fit. Measured approximation.
//! - **McDSP ML1** (`0x00671003`): its measured delay formula, small-signal
//!   gain and ceiling (`master-effects.md`); knee, mode and recovery are not
//!   characterized. Measured approximation.
//! - **Flanger** (`0x007D0003`): the measured comb (`flanger.md`); the
//!   sine oscillator stands in for the native polynomial (within 0.001).
//! - **Meter** (`0x00810003`): detector and envelope as measured
//!   (`meter-ducking.md` §1); passes audio unchanged and publishes its game
//!   parameter once per control block.
//! - Everything else (FutzBox, Convolution Reverb, a reverb on an ordinary
//!   bus, Gain, Trash Delay, an unknown plug-in) passes the signal unchanged
//!   and is reported, with the reason.
//!
//! The buffers carry the session's layout ([`OutputLayout`]): every effect
//! keeps per-channel state for up to eight channels and runs on the
//! layout's count ([`InsertGraph::set_layout`]). A plug-in whose LFE (or
//! center) processing is off leaves that plane unchanged, as the flanger
//! measured (`flanger.md`: "the final planar LFE channel stayed identical
//! to the input"); ML1 links the LFE into its gain (`surround.md`).

use std::collections::BTreeMap;

use blam_sim::sound::sound_commands::Bus;
use blam_tags::audio::wwise::hirc_records::{BusKind, EqFilterKind, FlangerParams, FxObject, FxParams, HircObject, MeterParams, Ml1Params, ParametricEqParams, PeakLimiterParams, Rtpc, fx_plugin};

use super::bus::{BusGains, Ramp, bus_index};
use super::layout::{OutputLayout, Speaker};
use crate::diagnostics::{CoverageStatus, DspCoverage};
use crate::wwise::graph::WwiseGraph;
use crate::{BLOCK_FRAMES, MAX_MIX_CHANNELS, MIX_RATE};

/// The bypass bit that bypasses every slot.
pub const BYPASS_ALL: u8 = 0x10;

/// dB to amplitude, exact (`10^(dB/20)`): the EQ and flanger output levels
/// (the EQ harness compared the band recurrence alone against the output at
/// 0 dB within 2e-5, so 0 dB is exactly unity there).
fn exact_amplitude(db: f32) -> f32 {
    if db.is_finite() { 10f32.powf(db / 20.0) } else { 0.0 }
}

/// The interleaved channels of `layout` a plug-in processes: all of them,
/// less the LFE when `lfe` is off and the center when `center` is off.
fn processed(layout: OutputLayout, lfe: bool, center: bool) -> [bool; MAX_MIX_CHANNELS] {
    let mut on = [false; MAX_MIX_CHANNELS];
    for (flag, &speaker) in on.iter_mut().zip(layout.speakers()) {
        *flag = match speaker {
            Speaker::LowFrequency => lfe,
            Speaker::FrontCenter => center,
            _ => true,
        };
    }
    on
}

// ---- Parametric EQ ------------------------------------------------------

/// A band's coefficients `[b0, b1, b2, r1, r2]`, the feedback terms signed
/// for addition (`wwise-dsp.md` §1 convention), as `0x14143C250` designs
/// them for the two measured kinds (`verify_inserts.py` `check_eq`):
///
/// - high-pass: `t = tan(ω/2)`, `b = 1/(1 + √2t + t²)`,
///   `[b, −2b, b, 2(1 − t²)b, −(1 − √2t + t²)b]` (Butterworth; Q unused);
/// - peaking: `A = 10^(dB/40)`, `α = sin ω/(2Q)`, `d = 1 + α/A`,
///   `[(1 + αA)/d, −2cos ω/d, (1 − αA)/d, 2cos ω/d, −(1 − α/A)/d]`.
///
/// `None` for the other kinds (low-pass, band-pass, notch, shelves): their
/// designs were not measured, so the band passes its input unchanged.
pub fn eq_band_coefficients(kind: EqFilterKind, gain_db: f32, frequency_hz: f32, q: f32, rate: f32) -> Option<[f32; 5]> {
    // A guard against degenerate data, not a measured clamp.
    let f = f64::from(if frequency_hz.is_finite() { frequency_hz.clamp(1.0, rate * 0.49) } else { 1000.0 });
    let omega = std::f64::consts::TAU * f / f64::from(rate);
    match kind {
        EqFilterKind::HighPass => {
            let t = (omega / 2.0).tan();
            let s = std::f64::consts::SQRT_2;
            let b = 1.0 / (1.0 + s * t + t * t);
            Some([b as f32, (-2.0 * b) as f32, b as f32, (2.0 * (1.0 - t * t) * b) as f32, (-(1.0 - s * t + t * t) * b) as f32])
        }
        EqFilterKind::PeakingEq => {
            let a = 10f64.powf(f64::from(if gain_db.is_finite() { gain_db } else { 0.0 }) / 40.0);
            let q = f64::from(if q.is_finite() && q > 0.0 { q } else { 1.0 });
            let alpha = omega.sin() / (2.0 * q);
            let d = 1.0 + alpha / a;
            let c = omega.cos();
            Some([((1.0 + alpha * a) / d) as f32, (-2.0 * c / d) as f32, ((1.0 - alpha * a) / d) as f32, (2.0 * c / d) as f32, (-(1.0 - alpha / a) / d) as f32])
        }
        _ => None,
    }
}

/// The Parametric EQ: three bands in series, each a biquad with its own
/// per-channel history, then the output level.
#[derive(Debug, Clone)]
pub struct ParametricEq {
    params: ParametricEqParams,
    coefficients: [Option<[f32; 5]>; 3],
    /// Per band and channel: `x1, x2, y1, y2`.
    history: [[[f32; 4]; MAX_MIX_CHANNELS]; 3],
    output: f32,
    rate: f32,
    layout: OutputLayout,
}

impl ParametricEq {
    pub fn new(params: ParametricEqParams, rate: u32) -> Self {
        let mut eq = ParametricEq { params, coefficients: [None; 3], history: [[[0.0; 4]; MAX_MIX_CHANNELS]; 3], output: 1.0, rate: rate as f32, layout: OutputLayout::Stereo };
        eq.design();
        eq
    }

    fn design(&mut self) {
        for (c, band) in self.coefficients.iter_mut().zip(self.params.bands) {
            *c = if band.enabled { eq_band_coefficients(band.kind, band.gain_db, band.frequency_hz, band.q, self.rate) } else { None };
        }
        self.output = exact_amplitude(self.params.output_db);
    }

    /// Whether an enabled band has a kind whose design is not measured.
    pub fn has_unmeasured_band(&self) -> bool {
        self.params.bands.iter().zip(&self.coefficients).any(|(b, c)| b.enabled && c.is_none())
    }

    fn process(&mut self, buf: &mut [f32], frames: usize) {
        let ch = self.layout.channels();
        let on = processed(self.layout, self.params.process_lfe, true);
        for (k, hist) in self.coefficients.iter().zip(self.history.iter_mut()) {
            let Some([b0, b1, b2, r1, r2]) = *k else { continue };
            for i in 0..frames {
                for (c, h) in hist.iter_mut().enumerate().take(ch) {
                    if !on[c] {
                        continue;
                    }
                    let Some(s) = buf.get_mut(i * ch + c) else { continue };
                    let x = *s;
                    let y = b0 * x + b1 * h[0] + b2 * h[1] + r1 * h[2] + r2 * h[3];
                    *h = [x, h[0], y, h[2]];
                    *s = y;
                }
            }
        }
        if self.output != 1.0 {
            for (k, s) in buf.iter_mut().take(frames * ch).enumerate() {
                if on[k % ch] {
                    *s *= self.output;
                }
            }
        }
    }

    /// Bypass entered: the history clears (`wwise-dsp.md` §3: re-enabling
    /// matched a fresh instance).
    fn reset(&mut self) {
        self.history = [[[0.0; 4]; MAX_MIX_CHANNELS]; 3];
    }

    /// A plug-in RTPC write. Parameter ids are `5·band + field` (type,
    /// gain, frequency, Q, on), then 15 output level and 16 LFE: the
    /// measured targets 6 and 11 are bands 2 and 3's gains
    /// (`meter-ducking.md` §2, `effect-chains.md` Meter loop).
    fn set_parameter(&mut self, id: u32, value: f32) {
        let (band, field) = ((id / 5) as usize, id % 5);
        match (self.params.bands.get_mut(band), id) {
            (_, 15) => self.params.output_db = value,
            (_, 16) => self.params.process_lfe = value != 0.0,
            (Some(b), _) => match field {
                0 => b.kind = EqFilterKind::from_raw(value as u32),
                1 => b.gain_db = value,
                2 => b.frequency_hz = value,
                3 => b.q = value,
                _ => b.enabled = value != 0.0,
            },
            (None, _) => return,
        }
        self.design();
    }
}

// ---- Peak Limiter -------------------------------------------------------

/// The Wwise Peak Limiter (`0x141452B20` load, `0x141452EC0` delay,
/// `0x141452BF0` process; `wwise-dsp.md` §3):
///
/// - the output is the input delayed by the lookahead (`.01 s` → first
///   output at sample 480);
/// - the gain is computed from the undelayed input (the quiet channel of a
///   linked pair dropped at 5,120, before the loud input arrived at 5,600):
///   above the threshold the level is reduced by `(L − T)(1 − 1/ratio)` dB
///   (bus `3331757876`: −2 dBFS over −6 at ratio 18.8 gave .3024099 =
///   .4672856 × 10^(−3.787/20));
/// - the gain runs through the engine's fast dB conversions
///   ([`amplitude_to_db`](crate::wwise::dsp::amplitude_to_db) of the level,
///   [`db_to_amplitude`](crate::wwise::dsp::db_to_amplitude) of the
///   reduction, so an unreduced gain is `.9990389`, the fast 0 dB), the
///   output level is the exact `10^(dB/20)`: `.4677351 × .9990389 =
///   .4672856` before (−6.6 dB), `1 × .9990389` for the 0 dB bus
///   `4220180592`, and the fast conversions put the plateau at `.3024099`
///   where exact ones give `.30244`;
/// - linked: one gain for every channel (the measured gain ratios matched).
///
/// The attack is instant and held for the lookahead. The release is an
/// approximation: the gain recovers toward its target with a time constant
/// of half the release time, which puts the `3331757876` probes (release
/// .25 s) at .4348 and .4661 against the measured .4340713 and .4658072
/// (20,000 and 40,000). The native recovery (`0x141453040`…`0x141453D30`)
/// was not characterized.
#[derive(Debug, Clone)]
pub struct PeakLimiter {
    params: PeakLimiterParams,
    delay: Vec<[f32; MAX_MIX_CHANNELS]>,
    at: usize,
    gain: [f32; MAX_MIX_CHANNELS],
    hold: [usize; MAX_MIX_CHANNELS],
    output: f32,
    release_coef: f32,
    rate: f32,
    layout: OutputLayout,
}

impl PeakLimiter {
    pub fn new(params: PeakLimiterParams, rate: u32) -> Self {
        let mut l = PeakLimiter { params, delay: Vec::new(), at: 0, gain: [1.0; MAX_MIX_CHANNELS], hold: [0; MAX_MIX_CHANNELS], output: 1.0, release_coef: 1.0, rate: rate as f32, layout: OutputLayout::Stereo };
        l.configure();
        l
    }

    fn configure(&mut self) {
        let lookahead = if self.params.lookahead_s.is_finite() { self.params.lookahead_s.clamp(0.0, 1.0) } else { 0.0 };
        let len = (lookahead * self.rate).round() as usize;
        if self.delay.len() != len {
            self.delay = vec![[0.0; MAX_MIX_CHANNELS]; len];
            self.at = 0;
        }
        self.output = if self.params.output_db.is_finite() { 10f32.powf(self.params.output_db.min(200.0) / 20.0) } else if self.params.output_db > 0.0 { 1.0 } else { 0.0 };
        let tau = if self.params.release_s.is_finite() { (self.params.release_s * 0.5).max(1e-4) } else { 0.125 };
        self.release_coef = 1.0 - (-1.0 / (tau * self.rate)).exp();
    }

    /// The static gain for a linear level.
    fn target(&self, level: f32) -> f32 {
        let over = crate::wwise::dsp::amplitude_to_db(level) - self.params.threshold_db;
        let ratio = if self.params.ratio.is_finite() && self.params.ratio >= 1.0 { self.params.ratio } else { 1.0 };
        let reduction = if over > 0.0 { over * (1.0 - 1.0 / ratio) } else { 0.0 };
        crate::wwise::dsp::db_to_amplitude(-reduction)
    }

    /// Runs on the layout's channels; with LFE processing off the LFE plane
    /// passes unchanged and does not drive the linked gain.
    fn process(&mut self, buf: &mut [f32], frames: usize) {
        let d = self.delay.len();
        let ch = self.layout.channels();
        let on = processed(self.layout, self.params.process_lfe, true);
        for i in 0..frames {
            let mut x = [0.0f32; MAX_MIX_CHANNELS];
            for (c, v) in x.iter_mut().enumerate().take(ch) {
                *v = buf.get(i * ch + c).copied().unwrap_or(0.0);
            }
            let targets: [f32; MAX_MIX_CHANNELS] = if self.params.channel_link {
                let t = self.target(x.iter().zip(&on).filter(|(_, o)| **o).fold(0.0f32, |m, (v, _)| m.max(v.abs())));
                [t; MAX_MIX_CHANNELS]
            } else {
                std::array::from_fn(|c| self.target(x[c].abs()))
            };
            for c in 0..ch {
                if targets[c] <= self.gain[c] {
                    self.gain[c] = targets[c];
                    self.hold[c] = d;
                } else if self.hold[c] > 0 {
                    self.hold[c] -= 1;
                } else {
                    self.gain[c] += (targets[c] - self.gain[c]) * self.release_coef;
                }
            }
            let delayed = if d == 0 {
                x
            } else {
                let out = self.delay[self.at];
                self.delay[self.at] = x;
                self.at = (self.at + 1) % d;
                out
            };
            for c in 0..ch {
                if !on[c] {
                    continue;
                }
                if let Some(s) = buf.get_mut(i * ch + c) {
                    *s = delayed[c] * self.gain[c] * self.output;
                }
            }
        }
    }

    fn reset(&mut self) {
        self.delay.fill([0.0; MAX_MIX_CHANNELS]);
        self.at = 0;
        self.gain = [1.0; MAX_MIX_CHANNELS];
        self.hold = [0; MAX_MIX_CHANNELS];
    }

    /// A plug-in RTPC write: ids in layout order (0 threshold — the
    /// measured Meter target, `meter-ducking.md` §2 — then ratio,
    /// lookahead, release, output level).
    fn set_parameter(&mut self, id: u32, value: f32) {
        match id {
            0 => self.params.threshold_db = value,
            1 => self.params.ratio = value,
            2 => self.params.lookahead_s = value,
            3 => self.params.release_s = value,
            4 => self.params.output_db = value,
            _ => return,
        }
        self.configure();
    }
}

// ---- McDSP ML1 ----------------------------------------------------------

/// ML1's delay at `rate` (`0x1400038C0` → `0x1400077A0`): two products
/// truncated separately, `int(f32(0.00085)·rate) + int(f32(0.000325)·rate)`
/// (37, 51, 55, 112 frames at 32, 44.1, 48, 96 kHz; master-effects.md).
pub fn ml1_delay_frames(rate: u32) -> usize {
    let r = rate as f32;
    (0.000_85f32 * r) as usize + (0.000_325f32 * r) as usize
}

/// The release rate of the ML1 stand-in, dB per second: a fit to the three
/// first-recovery probes of `master-effects.md` "Level step" (mode 3;
/// release 10, 80, 500 ms recovered 1.54, 1.16, 0.48 dB in the 36 ms after
/// the hold), `9000 / (release_ms + 202)`. Not the native recovery
/// (`0x140003B70`, `0x140003C40` were not characterized).
pub fn ml1_release_db_per_second(release_ms: f32) -> f32 {
    let r = if release_ms.is_finite() { release_ms.clamp(1.0, 5000.0) } else { 80.0 };
    9000.0 / (r + 202.0)
}

/// McDSP ML1, the Halo 4 master limiter (master-effects.md): a linked
/// lookahead limiter delaying by [`ml1_delay_frames`] (55 at 48 kHz). Its
/// small-signal gain is `10^((ceiling − max(threshold, −24) − 0.01)/20)`
/// (input 0.01, ceiling 0, thresholds −24/−30/−36 all gave 0.15830696; the
/// authored −0.1 / 0 turns a 0.5 impulse into 0.49370781), and the output
/// peaks at the ceiling less 0.01 dB (2.0 in → 0.987343; ceiling −6 →
/// 0.500574). The attack is instant and held for the delay; the release
/// moves linearly in dB ([`ml1_release_db_per_second`]). The knee (`0x140007810`)
/// and the mode are not modeled. Its reset does not clear history (both
/// McDSP resets return without clearing), so a temporary bypass resumes
/// with the old delay line.
#[derive(Debug, Clone)]
pub struct Ml1 {
    params: Ml1Params,
    delay: Vec<[f32; MAX_MIX_CHANNELS]>,
    at: usize,
    gain_db: f32,
    hold: usize,
    makeup: f32,
    ceiling: f32,
    release_step_db: f32,
    rate: u32,
    layout: OutputLayout,
}

impl Ml1 {
    pub fn new(params: Ml1Params, rate: u32) -> Self {
        let mut m = Ml1 { params, delay: vec![[0.0; MAX_MIX_CHANNELS]; ml1_delay_frames(rate)], at: 0, gain_db: 0.0, hold: 0, makeup: 1.0, ceiling: 1.0, release_step_db: 0.0, rate, layout: OutputLayout::Stereo };
        m.configure();
        m
    }

    fn configure(&mut self) {
        let clamp = |v: f32, lo: f32, hi: f32, out: f32| if v.is_finite() && (lo..=hi).contains(&v) { v } else { out };
        // Out-of-range replacements as the native setter makes them
        // (master-effects.md "ML1 controls").
        let ceiling = clamp(self.params.ceiling_db, -36.0, 0.0, 0.0);
        let threshold = clamp(self.params.threshold_db, -36.0, 0.0, 0.0);
        let release = clamp(self.params.release_ms, 1.0, 5000.0, 10.0);
        self.makeup = 10f32.powf((ceiling - threshold.max(-24.0) - 0.01) / 20.0);
        self.ceiling = 10f32.powf((ceiling - 0.01) / 20.0);
        self.release_step_db = ml1_release_db_per_second(release) / self.rate.max(1) as f32;
    }

    /// Every channel of the layout, the LFE included, drives one linked
    /// gain (`surround.md` "Linked dynamics": the ratio was 0.49367 on every
    /// channel whether front left or the LFE drove the overload).
    fn process(&mut self, buf: &mut [f32], frames: usize) {
        let d = self.delay.len();
        let ch = self.layout.channels();
        for i in 0..frames {
            let mut x = [0.0f32; MAX_MIX_CHANNELS];
            for (c, v) in x.iter_mut().enumerate().take(ch) {
                *v = buf.get(i * ch + c).copied().unwrap_or(0.0);
            }
            let level = x.iter().fold(0.0f32, |m, v| m.max(v.abs())) * self.makeup;
            let target = if level > self.ceiling { 20.0 * (self.ceiling / level).log10() } else { 0.0 };
            if target <= self.gain_db {
                self.gain_db = target;
                self.hold = d;
            } else if self.hold > 0 {
                self.hold -= 1;
            } else {
                self.gain_db = (self.gain_db + self.release_step_db).min(target);
            }
            let delayed = if d == 0 {
                x
            } else {
                let out = self.delay[self.at];
                self.delay[self.at] = x;
                self.at = (self.at + 1) % d;
                out
            };
            let g = self.makeup * 10f32.powf(self.gain_db / 20.0);
            for (c, &d) in delayed.iter().enumerate().take(ch) {
                if let Some(s) = buf.get_mut(i * ch + c) {
                    *s = d * g;
                }
            }
        }
    }

    /// Parameter ids 0 ceiling, 1 threshold, 2 knee, 3 release, 4 mode.
    fn set_parameter(&mut self, id: u32, value: f32) {
        match id {
            0 => self.params.ceiling_db = value,
            1 => self.params.threshold_db = value,
            2 => self.params.knee_percent = value,
            3 => self.params.release_ms = value,
            4 => self.params.mode = value.max(0.0) as u32,
            _ => return,
        }
        self.configure();
    }
}

// ---- Flanger ------------------------------------------------------------

/// The flanger's delay sizes at `rate` (flanger.md "Delay and impulse"):
/// the base delay truncated to frames and rounded up to a multiple of four
/// (14.9 ms → 715 → 716), the modulation scale `floor(base × depth)`
/// rounded down to a multiple of four (180), and the ring `2·base + 1024`
/// (2,456).
pub fn flanger_sizes(delay_ms: f32, depth: f32, rate: u32) -> (usize, usize, usize) {
    let d = if delay_ms.is_finite() { (delay_ms.max(0.0) * 0.001 * rate as f32) as usize } else { 0 };
    let base = d.div_ceil(4) * 4;
    let scale = ((base as f32 * depth.clamp(0.0, 1.0)).floor() as usize) / 4 * 4;
    (base, scale, 2 * base + 1024)
}

/// The Wwise Flanger (`0x14144C610`, delay `0x14144EA40`; flanger.md). Per
/// channel, with `w` the write index, `m` the oscillator sample:
///
/// ```text
/// tap = linear_read(w − base + scale·m)
/// ring[w] = x + feedback·tap
/// y = (dry·ring[w] + feedforward·tap) · output
/// out = x + (y − x) · wet/100
/// ```
///
/// The oscillator is `depth·sin(phase + 2π·f·(i+1)/rate)` (the native
/// polynomial matched within 0.000915), from the phase offset on the left
/// and offset + spread on the right (68°, 183°). It advances per sample, so
/// the output does not depend on the render call size (128/256/1,024
/// identical). Reset (bypass entered) clears the delay lines and the write
/// cursor and keeps the phase; a bypassed flanger does not advance it.
#[derive(Debug, Clone)]
pub struct Flanger {
    params: FlangerParams,
    base: usize,
    scale: usize,
    rings: [Vec<f32>; MAX_MIX_CHANNELS],
    w: usize,
    /// Oscillator phase per channel, radians.
    phase: [f64; MAX_MIX_CHANNELS],
    step: f64,
    depth: f32,
    output: f32,
    layout: OutputLayout,
}

/// Each interleaved channel's share of the flanger's phase spread on
/// `layout` (`flanger.md` "Modulation and channel selection": initial
/// phases in processed plane order, stereo 68°, 183°; 5.1 68°, 125.5°,
/// 96.75°, 125.5°, 183°; 7.1 adds 96.75°, 154.25°, for offset 68° and
/// spread 115°). The planes are Wwise's order, front left, front right,
/// center, then the back and side pairs, LFE last (`surround.md`: the 5.1
/// interleaver reads planes 0, 1, 2, 5, 3, 4), so on the interleaved
/// layout the LFE's entry is unused. Quad was not measured: it takes the
/// 5.1 shares of its four speakers.
fn flanger_phase_shares(layout: OutputLayout) -> [f64; MAX_MIX_CHANNELS] {
    let mut shares = [0.0; MAX_MIX_CHANNELS];
    let table: &[f64] = match layout {
        OutputLayout::Stereo => &[0.0, 1.0],
        OutputLayout::Quad => &[0.0, 0.5, 0.5, 1.0],
        OutputLayout::Surround51 => &[0.0, 0.5, 0.25, 0.0, 0.5, 1.0],
        OutputLayout::Surround71 => &[0.0, 0.5, 0.25, 0.0, 0.5, 1.0, 0.25, 0.75],
    };
    for (s, &t) in shares.iter_mut().zip(table) {
        *s = t;
    }
    shares
}

impl Flanger {
    pub fn new(params: FlangerParams, rate: u32) -> Self {
        let depth = params.mod_depth_percent / 100.0;
        let (base, scale, ring) = flanger_sizes(params.delay_ms, depth, rate);
        let step = std::f64::consts::TAU * f64::from(params.lfo_hz) / f64::from(rate.max(1));
        let mut f = Flanger { params, base, scale, rings: std::array::from_fn(|_| vec![0.0; ring]), w: 0, phase: [0.0; MAX_MIX_CHANNELS], step, depth: depth.clamp(0.0, 1.0), output: exact_amplitude(params.output_db), layout: OutputLayout::Stereo };
        f.set_phases();
        f
    }

    /// The oscillators' initial phases on the layout
    /// ([`flanger_phase_shares`]).
    fn set_phases(&mut self) {
        let p0 = f64::from(self.params.phase_offset_deg).to_radians();
        let spread = f64::from(self.params.phase_spread_deg).to_radians();
        let shares = flanger_phase_shares(self.layout);
        self.phase = std::array::from_fn(|c| p0 + spread * shares[c]);
    }

    /// Runs on the layout's full-range channels; the LFE (and the center,
    /// when its processing is off) passes unchanged (`flanger.md`).
    fn process(&mut self, buf: &mut [f32], frames: usize) {
        let len = self.rings[0].len();
        if len == 0 {
            return;
        }
        let ch = self.layout.channels();
        let on = processed(self.layout, self.params.process_lfe, self.params.process_center);
        let mix = self.params.wet_dry_percent / 100.0;
        for i in 0..frames {
            for c in 0..ch {
                if !on[c] {
                    continue;
                }
                self.phase[c] += self.step;
                let m = if self.params.enable_lfo { self.depth * self.phase[c].sin() as f32 } else { 0.0 };
                let Some(s) = buf.get_mut(i * ch + c) else { continue };
                let ring = &mut self.rings[c];
                let pos = (self.w + len) as f32 - self.base as f32 + self.scale as f32 * m;
                let pos = pos.max(0.0);
                let k = pos.floor();
                let frac = pos - k;
                let k = k as usize;
                let tap = ring[k % len] * (1.0 - frac) + ring[(k + 1) % len] * frac;
                let x = *s;
                ring[self.w] = x + self.params.feedback * tap;
                let y = (self.params.dry * ring[self.w] + self.params.feedforward * tap) * self.output;
                *s = x + (y - x) * mix;
            }
            self.w = (self.w + 1) % len;
        }
        // Keep the phase bounded without changing the sine.
        for p in &mut self.phase {
            *p %= std::f64::consts::TAU;
        }
    }

    fn reset(&mut self) {
        for r in &mut self.rings {
            r.fill(0.0);
        }
        self.w = 0;
    }
}

// ---- Meter --------------------------------------------------------------

/// The Wwise Meter (`0x14144FD50` process, `0x14144F850` detector,
/// `0x14144F3C0` envelope; meter-ducking.md §1, `verify_meter.py`
/// `Envelope`). It passes audio unchanged. Each control block its detector
/// reads the block (mode 0: the greatest absolute sample; mode 1: the
/// square root of the largest channel mean square), converts to dB and
/// clamps to the range (silence is the floor); the envelope then moves in
/// dB, attack and release in seconds per 10 dB over `dt = capacity / rate`,
/// with the eight-slot hold history.
#[derive(Debug, Clone)]
pub struct Meter {
    params: MeterParams,
    peak: f32,
    sum_squares: [f64; MAX_MIX_CHANNELS],
    count: usize,
    out: f32,
    held: f32,
    age: f32,
    history: [f32; 8],
    /// Interleaved channels of the buffers it reads.
    channels: usize,
}

impl Meter {
    pub fn new(params: MeterParams) -> Self {
        let lo = params.min_db;
        Meter { params, peak: 0.0, sum_squares: [0.0; MAX_MIX_CHANNELS], count: 0, out: lo, held: lo, age: 0.0, history: [lo; 8], channels: 2 }
    }

    fn process(&mut self, buf: &[f32], frames: usize) {
        let ch = self.channels.clamp(1, MAX_MIX_CHANNELS);
        for i in 0..frames {
            for c in 0..ch {
                let v = buf.get(i * ch + c).copied().unwrap_or(0.0);
                self.peak = self.peak.max(v.abs());
                self.sum_squares[c] += f64::from(v) * f64::from(v);
            }
        }
        self.count += frames;
    }

    /// The detector's level for the frames seen since the last step, dB.
    fn level(&self) -> f32 {
        let amp = if self.params.mode == 0 {
            self.peak
        } else if self.count > 0 {
            self.sum_squares.iter().fold(0.0f64, |m, s| m.max(*s / self.count as f64)).sqrt() as f32
        } else {
            0.0
        };
        let (lo, hi) = (self.params.min_db, self.params.max_db.max(self.params.min_db));
        if amp > 0.0 { (20.0 * amp.log10()).clamp(lo, hi) } else { lo }
    }

    /// One envelope update over `frames` of capacity at `rate`; returns the
    /// value to publish.
    pub fn step(&mut self, frames: usize, rate: u32) -> f32 {
        let level = self.level();
        self.peak = 0.0;
        self.sum_squares = [0.0; MAX_MIX_CHANNELS];
        self.count = 0;
        self.step_level(level, frames, rate)
    }

    fn step_level(&mut self, level: f32, frames: usize, rate: u32) -> f32 {
        let MeterParams { min_db: lo, attack_s: attack, hold_s: hold, release_s: release, .. } = self.params;
        let dt = frames as f32 / rate.max(1) as f32;
        if level > self.out {
            self.age = 0.0;
            self.history = [lo; 8];
            let inc = if attack > 0.0 { 10.0 * (frames as f32 / (rate as f32 * attack)) } else { f32::INFINITY };
            self.out = level.min(self.out + inc);
            self.held = self.out;
        } else {
            self.age += dt;
            if self.age < hold {
                let slot = ((self.age / hold) * 8.0 + 0.5) as usize;
                if let Some(h) = slot.checked_sub(1).and_then(|s| self.history.get_mut(s)) {
                    *h = h.max(level);
                }
                self.held = self.held.max(level);
            } else {
                // Newest wins ties between history slots; the current input
                // wins outright only when strictly greater.
                let mut best = (level, None::<usize>);
                for (i, &y) in self.history.iter().enumerate() {
                    if y >= best.0 {
                        best = (y, Some(i));
                    }
                }
                self.held = best.0;
                let index = best.1.unwrap_or(8);
                self.age = (8 - index) as f32 * (hold * (1.0 / 9.0));
                let mut next = [lo; 8];
                for (n, v) in self.history.iter().skip(index + 1).enumerate() {
                    next[n] = *v;
                }
                self.history = next;
            }
            let dec = if release > 0.0 { 10.0 * (dt / release) } else { f32::INFINITY };
            self.out = self.held.max(self.out - dec);
        }
        self.out
    }

    fn reset(&mut self) {
        let channels = self.channels;
        *self = Meter::new(self.params);
        self.channels = channels;
    }

    pub fn value(&self) -> f32 {
        self.out
    }

    pub fn game_parameter(&self) -> u32 {
        self.params.game_parameter
    }
}

// ---- Slots and chains ---------------------------------------------------

/// One insert's processor.
#[derive(Debug, Clone)]
pub enum Effect {
    Eq(Box<ParametricEq>),
    Limiter(Box<PeakLimiter>),
    Ml1(Box<Ml1>),
    Flanger(Box<Flanger>),
    Meter(Box<Meter>),
    /// Not run: the signal passes unchanged (the reason says why).
    PassThrough { reason: &'static str },
}

impl Effect {
    /// The processor for a plug-in and its decoded parameters.
    pub fn new(plugin_id: u32, params: Option<FxParams>, rate: u32) -> Self {
        match (plugin_id, params) {
            (_, Some(FxParams::ParametricEq(p))) => Effect::Eq(Box::new(ParametricEq::new(p, rate))),
            (_, Some(FxParams::PeakLimiter(p))) => Effect::Limiter(Box::new(PeakLimiter::new(p, rate))),
            (_, Some(FxParams::Ml1(p))) => Effect::Ml1(Box::new(Ml1::new(p, rate))),
            (_, Some(FxParams::Flanger(p))) if p.waveform == 0 => Effect::Flanger(Box::new(Flanger::new(p, rate))),
            (_, Some(FxParams::Flanger(_))) => Effect::PassThrough { reason: "only the sine oscillator (waveform 0) was measured (flanger.md)" },
            (_, Some(FxParams::Meter(p))) => Effect::Meter(Box::new(Meter::new(p))),
            (fx_plugin::MCDSP_FUTZBOX, _) => Effect::PassThrough { reason: "the FutzBox section kernels (0x14000A210…0x14000EC60) are not characterized; it passes dry (master-effects.md)" },
            (fx_plugin::CONVOLUTION_REVERB, _) => Effect::PassThrough { reason: "not registered in the H4 / H2AMP builds: the bus mixes with an empty slot, 96/96 blocks unchanged (convolution.md)" },
            (fx_plugin::ROOMVERB | fx_plugin::MATRIX_REVERB, _) => Effect::PassThrough { reason: "a reverb on an ordinary bus is not run (the auxiliary returns go through the world's room)" },
            (fx_plugin::GAIN, _) => Effect::PassThrough { reason: "no bus references the Gain preset (effect-chains.md); not run" },
            (fx_plugin::TRASH_DELAY, _) => Effect::PassThrough { reason: "iZotope Trash Delay is not measured; not run" },
            (fx_plugin::PARAMETRIC_EQ | fx_plugin::PEAK_LIMITER | fx_plugin::MCDSP_ML1 | fx_plugin::FLANGER | fx_plugin::METER, None) => Effect::PassThrough { reason: "its parameter block is shorter than its layout" },
            _ => Effect::PassThrough { reason: "unknown plug-in; not run" },
        }
    }

    fn process(&mut self, buf: &mut [f32], frames: usize) {
        match self {
            Effect::Eq(e) => e.process(buf, frames),
            Effect::Limiter(l) => l.process(buf, frames),
            Effect::Ml1(m) => m.process(buf, frames),
            Effect::Flanger(f) => f.process(buf, frames),
            Effect::Meter(m) => m.process(buf, frames),
            Effect::PassThrough { .. } => {}
        }
    }

    /// Run on `layout`'s channels from the next buffer. A change clears
    /// what the effect held (its delay lines and histories meant the old
    /// channels); a flanger restarts its oscillators at the layout's
    /// measured phases.
    fn set_layout(&mut self, layout: OutputLayout) {
        match self {
            Effect::Eq(e) if e.layout != layout => {
                e.layout = layout;
                e.reset();
            }
            Effect::Limiter(l) if l.layout != layout => {
                l.layout = layout;
                l.reset();
            }
            Effect::Ml1(m) if m.layout != layout => {
                m.layout = layout;
                m.delay.fill([0.0; MAX_MIX_CHANNELS]);
                m.at = 0;
            }
            Effect::Flanger(f) if f.layout != layout => {
                f.layout = layout;
                f.reset();
                f.set_phases();
            }
            Effect::Meter(m) => m.channels = layout.channels(),
            _ => {}
        }
    }

    /// The reset a newly bypassed slot gets once.
    fn reset(&mut self) {
        match self {
            Effect::Eq(e) => e.reset(),
            Effect::Limiter(l) => l.reset(),
            // McDSP resets return success without clearing history.
            Effect::Ml1(_) | Effect::PassThrough { .. } => {}
            Effect::Flanger(f) => f.reset(),
            Effect::Meter(m) => m.reset(),
        }
    }

    fn set_parameter(&mut self, id: u32, value: f32) {
        if !value.is_finite() {
            return;
        }
        match self {
            Effect::Eq(e) => e.set_parameter(id, value),
            Effect::Limiter(l) => l.set_parameter(id, value),
            Effect::Ml1(m) => m.set_parameter(id, value),
            _ => {}
        }
    }

    /// How faithfully it runs, and why.
    pub fn coverage(&self) -> (CoverageStatus, &'static str) {
        match self {
            Effect::Eq(e) if e.has_unmeasured_band() => (CoverageStatus::MeasuredApproximation, "Parametric EQ: high-pass and peaking bands as designed natively (verify_inserts.py); other band kinds are unmeasured and pass unchanged"),
            Effect::Eq(_) => (CoverageStatus::Verified, "Parametric EQ: the native high-pass / peaking designs and biquad recurrence (wwise-dsp.md §3)"),
            Effect::Limiter(_) => (CoverageStatus::MeasuredApproximation, "Peak Limiter: measured lookahead, linked static curve and output level; release fitted (wwise-dsp.md §3)"),
            Effect::Ml1(_) => (CoverageStatus::MeasuredApproximation, "McDSP ML1: measured delay (55 frames at 48 kHz), small-signal gain and ceiling; knee, mode and recovery not characterized (master-effects.md)"),
            Effect::Flanger(_) => (CoverageStatus::MeasuredApproximation, "Flanger: the measured comb, delay sizes and bypass reset; a sine for the native oscillator polynomial (flanger.md)"),
            Effect::Meter(_) => (CoverageStatus::Verified, "Meter: the measured detector and envelope, published once per control block (meter-ducking.md §1)"),
            Effect::PassThrough { reason } => (CoverageStatus::Bypassed, reason),
        }
    }
}

/// One populated slot of a chain.
#[derive(Debug, Clone)]
pub struct InsertSlot {
    /// `uFXIndex` (0–3): the bypass bit it reads.
    pub index: u8,
    pub fx_id: u32,
    pub plugin_id: u32,
    pub effect: Effect,
    /// Plug-in RTPCs on the effect object (absolute plug-in values).
    pub rtpcs: Vec<Rtpc>,
    /// The latched bypass state (bit 1 of the native slot flags).
    was_bypassed: bool,
}

impl InsertSlot {
    pub fn new(index: u8, fx_id: u32, plugin_id: u32, effect: Effect, rtpcs: Vec<Rtpc>) -> Self {
        InsertSlot { index, fx_id, plugin_id, effect, rtpcs, was_bypassed: false }
    }
}

/// A bus's insert chain: its slots in index order and its bypass mask.
#[derive(Debug, Clone, Default)]
pub struct InsertChain {
    slots: Vec<InsertSlot>,
    mask: u8,
}

impl InsertChain {
    /// The slots, sorted by `uFXIndex`; `mask` the bank's bypass byte.
    pub fn new(mut slots: Vec<InsertSlot>, mask: u8) -> Self {
        slots.sort_by_key(|s| s.index);
        InsertChain { slots, mask }
    }

    pub fn slots(&self) -> &[InsertSlot] {
        &self.slots
    }

    pub fn mask(&self) -> u8 {
        self.mask
    }

    /// The bypass mask now (BypassFx / ResetBypassFx, bypass RTPCs:
    /// `WwiseRuntime::bypass_mask`).
    pub fn set_mask(&mut self, mask: u8) {
        self.mask = mask;
    }

    /// Whether slot `index` is bypassed by the current mask.
    pub fn is_bypassed(&self, index: u8) -> bool {
        self.mask & BYPASS_ALL != 0 || (index < 4 && self.mask & (1 << index) != 0)
    }

    /// Run every slot on `layout`'s channels ([`InsertGraph::set_layout`]).
    pub fn set_layout(&mut self, layout: OutputLayout) {
        for slot in &mut self.slots {
            slot.effect.set_layout(layout);
        }
    }

    /// Run the slots in index order on `buf` (interleaved in the chain's
    /// layout, stereo unless [`Self::set_layout`] said otherwise; `frames`
    /// frames). A slot whose bypass has just become active resets once.
    pub fn process(&mut self, buf: &mut [f32], frames: usize) {
        let mask = self.mask;
        for slot in &mut self.slots {
            let bypassed = mask & BYPASS_ALL != 0 || (slot.index < 4 && mask & (1 << slot.index) != 0);
            if bypassed {
                if !slot.was_bypassed {
                    slot.effect.reset();
                    slot.was_bypassed = true;
                }
                continue;
            }
            slot.was_bypassed = false;
            slot.effect.process(buf, frames);
        }
    }

    /// Apply the slots' plug-in RTPCs with `value(game parameter)` (the
    /// converted value replaces the plug-in parameter; a bypassed plug-in
    /// takes the write without being enabled: meter-ducking.md §2).
    pub fn apply_rtpcs(&mut self, value: &dyn Fn(u32) -> Option<f32>) {
        for slot in &mut self.slots {
            for r in &slot.rtpcs {
                let Some(x) = value(r.game_parameter_id) else { continue };
                let y = crate::wwise::curves::scaled(crate::wwise::curves::evaluate(&r.points, x), r.scaling);
                slot.effect.set_parameter(r.parameter.0, y);
            }
        }
    }

    /// The nonzero game parameters of this chain's Meters, bypassed or not.
    fn meter_parameters(&self, out: &mut std::collections::BTreeSet<u32>) {
        for slot in &self.slots {
            if let Effect::Meter(m) = &slot.effect
                && m.game_parameter() != 0
            {
                out.insert(m.game_parameter());
            }
        }
    }

    /// Step the meters over one control block; `(game parameter, dB)`.
    fn step_meters(&mut self, out: &mut BTreeMap<u32, f32>) {
        let bypass = self.mask;
        for slot in &mut self.slots {
            if let Effect::Meter(m) = &mut slot.effect {
                if bypass & BYPASS_ALL != 0 || (slot.index < 4 && bypass & (1 << slot.index) != 0) {
                    continue;
                }
                let v = m.step(BLOCK_FRAMES, MIX_RATE);
                let p = m.game_parameter();
                if p != 0 {
                    let e = out.entry(p).or_insert(f32::NEG_INFINITY);
                    *e = e.max(v);
                }
            }
        }
    }
}

/// A bus's chain from the graph: each populated slot resolved by `(type
/// 18/19, fxID)` from `bIsShareSet` across every loaded bank
/// (effect-chains.md: a Meter ShareSet may live in another bank), its block
/// decoded by plug-in. `None` when the bus has no slots.
pub fn chain_for_bus(graph: &WwiseGraph, bus: u32, rate: u32) -> Option<InsertChain> {
    let b = graph.bus(bus)?;
    if b.fx.effects.is_empty() {
        return None;
    }
    let slots = b
        .fx
        .effects
        .iter()
        .map(|slot| {
            let object: Option<&FxObject> = graph
                .find(slot.fx_id, None, |o| match o {
                    HircObject::FxShareSet(f) if slot.is_share_set => Some(f),
                    HircObject::FxCustom(f) if !slot.is_share_set => Some(f),
                    _ => None,
                })
                .map(|(_, f)| f);
            match object {
                Some(f) => InsertSlot::new(slot.index, slot.fx_id, f.plugin_id, Effect::new(f.plugin_id, f.decode(), rate), f.rtpcs.clone()),
                None => InsertSlot::new(slot.index, slot.fx_id, 0, Effect::PassThrough { reason: "no loaded bank holds the effect object" }, Vec::new()),
            }
        })
        .collect();
    Some(InsertChain::new(slots, b.fx.bypass_bits))
}

// ---- The graph of mixers ------------------------------------------------

/// One bus mixer: its chain, submix and output gain into its parent.
#[derive(Debug, Clone)]
pub struct InsertNode {
    pub bus: u32,
    pub chain: InsertChain,
    /// The next mixer up the chain (`None`: the world's pre-master mix).
    pub parent: Option<usize>,
    depth: u32,
    buffer: Vec<f32>,
    /// The bus's output gain (its own and its ancestors' up to the next
    /// mixer), amplitude, moved across each block from the previous value.
    output: Ramp,
    primed: bool,
}

/// A world's Wwise mixers: the buses with inserts its voices and room
/// returns reach, and the master chain. Empty for classic worlds.
#[derive(Debug, Clone, Default)]
pub struct InsertGraph {
    nodes: Vec<InsertNode>,
    /// Processing order: children before parents.
    order: Vec<usize>,
    master: Option<(u32, InsertChain)>,
    /// The mixer the room returns enter (the nearest one on the auxiliary
    /// return chain); `None`: the pre-master mix.
    return_into: Option<usize>,
    /// A voice renders here first, then joins its mixer at its bus gain.
    scratch: Vec<f32>,
    frames: usize,
    /// The layout the submixes carry.
    layout: OutputLayout,
}

impl InsertGraph {
    /// Carry `layout`'s channels from the next span: every chain runs on
    /// them ([`InsertChain::set_layout`]); the submixes are cleared.
    pub fn set_layout(&mut self, layout: OutputLayout) {
        self.layout = layout;
        for n in &mut self.nodes {
            n.chain.set_layout(layout);
        }
        if let Some((_, c)) = &mut self.master {
            c.set_layout(layout);
        }
        let n = self.frames * layout.channels();
        for b in self.nodes.iter_mut().map(|n| &mut n.buffer).chain(std::iter::once(&mut self.scratch)) {
            b.clear();
            b.resize(n, 0.0);
        }
    }

    /// The layout the submixes carry.
    pub fn layout(&self) -> OutputLayout {
        self.layout
    }

    fn channels(&self) -> usize {
        self.layout.channels()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty() && self.master.is_none()
    }

    pub fn nodes(&self) -> &[InsertNode] {
        &self.nodes
    }

    /// The mixer for `bus`.
    pub fn find(&self, bus: u32) -> Option<usize> {
        self.nodes.iter().position(|n| n.bus == bus)
    }

    /// Add a mixer for `bus` feeding `parent` (which must exist). Returns
    /// the existing one when `bus` has one.
    pub fn add(&mut self, bus: u32, mut chain: InsertChain, parent: Option<usize>) -> usize {
        if let Some(i) = self.find(bus) {
            return i;
        }
        chain.set_layout(self.layout);
        let parent = parent.filter(|&p| p < self.nodes.len());
        let depth = parent.and_then(|p| self.nodes.get(p)).map_or(0, |p| p.depth + 1);
        let n = self.frames.max(1) * self.channels();
        self.nodes.push(InsertNode { bus, chain, parent, depth, buffer: vec![0.0; n], output: Ramp::new(1.0), primed: false });
        let mut order: Vec<usize> = (0..self.nodes.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(self.nodes.get(i).map_or(0, |n| n.depth)));
        self.order = order;
        self.nodes.len() - 1
    }

    /// Make mixers for every bus with inserts on `chain` (nearest first,
    /// the master left out: it is [`Self::set_master`]'s), each feeding the
    /// next one up. Returns the nearest mixer, if any. Auxiliary (type 20)
    /// buses are skipped: their effect is the world's room.
    pub fn ensure_route(&mut self, graph: &WwiseGraph, chain: &[u32], master: Option<u32>, rate: u32) -> Option<usize> {
        let mut parent = None;
        for &bus in chain.iter().rev() {
            if Some(bus) == master || graph.bus(bus).is_none_or(|b| b.kind == BusKind::Auxiliary) {
                continue;
            }
            if let Some(i) = self.find(bus) {
                parent = Some(i);
                continue;
            }
            if let Some(c) = chain_for_bus(graph, bus, rate) {
                parent = Some(self.add(bus, c, parent));
            }
        }
        parent
    }

    /// The master bus's chain (run on the pre-master mix).
    pub fn set_master(&mut self, bus: u32, mut chain: InsertChain) {
        chain.set_layout(self.layout);
        self.master = Some((bus, chain));
    }

    pub fn master(&self) -> Option<&(u32, InsertChain)> {
        self.master.as_ref()
    }

    /// Where the room returns enter.
    pub fn set_return_into(&mut self, node: Option<usize>) {
        self.return_into = node.filter(|&n| n < self.nodes.len());
    }

    pub fn return_into(&self) -> Option<usize> {
        self.return_into
    }

    /// Set a mixer's output gain (amplitude): the first value applies at
    /// once, later ones move across the next block (`meter-ducking.md` §4).
    pub fn set_output_gain(&mut self, node: usize, gain: f32) {
        let Some(n) = self.nodes.get_mut(node) else { return };
        let gain = if gain.is_finite() { gain.max(0.0) } else { 0.0 };
        if !n.primed {
            n.output = Ramp::new(gain);
            n.primed = true;
        } else if n.output.target() != gain {
            n.output.set(gain, BLOCK_FRAMES as u64);
        }
    }

    /// The bypass mask of `bus`'s chain (a mixer or the master).
    pub fn set_bypass(&mut self, bus: u32, mask: u8) {
        if let Some((b, c)) = &mut self.master
            && *b == bus
        {
            c.set_mask(mask);
        }
        if let Some(i) = self.find(bus)
            && let Some(n) = self.nodes.get_mut(i)
        {
            n.chain.set_mask(mask);
        }
    }

    /// Every bus with a chain: the mixers and the master.
    pub fn buses(&self) -> Vec<u32> {
        self.nodes.iter().map(|n| n.bus).chain(self.master.as_ref().map(|(b, _)| *b)).collect()
    }

    /// Apply every chain's plug-in RTPCs.
    pub fn apply_rtpcs(&mut self, value: &dyn Fn(u32) -> Option<f32>) {
        for n in &mut self.nodes {
            n.chain.apply_rtpcs(value);
        }
        if let Some((_, c)) = &mut self.master {
            c.apply_rtpcs(value);
        }
    }

    /// Step every running Meter over one control block: one maximum per
    /// nonzero game parameter (`0x141450060`; a last-writer map would be
    /// wrong: meter-ducking.md §2).
    pub fn step_meters(&mut self) -> BTreeMap<u32, f32> {
        let mut out = BTreeMap::new();
        for n in &mut self.nodes {
            n.chain.step_meters(&mut out);
        }
        if let Some((_, c)) = &mut self.master {
            c.step_meters(&mut out);
        }
        out
    }

    /// The game parameters some present Meter writes, bypassed ones
    /// included: a parameter absent here has lost its last writer (the
    /// session then publishes the removal floor once, meter-ducking.md §2).
    pub fn meter_parameters(&self) -> std::collections::BTreeSet<u32> {
        let mut out = std::collections::BTreeSet::new();
        for n in &self.nodes {
            n.chain.meter_parameters(&mut out);
        }
        if let Some((_, c)) = &self.master {
            c.meter_parameters(&mut out);
        }
        out
    }

    /// The coverage of the inserts present, one row per plug-in kind and
    /// status (stage `bus insert: <plug-in>`).
    pub fn coverage(&self) -> Vec<DspCoverage> {
        let mut rows: Vec<DspCoverage> = Vec::new();
        let chains = self.nodes.iter().map(|n| &n.chain).chain(self.master.as_ref().map(|(_, c)| c));
        for chain in chains {
            for slot in chain.slots() {
                let (status, note) = slot.effect.coverage();
                let stage = fx_plugin::name(slot.plugin_id);
                if !rows.iter().any(|r| r.stage == stage && r.status == status) {
                    rows.push(DspCoverage { stage, status, note });
                }
            }
        }
        rows
    }

    /// Make room for `frames`-frame spans.
    pub fn ensure(&mut self, frames: usize) {
        self.frames = self.frames.max(frames);
        let n = self.frames * self.channels();
        for b in self.nodes.iter_mut().map(|n| &mut n.buffer).chain(std::iter::once(&mut self.scratch)) {
            if b.len() < n {
                b.resize(n, 0.0);
            }
        }
    }

    /// Clear the submixes for a span.
    pub fn begin_span(&mut self, frames: usize) {
        self.ensure(frames);
        let n = frames * self.channels();
        for b in self.nodes.iter_mut().map(|n| &mut n.buffer).chain(std::iter::once(&mut self.scratch)) {
            if let Some(s) = b.get_mut(..n) {
                s.fill(0.0);
            }
        }
    }

    /// The scratch a voice renders into before [`Self::add_from_scratch`].
    pub fn scratch_mut(&mut self) -> &mut [f32] {
        &mut self.scratch
    }

    /// Add the scratch's `[offset, offset + len)` frames into `node`'s
    /// submix at the classic bus's gain ramp, and clear them.
    pub fn add_from_scratch(&mut self, node: usize, buses: &BusGains, bus: Bus, offset: usize, len: usize) {
        let ramp = buses.ramps.get(bus_index(bus)).copied().unwrap_or(Ramp::new(1.0));
        let ch = self.channels();
        let Some(n) = self.nodes.get_mut(node) else { return };
        for i in offset..offset + len {
            let g = ramp.value_after(i as u64);
            for c in 0..ch {
                let k = i * ch + c;
                if let (Some(s), Some(d)) = (self.scratch.get_mut(k), n.buffer.get_mut(k)) {
                    *d += *s * g;
                    *s = 0.0;
                }
            }
        }
    }

    /// Add `input` (interleaved in the layout, `frames`) into `node`'s submix.
    pub fn add_input(&mut self, node: usize, input: &[f32], frames: usize) {
        let ch = self.channels();
        let Some(n) = self.nodes.get_mut(node) else { return };
        for (d, s) in n.buffer.iter_mut().zip(input).take(frames * ch) {
            *d += *s;
        }
    }

    /// Run every mixer, children first, adding each into its parent (or
    /// into `premaster`) at its output gain; then the master chain on
    /// `premaster`. Moves the output ramps.
    pub fn process(&mut self, premaster: &mut [f32], frames: usize) {
        let ch = self.channels();
        let n = frames * ch;
        for oi in 0..self.order.len() {
            let Some(&k) = self.order.get(oi) else { continue };
            let Some(node) = self.nodes.get_mut(k) else { continue };
            let mut buf = std::mem::take(&mut node.buffer);
            if let Some(b) = buf.get_mut(..n) {
                node.chain.process(b, frames);
            }
            let ramp = node.output;
            node.output.advance(frames as u64);
            let parent = node.parent;
            {
                let dest: &mut [f32] = match parent.and_then(|p| self.nodes.get_mut(p)) {
                    Some(p) => p.buffer.as_mut_slice(),
                    None => &mut *premaster,
                };
                for i in 0..frames {
                    let g = ramp.value_after(i as u64);
                    for c in 0..ch {
                        let idx = i * ch + c;
                        if let (Some(d), Some(s)) = (dest.get_mut(idx), buf.get(idx)) {
                            *d += *s * g;
                        }
                    }
                }
            }
            if let Some(node) = self.nodes.get_mut(k) {
                node.buffer = buf;
            }
        }
        if let Some((_, chain)) = &mut self.master
            && let Some(b) = premaster.get_mut(..n)
        {
            chain.process(b, frames);
        }
    }
}

#[cfg(test)]
#[path = "inserts_tests.rs"]
mod tests;
