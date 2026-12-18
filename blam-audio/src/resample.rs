//! Source-rate and pitch conversion (spec §8.2): a voice reads its clip at
//! `source_rate / MIX_RATE · 2^(cents / 1200)` source frames per mix frame
//! and interpolates between source frames with a 4-point, 3rd-order Hermite
//! (Catmull-Rom) curve.
//!
//! The cursor ([`Phase`]) is a whole source frame plus a fraction, kept in
//! the voice between blocks, so a pitch other than unity and a source rate
//! other than 48 kHz continue across block and span boundaries without a
//! seam (spec §4.1 "Source": "fractional resampling position … never resume
//! from the read-ahead cursor alone"). The interpolator is this crate's
//! choice, not a title's: its coverage label is a measured approximation
//! (spec §8.2).

use crate::MIX_RATE;

/// The source increment for a recording at `source_rate` played at
/// `cents`: `source_rate / MIX_RATE · 2^(cents / 1200)` (spec §8.2). A
/// non-finite or non-positive result falls back to the plain rate ratio.
pub fn source_step(source_rate: u32, cents: f32) -> f64 {
    let ratio = f64::from(source_rate.max(1)) / f64::from(MIX_RATE);
    let pitch = (f64::from(cents) / 1200.0).exp2();
    let step = ratio * pitch;
    if step.is_finite() && step > 0.0 {
        // Bound the step so a wild Doppler value cannot skip a whole clip in
        // a few frames (four octaves either way at most).
        step.clamp(ratio / 16.0, ratio * 16.0)
    } else {
        ratio
    }
}

/// 4-point, 3rd-order Hermite interpolation (Catmull-Rom tangents) between
/// `x1` and `x2` at `t ∈ [0, 1)`; `x0` precedes `x1`, `x3` follows `x2`.
/// At `t = 0` it returns `x1` exactly, so a unity-rate voice reproduces its
/// source bit for bit.
#[inline]
pub fn hermite(x0: f32, x1: f32, x2: f32, x3: f32, t: f32) -> f32 {
    let c0 = x1;
    let c1 = 0.5 * (x2 - x0);
    let c2 = x0 - 2.5 * x1 + 2.0 * x2 - 0.5 * x3;
    let c3 = 0.5 * (x3 - x0) + 1.5 * (x1 - x2);
    ((c3 * t + c2) * t + c1) * t + c0
}

/// A resampling cursor: the source frame and the fraction past it.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Phase {
    pub frame: u64,
    /// `0 ≤ fraction < 1`.
    pub fraction: f64,
}

impl Phase {
    pub fn at(frame: u64) -> Self {
        Phase { frame, fraction: 0.0 }
    }

    /// Move forward by `step` source frames.
    #[inline]
    pub fn advance(&mut self, step: f64) {
        let next = self.fraction + step;
        let whole = next.floor();
        self.fraction = next - whole;
        if !(0.0..1.0).contains(&self.fraction) {
            self.fraction = 0.0;
        }
        self.frame = self.frame.saturating_add(whole.max(0.0) as u64);
    }

    /// Move forward by `n` output frames of `step` at once (a virtual voice
    /// keeps its timeline without interpolating). Equal to calling
    /// [`Self::advance`] `n` times up to floating-point rounding.
    pub fn advance_by(&mut self, step: f64, n: u64) {
        let total = self.fraction + step * n as f64;
        let whole = total.floor();
        self.fraction = (total - whole).clamp(0.0, 0.999_999_999_999);
        self.frame = self.frame.saturating_add(whole.max(0.0) as u64);
    }

    /// Output frames until the cursor reaches `end` at `step` (rounded up);
    /// `0` at or past the end.
    pub fn frames_until(&self, end: u64, step: f64) -> u64 {
        if self.frame >= end || step <= 0.0 {
            return 0;
        }
        let distance = (end - self.frame) as f64 - self.fraction;
        if distance <= 0.0 {
            return 0;
        }
        (distance / step).ceil().max(1.0) as u64
    }
}

/// Interpolate `channel` of a clip at `phase`, reading samples through
/// `sample(frame, channel)` (which returns `0` past the end). The frame
/// before the first is taken as the first (a piece has no pre-roll).
#[inline]
pub fn interpolate(sample: impl Fn(u64, usize) -> f32, phase: Phase, channel: usize) -> f32 {
    let f = phase.frame;
    let x1 = sample(f, channel);
    if phase.fraction == 0.0 {
        return x1;
    }
    let x0 = if f == 0 { x1 } else { sample(f - 1, channel) };
    let x2 = sample(f.saturating_add(1), channel);
    let x3 = sample(f.saturating_add(2), channel);
    hermite(x0, x1, x2, x3, phase.fraction as f32)
}

/// [`interpolate`] over a signed frame index: `sample(frame, channel)`
/// answers for frames before the cursor's clip (a continued piece reads the
/// previous piece's tail there) and past its end (the next queued piece's
/// head), so a seam between two pieces interpolates across real samples
/// rather than zeros (research `valhalla-wrap.md`, `valhalla-decoder.md`:
/// the fractional position continues across a wrap).
#[inline]
pub fn interpolate_across(sample: impl Fn(i64, usize) -> f32, phase: Phase, channel: usize) -> f32 {
    let f = i64::try_from(phase.frame).unwrap_or(i64::MAX);
    let x1 = sample(f, channel);
    if phase.fraction == 0.0 {
        return x1;
    }
    let x0 = sample(f - 1, channel);
    let x2 = sample(f.saturating_add(1), channel);
    let x3 = sample(f.saturating_add(2), channel);
    hermite(x0, x1, x2, x3, phase.fraction as f32)
}

/// The pitch a voice may play at, in cents relative to its source rate
/// (the piece's pitch plus the spatial pitch, clamped).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PitchLimits {
    pub min_cents: f32,
    pub max_cents: f32,
}

impl PitchLimits {
    /// Wwise voices (Halo 4 / H2AMP): `0x141413dc0` clamps to ±2,400 cents
    /// before computing the 16.16 step (research `m10-graph.md` "Pitch",
    /// `pitch-pcm.md`).
    pub const WWISE: PitchLimits = PitchLimits { min_cents: -2400.0, max_cents: 2400.0 };
    /// The classic titles: the Doppler ratio is clamped to `[0.125, 4]`
    /// (−3,600 … +2,400 cents; research `classic.md` §4 `sound_manager.cpp`
    /// and `reach-moving-loop.md`, whose extreme radial inputs reached
    /// exactly +2,400 and −3,600). The same bounds hold the voice's total.
    pub const CLASSIC: PitchLimits = PitchLimits { min_cents: -3600.0, max_cents: 2400.0 };

    /// `cents` within the limits; a non-finite value is unity.
    pub fn clamp(self, cents: f32) -> f32 {
        if cents.is_finite() { cents.clamp(self.min_cents, self.max_cents) } else { 0.0 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pitch_limits_are_per_title() {
        assert_eq!(PitchLimits::WWISE.clamp(3000.0), 2400.0);
        assert_eq!(PitchLimits::WWISE.clamp(-3000.0), -2400.0);
        assert_eq!(PitchLimits::CLASSIC.clamp(-5000.0), -3600.0);
        assert_eq!(PitchLimits::CLASSIC.clamp(2500.0), 2400.0);
        assert_eq!(PitchLimits::CLASSIC.clamp(f32::NAN), 0.0);
    }

    #[test]
    fn interpolation_across_a_seam_reads_the_neighbors() {
        // A seam at frame 4: frames past it come from the next piece's head.
        let a = [0.0f32, 0.1, 0.2, 0.3];
        let b = [0.4f32, 0.5, 0.6];
        let read = |f: i64, _c: usize| if f < 0 { a[0] } else if (f as usize) < a.len() { a[f as usize] } else { b.get(f as usize - a.len()).copied().unwrap_or(0.0) };
        let v = interpolate_across(read, Phase { frame: 3, fraction: 0.5 }, 0);
        // A straight line interpolates exactly.
        assert!((v - 0.35).abs() < 1e-6);
    }

    #[test]
    fn unity_rate_reproduces_the_source() {
        let src: Vec<f32> = (0..16).map(|i| (i as f32 * 0.37).sin()).collect();
        let read = |f: u64, _c: usize| src.get(f as usize).copied().unwrap_or(0.0);
        let step = source_step(MIX_RATE, 0.0);
        assert_eq!(step, 1.0);
        let mut phase = Phase::default();
        for (i, &x) in src.iter().enumerate() {
            assert_eq!(phase.frame, i as u64);
            assert_eq!(interpolate(read, phase, 0), x);
            phase.advance(step);
        }
    }

    #[test]
    fn phase_continues_across_blocks() {
        // One run of 1000 frames and ten runs of 100, each resuming from the
        // stored phase, land on the same phase and produce the same samples.
        let src: Vec<f32> = (0..4000).map(|i| (i as f32 * 0.01).sin()).collect();
        let read = |f: u64, _c: usize| src.get(f as usize).copied().unwrap_or(0.0);
        let step = source_step(44_100, 37.0);
        let mut whole = Phase::default();
        let mut a = Vec::new();
        for _ in 0..1000 {
            a.push(interpolate(read, whole, 0));
            whole.advance(step);
        }
        let mut stored = Phase::default();
        let mut b = Vec::new();
        for _ in 0..10 {
            let mut p = stored;
            for _ in 0..100 {
                b.push(interpolate(read, p, 0));
                p.advance(step);
            }
            stored = p;
        }
        assert_eq!(whole, stored);
        assert_eq!(a, b);
    }

    #[test]
    fn frames_until_counts_the_last_partial_step() {
        let p = Phase::default();
        assert_eq!(p.frames_until(10, 1.0), 10);
        assert_eq!(p.frames_until(10, 2.0), 5);
        assert_eq!(p.frames_until(10, 3.0), 4);
        assert_eq!(Phase::at(10).frames_until(10, 1.0), 0);
    }

    #[test]
    fn hermite_passes_through_its_points() {
        assert_eq!(hermite(0.0, 1.0, 2.0, 3.0, 0.0), 1.0);
        assert!((hermite(0.0, 1.0, 2.0, 3.0, 0.5) - 1.5).abs() < 1e-6);
    }
}
