//! A voice renders one piece of a request (spec §3.2 "voice", §8.2): a
//! cursor into an immutable shared clip (each voice its own: two requests
//! of the same recording never share a position; the clip keeps its 16-bit
//! samples and the voice reads them as `f32`), resampling to the mix
//! rate with the piece's and the spatial pitch (clamped per title), a fade
//! envelope in the title's shape ([`FadeCurve`]), the gain chain (piece ×
//! control × spatial), the channel mapping ([`crate::mix::pan`]), the room
//! send, the classic clean/filtered split of both paths by obstruction and
//! occlusion (research `acoustic-dsp.md` "Final send split"), and an
//! explicit low-pass biquad on the direct path (the Wwise LPF).
//!
//! The voice never chooses what plays after it: when its piece ends it
//! reports so, and the request plays the next queued piece or reports
//! `Starved` (spec §2.3). When the request already holds the next piece's
//! clip, the voice reads that piece's first frames past its own end, and
//! the next voice continues at the fractional position this one ran past
//! its end ([`Voice::overshoot`], [`Voice::continue_from`]): a loop seam
//! interpolates across real samples and keeps its phase (research
//! `valhalla-wrap.md`, `valhalla-decoder.md`: the decoder's fractional
//! position continues across a wrap).
//!
//! Wwise voices (Halo 4, H2AMP; [`Voice::set_pitch_limits`] with
//! [`PitchLimits::WWISE`]) resample as the Wwise runtime does: a 16.16
//! fixed-point cursor, linear interpolation, a step that moves per output
//! sample across each 1,024-frame block, and an end where the next position
//! has no following sample ([`wwise_step`]; research `pitch-pcm.md`,
//! `h4-repeat.md` "32 kHz sources", `h4-producer-end.md`). Their low-pass
//! control moves in eight 128-frame steps in control space
//! ([`Voice::set_lowpass_control`]). The classic titles keep the Hermite
//! interpolator of [`crate::resample`].

use std::sync::Arc;

pub use blam_sim::sound::sound_commands::FadeCurve;
use blam_sim::sound::sound_commands::{Piece, PieceKind, VoiceSpatial};
use blam_sim::sound::sound_ids::{MediaId, QueueGeneration};
use blam_tags::audio::wwise::hirc_records::CurveShape;

use crate::media::{Clip, PcmWindow};
use crate::mix::bus::{db_to_linear, ms_to_frames};
use crate::mix::layout::OutputLayout;
use crate::mix::pan::{self, PanInputs, Route, VoiceOutput};
use crate::mix::reverb::{native_layout, native_plane_speakers, native_send_layout};
use crate::mix::SEND_CHANNELS;
pub use crate::resample::PitchLimits;
use crate::resample::{Phase, interpolate_across, source_step};
use crate::wwise::curves::{fraction, mirrored};
use crate::wwise::dsp::{BiquadState, lowpass_biquad, lpf_control_step, lpf_cutoff_hz};
use crate::{BLOCK_FRAMES, MAX_MIX_CHANNELS, MIX_RATE};

/// The request-level controls at one moment: the control gain (linear),
/// the spatial values the world computed, and the gain on the layout's
/// back pair (a Wwise voice's speaker-matrix callback, `1` otherwise:
/// [`crate::wwise::runtime::VoiceSpatialMix::rear_gain`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Controls {
    pub gain: f32,
    pub spatial: VoiceSpatial,
    pub rear_gain: f32,
}

impl Controls {
    /// Controls with the control gain `gain`, the spatial values `spatial`
    /// and a unity rear gain.
    pub fn new(gain: f32, spatial: VoiceSpatial) -> Self {
        Controls { gain, spatial, rear_gain: 1.0 }
    }
}

impl Controls {
    /// The straight line between `a` and `b` at `t ∈ [0, 1]`. The direction
    /// and facing are interpolated and renormalized; flags come from `b`.
    pub fn lerp(a: &Controls, b: &Controls, t: f32) -> Controls {
        let t = t.clamp(0.0, 1.0);
        let l = |x: f32, y: f32| x + (y - x) * t;
        let d = [l(a.spatial.direction[0], b.spatial.direction[0]), l(a.spatial.direction[1], b.spatial.direction[1]), l(a.spatial.direction[2], b.spatial.direction[2])];
        let n = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        let direction = if n > 1e-6 && n.is_finite() { [d[0] / n, d[1] / n, d[2] / n] } else { b.spatial.direction };
        let f = [l(a.spatial.facing[0], b.spatial.facing[0]), l(a.spatial.facing[1], b.spatial.facing[1]), l(a.spatial.facing[2], b.spatial.facing[2])];
        let fnorm = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
        // A zero facing is "unknown": it stays unknown rather than turning
        // into a direction halfway through a ramp.
        let facing = if fnorm > 1e-6 && fnorm.is_finite() && b.spatial.facing != [0.0; 3] { [f[0] / fnorm, f[1] / fnorm, f[2] / fnorm] } else { b.spatial.facing };
        Controls {
            gain: l(a.gain, b.gain),
            rear_gain: l(a.rear_gain, b.rear_gain),
            spatial: VoiceSpatial {
                gain: l(a.spatial.gain, b.spatial.gain),
                direction,
                distance: l(a.spatial.distance, b.spatial.distance),
                pitch_cents: l(a.spatial.pitch_cents, b.spatial.pitch_cents),
                spatialized: b.spatial.spatialized,
                wet: l(a.spatial.wet, b.spatial.wet),
                occlusion: l(a.spatial.occlusion, b.spatial.occlusion),
                obstruction: l(a.spatial.obstruction, b.spatial.obstruction),
                facing,
                lfe: b.spatial.lfe,
                // Speaker levels ramp like the gain when both ends have
                // them; otherwise the target's.
                speakers: match (a.spatial.speakers, b.spatial.speakers) {
                    (Some(x), Some(y)) => Some(std::array::from_fn(|i| l(x[i], y[i]))),
                    (_, target) => target,
                },
            },
        }
    }
}

/// What one render call did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VoiceProgress {
    /// Output frames produced (rendered or, for a virtual voice, advanced).
    pub frames: usize,
    /// The piece has rendered its last frame (its source ran out, or a
    /// fade-out reached silence).
    pub finished: bool,
}

/// `10^(−64/20)`: the level the classic fades start from and end at,
/// relative to the voice's gain (`reach-refresh.md`, `h2-alternate-interrupt.md`).
pub const FADE_FLOOR: f32 = 0.000_630_957_3;

/// The extra millisecond of the classic sqrt fades: their endpoints are `T`
/// and `T + D + 1` (`reach-refresh.md`).
const FADE_EXTRA_FRAMES: u64 = MIX_RATE as u64 / 1000;

/// A fade envelope: from the level it had when last set to a target over a
/// number of frames, along a [`FadeCurve`]. A replacement starts from the
/// current level (spec §8.2; `reach-refresh.md`: "interrupting startup
/// captured the current level without a jump"). It reaches its target
/// exactly when it completes (a fade out ends in silence, and the voice
/// retires).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Envelope {
    from: f32,
    to: f32,
    total: u64,
    elapsed: u64,
    curve: FadeCurve,
}

impl Envelope {
    pub fn new(value: f32) -> Self {
        Envelope { from: value, to: value, total: 0, elapsed: 0, curve: FadeCurve::Linear }
    }

    /// Move from the current level to `target` over `frames` (`0`: at once)
    /// along `curve`. The sqrt curves last one millisecond longer: their end
    /// is `T + D + 1`.
    pub fn set(&mut self, target: f32, frames: u64, curve: FadeCurve) {
        let target = if target.is_finite() { target } else { 0.0 };
        self.from = self.value();
        self.to = target;
        self.curve = curve;
        self.elapsed = 0;
        self.total = match (frames, curve) {
            (0, _) => 0,
            (n, FadeCurve::ReachSqrt | FadeCurve::H2Sqrt | FadeCurve::FloorLinear) => n + FADE_EXTRA_FRAMES,
            (n, _) => n,
        };
        if self.total == 0 {
            self.from = target;
        }
    }

    /// Move from the current level to `target` along `curve` over exactly
    /// `total` frames: the span already includes the sqrt fades' extra
    /// millisecond (a world gain op whose duration the producer gave as
    /// `T + D + 1`, as Halo 2's crossfade ramps are: h2-layers.md "0x432530
    /// arms the two ramps … t = elapsed_ms / 1001"). [`Self::set`] adds it.
    pub fn set_span(&mut self, target: f32, total: u64, curve: FadeCurve) {
        let target = if target.is_finite() { target } else { 0.0 };
        self.from = self.value();
        self.to = target;
        self.curve = curve;
        self.elapsed = 0;
        self.total = total;
        if self.total == 0 {
            self.from = target;
        }
    }

    /// `halo2_tag_test` `0x432530(1, 1, …)`: start from the current fade
    /// level while the fade flag is set, or from −64 dB once `0x4342C0`
    /// clears it at the endpoint. Mode 1 is the square-root ramp.
    pub(crate) fn restart_halo2_body_fade(&mut self, frames: u64) {
        if !self.is_ramping() {
            *self = Self::new(FADE_FLOOR);
        }
        // 0x42E1B0 resolves the sentinel start to T and the stored
        // duration to T + D + 1, including when D was zero.
        self.set_span(1.0, frames.saturating_add(FADE_EXTRA_FRAMES), FadeCurve::H2Sqrt);
    }

    pub fn value(&self) -> f32 {
        self.value_after(0)
    }

    pub fn target(&self) -> f32 {
        self.to
    }

    pub fn is_ramping(&self) -> bool {
        self.elapsed < self.total
    }

    /// Frames left in the fade.
    pub fn remaining(&self) -> u64 {
        self.total.saturating_sub(self.elapsed)
    }

    /// The level `n` frames from now, without moving.
    pub fn value_after(&self, n: u64) -> f32 {
        let e = self.elapsed.saturating_add(n);
        if self.total == 0 || e >= self.total {
            return self.to;
        }
        let p = e as f32 / self.total as f32;
        shape(self.curve, self.from, self.to, p)
    }

    pub fn advance(&mut self, n: u64) {
        self.elapsed = self.elapsed.saturating_add(n).min(self.total);
        if self.elapsed >= self.total {
            self.from = self.to;
            self.elapsed = 0;
            self.total = 0;
        }
    }
}

/// The level at progress `p ∈ [0, 1)` of a fade from `from` to `to`.
fn shape(curve: FadeCurve, from: f32, to: f32, p: f32) -> f32 {
    let rising = to > from;
    match curve {
        FadeCurve::Linear => from + (to - from) * p,
        FadeCurve::HaloCePitch if rising => from + (to - from) * p.powf(0.4),
        FadeCurve::HaloCePitch => to + (from - to) * (1.0 - p).powf(0.4),
        FadeCurve::ReachSqrt | FadeCurve::H2Sqrt if rising => {
            // Entry: floor + (peak − floor)·sqrt(t / (D + 1)), from the
            // current level when it is above the floor.
            let lo = from.max(FADE_FLOOR.min(to));
            lo + (to - lo) * p.sqrt()
        }
        FadeCurve::ReachSqrt => {
            // Exit: floor + (start − floor)·(1 − sqrt(t / (D + 1))).
            let lo = to.max(FADE_FLOOR.min(from));
            lo + (from - lo) * (1.0 - p.sqrt())
        }
        FadeCurve::H2Sqrt => {
            // Exit: floor + (start − floor)·sqrt(1 − t / (D + 1)).
            let lo = to.max(FADE_FLOOR.min(from));
            lo + (from - lo) * (1.0 - p).max(0.0).sqrt()
        }
        FadeCurve::FloorLinear if rising => {
            // Entry: floor + (peak − floor)·t / (D + 1) (h2-paired-loops.md
            // "Fade controls", mode 0).
            let lo = from.max(FADE_FLOOR.min(to));
            lo + (to - lo) * p
        }
        FadeCurve::FloorLinear => {
            // Exit: floor + (start − floor)·(1 − t / (D + 1)).
            let lo = to.max(FADE_FLOOR.min(from));
            lo + (from - lo) * (1.0 - p)
        }
        FadeCurve::Wwise(index) => {
            let s = mirrored(CurveShape::from_raw(u32::from(index)), !rising);
            from + (to - from) * fraction(p, s)
        }
    }
}

/// A low-pass cutoff for an occlusion amount (`0` none … `1` full): it
/// falls log-linearly from 20 kHz to 500 Hz. `None` bypasses. Kept for
/// callers that want one cutoff per amount; the voice itself splits the
/// classic paths into clean and filtered sends ([`dry_filtered_share`]).
pub fn occlusion_cutoff_hz(occlusion: f32) -> Option<f32> {
    if !occlusion.is_finite() || occlusion <= 1e-4 {
        return None;
    }
    let o = occlusion.clamp(0.0, 1.0);
    Some(20_000.0 * (500.0f32 / 20_000.0).powf(o))
}

/// The one-pole coefficient the voice used before the biquad (kept for
/// callers that still want it).
pub fn occlusion_coefficient(occlusion: f32) -> Option<f32> {
    occlusion_cutoff_hz(occlusion).map(|cutoff| (-2.0 * std::f32::consts::PI * cutoff / MIX_RATE as f32).exp())
}

/// The share of the direct path that goes through the obstruction filter:
/// the direct loss `b` itself, which the world sends as
/// `VoiceSpatial::obstruction` already through the class curve
/// (acoustic-dsp.md §2: `b = class_loss(combined(obstruction))`, door
/// occlusion folded in once by blam-sim). acoustic-dsp.md "Final send
/// split": `dry clean = p·g·(1 − b)`, `dry filtered = p·g·b`. The reverb
/// loss never enters the dry path (combining the two here counted the door
/// twice and leaked exclusion into the direct sound). H3 and ODST cap the
/// coefficient at one; the clamp holds for every title.
pub fn dry_filtered_share(direct_loss: f32) -> f32 {
    if direct_loss.is_finite() { direct_loss.clamp(0.0, 1.0) } else { 0.0 }
}

/// The share of the room send that goes through the occlusion filter: the
/// reverb loss `c`, which the world sends as `VoiceSpatial::occlusion`
/// already through the class curve (acoustic-dsp.md §2:
/// `c = class_loss(combined(exclusion))`; `reverb clean = w·(1 − c)`,
/// `wet filtered = w·c`; the direct loss never touches the room path).
pub fn wet_filtered_share(occlusion: f32) -> f32 {
    if occlusion.is_finite() { occlusion.clamp(0.0, 1.0) } else { 0.0 }
}

/// The obstruction filter's cutoff. **A labelled approximation:** the
/// titles run Waves `Q10,EQ1M` presets (`h3_obstruction_q1.xps`, six
/// channels) whose coefficients are not in any inspected tree
/// (acoustic-dsp.md; the DSP coverage reports the limit), so a fixed
/// Butterworth low-pass stands in. 1 kHz is Reach's `sound_mix` fallback
/// filter frequency (acoustic-dsp.md "Water and forced low-pass").
pub const OBSTRUCTION_FILTER_HZ: f32 = 1_000.0;

/// The occlusion filter's cutoff (`h3_occlusion_q1.xps`, mono in ODST):
/// the same approximation, at Reach's second fallback frequency, 500 Hz.
pub const OCCLUSION_FILTER_HZ: f32 = 500.0;

/// Frames between low-pass coefficient updates while the cutoff moves:
/// Wwise interpolates its filter control in eight 128-frame steps across a
/// 1,024-frame buffer (`wwise-dsp.md` "Time behavior").
pub const LOWPASS_STEP_FRAMES: usize = 128;

/// The source low-pass of Wwise (`wwise-dsp.md` §1, `0x1414136F0`): a
/// Butterworth biquad ([`lowpass_biquad`]: for rate `R` and cutoff `F`,
/// `c = 1 / tan(π·min(F/R, 0.45))`, `b = 1 / (1 + √2c + c²)`,
/// `b0, b1, b2 = b, 2b, b`, `r1 = 2(c² − 1)b`, `r2 = −(1 − √2c + c²)b`,
/// `y = b0x + b1x₁ + b2x₂ + r1y₁ + r2y₂`) with one [`BiquadState`] per
/// channel (`0x141413130`). The history carries across calls and across
/// bypass (a bypassed filter tracks its input), so enabling it does not
/// click.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Biquad {
    /// `b0, b1, b2, r1, r2`; `None` bypasses.
    coefficients: Option<[f32; 5]>,
    /// One history per lane: two on the stereo reference, a source's own
    /// channels on a surround layout (`Voice::set_output`).
    history: [BiquadState; MAX_MIX_CHANNELS],
}

/// The coefficients of a filter that passes its input unchanged: a bypassed
/// [`Biquad`] runs them so its history tracks the input.
const PASS_THROUGH: [f32; 5] = [1.0, 0.0, 0.0, 0.0, 0.0];

impl Biquad {
    /// The coefficients for a cutoff of `hz` at the mix rate
    /// ([`lowpass_biquad`]).
    pub fn coefficients(hz: f32) -> [f32; 5] {
        lowpass_biquad(hz, MIX_RATE as f32)
    }

    /// A filter at `hz` from rest.
    pub fn with_cutoff(hz: f32) -> Self {
        let mut f = Biquad::default();
        f.set_cutoff(Some(hz));
        f
    }

    /// Set the cutoff (`None` bypasses); the history is kept.
    pub fn set_cutoff(&mut self, hz: Option<f32>) {
        self.coefficients = hz.filter(|h| h.is_finite() && *h > 0.0).map(Self::coefficients);
    }

    pub fn is_bypassed(&self) -> bool {
        self.coefficients.is_none()
    }

    /// Filter one sample of lane `channel` (below [`MAX_MIX_CHANNELS`]; a
    /// lane past it passes unfiltered). A non-finite result clears
    /// that channel's history and gives silence.
    #[inline]
    pub fn process(&mut self, channel: usize, x: f32) -> f32 {
        let Some(h) = self.history.get_mut(channel) else { return x };
        let y = h.process(self.coefficients.as_ref().unwrap_or(&PASS_THROUGH), x);
        if y.is_finite() {
            y
        } else {
            h.reset();
            0.0
        }
    }

    pub fn reset(&mut self) {
        self.history = [BiquadState::default(); MAX_MIX_CHANNELS];
    }

    /// Whether every lane's history has decayed below [`FILTER_SETTLED`]:
    /// running it further on silence adds nothing audible.
    pub fn is_settled(&self) -> bool {
        self.history.iter().all(|h| h.is_settled(FILTER_SETTLED))
    }
}

/// The history magnitude below which a filter fed silence counts as
/// settled (−240 dB). \[inferred\]: the native filter never stops (it runs on
/// zero-filled buffers, h3-filter-boundary.md); this only bounds the work,
/// far below anything a 24-bit or float output can carry.
pub const FILTER_SETTLED: f32 = 1e-12;

/// One source frame in the Wwise resampler's 16.16 fixed-point cursor.
pub const FIXED_ONE: u32 = 1 << 16;

/// The frames of one Wwise control block: the pitch step and the LPF
/// control both move across it (`0x14141ecf0`, `0x141412da9`).
const CONTROL_BLOCK: u64 = BLOCK_FRAMES as u64;

/// The Wwise 16.16 source increment per 48 kHz output frame for a source at
/// `source_rate` played at `cents` (`0x141413dc0`: clamp to ±2,400 cents,
/// then `round(65536 · rate/48000 · 2^(cents/1200))`; research
/// `m10-graph.md` "Pitch", `pitch-pcm.md` #1). A 32 kHz source at 0 cents
/// steps 43,691 (`h4-repeat.md` "32 kHz sources"), a 48 kHz one 65,536.
pub fn wwise_step(source_rate: u32, cents: f32) -> u32 {
    let cents = PitchLimits::WWISE.clamp(cents);
    let step = f64::from(FIXED_ONE) * f64::from(source_rate.max(1)) / f64::from(MIX_RATE) * (f64::from(cents) / 1200.0).exp2();
    if step.is_finite() { step.round().clamp(1.0, f64::from(u32::MAX)) as u32 } else { FIXED_ONE }
}

/// The step of output sample `index` (0‥1023) of a block whose step moves
/// from `from` to `to`: `old + floor((new − old)·(i + 1)/1024)`
/// (`0x14141ecf0`, `pitch-pcm.md` #1; the shift floors a negative change).
fn ramp_step(from: u32, to: u32, index: u64) -> u32 {
    let d = i64::from(to) - i64::from(from);
    let i = i64::try_from(index.min(CONTROL_BLOCK - 1)).unwrap_or(0) + 1;
    (i64::from(from) + ((d * i) >> 10)).clamp(1, i64::from(u32::MAX)) as u32
}

/// A [`Phase`] as a 16.16 cursor (exact for a phase that came from one).
fn to_fixed(p: Phase) -> u64 {
    let fraction = if p.fraction.is_finite() { (p.fraction * f64::from(FIXED_ONE)).round().clamp(0.0, f64::from(FIXED_ONE - 1)) as u64 } else { 0 };
    p.frame.saturating_mul(u64::from(FIXED_ONE)).saturating_add(fraction)
}

/// A 16.16 cursor as a [`Phase`].
fn from_fixed(x: u64) -> Phase {
    Phase { frame: x >> 16, fraction: (x & 0xffff) as f64 / f64::from(FIXED_ONE) }
}

/// Linear interpolation at a 16.16 position, the Wwise resampler's:
/// `x[i] + (x[i+1] − x[i])·(frac/65536)` (`h4-repeat.md` "32 kHz sources":
/// an independent linear interpolation matched every native output sample).
/// A whole position reads `x[i]` alone.
#[inline]
fn interpolate_linear(read: impl Fn(i64, usize) -> f32, pos: u64, channel: usize) -> f32 {
    let i = i64::try_from(pos >> 16).unwrap_or(i64::MAX);
    let x0 = read(i, channel);
    let frac = pos & 0xffff;
    if frac == 0 {
        return x0;
    }
    let x1 = read(i.saturating_add(1), channel);
    x0 + (x1 - x0) * (frac as f32 / FIXED_ONE as f32)
}

/// The Wwise step's per-block transition: the step of the previous block's
/// cents (`from`) to this block's (`to`), and the block position of the
/// next sample. Unprimed until the first sample: the initial configuration
/// applies its target directly (the "initial unity copy", `pitch-pcm.md` #1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct StepRamp {
    from: u32,
    to: u32,
    primed: bool,
}

/// The Wwise LPF control's per-block transition (control units, bypass as
/// 0): interpolated from the last rendered control to the new one in eight
/// 128-frame steps (`pitch-pcm.md` #2, `wwise-dsp.md` §1 "Time behavior").
#[derive(Debug, Clone, Copy, PartialEq, Default)]
struct ControlRamp {
    from: f32,
    to: f32,
    primed: bool,
}

/// Sample `channel` of `frame` of `clip`, from `head` while the frame is
/// within it (a Halo CE Ogg crosslapped opening, [`Voice::set_head`]), or
/// from the render block's PCM window when it covers the sample.
#[inline]
fn sample_with_head(clip: &Clip, head: Option<&[f32]>, window: Option<&PcmWindow<'_>>, frame: u64, channel: usize) -> f32 {
    let ch = usize::from(clip.channels.max(1));
    let channel = channel.min(ch - 1);
    if let Some(h) = head
        && frame < (h.len() / ch) as u64
        && let Some(&s) = h.get(frame as usize * ch + channel)
    {
        return s;
    }
    if let Some(window) = window
        && frame < clip.frames
        && let Some(sample) = window.sample(frame as usize * ch + channel)
    {
        return f32::from(sample) / 32_768.0;
    }
    clip.sample(frame, channel)
}

fn prefetch_frame(clip: &Clip, frame: u64) {
    let ch = usize::from(clip.channels.max(1));
    if frame < clip.frames.min((clip.samples.len() / ch) as u64) {
        clip.samples.prefetch(frame as usize * ch);
    }
}

/// The next piece's clip a voice reads across its seam.
#[derive(Debug, Clone)]
struct Neighbor {
    clip: Arc<Clip>,
    /// The frame the next piece starts at.
    frame: u64,
    /// The next piece's identity.
    generation: QueueGeneration,
    seq: u32,
    /// The next piece's crosslapped opening (Halo CE Ogg), read in place of
    /// its clip's first frames ([`Voice::set_continuation_head`]).
    head: Option<Arc<[f32]>>,
}

impl Neighbor {
    #[inline]
    fn sample(&self, frame: u64, channel: usize) -> f32 {
        sample_with_head(&self.clip, self.head.as_deref(), None, frame, channel)
    }
}

/// See the module documentation.
#[derive(Debug, Clone)]
pub struct Voice {
    pub media: MediaId,
    pub seq: u32,
    pub generation: QueueGeneration,
    pub kind: PieceKind,
    clip: Arc<Clip>,
    phase: Phase,
    /// The piece's first frame.
    origin: u64,
    /// Valid frames of the clip.
    end: u64,
    piece_gain: f32,
    piece_gain_db: f32,
    piece_cents: f32,
    pitch: PitchLimits,
    pub(crate) envelope: Envelope,
    curve: FadeCurve,
    stopping: bool,
    lowpass: Biquad,
    /// The classic filtered paths: the direct path's obstruction filter and
    /// the room send's occlusion filter, and whether each ran last call
    /// (an idle filter's history is cleared before it runs again: its
    /// input was silence meanwhile).
    obstruction_filter: Biquad,
    occlusion_filter: Biquad,
    /// The linear output gains of the filtered direct path and the
    /// filtered room send ([`Self::set_transmission_filters`]; unity until
    /// a title sends its filter pairs).
    transmission_gain: [f32; 2],
    /// The source frames at which the recording's marker chunks end
    /// ([`Self::set_marker_frames`]), and how many the cursor has passed.
    marker_frames: Vec<u64>,
    markers_passed: usize,
    /// The first unretired Reach chunk, once this piece has rendered.
    reach_chunk: Option<usize>,
    reach_chunk_crossings: Vec<(usize, u64, bool)>,
    reach_following: Option<(QueueGeneration, u32, bool)>,
    reach_resync: bool,
    /// The cutoff the filter has now, and an explicit cutoff in Hz that
    /// replaces the occlusion mapping (Wwise LPF).
    cutoff: Option<f32>,
    lowpass_hz: Option<Option<f32>>,
    /// The Wwise LPF control target (`Some(None)`: bypass) when the voice
    /// is in control mode ([`Self::set_lowpass_control`]), and its ramp.
    lowpass_control: Option<Option<f32>>,
    /// The second Wwise low-pass, on the dry path only, after the room
    /// send is taken ([`Self::set_dry_lowpass_control`]): its biquad, its
    /// control (`None`: no second stage) and its per-block ramp.
    dry_lowpass: Biquad,
    dry_control: Option<f32>,
    dry_ramp: ControlRamp,
    /// The room send leaves out the dry path's spatial gain and reads the
    /// wet control as its own level, not as a share of the dry level
    /// ([`Self::set_send_apart`]).
    send_apart: bool,
    control_ramp: ControlRamp,
    /// The Wwise resampler ([`wwise_step`]): on for [`PitchLimits::WWISE`].
    fixed_point: bool,
    step_ramp: StepRamp,
    /// The block position of the next output sample (Wwise ramps).
    block_index: u64,
    /// A Halo CE Ogg crosslapped opening read in place of the clip's first
    /// frames ([`Self::set_head`]).
    head: Option<Arc<[f32]>>,
    fold: [(f32, f32); 8],
    /// The session's layout and the voice's pan law
    /// ([`Self::set_output`]; stereo and equal power by default).
    output: VoiceOutput,
    /// The speaker routing's inputs beyond the direction: the previous
    /// render's and the next one's ([`Self::set_pan_inputs`]).
    pan_from: PanInputs,
    pan_to: PanInputs,
    next: Option<Neighbor>,
    /// The one source frame Hermite can read before `origin`. Keep it even
    /// after crossing the seam so a device rewind can replay that boundary.
    prev_frame: Option<[f32; MAX_MIX_CHANNELS]>,
    /// Mix frames of the first and last frames this voice rendered.
    pub first_frame: Option<u64>,
    pub last_frame: Option<u64>,
}

impl Voice {
    /// A voice at the piece's start frame, fading in over its `fade_in_ms`
    /// along a straight line.
    pub fn new(piece: &Piece, generation: QueueGeneration, clip: Arc<Clip>) -> Self {
        Self::with_curve(piece, generation, clip, FadeCurve::Linear)
    }

    /// [`Self::new`] with the request's fade shape for every fade.
    pub fn with_curve(piece: &Piece, generation: QueueGeneration, clip: Arc<Clip>, curve: FadeCurve) -> Self {
        let end = clip.frames.min((clip.samples.len() / usize::from(clip.channels.max(1))) as u64);
        let start = piece.start_frame.min(end);
        prefetch_frame(&clip, start);
        let fade = ms_to_frames(piece.fade_in_ms);
        let mut envelope = Envelope::new(if fade > 0 { 0.0 } else { 1.0 });
        envelope.set(1.0, fade, curve);
        let fold = pan::fold_coefficients(clip.channels);
        Voice {
            media: piece.media,
            seq: piece.seq,
            generation,
            kind: piece.kind,
            phase: Phase::at(start),
            origin: start,
            end,
            piece_gain: db_to_linear(piece.gain_db),
            piece_gain_db: piece.gain_db,
            piece_cents: if piece.pitch_cents.is_finite() { piece.pitch_cents } else { 0.0 },
            pitch: PitchLimits::CLASSIC,
            envelope,
            curve,
            stopping: false,
            lowpass: Biquad::default(),
            obstruction_filter: Biquad::with_cutoff(OBSTRUCTION_FILTER_HZ),
            occlusion_filter: Biquad::with_cutoff(OCCLUSION_FILTER_HZ),
            transmission_gain: [1.0; 2],
            marker_frames: Vec::new(),
            markers_passed: 0,
            reach_chunk: None,
            reach_chunk_crossings: Vec::new(),
            reach_following: None,
            reach_resync: false,
            cutoff: None,
            lowpass_hz: None,
            lowpass_control: None,
            dry_lowpass: Biquad::default(),
            dry_control: None,
            dry_ramp: ControlRamp::default(),
            send_apart: false,
            control_ramp: ControlRamp::default(),
            fixed_point: false,
            step_ramp: StepRamp::default(),
            block_index: 0,
            head: None,
            fold,
            output: VoiceOutput::default(),
            pan_from: PanInputs::default(),
            pan_to: PanInputs::default(),
            next: None,
            prev_frame: None,
            first_frame: None,
            last_frame: None,
            clip,
        }
    }

    pub fn clip(&self) -> &Arc<Clip> {
        &self.clip
    }

    /// The source frame the cursor is on.
    pub fn source_position(&self) -> u64 {
        self.phase.frame
    }

    pub fn phase(&self) -> Phase {
        self.phase
    }

    /// The clip's valid end (exclusive).
    pub fn end(&self) -> u64 {
        self.end
    }

    pub fn piece_gain_db(&self) -> f32 {
        self.piece_gain_db
    }

    pub fn fade_curve(&self) -> FadeCurve {
        self.curve
    }

    /// The pitch bounds of the voice's title ([`PitchLimits::CLASSIC`] by
    /// default).
    /// [`PitchLimits::WWISE`] also selects the Wwise resampler: a 16.16
    /// cursor, linear interpolation, the per-sample step transition and the
    /// "next position needs a following sample" end ([`wwise_step`]). Any
    /// other limits keep the classic Hermite interpolator.
    pub fn set_pitch_limits(&mut self, limits: PitchLimits) {
        self.pitch = limits;
        self.fixed_point = limits == PitchLimits::WWISE;
    }

    /// Render onto `output`'s layout with its pan law. On the stereo
    /// reference (the default) the voice pans to two lanes first and
    /// filters them, as before; on quad, 5.1 and 7.1 it keeps the source's
    /// own channels as its lanes through the filters and routes them to the
    /// speakers last ([`pan::route`]), the room send staying the stereo mix
    /// of the reference. A change of layout clears the filters' history
    /// (their lanes change meaning): it comes with a device change.
    pub fn set_output(&mut self, output: VoiceOutput) {
        if output.layout != self.output.layout {
            self.lowpass.reset();
            self.dry_lowpass.reset();
            self.obstruction_filter.reset();
            self.occlusion_filter.reset();
        }
        self.output = output;
    }

    /// The layout and pan law the voice renders with.
    pub fn output(&self) -> VoiceOutput {
        self.output
    }

    /// Set the speaker routing's inputs beyond the direction (a Wwise
    /// voice's center % and spread, a classic class's LFE flags:
    /// [`PanInputs`]). The next render ramps the speaker gains from the
    /// previous inputs to these, as it ramps the direction; a first call
    /// before any render takes effect at once. Only layouts with rear
    /// speakers read them ([`pan::route_with`]).
    pub fn set_pan_inputs(&mut self, inputs: PanInputs) {
        if self.first_frame.is_none() {
            self.pan_from = inputs;
        }
        self.pan_to = inputs;
    }

    /// The inputs the next render ends on ([`Self::set_pan_inputs`]).
    pub fn pan_inputs(&self) -> PanInputs {
        self.pan_to
    }

    /// Whether the voice resamples as Wwise does ([`Self::set_pitch_limits`]).
    pub fn is_fixed_point(&self) -> bool {
        self.fixed_point
    }

    /// Set the classic filtered paths from a title's transmission filter
    /// pairs (Reach: `SoundOp::SetTransmissionFilters`, the slewed
    /// obstruction and occlusion pairs the device's six-channel obstruction
    /// and mono occlusion buses receive, reach-reverb-device.md,
    /// acoustic-dsp.md §3): the direct path's filtered share runs through a
    /// low-pass at the obstruction cutoff and is scaled by its gain, the
    /// room send's filtered share through the occlusion cutoff and gain.
    /// `None` restores the fixed stand-ins ([`OBSTRUCTION_FILTER_HZ`],
    /// [`OCCLUSION_FILTER_HZ`], unity gain). The filters keep their history,
    /// so a slewed cutoff does not click. **Approximation:** the Waves
    /// `Q10,EQ1M` responses are not available; a Butterworth low-pass at
    /// the pair's cutoff followed by its gain stands in.
    pub fn set_transmission_filters(&mut self, filters: Option<blam_sim::sound::sound_environment_definitions::FilterPairs>) {
        let gain = |db: f32| if db.is_finite() { db_to_linear(db) } else { 1.0 };
        match filters {
            Some(f) => {
                self.obstruction_filter.set_cutoff(Some(f.obstruction.cutoff_hz).filter(|h| h.is_finite() && *h > 0.0).or(Some(OBSTRUCTION_FILTER_HZ)));
                self.occlusion_filter.set_cutoff(Some(f.occlusion.cutoff_hz).filter(|h| h.is_finite() && *h > 0.0).or(Some(OCCLUSION_FILTER_HZ)));
                self.transmission_gain = [gain(f.obstruction.gain_db), gain(f.occlusion.gain_db)];
            }
            None => {
                self.obstruction_filter.set_cutoff(Some(OBSTRUCTION_FILTER_HZ));
                self.occlusion_filter.set_cutoff(Some(OCCLUSION_FILTER_HZ));
                self.transmission_gain = [1.0; 2];
            }
        }
    }

    /// The linear gains of the filtered direct path and filtered room send.
    pub fn transmission_gain(&self) -> [f32; 2] {
        self.transmission_gain
    }

    /// The source frames (ascending) at which the recording's marker chunks
    /// end (`MediaRef::marker_chunk_ends` scaled by the clip's length). A
    /// marker at or before the cursor now has already retired (a resumed
    /// start), so it is skipped.
    pub fn set_marker_frames(&mut self, mut frames: Vec<u64>) {
        frames.sort_unstable();
        let position = self.phase.frame;
        self.markers_passed = frames.iter().take_while(|&&f| f < position || (f == position && position > 0)).count();
        self.marker_frames = frames;
    }

    /// The marker chunks the cursor finished since the last call, as their
    /// indices among the recording's marker chunks: a chunk is finished
    /// when the cursor is at or past its end, or when the voice played to
    /// its natural end (`finished` without a stop: every chunk through the
    /// clip's end retired). A stopped or faded voice reports only what it
    /// reached.
    pub fn crossed_markers(&mut self, finished: bool) -> std::ops::Range<usize> {
        let from = self.markers_passed;
        let position = self.phase.frame;
        let through_end = finished && !self.stopping;
        while let Some(&f) = self.marker_frames.get(self.markers_passed) {
            if f <= position || (through_end && f <= self.end) {
                self.markers_passed += 1;
            } else {
                break;
            }
        }
        from..self.markers_passed
    }

    /// The chunk cursor and its exact output frames, from the same
    /// resampling phase that reads PCM (including pitch and carried phase).
    pub(crate) fn reach_chunk_crossings(&mut self) -> impl Iterator<Item = (u32, u32, bool, u64, bool)> + '_ {
        let chunks = &self.clip.reach_chunks;
        self.reach_chunk_crossings
            .drain(..)
            .map(|(chunk, frame, resync)| (chunk as u32, chunks.len() as u32, chunks.get(chunk + 1).is_some_and(|&(_, eligible)| eligible), frame, resync))
    }

    pub(crate) fn reach_following(&self) -> Option<(QueueGeneration, u32, bool)> {
        self.reach_following
    }

    /// A ready successor can fill the second buffer while the final chunk
    /// keeps playing. Report a change once, without a fake retirement.
    pub(crate) fn set_reach_following(&mut self, following: Option<(QueueGeneration, u32, bool)>, frame: u64) {
        if self.reach_following != following {
            self.reach_following = following;
            if let Some(chunk) = self.reach_chunk.filter(|&chunk| chunk + 1 == self.clip.reach_chunks.len()) {
                self.reach_chunk_crossings.push((chunk, frame, false));
            }
        }
    }

    pub(crate) fn note_reach_resync(&mut self, frame: u64) {
        if std::mem::take(&mut self.reach_resync)
            && let Some(chunk) = self.reach_chunk
        {
            self.reach_chunk_crossings.push((chunk, frame, true));
        }
    }

    /// Use an explicit low-pass cutoff in Hz on the whole direct path
    /// instead of the classic clean/filtered split (`Some(None)`: bypass;
    /// `None`: back to the split). Leaves the LPF control mode
    /// ([`Self::set_lowpass_control`]). Between two cutoffs the filter
    /// moves geometrically in 128-frame steps.
    pub fn set_lowpass_hz(&mut self, hz: Option<Option<f32>>) {
        self.lowpass_hz = hz;
        self.lowpass_control = None;
    }

    /// Drive the direct path's low-pass by a Wwise LPF control `L` in
    /// `0..=100` (`None`: bypass, taken as control 0), replacing the
    /// classic split and any cutoff from [`Self::set_lowpass_hz`]. At each
    /// 1,024-frame block start the control moves from the last rendered
    /// value to this one in eight 128-frame steps,
    /// `from + (to − from)·(j + 1)/8` for step `j` (research `pitch-pcm.md`
    /// #2: all 768 controls read at `0x141412da9` matched `1 + 45i/768`;
    /// `wwise-dsp.md` §1 "Time behavior": 10 → 90 gave 20, 30, … 90). Each
    /// step maps to Hz with [`lpf_cutoff_hz`] and recomputes the biquad,
    /// whose history carries. The first value applies directly.
    pub fn set_lowpass_control(&mut self, control: Option<f32>) {
        self.lowpass_control = Some(control.filter(|l| l.is_finite()));
        self.lowpass_hz = None;
    }

    /// The Wwise voice's second low-pass, measured in `halo4_tag_test`
    /// (read 2026-12-16; the same spatial stage as H2AMP `0x1413EAF40`,
    /// acoustic-dsp.md #34). A Wwise voice runs two LPF nodes of one kind
    /// (`0x141408810` → `0x141412A70`: the Butterworth biquad of
    /// [`lpf_cutoff_hz`], bypassed at a control ≤ 0.1), in series:
    ///
    /// 1. the voice node (`+640`, control at `+852`) on the whole source
    ///    before any send: the spatial stage `0x1413ED890` writes it as the
    ///    maximum of the voice's own LPF, the attenuation's distance LPF, the
    ///    cone LPF and the occlusion LPF curve; [`Self::set_lowpass_control`];
    /// 2. the dry node (`+896`, control at `+1108`) after the auxiliary
    ///    sends are mixed out of the buffer and before the dry mix
    ///    (`0x1413D1EF0`): the obstruction LPF curve (`+580`), raised to a
    ///    dry-path base the voice carries (`max(pbi+232, obstruction)`,
    ///    `0x1413EC8E0`); this call.
    ///
    /// So the two inputs do not combine by maximum: the dry path hears both
    /// filters one after the other, the room send only the first. Each
    /// control moves in the measured eighths of a block like the first
    /// (`pitch-pcm.md` #2). `None` removes the stage (no filter, no history).
    pub fn set_dry_lowpass_control(&mut self, control: Option<f32>) {
        let control = control.filter(|l| l.is_finite());
        if control.is_none() {
            self.dry_lowpass.reset();
            self.dry_ramp = ControlRamp::default();
        }
        self.dry_control = control;
    }

    /// Take the room send apart from the dry path (Wwise): the send is the
    /// panned source times the control gain, piece gain and envelope times
    /// the wet control, without the dry path's spatial gain (the
    /// attenuation's dry curve), and the wet control may exceed 1 (it is a
    /// level, not a share). H4 feeds an auxiliary bus through the game-aux
    /// curve alone and the bus's own chain (effect-chains.md "Real insert
    /// chains"; acoustic-dsp.md §4 aux preparation): the dry curve and the
    /// dry output bus are not on that path.
    pub fn set_send_apart(&mut self, apart: bool) {
        self.send_apart = apart;
    }

    /// Read `head` (interleaved, the clip's channel count) in place of the
    /// clip's first `head.len() / channels` frames: a Halo CE Ogg piece
    /// queued gaplessly after another of the same chain opens with the
    /// decoder's crosslap of the two streams (research `ce-vorbis.md`:
    /// `0x87B590` calls `ov_crosslap` at `0x87B68A` before the first
    /// `ov_read`; joining independently decoded PCM changed 75 of 82 joins).
    /// Pass [`Clip::crosslapped_head`]'s result. Pair it with
    /// [`Self::set_continuation_head`] on the predecessor so the seam's
    /// interpolation reads the same frames.
    pub fn set_head(&mut self, head: Arc<[f32]>) {
        self.head = Some(head);
    }

    /// The continuation's crosslapped opening (see [`Self::set_head`]): the
    /// frames this voice reads past its end come from `head` where it
    /// covers them. Call after [`Self::set_continuation`] returned `true`;
    /// `false` (ignored) when there is no continuation.
    pub fn set_continuation_head(&mut self, head: Arc<[f32]>) -> bool {
        match self.next.as_mut() {
            Some(n) => {
                n.head = Some(head);
                true
            }
            None => false,
        }
    }

    /// Carry the predecessor's resampler and low-pass state across a seam:
    /// the Wwise step and control transitions (a split block continues its
    /// ramp) and the direct low-pass coefficients and history. Wwise plays
    /// a stream in one voice, so nothing restarts at a refill (research
    /// `h4-repeat.md` "32 kHz sources": "Preserve phase and the preceding
    /// sample across input refills"; `pitch-pcm.md`: filter history lives
    /// on the voice). Call with [`Self::continue_from`].
    pub fn continue_render_state(&mut self, predecessor: &Voice) {
        self.step_ramp = predecessor.step_ramp;
        self.control_ramp = predecessor.control_ramp;
        self.block_index = predecessor.block_index;
        self.cutoff = predecessor.cutoff;
        self.lowpass = predecessor.lowpass;
        self.dry_lowpass = predecessor.dry_lowpass;
        self.dry_ramp = predecessor.dry_ramp;
    }

    /// The envelope's value now (fades).
    pub fn envelope(&self) -> f32 {
        self.envelope.value()
    }

    /// Whether the piece has nothing more to render.
    pub fn is_finished(&self) -> bool {
        let source_done = if self.fixed_point {
            let pos = to_fixed(self.phase);
            pos >= self.fixed_limit(pos, self.settled_unity())
        } else {
            self.phase.frame >= self.end
        };
        source_done || (self.stopping && !self.envelope.is_ramping() && self.envelope.value() == 0.0)
    }

    /// The Wwise target step at `spatial_cents` (the piece's pitch plus it,
    /// clamped to the voice's limits).
    fn wwise_target(&self, spatial_cents: f32) -> u32 {
        wwise_step(self.clip.sample_rate, self.pitch.clamp(self.piece_cents + spatial_cents))
    }

    /// Whether the settled step is the unity copy (`0x141413ad0` selects
    /// unity, steady resampling or a transition, `m10-graph.md`).
    fn settled_unity(&self) -> bool {
        let to = if self.step_ramp.primed { if self.step_ramp.from == self.step_ramp.to { self.step_ramp.to } else { 0 } } else { self.wwise_target(0.0) };
        to == FIXED_ONE
    }

    /// The 16.16 position the Wwise cursor must stay below to render. The
    /// resampler needs the sample after its position: with no continuation
    /// the last output is the last position before `end − 1`
    /// (`h4-producer-end.md`: 57,719 frames at 32 kHz gave
    /// `ceil((57719−1)·65536/43691)` = 86,577 frames, no padded tail). The
    /// unity copy at a whole position needs no following sample (the
    /// 48 kHz case: 101,817 frames gave 101,817). A continuation supplies
    /// the following sample from the next piece's head.
    fn fixed_limit(&self, pos: u64, unity: bool) -> u64 {
        let end = self.end.saturating_mul(u64::from(FIXED_ONE));
        if self.next.is_some() || (unity && pos & 0xffff == 0) { end } else { end.saturating_sub(u64::from(FIXED_ONE)) }
    }

    /// Wwise output frames left if the spatial pitch holds at
    /// `spatial_cents`: the transition in progress, the next block's (from
    /// the current step to the target), then the steady step in closed
    /// form. At most two blocks are walked sample by sample.
    fn fixed_frames_until(&self, spatial_cents: f32) -> u64 {
        let target = self.wwise_target(spatial_cents);
        let (mut from, mut to) = if self.step_ramp.primed { (self.step_ramp.from, self.step_ramp.to) } else { (target, target) };
        let mut idx = self.block_index % CONTROL_BLOCK;
        let mut pos = to_fixed(self.phase);
        let mut count = 0u64;
        loop {
            if idx == 0 {
                from = to;
                to = target;
            }
            if from == to && to == target {
                let limit = self.fixed_limit(pos, to == FIXED_ONE);
                if pos >= limit {
                    return count;
                }
                return count.saturating_add((limit - pos).div_ceil(u64::from(to.max(1))));
            }
            let unity = from == FIXED_ONE && to == FIXED_ONE;
            if pos >= self.fixed_limit(pos, unity) {
                return count;
            }
            let step = if from == to { to } else { ramp_step(from, to, idx) };
            pos = pos.saturating_add(u64::from(step));
            count += 1;
            idx = (idx + 1) % CONTROL_BLOCK;
        }
    }

    pub fn is_stopping(&self) -> bool {
        self.stopping
    }

    pub fn has_started(&self) -> bool {
        self.first_frame.is_some()
    }

    fn step(&self, spatial_cents: f32) -> f64 {
        let cents = self.piece_cents + spatial_cents;
        if self.output.law == pan::PanLaw::DirectSound && cents.is_finite() {
            // CE 0x887142 multiplies by the range's stored reciprocal
            // before 0x880D92–0x880DD0 truncates to whole Hz. Combining
            // cents first can lose a Hz (1.5 / 1.75 at 22,050 Hz).
            let relative = (spatial_cents / 1200.0).exp2() * (-self.piece_cents / 1200.0).exp2().recip();
            if relative.is_finite() {
                let hz = self.clip.sample_rate as f32 * relative;
                return f64::from(hz.clamp(188.0, 191_983.0).trunc()) / f64::from(MIX_RATE);
            }
        }
        source_step(self.clip.sample_rate, self.pitch.clamp(cents))
    }

    /// Output frames left at the given spatial pitch (fades included).
    pub fn remaining_frames(&self, spatial_cents: f32) -> u64 {
        let left = if self.fixed_point { self.fixed_frames_until(spatial_cents) } else { self.phase.frames_until(self.end, self.step(spatial_cents)) };
        if self.stopping { left.min(self.envelope_frames_left()) } else { left }
    }

    fn envelope_frames_left(&self) -> u64 {
        if self.envelope.is_ramping() {
            self.envelope.remaining()
        } else if self.envelope.value() == 0.0 {
            0
        } else {
            u64::MAX
        }
    }

    /// Fade out to silence over `frames` (from the current envelope value)
    /// in the voice's fade shape; `0` stops at once. The voice finishes when
    /// the fade does.
    pub fn fade_out(&mut self, frames: u64) {
        self.fade_out_with(frames, self.curve);
    }

    /// [`Self::fade_out`] along `curve` instead of the voice's own fade
    /// shape (Halo 3's 55 ms stop ramp is linear whatever the request's
    /// shape: `0x1801D091C`, research wave 9 g2:139).
    pub fn fade_out_with(&mut self, frames: u64, curve: FadeCurve) {
        self.stopping = true;
        self.next = None;
        self.envelope.set(0.0, frames, curve);
    }

    /// Fade in from silence over `frames` (a crossfade's incoming side).
    pub fn fade_in(&mut self, frames: u64) {
        if frames > 0 && !self.has_started() {
            self.envelope = Envelope::new(0.0);
            self.envelope.set(1.0, frames, self.curve);
        }
    }

    /// Read the next queued piece past this one's end: `clip` from
    /// `start_frame`. Only a piece of the same channel count and rate
    /// continues a seam (another would play at another step); `false`
    /// otherwise. A stopping voice has no continuation.
    pub fn set_continuation(&mut self, clip: Arc<Clip>, start_frame: u64, generation: QueueGeneration, seq: u32) -> bool {
        if self.stopping || clip.channels != self.clip.channels || clip.sample_rate != self.clip.sample_rate {
            self.next = None;
            return false;
        }
        prefetch_frame(&clip, start_frame);
        self.next = Some(Neighbor { clip, frame: start_frame, generation, seq, head: None });
        true
    }

    /// Move the cursor back by `output_frames` at the given spatial pitch,
    /// not before the piece's first frame: device recovery resumes a source
    /// from the last position the old endpoint consumed (spec §9 "Device
    /// recovery"; h2-reset.md: "rebuild device-owned queues from a
    /// deliberate resume position"). Returns the output frames actually
    /// rewound (fewer when the piece started more recently).
    pub fn rewind(&mut self, output_frames: u64, spatial_cents: f32) -> u64 {
        if self.fixed_point {
            // The Wwise cursor moves back in whole 16.16 steps.
            let step = u64::from(self.wwise_target(spatial_cents).max(1));
            if output_frames == 0 {
                return 0;
            }
            let here = to_fixed(self.phase);
            let floor = self.origin.saturating_mul(u64::from(FIXED_ONE));
            let back = output_frames.saturating_mul(step).min(here.saturating_sub(floor));
            self.phase = from_fixed(here - back);
            prefetch_frame(&self.clip, self.phase.frame);
            return (back + step / 2) / step;
        }
        let step = self.step(spatial_cents);
        if output_frames == 0 || step <= 0.0 {
            return 0;
        }
        let here = self.phase.frame as f64 + self.phase.fraction;
        let back = (output_frames as f64 * step).min(here - self.origin as f64).max(0.0);
        let to = here - back;
        let frame = to.floor();
        self.phase = Phase { frame: frame as u64, fraction: (to - frame).clamp(0.0, 0.999_999_999_999) };
        prefetch_frame(&self.clip, self.phase.frame);
        if let Some(previous) = self.reach_chunk {
            let chunk = self.clip.reach_chunks.partition_point(|&(end, _)| end <= self.phase.frame);
            if chunk != previous {
                self.reach_chunk = Some(chunk);
                self.reach_chunk_crossings.clear();
                self.reach_resync = true;
            }
        }
        (back / step).round() as u64
    }

    /// Forget the continuation (the queue changed).
    pub fn clear_continuation(&mut self) {
        self.next = None;
    }

    /// The queued piece this voice reads across its end, if any.
    pub fn continuation(&self) -> Option<(QueueGeneration, u32)> {
        self.next.as_ref().map(|n| (n.generation, n.seq))
    }

    /// How far the cursor ran past the clip's end: whole frames and the
    /// fraction. The next piece starts that far in.
    pub fn overshoot(&self) -> Phase {
        Phase { frame: self.phase.frame.saturating_sub(self.end), fraction: if self.phase.frame >= self.end { self.phase.fraction } else { 0.0 } }
    }

    /// Continue a seam: this voice follows a piece that ended at
    /// `prev_end` of `prev_clip` and ran `carry` past it. The cursor starts
    /// `carry` into this piece. Keep just the sample frame the interpolator
    /// can read from its predecessor, including after a rewind to `origin`.
    pub fn continue_from(&mut self, prev_clip: &Clip, prev_end: u64, carry: Phase) {
        let frame = self.origin.saturating_add(carry.frame).min(self.end);
        self.phase = Phase { frame, fraction: if frame < self.end { carry.fraction.clamp(0.0, 0.999_999_999_999) } else { 0.0 } };
        prefetch_frame(&self.clip, frame);
        let tail = prev_end.saturating_sub(1);
        self.prev_frame = Some(std::array::from_fn(|channel| prev_clip.sample(tail, channel)));
    }

    /// Render up to `frames` frames into `out` (interleaved in the voice's
    /// layout, [`Self::set_output`]) and the room `send` (stereo
    /// interleaved), both starting at this call's first frame, with the
    /// controls moving linearly from `controls[0]` to `controls[1]` across
    /// the call. A virtual voice (`audible` false) advances its cursor and
    /// envelope without writing. `mix_frame` is the mix frame of the call's
    /// first frame.
    ///
    /// The send is taken before the direct path's low-pass (research
    /// `acoustic-dsp.md` "Final split": the room path is not filtered by the
    /// dry path's obstruction filter, and nothing is filtered twice). A
    /// Wwise voice in LPF control mode filters the source by its voice LPF
    /// before the send and the dry path again by its dry LPF after it
    /// ([`Self::set_dry_lowpass_control`]).
    pub fn render(&mut self, out: &mut [f32], send: &mut [f32], frames: usize, controls: [&Controls; 2], audible: bool, mix_frame: u64) -> VoiceProgress {
        self.render_with_planes(out, send, None, frames, controls, audible, mix_frame)
    }

    /// The speaker layout of this voice's per-plane aux send
    /// ([`Self::render_with_planes`]): a Wwise voice (send apart) on a
    /// surround output sends at the layout every aux bus runs at
    /// ([`native_send_layout`]); `None` otherwise.
    pub fn send_plane_layout(&self) -> Option<OutputLayout> {
        if self.send_apart { native_send_layout(self.output.layout) } else { None }
    }

    /// [`Self::render`], also adding the voice's aux send to `planes`
    /// (interleaved in the aux instance's plane order,
    /// [`native_plane_speakers`], `send_plane_layout().channels()` a frame)
    /// when [`Self::send_plane_layout`] names one: each plane is the
    /// source (as the stereo send takes it, apart from the dry spatial
    /// gain) through the voice's own dry speaker gains on that layout
    /// ([`pan::route_with`]: direction, center %, spread, rear gain, LFE)
    /// times the wet control. The game mixes a voice into an aux bus with
    /// the speaker matrix of its dry path times the send level
    /// (`0x1413D1EF0` → `sub_14140B1A0` / `sub_14141C680`). On a quad output
    /// the bus runs at 5.1 (the sink's mask), so the send is panned to 5.1
    /// while the dry path renders the session's quad route. The stereo
    /// `send` is written as by [`Self::render`].
    #[allow(clippy::too_many_arguments)]
    pub fn render_with_planes(&mut self, out: &mut [f32], send: &mut [f32], mut planes: Option<&mut [f32]>, frames: usize, controls: [&Controls; 2], audible: bool, mix_frame: u64) -> VoiceProgress {
        self.note_reach_resync(mix_frame);
        let [c0, c1] = controls;
        let channels = self.clip.channels.max(1);
        let step = self.step(c0.spatial.pitch_cents);
        let fixed = self.fixed_point;
        // The output layout: the stereo reference pans first (two panned
        // lanes); a surround layout keeps the source's channels as lanes and
        // routes them last.
        let stereo = self.output.layout == OutputLayout::Stereo;
        let (m0, m1) = if stereo {
            (pan::stereo_matrix(self.output.law, channels, &c0.spatial), pan::stereo_matrix(self.output.law, channels, &c1.spatial))
        } else {
            ([0.0; 2], [0.0; 2])
        };
        let speakers = self.output.layout.channels();
        let routes = (!stereo).then(|| {
            let a = pan::route_with(self.output, channels, &c0.spatial, c0.rear_gain, &self.pan_from);
            let b = pan::route_with(self.output, channels, &c1.spatial, c1.rear_gain, &self.pan_to);
            let moving = a != b;
            (a, b, moving)
        });
        // The per-plane aux send: its layout, the speaker each plane
        // carries, and its own route when the bus runs another layout than
        // the dry path (quad: 5.1).
        let plane_layout = self.send_plane_layout().filter(|_| planes.is_some());
        let mut plane_speakers = [0usize; MAX_MIX_CHANNELS];
        let mut plane_count = 0usize;
        let mut plane_routes: Option<(Route, Route, bool)> = None;
        if let Some(sl) = plane_layout {
            for (slot, speaker) in plane_speakers.iter_mut().zip(native_plane_speakers(native_layout(sl))) {
                *slot = sl.index(*speaker).unwrap_or(usize::MAX);
                plane_count += 1;
            }
            if sl != self.output.layout {
                let at = VoiceOutput { layout: sl, law: self.output.law };
                let a = pan::route_with(at, channels, &c0.spatial, c0.rear_gain, &self.pan_from);
                let b = pan::route_with(at, channels, &c1.spatial, c1.rear_gain, &self.pan_to);
                let moving = a != b;
                plane_routes = Some((a, b, moving));
            }
        }
        let plane_width = plane_count;
        self.pan_from = self.pan_to;
        let g0 = c0.gain * c0.spatial.gain * self.piece_gain;
        let g1 = c1.gain * c1.spatial.gain * self.piece_gain;
        let send_apart = self.send_apart;
        let wet_limit = if send_apart { 16.0 } else { 1.0 };
        let (w0, w1) = (c0.spatial.wet.clamp(0.0, wet_limit), c1.spatial.wet.clamp(0.0, wet_limit));
        let (gs0, gs1) = (c0.gain * self.piece_gain, c1.gain * self.piece_gain);
        // An explicit cutoff or LPF control (Wwise) filters the whole direct
        // path; the classic titles split both paths into clean and filtered
        // sends.
        let control_mode = self.lowpass_control.is_some();
        let control_target = self.lowpass_control.flatten().unwrap_or(0.0).clamp(0.0, 100.0);
        let hz_mode = !control_mode && self.lowpass_hz.is_some();
        let explicit = control_mode || hz_mode;
        let target_cutoff = self.lowpass_hz.flatten();
        let dry_stage = control_mode && self.dry_control.is_some();
        let dry_target = self.dry_control.unwrap_or(0.0).clamp(0.0, 100.0);
        let (b0, b1) = (dry_filtered_share(c0.spatial.obstruction), dry_filtered_share(c1.spatial.obstruction));
        let (k0, k1) = (wet_filtered_share(c0.spatial.occlusion), wet_filtered_share(c1.spatial.occlusion));
        // A filtered share of zero is a silent input, not a reset: the
        // filter keeps running on zeros while its history rings, so the
        // tail after the share reaches 0 is heard and a share that comes
        // back continues the same history (h3-filter-boundary.md #2: the
        // XAPO wrapper `0x18025be28` zero-fills a silent buffer and still
        // processes it). Once the history has decayed below
        // [`FILTER_SETTLED`] the filter is skipped until a share returns.
        let split = !explicit && (b0 > 0.0 || b1 > 0.0 || !self.obstruction_filter.is_settled());
        let wet_split = !explicit && (((k0 > 0.0 || k1 > 0.0) && (w0 > 0.0 || w1 > 0.0)) || !self.occlusion_filter.is_settled());
        let from_cutoff = self.cutoff;
        let end = self.end;
        let origin = self.origin;
        let clip: &Clip = &self.clip;
        // Hold one immutable PCM page for this render slice. Other pages
        // (including a queued neighbor) are read only if a tap reaches them.
        let window = (audible && frames > 0 && self.phase.frame < end
            && !(self.stopping && !self.envelope.is_ramping() && self.envelope.value() == 0.0))
            .then(|| clip.samples.window(self.phase.frame as usize * usize::from(channels)));
        let window = window.as_ref();
        let (next, prev_frame, head) = (&self.next, &self.prev_frame, self.head.as_deref());
        let read = move |f: i64, c: usize| -> f32 {
            if f >= end as i64 {
                let Some(n) = next else { return 0.0 };
                let k = n.frame.saturating_add((f - end as i64) as u64);
                if k >= n.clip.frames { 0.0 } else { n.sample(k, c) }
            } else if f < origin as i64
                && let Some(tail) = prev_frame
            {
                tail[c]
            } else if f < 0 {
                sample_with_head(clip, head, window, 0, c)
            } else {
                sample_with_head(clip, head, window, f as u64, c)
            }
        };
        let span = frames.max(1) as f32;
        // The Wwise block's pitch: the call's controls are a straight line,
        // and a block's value is the line at the block's end (the session's
        // control for a 1,024-frame block is its end value).
        let block_cents = |i: usize, idx: u64| -> f32 {
            let t = (i as u64 + (CONTROL_BLOCK - idx)) as f32 / span;
            let cents = c0.spatial.pitch_cents + (c1.spatial.pitch_cents - c0.spatial.pitch_cents) * t;
            if cents.is_finite() { cents } else { c1.spatial.pitch_cents }
        };
        let mut phase = self.phase;
        let mut pos = to_fixed(phase);
        let mut produced = 0usize;
        let reach_chunks = &clip.reach_chunks;
        let mut next_chunk_end = self.reach_chunk.and_then(|i| reach_chunks.get(i)).map_or(u64::MAX, |&(end, _)| end);
        for i in 0..frames {
            if self.stopping && !self.envelope.is_ramping() && self.envelope.value() == 0.0 {
                break;
            }
            // The sample's place in the 1,024-frame control block: a call
            // that splits a block continues its transitions.
            let idx = (mix_frame + i as u64) % CONTROL_BLOCK;
            let mut fixed_step = FIXED_ONE;
            if fixed {
                // pitch-pcm.md #1 (`0x14141ecf0`): at each block start the
                // step moves from the previous cents' to this block's, by
                // `old + floor((new − old)(i + 1)/1024)` per sample. The
                // first block applies its step directly.
                if idx == 0 || !self.step_ramp.primed {
                    let target = self.wwise_target(block_cents(i, idx));
                    let from = if self.step_ramp.primed { self.step_ramp.to } else { target };
                    self.step_ramp = StepRamp { from, to: target, primed: true };
                }
                let StepRamp { from, to, .. } = self.step_ramp;
                let unity = from == FIXED_ONE && to == FIXED_ONE;
                if pos >= self.fixed_limit(pos, unity) {
                    break;
                }
                fixed_step = if from == to { to } else { ramp_step(from, to, idx) };
            } else if phase.frame >= end {
                break;
            }
            if control_mode && (i == 0 || idx.is_multiple_of(LOWPASS_STEP_FRAMES as u64)) {
                // pitch-pcm.md #2, wwise-dsp.md §1 "Time behavior": the
                // control moves from the last rendered value to the new one
                // in eight 128-frame steps, in control space; each step
                // recomputes the biquad and keeps its history.
                if idx == 0 || !self.control_ramp.primed {
                    let from = if self.control_ramp.primed { self.control_ramp.to } else { control_target };
                    self.control_ramp = ControlRamp { from, to: control_target, primed: true };
                }
                let ControlRamp { from, to, .. } = self.control_ramp;
                let j = idx / LOWPASS_STEP_FRAMES as u64;
                let l = if from == to { to } else { lpf_control_step(from, to, usize::try_from(j).unwrap_or(0), BLOCK_FRAMES / LOWPASS_STEP_FRAMES) };
                self.lowpass.set_cutoff(lpf_cutoff_hz(l));
                if dry_stage {
                    // The dry node's control moves the same way.
                    if idx == 0 || !self.dry_ramp.primed {
                        let from = if self.dry_ramp.primed { self.dry_ramp.to } else { dry_target };
                        self.dry_ramp = ControlRamp { from, to: dry_target, primed: true };
                    }
                    let ControlRamp { from, to, .. } = self.dry_ramp;
                    let d = if from == to { to } else { lpf_control_step(from, to, usize::try_from(j).unwrap_or(0), BLOCK_FRAMES / LOWPASS_STEP_FRAMES) };
                    self.dry_lowpass.set_cutoff(lpf_cutoff_hz(d));
                }
            }
            if audible {
                if hz_mode && i % LOWPASS_STEP_FRAMES == 0 {
                    // The cutoff moves in 128-frame steps from where it was
                    // to the target (geometrically; Wwise voices use the
                    // control mode above).
                    let k = ((i / LOWPASS_STEP_FRAMES) + 1) as f32 * LOWPASS_STEP_FRAMES as f32 / span;
                    let hz = match (from_cutoff, target_cutoff) {
                        (Some(a), Some(b)) => Some(a * (b / a).powf(k.min(1.0))),
                        (_, b) => b,
                    };
                    self.lowpass.set_cutoff(hz);
                }
                let (at_phase, at_pos) = (phase, pos);
                let sample = move |c: usize| if fixed { interpolate_linear(read, at_pos, c) } else { interpolate_across(read, at_phase, c) };
                let t = i as f32 / span;
                // The lanes: the stereo reference's two panned lanes, or the
                // source's own channels with this frame's route.
                let mut x = [0.0f32; MAX_MIX_CHANNELS];
                let mut moved: Option<Route> = None;
                let nl = match &routes {
                    Some((ra, rb, moving)) => {
                        if *moving {
                            moved = Some(Route::lerp(ra, rb, t, speakers));
                        }
                        let n = rb.lanes.min(MAX_MIX_CHANNELS);
                        for (c, v) in x.iter_mut().enumerate().take(n) {
                            *v = sample(c);
                        }
                        n
                    }
                    None => {
                        let m = [m0[0] + (m1[0] - m0[0]) * t, m0[1] + (m1[1] - m0[1]) * t];
                        let (l, r) = match channels {
                            1 => {
                                let s = sample(0);
                                (s * m[0], s * m[1])
                            }
                            2 => (sample(0) * m[0], sample(1) * m[1]),
                            _ => {
                                let mut acc = (0.0f32, 0.0f32);
                                for (c, &(cl, cr)) in self.fold.iter().enumerate().take(usize::from(channels)) {
                                    if cl == 0.0 && cr == 0.0 {
                                        continue;
                                    }
                                    let s = sample(c);
                                    acc.0 += s * cl;
                                    acc.1 += s * cr;
                                }
                                (acc.0 * m[0], acc.1 * m[1])
                            }
                        };
                        x[0] = l;
                        x[1] = r;
                        2
                    }
                };
                let route: Option<&Route> = moved.as_ref().or(routes.as_ref().map(|(_, b, _)| b));
                if control_mode {
                    // The voice LPF node runs on the source before any
                    // send (`0x1413D1EF0`: node `+640` before the aux mix).
                    for (c, v) in x.iter_mut().enumerate().take(nl) {
                        *v = self.lowpass.process(c, *v);
                    }
                }
                let g = (g0 + (g1 - g0) * t) * self.envelope.value();
                let pre = x;
                for v in x.iter_mut().take(nl) {
                    *v *= g;
                }
                let ko = i * speakers;
                let ks = i * SEND_CHANNELS;
                let w = w0 + (w1 - w0) * t;
                // Apart (Wwise): the send leaves out the dry spatial gain.
                let source = if send_apart {
                    let gs = (gs0 + (gs1 - gs0) * t) * self.envelope.value();
                    pre.map(|v| v * gs)
                } else {
                    x
                };
                // The send's stereo lanes: the reference's own, or the
                // route's stereo mix of the source lanes.
                let (l_send, r_send) = match route {
                    None => (source[0], source[1]),
                    Some(rt) => {
                        let mix = |row: &[f32; MAX_MIX_CHANNELS]| row.iter().zip(&source).take(nl).map(|(g, v)| g * v).sum::<f32>();
                        (mix(&rt.send[0]), mix(&rt.send[1]))
                    }
                };
                // The room send: clean `w·(1 − c)` plus filtered `w·c`,
                // taken before the direct path's filters (nothing is
                // filtered twice: acoustic-dsp.md "Final send split").
                let (sl, sr) = if wet_split {
                    let c = k0 + (k1 - k0) * t;
                    let kg = self.transmission_gain[1];
                    let (fl, fr) = (self.occlusion_filter.process(0, l_send * w * c) * kg, self.occlusion_filter.process(1, r_send * w * c) * kg);
                    (l_send * w * (1.0 - c) + fl, r_send * w * (1.0 - c) + fr)
                } else {
                    (l_send * w, r_send * w)
                };
                if w > 0.0 || wet_split {
                    if let Some(s) = send.get_mut(ks) {
                        *s += sl;
                    }
                    if let Some(s) = send.get_mut(ks + 1) {
                        *s += sr;
                    }
                }
                // The per-plane aux send: the dry route's speaker gains
                // times the source and the wet control. A Wwise voice has
                // no occlusion split (its occlusion is the runtime's,
                // zeroed in its controls), so this is the stereo send's
                // clean path panned to the bus's speakers.
                if w > 0.0
                    && let Some(pl) = planes.as_deref_mut()
                    && let Some(sl) = plane_layout
                {
                    let lerped;
                    let prt: Option<&Route> = match &plane_routes {
                        Some((pa, pb, true)) => {
                            lerped = Route::lerp(pa, pb, t, sl.channels());
                            Some(&lerped)
                        }
                        Some((_, pb, false)) => Some(pb),
                        None => route,
                    };
                    if let Some(rt) = prt {
                        let kp = i * plane_width;
                        for (p, &speaker) in plane_speakers.iter().enumerate().take(plane_width) {
                            let Some(row) = rt.dry.get(speaker) else { continue };
                            let v: f32 = row.iter().zip(&source).take(nl).map(|(g, v)| g * v).sum::<f32>() * w;
                            if v != 0.0
                                && let Some(o) = pl.get_mut(kp + p)
                            {
                                *o += v;
                            }
                        }
                    }
                }
                if control_mode {
                    if dry_stage {
                        // The dry LPF node, after the sends (`+896`).
                        for (c, v) in x.iter_mut().enumerate().take(nl) {
                            *v = self.dry_lowpass.process(c, *v);
                        }
                    }
                } else if hz_mode {
                    for (c, v) in x.iter_mut().enumerate().take(nl) {
                        *v = self.lowpass.process(c, *v);
                    }
                } else if split {
                    // The direct path: clean `p·g·(1 − b)` plus filtered
                    // `p·g·b`; the two sum to `p·g` before their filters, so
                    // a fully obstructed source is filtered, not silent.
                    let b = b0 + (b1 - b0) * t;
                    let bg = self.transmission_gain[0];
                    for (c, v) in x.iter_mut().enumerate().take(nl) {
                        let f = self.obstruction_filter.process(c, *v * b) * bg;
                        *v = *v * (1.0 - b) + f;
                    }
                }
                match route {
                    None => {
                        if let Some(o) = out.get_mut(ko) {
                            *o += x[0];
                        }
                        if let Some(o) = out.get_mut(ko + 1) {
                            *o += x[1];
                        }
                    }
                    Some(rt) => {
                        for (c, row) in rt.dry.iter().enumerate().take(speakers) {
                            let v: f32 = row.iter().zip(&x).take(nl).map(|(g, v)| g * v).sum();
                            if v != 0.0
                                && let Some(o) = out.get_mut(ko + c)
                            {
                                *o += v;
                            }
                        }
                    }
                }
            }
            if self.reach_chunk.is_none() && !reach_chunks.is_empty() {
                let chunk = reach_chunks.partition_point(|&(end, _)| end <= phase.frame);
                self.reach_chunk = Some(chunk);
                self.reach_chunk_crossings.push((chunk, mix_frame + i as u64, false));
                next_chunk_end = reach_chunks.get(chunk).map_or(u64::MAX, |&(end, _)| end);
            }
            self.envelope.advance(1);
            if fixed {
                pos = pos.saturating_add(u64::from(fixed_step));
                phase = from_fixed(pos);
            } else {
                phase.advance(step);
            }
            if phase.frame >= next_chunk_end
                && let Some(chunk) = self.reach_chunk.as_mut()
            {
                while *chunk < reach_chunks.len() && phase.frame >= reach_chunks[*chunk].0 {
                    *chunk += 1;
                    self.reach_chunk_crossings.push((*chunk, mix_frame + i as u64 + 1, false));
                }
                next_chunk_end = reach_chunks.get(*chunk).map_or(u64::MAX, |&(end, _)| end);
            }
            produced += 1;
        }
        self.phase = phase;
        self.block_index = (mix_frame + produced as u64) % CONTROL_BLOCK;
        if audible && produced > 0 && hz_mode {
            self.cutoff = target_cutoff;
        }
        if produced > 0 && control_mode {
            self.cutoff = lpf_cutoff_hz(self.control_ramp.to);
        }
        if produced > 0 {
            if self.first_frame.is_none() {
                self.first_frame = Some(mix_frame);
            }
            self.last_frame = Some(mix_frame + produced as u64 - 1);
        }
        VoiceProgress { frames: produced, finished: self.is_finished() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MIX_CHANNELS;
    use crate::media::Pcm;
    use blam_sim::sound::sound_commands::PieceChoice;

    /// A sample as a clip stores it.
    fn stored(sample: f32) -> i16 {
        (sample * 32_768.0).round() as i16
    }

    /// A sample as a voice reads it back from a clip: a value of this grid
    /// goes through [`samples_clip`] unchanged.
    fn quantized(sample: f32) -> f32 {
        f32::from(stored(sample)) / 32_768.0
    }

    fn samples_clip(samples: Vec<f32>, rate: u32, channels: u16) -> Arc<Clip> {
        let frames = (samples.len() / usize::from(channels)) as u64;
        Arc::new(Clip {
            media: MediaId(1),
            channels,
            sample_rate: rate,
            frames,
            samples: Arc::new(Pcm::from(samples.into_iter().map(stored).collect::<Vec<_>>())),
            loop_span: None,
            seek_anchors: None,
            markers: Vec::new(),
            reach_chunks: Vec::new(),
            vorbis_lap: None,
            bank: None,
            notes: Vec::new(),
        })
    }

    #[test]
    fn a_voice_reads_the_pcm16_rails_without_changing_their_scale() {
        let clip = samples_clip(vec![-1.0, 1.0], MIX_RATE, 2);
        let window = clip.samples.window(0);
        assert_eq!(sample_with_head(&clip, None, Some(&window), 0, 0), -1.0);
        assert_eq!(sample_with_head(&clip, None, Some(&window), 0, 1), 32_767.0 / 32_768.0);
        assert_eq!(sample_with_head(&clip, None, Some(&window), 0, usize::MAX), 32_767.0 / 32_768.0);
        assert_eq!(sample_with_head(&clip, None, Some(&window), u64::MAX, 0), 0.0);
    }

    fn clip(frames: u64, rate: u32) -> Arc<Clip> {
        samples_clip((0..frames).map(|i| ((i % 7) as f32) / 7.0).collect(), rate, 1)
    }

    fn ramp_clip(frames: u64, rate: u32, offset: f32) -> Arc<Clip> {
        samples_clip((0..frames).map(|i| offset + i as f32 * 1.0e-3).collect(), rate, 1)
    }

    fn piece() -> Piece {
        Piece { seq: 0, media: MediaId(1), kind: PieceKind::Impulse, gain_db: 0.0, pitch_cents: 0.0, fade_in_ms: 0.0, overlap_ms: 0.0, start_frame: 0, choice: PieceChoice::default() }
    }

    fn controls() -> Controls {
        Controls::new(1.0, VoiceSpatial::default())
    }

    /// Wwise's aux path: with the send apart, the room send ignores the
    /// dry spatial gain and takes the wet control as a level above 1.
    #[test]
    fn an_apart_send_leaves_out_the_dry_spatial_gain() {
        let dc = samples_clip(vec![0.5; 4096], MIX_RATE, 1);
        let mut c = controls();
        c.spatial.gain = 0.0;
        c.spatial.wet = 2.0;
        let run = |apart: bool| {
            let mut v = Voice::new(&piece(), QueueGeneration(0), Arc::clone(&dc));
            v.set_send_apart(apart);
            let (mut out, mut send) = (vec![0.0f32; 512], vec![0.0f32; 512]);
            v.render(&mut out, &mut send, 256, [&c, &c], true, 0);
            (out[200], send[200] + send[201])
        };
        let (dry, wet) = run(false);
        assert_eq!((dry, wet), (0.0, 0.0), "a share of a silent dry path");
        let (dry, wet) = run(true);
        assert_eq!(dry, 0.0);
        assert!(wet > 0.5, "the send stands on its own: {wet}");
    }

    #[test]
    fn halo_ce_medium_engine_ranges_use_their_own_directsound_frequencies() {
        for (natural, expected) in [(1.75f32, 18_900.0), (1.63, 20_291.0)] {
            let mut body = piece();
            body.pitch_cents = -1200.0 * natural.log2();
            let mut v = Voice::new(&body, QueueGeneration(0), clip(16, 22_050));
            v.set_output(VoiceOutput { layout: OutputLayout::Stereo, law: pan::PanLaw::DirectSound });
            assert_eq!(v.step(1200.0 * 1.5f32.log2()), expected / f64::from(MIX_RATE));
        }
    }

    #[test]
    fn halo_ce_stereo_renders_directsound_gains_and_fades_both_paths() {
        use blam_sim::sound::game_sound_spatialization::dsound_amplitude;

        let mut voice = Voice::new(&piece(), QueueGeneration(0), ramp_clip(8, MIX_RATE, 0.5));
        voice.set_output(VoiceOutput { layout: OutputLayout::Stereo, law: pan::PanLaw::DirectSound });
        let mut near = controls();
        near.spatial.spatialized = true;
        near.spatial.distance = 10.0;
        let diagonal = std::f32::consts::FRAC_1_SQRT_2;
        near.spatial.direction = [diagonal, -diagonal, 0.0];
        near.spatial.wet = 0.5;
        let mut silent = near;
        silent.spatial.gain = 0.0;

        let (mut dry, mut wet) = ([0.0; 8], [0.0; 8]);
        voice.render(&mut dry[..4], &mut wet[..4], 2, [&near, &silent], true, 0);
        voice.render(&mut dry[4..], &mut wet[4..], 2, [&silent, &silent], true, 2);
        let gains = [dsound_amplitude(-533), dsound_amplitude(-150)];
        for (side, gain) in gains.into_iter().enumerate() {
            assert!((dry[side] - 0.5 * gain).abs() < 1e-5);
            assert!((dry[2 + side] - 0.501 * 0.5 * gain).abs() < 1e-5);
            assert_eq!(wet[side], 0.5 * dry[side]);
            assert_eq!(wet[2 + side], 0.5 * dry[2 + side]);
        }
        assert_eq!(dry[4..], [0.0; 4]);
        assert_eq!(wet[4..], [0.0; 4]);
    }

    #[test]
    fn a_voice_renders_its_clip_then_finishes() {
        let mut v = Voice::new(&piece(), QueueGeneration(0), clip(100, MIX_RATE));
        let mut out = vec![0.0; 256];
        let mut send = vec![0.0; 256];
        let c = controls();
        let p = v.render(&mut out, &mut send, 64, [&c, &c], true, 1000);
        assert_eq!(p, VoiceProgress { frames: 64, finished: false });
        let p = v.render(&mut out[128..], &mut send[128..], 64, [&c, &c], true, 1064);
        assert_eq!(p, VoiceProgress { frames: 36, finished: true });
        assert_eq!(v.first_frame, Some(1000));
        assert_eq!(v.last_frame, Some(1099));
    }

    #[test]
    fn a_fade_out_finishes_the_voice() {
        let mut v = Voice::new(&piece(), QueueGeneration(0), clip(10_000, MIX_RATE));
        v.fade_out(10);
        let mut out = vec![0.0; 64];
        let mut send = vec![0.0; 64];
        let c = controls();
        let p = v.render(&mut out, &mut send, 32, [&c, &c], true, 0);
        assert_eq!(p.frames, 10);
        assert!(p.finished);
    }

    #[test]
    fn a_half_rate_clip_takes_twice_the_frames() {
        let v = Voice::new(&piece(), QueueGeneration(0), clip(100, MIX_RATE / 2));
        assert_eq!(v.remaining_frames(0.0), 200);
    }

    fn db(v: f32) -> f32 {
        20.0 * v.log10()
    }

    /// Reach's fade table (`reach-refresh.md`, D = 100 ms): entry −64,
    /// −3.0512, −0.0432, 0 dB at T, T + D/2, T + D, T + D + 1; exit 0,
    /// −10.5494, −45.0508, −64 (then silent).
    #[test]
    fn the_reach_fade_follows_the_measured_table() {
        let ms = |n: u64| n * 48;
        let mut e = Envelope::new(0.0);
        e.set(1.0, ms(100), FadeCurve::ReachSqrt);
        assert!((db(e.value_after(0)) + 64.0).abs() < 0.01);
        assert!((db(e.value_after(ms(50))) + 3.0512).abs() < 0.01);
        assert!((db(e.value_after(ms(100))) + 0.0432).abs() < 0.01);
        assert_eq!(e.value_after(ms(101)), 1.0);
        assert_eq!(e.remaining(), ms(101));
        let mut e = Envelope::new(1.0);
        e.set(0.0, ms(100), FadeCurve::ReachSqrt);
        assert!(db(e.value_after(0)).abs() < 0.01);
        assert!((db(e.value_after(ms(50))) + 10.5494).abs() < 0.01);
        assert!((db(e.value_after(ms(100))) + 45.0508).abs() < 0.02);
        assert_eq!(e.value_after(ms(101)), 0.0);
    }

    /// The exterior stop interrupting startup 250 ms in (D = 1,000 ms):
    /// the stop starts from the captured −6.0195 dB.
    #[test]
    fn a_reach_stop_captures_the_current_level() {
        let ms = |n: u64| n * 48;
        let mut e = Envelope::new(0.0);
        e.set(1.0, ms(1000), FadeCurve::ReachSqrt);
        e.advance(ms(250));
        assert!((db(e.value()) + 6.0195).abs() < 0.01);
        e.set(0.0, ms(1000), FadeCurve::ReachSqrt);
        assert!((db(e.value_after(ms(500))) + 16.6484).abs() < 0.02);
        assert!((db(e.value_after(ms(1000))) + 61.1056).abs() < 0.05);
    }

    /// Halo 2 (`h2-alternate-interrupt.md`): exit
    /// `floor + (start − floor)·sqrt(1 − t/201)` for a 200 ms stop.
    #[test]
    fn the_h2_exit_is_sqrt_of_the_remaining_time() {
        let mut e = Envelope::new(1.0);
        e.set(0.0, 200 * 48, FadeCurve::H2Sqrt);
        let want = |t: f32| FADE_FLOOR + (1.0 - FADE_FLOOR) * (1.0 - t / 201.0).sqrt();
        assert!((e.value_after(100 * 48) - want(100.0)).abs() < 1e-4);
        assert!((e.value_after(200 * 48) - want(200.0)).abs() < 1e-4);
        assert_eq!(e.value_after(201 * 48), 0.0);
    }

    #[test]
    fn wwise_curves_mirror_when_falling() {
        // Sine (1) rising is sin(πt/2); falling mirrors to SineRecip (7).
        let mut e = Envelope::new(0.0);
        e.set(1.0, 100, FadeCurve::Wwise(1));
        assert!((e.value_after(50) - (std::f32::consts::PI / 4.0).sin()).abs() < 1e-5);
        let mut e = Envelope::new(1.0);
        e.set(0.0, 100, FadeCurve::Wwise(1));
        assert!((e.value_after(50) - (1.0 - (1.0 - (std::f32::consts::PI / 4.0).cos()))).abs() < 1e-5);
        // Linear default is unchanged.
        let mut e = Envelope::new(1.0);
        e.set(0.0, 100, FadeCurve::Linear);
        assert!((e.value_after(25) - 0.75).abs() < 1e-6);
    }

    #[test]
    fn a_seam_keeps_its_phase_and_reads_the_next_piece() {
        // A 44.1 kHz ramp in two pieces played back to back must equal one
        // uninterrupted piece of both: phase and interpolation continue.
        let whole = ramp_clip(400, 44_100, 0.0);
        let first = Arc::new(Clip { frames: 200, samples: Arc::new(Pcm::from(whole.samples.read(0..200).into_owned())), ..(*whole).clone() });
        let second = Arc::new(Clip { frames: 200, samples: Arc::new(Pcm::from(whole.samples.read(200..whole.samples.len()).into_owned())), ..(*whole).clone() });
        let c = controls();
        let mut reference = vec![0.0f32; 1024];
        let mut send = vec![0.0f32; 1024];
        let mut v = Voice::new(&piece(), QueueGeneration(0), Arc::clone(&whole));
        let n = v.render(&mut reference, &mut send, 400, [&c, &c], true, 0).frames;
        let mut seamed = vec![0.0f32; 1024];
        let mut a = Voice::new(&piece(), QueueGeneration(0), Arc::clone(&first));
        assert!(a.set_continuation(Arc::clone(&second), 0, QueueGeneration(0), 1));
        let p = a.render(&mut seamed, &mut send, 400, [&c, &c], true, 0);
        assert!(p.finished);
        let mut b = Voice::new(&Piece { seq: 1, ..piece() }, QueueGeneration(0), Arc::clone(&second));
        b.continue_from(&first, a.end(), a.overshoot());
        let off = p.frames * MIX_CHANNELS;
        let q = b.render(&mut seamed[off..], &mut send, 400 - p.frames, [&c, &c], true, p.frames as u64);
        assert_eq!(p.frames + q.frames, n);
        for (x, y) in reference.iter().zip(seamed.iter()).take(n * MIX_CHANNELS) {
            assert!((x - y).abs() < 1e-6, "{x} vs {y}");
        }
    }

    #[test]
    fn a_seam_can_rewind_without_holding_the_predecessors_pcm() {
        let previous = samples_clip(vec![0.5, -0.5], 24_000, 2);
        let pcm = Arc::downgrade(&previous.samples);
        let next = samples_clip(vec![0.0; 32], 24_000, 2);
        // At a nonzero origin the interpolator must read the saved tail,
        // not the frame before the selected start in the successor's clip.
        let mut voice = Voice::new(&Piece { start_frame: 1, ..piece() }, QueueGeneration(0), next);
        voice.continue_from(&previous, 1, Phase { frame: 0, fraction: 0.5 });
        drop(previous);
        assert!(pcm.upgrade().is_none());

        let c = controls();
        let (mut out, mut send) = ([0.0; 8], [0.0; 8]);
        voice.render(&mut out, &mut send, 4, [&c, &c], false, 0);
        assert_eq!(voice.rewind(100, 0.0), 5);
        assert_eq!(voice.phase(), Phase::at(1));
        voice.render(&mut out, &mut send, 4, [&c, &c], true, 0);

        let gains = pan::stereo_matrix(voice.output().law, 2, &c.spatial);
        let left = crate::resample::hermite(0.5, 0.0, 0.0, 0.0, 0.5) * gains[0];
        let right = crate::resample::hermite(-0.5, 0.0, 0.0, 0.0, 0.5) * gains[1];
        assert_eq!(out, [0.0, 0.0, left, right, 0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn the_biquad_matches_the_measured_impulse() {
        // wwise-dsp.md: control 31 → 6,434.304 Hz → .10939141, .31413668,
        // .34938839 for a unit impulse.
        let mut f = Biquad::default();
        f.set_cutoff(Some(6434.304));
        let y: Vec<f32> = [1.0, 0.0, 0.0].iter().map(|&x| f.process(0, x)).collect();
        assert!((y[0] - 0.10939141).abs() < 1e-5);
        assert!((y[1] - 0.31413668).abs() < 1e-5);
        assert!((y[2] - 0.349_388_4).abs() < 1e-5);
        // Bypassed, it passes the signal through and keeps tracking.
        f.set_cutoff(None);
        assert_eq!(f.process(0, 0.5), 0.5);
    }

    /// On 5.1 a mono voice's speakers take its route ([`pan::route`]) and
    /// its room send is the stereo reference's; the center and LFE stay
    /// silent.
    #[test]
    fn a_surround_voice_routes_its_lanes_and_keeps_the_stereo_send() {
        use crate::mix::pan::PanLaw;
        let c = clip(512, MIX_RATE);
        let spatial = VoiceSpatial { spatialized: true, direction: [-0.3, 1.0, 0.0], wet: 0.5, ..VoiceSpatial::default() };
        let ctl = Controls::new(1.0, spatial);
        let output = VoiceOutput { layout: OutputLayout::Surround51, law: PanLaw::EqualPower };
        let mut stereo = Voice::new(&piece(), QueueGeneration(0), Arc::clone(&c));
        let mut five = Voice::new(&piece(), QueueGeneration(0), Arc::clone(&c));
        five.set_output(output);
        assert_eq!(five.output(), output);
        let (mut so, mut ss) = (vec![0.0f32; 512 * 2], vec![0.0f32; 512 * 2]);
        let (mut fo, mut fs) = (vec![0.0f32; 512 * 6], vec![0.0f32; 512 * 2]);
        stereo.render(&mut so, &mut ss, 512, [&ctl, &ctl], true, 0);
        five.render(&mut fo, &mut fs, 512, [&ctl, &ctl], true, 0);
        let m = pan::matrix(1, &spatial);
        let route = pan::route(output, 1, &spatial, 1.0);
        let mut heard = false;
        for i in 0..512 {
            let x = so[i * 2] / m[0];
            for speaker in 0..6 {
                let want = x * route.dry[speaker][0];
                assert!((fo[i * 6 + speaker] - want).abs() < 1e-5, "frame {i} speaker {speaker}");
            }
            assert_eq!(fo[i * 6 + 2], 0.0);
            assert_eq!(fo[i * 6 + 3], 0.0);
            assert!((fs[i * 2] - ss[i * 2]).abs() < 1e-6 && (fs[i * 2 + 1] - ss[i * 2 + 1]).abs() < 1e-6, "send frame {i}");
            heard |= x != 0.0;
        }
        assert!(heard);
        // The speakers keep the stereo power.
        let speakers: f32 = (0..6).map(|c| route.dry[c][0] * route.dry[c][0]).sum();
        assert!((speakers - (m[0] * m[0] + m[1] * m[1])).abs() < 1e-5);
    }

    /// A Wwise voice's pan inputs reach its speakers: center % 1 ahead puts
    /// it on the center speaker alone (`0x1413DE3A0`); a change of inputs
    /// ramps across the next render from the old route to the new.
    #[test]
    fn a_wwise_voice_takes_its_center_percent() {
        use crate::mix::pan::{PanInputs, PanLaw};
        let c = clip(1024, MIX_RATE);
        let spatial = VoiceSpatial { spatialized: true, direction: [1.0, 0.0, 0.0], ..VoiceSpatial::default() };
        let ctl = Controls::new(1.0, spatial);
        let output = VoiceOutput { layout: OutputLayout::Surround51, law: PanLaw::Wwise };
        let mut v = Voice::new(&piece(), QueueGeneration(0), Arc::clone(&c));
        v.set_output(output);
        v.set_pan_inputs(PanInputs { center: 1.0, ..PanInputs::default() });
        assert_eq!(v.pan_inputs().center, 1.0);
        let (mut out, mut send) = (vec![0.0f32; 256 * 6], vec![0.0f32; 256 * 2]);
        v.render(&mut out, &mut send, 256, [&ctl, &ctl], true, 0);
        let mut heard = false;
        for f in out.chunks(6) {
            assert_eq!([f[0], f[1], f[3], f[4], f[5]], [0.0; 5], "{f:?}");
            heard |= f[2] != 0.0;
        }
        assert!(heard);
        // Back to no center: the next render moves from the center speaker
        // to the front pair, then stays there.
        v.set_pan_inputs(PanInputs::default());
        out.fill(0.0);
        v.render(&mut out, &mut send, 256, [&ctl, &ctl], true, 256);
        let power = |frames: &[f32], speaker: usize| -> f32 { frames.chunks(6).map(|f| f[speaker] * f[speaker]).sum() };
        let (head, tail) = (&out[..32 * 6], &out[224 * 6..]);
        assert!(power(head, 2) > power(head, 0), "the ramp starts on the center");
        assert!(power(tail, 0) > power(tail, 2), "and ends on the front pair");
        out.fill(0.0);
        v.render(&mut out, &mut send, 256, [&ctl, &ctl], true, 512);
        assert!(out.chunks(6).all(|f| f[2] == 0.0));
    }

    /// A constant mono Wwise voice (send apart) on `layout`, hard right,
    /// rendered with a per-plane aux send: its dry output, stereo send and
    /// planes, and the route its dry path and its planes should take.
    fn wwise_planes(layout: OutputLayout) -> (Vec<f32>, Vec<f32>, Vec<f32>, VoiceSpatial, PanInputs) {
        use crate::mix::pan::PanLaw;
        let frames = 256;
        let mut v = wwise_voice(samples_clip(vec![0.5; 4096], MIX_RATE, 1));
        v.set_send_apart(true);
        v.set_output(VoiceOutput { layout, law: PanLaw::Wwise });
        let inputs = PanInputs { center: 0.25, spread: 0.0, ..PanInputs::default() };
        v.set_pan_inputs(inputs);
        // Hard right (listener space: y is left); the dry spatial gain is
        // left out of the send, the wet control is the send level.
        let spatial = VoiceSpatial { spatialized: true, direction: [0.0, -1.0, 0.0], gain: 0.3, wet: 0.6, ..VoiceSpatial::default() };
        let ctl = Controls { gain: 0.8, spatial, rear_gain: 0.7 };
        let width = v.send_plane_layout().map_or(0, OutputLayout::channels);
        let (mut out, mut send, mut planes) = (vec![0.0f32; frames * layout.channels()], vec![0.0f32; frames * 2], vec![0.0f32; frames * width.max(1)]);
        v.render_with_planes(&mut out, &mut send, Some(&mut planes), frames, [&ctl, &ctl], true, 0);
        (out, send, planes, spatial, inputs)
    }

    /// The game sends a Wwise voice into an aux bus with its dry path's
    /// speaker matrix times the send level (`0x1413D1EF0` →
    /// `sub_14140B1A0`): on 5.1 a voice hard right feeds the bus's right
    /// plane and its back right (with the rear gain, as its dry back right),
    /// never the left side nor the center, and each
    /// plane is the dry gain × the source × the send level, in the
    /// instance's plane order (L R C BL BR LFE).
    #[test]
    fn a_wwise_voice_sends_into_the_aux_planes_as_its_dry_path() {
        let layout = OutputLayout::Surround51;
        let (out, _, planes, spatial, inputs) = wwise_planes(layout);
        let output = VoiceOutput { layout, law: crate::mix::pan::PanLaw::Wwise };
        let route = pan::route_with(output, 1, &spatial, 0.7, &inputs);
        let source = 0.5 * 0.8;
        // Plane → interleaved speaker: L R C BL BR LFE.
        let speaker_of = [0usize, 1, 2, 4, 5, 3];
        for (i, f) in planes.chunks(6).enumerate().skip(4) {
            for (p, &speaker) in speaker_of.iter().enumerate() {
                let want = route.dry[speaker][0] * source * spatial.wet;
                assert!((f[p] - want).abs() < 1e-6, "frame {i} plane {p}: {} vs {want}", f[p]);
                // The dry path takes the same gains, with its spatial gain.
                let dry = out[i * 6 + speaker];
                assert!((dry - route.dry[speaker][0] * source * spatial.gain).abs() < 1e-6, "frame {i} speaker {speaker}");
            }
            assert_eq!([f[0], f[2], f[3], f[5]], [0.0; 4], "nothing on the left, the center nor the LFE: {f:?}");
            assert!(f[1] > 0.0 && f[4] > 0.0, "right and back right: {f:?}");
        }
        // The rear gain scales the back right as on the dry path.
        let unscaled = pan::route_with(output, 1, &spatial, 1.0, &inputs);
        assert!((route.dry[5][0] - unscaled.dry[5][0] * 0.7).abs() < 1e-6);
    }

    /// 7.1 sends on eight planes (L R C BL BR SL SR LFE); on quad the bus
    /// runs at 5.1 (the sink's mask for four channels), so the send takes
    /// the 5.1 route while the dry path keeps the quad one.
    #[test]
    fn the_aux_planes_follow_the_bus_layout() {
        use crate::mix::pan::PanLaw;
        let source = 0.5 * 0.8;
        let (_, _, planes, spatial, inputs) = wwise_planes(OutputLayout::Surround71);
        let route = pan::route_with(VoiceOutput { layout: OutputLayout::Surround71, law: PanLaw::Wwise }, 1, &spatial, 0.7, &inputs);
        let speaker_of = [0usize, 1, 2, 4, 5, 6, 7, 3];
        let f = &planes[8 * 8..9 * 8];
        for (p, &speaker) in speaker_of.iter().enumerate() {
            assert!((f[p] - route.dry[speaker][0] * source * spatial.wet).abs() < 1e-6, "7.1 plane {p}");
        }
        assert!(f[6] > 0.0, "side right: {f:?}");
        let (out, _, planes, spatial, inputs) = wwise_planes(OutputLayout::Quad);
        let five = pan::route_with(VoiceOutput { layout: OutputLayout::Surround51, law: PanLaw::Wwise }, 1, &spatial, 0.7, &inputs);
        let quad = pan::route_with(VoiceOutput { layout: OutputLayout::Quad, law: PanLaw::Wwise }, 1, &spatial, 0.7, &inputs);
        let f = &planes[8 * 6..9 * 6];
        for (p, &speaker) in [0usize, 1, 2, 4, 5, 3].iter().enumerate() {
            assert!((f[p] - five.dry[speaker][0] * source * spatial.wet).abs() < 1e-6, "quad plane {p}");
        }
        for speaker in 0..4 {
            assert!((out[8 * 4 + speaker] - quad.dry[speaker][0] * source * spatial.gain).abs() < 1e-6, "quad speaker {speaker}");
        }
    }

    /// On a stereo output nothing changes: no planes, and the stereo send
    /// and dry output equal a plain render's.
    #[test]
    fn a_stereo_output_renders_no_planes() {
        let (out, send, planes, spatial, _) = wwise_planes(OutputLayout::Stereo);
        assert!(planes.iter().all(|&v| v == 0.0));
        let mut v = wwise_voice(samples_clip(vec![0.5; 4096], MIX_RATE, 1));
        v.set_send_apart(true);
        v.set_output(VoiceOutput { layout: OutputLayout::Stereo, law: crate::mix::pan::PanLaw::Wwise });
        v.set_pan_inputs(PanInputs { center: 0.25, spread: 0.0, ..PanInputs::default() });
        assert_eq!(v.send_plane_layout(), None);
        let ctl = Controls { gain: 0.8, spatial, rear_gain: 0.7 };
        let (mut o, mut s) = (vec![0.0f32; 256 * 2], vec![0.0f32; 256 * 2]);
        v.render(&mut o, &mut s, 256, [&ctl, &ctl], true, 0);
        assert_eq!(o, out);
        assert_eq!(s, send);
        // A classic voice (send not apart) never renders planes either.
        let mut c = Voice::new(&piece(), QueueGeneration(0), samples_clip(vec![0.5; 4096], MIX_RATE, 1));
        c.set_output(VoiceOutput { layout: OutputLayout::Surround51, law: crate::mix::pan::PanLaw::EqualPower });
        assert_eq!(c.send_plane_layout(), None);
    }

    /// odst-quad-route.md: a quad recording on 5.1 keeps its four lanes on
    /// speakers 0, 1, 4 and 5; the room send folds it as the stereo
    /// reference does.
    #[test]
    fn a_quad_voice_keeps_its_dry_lanes_on_51() {
        use crate::mix::pan::PanLaw;
        let lanes = [0.125f32, 0.25, 0.375, 0.5];
        let c = samples_clip(lanes.iter().copied().cycle().take(4 * 256).collect(), MIX_RATE, 4);
        let mut v = Voice::new(&piece(), QueueGeneration(0), c);
        v.set_output(VoiceOutput { layout: OutputLayout::Surround51, law: PanLaw::EqualPower });
        let mut out = vec![0.0f32; 128 * 6];
        let mut send = vec![0.0f32; 128 * 2];
        let ctl = controls();
        v.render(&mut out, &mut send, 128, [&ctl, &ctl], true, 0);
        for f in out.chunks(6).skip(4).take(100) {
            for (speaker, want) in [(0usize, lanes[0]), (1, lanes[1]), (2, 0.0), (3, 0.0), (4, lanes[2]), (5, lanes[3])] {
                assert!((f[speaker] - want).abs() < 1e-5, "{f:?}");
            }
        }
    }

    #[test]
    fn the_send_is_taken_before_the_lowpass() {
        let mut v = Voice::new(&piece(), QueueGeneration(0), clip(1000, MIX_RATE));
        let mut c = controls();
        c.spatial.wet = 1.0;
        c.spatial.obstruction = 1.0;
        let mut out = vec![0.0f32; 2048];
        let mut send = vec![0.0f32; 2048];
        v.render(&mut out, &mut send, 1000, [&c, &c], true, 0);
        // Obstruction filters the direct path (lower peak); the send is
        // not touched by it.
        let peak = |b: &[f32]| b.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        assert!(peak(&send) > peak(&out) * 1.5);
    }

    /// acoustic-dsp.md "Final send split": the direct path's filtered
    /// share is the direct loss `b` alone, the room's the reverb loss `c`
    /// alone (both already through the class curve); neither moves the
    /// other path.
    /// h3-filter-boundary.md #2: a filtered share that drops to 0 is a
    /// silent input, not a reset. The obstruction filter, settled on DC,
    /// rings out into the clean path after the share reaches 0, then
    /// settles and is skipped.
    #[test]
    fn a_filter_tail_rings_after_its_share_reaches_zero() {
        let dc = samples_clip(vec![0.5; 96_000], MIX_RATE, 1);
        let mut v = Voice::new(&piece(), QueueGeneration(0), dc);
        let mut on = controls();
        on.spatial.obstruction = 1.0;
        let off = controls();
        let mut out = vec![0.0f32; 2 * 4800];
        let mut send = vec![0.0f32; 2 * 4800];
        v.render(&mut out, &mut send, 4800, [&on, &on], true, 0);
        assert!(!v.obstruction_filter.is_settled());
        let clean = 0.5 * pan::matrix(1, &off.spatial)[0];
        let mut out = vec![0.0f32; 2 * 4800];
        let mut send = vec![0.0f32; 2 * 4800];
        v.render(&mut out, &mut send, 4800, [&off, &off], true, 4800);
        // The first frame carries the filter's tail on top of the clean path.
        assert!(out[0] - clean > 0.1, "tail {} over clean {clean}", out[0] - clean);
        // 100 ms later the 1 kHz filter has rung out: clean alone, settled.
        assert!((out[out.len() - 2] - clean).abs() < 1e-6);
        assert!(v.obstruction_filter.is_settled());
    }

    #[test]
    fn obstruction_and_occlusion_split_clean_and_filtered_paths() {
        assert_eq!(dry_filtered_share(0.0), 0.0);
        assert!((dry_filtered_share(0.5) - 0.5).abs() < 1e-6);
        assert_eq!(dry_filtered_share(1.0), 1.0);
        assert_eq!(dry_filtered_share(2.0), 1.0);
        assert_eq!(dry_filtered_share(f32::NAN), 0.0);
        assert_eq!(wet_filtered_share(0.3), 0.3);
        // A constant (DC) signal passes both filters at unity once they
        // settle: a fully obstructed source is filtered, never silenced.
        let dc = samples_clip(vec![0.5; 48_000], MIX_RATE, 1);
        let mut v = Voice::new(&piece(), QueueGeneration(0), dc);
        let mut c = controls();
        c.spatial.obstruction = 1.0;
        c.spatial.occlusion = 1.0;
        c.spatial.wet = 1.0;
        let mut out = vec![0.0f32; 2 * 4800];
        let mut send = vec![0.0f32; 2 * 4800];
        v.render(&mut out, &mut send, 4800, [&c, &c], true, 0);
        let last = |b: &[f32]| b[b.len() - 2];
        let unfiltered = 0.5 * pan::matrix(1, &c.spatial)[0];
        assert!((last(&out) - unfiltered).abs() < 1e-3, "{} vs {unfiltered}", last(&out));
        assert!((last(&send) - unfiltered).abs() < 1e-3);
        // Obstruction alone leaves the room send exactly clean.
        let mut v = Voice::new(&piece(), QueueGeneration(0), clip(1000, MIX_RATE));
        let mut w = Voice::new(&piece(), QueueGeneration(0), clip(1000, MIX_RATE));
        let mut a = controls();
        a.spatial.wet = 0.5;
        let mut b = a;
        b.spatial.obstruction = 0.8;
        let (mut o1, mut s1, mut o2, mut s2) = (vec![0.0f32; 2000], vec![0.0f32; 2000], vec![0.0f32; 2000], vec![0.0f32; 2000]);
        v.render(&mut o1, &mut s1, 1000, [&a, &a], true, 0);
        w.render(&mut o2, &mut s2, 1000, [&b, &b], true, 0);
        assert_eq!(s1, s2);
        assert_ne!(o1, o2);
        // The reverb loss alone leaves the direct path exactly clean (no
        // exclusion leaks into it, no door counted twice).
        let mut v = Voice::new(&piece(), QueueGeneration(0), clip(1000, MIX_RATE));
        let mut w = Voice::new(&piece(), QueueGeneration(0), clip(1000, MIX_RATE));
        let mut d = a;
        d.spatial.occlusion = 0.8;
        let (mut o3, mut s3, mut o4, mut s4) = (vec![0.0f32; 2000], vec![0.0f32; 2000], vec![0.0f32; 2000], vec![0.0f32; 2000]);
        v.render(&mut o3, &mut s3, 1000, [&a, &a], true, 0);
        w.render(&mut o4, &mut s4, 1000, [&d, &d], true, 0);
        assert_eq!(o3, o4);
        assert_ne!(s3, s4);
    }

    /// reach-reverb-device.md #5: the title's filter pairs set the filtered
    /// paths' gains (a settled DC passes each low-pass at unity, so the
    /// filtered output is the pair's gain); `None` restores unity.
    #[test]
    fn transmission_filter_gains_scale_the_filtered_paths() {
        use blam_sim::sound::sound_environment_definitions::{FilterPair, FilterPairs};
        let dc = samples_clip(vec![0.5; 48_000], MIX_RATE, 1);
        let mut c = controls();
        c.spatial.obstruction = 1.0;
        c.spatial.occlusion = 1.0;
        c.spatial.wet = 1.0;
        let unfiltered = 0.5 * pan::matrix(1, &c.spatial)[0];
        let pairs = FilterPairs::FALLBACK;
        let mut v = Voice::new(&piece(), QueueGeneration(0), Arc::clone(&dc));
        v.set_transmission_filters(Some(pairs));
        assert_eq!(v.transmission_gain(), [db_to_linear(-6.0), db_to_linear(-10.0)]);
        let (mut out, mut send) = (vec![0.0f32; 2 * 4800], vec![0.0f32; 2 * 4800]);
        v.render(&mut out, &mut send, 4800, [&c, &c], true, 0);
        let last = |b: &[f32]| b[b.len() - 2];
        assert!((last(&out) - unfiltered * db_to_linear(-6.0)).abs() < 1e-3, "{}", last(&out));
        assert!((last(&send) - unfiltered * db_to_linear(-10.0)).abs() < 1e-3, "{}", last(&send));
        // A non-positive cutoff keeps the stand-in; `None` restores unity.
        v.set_transmission_filters(Some(FilterPairs::both(FilterPair { cutoff_hz: 0.0, gain_db: 0.0 })));
        assert_eq!(v.transmission_gain(), [1.0, 1.0]);
        v.set_transmission_filters(None);
        assert_eq!(v.transmission_gain(), [1.0, 1.0]);
    }

    /// A marker chunk is crossed once the cursor reaches its end; the last
    /// one at the clip's end is crossed by the natural finish, not by a
    /// stop.
    #[test]
    fn marker_chunks_cross_once_in_order() {
        let c = controls();
        let mut v = Voice::new(&piece(), QueueGeneration(0), clip(100, MIX_RATE));
        v.set_marker_frames(vec![100, 40]);
        let (mut out, mut send) = (vec![0.0f32; 512], vec![0.0f32; 512]);
        let p = v.render(&mut out, &mut send, 30, [&c, &c], true, 0);
        assert_eq!(v.crossed_markers(p.finished), 0..0);
        let p = v.render(&mut out, &mut send, 20, [&c, &c], true, 30);
        assert_eq!(v.crossed_markers(p.finished), 0..1, "40 sorted first");
        assert_eq!(v.crossed_markers(p.finished), 1..1, "once");
        let p = v.render(&mut out, &mut send, 64, [&c, &c], true, 50);
        assert!(p.finished);
        assert_eq!(v.crossed_markers(p.finished), 1..2);
        // A stopped voice reports only what it reached.
        let mut w = Voice::new(&piece(), QueueGeneration(0), clip(100, MIX_RATE));
        w.set_marker_frames(vec![90]);
        w.fade_out(10);
        let p = w.render(&mut out, &mut send, 64, [&c, &c], true, 0);
        assert!(p.finished);
        assert!(w.crossed_markers(p.finished).is_empty());
    }

    /// h2-paired-loops.md "Fade controls", mode 0 (linear amplitude): a
    /// 100 ms loop fade out is −2.4684 dB at 25 ms, −39.5550 at 100 ms and
    /// silent at 101.
    #[test]
    fn the_floor_linear_loop_fade_follows_the_measured_table() {
        let ms = |n: u64| n * 48;
        let mut e = Envelope::new(1.0);
        e.set(0.0, ms(100), FadeCurve::FloorLinear);
        assert!((db(e.value_after(ms(25))) + 2.4684).abs() < 0.01);
        assert!((db(e.value_after(ms(100))) + 39.5550).abs() < 0.02);
        assert_eq!(e.value_after(ms(101)), 0.0);
        // Mode 1 is the square root of the remaining fraction: H2Sqrt.
        let mut e = Envelope::new(1.0);
        e.set(0.0, ms(100), FadeCurve::H2Sqrt);
        assert!((db(e.value_after(ms(50))) + 2.9653).abs() < 0.01);
        assert!((db(e.value_after(ms(100))) + 19.9938).abs() < 0.02);
    }

    /// Device recovery rewinds a cursor by output frames, never before the
    /// piece's first frame.
    #[test]
    fn a_rewind_moves_the_cursor_back_within_the_piece() {
        let mut v = Voice::new(&Piece { start_frame: 100, ..piece() }, QueueGeneration(0), clip(10_000, MIX_RATE / 2));
        let mut out = vec![0.0f32; 4000];
        let mut send = vec![0.0f32; 4000];
        let c = controls();
        v.render(&mut out, &mut send, 2000, [&c, &c], true, 0);
        assert_eq!(v.source_position(), 1100);
        assert_eq!(v.rewind(400, 0.0), 400);
        assert_eq!(v.source_position(), 900);
        // Only 1,600 output frames (800 source frames) remain to the start.
        assert_eq!(v.rewind(5000, 0.0), 1600);
        assert_eq!(v.source_position(), 100);
    }

    #[test]
    fn pitch_is_clamped_per_title() {
        let p = Piece { pitch_cents: 6000.0, ..piece() };
        let mut v = Voice::new(&p, QueueGeneration(0), clip(4800, MIX_RATE));
        // Classic: +2,400 cents at most: four times the rate.
        assert_eq!(v.remaining_frames(0.0), 1200);
        v.set_pitch_limits(PitchLimits::WWISE);
        assert_eq!(v.remaining_frames(0.0), 1200);
        let low = Piece { pitch_cents: -6000.0, ..piece() };
        let mut v = Voice::new(&low, QueueGeneration(0), clip(480, MIX_RATE));
        // Classic floor −3,600 cents (an eighth); Wwise −2,400 (a quarter),
        // whose last position needs a following sample: ceil(479·4).
        assert_eq!(v.remaining_frames(0.0), 3840);
        v.set_pitch_limits(PitchLimits::WWISE);
        assert_eq!(v.remaining_frames(0.0), 1916);
    }

    fn wwise_voice(clip: Arc<Clip>) -> Voice {
        let mut v = Voice::new(&piece(), QueueGeneration(0), clip);
        v.set_pitch_limits(PitchLimits::WWISE);
        v
    }

    fn cents(c: f32) -> Controls {
        let mut x = controls();
        x.spatial.pitch_cents = c;
        x
    }

    /// Render a voice to its end in 1,024-frame blocks: (total, last fill).
    fn render_to_end(v: &mut Voice) -> (usize, usize) {
        let c = controls();
        let mut out = vec![0.0f32; BLOCK_FRAMES * MIX_CHANNELS];
        let mut send = vec![0.0f32; BLOCK_FRAMES * MIX_CHANNELS];
        let (mut total, mut mix) = (0usize, 0u64);
        loop {
            let p = v.render(&mut out, &mut send, BLOCK_FRAMES, [&c, &c], true, mix);
            total += p.frames;
            mix += BLOCK_FRAMES as u64;
            if p.finished || p.frames == 0 {
                return (total, p.frames);
            }
        }
    }

    /// m10-graph.md "Pitch" / h4-repeat.md "32 kHz sources": the 16.16
    /// step is `round(65536 · rate/48000 · 2^(cents/1200))` after the
    /// ±2,400-cent clamp; `0x14141ecf0` floors the per-sample transition.
    #[test]
    fn the_wwise_step_is_sixteen_sixteen() {
        assert_eq!(wwise_step(32_000, 0.0), 43_691);
        assert_eq!(wwise_step(48_000, 0.0), 65_536);
        assert_eq!(wwise_step(48_000, -200.0), 58_386);
        assert_eq!(wwise_step(48_000, 6_000.0), 262_144);
        assert_eq!(wwise_step(48_000, -6_000.0), 16_384);
        assert_eq!(ramp_step(2_000, 976, 0), 1_999);
        assert_eq!(ramp_step(2_000, 976, 1_023), 976);
        assert_eq!(ramp_step(976, 2_000, 0), 977);
        assert_eq!(ramp_step(500, 500, 7), 500);
    }

    /// h4-producer-end.md: WEM 47373149, 57,719 frames at 32 kHz, gave
    /// 86,577 valid 48 kHz frames (`ceil((57719−1)·65536/43691)`), the last
    /// block filling 561; WEM 905768268, 101,817 frames at 48 kHz (the unity
    /// copy), gave 101,817 with a last fill of 441. No padded tail.
    #[test]
    fn a_wwise_source_ends_where_its_last_position_has_a_following_sample() {
        let mut v = wwise_voice(clip(57_719, 32_000));
        assert!(v.is_fixed_point());
        assert_eq!(v.remaining_frames(0.0), 86_577);
        assert_eq!(render_to_end(&mut v), (86_577, 561));
        assert!(v.is_finished());
        let mut v = wwise_voice(clip(101_817, MIX_RATE));
        assert_eq!(v.remaining_frames(0.0), 101_817);
        assert_eq!(render_to_end(&mut v), (101_817, 441));
        // The classic interpolator is untouched.
        let v = Voice::new(&piece(), QueueGeneration(0), clip(57_719, 32_000));
        assert!(!v.is_fixed_point());
        assert_eq!(v.remaining_frames(0.0), 86_579);
    }

    /// h4-repeat.md "32 kHz sources": an independent linear interpolation
    /// over the decoder's PCM matched every native output sample; the 16.16
    /// position advances 43,691 per output frame. The unity copy is exact.
    #[test]
    fn a_wwise_voice_interpolates_linearly_at_the_fixed_point_cursor() {
        let src: Vec<f32> = (0..3_000).map(|i| quantized(((i * 37 % 101) as f32 / 101.0) - 0.5)).collect();
        let c = controls();
        let m = pan::matrix(1, &c.spatial)[0];
        let mut v = wwise_voice(samples_clip(src.clone(), 32_000, 1));
        let mut out = vec![0.0f32; 2 * 2048];
        let mut send = vec![0.0f32; 2 * 2048];
        // Two calls that split a block: phase carries across them.
        let a = v.render(&mut out, &mut send, 700, [&c, &c], true, 0).frames;
        let b = v.render(&mut out[a * MIX_CHANNELS..], &mut send, 2048 - a, [&c, &c], true, a as u64).frames;
        assert_eq!(a + b, 2048);
        for k in 0..2048u64 {
            let pos = k * 43_691;
            let (i, frac) = ((pos >> 16) as usize, (pos & 0xffff) as f32 / 65_536.0);
            let want = if frac == 0.0 { src[i] } else { src[i] + (src[i + 1] - src[i]) * frac };
            let got = out[k as usize * MIX_CHANNELS];
            assert!((got - want * m).abs() < 1e-6, "frame {k}: {got} vs {}", want * m);
        }
        assert_eq!(to_fixed(v.phase()), 2048 * 43_691);
        let mut v = wwise_voice(samples_clip(src.clone(), MIX_RATE, 1));
        let mut out = vec![0.0f32; 2 * 1024];
        v.render(&mut out, &mut send, 1024, [&c, &c], true, 0);
        for k in 0..1024 {
            assert_eq!(out[k * MIX_CHANNELS], src[k] * m);
        }
    }

    /// pitch-pcm.md #1: the step moves per output sample across the block,
    /// `old + floor((new − old)(i + 1)/1024)`, and the progress carries
    /// across calls that split the block.
    #[test]
    fn a_wwise_pitch_change_ramps_the_step_across_the_block() {
        let src: Vec<f32> = (0..10_000).map(|i| (i as f32 * 0.01).sin()).collect();
        let (zero, down) = (cents(0.0), cents(-200.0));
        let mut send = vec![0.0f32; 2 * 1024];
        let mut whole = wwise_voice(samples_clip(src.clone(), MIX_RATE, 1));
        let mut a = vec![0.0f32; 2 * 1024];
        whole.render(&mut a, &mut send, 1024, [&zero, &zero], true, 0);
        assert_eq!(to_fixed(whole.phase()), 1024 * 65_536);
        a.fill(0.0);
        whole.render(&mut a, &mut send, 1024, [&zero, &down], true, 1024);
        let (old, new) = (65_536i64, 58_386i64);
        let advance: i64 = (0..1024i64).map(|i| old + ((new - old) * (i + 1)).div_euclid(1024)).sum();
        assert_eq!(to_fixed(whole.phase()), (1024 * 65_536 + advance) as u64);
        // The same block in two calls (the controls split at frame 300).
        let mut split = wwise_voice(samples_clip(src, MIX_RATE, 1));
        let mut b = vec![0.0f32; 2 * 1024];
        split.render(&mut b, &mut send, 1024, [&zero, &zero], true, 0);
        b.fill(0.0);
        let mid = Controls::lerp(&zero, &down, 300.0 / 1024.0);
        let n = split.render(&mut b, &mut send, 300, [&zero, &mid], true, 1024).frames;
        split.render(&mut b[n * MIX_CHANNELS..], &mut send, 1024 - n, [&mid, &down], true, 1024 + n as u64);
        assert_eq!(split.phase(), whole.phase());
        assert_eq!(a, b);
        // Held at −200 cents the next block is steady at the new step.
        whole.render(&mut a, &mut send, 1024, [&down, &down], true, 2048);
        assert_eq!(to_fixed(whole.phase()), (1024 * 65_536 + advance + 1024 * new) as u64);
    }

    /// valhalla-wrap.md / h4-repeat.md: a Wwise seam keeps its 16.16 phase
    /// and reads the next piece's head, so two pieces equal one.
    #[test]
    fn a_wwise_seam_keeps_its_fixed_point_phase() {
        let whole = ramp_clip(400, 32_000, 0.0);
        let first = Arc::new(Clip { frames: 200, samples: Arc::new(Pcm::from(whole.samples.read(0..200).into_owned())), ..(*whole).clone() });
        let second = Arc::new(Clip { frames: 200, samples: Arc::new(Pcm::from(whole.samples.read(200..whole.samples.len()).into_owned())), ..(*whole).clone() });
        let c = controls();
        let mut send = vec![0.0f32; 2048];
        let mut reference = vec![0.0f32; 2048];
        let n = wwise_voice(Arc::clone(&whole)).render(&mut reference, &mut send, 1000, [&c, &c], true, 0).frames;
        assert_eq!(n, 599);
        let mut seamed = vec![0.0f32; 2048];
        let mut a = wwise_voice(Arc::clone(&first));
        assert!(a.set_continuation(Arc::clone(&second), 0, QueueGeneration(0), 1));
        let p = a.render(&mut seamed, &mut send, 1000, [&c, &c], true, 0);
        assert!(p.finished);
        let mut b = Voice::new(&Piece { seq: 1, ..piece() }, QueueGeneration(0), Arc::clone(&second));
        b.set_pitch_limits(PitchLimits::WWISE);
        b.continue_from(&first, a.end(), a.overshoot());
        b.continue_render_state(&a);
        let q = b.render(&mut seamed[p.frames * MIX_CHANNELS..], &mut send, 1000 - p.frames, [&c, &c], true, p.frames as u64);
        assert_eq!(p.frames + q.frames, n);
        for (x, y) in reference.iter().zip(seamed.iter()).take(n * MIX_CHANNELS) {
            assert!((x - y).abs() < 1e-6, "{x} vs {y}");
        }
    }

    #[test]
    fn a_wwise_loop_seam_preserves_active_pitch_and_filter_ramps() {
        let loop_start = 300;
        let source = samples_clip(
            (0..900).map(|i| (i * 37 % 101) as f32 / 101.0 - 0.5).collect(),
            32_000,
            1,
        );
        // The reference is the same PCM with one lap appended in place.
        let mut unrolled = source.samples.read(0..source.samples.len()).into_owned();
        unrolled.extend_from_slice(&source.samples.read(loop_start as usize..source.samples.len()));
        let unrolled = Arc::new(Clip {
            frames: unrolled.len() as u64,
            samples: Arc::new(Pcm::from(unrolled)),
            ..(*source).clone()
        });
        let make_voice = |piece: &Piece, clip: Arc<Clip>| {
            let mut voice = Voice::new(piece, QueueGeneration(0), clip);
            voice.set_pitch_limits(PitchLimits::WWISE);
            voice.set_lowpass_control(Some(10.0));
            voice.set_dry_lowpass_control(Some(20.0));
            voice
        };
        let mut reference = make_voice(&piece(), unrolled);
        let mut first = make_voice(&Piece { kind: PieceKind::Loop, ..piece() }, Arc::clone(&source));
        assert!(first.set_continuation(Arc::clone(&source), loop_start, QueueGeneration(0), 1));

        let mut steady = controls();
        steady.spatial.wet = 0.5;
        let mut down = steady;
        down.spatial.pitch_cents = -200.0;
        let width = BLOCK_FRAMES * MIX_CHANNELS;
        let (mut expected, mut expected_send) = (vec![0.0; width], vec![0.0; width]);
        for voice in [&mut reference, &mut first] {
            expected.fill(0.0);
            expected_send.fill(0.0);
            let p = voice.render(&mut expected, &mut expected_send, BLOCK_FRAMES, [&steady, &steady], true, 0);
            assert_eq!(p, VoiceProgress { frames: BLOCK_FRAMES, finished: false });
            voice.set_lowpass_control(Some(70.0));
            voice.set_dry_lowpass_control(Some(80.0));
        }
        expected.fill(0.0);
        expected_send.fill(0.0);

        let block_start = BLOCK_FRAMES as u64;
        let p = reference.render(&mut expected, &mut expected_send, BLOCK_FRAMES, [&down, &down], true, block_start);
        assert_eq!(p, VoiceProgress { frames: BLOCK_FRAMES, finished: false });
        let (mut actual, mut actual_send) = (vec![0.0; width], vec![0.0; width]);
        let p = first.render(&mut actual, &mut actual_send, BLOCK_FRAMES, [&down, &down], true, block_start);
        assert!(p.finished && (1..BLOCK_FRAMES).contains(&p.frames));
        assert_ne!(first.overshoot().fraction, 0.0);

        let mut next = make_voice(&Piece { seq: 1, start_frame: loop_start, ..piece() }, Arc::clone(&source));
        next.set_lowpass_control(Some(70.0));
        next.set_dry_lowpass_control(Some(80.0));
        next.continue_from(&source, first.end(), first.overshoot());
        next.continue_render_state(&first);
        let offset = p.frames * MIX_CHANNELS;
        let remaining = BLOCK_FRAMES - p.frames;
        let q = next.render(&mut actual[offset..], &mut actual_send[offset..], remaining, [&down, &down], true, block_start + p.frames as u64);
        assert_eq!(q, VoiceProgress { frames: remaining, finished: false });
        assert_eq!(to_fixed(next.phase()) + ((source.frames - loop_start) << 16), to_fixed(reference.phase()));
        assert_eq!(actual, expected);
        assert_eq!(actual_send, expected_send);
    }

    #[test]
    fn a_wwise_stop_cancels_loop_lookahead_before_the_seam() {
        let source = clip(8, MIX_RATE / 2);
        let mut voice = Voice::new(&Piece { start_frame: 5, ..piece() }, QueueGeneration(0), Arc::clone(&source));
        voice.set_pitch_limits(PitchLimits::WWISE);
        assert!(voice.set_continuation(Arc::clone(&source), 2, QueueGeneration(0), 1));
        assert!(voice.set_continuation_head(Arc::from([0.75f32; 3])));
        assert_eq!(voice.remaining_frames(0.0), 6);

        // Without loop lookahead the resampler stops at the last source
        // sample, even though the fade would outlast the piece.
        voice.fade_out(12);
        assert!(voice.continuation().is_none());
        assert!(!voice.set_continuation(source, 2, QueueGeneration(0), 2));
        assert_eq!(voice.remaining_frames(0.0), 4);
        let c = controls();
        let (mut out, mut send) = ([0.0; 16], [0.0; 16]);
        let p = voice.render(&mut out, &mut send, 8, [&c, &c], true, 0);
        assert_eq!(p, VoiceProgress { frames: 4, finished: true });
        assert_eq!(voice.phase(), Phase::at(7));
        assert_eq!(out[4 * MIX_CHANNELS..], [0.0; 8]);
    }

    #[test]
    fn a_long_virtual_advance_from_a_wwise_seek_keeps_the_fraction_on_resume() {
        let source = clip(8_000, MIX_RATE / 2);
        let mut voice = Voice::new(&Piece { start_frame: 17, ..piece() }, QueueGeneration(0), Arc::clone(&source));
        voice.set_pitch_limits(PitchLimits::WWISE);
        let mut c = controls();
        c.spatial.wet = 0.5;
        let mut out = [1.0; MIX_CHANNELS];
        let mut send = [1.0; MIX_CHANNELS];
        let p = voice.render(&mut out, &mut send, 12_001, [&c, &c], false, 0);
        assert_eq!(p, VoiceProgress { frames: 12_001, finished: false });
        assert_eq!(voice.phase(), Phase { frame: 6_017, fraction: 0.5 });
        assert_eq!(out, [1.0; MIX_CHANNELS]);
        assert_eq!(send, [1.0; MIX_CHANNELS]);

        assert_eq!(voice.rewind(4_096, 0.0), 4_096);
        assert_eq!(voice.phase(), Phase { frame: 3_969, fraction: 0.5 });
        out.fill(0.0);
        send.fill(0.0);
        let p = voice.render(&mut out, &mut send, 1, [&c, &c], true, 12_001);
        assert_eq!(p, VoiceProgress { frames: 1, finished: false });
        let sample = (source.sample(3_969, 0) + source.sample(3_970, 0)) * 0.5;
        let gain = pan::matrix(1, &c.spatial)[0];
        assert!((out[0] - sample * gain).abs() < 1e-6);
        assert_eq!(voice.phase(), Phase::at(3_970));
        assert_eq!(voice.rewind(u64::MAX, 0.0), 7_906);
        assert_eq!(voice.phase(), Phase::at(17));
    }

    #[test]
    fn a_wwise_rewind_moves_back_in_whole_steps() {
        let mut v = wwise_voice(clip(10_000, 32_000));
        let c = controls();
        let mut out = vec![0.0f32; 4096];
        let mut send = vec![0.0f32; 4096];
        v.render(&mut out, &mut send, 2048, [&c, &c], true, 0);
        assert_eq!(v.rewind(1000, 0.0), 1000);
        assert_eq!(to_fixed(v.phase()), 1048 * 43_691);
        assert_eq!(v.rewind(5000, 0.0), 1048);
        assert_eq!(v.source_position(), 0);
    }

    /// Run `voice` over blocks of LPF controls and a reference biquad that
    /// steps the control in eighths from the last block's value
    /// (`wwise-dsp.md` §1 "Time behavior": 10 → 90 gave 20, 30, … 90).
    #[test]
    fn the_wwise_lpf_control_moves_in_eight_steps_per_block() {
        let src: Vec<f32> = (0..4096).map(|i| quantized(((i * 53 % 97) as f32 / 97.0) - 0.5)).collect();
        let c = controls();
        let m = pan::matrix(1, &c.spatial)[0];
        let mut send = vec![0.0f32; 2 * 1024];
        let blocks = [10.0f32, 90.0, 90.0];
        let mut v = Voice::new(&piece(), QueueGeneration(0), samples_clip(src.clone(), MIX_RATE, 1));
        let mut got = vec![0.0f32; 2 * 1024 * blocks.len()];
        for (b, &l) in blocks.iter().enumerate() {
            v.set_lowpass_control(Some(l));
            let o = b * 1024;
            // The middle block in four 256-frame calls: the steps continue.
            if b == 1 {
                for q in 0..4 {
                    let s = o + q * 256;
                    v.render(&mut got[s * MIX_CHANNELS..], &mut send, 256, [&c, &c], true, s as u64);
                }
            } else {
                v.render(&mut got[o * MIX_CHANNELS..], &mut send, 1024, [&c, &c], true, o as u64);
            }
        }
        let mut f = Biquad::default();
        let mut last = blocks[0];
        for (b, &l) in blocks.iter().enumerate() {
            for i in 0..1024 {
                if i % 128 == 0 {
                    let j = (i / 128) as f32;
                    let x = if last == l { l } else { last + (l - last) * (j + 1.0) / 8.0 };
                    f.set_cutoff(lpf_cutoff_hz(x));
                }
                let k = b * 1024 + i;
                let want = f.process(0, src[k] * m);
                assert!((got[k * MIX_CHANNELS] - want).abs() < 1e-6, "frame {k}");
            }
            last = l;
        }
        // The eighths of 10 → 90 are the measured 20, 30, … 90.
        assert_eq!((0..8).map(|j| 10.0 + 80.0 * (j + 1) as f32 / 8.0).collect::<Vec<_>>(), vec![20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0]);
        // Bypass passes the signal through.
        let mut v = Voice::new(&piece(), QueueGeneration(0), samples_clip(src.clone(), MIX_RATE, 1));
        v.set_lowpass_control(None);
        let mut out = vec![0.0f32; 2 * 64];
        v.render(&mut out, &mut send, 64, [&c, &c], true, 0);
        assert_eq!(out[2], src[1] * m);
    }

    /// acoustic-dsp.md #34, measured in `halo4_tag_test` (`0x1413D1EF0`,
    /// `0x1413EC8E0`): the voice LPF filters the source before the room
    /// send (both paths), the dry LPF only the dry path after it; the two
    /// run in series, so a dry path under both is darker than under either.
    #[test]
    fn the_two_wwise_lpf_nodes_run_in_series() {
        let src: Vec<f32> = (0..2048).map(|i| quantized(((i * 53 % 97) as f32 / 97.0) - 0.5)).collect();
        let mut c = controls();
        c.spatial.wet = 1.0;
        let m = pan::matrix(1, &c.spatial)[0];
        let run = |voice: Option<f32>, dry: Option<f32>| {
            let mut v = Voice::new(&piece(), QueueGeneration(0), samples_clip(src.clone(), MIX_RATE, 1));
            v.set_lowpass_control(voice);
            v.set_dry_lowpass_control(dry);
            let mut out = vec![0.0f32; 2 * 1024];
            let mut send = vec![0.0f32; 2 * 1024];
            v.render(&mut out, &mut send, 1024, [&c, &c], true, 0);
            (out, send)
        };
        let energy = |b: &[f32]| b.iter().map(|x| x * x).sum::<f32>();
        // Voice node only: out and send are the same filtered signal.
        let (out, send) = run(Some(60.0), None);
        let mut f = Biquad::default();
        f.set_cutoff(lpf_cutoff_hz(60.0));
        for i in 0..1024 {
            let want = f.process(0, src[i] * m);
            assert!((out[i * MIX_CHANNELS] - want).abs() < 1e-6, "frame {i}");
            assert!((send[i * MIX_CHANNELS] - want).abs() < 1e-6, "send frame {i}");
        }
        // Dry node only: the send stays clean, the dry path is filtered.
        let (out, send) = run(None, Some(60.0));
        let mut f = Biquad::default();
        f.set_cutoff(lpf_cutoff_hz(60.0));
        for i in 0..1024 {
            assert_eq!(send[i * MIX_CHANNELS], src[i] * m);
            let want = f.process(0, src[i] * m);
            assert!((out[i * MIX_CHANNELS] - want).abs() < 1e-6, "frame {i}");
        }
        // Both: the dry path is the cascade (never the maximum of the two).
        let (both, send) = run(Some(60.0), Some(60.0));
        let (one, _) = run(Some(60.0), None);
        let (mut a, mut b) = (Biquad::default(), Biquad::default());
        a.set_cutoff(lpf_cutoff_hz(60.0));
        b.set_cutoff(lpf_cutoff_hz(60.0));
        for i in 0..1024 {
            let want = b.process(0, a.process(0, src[i] * m));
            assert!((both[i * MIX_CHANNELS] - want).abs() < 1e-6, "frame {i}");
        }
        assert!(energy(&both) < energy(&one));
        assert!((energy(&send) - energy(&one)).abs() < 1e-3, "the send hears only the voice node");
    }

    /// ce-vorbis.md: a gapless CE Ogg piece opens with the crosslapped
    /// head (`0x87B590` → `ov_crosslap`), and the predecessor's seam reads
    /// the same head.
    #[test]
    fn a_crosslapped_head_replaces_the_opening_frames() {
        let c = controls();
        let m = pan::matrix(1, &c.spatial)[0];
        let x = clip(100, MIX_RATE);
        let mut v = Voice::new(&piece(), QueueGeneration(0), Arc::clone(&x));
        v.set_head(Arc::from(vec![0.9f32; 10]));
        let mut out = vec![0.0f32; 200];
        let mut send = vec![0.0f32; 200];
        v.render(&mut out, &mut send, 100, [&c, &c], true, 0);
        for k in 0..100u64 {
            let want = if k < 10 { 0.9 } else { x.sample(k, 0) };
            assert_eq!(out[k as usize * MIX_CHANNELS], want * m);
        }
        // Across a resampled seam the predecessor reads the head too.
        let whole = ramp_clip(400, 44_100, 0.0);
        let first = Arc::new(Clip { frames: 200, samples: Arc::new(Pcm::from(whole.samples.read(0..200).into_owned())), ..(*whole).clone() });
        let mut raw = whole.samples.read(200..whole.samples.len()).into_owned();
        raw[..20].fill(i16::MIN);
        let second = Arc::new(Clip { frames: 200, samples: Arc::new(Pcm::from(raw)), ..(*whole).clone() });
        let head: Arc<[f32]> = (200..220).map(|frame| whole.sample(frame, 0)).collect();
        let mut reference = vec![0.0f32; 1024];
        let n = Voice::new(&piece(), QueueGeneration(0), Arc::clone(&whole)).render(&mut reference, &mut send, 400, [&c, &c], true, 0).frames;
        let mut seamed = vec![0.0f32; 1024];
        let mut a = Voice::new(&piece(), QueueGeneration(0), Arc::clone(&first));
        assert!(!a.set_continuation_head(Arc::clone(&head)));
        assert!(a.set_continuation(Arc::clone(&second), 0, QueueGeneration(0), 1));
        assert!(a.set_continuation_head(Arc::clone(&head)));
        let p = a.render(&mut seamed, &mut send, 400, [&c, &c], true, 0);
        let mut b = Voice::new(&Piece { seq: 1, ..piece() }, QueueGeneration(0), Arc::clone(&second));
        b.set_head(head);
        b.continue_from(&first, a.end(), a.overshoot());
        let q = b.render(&mut seamed[p.frames * MIX_CHANNELS..], &mut send, 400 - p.frames, [&c, &c], true, p.frames as u64);
        assert_eq!(p.frames + q.frames, n);
        for (x, y) in reference.iter().zip(seamed.iter()).take(n * MIX_CHANNELS) {
            assert!((x - y).abs() < 1e-6, "{x} vs {y}");
        }
    }
}
