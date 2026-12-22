//! The world's room (spec §8.2 "Tail ownership"): a Freeverb-style reverb
//! (eight damped combs and four allpasses a channel, Jezar's public-domain
//! tuning) parameterized from the environment's I3DL2-style
//! [`RoomParams`].
//!
//! **Coverage: measured approximation.** A modeled room is not the games'
//! Windows reverb (spec §8.2; research `acoustic-dsp.md` §3: the titles hand
//! these parameters to XAudio2 / EAX backends whose output is not emulated
//! here). Decay time, HF ratio, diffusion, density, the reflection and late
//! delays and the room / reflections / reverb levels shape the response;
//! the mapping is this crate's.
//!
//! **Per title** ([`WorldReverb::set_game`]): the parameters first pass
//! through the title's own conversion as the research measured it
//! ([`ReverbRules`], [`title_parameters`], [`ReverbTuning::with_rules`]):
//! ODST's XAudio2 parameter quantization, Halo 2's normalized room and
//! reflections controls, and Reach's per-parameter slew of a retuned slot
//! ([`slew_frequency_hz`], [`slew_level_db`]). These are parameter parity,
//! not an emulation of the titles' reverb output.
//!
//! **Wwise auxiliary buses** ([`RoomSlotParams::effect`]): a slot holding a
//! Halo 4 / H2AMP RoomVerb or Matrix Reverb bus runs that plug-in as the
//! game's code does ([`crate::wwise::aux_reverb`], sample-exact against the
//! native routines) instead of the Freeverb body, on the channel layout the
//! game gives the bus for the session's output ([`native_layout`]: stereo,
//! 5.1 for quad and 5.1, 7.1); a surround instance's planes land on the
//! speakers as the game's sink interleaves them ([`speaker_planes`]). A
//! Wwise voice sends into a surround instance on every plane, panned as its
//! dry path to the bus's speakers ([`native_send_layout`],
//! [`WorldReverb::own_send_width`]); the shared stereo send still lands on
//! the front pair ([`Reverb::process_native_speakers`]). The slot keeps its
//! bookkeeping (input weight, own sends, outputs, guard).
//!
//! The rooms belong to the world, not to their last sender: tails continue
//! after every voice stops. Each room the listener hears holds one of the
//! world's preallocated slots ([`WorldReverb`]); a room change moves slot
//! input weights, never clears a ringing slot, and each outgoing room fades
//! with its own timing while its tail decays.

use blam_sim::sound::sound_commands::{RoomParams, RoomSlot};
use blam_tags::game::GameId;

use super::bus::{Ramp, db_to_linear, ms_to_frames};
use super::layout::OutputLayout;
use crate::MIX_RATE;
use crate::audio_rules::{AudioRules, ReverbRules};
use crate::wwise::aux_reverb::{AuxReverb, AuxReverbParams};
use crate::wwise::matrix_reverb::ReturnLayout;

/// Freeverb's comb and allpass lengths at 44.1 kHz.
const COMB_TUNING: [usize; 8] = [1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617];
const ALLPASS_TUNING: [usize; 4] = [556, 441, 341, 225];
/// The right channel's extra length.
const STEREO_SPREAD: usize = 23;
/// Input scale and output scale (Freeverb's `fixedgain` and `scalewet`).
const INPUT_GAIN: f32 = 0.015;
const OUTPUT_GAIN: f32 = 3.0;
/// Longest predelay: 300 ms of reflections plus 100 ms of late delay
/// (ODST clamps reflections to 1…299 ms and the late delay below 85 ms,
/// research `acoustic-dsp.md` "ODST reverb").
const MAX_PREDELAY_FRAMES: usize = (MIX_RATE as usize * 400) / 1000 + 1;
/// A reverb output above this is runaway feedback; the slot is reset.
pub const RUNAWAY_LIMIT: f32 = 16.0;

fn scaled(len: usize, scale: f32) -> usize {
    ((len as f32 * scale * MIX_RATE as f32 / 44_100.0) as usize).max(1)
}

#[derive(Debug, Clone)]
struct Comb {
    buffer: Vec<f32>,
    len: usize,
    index: usize,
    filter: f32,
    feedback: f32,
    damp: f32,
}

impl Comb {
    fn new(max_len: usize) -> Self {
        Comb { buffer: vec![0.0; max_len.max(1)], len: max_len.max(1), index: 0, filter: 0.0, feedback: 0.5, damp: 0.2 }
    }

    #[inline]
    fn process(&mut self, input: f32) -> f32 {
        let i = self.index;
        let out = self.buffer.get(i).copied().unwrap_or(0.0);
        self.filter = out * (1.0 - self.damp) + self.filter * self.damp;
        if let Some(slot) = self.buffer.get_mut(i) {
            *slot = input + self.filter * self.feedback;
        }
        self.index = if i + 1 >= self.len { 0 } else { i + 1 };
        out
    }

    fn clear(&mut self) {
        self.buffer.fill(0.0);
        self.filter = 0.0;
        self.index = 0;
    }
}

#[derive(Debug, Clone)]
struct Allpass {
    buffer: Vec<f32>,
    len: usize,
    index: usize,
    feedback: f32,
}

impl Allpass {
    fn new(max_len: usize) -> Self {
        Allpass { buffer: vec![0.0; max_len.max(1)], len: max_len.max(1), index: 0, feedback: 0.5 }
    }

    #[inline]
    fn process(&mut self, input: f32) -> f32 {
        let i = self.index;
        let delayed = self.buffer.get(i).copied().unwrap_or(0.0);
        if let Some(slot) = self.buffer.get_mut(i) {
            *slot = input + delayed * self.feedback;
        }
        self.index = if i + 1 >= self.len { 0 } else { i + 1 };
        delayed - input
    }

    fn clear(&mut self) {
        self.buffer.fill(0.0);
        self.index = 0;
    }
}

/// What a [`RoomParams`] turns into.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReverbTuning {
    pub comb_feedback: [f32; 8],
    pub damp: f32,
    pub allpass_feedback: f32,
    pub delay_scale: f32,
    pub reflections_frames: usize,
    pub late_frames: usize,
    pub early_gain: f32,
    pub late_gain: f32,
    pub hf_gain: f32,
    pub hf_coefficient: f32,
}

/// A percentage or a fraction, as `0..=1`.
fn unit(v: f32) -> f32 {
    let v = if v.is_finite() { v } else { 1.0 };
    (if v > 1.0 { v / 100.0 } else { v }).clamp(0.0, 1.0)
}

/// A room's parameters as the title's backend receives them (research
/// `acoustic-dsp.md` §3, `verify_dsp.py`):
///
/// - **ODST** ([`ReverbRules::hundredths`]; `0x140788610` →
///   `0x1407878F0`, the 57-byte XAudio2 parameter structure; 37/37
///   environments): room, room HF, reflections and late-reverb levels
///   truncated to hundredths of a dB; the reflections delay
///   `trunc(clamp(ms, 1, 299))` ms; the late delay
///   `trunc(min(ms, 84))` ms (85 and up become 84); diffusion in fifteenths
///   (`trunc(15·d)`); density in percent; an HF ratio at or above one
///   multiplies the decay time (`decay · max(1, ratio)`: it moves the low
///   EQ, while a ratio below one moves the high EQ, the damping here). The
///   wet/dry mix starts at 100 % wet, which the room return already is.
/// - Every other title passes them through unchanged (Halo 2's normalized
///   levels are applied in [`ReverbTuning::with_rules`]).
pub fn title_parameters(room: &RoomParams, rules: &ReverbRules) -> RoomParams {
    let mut r = room.clone();
    if rules.hundredths {
        let hundredths = |db: f32| if db.is_finite() { (db * 100.0).trunc() / 100.0 } else { db };
        r.room_db = hundredths(r.room_db);
        r.room_hf_db = hundredths(r.room_hf_db);
        r.reflections_db = hundredths(r.reflections_db);
        r.reverb_db = hundredths(r.reverb_db);
        if r.reflections_delay_s.is_finite() {
            r.reflections_delay_s = (r.reflections_delay_s * 1000.0).clamp(1.0, 299.0).trunc() / 1000.0;
        }
        if r.reverb_delay_s.is_finite() {
            r.reverb_delay_s = (r.reverb_delay_s * 1000.0).clamp(0.0, 84.0).trunc() / 1000.0;
        }
        let d = unit(r.diffusion);
        r.diffusion = (15.0 * d).trunc() / 15.0;
        // Percent: the fraction to two decimals (the backend's whole percent
        // is `density · 100`).
        r.density = unit(r.density);
        if r.decay_hf_ratio.is_finite() && r.decay_time_s.is_finite() {
            r.decay_time_s *= r.decay_hf_ratio.max(1.0);
        }
    }
    r
}

/// Halo 2's normalized room control: `clamp((room + 100) / 100, 0, 1)`
/// (`0x48DB60`, slice `0x48E35D–0x48E4A6`, 175 weighted pairs from all 35
/// environments; `acoustic-dsp.md` "CE vs H2"). The room levels are already
/// mixed by the slot weights, as the game mixes them before converting.
pub fn h2_room_control(room_db: f32) -> f32 {
    if room_db.is_finite() { ((room_db + 100.0) / 100.0).clamp(0.0, 1.0) } else { 0.0 }
}

/// Halo 2's normalized reflections control:
/// `clamp((reflections + 100) / 110, 0, 1)` (same source as
/// [`h2_room_control`]).
pub fn h2_reflections_control(reflections_db: f32) -> f32 {
    if reflections_db.is_finite() { ((reflections_db + 100.0) / 110.0).clamp(0.0, 1.0) } else { 0.0 }
}

/// The room's level stages: early and late output gains, the room-HF shelf
/// gain and its coefficient.
fn level_stages(room_db: f32, room_hf_db: f32, reflections_db: f32, reverb_db: f32, hf_reference_hz: f32, rules: ReverbRules) -> (f32, f32, f32, f32) {
    let (early, late) = if rules.normalized {
        // Halo 2's backend takes the two normalized controls (backend
        // parameters, not sample gains: here applied as the room's linear
        // output level and the reflections' level, a labelled
        // approximation of the H2 backend).
        let room = h2_room_control(room_db);
        (room * h2_reflections_control(reflections_db), room * db_to_linear(reverb_db))
    } else {
        (db_to_linear(room_db + reflections_db), db_to_linear(room_db + reverb_db))
    };
    let hf_reference = if hf_reference_hz.is_finite() && hf_reference_hz > 20.0 { hf_reference_hz.min(20_000.0) } else { 5_000.0 };
    let hf_gain = db_to_linear(room_hf_db.min(0.0)).max(db_to_linear(-60.0));
    (early, late, hf_gain, (-2.0 * std::f32::consts::PI * hf_reference / MIX_RATE as f32).exp())
}

impl ReverbTuning {
    /// The tuning of `room` with no title conversion.
    pub fn from_room(room: &RoomParams) -> Self {
        Self::with_rules(room, &AudioRules::of(None).reverb)
    }

    /// The tuning of `room` after a title's parameter conversion
    /// ([`title_parameters`]; Halo 2's normalized levels).
    pub fn with_rules(room: &RoomParams, rules: &ReverbRules) -> Self {
        let room = &title_parameters(room, rules);
        let density = unit(room.density);
        let diffusion = unit(room.diffusion);
        let delay_scale = 0.6 + 0.4 * density;
        let decay = if room.decay_time_s.is_finite() { room.decay_time_s.clamp(0.1, 20.0) } else { 1.49 };
        let mut comb_feedback = [0.0; 8];
        for (fb, &len) in comb_feedback.iter_mut().zip(COMB_TUNING.iter()) {
            // T60: the comb's loop gain loses 60 dB over `decay` seconds.
            let frames = scaled(len, delay_scale) as f32;
            *fb = 10f32.powf(-3.0 * frames / (decay * MIX_RATE as f32)).clamp(0.0, 0.98);
        }
        let hf_ratio = if room.decay_hf_ratio.is_finite() { room.decay_hf_ratio.clamp(0.1, 2.0) } else { 0.83 };
        let damp = ((1.0 - hf_ratio).clamp(0.0, 0.9) * 0.8).clamp(0.0, 0.72);
        let reflections_s = if room.reflections_delay_s.is_finite() { room.reflections_delay_s.clamp(0.0, 0.3) } else { 0.0 };
        let late_s = if room.reverb_delay_s.is_finite() { room.reverb_delay_s.clamp(0.0, 0.1) } else { 0.0 };
        let reflections_frames = ((reflections_s * MIX_RATE as f32) as usize).min(MAX_PREDELAY_FRAMES - 1);
        let late_frames = (((reflections_s + late_s) * MIX_RATE as f32) as usize).min(MAX_PREDELAY_FRAMES - 1);
        let (early_gain, late_gain, hf_gain, hf_coefficient) = level_stages(room.room_db, room.room_hf_db, room.reflections_db, room.reverb_db, room.hf_reference_hz, *rules);
        ReverbTuning { comb_feedback, damp, allpass_feedback: 0.3 + 0.4 * diffusion, delay_scale, reflections_frames, late_frames, early_gain, late_gain, hf_gain, hf_coefficient }
    }
}

/// Reach's frequency slew (`0x1400C6260`, `acoustic-dsp.md` §3, 27 vectors
/// in `verify_dsp.py`): a frequency moves toward `target` by at most a
/// factor of `2^step` per update, `step = dt / interpolation_seconds`:
/// `min(old·2^step, max(target, old·2^−step))`. Octaves, not linear Hz.
pub fn slew_frequency_hz(old: f32, target: f32, step: f32) -> f32 {
    if !old.is_finite() || old <= 0.0 || !step.is_finite() {
        return target;
    }
    let step = step.max(0.0);
    (old * 2f32.powf(step)).min(target.max(old * 2f32.powf(-step)))
}

/// Reach's level slew (same routine): a dB value moves toward `target` by
/// at most `64·step` dB per update.
pub fn slew_level_db(old: f32, target: f32, step: f32) -> f32 {
    if !old.is_finite() || !step.is_finite() {
        return target;
    }
    let limit = 64.0 * step.max(0.0);
    old + (target - old).clamp(-limit, limit)
}

/// The slewed parameters of a Reach slot retuned while it rings: the HF
/// reference (Hz) and the room, room-HF, reflections and reverb levels
/// (dB), moving toward the new preset at the measured limits.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Slew {
    now: [f32; 5],
    target: [f32; 5],
    /// The new room's interpolation time, seconds.
    seconds: f32,
}

fn slew_values(room: &RoomParams) -> [f32; 5] {
    [room.hf_reference_hz, room.room_db, room.room_hf_db, room.reflections_db, room.reverb_db]
}

impl Slew {
    /// Advance by `frames` mix frames. Exact whatever the span size: the
    /// per-update limits compose (`2^a·2^b = 2^(a+b)`, dB adds).
    fn advance(&mut self, frames: usize) -> bool {
        let step = frames as f32 / MIX_RATE as f32 / self.seconds.max(1.0e-6);
        let [hf, rest @ ..] = &mut self.now;
        let [hf_target, rest_target @ ..] = self.target;
        *hf = slew_frequency_hz(*hf, hf_target, step);
        for (v, t) in rest.iter_mut().zip(rest_target) {
            *v = slew_level_db(*v, t, step);
        }
        self.now == self.target
    }
}

/// One reverb slot.
#[derive(Debug, Clone)]
pub struct Reverb {
    combs: [Vec<Comb>; 2],
    allpasses: [Vec<Allpass>; 2],
    predelay: Vec<[f32; 2]>,
    write: usize,
    hf_state: [f32; 2],
    tuning: Option<ReverbTuning>,
    /// The send routed into this slot (crossfaded on a room change).
    pub input: Ramp,
    /// The room it models, for the snapshot.
    pub environment: Option<String>,
    /// Frames of silent output while receiving nothing; once a span passes
    /// quietly the slot clears and stops processing.
    quiet: bool,
    pub runaway_resets: u64,
    /// The title's parameter conversion and slew.
    rules: &'static ReverbRules,
    /// The room as last configured (before the title conversion).
    params: Option<RoomParams>,
    /// A Reach preset retune still moving toward its target.
    slew: Option<Slew>,
    /// The Wwise plug-in this slot runs instead of the Freeverb body
    /// ([`Self::set_native`]).
    native: Option<Box<AuxReverb>>,
    /// Frames of silent input in a row (a native instance's return lags
    /// its input: [`AuxReverb::latency`]).
    silent_run: u64,
    /// The channel layout a native instance runs on ([`native_layout`]).
    native_layout: ReturnLayout,
}

impl Default for Reverb {
    fn default() -> Self {
        Self::new()
    }
}

impl Reverb {
    /// A slot with buffers for the longest tuning (no room yet).
    pub fn new() -> Self {
        let combs: [Vec<Comb>; 2] = [0usize, STEREO_SPREAD].map(|spread| COMB_TUNING.iter().map(|&n| Comb::new(scaled(n + spread, 1.0))).collect());
        let allpasses: [Vec<Allpass>; 2] = [0usize, STEREO_SPREAD].map(|spread| ALLPASS_TUNING.iter().map(|&n| Allpass::new(scaled(n + spread, 1.0))).collect());
        Reverb { combs, allpasses, predelay: vec![[0.0; 2]; MAX_PREDELAY_FRAMES], write: 0, hf_state: [0.0; 2], tuning: None, input: Ramp::new(0.0), environment: None, quiet: true, runaway_resets: 0, rules: &AudioRules::of(None).reverb, params: None, slew: None, native: None, silent_run: 0, native_layout: ReturnLayout::Stereo }
    }

    /// Tune for `room`. A slot that is quiet starts from clean history; a
    /// slot still ringing keeps its history and is retuned in place (its
    /// delay lines shorten or lengthen under the tail), so a preset write
    /// never cuts a tail (research `odst-reverb-handoff.md`: the stone preset
    /// is written onto the slot the hallway faded out of;
    /// `h3-guardian-wet.md`: "a zero input weight need not clear an effect's
    /// history").
    ///
    /// On Reach a ringing slot's HF reference and levels slew to the new
    /// preset over its interpolation time ([`slew_frequency_hz`],
    /// [`slew_level_db`]) rather than stepping.
    ///
    /// ODST does not slew a preset: its slot advance (`atlas_tag_test`
    /// `0x14033AF90`, read 2026-12-16) copies the slot's environment id
    /// and interpolation speed and slews only the slot's weight (toward 1
    /// when wanted, toward 0 otherwise, by `dt × speed` an update) and its
    /// directional fields: two arc angles by at most `π × dt × speed`
    /// (taken at once while the slot's weight is ≤ 0.001) and two linear
    /// fields by `dt × speed`; the publisher then writes the preset whole
    /// (`odst-reverb-handoff.md`: one write per new environment, at the
    /// slot's first nonzero step). So an ODST retune steps here, as Halo 3's
    /// does; the weight and directional slews are the world's slot state
    /// (blam-sim `sound_environment_state`), which the session receives as
    /// stepped `SetRooms` values.
    pub fn configure(&mut self, room: &RoomParams) {
        let mut tuning = ReverbTuning::with_rules(room, self.rules);
        let ringing = !self.quiet && self.tuning.is_some();
        let moving = self.slew.take();
        if ringing
            && self.rules.slews
            && room.transition_ms.is_finite()
            && room.transition_ms > 0.0
            && let Some(previous) = &self.params
        {
            let slew = Slew { now: moving.map_or(slew_values(previous), |s| s.now), target: slew_values(room), seconds: room.transition_ms / 1000.0 };
            if slew.now.iter().all(|v| v.is_finite()) && slew.now != slew.target {
                let [hf, room_db, room_hf_db, reflections_db, reverb_db] = slew.now;
                (tuning.early_gain, tuning.late_gain, tuning.hf_gain, tuning.hf_coefficient) = level_stages(room_db, room_hf_db, reflections_db, reverb_db, hf, *self.rules);
                self.slew = Some(slew);
            }
        }
        for (side, spread) in [(0usize, 0usize), (1, STEREO_SPREAD)] {
            if let Some(combs) = self.combs.get_mut(side) {
                for (comb, (&n, &fb)) in combs.iter_mut().zip(COMB_TUNING.iter().zip(tuning.comb_feedback.iter())) {
                    comb.len = scaled(n + spread, tuning.delay_scale).min(comb.buffer.len()).max(1);
                    comb.index %= comb.len;
                    comb.feedback = fb;
                    comb.damp = tuning.damp;
                }
            }
            if let Some(allpasses) = self.allpasses.get_mut(side) {
                for (ap, &n) in allpasses.iter_mut().zip(ALLPASS_TUNING.iter()) {
                    ap.len = scaled(n + spread, tuning.delay_scale).min(ap.buffer.len()).max(1);
                    ap.index %= ap.len;
                    ap.feedback = tuning.allpass_feedback;
                }
            }
        }
        if !ringing {
            self.clear();
        }
        self.tuning = Some(tuning);
        self.environment = Some(room.environment.clone());
        self.params = Some(room.clone());
    }

    /// Run `effect` (a Wwise auxiliary bus's RoomVerb or Matrix Reverb) in
    /// place of the Freeverb body, on an instance in send mode
    /// ([`AuxReverb`]), or stop running one (`None`). The same parameters
    /// keep the running instance and its tail (the same bus, still in its
    /// slot). Changed parameters of the same plug-in are loaded into the
    /// running instance, as the plug-in's parameter object takes them
    /// (`AuxReverb::set_params`: the next process call rebuilds only what
    /// they touch and ramps the levels, `0x14145CD70`/`0x141460920`), so a
    /// retuned RoomVerb bus keeps its tail; a Matrix Reverb block load
    /// restarts its network, as the plug-in's does (`0x14142D700`). An
    /// effect RTPC is a single write ([`Self::set_native_param`]). Another plug-in
    /// starts a fresh instance (the game allocates one per bus; a slot taken
    /// by another bus drops its instance first: [`WorldReverb`]'s `assign`).
    /// Parameters the native initialization rejects leave the slot without
    /// one (Freeverb).
    pub fn set_native(&mut self, effect: Option<&AuxReverbParams>) {
        match effect {
            Some(p) => {
                if let Some(n) = self.native.as_mut()
                    && n.layout() == self.native_layout
                    && (n.params() == p || n.set_params(p))
                {
                    return;
                }
                self.native = AuxReverb::new(p, MIX_RATE, self.native_layout).map(Box::new);
            }
            None => self.native = None,
        }
    }

    /// Write one parameter of the running native instance by the plug-in's
    /// id: an effect RTPC's value on the bus's RoomVerb or Matrix Reverb
    /// (`AuxReverb::set_param`; the ids are the plug-ins' own, e.g. RoomVerb
    /// 61 and 62, the early and late levels in dB, which two Halo 4
    /// RoomVerb share sets drive from a game parameter). `false` when the
    /// slot runs none.
    pub fn set_native_param(&mut self, id: u16, value: f32) -> bool {
        match self.native.as_mut() {
            Some(n) => {
                n.set_param(id, value.to_le_bytes());
                true
            }
            None => false,
        }
    }

    /// Run a native instance on `layout` (the output's: [`native_layout`]).
    /// A running instance on another layout is replaced by a fresh one (the
    /// game rebuilds its buses on a device change; the tail is lost).
    pub fn set_native_layout(&mut self, layout: ReturnLayout) {
        if self.native_layout == layout {
            return;
        }
        self.native_layout = layout;
        let params = self.native.as_ref().map(|n| n.params().clone());
        self.native = None;
        self.set_native(params.as_ref());
    }

    /// Whether this slot's return is a native instance on more than two
    /// channels (it lands on the speakers itself: [`Self::process_native_speakers`]).
    pub fn native_is_surround(&self) -> bool {
        self.native.as_ref().is_some_and(|n| n.layout().channels() > 2)
    }

    /// The Wwise plug-in this slot runs, if any.
    pub fn native(&self) -> Option<&AuxReverbParams> {
        self.native.as_ref().map(|n| n.params())
    }

    /// The title's rules from the next [`Self::configure`] (the current
    /// preset is converted again). The rules already in force, the same row
    /// of [`AudioRules::of`], leave a running slew alone.
    pub fn set_rules(&mut self, rules: &'static ReverbRules) {
        if std::ptr::eq(self.rules, rules) {
            return;
        }
        self.rules = rules;
        self.slew = None;
        if let (Some(room), Some(t)) = (self.params.clone(), self.tuning.as_mut()) {
            *t = ReverbTuning::with_rules(&room, rules);
        }
    }

    /// The input weight now.
    pub fn weight(&self) -> f32 {
        self.input.value()
    }

    /// Whether the slot's tail has died away (nothing left to ring).
    pub fn is_quiet(&self) -> bool {
        self.quiet
    }

    fn clear(&mut self) {
        for side in &mut self.combs {
            side.iter_mut().for_each(Comb::clear);
        }
        for side in &mut self.allpasses {
            side.iter_mut().for_each(Allpass::clear);
        }
        self.predelay.fill([0.0; 2]);
        self.write = 0;
        self.hf_state = [0.0; 2];
        if let Some(n) = self.native.as_mut() {
            n.reset();
        }
    }

    /// Whether the slot is doing nothing (no input and a decayed tail).
    pub fn is_idle(&self) -> bool {
        self.quiet && self.input.value() == 0.0 && !self.input.is_ramping()
    }

    /// Add `frames` frames of this slot's response to `send` (stereo
    /// interleaved) into `out`. Returns `true` when the runaway guard reset
    /// the slot.
    pub fn process(&mut self, send: &[f32], out: &mut [f32], frames: usize) -> bool {
        self.process_with(send, None, out, frames)
    }

    /// [`Self::process`] with `own` (stereo interleaved) added to the
    /// weighted send: input that arrives at its own level, not scaled by
    /// the slot's input weight (each Wwise voice's send into this room at
    /// its emitter's row level: [`WorldReverb::own_send_mut`]).
    pub fn process_with(&mut self, send: &[f32], own: Option<&[f32]>, out: &mut [f32], frames: usize) -> bool {
        if let Some(slew) = self.slew.as_mut() {
            let done = slew.advance(frames);
            let [hf, room_db, room_hf_db, reflections_db, reverb_db] = slew.now;
            if let Some(t) = self.tuning.as_mut() {
                (t.early_gain, t.late_gain, t.hf_gain, t.hf_coefficient) = level_stages(room_db, room_hf_db, reflections_db, reverb_db, hf, *self.rules);
            }
            if done {
                self.slew = None;
            }
        }
        let Some(t) = self.tuning else {
            self.input.advance(frames as u64);
            return false;
        };
        if own.is_none() && self.is_idle() {
            return false;
        }
        if self.native.is_some() {
            return self.process_native(send, own, out, frames);
        }
        let len = self.predelay.len().max(1);
        let mut energy = 0.0f32;
        let mut own_energy = 0.0f32;
        let mut runaway = false;
        for i in 0..frames {
            let g = self.input.value_after(i as u64);
            let mine = |c: usize| own.and_then(|o| o.get(i * 2 + c)).copied().unwrap_or(0.0);
            let (own_l, own_r) = (mine(0), mine(1));
            own_energy = own_energy.max(own_l.abs()).max(own_r.abs());
            let x = [send.get(i * 2).copied().unwrap_or(0.0) * g + own_l, send.get(i * 2 + 1).copied().unwrap_or(0.0) * g + own_r];
            // Room HF: a shelf at the reference frequency.
            let mut shaped = [0.0f32; 2];
            for ((state, &xc), shaped_c) in self.hf_state.iter_mut().zip(x.iter()).zip(shaped.iter_mut()) {
                *state = xc * (1.0 - t.hf_coefficient) + *state * t.hf_coefficient;
                *shaped_c = *state + t.hf_gain * (xc - *state);
            }
            if let Some(slot) = self.predelay.get_mut(self.write) {
                *slot = shaped;
            }
            let early = self.predelay.get((self.write + len - t.reflections_frames) % len).copied().unwrap_or([0.0; 2]);
            let late_in = self.predelay.get((self.write + len - t.late_frames) % len).copied().unwrap_or([0.0; 2]);
            self.write = (self.write + 1) % len;
            let mono = (late_in[0] + late_in[1]) * INPUT_GAIN;
            let mut wet = [0.0f32; 2];
            for (side, (wet_side, &early_side)) in wet.iter_mut().zip(early.iter()).enumerate() {
                let mut acc = 0.0;
                if let Some(combs) = self.combs.get_mut(side) {
                    for comb in combs.iter_mut() {
                        acc += comb.process(mono);
                    }
                }
                if let Some(allpasses) = self.allpasses.get_mut(side) {
                    for ap in allpasses.iter_mut() {
                        acc = ap.process(acc);
                    }
                }
                *wet_side = acc * OUTPUT_GAIN * t.late_gain + early_side * t.early_gain;
            }
            for (c, &v) in wet.iter().enumerate() {
                if !v.is_finite() || v.abs() > RUNAWAY_LIMIT {
                    runaway = true;
                }
                energy = energy.max(v.abs());
                if let Some(o) = out.get_mut(i * 2 + c) {
                    *o += v;
                }
            }
            if runaway {
                break;
            }
        }
        self.input.advance(frames as u64);
        if runaway {
            // The guard (spec §8.2 "Guard runaway effects"): drop the history
            // rather than let it grow; the caller reports the reset.
            self.clear();
            self.runaway_resets += 1;
            return true;
        }
        let silent_in = self.input.value() == 0.0 && !self.input.is_ramping() && own_energy == 0.0;
        if silent_in && energy < 1.0e-6 {
            if !self.quiet {
                self.clear();
            }
            self.quiet = true;
        } else {
            self.quiet = false;
        }
        false
    }
}

impl Reverb {
    /// [`Self::process_with`] through the slot's Wwise plug-in: the weighted
    /// send plus the own sends, as the stereo planes the instance takes,
    /// its stereo return added into `out`. The guard and the quiet test are
    /// the Freeverb path's; the quiet test waits out the instance's latency.
    fn process_native(&mut self, send: &[f32], own: Option<&[f32]>, out: &mut [f32], frames: usize) -> bool {
        let Reverb { native, input, .. } = self;
        let Some(native) = native.as_mut() else { return false };
        let latency = native.latency() as u64;
        let mut energy = 0.0f32;
        let mut own_energy = 0.0f32;
        let mut runaway = false;
        let x = |i: usize, c: usize| send.get(i * 2 + c).copied().unwrap_or(0.0) * input.value_after(i as u64) + own.and_then(|o| o.get(i * 2 + c)).copied().unwrap_or(0.0);
        if let Some(o) = own {
            own_energy = o.iter().take(frames * 2).fold(0.0f32, |m, v| m.max(v.abs()));
        }
        let mono = native.layout().channels() == 1;
        native.process(
            frames,
            |i, f| {
                f[0] = x(i, 0);
                if let Some(r) = f.get_mut(1) {
                    *r = x(i, 1);
                }
            },
            |i, f| {
                let (l, r) = if mono { (f[0], f[0]) } else { (f[0], f[1]) };
                for (c, v) in [(0usize, l), (1, r)] {
                    if !v.is_finite() || v.abs() > RUNAWAY_LIMIT {
                        runaway = true;
                    }
                    energy = energy.max(v.abs());
                    if let Some(o) = out.get_mut(i * 2 + c) {
                        *o += v;
                    }
                }
            },
        );
        self.input.advance(frames as u64);
        if runaway {
            self.clear();
            self.runaway_resets += 1;
            return true;
        }
        let silent_in = self.input.value() == 0.0 && !self.input.is_ramping() && own_energy == 0.0;
        self.silent_run = if silent_in { self.silent_run + frames as u64 } else { 0 };
        if silent_in && self.silent_run > latency && energy < 1.0e-6 {
            if !self.quiet {
                self.clear();
            }
            self.quiet = true;
        } else {
            self.quiet = false;
        }
        false
    }
}

impl Reverb {
    /// [`Self::process_with`] for a native instance on a surround layout
    /// ([`Self::native_is_surround`]): the instance's planes land on
    /// `layout`'s speakers ([`speaker_planes`]), added into `out`
    /// (interleaved, `layout.channels()` a frame), as the game's device
    /// buffer receives the aux bus (`0x14140D770` copies the bus plane for
    /// plane into the master node; the sink's interleavers `0x14141CBC0` /
    /// `0x14141CDE0` write the LFE plane fourth).
    ///
    /// The input is the weighted shared `send` (stereo interleaved) on the
    /// front pair plus `own`, which holds every plane of the instance
    /// (interleaved in its plane order, [`native_plane_speakers`]): the
    /// Wwise voices' sends, each panned as the voice's dry path to the
    /// bus's speakers and scaled by its send level, as the game mixes them
    /// into the aux node (`0x1413D1EF0` → `sub_14140B1A0` /
    /// `sub_14141C680`: the dry path's per-speaker volume matrix times the
    /// send level).
    pub fn process_native_speakers(&mut self, send: &[f32], own: Option<&[f32]>, out: &mut [f32], frames: usize, layout: OutputLayout) -> bool {
        let Reverb { native, input, .. } = self;
        let Some(native) = native.as_mut() else { return false };
        let latency = native.latency() as u64;
        let map = speaker_planes(native.layout(), layout);
        let ch = layout.channels();
        let planes = native.layout().channels();
        let mut energy = 0.0f32;
        let mut own_energy = 0.0f32;
        let mut runaway = false;
        let shared = |i: usize, c: usize| if c < 2 { send.get(i * 2 + c).copied().unwrap_or(0.0) * input.value_after(i as u64) } else { 0.0 };
        let x = |i: usize, p: usize| shared(i, p) + own.and_then(|o| o.get(i * planes + p)).copied().unwrap_or(0.0);
        if let Some(o) = own {
            own_energy = o.iter().take(frames * planes).fold(0.0f32, |m, v| m.max(v.abs()));
        }
        native.process(
            frames,
            |i, f| {
                for (p, v) in f.iter_mut().enumerate() {
                    *v = x(i, p);
                }
            },
            |i, f| {
                for (&v, targets) in f.iter().zip(map.iter()) {
                    if !v.is_finite() || v.abs() > RUNAWAY_LIMIT {
                        runaway = true;
                    }
                    energy = energy.max(v.abs());
                    for &(speaker, gain) in targets.iter().flatten() {
                        if let Some(o) = out.get_mut(i * ch + speaker) {
                            *o += v * gain;
                        }
                    }
                }
            },
        );
        self.input.advance(frames as u64);
        if runaway {
            self.clear();
            self.runaway_resets += 1;
            return true;
        }
        let silent_in = self.input.value() == 0.0 && !self.input.is_ramping() && own_energy == 0.0;
        self.silent_run = if silent_in { self.silent_run + frames as u64 } else { 0 };
        if silent_in && self.silent_run > latency && energy < 1.0e-6 {
            if !self.quiet {
                self.clear();
            }
            self.quiet = true;
        } else {
            self.quiet = false;
        }
        false
    }
}

/// The layout the game runs an auxiliary bus's effect on for the session's
/// `layout`: the XAudio2 sink's mask (`0x14140F120`: below four device
/// channels stereo `0x3`, four to six 5.1 `0x3F`, more 7.1 `0x63F`), which
/// every bus inherits (`0x14140BCF0`; all H4 / H2AMP buses have channel
/// config 0). A quad device gets the 5.1 mask.
pub fn native_layout(layout: OutputLayout) -> ReturnLayout {
    match layout {
        OutputLayout::Stereo => ReturnLayout::Stereo,
        OutputLayout::Quad | OutputLayout::Surround51 => ReturnLayout::Surround51,
        OutputLayout::Surround71 => ReturnLayout::Surround71,
    }
}

/// The speaker each plane of a `planes` instance carries, plane order: the
/// mask's bits ascending with the LFE last (`0x141463C40`; `L R C BL BR
/// [SL SR] LFE`).
pub fn native_plane_speakers(planes: ReturnLayout) -> &'static [super::layout::Speaker] {
    use super::layout::Speaker::*;
    match planes {
        ReturnLayout::Mono => &[FrontCenter],
        ReturnLayout::Stereo => &[FrontLeft, FrontRight],
        ReturnLayout::Surround51 => &[FrontLeft, FrontRight, FrontCenter, BackLeft, BackRight, LowFrequency],
        ReturnLayout::Surround71 => &[FrontLeft, FrontRight, FrontCenter, BackLeft, BackRight, SideLeft, SideRight, LowFrequency],
    }
}

/// The speaker layout a Wwise voice's aux send is panned to on the
/// session's `layout`: the device mask every bus inherits
/// ([`native_layout`]), so 5.1 for quad and 5.1, 7.1 for 7.1 (the game
/// mixes the voice into the aux node with the speaker matrix of its dry
/// path at that mask: `0x1413D1EF0`). `None` on stereo, where the voices'
/// stereo send is that matrix already.
pub fn native_send_layout(layout: OutputLayout) -> Option<OutputLayout> {
    match native_layout(layout) {
        ReturnLayout::Surround51 => Some(OutputLayout::Surround51),
        ReturnLayout::Surround71 => Some(OutputLayout::Surround71),
        ReturnLayout::Mono | ReturnLayout::Stereo => None,
    }
}

/// Where each plane of a `planes` return lands on `layout`: up to two
/// `(interleaved channel, gain)` pairs. 5.1 and 7.1 as the sink interleaves
/// them (`0x14141CBC0`, `0x14141CDE0`: L, R, C, LFE, BL, BR[, SL, SR] from
/// planes 0, 1, 2, last, 3, 4[, 5, 6]). A quad output takes the 5.1 planes
/// with the center on both fronts at 1/√2 and no LFE: the device's own
/// downmix of the sink's six channels (XAudio2's, not traced; the session's
/// quad fold, [`super::pan::FOLD_K`]).
pub fn speaker_planes(planes: ReturnLayout, layout: OutputLayout) -> Vec<[Option<(usize, f32)>; 2]> {
    use super::layout::Speaker::*;
    let k = super::pan::FOLD_K;
    native_plane_speakers(planes)
        .iter()
        .map(|&s| match layout.index(s) {
            Some(i) => [Some((i, 1.0)), None],
            None => match s {
                FrontCenter => [layout.index(FrontLeft).map(|i| (i, k)), layout.index(FrontRight).map(|i| (i, k))],
                _ => [None, None],
            },
        })
        .collect()
}

/// One room a world's listener hears, as the mixer takes it: the room, its
/// input weight (`0..=1`, how much of the send it receives) and its
/// direction-dependent output gains.
#[derive(Debug, Clone, PartialEq)]
pub struct RoomSlotParams {
    pub room: RoomParams,
    pub weight: f32,
    /// Front-left, front-right, rear-left, rear-right output gains of this
    /// room's return (`None`: nondirectional, unity). H3 computes them from
    /// the overlap of the listener's arc with wrapped half-circle windows
    /// (`h3-guardian-wet.md`, `0x1801d9210`), ODST and Reach pass four
    /// directional gains per slot (`odst-reverb-handoff.md`,
    /// `reach-reverb-device.md`).
    pub directional: Option<[f32; 4]>,
    /// A Wwise auxiliary bus's RoomVerb or Matrix Reverb, which the slot
    /// runs in place of the Freeverb body ([`Reverb::set_native`];
    /// `WwiseGraph::aux_bus_room`). `None` for a classic room.
    pub effect: Option<AuxReverbParams>,
}

/// A room return's six post-reverb lane gains in WAVEFORMATEXTENSIBLE
/// order (front left, front right, center, LFE, rear left, rear right)
/// from its four directional gains (front left, front right, rear left,
/// rear right): Halo 3's post-reverb gain block carries one gain per lane,
/// the center and LFE at unity (h3-guardian-wet.md: `0x1801d9210` →
/// `(*rims[:2], 1., 1., *rims[2:])`), and its processor (`0x18025f2ac` →
/// `0x18025f128`) multiplies each float of the six-channel room output by
/// its own lane's gain (45,600 frames, zero float error). A gain that is
/// not finite or is negative is 0.
pub fn lane_gains(directional: [f32; 4]) -> [f32; 6] {
    let g = |x: f32| if x.is_finite() { x.max(0.0) } else { 0.0 };
    [g(directional[0]), g(directional[1]), 1.0, 1.0, g(directional[2]), g(directional[3])]
}

/// How the post-reverb gain processor treats a buffer (h3-guardian-wet.md
/// "Separate controls exercised the processor's bypass, mute and
/// silent-buffer branches"; `verify_h3_guardian_wet.py` `output_controls`:
/// the block's first byte set returns the buffer unchanged, its second byte
/// set or an invalid buffer flag returns silence).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LaneGainMode {
    Apply,
    Bypass,
    Mute,
}

/// The Halo 3 post-reverb gain processor on interleaved six-channel
/// `frames` (`0x18025f128`): each sample times its lane's gain
/// ([`lane_gains`]); bypass leaves the buffer as it is; mute, or a buffer
/// flagged invalid (`valid` false, the silent-buffer branch), writes zeros.
pub fn apply_lane_gains(frames: &mut [f32], gains: [f32; 6], mode: LaneGainMode, valid: bool) {
    match (mode, valid) {
        (LaneGainMode::Bypass, true) => {}
        (LaneGainMode::Mute, _) | (_, false) => frames.fill(0.0),
        (LaneGainMode::Apply, true) => {
            for frame in frames.chunks_mut(6) {
                for (x, g) in frame.iter_mut().zip(gains) {
                    *x *= g;
                }
            }
        }
    }
}

/// The output gains of a room's four directional gains on `layout`,
/// indexed by interleaved channel. Stereo: [`directional_to_stereo`] on the
/// front pair. Quad, 5.1 and 7.1: the room's lanes on real speakers, as
/// Halo 3's processor applies them (h3-guardian-wet.md: front left and
/// right on the front pair, rear left and right on the back pair; center
/// and LFE at unity, which multiply the silence the reverb leaves there,
/// so they are not written). On 7.1 the side pair takes no room lane: the
/// titles' room outputs have six lanes (FAudio's `1_to_5p1`), and XAudio2
/// maps a 5.1 submix's backs onto a 7.1 endpoint's backs.
pub fn directional_to_layout(gains: [f32; 4], layout: OutputLayout) -> [f32; 4] {
    match layout {
        OutputLayout::Stereo => {
            let [l, r] = directional_to_stereo(gains);
            [l, r, 0.0, 0.0]
        }
        _ => {
            let [front_left, front_right, _center, _lfe, rear_left, rear_right] = lane_gains(gains);
            [front_left, front_right, rear_left, rear_right]
        }
    }
}

/// The interleaved channels a room's stereo tail feeds on `layout`, as
/// `(channel, tail side, output ramp)`: stereo, left and right on the
/// front pair through ramps 0 and 1; quad and surround, each side on its
/// front speaker (ramps 0, 1) and its back speaker (ramps 2, 3). The
/// back speakers take the same side's tail: the crate's reverb has two
/// outputs, where the titles' backends render separate rear lanes (an
/// approximation of the rear decorrelation).
fn room_feeds(layout: OutputLayout) -> &'static [(usize, usize, usize)] {
    match layout {
        OutputLayout::Stereo => &[(0, 0, 0), (1, 1, 1)],
        OutputLayout::Quad => &[(0, 0, 0), (1, 1, 1), (2, 0, 2), (3, 1, 3)],
        OutputLayout::Surround51 | OutputLayout::Surround71 => &[(0, 0, 0), (1, 1, 1), (4, 0, 2), (5, 1, 3)],
    }
}

/// The stereo gains of four directional gains on the stereo reference
/// output. The six lanes ([`lane_gains`]) fold as a six-channel room output
/// does: each side's front lane, plus its rear lane at the surround fold
/// `1/√2` ([`super::pan::FOLD_K`]), summed in power (the room's lanes are
/// decorrelated), normalized so equal gains `g` give `g` a side. The center
/// and LFE lanes add nothing: the reverb writes silence to both (FAudio
/// `DspReverb_INTERNAL_Process_1_to_5p1`, the backend h3-guardian-wet.md
/// rendered: `out[2] = out[3] = 0`), so their unity gains multiply zero.
/// The fold itself is this crate's (the titles render the lanes on four or
/// six speakers): a measured approximation.
pub fn directional_to_stereo(gains: [f32; 4]) -> [f32; 2] {
    let [front_left, front_right, _center, _lfe, rear_left, rear_right] = lane_gains(gains);
    let k = super::pan::FOLD_K;
    let norm = (1.0 + k * k).sqrt();
    let side = |front: f32, rear: f32| (front * front + k * k * rear * rear).sqrt() / norm;
    [side(front_left, rear_left), side(front_right, rear_right)]
}

/// A slot's input weight at or below this is free for another room
/// (`m10-listener.md`: "take a slot with gain ≤ 0.001").
pub const FREE_SLOT_WEIGHT: f32 = 0.001;

/// One physical reverb slot: its effect, the interpolation time of the
/// room it holds (its own fades use it), its output gains, and whether the
/// latest room list still wants it.
#[derive(Debug, Clone)]
struct Slot {
    reverb: Reverb,
    room: Option<RoomParams>,
    transition_ms: f32,
    /// The return's output gains ([`directional_to_layout`]): the front
    /// pair, then the back pair on layouts that have one.
    output: [Ramp; 4],
    /// The directional gains last asked for (`None`: nondirectional), so a
    /// layout change can recompute the output gains.
    directional: Option<[f32; 4]>,
    wanted: bool,
    /// A fixed input ramp length in frames for the current update instead
    /// of the room's rate ([`WorldReverb::set_rooms_over`]).
    ramp_frames: Option<u64>,
}

impl Slot {
    fn new() -> Self {
        Slot { reverb: Reverb::new(), room: None, transition_ms: 0.0, output: [Ramp::new(1.0); 4], directional: None, wanted: false, ramp_frames: None }
    }

    /// Move the input weight toward `target` at the room's rate: at most a
    /// full step per interpolation time (`dt / max(duration, 0.001)` per
    /// update, research `acoustic-dsp.md` slot weights, `reach-reverb-device.md`
    /// "eight updates reduce both one-second slot gains from 1 to 0").
    fn retarget(&mut self, target: f32) {
        let target = if target.is_finite() { target.clamp(0.0, 1.0) } else { 0.0 };
        if let Some(frames) = self.ramp_frames {
            self.reverb.input.set(target, frames);
            return;
        }
        let now = self.reverb.input.value();
        // A zero interpolation time moves the whole way in one update.
        let seconds = if self.transition_ms.is_finite() && self.transition_ms > 0.0 { self.transition_ms / 1000.0 } else { 0.0 };
        let frames = ((target - now).abs() * seconds * MIX_RATE as f32).round() as u64;
        self.reverb.input.set(target, frames);
    }

    fn set_output(&mut self, directional: Option<[f32; 4]>, frames: u64, layout: OutputLayout) {
        self.directional = directional;
        let gains = directional.map_or([1.0; 4], |d| directional_to_layout(d, layout));
        for (ramp, g) in self.output.iter_mut().zip(gains) {
            if ramp.target() != g {
                ramp.set(g, frames);
            }
        }
    }

    /// Whether another room may take this slot: it rings at most at the
    /// free weight and is not wanted, nor rising.
    fn is_free(&self) -> bool {
        !self.wanted && self.reverb.input.value() <= FREE_SLOT_WEIGHT && self.reverb.input.target() <= FREE_SLOT_WEIGHT
    }

    fn holds(&self, environment: &str) -> bool {
        self.room.as_ref().is_some_and(|r| r.environment == environment)
    }
}

/// The rooms of a world (spec §8.2 "Tail ownership"; research
/// `odst-reverb-handoff.md`, `reach-reverb-device.md`, `m10-listener.md`,
/// `valhalla-rooms.md`, `h3-guardian-wet.md`): a fixed set of physical
/// slots (two, as the titles' DSP has), each holding one room.
///
/// - A room is matched to the slot already holding it, by environment:
///   reordering primary and secondary, or going A → B → A while A still
///   rings, keeps each room in its slot and its tail running.
/// - A new room takes a free slot (weight ≤ 0.001, not wanted); with none
///   free it waits until one is (the allocation precedes the fade-out, so it
///   waits at least an update), never cutting a ringing room.
/// - A room no longer listed fades its input to zero over its own
///   interpolation time; its preset stays and its tail rings out.
/// - Leaving every room (`set_rooms(&[])`) fades every input the same way:
///   never a 0 ms cut.
/// - The same environment may occupy two slots with different directional
///   gains (Reach Forge World portal 1).
///
/// Nothing here allocates after construction except the per-slot scratch
/// when a larger span than any before arrives.
#[derive(Debug, Clone)]
pub struct WorldReverb {
    slots: Vec<Slot>,
    /// Rooms waiting for a free slot.
    waiting: Vec<RoomSlotParams>,
    scratch: Vec<f32>,
    /// The primary room (the first listed).
    pub room: Option<RoomParams>,
    pub runaway_resets: u64,
    /// The weight of the send returned unchanged: a Wwise auxiliary bus
    /// whose insert the session does not run (convolution.md: H4 without
    /// the Convolution plug-in still mixes the bus, 96/96 blocks equal to
    /// the input, no delay and no tail).
    through: Ramp,
    /// Per slot, then the pass-through return (last), the span's send that
    /// arrives at its own level ([`Self::own_send_mut`]): interleaved at
    /// [`Self::own_send_width`], cleared after each [`Self::process`].
    own: Vec<Vec<f32>>,
    /// Which of [`Self::own`] were written this span.
    own_live: Vec<bool>,
    /// The world's title's rules ([`Self::set_game`]).
    rules: &'static ReverbRules,
    /// The layout the returns land on ([`Self::set_layout`]).
    layout: OutputLayout,
}

/// Where a send at its own level goes ([`WorldReverb::own_send_mut`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OwnSendTarget {
    /// The physical slot with this index.
    Slot(usize),
    /// The pass-through return ([`WorldReverb::set_pass_through`]).
    PassThrough,
}

impl Default for WorldReverb {
    fn default() -> Self {
        Self::new()
    }
}

/// Directional gains move over one reference block (camera turns resubmit
/// the matrices, not the presets: `reach-reverb-device.md`).
const OUTPUT_RAMP_FRAMES: u64 = crate::BLOCK_FRAMES as u64;

impl WorldReverb {
    /// Two slots: the classic titles' two DSP reverb slots.
    pub fn new() -> Self {
        Self::with_slots(2)
    }

    /// `slots` physical slots (at least one).
    pub fn with_slots(slots: usize) -> Self {
        let slots = slots.max(1);
        WorldReverb {
            slots: (0..slots).map(|_| Slot::new()).collect(),
            waiting: Vec::new(),
            scratch: Vec::new(),
            room: None,
            runaway_resets: 0,
            through: Ramp::new(0.0),
            own: vec![Vec::new(); slots + 1],
            own_live: vec![false; slots + 1],
            rules: &AudioRules::of(None).reverb,
            layout: OutputLayout::Stereo,
        }
    }

    /// Add physical slots until every room of `rooms` can be held at once
    /// without waiting: each room already held keeps its slot, and each new
    /// one finds a slot that will be free once the list is applied (not
    /// holding a listed room, its input at most [`FREE_SLOT_WEIGHT`]); a
    /// slot still ringing out a room no longer listed is not taken. Returns
    /// the number of slots added. The new slots take the world's title and
    /// layout. Slots are never removed (an idle slot costs nothing in
    /// [`Self::process`]).
    ///
    /// This is the Wwise titles' rule, not the classic titles' two DSP
    /// slots: every game-defined auxiliary bus is its own mix and effect
    /// instance, created on demand, and nothing bounds how many are fed at
    /// once. Each game object gets the shared two-row list or the
    /// single-bus override (`SetGameObjectAuxSendValues`, H4
    /// `halo4_tag_test` `0x14034A050` → `0x141394D00`, H2AMP
    /// `halo2a_tag_test` `0x1403471F0` → `0x1413923B0`), and a dormant one
    /// keeps the rows it last registered (h2amp-relic-emitter-refresh.md),
    /// so more than two buses can ring at once. Call it at control time,
    /// before [`Self::set_rooms`] / [`Self::set_rooms_over`], never between
    /// [`Self::own_send_mut`] and [`Self::process`].
    pub fn make_room_for(&mut self, rooms: &[RoomSlotParams]) -> usize {
        let mut claimed = vec![false; self.slots.len()];
        let mut unmatched = 0usize;
        for target in rooms {
            let found = self.slots.iter().enumerate().position(|(i, s)| !claimed.get(i).copied().unwrap_or(true) && s.holds(&target.room.environment));
            match found.and_then(|i| claimed.get_mut(i)) {
                Some(c) => *c = true,
                None => unmatched += 1,
            }
        }
        let free = self.slots.iter().zip(&claimed).filter(|(s, c)| !**c && s.reverb.input.value() <= FREE_SLOT_WEIGHT).count();
        let extra = unmatched.saturating_sub(free);
        for _ in 0..extra {
            let mut slot = Slot::new();
            slot.reverb.set_rules(self.rules);
            slot.reverb.set_native_layout(native_layout(self.layout));
            slot.set_output(None, 0, self.layout);
            self.slots.push(slot);
            // The pass-through return's buffer stays last.
            let at = self.slots.len() - 1;
            self.own.insert(at, Vec::new());
            self.own_live.insert(at, false);
        }
        extra
    }

    /// The physical slot holding `environment`: the one the latest room
    /// list wants, else one still ringing it out (its preset stays while
    /// its input fades), else `None`.
    pub fn slot_holding(&self, environment: &str) -> Option<usize> {
        self.slots.iter().position(|s| s.wanted && s.holds(environment)).or_else(|| self.slots.iter().position(|s| s.holds(environment)))
    }

    /// Write one plug-in parameter (an effect RTPC's value) into the native
    /// instance of every slot holding `environment` (a Wwise auxiliary bus's
    /// room: [`Reverb::set_native_param`]). The number of instances written.
    pub fn set_native_param(&mut self, environment: &str, id: u16, value: f32) -> usize {
        self.slots.iter_mut().filter(|s| s.holds(environment)).map(|s| s.reverb.set_native_param(id, value)).filter(|&written| written).count()
    }

    /// The buffer (`frames` frames, the span's, interleaved at
    /// [`Self::own_send_width`]) of send that reaches `target` at its own
    /// level, added to the slot's
    /// weighted share of the shared send ([`Self::process`]) — not scaled
    /// by the slot's input weight nor by the pass-through weight. Callers
    /// add into it; it is cleared after the span is processed. This is how
    /// a voice sends into a shared room at a level of its own: Wwise gives
    /// each game object its own send level into each game-defined aux bus
    /// (`SetGameObjectAuxSendValues`, `0x14034A050`), while the bus and its
    /// effect are shared (h2amp-scene.md); a dormant emitter's stale rows
    /// differ from the others' (h2amp-relic-emitter-refresh.md). `None`
    /// for a slot index past this world's slots.
    pub fn own_send_mut(&mut self, target: OwnSendTarget, frames: usize) -> Option<&mut [f32]> {
        let width = self.own_send_width(target)?;
        let index = match target {
            OwnSendTarget::Slot(i) => i,
            OwnSendTarget::PassThrough => self.slots.len(),
        };
        let n = frames * width;
        let buffer = self.own.get_mut(index)?;
        if buffer.len() < n {
            buffer.resize(n, 0.0);
        }
        if let Some(live) = self.own_live.get_mut(index) {
            *live = true;
        }
        buffer.get_mut(..n)
    }

    /// The channels a frame of `target`'s [`Self::own_send_mut`] buffer
    /// holds: a slot running a surround native instance takes all its
    /// planes, in the instance's plane order ([`native_plane_speakers`]);
    /// the pass-through return on a surround output takes the planes of the
    /// layout every bus runs at ([`native_layout`]), copied onto the
    /// speakers as the game mixes a bus into the master node plane for
    /// plane (`0x14140D770`). Otherwise 2 (stereo). `None` for a slot
    /// index past this world's slots.
    pub fn own_send_width(&self, target: OwnSendTarget) -> Option<usize> {
        match target {
            OwnSendTarget::Slot(i) => self.slots.get(i).map(|s| if s.reverb.native_is_surround() { s.reverb.native_layout.channels() } else { 2 }),
            OwnSendTarget::PassThrough => Some(native_layout(self.layout).channels()),
        }
    }

    /// Drop what [`Self::own_send_mut`] buffers hold (a span that was not
    /// processed: a frozen world).
    pub fn clear_own_sends(&mut self) {
        for (buffer, live) in self.own.iter_mut().zip(self.own_live.iter_mut()) {
            if *live {
                buffer.fill(0.0);
                *live = false;
            }
        }
    }

    /// Return the rooms onto `layout`'s speakers ([`directional_to_layout`]);
    /// every slot's output gains move there at once (a device change).
    pub fn set_layout(&mut self, layout: OutputLayout) {
        self.layout = layout;
        for slot in &mut self.slots {
            let directional = slot.directional;
            slot.set_output(directional, 0, layout);
            slot.reverb.set_native_layout(native_layout(layout));
        }
    }

    /// The layout the returns land on.
    pub fn layout(&self) -> OutputLayout {
        self.layout
    }

    /// The world's title: every slot converts its parameters as that title
    /// does ([`title_parameters`], [`ReverbTuning::with_rules`]).
    pub fn set_game(&mut self, game: GameId) {
        self.rules = &AudioRules::of(Some(game)).reverb;
        for slot in &mut self.slots {
            slot.reverb.set_rules(self.rules);
        }
    }

    /// The listener's single room (`None`: dry). See [`Self::set_rooms`].
    pub fn set_room(&mut self, room: Option<RoomParams>) {
        match room {
            Some(room) => self.set_rooms(&[RoomSlotParams { room, weight: 1.0, directional: None, effect: None }]),
            None => self.set_rooms(&[]),
        }
    }

    /// The rooms the listener hears now, primary first. See the type's
    /// documentation for the slot rules.
    pub fn set_rooms(&mut self, rooms: &[RoomSlotParams]) {
        for slot in &mut self.slots {
            slot.wanted = false;
        }
        self.waiting.clear();
        let mut unmatched = Vec::new();
        for target in rooms {
            // The slot already holding this room (matched by environment);
            // when one environment holds two slots, the one whose weight is
            // nearest, so a reordered list keeps each in its slot.
            let want = target.weight;
            let found = self
                .slots
                .iter()
                .enumerate()
                .filter(|(_, s)| !s.wanted && s.holds(&target.room.environment))
                .min_by(|a, b| (a.1.reverb.input.target() - want).abs().total_cmp(&(b.1.reverb.input.target() - want).abs()))
                .map(|(i, _)| i);
            match found.and_then(|i| self.slots.get_mut(i)) {
                Some(slot) => {
                    slot.wanted = true;
                    if slot.room.as_ref() != Some(&target.room) {
                        // The same environment, edited: retune, keep the tail.
                        slot.reverb.configure(&target.room);
                        slot.room = Some(target.room.clone());
                    }
                    slot.reverb.set_native(target.effect.as_ref());
                    slot.transition_ms = target.room.transition_ms;
                    slot.retarget(target.weight);
                    slot.set_output(target.directional, OUTPUT_RAMP_FRAMES, self.layout);
                }
                None => unmatched.push(target.clone()),
            }
        }
        // Rooms no longer listed fade over their own interpolation time.
        for slot in &mut self.slots {
            if !slot.wanted && slot.room.is_some() {
                slot.retarget(0.0);
            }
        }
        for target in unmatched {
            if !self.assign(&target) {
                self.waiting.push(target);
            }
        }
        self.room = rooms.first().map(|r| r.room.clone());
    }

    /// [`Self::set_rooms`] with every input weight moving linearly from
    /// where it is to its new value over exactly `frames` (an outgoing room
    /// to zero over the same span) instead of the rooms' own rates: Wwise
    /// game-defined auxiliary sends, where each send row ramps from its
    /// previous gain to its current one across one 1,024-frame block and a
    /// row that disappeared renders one more block toward zero
    /// (h2amp-duplicate.md: block 4 `1 → 0.25` plus `0 → 0.75`, block 7 the
    /// outgoing `0.25 → 0`, gone at block 8; the native auxiliary loop
    /// `0x1413CF7E2`–`0x1413CFA40` of the H4 mixer H2AMP shares). Rows on one
    /// bus feed one room whose input is their sum; the sum of linear ramps
    /// over one span is the linear ramp of the sums, so the room's input
    /// equals the rows' separate ramps added (the research's 2.5e−7 between
    /// the two orders is float rounding).
    pub fn set_rooms_over(&mut self, rooms: &[RoomSlotParams], frames: u64) {
        for slot in &mut self.slots {
            slot.ramp_frames = Some(frames);
        }
        self.set_rooms(rooms);
        for slot in &mut self.slots {
            slot.ramp_frames = None;
        }
    }

    /// The world's slot update ([`SoundOp::SetRooms`]): the world has
    /// already applied the game's slot rules, so each [`RoomSlot`] names its
    /// physical slot. A new preset retunes the slot in place (a ringing
    /// tail keeps its history); the input weight ramps linearly from where
    /// it is over `ramp_ms`; the directional gains move over the same ramp.
    /// Slots the list does not name keep what they had. A slot index past
    /// this world's slots is ignored.
    ///
    /// [`SoundOp::SetRooms`]: blam_sim::sound::sound_commands::SoundOp::SetRooms
    pub fn set_slots(&mut self, slots: &[RoomSlot]) {
        self.waiting.clear();
        for update in slots {
            let Some(slot) = self.slots.get_mut(usize::from(update.slot)) else { continue };
            if let Some(room) = &update.room
                && slot.room.as_ref() != Some(room)
            {
                slot.reverb.set_native(None);
                slot.reverb.configure(room);
                slot.reverb.quiet = false;
                slot.room = Some(room.clone());
            }
            slot.transition_ms = slot.room.as_ref().map_or(0.0, |r| r.transition_ms);
            let frames = ms_to_frames(update.ramp_ms);
            let weight = if update.weight.is_finite() { update.weight.clamp(0.0, 1.0) } else { 0.0 };
            if slot.room.is_some() {
                slot.reverb.input.set(weight, frames);
                if weight > 0.0 {
                    slot.reverb.quiet = false;
                }
            }
            slot.wanted = weight > 0.0;
            // Halo 3's lane gains are constants per update: its processor
            // multiplies every buffer by the block last written
            // (h3-guardian-wet.md: the wet output matched the room buffers
            // times the native gains with zero error), so a new block
            // steps at the update. Other titles move over the step.
            let lanes = if self.rules.steps_lanes { 0 } else { frames.max(1) };
            // Halo 2 is nondirectional: its environment update writes the
            // azimuth image (`0x44FFC0` → `0x430e40`, stored by `0x48F310`
            // in `sound_dsound_pc.cpp`), but nothing in the MCC build reads
            // it; the Miles backend `0x48DB60` drives one master reverb
            // (`AIL_set_digital_master_reverb(_levels)`) from the settings
            // and gains alone (research wave 9, g1:260). So its rooms are
            // heard all around whatever gains a slot carries.
            let directional = if self.rules.directional { update.directional } else { [1.0; 4] };
            slot.set_output(Some(directional), lanes, self.layout);
        }
        self.room = self.slots.iter().filter(|s| s.reverb.input.target() > 0.0).max_by(|a, b| a.reverb.input.target().total_cmp(&b.reverb.input.target())).and_then(|s| s.room.clone());
    }

    /// Put `target` in a free slot (the quietest first). `false` when none
    /// is free.
    fn assign(&mut self, target: &RoomSlotParams) -> bool {
        let free = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.is_free())
            .min_by(|a, b| (!a.1.reverb.is_quiet(), a.1.reverb.weight()).partial_cmp(&(!b.1.reverb.is_quiet(), b.1.reverb.weight())).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i);
        let Some(slot) = free.and_then(|i| self.slots.get_mut(i)) else { return false };
        slot.wanted = true;
        slot.reverb.configure(&target.room);
        // Another bus's room: its own instance, never the previous tail.
        slot.reverb.set_native(None);
        slot.reverb.set_native(target.effect.as_ref());
        slot.reverb.quiet = false;
        slot.room = Some(target.room.clone());
        slot.transition_ms = target.room.transition_ms;
        slot.retarget(target.weight);
        // A fresh room starts at its gains; an old tail keeps ramping.
        slot.set_output(target.directional, 0, self.layout);
        true
    }

    /// Return the send unchanged at `weight` (`0..=1`; moved over one
    /// block): an auxiliary bus whose reverb the game itself does not run
    /// (a Convolution bus: no tag-test build registers the plug-in) or an
    /// empty bus keeps its send and bus gain, with no reverb tail
    /// (convolution.md). A RoomVerb or Matrix Reverb bus takes a reverb
    /// slot instead (`WwiseGraph::aux_bus_room`).
    pub fn set_pass_through(&mut self, weight: f32) {
        let weight = if weight.is_finite() { weight.clamp(0.0, 1.0) } else { 0.0 };
        if self.through.target() != weight {
            self.through.set(weight, OUTPUT_RAMP_FRAMES);
        }
    }

    /// The pass-through weight being moved to.
    pub fn pass_through(&self) -> f32 {
        self.through.target()
    }

    /// Rooms waiting for a slot.
    pub fn waiting(&self) -> usize {
        self.waiting.len()
    }

    /// Each slot's environment and input weight, slot order.
    pub fn slots(&self) -> Vec<(Option<&str>, f32)> {
        self.slots.iter().map(|s| (s.room.as_ref().map(|r| r.environment.as_str()), s.reverb.weight())).collect()
    }

    pub fn is_idle(&self) -> bool {
        self.waiting.is_empty() && self.slots.iter().all(|s| s.reverb.is_idle()) && self.through.value() == 0.0 && !self.through.is_ramping() && !self.own_live.iter().any(|&l| l)
    }

    /// Add the rooms' response to `send` (stereo interleaved) into `out`
    /// (interleaved in the layout: [`room_feeds`]). Returns the number of
    /// runaway resets in this span. Waiting rooms take the slots that came
    /// free first.
    pub fn process(&mut self, send: &[f32], out: &mut [f32], frames: usize) -> u32 {
        if !self.waiting.is_empty() {
            let waiting = std::mem::take(&mut self.waiting);
            for target in waiting {
                if !self.assign(&target) {
                    self.waiting.push(target);
                }
            }
        }
        let n = frames * 2;
        if self.scratch.len() < n {
            self.scratch.resize(n, 0.0);
        }
        let ch = self.layout.channels();
        let feeds = room_feeds(self.layout);
        let mut resets = 0;
        for (index, slot) in self.slots.iter_mut().enumerate() {
            let own = if self.own_live.get(index).copied().unwrap_or(false) { self.own.get(index).and_then(|b| b.get(..n)) } else { None };
            if own.is_none() && slot.reverb.is_idle() {
                for r in &mut slot.output {
                    r.advance(frames as u64);
                }
                continue;
            }
            if slot.reverb.native_is_surround() {
                // The game's multichannel return, straight onto the
                // speakers (a Wwise slot has no directional gains).
                if slot.reverb.process_native_speakers(send, own, out, frames, self.layout) {
                    resets += 1;
                }
                for r in &mut slot.output {
                    r.advance(frames as u64);
                }
                continue;
            }
            let Some(scratch) = self.scratch.get_mut(..n) else { continue };
            scratch.fill(0.0);
            if slot.reverb.process_with(send, own, scratch, frames) {
                resets += 1;
            }
            for i in 0..frames {
                for &(channel, side, ramp) in feeds {
                    let (Some(o), Some(v), Some(r)) = (out.get_mut(i * ch + channel), scratch.get(i * 2 + side), slot.output.get(ramp)) else { continue };
                    *o += v * r.value_after(i as u64);
                }
            }
            for r in &mut slot.output {
                r.advance(frames as u64);
            }
        }
        if self.through.value() != 0.0 || self.through.is_ramping() {
            // A pass-through return is the stereo send on the front pair.
            for i in 0..frames {
                let g = self.through.value_after(i as u64);
                for c in 0..2 {
                    if let (Some(o), Some(v)) = (out.get_mut(i * ch + c), send.get(i * 2 + c)) {
                        *o += v * g;
                    }
                }
            }
        }
        // Sends at their own level into the pass-through return: its
        // planes onto the speakers (stereo: the front pair).
        let through_index = self.slots.len();
        if self.own_live.get(through_index).copied().unwrap_or(false)
            && let Some(own) = self.own.get(through_index)
        {
            let planes = native_layout(self.layout);
            let width = planes.channels();
            let map = speaker_planes(planes, self.layout);
            for i in 0..frames {
                for (p, targets) in map.iter().enumerate() {
                    let Some(&v) = own.get(i * width + p) else { continue };
                    for &(speaker, gain) in targets.iter().flatten() {
                        if let Some(o) = out.get_mut(i * ch + speaker) {
                            *o += v * gain;
                        }
                    }
                }
            }
        }
        self.through.advance(frames as u64);
        self.clear_own_sends();
        self.runaway_resets += u64::from(resets);
        resets
    }

    /// The primary room's environment.
    pub fn environment(&self) -> Option<&str> {
        self.room.as_ref().map(|r| r.environment.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rules_of(game: GameId) -> &'static ReverbRules {
        &AudioRules::of(Some(game)).reverb
    }

    fn room() -> RoomParams {
        RoomParams {
            environment: "test\\hall".to_owned(),
            room_db: 0.0,
            room_hf_db: -3.0,
            decay_time_s: 1.5,
            decay_hf_ratio: 0.8,
            reflections_db: -6.0,
            reflections_delay_s: 0.01,
            reverb_db: 0.0,
            reverb_delay_s: 0.02,
            diffusion: 1.0,
            density: 1.0,
            hf_reference_hz: 5000.0,
            transition_ms: 0.0,
        }
    }

    #[test]
    fn the_tail_outlives_the_input() {
        let mut r = WorldReverb::new();
        r.set_room(Some(room()));
        let mut send = vec![0.0f32; 2048];
        send[0] = 1.0;
        send[1] = 1.0;
        let mut out = vec![0.0f32; 2048];
        r.process(&send, &mut out, 1024);
        // Later blocks with no input still ring. The late field begins after
        // the reflections delay and the late delay that counts from it (30 ms,
        // as I3DL2 defines them) plus the shortest comb (about 25 ms): past frame 2,650,
        // so the block after the input is still in that gap and the next
        // ones ring.
        let silence = vec![0.0f32; 2048];
        let mut later = vec![0.0f32; 2048];
        for _ in 0..3 {
            later.fill(0.0);
            r.process(&silence, &mut later, 1024);
        }
        assert!(later.iter().any(|v| v.abs() > 0.0));
        assert!(later.iter().all(|v| v.is_finite() && v.abs() < RUNAWAY_LIMIT));
    }

    fn named(name: &str, transition_ms: f32) -> RoomParams {
        RoomParams { environment: name.to_owned(), transition_ms, ..room() }
    }

    fn one(r: RoomParams) -> RoomSlotParams {
        RoomSlotParams { room: r, weight: 1.0, directional: None, effect: None }
    }

    /// Feed an impulse, then silence, for `blocks` blocks; the output energy
    /// of the last block.
    fn ring(r: &mut WorldReverb, impulse: bool, blocks: usize) -> f32 {
        let mut send = vec![0.0f32; 2048];
        if impulse {
            // Half a block in, past any short input ramp.
            send[1024] = 1.0;
            send[1025] = 1.0;
        }
        let mut energy = 0.0;
        for b in 0..blocks {
            let mut out = vec![0.0f32; 2048];
            let input = if b == 0 { send.clone() } else { vec![0.0f32; 2048] };
            r.process(&input, &mut out, 1024);
            energy = out.iter().map(|v| v * v).sum();
        }
        energy
    }

    /// m10-listener #3/#4, odst-reverb-handoff: a new room waits for a free
    /// slot; the outgoing room fades over its own time and keeps ringing.
    #[test]
    fn a_room_change_never_cuts_a_ringing_tail() {
        let mut r = WorldReverb::new();
        r.set_rooms(&[one(named("city", 0.0)), one(named("hallway", 0.0))]);
        assert!(ring(&mut r, true, 2) > 0.0);
        // Stone replaces hallway: hallway fades over its own 1,000 ms (set
        // now), stone waits since no slot is free.
        r.set_rooms(&[one(named("city", 0.0)), one(named("hallway", 1000.0))]);
        r.set_rooms(&[one(named("city", 0.0)), one(named("stone", 0.0))]);
        assert_eq!(r.waiting(), 1);
        let slots = r.slots();
        assert_eq!(slots[1].0, Some("hallway"));
        // Half a second later hallway is still above the free weight and
        // still rings; a second and a bit later stone has its slot.
        ring(&mut r, false, 24);
        assert_eq!(r.waiting(), 1);
        assert!(r.slots()[1].1 > 0.4 && r.slots()[1].1 < 0.6);
        ring(&mut r, false, 30);
        assert_eq!(r.waiting(), 0);
        assert_eq!(r.slots()[1].0, Some("stone"));
        // City never moved.
        assert_eq!(r.slots()[0].0, Some("city"));
        assert_eq!(r.slots()[0].1, 1.0);
    }

    #[test]
    fn leaving_every_room_fades_over_the_rooms_own_time() {
        let mut r = WorldReverb::new();
        r.set_rooms(&[one(named("hall", 500.0))]);
        ring(&mut r, true, 30);
        assert_eq!(r.slots()[0].1, 1.0);
        r.set_room(None);
        // Not cut: still above half after 10 ms.
        ring(&mut r, false, 1);
        assert!(r.slots()[0].1 > 0.9);
        ring(&mut r, false, 30);
        assert_eq!(r.slots()[0].1, 0.0);
        assert_eq!(r.slots()[0].0, Some("hall"));
    }

    #[test]
    fn a_to_b_to_a_reuses_the_ringing_slot() {
        let mut r = WorldReverb::new();
        r.set_rooms(&[one(named("a", 200.0))]);
        ring(&mut r, true, 2);
        r.set_rooms(&[one(named("b", 200.0))]);
        ring(&mut r, false, 2);
        r.set_rooms(&[one(named("a", 200.0))]);
        let slots = r.slots();
        assert_eq!(slots[0].0, Some("a"));
        assert_eq!(slots[1].0, Some("b"));
        assert_eq!(r.waiting(), 0);
        // The tail kept ringing through the change.
        assert!(ring(&mut r, false, 1) > 0.0);
    }

    #[test]
    fn one_environment_may_hold_both_slots_with_its_own_gains() {
        let mut r = WorldReverb::new();
        let left = RoomSlotParams { room: named("mountains", 0.0), weight: 1.0, directional: Some([1.0, 0.0, 1.0, 0.0]), effect: None };
        let right = RoomSlotParams { room: named("mountains", 0.0), weight: 0.5, directional: Some([0.0, 1.0, 0.0, 1.0]), effect: None };
        r.set_rooms(&[left.clone(), right.clone()]);
        ring(&mut r, false, 1);
        assert_eq!(r.slots(), vec![(Some("mountains"), 1.0), (Some("mountains"), 0.5)]);
        // Swapping their order keeps each in its slot.
        r.set_rooms(&[right, left]);
        ring(&mut r, false, 1);
        assert_eq!(r.waiting(), 0);
        assert_eq!(r.slots(), vec![(Some("mountains"), 1.0), (Some("mountains"), 0.5)]);
        let [a, b] = directional_to_stereo([0.5; 4]);
        assert!((a - 0.5).abs() < 1e-6 && (b - 0.5).abs() < 1e-6);
        let [l, rr] = directional_to_stereo([1.0, 0.0, 1.0, 0.0]);
        assert!(l > 0.99 && rr == 0.0);
    }

    /// A send at its own level (one Wwise voice's row level into a shared
    /// room: h2amp-relic-emitter-refresh.md) is heard exactly as the shared
    /// send at that weight, is not scaled by the slot's weight, and lasts
    /// one span.
    #[test]
    fn own_sends_reach_their_room_at_their_own_level() {
        let rooms = [RoomSlotParams { room: named("bus 7", 0.0), weight: 0.5, directional: None, effect: None }];
        let mut shared = WorldReverb::new();
        shared.set_rooms(&rooms);
        let mut own = WorldReverb::new();
        own.set_rooms(&rooms);
        let slot = own.slot_holding("bus 7").expect("the room's slot");
        assert_eq!(own.slot_holding("bus 8"), None);
        let mut impulse = vec![0.0f32; 2048];
        impulse[0] = 1.0;
        impulse[1] = 1.0;
        let silence = vec![0.0f32; 2048];
        let (mut a, mut b) = (vec![0.0f32; 2048], vec![0.0f32; 2048]);
        shared.process(&impulse, &mut a, 1024);
        let buffer = own.own_send_mut(OwnSendTarget::Slot(slot), 1024).expect("slot buffer");
        buffer[0] = 0.5;
        buffer[1] = 0.5;
        assert!(!own.is_idle());
        own.process(&silence, &mut b, 1024);
        assert!(a.iter().any(|v| v.abs() > 1e-6), "the room rang");
        assert!(a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-6), "0.5 of its own = the shared send at weight 0.5");
        // Cleared after the span: the next span is the tail alone in both.
        let (mut a2, mut b2) = (vec![0.0f32; 2048], vec![0.0f32; 2048]);
        shared.process(&silence, &mut a2, 1024);
        own.process(&silence, &mut b2, 1024);
        assert!(a2.iter().zip(&b2).all(|(x, y)| (x - y).abs() < 1e-6));
        // Not scaled by the slot weight: a slot at weight 0 still hears it.
        let mut quiet = WorldReverb::new();
        quiet.set_rooms(&[RoomSlotParams { room: named("bus 7", 0.0), weight: 0.0, directional: None, effect: None }]);
        let slot = quiet.slot_holding("bus 7").expect("listed room");
        if let Some(buffer) = quiet.own_send_mut(OwnSendTarget::Slot(slot), 1024) {
            buffer[0] = 1.0;
        }
        let mut c = vec![0.0f32; 2048];
        quiet.process(&silence, &mut c, 1024);
        assert!(c.iter().any(|v| v.abs() > 1e-6));
        // The pass-through return takes its own sends unchanged, at no
        // pass-through weight.
        let mut through = WorldReverb::new();
        if let Some(buffer) = through.own_send_mut(OwnSendTarget::PassThrough, 4) {
            buffer[2] = 0.3;
        }
        assert_eq!(through.own_send_mut(OwnSendTarget::Slot(5), 4), None, "past the slots");
        let mut d = vec![0.0f32; 8];
        through.process(&[0.0; 8], &mut d, 4);
        assert_eq!(d[2], 0.3);
        assert!(through.is_idle(), "cleared after the span");
    }

    /// h2amp-duplicate.md: a Wwise send row ramps previous → current over
    /// exactly one 1,024-frame block whatever the room's own rate, and a
    /// row that disappeared renders one more block toward zero.
    #[test]
    fn aux_rows_ramp_over_one_block() {
        let mut r = WorldReverb::new();
        let silence = vec![0.0f32; 2048];
        let mut out = vec![0.0f32; 2048];
        // A slow room (two seconds) still reaches its row's gain in a block.
        r.set_rooms_over(&[RoomSlotParams { room: named("bus 7", 2000.0), weight: 0.25, directional: None, effect: None }], 1024);
        r.process(&silence, &mut out, 512);
        assert!((r.slots()[0].1 - 0.125).abs() < 1e-6, "half way at half a block: {:?}", r.slots());
        r.process(&silence, &mut out, 512);
        assert!((r.slots()[0].1 - 0.25).abs() < 1e-6);
        // The rows of one bus add: 0.25 + 0.75 = 1 next block.
        r.set_rooms_over(&[RoomSlotParams { room: named("bus 7", 2000.0), weight: 1.0, directional: None, effect: None }], 1024);
        r.process(&silence, &mut out, 1024);
        assert!((r.slots()[0].1 - 1.0).abs() < 1e-6);
        // Gone from the list: zero one block later, not two seconds.
        r.set_rooms_over(&[], 1024);
        r.process(&silence, &mut out, 1024);
        assert_eq!(r.slots()[0].1, 0.0);
    }

    /// The world's slot ops: slot identity is the index; a preset change
    /// keeps the tail; weights ramp over the step.
    #[test]
    fn slot_ops_address_physical_slots() {
        let mut r = WorldReverb::new();
        let slot = |i: u8, name: &str, weight: f32| RoomSlot { slot: i, room: Some(named(name, 500.0)), weight, ramp_ms: 125.0, directional: [1.0; 4] };
        r.set_slots(&[slot(1, "city", 1.0)]);
        ring(&mut r, false, 8);
        ring(&mut r, true, 1);
        assert_eq!(r.slots()[1], (Some("city"), 1.0));
        assert_eq!(r.slots()[0].0, None);
        assert_eq!(r.environment(), Some("city"));
        // A new preset on the ringing slot keeps its tail.
        r.set_slots(&[slot(1, "hallway", 0.5)]);
        assert!(ring(&mut r, false, 8) > 0.0);
        assert_eq!(r.slots()[1], (Some("hallway"), 0.5));
        // Out of range: ignored.
        r.set_slots(&[slot(5, "x", 1.0)]);
        assert_eq!(r.slots().len(), 2);
    }

    /// Research wave 9, g1:260: Halo 2's azimuth image drives nothing in
    /// MCC (one Miles master reverb), so its slots are heard all around
    /// whatever directional gains the op carries; another title keeps them.
    #[test]
    fn halo2_rooms_are_nondirectional() {
        let slot = RoomSlot { slot: 0, room: Some(named("cave", 500.0)), weight: 1.0, ramp_ms: 0.0, directional: [1.0, 0.0, 1.0, 0.0] };
        let mut h2 = WorldReverb::new();
        h2.set_game(GameId::Halo2);
        h2.set_slots(std::slice::from_ref(&slot));
        assert_eq!(h2.slots[0].output.iter().take(2).map(Ramp::target).collect::<Vec<_>>(), vec![1.0, 1.0]);
        let mut h3 = WorldReverb::new();
        h3.set_game(GameId::Halo3);
        h3.set_slots(&[slot]);
        assert_eq!(h3.slots[0].output.iter().take(2).map(Ramp::target).collect::<Vec<_>>(), directional_to_stereo([1.0, 0.0, 1.0, 0.0]).to_vec());
    }

    /// ODST's XAudio2 parameter conversion (`0x140788610`, `verify_dsp.py`).
    #[test]
    fn odst_quantizes_like_its_backend() {
        let r = RoomParams { room_db: -12.3456, room_hf_db: -3.009, reflections_db: -0.999, reverb_db: 1.2345, reflections_delay_s: 0.0004, reverb_delay_s: 0.0909, diffusion: 0.99, density: 0.5, decay_hf_ratio: 1.5, decay_time_s: 2.0, ..room() };
        let o = title_parameters(&r, rules_of(GameId::Halo3Odst));
        assert!((o.room_db + 12.34).abs() < 1e-5);
        assert!((o.room_hf_db + 3.0).abs() < 1e-5);
        assert!((o.reflections_db + 0.99).abs() < 1e-5);
        assert!((o.reverb_db - 1.23).abs() < 1e-5);
        // 0.4 ms clamps up to 1 ms; 90.9 ms becomes 84.
        assert!((o.reflections_delay_s - 0.001).abs() < 1e-7);
        assert!((o.reverb_delay_s - 0.084).abs() < 1e-7);
        // trunc(15·0.99) = 14 fifteenths.
        assert!((o.diffusion - 14.0 / 15.0).abs() < 1e-6);
        // A ratio at or above one multiplies the decay.
        assert!((o.decay_time_s - 3.0).abs() < 1e-6);
        let p = title_parameters(&RoomParams { reflections_delay_s: 0.5, decay_hf_ratio: 0.5, ..r.clone() }, rules_of(GameId::Halo3Odst));
        assert!((p.reflections_delay_s - 0.299).abs() < 1e-7);
        assert!((p.decay_time_s - 2.0).abs() < 1e-6);
        // Other titles pass through.
        assert_eq!(title_parameters(&r, rules_of(GameId::Halo3)), r);
        assert_eq!(title_parameters(&r, &AudioRules::of(None).reverb), r);
    }

    /// Halo 2's normalized controls (`0x48DB60`, `verify_classic_pas.py`).
    #[test]
    fn halo2_uses_its_normalized_room_and_reflections() {
        assert!((h2_room_control(-10.0) - 0.9).abs() < 1e-6);
        assert_eq!(h2_room_control(-150.0), 0.0);
        assert_eq!(h2_room_control(20.0), 1.0);
        assert!((h2_reflections_control(-12.0) - 0.8).abs() < 1e-6);
        assert_eq!(h2_reflections_control(10.0), 1.0);
        let r = RoomParams { room_db: -10.0, reflections_db: -12.0, reverb_db: 0.0, ..room() };
        let t = ReverbTuning::with_rules(&r, rules_of(GameId::Halo2));
        assert!((t.early_gain - 0.9 * 0.8).abs() < 1e-5);
        assert!((t.late_gain - 0.9).abs() < 1e-5);
        // Without the title: the crate's dB mapping.
        let g = ReverbTuning::from_room(&r);
        assert!((g.late_gain - db_to_linear(-10.0)).abs() < 1e-6);
    }

    /// Reach's octave and dB slew (`0x1400C6260`): the 27 frequency vectors
    /// of `verify_dsp.py` (old × target × step).
    #[test]
    fn reach_slews_frequency_in_octaves_and_levels_in_db() {
        for old in [500.0f32, 1000.0, 20000.0] {
            for target in [100.0f32, 500.0, 20000.0] {
                for step in [0.0f32, 0.125, 1.0] {
                    let want = (f64::from(old) * 2f64.powf(f64::from(step))).min(f64::from(target).max(f64::from(old) * 2f64.powf(-f64::from(step))));
                    let got = slew_frequency_hz(old, target, step);
                    assert!((f64::from(got) - want).abs() <= want * 1e-6, "{old} {target} {step}: {got} vs {want}");
                }
            }
        }
        // Spot values: one eighth of an octave down from 1 kHz; a full
        // octave up from 500 Hz stops at 1 kHz; step 0 holds.
        assert!((slew_frequency_hz(1000.0, 100.0, 0.125) - 917.004).abs() < 0.01);
        assert_eq!(slew_frequency_hz(500.0, 20000.0, 1.0), 1000.0);
        assert_eq!(slew_frequency_hz(500.0, 100.0, 0.0), 500.0);
        assert_eq!(slew_level_db(0.0, -20.0, 0.125), -8.0);
        assert_eq!(slew_level_db(-20.0, 0.0, 1.0), 0.0);
    }

    /// A Reach slot retuned while ringing moves its levels at the slew
    /// limits; another title steps at once.
    #[test]
    fn a_reach_retune_slews_its_levels() {
        let quiet = RoomParams { room_db: -64.0, transition_ms: 1000.0, ..named("a", 1000.0) };
        let loud = RoomParams { room_db: 0.0, ..quiet.clone() };
        let mut reach = Reverb::new();
        reach.set_rules(rules_of(GameId::HaloReach));
        reach.configure(&quiet);
        reach.input.set(1.0, 0);
        let mut send = vec![0.0f32; 2048];
        send[0] = 1.0;
        let mut out = vec![0.0f32; 2048];
        reach.process(&send, &mut out, 1024);
        reach.configure(&loud);
        let start = reach.tuning.map(|t| t.late_gain).unwrap_or(0.0);
        assert!((start - db_to_linear(-64.0)).abs() < 1e-6);
        // 0.5 s at 64 dB a second: −32 dB.
        let silence = vec![0.0f32; 2000];
        let mut scratch = vec![0.0f32; 2000];
        for _ in 0..(MIX_RATE as usize / 2 / 1000) {
            reach.process(&silence, &mut scratch, 1000);
        }
        let half = reach.tuning.map(|t| t.late_gain).unwrap_or(0.0);
        assert!((half - db_to_linear(-32.0)).abs() < 1e-4, "{half}");
        let mut other = Reverb::new();
        other.set_rules(rules_of(GameId::Halo3));
        other.configure(&quiet);
        other.input.set(1.0, 0);
        other.process(&send, &mut out, 1024);
        other.configure(&loud);
        assert!((other.tuning.map(|t| t.late_gain).unwrap_or(0.0) - 1.0).abs() < 1e-6);
    }

    /// ODST's slot advance (`0x14033AF90`) slews no preset parameter: a
    /// ringing ODST slot retuned to a louder room takes its levels at once,
    /// keeping its tail.
    #[test]
    fn an_odst_retune_steps_its_preset() {
        let quiet = RoomParams { room_db: -64.0, transition_ms: 1000.0, ..named("a", 1000.0) };
        let loud = RoomParams { room_db: 0.0, ..quiet.clone() };
        let mut odst = Reverb::new();
        odst.set_rules(rules_of(GameId::Halo3Odst));
        odst.configure(&quiet);
        odst.input.set(1.0, 0);
        let mut send = vec![0.0f32; 2048];
        send[0] = 1.0;
        let mut out = vec![0.0f32; 2048];
        odst.process(&send, &mut out, 1024);
        assert!(!odst.is_quiet(), "the slot rings");
        odst.configure(&loud);
        assert!(odst.slew.is_none());
        let expected = ReverbTuning::with_rules(&loud, rules_of(GameId::Halo3Odst)).late_gain;
        assert!((odst.tuning.map(|t| t.late_gain).unwrap_or(0.0) - expected).abs() < 1e-6);
        assert!(!odst.is_quiet(), "the retune keeps the tail");
    }

    /// convolution.md: a bus whose insert is absent still mixes its send,
    /// unchanged, with no tail.
    #[test]
    fn a_pass_through_returns_the_send_without_a_tail() {
        let mut r = WorldReverb::new();
        r.set_pass_through(0.5);
        let mut out = vec![0.0f32; 4096];
        r.process(&[1.0f32; 4096], &mut out, 2048);
        assert!((out[4094] - 0.5).abs() < 1e-6, "{}", out[4094]);
        let mut tail = vec![0.0f32; 256];
        r.process(&[0.0f32; 256], &mut tail, 128);
        assert!(tail.iter().all(|&v| v == 0.0));
        r.set_pass_through(0.0);
        r.process(&[0.0f32; 4096], &mut out, 2048);
        assert!(r.is_idle());
    }

    #[test]
    fn dry_rooms_add_nothing() {
        let mut r = WorldReverb::new();
        let send = vec![0.5f32; 256];
        let mut out = vec![0.0f32; 256];
        r.process(&send, &mut out, 128);
        assert!(out.iter().all(|&v| v == 0.0));
    }

    /// h3-guardian-wet.md: six lane gains, center and LFE unity; the
    /// processor multiplies each lane, bypass passes, mute and an invalid
    /// buffer silence (`verify_h3_guardian_wet.py` `output_controls`).
    #[test]
    fn halo3_lane_gains_and_their_processor() {
        let lanes = lane_gains([0.38233, 0.45344, 0.1, f32::NAN]);
        assert_eq!(lanes, [0.38233, 0.45344, 1.0, 1.0, 0.1, 0.0]);
        let signal = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let mut buf = signal;
        apply_lane_gains(&mut buf, lanes, LaneGainMode::Apply, true);
        assert_eq!(buf, [0.38233, 0.90688, 3.0, 4.0, 0.5, 0.0]);
        let mut buf = signal;
        apply_lane_gains(&mut buf, lanes, LaneGainMode::Bypass, true);
        assert_eq!(buf, signal);
        let mut buf = signal;
        apply_lane_gains(&mut buf, lanes, LaneGainMode::Mute, true);
        assert!(buf.iter().all(|&x| x == 0.0));
        let mut buf = signal;
        apply_lane_gains(&mut buf, lanes, LaneGainMode::Bypass, false);
        assert!(buf.iter().all(|&x| x == 0.0), "an invalid buffer is silent");
        // The stereo fold: equal gains give that gain a side; the center
        // and LFE lanes add nothing (the reverb leaves them silent).
        let [l, r] = directional_to_stereo([0.5; 4]);
        assert!((l - 0.5).abs() < 1e-6 && (r - 0.5).abs() < 1e-6);
        assert_eq!(directional_to_stereo([0.0; 4]), [0.0, 0.0]);
    }

    /// h3-guardian-wet.md: on a 5.1 output Halo 3's lanes land on real
    /// speakers: front left and right on 0 and 1, rear left and right on 4
    /// and 5, each the room's tail times its own lane gain; center and LFE
    /// silent. Quad puts the rear lanes on 2 and 3.
    #[test]
    fn halo3_lane_gains_on_51_and_quad_speakers() {
        let gains = [0.38233, 0.45344, 0.1, 0.7];
        for (layout, rear) in [(OutputLayout::Surround51, [4usize, 5]), (OutputLayout::Quad, [2, 3])] {
            let ch = layout.channels();
            let make = |directional: [f32; 4]| {
                let mut r = WorldReverb::new();
                r.set_game(GameId::Halo3);
                r.set_layout(layout);
                r.set_slots(&[RoomSlot { slot: 0, room: Some(named("hall", 0.0)), weight: 1.0, ramp_ms: 0.0, directional }]);
                r
            };
            let (mut plain, mut directed) = (make([1.0; 4]), make(gains));
            let frames = 8192;
            let mut send = vec![0.0f32; frames * 2];
            send[0] = 1.0;
            send[1] = 0.5;
            let mut a = vec![0.0f32; frames * ch];
            let mut b = vec![0.0f32; frames * ch];
            plain.process(&send, &mut a, frames);
            directed.process(&send, &mut b, frames);
            let mut heard = false;
            for i in 0..frames {
                let at = |buf: &[f32], c: usize| buf[i * ch + c];
                for (c, g) in [(0, gains[0]), (1, gains[1]), (rear[0], gains[2]), (rear[1], gains[3])] {
                    assert_eq!(at(&b, c), at(&a, c) * g, "{layout:?} frame {i} channel {c}");
                }
                // The back speakers take the same side's tail.
                assert_eq!(at(&a, rear[0]), at(&a, 0));
                assert_eq!(at(&a, rear[1]), at(&a, 1));
                if layout == OutputLayout::Surround51 {
                    assert_eq!(at(&b, 2), 0.0, "center");
                    assert_eq!(at(&b, 3), 0.0, "LFE");
                }
                heard |= at(&a, 0) != 0.0;
            }
            assert!(heard, "{layout:?}: the room rang");
        }
        // Stereo keeps the fold.
        assert_eq!(directional_to_layout(gains, OutputLayout::Stereo)[..2], directional_to_stereo(gains));
        assert_eq!(directional_to_layout(gains, OutputLayout::Surround71), [gains[0], gains[1], gains[2], gains[3]]);
    }

    /// Halo 3's lane gains step at the update (the processor holds each
    /// block constant: h3-guardian-wet.md); other titles move them over
    /// the step.
    #[test]
    fn halo3_lane_gains_step_at_the_update() {
        let slot = |directional: [f32; 4]| RoomSlot { slot: 0, room: Some(named("hall", 500.0)), weight: 1.0, ramp_ms: 50.0, directional };
        for (game, steps) in [(GameId::Halo3, true), (GameId::HaloReach, false)] {
            let mut r = WorldReverb::new();
            r.set_game(game);
            r.set_slots(&[slot([1.0; 4])]);
            r.set_slots(&[slot([0.0; 4])]);
            let ramp = &r.slots[0].output[0];
            assert_eq!(ramp.value() == 0.0, steps, "{game:?}");
            assert_eq!(ramp.is_ramping(), !steps, "{game:?}");
        }
    }

    /// A Matrix Reverb aux bus (8 lines, LFE processed).
    fn matrix_bus() -> AuxReverbParams {
        AuxReverbParams::Matrix(crate::wwise::matrix_reverb::MatrixReverbParams { decay_s: 1.2, hf_ratio: 1.0, delay_count: 8, dry_db: -96.0, wet_db: 0.0, pre_delay_s: 0.0, process_lfe: true, custom_delays_ms: None })
    }

    /// The Wwise voices' sends reach a surround aux room on every plane:
    /// the slot's own-send buffer holds the instance's planes (5.1: six, in
    /// its order L R C BL BR LFE), and what is written on a plane is what
    /// the native instance receives there, its return landing on the
    /// speakers in the sink's order. A stereo output keeps two channels.
    #[test]
    fn a_surround_room_takes_its_own_sends_on_every_plane() {
        let params = matrix_bus();
        let mut stereo = WorldReverb::new();
        stereo.set_rooms(&[RoomSlotParams { room: room(), weight: 1.0, directional: None, effect: Some(params.clone()) }]);
        assert_eq!(stereo.own_send_width(OwnSendTarget::Slot(0)), Some(2));
        assert_eq!(stereo.own_send_width(OwnSendTarget::PassThrough), Some(2));
        for (layout, planes, speaker_of) in [(OutputLayout::Surround51, ReturnLayout::Surround51, &[0usize, 1, 2, 4, 5, 3][..]), (OutputLayout::Surround71, ReturnLayout::Surround71, &[0, 1, 2, 4, 5, 6, 7, 3][..])] {
            let mut world = WorldReverb::new();
            world.set_layout(layout);
            world.set_rooms(&[RoomSlotParams { room: room(), weight: 1.0, directional: None, effect: Some(params.clone()) }]);
            let slot = world.slot_holding("test\\hall").expect("a slot");
            let width = planes.channels();
            assert_eq!(world.own_send_width(OwnSendTarget::Slot(slot)), Some(width));
            assert_eq!(world.own_send_width(OwnSendTarget::Slot(9)), None);
            let (frames, ch) = (512, layout.channels());
            // An impulse on the back right plane (4) and half of one on the
            // front right (1).
            let mut reference = AuxReverb::new(&params, MIX_RATE, planes).expect("instance");
            let mut out = vec![0.0f32; frames * ch * 2];
            let mut want = vec![0.0f32; frames * ch * 2];
            for block in 0..2 {
                if block == 0 {
                    let own = world.own_send_mut(OwnSendTarget::Slot(slot), frames).expect("own");
                    assert_eq!(own.len(), frames * width);
                    own[4] = 1.0;
                    own[1] = 0.5;
                }
                let at = block * frames * ch;
                world.process(&vec![0.0; frames * 2], &mut out[at..at + frames * ch], frames);
                reference.process(
                    frames,
                    |i, f| {
                        f.fill(0.0);
                        if block == 0 && i == 0 {
                            f[4] = 1.0;
                            f[1] = 0.5;
                        }
                    },
                    |i, f| {
                        for (p, &speaker) in speaker_of.iter().enumerate() {
                            want[at + i * ch + speaker] += f[p];
                        }
                    },
                );
            }
            assert_eq!(out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "{layout:?}");
            assert!(out.chunks(ch).any(|f| f[5] != 0.0), "{layout:?}: the back right rings");
        }
    }

    /// A slot already running a bus's plug-in takes a changed block of the
    /// same plug-in into the running instance (`AuxReverb::set_params`)
    /// rather than starting a fresh one: its return is the reference
    /// instance's with the same block loaded between the same spans (here a
    /// Matrix wet change, ramped across the next span from the old level),
    /// and an RTPC write reaches it by environment.
    #[test]
    fn a_changed_block_of_the_same_plugin_is_loaded_into_the_running_instance() {
        let params = matrix_bus();
        let AuxReverbParams::Matrix(mut quieter) = params.clone() else { unreachable!() };
        quieter.wet_db = -12.0;
        let quieter = AuxReverbParams::Matrix(quieter);
        let mut world = WorldReverb::new();
        world.set_rooms(&[RoomSlotParams { room: room(), weight: 1.0, directional: None, effect: Some(params.clone()) }]);
        let mut reference = AuxReverb::new(&params, MIX_RATE, ReturnLayout::Stereo).expect("instance");
        let frames = 256;
        // Loading a whole block resets the network (`0x14142D450` sets the
        // structural flag; `matrix_reverb::MatrixReverb::set_params`), and
        // the shortest default line is 13.62 ms (653 frames), so an impulse
        // goes in at the start of every block and five blocks run: the
        // returns after the reload carry its ramp from the old level.
        let blocks = 5;
        let mut out = vec![0.0f32; frames * 2 * blocks];
        let mut want = vec![0.0f32; frames * 2 * blocks];
        for block in 0..blocks {
            if block == 1 {
                world.set_rooms(&[RoomSlotParams { room: room(), weight: 1.0, directional: None, effect: Some(quieter.clone()) }]);
                assert!(reference.set_params(&quieter));
            }
            if block == 2 {
                assert_eq!(world.set_native_param("test\\hall", 4, -3.0), 1);
                reference.set_param(4, (-3.0f32).to_le_bytes());
            }
            let slot = world.slot_holding("test\\hall").expect("a slot");
            world.own_send_mut(OwnSendTarget::Slot(slot), frames).expect("own")[0] = 1.0;
            let at = block * frames * 2;
            world.process(&vec![0.0; frames * 2], &mut out[at..at + frames * 2], frames);
            reference.process(
                frames,
                |i, f| {
                    f.fill(0.0);
                    if i == 0 {
                        f[0] = 1.0;
                    }
                },
                |i, f| {
                    want[at + i * 2] += f[0];
                    want[at + i * 2 + 1] += f[1];
                },
            );
        }
        assert_eq!(out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        assert!(out.iter().any(|&v| v != 0.0));
        let slot = world.slot_holding("test\\hall").expect("a slot");
        assert_eq!(world.slots[slot].reverb.native(), Some(&quieter));
    }

    /// The pass-through return on a surround output copies its planes onto
    /// the speakers (the bus mixes into the master node plane for plane):
    /// a send on the back right plane plays on the back right speaker; on
    /// quad the 5.1 center folds onto the fronts.
    #[test]
    fn a_surround_pass_through_returns_its_planes() {
        for (layout, back_right) in [(OutputLayout::Surround51, 5usize), (OutputLayout::Surround71, 5), (OutputLayout::Quad, 3)] {
            let mut world = WorldReverb::new();
            world.set_layout(layout);
            let ch = layout.channels();
            let own = world.own_send_mut(OwnSendTarget::PassThrough, 4).expect("own");
            own[4] = 1.0;
            own[2] = 0.5;
            let mut out = vec![0.0f32; 4 * ch];
            world.process(&[0.0; 8], &mut out, 4);
            let mut want = vec![0.0f32; ch];
            want[back_right] = 1.0;
            if layout == OutputLayout::Quad {
                want[0] = 0.5 * super::super::pan::FOLD_K;
                want[1] = 0.5 * super::super::pan::FOLD_K;
            } else {
                want[2] = 0.5;
            }
            assert_eq!(&out[..ch], &want[..], "{layout:?}");
            assert!(out[ch..].iter().all(|&v| v == 0.0));
        }
    }

    /// The Wwise titles' buses (H4 `0x14034A050`, H2AMP `0x1403471F0`):
    /// every bus is its own instance, so a new room never waits for an
    /// outgoing one's tail; `make_room_for` grows the slots instead, and
    /// the outgoing room keeps its slot and rings out.
    #[test]
    fn make_room_for_gives_every_bus_a_slot_without_waiting() {
        let mut r = WorldReverb::new();
        r.set_game(GameId::Halo4);
        let (a, b, c) = (one(named("outpost", 0.0)), one(named("cave", 0.0)), one(named("hallway", 0.0)));
        assert_eq!(r.make_room_for(&[a.clone(), b.clone()]), 0, "two slots hold two rooms");
        r.set_rooms_over(&[a.clone(), b.clone()], 1024);
        assert!(ring(&mut r, true, 2) > 0.0);
        // Outpost leaves while hallway arrives: outpost still rings, so a
        // third slot is added rather than hallway waiting.
        assert_eq!(r.make_room_for(&[b.clone(), c.clone()]), 1);
        r.set_rooms_over(&[b.clone(), c.clone()], 1024);
        assert_eq!(r.waiting(), 0, "no room waits");
        let slots = r.slots();
        assert_eq!(slots.len(), 3);
        assert_eq!(slots[0].0, Some("outpost"), "the outgoing room keeps its slot and its tail");
        assert_eq!(slots[1].0, Some("cave"));
        assert_eq!(slots[2].0, Some("hallway"));
        // Once outpost has rung down, its slot is free for the next room.
        ring(&mut r, false, 4);
        assert_eq!(r.make_room_for(&[b.clone(), c.clone(), one(named("stone", 0.0))]), 0);
        // Three rooms at once from nothing: three slots.
        let mut r = WorldReverb::new();
        assert_eq!(r.make_room_for(&[a.clone(), b.clone(), c.clone()]), 1);
        r.set_rooms_over(&[a, b, c], 1024);
        assert_eq!(r.waiting(), 0);
        assert_eq!(r.slots().len(), 3);
    }

    /// A grown world keeps the pass-through return's buffer last.
    #[test]
    fn make_room_for_keeps_the_pass_through_buffer_last() {
        let mut r = WorldReverb::new();
        let rooms: Vec<RoomSlotParams> = ["a", "b", "c", "d"].iter().map(|n| one(named(n, 0.0))).collect();
        assert_eq!(r.make_room_for(&rooms), 2);
        assert_eq!(r.own.len(), 5);
        assert_eq!(r.own_live.len(), 5);
        assert!(r.own_send_mut(OwnSendTarget::Slot(3), 4).is_some());
        assert!(r.own_send_mut(OwnSendTarget::Slot(4), 4).is_none(), "past the slots");
        r.own_send_mut(OwnSendTarget::PassThrough, 4).expect("the pass-through")[0] = 1.0;
        assert!(r.own_live[4], "the pass-through is the last buffer");
        // The pass-through's write lands in the last buffer, not slot 3's
        // (which the probe above marked live with nothing in it).
        assert_eq!(r.own[4][0], 1.0);
        assert!(r.own[3].iter().all(|&v| v == 0.0), "slot 3's buffer is untouched");
    }
}
