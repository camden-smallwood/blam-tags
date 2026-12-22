//! Explaining sound and silence (spec §10.3): a read-only snapshot of a
//! world's playback (counts by state, each request's piece, media, source
//! and mix positions and gain stages, its last outcome), a bounded log of
//! the session's decisions with their reasons, and the DSP coverage of each
//! stage (spec §8.2: verified algorithm, measured approximation, bypassed or
//! missing input).
//!
//! Snapshots are built on demand and outside the device callback (spec §2.2
//! `SoundSnapshot`: "Generated outside the callback"): a session makes one when
//! it is asked, the render worker only of a world somebody looks at
//! ([`AudioControl::snapshot`](crate::transport::AudioControl::snapshot)).

use std::collections::VecDeque;

use blam_sim::sound::sound_commands::{ListenerState, SilenceReason};
use blam_sim::sound::sound_ids::{MediaId, RequestId, WorldId};

use crate::media::MediaStats;

/// How faithfully a DSP stage reproduces the games (spec §8.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CoverageStatus {
    /// The algorithm is the measured one.
    Verified,
    /// A modeled stand-in shaped by the measured parameters.
    MeasuredApproximation,
    /// Unsupported and passed through dry.
    Bypassed,
    /// The stage has no input to work from (a standalone object's dry
    /// space).
    MissingInput,
}

impl CoverageStatus {
    pub fn label(self) -> &'static str {
        match self {
            CoverageStatus::Verified => "verified algorithm",
            CoverageStatus::MeasuredApproximation => "measured approximation",
            CoverageStatus::Bypassed => "bypassed unsupported insert",
            CoverageStatus::MissingInput => "missing input",
        }
    }
}

/// One stage's coverage.
#[derive(Debug, Clone, PartialEq)]
pub struct DspCoverage {
    pub stage: &'static str,
    pub status: CoverageStatus,
    pub note: &'static str,
}

/// The coverage of the session's stages; `room` says whether the world has
/// an environment, `wwise` whether it plays Wwise banks. A Wwise world's
/// bus inserts are listed per plug-in by [`dsp_coverage_with_inserts`].
pub fn dsp_coverage(room: bool, wwise: bool) -> Vec<DspCoverage> {
    dsp_coverage_with_inserts(room, wwise, Vec::new())
}

/// [`dsp_coverage`] plus one row per plug-in kind present on the world's
/// bus mixers (`crate::mix::inserts::InsertGraph::coverage`: verified,
/// measured approximation, or bypassed with the reason; spec §8.2, research
/// `flanger.md` #9: say when an insert is bypassed or unsupported).
pub fn dsp_coverage_with_inserts(room: bool, wwise: bool, inserts: Vec<DspCoverage>) -> Vec<DspCoverage> {
    let mut rows = vec![
        DspCoverage { stage: "resample", status: CoverageStatus::MeasuredApproximation, note: "Wwise: the measured linear interpolator on a 16.16 cursor, step round(65536 · source_rate/48000 · 2^(cents/1200)) moved sample by sample across the control block, ending when no following sample remains (h4-producer-end.md); classic: 4-point Hermite, the titles' resamplers not reproduced; the phase carried across piece seams; pitch clamped to ±2,400 cents (Wwise) or −3,600…+2,400 (classic)" },
        DspCoverage { stage: "pan", status: CoverageStatus::MeasuredApproximation, note: "the session's layout (stereo, quad, 5.1 or 7.1, from the endpoint's channel count: device-output.md #8). Stereo: Wwise mono voices on the measured stereo panner, power sin² of the quantized azimuth (h2amp-motion-impulses.md, 45° → 0.923880 / 0.382683); classic equal-power by the sine of the azimuth. Halo CE on DirectSound's MultiPan3D at every layout (dsound.dll: azimuth only, a tangent pair law between the device's speaker angles, part of the power to the opposite side within 2.5 units, the LFE never picked). Quad and wider: Halo 3 on its traced four diagonal speakers, 1 − clamp(|(v − s)/2|², 0, 1) (spatial.md); Wwise on its measured surround panner (speaker angles 30°/110°/142°, sin² pair table, center % on the front pair, spread fan; halo4_tag_test 0x1413DE3A0), its rear gain (0.7, radio-combo fade) on the back pair; Halo 2 and Reach equal-power pairwise around the ring (their laws live in mss32.dll and XAudio2's X3DAudio), with the games' measured LFE rules (Halo 2: 0.1, 0 for \"bypass lfe\", LFE alone for \"send to lfe\"; Reach: center zeroed, LFE only for \"send (mono) to lfe\" at its \"send to lfe gain\"), the class LFE flags read from the kit's sound classes by option name (Halo 2's remastered class 17 sends to the LFE; Reach's sending classes at −12 dB); stereo beds on the front pair, balanced, not split; wider sources on their own speakers (the ODST quad route on 5.1 speakers 0, 1, 4, 5); the room send stays the stereo reference's" },
        DspCoverage { stage: "downmix", status: CoverageStatus::MeasuredApproximation, note: "a source channel the layout lacks folds at 1/sqrt(2): on stereo center and surrounds to their sides, LFE dropped (the measured H4/H2AMP stereo fold); on quad the center to both fronts; a side to the back of its side; classic folds unmeasured. Rooms: their four directional gains on the front and back pairs (Halo 3's six lanes, center and LFE silent: h3-guardian-wet.md), folded to stereo on a stereo output" },
        DspCoverage { stage: "low-pass", status: CoverageStatus::MeasuredApproximation, note: "Wwise: two Butterworth biquads in series (formula verified, wwise-dsp.md; topology measured in halo4_tag_test 0x1413D1EF0): the voice node on the whole source before the aux sends, its control the maximum of the voice, distance, cone and occlusion LPF, then the dry node on the dry path only, its control the obstruction LPF; each control interpolated in eight 128-frame steps a block (pitch-pcm.md); the LPF-unit mapping and the dry path's base LPF (not modeled) are an approximation (acoustic-dsp.md #34); the classic titles split the direct path (obstruction and occlusion) and the room send (occlusion) into clean and filtered sends (acoustic-dsp.md); the Waves Q10 obstruction/occlusion presets are not available, so Butterworth low-passes stand in: fixed 1 kHz / 500 Hz (an approximation, not the H3 filters: h3-filter-boundary.md), or, for Reach, the cutoff and gain of the world's slewed transmission filter pairs (SetTransmissionFilters; reach-reverb-device.md #5)" },
        DspCoverage { stage: "fades", status: CoverageStatus::MeasuredApproximation, note: "per-title shapes: Reach sqrt from −64 dB to T+D+1 and Halo 2 sqrt of the remaining time (verified against their tables), Wwise curve indices; linear where unmeasured (CE, H3, ODST); a world gain change on a request (a Halo 2 crossfade's outgoing side, a layer fade) moves along the same curve (h2-layers.md #3)" },
        DspCoverage { stage: "propagation", status: CoverageStatus::MeasuredApproximation, note: "the sound world computes obstruction (the titles' structure rays; Reach's wide mask and targeted reverse behind their console switches), portal exclusion and door occlusion from the level (blam-sim sound_obstruction: the zone set's saved audibility rooms when current, else clusters merged across seams; door values from machine positions), then the class transmission curve; render PVS is never substituted (acoustic-dsp.md #6). Doors follow a device audition's motion (the scene host moves the machine's door occluders over the audition's travel: ObstructionWorld::set_machine_position); otherwise a door stays at its placed position, since the preview runs no device simulation. Source submersion is not an input: Halo 3 gives a source in water the water's material and depth (Ares game_sound_transmission.cpp:425-432), but only the transmission debug text reads them; the voice update carries obstruction, occlusion and reverb gain alone (sound_manager.cpp channel_refresh_location, platform_sound.h s_platform_sound_voice_update_definition). Missing input: Halo 4 / H2AMP Havok rays, recorded as InputUnavailable" },
        if room {
            DspCoverage { stage: "room", status: CoverageStatus::MeasuredApproximation, note: "Freeverb-style reverb per slot from the environment's parameters (per-title parameter conversion: ODST quantization, Halo 2 normalized levels, Reach slew), slots matched by environment and faded at their own rates; not the Windows reverb. A Wwise RoomVerb or Matrix Reverb aux bus (H4, H2AMP) runs the plug-in's own algorithm instead, one instance per bus in send mode (dry leg zeroed) on the bus's channel layout as the game sets it (every bus inherits the device mask: halo4_tag_test 0x14140BCF0, XAudio2 sink 0x14140F120; stereo, 5.1 on quad and 5.1, 7.1), ported from halo4_tag_test (RoomVerb 0x14145C990 with 0x14145D270 / 0x14145EC30 / 0x14145FA20, Matrix 0x14142DB50/0x14142D700 with the 0x14142DC10 kernels) and sample-exact against the native routines under the research harness (wwise-dsp.md §2); a surround return lands on the speakers in the sink's order (0x14141CBC0/0x14141CDE0), on quad with the session's center fold (XAudio2's device downmix not traced); each Wwise voice sends into the instance on every plane, panned as its dry path to the bus's layout (its speaker gains, center % and spread, rear gain) times its send level, as the game mixes it into the aux node (0x1413D1EF0 -> sub_14140B1A0 / sub_14141C680; on quad the send is panned to 5.1, the bus's mask, while the dry path renders the session's quad route), the shared classic send on the front pair; RoomVerb returns in whole 256-frame chunks, one chunk later than the game; parameter RTPCs on the effect are not applied" }
        } else {
            DspCoverage { stage: "room", status: CoverageStatus::MissingInput, note: "no environment: dry" }
        },
    ];
    if wwise {
        rows.push(DspCoverage { stage: "bus mixers", status: CoverageStatus::MeasuredApproximation, note: "voices are summed into each bus with effect slots, its slots run in index order under the bypass mask (reset once when a bypass starts), then the bus's own gain ramps across the block into the next mixer; the room returns join the first mixer on the aux return chain; bus gains below the first mixer stay with the voice (effect-chains.md, wwise-dsp.md §3, meter-ducking.md §4)" });
        rows.push(DspCoverage { stage: "master", status: CoverageStatus::MeasuredApproximation, note: "the master bus's chain (H4: ML1, FutzBox bypassed) runs on the whole mix, then the master level on the measured block ramp (2·⌊i/4⌋ + i mod 4)/1024 (control-pcm.md, master-effects.md)" });
        rows.push(DspCoverage { stage: "aux sends", status: CoverageStatus::MeasuredApproximation, note: "the two strongest game-defined aux buses take the room slots: a RoomVerb or Matrix Reverb bus runs the game's own plug-in, ported bit-exact from halo4_tag_test (wwise/roomverb.rs, wwise/matrix_reverb.rs: every H4 and H2AMP bank preset matches the native output sample for sample), reverb-only as on the game's aux buses (wwise-dsp.md §2), on the device's layout as the game runs them (stereo, 5.1, 7.1; the quad device gets 5.1: 0x14140F120), the 5.1 and 7.1 kernels bit-exact too (RoomVerb 0x14145EC30/0x14145FA20, Matrix 0x14142EBE0/0x14142FFF0/0x141431380/0x141435400/0x141436420), fed each voice panned to the bus's speakers as its dry path times its send level (0x1413D1EF0; stereo outputs: the stereo send), the pass-through return plane for plane onto the speakers, RoomVerb one 256-frame chunk late (its rounding follows the native chunking); a Convolution bus (unregistered in H4/H2AMP) or an empty one returns its send unchanged at its bus gain, as the game does (convolution.md)" });
    }
    rows.extend(inserts);
    rows
}

/// Requests by state.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StateCounts {
    /// Admitted, waiting for a piece's media.
    pub pending: usize,
    /// Rendering.
    pub active: usize,
    /// Advancing silently (over the host voice budget).
    pub virtual_: usize,
    /// Fading out or finishing after a release.
    pub draining: usize,
    /// Their queue ran dry; waiting for the world.
    pub starved: usize,
    /// Starts scheduled for a later frame.
    pub scheduled: usize,
    /// Requests that ended with a fault (not an ordinary reason) so far.
    pub failed: u64,
    /// Requests that ended so far.
    pub ended: u64,
}

/// A request's gain stages.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GainStages {
    pub piece_db: f32,
    /// The control gain (`SetGain`), linear.
    pub control: f32,
    /// The world's spatial gain, linear.
    pub spatial: f32,
    /// The fade envelope.
    pub envelope: f32,
    /// The bus, linear.
    pub bus: f32,
    /// The world master (pause × retirement), linear.
    pub master: f32,
}

/// The piece a request is playing.
#[derive(Debug, Clone, PartialEq)]
pub struct PieceSnapshot {
    pub seq: u32,
    pub kind: &'static str,
    pub media: MediaId,
    pub media_label: String,
    /// Source frame of the cursor, of how many.
    pub source_position: u64,
    pub source_frames: u64,
    /// Mix frame of the piece's first rendered frame.
    pub started_frame: Option<u64>,
}

/// One request.
#[derive(Debug, Clone, PartialEq)]
pub struct RequestSnapshot {
    pub request: RequestId,
    pub role: String,
    pub bus: &'static str,
    pub state: &'static str,
    pub generation: u32,
    pub piece: Option<PieceSnapshot>,
    /// Pieces queued behind the current one.
    pub queued: usize,
    /// Pieces fading or overlapping out.
    pub fading: usize,
    pub gains: GainStages,
    pub spatialized: bool,
    pub distance: f32,
    pub wet: f32,
    pub occlusion: f32,
    /// The latest notable outcome (a `Pending`, a `Starved`).
    pub last_outcome: Option<SilenceReason>,
    /// When it passed each stage, kept apart (h2-cue-channels.md).
    pub stages: RequestStages,
}

/// A request's stages, each recorded once, in mix frames (h2-cue-channels.md
/// "For Baboon, log cue occurrence, selected media, ready state, logical
/// channel, platform binding and first sample separately. Neither a
/// postponed cue nor a channel with no platform source has established a
/// playback onset"; the Halo 2 cue that waited for its recording bound its
/// platform source after its sibling, and with no source free it held a
/// logical channel and never sounded).
///
/// - occurrence: `admitted`, the frame the session took the world's start
///   (the world's own admission has already accepted it: blam-sim
///   `sound_admission`);
/// - `media`: the recording selected for its first piece;
/// - `ready`: the frame that recording was decoded and its voice built (a
///   postponed cue waits here: `Pending` in the feedback);
/// - `logical`: the frame it took a logical channel, the session's voice,
///   which happens on readiness and never before (the Halo 2 cue that waited
///   for its recording "took channel 1 on readiness" after its sibling took
///   channel 0); a request that waits never holds one;
/// - `first_sample`: the first frame its voice rendered, audible or not
///   (`PieceStarted`);
/// - `bound`: the first frame it rendered in an audible render slot, the
///   physical binding (spec §9: 128 across the session; a request over
///   that budget advances virtually and is not bound until it is audible).
///
/// `None`: not reached yet.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RequestStages {
    pub admitted: Option<u64>,
    pub media: Option<MediaId>,
    pub ready: Option<u64>,
    pub logical: Option<u64>,
    pub first_sample: Option<u64>,
    pub bound: Option<u64>,
}

/// One decision the session made, with its reason.
#[derive(Debug, Clone, PartialEq)]
pub struct DecisionEvent {
    pub frame: u64,
    pub world: WorldId,
    pub request: Option<RequestId>,
    pub decision: &'static str,
    pub reason: Option<SilenceReason>,
}

impl DecisionEvent {
    /// `frame world request decision (reason)` for a log line.
    pub fn describe(&self) -> String {
        let request = self.request.map_or_else(|| "-".to_owned(), |r| r.to_string());
        let reason = self.reason.map_or("", SilenceReason::label);
        format!("{:>10} {} {} {} {}", self.frame, self.world, request, self.decision, reason)
    }
}

/// A bounded log of decisions: the oldest drop first.
#[derive(Debug, Clone)]
pub struct EventLog {
    capacity: usize,
    events: VecDeque<DecisionEvent>,
    /// Events dropped for capacity.
    pub dropped: u64,
}

impl EventLog {
    pub fn new(capacity: usize) -> Self {
        EventLog { capacity: capacity.max(1), events: VecDeque::with_capacity(capacity.max(1)), dropped: 0 }
    }

    pub fn push(&mut self, event: DecisionEvent) {
        if self.events.len() >= self.capacity {
            self.events.pop_front();
            self.dropped += 1;
        }
        self.events.push_back(event);
    }

    pub fn iter(&self) -> impl Iterator<Item = &DecisionEvent> {
        self.events.iter()
    }

    pub fn len(&self) -> usize {
        self.events.len()
    }

    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }
}

/// The time mapping's state.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TimeSnapshot {
    pub anchor_frame: u64,
    pub anchor_tick: u64,
    pub anchors: u64,
    pub slips: u64,
    /// Ops applied after their frame, and one-shots expired.
    pub late_ops: u64,
    pub expired: u64,
}

/// A world's playback, read-only (spec §2.2 `SoundSnapshot`).
#[derive(Debug, Clone, PartialEq)]
pub struct SoundSnapshot {
    pub world: WorldId,
    /// The session's mix frame when it was taken.
    pub frame: u64,
    pub listener: ListenerState,
    pub environment: Option<String>,
    pub paused: bool,
    pub retiring: bool,
    pub counts: StateCounts,
    pub requests: Vec<RequestSnapshot>,
    /// This world's recent decisions, oldest first.
    pub events: Vec<DecisionEvent>,
    /// The session's recordings, of all its worlds.
    pub media: MediaStats,
    pub dsp: Vec<DspCoverage>,
    pub time: TimeSnapshot,
    /// Times the runaway guard reset this world's room.
    pub runaway_resets: u64,
    /// The world's peak output in the last span rendered.
    pub peak: f32,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A Wwise world lists its mixers and master, and the insert rows
    /// handed in (one per plug-in), including a bypassed one.
    #[test]
    fn wwise_coverage_lists_inserts() {
        let insert = DspCoverage { stage: "Convolution Reverb", status: CoverageStatus::Bypassed, note: "not registered" };
        let rows = dsp_coverage_with_inserts(false, true, vec![insert.clone()]);
        assert!(rows.iter().any(|r| r.stage == "master"));
        assert!(rows.iter().any(|r| r.stage == "propagation" && r.status == CoverageStatus::MeasuredApproximation));
        assert_eq!(rows.last(), Some(&insert));
        assert!(!dsp_coverage(true, false).iter().any(|r| r.stage == "master"));
    }

    #[test]
    fn the_log_is_bounded() {
        let mut log = EventLog::new(2);
        for frame in 0..5 {
            log.push(DecisionEvent { frame, world: WorldId::default(), request: None, decision: "test", reason: None });
        }
        assert_eq!(log.len(), 2);
        assert_eq!(log.dropped, 3);
        assert_eq!(log.iter().next().map(|e| e.frame), Some(3));
    }
}
