//! The Wwise event interpreter (`wwise-execution.md` W1–W6): what a posted
//! event does to the resident graph. It keeps every piece of middleware
//! state the game does not own (posts and their playing ids, delayed
//! actions, the voice registry, container histories, switches, states, game
//! parameters, Set-action overrides, limits, continuous containers and music
//! instances) and turns posts and controls into [`WwiseOutput`]s the
//! session executes on its voices. It never decides a game rule: which event
//! is posted, on which emitter, with which switches, is the sound world's.
//!
//! # What is ported, and from where
//!
//! - **Actions** (`0x1413D7F00`, `0x1413FBBD0`): in event order; each
//!   action's delay is converted to mix frames once (`rate / 1000` per
//!   millisecond, range included: `0x1413FC340`) and queued; its fade stays
//!   in milliseconds. The scope's low bit binds the posting emitter.
//! - **Stop reach** (`0x14141DE30`, `0x1413A97D0`): a voice matches when the
//!   target is its Sound, a node on the path that started it or an actor
//!   ancestor (or a bus on its output chain), on the posting emitter when
//!   the action is emitter-scoped. A Stop also cancels pending Play actions
//!   whose target is the stop target or under it (`0x1413DA9A0`); a later
//!   completion never resurrects one.
//! - **Containers** (`containers.rs`): random and sequence selection with
//!   history per container (global) or per container and emitter; a missing
//!   step-random child retries slot 0 once without a new draw (h4-sprint.md,
//!   measured on `0x1413F65E0`); switch packages by the emitter's value, then
//!   the global, then zero, the default package only when no package
//!   matched, an empty package being intentional silence (`0x1413FE4A0`);
//!   layers play every child (`0x141400B90`). A continuous container's
//!   next child follows its transition mode: after a delay, from the
//!   child's onset (trigger rate), or overlapping its end (crossfade, once
//!   the session reports the child's length: [`WwiseRuntime::voice_duration`]);
//!   a continuous switch change cancels the outgoing children's pending
//!   work. Cycles and expansion are capped and reported.
//! - **Limits** (`0x1413A4E80`, `0x1413A8C10`): the cap of the nearest
//!   node overriding its parent's (else the topmost), counted globally or
//!   per emitter; a lower-priority newcomer, or an equal one with
//!   kill-newest, is discarded; otherwise the lowest-priority, oldest
//!   incumbent is killed, or made virtual when the virtual behaviour allows.
//!   With virtual behavior on, continue-only incumbents are not candidates;
//!   kill-mode candidates retire and virtual ones relinquish the slot
//!   (`wwise-runtime.md` §6). A virtual voice returns from the beginning,
//!   from its elapsed time or where it left off, as its queue behavior says
//!   (virtual-banks.md "Return").
//! - **Controls** (controls.md): game parameters per emitter override the
//!   global value, an unset one takes its Init (`STMG`) default; a bus's
//!   RTPCs read the global value only; RTPC curves on the voice's nodes and
//!   buses add to volume, pitch and LPF; ramps retarget from the current
//!   value on the 21 ms control tick. State changes take the `STMG`
//!   transition time (a directed pair first, else the group default),
//!   interpolating gain in amplitude, on nodes and buses alike.
//! - **Positioning** (`wwise-runtime.md` §5): a voice's effective
//!   positioning is the nearest in its ancestry; a 3D voice takes its
//!   attenuation's dry, auxiliary, LPF and spread outputs at the emitter's
//!   distance ([`WwiseRuntime::voice_spatial`]); a 2D voice is neither
//!   attenuated nor panned.
//! - **Buses**: Set/Reset BusVolume, bus mutes, ducking (each bus's duck
//!   rows: target, depth, fade out and in, recovery), each target's effect
//!   bypass bits as BypassFx / ResetBypassFx and the bypass RTPCs leave
//!   them ([`WwiseRuntime::bypass_mask`], read by the bus insert stage).
//! - **Music** (music-runtime.md, stingers-automation.md): segments from
//!   their entry marker, tracks' clips with play-at, trims and source
//!   looping, subtrack selection, playlists in preorder with group and leaf
//!   loop counts and random groups' repeat avoidance and shuffle, music
//!   switches by their decision tree; transition rules chosen last to first
//!   with Any; a rule's bridge segment as two legs; the source's sync point
//!   by mode, a switch without one retried in the next window; source and
//!   destination fades; pre-entry pickups where the rule (or a stinger)
//!   permits; post-exit tails; stingers from Trigger actions against the
//!   playing segment's hierarchy with repeat suppression and one-window
//!   lookahead; clip automation on each music voice.
//!
//! What is approximated or refused is said in each post's
//! [`PostReport`]; nothing unsupported is replaced by "the first available
//! leaf".

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::fmt::Write as _;
use std::path::Path;
use std::sync::Arc;

use blam_sim::sound::sound_commands::{ExternalSourceBinding, SilenceReason};
use blam_sim::sound::sound_ids::{MediaId, OwnerId, RequestId, StableHasher};
use blam_sim::sound::sound_media::{MediaRef, MediaSource, ResourceStamp, WemLocation};
use blam_tags::audio::wwise::fnv::hash_name;
use blam_tags::game::GameId;
use blam_tags::audio::wwise::hirc_records::{
    Action, ActionException, ActionKind, ActionParams, BankSource, BelowThresholdBehavior, Codec, CurveShape, DecisionTarget, GraphPoint, HircObject, LoopCount, MusicPlaylistItem, MusicPlaylistType,
    MusicTrackType, OnSwitchMode, PlayMode, PluginType, PropId, RtpcParameter, ScopeSelection, SwitchGroupType, TransitionMode, ValueMeaning, VirtualQueueBehavior,
};

use blam_tags::audio::wwise::hirc_records::{AutomationKind, Duck, EntryType, MediaLocation, Meter, MusicFade, MusicSegment, SyncType, TransitionRule};

use super::containers::{Rand, RandomHistory, SequenceCursor, next_sequence, pick_eligible, pick_random};
use super::curves::{Transition, evaluate, scaled};
use super::dsp::{AttenuationOutputs, SLOT_SPREAD, amplitude_to_db, db_to_amplitude, envs_obstruction, envs_occlusion, evaluate_attenuation, max_radius, priority_at_distance};
use super::graph::{LimitRule, PositioningRule, WwiseGraph};
use crate::{BLOCK_FRAMES, MIX_RATE};

/// A voice the runtime started; unique within a runtime.
pub type VoiceKey = u64;

/// A Wwise sound's media: the recording it starts on and, for a counted
/// loop, the whole recording the last repeat plays out.
type SoundMedia = (Arc<MediaRef>, Option<Arc<MediaRef>>);

/// The runtime's limits and policies.
#[derive(Debug, Clone)]
pub struct WwiseConfig {
    /// The generator's seed (the native seed is not measured).
    pub seed: u32,
    /// How long a persistent post waits for its banks before it ends
    /// `TimedOut`, milliseconds (an editor policy, spec §7.2; no game
    /// counterpart: the game loads a level's banks before it plays, while
    /// the preview loads them from disk as it runs).
    pub bank_wait_ms: f32,
    /// How deep a Play's target resolution may go.
    pub max_depth: usize,
    /// How many leaves one Play may start.
    pub max_leaves: usize,
    /// Post reports kept.
    pub reports: usize,
}

impl Default for WwiseConfig {
    fn default() -> Self {
        WwiseConfig { seed: 1, bank_wait_ms: 30_000.0, max_depth: 32, max_leaves: 64, reports: 256 }
    }
}

/// A voice to start.
#[derive(Debug, Clone, PartialEq)]
pub struct VoiceStart {
    pub voice: VoiceKey,
    /// The post it belongs to.
    pub playing: RequestId,
    pub emitter: OwnerId,
    /// The Sound (or music track) node.
    pub node: u32,
    /// The media of every lap: for a looping Sound the loop body (the clip
    /// ends at its `smpl` loop end, `MediaSource::Wem` `looping`), else the
    /// whole recording.
    pub media: Arc<MediaRef>,
    /// A finite loop's last lap: the whole recording, played from the loop
    /// start to its end, so the outro after the last repeat is heard
    /// (marked-seeks.md #5; virtual-banks.md "On the final pass, reaching
    /// total length").
    pub outro: Option<Arc<MediaRef>>,
    /// Later laps restart at frame 0 rather than the loop start (a music
    /// clip repeating its whole source).
    pub loop_from_start: bool,
    /// The mix frame it starts at.
    pub at_frame: u64,
    /// Where in the source it starts, milliseconds (music trims).
    pub source_start_ms: f64,
    /// Stop after this many mix frames (a music clip's end).
    pub stop_after_frames: Option<u64>,
    pub loops: LoopCount,
    /// The Play action's fade-in.
    pub fade_in_ms: f32,
    pub fade_curve: CurveShape,
}

/// Where a virtual voice resumes when it becomes audible again (the queue
/// behavior, virtual-banks.md "Return" and mission-recovery.md "Virtual
/// return").
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VirtualReturn {
    /// Restart the source at frame 0 (without reposting or reselecting).
    Beginning,
    /// The playhead advanced while virtual; resume there. Native lands on
    /// the Vorbis seek-table anchor at or before it (frame 0 without a
    /// table); PCM is exact.
    Elapsed,
    /// Hold the position while virtual and pick up where it left off.
    Resume,
}

impl VirtualReturn {
    fn of(queue: VirtualQueueBehavior) -> Self {
        match queue {
            VirtualQueueBehavior::FromBeginning => VirtualReturn::Beginning,
            VirtualQueueBehavior::Resume => VirtualReturn::Resume,
            _ => VirtualReturn::Elapsed,
        }
    }
}

/// Where a voice sits in space as its bank positioning and attenuation say
/// ([`WwiseRuntime::voice_spatial`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoiceSpatialMix {
    /// 3D positioning (game- or user-defined); else 2D.
    pub three_d: bool,
    /// Panned by direction (3D with spatialization on).
    pub spatialized: bool,
    /// The attenuation's outputs at the distance (unity for 2D or no
    /// attenuation).
    pub attenuation: AttenuationOutputs,
    /// The room send: the game-defined auxiliary output times the
    /// emitter's registered send level, when the voice uses game-defined
    /// sends (0 otherwise).
    pub wet: f32,
    /// The attenuation object, for the trace.
    pub attenuation_id: Option<u32>,
    /// The obstruction LPF control (Wwise LPF units, 0–100), kept apart
    /// from `attenuation.lpf` (distance, cone and occlusion merged by
    /// maximum): the spatial stage `0x1413ED890` / `0x1413EAF40` writes a
    /// distinct obstruction LPF (acoustic-dsp.md §4). The two feed two LPF
    /// nodes in series (`halo4_tag_test` `0x1413EC8E0` → `0x1413D1EF0`, read
    /// 2026-12-16): the merged one filters the whole voice before its aux
    /// sends, this one the dry path after them (the session's `WwiseLpf`,
    /// `Voice::set_dry_lowpass_control`).
    pub obstruction_lpf: f32,
    /// The gain the game's speaker-volume-matrix callback puts on output
    /// speakers 3 and 4 of every input channel's 8-float output vector
    /// (H4 `0x14034C500`, H2AMP `0x1403496A0`; research wave 9, g0:44):
    /// `0.7 × (radio combo ? radio fade : 1)` once the emitter's aux sends
    /// were set (flag `0x400`), else 1. The vector is Wwise's fixed 8-slot
    /// layout with LFE last (`0x1413EAE00` writes an LFE input only to
    /// index 7). Indices 3 and 4 are the back pair: the order is `FL, FR,
    /// C, BL, BR, SL, SR, LFE` (the spatial stage `0x1413ED890` fills a
    /// non-spatial row from the output mask bit by bit, `0x10` → 3, `0x20`
    /// → 4, `0x200` → 5, `0x400` → 6, and the surround panner `0x1413DE3A0`
    /// pans its rear pair onto 3 and 4: `crate::mix::pan::wwise_speaker_gains`,
    /// read 2026-12-16). On a stereo output only indices 0 and 1 carry
    /// signal, so this gain is silent there; on quad, 5.1 and 7.1 the route
    /// scales the back pair by it (`crate::mix::pan::route_with`).
    pub rear_gain: f32,
    /// The positioning's center %, as a fraction `0..=1`: property `0x0D`
    /// (`PropId::CENTER_PERCENT`) of the node that owns the voice's
    /// positioning, or of its topmost ancestor when none overrides it,
    /// `0` when absent (H4 `0x1413A3530` walks to that node, `0x1413B9550`
    /// reads its property 13 with a default of 0 into the voice's `+448`;
    /// `0x1413ED890` multiplies it by 0.01 for the surround panner). The
    /// surround panner reads it ([`crate::mix::pan::PanInputs::center`]).
    pub center: f32,
}

/// The speaker-matrix callback's constant on output speakers 3 and 4
/// (H4 `dword_14222A87C`, H2AMP `dword_14222B91C`: 0.7).
pub const SPEAKER_REAR_SCALE: f32 = 0.7;

/// Send rows as one level per bus: rows naming the same bus add (two slots,
/// one mixer: h2amp-rooms.md); a row with bus 0 or a level that is not
/// positive and finite is dropped. First appearance order.
pub fn per_bus_levels(rows: &[(u32, f32)]) -> Vec<(u32, f32)> {
    let mut out: Vec<(u32, f32)> = Vec::new();
    for &(bus, level) in rows.iter().filter(|&&(bus, level)| bus != 0 && level.is_finite() && level > 0.0) {
        match out.iter_mut().find(|(b, _)| *b == bus) {
            Some((_, l)) => *l += level,
            None => out.push((bus, level)),
        }
    }
    out
}

/// The radio-combo emitter multiplier (`+48` of the game's emitter record,
/// set each update by H4 `0x14034A050` for emitters flagged `0x100`, i.e.
/// sounds whose `sound` tag flags hold `radio combo voice`): 1 below 30
/// world units of listener distance (`dword_14222A874`), falling linearly
/// to 0 at 40 (`dword_14222A878`), 0 beyond (research wave 9, g0:44). A
/// distance that is not finite counts as near.
pub fn radio_combo_fade(distance: f32) -> f32 {
    const NEAR: f32 = 30.0;
    const FAR: f32 = 40.0;
    if !distance.is_finite() || distance < NEAR {
        1.0
    } else if distance < FAR {
        1.0 - (distance - NEAR) / (FAR - NEAR)
    } else {
        0.0
    }
}

/// What the speaker-matrix callback reads from one emitter's game record
/// (H4 emitter record built by `0x140348690`; research wave 9, g0:44).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct EmitterCallbackState {
    /// Flag `0x2`, "player": set at creation and toggled by `0x14034B210`
    /// together with the `player_type` switch (`player` / `non_player`),
    /// so the runtime follows that switch ([`WwiseRuntime::set_switch`])
    /// unless set directly ([`WwiseRuntime::set_emitter_player`]).
    player: bool,
    /// Flag `0x40`: set by the obstruction/occlusion wrapper `0x14034B5C0`
    /// on its first call and never cleared in that cluster (sticky).
    obs_occ_set: bool,
    /// The emitter was given its own send rows (`0x400` for it alone).
    own_sends: bool,
    /// Flag `0x100`: the emitter plays a `radio combo voice` sound
    /// (`0x14034BEC0`, from `0x1400D0EC0` when the `sound` flags hold
    /// `0x10000`).
    radio_combo: bool,
}

/// Where a Seek goes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SeekTo {
    Ms(f32),
    /// A fraction of the source's duration.
    Fraction(f32),
}

/// What the session is asked to do.
#[derive(Debug, Clone, PartialEq)]
pub enum WwiseOutput {
    /// A registered event was accepted, before resolving actions or media.
    Posted { playing: RequestId },
    Start(VoiceStart),
    /// Fade a voice out along `curve` and retire it (0 ms: cut).
    Stop { voice: VoiceKey, fade_ms: f32, curve: CurveShape },
    /// Fade a voice out and hold its position.
    Pause { voice: VoiceKey, fade_ms: f32, curve: CurveShape },
    /// Fade a paused voice back in.
    Resume { voice: VoiceKey, fade_ms: f32, curve: CurveShape },
    /// Make a voice virtual or audible again; `mode` says where it
    /// resumes.
    Virtual { voice: VoiceKey, virtual_: bool, mode: VirtualReturn },
    /// Seek a voice; `snap`: to the recording's nearest cue after the
    /// target is folded through the loop (marked-seeks.md #4; the session
    /// holds the decoded clip's cues: `Clip::nearest_marker`).
    Seek { voice: VoiceKey, to: SeekTo, snap: bool },
    /// A post is over: exactly once per post.
    Ended { playing: RequestId, reason: SilenceReason },
}

/// A voice's mix controls now: volume dB, pitch cents, LPF (Wwise 0–100).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct VoiceMix {
    pub volume_db: f32,
    pub pitch_cents: f32,
    pub lpf: f32,
}

/// What became of one action.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActionOutcome {
    Executed,
    /// Queued for its delay.
    Scheduled { due_frame: u64 },
    /// A pending action a Stop or a playing-id stop removed.
    Cancelled,
    /// Its probability draw failed.
    Skipped,
    /// No loaded bank has the action.
    MissingAction,
    /// Its target (or part of it) is missing.
    MissingTarget,
    /// Ran, with a documented approximation.
    Approximated,
    /// Not executed: not implemented or its layout is unverified.
    Unsupported,
    /// The instance limit discarded what it would have started.
    Limited,
    /// Its media could not be resolved.
    Failed(SilenceReason),
}

/// One action's execution, for the trace (spec §10.3: event → action →
/// target → media per post).
#[derive(Debug, Clone, PartialEq)]
pub struct ActionReport {
    pub action_id: u32,
    pub kind: String,
    pub target: u32,
    pub outcome: ActionOutcome,
    pub detail: String,
}

/// One post's execution.
#[derive(Debug, Clone, PartialEq)]
pub struct PostReport {
    pub playing: RequestId,
    pub emitter: OwnerId,
    pub event_id: u32,
    pub event_name: String,
    pub frame: u64,
    pub actions: Vec<ActionReport>,
    /// Voices started, by node and media.
    pub voices: Vec<(VoiceKey, u32, MediaId)>,
    pub ended: Option<SilenceReason>,
}

/// Where the banks stand.
#[derive(Debug, Clone)]
enum Banks {
    /// No `LoadBanks` reached this world.
    Unrequested,
    /// The demanded banks are loading; `Some` once some of them are
    /// registered (a partial graph: [`WwiseRuntime::set_partial_graph`]).
    Loading(Option<Arc<WwiseGraph>>),
    Ready(Arc<WwiseGraph>),
    Failed { reason: SilenceReason, detail: String },
}

#[derive(Debug, Clone)]
struct Post {
    emitter: OwnerId,
    event_id: u32,
    waiting: bool,
    /// The frame a waiting post gives up at, and the reason.
    deadline: Option<(u64, SilenceReason)>,
    voices: BTreeSet<VoiceKey>,
    pending: u32,
    instances: u32,
    /// A voice of it ended on its own.
    natural: bool,
    /// A voice or delayed action of it was stopped by another post's Stop.
    cut: bool,
    /// Stopped by its playing id.
    stopped: bool,
    failure: Option<SilenceReason>,
    /// The external source descriptor the post supplied
    /// ([`WwiseRuntime::post_external`]; streaming.md #1).
    external: Option<ExternalSourceBinding>,
}

#[derive(Debug, Clone)]
enum PendingKind {
    Action { action: Box<Action>, bank: u32 },
    /// A continuous container's next child.
    Continue { instance: u64 },
    /// Start a booked music segment (its pre-entry first): due at its
    /// origin minus its lead.
    MusicStart { instance: u64, occurrence: u64 },
    /// Fade out (or cut) one segment occurrence's voices.
    MusicStop { instance: u64, occurrence: u64, fade_ms: f32, curve: CurveShape },
    /// A music instance with nothing booked after its last segment is done
    /// once that segment's post-exit has played.
    MusicEnd { instance: u64 },
}

#[derive(Debug, Clone)]
struct Pending {
    due: u64,
    seq: u64,
    playing: RequestId,
    emitter: OwnerId,
    kind: PendingKind,
}

#[derive(Debug, Clone)]
struct VoiceInfo {
    playing: RequestId,
    emitter: OwnerId,
    node: u32,
    /// The play path and the leaf's actor ancestry.
    lineage: Vec<u32>,
    bus_chain: Vec<u32>,
    limit: Option<LimitRule>,
    priority: f32,
    order: u64,
    base: VoiceMix,
    stopping: bool,
    paused: bool,
    virtual_: bool,
    instance: Option<u64>,
    /// A layer association: the crossfade parameter and the child's curve.
    layer: Option<(u32, Vec<GraphPoint>)>,
    positioning: PositioningRule,
    /// The music segment occurrence the voice belongs to, and its clip
    /// automation.
    music: Option<MusicVoice>,
    /// Why it is virtual: the instance limit or the volume threshold.
    virtual_by_threshold: bool,
    /// Its queue behavior when made virtual.
    virtual_mode: VirtualReturn,
    /// The mix frame it starts at (a crossfade or trigger-rate continuation
    /// is scheduled from its onset).
    start_frame: u64,
    /// Its continuous container already scheduled the next child over it
    /// (crossfade or trigger rate): its end neither continues nor finishes
    /// the container.
    handed_over: bool,
}

/// A music voice's segment occurrence and clip automation
/// (stingers-automation.md "Clip automation").
#[derive(Debug, Clone)]
struct MusicVoice {
    occurrence: u64,
    /// The clip's start on the mix clock (`playAt + beginTrim` from the
    /// segment's entry, possibly before it): the automation origin, kept
    /// when the media cursor wraps.
    clip_origin: i64,
    /// Lanes with their keys converted from seconds to frames.
    automation: Vec<(AutomationKind, Vec<GraphPoint>)>,
}

/// A continuous random/sequence container playing its children one after
/// another (`0x1413F8220`, `0x1413F68F0`).
#[derive(Debug, Clone)]
struct Continuous {
    playing: RequestId,
    emitter: OwnerId,
    container: u32,
    bank: u32,
    path: Vec<u32>,
    passes_left: Option<u32>,
    picks: usize,
    cursor: SequenceCursor,
    history: RandomHistory,
    stopped: bool,
    finished: bool,
    /// A scheduled crossfade's length and fade law: the next child fades in
    /// and the outgoing child fades out over it when the continuation runs.
    crossfade: Option<(f32, CurveShape)>,
}

/// A continuous switch container watching its group (`0x1413FE0B0`).
#[derive(Debug, Clone)]
struct SwitchWatch {
    playing: RequestId,
    emitter: OwnerId,
    container: u32,
    bank: u32,
    path: Vec<u32>,
    value: u32,
}

/// A music node being played.
#[derive(Debug, Clone)]
enum MusicNode {
    Segment { id: u32, done: bool },
    Playlist { id: u32, tree: PlaylistTree, stack: Vec<PlaylistFrame> },
    Switch { id: u32, bank: u32, child_id: Option<u32>, child: Option<Box<MusicNode>> },
}

/// One occurrence of a segment on the mix clock.
#[derive(Debug, Clone, Copy, PartialEq)]
struct SegmentPlay {
    occurrence: u64,
    segment: u32,
    bank: u32,
    /// The mix frame of its entry marker (the sync point it was booked at).
    origin: u64,
    /// Rounded exit minus rounded entry, frames.
    active: u64,
    /// Full duration minus the exit marker, frames.
    post_exit: u64,
    /// Where in the segment it entered, frames after its entry marker (a
    /// destination entering at a marker or at the same time).
    entry_offset: u64,
    /// Pre-entry pickups are played.
    pre_entry: bool,
    /// The destination fade-in its voices take.
    fade_in_ms: f32,
    fade_curve: CurveShape,
    /// A stinger child: not the instance's current segment.
    stinger: bool,
}

#[derive(Debug, Clone)]
struct MusicPlay {
    playing: RequestId,
    emitter: OwnerId,
    bank: u32,
    path: Vec<u32>,
    node: MusicNode,
    stopped: bool,
    finished: bool,
    /// The segment playing now.
    current: Option<SegmentPlay>,
    /// The segment booked after it.
    next: Option<SegmentPlay>,
    /// Stinger children booked but not started.
    stinger_plays: Vec<SegmentPlay>,
    /// Per trigger, the sync frame of its last stinger (repeat
    /// suppression, stingers-automation.md).
    stingers: HashMap<u32, u64>,
    /// The second leg of a bridged transition, waiting for the bridge
    /// segment (booked as `next`) to start.
    bridge: Option<BridgeLeg>,
    /// A switch released because the playing segment had no usable sync
    /// point: the attempts so far; retried as the next window starts.
    deferred_switch: Option<u32>,
}

/// The switch planner's attempt guard (`0x14138D330`: 64 windows).
const MUSIC_SWITCH_ATTEMPTS: u32 = 64;

/// The second leg of a transition through a rule's bridge segment
/// (music-runtime.md "Intermediate segment": `0x14138B850` expands a
/// non-null bridge into two legs; the second synchronizes to the bridge's
/// exit).
#[derive(Debug, Clone)]
struct BridgeLeg {
    /// The bridge segment's booked occurrence.
    occurrence: u64,
    /// The destination after the bridge.
    next: u32,
    /// The rule for the second leg: the bridge's fade-out and post-exit as
    /// the source side, the original rule's destination side.
    rule: TransitionRule,
    entry_offset: u64,
}

/// A music playlist as a tree (stored preorder, `child_count` immediate
/// children: `music-runtime.md` "Playlist cursor").
#[derive(Debug, Clone)]
struct PlaylistTree {
    items: Vec<MusicPlaylistItem>,
    children: Vec<Vec<usize>>,
    /// Per item, a random group's shuffle and repeat-avoidance history,
    /// kept across the group's passes and visits for the life of the
    /// playlist instance (`0x14138AFD0`, music-runtime.md "Playlist
    /// cursor").
    history: Vec<RandomHistory>,
}

#[derive(Debug, Clone, Copy)]
struct PlaylistFrame {
    item: usize,
    pass: u32,
    picked: usize,
    step: usize,
}

/// A Set action's offsets on one node or bus (per emitter, or global).
#[derive(Debug, Clone, Copy)]
struct Overrides {
    volume: Transition,
    pitch: Transition,
    lpf: Transition,
    mute: Transition,
    /// Set/Reset BusVolume on a bus.
    bus_volume: Transition,
}

impl Default for Overrides {
    fn default() -> Self {
        Overrides { volume: Transition::fixed(0.0), pitch: Transition::fixed(0.0), lpf: Transition::fixed(0.0), mute: Transition::fixed(0.0), bus_volume: Transition::fixed(0.0) }
    }
}

/// A state group moving from one state to another over control ticks
/// (controls.md "State transitions": `ceil(ms/21)` updates; the transition
/// disappears on its final update). A finished change stays as the group's
/// record: its gain ends at the fast conversions' round trip of the target
/// (`verify_controls.py`: −96.309258 for −96.3, −.023788 for 0), and that
/// is the value the next change starts from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StateChange {
    from: u32,
    to: u32,
    ticks: u32,
    elapsed: u32,
    /// `from` was itself reached through a transition, so its gain before
    /// the first tick is the converted one, not the authored dB.
    from_converted: bool,
}

impl StateChange {
    fn t(&self) -> f32 {
        if self.ticks == 0 || self.elapsed >= self.ticks { 1.0 } else { self.elapsed as f32 / self.ticks as f32 }
    }
}

/// One duck row's current depth (an amplitude factor, 1 = none) and its
/// recovery hold (meter-ducking.md §3).
#[derive(Debug, Clone, Copy)]
struct DuckState {
    depth: Transition,
    /// Control ticks left before a silent source lets the target recover
    /// (the bus's recovery time; the ramp is frozen meanwhile).
    hold: u32,
    /// The source bus had an active voice on the last tick.
    active: bool,
}

/// What a Play resolves to.
#[derive(Debug, Clone)]
enum Playable {
    Leaf { sound: u32, bank: u32, path: Vec<u32>, layer: Option<(u32, Vec<GraphPoint>)> },
    Continuous { container: u32, bank: u32, path: Vec<u32> },
    Watch { container: u32, bank: u32, path: Vec<u32>, value: u32 },
    Music { node: u32, bank: u32, path: Vec<u32> },
}

/// See the module documentation.
#[derive(Debug)]
pub struct WwiseRuntime {
    config: WwiseConfig,
    banks: Banks,
    rng: Rand,
    posts: BTreeMap<RequestId, Post>,
    pending: Vec<Pending>,
    seq: u64,
    voices: BTreeMap<VoiceKey, VoiceInfo>,
    next_voice: VoiceKey,
    voice_order: u64,
    switches: HashMap<(OwnerId, u32), u32>,
    global_switches: HashMap<u32, u32>,
    states: HashMap<u32, u32>,
    params_global: HashMap<u32, Transition>,
    params_object: HashMap<(OwnerId, u32), Transition>,
    overrides: HashMap<(u32, Option<OwnerId>), Overrides>,
    histories: HashMap<(u32, Option<OwnerId>), RandomHistory>,
    cursors: HashMap<(u32, Option<OwnerId>), SequenceCursor>,
    track_steps: HashMap<(u32, Option<OwnerId>), u32>,
    continuous: BTreeMap<u64, Continuous>,
    watches: BTreeMap<u64, SwitchWatch>,
    music: BTreeMap<u64, MusicPlay>,
    next_instance: u64,
    reports: VecDeque<PostReport>,
    /// The post whose actions are running: it is not ended under them.
    executing: Option<RequestId>,
    /// The mix frame of the latest post, delayed work or control tick.
    clock: u64,
    /// State groups in transition.
    state_changes: HashMap<u32, StateChange>,
    /// Each emitter's distance from the listener, world units (the session
    /// supplies it every block).
    distances: HashMap<OwnerId, f32>,
    /// Each emitter's obstruction and occlusion controls (`0..=1`), as the
    /// game hands them to `SetObjectObstructionAndOcclusion`; absent is
    /// `(0, 0)`.
    obstruction: HashMap<OwnerId, (f32, f32)>,
    /// Game-defined auxiliary sends `(aux bus, level)`: `None` keys the
    /// shared list the aux prep last published (H4 `0x14034D1D0`, H2AMP
    /// `0x14034A380`); `Some(emitter)` the rows registered on that emitter
    /// (`SetGameObjectAuxSendValues`), which the emitter refresh rewrites
    /// only while the emitter's play count is above 0 (H2AMP `0x1403473ba`;
    /// h2amp-relic-emitter-refresh.md), so a dormant emitter keeps its last
    /// rows. An emitter's entry may be empty (registered dry).
    aux_sends: HashMap<Option<OwnerId>, Vec<(u32, f32)>>,
    /// The speaker-matrix callback's per-emitter flags (g0:44).
    emitter_state: HashMap<OwnerId, EmitterCallbackState>,
    /// The shared send list was published at least once: the game's update
    /// sets `0x400` on every live emitter right after
    /// `SetGameObjectAuxSendValues` (`0x14034A050`), even with a count of 0.
    aux_published: bool,
    /// `g_player_wet_scalar` (H4 `0x14223EE24`): the aux prep's largest
    /// player wet, else 1 (`0x14034D1D0`); only the callback reads it.
    player_wet_scalar: f32,
    /// The title is H2AMP: its callback also scales the user-defined aux
    /// send (`0x1403496A0` multiplies slot 14 as well as slot 13).
    h2amp: bool,
    /// Duck rows by `(source bus, row)`.
    ducks: HashMap<(u32, usize), DuckState>,
    /// BypassFx state by target: the slot mask.
    bypass: HashMap<u32, u8>,
    /// Middleware notices (unknown state groups, approximations without a
    /// post): newest last.
    notices: VecDeque<String>,
    /// The graph's master bus ([`WwiseGraph::master_bus`]), taken out of
    /// every voice's mix and applied by the session's master stage
    /// ([`Self::master_volume_db`]).
    master_bus: Option<u32>,
    /// A graph [`Self::unload_banks`] retired while voices still played
    /// from it: their mixes keep reading it until they end or a
    /// replacement graph arrives; no lookup (post, Play) sees it.
    retiring: Option<Arc<WwiseGraph>>,
}

impl Default for WwiseRuntime {
    fn default() -> Self {
        Self::new(WwiseConfig::default())
    }
}

/// Milliseconds to the nearest mix frame (`0x1414109C0`, music timing).
fn ms_frames(ms: f64) -> u64 {
    if ms.is_finite() && ms > 0.0 { (ms * f64::from(MIX_RATE) / 1000.0).round() as u64 } else { 0 }
}

fn kind_label(kind: ActionKind) -> String {
    format!("{kind:?}")
}

impl WwiseRuntime {
    pub fn new(config: WwiseConfig) -> Self {
        let rng = Rand::seeded(config.seed);
        WwiseRuntime {
            config,
            banks: Banks::Unrequested,
            rng,
            posts: BTreeMap::new(),
            pending: Vec::new(),
            seq: 0,
            voices: BTreeMap::new(),
            next_voice: 1,
            voice_order: 0,
            switches: HashMap::new(),
            global_switches: HashMap::new(),
            states: HashMap::new(),
            params_global: HashMap::new(),
            params_object: HashMap::new(),
            overrides: HashMap::new(),
            histories: HashMap::new(),
            cursors: HashMap::new(),
            track_steps: HashMap::new(),
            continuous: BTreeMap::new(),
            watches: BTreeMap::new(),
            music: BTreeMap::new(),
            next_instance: 1,
            reports: VecDeque::new(),
            executing: None,
            clock: 0,
            state_changes: HashMap::new(),
            distances: HashMap::new(),
            obstruction: HashMap::new(),
            aux_sends: HashMap::new(),
            emitter_state: HashMap::new(),
            aux_published: false,
            player_wet_scalar: 1.0,
            h2amp: false,
            ducks: HashMap::new(),
            bypass: HashMap::new(),
            notices: VecDeque::new(),
            master_bus: None,
            retiring: None,
        }
    }

    pub fn config(&self) -> &WwiseConfig {
        &self.config
    }

    /// The loaded graph, if any: the complete one, or the banks of a
    /// demand registered so far while the rest load
    /// ([`Self::set_partial_graph`]).
    pub fn graph(&self) -> Option<&Arc<WwiseGraph>> {
        match &self.banks {
            Banks::Ready(g) | Banks::Loading(Some(g)) => Some(g),
            _ => None,
        }
    }

    /// Whether the whole demanded bank set is in ([`Self::set_graph`]),
    /// not only some of its banks.
    pub fn banks_complete(&self) -> bool {
        matches!(self.banks, Banks::Ready(_))
    }

    /// The graph live voices are mixed against: the loaded one, else one
    /// retiring under them ([`Self::unload_banks`]).
    fn mix_graph(&self) -> Option<&Arc<WwiseGraph>> {
        self.graph().or(self.retiring.as_ref())
    }

    /// The banks retire (a language or package change: retirement.md #1
    /// "A retiring bank leaves new lookups first; existing voices keep its
    /// bytes until they release"; streaming.md #5 "Hold bank generation
    /// alive until reads, voices, callbacks release"): from now new posts
    /// wait for the replacement ([`Self::banks_loading`] semantics, their
    /// bank wait budget running) and delayed Plays find no graph, while
    /// voices already playing keep their mixes against the retiring graph
    /// until the last of them ends or [`Self::set_graph`] brings the
    /// replacement (which then serves them by id). Their media is their
    /// own (`Arc<MediaRef>`, decoded clips): nothing is cut. The session
    /// calls this before loading the new `(packages, language)`.
    pub fn unload_banks(&mut self) {
        if let Banks::Ready(old) | Banks::Loading(Some(old)) = std::mem::replace(&mut self.banks, Banks::Loading(None))
            && !self.voices.is_empty()
        {
            self.retiring = Some(old);
        }
    }

    /// Whether a `LoadBanks` reached this runtime.
    pub fn banks_requested(&self) -> bool {
        !matches!(self.banks, Banks::Unrequested)
    }

    /// Posts still live.
    pub fn live_posts(&self) -> usize {
        self.posts.len()
    }

    /// Whether `playing` is a live post.
    pub fn is_post(&self, playing: RequestId) -> bool {
        self.posts.contains_key(&playing)
    }

    /// Voices live.
    pub fn live_voices(&self) -> usize {
        self.voices.len()
    }

    /// Recent post reports, oldest first.
    pub fn reports(&self) -> impl Iterator<Item = &PostReport> {
        self.reports.iter()
    }

    /// Posts waiting for their banks.
    pub fn waiting_posts(&self) -> usize {
        self.posts.values().filter(|p| p.waiting).count()
    }

    fn report_mut(&mut self, playing: RequestId) -> Option<&mut PostReport> {
        self.reports.iter_mut().rev().find(|r| r.playing == playing)
    }

    fn note(&mut self, playing: RequestId, report: ActionReport) {
        if let Some(r) = self.report_mut(playing) {
            r.actions.push(report);
        }
    }

    // ---- Banks --------------------------------------------------------

    /// The banks are loading: ordinary posts wait. Banks already registered from
    /// this load ([`Self::set_partial_graph`]) stay usable.
    pub fn banks_loading(&mut self) {
        if !matches!(self.banks, Banks::Ready(_) | Banks::Loading(_)) {
            self.banks = Banks::Loading(None);
        }
    }

    /// Some of the demanded banks are registered (readiness per bank,
    /// h2amp-ready.md #1, h2amp-registration.md #1): the loader publishes
    /// the graph of the banks done so far, Init first, while the rest load.
    /// A waiting post runs now when its event is indexed and every action
    /// it names resolves in the banks registered ([`Self::post_ready`]); the
    /// others keep waiting for the next bank or the whole set
    /// ([`Self::set_graph`]). An event a partial graph does not index is
    /// not a miss: its bank may still be loading (h2amp-mount.md #6: an
    /// empty index is not evidence the event is absent).
    ///
    /// Lookup is not readiness (h2amp-ready.md: the event was visible while
    /// the game's bank row still said 26): here a bank enters the graph
    /// only once wholly registered, so an indexed event's own bank is ready.
    ///
    /// Ignored once the set is complete, and while a retired graph still
    /// serves playing voices (a replacement is applied whole, so old voices
    /// never look their nodes up in a half-loaded set).
    pub fn set_partial_graph(&mut self, graph: Arc<WwiseGraph>, now: u64, out: &mut Vec<WwiseOutput>) {
        if matches!(self.banks, Banks::Ready(_)) || self.retiring.is_some() {
            return;
        }
        if let Banks::Loading(Some(current)) = &self.banks
            && Arc::ptr_eq(current, &graph)
        {
            return;
        }
        self.master_bus = graph.master_bus();
        let ready: Vec<RequestId> = self.posts.iter().filter(|(_, p)| p.waiting && Self::post_ready(&graph, p.event_id)).map(|(&k, _)| k).collect();
        self.banks = Banks::Loading(Some(graph));
        for playing in ready {
            if let Some(p) = self.posts.get_mut(&playing) {
                p.waiting = false;
                p.deadline = None;
            }
            self.execute_event(playing, now, out);
        }
    }

    /// Whether `event_id` can run on `graph` now: the event is indexed and
    /// each of its actions, and each action's target (a node or a bus),
    /// is in a registered bank. Deeper children (a container's) are looked
    /// up when the action runs, as for a complete graph.
    fn post_ready(graph: &WwiseGraph, event_id: u32) -> bool {
        let Some((bank, event)) = graph.event(event_id) else { return false };
        event.action_ids.iter().all(|&id| {
            graph.find(id, Some(bank), HircObject::as_action).is_some_and(|(_, action)| action.target_id == 0 || !graph.copies(action.target_id).is_empty())
        })
    }

    /// The banks are in: waiting posts run now, in post order.
    pub fn set_graph(&mut self, graph: Arc<WwiseGraph>, now: u64, out: &mut Vec<WwiseOutput>) {
        self.retiring = None;
        self.master_bus = graph.master_bus();
        self.banks = Banks::Ready(graph);
        let waiting: Vec<RequestId> = self.posts.iter().filter(|(_, p)| p.waiting).map(|(&k, _)| k).collect();
        for playing in waiting {
            if let Some(p) = self.posts.get_mut(&playing) {
                p.waiting = false;
                p.deadline = None;
            }
            self.execute_event(playing, now, out);
        }
    }

    /// The banks could not be loaded: waiting posts end with `reason`, and
    /// so will later posts until a retry.
    pub fn bank_failed(&mut self, reason: SilenceReason, detail: &str, out: &mut Vec<WwiseOutput>) {
        // Voices started on banks registered before the failure keep their
        // graph until they end.
        if let Banks::Loading(Some(partial)) = std::mem::replace(&mut self.banks, Banks::Failed { reason, detail: detail.to_owned() })
            && !self.voices.is_empty()
            && self.retiring.is_none()
        {
            self.retiring = Some(partial);
        }
        let waiting: Vec<RequestId> = self.posts.iter().filter(|(_, p)| p.waiting).map(|(&k, _)| k).collect();
        for playing in waiting {
            self.note(playing, ActionReport { action_id: 0, kind: "post".into(), target: 0, outcome: ActionOutcome::Failed(reason), detail: detail.to_owned() });
            self.end_post(playing, reason, out);
        }
    }

    /// End waiting posts whose deadline passed (`Expired` for a one-shot,
    /// `TimedOut` for a persistent post).
    pub fn expire_waiting(&mut self, now: u64, out: &mut Vec<WwiseOutput>) {
        let due: Vec<(RequestId, SilenceReason)> = self.posts.iter().filter_map(|(&k, p)| p.deadline.filter(|(frame, _)| p.waiting && *frame <= now).map(|(_, r)| (k, r))).collect();
        for (playing, reason) in due {
            self.expire_waiting_post(playing, reason, out);
        }
    }

    /// End a post still waiting for registration, never an accepted post
    /// whose actions or media have yet to produce audio.
    pub(crate) fn expire_waiting_post(&mut self, playing: RequestId, reason: SilenceReason, out: &mut Vec<WwiseOutput>) {
        if self.posts.get(&playing).is_some_and(|post| post.waiting) {
            self.note(
                playing,
                ActionReport {
                    action_id: 0,
                    kind: "post".into(),
                    target: 0,
                    outcome: ActionOutcome::Failed(reason),
                    detail: "the banks were not loaded in time".into(),
                },
            );
            self.end_post(playing, reason, out);
        }
    }

    // ---- Posting ------------------------------------------------------

    /// Post `event_id` on `emitter` as `playing` at mix frame `now`.
    /// `lateness_frames` is how long a post may wait for its banks before it
    /// ends (`None`: the persistent budget, [`WwiseConfig::bank_wait_ms`]).
    #[allow(clippy::too_many_arguments)]
    pub fn post(&mut self, playing: RequestId, emitter: OwnerId, event_id: u32, event_name: &str, lateness_frames: Option<u64>, now: u64, out: &mut Vec<WwiseOutput>) {
        self.post_external(playing, emitter, event_id, event_name, None, lateness_frames, now, out);
    }

    /// [`Self::post`] with the external source descriptor the game supplies
    /// with an external voice post (streaming.md #1: `PostEvent`'s sixth
    /// and seventh arguments, one row `[cookie, codec, path, memory,
    /// length, file id]`; the H4 wrapper `0x14034A990` / H2AMP
    /// `0x140347B40` passes cookie `external_voice`, codec 4 and the
    /// variant's file id). Every external Sound the post starts binds to it
    /// ([`Self::external_media`]); an ordinary post passes `None`.
    ///
    /// The external wrapper posts directly. H4 `0x141391B10` and H2AMP
    /// `0x14138F1C0` check the registry (`0x141390A90` / `0x14138E140`), report monitor
    /// code 45 on a miss, and return before queuing a command. They do
    /// not wait for a bank to register the event or its Play targets.
    #[allow(clippy::too_many_arguments)]
    pub fn post_external(&mut self, playing: RequestId, emitter: OwnerId, event_id: u32, event_name: &str, external: Option<ExternalSourceBinding>, lateness_frames: Option<u64>, now: u64, out: &mut Vec<WwiseOutput>) {
        if self.posts.contains_key(&playing) {
            return;
        }
        self.clock = self.clock.max(now);
        if self.reports.len() >= self.config.reports.max(1) {
            self.reports.pop_front();
        }
        self.reports.push_back(PostReport { playing, emitter, event_id, event_name: event_name.to_owned(), frame: now, actions: Vec::new(), voices: Vec::new(), ended: None });
        let deadline = match lateness_frames {
            Some(frames) => (now.saturating_add(frames), SilenceReason::Expired),
            None => (now.saturating_add(ms_frames(f64::from(self.config.bank_wait_ms))), SilenceReason::TimedOut),
        };
        let direct = external.is_some();
        self.posts.insert(playing, Post { emitter, event_id, waiting: false, deadline: None, voices: BTreeSet::new(), pending: 0, instances: 0, natural: false, cut: false, stopped: false, failure: None, external });
        let refusal = match &self.banks {
            Banks::Loading(partial) if direct && !partial.as_ref().is_some_and(|g| self.retiring.is_none() && g.event(event_id).is_some()) => {
                Some((SilenceReason::UnknownEvent, format!("external voice event {event_id} is not registered at post time")))
            }
            Banks::Ready(_) | Banks::Loading(_) => None,
            Banks::Unrequested => Some((SilenceReason::BankUnavailable, "no LoadBanks reached this world".to_owned())),
            Banks::Failed { reason, detail } => Some((*reason, detail.clone())),
        };
        if let Some((reason, detail)) = refusal {
            self.note(playing, ActionReport { action_id: 0, kind: "post".into(), target: 0, outcome: ActionOutcome::Failed(reason), detail });
            self.end_post(playing, reason, out);
        } else if let Banks::Loading(partial) = &self.banks
            && !direct
            && !partial.as_ref().is_some_and(|g| self.retiring.is_none() && Self::post_ready(g, event_id))
        {
            // Its banks are not registered yet: it waits.
            if let Some(p) = self.posts.get_mut(&playing) {
                p.waiting = true;
                p.deadline = Some(deadline);
            }
        } else {
            self.execute_event(playing, now, out);
        }
    }

    /// Run an event's actions in order: immediate ones now, delayed ones
    /// queued.
    fn execute_event(&mut self, playing: RequestId, now: u64, out: &mut Vec<WwiseOutput>) {
        let Some(graph) = self.graph().cloned() else { return };
        let Some(post) = self.posts.get(&playing) else { return };
        let (event_id, emitter) = (post.event_id, post.emitter);
        let Some((event_bank, event)) = graph.event(event_id) else {
            // h2amp-mount.md #6: an event the loaded banks do not index is
            // not proof it is absent when a demanded bank failed to load.
            if let Some(missing) = graph.missing_banks() {
                self.note(playing, ActionReport { action_id: 0, kind: "event".into(), target: event_id, outcome: ActionOutcome::Failed(SilenceReason::BankUnavailable), detail: format!("event {event_id} is in no loaded bank; demanded banks are missing: {missing}") });
                self.end_post(playing, SilenceReason::BankUnavailable, out);
                return;
            }
            let detail = if graph.refused.is_empty() {
                format!("event {event_id} is in no loaded bank")
            } else {
                format!("event {event_id} is in no loaded bank ({} banks refused for their version)", graph.refused.len())
            };
            self.note(playing, ActionReport { action_id: 0, kind: "event".into(), target: event_id, outcome: ActionOutcome::MissingTarget, detail });
            self.end_post(playing, SilenceReason::UnknownEvent, out);
            return;
        };
        // The native caller gets a playing ID once the registered event
        // queues (H4 0x141391B10 → 0x141390A90). The delayed-start update
        // tests that ID, not the outcome of the event's actions or media.
        out.push(WwiseOutput::Posted { playing });
        if event.action_ids.is_empty() {
            self.note(playing, ActionReport { action_id: 0, kind: "event".into(), target: event_id, outcome: ActionOutcome::Executed, detail: "no actions".into() });
            if let Some(p) = self.posts.get_mut(&playing) {
                p.failure = Some(SilenceReason::EmptyEvent);
            }
            self.check_post(playing, out);
            return;
        }
        let outer = self.executing.replace(playing);
        for &action_id in &event.action_ids {
            if !self.posts.contains_key(&playing) {
                break;
            }
            let Some((bank, action)) = graph.find(action_id, Some(event_bank), HircObject::as_action) else {
                // Keep the chain: the event names it, no bank has it.
                self.note(playing, ActionReport { action_id, kind: "?".into(), target: 0, outcome: ActionOutcome::MissingAction, detail: format!("action {action_id} is in no loaded bank") });
                continue;
            };
            // The loader converts the delay and both range endpoints to
            // frames, then draws on the frames (`0x1413FC340`,
            // `0x1413A75F0`; wwise-runtime.md §2).
            let (low, high) = action.delay_range_ms();
            let per_ms = i64::from(MIX_RATE / 1000);
            let drawn = self.rng.range_i(low.saturating_mul(per_ms as i32), high.saturating_mul(per_ms as i32));
            let delay_frames_signed = i64::from(action.delay_ms()) * per_ms + i64::from(drawn);
            let delay = u64::try_from(delay_frames_signed).unwrap_or(0);
            let delay_ms = delay_frames_signed / per_ms.max(1);
            if delay > 0 {
                let due = now.saturating_add(delay);
                self.seq += 1;
                self.pending.push(Pending { due, seq: self.seq, playing, emitter, kind: PendingKind::Action { action: Box::new(action.clone()), bank } });
                if let Some(p) = self.posts.get_mut(&playing) {
                    p.pending += 1;
                }
                self.note(playing, ActionReport { action_id, kind: kind_label(action.kind()), target: action.target_id, outcome: ActionOutcome::Scheduled { due_frame: due }, detail: format!("{delay_ms} ms delay") });
            } else {
                let action = action.clone();
                self.execute_action(playing, emitter, &action, bank, now, out);
            }
        }
        self.executing = outer;
        self.check_post(playing, out);
    }

    /// Execute one action now.
    #[allow(clippy::too_many_arguments)]
    fn execute_action(&mut self, playing: RequestId, emitter: OwnerId, action: &Action, bank: u32, now: u64, out: &mut Vec<WwiseOutput>) {
        let kind = action.kind();
        let mut report = ActionReport { action_id: action.id, kind: kind_label(kind), target: action.target_id, outcome: ActionOutcome::Executed, detail: String::new() };
        if let Some(p) = action.probability()
            && p < 100.0
            && (self.rng.draw() % 100) as f32 >= p
        {
            report.outcome = ActionOutcome::Skipped;
            report.detail = format!("probability {p}%");
            self.note(playing, report);
            return;
        }
        if matches!(action.params, ActionParams::Unparsed(_)) {
            report.outcome = ActionOutcome::Unsupported;
            report.detail = "the action's layout is not verified on v88 banks".into();
            self.note(playing, report);
            return;
        }
        let (low, high) = action.transition_range_ms();
        let fade_ms = (action.transition_ms().saturating_add(self.rng.range_i(low, high))).max(0) as f32;
        let curve = action.fade_curve().unwrap_or(CurveShape::Linear);
        let scope = action.scope();
        let scoped = scope.game_object().then_some(emitter);
        match kind {
            ActionKind::Play | ActionKind::PlayAndContinue => {
                let prefer = match action.params {
                    ActionParams::Play { bank_id, .. } if bank_id != 0 => bank_id,
                    _ => bank,
                };
                if kind == ActionKind::PlayAndContinue {
                    report.detail.push_str("PlayAndContinue played as Play; ");
                    report.outcome = ActionOutcome::Approximated;
                }
                self.play(playing, emitter, action.target_id, prefer, fade_ms, curve, now, &mut report, out);
            }
            ActionKind::Stop | ActionKind::Pause | ActionKind::Resume => {
                let selection = scope.selection();
                let n = self.control_voices(kind, selection, action.target_id, action.target_is_bus, action.exceptions(), scoped, fade_ms, curve, now, out);
                report.detail = format!("{n} voices, {fade_ms} ms {curve:?}");
                if kind == ActionKind::Pause && matches!(action.params, ActionParams::Pause { include_pending_resume: true, .. }) {
                    report.detail.push_str("; pending resumes are not tracked");
                    report.outcome = ActionOutcome::Approximated;
                }
            }
            ActionKind::StopEvent | ActionKind::PauseEvent | ActionKind::ResumeEvent => {
                let targets: Vec<RequestId> = self.posts.iter().filter(|(k, p)| **k != playing && p.event_id == action.target_id && scoped.is_none_or(|e| p.emitter == e)).map(|(&k, _)| k).collect();
                for t in &targets {
                    match kind {
                        ActionKind::StopEvent => self.stop_playing(*t, fade_ms, now, out),
                        _ => {
                            let keys: Vec<VoiceKey> = self.posts.get(t).map(|p| p.voices.iter().copied().collect()).unwrap_or_default();
                            for v in keys {
                                self.pause_voice(v, kind == ActionKind::PauseEvent, fade_ms, curve, out);
                            }
                        }
                    }
                }
                report.detail = format!("{} posts of event {}", targets.len(), action.target_id);
            }
            ActionKind::Mute | ActionKind::Unmute => {
                let key = (action.target_id, scoped);
                let o = self.overrides.entry(key).or_default();
                o.mute.retarget(if kind == ActionKind::Mute { -96.0 } else { 0.0 }, fade_ms, curve);
            }
            ActionKind::SetVolume
            | ActionKind::ResetVolume
            | ActionKind::SetPitch
            | ActionKind::ResetPitch
            | ActionKind::SetLpf
            | ActionKind::ResetLpf
            | ActionKind::SetBusVolume
            | ActionKind::ResetBusVolume => {
                let reset = matches!(kind, ActionKind::ResetVolume | ActionKind::ResetPitch | ActionKind::ResetLpf | ActionKind::ResetBusVolume);
                let value = match &action.params {
                    ActionParams::SetValue { base, min, max, value_meaning, .. } => {
                        if *value_meaning == ValueMeaning::Independent {
                            report.detail.push_str("an independent value is applied as an offset; ");
                            report.outcome = ActionOutcome::Approximated;
                        }
                        base + self.rng.range_f(*min, *max)
                    }
                    _ => 0.0,
                };
                let target = if reset { 0.0 } else { value };
                let key = (action.target_id, scoped);
                let o = self.overrides.entry(key).or_default();
                let t = match kind {
                    ActionKind::SetVolume | ActionKind::ResetVolume => &mut o.volume,
                    ActionKind::SetPitch | ActionKind::ResetPitch => &mut o.pitch,
                    ActionKind::SetBusVolume | ActionKind::ResetBusVolume => &mut o.bus_volume,
                    _ => &mut o.lpf,
                };
                t.retarget(target, fade_ms, curve);
                let _ = write!(report.detail, "{target} over {fade_ms} ms");
            }
            ActionKind::SetState => {
                if let ActionParams::SetState { group_id, state_id } = action.params {
                    let ms = self.set_state(group_id, state_id, now, out);
                    report.detail = format!("group {group_id} = {state_id} over {ms} ms");
                }
            }
            ActionKind::SetSwitch => {
                if let ActionParams::SetSwitch { group_id, switch_id } = action.params {
                    self.set_switch(scoped, group_id, switch_id, now, out);
                    report.detail = format!("group {group_id} = {switch_id}");
                }
            }
            ActionKind::SetGameParameter | ActionKind::ResetGameParameter => {
                let parameter = action.target_id;
                if kind == ActionKind::ResetGameParameter {
                    match scoped {
                        Some(e) => {
                            self.params_object.remove(&(e, parameter));
                        }
                        None => {
                            self.params_global.remove(&parameter);
                        }
                    }
                    report.detail = match self.parameter_default(parameter) {
                        Some(d) => format!("reset to its Init default {d}"),
                        None => {
                            report.outcome = ActionOutcome::Approximated;
                            "reset to unset (no Init default is loaded)".into()
                        }
                    };
                } else if let ActionParams::SetValue { base, min, max, value_meaning, .. } = action.params {
                    let delta = self.rng.range_f(min, max);
                    let current = self.parameter(parameter, scoped);
                    let value = if value_meaning == ValueMeaning::Offset { current.unwrap_or(0.0) + base + delta } else { base + delta };
                    self.set_game_parameter(scoped, parameter, value, fade_ms);
                    report.detail = format!("{parameter} = {value} over {fade_ms} ms");
                }
            }
            ActionKind::Seek => {
                if let ActionParams::Seek { relative_to_duration, base, min, max, snap_to_nearest_marker, .. } = action.params {
                    let value = base + self.rng.range_f(min, max);
                    let to = if relative_to_duration { SeekTo::Fraction(value) } else { SeekTo::Ms(value) };
                    let keys = self.matching(scope.selection(), action.target_id, action.target_is_bus, action.exceptions(), scoped);
                    for v in &keys {
                        out.push(WwiseOutput::Seek { voice: *v, to, snap: snap_to_nearest_marker });
                    }
                    report.detail = format!("{} voices to {to:?}", keys.len());
                    if snap_to_nearest_marker {
                        report.detail.push_str("; snapped to the nearest cue");
                    }
                }
            }
            ActionKind::Trigger => {
                // stingers-automation.md "Delivery": the trigger goes to
                // every music registration, on the posting emitter when
                // the action is emitter-scoped.
                let (n, notes) = self.trigger(action.target_id, scoped, now, out);
                report.detail = format!("trigger {}: {n} stingers booked", action.target_id);
                if !notes.is_empty() {
                    report.detail.push_str("; ");
                    report.detail.push_str(&notes.join("; "));
                }
            }
            ActionKind::BypassFx | ActionKind::ResetBypassFx => {
                // surround.md "Event and bypass routes" (`0x141418530` read,
                // `0x1414180E0` execute, `0x14140CF50` masked writer): the
                // action carries a boolean and a bit mask and changes only
                // the masked bits; Reset restores the masked bits from the
                // stored bank default. Measured on bus `4220180592`
                // (default `0x06`): clear `0x04` → `0x02` (flanger on), set
                // `0x04` → `0x06`, reset `0xff` then set `0x04` → `0x06`.
                let (bypass, mask) = match action.params {
                    ActionParams::BypassFx { bypass, target_mask, .. } => (bypass, target_mask),
                    _ => (false, 0),
                };
                let target = action.target_id;
                let default = self.graph().map_or(0, |g| g.default_bypass(target));
                let current = self.bypass.get(&target).copied().unwrap_or(default);
                let next = if kind == ActionKind::ResetBypassFx {
                    (current & !mask) | (default & mask)
                } else if bypass {
                    current | mask
                } else {
                    current & !mask
                };
                if next == default {
                    self.bypass.remove(&target);
                } else {
                    self.bypass.insert(target, next);
                }
                let is_bus = self.graph().is_some_and(|g| g.bus(target).is_some());
                report.detail = format!("target {target} bypass {current:#04x} → {next:#04x} (mask {mask:#04x})");
                if !is_bus {
                    // Only bus inserts have a stage to read the mask.
                    report.outcome = ActionOutcome::Approximated;
                    report.detail.push_str("; node inserts are not executed");
                }
            }
            other => {
                report.outcome = ActionOutcome::Unsupported;
                report.detail = format!("{other:?} is not executed");
            }
        }
        self.note(playing, report);
    }

    // ---- Play -----------------------------------------------------------

    /// Resolve `target` and start what it plays.
    #[allow(clippy::too_many_arguments)]
    fn play(&mut self, playing: RequestId, emitter: OwnerId, target: u32, prefer: u32, fade_ms: f32, curve: CurveShape, now: u64, report: &mut ActionReport, out: &mut Vec<WwiseOutput>) {
        let Some(graph) = self.graph().cloned() else { return };
        let mut plays = Vec::new();
        let mut notes = Vec::new();
        let mut missing = false;
        let mut path = Vec::new();
        self.resolve(&graph, target, Some(prefer), emitter, &mut path, 0, &mut plays, &mut notes, &mut missing, None);
        let mut started = 0usize;
        let mut failure: Option<SilenceReason> = None;
        let mut limited = false;
        for p in plays {
            match p {
                Playable::Leaf { sound, bank, path, layer } => match self.start_sound(&graph, playing, emitter, sound, bank, path, layer, now, fade_ms, curve, out) {
                    Ok(()) => started += 1,
                    Err((reason, detail)) => {
                        if reason == SilenceReason::GameLimit {
                            limited = true;
                        } else {
                            failure.get_or_insert(reason);
                        }
                        notes.push(detail);
                    }
                },
                Playable::Continuous { container, bank, path } => {
                    if self.start_continuous(&graph, playing, emitter, container, bank, path, now, fade_ms, curve, out) {
                        started += 1;
                    } else {
                        notes.push(format!("continuous container {container} started nothing"));
                    }
                }
                Playable::Watch { container, bank, path, value } => {
                    let id = self.next_instance;
                    self.next_instance += 1;
                    self.watches.insert(id, SwitchWatch { playing, emitter, container, bank, path, value });
                }
                Playable::Music { node, bank, path } => {
                    if self.start_music(&graph, playing, emitter, node, bank, path, now, out, &mut notes) {
                        started += 1;
                    }
                }
            }
        }
        if started == 0
            && let Some(p) = self.posts.get_mut(&playing)
        {
            let reason = failure.unwrap_or(if limited { SilenceReason::GameLimit } else { SilenceReason::MissingTarget });
            if missing || failure.is_some() || limited {
                p.failure.get_or_insert(reason);
            }
        }
        report.outcome = match (started, missing, failure, limited) {
            (0, _, Some(reason), _) => ActionOutcome::Failed(reason),
            (0, _, None, true) => ActionOutcome::Limited,
            (_, true, _, _) => ActionOutcome::MissingTarget,
            _ if report.outcome == ActionOutcome::Approximated => ActionOutcome::Approximated,
            _ => ActionOutcome::Executed,
        };
        let _ = write!(report.detail, "{started} started");
        if !notes.is_empty() {
            report.detail.push_str("; ");
            report.detail.push_str(&notes.join("; "));
        }
    }

    /// The container history key: the container alone when its history is
    /// global, else per emitter (`0x1413F64C0`).
    fn history_key(container: u32, global: bool, emitter: OwnerId) -> (u32, Option<OwnerId>) {
        (container, (!global).then_some(emitter))
    }

    /// A switch value on an emitter: the emitter's, else the global, else
    /// zero (`0x1413E1390`); a state group's current state.
    fn group_value(&self, kind: SwitchGroupType, group: u32, emitter: OwnerId) -> u32 {
        match kind {
            SwitchGroupType::State => self.states.get(&group).copied().unwrap_or(0),
            _ => self.switches.get(&(emitter, group)).or_else(|| self.global_switches.get(&group)).copied().unwrap_or(0),
        }
    }

    /// Walk a Play target down to what plays. See the module documentation.
    #[allow(clippy::too_many_arguments)]
    fn resolve(
        &mut self,
        graph: &WwiseGraph,
        node: u32,
        prefer: Option<u32>,
        emitter: OwnerId,
        path: &mut Vec<u32>,
        depth: usize,
        plays: &mut Vec<Playable>,
        notes: &mut Vec<String>,
        missing: &mut bool,
        layer: Option<(u32, Vec<GraphPoint>)>,
    ) {
        if depth > self.config.max_depth || path.contains(&node) {
            notes.push(format!("cycle or depth cap at node {node}"));
            *missing = true;
            return;
        }
        if plays.len() >= self.config.max_leaves {
            notes.push(format!("expansion cap ({}) reached at node {node}", self.config.max_leaves));
            return;
        }
        let Some((bank, object)) = graph.node_object(node, prefer) else {
            *missing = true;
            notes.push(if graph.has_unparsed(node) { format!("node {node} was kept unparsed") } else { format!("node {node} is in no loaded bank") });
            return;
        };
        path.push(node);
        match object {
            HircObject::Sound(_) => plays.push(Playable::Leaf { sound: node, bank, path: path.clone(), layer }),
            HircObject::RandomSequence(c) => {
                if c.continuous {
                    plays.push(Playable::Continuous { container: node, bank, path: path.clone() });
                } else {
                    let key = Self::history_key(node, c.global, emitter);
                    let pick = if c.mode == PlayMode::Sequence {
                        let cursor = self.cursors.entry(key).or_default();
                        next_sequence(c, cursor).map(|(i, _)| i)
                    } else {
                        let history = self.histories.entry(key).or_default();
                        pick_random(c, history, &mut self.rng)
                    };
                    match pick.and_then(|i| c.playlist.get(i).map(|e| (i, e.node_id))) {
                        None => notes.push(format!("container {node} has an empty playlist")),
                        Some((slot, child)) => {
                            let resolvable = graph.node_object(child, Some(bank)).is_some();
                            if !resolvable && c.mode == PlayMode::Random && slot != 0 {
                                // h4-sprint.md: native Step requested the
                                // missing id, then slot 0 without a new draw.
                                notes.push(format!("container {node} slot {slot}: child {child} is missing; retried slot 0 without a new draw (h4-sprint.md)"));
                                *missing = true;
                                if let Some(first) = c.playlist.first().map(|e| e.node_id) {
                                    self.resolve(graph, first, Some(bank), emitter, path, depth + 1, plays, notes, missing, None);
                                }
                            } else {
                                // A missing sequence child keeps its ordinal.
                                self.resolve(graph, child, Some(bank), emitter, path, depth + 1, plays, notes, missing, None);
                            }
                        }
                    }
                }
            }
            HircObject::Switch(c) => {
                let value = self.group_value(c.group_type, c.group_id, emitter);
                let package = c.package(value).or_else(|| c.package(c.default_switch));
                match package {
                    None => notes.push(format!("switch {node}: no package for {value} and none for the default {}", c.default_switch)),
                    Some([]) => notes.push(format!("switch {node}: the package for {value} is empty (intentional silence)")),
                    Some(nodes) => {
                        for &child in nodes {
                            self.resolve(graph, child, Some(bank), emitter, path, depth + 1, plays, notes, missing, None);
                        }
                    }
                }
                if c.continuous_validation {
                    plays.push(Playable::Watch { container: node, bank, path: path.clone(), value });
                }
            }
            HircObject::Layer(c) => {
                for &child in &c.children {
                    let association = c.layers.iter().find_map(|l| l.associations.iter().find(|a| a.child_id == child).map(|a| (l.crossfade_parameter_id, a.points.clone())));
                    self.resolve(graph, child, Some(bank), emitter, path, depth + 1, plays, notes, missing, association);
                }
            }
            HircObject::MusicSegment(_) | HircObject::MusicRandomSequence(_) | HircObject::MusicSwitch(_) => plays.push(Playable::Music { node, bank, path: path.clone() }),
            other => {
                notes.push(format!("node {node} is a {:?}, which a Play does not start", other.hirc_type()));
                *missing = true;
            }
        }
        path.pop();
    }

    /// Start one Sound: its media, limit, mix and initial delay.
    #[allow(clippy::too_many_arguments)]
    fn start_sound(
        &mut self,
        graph: &WwiseGraph,
        playing: RequestId,
        emitter: OwnerId,
        sound_id: u32,
        bank: u32,
        path: Vec<u32>,
        layer: Option<(u32, Vec<GraphPoint>)>,
        now: u64,
        fade_ms: f32,
        curve: CurveShape,
        out: &mut Vec<WwiseOutput>,
    ) -> Result<(), (SilenceReason, String)> {
        let (sound_bank, sound) = graph.find(sound_id, Some(bank), HircObject::as_sound).ok_or_else(|| (SilenceReason::MissingTarget, format!("sound {sound_id} vanished")))?;
        let loops = match sound.loop_count() {
            LoopCount::Plays(n) if n <= 0 => LoopCount::Plays(1),
            other => other,
        };
        let (media, outro) = self.sound_media(graph, playing, sound_bank, &sound.source, loops)?;
        let delay = ms_frames(f64::from(sound.initial_delay_seconds()) * 1000.0);
        let start = VoiceStartPlan { playing, emitter, node: sound_id, media, outro, loop_from_start: false, at_frame: now.saturating_add(delay), source_start_ms: 0.0, stop_after_frames: None, loops, fade_ms, curve, path, layer, instance: None, apply_limit: true, music: None };
        self.start_voice(graph, start, out)
    }

    /// The media reference of a source; an external source takes the WEM
    /// its post bound ([`Self::external_media`]).
    fn media_for(&self, graph: &WwiseGraph, playing: RequestId, bank: u32, source: &BankSource, looping: bool) -> Result<Arc<MediaRef>, (SilenceReason, String)> {
        if source.plugin_type() == PluginType::Codec && source.codec() == Some(Codec::ExternalSource) {
            return self.external_media(graph, playing, source, looping);
        }
        let (location, media_bank) = graph.media_location(bank, source)?;
        // Embedded media are DIDX rows by `sourceID`; streamed and
        // prefetched ones are read whole from the stream table by
        // `uFileID` (media88.md).
        let id = match location {
            WemLocation::Streamed | WemLocation::Prefetch => source.file_id,
            _ => source.source_id,
        };
        Ok(Arc::new(wem_media(&graph.packages, graph.language.as_deref(), id, media_bank, location, looping)))
    }

    /// Bind an external source to the descriptor its post supplied
    /// (streaming.md #1, native `0x1413A8FBC` / `0x1413A666C`): for a codec
    /// plug-in whose high word is 8, the descriptor's cookie must equal the
    /// Sound's placeholder (its source id: `FNV1_32("external_voice")` =
    /// 4101615991 on all 24 H4 external Sounds, media88.md); the row is used
    /// only with a nonzero file id (no path or memory route is supplied by
    /// the game's wrapper). The bound id names `%u.wem` in the packages'
    /// external table (`WemLocation::External`; external-tags.md #4–5). With
    /// no usable binding the native monitor reports code 63, "External
    /// source missing from PostEvent call": `MissingExternalSource` here
    /// (streaming.md #1/#3: its own diagnostic, apart from a missing event,
    /// bank or package entry).
    fn external_media(&self, graph: &WwiseGraph, playing: RequestId, source: &BankSource, looping: bool) -> Result<Arc<MediaRef>, (SilenceReason, String)> {
        let binding = self.posts.get(&playing).and_then(|p| p.external.as_ref());
        let Some(binding) = binding else {
            return Err((SilenceReason::MissingExternalSource, format!("source {} is an external source and its post supplied no binding (External source missing from PostEvent call, monitor code 63)", source.source_id)));
        };
        if binding.cookie != source.source_id {
            return Err((SilenceReason::MissingExternalSource, format!("source {} is an external source; the post's binding has cookie {} (External source missing from PostEvent call, monitor code 63)", source.source_id, binding.cookie)));
        }
        if binding.file_id == 0 {
            return Err((SilenceReason::MissingExternalSource, format!("source {} is an external source; its binding names file id 0 (no usable row, monitor code 63)", source.source_id)));
        }
        Ok(Arc::new(wem_media(&graph.packages, graph.language.as_deref(), binding.file_id, None, WemLocation::External, looping)))
    }

    /// A Sound's lap media by its loop count: a one-shot plays the whole
    /// recording (nothing trimmed); an unbounded loop the loop body every
    /// lap; a finite loop the body for all but its last lap, which plays the
    /// whole recording from the loop start so the outro after the last
    /// repeat is heard (marked-seeks.md #5: "after the repeats, play to the
    /// source end").
    fn sound_media(&self, graph: &WwiseGraph, playing: RequestId, bank: u32, source: &BankSource, loops: LoopCount) -> Result<SoundMedia, (SilenceReason, String)> {
        match loops {
            LoopCount::Plays(n) if n <= 1 => Ok((self.media_for(graph, playing, bank, source, false)?, None)),
            LoopCount::Plays(_) => Ok((self.media_for(graph, playing, bank, source, true)?, Some(self.media_for(graph, playing, bank, source, false)?))),
            LoopCount::Infinite => Ok((self.media_for(graph, playing, bank, source, true)?, None)),
        }
    }

    /// Register and announce one voice.
    fn start_voice(&mut self, graph: &WwiseGraph, plan: VoiceStartPlan, out: &mut Vec<WwiseOutput>) -> Result<(), (SilenceReason, String)> {
        let mut lineage = plan.path.clone();
        for a in graph.ancestry(plan.node) {
            if !lineage.contains(&a) {
                lineage.push(a);
            }
        }
        let bus_chain = graph.output_bus(plan.node).map(|b| graph.bus_chain(b)).unwrap_or_default();
        let limit = if plan.apply_limit { graph.limit(plan.node) } else { None };
        let positioning = graph.positioning(plan.node);
        let priority = self.priority_of(graph, plan.node, plan.emitter, &positioning);
        if let Some(rule) = limit {
            self.admit(rule, plan.emitter, priority, out)?;
        }
        let base = self.base_mix(graph, plan.node, &bus_chain);
        let voice = self.next_voice;
        self.next_voice += 1;
        self.voice_order += 1;
        self.voices.insert(
            voice,
            VoiceInfo {
                playing: plan.playing,
                emitter: plan.emitter,
                node: plan.node,
                lineage,
                bus_chain,
                limit,
                priority,
                order: self.voice_order,
                base,
                stopping: false,
                paused: false,
                virtual_: false,
                instance: plan.instance,
                layer: plan.layer,
                positioning,
                music: plan.music,
                virtual_by_threshold: false,
                virtual_mode: limit.map_or_else(|| VirtualReturn::of(Self::voice_queue(graph, plan.node)), |l| VirtualReturn::of(l.queue_behavior)),
                start_frame: plan.at_frame,
                handed_over: false,
            },
        );
        if let Some(p) = self.posts.get_mut(&plan.playing) {
            p.voices.insert(voice);
        }
        let media_id = plan.media.id;
        if let Some(r) = self.report_mut(plan.playing) {
            r.voices.push((voice, plan.node, media_id));
        }
        out.push(WwiseOutput::Start(VoiceStart {
            voice,
            playing: plan.playing,
            emitter: plan.emitter,
            node: plan.node,
            media: plan.media,
            outro: plan.outro,
            loop_from_start: plan.loop_from_start,
            at_frame: plan.at_frame,
            source_start_ms: plan.source_start_ms,
            stop_after_frames: plan.stop_after_frames,
            loops: plan.loops,
            fade_in_ms: plan.fade_ms,
            fade_curve: plan.curve,
        }));
        Ok(())
    }

    /// The static part of a voice's mix: node volumes, pitches and LPFs
    /// summed over its actor ancestry with their random ranges drawn once,
    /// and its output bus chain's volumes.
    fn base_mix(&mut self, graph: &WwiseGraph, node: u32, bus_chain: &[u32]) -> VoiceMix {
        let mut mix = VoiceMix::default();
        for n in graph.ancestry(node) {
            let Some(props) = graph.props(n) else { continue };
            for (prop, slot) in [(PropId::VOLUME, &mut mix.volume_db), (PropId::PITCH, &mut mix.pitch_cents), (PropId::LPF, &mut mix.lpf)] {
                *slot += props.float(prop).unwrap_or(0.0);
                if let Some((min, max)) = props.range(prop) {
                    *slot += self.rng.range_f(min.as_f32(), max.as_f32());
                }
            }
        }
        // The master bus is the session's master stage, not the voice's
        // (control-pcm.md; `Self::master_volume_db`).
        for &bus in bus_chain.iter().filter(|&&b| Some(b) != self.master_bus) {
            if let Some(b) = graph.bus(bus) {
                mix.volume_db += b.props.float(PropId::VOLUME).unwrap_or(0.0) + b.props.float(PropId::BUS_VOLUME).unwrap_or(0.0);
            }
        }
        mix
    }

    /// A node's or bus's effect bypass bits now (bits `0x01`–`0x08` bypass
    /// slots 0–3, `0x10` bypasses every slot: effect-chains.md #2): the
    /// bank default ([`WwiseGraph::default_bypass`]) as BypassFx /
    /// ResetBypassFx actions left it, then any RTPC on the target driving
    /// properties 24–27 (one slot each) or 28 (all), at the global
    /// parameter value: nonzero sets the bit, zero clears it (surround.md:
    /// "RTPC properties 24–27 set individual slot bypasses and 28 sets
    /// bypass-all. Zero clears and nonzero sets the bit, including negative
    /// input"). No H4 bus binds those properties, so their order against an
    /// action is not measured; the RTPC is applied last. The bus insert
    /// stage reads this once per block; entering an effective bypass resets
    /// the effect once, and a slot changing beneath bypass-all does not
    /// reset again (surround.md "Bypass during playback").
    pub fn bypass_mask(&self, target: u32) -> u8 {
        let Some(graph) = self.mix_graph() else { return self.bypass.get(&target).copied().unwrap_or(0) };
        let mut mask = self.bypass.get(&target).copied().unwrap_or_else(|| graph.default_bypass(target));
        let rtpcs = graph.bus(target).map(|b| b.rtpcs.as_slice()).or_else(|| graph.node(target).map(|n| n.rtpcs.as_slice())).unwrap_or(&[]);
        for r in rtpcs {
            let bit = match r.parameter.0 {
                p @ 24..=27 => 1u8 << (p - 24),
                28 => 0x10,
                _ => continue,
            };
            let Some(x) = self.parameter(r.game_parameter_id, None) else { continue };
            if scaled(evaluate(&r.points, x), r.scaling) != 0.0 {
                mask |= bit;
            } else {
                mask &= !bit;
            }
        }
        mask
    }

    /// The graph's master bus (the root most buses route to), whose level
    /// [`Self::master_volume_db`] gives.
    pub fn master_bus(&self) -> Option<u32> {
        self.master_bus
    }

    /// The master bus's level now, dB: its static Volume and BusVolume, its
    /// RTPCs (global scope, as every bus's), its states, the ducks aimed at
    /// it and its global Set Volume / BusVolume / mute overrides. Halo 4
    /// applies it to the finished mix after the limiter, moving along the
    /// measured submission ramp (control-pcm.md, `verify_control_pcm.py`:
    /// the M10 master RTPC `2115185289` 1 → 0.5 over 100 ms matched within
    /// 3.4e-6 only there), so the session feeds it to the world's
    /// [`crate::mix::MasterGain`] once per block instead of folding it into
    /// each voice. An emitter-scoped override on the master bus stays with
    /// that emitter's voices. 0 dB without a graph or a master bus.
    pub fn master_volume_db(&self) -> f32 {
        let (Some(graph), Some(id)) = (self.mix_graph(), self.master_bus) else { return 0.0 };
        let Some(bus) = graph.bus(id) else { return 0.0 };
        let mut mix = VoiceMix { volume_db: bus.props.float(PropId::VOLUME).unwrap_or(0.0) + bus.props.float(PropId::BUS_VOLUME).unwrap_or(0.0), ..VoiceMix::default() };
        for r in &bus.rtpcs {
            let Some(x) = self.parameter(r.game_parameter_id, None) else { continue };
            if matches!(r.parameter, RtpcParameter::VOLUME | RtpcParameter::BUS_VOLUME) {
                mix.volume_db += scaled(evaluate(&r.points, x), r.scaling);
            }
        }
        self.apply_states(graph, &mut mix, &bus.state_groups);
        mix.volume_db += self.duck_db(graph, bus);
        if let Some(o) = self.overrides.get(&(id, None)) {
            mix.volume_db += o.volume.value() + o.mute.value() + o.bus_volume.value();
        }
        mix.volume_db
    }

    /// A voice's priority: the inherited base, plus its distance offset
    /// when the owning node applies it (`0x1413A9D10`): `clamp(base +
    /// offset·min(1, d/r), 0, 100)` with the emitter's distance and the
    /// attenuation's reach.
    fn priority_of(&self, graph: &WwiseGraph, node: u32, emitter: OwnerId, positioning: &PositioningRule) -> f32 {
        let base = graph.priority(node);
        let chain: Vec<&blam_tags::audio::wwise::hirc_records::NodeBaseParams> = graph.ancestry(node).into_iter().map_while(|n| graph.node(n)).collect();
        let Some(owner) = chain.iter().find(|n| n.priority_override_parent).or(chain.last()) else { return base };
        if !owner.priority_apply_distance_factor {
            return base;
        }
        let offset = owner.props.float(PropId::PRIORITY_DISTANCE_OFFSET).unwrap_or(0.0);
        let radius = positioning.attenuation.and_then(|a| graph.attenuation(a)).and_then(max_radius);
        match self.distances.get(&emitter) {
            Some(&d) => priority_at_distance(base, offset, d, radius),
            None => base,
        }
    }

    /// Apply an instance limit to a newcomer (`0x1413A8A80`, `0x1413A8C10`,
    /// `wwise-runtime.md` §6): count the eligible voices in scope; when the
    /// cap is reached, take the lowest-priority, oldest candidate. With
    /// virtual behavior on, an incumbent whose policy is continue-to-play is
    /// not a candidate, a kill-mode one retires and a virtual one
    /// relinquishes its slot; without it the incumbent is killed. A
    /// lower-priority newcomer, an equal one with kill-newest, or one with
    /// no candidate to replace is discarded.
    fn admit(&mut self, rule: LimitRule, emitter: OwnerId, priority: f32, out: &mut Vec<WwiseOutput>) -> Result<(), (SilenceReason, String)> {
        let in_scope = |v: &VoiceInfo| v.limit.is_some_and(|l| l.owner == rule.owner) && !v.stopping && !v.virtual_ && (rule.global || v.emitter == emitter);
        let count = self.voices.values().filter(|v| in_scope(v)).count();
        if count < usize::from(rule.max_instances) {
            return Ok(());
        }
        let candidate = |v: &VoiceInfo| !(rule.use_virtual && v.limit.is_some_and(|l| l.below_threshold == BelowThresholdBehavior::ContinueToPlay));
        let victim = self
            .voices
            .iter()
            .filter(|(_, v)| in_scope(v) && candidate(v))
            .min_by(|(_, a), (_, b)| a.priority.partial_cmp(&b.priority).unwrap_or(std::cmp::Ordering::Equal).then(a.order.cmp(&b.order)))
            .map(|(&k, v)| (k, v.priority, v.limit.map_or(rule.below_threshold, |l| l.below_threshold), v.virtual_mode));
        let Some((victim, victim_priority, behavior, mode)) = victim else {
            return Err((SilenceReason::GameLimit, format!("limit {} of node {} reached; every incumbent continues to play, so the newcomer is discarded", rule.max_instances, rule.owner)));
        };
        if priority < victim_priority || (priority == victim_priority && rule.kill_newest) {
            return Err((SilenceReason::GameLimit, format!("limit {} of node {} reached; the newcomer is discarded", rule.max_instances, rule.owner)));
        }
        let looping = self.voices.get(&victim).is_some_and(|v| self.voice_loops(v));
        let virtualize = rule.use_virtual
            && match behavior {
                BelowThresholdBehavior::SetAsVirtualVoice => true,
                BelowThresholdBehavior::KillIfOneShotElseVirtual => looping,
                _ => false,
            };
        if let Some(v) = self.voices.get_mut(&victim) {
            if virtualize {
                v.virtual_ = true;
                v.virtual_by_threshold = false;
                out.push(WwiseOutput::Virtual { voice: victim, virtual_: true, mode });
            } else {
                v.stopping = true;
                out.push(WwiseOutput::Stop { voice: victim, fade_ms: 0.0, curve: CurveShape::Linear });
            }
        }
        Ok(())
    }

    /// Whether a voice's Sound loops (a music voice counts as looping: it
    /// is not a one-shot).
    fn voice_loops(&self, v: &VoiceInfo) -> bool {
        v.music.is_some() || self.mix_graph().and_then(|g| g.find(v.node, None, HircObject::as_sound)).is_some_and(|(_, s)| !matches!(s.loop_count(), LoopCount::Plays(1)))
    }

    /// A slot freed under `rule`: the highest-priority virtual voice in it
    /// becomes audible again.
    fn readmit(&mut self, rule: LimitRule, emitter: OwnerId, out: &mut Vec<WwiseOutput>) {
        let in_scope = |v: &VoiceInfo| v.limit.is_some_and(|l| l.owner == rule.owner) && !v.stopping && (rule.global || v.emitter == emitter);
        let audible = self.voices.values().filter(|v| in_scope(v) && !v.virtual_).count();
        if audible >= usize::from(rule.max_instances) {
            return;
        }
        let next = self
            .voices
            .iter()
            .filter(|(_, v)| in_scope(v) && v.virtual_)
            .max_by(|(_, a), (_, b)| a.priority.partial_cmp(&b.priority).unwrap_or(std::cmp::Ordering::Equal).then(b.order.cmp(&a.order)))
            .map(|(&k, _)| k);
        if let Some(k) = next
            && let Some(v) = self.voices.get_mut(&k)
            && !v.virtual_by_threshold
        {
            v.virtual_ = false;
            out.push(WwiseOutput::Virtual { voice: k, virtual_: false, mode: v.virtual_mode });
        }
    }

    /// The volume threshold (`STMG`, −55 dB on H4: effect-chains.md) applied
    /// to a voice's level after attenuation: below it the voice takes its
    /// below-threshold behavior (continue, kill, virtual, or kill a one-shot
    /// and virtualize a loop: virtual-banks.md); back above it a
    /// threshold-virtual voice returns as its queue behavior says. Nothing
    /// happens without an Init bank (no threshold is known).
    pub fn audibility(&mut self, voice: VoiceKey, level_db: f32, out: &mut Vec<WwiseOutput>) {
        let Some(threshold) = self.mix_graph().and_then(|g| g.settings.as_ref()).map(|s| s.volume_threshold_db) else { return };
        let Some(v) = self.voices.get(&voice) else { return };
        if v.stopping || v.paused {
            return;
        }
        let below = level_db < threshold;
        let behavior = match v.limit {
            Some(l) => l.below_threshold,
            None => self.mix_graph().and_then(|g| self.voice_policy(g, v.node)).unwrap_or(BelowThresholdBehavior::ContinueToPlay),
        };
        let looping = self.voice_loops(v);
        let mode = v.virtual_mode;
        let Some(v) = self.voices.get_mut(&voice) else { return };
        if below && !v.virtual_ {
            match behavior {
                BelowThresholdBehavior::KillVoice => {
                    v.stopping = true;
                    out.push(WwiseOutput::Stop { voice, fade_ms: 0.0, curve: CurveShape::Linear });
                }
                BelowThresholdBehavior::SetAsVirtualVoice => {
                    v.virtual_ = true;
                    v.virtual_by_threshold = true;
                    out.push(WwiseOutput::Virtual { voice, virtual_: true, mode });
                }
                BelowThresholdBehavior::KillIfOneShotElseVirtual => {
                    if looping {
                        v.virtual_ = true;
                        v.virtual_by_threshold = true;
                        out.push(WwiseOutput::Virtual { voice, virtual_: true, mode });
                    } else {
                        v.stopping = true;
                        out.push(WwiseOutput::Stop { voice, fade_ms: 0.0, curve: CurveShape::Linear });
                    }
                }
                _ => {}
            }
        } else if !below && v.virtual_ && v.virtual_by_threshold {
            v.virtual_ = false;
            v.virtual_by_threshold = false;
            out.push(WwiseOutput::Virtual { voice, virtual_: false, mode });
        }
    }

    /// A node's virtual queue behavior from the nearest virtual-voice
    /// override, else its root (virtual-banks.md,
    /// `WwiseGraph::virtual_owner`); an unresolved chain (a missing parent,
    /// a cycle) takes the default, from elapsed time.
    fn voice_queue(graph: &WwiseGraph, node: u32) -> VirtualQueueBehavior {
        graph.virtual_owner(node).map_or(VirtualQueueBehavior::FromElapsedTime, |n| n.advanced.virtual_queue_behavior)
    }

    /// A node's below-threshold policy from the nearest virtual-voice
    /// override, else its root (virtual-banks.md "Disk fields and
    /// inheritance"); `None` for an unresolved chain (the caller keeps
    /// the voice playing).
    fn voice_policy(&self, graph: &WwiseGraph, node: u32) -> Option<BelowThresholdBehavior> {
        graph.virtual_owner(node).map(|n| n.advanced.below_threshold_behavior)
    }

    // ---- Continuous containers ------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn start_continuous(&mut self, graph: &WwiseGraph, playing: RequestId, emitter: OwnerId, container: u32, bank: u32, path: Vec<u32>, now: u64, fade_ms: f32, curve: CurveShape, out: &mut Vec<WwiseOutput>) -> bool {
        let Some((_, c)) = graph.find(container, Some(bank), HircObject::as_random_sequence) else { return false };
        let passes_left = (c.loop_count != 0).then_some(u32::from(c.loop_count));
        let id = self.next_instance;
        self.next_instance += 1;
        // The continuation carries its own cursor; a sequence restarts on
        // each play when the definition says so (wwise-runtime.md §1).
        let key = Self::history_key(container, c.global, emitter);
        let cursor = if c.mode == PlayMode::Sequence && !c.reset_playlist_at_each_play { self.cursors.get(&key).copied().unwrap_or_default() } else { SequenceCursor::default() };
        let history = self.histories.get(&key).cloned().unwrap_or_default();
        self.continuous.insert(id, Continuous { playing, emitter, container, bank, path, passes_left, picks: 0, cursor, history, stopped: false, finished: false, crossfade: None });
        if let Some(p) = self.posts.get_mut(&playing) {
            p.instances += 1;
        }
        let started = self.continue_container(graph, id, now, fade_ms, curve, out);
        if !started {
            if let Some(c) = self.continuous.get_mut(&id) {
                c.finished = true;
            }
            self.instance_done(playing, out);
        }
        started
    }

    /// Start a continuous container's next child; `false` when it is done.
    #[allow(clippy::too_many_arguments)]
    fn continue_container(&mut self, graph: &WwiseGraph, id: u64, now: u64, fade_ms: f32, curve: CurveShape, out: &mut Vec<WwiseOutput>) -> bool {
        // Bounded: a pass of missing children must not spin.
        for _ in 0..self.config.max_leaves.max(1) {
            let Some(inst) = self.continuous.get_mut(&id) else { return false };
            if inst.stopped || inst.finished {
                return false;
            }
            let Some((_, c)) = graph.find(inst.container, Some(inst.bank), HircObject::as_random_sequence) else { return false };
            let n = c.playlist.len();
            let (slot, pass_done) = if c.mode == PlayMode::Sequence {
                match next_sequence(c, &mut inst.cursor) {
                    Some((i, wrapped)) => (Some(i), wrapped && inst.picks > 0),
                    None => (None, true),
                }
            } else {
                let done = inst.picks >= n.max(1);
                (if done { None } else { pick_random(c, &mut inst.history, &mut self.rng) }, done)
            };
            if pass_done {
                inst.picks = 0;
                match &mut inst.passes_left {
                    Some(left) if *left <= 1 => {
                        inst.finished = true;
                        return false;
                    }
                    Some(left) => *left -= 1,
                    None => {}
                }
                if c.mode != PlayMode::Sequence {
                    continue;
                }
            }
            let Some(slot) = slot else {
                inst.finished = true;
                return false;
            };
            inst.picks += 1;
            let Some(child) = c.playlist.get(slot).map(|e| e.node_id) else { continue };
            let (playing, emitter, bank, mut path) = (inst.playing, inst.emitter, inst.bank, inst.path.clone());
            let mut plays = Vec::new();
            let mut notes = Vec::new();
            let mut missing = false;
            self.resolve(graph, child, Some(bank), emitter, &mut path, 1, &mut plays, &mut notes, &mut missing, None);
            let mut started = false;
            for p in plays {
                if let Playable::Leaf { sound, bank, path, layer } = p {
                    let Some((sound_bank, s)) = graph.find(sound, Some(bank), HircObject::as_sound) else { continue };
                    let loops = match s.loop_count() {
                        LoopCount::Plays(n) if n <= 0 => LoopCount::Plays(1),
                        other => other,
                    };
                    match self.sound_media(graph, playing, sound_bank, &s.source, loops) {
                        Ok((media, outro)) => {
                            let plan = VoiceStartPlan { playing, emitter, node: sound, media, outro, loop_from_start: false, at_frame: now, source_start_ms: 0.0, stop_after_frames: None, loops, fade_ms, curve, path, layer, instance: Some(id), apply_limit: true, music: None };
                            if self.start_voice(graph, plan, out).is_ok() {
                                started = true;
                            }
                        }
                        Err((_, detail)) => notes.push(detail),
                    }
                } else {
                    notes.push("a nested continuous, switch or music child in a continuous container is not followed".into());
                }
            }
            if !notes.is_empty() {
                self.note(playing, ActionReport { action_id: 0, kind: "continue".into(), target: child, outcome: if started { ActionOutcome::Approximated } else { ActionOutcome::MissingTarget }, detail: notes.join("; ") });
            }
            if started {
                if c.transition_mode == TransitionMode::TriggerRate {
                    // wwise-runtime.md §2 (`0x141410C80`, `0x1414112D0`):
                    // trigger rate schedules the next child from this one's
                    // onset, overlap allowed, no shorter than the ordinary
                    // branch's 1,024-frame quantum. (The native adjustment
                    // for the current voice offset is not modeled.)
                    let interval = self.container_interval_ms(c, emitter);
                    let step = ms_frames(f64::from(interval)).max(BLOCK_FRAMES as u64);
                    self.hand_over(id);
                    self.seq += 1;
                    self.pending.push(Pending { due: now.saturating_add(step), seq: self.seq, playing, emitter, kind: PendingKind::Continue { instance: id } });
                }
                return true;
            }
        }
        false
    }

    /// The interval between a continuous container's children
    /// (`0x1413F5B40`, `0x1413F7F60`; wwise-runtime.md §2 "Container
    /// interval"): the authored time, plus a draw within the modifier
    /// bounds only when they differ, plus RTPC parameter 5 (seconds) × 1,000
    /// when subscribed (at the emitter's value), clamped at zero.
    fn container_interval_ms(&mut self, rs: &blam_tags::audio::wwise::hirc_records::RandomSequenceContainer, emitter: OwnerId) -> f32 {
        let extra = if rs.transition_mod_min_ms != rs.transition_mod_max_ms { self.rng.range_f(rs.transition_mod_min_ms, rs.transition_mod_max_ms) } else { 0.0 };
        let rtpc: f32 = rs
            .base
            .rtpcs
            .iter()
            .filter(|r| r.parameter == RtpcParameter::TRANSITION_TIME)
            .filter_map(|r| self.parameter(r.game_parameter_id, Some(emitter)).map(|x| scaled(evaluate(&r.points, x), r.scaling) * 1000.0))
            .sum();
        (rs.transition_time_ms + extra + rtpc).max(0.0)
    }

    /// Mark a continuous instance's current voices as handed over: the next
    /// child is scheduled over them.
    fn hand_over(&mut self, instance: u64) {
        for v in self.voices.values_mut().filter(|v| v.instance == Some(instance) && !v.handed_over) {
            v.handed_over = true;
        }
    }

    /// The session's estimate of a voice's length, mix frames (its decoded
    /// source over every lap; not for an unbounded loop). A child of a
    /// continuous container in a crossfade mode schedules the next child at
    /// `estimate − min(estimate/2, interval)` after its onset, the two
    /// overlapping over the interval (wwise-runtime.md §2, `0x1414112D0`;
    /// amplitude crossfade linear, power crossfade on the sine law: "same
    /// scheduling point, different fade law"). Below 50 ms the native
    /// branch does not crossfade: the child continues at its end, noted.
    /// Without this call a crossfade child continues at its end (the
    /// previous approximation). Idempotent per voice.
    pub fn voice_duration(&mut self, voice: VoiceKey, frames: u64, now: u64) {
        let Some(v) = self.voices.get(&voice) else { return };
        if v.handed_over || v.stopping {
            return;
        }
        let (Some(id), emitter, onset, playing) = (v.instance, v.emitter, v.start_frame, v.playing) else { return };
        let Some(inst) = self.continuous.get(&id).filter(|c| !c.stopped && !c.finished && c.crossfade.is_none()) else { return };
        let (container, bank) = (inst.container, inst.bank);
        let Some(graph) = self.graph().cloned() else { return };
        let Some((_, rs)) = graph.find(container, Some(bank), HircObject::as_random_sequence) else { return };
        let curve = match rs.transition_mode {
            TransitionMode::CrossFadeAmplitude => CurveShape::Linear,
            TransitionMode::CrossFadePower => CurveShape::Sine,
            _ => return,
        };
        if frames < ms_frames(50.0) {
            self.note(playing, ActionReport { action_id: 0, kind: "continue".into(), target: container, outcome: ActionOutcome::Approximated, detail: format!("child of {container} is {frames} frames: shorter than the 50 ms crossfade minimum, continued at its end") });
            return;
        }
        let interval = self.container_interval_ms(rs, emitter);
        let overlap = ms_frames(f64::from(interval)).min(frames / 2);
        let due = onset.saturating_add(frames - overlap).max(now);
        let fade_ms = overlap as f32 * 1000.0 / MIX_RATE as f32;
        if let Some(c) = self.continuous.get_mut(&id) {
            c.crossfade = Some((fade_ms, curve));
        }
        self.hand_over(id);
        self.seq += 1;
        self.pending.push(Pending { due, seq: self.seq, playing, emitter, kind: PendingKind::Continue { instance: id } });
    }

    // ---- Music ---------------------------------------------------------

    fn music_node(&self, graph: &WwiseGraph, id: u32, prefer: Option<u32>, emitter: OwnerId) -> Option<MusicNode> {
        let (bank, object) = graph.node_object(id, prefer)?;
        match object {
            HircObject::MusicSegment(_) => Some(MusicNode::Segment { id, done: false }),
            HircObject::MusicRandomSequence(p) => {
                let tree = PlaylistTree::build(&p.playlist);
                let stack = if tree.items.is_empty() { Vec::new() } else { vec![PlaylistFrame { item: 0, pass: 0, picked: 0, step: 0 }] };
                Some(MusicNode::Playlist { id, tree, stack })
            }
            HircObject::MusicSwitch(_) => {
                let child_id = self.music_switch_child(graph, id, Some(bank), emitter);
                let child = child_id.and_then(|c| self.music_node(graph, c, Some(bank), emitter)).map(Box::new);
                Some(MusicNode::Switch { id, bank, child_id, child })
            }
            _ => None,
        }
    }

    /// A music switch's child for the current arguments: walk the decision
    /// tree, an exact key first, else a child keyed zero (`0x1413BEF70`).
    fn music_switch_child(&self, graph: &WwiseGraph, id: u32, prefer: Option<u32>, emitter: OwnerId) -> Option<u32> {
        let (_, s) = graph.find(id, prefer, HircObject::as_music_switch)?;
        let mut node = s.tree.first()?;
        for argument in &s.arguments {
            let DecisionTarget::Children { first, count } = node.target else { break };
            let value = self.group_value(argument.group_type, argument.group_id, emitter);
            let range = usize::from(first)..usize::from(first).saturating_add(usize::from(count));
            let children = s.tree.get(range)?;
            node = children.iter().find(|c| c.key == value).or_else(|| children.iter().find(|c| c.key == 0))?;
        }
        match node.target {
            DecisionTarget::AudioNode(id) if id != 0 => Some(id),
            _ => None,
        }
    }

    /// Start a music node: its first segment through the rule from nothing
    /// (source id 0) to it, so a rule permitting pre-entry plays the pickup
    /// before the entry (the start command at `now`, the entry `lead`
    /// frames later: stingers-automation.md "Start command is not
    /// necessarily audible onset").
    #[allow(clippy::too_many_arguments)]
    fn start_music(&mut self, graph: &WwiseGraph, playing: RequestId, emitter: OwnerId, node: u32, bank: u32, path: Vec<u32>, now: u64, out: &mut Vec<WwiseOutput>, notes: &mut Vec<String>) -> bool {
        let Some(mut music) = self.music_node(graph, node, Some(bank), emitter) else {
            notes.push(format!("music node {node} could not be read"));
            return false;
        };
        let id = self.next_instance;
        self.next_instance += 1;
        let first = next_segment(&mut music, &mut self.rng);
        let rules = music_rules(graph, &music);
        self.music.insert(id, MusicPlay { playing, emitter, bank, path, node: music, stopped: false, finished: false, current: None, next: None, stinger_plays: Vec::new(), stingers: HashMap::new(), bridge: None, deferred_switch: None });
        if let Some(p) = self.posts.get_mut(&playing) {
            p.instances += 1;
        }
        let Some(first) = first else {
            notes.push(format!("music node {node} has no segment to play"));
            self.music_finish(id, out);
            return true;
        };
        let rule = find_rule(&rules, &[0], &[first, node]);
        let pre_entry = rule.is_some_and(|r| r.play_pre_entry);
        let (fade_in_ms, fade_curve) = rule.map_or((0.0, CurveShape::Linear), |r| fade_of(&r.destination_fade));
        match self.book_segment(graph, id, first, now, 0, pre_entry, fade_in_ms, fade_curve, false, true, now) {
            Some(play) => {
                // The entry lands `lead` after the start command.
                let lead = play.origin.saturating_sub(now);
                if lead > 0 {
                    notes.push(format!("segment {first}: {lead}-frame pre-entry pickup"));
                }
            }
            None => {
                notes.push(format!("segment {first} is in no loaded bank"));
                self.music_finish(id, out);
            }
        }
        true
    }

    /// Book a segment occurrence to enter at `sync` (`after_pickup`: `lead`
    /// frames after it, the first segment of a Play): its start command is
    /// queued `lead` frames before its entry, never in the past (a pickup
    /// that cannot fit starts late, entered part way). `None` when the
    /// segment is not loaded.
    #[allow(clippy::too_many_arguments)]
    fn book_segment(&mut self, graph: &WwiseGraph, instance: u64, segment: u32, sync: u64, entry_offset: u64, pre_entry: bool, fade_in_ms: f32, fade_curve: CurveShape, stinger: bool, after_pickup: bool, now: u64) -> Option<SegmentPlay> {
        let inst = self.music.get(&instance)?;
        let (playing, emitter, bank) = (inst.playing, inst.emitter, inst.bank);
        let (seg_bank, seg) = graph.find(segment, Some(bank), HircObject::as_music_segment)?;
        let timing = segment_timing(seg);
        let lead = if pre_entry { pickup_lead(graph, seg_bank, seg, entry_offset) } else { 0 };
        let origin = if after_pickup { sync.saturating_add(lead) } else { sync };
        let occurrence = self.next_instance;
        self.next_instance += 1;
        let play = SegmentPlay { occurrence, segment, bank: seg_bank, origin, active: timing.active, post_exit: timing.post_exit, entry_offset, pre_entry, fade_in_ms, fade_curve, stinger };
        if let Some(inst) = self.music.get_mut(&instance) {
            if stinger {
                inst.stinger_plays.push(play);
            } else {
                inst.next = Some(play);
            }
        }
        self.seq += 1;
        self.pending.push(Pending { due: origin.saturating_sub(lead).max(now), seq: self.seq, playing, emitter, kind: PendingKind::MusicStart { instance, occurrence } });
        Some(play)
    }

    /// A booked segment's start command: its voices, then (for the
    /// instance's own segment) the next booking.
    fn music_start_due(&mut self, graph: &WwiseGraph, instance: u64, occurrence: u64, now: u64, out: &mut Vec<WwiseOutput>) {
        let Some(inst) = self.music.get_mut(&instance) else { return };
        if inst.stopped || inst.finished {
            return;
        }
        let play = if inst.next.is_some_and(|n| n.occurrence == occurrence) {
            let play = inst.next.take();
            inst.current = play;
            play
        } else {
            inst.stinger_plays.iter().position(|p| p.occurrence == occurrence).map(|i| inst.stinger_plays.remove(i))
        };
        let Some(play) = play else { return };
        let (playing, emitter, path) = (inst.playing, inst.emitter, inst.path.clone());
        self.start_segment(graph, instance, playing, emitter, &play, path, now, out);
        if !play.stinger {
            let leg = self.music.get_mut(&instance).and_then(|m| m.bridge.take_if(|b| b.occurrence == occurrence));
            match leg {
                // The bridge started: its exit is the second leg's sync.
                Some(leg) => {
                    let exit = play.origin.saturating_add(play.active);
                    self.transition(graph, instance, play, leg.next, exit, Some(&leg.rule), leg.entry_offset, now, out);
                }
                None => self.plan_next(graph, instance, now, out),
            }
            // A switch waiting for this window tries again now.
            self.retry_music_switch(graph, instance, now, out);
        } else {
            // A stinger child stops at `S + active + post-exit`.
            self.seq += 1;
            let stop = play.origin.saturating_add(play.active).saturating_add(play.post_exit);
            self.pending.push(Pending { due: stop.max(now), seq: self.seq, playing, emitter, kind: PendingKind::MusicStop { instance, occurrence, fade_ms: 0.0, curve: CurveShape::Linear } });
        }
    }

    /// Book what follows the current segment: the node's next segment at
    /// the current one's exit, with the rule between them deciding the
    /// source fade (out from `exit + offset − 48·time`), the post-exit tail,
    /// the destination fade-in and the pre-entry pickup (music-runtime.md
    /// "Playlist seams"); when the node is exhausted, the instance ends
    /// after the post-exit.
    fn plan_next(&mut self, graph: &WwiseGraph, instance: u64, now: u64, out: &mut Vec<WwiseOutput>) {
        let Some(inst) = self.music.get_mut(&instance) else { return };
        let Some(current) = inst.current else { return };
        let (playing, emitter) = (inst.playing, inst.emitter);
        let next = next_segment(&mut inst.node, &mut self.rng);
        let rules = music_rules(graph, &inst.node);
        let exit = current.origin.saturating_add(current.active);
        let Some(next) = next else {
            self.seq += 1;
            let end = exit.saturating_add(current.post_exit);
            self.pending.push(Pending { due: end.max(now), seq: self.seq, playing, emitter, kind: PendingKind::MusicEnd { instance } });
            return;
        };
        let rule = find_rule(&rules, &[current.segment], &[next]).cloned();
        self.transition(graph, instance, current, next, exit, rule.as_ref(), 0, now, out);
    }

    /// Hand over from `current` to `next` at sync frame `sync`: the source
    /// fade or cut, and the destination booking.
    #[allow(clippy::too_many_arguments)]
    fn transition(&mut self, graph: &WwiseGraph, instance: u64, current: SegmentPlay, next: u32, sync: u64, rule: Option<&TransitionRule>, entry_offset: u64, now: u64, out: &mut Vec<WwiseOutput>) {
        let Some(inst) = self.music.get(&instance) else { return };
        let (playing, emitter) = (inst.playing, inst.emitter);
        // A rule with a bridge segment plays two legs (music-runtime.md
        // "Intermediate segment", `0x14138B850`): current → bridge at the
        // rule's sync point, taking the rule's source fade and post-exit
        // and the bridge object's fade-in and pre-entry; then bridge →
        // destination at the bridge's exit, taking the bridge object's
        // fade-out and post-exit and the rule's destination side.
        if let Some(r) = rule
            && let Some(obj) = r.transition_object.as_ref().filter(|o| o.segment_id != 0)
            && graph.find(obj.segment_id, Some(current.bank), HircObject::as_music_segment).is_some()
        {
            let mut first = r.clone();
            first.transition_object = None;
            first.destination_fade = obj.fade_in;
            first.play_pre_entry = obj.play_pre_entry;
            first.entry = EntryType::EntryMarker;
            let mut second = r.clone();
            second.transition_object = None;
            second.source_fade = obj.fade_out;
            second.play_post_exit = obj.play_post_exit;
            self.transition(graph, instance, current, obj.segment_id, sync, Some(&first), 0, now, out);
            let booked = self.music.get(&instance).and_then(|m| m.next).filter(|n| n.segment == obj.segment_id);
            if let Some(bridge) = booked
                && let Some(inst) = self.music.get_mut(&instance)
            {
                inst.bridge = Some(BridgeLeg { occurrence: bridge.occurrence, next, rule: second, entry_offset });
            }
            self.note(playing, ActionReport { action_id: 0, kind: "music transition".into(), target: next, outcome: ActionOutcome::Executed, detail: format!("through bridge segment {}", obj.segment_id) });
            return;
        }
        let per_ms = i64::from(MIX_RATE / 1000);
        // Source: a positive fade starts at `sync + offset − 48·time`,
        // clamped to the segment's start; without one the source is cut at
        // the sync point unless the rule lets its post-exit play.
        match rule {
            Some(r) if r.source_fade.time_ms > 0 => {
                let start = (sync as i64 + i64::from(r.source_fade.offset_ms) * per_ms - i64::from(r.source_fade.time_ms) * per_ms).max(current.origin as i64).max(now as i64);
                self.seq += 1;
                let (fade_ms, curve) = fade_of(&r.source_fade);
                self.pending.push(Pending { due: start as u64, seq: self.seq, playing, emitter, kind: PendingKind::MusicStop { instance, occurrence: current.occurrence, fade_ms, curve } });
            }
            _ if !rule.is_none_or(|r| r.play_post_exit) || sync < current.origin.saturating_add(current.active) => {
                self.seq += 1;
                self.pending.push(Pending { due: sync.max(now), seq: self.seq, playing, emitter, kind: PendingKind::MusicStop { instance, occurrence: current.occurrence, fade_ms: 0.0, curve: CurveShape::Linear } });
            }
            // No rule, or post-exit permitted at the exit: the tail plays out.
            _ => {}
        }
        if rule.is_some_and(|r| r.transition_object.as_ref().is_some_and(|o| o.segment_id != 0)) {
            // Only a bridge that is in no loaded bank reaches here.
            self.note(playing, ActionReport { action_id: 0, kind: "music transition".into(), target: next, outcome: ActionOutcome::MissingTarget, detail: "the rule's bridge segment is in no loaded bank: the transition goes straight to the destination".into() });
        }
        let pre_entry = rule.is_some_and(|r| r.play_pre_entry);
        let (fade_in_ms, fade_curve) = rule.map_or((0.0, CurveShape::Linear), |r| fade_of(&r.destination_fade));
        if self.book_segment(graph, instance, next, sync, entry_offset, pre_entry, fade_in_ms, fade_curve, false, false, now).is_none() {
            if let Some(music_playing) = self.music.get(&instance).map(|m| m.playing) {
                self.note(music_playing, ActionReport { action_id: 0, kind: "music".into(), target: next, outcome: ActionOutcome::MissingTarget, detail: format!("segment {next} is in no loaded bank") });
            }
            let _ = out;
            self.seq += 1;
            let end = current.origin.saturating_add(current.active).saturating_add(current.post_exit);
            self.pending.push(Pending { due: end.max(now), seq: self.seq, playing, emitter, kind: PendingKind::MusicEnd { instance } });
        }
    }

    /// Start one segment occurrence's tracks: the clips of each track's
    /// chosen subtrack, timed from the occurrence's entry (music-runtime.md
    /// steps 1–4). Clips before the entry play only when pre-entry is
    /// permitted (else the clip is entered at the entry); each music voice
    /// carries its clip's automation.
    #[allow(clippy::too_many_arguments)]
    fn start_segment(&mut self, graph: &WwiseGraph, instance: u64, playing: RequestId, emitter: OwnerId, play: &SegmentPlay, path: Vec<u32>, now: u64, out: &mut Vec<WwiseOutput>) {
        let segment = play.segment;
        let Some((seg_bank, seg)) = graph.find(segment, Some(play.bank), HircObject::as_music_segment) else {
            self.note(playing, ActionReport { action_id: 0, kind: "music".into(), target: segment, outcome: ActionOutcome::MissingTarget, detail: format!("segment {segment} is in no loaded bank") });
            return;
        };
        let timing = segment_timing(seg);
        let entry = timing.entry_ms + play.entry_offset as f64 * 1000.0 / f64::from(MIX_RATE);
        let mut notes = Vec::new();
        let mut seg_path = path;
        seg_path.push(segment);
        for &track_id in &seg.node.children {
            let Some((track_bank, track)) = graph.find(track_id, Some(seg_bank), HircObject::as_music_track) else {
                notes.push(format!("track {track_id} is in no loaded bank"));
                continue;
            };
            let count = track.subtrack_count.unwrap_or(1).max(1);
            let key = (track_id, Some(emitter));
            let subtrack = match track.track_type {
                MusicTrackType::Normal => 0,
                MusicTrackType::Random => self.rng.draw() % count,
                MusicTrackType::Sequence => {
                    let step = self.track_steps.entry(key).or_insert(0);
                    let s = *step % count;
                    *step = step.wrapping_add(1);
                    s
                }
                other => {
                    notes.push(format!("track {track_id}: {other:?} subtracks play subtrack 0"));
                    0
                }
            };
            for (clip_index, clip) in track.clips.iter().enumerate().filter(|(_, c)| c.subtrack == subtrack) {
                if clip.source_id == 0 {
                    // A deliberately silent clip: never the first WEM.
                    continue;
                }
                let Some(source) = track.sources.iter().find(|s| s.source_id == clip.source_id) else {
                    notes.push(format!("track {track_id}: clip source {} has no source record", clip.source_id));
                    continue;
                };
                let clip_length = clip.source_duration_ms + clip.end_trim_ms - clip.begin_trim_ms;
                if !(clip_length > 0.0 && clip.source_duration_ms > 0.0) {
                    continue;
                }
                // Relative to the entry: negative is pre-entry material.
                let start = clip.play_at_ms + clip.begin_trim_ms - entry;
                if start + clip_length <= 0.0 {
                    continue;
                }
                // Where the clip begins on the mix clock; what of it is
                // already past (before the entry without pre-entry, or
                // before now).
                let clip_origin = play.origin as i64 + signed_ms_frames(start);
                let earliest = if play.pre_entry || start >= 0.0 { clip_origin } else { play.origin as i64 };
                let begin = earliest.max(now as i64);
                let skipped_frames = (begin - clip_origin).max(0) as u64;
                let skipped = skipped_frames as f64 * 1000.0 / f64::from(MIX_RATE);
                if skipped >= clip_length {
                    continue;
                }
                let offset = (clip.begin_trim_ms + skipped).rem_euclid(clip.source_duration_ms);
                let remaining = clip_length - skipped;
                let loops = if offset + remaining > clip.source_duration_ms + 0.5 { LoopCount::Infinite } else { LoopCount::Plays(1) };
                let media = match self.media_for(graph, playing, track_bank, source, false) {
                    Ok(m) => m,
                    Err((_, detail)) => {
                        notes.push(detail);
                        continue;
                    }
                };
                // stingers-automation.md: keys in seconds × 48,000, rounded
                // ties away from zero; the clip start is the origin.
                let automation: Vec<(AutomationKind, Vec<GraphPoint>)> = track
                    .automation
                    .iter()
                    .filter(|a| a.clip_index as usize == clip_index)
                    .map(|a| (a.kind, a.points.iter().map(|p| GraphPoint { from: (f64::from(p.from) * f64::from(MIX_RATE)).round() as f32, to: p.to, interpolation: p.interpolation }).collect()))
                    .collect();
                let mut track_path = seg_path.clone();
                track_path.push(track_id);
                // A clip bound to fade-in automation aligns its start to a
                // 1,024-frame boundary, moving its source seek with it
                // (stingers-automation.md "Binding and lifecycle" #4,
                // `0x141379F10`).
                let mut at_frame = begin.max(0) as u64;
                let mut offset = offset;
                let mut stop_after = ms_frames(remaining).max(1);
                if automation.iter().any(|(kind, _)| matches!(kind, AutomationKind::FadeIn)) {
                    let trim_frames = ms_frames(offset);
                    let mut shift = fade_in_alignment(at_frame, trim_frames, trim_frames > 0, matches!(source.location(), MediaLocation::Prefetch { .. }));
                    // Native offsets count from the current block, never
                    // negative; a post landing inside a block cannot start
                    // before now, so it takes the next boundary instead.
                    if shift < 0 && at_frame.saturating_add_signed(shift) < now {
                        shift += 1024;
                    }
                    if shift != 0 {
                        at_frame = at_frame.saturating_add_signed(shift);
                        offset = (offset + shift as f64 * 1000.0 / f64::from(MIX_RATE)).max(0.0);
                        // The clip's end stays where it was.
                        stop_after = stop_after.saturating_add_signed(-shift).max(1);
                    }
                }
                let plan = VoiceStartPlan {
                    playing,
                    emitter,
                    node: track_id,
                    media,
                    outro: None,
                    loop_from_start: true,
                    at_frame,
                    source_start_ms: offset,
                    stop_after_frames: Some(stop_after),
                    loops,
                    fade_ms: play.fade_in_ms,
                    curve: play.fade_curve,
                    path: track_path,
                    layer: None,
                    instance: Some(instance),
                    apply_limit: false,
                    music: Some(MusicVoice { occurrence: play.occurrence, clip_origin, automation }),
                };
                if let Err((_, detail)) = self.start_voice(graph, plan, out) {
                    notes.push(detail);
                }
            }
        }
        self.note(playing, ActionReport { action_id: 0, kind: if play.stinger { "music stinger".into() } else { "music segment".into() }, target: segment, outcome: if notes.is_empty() { ActionOutcome::Executed } else { ActionOutcome::Approximated }, detail: notes.join("; ") });
    }

    /// A music instance has nothing more to play.
    fn music_finish(&mut self, instance: u64, out: &mut Vec<WwiseOutput>) {
        let Some(inst) = self.music.get_mut(&instance) else { return };
        if inst.finished || inst.stopped {
            return;
        }
        inst.finished = true;
        let playing = inst.playing;
        self.instance_done(playing, out);
    }

    /// Fade out one segment occurrence's voices.
    fn stop_occurrence(&mut self, occurrence: u64, fade_ms: f32, curve: CurveShape, out: &mut Vec<WwiseOutput>) {
        let keys: Vec<VoiceKey> = self.voices.iter().filter(|(_, v)| v.music.as_ref().is_some_and(|m| m.occurrence == occurrence)).map(|(&k, _)| k).collect();
        for k in keys {
            self.stop_voice(k, fade_ms, curve, out);
        }
    }

    /// A music switch's child changed: transition from the playing segment
    /// to the new child's first segment at the rule's sync point, measured
    /// from the current position (music-runtime.md "Synchronization
    /// boundaries", "Switch seams"); the old booking is dropped. When the
    /// playing segment cannot supply the rule's sync point in what is left
    /// of it and the old branch has its next segment booked, the switch is
    /// released and tried again when that next window starts (the planner
    /// `0x14138D330` releases the proposed transition, advances the
    /// schedule window and loops, with a 64-attempt guard: music-runtime.md
    /// "A rule can match without a usable sync point"). Past the guard, or
    /// with no next window, the source's exit is the sync point (the
    /// default-rule path).
    #[allow(clippy::too_many_arguments)]
    fn switch_music(&mut self, graph: &WwiseGraph, instance: u64, switch_id: u32, bank: u32, old_child: Option<u32>, new_child: Option<u32>, now: u64, out: &mut Vec<WwiseOutput>) {
        let Some(inst) = self.music.get(&instance) else { return };
        let emitter = inst.emitter;
        let current = inst.current;
        let next_window = inst.next.filter(|n| !n.stinger);
        let attempts = inst.deferred_switch.unwrap_or(0);
        let booked = inst.next.map(|n| n.occurrence);
        let mut node = new_child.and_then(|c| self.music_node(graph, c, Some(bank), emitter)).map(Box::new);
        let first = node.as_mut().and_then(|n| next_segment(n, &mut self.rng));
        // The rule and the source sync point, decided before anything of the
        // old branch is dropped.
        let mut plan = None;
        if let (Some(current), Some(first)) = (current, first) {
            let rules = graph.find(switch_id, Some(bank), HircObject::as_music_switch).map(|(_, s)| s.rules.clone()).unwrap_or_default();
            let mut sources = vec![current.segment];
            sources.extend(old_child);
            let mut destinations = vec![first];
            destinations.extend(new_child);
            let rule = find_rule(&rules, &sources, &destinations).cloned();
            let Some((_, seg)) = graph.find(current.segment, Some(current.bank), HircObject::as_music_segment) else { return };
            let position = now.saturating_sub(current.origin).saturating_add(current.entry_offset);
            let mode = rule.as_ref().map_or(SyncType::ExitMarker, |r| r.sync);
            let meter = meter_of(graph, current.segment, current.bank);
            let found = sync_frames(seg, &meter, mode, position);
            if found.is_none() && next_window.is_some() && attempts < MUSIC_SWITCH_ATTEMPTS {
                // Release the proposal; the next window tries again.
                if let Some(inst) = self.music.get_mut(&instance) {
                    inst.deferred_switch = Some(attempts + 1);
                }
                let playing = self.music.get(&instance).map(|m| m.playing);
                if let Some(playing) = playing {
                    self.note(playing, ActionReport { action_id: 0, kind: "music switch".into(), target: first, outcome: ActionOutcome::Scheduled { due_frame: next_window.map_or(now, |n| n.origin) }, detail: format!("no {mode:?} sync point left in segment {}: retried in the next window (attempt {})", current.segment, attempts + 1) });
                }
                return;
            }
            let sync_rel = found.unwrap_or_else(|| segment_timing(seg).active);
            plan = Some((current, first, rule, sync_rel));
        }
        if let Some(inst) = self.music.get_mut(&instance) {
            inst.node = MusicNode::Switch { id: switch_id, bank, child_id: new_child, child: node };
            inst.next = None;
            inst.bridge = None;
            inst.deferred_switch = None;
        }
        // Drop what the old branch booked.
        self.pending.retain(|p| match p.kind {
            PendingKind::MusicStart { instance: i, occurrence } => !(i == instance && Some(occurrence) == booked),
            PendingKind::MusicEnd { instance: i } => i != instance,
            PendingKind::MusicStop { instance: i, occurrence, .. } => !(i == instance && current.is_some_and(|c| c.occurrence == occurrence)),
            _ => true,
        });
        let Some(current) = current else {
            // Nothing entered yet: the new branch starts now.
            match first {
                Some(first) => {
                    let _ = self.book_segment(graph, instance, first, now, 0, false, 0.0, CurveShape::Linear, false, false, now);
                }
                None => self.music_finish(instance, out),
            }
            return;
        };
        let Some((current, first, rule, sync_rel)) = plan else {
            // An empty branch: the current segment stops at once.
            self.stop_occurrence(current.occurrence, 0.0, CurveShape::Linear, out);
            self.music_finish(instance, out);
            return;
        };
        let sync = current.origin.saturating_add(sync_rel.saturating_sub(current.entry_offset));
        // Destination entry (music-runtime.md, destination modes 0–3).
        let entry_offset = match (rule.as_ref().map(|r| r.entry), graph.find(first, None, HircObject::as_music_segment)) {
            (Some(EntryType::SameTime), Some((_, dest))) => {
                let active = segment_timing(dest).active;
                if active == 0 { 0 } else { sync_rel % active }
            }
            (Some(EntryType::RandomMarker | EntryType::RandomUserMarker), Some((_, dest))) => {
                let user = rule.as_ref().is_some_and(|r| r.entry == EntryType::RandomUserMarker);
                random_marker(dest, user, &mut self.rng)
            }
            _ => 0,
        };
        self.transition(graph, instance, current, first, sync.max(now), rule.as_ref(), entry_offset, now, out);
    }

    /// A switch released for want of a sync point, tried again as the next
    /// window starts: the switch's child for the arguments now (a value
    /// that went back to the playing child cancels it).
    fn retry_music_switch(&mut self, graph: &WwiseGraph, instance: u64, now: u64, out: &mut Vec<WwiseOutput>) {
        let Some(inst) = self.music.get(&instance) else { return };
        if inst.deferred_switch.is_none() || inst.stopped || inst.finished {
            return;
        }
        let emitter = inst.emitter;
        let MusicNode::Switch { id: switch_id, bank, child_id, .. } = &inst.node else { return };
        let (switch_id, bank, playing_child) = (*switch_id, *bank, *child_id);
        let wanted = self.music_switch_child(graph, switch_id, Some(bank), emitter);
        if wanted == playing_child {
            if let Some(inst) = self.music.get_mut(&instance) {
                inst.deferred_switch = None;
            }
            return;
        }
        self.switch_music(graph, instance, switch_id, bank, playing_child, wanted, now, out);
    }

    /// Deliver a trigger to the music instances (on `scope`'s emitter when
    /// set): resolve its stinger against the playing segment's hierarchy,
    /// the nearest declaration winning; suppress a repeat while `now ≤
    /// prior S + repeat_ms·48`; find the host sync point `S` no earlier than
    /// `now + lead` (the target's pickup); when the segment cannot supply
    /// one and the row's lookahead is 1, try the booked next segment once;
    /// book the target to enter at `S` with pre-entry, stopping at
    /// `S + active + post-exit` (stingers-automation.md).
    fn trigger(&mut self, trigger: u32, scope: Option<OwnerId>, now: u64, out: &mut Vec<WwiseOutput>) -> (usize, Vec<String>) {
        let Some(graph) = self.graph().cloned() else { return (0, Vec::new()) };
        let _ = out;
        let mut booked = 0;
        let mut notes = Vec::new();
        let instances: Vec<u64> = self.music.iter().filter(|(_, m)| !m.stopped && !m.finished && scope.is_none_or(|e| m.emitter == e)).map(|(&k, _)| k).collect();
        for id in instances {
            let Some(inst) = self.music.get(&id) else { continue };
            let Some(host) = inst.current else { continue };
            let next = inst.next;
            let Some(row) = stinger_for(&graph, host.segment, &inst.path, trigger) else { continue };
            if row.segment_id == 0 {
                continue;
            }
            let per_ms = u64::from(MIX_RATE / 1000);
            if let Some(&prior) = inst.stingers.get(&trigger)
                && now <= prior.saturating_add(u64::try_from(row.dont_repeat_ms.max(0)).unwrap_or(0).saturating_mul(per_ms))
            {
                notes.push(format!("trigger {trigger}: suppressed as a repeat"));
                continue;
            }
            let Some((target_bank, target)) = graph.find(row.segment_id, Some(host.bank), HircObject::as_music_segment) else {
                notes.push(format!("stinger target segment {} is in no loaded bank", row.segment_id));
                continue;
            };
            let lead = pickup_lead(&graph, target_bank, target, 0);
            let Some((_, host_seg)) = graph.find(host.segment, Some(host.bank), HircObject::as_music_segment) else { continue };
            let meter = meter_of(&graph, host.segment, host.bank);
            let min = now.saturating_add(lead).saturating_sub(host.origin).saturating_add(host.entry_offset);
            let sync = match sync_frames(host_seg, &meter, row.sync_play_at, min) {
                Some(rel) => Some(host.origin.saturating_add(rel.saturating_sub(host.entry_offset))),
                None if row.segment_lookahead == 1 => next.and_then(|n| {
                    let (_, seg) = graph.find(n.segment, Some(n.bank), HircObject::as_music_segment)?;
                    let meter = meter_of(&graph, n.segment, n.bank);
                    let min = now.saturating_add(lead).saturating_sub(n.origin);
                    sync_frames(seg, &meter, row.sync_play_at, min).map(|rel| n.origin.saturating_add(rel))
                }),
                None => None,
            };
            let Some(sync) = sync else {
                notes.push(format!("trigger {trigger}: no sync point in the playing segment{}", if row.segment_lookahead == 1 { " or the next" } else { "" }));
                continue;
            };
            if let Some(inst) = self.music.get_mut(&id) {
                inst.stingers.insert(trigger, sync);
            }
            if self.book_segment(&graph, id, row.segment_id, sync, 0, true, 0.0, CurveShape::Linear, true, false, now).is_some() {
                booked += 1;
            }
        }
        (booked, notes)
    }

    /// An instance (continuous or music) finished: its post may be done.
    fn instance_done(&mut self, playing: RequestId, out: &mut Vec<WwiseOutput>) {
        if let Some(p) = self.posts.get_mut(&playing) {
            p.instances = p.instances.saturating_sub(1);
        }
        self.check_post(playing, out);
    }

    // ---- Controls --------------------------------------------------------

    /// Set a switch on an emitter (`Some`) or globally; continuous switch
    /// containers and music switches following the group re-evaluate.
    pub fn set_switch(&mut self, owner: Option<OwnerId>, group: u32, value: u32, now: u64, out: &mut Vec<WwiseOutput>) {
        match owner {
            Some(o) => {
                self.switches.insert((o, group), value);
                // The game toggles the emitter's player flag (`0x2`) in the
                // same call that sets this switch (`0x14034B210`; research
                // wave 9, g0:44), so the switch is the flag.
                if group == hash_name("player_type") {
                    self.emitter_state.entry(o).or_default().player = value == hash_name("player");
                }
            }
            None => {
                self.global_switches.insert(group, value);
            }
        }
        self.reevaluate(SwitchGroupType::Switch, group, owner, now, out);
    }

    /// Set a state (global). Nodes and buses following the group move to
    /// the new state's properties over the `STMG` transition time (a
    /// directed pair first, else the group's default: controls.md "State
    /// transitions"); switch containers and music switches re-evaluate at
    /// once. Returns the transition time in milliseconds. A group the Init
    /// bank does not register is accepted and noted (controls.md: "an
    /// accepted setter alone is insufficient evidence").
    pub fn set_state(&mut self, group: u32, value: u32, now: u64, out: &mut Vec<WwiseOutput>) -> u32 {
        let previous = self.states.get(&group).copied().unwrap_or(0);
        self.states.insert(group, value);
        let (ms, unknown) = {
            let settings = self.graph().and_then(|g| g.settings.as_ref());
            (settings.and_then(|s| s.state_group(group)).map_or(0, |g| g.transition_ms(previous, value)), settings.is_some_and(|s| s.state_group(group).is_none()))
        };
        if unknown {
            self.notice(format!("state group {group} is not registered by the Init bank; the change is kept"));
        }
        if previous != value {
            let from = self.state_changes.get(&group).filter(|c| c.elapsed < c.ticks).map_or(previous, |c| if c.t() < 0.5 { c.from } else { c.to });
            let from_converted = self.state_changes.contains_key(&group);
            let ticks = super::curves::transition_ticks(ms as f32);
            if ticks == 0 {
                self.state_changes.remove(&group);
            } else {
                self.state_changes.insert(group, StateChange { from, to: value, ticks, elapsed: 0, from_converted });
            }
        }
        self.reevaluate(SwitchGroupType::State, group, None, now, out);
        ms
    }

    fn notice(&mut self, text: String) {
        if self.notices.len() >= self.config.reports.max(1) {
            self.notices.pop_front();
        }
        self.notices.push_back(text);
    }

    /// Middleware notices, oldest first.
    pub fn notices(&self) -> impl Iterator<Item = &String> {
        self.notices.iter()
    }

    /// An emitter's distance from the listener (world units), for its
    /// voices' attenuation and priority offset.
    pub fn set_emitter_distance(&mut self, emitter: OwnerId, distance: f32) {
        if distance.is_finite() {
            self.distances.insert(emitter, distance.max(0.0));
        }
    }

    /// Set an emitter's obstruction and occlusion controls (`0` none … `1`
    /// full). H4 `0x14034F230` / H2AMP `0x14034C3E0` hand the game wrapper
    /// the exclusion-based Q first and the obstruction-based Q second, and
    /// `0x14034B5C0` / `0x140348770` swap them back for
    /// `SetObjectObstructionAndOcclusion` (acoustic-dsp.md §4): the net
    /// effect is obstruction to obstruction, occlusion to occlusion, which
    /// is what this takes: the world's `VoiceSpatial::obstruction` (the
    /// direct loss, the obstruction-based Q) and `VoiceSpatial::occlusion`
    /// (the reverb loss, the exclusion-based Q), each already through its
    /// curve with door occlusion folded in once (acoustic-dsp.md §2), so
    /// neither is combined with the other here. The ENVS curves turn them
    /// into volume and LPF controls in [`Self::voice_spatial`]. Both zero
    /// clears the entry.
    ///
    /// The first call marks the emitter "has obstruction/occlusion" (flag
    /// `0x40`, written by `0x14034B5C0` with `+44 = max(obstruction,
    /// occlusion)` and never cleared there): from then on the
    /// speaker-matrix callback scales its game-aux send by `1 − max(…)`
    /// ([`Self::voice_spatial`]; research wave 9, g0:44).
    pub fn set_emitter_obstruction(&mut self, emitter: OwnerId, obstruction: f32, occlusion: f32) {
        let clean = |x: f32| if x.is_finite() { x.clamp(0.0, 1.0) } else { 0.0 };
        let (o, c) = (clean(obstruction), clean(occlusion));
        self.emitter_state.entry(emitter).or_default().obs_occ_set = true;
        if o == 0.0 && c == 0.0 {
            self.obstruction.remove(&emitter);
        } else {
            self.obstruction.insert(emitter, (o, c));
        }
    }

    /// Register an emitter's game-defined auxiliary sends (`Some`) or
    /// publish the shared list (`None`): `(aux bus id, send level)` pairs,
    /// replacing the previous set (integration.md #14: "keep last-applied
    /// emitter sends").
    ///
    /// The shared list is the aux prep's (H4 `0x14034D1D0`, H2AMP
    /// `0x14034A380`), published once per world update. Publishing it is
    /// that update's emitter refresh (H2AMP `0x1403473ba`, the body the
    /// relic probe executes; h2amp-relic-emitter-refresh.md): every emitter
    /// whose play count is above 0 now — a post on it is live
    /// ([`Self::emitter_playing`]) — registers the list as its own rows. An
    /// emitter with a count of 0 keeps the rows it last registered, so a
    /// post that wakes it plays on those stale rows until the next
    /// publication refreshes it (the probe: the dormant player emitter
    /// kept hallway `1.0` while the ordinary one reached cave `0.5` /
    /// hallway `0.5`, and on resuming took cave `0.75` / hallway `0.25` at
    /// the next refresh). An emitter that never registered rows reads the
    /// shared list ([`Self::aux_sends`]) — `[inferred]`: the probe's
    /// emitters were registered before the handoff; what a fresh emitter's
    /// record holds before its first refresh was not traced.
    ///
    /// Aux bus ids are the lowercase FNV-1 32 of the environment's name
    /// (`GetIDFromString` `0x141390470`; FNV-1("a11_hallway") = 632662379),
    /// which the world computes. Publishing marks the covered emitters'
    /// sends as set (the game's `0x400`, set on every live emitter right
    /// after `SetGameObjectAuxSendValues` in `0x14034A050`, even for a
    /// count of 0): the speaker-matrix callback applies from then on
    /// ([`Self::voice_spatial`]; research wave 9, g0:44 / g0:78). An
    /// empty shared list clears it (dry); an empty emitter list registers
    /// that emitter dry.
    pub fn set_aux_sends(&mut self, owner: Option<OwnerId>, sends: Vec<(u32, f32)>) {
        match owner {
            None => {
                self.aux_published = true;
                // The emitter refresh: only emitters with a live post.
                let playing: HashSet<OwnerId> = self.posts.values().map(|p| p.emitter).collect();
                for emitter in playing {
                    self.aux_sends.insert(Some(emitter), sends.clone());
                }
                if sends.is_empty() {
                    self.aux_sends.remove(&None);
                } else {
                    self.aux_sends.insert(None, sends);
                }
            }
            Some(o) => {
                self.emitter_state.entry(o).or_default().own_sends = true;
                self.aux_sends.insert(Some(o), sends);
            }
        }
    }

    /// Whether `emitter`'s play count is above 0: a post on it is live
    /// (the emitter refresh's gate, h2amp-relic-emitter-refresh.md).
    pub fn emitter_playing(&self, emitter: OwnerId) -> bool {
        self.posts.values().any(|p| p.emitter == emitter)
    }

    /// `emitter`'s send rows as its voices send them now
    /// ([`Self::aux_sends`]), one level per bus: rows naming the same bus
    /// add (two slots, one mixer: h2amp-rooms.md), rows with bus 0 or a
    /// level that is not positive and finite are dropped. The session
    /// gives each of the emitter's voices these levels as its own send
    /// gains into the shared rooms (Wwise's per-object aux send levels into
    /// shared aux buses).
    pub fn emitter_aux_levels(&self, emitter: OwnerId) -> Vec<(u32, f32)> {
        per_bus_levels(self.aux_sends(emitter))
    }

    /// The registered auxiliary bus with the strongest send across every
    /// emitter and the listener: the room the session's single reverb
    /// stands in for (one shared return per bus: h2amp-scene.md).
    pub fn dominant_aux_bus(&self) -> Option<(u32, f32)> {
        self.aux_sends.values().flatten().copied().filter(|&(bus, level)| bus != 0 && level > 0.0).fold(None, |best: Option<(u32, f32)>, (bus, level)| match best {
            Some((_, l)) if l >= level => best,
            _ => Some((bus, level)),
        })
    }

    /// The world's auxiliary rooms: each bus with its send level, strongest
    /// first (ties to the lower id): the shared list's rows (the shared
    /// return each bus feeds: h2amp-transitions.md, the listener's outpost
    /// 0.75 / cave 0.25 pair feeding two buses at once; valhalla-rooms.md
    /// #2, the hallway row ramping on its own bus) together with the rows
    /// registered on every emitter whose play count is above 0, the
    /// strongest level per bus. Rows naming the same bus add. A dormant
    /// emitter's stale rows hold no room until a post wakes it (silent,
    /// they feed nothing); once it plays they are among these.
    ///
    /// Every bus listed is a room of its own, however many there are: the
    /// game bounds the rows per game object, not the buses. H4's emitter
    /// refresh (`halo4_tag_test` `0x14034A050`, decompiled 2026-12-17)
    /// gives each live game object either the single-bus override
    /// (`dword_144D0F5D0`, count `n2_8`, when the override mode `n2_2` is 2
    /// and the object's `+24` is 1) or the shared list (`qword_144D10410`,
    /// count `n2_7`) through `SetGameObjectAuxSendValues` (`0x141394D00`);
    /// the aux prep `0x14034D1D0` fills the shared list with one `(bus,
    /// wet × slot gain)` row per environment slot, in slot order, and sets
    /// its count to 2 when any bus id is nonzero, else 0. H2AMP's
    /// (`halo2a_tag_test` `0x1403471F0` → `0x1413923B0`, the same two
    /// calls at `0x14034743C` / `0x14034745F`) is the same. Each
    /// game-defined aux bus is its own Wwise mix with its own effect
    /// instance, created on demand; a dormant object keeps its last rows
    /// and the override names a bus of its own, so more than two buses can
    /// ring at once, and an outgoing bus's tail rings beside the new ones.
    /// The session gives each a reverb slot (`WorldReverb::make_room_for`);
    /// every voice sends into the slots at its own emitter's levels
    /// ([`Self::emitter_aux_levels`]).
    pub fn aux_rooms(&self) -> Vec<(u32, f32)> {
        let mut rooms = per_bus_levels(self.aux_sends.get(&None).map_or(&[], Vec::as_slice));
        for (owner, rows) in &self.aux_sends {
            let Some(emitter) = owner else { continue };
            if !self.emitter_playing(*emitter) {
                continue;
            }
            for (bus, level) in per_bus_levels(rows) {
                match rooms.iter_mut().find(|(b, _)| *b == bus) {
                    Some((_, l)) => *l = l.max(level),
                    None => rooms.push((bus, level)),
                }
            }
        }
        rooms.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        rooms
    }

    /// Name the title whose speaker-matrix callback runs (research wave 9,
    /// g0:44): H2AMP's (`0x1403496A0`) scales the user-defined aux send as
    /// well as the game-defined one; every other title runs H4's
    /// (`0x14034C500`, game-defined only).
    pub fn set_game(&mut self, game: GameId) {
        self.h2amp = game == GameId::Halo2Amp;
    }

    /// The aux prep's player wet scalar, `g_player_wet_scalar` (H4
    /// `0x14223EE24`, H2AMP `n1065353216_4`): the largest `Player wet mix
    /// value` of the two environment slots when above 0, else 1
    /// (`0x14034D1D0` / `0x14034A380`). It is not a send level: the
    /// speaker-matrix callback multiplies the game-aux output of player
    /// emitters by it ([`Self::voice_spatial`]; research wave 9, g0:78 (b)).
    /// A value that is not finite or not above 0 is 1.
    pub fn set_player_wet_scalar(&mut self, scalar: f32) {
        self.player_wet_scalar = if scalar.is_finite() && scalar > 0.0 { scalar } else { 1.0 };
    }

    /// The player wet scalar now ([`Self::set_player_wet_scalar`]).
    pub fn player_wet_scalar(&self) -> f32 {
        self.player_wet_scalar
    }

    /// Set an emitter's player flag (`0x2`) directly. The `player_type`
    /// switch sets it too ([`Self::set_switch`]); the last call wins.
    pub fn set_emitter_player(&mut self, emitter: OwnerId, player: bool) {
        self.emitter_state.entry(emitter).or_default().player = player;
    }

    /// Mark an emitter as playing a `radio combo voice` sound (flag
    /// `0x100`, `0x14034BEC0`): the speaker-matrix callback's rear gain then
    /// takes [`radio_combo_fade`] of its listener distance.
    pub fn set_emitter_radio_combo(&mut self, emitter: OwnerId, radio_combo: bool) {
        self.emitter_state.entry(emitter).or_default().radio_combo = radio_combo;
    }

    /// The auxiliary sends an emitter's voices send on: the rows registered
    /// on it (stale while it was dormant: [`Self::set_aux_sends`]), else,
    /// for an emitter that never registered any, the shared list.
    pub fn aux_sends(&self, owner: OwnerId) -> &[(u32, f32)] {
        self.aux_sends.get(&Some(owner)).or_else(|| self.aux_sends.get(&None)).map_or(&[], Vec::as_slice)
    }

    /// A parameter's Init default (`STMG`), if the Init bank is loaded.
    pub fn parameter_default(&self, parameter: u32) -> Option<f32> {
        self.mix_graph().and_then(|g| g.settings.as_ref()).and_then(|s| s.parameter_default(parameter))
    }

    /// Set a game parameter on an emitter (`Some`) or globally, ramping from
    /// its current value over `ramp_ms` (an unset parameter takes the value
    /// at once).
    pub fn set_game_parameter(&mut self, owner: Option<OwnerId>, parameter: u32, value: f32, ramp_ms: f32) {
        // A new value ramps from what was heard before it: the global value
        // (an object's first value), else the Init default.
        let heard = self.parameter(parameter, owner).unwrap_or(value);
        let t = match owner {
            Some(o) => self.params_object.entry((o, parameter)).or_insert_with(|| Transition::fixed(heard)),
            None => self.params_global.entry(parameter).or_insert_with(|| Transition::fixed(heard)),
        };
        t.retarget(value, ramp_ms, CurveShape::Linear);
    }

    /// A parameter's value for an emitter: its own, else the global, else
    /// its Init default (controls.md: 581 defaults; an unset parameter is
    /// not "no value").
    /// A game parameter's global value now (the ramp's current value, else
    /// its Init `STMG` default): what a bus or bus-insert plug-in RTPC
    /// reads, buses seeing the global scope only (controls.md #2).
    pub fn global_parameter(&self, parameter: u32) -> Option<f32> {
        self.parameter(parameter, None)
    }

    /// An effect object's RTPC bindings at their game parameters' global
    /// values now: `(plug-in parameter id, value handed to the plug-in)`,
    /// binding order, a binding whose parameter has no value (unset, no
    /// Init default) or whose target is not a plug-in id (past `u16`) left
    /// out. Read in `halo4_tag_test` 2026-12-17:
    ///
    /// - The RTPC manager's notify (`0x1413E18D0`, reached from the set path
    ///   `0x1413E27B0` → `0x1413E07C0`, meter-ducking.md §2) handles a
    ///   plug-in subscription (kind 0) by evaluating that subscription's own
    ///   curve (`0x14137F8C0`; no sum over other bindings) and calling the
    ///   parameter object's vtable +8 with the 16-bit plug-in id, a pointer
    ///   to the float and size 4: for RoomVerb that slot is `0x14145B200`
    ///   (vtable `0x141E93CB0`), the write by id `RoomVerb::set_param`
    ///   ports. Each binding is written in turn; a later one on the same id
    ///   replaces the earlier.
    /// - Scope: a subscriber with no game object (a bus's or share set's
    ///   effect) takes only a global set (`0x1413E18D0` skips an emitter's
    ///   set for it), so the global value applies, as for bus RTPCs
    ///   (controls.md #2).
    /// - Scaling: the curve walker `0x14137F8C0` applies the curve's scaling
    ///   after interpolation; scaling 2 (`CurveScaling::Db`) is Wwise's
    ///   approximate signed log, `±20·log10(1 − |y|)` ideally, `±4096` at or
    ///   past one ([`scaled`], verify88.py `scaled`). The plug-in so
    ///   receives dB for RoomVerb's early (61) and late (62) levels, which
    ///   its write converts to amplitude (wwise-dsp.md §2).
    pub fn effect_rtpc_values(&self, rtpcs: &[blam_tags::audio::wwise::hirc_records::Rtpc]) -> Vec<(u16, f32)> {
        rtpcs
            .iter()
            .filter_map(|r| {
                let id = u16::try_from(r.parameter.0).ok()?;
                let x = self.global_parameter(r.game_parameter_id)?;
                Some((id, scaled(evaluate(&r.points, x), r.scaling)))
            })
            .collect()
    }

    fn parameter(&self, parameter: u32, emitter: Option<OwnerId>) -> Option<f32> {
        emitter.and_then(|e| self.params_object.get(&(e, parameter))).or_else(|| self.params_global.get(&parameter)).map(Transition::value).or_else(|| self.parameter_default(parameter))
    }

    /// Re-evaluate continuous switches and music switches after a change.
    fn reevaluate(&mut self, kind: SwitchGroupType, group: u32, owner: Option<OwnerId>, now: u64, out: &mut Vec<WwiseOutput>) {
        let Some(graph) = self.graph().cloned() else { return };
        // Continuous switch containers (`0x1413FFFD0`).
        let watches: Vec<u64> = self.watches.keys().copied().collect();
        for id in watches {
            let Some(w) = self.watches.get(&id).cloned() else { continue };
            if owner.is_some_and(|o| o != w.emitter) {
                continue;
            }
            let Some((_, c)) = graph.find(w.container, Some(w.bank), HircObject::as_switch) else { continue };
            if c.group_id != group || c.group_type != kind {
                continue;
            }
            let value = self.group_value(c.group_type, c.group_id, w.emitter);
            if value == w.value {
                // An unchanged effective value is ignored (`0x1413FE0B0`).
                continue;
            }
            let old: Vec<u32> = c.package(w.value).or_else(|| c.package(c.default_switch)).map(<[u32]>::to_vec).unwrap_or_default();
            let new: Vec<u32> = c.package(value).or_else(|| c.package(c.default_switch)).map(<[u32]>::to_vec).unwrap_or_default();
            for child in old.iter().filter(|x| !new.contains(*x)) {
                let params = c.child_params.iter().find(|p| p.node_id == *child);
                let stop = params.is_none_or(|p| p.on_switch_mode == OnSwitchMode::Stop);
                // wwise-runtime.md §3 (`0x1413FFFD0`): an outgoing child's
                // pending work is cancelled whatever its mode: delayed Plays
                // under it, and the continuations of continuous containers
                // under it (a play-to-end child is released, not repeated);
                // music under it stops with its voices in Stop mode.
                let under = |id: u32| id == *child || graph.parent_chain(id).contains(child);
                let cancelled: Vec<usize> = self
                    .pending
                    .iter()
                    .enumerate()
                    .filter(|(_, p)| p.playing == w.playing && p.emitter == w.emitter)
                    .filter(|(_, p)| match &p.kind {
                        PendingKind::Action { action, .. } => matches!(action.kind(), ActionKind::Play | ActionKind::PlayAndContinue) && under(action.target_id),
                        _ => false,
                    })
                    .map(|(i, _)| i)
                    .collect();
                for i in cancelled.into_iter().rev() {
                    let p = self.pending.remove(i);
                    self.pending_cancelled(&p, out);
                }
                let continuations: Vec<u64> = self.continuous.iter().filter(|(_, k)| k.playing == w.playing && k.emitter == w.emitter && k.path.contains(child)).map(|(&k, _)| k).collect();
                for id in continuations {
                    self.stop_continuous(id, out);
                }
                if stop {
                    let fade = params.map_or(0.0, |p| p.fade_out_ms.max(0) as f32);
                    let music: Vec<u64> = self.music.iter().filter(|(_, m)| m.playing == w.playing && m.emitter == w.emitter && m.path.contains(child)).map(|(&k, _)| k).collect();
                    for id in music {
                        self.stop_music(id, fade, CurveShape::Linear, out);
                    }
                }
                if stop {
                    let fade = params.map_or(0.0, |p| p.fade_out_ms.max(0) as f32);
                    let keys: Vec<VoiceKey> = self.voices.iter().filter(|(_, v)| v.playing == w.playing && v.emitter == w.emitter && v.lineage.contains(child) && !v.stopping).map(|(&k, _)| k).collect();
                    for k in keys {
                        if let Some(v) = self.voices.get_mut(&k) {
                            v.stopping = true;
                        }
                        out.push(WwiseOutput::Stop { voice: k, fade_ms: fade, curve: CurveShape::Linear });
                    }
                }
            }
            for child in new.iter().filter(|x| !old.contains(*x)) {
                let fade = c.child_params.iter().find(|p| p.node_id == *child).map_or(0.0, |p| p.fade_in_ms.max(0) as f32);
                let mut plays = Vec::new();
                let mut notes = Vec::new();
                let mut missing = false;
                let mut path = w.path.clone();
                self.resolve(&graph, *child, Some(w.bank), w.emitter, &mut path, 1, &mut plays, &mut notes, &mut missing, None);
                for p in plays {
                    if let Playable::Leaf { sound, bank, path, layer } = p {
                        let _ = self.start_sound(&graph, w.playing, w.emitter, sound, bank, path, layer, now, fade, CurveShape::Linear, out);
                    }
                }
            }
            if let Some(w) = self.watches.get_mut(&id) {
                w.value = value;
            }
        }
        // Music switches: a new child takes over through the switch's
        // transition rule at its sync point (music-runtime.md "Switch
        // seams").
        let instances: Vec<u64> = self.music.keys().copied().collect();
        for id in instances {
            let Some(inst) = self.music.get(&id) else { continue };
            if owner.is_some_and(|o| o != inst.emitter) || inst.stopped || inst.finished {
                continue;
            }
            let emitter = inst.emitter;
            let MusicNode::Switch { id: switch_id, bank, child_id, .. } = &inst.node else { continue };
            let (switch_id, bank, current) = (*switch_id, *bank, *child_id);
            let follows = graph.find(switch_id, Some(bank), HircObject::as_music_switch).is_some_and(|(_, s)| s.arguments.iter().any(|a| a.group_id == group && a.group_type == kind));
            if !follows {
                continue;
            }
            let next = self.music_switch_child(&graph, switch_id, Some(bank), emitter);
            if next == current {
                // Back to the playing child: a switch waiting for its window
                // is dropped.
                if let Some(inst) = self.music.get_mut(&id) {
                    inst.deferred_switch = None;
                }
                continue;
            }
            self.switch_music(&graph, id, switch_id, bank, current, next, now, out);
        }
    }

    // ---- Stops ---------------------------------------------------------

    /// Voices an action reaches.
    fn matching(&self, selection: ScopeSelection, target: u32, is_bus: bool, exceptions: &[ActionException], emitter: Option<OwnerId>) -> Vec<VoiceKey> {
        let reaches = |v: &VoiceInfo, id: u32, bus: bool| if bus { v.bus_chain.contains(&id) } else { v.lineage.contains(&id) || v.bus_chain.contains(&id) };
        self.voices
            .iter()
            .filter(|(_, v)| emitter.is_none_or(|e| v.emitter == e))
            .filter(|(_, v)| match selection {
                ScopeSelection::Target => reaches(v, target, is_bus),
                ScopeSelection::All => true,
                ScopeSelection::AllExcept => !exceptions.iter().any(|x| reaches(v, x.id, x.is_bus)),
                _ => false,
            })
            .map(|(&k, _)| k)
            .collect()
    }

    /// Stop, pause or resume the voices an action reaches; a Stop also
    /// cancels pending Play actions and continuations under the target.
    #[allow(clippy::too_many_arguments)]
    fn control_voices(&mut self, kind: ActionKind, selection: ScopeSelection, target: u32, is_bus: bool, exceptions: &[ActionException], emitter: Option<OwnerId>, fade_ms: f32, curve: CurveShape, _now: u64, out: &mut Vec<WwiseOutput>) -> usize {
        let keys = self.matching(selection, target, is_bus, exceptions, emitter);
        for &k in &keys {
            match kind {
                ActionKind::Stop => self.stop_voice(k, fade_ms, curve, out),
                ActionKind::Pause => self.pause_voice(k, true, fade_ms, curve, out),
                _ => self.pause_voice(k, false, fade_ms, curve, out),
            }
        }
        if kind == ActionKind::Stop {
            let graph = self.graph().cloned();
            let under = |id: u32| match selection {
                ScopeSelection::Target => id == target || graph.as_ref().is_some_and(|g| g.parent_chain(id).contains(&target)),
                ScopeSelection::All => true,
                ScopeSelection::AllExcept => !exceptions.iter().any(|x| x.id == id),
                _ => false,
            };
            let cancelled: Vec<usize> = self
                .pending
                .iter()
                .enumerate()
                .filter(|(_, p)| emitter.is_none_or(|e| p.emitter == e))
                .filter(|(_, p)| match &p.kind {
                    PendingKind::Action { action, .. } => matches!(action.kind(), ActionKind::Play | ActionKind::PlayAndContinue) && under(action.target_id),
                    _ => false,
                })
                .map(|(i, _)| i)
                .collect();
            for i in cancelled.into_iter().rev() {
                let p = self.pending.remove(i);
                self.pending_cancelled(&p, out);
            }
            // Continuations and music under the target stop continuing.
            let stop_instances: Vec<u64> = self.continuous.iter().filter(|(_, c)| emitter.is_none_or(|e| c.emitter == e) && (selection == ScopeSelection::All || c.path.contains(&target))).map(|(&k, _)| k).collect();
            for id in stop_instances {
                self.stop_continuous(id, out);
            }
            let stop_music: Vec<u64> = self.music.iter().filter(|(_, m)| emitter.is_none_or(|e| m.emitter == e) && (selection == ScopeSelection::All || m.path.contains(&target))).map(|(&k, _)| k).collect();
            for id in stop_music {
                self.stop_music(id, fade_ms, curve, out);
            }
            self.watches.retain(|_, w| !(emitter.is_none_or(|e| w.emitter == e) && w.path.contains(&target)));
        }
        keys.len()
    }

    fn stop_voice(&mut self, key: VoiceKey, fade_ms: f32, curve: CurveShape, out: &mut Vec<WwiseOutput>) {
        if let Some(v) = self.voices.get_mut(&key)
            && !v.stopping
        {
            v.stopping = true;
            out.push(WwiseOutput::Stop { voice: key, fade_ms, curve });
        }
    }

    fn pause_voice(&mut self, key: VoiceKey, pause: bool, fade_ms: f32, curve: CurveShape, out: &mut Vec<WwiseOutput>) {
        if let Some(v) = self.voices.get_mut(&key)
            && !v.stopping
            && v.paused != pause
        {
            v.paused = pause;
            out.push(if pause { WwiseOutput::Pause { voice: key, fade_ms, curve } } else { WwiseOutput::Resume { voice: key, fade_ms, curve } });
        }
    }

    fn stop_continuous(&mut self, id: u64, out: &mut Vec<WwiseOutput>) {
        let Some(c) = self.continuous.get_mut(&id) else { return };
        if c.stopped || c.finished {
            return;
        }
        c.stopped = true;
        let playing = c.playing;
        self.pending.retain(|p| !matches!(p.kind, PendingKind::Continue { instance } if instance == id));
        self.instance_done(playing, out);
    }

    fn stop_music(&mut self, id: u64, fade_ms: f32, curve: CurveShape, out: &mut Vec<WwiseOutput>) {
        let Some(m) = self.music.get_mut(&id) else { return };
        if m.stopped || m.finished {
            return;
        }
        m.stopped = true;
        let playing = m.playing;
        self.pending.retain(|p| !matches!(p.kind, PendingKind::MusicStart { instance, .. } | PendingKind::MusicStop { instance, .. } | PendingKind::MusicEnd { instance } if instance == id));
        let keys: Vec<VoiceKey> = self.voices.iter().filter(|(_, v)| v.instance == Some(id)).map(|(&k, _)| k).collect();
        for k in keys {
            self.stop_voice(k, fade_ms, curve, out);
        }
        self.instance_done(playing, out);
    }

    fn pending_cancelled(&mut self, p: &Pending, out: &mut Vec<WwiseOutput>) {
        if let PendingKind::Action { action, .. } = &p.kind {
            self.note(p.playing, ActionReport { action_id: action.id, kind: kind_label(action.kind()), target: action.target_id, outcome: ActionOutcome::Cancelled, detail: "a stop cancelled it before its delay ran out".into() });
            if let Some(post) = self.posts.get_mut(&p.playing) {
                post.pending = post.pending.saturating_sub(1);
                post.cut = true;
            }
            self.check_post(p.playing, out);
        }
    }

    /// Stop one post (the playing-id stop: `StopPlayingID`, h4-sprint.md):
    /// cancel its delayed actions and continuations, fade its voices.
    pub fn stop_playing(&mut self, playing: RequestId, fade_ms: f32, _now: u64, out: &mut Vec<WwiseOutput>) {
        let Some(post) = self.posts.get_mut(&playing) else { return };
        post.stopped = true;
        if post.waiting {
            self.end_post(playing, SilenceReason::Cancelled, out);
            return;
        }
        let keys: Vec<VoiceKey> = post.voices.iter().copied().collect();
        let pending: Vec<usize> = self.pending.iter().enumerate().filter(|(_, p)| p.playing == playing).map(|(i, _)| i).collect();
        for i in pending.into_iter().rev() {
            let p = self.pending.remove(i);
            self.pending_cancelled(&p, out);
        }
        let continuous: Vec<u64> = self.continuous.iter().filter(|(_, c)| c.playing == playing).map(|(&k, _)| k).collect();
        for id in continuous {
            self.stop_continuous(id, out);
        }
        let music: Vec<u64> = self.music.iter().filter(|(_, m)| m.playing == playing).map(|(&k, _)| k).collect();
        for id in music {
            self.stop_music(id, fade_ms, CurveShape::Linear, out);
        }
        self.watches.retain(|_, w| w.playing != playing);
        for k in keys {
            self.stop_voice(k, fade_ms, CurveShape::Linear, out);
        }
        self.check_post(playing, out);
    }

    /// Stop every post on an emitter (a confirmed owner deletion).
    /// Unregister `emitter`: drop its game-object state (distance,
    /// obstruction, aux send rows, callback state, game parameters and
    /// switches). The sound world unregisters a removed owner's emitter only
    /// once its posts have drained (H2AMP `0x1403471F0` / `0x140025C10`:
    /// the seventh idle pass), so nothing still playing reads this state.
    pub fn forget_emitter(&mut self, emitter: OwnerId) {
        self.distances.remove(&emitter);
        self.obstruction.remove(&emitter);
        self.aux_sends.remove(&Some(emitter));
        self.emitter_state.remove(&emitter);
        self.params_object.retain(|(owner, _), _| *owner != emitter);
        self.switches.retain(|(owner, _), _| *owner != emitter);
        // Its per-object node state too: Set-action offsets, random and
        // sequence histories and step counters scoped to it. The world now
        // unregisters an emitter per looping attachment as well
        // (blam-sim `sound_wwise_emitters`), so these come and go often.
        // [inferred: that the middleware's unregister drops the per-object
        // container state was not traced in the game's build.]
        let scoped = Some(emitter);
        self.overrides.retain(|(_, owner), _| *owner != scoped);
        self.histories.retain(|(_, owner), _| *owner != scoped);
        self.cursors.retain(|(_, owner), _| *owner != scoped);
        self.track_steps.retain(|(_, owner), _| *owner != scoped);
    }

    pub fn stop_emitter(&mut self, emitter: OwnerId, fade_ms: f32, now: u64, out: &mut Vec<WwiseOutput>) {
        let posts: Vec<RequestId> = self.posts.iter().filter(|(_, p)| p.emitter == emitter).map(|(&k, _)| k).collect();
        for p in posts {
            self.stop_playing(p, fade_ms, now, out);
        }
    }

    // ---- Time ----------------------------------------------------------

    /// The frame the next delayed work is due, if any.
    pub fn next_due(&self) -> Option<u64> {
        self.pending.iter().map(|p| p.due).min()
    }

    /// Run delayed work due at or before `now`, in (due, post order).
    pub fn advance(&mut self, now: u64, out: &mut Vec<WwiseOutput>) {
        self.clock = self.clock.max(now);
        loop {
            let next = self.pending.iter().enumerate().filter(|(_, p)| p.due <= now).min_by_key(|(_, p)| (p.due, p.seq)).map(|(i, _)| i);
            let Some(i) = next else { break };
            let p = self.pending.remove(i);
            // Delayed work starts at its own frame, not the frame it was
            // noticed at.
            let at = p.due;
            match p.kind {
                PendingKind::Action { action, bank } => {
                    if let Some(post) = self.posts.get_mut(&p.playing) {
                        post.pending = post.pending.saturating_sub(1);
                    }
                    if self.posts.contains_key(&p.playing) {
                        let outer = self.executing.replace(p.playing);
                        self.execute_action(p.playing, p.emitter, &action, bank, at, out);
                        self.executing = outer;
                    }
                    self.check_post(p.playing, out);
                }
                PendingKind::Continue { instance } => {
                    let Some(graph) = self.graph().cloned() else { continue };
                    let live = self.continuous.get(&instance).is_some_and(|c| !c.stopped && !c.finished);
                    // A crossfade: the next child fades in over the overlap
                    // and, once it started, the outgoing child fades out.
                    let (fade_ms, curve) = self.continuous.get_mut(&instance).and_then(|c| c.crossfade.take()).unwrap_or((0.0, CurveShape::Linear));
                    let outgoing: Vec<VoiceKey> = if fade_ms > 0.0 { self.voices.iter().filter(|(_, v)| v.instance == Some(instance) && v.handed_over && !v.stopping).map(|(&k, _)| k).collect() } else { Vec::new() };
                    let continued = live && self.continue_container(&graph, instance, at, fade_ms, curve, out);
                    if continued {
                        for k in outgoing {
                            self.stop_voice(k, fade_ms, curve, out);
                        }
                    }
                    if live && !continued {
                        let playing = self.continuous.get(&instance).map(|c| c.playing);
                        if let Some(c) = self.continuous.get_mut(&instance) {
                            c.finished = true;
                        }
                        if let Some(playing) = playing {
                            self.instance_done(playing, out);
                        }
                    }
                }
                PendingKind::MusicStart { instance, occurrence } => {
                    let Some(graph) = self.graph().cloned() else { continue };
                    self.music_start_due(&graph, instance, occurrence, at, out);
                }
                PendingKind::MusicStop { occurrence, fade_ms, curve, .. } => self.stop_occurrence(occurrence, fade_ms, curve, out),
                PendingKind::MusicEnd { instance } => self.music_finish(instance, out),
            }
        }
    }

    /// One control tick (one 1,024-frame block) at mix frame `frame`: game
    /// parameters, Set overrides, state transitions and ducks move.
    pub fn advance_block(&mut self, frame: u64) {
        self.clock = self.clock.max(frame);
        for t in self.params_global.values_mut().chain(self.params_object.values_mut()) {
            t.step();
        }
        for o in self.overrides.values_mut() {
            o.volume.step();
            o.pitch.step();
            o.lpf.step();
            o.mute.step();
            o.bus_volume.step();
        }
        // A transition disappears on its final update (controls.md); its
        // record stays at the end it reached.
        for c in self.state_changes.values_mut() {
            c.elapsed = c.elapsed.saturating_add(1).min(c.ticks);
        }
        self.step_ducks();
    }

    /// Activity-driven ducking (meter-ducking.md §3): the first active voice
    /// on a source bus starts each of its duck rows toward the row's depth
    /// over its fade-out (a gain-domain transition); when the last leaves,
    /// the ramp freezes for the bus's recovery time, then releases over the
    /// row's fade-in. A source that becomes active again during the hold
    /// cancels the release.
    fn step_ducks(&mut self) {
        let Some(graph) = self.mix_graph().cloned() else { return };
        let mut active: BTreeSet<u32> = BTreeSet::new();
        for v in self.voices.values().filter(|v| !v.virtual_ && !v.paused) {
            active.extend(v.bus_chain.iter().copied());
        }
        let mut sources: BTreeSet<u32> = active.iter().copied().filter(|b| graph.bus(*b).is_some_and(|bus| !bus.ducks.is_empty())).collect();
        sources.extend(self.ducks.keys().map(|(b, _)| *b));
        for source in sources {
            let Some(bus) = graph.bus(source) else { continue };
            let is_active = active.contains(&source);
            let hold_ticks = super::curves::transition_ticks(bus.recovery_time_ms.max(0) as f32);
            for (i, duck) in bus.ducks.iter().enumerate() {
                let state = self.ducks.entry((source, i)).or_insert(DuckState { depth: Transition::fixed(1.0), hold: 0, active: false });
                let depth = db_to_amplitude(duck.volume_db.min(0.0));
                if is_active {
                    if !state.active || state.depth.target() > depth {
                        state.depth.retarget(depth, duck.fade_out_ms.max(0) as f32, duck.fade_curve);
                    }
                    state.hold = 0;
                } else if state.active {
                    // The last voice left: freeze, then recover.
                    if hold_ticks > 0 {
                        state.depth = Transition::fixed(state.depth.value());
                        state.hold = hold_ticks;
                    } else {
                        state.depth.retarget(1.0, duck.fade_in_ms.max(0) as f32, duck.fade_curve);
                    }
                } else if state.hold > 0 {
                    state.hold -= 1;
                    if state.hold == 0 {
                        state.depth.retarget(1.0, duck.fade_in_ms.max(0) as f32, duck.fade_curve);
                    }
                }
                state.active = is_active;
                state.depth.step();
            }
        }
        self.ducks.retain(|_, d| d.active || d.hold > 0 || d.depth.value() < 1.0 || !d.depth.is_done());
    }

    /// The duck on a target bus, dB: the sum of every row aimed at it,
    /// floored at the receiver's maximum duck (meter-ducking.md §3 step 4).
    fn duck_db(&self, graph: &WwiseGraph, target: &blam_tags::audio::wwise::hirc_records::Bus) -> f32 {
        let mut sum = 0.0;
        for (&(source, i), state) in &self.ducks {
            let aimed = graph.bus(source).and_then(|b| b.ducks.get(i)).is_some_and(|d: &Duck| d.target_bus_id == target.id);
            if aimed {
                sum += amplitude_to_db(state.depth.value()).max(-96.3);
            }
        }
        if target.max_duck_volume_db < 0.0 { sum.max(target.max_duck_volume_db) } else { sum }
    }

    /// A voice is gone (`reason`: `NaturalEnd`, `Cancelled` after a stop,
    /// or a media failure). Continuations follow a natural end; the post
    /// ends when nothing of it is left.
    pub fn voice_ended(&mut self, voice: VoiceKey, reason: SilenceReason, now: u64, out: &mut Vec<WwiseOutput>) {
        let Some(info) = self.voices.remove(&voice) else { return };
        if let Some(p) = self.posts.get_mut(&info.playing) {
            p.voices.remove(&voice);
            match reason {
                SilenceReason::NaturalEnd => p.natural = true,
                SilenceReason::Cancelled => p.cut = true,
                other => {
                    p.failure.get_or_insert(other);
                }
            }
        }
        if let Some(rule) = info.limit {
            self.readmit(rule, info.emitter, out);
        }
        let continuation = info
            .instance
            .filter(|_| reason != SilenceReason::Cancelled && !info.stopping && !info.handed_over)
            .and_then(|id| self.continuous.get(&id).filter(|c| !c.stopped && !c.finished).map(|c| (id, c.playing, c.emitter, c.container, c.bank)));
        if let Some((id, playing, emitter, container, bank)) = continuation {
            // The container interval (`0x1413F5B40`): a delay-mode gap after
            // the child. Trigger rate scheduled its successor at its onset
            // and a crossfade at [`Self::voice_duration`] (both hand the
            // voice over, so they do not reach here); a crossfade child whose
            // length was never reported continues at its end.
            let graph = self.graph().cloned();
            let rs = graph.as_ref().and_then(|g| g.find(container, Some(bank), HircObject::as_random_sequence)).map(|(_, rs)| rs);
            let interval = match rs {
                Some(rs) if rs.transition_mode == TransitionMode::Delay => self.container_interval_ms(rs, emitter),
                _ => 0.0,
            };
            self.seq += 1;
            let due = now.saturating_add(ms_frames(f64::from(interval)));
            self.pending.push(Pending { due, seq: self.seq, playing, emitter, kind: PendingKind::Continue { instance: id } });
        } else if !info.handed_over
            && let Some(id) = info.instance
            && let Some(c) = self.continuous.get_mut(&id)
            && !c.stopped
            && !c.finished
        {
            // Its child was stopped: the container does not continue.
            c.finished = true;
            let playing = c.playing;
            self.instance_done(playing, out);
        }
        if self.voices.is_empty() {
            // The last voice of a retired graph released it.
            self.retiring = None;
        }
        self.check_post(info.playing, out);
    }

    /// A voice's mix now. See the module documentation.
    pub fn voice_mix(&self, voice: VoiceKey) -> VoiceMix {
        let Some(v) = self.voices.get(&voice) else { return VoiceMix::default() };
        let mut mix = v.base;
        let Some(graph) = self.mix_graph() else { return mix };
        let emitter = Some(v.emitter);
        // A node's RTPCs read the emitter's value (else the global, else the
        // default); a bus's read the global only (controls.md: the object
        // override left the bus gain at unity).
        let apply_rtpcs = |mix: &mut VoiceMix, rtpcs: &[blam_tags::audio::wwise::hirc_records::Rtpc], scope: Option<OwnerId>| {
            for r in rtpcs {
                let Some(x) = self.parameter(r.game_parameter_id, scope) else { continue };
                let y = scaled(evaluate(&r.points, x), r.scaling);
                match r.parameter {
                    RtpcParameter::VOLUME | RtpcParameter::BUS_VOLUME => mix.volume_db += y,
                    RtpcParameter::PITCH => mix.pitch_cents += y,
                    RtpcParameter::LPF => mix.lpf += y,
                    _ => {}
                }
            }
        };
        let apply_overrides = |mix: &mut VoiceMix, id: u32| {
            for key in [(id, None), (id, emitter)] {
                if let Some(o) = self.overrides.get(&key) {
                    mix.volume_db += o.volume.value() + o.mute.value() + o.bus_volume.value();
                    mix.pitch_cents += o.pitch.value();
                    mix.lpf += o.lpf.value();
                }
            }
        };
        for &n in &v.lineage {
            let Some(node) = graph.node(n) else { continue };
            apply_rtpcs(&mut mix, &node.rtpcs, emitter);
            self.apply_states(graph, &mut mix, &node.state_groups);
            apply_overrides(&mut mix, n);
        }
        for &b in &v.bus_chain {
            if Some(b) == self.master_bus {
                // The master stage carries the bus's global level
                // (`Self::master_volume_db`); only this emitter's own
                // override on it stays with the voice.
                if let Some(o) = self.overrides.get(&(b, emitter)) {
                    mix.volume_db += o.volume.value() + o.mute.value() + o.bus_volume.value();
                    mix.pitch_cents += o.pitch.value();
                    mix.lpf += o.lpf.value();
                }
                continue;
            }
            if let Some(bus) = graph.bus(b) {
                apply_rtpcs(&mut mix, &bus.rtpcs, None);
                self.apply_states(graph, &mut mix, &bus.state_groups);
                mix.volume_db += self.duck_db(graph, bus);
            }
            apply_overrides(&mut mix, b);
        }
        if let Some((parameter, points)) = &v.layer
            && let Some(x) = self.parameter(*parameter, emitter)
        {
            mix.volume_db += evaluate(points, x);
        }
        if let Some(m) = &v.music {
            // stingers-automation.md: evaluated on the clip's own clock;
            // volume `1 + v`, fades direct, multiplied and floored at 0;
            // LPF added to the control.
            let t = (self.clock as i64 - m.clip_origin) as f32;
            let mut factor = 1.0f32;
            for (kind, points) in &m.automation {
                let value = evaluate(points, t);
                match kind {
                    AutomationKind::Volume => factor *= 1.0 + value,
                    AutomationKind::FadeIn | AutomationKind::FadeOut => factor *= value,
                    AutomationKind::LowPass => mix.lpf += value,
                    _ => {}
                }
            }
            mix.volume_db += amplitude_to_db(factor.max(0.0));
        }
        mix.lpf = mix.lpf.clamp(0.0, 100.0);
        mix
    }

    /// The volume a bus chain adds, dB, the master bus left out (the
    /// session's master stage): each bus's static Volume and BusVolume, its
    /// global-scope Volume/BusVolume RTPCs, its states, the ducks aimed at
    /// it and its Set Volume / BusVolume / mute overrides (global, and
    /// `emitter`'s own).
    fn chain_db(&self, graph: &WwiseGraph, chain: &[u32], emitter: Option<OwnerId>) -> f32 {
        let mut mix = VoiceMix::default();
        for &b in chain.iter().filter(|&&b| Some(b) != self.master_bus) {
            if let Some(bus) = graph.bus(b) {
                mix.volume_db += bus.props.float(PropId::VOLUME).unwrap_or(0.0) + bus.props.float(PropId::BUS_VOLUME).unwrap_or(0.0);
                for r in &bus.rtpcs {
                    if matches!(r.parameter, RtpcParameter::VOLUME | RtpcParameter::BUS_VOLUME)
                        && let Some(x) = self.parameter(r.game_parameter_id, None)
                    {
                        mix.volume_db += scaled(evaluate(&r.points, x), r.scaling);
                    }
                }
                self.apply_states(graph, &mut mix, &bus.state_groups);
                mix.volume_db += self.duck_db(graph, bus);
            }
            let scopes = if emitter.is_some() { [Some((b, None)), Some((b, emitter))] } else { [Some((b, None)), None] };
            for key in scopes.into_iter().flatten() {
                if let Some(o) = self.overrides.get(&key) {
                    mix.volume_db += o.volume.value() + o.mute.value() + o.bus_volume.value();
                }
            }
        }
        mix.volume_db
    }

    /// The part of a voice's volume ([`Self::voice_mix`]) its dry output
    /// bus chain contributes, dB (master left out): the dry path's, not the
    /// aux path's ([`Self::aux_return_db`]).
    pub fn voice_bus_db(&self, voice: VoiceKey) -> f32 {
        let (Some(v), Some(graph)) = (self.voices.get(&voice), self.mix_graph()) else { return 0.0 };
        self.chain_db(graph, &v.bus_chain, Some(v.emitter))
    }

    /// The volume an auxiliary bus's own chain adds to what is sent into it,
    /// dB (master left out): the aux path runs through the aux bus and its
    /// parents (effect-chains.md "Real insert chains": the type-20 bus →
    /// `373162680` → `3860352754` → `4220180592` → `3803692087`), not
    /// through the sending voice's dry output bus.
    pub fn aux_return_db(&self, bus: u32) -> f32 {
        let Some(graph) = self.mix_graph() else { return 0.0 };
        self.chain_db(graph, &graph.bus_chain(bus), None)
    }

    /// The properties of the states a node or bus follows, added to `mix`.
    /// During a transition the gain is interpolated in amplitude, pitch and
    /// LPF linearly (controls.md: the midpoint toward −96.3 dB is −6.04 dB,
    /// not −48; pitch/LPF `(0, 1) → (−100, 23.5) → (−200, 46)`). Before the
    /// first tick nothing moves (`verify_controls.py`: the bus gain right
    /// after the state is set equals the gain before); the gain ends, and
    /// stays, at the fast conversions' round trip of the target.
    fn apply_states(&self, graph: &WwiseGraph, mix: &mut VoiceMix, groups: &[blam_tags::audio::wwise::hirc_records::StateGroupChunk]) {
        let props = |g: &blam_tags::audio::wwise::hirc_records::StateGroupChunk, state: u32| -> (f32, f32, f32) {
            g.states
                .iter()
                .find(|s| s.state_id == state)
                .and_then(|a| graph.find(a.state_instance_id, None, HircObject::as_state))
                .map_or((0.0, 0.0, 0.0), |(_, s)| (s.props.float(PropId::VOLUME).unwrap_or(0.0), s.props.float(PropId::PITCH).unwrap_or(0.0), s.props.float(PropId::LPF).unwrap_or(0.0)))
        };
        for g in groups {
            let Some(&state) = self.states.get(&g.group_id) else { continue };
            let (volume, pitch, lpf) = match self.state_changes.get(&g.group_id) {
                Some(c) if c.to == state && c.elapsed == 0 => {
                    let (db, pitch, lpf) = props(g, c.from);
                    (if c.from_converted { amplitude_to_db(db_to_amplitude(db)) } else { db }, pitch, lpf)
                }
                Some(c) if c.to == state => {
                    let t = c.t();
                    let (a, b) = (props(g, c.from), props(g, c.to));
                    // Weighted, so the end is the target's amplitude exactly
                    // (a difference form loses the −96 dB end to rounding).
                    let amp = db_to_amplitude(a.0) * (1.0 - t) + db_to_amplitude(b.0) * t;
                    (amplitude_to_db(amp), a.1 + (b.1 - a.1) * t, a.2 + (b.2 - a.2) * t)
                }
                _ => props(g, state),
            };
            mix.volume_db += volume;
            mix.pitch_cents += pitch;
            mix.lpf += lpf;
        }
    }

    /// Where a voice sits as its bank says, at `distance` world units (and
    /// `angle` radians off the emitter's facing, when known): its effective
    /// positioning, its attenuation's outputs (unity for 2D or none: a 2D
    /// voice is neither attenuated nor panned), and its room send — the
    /// game-defined auxiliary output times its emitter's registered send
    /// level and the inherited game-aux send volume, when the voice uses
    /// game-defined sends (`wwise-runtime.md` §5; m10-graph.md "Position":
    /// the direct and auxiliary gains differ). The classic distance gain
    /// does not apply to Wwise voices.
    pub fn voice_spatial(&self, voice: VoiceKey, distance: f32, angle: Option<f32>) -> VoiceSpatialMix {
        let neutral = VoiceSpatialMix { three_d: false, spatialized: false, attenuation: AttenuationOutputs::default(), wet: 0.0, attenuation_id: None, obstruction_lpf: 0.0, rear_gain: 1.0, center: 0.0 };
        let Some(v) = self.voices.get(&voice) else { return neutral };
        let Some(graph) = self.mix_graph() else { return neutral };
        let pos = v.positioning;
        let mut attenuation = match pos.attenuation.and_then(|a| graph.attenuation(a)) {
            Some(att) if pos.three_d => evaluate_attenuation(att, distance, angle),
            _ => AttenuationOutputs::default(),
        };
        // The environmental branch (`0x1413EEFB0` / `0x1413EC660`,
        // acoustic-dsp.md §4): both ENVS volume factors scale the direct
        // path, only the occlusion factor the auxiliary paths; occlusion's
        // LPF merges with distance and cone by maximum, obstruction's
        // stays apart. Positioned (3D) voices only.
        let mut obstruction_lpf = 0.0;
        if pos.three_d
            && let Some(&(obstruction, occlusion)) = self.obstruction.get(&v.emitter)
        {
            let (obstruction_volume, lpf) = envs_obstruction(obstruction);
            let (occlusion_volume, occlusion_lpf) = envs_occlusion(occlusion);
            attenuation.dry *= obstruction_volume * occlusion_volume;
            attenuation.game_wet *= occlusion_volume;
            attenuation.user_wet *= occlusion_volume;
            attenuation.lpf = attenuation.lpf.max(occlusion_lpf).clamp(0.0, 100.0);
            obstruction_lpf = lpf;
        }
        // The speaker-volume-matrix callback (`AK_SpeakerVolumeMatrix`,
        // type 16), registered on every post (`0x14034A6C0` posts with flags
        // `0x11` / `0x10011`) and run once the emitter's aux sends were set
        // (flag `0x400`): H4 `0x14034C500`, H2AMP `0x1403496A0` (research
        // wave 9, g0:44). Of the callback info's three level slots — 12 the
        // dry level, 13 the game-defined aux level (VolumeAuxGameDef curve
        // × occlusion volume), 14 the user-defined aux level — it scales 13
        // (H2AMP: 13 and 14) by `(1 − max(obstruction, occlusion))` when the
        // emitter has obstruction/occlusion (`0x40`), times the player wet
        // scalar when the emitter is a player (`0x2`); the raw controls,
        // not their curve outputs. The dry level and both LPFs are left
        // alone. Then it scales output speakers 3 and 4 of every input
        // channel's vector by `0.7 × (radio combo ? fade : 1)`
        // ([`VoiceSpatialMix::rear_gain`]). Not modeled: H2AMP's override
        // send branch, which clears `0x400` for emitters whose `+24` is 1
        // (its writer was not found).
        let state = self.emitter_state.get(&v.emitter).copied().unwrap_or_default();
        let mut rear_gain = 1.0;
        if self.aux_published || state.own_sends {
            if state.obs_occ_set || state.player {
                let blocked = if state.obs_occ_set { self.obstruction.get(&v.emitter).map_or(0.0, |&(o, c)| o.max(c)) } else { 0.0 };
                let f = (1.0 - blocked) * if state.player { self.player_wet_scalar } else { 1.0 };
                attenuation.game_wet *= f;
                if self.h2amp {
                    attenuation.user_wet *= f;
                }
            }
            rear_gain = SPEAKER_REAR_SCALE * if state.radio_combo { radio_combo_fade(distance) } else { 1.0 };
        }
        let chain: Vec<&blam_tags::audio::wwise::hirc_records::NodeBaseParams> = graph.ancestry(v.node).into_iter().map_while(|n| graph.node(n)).collect();
        let aux_owner = chain.iter().find(|n| n.aux.override_game_aux_sends).or(chain.last());
        let uses_game_aux = aux_owner.is_some_and(|n| n.aux.use_game_aux_sends);
        let send_db = aux_owner.and_then(|n| n.props.float(PropId::GAME_AUX_SEND_VOLUME)).unwrap_or(0.0);
        // Each send row is its own send: `game_wet × row level × send
        // volume` into the row's bus (`SetGameObjectAuxSendValues`,
        // `0x14034A050`; research wave 9, g0:78). The row levels are the
        // emitter's registered rows ([`Self::emitter_aux_levels`]: stale
        // while it was dormant, h2amp-relic-emitter-refresh.md), which the
        // session applies per voice as its send gain into each room slot;
        // so the voice's send here is its full `game_wet` when its emitter
        // has rows, else nothing.
        let relative = if self.aux_sends(v.emitter).iter().any(|&(bus, _)| bus != 0) { 1.0 } else { 0.0 };
        let wet = if uses_game_aux { (relative * attenuation.game_wet * db_to_amplitude(send_db)).clamp(0.0, 4.0) } else { 0.0 };
        let center = self.positioning_center(graph, v.node, &pos);
        VoiceSpatialMix { three_d: pos.three_d, spatialized: pos.three_d && pos.spatialized, attenuation, wet, attenuation_id: pos.attenuation, obstruction_lpf, rear_gain, center }
    }

    /// The center % of the node owning `node`'s positioning, as a fraction
    /// ([`VoiceSpatialMix::center`]): the owner's property `0x0D`, else the
    /// topmost ancestor's (`0x1413A3530` stops at the first node that
    /// overrides its parent's positioning or at the root), `0` when absent.
    fn positioning_center(&self, graph: &WwiseGraph, node: u32, pos: &PositioningRule) -> f32 {
        let owner = pos.owner.or_else(|| graph.ancestry(node).last().copied());
        let percent = owner.and_then(|o| graph.node(o)).and_then(|n| n.props.float(PropId::CENTER_PERCENT)).unwrap_or(0.0);
        if percent.is_finite() { (percent * 0.01).clamp(0.0, 1.0) } else { 0.0 }
    }

    /// A voice's spread, percent (`0..=100`), for the surround panner
    /// ([`crate::mix::pan::PanInputs::spread`]): its attenuation's spread
    /// curve at `horizontal_distance`, which the native takes as
    /// `cos(elevation) × distance` (`0x1413ED890`; compute it with
    /// [`crate::mix::pan::horizontal_distance`]). `0` for a 2D voice, a voice
    /// without an attenuation or an attenuation without a spread curve.
    pub fn voice_spread(&self, voice: VoiceKey, horizontal_distance: f32) -> f32 {
        let Some(v) = self.voices.get(&voice) else { return 0.0 };
        let Some(graph) = self.mix_graph() else { return 0.0 };
        if !v.positioning.three_d {
            return 0.0;
        }
        let x = if horizontal_distance.is_finite() { horizontal_distance.max(0.0) } else { 0.0 };
        let spread = v.positioning.attenuation.and_then(|a| graph.attenuation(a)).and_then(|att| att.curve(SLOT_SPREAD)).map_or(0.0, |c| evaluate(&c.points, x));
        if spread.is_finite() { spread.clamp(0.0, 100.0) } else { 0.0 }
    }

    /// A voice's emitter.
    pub fn voice_emitter(&self, voice: VoiceKey) -> Option<OwnerId> {
        self.voices.get(&voice).map(|v| v.emitter)
    }

    /// The node a voice plays, and whether it is virtual.
    pub fn voice_node(&self, voice: VoiceKey) -> Option<(u32, bool)> {
        self.voices.get(&voice).map(|v| (v.node, v.virtual_))
    }

    // ---- Ending --------------------------------------------------------

    /// End a post if nothing of it is left.
    fn check_post(&mut self, playing: RequestId, out: &mut Vec<WwiseOutput>) {
        if self.executing == Some(playing) {
            // Its remaining actions run first; it is checked after them.
            return;
        }
        let Some(p) = self.posts.get(&playing) else { return };
        if p.waiting || !p.voices.is_empty() || p.pending > 0 || p.instances > 0 {
            return;
        }
        let reason = if p.stopped {
            SilenceReason::Cancelled
        } else if p.natural {
            SilenceReason::NaturalEnd
        } else if p.cut {
            SilenceReason::Cancelled
        } else {
            // A control-only event ends naturally.
            p.failure.unwrap_or(SilenceReason::NaturalEnd)
        };
        self.end_post(playing, reason, out);
    }

    fn end_post(&mut self, playing: RequestId, reason: SilenceReason, out: &mut Vec<WwiseOutput>) {
        if self.posts.remove(&playing).is_none() {
            return;
        }
        self.pending.retain(|p| p.playing != playing);
        if let Some(r) = self.report_mut(playing) {
            r.ended = Some(reason);
        }
        out.push(WwiseOutput::Ended { playing, reason });
    }

    /// End everything (the world retires): voices cut, posts `Retired`.
    pub fn retire(&mut self, out: &mut Vec<WwiseOutput>) {
        let keys: Vec<VoiceKey> = self.voices.keys().copied().collect();
        for k in keys {
            self.stop_voice(k, 0.0, CurveShape::Linear, out);
        }
        self.voices.clear();
        self.pending.clear();
        self.continuous.clear();
        self.music.clear();
        self.watches.clear();
        self.ducks.clear();
        self.state_changes.clear();
        self.retiring = None;
        let posts: Vec<RequestId> = self.posts.keys().copied().collect();
        for p in posts {
            self.end_post(p, SilenceReason::Retired, out);
        }
    }
}

/// What [`WwiseRuntime::start_voice`] needs.
#[derive(Debug, Clone)]
struct VoiceStartPlan {
    playing: RequestId,
    emitter: OwnerId,
    node: u32,
    media: Arc<MediaRef>,
    outro: Option<Arc<MediaRef>>,
    loop_from_start: bool,
    at_frame: u64,
    source_start_ms: f64,
    stop_after_frames: Option<u64>,
    loops: LoopCount,
    fade_ms: f32,
    curve: CurveShape,
    path: Vec<u32>,
    layer: Option<(u32, Vec<GraphPoint>)>,
    instance: Option<u64>,
    apply_limit: bool,
    music: Option<MusicVoice>,
}

/// The media reference of one WEM: its id hashes the packages, language,
/// media id, bank, location and loop treatment, so two Sounds sharing a WEM
/// share one decoded clip (each voice keeps its own cursor).
pub fn wem_media(packages: &Path, language: Option<&str>, file_id: u32, bank_id: Option<u32>, location: WemLocation, looping: bool) -> MediaRef {
    let stamp = ResourceStamp { source: packages.display().to_string(), tag: format!("wem {file_id}"), revision: 0, language: language.map(str::to_owned), edition: None };
    let mut h = StableHasher::default();
    h.str("wwise").str(&stamp.source).str(language.unwrap_or("")).u64(u64::from(file_id)).u64(bank_id.map_or(u64::MAX, u64::from));
    h.u64(match location {
        WemLocation::Embedded => 0,
        WemLocation::Streamed => 1,
        WemLocation::Prefetch => 2,
        WemLocation::External => 3,
    })
    .u64(u64::from(looping));
    MediaRef {
        id: MediaId(h.finish()),
        source: MediaSource::Wem { packages: packages.to_path_buf(), language: language.map(str::to_owned), file_id, bank_id, location, looping },
        stamp,
        label: format!("wem {file_id} ({location:?}{})", if looping { ", looping" } else { "" }),
        pitch_range: 0,
        permutation: 0,
        marker_chunk_ends: Vec::new().into(),
        reach_chunks: None,
    }
}

// ---- Music timing (free functions) ----------------------------------------

/// The reserved marker ids of a segment's entry and exit cues
/// (music-banks.md #2).
const ENTRY_MARKER_ID: u32 = 43_573_010;
const EXIT_MARKER_ID: u32 = 1_539_036_744;

/// A segment's timeline in frames (music-runtime.md step 1: entry and exit
/// are rounded separately; the active length is their difference).
#[derive(Debug, Clone, Copy, PartialEq)]
struct SegmentTiming {
    entry_ms: f64,
    /// Rounded exit minus rounded entry.
    active: u64,
    /// Rounded duration minus rounded exit.
    post_exit: u64,
}

fn segment_timing(seg: &MusicSegment) -> SegmentTiming {
    let entry = seg.markers.iter().find(|m| m.id == ENTRY_MARKER_ID).or(seg.markers.first()).map_or(0.0, |m| m.position_ms);
    let exit = seg.markers.iter().find(|m| m.id == EXIT_MARKER_ID).or(seg.markers.last()).map_or(seg.duration_ms, |m| m.position_ms);
    SegmentTiming { entry_ms: entry, active: ms_frames(exit).saturating_sub(ms_frames(entry)), post_exit: ms_frames(seg.duration_ms).saturating_sub(ms_frames(exit)) }
}

/// The frames a music voice's start moves when it binds fade-in automation
/// (stingers-automation.md "Binding and lifecycle" #4; Halo 4
/// `halo4_tag_test` `0x141379F10`, verified on 40 controls in
/// `verify_automation.py` `edge_cases`): the start offset `start` is
/// aligned to a 1,024-frame boundary and the source seek `trim` (frames)
/// moves by the same amount, so the audio stays where it was on the
/// timeline. With remainder `r = start % 1024`: round back (`-r`) when
/// `r <= 512` and `r <= trim` (the seek can go back that far); otherwise
/// advance to the next boundary (`1024 - r`). A source in a prefetch
/// stream skips the adjustment unless the voice already seeks (voice
/// `+375` bit 1, which the advance branch also sets); `seeks` is that bit.
/// What sets it before this call was not measured; the caller takes it as
/// "the voice starts inside its source" (a nonzero seek), an inference.
/// `start` here is the absolute mix frame: the session's 1,024-frame
/// blocks start at multiples of 1,024, so the remainder relative to the
/// current block is the same.
fn fade_in_alignment(start: u64, trim: u64, seeks: bool, prefetch: bool) -> i64 {
    const BLOCK: u64 = 1024;
    if !seeks && prefetch {
        return 0;
    }
    let r = start % BLOCK;
    if r > BLOCK / 2 || r > trim { (BLOCK - r) as i64 } else { -(r as i64) }
}

/// Signed milliseconds to the nearest mix frame, ties away from zero.
fn signed_ms_frames(ms: f64) -> i64 {
    if ms.is_finite() { (ms * f64::from(MIX_RATE) / 1000.0).round() as i64 } else { 0 }
}

/// A music fade's duration and curve.
fn fade_of(fade: &MusicFade) -> (f32, CurveShape) {
    (fade.time_ms.max(0) as f32, fade.curve)
}

/// The pre-entry pickup a segment entered at `entry_offset` needs: the
/// longest stretch of clip material before its entry
/// (stingers-automation.md: target 290299956 needs 33,103 frames). Every
/// subtrack's clips count (the native counts the selected one: a preview
/// bound).
fn pickup_lead(graph: &WwiseGraph, bank: u32, seg: &MusicSegment, entry_offset: u64) -> u64 {
    let entry = segment_timing(seg).entry_ms + entry_offset as f64 * 1000.0 / f64::from(MIX_RATE);
    let mut lead = 0u64;
    for &track_id in &seg.node.children {
        let Some((_, track)) = graph.find(track_id, Some(bank), HircObject::as_music_track) else { continue };
        for clip in track.clips.iter().filter(|c| c.source_id != 0) {
            let length = clip.source_duration_ms + clip.end_trim_ms - clip.begin_trim_ms;
            if length.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
                continue;
            }
            let start = clip.play_at_ms + clip.begin_trim_ms - entry;
            if start < 0.0 && start + length > 0.0 {
                lead = lead.max(u64::try_from(-signed_ms_frames(start)).unwrap_or(0));
            }
        }
    }
    lead
}

/// A music node's parameters (segment, switch or playlist).
fn music_params(graph: &WwiseGraph, id: u32, prefer: Option<u32>) -> Option<&blam_tags::audio::wwise::hirc_records::MusicNodeParams> {
    graph.find(id, prefer, |o| match o {
        HircObject::MusicSegment(s) => Some(&s.node),
        HircObject::MusicSwitch(s) => Some(&s.node),
        HircObject::MusicRandomSequence(p) => Some(&p.node),
        _ => None,
    })
    .map(|(_, n)| n)
}

/// A segment's effective meter: the nearest node (itself first) whose
/// meter overrides its parent's, else the topmost reached
/// (`0x141382C80`).
fn meter_of(graph: &WwiseGraph, segment: u32, bank: u32) -> Meter {
    let mut id = segment;
    let mut last = None;
    for _ in 0..64 {
        let Some(params) = music_params(graph, id, Some(bank)) else { break };
        if params.meter.override_parent {
            return params.meter;
        }
        last = Some(params.meter);
        if params.base.parent_id == 0 {
            break;
        }
        id = params.base.parent_id;
    }
    last.unwrap_or(Meter { grid_period_ms: 0.0, grid_offset_ms: 0.0, tempo_bpm: 0.0, beats_per_bar: 4, beat_unit: 4, override_parent: false })
}

/// A segment's markers as frames after its entry, in stored order, with
/// whether each is the entry or the exit.
fn marker_frames(seg: &MusicSegment) -> Vec<(u64, bool, bool)> {
    let t = segment_timing(seg);
    let entry = ms_frames(t.entry_ms);
    let n = seg.markers.len();
    seg.markers
        .iter()
        .enumerate()
        .filter(|(_, m)| ms_frames(m.position_ms) >= entry)
        .map(|(i, m)| {
            let is_entry = m.id == ENTRY_MARKER_ID || (i == 0 && !seg.markers.iter().any(|m| m.id == ENTRY_MARKER_ID));
            let is_exit = m.id == EXIT_MARKER_ID || (i + 1 == n && !seg.markers.iter().any(|m| m.id == EXIT_MARKER_ID));
            (ms_frames(m.position_ms) - entry, is_entry, is_exit)
        })
        .collect()
}

/// The source sync point for `mode`, frames after the entry, no earlier
/// than `min` (music-runtime.md "Synchronization boundaries",
/// `0x141384140` / `0x141384390`): `None` past the active length, for a
/// next user marker that does not exist, and for Entry past zero. The
/// meter gives `beat = round(4/den · 60/BPM · rate)`, `bar = beat · num`;
/// a grid boundary is the first strictly after `min` (a zero period: one
/// frame after).
fn sync_frames(seg: &MusicSegment, meter: &Meter, mode: SyncType, min: u64) -> Option<u64> {
    let active = segment_timing(seg).active;
    if min > active {
        return None;
    }
    match mode {
        SyncType::Immediate => Some(min),
        SyncType::NextGrid | SyncType::NextBar | SyncType::NextBeat => {
            let rate = f64::from(MIX_RATE);
            let beat = if meter.tempo_bpm > 0.0 && meter.beat_unit > 0 { (4.0 / f64::from(meter.beat_unit) * 60.0 / f64::from(meter.tempo_bpm) * rate).round() as u64 } else { 0 };
            let (period, offset) = match mode {
                SyncType::NextBar => (beat.saturating_mul(u64::from(meter.beats_per_bar)), 0),
                SyncType::NextBeat => (beat, 0),
                _ => (ms_frames(meter.grid_period_ms), ms_frames(meter.grid_offset_ms)),
            };
            let at = if period == 0 {
                min + 1
            } else if offset > min {
                offset
            } else {
                offset + ((min - offset) / period + 1) * period
            };
            (at <= active).then_some(at)
        }
        SyncType::NextMarker => Some(marker_frames(seg).into_iter().filter(|&(_, entry, _)| !entry).map(|(f, _, _)| f).find(|&f| f >= min).unwrap_or(active)),
        SyncType::NextUserMarker => marker_frames(seg).into_iter().filter(|&(f, entry, exit)| !entry && !exit && f > min).map(|(f, _, _)| f).next(),
        SyncType::EntryMarker => (min == 0).then_some(0),
        _ => Some(active),
    }
}

/// A random eligible cue to enter a destination at (modes 2/3): any marker
/// but the exit, the entry excluded for user markers; the entry when none.
fn random_marker(seg: &MusicSegment, user: bool, rng: &mut Rand) -> u64 {
    let candidates: Vec<u64> = marker_frames(seg).into_iter().filter(|&(_, entry, exit)| !exit && !(user && entry)).map(|(f, _, _)| f).collect();
    if candidates.is_empty() {
        return 0;
    }
    candidates.get(rng.draw() as usize % candidates.len()).copied().unwrap_or(0)
}

/// The transition rule between `sources` and `destinations` (each list:
/// the ids a side may be matched by, nearest first): rows scanned last to
/// first, a side matching an explicit id or Any (`0xFFFFFFFF`; zero is
/// distinct); the first row when none matches (`0x14137DAF0`,
/// `0x14137DC40`).
fn find_rule<'a>(rules: &'a [TransitionRule], sources: &[u32], destinations: &[u32]) -> Option<&'a TransitionRule> {
    const ANY: u32 = u32::MAX;
    let side = |ids: &[u32], want: &[u32]| ids.iter().any(|&i| i == ANY || want.contains(&i));
    rules.iter().rev().find(|r| side(&r.source_ids, sources) && side(&r.destination_ids, destinations)).or(rules.first())
}

/// The rules that govern a music node's own seams: the innermost playlist's
/// (a switch's child playlist first), else the switch's.
fn music_rules(graph: &WwiseGraph, node: &MusicNode) -> Vec<TransitionRule> {
    match node {
        MusicNode::Segment { .. } => Vec::new(),
        MusicNode::Playlist { id, .. } => graph.find(*id, None, HircObject::as_music_random_sequence).map(|(_, p)| p.rules.clone()).unwrap_or_default(),
        MusicNode::Switch { id, bank, child, .. } => {
            let inner = child.as_deref().map(|c| music_rules(graph, c)).unwrap_or_default();
            if inner.is_empty() { graph.find(*id, Some(*bank), HircObject::as_music_switch).map(|(_, s)| s.rules.clone()).unwrap_or_default() } else { inner }
        }
    }
}

/// The stinger a trigger resolves to on a host segment: the segment's own
/// declarations, then its music parents', the nearest winning
/// (`0x141382CF0`); the instance's path stands in for a missing parent
/// link.
fn stinger_for(graph: &WwiseGraph, segment: u32, path: &[u32], trigger: u32) -> Option<blam_tags::audio::wwise::hirc_records::Stinger> {
    let mut chain = vec![segment];
    let mut id = segment;
    for _ in 0..64 {
        let Some(parent) = music_params(graph, id, None).map(|p| p.base.parent_id).filter(|&p| p != 0) else { break };
        if chain.contains(&parent) {
            break;
        }
        chain.push(parent);
        id = parent;
    }
    for &p in path.iter().rev() {
        if !chain.contains(&p) {
            chain.push(p);
        }
    }
    chain.iter().find_map(|&n| music_params(graph, n, None).and_then(|p| p.stingers.iter().find(|s| s.trigger_id == trigger).copied()))
}

impl PlaylistTree {
    /// The preorder list as a tree; a count that runs past the list stops
    /// at its end.
    fn build(items: &[MusicPlaylistItem]) -> Self {
        let mut tree = PlaylistTree { items: items.to_vec(), children: vec![Vec::new(); items.len()], history: vec![RandomHistory::default(); items.len()] };
        // Iterative preorder: (item, children still to read).
        let mut stack: Vec<(usize, u32)> = Vec::new();
        let mut next = 0usize;
        if let Some(root) = items.first() {
            stack.push((0, root.child_count));
            next = 1;
        }
        while let Some((parent, left)) = stack.last_mut() {
            if *left == 0 || next >= items.len() {
                stack.pop();
                continue;
            }
            *left -= 1;
            let parent = *parent;
            let child = next;
            next += 1;
            if let Some(c) = tree.children.get_mut(parent) {
                c.push(child);
            }
            let count = items.get(child).map_or(0, |i| i.child_count);
            if count > 0 && stack.len() < 64 {
                stack.push((child, count));
            }
        }
        tree
    }
}

/// The next segment a music node plays, or `None` when it is exhausted.
fn next_segment(node: &mut MusicNode, rng: &mut Rand) -> Option<u32> {
    match node {
        MusicNode::Segment { id, done } => {
            if *done {
                None
            } else {
                *done = true;
                Some(*id)
            }
        }
        MusicNode::Switch { child, .. } => child.as_mut().and_then(|c| next_segment(c, rng)),
        MusicNode::Playlist { tree, stack, .. } => next_playlist_segment(tree, stack, rng),
    }
}

/// Walk a playlist: a leaf yields its segment `loop_count` times (0:
/// unbounded); a group plays every child per pass (continuous) or one
/// (step), in order (sequence: a step group's cursor persists) or drawn by
/// weight (random), for `loop_count` passes (0: unbounded)
/// (`0x14138A200`, `0x14138A920`, `0x14138AA80`). A random group picks
/// among its eligible children with the random container's rules: its
/// `avoid repeat` window and, when `shuffle` is set, the played bag
/// (`0x14138AFD0`; [`pick_eligible`]); weighted when the group says so or
/// any child's weight is not 50,000.
fn next_playlist_segment(tree: &mut PlaylistTree, stack: &mut Vec<PlaylistFrame>, rng: &mut Rand) -> Option<u32> {
    for _ in 0..1024 {
        let top = stack.last_mut()?;
        let item = *tree.items.get(top.item)?;
        let children: Vec<usize> = tree.children.get(top.item).cloned().unwrap_or_default();
        let loops = u32::try_from(item.loop_count).unwrap_or(0);
        if children.is_empty() {
            if loops == 0 || top.pass < loops {
                top.pass += 1;
                if item.segment_id != 0 {
                    return Some(item.segment_id);
                }
                if loops == 0 {
                    // An unbounded empty leaf would spin.
                    stack.pop();
                }
            } else {
                stack.pop();
            }
            continue;
        }
        let n = children.len();
        let continuous = matches!(item.playlist_type, MusicPlaylistType::ContinuousSequence | MusicPlaylistType::ContinuousRandom);
        let random = matches!(item.playlist_type, MusicPlaylistType::ContinuousRandom | MusicPlaylistType::StepRandom);
        let per_pass = if continuous { n } else { 1 };
        if top.picked < per_pass {
            let index = if random {
                let weights: Vec<u64> = children.iter().map(|&c| tree.items.get(c).map_or(0, |i| u64::from(i.weight))).collect();
                let weighted = item.is_using_weight || weights.iter().any(|&w| w != 50_000);
                let history = tree.history.get_mut(top.item)?;
                pick_eligible(n, |i| weights.get(i).copied().unwrap_or(0), weighted, item.avoid_repeat_count, item.is_shuffle, history, rng)?
            } else if continuous {
                top.picked
            } else {
                let s = top.step % n;
                top.step += 1;
                s
            };
            top.picked += 1;
            let child = *children.get(index)?;
            stack.push(PlaylistFrame { item: child, pass: 0, picked: 0, step: 0 });
        } else {
            top.pass += 1;
            top.picked = 0;
            if loops != 0 && top.pass >= loops {
                stack.pop();
            }
        }
    }
    None
}


#[cfg(test)]
mod playlist_tests {
    use super::*;

    /// stingers-automation.md #4 (`0x141379F10`, `verify_automation.py`
    /// `edge_cases`): the native controls, start `2048 + offset` and trim
    /// 0 or 512, for every prefetch and seek combination.
    #[test]
    fn fade_in_alignment_matches_the_native_controls() {
        // (offset, shift with trim 0, shift with trim 512), worked by hand
        // from the native rule.
        let rows: [(u64, i64, i64); 5] = [(0, 0, 0), (1, 1023, -1), (512, 512, -512), (513, 511, 511), (1023, 1, 1)];
        for (offset, at_trim_0, at_trim_512) in rows {
            for (prefetch, seeks) in [(false, false), (false, true), (true, true)] {
                assert_eq!(fade_in_alignment(2048 + offset, 0, seeks, prefetch), at_trim_0, "offset {offset} trim 0");
                assert_eq!(fade_in_alignment(2048 + offset, 512, seeks, prefetch), at_trim_512, "offset {offset} trim 512");
            }
            // A prefetch source that does not seek bypasses the adjustment.
            assert_eq!(fade_in_alignment(2048 + offset, 512, false, true), 0);
        }
        // Rounding back moves start and seek together onto the boundary.
        assert_eq!(fade_in_alignment(2048 + 300, 512, true, false), -300);
        // A seek too short to go back advances instead.
        assert_eq!(fade_in_alignment(2048 + 300, 299, true, false), 724);
    }

    fn item(segment_id: u32, child_count: u32, playlist_type: MusicPlaylistType, loop_count: i16) -> MusicPlaylistItem {
        MusicPlaylistItem { segment_id, item_id: segment_id, child_count, playlist_type, loop_count, weight: 50_000, avoid_repeat_count: 0, is_using_weight: false, is_shuffle: false }
    }

    /// music-runtime.md "Playlist cursor": a three-leaf continuous sequence
    /// with leaf counts 1/2/3 and group count 2 plays `A B B C C C` twice,
    /// then is exhausted.
    #[test]
    fn a_continuous_sequence_honours_leaf_and_group_counts() {
        let items = [
            item(0, 3, MusicPlaylistType::ContinuousSequence, 2),
            item(1, 0, MusicPlaylistType::ContinuousSequence, 1),
            item(2, 0, MusicPlaylistType::ContinuousSequence, 2),
            item(3, 0, MusicPlaylistType::ContinuousSequence, 3),
        ];
        let mut tree = PlaylistTree::build(&items);
        assert_eq!(tree.children.first().cloned(), Some(vec![1, 2, 3]));
        let mut stack = vec![PlaylistFrame { item: 0, pass: 0, picked: 0, step: 0 }];
        let mut rng = Rand::seeded(1);
        let mut order = Vec::new();
        while let Some(segment) = next_playlist_segment(&mut tree, &mut stack, &mut rng) {
            order.push(segment);
            assert!(order.len() <= 32, "runaway: {order:?}");
        }
        assert_eq!(order, vec![1, 2, 2, 3, 3, 3, 1, 2, 2, 3, 3, 3]);
    }

    #[test]
    fn a_step_sequence_plays_one_child_per_pass() {
        let items = [item(0, 2, MusicPlaylistType::StepSequence, 3), item(1, 0, MusicPlaylistType::ContinuousSequence, 1), item(2, 0, MusicPlaylistType::ContinuousSequence, 1)];
        let mut tree = PlaylistTree::build(&items);
        let mut stack = vec![PlaylistFrame { item: 0, pass: 0, picked: 0, step: 0 }];
        let mut rng = Rand::seeded(1);
        let order: Vec<u32> = std::iter::from_fn(|| next_playlist_segment(&mut tree, &mut stack, &mut rng)).take(8).collect();
        assert_eq!(order, vec![1, 2, 1]);
    }

    /// music-runtime.md "Playlist cursor" / music-banks.md (nested playlist
    /// `852941041`: a random subgroup with avoid repeat 1): a step-random
    /// group with `avoid repeat` 1 never picks the same child twice in a
    /// row.
    #[test]
    fn a_random_group_avoids_repeats() {
        let mut root = item(0, 3, MusicPlaylistType::StepRandom, 0);
        root.avoid_repeat_count = 1;
        let items = [root, item(1, 0, MusicPlaylistType::ContinuousSequence, 1), item(2, 0, MusicPlaylistType::ContinuousSequence, 1), item(3, 0, MusicPlaylistType::ContinuousSequence, 1)];
        let mut tree = PlaylistTree::build(&items);
        let mut stack = vec![PlaylistFrame { item: 0, pass: 0, picked: 0, step: 0 }];
        let mut rng = Rand::seeded(7);
        let order: Vec<u32> = std::iter::from_fn(|| next_playlist_segment(&mut tree, &mut stack, &mut rng)).take(60).collect();
        assert_eq!(order.len(), 60);
        assert!(order.windows(2).all(|w| w[0] != w[1]), "{order:?}");
    }

    /// A shuffle group plays every child once per cycle.
    #[test]
    fn a_shuffle_group_plays_each_child_once_per_cycle() {
        let mut root = item(0, 3, MusicPlaylistType::StepRandom, 0);
        root.is_shuffle = true;
        let items = [root, item(1, 0, MusicPlaylistType::ContinuousSequence, 1), item(2, 0, MusicPlaylistType::ContinuousSequence, 1), item(3, 0, MusicPlaylistType::ContinuousSequence, 1)];
        let mut tree = PlaylistTree::build(&items);
        let mut stack = vec![PlaylistFrame { item: 0, pass: 0, picked: 0, step: 0 }];
        let mut rng = Rand::seeded(3);
        let order: Vec<u32> = std::iter::from_fn(|| next_playlist_segment(&mut tree, &mut stack, &mut rng)).take(30).collect();
        for cycle in order.chunks(3) {
            let mut c = cycle.to_vec();
            c.sort_unstable();
            assert_eq!(c, vec![1, 2, 3], "{order:?}");
        }
    }
}

#[cfg(test)]
mod loop_emitter_tests {
    use std::path::PathBuf;
    use std::sync::Arc;

    use blam_sim::sound::sound_ids::{OwnerId, RequestId, WorldId};
    use blam_tags::audio::wwise::hirc_records::{CurveScaling, CurveShape, GraphPoint, HircObject, Rtpc, RtpcParameter};

    use super::{VoiceKey, WwiseConfig, WwiseOutput, WwiseRuntime};
    use crate::wwise::graph::WwiseGraph;
    use crate::wwise::test_graph::{event_object, play, sound};

    /// A looping attachment's own game object (blam-sim
    /// `sound_wwise_emitters`; H4 handler `0x140207D40` case `0x21` sets an
    /// attachment's `Sound RTPCs` value on the loop record's `+28`): a value
    /// set on it moves only the voice posted on it, and unregistering it
    /// (`forget_emitter`) drops its value and leaves the owner's emitter's.
    #[test]
    fn a_loop_emitters_parameter_moves_only_its_voice_and_goes_with_it() {
        let parameter = 1_234_567;
        let mut s = sound(101, 1, 0, &[]);
        s.base.rtpcs.push(Rtpc {
            game_parameter_id: parameter,
            parameter: RtpcParameter::VOLUME,
            curve_id: 1,
            scaling: CurveScaling::None,
            points: vec![GraphPoint { from: 0.0, to: -96.0, interpolation: CurveShape::Linear }, GraphPoint { from: 1.0, to: 0.0, interpolation: CurveShape::Linear }],
        });
        let mut g = WwiseGraph::new(PathBuf::from("/kit/sound/pc"), None);
        for o in [HircObject::Sound(s), play(50, 101, 0, 0), event_object(1, &[50])] {
            g.insert(7, o);
        }
        g.add_streamed(1);
        let mut rt = WwiseRuntime::new(WwiseConfig::default());
        let mut out = Vec::new();
        rt.set_graph(Arc::new(g), 0, &mut out);
        let w = WorldId { slot: 3, generation: 0 };
        let (owner, loop_emitter) = (OwnerId { world: w, slot: 1, generation: 0 }, OwnerId { world: w, slot: 2, generation: 0 });
        out.clear();
        rt.post(RequestId { world: w, serial: 1 }, owner, 1, "play", None, 0, &mut out);
        rt.post(RequestId { world: w, serial: 2 }, loop_emitter, 1, "play", None, 0, &mut out);
        let voices: Vec<VoiceKey> = out.iter().filter_map(|o| if let WwiseOutput::Start(s) = o { Some(s.voice) } else { None }).collect();
        assert_eq!(voices.len(), 2);
        let (one_shot, looping) = (voices[0], voices[1]);
        rt.set_game_parameter(Some(loop_emitter), parameter, 0.5, 0.0);
        assert!((rt.voice_mix(looping).volume_db + 48.0).abs() < 1e-3, "{}", rt.voice_mix(looping).volume_db);
        assert!(rt.voice_mix(one_shot).volume_db.abs() < 1e-3, "the owner's voice is untouched: {}", rt.voice_mix(one_shot).volume_db);
        rt.set_game_parameter(Some(owner), parameter, 0.25, 0.0);
        assert!((rt.voice_mix(one_shot).volume_db + 72.0).abs() < 1e-3);
        assert!((rt.voice_mix(looping).volume_db + 48.0).abs() < 1e-3, "the loop's emitter keeps its own value");
        // Unregistered: its value goes; the owner's stays.
        rt.forget_emitter(loop_emitter);
        assert!(rt.voice_mix(looping).volume_db.abs() < 1e-3, "unset again: {}", rt.voice_mix(looping).volume_db);
        assert!((rt.voice_mix(one_shot).volume_db + 72.0).abs() < 1e-3);
    }
}
