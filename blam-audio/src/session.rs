//! The playback session (spec §2.1–§2.4, §3.2, §4): it takes the sound
//! world's [`SoundBatch`]es, maps their world times onto the monotonic
//! mix-frame timeline ([`crate::scheduler`]), plays each request's queue of
//! pieces gaplessly and in order through [`Voice`]s, mixes them per world
//! ([`crate::mix`]) and reports [`PlaybackFeedback`] in the order things
//! happened.
//!
//! **The session never decides a game rule.** It never draws a random
//! number, never chooses a successor piece and never retries a choice. When
//! a continuing request's queue runs dry it reports
//! [`PlaybackFeedback::Starved`], holds silence and waits for the world
//! (spec §2.3), for at most the stream stall budget
//! ([`SessionConfig::stream_stall_ms`]): a queue the world never tops up
//! ends `TimedOut` (coverage.md #8).
//!
//! # Rules this module keeps
//!
//! - **Order.** A world's ops apply in batch order at their mapped frame;
//!   an op without a time (a queue change, a cancel, a control) takes the
//!   time of the timed op before it in the batch (or the batch's start), so
//!   Stop-then-Play stays in that order (spec §4.2). Rendering splits at
//!   every op's exact frame, and a voice starts its next piece at the frame
//!   after its last one, inside the block.
//! - **Late events** (spec §4.1): stops, cancels and releases apply at
//!   once; a one-shot start later than its `max_lateness_ms` ends
//!   [`SilenceReason::Expired`] without a voice; a persistent start starts
//!   now (reconstructed at the current position); nothing is burst-replayed.
//! - **One terminal outcome.** Every `Start` the session takes in gets
//!   exactly one [`PlaybackFeedback::Ended`], whether it played, expired,
//!   failed, was cancelled before starting or its world was retired. A
//!   second `Start` of a live or ended request is ignored (no resurrection).
//! - **Media failure.** When a piece's media fails (or was never
//!   registered), the request ends with that reason, its queue reported
//!   [`PlaybackFeedback::Unplayed`]: the first piece and a later one alike.
//!   One reason per request; the world decides any fallback.
//! - **Pending media** holds the request's place silently
//!   ([`PlaybackFeedback::Pending`], once per piece); it is never a reroll.
//!   A one-shot still pending past its lateness budget, counted from its
//!   scheduled frame, expires (research `audio-clock.md`: H3, ODST and Reach
//!   stop a still-pending sound at its age deadline; a later completion does
//!   not resurrect it); `INFINITY` waits. An admitted stream whose media
//!   makes no progress for [`SessionConfig::stream_stall_ms`] of service
//!   time ends `TimedOut` (spec §7.2); mix frames rendered ahead of the
//!   host's clock are not waiting.
//! - **Starts not yet begun.** A `Cancel` of a start still waiting for its
//!   frame, a `StopOwner` of its owner, a seek or reload of its world (for
//!   one-shots) and a retirement drop it: one `Ended`, its pieces
//!   `Unplayed`, never admitted.
//! - **Seams.** Consecutive gapless pieces of a request continue the
//!   resampler's fractional phase and interpolate across the seam with the
//!   next piece's first frames ([`Voice::continue_from`]).
//! - **Leases.** A clip is pinned while a voice holds it and unpinned
//!   exactly once when that voice is retired.
//! - **Pieces.** Every piece that rendered gets one `PieceStarted` (mix
//!   frame of its first rendered frame) and one `PieceConsumed` (its last),
//!   even when a fade or cut ended it early; every queued piece that never
//!   rendered is reported `Unplayed` with its generation.
//! - **Generations.** A `Queue` op older than the request's generation is
//!   stale: its pieces come back `Unplayed`. A newer one drops the queued
//!   pieces of older generations. Feedback names the generation of the piece
//!   it is about, so a successor is never confused with what it replaced.
//! - **Wwise posts** (Halo 4 / H2AMP, `wwise-execution.md`). `LoadBanks`
//!   names the packages, the language and the banks a world posts from; the
//!   [`MediaLibrary`] reads each bank once for the process, off the render
//!   path. The session asks it again 100, 300 and 1,000 ms of service time
//!   after a read failed, then only on a new `LoadBanks`, and lets go of the
//!   banks no world of its own names any more. A `PostEvent` is one request:
//!   its world's [`WwiseRuntime`] runs the event's actions, and every voice
//!   they start is an internal request whose feedback stays inside the
//!   session; the post gets `Admitted` and exactly one `Ended` when its
//!   voices and delayed actions are done or it is stopped. A post waits
//!   while its banks load (a one-shot up to its
//!   lateness budget, then `Expired`; a persistent post up to
//!   [`WwiseConfig::bank_wait_ms`], then `TimedOut`). `Cancel` on a post is
//!   the playing-id stop; `StopOwner` stops the owner's posts too. A post
//!   whose event is in a requested bank no package holds ends
//!   `BankUnavailable` naming that bank. A voice's pending media ends it
//!   only after the stall budget without progress (m10-post.md). The
//!   master bus is the world's master gain (control-pcm.md).
//! - **Retirement** ([`AudioSession::retire_world`]) is the one way a world
//!   ends: its fade runs, its requests end `Retired`, its mixer is dropped
//!   and the media it registered is forgotten, except what another world of
//!   the session registered too. While nothing renders (no output device)
//!   nobody hears the fade, so the world ends without it.
//! - **Changed bank files** ([`AudioSession::banks_changed`]): voices that
//!   play from them end, and loops start again from the new file.
//! - **Synchronized tracks** ([`VoiceParams::sync_group`]): the members of
//!   a group hold their first piece until every live member can start, then
//!   start on one frame; a member that ends (cancelled, failed) leaves the
//!   group (sync-pcm.md, reach-timing.md).
//! - **Readiness before slots.** Only a ready request (a voice, or a
//!   decoded head) competes for render slots and takes a logical channel;
//!   one waiting for its media leaves the incumbents playing
//!   (reach-channels.md #2, reach-impulses.md #1 and #6). The stages
//!   occurrence, media, ready, logical channel, first sample and physical
//!   binding are kept apart ([`RequestStages`], h2-cue-channels.md), and a
//!   piece's PCM hand-over is reported on its own
//!   ([`PlaybackFeedback::PieceSubmitted`], reach-timing.md).
//! - **Physical exhaustion** ([`PhysicalPolicy`], voice-onset.md): Halo 3's
//!   measured per-encoding sources bind in request order and a ready sound
//!   with none free stops `GameLimit` (reason 7); ODST holds it unstarted
//!   and retries; over the host's render slots the rest advance virtually
//!   (`HostBudget`).
//! - **Title timing** ([`AudioSession::set_world_game`]): a Halo CE world's
//!   starts land on its sound update's 33 ms scans (`audio-clock.md`).
//! - **Device recovery** ([`AudioSession::rewind_sources`]): after an
//!   endpoint change discarded rendered audio, persistent sources move back
//!   to the last position the old endpoint consumed.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Weak};

use blam_sim::game::world_clock::{Discontinuity, TickTime};
use blam_sim::sound::sound_banks::{BankRequest, BankScope};
use blam_sim::sound::sound_commands::{BatchScope, Bus, FadeCurve, ListenerState, Piece, PieceKind, PlaybackFeedback, QueueMode, SilenceReason, SoundBatch, SoundOp, VoiceParams, VoiceSpatial};
use blam_sim::sound::sound_environment_definitions::FilterPairs;
use blam_sim::sound::sound_ids::{MediaId, ProducerKind, QueueGeneration, RequestId, RoleId, WorldId};
use blam_sim::sound::sound_media::{MediaRef, MediaSource, PlannedMedia};
use blam_tags::audio::wwise::hirc_records::LoopCount;
use blam_tags::game::GameId;

use crate::audio_rules::AudioRules;
use crate::diagnostics::{DecisionEvent, EventLog, GainStages, PieceSnapshot, RequestSnapshot, RequestStages, SoundSnapshot, StateCounts, TimeSnapshot, dsp_coverage_with_inserts};
use crate::media::{BanksState, MediaLibrary, MediaService, MediaState};
use crate::mix::WorldMix;
use crate::mix::bus::{Ramp, bus_label, db_to_linear, linear_to_db, ms_to_frames};
use crate::media::Clip;
use crate::resample::Phase;
use crate::scheduler::{Anchor, TimeMap};
use crate::voice::{Controls, Envelope, PitchLimits, Voice};
use crate::wwise::curves::Transition;
use crate::wwise::{self, PostReport, VoiceStart, WwiseConfig, WwiseGraph, WwiseOutput, WwiseRuntime};
use crate::mix::SEND_CHANNELS;
use crate::mix::layout::OutputLayout;
use crate::mix::pan::{PanInputs, PanLaw, VoiceOutput};
use crate::{BLOCK_FRAMES, MIX_RATE};

/// The session's limits.
#[derive(Debug, Clone)]
pub struct SessionConfig {
    /// Frames ahead of the current mix frame a freshly anchored world's
    /// first tick lands (default two reference blocks, spec §9).
    pub latency_frames: u64,
    /// Submitted batches waiting for [`AudioSession::service`].
    pub max_pending_batches: usize,
    /// Live requests per world (spec §9: 512 logical requests, a host
    /// ceiling, not an MCC limit). Past it a start ends `HostBudget`.
    pub max_requests_per_world: usize,
    /// Voices rendered audibly across the session (spec §9: 128 physical
    /// render slots); the rest advance silently (virtual) by priority.
    pub max_voices: usize,
    /// Decisions kept in the event log.
    pub event_log: usize,
    /// An admitted stream (a persistent request, or one that has started)
    /// whose next piece's media stays pending this long without progress
    /// ends `TimedOut` (spec §7.2's editor policy: "terminate after 2
    /// seconds without valid byte/frame progress while it is demanding
    /// data"; no game counterpart: the game streams from its own installed
    /// packages, while the preview's may be missing, remounted or on a slow
    /// drive). A not-yet-started one-shot
    /// keeps its own `max_lateness_ms` instead. A request whose queue ran
    /// dry with nothing pending (`Starved`) is held to the same budget,
    /// counted from when it starved. Counted in service time (the `now_ms`
    /// the host passes to [`AudioSession::service`]), not in mix frames:
    /// progress comes from the media service and the world, which run in
    /// host time. `INFINITY` waits.
    pub stream_stall_ms: f32,
    /// The layout the session mixes onto (research `device-output.md` #8:
    /// the sink renders in the endpoint's layout). Stereo by default, the
    /// spec's first reference; a host picks it from the endpoint's channel
    /// count ([`OutputLayout::for_endpoint_channels`]) and an offline
    /// render names the one it wants. [`AudioSession::render_into`] writes
    /// `output_layout.channels()` interleaved channels per frame;
    /// [`AudioSession::set_output_layout`] changes it on a running session.
    pub output_layout: OutputLayout,
}

impl Default for SessionConfig {
    fn default() -> Self {
        SessionConfig { latency_frames: 2 * BLOCK_FRAMES as u64, max_pending_batches: 64, max_requests_per_world: 512, max_voices: 128, event_log: 1024, stream_stall_ms: 2000.0, output_layout: OutputLayout::Stereo }
    }
}

/// Halo 3's stop ramp, milliseconds (research wave 9, g2:139): the platform
/// stop `0x1801D1488`, reached from channel release `0x1800AEFF4` on every
/// stop path (per-tag, per-object, preemption, eviction, ended), sets a
/// deadline 55 ms ahead and arms the voice's XAPO (`0x1801D0B28`, process
/// `0x1801D091C`) for `N = 55 · rate / 1000` frames at the voice's own
/// format rate (2,640 at 48 kHz), applying `gain = clamp(1 − n/N, 0, 1)`:
/// a linear fade to silence. Only a started voice (`+68 & 8`) fades; one
/// not started stops at once. The source frees only once idle
/// (`0x1801D1150` → `0x1801D15CC`), while the logical channel frees at
/// once. Taken here as 55 ms of mix frames: whether XAudio2 runs the XAPO
/// before or after rate conversion is not determinable from the DLL, and
/// the two agree for a voice at its natural pitch. The other titles' stops
/// were not read for this rule.
pub const H3_STOP_RAMP_MS: f32 = 55.0;

/// What a title does when a ready request finds no physical source free
/// (voice-onset.md "Exhaustion differs", with the channel selection /
/// platform bind routines it tabulates: H3 `0x1403CFCA0` / `0x14060A730`,
/// ODST `0x1403341F0` / `0x140576490`, Reach `0x1400C5280` /
/// `0x140279200`; h2-cue-channels.md for Halo 2 `0x42BAE0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Exhaustion {
    /// Stop and detach it with reason 7 (`no_free_channel`); a sibling
    /// already bound keeps its source (Halo 2, Halo 3, Reach). Reported
    /// `GameLimit`.
    Stop,
    /// Leave it in its logical channel, unbound and unstarted, and try
    /// again on the next pass (ODST: the bind returned false without a stop
    /// or detach and its caller at `0x14033DAC3` skipped to the next
    /// channel; touching the channel again once capacity was supplied
    /// succeeded).
    Retry,
    /// No measured rule (Halo CE, Halo 4, H2AMP and the rest): over the
    /// host's render slots a request advances virtually (`HostBudget`).
    Virtualize,
}

/// A title's physical sources ([`AudioRules::physical`]): what exhaustion
/// does, and the per-encoding source counts where they were measured. The
/// session's own render slots
/// ([`SessionConfig::max_voices`]) are a host ceiling on top (spec §9:
/// "Honor smaller title-specific pools ... record `HostBudget` distinctly
/// from game rejection").
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhysicalPolicy {
    pub exhaustion: Exhaustion,
    /// Physical sources for mono, stereo, quad and 5.1 recordings, in that
    /// order; `None`: unmeasured, only the host's slots limit it.
    pub pools: Option<[usize; 4]>,
    /// One pool of sound datums every started sound draws from whatever
    /// its encoding, taken when the start is applied and held until the
    /// request ends; a start that finds it full is refused (`GameLimit`)
    /// with no eviction and no gain comparison. `None`: no such pool.
    pub sources: Option<usize>,
}

/// Halo 2's sound datum pool: `sound_manager.cpp` init `0x430320` makes
/// the "sound sources" data array of 384 datums × 200 bytes (`0x429B10` →
/// `0x4A1520`); `datum_new` `0x4A2BB0` returns −1 when every datum is in
/// use, with no eviction, and `0x42FBA0` logs "ran out of sounds." and
/// returns NONE. Impulses and looping-sound tracks (`0x4F2010`) share it
/// (research wave 9, g1:116). The per-tag, per-object and preemption
/// limits are channel admission (blam-sim), a separate layer.
pub const H2_SOUND_SOURCES: usize = 384;

/// Halo 2's platform sources (Miles sample handles) for mono, stereo, quad
/// and 5.1 recordings. The sound preferences at `0xE5608C` (handed out by
/// `0x4EB640` to the manager init `0x430320`) give 128 mono, 100 stereo
/// and 28 quad channels (256, `MAXIMUM_SOUND_SOURCES`). The platform init
/// `0x48EE30` (from `0x48EB20`, `sound_dsound_pc.cpp`) builds exactly that
/// many sources per type, in contiguous index ranges, each with its own
/// `AIL_allocate_sample_handle` in `0x5D2470`: mono from the driver at
/// dsound globals `+51612`, stereo and quad from the one at `+51608`
/// (`AIL_set_preference(3, 128)` precedes them; any failed allocation
/// fails the whole init). The encoding picks the type (`0x433330`: mono 0,
/// stereo 1, quad 2; `codec` has none) and Halo 2 has no 5.1 encoding, so
/// that slot is unbounded (only the host's slots limit it).
///
/// The source search `0x42BAE0` takes the first source in its type's range
/// that the per-update status snapshot (`0x48E970`, taken by the update
/// `0x431790` before its source walk `0x4337F0`) shows idle and that no
/// channel holds; with none it logs "can't find free channel of type %d",
/// stops that sound with reason 7 (`0x4326E0`) and frees its logical
/// channel (`0x42BA40`); every bound sound keeps its source. A channel stop
/// releases its source at once (`0x48FF50` → `0x5D38D0`:
/// `AIL_end_sample`, state idle). The pools equal the logical channel
/// counts per type, so they bind out only when the logical layer
/// (blam-sim) admits more of a type than the game's own channels would.
pub const H2_PLATFORM_SOURCES: [usize; 4] = [128, 100, 28, usize::MAX];

impl PhysicalPolicy {
    /// The pool a recording of `channels` channels draws from (the platform
    /// format table's widths 1, 2, 4 and 6, h3-capacity.md); `None`: a
    /// layout with no pool of its own (only the host limits it).
    pub fn pool_index(channels: u16) -> Option<usize> {
        match channels {
            1 => Some(0),
            2 => Some(1),
            4 => Some(2),
            6 => Some(3),
            _ => None,
        }
    }
}

/// Why a batch was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnacceptedReason {
    /// The bounded batch queue is full; try again after `service`.
    QueueFull,
    /// The world was retired.
    Retired,
    /// The batch is older than one already taken (epoch or sequence).
    Stale,
    /// The render worker has stopped ([`crate::transport`]).
    Closed,
}

/// A batch the session did not take: it stays the caller's (spec §9 "A
/// rejected batch remains owned by its caller").
#[derive(Debug, Clone, PartialEq)]
pub struct UnacceptedBatch {
    pub batch: SoundBatch,
    pub reason: UnacceptedReason,
}

impl fmt::Display for UnacceptedBatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let why = match self.reason {
            UnacceptedReason::QueueFull => "the batch queue is full",
            UnacceptedReason::Retired => "the world was retired",
            UnacceptedReason::Stale => "the batch is older than one already taken",
            UnacceptedReason::Closed => "the render worker has stopped",
        };
        write!(f, "batch {} of {} not accepted: {why}", self.batch.sequence, self.batch.world)
    }
}

impl std::error::Error for UnacceptedBatch {}

/// What one [`AudioSession::render_into`] call did.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RenderStats {
    pub frames: usize,
    /// Spans the block was split into (at op frames).
    pub spans: usize,
    pub ops_applied: usize,
    /// Ops applied after their mapped frame.
    pub late_ops: usize,
    /// Requests rendered audibly / virtually at the block's start.
    pub voices: usize,
    pub virtual_voices: usize,
    pub peak: f32,
    pub runaway_resets: u32,
}

/// A queued piece and the generation it was queued under.
#[derive(Debug, Clone)]
struct QueuedPiece {
    piece: Piece,
    generation: QueueGeneration,
}

/// One op waiting for its frame.
#[derive(Debug, Clone)]
struct Scheduled {
    frame: i64,
    order: u64,
    op: SoundOp,
}

/// A listener update can submit thousands of spatial changes between future
/// starts. Keep one FIFO per mix frame so inserting an earlier batch never
/// shifts all the later `SoundOp` payloads. Cancellation and retirement must
/// still visit commands in (frame, submission order) order.
#[derive(Default)]
struct Schedule(BTreeMap<i64, VecDeque<Scheduled>>);

impl Schedule {
    fn insert(&mut self, item: Scheduled) {
        let queue = self.0.entry(item.frame).or_default();
        if queue.back().is_none_or(|last| last.order <= item.order) {
            queue.push_back(item);
        } else {
            let index = queue.partition_point(|s| s.order <= item.order);
            queue.insert(index, item);
        }
    }

    fn front(&self) -> Option<&Scheduled> {
        self.0.first_key_value()?.1.front()
    }

    fn pop_due(&mut self, through: i64) -> Option<Scheduled> {
        let mut first = self.0.first_entry()?;
        if *first.key() > through {
            return None;
        }
        let item = first.get_mut().pop_front();
        if first.get().is_empty() {
            first.remove();
        }
        item
    }

    fn retain(&mut self, mut keep: impl FnMut(&Scheduled) -> bool) {
        self.0.retain(|_, queue| {
            queue.retain(&mut keep);
            !queue.is_empty()
        });
    }

    fn iter(&self) -> impl Iterator<Item = &Scheduled> {
        self.0.values().flatten()
    }

    fn drain(&mut self) -> impl Iterator<Item = Scheduled> + use<> {
        std::mem::take(&mut self.0).into_values().flatten()
    }
}

/// Where the feedback, media and log go while a world is worked on.
struct Cx<'a> {
    media: &'a mut MediaService,
    feedback: &'a mut Vec<PlaybackFeedback>,
    log: &'a mut EventLog,
    world: WorldId,
    now_ms: u64,
}

impl Cx<'_> {
    fn note(&mut self, frame: u64, request: Option<RequestId>, decision: &'static str, reason: Option<SilenceReason>) {
        self.log.push(DecisionEvent { frame, world: self.world, request, decision, reason });
    }
}

/// Report pieces that never rendered, grouped by generation in order.
fn report_unplayed(cx: &mut Cx<'_>, request: RequestId, pieces: impl IntoIterator<Item = (QueueGeneration, u32)>) {
    let mut group: Option<(QueueGeneration, Vec<u32>)> = None;
    for (generation, seq) in pieces {
        match &mut group {
            Some((g, seqs)) if *g == generation => seqs.push(seq),
            _ => {
                if let Some((g, seqs)) = group.take() {
                    cx.feedback.push(PlaybackFeedback::Unplayed { request, generation: g, seqs });
                }
                group = Some((generation, vec![seq]));
            }
        }
    }
    if let Some((generation, seqs)) = group {
        cx.feedback.push(PlaybackFeedback::Unplayed { request, generation, seqs });
    }
}

/// Report exact Reach chunk boundaries from the resampler and, separately,
/// the markers finished in the span. Marker feedback preserves its existing
/// ordinal and span-end frame (`0x1405B8D40` stamps only flagged chunks).
fn report_boundaries(cx: &mut Cx<'_>, request: RequestId, voice: &mut Voice, finished: bool, frame: u64) {
    report_reach_chunks(cx, request, voice);
    for chunk in voice.crossed_markers(finished) {
        cx.feedback.push(PlaybackFeedback::ChunkMarker { request, generation: voice.generation, seq: voice.seq, chunk: u32::try_from(chunk).unwrap_or(u32::MAX), frame });
    }
}

fn report_reach_chunks(cx: &mut Cx<'_>, request: RequestId, voice: &mut Voice) {
    let (generation, seq) = (voice.generation, voice.seq);
    let following = voice.reach_following();
    cx.feedback.extend(voice.reach_chunk_crossings().map(|(chunk, count, next_can_transition, frame, resync)| {
        let following = if chunk.saturating_add(1) >= count { following } else { None };
        PlaybackFeedback::ReachChunkProgress { request, generation, seq, chunk, count, next_can_transition, following, resync, frame }
    }));
}

/// A logical request: one start the world made (spec §3.2 "request").
#[derive(Debug)]
struct Request {
    id: RequestId,
    role: RoleId,
    params: VoiceParams,
    generation: QueueGeneration,
    queue: VecDeque<QueuedPiece>,
    current: Option<Voice>,
    /// Voices on their way out: a `Now` fade, an `Overlap`'s outgoing piece,
    /// a crossfade, a release fade.
    fading: Vec<Voice>,
    /// The world's gain on the request (`SetGain`), moving along the
    /// request's own fade curve (`VoiceParams::fade_curve`): Halo 2's
    /// crossfade ramps are sqrt-shaped on both sides (h2-layers.md #3), not
    /// linear. Wwise voices set it every control tick, linearly.
    control: Envelope,
    spatial_from: VoiceSpatial,
    spatial_to: VoiceSpatial,
    spatial_len: u64,
    spatial_done: u64,
    /// The incoming piece's crossfade length, set when a piece hands over
    /// early for the next one's `overlap_ms`.
    overlap_in: Option<u64>,
    any_started: bool,
    last_kind: Option<PieceKind>,
    starved: bool,
    pending_media: Option<MediaId>,
    /// Play what is queued, then end `NaturalEnd`.
    releasing: bool,
    /// Decided; reported once the voices are gone.
    end_reason: Option<SilenceReason>,
    ended: bool,
    last_rendered: Option<u64>,
    last_outcome: Option<SilenceReason>,
    virtual_: bool,
    /// The mix frame the start was scheduled for (its mapped time, not when
    /// it was applied): a pending one-shot's lateness counts from here
    /// (research `audio-clock.md`: the deadline is the pending sound's age
    /// relative to its scheduled start).
    scheduled_frame: i64,
    /// When the media the request waits on became pending, in service time
    /// (ms; [`AudioSession::service`]), for the stream stall deadline.
    pending_since: Option<u64>,
    /// When the queue ran dry with nothing pending (`Starved`), in service
    /// time: the same no-progress deadline applies (coverage.md #8).
    starved_since: Option<u64>,
    /// The seam the last piece left: the next voice continues from it.
    carry: Option<Carry>,
    /// The title of a persistent request whose body keeps its fade across
    /// queued permutations: CE promotes the next buffer on the same
    /// channel, and Halo 2 also keeps its fade across linked permutations.
    body_fade_game: Option<GameId>,
    /// The saved body envelope between pieces. While a piece plays, the
    /// envelope lives on its voice.
    body_fade_at_seam: Option<(PieceKind, Envelope)>,
    /// An explicit low-pass cutoff for every voice (`Some(None)`: bypass).
    lowpass_hz: Option<Option<f32>>,
    /// A Wwise LPF control for every voice (`Some(None)`: bypass), moved
    /// in the measured eighths of a block (`Voice::set_lowpass_control`).
    lowpass_control: Option<Option<f32>>,
    /// A Wwise voice's second, dry-only LPF control
    /// (`Voice::set_dry_lowpass_control`; `None`: no second stage).
    dry_lowpass_control: Option<f32>,
    /// The crosslapped opening computed for the queued continuation
    /// `(generation, seq)`, handed to it through the carry.
    continuation_head: Option<(QueueGeneration, u32, Arc<[f32]>)>,
    /// The title's transmission filter pairs every new voice takes
    /// (`SoundOp::SetTransmissionFilters`; `None`: the fixed stand-ins).
    transmission: Option<FilterPairs>,
    /// The pitch bounds of the request's title.
    pitch: PitchLimits,
    /// When it passed each stage from occurrence to first sample
    /// (h2-cue-channels.md, `RequestStages`).
    stages: RequestStages,
    /// The last piece whose PCM was handed over
    /// ([`PlaybackFeedback::PieceSubmitted`], reported once per piece).
    submitted: Option<(QueueGeneration, u32)>,
    /// The pool of the physical source it holds
    /// ([`PhysicalPolicy::pools`]); released when it ends.
    physical: Option<usize>,
    /// The title's stop ramp, milliseconds ([`H3_STOP_RAMP_MS`]; 0: none):
    /// every stop of a started voice fades linearly over at least this
    /// long. Its physical source stays held until the faded voice retires.
    stop_ramp_ms: f32,
    /// Ready but given no physical source, held unstarted and retried at
    /// the next pass (ODST's exhaustion rule, [`Exhaustion::Retry`]).
    unbound_hold: bool,
    /// This block's render-slot ranking has placed it
    /// (`AudioSession::choose_virtual`); a request ready since takes a slot
    /// left over, or waits for one.
    ranked: bool,
    /// The session's layout and this request's pan law: every voice renders
    /// with it (`Voice::set_output`).
    output: VoiceOutput,
    /// The back pair's gain (a Wwise voice's speaker-matrix callback,
    /// research wave 9 g0:44; 1 otherwise), ramped with the spatial values
    /// from `rear_from` to `rear_to`; `rear_target` is the value the next
    /// [`Self::set_spatial`] moves to.
    rear_from: f32,
    rear_to: f32,
    rear_target: f32,
    /// The speaker routing's inputs beyond the direction (a Wwise voice's
    /// center % and spread): every voice of the request takes them
    /// (`Voice::set_pan_inputs`, which ramps them).
    pan_inputs: PanInputs,
}

/// Where a piece that ran into its queued successor left off: its clip and
/// end (the successor copies one tail frame at startup) and how far the
/// cursor ran past the end. Only the queued piece named here continues it.
#[derive(Debug, Clone)]
struct Carry {
    clip: Arc<Clip>,
    end: u64,
    phase: Phase,
    generation: QueueGeneration,
    seq: u32,
    /// The successor's crosslapped opening (Halo CE Ogg, `ce-vorbis.md`).
    head: Option<Arc<[f32]>>,
    /// A Wwise predecessor whose resampler and low-pass state the
    /// successor carries on (`Voice::continue_render_state`).
    state: Option<Box<Voice>>,
}

impl Request {
    fn new(id: RequestId, role: RoleId, params: VoiceParams, generation: QueueGeneration, pieces: Vec<Piece>, frame: u64) -> Self {
        let spatial = params.spatial;
        let selected = pieces.first().map(|p| p.media);
        Request {
            id,
            role,
            params,
            generation,
            queue: pieces.into_iter().map(|piece| QueuedPiece { piece, generation }).collect(),
            current: None,
            fading: Vec::new(),
            control: Envelope::new(1.0),
            spatial_from: spatial,
            spatial_to: spatial,
            spatial_len: 0,
            spatial_done: 0,
            overlap_in: None,
            any_started: false,
            last_kind: None,
            starved: false,
            pending_media: None,
            releasing: false,
            end_reason: None,
            ended: false,
            last_rendered: None,
            last_outcome: None,
            virtual_: false,
            scheduled_frame: i64::try_from(frame).unwrap_or(i64::MAX),
            pending_since: None,
            starved_since: None,
            carry: None,
            body_fade_game: None,
            body_fade_at_seam: None,
            lowpass_hz: None,
            lowpass_control: None,
            dry_lowpass_control: None,
            continuation_head: None,
            transmission: None,
            // Wwise voices clamp to ±2,400 cents; the classic titles to their
            // Doppler range (`PitchLimits`).
            pitch: if id.serial & WWISE_VOICE_SERIAL != 0 { PitchLimits::WWISE } else { PitchLimits::CLASSIC },
            stages: RequestStages { admitted: Some(frame), media: selected, ..RequestStages::default() },
            submitted: None,
            physical: None,
            stop_ramp_ms: 0.0,
            unbound_hold: false,
            ranked: false,
            output: VoiceOutput::default(),
            rear_from: 1.0,
            rear_to: 1.0,
            rear_target: 1.0,
            pan_inputs: PanInputs::default(),
        }
    }

    /// CE's pitch transition replaces the channel fade in progress. Keep
    /// rendering the outgoing queue through a wrap until the fade expires.
    fn crossfade_ce_body(&mut self, incoming: bool, frames: u64) {
        let envelope = if let Some(voice) = &mut self.current {
            &mut voice.envelope
        } else if let Some((_, envelope)) = &mut self.body_fade_at_seam {
            envelope
        } else if let Some(head) = self.queue.front() {
            &mut self.body_fade_at_seam.insert((head.piece.kind, Envelope::new(1.0))).1
        } else {
            return;
        };
        if incoming {
            *envelope = Envelope::new(0.0);
        }
        envelope.set_span(if incoming { 1.0 } else { 0.0 }, frames, FadeCurve::HaloCePitch);
    }

    fn restart_halo2_body_fade(&mut self, fade_ms: f32) {
        if self.body_fade_game != Some(GameId::Halo2) || self.ended || self.releasing || self.end_reason.is_some() {
            return;
        }
        // 0x432530 stores (int)(seconds * 1000), before the endpoint's
        // additional millisecond is applied by the envelope.
        let frames = ms_to_frames(fade_ms.trunc());
        if let Some(voice) = self.current.as_mut() {
            if matches!(voice.kind, PieceKind::Loop | PieceKind::AltLoop) && voice.has_started() && !voice.is_stopping() {
                voice.envelope.restart_halo2_body_fade(frames);
            }
        } else if let Some((_, envelope)) = self.body_fade_at_seam.as_mut() {
            envelope.restart_halo2_body_fade(frames);
        }
    }

    /// Route every voice of this request (and every later one) with
    /// `inputs` ([`PanInputs`]).
    fn set_pan_inputs(&mut self, inputs: PanInputs) {
        self.pan_inputs = inputs;
        for v in self.current.iter_mut().chain(self.fading.iter_mut()) {
            v.set_pan_inputs(inputs);
        }
    }

    /// The channels a frame of this request's per-plane aux send holds
    /// ([`Self::render_with_planes`]): the bus layout's planes for a Wwise
    /// request on a surround output (`crate::mix::reverb::native_send_layout`), else 0.
    fn send_plane_width(&self) -> usize {
        if self.id.serial & WWISE_VOICE_SERIAL != 0 { crate::mix::reverb::native_send_layout(self.output.layout).map_or(0, OutputLayout::channels) } else { 0 }
    }

    /// Render every voice of this request (and every later one) onto
    /// `output` (`Voice::set_output`).
    fn set_output(&mut self, output: VoiceOutput) {
        self.output = output;
        for v in self.current.iter_mut().chain(self.fading.iter_mut()) {
            v.set_output(output);
        }
    }

    /// Report the head piece's PCM handed over, once per piece
    /// ([`PlaybackFeedback::PieceSubmitted`], reach-timing.md).
    fn note_submitted(&mut self, cx: &mut Cx<'_>, generation: QueueGeneration, seq: u32, frame: u64) {
        if self.submitted == Some((generation, seq)) {
            return;
        }
        self.submitted = Some((generation, seq));
        cx.feedback.push(PlaybackFeedback::PieceSubmitted { request: self.id, generation, seq, frame });
    }

    /// The channel count of what it plays or would start next, when known
    /// (the encoding its physical source is drawn from, h3-capacity.md).
    fn encoding(&self, media: &MediaService) -> Option<u16> {
        if let Some(v) = &self.current {
            return Some(v.clip().channels);
        }
        match media.state(self.queue.front()?.piece.media) {
            MediaState::Ready(clip) => Some(clip.channels),
            _ => None,
        }
    }

    /// Whether it could render now: it has a voice, or the head of its
    /// queue is decoded. A request waiting for its media holds no channel
    /// and competes for none (reach-channels.md #2, reach-impulses.md #1
    /// and #6: readiness comes before any limit; a pending request does not
    /// occupy a slot).
    fn is_ready(&self, media: &MediaService) -> bool {
        if self.ended {
            return false;
        }
        self.has_voice() || self.queue.front().is_some_and(|q| matches!(media.state(q.piece.media), MediaState::Ready(_)))
    }

    /// Drive every voice of this request by a Wwise LPF control (`0..=100`;
    /// `None`: bypass), interpolated in control space across the block
    /// (pitch-pcm.md #2, wwise-dsp.md §1), not as a cutoff in Hz.
    fn set_lowpass_control(&mut self, control: Option<f32>) {
        self.lowpass_control = Some(control);
        self.lowpass_hz = None;
        for v in self.current.iter_mut().chain(self.fading.iter_mut()) {
            v.set_lowpass_control(control);
        }
    }

    /// Drive every voice's dry-only LPF node (a Wwise voice's second
    /// filter, after the room send: `Voice::set_dry_lowpass_control`).
    fn set_dry_lowpass_control(&mut self, control: Option<f32>) {
        self.dry_lowpass_control = control;
        for v in self.current.iter_mut().chain(self.fading.iter_mut()) {
            v.set_dry_lowpass_control(control);
        }
    }

    /// Give every voice of this request (and every later one) the title's
    /// transmission filter pairs (`Voice::set_transmission_filters`).
    fn set_transmission_filters(&mut self, filters: Option<FilterPairs>) {
        self.transmission = filters;
        for v in self.current.iter_mut().chain(self.fading.iter_mut()) {
            v.set_transmission_filters(filters);
        }
    }

    fn has_voice(&self) -> bool {
        self.current.is_some() || !self.fading.is_empty()
    }

    fn spatial_alpha(&self, n: u64) -> f32 {
        if self.spatial_len == 0 { 1.0 } else { ((self.spatial_done.saturating_add(n)) as f32 / self.spatial_len as f32).min(1.0) }
    }

    /// The controls `n` frames from now.
    fn controls_at(&self, n: u64) -> Controls {
        let a = Controls { gain: 0.0, spatial: self.spatial_from, rear_gain: self.rear_from };
        let b = Controls { gain: 0.0, spatial: self.spatial_to, rear_gain: self.rear_to };
        let mut c = Controls::lerp(&a, &b, self.spatial_alpha(n));
        c.gain = self.control.value_after(n);
        c
    }

    fn advance(&mut self, n: u64) {
        self.control.advance(n);
        self.spatial_done = self.spatial_done.saturating_add(n);
    }

    /// The latest spatial value wins; ramp to it over `ramp` frames (one
    /// tick) from wherever the ramp is now. Before anything rendered it
    /// applies at once.
    /// The back pair's gain moves to `rear_target` with it.
    fn set_spatial(&mut self, spatial: VoiceSpatial, ramp: u64) {
        if !self.any_started {
            self.spatial_from = spatial;
            self.spatial_to = spatial;
            self.rear_from = self.rear_target;
            self.rear_to = self.rear_target;
            self.spatial_len = 0;
            self.spatial_done = 0;
            return;
        }
        let now = self.controls_at(0);
        self.spatial_from = now.spatial;
        self.rear_from = now.rear_gain;
        self.rear_to = self.rear_target;
        self.spatial_to = spatial;
        self.spatial_len = ramp.max(1);
        self.spatial_done = 0;
    }

    fn retire_voice(&mut self, cx: &mut Cx<'_>, voice: &Voice) {
        cx.media.unpin(voice.media);
        match voice.last_frame {
            Some(last) => {
                cx.feedback.push(PlaybackFeedback::PieceConsumed { request: self.id, generation: voice.generation, seq: voice.seq, frame: last });
                self.last_rendered = Some(self.last_rendered.map_or(last, |l| l.max(last)));
                self.last_kind = Some(voice.kind);
            }
            None => report_unplayed(cx, self.id, [(voice.generation, voice.seq)]),
        }
    }

    /// Bank files changed ([`AudioSession::banks_changed`]): play no longer
    /// from the old ones. A loop's voices end (over the title's stop ramp,
    /// without one at once) and its queue goes on with the next piece, read
    /// from the new file; any other request that plays from one ends
    /// `Cancelled`. `stale` are the recordings that are read again. Returns
    /// whether a voice of it was cut.
    fn leave_banks(&mut self, cx: &mut Cx<'_>, changed: ChangedBanks<'_>, stale: &BTreeMap<MediaId, PlannedMedia>, frame: u64) -> bool {
        if self.ended {
            return false;
        }
        // A seam prepared into a recording that is read again is prepared
        // anew from what the file holds now.
        if self.queue.iter().any(|q| stale.contains_key(&q.piece.media)) {
            self.carry = None;
            self.continuation_head = None;
            if let Some(v) = self.current.as_mut() {
                v.clear_continuation();
            }
        }
        if !self.current.iter().chain(&self.fading).any(|v| changed.made(v.clip())) {
            return false;
        }
        if !self.params.persistent || self.end_reason.is_some() {
            self.stop(cx, 0.0, SilenceReason::Cancelled, frame);
            return true;
        }
        let (mut leaving, staying): (Vec<Voice>, Vec<Voice>) = std::mem::take(&mut self.fading).into_iter().partition(|v| changed.made(v.clip()));
        self.fading = staying;
        if let Some(v) = self.current.take() {
            if changed.made(v.clip()) {
                leaving.push(v);
                self.carry = None;
                self.continuation_head = None;
                self.overlap_in = None;
                self.body_fade_at_seam = None;
                // Synchronized tracks wait for each other again, so their
                // next pieces share a frame as their first ones did.
                self.any_started &= self.params.sync_group.is_none();
            } else {
                self.current = Some(v);
            }
        }
        let ramp = ms_to_frames(self.stop_ramp_ms);
        for mut v in leaving {
            if ramp == 0 || !v.has_started() {
                self.retire_voice(cx, &v);
                continue;
            }
            if !v.is_stopping() || v.remaining_frames(0.0) > ramp {
                v.fade_out_with(ramp, FadeCurve::Linear);
            }
            self.fading.push(v);
        }
        true
    }

    fn drop_queue(&mut self, cx: &mut Cx<'_>) {
        if self.queue.is_empty() {
            return;
        }
        self.leave_window(cx.media);
        let dropped: Vec<(QueueGeneration, u32)> = self.queue.drain(..).map(|q| (q.generation, q.piece.seq)).collect();
        report_unplayed(cx, self.id, dropped);
    }

    // Queue metadata stays intact for sequence and retirement feedback.
    // Decode only the head, seam successor and one more piece to cover
    // an overlap. As pieces start, replenish the newly exposed position.
    const READ_AHEAD: usize = 3;

    fn fill_window(&self, cx: &mut Cx<'_>, already: usize) {
        for q in self.queue.iter().take(Self::READ_AHEAD).skip(already) {
            cx.media.anticipate(q.piece.media, cx.now_ms);
        }
    }

    fn leave_window(&self, media: &mut MediaService) {
        for q in self.queue.iter().take(Self::READ_AHEAD) {
            media.leave(q.piece.media);
        }
    }

    /// Report `Ended` once the decision is made and the voices are gone.
    fn finish(&mut self, cx: &mut Cx<'_>, frame: u64) {
        if self.ended || self.has_voice() {
            return;
        }
        let Some(reason) = self.end_reason else { return };
        let frame = self.last_rendered.map_or(frame, |l| frame.max(l + 1));
        cx.feedback.push(PlaybackFeedback::Ended { request: self.id, reason, frame });
        cx.note(frame, Some(self.id), "ended", Some(reason));
        self.ended = true;
        self.last_outcome = Some(reason);
    }

    /// Stop: drop the queue, fade what plays over `fade_ms` (0: cut) and end
    /// for `reason` once it is silent. Nothing rendered yet: end at once.
    ///
    /// A title with a stop ramp ([`Self::stop_ramp_ms`], Halo 3) fades a
    /// started voice linearly over the ramp when the requested fade is
    /// shorter (a cut included), for every reason but `Retired` (the host
    /// tearing the world down). The request, and the physical source it
    /// holds, stay until the faded voice retires.
    fn stop(&mut self, cx: &mut Cx<'_>, fade_ms: f32, reason: SilenceReason, frame: u64) {
        if self.ended {
            return;
        }
        self.drop_queue(cx);
        self.end_reason.get_or_insert(reason);
        self.releasing = false;
        self.overlap_in = None;
        self.carry = None;
        self.body_fade_at_seam = None;
        let requested = ms_to_frames(fade_ms);
        let ramp = if reason == SilenceReason::Retired { 0 } else { ms_to_frames(self.stop_ramp_ms) };
        let (n, curve) = if ramp > requested { (ramp, Some(FadeCurve::Linear)) } else { (requested, None) };
        let fade = |v: &mut Voice| match curve {
            Some(c) => v.fade_out_with(n, c),
            None => v.fade_out(n),
        };
        if let Some(mut v) = self.current.take() {
            if n == 0 || !v.has_started() {
                self.retire_voice(cx, &v);
            } else {
                fade(&mut v);
                self.fading.push(v);
            }
        }
        if n == 0 {
            for v in std::mem::take(&mut self.fading) {
                self.retire_voice(cx, &v);
            }
        } else {
            for v in &mut self.fading {
                if !v.is_stopping() || v.remaining_frames(0.0) > n {
                    fade(v);
                }
            }
        }
        self.finish(cx, frame);
    }

    /// `Release`: with a fade, fade out and drop the queue (`Cancelled`);
    /// without, let the queue play out and end `NaturalEnd`.
    fn release(&mut self, cx: &mut Cx<'_>, fade_ms: f32, frame: u64) {
        if self.ended || self.end_reason.is_some() {
            return;
        }
        if fade_ms > 0.0 {
            self.stop(cx, fade_ms, SilenceReason::Cancelled, frame);
        } else {
            self.releasing = true;
            cx.note(frame, Some(self.id), "release: play the queue out", None);
        }
    }

    /// `Queue` (spec §2.3, `QueueMode`).
    fn queue_pieces(&mut self, cx: &mut Cx<'_>, generation: QueueGeneration, mode: QueueMode, pieces: Vec<Piece>, frame: u64) {
        if let QueueMode::AdvanceIfCurrent { playing_generation, playing_seq, next_seq } = mode
            && (!pieces.is_empty()
                || generation != self.generation
                || !self.current.as_ref().is_some_and(|v| v.generation == playing_generation && v.seq == playing_seq && v.has_started() && !v.is_stopping())
                || !self.queue.front().is_some_and(|q| q.generation == generation && q.piece.seq == next_seq))
        {
            cx.note(frame, Some(self.id), "marker advance ignored: its seam is no longer current", Some(SilenceReason::Stale));
            report_unplayed(cx, self.id, pieces.iter().map(|p| (generation, p.seq)));
            return;
        }
        if generation < self.generation || self.ended || self.end_reason.is_some() {
            cx.note(frame, Some(self.id), "queue ignored: superseded generation or ending", Some(SilenceReason::Stale));
            report_unplayed(cx, self.id, pieces.iter().map(|p| (generation, p.seq)));
            return;
        }
        let keeps_head = mode == QueueMode::Append && generation == self.generation && !self.queue.is_empty();
        if generation > self.generation {
            self.leave_window(cx.media);
            let (older, keep): (Vec<QueuedPiece>, Vec<QueuedPiece>) = self.queue.drain(..).partition(|q| q.generation < generation);
            report_unplayed(cx, self.id, older.iter().map(|q| (q.generation, q.piece.seq)));
            self.queue = keep.into();
            self.fill_window(cx, 0);
            self.generation = generation;
            self.body_fade_at_seam = None;
        }
        // Appending behind the same head leaves both prepared and already
        // rendered seams valid. A changed queue head needs a new seam.
        if !keeps_head {
            self.carry = None;
            self.continuation_head = None;
            if let Some(v) = self.current.as_mut() {
                v.clear_continuation();
            }
            // A replacement starts a new wait, even if it uses the same
            // media. Overlap can leave the existing queue head in place.
            if self.queue.is_empty() || matches!(mode, QueueMode::AfterCurrent | QueueMode::Now { .. }) {
                self.pending_media = None;
                self.pending_since = None;
            }
        }
        match mode {
            QueueMode::Append => {}
            QueueMode::AfterCurrent => self.drop_queue(cx),
            QueueMode::AdvanceIfCurrent { .. } => {
                if let Some(v) = self.current.take() {
                    self.retire_voice(cx, &v);
                }
            }
            QueueMode::Now { fade_ms } => {
                self.drop_queue(cx);
                self.overlap_in = None;
                self.body_fade_at_seam = None;
                if let Some(mut v) = self.current.take() {
                    let n = ms_to_frames(fade_ms);
                    if n == 0 || !v.has_started() {
                        self.retire_voice(cx, &v);
                    } else {
                        v.fade_out(n);
                        self.fading.push(v);
                    }
                }
            }
            QueueMode::Overlap => {
                self.overlap_in = None;
                self.body_fade_at_seam = None;
                if let Some(v) = self.current.take() {
                    if v.has_started() {
                        // Plays on to its own end while the new pieces start.
                        self.fading.push(v);
                    } else {
                        self.retire_voice(cx, &v);
                    }
                }
            }
        }
        if !pieces.is_empty() {
            self.starved = false;
            self.starved_since = None;
        }
        let already = self.queue.len();
        self.queue.extend(pieces.into_iter().map(|piece| QueuedPiece { piece, generation }));
        self.fill_window(cx, already);
    }

    /// Start the head of the queue as the current voice. `false` when
    /// nothing can start now (ending, starved, pending, failed).
    fn start_next(&mut self, cx: &mut Cx<'_>, frame: u64) -> bool {
        if self.ended || self.end_reason.is_some() {
            return false;
        }
        loop {
            let Some(front) = self.queue.front() else {
                let finished = self.releasing || (self.any_started && !self.last_kind.is_some_and(PieceKind::continues));
                if finished {
                    self.end_reason = Some(SilenceReason::NaturalEnd);
                } else if !self.starved {
                    // The world tops the queue up; the session never picks.
                    self.starved = true;
                    self.starved_since = Some(cx.now_ms);
                    self.last_outcome = Some(SilenceReason::Starved);
                    cx.feedback.push(PlaybackFeedback::Starved { request: self.id, frame });
                    cx.note(frame, Some(self.id), "queue ran dry: hold silence and wait", Some(SilenceReason::Starved));
                }
                return false;
            };
            let media = front.piece.media;
            match cx.media.request_queued(media, cx.now_ms) {
                MediaState::Ready(clip) => {
                    let Some(q) = self.queue.pop_front() else { return false };
                    cx.media.leave(media);
                    self.fill_window(cx, Self::READ_AHEAD - 1);
                    // A clip read short of its declared length plays what
                    // was read; the short read keeps its own reason
                    // (streaming.md #3, h3-stream-retirement.md).
                    if cx.media.short_read(media).is_some() {
                        cx.note(frame, Some(self.id), "short read: the piece plays only the frames read", Some(SilenceReason::ShortRead));
                    }
                    let mut voice = Voice::with_curve(&q.piece, q.generation, clip, self.params.fade_curve);
                    voice.set_pitch_limits(self.pitch);
                    voice.set_output(self.output);
                    voice.set_pan_inputs(self.pan_inputs);
                    // A Wwise voice's room send is the aux path's own level
                    // (`Voice::set_send_apart`, `wwise_voice_controls`).
                    voice.set_send_apart(voice.is_fixed_point());
                    voice.set_lowpass_hz(self.lowpass_hz);
                    if let Some(control) = self.lowpass_control {
                        voice.set_lowpass_control(control);
                        voice.set_dry_lowpass_control(self.dry_lowpass_control);
                    }
                    if let Some(c) = self.carry.take()
                        && c.generation == q.generation
                        && c.seq == q.piece.seq
                    {
                        // A continuous seam: start where the last piece's
                        // cursor ran past its end, reading its tail before.
                        if let Some(previous) = &c.state {
                            voice.continue_render_state(previous);
                        }
                        voice.continue_from(&c.clip, c.end, c.phase);
                        if let Some(head) = c.head {
                            voice.set_head(head);
                        }
                    }
                    if self.transmission.is_some() {
                        voice.set_transmission_filters(self.transmission);
                    }
                    // Reach's marker chunks: where each ends in this clip
                    // (`MediaRef::marker_chunk_ends`, placed in proportion
                    // to the chunks' encoded sizes).
                    if let Some(ends) = cx.media.marker_chunk_ends(media).filter(|e| !e.is_empty()) {
                        let end = voice.end() as f64;
                        voice.set_marker_frames(ends.iter().map(|f| (f64::from(f.clamp(0.0, 1.0)) * end).round() as u64).collect());
                    }
                    if voice.is_finished() {
                        cx.note(frame, Some(self.id), "empty piece skipped", Some(SilenceReason::CorruptData));
                        report_unplayed(cx, self.id, [(q.generation, q.piece.seq)]);
                        continue;
                    }
                    cx.media.pin(media);
                    let body_fade = self.body_fade_at_seam.take();
                    if let Some(n) = self.overlap_in.take() {
                        voice.fade_in(n);
                    } else if let Some((kind, envelope)) = body_fade
                        && voice.kind == kind
                        && q.piece.fade_in_ms <= 0.0
                    {
                        voice.envelope = envelope;
                    }
                    self.current = Some(voice);
                    self.starved = false;
                    self.starved_since = None;
                    self.pending_media = None;
                    self.pending_since = None;
                    if self.stages.ready.is_none() {
                        self.stages.ready = Some(frame);
                        if self.stages.media.is_none() {
                            self.stages.media = Some(media);
                        }
                    }
                    // The voice is its logical channel: taken on readiness,
                    // never before (h2-cue-channels.md: the delayed cue
                    // "took channel 1 on readiness").
                    if self.stages.logical.is_none() {
                        self.stages.logical = Some(frame);
                        cx.note(frame, Some(self.id), "ready: took a logical channel", None);
                    }
                    self.note_submitted(cx, q.generation, q.piece.seq, frame);
                    return true;
                }
                MediaState::Pending => {
                    if self.pending_media != Some(media) {
                        self.pending_media = Some(media);
                        self.pending_since = Some(cx.now_ms);
                        self.last_outcome = Some(SilenceReason::BankPending);
                        cx.feedback.push(PlaybackFeedback::Pending { request: self.id, media });
                        cx.note(frame, Some(self.id), "media pending: hold the place", Some(SilenceReason::BankPending));
                    }
                    return false;
                }
                MediaState::Failed { reason, .. } => {
                    cx.note(frame, Some(self.id), "piece media failed", Some(reason));
                    self.drop_queue(cx);
                    self.end_reason = Some(reason);
                    return false;
                }
                MediaState::Unknown => {
                    cx.note(frame, Some(self.id), "piece media not registered", Some(SilenceReason::MissingMedia));
                    self.drop_queue(cx);
                    self.end_reason = Some(SilenceReason::MissingMedia);
                    return false;
                }
            }
        }
    }

    /// Whether the head of the queue could start now: its clip is decoded
    /// (asking the media service, so a load starts), or the queue is empty
    /// (nothing to align: an empty member never holds its group back). A
    /// request that already started counts as ready.
    fn head_ready(&self, cx: &mut Cx<'_>) -> bool {
        if self.any_started || self.current.is_some() {
            return true;
        }
        match self.queue.front() {
            Some(front) => matches!(cx.media.request_queued(front.piece.media, cx.now_ms), MediaState::Ready(_)),
            None => true,
        }
    }

    /// A request held for its synchronized partners (or, unbound, for a
    /// physical source): keep the head's media bookkeeping (pending once,
    /// the stall clock, failure ends the request) without starting a voice.
    /// `submit`: a ready head counts as submitted (a synchronized track
    /// hands over its PCM and waits for its partner, reach-timing.md; an
    /// unbound request has no source to submit to).
    fn poll_head(&mut self, cx: &mut Cx<'_>, frame: u64, submit: bool) {
        if self.ended || self.end_reason.is_some() {
            self.finish(cx, frame);
            return;
        }
        let Some((media, generation, seq)) = self.queue.front().map(|q| (q.piece.media, q.generation, q.piece.seq)) else { return };
        match cx.media.request_queued(media, cx.now_ms) {
            MediaState::Ready(_) => {
                self.pending_media = None;
                self.pending_since = None;
                if submit {
                    self.note_submitted(cx, generation, seq, frame);
                }
            }
            MediaState::Pending => {
                if self.pending_media != Some(media) {
                    self.pending_media = Some(media);
                    self.pending_since = Some(cx.now_ms);
                    self.last_outcome = Some(SilenceReason::BankPending);
                    cx.feedback.push(PlaybackFeedback::Pending { request: self.id, media });
                    cx.note(frame, Some(self.id), "media pending: hold the place", Some(SilenceReason::BankPending));
                }
            }
            MediaState::Failed { reason, .. } => {
                cx.note(frame, Some(self.id), "piece media failed", Some(reason));
                self.drop_queue(cx);
                self.end_reason = Some(reason);
                self.finish(cx, frame);
            }
            MediaState::Unknown => {
                cx.note(frame, Some(self.id), "piece media not registered", Some(SilenceReason::MissingMedia));
                self.drop_queue(cx);
                self.end_reason = Some(SilenceReason::MissingMedia);
                self.finish(cx, frame);
            }
        }
    }

    fn note_started(&mut self, cx: &mut Cx<'_>, was_started: bool, voice_first: Option<u64>, generation: QueueGeneration, seq: u32) {
        if !was_started && let Some(frame) = voice_first {
            cx.feedback.push(PlaybackFeedback::PieceStarted { request: self.id, generation, seq, frame });
            self.any_started = true;
            if self.stages.first_sample.is_none() {
                self.stages.first_sample = Some(frame);
            }
        }
    }

    /// The physical stage: the first frame the request rendered a sample
    /// in an audible render slot (not virtual, within the host voice
    /// budget). A request that starts virtual has a first sample but no
    /// binding until it is audible (h2-cue-channels.md: a logical channel
    /// with no platform source has not established an onset).
    fn note_bound(&mut self, cx: &mut Cx<'_>, audible: bool, start: u64) {
        if audible
            && self.stages.bound.is_none()
            && let Some(first) = self.stages.first_sample
        {
            let frame = first.max(start);
            self.stages.bound = Some(frame);
            cx.note(frame, Some(self.id), "bound to an audible render slot", None);
        }
    }

    /// Render `len` frames starting at mix frame `start` into the span's
    /// bus (span-local, interleaved in the layout) and send (stereo)
    /// buffers.
    fn render(&mut self, cx: &mut Cx<'_>, direct: &mut [f32], send: &mut [f32], start: u64, len: usize) {
        self.render_with_planes(cx, direct, send, None, start, len);
    }

    /// [`Self::render`], also adding each voice's per-plane aux send into
    /// `planes` (span-local, [`Self::send_plane_width`] channels a frame:
    /// `Voice::render_with_planes`).
    fn render_with_planes(&mut self, cx: &mut Cx<'_>, direct: &mut [f32], send: &mut [f32], mut planes: Option<&mut [f32]>, start: u64, len: usize) {
        let ch = self.output.layout.channels();
        let pw = self.send_plane_width();
        if self.ended {
            return;
        }
        let audible = !self.virtual_;
        let c_start = self.controls_at(0);
        let c_end = self.controls_at(len as u64);
        let span = len.max(1) as f32;
        let at = |off: usize| Controls::lerp(&c_start, &c_end, off as f32 / span);

        // Outgoing voices over the whole span.
        let mut i = 0;
        while i < self.fading.len() {
            let Some(v) = self.fading.get_mut(i) else { break };
            let was = v.has_started();
            let p = v.render_with_planes(direct, send, planes.as_deref_mut(), len, [&c_start, &c_end], audible, start);
            let (first, generation, seq) = (v.first_frame, v.generation, v.seq);
            self.note_started(cx, was, first, generation, seq);
            report_boundaries(cx, self.id, &mut self.fading[i], p.finished, start + p.frames as u64);
            if p.finished {
                let v = self.fading.remove(i);
                self.retire_voice(cx, &v);
            } else {
                i += 1;
            }
        }

        // The current piece, then the next, gaplessly.
        let mut off = 0usize;
        while off < len {
            if self.current.is_none() && !self.start_next(cx, start + off as u64) {
                break;
            }
            let Some(voice) = self.current.as_mut() else { break };
            let mut n = len - off;
            // A next piece with an overlap starts that long before this one
            // ends, crossfading (Reach's `crossfade alt loop`).
            if !voice.is_stopping()
                && let Some(next) = self.queue.front()
            {
                let overlap = ms_to_frames(next.piece.overlap_ms);
                if overlap > 0 {
                    let remaining = voice.remaining_frames(at(off).spatial.pitch_cents);
                    if remaining <= overlap {
                        if let Some(mut outgoing) = self.current.take() {
                            outgoing.fade_out(remaining);
                            let d = direct.get_mut(off * ch..).unwrap_or_default();
                            let s = send.get_mut(off * SEND_CHANNELS..).unwrap_or_default();
                            let pl = planes.as_deref_mut().map(|p| p.get_mut(off * pw..).unwrap_or_default());
                            let was = outgoing.has_started();
                            let p = outgoing.render_with_planes(d, s, pl, len - off, [&at(off), &c_end], audible, start + off as u64);
                            let (first, generation, seq) = (outgoing.first_frame, outgoing.generation, outgoing.seq);
                            self.note_started(cx, was, first, generation, seq);
                            report_boundaries(cx, self.id, &mut outgoing, p.finished, start + (off + p.frames) as u64);
                            if p.finished {
                                self.retire_voice(cx, &outgoing);
                            } else {
                                self.fading.push(outgoing);
                            }
                        }
                        self.overlap_in = Some(remaining.max(1));
                        continue;
                    }
                    n = n.min(usize::try_from(remaining - overlap).unwrap_or(usize::MAX));
                }
            }
            let Some(voice) = self.current.as_mut() else { break };
            if !voice.clip().reach_chunks.is_empty() {
                let following = self.queue.front().and_then(|next| {
                    let MediaState::Ready(clip) = cx.media.state(next.piece.media) else { return None };
                    let (_, eligible) = clip.reach_chunks.iter().find(|&&(end, _)| end > next.piece.start_frame)?;
                    Some((next.generation, next.piece.seq, *eligible))
                });
                voice.set_reach_following(following, start + off as u64);
            }
            // A gapless successor whose clip is ready continues the seam:
            // the voice interpolates into its first frames, and the
            // successor starts at the fractional position this one ran to.
            if !voice.is_stopping()
                && voice.continuation().is_none()
                && let Some(next) = self.queue.front()
                && next.piece.overlap_ms <= 0.0
                && next.piece.fade_in_ms <= 0.0
                && let MediaState::Ready(clip) = cx.media.state(next.piece.media)
                && voice.set_continuation(Arc::clone(&clip), next.piece.start_frame, next.generation, next.piece.seq)
            {
                // Halo CE Ogg: the successor opens with the decoder's
                // crosslap of the two streams, on both sides of the
                // seam (ce-vorbis.md: `0x87B590` calls `ov_crosslap`
                // before the first read; battle1 matched 13/13 joins
                // only with it). Other codecs have no lap state.
                let head = clip.crosslapped_head(voice.clip()).map(Arc::<[f32]>::from);
                if let Some(h) = &head {
                    voice.set_continuation_head(Arc::clone(h));
                }
                self.continuation_head = head.map(|h| (next.generation, next.piece.seq, h));
            }
            let was = voice.has_started();
            let d = direct.get_mut(off * ch..).unwrap_or_default();
            let s = send.get_mut(off * SEND_CHANNELS..).unwrap_or_default();
            let pl = planes.as_deref_mut().map(|p| p.get_mut(off * pw..).unwrap_or_default());
            let p = voice.render_with_planes(d, s, pl, n, [&at(off), &at(off + n)], audible, start + off as u64);
            let (first, generation, seq) = (voice.first_frame, voice.generation, voice.seq);
            self.note_started(cx, was, first, generation, seq);
            if let Some(voice) = self.current.as_mut() {
                report_boundaries(cx, self.id, voice, p.finished, start + (off + p.frames) as u64);
            }
            off += p.frames;
            if p.finished {
                if let Some(v) = self.current.take() {
                    if self.body_fade_game.is_some() && matches!(v.kind, PieceKind::Loop | PieceKind::AltLoop) && !v.is_stopping() {
                        self.body_fade_at_seam = Some((v.kind, v.envelope));
                    }
                    self.carry = match v.continuation() {
                        Some((generation, seq)) if !v.is_stopping() => Some(Carry {
                            clip: Arc::clone(v.clip()),
                            end: v.end(),
                            phase: v.overshoot(),
                            generation,
                            seq,
                            head: self.continuation_head.take().filter(|(g, s, _)| *g == generation && *s == seq).map(|(_, _, h)| h),
                            state: v.is_fixed_point().then(|| Box::new(v.clone())),
                        }),
                        _ => None,
                    };
                    self.retire_voice(cx, &v);
                }
            } else if p.frames == 0 {
                break;
            }
        }
        // Nothing playing and nothing to start: the end conditions.
        if self.current.is_none() && !self.ended && self.end_reason.is_none() && self.queue.is_empty() {
            let _ = self.start_next(cx, start + off as u64);
        }
        if let Some((_, envelope)) = self.body_fade_at_seam.as_mut() {
            envelope.advance((len - off) as u64);
        }
        self.note_bound(cx, audible, start);
        self.finish(cx, start + off as u64);
        self.advance(len as u64);
    }

    fn state_label(&self) -> &'static str {
        if self.ended {
            "ended"
        } else if self.end_reason.is_some() || self.current.as_ref().is_some_and(Voice::is_stopping) {
            "draining"
        } else if self.current.is_some() {
            if self.virtual_ { "virtual" } else { "active" }
        } else if self.starved {
            "starved"
        } else if self.pending_media.is_some() {
            "pending"
        } else if !self.fading.is_empty() {
            "draining"
        } else {
            "waiting"
        }
    }
}

/// One world's playback state.
struct World {
    map: TimeMap,
    scheduled: Schedule,
    requests: BTreeMap<u64, Request>,
    /// Requests that reported `Ended` (serials are never reused within a
    /// world generation).
    ended: HashMap<u64, EndedRequest>,
    /// The recordings registered for the world, as they were planned: its
    /// retirement forgets them, and a changed bank registers those from it
    /// again.
    media: BTreeMap<MediaId, PlannedMedia>,
    listener: ListenerState,
    paused: bool,
    retiring: bool,
    /// When it was retired, in service time (ms).
    retired_ms: u64,
    mix: WorldMix,
    /// The newest `(epoch, sequence)` taken.
    last_batch: Option<(u32, u64)>,
    late_ops: u64,
    expired: u64,
    failed: u64,
    ended_count: u64,
    wwise: WwiseWorld,
    /// The world's title, once the host named it
    /// ([`AudioSession::set_world_game`]); `None` keeps the title-neutral
    /// timing and mix.
    game: Option<GameId>,
    /// How the title's mixer differs from the others.
    rules: &'static AudioRules,
    /// Halo CE: the mix frame its sound update's 33 ms scans count from
    /// (the last anchor or resume).
    scan_anchor: Option<u64>,
    /// The transmission filter pairs the world last sent
    /// (`SoundOp::SetTransmissionFilters`), for requests started later.
    transmission: Option<FilterPairs>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EndedRequest {
    Other,
    SuppressWwiseFallback,
}

impl EndedRequest {
    fn wwise(accepted: bool, reason: SilenceReason) -> Self {
        if accepted || matches!(reason, SilenceReason::Cancelled | SilenceReason::Retired) {
            Self::SuppressWwiseFallback
        } else {
            Self::Other
        }
    }
}

/// Halo CE's sound update runs only once 33 ms have passed since the last
/// one (research `audio-clock.md`, `0x40b4a0`: below 33 ms the caller
/// restores the previous timestamp): calls at 0, 16, 32, 33, 34, 65, 67
/// and 167 ms admitted scans at 33, 67 and 167; a resume at 500 first
/// scanned at 533. Starts are taken in at scans. The session's update is
/// continuous (every mix frame is a call), so its scans fall exactly every
/// 33 ms from the anchor: 1,584 frames.
pub const CE_SCAN_FRAMES: u64 = 33 * MIX_RATE as u64 / 1000;

/// The first Halo CE scan at or after `frame`, counting from `anchor`
/// (never the anchor itself: the call at the anchor is not a scan, and a
/// resume's next eligible call is 33 ms later).
pub fn ce_scan_frame(anchor: u64, frame: i64) -> i64 {
    let anchor = i64::try_from(anchor).unwrap_or(i64::MAX);
    let period = CE_SCAN_FRAMES as i64;
    let since = frame.saturating_sub(anchor).max(1);
    let k = (since + period - 1) / period;
    anchor.saturating_add(k.max(1).saturating_mul(period))
}

impl World {
    /// A world mixing onto `layout`.
    fn with_layout(layout: OutputLayout) -> Self {
        let mut w = World::new();
        w.mix.set_layout(layout);
        w
    }

    /// Where this world's voices render: its layout, and the pan law of a
    /// Wwise voice (`wwise`) or of the title's classic voices
    /// ([`AudioRules::pan`], a Wwise title's classic requests keeping
    /// equal power so their send is the stereo reference's).
    fn voice_output(&self, wwise: bool) -> VoiceOutput {
        let law = if wwise {
            PanLaw::Wwise
        } else {
            match self.rules.pan {
                PanLaw::Wwise => PanLaw::EqualPower,
                law => law,
            }
        };
        VoiceOutput { layout: self.mix.layout(), law }
    }

    /// Mix onto `layout` from the next span (a device change): the buses,
    /// rooms and mixers ([`WorldMix::set_layout`]) and every voice. Also
    /// renews each request's pan law from the world's title.
    fn set_layout(&mut self, layout: OutputLayout) {
        self.mix.set_layout(layout);
        // A new layout restarts the native instances from their blocks
        // (`Reverb::set_native_layout`): their RTPC values are written again.
        self.wwise.aux_fx_written.clear();
        let classic = self.voice_output(false);
        let wwise = self.voice_output(true);
        for r in self.requests.values_mut() {
            r.set_output(classic);
        }
        for v in self.wwise.voices.values_mut() {
            v.request.set_output(wwise);
        }
    }

    fn new() -> Self {
        World {
            map: TimeMap::new(),
            scheduled: Schedule::default(),
            requests: BTreeMap::new(),
            ended: HashMap::new(),
            media: BTreeMap::new(),
            listener: ListenerState::default(),
            paused: false,
            retiring: false,
            retired_ms: 0,
            mix: WorldMix::new(BLOCK_FRAMES),
            last_batch: None,
            late_ops: 0,
            expired: 0,
            failed: 0,
            ended_count: 0,
            wwise: WwiseWorld::default(),
            game: None,
            rules: AudioRules::of(None),
            scan_anchor: None,
            transmission: None,
        }
    }

    /// Register a recording the world plays.
    fn register(&mut self, media: &mut MediaService, planned: PlannedMedia) {
        media.register(planned.clone());
        self.media.insert(planned.media.id, planned);
    }

    /// The serials of requests held this span for their synchronized
    /// partners ([`VoiceParams::sync_group`]): when any live member of a
    /// group cannot start yet, every member that has not started waits
    /// (keeping its media bookkeeping), so all first samples share one
    /// frame (sync-pcm.md: "neither outputs before both ready"; the
    /// `synchronized_requests` contract). Ended or ending members have left
    /// the group (a cancelled partner is discharged).
    fn sync_holds(&mut self, cx: &mut Cx<'_>, frame: u64) -> Vec<u64> {
        let mut groups: BTreeMap<u32, Vec<u64>> = BTreeMap::new();
        for (&serial, r) in &self.requests {
            if let Some(g) = r.params.sync_group
                && !r.ended
                && r.end_reason.is_none()
            {
                groups.entry(g).or_default().push(serial);
            }
        }
        let mut held = Vec::new();
        for members in groups.values() {
            if members.len() < 2 {
                continue;
            }
            let ready = members.iter().all(|serial| self.requests.get(serial).is_none_or(|r| r.head_ready(cx)));
            if ready {
                continue;
            }
            for serial in members {
                if let Some(r) = self.requests.get_mut(serial)
                    && !r.any_started
                    && r.current.is_none()
                {
                    r.poll_head(cx, frame, true);
                    held.push(*serial);
                }
            }
        }
        held
    }

    /// Move every eligible source back by `frames` output frames: the
    /// current piece of each persistent request (and Wwise voice) that is
    /// not fading out. Returns `(rewound, fell short)`: sources moved, and
    /// those whose piece started after the consumed position (resumed at
    /// the piece's start instead, traced).
    fn rewind(&mut self, cx: &mut Cx<'_>, frames: u64, frame: u64) -> (usize, usize) {
        let mut moved = 0usize;
        let mut short = 0usize;
        let mut one = |r: &mut Request, cx: &mut Cx<'_>| {
            if r.ended || r.end_reason.is_some() {
                return;
            }
            let cents = r.controls_at(0).spatial.pitch_cents;
            let id = r.id;
            let Some(v) = r.current.as_mut().filter(|v| !v.is_stopping() && v.has_started()) else { return };
            let back = v.rewind(frames, cents);
            v.note_reach_resync(frame);
            report_reach_chunks(cx, id, v);
            moved += 1;
            if back < frames {
                short += 1;
                cx.note(frame, Some(id), "device recovery: the piece began after the consumed position; resumed at its start", None);
            } else {
                cx.note(frame, Some(id), "device recovery: resumed from the consumed position", None);
            }
        };
        for r in self.requests.values_mut() {
            one(r, &mut *cx);
        }
        for v in self.wwise.voices.values_mut() {
            if !v.is_over() {
                one(&mut v.request, &mut *cx);
            }
        }
        (moved, short)
    }

    fn schedule(&mut self, frame: i64, order: u64, op: SoundOp) {
        self.scheduled.insert(Scheduled { frame, order, op });
    }

    /// The frame of the start or post a request still waits for, when `item`
    /// is a queue, gain or release change of it: there is nothing to change
    /// before it begins (a travel or effect delay, Halo CE's sound scan), so
    /// the change waits with it. Spatial updates refresh the waiting start
    /// directly, while cancellation still has to run before it.
    fn pending_start_frame(&self, item: &Scheduled) -> Option<i64> {
        let request = match &item.op {
            SoundOp::Queue { request, .. } | SoundOp::SetGain { request, .. } | SoundOp::Release { request, .. }
            | SoundOp::CrossfadeHaloCePitch { request, .. } => request,
            _ => return None,
        };
        if self.requests.contains_key(&request.serial) || self.wwise.posts.contains_key(&request.serial) || self.ended.contains_key(&request.serial) {
            return None;
        }
        self.scheduled.iter().find_map(|pending| {
            (pending.order < item.order && matches!(&pending.op, SoundOp::Start { request: id, .. } | SoundOp::PostEvent { request: id, .. } if id == request)).then_some(pending.frame)
        })
    }

    /// Move ended requests out of the live set.
    fn collect_ended(&mut self) {
        let done: Vec<u64> = self.requests.iter().filter(|(_, r)| r.ended).map(|(&k, _)| k).collect();
        for k in done {
            if let Some(r) = self.requests.remove(&k) {
                self.ended_count += 1;
                if let Some(reason) = r.last_outcome
                    && !reason.is_ordinary()
                {
                    self.failed += 1;
                    if reason == SilenceReason::Expired {
                        self.expired += 1;
                    }
                }
            }
            self.ended.insert(k, EndedRequest::Other);
        }
    }

    /// Drop starts and posts still scheduled (taken in before `before`, the
    /// order of the op that drops them) that `pick` names: each ends once
    /// with `reason` (its pieces `Unplayed`) without a voice. A delayed
    /// one-shot of a deleted owner, a cancelled request or a timeline a seek
    /// replaced never plays (research `audio-clock.md`, `classic.md`: cancel
    /// unconsumed starts when an owner retires). Returns how many.
    fn cancel_scheduled(&mut self, cx: &mut Cx<'_>, frame: u64, before: u64, reason: SilenceReason, pick: impl Fn(&SoundOp) -> bool) -> usize {
        let World { scheduled, ended, requests, ended_count, failed, wwise, .. } = self;
        let mut dropped = 0usize;
        scheduled.retain(|s| {
            if s.order >= before || !pick(&s.op) {
                return true;
            }
            match &s.op {
                SoundOp::Start { request, generation, pieces, .. } => {
                    if !ended.contains_key(&request.serial) && !requests.contains_key(&request.serial) {
                        report_unplayed(cx, *request, pieces.iter().map(|p| (*generation, p.seq)));
                        cx.feedback.push(PlaybackFeedback::Ended { request: *request, reason, frame });
                        cx.note(frame, Some(*request), "scheduled start dropped before it began", Some(reason));
                        ended.insert(request.serial, EndedRequest::Other);
                        *ended_count += 1;
                        if !reason.is_ordinary() {
                            *failed += 1;
                        }
                    }
                    dropped += 1;
                    false
                }
                SoundOp::PostEvent { request, .. } => {
                    if !ended.contains_key(&request.serial) && !wwise.posts.contains_key(&request.serial) {
                        cx.feedback.push(PlaybackFeedback::Ended { request: *request, reason, frame });
                        cx.note(frame, Some(*request), "scheduled post dropped before it began", Some(reason));
                        ended.insert(request.serial, EndedRequest::wwise(false, reason));
                        *ended_count += 1;
                        if !reason.is_ordinary() {
                            *failed += 1;
                        }
                    }
                    dropped += 1;
                    false
                }
                _ => true,
            }
        });
        dropped
    }

    /// An op whose frame arrived (`at`, `lateness` frames after its own
    /// mapped frame `scheduled`; `order` is its place in the world's ops).
    #[allow(clippy::too_many_arguments)]
    fn apply(&mut self, cx: &mut Cx<'_>, config: &SessionConfig, op: SoundOp, at: u64, lateness: u64, order: u64) {
        let ramp = self.map.frames_per_tick();
        match op {
            SoundOp::Start { request, role, voice, generation, pieces, .. } => {
                if self.requests.contains_key(&request.serial) || self.ended.contains_key(&request.serial) {
                    cx.note(at, Some(request), "duplicate start ignored", Some(SilenceReason::Stale));
                    return;
                }
                let late_ms = lateness as f32 * 1000.0 / MIX_RATE as f32;
                let expired = lateness > 0 && !voice.persistent && late_ms > voice.max_lateness_ms.max(0.0);
                let over_budget = self.requests.len() >= config.max_requests_per_world;
                // The title's sound datum pool (Halo 2's 384, `datum_new`
                // `0x4A2BB0`): full means refused, nothing displaced.
                let pool_full = self.rules.physical.sources.is_some_and(|cap| self.requests.values().filter(|r| !r.ended).count() >= cap);
                if expired || over_budget || pool_full || self.retiring {
                    let reason = if self.retiring {
                        SilenceReason::Retired
                    } else if expired {
                        SilenceReason::Expired
                    } else if pool_full {
                        SilenceReason::GameLimit
                    } else {
                        SilenceReason::HostBudget
                    };
                    report_unplayed(cx, request, pieces.iter().map(|p| (generation, p.seq)));
                    cx.feedback.push(PlaybackFeedback::Ended { request, reason, frame: at });
                    cx.note(at, Some(request), "start not admitted", Some(reason));
                    self.ended.insert(request.serial, EndedRequest::Other);
                    self.ended_count += 1;
                    if !reason.is_ordinary() {
                        self.failed += 1;
                    }
                    if reason == SilenceReason::Expired {
                        self.expired += 1;
                    }
                    return;
                }
                if lateness > 0 {
                    cx.note(at, Some(request), if voice.persistent { "late persistent start: start now" } else { "late start within its budget" }, None);
                }
                // A new owner re-reads a recording whose retries are spent
                // (h3-tail-rerequest.md: a later owner recovered from a zero
                // or error read; `MediaService::rearm_for_owner`).
                for p in &pieces {
                    cx.media.rearm_for_owner(p.media, cx.now_ms);
                }
                let mut r = Request::new(request, role, voice, generation, pieces, at);
                r.fill_window(cx, 0);
                r.set_output(self.voice_output(false));
                r.transmission = self.transmission;
                r.body_fade_game = self.game.filter(|_| self.rules.body_fade && r.params.persistent);
                r.stop_ramp_ms = self.rules.stop_ramp_ms;
                r.scheduled_frame = i64::try_from(at).unwrap_or(i64::MAX).saturating_sub(i64::try_from(lateness).unwrap_or(i64::MAX));
                cx.feedback.push(PlaybackFeedback::Admitted { request, frame: at });
                cx.note(at, Some(request), "admitted", None);
                self.requests.insert(request.serial, r);
            }
            SoundOp::Queue { request, generation, mode, pieces } => match self.requests.get_mut(&request.serial) {
                Some(r) => r.queue_pieces(cx, generation, mode, pieces, at),
                None => {
                    cx.note(at, Some(request), "queue for a request that is not live", Some(SilenceReason::Stale));
                    report_unplayed(cx, request, pieces.iter().map(|p| (generation, p.seq)));
                }
            },
            SoundOp::SetSpatial { request, spatial } => {
                if let Some(r) = self.requests.get_mut(&request.serial) {
                    r.set_spatial(spatial, ramp);
                } else if let Some(p) = self.wwise.posts.get_mut(&request.serial) {
                    // Its voices take it at the next control tick and ramp
                    // to it across that 1,024-frame block (`wwise_block`:
                    // `set_spatial(.., BLOCK_FRAMES)`, the pan inputs ramped
                    // per voice), as the native mixer does: the game's pose
                    // reaches the next audio frame, whose gains move from
                    // the old to the new across that block
                    // (h2amp-motion-impulses.md #2, `0x141419d30`; max
                    // error 6.47e−7 against a scalar per-frame ramp).
                    p.params.spatial = spatial;
                } else if !self.ended.contains_key(&request.serial) {
                    // It waits for its travel or effect delay, or for Halo
                    // CE's scan. It begins where it and the listener are
                    // then, including a move out of earshot.
                    for pending in self.scheduled.0.values_mut().flatten() {
                        if pending.order < order
                            && let SoundOp::Start { request: id, voice, .. } | SoundOp::PostEvent { request: id, voice, .. } = &mut pending.op
                            && *id == request
                        {
                            voice.spatial = spatial;
                            break;
                        }
                    }
                }
            }
            SoundOp::SetGain { request, gain_db, ramp_ms, curve } => {
                if let Some(r) = self.requests.get_mut(&request.serial) {
                    // The request's fade curve shapes the ramp (h2-layers.md
                    // #3: `0x432530` arms both crossfade ramps on the sqrt
                    // law, so at 500 ms of a 1,000 ms crossfade the outgoing
                    // voice is at 0.500974 of a −3 dB track, not the
                    // 0.35 a linear ramp gives). The op's duration is the
                    // whole span: Halo 2's producers already give `D + 1`
                    // (`switch_alternate`, `reverse_crossfade`,
                    // `update_layers`).
                    // An op that names its curve (the Halo 2 / Halo 3
                    // inaudible fade, the games' linear mode whatever the
                    // class's loop mode) takes it for this ramp only.
                    r.control.set_span(db_to_linear(gain_db), ms_to_frames(ramp_ms), curve.unwrap_or(r.params.fade_curve));
                } else if let Some(p) = self.wwise.posts.get_mut(&request.serial) {
                    p.control.set(db_to_linear(gain_db), ms_to_frames(ramp_ms));
                }
            }
            SoundOp::CrossfadeHaloCePitch { request, outgoing } => {
                if self.game != Some(GameId::HaloCe) || request == outgoing || request.world != cx.world || outgoing.world != cx.world {
                    return;
                }
                // 0x8871E7: fade both channels on the *same* scan. A
                // subsequent pitch change has its own independent endpoint.
                let frames = ms_to_frames(500.0);
                if let Some(next) = self.requests.get_mut(&request.serial) {
                    next.crossfade_ce_body(true, frames);
                }
                if let Some(previous) = self.requests.get_mut(&outgoing.serial) {
                    previous.crossfade_ce_body(false, frames);
                    self.schedule(at.saturating_add(frames) as i64, order, SoundOp::Cancel { request: outgoing, fade_ms: 0.0 });
                }
            }
            SoundOp::RestartHalo2BodyFade { request, fade_ms, .. } => {
                if let Some(r) = self.requests.get_mut(&request.serial) {
                    r.restart_halo2_body_fade(fade_ms);
                }
            }
            SoundOp::Release { request, fade_ms, .. } => match self.requests.get_mut(&request.serial) {
                Some(r) => r.release(cx, fade_ms, at),
                None if self.wwise.posts.contains_key(&request.serial) => {
                    // A post ends on its own; a fading release stops it.
                    if fade_ms > 0.0 {
                        let mut outs = Vec::new();
                        self.wwise.runtime.stop_playing(request, fade_ms, at, &mut outs);
                        self.apply_wwise(cx, outs, at);
                    }
                }
                None => cx.note(at, Some(request), "release for a request that is not live", Some(SilenceReason::Stale)),
            },
            SoundOp::Cancel { request, fade_ms } => match self.requests.get_mut(&request.serial) {
                Some(r) => {
                    if !r.any_started {
                        cx.note(at, Some(request), "cancelled before start", Some(SilenceReason::Cancelled));
                    }
                    r.stop(cx, fade_ms, SilenceReason::Cancelled, at);
                }
                None if self.wwise.posts.contains_key(&request.serial) => {
                    // The playing-id stop (h4-sprint.md, h4-overlap.md).
                    let mut outs = Vec::new();
                    self.wwise.runtime.stop_playing(request, fade_ms, at, &mut outs);
                    self.apply_wwise(cx, outs, at);
                }
                None => {
                    // Not begun yet: a start or post still waiting for its
                    // frame ends here, once, without a voice.
                    let serial = request.serial;
                    let pick = |op: &SoundOp| matches!(op, SoundOp::Start { request, .. } | SoundOp::PostEvent { request, .. } if request.serial == serial);
                    if self.cancel_scheduled(cx, at, order, SilenceReason::Cancelled, pick) == 0 {
                        cx.note(at, Some(request), "cancel for a request that is not live", Some(SilenceReason::Stale));
                    }
                }
            },
            SoundOp::CancelUnstarted { request } => {
                if request.world != cx.world {
                    return;
                }
                if let Some(r) = self.requests.get_mut(&request.serial) {
                    if !r.any_started {
                        r.stop(cx, 0.0, SilenceReason::Cancelled, at);
                    }
                } else if let Some(post) = self.wwise.posts.get(&request.serial) {
                    if !post.started {
                        let mut outs = Vec::new();
                        self.wwise.runtime.stop_playing(request, 0.0, at, &mut outs);
                        self.apply_wwise(cx, outs, at);
                        self.collect_wwise(cx, at);
                    }
                } else {
                    let pick = |op: &SoundOp| matches!(op, SoundOp::Start { request: id, .. } | SoundOp::PostEvent { request: id, .. } if *id == request);
                    self.cancel_scheduled(cx, at, order, SilenceReason::Cancelled, pick);
                }
            }
            SoundOp::StopOwner { owner, fade_ms } => {
                for r in self.requests.values_mut().filter(|r| r.role.owner == owner) {
                    r.stop(cx, fade_ms, SilenceReason::Cancelled, at);
                }
                // The owner's starts and posts still waiting for their frame
                // (travel or effect delays) never begin.
                let pick = |op: &SoundOp| matches!(op, SoundOp::Start { role, .. } | SoundOp::PostEvent { role, .. } if role.owner == owner);
                self.cancel_scheduled(cx, at, order, SilenceReason::Cancelled, pick);
                let mut outs = Vec::new();
                self.wwise.runtime.stop_emitter(owner, fade_ms, at, &mut outs);
                self.apply_wwise(cx, outs, at);
                // A Wwise owner's `StopOwner` is its unregister, sent once its
                // posts have drained (blam-sim `drain_emitters`): drop the
                // emitter's state. With a fade, voices still read it while
                // they fade, so it stays.
                if fade_ms <= 0.0 {
                    self.wwise.runtime.forget_emitter(owner);
                }
                cx.note(at, None, "stop owner", Some(SilenceReason::Cancelled));
            }
            SoundOp::PostEvent { request, role, event_id, event_name, voice, external, .. } => {
                if self.requests.contains_key(&request.serial) || self.ended.contains_key(&request.serial) || self.wwise.posts.contains_key(&request.serial) {
                    cx.note(at, Some(request), "duplicate post ignored", Some(SilenceReason::Stale));
                    return;
                }
                let late_ms = lateness as f32 * 1000.0 / MIX_RATE as f32;
                let expired = lateness > 0 && !voice.persistent && late_ms > voice.max_lateness_ms.max(0.0);
                let over_budget = self.requests.len() + self.wwise.posts.len() >= config.max_requests_per_world;
                if expired || over_budget || self.retiring {
                    let reason = if self.retiring {
                        SilenceReason::Retired
                    } else if expired {
                        SilenceReason::Expired
                    } else {
                        SilenceReason::HostBudget
                    };
                    cx.feedback.push(PlaybackFeedback::Ended { request, reason, frame: at });
                    cx.note(at, Some(request), "post not admitted", Some(reason));
                    self.ended.insert(request.serial, EndedRequest::wwise(false, reason));
                    self.ended_count += 1;
                    if !reason.is_ordinary() {
                        self.failed += 1;
                    }
                    if reason == SilenceReason::Expired {
                        self.expired += 1;
                    }
                    return;
                }
                cx.feedback.push(PlaybackFeedback::Admitted { request, frame: at });
                cx.note(at, Some(request), "wwise post admitted", None);
                let lateness_frames = (!voice.persistent && voice.max_lateness_ms.is_finite()).then(|| ms_to_frames(voice.max_lateness_ms.max(0.0)));
                self.wwise.posts.insert(request.serial, WwisePost { params: voice, control: Ramp::new(1.0), accepted: false, started: false });
                let mut outs = Vec::new();
                // An external voice post carries its source descriptor
                // (external-tags.md #4, streaming.md #1).
                self.wwise.runtime.post_external(request, role.owner, event_id, &event_name, external, lateness_frames, at, &mut outs);
                self.apply_wwise(cx, outs, at);
            }
            SoundOp::ExpireWwiseRetry { retry, fallback, .. } => {
                if retry.world != cx.world {
                    return;
                }
                let accepted = self.wwise.posts.get(&retry.serial).is_some_and(|post| post.accepted);
                let suppress = self.ended.get(&retry.serial) == Some(&EndedRequest::SuppressWwiseFallback);
                if accepted || suppress {
                    if let Some(fallback) = fallback.filter(|id| id.world == cx.world) {
                        // This exact request is the next op of the pair, at
                        // this frame, and has a later scheduling order.
                        let pick = |op: &SoundOp| matches!(op, SoundOp::PostEvent { request, .. } if *request == fallback);
                        self.cancel_scheduled(cx, at, u64::MAX, SilenceReason::Cancelled, pick);
                    }
                } else {
                    let mut outs = Vec::new();
                    self.wwise.runtime.expire_waiting_post(retry, SilenceReason::Expired, &mut outs);
                    self.apply_wwise(cx, outs, at);
                    let pick = |op: &SoundOp| matches!(op, SoundOp::PostEvent { request, .. } if *request == retry);
                    self.cancel_scheduled(cx, at, order, SilenceReason::Expired, pick);
                }
            }
            SoundOp::SetSwitch { owner, group, value } => {
                let mut outs = Vec::new();
                self.wwise.runtime.set_switch(Some(owner), group, value, at, &mut outs);
                self.apply_wwise(cx, outs, at);
            }
            SoundOp::SetState { group, value } => {
                let mut outs = Vec::new();
                self.wwise.runtime.set_state(group, value, at, &mut outs);
                self.apply_wwise(cx, outs, at);
            }
            SoundOp::SetGameParameter { owner, parameter, value, ramp_ms } => self.wwise.runtime.set_game_parameter(owner, parameter, value, ramp_ms),
            SoundOp::SetEnvironment { room } => {
                cx.note(at, None, if room.is_some() { "room change" } else { "room cleared: dry (the rooms fade at their own rates)" }, None);
                self.mix.reverb.set_room(room);
            }
            SoundOp::SetRooms { slots } => {
                cx.note(at, None, "room slots", None);
                self.mix.reverb.set_slots(&slots);
            }
            // The Wwise runtime's aux buses (h2amp-relic-emitter-refresh.md,
            // valhalla-rooms.md #2).
            SoundOp::SetAuxSends { owner, sends } => self.wwise_set_aux_sends(cx, owner, sends, at),
            // The speaker-matrix callback's inputs (research wave 9, g0:44
            // / g0:78 (b)).
            SoundOp::SetPlayerWetScalar { scalar } => self.wwise.runtime.set_player_wet_scalar(scalar),
            SoundOp::SetRadioCombo { owner, on } => self.wwise.runtime.set_emitter_radio_combo(owner, on),
            // Reach's slewed obstruction / occlusion pairs: every classic
            // voice's filtered paths, now and later (reach-reverb-device.md).
            SoundOp::SetTransmissionFilters { filters } => {
                cx.note(at, None, "transmission filters", None);
                self.transmission = Some(filters);
                for r in self.requests.values_mut() {
                    r.set_transmission_filters(Some(filters));
                }
            }
            SoundOp::SetBusGain { bus, gain_db, ramp_ms } => self.mix.buses.set(bus, gain_db, ramp_ms),
            SoundOp::SetPaused { paused, fade_ms } => {
                self.paused = paused;
                self.mix.pause.set(if paused { 0.0 } else { 1.0 }, ms_to_frames(fade_ms));
                cx.note(at, None, if paused { "paused" } else { "resumed" }, None);
            }
            // Applied when the batch was taken in.
            SoundOp::RegisterMedia(_) | SoundOp::Prefetch { .. } | SoundOp::SetListener(_) | SoundOp::LoadBanks(_) => {}
        }
        self.collect_wwise(cx, at);
        self.collect_ended();
    }

    /// End every request `Retired` (and every start still scheduled).
    fn retire_all(&mut self, cx: &mut Cx<'_>, frame: u64) {
        for s in self.scheduled.drain() {
            match s.op {
                SoundOp::Start { request, generation, pieces, .. } if !self.ended.contains_key(&request.serial) && !self.requests.contains_key(&request.serial) => {
                    report_unplayed(cx, request, pieces.iter().map(|p| (generation, p.seq)));
                    cx.feedback.push(PlaybackFeedback::Ended { request, reason: SilenceReason::Retired, frame });
                    self.ended.insert(request.serial, EndedRequest::Other);
                }
                SoundOp::PostEvent { request, .. } if !self.ended.contains_key(&request.serial) && !self.wwise.posts.contains_key(&request.serial) => {
                    cx.feedback.push(PlaybackFeedback::Ended { request, reason: SilenceReason::Retired, frame });
                    self.ended.insert(request.serial, EndedRequest::SuppressWwiseFallback);
                }
                _ => {}
            }
        }
        for r in self.requests.values_mut() {
            r.stop(cx, 0.0, SilenceReason::Retired, frame);
        }
        let mut outs = Vec::new();
        self.wwise.runtime.retire(&mut outs);
        self.apply_wwise(cx, outs, frame);
        self.collect_wwise(cx, frame);
        for voice in self.wwise.voices.values() {
            voice.leave_media(cx.media);
        }
        self.wwise.voices.clear();
        self.collect_ended();
    }
}

/// Serials of the internal requests that carry Wwise voices: the top bit
/// set, so they never meet a world's own request serials (which count up
/// from one). They appear only in the decision log and the snapshot.
const WWISE_VOICE_SERIAL: u64 = 1 << 63;

/// What a Wwise voice does when its fade reaches silence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FadeEnd {
    Nothing,
    Stop,
    Pause,
}

/// One voice a Wwise post started (`wwise-execution.md` W1): an internal
/// [`Request`] playing the Sound's WEM, lap after lap for a looping Sound
/// (the runtime is middleware, so it may choose the successors of its own
/// loops), under a fade envelope that moves on the 21 ms control clock (one
/// tick per 1,024-frame block: `wwise-runtime.md` §2) and the runtime's
/// volume, pitch and LPF.
#[derive(Debug)]
struct WwiseVoice {
    key: wwise::VoiceKey,
    playing: RequestId,
    request: Request,
    media: MediaId,
    /// A finite loop's last lap (the whole recording: the outro plays).
    outro: Option<MediaId>,
    /// Later laps restart at frame 0, not the loop start.
    loop_from_start: bool,
    loops: LoopCount,
    /// Laps queued so far.
    laps: u32,
    /// The next piece's sequence number (laps, seeks and restarts).
    next_seq: u32,
    /// Virtual with Resume: holds its position (renders nothing, does not
    /// advance) until it is audible again (virtual-banks.md "Return").
    held: bool,
    source_start_ms: f64,
    at_frame: u64,
    /// Mix frames to play before stopping (a music clip's end).
    stop_after: Option<u64>,
    rendered: u64,
    fade: Transition,
    on_faded: FadeEnd,
    paused: bool,
    /// The control gain has been set once.
    primed: bool,
    /// Decided outside the request (its media failed before a piece).
    failed: Option<SilenceReason>,
    reported: bool,
    /// The bus mixer it renders into: the nearest bus with effect slots on
    /// its output chain (`crate::mix::inserts`); `None`: its classic bus.
    mixer: Option<usize>,
    /// Its length in mix frames once its clip is known (finite loops), to
    /// hand the runtime once (`WwiseRuntime::voice_duration`).
    duration: Option<u64>,
    duration_known: bool,
    /// Its game-defined aux send gain into each bus's room: its emitter's
    /// registered row level per bus (`WwiseRuntime::emitter_aux_levels`),
    /// each moving over one 1,024-frame block when the rows change
    /// (h2amp-duplicate.md). Wwise sends each game object into a shared
    /// aux bus at the object's own level (`SetGameObjectAuxSendValues`,
    /// `0x14034A050`), so two emitters feed one room at different levels
    /// while one of them is dormant on stale rows
    /// (h2amp-relic-emitter-refresh.md).
    aux: Vec<(u32, Ramp)>,
}

impl WwiseVoice {
    fn leave_media(&self, media: &mut MediaService) {
        self.request.leave_window(media);
        media.leave(self.media);
        if let Some(outro) = self.outro {
            media.leave(outro);
        }
    }

    fn new(start: &VoiceStart, params: &VoiceParams, frame: u64) -> Self {
        let id = RequestId { world: start.playing.world, serial: WWISE_VOICE_SERIAL | start.voice };
        let role = RoleId { owner: start.emitter, producer: ProducerKind::Audition, ordinal: start.node, part: 0 };
        let mut params = params.clone();
        // The post's own expiry was settled when it was admitted.
        params.persistent = true;
        let fade = if start.fade_in_ms > 0.0 { Transition::new(0.0, 1.0, start.fade_in_ms, start.fade_curve) } else { Transition::fixed(1.0) };
        WwiseVoice {
            key: start.voice,
            playing: start.playing,
            request: Request::new(id, role, params, QueueGeneration(0), Vec::new(), frame),
            media: start.media.id,
            outro: start.outro.as_ref().map(|m| m.id),
            loop_from_start: start.loop_from_start,
            loops: start.loops,
            laps: 0,
            next_seq: 0,
            held: false,
            source_start_ms: start.source_start_ms,
            at_frame: start.at_frame,
            stop_after: start.stop_after_frames,
            rendered: 0,
            fade,
            on_faded: FadeEnd::Nothing,
            paused: false,
            primed: false,
            failed: None,
            reported: false,
            mixer: None,
            duration: None,
            duration_known: false,
            aux: Vec::new(),
        }
    }

    /// Move each aux send gain to `levels` (`(bus, level)`, one per bus;
    /// a bus it no longer names goes to 0) over `frames` (0: at once).
    /// A gain that reached 0 and stays there is dropped.
    fn set_aux_levels(&mut self, levels: &[(u32, f32)], frames: u64) {
        for (bus, ramp) in &mut self.aux {
            let target = levels.iter().find(|(b, _)| *b == *bus).map_or(0.0, |&(_, l)| l);
            if ramp.target() != target {
                ramp.set(target, frames);
            }
        }
        for &(bus, level) in levels {
            if !self.aux.iter().any(|(b, _)| *b == bus) {
                let mut ramp = Ramp::new(0.0);
                ramp.set(level, frames);
                self.aux.push((bus, ramp));
            }
        }
        self.aux.retain(|(_, r)| r.value() != 0.0 || r.target() != 0.0);
    }

    fn is_over(&self) -> bool {
        self.failed.is_some() || self.request.ended
    }

    /// Queue the next laps of the Sound once its clip is known: the first
    /// from the start offset, later ones from the loop start (the clip of a
    /// looping WEM ends at its `smpl` loop end, `MediaSource::Wem`), enough
    /// to cover `frames` of output. A finite loop's last lap is the whole
    /// recording from the loop start, so it plays through the outro rather
    /// than stopping at the loop end (marked-seeks.md #5); an unbounded one
    /// wraps for ever. A clip still loading holds the voice's place; a
    /// failed one ends it with the failure.
    fn top_up(&mut self, cx: &mut Cx<'_>, frames: usize) {
        if self.is_over() || self.request.end_reason.is_some() {
            return;
        }
        let more = |laps: u32| match self.loops {
            LoopCount::Infinite => true,
            LoopCount::Plays(n) => i64::from(laps) < i64::from(n.max(1)),
        };
        if !more(self.laps) || self.request.queue.len() >= 2 {
            return;
        }
        let clip = match cx.media.request_queued(self.media, cx.now_ms) {
            MediaState::Ready(clip) => clip,
            MediaState::Pending => return,
            MediaState::Failed { reason, .. } => {
                if self.laps == 0 {
                    self.failed = Some(reason);
                }
                return;
            }
            MediaState::Unknown => {
                if self.laps == 0 {
                    self.failed = Some(SilenceReason::MissingMedia);
                }
                return;
            }
        };
        let rate = f64::from(clip.sample_rate.max(1));
        // The voice's length for the runtime's continuous-container
        // scheduling: every lap and the outro's tail from the start offset,
        // in mix frames (pitch left out); unbounded loops have none.
        if !self.duration_known && !matches!(self.loops, LoopCount::Infinite) {
            let outro = match self.outro {
                None => Some(None),
                Some(m) => match cx.media.state(m) {
                    MediaState::Ready(c) => Some(Some(c.frames)),
                    MediaState::Pending => None,
                    _ => Some(None),
                },
            };
            if let Some(outro_frames) = outro {
                let total = SeekSpan::of(&clip, self.loop_from_start, self.loops, outro_frames).total();
                let start = (self.source_start_ms.max(0.0) * rate / 1000.0).round() as u64;
                let mix = (total.saturating_sub(start) as f64 * f64::from(MIX_RATE) / rate).round() as u64;
                self.duration = Some(self.stop_after.map_or(mix, |limit| mix.min(limit)));
                self.duration_known = true;
            }
        }
        let loop_start = if self.loop_from_start { 0 } else { clip.loop_span.map_or(0, |(s, _)| s).min(clip.frames.saturating_sub(1)) };
        let lap = clip.frames.saturating_sub(loop_start).max(1);
        // Laps to cover the block (short loops), bounded.
        let want = (frames as u64 / lap + 2).min(64) as usize;
        let mut pieces = Vec::new();
        while self.request.queue.len() + pieces.len() < want && more(self.laps) {
            let start_frame = if self.laps == 0 { ((self.source_start_ms.max(0.0) * rate / 1000.0).round() as u64).min(clip.frames.saturating_sub(1)) } else { loop_start };
            self.laps += 1;
            let last = !more(self.laps);
            let kind = if last { PieceKind::Impulse } else { PieceKind::Loop };
            // The last lap of a finite loop plays the whole recording.
            let media = if last && self.laps > 1 { self.outro.unwrap_or(self.media) } else { self.media };
            let seq = self.next_seq;
            self.next_seq = self.next_seq.wrapping_add(1);
            pieces.push(Piece { seq, media, kind, gain_db: 0.0, pitch_cents: 0.0, fade_in_ms: 0.0, overlap_ms: 0.0, start_frame, choice: Default::default() });
        }
        if !pieces.is_empty() {
            let frame = self.at_frame;
            // The internal request's feedback stays in the session.
            let mut scratch = Vec::new();
            let mut sub = Cx { media: &mut *cx.media, feedback: &mut scratch, log: &mut *cx.log, world: cx.world, now_ms: cx.now_ms };
            self.request.queue_pieces(&mut sub, QueueGeneration(0), QueueMode::Append, pieces, frame);
        }
    }
}

/// A Wwise Sound's timeline for seeks, in source frames: the first pass is
/// the whole clip (a looping WEM's clip ends at its loop end), each later
/// lap runs from the loop start to the loop end, and a finite loop's last
/// lap is the whole recording from the loop start, so its outro follows
/// (`WwiseVoice::top_up`; marked-seeks.md #4–#5: inclusive loop bounds,
/// a normalized seek spans the finite repeats).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SeekSpan {
    /// The clip's frames (the first pass).
    pub frames: u64,
    pub loop_start: u64,
    /// `None`: loops for ever (a seek folds into the laps; a fraction is of
    /// one pass).
    pub plays: Option<u64>,
    /// The outro recording's frames (the whole recording), when decoded.
    pub outro_frames: Option<u64>,
}

impl SeekSpan {
    fn of(clip: &Clip, loop_from_start: bool, loops: LoopCount, outro_frames: Option<u64>) -> Self {
        let loop_start = if loop_from_start { 0 } else { clip.loop_span.map_or(0, |(s, _)| s).min(clip.frames.saturating_sub(1)) };
        let plays = match loops {
            LoopCount::Infinite => None,
            LoopCount::Plays(n) => Some(u64::try_from(n.max(1)).unwrap_or(1)),
        };
        SeekSpan { frames: clip.frames, loop_start, plays, outro_frames }
    }

    fn lap(&self) -> u64 {
        self.frames.saturating_sub(self.loop_start).max(1)
    }

    /// The duration a normalized seek scales: one pass of an endless loop,
    /// or every play of a finite one plus the outro's tail.
    pub fn total(&self) -> u64 {
        match self.plays {
            None | Some(1) => self.frames,
            Some(n) => {
                let tail = self.outro_frames.map_or(0, |o| o.saturating_sub(self.frames));
                self.frames + (n - 1) * self.lap() + tail
            }
        }
    }

    /// Where `target` source frames into the Sound fall: `(lap number from
    /// 1, start frame, whether that lap plays the outro recording)`.
    pub fn fold(&self, target: u64) -> (u32, u64, bool) {
        let last_of = |media_frames: u64| media_frames.saturating_sub(1);
        if target < self.frames {
            return (1, target, false);
        }
        let lap = self.lap();
        let past = target - self.frames;
        match self.plays {
            None => (u32::try_from(2 + past / lap).unwrap_or(u32::MAX), self.loop_start + past % lap, false),
            Some(1) => (1, last_of(self.frames), false),
            Some(n) => {
                // The last lap (the outro recording) starts after n − 2 more
                // body laps.
                let last_from = (n - 2) * lap;
                if past >= last_from {
                    let end = self.outro_frames.unwrap_or(self.frames);
                    let at = (self.loop_start + (past - last_from)).min(last_of(end));
                    (u32::try_from(n).unwrap_or(u32::MAX), at, self.outro_frames.is_some())
                } else {
                    (u32::try_from(2 + past / lap).unwrap_or(u32::MAX), self.loop_start + past % lap, false)
                }
            }
        }
    }
}

/// A post as the session tracks it.
#[derive(Debug, Clone)]
struct WwisePost {
    params: VoiceParams,
    /// The world's `SetGain` on the post.
    control: Ramp,
    /// Wwise returned a playing ID, even if no PCM ever starts.
    accepted: bool,
    /// A child voice began mixing, even if it has since left the voice map.
    started: bool,
}

/// The rooms (`(bus, level)`), the pass-through weight and the room
/// targets last handed to a world's reverb.
type AuxApplied = (Vec<(u32, f32)>, f32, Vec<(u32, Option<String>)>);

/// A world's Wwise state: its runtime, its posts and their voices.
#[derive(Debug, Default)]
struct WwiseWorld {
    runtime: WwiseRuntime,
    /// The banks this world plays from: the request of its [`BankSet`].
    banks: Option<Arc<BankRequest>>,
    /// The [`BankSet::version`] the runtime last took.
    banks_seen: u64,
    posts: BTreeMap<u64, WwisePost>,
    voices: BTreeMap<wwise::VoiceKey, WwiseVoice>,
    /// The aux buses whose rooms the world's reverb stands in for,
    /// strongest first.
    aux_rooms: Vec<u32>,
    /// The rooms and pass-through weight last handed to the reverb, so an
    /// unchanged publication (the world publishes the shared list every
    /// update: its emitter refresh) does not restart their ramps.
    /// With the rooms' targets ([`Self::aux_targets`]), so a graph that
    /// arrives later (a bus gaining its RoomVerb) is applied.
    aux_applied: Option<AuxApplied>,
    /// Each room bus and where its voices' sends go: the environment of the
    /// reverb room standing in for it, or `None` for a bus returned
    /// unchanged (the pass-through).
    aux_targets: Vec<(u32, Option<String>)>,
    /// [`Self::aux_targets`] resolved to the reverb's slots for one span.
    aux_resolved: Vec<(u32, Option<crate::mix::reverb::OwnSendTarget>)>,
    /// One voice's room send for one span, before its per-bus gains.
    send_scratch: Vec<f32>,
    /// The same voice's per-plane aux send on a surround output, panned as
    /// its dry path to the aux buses' layout (`Voice::render_with_planes`).
    plane_scratch: Vec<f32>,
    /// Aux buses already noted as returning their send unchanged.
    noted_buses: HashSet<u32>,
    /// The master-bus level last handed to the world's master gain, dB
    /// (`WwiseRuntime::master_volume_db`).
    master_db: Option<f32>,
    /// The graph the world's bus mixers were built from: a new graph starts
    /// fresh mixers. Held weakly, so no later graph can lie at its address
    /// and be taken for it.
    mixer_graph: Weak<WwiseGraph>,
    /// Effect objects already noted with their coverage (once each).
    noted_fx: HashSet<u32>,
    /// The values the world's Meters last published, by game parameter.
    meters: BTreeMap<u32, f32>,
    /// Each room's effect RTPC bindings, by the room's environment
    /// (`AuxBusRoom::rtpcs`), as last published ([`World::wwise_aux_fx_rtpcs`]).
    aux_fx_rtpcs: Vec<(String, Vec<blam_tags::audio::wwise::hirc_records::Rtpc>)>,
    /// The value each room's plug-in id last took, by environment, then id:
    /// a write happens when the value changes (the RTPC manager notifies
    /// only a changed value: meter-ducking.md §2), and again whenever the
    /// rooms are handed to the reverb or the layout changes (either may
    /// start a fresh instance from the block, as a new plug-in instance
    /// takes the subscription's current value).
    aux_fx_written: HashMap<String, HashMap<u16, f32>>,
}

/// What a Meter's game parameter takes once when its last writer goes away:
/// the Meter's minimum, −48 dB for every Meter in the inventory
/// (meter-ducking.md §1 limits, §2 "Removing the last writer published
/// −48 dB once").
const METER_REMOVED_DB: f32 = -48.0;

/// A Wwise voice's spatial values, linear level and LPF control this tick:
/// the bank's positioning and attenuation at the emitter's distance replace
/// blam-sim's classic distance gain (FIXES.md #8: a 2D voice is neither
/// attenuated nor panned; a 3D voice takes its attenuation's dry output and
/// pans when spatialized; its cone takes the emitter's facing, its
/// obstruction and occlusion the runtime's measured curves); the room send
/// is the full game-aux output (each room applies the emitter's registered
/// row level per voice: [`WwiseVoice::aux`]); pitch is the runtime's alone (H4's Wwise
/// applies no Doppler), clamped to ±2,400 cents; the two LPF controls
/// ([`WwiseLpf`]: the voice node, the voice's and the attenuation's by
/// maximum; the dry node, the obstruction LPF; acoustic-dsp.md #34), mapped
/// to Hz by the voice (`wwise::dsp::lpf_cutoff_hz`).
///
/// `mixer_db` is the gain of the voice's chain from its bus mixer up
/// (master left out), and `return_db` that of the room returns' mixer: those
/// stages apply at the mixers, after their inserts (control-pcm.md: the
/// inherited Volume before the dialogue EQ; effect-chains.md: BusVolume at
/// the bus output), so the voice leaves them out; 0 without mixers. A
/// spatialized mono voice pans on the measured Wwise law
/// (`crate::mix::pan::wwise_pan_direction`) on the stereo reference; on a
/// layout with rear speakers its direction stays as it is (the voice's
/// route applies the Wwise stereo law to the send and pans the speakers:
/// `crate::mix::pan::route`). The last value is the back pair's gain, the
/// speaker-matrix callback's (`VoiceSpatialMix::rear_gain`).
#[allow(clippy::too_many_arguments)]
fn wwise_voice_controls(runtime: &mut WwiseRuntime, voice: wwise::VoiceKey, emitter: blam_sim::sound::sound_ids::OwnerId, params: &VoiceParams, post_gain: f32, mixer_db: f32, return_db: f32, layout: OutputLayout) -> (VoiceSpatial, f32, WwiseLpf, f32, PanInputs) {
    let distance = params.spatial.distance;
    runtime.set_emitter_distance(emitter, distance);
    // Obstruction and occlusion are the runtime's (its curves, H4's swapped
    // Q arguments: acoustic-dsp.md), not the classic filtered sends.
    runtime.set_emitter_obstruction(emitter, params.spatial.obstruction, params.spatial.occlusion);
    let mix = runtime.voice_mix(voice);
    let place = runtime.voice_spatial(voice, distance, cone_angle(&params.spatial));
    let mut spatial = params.spatial;
    spatial.gain = place.attenuation.dry;
    spatial.spatialized = place.spatialized;
    // The aux path: the game-aux curve and send level (`voice_spatial`),
    // through the aux bus's own chain instead of the dry output bus's
    // (effect-chains.md; the voice's send is apart from the dry spatial
    // gain: `Voice::set_send_apart`). The voice's one send feeds every room
    // (at its own row levels, `WwiseVoice::aux`), so the strongest room's
    // chain stands for each (exact for one room).
    let aux_db = runtime.aux_rooms().first().map_or(0.0, |&(bus, _)| runtime.aux_return_db(bus));
    // The control gain carries the dry chain: swap it for the aux chain.
    spatial.wet = place.wet * db_to_linear((aux_db - return_db) - (runtime.voice_bus_db(voice) - mixer_db));
    if !layout.has_rear() {
        spatial.direction = crate::mix::pan::wwise_pan_direction(spatial.direction);
    }
    // `place.rear_gain` (the speaker-matrix callback's 0.7 and radio fade
    // on output speakers 3 and 4, research wave 9 g0:44) scales the back
    // pair (`crate::mix::pan::route`): audible on quad and wider; a stereo
    // output has only speakers 0 and 1, where it changes nothing.
    let rear = place.rear_gain;
    // The surround panner's center % and spread (`0x1413ED890`: the spread
    // curve at `cos(elevation) × distance`); read only on layouts with
    // rear speakers (`crate::mix::pan::route_with`).
    let pan = PanInputs { center: place.center, spread: runtime.voice_spread(voice, crate::mix::pan::horizontal_distance(distance, params.spatial.direction)), ..PanInputs::default() };
    spatial.occlusion = 0.0;
    spatial.obstruction = 0.0;
    spatial.pitch_cents = wwise::dsp::clamp_pitch(mix.pitch_cents);
    // H4's own dB conversion (m10-routes.md: all four M10 routes matched
    // only with it: 0 dB is 0.999039, −3 dB 0.708816; `0x1413CDC50` family).
    let level = wwise::dsp::db_to_amplitude(mix.volume_db - mixer_db) * post_gain;
    // Two LPF nodes in series (measured in `halo4_tag_test`, see
    // `WwiseLpf`): the voice node takes the maximum of the voice's LPF and
    // the attenuation's (distance, cone and occlusion already merged by
    // maximum in `voice_spatial`); the dry node the obstruction LPF.
    let lpf = WwiseLpf { voice: mix.lpf.max(place.attenuation.lpf).clamp(0.0, 100.0), dry: place.obstruction_lpf.clamp(0.0, 100.0) };
    (spatial, level, lpf, rear, pan)
}

/// A Wwise voice's two LPF controls (`0..=100`, Wwise LPF units), as the
/// H4 spatial stage writes them (`halo4_tag_test`, read 2026-12-16;
/// acoustic-dsp.md #34, which names the same stage in H2AMP `0x1413EAF40`):
/// `0x1413ED890` writes the voice node's control (`+576`) as the maximum of
/// the voice's own LPF (`pbi+204`), the attenuation LPF, the cone LPF
/// (`0x1413D5590`) and the occlusion curve, and the obstruction curve
/// apart (`+580`); `0x1413EC8E0` takes the minimum of each over the
/// listeners, clamps both to `0..=100`, and raises the dry one to a
/// dry-path base the voice carries (`max(pbi+232, obstruction)`; not
/// modeled here, taken as 0). `0x1413D1EF0` then runs node `+640` with the
/// first on the whole source, mixes the auxiliary sends out, runs node
/// `+896` with the second, and mixes the dry output: two biquads in series
/// on the dry path, one on the sends. The LPF-unit → Hz mapping and the
/// curves feeding the controls are as in `wwise::dsp`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
struct WwiseLpf {
    voice: f32,
    dry: f32,
}

/// The angle, radians, between an emitter's facing and its direction to the
/// listener, for a Wwise attenuation cone (`wwise::dsp::cone_factor`);
/// `None` when the facing is unknown (a zero vector) or not finite.
pub fn cone_angle(spatial: &VoiceSpatial) -> Option<f32> {
    let f = spatial.facing;
    let d = spatial.direction;
    let fl = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
    let dl = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    if !(fl > 1e-6 && fl.is_finite() && dl > 1e-6 && dl.is_finite()) {
        return None;
    }
    // `direction` points from the listener to the source; the cone looks
    // from the source to the listener.
    let cos = -(f[0] * d[0] + f[1] * d[1] + f[2] * d[2]) / (fl * dl);
    Some(cos.clamp(-1.0, 1.0).acos())
}

/// What the media library last said about one bank request, for every world
/// of the session that names it.
struct BankSet {
    request: Arc<BankRequest>,
    state: BankSetState,
    /// Another one with every change of `state`, never used twice in a
    /// session: a world that took it has nothing to do.
    version: u64,
    /// Given by the host ([`AudioSession::install_wwise_graph`]): it serves
    /// every request for its packages and language, and the library is not
    /// asked about it.
    installed: bool,
}

enum BankSetState {
    /// `partial`: the graph of the banks read so far (readiness per bank:
    /// `WwiseRuntime::set_partial_graph`). `attempts`: the reads that failed
    /// before this one.
    Loading { partial: Option<Arc<WwiseGraph>>, attempts: u32 },
    Ready(Arc<WwiseGraph>),
    /// Asked for again after 100, 300 and 1,000 ms of service time, then only
    /// on a new `LoadBanks` (spec §7.2 editor policy; no game counterpart:
    /// the game's banks come from its own packages, which do not go missing).
    Failed { reason: SilenceReason, detail: Arc<str>, at_ms: u64, attempts: u32 },
}

/// Retry delays for a failed bank load, milliseconds of service time.
const BANK_RETRY_MS: [u64; 3] = [100, 300, 1_000];

impl BankSet {
    /// A set nobody has asked for yet.
    fn new(request: Arc<BankRequest>) -> Self {
        BankSet { request, state: BankSetState::Loading { partial: None, attempts: 0 }, version: 0, installed: false }
    }

    /// Whether it answers `request`.
    fn serves(&self, request: &Arc<BankRequest>) -> bool {
        if self.installed {
            return self.request.packages == request.packages && self.request.language == request.language;
        }
        Arc::ptr_eq(&self.request, request) || self.request == *request
    }

    /// Whether it was read from packages among `changed`.
    fn is_in(&self, changed: ChangedBanks<'_>) -> bool {
        !self.installed && changed.touch(&self.request.packages)
    }

    /// Whether the library may have something new to say at `now_ms`.
    fn is_due(&self, now_ms: u64) -> bool {
        match &self.state {
            BankSetState::Loading { .. } => true,
            BankSetState::Ready(_) => false,
            BankSetState::Failed { at_ms, attempts, .. } => {
                let delay = usize::try_from(*attempts).ok().and_then(|a| a.checked_sub(1)).and_then(|i| BANK_RETRY_MS.get(i));
                delay.is_some_and(|d| now_ms >= at_ms.saturating_add(*d))
            }
        }
    }

    /// Read everything again: the files changed.
    fn start_over(&mut self, library: &MediaLibrary, versions: &mut u64, now_ms: u64) {
        self.become_state(BankSetState::Loading { partial: None, attempts: 0 }, versions);
        self.ask(library, versions, now_ms);
    }

    /// Ask the library and take its answer; a failed set is read again.
    fn ask(&mut self, library: &MediaLibrary, versions: &mut u64, now_ms: u64) {
        if self.installed {
            return;
        }
        let attempts = match self.state {
            BankSetState::Loading { attempts, .. } | BankSetState::Failed { attempts, .. } => attempts,
            BankSetState::Ready(_) => 0,
        };
        let next = match library.banks(&self.request, None) {
            BanksState::Loading(partial) => BankSetState::Loading { partial, attempts },
            BanksState::Ready(banks) => BankSetState::Ready(banks.graph),
            BanksState::Failed(reason, detail) => BankSetState::Failed { reason, detail, at_ms: now_ms, attempts: attempts.saturating_add(1) },
        };
        let unchanged = match (&self.state, &next) {
            (BankSetState::Loading { partial: Some(old), .. }, BankSetState::Loading { partial: Some(new), .. }) => Arc::ptr_eq(old, new),
            (BankSetState::Loading { partial: None, .. }, BankSetState::Loading { partial: None, .. }) => true,
            _ => false,
        };
        // A set just made has no version yet.
        if !unchanged || self.version == 0 {
            self.become_state(next, versions);
        }
    }

    fn become_state(&mut self, state: BankSetState, versions: &mut u64) {
        *versions += 1;
        self.version = *versions;
        self.state = state;
    }
}

/// The set that answers `request`, made when there is none and asked for
/// when it is new or failed (a new `LoadBanks` starts a spent retry schedule
/// over).
fn demand_banks<'a>(sets: &'a mut Vec<BankSet>, versions: &mut u64, library: &MediaLibrary, request: &Arc<BankRequest>, now_ms: u64) -> &'a BankSet {
    let known = sets.iter().position(|set| set.serves(request));
    let index = known.unwrap_or_else(|| {
        sets.push(BankSet::new(Arc::clone(request)));
        sets.len() - 1
    });
    let set = &mut sets[index];
    let failed = match &mut set.state {
        BankSetState::Failed { attempts, .. } => {
            *attempts = 0;
            true
        }
        BankSetState::Loading { .. } | BankSetState::Ready(_) => false,
    };
    if known.is_none() || failed {
        set.ask(library, versions, now_ms);
    }
    set
}

/// Let go of the sets no world plays from any more.
fn drop_unused_banks(sets: &mut Vec<BankSet>, worlds: &BTreeMap<WorldId, World>) {
    sets.retain(|set| set.installed || worlds.values().any(|w| w.wwise.banks.as_ref().is_some_and(|banks| Arc::ptr_eq(banks, &set.request))));
}

impl WwiseWorld {
    /// Bring the runtime up to date with what `set` holds.
    fn use_banks(&mut self, set: &BankSet, frame: u64, outs: &mut Vec<WwiseOutput>) {
        fn plays_from(runtime: &WwiseRuntime, graph: &Arc<WwiseGraph>) -> bool {
            runtime.graph().is_some_and(|current| Arc::ptr_eq(current, graph))
        }
        let runtime = &mut self.runtime;
        match &set.state {
            BankSetState::Ready(graph) => {
                if !runtime.banks_complete() || !plays_from(runtime, graph) {
                    runtime.set_graph(Arc::clone(graph), frame, outs);
                }
            }
            BankSetState::Loading { partial: Some(graph), .. } => {
                runtime.set_partial_graph(Arc::clone(graph), frame, outs);
                if !plays_from(runtime, graph) {
                    // Refused while voices still play from the banks before
                    // these: offered again once they have ended.
                    return;
                }
            }
            BankSetState::Loading { partial: None, .. } => runtime.banks_loading(),
            // A world whose banks are all in keeps them; one waiting for
            // this load (with or without some of its banks) fails its posts.
            BankSetState::Failed { reason, detail, .. } => {
                if !runtime.banks_complete() {
                    runtime.bank_failed(*reason, detail, outs);
                }
            }
        }
        self.banks_seen = set.version;
    }
}

/// The bank and package files named by one [`AudioSession::banks_changed`];
/// none named: any may have changed.
#[derive(Clone, Copy)]
struct ChangedBanks<'a>(&'a [PathBuf]);

impl ChangedBanks<'_> {
    /// Whether a changed path is within the folder or names an ancestor.
    fn touch(self, folder: &Path) -> bool {
        self.0.is_empty() || self.0.iter().any(|file| path_below(file, folder).is_some() || path_below(folder, file).is_some())
    }

    /// Whether `clip` was made from one of them.
    fn made(self, clip: &Clip) -> bool {
        clip.bank.as_deref().is_some_and(|bank| self.0.is_empty() || self.0.iter().any(|file| is_bank_file(file, bank)))
    }

    /// Whether `media` has to be read again: `state` came from one of them,
    /// or is not there yet and may be waiting for one.
    fn stale(self, media: &MediaRef, state: &MediaState) -> bool {
        let in_folder = match &media.source {
            MediaSource::Fmod { tags_root, .. } => self.touch(&blam_tags::audio::fmod_bank_dir(tags_root)),
            MediaSource::WwiseEvent { packages, .. } | MediaSource::Wem { packages, .. } => self.touch(packages),
            MediaSource::InTag { .. } | MediaSource::Synthetic { .. } => false,
        };
        in_folder
            && match state {
                MediaState::Ready(clip) => clip.bank.is_none() || self.made(clip),
                MediaState::Pending | MediaState::Failed { .. } | MediaState::Unknown => true,
            }
    }
}

/// What is left of `path` below `folder`, letter case aside (the kits live
/// on a file system without it); `None` when it lies elsewhere.
fn path_below<'a>(path: &'a Path, folder: &Path) -> Option<&'a Path> {
    let mut rest = path.components();
    folder.components().all(|part| rest.next().is_some_and(|own| own.as_os_str().eq_ignore_ascii_case(part.as_os_str()))).then_some(rest.as_path())
}

/// A notice can name a bank, its sidecar, or the directory that contained it.
fn is_bank_file(file: &Path, bank: &Path) -> bool {
    let of_list = file.extension().is_some_and(|e| e.eq_ignore_ascii_case("info")).then(|| file.with_extension(""));
    path_below(bank, of_list.as_deref().unwrap_or(file)).is_some()
}

impl World {
    /// Run the runtime's outputs on this world's Wwise voices and posts.
    fn apply_wwise(&mut self, cx: &mut Cx<'_>, outs: Vec<WwiseOutput>, frame: u64) {
        for o in outs {
            match o {
                WwiseOutput::Posted { playing } => {
                    if let Some(post) = self.wwise.posts.get_mut(&playing.serial) {
                        post.accepted = true;
                    }
                    cx.feedback.push(PlaybackFeedback::WwisePosted { request: playing, frame });
                }
                WwiseOutput::Start(start) => {
                    let (params, post_gain) = self.wwise.posts.get(&start.playing.serial).map_or_else(|| (VoiceParams::default(), 1.0), |p| (p.params.clone(), p.control.value()));
                    for media in std::iter::once(&start.media).chain(&start.outro) {
                        self.register(cx.media, PlannedMedia { media: Arc::clone(media), localized: None });
                        cx.media.anticipate(media.id, cx.now_ms);
                    }
                    cx.note(frame, Some(start.playing), "wwise voice started", None);
                    let mut voice = WwiseVoice::new(&start, &params, frame);
                    voice.request.set_output(self.voice_output(true));
                    // The bus mixer its output chain reaches first.
                    voice.mixer = self.wwise_mixer_route(cx, start.voice, frame);
                    let (mixer_db, return_db) = Self::wwise_mixer_db(&self.wwise.runtime, &self.mix.inserts, voice.mixer);
                    // Its level and place from the first frame (a fade-in
                    // starts silent).
                    let (spatial, level, lpf, rear, pan) = wwise_voice_controls(&mut self.wwise.runtime, start.voice, start.emitter, &params, post_gain, mixer_db, return_db, self.mix.layout());
                    voice.request.control.set(level * voice.fade.value(), 0, FadeCurve::Linear);
                    voice.request.rear_target = rear;
                    voice.request.set_pan_inputs(pan);
                    voice.request.set_spatial(spatial, 0);
                    voice.request.set_lowpass_control(Some(lpf.voice));
                    voice.request.set_dry_lowpass_control(Some(lpf.dry));
                    voice.primed = true;
                    // Its emitter's rows as registered now: a post that
                    // wakes a dormant emitter sends on its stale rows until
                    // the next refresh (h2amp-relic-emitter-refresh.md).
                    let levels = self.wwise.runtime.emitter_aux_levels(start.emitter);
                    voice.set_aux_levels(&levels, 0);
                    if let Some(old) = self.wwise.voices.insert(start.voice, voice) {
                        old.leave_media(cx.media);
                    }
                    // A woken emitter's stale rows may name a bus no room
                    // holds: in the game its bus is fed from the post's
                    // first block (each bus is its own instance, made on
                    // demand), so the rooms are applied again now rather
                    // than at the next publication.
                    if levels.iter().any(|(bus, _)| !self.wwise.aux_rooms.contains(bus)) {
                        self.wwise_apply_aux_rooms(cx, frame);
                    }
                }
                WwiseOutput::Stop { voice, fade_ms, curve } => {
                    let Some(v) = self.wwise.voices.get_mut(&voice) else { continue };
                    v.paused = false;
                    if fade_ms <= 0.0 || !v.request.any_started {
                        let mut scratch = Vec::new();
                        let mut sub = Cx { media: &mut *cx.media, feedback: &mut scratch, log: &mut *cx.log, world: cx.world, now_ms: cx.now_ms };
                        v.request.stop(&mut sub, 0.0, SilenceReason::Cancelled, frame);
                        if !v.request.ended && v.failed.is_none() && v.request.queue.is_empty() && !v.request.has_voice() {
                            v.failed = Some(SilenceReason::Cancelled);
                        }
                    } else {
                        v.fade.retarget(0.0, fade_ms, curve);
                        v.on_faded = FadeEnd::Stop;
                    }
                }
                WwiseOutput::Pause { voice, fade_ms, curve } => {
                    if let Some(v) = self.wwise.voices.get_mut(&voice) {
                        v.fade.retarget(0.0, fade_ms, curve);
                        v.on_faded = FadeEnd::Pause;
                    }
                }
                WwiseOutput::Resume { voice, fade_ms, curve } => {
                    if let Some(v) = self.wwise.voices.get_mut(&voice) {
                        v.paused = false;
                        v.fade.retarget(1.0, fade_ms, curve);
                        v.on_faded = FadeEnd::Nothing;
                    }
                }
                WwiseOutput::Virtual { voice, virtual_, mode } => {
                    let Some(v) = self.wwise.voices.get_mut(&voice) else { continue };
                    // virtual-banks.md "Return": Resume holds the position;
                    // Beginning and Elapsed advance silently, Beginning
                    // restarting the source when audible again.
                    match (virtual_, mode) {
                        (true, wwise::VirtualReturn::Resume) => v.held = true,
                        (true, _) => v.request.virtual_ = true,
                        (false, wwise::VirtualReturn::Resume) => v.held = false,
                        (false, wwise::VirtualReturn::Beginning) => {
                            v.request.virtual_ = false;
                            if v.request.any_started {
                                let kind = if matches!(v.loops, LoopCount::Infinite) { PieceKind::Loop } else { PieceKind::Impulse };
                                let seq = v.next_seq;
                                v.next_seq = v.next_seq.wrapping_add(1);
                                // The restarted source is the first lap again.
                                v.laps = 1;
                                let piece = Piece { seq, media: v.media, kind, gain_db: 0.0, pitch_cents: 0.0, fade_in_ms: 0.0, overlap_ms: 0.0, start_frame: 0, choice: Default::default() };
                                let mut scratch = Vec::new();
                                let mut sub = Cx { media: &mut *cx.media, feedback: &mut scratch, log: &mut *cx.log, world: cx.world, now_ms: cx.now_ms };
                                v.request.queue_pieces(&mut sub, QueueGeneration(0), QueueMode::Now { fade_ms: 0.0 }, vec![piece], frame);
                            }
                        }
                        // The elapsed position, landed where the decoder
                        // can restart: the seek-table anchor at or before
                        // it, frame 0 without a table, the exact frame for
                        // PCM (mission-recovery.md "Virtual return":
                        // 12,000 → 8,768 on `10500590`, 0 on the tableless
                        // Vorbis WEMs; marked-seeks.md; `Clip::seek_anchor`).
                        (false, wwise::VirtualReturn::Elapsed) => {
                            v.request.virtual_ = false;
                            let landing = v.request.current.as_ref().filter(|_| v.request.any_started).map(|cur| (cur.source_position(), cur.clip().seek_anchor(cur.source_position()).unwrap_or(0), cur.media, cur.kind));
                            if let Some((position, anchor, media, kind)) = landing
                                && anchor != position
                            {
                                let seq = v.next_seq;
                                v.next_seq = v.next_seq.wrapping_add(1);
                                let piece = Piece { seq, media, kind, gain_db: 0.0, pitch_cents: 0.0, fade_in_ms: 0.0, overlap_ms: 0.0, start_frame: anchor, choice: Default::default() };
                                let mut scratch = Vec::new();
                                let mut sub = Cx { media: &mut *cx.media, feedback: &mut scratch, log: &mut *cx.log, world: cx.world, now_ms: cx.now_ms };
                                v.request.queue_pieces(&mut sub, QueueGeneration(0), QueueMode::Now { fade_ms: 0.0 }, vec![piece], frame);
                            }
                        }
                    }
                    cx.note(frame, Some(v.playing), if virtual_ { "wwise voice virtual" } else { "wwise voice audible again" }, virtual_.then_some(SilenceReason::GameLimit));
                }
                WwiseOutput::Seek { voice, to, snap } => {
                    let Some(v) = self.wwise.voices.get_mut(&voice) else { continue };
                    // A seek is representable once the clip is decoded: the
                    // playing lap is replaced by one from the new position.
                    let MediaState::Ready(clip) = cx.media.state(v.media) else {
                        cx.note(frame, Some(v.playing), "wwise seek not representable: the clip is not decoded", Some(SilenceReason::BankPending));
                        continue;
                    };
                    let outro_frames = v.outro.and_then(|m| match cx.media.state(m) {
                        MediaState::Ready(c) => Some(c.frames),
                        _ => None,
                    });
                    let span = SeekSpan::of(&clip, v.loop_from_start, v.loops, outro_frames);
                    let target = match to {
                        wwise::SeekTo::Ms(ms) => (f64::from(ms.max(0.0)) * f64::from(clip.sample_rate) / 1000.0).round() as u64,
                        // A normalized seek is a fraction of the duration
                        // including the finite repeats (marked-seeks.md #4).
                        wwise::SeekTo::Fraction(f) => (f64::from(f.clamp(0.0, 1.0)) * span.total() as f64) as u64,
                    };
                    let (mut lap, mut start_frame, mut outro) = span.fold(target);
                    // marked-seeks.md #4 (`0x1414232E0` / `0x141421660`):
                    // fold, snap to the nearest cue (stored order, strict
                    // improvement), then fold the cue's position again with
                    // the remaining count. No cue keeps the unsnapped
                    // target (monitor code 58).
                    if snap {
                        match clip.nearest_marker(start_frame) {
                            Some(cue) => (lap, start_frame, outro) = span.fold(target - start_frame.min(target) + cue),
                            None => cx.note(frame, Some(v.playing), "wwise seek: no cue to snap to (code 58), the target is kept", None),
                        }
                    }
                    // marked-seeks.md "Authored cues": an explicit seek to a
                    // nonzero frame of a Vorbis recording without a seek
                    // table fails (code 12) before any reposition, with no
                    // fallback to 0: the voice plays on where it was. With a
                    // table (or PCM) the explicit seek lands on the target
                    // itself (the decoder discards from the anchor).
                    if start_frame > 0 && clip.seek_anchor(start_frame).is_none() {
                        cx.note(frame, Some(v.playing), "wwise seek failed: no Vorbis seek table (code 12)", Some(SilenceReason::SeekFailed));
                        continue;
                    }
                    v.laps = lap;
                    let last = matches!(v.loops, LoopCount::Plays(n) if i64::from(lap) >= i64::from(n.max(1)));
                    let kind = if last { PieceKind::Impulse } else { PieceKind::Loop };
                    let media = if outro { v.outro.unwrap_or(v.media) } else { v.media };
                    let seq = v.next_seq;
                    v.next_seq = v.next_seq.wrapping_add(1);
                    let piece = Piece { seq, media, kind, gain_db: 0.0, pitch_cents: 0.0, fade_in_ms: 0.0, overlap_ms: 0.0, start_frame, choice: Default::default() };
                    let mut scratch = Vec::new();
                    let mut sub = Cx { media: &mut *cx.media, feedback: &mut scratch, log: &mut *cx.log, world: cx.world, now_ms: cx.now_ms };
                    v.request.queue_pieces(&mut sub, QueueGeneration(0), QueueMode::Now { fade_ms: 0.0 }, vec![piece], frame);
                }
                WwiseOutput::Ended { playing, reason } => {
                    let accepted = self.wwise.posts.remove(&playing.serial).is_some_and(|post| post.accepted);
                    cx.feedback.push(PlaybackFeedback::Ended { request: playing, reason, frame });
                    cx.note(frame, Some(playing), "wwise post ended", Some(reason));
                    self.ended.insert(playing.serial, EndedRequest::wwise(accepted, reason));
                    self.ended_count += 1;
                    if !reason.is_ordinary() {
                        self.failed += 1;
                        if reason == SilenceReason::Expired {
                            self.expired += 1;
                        }
                    }
                }
            }
        }
    }

    /// Report Wwise voices that are over to the runtime, which may start
    /// successors or end their posts.
    fn collect_wwise(&mut self, cx: &mut Cx<'_>, frame: u64) {
        // Bounded: successors that end at once (failed media) are collected
        // on the next pass.
        for _ in 0..8 {
            let over: Vec<wwise::VoiceKey> = self.wwise.voices.iter().filter(|(_, v)| v.is_over() && !v.reported).map(|(&k, _)| k).collect();
            if over.is_empty() {
                return;
            }
            for key in over {
                let Some(v) = self.wwise.voices.remove(&key) else { continue };
                v.leave_media(cx.media);
                let reason = v.failed.or(v.request.last_outcome).unwrap_or(SilenceReason::NaturalEnd);
                let mut outs = Vec::new();
                self.wwise.runtime.voice_ended(key, reason, frame, &mut outs);
                self.apply_wwise(cx, outs, frame);
            }
        }
    }

    /// The block's control tick for every Wwise voice: fades, the runtime's
    /// volume, pitch and LPF, the bank's positioning and attenuation at the
    /// emitter's distance, the post's gain, and the volume threshold.
    fn wwise_block(&mut self, cx: &mut Cx<'_>, frame: u64) {
        let ramp = BLOCK_FRAMES as u64;
        let mut outs = Vec::new();
        // The bus mixers follow the loaded graph (a new graph, fresh mixers).
        if let Some(graph) = self.wwise.runtime.graph().cloned() {
            self.wwise_sync_mixers(cx, &graph, frame);
        }
        // The master bus is the world's master stage (control-pcm.md: after
        // the limiter, on the measured ramp), not part of each voice.
        let master_db = self.wwise.runtime.master_volume_db();
        let layout = self.mix.layout();
        {
            let inserts = &self.mix.inserts;
            let WwiseWorld { runtime, posts, voices, .. } = &mut self.wwise;
            let unposted = VoiceParams::default();
            for v in voices.values_mut() {
                if v.is_over() {
                    continue;
                }
                if let Some(frames) = v.duration.take() {
                    runtime.voice_duration(v.key, frames, frame);
                }
                let post = posts.get(&v.playing.serial);
                let post_gain = post.map_or(1.0, |p| p.control.value());
                let params = post.map_or(&unposted, |p| &p.params);
                let (mixer_db, return_db) = Self::wwise_mixer_db(runtime, inserts, v.mixer);
                let (spatial, level, lpf, rear, pan) = wwise_voice_controls(runtime, v.key, v.request.role.owner, params, post_gain, mixer_db, return_db, layout);
                v.request.rear_target = rear;
                v.request.set_pan_inputs(pan);
                if !v.primed {
                    v.request.control.set(level * v.fade.value(), 0, FadeCurve::Linear);
                    v.primed = true;
                } else if v.request.any_started && !v.paused {
                    // Ended fades take effect once their last ramp is done.
                    if v.fade.is_done() && v.fade.target() <= 0.0 && !v.request.control.is_ramping() {
                        match v.on_faded {
                            FadeEnd::Stop => {
                                let mut scratch = Vec::new();
                                let mut sub = Cx { media: &mut *cx.media, feedback: &mut scratch, log: &mut *cx.log, world: cx.world, now_ms: cx.now_ms };
                                v.request.stop(&mut sub, 0.0, SilenceReason::Cancelled, frame);
                                continue;
                            }
                            FadeEnd::Pause => {
                                v.paused = true;
                                continue;
                            }
                            FadeEnd::Nothing => {}
                        }
                    }
                    v.fade.step();
                }
                v.request.control.set(level * v.fade.value(), ramp, FadeCurve::Linear);
                if post.is_some() {
                    v.request.set_spatial(spatial, ramp);
                }
                v.request.set_lowpass_control(Some(lpf.voice));
                v.request.set_dry_lowpass_control(Some(lpf.dry));
                // The volume threshold sees the level after attenuation,
                // through the master bus as before it became a stage.
                if v.request.any_started && !v.paused {
                    runtime.audibility(v.key, linear_to_db(level * spatial.gain) + mixer_db + master_db, &mut outs);
                }
            }
            for p in posts.values_mut() {
                p.control.advance(ramp);
            }
            runtime.advance_block(frame);
        }
        // Once per control tick, so the 1,024-frame master block lines up
        // with the Wwise output block (`WorldMix::set_master_gain`; Halo 4's
        // `(2·⌊i/4⌋ + i mod 4) / 1024` shape when the world's game is set).
        // A world without a master bus (every classic world) keeps unity.
        if self.wwise.runtime.master_bus().is_some() && self.wwise.master_db != Some(master_db) {
            self.wwise.master_db = Some(master_db);
            self.mix.set_master_gain(wwise::dsp::db_to_amplitude(master_db));
        } else if self.wwise.runtime.master_bus().is_none() && self.wwise.master_db.take().is_some() {
            self.mix.set_master_gain(1.0);
        }
        self.wwise_mixers();
        self.wwise_aux_fx_rtpcs();
        if !outs.is_empty() {
            self.apply_wwise(cx, outs, frame);
        }
    }

    /// The gains a voice leaves to the mixers, dB: its own mixer's chain
    /// (the mixer bus and up, master left out) and the room returns'
    /// mixer's. `(0, 0)` without mixers.
    fn wwise_mixer_db(runtime: &WwiseRuntime, inserts: &crate::mix::inserts::InsertGraph, mixer: Option<usize>) -> (f32, f32) {
        let chain_db = |k: Option<usize>| k.and_then(|k| inserts.nodes().get(k)).map_or(0.0, |n| runtime.aux_return_db(n.bus));
        (chain_db(mixer), chain_db(inserts.return_into()))
    }

    /// Build the world's bus mixers for `graph` when it is new: the master
    /// bus's chain (H4: ML1 slot 0, FutzBox slot 1 bypassed by `0x02`), and
    /// the mixers on every live voice's output chain. History starts fresh
    /// with a new graph and is kept otherwise (master-effects.md: preserve
    /// it across a temporary bypass; start fresh when replacing the world).
    fn wwise_sync_mixers(&mut self, cx: &mut Cx<'_>, graph: &Arc<WwiseGraph>, at: u64) {
        if std::ptr::eq(self.wwise.mixer_graph.as_ptr(), Arc::as_ptr(graph)) {
            return;
        }
        self.wwise.mixer_graph = Arc::downgrade(graph);
        self.mix.inserts = crate::mix::inserts::InsertGraph::default();
        if let Some(master) = self.wwise.runtime.master_bus()
            && let Some(chain) = crate::mix::inserts::chain_for_bus(graph, master, MIX_RATE)
        {
            self.mix.inserts.set_master(master, chain);
        }
        let keys: Vec<wwise::VoiceKey> = self.wwise.voices.keys().copied().collect();
        for key in keys {
            let mixer = self.wwise_mixer_route(cx, key, at);
            if let Some(v) = self.wwise.voices.get_mut(&key) {
                v.mixer = mixer;
            }
        }
        self.wwise_note_inserts(cx, at);
    }

    /// The mixer a voice renders into: mixers made for every bus with
    /// effect slots on its output chain (nearest first, each feeding the
    /// next; `InsertGraph::ensure_route`), the nearest returned.
    fn wwise_mixer_route(&mut self, cx: &mut Cx<'_>, voice: wwise::VoiceKey, at: u64) -> Option<usize> {
        let graph = self.wwise.runtime.graph().cloned()?;
        // For a new graph this builds the master and routes the voices again;
        // this voice is not yet listed.
        self.wwise_sync_mixers(cx, &graph, at);
        let (node, _) = self.wwise.runtime.voice_node(voice)?;
        let chain = graph.output_bus(node).map(|b| graph.bus_chain(b)).unwrap_or_default();
        let master = self.wwise.runtime.master_bus();
        let mixer = self.mix.inserts.ensure_route(&graph, &chain, master, MIX_RATE);
        self.wwise_note_inserts(cx, at);
        mixer
    }

    /// Note each effect object on the world's mixers once, with how it runs
    /// (verified, approximated, or passed through and why: convolution.md
    /// "report the unavailable plug-in once per preset", flanger.md #9).
    fn wwise_note_inserts(&mut self, cx: &mut Cx<'_>, at: u64) {
        let inserts = &self.mix.inserts;
        let chains = inserts.nodes().iter().map(|n| &n.chain).chain(inserts.master().map(|(_, c)| c));
        for chain in chains {
            for slot in chain.slots() {
                if self.wwise.noted_fx.insert(slot.fx_id) {
                    cx.note(at, None, slot.effect.coverage().1, None);
                }
            }
        }
    }

    /// The mixers' control tick: each mixer's output gain (its bus and the
    /// buses up to the next mixer, the engine's dB conversion: `0x14140D010`),
    /// the bypass masks (`WwiseRuntime::bypass_mask`), the Meters' readings
    /// published as global game parameters when they change (one maximum per
    /// parameter, no ramp: meter-ducking.md §2), and the plug-in RTPCs.
    ///
    /// The plug-in RTPCs read the parameter's global value (game-set,
    /// Meter-published or the Init-bank default:
    /// `WwiseRuntime::global_parameter`; a bus sees the global scope only,
    /// controls.md #2).
    fn wwise_mixers(&mut self) {
        if self.mix.inserts.is_empty() {
            // Every mixer gone: their Meters' parameters still take the
            // removal floor once.
            Self::publish_meter_removals(&mut self.wwise, &self.mix.inserts);
            return;
        }
        let World { wwise, mix, .. } = self;
        let gains: Vec<(usize, f32)> = mix
            .inserts
            .nodes()
            .iter()
            .enumerate()
            .map(|(k, n)| {
                let own = wwise.runtime.aux_return_db(n.bus);
                let up = n.parent.and_then(|p| mix.inserts.nodes().get(p)).map_or(0.0, |p| wwise.runtime.aux_return_db(p.bus));
                (k, wwise::dsp::db_to_amplitude(own - up))
            })
            .collect();
        for (k, g) in gains {
            mix.inserts.set_output_gain(k, g);
        }
        for bus in mix.inserts.buses() {
            mix.inserts.set_bypass(bus, wwise.runtime.bypass_mask(bus));
        }
        for (parameter, value) in mix.inserts.step_meters() {
            if wwise.meters.get(&parameter) != Some(&value) {
                wwise.meters.insert(parameter, value);
                wwise.runtime.set_game_parameter(None, parameter, value, 0.0);
            }
        }
        // A Meter that is gone (its route torn down, its graph replaced)
        // contributes its minimum once and then never writes again
        // (meter-ducking.md §2: termination `0x141450000` marks the instance
        // for deferred removal; "removing the last writer published −48 dB
        // once, then no further write for that ID"). Every inventoried Meter
        // has limits −48…0 dB (meter-ducking.md §1), so the floor is −48 dB.
        // A bypassed Meter is still present: the insert loop skips its
        // processing (`0x14140BB40`, wwise-dsp.md §3), so it neither reads
        // nor publishes and its parameter holds ([inferred]: bypass of a
        // Meter was not traced on its own).
        Self::publish_meter_removals(wwise, &mix.inserts);
        let runtime = &wwise.runtime;
        mix.inserts.apply_rtpcs(&|p| runtime.global_parameter(p));
    }

    /// The aux rooms' effect RTPCs, once per control tick: each room's
    /// bindings (`WwiseGraph::aux_bus_room`'s `rtpcs`) evaluated at their
    /// game parameter's global value (`WwiseRuntime::effect_rtpc_values`:
    /// `0x1413E18D0` hands a bus or share-set effect only global sets, the
    /// curve walker `0x14137F8C0` applies scaling 2 as dB) and written into
    /// the instance running the room by the plug-in's own id
    /// (`WorldReverb::set_native_param` → `RoomVerb::set_param` /
    /// `MatrixReverb::set_param`, `0x14145B200` / `0x14142D320`). A value
    /// is written when it changes (meter-ducking.md §2: an unchanged value
    /// does not notify); Halo 4's two driven share sets, `1568478372` and
    /// `3358449491`, move RoomVerb's early (61) and late (62) levels with
    /// `1528623533` (wwise-dsp.md §2 "Parameter changes"). A room with no
    /// binding is left as its block loaded it. Runs whether or not the
    /// world has bus mixers.
    fn wwise_aux_fx_rtpcs(&mut self) {
        let World { wwise, mix, .. } = self;
        for (environment, rtpcs) in &wwise.aux_fx_rtpcs {
            if rtpcs.is_empty() {
                continue;
            }
            for (id, value) in wwise.runtime.effect_rtpc_values(rtpcs) {
                if wwise.aux_fx_written.get(environment).and_then(|written| written.get(&id)).is_some_and(|v| v.to_bits() == value.to_bits()) {
                    continue;
                }
                // A room not yet in a slot (or whose slot runs no instance)
                // takes it at the next tick it is.
                if mix.reverb.set_native_param(environment, id, value) > 0 {
                    wwise.aux_fx_written.entry(environment.clone()).or_default().insert(id, value);
                }
            }
        }
    }

    /// Every parameter a Meter published whose last writer is no longer
    /// among `inserts` takes [`METER_REMOVED_DB`] once and is forgotten
    /// (meter-ducking.md §2).
    fn publish_meter_removals(wwise: &mut WwiseWorld, inserts: &crate::mix::inserts::InsertGraph) {
        if wwise.meters.is_empty() {
            return;
        }
        let present = inserts.meter_parameters();
        let gone: Vec<u32> = wwise.meters.keys().copied().filter(|p| !present.contains(p)).collect();
        for parameter in gone {
            wwise.meters.remove(&parameter);
            wwise.runtime.set_game_parameter(None, parameter, METER_REMOVED_DB, 0.0);
        }
    }

    /// Register game-defined auxiliary sends for an emitter (`Some`) or
    /// publish the shared list (`None`, once per world update: the update's
    /// emitter refresh, `WwiseRuntime::set_aux_sends`): `(aux bus id, send
    /// level)` (h2amp-relic-emitter-refresh.md, valhalla-rooms.md #2).
    ///
    /// The rooms: every bus with a live send row (`WwiseRuntime::aux_rooms`)
    /// takes a slot of its own, the session's reverb growing as needed
    /// (`WorldReverb::make_room_for`): in the game each game-defined aux
    /// bus is its own mix and effect instance, created on demand, with no
    /// bound on how many are fed at once (each game object gets the shared
    /// two-row list or the single-bus override, `SetGameObjectAuxSendValues`
    /// from H4 `0x14034A050` / H2AMP `0x1403471F0`, and a dormant one keeps
    /// its stale rows, so a third bus can ring beside the shared list's
    /// two). Each slot runs the
    /// bus's RoomVerb or Matrix Reverb as the game's code does
    /// (`WwiseGraph::aux_bus_room`, `crate::wwise::aux_reverb`: one
    /// instance per bus on the output's layout as the game runs it,
    /// `crate::mix::reverb::native_layout`; reverb-only as on the game's aux buses,
    /// wwise-dsp.md §2), so the buses ring together (h2amp-transitions.md: outpost 0.75 and cave
    /// 0.25). A bus with neither (Convolution, whose plug-in the game lacks;
    /// no effect at all) returns its send unchanged, with no tail, as the
    /// game does (convolution.md: 96/96 blocks equal to the input), noted
    /// once per bus. The slot's input weight is the bus's level (it decides
    /// when the slot is free and fades an outgoing room).
    ///
    /// The sends: the rooms and buses are shared, the send levels are each
    /// emitter's own (`SetGameObjectAuxSendValues` per game object,
    /// `0x14034A050`; research wave 9, g0:78). Every Wwise voice sends its
    /// full game-aux output (`WwiseRuntime::voice_spatial`) into each room
    /// at its emitter's registered row level for that bus
    /// (`WwiseRuntime::emitter_aux_levels`; [`WwiseVoice::aux`]), moving
    /// from the previous level over one 1,024-frame block
    /// (h2amp-duplicate.md); the reverb takes those sends at their own
    /// level, not scaled by the slot weight
    /// (`WorldReverb::own_send_mut`). So a dormant emitter's voices keep
    /// their stale rows while the others follow the refresh.
    fn wwise_set_aux_sends(&mut self, cx: &mut Cx<'_>, owner: Option<blam_sim::sound::sound_ids::OwnerId>, sends: Vec<(u32, f32)>, at: u64) {
        self.wwise.runtime.set_aux_sends(owner, sends);
        // Each voice's send gains follow its emitter's rows (unchanged for
        // a dormant emitter).
        {
            let WwiseWorld { runtime, voices, .. } = &mut self.wwise;
            for v in voices.values_mut() {
                let levels = runtime.emitter_aux_levels(v.request.role.owner);
                v.set_aux_levels(&levels, BLOCK_FRAMES as u64);
            }
        }
        self.wwise_apply_aux_rooms(cx, at);
    }

    /// Apply the rooms of every bus with a live send row
    /// (`WwiseRuntime::aux_rooms`) to the session's reverb
    /// ([`Self::wwise_set_aux_sends`]): each bus its own slot, none waiting
    /// for another's (`WorldReverb::make_room_for`). Run on every
    /// publication and when a post wakes an emitter whose rows name a bus
    /// no room holds.
    fn wwise_apply_aux_rooms(&mut self, cx: &mut Cx<'_>, at: u64) {
        let rooms: Vec<(u32, f32)> = self.wwise.runtime.aux_rooms();
        let graph = self.wwise.runtime.graph().cloned();
        let mut slots = Vec::new();
        let mut targets = Vec::new();
        let mut fx_rtpcs = Vec::new();
        let mut through = 0.0f32;
        for &(bus, level) in &rooms {
            let level = level.min(1.0);
            match graph.as_ref().and_then(|g| g.aux_bus_room(bus)) {
                Some(aux) => {
                    targets.push((bus, Some(aux.room.environment.clone())));
                    fx_rtpcs.push((aux.room.environment.clone(), aux.rtpcs.clone()));
                    slots.push(crate::mix::reverb::RoomSlotParams { room: aux.room, weight: level, directional: None, effect: Some(aux.effect) });
                }
                None => {
                    targets.push((bus, None));
                    through = (through + level).min(1.0);
                    if self.wwise.noted_buses.insert(bus) {
                        let plugins = graph.as_ref().map(|g| g.bus_effect_plugins(bus)).unwrap_or_default();
                        let note = if plugins.is_empty() { "wwise aux bus has no effect: its send returns unchanged" } else { "wwise aux bus has no reverb the game runs (Convolution is unregistered): its send returns unchanged" };
                        cx.note(at, None, note, None);
                    }
                }
            }
        }
        self.wwise.aux_targets.clone_from(&targets);
        self.wwise.aux_fx_rtpcs = fx_rtpcs;
        let buses: Vec<u32> = rooms.iter().map(|&(bus, _)| bus).collect();
        if buses != self.wwise.aux_rooms {
            cx.note(at, None, if buses.is_empty() { "wwise aux sends cleared: dry" } else { "wwise aux bus rooms (RoomVerb / Matrix Reverb, the plug-ins' own algorithms)" }, None);
            self.wwise.aux_rooms = buses;
        }
        // An unchanged publication (the per-update refresh) leaves the
        // rooms' ramps alone.
        let applied = Some((rooms.clone(), through, targets));
        if self.wwise.aux_applied == applied {
            return;
        }
        self.wwise.aux_applied = applied;
        // Each room's weight ramps from its previous value to its current
        // one over one 1,024-frame block, and the rows of one bus add into
        // that bus's single room (h2amp-duplicate.md;
        // `WorldReverb::set_rooms_over`).
        // Every bus's room is heard at once: no room waits for another's
        // slot.
        self.mix.reverb.make_room_for(&slots);
        self.mix.reverb.set_rooms_over(&slots, BLOCK_FRAMES as u64);
        // A room handed over may be a fresh instance loaded from its block:
        // its RTPC values are written again at the next control tick.
        self.wwise.aux_fx_written.clear();
        self.mix.reverb.set_pass_through(through);
        // The room returns join the first mixer on the auxiliary return
        // chain (effect-chains.md: every aux bus returns through
        // `373162680 → 3860352754 → 4220180592 → 3803692087`; the dry and
        // aux inputs meet before the shared ancestor's EQ: wwise-dsp.md §4).
        if let (Some(g), Some(&(bus, _))) = (graph.as_ref(), rooms.first()) {
            self.wwise_sync_mixers(cx, g, at);
            let chain = g.bus_chain(bus);
            let master = self.wwise.runtime.master_bus();
            let mixer = self.mix.inserts.ensure_route(g, chain.get(1..).unwrap_or(&[]), master, MIX_RATE);
            self.mix.inserts.set_return_into(mixer);
            self.wwise_note_inserts(cx, at);
        }
    }

    /// Render every Wwise voice over `[start, start + n)` into its post's bus.
    fn render_wwise(&mut self, cx: &mut Cx<'_>, start: u64, n: usize) {
        let World { wwise, mix, .. } = self;
        let ch = mix.channels();
        // Where each room bus's sends land this span: the reverb slot
        // holding its room (the wanted one, else one ringing it out), or
        // the pass-through return.
        mix.reverb.clear_own_sends();
        wwise.aux_resolved.clear();
        for (bus, environment) in &wwise.aux_targets {
            let target = match environment {
                Some(e) => mix.reverb.slot_holding(e).map(crate::mix::reverb::OwnSendTarget::Slot),
                None => Some(crate::mix::reverb::OwnSendTarget::PassThrough),
            };
            wwise.aux_resolved.push((*bus, target));
        }
        if wwise.send_scratch.len() < n * SEND_CHANNELS {
            wwise.send_scratch.resize(n * SEND_CHANNELS, 0.0);
        }
        // On a surround output every aux bus runs at the device layout
        // (5.1 for quad and 5.1, 7.1: `native_send_layout`) and the game
        // sends each voice into it panned as its dry path
        // (`0x1413D1EF0`): the voices render that send per plane too.
        let pw = crate::mix::reverb::native_send_layout(mix.layout()).map_or(0, OutputLayout::channels);
        if wwise.plane_scratch.len() < n * pw {
            wwise.plane_scratch.resize(n * pw, 0.0);
        }
        for v in wwise.voices.values_mut() {
            if v.is_over() || v.paused || v.held || v.at_frame >= start + n as u64 {
                continue;
            }
            let offset = usize::try_from(v.at_frame.saturating_sub(start)).unwrap_or(0).min(n);
            let mut len = n - offset;
            v.top_up(cx, len);
            if v.is_over() || (v.request.queue.is_empty() && !v.request.has_voice()) {
                continue;
            }
            if let Some(limit) = v.stop_after {
                len = len.min(usize::try_from(limit.saturating_sub(v.rendered)).unwrap_or(usize::MAX));
            }
            let bus = wwise.posts.get(&v.playing.serial).map_or(Bus::Scene, |p| p.params.bus);
            // A voice on a bus mixer renders into the scratch, then joins
            // the mixer at its classic bus gain. Its room send renders into
            // its own scratch and reaches each room at its emitter's row
            // level ([`WwiseVoice::aux`]) and its classic bus's gain.
            let mixer = v.mixer;
            let (direct, _) = if mixer.is_some() { mix.insert_scratch_and_send(bus) } else { mix.bus_and_send(bus) };
            let (lo, hi) = (offset * ch, (offset + len) * ch);
            let mut scratch = Vec::new();
            let mut sub = Cx { media: &mut *cx.media, feedback: &mut scratch, log: &mut *cx.log, world: cx.world, now_ms: cx.now_ms };
            let mut sent = false;
            if len > 0
                && let (Some(d), Some(s), Some(p)) = (direct.get_mut(lo..hi), wwise.send_scratch.get_mut(..len * SEND_CHANNELS), wwise.plane_scratch.get_mut(..len * pw))
            {
                s.fill(0.0);
                p.fill(0.0);
                let planes = (pw > 0 && v.request.send_plane_width() == pw).then_some(p);
                let was_started = v.request.any_started;
                v.request.render_with_planes(&mut sub, d, s, planes, start + offset as u64, len);
                sent = true;
                if v.request.any_started {
                    v.rendered = v.rendered.saturating_add(len as u64);
                    if !was_started
                        && let Some(post) = wwise.posts.get_mut(&v.playing.serial)
                    {
                        post.started = true;
                    }
                }
            }
            if sent {
                let bus_gain = mix.buses.ramps.get(crate::mix::bus::bus_index(bus)).copied().unwrap_or_else(|| Ramp::new(1.0));
                for (row_bus, level) in &v.aux {
                    let Some(target) = wwise.aux_resolved.iter().find(|(b, _)| *b == *row_bus).and_then(|&(_, t)| t) else { continue };
                    // A room taking every plane (a surround native
                    // instance, or the pass-through on a surround
                    // output) gets the per-plane send; a stereo room the
                    // stereo send.
                    let width = mix.reverb.own_send_width(target).unwrap_or(SEND_CHANNELS);
                    let source: &[f32] = if width == pw && width != SEND_CHANNELS { &wwise.plane_scratch } else { &wwise.send_scratch };
                    let width = if width == pw { width } else { SEND_CHANNELS };
                    let Some(own) = mix.reverb.own_send_mut(target, n) else { continue };
                    let own_width = own.len() / n.max(1);
                    for i in 0..len {
                        let f = (offset + i) as u64;
                        let g = level.value_after(f) * bus_gain.value_after(f);
                        if g == 0.0 {
                            continue;
                        }
                        for c in 0..width.min(own_width) {
                            if let (Some(o), Some(x)) = (own.get_mut((offset + i) * own_width + c), source.get(i * width + c)) {
                                *o += x * g;
                            }
                        }
                    }
                }
            }
            if let Some(k) = mixer
                && len > 0
            {
                mix.add_insert_input(k, bus, offset, len);
            }
            if v.stop_after.is_some_and(|limit| v.rendered >= limit) && !v.request.ended {
                // The clip's end: a natural end, not a stop.
                v.request.stop(&mut sub, 0.0, SilenceReason::NaturalEnd, start + (offset + len) as u64);
            }
        }
        // The send gains move with the span, rendered or not.
        for v in wwise.voices.values_mut() {
            for (_, level) in &mut v.aux {
                level.advance(n as u64);
            }
        }
    }
}

#[cfg(test)]
#[path = "session_wwise_tests.rs"]
mod wwise_mix_tests;

/// The decision-log line of a layout change.
fn layout_note(layout: OutputLayout) -> &'static str {
    match layout {
        OutputLayout::Stereo => "output layout: stereo",
        OutputLayout::Quad => "output layout: quad",
        OutputLayout::Surround51 => "output layout: 5.1",
        OutputLayout::Surround71 => "output layout: 7.1",
    }
}

/// How long a retiring world waits for its fade while no block is rendered,
/// service time (ms). The host renders ahead of its device by less than
/// this, so a fade that is heard is never cut short.
const RETIRE_IDLE_MS: u64 = 250;

/// See the module documentation.
pub struct AudioSession {
    config: SessionConfig,
    media: MediaService,
    worlds: BTreeMap<WorldId, World>,
    retired: HashSet<WorldId>,
    incoming: VecDeque<SoundBatch>,
    /// The newest `(epoch, sequence)` submitted per world.
    submitted: HashMap<WorldId, (u32, u64)>,
    feedback: Vec<PlaybackFeedback>,
    log: EventLog,
    frame: u64,
    now_ms: u64,
    order: u64,
    rank: Vec<(i32, WorldId, u64)>,
    /// Service time of the last rendered block.
    rendered_ms: u64,
    /// The banks the session's worlds play from, those a host installed
    /// first.
    bank_sets: Vec<BankSet>,
    /// The last [`BankSet::version`] given out.
    bank_versions: u64,
    /// The mix frame of the next Wwise control tick: one per 1,024 mix
    /// frames whatever the render call's size, so output does not depend on
    /// the block size (`wwise-runtime.md` §2).
    next_control: u64,
    /// Wwise control ticks so far (one per 1,024 mix frames).
    control_ticks: u64,
    /// Render slots left after this block's ranking, for requests that
    /// become ready inside the block (`render_span`).
    free_slots: usize,
}

impl AudioSession {
    pub fn new(config: SessionConfig, media: MediaService) -> Self {
        let log = EventLog::new(config.event_log);
        AudioSession { config, media, worlds: BTreeMap::new(), retired: HashSet::new(), incoming: VecDeque::new(), submitted: HashMap::new(), feedback: Vec::new(), log, frame: 0, now_ms: 0, order: 0, rank: Vec::new(), rendered_ms: 0, bank_sets: Vec::new(), bank_versions: 0, next_control: 0, control_ticks: 0, free_slots: 0 }
    }

    pub fn config(&self) -> &SessionConfig {
        &self.config
    }

    /// Mix frames rendered so far.
    pub fn frame(&self) -> u64 {
        self.frame
    }

    pub fn media(&self) -> &MediaService {
        &self.media
    }

    pub fn media_mut(&mut self) -> &mut MediaService {
        &mut self.media
    }

    /// The decision log, oldest first.
    pub fn log(&self) -> &EventLog {
        &self.log
    }

    /// The worlds the session plays.
    pub fn worlds(&self) -> Vec<WorldId> {
        self.worlds.keys().copied().collect()
    }

    /// Batches submitted and not yet taken in by `service`.
    pub fn pending_batches(&self) -> usize {
        self.incoming.len()
    }

    /// Requests still live in `world` (Wwise posts included).
    pub fn live_requests(&self, world: WorldId) -> usize {
        self.worlds.get(&world).map_or(0, |w| w.requests.len() + w.wwise.posts.len())
    }

    /// Give the session an already loaded Wwise graph for `(packages,
    /// language)` (a host that loaded it elsewhere, tests); worlds that load
    /// these packages use it.
    pub fn install_wwise_graph(&mut self, packages: PathBuf, language: Option<String>, graph: Arc<WwiseGraph>) {
        self.install_banks(packages, language, BankSetState::Ready(graph));
    }

    /// Answer every request for `(packages, language)` with `state` from now
    /// on, without the library.
    fn install_banks(&mut self, packages: PathBuf, language: Option<String>, state: BankSetState) {
        let request = Arc::new(BankRequest { packages: packages.into(), language: language.map(Into::into), scope: BankScope::All, packs: None });
        let mut set = BankSet { installed: true, ..BankSet::new(request) };
        set.become_state(state, &mut self.bank_versions);
        for w in self.worlds.values_mut() {
            if w.wwise.banks.as_ref().is_some_and(|banks| set.serves(banks)) {
                w.wwise.banks = Some(Arc::clone(&set.request));
            }
        }
        self.bank_sets.retain(|known| !set.serves(&known.request));
        self.bank_sets.insert(0, set);
    }

    /// Set a world's Wwise runtime configuration (replaces its runtime; use
    /// before the world's first batch).
    pub fn set_wwise_config(&mut self, world: WorldId, config: WwiseConfig) {
        let layout = self.config.output_layout;
        let w = self.worlds.entry(world).or_insert_with(|| World::with_layout(layout));
        w.wwise.runtime = WwiseRuntime::new(config);
        // The new runtime has taken no banks yet.
        w.wwise.banks_seen = 0;
        if let Some(game) = w.game {
            w.wwise.runtime.set_game(game);
        }
    }

    /// Name a world's title: its timing (Halo CE's 33 ms start scans) and
    /// its mix's per-title rules (reverb parameter mapping and slew, the
    /// Halo 4 master ramp: `WorldMix::set_game`). Call before or with the
    /// world's first batch; a world never named keeps title-neutral rules.
    pub fn set_world_game(&mut self, world: WorldId, game: GameId) {
        let layout = self.config.output_layout;
        let w = self.worlds.entry(world).or_insert_with(|| World::with_layout(layout));
        w.game = Some(game);
        w.rules = AudioRules::of(Some(game));
        w.mix.set_game(game);
        w.wwise.runtime.set_game(game);
        // The title's pan law for the voices already there.
        w.set_layout(layout);
    }

    /// The layout the session mixes onto.
    pub fn output_layout(&self) -> OutputLayout {
        self.config.output_layout
    }

    /// Mix onto `layout` from the next block (research `device-output.md`
    /// #8: the endpoint's layout; spec §9 "Device recovery": rebuild the
    /// speaker layout from the negotiated format). Every world's buses,
    /// rooms, mixers and voices follow ([`OutputLayout`]); the timeline,
    /// the requests and their positions carry on. Call between blocks;
    /// [`Self::render_into`] then fills `layout.channels()` channels per
    /// frame. The transport does this on its device path
    /// (`crate::transport::AudioControl::set_output_layout`).
    pub fn set_output_layout(&mut self, layout: OutputLayout) {
        if layout == self.config.output_layout {
            return;
        }
        self.config.output_layout = layout;
        for w in self.worlds.values_mut() {
            w.set_layout(layout);
        }
        let frame = self.frame;
        for &world in self.worlds.keys() {
            self.log.push(DecisionEvent { frame, world, request: None, decision: layout_note(layout), reason: None });
        }
    }

    /// Device recovery (spec §9 "Device recovery", h2-reset.md,
    /// xaudio-reset.md, ce-reset.md): an endpoint change discarded
    /// `frames` mix frames the session had rendered but the old endpoint
    /// never played. Every playing source (a loop, a Wwise voice, a
    /// one-shot already under way) moves back that far, so it resumes from
    /// the last consumed position instead of skipping (ce-reset.md #1: keep
    /// PCM for a submitted region until consumed, resume from the last
    /// consumed position; h2-reset.md, xaudio-reset.md). Nothing is
    /// replayed: a one-shot that already ended stays ended, fades and starts
    /// are not repeated (no second admission), and the timeline keeps
    /// counting forward. A piece that began after the consumed position
    /// resumes at its start (traced). Returns the sources moved.
    pub fn rewind_sources(&mut self, frames: u64) -> usize {
        if frames == 0 {
            return 0;
        }
        let Self { worlds, media, feedback, log, now_ms, frame, .. } = self;
        let mut moved = 0;
        for (id, w) in worlds.iter_mut() {
            let mut cx = Cx { media: &mut *media, feedback: &mut *feedback, log: &mut *log, world: *id, now_ms: *now_ms };
            let (n, short) = w.rewind(&mut cx, frames, *frame);
            if n > 0 {
                cx.note(*frame, None, if short > 0 { "device recovery: sources rewound (some only to their piece's start)" } else { "device recovery: sources rewound to the consumed position" }, None);
            }
            moved += n;
        }
        moved
    }

    /// The world's recent Wwise post reports (event → action → target →
    /// media per post), oldest first.
    pub fn wwise_reports(&self, world: WorldId) -> Vec<PostReport> {
        self.worlds.get(&world).map(|w| w.wwise.runtime.reports().cloned().collect()).unwrap_or_default()
    }

    /// Queue a batch for the next `service` (bounded; a refused batch comes
    /// back with its reason).
    pub fn submit(&mut self, batch: SoundBatch) -> Result<(), UnacceptedBatch> {
        if self.retired.contains(&batch.world) || self.worlds.get(&batch.world).is_some_and(|w| w.retiring) {
            return Err(UnacceptedBatch { batch, reason: UnacceptedReason::Retired });
        }
        if let Some(&(epoch, sequence)) = self.submitted.get(&batch.world)
            && (batch.epoch < epoch || (batch.epoch == epoch && batch.sequence < sequence))
        {
            return Err(UnacceptedBatch { batch, reason: UnacceptedReason::Stale });
        }
        if self.incoming.len() >= self.config.max_pending_batches.max(1) {
            return Err(UnacceptedBatch { batch, reason: UnacceptedReason::QueueFull });
        }
        self.submitted.insert(batch.world, (batch.epoch, batch.sequence));
        self.incoming.push_back(batch);
        Ok(())
    }

    /// Close a world: no new starts, its master fades out over `fade_ms`,
    /// then every request ends `Retired` and the world (with its room tail,
    /// the recordings only it had registered and the banks only it played
    /// from) is dropped. Other worlds are untouched (spec §3.2 rule 5).
    ///
    /// The fade moves with the rendered frames. While no block is rendered
    /// nobody hears it, and the world ends without it.
    pub fn retire_world(&mut self, world: WorldId, fade_ms: f32) {
        // Take in what was submitted first, so its starts get their outcome.
        self.ingest_pending();
        let Self { worlds, media, feedback, log, now_ms, frame, retired, .. } = self;
        retired.insert(world);
        let Some(w) = worlds.get_mut(&world) else { return };
        if !w.retiring {
            w.retiring = true;
            w.retired_ms = *now_ms;
        }
        w.mix.retire.set(0.0, ms_to_frames(fade_ms));
        let mut cx = Cx { media, feedback, log, world, now_ms: *now_ms };
        cx.note(*frame, None, "world retiring", Some(SilenceReason::Retired));
        // Starts not yet due never begin.
        for s in w.scheduled.drain() {
            match s.op {
                SoundOp::Start { request, generation, pieces, .. } => {
                    if !w.ended.contains_key(&request.serial) && !w.requests.contains_key(&request.serial) {
                        report_unplayed(&mut cx, request, pieces.iter().map(|p| (generation, p.seq)));
                        cx.feedback.push(PlaybackFeedback::Ended { request, reason: SilenceReason::Retired, frame: *frame });
                        w.ended.insert(request.serial, EndedRequest::Other);
                    }
                }
                SoundOp::Queue { request, generation, pieces, .. } => report_unplayed(&mut cx, request, pieces.iter().map(|p| (generation, p.seq))),
                SoundOp::PostEvent { request, .. } if !w.ended.contains_key(&request.serial) && !w.wwise.posts.contains_key(&request.serial) => {
                    cx.feedback.push(PlaybackFeedback::Ended { request, reason: SilenceReason::Retired, frame: *frame });
                    w.ended.insert(request.serial, EndedRequest::SuppressWwiseFallback);
                }
                _ => {}
            }
        }
        if fade_ms <= 0.0 {
            w.retire_all(&mut cx, *frame);
        }
        self.finish_retired();
    }

    /// Drop the retiring worlds whose fade is over, or that nobody hears,
    /// with everything the session held for them alone.
    fn finish_retired(&mut self) {
        let Self { worlds, media, feedback, log, now_ms, frame, submitted, rendered_ms, bank_sets, .. } = self;
        let unheard = |w: &World| now_ms.saturating_sub(w.retired_ms.max(*rendered_ms)) > RETIRE_IDLE_MS;
        let done: Vec<WorldId> = worlds.iter().filter(|(_, w)| w.retiring && (w.mix.is_retired() || w.mix.is_frozen() || unheard(w))).map(|(&k, _)| k).collect();
        if done.is_empty() {
            return;
        }
        for id in done {
            if let Some(mut w) = worlds.remove(&id) {
                let mut cx = Cx { media: &mut *media, feedback: &mut *feedback, log: &mut *log, world: id, now_ms: *now_ms };
                w.retire_all(&mut cx, *frame);
                cx.note(*frame, None, "world retired", Some(SilenceReason::Retired));
                let own: Vec<MediaId> = w.media.keys().copied().filter(|media| !worlds.values().any(|other| other.media.contains_key(media))).collect();
                cx.media.forget(&own);
            }
            submitted.remove(&id);
        }
        drop_unused_banks(bank_sets, worlds);
    }

    fn ingest_pending(&mut self) {
        while let Some(batch) = self.incoming.pop_front() {
            self.ingest(batch);
        }
    }

    /// Take one batch in: map its times, apply the immediate ops and
    /// schedule the rest.
    fn ingest(&mut self, batch: SoundBatch) {
        let Self { worlds, media, feedback, log, now_ms, frame, retired, config, order, bank_sets, bank_versions, .. } = self;
        let id = batch.world;
        let mut cx = Cx { media, feedback, log, world: id, now_ms: *now_ms };
        if retired.contains(&id) {
            // Taken before the retirement: its starts still get an outcome.
            for op in batch.ops {
                match op {
                    SoundOp::Start { request, generation, pieces, .. } => {
                        report_unplayed(&mut cx, request, pieces.iter().map(|p| (generation, p.seq)));
                        cx.feedback.push(PlaybackFeedback::Ended { request, reason: SilenceReason::Retired, frame: *frame });
                    }
                    SoundOp::PostEvent { request, .. } => cx.feedback.push(PlaybackFeedback::Ended { request, reason: SilenceReason::Retired, frame: *frame }),
                    _ => {}
                }
            }
            return;
        }
        let layout = config.output_layout;
        let w = worlds.entry(id).or_insert_with(|| World::with_layout(layout));
        if let Some((epoch, sequence)) = w.last_batch
            && (batch.epoch < epoch || (batch.epoch == epoch && batch.sequence < sequence))
        {
            cx.note(*frame, None, "stale batch dropped", Some(SilenceReason::Stale));
            return;
        }
        w.last_batch = Some((batch.epoch, batch.sequence));
        if let Some(anchor) = w.map.begin_batch(batch.from, batch.tick_rate, batch.discontinuity, *frame, config.latency_frames) {
            cx.note(*frame, None, anchor.label(), None);
            // Halo CE's scans count from the new anchor.
            w.scan_anchor = Some(w.map.anchor_frame());
            if matches!(anchor, Anchor::Discontinuity(Discontinuity::Seek | Discontinuity::Reload)) {
                // A seek replaces the timeline: one-shots of the old one
                // that have not begun are dropped, not played late
                // (research `audio-clock.md`, replacement generation).
                // Persistent starts begin now and are the world's to keep.
                let pick = |op: &SoundOp| matches!(op, SoundOp::Start { voice, .. } | SoundOp::PostEvent { voice, .. } if !voice.persistent);
                w.cancel_scheduled(&mut cx, *frame, order.saturating_add(1), SilenceReason::Cancelled, pick);
            }
        }
        let mut cursor = w.map.map(TickTime::at(batch.from));
        if batch.scope == BatchScope::Full {
            // Only a complete install may infer removals from absence.
            let mentioned: HashSet<u64> = batch
                .ops
                .iter()
                .filter_map(|op| match op {
                    SoundOp::Start { request, .. }
                    | SoundOp::Queue { request, .. }
                    | SoundOp::SetSpatial { request, .. }
                    | SoundOp::SetGain { request, .. }
                    | SoundOp::CrossfadeHaloCePitch { request, .. }
                    | SoundOp::RestartHalo2BodyFade { request, .. }
                    | SoundOp::Release { request, .. }
                    | SoundOp::Cancel { request, .. }
                    | SoundOp::CancelUnstarted { request }
                    | SoundOp::PostEvent { request, .. } => Some(request.serial),
                    _ => None,
                })
                .collect();
            let absent: Vec<RequestId> = w.requests.values().filter(|r| !mentioned.contains(&r.id.serial) && !r.ended).map(|r| r.id).collect();
            for request in absent {
                *order += 1;
                w.schedule(cursor, *order, SoundOp::Release { request, at: TickTime::at(batch.from), fade_ms: 0.0 });
            }
        }
        let mut banks_moved = false;
        for op in batch.ops {
            match op {
                SoundOp::RegisterMedia(planned) => w.register(cx.media, planned),
                SoundOp::Prefetch { media } => {
                    let _ = cx.media.request(media, cx.now_ms);
                }
                SoundOp::SetListener(l) => w.listener = l,
                SoundOp::LoadBanks(request) => {
                    // At once: posts later in this batch wait for them.
                    let set = demand_banks(bank_sets, bank_versions, cx.media.library(), &request, cx.now_ms);
                    if !w.wwise.banks.as_ref().is_some_and(|banks| Arc::ptr_eq(banks, &set.request)) {
                        w.wwise.banks = Some(Arc::clone(&set.request));
                        banks_moved = true;
                        // Other banks (language, packages, level, zone set or
                        // sounds) whose graph is not in yet: the old graph
                        // retires first (retirement.md #1, streaming.md #5):
                        // new posts wait for the replacement, playing voices
                        // keep the old one, whether the replacement is still
                        // loading or has failed (failed banks end new posts,
                        // never the voices already playing on the old graph).
                        if !matches!(set.state, BankSetState::Ready(_)) && w.wwise.runtime.graph().is_some() {
                            w.wwise.runtime.unload_banks();
                        }
                    }
                    let mut outs = Vec::new();
                    w.wwise.use_banks(set, *frame, &mut outs);
                    cx.note(*frame, None, "wwise banks requested", None);
                    w.apply_wwise(&mut cx, outs, *frame);
                }
                op => {
                    // An op with its own time also dates the undated ones
                    // after it, unless it lies past this step (a one-shot's
                    // travel or effect delay, which can be seconds): that is
                    // its time alone, and must not hold back the step's
                    // listener moves, fades and stops.
                    let own = match &op {
                        SoundOp::Start { at, .. } | SoundOp::Release { at, .. } | SoundOp::PostEvent { at, .. } => {
                            let frame = w.map.map(*at);
                            if *at <= TickTime::at(batch.to) {
                                cursor = frame;
                            }
                            frame
                        }
                        _ => cursor,
                    };
                    if let SoundOp::SetPaused { paused: false, .. } = &op {
                        // A resume restarts Halo CE's scan clock (resumed at
                        // 500 ms, the next scan was 533).
                        w.scan_anchor = Some(u64::try_from(cursor.max(0)).unwrap_or(0));
                    }
                    *order += 1;
                    // Halo CE takes starts in at its sound update's scans.
                    // Keep the batch's own times for the other ops.
                    let at = match (&op, w.rules.scan_frame, w.scan_anchor) {
                        (SoundOp::Start { .. }, true, Some(anchor)) => ce_scan_frame(anchor, own),
                        (SoundOp::RestartHalo2BodyFade { at, .. }, _, _) => w.map.map(*at),
                        (SoundOp::ExpireWwiseRetry { at, .. }, _, _) => w.map.map(*at),
                        // Invalidate pending starts at the next render
                        // boundary, before the preview's scheduling latency.
                        (SoundOp::CancelUnstarted { .. }, _, _) => i64::try_from(*frame).unwrap_or(i64::MAX),
                        _ => own,
                    };
                    w.schedule(at, *order, op);
                }
            }
        }
        w.map.end_batch(batch.to);
        if banks_moved {
            drop_unused_banks(bank_sets, worlds);
        }
    }

    /// Apply every op due at or before frame `t` (late ones at `t`).
    fn apply_due(&mut self, t: u64, stats: &mut RenderStats) {
        let Self { worlds, media, feedback, log, now_ms, config, .. } = self;
        let config = &*config;
        for (id, w) in worlds.iter_mut() {
            let mut cx = Cx { media: &mut *media, feedback: &mut *feedback, log: &mut *log, world: *id, now_ms: *now_ms };
            while let Some(s) = w.scheduled.pop_due(t as i64) {
                if let Some(start_frame) = w.pending_start_frame(&s) {
                    w.schedule(start_frame, s.order, s.op);
                    continue;
                }
                let lateness = (t as i64).saturating_sub(s.frame).max(0) as u64;
                if lateness > 0 {
                    stats.late_ops += 1;
                    w.late_ops += 1;
                }
                stats.ops_applied += 1;
                w.apply(&mut cx, config, s.op, t, lateness, s.order);
            }
            // Delayed Wwise work due by now, at its own frame.
            if w.wwise.runtime.next_due().is_some_and(|d| d <= t) {
                let mut outs = Vec::new();
                w.wwise.runtime.advance(t, &mut outs);
                w.apply_wwise(&mut cx, outs, t);
                w.collect_wwise(&mut cx, t);
                w.collect_ended();
            }
        }
    }

    /// Take in submitted batches, apply ops already due (late), collect
    /// media completions and expire one-shots whose media stayed pending
    /// past their lateness budget. `now_ms` is service time (monotonic).
    pub fn service(&mut self, now_ms: u64) {
        self.now_ms = self.now_ms.max(now_ms);
        self.ingest_pending();
        let mut stats = RenderStats::default();
        let frame = self.frame;
        self.apply_due(frame, &mut stats);
        self.media.poll(self.now_ms, &mut self.feedback);
        self.service_banks(frame);
        let Self { worlds, media, feedback, log, now_ms, config, .. } = self;
        let stall_ms = config.stream_stall_ms;
        // The stall budget is a no-progress deadline on the media service
        // and the world's top-ups, which run in host time, not in mix
        // frames: it is counted in service time. A host that mixes ahead of
        // real time (an offline render on decode workers, the transport
        // refilling its ring) would otherwise end a stream still decoding.
        let now = *now_ms;
        for (id, w) in worlds.iter_mut() {
            let mut cx = Cx { media: &mut *media, feedback: &mut *feedback, log: &mut *log, world: *id, now_ms: *now_ms };
            // Wwise posts waiting for banks past their budget. A voice whose
            // media is still pending survives until its first page arrives
            // and then plays without a repost (m10-post.md: the post and
            // voice outlive the wait); only a wait without progress for the
            // stall budget ends it, one-shot or persistent (integration.md
            // §"pending", valhalla-failure.md #2). A paused, held or
            // virtual voice is not stalled.
            let mut outs = Vec::new();
            w.wwise.runtime.expire_waiting(frame, &mut outs);
            w.apply_wwise(&mut cx, outs, frame);
            let world_paused = w.paused;
            for v in w.wwise.voices.values_mut() {
                if v.is_over() {
                    continue;
                }
                // Waiting: a queued piece on pending media, or the first
                // lap not yet queued because the clip is still loading.
                let waiting_media = v.request.pending_media.or_else(|| (v.laps == 0 && !v.request.any_started && frame >= v.at_frame).then_some(v.media));
                let Some(media) = waiting_media else { continue };
                if !matches!(cx.media.state(media), MediaState::Pending) {
                    v.request.pending_media = None;
                    v.request.pending_since = None;
                    continue;
                }
                if world_paused || v.paused || v.held || v.request.virtual_ {
                    v.request.pending_since = Some(now);
                    continue;
                }
                let since = *v.request.pending_since.get_or_insert(now);
                let waited = now.saturating_sub(since) as f32;
                if waited > stall_ms.max(0.0) {
                    cx.note(frame, Some(v.playing), "wwise voice media made no progress past the stall budget", Some(SilenceReason::TimedOut));
                    v.failed = Some(SilenceReason::TimedOut);
                }
            }
            w.collect_wwise(&mut cx, frame);
            let paused = w.paused;
            for r in w.requests.values_mut() {
                if r.ended || r.end_reason.is_some() {
                    continue;
                }
                // Polling may have settled the wait since the last render.
                // Let the queue handle the ready clip or report the media failure.
                if let Some(media) = r.pending_media
                    && !matches!(cx.media.state(media), MediaState::Pending)
                {
                    r.pending_media = None;
                    r.pending_since = None;
                }
                if r.pending_media.is_none() {
                    // A queue that ran dry with nothing pending and nothing
                    // left sounding (`Starved`): the world never topped it
                    // up. It is a stream that made no progress, under the
                    // same budget as one waiting on media (coverage.md #8:
                    // the preview picks and measures its own no-progress
                    // deadline; spec §7.2), instead of silence with no
                    // limit. A pause or virtualization is not a stall.
                    if !r.starved || r.has_voice() || !r.queue.is_empty() {
                        continue;
                    }
                    if paused || r.virtual_ {
                        r.starved_since = Some(now);
                        continue;
                    }
                    let since = *r.starved_since.get_or_insert(now);
                    let waited = now.saturating_sub(since) as f32;
                    if waited > stall_ms.max(0.0) {
                        cx.note(frame, Some(r.id), "queue ran dry and stayed dry past the stall budget", Some(SilenceReason::TimedOut));
                        r.stop(&mut cx, 0.0, SilenceReason::TimedOut, frame);
                    }
                    continue;
                }
                if !r.params.persistent && !r.any_started {
                    // A one-shot that has not begun: its lateness budget,
                    // counted from its scheduled frame; `INFINITY` waits
                    // (H3, ODST and Reach keep a pending sound 250 ms and
                    // stop it at 251, research `audio-clock.md`).
                    let waited = i64::try_from(frame).unwrap_or(i64::MAX).saturating_sub(r.scheduled_frame).max(0) as f32 * 1000.0 / MIX_RATE as f32;
                    if waited > r.params.max_lateness_ms.max(0.0) {
                        cx.note(frame, Some(r.id), "one-shot media still pending past its deadline", Some(SilenceReason::Expired));
                        r.stop(&mut cx, 0.0, SilenceReason::Expired, frame);
                    }
                    continue;
                }
                // An admitted stream: no progress for the stall budget ends
                // it (spec §7.2). A pause or virtualization is not a stall.
                if paused || r.virtual_ {
                    r.pending_since = Some(now);
                    continue;
                }
                let since = *r.pending_since.get_or_insert(now);
                let waited = now.saturating_sub(since) as f32;
                if waited > stall_ms.max(0.0) {
                    cx.note(frame, Some(r.id), "stream made no progress past the stall budget", Some(SilenceReason::TimedOut));
                    r.stop(&mut cx, 0.0, SilenceReason::TimedOut, frame);
                }
            }
            w.collect_ended();
        }
        self.finish_retired();
    }

    /// Ask the library for the banks still loading, and for failed ones on
    /// their retry schedule.
    fn service_banks(&mut self, frame: u64) {
        let Self { media, now_ms, bank_sets, bank_versions, .. } = self;
        for set in bank_sets.iter_mut().filter(|set| set.is_due(*now_ms)) {
            set.ask(media.library(), bank_versions, *now_ms);
        }
        self.update_banks(frame);
    }

    /// Bring every world's runtime up to date with its banks.
    fn update_banks(&mut self, frame: u64) {
        let Self { worlds, media, feedback, log, now_ms, bank_sets, .. } = self;
        for (id, w) in worlds.iter_mut() {
            let Some(banks) = &w.wwise.banks else { continue };
            let Some(set) = bank_sets.iter().find(|set| Arc::ptr_eq(&set.request, banks)) else { continue };
            if w.wwise.banks_seen == set.version {
                continue;
            }
            let mut cx = Cx { media: &mut *media, feedback: &mut *feedback, log: &mut *log, world: *id, now_ms: *now_ms };
            let mut outs = Vec::new();
            w.wwise.use_banks(set, frame, &mut outs);
            w.apply_wwise(&mut cx, outs, frame);
        }
    }

    /// Choose which requests render audibly when more than `max_voices`
    /// have voices: highest priority first, then oldest (lowest serial).
    /// Only ready requests compete (`Request::is_ready`): one still waiting
    /// for its media takes no slot and leaves the incumbents playing; once
    /// ready it outranks a lower-priority voice (reach-channels.md #2,
    /// reach-impulses.md #1 and #6). Over the slots, an ODST request that
    /// has not started is held unbound and retried ([`Exhaustion::Retry`]);
    /// everything else advances virtually.
    fn choose_virtual(&mut self, stats: &mut RenderStats) {
        let Self { worlds, rank, config, log, frame, media, free_slots, .. } = self;
        rank.clear();
        for (id, w) in worlds.iter_mut() {
            for (&serial, r) in w.requests.iter_mut() {
                r.unbound_hold = false;
                r.ranked = false;
                if r.is_ready(&*media) {
                    rank.push((r.params.priority, *id, serial));
                }
            }
        }
        let budget = config.max_voices.max(1);
        if rank.len() > budget {
            rank.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        }
        for (i, &(_, id, serial)) in rank.iter().enumerate() {
            let over = i >= budget;
            let Some(w) = worlds.get_mut(&id) else { continue };
            let retry = w.rules.physical.exhaustion == Exhaustion::Retry;
            let Some(r) = w.requests.get_mut(&serial) else { continue };
            r.ranked = true;
            if over && retry && !r.any_started && r.current.is_none() {
                r.unbound_hold = true;
                r.virtual_ = false;
                log.push(DecisionEvent { frame: *frame, world: id, request: Some(r.id), decision: "no free render slot: held unbound, retried next pass (ODST)", reason: Some(SilenceReason::HostBudget) });
                continue;
            }
            let virtual_ = over;
            if r.virtual_ != virtual_ {
                log.push(DecisionEvent { frame: *frame, world: id, request: Some(r.id), decision: if virtual_ { "virtual: over the host voice budget" } else { "audible again" }, reason: virtual_.then_some(SilenceReason::HostBudget) });
            }
            r.virtual_ = virtual_;
            if virtual_ {
                stats.virtual_voices += 1;
            } else {
                stats.voices += 1;
            }
        }
        *free_slots = budget.saturating_sub(rank.len());
    }

    /// Bind ready, unstarted requests of a title with measured physical
    /// pools to a source of their encoding, in request order (the
    /// admission scan's order); with none free apply the title's
    /// [`Exhaustion`]: stop with `GameLimit` (reason 7) or hold and retry.
    /// A bound source is released when its request ends. Returns the
    /// requests held this span.
    fn bind_physical(w: &mut World, cx: &mut Cx<'_>, frame: u64) -> Vec<u64> {
        let policy = w.rules.physical;
        let Some(pools) = policy.pools else { return Vec::new() };
        let mut used = [0usize; 4];
        for i in w.requests.values().filter(|r| !r.ended).filter_map(|r| r.physical) {
            if let Some(u) = used.get_mut(i) {
                *u += 1;
            }
        }
        let mut held = Vec::new();
        for (&serial, r) in w.requests.iter_mut() {
            if r.physical.is_some() || r.ended || r.end_reason.is_some() || r.any_started || r.current.is_some() || !r.is_ready(&*cx.media) {
                continue;
            }
            let Some(i) = r.encoding(&*cx.media).and_then(PhysicalPolicy::pool_index) else { continue };
            let (Some(u), Some(&cap)) = (used.get_mut(i), pools.get(i)) else { continue };
            if *u < cap {
                *u += 1;
                r.physical = Some(i);
                continue;
            }
            match policy.exhaustion {
                Exhaustion::Stop => {
                    cx.note(frame, Some(r.id), "no free physical source of its encoding: stopped (reason 7, no_free_channel)", Some(SilenceReason::GameLimit));
                    r.stop(cx, 0.0, SilenceReason::GameLimit, frame);
                }
                Exhaustion::Retry => {
                    r.poll_head(cx, frame, false);
                    held.push(serial);
                }
                Exhaustion::Virtualize => {}
            }
        }
        held
    }

    /// Render one span `[start, end)` of every world into `out` (the span's
    /// slice of the block).
    fn render_span(&mut self, start: u64, end: u64, out: &mut [f32], stats: &mut RenderStats) {
        let n = usize::try_from(end - start).unwrap_or(0);
        let Self { worlds, media, feedback, log, now_ms, free_slots, .. } = self;
        for (id, w) in worlds.iter_mut() {
            if w.mix.is_frozen() {
                // Paused: voices and room keep their phase (spec §4.3).
                continue;
            }
            let retry = w.rules.physical.exhaustion == Exhaustion::Retry;
            let mut cx = Cx { media: &mut *media, feedback: &mut *feedback, log: &mut *log, world: *id, now_ms: *now_ms };
            w.mix.begin_span(n);
            let held = w.sync_holds(&mut cx, start);
            let unbound = Self::bind_physical(w, &mut cx, start);
            for (serial, r) in w.requests.iter_mut() {
                if held.contains(serial) || unbound.contains(serial) {
                    continue;
                }
                if r.unbound_hold {
                    r.poll_head(&mut cx, start, false);
                    continue;
                }
                // Ready since this block was ranked, about to start: a slot
                // left over, else wait (ODST) or start virtually.
                if !r.ranked && !r.any_started && r.current.is_none() && !r.ended && r.end_reason.is_none() && r.is_ready(&*cx.media) {
                    if *free_slots > 0 {
                        *free_slots -= 1;
                        r.ranked = true;
                    } else if retry {
                        r.poll_head(&mut cx, start, false);
                        continue;
                    } else {
                        r.ranked = true;
                        r.virtual_ = true;
                        cx.note(start, Some(r.id), "virtual: over the host voice budget", Some(SilenceReason::HostBudget));
                    }
                }
                let (direct, send) = w.mix.bus_and_send(r.params.bus);
                r.render(&mut cx, direct, send, start, n);
            }
            w.render_wwise(&mut cx, start, n);
            let resets = w.mix.finish_span(out, n);
            if resets > 0 {
                cx.note(start, None, "room runaway guard reset the reverb", None);
                stats.runaway_resets += resets;
            }
            w.collect_wwise(&mut cx, end);
            w.collect_ended();
        }
        stats.spans += 1;
    }

    /// Render `out.len() / channels` frames interleaved in the session's
    /// layout (`SessionConfig::output_layout`, stereo by default) at
    /// `MIX_RATE`, applying every op at its exact frame inside the block.
    pub fn render_into(&mut self, out: &mut [f32]) -> RenderStats {
        let ch = self.config.output_layout.channels();
        let frames = out.len() / ch;
        out.fill(0.0);
        let mut stats = RenderStats { frames, ..RenderStats::default() };
        if frames == 0 {
            return stats;
        }
        for w in self.worlds.values_mut() {
            w.mix.ensure(frames);
        }
        self.rendered_ms = self.now_ms;
        let block_start = self.frame;
        let block_end = block_start + frames as u64;
        if self.next_control <= block_start {
            self.control_tick(block_start);
        }
        self.choose_virtual(&mut stats);
        let mut t = block_start;
        while t < block_end {
            if self.next_control <= t {
                self.control_tick(t);
            }
            self.apply_due(t, &mut stats);
            let next = self
                .worlds
                .values()
                .flat_map(|w| [w.scheduled.front().map(|s| s.frame), w.wwise.runtime.next_due().map(|d| i64::try_from(d).unwrap_or(i64::MAX))])
                .flatten()
                .chain(std::iter::once(i64::try_from(self.next_control).unwrap_or(i64::MAX)))
                .min();
            let span_end = match next {
                Some(f) if f > t as i64 => (f as u64).min(block_end),
                // Something became due at `t` while applying (cannot
                // happen: every op at or before `t` was applied).
                Some(_) => t + 1,
                None => block_end,
            };
            let lo = usize::try_from(t - block_start).unwrap_or(0) * ch;
            let hi = usize::try_from(span_end - block_start).unwrap_or(0) * ch;
            if let Some(slice) = out.get_mut(lo..hi) {
                self.render_span(t, span_end, slice, &mut stats);
            }
            t = span_end;
        }
        self.frame = block_end;
        stats.peak = out.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        self.finish_retired();
        stats
    }

    /// The Wwise control tick at mix frame `frame`: every playing world's
    /// voices take their fades, volumes, pitch and LPF; the next tick is
    /// 1,024 frames later.
    fn control_tick(&mut self, frame: u64) {
        let Self { worlds, media, feedback, log, now_ms, next_control, control_ticks, .. } = self;
        *control_ticks += 1;
        for (id, w) in worlds.iter_mut() {
            if w.mix.is_frozen() {
                continue;
            }
            let mut cx = Cx { media: &mut *media, feedback: &mut *feedback, log: &mut *log, world: *id, now_ms: *now_ms };
            w.wwise_block(&mut cx, frame);
        }
        let step = BLOCK_FRAMES as u64;
        *next_control = next_control.saturating_add(step * (1 + frame.saturating_sub(*next_control) / step));
    }

    /// Bank files changed: voices that play from them end, their loops start
    /// again from the new file. `files` are FMOD banks (or the `.info` beside
    /// one) and Wwise packages; none named means any may have changed.
    ///
    /// - A classic loop goes on with the next piece of its queue; a one-shot
    ///   ends `Cancelled`.
    /// - A Wwise package is one library with the others of its folder: the
    ///   posts in flight end `Cancelled` and the world posts its loops
    ///   again; those wait for the banks like any post.
    ///
    /// Everything else plays on untouched. The files belong to the
    /// [`MediaLibrary`], which sessions share: the host tells it first
    /// ([`MediaLibrary::files_changed`]), so what is asked for here is read
    /// from the new ones.
    pub fn banks_changed(&mut self, files: &[PathBuf]) {
        let changed = ChangedBanks(files);
        let frame = self.frame;
        let Self { worlds, media, feedback, log, now_ms, bank_sets, bank_versions, .. } = self;
        let stale: BTreeMap<MediaId, PlannedMedia> = worlds
            .values()
            .flat_map(|w| &w.media)
            .filter(|&(&id, planned)| changed.stale(&planned.media, &media.state(id)))
            .map(|(&id, planned)| (id, planned.clone()))
            .collect();
        for (id, w) in worlds.iter_mut() {
            let mut cx = Cx { media: &mut *media, feedback: &mut *feedback, log: &mut *log, world: *id, now_ms: *now_ms };
            let mut cut = false;
            for r in w.requests.values_mut() {
                cut |= r.leave_banks(&mut cx, changed, &stale, frame);
            }
            w.collect_ended();
            let packages_changed = w.wwise.banks.as_ref().is_some_and(|banks| bank_sets.iter().any(|set| Arc::ptr_eq(&set.request, banks) && set.is_in(changed)));
            if packages_changed {
                // A post Wwise has not accepted yet waits on for the banks.
                let playing: Vec<u64> = w.wwise.posts.iter().filter(|(_, post)| post.accepted).map(|(&serial, _)| serial).collect();
                cut |= !playing.is_empty();
                let mut outs = Vec::new();
                for serial in playing {
                    w.wwise.runtime.stop_playing(RequestId { world: *id, serial }, 0.0, frame, &mut outs);
                }
                w.apply_wwise(&mut cx, outs, frame);
                w.collect_wwise(&mut cx, frame);
                w.wwise.runtime.unload_banks();
            }
            if cut {
                cx.note(frame, None, "bank files changed: what played from them ended", None);
            }
        }
        let ids: Vec<MediaId> = stale.keys().copied().collect();
        media.forget(&ids);
        for planned in stale.into_values() {
            media.register(planned);
        }
        for set in bank_sets.iter_mut().filter(|set| set.is_in(changed)) {
            set.start_over(media.library(), bank_versions, *now_ms);
        }
        self.update_banks(frame);
    }

    /// Move the feedback gathered so far to `out`, in order.
    pub fn drain_feedback(&mut self, out: &mut Vec<PlaybackFeedback>) {
        out.append(&mut self.feedback);
    }

    /// A read-only view of `world`'s playback.
    pub fn snapshot(&self, world: WorldId) -> Option<SoundSnapshot> {
        let w = self.worlds.get(&world)?;
        let mut counts = StateCounts { failed: w.failed, ended: w.ended_count, ..StateCounts::default() };
        counts.scheduled = w.scheduled.iter().filter(|s| matches!(s.op, SoundOp::Start { .. })).count();
        let master = w.mix.master();
        // Wwise voices are listed after the world's requests, under their
        // internal ids (the role's ordinal is the Sound or track node).
        let requests = w
            .requests
            .values()
            .chain(w.wwise.voices.values().filter(|v| !v.reported).map(|v| &v.request))
            .map(|r| {
                let state = r.state_label();
                match state {
                    "pending" => counts.pending += 1,
                    "active" => counts.active += 1,
                    "virtual" => counts.virtual_ += 1,
                    "draining" => counts.draining += 1,
                    "starved" => counts.starved += 1,
                    _ => {}
                }
                let c = r.controls_at(0);
                let playing = r.current.as_ref().or(r.fading.first());
                let piece = playing.map(|v| PieceSnapshot {
                    seq: v.seq,
                    kind: v.kind.label(),
                    media: v.media,
                    media_label: w.media.get(&v.media).map_or_else(|| v.media.to_string(), |planned| planned.media.label(None)),
                    source_position: v.source_position(),
                    source_frames: v.clip().frames,
                    started_frame: v.first_frame,
                });
                let bus = w.mix.buses.get(r.params.bus).value();
                RequestSnapshot {
                    request: r.id,
                    role: r.role.to_string(),
                    bus: bus_label(r.params.bus),
                    state,
                    generation: r.generation.0,
                    queued: r.queue.len(),
                    fading: r.fading.len(),
                    gains: GainStages { piece_db: playing.map_or(0.0, Voice::piece_gain_db), control: c.gain, spatial: c.spatial.gain, envelope: playing.map_or(0.0, Voice::envelope), bus, master },
                    piece,
                    spatialized: c.spatial.spatialized,
                    distance: c.spatial.distance,
                    wet: c.spatial.wet,
                    occlusion: c.spatial.occlusion,
                    last_outcome: r.last_outcome,
                    stages: r.stages,
                }
            })
            .collect();
        let events = self.log.iter().filter(|e| e.world == world).cloned().collect();
        Some(SoundSnapshot {
            world,
            frame: self.frame,
            listener: w.listener,
            environment: w.mix.reverb.environment().map(str::to_owned),
            paused: w.paused,
            retiring: w.retiring,
            counts,
            requests,
            events,
            media: self.media.stats(),
            dsp: dsp_coverage_with_inserts(w.mix.reverb.room.is_some(), w.wwise.banks.is_some(), w.mix.inserts.coverage()),
            time: TimeSnapshot { anchor_frame: w.map.anchor_frame(), anchor_tick: w.map.anchor_tick().0, anchors: w.map.anchors, slips: w.map.slips, late_ops: w.late_ops, expired: w.expired },
            runaway_resets: w.mix.reverb.runaway_resets,
            peak: w.mix.last_peak,
        })
    }

    /// The gain chain of a request in dB, for a log line.
    pub fn describe_gain(stages: &GainStages) -> String {
        format!(
            "piece {:.1} dB · control {:.1} dB · spatial {:.1} dB · bus {:.1} dB · master {:.1} dB",
            stages.piece_db,
            linear_to_db(stages.control),
            linear_to_db(stages.spatial),
            linear_to_db(stages.bus),
            linear_to_db(stages.master)
        )
    }
}

/// What the tests of this file and `session_wwise_tests.rs` hand a session.
#[cfg(test)]
mod test_ops {
    use blam_sim::sound::sound_media::WemLocation;
    use blam_tags::audio::wwise::hirc_records::HircObject;

    use super::*;

    pub(super) fn planned(media: &Arc<MediaRef>) -> PlannedMedia {
        PlannedMedia { media: Arc::clone(media), localized: None }
    }

    pub(super) fn register(media: &Arc<MediaRef>) -> SoundOp {
        SoundOp::RegisterMedia(planned(media))
    }

    pub(super) fn all_banks(packages: &Path, language: Option<&str>) -> Arc<BankRequest> {
        Arc::new(BankRequest { packages: Arc::from(packages), language: language.map(Arc::from), scope: BankScope::All, packs: None })
    }

    pub(super) fn load_banks(packages: &Path) -> SoundOp {
        SoundOp::LoadBanks(all_banks(packages, None))
    }

    /// The graph of one bank with `objects`; the files `streamed` lie beside
    /// it.
    pub(super) fn graph(packages: &Path, language: Option<&str>, objects: impl IntoIterator<Item = HircObject>, streamed: &[u32]) -> Arc<WwiseGraph> {
        let mut graph = WwiseGraph::new(packages.to_path_buf(), language.map(str::to_owned));
        for object in objects {
            graph.insert(9, object);
        }
        for &file in streamed {
            graph.add_streamed(file);
        }
        Arc::new(graph)
    }

    /// The id the runtime gives a file of the packages.
    pub(super) fn wem_id(packages: &Path, language: Option<&str>, file: u32, location: WemLocation) -> MediaId {
        wwise::wem_media(packages, language, file, None, location, false).id
    }

    /// A tone under the id of the streamed file `file`. Registered first, it
    /// is what the runtime's voice plays.
    pub(super) fn streamed_tone(packages: &Path, language: Option<&str>, file: u32, frames: u64) -> Arc<MediaRef> {
        Arc::new(MediaRef { id: wem_id(packages, language, file, WemLocation::Streamed), ..MediaRef::synthetic("streamed tone", frames, 1, MIX_RATE, 220.0) })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use blam_sim::game::world_clock::{Discontinuity, StepEvent, StepEventKind, StepEvents, Tick, WorldClock};
    use blam_sim::objects::object_placement::ObjectIndex;
    use blam_sim::sound::sound_commands::{FadeCurve, PieceChoice};
    use blam_sim::sound::sound_definitions::SoundEvents;
    use blam_sim::sound::sound_ids::{OwnerId, ProducerKind};
    use blam_sim::sound::sound_world::{SoundStep, SoundWorld};

    use super::test_ops::{all_banks, graph, load_banks, planned, register, streamed_tone, wem_id};
    use super::*;
    use crate::MIX_CHANNELS;

    const W1: WorldId = WorldId { slot: 1, generation: 0 };

    #[test]
    fn interleaved_batches_keep_frame_and_submission_order_through_cancellation() {
        let mut pending = Schedule::default();
        let mut expected = Vec::new();
        for n in 0..16_384 {
            let frame = [8000, -5, 1600, 3200, 4800, 0, 3200, 1600][n % 8];
            let order = n as u64;
            pending.insert(Scheduled { frame, order, op: SoundOp::CancelUnstarted { request: rid(W1, order) } });
            expected.push((frame, order));
        }
        expected.sort_unstable();
        let mut visited = Vec::new();
        pending.retain(|s| {
            visited.push((s.frame, s.order));
            s.frame != 3200 && s.order % 3 != 0
        });
        assert_eq!(visited, expected);
        expected.retain(|&(frame, order)| frame != 3200 && order % 3 != 0);
        assert!(pending.pop_due(-6).is_none());
        let mut actual = Vec::new();
        while let Some(s) = pending.pop_due(3200) {
            actual.push((s.frame, s.order));
        }
        assert_eq!(pending.front().unwrap().frame, 4800);
        actual.extend(pending.drain().map(|s| (s.frame, s.order)));
        assert_eq!(actual, expected);
        assert!(pending.front().is_none());
    }

    fn owner(world: WorldId, slot: u32) -> OwnerId {
        OwnerId { world, slot, generation: 0 }
    }

    fn role(world: WorldId, slot: u32) -> RoleId {
        RoleId { owner: owner(world, slot), producer: ProducerKind::Attachment, ordinal: 0, part: 0 }
    }

    fn rid(world: WorldId, serial: u64) -> RequestId {
        RequestId { world, serial }
    }

    fn media(label: &str, frames: u64) -> Arc<MediaRef> {
        Arc::new(MediaRef::synthetic(label, frames, 1, MIX_RATE, 440.0))
    }

    fn piece(seq: u32, media: MediaId, kind: PieceKind) -> Piece {
        Piece { seq, media, kind, gain_db: 0.0, pitch_cents: 0.0, fade_in_ms: 0.0, overlap_ms: 0.0, start_frame: 0, choice: PieceChoice::default() }
    }

    fn start(request: RequestId, role: RoleId, tick: u64, pieces: Vec<Piece>, persistent: bool) -> SoundOp {
        SoundOp::Start { request, role, at: TickTime::at(Tick(tick)), voice: VoiceParams { persistent, ..VoiceParams::default() }, generation: QueueGeneration(0), pieces }
    }

    fn batch(world: WorldId, sequence: u64, from: u64, to: u64, ops: Vec<SoundOp>) -> SoundBatch {
        SoundBatch { world, epoch: 0, sequence, from: Tick(from), to: Tick(to), tick_rate: 60.0, discontinuity: None, scope: BatchScope::Delta, ops }
    }

    fn session() -> AudioSession {
        AudioSession::new(SessionConfig::default(), MediaService::deterministic())
    }

    fn render(s: &mut AudioSession, blocks: usize, feedback: &mut Vec<PlaybackFeedback>) {
        let mut out = vec![0.0f32; BLOCK_FRAMES * MIX_CHANNELS];
        for _ in 0..blocks {
            let ms = s.frame() * 1000 / u64::from(MIX_RATE);
            s.service(ms);
            s.render_into(&mut out);
            s.drain_feedback(feedback);
        }
        s.service(s.frame() * 1000 / u64::from(MIX_RATE));
        s.drain_feedback(feedback);
    }

    fn started(fb: &[PlaybackFeedback], request: RequestId, seq: u32) -> Option<u64> {
        fb.iter().find_map(|f| match f {
            PlaybackFeedback::PieceStarted { request: r, seq: s, frame, .. } if *r == request && *s == seq => Some(*frame),
            _ => None,
        })
    }

    fn consumed(fb: &[PlaybackFeedback], request: RequestId, seq: u32) -> Option<u64> {
        fb.iter().find_map(|f| match f {
            PlaybackFeedback::PieceConsumed { request: r, seq: s, frame, .. } if *r == request && *s == seq => Some(*frame),
            _ => None,
        })
    }

    fn ends(fb: &[PlaybackFeedback], request: RequestId) -> Vec<SilenceReason> {
        fb.iter()
            .filter_map(|f| match f {
                PlaybackFeedback::Ended { request: r, reason, .. } if *r == request => Some(*reason),
                _ => None,
            })
            .collect()
    }

    /// device-output.md #8: a session on 5.1 renders six channels; a mono
    /// source behind the listener plays on the back pair alone (no center,
    /// no LFE, no front); a layout change mid-run keeps the request
    /// playing, on the new layout's back pair.
    #[test]
    fn a_surround_session_pans_onto_the_back_pair_and_follows_a_layout_change() {
        let m = media("tone", 96_000);
        let mut s = AudioSession::new(SessionConfig { output_layout: OutputLayout::Surround51, ..SessionConfig::default() }, MediaService::deterministic());
        let a = rid(W1, 1);
        let behind = VoiceSpatial { spatialized: true, direction: [-1.0, 0.0, 0.0], ..VoiceSpatial::default() };
        let op = SoundOp::Start { request: a, role: role(W1, 1), at: TickTime::at(Tick(0)), voice: VoiceParams { persistent: true, spatial: behind, ..VoiceParams::default() }, generation: QueueGeneration(0), pieces: vec![piece(0, m.id, PieceKind::Loop)] };
        assert!(s.submit(batch(W1, 1, 0, 1, vec![register(&m), op])).is_ok());
        let power = |s: &mut AudioSession, ch: usize, blocks: usize| {
            let mut out = vec![0.0f32; BLOCK_FRAMES * ch];
            let mut p = vec![0.0f64; ch];
            for _ in 0..blocks {
                s.service(s.frame() * 1000 / u64::from(MIX_RATE));
                let stats = s.render_into(&mut out);
                assert_eq!(stats.frames, BLOCK_FRAMES);
                for (k, v) in out.iter().enumerate() {
                    p[k % ch] += f64::from(*v) * f64::from(*v);
                }
            }
            p
        };
        let five = power(&mut s, 6, 6);
        assert!(five[4] > 0.0 && (five[4] - five[5]).abs() < 1e-4 * five[4], "{five:?}");
        assert_eq!(five[..4], [0.0; 4], "{five:?}");
        s.set_output_layout(OutputLayout::Quad);
        assert_eq!(s.output_layout(), OutputLayout::Quad);
        let quad = power(&mut s, 4, 2);
        assert!(quad[2] > 0.0 && (quad[2] - quad[3]).abs() < 1e-4 * quad[2], "{quad:?}");
        assert_eq!(quad[..2], [0.0; 2], "{quad:?}");
        assert!(s.log().iter().any(|e| e.decision == "output layout: quad"));
    }

    /// The stereo reference is unchanged by the layout work: a centered
    /// mono source on stereo gives the equal-power 1/√2 a side.
    #[test]
    fn the_stereo_reference_stays_two_channels() {
        let m = media("tone", 48_000);
        let mut s = session();
        assert_eq!(s.output_layout(), OutputLayout::Stereo);
        let a = rid(W1, 1);
        assert!(s.submit(batch(W1, 1, 0, 1, vec![register(&m), start(a, role(W1, 1), 0, vec![piece(0, m.id, PieceKind::Loop)], true)])).is_ok());
        let mut out = vec![0.0f32; BLOCK_FRAMES * 2];
        let mut equal = true;
        let mut heard = false;
        for _ in 0..4 {
            s.service(s.frame() * 1000 / u64::from(MIX_RATE));
            s.render_into(&mut out);
            for f in out.chunks(2) {
                equal &= f[0] == f[1];
                heard |= f[0] != 0.0;
            }
        }
        assert!(equal && heard);
    }

    #[test]
    fn two_requests_of_one_media_keep_their_own_cursors() {
        let m = media("shared", 48_000);
        let mut s = session();
        let a = rid(W1, 1);
        let b = rid(W1, 2);
        let ops = vec![register(&m), start(a, role(W1, 1), 0, vec![piece(0, m.id, PieceKind::Loop)], true), start(b, role(W1, 2), 3, vec![piece(0, m.id, PieceKind::Loop)], true)];
        assert!(s.submit(batch(W1, 1, 0, 4, ops)).is_ok());
        let mut fb = Vec::new();
        render(&mut s, 8, &mut fb);
        let (sa, sb) = (started(&fb, a, 0), started(&fb, b, 0));
        assert_eq!(sa, Some(2048));
        assert_eq!(sb, Some(2048 + 2400));
        let snap = s.snapshot(W1).unwrap_or_else(|| panic!("world"));
        let pos = |r: RequestId| snap.requests.iter().find(|x| x.request == r).and_then(|x| x.piece.as_ref()).map(|p| p.source_position);
        assert_eq!(pos(a).zip(pos(b)).map(|(x, y)| x - y), Some(2400));
    }

    #[test]
    fn a_queue_plays_gaplessly_then_starves() {
        let m = media("loop", 1000);
        let mut s = session();
        let a = rid(W1, 1);
        let ops = vec![register(&m), start(a, role(W1, 1), 0, vec![piece(0, m.id, PieceKind::In), piece(1, m.id, PieceKind::Loop)], true)];
        assert!(s.submit(batch(W1, 1, 0, 1, ops)).is_ok());
        let mut fb = Vec::new();
        render(&mut s, 6, &mut fb);
        let c0 = consumed(&fb, a, 0).unwrap_or(0);
        assert_eq!(started(&fb, a, 0), Some(2048));
        assert_eq!(c0, 2048 + 999);
        assert_eq!(started(&fb, a, 1), Some(c0 + 1));
        let c1 = consumed(&fb, a, 1).unwrap_or(0);
        assert!(fb.iter().any(|f| matches!(f, PlaybackFeedback::Starved { request, frame } if *request == a && *frame == c1 + 1)));
        assert!(ends(&fb, a).is_empty());
        // Holding: the media is still pinned by nothing (no voice).
        assert_eq!(s.media().stats().pinned, 0);
    }

    #[test]
    fn release_plays_the_queued_out_then_ends_naturally() {
        let m = media("loop", 1000);
        let out = media("out", 500);
        let mut s = session();
        let a = rid(W1, 1);
        let ops = vec![register(&m), register(&out), start(a, role(W1, 1), 0, vec![piece(0, m.id, PieceKind::Loop), piece(1, m.id, PieceKind::Loop)], true)];
        assert!(s.submit(batch(W1, 1, 0, 1, ops)).is_ok());
        let ops = vec![
            SoundOp::Queue { request: a, generation: QueueGeneration(1), mode: QueueMode::AfterCurrent, pieces: vec![piece(2, out.id, PieceKind::Out)] },
            SoundOp::Release { request: a, at: TickTime::at(Tick(1)), fade_ms: 0.0 },
        ];
        assert!(s.submit(batch(W1, 2, 1, 2, ops)).is_ok());
        let mut fb = Vec::new();
        render(&mut s, 8, &mut fb);
        // The queued loop body (seq 1) was superseded before it started.
        assert!(fb.iter().any(|f| matches!(f, PlaybackFeedback::Unplayed { request, generation, seqs } if *request == a && *generation == QueueGeneration(0) && seqs == &vec![1])));
        let c0 = consumed(&fb, a, 0).unwrap_or(0);
        assert_eq!(started(&fb, a, 2), Some(c0 + 1));
        let c2 = consumed(&fb, a, 2).unwrap_or(0);
        assert_eq!(c2, c0 + 500);
        assert_eq!(ends(&fb, a), vec![SilenceReason::NaturalEnd]);
        assert!(fb.iter().any(|f| matches!(f, PlaybackFeedback::Ended { request, frame, .. } if *request == a && *frame == c2 + 1)));
        assert!(!fb.iter().any(|f| matches!(f, PlaybackFeedback::Starved { .. })));
        assert_eq!(s.media().stats().pinned, 0);
    }

    #[test]
    fn cancel_before_start_ends_without_a_voice() {
        let m = media("one", 1000);
        let mut s = session();
        let a = rid(W1, 1);
        let ops = vec![register(&m), start(a, role(W1, 1), 0, vec![piece(0, m.id, PieceKind::Impulse)], false), SoundOp::Cancel { request: a, fade_ms: 50.0 }];
        assert!(s.submit(batch(W1, 1, 0, 1, ops)).is_ok());
        let mut fb = Vec::new();
        render(&mut s, 4, &mut fb);
        assert_eq!(ends(&fb, a), vec![SilenceReason::Cancelled]);
        assert!(started(&fb, a, 0).is_none());
        assert!(fb.iter().any(|f| matches!(f, PlaybackFeedback::Unplayed { request, .. } if *request == a)));
        assert_eq!(s.media().stats().pinned, 0);
    }

    #[test]
    fn cancel_unstarted_acknowledges_waiting_and_scheduled_requests_without_cutting_playback() {
        let playing_media = media("playing and scheduled", 8192);
        let waiting_media = media("held recording", 1024);
        let mut s = session();
        s.media_mut().register(planned(&waiting_media));
        s.media_mut().hold_pending(waiting_media.id);
        let (playing, scheduled, waiting) = (rid(W1, 1), rid(W1, 2), rid(W1, 3));
        let ops = vec![
            register(&playing_media),
            start(playing, role(W1, 1), 0, vec![piece(0, playing_media.id, PieceKind::Impulse)], false),
            start(waiting, role(W1, 1), 0, vec![piece(0, waiting_media.id, PieceKind::Impulse)], false),
            start(scheduled, role(W1, 1), 2, vec![piece(0, playing_media.id, PieceKind::Impulse)], false),
        ];
        assert!(s.submit(batch(W1, 1, 0, 3, ops)).is_ok());
        let mut out = vec![0.0; BLOCK_FRAMES * MIX_CHANNELS];
        for _ in 0..3 {
            s.service(s.frame() * 1000 / u64::from(MIX_RATE));
            s.render_into(&mut out);
        }
        // The preview has not drained feedback. Only the session knows
        // that one request is playing and another is admitted but waiting.
        let w = &s.worlds[&W1];
        assert!(w.requests[&playing.serial].any_started);
        assert_eq!(w.requests[&waiting.serial].pending_media, Some(waiting_media.id));
        assert!(!w.requests.contains_key(&scheduled.serial));
        assert!(w.scheduled.iter().any(|op| matches!(&op.op, SoundOp::Start { request, .. } if *request == scheduled)));

        let boundary = s.frame();
        let cancels = [playing, scheduled, waiting, scheduled].into_iter().map(|request| SoundOp::CancelUnstarted { request }).collect();
        assert!(s.submit(batch(W1, 2, 3, 4, cancels)).is_ok());
        s.service(boundary * 1000 / u64::from(MIX_RATE));
        let mut fb = Vec::new();
        s.drain_feedback(&mut fb);
        assert!(started(&fb, playing, 0).is_some_and(|frame| frame < boundary));
        assert!(ends(&fb, playing).is_empty());
        assert!(!admitted(&fb, scheduled));
        assert!(admitted(&fb, waiting));
        for id in [scheduled, waiting] {
            assert!(unplayed(&fb, id));
            assert!(fb.iter().any(|f| matches!(f, PlaybackFeedback::Ended { request, reason: SilenceReason::Cancelled, frame } if *request == id && *frame == boundary)));
        }

        s.media_mut().release_hold(waiting_media.id);
        render(&mut s, 9, &mut fb);
        for id in [scheduled, waiting] {
            assert_eq!(ends(&fb, id), [SilenceReason::Cancelled]);
            assert_eq!(started(&fb, id, 0), None);
        }
        assert_eq!(ends(&fb, playing), [SilenceReason::NaturalEnd]);
        assert_eq!(s.media().stats().pinned, 0);
    }

    #[test]
    fn stop_owner_stops_only_that_owner() {
        let m = media("loop", 4000);
        let mut s = session();
        let (a, b, c) = (rid(W1, 1), rid(W1, 2), rid(W1, 3));
        let pieces = || vec![piece(0, m.id, PieceKind::Loop), piece(1, m.id, PieceKind::Loop)];
        let ops = vec![register(&m), start(a, role(W1, 7), 0, pieces(), true), start(b, role(W1, 7), 0, pieces(), true), start(c, role(W1, 8), 0, pieces(), true)];
        assert!(s.submit(batch(W1, 1, 0, 1, ops)).is_ok());
        let mut fb = Vec::new();
        render(&mut s, 3, &mut fb);
        assert!(s.submit(batch(W1, 2, 1, 2, vec![SoundOp::StopOwner { owner: owner(W1, 7), fade_ms: 0.0 }])).is_ok());
        render(&mut s, 3, &mut fb);
        assert_eq!(ends(&fb, a), vec![SilenceReason::Cancelled]);
        assert_eq!(ends(&fb, b), vec![SilenceReason::Cancelled]);
        assert!(ends(&fb, c).is_empty());
        assert_eq!(s.live_requests(W1), 1);
    }

    #[test]
    fn every_request_ends_once_and_leases_return() {
        let m = media("loop", 3000);
        let mut s = session();
        let ids: Vec<RequestId> = (1..=4).map(|i| rid(W1, i)).collect();
        let mut ops = vec![register(&m)];
        for (i, &r) in ids.iter().enumerate() {
            ops.push(start(r, role(W1, i as u32), 0, vec![piece(0, m.id, PieceKind::Loop), piece(1, m.id, PieceKind::Loop)], true));
        }
        assert!(s.submit(batch(W1, 1, 0, 1, ops)).is_ok());
        let mut fb = Vec::new();
        render(&mut s, 2, &mut fb);
        let ops = vec![
            SoundOp::Release { request: ids[0], at: TickTime::at(Tick(1)), fade_ms: 0.0 },
            SoundOp::Release { request: ids[1], at: TickTime::at(Tick(1)), fade_ms: 20.0 },
            SoundOp::Cancel { request: ids[2], fade_ms: 0.0 },
            SoundOp::Cancel { request: ids[2], fade_ms: 0.0 },
            // A stale start of an existing request is ignored.
            start(ids[3], role(W1, 3), 1, vec![piece(5, m.id, PieceKind::Loop)], true),
        ];
        assert!(s.submit(batch(W1, 2, 1, 2, ops)).is_ok());
        render(&mut s, 4, &mut fb);
        s.retire_world(W1, 0.0);
        render(&mut s, 1, &mut fb);
        for &r in &ids {
            assert_eq!(ends(&fb, r).len(), 1, "{r}");
        }
        assert_eq!(ends(&fb, ids[3]), vec![SilenceReason::Retired]);
        assert_eq!(s.media().stats().pinned, 0);
        // Every started piece was consumed exactly once.
        let starts = fb.iter().filter(|f| matches!(f, PlaybackFeedback::PieceStarted { .. })).count();
        let consumes = fb.iter().filter(|f| matches!(f, PlaybackFeedback::PieceConsumed { .. })).count();
        assert_eq!(starts, consumes);
        assert!(s.submit(batch(W1, 3, 2, 3, Vec::new())).is_err());
    }

    #[test]
    fn a_late_one_shot_expires_and_a_late_loop_starts_now() {
        let m = media("one", 1000);
        let mut s = session();
        let (a, b) = (rid(W1, 1), rid(W1, 2));
        // The batch covers ticks 100..101; both starts are 30 ticks (500 ms)
        // before its start: late by more than 250 ms.
        let ops = vec![register(&m), start(a, role(W1, 1), 70, vec![piece(0, m.id, PieceKind::Impulse)], false), start(b, role(W1, 2), 70, vec![piece(0, m.id, PieceKind::Loop)], true)];
        assert!(s.submit(batch(W1, 1, 100, 101, ops)).is_ok());
        let mut fb = Vec::new();
        render(&mut s, 2, &mut fb);
        assert_eq!(ends(&fb, a), vec![SilenceReason::Expired]);
        assert!(started(&fb, a, 0).is_none());
        assert_eq!(started(&fb, b, 0), Some(0));
    }

    #[test]
    fn time_maps_continuously_and_re_anchors_on_a_seek() {
        let m = media("one", 100);
        let mut s = session();
        let (a, b) = (rid(W1, 1), rid(W1, 2));
        assert!(s.submit(batch(W1, 1, 0, 1, vec![register(&m)])).is_ok());
        assert!(s.submit(batch(W1, 2, 1, 3, vec![start(a, role(W1, 1), 2, vec![piece(0, m.id, PieceKind::Impulse)], false)])).is_ok());
        let mut fb = Vec::new();
        render(&mut s, 6, &mut fb);
        // Anchor tick 0 at frame 2048; tick 2 is 1600 frames later.
        assert_eq!(started(&fb, a, 0), Some(2048 + 1600));
        // A seek back to tick 0: it maps after the current frame plus latency.
        let mut seek = batch(W1, 3, 0, 1, vec![start(b, role(W1, 2), 0, vec![piece(0, m.id, PieceKind::Impulse)], false)]);
        seek.discontinuity = Some(Discontinuity::Seek);
        let now = s.frame();
        assert!(s.submit(seek).is_ok());
        render(&mut s, 4, &mut fb);
        assert_eq!(started(&fb, b, 0), Some(now + 2048));
    }

    /// Wwise posts (wwise-execution.md W1): each post is admitted and ends
    /// exactly once with its own reason: a voice whose packages are missing
    /// (`BankUnavailable`, never another title's), an empty event, an
    /// unknown event, a delayed Play cancelled by its playing id.
    #[test]
    fn wwise_posts_end_once_with_their_reason() {
        use crate::wwise::test_graph::{event_object, play, sound_object};

        let packages = PathBuf::from("/nonexistent/blam-audio-test/sound/pc");
        let objects = [sound_object(100, 5, 0, &[]), play(50, 100, 0, 0), play(51, 100, 0, 500), event_object(1, &[50]), event_object(2, &[]), event_object(3, &[51])];
        let mut s = session();
        s.install_wwise_graph(packages.clone(), None, graph(&packages, None, objects, &[5]));
        let post = |request: RequestId, event_id: u32| SoundOp::PostEvent { request, role: role(W1, 1), at: TickTime::at(Tick(0)), event_id, event_name: String::new(), voice: VoiceParams { persistent: true, ..VoiceParams::default() }, external: None };
        let (a, b, c, d) = (rid(W1, 1), rid(W1, 2), rid(W1, 3), rid(W1, 4));
        let ops = vec![load_banks(&packages), post(a, 1), post(b, 2), post(c, 99), post(d, 3)];
        assert!(s.submit(batch(W1, 1, 0, 1, ops)).is_ok());
        let mut fb = Vec::new();
        render(&mut s, 4, &mut fb);
        assert!(s.submit(batch(W1, 2, 1, 2, vec![SoundOp::Cancel { request: d, fade_ms: 0.0 }])).is_ok());
        render(&mut s, 4, &mut fb);
        for r in [a, b, c, d] {
            assert!(fb.iter().any(|f| matches!(f, PlaybackFeedback::Admitted { request, .. } if *request == r)), "{r} admitted");
        }
        let posted: Vec<_> = fb.iter().filter_map(|f| match f {
            PlaybackFeedback::WwisePosted { request, .. } => Some(*request),
            _ => None,
        }).collect();
        assert_eq!(posted, vec![a, b, d], "a registered event is accepted before reading media or executing a delayed action");
        assert_eq!(ends(&fb, a), vec![SilenceReason::BankUnavailable]);
        assert_eq!(ends(&fb, b), vec![SilenceReason::EmptyEvent]);
        assert_eq!(ends(&fb, c), vec![SilenceReason::UnknownEvent]);
        assert_eq!(ends(&fb, d), vec![SilenceReason::Cancelled]);
        assert_eq!(s.live_requests(W1), 0);
        // No internal voice feedback leaks out.
        assert!(fb.iter().filter_map(PlaybackFeedback::request).all(|r| r.serial < 1 << 63));
        let reports = s.wwise_reports(W1);
        assert_eq!(reports.len(), 4);
    }

    const WWISE_EFFECT_SOUND: &str = "sound\\test_voice";
    const WWISE_EFFECT: &str = "fx\\test_voice";
    const WWISE_EMITTER: ObjectIndex = ObjectIndex(0);

    /// One object whose effect plays one sound with `events`, out of
    /// `packages`.
    fn wwise_effect_world(packages: &Path, events: SoundEvents) -> SoundWorld {
        use blam_sim::sound::game_sound::EffectSound;
        use blam_sim::sound::object_sounds::ObjectSounds;
        use blam_sim::sound::sound_definitions::SoundDefinition;
        use blam_sim::sound::sound_scene::{PlannedOwner, SoundPlan, SourceOwner};
        use blam_tags::TagName;

        let mut sound = SoundDefinition::empty(WWISE_EFFECT_SOUND, GameId::Halo4);
        sound.events = events;
        let mut effect = sound.source.clone();
        effect.path = WWISE_EFFECT.to_owned();
        let row = EffectSound {
            effect: effect.clone(),
            event: 0,
            part: 0,
            sound: sound.source.clone(),
            looping: false,
            location: None,
            delay_s: (0.0, 0.0),
            via: Arc::from([]),
            world_space: true,
            type_scales: [false; 2],
        };
        let mut plan = SoundPlan::empty(GameId::Halo4);
        plan.banks = Some(all_banks(packages, None));
        plan.effect_sounds.insert(TagName::new(WWISE_EFFECT), Arc::from([row]));
        plan.sounds.insert(TagName::new(WWISE_EFFECT_SOUND), Arc::new(sound));
        plan.owners.push(Arc::new(PlannedOwner {
            owner: SourceOwner::Object(WWISE_EMITTER),
            origin: None,
            kind: None,
            definition: None,
            parent: None,
            held: None,
            name: None,
            variant: None,
            model: None,
            transform: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            markers: Vec::new(),
            functions: Vec::new(),
            attachments: Vec::new(),
            sounds: Arc::new(ObjectSounds::default()),
            rtpcs: Vec::new(),
            sweeteners: Vec::new(),
            sound_scenery: None,
            effects: vec![effect],
        }));
        SoundWorld::new(W1, Arc::new(plan))
    }

    /// The plan of `world` in another language.
    fn in_language(world: &SoundWorld, packages: &Path, language: &str) -> Arc<blam_sim::sound::sound_scene::SoundPlan> {
        let mut plan = world.plan().as_ref().clone();
        plan.settings.language = Some(language.to_owned());
        plan.banks = Some(all_banks(packages, Some(language)));
        Arc::new(plan)
    }

    fn step_wwise_effect(world: &mut SoundWorld, clock: &mut WorldClock, fire: bool) -> SoundBatch {
        let step = clock.advance_ticks(1);
        let mut events = StepEvents::default();
        if fire {
            events.push(StepEvent {
                owner: Some(WWISE_EMITTER),
                at: TickTime::at(step.from),
                kind: StepEventKind::EffectEventEntered { effect: WWISE_EFFECT.to_owned(), event: 0, instance: 0 },
            });
        }
        let plan = world.plan().id;
        world.advance(&SoundStep {
            plan,
            step,
            listener: ListenerState::default(),
            listener_teleported: false,
            listener_cluster: Default::default(),
            owners: &[],
            absent: &[],
            skipped: &[],
            events: &events,
            colliders: None,
            rain: 0.0,
            raining: None,
            underwater: None,
        })
    }

    /// The language changes new bank lookups; already-started voices keep
    /// their recordings until they end (retirement.md §1, streaming.md §5).
    #[test]
    fn wwise_scene_language_switch_keeps_the_old_voice_and_posts_on_the_new_graph() {
        use blam_sim::sound::sound_media::wwise_short_id;
        use crate::wwise::test_graph::{event_object, play, sound_object};

        let packages = PathBuf::from("/nonexistent/blam-audio-test/language/sound/pc");
        let event = "play_test_voice";
        let mut world = wwise_effect_world(&packages, SoundEvents { event: Some(event.to_owned()), ..SoundEvents::default() });
        let mut s = session();
        s.set_world_game(W1, GameId::Halo4);
        let mut install = world.install(TickTime::at(Tick(0)));
        let voice_of = |language: Option<&str>, file: u32| {
            let objects = [event_object(wwise_short_id(event), &[50]), play(50, 100, 0, 0), sound_object(100, file, 0, &[])];
            (graph(&packages, language, objects, &[file]), streamed_tone(&packages, language, file, 24_000))
        };
        let (default, first) = voice_of(None, 5);
        let (german, second) = voice_of(Some("german"), 6);
        s.install_wwise_graph(packages.clone(), None, default);
        s.install_banks(packages.clone(), Some("german".to_owned()), BankSetState::Loading { partial: None, attempts: 0 });
        install.push(register(&first));
        install.push(register(&second));
        assert!(s.submit(install).is_ok());
        let mut clock = WorldClock::new(60.0);
        assert!(s.submit(step_wwise_effect(&mut world, &mut clock, true)).is_ok());
        let mut feedback = Vec::new();
        render(&mut s, 4, &mut feedback);
        let before = s.wwise_reports(W1);
        let [old] = before.as_slice() else { panic!("expected the original post: {before:?}") };
        assert!(s.worlds[&W1].wwise.posts[&old.playing.serial].started);

        let new_plan = in_language(&world, &packages, "german");
        assert!(s.submit(world.reconcile(new_plan)).is_ok());
        assert!(s.submit(step_wwise_effect(&mut world, &mut clock, true)).is_ok());
        render(&mut s, 4, &mut feedback);
        let wwise = &s.worlds[&W1].wwise;
        assert_eq!(wwise.runtime.waiting_posts(), 1);
        assert!(wwise.posts[&old.playing.serial].started);
        assert!(ends(&feedback, old.playing).is_empty());

        s.install_wwise_graph(packages, Some("german".to_owned()), german);
        render(&mut s, 4, &mut feedback);
        let after = s.wwise_reports(W1);
        let [old, new] = after.as_slice() else { panic!("expected one post in each language: {after:?}") };
        assert!(s.worlds[&W1].wwise.posts[&old.playing.serial].started);
        assert!(s.worlds[&W1].wwise.posts[&new.playing.serial].started);
        assert_eq!(old.voices.iter().map(|&(_, _, id)| id).collect::<Vec<_>>(), [first.id]);
        assert_eq!(new.voices.iter().map(|&(_, _, id)| id).collect::<Vec<_>>(), [second.id]);
        render(&mut s, 28, &mut feedback);
        for report in [old, new] {
            assert_eq!(ends(&feedback, report.playing), vec![SilenceReason::NaturalEnd]);
        }
    }

    /// H4 `0x14034A050` and H2AMP `0x1403471F0` keep a delayed entry
    /// until the raw retry returns a playing ID, or try its fallback
    /// once at expiry. Exercise the session's real feedback sequence,
    /// including `Admitted` before Wwise knows whether the post can run.
    #[test]
    fn delayed_wwise_retries_use_session_post_results_before_falling_back() {
        use blam_sim::sound::sound_media::wwise_short_id;
        use crate::wwise::test_graph::{event_object, play, sound_object};

        const PRIMARY: &str = "play_test_primary";
        const FALLBACK: &str = "play_test_fallback";
        let packages = PathBuf::from("/nonexistent/blam-audio-test/delayed/sound/pc");
        let objects = || vec![event_object(wwise_short_id(FALLBACK), &[50]), play(50, 100, 0, 0), sound_object(100, 5, 0, &[])];

        for recovers in [false, true] {
            let mut world = wwise_effect_world(&packages, SoundEvents {
                event: Some(PRIMARY.to_owned()),
                fallback_event: Some(FALLBACK.to_owned()),
                delay_if_bank_missing: true,
                ..SoundEvents::default()
            });
            let mut s = session();
            s.set_world_game(W1, GameId::Halo4);
            s.install_wwise_graph(packages.clone(), None, graph(&packages, None, objects(), &[5]));
            let recording = streamed_tone(&packages, None, 5, 2400);
            let mut install = world.install(TickTime::at(Tick(0)));
            install.push(register(&recording));
            assert!(s.submit(install).is_ok());
            let mut clock = WorldClock::new(60.0);
            let mut posts = Vec::new();
            let mut feedback = Vec::new();
            for update in 0..=70 {
                if recovers && update == 10 {
                    // A registered control-only event has no PCM to start.
                    let mut replacement = objects();
                    replacement.push(event_object(wwise_short_id(PRIMARY), &[]));
                    s.install_wwise_graph(packages.clone(), None, graph(&packages, None, replacement, &[5]));
                }
                let batch = step_wwise_effect(&mut world, &mut clock, update == 0);
                posts.extend(batch.ops.iter().filter_map(|op| match op {
                    SoundOp::PostEvent { request, event_id, .. } => Some((update, *request, *event_id)),
                    _ => None,
                }));
                assert!(s.submit(batch).is_ok());
                let first = feedback.len();
                render(&mut s, 4, &mut feedback);
                let reply = world.feedback(&feedback[first..]);
                assert!(!reply.ops.iter().any(|op| matches!(op, SoundOp::PostEvent { .. })), "falling back immediately bypasses the delayed queue");
                assert!(s.submit(reply).is_ok());
            }

            let primary = wwise_short_id(PRIMARY);
            let fallback = wwise_short_id(FALLBACK);
            let expected = if recovers {
                vec![(0, primary), (10, primary)]
            } else {
                vec![(0, primary), (10, primary), (20, primary), (30, primary), (40, primary), (50, primary), (60, fallback)]
            };
            assert_eq!(posts.iter().map(|&(update, _, event)| (update, event)).collect::<Vec<_>>(), expected);
            for &(_, request, _) in &posts[..posts.len() - 1] {
                let sequence: Vec<_> = feedback.iter().filter(|f| f.request() == Some(request)).collect();
                assert!(matches!(sequence.as_slice(), [
                    PlaybackFeedback::Admitted { .. },
                    PlaybackFeedback::Ended { reason: SilenceReason::UnknownEvent, .. },
                ]), "{sequence:?}");
            }
            let (_, last, _) = posts[posts.len() - 1];
            assert!(feedback.iter().any(|f| matches!(f, PlaybackFeedback::WwisePosted { request, .. } if *request == last)));
            if recovers {
                assert_eq!(ends(&feedback, last), vec![SilenceReason::EmptyEvent]);
            } else {
                assert!(s.wwise_reports(W1).iter().any(|report| report.playing == last && report.voices.iter().any(|&(_, _, media)| media == recording.id)));
                assert_eq!(ends(&feedback, last), vec![SilenceReason::NaturalEnd]);
            }
        }
    }

    #[test]
    fn delayed_wwise_expiry_arbitrates_before_late_feedback() {
        use crate::wwise::test_graph::{event_object, play, sound_object};
        use blam_sim::sound::sound_media::wwise_short_id;

        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum Retry {
            Waiting,
            WaitingWithoutFallback,
            AcceptedWithDelayedPlay,
            AcceptedAndEnded,
            Refused,
            Withdrawn,
        }

        impl Retry {
            fn suppresses_fallback(self) -> bool {
                matches!(self, Self::AcceptedWithDelayedPlay | Self::AcceptedAndEnded | Self::Withdrawn)
            }
        }

        let primary = "play_test_primary";
        let fallback = "play_test_fallback";
        let packages = PathBuf::from("/nonexistent/blam-audio-test/retry-expiry/sound/pc");
        let language = "german";
        let outcomes = [Retry::Waiting, Retry::WaitingWithoutFallback, Retry::AcceptedWithDelayedPlay, Retry::AcceptedAndEnded, Retry::Refused, Retry::Withdrawn];
        for outcome in outcomes {
            let mut world = wwise_effect_world(
                &packages,
                SoundEvents {
                    event: Some(primary.to_owned()),
                    fallback_event: (outcome != Retry::WaitingWithoutFallback).then(|| fallback.to_owned()),
                    delay_if_bank_missing: true,
                    ..SoundEvents::default()
                },
            );
            let mut session = AudioSession::new(SessionConfig { latency_frames: 0, ..SessionConfig::default() }, MediaService::deterministic());
            session.set_world_game(W1, GameId::Halo4);
            session.install_wwise_graph(packages.clone(), None, graph(&packages, None, [], &[]));

            let mut objects = vec![sound_object(100, 5, 0, &[]), sound_object(101, 6, 0, &[]), event_object(wwise_short_id(fallback), &[50]), play(50, 100, 0, 0)];
            match outcome {
                Retry::AcceptedAndEnded => objects.push(event_object(wwise_short_id(primary), &[])),
                Retry::Refused => {}
                _ => {
                    objects.push(event_object(wwise_short_id(primary), &[51]));
                    let delay = if outcome == Retry::AcceptedWithDelayedPlay { 300 } else { 0 };
                    objects.push(play(51, 101, 0, delay));
                }
            }
            let mut install = world.install(TickTime::at(Tick(0)));
            for file in [5, 6] {
                install.push(register(&streamed_tone(&packages, Some(language), file, 2400)));
            }
            let mut replacement = Some(graph(&packages, Some(language), objects, &[5, 6]));
            session.install_banks(packages.clone(), Some(language.to_owned()), BankSetState::Loading { partial: None, attempts: 0 });
            assert!(session.submit(install).is_ok());

            let mut clock = WorldClock::new(60.0);
            let mut feedback = Vec::new();
            let mut out = vec![0.0; (MIX_RATE as usize / 60) * MIX_CHANNELS];
            let mut expiry = None;
            let mut delivered = 0;
            for update in 0..=60 {
                if update == 50 {
                    let new_plan = in_language(&world, &packages, language);
                    assert!(session.submit(world.reconcile(new_plan)).is_ok());
                }
                if update == 55 && !matches!(outcome, Retry::Waiting | Retry::WaitingWithoutFallback) {
                    if outcome == Retry::Withdrawn {
                        let reports = session.wwise_reports(W1);
                        let retry = reports.last().unwrap();
                        assert_eq!(retry.event_name, primary);
                        let mut cancel = world.feedback(&[]);
                        cancel.push(SoundOp::Cancel { request: retry.playing, fade_ms: 0.0 });
                        assert!(session.submit(cancel).is_ok());
                    }
                    session.install_wwise_graph(packages.clone(), Some(language.to_owned()), replacement.take().unwrap());
                }
                let batch = step_wwise_effect(&mut world, &mut clock, update == 0);
                expiry = expiry.or_else(|| {
                    batch.ops.iter().find_map(|op| match op {
                        SoundOp::ExpireWwiseRetry { retry, fallback, at } => Some((update, *retry, *fallback, *at)),
                        _ => None,
                    })
                });
                assert!(session.submit(batch).is_ok());
                session.service(session.frame() * 1000 / u64::from(MIX_RATE));
                session.render_into(&mut out);
                session.service(session.frame() * 1000 / u64::from(MIX_RATE));
                session.drain_feedback(&mut feedback);
                // The world sees the last retry's admission, but not its
                // acceptance or refusal, until after it schedules expiry.
                if update <= 50 {
                    assert!(session.submit(world.feedback(&feedback[delivered..])).is_ok());
                    delivered = feedback.len();
                }
            }
            let (update, retry, fallback, at) = expiry.expect("an in-flight retry reached expiry");
            assert_eq!(update, 60);
            let frame = session.worlds[&W1].map.map(at) as u64;
            assert!(admitted(&feedback, retry));

            if let Some(replacement) = replacement {
                // Both events would now resolve. Only the fallback survives.
                session.install_wwise_graph(packages.clone(), Some(language.to_owned()), replacement);
            }
            if outcome == Retry::AcceptedWithDelayedPlay {
                let post = &session.worlds[&W1].wwise.posts[&retry.serial];
                assert!(post.accepted && !post.started);
            }
            render(&mut session, 24, &mut feedback);
            let retry_accepted = matches!(outcome, Retry::AcceptedWithDelayedPlay | Retry::AcceptedAndEnded);
            assert_eq!(feedback.iter().any(|f| matches!(f, PlaybackFeedback::WwisePosted { request, .. } if *request == retry)), retry_accepted, "{outcome:?}");
            match outcome {
                Retry::Waiting | Retry::WaitingWithoutFallback => {
                    assert_eq!(ends(&feedback, retry), [SilenceReason::Expired]);
                    assert!(feedback.iter().any(|f| matches!(f, PlaybackFeedback::Ended { request, frame: at, .. } if *request == retry && *at == frame)));
                }
                Retry::AcceptedWithDelayedPlay => assert_eq!(ends(&feedback, retry), [SilenceReason::NaturalEnd]),
                Retry::AcceptedAndEnded => assert_eq!(ends(&feedback, retry), [SilenceReason::EmptyEvent]),
                Retry::Refused => assert_eq!(ends(&feedback, retry), [SilenceReason::UnknownEvent]),
                Retry::Withdrawn => assert_eq!(ends(&feedback, retry), [SilenceReason::Cancelled]),
            }
            if let Some(fallback) = fallback {
                if outcome.suppresses_fallback() {
                    assert_eq!(ends(&feedback, fallback), [SilenceReason::Cancelled]);
                    assert!(!admitted(&feedback, fallback));
                } else {
                    assert!(feedback.iter().any(|f| matches!(f, PlaybackFeedback::Admitted { request, frame: at } if *request == fallback && *at == frame)));
                    assert_eq!(ends(&feedback, fallback), [SilenceReason::NaturalEnd]);
                }
            } else {
                assert_eq!(outcome, Retry::WaitingWithoutFallback);
            }
            let reply = world.feedback(&feedback[delivered..]);
            assert!(!reply.ops.iter().any(|op| matches!(op, SoundOp::PostEvent { .. })));
        }
    }

    /// H4 `0x14034A990` and H2AMP `0x140347B40` put the selected file ID
    /// on a raw external post; an AKPK external-table miss (H4
    /// `0x1406FCEF0` → `0x140818110`, streaming.md §3) is a media failure,
    /// not a failed registration or reason to try the sound's fallback.
    #[test]
    fn a_registered_external_event_with_missing_wem_ends_without_fallback() {
        use blam_sim::sound::sound_definitions::{EXTERNAL_VOICE_COOKIE, ExternalVoiceVariant, external_voice_file_id};
        use blam_sim::sound::sound_media::{WemLocation, wwise_package_dir, wwise_short_id};
        use blam_tags::audio::wwise::hirc_records::{HircObject, StreamType};
        use crate::wwise::test_graph::{event_object, play, sound};

        const PRIMARY: &str = "play_test_voice";
        const FALLBACK: &str = "play_test_fallback";
        let temp = blam_tags::test_kits::TempDir::new("blam-audio-missing-external");
        let root = temp.join("tags");
        let packages = wwise_package_dir(&root);
        std::fs::create_dir_all(&packages).expect("create temporary package folder");
        let mut pck = b"AKPK".to_vec();
        // Version 1; four tables, each containing only its zero count.
        for word in [36u32, 1, 4, 4, 4, 4, 0, 0, 0, 0] {
            pck.extend_from_slice(&word.to_le_bytes());
        }
        std::fs::write(packages.join("sfxbank.pck"), pck).expect("write temporary AKPK directory");
        let voice_path = "test\\missing.wav";
        let file_id = external_voice_file_id(voice_path);
        let events = SoundEvents {
            event: Some(PRIMARY.to_owned()),
            fallback_event: Some(FALLBACK.to_owned()),
            external_source: true,
            override_external_event: true,
            voice_variants: vec![ExternalVoiceVariant { flags: 0, voice_path: voice_path.to_owned(), file_id, duration_s: 0.5, skip_fraction: 0.0 }],
            delay_if_bank_missing: true,
            ..SoundEvents::default()
        };
        let mut voice = sound(100, EXTERNAL_VOICE_COOKIE, 0, &[]);
        voice.source.plugin_id = 0x0008_0001;
        voice.source.stream_type = StreamType::Embedded;
        let objects = [HircObject::Sound(voice), play(50, 100, 0, 0), event_object(wwise_short_id(PRIMARY), &[50]), event_object(wwise_short_id(FALLBACK), &[])];

        let mut world = wwise_effect_world(&packages, events);
        let mut s = session();
        s.set_world_game(W1, GameId::Halo4);
        let media_id = wem_id(&packages, None, file_id, WemLocation::External);
        s.install_wwise_graph(packages.clone(), None, graph(&packages, None, objects, &[]));
        assert!(s.submit(world.install(TickTime::at(Tick(0)))).is_ok());
        let mut clock = WorldClock::new(60.0);
        let batch = step_wwise_effect(&mut world, &mut clock, true);
        let request = batch.ops.iter().find_map(|op| match op {
            SoundOp::PostEvent { request, external: Some(binding), .. } if binding.file_id == file_id => Some(*request),
            _ => None,
        }).expect("the scene posts the bound external voice");
        assert!(s.submit(batch).is_ok());
        let mut feedback = Vec::new();
        render(&mut s, 8, &mut feedback);
        assert!(feedback.iter().any(|f| matches!(f, PlaybackFeedback::WwisePosted { request: id, .. } if *id == request)));
        let filename = format!("{file_id}.wem");
        assert!(feedback.iter().any(|f| matches!(f, PlaybackFeedback::MediaFailed { media, reason: SilenceReason::MissingPackageEntry, detail } if *media == media_id && detail.contains(&filename))), "{feedback:?}");
        assert_eq!(ends(&feedback, request), vec![SilenceReason::MissingPackageEntry]);
        assert!(!world.feedback(&feedback).ops.iter().any(|op| matches!(op, SoundOp::PostEvent { .. })));
        for _ in 0..=60 {
            let next = step_wwise_effect(&mut world, &mut clock, false);
            assert!(!next.ops.iter().any(|op| matches!(op, SoundOp::PostEvent { .. })), "{:?}", next.ops);
        }
        let reports = s.wwise_reports(W1);
        let [report] = reports.as_slice() else { panic!("expected one post: {reports:?}") };
        assert_eq!(report.playing, request);
        assert!(report.voices.iter().any(|&(_, _, media)| media == media_id));
    }

    #[test]
    fn cancel_unstarted_drops_a_wwise_delayed_post_and_preserves_a_playing_post() {
        use crate::wwise::test_graph::{event_object, play, sound_object};

        let packages = PathBuf::from("/nonexistent/blam-audio-test/cancel-unstarted/sound/pc");
        let objects = [sound_object(100, 5, 0, &[]), play(50, 100, 0, 0), play(51, 100, 0, 300), event_object(1, &[50]), event_object(2, &[51])];
        let recording = streamed_tone(&packages, None, 5, 4800);
        let mut s = session();
        s.install_wwise_graph(packages.clone(), None, graph(&packages, None, objects, &[5]));
        let (playing, delayed, scheduled) = (rid(W1, 1), rid(W1, 2), rid(W1, 3));
        let post = |request, tick, event_id| SoundOp::PostEvent { request, role: role(W1, 1), at: TickTime::at(Tick(tick)), event_id, event_name: String::new(), voice: VoiceParams::default(), external: None };
        let ops = vec![
            register(&recording),
            load_banks(&packages),
            post(playing, 0, 1),
            post(delayed, 0, 2),
            post(scheduled, 2, 1),
        ];
        assert!(s.submit(batch(W1, 1, 0, 3, ops)).is_ok());
        let mut out = vec![0.0; BLOCK_FRAMES * MIX_CHANNELS];
        for _ in 0..3 {
            s.service(s.frame() * 1000 / u64::from(MIX_RATE));
            s.render_into(&mut out);
        }
        assert!(s.worlds[&W1].wwise.posts[&playing.serial].started);
        assert!(!s.worlds[&W1].wwise.posts[&delayed.serial].started);
        let boundary = s.frame();
        let cancels = [playing, delayed, scheduled].into_iter().map(|request| SoundOp::CancelUnstarted { request }).collect();
        assert!(s.submit(batch(W1, 2, 3, 4, cancels)).is_ok());
        s.service(boundary * 1000 / u64::from(MIX_RATE));
        let mut fb = Vec::new();
        s.drain_feedback(&mut fb);
        assert!(ends(&fb, playing).is_empty());
        assert!(admitted(&fb, delayed));
        assert!(!admitted(&fb, scheduled));
        for id in [delayed, scheduled] {
            assert!(fb.iter().any(|f| matches!(f, PlaybackFeedback::Ended { request, reason: SilenceReason::Cancelled, frame } if *request == id && *frame == boundary)));
        }
        render(&mut s, 16, &mut fb);
        assert_eq!(ends(&fb, playing), [SilenceReason::NaturalEnd]);
        assert_eq!(ends(&fb, delayed), [SilenceReason::Cancelled]);
        assert_eq!(ends(&fb, scheduled), [SilenceReason::Cancelled]);
        assert_eq!(s.live_requests(W1), 0);
    }

    /// h2-cue-channels.md: occurrence, selected media, ready, first sample
    /// and the audible binding are kept apart. With one render slot the
    /// higher-priority request binds; the other renders virtually (a first
    /// sample, no binding) until the slot is free.
    #[test]
    fn request_stages_keep_logical_and_physical_apart() {
        let (m1, m2) = (media("stage one", 4_000), media("stage two", 48_000));
        let mut s = AudioSession::new(SessionConfig { max_voices: 1, ..SessionConfig::default() }, MediaService::deterministic());
        let (a, b) = (rid(W1, 1), rid(W1, 2));
        let mut sa = start(a, role(W1, 1), 0, vec![piece(0, m1.id, PieceKind::Impulse)], false);
        if let SoundOp::Start { voice, .. } = &mut sa {
            voice.priority = 5;
        }
        let sb = start(b, role(W1, 2), 0, vec![piece(0, m2.id, PieceKind::Impulse)], false);
        assert!(s.submit(batch(W1, 1, 0, 1, vec![register(&m1), register(&m2), sa, sb])).is_ok());
        let mut fb = Vec::new();
        render(&mut s, 3, &mut fb);
        let stages = |s: &AudioSession, r: RequestId| s.snapshot(W1).and_then(|snap| snap.requests.iter().find(|q| q.request == r).map(|q| q.stages));
        let (ga, gb) = (stages(&s, a).expect("a"), stages(&s, b).expect("b"));
        assert_eq!(ga.media, Some(m1.id));
        assert_eq!(gb.media, Some(m2.id));
        assert!(ga.admitted.is_some() && ga.ready.is_some() && ga.first_sample.is_some());
        assert_eq!(ga.logical, ga.ready, "a logical channel on readiness");
        assert!(gb.logical.is_some(), "a virtual request holds a logical channel");
        assert_eq!(ga.bound, ga.first_sample, "audible from its first sample");
        assert!(gb.first_sample.is_some(), "it renders virtually");
        assert_eq!(gb.bound, None, "no render slot: no onset");
        // `a` ends; `b` takes the slot and binds after its first sample.
        render(&mut s, 8, &mut fb);
        let gb = stages(&s, b).expect("b");
        assert!(gb.bound.is_some_and(|f| Some(f) > gb.first_sample), "{gb:?}");
    }

    fn submitted(fb: &[PlaybackFeedback], request: RequestId, seq: u32) -> Vec<u64> {
        fb.iter()
            .filter_map(|f| match f {
                PlaybackFeedback::PieceSubmitted { request: r, seq: q, frame, .. } if *r == request && *q == seq => Some(*frame),
                _ => None,
            })
            .collect()
    }

    /// reach-channels.md #2, reach-impulses.md #1 and #6: a request still
    /// waiting for its media takes no render slot and takes no logical
    /// channel, so the lower-priority incumbent stays audible; once ready
    /// it outranks the incumbent, which goes virtual.
    #[test]
    fn a_pending_request_takes_no_slot_until_ready() {
        let (ma, mb) = (media("incumbent", 96_000), media("challenger", 96_000));
        let mut s = AudioSession::new(SessionConfig { max_voices: 1, ..SessionConfig::default() }, MediaService::deterministic());
        s.media_mut().register(planned(&ma));
        s.media_mut().register(planned(&mb));
        s.media_mut().hold_pending(mb.id);
        let (a, b) = (rid(W1, 1), rid(W1, 2));
        let sa = start(a, role(W1, 1), 0, vec![piece(0, ma.id, PieceKind::Impulse)], false);
        let mut sb = start(b, role(W1, 2), 0, vec![piece(0, mb.id, PieceKind::Loop)], true);
        if let SoundOp::Start { voice, .. } = &mut sb {
            voice.priority = 5;
        }
        assert!(s.submit(batch(W1, 1, 0, 1, vec![sa, sb])).is_ok());
        let mut fb = Vec::new();
        render(&mut s, 3, &mut fb);
        let snap = |s: &AudioSession, r: RequestId| s.snapshot(W1).and_then(|snap| snap.requests.iter().find(|q| q.request == r).map(|q| (q.state, q.stages)));
        let (state_a, ga) = snap(&s, a).expect("a");
        let (_, gb) = snap(&s, b).expect("b");
        assert_eq!(state_a, "active", "the pending challenger leaves it playing");
        assert_eq!(ga.bound, ga.first_sample);
        assert_eq!(gb.logical, None, "no channel while it waits");
        s.media_mut().release_hold(mb.id);
        render(&mut s, 3, &mut fb);
        let (state_a, _) = snap(&s, a).expect("a");
        let (_, gb) = snap(&s, b).expect("b");
        assert_eq!(state_a, "virtual", "the ready challenger outranks it");
        assert!(gb.logical.is_some() && gb.bound.is_some(), "{gb:?}");
    }

    /// reach-timing.md: the submitted PCM is its own observation, once per
    /// piece, never after the audible start; a synchronized track whose
    /// partner waits submits and does not start.
    #[test]
    fn pieces_are_submitted_before_they_start() {
        let m = media("one", 4_000);
        let mut s = session();
        let a = rid(W1, 1);
        assert!(s.submit(batch(W1, 1, 0, 1, vec![register(&m), start(a, role(W1, 1), 0, vec![piece(0, m.id, PieceKind::Impulse)], false)])).is_ok());
        let mut fb = Vec::new();
        render(&mut s, 4, &mut fb);
        let sub = submitted(&fb, a, 0);
        assert_eq!(sub.len(), 1, "once per piece");
        assert!(started(&fb, a, 0).is_some_and(|f| sub.first().is_some_and(|&g| g <= f)));

        let (ma, mb) = (media("track a", 48_000), media("track b", 48_000));
        let mut s = session();
        s.media_mut().register(planned(&ma));
        s.media_mut().register(planned(&mb));
        s.media_mut().hold_pending(mb.id);
        let (a, b) = (rid(W1, 1), rid(W1, 2));
        let ops = vec![sync_start(a, role(W1, 1), vec![piece(0, ma.id, PieceKind::Loop)], 7), sync_start(b, role(W1, 1), vec![piece(0, mb.id, PieceKind::Loop)], 7)];
        assert!(s.submit(batch(W1, 1, 0, 1, ops)).is_ok());
        let mut fb = Vec::new();
        render(&mut s, 4, &mut fb);
        assert_eq!(submitted(&fb, a, 0).len(), 1, "the ready track hands over its PCM");
        assert!(started(&fb, a, 0).is_none(), "and waits for its partner");
        assert!(submitted(&fb, b, 0).is_empty());
        s.media_mut().release_hold(mb.id);
        render(&mut s, 2, &mut fb);
        assert_eq!(submitted(&fb, a, 0).len(), 1, "not again when it starts");
        assert_eq!(submitted(&fb, b, 0).len(), 1);
        assert!(started(&fb, a, 0).is_some());
    }

    /// h3-capacity.md, voice-onset.md: Halo 3 has 44 mono physical sources;
    /// the 45th ready mono sound finds none and is stopped (reason 7,
    /// `GameLimit`) without a sample, the 44 bound ones untouched.
    #[test]
    fn halo_3_stops_a_sound_with_no_free_source() {
        let m = media("mono", 48_000);
        let mut s = session();
        s.set_world_game(W1, GameId::Halo3);
        let mut ops = vec![register(&m)];
        for i in 1..=45u64 {
            ops.push(start(rid(W1, i), role(W1, i as u32), 0, vec![piece(0, m.id, PieceKind::Impulse)], true));
        }
        assert!(s.submit(batch(W1, 1, 0, 1, ops)).is_ok());
        let mut fb = Vec::new();
        // Tick 0 maps to frame 2,048 (two blocks of latency).
        render(&mut s, 4, &mut fb);
        let limited: Vec<u64> = (1..=45u64).filter(|&i| ends(&fb, rid(W1, i)) == vec![SilenceReason::GameLimit]).collect();
        assert_eq!(limited, vec![45]);
        assert!(started(&fb, rid(W1, 45), 0).is_none());
        assert_eq!((1..=44u64).filter(|&i| started(&fb, rid(W1, i), 0).is_some()).count(), 44);
    }

    /// Research wave 9, g2:139: every Halo 3 stop of a started voice fades
    /// linearly over 55 ms (2,640 frames at 48 kHz) before the voice is
    /// gone, a cut included; the request, and the physical source it
    /// holds, stay until then, so a start in the same span finds no free
    /// source. A title-neutral world cuts at once.
    #[test]
    fn halo_3_stops_ramp_for_55_ms_and_hold_their_source() {
        let end_frame = |game: Option<GameId>| {
            let m = media("mono", 48_000);
            let mut s = session();
            if let Some(g) = game {
                s.set_world_game(W1, g);
            }
            let a = rid(W1, 1);
            assert!(s.submit(batch(W1, 1, 0, 1, vec![register(&m), start(a, role(W1, 1), 0, vec![piece(0, m.id, PieceKind::Impulse)], true)])).is_ok());
            let mut fb = Vec::new();
            render(&mut s, 4, &mut fb);
            assert!(started(&fb, a, 0).is_some());
            assert!(s.submit(batch(W1, 2, 1, 2, vec![SoundOp::Cancel { request: a, fade_ms: 0.0 }])).is_ok());
            render(&mut s, 8, &mut fb);
            assert_eq!(ends(&fb, a), vec![SilenceReason::Cancelled]);
            fb.iter()
                .find_map(|f| match f {
                    PlaybackFeedback::Ended { request, frame, .. } if *request == a => Some(*frame),
                    _ => None,
                })
                .expect("ended")
        };
        let (cut, ramped) = (end_frame(None), end_frame(Some(GameId::Halo3)));
        let ramp = ms_to_frames(H3_STOP_RAMP_MS);
        assert_eq!(ramp, 2_640);
        assert!(ramped.abs_diff(cut + ramp) <= 2, "cut {cut}, ramped {ramped}");

        // The faded voice's source is still held: 44 mono sources, one
        // cancelled, a 45th started in the same span is refused.
        let m = media("mono", 48_000);
        let mut s = session();
        s.set_world_game(W1, GameId::Halo3);
        let mut ops = vec![register(&m)];
        for i in 1..=44u64 {
            ops.push(start(rid(W1, i), role(W1, i as u32), 0, vec![piece(0, m.id, PieceKind::Impulse)], true));
        }
        assert!(s.submit(batch(W1, 1, 0, 1, ops)).is_ok());
        let mut fb = Vec::new();
        render(&mut s, 4, &mut fb);
        assert_eq!((1..=44u64).filter(|&i| started(&fb, rid(W1, i), 0).is_some()).count(), 44);
        let late = rid(W1, 45);
        assert!(s.submit(batch(W1, 2, 1, 2, vec![SoundOp::Cancel { request: rid(W1, 1), fade_ms: 0.0 }, start(late, role(W1, 45), 1, vec![piece(0, m.id, PieceKind::Impulse)], true)])).is_ok());
        render(&mut s, 8, &mut fb);
        assert_eq!(ends(&fb, late), vec![SilenceReason::GameLimit]);
    }

    /// Research wave 9, g1:116: Halo 2's 384 sound datums are shared by
    /// every sound; the 385th start is refused (`GameLimit`) and nothing is
    /// displaced. (Of the 384 admitted, only 128 mono find a platform
    /// source, [`H2_PLATFORM_SOURCES`]; the rest stop at the bind.)
    #[test]
    fn halo_2_refuses_a_start_when_its_sound_pool_is_full() {
        let m = media("mono", 48_000);
        let mut s = AudioSession::new(SessionConfig { event_log: 8_192, ..SessionConfig::default() }, MediaService::deterministic());
        s.set_world_game(W1, GameId::Halo2);
        let mut ops = vec![register(&m)];
        let n = H2_SOUND_SOURCES as u64 + 1;
        for i in 1..=n {
            ops.push(start(rid(W1, i), role(W1, i as u32), 0, vec![piece(0, m.id, PieceKind::Impulse)], true));
        }
        assert!(s.submit(batch(W1, 1, 0, 1, ops)).is_ok());
        let mut fb = Vec::new();
        render(&mut s, 4, &mut fb);
        assert_eq!(s.log().dropped, 0);
        let refused: Vec<u64> = s
            .log()
            .iter()
            .filter(|e| e.decision == "start not admitted" && e.reason == Some(SilenceReason::GameLimit))
            .filter_map(|e| e.request.map(|r| r.serial))
            .collect();
        assert_eq!(refused, vec![n]);
        let limited = (1..=n).filter(|&i| ends(&fb, rid(W1, i)).contains(&SilenceReason::GameLimit)).count() as u64;
        assert_eq!(limited, n - H2_PLATFORM_SOURCES[0] as u64);
        assert_eq!(AudioRules::of(Some(GameId::Halo2)).physical.sources, Some(384));
        assert_eq!(AudioRules::of(Some(GameId::Halo3)).physical.sources, None);
    }

    /// Halo 2's Miles sources (`0x48EE30`): 128 mono, 100 stereo and 28
    /// quad. One more ready sound of each type than it has sources finds
    /// none in its type's range (`0x42BAE0`) and is stopped with reason 7
    /// (`GameLimit`); the bound ones, and the other types, are untouched.
    #[test]
    fn halo_2_stops_a_sound_with_no_free_source_of_its_type() {
        let mono = media("mono", 48_000);
        let stereo = Arc::new(MediaRef::synthetic("stereo", 48_000, 2, MIX_RATE, 440.0));
        let quad = Arc::new(MediaRef::synthetic("quad", 48_000, 4, MIX_RATE, 440.0));
        let mut s = session();
        s.set_world_game(W1, GameId::Halo2);
        let mut ops = vec![register(&mono), register(&stereo), register(&quad)];
        let mut serial = 0u64;
        let mut last = Vec::new();
        for (m, cap) in [(&mono, H2_PLATFORM_SOURCES[0]), (&stereo, H2_PLATFORM_SOURCES[1]), (&quad, H2_PLATFORM_SOURCES[2])] {
            for _ in 0..=cap {
                serial += 1;
                ops.push(start(rid(W1, serial), role(W1, serial as u32), 0, vec![piece(0, m.id, PieceKind::Impulse)], true));
            }
            last.push(serial);
        }
        assert!(s.submit(batch(W1, 1, 0, 1, ops)).is_ok());
        let mut fb = Vec::new();
        render(&mut s, 4, &mut fb);
        let limited: Vec<u64> = (1..=serial).filter(|&i| ends(&fb, rid(W1, i)) == vec![SilenceReason::GameLimit]).collect();
        assert_eq!(limited, last);
        assert_eq!(last, vec![129, 230, 259]);
        assert_eq!(AudioRules::of(Some(GameId::Halo2)).physical.pools, Some([128, 100, 28, usize::MAX]));
        assert_eq!(PhysicalPolicy::pool_index(6).and_then(|i| H2_PLATFORM_SOURCES.get(i)), Some(&usize::MAX));
    }

    /// voice-onset.md: ODST keeps a ready sound with no free source
    /// eligible: it waits unstarted (no stop, no virtual progress) and
    /// starts from its beginning once a source frees.
    #[test]
    fn odst_retries_a_sound_with_no_free_source() {
        let (ma, mb) = (media("first", 2_000), media("second", 2_000));
        let mut s = AudioSession::new(SessionConfig { max_voices: 1, ..SessionConfig::default() }, MediaService::deterministic());
        s.set_world_game(W1, GameId::Halo3Odst);
        let (a, b) = (rid(W1, 1), rid(W1, 2));
        let ops = vec![
            register(&ma),
            register(&mb),
            start(a, role(W1, 1), 0, vec![piece(0, ma.id, PieceKind::Impulse)], true),
            start(b, role(W1, 2), 0, vec![piece(0, mb.id, PieceKind::Impulse)], true),
        ];
        assert!(s.submit(batch(W1, 1, 0, 1, ops)).is_ok());
        let mut fb = Vec::new();
        // Tick 0 maps to frame 2,048: `a` plays 2,048..4,048.
        render(&mut s, 3, &mut fb);
        assert!(started(&fb, a, 0).is_some());
        assert!(started(&fb, b, 0).is_none(), "held, not virtual");
        assert!(ends(&fb, b).is_empty(), "not stopped");
        render(&mut s, 5, &mut fb);
        let end_a = fb.iter().find_map(|f| match f {
            PlaybackFeedback::Ended { request, frame, .. } if *request == a => Some(*frame),
            _ => None,
        });
        let start_b = started(&fb, b, 0);
        assert!(end_a.is_some() && start_b.is_some_and(|f| Some(f) >= end_a), "{end_a:?} {start_b:?}");
        assert_eq!(ends(&fb, b), vec![SilenceReason::NaturalEnd]);
    }

    /// A `LoadBanks` naming a different bank set retires the loaded graph
    /// (`WwiseRuntime::unload_banks`): a post waits for the replacement
    /// instead of running on the old banks; the replacement's banks are
    /// usable as each registers (a partial graph, h2amp-ready.md #1), and
    /// the complete set runs the rest.
    #[test]
    fn load_banks_retires_the_old_set_and_uses_banks_as_they_register() {
        use crate::wwise::test_graph::event_object;

        let (old, new) = (PathBuf::from("/nonexistent/blam-audio-test/a/sound/pc"), PathBuf::from("/nonexistent/blam-audio-test/b/sound/pc"));
        let mut s = session();
        s.install_wwise_graph(old.clone(), None, graph(&old, None, [event_object(1, &[])], &[]));
        let post = |request: RequestId, event_id: u32| SoundOp::PostEvent { request, role: role(W1, 1), at: TickTime::at(Tick(0)), event_id, event_name: String::new(), voice: VoiceParams { persistent: true, ..VoiceParams::default() }, external: None };
        assert!(s.submit(batch(W1, 1, 0, 1, vec![load_banks(&old), post(rid(W1, 1), 1)])).is_ok());
        let mut fb = Vec::new();
        render(&mut s, 4, &mut fb);
        assert_eq!(ends(&fb, rid(W1, 1)), vec![SilenceReason::EmptyEvent]);
        // The new banks are still being read.
        s.install_banks(new.clone(), None, BankSetState::Loading { partial: None, attempts: 0 });
        assert!(s.submit(batch(W1, 2, 1, 2, vec![load_banks(&new), post(rid(W1, 2), 2), post(rid(W1, 3), 3)])).is_ok());
        render(&mut s, 4, &mut fb);
        {
            let rt = &s.worlds.get(&W1).expect("world").wwise.runtime;
            assert!(rt.graph().is_none(), "the old set left lookups");
            assert_eq!(rt.waiting_posts(), 2);
        }
        assert!(ends(&fb, rid(W1, 2)).is_empty());
        // Event 2's bank registers first: its post runs; event 3's waits.
        let first = graph(&new, None, [event_object(2, &[])], &[]);
        let whole = graph(&new, None, [event_object(2, &[]), event_object(3, &[])], &[]);
        s.install_banks(new.clone(), None, BankSetState::Loading { partial: Some(first), attempts: 0 });
        render(&mut s, 2, &mut fb);
        assert_eq!(ends(&fb, rid(W1, 2)), vec![SilenceReason::EmptyEvent]);
        assert!(ends(&fb, rid(W1, 3)).is_empty(), "an unindexed event waits for its bank");
        assert!(!s.worlds.get(&W1).expect("world").wwise.runtime.banks_complete());
        s.install_wwise_graph(new, None, whole);
        render(&mut s, 2, &mut fb);
        assert_eq!(ends(&fb, rid(W1, 3)), vec![SilenceReason::EmptyEvent]);
        assert!(s.worlds.get(&W1).expect("world").wwise.runtime.banks_complete());
    }

    /// A `LoadBanks` naming a set that has failed retires the loaded graph
    /// too (voices playing on it keep it) and ends new posts with the
    /// failure, never running them on the old banks.
    #[test]
    fn load_banks_to_a_failed_set_does_not_post_on_the_old_one() {
        use crate::wwise::test_graph::event_object;

        let (old, new) = (PathBuf::from("/nonexistent/blam-audio-test/c/sound/pc"), PathBuf::from("/nonexistent/blam-audio-test/d/sound/pc"));
        let mut s = session();
        s.install_wwise_graph(old.clone(), None, graph(&old, None, [event_object(1, &[])], &[]));
        let post = |request: RequestId| SoundOp::PostEvent { request, role: role(W1, 1), at: TickTime::at(Tick(0)), event_id: 1, event_name: String::new(), voice: VoiceParams { persistent: true, ..VoiceParams::default() }, external: None };
        assert!(s.submit(batch(W1, 1, 0, 1, vec![load_banks(&old), post(rid(W1, 1))])).is_ok());
        let mut fb = Vec::new();
        render(&mut s, 4, &mut fb);
        assert_eq!(ends(&fb, rid(W1, 1)), vec![SilenceReason::EmptyEvent]);
        // The new packages do not exist: a library that reads at once fails.
        assert!(s.submit(batch(W1, 2, 1, 2, vec![load_banks(&new), post(rid(W1, 2))])).is_ok());
        render(&mut s, 4, &mut fb);
        assert_eq!(ends(&fb, rid(W1, 2)), vec![SilenceReason::BankUnavailable]);
        assert!(s.worlds.get(&W1).expect("world").wwise.runtime.graph().is_none());
    }

    /// The session hands the runtime a Wwise voice's length once its clip
    /// is decoded (`WwiseRuntime::voice_duration`): a continuous sequence
    /// in an amplitude crossfade (1 s interval) of two 2 s children starts
    /// the second at the first's onset + 2 s − 1 s, overlapping it, not at
    /// its end (wwise-runtime.md §2, `0x1414112D0`).
    #[test]
    fn a_crossfade_child_continues_from_the_reported_duration() {
        use blam_tags::audio::wwise::hirc_records::{HircObject, PlayMode, TransitionMode};

        use crate::wwise::test_graph::{event_object, play, random_container, sound_object};

        let packages = PathBuf::from("/nonexistent/blam-audio-test/e/sound/pc");
        let mut c = random_container(400, 0, &[101, 102]);
        c.continuous = true;
        c.mode = PlayMode::Sequence;
        c.transition_mode = TransitionMode::CrossFadeAmplitude;
        c.transition_time_ms = 1000.0;
        c.loop_count = 1;
        let objects = [HircObject::RandomSequence(c), sound_object(101, 1, 400, &[]), sound_object(102, 2, 400, &[]), play(10, 400, 0, 0), event_object(1, &[10])];
        let mut s = session();
        s.install_wwise_graph(packages.clone(), None, graph(&packages, None, objects, &[1, 2]));
        // The children's recordings, 2 s each.
        let mut ops: Vec<SoundOp> = [1, 2].map(|file| register(&streamed_tone(&packages, None, file, 96_000))).into();
        ops.push(load_banks(&packages));
        ops.push(SoundOp::PostEvent { request: rid(W1, 1), role: role(W1, 1), at: TickTime::at(Tick(0)), event_id: 1, event_name: String::new(), voice: VoiceParams { persistent: true, ..VoiceParams::default() }, external: None });
        assert!(s.submit(batch(W1, 1, 0, 1, ops)).is_ok());
        let nodes = |s: &AudioSession| s.wwise_reports(W1).iter().flat_map(|r| r.voices.iter().map(|v| v.1)).collect::<Vec<u32>>();
        let mut fb = Vec::new();
        // The first child starts within the first blocks; run to ~0.75 s
        // after it: the second has not started yet.
        render(&mut s, (2 * BLOCK_FRAMES + 36_000) / BLOCK_FRAMES, &mut fb);
        let onset = s.wwise_reports(W1).first().map(|r| r.frame).expect("posted");
        assert_eq!(nodes(&s), vec![101]);
        // Past onset + 1 s (+ latency) but well before the first's end at
        // onset + 2 s: the crossfaded successor is playing.
        while s.frame() < onset + 2 * BLOCK_FRAMES as u64 + 48_000 + 8 * BLOCK_FRAMES as u64 {
            render(&mut s, 1, &mut fb);
        }
        assert!(s.frame() < onset + 96_000);
        assert_eq!(nodes(&s), vec![101, 102], "the second child overlaps the first");
    }

    fn admitted(fb: &[PlaybackFeedback], request: RequestId) -> bool {
        fb.iter().any(|f| matches!(f, PlaybackFeedback::Admitted { request: r, .. } if *r == request))
    }

    fn unplayed(fb: &[PlaybackFeedback], request: RequestId) -> bool {
        fb.iter().any(|f| matches!(f, PlaybackFeedback::Unplayed { request: r, .. } if *r == request))
    }

    /// FIXES #4: a start still waiting for its frame (a travel or effect
    /// delay) is dropped by a `Cancel`: one `Ended(Cancelled)`, its pieces
    /// `Unplayed`, never admitted.
    #[test]
    fn a_cancel_drops_a_start_that_has_not_begun() {
        let m = media("one", 1000);
        let mut s = session();
        let a = rid(W1, 1);
        assert!(s.submit(batch(W1, 1, 0, 1, vec![register(&m), start(a, role(W1, 1), 30, vec![piece(0, m.id, PieceKind::Impulse)], false)])).is_ok());
        assert!(s.submit(batch(W1, 2, 1, 2, vec![SoundOp::Cancel { request: a, fade_ms: 0.0 }])).is_ok());
        let mut fb = Vec::new();
        render(&mut s, 40, &mut fb);
        assert_eq!(ends(&fb, a), vec![SilenceReason::Cancelled]);
        assert!(!admitted(&fb, a));
        assert!(unplayed(&fb, a));
        assert!(started(&fb, a, 0).is_none());
    }

    /// FIXES #4: a deleted owner's delayed one-shots never play; another
    /// owner's do.
    #[test]
    fn stop_owner_drops_the_owners_scheduled_starts() {
        let m = media("one", 1000);
        let mut s = session();
        let (a, b) = (rid(W1, 1), rid(W1, 2));
        let ops = vec![register(&m), start(a, role(W1, 7), 30, vec![piece(0, m.id, PieceKind::Impulse)], false), start(b, role(W1, 8), 30, vec![piece(0, m.id, PieceKind::Impulse)], false)];
        assert!(s.submit(batch(W1, 1, 0, 1, ops)).is_ok());
        assert!(s.submit(batch(W1, 2, 1, 2, vec![SoundOp::StopOwner { owner: owner(W1, 7), fade_ms: 0.0 }])).is_ok());
        let mut fb = Vec::new();
        render(&mut s, 40, &mut fb);
        assert_eq!(ends(&fb, a), vec![SilenceReason::Cancelled]);
        assert!(started(&fb, a, 0).is_none());
        assert!(started(&fb, b, 0).is_some());
        assert_eq!(ends(&fb, b), vec![SilenceReason::NaturalEnd]);
    }

    /// A seek replaces the timeline: an old one-shot not yet begun is
    /// dropped; a persistent start still begins.
    #[test]
    fn a_seek_drops_scheduled_one_shots() {
        let m = media("one", 1000);
        let mut s = session();
        let (a, b) = (rid(W1, 1), rid(W1, 2));
        let ops = vec![register(&m), start(a, role(W1, 1), 30, vec![piece(0, m.id, PieceKind::Impulse)], false), start(b, role(W1, 2), 30, vec![piece(0, m.id, PieceKind::Loop)], true)];
        assert!(s.submit(batch(W1, 1, 0, 1, ops)).is_ok());
        let mut seek = batch(W1, 2, 0, 1, Vec::new());
        seek.discontinuity = Some(Discontinuity::Seek);
        assert!(s.submit(seek).is_ok());
        let mut fb = Vec::new();
        render(&mut s, 40, &mut fb);
        assert_eq!(ends(&fb, a), vec![SilenceReason::Cancelled]);
        assert!(started(&fb, a, 0).is_none());
        assert!(started(&fb, b, 0).is_some());
    }

    /// FIXES #14: a pending one-shot's age counts from its scheduled frame.
    /// Its start was 10 ticks (124 ms) late when admitted, so it expires
    /// about 126 ms later, not 250 ms after admission.
    #[test]
    fn pending_one_shot_lateness_counts_from_its_scheduled_frame() {
        let m = media("one", 1000);
        let mut s = session();
        s.media_mut().register(planned(&m));
        s.media_mut().hold_pending(m.id);
        let a = rid(W1, 1);
        assert!(s.submit(batch(W1, 1, 10, 11, vec![start(a, role(W1, 1), 0, vec![piece(0, m.id, PieceKind::Impulse)], false)])).is_ok());
        let mut fb = Vec::new();
        render(&mut s, 20, &mut fb);
        assert!(admitted(&fb, a));
        assert_eq!(ends(&fb, a), vec![SilenceReason::Expired]);
        let at = fb.iter().find_map(|f| match f {
            PlaybackFeedback::Ended { request, frame, .. } if *request == a => Some(*frame),
            _ => None,
        });
        // Scheduled at frame −5,952; 250 ms later is frame 6,048: the first
        // service past it runs at 6,144 (block 6). Counted from admission
        // (frame 0) it would have waited until 12,288.
        assert_eq!(at, Some(6 * BLOCK_FRAMES as u64));
    }

    /// `max_lateness_ms = INFINITY` waits for its media however long.
    #[test]
    fn an_unbounded_one_shot_waits_for_its_media() {
        let m = media("one", 1000);
        let mut s = session();
        s.media_mut().register(planned(&m));
        s.media_mut().hold_pending(m.id);
        let a = rid(W1, 1);
        let mut op = start(a, role(W1, 1), 0, vec![piece(0, m.id, PieceKind::Impulse)], false);
        if let SoundOp::Start { voice, .. } = &mut op {
            voice.max_lateness_ms = f32::INFINITY;
        }
        assert!(s.submit(batch(W1, 1, 0, 1, vec![op])).is_ok());
        let mut fb = Vec::new();
        render(&mut s, 200, &mut fb);
        assert!(ends(&fb, a).is_empty());
        s.media_mut().release_hold(m.id);
        render(&mut s, 4, &mut fb);
        assert!(started(&fb, a, 0).is_some());
    }

    /// Spec §7.2: an admitted stream whose media makes no progress for 2 s
    /// ends `TimedOut`.
    #[test]
    fn a_stalled_stream_times_out() {
        let m = media("loop", 1000);
        let mut s = session();
        s.media_mut().register(planned(&m));
        s.media_mut().hold_pending(m.id);
        let a = rid(W1, 1);
        assert!(s.submit(batch(W1, 1, 0, 1, vec![start(a, role(W1, 1), 0, vec![piece(0, m.id, PieceKind::Loop)], true)])).is_ok());
        let mut fb = Vec::new();
        render(&mut s, 80, &mut fb);
        assert!(ends(&fb, a).is_empty());
        render(&mut s, 30, &mut fb);
        assert_eq!(ends(&fb, a), vec![SilenceReason::TimedOut]);
    }

    #[test]
    fn completed_media_is_not_expired_before_the_next_render() {
        let m = media("late", 1000);
        let a = rid(W1, 1);
        for (persistent, kind) in [(false, PieceKind::Impulse), (true, PieceKind::Loop)] {
            let mut s = session();
            s.media_mut().register(planned(&m));
            s.media_mut().hold_pending(m.id);
            s.submit(batch(W1, 1, 0, 1, vec![start(a, role(W1, 1), 0, vec![piece(0, m.id, kind)], persistent)])).unwrap();
            s.service(0);
            // Advance beyond the one-shot frame budget without servicing it.
            s.render_into(&mut vec![0.0; 16 * BLOCK_FRAMES * MIX_CHANNELS]);
            assert_eq!(s.worlds[&W1].requests[&a.serial].pending_media, Some(m.id));

            s.media_mut().release_hold(m.id);
            assert!(matches!(s.media_mut().request(m.id, 0), MediaState::Ready(_)));
            s.service(2001);
            let mut fb = Vec::new();
            s.drain_feedback(&mut fb);
            assert!(ends(&fb, a).is_empty());
            render(&mut s, 1, &mut fb);
            assert!(started(&fb, a, 0).is_some());
        }
    }

    #[test]
    fn replacing_a_pending_head_restarts_its_stall_budget() {
        let m = media("loop", 1000);
        let mut s = session();
        s.media_mut().register(planned(&m));
        s.media_mut().hold_pending(m.id);
        let a = rid(W1, 1);
        s.submit(batch(W1, 1, 0, 1, vec![start(a, role(W1, 1), 0, vec![piece(0, m.id, PieceKind::Loop)], true)])).unwrap();
        s.service(0);
        s.render_into(&mut vec![0.0; 3 * BLOCK_FRAMES * MIX_CHANNELS]);
        assert_eq!(s.worlds[&W1].requests[&a.serial].pending_since, Some(0));

        let op = SoundOp::Queue { request: a, generation: QueueGeneration(0), mode: QueueMode::AfterCurrent, pieces: vec![piece(1, m.id, PieceKind::Loop)] };
        s.worlds.get_mut(&W1).unwrap().schedule(s.frame as i64, s.order + 1, op);
        s.service(2001);
        let mut fb = Vec::new();
        render(&mut s, 1, &mut fb);
        s.service(4001);
        s.drain_feedback(&mut fb);
        assert!(ends(&fb, a).is_empty());
        s.service(4002);
        s.drain_feedback(&mut fb);
        assert_eq!(ends(&fb, a), vec![SilenceReason::TimedOut]);
    }

    #[test]
    fn completed_wwise_media_is_not_timed_out_before_the_next_render() {
        let body = media("body", 1000);
        let outro = media("outro", 48_000);
        let mut s = session();
        s.media_mut().hold_pending(body.id);
        s.media_mut().hold_pending(outro.id);
        wwise_outs(&mut s, vec![WwiseOutput::Start(wwise_start(1, &body, Some(&outro), LoopCount::Plays(2)))]);
        s.service(0);

        // The first wait is for the body before any lap can be queued.
        s.media_mut().release_hold(body.id);
        assert!(matches!(s.media_mut().request(body.id, 0), MediaState::Ready(_)));
        s.service(2001);
        s.render_into(&mut vec![0.0; BLOCK_FRAMES * MIX_CHANNELS]);
        assert_eq!(s.worlds[&W1].wwise.voices[&1].request.pending_media, Some(outro.id));

        // The second wait is for the outro at the head of the queue.
        s.media_mut().release_hold(outro.id);
        assert!(matches!(s.media_mut().request(outro.id, 2001), MediaState::Ready(_)));
        s.service(4002);
        s.render_into(&mut vec![0.0; BLOCK_FRAMES * MIX_CHANNELS]);
        assert!(wwise_position(&s, 1).is_some_and(|(media, _)| media == outro.id));
    }

    /// FIXES #13: consecutive pieces of a 44.1 kHz recording continue the
    /// resampler's fractional phase: two 1,000-frame pieces take
    /// `ceil(2000 / 0.91875)` = 2,177 output frames, not 2 × 1,089.
    #[test]
    fn a_seam_carries_its_fractional_phase() {
        let m = Arc::new(MediaRef::synthetic("loop44", 1000, 1, 44_100, 440.0));
        let mut s = session();
        let a = rid(W1, 1);
        let ops = vec![register(&m), start(a, role(W1, 1), 0, vec![piece(0, m.id, PieceKind::Loop), piece(1, m.id, PieceKind::Loop)], true)];
        assert!(s.submit(batch(W1, 1, 0, 1, ops)).is_ok());
        let mut fb = Vec::new();
        render(&mut s, 6, &mut fb);
        let first = started(&fb, a, 0).unwrap_or(0);
        assert_eq!(consumed(&fb, a, 0), Some(first + 1088));
        assert_eq!(started(&fb, a, 1), Some(first + 1089));
        assert_eq!(consumed(&fb, a, 1), Some(first + 2176));
    }

    #[test]
    fn queue_window_advances_through_appends_without_changing_sample_boundaries() {
        let clips: Vec<_> = (0..24).map(|i| media("chain", 800 + i)).collect();
        let pieces: Vec<_> = clips.iter().enumerate().map(|(i, m)| {
            piece(i as u32, m.id, if i + 1 == clips.len() { PieceKind::Out } else { PieceKind::Loop })
        }).collect();
        let id = rid(W1, 1);
        let mut ops: Vec<_> = clips.iter().map(register).collect();
        ops.push(start(id, role(W1, 1), 0, pieces[..4].to_vec(), true));
        ops.push(SoundOp::Queue { request: id, generation: QueueGeneration(0), mode: QueueMode::Append, pieces: pieces[4..].to_vec() });
        let mut s = session();
        s.submit(batch(W1, 1, 0, 1, ops)).unwrap();
        let mut fb = Vec::new();
        render(&mut s, 3, &mut fb);
        assert!(s.media().stats().ready <= Request::READ_AHEAD + 2);
        render(&mut s, 24, &mut fb);
        let mut next = 2048;
        for seq in 0..24 {
            assert_eq!(started(&fb, id, seq), Some(next));
            next += 800 + u64::from(seq);
            assert_eq!(consumed(&fb, id, seq), Some(next - 1));
        }
        assert_eq!(ends(&fb, id), [SilenceReason::NaturalEnd]);
        assert_eq!(s.media().stats().pinned, 0);
    }

    /// Compare the former eager schedule with the bounded window. Both use
    /// the same synchronous test decoder; the production mixer uses workers.
    #[test]
    #[ignore = "release audio lifecycle measurement"]
    fn benchmark_cancelled_music_queue() {
        use std::time::Instant;
        let clips: Vec<_> = (0..96).map(|i| media("long queue", 96_000 + i)).collect();
        let pieces: Vec<_> = clips.iter().enumerate().map(|(n, m)| piece(n as u32, m.id, PieceKind::Loop)).collect();
        let mut reference = None;
        for eager in [true, false] {
            let mut s = session();
            let mut ops: Vec<_> = clips.iter().map(register).collect();
            if eager {
                ops.extend(clips.iter().map(|m| SoundOp::Prefetch { media: m.id }));
            }
            for i in 1..=2 {
                ops.push(start(rid(W1, i), role(W1, i as u32), 0, pieces.clone(), true));
            }
            let began = Instant::now();
            s.submit(batch(W1, 1, 0, 1, ops)).unwrap();
            let mut output = vec![0.0; BLOCK_FRAMES * MIX_CHANNELS * 8];
            s.service(0);
            s.render_into(&mut output);
            let elapsed = began.elapsed();
            let library = s.media().library().clone();
            let stats = library.stats();
            assert_eq!(stats.decodes, if eager { 96 } else { 4 });
            assert!(output.iter().any(|sample| *sample != 0.0));
            if let Some(original) = reference.take() {
                assert_eq!(output, original);
            } else {
                reference = Some(output);
            }
            s.retire_world(W1, 0.0);
            let released = library.release_inactive();
            assert_eq!(released, stats.cached_bytes);
            assert_eq!(library.stats().cached_bytes, 0);
            eprintln!("queue eager={eager} owners=2 pieces=96 decodes={} bytes={} released={released} elapsed={elapsed:?}",
                stats.decodes, stats.cached_bytes);
        }
    }

    #[test]
    fn a_playing_successor_does_not_pin_the_retired_clips_pcm() {
        use crate::media::{ClipState, LibraryConfig};

        let budget = 18_000; // Exactly the two queued mono PCM clips.
        let library = MediaLibrary::new(LibraryConfig { workers: 0, budget });
        let mut s = AudioSession::new(SessionConfig::default(), MediaService::new(library.clone()));
        let first = media("first", 1000);
        let second = media("second", 8000);
        let a = rid(W1, 1);
        let ops = vec![
            register(&first),
            register(&second),
            start(a, role(W1, 1), 0, vec![piece(0, first.id, PieceKind::Loop), piece(1, second.id, PieceKind::Loop)], true),
        ];
        s.submit(batch(W1, 1, 0, 1, ops)).unwrap();
        let mut fb = Vec::new();
        render(&mut s, 4, &mut fb);
        let end = consumed(&fb, a, 0).unwrap();
        assert_eq!(started(&fb, a, 1), Some(end + 1));
        assert_eq!(consumed(&fb, a, 1), None);

        // A second owner still keeps the first recording alive under pressure.
        let ClipState::Ready(other_owner) = library.clip(&planned(&first), None) else { panic!("first clip is missing") };
        let pcm = Arc::downgrade(&other_owner.samples);
        assert!(matches!(library.clip(&planned(&media("pressure", 500)), None), ClipState::Ready(_)));
        assert!(matches!(s.media().state(first.id), MediaState::Ready(_)));

        drop(other_owner);
        assert!(matches!(library.clip(&planned(&media("more pressure", 700)), None), ClipState::Ready(_)));
        assert!(pcm.upgrade().is_none());
        assert!(matches!(s.media().state(second.id), MediaState::Ready(_)));
        assert!(library.stats().cached_bytes <= budget);
    }

    #[test]
    fn appending_behind_a_ready_head_keeps_the_saved_seam() {
        let m = Arc::new(MediaRef::synthetic("append44", 1000, 1, 44_100, 440.0));
        let a = rid(W1, 1);
        let first = 2048;
        let seam = first + 1089;
        for mode in [QueueMode::Append, QueueMode::AfterCurrent] {
            let mut s = session();
            let ops = vec![
                register(&m),
                start(a, role(W1, 1), 0, vec![piece(0, m.id, PieceKind::Loop), piece(1, m.id, PieceKind::Loop)], true),
            ];
            s.submit(batch(W1, 1, 0, 1, ops)).unwrap();
            s.service(0);
            s.render_into(&mut vec![0.0; seam * MIX_CHANNELS]);
            assert_eq!(s.worlds[&W1].requests[&a.serial].carry.as_ref().unwrap().seq, 1);

            let op = SoundOp::Queue { request: a, generation: QueueGeneration(0), mode, pieces: vec![piece(2, m.id, PieceKind::Loop)] };
            let order = s.order + 1;
            s.worlds.get_mut(&W1).unwrap().schedule(seam as i64, order, op);
            let mut fb = Vec::new();
            render(&mut s, 2, &mut fb);
            if mode == QueueMode::Append {
                assert_eq!(started(&fb, a, 1), Some(seam as u64));
                assert_eq!(consumed(&fb, a, 1), Some(first as u64 + 2176));
            } else {
                assert_eq!(started(&fb, a, 1), None);
                assert_eq!(started(&fb, a, 2), Some(seam as u64));
                assert_eq!(consumed(&fb, a, 2), Some(seam as u64 + 1088));
            }
        }
    }

    /// Reach's fades end at `T + D + 1`: a 100 ms release lasts 4,848
    /// frames.
    #[test]
    fn a_reach_release_ends_a_millisecond_after_its_fade() {
        let m = media("loop", 48_000);
        let mut s = session();
        let a = rid(W1, 1);
        let mut op = start(a, role(W1, 1), 0, vec![piece(0, m.id, PieceKind::Loop)], true);
        if let SoundOp::Start { voice, .. } = &mut op {
            voice.fade_curve = FadeCurve::ReachSqrt;
        }
        assert!(s.submit(batch(W1, 1, 0, 1, vec![register(&m), op])).is_ok());
        assert!(s.submit(batch(W1, 2, 1, 4, vec![SoundOp::Release { request: a, at: TickTime::at(Tick(3)), fade_ms: 100.0 }])).is_ok());
        let mut fb = Vec::new();
        render(&mut s, 12, &mut fb);
        assert_eq!(ends(&fb, a), vec![SilenceReason::Cancelled]);
        // Tick 3 is frame 2,048 + 2,400.
        assert_eq!(consumed(&fb, a, 0), Some(4448 + 4848 - 1));
    }

    /// A changed bank retries terminal misses: what failed to come from its
    /// folder is forgotten and read again.
    #[test]
    fn a_changed_bank_forgets_terminal_misses() {
        let mut m = MediaRef::synthetic("fmod", 1, 1, 48_000, 0.0);
        m.source = MediaSource::Fmod { tags_root: Arc::from(Path::new("/nonexistent/blam-audio-test/tags")), subsound_id: Some(1), key: Arc::from("x"), language: None, allow_name_fallback: false, audition: false };
        let m = Arc::new(m);
        let mut s = session();
        let a = rid(W1, 1);
        assert!(s.submit(batch(W1, 1, 0, 1, vec![register(&m), start(a, role(W1, 1), 0, vec![piece(0, m.id, PieceKind::Loop)], true)])).is_ok());
        let mut fb = Vec::new();
        render(&mut s, 4, &mut fb);
        assert_eq!(ends(&fb, a), vec![SilenceReason::BankUnavailable]);
        assert!(matches!(s.media().state(m.id), MediaState::Failed { .. }));
        // Another kit's bank is none of its business.
        s.banks_changed(&[PathBuf::from("/nonexistent/another/fmod/pc/sfx.fsb")]);
        assert!(matches!(s.media().state(m.id), MediaState::Failed { .. }));
        let bank = [PathBuf::from("/nonexistent/blam-audio-test/fmod/pc/sfx.fsb")];
        s.media().library().files_changed(&bank);
        s.banks_changed(&bank);
        assert!(!matches!(s.media().state(m.id), MediaState::Failed { .. } | MediaState::Unknown));
    }

    /// Give the voice `request` plays a recording made from `bank`.
    fn play_from_bank(s: &mut AudioSession, request: RequestId, bank: &str) {
        let r = s.worlds.get_mut(&W1).and_then(|w| w.requests.get_mut(&request.serial)).expect("a live request");
        let playing = r.current.take().expect("a voice");
        let mut clip = Clip::clone(playing.clip());
        clip.bank = Some(Arc::from(Path::new(bank)));
        r.current = Some(Voice::with_curve(&piece(playing.seq, playing.media, playing.kind), playing.generation, Arc::new(clip), r.params.fade_curve));
    }

    /// One changed bank ends what plays from it and nothing else: a loop
    /// goes on with the next piece of its queue, a one-shot is over. The
    /// `.info` beside a bank is part of it, and letter case does not count.
    #[test]
    fn a_changed_bank_ends_only_the_voices_from_it() {
        const SFX: &str = "/kit/fmod/pc/sfx.fsb";
        for changed in ["/kit/fmod/pc/sfx.fsb", "/Kit/FMOD/pc/sfx.fsb.info"] {
            let m = media("tone", 48_000);
            let mut s = session();
            let (looping, one_shot, other) = (rid(W1, 1), rid(W1, 2), rid(W1, 3));
            let body = || vec![piece(0, m.id, PieceKind::Loop), piece(1, m.id, PieceKind::Loop)];
            let ops = vec![
                register(&m),
                start(looping, role(W1, 1), 0, body(), true),
                start(one_shot, role(W1, 2), 0, vec![piece(0, m.id, PieceKind::Impulse)], false),
                start(other, role(W1, 3), 0, body(), true),
            ];
            assert!(s.submit(batch(W1, 1, 0, 1, ops)).is_ok());
            let mut fb = Vec::new();
            render(&mut s, 3, &mut fb);
            play_from_bank(&mut s, looping, SFX);
            play_from_bank(&mut s, one_shot, SFX);
            play_from_bank(&mut s, other, "/kit/fmod/pc/english.fsb");
            render(&mut s, 1, &mut fb);
            let cut = s.frame();
            s.banks_changed(&[PathBuf::from(changed)]);
            render(&mut s, 1, &mut fb);
            assert_eq!(consumed(&fb, looping, 0), Some(cut - 1), "{changed}");
            assert_eq!(started(&fb, looping, 1), Some(cut), "{changed}");
            assert!(ends(&fb, looping).is_empty());
            assert_eq!(ends(&fb, one_shot), [SilenceReason::Cancelled]);
            assert_eq!(consumed(&fb, other, 0), None, "{changed}: it plays from another bank");
            assert!(ends(&fb, other).is_empty());
            // Nothing named: any bank may have changed.
            s.banks_changed(&[]);
            render(&mut s, 1, &mut fb);
            assert!(consumed(&fb, other, 0).is_some());
        }
    }

    /// The packages of a folder are one library: a changed one ends the
    /// posts in flight, so the world posts its loops again, and what is
    /// posted after it runs on what the folder holds now (here nothing).
    #[test]
    fn a_changed_package_ends_its_posts_and_reads_the_banks_again() {
        use crate::wwise::test_graph::{event_object, play, sound_object};

        let packages = PathBuf::from("/nonexistent/blam-audio-test/changed/sound/pc");
        let objects = [sound_object(100, 5, 0, &[]), play(50, 100, 0, 0), event_object(1, &[50])];
        let mut s = session();
        let mut set = BankSet::new(all_banks(&packages, None));
        set.become_state(BankSetState::Ready(graph(&packages, None, objects, &[5])), &mut s.bank_versions);
        s.bank_sets.push(set);
        let post = |request: RequestId, tick: u64| SoundOp::PostEvent { request, role: role(W1, 1), at: TickTime::at(Tick(tick)), event_id: 1, event_name: String::new(), voice: VoiceParams { persistent: true, ..VoiceParams::default() }, external: None };
        let (before, after) = (rid(W1, 1), rid(W1, 2));
        let ops = vec![register(&streamed_tone(&packages, None, 5, 480_000)), load_banks(&packages), post(before, 0)];
        assert!(s.submit(batch(W1, 1, 0, 1, ops)).is_ok());
        let mut fb = Vec::new();
        render(&mut s, 4, &mut fb);
        s.banks_changed(&[PathBuf::from("/nonexistent/blam-audio-test/other/sound/pc/sfxbank.pck")]);
        render(&mut s, 1, &mut fb);
        assert!(ends(&fb, before).is_empty(), "another folder's package");
        s.banks_changed(&[packages.join("english").join("sfxbank.pck")]);
        assert!(s.submit(batch(W1, 2, 1, 2, vec![post(after, 1)])).is_ok());
        render(&mut s, 4, &mut fb);
        assert_eq!(ends(&fb, before), [SilenceReason::Cancelled]);
        assert_eq!(ends(&fb, after), [SilenceReason::BankUnavailable]);
    }

    /// A retired world leaves nothing behind: its recordings, except those
    /// another world of the session registered too, and its banks.
    #[test]
    fn a_retired_world_takes_its_recordings_and_banks_with_it() {
        const W2: WorldId = WorldId { slot: 2, generation: 0 };
        let packages = PathBuf::from("/nonexistent/blam-audio-test/retired/sound/pc");
        let (shared, own) = (media("shared", 48_000), media("own", 48_000));
        let mut s = session();
        let ops = vec![register(&shared), register(&own), load_banks(&packages), start(rid(W1, 1), role(W1, 1), 0, vec![piece(0, own.id, PieceKind::Loop)], true)];
        assert!(s.submit(batch(W1, 1, 0, 1, ops)).is_ok());
        assert!(s.submit(batch(W2, 1, 0, 1, vec![register(&shared)])).is_ok());
        let mut fb = Vec::new();
        render(&mut s, 4, &mut fb);
        assert_eq!(s.bank_sets.len(), 1);
        s.retire_world(W1, 0.0);
        assert!(matches!(s.media().state(own.id), MediaState::Unknown));
        assert!(!matches!(s.media().state(shared.id), MediaState::Unknown));
        assert!(s.bank_sets.is_empty());
        assert_eq!(s.worlds(), [W2]);
    }

    /// Without an output device no block is rendered and no fade moves: the
    /// world ends all the same.
    #[test]
    fn a_retired_world_ends_while_nothing_is_rendered() {
        let m = media("loop", 48_000);
        let mut s = session();
        let a = rid(W1, 1);
        assert!(s.submit(batch(W1, 1, 0, 1, vec![register(&m), start(a, role(W1, 1), 0, vec![piece(0, m.id, PieceKind::Loop)], true)])).is_ok());
        let mut fb = Vec::new();
        render(&mut s, 4, &mut fb);
        let now = s.now_ms;
        s.retire_world(W1, 120.0);
        s.service(now + RETIRE_IDLE_MS);
        assert_eq!(s.worlds(), [W1], "a device may still be taking the audio");
        s.service(now + RETIRE_IDLE_MS + 1);
        assert!(s.worlds().is_empty());
        s.drain_feedback(&mut fb);
        assert_eq!(ends(&fb, a), [SilenceReason::Retired]);
        assert_eq!(s.media().stats().pinned, 0);
    }

    fn sync_start(request: RequestId, role: RoleId, pieces: Vec<Piece>, group: u32) -> SoundOp {
        SoundOp::Start { request, role, at: TickTime::at(Tick(0)), voice: VoiceParams { persistent: true, sync_group: Some(group), ..VoiceParams::default() }, generation: QueueGeneration(0), pieces }
    }

    /// sync-pcm.md, reach-timing.md: synchronized tracks share one output
    /// origin; neither outputs before both are ready.
    #[test]
    fn synchronized_tracks_start_on_one_frame() {
        let (ma, mb) = (media("track a", 48_000), media("track b", 48_000));
        let mut s = session();
        s.media_mut().register(planned(&ma));
        s.media_mut().register(planned(&mb));
        s.media_mut().hold_pending(mb.id);
        let (a, b) = (rid(W1, 1), rid(W1, 2));
        let ops = vec![sync_start(a, role(W1, 1), vec![piece(0, ma.id, PieceKind::Loop)], 7), sync_start(b, role(W1, 1), vec![piece(0, mb.id, PieceKind::Loop)], 7)];
        assert!(s.submit(batch(W1, 1, 0, 1, ops)).is_ok());
        let mut fb = Vec::new();
        render(&mut s, 6, &mut fb);
        assert!(started(&fb, a, 0).is_none(), "a ready track waits for its partner");
        assert!(fb.iter().any(|f| matches!(f, PlaybackFeedback::Pending { request, .. } if *request == b)));
        s.media_mut().release_hold(mb.id);
        render(&mut s, 2, &mut fb);
        let (sa, sb) = (started(&fb, a, 0), started(&fb, b, 0));
        assert!(sa.is_some());
        assert_eq!(sa, sb);
    }

    /// A cancelled partner is discharged: the other track starts alone.
    #[test]
    fn a_cancelled_partner_leaves_the_group() {
        let (ma, mb) = (media("track a", 48_000), media("track b", 48_000));
        let mut s = session();
        s.media_mut().register(planned(&ma));
        s.media_mut().register(planned(&mb));
        s.media_mut().hold_pending(mb.id);
        let (a, b) = (rid(W1, 1), rid(W1, 2));
        let ops = vec![sync_start(a, role(W1, 1), vec![piece(0, ma.id, PieceKind::Loop)], 7), sync_start(b, role(W1, 1), vec![piece(0, mb.id, PieceKind::Loop)], 7)];
        assert!(s.submit(batch(W1, 1, 0, 1, ops)).is_ok());
        let mut fb = Vec::new();
        render(&mut s, 4, &mut fb);
        assert!(started(&fb, a, 0).is_none());
        assert!(s.submit(batch(W1, 2, 1, 2, vec![SoundOp::Cancel { request: b, fade_ms: 0.0 }])).is_ok());
        render(&mut s, 4, &mut fb);
        assert_eq!(ends(&fb, b), vec![SilenceReason::Cancelled]);
        assert!(started(&fb, a, 0).is_some());
    }

    /// audio-clock.md: Halo CE takes starts in at its 33 ms scans, counted
    /// from the anchor (never at the anchor itself).
    #[test]
    fn halo_ce_starts_land_on_its_scans() {
        assert_eq!(CE_SCAN_FRAMES, 1584);
        assert_eq!(ce_scan_frame(0, 0), 1584);
        assert_eq!(ce_scan_frame(0, 16 * 48), 1584);
        assert_eq!(ce_scan_frame(0, 1584), 1584);
        assert_eq!(ce_scan_frame(0, 34 * 48), 3168);
        let m = media("one", 1000);
        let mut s = session();
        s.set_world_game(W1, GameId::HaloCe);
        let (a, b) = (rid(W1, 1), rid(W1, 2));
        let ops = vec![register(&m), start(a, role(W1, 1), 0, vec![piece(0, m.id, PieceKind::Impulse)], false), start(b, role(W1, 2), 2, vec![piece(0, m.id, PieceKind::Impulse)], false)];
        assert!(s.submit(batch(W1, 1, 0, 3, ops)).is_ok());
        let mut fb = Vec::new();
        render(&mut s, 8, &mut fb);
        // Anchor 2,048; tick 0 → the first scan, 2,048 + 1,584; tick 2
        // (frame 3,648) → the second, 2,048 + 3,168.
        assert_eq!(started(&fb, a, 0), Some(2048 + 1584));
        assert_eq!(started(&fb, b, 0), Some(2048 + 3168));
        // Another title starts on its tick.
        let mut s = session();
        let ops = vec![register(&m), start(a, role(W1, 1), 0, vec![piece(0, m.id, PieceKind::Impulse)], false)];
        assert!(s.submit(batch(W1, 1, 0, 1, ops)).is_ok());
        let mut fb = Vec::new();
        render(&mut s, 4, &mut fb);
        assert_eq!(started(&fb, a, 0), Some(2048));
    }

    #[test]
    fn halo_ce_pitch_crossfade_captures_the_previous_level_on_the_incoming_scan() {
        let mut s = session();
        s.set_world_game(W1, GameId::HaloCe);
        let (a, b) = (rid(W1, 1), rid(W1, 2));
        let recording = media("engine", 96_000);
        let mut entering = piece(0, recording.id, PieceKind::Loop);
        entering.fade_in_ms = 1000.0;
        let ops = vec![
            register(&recording),
            start(a, role(W1, 1), 0, vec![entering], true),
            start(b, role(W1, 1), 15, vec![piece(0, recording.id, PieceKind::Loop)], true),
            SoundOp::CrossfadeHaloCePitch { request: b, outgoing: a },
        ];
        s.submit(batch(W1, 1, 0, 16, ops)).unwrap();
        let mut fb = Vec::new();
        render(&mut s, 20, &mut fb);
        let first = started(&fb, a, 0).unwrap();
        let switch = started(&fb, b, 0).unwrap();
        let captured = (switch - first) as f32 / MIX_RATE as f32;
        let span = u64::from(MIX_RATE) / 2;
        let t = (s.frame() - switch) as f32 / span as f32;
        assert!(t > 0.0 && t < 1.0);
        let gain = |id: RequestId| s.worlds[&W1].requests[&id.serial].current.as_ref().unwrap().envelope();
        assert!((gain(a) - captured * (1.0 - t).powf(0.4)).abs() < 1e-5);
        assert!((gain(b) - t.powf(0.4)).abs() < 1e-5);
        render(&mut s, 24, &mut fb);
        assert!(fb.iter().any(|event| matches!(event, PlaybackFeedback::Ended { request, frame, .. } if *request == a && *frame == switch + span)));
        assert!(ends(&fb, b).is_empty());
    }

    #[test]
    fn halo_ce_controls_follow_their_pending_scanned_start() {
        let m = media("intro", 1000);
        let mut s = session();
        s.set_world_game(W1, GameId::HaloCe);
        let (intro, cancelled) = (rid(W1, 1), rid(W1, 2));
        let first = vec![
            register(&m),
            start(intro, role(W1, 1), 0, vec![piece(0, m.id, PieceKind::In)], true),
            SoundOp::SetGain { request: intro, gain_db: -6.0, ramp_ms: 0.0, curve: None },
            SoundOp::Release { request: intro, at: TickTime::at(Tick(0)), fade_ms: 0.0 },
            start(cancelled, role(W1, 2), 0, vec![piece(0, m.id, PieceKind::In)], true),
            SoundOp::Cancel { request: cancelled, fade_ms: 0.0 },
        ];
        s.submit(batch(W1, 1, 0, 1, first)).unwrap();
        let mut fb = Vec::new();
        render(&mut s, 2, &mut fb);
        assert_eq!(started(&fb, intro, 0), None);
        assert_eq!(ends(&fb, cancelled), vec![SilenceReason::Cancelled]);

        let next = vec![
            SoundOp::Queue { request: intro, generation: QueueGeneration(0), mode: QueueMode::Append, pieces: vec![piece(1, m.id, PieceKind::In)] },
            SoundOp::SetGain { request: intro, gain_db: -12.0, ramp_ms: 0.0, curve: None },
        ];
        s.submit(batch(W1, 2, 1, 2, next)).unwrap();
        render(&mut s, 2, &mut fb);
        let scan = 2048 + CE_SCAN_FRAMES;
        assert_eq!(started(&fb, intro, 0), Some(scan));
        assert_eq!(started(&fb, cancelled, 0), None);
        let gain = s.worlds[&W1].requests[&intro.serial].control.value_after(0);
        assert!((gain - db_to_linear(-12.0)).abs() < 1e-6);
        render(&mut s, 2, &mut fb);
        assert_eq!(started(&fb, intro, 1), Some(scan + 1000));
        assert_eq!(ends(&fb, intro), vec![SilenceReason::NaturalEnd]);
        assert!(!fb.iter().any(|event| matches!(event, PlaybackFeedback::Starved { request, .. } if *request == intro)));
    }

    /// Every title's sound update moves, fades and stops what plays,
    /// whatever a one-shot still on its way to the listener waits for: the
    /// arrival dates only itself, and the one-shot begins at the placement
    /// and gain it was last given.
    #[test]
    fn a_delayed_one_shot_does_not_delay_a_listener_move_or_a_stop() {
        use crate::wwise::test_graph::{event_object, play, sound_object};

        let packages = PathBuf::from("/nonexistent/blam-audio-test/delayed-one-shot/sound/pc");
        let graph = graph(&packages, None, [sound_object(100, 5, 0, &[]), play(50, 100, 0, 0), event_object(1, &[50])], &[5]);
        let recording = streamed_tone(&packages, None, 5, 96_000);
        let moved = VoiceSpatial { distance: 528.0, gain: 0.25, ..VoiceSpatial::default() };
        for game in [GameId::HaloCe, GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp] {
            let posts = matches!(game, GameId::Halo4 | GameId::Halo2Amp);
            let begin = |request: RequestId, tick: u64, persistent: bool| {
                let role = role(W1, u32::try_from(request.serial).unwrap());
                if posts {
                    SoundOp::PostEvent { request, role, at: TickTime::at(Tick(tick)), event_id: 1, event_name: String::new(), voice: VoiceParams { persistent, ..VoiceParams::default() }, external: None }
                } else {
                    start(request, role, tick, vec![piece(0, recording.id, PieceKind::Impulse)], persistent)
                }
            };
            let mut s = session();
            s.set_world_game(W1, game);
            let (engine, distant) = (rid(W1, 1), rid(W1, 2));
            let mut first = vec![register(&recording)];
            if posts {
                s.install_wwise_graph(packages.clone(), None, Arc::clone(&graph));
                first.push(load_banks(&packages));
            }
            first.push(begin(engine, 0, true));
            assert!(s.submit(batch(W1, 1, 0, 4, first)).is_ok());
            let mut feedback = Vec::new();
            render(&mut s, 4, &mut feedback);
            assert!(admitted(&feedback, engine), "{game:?}");

            // One second of travel, then the rest of the same update.
            let later = vec![
                begin(distant, 64, false),
                SoundOp::SetSpatial { request: distant, spatial: VoiceSpatial::default() },
                SoundOp::SetGain { request: distant, gain_db: -3.0, ramp_ms: 0.0, curve: None },
                SoundOp::Cancel { request: engine, fade_ms: 0.0 },
            ];
            assert!(s.submit(batch(W1, 2, 4, 6, later)).is_ok());
            // The next update overlaps the first; its later placement and
            // gain must be the ones used when the delayed sound arrives.
            let updates = vec![
                SoundOp::SetSpatial { request: distant, spatial: moved },
                SoundOp::SetGain { request: distant, gain_db: -6.0, ramp_ms: 0.0, curve: None },
            ];
            assert!(s.submit(batch(W1, 3, 5, 6, updates)).is_ok());
            render(&mut s, 5, &mut feedback);
            assert_eq!(ends(&feedback, engine), vec![SilenceReason::Cancelled], "{game:?}: stopped in its own update");
            assert!(!admitted(&feedback, distant), "{game:?}: still travelling");

            render(&mut s, 50, &mut feedback);
            assert!(admitted(&feedback, distant), "{game:?}: it arrives");
            let w = &s.worlds[&W1];
            let (spatial, gain) = if posts {
                let p = &w.wwise.posts[&distant.serial];
                (p.params.spatial, p.control.value())
            } else {
                let r = &w.requests[&distant.serial];
                (r.spatial_to, r.control.value_after(0))
            };
            assert_eq!(spatial, moved, "{game:?}: where the listener last was");
            assert!((gain - db_to_linear(-6.0)).abs() < 1e-6, "{game:?}: {gain}");
        }
    }

    /// The world's aux-send op reaches the Wwise runtime's aux buses; a bus
    /// without a RoomVerb (here: no graph knows it) returns its send
    /// unchanged at its level, noted once (convolution.md).
    #[test]
    fn aux_sends_reach_the_wwise_runtime() {
        let mut s = session();
        assert!(s.submit(batch(W1, 1, 0, 1, vec![SoundOp::SetAuxSends { owner: None, sends: vec![(5, 0.5)] }])).is_ok());
        assert!(s.submit(batch(W1, 2, 1, 2, vec![SoundOp::SetAuxSends { owner: None, sends: vec![(5, 0.25)] }])).is_ok());
        let mut fb = Vec::new();
        render(&mut s, 4, &mut fb);
        assert_eq!(s.log().iter().filter(|e| e.decision == "wwise aux bus has no effect: its send returns unchanged").count(), 1);
        let w = s.worlds.get(&W1).expect("world");
        assert_eq!(w.wwise.aux_rooms, vec![5]);
        assert!((w.mix.reverb.pass_through() - 0.25).abs() < 1e-6);
    }

    /// Every bus with a send row is heard, not only the two strongest: the
    /// game's buses are instances made on demand (H4 `0x14034A050`, H2AMP
    /// `0x1403471F0`), so the session takes every row's bus as a room.
    #[test]
    fn every_aux_bus_with_a_row_is_a_room() {
        let mut s = session();
        let sends = vec![(5, 0.5), (6, 0.25), (7, 0.125)];
        assert!(s.submit(batch(W1, 1, 0, 1, vec![SoundOp::SetAuxSends { owner: None, sends }])).is_ok());
        let mut fb = Vec::new();
        render(&mut s, 4, &mut fb);
        let w = s.worlds.get(&W1).expect("world");
        assert_eq!(w.wwise.aux_rooms, vec![5, 6, 7], "strongest first, none dropped");
        assert!((w.mix.reverb.pass_through() - 0.875).abs() < 1e-6, "the third bus returns too");
    }

    /// control-pcm.md: the master bus is the world's master stage. A post
    /// routed through a child of a −6.02 dB master leaves the voice's level
    /// at the child's and hands the master's level to the world's master
    /// gain at the control tick.
    #[test]
    fn the_wwise_master_bus_feeds_the_world_master_gain() {
        use crate::wwise::test_graph::{bus, event_object, play, sound};
        use blam_tags::audio::wwise::hirc_records::HircObject;

        let packages = PathBuf::from("/nonexistent/blam-audio-test/sound/pc");
        let mut s100 = sound(100, 5, 0, &[]);
        s100.base.override_bus_id = 900;
        let objects = [HircObject::Bus(bus(1, 0, -6.0206)), HircObject::Bus(bus(900, 1, 0.0)), HircObject::Sound(s100), play(50, 100, 0, 0), event_object(1, &[50])];
        let mut s = session();
        s.install_wwise_graph(packages.clone(), None, graph(&packages, None, objects, &[5]));
        let post = SoundOp::PostEvent { request: rid(W1, 1), role: role(W1, 1), at: TickTime::at(Tick(0)), event_id: 1, event_name: String::new(), voice: VoiceParams { persistent: true, ..VoiceParams::default() }, external: None };
        let ops = vec![load_banks(&packages), post];
        assert!(s.submit(batch(W1, 1, 0, 1, ops)).is_ok());
        let mut fb = Vec::new();
        render(&mut s, 4, &mut fb);
        let w = s.worlds.get(&W1).expect("world");
        assert_eq!(w.wwise.runtime.master_bus(), Some(1));
        assert!((w.mix.master_gain.target() - 0.5).abs() < 1e-3, "{}", w.mix.master_gain.target());
        assert!(w.wwise.master_db.is_some_and(|db| (db + 6.0206).abs() < 1e-3));
    }

    /// marked-seeks.md #4–#5: a normalized seek spans the finite repeats;
    /// the last lap is the outro recording from the loop start.
    #[test]
    fn seeks_fold_through_the_repeats() {
        let span = SeekSpan { frames: 1000, loop_start: 200, plays: Some(3), outro_frames: Some(1500) };
        assert_eq!(span.total(), 1000 + 2 * 800 + 500);
        assert_eq!(span.fold(500), (1, 500, false));
        assert_eq!(span.fold(1000), (2, 200, false));
        assert_eq!(span.fold(1799), (2, 999, false));
        assert_eq!(span.fold(1800), (3, 200, true));
        assert_eq!(span.fold(3099), (3, 1499, true));
        assert_eq!(span.fold(10_000), (3, 1499, true));
        let endless = SeekSpan { plays: None, ..span };
        assert_eq!(endless.total(), 1000);
        assert_eq!(endless.fold(2500), (3, 900, false));
        let once = SeekSpan { plays: Some(1), ..span };
        assert_eq!(once.total(), 1000);
        assert_eq!(once.fold(1200), (1, 999, false));
    }

    /// Device recovery: playing sources move back by the discarded frames,
    /// persistent and one-shot alike (ce-reset.md #1); none before its
    /// piece's start.
    #[test]
    fn device_recovery_rewinds_playing_sources() {
        let (long, m) = (media("loop", 480_000), media("one", 48_000));
        let mut s = session();
        let (a, b) = (rid(W1, 1), rid(W1, 2));
        let ops = vec![register(&long), register(&m), start(a, role(W1, 1), 0, vec![piece(0, long.id, PieceKind::Loop)], true), start(b, role(W1, 2), 0, vec![piece(0, m.id, PieceKind::Impulse)], false)];
        assert!(s.submit(batch(W1, 1, 0, 1, ops)).is_ok());
        let mut fb = Vec::new();
        render(&mut s, 6, &mut fb);
        let pos = |s: &AudioSession, r: RequestId| s.snapshot(W1).and_then(|snap| snap.requests.iter().find(|x| x.request == r).and_then(|x| x.piece.as_ref()).map(|p| p.source_position));
        assert_eq!(pos(&s, a), Some(4096));
        assert_eq!(pos(&s, b), Some(4096));
        assert_eq!(s.rewind_sources(1024), 2);
        assert_eq!(pos(&s, a), Some(3072));
        assert_eq!(pos(&s, b), Some(3072), "the one-shot resumes from the consumed position too");
        // Not before the piece's start.
        assert_eq!(s.rewind_sources(100_000), 2);
        assert_eq!(pos(&s, a), Some(0));
        assert_eq!(pos(&s, b), Some(0));
        // A one-shot that ended is not replayed.
        let mut after = Vec::new();
        render(&mut s, 50, &mut after);
        assert_eq!(ends(&after, b), vec![SilenceReason::NaturalEnd]);
        assert_eq!(s.rewind_sources(1024), 1, "only the loop moves");
        assert!(ends(&after, b).len() == 1);
    }

    /// coverage.md #8: a continuing queue the world never tops up holds
    /// silence (`Starved`) only for the stall budget, then ends
    /// `TimedOut`, not silent forever.
    #[test]
    fn a_starved_queue_times_out_after_the_stall_budget() {
        let m = media("loop", 1000);
        let mut s = session();
        let a = rid(W1, 1);
        let ops = vec![register(&m), start(a, role(W1, 1), 0, vec![piece(0, m.id, PieceKind::Loop)], true)];
        assert!(s.submit(batch(W1, 1, 0, 1, ops)).is_ok());
        let mut fb = Vec::new();
        render(&mut s, 6, &mut fb);
        assert!(fb.iter().any(|f| matches!(f, PlaybackFeedback::Starved { request, .. } if *request == a)));
        assert!(ends(&fb, a).is_empty(), "still held within the budget");
        // 2,000 ms is 93.75 blocks of 1,024 frames.
        render(&mut s, 100, &mut fb);
        assert_eq!(ends(&fb, a), vec![SilenceReason::TimedOut]);
        assert!(s.log().iter().any(|e| e.decision == "queue ran dry and stayed dry past the stall budget"));
    }

    /// h2-layers.md #3: Halo 2's crossfade drops the outgoing voice with a
    /// −96 dB `SetGain` over `D + 1` = 1,001 ms, along the request's sqrt
    /// fade: at 500 ms the gain is `floor + (1 − floor)·sqrt(1 − 500/1001)`,
    /// 0.500974 of a −3 dB track (a linear ramp gave about 0.35 of it).
    #[test]
    fn a_halo2_crossfade_gain_follows_the_sqrt_law() {
        let m = media("loop", 480_000);
        let gain_at_500 = |curve: FadeCurve| {
            let mut s = session();
            let a = rid(W1, 1);
            let mut op = start(a, role(W1, 1), 0, vec![piece(0, m.id, PieceKind::Loop)], true);
            if let SoundOp::Start { voice, .. } = &mut op {
                voice.fade_curve = curve;
            }
            assert!(s.submit(batch(W1, 1, 0, 1, vec![register(&m), op])).is_ok());
            assert!(s.submit(batch(W1, 2, 1, 2, vec![SoundOp::SetGain { request: a, gain_db: -96.0, ramp_ms: 1001.0, curve: None }])).is_ok());
            let mut fb = Vec::new();
            render(&mut s, 6, &mut fb);
            let r = s.worlds.get(&W1).and_then(|w| w.requests.get(&a.serial)).expect("live request");
            let span = ms_to_frames(1001.0);
            assert!(r.control.is_ramping());
            let elapsed = span - r.control.remaining();
            r.control.value_after(ms_to_frames(500.0) - elapsed)
        };
        let floor = crate::voice::FADE_FLOOR;
        let sqrt = gain_at_500(FadeCurve::H2Sqrt);
        let want = floor + (1.0 - floor) * (1.0f32 - 500.0 / 1001.0).sqrt();
        assert!((sqrt - want).abs() < 1e-4, "{sqrt} vs {want}");
        assert!((sqrt * db_to_linear(-3.0) - 0.500_974).abs() < 1e-4, "{}", sqrt * db_to_linear(-3.0));
        // A linear request keeps its linear ramp.
        let linear = gain_at_500(FadeCurve::Linear);
        assert!((linear - (1.0 - 500.0 / 1001.0)).abs() < 1e-3, "{linear}");
    }

    #[test]
    fn halo_ce_carries_the_body_fade_into_the_next_permutation() {
        let mut s = AudioSession::new(SessionConfig { latency_frames: 0, ..SessionConfig::default() }, MediaService::deterministic());
        s.set_world_game(W1, GameId::HaloCe);
        let m = media("short body", 1000);
        let a = rid(W1, 1);
        let entry = Piece { fade_in_ms: 100.0, ..piece(0, m.id, PieceKind::Loop) };
        let ops = vec![
            register(&m),
            start(a, role(W1, 1), 0, vec![entry, piece(1, m.id, PieceKind::Loop)], true),
            SoundOp::RestartHalo2BodyFade { request: a, at: TickTime::at(Tick(3)), fade_ms: 0.0 },
        ];
        s.submit(batch(W1, 1, 0, 4, ops)).unwrap();
        s.service(0);
        let seam = CE_SCAN_FRAMES + 1000;
        s.render_into(&mut vec![0.0; seam as usize * MIX_CHANNELS]);
        s.render_into(&mut [0.0; MIX_CHANNELS]);
        let voice = s.worlds[&W1].requests[&a.serial].current.as_ref().unwrap();
        assert_eq!(voice.seq, 1);
        assert_eq!(voice.first_frame, Some(seam));
        assert!((voice.envelope() - 1001.0 / ms_to_frames(100.0) as f32).abs() < 1e-6);
    }

    #[test]
    fn halo2_body_refresh_replaces_the_running_fade_at_the_mix_frame() {
        let frames = (MIX_RATE / 1000) as usize;
        let render_pcm = |last_refresh: Option<u64>| {
            let mut s = AudioSession::new(SessionConfig { latency_frames: 0, ..SessionConfig::default() }, MediaService::deterministic());
            s.set_world_game(W1, GameId::Halo2);
            let first = Arc::new(MediaRef::synthetic("first", 100 * frames as u64 + 1, 1, MIX_RATE, 12_000.0));
            let next = Arc::new(MediaRef::synthetic("next", 600 * frames as u64, 1, MIX_RATE, 12_000.0));
            let mut entry = piece(0, first.id, PieceKind::Loop);
            let mut body = piece(1, next.id, PieceKind::Loop);
            // Put a nonzero source sample on each integer millisecond so
            // the first sample of each replacement is measurable.
            entry.start_frame = 1;
            body.start_frame = 1;
            let a = rid(W1, 1);
            let peer = rid(W1, 2);
            let mut ops = vec![register(&first), register(&next)];
            for (request, slot) in [(a, 1), (peer, 2)] {
                let mut entry = entry.clone();
                if request == a && last_refresh.is_some() {
                    entry.fade_in_ms = 200.0;
                }
                let mut op = start(request, role(W1, slot), 0, vec![entry, body.clone()], true);
                if let SoundOp::Start { voice, .. } = &mut op {
                    // The startup uses the class curve. The H2 refresh
                    // itself explicitly uses mode 1, even for this class.
                    voice.fade_curve = FadeCurve::FloorLinear;
                }
                ops.push(op);
                ops.push(SoundOp::SetGain { request, gain_db: -6.0, ramp_ms: 0.0, curve: None });
            }
            if let Some(last) = last_refresh {
                for ms in [100, 150, last] {
                    ops.push(SoundOp::RestartHalo2BodyFade { request: a, at: TickTime::at(Tick(ms)), fade_ms: 200.0 });
                }
            }
            let mut b = batch(W1, 1, 0, 650, ops);
            b.tick_rate = 1000.0;
            assert!(s.submit(b).is_ok());
            s.service(0);
            let mut out = vec![0.0; 650 * frames * MIX_CHANNELS];
            for block in out.chunks_mut(BLOCK_FRAMES * MIX_CHANNELS) {
                s.render_into(block);
            }
            let mut fb = Vec::new();
            s.drain_feedback(&mut fb);
            for request in [a, peer] {
                assert_eq!(started(&fb, request, 0), Some(0));
                assert_eq!(started(&fb, request, 1), Some(100 * frames as u64));
                assert_eq!(fb.iter().filter(|f| matches!(f, PlaybackFeedback::PieceStarted { request: r, .. } if *r == request)).count(), 2);
                assert!(ends(&fb, request).is_empty());
            }
            out
        };
        let dry = render_pcm(None);
        let floor = 10f32.powf(-64.0 / 20.0);
        let first = floor + (1.0 - floor) * (100.0 / 201.0);
        let rise = |from: f32, ms: f32| from + (1.0 - from) * (ms / 201.0).sqrt();
        let second = rise(first, 50.0);
        for last in [351, 400] {
            let pcm = render_pcm(Some(last));
            let level_at = |ms: usize| {
                let i = ms * frames * MIX_CHANNELS;
                assert!(dry[i].abs() > 0.01, "no reference signal at {ms} ms");
                // Both requests have the same static gain and PCM. The
                // unrefreshed peer must stay at unity through every update.
                2.0 * pcm[i] / dry[i] - 1.0
            };
            for (ms, want) in [
                (99, floor + (1.0 - floor) * (99.0 / 201.0)),
                (100, first),
                (125, rise(first, 25.0)),
                (150, second),
                (200, rise(second, 50.0)),
                (last as usize - 1, rise(second, (last - 151).min(201) as f32)),
                (last as usize, floor),
                (last as usize + 100, rise(floor, 100.0)),
                (last as usize + 201, 1.0),
            ] {
                let got = level_at(ms);
                assert!((got - want).abs() < 2e-5, "refresh at {last} ms, sample at {ms} ms: {got} vs {want}");
            }
        }
    }

    #[test]
    fn halo2_body_refresh_ignores_unstarted_non_body_and_releasing_requests() {
        let render_pcm = |refresh| {
            let mut s = AudioSession::new(SessionConfig { latency_frames: 0, ..SessionConfig::default() }, MediaService::deterministic());
            s.set_world_game(W1, GameId::Halo2);
            let m = media("guards", 8_000);
            let body = rid(W1, 1);
            let intro = rid(W1, 2);
            let mut ops = vec![
                register(&m),
                start(body, role(W1, 1), 0, vec![piece(0, m.id, PieceKind::Loop)], true),
                start(intro, role(W1, 2), 0, vec![piece(0, m.id, PieceKind::In)], true),
                SoundOp::Release { request: body, at: TickTime::at(Tick(2)), fade_ms: 0.0 },
            ];
            if refresh {
                for (request, tick) in [(body, 0), (intro, 1), (body, 3), (rid(W1, 3), 3)] {
                    ops.push(SoundOp::RestartHalo2BodyFade { request, at: TickTime::at(Tick(tick)), fade_ms: 100.0 });
                }
            }
            assert!(s.submit(batch(W1, 1, 0, 6, ops)).is_ok());
            s.service(0);
            let mut out = vec![0.0; 4 * BLOCK_FRAMES * MIX_CHANNELS];
            for block in out.chunks_mut(BLOCK_FRAMES * MIX_CHANNELS) {
                s.render_into(block);
            }
            out
        };
        let reference = render_pcm(false);
        assert!(reference.iter().any(|&s| s.abs() > 0.01));
        assert_eq!(render_pcm(true), reference);
    }

    #[test]
    fn halo2_zero_duration_body_refresh_still_takes_one_millisecond() {
        let render_pcm = |fade_ms| {
            let mut s = AudioSession::new(SessionConfig { latency_frames: 0, ..SessionConfig::default() }, MediaService::deterministic());
            s.set_world_game(W1, GameId::Halo2);
            let recording = Arc::new(MediaRef::synthetic("halo2 zero fade", 4096, 1, MIX_RATE, 12_000.0));
            let a = rid(W1, 1);
            let p = Piece { start_frame: 1, ..piece(0, recording.id, PieceKind::Loop) };
            let mut ops = vec![register(&recording), start(a, role(W1, 1), 0, vec![p], true)];
            if let Some(fade_ms) = fade_ms {
                ops.push(SoundOp::RestartHalo2BodyFade { request: a, at: TickTime::at(Tick(10)), fade_ms });
            }
            let mut b = batch(W1, 1, 0, 20, ops);
            b.tick_rate = 1000.0;
            assert!(s.submit(b).is_ok());
            s.service(0);
            let mut pcm = vec![0.0; BLOCK_FRAMES * MIX_CHANNELS];
            s.render_into(&mut pcm);
            pcm
        };
        let dry = render_pcm(None);
        let frames_per_ms = (MIX_RATE / 1000) as usize;
        let floor = 10f32.powf(-64.0 / 20.0);
        for duration in [0.0, 0.75] {
            let pcm = render_pcm(Some(duration));
            for (sample, expect) in [
                (9 * frames_per_ms, 1.0),
                (10 * frames_per_ms, floor),
                (10 * frames_per_ms + frames_per_ms / 2, floor + (1.0 - floor) * 0.5f32.sqrt()),
                (11 * frames_per_ms, 1.0),
            ] {
                let i = sample * MIX_CHANNELS;
                assert!(dry[i].abs() > 0.01);
                assert!((pcm[i] / dry[i] - expect).abs() < 2e-5, "{duration} ms at frame {sample}");
            }
        }
    }

    /// Device recovery rebinds a live loop from its cursor (audit g4
    /// recovery #8, h2-reset.md, xaudio-reset.md): after the rewind the same
    /// voice plays on from the consumed position, with no second admission,
    /// no second piece start and no new request from the producer; each
    /// piece is consumed once.
    #[test]
    fn device_recovery_rebinds_a_loop_from_its_cursor_without_reposting() {
        let m = media("loop", 12_288);
        let mut s = session();
        let a = rid(W1, 1);
        let ops = vec![register(&m), start(a, role(W1, 1), 0, vec![piece(0, m.id, PieceKind::Loop), piece(1, m.id, PieceKind::Loop)], true)];
        assert!(s.submit(batch(W1, 1, 0, 1, ops)).is_ok());
        let mut fb = Vec::new();
        render(&mut s, 6, &mut fb);
        let pos = |s: &AudioSession| s.snapshot(W1).and_then(|snap| snap.requests.iter().find(|x| x.request == a).and_then(|x| x.piece.as_ref()).map(|p| p.source_position));
        assert_eq!(pos(&s), Some(4096));
        let before = s.live_requests(W1);
        assert_eq!(s.rewind_sources(2048), 1);
        assert_eq!(pos(&s), Some(2048));
        let mut after = Vec::new();
        render(&mut s, 2, &mut after);
        assert_eq!(pos(&s), Some(4096), "the same voice continues from the cursor");
        assert!(!after.iter().any(|f| matches!(f, PlaybackFeedback::Admitted { .. } | PlaybackFeedback::PieceStarted { .. })), "{after:?}");
        assert_eq!(s.live_requests(W1), before);
        render(&mut s, 30, &mut after);
        let consumed: Vec<u32> = fb.iter().chain(&after).filter_map(|f| if let PlaybackFeedback::PieceConsumed { request, seq, .. } = f { (*request == a).then_some(*seq) } else { None }).collect();
        assert_eq!(consumed, vec![0, 1], "each piece consumed once");
    }

    fn wwise_start(voice: u64, body: &Arc<MediaRef>, outro: Option<&Arc<MediaRef>>, loops: LoopCount) -> VoiceStart {
        VoiceStart {
            voice,
            playing: rid(W1, 1),
            emitter: owner(W1, 1),
            node: 7,
            media: Arc::clone(body),
            outro: outro.map(Arc::clone),
            loop_from_start: false,
            at_frame: 0,
            source_start_ms: 0.0,
            stop_after_frames: None,
            loops,
            fade_in_ms: 0.0,
            fade_curve: blam_tags::audio::wwise::hirc_records::CurveShape::Linear,
        }
    }

    /// Hand the world's Wwise side outputs directly (no runtime loop
    /// update involved).
    fn wwise_outs(s: &mut AudioSession, outs: Vec<WwiseOutput>) {
        let AudioSession { worlds, media, feedback, log, now_ms, frame, .. } = s;
        let w = worlds.entry(W1).or_insert_with(World::new);
        let mut cx = Cx { media, feedback, log, world: W1, now_ms: *now_ms };
        w.apply_wwise(&mut cx, outs, *frame);
    }

    fn wwise_position(s: &AudioSession, voice: u64) -> Option<(MediaId, u64)> {
        let v = s.worlds.get(&W1)?.wwise.voices.get(&voice)?;
        let playing = v.request.current.as_ref()?;
        Some((playing.media, playing.source_position()))
    }

    /// marked-seeks.md #5: a finite loop's last lap is the whole recording
    /// from the loop start, so the outro after the last repeat plays; then
    /// the voice ends.
    #[test]
    fn a_finite_wwise_loop_plays_its_outro_on_the_last_lap() {
        let body = media("body", 1000);
        let outro = media("outro", 1500);
        let mut s = session();
        wwise_outs(&mut s, vec![WwiseOutput::Start(wwise_start(1, &body, Some(&outro), LoopCount::Plays(3)))]);
        let mut fb = Vec::new();
        render(&mut s, 1, &mut fb);
        assert_eq!(wwise_position(&s, 1).map(|(playing, _)| playing), Some(body.id));
        render(&mut s, 2, &mut fb);
        // 3,072 frames: two body laps (2,000) and 1,072 into the outro.
        assert_eq!(wwise_position(&s, 1), Some((outro.id, 1072)));
        render(&mut s, 1, &mut fb);
        assert!(s.worlds.get(&W1).is_some_and(|w| w.wwise.voices.is_empty()));
    }

    /// virtual-banks.md "Return": Resume holds the position while virtual;
    /// Elapsed advances silently and returns at the seek-table anchor at or
    /// before the elapsed frame (a synthetic clip has no table, like a
    /// tableless Vorbis WEM: frame 0, mission-recovery.md); Beginning
    /// advances, then restarts the source when audible again.
    #[test]
    fn wwise_virtual_voices_return_by_their_mode() {
        let body = media("body", 48_000);
        for (mode, virtual_end, after) in [(wwise::VirtualReturn::Resume, 2048, 3072), (wwise::VirtualReturn::Elapsed, 4096, 1024), (wwise::VirtualReturn::Beginning, 4096, 1024)] {
            let mut s = session();
            wwise_outs(&mut s, vec![WwiseOutput::Start(wwise_start(1, &body, None, LoopCount::Infinite))]);
            let mut fb = Vec::new();
            render(&mut s, 2, &mut fb);
            assert_eq!(wwise_position(&s, 1).map(|(_, p)| p), Some(2048), "{mode:?}");
            wwise_outs(&mut s, vec![WwiseOutput::Virtual { voice: 1, virtual_: true, mode }]);
            render(&mut s, 2, &mut fb);
            assert_eq!(wwise_position(&s, 1).map(|(_, p)| p), Some(virtual_end), "{mode:?} while virtual");
            wwise_outs(&mut s, vec![WwiseOutput::Virtual { voice: 1, virtual_: false, mode }]);
            render(&mut s, 1, &mut fb);
            assert_eq!(wwise_position(&s, 1).map(|(_, p)| p), Some(after), "{mode:?} after");
        }
    }

    /// m10-post.md / integration.md: a Wwise voice whose media is pending
    /// outlives the classic 250 ms budget and plays when the first page
    /// arrives, without a repost; one that makes no progress for the stall
    /// budget (2 s) ends `TimedOut`.
    #[test]
    fn a_pending_wwise_voice_waits_for_progress_not_lateness() {
        let body = media("body", 48_000);
        let mut s = session();
        s.media_mut().register(planned(&body));
        s.media_mut().hold_pending(body.id);
        wwise_outs(&mut s, vec![WwiseOutput::Start(wwise_start(1, &body, None, LoopCount::Plays(1)))]);
        let mut fb = Vec::new();
        // About 512 ms pending: past 250 ms, short of the stall budget.
        render(&mut s, 24, &mut fb);
        assert!(s.worlds.get(&W1).is_some_and(|w| w.wwise.voices.contains_key(&1)), "the voice still waits");
        s.media_mut().release_hold(body.id);
        render(&mut s, 2, &mut fb);
        assert!(wwise_position(&s, 1).is_some_and(|(_, p)| p > 0), "it plays once its media is ready");

        let other = media("other", 48_000);
        let mut s = session();
        s.media_mut().register(planned(&other));
        s.media_mut().hold_pending(other.id);
        wwise_outs(&mut s, vec![WwiseOutput::Start(wwise_start(2, &other, None, LoopCount::Plays(1)))]);
        render(&mut s, 100, &mut fb);
        assert!(s.worlds.get(&W1).is_some_and(|w| !w.wwise.voices.contains_key(&2)), "no progress for 2 s ends it");
    }

    /// The stall budget is service time, not mix frames: a host that mixes
    /// ahead of its clock (an offline render on decode workers, as the
    /// H2AMP Relic kit test did: 2 s of mix in about 0.4 s while the
    /// streams were still decoding) does not end a Wwise voice or a stream
    /// whose media is still on its way. Once the host's clock passes the
    /// budget without progress, both end `TimedOut`.
    #[test]
    fn the_stall_budget_counts_service_time_not_mix_frames() {
        fn render_at(s: &mut AudioSession, blocks: usize, now_ms: u64, feedback: &mut Vec<PlaybackFeedback>) {
            let mut out = vec![0.0f32; BLOCK_FRAMES * MIX_CHANNELS];
            for _ in 0..blocks {
                s.service(now_ms);
                s.render_into(&mut out);
                s.drain_feedback(feedback);
            }
        }
        let body = media("body", 48_000);
        let stream = media("stream", 1000);
        let mut s = session();
        s.media_mut().register(planned(&body));
        s.media_mut().register(planned(&stream));
        s.media_mut().hold_pending(body.id);
        s.media_mut().hold_pending(stream.id);
        wwise_outs(&mut s, vec![WwiseOutput::Start(wwise_start(1, &body, None, LoopCount::Plays(1)))]);
        let a = rid(W1, 2);
        assert!(s.submit(batch(W1, 1, 0, 1, vec![start(a, role(W1, 2), 0, vec![piece(0, stream.id, PieceKind::Loop)], true)])).is_ok());
        let mut fb = Vec::new();
        // About 4.7 s of mix while the host's clock moves 0.5 s.
        render_at(&mut s, 100, 0, &mut fb);
        render_at(&mut s, 100, 500, &mut fb);
        assert!(s.worlds.get(&W1).is_some_and(|w| w.wwise.voices.contains_key(&1)), "the Wwise voice still waits");
        assert!(ends(&fb, a).is_empty(), "the stream still waits");
        // The media arrives: the Wwise voice plays.
        s.media_mut().release_hold(body.id);
        render_at(&mut s, 2, 600, &mut fb);
        assert!(wwise_position(&s, 1).is_some_and(|(_, p)| p > 0), "it plays once its media is ready");
        // The stream's media never arrives: pending since service time 0,
        // it ends once 2 s of service time pass without progress.
        render_at(&mut s, 1, 1900, &mut fb);
        assert!(ends(&fb, a).is_empty(), "1.9 s of service time is within the budget");
        render_at(&mut s, 1, 2100, &mut fb);
        assert_eq!(ends(&fb, a), vec![SilenceReason::TimedOut]);
        assert!(s.log().iter().any(|e| e.decision == "stream made no progress past the stall budget"));
    }

    #[test]
    fn a_stale_queue_generation_comes_back_unplayed() {
        let m = media("loop", 1000);
        let mut s = session();
        let a = rid(W1, 1);
        let mut first = start(a, role(W1, 1), 0, vec![piece(0, m.id, PieceKind::Loop)], true);
        if let SoundOp::Start { generation, .. } = &mut first {
            *generation = QueueGeneration(3);
        }
        let ops = vec![register(&m), first, SoundOp::Queue { request: a, generation: QueueGeneration(2), mode: QueueMode::Append, pieces: vec![piece(1, m.id, PieceKind::Loop)] }];
        assert!(s.submit(batch(W1, 1, 0, 1, ops)).is_ok());
        let mut fb = Vec::new();
        render(&mut s, 4, &mut fb);
        assert!(fb.iter().any(|f| matches!(f, PlaybackFeedback::Unplayed { generation, seqs, .. } if *generation == QueueGeneration(2) && seqs == &vec![1])));
        assert!(started(&fb, a, 1).is_none());
    }

    /// controls.md #13, flanger.md #8: the Wwise control tick runs once per
    /// 1,024 mix frames whatever the render call's size, so an offline
    /// render at 100, 128 or 1,000 frames a call ticks exactly as the
    /// device's 1,024-frame blocks do (3,000 frames: ticks at 0, 1,024 and
    /// 2,048).
    #[test]
    fn the_control_tick_does_not_depend_on_the_block_size() {
        for block in [100usize, 128, 1000, 1024, 3000] {
            let mut s = session();
            let _ = crate::offline::render_offline(&mut s, 3000, block);
            assert_eq!((block, s.control_ticks, s.next_control), (block, 3, 3072));
        }
    }

    /// loop-scheduler.md (Reach `0x1405B8D40`): every marker chunk the
    /// voice finishes is reported once, in order, by its index among the
    /// recording's marker chunks; the last one by the piece's natural end.
    #[test]
    fn marker_chunks_are_reported_as_the_voice_finishes_them() {
        let mut s = session();
        let a = rid(W1, 1);
        let mut marked = MediaRef::synthetic("marked", 4096, 1, MIX_RATE, 440.0);
        marked.marker_chunk_ends = Some(Arc::from([0.25, 1.0]));
        let m = Arc::new(marked);
        let ops = vec![register(&m), start(a, role(W1, 1), 0, vec![piece(0, m.id, PieceKind::Impulse)], false)];
        assert!(s.submit(batch(W1, 1, 0, 1, ops)).is_ok());
        let mut fb = Vec::new();
        render(&mut s, 8, &mut fb);
        let markers: Vec<(u32, u32, u64)> = fb
            .iter()
            .filter_map(|f| match f {
                PlaybackFeedback::ChunkMarker { request, seq, chunk, frame, .. } if *request == a => Some((*seq, *chunk, *frame)),
                _ => None,
            })
            .collect();
        assert_eq!(markers.iter().map(|(seq, chunk, _)| (*seq, *chunk)).collect::<Vec<_>>(), vec![(0, 0), (0, 1)], "{fb:?}");
        let first = started(&fb, a, 0).expect("started");
        let end = consumed(&fb, a, 0).expect("consumed");
        assert!(markers[0].2 > first && markers[0].2 < markers[1].2, "the first chunk ends a quarter in: {markers:?}");
        assert!(markers[1].2 >= end, "the last ends with the piece: {markers:?}, consumed at {end}");

        // A recording with no marker chunk reports none.
        let mut s = session();
        let plain = media("plain", 4096);
        let ops = vec![register(&plain), start(a, role(W1, 1), 0, vec![piece(0, plain.id, PieceKind::Impulse)], false)];
        assert!(s.submit(batch(W1, 1, 0, 1, ops)).is_ok());
        let mut fb = Vec::new();
        render(&mut s, 8, &mut fb);
        assert!(!fb.iter().any(|f| matches!(f, PlaybackFeedback::ChunkMarker { .. })));
    }

    #[test]
    fn reach_reports_every_chunk_at_the_pitched_cursor_without_creating_markers() {
        use blam_sim::sound::sound_media::ReachChunk;

        for (pitch, output_per_source) in [(0.0, 2u64), (1200.0, 1)] {
            let mut s = AudioSession::new(SessionConfig { latency_frames: 0, ..SessionConfig::default() }, MediaService::deterministic());
            s.set_world_game(W1, GameId::HaloReach);
            let a = rid(W1, 1);
            let mut recording = MediaRef::synthetic("multi", 256, 1, MIX_RATE / 2, 440.0);
            recording.reach_chunks = vec![
                ReachChunk { end: 0.125, can_transition: false },
                ReachChunk { end: 0.25, can_transition: false },
                ReachChunk { end: 0.5, can_transition: true },
                ReachChunk { end: 1.0, can_transition: true },
            ];
            recording.marker_chunk_ends = Some(Arc::from([0.5, 1.0]));
            let single = MediaRef { reach_chunks: vec![ReachChunk { end: 1.0, can_transition: true }], ..MediaRef::synthetic("single", 256, 1, MIX_RATE, 440.0) };
            let pitched = Piece { pitch_cents: pitch, ..piece(0, recording.id, PieceKind::Loop) };
            let last = piece(1, single.id, PieceKind::Out);
            let ops = vec![
                register(&Arc::new(recording)), register(&Arc::new(single)),
                start(a, role(W1, 1), 0, vec![pitched, last], true),
            ];
            assert!(s.submit(batch(W1, 1, 0, 1, ops)).is_ok());
            let mut fb = Vec::new();
            render(&mut s, 2, &mut fb);
            let progress: Vec<_> = fb.iter().filter_map(|f| match f {
                PlaybackFeedback::ReachChunkProgress { request, generation, seq, chunk, count, next_can_transition, following, frame, resync } if *request == a => {
                    assert_eq!(*generation, QueueGeneration(0));
                    assert!(!resync);
                    Some((*seq, *chunk, *count, *next_can_transition, *following, *frame))
                }
                _ => None,
            }).collect();
            let end = 256 * output_per_source;
            let following = Some((QueueGeneration(0), 1, true));
            assert_eq!(progress, vec![
                (0, 0, 4, false, None, 0),
                (0, 1, 4, true, None, 32 * output_per_source),
                (0, 2, 4, true, None, 64 * output_per_source),
                (0, 3, 4, false, following, 128 * output_per_source),
                (0, 4, 4, false, following, end),
                (1, 0, 1, false, None, end),
                (1, 1, 1, false, None, end + 256),
            ]);
            let markers: Vec<_> = fb.iter().filter_map(|f| match f {
                PlaybackFeedback::ChunkMarker { request, seq, chunk, .. } if *request == a => Some((*seq, *chunk)),
                _ => None,
            }).collect();
            assert_eq!(markers, vec![(0, 0), (0, 1)], "marker ordinals exclude the unmarked boundaries and the second piece");
            assert_eq!(started(&fb, a, 1), Some(end));
            assert_eq!(ends(&fb, a), vec![SilenceReason::NaturalEnd]);
        }
    }

    #[test]
    fn reach_marker_advance_cuts_only_the_named_seam_and_never_restarts_the_outro() {
        use blam_sim::sound::sound_media::ReachChunk;

        for late in [false, true] {
            let mut s = AudioSession::new(SessionConfig { latency_frames: 0, ..SessionConfig::default() }, MediaService::deterministic());
            s.set_world_game(W1, GameId::HaloReach);
            let block = BLOCK_FRAMES as u64;
            let body_frames = 2 * block + 128;
            let recording = |label, frames, marked: &[f32]| {
                let mut media = MediaRef::synthetic(label, frames, 1, MIX_RATE, 440.0);
                media.marker_chunk_ends = Some(Arc::from(marked));
                media.reach_chunks = marked.iter().copied()
                    .map(|end| ReachChunk { end, can_transition: true })
                    .chain([ReachChunk { end: 1.0, can_transition: false }])
                    .collect();
                Arc::new(media)
            };
            let body = recording("marked body", body_frames, &[0.75]);
            let outro = recording("marked outro", 4 * block, &[0.125, 0.75]);
            let tail = media("queued tail", 128);
            let a = rid(W1, 1);
            let ops = vec![
                register(&body),
                register(&outro),
                register(&tail),
                start(a, role(W1, 1), 0, vec![piece(0, body.id, PieceKind::Loop)], true),
            ];
            assert!(s.submit(batch(W1, 1, 0, 1, ops)).is_ok());
            let mut fb = Vec::new();
            render(&mut s, 1, &mut fb);
            assert_eq!(started(&fb, a, 0), Some(0));

            let generation = QueueGeneration(1);
            let ops = vec![
                SoundOp::Queue {
                    request: a,
                    generation,
                    mode: QueueMode::AfterCurrent,
                    pieces: vec![piece(1, outro.id, PieceKind::Out), piece(2, tail.id, PieceKind::Out)],
                },
                SoundOp::Release { request: a, at: TickTime::at(Tick(1)), fade_ms: 0.0 },
            ];
            assert!(s.submit(batch(W1, 2, 1, 2, ops)).is_ok());
            // The body marker arrives in block two. In the late case the
            // drain also includes the natural seam and the first outro marker.
            render(&mut s, if late { 2 } else { 1 }, &mut fb);
            assert!(fb.iter().any(|f| matches!(f, PlaybackFeedback::ChunkMarker { request, seq: 0, chunk: 0, .. } if *request == a)));
            assert_eq!(started(&fb, a, 1), late.then_some(body_frames));
            if late {
                assert!(fb.iter().any(|f| matches!(f, PlaybackFeedback::ChunkMarker { request, seq: 1, chunk: 0, .. } if *request == a)));
            }
            let advance = |next_seq| SoundOp::Queue {
                request: a,
                generation,
                mode: QueueMode::AdvanceIfCurrent { playing_generation: QueueGeneration(0), playing_seq: 0, next_seq },
                pieces: Vec::new(),
            };
            let cut_frame = s.frame();
            assert!(s.submit(batch(W1, 3, 2, 3, vec![advance(99), advance(1), advance(1)])).is_ok());
            render(&mut s, 6, &mut fb);
            let seam = if late { body_frames } else { cut_frame };
            assert_eq!(consumed(&fb, a, 0), Some(seam - 1));
            assert_eq!(started(&fb, a, 1), Some(seam));
            assert_eq!(consumed(&fb, a, 1), Some(seam + 4 * block - 1));
            assert_eq!(started(&fb, a, 2), Some(seam + 4 * block));
            assert_eq!(consumed(&fb, a, 2), Some(seam + 4 * block + 127));
            assert_eq!(fb.iter().filter(|f| matches!(f, PlaybackFeedback::PieceStarted { request, seq: 1, .. } if *request == a)).count(), 1);
            let markers: Vec<_> = fb.iter().filter_map(|f| match f {
                PlaybackFeedback::ChunkMarker { request, seq, chunk, .. } if *request == a => Some((*seq, *chunk)),
                _ => None,
            }).collect();
            assert_eq!(markers, [(0, 0), (1, 0), (1, 1)]);
            assert!(!unplayed(&fb, a));
            assert_eq!(ends(&fb, a), [SilenceReason::NaturalEnd]);
        }
    }

    #[test]
    fn reach_reports_a_ready_successor_once_with_its_authored_final_chunk_flag() {
        use blam_sim::sound::sound_media::ReachChunk;

        let mut s = AudioSession::new(SessionConfig { latency_frames: 0, ..SessionConfig::default() }, MediaService::deterministic());
        let make = |label, can_transition| Arc::new(MediaRef {
            reach_chunks: vec![ReachChunk { end: 1.0, can_transition }],
            ..MediaRef::synthetic(label, 8 * BLOCK_FRAMES as u64, 1, MIX_RATE, 440.0)
        });
        let body = make("body", true);
        let next = make("next", false);
        let a = rid(W1, 1);
        s.media_mut().register(planned(&next));
        s.media_mut().hold_pending(next.id);
        let ops = vec![register(&body), start(a, role(W1, 1), 0, vec![piece(0, body.id, PieceKind::Loop)], true)];
        assert!(s.submit(batch(W1, 1, 0, 1, ops)).is_ok());
        let mut fb = Vec::new();
        render(&mut s, 1, &mut fb);
        assert!(fb.iter().any(|f| matches!(f, PlaybackFeedback::ReachChunkProgress { seq: 0, chunk: 0, following: None, .. })));
        fb.clear();

        let q = SoundOp::Queue { request: a, generation: QueueGeneration(0), mode: QueueMode::Append, pieces: vec![piece(1, next.id, PieceKind::Loop)] };
        assert!(s.submit(batch(W1, 2, 1, 2, vec![q])).is_ok());
        render(&mut s, 2, &mut fb);
        assert!(!fb.iter().any(|f| matches!(f, PlaybackFeedback::ReachChunkProgress { .. })), "the appended successor is still pending");

        // Complete the held load before rendering the next span. The
        // current piece stays in chunk zero throughout all of these spans.
        s.media_mut().release_hold(next.id);
        assert!(matches!(s.media_mut().request(next.id, 0), MediaState::Ready(_)));
        let ready_at = s.frame();
        render(&mut s, 2, &mut fb);
        let updates: Vec<_> = fb.iter().filter(|f| matches!(f, PlaybackFeedback::ReachChunkProgress { .. })).cloned().collect();
        assert_eq!(updates, vec![PlaybackFeedback::ReachChunkProgress {
            request: a, generation: QueueGeneration(0), seq: 0, chunk: 0, count: 1, next_can_transition: false,
            following: Some((QueueGeneration(0), 1, false)), resync: false, frame: ready_at,
        }]);
    }

    #[test]
    fn reach_device_rewind_resyncs_chunk_progress_without_repeating_marker_ordinals() {
        use blam_sim::sound::sound_media::ReachChunk;

        let mut s = AudioSession::new(SessionConfig { latency_frames: 0, ..SessionConfig::default() }, MediaService::deterministic());
        let mut recording = MediaRef::synthetic("rewound reach", 4 * BLOCK_FRAMES as u64, 1, MIX_RATE, 440.0);
        recording.reach_chunks = [0.25, 0.5, 0.75, 1.0].map(|end| ReachChunk { end, can_transition: false }).into();
        recording.marker_chunk_ends = Some(Arc::from([0.25, 0.75]));
        let a = rid(W1, 1);
        let p = piece(0, recording.id, PieceKind::Loop);
        assert!(s.submit(batch(W1, 1, 0, 1, vec![register(&Arc::new(recording)), start(a, role(W1, 1), 0, vec![p], true)])).is_ok());
        let mut fb = Vec::new();
        render(&mut s, 2, &mut fb);
        assert!(fb.iter().any(|f| matches!(f, PlaybackFeedback::ReachChunkProgress { chunk: 2, resync: false, .. })));
        assert!(fb.iter().any(|f| matches!(f, PlaybackFeedback::ChunkMarker { chunk: 0, .. })));
        fb.clear();

        let flush_frame = s.frame();
        assert_eq!(s.rewind_sources(BLOCK_FRAMES as u64 * 3 / 2), 1);
        s.drain_feedback(&mut fb);
        assert_eq!(fb, vec![PlaybackFeedback::ReachChunkProgress {
            request: a, generation: QueueGeneration(0), seq: 0, chunk: 0, count: 4, next_can_transition: false,
            following: None, resync: true, frame: flush_frame,
        }]);
        fb.clear();
        render(&mut s, 3, &mut fb);
        assert_eq!(fb.iter().filter_map(|f| match f {
            PlaybackFeedback::ReachChunkProgress { chunk, frame, resync: false, .. } => Some((*chunk, *frame)),
            _ => None,
        }).collect::<Vec<_>>(), vec![
            (1, flush_frame + BLOCK_FRAMES as u64 / 2),
            (2, flush_frame + BLOCK_FRAMES as u64 * 3 / 2),
            (3, flush_frame + BLOCK_FRAMES as u64 * 5 / 2),
        ]);
        assert_eq!(fb.iter().filter_map(|f| match f {
            PlaybackFeedback::ChunkMarker { chunk, .. } => Some(*chunk),
            _ => None,
        }).collect::<Vec<_>>(), vec![1]);
        assert!(started(&fb, a, 0).is_none(), "resync is not a second piece start");
    }

    /// reach-reverb-device.md #5: the world's transmission filter pairs
    /// reach the voices already playing and every later one.
    #[test]
    fn transmission_filters_reach_live_and_later_voices() {
        use blam_sim::sound::sound_environment_definitions::{FilterPair, FilterPairs};
        let mut s = session();
        let (a, b) = (rid(W1, 1), rid(W1, 2));
        let m = media("loop", 48_000);
        let pairs = FilterPairs { obstruction: FilterPair { cutoff_hz: 593.75, gain_db: -1.125 }, occlusion: FilterPair { cutoff_hz: 500.0, gain_db: -1.875 } };
        let ops = vec![register(&m), start(a, role(W1, 1), 0, vec![piece(0, m.id, PieceKind::Loop)], true)];
        assert!(s.submit(batch(W1, 1, 0, 1, ops)).is_ok());
        let mut fb = Vec::new();
        render(&mut s, 2, &mut fb);
        assert!(s.submit(batch(W1, 2, 1, 2, vec![SoundOp::SetTransmissionFilters { filters: pairs }])).is_ok());
        render(&mut s, 2, &mut fb);
        assert!(s.submit(batch(W1, 3, 2, 3, vec![start(b, role(W1, 2), 2, vec![piece(0, m.id, PieceKind::Loop)], true)])).is_ok());
        // The batch maps its first tick two blocks (the latency) past the
        // frame it arrives at: b starts at the end of the second block, so
        // a third gives it its voice.
        render(&mut s, 3, &mut fb);
        let w = s.worlds.get(&W1).expect("world");
        assert_eq!(w.transmission, Some(pairs));
        let expected = [db_to_linear(-1.125), db_to_linear(-1.875)];
        for request in [a, b] {
            let r = w.requests.get(&request.serial).expect("live request");
            assert_eq!(r.transmission, Some(pairs));
            let voice = r.current.as_ref().expect("a voice");
            assert_eq!(voice.transmission_gain(), expected);
        }
    }
}

/// The world's looping-attachment emitters (blam-sim
/// `sound_wwise_emitters`): a loop's posts arrive with their role's owner
/// set to the loop's own emitter, so the session's runtime keeps them on a
/// game object apart from the owner's one-shots.
#[cfg(test)]
mod loop_emitter_tests {
    use std::sync::Arc;

    use blam_sim::game::world_clock::Tick;
    use blam_sim::sound::sound_ids::OwnerId;
    use blam_tags::audio::wwise::hirc_records::{CurveScaling, CurveShape, GraphPoint, HircObject, Rtpc, RtpcParameter};

    use super::*;
    use crate::wwise::test_graph::{event_object, play, sound};

    const W1: WorldId = WorldId { slot: 1, generation: 0 };
    const HEALTH: u32 = 2_468_013;

    /// Event 1 plays Sound 101, whose volume follows `HEALTH` (−96 dB at 0,
    /// 0 dB at 1; unset adds nothing).
    fn health_graph() -> Arc<WwiseGraph> {
        let mut s = sound(101, 5, 0, &[]);
        s.base.rtpcs.push(Rtpc {
            game_parameter_id: HEALTH,
            parameter: RtpcParameter::VOLUME,
            curve_id: 1,
            scaling: CurveScaling::None,
            points: vec![GraphPoint { from: 0.0, to: -96.0, interpolation: CurveShape::Linear }, GraphPoint { from: 1.0, to: 0.0, interpolation: CurveShape::Linear }],
        });
        test_ops::graph(Path::new("/nonexistent/blam-audio-test/sound/pc"), None, [HircObject::Sound(s), play(50, 101, 0, 0), event_object(1, &[50])], &[5])
    }

    fn post(serial: u64, owner: OwnerId, producer: ProducerKind) -> SoundOp {
        SoundOp::PostEvent {
            request: RequestId { world: W1, serial },
            role: RoleId { owner, producer, ordinal: 9, part: 0 },
            at: TickTime::at(Tick(0)),
            event_id: 1,
            event_name: "play".to_owned(),
            voice: VoiceParams { persistent: true, ..VoiceParams::default() },
            external: None,
        }
    }

    /// wwise-producers.md (message 33 → H4 `0x140207D40` case `0x21`): the
    /// `h2a_scorpion` alarm row sets `veh_scorpion_health` on the alarm
    /// loop's own game object, so only the alarm's voice moves; the owner's
    /// one-shot keeps its level. The loop emitter's unregister (`StopOwner`
    /// with no fade, sent once its posts drained) drops its value and
    /// leaves the owner's.
    #[test]
    fn an_attachment_rtpc_changes_only_that_loops_voice() {
        let mut media = MediaService::deterministic();
        let mut feedback = Vec::new();
        let mut log = EventLog::new(64);
        let mut cx = Cx { media: &mut media, feedback: &mut feedback, log: &mut log, world: W1, now_ms: 0 };
        let config = SessionConfig::default();
        let mut w = World::new();
        w.wwise.runtime.set_game(GameId::Halo2Amp);
        let mut outs = Vec::new();
        w.wwise.runtime.set_graph(health_graph(), 0, &mut outs);
        let (owner, alarm) = (OwnerId { world: W1, slot: 1, generation: 0 }, OwnerId { world: W1, slot: 2, generation: 0 });
        w.apply(&mut cx, &config, post(1, owner, ProducerKind::Unit), 0, 0, 0);
        w.apply(&mut cx, &config, post(2, alarm, ProducerKind::Attachment), 0, 0, 1);
        let voice_of = |w: &World, serial: u64| w.wwise.voices.values().find(|v| v.playing.serial == serial).map(|v| v.key).expect("a voice");
        let (one_shot, looping) = (voice_of(&w, 1), voice_of(&w, 2));
        let db = |w: &World, voice: wwise::VoiceKey| w.wwise.runtime.voice_mix(voice).volume_db;
        w.apply(&mut cx, &config, SoundOp::SetGameParameter { owner: Some(alarm), parameter: HEALTH, value: 0.5, ramp_ms: 0.0 }, 0, 0, 2);
        assert!((db(&w, looping) + 48.0).abs() < 1e-3, "{}", db(&w, looping));
        assert!(db(&w, one_shot).abs() < 1e-3, "the owner's voice is untouched: {}", db(&w, one_shot));
        w.apply(&mut cx, &config, SoundOp::SetGameParameter { owner: Some(owner), parameter: HEALTH, value: 0.25, ramp_ms: 0.0 }, 0, 0, 3);
        assert!((db(&w, one_shot) + 72.0).abs() < 1e-3);
        assert!((db(&w, looping) + 48.0).abs() < 1e-3, "the loop's emitter keeps its own value");
        // The loop's emitter is unregistered: its post stops and its state
        // goes; the owner's one-shot and value stay.
        w.apply(&mut cx, &config, SoundOp::StopOwner { owner: alarm, fade_ms: 0.0 }, 0, 0, 4);
        assert!((db(&w, one_shot) + 72.0).abs() < 1e-3);
        // A later post on the same id starts from nothing.
        w.apply(&mut cx, &config, post(3, alarm, ProducerKind::Attachment), 0, 0, 5);
        let again = voice_of(&w, 3);
        assert!(db(&w, again).abs() < 1e-3, "no stale value: {}", db(&w, again));
    }
}
