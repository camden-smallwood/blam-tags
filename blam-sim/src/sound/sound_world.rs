//! The sound world: the game side of one playback instance (a scenario
//! preview or a standalone object preview). It owns every game-rule state —
//! owners, their loop controllers, impulse histories and random streams,
//! the listener's environment — and turns accepted simulation steps into
//! [`SoundBatch`]es for the playback session, and the session's
//! [`PlaybackFeedback`] back into controller decisions (spec §2.1–§2.3,
//! §3.3, §4.2).
//!
//! One update ([`SoundWorld::advance`], spec §4.2):
//! 1. take the step's listener, owner poses and functions;
//! 2. reconcile owners that appeared or vanished;
//! 3. turn the step's events (animation cues, effect events, device edges)
//!    into impulses and effect loops, in authored order;
//! 4. select the listener's environment (background loop, room);
//! 5. update every loop controller (scale, alternate, details, top-ups);
//! 6. place every live request ([`crate::sound::game_sound_spatialization::spatialize`]),
//!    weigh the channel holders at their new distances and let virtual
//!    loops ask for a channel again.
//!
//! Every classic request asks the title's channel admission before it plays
//! ([`sound_admission`]: class limits, then a channel of its format, free or
//! won from the weakest incumbent) and gives its channel back when it ends.
//! A refused one-shot never plays; a refused loop stays logically alive,
//! holding no session voice, until it is admitted; a displaced loop's voice
//! is stopped and its track starts a new sound, which asks again (recorded
//! `GameLimit` with the rule and the incumbent).
//!
//! Feedback ([`SoundWorld::feedback`]) is routed to the controller that owns
//! the request; `Ended` retires the request. A late completion for a request
//! the world no longer knows is counted and ignored (spec §3.2 rule 4).

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::Arc;

use blam_tags::TagName;
use blam_tags::game::GameId;
use blam_tags::math::matrix_math::{affine_inverse, compose, transform_point};
use blam_tags::math::real_math::BoundingSphere;
use blam_tags_definitions::runtime::TagReference;

use crate::effects::effect_step_events::{EffectClock, EffectInputs, SOUND_RUNS};
use crate::effects::effects::definition::{EffectPartKind, PartRun};
use crate::effects::effects::times::{EffectTimes, effect_seed};
use crate::game::world_clock::{DeviceMotionEdge, DevicePowerEdge, Discontinuity, Step, StepEvent, StepEventKind, StepEvents, TickMarkers, TickTime, device_power_edge};
use crate::objects::object_placement::{ObjectIndex, ObjectOrigin, ObjectType};
use crate::objects::objects::OBJECT_BOUNDING_SPHERE_MOTION_DISTANCE;
use crate::physics::collisions::ObjectColliders;
use crate::physics::point_physics::Medium;
use crate::sound::game_sound::{CueContext, FootstepPart, ImpulseRequest, cue_permission, impulse_piece, impulse_piece_promoted};
use crate::sound::game_sound_spatialization::{DopplerTrace, Emitter, SpatialInputs, detail_ignores_travel, impulse_travel_ms, is_reach_family, listener_direction};
use crate::sound::looping_sound_definitions::LoopingSoundDefinition;
use crate::sound::looping_sound_manager::{LoopContext, LoopEmit, LoopPart, LoopStop, LoopingSoundController, SILENT_DB, SoundLookup, TrackSnapshot};
use crate::sound::sound_admission::{self, AdmissionState, Candidate, ClassRules, Encoding, StopReason, discard_window_ms, promoted_priority, reach_loop_cutoff};
use crate::sound::sound_classes::{CacheMissMode, SoundClass};
use crate::sound::sound_commands::{
    BatchScope, Bus, FadeCurve, ListenerState, Piece, PlaybackFeedback, QueueMode, RequestAllocator, SilenceReason, SoundBatch, SoundOp, SoundSettings, VoiceParams, VoiceSpatial,
};
use crate::sound::sound_definitions::{ExternalVoiceEmitter, SoundDefinition, SoundEvents};
use crate::sound::sound_environment_definitions::{EnvironmentSelection, ListenerCluster};
use crate::sound::sound_ids::{MediaId, OccurrenceId, OwnerId, OwnerSlots, ProducerKind, QueueGeneration, RequestId, RoleId, WorldId};
use crate::sound::sound_media::wwise_short_id;
use crate::sound::sound_permutations::{PermutationHistory, PromotionState, SoundRandom};
use crate::sound::sound_rules::{OwnerRemoval, SoundRules};
use crate::sound::sound_scene::{PlanId, PlanWeather, PlannedAttachment, PlannedOwner, SoundPlan, SourceOwner};
use crate::sound::sound_scenery::{SoundVolume, volume_apparent_position, volume_distance};
use crate::structures::structure_bsp_constants::ClusterReference;

/// How long the world fades on retirement, milliseconds. **Editor policy
/// (spec §10.2):** retiring a world is the host closing a preview (a tab
/// closed, a scene replaced); the game has no counterpart, since its sound
/// world lives as long as the game does.
pub const WORLD_RETIRE_FADE_MS: f32 = 120.0;
/// The transition of a Wwise `StopPlayingID` the game issues, milliseconds,
/// along curve 4 (`AkCurveInterpolation_Linear`): Halo 4's wrapper
/// `0x14034C380` calls `StopPlayingID(id, 600 / interval, 4)` with the
/// interval of `0x1400BD2E0` (`dword_1421E5AD8`: 1, written only by
/// `0x1400BD610`, which only the debug console's tick-rate command
/// `0x1404ACEE0` reaches); H2AMP's `0x140349530` passes `dword_1433732DC`,
/// which its static initializer `0x140025BF0` sets to `600 /
/// dword_141888D4C` (a constant 1). The game uses it where a loop record on
/// its owner's game object (record flag `0x2000`) stops only its start's
/// playing id: the record's deletion (H4 `0x140206400`) and the no-`out`
/// stop (H4 `0x140212350` case 4). A record on its own game object takes
/// `StopAll` instead (`0x14034C1F0` / H2AMP `0x1403493A0`), which has no
/// transition.
pub const WWISE_STOP_PLAYING_ID_MS: f32 = 600.0;
/// How many recent outcomes the snapshot keeps.
const RECENT_OUTCOMES: usize = 256;
/// How fast a one-shot displaced by a class limit or the channel search
/// stops when its voice is not running (Halo 3, Reach), and always in Halo
/// 2 and ODST. The tested native stop sets the release deadline to the
/// current clock (h3-channels.md, "What eviction releases", `0x1801d1488`):
/// no fade. Halo 2's channel stop (tag test `0x42ba40`, reached from the
/// channel search `0x42bae0`) calls the source stop `0x48ff50` →
/// `0x5d38d0`, whose first act is `AIL_end_sample`: no volume ramp. ODST's
/// channel stop (Atlas tag test `0x140334070`) calls the platform stop
/// `0x140576660` → `0x1407848e0` → `0x140783900`, which marks the source
/// stopping and calls `0x140783a90`: `IXAudio2SourceVoice::Stop` (vtable
/// slot 20) with `XAUDIO2_PLAY_TAILS` (32, so only effect tails ring on),
/// then `FlushSourceBuffers` (slot 22) — no deadline and no fade request,
/// unlike Halo 3's and Reach's.
///
/// Halo CE stops at once too (`haloce_mcc_tag_test`): the channel search
/// `0x881B80` hands a won channel's incumbent to the sound delete
/// `0x886030`, which calls the platform's channel stop (table
/// `off_C5D424[0]` = `0xC5D210`, the only platform; slot +32 =
/// `0x87E770`, sound_dsound_pc.c) → `0x8810E0`. That clears the channel's
/// source and either calls `IDirectSoundBuffer::Stop` (vtable +72), or, for
/// a playing ring buffer, marks it stopping and refills the ring from the
/// write cursor with silence (`0x881190` → `0x87EE30` → `0x87EFA0`, which
/// `memset`s 0 once the source is gone). Neither path ramps the volume:
/// only the bytes the device had already committed between its play and
/// write cursors play on, a device latency rather than a game fade.
const PREEMPTION_FADE_MS: f32 = 0.0;
/// Halo 4 and H2AMP: the transition a voice killed by a Wwise playback
/// limit stops over. The game posts its impulses with no channel search of
/// its own (H4 `0x1400D0E40` → `0x1400D0EC0`, H2AMP `0x1400CDB50` →
/// `0x1400CDBD0`: emitter, `impulse_scale`, `PostEvent`; no class-limit
/// count and no stop), so the sound world never displaces a Wwise post
/// (the world's admission admits every one). The middleware's limiter
/// decides (wwise-runtime.md §6; h4-repeat.md): its kill (H4
/// `0x1413A8C10` → `0x14139F960`, H2AMP `0x1413A62C0` → `0x14139D010`)
/// stops the victim with the transition `{0 ms, curve 4}` through
/// `0x1413A2170` / `0x14139F820`: no fade. Applied by the Wwise port, not
/// here; `SoundWorld::preemption_fade_ms` returns it for these titles
/// so the rule is stated in one place.
pub const WWISE_LIMIT_KILL_TRANSITION_MS: f32 = 0.0;
/// Halo 3 and Reach: how fast a displaced voice stops when its platform voice is
/// running. The platform stop `0x1801d1488` tests the source's runtime
/// flag word (`+68`, value 8 — no definition names it) and, when set, puts
/// the release deadline 55 ms after the clock and asks the source's fade
/// effect for `55 × rate / 1000` samples (2,640 at 48 kHz; h3-channels.md,
/// h3-capacity.md "Eviction before the old source becomes idle"). That flag
/// is the source's "voice running" state: only `0x1801d183c` sets it, right
/// after `IXAudio2SourceVoice::Start` (vtable slot 19), called from the
/// voice's start (`0x1801d126c`: frequency ratio, volume, start) and its
/// resume (`0x1801d1eac`); pause (`0x1801d1e04` → `0x1801d18f0`, `Stop`),
/// the idle reset (`0x1801d15cc`) and the finish poll (`0x1801d1150`)
/// clear it. So a playing voice releases over 55 ms, and one that has not
/// started (or is paused) stops at once (`SoundWorld::preemption_fade_ms`).
///
/// Reach is the same (tag test): the channel stop `0x1400c5030` calls the
/// platform stop `0x140279510` → `0x1405bb240` → `0x1405b9ef0`, which with
/// the source's runtime flag word `+124` value 8 sets the deadline to the
/// clock + 55 and calls the voice's `SetEffectParameters` (slot 6) with
/// `{1, 55 × rate / 1000}`, else sets it to the clock. Value 8 is set only
/// after `IXAudio2SourceVoice::Start` (slot 19) in the voice start
/// `0x1405b9dd0` (frequency ratio, volume, start) and the resume
/// `0x1405b9ea0`, and cleared by the pause `0x1405ba0c0`
/// (`Stop(XAUDIO2_PLAY_TAILS)`).
pub const RUNNING_VOICE_RELEASE_MS: f32 = 55.0;
/// Reach: a speaker's line replaced by its new one (stop reason 16) stops
/// over 300 ms on the title's inverse-power curve, retiring at +301
/// (reach-speech.md: `0x1400cfe00` requests the inverse-power 300 ms stop;
/// still bound at 5,320, −64 dB and retired at 5,321 after a cancel at
/// 5,020). The curve is the voice's own ([`FadeCurve::ReachSqrt`], set at
/// its start), whose endpoints are `T` and `T + D + 1`.
pub const REACH_SPEECH_STOP_FADE_MS: f32 = 300.0;
pub use crate::sound::sound_definitions::{EXTERNAL_VOICE_CODEC, EXTERNAL_VOICE_COOKIE};
/// How many game updates a Wwise start post that failed with `delay start
/// if sound bank not loaded` (`0x1000`) waits before its fallback: H2AMP's
/// enqueue (`0x1403455F0`) stores `60 / update divisor` (`0x140025C50`:
/// `dword_141888D48` = 60 over the divisor `dword_141888D4C` = 1 at the MCC
/// rate), and the delayed-event update (`0x1403471F0`) decrements it once
/// per update (wwise.md "Dispatch" 2–3). Halo 4 stores the same count:
/// its enqueue (`halo4_tag_test` `0x140348390`) calls `0x1400BD250`,
/// `int(rate + 0.5) / divisor` with the rate `0x140846970` returning 60.0
/// (≤ 0 → 60) and the divisor `dword_1421E5AD8` = 1; its update
/// (`0x14034A050`) decrements once per update, retries when the count is a
/// multiple of `10 / divisor` (`0x1400BD2E0`) while the emitter exists,
/// and at zero posts the stored fallback if it is not `NONE`.
pub const DELAYED_POST_UPDATES: i32 = 60;
/// How many times in a row one step starts what the runs it started asked
/// for ([`SoundWorld::advance`]); a guard against a cycle.
const MOST_EFFECT_ROUNDS_PER_STEP: usize = 64;
/// How many carriers an object is followed up to its root by: more than any
/// tree the game builds has, so a cycle in a level's names ends.
const PARENT_STEPS: usize = 16;
/// The role ordinal the underwater propagation's entry and exit one-shots
/// take on the environment owner (no palette row is this one).
const PROPAGATION_CUE_ROW: u16 = u16::MAX;
/// How often a delayed post retries its event, in updates: H2AMP's update
/// retries when the remaining count is a multiple of `10 / update divisor`
/// (`dword_143373FE4`, set at `0x140025C3C`), while the emitter exists; a
/// retry that posts removes the entry (wwise.md "Dispatch" 3).
pub const DELAYED_POST_RETRY_EVERY: i32 = 10;
/// The grace counter a delayed entry raises its game object's to, at most,
/// each update it stays (H4 360 `UpdateDelayedSounds` `0x82F5EF20`: `+8 <
/// 2`; H4 MCC `0x14034A050`: `+12 < 2`, not divided by the update interval).
const DELAYED_POST_HOLD_GRACE: i32 = 2;
/// The most game updates a Halo 4 / H2AMP loop waits between a failed start
/// post and its next one ([`loop_retry_wait`]).
pub const LOOP_RETRY_WAIT_CAP: i16 = 300;
/// The game updates a Halo 4 / H2AMP loop record waits, after a start post
/// that failed, before it posts again, given its failed posts before this
/// one (`failures`). \[traced: H4 360 `update_potentially_audible_looping_sound`
/// `0x82F88998` (`+44 = +46³`, at most 300, then `+46 += 1`; a post that
/// returns nonzero zeroes both and goes to state 4), H4 MCC `0x140212350`
/// (`+0x34` / `+0x36`, `0x1402127CC`), H2AMP MCC `0x14020E020`
/// (`0x14020E49C`)\]: the cube is taken in the record's signed 16-bit words,
/// so it wraps (0, 1, 8, 27, 64, 125, 216, then 300 from 7 failures on,
/// until 32³ wraps negative); the update counts the wait down only while
/// it is positive, so a negative one is no wait.
pub fn loop_retry_wait(failures: i16) -> i16 {
    failures.wrapping_mul(failures).wrapping_mul(failures).min(LOOP_RETRY_WAIT_CAP)
}
/// The idle passes a removed owner's Wwise emitter waits, once its last
/// post has ended, before it is unregistered (a game rule, traced): H2AMP's
/// emitter loop (`0x1403471F0`) reloads the grace counter on an active
/// pass to `6 / dword_141888D4C` (static initializer `0x140025C10`; the
/// divisor is a constant 1) and decrements it once per idle pass of an
/// unpinned emitter at post count zero; it releases the emitter when the
/// counter goes negative, the **seventh** idle pass (h2amp-completion.md
/// "Idle", h2amp-passenger-release.md "Physical cleanup"). Halo 4's
/// emitter loop (`0x14034A050`, decompiled 2026-12-17) is the same: an
/// active pass stores `6 / 0x1400BD2E0()` (the update interval, 1 unless
/// the debug tick-rate command changes it), an idle pass of an unpinned
/// emitter (`+8 & 1` clear) with no post decrements it, and below zero it
/// cancels the callback cookie and unregisters the game object. A pass is
/// one sound update; one per game tick here. The cadence (traced, H4):
/// `game_frame` (`0x14013CCA0`, once per main-loop simulation frame) posts
/// message 0 with its `dt` (`0x14020B8A0`), which the audio dispatch
/// (`0x140207980`, from `sound_render` `0x1400D2440`) adds to `+648`; a
/// dispatch with time accrued runs the deferred game sound update and the
/// emitter loop once (`0x14034A050(1)`); a frame with no time posts
/// message 1, a pass with argument 0 (`0x140207D40` case 1). So one pass per frame
/// in which the game advanced: one per game tick while the frame rate keeps
/// up with the tick rate, as here.
pub const WWISE_EMITTER_IDLE_GRACE: i32 = 6;

/// The world stream lent to a loop for one call where the title draws its
/// sound randomness from one stream per
/// simulation context, the game's global seed: Halo 2's detail scheduler
/// and impulse allocator read the global random seed (`halo2_tag_test`
/// `0x467a30`), and its 18 detail emissions through 30,000 ms matched one
/// LCG stream from seed 123 with the draws in order distance, the two angle
/// draws when the distance is not zero, the allocator's pitch draw, then
/// the next period (h2-layers.md "Spacestation", `verify_h2_layers.py`).
/// That harness stubbed three draws the game makes on the same seed for
/// every accepted detail: the sound-level skip (`0x42E9F0`,
/// `sound_manager.cpp:1641`, before admission), the gain variance
/// (`0x42FBA0` → `0x42ACB0`, `sound_manager_internals.h:518`, before the
/// pitch draw at `:527`) and the permutation choice (`0x4E82D0` →
/// `0x4E8520`, after it); the engine makes all of them in that order
/// (`looping_sound_manager` tests `the_h2_detail_stream_follows_the_native_draw_order`).
/// The other titles keep a stream per owner or loop, seeded from it at
/// creation (spec §6.1 step 1): no fixture shows their interleaving. `None`
/// keeps the loop's own.
fn world_random_for<'a>(rules: &SoundRules, random: &'a mut SoundRandom) -> Option<&'a mut SoundRandom> {
    rules.shared_random.then_some(random)
}

/// How a classic voice stops when its source is lost (an owner deleted, a
/// loop record the walk no longer refreshes, a stopping loop replaced by a
/// new start, a loop culled by priority): **at once**, in every classic
/// title, as the games do. No title fades it.
///
/// - **Halo CE** (`haloce_mcc_tag_test`): deleting the object's attachment
///   loop deletes only its game record (`0x879B60`, `game_sound.c:312`:
///   `datum_delete`); the loop no record refreshes is deleted by the loop
///   update after the walk (`0x881F60`: its parity is stale), its sound's
///   location callback fails (`0x886C10`) and the sound is deleted
///   (`0x886030`: the channel stopped, no fade), the same path as a skipped
///   record's ([`LoopStop::Immediate`], `ce_refresh_attachment_activity`).
/// - **Halo 2** (`halo2_tag_test`, each read whole): deleting the object
///   deletes its looping-sound records (`0x86E130` → `0x86E010` →
///   `0x44F9A0`), nothing of the sound manager; the loop that no record
///   refreshes is deleted by `0x4F2830`, and the sound update (`0x42D6A0`
///   → tracker `0x4F0C10` fails → `0x42D490`) stops each of its track
///   sounds of kind 1–4 (a track's primary and former primaries: the main
///   and handed-over voices) at once, stop reason 3
///   (`_sound_stopped_inaudible`). Its track impulses (kind 0) play on
///   untracked (`sound_combined_halo2`, `h2_detach_track_impulses`).
/// - **Halo 3** (Ares) **and ODST** (`atlas_tag_test`, the same rules,
///   `sound_loops_halo3` module table): deleting the attachment deletes its
///   game record (`game_looping_sound_delete`, `game_sound.cpp:1163`,
///   `0x18030DFB0`); `process_looping_sounds` deletes the unrefreshed loop
///   (`looping_sound_manager.cpp:1129`, `0x18037C170`; ODST `0x140571CA0`),
///   a deleted or culled loop's tracker fails (`track_loop_track_sound`,
///   `:1967`, `0x18037EE60`), and `refresh_sounds` (`sound_manager.cpp:3349`,
///   ODST `0x140335FA0`) calls `sound_stop(…, _sound_stopped_refresh_stopped)`,
///   whose `channel_stop` → `platform_sound_source_stop` →
///   `c_sound_xaudio2_source::stop_immediately` cuts it (`sound_manager.cpp:4591`,
///   `sound_xaudio2_source_manager.cpp:265`). The 3 s fade beside it
///   (`:3384`) needs the source's `long tail` bit, which only the detail
///   tracker sets.
/// - **Reach** (`reach_tag_test`): `refresh_sounds` (`0x1400C7A10`) retires
///   a sound whose tracker failed (`0x1400C7800`; the loop's tracker
///   `0x14026E990` rejects an absent or culled loop) with
///   `0x1400CF7D0(sound, 3)` unless its source's stop-fade time (sound
///   `+136`, source `+0x68`) is positive, which then fades it over that time
///   in the source's mode (`+140`). The one writer found is the detail
///   tracker (`0x14026EF90`, which copies a detail's own fade); a loop
///   track sound's source is copied whole from the loop's (`0x14026E990`),
///   whose stop-fade time was zero for every class measured
///   (reach-expiry.md "Retire").
///
/// Halo 4 and H2AMP stop a loop by its record's game object instead
/// ([`WWISE_STOP_PLAYING_ID_MS`]).
pub const SOURCE_LOSS_STOP: LoopStop = LoopStop::Immediate;

pub use crate::sound::sound_commands::ExternalSourceBinding;

/// One run of an effect on an owner: the owner's index and the reporter's
/// instance ([`StepEventKind::EffectStarted`]'s `instance`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct EffectKey {
    owner: usize,
    instance: u32,
}

/// An effect's loop slot on its owner: the instance and the slot ordinal
/// (effect-producers.md, "Persistent loop ownership": a persistent loop
/// belongs to the live effect instance and its slot), and the event it is
/// bound to (`u16::MAX`: held for the effect's life). An event-bound slot
/// stops when its event exits ([`StepEventKind::EffectEventExited`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct EffectSlot {
    instance: u32,
    slot: u16,
    event: u16,
}

/// Permutation histories a title shares across emitters.
///
/// Halo 2 keeps one played mask per pitch range on the definition: two
/// emitters of one sound read and update the same mask, while each voice
/// keeps its own previous choice (h2-shared.md, `0x4f3b30` → `0x4e8520`;
/// a private mask per emitter mispredicted 23 of 36 choices). The other
/// titles keep the history with the selecting scope.
#[derive(Debug, Clone, Default)]
pub struct SharedHistories {
    /// Per sound path (lowercase): a played mask per pitch range.
    masks: HashMap<String, Vec<Vec<u64>>>,
    /// Per sound path (lowercase): the last choice any emitter made per
    /// pitch range, which a fresh voice starts from (h2-shared.md: "A fresh
    /// voice uses the range's previous choice").
    previous: HashMap<String, Vec<Option<u16>>>,
}

impl SharedHistories {
    /// `shared` lent to a loop controller where the title shares masks
    /// ([`SoundRules::shared_random`], [`LoopContext::shared_histories`]),
    /// else `None`. Borrows this field alone, so a context can hold it next
    /// to the world's other fields.
    fn lend<'a>(rules: &SoundRules, shared: &'a mut SharedHistories) -> Option<&'a mut SharedHistories> {
        rules.shared_random.then_some(shared)
    }

    /// The shared played mask of `sound`'s pitch range (grown as needed).
    pub fn mask(&mut self, sound: &str, pitch_range: u16) -> &mut Vec<u64> {
        let ranges = self.masks.entry(sound.to_ascii_lowercase()).or_default();
        let index = usize::from(pitch_range);
        if ranges.len() <= index {
            ranges.resize_with(index + 1, Vec::new);
        }
        &mut ranges[index]
    }

    /// Run a selection on `history` with `sound`'s shared masks in place of
    /// its own: the history's `previous` (the voice's) is untouched, its
    /// `played` masks are the definition's for the call.
    ///
    /// A voice with no previous choice of its own in a range starts from
    /// the range's (the last choice any emitter made there: h2-shared.md,
    /// "A fresh voice uses the range's previous choice"; later wraps read
    /// the voice's own, `0x4f56a1`); every choice made becomes the range's.
    pub fn with_shared<R>(&mut self, sound: &str, history: &mut PermutationHistory, choose: impl FnOnce(&mut PermutationHistory) -> R) -> R {
        let key = sound.to_ascii_lowercase();
        let last = self.previous.entry(key.clone()).or_default();
        if history.previous.len() < last.len() {
            history.previous.resize(last.len(), None);
        }
        for (own, range) in history.previous.iter_mut().zip(last.iter()) {
            if own.is_none() {
                *own = *range;
            }
        }
        let shared = self.masks.entry(key).or_default();
        std::mem::swap(&mut history.played, shared);
        let result = choose(history);
        std::mem::swap(&mut history.played, shared);
        if last.len() < history.previous.len() {
            last.resize(history.previous.len(), None);
        }
        for (range, own) in last.iter_mut().zip(history.previous.iter()) {
            if own.is_some() {
                *range = *own;
            }
        }
        result
    }
}

/// An effect the world starts itself: an animation's effect cue, a
/// footstep's effect slot (footfalls.md: the selector's effect slots are
/// created as effects, `0x14050D570`) or a device's effect the user
/// auditions. Its events come from the world's own [`EffectClock`]; the
/// effects the preview's simulation runs (attached, device edges) report
/// theirs in [`SoundStep::events`] and are never started here.
#[derive(Debug, Clone)]
struct EffectStart {
    owner: SourceOwner,
    effect: TagName,
    at: TickTime,
    /// The effect's A and B inputs: a device's current position and power
    /// (device-edges.md #6: the current values, not the desired ones).
    position: Option<f32>,
    power: Option<f32>,
    /// Where the run stands on the owner: an animation effect cue's marker
    /// (`None`: the owner's origin, as a device edge's effect runs). Its
    /// sound parts with no location of their own play there.
    marker: Option<String>,
    /// Halo 2: the owner's markers as the cue that starts it read them
    /// ([`SoundWorld::swap_cue_markers`]). The run's onsets at its start
    /// take them: the game makes the effect inside the cue's callback.
    cue_frame: Option<MarkerFrame>,
    /// Halo 2: the point a foot contact makes the effect at
    /// ([`SoundWorld::contact_runs`]).
    contact: Option<[f32; 3]>,
}

/// The locations Halo 2 gives an effect made at a point (Sapien 0x6FAF10,
/// its constant string ids 0xB8, 0x558, 0x55C, 0xBF, 0xC0 and 0xCA): all at
/// that point. The effect has no object, so any other location is made
/// nowhere (0x6FBC00).
const HALO2_POINT_LOCATIONS: [&str; 6] = ["normal", "forward", "backward", "reflection", "gravity", "up"];

/// An owner's markers by their place in its planned list.
type MarkerFrame = Vec<Option<[f32; 12]>>;

/// One owner's state this step, from `ObjectStates`. An owner not listed
/// keeps its last pose.
#[derive(Debug, Clone, PartialEq)]
pub struct OwnerPose {
    pub owner: SourceOwner,
    /// World transform (3x4: forward, left, up, origin).
    pub transform: [f32; 12],
    /// The root's sphere now (`ObjectState::sphere`): Halo CE to Reach find
    /// the source's cluster from it.
    pub sphere: BoundingSphere,
    /// `(position in PlannedOwner::markers, frame)`; only markers that
    /// exist.
    pub markers: Vec<(u16, [f32; 12])>,
    /// `(position in PlannedOwner::functions, value)`: the function's value,
    /// or NaN while it is off.
    pub functions: Vec<(u16, f32)>,
    /// `ObjectState::velocity`: 0 after a jump. The world keeps no earlier
    /// position of an owner.
    pub velocity: [f32; 3],
    /// World units a second, when something moves the owner on the ground:
    /// the gait of its foot contacts (footfalls.md "Gait": Halo 2 on run
    /// above 1.5, the native compares speed² with 2.25). `None`: the
    /// animation plays in place, and its name decides the gait
    /// ([`crate::sound::sound_scene::footstep_gait`]).
    pub speed: Option<f32>,
    /// Machines, controls: the position now (`ObjectState::device`).
    pub device: Option<f32>,
    /// Halo 2, H2A: posed by a scripted clip.
    pub scripted: bool,
}

/// What one update needs (spec §2.2 `Step`).
#[derive(Debug, Clone, Copy)]
pub struct SoundStep<'a> {
    /// The plan the positions in `owners` are of. While the world has
    /// another one, `owners` counts for transforms only where the owner
    /// exists; markers and functions wait for the next step.
    pub plan: PlanId,
    pub step: Step,
    pub listener: ListenerState,
    /// Whether the listener jumped (a camera reset, a go-to).
    pub listener_teleported: bool,
    /// Where the listener's point is this update; the world keeps the last
    /// cluster while it is in none ([`ListenerCluster::observe`]).
    pub listener_cluster: ListenerCluster,
    pub owners: &'a [OwnerPose],
    /// Every owner hidden or deleted now, sorted. One that is named here is
    /// gone by [`SoundRules::owner_removal`]; one no longer named is made
    /// anew, as the game creates an object.
    pub absent: &'a [SourceOwner],
    /// Reach: [`ReachSapienActivation::unrefreshed`]: the owners the game's
    /// sound walk does not refresh. They stay owners; their attachment loops
    /// expire on the first missed refresh and are made again on the next one
    /// ([`SoundWorld::advance`], reach-expiry.md). A step that advances no
    /// tick (a render-only pass) is no refresh and expires nothing.
    pub skipped: &'a [SourceOwner],
    /// `StartedEffects::events` of each step (`instance` is the run's
    /// number; device edges among them) and the clips' cues, in time order.
    pub events: &'a StepEvents,
    /// Halo CE: what stands in the sound's ray besides the structure
    /// (`0x40C310`). The same `Arc` as last step costs nothing.
    pub colliders: Option<&'a Arc<dyn ObjectColliders>>,
    /// Reach: the rain at the listener
    /// ([`crate::sound::sound_scene::reach_rain_amount`]). 0 elsewhere.
    pub rain: f32,
    /// The card's switches; `None`: the world finds out itself (ODST: the
    /// listener's cluster among [`PlanWeather::Odst`]; Halo 3 to Reach: the
    /// listener in the level's water, [`listener_underwater`]).
    pub raining: Option<bool>,
    pub underwater: Option<bool>,
}

/// One sound the user asks to hear, outside of what the preview's
/// simulation does ([`SoundWorld::audition`]).
#[derive(Debug, Clone, PartialEq)]
pub enum Audition {
    /// A device's motion edge: its sound, or the effect it names.
    Device { owner: SourceOwner, edge: DeviceMotionEdge },
    /// A device's power change: `activated` and `deactivated`.
    DevicePower { owner: SourceOwner, power: f32 },
    /// Turns an attachment's loop on or off, whatever its function says.
    Loop { owner: SourceOwner, attachment: u16, on: bool },
    /// A `sound` once: at the owner, or at the listener.
    Impulse { owner: Option<SourceOwner>, sound: TagReference },
}

/// Whether the listener is underwater this step (Ares `sound_manager.cpp:
/// 3246`: `listener->underwater = !splitscreen &&
/// scenario_position_underwater(listener position)`): the host's explicit
/// answer when it gives one, else whether `position` is inside one of the
/// level's water volumes (`WaterVolumes::underwater`, the same point test
/// the renderer's underwater pass uses), else dry. Only the titles with
/// [`SoundRules::underwater_propagation`] have a listener medium; the
/// others are always dry here (Halo CE's water is its fog's environment
/// pair, chosen by the environment selection).
pub fn listener_underwater(game: GameId, explicit: Option<bool>, water: Option<&crate::physics::water_physics::WaterVolumes>, position: [f32; 3]) -> bool {
    if !SoundRules::of(game).underwater_propagation {
        return false;
    }
    match explicit {
        Some(underwater) => underwater,
        None => position.iter().all(|v| v.is_finite()) && water.is_some_and(|w| w.underwater(position).is_some()),
    }
}

/// What a live request is for.
#[derive(Debug, Clone)]
enum RequestKind {
    /// One of an owner loop's requests: the owner's index and the loop's
    /// index in it.
    Loop { owner: usize, slot: usize },
    /// The environment's background loop.
    Background,
    /// A one-shot impulse at a fixed point, or following an owner's marker
    /// (its position in `PlannedOwner::markers`; `None`: the origin).
    Impulse { owner: Option<usize>, marker: Option<u16> },
}

/// What the world knows of a voice beyond its sound, for placing it: the
/// pitch range its piece plays and whether it is a loop's detail.
#[derive(Debug, Clone, Copy, Default)]
struct VoiceHint {
    pitch_range: Option<usize>,
    detail: bool,
    /// The request's own first-person bit ([`LiveRequest::first_person`]);
    /// `None`: the owner's ([`SoundWorld::is_first_person`]).
    first_person: Option<bool>,
    /// A background voice's sound scale: Reach's ambience handle scale
    /// ([`SoundWorld::background_scale`]); `None`: no scale input.
    background_scale: Option<f32>,
    /// The request's own fixed source ([`LiveRequest::untracked`]).
    untracked: Option<FixedSource>,
    /// The pitch and level its loop's track gives it
    /// ([`SoundWorld::track_voice`]).
    track: Option<crate::sound::game_sound_spatialization::TrackVoice>,
}

/// A source that no tracker moves.
#[derive(Debug, Clone, Copy, PartialEq)]
struct FixedSource {
    position: [f32; 3],
    /// The cluster the source is located in, which need not be the one
    /// holding `position` ([`SoundWorld::source_location`]); `None` in none.
    location: Option<ClusterReference>,
}

/// Where a Halo 4 / H2AMP impulse places its post, beyond its owner and marker.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct ImpulsePlacement {
    /// A detached effect location resolved at onset, or the fixed
    /// `(0, 0, 0)` from an object impulse with location bit 0
    /// (H4 `0x14020D140` / H2AMP `0x140208DD0`, read by slot 0).
    world_point: Option<[f32; 3]>,
    /// Slot 0's addition to the point after it is placed (a biped's
    /// `0.4 · (0, 0, 1)`: H4 `0x1402036D0`, H2AMP `0x1401FF2F0`;
    /// `sound_combiners::impulse_raise`).
    raise: [f32; 3],
    /// The post's first-person bit (request flag `0x800`): H4
    /// `0x140204BC0(object, 1)` / H2AMP `0x140200800` for a `snd!`, 0 for a
    /// combiner's pick (`sound_combiners::impulse_first_person`); `None`:
    /// the owner's ([`SoundWorld::is_first_person`]).
    first_person: Option<bool>,
}

/// A one-shot that the game posts through the object impulse (H4
/// `0x14020D230`, H2AMP `0x140208ED0`): its producer's inputs to the
/// impulse's location and first-person bit ([`SoundWorld::object_impulse_placement`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct ObjectImpulse {
    /// A combiner's pick: posted with first-person 0 and located by entry
    /// 0's sound (`entry_world_point`), not by the posted sound.
    combiner: bool,
    /// The producer passes marker `NONE` and the point `(0, 0, 0)` (the
    /// sweetener producers: H4 `off_1421E5978`), so location bit 0 puts the
    /// post at the world origin. Otherwise the point is the marker's
    /// node-local one, which the preview does not have.
    origin_point: bool,
    /// For a combiner: entry 0's sound sets location bit 0
    /// (`sound_combiners::CombinerEntries::first_ignores_node_transform`).
    entry_world_point: bool,
}

/// A device sound's object impulse ([`SoundWorld::device_impulse`]): the
/// device sound helper (H4 `0x140F2BE40`, H2AMP `0x140F2B350`) passes
/// marker `NONE` and the point `(0, 0, 0)`, so location bit 0 puts the
/// post at the world origin. `None` outside Halo 4 / H2AMP.
fn device_object_impulse(rules: &SoundRules) -> Option<ObjectImpulse> {
    rules.object_impulse_traced.then_some(ObjectImpulse { combiner: false, origin_point: true, entry_world_point: false })
}

#[derive(Debug, Clone)]
struct LiveRequest {
    kind: RequestKind,
    role: RoleId,
    sound: Arc<SoundDefinition>,
    /// A detail's offset from its owner, world units.
    offset: Option<[f32; 3]>,
    /// Where it plays when it has no owner (an impulse left behind).
    position: [f32; 3],
    started: bool,
    /// The session decides whether an interrupted animation cue already began.
    /// Until it answers, the world must not readmit this request from media wait.
    cancel_before_start: bool,
    /// A loop's request (kept, never expired) rather than a one-shot.
    persistent: bool,
    /// It holds a logical channel in the title's admission
    /// ([`sound_admission`]). A persistent loop without one is virtual: it
    /// holds no session voice ([`Self::held`]) and asks again on every
    /// update ("a loop stays virtual and asks again on its next refresh");
    /// a displaced one gave its voice up ([`SoundWorld::displace`]).
    channel: bool,
    /// The effect run that started it (a one-shot an effect cancellation
    /// drops while it waits: effect-cadence.md, "One-shot starts and
    /// cancellation").
    effect: Option<EffectKey>,
    /// A persistent loop refused a voice by its class's per-tag limit: it
    /// keeps its logical state and is silent until it is admitted again
    /// (reach-competition.md).
    culled: bool,
    /// Which run of its role a one-shot is (an animation cue's clip
    /// generation and lap, an effect event's run and cycle;
    /// [`OccurrenceId`]).
    occurrence: Option<OccurrenceId>,
    /// The pitch range its first piece plays (Reach's distance chain has a
    /// pitch-range level, `reach_distance_parameters`); `None` unknown.
    pitch_range: Option<usize>,
    /// The session reported it waiting on this recording
    /// (`PlaybackFeedback::Pending`): it gave its channel back and is a
    /// candidate again only once the recording is ready (readiness before
    /// admission, [`SoundWorld::media_ready`]).
    awaiting: Option<MediaId>,
    /// A persistent loop that has never held a channel: its start is held
    /// here instead of sent, so the session never gives a silent voice a
    /// physical source (a gain-0 `Start` would hold one: Halo 2's 384
    /// sources, Halo 3's per-encoding pools). It is sent on re-admission
    /// ([`SoundWorld::readmit`]); what the controller asks of the request
    /// meanwhile is folded in ([`SoundWorld::route`]).
    held: Option<Box<HeldLoopStart>>,
    /// A loop voice the world stopped (admission took its channel, Reach's
    /// per-tag cull) that is not a track's main voice: its `Cancel` is
    /// sent and it waits only for its `Ended` to reach its controller. It
    /// is never readmitted or ranked again.
    retired: bool,
    /// World time at which an inaudible voice stops, in milliseconds.
    /// CE fades to zero ([`SoundWorld::update_ce_audibility`]); Halo 2 / 3
    /// stop at the −64 dB floor ([`SoundWorld::update_inaudible_fades`]).
    /// `None` while audible.
    inaudible_until_ms: Option<f64>,
    /// The track's authored gain applies to every piece of the request,
    /// including pieces drawn after its initial queue has been submitted.
    track_gain_db: f32,
    /// The sound's source gain, dB: the `sound +32` the channel walk adds
    /// to the inaudible fade (`halo2_tag_test` `0x4342C0`;
    /// [`crate::sound::sound_range_halo2::inaudible_floor_offset_ms`]).
    /// Sound creation copies the request's source into the sound from
    /// `+24` (`0x42FBA0`), so `+32` is the source's gain (`s_sound_source
    /// +8`; Ares `sound->source.gain_db`), the producer's: not the random
    /// gain draw, the definition's additional gain or a track's gain
    /// (those sum into `+156`), nor the permutation's. A one-shot's is the
    /// producer's extra gain ([`ImpulseRequest::gain_db`]; `0x457C20`
    /// writes 0). A loop's track and detail sounds copy the loop's source
    /// (`0x4F2010`, `0x4F1440`), whose gain `0x44FBC0` sets to 0 for an
    /// object's record (record type 1–3); a type-0 (unattached) record's
    /// is its `+24`, which `0x44F8D0` creates at 0. So 0 for a loop's
    /// sounds, plus a detail's gain on Halo 3 / ODST
    /// ([`loop_sound_source_gain_db`]).
    source_gain_db: f32,
    /// Halo 3 / ODST: a loop's track impulse (an overlap voice: a
    /// transition, or `in` / `out` under the track's fade flags, created as
    /// `_sound_impulse` with the loop track tracker;
    /// [`crate::sound::sound_loops_halo3::LoopVoiceKind::TrackImpulse`]).
    track_impulse: bool,
    /// The source of a loop's sound that no tracker moves; `None` while
    /// tracked:
    /// - Halo 3 / ODST: a track impulse whose tracker gave up (Ares
    ///   `sound_track_and_update` sets `_sound_stop_tracking_bit`, so
    ///   `refresh_sound` never calls the tracker again and the sound keeps
    ///   the source the tracker last copied from the loop,
    ///   `sound_manager.cpp:1730–1739, 3339`; ODST `0x140335D70`, sound
    ///   `+4 |= 0x20`): the loop's at that update;
    /// - a detail left by its deleted loop, and Halo CE's delayed one;
    /// - Halo 2 to Reach: a background loop's detail, which plays from the
    ///   point its start took from the listener
    ///   ([`SoundWorld::background_detail_has_a_point`]);
    /// - a one-shot whose object is gone, and Halo CE's delayed one: the
    ///   source it had.
    untracked: Option<FixedSource>,
    /// The source an object impulse's tracker wrote last
    /// ([`SoundWorld::track_object_impulses`]), which it keeps once the
    /// tracker fails.
    tracked: Option<FixedSource>,
    /// Halo 4 / H2AMP: the request's own first-person bit, read by
    /// placement in place of the owner's ([`ImpulsePlacement::first_person`]:
    /// a combiner's pick is never first-person; an object impulse's bit is
    /// the game's playerness query). `None`: the owner's.
    first_person: Option<bool>,
    /// Halo 4 / H2AMP: what slot 0 adds to the request's point after it is
    /// placed ([`ImpulsePlacement::raise`]); zero for everything else.
    impulse_raise: [f32; 3],
}

impl LiveRequest {
    fn new(kind: RequestKind, role: RoleId, sound: Arc<SoundDefinition>, offset: Option<[f32; 3]>, position: [f32; 3], persistent: bool) -> Self {
        LiveRequest {
            kind,
            role,
            sound,
            offset,
            position,
            started: false,
            cancel_before_start: false,
            persistent,
            channel: true,
            effect: None,
            culled: false,
            occurrence: None,
            pitch_range: None,
            awaiting: None,
            held: None,
            retired: false,
            inaudible_until_ms: None,
            track_gain_db: 0.0,
            source_gain_db: 0.0,
            track_impulse: false,
            untracked: None,
            tracked: None,
            first_person: None,
            impulse_raise: [0.0; 3],
        }
    }

    /// Leave a one-shot at `source` with no owner to follow.
    fn detach(&mut self, source: FixedSource) {
        self.kind = RequestKind::Impulse { owner: None, marker: None };
        self.position = source.position;
        self.untracked = Some(source);
        self.tracked = None;
    }
}

/// Controller pieces carry the recording gain. Add the component gain
/// exactly once as each piece leaves the controller for the mixer.
fn apply_loop_gain(pieces: &mut [Piece], gain_db: f32) {
    if gain_db != 0.0 {
        for piece in pieces {
            piece.gain_db += gain_db;
        }
    }
}

/// The source gain (`sound->source.gain_db`, dB) of a sound a loop
/// creates: what the inaudible fade's stop test adds to the fade
/// ([`SoundWorld::update_inaudible_fades`]). `detail`: the sound is one of
/// the loop's details; `emitted_gain_db`: the gain its
/// [`LoopEmit::Start`] carries, which for a detail is the detail's `gain`
/// (`LoopingSoundController::update_details`; Halo 3 and ODST have no
/// edition mute or layers to change it).
///
/// - **The loop's source gain is 0 dB** for every loop on an object.
///   Halo 2: `0x44FBC0` gives a record of type 1–3 (object, impact,
///   effect) `0.0` (`dword_BA6C10`) and a type-0 (unattached) record its
///   `+24`, which its only creator `0x44F8D0` sets to `0.0` (no object:
///   type 0, `+24 = 0`, cluster `+28 = −1`, background palette `+30 =
///   −1`); that creator's unattached callers (`0x457D20` ← the script
///   start `0x455BF0`, the main-menu music `0x7273A9`, the interface
///   sounds `0x7303EB`) write nothing else there. Halo 3: Ares
///   `game_looping_sound_get_source` (`game_sound.cpp`, `0x18030E670`)
///   takes `get_additional_gain_db`: `k_maximum_sound_gain_db` (0 dB)
///   unless unattached, an unattached loop's `additional_gain_db`, unity at
///   creation (`game_sound.cpp:1153`) and moved only by the background
///   tracker (`game_sound.cpp:2611–2621`), whose loops are the
///   environment's ([`RequestKind::Background`]: that gain is apart, in
///   [`SoundWorld::ambience_gain_db`], since it moves). ODST
///   the same (`atlas_tag_test`): `game_looping_sound_get_source`
///   `0x1404B2350` (called by the refresh `0x1404BBE70`) writes the
///   source's `+8` gain from the record's `+20` when the record's type
///   (`+3`) is 0 (unattached), else `dword_140FE66B0` (`0.0`); the
///   unattached start `0x1404BBBF0` (no object) sets type 0 and `+20 =
///   0.0`; only the background tracker `0x1404B5200` moves it (`−64`,
///   `dword_140FE66B4`, on a loop it starts at `0x1404B5EBF`, then
///   `expf` → interpolate → `0x14055DAB0` back into `+20` at
///   `0x1404B5F1F` / `0x1404B623B`).
/// - **Track sounds copy the loop's source** (Halo 2 `0x4F2010`; Ares
///   `looping_sound_manager.cpp:1836`): 0 dB.
/// - **Details**: Halo 2 copies the loop's source unchanged (`0x4F1440`
///   copies the source block at `+12`, no gain added): 0 dB. Halo 3 adds
///   the detail's gain (Ares `detail_sound_build_impulse_definition`,
///   `looping_sound_manager.cpp:2222`, `0x18037E380`); ODST the same
///   (`atlas_tag_test` `0x1405700A0`: source `+8` (`a3 + 20`) += detail
///   `+28`).
/// - Reach and the others have no inaudible fade
///   ([`SoundRules::inaudible_fade`]): 0.
fn loop_sound_source_gain_db(game: GameId, detail: bool, emitted_gain_db: f32) -> f32 {
    match game {
        GameId::Halo3 | GameId::Halo3Odst if detail && emitted_gain_db.is_finite() => emitted_gain_db,
        _ => 0.0,
    }
}

/// A virtual loop's start, not yet sent ([`LiveRequest::held`]).
#[derive(Debug, Clone)]
struct HeldLoopStart {
    voice: VoiceParams,
    generation: QueueGeneration,
    pieces: Vec<Piece>,
    /// The last control gain the controller asked for, applied right after
    /// the start.
    gain_db: Option<f32>,
}

/// A one-shot held before admission because its recording is not ready
/// (readiness before admission: reach-channels.md "Reach chooses among
/// channels of the requested encoding only, after media becomes ready";
/// reach-impulses.md #1 "readiness, then owner and tag limits, then the
/// global pool"; #6 "a pending request does not occupy a match slot";
/// h3-channels.md "a missing or pending recording must not evict a ready
/// incumbent"). It takes no channel and evicts nothing; when the recording
/// is ready it asks admission at that moment and starts, or is refused.
/// A ready one-shot can also wait for a channel or a cue cancellation.
#[derive(Debug, Clone)]
struct HeldStart {
    request: RequestId,
    role: RoleId,
    /// The owner, for admission's per-object counts.
    owner: Option<usize>,
    /// When it was due (its travel delay included).
    at: TickTime,
    voice: VoiceParams,
    piece: crate::sound::sound_commands::Piece,
    live: LiveRequest,
    /// ODST: its recording is ready but admission found no channel; it
    /// stays eligible and asks again each update
    /// ([`SoundRules::exhaustion_keeps_eligible`]).
    channel_wait: bool,
    /// Admission depends on an outgoing animation cue's start or end
    /// feedback. This wait does not use the class's cache-miss budget.
    cancel_wait: bool,
}

enum AdmissionError {
    Refused(StopReason),
    AwaitingCueCancel,
}

/// Where an owner's animation cues stand: the clip they come from, its
/// generation and the lap within it (animation-sync.md "Terminal and loop
/// behavior": a loop finishes its outgoing interval and begins a new
/// generation at the loop frame; host-owners.md #9: a replaced clip's
/// delayed occurrences are rejected).
#[derive(Debug, Clone, Default)]
struct CueTrack {
    /// The supplying graph (lowercase) and clip of the last cue.
    clip: Option<(String, u16)>,
    /// Bumped when the clip is replaced or the timeline seeks.
    generation: u32,
    /// The pass through the clip within the generation.
    lap: u32,
    /// The last crossed `(frame, row)` of this lap: a crossing at or before
    /// it (after it, playing backward) is the next lap's.
    last: Option<(u16, u16)>,
}

impl CueTrack {
    /// The occurrence of a crossing of row `index` at `frame` of `clip`,
    /// advancing the track: a new clip starts a new generation at lap 0
    /// (`replaced` is then true when a previous clip was playing), a
    /// crossing that does not move past the last one starts the next lap.
    fn cross(&mut self, clip: (String, u16), frame: u16, index: u16, reverse: bool) -> (u32, u32, bool) {
        let mut replaced = false;
        if self.clip.as_ref() != Some(&clip) {
            if self.clip.is_some() {
                self.generation = self.generation.wrapping_add(1);
                replaced = true;
            }
            self.clip = Some(clip);
            self.lap = 0;
            self.last = None;
        } else if let Some(last) = self.last {
            let at = (frame, index);
            let wrapped = if reverse { at >= last } else { at <= last };
            if wrapped {
                self.lap = self.lap.wrapping_add(1);
            }
        }
        self.last = Some((frame, index));
        (self.generation, self.lap, replaced)
    }

    /// The timeline jumped: a new generation (nothing of the old one
    /// carries over).
    fn seek(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        self.lap = 0;
        self.last = None;
    }

    /// The clip wrapped to its loop frame (a host's explicit wrap edge).
    fn wrap(&mut self, clip: (String, u16)) {
        if self.clip.as_ref() == Some(&clip) {
            self.lap = self.lap.wrapping_add(1);
            self.last = None;
        } else {
            if self.clip.is_some() {
                self.generation = self.generation.wrapping_add(1);
            }
            self.clip = Some(clip);
            self.lap = 0;
            self.last = None;
        }
    }
}

/// A Wwise start post that failed with `delay start if sound bank not
/// loaded` set, waiting to retry (wwise.md "Dispatch" 2–3; see
/// [`DELAYED_POST_UPDATES`]). A loop's entry is not its loop's start: the
/// loop retries on its own ([`WwiseLoop::retry`]).
///
/// The entry holds the game object the failed post was made on
/// ([`WwisePost::emitter`]) and nothing else of the loop \[traced: H4 360
/// `Sound::AddDelayedSound` `0x82F5F100` stores the emitter handle, the
/// event and the fallback, count 30 (MCC 60); `UpdateDelayedSounds`
/// `0x82F5EF20` (MCC `0x14034A050`) retries on that handle while it exists
/// and keeps it alive (`+8` raised to at most 2 each update the entry
/// stays, an unpinned emitter); `game_looping_sound_delete_internal`
/// `0x82F89A38` and the loop's stop touch no entry\]: so its retries and
/// its expiry fallback post on that game object even after the loop moved
/// to a new one, and they outlive the loop's stop and its record.
#[derive(Debug, Clone)]
struct DelayedPost {
    /// The post to retry (its `event` is the attempted event).
    post: WwisePost,
    /// The sound's fallback event, posted when the countdown expires.
    fallback: Option<String>,
    /// Updates left.
    countdown: i32,
    /// A retry in flight: the entry waits for its outcome.
    pending: Option<RequestId>,
}

/// A Halo 2 `combine all 3d playback` loop instance's part in the loop
/// its instances share ([`SoundWorld::combines`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum Combined {
    /// Not combined: the loop is the instance's own.
    #[default]
    No,
    /// Runs the shared loop: its controller and voices are every
    /// instance's.
    Host,
    /// Refreshes the shared loop: it adds its speaker gains to the host's
    /// voice and runs nothing of its own.
    Member,
}

/// What the record walk found for one attachment this update, for its
/// activity rule ([`SoundWorld::refresh_attachment_activity`]).
#[derive(Debug, Clone, Copy)]
struct ActivityWalk {
    /// The walk skipped the whole owner (Halo 3 / ODST: the host's
    /// `skipped`).
    missed: bool,
    /// The walk refreshes the attachment ([`SoundWorld::attachment_refreshes`]).
    in_range: bool,
    /// Halo 2: the record's walk on its state byte.
    h2_walk: Option<sound_combined_halo2::H2Walk>,
}

/// One live loop on an owner.
#[derive(Debug, Clone)]
struct OwnerLoop {
    /// The attachment's ordinal (or an effect slot's).
    ordinal: u32,
    producer: ProducerKind,
    looping: Arc<LoopingSoundDefinition>,
    controller: LoopingSoundController,
    /// Its marker's position in `PlannedOwner::markers`; `None`: the
    /// owner's origin.
    marker: Option<u16>,
    /// The positions in `PlannedOwner::functions` of its scale function and
    /// of the function its alternate loop plays by; `None`: always on, and
    /// no alternate (an effect's loop has neither).
    primary: Option<u16>,
    secondary: Option<u16>,
    /// An effect loop's run and slot, to stop it when that run ends.
    effect: Option<EffectSlot>,
    /// The scale an effect loop slot plays at: an event-bound slot takes
    /// its run's A scale, an unbound one 1 (effect-producers.md #8: "Bound
    /// rows used effect scale A (0.375 here); unbound rows used 1"). `None`
    /// for an attachment loop (its scale function decides).
    fixed_scale: Option<f32>,
    stopping: bool,
    /// Held back before its start by a gate that is not open yet (an
    /// inactive scale function, a Halo CE marker that does not resolve);
    /// re-tested every update. Nothing of it plays while it waits.
    waiting: Option<SilenceReason>,
    /// Its part in a shared `combine all 3d playback` loop, decided when
    /// it starts ([`SoundWorld::join_combined`]).
    combined: Combined,
}

/// One live Wwise loop on an owner (Halo 4 / H2AMP). The classic
/// controller does not run: the loop's first track names Wwise events
/// (native.md §2, H4 `0x140212350` / H2AMP `0x14020E020`): the start posts
/// the track's `in` sound's event (reference +24), else its `loop`'s (+40);
/// the stop posts its `out`'s (+56) on the same emitter. The Wwise runtime
/// decides what the events do (`wwise-execution.md`).
#[derive(Debug, Clone)]
struct WwiseLoop {
    ordinal: u32,
    producer: ProducerKind,
    looping: Arc<LoopingSoundDefinition>,
    marker: Option<u16>,
    /// An effect loop's run and slot, to stop it when that run ends.
    effect: Option<EffectSlot>,
    /// The start event's post, while it lives.
    playing: Option<RequestId>,
    /// The stop event's post, while it lives.
    stopping_post: Option<RequestId>,
    stopping: bool,
    /// The loop parameters last sent to the emitter: `looping_scale` and
    /// `looping_sound_speed` (wwise.md "Loop updates"); `None` before the
    /// first update.
    sent: Option<WwiseLoopParameters>,
    /// Held by its activity gate (an attachment whose scale or `turn off
    /// with` function is inactive: an empty vehicle): nothing is posted
    /// until it opens (producer-state.md "H4 and H2AMP": empty → no event,
    /// occupied → `in`, empty again → `out`).
    waiting: bool,
    /// Its start post failed or ended while the loop was still wanted: the
    /// game updates left before it posts the start again (H4 360
    /// `update_potentially_audible_looping_sound` `0x82F88998`, H4
    /// `0x140212350`, H2AMP `0x14020E020`; [`SoundWorld::wwise_post_ended`]).
    /// A failed post (the native post returned 0: state 6) posts again
    /// `2 +` [`loop_retry_wait`] updates later: the next update deletes the
    /// game object (state 6 → 2), the wait is counted down (unless the
    /// definition is `don't delay retries!`), then the record makes a new
    /// game object and posts. A start that posted and then went inactive
    /// posts again three updates after it ended: the update that finds it
    /// inactive (state 4 → 5), the next (5 → 2), then the post. The preview
    /// learns of a failure from the session's report, not at the post, so
    /// it counts from the report; a start the event cooldown blocks fails
    /// at the post ([`SoundWorld::event_cooldown_post`]). `None` otherwise.
    ///
    /// A failed post's game object is released (case 6: `DeleteSoundEmitter`
    /// on its own, or the owner's handle dropped, H4 360 `0x82F88998`), so
    /// the retry posts on a new one; an ended start keeps it (case 5 → 2
    /// releases only on a playerness change).
    retry: Option<u32>,
    /// The update ([`SoundWorld::marker_counter`]) the retry was armed in:
    /// that update does not count it down (the game's record changes state
    /// at the post and counts from the next update).
    retry_armed_at: i32,
    /// Its failed start posts since the last one that posted (record `+46`,
    /// MCC `+0x36`): [`loop_retry_wait`]'s exponent. A post that posts zeroes
    /// it; here, a start that ends other than by failing.
    failures: i16,
    /// Whether the game object its start posted on was registered as a
    /// player (H4 `0x140212350`: record flag `0x4000` from `0x140349B10`
    /// at each start; H2AMP `0x14020E020` the same): the playerness-change
    /// release tests it (`sound_wwise_emitters` module doc).
    player_object: bool,
    /// Updates a loop held by the playerness-change release waits before
    /// its gate may post the start again (H4 `0x140212350`: the `out`
    /// update goes to state 5; the next update's case 5 goes back to state
    /// 2 and releases the game object; the update after allocates the new
    /// one and posts the start: two updates after the `out`). 0 otherwise.
    restart_wait: u8,
}

/// The game parameters a Wwise loop's update sends its emitter (H4
/// `0x140212350`, H2AMP `0x14020E020`). The scale goes to every loop (1
/// without a scale input; `None` only for an attachment's function while it
/// is off, or before the owner's first pose); the speed
/// `Implicit speed RPTC` (`sound_wwise_emitters` module doc).
///
/// `looping_alternate` is not among them: only an impact's loop is ever sent
/// it (H4 Sapien `0x1406219B0`, H2AMP Sapien `0x14061F850`, case `0x1E`).
#[derive(Debug, Clone, Copy, PartialEq)]
struct WwiseLoopParameters {
    scale: Option<f32>,
    /// `None` unless the definition is `Implicit speed RPTC` and the loop is
    /// an attachment's (H4 `0x140212350` case 4).
    speed: Option<f32>,
}

/// What the world remembers of a Wwise post it made.
#[derive(Debug, Clone)]
struct WwisePost {
    owner: usize,
    marker: Option<u16>,
    role: RoleId,
    /// The producing cue or effect occurrence, shared by all posts of it.
    occurrence: Option<OccurrenceId>,
    sound: Arc<SoundDefinition>,
    /// The sound's `fallback event`, posted once if the session reports the
    /// event unknown.
    fallback: Option<String>,
    persistent: bool,
    /// The Wwise loop slot this post starts (`in`) or stops (`out`).
    wwise_loop: Option<usize>,
    /// The event posted (a delayed retry posts it again).
    event: String,
    /// Wwise returned a playing ID for this attempt, independent of media.
    posted: bool,
    /// A post of the delayed queue ([`DelayedPost`]): a retry, whose
    /// failure leaves the entry counting down, or the expiry's fallback.
    /// Either is a raw `Sound::PostEvent` (H4 360 `UpdateDelayedSounds`
    /// `0x82F5EF20`, MCC `0x14034A050` → `0x14034A6C0`): it never queues
    /// again, tries no fallback and is no loop's start.
    delayed: bool,
    /// The external source the post binds (an `is external source` sound);
    /// a retry of the same post binds the same variant.
    external: Option<ExternalSourceBinding>,
    /// A loop's stop (`out`) post: the stop helper (H4 `0x1402050D0`,
    /// H2AMP `0x140200D10`) tries the stored fallback at once when the post
    /// fails and never queues a delayed start (wwise.md "Dispatch" 4).
    stop: bool,
    /// An object impulse or detached effect's placement: kept by reposts.
    placement: ImpulsePlacement,
    /// The game object the post went to, set when it is posted
    /// ([`SoundWorld::post_event`]). A post that already names one (a
    /// fallback or a delayed retry of an earlier post) goes to that one
    /// rather than to its loop's current game object: the game posts both
    /// on the emitter handle the first post used (H4 360 `SoundPostEvent`
    /// `0x82F816F8`, `UpdateDelayedSounds` `0x82F5EF20`).
    emitter: Option<OwnerId>,
}

/// One of an owner's attachments as the plan's tables resolve it, so no
/// update looks a tag up by its name.
#[derive(Debug, Clone, Default)]
struct AttachedLoop {
    /// `None`: the plan has no such loop.
    looping: Option<Arc<LoopingSoundDefinition>>,
    /// The loop's own maximum distance
    /// ([`crate::sound::game_sound_spatialization::loop_distance_bounds`]).
    maximum: f32,
}

#[derive(Debug, Clone)]
struct WorldOwner {
    audition_loops: HashMap<u32, bool>,
    id: OwnerId,
    planned: Arc<PlannedOwner>,
    /// By position in `PlannedOwner::attachments`.
    attached: Vec<AttachedLoop>,
    transform: [f32; 12],
    /// The root's sphere as last posed; before the first pose a point at the
    /// owner's origin.
    sphere: BoundingSphere,
    /// By position in `PlannedOwner::markers`: the marker's frame, `None`
    /// where the pose gave none (Halo CE: the model lacks the marker; the
    /// others get node zero or the origin, [`crate::sound::sound_scene::PlannedMarker::at`]).
    markers: Vec<Option<[f32; 12]>>,
    /// By position in `PlannedOwner::functions`: the value, NaN while the
    /// function is off.
    functions: Vec<f32>,
    /// The attachments (positions in its list) that wait for the first pose
    /// ([`SoundWorld::start_unstarted`]).
    unstarted: Vec<usize>,
    /// A pose with this plan's positions has arrived. Until then nothing is
    /// known of the owner's functions and markers, and a loop that needs one
    /// waits.
    posed: bool,
    velocity: [f32; 3],
    /// Posed by a scripted clip ([`OwnerPose::scripted`]).
    scripted: bool,
    /// Slots stay put while any of a loop's requests is live; a finished
    /// loop frees its slot (`None`) for reuse.
    loops: Vec<Option<OwnerLoop>>,
    /// Halo 4 / H2AMP loops (the classic `loops` stay empty for them);
    /// a finished loop frees its slot.
    wwise_loops: Vec<Option<WwiseLoop>>,
    /// Per sound path: the impulse selector's history.
    histories: HashMap<String, PermutationHistory>,
    random: SoundRandom,
    present: bool,
    /// Diagnostics already recorded for this owner (each once).
    noted: HashSet<String>,
    /// The last requested device power, clamped to `0..=1` (`None`: none
    /// requested yet, taken as zero).
    device_power: Option<f32>,
    /// The device's position as last posed, clamped to `0..=1` (`None`: not
    /// posed yet): the A input of an auditioned cue's effects
    /// (device-edges.md "H4 and H2AMP": effects get the **current**
    /// position and the power).
    device_position: Option<f32>,
    /// Its animation cues' clip, generation and lap.
    cues: CueTrack,
    /// How many times each effect run's event part fired (the lap of its
    /// [`OccurrenceId`]), by `(instance, event, part)`.
    effect_laps: HashMap<(u32, u16, u16), u32>,
    /// Reach: its attachment loops expired on a missed refresh
    /// ([`SoundStep::skipped`]); the next refresh recreates them.
    lapsed: bool,
    /// Reach and Halo 2: the attachments (by ordinal) the emitter walk
    /// does not refresh ([`SoundWorld::attachment_refreshes`]), each with
    /// whether its loop was running when it went out of range (it re-enters
    /// with the re-entry fade) or never started (it starts normally).
    /// Halo 2 decides the return by the record's state byte instead
    /// (`h2_records`). Halo CE (no range stop): the attachments the record
    /// walk skipped on the last update, with `true` for a record that has
    /// never been reached (stamp NONE, so its first refresh is a start)
    /// ([`SoundWorld::ce_refresh_attachment_activity`]).
    out_of_range: HashMap<u32, bool>,
    /// Halo CE, Halo 2, Reach, Halo 3 and ODST: the attachments (by
    /// ordinal) whose running loop took the stop refresh because its record
    /// went inactive while refreshed ([`SoundWorld::refresh_attachment_activity`];
    /// Halo CE [`SoundWorld::ce_refresh_attachment_activity`], which also
    /// marks a running loop deleted because the walk skipped its record);
    /// the loop is created again, as a start, when the record is active
    /// and refreshed again.
    activity_stopped: HashSet<u32>,
    /// Halo 2: the record walk's verdict on each held effect record (by
    /// loop slot) at the last game update, read by its range gate between
    /// updates (`sound_combined_halo2::H2EffectVerdict`).
    h2_effect_verdicts: HashMap<usize, sound_combined_halo2::H2EffectVerdict>,
    /// Halo 2: the record walk's state of each looping-sound record of the
    /// owner (`+2` and the refreshed flag, `sound_range_halo2` §4), by
    /// which a returning record refreshes as a start or a continue
    /// (`sound_combined_halo2::H2Records`).
    h2_records: sound_combined_halo2::H2Records,
    /// The owner's speed ([`OwnerPose::speed`]), as last posed.
    speed: Option<f32>,
    /// Halo 4 / H2AMP, after the owner's removal: the effect runs (by
    /// instance) whose loops play on detached until the host reports the
    /// run's end (H4 `0x140E411F0` → `0x140370D10` detaches an attached
    /// effect; `sound_wwise_emitters` module doc, "An effect outliving its
    /// owner"). Halo 3 / ODST / Reach the same for one update: a classic
    /// effect loop plays on until the run's `EffectEnded` from its last
    /// update ([`SoundWorld::remove_owner`]).
    detached_effects: HashSet<u32>,
    /// The effect runs (by instance) whose start or onsets reached this
    /// owner and that have not ended: at the owner's removal, under a
    /// title whose rule runs them on ([`SoundRules::owner_removal`] is not
    /// `Cancel`), they join [`Self::detached_effects`] so the onsets of
    /// their last update and their end find this owner
    /// ([`SoundWorld::handle_event`]).
    effect_runs: HashSet<u32>,
}

impl WorldOwner {
    /// Put a loop in the first free slot; its index.
    fn add_loop(&mut self, l: OwnerLoop) -> usize {
        match self.loops.iter().position(Option::is_none) {
            Some(i) => {
                self.loops[i] = Some(l);
                i
            }
            None => {
                self.loops.push(Some(l));
                self.loops.len() - 1
            }
        }
    }
}

/// A marker the plan did not list: it has no frame, so what plays there
/// plays at its owner's origin.
const UNLISTED_MARKER: u16 = u16::MAX;

/// A cue that reads its owner's markers where they stood as its tick began
/// (Halo 2, [`SoundWorld::swap_cue_markers`]): a sound or an effect cue.
fn is_posed_cue(kind: &StepEventKind) -> bool {
    use crate::game::world_clock::AnimationCueTable;
    matches!(kind, StepEventKind::AnimationCue { table: AnimationCueTable::Sound | AnimationCueTable::Effect, .. })
}

/// The world origin of a 3x4 frame.
fn origin_of(frame: &[f32; 12]) -> [f32; 3] {
    [frame[9], frame[10], frame[11]]
}

impl WorldOwner {
    /// The frame of the marker at `position`; `None` when it has none now.
    fn marker_frame(&self, position: u16) -> Option<&[f32; 12]> {
        self.markers.get(usize::from(position))?.as_ref()
    }

    /// The position of the marker called `name` in the owner's list: the
    /// marker of an animation cue or an effect's location, which name
    /// theirs. `None` for an empty name, the origin;
    /// [`UNLISTED_MARKER`] for a name the plan did not list.
    fn marker_position(&self, name: &str) -> Option<u16> {
        if name.is_empty() {
            return None;
        }
        let listed = self.planned.markers.iter().position(|m| m.name.eq_ignore_ascii_case(name));
        Some(listed.and_then(|position| u16::try_from(position).ok()).unwrap_or(UNLISTED_MARKER))
    }

    /// Whether the model lacks the marker at `position` or shows it no
    /// longer: what a Halo CE loop and an effect's loop do not start on.
    /// Every other sound of such a marker plays at the frame the plan gives
    /// it, or at the origin ([`crate::sound::sound_scene::PlannedMarker::at`]).
    fn marker_lost(&self, position: u16) -> bool {
        let Some(planned) = self.planned.markers.get(usize::from(position)) else { return true };
        if planned.name.is_empty() {
            return false;
        }
        planned.at.as_ref().is_none_or(|at| at.marker.is_none()) || (self.posed && self.marker_frame(position).is_none())
    }

    /// The name of the marker at `position`, for a record.
    fn marker_name(&self, position: u16) -> &str {
        self.planned.markers.get(usize::from(position)).map_or("", |m| &m.name)
    }

    /// The value of the function at `position` while it is on.
    fn function(&self, position: u16) -> Option<f32> {
        self.functions.get(usize::from(position)).copied().filter(|v| v.is_finite())
    }

    /// The name of the function at `position`, for a record.
    fn function_name(&self, position: u16) -> &'static str {
        self.planned.functions.get(usize::from(position)).map_or("", |f| f.as_str())
    }

    /// The object that carries it, for a variant's child or a held weapon:
    /// the two kinds the game attaches to their parent when it makes them.
    /// A placement the scenario attaches to another object is not carried
    /// in this sense.
    fn carrier(&self) -> Option<ObjectIndex> {
        match self.planned.origin {
            Some(ObjectOrigin::VariantChild { .. } | ObjectOrigin::Held { .. }) => self.planned.parent,
            Some(ObjectOrigin::Placed { .. } | ObjectOrigin::Sky { .. } | ObjectOrigin::Made | ObjectOrigin::Opened) | None => None,
        }
    }

    /// Whether it is the object the user opened alone.
    fn is_opened(&self) -> bool {
        self.planned.origin == Some(ObjectOrigin::Opened)
    }

    /// The volume its loops are heard from: a point, but for sound scenery.
    fn volume(&self) -> SoundVolume {
        self.planned.sound_scenery.map_or(SoundVolume::Sphere, |s| s.volume)
    }

    /// The distances its placement gives its loops in place of the sound's.
    fn override_bounds(&self) -> Option<(f32, f32)> {
        self.planned.sound_scenery.and_then(|s| s.distances).and_then(|p| p.distance_bounds())
    }

    /// Takes `pose` over. With another plan's positions in it, only what
    /// needs none.
    fn take_pose(&mut self, pose: &OwnerPose, same_plan: bool) {
        self.transform = pose.transform;
        self.sphere = pose.sphere;
        self.velocity = if pose.velocity.iter().all(|v| v.is_finite()) { pose.velocity } else { [0.0; 3] };
        self.speed = pose.speed.filter(|v| v.is_finite());
        self.scripted = pose.scripted;
        if let Some(position) = pose.device.filter(|p| p.is_finite()) {
            self.device_position = Some(position.clamp(0.0, 1.0));
        }
        if !same_plan {
            return;
        }
        self.posed = true;
        self.markers.fill(None);
        for (position, frame) in &pose.markers {
            if let Some(marker) = self.markers.get_mut(usize::from(*position)) {
                *marker = Some(*frame);
            }
        }
        for (position, value) in &pose.functions {
            if let Some(function) = self.functions.get_mut(usize::from(*position)) {
                *function = *value;
            }
        }
    }
}
/// This step's poses by their owner, for the owners a step makes.
#[derive(Default)]
struct StepPoses<'a> {
    /// [`SoundStep::plan`] is the world's plan.
    same_plan: bool,
    of: BTreeMap<SourceOwner, &'a OwnerPose>,
}

impl<'a> StepPoses<'a> {
    fn of(input: &SoundStep<'a>, plan: PlanId) -> Self {
        StepPoses { same_plan: input.plan == plan, of: input.owners.iter().map(|pose| (pose.owner, pose)).collect() }
    }
}


/// The listener's environment state: the last selection, the ambience
/// controller and its targets, the reverb slots and their targets
/// (`sound_environment_state`), and what plays each ambience handle.
#[derive(Debug, Clone, Default)]
struct EnvironmentState {
    selection: EnvironmentSelection,
    /// ODST: the listener's acoustics index, the sound manager's `+556`
    /// (the nearest acoustics palette row's `reverb` `type`: `outside` 0,
    /// `inside` 1; `None`: NONE), which ODST's class gate reads
    /// ([`crate::sound::sound_loops_halo3::odst_listener_acoustics`]).
    listener_acoustics: Option<u8>,
    ambience: crate::sound::sound_environment_state::AmbienceController,
    /// The ambience targets and inside layer, held while the observer is
    /// unresolved (and, Halo 2, in no cluster yet: `0x4537a0` skips the
    /// manager, h2-groups.md) so the slews continue toward them.
    ambience_targets: Vec<crate::sound::sound_environment_state::AmbienceTarget>,
    inside: Option<String>,
    rooms: crate::sound::sound_environment_state::RoomSlots,
    /// The room targets, held while the observer is unresolved (and,
    /// Halo 2, in no cluster yet, when the slots hold too).
    room_targets: Vec<crate::sound::sound_environment_state::RoomTarget>,
    /// Per ambience handle: what plays it.
    backgrounds: Vec<(u32, BackgroundVoice)>,
    /// The primary room's identity while any reverb slot is audible or
    /// targeted: voices send to the rooms (`place`).
    room: Option<String>,
    /// Halo 4 / H2AMP: the player wet scalar last published
    /// (`SoundWorld::publish_player_sends`).
    player_wet_scalar: Option<f32>,
    /// Halo 4 / H2AMP: the emitters marked `radio combo voice` (published
    /// once each; the game sets the emitter flag and no clear was found).
    radio_combo: HashSet<OwnerId>,
    /// The listener's palette history: the background palette row it was
    /// last in (`None`: none), kept apart from what plays, so two rows that
    /// share a loop still make their entry and exit cues
    /// (environment-producers.md "Listener history").
    palette: Option<(u16, crate::sound::sound_environment_definitions::BackgroundSound)>,
    /// Per ambience handle: the loop it plays and whether it is the inside
    /// layer (to replace it when a definition under it changes).
    background_paths: HashMap<u32, (String, bool)>,
    /// Diagnostics already recorded for the environment (each once).
    noted: HashSet<String>,
    /// The environment one-shots' random stream and selector histories.
    random: Option<SoundRandom>,
    histories: HashMap<String, PermutationHistory>,
    /// Reach: the listener's two transmission filter pairs (obstruction and
    /// occlusion: cutoff and gain), slewed toward the environment's forced
    /// filter (reach-reverb-device.md #5; `reach_filter_targets`,
    /// `FilterSlew`). `None` before the first Reach update.
    filters: Option<crate::sound::sound_environment_state::FilterSlew>,
    /// Halo 2: each playing background handle's looping-sound records'
    /// indices in the record pool (`0x451D10`; the peer keyed `id |
    /// H2_PEER_RANGE_KEY`), counted by every allocation
    /// (`sound_combined_halo2`, `SoundWorld::h2_free_record_index`).
    h2_background_pool: HashMap<u32, u32>,
}

/// What plays one ambience handle.
#[derive(Debug, Clone)]
enum BackgroundVoice {
    /// A classic loop (Halo CE through Reach).
    Classic(LoopingSoundController),
    /// A Halo 4 / H2AMP loop: the post of its first track's `in` (else
    /// `loop`) sound's event on the environment's emitter (native.md §2, as
    /// `start_wwise_loop`), and the sound's fallback event, posted once if
    /// the first is unknown. Never handed to the classic controller, which
    /// refuses Wwise loops.
    Wwise { playing: Option<RequestId>, sound: Arc<SoundDefinition>, fallback: Option<String>, role: RoleId, fade_out_ms: f32 },
    /// Nothing could start (a missing tag, no event); recorded once.
    Silent,
}

/// A background loop controller's emits for ambience handle `id`: each
/// start is followed by the handle's current gain at once (the session
/// applies the `SetGain` right after the `Start`, at the same frame), so a
/// piece or detail started mid-fade joins at the handle's level.
fn background_emits(world: &mut SoundWorld, id: u32, emits: Vec<LoopEmit>, batch: &mut SoundBatch) {
    let gain_db = crate::sound::sound_environment_state::gain_to_db(world.environment.ambience.gain_of(id).unwrap_or(1.0));
    let env = world.environment_owner;
    let groups = match world.environment.backgrounds.iter().find(|(h, _)| *h == id) {
        Some((_, BackgroundVoice::Classic(controller))) => start_sync_groups(controller, &emits),
        _ => Vec::new(),
    };
    world.sync_pending.extend(groups);
    for emit in emits {
        let started = match &emit {
            LoopEmit::Start { request, .. } => Some(*request),
            _ => None,
        };
        world.apply_emit(emit, RequestKind::Background, env, ProducerKind::Background, id, None, batch);
        if let Some(request) = started
            && gain_db != 0.0
        {
            world.route(SoundOp::SetGain { request, gain_db, ramp_ms: 0.0, curve: None }, batch);
        }
    }
    world.sync_pending.clear();
}

/// The sync group of each track start among `emits`, as the controller
/// that emitted them records it (`LoopingSoundController::sync_group`, the
/// one source of `VoiceParams::sync_group`): only the tracks a
/// `synchronize tracks` loop started together share a group; a track that
/// rejoins later starts alone (sync-pcm.md "What the controller
/// synchronizes", reach-timing.md).
fn start_sync_groups(controller: &LoopingSoundController, emits: &[LoopEmit]) -> Vec<(RequestId, u32)> {
    emits
        .iter()
        .filter_map(|emit| match emit {
            LoopEmit::Start { request, .. } => controller.sync_group(*request).map(|group| (*request, group)),
            _ => None,
        })
        .collect()
}

/// Start ambience handle `id` playing `path` (gain already set in
/// the controller).
fn start_background(world: &mut SoundWorld, id: u32, path: &str, inside: bool, batch: &mut SoundBatch) {
    world.environment.background_paths.insert(id, (path.to_owned(), inside));
    let role = world.role(world.environment_owner, ProducerKind::Background, id, 0);
    let what = if inside { "inside sound" } else { "background sound" };
    let Some(looping) = world.looping_for(path) else {
        // Once per plan (a reconcile with new definitions starts over):
        // the environment's notes, as its one-shots' (audit g0:574).
        if world.environment.noted.insert(format!("background missing:{}", path.to_ascii_lowercase())) {
            world.record(Some(role), None, SilenceReason::MissingTag, format!("{what}: sound_looping {path}"));
        }
        world.environment.backgrounds.push((id, BackgroundVoice::Silent));
        return;
    };
    if !looping.wwise {
        // Halo 2: its records take their indices in the record pool
        // (`0x451D10` → `datum_new`, then `0x455790`; sound_combined_halo2).
        world.h2_allocate_background_record_slots(id, &looping);
        let seed = SoundRandom::seeded(&[u64::from(world.id.slot), 0xbac6, u64::from(id), world.now.tick.0]).0;
        let mut controller = LoopingSoundController::new(looping, seed);
        let mut emits = Vec::new();
        // Reach: the handle's scale is the loop's scale.
        let scale = world.background_scale(id).unwrap_or(1.0);
        {
            let plan = Arc::clone(&world.plan);
            let mut ctx = LoopContext {
                game: plan.game,
                now: world.now,
                tick_rate: world.tick_rate,
                scale,
                alternate: false,
                sounds: &*plan,
                requests: &mut world.requests,
                settings: &world.settings,
                shared_histories: SharedHistories::lend(plan.rules, &mut world.shared),
                shared_random: world_random_for(plan.rules, &mut world.world_random),
                promotions: Some(&mut world.promotions),
                track_sound_gate: None,
            };
            controller.start(&mut ctx, &mut emits);
        }
        world.environment.backgrounds.push((id, BackgroundVoice::Classic(controller)));
        background_emits(world, id, emits, batch);
        return;
    }
    // Halo 4 / H2AMP: post the first track's `in`, else its `loop`.
    let Some(sound_path) = looping.tracks.first().and_then(|t| t.r#in.clone().or_else(|| t.r#loop.clone())) else {
        world.record(Some(role), None, SilenceReason::NoTrigger, format!("{what} {}: track 0 has no `in` or `loop` event (native.md §2)", looping.path));
        world.environment.backgrounds.push((id, BackgroundVoice::Silent));
        return;
    };
    let Some(sound) = world.sound_for(&sound_path) else {
        world.record(Some(role), None, SilenceReason::MissingTag, format!("{what}: sound {sound_path}"));
        world.environment.backgrounds.push((id, BackgroundVoice::Silent));
        return;
    };
    let events = &sound.events;
    let (event, fallback) = match events.event.clone() {
        Some(event) => {
            let fallback = events.fallback_event.clone().filter(|f| !f.eq_ignore_ascii_case(&event));
            (Some(event), fallback)
        }
        None => (events.fallback_event.clone(), None),
    };
    let Some(event) = event else {
        world.record(Some(role), None, SilenceReason::UnknownEvent, format!("{what} {}: names no Wwise event", sound.path));
        world.environment.backgrounds.push((id, BackgroundVoice::Silent));
        return;
    };
    let request = post_background(world, &sound, event, role, true, batch);
    let gain_db = crate::sound::sound_environment_state::gain_to_db(world.environment.ambience.gain_of(id).unwrap_or(1.0));
    if gain_db != 0.0 {
        batch.push(SoundOp::SetGain { request, gain_db, ramp_ms: 0.0, curve: None });
    }
    let fade_out_ms = looping.tracks.first().map_or(0.0, |t| t.fade_out_s.max(0.0) * 1000.0);
    world.environment.backgrounds.push((id, BackgroundVoice::Wwise { playing: Some(request), sound, fallback, role, fade_out_ms }));
}

/// Stop ambience handle `id`: a background at zero gain is cut (its
/// voices are silent; H2 releases at zero, Reach marks the stop on
/// the last fade tick); the inside layer and Halo CE's background
/// (`normal`) stop as the loop's own stop does (its `out`, a Wwise
/// post's track fade).
fn stop_background(world: &mut SoundWorld, id: u32, normal: bool, batch: &mut SoundBatch) {
    world.environment.background_paths.remove(&id);
    // Halo 2: its records leave the pool (sound_combined_halo2).
    world.h2_free_background_record_slots(id);
    let Some(i) = world.environment.backgrounds.iter().position(|(h, _)| *h == id) else { return };
    let (_, voice) = world.environment.backgrounds.remove(i);
    match voice {
        BackgroundVoice::Classic(mut controller) => {
            let mut emits = Vec::new();
            {
                let plan = Arc::clone(&world.plan);
                let mut ctx = LoopContext {
                    game: plan.game,
                    now: world.now,
                    tick_rate: world.tick_rate,
                    scale: 1.0,
                    alternate: false,
                    sounds: &*plan,
                    requests: &mut world.requests,
                    settings: &world.settings,
                    shared_histories: SharedHistories::lend(plan.rules, &mut world.shared),
                    shared_random: world_random_for(plan.rules, &mut world.world_random),
                    promotions: Some(&mut world.promotions),
                    track_sound_gate: None,
                };
                controller.stop(if normal { LoopStop::Normal } else { LoopStop::Immediate }, &mut ctx, &mut emits);
            }
            // The stopping controller is forgotten; its requests end
            // through feedback.
            let env = world.environment_owner;
            for emit in emits {
                world.apply_emit(emit, RequestKind::Background, env, ProducerKind::Background, id, None, batch);
            }
        }
        BackgroundVoice::Wwise { playing: Some(request), fade_out_ms, .. } => {
            batch.push(SoundOp::Cancel { request, fade_ms: if normal { fade_out_ms } else { 0.0 } });
        }
        BackgroundVoice::Wwise { playing: None, .. } | BackgroundVoice::Silent => {}
    }
}

/// Post a Halo 4 / H2AMP background event on the environment's emitter at
/// the listener, on the ambience bus: a loop's (`persistent`) or an entry
/// or exit one-shot's.
fn post_background(world: &mut SoundWorld, sound: &Arc<SoundDefinition>, event: String, role: RoleId, persistent: bool, batch: &mut SoundBatch) -> RequestId {
    let request = world.requests.allocate();
    let kind = RequestKind::Background;
    let position = world.listener.position;
    let (spatial, _) = world.place(sound, position, &kind, None, None);
    let voice = VoiceParams {
        bus: Bus::Ambience,
        class: sound.class,
        priority: 0,
        spatial,
        max_lateness_ms: if persistent { f32::INFINITY } else { 250.0 },
        persistent,
        // Wwise fades are the runtime's own transitions.
        fade_curve: FadeCurve::Linear,
        sync_group: None,
    };
    let at = world.now;
    world.live.insert(request, LiveRequest::new(kind, role, Arc::clone(sound), None, position, persistent));
    batch.push(SoundOp::PostEvent { request, role, at, event_id: wwise_short_id(&event), event_name: event, voice, external: None });
    request
}

/// A recorded decision, for the snapshot (spec §10.3).
#[derive(Debug, Clone, PartialEq)]
pub struct Outcome {
    pub at: TickTime,
    pub role: Option<RoleId>,
    pub request: Option<RequestId>,
    pub reason: SilenceReason,
    pub detail: String,
}

/// One role's state for the inspector.
#[derive(Debug, Clone, PartialEq)]
pub struct RoleSnapshot {
    pub role: RoleId,
    pub looping: String,
    pub tracks: Vec<TrackSnapshot>,
}

/// One owner's state for the inspector.
#[derive(Debug, Clone, PartialEq)]
pub struct OwnerSnapshot {
    pub owner: OwnerId,
    pub locator: SourceOwner,
    pub definition: Option<String>,
    pub position: [f32; 3],
    pub roles: Vec<RoleSnapshot>,
}

/// One live request's pitch terms, apart (ce-listener-velocity.md: keep
/// the listener and emitter velocities, the playback pitch, the distance
/// factor and the Doppler factor separate in the trace).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoiceTrace {
    pub request: RequestId,
    pub role: RoleId,
    pub doppler: DopplerTrace,
}

/// What the world shows the inspector (read-only; built on demand).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct WorldSnapshot {
    pub owners: Vec<OwnerSnapshot>,
    pub live_requests: usize,
    pub environment: String,
    pub recent: Vec<Outcome>,
    pub ignored_feedback: u64,
    /// The live requests' pitch terms from their last placement, by
    /// request.
    pub voices: Vec<VoiceTrace>,
}

/// See the module documentation.
pub struct SoundWorld {
    id: WorldId,
    plan: Arc<SoundPlan>,
    settings: SoundSettings,
    owners: Vec<WorldOwner>,
    slots: OwnerSlots,
    requests: RequestAllocator,
    live: HashMap<RequestId, LiveRequest>,
    registered: HashSet<MediaId>,
    listener: ListenerState,
    previous_listener: Option<[f32; 3]>,
    /// The observer's location: the last valid cluster the camera was in,
    /// distinct from the moving camera point ([`ListenerCluster::observe`]).
    observer: ListenerCluster,
    environment: EnvironmentState,
    environment_owner: OwnerId,
    sequence: u64,
    epoch: u32,
    now: TickTime,
    tick_rate: f32,
    recent: VecDeque<Outcome>,
    ignored_feedback: u64,
    installed: bool,
    retired: bool,
    /// Live Wwise posts (Halo 4 / H2AMP), for fallback retries and loops.
    wwise_posts: HashMap<RequestId, WwisePost>,
    /// Played masks the title shares across emitters
    /// ([`SoundRules::shared_random`]).
    shared: SharedHistories,
    /// Ops made outside an update (a settings change), sent with the next
    /// batch.
    pending_ops: Vec<SoundOp>,
    /// The title's logical channels and their occupants
    /// ([`sound_admission`]): every classic request asks it before it plays
    /// and releases its channel when it ends.
    admission: AdmissionState,
    /// The synchronized-track group of each request a loop controller is
    /// about to start ([`start_sync_groups`]: the controller's
    /// `LoopingSoundController::sync_group`), taken by its `Start`
    /// (`VoiceParams::sync_group`).
    sync_pending: HashMap<RequestId, u32>,
    /// Halo 3 / ODST: each object's sound playback controller, for the loop
    /// tracker's synchronized-playback test
    /// ([`crate::sound::sound_loops_halo3::SynchronizedSounds`];
    /// [`SoundWorld::update_halo3_playback_controllers`]). An entry lives
    /// while the object has a loop that references one.
    halo3_controllers: HashMap<OwnerId, crate::sound::sound_loops_halo3::SynchronizedSounds>,
    /// The effects the world starts itself this step ([`EffectStart`]), in
    /// the order asked for.
    starting: Vec<EffectStart>,
    /// The runs of those effects.
    clock: EffectClock,
    /// How often each owner started each of them: a run's seed.
    starts: HashMap<(SourceOwner, TagName), u32>,
    /// Which placed effect each run that hangs on no object is
    /// ([`Self::placed_run_owner`]), while it lives.
    placed_runs: HashMap<u32, usize>,
    /// Halo 2: the effect runs foot contacts made, by instance, and the point
    /// each stands at for its whole life. The foot contact (Sapien 0xA0D0D0 →
    /// 0xA0E860) takes the foot marker's point once and makes the effect
    /// through 0x7D7620 → 0x6FF4D0, whose creation data names no object
    /// (0x6FC3F0 leaves it NONE): its locations are world points
    /// ([`HALO2_POINT_LOCATIONS`]) that nothing moves, and its sound parts
    /// play there with no tracker (0x6FD280 → 0x5BC650).
    contact_runs: HashMap<u32, [f32; 3]>,
    /// Where each present owner is in `owners`.
    positions: BTreeMap<SourceOwner, usize>,
    /// The owners hidden or deleted now ([`SoundStep::absent`]), sorted.
    absent: Vec<SourceOwner>,
    colliders: Option<Arc<dyn ObjectColliders>>,
    /// When each Wwise definition with a cooldown last posted, world seconds
    /// (`event_cooldown_allows`).
    event_last_post: HashMap<TagName, f64>,
    /// Includes registered definitions that have never posted.
    event_slots: HashSet<TagName>,
    /// The external source each live external voice post binds
    /// ([`Self::external_source`]).
    external_sources: HashMap<RequestId, ExternalSourceBinding>,
    /// Wwise start posts waiting to retry (`delay start if sound bank not
    /// loaded`).
    delayed_posts: Vec<DelayedPost>,
    /// Each live effect run's A scale, where its `EffectStarted` carried
    /// one (effect-producers.md #8): its event-bound loop slots play at it.
    effect_scales: HashMap<EffectKey, f32>,
    /// Each live effect run's B input (its power), where its
    /// `EffectStarted` carried one (a device edge's current power,
    /// device-edges.md "H4 and H2AMP"): its one-shot parts whose `B scales
    /// values` take `type-specific scale` play at it
    /// ([`crate::sound::game_sound::EffectSound::type_scales`]).
    effect_powers: HashMap<EffectKey, f32>,
    /// Each live effect run's marker, where its `EffectStarted` carried one
    /// (an animation effect cue's): its parts with no location play there.
    effect_markers: HashMap<EffectKey, u16>,
    /// Each live request's pitch terms from its last placement, apart
    /// ([`DopplerTrace`]; ce-listener-velocity.md), for the snapshot.
    doppler: HashMap<RequestId, DopplerTrace>,
    /// Reach on: each live request's smoothed obstruction and occlusion
    /// ([`crate::sound::sound_obstruction::reach_transmission_step`]).
    transmission: HashMap<RequestId, (f32, f32)>,
    /// The sound update counter (Reach `0x1400D0140`: `++state+184` once
    /// per sound update, zeroed at init `0x1400CC8E0`): the unit of the
    /// loop marker gate (`0x1405B97C0`). Every loop controller is given it
    /// before it runs ([`LoopingSoundController::set_marker_counter`]).
    marker_counter: i32,
    /// Whether it rains at the listener this step: an ODST footstep takes
    /// its material's rain substitute while it does
    /// ([`crate::sound::sound_scene::SoundPlan::rain_materials`],
    /// footfalls.md "ODST").
    raining: bool,
    /// The listener is underwater this step ([`listener_underwater`]).
    underwater: bool,
    /// The medium the listener's propagation cues last announced (Ares
    /// `game_listener->tracked_as_underwater`, initially dry): a change
    /// plays the propagation's exit or entry one-shot once.
    tracked_underwater: bool,
    /// The requests that reported waiting on each recording
    /// (`PlaybackFeedback::Pending`), so a `MediaFailed` names the roles it
    /// silenced; cleared as requests end.
    media_waiters: HashMap<MediaId, HashSet<RequestId>>,
    /// Recordings the session reported pending and not yet ready or
    /// failed: a new one-shot of one is held ([`HeldStart`]) instead of
    /// admitted. A recording the session never reported on counts as
    /// ready: the session only reports a miss on a start, and a recording
    /// already in its shared cache never reports ready again.
    media_pending: HashSet<MediaId>,
    /// The title's one world random stream, for the titles whose sound
    /// draws come from the game's single global seed ([`world_random_for`]).
    world_random: SoundRandom,
    /// One-shots waiting for recording readiness or admission.
    held: Vec<HeldStart>,
    /// Reach: each definition's promotion state (lowercase path; the
    /// sound's `promotion` runtime fields, kept for the scene's life,
    /// `0x1400CAA40`).
    promotions: HashMap<String, PromotionState>,
    /// Halo 2: this update's stop refreshes of shared `combine all 3d
    /// playback` loops, by lowercase definition path: the highest pool
    /// index of a record whose stop refresh stopped the datum. A running
    /// record refreshes the stopping datum again in the same walk only if
    /// it comes later in pool order (`0x451950` → `0x4A1E60`; `0x4F3B30`
    /// state 1 on a datum whose `+82` is 2); an earlier record's refresh
    /// already ran before the stop, so it runs it again on the next walk
    /// ([`Self::drive_member`]). Cleared at each update's record walk.
    h2_walk_stops: HashMap<String, u32>,
    /// Reach: the promotion rule each live or held one-shot was selected
    /// under (absent: `−1`), for its admission candidate (sound `+216`).
    promoted_rules: HashMap<RequestId, i8>,
    /// The transmission filter pairs last published
    /// ([`SoundOp::SetTransmissionFilters`]).
    published_filters: Option<crate::sound::sound_environment_definitions::FilterPairs>,
    /// Halo 4 / H2AMP: the emitters of removed owners whose posts are
    /// draining, unregistered once idle ([`Self::drain_emitters`]).
    draining_emitters: Vec<DrainingEmitter>,
    /// Halo 4 / H2AMP: the `Sound RTPCs` values last sent
    /// ([`crate::sound::sound_object_rtpcs`]).
    object_rtpcs: crate::sound::sound_object_rtpcs::ObjectRtpcState,
    /// Halo 4 / H2AMP: each looping attachment's own Wwise game object
    /// ([`crate::sound::sound_wwise_emitters`]).
    wwise_emitters: crate::sound::sound_wwise_emitters::LoopEmitters,
    /// Halo 4 / H2AMP: each owner's `Sound Sweeteners` edge history
    /// ([`crate::sound::sound_object_sweeteners`]).
    object_sweeteners: crate::sound::sound_object_sweeteners::ObjectSweetenerState,
    /// The scene is paused ([`Self::set_paused`]): Halo 3's pause stops
    /// every platform voice and clears its running flag, so a voice
    /// displaced meanwhile stops without the 55 ms release
    /// ([`Self::preemption_fade_ms`]).
    paused: bool,
    /// Halo CE to Reach: each root's map connection
    /// ([`Self::connect_roots`]): the cluster its tree's sound sources take
    /// ([`Self::root_location`]).
    root_connections: BTreeMap<SourceOwner, RootConnection>,
    /// Halo 2 door assignments after live removals. The shared obstruction
    /// snapshot remains immutable until a new plan replaces it.
    h2_doors: Option<crate::sound::sound_obstruction::H2DoorState>,
}

/// A removed owner's Wwise emitter while its one-shot posts finish
/// (h2amp-passenger-release.md: release frees the owner's token slot first;
/// the detached emitter completes its sound and is freed after its count
/// reaches zero and the idle grace runs out).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DrainingEmitter {
    owner: OwnerId,
    /// The emitter loop's grace counter ([`WWISE_EMITTER_IDLE_GRACE`]).
    grace: i32,
}

/// `game_sound_deterministic_initialize_deterministic_sound_tags` (H4 360
/// `0x8326E730`, H2AMP `0x140472D20` on loose tag sync via `0x140472C60`):
/// walk the sound instances by index and assign slots to the first hundred
/// with `use don't play time`. Neither hash order nor post order is used.
const EVENT_COOLDOWN_SLOTS: usize = 100;

fn event_slots(plan: &SoundPlan) -> HashSet<TagName> {
    plan.wwise_cooldown_order.iter().take(EVENT_COOLDOWN_SLOTS).cloned().collect()
}

impl SoundWorld {
    /// A world for `plan` (nothing installed until the first update or
    /// [`Self::install`]).
    pub fn new(id: WorldId, plan: Arc<SoundPlan>) -> Self {
        let settings = plan.settings.clone();
        let game = plan.game;
        let mut slots = OwnerSlots::default();
        let environment_owner = slots.allocate(id);
        SoundWorld {
            id,
            event_slots: event_slots(&plan),
            plan,
            settings,
            owners: Vec::new(),
            slots,
            requests: RequestAllocator::new(id),
            live: HashMap::new(),
            registered: HashSet::new(),
            listener: ListenerState::default(),
            previous_listener: None,
            observer: ListenerCluster::default(),
            environment: EnvironmentState::default(),
            environment_owner,
            sequence: 0,
            epoch: 0,
            now: TickTime::default(),
            tick_rate: 60.0,
            recent: VecDeque::new(),
            ignored_feedback: 0,
            installed: false,
            retired: false,
            wwise_posts: HashMap::new(),
            shared: SharedHistories::default(),
            pending_ops: Vec::new(),
            admission: AdmissionState::new(game),
            sync_pending: HashMap::new(),
            halo3_controllers: HashMap::new(),
            event_last_post: HashMap::new(),
            external_sources: HashMap::new(),
            starting: Vec::new(),
            clock: EffectClock::default(),
            starts: HashMap::new(),
            placed_runs: HashMap::new(),
            contact_runs: HashMap::new(),
            positions: BTreeMap::new(),
            absent: Vec::new(),
            colliders: None,
            delayed_posts: Vec::new(),
            effect_scales: HashMap::new(),
            effect_powers: HashMap::new(),
            effect_markers: HashMap::new(),
            doppler: HashMap::new(),
            transmission: HashMap::new(),
            marker_counter: 0,
            raining: false,
            underwater: false,
            tracked_underwater: false,
            media_waiters: HashMap::new(),
            media_pending: HashSet::new(),
            world_random: SoundRandom::seeded(&[u64::from(id.slot), u64::from(id.generation), 0x0077_6f72_6c64]),
            held: Vec::new(),
            promotions: HashMap::new(),
            h2_walk_stops: HashMap::new(),
            promoted_rules: HashMap::new(),
            published_filters: None,
            draining_emitters: Vec::new(),
            object_rtpcs: Default::default(),
            wwise_emitters: Default::default(),
            object_sweeteners: Default::default(),
            paused: false,
            root_connections: BTreeMap::new(),
            h2_doors: None,
        }
    }

    pub fn id(&self) -> WorldId {
        self.id
    }

    pub fn game(&self) -> GameId {
        self.plan.game
    }

    pub fn plan(&self) -> &Arc<SoundPlan> {
        &self.plan
    }

    pub fn settings(&self) -> &SoundSettings {
        &self.settings
    }

    /// Change a preview setting. A change the plan was read with (language,
    /// H2 edition) needs a new plan; the host reprepares and calls
    /// [`Self::reconcile`].
    ///
    /// Toggling "Player controlled" re-sends the `player_type` switch to
    /// every live owner emitter with the next batch: the game changes only
    /// that switch on the same emitter, never re-registering it
    /// (h2amp-passenger-routing.md #2, message 42). A loop's own emitter
    /// keeps the switch it was registered with; a vehicle's loop that lost
    /// its playerness moves to a new game object at the next update
    /// (`sound_wwise_emitters` module doc, "Playerness change").
    pub fn set_settings(&mut self, settings: SoundSettings) {
        let toggled = settings.player_controlled != self.settings.player_controlled;
        self.settings = settings;
        if toggled {
            self.resend_player_switches();
        }
    }

    /// Queue each present owner's `player_type` switch (Halo 4 / H2AMP).
    ///
    /// Not its loops' own emitters: the game sets a loop game object's
    /// `player_type` only when it allocates it (H4 `0x140348690`, H2AMP
    /// `0x1403458D0`); a playerness change reaches a loop through the
    /// record's update instead (H4 `0x140212350` case 4: a vehicle's loop
    /// registered as a player that is no longer one posts its `out` and
    /// gets a new game object, record flag `0x1000`;
    /// [`Self::update_wwise_loops`]), and a loop that becomes a player
    /// keeps its `non_player` game object.
    fn resend_player_switches(&mut self) {
        if !self.is_wwise() || !self.installed {
            return;
        }
        for index in 0..self.owners.len() {
            if self.owners[index].present {
                let op = self.player_switch(index);
                self.pending_ops.extend(op);
            }
        }
    }

    fn batch(&mut self) -> SoundBatch {
        self.sequence += 1;
        let mut batch = SoundBatch::new(self.id);
        batch.epoch = self.epoch;
        batch.sequence = self.sequence;
        batch.tick_rate = self.tick_rate;
        batch.from = self.now.tick;
        batch.to = self.now.tick;
        if self.retired {
            self.pending_ops.clear();
        } else {
            batch.ops.append(&mut self.pending_ops);
        }
        batch
    }

    /// Record `detail` once per `key` for an owner.
    fn record_owner_once(&mut self, index: usize, key: String, role: Option<RoleId>, reason: SilenceReason, detail: String) {
        let fresh = self.owners.get_mut(index).is_some_and(|o| o.noted.insert(key));
        if fresh {
            self.record(role, None, reason, detail);
        }
    }

    /// World time of `at`, milliseconds.
    fn ms(&self, at: TickTime) -> f64 {
        at.as_ticks() / f64::from(self.tick_rate.max(1.0)) * 1000.0
    }

    fn record(&mut self, role: Option<RoleId>, request: Option<RequestId>, reason: SilenceReason, detail: String) {
        if self.recent.len() >= RECENT_OUTCOMES {
            self.recent.pop_front();
        }
        self.recent.push_back(Outcome { at: self.now, role, request, reason, detail });
    }

    /// Register every recording the plan names that the session has not
    /// seen.
    fn register_media(&mut self, batch: &mut SoundBatch) {
        for media in &self.plan.media {
            if self.registered.insert(media.media.id) {
                batch.push(SoundOp::RegisterMedia(media.clone()));
            }
        }
    }

    /// Install the plan: register media, create every owner and start its
    /// loops. Returns the batch (scope [`BatchScope::Full`]).
    pub fn install(&mut self, at: TickTime) -> SoundBatch {
        self.install_posed(at, &StepPoses::default())
    }

    /// [`Self::install`], each owner at its pose in `poses` from the start.
    fn install_posed(&mut self, at: TickTime, poses: &StepPoses<'_>) -> SoundBatch {
        self.now = at;
        let mut batch = self.batch();
        batch.scope = BatchScope::Full;
        batch.discontinuity = Some(Discontinuity::Start);
        self.register_media(&mut batch);
        // Once per install: the session loads the packages off the render
        // path and holds posts until they are in.
        if let Some(banks) = &self.plan.banks {
            batch.push(SoundOp::LoadBanks(Arc::clone(banks)));
        }
        for diagnostic in self.plan.diagnostics.clone() {
            self.record(None, None, diagnostic.reason, format!("{}: {}", diagnostic.subject, diagnostic.detail));
        }
        // A level's scripts play sounds too (`sound_impulse_start`,
        // `sound_looping_start`, cinematic dialogue); the preview runs no
        // script, so they report `InputUnavailable` once per world (spec
        // §5.2: producers without a simulation behind them).
        if self.plan.environment.is_some() {
            let role = self.role(self.environment_owner, ProducerKind::Dialogue, 0, 0);
            self.record(Some(role), None, SilenceReason::InputUnavailable, "the level's script sounds (sound_impulse_start, sound_looping_start, cinematic dialogue) need the script runtime, which the preview does not run".to_owned());
        }
        let plan = Arc::clone(&self.plan);
        for planned in &plan.owners {
            if self.is_absent(planned.owner) {
                continue;
            }
            let index = self.create_owner(Arc::clone(planned));
            if let Some(pose) = poses.of.get(&planned.owner) {
                self.owners[index].take_pose(pose, poses.same_plan);
            }
        }
        self.connect_roots();
        for index in 0..self.owners.len() {
            self.register_wwise_owner(index, &mut batch);
            self.start_owner_loops(index, &mut batch);
        }
        self.installed = true;
        batch
    }

    /// The external source `request` (a live `PostEvent` of an `is external
    /// source` sound) binds: the session supplies it with the post
    /// (external-tags.md §4). `None` for every other request.
    pub fn external_source(&self, request: RequestId) -> Option<&ExternalSourceBinding> {
        self.external_sources.get(&request)
    }

    /// Whether `owner` is hidden or deleted now ([`SoundStep::absent`]).
    fn is_absent(&self, owner: SourceOwner) -> bool {
        self.absent.binary_search(&owner).is_ok()
    }

    /// Makes an owner the world does not have, as the game creates an
    /// object: its emitter, its records and its loops from the beginning.
    /// `pose`: where it stands now, when the step says so; else it starts
    /// where the plan has it at rest.
    fn make_owner(&mut self, planned: &Arc<PlannedOwner>, poses: &StepPoses<'_>, batch: &mut SoundBatch) -> usize {
        let index = self.create_owner(Arc::clone(planned));
        if let Some(pose) = poses.of.get(&planned.owner)
            && let Some(owner) = self.owners.get_mut(index)
        {
            owner.take_pose(pose, poses.same_plan);
        }
        self.register_wwise_owner(index, batch);
        self.start_owner_loops(index, batch);
        index
    }

    /// The loops of an owner's attachments and their maximum distances, from
    /// the plan's tables.
    fn attached_loops(&self, planned: &PlannedOwner) -> Vec<AttachedLoop> {
        planned
            .attachments
            .iter()
            .map(|a| {
                let looping = self.plan.loops.of(&a.looping).cloned();
                let maximum = looping.as_deref().map_or(0.0, |l| self.loop_maximum(l));
                AttachedLoop { looping, maximum }
            })
            .collect()
    }

    fn create_owner(&mut self, planned: Arc<PlannedOwner>) -> usize {
        let id = self.slots.allocate(self.id);
        let seed = SoundRandom::seeded(&[u64::from(self.id.slot), u64::from(id.slot), u64::from(id.generation)]);
        let transform = planned.transform;
        let index = self.owners.len();
        self.positions.insert(planned.owner, index);
        self.owners.push(WorldOwner {
            id,
            attached: self.attached_loops(&planned),
            transform,
            sphere: BoundingSphere { center: origin_of(&transform), radius: 0.0 },
            markers: vec![None; planned.markers.len()],
            functions: vec![f32::NAN; planned.functions.len()],
            planned,
            unstarted: Vec::new(),
            audition_loops: HashMap::new(),
            posed: false,
            velocity: [0.0; 3],
            scripted: false,
            loops: Vec::new(),
            wwise_loops: Vec::new(),
            histories: HashMap::new(),
            random: seed,
            present: true,
            noted: HashSet::new(),
            device_power: None,
            device_position: None,
            cues: CueTrack::default(),
            effect_laps: HashMap::new(),
            lapsed: false,
            out_of_range: HashMap::new(),
            activity_stopped: HashSet::new(),
            h2_effect_verdicts: HashMap::new(),
            h2_records: sound_combined_halo2::H2Records::default(),
            speed: None,
            detached_effects: HashSet::new(),
            effect_runs: HashSet::new(),
        });
        index
    }

    /// Record, once per owner, the producers its definition has that only a
    /// simulation the preview does not run would drive (spec §5.2 "Producers
    /// without a simulation behind them report `InputUnavailable`"; audit
    /// group 0 coverage #2: the object family keeps its ancestry and invents
    /// no player, seat, AI or contact input):
    ///
    /// - **contact**: a definition with a `material effects` table also
    ///   makes impact, scrape and roll sounds from it (footfalls.md: the
    ///   same selector `0x14050D920` serves contacts), which need solver
    ///   contacts; footsteps are the one contact route the preview drives
    ///   (from animation foot keys);
    /// - **AI and dialogue**: a unit's speech and AI dialogue (the AI
    ///   dialogue queue and unit dialogue, `reach-dialogue.md`);
    /// - **seats**: a unit's seat-driven sounds (entry, exit, seat-gated
    ///   loops) need seat state.
    fn note_unsimulated_producers(&mut self, index: usize) {
        let Some(owner) = self.owners.get(index) else { return };
        let id = owner.id;
        let unit = self.is_unit(owner);
        let definition = owner.planned.definition.as_ref().map_or_else(String::new, |d| d.path.clone());
        let contact = owner.planned.sounds.material_effects.as_ref().map(|table| table.path.clone());
        if let Some(table) = contact {
            let role = self.role(id, ProducerKind::Contact, 0, 0);
            self.record_owner_once(
                index,
                "unsimulated:contact".to_owned(),
                Some(role),
                SilenceReason::InputUnavailable,
                format!("{definition}: contact sounds (impacts, scrapes, rolling) from `{table}` need physics contacts, which the preview does not simulate; only footsteps play"),
            );
        }
        if unit {
            let role = self.role(id, ProducerKind::Dialogue, 0, 0);
            self.record_owner_once(index, "unsimulated:dialogue".to_owned(), Some(role), SilenceReason::InputUnavailable, format!("{definition}: AI and dialogue sounds need the AI and dialogue producers, which the preview does not run"));
            let role = self.role(id, ProducerKind::Unit, 0, 0);
            self.record_owner_once(index, "unsimulated:seats".to_owned(), Some(role), SilenceReason::InputUnavailable, format!("{definition}: seat sounds (entry, exit, occupied-seat gates) need seat state, which the preview does not supply"));
        }
    }

    /// Start every `lsnd` attachment of an owner.
    fn start_owner_loops(&mut self, index: usize, batch: &mut SoundBatch) {
        self.start_owner_loops_with(index, None, batch);
    }

    /// [`Self::start_owner_loops`], each classic loop's tracks entering over
    /// `entry_fade_ms` when given (a Reach loop recreated after a missed
    /// refresh, [`LoopingSoundController::set_entry_fade`]).
    fn start_owner_loops_with(&mut self, index: usize, entry_fade_ms: Option<f32>, batch: &mut SoundBatch) {
        if entry_fade_ms.is_none() {
            self.note_unsimulated_producers(index);
        }
        let Some(owner) = self.owners.get_mut(index) else { return };
        owner.unstarted.clear();
        let owner = &self.owners[index];
        let planned = Arc::clone(&owner.planned);
        if self.plan.game == GameId::HaloCe && !planned.attachments.is_empty() && !self.ce_attachment_refreshes(owner) {
            // A new record outside the combined PAS still has stamp NONE
            // (0x87B0FC). Wait to make its loop until the first refresh.
            let owner = &mut self.owners[index];
            for a in &planned.attachments {
                let ordinal = u32::from(a.ordinal);
                owner.out_of_range.insert(ordinal, true);
                owner.activity_stopped.insert(ordinal);
            }
            return;
        }
        // Halo 2: the owner's new records (`0x44F8D0`, and their peers in
        // remastered mode, `0x455790`), each at state 3
        // (`sound_combined_halo2::H2Records`).
        if entry_fade_ms.is_none() {
            self.h2_create_attachment_records(index);
        }
        for (at, a) in planned.attachments.iter().enumerate() {
            // What its functions say is not known before the first pose:
            // the attachment starts with that one (`Self::start_unstarted`).
            if !self.owners[index].posed && (a.primary.is_some() || a.secondary.is_some()) {
                self.owners[index].unstarted.push(at);
                continue;
            }
            self.begin_attachment(index, at, a, entry_fade_ms, batch);
        }
    }

    /// Starts the attachments of owner `index` that waited for its first
    /// pose.
    fn start_unstarted(&mut self, index: usize, batch: &mut SoundBatch) {
        let Some(owner) = self.owners.get_mut(index) else { return };
        if !owner.posed || owner.unstarted.is_empty() {
            return;
        }
        let unstarted = std::mem::take(&mut owner.unstarted);
        if owner.lapsed {
            // The next refresh makes every loop of the owner.
            return;
        }
        let planned = Arc::clone(&owner.planned);
        for at in unstarted {
            if let Some(a) = planned.attachments.get(at) {
                self.begin_attachment(index, at, a, None, batch);
            }
        }
    }

    /// Starts attachment `a` of owner `index` (at position `at` in its list)
    /// unless its record's first walk does not refresh it.
    fn begin_attachment(&mut self, index: usize, at: usize, a: &PlannedAttachment, entry_fade_ms: Option<f32>, batch: &mut SoundBatch) {
        if let Some(looping) = self.attached_loop(index, at)
            && !looping.wwise
        {
            // Halo 2: the creation update's walk on the new record
            // (`sound_range_halo2` §4).
            self.h2_walk_attachment_record(index, a, &looping);
            // Reach and Halo 2: an attachment the emitter walk does not
            // refresh (no listener in range, `attachment_refreshes`) does
            // not start; it starts when the listener comes within range
            // (`refresh_owners`).
            if !self.attachment_refreshes(index, a, &looping) {
                self.owners[index].out_of_range.insert(u32::from(a.ordinal), entry_fade_ms.is_some());
                self.note_out_of_range(index, a, &looping);
                return;
            }
        }
        self.owners[index].out_of_range.remove(&u32::from(a.ordinal));
        self.start_attachment(index, a, entry_fade_ms, batch);
    }

    /// The loop of the attachment at position `at` in owner `index`'s list.
    fn attached_loop(&self, index: usize, at: usize) -> Option<Arc<LoopingSoundDefinition>> {
        self.owners.get(index)?.attached.get(at)?.looping.clone()
    }

    /// Start one `lsnd` attachment of an owner (see
    /// [`Self::start_owner_loops_with`]).
    fn start_attachment(&mut self, index: usize, a: &PlannedAttachment, entry_fade_ms: Option<f32>, batch: &mut SoundBatch) {
        let Some(owner) = self.owners.get(index) else { return };
        if owner.audition_loops.get(&u32::from(a.ordinal)) == Some(&false) {
            return;
        }
        let owner_id = owner.id;
        {
            let looping = owner.planned.attachments.iter().position(|b| b.ordinal == a.ordinal).and_then(|at| self.attached_loop(index, at));
            let Some(looping) = looping else {
                self.record(Some(self.role(owner_id, ProducerKind::Attachment, u32::from(a.ordinal), 0)), None, SilenceReason::MissingTag, format!("sound_looping {}", a.looping.path));
                return;
            };
            if looping.wwise {
                self.start_wwise_loop(index, &looping, u32::from(a.ordinal), ProducerKind::Attachment, a.marker, None, batch);
                return;
            }
            let seed = SoundRandom::seeded(&[u64::from(owner_id.slot), u64::from(owner_id.generation), u64::from(a.ordinal)]).0;
            let mut controller = LoopingSoundController::new(self.h2_controller_definition(&looping), seed);
            if let Some(fade) = entry_fade_ms {
                // Halo 2's returning record refreshes with the loop command,
                // which creates the loop without `in` (`set_continue_start`);
                // Reach's re-entry fade is measured on its start. Halo 3 /
                // ODST the same as Halo 2: the record stays active, so the
                // refresh is the loop command (Ares `game_sound.cpp:4234`,
                // `looping_sound_manager.cpp:700–812`; ODST `0x1404BBE70`).
                // Halo CE's record that missed a walk returns under the
                // loop command too (MCC `0x87B0C0` → `0x884620` state 1:
                // no `start`, the `loop` fading in over 2.0 s;
                // `ce_refresh_attachment_activity`).
                if matches!(self.plan.game, GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::HaloCe) {
                    controller.set_continue_start();
                } else {
                    controller.set_entry_fade(fade);
                }
            }
            let slot = self.owners[index].add_loop(OwnerLoop {
                ordinal: u32::from(a.ordinal),
                producer: ProducerKind::Attachment,
                looping,
                controller,
                marker: a.marker,
                primary: a.primary,
                secondary: a.secondary,
                effect: None,
                fixed_scale: None,
                stopping: false,
                waiting: None,
                combined: Combined::No,
            });
            self.drive_loop(index, slot, LoopDrive::Start, batch);
        }
    }

    /// Reach: whether a valid listener is within an attachment's maximum
    /// distance, the emitter walk's gate on refreshing it (`reach_tag_test`
    /// `0x1401fb550`). For an on-object, impact or effect record whose loop
    /// is not flagged `fake spatialization with distance` (and whose source
    /// is valid), it walks the listeners and skips the refresh (no stop;
    /// record flag `0x200` cleared) when none is valid and within
    /// `max²` of the source (`0x1400D0550`: the source volume's distance,
    /// [`volume_distance`], out of reach past a cylinder's ends). The
    /// maximum is the source's override maximum when positive (sound
    /// scenery `+456`, copied to source `+84` by `0x1401EF490`), else the
    /// loop's runtime maximum distance (`sound_looping` +16, the tool's
    /// summary: [`crate::sound::game_sound_spatialization::loop_distance_bounds`]).
    /// Halo 3 has the same gate (Ares `game_sound.cpp:4208`
    /// `audible_to_any_listener`); its expiry was not measured, so only
    /// Reach and Halo 2 apply it (see [`Self::refresh_owners`],
    /// [`Self::h2_attachment_refreshes`]).
    fn reach_attachment_in_range(&self, index: usize, a: &PlannedAttachment, looping: &LoopingSoundDefinition) -> bool {
        if looping.flags.fake_spatialization_with_distance {
            return true;
        }
        let Some(owner) = self.owners.get(index) else { return true };
        let maximum = self.attachment_maximum(owner, looping);
        let position = Self::owner_point(owner, a.marker);
        let volume = owner.volume();
        let up = [owner.transform[6], owner.transform[7], owner.transform[8]];
        volume_distance(volume, position, up, self.listener.position).is_some_and(|d| d * d <= maximum * maximum)
    }

    /// Whether the title's emitter walk refreshes owner `index`'s
    /// attachment `a` this update: Reach's range gate
    /// ([`Self::reach_attachment_in_range`]), Halo 2's cluster and range
    /// gates ([`Self::h2_attachment_refreshes`]; a `combine all 3d
    /// playback` loop's shared loop is refreshed while any of its
    /// instances is, [`Self::h2_shared_loop_refreshes`]); every attachment
    /// elsewhere.
    fn attachment_refreshes(&self, index: usize, a: &PlannedAttachment, looping: &LoopingSoundDefinition) -> bool {
        match self.plan.game {
            GameId::HaloReach => self.reach_attachment_in_range(index, a, looping),
            // The one loop is keyed by the definition alone (`0x4F3B30`):
            // an effect record of the same definition refreshes it too
            // (`sound_combined_halo2`).
            GameId::Halo2 if self.combines(index, looping) => self.h2_shared_loop_refreshes(looping) || self.h2_effect_union_refreshes(looping),
            GameId::Halo2 => self.h2_attachment_refreshes(index, a, looping),
            // Halo 3 / ODST: `audible_to_any_listener` (Ares
            // `game_sound.cpp:4208`; ODST `0x1404BBE70`), Reach's rule; the
            // first-person view's own loop has an unspatialized source,
            // distance zero (`source_distance_squared`). The PVS half of the
            // walk's gate is the host's `skipped`
            // (crate::sound::sound_loops_halo3::owner_refreshes).
            GameId::Halo3 | GameId::Halo3Odst => self.is_first_person(index) || self.reach_attachment_in_range(index, a, looping),
            _ => true,
        }
    }

    /// Halo 2: whether the game's per-update walk of its looping-sound
    /// records refreshes owner `index`'s attachment `a` (`halo2_tag_test`
    /// `0x451950` → `0x457FB0`). An object record whose root object is not
    /// connected to the map (`0x870390`) is skipped first
    /// ([`crate::sound::sound_range_halo2::object_connected_to_map`]: in the
    /// preview, a root no longer in the world). Then two gates skip it:
    ///
    /// 1. **Clusters** (`0x451950`): the object's cluster (its location,
    ///    `0x86F580`) must be in the audible set `0x44F550` builds each
    ///    update: every cluster whose cluster distance (`0x52BA50`) from a
    ///    valid listener's cluster is below 256. An object outside every
    ///    cluster, or a listener outside every cluster, skips the refresh
    ///    (record flag `0x100` cleared). Not tested where the preview has
    ///    no Halo 2 cluster distances ([`Self::h2_cluster_gate`]).
    /// 2. **Range** (`0x457FB0`): for an object, impact or effect record
    ///    (record type 1–3) whose loop is not flagged `fake
    ///    spatialization with distance` (definition flags `0x40`) and whose
    ///    source is valid, a valid listener must be within the maximum of
    ///    the source's point (`v47 +12`, the attachment marker): the
    ///    source's override maximum when set (source flag `0x8` from the
    ///    sound scenery's override, `0x44FBC0`), else the loop's runtime
    ///    maximum distance (loop `+32`, [`Self::attachment_maximum`]).
    ///    The distance is to the point, not the scenery volume.
    ///
    /// A loop no refresh reached is deleted on the next game update
    /// (`0x4F2830`: its refresh stamp `+83`, written by `0x4F3B30`,
    /// differs from the frame's) and its tracks' sounds stop when their
    /// tracker finds no loop (`0x4F0C10` → `0x42D490` → `0x42D6A0` reason
    /// 3; [`Self::refresh_attachment_ranges`]).
    fn h2_attachment_refreshes(&self, index: usize, a: &PlannedAttachment, looping: &LoopingSoundDefinition) -> bool {
        self.h2_attachment_gate(index, a, looping) == crate::sound::sound_range_halo2::H2RecordGate::Tested { in_range: true }
    }

    /// [`Self::h2_attachment_refreshes`] as the walk's outcome on the
    /// record before its activity is read (`sound_range_halo2` §4): which
    /// gate skipped it, or whether `0x457FB0`'s range test passed.
    fn h2_attachment_gate(&self, index: usize, a: &PlannedAttachment, looping: &LoopingSoundDefinition) -> crate::sound::sound_range_halo2::H2RecordGate {
        use crate::sound::sound_range_halo2::H2RecordGate;
        let Some(owner) = self.owners.get(index) else { return H2RecordGate::Tested { in_range: true } };
        // 0. Connected to the map (`0x870390` on the root object, before
        //    the cluster gate; sound_range_halo2 §1).
        let carrier = |object| self.find_owner(SourceOwner::Object(object)).and_then(|i| self.owners[i].carrier());
        let root_present = |root| self.find_owner(root).is_some() || (self.plan.owner(root).is_none() && !self.is_absent(root));
        if !crate::sound::sound_range_halo2::object_connected_to_map(owner.planned.owner, carrier, root_present) {
            return H2RecordGate::NotConnected;
        }
        let audible_cluster = match self.h2_cluster_gate(self.attachment_cluster(owner)) {
            ClusterGate::Open => true,
            ClusterGate::Closed => false,
            ClusterGate::Path(path) => path < H2_MAXIMUM_CLUSTER_DISTANCE,
        };
        if !audible_cluster {
            return H2RecordGate::ClusterSkipped;
        }
        if looping.flags.fake_spatialization_with_distance {
            return H2RecordGate::Tested { in_range: true };
        }
        let maximum = self.attachment_maximum(owner, looping);
        let position = Self::owner_point(owner, a.marker);
        let d = [position[0] - self.listener.position[0], position[1] - self.listener.position[1], position[2] - self.listener.position[2]];
        H2RecordGate::Tested { in_range: maximum * maximum >= d[0] * d[0] + d[1] * d[1] + d[2] * d[2] }
    }

    /// Halo 2: a `combine all 3d playback` loop is one loop for all its
    /// instances (keyed by definition, `0x4F3B30`), refreshed by each
    /// instance's record in turn, so it lives while any instance's record
    /// is refreshed ([`Self::h2_attachment_refreshes`]) and is deleted
    /// only when none is.
    fn h2_shared_loop_refreshes(&self, looping: &LoopingSoundDefinition) -> bool {
        (0..self.owners.len()).filter(|&i| self.owners[i].present && self.combines(i, looping)).any(|i| {
            self.owners[i].planned.attachments.iter().filter(|a| a.looping.path.eq_ignore_ascii_case(&looping.path)).any(|a| self.h2_attachment_refreshes(i, a, looping))
        })
    }

    /// The maximum distance of [`Self::reach_attachment_in_range`] and
    /// [`Self::h2_attachment_refreshes`].
    fn attachment_maximum(&self, owner: &WorldOwner, looping: &LoopingSoundDefinition) -> f32 {
        let overridden = owner.planned.sound_scenery.and_then(|s| s.distances).map(|p| p.maximum).filter(|m| m.is_finite() && *m > 0.0);
        overridden.unwrap_or_else(|| {
            let attached = owner.attached.iter().find(|a| a.looping.as_deref().is_some_and(|l| std::ptr::eq(l, looping)));
            attached.map_or_else(|| self.loop_maximum(looping), |a| a.maximum)
        })
    }

    /// A loop's own maximum distance (its definition's, its sounds' and
    /// their classes').
    fn loop_maximum(&self, looping: &LoopingSoundDefinition) -> f32 {
        crate::sound::game_sound_spatialization::loop_distance_bounds(self.plan.game, looping, &|p| self.plan.sound(p), &|c| self.plan.tables.classes.class(c).cloned()).map_or(0.0, |b| b.maximum)
    }

    /// Record, once per owner and attachment, that it is out of range.
    fn note_out_of_range(&mut self, index: usize, a: &PlannedAttachment, looping: &LoopingSoundDefinition) {
        let Some(owner) = self.owners.get(index) else { return };
        let maximum = self.attachment_maximum(owner, looping);
        let detail = if self.plan.game == GameId::Halo2 {
            format!(
                "{}: no listener within its maximum distance ({maximum} world units), or its object's cluster not audible from the listener's, so the game skips its refresh and deletes the loop; it returns when the listener does (halo2_tag_test 0x451950, 0x457FB0, 0x4F2830)",
                looping.path
            )
        } else if crate::sound::sound_loops_halo3::applies(self.plan.game) {
            format!(
                "{}: its object neither active nor in the listener's PVS, or no listener within its maximum distance ({maximum} world units), so the game sound walk skips its refresh and the loop is deleted at the next sound update; it returns under the loop command, without `in` (Ares game_sound.cpp:2826, 4208; process_looping_sounds; ODST 0x1404B4CD0, 0x140571CA0)",
                looping.path
            )
        } else {
            format!("{}: no listener within its maximum distance ({maximum} world units), so the game skips its refresh and the loop expires; it re-enters when the listener comes within range (reach_tag_test 0x1401fb550, reach-expiry.md)", looping.path)
        };
        let role = self.role(owner.id, ProducerKind::Attachment, u32::from(a.ordinal), 0);
        self.record_owner_once(index, format!("out of range:{}:{}", a.ordinal, self.now.tick.0), Some(role), SilenceReason::Retired, detail);
    }

    /// The loop definition for `path`: always the authored one. A Halo 2
    /// loop's `remastered looping sound` is not swapped in here: the
    /// controller of the original creates the remastered peer itself in
    /// remastered mode (`0x455790`) and mutes either side by edition, so an
    /// edition toggle can switch between the two running controllers
    /// (h2-paired-loops.md, h2-pending.md; `looping_sound_manager`).
    fn looping_for(&self, path: &str) -> Option<Arc<LoopingSoundDefinition>> {
        self.plan.looping(path)
    }

    fn sound_for(&self, path: &str) -> Option<Arc<SoundDefinition>> {
        let sound = self.plan.sound(path)?;
        if self.plan.game == GameId::Halo2
            && self.settings.h2_remastered
            && let Some(redirect) = sound.remastered.as_deref()
            && let Some(r) = self.plan.sound(redirect)
        {
            return Some(r);
        }
        Some(sound)
    }

    fn role(&self, owner: OwnerId, producer: ProducerKind, ordinal: u32, part: u32) -> RoleId {
        RoleId { owner, producer, ordinal, part }
    }


    /// A loop's inputs from its owner's functions (see [`LoopInputs`]).
    ///
    /// A function's value is the object's own, worked out by the preview's
    /// simulation (`ObjectStates::function`); NaN is its inactive bit, and
    /// an inactive scale is silence, never full scale: an unoccupied seat
    /// and an occupied one at zero input are different states
    /// (producer-state.md, vehicle-inputs.md). A loop with no primary scale
    /// function plays at full scale.
    ///
    /// `turn off with` is an enabling condition, not an off switch, and part
    /// of the scale function itself: whoever evaluates the scale has asked
    /// it, and gives an inactive scale while it is off
    /// ([`Self::activity_unavailable`]; producer-state.md: H2
    /// through H2AMP's `sound_engine_power` with `turn off with =
    /// driver_seat_occupied`).
    ///
    /// The alternate loop plays while the alternate function is above 0.5
    /// (Reach Sapien `0x1411A1320`: `value > 0.5`, the value 0 where nothing
    /// answers).
    fn loop_inputs(owner: &WorldOwner, l: &OwnerLoop) -> LoopInputs {
        let audition = (l.producer == ProducerKind::Attachment).then(|| owner.audition_loops.get(&l.ordinal).copied()).flatten();
        let alternate = l.secondary.and_then(|function| owner.function(function)).is_some_and(|v| v > 0.5);
        if let Some(on) = audition {
            return LoopInputs { scale: if on { 1.0 } else { 0.0 }, alternate, unavailable: (!on).then_some("audition off") };
        }
        let scale = match l.primary {
            None => l.fixed_scale.filter(|v| v.is_finite()).map_or(1.0, |v| v.clamp(0.0, 1.0)),
            Some(function) => owner.function(function).unwrap_or(0.0).clamp(0.0, 1.0),
        };
        let unavailable = Self::activity_unavailable(owner, l.primary);
        LoopInputs { scale, alternate, unavailable }
    }

    /// The function that closes a loop record's activity gate
    /// ([`LoopInputs::unavailable`]): the primary scale function while it is
    /// inactive. `None`: the record is active.
    ///
    /// Every title asks that one function and reads only its active bit:
    /// Halo CE tag_test `0x87B0C0` → `0x803500`; Halo 2 tag_test `0x457FB0`;
    /// Halo 3 Ares `game_sound.cpp:4158`; ODST atlas `0x1404B2350`; Reach
    /// 360 `0x82FCED58`; Halo 4 Sapien `0x140620260`; H2AMP Sapien
    /// `0x14061E100`. The function's `turn off with` is already in that bit:
    /// its own evaluation asks the gate (Ares `objects.cpp:8763`; Sapien
    /// Reach `0x14107FAD0`, Halo 4 `0x14120DE40`, H2AMP `0x1411CA350`), so
    /// the gate is never a second input here.
    ///
    /// Shared by a running loop's inputs, the record walks
    /// (`sound_combined_halo2`, `sound_range_halo2` §4) and the Wwise
    /// titles' [`attachment_gate`].
    fn activity_unavailable(owner: &WorldOwner, primary: Option<u16>) -> Option<&'static str> {
        primary.filter(|function| owner.function(*function).is_none()).map(|function| owner.function_name(function))
    }

    /// Why a loop may not start yet: its primary scale function is
    /// unavailable (inactive at rest: the loop activity gate fails, CE
    /// `0x87b146`, H2 `0x45810a`, H3 `0x180159ae4`, Reach `0x1401fb696`;
    /// producer-state.md), or, on Halo CE, its named marker does not
    /// resolve (CE `0x8037a0`: a nonempty name that misses prevents the
    /// allocation; family-lifetimes.md, producers.md #3).
    fn loop_gate(&self, index: usize, slot: usize) -> Option<(SilenceReason, String)> {
        let owner = self.owners.get(index)?;
        let l = owner.loops.get(slot)?.as_ref()?;
        if let Some(name) = Self::loop_inputs(owner, l).unavailable {
            let seat = if self.is_unit(owner) { " (no driver or controller in the preview: a seat-gated loop stays silent)" } else { "" };
            return Some((SilenceReason::InputUnavailable, format!("{}: scale function `{name}` is inactive{seat} (producer-state.md, vehicle-inputs.md)", l.looping.path)));
        }
        if self.plan.game == GameId::HaloCe
            && let Some(marker) = l.marker.filter(|m| owner.marker_lost(*m))
        {
            return Some((SilenceReason::MissingMarker, format!("{}: marker `{}` does not resolve; Halo CE allocates nothing (family-lifetimes.md)", l.looping.path, owner.marker_name(marker))));
        }
        if let Some(marker) = effect_location_lost(self.plan.game, owner, l) {
            return Some((SilenceReason::MissingMarker, format!("{}: effect loop location `{marker}` does not resolve; the slot is not eligible until it does (effect-cadence.md #7, effect-producers.md #10)", l.looping.path)));
        }
        // Halo 2: an effect record's loop exists only while the record
        // walk's range gate refreshes it (`sound_combined_halo2`,
        // `0x451950` → `0x457FB0`).
        if let Some(detail) = self.h2_effect_range_gate(index, slot) {
            return Some((SilenceReason::Retired, detail));
        }
        None
    }

    /// Halo 2 onward: an effect's loop slot is eligible only while its
    /// location resolves (effect-cadence.md #7: an H2 unbound slot whose
    /// location lookup fails loses eligibility and regains it when the
    /// location returns; effect-producers.md #10: a lost location is
    /// rejected, not moved to the origin). A running slot whose location is
    /// lost takes its normal stop and a held copy waits for the location
    /// ([`Self::loop_gate`]); when it returns, the copy starts and replaces
    /// the stopping one ([`Self::replace_stopping_peers`]).
    fn gate_effect_loop_locations(&mut self, index: usize, batch: &mut SoundBatch) {
        let game = self.plan.game;
        let Some(owner) = self.owners.get(index) else { return };
        let lost: Vec<(usize, String)> = owner
            .loops
            .iter()
            .enumerate()
            .filter_map(|(slot, l)| {
                let l = l.as_ref()?;
                if l.stopping || l.waiting.is_some() {
                    return None;
                }
                effect_location_lost(game, owner, l).map(|m| (slot, m))
            })
            .collect();
        for (slot, marker) in lost {
            let (owner_id, held) = {
                let owner = &self.owners[index];
                let Some(Some(l)) = owner.loops.get(slot) else { continue };
                let seed = SoundRandom::seeded(&[u64::from(owner.id.slot), u64::from(owner.id.generation), 0xeffe_0000 | u64::from(l.ordinal), u64::from(l.effect.map_or(0, |e| e.instance)), self.now.tick.0]).0;
                let held = OwnerLoop { controller: LoopingSoundController::new(self.h2_controller_definition(&l.looping), seed), stopping: false, waiting: Some(SilenceReason::MissingMarker), combined: Combined::No, ..l.clone() };
                (owner.id, held)
            };
            let role = self.role(owner_id, held.producer, held.ordinal, 0);
            let path = held.looping.path.clone();
            self.drive_loop(index, slot, LoopDrive::Stop(LoopStop::Normal), batch);
            self.owners[index].add_loop(held);
            self.record(Some(role), None, SilenceReason::MissingMarker, format!("{path}: effect loop location `{marker}` lost; the slot stops until it resolves again (effect-cadence.md #7)"));
        }
    }

    /// Halo 4 / H2AMP: whether owner `index` has its own emitter (object
    /// `+604`) for the producers that prefer it
    /// (`sound_combiners::object_has_emitter`, the pool's every
    /// allocation traced): a biped always (the preview's units never die);
    /// a weapon while readied ([`Self::weapon_readied`]); a vehicle while
    /// its seat walk finds anybody ([`Self::seat_query`]); every other type
    /// never. `None` only for an owner that is gone or has no object type.
    fn owner_has_emitter(&self, index: usize) -> Option<bool> {
        use crate::sound::sound_combiners::{EmitterInputs, EmitterKind, object_has_emitter};
        let owner = self.owners.get(index)?;
        let kind = match owner.planned.kind? {
            ObjectType::Biped => EmitterKind::Biped,
            ObjectType::Weapon => EmitterKind::Weapon,
            ObjectType::Vehicle => EmitterKind::Vehicle,
            _ => EmitterKind::Other,
        };
        let inputs = EmitterInputs {
            dead: false,
            readied: kind == EmitterKind::Weapon && self.weapon_readied(index),
            seats: if kind == EmitterKind::Vehicle { self.seat_query(index) } else { Default::default() },
        };
        Some(object_has_emitter(kind, inputs))
    }


    /// Whether weapon owner `index` is held readied by a unit, which gives
    /// it an emitter (`weapon_ready` H4 `0x140EA8880`, H2AMP
    /// `0x140EA72E0`; `sound_combiners::weapon_has_emitter`):
    ///
    /// - a weapon in a unit's hands (`PlannedOwner::held`), whichever the
    ///   hand: H2AMP's unit readying `0x140F44130` (Ares
    ///   `unit_action_weapon_ready`, `weapon_actions.cpp:524`) takes it as
    ///   its `primary_weapon` argument (`r8b`), stores the weapon in the
    ///   current weapon set at that hand's slot (`unit +0x63A + hand`,
    ///   `0x140F44534`), then calls `weapon_ready` `0x140EA72E0` at
    ///   `0x140F44614` either way, so a dual wielder's left-hand weapon is
    ///   readied as its right-hand one is; Halo 4 has no dual wielding. The
    ///   preview's units never die (the biped rule), so the holder is a
    ///   living one;
    /// - a model variant child weapon: never (no unit readies it; object
    ///   creation makes it, `_object_source_parent`);
    /// - a placed weapon, or the standalone weapon seen from the preview
    ///   camera: never; in the game a weapon no unit holds lies in the
    ///   world and has no emitter;
    /// - the standalone weapon seen from its own first-person camera
    ///   ([`SoundSettings::first_person`]): readied. **[Preview choice: in
    ///   the game a first-person weapon is always in the local player's
    ///   unit's hands, readied; the preview has no unit behind the view, so
    ///   the view stands for that holder. The game's rule itself, "only a
    ///   weapon a unit holds", is traced.]**
    fn weapon_readied(&self, index: usize) -> bool {
        if !self.owner_is(index, ObjectType::Weapon) {
            return false;
        }
        self.owners[index].planned.held.is_some() || self.is_first_person(index)
    }

    /// The standalone root vehicle a local player drives in the preview:
    /// the root vehicle under the "Player controlled" toggle
    /// ([`Self::is_player`]). The preview spawns no driver; the toggle on
    /// a vehicle stands for a local player's unit seated in it. **[inferred:
    /// that the toggle seats the player's unit in the vehicle; the game's
    /// rule over a seated unit is traced (`sound_combiners::vehicle_seat_query`).]**
    fn player_driven_vehicle(&self) -> Option<usize> {
        let root = self.owners.iter().position(|o| o.present && o.is_opened())?;
        (self.is_player(root) && self.owner_is(root, ObjectType::Vehicle)).then_some(root)
    }

    /// The seat walk's view of every owner (`sound_combiners::SeatNode`):
    /// a child's parent, whether it is a unit; plus the driver
    /// [`Self::player_driven_vehicle`] stands for, a unit with a local
    /// player seated in that vehicle.
    ///
    /// - `seat_link` (`_object_created_with_parent_bit`): every present
    ///   model variant child. Object creation sets the bit for an object
    ///   whose source is `_object_source_parent` (H4 `0x140E48050` at
    ///   `0x140E489A7`), and only a detach clears it (Ares
    ///   `object_detach_immediate`); a variant's children
    ///   ([`ObjectOrigin::VariantChild`]) are made with the parent and never
    ///   detached. A held weapon ([`ObjectOrigin::Held`]) was made and
    ///   attached by the unit's inventory, so it lacks the bit. So a
    ///   turret that is its vehicle's variant child climbs to the vehicle,
    ///   and the vehicle looks into the turret's own unit children.
    /// - `top_level_for_aoe_damage`: the owner's own unit definition's
    ///   `flags` option (`ObjectSounds::top_level_for_aoe_damage`; H4
    ///   `0x140E6B584`): a variant child unit that has it stops the climb.
    /// - `has_actor` (`actor_index`, `+1156`): never; the preview runs no AI.
    /// - `has_player`: only the driver node; none of the preview's owners
    ///   is a player's unit while seated (only the standalone root can be,
    ///   and it has no parent).
    fn seat_nodes(&self) -> Vec<crate::sound::sound_combiners::SeatNode> {
        use crate::sound::sound_combiners::SeatNode;
        let mut nodes: Vec<SeatNode> = self
            .owners
            .iter()
            .enumerate()
            .map(|(index, o)| SeatNode {
                parent: self.carrier(index),
                is_unit: o.present && self.is_unit(o),
                seat_link: o.present && matches!(o.planned.origin, Some(ObjectOrigin::VariantChild { .. })),
                top_level_for_aoe_damage: o.planned.sounds.top_level_for_aoe_damage,
                ..SeatNode::default()
            })
            .collect();
        if let Some(vehicle) = self.player_driven_vehicle() {
            nodes.push(SeatNode { parent: Some(vehicle), is_unit: true, has_player: true, local_player: true, ..SeatNode::default() });
        }
        nodes
    }

    /// The vehicle seat query on owner `vehicle` (H4 `0x140F20770`, H2AMP
    /// `0x140F1F680`; `sound_combiners::vehicle_seat_query`) over
    /// [`Self::seat_nodes`].
    fn seat_query(&self, vehicle: usize) -> crate::sound::sound_combiners::SeatQuery {
        crate::sound::sound_combiners::vehicle_seat_query(&self.seat_nodes(), vehicle)
    }

    /// Whether an owner is a unit (a biped, vehicle or giant).
    fn is_unit(&self, owner: &WorldOwner) -> bool {
        matches!(owner.planned.kind, Some(ObjectType::Biped | ObjectType::Vehicle | ObjectType::Giant))
    }

    /// The present owner that carries owner `index`: its parent, for a
    /// variant's child or a held weapon.
    fn carrier(&self, index: usize) -> Option<usize> {
        self.find_owner(SourceOwner::Object(self.owners.get(index)?.carrier()?))
    }

    /// How late a one-shot may start, from its class's `cache miss mode`.
    ///
    /// `postpone` waits for the recording (all four tested titles reached
    /// selection at 301 ms; h3-cold-admission.md #3: class 33 still waiting
    /// at 350 ms). `discard` drops a sound still pending past the title's
    /// window: 250 ms for Halo 3, ODST and Reach (audio-clock.md, stop at
    /// 251), the first pending scan for Halo 2 (audio-clock.md: `0x47cf80`
    /// stopped it at the first miss, tested at 1 ms; h2-pending.md: the
    /// non-postponing control took reason 14 and was deleted before channel
    /// admission, and a later ready cache entry did not start it; one world
    /// update here). Rechecked against h2-cue-channels.md / h2-cue-pool.md:
    /// the Marine cues that wait for readiness are class 20, `postpone`, so
    /// they keep waiting (and bind late) under the postpone arm above; only
    /// `discard` classes are cut at the first scan.
    /// Halo CE stops it at its first due pending scan too (`0x881B80`);
    /// both through [`discard_window_ms`] with one world update. Wwise titles
    /// do their own pending handling (posts keep 250 ms). A sound with no
    /// class discards.
    fn one_shot_lateness_ms(&self, class: Option<&SoundClass>) -> f32 {
        let mode = class.map_or(CacheMissMode::Discard, |c| c.cache_miss_mode);
        discard_window_ms(self.plan.game, mode, 1000.0 / self.tick_rate.max(1.0))
    }

    /// The fade shape of a classic loop voice whose sound is of `class`: the
    /// class's loop fade mode (`loop fade out is linear`, Halo 2 through
    /// Reach; [`FadeCurve::loop_fade`]); a sound with no class takes the
    /// title's classic shape.
    fn loop_fade_curve(&self, class: Option<&SoundClass>) -> FadeCurve {
        match class {
            Some(c) => FadeCurve::loop_fade(self.plan.game, c.loop_fade_curve()),
            None => FadeCurve::classic(self.plan.game),
        }
    }

    /// What `sound`'s class gives admission: its priority and limits, and
    /// contract 5's flags (`don't promote priority by proximity` 0x2000,
    /// `is speech`, Reach's `max sounds per class`). No class: none (priority
    /// 0, unlimited, not promoted).
    fn class_rules(&self, sound: &SoundDefinition) -> ClassRules {
        match self.plan.tables.classes.class(sound.class) {
            Some(c) => ClassRules::from_class(c, !c.no_proximity_promotion, c.is_speech, c.max_sounds_per_class),
            None => ClassRules::without_class(),
        }
    }

    /// The admission identity of owner `index` (its slot and generation:
    /// a recreated owner is another owner); `None` unowned.
    fn owner_identity(&self, owner: Option<usize>) -> Option<u64> {
        owner.and_then(|i| self.owners.get(i)).map(|o| (u64::from(o.id.slot) << 32) | u64::from(o.id.generation))
    }

    /// The speaker owner `owner` speaks for: the root of its attachment
    /// chain, followed through live parents only (reach-speech.md: the
    /// object tracker's callback `0x1401ee660` → `0x140d48420` walks the
    /// parent at object `+20` while the attached flag `0x02000000` is set;
    /// a child's owner here is attached to its parent; a parent that is no
    /// longer present ends the walk, as a missing peer did not match). The
    /// walk runs when the candidate is built, at admission of a ready
    /// request (the callback first ran at ready admission). `None` when
    /// unowned.
    fn speaker_identity(&self, owner: Option<usize>) -> Option<u64> {
        let mut index = owner?;
        for _ in 0..PARENT_STEPS {
            match self.carrier(index) {
                Some(p) => index = p,
                None => break,
            }
        }
        self.owner_identity(Some(index))
    }

    /// `request` of `sound` as an admission candidate, placed at `spatial`.
    fn candidate(&self, request: RequestId, sound: &SoundDefinition, owner: Option<usize>, spatial: &VoiceSpatial, looping: bool) -> Candidate {
        Candidate {
            request: request.serial,
            owner: self.owner_identity(owner),
            speaker: self.speaker_identity(owner),
            definition: sound.path.clone(),
            class: sound.class,
            rules: self.class_rules(sound),
            encoding: encoding_of(sound.encoding),
            spatialized: spatial.spatialized,
            high_rate: sound.ce_44khz,
            distance: spatial.distance,
            subpriority: sound.sub_priority,
            // The rule this request was selected under (Reach
            // `0x1400CAA40`); `-1` for none.
            promotion_rule: self.promoted_rules.get(&request).copied().unwrap_or(-1),
            looping,
        }
    }

    /// Remember the Reach promotion rule `request` was selected under (its
    /// admission candidate's, sound `+216`), when it has one (`rule ≥ 0`),
    /// keeping only the rules of requests still live or held.
    fn note_promotion(&mut self, request: RequestId, rule: i8) {
        if rule < 0 {
            return;
        }
        let held: HashSet<RequestId> = self.held.iter().map(|h| h.request).collect();
        let live = &self.live;
        self.promoted_rules.retain(|id, _| live.contains_key(id) || held.contains(id));
        self.promoted_rules.insert(request, rule);
    }

    /// Ask the title's channel admission for `request` (spec §8.3;
    /// [`sound_admission`]: the class limits first, then a channel of a
    /// compatible type, free or won from the weakest incumbent; Halo CE,
    /// Halo 2, Halo 3 / ODST and Reach each by their own measured rules;
    /// Halo 4 and H2AMP admit inside Wwise). Whether it holds a channel.
    ///
    /// A refusal is recorded as `GameLimit` with the rule and its native
    /// stop reason (`record_refusal`: once per request; a virtual loop
    /// asking again is not re-recorded). Every incumbent it displaced is
    /// stopped ([`Self::displace`]).
    #[allow(clippy::too_many_arguments)]
    fn admit(&mut self, request: RequestId, role: RoleId, sound: &SoundDefinition, owner: Option<usize>, spatial: &VoiceSpatial, looping: bool, now_ms: f64, record_refusal: bool, batch: &mut SoundBatch) -> bool {
        self.admit_checked(request, role, sound, owner, spatial, looping, now_ms, record_refusal, batch).is_ok()
    }

    /// [`Self::admit`], distinguishing a refusal from a pending cue cancellation.
    #[allow(clippy::too_many_arguments)]
    fn admit_checked(&mut self, request: RequestId, role: RoleId, sound: &SoundDefinition, owner: Option<usize>, spatial: &VoiceSpatial, looping: bool, now_ms: f64, record_refusal: bool, batch: &mut SoundBatch) -> Result<(), AdmissionError> {
        if self.is_wwise() {
            return Ok(());
        }
        let game = self.plan.game;
        let candidate = self.candidate(request, sound, owner, spatial, looping);
        match self.admit_candidate(&candidate, now_ms)? {
            sound_admission::Admission::Admitted { evicted, .. } => {
                for (victim, reason) in evicted {
                    self.displace(RequestId { world: self.id, serial: victim }, reason, sound, request, batch);
                }
                Ok(())
            }
            sound_admission::Admission::Refused(reason) => {
                if record_refusal {
                    let class = self.plan.tables.classes.class(sound.class).map_or_else(|| "none".to_owned(), |c| c.name.clone());
                    let what = if looping && self.plan.rules.refused_loop_sound_is_lost {
                        // CE `0x881B80` → `0x886030`; H2 `0x42C5E0` →
                        // `0x4326E0` reason 7; Ares
                        // `sound_manager.cpp:3483`; Reach `0x1400c6430` →
                        // `0x1400cf7d0`.
                        "deleted; its track starts a new sound at the loop's next refresh"
                    } else if looping {
                        "kept virtual until a channel frees"
                    } else if reason == StopReason::NoChannel && self.plan.rules.exhaustion_keeps_eligible {
                        "kept eligible; it asks again each update (voice-onset.md)"
                    } else {
                        "not played"
                    };
                    self.record(Some(role), Some(request), SilenceReason::GameLimit, format!("{}: refused a channel by {} (class {class}); {what}", sound.path, stop_rule(game, reason)));
                }
                Err(AdmissionError::Refused(reason))
            }
        }
    }

    fn admit_candidate(&mut self, candidate: &Candidate, now_ms: f64) -> Result<sound_admission::Admission, AdmissionError> {
        use sound_admission::Admission;
        let game = self.plan.game;
        let cancelling: Vec<_> = self.live.iter().filter_map(|(id, r)| (r.cancel_before_start && r.channel).then_some(id.serial)).collect();
        if cancelling.is_empty() {
            return Ok(self.admission.admit(game, candidate, now_ms));
        }

        // Keep the incumbent's slot until feedback settles the start race.
        // Speculative admission must not evict a cue whose start feedback
        // could still be in flight.
        let mut with_cues = self.admission.clone();
        let decision = with_cues.admit(game, candidate, now_ms);
        if let Admission::Admitted { evicted, .. } = &decision
            && evicted.iter().any(|(victim, _)| cancelling.contains(victim))
        {
            return Err(AdmissionError::AwaitingCueCancel);
        }
        if !matches!(&decision, Admission::Admitted { evicted, .. } if evicted.is_empty()) {
            let mut without_cues = self.admission.clone();
            for serial in cancelling {
                without_cues.release(serial);
            }
            let without = without_cues.admit(game, candidate, now_ms);
            let unchanged = match (&decision, &without) {
                (Admission::Admitted { evicted: current, .. }, Admission::Admitted { evicted: after_cancel, .. }) => current == after_cancel,
                (Admission::Refused(current), Admission::Refused(after_cancel)) => current == after_cancel,
                _ => false,
            };
            if !unchanged {
                return Err(AdmissionError::AwaitingCueCancel);
            }
        }
        self.admission = with_cues;
        Ok(decision)
    }

    /// Stop `victim`, displaced by `challenger` (a `by` sound) under
    /// `reason`, with no fade (h3-channels.md "What eviction releases").
    /// Recorded as `GameLimit` with the incumbent, the challenger and the
    /// rule.
    ///
    /// - A one-shot stops at once and is forgotten.
    /// - A loop's track voice is stopped too, not kept as a silent session
    ///   voice: the games delete a preempted sound and notify its tracker
    ///   (H3 `0x1800AB4F0` delivers the stop reason and deletes the datum,
    ///   h3-capacity.md "Deferred notification"; Reach retired the
    ///   displaced `sparky` with reason 12, reach-channels.md), and the
    ///   loop tracker clears the track's primary sound (Ares
    ///   `looping_sound_stop`, Reach `0x14026ED50`). The loop keeps its
    ///   logical state and starts the track again as a new sound at its
    ///   next update ([`LoopingSoundController::lose_voice`]); that sound
    ///   asks admission again and, refused, is deleted in its turn on Halo
    ///   CE, Halo 2, Halo 3 and Reach (the track tries again at each update,
    ///   [`SoundRules::refused_loop_sound_is_lost`]) or held without a session voice
    ///   until a channel frees elsewhere ([`Self::readmit`]). It returns from a new
    ///   body permutation's chunk 0 with the 500 ms fade-back-in, not at the
    ///   elapsed phase (Ares `looping_sound_manager.cpp:720–812`; Reach
    ///   `0x140273020`).
    /// - Any other loop voice (an overlap, a stopping loop's voice) is
    ///   stopped and kept until its `Ended` reaches its controller.
    fn displace(&mut self, victim: RequestId, reason: StopReason, by: &SoundDefinition, challenger: RequestId, batch: &mut SoundBatch) {
        let rule = stop_rule(self.plan.game, reason);
        let Some(r) = self.live.get(&victim) else { return };
        let (role, path, persistent, kind) = (r.role, r.sound.path.clone(), r.persistent, r.kind.clone());
        let fade_ms = self.preemption_fade_ms(reason, r.started);
        batch.push(SoundOp::Cancel { request: victim, fade_ms });
        if persistent {
            let track = self.loop_controller_mut(&kind, victim).and_then(|controller| controller.lose_voice(victim));
            match track {
                Some(_) => {
                    // The controller forgot the voice: its late `Ended`
                    // is only counted.
                    self.live.remove(&victim);
                    self.record(Some(role), Some(victim), SilenceReason::GameLimit, format!("{path}: lost its channel to {} ({challenger}) under {rule}; voice stopped, its track starts a new sound when a channel frees", by.path));
                }
                None => {
                    if let Some(r) = self.live.get_mut(&victim) {
                        r.channel = false;
                        r.retired = true;
                    }
                    self.record(Some(role), Some(victim), SilenceReason::GameLimit, format!("{path}: lost its channel to {} ({challenger}) under {rule}; voice stopped", by.path));
                }
            }
            return;
        }
        // An impulse is forgotten now (its late `Ended` is only counted); a
        // loop's detail stays until its `Ended` reaches its controller.
        if matches!(kind, RequestKind::Impulse { .. }) {
            self.live.remove(&victim);
            self.wwise_posts.remove(&victim);
            self.external_sources.remove(&victim);
        }
        self.record(Some(role), Some(victim), SilenceReason::GameLimit, format!("{path}: replaced by {} ({challenger}) under {rule}", by.path));
    }

    /// How fast a displaced voice stops: Reach's replaced speech line over
    /// [`REACH_SPEECH_STOP_FADE_MS`]; a running voice in Halo 3 and Reach
    /// (the session reported its piece started, `started`, and the scene is
    /// not paused — a paused platform voice was stopped and its running
    /// flag cleared) over [`RUNNING_VOICE_RELEASE_MS`]; anything else at
    /// once ([`PREEMPTION_FADE_MS`]). Halo 2 (`AIL_end_sample`) and ODST
    /// (`Stop` + `FlushSourceBuffers`) always stop at once: their platform
    /// stops request no release ([`PREEMPTION_FADE_MS`] has the addresses).
    /// Halo CE stops at once as well (DirectSound `Stop`, or a silenced
    /// ring; [`PREEMPTION_FADE_MS`]). Halo 4 and H2AMP never reach here
    /// (the world displaces no Wwise post); their middleware limiter kills
    /// with a zero transition ([`WWISE_LIMIT_KILL_TRANSITION_MS`]).
    pub(crate) fn preemption_fade_ms(&self, reason: StopReason, started: bool) -> f32 {
        match self.plan.game {
            GameId::HaloReach if reason == StopReason::Speech => REACH_SPEECH_STOP_FADE_MS,
            GameId::Halo3 | GameId::HaloReach if started && !self.paused => RUNNING_VOICE_RELEASE_MS,
            GameId::Halo4 | GameId::Halo2Amp => WWISE_LIMIT_KILL_TRANSITION_MS,
            // Halo CE, Halo 2, ODST, and Halo 3 / Reach voices not running.
            // Campaign Evolved and Halo 5 have no traced stop [inferred].
            _ => PREEMPTION_FADE_MS,
        }
    }

    /// Reach: ambience handle `id`'s slewed scale, the sound scale its
    /// background voices play at (`0x1401F36C0`'s `+8`, which
    /// `game_looping_sound_get_source` gives the loop as its scale; see
    /// [`crate::sound::sound_environment_state::AmbienceLevel`]). `None` for
    /// the other titles and for a handle without Reach channels.
    fn background_scale(&self, id: u32) -> Option<f32> {
        (self.plan.game == GameId::HaloReach).then(|| self.environment.ambience.channels_of(id).map(|(scale, _)| scale)).flatten()
    }

    /// [`Self::background_scale`] of the ambience handle whose background
    /// loop owns `request`.
    fn background_request_scale(&self, request: RequestId) -> Option<f32> {
        if self.plan.game != GameId::HaloReach {
            return None;
        }
        self.background_scale(self.background_controller(request)?.0)
    }

    /// The gain a background loop's voice takes from its ambience handle,
    /// dB; 0 for every other voice, a transition cue included.
    fn ambience_gain_db(&self, r: &LiveRequest) -> f32 {
        let gain = (r.role.producer == ProducerKind::Background).then(|| self.environment.ambience.gain_of(r.role.ordinal)).flatten();
        crate::sound::sound_environment_state::gain_to_db(gain.unwrap_or(1.0))
    }

    /// The classic background loop that owns `request`, with its ambience
    /// handle.
    fn background_controller(&self, request: RequestId) -> Option<(u32, &LoopingSoundController)> {
        self.environment.backgrounds.iter().find_map(|(id, voice)| match voice {
            BackgroundVoice::Classic(controller) if controller.owns(request) => Some((*id, controller)),
            _ => None,
        })
    }

    /// The pitch and level the loop of `kind` gives `request`, one of its
    /// tracks' voices ([`LoopingSoundController::track_voice`]).
    fn track_voice(&self, kind: &RequestKind, request: RequestId) -> Option<crate::sound::game_sound_spatialization::TrackVoice> {
        match *kind {
            RequestKind::Loop { owner, slot } => self.owners.get(owner)?.loops.get(slot)?.as_ref()?.controller.track_voice(request),
            RequestKind::Background => self.background_controller(request)?.1.track_voice(request),
            RequestKind::Impulse { .. } => None,
        }
    }

    /// Halo 2 to Reach: whether detail `request` of a background loop plays
    /// from a point in the world, though its loop is not positioned: the
    /// listener's place at its start plus its random offset, where it stays
    /// (Halo 2 Sapien `0x6EBAD0`; Halo 3 Ares
    /// `detail_sound_build_impulse_definition`,
    /// `looping_sound_manager.cpp:2207`; ODST `atlas_tag_test`
    /// `0x1405700A0`; Reach Sapien `0x140751440`). Not a detail that is not
    /// offset ([`LoopingSoundController::offsets_details`]), and not in Halo
    /// CE, whose offset is relative to the listener's head (`0x8875E0`).
    fn background_detail_has_a_point(&self, request: RequestId) -> bool {
        let game = self.plan.game;
        matches!(game, GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach) && self.background_controller(request).is_some_and(|(_, controller)| controller.offsets_details(game))
    }

    /// The classic loop controller that owns `request` of `kind`: an
    /// owner's loop or an ambience handle's background loop.
    fn loop_controller_mut(&mut self, kind: &RequestKind, request: RequestId) -> Option<&mut LoopingSoundController> {
        match *kind {
            RequestKind::Loop { owner, slot } => self.owners.get_mut(owner)?.loops.get_mut(slot)?.as_mut().map(|l| &mut l.controller),
            RequestKind::Background => self.environment.backgrounds.iter_mut().find_map(|(_, voice)| match voice {
                BackgroundVoice::Classic(controller) if controller.owns(request) => Some(controller),
                _ => None,
            }),
            RequestKind::Impulse { .. } => None,
        }
    }

    /// What owner `index`'s loop `slot` needs to decide whether a new track
    /// sound may be created ([`LoopContext::track_sound_gate`]), or `None`
    /// where the title has no such gate:
    ///
    /// - Halo 2 and Halo 3 test the loop's source against each listener
    ///   before creating a track sound (Halo 2 `0x4F2010` → `0x433370` with
    ///   minimum 0 and the maximum of `0x4320B0`; Ares
    ///   `looping_sound_new_sound` → `source_really_audible`; ODST the same,
    ///   `0x140571250` → `0x14033D700`). Halo 3 and ODST also test the
    ///   sound's silence distance and the cluster test
    ///   ([`crate::sound::sound_loops_halo3::track_sound_admitted`]). Reach
    ///   was not read for this path ([`SoundRules::tracks_gate_on_range`]).
    /// - Halo 2's test includes the cluster audibility test `0x4F0AE0`
    ///   ([`ClusterGate`]).
    /// - A combined loop's host (Halo 2 `combine all 3d playback`): every
    ///   instance's refresh copies its own source into the shared loop
    ///   (`0x4F3B30`: the source copy precedes the track walk) and then
    ///   tries `0x4F2010` for each track without a sound, so a track sound
    ///   is created at the first refresh of the update whose source passes;
    ///   the gate is each refreshing instance's source, any of which
    ///   admits. A member drives nothing.
    /// - The first-person view's own object is unspatialized (`0x433370`
    ///   takes any listener for a source that is not 3D when its minimum,
    ///   here 0, is not above 0.001): no gate.
    fn track_range(&self, index: usize, slot: usize) -> Option<TrackRange> {
        // Halo 3 / ODST test the first-person view's own (unspatialized)
        // source too: it is heard only with a silence distance of at most
        // 0.001 (`source_audible_internal`; [`Self::track_source`]).
        if !self.plan.rules.tracks_gate_on_range || (self.is_first_person(index) && !crate::sound::sound_loops_halo3::applies(self.plan.game)) {
            return None;
        }
        let owner = self.owners.get(index)?;
        let l = owner.loops.get(slot)?.as_ref()?;
        let sources = match l.combined {
            Combined::No => vec![self.track_source(owner, l)],
            Combined::Member => return None,
            Combined::Host => self
                .owners
                .iter()
                .filter(|o| o.present)
                .flat_map(|o| o.loops.iter().flatten().map(move |m| (o, m)))
                .filter(|(_, m)| m.combined != Combined::No && !m.stopping && m.waiting.is_none() && m.looping.path.eq_ignore_ascii_case(&l.looping.path))
                .map(|(o, m)| self.track_source(o, m))
                .collect(),
        };
        Some(TrackRange { sources })
    }

    /// One instance's source as [`Self::track_range`] tests it.
    fn track_source(&self, owner: &WorldOwner, l: &OwnerLoop) -> TrackSource {
        let position = Self::owner_point(owner, l.marker);
        let (volume, override_bounds) = (owner.volume(), owner.override_bounds());
        let up = [owner.transform[6], owner.transform[7], owner.transform[8]];
        // Halo 3 / ODST: the first-person view's own source is unspatialized
        // (Ares `game_sound.cpp:3154`: `update_spatialization_if_first_
        // person` turns the attached loop's absolute mode to none), so
        // `source_audible_internal` admits it when the silence distance is
        // at most 0.001 (`sound_manager.cpp:1559–1566`; ODST `0x14033D300`:
        // `a2 > 0.001`), with no distance or cluster test. An `always
        // spatialize` loop is put back to absolute with `don't obstruct`
        // (`:3157–3160`): distance zero here, no cluster test.
        if crate::sound::sound_loops_halo3::applies(self.plan.game) && self.settings.first_person && owner.is_opened() {
            return TrackSource {
                distance: Some(0.0),
                override_bounds,
                cluster: ClusterGate::Open,
                halo3_cluster: crate::sound::sound_loops_halo3::ClusterPath::Open,
                spatialized: l.looping.flags.always_spatialize,
            };
        }
        TrackSource {
            spatialized: true,
            distance: volume_distance(volume, position, up, self.listener.position),
            override_bounds,
            cluster: self.h2_cluster_gate(self.loop_source_cluster(owner, l)),
            halo3_cluster: self.halo3_cluster_path(self.loop_source_cluster(owner, l)),
        }
    }

    /// An owner's origin: what a source on it is located by where there is
    /// no level geometry to connect its root to
    /// ([`Self::root_location`]).
    fn owner_origin(owner: &WorldOwner) -> [f32; 3] {
        origin_of(&owner.transform)
    }

    /// The cluster holding `point`; `None` in none, and with no level
    /// geometry.
    fn located(&self, point: [f32; 3]) -> Option<ClusterReference> {
        self.plan.obstruction.as_ref()?.locate(point)
    }

    /// The cluster the listener is in: the observer's
    /// ([`ListenerCluster::observe`]), or the one holding the listener's
    /// point where the host looked none up.
    fn listener_location(&self) -> Option<ClusterReference> {
        if self.observer.resolved { self.observer.reference() } else { self.located(self.listener.position) }
    }

    /// The cluster an attached loop's source on `owner` is located in: the
    /// location of the owner's ultimate parent ([`Self::root_location`]),
    /// while its point is the marker's (Halo CE `haloce_mcc_tag_test`
    /// `0x87B1E2`; Halo 2 `halo2_tag_test` `0x44FBC0` → `0x86F580`, which
    /// reads `+40` of `0x86FB50`'s root; Halo 3 Ares
    /// `game_looping_sound_get_source`; ODST `atlas_tag_test`
    /// `0x1404B2350`; Reach Sapien `0x1405A2B20`).
    fn attachment_cluster(&self, owner: &WorldOwner) -> Option<ClusterReference> {
        self.root_location(owner).unwrap_or_else(|| self.located(Self::owner_origin(owner)))
    }

    /// The cluster loop `l`'s source on `owner` is located in: an
    /// attachment's ([`Self::attachment_cluster`]); an effect's loop is
    /// located by its own point (the same functions). The loop's track
    /// sounds and details copy its source, location included.
    fn loop_source_cluster(&self, owner: &WorldOwner, l: &OwnerLoop) -> Option<ClusterReference> {
        if l.producer == ProducerKind::Attachment { self.attachment_cluster(owner) } else { self.located(Self::owner_point(owner, l.marker)) }
    }

    /// The cluster a one-shot at `point` on `owner` is located in
    /// ([`Self::impulse_location`]).
    fn impulse_source_cluster(&self, owner: &WorldOwner, point: [f32; 3]) -> Option<ClusterReference> {
        self.impulse_location(owner, point).unwrap_or_else(|| self.located(Self::owner_origin(owner)))
    }

    /// The cluster a request's source is located in where the game does not
    /// take the one holding the source's point: an attached loop's
    /// ([`Self::loop_source_cluster`]) and a tracked one-shot's
    /// ([`Self::impulse_location`]). `None` for every other source, and
    /// where there is no level geometry or the root is in no cluster.
    fn source_location(&self, kind: &RequestKind, point: [f32; 3]) -> Option<ClusterReference> {
        match *kind {
            RequestKind::Loop { owner, slot } => {
                let owner = self.owners.get(owner)?;
                let attached = owner.loops.get(slot)?.as_ref()?.producer == ProducerKind::Attachment;
                self.root_location(owner).filter(|_| attached)?
            }
            RequestKind::Impulse { owner: Some(owner), .. } => self.impulse_location(self.owners.get(owner)?, point)?,
            RequestKind::Impulse { owner: None, .. } | RequestKind::Background => None,
        }
    }

    /// What a request of `kind` playing at `position` keeps when no tracker
    /// moves it any more.
    fn fixed_source(&self, kind: &RequestKind, position: [f32; 3]) -> FixedSource {
        FixedSource { position, location: self.source_location(kind, position).or_else(|| self.located(position)) }
    }

    /// The source one-shot `r` was last given by its owner's tracker.
    fn last_impulse_source(&self, r: &LiveRequest) -> FixedSource {
        let position = match &r.kind {
            RequestKind::Impulse { owner: Some(index), marker } => self.owners.get(*index).map(|o| Self::owner_point(o, *marker)),
            _ => None,
        };
        self.fixed_source(&r.kind, position.unwrap_or(r.position))
    }

    /// The location an object impulse's tracker gives its source: the
    /// object's ultimate parent's ([`Self::root_location`]), the same as an
    /// attached loop's, while the point is the marker's (Halo CE
    /// `haloce_mcc_tag_test` `0x87AD60`; Halo 2 `halo2_tag_test` `0x44C870`
    /// → `0x44C530`, called by the per-sound update `0x42D6A0` →
    /// `0x42D490`; Halo 3 Ares `track_object_impulse_sound`; ODST
    /// `atlas_tag_test` `0x1404B0E90`; Reach Sapien `0x1405A14A0`).
    /// `Some(None)` means no source cluster; only a missing **root**
    /// cluster fails the tracker ([`Self::track_object_impulses`]). `None`
    /// where Wwise plays the sound or there is no level geometry.
    ///
    /// Two type cases can replace the root's cluster:
    /// - Halo 2 on: a unit in a custom animation takes the cluster of the
    ///   sound's point. The preview has that state for Halo 2 only: a biped
    ///   or vehicle (type ≤ 1) whose unit animation state is
    ///   `user_animation` (`0x8DA050` → `0x8BA720`: string id `0x0E0000C2`,
    ///   the constant table at `0xBB50A8`; the cluster `0x411240`), while
    ///   a scripted clip poses it ([`OwnerPose::scripted`]).
    /// - Halo 2 on: a machine that drives a door portal takes the cluster on
    ///   the first listener's side of it ([`Self::door_impulse_cluster`]).
    fn impulse_location(&self, owner: &WorldOwner, point: [f32; 3]) -> Option<Option<ClusterReference>> {
        let Some(root) = self.root_location(owner)? else { return Some(None) };
        if self.plan.game == GameId::Halo2 && owner.scripted && matches!(owner.planned.kind, Some(ObjectType::Biped | ObjectType::Vehicle)) {
            return Some(self.located(point));
        }
        Some(Some(self.door_impulse_cluster(owner, root).unwrap_or(root)))
    }

    /// After the tracker finds a valid root cluster, use the emitting
    /// machine's own portal mapping (never an ancestor machine's). Halo 2
    /// (type 7 with a game portal, `+486`, from
    /// `visibility_portal_build_door_machine_mapping` `0x57DCB0`): the
    /// portal's door occluder (`0x52B650`, `0x52B6F0`: the BSP's
    /// `audibility[0]` `machine door mapping` and `encoded door pas`; the
    /// cluster portal's `back cluster` for the front side, `front cluster`
    /// for the back). Halo 3 on:
    /// [`crate::sound::sound_obstruction::ObstructionWorld::door_source_cluster`].
    /// Halo CE has no such step.
    fn door_impulse_cluster(&self, owner: &WorldOwner, root: ClusterReference) -> Option<ClusterReference> {
        if self.plan.game == GameId::HaloCe || owner.planned.kind != Some(ObjectType::Machine) {
            return None;
        }
        let world = self.plan.obstruction.as_deref()?;
        let listener = self.listener_location()?;
        let SourceOwner::Object(object) = owner.planned.owner else { return None };
        if self.plan.game != GameId::Halo2 {
            return world.door_source_cluster(object, listener);
        }
        if listener.bsp != root.bsp {
            return None;
        }
        match &self.h2_doors {
            Some(state) => state.source_cluster(world, object, listener),
            None => world.h2_door_source_cluster(object, listener),
        }
    }

    /// Halo CE to Reach: each sound update calls a playing object impulse's
    /// tracker ([`impulse_tracker`]), which gives the sound its object's
    /// point and location ([`Self::impulse_location`]) and fails when the
    /// object's root is in no cluster. The update skips a sound whose start
    /// time has not come (Halo 2 `0x42D490`, Ares `refresh_sound`): the
    /// preview tracks the impulses the session reported playing. Halo CE
    /// tracks from the update after the start (`0x8829A0`: `+132` is the
    /// start's own time), so every owned one-shot, started or not (a delayed
    /// one is ownerless, [`Self::impulse_from`]).
    ///
    /// An impulse never starts on a root in no cluster
    /// ([`Self::impulse_from`]), and a root keeps the location it had where
    /// it finds none ([`RootConnection::update`]). So a playing one fails
    /// when the structure BSPs change and its root is in none of the new
    /// clusters.
    ///
    /// A failed tracker stops the impulse at once when its class stops with
    /// its object ([`Self::one_shot_stops_with_its_object`]); any other
    /// plays on with no tracker (Halo 2 `+4 |= 0x20`, Halo CE its tracker
    /// cleared, Ares `_sound_stop_tracking_bit`). The tracker writes nothing
    /// when it fails, so the sound keeps the source it was last given.
    fn track_object_impulses(&mut self, batch: &mut SoundBatch) {
        let game = self.plan.game;
        let Some(tracker) = impulse_tracker(game) else { return };
        let mut ids: Vec<RequestId> = self.live.iter().filter(|(_, r)| (r.started || game == GameId::HaloCe) && !r.retired && !r.persistent && r.tracked.is_some()).map(|(id, _)| *id).collect();
        ids.sort();
        for id in ids {
            let Some(r) = self.live.get(&id) else { continue };
            let RequestKind::Impulse { owner: Some(index), marker } = &r.kind else { continue };
            let Some(o) = self.owners.get(*index).filter(|o| o.present) else { continue };
            // The root is checked before the type-specific overrides
            // (0x44C530). Even when 0x411240 finds no cluster for the
            // animated sound point the callback returns success, so the
            // voice stays tracked.
            let Some(root) = self.root_location(o) else { continue };
            if root.is_some() {
                let position = Self::owner_point(o, *marker);
                let source = FixedSource { position, location: self.impulse_location(o, position).flatten() };
                if let Some(r) = self.live.get_mut(&id) {
                    r.tracked = Some(source);
                }
                continue;
            }
            let (role, path, class) = (r.role, r.sound.path.clone(), r.sound.class);
            if self.one_shot_stops_with_its_object(class) {
                self.route(SoundOp::Cancel { request: id, fade_ms: 0.0 }, batch);
                if let Some(r) = self.live.get_mut(&id) {
                    r.retired = true;
                }
                self.record(Some(role), Some(id), SilenceReason::GameLimit, format!("{path}: its object's root is in no cluster, so its tracker failed, and its class stops with its object; stopped ({tracker})"));
            } else {
                if let Some(r) = self.live.get_mut(&id)
                    && let Some(source) = r.tracked
                {
                    r.detach(source);
                }
                self.record(Some(role), Some(id), SilenceReason::GameLimit, format!("{path}: its object's root is in no cluster, so its tracker failed; it plays on untracked where it last was ({tracker})"));
            }
        }
    }

    /// The cluster `owner`'s root object is connected in, `None` for the
    /// Wwise titles and where there is no level geometry: the root's
    /// [`RootConnection`], or the cluster it would be created in before the
    /// first [`Self::connect_roots`] walk (the first install places sounds).
    fn root_location(&self, owner: &WorldOwner) -> Option<Option<ClusterReference>> {
        if self.plan.rules.wwise {
            return None;
        }
        let world = self.plan.obstruction.as_deref()?;
        let (root, sphere) = self.root_of(owner);
        if let Some(connection) = self.root_connections.get(&root) {
            return Some(connection.location);
        }
        Some(RootConnection::update(self.plan.game, None, sphere, world).location)
    }

    /// The root object of `owner`'s attachment chain and its sphere now.
    /// Each owner of a tree is posed with its root's sphere, so a root that
    /// makes no sound, and is no owner, is still connected where it stands.
    fn root_of(&self, owner: &WorldOwner) -> (SourceOwner, RootSphere) {
        let mut top = owner;
        let mut root = owner.planned.owner;
        for _ in 0..PARENT_STEPS {
            let Some(parent) = top.planned.parent else { break };
            root = SourceOwner::Object(parent);
            match self.find_owner(root) {
                Some(index) => top = &self.owners[index],
                None => break,
            }
        }
        let origin = if top.planned.owner == root { origin_of(&top.transform) } else { top.sphere.center };
        (root, RootSphere::of(self.plan.game, top.sphere, origin))
    }

    /// Connect each owner's root to the map, or reconnect it after it moved
    /// ([`RootConnection::update`]), once per update after the poses.
    fn connect_roots(&mut self) {
        if self.plan.rules.wwise {
            return;
        }
        let plan = Arc::clone(&self.plan);
        let Some(world) = plan.obstruction.as_deref() else { return };
        for index in 0..self.owners.len() {
            // A tree is connected once, by the first of its owners.
            let owner = &self.owners[index];
            if !owner.present || owner.planned.parent.is_some_and(|parent| self.tree_is_connected_before(index, parent)) {
                continue;
            }
            let (root, sphere) = self.root_of(owner);
            let connection = RootConnection::update(plan.game, self.root_connections.get(&root).copied(), sphere, world);
            self.root_connections.insert(root, connection);
        }
    }

    /// Whether the parent of owner `index` is a present owner, which
    /// connects their common root itself.
    fn tree_is_connected_before(&self, index: usize, parent: ObjectIndex) -> bool {
        self.find_owner(SourceOwner::Object(parent)).is_some_and(|p| p != index)
    }

    /// `0x87A160` builds the audible cluster mask once per sound update.
    /// No listener cluster leaves it empty. `0x87A391` tests the object's
    /// root cluster against it before refreshing any of its attachments.
    /// Missing PAS data leaves the usual per-voice distance checks in force.
    fn ce_attachment_refreshes(&self, owner: &WorldOwner) -> bool {
        if !self.observer.resolved {
            return true;
        }
        let Some(world) = self.plan.obstruction.as_ref() else { return true };
        let Some((bsp, cluster)) = self.observer.bsp_cluster else {
            return !world.bsps.iter().any(|b| b.sound_pas.is_some());
        };
        let Some(b) = world.bsps.iter().find(|b| u16::from(b.index) == bsp && b.sound_pas.is_some()) else { return true };
        let Some(source) = self.attachment_cluster(owner) else { return false };
        // Low seven bits scaled by 256 / 127, strictly below 256.
        source.bsp == b.index && b.sound_pas_byte(cluster, source.cluster).is_none_or(|byte| byte & 0x7f < 127)
    }

    /// Halo 3 / ODST: `sound_occluded_simply`'s clusters between the
    /// listener and a source located in `source`
    /// ([`crate::sound::sound_loops_halo3::cluster_path`]); `Open` for the
    /// other titles and without an obstruction world.
    fn halo3_cluster_path(&self, source: Option<ClusterReference>) -> crate::sound::sound_loops_halo3::ClusterPath {
        match self.plan.obstruction.as_ref() {
            Some(world) if crate::sound::sound_loops_halo3::applies(self.plan.game) => crate::sound::sound_loops_halo3::cluster_path(world, self.listener_location(), source),
            _ => crate::sound::sound_loops_halo3::ClusterPath::Open,
        }
    }

    /// Halo 2's cluster audibility test of a 3D source located in `source`
    /// (`halo2_tag_test` `0x4F0AE0`, inside `0x433370`; Ares
    /// `sound_occluded_simply`, `game_sound_transmission.cpp:185`), up to
    /// the distance term ([`ClusterGate::occludes`]): with the listener's
    /// and the source's clusters both known, one cluster (or one leaf) is
    /// audible; otherwise the BSP's cluster distance between them
    /// (`0x450C20` → `0x52BA50`,
    /// [`crate::sound::sound_obstruction::ObstructionWorld::h2_cluster_distance_between`])
    /// scaled by `nearest / maximum` must stay below 256. Either cluster
    /// unknown (`−1`: outside every cluster) is inaudible.
    ///
    /// [`ClusterGate::Open`] (no test) for the other titles and where the
    /// preview has no Halo 2 cluster distances (a standalone object, a BSP
    /// with neither distance source): the game's test needs them.
    fn h2_cluster_gate(&self, source: Option<ClusterReference>) -> ClusterGate {
        if self.plan.game != GameId::Halo2 {
            return ClusterGate::Open;
        }
        let Some(world) = self.plan.obstruction.as_ref().filter(|w| w.has_h2_cluster_distances()) else { return ClusterGate::Open };
        let (Some(listener), Some(source)) = (self.listener_location(), source) else { return ClusterGate::Closed };
        if listener == source {
            return ClusterGate::Open;
        }
        world.h2_cluster_distance_between(listener, source).map_or(ClusterGate::Open, ClusterGate::Path)
    }

    /// Halo 2 and Halo 3: whether a running loop voice (a track's, an
    /// overlap's or a detail's) still has a listener, the per-sound
    /// update's test (`halo2_tag_test` `0x42D6A0` → `0x433370`; Ares
    /// `sound_manager.cpp:3404`, `source_audible_internal`): the nearest
    /// listener at least the minimum away and within the sound's maximum
    /// (the source's override when set, else the sound's, `0x4E78C0`),
    /// and through the cluster test (Halo 2 [`Self::h2_cluster_gate`],
    /// Halo 3 [`Self::halo3_cluster_path`]; skipped for a `never obstruct`
    /// sound, whose source `0x42D6A0` / Ares `sound_manager.cpp:3399` marks
    /// `don't obstruct`). The minimum is Halo 2's inner silence distance
    /// (`0x4E8030`, [`h2_silence_distance`]), Halo 3's zero. Halo 3's
    /// track primary sounds never reach this test: their tracker stops
    /// them first ([`Self::stop_untracked_halo3_track_voices`]). An
    /// unspatialized voice (the first-person view's own object, a combined
    /// loop's track voice, a class played without position) has a listener
    /// when the minimum is not above 0.001 (`0x433370`'s non-3D branch).
    /// The test visits every playing sound: a one-shot takes
    /// [`Self::one_shot_audible`], the environment's voices
    /// [`Self::background_audible`]. `None` where the title has no such test
    /// or `r` is not a playing sound.
    fn running_audible(&self, r: &LiveRequest) -> Option<bool> {
        let game = self.plan.game;
        if !self.plan.rules.inaudible_fade {
            return None;
        }
        let (owner, slot) = match r.kind {
            RequestKind::Loop { owner, slot } => (owner, slot),
            RequestKind::Impulse { .. } => return self.one_shot_audible(r),
            RequestKind::Background => return self.background_audible(r),
        };
        let o = self.owners.get(owner).filter(|o| o.present)?;
        // An untracked voice outlives its loop and is tested where it stays
        // (`LiveRequest::untracked`); a tracked one's cluster is its loop
        // source's.
        let l = o.loops.get(slot).and_then(Option::as_ref);
        let source = match (r.untracked, l) {
            (Some(fixed), _) => fixed,
            (None, Some(l)) => FixedSource { position: self.request_position(&r.kind, l.marker, r.offset), location: self.loop_source_cluster(o, l) },
            (None, None) => return None,
        };
        let sound = &r.sound;
        let class = self.plan.tables.classes.class(sound.class);
        let minimum = if game == GameId::Halo2 { h2_silence_distance(sound, class) } else { 0.0 };
        let unspatialized = self.is_first_person(owner) || l.is_some_and(|l| l.combined == Combined::Host && r.offset.is_none()) || class.is_some_and(|c| c.nonspatial);
        // ODST: `refresh_sounds`' test is `source_audible_internal(…) ==
        // NONE || !0x140337F00(definition, source)` for every sound it
        // reaches, spatialized or not (`atlas_tag_test` `0x140335FA0`).
        let class_admits = self.odst_class_admits(sound, !unspatialized);
        if unspatialized {
            return Some(minimum <= 0.001 && class_admits);
        }
        if !class_admits {
            return Some(false);
        }
        let volume = o.volume();
        let up = [o.transform[6], o.transform[7], o.transform[8]];
        let Some(distance) = volume_distance(volume, source.position, up, self.listener.position) else { return Some(false) };
        if distance * distance < minimum * minimum {
            return Some(false);
        }
        let maximum = crate::sound::game_sound_spatialization::sound_distance_bounds(game, sound, class, o.override_bounds()).maximum;
        // Halo 3 / ODST: `source_audible_internal` with silence zero and
        // `sound_occluded_simply` unless `never obstruct` (Ares
        // `sound_manager.cpp:3399–3404`;
        // crate::sound::sound_loops_halo3::running_sound_audible).
        if crate::sound::sound_loops_halo3::applies(game) {
            return Some(crate::sound::sound_loops_halo3::running_sound_audible(Some(distance), maximum, self.halo3_cluster_path(source.location), sound.flags.never_obstruct));
        }
        if !sound.flags.never_obstruct && self.h2_cluster_gate(source.location).occludes(distance, maximum) {
            return Some(false);
        }
        Some(distance * distance <= maximum * maximum)
    }

    /// Halo 2 to ODST: [`Self::running_audible`] for a voice of the
    /// environment's own. A detail that plays from a point in the world
    /// ([`Self::background_detail_has_a_point`]) is tested there once it plays,
    /// as a one-shot is; every other voice (the bed, an entry or exit cue)
    /// is unspatialized, so it has a listener when its minimum is not above
    /// 0.001 (`0x433370`'s non-3D branch; Ares `source_audible_internal`),
    /// and ODST's class gate admits it.
    fn background_audible(&self, r: &LiveRequest) -> Option<bool> {
        if !r.persistent && !r.started {
            return None;
        }
        let class = self.plan.tables.classes.class(r.sound.class);
        if let Some(fixed) = r.untracked.filter(|_| !class.is_some_and(|c| c.nonspatial)) {
            return Some(self.point_audible(&r.sound, fixed));
        }
        let minimum = if self.plan.game == GameId::Halo2 { h2_silence_distance(&r.sound, class) } else { 0.0 };
        Some(minimum <= 0.001 && self.odst_class_admits(&r.sound, false))
    }

    /// Halo 2 and Halo 3: [`Self::running_audible`] for a one-shot (the
    /// per-sound update visits every playing sound, `halo2_tag_test`
    /// `0x42D6A0`; Ares `sound_manager.cpp:3404`): a playing, positional,
    /// third-person impulse
    /// ([`crate::sound::sound_range_halo2::one_shot_fade_tested`]) has a
    /// listener when [`crate::sound::sound_range_halo2::listener_qualifies`]
    /// from its point (its owner's marker, or where a detached one fired),
    /// with Halo 2's inner silence distance and cluster test as for loops.
    /// `None` for anything else.
    fn one_shot_audible(&self, r: &LiveRequest) -> Option<bool> {
        use crate::sound::sound_range_halo2::{OneShotVoice, one_shot_fade_tested};
        let RequestKind::Impulse { owner, marker } = &r.kind else { return None };
        let class = self.plan.tables.classes.class(r.sound.class);
        let voice = OneShotVoice { started: r.started, retired: r.retired, positional: !class.is_some_and(|c| c.nonspatial), first_person: owner.is_some_and(|i| self.is_first_person(i)) };
        if !one_shot_fade_tested(&voice) {
            return None;
        }
        // A tracked impulse is located as its tracker locates it
        // ([`Self::impulse_location`]); a detached one keeps the location it
        // had, or takes its point's.
        let source = match owner {
            Some(i) => {
                let o = self.owners.get(*i).filter(|o| o.present)?;
                let position = Self::owner_point(o, *marker);
                FixedSource { position, location: self.impulse_source_cluster(o, position) }
            }
            None => r.untracked.unwrap_or_else(|| FixedSource { position: r.position, location: self.located(r.position) }),
        };
        Some(self.point_audible(&r.sound, source))
    }

    /// The per-sound update's test of a sound that plays from the point
    /// `source` (a sphere with no placement of its own).
    fn point_audible(&self, sound: &SoundDefinition, source: FixedSource) -> bool {
        // ODST's class gate (`0x140335FA0` → `0x140337F00`;
        // [`Self::odst_class_admits`]): a sound reaching this test is
        // positional and third person, so its source is spatialized.
        if !self.odst_class_admits(sound, true) {
            return false;
        }
        let game = self.plan.game;
        let class = self.plan.tables.classes.class(sound.class);
        let maximum = crate::sound::game_sound_spatialization::sound_distance_bounds(game, sound, class, None).maximum;
        let d: [f32; 3] = std::array::from_fn(|i| source.position[i] - self.listener.position[i]);
        let distance = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        // Halo 3 / ODST: the same test as a loop's (`running_audible`).
        if crate::sound::sound_loops_halo3::applies(game) {
            return crate::sound::sound_loops_halo3::running_sound_audible(Some(distance), maximum, self.halo3_cluster_path(source.location), sound.flags.never_obstruct);
        }
        let minimum = if game == GameId::Halo2 { h2_silence_distance(sound, class) } else { 0.0 };
        let occluded = !sound.flags.never_obstruct && self.h2_cluster_gate(source.location).occludes(distance, maximum);
        crate::sound::sound_range_halo2::listener_qualifies(Some(distance), minimum, maximum, occluded)
    }

    /// ODST's class gate on `sound` (`atlas_tag_test` `0x140337F00`,
    /// [`crate::sound::sound_loops_halo3::odst_class_admits`]) with the
    /// listener's acoustics index ([`EnvironmentState::listener_acoustics`]);
    /// true for every other title and for a sound with no class row.
    fn odst_class_admits(&self, sound: &SoundDefinition, spatialized: bool) -> bool {
        if self.plan.game != GameId::Halo3Odst {
            return true;
        }
        self.plan.tables.classes.class(sound.class).is_none_or(|c| {
            // A standalone object preview has no level, so no acoustics
            // palette: the game always has one. There the `bind to
            // acoustics` half is not applied (a preview choice, not a game
            // rule: NONE would silence every bound class); `suppress
            // spatialization` still is.
            let gate = if self.plan.environment.is_some() { c.odst_gate } else { crate::sound::sound_loops_halo3::OdstClassGate { bind_outside: false, bind_inside: false, ..c.odst_gate } };
            crate::sound::sound_loops_halo3::odst_class_admits(&gate, spatialized, self.environment.listener_acoustics)
        })
    }

    /// Whether `r`'s source is unspatialized (spatialization mode none), as
    /// [`Self::running_audible`] decides it: the first-person view's own
    /// object, a combined loop's track voice, or a nonspatial class.
    fn request_unspatialized(&self, r: &LiveRequest) -> bool {
        let class = self.plan.tables.classes.class(r.sound.class);
        let owner = match r.kind {
            RequestKind::Loop { owner, .. } | RequestKind::Impulse { owner: Some(owner), .. } => Some(owner),
            _ => None,
        };
        let combined_host = match r.kind {
            RequestKind::Loop { owner, slot } => self.owners.get(owner).and_then(|o| o.loops.get(slot)).and_then(Option::as_ref).is_some_and(|l| l.combined == Combined::Host && r.offset.is_none()),
            _ => false,
        };
        owner.is_some_and(|o| self.is_first_person(o)) || combined_host || class.is_some_and(|c| c.nonspatial)
    }

    /// Halo 3 / ODST: whether `id` is a track's primary sound in an owner
    /// loop, or another of its looping sounds (the controller's main voice
    /// and [`LoopingSoundController::is_linked_voice`]: a
    /// `_sound_start_track` … `_sound_stop_track` sound in the game;
    /// [`crate::sound::sound_loops_halo3::LoopVoiceKind::TrackMain`]), with
    /// the owner and loop slot.
    fn halo3_track_main_voice(&self, id: RequestId) -> Option<(usize, usize)> {
        let r = self.live.get(&id)?;
        let RequestKind::Loop { owner, slot } = r.kind else { return None };
        let l = self.owners.get(owner).filter(|o| o.present)?.loops.get(slot)?.as_ref()?;
        if l.combined == Combined::Member {
            return None;
        }
        (l.controller.is_linked_voice(id) || l.controller.snapshot().iter().any(|t| t.request == Some(id))).then_some((owner, slot))
    }

    /// Halo 3 / ODST: each sound update, a running track's primary sound
    /// whose loop tracker fails is stopped at once, and the next refresh
    /// recreates the track's body (not `in`), through the new-sound gate,
    /// fading in over 0.5 s (Ares `track_loop_track_sound`,
    /// `looping_sound_manager.cpp:1967`, `0x18037EE60`; ODST `0x14056F8A0`;
    /// `refresh_sounds` → `sound_track_and_update`, `sound_manager.cpp:3378,
    /// 1717`; the recreation `looping_sound_manager.cpp:700–812`;
    /// [`crate::sound::sound_loops_halo3::loop_sound_tracked`],
    /// [`crate::sound::sound_loops_halo3::TrackerMiss::StopAndRecreate`]).
    /// The tracker's test is the new-sound gate's ([`Self::track_range`]):
    /// the silence distance, the maximum and the cluster test on the loop's
    /// source, with no `never obstruct` exemption. So these voices never
    /// take `refresh_sounds`' 2 s inaudible fade
    /// ([`Self::update_inaudible_fades`] skips them). A loop's impulse
    /// overlaps and details keep that fade
    /// ([`crate::sound::sound_loops_halo3::TrackerMiss::InaudibleFade`]).
    ///
    /// The stop mirrors the floor stop: cancel with no fade, free the
    /// channel, and [`LoopingSoundController::lose_voice`] clears the
    /// track's sound (`looping_sound_stop`), which
    /// the controller's `resume_track` recreates
    /// (`LOOP_COMPONENT_FADE_BACK_IN_MS`) once the gate admits again.
    /// Unlike the 2 s fade it applies whether or not the voice holds a
    /// channel (`refresh_sounds` walks the sound data, not the channels).
    fn stop_untracked_halo3_track_voices(&mut self, batch: &mut SoundBatch) {
        if !crate::sound::sound_loops_halo3::applies(self.plan.game) || self.is_wwise() {
            return;
        }
        let mut ids: Vec<RequestId> = self.live.iter().filter(|(_, r)| matches!(r.kind, RequestKind::Loop { .. }) && !r.retired).map(|(id, _)| *id).collect();
        ids.sort();
        let plan = Arc::clone(&self.plan);
        for id in ids {
            let Some((owner, slot)) = self.halo3_track_main_voice(id) else {
                self.track_halo3_impulse(id, &plan, batch);
                continue;
            };
            // `track_loop_track_sound`: the playback controller test, then
            // `source_really_audible` on the loop's source.
            let controller = self.halo3_controller_admits(owner, slot);
            let range = self.track_range(owner, slot);
            let Some(r) = self.live.get(&id) else { continue };
            if controller && range.is_none_or(|range| range.admits(&plan, &r.sound)) {
                continue;
            }
            let why = if controller { "found no listener (silence distance, maximum or cluster test)" } else { "waits for its object's synchronized sounds to start together (playback controller)" };
            let (role, path, kind) = (r.role, r.sound.path.clone(), r.kind.clone());
            batch.push(SoundOp::Cancel { request: id, fade_ms: 0.0 });
            self.admission.release(id.serial);
            let track = self.loop_controller_mut(&kind, id).and_then(|c| c.lose_voice(id));
            if track.is_some() {
                self.live.remove(&id);
            } else if let Some(r) = self.live.get_mut(&id) {
                r.channel = false;
                r.retired = true;
            }
            self.record(Some(role), Some(id), SilenceReason::GameLimit, format!("{path}: its loop tracker {why}; stopped, the next refresh recreates the track (Ares track_loop_track_sound 0x18037EE60, refresh_sounds sound_stop; ODST 0x14056F8A0)"));
        }
    }

    /// Halo 3 / ODST: whether owner `index`'s loop `slot` passes the loop
    /// tracker's playback controller test (Ares `track_loop_track_sound`,
    /// `looping_sound_manager.cpp:1980`): a loop without a controller
    /// ([`crate::sound::sound_loops_halo3::has_playback_controller`]) always
    /// does; one with a controller shares its object's
    /// ([`Self::update_halo3_playback_controllers`]).
    fn halo3_controller_admits(&self, index: usize, slot: usize) -> bool {
        let Some(o) = self.owners.get(index) else { return true };
        let Some(Some(l)) = o.loops.get(slot) else { return true };
        // Owner loops are attached to their object (attachments, sound
        // scenery, effects on an object).
        if !crate::sound::sound_loops_halo3::has_playback_controller(l.looping.flags.synchronize_playback, l.looping.flags.synchronize_tracks, true) {
            return true;
        }
        self.halo3_controllers.get(&o.id).is_none_or(|c| c.tracker_admits())
    }

    /// Halo 3 / ODST: the loop tracker of a track impulse
    /// ([`LiveRequest::track_impulse`]; Ares `looping_sound_new_sound` gives
    /// it `g_loop_track_tracker` too, `looping_sound_manager.cpp:1844`).
    /// While tracked it follows the loop. The tracker fails when the loop
    /// is gone (`DATUM_TRY_AND_GET`), its controller waits
    /// ([`Self::halo3_controller_admits`]) or `source_really_audible` on the
    /// loop's source refuses the sound ([`Self::track_range`]); then
    /// (`sound_track_and_update`, `sound_manager.cpp:1717–1739`; ODST
    /// `0x140335D70`;
    /// [`crate::sound::sound_loops_halo3::tracker_miss`]):
    ///
    /// - a class that stops when attached to an object
    ///   ([`crate::sound::sound_loops_halo3::class_stops_when_attached_to_object`])
    ///   stops it at once (`refresh_sounds` `sound_stop`, `:3386`);
    /// - any other keeps playing untracked where it is
    ///   ([`LiveRequest::untracked`]) and takes `refresh_sounds`'
    ///   inaudible test ([`Self::update_inaudible_fades`], next).
    ///
    /// **Not modelled:** the culled-by-priority bit (the world's cull leaves
    /// a culled loop's overlap voices to end, [`Self::cull_loops_halo3`]).
    fn track_halo3_impulse(&mut self, id: RequestId, plan: &SoundPlan, batch: &mut SoundBatch) {
        use crate::sound::sound_loops_halo3::{LoopVoiceKind, TrackerMiss, class_stops_when_attached_to_object, tracker_miss};
        let Some(r) = self.live.get(&id).filter(|r| r.track_impulse && r.untracked.is_none() && !r.retired) else { return };
        let RequestKind::Loop { owner, slot } = r.kind else { return };
        let present = self.owners.get(owner).is_some_and(|o| o.present);
        let l = self.owners.get(owner).filter(|o| o.present).and_then(|o| o.loops.get(slot)).and_then(Option::as_ref);
        let tracked = l.is_some() && self.halo3_controller_admits(owner, slot) && self.track_range(owner, slot).is_none_or(|range| range.admits(plan, &r.sound));
        if tracked {
            return;
        }
        let class_stops = class_stops_when_attached_to_object(plan.tables.classes.class(r.sound.class));
        let (role, path, kind, offset, fallback) = (r.role, r.sound.path.clone(), r.kind.clone(), r.offset, r.position);
        let marker = l.and_then(|l| l.marker);
        match tracker_miss(LoopVoiceKind::TrackImpulse, class_stops) {
            TrackerMiss::Stop => {
                batch.push(SoundOp::Cancel { request: id, fade_ms: 0.0 });
                self.admission.release(id.serial);
                let track = self.loop_controller_mut(&kind, id).and_then(|c| c.lose_voice(id));
                if track.is_some() {
                    self.live.remove(&id);
                } else if let Some(r) = self.live.get_mut(&id) {
                    r.channel = false;
                    r.retired = true;
                }
                self.record(Some(role), Some(id), SilenceReason::GameLimit, format!("{path}: its loop tracker gave up and its class stops when attached to an object (is speech, stops with object or stop when object dies); stopped (Ares sound_track_and_update, refresh_sounds sound_stop; ODST 0x140335D70)"));
            }
            _ => {
                let position = if present { self.request_position(&kind, marker, offset) } else { fallback };
                let fixed = self.fixed_source(&kind, position);
                if let Some(r) = self.live.get_mut(&id) {
                    r.untracked = Some(fixed);
                }
                self.record(Some(role), Some(id), SilenceReason::GameLimit, format!("{path}: its loop tracker gave up; it plays on untracked where it is, under the inaudible test (Ares sound_track_and_update _sound_stop_tracking_bit; ODST 0x140335D70)"));
            }
        }
    }

    /// Halo 3 / ODST: the end of a sound update for the objects' playback
    /// controllers (`update_channels` queues, then
    /// `sound_playback_controllers_synch_playback`, Ares
    /// `sound_manager.cpp:873–881`;
    /// [`crate::sound::sound_loops_halo3::SynchronizedSounds::end_update`]):
    /// every present object with a loop that has a controller counts the
    /// track primary sounds of its `synchronize tracks` loops (queued once
    /// its start was sent, [`LiveRequest::held`] empty). An object with no
    /// such loop left releases its controller (`release_reference`: the
    /// next one starts afresh). Called after every start of the update.
    fn update_halo3_playback_controllers(&mut self) {
        use crate::sound::sound_loops_halo3::has_playback_controller;
        if !crate::sound::sound_loops_halo3::applies(self.plan.game) || self.is_wwise() {
            self.halo3_controllers.clear();
            return;
        }
        let mut objects: Vec<(OwnerId, Vec<(RequestId, bool)>)> = Vec::new();
        for o in self.owners.iter().filter(|o| o.present) {
            let mut referenced = false;
            let mut sounds = Vec::new();
            for l in o.loops.iter().flatten() {
                if l.combined == Combined::Member || l.waiting.is_some() || !has_playback_controller(l.looping.flags.synchronize_playback, l.looping.flags.synchronize_tracks, true) {
                    continue;
                }
                referenced = true;
                if !l.looping.flags.synchronize_tracks {
                    continue;
                }
                for t in l.controller.snapshot() {
                    let Some(id) = t.request else { continue };
                    if let Some(r) = self.live.get(&id) {
                        sounds.push((id, r.held.is_none()));
                    }
                }
            }
            if referenced {
                objects.push((o.id, sounds));
            }
        }
        self.halo3_controllers.retain(|id, _| objects.iter().any(|(o, _)| o == id));
        for (id, sounds) in objects {
            self.halo3_controllers.entry(id).or_default().end_update(&sounds);
        }
    }

    /// Halo 2 and Halo 3: fade each running loop voice no listener can hear
    /// ([`Self::running_audible`]) and bring it back when one can again
    /// (`halo2_tag_test` `0x42D6A0`: `0x432530(linear, …, 2.0 s)` with
    /// sound flag `0x4` on the way out, `0x432530(linear, …, 0.5 s)` and
    /// the flag cleared on the way back; Ares `sound_manager.cpp:3404–3423`,
    /// `_sound_fade_out_inaudible` / `_sound_fade_in_audible_again`). Both
    /// fades take the games' linear mode ([`FadeCurve::FloorLinear`],
    /// whatever the class's loop mode) and end at `T + D + 1`. A voice
    /// whose fade-out reached the −64 dB floor is stopped by the channel
    /// walk (`0x4342C0` → `0x4326E0` reason 4; Ares `sound_stop(…,
    /// _sound_stopped_fade_out)` when `fade_db + source gain ≤ −64` while
    /// fading out): the fade is a straight line in amplitude from 0 to
    /// −64 dB, so a voice at 0 dB stops at the fade's end, a quieter one
    /// earlier, one at or below −64 dB at once and a louder one never
    /// ([`crate::sound::sound_range_halo2::inaudible_floor_offset_ms`]).
    /// One-shots ([`Self::one_shot_audible`]; sound_range_halo2 §2) and the
    /// environment's voices ([`Self::background_audible`]) are faded and
    /// stopped the same way.
    /// A stopped track voice leaves its track without a sound, which the
    /// next refresh replaces only once a listener is in range again
    /// ([`LoopContext::track_sound_gate`]; [`LoopingSoundController::lose_voice`]);
    /// any other loop voice just ends. Only a voice holding a channel is
    /// stopped (the channel walk visits channels).
    fn update_inaudible_fades(&mut self, batch: &mut SoundBatch) {
        if !self.plan.rules.inaudible_fade || self.is_wwise() {
            return;
        }
        let now_ms = self.ms(self.now);
        // Halo 3 / ODST: the loop tracker runs first (`refresh_sounds` →
        // `refresh_sound`, Ares `sound_manager.cpp:3378`; ODST `0x140335FA0`
        // → `0x140335D70`); a track's primary sound it keeps passes the
        // inaudible test too, so it is skipped below
        // (`stop_untracked_halo3_track_voices`). ODST's extra class gate
        // (`0x140337F00`, crate::sound::sound_loops_halo3::odst_class_admits)
        // follows the tracker in the same test (`0x140335FA0`), so a kept
        // track voice whose class fails it still takes the 2 s fade: it is
        // not skipped ([`Self::running_audible`] applies the gate).
        let halo3 = crate::sound::sound_loops_halo3::applies(self.plan.game);
        // Every playing sound, loops and one-shots (`0x42D6A0`;
        // sound_range_halo2 §2).
        let mut ids: Vec<RequestId> = self.live.iter().filter(|(_, r)| !r.retired).map(|(id, _)| *id).collect();
        ids.sort();
        let curve = Some(FadeCurve::FloorLinear);
        for id in ids {
            if halo3 && self.halo3_track_main_voice(id).is_some() && self.live.get(&id).is_none_or(|r| self.odst_class_admits(&r.sound, !self.request_unspatialized(r))) {
                continue;
            }
            let Some(r) = self.live.get(&id) else { continue };
            let Some(audible) = self.running_audible(r) else { continue };
            let ambience_gain = self.ambience_gain_db(r);
            let (role, path, kind, until, channel, request_source_gain) = (r.role, r.sound.path.clone(), r.kind.clone(), r.inaudible_until_ms, r.channel, r.source_gain_db);
            match (until, audible) {
                (None, false) => {
                    let ramp_ms = INAUDIBLE_FADE_OUT_MS + 1.0;
                    // The sound's source gain decides when fade + gain
                    // reaches −64 dB (Halo 2 `0x4342C0` reads `sound +32`;
                    // Ares `sound_manager.cpp:4008`: `fade_db +
                    // sound->source.gain_db <= k_minimum_sound_gain_db`
                    // while fading out; ODST the same). Every title: the
                    // request's source gain ([`LiveRequest::source_gain_db`]):
                    // the producer's for a one-shot (`0x42FBA0`; Ares's
                    // impulse producers write unity, `game_sound.cpp:1260`
                    // and the rest), the loop's for a loop's sounds plus,
                    // on Halo 3 / ODST, a detail's gain
                    // ([`loop_sound_source_gain_db`]), and for a background
                    // loop its ambience handle's gain, which the loop's
                    // source carries. Not the track gain, the edition mute
                    // or a layer: those are the sound's own gain
                    // (`sound->gain_db`, Ares
                    // `looping_sound_manager.cpp:1835`) or the controller's.
                    let source_gain = request_source_gain + ambience_gain;
                    let stop_ms = crate::sound::sound_range_halo2::inaudible_floor_offset_ms(source_gain).map_or(f64::INFINITY, |at| now_ms + f64::from(at));
                    self.route(SoundOp::SetGain { request: id, gain_db: SILENT_DB, ramp_ms, curve }, batch);
                    if let Some(r) = self.live.get_mut(&id) {
                        r.inaudible_until_ms = Some(stop_ms);
                    }
                    self.record(Some(role), Some(id), SilenceReason::GameLimit, format!("{path}: no listener within its range; fading out over 2 s, stopped at the −64 dB floor (halo2_tag_test 0x42D6A0, 0x4342C0; Ares sound_manager.cpp:3404)"));
                }
                (Some(_), true) => {
                    let held = self.loop_controller_mut(&kind, id).and_then(|c| c.held_gain_db(id)).unwrap_or(0.0);
                    self.route(SoundOp::SetGain { request: id, gain_db: held + ambience_gain, ramp_ms: INAUDIBLE_FADE_IN_MS + 1.0, curve }, batch);
                    if let Some(r) = self.live.get_mut(&id) {
                        r.inaudible_until_ms = None;
                    }
                }
                (Some(end), false) if channel && now_ms >= end => {
                    batch.push(SoundOp::Cancel { request: id, fade_ms: 0.0 });
                    self.admission.release(id.serial);
                    let track = self.loop_controller_mut(&kind, id).and_then(|c| c.lose_voice(id));
                    if track.is_some() {
                        self.live.remove(&id);
                    } else if let Some(r) = self.live.get_mut(&id) {
                        r.channel = false;
                        r.retired = true;
                    }
                    self.record(Some(role), Some(id), SilenceReason::Retired, format!("{path}: its inaudible fade reached the −64 dB floor; stopped (halo2_tag_test 0x4342C0 reason 4; Ares _sound_stopped_fade_out)"));
                }
                _ => {}
            }
        }
    }

    fn drive_loop(&mut self, index: usize, slot: usize, drive: LoopDrive<'_>, batch: &mut SoundBatch) {
        // Halo 2: a remastered peer run as its own slot follows its
        // original's updates and stops (`sound_combined_halo2`).
        self.h2_drive_split_peer(index, slot, &drive, batch);
        // Halo 2: the host record's own stop refresh of a shared loop,
        // noted with its pool index for the walk's order (`h2_walk_stops`;
        // a member's stop refresh is noted by `drive_member`, before it
        // stops the host's controller through here).
        if self.plan.game == GameId::Halo2
            && matches!(drive, LoopDrive::Stop(LoopStop::Normal))
            && let Some(Some(l)) = self.owners.get(index).and_then(|o| o.loops.get(slot))
            && l.combined == Combined::Host
            && !l.stopping
        {
            let path = l.looping.path.to_ascii_lowercase();
            if !self.h2_walk_stops.contains_key(&path)
                && let Some(pool) = self.h2_ensure_record_index(index, slot)
            {
                self.h2_walk_stops.insert(path, pool);
            }
        }
        // A member of a combined loop runs nothing of its own
        // ([`Self::drive_member`]).
        if self.owners.get(index).and_then(|o| o.loops.get(slot)).is_some_and(|l| l.as_ref().is_some_and(|l| l.combined == Combined::Member)) {
            self.drive_member(index, slot, &drive, batch);
            return;
        }
        // The start gate (see `loop_gate`): a held loop starts on the first
        // update its gate opens, and a stop of a held loop has nothing to
        // stop.
        let (waiting, stopping) = match self.owners.get(index).and_then(|o| o.loops.get(slot)) {
            Some(Some(l)) => (l.waiting.is_some(), l.stopping),
            _ => return,
        };
        if waiting && stopping {
            // Stopped before its gate opened: nothing was started.
            return;
        }
        let starting = matches!(drive, LoopDrive::Start) || (waiting && matches!(drive, LoopDrive::Update));
        let mut drive = drive;
        if starting {
            if let Some((reason, detail)) = self.loop_gate(index, slot) {
                let (owner_id, producer, ordinal) = {
                    let o = &self.owners[index];
                    let Some(Some(l)) = o.loops.get(slot) else { return };
                    (o.id, l.producer, l.ordinal)
                };
                if let Some(Some(l)) = self.owners[index].loops.get_mut(slot) {
                    l.waiting = Some(reason);
                }
                let role = self.role(owner_id, producer, ordinal, 0);
                self.record_owner_once(index, format!("gate:{producer:?}:{ordinal}:{}", reason.label()), Some(role), reason, detail);
                return;
            }
            if let Some(Some(l)) = self.owners[index].loops.get_mut(slot) {
                l.waiting = None;
            }
            self.replace_stopping_peers(index, slot, batch);
            drive = LoopDrive::Start;
        } else if waiting {
            if matches!(drive, LoopDrive::Stop(_))
                && let Some(Some(l)) = self.owners[index].loops.get_mut(slot)
            {
                l.stopping = true;
            }
            // Nothing else reaches a held loop: it owns no request yet.
            return;
        }
        if matches!(drive, LoopDrive::Start) {
            // Halo 2: a start finding the shared loop of its definition
            // still stopping runs that loop again as a member
            // (`sound_combined_halo2`, `0x4F3B30` state 0 or 1 on a loop
            // whose `+82` is 2).
            let resumed = self.h2_join_stopping_shared(index, slot, batch);
            let member = resumed || self.join_combined(index, slot);
            // Halo 2: each instance's remastered peer record
            // (`sound_combined_halo2`).
            self.h2_ensure_split_peer(index, slot, batch);
            if member {
                // Halo 2: a member's start refresh replays the shared
                // loop's `in` (`sound_combined_halo2`, `0x4F3B30`); a
                // resumed loop played its `in` in the resume.
                if !resumed {
                    self.h2_replay_shared_in(index, slot, batch);
                }
                return;
            }
            self.note_reach_loop_inputs(index, slot);
        }
        let mut emits = Vec::new();
        {
            let plan = Arc::clone(&self.plan);
            let range = self.track_range(index, slot);
            let gate = |sound: &SoundDefinition| range.as_ref().is_none_or(|r| r.admits(&plan, sound));
            let Some(owner) = self.owners.get_mut(index) else { return };
            let Some(Some(l)) = owner.loops.get(slot) else { return };
            let LoopInputs { scale, alternate, .. } = Self::loop_inputs(owner, l);
            let Some(Some(l)) = owner.loops.get_mut(slot) else { return };
            l.controller.set_marker_counter(self.marker_counter);
            let mut ctx = LoopContext {
                game: plan.game,
                now: self.now,
                tick_rate: self.tick_rate,
                scale,
                alternate,
                sounds: &*plan,
                requests: &mut self.requests,
                settings: &self.settings,
                shared_histories: SharedHistories::lend(plan.rules, &mut self.shared),
                shared_random: world_random_for(plan.rules, &mut self.world_random),
                promotions: Some(&mut self.promotions),
                track_sound_gate: range.is_some().then_some(&gate as &dyn Fn(&SoundDefinition) -> bool),
            };
            match drive {
                LoopDrive::Start => l.controller.start(&mut ctx, &mut emits),
                LoopDrive::Update => l.controller.update(&mut ctx, &mut emits),
                LoopDrive::Feedback(f) => l.controller.feedback(f, &mut ctx, &mut emits),
                LoopDrive::Restore(track) => l.controller.restore_culled(track, &mut ctx, &mut emits),
                LoopDrive::ReplayIn => l.controller.replay_in(&mut ctx, &mut emits),
                LoopDrive::Resume => {
                    l.stopping = false;
                    l.controller.resume_from_stop(&mut ctx, &mut emits);
                }
                LoopDrive::ResumeContinue => {
                    l.stopping = false;
                    l.controller.continue_from_stop(&mut ctx, &mut emits);
                }
                LoopDrive::Stop(how) => {
                    // A second normal stop of a stopping loop changes nothing.
                    if l.stopping && how == LoopStop::Normal {
                        return;
                    }
                    l.stopping = true;
                    l.controller.stop(how, &mut ctx, &mut emits);
                }
            }
        }
        // Details the loop's deletion leaves untracked keep playing where
        // they are (looping_sound_manager::detail_stop).
        let untracked = self.owners.get_mut(index).and_then(|o| o.loops.get_mut(slot)).and_then(Option::as_mut).map(|l| l.controller.take_untracked_details()).unwrap_or_default();
        if !untracked.is_empty() {
            let marker = self.owners.get(index).and_then(|o| o.loops.get(slot)).and_then(Option::as_ref).and_then(|l| l.marker);
            for id in untracked {
                let Some(r) = self.live.get(&id) else { continue };
                let (role, path, kind, offset) = (r.role, r.sound.path.clone(), r.kind.clone(), r.offset);
                let fixed = self.fixed_source(&kind, self.request_position(&kind, marker, offset));
                // A detail never tracked (Halo CE's delayed bit) stays where
                // it started.
                if let Some(r) = self.live.get_mut(&id)
                    && r.untracked.is_none()
                {
                    r.untracked = Some(fixed);
                }
                self.record(Some(role), Some(id), SilenceReason::GameLimit, format!("{path}: its loop was deleted; the detail plays on untracked where it is (looping_sound_manager::detail_stop)"));
            }
        }
        let Some(owner) = self.owners.get(index) else { return };
        let Some(Some(l)) = owner.loops.get(slot) else { return };
        let (owner_id, producer, ordinal) = (owner.id, l.producer, l.ordinal);
        let marker = l.marker;
        let groups = start_sync_groups(&l.controller, &emits);
        self.sync_pending.extend(groups);
        for emit in emits {
            self.apply_emit(emit, RequestKind::Loop { owner: index, slot }, owner_id, producer, ordinal, marker, batch);
        }
        self.sync_pending.clear();
    }

    /// Whether owner `index`'s loop of `looping` is one instance of a loop
    /// all its instances share: Halo 2 keys a `combine all 3d playback`
    /// loop refreshed with a 3D source by its definition, not by its
    /// object (`halo2_tag_test` `0x4F3B30`: source spatialization mode
    /// nonzero and definition flag `0x80` → identifier `0x52B280(definition,
    /// 3)`; Ares `sound_refresh_looping` `0x18037B0F0` the same in Halo 3).
    /// The first-person view's own object is not 3D (its source is
    /// unspatialized), so its loop stays its own.
    ///
    /// Only Halo 2: Halo 3, ODST and Reach have the flag (Ares
    /// `_looping_sound_combine_all_3d_instances_bit`) but no loop in their
    /// kits sets it, so their combined path (Ares `calculate_positional_
    /// speaker_gain` with its own attenuation) is not built.
    fn combines(&self, index: usize, looping: &LoopingSoundDefinition) -> bool {
        self.plan.game == GameId::Halo2 && looping.flags.combine_all_3d_playback && !self.is_first_person(index)
    }

    /// The live host of the shared loop of `path` (owner, slot), if any:
    /// present, started (not waiting) and not stopping.
    fn combined_host(&self, path: &str) -> Option<(usize, usize)> {
        self.owners.iter().enumerate().filter(|(_, o)| o.present).find_map(|(index, o)| {
            o.loops.iter().enumerate().find_map(|(slot, l)| {
                let l = l.as_ref()?;
                (l.combined == Combined::Host && !l.stopping && l.waiting.is_none() && l.looping.path.eq_ignore_ascii_case(path)).then_some((index, slot))
            })
        })
    }

    /// A loop about to start joins the shared loop of its definition when
    /// it [`Self::combines`]: with a live host it becomes a member and
    /// starts nothing (returns true); with none it becomes the host and
    /// starts the loop (Halo 2 `0x4F3B30`: the first refresh creates the
    /// datum, `0x4F1E30`; later refreshes find it by definition and only
    /// add their speaker gains). Recorded once per owner and loop.
    fn join_combined(&mut self, index: usize, slot: usize) -> bool {
        let Some(Some(l)) = self.owners.get(index).and_then(|o| o.loops.get(slot)) else { return false };
        let looping = Arc::clone(&l.looping);
        let (producer, ordinal) = (l.producer, l.ordinal);
        if !self.combines(index, &looping) {
            return false;
        }
        let host = self.combined_host(&looping.path).filter(|&h| h != (index, slot));
        let role = if host.is_some() { Combined::Member } else { Combined::Host };
        if let Some(Some(l)) = self.owners[index].loops.get_mut(slot) {
            l.combined = role;
        }
        // Its record holds a pool index (made with the record, `datum_new`):
        // the walk's order decides which record's source the shared loop
        // plays from (`sound_combined_halo2::h2_shared_heir`).
        self.h2_ensure_record_index(index, slot);
        if let Some((host_index, _)) = host {
            let owner_id = self.owners[index].id;
            let host_id = self.owners[host_index].id;
            let role_id = self.role(owner_id, producer, ordinal, 0);
            self.record_owner_once(
                index,
                format!("combined:{producer:?}:{ordinal}"),
                Some(role_id),
                SilenceReason::GameLimit,
                format!("{}: `combine all 3d playback`: this instance shares the loop owner {host_id} runs and adds its speaker gains to that one voice (halo2_tag_test 0x4F3B30)", looping.path),
            );
            return true;
        }
        false
    }

    /// A combined loop's member: it has no controller of its own.
    ///
    /// - **Stop**: the member leaves. A forced stop (its record deleted
    ///   with its object, `0x86E010` → `0x44F9A0`, or skipped by the walk
    ///   for range) leaves the shared loop to the records still refreshing
    ///   it. A normal stop, a stop refresh of the shared
    ///   loop, stops the host's loop too (the game's datum is the
    ///   definition's, so an instance's stop refresh is the loop's: Halo 2
    ///   `0x4F3B30` with refresh state 2 runs the loop's stop; Ares
    ///   `sound_refresh_looping` then deletes and recreates it at the next
    ///   non-stop refresh, `last_refresh_state == stop`). Halo 2's
    ///   `0x4F3B30` (read whole, `sound_range_halo2` §4 "The stop
    ///   refresh") has no such deletion: the datum is deleted only by a
    ///   stop refresh (or finished ordered permutations) with no component
    ///   sounds left, and a later state-0/1 refresh of a datum still
    ///   playing its stop finds it and runs its tracks on from there
    ///   (the stop branch is taken only under state 2; the function ends
    ///   with `+82 = refresh state`).
    /// - **Update**: a running member's record refreshes the shared loop
    ///   each update (state 1, the walk's continue). With the host still
    ///   playing its stop (another record's stop refresh), that refresh
    ///   runs the stopping datum again with no `in`
    ///   ([`LoopDrive::ResumeContinue`],
    ///   [`LoopingSoundController::continue_from_stop`]). With no host left
    ///   at all (it finished its stop, or a forced stop other than its
    ///   owner's removal ended it), the first member to update becomes the
    ///   host and starts the loop anew (`0x4F3B30` finds no datum and
    ///   creates one, `0x4F1E30`). A host whose owner is removed hands the
    ///   loop, running or still playing its stop, to a member instead
    ///   ([`Self::h2_hand_over_shared_loop`]): the datum is not deleted
    ///   while a record refreshes it. After every walk the running loop
    ///   passes to the member the walk refreshed last (the highest pool
    ///   index, its source being the loop's: `0x451950` pool order,
    ///   `0x4F3B30` copies each refresh's source) when that member ranks
    ///   above the host's own record ([`Self::h2_resource_shared_loops`]).
    fn drive_member(&mut self, index: usize, slot: usize, drive: &LoopDrive<'_>, batch: &mut SoundBatch) {
        let Some(Some(l)) = self.owners.get(index).and_then(|o| o.loops.get(slot)) else { return };
        let path = l.looping.path.clone();
        if matches!(drive, LoopDrive::Update)
            && self.owners[index].present
            && !l.stopping
            && self.combined_host(&path).is_none()
            && let Some((h, hs)) = self.h2_combined_stopping_host(&path)
        {
            // A stop refresh later in this walk than this record's own
            // refresh: the datum stops after it, and this record runs it
            // again on the next walk (`h2_walk_stops`).
            let stopper = self.h2_walk_stops.get(&path.to_ascii_lowercase()).copied();
            let later = stopper.is_none_or(|p| self.h2_ensure_record_index(index, slot).is_some_and(|own| own > p));
            if later {
                self.drive_loop(h, hs, LoopDrive::ResumeContinue, batch);
            }
            return;
        }
        match drive {
            LoopDrive::Stop(how) => {
                if let Some(Some(l)) = self.owners[index].loops.get_mut(slot) {
                    l.stopping = true;
                }
                // Only a stop refresh (a normal stop) is the shared loop's.
                // A forced stop of a member is its record's deletion (its
                // object deleted, `0x86E010` → `0x44F9A0`, or the preview
                // closed) or its loss of range (the walk skips the record):
                // neither touches the datum, which the other records go on
                // refreshing (`0x4F2830` deletes a loop only when no record
                // refreshed it).
                if *how != LoopStop::Normal {
                    return;
                }
                // The stopping record's place in the walk (`h2_walk_stops`).
                if let Some(pool) = self.h2_ensure_record_index(index, slot) {
                    let entry = self.h2_walk_stops.entry(path.to_ascii_lowercase()).or_insert(pool);
                    *entry = (*entry).max(pool);
                }
                if let Some((h, hs)) = self.combined_host(&path) {
                    // The host instance's own remastered peer record is not
                    // the shared loop's (`sound_combined_halo2`).
                    self.h2_stop_shared_host(h, hs, batch);
                }
            }
            LoopDrive::Update if self.owners[index].present && !l.stopping && self.combined_host(&path).is_none() => {
                if let Some(Some(l)) = self.owners[index].loops.get_mut(slot) {
                    l.combined = Combined::No;
                }
                self.drive_loop(index, slot, LoopDrive::Start, batch);
            }
            _ => {}
        }
    }

    /// The voice of a combined loop's host (`index`, `slot`) for `sound`:
    /// it plays unspatialized (Halo 2's loop tracker `0x4F0C10` clears the
    /// source's spatialization mode for a definition-keyed loop; Ares
    /// `track_loop_track_sound` the same) with its own four speaker levels
    /// (`0x4F0D70`: each speaker's level is `real_gain_to_decibels` of the
    /// loop's summed gain, `0x4E2870`, pinned to `[−64, 0]` dB, plus the
    /// sound's and source's gains): the sum over every instance still
    /// refreshing it (host and members, each at its own point, its
    /// placement's distance overrides over the loop's runtime bounds) of
    /// [`crate::sound::game_sound_spatialization::halo2_combined_contribution`],
    /// rebuilt each update (`0x4F3B30` zeroes loop `+196..+208` on the first
    /// refresh of a frame). The rest of the gain (class, definition, scale)
    /// is the unspatialized voice's; no Doppler, no obstruction, distance 0.
    fn combined_spatial(&self, index: usize, l: &OwnerLoop, sound: &SoundDefinition, class: Option<&SoundClass>, hint: VoiceHint) -> (VoiceSpatial, bool, DopplerTrace) {
        let game = self.plan.game;
        let scale = self.owners.get(index).map(|o| Self::loop_inputs(o, l).scale);
        let globals = &self.plan.tables.globals;
        let inputs = SpatialInputs {
            scale,
            placement: None,
            first_person: false,
            nonspatial: true,
            wet: if self.environment.room.is_some() { 1.0 } else { 0.0 },
            occlusion: 0.0,
            global_gains: Some((globals.global_room_gain, globals.direct_path_gain)),
            invert_rolloff: false,
        };
        let selection = crate::sound::game_sound_spatialization::VoiceSelection { pitch_range: hint.pitch_range, playback_3d: Some(false), track: hint.track };
        let emitter = Emitter { position: self.listener.position, ..Emitter::default() };
        let (mut spatial, _, trace) = crate::sound::game_sound_spatialization::spatialize_selected(game, sound, class, &emitter, &self.listener, &inputs, &selection);
        let mut sum = [0.0f32; 4];
        for o in self.owners.iter().filter(|o| o.present) {
            for m in o.loops.iter().flatten() {
                if m.combined == Combined::No || m.stopping || m.waiting.is_some() || !m.looping.path.eq_ignore_ascii_case(&l.looping.path) {
                    continue;
                }
                let Some(add) = self.combined_contribution(o, m) else { continue };
                for (s, a) in sum.iter_mut().zip(add) {
                    *s += a;
                }
            }
        }
        use crate::sound::game_sound_spatialization::{decibels_to_gain, gain_to_decibels};
        spatial.speakers = Some(sum.map(|g| decibels_to_gain(gain_to_decibels(g))));
        spatial.spatialized = false;
        spatial.distance = 0.0;
        spatial.obstruction = 0.0;
        spatial.occlusion = 0.0;
        spatial.facing = VoiceSpatial::default().facing;
        (spatial, true, trace)
    }

    /// One instance's speaker gains in its combined loop
    /// ([`Self::combined_spatial`]); `None` when the listener is beyond
    /// its maximum distance or out of its sound scenery volume.
    fn combined_contribution(&self, o: &WorldOwner, m: &OwnerLoop) -> Option<[f32; 4]> {
        let game = self.plan.game;
        let base = crate::sound::game_sound_spatialization::loop_distance_bounds(game, &m.looping, &|p| self.plan.sound(p), &|c| self.plan.tables.classes.class(c).cloned()).map(|b| (b.minimum, b.maximum));
        let over = o.override_bounds();
        let ((minimum, maximum), _) = crate::sound::game_sound_spatialization::placement_distance(game, base, over)?;
        let mut position = Self::owner_point(o, m.marker);
        let listener = self.listener.position;
        let volume = o.volume();
        if volume != SoundVolume::Sphere {
            let up = [o.transform[6], o.transform[7], o.transform[8]];
            volume_distance(volume, position, up, listener)?;
            position = volume_apparent_position(volume, position, up, listener);
        }
        let (direction, distance) = listener_direction(&self.listener, position);
        crate::sound::game_sound_spatialization::halo2_combined_contribution(direction, distance, minimum, maximum)
    }

    /// A loop about to start replaces a copy of itself that is still
    /// stopping (the same producer, ordinal and effect slot): the stopping
    /// copy is cut ([`SOURCE_LOSS_STOP`]) while the new one starts with its
    /// authored startup fade, rather than both playing (reach-expiry.md
    /// "Return": a source valid again during an explicit stop replaced the
    /// stopping loop and used the authored startup duration; the old voice
    /// retired with reason 3 and its callback left the replacement intact).
    /// Measured on Reach; Halo 3 / ODST do the same (`looping_sound_refresh`
    /// deletes a loop whose last refresh was a stop when a new refresh is
    /// not, `looping_sound_manager.cpp:656`, and the old loop's sounds lose
    /// their tracker: [`SOURCE_LOSS_STOP`]).
    ///
    /// A copy is of the same definition: a Halo 2 remastered peer slot
    /// shares its original's producer, ordinal and effect slot but is its
    /// own record (`0x455790`), so neither replaces the other. And the
    /// stopping copy's retirement is not a stop of its record, which lives
    /// on in the new copy, so it does not reach the record's running
    /// remastered peer ([`Self::h2_stop_without_peer`]; elsewhere a plain
    /// stop).
    fn replace_stopping_peers(&mut self, index: usize, slot: usize, batch: &mut SoundBatch) {
        let Some(owner) = self.owners.get(index) else { return };
        let Some(Some(l)) = owner.loops.get(slot) else { return };
        let key = (l.producer, l.ordinal, l.effect);
        let path = l.looping.path.clone();
        let peers: Vec<usize> = owner
            .loops
            .iter()
            .enumerate()
            .filter(|(i, p)| *i != slot && p.as_ref().is_some_and(|p| p.stopping && p.waiting.is_none() && !p.controller.is_finished() && (p.producer, p.ordinal, p.effect) == key && p.looping.path.eq_ignore_ascii_case(&path)))
            .map(|(i, _)| i)
            .collect();
        let how = SOURCE_LOSS_STOP;
        for peer in peers {
            self.h2_stop_without_peer(index, peer, how, batch);
        }
    }

    /// Reach's layer and marker inputs a loop has no producer for, recorded
    /// once per owner and loop as `InputUnavailable`:
    ///
    /// - **Layers 1–4** follow the controller's mask
    ///   (`LoopingSoundController::set_layer_mask`), which only HaloScript's
    ///   `sound_looping_activate_layer` / `sound_looping_deactivate_layer`
    ///   writes (loop-scheduler.md "Layer selection"; the research names no
    ///   object, animation or effect producer). The preview runs no scripts,
    ///   so the mask stays at its creation value, empty: layer zero plays and
    ///   layers 1–4 stay silent.
    /// - **Marker waits** (`make fades wait for markers`, `make layer wait
    ///   for markers`) test the marker gate, whose counter and stamps the
    ///   audio backend's channel updates write when a playing chunk carries
    ///   flag bit 27 or 29 (loop-scheduler.md "Marker timing", `0x1405B97C0`
    ///   from `0x1405B8DB7` / `0x1405B9299` / `0x1405BA458`). Those are PCM
    ///   positions inside the session, not animation markers or step
    ///   events, and the session reports no marker crossings to the world, so
    ///   the gate stays closed: the native result for an absent backend.
    fn note_reach_loop_inputs(&mut self, index: usize, slot: usize) {
        if self.plan.game != GameId::HaloReach {
            return;
        }
        let Some(owner) = self.owners.get(index) else { return };
        let Some(Some(l)) = owner.loops.get(slot) else { return };
        let (owner_id, producer, ordinal) = (owner.id, l.producer, l.ordinal);
        let looping = Arc::clone(&l.looping);
        let layers: Vec<u16> = looping.tracks.iter().filter_map(|t| t.layer).filter(|layer| (1..=4).contains(layer)).collect();
        // A waiting track's gate opens only on its recordings' marker
        // chunks (`PlaybackFeedback::ChunkMarker`); with none in any of
        // them it stays closed, the native result for a source with no
        // marker (loop-scheduler.md).
        let plan = Arc::clone(&self.plan);
        let marked = |path: &Option<String>| {
            path.as_deref()
                .and_then(|p| plan.sound(p))
                .is_some_and(|s| s.media.iter().any(|m| m.marker_chunk_ends.as_ref().is_some_and(|ends| !ends.is_empty())))
        };
        let waits = looping.tracks.iter().filter(|t| t.flags.wait_for_marker || t.flags.layer_wait_for_marker).any(|t| {
            ![&t.r#in, &t.r#loop, &t.out, &t.alt_loop, &t.alt_out, &t.alt_trans_in, &t.alt_trans_out].into_iter().any(&marked)
        });
        let role = self.role(owner_id, producer, ordinal, 0);
        if !layers.is_empty() {
            self.record_owner_once(
                index,
                format!("layers:{producer:?}:{ordinal}"),
                Some(role),
                SilenceReason::InputUnavailable,
                format!("{}: layer tracks {layers:?} stay off: only scripts (`sound_looping_activate_layer`) set the layer mask, and the preview runs none (loop-scheduler.md)", looping.path),
            );
        }
        if waits {
            self.record_owner_once(
                index,
                format!("markers:{producer:?}:{ordinal}"),
                Some(role),
                SilenceReason::InputUnavailable,
                format!("{}: marker waits see a closed gate: no recording of the waiting tracks carries a marker chunk (chunk flag bit 27 or 29), so nothing stamps it (loop-scheduler.md \"Marker timing\")", looping.path),
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_emit(&mut self, emit: LoopEmit, kind: RequestKind, owner: OwnerId, producer: ProducerKind, ordinal: u32, marker: Option<u16>, batch: &mut SoundBatch) {
        match emit {
            LoopEmit::Start { request, part, sound, at, generation, pieces, persistent, offset, gain_db, promotion_rule } => {
                let part_index = match part {
                    LoopPart::Track(t) => u32::from(t),
                    LoopPart::HaloCePitchChange { track, outgoing } => {
                        if !self.live.get(&outgoing).is_some_and(|r| r.started && r.channel && !r.retired && r.inaudible_until_ms.is_none()) {
                            return;
                        }
                        u32::from(track)
                    }
                    LoopPart::TrackOverlap(t) => 0x1_0000 | u32::from(t),
                    LoopPart::Detail(d) => 0x2_0000 | u32::from(d),
                    LoopPart::TrackRange(t) => 0x3_0000 | u32::from(t),
                };
                let role = self.role(owner, producer, ordinal, part_index);
                let bus = if matches!(kind, RequestKind::Background) { Bus::Ambience } else { Bus::Scene };
                let game = self.plan.game;
                let ce_relative_detail = game == GameId::HaloCe && matches!(kind, RequestKind::Background) && matches!(part, LoopPart::Detail(_));
                let position = if ce_relative_detail { offset.unwrap_or([0.0; 3]) } else { self.request_position(&kind, marker, offset) };
                // A background loop's ordinal is its ambience handle; its
                // tracks play at the handle's scale (a detail's impulse
                // takes a scale only through `inherit scale`).
                let background_scale = if matches!(kind, RequestKind::Background) && !matches!(part, LoopPart::Detail(_)) { self.background_scale(ordinal) } else { None };
                // Its location is the listener's, wherever the offset puts
                // its point.
                let world_detail = (matches!((&kind, part), (RequestKind::Background, LoopPart::Detail(_))) && self.background_detail_has_a_point(request))
                    .then(|| FixedSource { position, location: self.listener_location() });
                let hint = VoiceHint { pitch_range: pieces.first().map(|p| usize::from(p.choice.pitch_range)), detail: matches!(part, LoopPart::Detail(_)), first_person: None, background_scale, untracked: world_detail, track: self.track_voice(&kind, request) };
                let (mut spatial, audible, _) = self.place_traced(&sound, position, &kind, marker, None, hint);
                // A detail no listener can hear makes no sound and keeps its
                // expired deadline: it asks again at the next update (Halo 2
                // `0x42F9E0` → `0x42E9F0` status 4, no listener within the
                // maximum distance or the gain at or below −64 dB: no sound,
                // and `0x4F2830` reschedules only on a sound or status 1;
                // Ares `sound_impulse_new` → `sound_definition_can_start_
                // new_impulse_sound` for Halo 3 / ODST, `looping_sound_
                // manager.cpp:1270–1284`).
                if matches!(part, LoopPart::Detail(_)) && !audible && self.plan.rules.detail_before_channel {
                    if let Some(controller) = self.loop_controller_mut(&kind, request) {
                        controller.detail_refused(request);
                    }
                    return;
                }
                let class = sound.class;
                let class_row = self.plan.tables.classes.class(class).cloned();
                let priority = promoted_priority(game, &self.class_rules(&sound), spatial.distance);
                let max_lateness_ms = if persistent { f32::INFINITY } else { self.one_shot_lateness_ms(class_row.as_ref()) };
                // A loop's track voices fade by the class's loop fade mode;
                // its details are one-shots with the title's shape.
                let fade_curve = if persistent { self.loop_fade_curve(class_row.as_ref()) } else { FadeCurve::classic(sound.game) };
                let sync_group = self.sync_pending.remove(&request);
                // The loop's channel: a track is a persistent loop (Reach
                // sends it straight to the channel search; Halo 3 / ODST
                // limit one-shots only), a detail a one-shot of its owner.
                let owner_index = match kind {
                    RequestKind::Loop { owner, .. } => Some(owner),
                    _ => None,
                };
                // Reach: a detail's promotion rule is its admission
                // candidate's (sound `+216`, `0x1400CB8D0` → `0x1400CBBD0`).
                self.note_promotion(request, promotion_rule);
                // CE tests audibility before making a sound datum (0x881940
                // for all track components, 0x883D20 for details). A
                // refused component must not evict an audible incumbent.
                let channel = (game != GameId::HaloCe || audible) && self.admit(request, role, &sound, owner_index, &spatial, persistent, self.ms(at), true, batch);
                if let LoopPart::HaloCePitchChange { track, outgoing } = part {
                    // A refused replacement leaves the playing channel and
                    // its queue intact. The next update can ask again.
                    if !channel {
                        return;
                    }
                    let (Some(controller), Some(piece)) = (self.loop_controller_mut(&kind, outgoing), pieces.first()) else {
                        self.admission.release(request.serial);
                        return;
                    };
                    controller.accept_ce_pitch_change(track, outgoing, request, piece, &sound);
                }
                // A detail is an impulse: admitted at its request's time,
                // then delayed by its travel to the listener (classic.md
                // §4), unless its sound propagates instantly or the title
                // flags a listener-relative loop's details to ignore the
                // speed of sound ([`detail_ignores_travel`]; audit group 0
                // classic #25). Its distance is the detail's own point (the
                // loop's point plus its offset, or the listener plus its
                // offset), a sphere (Ares `detail_sound_build_impulse_
                // definition` sets `_sound_volume_sphere`).
                let travel_ms = if matches!(part, LoopPart::Detail(_)) && !sound.flags.instant_propagation && !detail_ignores_travel(game, matches!(kind, RequestKind::Background)) {
                    let distance = if ce_relative_detail {
                        spatial.distance
                    } else {
                        let l = self.listener.position;
                        ((position[0] - l[0]).powi(2) + (position[1] - l[1]).powi(2) + (position[2] - l[2]).powi(2)).sqrt()
                    };
                    impulse_travel_ms(game, distance)
                } else {
                    0.0
                };
                let at = if travel_ms > 0.0 {
                    let travel_ticks = travel_ms / 1000.0 * self.tick_rate;
                    let t = at.as_ticks() + f64::from(travel_ticks.max(0.0));
                    TickTime::new(crate::game::world_clock::Tick(t.floor() as u64), t.fract() as f32)
                } else {
                    at
                };
                // Halo CE: a detail is an impulse started by the loop update
                // (`0x881F60` → `sound_start` `0x883D20`), so a travel past
                // 250 ms sets its delayed bit too, and the sound update
                // (`0x8829A0`) never calls its tracker (`0x886B30`): it
                // stays where it started and plays on whatever becomes of
                // its loop **[traced: `0x8829A0`, `0x883D20` read whole]**
                // ([`LoopingSoundController::detail_never_tracked`]).
                let ce_delayed_detail = game == GameId::HaloCe && travel_ms > 0.0;
                if !channel && persistent {
                    // Virtual: silent until it is admitted.
                    spatial.gain = 0.0;
                }
                let voice = VoiceParams { bus, class, priority, spatial, max_lateness_ms, persistent, fade_curve, sync_group };
                let mut pieces = pieces;
                apply_loop_gain(&mut pieces, gain_db);
                let detail = matches!(part, LoopPart::Detail(_));
                let source_gain_db = loop_sound_source_gain_db(game, detail, gain_db);
                // Halo CE, Halo 2, Halo 3, Reach: a track sound refused a
                // channel is deleted ([`SoundRules::refused_loop_sound_is_lost`]: CE
                // `0x881B80` → `0x886030`; H2 `0x42C5E0` → `0x4326E0` reason
                // 7; Ares `sound_manager.cpp:3483`; Reach `0x1400c6430` →
                // `0x1400cf7d0`). The track loses it as it loses a displaced
                // voice ([`LoopingSoundController::lose_voice`]) and its next
                // update starts a new sound (`resume_track`: the body, CE
                // fading in over 2.0 s, Halo 2, Halo 3 and Reach over 0.5 s),
                // which asks admission again; on Halo 2 a handed-over voice
                // next in the track's list becomes its main voice instead
                // (`0x4F0F40`). The session is asked for nothing.
                let lost = !channel && persistent && self.plan.rules.refused_loop_sound_is_lost;
                if lost && self.loop_controller_mut(&kind, request).and_then(|c| c.lose_voice(request)).is_some() {
                    return;
                }
                let refused_detail = !channel && !persistent && detail;
                // Halo 2, Halo 3 and ODST seek a channel after creating the
                // sound, so they keep the next period already drawn. In CE
                // and Reach a refusal restores the expired deadline.
                let restored_deadline = refused_detail
                    && !self.plan.rules.detail_before_channel
                    && self.loop_controller_mut(&kind, request).is_some_and(|controller| controller.detail_refused(request));
                // A detail taken back by the controller has no voice to mark.
                if ce_delayed_detail && !restored_deadline && let Some(controller) = self.loop_controller_mut(&kind, request) {
                    controller.detail_never_tracked(request);
                }
                // Halo CE's background detail keeps its offset from the
                // listener's head, not a point in the world.
                let untracked = world_detail.or_else(|| (ce_delayed_detail && !ce_relative_detail).then(|| self.fixed_source(&kind, position)));
                let mut live = LiveRequest::new(kind, role, sound, offset, position, persistent);
                live.untracked = untracked;
                live.channel = channel;
                live.retired = game == GameId::HaloCe && !channel && !persistent;
                live.pitch_range = hint.pitch_range;
                live.track_impulse = matches!(part, LoopPart::TrackOverlap(_));
                live.source_gain_db = source_gain_db;
                live.track_gain_db = gain_db;
                if lost {
                    // A stopping loop's sound (its stop state as a new sound;
                    // the loop no longer restarts tracks) is deleted all the
                    // same: the session ends it unstarted, and its one
                    // `Ended` reaches the controller.
                    live.retired = true;
                    self.live.insert(request, live);
                    batch.push(SoundOp::Start { request, role, at, voice, generation, pieces });
                    batch.push(SoundOp::Cancel { request, fade_ms: 0.0 });
                    return;
                }
                if !channel && persistent {
                    // A virtual loop asks the session for nothing: a silent
                    // start would still take a physical source. Its start
                    // goes out when it is admitted (`readmit`).
                    live.held = Some(Box::new(HeldLoopStart { voice, generation, pieces, gain_db: None }));
                    self.live.insert(request, live);
                    return;
                }
                self.live.insert(request, live);
                batch.push(SoundOp::Start { request, role, at, voice, generation, pieces });
                if let LoopPart::HaloCePitchChange { outgoing, .. } = part {
                    batch.push(SoundOp::CrossfadeHaloCePitch { request, outgoing });
                }
                if !channel && !persistent {
                    // A refused detail never plays: the session drops the
                    // start or ends it before mixing. CE may defer the
                    // Start to a later scan; Cancel can still remove it.
                    batch.push(SoundOp::Cancel { request, fade_ms: 0.0 });
                }
            }
            LoopEmit::Queue { request, generation, mode, mut pieces } => {
                if let Some(live) = self.live.get(&request) {
                    apply_loop_gain(&mut pieces, live.track_gain_db);
                }
                self.route(SoundOp::Queue { request, generation, mode, pieces }, batch);
            }
            LoopEmit::Release { request, at, fade_ms } => self.route(SoundOp::Release { request, at, fade_ms }, batch),
            LoopEmit::Cancel { request, fade_ms } => self.route(SoundOp::Cancel { request, fade_ms }, batch),
            LoopEmit::SetGain { request, gain_db, ramp_ms } => self.route(SoundOp::SetGain { request, gain_db, ramp_ms, curve: None }, batch),
            LoopEmit::CrossfadePitchRange { outgoing, incoming, gain_db, from_silence, fade_ms } => {
                // Equal power, whatever the class's loop fade mode.
                let curve = Some(FadeCurve::loop_fade(self.plan.game, crate::sound::sound_classes::LoopFadeCurve::SquareRoot));
                let gain_db = gain_db + self.live.get(&incoming).map_or(0.0, |r| self.ambience_gain_db(r));
                if from_silence {
                    self.route(SoundOp::SetGain { request: incoming, gain_db: SILENT_DB, ramp_ms: 0.0, curve }, batch);
                }
                self.route(SoundOp::SetGain { request: incoming, gain_db, ramp_ms: fade_ms, curve }, batch);
                self.route(SoundOp::SetGain { request: outgoing, gain_db: SILENT_DB, ramp_ms: fade_ms, curve }, batch);
            }
            LoopEmit::RestartHalo2BodyFade { request, at, fade_ms } => self.route(SoundOp::RestartHalo2BodyFade { request, at, fade_ms }, batch),
            LoopEmit::Silent { part, reason, detail } => {
                let part_index = match part {
                    LoopPart::Track(t) | LoopPart::TrackOverlap(t) | LoopPart::TrackRange(t) | LoopPart::HaloCePitchChange { track: t, .. } => u32::from(t),
                    LoopPart::Detail(d) => 0x2_0000 | u32::from(d),
                };
                let role = self.role(owner, producer, ordinal, part_index);
                self.record(Some(role), None, reason, detail);
            }
        }
    }

    /// Send `op` for a live request, or fold it into the request's held
    /// start when the session has not been asked for it
    /// ([`LiveRequest::held`]):
    /// - a queue change edits the held pieces (an append extends them; any
    ///   other mode replaces them, since nothing is playing yet);
    /// - a gain is kept for the start;
    /// - a spatial update is dropped (the start takes the placement of the
    ///   update that admits it), as is a refresh of a not-yet-playing fade;
    /// - a release or cancel ends it: the held start goes out with a
    ///   cancel in the same batch, so the session drops it unstarted and
    ///   its one `Ended` reaches the controller (as a refused detail's
    ///   does), never holding a source.
    fn route(&mut self, op: SoundOp, batch: &mut SoundBatch) {
        let request = match &op {
            SoundOp::Queue { request, .. }
            | SoundOp::SetGain { request, .. }
            | SoundOp::RestartHalo2BodyFade { request, .. }
            | SoundOp::Release { request, .. }
            | SoundOp::Cancel { request, .. }
            | SoundOp::SetSpatial { request, .. } => *request,
            _ => {
                batch.push(op);
                return;
            }
        };
        let now = self.now;
        let ce_cut = self.plan.game == GameId::HaloCe && matches!(&op, SoundOp::Cancel { fade_ms, .. } if *fade_ms == 0.0);
        let Some(r) = self.live.get_mut(&request) else {
            batch.push(op);
            return;
        };
        if ce_cut {
            if r.retired {
                return;
            }
            r.retired = true;
            r.channel = false;
            self.admission.release(request.serial);
        }
        let role = r.role;
        let Some(held) = r.held.as_mut() else {
            batch.push(op);
            return;
        };
        match op {
            SoundOp::Queue { generation, mode, pieces, .. } => {
                held.generation = generation;
                match mode {
                    QueueMode::Append => held.pieces.extend(pieces),
                    _ => held.pieces = pieces,
                }
            }
            SoundOp::SetGain { gain_db, .. } => held.gain_db = Some(gain_db),
            SoundOp::SetSpatial { .. } | SoundOp::RestartHalo2BodyFade { .. } => {}
            _ => {
                let held = r.held.take().map(|h| *h);
                if let Some(HeldLoopStart { voice, generation, pieces, .. }) = held {
                    batch.push(SoundOp::Start { request, role, at: now, voice, generation, pieces });
                    batch.push(SoundOp::Cancel { request, fade_ms: 0.0 });
                }
            }
        }
    }

    /// Where a request plays from now.
    fn request_position(&self, kind: &RequestKind, marker: Option<u16>, offset: Option<[f32; 3]>) -> [f32; 3] {
        let base = match kind {
            RequestKind::Loop { owner, .. } => self.owners.get(*owner).map(|o| Self::owner_point(o, marker)),
            RequestKind::Impulse { owner: Some(owner), marker: m } => self.owners.get(*owner).map(|o| Self::owner_point(o, *m)),
            RequestKind::Impulse { owner: None, .. } | RequestKind::Background => None,
        };
        let base = base.unwrap_or(self.listener.position);
        match offset {
            Some(o) => [base[0] + o[0], base[1] + o[1], base[2] + o[2]],
            None => base,
        }
    }

    /// Where the marker at position `marker` of `owner`'s list is, else the
    /// owner's origin. A marker the model lacks has a frame all the same
    /// where the title gives it one
    /// ([`crate::sound::sound_scene::PlannedMarker::at`]): node zero of the
    /// object that owns the attachment, scenery included, in Halo 2
    /// (Sapien `0x5B4790` → `0x9CD0F0`, the look-up `0x9C5970`), Halo 3
    /// (Sapien `0x140944640`) and ODST (Sapien `0x14056DE70` → `0x1409E7B30`
    /// → `0x1409DF950`); the object's own point in Reach and Halo 4; and a
    /// marker that is back is the marker again (family-lifetimes.md). Halo
    /// CE loops never get here with a missing marker (their start gate holds
    /// them: `loop_gate`); the miss is recorded once by the callers.
    fn owner_point(owner: &WorldOwner, marker: Option<u16>) -> [f32; 3] {
        origin_of(marker.and_then(|m| owner.marker_frame(m)).unwrap_or(&owner.transform))
    }

    /// An owner's emitter at `position`. Its cone faces along the marker's
    /// frame when the request has a marker with one (the node rotation
    /// times the marker's local forward: ce-moving-marker.md #3), else
    /// along the owner's.
    fn owner_emitter(owner: &WorldOwner, position: [f32; 3], marker: Option<u16>) -> Emitter {
        let t = marker.and_then(|m| owner.marker_frame(m)).unwrap_or(&owner.transform);
        let len = |v: [f32; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        let forward = [t[0], t[1], t[2]];
        let up = [t[6], t[7], t[8]];
        // The owner's scale either way (a marker frame carries the node's
        // rotation; the scale is the object's).
        let scale = len([owner.transform[0], owner.transform[1], owner.transform[2]]).max(1e-6);
        let unit = |v: [f32; 3]| {
            let l = len(v);
            if l > 1e-6 { [v[0] / l, v[1] / l, v[2] / l] } else { [1.0, 0.0, 0.0] }
        };
        Emitter { position, forward: unit(forward), up: unit(up), velocity: owner.velocity, scale }
    }

    /// Spatial parameters for one request.
    ///
    /// Beyond [`crate::sound::game_sound_spatialization::spatialize`]: a sound scenery's loop is heard from its
    /// volume (a cylinder or pill measures to its axis, a flat cylinder or
    /// one the listener is above or below is out of reach; the apparent
    /// position is the clamped axis point: [`volume_distance`],
    /// [`volume_apparent_position`]; spatial.md "Shapes", Reach MCC
    /// `0x1400CF490`); the emitter's facing goes to the session in listener
    /// space (for Wwise cones); obstruction and occlusion come from the
    /// level's structure and doors when the plan has them
    /// ([`crate::sound::sound_obstruction::ObstructionWorld::obstruct`];
    /// spatial.md #12), else none.
    fn place(&self, sound: &SoundDefinition, position: [f32; 3], kind: &RequestKind, marker: Option<u16>, owner_loop: Option<&OwnerLoop>) -> (VoiceSpatial, bool) {
        let (spatial, audible, _) = self.place_traced(sound, position, kind, marker, owner_loop, VoiceHint::default());
        (spatial, audible)
    }

    /// [`Self::place`], with the voice's pitch terms apart for the trace
    /// ([`DopplerTrace`]). The placement's distance and cone overrides
    /// ([`crate::sound::game_sound_spatialization::PlacementOverride`]) and
    /// the plan's global gains
    /// ([`crate::sound::sound_classes::SoundGlobals`]) go to
    /// [`crate::sound::game_sound_spatialization::spatialize_selected`].
    fn place_traced(&self, sound: &SoundDefinition, position: [f32; 3], kind: &RequestKind, marker: Option<u16>, owner_loop: Option<&OwnerLoop>, hint: VoiceHint) -> (VoiceSpatial, bool, DopplerTrace) {
        let game = self.plan.game;
        // An underwater listener hears each class through its underwater
        // pair (Ares `sound_class_get_propagation`, `sound_manager.cpp:
        // 4270-4310`): direct and reverb gains, base obstruction and
        // occlusion.
        let in_water = if self.underwater && self.plan.rules.underwater_propagation { self.plan.tables.classes.class(sound.class).map(SoundClass::in_water) } else { None };
        let class = in_water.as_ref().or_else(|| self.plan.tables.classes.class(sound.class));
        // A combined loop's track voice: every instance's speaker gains.
        if let RequestKind::Loop { owner, slot } = kind
            && !hint.detail
            && let Some(l) = owner_loop.or_else(|| self.owners.get(*owner).and_then(|o| o.loops.get(*slot)).and_then(Option::as_ref))
            && l.combined == Combined::Host
        {
            return self.combined_spatial(*owner, l, sound, class, hint);
        }
        // A sound scenery volume the listener cannot reach.
        let mut out_of_volume = false;
        let ce_relative_detail = game == GameId::HaloCe && matches!(kind, RequestKind::Background) && hint.detail;
        // A background detail out in the world is a positioned source like
        // any other ([`Self::background_detail_has_a_point`]).
        let world_detail = matches!(kind, RequestKind::Background) && hint.untracked.is_some();
        let (emitter, placement, scale, nonspatial) = match kind {
            RequestKind::Loop { owner, slot } => {
                let o = self.owners.get(*owner);
                let l = owner_loop.or_else(|| o.and_then(|o| o.loops.get(*slot)).and_then(Option::as_ref));
                let marker = marker.or_else(|| l.and_then(|l| l.marker));
                let mut emitter = o.map_or_else(|| Emitter { position, ..Emitter::default() }, |o| Self::owner_emitter(o, position, marker));
                if let Some(o) = o.filter(|o| o.volume() != SoundVolume::Sphere) {
                    // The volume's axis runs up the placement's up axis by
                    // `height` from the voice's point (spatial.md).
                    let up = [o.transform[6], o.transform[7], o.transform[8]];
                    let volume = o.volume();
                    let listener = self.listener.position;
                    out_of_volume = volume_distance(volume, emitter.position, up, listener).is_none();
                    emitter.position = volume_apparent_position(volume, emitter.position, up, listener);
                }
                let placement = o.and_then(|o| o.planned.sound_scenery.and_then(|s| s.distances));
                let scale = match (o, l) {
                    (Some(o), Some(l)) => Some(Self::loop_inputs(o, l).scale),
                    _ => None,
                };
                // `fake spatialization with distance`: attenuated by
                // distance but not panned (below), never fully non-spatial.
                let unpanned = l.is_some_and(|l| !l.looping.flags.always_spatialize && l.looping.flags.fake_spatialization_with_distance);
                (emitter, placement, scale, unpanned)
            }
            RequestKind::Impulse { owner, marker: own } => {
                let marker = marker.or(*own);
                let emitter = owner.and_then(|o| self.owners.get(o)).map_or_else(|| Emitter { position, ..Emitter::default() }, |o| Self::owner_emitter(o, position, marker));
                (emitter, None, None, false)
            }
            // The background ambience plays at the listener, unpanned.
            // Reach: the handle's slewed scale is the voice's scale input.
            RequestKind::Background => (Emitter { position: if ce_relative_detail || world_detail { position } else { self.listener.position }, ..Emitter::default() }, None, hint.background_scale, !world_detail),
        };
        // Only the background bed is fully non-spatial; a loop flagged
        // `fake spatialization with distance` keeps its distance gain and
        // loses only its panning (reach-moving-loop.md: a stereo bed on a
        // placed object still fades out at its cutoff).
        let background = matches!(kind, RequestKind::Background) && !world_detail;
        // Obstruction and occlusion along the path from the voice to the
        // listener (a point source; the background bed plays at the
        // listener and is never obstructed).
        // The direct loss `b` and the reverb loss `c` (acoustic-dsp.md §2):
        // the combined obstruction and exclusion controls (door occlusion
        // folded into each once) through the class curve. The voice routes
        // `b` of the dry path and `c` of the room path through their
        // filters; it does not combine them again. A refusal (Halo CE's
        // exact default obstruction, `classic_refuses`) is a gate, not a
        // loss: the listener is not chosen and the voice is not heard
        // (`haloce_mcc_tag_test` `0x886950`, `a1[15] != 1.0`; acoustics.md
        // `0x40C310` / `0x40C5B0`).
        let mut refused = false;
        let (obstruction, occlusion) = match &self.plan.obstruction {
            Some(world) if !background => {
                // The source's own object is passed through (reach-dispatch.md:
                // the ignored object). Reach's source radius is the
                // `don't obstruct distance` chain
                // ([`reach_transmission_radius`]; g3:67):
                // the sound scenery placement's override first, then the
                // playing pitch range, the definition and the class; an
                // unspatialized (unpanned) source gets 0.
                let ignore_object = match kind {
                    RequestKind::Loop { owner, .. } | RequestKind::Impulse { owner: Some(owner), .. } => self.owners.get(*owner).and_then(|o| match o.planned.owner {
                        SourceOwner::Object(object) => Some(object),
                        SourceOwner::PlacedEffect(_) => None,
                    }),
                    _ => None,
                };
                // The large-source branch (Halo 2 entry +71, `0x4337F0` →
                // `0x4EFE80`: the cluster path in place of the ray; Halo 3 /
                // ODST entry +0x4D, `0x18017D140` / `0x1405773C0`: the
                // forward ray, the room distance and the dead band). The
                // runtime source flag `0x2000` comes from a sky attachment,
                // which no preview owner is: false.
                //
                // `ignore_position` (the unspatialized cluster-valid entry,
                // H2 +68, H3/ODST +0x4A) stays clear: the only preview
                // source of that kind is the background bed, which plays at
                // the listener and is never queried (above); in the game
                // it sits in the listener's cluster, where the branch gives
                // obstruction 0 and no room step.
                let source_radius = if nonspatial { 0.0 } else { reach_transmission_radius(sound, class, hint.pitch_range, placement.as_ref()) };
                let huge_transmission = crate::sound::sound_obstruction::huge_transmission(false, class.is_some_and(|c| c.use_huge_transmission), sound.flags.use_huge_transmission);
                // The source's cluster is stored with it, apart from its
                // point (Halo CE `haloce_mcc_tag_test` 0x87B1E2 and
                // 0x87B1AF). Halo 2's reaches only the large-source entry
                // (+60, 0x4337F0).
                let source_cluster = match hint.untracked {
                    _ if game == GameId::Halo2 && !huge_transmission => None,
                    Some(fixed) => fixed.location,
                    None => self.source_location(kind, emitter.position),
                };
                let query = crate::sound::sound_obstruction::ObstructionQuery { source_radius, ignore_object, huge_transmission, source_cluster, listener_cluster: self.observer.reference(), ..Default::default() };
                let detail = world.obstruct_query(game, self.listener.position, emitter.position, &query).detail;
                if crate::sound::sound_obstruction::classic_refuses(game, &detail) {
                    refused = true;
                    (0.0, 0.0)
                } else {
                    let (direct, room) = detail.losses();
                    let (t, base_o, base_c) = class.map_or((1.0, 0.0, 0.0), |c| (c.transmission_multiplier, c.base_obstruction, c.base_occlusion));
                    (crate::sound::sound_obstruction::class_loss(direct, t, base_o), crate::sound::sound_obstruction::class_loss(room, t, base_c))
                }
            }
            _ => (0.0, 0.0),
        };
        // Halo 4 / H2AMP: an emitter in a cluster whose environment forces a
        // low-pass is fully occluded (`0x14034EFA0`; research wave 9, g0:78
        // (c)). The background bed is not an emitter of a cluster here
        // [inferred: whether the game's ambience emitter is among the
        // transmission sources H4 `0x1400CF170` collects (by its emitter
        // flag bits) was not traced; it cannot change the outcome here: the
        // bed sits at the listener, so it shares the listener's cluster,
        // and the caller `0x14034F230` reaches `0x14034EFA0` only for a
        // source in another cluster]; the preview has one view.
        let occlusion = if !background && forced_lowpass_occludes(game, &self.plan, emitter.position, self.listener_location(), 1) { 1.0 } else { occlusion };
        let globals = &self.plan.tables.globals;
        // The first-person view's own object (the "First person" preview
        // override on the standalone root): unpanned, at the sound's `first
        // person gain` (Ares `update_spatialization_if_first_person`
        // `0x180311CB0`).
        // A request's own bit wins (Halo 4 / H2AMP object impulses:
        // `ImpulsePlacement::first_person`).
        let first_person = match kind {
            RequestKind::Loop { owner, .. } | RequestKind::Impulse { owner: Some(owner), .. } => hint.first_person.unwrap_or_else(|| self.is_first_person(*owner)),
            _ => hint.first_person.unwrap_or(false),
        };
        let inputs = SpatialInputs {
            scale,
            placement,
            first_person,
            nonspatial: background && !ce_relative_detail,
            wet: if self.environment.room.is_some() { 1.0 } else { 0.0 },
            occlusion,
            global_gains: Some((globals.global_room_gain, globals.direct_path_gain)),
            // Only ODST's radio-hack sound-effect copy sets it; the preview
            // builds no sound effects (research wave 9 g5:40).
            invert_rolloff: false,
        };
        // The request's `3d` playback bit (reach-moving-loop.md: a cleared
        // bit bypasses Doppler and panning; Ares `game_sound.cpp:4019–4030`,
        // `:4189`, `looping_sound_manager.cpp:2223`): a loop's track takes
        // the loop's flag, its detail is 3D only when mono, a one-shot takes
        // its sound's own flag (`None`).
        let playback_3d = match kind {
            RequestKind::Loop { .. } if hint.detail => Some(encoding_of(sound.encoding) == Encoding::Mono),
            RequestKind::Background if world_detail => Some(encoding_of(sound.encoding) == Encoding::Mono),
            RequestKind::Loop { .. } => Some(!nonspatial),
            _ => None,
        };
        let selection = crate::sound::game_sound_spatialization::VoiceSelection { pitch_range: hint.pitch_range, playback_3d, track: hint.track };
        // CE background details (unlike the backing tracks) have mode 2 in
        // 0x881F60. Their offset goes straight to the head-relative device
        // pose (0x8875E0), and 0x886950 compares length squared to max.
        let listener = if ce_relative_detail { ListenerState::default() } else { self.listener };
        let (mut spatial, mut audible, trace) = crate::sound::game_sound_spatialization::spatialize_selected(game, sound, class, &emitter, &listener, &inputs, &selection);
        if ce_relative_detail {
            let maximum = crate::sound::game_sound_spatialization::sound_distance_bounds(game, sound, class, None).maximum;
            audible = spatial.distance * spatial.distance < maximum;
        }
        if nonspatial && !background {
            spatial.spatialized = false;
        }
        if out_of_volume || refused {
            // The engine's largest finite distance: beyond every bound; or
            // Halo CE's audibility gate refused the fully blocked source.
            spatial.gain = 0.0;
            audible = false;
        }
        spatial.obstruction = if obstruction.is_finite() { obstruction.clamp(0.0, 1.0) } else { 0.0 };
        spatial.occlusion = if occlusion.is_finite() { occlusion.clamp(0.0, 1.0) } else { 0.0 };
        spatial.facing = if background { VoiceSpatial::default().facing } else { Self::facing(&self.listener, emitter.forward) };
        (spatial, audible, trace)
    }

    /// [`Self::place_traced`] of live request `id` where it plays now.
    fn place_live(&self, id: RequestId, r: &LiveRequest) -> (VoiceSpatial, bool, DopplerTrace) {
        let position = match (&r.kind, r.untracked) {
            (RequestKind::Impulse { owner: None, .. }, _) => r.position,
            (RequestKind::Background, _) if self.plan.game == GameId::HaloCe && r.offset.is_some() => r.position,
            (_, Some(fixed)) => fixed.position,
            (kind, None) => {
                let marker = match kind {
                    RequestKind::Loop { owner, slot } => self.owners.get(*owner).and_then(|o| o.loops.get(*slot)).and_then(Option::as_ref).and_then(|l| l.marker),
                    RequestKind::Impulse { marker, .. } => *marker,
                    RequestKind::Background => None,
                };
                self.request_position(kind, marker, r.offset)
            }
        };
        // Slot 0's raise follows the placed point (a biped's object impulse:
        // `ImpulsePlacement::raise`); a detached one kept it in its fixed
        // point already.
        let position = match &r.kind {
            RequestKind::Impulse { owner: Some(_), .. } => add3(position, r.impulse_raise),
            _ => position,
        };
        let background_scale = if matches!(r.kind, RequestKind::Background) && r.offset.is_none() { self.background_request_scale(id) } else { None };
        let hint = VoiceHint { pitch_range: r.pitch_range, detail: r.offset.is_some(), first_person: r.first_person, background_scale, untracked: r.untracked, track: self.track_voice(&r.kind, id) };
        self.place_traced(&r.sound, position, &r.kind, None, None, hint)
    }

    /// An emitter's forward in listener space (x forward, y left, z up),
    /// unit: the direction of `listener + forward` from the listener.
    fn facing(listener: &ListenerState, forward: [f32; 3]) -> [f32; 3] {
        let p = listener.position;
        listener_direction(listener, [p[0] + forward[0], p[1] + forward[1], p[2] + forward[2]]).0
    }

    /// Apply one accepted simulation step. See the module documentation.
    pub fn advance(&mut self, input: &SoundStep<'_>) -> SoundBatch {
        if self.retired {
            return self.batch();
        }
        let step = input.step;
        self.tick_rate = step.tick_rate;
        // One sound update (Reach `0x1400D0140`); signed and wrapping as the
        // gate's difference is.
        self.marker_counter = self.marker_counter.wrapping_add(1);
        if step.discontinuity == Some(Discontinuity::Reload) {
            self.epoch = step.epoch;
        }
        let dt = step.seconds() as f32;
        let jumped = step.discontinuity.is_some();

        // 1. The listener, before the first install starts anything: the
        // owners' first refresh gates (`attachment_refreshes`) and the
        // first placements read it.
        let mut listener = input.listener;
        listener.velocity = match (self.previous_listener, input.listener_teleported || jumped || dt <= 0.0) {
            (Some(prev), false) => std::array::from_fn(|i| (listener.position[i] - prev[i]) / dt),
            _ => [0.0; 3],
        };
        if listener.velocity.iter().any(|v| !v.is_finite()) {
            listener.velocity = [0.0; 3];
        }
        self.previous_listener = Some(listener.position);
        self.listener = listener;
        // Every title's observer copies a new location only for a valid
        // cluster. Distance and the obstruction ray follow the actual
        // camera even when its new position lies in no leaf.
        self.observer.observe(input.listener_cluster);
        if let Some(world) = self.plan.obstruction.as_deref() {
            if self.plan.rules.objects_block {
                self.colliders = input.colliders.cloned();
                world.set_object_colliders(self.colliders.clone());
            }
            // A machine without a sound of its own still opens and closes
            // its portals.
            for pose in input.owners {
                if let (SourceOwner::Object(object), Some(position)) = (pose.owner, pose.device)
                    && input.absent.binary_search(&pose.owner).is_err()
                {
                    world.set_machine_position(self.plan.game, object, position);
                }
            }
        }
        let mut batch = if self.installed {
            self.batch()
        } else {
            self.absent = input.absent.to_vec();
            self.close_door_portals(input.absent);
            self.install_posed(TickTime::at(step.from), &StepPoses::of(input, self.plan.id))
        };
        batch.from = step.from;
        batch.to = step.to;
        batch.discontinuity = step.discontinuity.or(batch.discontinuity);
        batch.push(SoundOp::SetListener(listener));
        // The listener's medium (Ares `sound_manager.cpp:3246`): the class
        // pairs, the propagation bed, ducking and room all read it.
        self.underwater = listener_underwater(self.plan.game, input.underwater, self.plan.water.as_deref(), listener.position);
        self.raining = input.raining.unwrap_or_else(|| match &self.plan.weather {
            PlanWeather::None | PlanWeather::Halo2 => false,
            PlanWeather::Odst(clusters) => self.observer.reference().is_some_and(|here| clusters.contains(&here)),
            PlanWeather::Reach(_) => input.rain > 0.0,
        });

        // A seek replaces the timeline: one-shots of the old one that have
        // not started never will (animation-sync.md #16).
        if step.discontinuity == Some(Discontinuity::Seek) {
            self.cancel_unstarted(|_| true, &mut batch);
            // Every clip's cues start a new generation (animation-sync.md:
            // a seek replaces the timeline).
            for owner in &mut self.owners {
                owner.cues.seek();
            }
        }

        // 2. Owners: those gone and those back first (effective at once),
        // then the poses.
        if self.absent != input.absent {
            self.take_absent(input, &mut batch);
        }
        // Halo 2: a cue reads the markers as its tick began
        // ([`Self::cue_markers_before`], [`Self::swap_cue_markers`]).
        let cue_markers = self.cue_markers_before(&input.events.events);
        let same_plan = input.plan == self.plan.id;
        // Another plan's marker places are not this one's.
        let tick_markers: &[TickMarkers] = if same_plan { &input.events.tick_markers } else { &[] };
        // The cue frames of the runs Halo 2 cues started this step.
        let mut cue_frames: Vec<(u32, TickTime, MarkerFrame)> = Vec::new();
        for pose in input.owners {
            let Some(index) = self.find_owner(pose.owner) else { continue };
            let owner = &mut self.owners[index];
            owner.take_pose(pose, same_plan);
            if jumped || dt <= 0.0 {
                owner.velocity = [0.0; 3];
            }
        }
        self.connect_roots();
        for index in 0..self.owners.len() {
            self.start_unstarted(index, &mut batch);
        }
        // The object impulse trackers run on the sounds already started:
        // one started by this update's events is first tracked at the next
        // (Halo 2 `0x42D490`, Halo CE `0x8829A0`: not before its start time
        // has passed).
        self.track_object_impulses(&mut batch);
        self.refresh_owners(input, &mut batch);

        // 3. Events, in the order they happened: the step's, and those of
        // the effects the world started itself.
        let mut own = StepEvents::default();
        self.clock.events(&step, &mut own);
        let mut events: Vec<Cow<'_, StepEvent>> = input.events.events.iter().map(Cow::Borrowed).chain(own.events.into_iter().map(Cow::Owned)).collect();
        events.sort_by(|a, b| a.at.partial_cmp(&b.at).unwrap_or(std::cmp::Ordering::Equal));
        let mut queue = VecDeque::from(events);
        // What the user auditioned since the last step.
        self.now = TickTime::at(step.from);
        self.start_asked_effects(&step, &mut queue, &mut cue_frames);
        let mut rounds = 0usize;
        while let Some(event) = queue.pop_front() {
            self.now = event.at;
            let swapped = self.swap_cue_markers(&event, &cue_markers, tick_markers, &cue_frames);
            self.handle_event(&event, &mut batch);
            if let Some((index, markers)) = swapped
                && let Some(owner) = self.owners.get_mut(index)
            {
                owner.markers = markers;
            }
            if !self.starting.is_empty() && rounds < MOST_EFFECT_ROUNDS_PER_STEP {
                rounds += 1;
                self.start_asked_effects(&step, &mut queue, &mut cue_frames);
            }
        }
        self.now = TickTime::at(step.to);
        // Wwise starts waiting for their banks count down per game update.
        self.update_delayed_posts(step.ticks(), &mut batch);
        // Removed owners' emitters whose posts have drained are
        // unregistered after their idle grace (the same emitter loop).
        self.drain_emitters(step.ticks(), &mut batch);
        // Looping attachments' own emitters, the same rule.
        self.drain_loop_emitters(step.ticks(), &mut batch);

        // 4. The environment, then the propagation's medium change cues.
        self.update_environment(input, &mut batch);
        self.propagation_cues(&mut batch);

        // 5. Loop controllers.
        for index in 0..self.owners.len() {
            if !self.owners[index].present {
                continue;
            }
            self.gate_effect_loop_locations(index, &mut batch);
            for slot in 0..self.owners[index].loops.len() {
                self.drive_loop(index, slot, LoopDrive::Update, &mut batch);
            }
        }
        // Halo 2: a shared loop started this update (its gate opened in
        // step 5, or an event started it) still ends the walk with the last
        // refreshed record as its host (`sound_combined_halo2`).
        self.h2_rehost_shared_loops();
        // The environment's classic background loops (their gain is the
        // ambience controller's, step 4; the loop's own scale is 1, Reach's
        // the handle's scale).
        let handles: Vec<u32> = self.environment.backgrounds.iter().map(|(id, _)| *id).collect();
        for id in handles {
            let mut emits = Vec::new();
            let scale = self.background_scale(id).unwrap_or(1.0);
            {
                let plan = Arc::clone(&self.plan);
                let Some((_, BackgroundVoice::Classic(controller))) = self.environment.backgrounds.iter_mut().find(|(h, _)| *h == id) else { continue };
                controller.set_marker_counter(self.marker_counter);
                let mut ctx = LoopContext {
                    game: plan.game,
                    now: self.now,
                    tick_rate: self.tick_rate,
                    scale,
                    alternate: false,
                    sounds: &*plan,
                    requests: &mut self.requests,
                    settings: &self.settings,
                    shared_histories: SharedHistories::lend(plan.rules, &mut self.shared),
                    shared_random: world_random_for(plan.rules, &mut self.world_random),
                    promotions: Some(&mut self.promotions),
                    track_sound_gate: None,
                };
                controller.update(&mut ctx, &mut emits);
            }
            background_emits(self, id, emits, &mut batch);
        }
        // Halo 4 / H2AMP loops: their parameters, after the poses and
        // functions are in (wwise.md "Loop updates").
        self.update_wwise_loops(step.ticks(), &mut batch);
        // Halo 4 / H2AMP objects' `Sound RTPCs`, every update after the
        // loops (`sound_object_rtpcs`: H4 `0x140F20900` and siblings).
        if self.is_wwise() {
            use crate::sound::sound_object_rtpcs::{RtpcOwner, RtpcTarget, object_rtpc_ops, push_object_rtpc_ops};
            // The owners with rows, the attachments of each whose loop
            // lives, and whether its own emitter (`+604`) exists: an object
            // row sends only then (H2AMP weapon producer `0x140E8FB90` tests
            // it at `0x140E8FC76`; `sound_object_rtpcs`).
            let with_rows: Vec<(usize, Vec<u32>, bool)> = self
                .owners
                .iter()
                .enumerate()
                .filter(|(_, o)| o.present && !o.planned.rtpcs.is_empty())
                .map(|(i, o)| {
                    let live = o.wwise_loops.iter().flatten().filter(|l| l.producer == ProducerKind::Attachment && !l.stopping).map(|l| l.ordinal).collect();
                    (i, live, o.planned.rtpcs.iter().any(|r| r.target == RtpcTarget::Object) && self.owner_has_emitter(i) == Some(true))
                })
                .collect();
            let owners = with_rows.iter().map(|(i, live, has_emitter)| {
                let o = &self.owners[*i];
                RtpcOwner { id: o.id, rows: &o.planned.rtpcs, functions: if o.posed { &o.functions } else { &[] }, live_attachments: live, has_emitter: *has_emitter }
            });
            let ops = object_rtpc_ops(&mut self.object_rtpcs, owners);
            // An attachment row goes to its loop's own game object
            // (`sound_wwise_emitters`; handler case `0x21`, H4 `0x140207D40`).
            let all = &self.owners;
            let own = |id: OwnerId, ordinal: u32| {
                all.iter().filter(|o| o.id == id).flat_map(|o| o.wwise_loops.iter().flatten()).any(|l| l.producer == ProducerKind::Attachment && l.ordinal == ordinal && crate::sound::sound_wwise_emitters::has_own_emitter(l.producer, &l.looping))
            };
            let ops = self.wwise_emitters.route_rtpc_ops(ops, own);
            push_object_rtpc_ops(&mut batch, ops);
        }
        // Halo 4 / H2AMP objects' `Sound Sweeteners`, after their RTPCs in
        // the same producers (`sound_object_sweeteners`: H4 `0x140F02710`,
        // `0x140F20900` and siblings): each crossing of a switch point is a
        // one-shot on the owner (the biped's emitter post `0x1402047D0` and
        // the others' object impulse `0x14020D230` both land on the
        // object's own emitter, never on one of its loops' game objects:
        // the post's role is the owner's unit role, which
        // `LoopEmitters::route_role` leaves on the owner), through the
        // ordinary impulse path (its event, player event and `Don't play
        // time`).
        if self.is_wwise() {
            use crate::sound::sound_object_sweeteners::{SWEETENER_ROLE_BASE, SweetenerEmitter, SweetenerOwner, object_sweetener_posts};
            // `has_emitter`: the preview's units never die, and a living
            // biped always has its emitter when its producer runs (H4
            // `0x140EFF660`, `sound_combiners::biped_has_emitter`); the other
            // types' producers do not read it.
            let owners = self.owners.iter().filter(|o| o.present && !o.planned.sweeteners.is_empty()).map(|o| SweetenerOwner {
                id: o.id,
                rows: &o.planned.sweeteners,
                functions: if o.posed { &o.functions } else { &[] },
                has_emitter: crate::sound::sound_combiners::biped_has_emitter(false),
            });
            let posts = object_sweetener_posts(&mut self.object_sweeteners, owners);
            let at = self.now;
            for post in posts {
                let Some(index) = self.owners.iter().position(|o| o.id == post.owner) else { continue };
                let role = self.role(post.owner, ProducerKind::Unit, SWEETENER_ROLE_BASE + u32::from(post.row), 0);
                // Through the object impulse (vehicles, weapons, equipment,
                // a biped without its emitter): marker `NONE` and the point
                // `(0, 0, 0)` (H4 `off_1421E5978`), located by the posted
                // sound (a combiner's by entry 0's, `post.world_origin`),
                // so location bit 0 keeps it at the world origin, detached
                // (H4 `0x14020D140` → `0x1402036D0`, H2AMP `0x140208DD0` →
                // `0x1401FF2F0`); slot 0 raises a biped's point, and the
                // post carries the impulse's first-person bit (a combiner's
                // 0). On a biped's own emitter (`0x1402047D0`) none of that
                // applies.
                let object_impulse = (post.emitter == SweetenerEmitter::ObjectImpulse).then_some(ObjectImpulse { combiner: post.combiner, origin_point: true, entry_world_point: post.world_origin });
                let source = ImpulseSource { object_impulse, ..ImpulseSource::default() };
                let _ = self.impulse_from(index, post.sound.as_str(), None, at, role, 0.0, source, &mut batch);
            }
        }
        self.prune_finished_loops();
        self.retry_held_admission(|h| h.channel_wait || h.cancel_wait, &mut batch);
        self.expire_held();
        self.stop_untracked_halo3_track_voices(&mut batch);
        self.update_inaudible_fades(&mut batch);

        // 6. Place every live request.
        let ce = self.plan.game == GameId::HaloCe;
        let mut ce_audibility = Vec::new();
        let placed: Vec<(RequestId, VoiceSpatial, DopplerTrace, Option<u16>)> = self
            .live
            .iter()
            .filter_map(|(id, r)| {
                if ce && r.retired {
                    return None;
                }
                let (spatial, audible, trace) = self.place_live(*id, r);
                if ce && (!audible || r.inaudible_until_ms.is_some()) {
                    ce_audibility.push((*id, audible));
                }
                Some((*id, spatial, trace, r.sound.class))
            })
            .collect();
        ce_audibility.sort_unstable_by_key(|(id, _)| *id);
        for (id, audible) in ce_audibility {
            self.update_ce_audibility(id, audible, &mut batch);
        }
        // The trace keeps the live requests' pitch terms; Reach on slews
        // each voice's obstruction and occlusion toward this update's
        // targets (`reach_tag_test` `0x1400C3F10`: by `dt / interp` per
        // update, the class's `transmission interpolation time`, ≤ 0 →
        // 0.5 s; a voice's first update snaps). A voice placed for the
        // first time here snaps: its start was placed at the target.
        self.doppler.retain(|id, _| self.live.contains_key(id));
        self.transmission.retain(|id, _| self.live.contains_key(id));
        let reach = is_reach_family(self.plan.game) && !self.is_wwise();
        let mut placements: Vec<(RequestId, VoiceSpatial)> = Vec::with_capacity(placed.len());
        for (id, mut spatial, trace, class) in placed {
            if ce && self.live.get(&id).is_none_or(|r| r.retired) {
                continue;
            }
            self.doppler.insert(id, trace);
            if reach {
                let interp = self.plan.tables.classes.class(class).map_or(0.0, |c| c.transmission_interpolation_s);
                let previous = self.transmission.get(&id).copied();
                let first = previous.is_none() || jumped;
                let (o, c) = previous.unwrap_or((spatial.obstruction, spatial.occlusion));
                let obstruction = crate::sound::sound_obstruction::reach_transmission_step(o, spatial.obstruction, dt, interp, first);
                let occlusion = crate::sound::sound_obstruction::reach_transmission_step(c, spatial.occlusion, dt, interp, first);
                self.transmission.insert(id, (obstruction, occlusion));
                spatial.obstruction = obstruction;
                spatial.occlusion = occlusion;
            }
            placements.push((id, spatial));
        }
        placements.sort_by_key(|(id, _)| *id);
        self.cull_loops(&mut placements, &mut batch);
        self.readmit(&mut placements, &mut batch);
        for (request, spatial) in placements {
            self.route(SoundOp::SetSpatial { request, spatial }, &mut batch);
        }
        self.update_halo3_playback_controllers();
        batch
    }

    /// An absent machine no longer controls its portals. Halo 2's mapping
    /// records which door can place its own sounds; later games clear the
    /// portal's live sound loss.
    fn close_door_portals(&mut self, gone: &[SourceOwner]) {
        let Some(world) = self.plan.obstruction.as_deref() else { return };
        let objects: Vec<ObjectIndex> = gone
            .iter()
            .filter_map(|owner| match owner {
                SourceOwner::Object(object) => Some(*object),
                SourceOwner::PlacedEffect(_) => None,
            })
            .collect();
        if self.plan.game == GameId::Halo2 && !objects.is_empty() {
            self.h2_doors.get_or_insert_with(|| world.h2_door_state()).remove_level_objects(&objects);
        } else if self.plan.rules.room_propagation {
            world.release_machine_portals(&objects);
        }
    }

    /// Owners hidden or deleted since the last step go by the title's rule
    /// ([`Self::remove_owner`]); those shown again are made anew, as the
    /// game makes an object.
    fn take_absent(&mut self, input: &SoundStep<'_>, batch: &mut SoundBatch) {
        let before = std::mem::replace(&mut self.absent, input.absent.to_vec());
        let gone: Vec<SourceOwner> = input.absent.iter().copied().filter(|owner| before.binary_search(owner).is_err()).collect();
        self.close_door_portals(&gone);
        for owner in gone {
            if let Some(index) = self.find_owner(owner) {
                self.remove_owner(index, batch);
            }
        }
        let plan = Arc::clone(&self.plan);
        let poses = StepPoses::of(input, plan.id);
        for owner in before {
            if !self.is_absent(owner)
                && self.find_owner(owner).is_none()
                && let Some((_, planned)) = plan.owner(owner)
            {
                self.make_owner(planned, &poses, batch);
            }
        }
    }

    /// Tag test `0x8829A0` arms the 2 s fade once (sound `+4 & 4`)
    /// and reverses it over 0.5 s if a listener qualifies again. `0x8875E0`
    /// deletes a channel's sound at zero, irrespective of its sound kind.
    /// A failed tracker is a separate, immediate stop before this check.
    fn update_ce_audibility(&mut self, request: RequestId, audible: bool, batch: &mut SoundBatch) {
        let now_ms = self.ms(self.now);
        let Some(live) = self.live.get_mut(&request) else { return };
        let curve = Some(FadeCurve::Linear);
        match (live.inaudible_until_ms, audible) {
            (None, false) => {
                live.inaudible_until_ms = Some(now_ms + f64::from(INAUDIBLE_FADE_OUT_MS));
                self.route(SoundOp::SetGain { request, gain_db: SILENT_DB, ramp_ms: INAUDIBLE_FADE_OUT_MS, curve }, batch);
            }
            (Some(_), true) => {
                live.inaudible_until_ms = None;
                let gain_db = self.live.get(&request).map_or(0.0, |r| self.ambience_gain_db(r));
                self.route(SoundOp::SetGain { request, gain_db, ramp_ms: INAUDIBLE_FADE_IN_MS, curve }, batch);
            }
            (Some(end), false) if now_ms >= end => {
                let (kind, role, path) = (live.kind.clone(), live.role, live.sound.path.clone());
                // Running primaries can be recreated by the next loop
                // update. Keep the retired request until its Ended, which
                // is keyed to this request rather than the replacement.
                self.route(SoundOp::Cancel { request, fade_ms: 0.0 }, batch);
                if let Some(controller) = self.loop_controller_mut(&kind, request) {
                    let _ = controller.lose_voice(request);
                }
                self.record(Some(role), Some(request), SilenceReason::Retired, format!("{path}: its CE inaudible fade reached zero"));
            }
            _ => {}
        }
    }

    /// Held one-shots were never sent.
    fn cancel_held_impulses(&mut self, which: impl Fn(&LiveRequest) -> bool) {
        let (dropped, kept): (Vec<HeldStart>, Vec<HeldStart>) = std::mem::take(&mut self.held).into_iter().partition(|h| which(&h.live));
        self.held = kept;
        for h in dropped {
            let detail = if h.cancel_wait { "waiting for an earlier cue's cancellation" } else if h.channel_wait { "waiting for a channel" } else { "its recording was pending" };
            self.record(Some(h.role), Some(h.request), SilenceReason::Cancelled, format!("{}: cancelled while {detail}", h.live.sound.path));
        }
    }

    /// Cancel every live one-shot that has not started and `which`
    /// selects. The session drops a scheduled start on `Cancel`; the world
    /// forgets the request now, so a late `Ended` for it is only counted. A
    /// Wwise loop's own `out` post is left to finish its loop.
    fn cancel_unstarted(&mut self, which: impl Fn(&LiveRequest) -> bool, batch: &mut SoundBatch) {
        self.cancel_held_impulses(&which);
        let mut ids: Vec<RequestId> = self
            .live
            .iter()
            .filter(|&(id, r)| !r.started && !r.persistent && matches!(r.kind, RequestKind::Impulse { .. }) && which(r) && !self.wwise_posts.get(id).is_some_and(|p| p.wwise_loop.is_some()))
            .map(|(id, _)| *id)
            .collect();
        ids.sort();
        for id in ids {
            batch.push(SoundOp::Cancel { request: id, fade_ms: 0.0 });
            self.admission.release(id.serial);
            self.wwise_posts.remove(&id);
            self.external_sources.remove(&id);
            if let Some(r) = self.live.remove(&id) {
                self.record(Some(r.role), Some(id), SilenceReason::Cancelled, format!("{}: cancelled before it started", r.sound.path));
            }
        }
    }

    fn cancel_animation_cues(&mut self, owner: OwnerId, generation: u32, batch: &mut SoundBatch) {
        self.cancel_delayed_animation_posts(owner, generation);
        let old_cue = |r: &LiveRequest| r.occurrence.is_some_and(|o| o.role.owner == owner && o.role.producer == ProducerKind::Animation && o.generation != generation);
        self.cancel_held_impulses(old_cue);
        let mut requests = Vec::new();
        for (request, live) in &mut self.live {
            if !live.started && !live.cancel_before_start && old_cue(live) {
                live.cancel_before_start = true;
                requests.push(*request);
            }
        }
        requests.sort();
        for request in requests {
            // The renderer may already have started it since the last feedback.
            batch.push(SoundOp::CancelUnstarted { request });
        }
    }

    /// Step 6's admission pass: every channel holder is compared at its
    /// current distance (`update_distance`: incumbents are weighed where
    /// they are now), then every virtual loop asks for a channel again, in
    /// request order (a loop that lost its channel, or never got one, comes
    /// back when one frees or it beats an incumbent). A loop still without
    /// a channel is silent this step.
    ///
    /// Only a title that keeps a refused loop sound has virtual loops
    /// (ODST): Halo CE, Halo 2, Halo 3 and Reach delete it and
    /// the track asks again with a new sound at its next update
    /// ([`SoundRules::refused_loop_sound_is_lost`], `apply_emit`), so nothing of theirs
    /// waits here.
    fn readmit(&mut self, placements: &mut [(RequestId, VoiceSpatial)], batch: &mut SoundBatch) {
        if self.is_wwise() {
            return;
        }
        for (id, spatial) in placements.iter() {
            if self.live.get(id).is_some_and(|r| r.channel) {
                self.admission.update_distance(id.serial, spatial.distance);
            }
        }
        let now_ms = self.ms(self.now);
        for (id, spatial) in placements.iter() {
            let Some(r) = self.live.get(id).filter(|r| r.persistent && !r.channel && !r.culled && !r.retired && r.awaiting.is_none()) else { continue };
            let (role, sound) = (r.role, Arc::clone(&r.sound));
            let owner = match r.kind {
                RequestKind::Loop { owner, .. } => Some(owner),
                _ => None,
            };
            if self.admit(*id, role, &sound, owner, spatial, true, now_ms, false, batch)
                && let Some(r) = self.live.get_mut(id)
            {
                r.channel = true;
                // A loop that never had a voice starts one now, at this
                // update's placement.
                if let Some(held) = r.held.take() {
                    let HeldLoopStart { mut voice, generation, pieces, gain_db } = *held;
                    voice.spatial = *spatial;
                    batch.push(SoundOp::Start { request: *id, role, at: self.now, voice, generation, pieces });
                    if let Some(gain_db) = gain_db {
                        batch.push(SoundOp::SetGain { request: *id, gain_db, ramp_ms: 0.0, curve: None });
                    }
                }
            }
        }
        // A re-admission may have displaced a loop placed before it.
        for (id, spatial) in placements.iter_mut() {
            if self.live.get(id).is_some_and(|r| r.persistent && !r.channel) {
                spatial.gain = 0.0;
            }
        }
    }

    /// Halo 3 / ODST: the per-definition cull at the end of
    /// `process_looping_sounds` ([`crate::sound::sound_loops_halo3::cull_by_priority`];
    /// Ares `looping_sound_manager.cpp:1290–1309`, `0x18037DA20`; ODST
    /// `0x140571CA0`). Each owner loop is grouped by its first track's sound
    /// and ranked by its listener distance; only the class's `max sounds per
    /// tag` best play.
    ///
    /// The game walks the loops in data-array order (`data_next_index`:
    /// ascending absolute index, a new loop taking the lowest free one,
    /// `datum_new`, `memory/data.cpp:374–414`); here owner order, then slot,
    /// stands for it. The order decides only which loop leads a group, and
    /// so whose class's `max sounds per tag` the group takes
    /// (`get_priority_cutoff_for_looping_sound_definition_index` reads the
    /// first loop's definition's class): the cutoff itself does not depend
    /// on the order ([`crate::sound::sound_loops_halo3::priority_cutoff`],
    /// checked over every order of random groups of up to six). Loops of
    /// different definitions whose first tracks share a sound and whose
    /// classes differ may take another limit here than in the game: the
    /// preview's owner loops do not live and die with the game's loop
    /// datums, so the game's slot reuse is not reproduced.
    ///
    /// A culled loop's track main voices are stopped and their tracks keep
    /// their place (the tracker of a culled loop's track sound returns false,
    /// so the looping sound stops, `track_loop_track_sound` → `refresh_sounds`
    /// `sound_stop`, and `looping_sound_stop` clears the track's primary
    /// sound; [`LoopingSoundController::cull_request`]). The loop itself
    /// stays and competes each update; once inside the cut its tracks start
    /// again as the refresh restarts a track without a sound: the body, not
    /// `in`, fading in over 0.5 s (`sound_inaudible_fade_back_in_time`,
    /// [`LoopingSoundController::restore_culled`]).
    ///
    /// **Not modelled:** the game's culled bit is consumed by the first of
    /// the loop's track sounds its tracker visits (in sound data-array
    /// order), so a culled multi-track loop loses one track sound per
    /// update, not all at once; here every main voice of a culled loop
    /// stops. Overlap voices (a crossfade's outgoing sound) are left to
    /// end. Background loops (no owner) are not ranked. The restore happens
    /// on the update the cut admits the loop, not at the next game update.
    fn cull_loops_halo3(&mut self, placements: &mut Vec<(RequestId, VoiceSpatial)>, batch: &mut SoundBatch) {
        use crate::sound::sound_loops_halo3::{CullCandidate, cull_by_priority, first_track_sound, source_priority};
        let mut loops: Vec<(usize, usize)> = Vec::new();
        let mut candidates: Vec<CullCandidate> = Vec::new();
        for (owner, o) in self.owners.iter().enumerate() {
            if !o.present {
                continue;
            }
            for (slot, l) in o.loops.iter().enumerate() {
                let Some(l) = l.as_ref() else { continue };
                if l.combined == Combined::Member || l.waiting.is_some() {
                    continue;
                }
                let snapshot = l.controller.snapshot();
                let live: Vec<(u16, &str)> = snapshot.iter().filter(|t| t.request.is_some()).map(|t| (t.track, t.state)).collect();
                let culled: Vec<(u16, String)> = l.controller.culled_tracks().into_iter().map(|(t, sound)| (t, sound.path.clone())).collect();
                let queued_without_sound: Vec<u16> = live.iter().map(|(t, _)| *t).filter(|t| !l.controller.queued_state_has_sound(usize::from(*t))).collect();
                let position = Self::owner_point(o, l.marker);
                let volume = o.volume();
                let up = [o.transform[6], o.transform[7], o.transform[8]];
                let distance = volume_distance(volume, position, up, self.listener.position);
                candidates.push(CullCandidate {
                    key: first_track_sound(&l.looping, &live, &culled, &queued_without_sound),
                    limit: self.plan.tables.classes.class(l.looping.sound_class).map_or(0, |c| usize::from(c.max_sounds_per_tag)),
                    priority: source_priority(distance, !self.is_first_person(owner)),
                    combine: l.looping.flags.combine_all_3d_playback,
                });
                loops.push((owner, slot));
            }
        }
        let verdicts = cull_by_priority(&candidates);
        // The culled loop's tracker fails (`track_loop_track_sound`: the
        // culled bit) and `refresh_sounds` stops its sound at once
        // ([`SOURCE_LOSS_STOP`]).
        let fade_ms = 0.0;
        let mut retired: HashSet<RequestId> = HashSet::new();
        for (i, &(owner, slot)) in loops.iter().enumerate() {
            let Some(Some(l)) = self.owners.get(owner).and_then(|o| o.loops.get(slot)) else { continue };
            if !verdicts[i] {
                let back: Vec<u16> = l.controller.culled_tracks().into_iter().map(|(t, _)| t).collect();
                for t in back {
                    self.drive_loop(owner, slot, LoopDrive::Restore(t), batch);
                }
                continue;
            }
            let requests: Vec<RequestId> = l.controller.snapshot().into_iter().filter_map(|t| t.request).collect();
            let limit = candidates[i].limit;
            for id in requests {
                let taken = self.owners.get_mut(owner).and_then(|o| o.loops.get_mut(slot)).and_then(|l| l.as_mut()).and_then(|l| l.controller.cull_request(id));
                if taken.is_none() {
                    continue;
                }
                batch.push(SoundOp::Cancel { request: id, fade_ms });
                self.admission.release(id.serial);
                if let Some(r) = self.live.remove(&id) {
                    self.record(
                        Some(r.role),
                        Some(id),
                        SilenceReason::GameLimit,
                        format!("{}: over its class's `max sounds per tag` = {limit} for loops of this sound, ranked by listener distance; its track sound stops and the loop stays (Ares cull_looping_sounds_by_priority; ODST 0x140571CA0)", r.sound.path),
                    );
                }
                retired.insert(id);
            }
        }
        if !retired.is_empty() {
            placements.retain(|(id, _)| !retired.contains(id));
        }
    }

    /// Reach: rank the persistent loops sharing a definition by listener
    /// distance and keep only the class's `max sounds per tag` nearest
    /// (reach-competition.md, `0x140272c61`: 8 `m60` emitters of
    /// `water_light_lapping`, 4 per tag). The cutoff is the first excluded
    /// distance; a loop at or beyond it loses, so two tied at the cutoff
    /// both lose.
    ///
    /// A losing track voice is **retired**, not muted: the voice scan
    /// retires the component with reason 3 at once ([`SOURCE_LOSS_STOP`]:
    /// a loop source's stop-fade time is zero), and the loop owner
    /// stays ([`LoopingSoundController::cull_request`]). The culled track
    /// keeps competing at its owner's point every update ("the loop remains
    /// eligible on the next refresh"); once it ranks inside the cutoff it
    /// returns with a **new voice** and the 500 ms re-entry fade (−64 dB →
    /// 0 dB by the 501 ms endpoint;
    /// [`LoopingSoundController::restore_culled`]). Survivors keep their
    /// handles and envelopes. A loop voice that is not a track's main voice
    /// (an overlap) is kept virtual instead, silent with its phase.
    fn cull_loops(&mut self, placements: &mut Vec<(RequestId, VoiceSpatial)>, batch: &mut SoundBatch) {
        if crate::sound::sound_loops_halo3::applies(self.plan.game) {
            self.cull_loops_halo3(placements, batch);
            return;
        }
        if self.plan.game != GameId::HaloReach {
            return;
        }
        /// A competitor: a live voice (its index in `placements`) or a
        /// culled track (owner, loop slot, track) with its distance now.
        enum Member {
            Live(usize),
            Culled { owner: usize, slot: usize, track: u16, distance: f32 },
        }
        let mut groups: HashMap<String, (Arc<SoundDefinition>, Vec<Member>)> = HashMap::new();
        for (i, (id, _)) in placements.iter().enumerate() {
            let Some(r) = self.live.get(id) else { continue };
            // The loop competes, not each pitch range it plays.
            let linked = match r.kind {
                RequestKind::Loop { owner, slot } => self.owners.get(owner).and_then(|o| o.loops.get(slot)).and_then(Option::as_ref).is_some_and(|l| l.controller.is_linked_voice(*id)),
                _ => false,
            };
            if r.persistent && !r.retired && !linked && matches!(r.kind, RequestKind::Loop { .. }) {
                groups.entry(r.sound.path.to_ascii_lowercase()).or_insert_with(|| (Arc::clone(&r.sound), Vec::new())).1.push(Member::Live(i));
            }
        }
        for (owner, o) in self.owners.iter().enumerate() {
            if !o.present {
                continue;
            }
            for (slot, l) in o.loops.iter().enumerate() {
                let Some(l) = l.as_ref() else { continue };
                for (track, sound) in l.controller.culled_tracks() {
                    let kind = RequestKind::Loop { owner, slot };
                    let position = self.request_position(&kind, l.marker, None);
                    let (spatial, _) = self.place(&sound, position, &kind, l.marker, None);
                    groups.entry(sound.path.to_ascii_lowercase()).or_insert_with(|| (Arc::clone(&sound), Vec::new())).1.push(Member::Culled { owner, slot, track, distance: spatial.distance });
                }
            }
        }
        let mut keys: Vec<String> = groups.keys().cloned().collect();
        keys.sort();
        let mut retired: HashSet<RequestId> = HashSet::new();
        // Reason 3 at once ([`SOURCE_LOSS_STOP`]).
        let fade_ms = 0.0;
        for key in keys {
            let (sound, members) = &groups[&key];
            let limit = self.plan.tables.classes.class(sound.class).map_or(0, |c| usize::from(c.max_sounds_per_tag));
            let distances: Vec<f32> = members
                .iter()
                .map(|m| match m {
                    Member::Live(i) => placements[*i].1.distance,
                    Member::Culled { distance, .. } => *distance,
                })
                .collect();
            let cutoff = reach_loop_cutoff(&distances, limit);
            for m in members {
                match *m {
                    Member::Culled { owner, slot, track, distance } => {
                        if cutoff.is_none_or(|c| distance < c) {
                            self.drive_loop(owner, slot, LoopDrive::Restore(track), batch);
                        }
                    }
                    Member::Live(i) => {
                        let (id, distance) = (placements[i].0, placements[i].1.distance);
                        let culled = cutoff.is_some_and(|c| distance >= c);
                        let Some(r) = self.live.get(&id) else { continue };
                        let (role, path, was_culled) = (r.role, r.sound.path.clone(), r.culled);
                        let loop_of = match r.kind {
                            RequestKind::Loop { owner, slot } => Some((owner, slot)),
                            _ => None,
                        };
                        if culled {
                            let what = format!("{path}: {} loops over `max sounds per tag` = {limit}; at or beyond the cutoff {:.3}", members.len(), cutoff.unwrap_or(0.0));
                            let track = loop_of.and_then(|(owner, slot)| self.owners.get_mut(owner)?.loops.get_mut(slot)?.as_mut()?.controller.cull_request(id));
                            if track.is_some() {
                                // Retired: a new voice comes back with the
                                // re-entry fade when it ranks inside again.
                                batch.push(SoundOp::Cancel { request: id, fade_ms });
                                self.admission.release(id.serial);
                                self.live.remove(&id);
                                retired.insert(id);
                                self.record(Some(role), Some(id), SilenceReason::GameLimit, format!("{what}: voice retired, its loop kept (reach-competition.md)"));
                                continue;
                            }
                            // Not a track's main voice (an overlap): the voice
                            // scan retires it as it retires any component
                            // (reason 3, at once); it is kept
                            // until its `Ended` reaches its controller and
                            // is never brought back.
                            batch.push(SoundOp::Cancel { request: id, fade_ms });
                            placements[i].1.gain = 0.0;
                            if let Some(r) = self.live.get_mut(&id) {
                                if r.channel {
                                    self.admission.release(id.serial);
                                    r.channel = false;
                                }
                                r.retired = true;
                                r.culled = true;
                            }
                            self.record(Some(role), Some(id), SilenceReason::GameLimit, format!("{what}: voice retired (reach-competition.md)"));
                            continue;
                        }
                        let Some(r) = self.live.get_mut(&id) else { continue };
                        if was_culled != culled {
                            r.culled = culled;
                        }
                    }
                }
            }
        }
        if !retired.is_empty() {
            placements.retain(|(id, _)| !retired.contains(id));
        }
    }

    /// Reach's per-update owner refresh (reach-expiry.md): an ordinary
    /// attachment loop expires on the **first** missed game refresh, not
    /// after a time. The emitter walk (`reach_tag_test` `0x1401f2f80` →
    /// `0x1401fb550`) skips an owner whose object is not eligible or whose
    /// source fails the listener connectivity check, sending no stop; the
    /// loop's refresh stamp (`+131`, from sound globals `+172`, `0x1400cd270`)
    /// then differs on the next game update (`0x140271bb0`), and the loop is
    /// removed before its voice, which retires at once ([`SOURCE_LOSS_STOP`],
    /// reason 3; `0x1400c7a10` → `0x1400c7800` → `0x1400cfcd0`). A
    /// loop already fading from an explicit stop is cut too (a missed
    /// refresh at 5,060 ms retired the old voice with no replacement). The
    /// owner's next refresh recreates its loops, a new loop and voice with
    /// the 500 ms re-entry fade.
    ///
    /// Only a step that advances a tick is a game update: render-only
    /// passes kept the loop (three over 1,100 ms). The owner identity (its
    /// placement) is kept; the incarnation is new (new requests), so a late
    /// callback of the old voice cannot detach the new one. Measured on
    /// Reach only; the other titles keep their loops while skipped.
    fn refresh_owners(&mut self, input: &SoundStep<'_>, batch: &mut SoundBatch) {
        if input.step.ticks() == 0 {
            return;
        }
        self.h2_walk_stops.clear();
        // Halo CE: the record walk's activity rule on each attachment
        // record (`ce_refresh_attachment_activity`).
        if self.plan.game == GameId::HaloCe {
            let skipped = self.skipped_owners(input.skipped);
            for index in 0..self.owners.len() {
                let owner = &self.owners[index];
                if owner.present && !owner.planned.attachments.is_empty() {
                    let missed = skipped.contains(&index) || !self.ce_attachment_refreshes(owner);
                    self.ce_refresh_attachment_activity(index, missed, batch);
                }
            }
            return;
        }
        // Halo 2: the record walk's cluster and range gates
        // ([`Self::h2_attachment_refreshes`]); a missed refresh of the
        // host's own (`skipped`) was measured on Reach only.
        if self.plan.game == GameId::Halo2 {
            for index in 0..self.owners.len() {
                if self.owners[index].present {
                    self.refresh_attachment_ranges(index, batch);
                    // Effect records (type 3) take the range gate alone
                    // (`sound_combined_halo2`, sound_range_halo2 §3).
                    self.h2_refresh_effect_ranges(index, batch);
                }
            }
            // A shared loop plays on from the last record the walk
            // refreshed, and a running host record refreshes a datum an
            // earlier record's stop refresh stopped (`sound_combined_halo2`).
            self.h2_resource_shared_loops(batch);
            return;
        }
        // Halo 3 / ODST: the game sound walk's object gate (active or in a
        // listener's PVS: the host's `skipped`) and range gate; a loop no
        // refresh reached is deleted at the next sound update and comes
        // back under the loop command (crate::sound::sound_loops_halo3::
        // owner_refreshes, loop_deleted_unrefreshed).
        if crate::sound::sound_loops_halo3::applies(self.plan.game) {
            let skipped = self.skipped_owners(input.skipped);
            for index in 0..self.owners.len() {
                if self.owners[index].present {
                    self.refresh_attachment_ranges_with(index, skipped.contains(&index), batch);
                }
            }
            return;
        }
        if self.plan.game != GameId::HaloReach {
            return;
        }
        let skipped = self.skipped_owners(input.skipped);
        for index in 0..self.owners.len() {
            if !self.owners[index].present {
                continue;
            }
            let missed = skipped.contains(&index);
            if missed && !self.owners[index].lapsed {
                self.owners[index].lapsed = true;
                let how = SOURCE_LOSS_STOP;
                let slots: Vec<usize> = self.owners[index].loops.iter().enumerate().filter(|(_, l)| l.as_ref().is_some_and(|l| l.producer == ProducerKind::Attachment && l.effect.is_none())).map(|(i, _)| i).collect();
                for slot in slots {
                    // An explicit stop's fade is cut as well: force it.
                    if let Some(Some(l)) = self.owners[index].loops.get_mut(slot) {
                        l.stopping = false;
                    }
                    self.drive_loop(index, slot, LoopDrive::Stop(how), batch);
                }
                let id = self.owners[index].id;
                // What had not started yet is made with them by the return.
                self.owners[index].unstarted.clear();
                self.record_owner_once(index, format!("lapsed:{}", self.now.tick.0), None, SilenceReason::Retired, format!("owner {id} missed a game refresh: its loops expire (reach-expiry.md)"));
            } else if !missed && self.owners[index].lapsed {
                self.owners[index].lapsed = false;
                self.start_owner_loops_with(index, Some(crate::sound::looping_sound_manager::REACH_REENTRY_FADE_MS), batch);
            } else if !missed {
                self.refresh_attachment_ranges(index, batch);
            }
        }
    }

    /// Reach and Halo 2: an owner's attachments against the emitter walk's
    /// gates ([`Self::attachment_refreshes`]). One the walk stops
    /// refreshing is skipped as [`Self::refresh_owners`] skips an owner:
    /// its loop expires on the next game update and its voice retires at
    /// once ([`SOURCE_LOSS_STOP`]; Halo 2: the loop is deleted, `0x4F2830`, and
    /// its track sounds stop with reason 3). One refreshed again: a loop
    /// that was running comes back as a new loop, on Reach with the 500 ms
    /// re-entry fade (the record's state still says it was playing, so the
    /// refresh is a continue: reach-expiry.md #4), on Halo 2 as a loop
    /// created by the loop command ([`LoopingSoundController::set_continue_start`]:
    /// no `in`, the body fading in over 0.5 s); one that never started
    /// starts normally. Halo 2: a new record's state byte `+2` is 3
    /// (`0x44F8D0`), which `0x457FB0` refreshes as a start (state 0, the
    /// tracks' `in` played by `0x4F3B30`), and a record whose loop ran
    /// holds 0 or 1, refreshed as a continue (state 1, no `in`;
    /// `sound_range_halo2` §3). The byte is followed per record, update
    /// by update ([`Self::h2_walk_attachment_record`], `sound_range_halo2`
    /// §4): a record that went inactive while out of range is at 3 and
    /// returns as a start. Reach the same (traced, 360 symbols): a new
    /// record's state `+2` is 3 (`game_looping_sound_attachment_new_internal`,
    /// `0x82FD22B0`), and `update_potentially_audible_looping_sound`
    /// (`0x82FCED58`) refreshes a record at 0 or 1 as a continue (state 1)
    /// and one at 2 or 3 as a start (state 0), so a record's first refresh
    /// is a start.
    fn refresh_attachment_ranges(&mut self, index: usize, batch: &mut SoundBatch) {
        self.refresh_attachment_ranges_with(index, false, batch);
    }

    /// [`Self::refresh_attachment_ranges`]; `missed`: the walk skipped the
    /// whole owner (Halo 3 / ODST: its object neither active nor in a
    /// listener's PVS, the host's `skipped`), so no attachment of it is
    /// refreshed.
    fn refresh_attachment_ranges_with(&mut self, index: usize, missed: bool, batch: &mut SoundBatch) {
        let planned = Arc::clone(&self.owners[index].planned);
        for (at, a) in planned.attachments.iter().enumerate() {
            let ordinal = u32::from(a.ordinal);
            if self.owners[index].audition_loops.contains_key(&ordinal) {
                continue;
            }
            let Some(looping) = self.attached_loop(index, at) else { continue };
            // One that waits for the first pose has no record state yet.
            if looping.wwise || self.owners[index].unstarted.contains(&at) {
                continue;
            }
            let in_range = !missed && self.attachment_refreshes(index, a, &looping);
            // Halo 2: the walk on the record's state byte (`sound_range_halo2`
            // §4): the refresh it passed, and whether a return refreshes as a
            // continue or a start.
            let h2_walk = self.h2_walk_attachment_record(index, a, &looping);
            // Halo 2: the attachment's remastered peer record, refreshed by
            // its own definition's gate (`sound_combined_halo2`).
            self.h2_refresh_peer_range(index, a, &looping, missed, batch);
            // The record's activity: the stop refresh of a running loop
            // whose record went inactive, and its return.
            if self.refresh_attachment_activity(index, a, &looping, ActivityWalk { missed, in_range, h2_walk }, batch) {
                continue;
            }
            match (self.owners[index].out_of_range.get(&ordinal).copied(), in_range) {
                (None, false) => {
                    let how = SOURCE_LOSS_STOP;
                    // Halo 2: the remastered peer record is gated on its own
                    // definition (`sound_combined_halo2`, `0x457FB0`), so the
                    // original's range stop leaves its peer slot alone.
                    let peer_path = self.h2_split_peer_definition(&looping).map(|p| p.path.clone());
                    let slots: Vec<usize> = self.owners[index]
                        .loops
                        .iter()
                        .enumerate()
                        .filter(|(_, l)| l.as_ref().is_some_and(|l| l.producer == ProducerKind::Attachment && l.effect.is_none() && l.ordinal == ordinal && !peer_path.as_deref().is_some_and(|p| l.looping.path.eq_ignore_ascii_case(p))))
                        .map(|(i, _)| i)
                        .collect();
                    for slot in slots {
                        if let Some(Some(l)) = self.owners[index].loops.get_mut(slot) {
                            l.stopping = false;
                        }
                        // Halo 2: the deleted loop's track impulses play on
                        // untracked (`sound_combined_halo2`, `0x42D490`).
                        self.h2_detach_track_impulses(index, slot);
                        self.h2_stop_without_peer(index, slot, how, batch);
                    }
                    // A loop already taking its activity stop was not
                    // running as far as its record is concerned (Reach `+2`
                    // 2 or 3, Halo 3 / ODST `deactivating`): it returns as a
                    // start.
                    let was_running = !self.owners[index].activity_stopped.remove(&ordinal);
                    self.owners[index].out_of_range.insert(ordinal, was_running);
                    self.note_out_of_range(index, a, &looping);
                }
                (Some(was_running), true) => {
                    self.owners[index].out_of_range.remove(&ordinal);
                    // Halo 2 decides by the record's `+2` (a record that
                    // went inactive while out of range is at 3 and starts,
                    // `in` played), and a shared `combine all 3d playback`
                    // loop by the first record of the walk's pool order to
                    // create it (`sound_combined_halo2`,
                    // `h2_shared_return_continues`); Reach, Halo 3 and ODST
                    // by whether the loop was running (cleared when its
                    // record went inactive out of range,
                    // `refresh_attachment_activity`).
                    let continuing = self.h2_return_continues(index, &looping, h2_walk).unwrap_or(was_running);
                    let fade = continuing.then_some(crate::sound::looping_sound_manager::REACH_REENTRY_FADE_MS);
                    self.start_attachment(index, a, fade, batch);
                }
                _ => {}
            }
        }
    }

    /// The record walk's activity rule on owner `index`'s attachment `a`
    /// (definition `looping`), once per game update, before the range
    /// rule; `true` when it handled the attachment this update.
    ///
    /// **The stop refresh.** A running loop whose record goes inactive
    /// (its scale function inactive, as when its `turn off with` goes off:
    /// [`Self::activity_unavailable`]) while the walk still
    /// refreshes it takes its definition's stop ([`LoopStop::Normal`]:
    /// each track's `out`, or its fade-out with `fade out at stop`), not
    /// a fade to silence at scale 0:
    ///
    /// - Halo 2: `0x457FB0` → `0x4F3B30` refresh state 2, the forced-stop
    ///   time 0 for an attachment's record (`sound_range_halo2` §4, "The
    ///   stop refresh"); the record walk says when (`H2Refresh::Stop`:
    ///   inactive, refreshed last walk, and its own range test passed).
    /// - Reach: the emitter walk's same branch (`reach_tag_test`
    ///   `0x1401fb550` → `0x140273020(…, 2, …)`; reach-expiry.md: an
    ///   inactive source issued the stop and its authored fade played).
    /// - Halo 3 / ODST: `update_potentially_audible_looping_sound` (Ares
    ///   `game_sound.cpp:4296–4325`; ODST `0x1404BBE70`): inactive, audible
    ///   last frame and not already inactive → `_looping_sound_refresh_stop`
    ///   with `fadeout_time` 0 for an attachment.
    ///
    /// Repeated stop refreshes change nothing (the loop's last refresh
    /// state is already the stop) and keep the stopping loop alive until
    /// its sounds end. Halo CE has its own walk
    /// ([`Self::ce_refresh_attachment_activity`], `0x87B0C0`); the Wwise
    /// titles' inactive record posts its `out` from the loop update
    /// (`update_wwise_loops`, `sound_wwise_emitters`).
    ///
    /// **The return.** The record is no longer "running" (Halo 2 / Reach
    /// `+2` 2 or 3, Halo 3 / ODST `deactivating` or `inactive`, neither in
    /// `k_game_looping_sound_active_flags`), so when it is active and
    /// refreshed again its loop is created anew as a **start** (`in`
    /// played); Halo 2 by its record's refresh (a cinematic's force
    /// continue aside), a combined loop by the first record of the pool to
    /// create it ([`Self::h2_return_continues`]). A loop that went inactive
    /// while out of range likewise falls to "not running" on Reach, Halo 3
    /// and ODST (Reach: inactive with `0x200` clear → `+2 = 3`; Halo 3:
    /// inactive and not audible last frame → `inactive`), so its return is
    /// a start; Halo 2 follows its record byte already.
    fn refresh_attachment_activity(&mut self, index: usize, a: &PlannedAttachment, looping: &LoopingSoundDefinition, walk: ActivityWalk, batch: &mut SoundBatch) -> bool {
        let ActivityWalk { missed, in_range, h2_walk } = walk;
        use crate::sound::sound_range_halo2::H2Refresh;
        let game = self.plan.game;
        if !matches!(game, GameId::Halo2 | GameId::HaloReach | GameId::Halo3 | GameId::Halo3Odst) {
            return false;
        }
        let ordinal = u32::from(a.ordinal);
        let Some(owner) = self.owners.get(index) else { return false };
        let active = Self::activity_unavailable(owner, a.primary).is_none();
        let marked = owner.out_of_range.get(&ordinal).copied();
        // The attachment's own slots of `looping` (not its remastered
        // peer's, which its own record stops, `h2_refresh_peer_range`).
        let own = |l: &OwnerLoop| l.producer == ProducerKind::Attachment && l.effect.is_none() && l.ordinal == ordinal && l.looping.path.eq_ignore_ascii_case(&looping.path);
        let running: Vec<usize> = owner.loops.iter().enumerate().filter(|(_, l)| l.as_ref().is_some_and(|l| own(l) && l.waiting.is_none() && !l.stopping)).map(|(i, _)| i).collect();
        let live = owner.loops.iter().flatten().any(|l| own(l) && !l.stopping);
        let stop = match h2_walk {
            Some(walk) => walk.refresh == H2Refresh::Stop,
            None => !active && in_range && marked.is_none(),
        };
        if stop {
            if !running.is_empty() {
                for slot in running {
                    self.h2_stop_without_peer(index, slot, LoopStop::Normal, batch);
                }
                self.owners[index].activity_stopped.insert(ordinal);
                let role = self.role(self.owners[index].id, ProducerKind::Attachment, ordinal, 0);
                let detail = match game {
                    GameId::Halo2 => "halo2_tag_test 0x457FB0 → 0x4F3B30 refresh state 2",
                    GameId::HaloReach => "reach_tag_test 0x1401fb550 → 0x140273020 refresh state 2; reach-expiry.md",
                    _ => "Ares game_sound.cpp:4296 _looping_sound_refresh_stop; ODST 0x1404BBE70",
                };
                self.record_owner_once(
                    index,
                    format!("activity stop:{ordinal}:{}", self.now.tick.0),
                    Some(role),
                    SilenceReason::InputUnavailable,
                    format!("{}: its record went inactive (its activity function is withdrawn) while the walk refreshes it, so the loop takes the stop refresh: each track's `out` or fade-out, and it returns as a start, with `in`, when the record is active again ({detail})", looping.path),
                );
            } else if game == GameId::Halo2 && self.owners[index].loops.iter().flatten().any(|l| own(l) && l.waiting.is_none()) {
                // Halo 2: its slot already plays a stop another record's
                // stop refresh began (a shared `combine all 3d playback`
                // datum, `drive_member`). Its own stop refresh still runs
                // (`0x457FB0` → `0x4F3B30` state 2; a repeated stop changes
                // nothing on the datum) and leaves the record at `+2 = 2`:
                // it refreshes nothing as a running record until it is
                // active again, and its return is a start
                // (`sound_combined_halo2::h2_record_runs`).
                self.owners[index].activity_stopped.insert(ordinal);
            }
            return true;
        }
        // Reach / Halo 3 / ODST: inactive while out of range, its record
        // falls to "not running".
        if h2_walk.is_none() && !missed && !active && marked == Some(true) {
            self.owners[index].out_of_range.insert(ordinal, false);
        }
        // The return of a loop the stop refresh stopped.
        if self.owners[index].activity_stopped.contains(&ordinal) && active && in_range && marked.is_none() {
            self.owners[index].activity_stopped.remove(&ordinal);
            // Halo 2: a running record earlier in the walk than this one
            // refreshed the stopping shared loop first (state 1) and ran it
            // again (`sound_combined_halo2::h2_earlier_record_runs_shared_again`);
            // this record's start refresh then finds it running.
            let live = live
                || (h2_walk.is_some_and(|walk| walk.refresh == H2Refresh::Start)
                    && self.h2_earlier_record_runs_shared_again(index, ordinal, looping, batch)
                    && self.owners[index].loops.iter().flatten().any(|l| own(l) && !l.stopping));
            if live {
                // Halo 2: the record's slot is already the running host of
                // a shared `combine all 3d playback` loop (another record's
                // refresh ran the stopping datum again earlier in this walk,
                // `drive_member` / `h2_resume_stopping`). This record's
                // start refresh still finds the datum by definition
                // (`0x4F3B30`) and, under state 0 on an existing loop, plays
                // each track's `in` on it (`!refresh_state && track +32 !=
                // NONE`), as a member's start refresh does
                // (`h2_replay_shared_in`).
                if let Some(walk) = h2_walk
                    && walk.refresh == H2Refresh::Start
                {
                    let hosts: Vec<usize> = self.owners[index]
                        .loops
                        .iter()
                        .enumerate()
                        .filter(|(_, l)| l.as_ref().is_some_and(|l| own(l) && l.combined == Combined::Host && !l.stopping && l.waiting.is_none()))
                        .map(|(i, _)| i)
                        .collect();
                    for slot in hosts {
                        let role = self.role(self.owners[index].id, ProducerKind::Attachment, ordinal, 0);
                        self.record_owner_once(
                            index,
                            format!("shared host in:{ordinal}:{}:{}", looping.path.to_ascii_lowercase(), self.now.tick.0),
                            Some(role),
                            SilenceReason::GameLimit,
                            format!("{}: `combine all 3d playback`: this record returns (a start refresh) while another record already ran the shared loop again; it finds the loop running and plays each track's `in` on it again (halo2_tag_test 0x4F3B30: `!refresh_state && track +32 != NONE`)", looping.path),
                        );
                        self.drive_loop(index, slot, LoopDrive::ReplayIn, batch);
                    }
                }
                // A copy already waits (or runs): nothing more to create.
                return false;
            }
            // Halo 2: the start refresh finds the loop still stopping (the
            // stop refresh returned 0 because the loop had component
            // sounds, `+2 = 2`, so this refresh is a start). `0x4F3B30`
            // finds the loop by definition and identifier and creates
            // nothing: it walks the tracks under state 0 and writes the
            // loop's `+82 = 0`, so the stopping loop runs again
            // ([`LoopingSoundController::resume_from_stop`]). A shared
            // `combine all 3d playback` member's loop is the host's (the
            // datum is the definition's): the member runs the host's
            // stopping loop again and is a running member once more
            // ([`Self::h2_resume_stopping`]). A loop a forced stop ended is
            // not found (the datum is gone) and the record starts anew.
            if let Some(walk) = h2_walk
                && walk.refresh == H2Refresh::Start
            {
                let stopping: Vec<usize> = self.owners[index]
                    .loops
                    .iter()
                    .enumerate()
                    .filter(|(_, l)| l.as_ref().is_some_and(|l| own(l) && l.stopping && l.waiting.is_none() && (l.combined == Combined::Member || !l.controller.is_finished())))
                    .map(|(i, _)| i)
                    .collect();
                let mut resumed = false;
                for slot in stopping {
                    resumed |= self.h2_resume_stopping(index, slot, H2Refresh::Start, batch);
                }
                if resumed {
                    let role = self.role(self.owners[index].id, ProducerKind::Attachment, ordinal, 0);
                    self.record_owner_once(
                        index,
                        format!("activity resume:{ordinal}:{}", self.now.tick.0),
                        Some(role),
                        SilenceReason::InputUnavailable,
                        format!("{}: its record is active again while its loop still plays its stop: the start refresh finds the loop and runs it again (halo2_tag_test 0x4F3B30 state 0 on a stopping loop, then +82 = 0)", looping.path),
                    );
                    return true;
                }
            }
            let continuing = self.h2_return_continues(index, looping, h2_walk).unwrap_or(false);
            let fade = continuing.then_some(crate::sound::looping_sound_manager::REACH_REENTRY_FADE_MS);
            self.start_attachment(index, a, fade, batch);
            return true;
        }
        false
    }

    /// Halo CE: the record walk's activity rule on owner `index`'s
    /// attachment records, once per game update. `haloce_mcc_tag_test`
    /// `0x87A010` walks the looping-sound record pool and refreshes each
    /// record whose object (`+12`) has header flag `0x800` and lies in a
    /// cluster audible from a listener (`0x87B0C0`; both read whole for
    /// this). A record is made by `0x879C00` (`game_sound.c:271`) with
    /// state byte `+2 = 2`, flags `+3 = 0` (activity from its function,
    /// no forced fade) and its refresh stamp `+16 = NONE`. In `0x87B0C0`,
    /// `walked` is "the stamp is `NONE` or the previous update's" (the walk
    /// reached the record last update) and the activity is the record's
    /// function (`0x803500`), then:
    ///
    /// - **Active**: `0x884620` with refresh state 1 (the loop command: no
    ///   `start`, a new track sound fading in over 2.0 s) when `+2 == 0`
    ///   or the record was not walked last update, else 0 (a start, the
    ///   `start` played); `+2 = 0`.
    /// - **Inactive**, `+2 == 2`: nothing. Not walked last update: `+2 =
    ///   2`. Walked: **the stop refresh**, `0x884620` state 2 with the
    ///   forced fade `+3 & 4 ? 4.0 : 0` (0 for an attachment): with no
    ///   loop, or one with no component sounds left, it deletes the loop
    ///   and returns 1 (`+2 = 2`); otherwise, unless the loop's last state
    ///   is already 2, each track takes the definition's stop (its
    ///   playing sound faded over the track's `fade out duration` when
    ///   `fade out at stop` is set or it has no `end` and the loop is not
    ///   `not a loop`; the `end`, or `alternate end` in the alternate, as
    ///   an impulse under `fade out at stop`, else queued after the
    ///   playing sound), and returns 0 (`+2 = 1`).
    ///
    /// So a running loop whose record goes inactive while walked takes
    /// its definition's stop ([`LoopStop::Normal`], the controller's
    /// Halo CE stop), repeated stop refreshes change nothing, and its next
    /// active refresh (`+2` 1 or 2, walked) is a **start** with `start`.
    /// A record the walk skipped (`missed`, from PAS or the host) is not
    /// refreshed; its next active refresh is the loop command whatever its
    /// `+2`, and an inactive one just goes to `+2 = 2`. Its loop is
    /// deleted: `0x884620` writes the update's parity into the loop's
    /// `+2 & 1`, the full walk (`0x87A010`) has no keep-alive for a
    /// skipped record (only its short-tick path calls `0x8855E0`), and
    /// the loop update after the walk (`0x881F60`, in `sound_render`
    /// `0x8857A0` before the parity flips) deletes every loop whose parity
    /// is stale. The sound update then finds each of its sounds' loop gone
    /// (the location callback `0x886C10` fails) and deletes the sound
    /// (`0x886030`: channel stopped, no fade). So a skipped record's loop
    /// is cut ([`LoopStop::Immediate`]), stopping or not, and the record's
    /// return is the loop command when active. The walk's state
    /// per record is kept in the owner's `out_of_range` (an attachment
    /// the walk skipped on the last update; Halo CE has no range stop) and
    /// `activity_stopped` (`+2` 1 or 2 after the stop refresh).
    fn ce_refresh_attachment_activity(&mut self, index: usize, missed: bool, batch: &mut SoundBatch) {
        let planned = Arc::clone(&self.owners[index].planned);
        for (at, a) in planned.attachments.iter().enumerate() {
            let ordinal = u32::from(a.ordinal);
            if self.owners[index].audition_loops.contains_key(&ordinal) {
                continue;
            }
            let Some(looping) = self.attached_loop(index, at) else { continue };
            if looping.wwise || self.owners[index].unstarted.contains(&at) {
                continue;
            }
            if missed {
                // The stamp is not written: the next walk finds it stale.
                self.owners[index].out_of_range.entry(ordinal).or_insert(false);
                // The loop's refresh parity is not written either, so the
                // loop update deletes it this render (`0x881F60`: `+2 & 1
                // != 0x57038A4`), and the sound update cuts its sounds
                // (`0x8829A0` → `0x886030`, the channel stopped with no
                // fade). Stopping loops included.
                let cut: Vec<usize> = self.owners[index].loops.iter().enumerate().filter(|(_, l)| l.as_ref().is_some_and(|l| l.producer == ProducerKind::Attachment && l.effect.is_none() && l.ordinal == ordinal && l.looping.path.eq_ignore_ascii_case(&looping.path))).map(|(i, _)| i).collect();
                if cut.is_empty() {
                    continue;
                }
                let was_live = self.owners[index].loops.iter().flatten().any(|l| l.producer == ProducerKind::Attachment && l.effect.is_none() && l.ordinal == ordinal && l.looping.path.eq_ignore_ascii_case(&looping.path) && !l.stopping);
                for slot in cut {
                    if let Some(Some(l)) = self.owners[index].loops.get_mut(slot) {
                        l.stopping = false;
                    }
                    self.drive_loop(index, slot, LoopDrive::Stop(LoopStop::Immediate), batch);
                }
                // The record's return re-creates it: the loop command when
                // active (`+16` stale: refresh state 1), nothing while
                // inactive (`+2 = 2`), then a start.
                if was_live {
                    self.owners[index].activity_stopped.insert(ordinal);
                }
                let role = self.role(self.owners[index].id, ProducerKind::Attachment, ordinal, 0);
                self.record_owner_once(
                    index,
                    format!("unrefreshed:{ordinal}:{}", self.now.tick.0),
                    Some(role),
                    SilenceReason::Retired,
                    format!("{}: the record walk skipped its record (its object's cluster is not audible), so the loop was not refreshed and is deleted, its sounds cut with no fade; it returns as the loop command (each track's `loop` fading in over 2.0 s) when the walk refreshes the active record again (haloce_mcc_tag_test 0x87A010 → 0x881F60 → 0x8829A0 → 0x886030)", looping.path),
                );
                continue;
            }
            let walked = self.owners[index].out_of_range.remove(&ordinal).unwrap_or(true);
            let owner = &self.owners[index];
            let active = Self::activity_unavailable(owner, a.primary).is_none();
            let own = |l: &OwnerLoop| l.producer == ProducerKind::Attachment && l.effect.is_none() && l.ordinal == ordinal && l.looping.path.eq_ignore_ascii_case(&looping.path);
            let running: Vec<usize> = owner.loops.iter().enumerate().filter(|(_, l)| l.as_ref().is_some_and(|l| own(l) && l.waiting.is_none() && !l.stopping)).map(|(i, _)| i).collect();
            let live = owner.loops.iter().flatten().any(|l| own(l) && !l.stopping);
            if !active {
                if walked && !running.is_empty() {
                    for slot in running {
                        self.drive_loop(index, slot, LoopDrive::Stop(LoopStop::Normal), batch);
                    }
                    self.owners[index].activity_stopped.insert(ordinal);
                    let role = self.role(self.owners[index].id, ProducerKind::Attachment, ordinal, 0);
                    self.record_owner_once(
                        index,
                        format!("activity stop:{ordinal}:{}", self.now.tick.0),
                        Some(role),
                        SilenceReason::InputUnavailable,
                        format!("{}: its record went inactive (its activity function is withdrawn) while the walk refreshes it, so the loop takes the stop refresh: each track's `end` or fade-out, and it returns as a start, with `start`, when the record is active again (haloce_mcc_tag_test 0x87B0C0 → 0x884620 refresh state 2)", looping.path),
                    );
                }
                continue;
            }
            // The return of a loop the stop refresh stopped: a start when
            // the record was walked last update, else the loop command.
            if self.owners[index].activity_stopped.contains(&ordinal) && !live {
                self.owners[index].activity_stopped.remove(&ordinal);
                let fade = (!walked).then_some(crate::sound::looping_sound_manager::HALO1_LOOP_COMMAND_FADE_IN_MS);
                self.start_attachment(index, a, fade, batch);
            } else if live {
                // A copy already waits (or runs): nothing more to create.
                self.owners[index].activity_stopped.remove(&ordinal);
            }
        }
    }

    fn skipped_owners(&self, skipped: &[SourceOwner]) -> HashSet<usize> {
        skipped.iter().filter_map(|owner| self.find_owner(*owner)).collect()
    }

    /// Where the present `owner` is in `owners`.
    fn find_owner(&self, owner: SourceOwner) -> Option<usize> {
        self.positions.get(&owner).copied()
    }

    /// Halo 2: the markers, as they stood before this step's poses, of the
    /// owners a sound or an effect cue of the step names. The game plays a
    /// clip's frame events while the object updates: tag_test's
    /// `game_update` (0x46B680) runs `objects_update` (0x87BDD0;
    /// `object_update` 0x878550 calls the type's update, whose animation
    /// advance 0x68AF30 calls the frame event callback 0x868CF0, which reads
    /// the marker from the object's stored node matrices) before
    /// `objects_post_update` (0x87B160 → 0x870AA0 →
    /// `object_compute_node_matrices` 0x86AE50) writes the new pose. MCC
    /// Sapien keeps the order: `game_update` 0x5E9AB0 calls 0x9D9890 at
    /// 0x5E9D02, then 0x9D8C20 (→ 0x9CE560 → 0x9C8910) at 0x5E9D21; its
    /// callback 0x9C67B0 reads the marker through 0x9C5970. So a cue sounds
    /// where the marker stood before the tick advanced the clip; what it
    /// starts is tracked on the new pose afterwards. An owner not yet posed
    /// has nothing before: it takes this step's pose. These are the markers
    /// of the step's first tick; a later tick's come with the step
    /// ([`StepEvents::tick_markers`]).
    fn cue_markers_before(&self, events: &[StepEvent]) -> Vec<(usize, MarkerFrame)> {
        if self.plan.game != GameId::Halo2 {
            return Vec::new();
        }
        let mut before: Vec<(usize, MarkerFrame)> = Vec::new();
        for event in events {
            if !is_posed_cue(&event.kind) {
                continue;
            }
            let Some(index) = event.owner.and_then(|object| self.find_owner(SourceOwner::Object(object))) else { continue };
            if self.owners[index].posed && !before.iter().any(|(held, _)| *held == index) {
                before.push((index, self.owners[index].markers.clone()));
            }
        }
        before
    }

    /// Halo 2: puts in place of the owner's markers the ones `event` reads,
    /// and gives back the owner and the markers it had, to put back after
    /// the event.
    ///
    /// - A sound or an effect cue: the markers as the cue's tick began, from
    ///   `ticks` when the step brought them for that tick, else as the step
    ///   began (`kept`, [`Self::cue_markers_before`]).
    /// - The start of a run an effect cue made (`runs`, by the run and the
    ///   moment of each of its onsets at its start): the cue's markers. Sapien's callback 0x9C67B0 makes
    ///   the effect at once (type 2: 0x6FF3C0 → `effect_new` 0x6FEDE0), which
    ///   places its locations on the object's markers (0x6FBC00 →
    ///   0x9CD0F0 → 0x9C5970) and runs its first update (0x7007B0) there,
    ///   inside the object's update, before the new pose. Its later events
    ///   take the pose they find.
    fn swap_cue_markers(&mut self, event: &StepEvent, kept: &[(usize, MarkerFrame)], ticks: &[TickMarkers], runs: &[(u32, TickTime, MarkerFrame)]) -> Option<(usize, MarkerFrame)> {
        if self.plan.game != GameId::Halo2 {
            return None;
        }
        let (index, markers) = match &event.kind {
            kind if is_posed_cue(kind) => {
                let object = event.owner?;
                let index = self.find_owner(SourceOwner::Object(object))?;
                let markers = match ticks.iter().find(|at| at.owner == object && at.tick == event.at.tick) {
                    Some(at) => {
                        let mut markers = vec![None; self.owners[index].markers.len()];
                        for (position, frame) in &at.markers {
                            if let Some(marker) = markers.get_mut(usize::from(*position)) {
                                *marker = Some(*frame);
                            }
                        }
                        markers
                    }
                    None => kept.iter().find(|(held, _)| *held == index)?.1.clone(),
                };
                (index, markers)
            }
            StepEventKind::EffectStarted { instance, .. } | StepEventKind::EffectEventEntered { instance, .. } => {
                let (_, _, markers) = runs.iter().find(|(run, at, _)| run == instance && *at == event.at)?;
                (self.find_owner(SourceOwner::Object(event.owner?))?, markers.clone())
            }
            _ => return None,
        };
        if self.owners[index].markers.len() != markers.len() {
            return None;
        }
        Some((index, std::mem::replace(&mut self.owners[index].markers, markers)))
    }

    /// The owner an event happened to: its object, or the placed effect of a
    /// run that hangs on none.
    fn event_owner(&mut self, event: &StepEvent) -> Option<usize> {
        match event.owner {
            Some(object) => self.find_owner(SourceOwner::Object(object)),
            None => self.placed_run_owner(&event.kind),
        }
    }

    /// The placed effect whose run an event tells of. The event names the
    /// effect and the run, not the place, so a run is given the first place
    /// of its effect that has none and keeps it while it lives.
    fn placed_run_owner(&mut self, kind: &StepEventKind) -> Option<usize> {
        let (effect, instance, begins) = match kind {
            StepEventKind::EffectStarted { effect, instance, .. } | StepEventKind::EffectEventEntered { effect, instance, .. } => (effect, *instance, true),
            StepEventKind::EffectScaled { effect, instance, .. } | StepEventKind::EffectEventExited { effect, instance, .. } | StepEventKind::EffectEnded { effect, instance, .. } => (effect, *instance, false),
            StepEventKind::AnimationCue { .. }
            | StepEventKind::AnimationWrapped { .. }
            | StepEventKind::DeviceEdge { .. }
            | StepEventKind::DeviceMotion { .. }
            | StepEventKind::DevicePower { .. }
            | StepEventKind::DeviceDelayStarted
            | StepEventKind::FunctionCrossed { .. } => return None,
        };
        if let Some(&index) = self.placed_runs.get(&instance) {
            return Some(index);
        }
        if !begins || self.detached_effect_owner(None, instance).is_some() {
            return None;
        }
        let effect = TagName::new(effect);
        let places: Vec<usize> = self
            .positions
            .iter()
            .filter(|(owner, _)| matches!(owner, SourceOwner::PlacedEffect(_)))
            .map(|(_, &index)| index)
            .filter(|&index| self.owners[index].planned.effects.iter().any(|placed| TagName::new(&placed.path) == effect))
            .collect();
        let free = places.iter().copied().find(|index| !self.placed_runs.values().any(|taken| taken == index));
        let index = free.or_else(|| places.first().copied())?;
        self.placed_runs.insert(instance, index);
        Some(index)
    }

    /// The removed owner whose effect run `instance` plays on detached
    /// ([`WorldOwner::detached_effects`]: Halo 4 / H2AMP, and the last
    /// update of a Halo 3 / ODST / Reach run), named by an event's `owner`
    /// as [`Self::event_owner`] names a present one.
    fn detached_effect_owner(&self, owner: Option<ObjectIndex>, instance: u32) -> Option<usize> {
        self.owners.iter().position(|o| {
            !o.present
                && o.detached_effects.contains(&instance)
                && match (owner, o.planned.owner) {
                    (Some(object), SourceOwner::Object(own)) => own == object,
                    (None, SourceOwner::PlacedEffect(_)) => true,
                    (Some(_), SourceOwner::PlacedEffect(_)) | (None, SourceOwner::Object(_)) => false,
                }
        })
    }

    /// Effect run `instance` on owner `index` ended (`EffectEnded`, or the
    /// host's [`Self::forget_effect_runs`]): its state goes and its loops
    /// take the effect's stop intent.
    ///
    /// A natural end and a cancellation take the same stop path: the game
    /// sets the loop's stop intent and clears the effect's handle either
    /// way (effect-producers.md "Persistent loop ownership": H3
    /// `0x18014e044`, Reach `0x14036eff0`; H4 / H2AMP post the track's `out`
    /// event: h2amp-sequential.md #5). A detached run (its owner removed)
    /// ends here too: for Halo 3 / ODST / Reach this is the update that
    /// deleted the effect after its last events: `effect_delete_internal`'s
    /// loop stop is the same stop bit (Ares `0x18030E5F0`, ODST
    /// `0x1404B1C70`; `remove_owner` kept the loop playing until now).
    fn end_effect_run(&mut self, index: usize, instance: u32, cancelled: bool, batch: &mut SoundBatch) {
        if cancelled && instance >= SOUND_RUNS {
            self.clock.cancel(instance);
        }
        let Some(owner) = self.owners.get_mut(index) else { return };
        owner.effect_laps.retain(|(run, _, _), _| *run != instance);
        let detached = owner.detached_effects.remove(&instance);
        owner.effect_runs.remove(&instance);
        let key = EffectKey { owner: index, instance };
        self.effect_scales.remove(&key);
        self.effect_powers.remove(&key);
        self.effect_markers.remove(&key);
        self.placed_runs.remove(&instance);
        self.contact_runs.remove(&instance);
        let mine = |e: &Option<EffectSlot>| e.is_some_and(|e| e.instance == instance);
        let slots: Vec<usize> = self.owners[index].loops.iter().enumerate().filter(|(_, l)| l.as_ref().is_some_and(|l| mine(&l.effect) && !l.stopping)).map(|(i, _)| i).collect();
        for slot in slots {
            self.drive_loop(index, slot, LoopDrive::Stop(LoopStop::Normal), batch);
        }
        let wwise: Vec<usize> = self.owners[index].wwise_loops.iter().enumerate().filter(|(_, l)| l.as_ref().is_some_and(|l| mine(&l.effect) && !l.stopping)).map(|(i, _)| i).collect();
        for slot in wwise {
            self.stop_wwise_loop(index, slot, false, batch);
        }
        // The stop bit set while an event waits prevents its one-shot
        // (effect-cadence.md: at 20 and 60 Hz alike); one already
        // requested plays on. A detached run's end is no stop bit: it is
        // the deletion of an effect whose owner was deleted
        // (`effect_delete_internal`, Ares `0x18030E5F0`; H4 `0x14036F930`),
        // after its last update's events already made their one-shots,
        // which play on where the owner was (the onsets of that update
        // come before the end in the same step).
        if cancelled && !detached {
            self.cancel_unstarted(|r| r.effect == Some(key), batch);
        }
    }

    /// The host's safety for effect runs that outlived their removed owner
    /// (`WorldOwner::detached_effects`: Halo 3 / ODST / Reach
    /// [`OwnerRemoval::LastUpdate`], Halo 4 / H2AMP [`OwnerRemoval::Detach`]):
    /// such a run's loops play on until its `EffectEnded`. A host whose
    /// effects will **not** report that end (its runs were made anew or
    /// thrown away) names the runs it still answers for (`ends_later`, by
    /// the instance its events carry; the world answers for the runs it
    /// started itself); every other detached run of a removed owner ends
    /// now, cancelled, as if its `EffectEnded { cancelled: true }` had come:
    /// its loops take the ordinary stop (their `out`), its waiting one-shots
    /// are cancelled (`Self::end_effect_run`). The game rule is untouched
    /// for the normal flow. An editor policy, not a game rule: the game's
    /// effect never loses its clock.
    pub fn forget_effect_runs(&mut self, ends_later: impl Fn(u32) -> bool) -> SoundBatch {
        let clock = &self.clock;
        let ends_later = |instance: u32| if instance >= SOUND_RUNS { clock.will_end(instance) } else { ends_later(instance) };
        let mut gone: Vec<(usize, u32)> = Vec::new();
        for (index, owner) in self.owners.iter().enumerate() {
            if owner.present {
                continue;
            }
            let mut runs: Vec<u32> = owner.detached_effects.iter().copied().filter(|&instance| !ends_later(instance)).collect();
            runs.sort_unstable();
            gone.extend(runs.into_iter().map(|instance| (index, instance)));
        }
        let mut batch = self.batch();
        for (index, instance) in gone {
            let id = self.owners[index].id;
            self.record(None, None, SilenceReason::Retired, format!("owner {id} effect run {instance}: its clock will not report its end; its detached loops stop"));
            self.end_effect_run(index, instance, true, &mut batch);
        }
        self.prune_finished_loops();
        batch
    }

    fn handle_event(&mut self, event: &StepEvent, batch: &mut SoundBatch) {
        let StepEvent { owner, at, kind } = event;
        let at = *at;
        // A run's end or event exit may name an effect that outlived its
        // removed owner (`sound_wwise_emitters` module doc, "An effect
        // outliving its owner"); a present owner with the same name that
        // holds no loop of that run does not take it.
        let found = match kind {
            StepEventKind::EffectEnded { instance, .. } | StepEventKind::EffectEventExited { instance, .. } => {
                let present = self.event_owner(event);
                let holds = |i: usize| self.owners.get(i).is_some_and(|o| o.wwise_loops.iter().flatten().any(|l| l.effect.is_some_and(|e| e.instance == *instance)) || o.loops.iter().flatten().any(|l| l.effect.is_some_and(|e| e.instance == *instance)));
                match (present, self.detached_effect_owner(*owner, *instance)) {
                    (Some(p), Some(d)) if !holds(p) => Some(d),
                    (Some(p), _) => Some(p),
                    (None, d) => d,
                }
            }
            // A detached run's onsets: the update that deletes the effect
            // runs its events once more after its object is gone (H3
            // `effect_update_time` 0x180309870, ODST `0x140494160`, Reach
            // `0x14036F080`, H4 `0x140376D70`, H2AMP `0x140373F30`: the
            // object-deleted bit `0x40` set by the owner's teardown), at
            // its frozen world locations: they go to the removed owner that
            // ran it (its last transform), not `InvalidOwner`. A present
            // owner by the same name that never ran this instance does not
            // take them. A run's start is never routed so: a detached run
            // has always started.
            StepEventKind::EffectEventEntered { instance, .. } => {
                let present = self.event_owner(event);
                let ran = |i: usize| self.owners.get(i).is_some_and(|o| o.effect_runs.contains(instance));
                match (present, self.detached_effect_owner(*owner, *instance)) {
                    (Some(p), Some(d)) if !ran(p) => Some(d),
                    (Some(p), _) => Some(p),
                    (None, d) => d,
                }
            }
            _ => self.event_owner(event),
        };
        let Some(index) = found else {
            // An object without any sound of its own is no owner of the
            // plan: nothing of what happens to it is heard.
            if let Some(object) = *owner
                && self.plan.owner(SourceOwner::Object(object)).is_some()
            {
                self.record(None, None, SilenceReason::InvalidOwner, format!("event for {object:?}: {kind:?}"));
            }
            return;
        };
        match kind {
            StepEventKind::AnimationCue { graph, animation, frame, table: crate::game::world_clock::AnimationCueTable::Effect, index: cue, reverse } => {
                self.animation_effect_cue(index, graph, *animation, *frame, *cue, *reverse, at);
            }
            StepEventKind::AnimationCue { graph, animation, frame, table, index: cue, reverse } => {
                if *table != crate::game::world_clock::AnimationCueTable::Sound {
                    return;
                }
                let Some((key, sounds)) = self.cue_tables(index, graph) else { return };
                let c = match match_cue(&sounds.cues, graph, key.as_str(), *animation, *cue, *frame) {
                    CueMatch::One(c) => c,
                    CueMatch::None => return,
                    CueMatch::Ambiguous(graphs) => {
                        let role = self.role(self.owners[index].id, ProducerKind::Animation, u32::from(*animation), u32::from(*cue));
                        self.record_owner_once(
                            index,
                            format!("cue ambiguous:{key}:{animation}:{cue}:{frame}"),
                            Some(role),
                            SilenceReason::NoTrigger,
                            format!("animation cue clip {animation} row {cue} at frame {frame} names the owner's graph `{graph}`, and the graphs {graphs:?} each supply such a clip; the cue must name its supplying graph (inherited-audio.md #3)"),
                        );
                        return;
                    }
                };
                let role = self.role(self.owners[index].id, ProducerKind::Animation, u32::from(*animation), u32::from(c.ordinal));
                // Which run of the row this is: the clip's generation and lap
                // (animation-sync.md); a replaced clip's delayed one-shots of
                // the old generation are rejected (host-owners.md #9).
                let (generation, lap, replaced) = self.owners[index].cues.cross((c.graph.to_ascii_lowercase(), *animation), *frame, *cue, *reverse);
                if replaced {
                    let owner_id = self.owners[index].id;
                    self.cancel_animation_cues(owner_id, generation, batch);
                }
                let occurrence = OccurrenceId { role, generation, lap, ordinal: u32::from(c.ordinal) };
                if c.footstep {
                    // A footstep's sound comes from the ground material,
                    // which only an explicit preview choice supplies.
                    match self.settings.footstep_material.clone() {
                        None => self.record(Some(role), None, SilenceReason::InputUnavailable, "footstep: no ground material chosen".to_owned()),
                        Some(material) => {
                            // The gait: the unit's speed when the host
                            // supplies it, else the animation's name as a
                            // labelled preview override (`footstep_gait`).
                            let gait = crate::sound::sound_scene::footstep_gait(self.plan.game, &c.animation_name, self.owners[index].speed);
                            let action = gait.action;
                            if gait.preview_override {
                                self.record_owner_once(
                                    index,
                                    "footstep-gait-override".to_owned(),
                                    Some(role),
                                    SilenceReason::InputUnavailable,
                                    format!("footstep gait: the host supplies no unit speed; the animation `{}` stands in (preview override, not the game's speed rule)", c.animation_name),
                                );
                            }
                            let parts = self.footstep_for(index, &material, action);
                            // Halo CE: the foot marker must resolve; a miss makes
                            // no sound (footfalls.md #12). Later titles play at
                            // the frame a missing marker gives.
                            let marker = c.marker.as_deref().and_then(|m| self.owners[index].marker_position(m));
                            let ce_miss = self.plan.game == GameId::HaloCe && marker.is_some_and(|m| self.owners[index].marker_lost(m));
                            if parts.is_empty() {
                                self.record(Some(role), None, SilenceReason::NoTrigger, format!("no footstep sound for material {material} at action {action} (see the plan's diagnostics)"));
                            } else if ce_miss {
                                let marker = c.marker.unwrap_or_default();
                                self.record(Some(role), None, SilenceReason::MissingMarker, format!("footstep: marker `{marker}` does not resolve; Halo CE plays nothing (footfalls.md)"));
                            } else {
                                // Every slot on its own, in the selector's
                                // order (the sounds, then the effects): a
                                // failed slot does not stop the next
                                // (footfalls.md; H4 `0x14050E340`).
                                for part in parts {
                                    let slot_role = RoleId { part: u32::from(part.slot) + if part.effect { 3 } else { 0 }, ..role };
                                    let slot_occurrence = OccurrenceId { role: slot_role, ..occurrence };
                                    if part.effect {
                                        // The world runs it and it makes its
                                        // sounds ([`EffectStart`]).
                                        let effect = TagName::new(&part.tag);
                                        match self.plan.effect_sounds.get(&effect) {
                                            None => self.record(Some(slot_role), None, SilenceReason::MissingTag, format!("footstep effect `{}`: not in the plan", part.tag)),
                                            Some(sounds) if sounds.is_empty() => {}
                                            Some(_) => {
                                                // Halo 2 makes it at the
                                                // contact's point, not on
                                                // the object.
                                                let contact = (self.plan.game == GameId::Halo2).then(|| self.halo2_contact_point(index, marker));
                                                self.starting.push(EffectStart { owner: self.owners[index].planned.owner, effect, at, position: None, power: None, marker: c.marker.clone(), cue_frame: None, contact });
                                            }
                                        }
                                    } else {
                                        // Not an object impulse: H4's material
                                        // effect play `0x14050E340` (H2AMP
                                        // `0x14050ACF0`) posts each sound on the
                                        // object's emitter (`0x1402047D0`) or,
                                        // without one, through the located post
                                        // `0x14020D660` (H2AMP `0x140209300`) at
                                        // the contact point plus 0.01 along the
                                        // normal; it never calls `0x14020D230`
                                        // (no raise, no playerness query).
                                        //
                                        // Halo 2 plays it at the contact's
                                        // point too, with no object to
                                        // follow (Sapien 0x7D7620 →
                                        // 0x5B9B60 → 0x5BC650). The local
                                        // player's own unit in first person
                                        // is the exception (0x5BD0D0 →
                                        // 0x5B9950).
                                        let point = (self.plan.game == GameId::Halo2 && !self.is_first_person(index)).then(|| self.halo2_contact_point(index, marker));
                                        let source = ImpulseSource { occurrence: Some(slot_occurrence), contact: true, detached: point.is_some(), point, ..ImpulseSource::default() };
                                        let _ = self.impulse_from(index, &part.tag, marker, at, slot_role, 0.0, source, batch);
                                    }
                                }
                            }
                        }
                    }
                    return;
                }
                // The cue's permission checks (object-cues.md,
                // producers.md): Halo CE units only; later, a player's unit
                // needs `allow on player`; the view and direction flags (the
                // clip's direction as the producer crossed it; the view is
                // the owner's first-person camera only under the "First
                // person" preview override); the channel's arm bits (a
                // dual-wielded first-person weapon's side); the H4 / H2AMP
                // reference filters against the owner's model and the
                // variant it draws (the plan's; `None`: not applied).
                let cued = &self.owners[index];
                let (left_arm_sounds, right_arm_sounds) = self.arm_sounds(index);
                let context = CueContext {
                    game: self.plan.game,
                    is_unit: self.is_unit(cued),
                    player_controlled: self.is_player(index),
                    first_person: self.is_first_person(index),
                    left_arm_sounds,
                    right_arm_sounds,
                    reverse: *reverse,
                    model: cued.planned.model.as_ref().map(|m| m.path.as_str()),
                    variant: cued.planned.variant.as_deref(),
                    has_emitter: self.owner_has_emitter(index),
                };
                let context_has_emitter = context.has_emitter;
                let permitted = cue_permission(&c, &context);
                if let Err(why) = permitted {
                    self.record(Some(role), None, SilenceReason::Disabled, format!("{}: animation cue refused: {why} (object-cues.md)", c.sound));
                    return;
                }
                let sound = c.sound.clone();
                // Halo 4 / H2AMP: the cue callback (H4 `0x140E3B3A0`, H2AMP
                // `0x140E3A450`) posts through the object impulse when the
                // object has no emitter (`+604`) or the sound's `flags` has
                // `has lipsync data`, with the cue's marker and its local
                // point (the origin when the cue has no marker); otherwise
                // it is the emitter post (`game_sound::cue_post`). A
                // combiner's own root is what the callback tests, never the
                // pick's flags. An owner whose emitter was not traced and
                // whose sound has no lipsync bit is left as before.
                let combiner = c.flags.iter().any(|f| f.starts_with(crate::sound::game_sound::COMBINER_CUE_PREFIX));
                let has_lipsync_data = !combiner && self.sound_for(&sound).is_some_and(|s| s.flags.has_lipsync_data);
                let cue_post = crate::sound::game_sound::cue_post(self.plan.game, combiner, context_has_emitter, has_lipsync_data);
                let object_impulse = (cue_post == Some(crate::sound::game_sound::CuePost::ObjectImpulse))
                    .then(|| ObjectImpulse { combiner, origin_point: crate::sound::game_sound::cue_impulse_origin_point(c.marker.as_deref()), entry_world_point: false });
                let marker = c.marker.as_deref().and_then(|m| self.owners[index].marker_position(m));
                let _ = self.impulse_from(index, &sound, marker, at, role, 0.0, ImpulseSource { occurrence: Some(occurrence), object_impulse, ..ImpulseSource::default() }, batch);
            }
            StepEventKind::EffectStarted { effect, instance, .. } | StepEventKind::EffectEventEntered { effect, instance, .. } => {
                if let StepEventKind::EffectStarted { scale: Some(scale), .. } = kind
                    && scale.is_finite()
                {
                    // The run's A scale, for its event-bound loop slots.
                    self.effect_scales.insert(EffectKey { owner: index, instance: *instance }, scale.clamp(0.0, 1.0));
                }
                if let StepEventKind::EffectStarted { power: Some(power), .. } = kind
                    && power.is_finite()
                {
                    // The run's B input, for its parts that B scales.
                    self.effect_powers.insert(EffectKey { owner: index, instance: *instance }, power.clamp(0.0, 1.0));
                }
                if let StepEventKind::EffectStarted { marker: Some(marker), .. } = kind
                    && let Some(position) = self.owners[index].marker_position(marker)
                {
                    // Where the run stands (an animation effect cue's
                    // marker): its parts with no location play there.
                    self.effect_markers.insert(EffectKey { owner: index, instance: *instance }, position);
                }
                let run_marker = self.effect_markers.get(&EffectKey { owner: index, instance: *instance }).copied();
                self.owners[index].effect_runs.insert(*instance);
                // The onsets of a run detached from its removed owner (the
                // routing above): its last update's, at the owner's last
                // place. Its effect has no object then (`object_index =
                // NONE`, Ares `effect_handle_deleted_object` 0x1802FDAF0,
                // Reach 0x14036B010), so its one-shots play in world space
                // where they fire, with no object impulse.
                let detached_run = !self.owners[index].present;
                let removal = self.plan.rules.owner_removal;
                let effect = TagName::new(effect);
                let Some(list) = self.plan.effect_sounds.get(&effect).cloned() else { return };
                let started = matches!(kind, StepEventKind::EffectStarted { .. });
                let event = match kind {
                    StepEventKind::EffectEventEntered { event, .. } => Some(*event),
                    _ => None,
                };
                // A loop slot bound to no event (`u16::MAX`) is held for the
                // effect's life: it starts with the effect. `EffectStarted`
                // is the effect's creation: only its unbound loop slots start
                // then; events' sounds (and their bound loop slots) fire on
                // their own `EffectEventEntered` onsets (event 0's included).
                let fires = |s: &&crate::sound::game_sound::EffectSound| if started { s.looping && s.event == u16::MAX } else { Some(s.event) == event };
                let effect_key = EffectKey { owner: index, instance: *instance };
                for s in list.iter().filter(fires) {
                    if *instance >= SOUND_RUNS && !self.own_part_runs(index, &effect, s) {
                        continue;
                    }
                    let role = self.role(self.owners[index].id, ProducerKind::Effect, u32::from(s.event), u32::from(s.part));
                    if !s.via.is_empty() {
                        // A nested effect's sounds play only from a child the
                        // simulation creates, at that child's own onsets
                        // (effect-producers.md "Nested references": Halo 3 and
                        // ODST never create it; elsewhere use the simulator's
                        // child instance). The clock runs no children, so the
                        // root's event with the child's index is not its onset.
                        self.record_owner_once(
                            index,
                            format!("nested:{}:{}:{}", s.effect.path.to_ascii_lowercase(), s.event, s.part),
                            Some(role),
                            SilenceReason::NoTrigger,
                            format!("{}: a nested effect ({}) part; no simulated child instance makes it (effect-producers.md)", s.sound.path, s.via.iter().map(|above| above.path.as_str()).collect::<Vec<_>>().join(" > ")),
                        );
                        continue;
                    }
                    // A Halo 2 foot contact's effect: a part at one of the
                    // point's locations plays at the point; a part at any
                    // other, or at none, has nowhere to play (0x6FDB10
                    // passes over it).
                    let contact = self.contact_runs.get(instance).copied();
                    if contact.is_some() && !s.location.as_deref().is_some_and(|l| HALO2_POINT_LOCATIONS.iter().any(|name| name.eq_ignore_ascii_case(l))) {
                        self.record_owner_once(
                            index,
                            format!("contact location:{effect}:{}:{}", s.event, s.part),
                            Some(role),
                            SilenceReason::MissingMarker,
                            format!("{}: a footstep's effect has no location `{}` (Sapien 0x6FAF10, 0x6FBC00)", s.sound.path, s.location.as_deref().unwrap_or("")),
                        );
                        continue;
                    }
                    // Where the part's location stands, else the run.
                    // (A looping part of a contact's effect still follows the
                    // foot's marker: what the game does with one was not read.)
                    let location = if contact.is_some() { run_marker } else { s.location.as_deref().and_then(|l| self.owners[index].marker_position(l)).or(run_marker) };
                    if s.looping {
                        if detached_run && removal != OwnerRemoval::Detach {
                            // H3 / ODST / Reach: the update that runs these
                            // onsets deletes the effect after them and stops
                            // its looping sounds then (Ares
                            // `effect_delete_internal` 0x180307650, ODST
                            // `0x14048ECE0`, Reach `0x1403698E0` →
                            // `0x14036EFF0`): a loop it would start there
                            // never sounds.
                            continue;
                        }
                        // Halo 4 / H2AMP: a loop started in the detached
                        // update plays on the removed owner until the run's
                        // end, as the run's other loops (`0x14036F6B0` does
                        // not stop them; `remove_owner`).
                        // One loop per effect run and slot: a repeated onset
                        // of its event (a looping effect's next cycle) does not
                        // start another copy (effect-cadence.md "Loop
                        // eligibility"; effect-producers.md "Persistent loop
                        // ownership").
                        let slot = EffectSlot { instance: *instance, slot: s.part, event: s.event };
                        if self.effect_loop_live(index, slot) {
                            continue;
                        }
                        self.start_effect_loop(index, slot, &s.sound.path, location, batch);
                    } else {
                        // The onset already carries the event's rolled delay
                        // (`EffectTimes::begins_at` = the previous event's end
                        // + this event's delay): a part starts at its event's
                        // duration entry, once (effect-cadence.md "One-shot
                        // starts", effect-producers.md "Delay and
                        // cancellation"; `delay_s` is that same event's
                        // `delay bounds`, never added again).
                        // Its occurrence: the run, and the event part's
                        // cycle within it (a looping effect's next pass).
                        let lap = {
                            let laps = self.owners[index].effect_laps.entry((*instance, s.event, s.part)).or_insert(0);
                            let lap = *laps;
                            *laps = laps.wrapping_add(1);
                            lap
                        };
                        let occurrence = OccurrenceId { role, generation: *instance, lap, ordinal: u32::from(s.event) };
                        // The part's request scale: the run's A and/or B
                        // where its `A/B scales values` take `type-specific
                        // scale` (Ares `effect_update`'s `type_scale`, from
                        // a default of 1; an input not given is 1, as
                        // `effect_new_from_object`'s defaults), else none.
                        let scale = (s.type_scales[0] || s.type_scales[1]).then(|| {
                            let a = if s.type_scales[0] { self.effect_scales.get(&effect_key).copied().unwrap_or(1.0) } else { 1.0 };
                            let b = if s.type_scales[1] { self.effect_powers.get(&effect_key).copied().unwrap_or(1.0) } else { 1.0 };
                            a * b
                        });
                        let object_impulse = if detached_run { None } else { self.effect_part_object_impulse(index, s.world_space) };
                        let source = ImpulseSource { effect: Some(effect_key), occurrence: Some(occurrence), detached: s.world_space || detached_run || contact.is_some(), scale, object_impulse, contact: false, point: contact };
                        let _ = self.impulse_from(index, &s.sound.path, location, at, role, 0.0, source, batch);
                    }
                }
            }
            StepEventKind::EffectEnded { cancelled, instance, .. } => {
                self.end_effect_run(index, *instance, *cancelled, batch);
            }
            StepEventKind::EffectEventExited { instance, event, .. } => {
                // An event-bound loop slot lives while its event does: the
                // event's exit stops it as the effect's end does (normal
                // stop: the loop's `out`; H4 / H2AMP post the `out` event).
                // Slots held for the effect's life (`u16::MAX`) wait for
                // `EffectEnded` (effect-producers.md, "Persistent loop
                // ownership"; effect-cadence.md "Loop eligibility").
                let bound = |e: &Option<EffectSlot>| e.is_some_and(|e| e.instance == *instance && e.event == *event && e.event != u16::MAX);
                let slots: Vec<usize> = self.owners[index].loops.iter().enumerate().filter(|(_, l)| l.as_ref().is_some_and(|l| bound(&l.effect) && !l.stopping)).map(|(i, _)| i).collect();
                for slot in slots {
                    self.drive_loop(index, slot, LoopDrive::Stop(LoopStop::Normal), batch);
                }
                let wwise: Vec<usize> = self.owners[index].wwise_loops.iter().enumerate().filter(|(_, l)| l.as_ref().is_some_and(|l| bound(&l.effect) && !l.stopping)).map(|(i, _)| i).collect();
                for slot in wwise {
                    self.stop_wwise_loop(index, slot, false, batch);
                }
            }
            StepEventKind::DeviceEdge { position, direction, .. } => {
                // The inferred form (a host without a device simulation): at
                // an end, arriving plays `open`/`close`; elsewhere leaving
                // rest plays `opening`/`closing`. A host that knows the
                // motion sends `DeviceMotion`, which tells a mid-travel
                // arrival from a start (device-edges.md #2).
                let edge = match (*direction > 0, *position) {
                    (true, p) if p >= 1.0 => DeviceMotionEdge::ArrivedOpen,
                    (false, p) if p <= 0.0 => DeviceMotionEdge::ArrivedClosed,
                    (true, _) => DeviceMotionEdge::OpeningStarted,
                    (false, _) => DeviceMotionEdge::ClosingStarted,
                };
                self.device_motion(index, edge, at, batch);
            }
            StepEventKind::DeviceMotion { edge, .. } => {
                self.device_motion(index, *edge, at, batch);
            }
            StepEventKind::DevicePower { power } => {
                self.device_power(index, *power, at, batch);
            }
            StepEventKind::DeviceDelayStarted => {
                // The delay cue, once per waiting request (device-edges.md
                // #3: the first waiting tick only; #4: Reach's
                // `m45_hall_door_small*` put the opening recording here, so
                // it plays at the delay's start and never again at the
                // motion's). A `delay effect` naming an effect is the
                // simulation's to run.
                let Some(device) = self.owners[index].planned.sounds.device.clone() else { return };
                let role = self.role(self.owners[index].id, ProducerKind::Device, 4, 0);
                if let Some(sound) = &device.delay {
                    self.device_impulse(index, sound, at, role, batch);
                }
            }
            StepEventKind::AnimationWrapped { graph, animation } => {
                // A host's explicit wrap: the clip's next lap. A wrap that
                // names the owner's graph is the playing clip's, whichever
                // graph supplies it.
                let own = self.owners[index].planned.sounds.animation_graph.as_ref().map(|g| TagName::new(&g.path));
                let named = TagName::new(graph);
                let track = &mut self.owners[index].cues;
                let clip = match &track.clip {
                    Some((supplier, clip)) if clip == animation && own.as_ref() == Some(&named) => (supplier.clone(), *clip),
                    _ => (named.as_str().to_owned(), *animation),
                };
                track.wrap(clip);
            }
            StepEventKind::EffectScaled { instance, scale, .. } => {
                // The run's A moved (its attachment's primary scale
                // function): its event-bound loop slots follow it, as the
                // game reads `effect->scale_a` each update (Ares
                // `effect_update_attached_sound`); unbound slots stay at 1.
                if !scale.is_finite() {
                    return;
                }
                let scale = scale.clamp(0.0, 1.0);
                self.effect_scales.insert(EffectKey { owner: index, instance: *instance }, scale);
                for l in self.owners[index].loops.iter_mut().flatten() {
                    if let Some(slot) = l.effect
                        && slot.instance == *instance
                        && slot.event != u16::MAX
                    {
                        l.fixed_scale = Some(scale);
                    }
                }
            }
            StepEventKind::FunctionCrossed { .. } => {}
        }
    }

    /// The cue tables of owner `index`: its own graph's, and that graph's
    /// name. An owner whose graph has none takes those of the graph the
    /// event names.
    fn cue_tables(&self, index: usize, graph: &str) -> Option<(TagName, Arc<crate::sound::game_sound::AnimationSounds>)> {
        let named = TagName::new(graph);
        let own = self.owners.get(index)?.planned.sounds.animation_graph.as_ref().map_or_else(|| named.clone(), |g| TagName::new(&g.path));
        let sounds = self.plan.animation_sounds.get(&own).or_else(|| self.plan.animation_sounds.get(&named)).cloned()?;
        Some((own, sounds))
    }

    /// Whether a sound part of an effect the world started itself runs where
    /// its owner stands: in air or in water, in the wet or the dry, and as
    /// seen from outside. (The effects the preview's simulation runs were
    /// judged there and report only what runs.)
    fn own_part_runs(&self, index: usize, effect: &TagName, s: &crate::sound::game_sound::EffectSound) -> bool {
        // A loop slot is no part of an event: it has no conditions.
        if s.looping {
            return true;
        }
        let Some(definition) = self.plan.effects.get(effect) else { return true };
        let Some(part) = definition.events.get(usize::from(s.event)).and_then(|e| e.parts.iter().find(|p| p.index == s.part && matches!(p.kind, EffectPartKind::Sound(_)))) else { return true };
        let at = self.owners.get(index).map_or([0.0; 3], |o| origin_of(&o.transform));
        let medium = if self.plan.water.as_deref().is_some_and(|w| w.underwater(at).is_some()) { Medium::Water } else { Medium::Air };
        part.conditions.runs(&PartRun { medium, first_person: false, wet: self.raining })
    }

    /// Starts the effects asked for ([`EffectStart`]) and puts their events
    /// in the rest of this step into `queue`, in time order: after those
    /// already at the same time, and never before the event that asked. The
    /// undelayed sound of an effect cue so starts at the cue's own tick (the
    /// game makes the effect from the animation callback in the update that
    /// crosses the cue, animation-sync.md).
    fn start_asked_effects(&mut self, step: &Step, queue: &mut VecDeque<Cow<'_, StepEvent>>, cue_frames: &mut Vec<(u32, TickTime, MarkerFrame)>) {
        let plan = Arc::clone(&self.plan);
        for start in std::mem::take(&mut self.starting) {
            let EffectStart { owner, effect, at, position, power, marker, cue_frame, contact } = start;
            let Some(definition) = plan.effects.get(&effect) else {
                self.record(None, None, SilenceReason::MissingTag, format!("effect {effect}: not in the plan"));
                continue;
            };
            let object = match owner {
                SourceOwner::Object(object) => Some(object),
                SourceOwner::PlacedEffect(_) => None,
            };
            let starts = self.starts.entry((owner, effect)).or_default();
            let seed = effect_seed(plan.game, 0, object, 0, 0, *starts);
            *starts = starts.wrapping_add(1);
            let at = if at < self.now { self.now } else { at };
            let mut events = StepEvents::default();
            let times = EffectTimes::of(definition, seed);
            let run = self.clock.start(owner, definition, &times, at, EffectInputs { scale: position, power, marker }, step, &mut events);
            events.sort();
            // Only a run that reported its start reports its end, which
            // forgets it.
            if let Some(point) = contact.filter(|_| !events.events.is_empty()) {
                self.contact_runs.insert(run, point);
            }
            // Halo 2: the run's onsets at its start read the cue's markers:
            // its creation, and each event that begins with the run, which
            // the first update (0x7007B0, inside the cue's callback) enters.
            // An onset is reported half a tick into its begin
            // (`ONSET_LEAD`), so each is known by its own time, not the
            // cue's. An event that begins later finds the pose of its tick.
            if let Some(frame) = cue_frame {
                for event in &events.events {
                    let run = match &event.kind {
                        StepEventKind::EffectStarted { instance, .. } => Some(*instance),
                        StepEventKind::EffectEventEntered { instance, event: index, .. } if times.begins_at(usize::from(*index)) == Some(0.0) => Some(*instance),
                        _ => None,
                    };
                    if let Some(run) = run {
                        let onset = if event.at < at { at } else { event.at };
                        cue_frames.push((run, onset, frame.clone()));
                    }
                }
            }
            for mut event in events.events {
                if event.at < at {
                    event.at = at;
                }
                let place = queue.iter().position(|q| q.at > event.at).unwrap_or(queue.len());
                queue.insert(place, Cow::Owned(event));
            }
        }
    }

    /// An animation's effect cue (`AnimationCueTable::Effect`, its `effect
    /// events`): matched as a sound cue is (the supplying graph,
    /// [`match_cue`] over `AnimationSounds::effect_cues`), refused by the
    /// same permission checks ([`cue_permission`]), else run once at the
    /// cue's marker ([`EffectStart`]; Halo 2 at none, by the effect's own
    /// locations); the effect's sound parts then play through the effect
    /// path (`EffectEventEntered`) at that marker. An
    /// effect the plan read with no sound is passed over; one it could not
    /// read is recorded `MissingTag` once.
    #[allow(clippy::too_many_arguments)]
    fn animation_effect_cue(&mut self, index: usize, graph: &str, animation: u16, frame: u16, ordinal: u16, reverse: bool, at: TickTime) {
        let Some((key, sounds)) = self.cue_tables(index, graph) else { return };
        let role = self.role(self.owners[index].id, ProducerKind::Animation, u32::from(animation), 0x1_0000 | u32::from(ordinal));
        let c = match match_cue(&sounds.effect_cues, graph, key.as_str(), animation, ordinal, frame) {
            CueMatch::One(c) => c,
            CueMatch::None => return,
            CueMatch::Ambiguous(graphs) => {
                self.record_owner_once(
                    index,
                    format!("effect cue ambiguous:{key}:{animation}:{ordinal}:{frame}"),
                    Some(role),
                    SilenceReason::NoTrigger,
                    format!("animation effect cue clip {animation} row {ordinal} at frame {frame} names the owner's graph `{graph}`, and the graphs {graphs:?} each supply such a row (inherited-audio.md #3)"),
                );
                return;
            }
        };
        let cued = &self.owners[index];
        let (left_arm_sounds, right_arm_sounds) = self.arm_sounds(index);
        let context = CueContext {
            game: self.plan.game,
            is_unit: self.is_unit(cued),
            player_controlled: self.is_player(index),
            first_person: self.is_first_person(index),
            left_arm_sounds,
            right_arm_sounds,
            reverse,
            model: cued.planned.model.as_ref().map(|m| m.path.as_str()),
            variant: cued.planned.variant.as_deref(),
            has_emitter: self.owner_has_emitter(index),
        };
        if let Err(why) = cue_permission(&c, &context) {
            self.record(Some(role), None, SilenceReason::Disabled, format!("{}: animation effect cue refused: {why} (object-cues.md)", c.sound));
            return;
        }
        let effect = TagName::new(c.sound.trim());
        match self.plan.effect_sounds.get(&effect) {
            None => self.record_owner_once(index, format!("animation effect:{effect}"), Some(role), SilenceReason::MissingTag, format!("animation effect `{effect}`: not in the plan")),
            Some(list) if list.is_empty() => {}
            Some(_) => {
                // Halo 2: the markers are those the cue read (swapped in
                // while it is handled).
                let halo2 = self.plan.game == GameId::Halo2;
                let cue_frame = halo2.then(|| self.owners[index].markers.clone());
                // Halo 2 places the effect by its own locations, not at the
                // cue's marker: the callback (0x9C67B0 type 2) hands 0x6FF3C0
                // the effect and the object alone, whose creation data holds
                // `gravity` and `up` at the object's origin (0x9CD400); every
                // other location is the object's marker of its name (0x6FBC00
                // → 0x9CD0F0). A part with no location so has no run marker.
                let marker = if halo2 { None } else { c.marker.filter(|m| !m.is_empty()) };
                self.starting.push(EffectStart { owner: self.owners[index].planned.owner, effect, at, position: None, power: None, marker, cue_frame, contact: None });
            }
        }
    }

    /// The point of a Halo 2 foot contact on owner `index`: the foot
    /// marker's, or the object's origin when the model has no such marker
    /// (Sapien 0xA0E9D4 → 0x9CD0F0, else 0xA0E9F8 → 0x9CD400), for a biped
    /// connected to physics (0xA0EA09) as one that stands on the ground is.
    /// The game also lifts it 0.01 along the ground's normal (0x7D76AE); the
    /// preview has a ground material and no ground, so no normal.
    fn halo2_contact_point(&self, index: usize, marker: Option<u16>) -> [f32; 3] {
        let owner = &self.owners[index];
        Self::owner_point(owner, marker.filter(|&position| !owner.marker_lost(position)))
    }

    /// The footstep sound of `material` for owner `index`: the owner's own
    /// table first (`SoundPlan::owner_footsteps`: Halo CE's biped
    /// `footsteps`, Halo 2 on its `material effects` with the parent walk;
    /// footfalls.md #6/#7: each biped's own table). Halo CE and Halo 2
    /// have no global answer, so an owner without its own row plays nothing
    /// (Halo 2: [`crate::sound::game_sound::footstep_parts`], the foot
    /// contact `0x8B22F0` searches the biped's table alone); later titles
    /// fall back to the plan's material sound (the global material's own
    /// `material effects`).
    ///
    /// `action` is the gait's `material effects` action; a gait with no row
    /// plays nothing (the game does not fall back to walk).
    fn footstep_for(&self, index: usize, material: &str, action: usize) -> Vec<FootstepPart> {
        let material = material.to_ascii_lowercase();
        // ODST in the rain: the material's wet substitute when the plan has
        // it (footfalls.md: flag `0x8` selects 247 for concrete 104; flag
        // clear or override unavailable, 104 stays).
        let material = match self.plan.rain_materials.get(&material) {
            Some(wet) if self.raining => wet.clone(),
            _ => material,
        };
        let own = self.owners.get(index).and_then(|o| o.planned.definition.as_ref()).and_then(|d| self.plan.owner_footsteps.get(&(TagName::new(&d.path), material.clone(), action)));
        match own {
            Some(parts) => parts.clone(),
            None if matches!(self.plan.game, GameId::HaloCe | GameId::Halo2) => Vec::new(),
            None => self.plan.footsteps.get(&(material, action)).cloned().unwrap_or_default(),
        }
    }

    /// A device motion edge (device-edges.md #1/#2, producer-state.md #6):
    /// a start plays `open (up)` / `close (down)` (a reversal is the new
    /// direction's start, with no completion), an arrival plays `opened` /
    /// `closed` wherever the device stopped. The sound plays on the owner,
    /// node NONE, gain 1 (device-edges.md #7). Roles: closing 0, opening 1,
    /// arrived open 5, arrived closed 6. `None` for an owner that is no
    /// device.
    fn device_motion(&mut self, index: usize, edge: DeviceMotionEdge, at: TickTime, batch: &mut SoundBatch) -> Option<RoleId> {
        let owner = self.owners.get(index)?;
        let device = owner.planned.sounds.device.clone()?;
        let (sound, ordinal) = match edge {
            DeviceMotionEdge::OpeningStarted => (&device.opening, 1),
            DeviceMotionEdge::ClosingStarted => (&device.closing, 0),
            DeviceMotionEdge::ArrivedOpen => (&device.open, 5),
            DeviceMotionEdge::ArrivedClosed => (&device.close, 6),
        };
        let role = self.role(owner.id, ProducerKind::Device, ordinal, 0);
        if let Some(sound) = sound {
            self.device_impulse(index, sound, at, role, batch);
        }
        Some(role)
    }

    /// A device's requested power is `power` now (device-edges.md, audit
    /// group 0 device #9): repower fires on any rise, clamped to 1; a fall to
    /// zero depowers; nothing else requests ([`device_power_edge`]). The
    /// name of the cue it fired, and its role.
    fn device_power(&mut self, index: usize, power: f32, at: TickTime, batch: &mut SoundBatch) -> Option<(&'static str, RoleId)> {
        let owner = self.owners.get_mut(index)?;
        let device = owner.planned.sounds.device.clone()?;
        let power = if power.is_finite() { power.clamp(0.0, 1.0) } else { 0.0 };
        let previous = owner.device_power.replace(power).unwrap_or(0.0);
        let id = owner.id;
        let (sound, edge, ordinal) = match device_power_edge(previous, power)? {
            DevicePowerEdge::Repowered => (&device.activated, "activated", 3),
            DevicePowerEdge::Depowered => (&device.deactivated, "deactivated", 2),
        };
        let role = self.role(id, ProducerKind::Device, ordinal, 0);
        if let Some(sound) = sound {
            self.device_impulse(index, sound, at, role, batch);
        }
        Some((edge, role))
    }

    /// Asks for the effects a device's cue names (`DeviceSounds::effects`
    /// entries called `edge`), for an audition: the simulation runs those of
    /// the edges it reports. Each takes the device's current position as A
    /// and its power as B (device-edges.md #6, "H4 and H2AMP"). One the plan
    /// could not read is recorded `MissingTag` (audit group 0 device #10: a
    /// missing effect apart from a missing sound), and one that makes no
    /// sound is passed over.
    fn start_device_effects(&mut self, index: usize, edge: &str, role: RoleId) {
        let Some(owner) = self.owners.get(index) else { return };
        let Some(device) = owner.planned.sounds.device.clone() else { return };
        let (id, position, power) = (owner.planned.owner, owner.device_position, owner.device_power);
        for (_, effect) in device.effects.iter().filter(|(name, effect)| name.eq_ignore_ascii_case(edge) && !effect.trim().is_empty()) {
            let effect = TagName::new(effect.trim());
            match self.plan.effect_sounds.get(&effect) {
                None => self.record_owner_once(index, format!("device effect:{effect}"), Some(role), SilenceReason::MissingTag, format!("device `{edge}` effect `{effect}`: not in the plan (device-edges.md)")),
                Some(sounds) if sounds.is_empty() => {}
                Some(_) => self.starting.push(EffectStart { owner: id, effect, at: self.now, position, power, marker: None, cue_frame: None, contact: None }),
            }
        }
    }

    /// Whether an effect run's loop slot already has a loop that is not
    /// stopping on this owner (classic or Wwise).
    fn effect_loop_live(&self, index: usize, slot: EffectSlot) -> bool {
        let Some(owner) = self.owners.get(index) else { return false };
        owner.loops.iter().flatten().any(|l| l.effect == Some(slot) && !l.stopping) || owner.wwise_loops.iter().flatten().any(|l| l.effect == Some(slot) && !l.stopping)
    }

    /// Start an effect run's looping sound slot on an owner.
    fn start_effect_loop(&mut self, index: usize, effect: EffectSlot, path: &str, marker: Option<u16>, batch: &mut SoundBatch) {
        let part = effect.slot;
        let Some(looping) = self.looping_for(path) else {
            let role = self.role(self.owners[index].id, ProducerKind::Effect, u32::from(part), 0);
            self.record_owner_once(index, format!("missing:{role:?}:{}", path.to_ascii_lowercase()), Some(role), SilenceReason::MissingTag, format!("sound_looping {path}"));
            return;
        };
        if looping.wwise {
            self.start_wwise_loop(index, &looping, u32::from(part), ProducerKind::Effect, marker, Some(effect), batch);
            return;
        }
        let owner = &self.owners[index];
        let seed = SoundRandom::seeded(&[u64::from(owner.id.slot), u64::from(owner.id.generation), 0xeffe_0000 | u64::from(part), u64::from(effect.instance), self.now.tick.0]).0;
        let controller = LoopingSoundController::new(self.h2_controller_definition(&looping), seed);
        let slot = self.owners[index].add_loop(OwnerLoop {
            ordinal: u32::from(part),
            producer: ProducerKind::Effect,
            looping,
            controller,
            marker,
            primary: None,
            secondary: None,
            effect: Some(effect),
            fixed_scale: Some(if effect.event == u16::MAX { 1.0 } else { self.effect_scales.get(&EffectKey { owner: index, instance: effect.instance }).copied().unwrap_or(1.0) }),
            stopping: false,
            waiting: None,
            combined: Combined::No,
        });
        // Halo 2: the effect's record takes its pool index now (`0x518970`
        // → `0x44F760` → `datum_new`; sound_combined_halo2).
        self.h2_allocate_effect_record_slot(index, slot);
        self.drive_loop(index, slot, LoopDrive::Start, batch);
    }

    /// Choose and start a device's sound on its owner: marker `NONE`, gain
    /// 0 dB (device-edges.md #7). Halo 4 / H2AMP post every device sound
    /// (`open (up)`, `close (down)`, `opened`, `closed`, `depowered`,
    /// `repowered`, `delay effect`, the control's `on` / `off` / `deny`)
    /// through the device sound helper (H4 `0x140F2BE40`, H2AMP
    /// `0x140F2B350`), which hands a `snd!` to the object impulse (H4
    /// `0x14020D230`, H2AMP `0x140208ED0`) with marker `NONE`, the point
    /// `(0, 0, 0)` and the forward `(1, 0, 0)` (H4 `off_1421E5978` /
    /// `off_1421E5998`, H2AMP `off_1421E69E8` / `off_1421E6A08`), whatever
    /// the device's emitter: so it is an [`ObjectImpulse`] at the origin
    /// point ([`device_object_impulse`]). Callers traced in H4: the machine
    /// update `0x140F2AAB0` (`delay effect` at `0x140F2AF59`; `opened`,
    /// `closed`, `open (up)`, `close (down)` at `0x140F2AFF9` –
    /// `0x140F2B03F`), the power edge `0x140F2C790` (`depowered` /
    /// `repowered`), the control `0x140F2FB70` / `0x140F2FFF0` (`on`,
    /// `off`, `deny`); the device definition offsets `+0x1F4` … `+0x258`
    /// and the control's `+0x2D8` … `+0x2F8` read from the `halo4_mcc`
    /// definitions, each tag reference's index at `+12`.
    fn device_impulse(&mut self, index: usize, path: &str, at: TickTime, role: RoleId, batch: &mut SoundBatch) {
        let object_impulse = device_object_impulse(self.plan.rules);
        let _ = self.impulse_from(index, path, None, at, role, 0.0, ImpulseSource { object_impulse, ..ImpulseSource::default() }, batch);
    }

    /// Choose and start one impulse on an owner with where it came from ([`ImpulseSource`]): the
    /// effect run that made it, its occurrence, and whether it plays
    /// detached in world space. The request it started (or posted), if any.
    ///
    /// The travel delay (classic.md §4) is skipped for a sound flagged
    /// `instant sound propagation` (audit group 0 classic #25).
    #[allow(clippy::too_many_arguments)]
    fn impulse_from(&mut self, index: usize, path: &str, marker: Option<u16>, at: TickTime, role: RoleId, gain_db: f32, source: ImpulseSource, batch: &mut SoundBatch) -> Option<RequestId> {
        let ImpulseSource { effect, occurrence, detached, scale, object_impulse, contact, point } = source;
        let Some(sound) = self.sound_for(path) else {
            // Once per owner, role and dependency (audit group 0
            // effect-producers #13: a looping effect would re-record it every
            // cycle); a reconcile with new definitions makes a new owner set.
            self.record_owner_once(index, format!("missing:{role:?}:{}", path.to_ascii_lowercase()), Some(role), SilenceReason::MissingTag, format!("sound {path}"));
            return None;
        };
        // The game calls the tracker once before it makes the sound, and
        // makes none when it fails (`impulse_tracker`).
        if !detached
            && !contact
            && let Some(tracker) = impulse_tracker(self.plan.game)
            && self.owners.get(index).is_some_and(|o| self.root_location(o) == Some(None))
        {
            self.record(Some(role), None, SilenceReason::GameLimit, format!("{path}: its object's root is in no cluster, so its tracker fails and it never starts ({tracker})"));
            return None;
        }
        // Legacy mode refuses a remastered-only sound, except the one
        // `0x4D1A50` names (`halo2_tag_test` `0x450F10`; the plan's
        // `SoundTables::halo2_legacy_exempt`).
        let plan = Arc::clone(&self.plan);
        let exempt = || plan.tables.halo2_legacy_exempt.as_ref().is_some_and(|e| TagName::new(&e.path) == TagName::new(&sound.path));
        if plan.game == GameId::Halo2 && !self.settings.h2_remastered && sound.flags.remastered_only && !exempt() {
            self.record(Some(role), None, SilenceReason::Disabled, format!("{path}: remastered only (legacy audio selected)"));
            return None;
        }
        if sound.pitch_ranges.is_empty() && sound.events != SoundEvents::default() {
            if self.is_wwise() {
                // Queued impulses (including world-space effect parts) take
                // the external branch before the ordinary cooldown post.
                // A direct emitter post uses the ordinary path even with the
                // external flag set (H4 `0x1402089B6`, H2AMP `0x1402045F6`).
                let queued_impulse = object_impulse.is_some() || detached;
                if !(queued_impulse && sound.events.external_source) && !self.event_cooldown_post(&sound, at) {
                    self.record(Some(role), None, SilenceReason::GameLimit, format!("{path}: within its don't play time ({} s) of its last post", sound.events.dont_play_time_s));
                    return None;
                }
                let posted = if queued_impulse {
                    let placement = object_impulse.map(|producer| self.object_impulse_placement(index, &sound, producer, role)).unwrap_or_default();
                    self.post_impulse(index, &sound, marker, at, role, occurrence, placement, detached, batch)
                } else {
                    self.post_sound(index, &sound, marker, at, role, occurrence, false, None, batch)
                };
                if let Some(request) = posted
                    && let Some(live) = self.live.get_mut(&request)
                {
                    live.effect = effect;
                }
                return posted;
            } else {
                self.record(Some(role), None, SilenceReason::UnsupportedVersion, format!("{path}: a Wwise event (wwise-execution.md)"));
            }
            return None;
        }
        let game = plan.game;
        // The selector's skip inversion input (`SelectionRequest::
        // invert_skip`, Reach `0x1402644C0`'s last argument, CE
        // `0x54BC50(0x10)`) stays off: no researched producer sets it
        // (classic.md names it an optional input; the audit tables list no
        // caller), and neither does any for the distance inversion flags
        // (spatial.md: the source flag `0x80` / mask `0x200` is read from
        // the request, whose producers were not traced).
        // Reach's promotion runs after the skip gate on the sound manager
        // clock (ms), per definition (`0x1400CB8D0` → `0x1400CAA40`).
        let promotion_ms = self.ms(at).round() as i64;
        let piece = {
            let owner = &mut self.owners[index];
            let mut random = if plan.rules.shared_random { self.world_random } else { owner.random };
            let history = owner.histories.entry(path.to_ascii_lowercase()).or_default();
            let request = ImpulseRequest { sound: Arc::clone(&sound), at, pitch_cents: 0.0, scale, gain_db };
            let promotion = (game == GameId::HaloReach && !sound.promotion_rules.is_empty()).then(|| (self.promotions.entry(sound.path.to_ascii_lowercase()).or_default(), promotion_ms));
            // Halo 2: the played mask is the definition's, shared with every
            // other emitter; the previous choice stays this owner's
            // (h2-shared.md).
            let piece = if plan.rules.shared_random {
                self.shared.with_shared(&sound.path, history, |h| impulse_piece(&request, game, h, &mut random, &plan.tables).map(|p| (p, -1)))
            } else {
                impulse_piece_promoted(&request, game, history, &mut random, promotion, &plan.tables)
            };
            if plan.rules.shared_random {
                self.world_random = random;
            } else {
                owner.random = random;
            }
            piece
        };
        let (piece, promotion_rule) = match piece {
            Ok(p) => p,
            Err(reason) => {
                self.record(Some(role), None, reason, format!("sound {path}"));
                return None;
            }
        };
        if point.is_none()
            && let Some(position) = marker
            && self.owners[index].marker_lost(position)
        {
            // An impulse at a marker the model lacks plays at the frame the
            // plan gives for it: the root node's, or the object's point
            // (`PlannedMarker::at`; producers.md #11), recorded once.
            let owner = &self.owners[index];
            let name = owner.marker_name(position).to_owned();
            let place = if owner.marker_frame(position).is_some() { "played at node zero" } else { "played at the object's point" };
            self.record_owner_once(index, format!("marker:{position}"), Some(role), SilenceReason::MissingMarker, format!("{path}: marker `{name}` does not resolve; {place} (producers.md, family-lifetimes.md)"));
        }
        let (kind, position) = match point {
            Some(point) => (RequestKind::Impulse { owner: None, marker: None }, point),
            None => {
                let kind = RequestKind::Impulse { owner: Some(index), marker };
                let position = self.request_position(&kind, marker, None);
                (kind, position)
            }
        };
        let hint = VoiceHint { pitch_range: Some(usize::from(piece.choice.pitch_range)), ..VoiceHint::default() };
        let (spatial, audible, _) = self.place_traced(&sound, position, &kind, marker, None, hint);
        if !audible {
            self.record(Some(role), None, SilenceReason::GameLimit, format!("{path}: beyond its maximum distance"));
            return None;
        }
        // ODST: the impulse start refuses a sound its class gate fails
        // (`atlas_tag_test` `0x140338020`, refusal 5 → `0x140337F00`;
        // crate::sound::sound_loops_halo3::odst_class_admits). Spatialized
        // unless the owner is the first-person view or the class is
        // nonspatial (the source's spatialization mode none).
        let spatialized = !(self.is_first_person(index) || self.plan.tables.classes.class(sound.class).is_some_and(|c| c.nonspatial));
        if !self.odst_class_admits(&sound, spatialized) {
            let listener = self.environment.listener_acoustics.map_or_else(|| "none".to_owned(), |i| i.to_string());
            self.record(Some(role), None, SilenceReason::GameLimit, format!("{path}: refused by its class's `suppress spatialization` / `bind to acoustics` (listener acoustics {listener}; atlas_tag_test 0x140338020 refusal 5, 0x140337F00)"));
            return None;
        }
        // Impulses travel to the listener (classic.md §4), unless the sound
        // propagates instantly (`instant sound propagation`: Ares
        // `_sound_definition_infinite_speed_of_sound`; audit group 0
        // classic #25).
        let travel_ms = if sound.flags.instant_propagation { 0.0 } else { impulse_travel_ms(game, spatial.distance) };
        // Halo CE's delayed bit: a travel past the 250 ms gate
        // ([`impulse_travel_ms`]) makes `sound_start` set the sound's
        // delayed bit (`haloce_mcc_tag_test` `0x883D20`: `+4 |= 1`, start
        // time `+132` = now + travel). The sound update (`0x8829A0`) never
        // calls the tracker of a sound with that bit and nothing clears it,
        // so the sound stays at the source `sound_start` copied (`+20`):
        // it never follows its object and never learns of its deletion
        // **[traced: `0x883D20`, `0x8829A0` read whole]**.
        let ce_delayed = game == GameId::HaloCe && travel_ms > 0.0;
        // A detached part is placed once, where its location is now, and
        // stays there (h2amp-emp.md #3: the world-space path); it keeps its
        // owner for admission's per-object counts. So is a Halo CE delayed
        // one-shot.
        let source = self.fixed_source(&kind, position);
        let untracked = (ce_delayed && !detached).then_some(source);
        let tracked = (!detached && !ce_delayed && !contact && impulse_tracker(game).is_some()).then_some(source);
        let kind = if detached || ce_delayed { RequestKind::Impulse { owner: None, marker: None } } else { kind };
        // Readiness first: a recording the session reported pending is not
        // a candidate yet; the start waits (no channel, no eviction) and
        // asks admission when it is ready (`HeldStart`).
        let request = self.requests.allocate();
        self.note_promotion(request, promotion_rule);
        let ready = !self.media_pending.contains(&piece.media);
        // The title's admission decides at the request's time, before its
        // travel delay (limits first, then a channel; sound_admission).
        // ODST keeps a one-shot that found no channel eligible: it is held
        // and asks again each update (voice-onset.md "Exhaustion differs").
        let mut channel_wait = false;
        let mut cancel_wait = false;
        if ready {
            match self.admit_checked(request, role, &sound, Some(index), &spatial, false, self.ms(at), true, batch) {
                Ok(()) => {}
                Err(AdmissionError::Refused(StopReason::NoChannel)) if self.plan.rules.exhaustion_keeps_eligible => channel_wait = true,
                Err(AdmissionError::AwaitingCueCancel) => cancel_wait = true,
                Err(_) => return None,
            }
        }
        let travel_ticks = travel_ms / 1000.0 * self.tick_rate;
        let at = {
            let t = at.as_ticks() + f64::from(travel_ticks.max(0.0));
            TickTime::new(crate::game::world_clock::Tick(t.floor() as u64), t.fract() as f32)
        };
        let class_row = self.plan.tables.classes.class(sound.class);
        let priority = promoted_priority(game, &self.class_rules(&sound), spatial.distance);
        let max_lateness_ms = self.one_shot_lateness_ms(class_row);
        let voice = VoiceParams { bus: Bus::Scene, class: sound.class, priority, spatial, max_lateness_ms, persistent: false, fade_curve: FadeCurve::classic(sound.game), sync_group: None };
        let mut live = LiveRequest::new(kind, role, sound, None, position, false);
        live.untracked = untracked;
        live.tracked = tracked;
        live.effect = effect;
        live.occurrence = occurrence;
        live.pitch_range = hint.pitch_range;
        // The request's source gain (`sound +32`, `0x42FBA0`), not the piece's.
        live.source_gain_db = gain_db;
        if !ready || channel_wait || cancel_wait {
            if !ready {
                batch.push(SoundOp::Prefetch { media: piece.media });
            }
            self.held.push(HeldStart { request, role, owner: Some(index), at, voice, piece, live, channel_wait, cancel_wait });
            return Some(request);
        }
        self.live.insert(request, live);
        batch.push(SoundOp::Start { request, role, at, voice, generation: QueueGeneration(0), pieces: vec![piece] });
        Some(request)
    }

    /// A recording became ready (`PlaybackFeedback::MediaReady`): the
    /// requests waiting on it are candidates again, in request order.
    /// A held one-shot asks admission now, at the moment it is ready
    /// (reach-channels.md: water "first reached selection when supplied
    /// ready at 5,300"; once ready it may evict a lower-priority voice), and
    /// starts or is refused. A live one-shot that gave its channel back on
    /// `Pending` asks again; refused, it is cancelled (it may already have
    /// begun in the session in the same mix span: a one-update overlap the
    /// session's own readiness cannot see). A waiting loop asks at the next
    /// update's admission pass ([`Self::readmit`]).
    fn media_ready(&mut self, media: MediaId, batch: &mut SoundBatch) {
        self.media_pending.remove(&media);
        let now_ms = self.ms(self.now);
        let mut waiting: Vec<RequestId> = self.live.iter().filter(|(_, r)| r.awaiting == Some(media)).map(|(id, _)| *id).collect();
        waiting.sort();
        for id in waiting {
            let Some(r) = self.live.get_mut(&id) else { continue };
            r.awaiting = None;
            if r.persistent || r.cancel_before_start || (self.plan.game == GameId::HaloCe && r.retired) {
                continue;
            }
            let Some(r) = self.live.get(&id) else { continue };
            let (role, sound) = (r.role, Arc::clone(&r.sound));
            let owner = match r.kind {
                RequestKind::Impulse { owner, .. } => owner,
                _ => None,
            };
            let (spatial, _, _) = self.place_live(id, r);
            if self.admit(id, role, &sound, owner, &spatial, false, now_ms, true, batch) {
                if let Some(r) = self.live.get_mut(&id) {
                    r.channel = true;
                }
            } else {
                batch.push(SoundOp::Cancel { request: id, fade_ms: 0.0 });
                self.live.remove(&id);
                self.wwise_posts.remove(&id);
                self.external_sources.remove(&id);
            }
        }
        self.retry_held_admission(|h| h.piece.media == media, batch);
    }

    /// Drop held one-shots that waited past their class's cache-miss
    /// window ([`Self::one_shot_lateness_ms`]: a discard class survives
    /// 250 ms and stops at 251, reason 18 in Reach; readiness after that
    /// does not recreate it, reach-channels.md "Misses"); a postpone class
    /// keeps waiting. An ODST channel wait has no bound
    /// ([`sound_admission::CHANNEL_WAIT_BUDGET_MS`]: the sound keeps its
    /// logical channel and `prioritize_sounds` starts no timer for it).
    /// Waiting for a cue cancellation is also independent of media lateness.
    fn expire_held(&mut self) {
        if self.held.is_empty() {
            return;
        }
        let now_ms = self.ms(self.now);
        let mut expired = Vec::new();
        let tick_rate = self.tick_rate;
        self.held.retain(|h| {
            if h.cancel_wait {
                return true;
            }
            let due_ms = h.at.as_ticks() * 1000.0 / f64::from(tick_rate.max(1.0));
            let late = now_ms - due_ms;
            // ODST's channel wait is unbounded, whatever the class's
            // cache-miss mode (`atlas_tag_test` `0x1403341F0` keeps the
            // sound on its logical channel; `0x140334E70` times only a
            // permutation that is not ready; sound_admission).
            let budget = if h.channel_wait { sound_admission::CHANNEL_WAIT_BUDGET_MS } else { h.voice.max_lateness_ms };
            let keep = late.partial_cmp(&f64::from(budget)) != Some(std::cmp::Ordering::Greater);
            if !keep {
                expired.push((h.role, h.request, h.live.sound.path.clone(), late, h.channel_wait));
            }
            keep
        });
        for (role, request, path, late, channel_wait) in expired {
            let detail = if channel_wait {
                format!("{path}: no channel freed within {late:.0} ms of its time; dropped")
            } else {
                format!("{path}: its recording was still pending {late:.0} ms after it was due; dropped by its class's cache-miss mode")
            };
            self.record(Some(role), Some(request), SilenceReason::Expired, detail);
        }
    }

    /// Retry selected held one-shots in request order once their media is
    /// ready. ODST channel waits and unresolved cue cancellations can
    /// require further admission attempts.
    fn retry_held_admission(&mut self, which: impl Fn(&HeldStart) -> bool, batch: &mut SoundBatch) {
        let media_pending = &self.media_pending;
        let ready = |h: &HeldStart| which(h) && !media_pending.contains(&h.piece.media);
        if !self.held.iter().any(&ready) {
            return;
        }
        let now_ms = self.ms(self.now);
        let (mut waiting, other): (Vec<HeldStart>, Vec<HeldStart>) = std::mem::take(&mut self.held).into_iter().partition(ready);
        self.held = other;
        waiting.sort_by_key(|h| h.request);
        for mut h in waiting {
            let sound = Arc::clone(&h.live.sound);
            let (spatial, _, _) = self.place_live(h.request, &h.live);
            match self.admit_checked(h.request, h.role, &sound, h.owner, &spatial, false, now_ms, !h.channel_wait, batch) {
                Ok(()) => {
                    h.voice.spatial = spatial;
                    // An admission wait starts from the beginning. Its
                    // time moves to now so the session does not drop it as
                    // late; a future travel-delayed start keeps its time.
                    let at = if (h.channel_wait || h.cancel_wait) && h.at < self.now { self.now } else { h.at };
                    self.live.insert(h.request, h.live);
                    batch.push(SoundOp::Start { request: h.request, role: h.role, at, voice: h.voice, generation: QueueGeneration(0), pieces: vec![h.piece] });
                }
                Err(AdmissionError::AwaitingCueCancel) => {
                    h.cancel_wait = true;
                    self.held.push(h);
                }
                Err(AdmissionError::Refused(StopReason::NoChannel)) if self.plan.rules.exhaustion_keeps_eligible => {
                    h.channel_wait = true;
                    h.cancel_wait = false;
                    self.held.push(h);
                }
                Err(AdmissionError::Refused(reason)) if h.channel_wait => {
                    let rule = stop_rule(self.plan.game, reason);
                    self.record(Some(h.role), Some(h.request), SilenceReason::GameLimit, format!("{}: refused by {rule} while waiting for a channel; not played", sound.path));
                }
                Err(AdmissionError::Refused(_)) => {}
            }
        }
    }

    /// Which run of its role an impulse request is, if it was one, for the
    /// inspector and the trace ([`OccurrenceId`]: an animation cue's clip
    /// generation and lap, an effect event part's run and cycle).
    pub fn occurrence(&self, request: RequestId) -> Option<OccurrenceId> {
        self.live.get(&request).and_then(|r| r.occurrence)
    }

    /// Step 4: the listener's environment (spec §8.1;
    /// `sound_environment_state`). The selection becomes ambience targets
    /// and room targets. It is made from the observer's cluster
    /// ([`ListenerCluster::observe`]), which a camera that flies out of
    /// every active BSP keeps, so the backgrounds and rooms play on there.
    /// Before the first valid cluster (a level load, a new set of active
    /// BSPs) an unresolved lookup keeps the last targets (and so
    /// does Halo 2 outside every cluster: `0x4537a0` skips the manager and
    /// a valid return reuses the records, h2-groups.md; Halo 2's reverb
    /// slots also stop moving then, since `0x4537a0` skips their advance
    /// `0x430e40` too), while outside every
    /// active BSP selects nothing, so the backgrounds and rooms fade out and
    /// a later entry starts a new background handle (reach-ambience-reentry.md,
    /// reach-reverb-device.md: 8 × 125 ms over one second). The ambience controller's events become
    /// classic loops or Wwise posts on the environment owner and gain ramps;
    /// the slots are published as `SetRooms` (classic, when they change) or
    /// `SetAuxSends` (Halo 4, H2AMP: every update, the emitter refresh;
    /// h2amp-relic-emitter-refresh.md).
    fn update_environment(&mut self, input: &SoundStep<'_>, batch: &mut SoundBatch) {
        use crate::sound::sound_environment_state::{AmbienceEvent, ambience_targets_with_propagation, gain_to_db, room_targets_heard, with_underwater_room};

        let Some(plan) = self.plan.environment.clone() else {
            // A standalone object is dry unless an environment was chosen.
            return;
        };
        let game = self.plan.game;
        let dt = {
            let seconds = input.step.seconds() as f32;
            if seconds.is_finite() && seconds > 0.0 { seconds } else { 0.0 }
        };
        let selection = plan.select(self.observer, input.listener.position);
        // The underwater propagation while the listener is underwater (one
        // view: the preview's; Ares `sound_try_to_get_global_propagation`).
        let propagation = if self.underwater { self.plan.tables.globals.underwater.clone() } else { None };
        let underwater_room = if self.underwater { plan.underwater.as_ref() } else { None };
        if !(selection.unresolved || (selection.outside && game == GameId::Halo2)) {
            // An underwater listener's ducking and bed (Halo 3, ODST,
            // Reach). Halo 2's weather-scaled rows play at the intensity the
            // game starts with (1): only a script moves it.
            let weather = match &self.plan.weather {
                PlanWeather::None | PlanWeather::Halo2 | PlanWeather::Odst(_) => None,
                PlanWeather::Reach(_) => Some(input.rain),
            };
            let (targets, inside) = ambience_targets_with_propagation(game, &plan, &selection, weather, propagation.as_ref());
            self.environment.ambience_targets = targets;
            self.environment.inside = inside;
        }
        if !(selection.unresolved || (selection.outside && game == GameId::Halo2)) {
            // The listener's palette history (entry and exit one-shots).
            let row = selection.background.clone();
            self.palette_cues(row, batch);
        }
        // Halo 2 with no listener cluster: `0x4537A0` runs neither the
        // room query (`0x44E670`) nor the slot advance (`0x430E40`), so the
        // slots and their records hold as they were.
        let halo2_held = game == GameId::Halo2 && (selection.unresolved || selection.outside);
        if !(selection.unresolved || halo2_held) {
            // Reach's targets carry their slots' measured images
            // (`reach_reverb_images`), heard from this step's listener.
            // An underwater listener hears the propagation's room first.
            self.environment.room_targets = with_underwater_room(game, underwater_room, room_targets_heard(game, &plan, &selection, &self.listener));
        }
        if game == GameId::HaloReach {
            // The forced filter blend and its slew (reach-reverb-device.md
            // #5: `space` 593.75 Hz / −1.125 dB, slews in octaves and dB):
            // from the globals' `sound_mix` defaults, forced by the primary
            // environment, blended by the secondary; an underwater
            // listener's propagation environment decides alone. The
            // preview has one view (one propagation window).
            let targets = crate::sound::sound_environment_state::reach_filter_targets(&plan, &selection, underwater_room, 1);
            let slew = self.environment.filters.get_or_insert_with(|| crate::sound::sound_environment_state::FilterSlew::new(plan.mix_filters.unwrap_or_default()));
            slew.update(&targets, dt);
            // The slewed pairs reach the device's obstruction and occlusion
            // buses (reach-reverb-device.md: "The slewed pairs reach the
            // native six-channel obstruction and mono occlusion parameter
            // calls"); sent on the first update and on every change.
            let pairs = slew.pairs;
            if self.published_filters != Some(pairs) {
                self.published_filters = Some(pairs);
                batch.push(SoundOp::SetTransmissionFilters { filters: pairs });
            }
        }

        // Ambience.
        let mut events = Vec::new();
        {
            let env = &mut self.environment;
            env.ambience.update(&env.ambience_targets, env.inside.as_deref(), dt, &mut events);
        }
        for event in events {
            match event {
                AmbienceEvent::Start { id, looping, inside, .. } => start_background(self, id, &looping, inside, batch),
                // Halo CE never scales its background: a change stops the
                // old loop and starts the new one (`0x5394D0`,
                // environment-producers.md B30 handles 1, 1, 2, 2, 3).
                AmbienceEvent::Gain { .. } if game == GameId::HaloCe => {}
                AmbienceEvent::Gain { id, gain, ramp_ms } => {
                    let requests: Vec<RequestId> = match self.environment.backgrounds.iter().find(|(h, _)| *h == id).map(|(_, v)| v) {
                        Some(BackgroundVoice::Classic(controller)) => controller.live_requests().into_iter().map(|(r, _, _)| r).collect(),
                        Some(BackgroundVoice::Wwise { playing: Some(r), .. }) => vec![*r],
                        _ => Vec::new(),
                    };
                    let gain_db = gain_to_db(gain);
                    for request in requests {
                        // A voice no listener hears keeps its own fade; it
                        // returns to the handle's gain
                        // ([`Self::update_inaudible_fades`]).
                        if self.live.get(&request).is_some_and(|r| r.inaudible_until_ms.is_some()) {
                            continue;
                        }
                        self.route(SoundOp::SetGain { request, gain_db, ramp_ms, curve: None }, batch);
                    }
                }
                AmbienceEvent::Stop { id, inside } => stop_background(self, id, inside || game == GameId::HaloCe, batch),
            }
        }

        // Rooms.
        {
            let env = &mut self.environment;
            if !halo2_held {
                env.rooms.update(game, &env.room_targets, dt);
            }
        }
        let published = self.environment.rooms.publish(game, &self.listener, dt * 1000.0);
        let rooms_changed = published.is_some();
        if let Some(op) = published {
            batch.push(op);
        }
        self.publish_player_sends(rooms_changed, batch);
        let env = &self.environment;
        let room = (env.rooms.active() || !env.room_targets.is_empty())
            .then(|| env.room_targets.first().map(|t| t.preset.key()).or_else(|| env.rooms.slots.iter().find_map(|s| s.preset.as_ref().map(|p| p.key()))).unwrap_or_default());
        if !paths_equal(room.as_deref(), self.environment.room.as_deref()) {
            self.environment.room = room;
        }
        // ODST: `+492` (the listener update's new environment, `0x14033AEF0`)
        // copied to `+556` every sound update (`0x14033AF90`); kept while
        // the listener is unresolved, as the selection is.
        if !selection.unresolved {
            let nearest = selection.reverbs.first().or_else(|| selection.ambiences.first()).map(|p| p.palette);
            self.environment.listener_acoustics = crate::sound::sound_loops_halo3::odst_listener_acoustics(nearest, |palette| plan.acoustics_types.get(usize::from(palette)).copied().flatten());
        }
        self.environment.selection = selection;
    }

    /// The underwater propagation's medium change one-shots (Ares
    /// `game_sound.cpp:4667-4686`): when the listener's medium differs from
    /// the one last announced, the propagation left plays its `exit sound`
    /// and the one entered its `entry sound` (each an unspatialized
    /// impulse; only the underwater side has a propagation, so entering
    /// water plays the entry, leaving it the exit), and the medium is
    /// remembered. A missing sound is recorded once and the history still
    /// advances (environment-producers.md #10). Halo 3, ODST and Reach only.
    fn propagation_cues(&mut self, batch: &mut SoundBatch) {
        if self.underwater == self.tracked_underwater {
            return;
        }
        self.tracked_underwater = self.underwater;
        if !self.plan.rules.underwater_propagation {
            return;
        }
        let Some(propagation) = self.plan.tables.globals.underwater.clone() else { return };
        let (sound, entry) = if self.underwater { (propagation.entry_sound, true) } else { (propagation.exit_sound, false) };
        if let Some(sound) = sound.filter(|s| !s.trim().is_empty()) {
            self.environment_cue(&sound, PROPAGATION_CUE_ROW, entry, batch);
        }
    }

    /// The listener's palette history (environment-producers.md "Listener
    /// history", acoustics.md #18): a change of background palette row
    /// plays the new row's `entry sound` first, then the old row's `exit
    /// sound`; a repeated row plays nothing. The history is the palette row,
    /// not the loop it plays (H4 `m90_audio` rows 11 and 25 share a loop and
    /// still cue). Reach cues only between two rows (`condemned` 0/2:
    /// nothing entering from or leaving to none); Halo 4 and H2AMP also on
    /// entering from none and leaving to none (`m90_audio`,
    /// `ca_ascension_audio`).
    fn palette_cues(&mut self, now: Option<(u16, crate::sound::sound_environment_definitions::BackgroundSound)>, batch: &mut SoundBatch) {
        if self.environment.palette.as_ref().map(|(row, _)| *row) == now.as_ref().map(|(row, _)| *row) {
            return;
        }
        let entering = now.as_ref().map(|(row, b)| (*row, b.entry.clone()));
        let before = std::mem::replace(&mut self.environment.palette, now);
        if self.plan.game == GameId::HaloReach && (before.is_none() || entering.is_none()) {
            return;
        }
        if let Some((row, Some(entry))) = entering {
            self.environment_cue(&entry, row, true, batch);
        }
        if let Some((row, b)) = &before
            && let Some(exit) = b.exit.clone()
        {
            self.environment_cue(&exit, *row, false, batch);
        }
    }

    /// Play an environment one-shot (a palette row's entry or exit sound)
    /// at the listener, unpanned, on the ambience bus: a classic impulse
    /// (Reach) or a Wwise post on the environment's emitter (Halo 4,
    /// H2AMP). A missing tag or event is recorded once per sound; the
    /// history keeps advancing either way (environment-producers.md #10).
    fn environment_cue(&mut self, path: &str, row: u16, entry: bool, batch: &mut SoundBatch) {
        let role = self.role(self.environment_owner, ProducerKind::Environment, u32::from(row), u32::from(!entry));
        let what = if entry { "entry sound" } else { "exit sound" };
        self.listener_cue(path, role, &format!("palette row {row} {what}"), batch);
    }

    fn listener_cue(&mut self, path: &str, role: RoleId, what: &str, batch: &mut SoundBatch) {
        let key = path.to_ascii_lowercase();
        let Some(sound) = self.sound_for(path) else {
            if self.environment.noted.insert(format!("missing:{key}")) {
                self.record(Some(role), None, SilenceReason::MissingTag, format!("{what}: sound {path}"));
            }
            return;
        };
        if self.is_wwise() {
            if sound.events.external_source {
                // H4 0x140205870 / H2AMP 0x1402014B0 build the environment
                // cue directly. Unlike an object impulse, neither writes
                // the variant at +0xAA consumed by 0x1400D10EF / 0x1400CDDE0.
                // The unattached emitter would use the 2D event or its primary
                // override; neither can be posted without a selected file.
                if self.environment.noted.insert(format!("external:{key}")) {
                    let (reason, why) = if sound.events.voice_variants.is_empty() {
                        (SilenceReason::MissingMedia, "no external voice rows")
                    } else {
                        (SilenceReason::InputUnavailable, "the environment cue supplies no external voice variant")
                    };
                    self.record(Some(role), None, reason, format!("{what} {path}: {why}"));
                }
                return;
            }
            match self.wwise_events(&sound, false, None).0 {
                Some(event) => {
                    post_background(self, &sound, event, role, false, batch);
                }
                None => {
                    if self.environment.noted.insert(format!("event:{key}")) {
                        self.record(Some(role), None, SilenceReason::UnknownEvent, format!("{what} {path}: names no Wwise event"));
                    }
                }
            }
            return;
        }
        let game = self.plan.game;
        let at = self.now;
        // Reach: an environment one-shot is an impulse start like any other
        // (`0x1400CB8D0`), so it selects its promotion rule from the
        // definition's state after the skip gate (`0x1400CAA40`, research
        // w9 g4:151), on the same clock as the scene's impulses.
        let promotion_ms = self.ms(at).round() as i64;
        let piece = {
            let seed = [u64::from(self.id.slot), u64::from(self.id.generation), 0xe7c0];
            let mut random = self.environment.random.unwrap_or_else(|| SoundRandom::seeded(&seed));
            let history = self.environment.histories.entry(key).or_default();
            let request = ImpulseRequest { sound: Arc::clone(&sound), at, pitch_cents: 0.0, scale: None, gain_db: 0.0 };
            let promotion = (game == GameId::HaloReach && !sound.promotion_rules.is_empty()).then(|| (self.promotions.entry(sound.path.to_ascii_lowercase()).or_default(), promotion_ms));
            let piece = impulse_piece_promoted(&request, game, history, &mut random, promotion, &self.plan.tables);
            self.environment.random = Some(random);
            piece
        };
        let (piece, promotion_rule) = match piece {
            Ok(piece) => piece,
            Err(reason) => {
                self.record(Some(role), None, reason, format!("{what}: sound {path}"));
                return;
            }
        };
        let kind = RequestKind::Background;
        let position = self.listener.position;
        let (spatial, _) = self.place(&sound, position, &kind, None, None);
        let request = self.requests.allocate();
        self.note_promotion(request, promotion_rule);
        if !self.admit(request, role, &sound, None, &spatial, false, self.ms(at), true, batch) {
            return;
        }
        let class_row = self.plan.tables.classes.class(sound.class).cloned();
        let priority = promoted_priority(game, &self.class_rules(&sound), spatial.distance);
        let max_lateness_ms = self.one_shot_lateness_ms(class_row.as_ref());
        let voice = VoiceParams { bus: Bus::Ambience, class: sound.class, priority, spatial, max_lateness_ms, persistent: false, fade_curve: FadeCurve::classic(sound.game), sync_group: None };
        self.live.insert(request, LiveRequest::new(kind, role, sound, None, position, false));
        batch.push(SoundOp::Start { request, role, at, voice, generation: QueueGeneration(0), pieces: vec![piece] });
    }

    /// Halo 4 / H2AMP: the speaker-matrix callback's world inputs (research
    /// wave 9, g0:44 / g0:78 (b)).
    ///
    /// - **Player wet** is not a send level: the aux prep (`0x14034D1D0` /
    ///   `0x14034A380`) sets one runtime-global send list, registered on
    ///   each emitter with a live post at its refresh (a dormant emitter
    ///   keeps its last rows: h2amp-relic-emitter-refresh.md;
    ///   `SetGameObjectAuxSendValues` per emitter in `0x14034A050` /
    ///   `0x1403471F0`; the world publishes it as `SetAuxSends { owner:
    ///   None }`) and stores `g_player_wet_scalar` (the largest `player wet
    ///   mix value` of the slots' environments, else 1). The callback (H4
    ///   `0x14034C500`, H2AMP `0x1403496A0`) multiplies a player emitter's
    ///   game-aux output by it, together with `1 − max(obstruction,
    ///   occlusion)`; the runtime applies both. So no emitter gets its own
    ///   rows here any more; the scalar goes out as
    ///   [`SoundOp::SetPlayerWetScalar`] when it changes.
    /// - **Radio combo**: an emitter that posts a sound flagged `radio combo
    ///   voice` gets flag `0x100` (`0x1400D0EC0` → `0x14034BEC0`), published
    ///   once as [`SoundOp::SetRadioCombo`]. No clear of the flag was found,
    ///   so it stays set for the emitter's life.
    fn publish_player_sends(&mut self, _rooms_changed: bool, batch: &mut SoundBatch) {
        if !self.is_wwise() {
            return;
        }
        let scalar = self.environment.rooms.player_wet_scalar();
        if self.environment.player_wet_scalar != Some(scalar) {
            batch.push(SoundOp::SetPlayerWetScalar { scalar });
            self.environment.player_wet_scalar = Some(scalar);
        }
        // The emitter each post went to (a looping attachment's own, or
        // its owner's: `sound_wwise_emitters`).
        let mut marked: Vec<OwnerId> = self.live.iter().filter(|(_, r)| r.sound.flags.radio_combo_voice).map(|(id, r)| self.wwise_emitters.posted_on(*id).unwrap_or(r.role.owner)).filter(|o| !self.environment.radio_combo.contains(o)).collect();
        marked.sort();
        marked.dedup();
        for owner in marked {
            batch.push(SoundOp::SetRadioCombo { owner, on: true });
            self.environment.radio_combo.insert(owner);
        }
        let present: HashSet<OwnerId> = self.owners.iter().filter(|o| o.present).map(|o| o.id).chain(Some(self.environment_owner)).chain(self.wwise_emitters.emitters()).collect();
        self.environment.radio_combo.retain(|o| present.contains(o));
    }

    /// A deleted owner: its source is lost.
    ///
    /// - Its loops stop at once ([`SOURCE_LOSS_STOP`], each title's rule;
    ///   Reach retires the loop before its voices, reach-expiry.md
    ///   "Retire").
    /// - One-shots scheduled but not started never start (child-lifetime.md
    ///   #2: H2AMP returns false with flag `0x2`; family-lifetimes.md #5),
    ///   except on Halo CE, which treats them as playing ones (below).
    /// - Classic one-shots already playing go by their class: one whose
    ///   class stops with its object
    ///   ([`Self::one_shot_stops_with_its_object`]) stops at once (its
    ///   tracker fails, as a loop's does: [`SOURCE_LOSS_STOP`]); any other plays
    ///   to its end where the owner last was (h2amp-passenger-release.md #3:
    ///   the detached sound completes naturally).
    /// - Halo 4 / H2AMP follow the game's release (owner's decision
    ///   2026-12-16: "follow the game"): each Wwise loop's record is
    ///   deleted (the release handler's per-loop stops: h2amp-completion.md
    ///   "Delete", messages 27 and 38 for the loop and object handles; H4
    ///   `0x140206400`): a record on its own game object cuts everything
    ///   there (`StopAll`, no transition), one on its owner's stops its
    ///   start's playing id over [`WWISE_STOP_PLAYING_ID_MS`]; a loop's
    ///   `out` post already under way and every one-shot post drain where
    ///   the owner last was (h2amp-completion.md: deleting the owner "did not
    ///   stop the ordinary attached one-shot"; h2amp-passenger-release.md:
    ///   the detached emitter completes naturally), and the emitter is
    ///   unregistered only after its last post ended and its idle grace ran
    ///   out ([`Self::drain_emitters`]; h2amp-rooms.md #6, h2amp-stop.md
    ///   "Implications": a stop is not a deregistration). No `out` event is
    ///   posted for a removed owner's attachment loops (their records are
    ///   deleted, H4 case `0x1B`); its effect loops play on detached where
    ///   the owner last was until the host reports their run's end, then
    ///   take the effect's stop intent (message 32): their `out` posts and
    ///   drains on the loop's own game object (`sound_wwise_emitters`
    ///   module doc, "An effect outliving its owner").
    fn remove_owner(&mut self, index: usize, batch: &mut SoundBatch) {
        let Some(owner) = self.owners.get(index) else { return };
        let id = owner.id;
        let how = SOURCE_LOSS_STOP;
        // Halo 3 / ODST / Reach ([`OwnerRemoval::LastUpdate`]): deleting the
        // object does not stop its attached effects' loops. The object's
        // attachment teardown hands each effect to
        // `effect_handle_deleted_object` (Ares `0x1802FDAF0`, ODST
        // `0x140490290`, Reach `0x14036B010`), which only marks it object
        // deleted (`0x40`) and freezes its locations in world space; the
        // effect's next update (Ares `effect_update_time` `0x180309870`,
        // ODST `0x140494160`, Reach `0x14036F080`) runs its events once more
        // and then deletes it (Ares `effect_delete_internal` `0x180307650`,
        // ODST `0x14048ECE0`, Reach `0x1403698E0` → `0x14036EFF0`), whose
        // looping-sound stop only sets the loop's unattached stop bit (Ares
        // `effect_looping_sound_stop` `0x18030E5F0`, ODST `0x1404B1C70`:
        // `+4 |= 0x2`): the loop goes inactive and takes its ordinary stop
        // (its `out`), the same stop as `effect_stop`'s. So a loop of a run
        // this owner ran plays on, unrefreshed, where the owner last was
        // until its run's `EffectEnded` is reported (the last update's, by
        // the preview's effects or by `clock`), which stops it normally
        // ([`Self::handle_event`]); no removal fade. A loop of no run (an
        // attachment's) or one already stopping takes the removal stop.
        let removal = self.plan.rules.owner_removal;
        let last_update = removal == OwnerRemoval::LastUpdate;
        let mut kept_runs: Vec<u32> = Vec::new();
        for slot in 0..owner.loops.len() {
            if last_update
                && let Some(Some(l)) = self.owners.get(index).and_then(|o| o.loops.get(slot))
                && l.producer == ProducerKind::Effect
                && !l.stopping
                && let Some(e) = l.effect
                && self.owners[index].effect_runs.contains(&e.instance)
            {
                kept_runs.push(e.instance);
                continue;
            }
            // Halo 2: deleting the object deletes its looping-sound
            // records, not their loops. `halo2_tag_test` (each read whole):
            // the object deletion `0x86E130` (reached from the deferred
            // delete `0x87B6F0` for objects marked `0x10`) runs the
            // attachment teardown `0x86E010` (`objects.cpp:8790`), which
            // hands each attachment of type 1 to `0x44F9A0(attachment,
            // record, 1)`: it unlinks the record from its remastered peer
            // (record `+16` / `+20`), deletes the peer the same way (the
            // recursion), and deletes the record datum (`0x4A23D0` on the
            // record pool); it calls nothing of the sound manager. With no
            // record left to refresh it, the loop's refresh stamp goes
            // stale and `0x4F2830` deletes it, as a loop the walk stopped
            // refreshing, and the sound update then finds its tracker
            // failing (`0x4F0C10` → `0x42D490`): its track sounds stop at
            // once (reason 3) and its track impulses play on untracked
            // ([`Self::h2_detach_track_impulses`]). A `combine all 3d
            // playback` loop keyed by its definition is refreshed by every
            // other record of it, so it is not deleted while one lives
            // ([`Self::drive_member`]). The track sounds are cut, as in the
            // game ([`SOURCE_LOSS_STOP`]).
            //
            // So a shared loop this owner hosts is not stopped while
            // another record of it still refreshes it: the loop, running
            // or still playing its stop, passes to that record's slot as
            // it is ([`Self::h2_hand_over_shared_loop`]).
            if self.h2_hand_over_shared_loop(index, slot, batch) {
                continue;
            }
            self.h2_detach_track_impulses(index, slot);
            self.drive_loop(index, slot, LoopDrive::Stop(how), batch);
        }
        if let Some(owner) = self.owners.get_mut(index) {
            owner.detached_effects.extend(kept_runs);
        }
        let wwise = self.is_wwise();
        if wwise {
            for slot in 0..self.owners.get(index).map_or(0, |o| o.wwise_loops.len()) {
                // An effect loop is not deleted with its owner: the object's
                // teardown (H4 `0x140E411F0`) detaches the effect
                // (`0x140370D10`; deleted only with runtime flag
                // `0x40000000`, which no creation path of an attached effect
                // sets: `sound_wwise_emitters` module doc), so its loop
                // plays on where the owner last was until the run ends
                // (one more update, then the effect's `death_delay`,
                // [`OwnerRemoval::Detach`]); then the
                // effect's destroy walks its loop slots (`0x14036F930` →
                // `0x140375BE0`) sending message 32 (`0x140205FD0`): stop
                // intent, its `out` posted on its own game object
                // ([`Self::handle_event`], `EffectEnded` for a removed
                // owner). A loop of no run, or one already stopping, has
                // nothing to keep. An attachment's loop record is deleted
                // (case `0x1B`) below.
                let effect = self.owners.get(index).and_then(|o| o.wwise_loops.get(slot)).and_then(Option::as_ref).filter(|l| l.producer == ProducerKind::Effect && !l.stopping).map(|l| l.effect.map(|e| e.instance));
                match effect {
                    Some(Some(instance)) => {
                        if let Some(owner) = self.owners.get_mut(index) {
                            owner.detached_effects.insert(instance);
                        }
                    }
                    Some(None) => self.stop_wwise_loop(index, slot, false, batch),
                    None => self.stop_wwise_loop(index, slot, true, batch),
                }
            }
        }
        // Deleting the object deletes its attachment loops' records (H4
        // handler case `0x1B` → `0x140206400`): `sound_wwise_emitters`.
        let cut = if wwise { self.delete_attachment_loop_records(index, |_| true, batch) } else { HashSet::new() };
        // Halo CE has no such cancel: a one-shot not yet playing is already
        // in the sound list (`sound_start` `0x883D20` starts it now unless
        // its travel set the delayed bit, and a delayed one is ownerless:
        // [`Self::impulse_from`]), so the update's tracker (`0x8829A0`,
        // called once its start time `+132` has passed) treats it as it
        // treats a playing one: a speech class deletes it, any other plays
        // on detached **[traced: `0x8829A0`, `0x883D20` read whole]**.
        // The preview's own waits (a recording pending, admission held) are
        // no game state: they go by the same rule.
        let halo_ce = self.plan.game == GameId::HaloCe;
        let plan = Arc::clone(&self.plan);
        self.cancel_unstarted(|r| matches!(r.kind, RequestKind::Impulse { owner: Some(o), .. } if o == index) && (!halo_ce || plan.tables.classes.class(r.sound.class).is_some_and(|c| c.is_speech)), batch);
        if halo_ce {
            let mut held = std::mem::take(&mut self.held);
            for h in &mut held {
                if matches!(h.live.kind, RequestKind::Impulse { owner: Some(o), .. } if o == index) {
                    let source = self.last_impulse_source(&h.live);
                    h.live.detach(source);
                }
            }
            self.held = held;
        }
        // As the games do (family-lifetimes.md; owner's decision 2026-12-16,
        // replacing spec §3.2 rule 2's blanket teardown): a playing one-shot
        // finishes detached, unless a classic title's class says `stop when
        // object dies` (Halo 4 / H2AMP: the measured ordinary attached
        // one-shot drained; no class rule was traced on their path).
        let mut playing: Vec<RequestId> = self.live.iter().filter(|(_, r)| matches!(r.kind, RequestKind::Impulse { owner: Some(o), .. } if o == index)).map(|(id, _)| *id).collect();
        playing.sort();
        for request in playing {
            let Some(r) = self.live.get(&request) else { continue };
            if cut.contains(&request) {
                // Cut with its loop's own game object above.
                continue;
            }
            if wwise {
                // A loop's start post was stopped above; any other
                // persistent post would never end on its own.
                let loop_start = self.wwise_posts.get(&request).is_some_and(|p| p.persistent && p.wwise_loop.is_some());
                if loop_start {
                    continue;
                }
                if r.persistent {
                    let fade_ms = self.wwise_record_stop_ms(request);
                    batch.push(SoundOp::Cancel { request, fade_ms });
                    continue;
                }
            } else if self.one_shot_stops_with_its_object(r.sound.class) {
                batch.push(SoundOp::Cancel { request, fade_ms: 0.0 });
                continue;
            }
            // Detached: it finishes where the owner last was.
            let source = self.last_impulse_source(r);
            if let Some(r) = self.live.get_mut(&request) {
                r.detach(source);
            }
        }
        // A title that runs an attached effect on after its object's
        // deletion (H3 / ODST / Reach one more update, H4 / H2AMP one more
        // update and the `death_delay`) routes that run's last onsets and
        // its end to this owner ([`Self::handle_event`]), whether or not it
        // holds a loop.
        if removal != OwnerRemoval::Cancel
            && let Some(owner) = self.owners.get_mut(index)
        {
            let runs: Vec<u32> = owner.effect_runs.iter().copied().collect();
            owner.detached_effects.extend(runs);
        }
        self.placed_runs.retain(|_, place| *place != index);
        if let Some(owner) = self.owners.get_mut(index) {
            let gone = owner.planned.owner;
            self.clock.remove_owner(gone, removal);
            if removal == OwnerRemoval::Cancel {
                for run in &owner.effect_runs {
                    self.contact_runs.remove(run);
                }
            }
            self.starting.retain(|start| start.owner != gone);
            self.positions.remove(&gone);
            owner.unstarted.clear();
            owner.present = false;
            let detached = &owner.detached_effects;
            for l in owner.wwise_loops.iter_mut().flatten() {
                // A detached effect's loop plays on until its run ends.
                if l.producer == ProducerKind::Effect && l.effect.is_some_and(|e| detached.contains(&e.instance)) {
                    continue;
                }
                l.stopping = true;
            }
        }
        if wwise {
            // An emitter with posts still live waits for them (its active
            // pass reloads the grace); one with none goes on its first idle
            // pass (h2amp-passenger-release.md: emitter 714, "with no
            // playing record, was reclaimed on its first idle pass").
            let active = self.emitter_active(id);
            self.draining_emitters.push(DrainingEmitter { owner: id, grace: if active { WWISE_EMITTER_IDLE_GRACE } else { 0 } });
        }
        self.slots.free(id);
        self.record(None, None, SilenceReason::Retired, format!("owner {id} removed"));
    }

    /// Halo 4 / H2AMP: delete owner `index`'s attachment loop records that
    /// hold their own game object (H4 `0x140206400`, reached from handler
    /// case `0x1B` when an attachment is detached or its object deleted):
    /// everything on the emitter stops (`0x14034C1F0`,
    /// `AK::SoundEngine::StopAll`), so a loop's `out` still playing there is
    /// cut, unlike a stop with the record alive, which lets it drain
    /// (`0x140212350` case 5); the emitter is released at once and
    /// unregistered once idle ([`Self::drain_loop_emitters`]). A loop on its
    /// owner's emitter (`combine all 3d playback`) has only its start
    /// stopped (`0x14034C380`), so the owner's other posts keep the
    /// owner's drain rule. StopAll has no transition, so the cut has none.
    /// Returns the requests cut, with those this batch already cancels
    /// (each cancelled once).
    fn delete_attachment_loop_records(&mut self, index: usize, includes: impl Fn(u32) -> bool, batch: &mut SoundBatch) -> HashSet<RequestId> {
        let Some(id) = self.owners.get(index).map(|o| o.id) else { return HashSet::new() };
        let mut cut: HashSet<RequestId> = batch.ops.iter().filter_map(|op| if let SoundOp::Cancel { request, .. } = op { Some(*request) } else { None }).collect();
        for (producer, ordinal, run, _) in self.wwise_emitters.bindings_of(id) {
            if producer != ProducerKind::Attachment || !includes(ordinal) {
                continue;
            }
            let live = &self.live;
            for request in self.wwise_emitters.delete(id, producer, ordinal, run, WWISE_EMITTER_IDLE_GRACE, |r| live.contains_key(&r)) {
                if cut.insert(request) {
                    batch.push(SoundOp::Cancel { request, fade_ms: 0.0 });
                    self.record(None, Some(request), SilenceReason::Cancelled, format!("loop record of attachment {ordinal} on {id} deleted: StopAll on its own game object cuts its posts (H4 0x140206400)"));
                }
            }
        }
        cut
    }

    /// Whether a classic one-shot of `class` stops when its object is
    /// deleted (its tracker fails). Halo 3, ODST and Reach stop it when the
    /// class is speech, `stops with object` (internal flags) or `stop when
    /// object dies` (Ares `sound_track_and_update`, `sound_manager.cpp:1717`;
    /// ODST `0x140335D70`: internal flags `& 0xA`, flags `& 0x800`; Reach
    /// `0x1400C7800`: the class's `+12 & 0xA`, `+14 & 0x800`:
    /// [`crate::sound::sound_loops_halo3::class_stops_when_attached_to_object`]).
    /// Halo CE stops it when the class's speech byte is set [traced:
    /// haloce_mcc_tag_test `0x8829A0`: the object impulse tracker
    /// `0x87AD60` fails for a deleted object; then a kind-0 sound whose
    /// class has byte `+8` clear (class table `0xC5BF88`, stride 44; read
    /// as [`SoundClass::is_speech`]) has its tracker cleared and plays on,
    /// and any other is deleted by `0x886030` (its channel stopped, no
    /// fade)]; a sound with the delayed bit never reaches that branch: it
    /// is placed once and left ownerless from its start
    /// ([`Self::impulse_from`]).
    /// Halo 2 the same three **[traced: `halo2_tag_test` `0x42D490`, called
    /// by the per-sound update `0x42D6A0`: a failed tracker stops a sound
    /// whose kind byte `+2` is a loop's (1–4) at once, and an impulse (kind
    /// 0, `0x42FBA0`) when its class's internal flags `& 0xA` (`is speech`,
    /// `stops with object`) or flags `& 0x800` (`stop when object dies`);
    /// any other plays on untracked (`+4 |= 0x20`)]**.
    fn one_shot_stops_with_its_object(&self, class: Option<u16>) -> bool {
        let class = self.plan.tables.classes.class(class);
        match self.plan.game {
            GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach => crate::sound::sound_loops_halo3::class_stops_when_attached_to_object(class),
            GameId::HaloCe => class.is_some_and(|c| c.is_speech),
            _ => class.is_some_and(|c| c.stop_when_object_dies),
        }
    }

    /// The transition of the stop the game gives a Wwise loop record's
    /// start post `request` when it stops with no `out` or is deleted (H4
    /// `0x140212350` case 4 and `0x140206400`; H2AMP `0x14020E020`): a post
    /// on the loop's own game object goes with `StopAll` (`0x14034C1F0` /
    /// `0x1403493A0`), which has no transition; one on its owner's game
    /// object (record flag `0x2000`) with `StopPlayingID` over
    /// [`WWISE_STOP_PLAYING_ID_MS`] (`0x14034C380` / `0x140349530`).
    fn wwise_record_stop_ms(&self, request: RequestId) -> f32 {
        if self.wwise_emitters.posted_on(request).is_some() { 0.0 } else { WWISE_STOP_PLAYING_ID_MS }
    }

    /// Whether a Wwise emitter still has a post the world knows of: a live
    /// request on it (its role's owner), or a delayed start waiting to
    /// retry on it.
    fn emitter_active(&self, owner: OwnerId) -> bool {
        // A post on a looping attachment's own emitter is not on its
        // owner's (`sound_wwise_emitters`).
        self.live.iter().any(|(id, r)| self.wwise_emitters.posted_on(*id).unwrap_or(r.role.owner) == owner)
    }

    /// The game object a delayed entry posts on ([`WwisePost::emitter`]).
    fn delayed_emitter(entry: &DelayedPost) -> OwnerId {
        entry.post.emitter.unwrap_or(entry.post.role.owner)
    }

    /// Whether a Wwise game object still exists: a present owner's, a
    /// removed owner's still draining, or a loop's bound or draining one
    /// (the game's `TryAndGetMutableDatum` on the emitter handle, H4 360
    /// `UpdateDelayedSounds` `0x82F5EF20`).
    fn emitter_exists(&self, emitter: OwnerId) -> bool {
        self.owners.iter().any(|o| o.present && o.id == emitter) || self.draining_emitters.iter().any(|d| d.owner == emitter) || self.wwise_emitters.holds(emitter)
    }

    /// A delayed entry kept this update holds its game object up: an
    /// unpinned emitter's grace counter rises by one while it is below 2
    /// (H4 360 `UpdateDelayedSounds` `0x82F5EF20`: `if (!(+4 & 1) && +8 <
    /// 2) +++8`; MCC `0x14034A050` the same on `+12`); the emitter loop
    /// then counts it down as usual, so the game object outlives the
    /// entry's last update by at most two idle passes.
    fn hold_emitter(&mut self, emitter: OwnerId) {
        if let Some(d) = self.draining_emitters.iter_mut().find(|d| d.owner == emitter) {
            if d.grace < DELAYED_POST_HOLD_GRACE {
                d.grace += 1;
            }
        } else {
            self.wwise_emitters.hold(emitter, DELAYED_POST_HOLD_GRACE);
        }
    }

    /// Halo 4 / H2AMP: count down the idle grace of each removed owner's
    /// emitter over `ticks` sound updates and unregister the ones that ran
    /// out (H2AMP `0x1403471F0`: an active pass reloads the counter to
    /// [`WWISE_EMITTER_IDLE_GRACE`]; an idle pass at post count zero
    /// decrements it; it releases when the counter goes negative, after
    /// cancelling the emitter's callback cookie: h2amp-completion.md
    /// "Stale callbacks", h2amp-passenger-release.md "Physical cleanup").
    ///
    /// The unregister goes out as [`SoundOp::StopOwner`] with no fade: by
    /// then the emitter has no post, so it ends nothing; it is the boundary
    /// at which the session may drop the emitter's state (its game
    /// parameters, switches, sends and distance). A post that ends after it
    /// cannot exist: every post on the emitter had ended.
    fn drain_emitters(&mut self, ticks: u64, batch: &mut SoundBatch) {
        if self.draining_emitters.is_empty() {
            return;
        }
        let passes = i32::try_from(ticks).unwrap_or(i32::MAX);
        let draining = std::mem::take(&mut self.draining_emitters);
        for mut d in draining {
            if self.emitter_active(d.owner) {
                d.grace = WWISE_EMITTER_IDLE_GRACE;
                self.draining_emitters.push(d);
                continue;
            }
            d.grace = d.grace.saturating_sub(passes);
            if d.grace >= 0 {
                self.draining_emitters.push(d);
                continue;
            }
            batch.push(SoundOp::StopOwner { owner: d.owner, fade_ms: 0.0 });
            self.record(None, None, SilenceReason::Retired, format!("emitter {} unregistered: its posts drained and its idle grace ran out (h2amp-completion.md)", d.owner));
        }
    }

    /// Halo 4 / H2AMP: release the emitter of each loop (an attachment's
    /// or an effect run's slot) that no longer has a Wwise loop (its stop
    /// ran out with the record alive: `0x140212350` case 5 releases the
    /// game object once its posts are done; a deleted record's was released
    /// by [`Self::delete_attachment_loop_records`]) and unregister the released ones whose posts ended and
    /// whose idle grace ran out ([`Self::drain_emitters`]'s rule;
    /// `sound_wwise_emitters`).
    fn drain_loop_emitters(&mut self, ticks: u64, batch: &mut SoundBatch) {
        use crate::sound::sound_wwise_emitters::LoopUse;
        let (owners, live) = (&self.owners, &self.live);
        // A key's loops: none left is a deleted record; only a loop held by
        // its still-closed gate (its `out` drained, the stopping loop
        // pruned) is H4 `0x140212350` case 5's release with the record
        // alive (`0x14034B6C0(+28, 1, 1)`); a held loop whose gate opened
        // this update keeps its game object (case 5 tests audibility
        // first). `sound_wwise_emitters` module doc.
        let use_of = |id: OwnerId, producer: ProducerKind, ordinal: u32, run: u32| {
            let Some(owner) = owners.iter().find(|o| o.id == id) else { return LoopUse::Gone };
            let mut mine = owner.wwise_loops.iter().flatten().filter(|l| l.producer == producer && l.ordinal == ordinal && wwise_loop_run(l) == run).peekable();
            if mine.peek().is_none() {
                return LoopUse::Gone;
            }
            let held = |l: &WwiseLoop| l.waiting && !l.stopping && l.producer == ProducerKind::Attachment && owner.planned.attachments.iter().find(|a| u32::from(a.ordinal) == l.ordinal).is_some_and(|a| attachment_gate(owner, a).is_some());
            if mine.all(held) { LoopUse::Held } else { LoopUse::Live }
        };
        let gone = self.wwise_emitters.sweep(ticks, WWISE_EMITTER_IDLE_GRACE, use_of, |request| live.contains_key(&request));
        for emitter in gone {
            batch.push(SoundOp::StopOwner { owner: emitter, fade_ms: 0.0 });
            self.slots.free(emitter);
            self.record(None, None, SilenceReason::Retired, format!("loop emitter {emitter} unregistered: its loop ended, its posts drained and its idle grace ran out (H4 0x140206400)"));
        }
    }

    /// Free the slots of stopped loops whose requests have all ended.
    /// Owners are never compacted: a request names its owner by position.
    fn prune_finished_loops(&mut self) {
        // An external binding lives as long as its request.
        let live = &self.live;
        self.external_sources.retain(|request, _| live.contains_key(request));
        // Halo 2: stopping members whose record lives on with the shared
        // loop (`sound_combined_halo2::h2_keeps_stopping_member`).
        let kept: HashSet<(usize, usize)> = self.h2_kept_stopping_members();
        for (index, owner) in self.owners.iter_mut().enumerate() {
            for (s, slot) in owner.loops.iter_mut().enumerate() {
                // A loop stopped while its start gate held it never started.
                // A combined loop's member never ran its controller; it
                // leaves with its stop unless its record is kept while the
                // shared loop plays out.
                if slot.as_ref().is_some_and(|l| l.stopping && (l.waiting.is_some() || (l.combined == Combined::Member && !kept.contains(&(index, s))) || l.controller.is_finished())) {
                    *slot = None;
                }
            }
            for slot in &mut owner.wwise_loops {
                if slot.as_ref().is_some_and(|l| l.stopping && l.playing.is_none() && l.stopping_post.is_none()) {
                    *slot = None;
                }
            }
        }
    }

    /// Reach: the listener's transmission filter pairs as slewed this step
    /// (obstruction and occlusion, each a cutoff in Hz and a gain in dB;
    /// reach-reverb-device.md #5). The mixer's clean/filtered split reads
    /// them; `None` for the other titles and before the first update.
    pub fn transmission_filters(&self) -> Option<crate::sound::sound_environment_definitions::FilterPairs> {
        self.environment.filters.as_ref().map(|f| f.pairs)
    }

    /// Take the session's feedback, in order.
    pub fn feedback(&mut self, events: &[PlaybackFeedback]) -> SoundBatch {
        let mut batch = self.batch();
        let mut cue_cancel_resolved = false;
        for f in events {
            let Some(request) = f.request() else {
                match f {
                    PlaybackFeedback::MediaFailed { media, reason, detail } => {
                        self.media_pending.remove(media);
                        // A held one-shot of a failed recording never plays.
                        let (failed, still): (Vec<HeldStart>, Vec<HeldStart>) = std::mem::take(&mut self.held).into_iter().partition(|h| h.piece.media == *media);
                        self.held = still;
                        for h in failed {
                            self.record(Some(h.role), Some(h.request), *reason, format!("{}: {detail}", h.live.sound.path));
                        }
                        self.media_failed(*media, *reason, detail);
                    }
                    PlaybackFeedback::MediaReady { media, .. } => self.media_ready(*media, &mut batch),
                    _ => {}
                }
                continue;
            };
            if request.world != self.id {
                self.ignored_feedback += 1;
                continue;
            }
            if let PlaybackFeedback::Pending { media, .. } = f {
                self.media_waiters.entry(*media).or_default().insert(request);
                self.media_pending.insert(*media);
                // Readiness before admission: a pending request holds no
                // channel (reach-impulses.md #6; reach-channels.md "A
                // pending higher-priority request left the incumbent
                // playing"); it asks again when the recording is ready.
                if !self.is_wwise()
                    && let Some(r) = self.live.get_mut(&request)
                    && !r.started
                    && !r.cancel_before_start
                {
                    r.awaiting = Some(*media);
                    if r.channel {
                        r.channel = false;
                        self.admission.release(request.serial);
                    }
                }
            }
            self.delayed_post_feedback(f);
            if matches!(f, PlaybackFeedback::WwisePosted { .. })
                && let Some(post) = self.wwise_posts.get_mut(&request)
            {
                post.posted = true;
            }
            // An ended request frees its logical channel, whether or not the
            // world still tracks it (a cancelled one-shot's late `Ended`); a
            // stale id frees nothing (h3-capacity.md).
            if matches!(f, PlaybackFeedback::Ended { .. }) {
                self.admission.release(request.serial);
            }
            let Some(live) = self.live.get_mut(&request) else {
                // A late completion for a request this world already
                // retired: cleanup only, never a successor (spec §3.2).
                self.ignored_feedback += 1;
                continue;
            };
            cue_cancel_resolved |= live.cancel_before_start && matches!(f, PlaybackFeedback::PieceStarted { .. } | PlaybackFeedback::Ended { .. });
            if matches!(f, PlaybackFeedback::PieceStarted { .. }) {
                live.started = true;
                live.cancel_before_start = false;
            }
            let kind = live.kind.clone();
            let role = live.role;
            let cancel_before_start = live.cancel_before_start;
            if !live.retired
                && let PlaybackFeedback::PieceStarted { generation, seq, .. } = f
                && let Some((sound, pitch_range)) = self.loop_controller_mut(&kind, request).and_then(|controller| controller.track_piece_definition(request, *generation, *seq))
                && let Some(live) = self.live.get_mut(&request)
            {
                // The definition changes with the component: its distances,
                // cones and class can differ from the intro or body that
                // originally acquired this channel.
                live.sound = sound;
                live.pitch_range = Some(pitch_range);
            }
            match kind {
                RequestKind::Loop { owner, slot } => self.drive_loop(owner, slot, LoopDrive::Feedback(f), &mut batch),
                RequestKind::Background => {
                    // The ambience handle that owns the request; a stopped
                    // handle's requests just end.
                    let owner = self.environment.backgrounds.iter().position(|(_, voice)| match voice {
                        BackgroundVoice::Classic(controller) => controller.owns(request),
                        BackgroundVoice::Wwise { playing, .. } => *playing == Some(request),
                        BackgroundVoice::Silent => false,
                    });
                    if let Some(i) = owner {
                        let id = self.environment.backgrounds[i].0;
                        let mut emits = Vec::new();
                        let mut repost = None;
                        let scale = self.background_scale(id).unwrap_or(1.0);
                        {
                            let plan = Arc::clone(&self.plan);
                            match &mut self.environment.backgrounds[i].1 {
                                BackgroundVoice::Classic(controller) => {
                                    controller.set_marker_counter(self.marker_counter);
                                    let mut ctx = LoopContext {
                                        game: plan.game,
                                        now: self.now,
                                        tick_rate: self.tick_rate,
                                        scale,
                                        alternate: false,
                                        sounds: &*plan,
                                        requests: &mut self.requests,
                                        settings: &self.settings,
                                        shared_histories: SharedHistories::lend(plan.rules, &mut self.shared),
                    shared_random: world_random_for(plan.rules, &mut self.world_random),
                    promotions: Some(&mut self.promotions),
                    track_sound_gate: None,
                                    };
                                    controller.feedback(f, &mut ctx, &mut emits);
                                }
                                BackgroundVoice::Wwise { playing, sound, fallback, role, .. } => {
                                    if let PlaybackFeedback::Ended { reason, .. } = f {
                                        *playing = None;
                                        // An unknown event: its fallback, once.
                                        if *reason == SilenceReason::UnknownEvent
                                            && let Some(event) = fallback.take()
                                        {
                                            repost = Some((Arc::clone(sound), event, *role));
                                        }
                                    }
                                }
                                BackgroundVoice::Silent => {}
                            }
                        }
                        background_emits(self, id, emits, &mut batch);
                        if let Some((sound, event, role)) = repost {
                            let detail = format!("{}: background event unknown; posting the fallback event `{event}` once", sound.path);
                            let retried = post_background(self, &sound, event, role, true, &mut batch);
                            let gain_db = crate::sound::sound_environment_state::gain_to_db(self.environment.ambience.gain_of(id).unwrap_or(1.0));
                            if gain_db != 0.0 {
                                batch.push(SoundOp::SetGain { request: retried, gain_db, ramp_ms: 0.0, curve: None });
                            }
                            if let Some((_, BackgroundVoice::Wwise { playing, .. })) = self.environment.backgrounds.iter_mut().find(|(h, _)| *h == id) {
                                *playing = Some(retried);
                            }
                            self.record(Some(role), Some(retried), SilenceReason::UnknownEvent, detail);
                        }
                    }
                }
                RequestKind::Impulse { .. } => {}
            }
            if let PlaybackFeedback::Ended { reason, .. } = f {
                self.live.remove(&request);
                self.external_sources.remove(&request);
                self.media_waiters.retain(|_, waiters| {
                    waiters.remove(&request);
                    !waiters.is_empty()
                });
                if !reason.is_ordinary() || *reason == SilenceReason::Cancelled {
                    self.record(Some(role), Some(request), *reason, String::new());
                }
                if let Some(post) = self.wwise_posts.remove(&request)
                    && !cancel_before_start
                {
                    self.wwise_post_ended(request, post, *reason, &mut batch);
                }
            }
        }
        if cue_cancel_resolved {
            self.retry_held_admission(|h| h.cancel_wait, &mut batch);
        }
        self.prune_finished_loops();
        batch
    }

    /// A recording failed (`PlaybackFeedback::MediaFailed`, which names no
    /// request): record the outcome against every role that used it, the
    /// live requests that reported waiting on it and those whose sound
    /// holds it (classic-language.md #4: the failure keeps its tag and
    /// owner), each role once. With no user left (every request already
    /// ended) it is recorded without one, as before.
    fn media_failed(&mut self, media: MediaId, reason: SilenceReason, detail: &str) {
        let mut users: Vec<(RoleId, RequestId)> = Vec::new();
        let waiting = self.media_waiters.remove(&media).unwrap_or_default();
        for (request, live) in &self.live {
            if waiting.contains(request) || live.sound.media.iter().any(|m| m.id == media) {
                users.push((live.role, *request));
            }
        }
        users.sort_by_key(|(_, request)| request.serial);
        let mut seen: HashSet<RoleId> = HashSet::new();
        users.retain(|(role, _)| seen.insert(*role));
        if users.is_empty() {
            self.record(None, None, reason, format!("{media}: {detail}"));
            return;
        }
        for (role, request) in users {
            let label = self.live.get(&request).map(|l| l.sound.path.clone()).unwrap_or_default();
            self.record(Some(role), Some(request), reason, format!("{media} ({label}): {detail}"));
        }
    }

    /// Halo 4 and H2AMP play through Wwise.
    fn is_wwise(&self) -> bool {
        self.plan.rules.wwise
    }

    /// A new owner's Wwise registration: its `player_type` switch, set when
    /// the owner is known (native.md §2: H4 `0x14034B210` / H2AMP
    /// `0x1403483C0` set `player` or `non_player` per emitter;
    /// wwise-runtime.md §3: 59 H4 switch containers follow it).
    fn register_wwise_owner(&mut self, index: usize, batch: &mut SoundBatch) {
        if !self.is_wwise() {
            return;
        }
        if let Some(op) = self.player_switch(index) {
            batch.push(op);
        }
    }

    /// Give a Wwise loop its own game object the first time it posts
    /// (`sound_wwise_emitters`; H4 `0x140212350` → `0x140348980`, H2AMP
    /// `0x14020E020` → `0x140345BC0`): an id from the world's slots, its
    /// `player_type` switch (set at registration, H4 `0x140348690`, from
    /// [`Self::loop_is_player`]), then an attachment's `Sound RTPCs`
    /// values computed while it had none (the game sends them every update).
    fn bind_loop_emitter(&mut self, index: usize, producer: ProducerKind, ordinal: u32, run: u32, batch: &mut SoundBatch) {
        let Some(owner) = self.owners.get(index).map(|o| o.id) else { return };
        let (world, slots) = (self.id, &mut self.slots);
        let Some(emitter) = self.wwise_emitters.bind(owner, producer, ordinal, run, || slots.allocate(world)) else { return };
        let player = self.loop_is_player(index, producer, ordinal);
        // The game object keeps the playerness it was registered with (H4
        // `0x140348690`: `+8` bit `0x2`): the playerness-change release
        // compares against it (`sound_wwise_emitters`).
        self.wwise_emitters.note_player(emitter, player);
        batch.push(SoundOp::SetSwitch { owner: emitter, group: wwise_short_id("player_type"), value: wwise_short_id(if player { "player" } else { "non_player" }) });
        batch.ops.extend(self.wwise_emitters.replay(owner, producer, ordinal, run));
    }

    /// The run of the Wwise loop a post starts or stops (`slot`: its
    /// [`WwisePost::wwise_loop`]), for its emitter's key; `None` for a post
    /// that is no loop's.
    fn post_loop_run(&self, owner: usize, slot: Option<usize>) -> Option<u32> {
        let slot = slot?;
        Some(self.owners.get(owner).and_then(|o| o.wwise_loops.get(slot)).and_then(Option::as_ref).map_or(crate::sound::sound_wwise_emitters::ATTACHMENT_RUN, wwise_loop_run))
    }

    /// Whether a loop's own emitter is a player (H4 `0x140204BC0`, H2AMP
    /// `0x140200800`; [`crate::sound::sound_wwise_emitters::loop_emitter_is_player`]):
    /// the update passes the owner only for an object record (an
    /// attachment's loop), `NONE` for an effect's, and the loop
    /// definition's `Use vehicle parent for playerness`.
    fn loop_is_player(&self, index: usize, producer: ProducerKind, ordinal: u32) -> bool {
        let flag = self.owners.get(index).and_then(|o| o.wwise_loops.iter().flatten().find(|l| l.producer == producer && l.ordinal == ordinal)).is_some_and(|l| l.looping.flags.use_vehicle_parent_for_playerness);
        let owner = (producer != ProducerKind::Effect).then_some(index);
        crate::sound::sound_wwise_emitters::loop_emitter_is_player(&WorldPlayerness(self), owner, flag)
    }

    /// An owner's `player_type` switch.
    fn player_switch(&self, index: usize) -> Option<SoundOp> {
        let owner = self.owners.get(index)?;
        let value = if self.is_player(index) { "player" } else { "non_player" };
        Some(SoundOp::SetSwitch { owner: owner.id, group: wwise_short_id("player_type"), value: wwise_short_id(value) })
    }

    /// Whether an owner is the player-controlled unit: only the unit the
    /// "Player controlled" toggle describes (the standalone preview's root,
    /// when it is a unit) is a player; scenery, devices, effects, children
    /// and placed level objects stay `non_player` (wwise-routing.md #1: the
    /// player event needs a player name and a player emitter).
    fn is_player(&self, index: usize) -> bool {
        let Some(owner) = self.owners.get(index) else { return false };
        self.settings.player_controlled && owner.is_opened() && self.is_unit(owner)
    }

    /// Whether an owner is the first-person view's own object: only the
    /// standalone root, under the "First person" preview override
    /// ([`SoundSettings::first_person`]); placed level objects, children
    /// and effects are seen from the preview camera.
    fn is_first_person(&self, index: usize) -> bool {
        let Some(owner) = self.owners.get(index) else { return false };
        self.settings.first_person && owner.is_opened()
    }

    /// Whether owner `index` is of object type `kind`.
    fn owner_is(&self, index: usize, kind: ObjectType) -> bool {
        self.owners.get(index).is_some_and(|o| o.planned.kind == Some(kind))
    }

    /// The object impulse's first-person bit on owner `index` (H4
    /// `0x140204BC0(object, 1)`, H2AMP `0x140200800`;
    /// [`crate::sound::sound_combiners::impulse_first_person`]): a
    /// combiner's pick 0; a vehicle its vehicle parent's seat query; any
    /// other object whether the local player's unit is it, under it or
    /// above it (`0x140E464D0` either way round:
    /// [`Self::related_to_local_player_unit`]). The camera does not enter
    /// it. The vehicle parent's seat query is
    /// [`Self::local_player_seated_in`].
    fn impulse_first_person_of(&self, index: usize, combiner: bool) -> bool {
        use crate::sound::sound_combiners::{FirstPersonInputs, impulse_first_person};
        let parent = self.carrier(index);
        let inputs = FirstPersonInputs {
            object_is_vehicle: self.owner_is(index, ObjectType::Vehicle),
            parent_is_vehicle: parent.is_some_and(|p| self.owner_is(p, ObjectType::Vehicle)),
            parent_vehicle_says_first_person: parent.is_some_and(|p| self.local_player_seated_in(p)),
            related_to_local_player_unit: self.related_to_local_player_unit(index),
        };
        impulse_first_person(combiner, inputs)
    }

    /// Whether owner `index` is a local player's unit, one of its ancestors
    /// or one of its descendants (H4 `0x140204BC0` asks `0x140E464D0`,
    /// H2AMP `0x140200800` asks `0x140E455A0`, both ways round, for each of
    /// the four local players' units; `(a, b)` is true when `a` is `b` or
    /// one of `b`'s ancestors through `+36`). The preview's one local
    /// player's unit is the one the "Player controlled" toggle makes
    /// ([`Self::is_player`]): the standalone root when it is a biped or a
    /// giant, so the root and every owner under it; for a root vehicle, the
    /// driver [`Self::player_driven_vehicle`] stands for, whose only
    /// ancestor is that vehicle and who has no descendant among the
    /// owners, so the vehicle alone (its turret and other children are the
    /// driver's siblings, neither its ancestors nor its descendants).
    fn related_to_local_player_unit(&self, index: usize) -> bool {
        let Some(root) = self.owners.iter().position(|o| o.present && o.is_opened()) else { return false };
        if !self.is_player(root) {
            return false;
        }
        if self.player_driven_vehicle() == Some(root) {
            return index == root;
        }
        let mut at = Some(index);
        for _ in 0..PARENT_STEPS {
            match at {
                Some(above) if above == root => return true,
                Some(below) => at = self.carrier(below),
                None => return false,
            }
        }
        false
    }

    /// The vehicle seat query's `isPlayerInVehicle` answer for vehicle
    /// owner `vehicle` (H4 `0x140F20770`, H2AMP `0x140F1F680`, the call in
    /// `0x140204BC0` / `0x140200800`): the seat walk (`0x140E6B550` /
    /// `0x140E6BED0`, decompiled; `sound_combiners::vehicle_seat_query`)
    /// finds a seated unit whose player (`+1180`) is a local user's
    /// (`0x140204D10`). The impulse reads only this output
    /// (`isAnybodyInVehicle` is discarded there; it is the vehicle's
    /// emitter rule, [`Self::owner_has_emitter`]). The preview's seats are
    /// [`Self::seat_nodes`]: its one seated local player is the driver the
    /// "Player controlled" toggle stands for in the root vehicle.
    fn local_player_seated_in(&self, vehicle: usize) -> bool {
        self.owner_is(vehicle, ObjectType::Vehicle) && self.seat_query(vehicle).player
    }

    /// Where the object impulse places a post of `sound` on owner `index`
    /// ([`ImpulsePlacement`]; `sound_combiners` module note): location bit
    /// 0 from the located sound (a combiner's entry 0, else the posted
    /// sound: `ignore node transform`, and H2AMP's two event ids;
    /// `impulse_world_point`), slot 0's biped raise (`impulse_raise`) and
    /// the first-person bit ([`Self::impulse_first_person_of`]). Location
    /// bit 0 with a producer point other than `(0, 0, 0)` (an animation
    /// cue's marker: the game takes the marker's node-local point as a
    /// world point) has no place the preview can reproduce: the post stays
    /// on its marker and that is recorded once. Other titles: the default.
    fn object_impulse_placement(&mut self, index: usize, sound: &SoundDefinition, producer: ObjectImpulse, role: RoleId) -> ImpulsePlacement {
        use crate::sound::sound_combiners::{impulse_raise, impulse_world_point};
        let game = self.plan.game;
        if !self.plan.rules.object_impulse_traced {
            return ImpulsePlacement::default();
        }
        let located_world = if producer.combiner { producer.entry_world_point } else { impulse_world_point(game, sound.flags.ignore_node_transform, sound.events.event.as_deref()) };
        let world_point = match (located_world, producer.origin_point) {
            (true, true) => Some([0.0; 3]),
            (true, false) => {
                self.record_owner_once(
                    index,
                    format!("impulse-world-point:{}", sound.path.to_ascii_lowercase()),
                    Some(role),
                    SilenceReason::UnsupportedVersion,
                    format!("{}: the sound ignores the node transform, so the object impulse takes its producer's node-local point as a world point (H4 0x14020D140, H2AMP 0x140208DD0); the preview has no node-local point and plays it on its marker", sound.path),
                );
                None
            }
            (false, _) => None,
        };
        let kind = self.owner_is(index, ObjectType::Biped).then_some(ObjectType::Biped);
        ImpulsePlacement { world_point, raise: impulse_raise(game, kind), first_person: Some(self.impulse_first_person_of(index, producer.combiner)) }
    }

    /// Whether a one-shot effect sound part on owner `index` goes through
    /// the object impulse (Halo 4 / H2AMP `event_generate_part`, H4
    /// `0x14037A7B0` at `0x14037BB2F`, H2AMP `0x140377950` at
    /// `0x140378CCF`, disassembled: Hex-Rays fails on both): a `snd!` part
    /// of an effect on an object (effect `+0x2C` not `NONE`) whose part is
    /// not dispatched in world space (the caller H4 `0x14037BCC0` passes
    /// part flag `never attached to object` at `0x14037C27F`, and sets it
    /// after `offset origin away from geometry (lights)` at `0x14037C308`;
    /// [`crate::sound::game_sound::EffectSound::world_space`]) posts on the
    /// object's emitter (`+604`) when it has one (H4 `0x1402047D0`, H2AMP
    /// `0x140200410`), else through the object impulse with the location's
    /// node (the marker) and its node-local point and forward. So an
    /// owner without an emitter (`owner_has_emitter`: every type but a
    /// living biped, a readied weapon and an occupied vehicle) takes the
    /// impulse's placement; an owner with no object type is left as
    /// before. (The `sound only plays in killcam` part and the effect's
    /// runtime bit `+4` `0x80000` gates there are not this choice.)
    fn effect_part_object_impulse(&self, index: usize, world_space: bool) -> Option<ObjectImpulse> {
        if world_space || !self.plan.rules.object_impulse_traced {
            return None;
        }
        (self.owner_has_emitter(index) == Some(false)).then_some(ObjectImpulse { combiner: false, origin_point: false, entry_world_point: false })
    }

    /// An owner's animation channel's `(left, right)` arm-sound bits: a
    /// first-person dual-wielded weapon's own side
    /// ([`SoundSettings::first_person_arm`]); every other channel allows
    /// neither (Ares `first_person_weapons.cpp:2205-2215`).
    fn arm_sounds(&self, index: usize) -> (bool, bool) {
        if self.is_first_person(index) { self.settings.first_person_arm.allowed() } else { (false, false) }
    }

    /// Whether the listener is underwater this step
    /// ([`listener_underwater`]), for the inspector.
    pub fn listener_is_underwater(&self) -> bool {
        self.underwater
    }

    /// The event a Wwise sound posts and its fallback: the `player event`
    /// for the player-controlled unit when the sound has one (the ordinary
    /// event is not redirected to it otherwise: h4-sprint.md), else the
    /// `event`; the `fallback event` only when the session reports the first
    /// unknown, or when the sound names no other.
    ///
    /// The external branch uses the primary `Event Name` only with
    /// `override external source event` and a nonzero event ID. Otherwise
    /// it uses the supplied 2D or 3D event. It reads neither the player
    /// event nor the fallback (H4 `0x140205150` → `0x14034A990`;
    /// H2AMP `0x140200D90` → `0x140347B40`).
    fn wwise_events(&self, sound: &SoundDefinition, player: bool, external: Option<ExternalVoiceEmitter>) -> (Option<String>, Option<String>) {
        let events = &sound.events;
        if let Some(emitter) = external {
            return (events.external_voice_event(emitter).map(str::to_owned), None);
        }
        let primary = if player {
            events.player_event.clone().or_else(|| events.event.clone())
        } else {
            events.event.clone()
        };
        match primary {
            Some(primary) => {
                let fallback = events.fallback_event.clone().filter(|f| !f.eq_ignore_ascii_case(&primary));
                (Some(primary), fallback)
            }
            None => (events.fallback_event.clone(), None),
        }
    }

    /// Post a normal Wwise event on an emitter, including loop starts and
    /// stops. `None` (recorded) when the sound names no event.
    #[allow(clippy::too_many_arguments)]
    fn post_sound(&mut self, index: usize, sound: &Arc<SoundDefinition>, marker: Option<u16>, at: TickTime, role: RoleId, occurrence: Option<OccurrenceId>, persistent: bool, wwise_loop: Option<usize>, batch: &mut SoundBatch) -> Option<RequestId> {
        let (event, fallback) = self.wwise_events(sound, self.is_player(index), None);
        let Some(event) = event else {
            self.record(Some(role), None, SilenceReason::UnknownEvent, format!("{}: names no Wwise event", sound.path));
            return None;
        };
        let post = WwisePost { owner: index, marker, role, occurrence, sound: Arc::clone(sound), fallback, persistent, wwise_loop, external: None, event: String::new(), posted: false, delayed: false, stop: false, placement: ImpulsePlacement::default(), emitter: None };
        Some(self.post_event(post, event, at, batch))
    }

    /// Post a queued object or world-space impulse (H4 `0x1400D0EC0`,
    /// H2AMP `0x1400CDBD0`). The external flag selects the raw voice post
    /// before checking the descriptor; a missing descriptor does not fall
    /// through to the ordinary post. World-space effects (H4 `0x14037BC78`,
    /// H2AMP `0x140378E18`) have no object on their emitter (`+0x10` = −1),
    /// selecting the 2D voice event.
    #[allow(clippy::too_many_arguments)]
    fn post_impulse(&mut self, index: usize, sound: &Arc<SoundDefinition>, marker: Option<u16>, at: TickTime, role: RoleId, occurrence: Option<OccurrenceId>, mut placement: ImpulsePlacement, detached: bool, batch: &mut SoundBatch) -> Option<RequestId> {
        let external = if sound.events.external_source { Some(self.external_binding(sound, role)?) } else { None };
        let emitter = external.as_ref().map(|_| if detached { ExternalVoiceEmitter::Detached } else { ExternalVoiceEmitter::Attached });
        let (event, fallback) = self.wwise_events(sound, self.is_player(index), emitter);
        let Some(event) = event else {
            self.record(Some(role), None, SilenceReason::UnknownEvent, format!("{}: names no Wwise event", sound.path));
            return None;
        };
        if detached {
            // Resolve the effect location at onset, so any repost uses the
            // same point. Keep the owner and role for bookkeeping.
            placement.world_point.get_or_insert_with(|| Self::owner_point(&self.owners[index], marker));
        }
        let post = WwisePost { owner: index, marker, role, occurrence, sound: Arc::clone(sound), fallback, persistent: false, wwise_loop: None, external, event: String::new(), posted: false, delayed: false, stop: false, placement, emitter: None };
        Some(self.post_event(post, event, at, batch))
    }

    /// The external source an `is external source` sound binds
    /// (external-tags.md §2–§4): its `deterministic event info` row 0, the
    /// variant an impulse carries when no producer hands it a selection
    /// \[traced: H4 `0x140209B70` / H2AMP `0x140205800` copy the selection's
    /// second byte when `0x140468A40` / `0x140473030` accept it. Without
    /// one they write `0xFFFF` at request `+168` and 0 at `+170`; dispatch
    /// reads the row from `+170` at `0x1400D10EF` / `0x1400CDDE0`\];
    /// the dialogue system, the producer that hands one, does not run in
    /// the preview. The row's file id is the postprocess's case-preserving
    /// FNV-1 32 (`ExternalVoiceVariant::file_id`, H4 `0x1403472B0`), cookie
    /// `external_voice`, codec 4. `None` (recorded `MissingMedia`) when row
    /// 0 has no usable voice descriptor.
    fn external_binding(&mut self, sound: &SoundDefinition, role: RoleId) -> Option<ExternalSourceBinding> {
        let binding = sound.events.external_voice_binding(0);
        if binding.is_none() {
            self.record(Some(role), None, SilenceReason::MissingMedia, format!("{}: external voice variant 0 has no usable voice path or file ID (external-tags.md)", sound.path));
        }
        binding
    }

    /// Emit one `PostEvent` and remember it. The post carries the external
    /// source `post` binds (`SoundOp::PostEvent::external`), which also stays
    /// readable from [`Self::external_source`] while the request lives.
    fn post_event(&mut self, post: WwisePost, event: String, at: TickTime, batch: &mut SoundBatch) -> RequestId {
        let mut post = post;
        post.event.clone_from(&event);
        let request = self.requests.allocate();
        // World-space posts stay at the resolved point; slot 0's raise
        // follows the placed point either way (`ImpulsePlacement`).
        let placement = post.placement;
        let (kind, position) = match placement.world_point {
            Some(point) => (RequestKind::Impulse { owner: None, marker: None }, add3(point, placement.raise)),
            None => {
                let kind = RequestKind::Impulse { owner: Some(post.owner), marker: post.marker };
                let position = add3(self.request_position(&kind, post.marker, None), placement.raise);
                (kind, position)
            }
        };
        // Wwise attenuates and virtualizes on its own (wwise-runtime.md §5,
        // §6): the classic audibility cut does not drop a post.
        let hint = VoiceHint { first_person: placement.first_person, ..VoiceHint::default() };
        let (spatial, _, _) = self.place_traced(&post.sound, position, &kind, post.marker, None, hint);
        let voice = VoiceParams {
            bus: Bus::Scene,
            class: post.sound.class,
            // Halo 4 / H2AMP limit and prioritize inside Wwise; their legacy
            // class fields are not a proven middleware limit (classic.md §4).
            priority: 0,
            spatial,
            max_lateness_ms: if post.persistent { f32::INFINITY } else { 250.0 },
            persistent: post.persistent,
            // Wwise fades are the runtime's own transitions.
            fade_curve: FadeCurve::Linear,
            sync_group: None,
        };
        let mut live = LiveRequest::new(kind, post.role, Arc::clone(&post.sound), None, position, post.persistent);
        live.occurrence = post.occurrence;
        live.first_person = placement.first_person;
        live.impulse_raise = placement.raise;
        self.live.insert(request, live);
        if let Some(binding) = post.external.clone() {
            self.external_sources.insert(request, binding);
        }
        // The session posts on the role's owner: an attachment loop's own
        // game object when it has one (`sound_wwise_emitters`); the world
        // keeps the true role. A post that names its game object (a
        // fallback or a delayed retry) goes to that one.
        let routed = match post.emitter {
            Some(emitter) => self.wwise_emitters.route_post_on(request, post.role, emitter),
            None => {
                let run = self.post_loop_run(post.owner, post.wwise_loop);
                self.wwise_emitters.route_post(request, post.role, run)
            }
        };
        post.emitter = Some(routed.owner);
        batch.push(SoundOp::PostEvent { request, role: routed, at, event_id: wwise_short_id(&event), event_name: event, voice, external: post.external.clone() });
        self.wwise_posts.insert(request, post);
        request
    }

    /// The retrigger cooldown of a Wwise definition (`use don't play time`,
    /// set by the postprocess above 0.02 s: wwise-routing.md), as the game's
    /// ordinary post (`SoundPostEvent`) applies it to loop `in` / `loop`
    /// and normal impulses \[traced: H4 360 `0x82F816F8`,
    /// H4 MCC `0x140204DF0`, H2AMP `0x140200A30`: with flag `0x800`, `now <=
    /// last + interval` returns 0 at once (no post, no fallback, no delayed
    /// start); otherwise `last = now` before the post, whatever the post
    /// then does; the loop update posts its start through it (H4 360
    /// `0x82F88998`), and a 0 takes the failed-start retry
    /// ([`WwiseLoop::retry`]). A loop's `out` (`SoundPostEventStopEvent`
    /// `0x82F81C20`), the delayed queue's raw posts and the external
    /// impulse branch skip it\]. Whether
    /// the post may go now, stamping `last` when it may. `last` starts at 0
    /// for every definition ([`crate::sound::sound_definitions::event_cooldown_allows`]).
    fn event_cooldown_post(&mut self, sound: &SoundDefinition, at: TickTime) -> bool {
        if !sound.events.cooldown {
            return true;
        }
        let key = TagName::new(&sound.path);
        // H2AMP 0x140200A30: a sound added after synchronization can
        // claim a remaining slot, even if its first post is then blocked.
        if !self.event_slots.contains(&key) {
            if self.event_slots.len() == EVENT_COOLDOWN_SLOTS {
                return true;
            }
            self.event_slots.insert(key.clone());
        }
        let now_s = self.ms(at) / 1000.0;
        if !crate::sound::sound_definitions::event_cooldown_allows(&sound.events, self.event_last_post.get(&key).copied(), now_s) {
            return false;
        }
        self.event_last_post.insert(key, now_s);
        true
    }

    /// Start a Wwise loop: post its first track's `in` event, else its
    /// `loop` event (native.md §2: a presence fallback; a loop with neither
    /// posts nothing and says so).
    ///
    /// An attachment's loop waits for its activity gate first
    /// ([`attachment_gate`]; producer-state.md "H4 and H2AMP": an empty
    /// vehicle posts no event, an occupied one posts `in`); the step's
    /// [`Self::update_wwise_loops`] posts it when the gate opens.
    #[allow(clippy::too_many_arguments)]
    fn start_wwise_loop(&mut self, index: usize, looping: &Arc<LoopingSoundDefinition>, ordinal: u32, producer: ProducerKind, marker: Option<u16>, effect: Option<EffectSlot>, batch: &mut SoundBatch) {
        let Some(owner) = self.owners.get_mut(index) else { return };
        let owner_id = owner.id;
        let gate = {
            let view: &WorldOwner = owner;
            if producer == ProducerKind::Attachment { view.planned.attachments.iter().find(|a| u32::from(a.ordinal) == ordinal).and_then(|a| attachment_gate(view, a)) } else { None }
        };
        let l = WwiseLoop { ordinal, producer, looping: Arc::clone(looping), marker, effect, playing: None, stopping_post: None, stopping: false, sent: None, waiting: gate.is_some(), retry: None, retry_armed_at: 0, failures: 0, player_object: false, restart_wait: 0 };
        let slot = add_wwise_loop(owner, l);
        if let Some(name) = gate {
            let role = self.role(owner_id, producer, ordinal, 0);
            self.record_owner_once(
                index,
                format!("gate:{producer:?}:{ordinal}:{}", SilenceReason::InputUnavailable.label()),
                Some(role),
                SilenceReason::InputUnavailable,
                format!("{}: `{name}` is inactive; no event until it is supplied (producer-state.md \"H4 and H2AMP\")", looping.path),
            );
            return;
        }
        self.post_wwise_start(index, slot, batch);
    }

    /// Post a Wwise loop slot's start: its first track's `in` event, else
    /// its `loop` event (native.md §2).
    fn post_wwise_start(&mut self, index: usize, slot: usize, batch: &mut SoundBatch) {
        let Some(owner) = self.owners.get(index) else { return };
        let owner_id = owner.id;
        let Some(Some(l)) = owner.wwise_loops.get(slot) else { return };
        let (looping, producer, ordinal, marker, run) = (Arc::clone(&l.looping), l.producer, l.ordinal, l.marker, wwise_loop_run(l));
        let start = looping.tracks.first().and_then(|t| t.r#in.clone().or_else(|| t.r#loop.clone()));
        let role = self.role(owner_id, producer, ordinal, 0);
        let Some(path) = start else {
            self.record(Some(role), None, SilenceReason::NoTrigger, format!("{}: track 0 has no `in` or `loop` event (native.md §2)", looping.path));
            self.finish_wwise_loop(index, slot);
            return;
        };
        let Some(sound) = self.sound_for(&path) else {
            self.record(Some(role), None, SilenceReason::MissingTag, format!("sound {path}"));
            self.finish_wwise_loop(index, slot);
            return;
        };
        let own = crate::sound::sound_wwise_emitters::has_own_emitter(producer, &looping);
        if own {
            self.bind_loop_emitter(index, producer, ordinal, run, batch);
        }
        // Record flag `0x4000` (H4 `0x140212350`, set when the start posts:
        // `0x140349B10` on `+28`): whether the game object it plays on was
        // registered as a player: the loop's own (as bound), else the
        // owner's, whose registered playerness follows message 42 (traced
        // 2026-12-17: H4 handler `0x140207D40` case `0x2A` →
        // `0x14034B210`, which sets the owner game object's `+8` bit `0x2`
        // through `sub_14034D6D0(+8, 1, player)` and its `player_type`
        // switch; here the owner's switch is [`Self::is_player`]'s, re-sent
        // on a change by [`Self::resend_player_switches`]).
        let player_object = if own { self.wwise_emitters.emitter(owner_id, producer, ordinal, run).and_then(|e| self.wwise_emitters.registered_player(e)).unwrap_or(false) } else { self.is_player(index) };
        // The post's own cooldown, after the game object exists (H4 360
        // `0x82F88998` creates it, then posts through `SoundPostEvent`): a
        // blocked start is a post that returned 0.
        if !self.event_cooldown_post(&sound, self.now) {
            let detail = format!("{}: its start `{path}` is within its don't play time ({} s) of its last post; the post returns 0 (H4 0x140204DF0 / H2AMP 0x140200A30)", looping.path, sound.events.dont_play_time_s);
            self.record(Some(role), None, SilenceReason::GameLimit, detail);
            self.arm_loop_retry(index, slot, true, None, SilenceReason::GameLimit);
            return;
        }
        match self.post_sound(index, &sound, marker, self.now, role, None, true, Some(slot), batch) {
            Some(request) => {
                if let Some(Some(l)) = self.owners.get_mut(index).and_then(|o| o.wwise_loops.get_mut(slot)) {
                    l.playing = Some(request);
                    l.player_object = player_object;
                }
            }
            None => self.finish_wwise_loop(index, slot),
        }
    }

    /// Every live Wwise loop's update (wwise.md "Loop updates";
    /// producer-state.md "H4 and H2AMP": the scale updates go to the same
    /// emitter with transition time 0 and curve 4, without reposting the
    /// start): `looping_scale` from the attachment's primary scale function
    /// (1 without one; an effect loop's 1 or its run's scale A),
    /// `looping_sound_speed` from the owner's speed under `Implicit speed
    /// RPTC` on an attachment's loop only, each only when it changed (the game
    /// sends them every update; a zero-ramp repeat changes nothing). A
    /// reopened loop on a new game object sends all of them again.
    /// What the parameters do is the bank's (an RTPC on the loop's nodes).
    /// Called once per step after the owners' poses and functions are in.
    ///
    /// First, each attachment loop's activity gate ([`attachment_gate`];
    /// producer-state.md "H4 and H2AMP": `empty, 0` no event; `occupied, 0`
    /// the `in` event; `empty, 0` again `looping_scale = 0` and the `out`
    /// event): a held loop whose gate opens posts its start; a playing loop
    /// whose gate closes sends a zero scale, posts its `out` and waits to
    /// start again.
    ///
    /// A loop waiting to retry its start ([`WwiseLoop::retry`]) counts the
    /// step's `ticks` game updates down and posts it when the count runs
    /// out, or, its gate closed by then, waits for the gate (the game's
    /// record in state 2 posts only while it has a source).
    fn update_wwise_loops(&mut self, ticks: u64, batch: &mut SoundBatch) {
        if !self.is_wwise() {
            return;
        }
        let (scale_id, speed_id) = (wwise_short_id("looping_scale"), wwise_short_id("looping_sound_speed"));
        let mut opens = Vec::new();
        let mut closes = Vec::new();
        let mut restarts = Vec::new();
        let mut restart_waits = Vec::new();
        let mut retries = Vec::new();
        for (index, owner) in self.owners.iter().enumerate() {
            if !owner.present {
                continue;
            }
            for (slot, l) in owner.wwise_loops.iter().enumerate() {
                let Some(l) = l else { continue };
                // A loop waiting to retry its start: counted down below;
                // posted from its start when the count runs out, or held by
                // its gate if that has closed meanwhile.
                if let Some(left) = l.retry
                    && !l.stopping
                {
                    if l.retry_armed_at == self.marker_counter {
                        continue;
                    }
                    let open = l.producer != ProducerKind::Attachment || owner.planned.attachments.iter().find(|a| u32::from(a.ordinal) == l.ordinal).is_none_or(|a| attachment_gate(owner, a).is_none());
                    retries.push((index, slot, left, open));
                    continue;
                }
                if l.stopping || l.producer != ProducerKind::Attachment {
                    continue;
                }
                let Some(a) = owner.planned.attachments.iter().find(|a| u32::from(a.ordinal) == l.ordinal) else { continue };
                let open = attachment_gate(owner, a).is_none();
                if l.waiting && l.restart_wait > 0 {
                    // The update between a playerness-change `out` and the
                    // new start (H4 `0x140212350` case 5: state 2, the game
                    // object released), whatever the gate does meanwhile.
                    restart_waits.push((index, slot));
                } else if l.waiting && open {
                    opens.push((index, slot));
                } else if !l.waiting && !open && l.playing.is_some() {
                    closes.push((index, slot));
                } else if !l.waiting && l.playing.is_some() {
                    // The playerness-change release (H4 `0x140212350` case
                    // 4, H2AMP `0x14020E020`; `sound_wwise_emitters` module
                    // doc): an object record on a vehicle whose game object
                    // was registered as a player and that is no longer one.
                    let player_now = crate::sound::sound_wwise_emitters::loop_emitter_is_player(&WorldPlayerness(self), Some(index), l.looping.flags.use_vehicle_parent_for_playerness);
                    if crate::sound::sound_wwise_emitters::playerness_lost(true, self.owner_is(index, ObjectType::Vehicle), l.player_object, player_now) {
                        restarts.push((index, slot));
                    }
                }
            }
        }
        for (index, slot) in restart_waits {
            let Some(owner) = self.owners.get_mut(index) else { continue };
            let id = owner.id;
            let Some(Some(l)) = owner.wwise_loops.get_mut(slot) else { continue };
            l.restart_wait = l.restart_wait.saturating_sub(1);
            let (producer, ordinal, run) = (l.producer, l.ordinal, wwise_loop_run(l));
            // Case 5, the update after the `out` (record flag `0x1000`):
            // the old game object is released now (`0x14034B6C0(+28, 1,
            // 1)`, `+28 = NONE`; H4 `0x140212350`, H2AMP `0x14020E020`),
            // its `out` draining on it; the next update allocates the new
            // one ([`sound_wwise_emitters`] module doc, "Playerness
            // change").
            let live = &self.live;
            self.wwise_emitters.release_for_playerness(id, producer, ordinal, run, WWISE_EMITTER_IDLE_GRACE, |r| live.contains_key(&r));
        }
        // Record flag `0x1000`: the `out` posts on the game object the loop
        // played on (case 4 → 5, this update), the record, still audible,
        // goes back to state 2 and releases that game object at the next
        // update (case 5: `0x14034B6C0(+28, 1, 1)`, or drops the owner's
        // under flag `0x2000`), and the update after that allocates a new
        // one with the new `player_type` and posts the start: two updates
        // after the `out` (H4 `0x140212350`, H2AMP `0x14020E020`). Here the
        // held loop waits one update (`restart_wait`: its game object is
        // released in that update, `restart_waits` above), then its open
        // gate posts the start the update after (`opens`).
        for (index, slot) in restarts {
            let Some(owner) = self.owners.get(index) else { continue };
            let id = owner.id;
            let Some(Some(l)) = owner.wwise_loops.get(slot) else { continue };
            let (producer, ordinal, playing, path) = (l.producer, l.ordinal, l.playing, l.looping.path.clone());
            let held = WwiseLoop { ordinal: l.ordinal, producer: l.producer, looping: Arc::clone(&l.looping), marker: l.marker, effect: None, playing: None, stopping_post: None, stopping: false, sent: None, waiting: true, retry: None, retry_armed_at: 0, failures: 0, player_object: false, restart_wait: 1 };
            let role = self.role(id, producer, ordinal, 0);
            self.record(Some(role), playing, SilenceReason::Cancelled, format!("{path}: no longer a player on a vehicle: `out`, then a new game object (H4 0x140212350 record flag 0x1000)"));
            // The `out` posts on the game object the loop played on; the
            // binding stays until case 5 releases it next update.
            self.stop_wwise_loop(index, slot, false, batch);
            if let Some(owner) = self.owners.get_mut(index) {
                add_wwise_loop(owner, held);
            }
        }
        for (index, slot, left, open) in retries {
            let due = u64::from(left) <= ticks;
            if let Some(Some(l)) = self.owners.get_mut(index).and_then(|o| o.wwise_loops.get_mut(slot)) {
                if !due {
                    l.retry = Some(left - ticks as u32);
                    continue;
                }
                l.retry = None;
                l.sent = None;
                l.waiting = !open;
            }
            if due && open {
                self.post_wwise_start(index, slot, batch);
            }
        }
        for (index, slot) in opens {
            if let Some(Some(l)) = self.owners.get_mut(index).and_then(|o| o.wwise_loops.get_mut(slot)) {
                l.waiting = false;
                l.sent = None;
            }
            self.post_wwise_start(index, slot, batch);
        }
        for (index, slot) in closes {
            let Some(owner) = self.owners.get(index) else { continue };
            let id = owner.id;
            let Some(Some(l)) = owner.wwise_loops.get(slot) else { continue };
            let held = WwiseLoop { ordinal: l.ordinal, producer: l.producer, looping: Arc::clone(&l.looping), marker: l.marker, effect: None, playing: None, stopping_post: None, stopping: false, sent: None, waiting: true, retry: None, retry_armed_at: 0, failures: 0, player_object: false, restart_wait: 0 };
            if l.sent.is_some_and(|s| s.scale.is_some_and(|v| v != 0.0)) {
                batch.push(SoundOp::SetGameParameter { owner: Some(self.wwise_emitters.route(id, l.producer, l.ordinal, wwise_loop_run(l))), parameter: scale_id, value: 0.0, ramp_ms: 0.0 });
            }
            // The record went inactive while its loop plays (H4
            // `0x140212350` / H2AMP `0x14020E020` case 4, the record's
            // activity, H2AMP `0x140202230`, returned 0): its track's `out`
            // posts (`0x1402050D0` / `0x140200D10`), state 5. With no `out`
            // the start is stopped: `StopPlayingID` over
            // [`WWISE_STOP_PLAYING_ID_MS`] on a shared game object
            // (`0x14034C380` / `0x140349530`) or `StopAll`, with no
            // transition, on its own (`0x14034C1F0` / `0x1403493A0`).
            self.stop_wwise_loop(index, slot, false, batch);
            if let Some(owner) = self.owners.get_mut(index) {
                add_wwise_loop(owner, held);
            }
        }
        // Each loop's parameters go to its game object: an attachment
        // loop's own when it has one (`sound_wwise_emitters`), else its
        // owner's.
        let (emitters, effect_scales) = (&self.wwise_emitters, &self.effect_scales);
        for (index, owner) in self.owners.iter_mut().enumerate() {
            if !owner.present {
                continue;
            }
            // The object's velocity magnitude (H4 `0x140212350` case 4:
            // `sqrt(v[34]² + v[35]² + v[36]²)` of the object datum, its
            // linear velocity at `+136`; H2AMP `0x14020E020` the same): the
            // owner's posed motion, the velocity the emitter's Doppler reads
            // too. Not the host's `OwnerPose::speed`, a unit's ground speed
            // for the footstep gait (absent for an in-place animation).
            let speed = owner.velocity.iter().map(|v| v * v).sum::<f32>().sqrt();
            let mut sends = Vec::new();
            for l in owner.wwise_loops.iter().flatten() {
                if l.stopping || l.playing.is_none() {
                    continue;
                }
                let attachment = (l.producer == ProducerKind::Attachment).then(|| owner.planned.attachments.iter().find(|a| u32::from(a.ordinal) == l.ordinal)).flatten();
                // As `loop_inputs`: the function's value. One that is off
                // sends nothing: its record's gate closes the loop.
                // `looping_scale` goes to every record (H4 `0x140212350`
                // case 4, the scale `0x1402065F0` computed): an attachment's
                // scale function, 1 when it names none
                // (`object_get_function_value` `0x140E43910`: string id 0 →
                // 1); an effect loop's 1 unless its row binds scale to an
                // event, then the effect's scale A (`0x140375D30`: row
                // `bind scale to event` `NONE` → 1, else effect `+84`).
                let scale = match (attachment, l.effect) {
                    (Some(a), _) => a.primary.map_or(Some(1.0), |primary| owner.function(primary)),
                    (None, Some(effect)) if effect.event != u16::MAX => Some(effect_scales.get(&EffectKey { owner: index, instance: effect.instance }).copied().unwrap_or(1.0)),
                    (None, _) => Some(1.0),
                }
                .map(|v| v.clamp(0.0, 1.0));
                // `looping_sound_speed` only for a definition flagged
                // `Implicit speed RPTC` on an object record (`+3 == 1`: an
                // attachment's loop; an effect record is type 3): H4
                // `0x140212350` case 4 tests definition flag `0x2000` then
                // the record type; H2AMP `0x14020E020` the same.
                let speed = (l.looping.flags.implicit_speed_rtpc && l.producer == ProducerKind::Attachment).then_some(if speed.is_finite() { speed } else { 0.0 });
                sends.push(WwiseLoopParameters { scale, speed });
            }
            let mut i = 0;
            for l in owner.wwise_loops.iter_mut().flatten() {
                if l.stopping || l.playing.is_none() {
                    continue;
                }
                let Some(now) = sends.get(i).copied() else { break };
                i += 1;
                let before = l.sent;
                let target = emitters.route(owner.id, l.producer, l.ordinal, wwise_loop_run(l));
                if let Some(scale) = now.scale
                    && before.is_none_or(|b| b.scale.is_none_or(|s| (s - scale).abs() > 1e-4))
                {
                    batch.push(SoundOp::SetGameParameter { owner: Some(target), parameter: scale_id, value: scale, ramp_ms: 0.0 });
                }
                if let Some(speed) = now.speed
                    && before.is_none_or(|b| b.speed.is_none_or(|s| (s - speed).abs() > 1e-3))
                {
                    batch.push(SoundOp::SetGameParameter { owner: Some(target), parameter: speed_id, value: speed, ramp_ms: 0.0 });
                }
                l.sent = Some(now);
            }
        }
    }

    /// Mark a Wwise loop done (its slot is freed by the next prune).
    fn finish_wwise_loop(&mut self, index: usize, slot: usize) {
        if let Some(Some(l)) = self.owners.get_mut(index).and_then(|o| o.wwise_loops.get_mut(slot)) {
            l.stopping = true;
        }
    }

    /// Stop a Wwise loop: post its first track's `out` event on the same
    /// emitter (native.md §2, reference +56); the event's own actions stop
    /// what the start played (valhalla-scope.md: the Stop event completes
    /// at dispatch while the targeted voice fades). An effect's end posts
    /// the `out` event whether it expired or was cancelled
    /// (h2amp-sequential.md #5: one stop message either way). `deleted`:
    /// the loop's record is deleted (its owner removed, a reconcile
    /// replacing it: H4 `0x140206400`), which posts no `out`. Without an
    /// `out` event, or with the record deleted, the start post takes the
    /// game's stop of the record's game object
    /// ([`Self::wwise_record_stop_ms`]): every stop intent (an effect's end
    /// or its event's exit, message 32 `0x140205FD0`; the playerness
    /// restart; the gate closing) takes the case-4 stop (H4 `0x140212350`,
    /// H2AMP `0x14020E020`): `StopPlayingID` over
    /// [`WWISE_STOP_PLAYING_ID_MS`] on a shared game object (`0x14034C380` /
    /// `0x140349530`), or `StopAll`, with no transition, on its own
    /// (`0x14034C1F0` / `0x1403493A0`).
    fn stop_wwise_loop(&mut self, index: usize, slot: usize, deleted: bool, batch: &mut SoundBatch) {
        let Some(Some(l)) = self.owners.get(index).and_then(|o| o.wwise_loops.get(slot)) else { return };
        if l.stopping {
            return;
        }
        // A loop waiting to retry its start has nothing playing either.
        let (looping, playing, marker, producer, ordinal, waiting) = (Arc::clone(&l.looping), l.playing, l.marker, l.producer, l.ordinal, l.waiting || (l.retry.is_some() && l.playing.is_none()));
        let owner_id = self.owners[index].id;
        self.finish_wwise_loop(index, slot);
        // Its delayed entries stay ([`DelayedPost`]): the game's stop and
        // record delete touch none (H4 360 `0x82F88998` case 4,
        // `game_looping_sound_delete_internal` `0x82F89A38`).
        if waiting {
            // Held by its gate: nothing was posted, so nothing is stopped.
            return;
        }
        let track = looping.tracks.first();
        let out = track.and_then(|t| t.out.clone()).and_then(|path| self.sound_for(&path));
        let role = self.role(owner_id, producer, ordinal, 1);
        match (deleted, out) {
            (false, Some(sound)) => {
                if let Some(request) = self.post_sound(index, &sound, marker, self.now, role, None, false, Some(slot), batch) {
                    if let Some(post) = self.wwise_posts.get_mut(&request) {
                        post.stop = true;
                    }
                    if let Some(Some(l)) = self.owners.get_mut(index).and_then(|o| o.wwise_loops.get_mut(slot)) {
                        l.stopping_post = Some(request);
                    }
                }
            }
            (deleted, out) => {
                // No `out` (the case-4 stop) or a deleted record: the
                // stop of the record's game object.
                if let Some(request) = playing {
                    let fade_ms = self.wwise_record_stop_ms(request);
                    if !deleted && out.is_none() {
                        let how = if fade_ms > 0.0 { "StopPlayingID over 600 ms on its owner's game object (0x14034C380 / 0x140349530)" } else { "StopAll on its own game object, no transition (0x14034C1F0 / 0x1403493A0)" };
                        self.record(Some(role), playing, SilenceReason::Cancelled, format!("{}: no `out` event; the start post is stopped by {how} (H4 0x140212350 / H2AMP 0x14020E020 case 4)", looping.path));
                    }
                    batch.push(SoundOp::Cancel { request, fade_ms });
                } else if !deleted && out.is_none() {
                    self.record(Some(role), playing, SilenceReason::Cancelled, format!("{}: no `out` event; nothing is playing to stop (H4 0x140212350 / H2AMP 0x14020E020 case 4)", looping.path));
                }
            }
        }
    }

    /// A Wwise post ended: retry its fallback event once when the event was
    /// unknown, and retry the loop it started while the loop is still
    /// wanted ([`WwiseLoop::retry`]).
    ///
    /// A failed start (unknown event or unavailable bank) of a sound with
    /// `delay start if sound bank not loaded` is queued instead
    /// ([`DelayedPost`], retried by [`Self::update_delayed_posts`]); a
    /// loop's start also takes its loop's own retry, since the game's post
    /// returns 0 after queueing (H4 360 `SoundPostEvent` `0x82F816F8`).
    /// Without the flag, a fallback posts at once (wwise.md "Dispatch" 2:
    /// `0x40`, a fallback present), and only its failure is the loop's.
    fn wwise_post_ended(&mut self, request: RequestId, post: WwisePost, reason: SilenceReason, batch: &mut SoundBatch) {
        // The raw external impulse call has no ordinary fallback or
        // delayed queue on failure (H4 `0x14034A990`, H2AMP `0x140347B40`).
        if post.external.is_some() {
            return;
        }
        let present = self.owners.get(post.owner).is_some_and(|o| o.present);
        // A registered post whose media fails later already returned a
        // playing ID, even when the media failure is also BankUnavailable.
        let failed = !post.posted && matches!(reason, SilenceReason::UnknownEvent | SilenceReason::BankUnavailable);
        let unlink = |world: &mut SoundWorld| {
            if let Some(slot) = post.wwise_loop
                && let Some(Some(l)) = world.owners.get_mut(post.owner).and_then(|o| o.wwise_loops.get_mut(slot))
            {
                if l.playing == Some(request) {
                    l.playing = None;
                }
                if l.stopping_post == Some(request) {
                    l.stopping_post = None;
                }
            }
        };
        if post.delayed {
            // A delayed retry: a failure leaves its entry counting down (the
            // feedback cleared the entry's retry). It never became a loop's
            // start: the entry posts on the game object the loop had when
            // it queued, which the loop's own retry has since replaced (H4
            // 360 `UpdateDelayedSounds` `0x82F5EF20` posts on the entry's
            // emitter; `update_potentially_audible_looping_sound`
            // `0x82F88998` keeps only its own post's playing id, `+40`).
            return;
        }
        // Only a start queues (the start gate `0x140204DF0` / `0x140200A30`
        // enqueues on `0x1000`); a stop post's failure takes the fallback at
        // once (`0x1402050D0` / `0x140200D10`, wwise.md "Dispatch" 2 and 4).
        if failed && present && !post.stop && post.sound.events.delay_if_bank_missing && !post.event.is_empty() {
            self.schedule_loop_retry(post.owner, post.wwise_loop, request, failed, reason);
            unlink(self);
            let fallback = post.fallback.clone();
            let detail = format!("{}: `{}` failed ({}); retrying every {DELAYED_POST_RETRY_EVERY} updates for {DELAYED_POST_UPDATES} before the fallback (`delay start if sound bank not loaded`, wwise.md)", post.sound.path, post.event, reason.label());
            self.record(Some(post.role), Some(request), reason, detail);
            self.delayed_posts.push(DelayedPost { post: WwisePost { fallback: None, delayed: true, ..post }, fallback, countdown: DELAYED_POST_UPDATES, pending: None });
            return;
        }
        // A failed post (the event unknown, or its bank not loaded: either
        // way the native post returns no playing id) with a fallback (`0x40`)
        // posts the fallback once, at once (wwise.md "Dispatch" 2 and 4).
        if failed
            && present
            && let Some(fallback) = post.fallback.clone()
        {
            let retry = WwisePost { fallback: None, ..post.clone() };
            let retried = self.post_event(retry, fallback.clone(), self.now, batch);
            self.record(Some(post.role), Some(retried), reason, format!("{}: `{}` failed ({}); posting the fallback event `{fallback}` once", post.sound.path, post.event, reason.label()));
            if let Some(slot) = post.wwise_loop
                && let Some(Some(l)) = self.owners.get_mut(post.owner).and_then(|o| o.wwise_loops.get_mut(slot))
            {
                if l.playing == Some(request) {
                    l.playing = Some(retried);
                } else if l.stopping_post == Some(request) {
                    l.stopping_post = Some(retried);
                }
            }
            return;
        }
        // The loop's start (its primary, or the fallback that replaced it)
        // ended: a still-wanted loop posts it again ([`WwiseLoop::retry`]);
        // an ended one-shot is never replayed (valhalla-package.md #3).
        if present {
            self.schedule_loop_retry(post.owner, post.wwise_loop, request, failed, reason);
        }
        if let Some(slot) = post.wwise_loop
            && let Some(Some(l)) = self.owners.get_mut(post.owner).and_then(|o| o.wwise_loops.get_mut(slot))
        {
            if l.playing == Some(request) {
                // Gone with its owner, or already stopping: nothing to stop.
                l.playing = None;
                l.stopping = true;
            }
            if l.stopping_post == Some(request) {
                l.stopping_post = None;
            }
        }
    }

    /// A Wwise loop's start post `request` ended while its loop (`owner`'s
    /// slot `wwise_loop`) is still wanted: the loop posts its start again
    /// ([`WwiseLoop::retry`]). A post that failed (`reason` an unknown
    /// event or an unavailable bank: the game's native post returned 0,
    /// state 6) takes the backoff of [`loop_retry_wait`]; any other end is
    /// a start that posted and went inactive later (state 4 → 5 → 2), and
    /// its post had zeroed the failures. Nothing for any other post, or a
    /// loop that is stopping.
    fn schedule_loop_retry(&mut self, owner: usize, wwise_loop: Option<usize>, request: RequestId, failed: bool, reason: SilenceReason) {
        let Some(slot) = wwise_loop else { return };
        let Some(Some(l)) = self.owners.get_mut(owner).and_then(|o| o.wwise_loops.get_mut(slot)) else { return };
        if l.stopping || l.playing != Some(request) {
            return;
        }
        l.playing = None;
        self.arm_loop_retry(owner, slot, failed, Some(request), reason);
    }

    /// Arm a wanted Wwise loop's start retry ([`WwiseLoop::retry`]): a
    /// `failed` post (the game's post returned 0, state 6) waits `2 +`
    /// [`loop_retry_wait`] updates, counts a failure and releases the loop's
    /// own game object (case 6, `DeleteSoundEmitter`; a shared one is only
    /// dropped), so the retry posts on a new one; an ended start (state 4 →
    /// 5 → 2) waits 3 updates on the same game object and zeroes the
    /// failures. `request`: the start post, when there was one.
    fn arm_loop_retry(&mut self, owner: usize, slot: usize, failed: bool, request: Option<RequestId>, reason: SilenceReason) {
        let counter = self.marker_counter;
        let Some(o) = self.owners.get_mut(owner) else { return };
        let owner_id = o.id;
        let Some(Some(l)) = o.wwise_loops.get_mut(slot) else { return };
        let updates = if failed {
            let wait = if l.looping.flags.dont_delay_retries { 0 } else { loop_retry_wait(l.failures).max(0) };
            l.failures = l.failures.wrapping_add(1);
            2 + u32::from(wait.unsigned_abs())
        } else {
            l.failures = 0;
            3
        };
        l.retry = Some(updates);
        l.retry_armed_at = counter;
        let (path, producer, ordinal, run) = (l.looping.path.clone(), l.producer, l.ordinal, wwise_loop_run(l));
        if failed {
            let live = &self.live;
            self.wwise_emitters.release_for_retry(owner_id, producer, ordinal, run, WWISE_EMITTER_IDLE_GRACE, |r| live.contains_key(&r));
        }
        let role = self.role(owner_id, producer, ordinal, 0);
        let how = if failed { "failed" } else { "ended" };
        self.record(Some(role), request, reason, format!("{path}: its start {how} ({}) while the loop is wanted; it posts again in {updates} updates (H4 0x140212350 / H2AMP 0x14020E020)", reason.label()));
    }

    /// Drop delayed starts for an owner's replaced animation generations.
    /// Retries already posted are handled by the live-request cancellation.
    fn cancel_delayed_animation_posts(&mut self, owner: OwnerId, generation: u32) {
        self.delayed_posts.retain(|entry| {
            !entry.post.occurrence.is_some_and(|occurrence| {
                occurrence.role.owner == owner && occurrence.role.producer == ProducerKind::Animation && occurrence.generation != generation
            })
        });
    }

    /// Count down the delayed Wwise posts over `ticks` game updates
    /// (wwise.md "Dispatch" 3; H2AMP `0x1403471F0`): each update decrements
    /// the count; while it is positive and the entry's game object exists
    /// ([`Self::emitter_exists`]), a count that is a multiple of
    /// [`DELAYED_POST_RETRY_EVERY`] retries the event on it (one retry in
    /// flight at a time; one that posts ends the entry) and the entry holds
    /// it up ([`Self::hold_emitter`]); a game object that is gone ends the
    /// entry. At zero the stored fallback, if the sound has one, is posted
    /// once on that game object as a raw post (it never queues again: H4
    /// 360 `0x82F5EF20` calls `Sound::PostEvent`, MCC `0x14034A6C0`, which
    /// posts nothing on a game object that is gone) and the entry ends.
    fn update_delayed_posts(&mut self, ticks: u64, batch: &mut SoundBatch) {
        for _ in 0..ticks.min(u64::from(DELAYED_POST_UPDATES.unsigned_abs()) + 1) {
            if self.delayed_posts.is_empty() {
                return;
            }
            let entries = std::mem::take(&mut self.delayed_posts);
            let mut kept = Vec::with_capacity(entries.len());
            for mut entry in entries {
                entry.countdown -= 1;
                let emitter = Self::delayed_emitter(&entry);
                let exists = self.emitter_exists(emitter);
                if entry.countdown > 0 {
                    if !exists {
                        continue;
                    }
                    if entry.pending.is_none() && entry.countdown % DELAYED_POST_RETRY_EVERY == 0 {
                        let event = entry.post.event.clone();
                        entry.pending = Some(self.post_event(entry.post.clone(), event, self.now, batch));
                    }
                    self.hold_emitter(emitter);
                    kept.push(entry);
                    continue;
                }
                let before_fallback = batch.ops.len();
                let fallback = match entry.fallback.take().filter(|_| exists) {
                    Some(fallback) => {
                        let post = WwisePost { delayed: true, fallback: None, ..entry.post.clone() };
                        let posted = self.post_event(post, fallback.clone(), self.now, batch);
                        if entry.pending.is_none() {
                            self.record(
                                Some(entry.post.role),
                                Some(posted),
                                SilenceReason::UnknownEvent,
                                format!("{}: delayed start expired; posting the fallback event `{fallback}`", entry.post.sound.path),
                            );
                        }
                        Some(posted)
                    }
                    None => {
                        if entry.pending.is_none() {
                            let why = if exists { "with no fallback" } else { "on a game object that is gone" };
                            self.record(
                                Some(entry.post.role),
                                None,
                                SilenceReason::BankUnavailable,
                                format!("{}: delayed start of `{}` expired {why}", entry.post.sound.path, entry.post.event),
                            );
                        }
                        // [traced: an expired entry is only deleted (H4 360
                        // `UpdateDelayedSounds` `0x82F5EF20`); a loop's start
                        // is retried by the loop itself (`WwiseLoop::retry`),
                        // not by its entry.]
                        None
                    }
                };
                if let Some(retry) = entry.pending {
                    // At expiry the session may already have accepted the
                    // retry, even if its feedback has not reached us.
                    batch.ops.insert(before_fallback, SoundOp::ExpireWwiseRetry { retry, fallback, at: self.now });
                }
            }
            // Entries added while posting (none today) keep their place.
            kept.append(&mut self.delayed_posts);
            self.delayed_posts = kept;
        }
    }

    /// The delayed queue removes a retry only when Wwise returns a playing ID
    /// (H4 360 `0x82F5EF20`, H2AMP `0x1403471F0`). Session admission does
    /// not mean Wwise has accepted it, even when both arrive in one batch.
    fn delayed_post_feedback(&mut self, f: &PlaybackFeedback) {
        let Some(request) = f.request() else { return };
        let Some(i) = self.delayed_posts.iter().position(|d| d.pending == Some(request)) else { return };
        match f {
            PlaybackFeedback::WwisePosted { .. }
            | PlaybackFeedback::Ended { reason: SilenceReason::Cancelled | SilenceReason::Retired, .. } => {
                self.delayed_posts.remove(i);
            }
            PlaybackFeedback::Ended { .. } => self.delayed_posts[i].pending = None,
            _ => {}
        }
    }

    /// The stable index is the identity within a lineage. For a reload,
    /// match origin, kind and definition in stable owner order.
    fn match_owners(&self, next: &SoundPlan) -> Vec<Option<usize>> {
        if self.plan.lineage == next.lineage {
            return next.owners.iter().map(|p| self.find_owner(p.owner)).collect();
        }
        let mut claimed = HashSet::new();
        next.owners.iter().map(|p| {
            self.positions.values().copied().find(|&i| {
                let old = &self.owners[i].planned;
                old.origin == p.origin && old.kind == p.kind && old.definition == p.definition
                    && (p.origin.is_some() || old.owner == p.owner)
                    && claimed.insert(i)
            })
        }).collect()
    }

    /// Replace the plan (an edit, a variant change, a zone change): owners
    /// that continue an existing one (`Self::match_owners`) keep their
    /// identity and phase; changed loops are retired and recreated; vanished
    /// owners are removed; new owners start (spec §3.3).
    pub fn reconcile(&mut self, plan: Arc<SoundPlan>) -> SoundBatch {
        let mut batch = self.batch();
        if Arc::ptr_eq(&plan, &self.plan) {
            return batch;
        }
        let matches = self.match_owners(&plan);
        let old = std::mem::replace(&mut self.plan, plan);
        let same_lineage = old.lineage == self.plan.lineage;
        if !same_lineage {
            self.absent.clear();
            self.colliders = None;
        }
        let same_structure = same_active_structures(&old, &self.plan);
        if !same_structure {
            // The observer's location for a new structure BSP is written
            // even when invalid ([`ListenerCluster::observe`]). Never carry
            // a cluster between structures with unrelated cluster numbering.
            self.observer = ListenerCluster::default();
            self.root_connections.clear();
        }
        if self.is_wwise() {
            self.event_slots = event_slots(&self.plan);
            self.event_last_post.retain(|path, _| self.event_slots.contains(path));
        }
        let toggled = self.plan.settings.player_controlled != self.settings.player_controlled;
        self.settings = self.plan.settings.clone();
        // Publish new lookup inputs without restarting unchanged owners or
        // cutting their voices (retirement.md §1; streaming.md §5). The
        // session keeps the old recordings alive for voices using them.
        let same_h2_bsp = self.plan.game == GameId::Halo2 && same_structure;
        match (&old.obstruction, &self.plan.obstruction) {
            (Some(old), Some(new)) if same_h2_bsp => {
                if !Arc::ptr_eq(old, new) {
                    self.h2_doors.get_or_insert_with(|| old.h2_door_state()).remap_level_objects(old, new);
                }
            }
            _ => self.h2_doors = None,
        }
        if !self.installed {
            return batch;
        }
        if old.banks != self.plan.banks
            && let Some(banks) = &self.plan.banks
        {
            batch.push(SoundOp::LoadBanks(Arc::clone(banks)));
        }
        self.register_media(&mut batch);
        let plan = Arc::clone(&self.plan);
        if let Some(world) = &plan.obstruction
            && old.obstruction.as_ref().is_none_or(|old| !Arc::ptr_eq(old, world))
        {
            world.set_object_colliders(self.colliders.clone());
            if same_lineage && !self.absent.is_empty() {
                self.close_door_portals(&self.absent.clone());
            }
        }
        let same_tables = Arc::ptr_eq(&old.tables, &plan.tables);
        let same_sounds = same_plan_table(&old.sounds, &plan.sounds);
        let same_loops = same_plan_table(&old.loops, &plan.loops);
        let keep: HashSet<_> = matches.iter().flatten().copied().collect();
        for index in 0..self.owners.len() {
            if self.owners[index].present && !keep.contains(&index) {
                self.remove_owner(index, &mut batch);
            }
        }
        let mut positions = BTreeMap::new();
        for (p, existing) in plan.owners.iter().zip(&matches) {
            if let Some(index) = *existing {
                positions.insert(p.owner, index);
            }
        }
        if !same_lineage {
            self.root_connections.clear();
        }
        self.positions = positions;
        for (p, existing) in plan.owners.iter().zip(matches) {
            if self.is_absent(p.owner) {
                continue;
            }
            match existing {
                Some(index) => {
                    if !same_tables || !same_sounds || !same_loops || !Arc::ptr_eq(&self.owners[index].planned, p) {
                        self.reconcile_owner(index, p, &old, &mut batch);
                    }
                }
                None => {
                    self.make_owner(p, &StepPoses::default(), &mut batch);
                }
            }
        }
        if toggled {
            self.resend_player_switches();
            batch.ops.append(&mut self.pending_ops);
        }
        if !same_sounds || !same_loops {
            self.reconcile_definitions(&old, &mut batch);
        }
        self.prune_finished_loops();
        batch
    }

    fn reconcile_owner(&mut self, index: usize, planned: &Arc<PlannedOwner>, old: &SoundPlan, batch: &mut SoundBatch) {
        let previous = Arc::clone(&self.owners[index].planned);
        let plan = Arc::clone(&self.plan);
        let mut replace = HashSet::new();
        for attachment in &previous.attachments {
            let next = planned.attachments.iter().find(|a| a.ordinal == attachment.ordinal);
            if next.is_none_or(|a| a.looping != attachment.looping)
                || old.loops.of(&attachment.looping).is_some() != plan.loops.of(&attachment.looping).is_some()
            {
                replace.insert(u32::from(attachment.ordinal));
            }
        }
        let attached = self.attached_loops(planned);
        let owner = &mut self.owners[index];
        if !Arc::ptr_eq(&previous, planned) {
            if !owner.posed && previous.transform != planned.transform {
                owner.transform = planned.transform;
                owner.sphere.center = origin_of(&planned.transform);
            }
            if previous.markers != planned.markers {
                owner.markers = planned.markers.iter().map(|marker| {
                    previous.markers.iter().position(|old| old == marker).and_then(|i| owner.markers.get(i).copied().flatten())
                }).collect();
                for looping in owner.loops.iter_mut().flatten().filter(|l| l.effect.is_some()) {
                    looping.marker = reindex_marker(looping.marker, &previous, planned);
                }
                for looping in owner.wwise_loops.iter_mut().flatten().filter(|l| l.effect.is_some()) {
                    looping.marker = reindex_marker(looping.marker, &previous, planned);
                }
                for (_, marker) in self.effect_markers.iter_mut().filter(|(key, _)| key.owner == index) {
                    *marker = reindex_marker(Some(*marker), &previous, planned).unwrap_or(UNLISTED_MARKER);
                }
                for live in self.live.values_mut() {
                    if let RequestKind::Impulse { owner: Some(at), marker } = &mut live.kind
                        && *at == index
                    {
                        // Its own place, when the plan still has it.
                        let held = marker.and_then(|m| previous.markers.get(usize::from(m))).and_then(|own| planned.markers.iter().position(|next| next == own));
                        *marker = held.and_then(|position| u16::try_from(position).ok()).or_else(|| reindex_marker(*marker, &previous, planned));
                    }
                }
            }
            if previous.functions != planned.functions {
                owner.functions = planned.functions.iter().map(|name| {
                    previous.functions.iter().position(|old| old == name).and_then(|i| owner.functions.get(i).copied()).unwrap_or(f32::NAN)
                }).collect();
            }
            owner.unstarted = owner.unstarted.iter().filter_map(|&i| {
                let ordinal = previous.attachments.get(i)?.ordinal;
                planned.attachments.iter().position(|a| a.ordinal == ordinal)
            }).collect();
            owner.planned = Arc::clone(planned);
        }
        owner.attached = attached;

        for slot in 0..self.owners[index].loops.len() {
            let Some(looping) = self.owners[index].loops[slot].as_mut().filter(|l| !l.stopping) else { continue };
            let attachment = (looping.producer == ProducerKind::Attachment).then_some(looping.ordinal);
            if let Some(ordinal) = attachment
                && let Some(a) = planned.attachments.iter().find(|a| u32::from(a.ordinal) == ordinal)
            {
                looping.marker = a.marker;
                looping.primary = a.primary;
                looping.secondary = a.secondary;
            }
            let path = looping.looping.path.clone();
            if !attachment.is_some_and(|a| replace.contains(&a)) && (!loop_changed(old, &plan, &path) || self.edit_classic_loop(index, slot, &path, batch)) {
                continue;
            }
            let effect = self.owners[index].loops[slot].as_ref().and_then(|l| l.effect.map(|effect| (effect, l.marker)));
            self.drive_loop(index, slot, LoopDrive::Stop(SOURCE_LOSS_STOP), batch);
            if let Some(ordinal) = attachment {
                replace.insert(ordinal);
            } else if let Some((effect, marker)) = effect {
                self.start_effect_loop(index, effect, &path, marker, batch);
            }
        }
        for slot in 0..self.owners[index].wwise_loops.len() {
            let Some(looping) = self.owners[index].wwise_loops[slot].as_mut().filter(|l| !l.stopping) else { continue };
            let attachment = (looping.producer == ProducerKind::Attachment).then_some(looping.ordinal);
            if let Some(ordinal) = attachment
                && let Some(a) = planned.attachments.iter().find(|a| u32::from(a.ordinal) == ordinal)
            {
                looping.marker = a.marker;
            }
            let path = looping.looping.path.clone();
            let next = plan.looping(&path);
            if !attachment.is_some_and(|a| replace.contains(&a))
                && let Some(next) = next.filter(|next| same_wwise_loop(old, &plan, &looping.looping, next))
            {
                looping.looping = next;
                for request in [looping.playing, looping.stopping_post].into_iter().flatten() {
                    if let Some(live) = self.live.get_mut(&request)
                        && let Some(edited) = plan.sound(&live.sound.path)
                    {
                        live.sound = Arc::clone(&edited);
                        if let Some(post) = self.wwise_posts.get_mut(&request) {
                            post.sound = edited;
                        }
                    }
                }
                continue;
            }
            let effect = looping.effect.map(|effect| (effect, looping.marker));
            self.stop_wwise_loop(index, slot, true, batch);
            if let Some(ordinal) = attachment {
                replace.insert(ordinal);
            } else if let Some((effect, marker)) = effect {
                self.start_effect_loop(index, effect, &path, marker, batch);
            }
        }
        // A split remastered slot can be incompatible while its original
        // was retained. Both are part of the same attachment record.
        for slot in 0..self.owners[index].loops.len() {
            if self.owners[index].loops[slot].as_ref().is_some_and(|l| !l.stopping && l.producer == ProducerKind::Attachment && replace.contains(&l.ordinal)) {
                self.drive_loop(index, slot, LoopDrive::Stop(SOURCE_LOSS_STOP), batch);
            }
        }
        if !replace.is_empty() && self.is_wwise() {
            self.delete_attachment_loop_records(index, |ordinal| replace.contains(&ordinal), batch);
        }
        let owner = &mut self.owners[index];
        let key = |ordinal: u32| ordinal & !sound_combined_halo2::H2_PEER_RANGE_KEY;
        owner.out_of_range.retain(|ordinal, _| !replace.contains(&key(*ordinal)));
        owner.activity_stopped.retain(|ordinal| !replace.contains(&key(*ordinal)));
        owner.h2_records.attachments.retain(|ordinal, _| !replace.contains(&key(*ordinal)));
        owner.h2_records.pool.retain(|ordinal, _| !replace.contains(&key(*ordinal)));
        owner.h2_records.walked.retain(|ordinal, _| !replace.contains(&key(*ordinal)));
        for (at, a) in planned.attachments.iter().enumerate() {
            if !replace.contains(&u32::from(a.ordinal)) && previous.attachments.iter().any(|old| old.ordinal == a.ordinal) {
                continue;
            }
            if self.plan.game == GameId::Halo2 {
                use crate::sound::sound_range_halo2::H2RecordState;
                let ordinal = u32::from(a.ordinal);
                let has_peer = self.settings.h2_remastered && self.attached_loop(index, at).is_some_and(|l| self.h2_split_peer_definition(&l).is_some());
                let peer = has_peer.then_some(ordinal | sound_combined_halo2::H2_PEER_RANGE_KEY);
                for key in std::iter::once(ordinal).chain(peer) {
                    self.owners[index].h2_records.attachments.insert(key, H2RecordState::NEW);
                    self.h2_allocate_record_slot(index, key);
                }
            }
            if !self.owners[index].posed && (a.primary.is_some() || a.secondary.is_some()) {
                if !self.owners[index].unstarted.contains(&at) {
                    self.owners[index].unstarted.push(at);
                }
            } else {
                self.begin_attachment(index, at, a, None, batch);
            }
        }
    }

    fn edit_classic_loop(&mut self, index: usize, slot: usize, path: &str, batch: &mut SoundBatch) -> bool {
        let plan = Arc::clone(&self.plan);
        let Some(next) = plan.looping(path).filter(|l| !l.wwise) else { return false };
        let definition = self.h2_controller_definition(&next);
        let range = self.track_range(index, slot);
        let gate = |sound: &SoundDefinition| range.as_ref().is_none_or(|r| r.admits(&plan, sound));
        let owner = &mut self.owners[index];
        let Some(l) = owner.loops[slot].as_ref() else { return false };
        let LoopInputs { scale, alternate, .. } = Self::loop_inputs(owner, l);
        let Some(l) = owner.loops[slot].as_mut() else { return false };
        let mut ctx = LoopContext {
            game: plan.game,
            now: self.now,
            tick_rate: self.tick_rate,
            scale,
            alternate,
            sounds: &*plan,
            requests: &mut self.requests,
            settings: &self.settings,
            shared_histories: SharedHistories::lend(plan.rules, &mut self.shared),
            shared_random: world_random_for(plan.rules, &mut self.world_random),
            promotions: Some(&mut self.promotions),
            track_sound_gate: range.is_some().then_some(&gate as &dyn Fn(&SoundDefinition) -> bool),
        };
        let mut emits = Vec::new();
        if !l.controller.take_edit(definition, &mut ctx, &mut emits) {
            return false;
        }
        l.looping = next;
        let (id, producer, ordinal, marker) = (owner.id, l.producer, l.ordinal, l.marker);
        self.sync_pending.extend(start_sync_groups(&l.controller, &emits));
        let voices = l.controller.live_requests();
        for emit in emits {
            self.apply_emit(emit, RequestKind::Loop { owner: index, slot }, id, producer, ordinal, marker, batch);
        }
        self.sync_pending.clear();
        self.take_live_sounds(voices);
        true
    }

    fn take_live_sounds(&mut self, voices: Vec<(RequestId, Arc<SoundDefinition>, Option<[f32; 3]>)>) {
        for (request, sound, _) in voices {
            if let Some(live) = self.live.get_mut(&request) {
                live.sound = sound;
            }
        }
    }

    /// The rest of a shared tag edit (spec §3.3 "Shared tag edit": retarget
    /// compatible parameters, replace incompatible sources): a one-shot not
    /// yet started whose `.sound` changed is cancelled (its media belongs
    /// to the old revision; recorded `Stale`), one already playing finishes;
    /// an ambience handle whose loop or sounds changed is replaced (cut and
    /// started again from the new definitions at the handle's gain). Owner
    /// loops are handled by [`Self::reconcile_owner`]; voices nothing
    /// changed under keep playing.
    fn reconcile_definitions(&mut self, old: &SoundPlan, batch: &mut SoundBatch) {
        let plan = Arc::clone(&self.plan);
        let (gone, kept): (Vec<HeldStart>, Vec<HeldStart>) = std::mem::take(&mut self.held).into_iter().partition(|h| sound_changed(old, &plan, &h.live.sound.path));
        self.held = kept;
        for h in gone {
            self.record(Some(h.role), Some(h.request), SilenceReason::Stale, format!("{}: the sound changed before it started", h.live.sound.path));
        }
        let mut stale: Vec<RequestId> = self.live.iter().filter(|(_, r)| !r.started && !r.persistent && matches!(r.kind, RequestKind::Impulse { .. }) && sound_changed(old, &plan, &r.sound.path)).map(|(id, _)| *id).collect();
        stale.sort();
        for request in stale {
            // A Wwise loop's own posts are left to its loop.
            if self.wwise_posts.get(&request).is_some_and(|p| p.wwise_loop.is_some()) {
                continue;
            }
            batch.push(SoundOp::Cancel { request, fade_ms: 0.0 });
            self.admission.release(request.serial);
            self.wwise_posts.remove(&request);
            self.external_sources.remove(&request);
            if let Some(r) = self.live.remove(&request) {
                self.record(Some(r.role), Some(request), SilenceReason::Stale, format!("{}: the sound changed before it started", r.sound.path));
            }
        }
        let mut handles: Vec<(u32, String, bool)> = self.environment.background_paths.iter().filter(|(_, (path, _))| loop_changed(old, &plan, path)).map(|(id, (path, inside))| (*id, path.clone(), *inside)).collect();
        handles.sort_by_key(|(id, _, _)| *id);
        for (id, path, inside) in handles {
            if self.edit_background(id, &path, old, batch) {
                continue;
            }
            stop_background(self, id, false, batch);
            start_background(self, id, &path, inside, batch);
        }
    }

    fn edit_background(&mut self, id: u32, path: &str, old: &SoundPlan, batch: &mut SoundBatch) -> bool {
        let plan = Arc::clone(&self.plan);
        let Some(next) = plan.looping(path) else { return false };
        let scale = self.background_scale(id).unwrap_or(1.0);
        let Some((_, voice)) = self.environment.backgrounds.iter_mut().find(|(handle, _)| *handle == id) else { return false };
        match voice {
            BackgroundVoice::Classic(controller) if !next.wwise => {
                let mut ctx = LoopContext {
                    game: plan.game,
                    now: self.now,
                    tick_rate: self.tick_rate,
                    scale,
                    alternate: false,
                    sounds: &*plan,
                    requests: &mut self.requests,
                    settings: &self.settings,
                    shared_histories: SharedHistories::lend(plan.rules, &mut self.shared),
                    shared_random: world_random_for(plan.rules, &mut self.world_random),
                    promotions: Some(&mut self.promotions),
                    track_sound_gate: None,
                };
                let mut emits = Vec::new();
                if !controller.take_edit(next, &mut ctx, &mut emits) {
                    return false;
                }
                let voices = controller.live_requests();
                background_emits(self, id, emits, batch);
                self.take_live_sounds(voices);
                true
            }
            BackgroundVoice::Wwise { sound, playing, fade_out_ms, .. } => {
                if !old.looping(path).is_some_and(|before| same_wwise_loop(old, &plan, &before, &next)) {
                    return false;
                }
                let Some(edited) = plan.sound(&sound.path) else { return false };
                *fade_out_ms = next.tracks.first().map_or(0.0, |t| t.fade_out_s.max(0.0) * 1000.0);
                *sound = Arc::clone(&edited);
                if let Some(request) = *playing
                    && let Some(live) = self.live.get_mut(&request)
                {
                    live.sound = edited;
                }
                true
            }
            BackgroundVoice::Classic(_) | BackgroundVoice::Silent => false,
        }
    }

    /// Play a request from the card at the current transport time.
    pub fn audition(&mut self, what: &Audition, at: TickTime) -> SoundBatch {
        let mut batch = self.batch();
        if !self.installed || self.retired {
            return batch;
        }
        let previous = std::mem::replace(&mut self.now, at);
        match what {
            Audition::Device { owner, edge } => {
                if let Some(index) = self.find_owner(*owner)
                    && let Some(role) = self.device_motion(index, *edge, at, &mut batch)
                {
                    let name = match edge {
                        DeviceMotionEdge::OpeningStarted => "opening",
                        DeviceMotionEdge::ClosingStarted => "closing",
                        DeviceMotionEdge::ArrivedOpen => "open",
                        DeviceMotionEdge::ArrivedClosed => "close",
                    };
                    self.start_device_effects(index, name, role);
                }
            }
            Audition::DevicePower { owner, power } => {
                if let Some(index) = self.find_owner(*owner)
                    && let Some((edge, role)) = self.device_power(index, *power, at, &mut batch)
                {
                    self.start_device_effects(index, edge, role);
                }
            }
            Audition::Loop { owner, attachment, on } => {
                if let Some(index) = self.find_owner(*owner) {
                    self.audition_loop(index, *attachment, *on, &mut batch);
                }
            }
            Audition::Impulse { owner, sound } => match owner {
                Some(owner) => {
                    if let Some(index) = self.find_owner(*owner) {
                        let role = self.role(self.owners[index].id, ProducerKind::Audition, 0, 0);
                        self.impulse_from(index, &sound.path, None, at, role, 0.0, ImpulseSource::default(), &mut batch);
                    }
                }
                None => {
                    let role = self.role(self.environment_owner, ProducerKind::Audition, 0, 0);
                    self.listener_cue(&sound.path, role, "audition", &mut batch);
                }
            },
        }
        self.now = previous;
        batch
    }

    fn audition_loop(&mut self, index: usize, attachment: u16, on: bool, batch: &mut SoundBatch) {
        let ordinal = u32::from(attachment);
        let owner = &mut self.owners[index];
        let Some(attachment) = owner.planned.attachments.iter().find(|a| a.ordinal == attachment).cloned() else { return };
        owner.audition_loops.insert(ordinal, on);
        let is_record = |producer, record, stopping: bool| producer == ProducerKind::Attachment && record == ordinal && !stopping;
        let classic: Vec<_> = owner.loops.iter().enumerate().filter_map(|(slot, l)| l.as_ref().filter(|l| is_record(l.producer, l.ordinal, l.stopping)).map(|_| slot)).collect();
        let wwise = owner.wwise_loops.iter().position(|l| l.as_ref().is_some_and(|l| is_record(l.producer, l.ordinal, l.stopping)));
        if on {
            if classic.is_empty() && wwise.is_none() {
                self.start_attachment(index, &attachment, None, batch);
            }
            return;
        }
        for slot in classic {
            self.drive_loop(index, slot, LoopDrive::Stop(LoopStop::Normal), batch);
        }
        if let Some(slot) = wwise {
            self.stop_wwise_loop(index, slot, false, batch);
        }
    }

    /// Close the world: stop every loop, cancel queued one-shots and tell the
    /// session to retire it. Nothing more is published after this.
    pub fn retire(&mut self) -> SoundBatch {
        let mut batch = self.batch();
        for index in 0..self.owners.len() {
            for slot in 0..self.owners[index].loops.len() {
                self.drive_loop(index, slot, LoopDrive::Stop(LoopStop::Fade(WORLD_RETIRE_FADE_MS)), &mut batch);
            }
        }
        let requests: Vec<RequestId> = self.live.keys().copied().collect();
        let mut requests = requests;
        requests.sort();
        for request in requests {
            batch.push(SoundOp::Cancel { request, fade_ms: WORLD_RETIRE_FADE_MS });
        }
        self.held.clear();
        // The session retires the world's emitters with it.
        self.draining_emitters.clear();
        self.wwise_emitters.clear();
        self.retired = true;
        batch
    }

    /// Pause or resume the scene (spec §4.3: explicit pause freezes the
    /// world's transport and retains phase).
    pub fn set_paused(&mut self, paused: bool) -> SoundBatch {
        self.paused = paused;
        let mut batch = self.batch();
        batch.push(SoundOp::SetPaused { paused, fade_ms: 30.0 });
        batch
    }

    /// The inspector's view.
    pub fn snapshot(&self) -> WorldSnapshot {
        WorldSnapshot {
            owners: self
                .owners
                .iter()
                .filter(|o| o.present)
                .map(|o| OwnerSnapshot {
                    owner: o.id,
                    locator: o.planned.owner,
                    definition: o.planned.definition.as_ref().map(|definition| definition.path.clone()),
                    position: [o.transform[9], o.transform[10], o.transform[11]],
                    roles: o
                        .loops
                        .iter()
                        .flatten()
                        .map(|l| RoleSnapshot { role: RoleId { owner: o.id, producer: l.producer, ordinal: l.ordinal, part: 0 }, looping: l.looping.path.clone(), tracks: l.controller.snapshot() })
                        .chain(o.wwise_loops.iter().flatten().map(|l| RoleSnapshot { role: RoleId { owner: o.id, producer: l.producer, ordinal: l.ordinal, part: 0 }, looping: l.looping.path.clone(), tracks: Vec::new() }))
                        .collect(),
                })
                .collect(),
            live_requests: self.live.len(),
            environment: self.environment.selection.reason.clone(),
            recent: self.recent.iter().cloned().collect(),
            ignored_feedback: self.ignored_feedback,
            voices: {
                let mut voices: Vec<VoiceTrace> = self.doppler.iter().filter_map(|(request, doppler)| self.live.get(request).map(|r| VoiceTrace { request: *request, role: r.role, doppler: *doppler })).collect();
                voices.sort_by_key(|v| v.request);
                voices
            },
        }
    }

    /// The world point of an owner's marker, for the overlay.
    pub fn owner_marker_point(&self, owner: OwnerId, marker: Option<&str>) -> Option<[f32; 3]> {
        self.owners.iter().find(|o| o.id == owner).map(|o| Self::owner_point(o, marker.and_then(|m| o.marker_position(m))))
    }

    /// Transform a point by an owner's transform (for hosts placing
    /// children before posing).
    pub fn owner_transform_point(&self, owner: OwnerId, p: [f32; 3]) -> Option<[f32; 3]> {
        self.owners.iter().find(|o| o.id == owner).map(|o| transform_point(&o.transform, p))
    }
}

enum LoopDrive<'a> {
    Start,
    Update,
    Feedback(&'a PlaybackFeedback),
    Stop(LoopStop),
    /// Reach: bring a culled track back with a new voice
    /// ([`LoopingSoundController::restore_culled`]).
    Restore(u16),
    /// Halo 2: a start refresh that found the shared loop running plays
    /// each track's `in` again ([`LoopingSoundController::replay_in`]).
    ReplayIn,
    /// Halo 2: a start refresh that found the loop still stopping runs it
    /// again (`0x4F3B30` state 0 on a loop whose `+82` is 2, then `+82 =
    /// 0`; [`LoopingSoundController::resume_from_stop`]).
    Resume,
    /// Halo 2: a continue refresh that found the loop still stopping runs
    /// it again with no `in` (`0x4F3B30` state 1, then `+82 = 1`;
    /// [`LoopingSoundController::continue_from_stop`]).
    ResumeContinue,
}

fn reindex_marker(marker: Option<u16>, old: &PlannedOwner, new: &PlannedOwner) -> Option<u16> {
    marker.map(|marker| {
        old.markers.get(usize::from(marker))
            .and_then(|marker| new.markers.iter().position(|next| next.name == marker.name))
            .and_then(|position| u16::try_from(position).ok())
            .unwrap_or(UNLISTED_MARKER)
    })
}

fn same_plan_table<T: ?Sized>(old: &crate::sound::sound_scene::PlanTable<T>, new: &crate::sound::sound_scene::PlanTable<T>) -> bool {
    old.len() == new.len() && old.iter().all(|(name, definition)| new.get(name).is_some_and(|next| Arc::ptr_eq(definition, next)))
}

/// The world's owners as [`crate::sound::sound_wwise_emitters::loop_emitter_is_player`]
/// sees them. The preview's only player is the unit the "Player
/// controlled" toggle describes ([`SoundWorld::is_player`]: the standalone
/// root, when it is a unit), so a vehicle has a player in it exactly when
/// it is that root.
struct WorldPlayerness<'a>(&'a SoundWorld);

impl crate::sound::sound_wwise_emitters::PlayernessOwners for WorldPlayerness<'_> {
    fn count(&self) -> usize {
        self.0.owners.len()
    }

    fn is_vehicle(&self, index: usize) -> bool {
        self.0.owners.get(index).is_some_and(|o| o.planned.kind == Some(ObjectType::Vehicle))
    }

    fn parent(&self, index: usize) -> Option<usize> {
        self.0.find_owner(SourceOwner::Object(self.0.owners.get(index)?.carrier()?))
    }

    fn is_player_unit(&self, index: usize) -> bool {
        self.0.is_player(index)
    }

    fn player_in_vehicle(&self, index: usize) -> bool {
        self.0.is_player(index)
    }
}

/// The function that closes an attachment's activity gate on `owner`, if
/// any: the shared record rule ([`SoundWorld::activity_unavailable`];
/// producer-state.md: an occupied seat at zero passes, an empty one does
/// not; vehicle-inputs.md: idle vehicles stay at their rest result).
fn attachment_gate(owner: &WorldOwner, a: &PlannedAttachment) -> Option<&'static str> {
    match owner.audition_loops.get(&u32::from(a.ordinal)) {
        Some(on) => (!*on).then_some("audition off"),
        None => SoundWorld::activity_unavailable(owner, a.primary),
    }
}

/// Whether the sound `path` differs between `old` and `new` (added,
/// removed, or edited: its definition, media stamps included, or its Halo 2
/// remastered redirect's).
fn sound_changed(old: &SoundPlan, new: &SoundPlan, path: &str) -> bool {
    let key = TagName::new(path);
    match (new.sounds.get(&key), old.sounds.get(&key)) {
        (Some(a), Some(b)) => {
            if !Arc::ptr_eq(a, b) {
                return true;
            }
            match a.remastered.as_deref() {
                Some(redirect) if !redirect.eq_ignore_ascii_case(path) => {
                    let r = TagName::new(redirect);
                    match (new.sounds.get(&r), old.sounds.get(&r)) {
                        (Some(x), Some(y)) => !Arc::ptr_eq(x, y),
                        (None, None) => false,
                        _ => true,
                    }
                }
                _ => false,
            }
        }
        (None, None) => false,
        _ => true,
    }
}

/// The inaudible fade-out and fade-back-in times, milliseconds (Halo 2
/// `0x42D6A0`: 2.0 s and 0.5 s; Ares `sound_inaudible_fade_out_time` = 2.0,
/// the fade-in `0.5f` at `sound_manager.cpp:3420`).
const INAUDIBLE_FADE_OUT_MS: f32 = 2000.0;
const INAUDIBLE_FADE_IN_MS: f32 = 500.0;

/// The addresses of `game`'s object impulse tracker, for its records: the
/// function that places a sound on its object, its call from the producers
/// (which make no sound when it fails) and its call from each sound update.
/// `None` where Wwise plays the sound (Halo 4, H2AMP).
fn impulse_tracker(game: GameId) -> Option<&'static str> {
    match game {
        GameId::HaloCe => Some("haloce_mcc_tag_test 0x87AD60; 0x87A450, 0x8829A0"),
        GameId::Halo2 => Some("halo2_tag_test 0x44C530; 0x454D80, 0x42D490"),
        GameId::Halo3 => Some("Ares track_object_impulse_sound; object_impulse_sound_new_internal, sound_track_and_update"),
        GameId::Halo3Odst => Some("atlas_tag_test 0x1404B0E90; 0x1404B7940, 0x140335D70"),
        GameId::HaloReach => Some("Reach Sapien 0x1405A14A0; 0x1405A94B0, 0x1400C7800"),
        _ => None,
    }
}

/// Halo 2's inner silence distance of `sound` (`halo2_tag_test`
/// `0x4E8030`): the sound's `inner_silence_distance` when positive, else
/// its class's.
fn h2_silence_distance(sound: &SoundDefinition, class: Option<&SoundClass>) -> f32 {
    let own = sound.playback.inner_silence_distance;
    if own > 0.0 { own } else { class.map_or(0.0, |c| c.inner_silence_distance) }
}

/// The sources a loop's new track sound is tested from
/// ([`SoundWorld::track_range`]): the loop's own, or each refreshing
/// instance's of a combined loop.
struct TrackRange {
    sources: Vec<TrackSource>,
}

/// One source of a [`TrackRange`].
struct TrackSource {
    /// The nearest point of the source's volume from the listener; `None`
    /// out of reach (a cylinder the listener is past the ends of).
    distance: Option<f32>,
    /// The sound scenery placement's distance override.
    override_bounds: Option<(f32, f32)>,
    /// Halo 2's cluster audibility test ([`SoundWorld::h2_cluster_gate`]).
    cluster: ClusterGate,
    /// Halo 3 / ODST: `sound_occluded_simply`'s clusters
    /// ([`crate::sound::sound_loops_halo3::cluster_path`]); `Open` elsewhere.
    halo3_cluster: crate::sound::sound_loops_halo3::ClusterPath,
    /// Halo 3 / ODST: whether the source is spatialized (`false`: the
    /// first-person view's own loop, unless `always spatialize`;
    /// [`SoundWorld::track_source`]).
    spatialized: bool,
}

/// Halo 2's cluster audibility test of one source (`0x4F0AE0`;
/// [`SoundWorld::h2_cluster_gate`]).
#[derive(Debug, Clone, Copy, PartialEq)]
enum ClusterGate {
    /// No test: one cluster, another title, or no cluster distances in the
    /// preview.
    Open,
    /// The listener or the source outside every cluster: inaudible.
    Closed,
    /// The BSP's cluster distance between the two clusters.
    Path(f32),
}

impl ClusterGate {
    /// Whether the test fails for a listener `nearest` from the source and
    /// the sound's `maximum` (`0x4F0AE0`: `path · (nearest / maximum) <
    /// 256` is audible; computed as the game does, so a zero maximum
    /// fails).
    fn occludes(self, nearest: f32, maximum: f32) -> bool {
        match self {
            ClusterGate::Open => false,
            ClusterGate::Closed => true,
            // Audible only when the product is below 256: a NaN (a zero
            // over a zero maximum) is not, as in the game.
            ClusterGate::Path(path) => (path * (nearest / maximum)).partial_cmp(&H2_MAXIMUM_CLUSTER_DISTANCE) != Some(std::cmp::Ordering::Less),
        }
    }
}

/// The cluster distance at and beyond which Halo 2's cluster tests find a
/// source inaudible (`0x4F0AE0`, `0x44F550`: `< 256.0`; Ares
/// `k_maximum_cluster_distance`).
const H2_MAXIMUM_CLUSTER_DISTANCE: f32 = 256.0;

/// A placed root object's sphere in the world now, as the object attaches
/// to the map by it, with its origin.
#[derive(Debug, Clone, Copy, PartialEq)]
struct RootSphere {
    centre: [f32; 3],
    /// Halo 3 to Reach attach by a sphere wider than the object's
    /// ([`OBJECT_BOUNDING_SPHERE_MOTION_DISTANCE`], Ares
    /// `object_compute_bounding_sphere`, `objects.cpp:9586`).
    radius: f32,
    /// The bounding sphere's centre, which `centre` leaves for the dynamic
    /// light sphere's where the definition attaches by that one: the centre
    /// of mass of an object the preview gives no physics.
    body: [f32; 3],
    origin: [f32; 3],
}

impl RootSphere {
    fn of(game: GameId, sphere: BoundingSphere, origin: [f32; 3]) -> Self {
        let motion = if matches!(game, GameId::HaloCe | GameId::Halo2) { 0.0 } else { OBJECT_BOUNDING_SPHERE_MOTION_DISTANCE };
        RootSphere { centre: sphere.center, radius: sphere.radius + motion, body: sphere.center, origin }
    }
}

/// A root object's connection to the map: the sphere it was last connected
/// with and the cluster it was connected in (`None` outside every cluster).
#[derive(Debug, Clone, Copy, PartialEq)]
struct RootConnection {
    sphere: RootSphere,
    location: Option<ClusterReference>,
}

/// Halo 2: the squared distance the sphere's centre may move without a
/// reconnect (`halo2_tag_test` `0x869DB0` compares with the float
/// `0x3C23D70B`, 0.010000001).
const H2_RECONNECT_DISTANCE_SQUARED: f32 = f32::from_bits(0x3C23_D70B);

/// Whether a cluster found in `old`'s active structures still identifies
/// the same space in `new`. The publisher and the sound world both use this
/// for the observer's last valid cluster.
pub fn same_active_structures(old: &SoundPlan, new: &SoundPlan) -> bool {
    if matches!(new.game, GameId::HaloCe | GameId::Halo2) {
        return same_classic_connection_geometry(old, new);
    }
    if old.game != new.game || old.source != new.source {
        return false;
    }
    match (&old.obstruction, &new.obstruction) {
        (Some(old), Some(new)) => Arc::ptr_eq(old, new) || same_cluster_maps(old, new),
        (None, None) => true,
        _ => false,
    }
}

/// A rebuilt Halo CE or Halo 2 acoustic plan may still describe the same active BSPs.
/// Their references distinguish switches even when their connection
/// geometry (the BSP 3D walk and leaf-to-cluster table) happens to match.
fn same_classic_connection_geometry(old: &SoundPlan, new: &SoundPlan) -> bool {
    if old.game != new.game || old.source != new.source {
        return false;
    }
    let (Some(old), Some(new)) = (&old.obstruction, &new.obstruction) else { return false };
    Arc::ptr_eq(old, new) || (old.classic_active_structures == new.classic_active_structures && same_cluster_maps(old, new))
}

fn same_cluster_maps(old: &crate::sound::sound_obstruction::ObstructionWorld, new: &crate::sound::sound_obstruction::ObstructionWorld) -> bool {
    use crate::physics::collision_bsp::Bsp3dNodes;

    old.bsps.len() == new.bsps.len() && old.bsps.iter().zip(&new.bsps).all(|(a, b)| {
        if a.index != b.index || a.collision.leaf_clusters != b.collision.leaf_clusters {
            return false;
        }
        let (a, b) = (&a.collision.structure, &b.collision.structure);
        Arc::ptr_eq(a, b) || (a.planes == b.planes && match (&a.nodes, &b.nodes) {
            (Bsp3dNodes::Classic(a), Bsp3dNodes::Classic(b)) | (Bsp3dNodes::Large(a), Bsp3dNodes::Large(b)) => a == b,
            (Bsp3dNodes::Small(a), Bsp3dNodes::Small(b)) => a == b,
            _ => false,
        } && match (&a.supernodes, &b.supernodes) {
            (Some(a), Some(b)) => a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.planes == b.planes && a.plane_dimensions == b.plane_dimensions && a.children == b.children),
            (None, None) => true,
            (Some(_), None) | (None, Some(_)) => false,
        })
    })
}

impl RootConnection {
    /// The connection once `game`'s root has `sphere`:
    ///
    /// - Not yet connected: located as the title locates a new object
    ///   ([`ObstructionWorld::object_location`],
    ///   [`ObstructionWorld::h2_object_location`]).
    /// - Not moved far enough to reconnect: unchanged, the stored sphere
    ///   included. Halo 2: a centre within 0.1
    ///   ([`H2_RECONNECT_DISTANCE_SQUARED`]) and the same radius
    ///   (`halo2_tag_test` `0x869DB0`); Halo 3 to Reach: the centre's
    ///   distance plus the radius's change within 0.1 (Ares
    ///   `object_bouding_sphere_within_tolerance`, `objects.cpp:9652`);
    ///   Halo CE reconnects after any move (`haloce_mcc_tag_test`
    ///   `0x8059F0`).
    /// - Else connected again: Halo CE and Halo 2 (`0x8733E0`) by the
    ///   centre's cluster, else the origin's; Halo 3 to Reach by the centre
    ///   of mass's, or 0.2 above it, while that lies in the attached sphere,
    ///   else the sphere's centre's (Ares `object_reconnect_to_map`,
    ///   `objects.cpp:8389`). Outside every cluster the old location stays,
    ///   in every title.
    ///
    /// [`ObstructionWorld::object_location`]: crate::sound::sound_obstruction::ObstructionWorld::object_location
    /// [`ObstructionWorld::h2_object_location`]: crate::sound::sound_obstruction::ObstructionWorld::h2_object_location
    fn update(game: GameId, previous: Option<Self>, sphere: RootSphere, world: &crate::sound::sound_obstruction::ObstructionWorld) -> Self {
        use blam_tags::math::real_math::BoundingSphere;

        let RootSphere { centre, radius, body, origin } = sphere;
        let attached = BoundingSphere { center: centre, radius };
        let Some(previous) = previous else {
            let location = if game == GameId::Halo2 { world.h2_object_location(centre, radius, origin, true) } else { world.object_location(game, &attached, origin, true) };
            return RootConnection { sphere, location };
        };
        let distance_squared = |a: [f32; 3], b: [f32; 3]| {
            let d: [f32; 3] = std::array::from_fn(|i| a[i] - b[i]);
            d[1] * d[1] + d[0] * d[0] + d[2] * d[2]
        };
        let moved_squared = distance_squared(previous.sphere.centre, centre);
        let location = match game {
            GameId::HaloCe if previous.sphere.centre == centre && previous.sphere.origin == origin => return previous,
            GameId::HaloCe => world.object_location(game, &attached, origin, false),
            GameId::Halo2 if moved_squared <= H2_RECONNECT_DISTANCE_SQUARED && previous.sphere.radius == radius => return previous,
            GameId::Halo2 => world.h2_object_location(centre, radius, origin, false),
            _ if (radius - previous.sphere.radius + moved_squared.sqrt()).abs() <= OBJECT_BOUNDING_SPHERE_MOTION_DISTANCE => return previous,
            _ if distance_squared(body, centre) <= (radius - 0.001) * (radius - 0.001) => world.object_location(game, &BoundingSphere { center: body, radius }, origin, false),
            _ => world.locate(centre),
        };
        RootConnection { sphere, location: location.or(previous.location) }
    }
}

impl TrackRange {
    /// Whether a new sound of `sound` may be created: some source has the
    /// listener within its maximum distance (Halo 2 `0x433370`: the squared
    /// distance not above the squared maximum, the maximum from `0x4320B0`,
    /// the source's override when set, else `0x4E78C0`, the class's when
    /// the sound asks for it; [`sound_distance_bounds`]) and, Halo 2,
    /// passes the cluster test ([`ClusterGate`]). A class played without
    /// position takes no distance (as
    /// [`crate::sound::game_sound_spatialization::spatialize`]). No −64 dB
    /// test (impulses only, `0x42E9F0`).
    fn admits(&self, plan: &SoundPlan, sound: &SoundDefinition) -> bool {
        let class = plan.tables.classes.class(sound.class);
        if crate::sound::sound_loops_halo3::applies(plan.game) {
            // Halo 3 / ODST `source_really_audible`: the silence distance
            // and `sound_occluded_simply` as well as the maximum.
            let spatialized = !class.is_some_and(|c| c.nonspatial);
            return self.sources.iter().any(|source| crate::sound::sound_loops_halo3::track_sound_admitted(plan.game, sound, class, source.distance, source.override_bounds, spatialized && source.spatialized, source.halo3_cluster));
        }
        if class.is_some_and(|c| c.nonspatial) {
            return true;
        }
        self.sources.iter().any(|source| {
            let Some(distance) = source.distance else { return false };
            let maximum = crate::sound::game_sound_spatialization::sound_distance_bounds(plan.game, sound, class, source.override_bounds).maximum;
            distance * distance <= maximum * maximum && !source.cluster.occludes(distance, maximum)
        })
    }
}

/// Whether the loop `path` or any sound under it differs between plans.
fn loop_changed(old: &SoundPlan, new: &SoundPlan, path: &str) -> bool {
    fn changed(old: &SoundPlan, new: &SoundPlan, path: &str, depth: u8) -> bool {
        let (a, b) = match (new.looping(path), old.looping(path)) {
            (Some(a), Some(b)) => (a, b),
            (None, None) => return false,
            _ => return true,
        };
        if !Arc::ptr_eq(&a, &b) {
            return true;
        }
        let tracks = a.tracks.iter().flat_map(|t| [&t.r#in, &t.r#loop, &t.out, &t.alt_loop, &t.alt_out, &t.alt_trans_in, &t.alt_trans_out]);
        let details = a.details.iter().map(|d| &d.sound);
        if tracks.chain(details).flatten().any(|s| sound_changed(old, new, s)) {
            return true;
        }
        match a.remastered.as_deref() {
            Some(peer) if depth == 0 && !peer.eq_ignore_ascii_case(path) => changed(old, new, peer, 1),
            _ => false,
        }
    }
    changed(old, new, path, 0)
}

fn same_wwise_loop(old: &SoundPlan, new: &SoundPlan, before: &LoopingSoundDefinition, after: &LoopingSoundDefinition) -> bool {
    if !after.wwise {
        return false;
    }
    let (Some(before), Some(after)) = (before.tracks.first(), after.tracks.first()) else {
        return before.tracks.is_empty() && after.tracks.is_empty();
    };
    [&before.r#in, &before.r#loop, &before.out].into_iter().zip([&after.r#in, &after.r#loop, &after.out]).all(|(a, b)| {
        paths_equal(a.as_deref(), b.as_deref())
            && a.as_deref().is_none_or(|path| match (old.sound(path), new.sound(path)) {
                (Some(old), Some(new)) => old.events == new.events,
                (None, None) => true,
                (Some(_), None) | (None, Some(_)) => false,
            })
    })
}

/// Where an impulse came from, beyond its role (`SoundWorld::impulse_from`).
#[derive(Debug, Clone, Copy, Default)]
struct ImpulseSource {
    /// The effect run that made it (cancelled with the run while waiting).
    effect: Option<EffectKey>,
    /// Which run of its role it is.
    occurrence: Option<OccurrenceId>,
    /// It plays detached, in world space, where it fired (an effect part's
    /// world-space flag, `EffectSound::world_space`).
    detached: bool,
    /// The request's scale (an effect part's A and/or B input,
    /// `EffectSound::type_scales`); `None`: no scale.
    scale: Option<f32>,
    /// Halo 4 / H2AMP: the game posts it through the object impulse (H4
    /// `0x14020D230`, H2AMP `0x140208ED0`), whose location, slot 0 and
    /// first-person bit place it ([`SoundWorld::object_impulse_placement`]).
    /// `None`: an emitter post, or a producer whose path was not traced.
    object_impulse: Option<ObjectImpulse>,
    /// A footstep's: the game gives it the contact point's location and no
    /// tracker (Ares `material_effect_create_sounds`), so its object's root
    /// does not decide whether it starts.
    contact: bool,
    /// The world point it plays at, with no object (a Halo 2 foot contact's:
    /// [`SoundWorld::halo2_contact_point`]); `None`: at its marker.
    point: Option<[f32; 3]>,
}

/// How an animation cue event matched its owner's cue table.
enum CueMatch {
    One(crate::sound::game_sound::AnimationSoundCue),
    None,
    /// The event named the owner's graph and several supplying graphs have
    /// such a row: their names.
    Ambiguous(Vec<String>),
}

/// The cue an `AnimationCue` event names in `sounds` (the owner's table,
/// keyed `owner_key`): the row whose supplying graph, clip, frame and
/// ordinal all match (inherited-audio.md #3: carry the `(graph,
/// graph-local clip)` key through to dispatch; a child clip and an
/// inherited parent clip can share a local index, ordinal and frame). An
/// event that names the owner's own graph rather than the supplying one is
/// matched by clip, frame and row only when a single supplying graph has
/// such a row; otherwise it is ambiguous and plays nothing.
fn match_cue(cues: &[crate::sound::game_sound::AnimationSoundCue], graph: &str, owner_key: &str, animation: u16, ordinal: u16, frame: u16) -> CueMatch {
    let row = |c: &&crate::sound::game_sound::AnimationSoundCue| c.animation == animation && c.ordinal == ordinal && c.frame == frame;
    if let Some(c) = cues.iter().filter(row).find(|c| c.graph.eq_ignore_ascii_case(graph)) {
        return CueMatch::One(c.clone());
    }
    if !graph.eq_ignore_ascii_case(owner_key) {
        return CueMatch::None;
    }
    let candidates: Vec<&crate::sound::game_sound::AnimationSoundCue> = cues.iter().filter(row).collect();
    let mut graphs: Vec<String> = candidates.iter().map(|c| c.graph.to_ascii_lowercase()).collect();
    graphs.sort();
    graphs.dedup();
    match (graphs.len(), candidates.first()) {
        (1, Some(c)) => CueMatch::One((*c).clone()),
        (0, _) | (_, None) => CueMatch::None,
        _ => CueMatch::Ambiguous(graphs),
    }
}

/// The location an effect loop slot names, when it no longer resolves on
/// `owner` (Halo 2 onward; see `SoundWorld::gate_effect_loop_locations`).
/// Only an owner with a model can lose a location; an empty name is the
/// origin, and a location of an owner without a model stands there too.
fn effect_location_lost(game: GameId, owner: &WorldOwner, l: &OwnerLoop) -> Option<String> {
    if game == GameId::HaloCe || l.producer != ProducerKind::Effect || l.effect.is_none() || owner.planned.model.is_none() {
        return None;
    }
    let position = l.marker?;
    owner.marker_lost(position).then(|| owner.marker_name(position).to_owned())
}

/// A Wwise loop's run in its emitter key (`sound_wwise_emitters`): its
/// effect run's instance (each effect record gets its own game object, H4
/// handler case `0x19`), [`crate::sound::sound_wwise_emitters::ATTACHMENT_RUN`]
/// for an attachment's.
fn wwise_loop_run(l: &WwiseLoop) -> u32 {
    l.effect.map_or(crate::sound::sound_wwise_emitters::ATTACHMENT_RUN, |e| e.instance)
}

/// `a + b`, component-wise.
fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

/// Put a Wwise loop in the owner's first free slot; its index.
fn add_wwise_loop(owner: &mut WorldOwner, l: WwiseLoop) -> usize {
    match owner.wwise_loops.iter().position(Option::is_none) {
        Some(i) => {
            owner.wwise_loops[i] = Some(l);
            i
        }
        None => {
            owner.wwise_loops.push(Some(l));
            owner.wwise_loops.len() - 1
        }
    }
}

/// A loop's inputs from its owner's functions this update.
struct LoopInputs {
    /// The primary scale `0..=1` (`0` when unavailable, `1` without one).
    scale: f32,
    /// The alternate loop is the one to play (never without a function).
    alternate: bool,
    /// The primary scale function's name while it is off: the loop's
    /// activity gate is closed.
    unavailable: Option<&'static str>,
}

/// A definition's `encoding` index as admission's channel layout (mono 0,
/// stereo 1, quad 2, 5.1 3, codec 4, as the pools index them); unknown is
/// mono.
fn encoding_of(encoding: Option<u8>) -> Encoding {
    match encoding {
        Some(1) => Encoding::Stereo,
        Some(2) => Encoding::Quad,
        Some(3) => Encoding::FivePointOne,
        Some(4) => Encoding::Codec,
        _ => Encoding::Mono,
    }
}

/// Reach's transmission source radius, world units: the `don't obstruct
/// distance` the obstruction ray is shortened by (research_w9 g3:67;
/// `reach_tag_test` `0x1400C3450`, run from `sound_render_deferred`
/// `0x1400CE2B0`, fills the 40-byte transmission entry's `+0x18`).
///
/// The first value that is **> 0**, in this order (not the nonzero overlay
/// of [`crate::sound::game_sound_spatialization::reach_distance_parameters`];
/// the two differ only for negative values):
/// 1. the source's override (sound `+0x5C`): only a sound scenery
///    placement's `override distance parameters` fill it (`0x1401EF490`
///    copies object `+432..+463`, written by `0x1405238B0` from the
///    placement; `0x14026F6A0` copies it into the loop's details);
/// 2. the playing pitch range's `distance parameters` (`0x140263E30`, +20);
/// 3. the definition's `playback/distance parameters` (`0x140263F30`, +0xC);
/// 4. the class's `distance parameters` (`0x14026CEB0`, +0x3C), taken as
///    is (it may be 0; a non-finite value reads 0).
///
/// Unspatialized sources (the background bed, first-person and 2D) get 0:
/// the unspatialized cluster entry writes position origin and radius 0.
/// [Inferred: impulse request paths leave the source override zeroed; the
/// register-store scan found no other producer.]
pub fn reach_transmission_radius(sound: &SoundDefinition, class: Option<&SoundClass>, pitch_range: Option<usize>, placement: Option<&crate::sound::game_sound_spatialization::PlacementOverride>) -> f32 {
    let positive = |v: f32| (v.is_finite() && v > 0.0).then_some(v);
    placement
        .and_then(|p| positive(p.envelope.dont_obstruct))
        .or_else(|| pitch_range.and_then(|i| positive(sound.pitch_range_distance(i).envelope.dont_obstruct)))
        .or_else(|| positive(sound.playback.envelope.dont_obstruct))
        .unwrap_or_else(|| class.map(|c| c.default_envelope.dont_obstruct).filter(|v| v.is_finite()).unwrap_or(0.0))
}

// ---------------------------------------------------------------------------
// Reach: Sapien's object activation and the looping-sound cluster gate

/// A type's own activation rule (Reach `object_type_compute_activation`,
/// Sapien `0x14109C060`, the type parts' `compute activation` at `+160`;
/// tried only for the types of mask `0x2C0`: scenery, machine, sound
/// scenery, in `object_should_be_active` `0x14108E3E0`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ReachCustomActivation {
    /// No rule of its own: its location's cluster decides.
    #[default]
    None,
    /// Sound scenery (`0x140928590`): active when any cluster its bounding
    /// sphere reaches (the object's cluster references, `0x141080A80` /
    /// `0x141081360`) is activated. With no cluster the rule does not
    /// decide and the location's cluster does.
    Clusters(Vec<ClusterReference>),
    /// A door machine (`0x141132F80`, Ares `machine_compute_activation`):
    /// active when either cluster of any of its door portals is activated;
    /// with door portals the rule always decides, so an inactive door's
    /// location is not consulted. The list holds both clusters of each
    /// portal.
    DoorPortals(Vec<ClusterReference>),
}

/// One object as Reach's Sapien sees it for activation.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ReachActivationObject {
    /// The cluster holding its location (its bounding-sphere centre);
    /// `None` outside every cluster.
    pub location: Option<ClusterReference>,
    pub custom: ReachCustomActivation,
    /// Its ultimate parent's index in the same list (its own for a root):
    /// a child is active with its parent (`object_should_be_active` asserts
    /// a root; activation carries the children).
    pub root: usize,
}

/// Which objects Reach's Sapien refreshes the looping sounds of, by
/// gate (b) of the emitter walk: `true` where it refreshes them.
///
/// **What Sapien does.** Sapien opens every scenario through
/// `main_game_launch` (`sapien_cmd_open_scenario` → `0x1404E76B0`) with the
/// launch options' default game mode, campaign (`0x1404BFAA0` writes mode
/// 1; only the console's game-mode commands change it), so the cluster PVS
/// is computed (`game_globals+0x1EAD3`, set by `0x1404BC0F0` for campaign
/// alone; any other mode fills every PVS) and no object is active by mode
/// (`object_should_be_active` `0x14108E3E0`: `always active` flag or mode
/// multiplayer). In the editor `game_compute_pvs` (`0x1404B9BA0`, Ares
/// `game.cpp:3422`) takes the zone set's PVS row of the **camera's
/// cluster** (`game_in_editor` `0x140100160`: the first active output
/// user's observer camera, `0x14049AD70` → `0x1405609D0`), where the game
/// combines its players' rows; `game_update_pvs` (`0x1404C2C80`) makes that
/// the cluster activation. An object is active when its type's rule says so
/// ([`ReachCustomActivation`]) or its location's cluster is activated.
///
/// The looping-sound walk (`0x1405A6610`, the same code as `reach_tag_test`
/// `0x1401F2F80`) then skips an object that is not active unless a valid
/// listener's cluster sees the object's cluster in the zone set's PVS
/// (`location_potentially_audible` `0x140435BA0`); an object outside every
/// cluster, or a listener outside every cluster, is skipped. Sapien's
/// listener is that camera (Ares `refresh_listener`: no unit, the observer
/// camera), so the camera is both the activation point and the listener.
///
/// `camera`: the camera's cluster, `None` outside every cluster (every
/// object then is skipped: the activation is empty and the listener has no
/// cluster). `pvs(from, to)`: whether `from`'s row holds `to`, doors open
/// (`scenario_zone_set_pvs_get_row(…, false)` in both places); a pair the
/// rows do not cover is not visible.
///
/// Not modelled, as the preview has none of them: the `always active` flag
/// (set only by scripts, cinematics and custom animations), a device's
/// transient `force update` bit, the clusters AI and a scripted PVS
/// cluster add to the activation, and sky objects (scenery with sky
/// visibility, gated by the visible-sky mask instead of the PVS).
pub fn reach_sapien_refreshed(objects: &[ReachActivationObject], camera: Option<ClusterReference>, pvs: impl Fn(ClusterReference, ClusterReference) -> bool) -> Vec<bool> {
    let seen = |c: ClusterReference| camera.is_some_and(|camera| pvs(camera, c));
    let active: Vec<bool> = objects
        .iter()
        .map(|o| match &o.custom {
            ReachCustomActivation::DoorPortals(sides) => sides.iter().any(|&c| seen(c)),
            ReachCustomActivation::Clusters(clusters) if !clusters.is_empty() => clusters.iter().any(|&c| seen(c)) || o.location.is_some_and(seen),
            _ => o.location.is_some_and(seen),
        })
        .collect();
    objects.iter().map(|o| active.get(o.root).copied().unwrap_or(false) || o.location.is_some_and(seen)).collect()
}

/// Reach Sapien's activation inputs for every level object
/// ([`reach_sapien_refreshed`]), built once per level load: each
/// `Level::objects` entry's location, type rule and root as loaded.
/// [`Self::unrefreshed`] answers per update, re-locating only the objects
/// the host moved.
#[derive(Debug, Clone, Default)]
pub struct ReachSapienActivation {
    objects: Vec<ReachActivationObject>,
    /// Per object: its bounding sphere (centre, radius) as loaded and the
    /// transform it was loaded with (a child: its root's), from which a
    /// move re-places it.
    spheres: Vec<([f32; 3], f32, [f32; 12])>,
    /// Per object: whether it is a sound scenery (its rule's clusters are
    /// re-walked when it moves).
    sound_scenery: Vec<bool>,
}

impl ReachSapienActivation {
    /// Bound the activation to the same object indices the poses use.
    pub fn build(level: &crate::scenario::scenario_zone_state::Level, objects: &crate::objects::object_placement::LevelObjects) -> Self {
        let doors = reach_door_portal_sides(level);
        let mut out = ReachSapienActivation::default();
        for (index, row) in objects.iter() {
            let placement = match row.origin {
                ObjectOrigin::Placed { placement, .. } => level.scenario.placements.get(placement as usize),
                ObjectOrigin::VariantChild { .. } | ObjectOrigin::Held { .. } | ObjectOrigin::Sky { .. } | ObjectOrigin::Made | ObjectOrigin::Opened => None,
            };
            let (root, transform) = objects.get(row.root).map_or((index, row.transform), |root| (row.root, root.transform));
            let BoundingSphere { center, radius } = row.sphere;
            let location = row.cluster.or_else(|| level.cluster_at(center));
            let custom = match row.kind {
                ObjectType::SoundScenery => ReachCustomActivation::Clusters(reach_sphere_clusters(level, location, center, radius)),
                ObjectType::Machine => placement.and_then(|p| doors.get(&p.unique_id).cloned()).map_or(ReachCustomActivation::None, ReachCustomActivation::DoorPortals),
                _ => ReachCustomActivation::None,
            };
            out.objects.push(ReachActivationObject { location, custom, root: root.at() });
            out.spheres.push((center, radius, transform));
            out.sound_scenery.push(row.kind == ObjectType::SoundScenery);
        }
        out
    }

    /// The level objects Reach's Sapien does not
    /// refresh the looping sounds of with the camera in `camera`
    /// ([`reach_sapien_refreshed`]), for the host's `SoundStep::skipped`.
    /// `moved`: the objects standing elsewhere
    /// than loaded, and their transform now; a child follows its moved
    /// root by the same rigid change.
    ///
    /// `None` when the gate cannot be computed: the level stores no
    /// zone-set PVS (a single BSP load), or the camera's cluster was not
    /// looked up (`ListenerCluster::resolved` false).
    pub fn unrefreshed(&self, level: &crate::scenario::scenario_zone_state::Level, camera: ListenerCluster, moved: &[(ObjectIndex, [f32; 12])]) -> Option<Vec<ObjectIndex>> {
        let rows = level.portals.zone_set_pvs.as_ref()?;
        if !camera.resolved {
            return None;
        }
        let camera = camera.reference();
        let mut objects = std::borrow::Cow::Borrowed(&self.objects);
        if !moved.is_empty() {
            let moved: HashMap<_, _> = moved.iter().map(|(object, transform)| (object.at(), transform)).collect();
            let list = objects.to_mut();
            for (index, o) in list.iter_mut().enumerate() {
                let Some(now) = moved.get(&o.root) else { continue };
                let (center, radius, loaded) = self.spheres[index];
                let center = transform_point(&compose(now, &affine_inverse(&loaded)), center);
                o.location = level.cluster_at(center);
                if self.sound_scenery[index] {
                    o.custom = ReachCustomActivation::Clusters(reach_sphere_clusters(level, o.location, center, radius));
                }
            }
        }
        let refreshed = reach_sapien_refreshed(&objects, camera, |from, to| rows.test(from, to, false).unwrap_or(false));
        Some(refreshed.into_iter().enumerate().filter(|(_, refreshed)| !refreshed).map(|(index, _)| ObjectIndex(index as u32)).collect())
    }
}

/// The clusters a sphere reaches from its location's cluster (the
/// object's cluster references); none outside every cluster.
fn reach_sphere_clusters(level: &crate::scenario::scenario_zone_state::Level, location: Option<ClusterReference>, center: [f32; 3], radius: f32) -> Vec<ClusterReference> {
    location.map_or_else(Vec::new, |start| {
        crate::structures::cluster_partitions::structure_clusters_in_sphere(&level.portals, start, crate::structures::cluster_partitions::engine_point(center), radius, usize::MAX)
    })
}

/// Each door machine's door portals' clusters, by its placement's unique
/// id: the active zone set's `portal=>device mapping` (per BSP, a device's
/// `first game portal index` and count) through its `game portal to portal
/// map` to the structure portal and its two clusters (Sapien
/// `0x140928E00`, Ares `game_get_machine_door_portal_reference`; the
/// association the obstruction world reads for the same doors).
fn reach_door_portal_sides(level: &crate::scenario::scenario_zone_state::Level) -> HashMap<u32, Vec<ClusterReference>> {
    use crate::scenario::scenario_zone_sets::BspSelection;
    let mut out: HashMap<u32, Vec<ClusterReference>> = HashMap::new();
    let BspSelection::ZoneSet(set) = level.selection else { return out };
    let Some(pvs) = level.scenario.zone_sets.get(usize::from(set)).and_then(|z| z.pvs_index).and_then(|i| level.scenario.zone_set_pvs.get(usize::from(i))) else { return out };
    for (bsp, map) in pvs.device_maps.iter().enumerate() {
        let Ok(bsp) = u8::try_from(bsp) else { break };
        let Some(structure) = level.portals.bsp(bsp) else { continue };
        for &(unique_id, first, count) in &map.associations {
            let (Ok(first), Ok(count)) = (usize::try_from(first), usize::try_from(count)) else { continue };
            let sides = out.entry(unique_id as u32).or_default();
            for game_portal in first..first + count {
                let Some(portal) = map.game_portals.get(game_portal).and_then(|&p| usize::try_from(p).ok()).and_then(|p| structure.portals.get(p)) else { continue };
                sides.push(ClusterReference { bsp, cluster: portal.back });
                sides.push(ClusterReference { bsp, cluster: portal.front });
            }
        }
    }
    out
}

#[cfg(test)]
mod reach_activation_tests {
    use super::*;

    fn c(cluster: u16) -> ClusterReference {
        ClusterReference { bsp: 0, cluster }
    }

    /// A PVS where each cluster sees itself and its listed neighbours.
    fn pvs(rows: &'static [(u16, &'static [u16])]) -> impl Fn(ClusterReference, ClusterReference) -> bool {
        move |from, to| from == to || rows.iter().any(|(f, seen)| *f == from.cluster && seen.contains(&to.cluster))
    }

    fn at(cluster: Option<u16>, root: usize) -> ReachActivationObject {
        ReachActivationObject { location: cluster.map(c), custom: ReachCustomActivation::None, root }
    }

    /// The camera's row decides: an object in a cluster the camera's
    /// cluster sees is refreshed, one in a cluster it cannot see is not,
    /// and one outside every cluster never is.
    #[test]
    fn the_camera_row_decides() {
        let objects = [at(Some(0), 0), at(Some(1), 1), at(Some(2), 2), at(None, 3)];
        let refreshed = reach_sapien_refreshed(&objects, Some(c(0)), pvs(&[(0, &[1])]));
        assert_eq!(refreshed, vec![true, true, false, false]);
        // From cluster 2 only cluster 2 is seen.
        let refreshed = reach_sapien_refreshed(&objects, Some(c(2)), pvs(&[(0, &[1])]));
        assert_eq!(refreshed, vec![false, false, true, false]);
    }

    /// A camera outside every cluster activates nothing and, as the
    /// listener, sees nothing: nothing is refreshed.
    #[test]
    fn a_camera_outside_every_cluster_refreshes_nothing() {
        let objects = [at(Some(0), 0), ReachActivationObject { location: Some(c(1)), custom: ReachCustomActivation::Clusters(vec![c(1)]), root: 1 }];
        assert_eq!(reach_sapien_refreshed(&objects, None, pvs(&[])), vec![false, false]);
    }

    /// Sound scenery is active when any cluster its sphere reaches is seen,
    /// though its centre's cluster is not.
    #[test]
    fn sound_scenery_reaching_a_seen_cluster_is_refreshed() {
        let reaching = ReachActivationObject { location: Some(c(2)), custom: ReachCustomActivation::Clusters(vec![c(2), c(1)]), root: 0 };
        let inside = ReachActivationObject { location: Some(c(2)), custom: ReachCustomActivation::Clusters(vec![c(2)]), root: 1 };
        assert_eq!(reach_sapien_refreshed(&[reaching, inside], Some(c(0)), pvs(&[(0, &[1])])), vec![true, false]);
    }

    /// A door machine is active when either side of a door portal is seen;
    /// inactive, it is still refreshed when the camera sees its location.
    #[test]
    fn a_door_machine_is_active_through_its_portals() {
        let door = |sides: Vec<u16>, location: u16, root: usize| ReachActivationObject {
            location: Some(c(location)),
            custom: ReachCustomActivation::DoorPortals(sides.into_iter().map(c).collect()),
            root,
        };
        // Sides 1|3, located in 3 (unseen): active through side 1.
        // Sides 3|4, located in 1 (seen): inactive, refreshed by the PVS.
        // Sides 3|4, located in 3: neither.
        let objects = [door(vec![1, 3], 3, 0), door(vec![3, 4], 1, 1), door(vec![3, 4], 3, 2)];
        assert_eq!(reach_sapien_refreshed(&objects, Some(c(0)), pvs(&[(0, &[1])])), vec![true, true, false]);
    }

    /// A child is active with its root, wherever its own location is.
    #[test]
    fn a_child_follows_its_root() {
        let objects = [at(Some(1), 0), at(Some(3), 0), at(Some(3), 3), at(Some(3), 3)];
        assert_eq!(reach_sapien_refreshed(&objects, Some(c(0)), pvs(&[(0, &[1])])), vec![true, true, false, false]);
    }
}

#[cfg(test)]
mod transmission_radius_tests {
    use super::*;
    use crate::sound::game_sound_spatialization::PlacementOverride;
    use crate::sound::sound_definitions::{DistanceEnvelope, DistanceParameters};

    fn with_obstruct(v: f32) -> DistanceEnvelope {
        DistanceEnvelope { dont_obstruct: v, ..DistanceEnvelope::default() }
    }

    #[test]
    fn the_first_positive_value_wins_in_chain_order() {
        let mut s = SoundDefinition::empty("s", GameId::HaloReach);
        s.playback.envelope = with_obstruct(3.0);
        s.pitch_range_distances.push(DistanceParameters { envelope: with_obstruct(2.0), ..DistanceParameters::default() });
        let mut class = SoundClass::unlimited(0, "c", 1.0, 10.0);
        class.default_envelope = with_obstruct(4.0);
        let placement = PlacementOverride { envelope: with_obstruct(1.0), ..PlacementOverride::default() };
        assert_eq!(reach_transmission_radius(&s, Some(&class), Some(0), Some(&placement)), 1.0);
        assert_eq!(reach_transmission_radius(&s, Some(&class), Some(0), None), 2.0);
        assert_eq!(reach_transmission_radius(&s, Some(&class), None, None), 3.0);
        s.playback.envelope = with_obstruct(0.0);
        assert_eq!(reach_transmission_radius(&s, Some(&class), None, None), 4.0);
        assert_eq!(reach_transmission_radius(&s, None, None, None), 0.0);
    }

    #[test]
    fn a_negative_value_falls_through_but_the_class_is_taken_as_is() {
        let mut s = SoundDefinition::empty("s", GameId::HaloReach);
        s.playback.envelope = with_obstruct(-5.0);
        let placement = PlacementOverride { envelope: with_obstruct(-1.0), ..PlacementOverride::default() };
        let mut class = SoundClass::unlimited(0, "c", 1.0, 10.0);
        class.default_envelope = with_obstruct(-2.0);
        assert_eq!(reach_transmission_radius(&s, Some(&class), None, Some(&placement)), -2.0);
    }

    #[test]
    fn the_forced_lowpass_gate_is_halo4_family_with_one_view_and_a_located_cluster() {
        let plan = SoundPlan::empty(GameId::Halo4);
        // No structure to locate the emitter in: no cluster, no forcing.
        assert!(!forced_lowpass_occludes(GameId::Halo4, &plan, [0.0; 3], None, 1));
        assert!(!forced_lowpass_occludes(GameId::Halo4, &plan, [0.0; 3], None, 2));
        assert!(!forced_lowpass_occludes(GameId::HaloReach, &SoundPlan::empty(GameId::HaloReach), [0.0; 3], None, 1));
    }

    /// A Halo 4 source below the slab (cluster 1, whose environment forces
    /// a 500 Hz low-pass) heard from above it (cluster 0): fully occluded.
    /// The same source heard from its own cluster is not, nor is one whose
    /// environment's cutoff is 0, nor one with two views.
    #[test]
    fn forced_lowpass_fully_occludes_a_source_in_another_cluster() {
        use crate::sound::sound_environment_definitions::{EnvironmentEntry, EnvironmentPlan, FilterPair};
        let entry = |cutoff_hz: f32| EnvironmentEntry {
            name: "e".into(),
            environment: Some("e".into()),
            room: None,
            aux: None,
            cutoff_distance: 5.0,
            interpolation_speed: 2.0,
            ce: None,
            forced_lowpass: Some(FilterPair { cutoff_hz, gain_db: 0.0 }),
        };
        let plan = |cutoff_hz: f32| {
            let mut plan = SoundPlan::empty(GameId::Halo4);
            plan.obstruction = Some(Arc::new(crate::sound::sound_obstruction::tests::world(-0.1, 0.1, 100.0)));
            // Cluster 0 has no environment; cluster 1 uses palette row 0.
            plan.environment = Some(Arc::new(EnvironmentPlan {
                game: Some(GameId::Halo4),
                environments: vec![entry(cutoff_hz)],
                clusters: vec![(0, vec![(None, None), (None, Some(0))])],
                ..EnvironmentPlan::default()
            }));
            plan
        };
        let (above, below) = ([0.0, 0.0, 1.0], [0.0, 0.0, -1.0]);
        let (from_above, from_below) = (Some(ClusterReference { bsp: 0, cluster: 0 }), Some(ClusterReference { bsp: 0, cluster: 1 }));
        let forced = plan(500.0);
        assert!(forced_lowpass_occludes(GameId::Halo4, &forced, below, from_above, 1));
        assert!(forced_lowpass_occludes(GameId::Halo2Amp, &forced, below, from_above, 1));
        assert!(!forced_lowpass_occludes(GameId::Halo4, &forced, below, from_below, 1), "same cluster as the listener");
        assert!(!forced_lowpass_occludes(GameId::Halo4, &forced, above, from_below, 1), "the source's cluster has no environment");
        assert!(!forced_lowpass_occludes(GameId::Halo4, &forced, below, from_above, 2), "two views");
        assert!(!forced_lowpass_occludes(GameId::Halo4, &plan(0.0), below, from_above, 1), "cutoff 0 forces nothing");
    }
}

/// Halo 4 / H2AMP's forced low-pass on an emitter (research wave 9, g0:78
/// (c); H4 `0x14034EFA0`, feeding `0x14034B5C0` →
/// `SetObjectObstructionAndOcclusion`): the emitter's BSP cluster leads to
/// its scenario palette row and that row's `sound_environment`; when
/// `0x1401F76F0() <= 1` (one local view; the preview always has one) and
/// the environment's `lowpass settings` cutoff is above 0, the occlusion
/// becomes `a + b − a·b` with `b = 1`, which is full occlusion. The Hz
/// value and `output gain` are not read on this path (Reach's Hz form is
/// [`crate::sound::sound_environment_state::reach_filter_targets`], Reach
/// only). Skipped for other titles, two or more views, a cluster with no
/// environment, or a cutoff ≤ 0. [Not traced: whether `never obstruct`
/// bypasses it.]
fn forced_lowpass_occludes(game: GameId, plan: &SoundPlan, position: [f32; 3], listener: Option<ClusterReference>, views: usize) -> bool {
    if !matches!(game, GameId::Halo4 | GameId::Halo2Amp) || views > 1 {
        return false;
    }
    let (Some(world), Some(environment)) = (plan.obstruction.as_ref(), plan.environment.as_ref()) else { return false };
    let Some(at) = world.locate(position) else { return false };
    // Only a source in another cluster than the listener's: H4's caller
    // `0x14034f230` reaches `0x14034EFA0` only when the listener's cluster
    // differs from the source's (a shared cluster skips to `0x14034FA20`).
    // The source's `+0x16` byte gate there is not traced.
    if listener == Some(at) {
        return false;
    }
    let Some((_, row)) = environment.clusters.iter().find(|(b, _)| *b == u16::from(at.bsp)) else { return false };
    let Some(&(_, Some(palette))) = row.get(usize::from(at.cluster)) else { return false };
    environment.environments.get(usize::from(palette)).and_then(|e| e.forced_lowpass).is_some_and(|f| f.cutoff_hz.is_finite() && f.cutoff_hz > 0.0)
}

/// A stop reason as the rule that made it, with the title's native code
/// where measured (h3-channels.md, reach-impulses.md).
fn stop_rule(game: GameId, reason: StopReason) -> String {
    let rule = match reason {
        StopReason::DuplicateStart => "the same definition already starting on this owner at this moment",
        StopReason::PerObject => "`max sounds per object`",
        StopReason::PerObjectPerClass => "`max sounds per object per class`",
        StopReason::PerTag => "`max sounds per tag`",
        StopReason::PerClass => "`max sounds per class`",
        StopReason::Speech => "the speaker's new line",
        StopReason::NoChannel => "no free channel and no weaker incumbent",
        StopReason::Preempted => "a stronger sound in the channel search",
        StopReason::UnsupportedFormat => "no channel type playing its format",
    };
    match reason.code(game) {
        Some(code) => format!("{rule} (native stop reason {code})"),
        None => rule.to_owned(),
    }
}

fn paths_equal(a: Option<&str>, b: Option<&str>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => a.eq_ignore_ascii_case(b),
        (None, None) => true,
        _ => false,
    }
}

#[path = "sound_combined_halo2.rs"]
mod sound_combined_halo2;

#[cfg(test)]
#[path = "sound_world_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "sound_range_halo2_tests.rs"]
mod range_halo2_tests;

#[cfg(test)]
mod plan_adoption_tests {
    use super::*;
    use crate::game::world_clock::WorldClock;
    use crate::sound::sound_obstruction::{DoorDevice, DoorOccluder, tests::world as two_clusters};

    #[test]
    fn replacing_obstruction_keeps_an_absent_door_released() {
        let game = GameId::Halo3;
        let machine = ObjectIndex(3);
        let above = ClusterReference { bsp: 0, cluster: 0 };
        let below = ClusterReference { bsp: 0, cluster: 1 };
        let structure = || {
            let mut world = two_clusters(-0.001, 0.001, 1.0);
            world.devices.push(DoorDevice { unique_id: 3, created: Some(machine), bsp: 0, game_portals: 0..1, occlusion_bounds: (0.0, 1.0) });
            world.doors.push(DoorOccluder { bsp: 0, game_portal: 0, sides: [vec![above], vec![below]], candidates: Vec::new(), near_clusters: None });
            world.set_machine_position(game, machine, 0.0);
            Arc::new(world)
        };
        let mut plan = SoundPlan::empty(game);
        plan.obstruction = Some(structure());
        let mut sound = SoundWorld::new(WorldId { slot: 0, generation: 1 }, Arc::new(plan.clone()));
        let mut clock = WorldClock::new(60.0);
        let mut step = SoundStep {
            plan: plan.id,
            step: clock.advance_ticks(1),
            listener: ListenerState::default(),
            listener_teleported: false,
            listener_cluster: ListenerCluster { bsp_cluster: Some((0, 0)), resolved: true },
            owners: &[],
            absent: &[SourceOwner::Object(machine)],
            skipped: &[],
            events: &StepEvents::default(),
            colliders: None,
            rain: 0.0,
            raining: None,
            underwater: None,
        };
        sound.advance(&step);
        let replacement = structure();
        let loss = || replacement.obstruct_detail(game, [0.0, 0.0, 2.0], [0.0, 0.0, -2.0], 0.0).door_occlusion;
        assert_eq!(loss(), 1.0);
        plan.obstruction = Some(Arc::clone(&replacement));
        sound.reconcile(Arc::new(plan));
        assert_eq!(loss(), 0.0);

        step.step = clock.advance_ticks(1);
        step.listener_cluster.bsp_cluster = None;
        sound.advance(&step);
        assert_eq!(sound.observer.reference(), Some(above));
        assert_eq!(loss(), 0.0);
    }
}
