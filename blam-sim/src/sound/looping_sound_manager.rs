//! Ares `sound/looping_sound_manager`: the classic loop controller (Halo CE
//! through Reach), one per live loop, with the choice queues the session
//! plays from (spec §2.3, §6.1; classic.md §3).
//!
//! A controller owns its tracks' state machines (in → loop → out, the
//! alternate states and their transitions), its details' timers and every
//! random draw. It never waits for a frame to choose a successor: it keeps
//! each track's queue [`SoundSettings::queue_ahead_ms`] of queued time
//! ahead (else [`SoundSettings::queue_depth`] pieces, while a piece's length
//! is unknown) and tops it up when playback reports a piece consumed.
//!
//! References: the successor table (H2–Reach, classic.md §3) and Ares
//! `looping_sound_manager.cpp:318–352, 391–409, 738–890, 1256–1284,
//! 1727–1741, 2007–2042, 2286–2314`; Halo CE's five-reference tracks per
//! MCC `0x884620`. Regression cases: alternate interruption
//! (`h2-alternate-interrupt.md`), crossfade reversal (`h2-layers.md`),
//! detail timing (`reach-timing.md`), the natural-end rules
//! (`ce-natural-retirement.md`), retries (`reach-refresh.md`,
//! `reach-unequal.md`) and synchronized tracks (`reach-rows.md`).
//!
//! **Crossfades** (h2-layers.md: "reversing halfway reuses the original
//! voice"). A crossfading alternate switch starts the incoming body as a
//! new request and ramps the outgoing one to silence over the crossfade
//! (`D + 1` ms), keeping its queue; it retires at the end. Switching back
//! before then ramps the original back up and makes it the track's head
//! again: no draw, no restart, no third voice.
//!
//! **Halo 2 paired loops** (h2-paired-loops.md, h2-frontend.md). Given
//! the original definition, a controller in remastered mode creates a peer
//! controller for its `remastered looping sound` (`0x455790`), also later
//! when the edition is switched on with none yet (the editor's explicit
//! creation). The two advance independently; the edition selects the
//! audible one by gain: a loop flagged `legacy only` (`0x100`) is silent
//! in remastered mode, `remastered only` (`0x200`) in legacy mode
//! (`0x4F21E8`: the excluded voice gets −64 dB, written as zero). A normal
//! stop reaches the peer only in remastered mode (`0x455850`: commands
//! `(2, 2)` remastered, `(2, 1)` legacy); a forced stop retires both.
//! An object's attachment record never uses this built-in peer: the game
//! gates its peer record on the peer's own definition (`0x451950` →
//! `0x457FB0`, the record's `+12` set by `0x455790`), so the world runs
//! that peer as a slot of its own with its own range gate (the world is
//! handed the definition with its redirect cleared;
//! `sound_combined_halo2`).
//!
//! **Retries** (reach-refresh.md). A track whose component failed (a
//! missing tag or recording, an error ending) is retried at each update
//! while the loop runs; Reach rejoins with a 500 ms fade-in. The surviving
//! tracks keep their voices, choices, histories and generators.
//!
//! **Generators and histories.** Reach gives every track its own generator
//! and history (`0x140270A20`: controller `+200`/`+204`, stride 56), the
//! same seed for all tracks when the loop synchronizes
//! (`0x14027CAF0`, flags `0x30`); details draw from the loop's. Halo 2
//! shares a pitch range's played mask across emitters when the world
//! lends its store ([`LoopContext::shared_histories`], h2-shared.md).
//!
//! **Reach markers and layers** (loop-scheduler.md "Reach master tracks,
//! marker windows and empty layers"). A track's marker gate is open while
//! the signed difference between the marker counter and the counter
//! stamped at the track's last marker chunk is below 2 (`0x1405B97C0`;
//! ages 0 and 1 pass, 2–4 fail, no stamp fails). With `make fades wait for
//! markers` set and the gate closed, a stop's authored fade bits are
//! suppressed; the missing-end fallback can still fade, by the normal
//! duration, and the alternate end is still chosen from the authored flags
//! (`0x14027423D`). Layer zero is always active; layers 1–4 are active
//! when `mask & (1 << layer)`; `make layer wait for markers` with a closed
//! gate keeps the prior state; a change ramps the track's control gain
//! over the layer fade once (`0x140272D00` captures the fade only on a
//! change). The inputs are the owner's: [`LoopingSoundController::set_layer_mask`]
//! (Reach scripts' `sound_looping_activate_layer` /
//! `sound_looping_deactivate_layer`; empty by default, as at creation) and
//! [`LoopingSoundController::stamp_marker`] /
//! [`LoopingSoundController::set_marker_counter`]: the world sets the
//! counter to its sound update count before each drive (Reach
//! `0x1400D0140` increments it once per update) and a
//! [`PlaybackFeedback::ChunkMarker`] (the session finished a chunk whose
//! flags hold bit 27 or 29, `0x1405B8D40`) stamps the track whose voice
//! played it. A recording with no marker chunk never opens its gate, the
//! native result for a source with no marker.
//!
//! **Synchronized tracks** (sync-pcm.md "What the controller
//! synchronizes"; reach-timing.md). The tracks a `synchronize tracks` loop
//! starts together form one group ([`LoopingSoundController::sync_group`]):
//! the session holds their first pieces until every live member is ready
//! and starts them on one frame. A track that rejoins later starts alone.
//!
//! **Codec changes** (research w9 g3:78; H3 `0x18017AA04`, Reach
//! `0x140274610` → `0x1400CA790`). Halo 3, ODST and Reach queue a track's
//! next state on the same voice only when its definition has the playing
//! one's format; otherwise the voice drains with no fade and ends, and the
//! track restarts as a new request on the next update after the end, never
//! overlapping it (from `in` / `alt trans in`, landing on the body, with
//! the 500 ms fade-back-in: Ares `looping_sound_manager.cpp:720–812`, Reach
//! `0x140273020`). A normal stop in between plays its stop state as that
//! new request.
//!
//! **Lost voices** ([`LoopingSoundController::lose_voice`]). A track's main
//! voice taken by admission is stopped, not kept silent: the games delete
//! the preempted sound and the loop tracker clears the track's primary
//! sound, and the next refresh starts the track again as a new sound that
//! asks admission again. The track keeps its logical state; the new sound
//! starts from chunk 0 of a new body permutation, not at the elapsed phase.
//!
//! **Pitch** (`LoopingSoundController::update_pitch`,
//! [`crate::sound::sound_pitch_ranges`]). From Halo 2 to Reach a track has a
//! pitch scale that follows the loop's scale no faster than its sound's
//! `maximum bend per second`, and at each update the pitch it gives picks
//! the track's pitch range again (Halo 2 tag_test `0x4F2830`; Ares
//! `looping_sound_manager.cpp:1127–1253`; ODST tag_test `0x140571CA0`; Reach
//! Sapien `0x140753950`). A better range starts as a second sound, and the
//! two crossfade over 0.75 s. Where the sound's ranges overlap, every range
//! the pitch is inside plays at once, each at the level the pitch gives it.
//! A sound keeps the random pitch it was created with. The world reads each
//! voice's pitch and range level through [`LoopingSoundController::track_voice`].
//! Halo CE limits each channel's own pitch and crossfades over 0.5 s
//! (tag_test `0x886E60`).
//!
//! **A tag edit** ([`LoopingSoundController::take_edit`]). The games load a
//! tag once, so what an edit does to a loop that runs is the preview's to
//! say: a track whose recordings the edit left alone keeps its voices, its
//! queue, its generator and its histories and takes the new numbers over; a
//! track that plays other recordings now is cut and starts again.
//!
//! **Preview deviations** (spec §6.1 step 1): pieces are drawn ahead into
//! the queue rather than at each piece's end; the queue covers
//! `queue_ahead_ms` of queued time (h2-starve.md), counting pieces
//! (`queue_depth`) only while a queued piece's length is unknown (an FMOD
//! bank piece the tag gives no frame count for);
//! an early marker transition is taken one update after the marker chunk
//! finished (the session reports it afterwards), not on its last frame;
//! other state changes happen at piece ends; a loop started by an `in` counts
//! as a loop sound from its second body piece on, where the game counts it
//! from the first one's last chunk
//! (`TrackSoundKind::Loop`); the scale's gain reaches the voices through
//! spatialization, not through this controller; fades are the session's
//! ramps (their curve is [`crate::sound::sound_classes::LoopFadeCurve`]; a
//! Reach track's explicit fade modes are read into
//! [`crate::sound::looping_sound_definitions::TrackFadeModes`] for the
//! world to map). A track whose layer is off keeps its voice running at
//! silence (the native layer fade is a gain value captured on a change), so
//! turning the layer on fades it in in step with the others **\[traced:
//! Reach 360 `sound_refresh_looping` `0x8331ABB0` starts every track's sound
//! whatever its layer and only calls `looping_sound_track_datum::
//! set_layer_active` `0x8331C7F0`, which captures the current
//! `get_gain_db` `0x8331CE00` and the render time on a change;
//! `get_gain_db` interpolates from that gain toward the track's gain (on,
//! `fade in duration`/mode) or −64 dB (off, `fade out duration`/mode), and
//! `process_looping_sounds` `0x8331EA90` writes it into the playing sound's
//! gain\]**.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use blam_tags::game::GameId;

use crate::game::world_clock::TickTime;
use crate::sound::game_sound::{ImpulseRequest, impulse_piece, impulse_piece_promoted};
use crate::sound::game_sound_spatialization::{TrackVoice, scale_modifiers};
use crate::sound::looping_sound_definitions::{DetailFlags, DetailPeriod, LoopDetail, LoopTrack, LoopingSoundDefinition};
use crate::sound::sound_classes::{SoundClass, SoundClasses, SoundTables};
use crate::sound::sound_commands::{PieceKind, PlaybackFeedback, Piece, QueueMode, RequestAllocator, SilenceReason, SoundSettings};
use crate::sound::sound_definitions::SoundDefinition;
use crate::sound::sound_ids::{MediaId, QueueGeneration, RequestId};
use crate::sound::sound_media::MediaSource;
use crate::sound::sound_permutations::{ChosenPermutation, DrawStage, PermutationHistory, PromotionState, SelectionRequest, SoundRandom, choose_permutation};
use crate::sound::sound_pitch_ranges::{MINIMUM_RANGE_GAIN_DB, PITCH_RANGE_FADE_MS, choose_pitch_range, is_active, played_pitch, range_gain_db, ranges_overlap, slew_halo1_cents, slew_pitch_scale};
use crate::sound::sound_rules::SoundRules;
use crate::sound::sound_world::SharedHistories;

/// Finds the `sound` definitions a loop names (the plan's table).
pub trait SoundLookup {
    fn sound(&self, path: &str) -> Option<Arc<SoundDefinition>>;
    /// What the kit's globals say about sound.
    fn tables(&self) -> &SoundTables;
    fn classes(&self) -> &SoundClasses {
        &self.tables().classes
    }
    /// The `sound_looping` definition at `path` (a Halo 2 peer's
    /// `remastered looping sound`); `None` when not prepared.
    fn looping(&self, path: &str) -> Option<Arc<LoopingSoundDefinition>> {
        let _ = path;
        None
    }
}

/// The level a muted or crossfaded-out voice is ramped to (the session's
/// silence; the games' −64 dB floor writes zero to the device,
/// h2-paired-loops.md `0x5D1D90`).
pub const SILENT_DB: f32 = -96.0;

/// Reach's re-entry fade of a retried track (reach-refresh.md: 500 ms,
/// not the track's own start fade).
pub const REACH_REENTRY_FADE_MS: f32 = 500.0;

/// The fade-in of a track's new sound when a refresh finds the track
/// without one (Ares `sound_inaudible_fade_back_in_time` = 0.5 s,
/// `0x180CDFD44`, applied at `looping_sound_manager.cpp:810` with
/// `_sound_fade_in_loop_component`; Reach `0x140273020`:
/// `0x1400CF660(1, 2, 0.5, new sound, NONE)`): the restart after a codec
/// drain, a voice lost to admission, a culled voice brought back.
pub const LOOP_COMPONENT_FADE_BACK_IN_MS: f32 = 500.0;

/// Halo CE: the fade-in of a track's `loop` sound when the loop is
/// created by the loop command (`haloce_mcc_tag_test` `0x884620`: a new
/// track sound under a nonzero refresh state takes `0x885EB0(0, 2.0,
/// sound, NONE)`; the `start` plays only under state 0). Used when an
/// attachment's record returns from a missed walk
/// (`SoundWorld::ce_refresh_attachment_activity`), and every other track
/// restart (a codec drain, a lost or culled voice:
/// `LoopingSoundController::resume_track`): a running loop's refresh is
/// state 1 too, so a track whose sound was deleted gets its new `loop`
/// sound with the same `0x885EB0(0, 2.0, …)` (`0x885069`). The other
/// `0x885EB0` callers are not track restarts: a track's fade-out at stop
/// and its crossfade into the alternate (its `fade out duration`), a
/// forced stop fade, the body under `fade in at start` at a start (its
/// `fade in duration`), the 0.5 s crossfade to a new pitch range
/// (`0x886E60`) and the 0.5 s fade back in range (`0x8829A0`).
pub const HALO1_LOOP_COMMAND_FADE_IN_MS: f32 = 2000.0;

/// The detail period tolerance (`reach_tag_test` `0x14025B2F0`: both
/// bounds within 0.0001 of zero are a zero period).
const ZERO_PERIOD: f32 = 0.0001;

/// What a controller reads each step.
pub struct LoopContext<'a> {
    pub game: GameId,
    /// The moment this update happens at.
    pub now: TickTime,
    pub tick_rate: f32,
    /// The loop's scale `0..=1` (an attachment's primary scale function, 1
    /// without one).
    pub scale: f32,
    /// Whether the loop is in its alternate state (a Reach vehicle engine's
    /// `load and cruise sound` function above 0.5, a script's request).
    pub alternate: bool,
    pub sounds: &'a dyn SoundLookup,
    pub requests: &'a mut RequestAllocator,
    pub settings: &'a SoundSettings,
    /// The world's shared played masks (h2-shared.md), lent for the call.
    /// Used under [`SoundRules::shared_random`] (Halo 2): every emitter of a
    /// sound reads and updates the same masks while the loop keeps its own
    /// previous choices. `None` keeps each loop's own history.
    pub shared_histories: Option<&'a mut SharedHistories>,
    /// The world's one random stream, lent for the call where the title
    /// draws from its global seed ([`SoundRules::shared_random`]: Halo 2,
    /// h2-layers.md); every draw of this controller (permutations, detail
    /// offsets, periods) then comes from it in the game's order. `None`
    /// keeps the loop's own generator.
    pub shared_random: Option<&'a mut SoundRandom>,
    /// Reach: the world's per-definition promotion state (lowercase path;
    /// [`PromotionState`], `reach_tag_test` `0x1400CAA40`). A detail's
    /// impulse start goes through the same impulse admission `0x1400CB8D0`
    /// as any one-shot (the loop update `0x140271BB0` calls it for each
    /// due detail), so its promotion rule is selected here too. Track
    /// sounds start through `0x140270D00`, which does not select one.
    /// `None`: no promotion (other titles, a context without the world).
    pub promotions: Option<&'a mut HashMap<String, PromotionState>>,
    /// Whether a new sound of a track component may be created now: a
    /// listener within the sound's maximum distance from the loop's source
    /// ([`LoopingSoundController`] asks before it draws a new sound's first
    /// piece, so a refused sound draws nothing). Halo 2's track sound start
    /// `0x4F2010` creates no sound when `0x433370` finds no listener within
    /// `0x4320B0` (the source's maximum override, else the sound's maximum,
    /// `0x4E78C0`); Halo 3's `looping_sound_new_sound` the same through
    /// `source_really_audible` (Ares `looping_sound_manager.cpp:1812–1815`).
    /// No −64 dB test: that belongs to impulses (`0x42E9F0`). `None`: no
    /// gate (other titles, the background bed at the listener).
    pub track_sound_gate: Option<&'a dyn Fn(&SoundDefinition) -> bool>,
}

/// Which part of a loop a request plays.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LoopPart {
    /// A track's main voice (in, loop, out and the alternates follow each
    /// other in one request's queue).
    Track(u16),
    /// A new CE body proposed for a live track. The old channel remains
    /// primary until the world admits its replacement.
    HaloCePitchChange { track: u16, outgoing: RequestId },
    /// A crossfading second voice of a track (an alternate crossfade, an
    /// overlapping transition).
    TrackOverlap(u16),
    /// A loop sound of a track in a pitch range of its own: the more
    /// suitable range the track crossfades to, or one of several
    /// overlapping ranges playing together. It may become the track's main
    /// voice.
    TrackRange(u16),
    /// A detail sound's impulse.
    Detail(u16),
}

/// What a controller asks the world to send (the world adds the voice's
/// spatial parameters and turns these into [`crate::sound::sound_commands::SoundOp`]s).
#[derive(Debug, Clone, PartialEq)]
pub enum LoopEmit {
    Start {
        request: RequestId,
        part: LoopPart,
        /// The sound the pieces were drawn from (its distances, class and
        /// cone place the voice).
        sound: Arc<SoundDefinition>,
        at: TickTime,
        generation: QueueGeneration,
        pieces: Vec<Piece>,
        /// A track (restored on resume) rather than a detail.
        persistent: bool,
        /// A detail's random offset from the loop's position, world units.
        offset: Option<[f32; 3]>,
        /// The track's or detail's own gain dB (on top of each piece's).
        gain_db: f32,
        /// Reach: the promotion rule a detail's impulse was selected under
        /// (sound `+216`, the admission candidate's); `-1` for none and for
        /// every track voice.
        promotion_rule: i8,
    },
    Queue { request: RequestId, generation: QueueGeneration, mode: QueueMode, pieces: Vec<Piece> },
    /// Let the queue finish, then end; or fade out over `fade_ms` first.
    Release { request: RequestId, at: TickTime, fade_ms: f32 },
    Cancel { request: RequestId, fade_ms: f32 },
    SetGain { request: RequestId, gain_db: f32, ramp_ms: f32 },
    /// Crossfade a track to a more suitable pitch range with equal power,
    /// each voice from its level now: `outgoing` to silence, `incoming` to
    /// `gain_db`. `from_silence`: `incoming` is new, or was not fading, and
    /// starts at silence.
    CrossfadePitchRange { outgoing: RequestId, incoming: RequestId, gain_db: f32, from_silence: bool, fade_ms: f32 },
    RestartHalo2BodyFade { request: RequestId, at: TickTime, fade_ms: f32 },
    /// A part could not play, and why (for the trace and the card).
    Silent { part: LoopPart, reason: SilenceReason, detail: String },
}

/// How a loop is stopped.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LoopStop {
    /// The game's own stop: `out` (or `alt out`) if available, fades per
    /// the track's flags.
    Normal,
    /// Fade everything out over this many milliseconds (a forced stop with
    /// an explicit duration, an owner deleted, the world retired).
    Fade(f32),
    /// The loop's datum is deleted (an owner deleted, a record no longer
    /// refreshed, a stopping copy replaced, the background changed): its
    /// track sounds are cut at once ([`crate::sound::sound_world::SOURCE_LOSS_STOP`]);
    /// its details go by their title's rule ([`detail_stop`]).
    Immediate,
}

/// Halo 3 / ODST: the fade of a detail whose tracker set its source's
/// `stop` and `long tail` bits (`stop with loop`, on the loop's stop
/// refresh or its deletion). Ares `refresh_sounds`
/// (`sound_manager.cpp:3382–3384`, `0x1801B90F0`):
/// `sound_start_fade(_sound_fade_mode_linear, _sound_fade_out_stopped,
/// 3.0f, …)`; ODST `atlas_tag_test` `0x140335FA0` (decompiled 2026-12-17):
/// a tracker miss whose source flags word is negative (bit 15, `long
/// tail`) writes the sound's fade mode `+198 = 0` (linear) and duration
/// `+204 = 3000` ms.
pub const HALO3_DETAIL_STOP_WITH_LOOP_FADE_MS: f32 = 3000.0;

/// What becomes of a playing detail sound when its loop stops normally
/// (`loop_deleted` false: the loop's stop refresh, the loop still alive and
/// playing its stop) or is deleted (`loop_deleted` true: [`LoopStop::Immediate`]).
/// [`detail_stop`] decides it per title.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DetailStop {
    /// Its tracker still succeeds: it plays on, following the loop.
    Tracked,
    /// It fades out over this many milliseconds, then ends.
    Fade(f32),
    /// It is stopped at once.
    Cut,
    /// Its tracker failed and nothing stops it: it plays on untracked,
    /// where its source last was, to its end (under the title's running
    /// inaudible test). The controller lets go of it
    /// ([`LoopingSoundController::take_untracked_details`]).
    Untracked,
}

/// The game's rule for a detail sound when its loop stops (`loop_deleted`
/// false) or its loop's datum is deleted (`loop_deleted` true). `flags`
/// are the detail's flags (read by option name), `fade_out_s` its own
/// `fade out duration` (Reach), and `class_stops` whether its sound's
/// class stops when attached to an object
/// ([`crate::sound::sound_loops_halo3::class_stops_when_attached_to_object`]:
/// `is speech`, `stops with object`, `stop when object dies`).
///
/// - **Halo CE** (`haloce_mcc_tag_test`, decompiled 2026-12-17): a detail
///   is an impulse sound (`0x883D20(…, 0x886B30, …)` from the loop update
///   `0x881F60`, kind `+2 = 0`) whose location callback `0x886B30` fails
///   only when the loop datum is gone. The sound update `0x8829A0` then
///   clears the callback (untracked, plays on) for a kind-0 sound unless
///   its class's speech byte is set (class table `0xC5BF88` stride 44,
///   byte `+8`: `unit_dialog` and the three `scripted_dialog_*` classes,
///   [`crate::sound::sound_classes::SoundClass::is_speech`]), which
///   deletes it (`0x886030`: the channel stopped, no fade). A normal stop
///   keeps the loop datum, so the detail stays tracked.
/// - **Halo 2** (`halo2_tag_test`, decompiled 2026-12-17): a detail is an
///   impulse (`0x4F1440` builds its request with tracker `0xC37DE0` →
///   `0x4F1150`; the loop update `0x4F2830` starts it through `0x42F9E0`
///   → `0x42FBA0`, which writes kind `+2 = 0`). `0x4F1150` fails only for
///   a loop datum that is gone; then `0x42D490` marks a kind-0 sound
///   untracked (`+4 |= 0x20`) and keeps it, unless its class has internal
///   flags `& 0xA` (`is speech`, `stops with object`) or flags `& 0x800`
///   (`stop when object dies`), which stops it.
/// - **Halo 3** (Ares `track_loop_detail_impulse_sound`,
///   `looping_sound_manager.cpp:2001–2010`, `0x18037FE30`) **and ODST**
///   (`atlas_tag_test` `0x14056FDB0`, decompiled 2026-12-17: loop gone or
///   loop `+94 == 2`, and detail flags `& 0x10`, sets source flags `|=
///   0xC000` and fails): with `stop with loop`, on the loop's stop refresh
///   or its deletion the tracker sets `stop` and `long tail` and fails, and
///   `refresh_sounds` fades the sound linearly over 3 s
///   ([`HALO3_DETAIL_STOP_WITH_LOOP_FADE_MS`]). Without it the tracker
///   follows a stopping loop, and fails only for a deleted one; then
///   `sound_track_and_update` (`sound_manager.cpp:1717–1739`; ODST
///   `0x140335D70`) keeps the impulse untracked unless its class stops
///   when attached to an object, which `refresh_sounds` stops at once
///   (`:3386`).
/// - **Reach** (`reach_tag_test`, decompiled 2026-12-17): the detail
///   tracker `0x14026EF90` fails for a loop that is gone or stopping (loop
///   `+130 == 2`) when the detail's `don't fade with loop` (flags `+44 &
///   0x10`) is clear, after setting the source's stop bit (`|= 0x1000`),
///   its fade time (`+104`) from the detail's `fade out duration` (`+36`)
///   and its fade mode (`+108`) from the detail's `fade out mode` (`+40`:
///   default → 2, linear → 0, equal power → 1, inverse power → 2, s curve →
///   3). `refresh_sounds` (`0x1400C7A10`) then fades it over that time in
///   that mode when the time is positive, else retires it at once
///   (`0x1400CF7D0(sound, 3)`). With `don't fade with loop` the tracker
///   follows a stopping loop and fails only for a deleted one, with no stop
///   bit; the tracker step `0x1400C7800` then keeps it untracked (`+4 |=
///   0x100`) unless its class has internal flags `& 0xA` or flags `&
///   0x800`, and a sound it does not keep is retired at once (its source
///   fade time is not written).
///
/// Halo CE Evolved follows Reach (its detail block is Reach's, with `period
/// type`, `fade out duration` and `don't fade with loop`) **\[inferred: no
/// Campaign Evolved executable was among the databases read (Reach 360 and
/// MCC, Halo 4 MCC); its tags carry Reach's detail block, which is all that
/// can be checked\]**. Halo 4 and H2AMP loops are Wwise events, not this
/// controller (`looping_sound_definitions` marks every loop of theirs
/// `wwise`), so the last arm is reached by Halo 5 alone: it cuts on
/// deletion and keeps tracking on a normal stop **\[inferred: no Halo 5
/// executable was read\]**.
pub fn detail_stop(game: GameId, flags: &DetailFlags, fade_out_s: f32, loop_deleted: bool, class_stops: bool) -> DetailStop {
    let tracker_failed = |class_stops: bool| if class_stops { DetailStop::Cut } else { DetailStop::Untracked };
    match game {
        GameId::HaloCe | GameId::Halo2 => {
            if loop_deleted {
                tracker_failed(class_stops)
            } else {
                DetailStop::Tracked
            }
        }
        GameId::Halo3 | GameId::Halo3Odst => {
            if flags.stop_with_loop {
                DetailStop::Fade(HALO3_DETAIL_STOP_WITH_LOOP_FADE_MS)
            } else if loop_deleted {
                tracker_failed(class_stops)
            } else {
                DetailStop::Tracked
            }
        }
        GameId::HaloReach | GameId::CampaignEvolved => {
            if !flags.dont_fade_with_loop {
                if fade_out_s > 0.0 && fade_out_s.is_finite() { DetailStop::Fade(fade_out_s * 1000.0) } else { DetailStop::Cut }
            } else if loop_deleted {
                tracker_failed(class_stops)
            } else {
                DetailStop::Tracked
            }
        }
        GameId::Halo2Amp | GameId::Halo4 | GameId::Halo5 | GameId::HaloCeSpeartest => {
            if loop_deleted {
                DetailStop::Cut
            } else {
                DetailStop::Tracked
            }
        }
    }
}

/// A track's state for the card and the trace.
#[derive(Debug, Clone, PartialEq)]
pub struct TrackSnapshot {
    pub track: u16,
    /// `in`, `loop`, `out`, `alt trans in`, … or `stopped`.
    pub state: &'static str,
    pub request: Option<RequestId>,
    pub queued: usize,
    pub last_choice: Option<String>,
}

/// A track's playback state (Ares `e_looping_sound_playback_state`,
/// `looping_sound_manager.cpp:129`): the index into the successor tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LoopState {
    In = 0,
    Loop = 1,
    Out = 2,
    AltTransIn = 3,
    AltLoop = 4,
    AltTransOut = 5,
    AltOut = 6,
}

/// `g_next_playback_state` (Ares `looping_sound_manager.cpp:318`; H2 MCC
/// `0xC37E00`, H3 `0x180795B80`, ODST `0x14116C468`, Reach `0x141658368`).
const NEXT_STATE: [LoopState; 7] = [LoopState::Loop, LoopState::Loop, LoopState::Out, LoopState::AltTransOut, LoopState::AltTransOut, LoopState::Loop, LoopState::AltOut];

/// `g_next_alternate_playback_state` (Ares `looping_sound_manager.cpp:330`;
/// H2 `0xC37E1C`, H3 `0x180795AC0`, ODST `0x14116C488`, Reach `0x141658388`).
const NEXT_ALTERNATE_STATE: [LoopState; 7] = [LoopState::AltTransIn, LoopState::AltTransIn, LoopState::Out, LoopState::AltLoop, LoopState::AltLoop, LoopState::AltTransIn, LoopState::AltOut];

/// Whether an early marker transition from `from` to `to` is barred:
/// `0 → 1 or 3` (an intro finishes before the loop or the alternate
/// transition), `3 → 5 or 4` and `5 → 1 or 3` (a transition plays through).
/// The predicate matched all 49 current/queued pairs in H2 `0x4F54AE`, H3
/// `0x18017AF77`, ODST `0x140574476` and Reach `0x14026F580`
/// (loop-scheduler.md "Markers and hardware compatibility").
fn early_marker_transition_barred(from: LoopState, to: LoopState) -> bool {
    use LoopState::*;
    matches!((from, to), (In, Loop) | (In, AltTransIn) | (AltTransIn, AltTransOut) | (AltTransIn, AltLoop) | (AltTransOut, Loop) | (AltTransOut, AltTransIn))
}

impl LoopState {
    fn next(self, alternate: bool) -> LoopState {
        let table = if alternate { &NEXT_ALTERNATE_STATE } else { &NEXT_STATE };
        table[self as usize]
    }

    /// `k_alternate_playback_state_mask` (`0x58`: alt trans in, alt loop,
    /// alt out; alt trans out, the way back, is not alternate for stopping,
    /// loop-scheduler.md).
    fn is_alternate(self) -> bool {
        matches!(self, LoopState::AltTransIn | LoopState::AltLoop | LoopState::AltOut)
    }

    /// A body state: the one state a track stays in, drawing permutation
    /// after permutation.
    fn is_body(self) -> bool {
        matches!(self, LoopState::Loop | LoopState::AltLoop)
    }

    fn kind(self) -> PieceKind {
        match self {
            LoopState::In => PieceKind::In,
            LoopState::Loop => PieceKind::Loop,
            LoopState::Out => PieceKind::Out,
            LoopState::AltTransIn => PieceKind::AltTransIn,
            LoopState::AltLoop => PieceKind::AltLoop,
            LoopState::AltTransOut => PieceKind::AltTransOut,
            LoopState::AltOut => PieceKind::AltOut,
        }
    }

    fn label(self) -> &'static str {
        self.kind().label()
    }
}

/// The component reference a state plays (Ares `g_loop_component_offsets`).
fn component(track: &LoopTrack, state: LoopState) -> Option<&String> {
    match state {
        LoopState::In => track.r#in.as_ref(),
        LoopState::Loop => track.r#loop.as_ref(),
        LoopState::Out => track.out.as_ref(),
        LoopState::AltTransIn => track.alt_trans_in.as_ref(),
        LoopState::AltLoop => track.alt_loop.as_ref(),
        LoopState::AltTransOut => track.alt_trans_out.as_ref(),
        LoopState::AltOut => track.alt_out.as_ref(),
    }
}

/// A piece queued on a track's main request and not yet consumed.
#[derive(Debug, Clone)]
struct QueuedPiece {
    seq: u32,
    state: LoopState,
    sound: Arc<SoundDefinition>,
    choice: String,
    /// The piece as queued, to queue it again at once on an early marker
    /// transition ([`LoopingSoundController::early_marker_transition`]).
    piece: Piece,
}

/// The random pitch the sound of `piece` was created with, cents: the
/// piece's pitch is that less the range's natural pitch. The live part is
/// added at each update ([`LoopingSoundController::track_voice`]).
fn random_pitch(sound: &SoundDefinition, piece: &Piece) -> f32 {
    piece.pitch_cents + sound.pitch_ranges.get(usize::from(piece.choice.pitch_range)).map_or(0.0, |range| range.natural_pitch)
}

/// What a track created a sound as (Ares sound `type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TrackSoundKind {
    /// Plays once beside the primary, at the loop's own pitch.
    Impulse,
    /// The primary an `in` (or a stop, or a transition) started. It becomes
    /// a loop sound once it has gone round its body.
    Start,
    /// A body of its own.
    Loop,
}

/// What a track's sound keeps beside its queue (Ares `sound_datum`).
#[derive(Debug, Clone, Copy, PartialEq)]
struct TrackSound {
    kind: TrackSoundKind,
    /// The piece the pitch range was last taken from.
    seq: u32,
    /// The pitch range it plays.
    range: u16,
    /// The random pitch it was created with, cents. It keeps this for life.
    random_pitch: f32,
    /// The level its pitch gives its range where ranges overlap, dB.
    range_gain_db: f32,
    /// It was created as a loop sound of overlapping ranges: it takes no
    /// change of state and loops on (Ares `_sound_cannot_transition_bit`).
    cannot_transition: bool,
    /// Render milliseconds at which it has faded out and ends.
    retires_ms: Option<i64>,
    /// Halo CE: the scale's pitch as the channel plays it, cents, held to
    /// the sound's `maximum bend per second`; `None` before its first
    /// update.
    halo1_cents: Option<f32>,
    /// What tag edits changed about its level since it started, dB. The
    /// pieces it started with carry the gains of that moment, so its control
    /// gain carries the difference ([`LoopingSoundController::take_edit`]).
    edited_db: f32,
    /// The part of [`Self::edited_db`] that comes from its sound rather than
    /// from the track: a piece drawn after the edit has it already and is
    /// queued without it.
    edited_sound_db: f32,
}

impl TrackSound {
    fn new(sound: &SoundDefinition, piece: &Piece, kind: TrackSoundKind) -> Self {
        TrackSound {
            kind,
            seq: piece.seq,
            range: piece.choice.pitch_range,
            random_pitch: random_pitch(sound, piece),
            range_gain_db: 0.0,
            cannot_transition: kind == TrackSoundKind::Loop && ranges_overlap(sound),
            retires_ms: None,
            halo1_cents: None,
            edited_db: 0.0,
            edited_sound_db: 0.0,
        }
    }

    /// It moved on to `piece`.
    fn follow(&mut self, piece: &QueuedPiece) {
        self.seq = piece.seq;
        self.range = piece.piece.choice.pitch_range;
        self.random_pitch = random_pitch(&piece.sound, &piece.piece);
    }

    /// [`Self::follow`] for the primary, which was in state `current`.
    fn follow_as_primary(&mut self, piece: &QueuedPiece, current: LoopState) {
        if self.kind == TrackSoundKind::Start && self.seq != piece.seq && piece.state == current && current.is_body() {
            self.kind = TrackSoundKind::Loop;
        }
        self.follow(piece);
    }
}

/// A voice a loop owns beside a track's main request: a transition or
/// `in`/`out` played as an impulse, a sound in another pitch range, a
/// former main voice, or a detail.
#[derive(Debug, Clone)]
struct Voice {
    request: RequestId,
    sound: Arc<SoundDefinition>,
    offset: Option<[f32; 3]>,
    /// `None` for a detail.
    track: Option<TrackSound>,
}

/// Whether `edited`, a definition after an edit, is still the loop
/// `running` is to a controller: the same tracks and details, under the same
/// rules for its generators and its length. Anything else about it can change
/// while it plays ([`LoopingSoundController::take_edit`]).
fn same_loop(running: &LoopingSoundDefinition, edited: &LoopingSoundDefinition) -> bool {
    let rules = |d: &LoopingSoundDefinition| (d.game, d.wwise, d.flags.not_a_loop, d.flags.synchronize_playback, d.flags.synchronize_tracks, d.flags.combine_all_3d_playback);
    rules(running) == rules(edited) && running.tracks.len() == edited.tracks.len() && running.details.len() == edited.details.len() && running.remastered == edited.remastered
}

/// Whether two definitions of a sound choose among the same recordings: as
/// many pitch ranges of as many permutations, each with the same recording.
/// Then a piece chosen from one names the same thing in the other, and a
/// played mask keeps its meaning.
fn same_recordings(a: &SoundDefinition, b: &SoundDefinition) -> bool {
    a.pitch_ranges.len() == b.pitch_ranges.len()
        && a.pitch_ranges.iter().zip(&b.pitch_ranges).all(|(a, b)| a.permutations.len() == b.permutations.len() && a.permutations.iter().zip(&b.permutations).all(|(a, b)| a.media == b.media))
}

/// `held` as `sounds` gives it now, when that is another definition of the
/// same recordings; `None` when there is nothing to take over.
fn edited_sound(held: &Arc<SoundDefinition>, sounds: &dyn SoundLookup) -> Option<Arc<SoundDefinition>> {
    sounds.sound(&held.path).filter(|now| !Arc::ptr_eq(now, held) && same_recordings(held, now))
}

/// How much louder an edit made a recording of `held`, in dB. Without a
/// recording, use the sound's base gain.
fn edited_level_db(held: &Arc<SoundDefinition>, media: Option<MediaId>, sounds: &dyn SoundLookup) -> f32 {
    let Some(now) = edited_sound(held, sounds) else { return 0.0 };
    let level = |sound: &SoundDefinition| {
        let chosen = media.and_then(|media| sound.pitch_ranges.iter().flat_map(|range| &range.permutations).find(|permutation| permutation.media == Some(media)));
        sound.playback.gain_base_db + chosen.map_or(0.0, |permutation| permutation.gain_db)
    };
    level(&now) - level(held)
}

/// What an edit did to a track's voices ([`TrackRuntime::take_sounds`]).
struct EditedVoices {
    /// The looping voices whose level it changed.
    moved: Vec<RequestId>,
    /// What is queued behind the main voice's piece changed by another
    /// amount than that piece: one control gain cannot be right for both.
    queue: Option<Vec<Piece>>,
}

/// A loop sound to start in a given pitch range
/// ([`LoopingSoundController::start_range_sound`]).
#[derive(Clone, Copy)]
struct NewRangeSound<'a> {
    sound: &'a Arc<SoundDefinition>,
    state: LoopState,
    range: u16,
    /// The random pitch it takes over; `None` keeps the one it draws.
    random_pitch: Option<f32>,
}

/// One track's live state (Ares `looping_sound_track_datum`).
#[derive(Debug, Clone)]
struct TrackRuntime {
    /// The main request: in, loop, out and the alternates in one queue.
    request: Option<RequestId>,
    generation: QueueGeneration,
    next_seq: u32,
    /// This generation's pieces not yet consumed, oldest first.
    pending: VecDeque<QueuedPiece>,
    /// The state the next draw searches from (the last piece drawn, or the
    /// starting state); `None` once nothing follows.
    tail: Option<LoopState>,
    /// The committed playback state: the piece playing now (Ares
    /// `current_playback_state`), which stops and switches start from.
    current: LoopState,
    /// The alternate the queue was last drawn for.
    alternate: bool,
    /// The sound the main voice is playing (the head piece's).
    sound: Option<Arc<SoundDefinition>>,
    /// The main voice's own state. Stale without a main request: read it
    /// through [`Self::primary`].
    voice: Option<TrackSound>,
    /// The scale the track's pitch runs at (Ares track `pitch_scale`): the
    /// loop's, held to the sound's `maximum bend per second`. Halo CE: the
    /// loop's scale at the last update.
    pitch_scale: f32,
    overlaps: Vec<Voice>,
    /// A `Release`/`Cancel` went to the main request: nothing more is queued.
    released: bool,
    /// Components that could not play (missing tag or media), skipped by
    /// the successor search as absent references are.
    broken: Vec<LoopState>,
    /// `not a loop`: body pieces still to play (its permutations once each).
    ordered_left: Option<usize>,
    last_choice: Option<String>,
    /// Reach: the track's own generator and history (`None`: the loop's).
    random: Option<SoundRandom>,
    histories: HashMap<String, PermutationHistory>,
    /// A crossfade in flight: the outgoing voice, which a switch back
    /// before `ends_ms` makes the head again.
    crossfade: Option<Crossfade>,
    /// A component failed: retry the track at the next update.
    retry: bool,
    /// Reach: the track's layer is active (its control gain is up).
    layer_on: bool,
    /// Reach: the marker counter at the track's last marker chunk.
    marker_stamp: Option<i32>,
    /// Reach: the track's voice was culled by its tag's per-tag limit
    /// ([`LoopingSoundController::cull_request`]); the track keeps its
    /// place in the loop and waits for the world to bring it back
    /// ([`LoopingSoundController::restore_culled`]) with a new voice and the
    /// re-entry fade (reach-competition.md).
    culled: bool,
    /// The piece the main voice is playing, by queue generation and
    /// sequence, and its recording (from `PieceStarted`): what an early
    /// marker transition checks a marker against.
    playing: Option<(QueueGeneration, u32, MediaId)>,
    /// The Reach source's cursor, separate from both mixer coverage and
    /// the marker gate. It may still be on an older generation after an
    /// `AfterCurrent` transition on the same request.
    reach_chunk: Option<ReachChunkCursor>,
    /// Halo 3 on: the next state's definition is in another format than the
    /// main voice's, so the voice was released to drain and the state
    /// starts as a new sound once it has ended
    /// ([`LoopingSoundController::restart_after_codec_change`]).
    restart: Option<CodecRestart>,
    /// The main voice was taken by admission
    /// ([`LoopingSoundController::lose_voice`]): the track keeps its place
    /// and starts a new sound at the next update
    /// ([`LoopingSoundController::resume_track`]).
    resume: bool,
    /// A new sound of the track was refused by [`LoopContext::
    /// track_sound_gate`] (no listener within its maximum distance): the
    /// track keeps its place in the loop and tries again at the next
    /// update, as the game's refresh retries a track without a primary
    /// sound (Halo 2 `0x4F3B30` → `0x4F2010` each refresh).
    awaiting_range: bool,
    /// The track's looping sounds that are not its primary: one a start
    /// refresh of a running Halo 2 loop handed over to a new `in`
    /// ([`LoopingSoundController::replay_in`]), one in another pitch range
    /// ([`LoopingSoundController::update_pitch`]). Each stays in the track's
    /// sound list (also in `overlaps`, so a stop that fades the linked
    /// voices fades it) and keeps looping what it plays.
    handed: Vec<HandedVoice>,
    /// Halo 2, a track with its own generator (a synchronized loop): the
    /// selection state before each piece the queue drew ahead, oldest
    /// first, so a hand-over can rewind the track to the game's state
    /// ([`LoopingSoundController::hand_over_to_in`]).
    drawn: VecDeque<DrawnSelection>,
    /// Halo 2: the loop was resumed from its stop while this track's
    /// primary still finishes it ([`LoopingSoundController::resume_from_stop`]):
    /// when that voice ends, the track starts a new sound at the next
    /// update ([`LoopingSoundController::resume_track`]). A stop clears it.
    /// Also set on a sound made the primary after the one before it was
    /// deleted ([`TrackRuntime::play_out_as_primary`]); at either end the
    /// tracker's stop callback runs again first
    /// ([`LoopingSoundController::promote_linked`]).
    resume_after_end: bool,
    /// Halo 2: the track's sounds linked after its primary, in list order
    /// (sound `+108`, the next pointer). `halo2_tag_test` `0x4F2010`
    /// (read whole) links each new sound right after the track's primary
    /// (`new +108 = primary +108`, `new +112 = primary`, `primary +108 =
    /// new`) and links nothing when the primary is `NONE` (the new sound
    /// is alone); `0x4F3B30` then makes a kind-1 sound (the `in` of a
    /// start refresh, [`LoopingSoundController::hand_over_to_in`]) the
    /// primary, so the former primary ends up last. The tracker's stop
    /// callback `0x4F0F40` (read whole, disassembly) unlinks a deleted
    /// sound and, when it was the primary, makes its next linked sound the
    /// primary (`NONE` when it was alone): [`LoopingSoundController::lose_voice`].
    /// Ended voices are dropped lazily (an entry no longer among the
    /// track's overlap voices was unlinked by its own deletion).
    ///
    /// Reach keeps the same circular list (`reach_tag_test` `0x140270D00`
    /// links every new track sound after the primary; sound `+160` next,
    /// `+164` prev), including an alternate crossfade's outgoing body,
    /// last behind the incoming one; its tracker callback `0x14026ED50`
    /// promotes only a sound of the deleted primary's definition
    /// ([`LoopingSoundController::promote_same_definition`]). Halo 3 and
    /// ODST keep the list as Halo 2 does (Ares `looping_sound_stop`,
    /// `0x18037F1B0`).
    linked: Vec<RequestId>,
    /// The request the tracker's stop callback last made the track's
    /// primary ([`TrackRuntime::play_out_as_primary`]); the main voice is
    /// that promoted sound while `request` still names it
    /// ([`TrackRuntime::primary_is_promoted`]).
    promoted: Option<RequestId>,
}

#[derive(Debug, Clone)]
struct ReachChunkCursor {
    request: RequestId,
    generation: QueueGeneration,
    seq: u32,
    chunk: u32,
    count: u32,
    next_can_transition: bool,
    following: Option<(QueueGeneration, u32, bool)>,
    frame: u64,
    media: MediaId,
    state: LoopState,
    sound: Arc<SoundDefinition>,
}

impl ReachChunkCursor {
    /// The next permutation actually selected by the two-buffer source,
    /// if its selection has moved beyond the playing permutation.
    fn selected_successor<'a>(&self, pending: &'a VecDeque<QueuedPiece>, generation: QueueGeneration) -> Option<&'a QueuedPiece> {
        let mut after = pending.iter().filter(|q| self.generation != generation || q.seq > self.seq);
        // If there is another chunk of this permutation behind the
        // active chunk, a mixer-prepared successor is not in the native
        // source yet. Only the pending-state branch can change +16.
        if self.chunk.saturating_add(1) < self.count {
            let final_buffer = self.chunk.saturating_add(2) == self.count;
            return after.find(|q| q.state != self.state)
                .filter(|q| final_buffer || (self.next_can_transition && !early_marker_transition_barred(self.state, q.state)));
        }
        let first = after.next()?;
        // A supersede may have dropped the old lookahead. Its first
        // chunk's transition flag does not apply to the replacement.
        let can_leave_first = self.following == Some((generation, first.seq, true));
        let drawn = if first.state == self.state && can_leave_first {
            after.find(|q| q.state != first.state).unwrap_or(first)
        } else {
            first
        };
        Some(drawn)
    }

    fn queued_definition(&self, pending: &VecDeque<QueuedPiece>, generation: QueueGeneration) -> Arc<SoundDefinition> {
        self.selected_successor(pending, generation).map_or_else(|| Arc::clone(&self.sound), |q| Arc::clone(&q.sound))
    }

    fn report(&mut self, chunk: u32, next_can_transition: bool, following: Option<(QueueGeneration, u32, bool)>, frame: u64, resync: bool) {
        if frame >= self.frame && (chunk >= self.chunk || resync) {
            self.chunk = chunk;
            self.next_can_transition = next_can_transition;
            self.following = following;
            self.frame = frame;
        }
    }
}

/// The selection state of a track (its generator and histories, track
/// `+8` / `+4` in Halo 2) just before the preview drew the piece `seq` of
/// queue `generation` ahead of its playback.
///
/// The game draws a primary's next permutation at its last chunk
/// (`halo2_tag_test` `0x4F4E00`), so its track state at any moment is the
/// state after the draw of the piece playing then; the preview draws
/// [`SoundSettings::queue_ahead_ms`] ahead, so its track state is ahead of
/// the game's by the pieces queued after the playing one. The state before
/// the first of those is the game's ([`LoopingSoundController::game_selection`]).
#[derive(Debug, Clone)]
struct DrawnSelection {
    generation: QueueGeneration,
    seq: u32,
    random: SoundRandom,
    histories: HashMap<String, PermutationHistory>,
    ordered_left: Option<usize>,
}

/// The most snapshots a track keeps ([`TrackRuntime::drawn`]): a queue
/// holds [`SoundSettings::queue_depth`] plus at most
/// `MAX_COVERAGE_PIECES` unplayed pieces; older ones are dropped once
/// played.
const MAX_DRAWN_SELECTIONS: usize = 64;

/// A former primary voice of a track that keeps looping as a non-primary
/// track sound (Halo 2 `0x4F4E00`: a track sound that is not the
/// primary takes no state change; at its last chunk it draws its next
/// permutation and plays on).
///
/// It draws from its own selection state, not the track's: `0x4F4E00`'s
/// next-permutation draw reads and writes the definition's history
/// (`0x4F2760` / `0x4F27D0`: the definition's per-pitch-range state, or the
/// synchronized track's `+4`) only for the primary; any other track sound
/// reads and writes its own copy at sound `+104`, and draws from its own
/// seed copy at sound `+100` when the loop synchronizes (`0x4F26B0`: flags
/// `0x30`, `synchronize playback` / `synchronize tracks`; the global seed
/// otherwise). Both copies are taken from the track (`+4`, `+8`) when the
/// sound is created (`0x4F2010`) and again at every channel update while it
/// is the primary (`0x4F4E00`, the tail at `LABEL_51`), so they hold the
/// track's state as of the hand-over.
///
/// A sound started in another pitch range is one from its start, with the
/// track's state before its own first draw; when it becomes the primary, the
/// former primary is one in turn ([`LoopingSoundController::lead_with`]).
/// It keeps its pitch range and random pitch.
#[derive(Debug, Clone)]
struct HandedVoice {
    request: RequestId,
    generation: QueueGeneration,
    next_seq: u32,
    /// Its pieces not yet consumed, oldest first.
    pending: VecDeque<QueuedPiece>,
    /// The piece it is playing, as [`TrackRuntime::playing`].
    playing: Option<(QueueGeneration, u32, MediaId)>,
    /// `not a loop`: pieces still to play ([`TrackRuntime::ordered_left`]).
    ordered_left: Option<usize>,
    /// `not a loop`: everything is queued; it plays out.
    released: bool,
    /// The state it loops.
    state: LoopState,
    /// Its own played mask and previous choice (sound `+104`).
    history: PermutationHistory,
    /// Its own generator (sound `+100`) when the loop synchronizes; `None`
    /// draws from the loop's (the world's, where shared) as the game's
    /// global seed.
    random: Option<SoundRandom>,
    /// Cut off from the track's sound list: the replayed `in` drew nothing,
    /// so the track's primary became `NONE` and the new body was created
    /// alone ([`LoopingSoundController::hand_over_to_in`]), or the sound was
    /// created while the track had no primary. The list walks
    /// start at the primary (`0x4F1AD0`, `0x4F1BF0`), so no stop fade and
    /// no restarted fade-in reaches it.
    orphaned: bool,
}

/// A track waiting out a codec change at a state transition (Halo 3
/// `0x18017AA04`, research w9 g3:78): the main voice drains its queue with
/// no fade and ends; the track then restarts as a new request
/// ([`LoopingSoundController::resume_track`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CodecRestart {
    /// Render milliseconds at which the drained voice ended; `None` while
    /// it still plays.
    ended_ms: Option<i64>,
    /// A normal stop came while the voice drained (or its stop state is
    /// itself the other format): the new sound plays this stop state alone
    /// (Ares `:872`) instead of the successor of `from`.
    stop: Option<LoopState>,
}

/// Whether a track's main voice cannot take `next`'s piece after `current`'s
/// on the same channel: Halo 3, ODST and Reach compare the queued
/// definition's codec with the playing one's at a transition point (H3
/// `0x18017AA04` → `0x1800AFB7C`, codec-row bytes 1–2: encoding and
/// compression; ODST runtime `+106/+107`; Reach `0x140274610` →
/// `0x1400CA790`: encoding `+128` (`0x140261820`) and the selected
/// compression row (`0x140261710`,
/// [`crate::sound::sound_definitions::reach_selected_compression`]), both
/// per definition) and on a mismatch let the current chunk play out
/// (`sound +4 |= 0x40`, `_sound_finished_streaming_bit`) instead of
/// queueing (research w9 g3:78; Ares `looping_sound_manager.cpp:1397–1545`).
///
/// The pair compared is [`SoundDefinition::encoding`] and
/// [`SoundDefinition::compression`], each by option name; a value unread on
/// either side does not count (so a definition with neither never
/// mismatches).
/// Halo CE and Halo 2 have no such compare here; Halo 4 and H2AMP loops are
/// Wwise and never reach this controller.
fn codec_mismatch(game: GameId, current: &SoundDefinition, next: &SoundDefinition) -> bool {
    if !matches!(game, GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach) {
        return false;
    }
    let differs = |a: Option<u8>, b: Option<u8>| matches!((a, b), (Some(a), Some(b)) if a != b);
    differs(current.encoding, next.encoding) || differs(current.compression, next.compression)
}

/// The head of a track as it was when a crossfade took it out: enough to
/// make it the head again (h2-layers.md: reversal reuses the original
/// voice).
#[derive(Debug, Clone)]
struct TrackHead {
    request: Option<RequestId>,
    generation: QueueGeneration,
    next_seq: u32,
    pending: VecDeque<QueuedPiece>,
    tail: Option<LoopState>,
    current: LoopState,
    alternate: bool,
    sound: Option<Arc<SoundDefinition>>,
    ordered_left: Option<usize>,
    last_choice: Option<String>,
    reach_chunk: Option<ReachChunkCursor>,
    reach_selection: Option<ReachHeadSelection>,
}

#[derive(Debug, Clone)]
struct ReachHeadSelection {
    random: SoundRandom,
    histories: HashMap<String, PermutationHistory>,
    drawn: VecDeque<DrawnSelection>,
}

impl TrackHead {
    fn linked_sound(&self) -> Option<Arc<SoundDefinition>> {
        self.reach_chunk.as_ref().map_or_else(|| self.sound.clone(), |cursor| Some(cursor.queued_definition(&self.pending, self.generation)))
    }
}

/// A crossfading alternate switch in flight.
#[derive(Debug, Clone)]
struct Crossfade {
    /// The head that is fading out (its request is in `overlaps` too).
    outgoing: TrackHead,
    /// Render milliseconds at which the outgoing voice retires (`T + D + 1`).
    ends_ms: i64,
    /// The crossfade's duration, ms.
    duration_ms: f32,
}

impl TrackRuntime {
    /// The main voice's own state; `None` without one.
    fn primary(&self) -> Option<TrackSound> {
        self.request.and(self.voice)
    }

    /// Whether the main voice takes no change of state
    /// ([`TrackSound::cannot_transition`]).
    fn primary_cannot_transition(&self) -> bool {
        self.primary().is_some_and(|voice| voice.cannot_transition)
    }

    /// What the main voice's next piece follows: the state, pitch range and
    /// random pitch of the last piece queued on it, else of what it plays.
    fn last_piece(&self) -> Option<(LoopState, u16, f32)> {
        match self.pending.back() {
            Some(q) => Some((q.state, q.piece.choice.pitch_range, random_pitch(&q.sound, &q.piece))),
            None => self.primary().map(|voice| (self.current, voice.range, voice.random_pitch)),
        }
    }

    /// The definition and state of `request`, the main voice or one beside
    /// it. `None` for any other request.
    fn track_sound(&self, request: RequestId) -> Option<(&Arc<SoundDefinition>, TrackSound)> {
        if self.request == Some(request) {
            return Some((self.sound.as_ref()?, self.voice?));
        }
        let voice = self.overlaps.iter().find(|v| v.request == request)?;
        Some((&voice.sound, voice.track?))
    }

    /// The state [`Self::track_sound`] finds, to change.
    fn track_sound_mut(&mut self, request: RequestId) -> Option<&mut TrackSound> {
        if self.request == Some(request) {
            return self.voice.as_mut();
        }
        self.overlaps.iter_mut().find(|v| v.request == request)?.track.as_mut()
    }

    /// When `request` has faded out and ends, render milliseconds; `None`
    /// takes the end back.
    fn set_retirement(&mut self, request: RequestId, ends_ms: Option<i64>) {
        if let Some(sound) = self.track_sound_mut(request) {
            sound.retires_ms = ends_ms;
        }
    }

    /// Set the level `request`'s pitch gives its overlapping range, dB.
    fn set_range_gain(&mut self, request: RequestId, gain_db: f32) {
        if let Some(sound) = self.track_sound_mut(request) {
            sound.range_gain_db = gain_db;
        }
    }

    /// Reach: an alternate crossfade takes out every sound of the body it
    /// leaves, `definition`, not its primary alone (the earlier titles'
    /// other ranges loop on).
    fn fade_ranges_of(&mut self, definition: &str, ramp_ms: f32, ends_ms: i64, out: &mut Vec<LoopEmit>) {
        let TrackRuntime { handed, overlaps, .. } = self;
        for voice in overlaps.iter_mut().filter(|v| v.sound.path == definition && handed.iter().any(|h| h.request == v.request && !h.orphaned)) {
            if let Some(sound) = voice.track.as_mut().filter(|sound| sound.retires_ms != Some(ends_ms)) {
                sound.retires_ms = Some(ends_ms);
                out.push(LoopEmit::SetGain { request: voice.request, gain_db: SILENT_DB, ramp_ms });
            }
        }
    }

    /// The first sound of `definition` in pitch range `range`, from the
    /// primary through the track's list, that can lead the track; only a
    /// loop sound unless `any_kind`. An alternate crossfade's outgoing voice
    /// is not one: its queue is the crossfade's.
    fn range_sound(&self, definition: &str, range: u16, any_kind: bool) -> Option<RequestId> {
        let plays = |request: RequestId| {
            self.track_sound(request).is_some_and(|(sound, voice)| sound.path == definition && voice.range == range && voice.kind != TrackSoundKind::Impulse && (any_kind || voice.kind == TrackSoundKind::Loop))
        };
        self.request.filter(|r| plays(*r)).or_else(|| self.linked.iter().copied().find(|r| self.handed.iter().any(|h| h.request == *r) && plays(*r)))
    }

    /// Turn the track's list to start after `next`, one of its sounds made
    /// the primary: what followed it, the former primary (`old`) if it
    /// stays, then what came before it. The games move only the primary
    /// pointer around the circular list.
    fn rotate_links(&mut self, old: Option<RequestId>, next: RequestId) {
        let Some(i) = self.linked.iter().position(|r| *r == next) else { return };
        let mut rotated = self.linked.split_off(i + 1);
        rotated.extend(old);
        rotated.extend_from_slice(&self.linked[..i]);
        self.linked = rotated;
    }

    /// The track has no primary: nothing it linked can be reached any more.
    fn unlink_all(&mut self) {
        self.linked.clear();
        for voice in &mut self.handed {
            voice.orphaned = true;
        }
    }

    /// Make the looping voice `request` the main voice, with its own queue
    /// ([`HandedVoice`]). Returns whether it was one.
    fn adopt(&mut self, request: RequestId) -> bool {
        let Some(i) = self.handed.iter().position(|h| h.request == request) else { return false };
        let handed = self.handed.remove(i);
        if let Some(i) = self.overlaps.iter().position(|v| v.request == request) {
            let voice = self.overlaps.remove(i);
            self.sound = Some(voice.sound);
            self.voice = voice.track;
        }
        self.request = Some(request);
        self.generation = handed.generation;
        self.next_seq = handed.next_seq;
        self.last_choice = handed.pending.front().map(|q| q.choice.clone()).or_else(|| self.last_choice.take());
        self.pending = handed.pending;
        self.playing = handed.playing;
        self.reach_chunk = None;
        self.drawn.clear();
        self.tail = (!handed.released).then_some(handed.state);
        self.current = handed.state;
        self.ordered_left = handed.ordered_left;
        self.released = handed.released;
        self.restart = None;
        self.resume = false;
        self.resume_after_end = false;
        true
    }

    /// `next`, a sound of the track's list, is the primary in place of one
    /// that was deleted. A looping voice loops on. An impulse or a released
    /// former primary plays out as what it is (`0x4342C0` → `0x433BA0` for
    /// kind 0; `0x4F4E00` finishes kind 4), and its end promotes again or
    /// restarts the track.
    fn make_primary(&mut self, next: RequestId) {
        self.rotate_links(None, next);
        if self.adopt(next) {
            self.retry = false;
            self.crossfade = None;
            return;
        }
        let voice = self.overlaps.iter().position(|v| v.request == next).map(|i| self.overlaps.remove(i));
        self.play_out_as_primary(next, voice);
    }

    /// Whether the track cannot go on under `edited`, its definition after an
    /// edit: a state it plays or has queued names another sound there, one
    /// with other recordings, or none that reads. What plays out on its own
    /// does not count.
    fn plays_other_recordings(&self, edited: &LoopTrack, sounds: &dyn SoundLookup) -> bool {
        let other = |state: LoopState, held: &Arc<SoundDefinition>| {
            let now = component(edited, state).and_then(|path| sounds.sound(path));
            now.is_none_or(|now| !now.path.eq_ignore_ascii_case(&held.path) || !same_recordings(held, &now))
        };
        let queued = |pending: &VecDeque<QueuedPiece>| pending.iter().any(|q| other(q.state, &q.sound));
        let main = self.request.is_some() && !self.released && (queued(&self.pending) || self.sound.as_ref().is_some_and(|sound| other(self.current, sound)));
        let beside = self.handed.iter().filter(|h| !h.released).any(|h| queued(&h.pending) || self.track_sound(h.request).is_some_and(|(sound, _)| other(h.state, sound)));
        let outgoing = self.crossfade.as_ref().map(|c| &c.outgoing).is_some_and(|head| queued(&head.pending) || head.sound.as_ref().is_some_and(|sound| other(head.current, sound)));
        main || beside || outgoing
    }

    /// Point everything the track holds at the definitions `sounds` gives
    /// now, where those have the same recordings, and move each looping
    /// voice's level by what that changed and by `track_db`, the change of the
    /// track's own gain ([`TrackSound::edited_db`]). A sound that plays once
    /// ends as it began.
    fn take_sounds(&mut self, track_db: f32, sounds: &dyn SoundLookup) -> EditedVoices {
        let queued_db = |q: &QueuedPiece| edited_level_db(&q.sound, Some(q.piece.media), sounds);
        // How much louder what a voice plays has become: by its piece where
        // that is known (the oldest one queued, unless the voice still plays a
        // piece of an earlier queue), else by its sound.
        let playing_db = |piece: Option<&QueuedPiece>, sound: Option<&Arc<SoundDefinition>>, media: Option<MediaId>| match (piece, sound) {
            (Some(piece), _) => queued_db(piece),
            (None, Some(sound)) => edited_level_db(sound, media, sounds),
            (None, None) => 0.0,
        };
        let is_current = |playing: Option<(QueueGeneration, u32, MediaId)>, generation: QueueGeneration| playing.is_none_or(|(g, _, _)| g == generation);
        let mut changes: Vec<(RequestId, f32)> = Vec::new();
        let mut queue = None;
        if let Some(request) = self.request {
            let piece = self.pending.front().filter(|front| self.playing.is_none_or(|(g, seq, _)| g == self.generation && seq == front.seq));
            let sound_db = playing_db(piece, self.sound.as_ref(), self.playing.map(|(_, _, media)| media));
            let first_queued = usize::from(piece.is_some());
            // Before PieceStarted there may be no current mixer piece yet;
            // replacing its queue then could discard the opening sound.
            if self.playing.is_some() && !self.released && self.restart.is_none() && self.pending.iter().skip(first_queued).any(|q| queued_db(q) != sound_db) {
                let generation = self.generation;
                self.generation = generation.next();
                // The current piece keeps its original generation in the
                // mixer. Keep every pending draw; only its submitted gain
                // changes, so selection and the next draw stay the same.
                if piece.is_some() {
                    self.pending.pop_front();
                }
                let pieces = self.pending.iter_mut().map(|q| {
                    let gain_change = queued_db(q) - sound_db;
                    q.piece.gain_db += gain_change;
                    q.piece.clone()
                }).collect();
                let first_seq = self.pending.front().map_or(self.next_seq, |q| q.seq);
                self.drawn.retain(|d| d.generation == generation && d.seq >= first_seq);
                for draw in &mut self.drawn {
                    draw.generation = self.generation;
                }
                queue = Some(pieces);
            }
            changes.push((request, sound_db));
        }
        for h in &self.handed {
            let piece = h.pending.front().filter(|_| is_current(h.playing, h.generation));
            changes.push((h.request, playing_db(piece, self.track_sound(h.request).map(|(sound, _)| sound), h.playing.map(|(_, _, media)| media))));
        }
        if let Some(head) = self.crossfade.as_ref().map(|c| &c.outgoing)
            && let Some(request) = head.request
        {
            changes.push((request, playing_db(head.pending.front(), head.sound.as_ref(), head.reach_chunk.as_ref().map(|cursor| cursor.media))));
        }
        let mut moved = Vec::new();
        for (request, sound_db) in changes {
            let Some(voice) = self.track_sound_mut(request) else { continue };
            if voice.kind == TrackSoundKind::Impulse {
                continue;
            }
            voice.edited_db += track_db + sound_db;
            voice.edited_sound_db += sound_db;
            if track_db + sound_db != 0.0 {
                moved.push(request);
            }
        }
        let renew = |sound: &mut Arc<SoundDefinition>| {
            if let Some(now) = edited_sound(sound, sounds) {
                *sound = now;
            }
        };
        self.sound.iter_mut().for_each(renew);
        self.pending.iter_mut().for_each(|q| renew(&mut q.sound));
        self.overlaps.iter_mut().for_each(|v| renew(&mut v.sound));
        self.handed.iter_mut().flat_map(|h| h.pending.iter_mut()).for_each(|q| renew(&mut q.sound));
        self.reach_chunk.iter_mut().for_each(|cursor| renew(&mut cursor.sound));
        if let Some(head) = self.crossfade.as_mut().map(|c| &mut c.outgoing) {
            head.sound.iter_mut().for_each(renew);
            head.pending.iter_mut().for_each(|q| renew(&mut q.sound));
            head.reach_chunk.iter_mut().for_each(|cursor| renew(&mut cursor.sound));
        }
        EditedVoices { moved, queue }
    }

    fn head(&self, reach: bool) -> TrackHead {
        TrackHead {
            request: self.request,
            generation: self.generation,
            next_seq: self.next_seq,
            pending: self.pending.clone(),
            tail: self.tail,
            current: self.current,
            alternate: self.alternate,
            sound: self.sound.clone(),
            ordered_left: self.ordered_left,
            last_choice: self.last_choice.clone(),
            reach_chunk: self.reach_chunk.clone(),
            reach_selection: self.random.filter(|_| reach).map(|random| ReachHeadSelection {
                random, histories: self.histories.clone(), drawn: self.drawn.clone(),
            }),
        }
    }

    fn restore(&mut self, head: TrackHead) {
        self.request = head.request;
        self.generation = head.generation;
        self.next_seq = head.next_seq;
        self.pending = head.pending;
        self.tail = head.tail;
        self.current = head.current;
        self.alternate = head.alternate;
        self.sound = head.sound;
        self.ordered_left = head.ordered_left;
        self.last_choice = head.last_choice;
        if let Some(cursor) = &head.reach_chunk {
            self.playing = Some((cursor.generation, cursor.seq, cursor.media));
        }
        self.reach_chunk = head.reach_chunk;
        if let Some(selection) = head.reach_selection {
            self.random = Some(selection.random);
            self.histories = selection.histories;
            self.drawn = selection.drawn;
        }
        self.released = false;
    }

    fn commit_reach_queued(&mut self) {
        if let Some(cursor) = self.reach_chunk.as_ref().filter(|cursor| Some(cursor.request) == self.request)
            && let Some(selected) = cursor.selected_successor(&self.pending, self.generation)
        {
            let seq = selected.seq;
            self.drawn.retain(|d| d.generation == self.generation && d.seq > seq);
        }
    }

    /// Discard mixer-only draws at a queue replacement or source loss.
    /// The first uncommitted draw's input is the last native selection's
    /// output. A device rewind never restores these already committed draws.
    fn discard_reach_draws(&mut self) {
        if let Some(d) = self.drawn.pop_front() {
            self.random = Some(d.random);
            self.histories = d.histories;
            self.ordered_left = d.ordered_left;
            self.drawn.clear();
        }
    }

    /// Make `request`, a sound linked after the deleted primary, the
    /// track's primary as it is: nothing is queued on it (it plays out what
    /// it plays: an impulse, a former primary's `out`, a fade-out), Halo 2's
    /// stop takes it as the primary ([`LoopingSoundController::finish_stop`]),
    /// and its `Ended` runs the tracker's
    /// stop callback again ([`LoopingSoundController::promote_linked`]) or
    /// restarts the track ([`Self::resume_after_end`]). Halo 2 `0x4F0F40`
    /// and Reach `0x14026ED50` only move the track's primary pointer; the
    /// sound itself is unchanged. `voice` is its entry beside the track.
    fn play_out_as_primary(&mut self, request: RequestId, voice: Option<Voice>) {
        self.promoted = Some(request);
        self.request = Some(request);
        self.voice = voice.as_ref().and_then(|v| v.track);
        // Its own pieces carry another queue generation (an overlap's
        // default one, a former primary's old one): a new one keeps their
        // reports from being read as the track's.
        self.generation = self.generation.next();
        self.next_seq = 0;
        self.pending.clear();
        self.drawn.clear();
        self.tail = None;
        if let Some(voice) = voice {
            self.sound = Some(voice.sound);
        }
        self.released = true;
        self.retry = false;
        self.restart = None;
        // A crossfade's outgoing voice keeps its retirement at the end of
        // its ramp (its fade-out runs on; it can no longer be reversed, as
        // a released primary takes no alternate switch).
        if !self.crossfade.as_ref().is_some_and(|c| c.outgoing.request == Some(request)) {
            self.crossfade = None;
        }
        self.playing = None;
        self.reach_chunk = None;
        self.resume = false;
        self.resume_after_end = true;
    }

    /// Whether the track's main voice is a sound made its primary by the
    /// tracker's stop callback ([`Self::play_out_as_primary`]): an
    /// impulse or a released former primary playing out.
    fn primary_is_promoted(&self) -> bool {
        self.request.is_some() && self.promoted == self.request
    }

    /// The definition of the latest piece the game would have queued on
    /// the track's main voice: what Reach keeps at the sound's `+16`
    /// (`0x1400CEB90` writes it with each piece queued, a state change's
    /// included, `0x140272D70`;
    /// [`LoopingSoundController::promote_same_definition`]).
    ///
    /// The game's queue is shallower than the preview's coverage queue
    /// ([`LoopingSoundController::draw_ahead`] keeps
    /// [`SoundSettings::queue_ahead_ms`] queued for the mixer). Reach's
    /// platform source holds at most two buffers (`reach_tag_test`
    /// `0x1405B9820`, read whole: asserts `m_queued_sound_count <
    /// k_number_of_queued_sounds` with the count at source `+112` checked
    /// `< 2`; its state at `+113` goes 0/2/3 → 4 on the first buffer
    /// queued and 4 → 5 on the second, 5 asserting "cannot queue into a full
    /// sound source"). The loop-track update `0x140274610` (read whole)
    /// reads that state (`0x1400C42B0` → `0x1402791E0` → `0x1405BADF0` →
    /// `0x1405B9130`: source `+113`) and, when it is 5 (full) with no state
    /// change waiting (track `+16 == +20`, current and queued playback
    /// state), draws nothing; otherwise it draws the next piece (`+16`
    /// written, sound `+4 |= 0x40` pending) and hands it to the source only
    /// when the chunk is resident (`0x1400D00E0` → `0x1400CCD30`) and the
    /// source is not full. So with no state change the sound's `+16` runs
    /// one piece past the playing one (the one buffer queued behind it);
    /// a state change is drawn even into a full source
    /// (`0x140272D70` from the same update), so its definition is `+16`
    /// one piece further, as soon as it is queued.
    ///
    /// Here: from the playing piece (the first queued piece before the
    /// voice reports one), the next queued piece (the one buffer queued
    /// behind it); but when a later piece starts another state, that state
    /// change. The preview's coverage queue may still hold pieces of the
    /// old state past the source's two-buffer depth when the state changes
    /// (they were drawn ahead for the mixer before the change); the game
    /// never drew them (a full source with no state change waiting draws
    /// nothing, `0x140274610`), and draws the state change into the source
    /// on the next update (`0x140272D70`), so those old-state pieces are
    /// skipped: `+16` is the state change's definition. The first piece of
    /// another state is that change; what the preview drew ahead behind it
    /// (the new state's natural successors, `NEXT_STATE`, e.g. an
    /// alternate transition's body) the source has not taken yet.
    /// With chunk feedback, project the source's second buffer from the
    /// first unretired chunk. Native `0x140269350` advances from the last
    /// *queued* index; it returns `0xFFFF` for the final chunk.
    /// `0x140274610` may select a waiting state into a full source once
    /// that queued chunk is final (or eligible for a marker transition).
    /// Without a waiting state a full source makes no draw. The new
    /// definition is recorded before submission, even if its media is late.
    fn queued_definition(&self) -> Option<Arc<SoundDefinition>> {
        if let Some(cursor) = self.reach_chunk.as_ref().filter(|cursor| Some(cursor.request) == self.request) {
            return Some(cursor.queued_definition(&self.pending, self.generation));
        }
        // A not-yet-playing Reach recording has selected only its first
        // chunk. Retain the piece-level fallback for feedback producers
        // without a Reach layout.
        if let Some(first) = self.pending.front()
            && first.sound.media.iter().any(|m| m.id == first.piece.media && !m.reach_chunks.is_empty())
        {
            return Some(Arc::clone(&first.sound));
        }
        let playing = self.playing.filter(|(generation, _, _)| *generation == self.generation).map(|(_, seq, _)| seq);
        let base = playing.or_else(|| self.pending.front().map(|q| q.seq));
        let Some(base) = base else { return self.sound.clone() };
        let mut after = self.pending.iter().filter(|q| q.seq > base);
        let current = self.pending.iter().find(|q| q.seq == base);
        let Some(one) = after.next() else {
            return current.map(|q| Arc::clone(&q.sound)).or_else(|| self.sound.clone());
        };
        // Old-state pieces past the two buffers are skipped: the first
        // piece of another state behind the queued buffer is the state
        // change `0x140272D70` drew.
        let drawn = after.find(|q| q.state != one.state).unwrap_or(one);
        Some(Arc::clone(&drawn.sound))
    }

    fn new() -> Self {
        TrackRuntime {
            request: None,
            generation: QueueGeneration::default(),
            next_seq: 0,
            pending: VecDeque::new(),
            tail: None,
            current: LoopState::In,
            alternate: false,
            sound: None,
            voice: None,
            pitch_scale: 1.0,
            overlaps: Vec::new(),
            released: false,
            broken: Vec::new(),
            ordered_left: None,
            last_choice: None,
            random: None,
            histories: HashMap::new(),
            crossfade: None,
            retry: false,
            layer_on: true,
            marker_stamp: None,
            culled: false,
            playing: None,
            reach_chunk: None,
            restart: None,
            resume: false,
            awaiting_range: false,
            handed: Vec::new(),
            drawn: VecDeque::new(),
            resume_after_end: false,
            linked: Vec::new(),
            promoted: None,
        }
    }
}

/// One detail's live state (Ares `looping_sound_detail_datum`).
#[derive(Debug, Clone)]
struct DetailRuntime {
    /// `next_play_time`, integer world milliseconds; `None` while waiting
    /// for the previous play's end (a period counted from the end of a
    /// playback whose length the world does not know).
    deadline_ms: Option<i64>,
    /// The period already drawn for that wait, seconds, and the request.
    waiting: Option<(RequestId, f32)>,
    voices: Vec<Voice>,
    /// A `Silent` was reported for this detail (reported once).
    silenced: bool,
    /// The last start this detail emitted and the deadline it fired at, so
    /// a refusal by the world's admission can restore that deadline
    /// ([`LoopingSoundController::detail_refused`]).
    last_fire: Option<(RequestId, i64)>,
    /// Voices already fading out for the loop's stop ([`detail_stop`]):
    /// the game starts that fade once, at the tracker's miss, which also
    /// sets the sound's stop-tracking bit (Ares `sound_track_and_update`
    /// `_sound_stop_tracking_bit`, `sound_manager.cpp:1737`; Reach
    /// `0x1400C7800` `+4 |= 0x100`), so the tracker never runs for it again
    /// and the loop's later deletion leaves it to finish that fade.
    stop_fading: Vec<RequestId>,
    /// Voices whose tracker never runs: Halo CE's delayed bit
    /// ([`LoopingSoundController::detail_never_tracked`]). Neither the
    /// loop's stop nor its deletion reaches them.
    never_tracked: Vec<RequestId>,
}

/// One live loop.
#[derive(Debug, Clone)]
pub struct LoopingSoundController {
    pub definition: Arc<LoopingSoundDefinition>,
    /// The controller's own generator (spec §6.1 step 1: drawing ahead
    /// would change the interleaving with a shared generator, so each loop
    /// draws from a stream seeded at creation; a traced preview deviation).
    random: SoundRandom,
    /// Selection history per `sound` tag (lowercase path).
    histories: HashMap<String, PermutationHistory>,
    tracks: Vec<TrackRuntime>,
    details: Vec<DetailRuntime>,
    started: bool,
    stopped: bool,
    /// The stop was a forced one ([`LoopStop::Fade`] / [`LoopStop::Immediate`]:
    /// an owner deleted, the world retired), not the game's stop refresh:
    /// nothing resumes it ([`Self::resume_from_stop`]).
    forced_stop: bool,
    /// A Wwise loop reported `UnsupportedVersion` and is done.
    unsupported: bool,
    /// Component sounds already reported silent (per track and path).
    reported: Vec<(u16, String)>,
    /// Halo 2: the remastered peer (h2-paired-loops.md), when created.
    peer: Option<Box<LoopingSoundController>>,
    /// This controller is a peer (it never creates one itself).
    is_peer: bool,
    /// The edition mute last applied to this controller's voices.
    muted: bool,
    seed: u32,
    /// Reach: the active layers, bits 1–4 (`mask & (1 << layer)`); empty
    /// at creation.
    layer_mask: u32,
    /// Reach: the marker counter now (the unit the gate compares).
    marker_counter: i32,
    /// The main requests of the tracks a `synchronize tracks` loop started
    /// together (one sync group).
    sync_members: Vec<RequestId>,
    /// The fade every track's first piece takes at [`Self::start`] instead
    /// of its own start fade ([`Self::set_entry_fade`]: a Reach loop
    /// recreated after a missed refresh).
    entry_fade_ms: Option<f32>,
    /// The loop is created by a continuing refresh, not a start
    /// ([`Self::set_continue_start`]): every track starts as a track found
    /// without a sound ([`Self::resume_track`]).
    continue_start: bool,
    /// Detail voices this controller let go of when its loop was deleted
    /// ([`DetailStop::Untracked`]): still playing, no longer the loop's.
    /// The world takes them ([`Self::take_untracked_details`]) and leaves
    /// each where its source last was.
    untracked_details: Vec<RequestId>,
    /// When the tracks' pitch was last moved, seconds of world time.
    pitch_time_s: Option<f64>,
}

/// A track's generator as the loop's creation seeds it. Tracks that share
/// one seed are lane 0.
fn track_random(seed: u32, lane: u64) -> SoundRandom {
    SoundRandom::seeded(&[u64::from(seed), 0x0074_7261_636b, lane])
}

/// The time in integer world milliseconds (the games' `render_time`).
fn render_ms(ctx: &LoopContext<'_>) -> i64 {
    let rate = if ctx.tick_rate > 0.0 { f64::from(ctx.tick_rate) } else { 60.0 };
    (ctx.now.as_ticks() * 1000.0 / rate).floor() as i64
}

/// Fade `request` out over `ms`, or cut it when `ms` is zero (an authored
/// zero-duration fade ends at the next update, h2-paired-loops.md "Fade
/// controls"; `Release` with zero would instead let the queue play out).
/// A fade's endpoint is `T + D + 1` ms (h2-paired-loops.md: a 100 ms fade
/// armed at 1000 reaches the floor at 1101; reach-refresh.md), so one
/// millisecond is added.
fn fade_out(request: RequestId, ms: f32, ctx: &LoopContext<'_>, out: &mut Vec<LoopEmit>) {
    if ms > 0.0 && ms.is_finite() {
        out.push(LoopEmit::Release { request, at: ctx.now, fade_ms: ms + 1.0 });
    } else {
        out.push(LoopEmit::Cancel { request, fade_ms: 0.0 });
    }
}

/// The amount a `scale` adds to a sound's skip fractions (as
/// [`crate::sound::game_sound::impulse_piece`] computes it).
fn skip_modifier(sound: &SoundDefinition, scale: f32) -> f32 {
    let (lo, hi) = sound.scale.skip_fraction_modifier;
    sound.playback.skip_fraction_modifier + lo + (hi - lo) * scale.clamp(0.0, 1.0)
}

/// A detail's random offset (Ares `detail_sound_random_offset`,
/// `looping_sound_manager.cpp:2286–2314`; ODST `0x140570380`, Reach
/// `0x14026F9D0`): distance first; zero gives no offset and no angle draws;
/// else pitch, then yaw, and the direction scaled by the distance.
fn random_offset(detail: &LoopDetail, random: &mut SoundRandom) -> [f32; 3] {
    let distance = random.range(detail.distance_bounds.0, detail.distance_bounds.1);
    if distance == 0.0 {
        return [0.0; 3];
    }
    let pitch = random.range(detail.pitch_bounds.0, detail.pitch_bounds.1);
    let yaw = random.range(detail.yaw_bounds.0, detail.yaw_bounds.1);
    [yaw.cos() * pitch.cos() * distance, yaw.sin() * pitch.cos() * distance, pitch.sin() * distance]
}

/// How long a chosen piece plays, milliseconds, when the sound says
/// (reach-timing.md: `frames × 1000 / rate × 2^(pitch/1200)`; Reach's
/// frames are the generated scheduling count, not the decoded length).
/// `None` when the frame count or the rate is not known.
///
/// Reach is `0x140263D00`: the permutation length `0x140269790`
/// ([`reach_permutation_length_ms`]: 48 kHz under FMOD whatever the tag's
/// rate, scaled by `2^(natural/1200)` over `2^(min/1200)` with `min` the
/// sound's lowest random pitch plus its lowest scale pitch modifier) times
/// `2^((pitch − natural)/1200)`, `pitch` the playing sound's pitch
/// (instance `+200`, the caller `0x140271BB0`) [traced: `0x140263D00`,
/// `0x140269790`, `0x140266880`].
///
/// [`reach_permutation_length_ms`]: crate::sound::sound_definitions::reach_permutation_length_ms
fn piece_duration_ms(sound: &SoundDefinition, piece: &Piece) -> Option<f32> {
    let range = sound.pitch_ranges.get(piece.choice.pitch_range as usize)?;
    let frames = range.permutations.get(piece.choice.permutation as usize)?.sample_count?;
    if sound.game == GameId::HaloReach {
        let length = crate::sound::sound_definitions::reach_permutation_length_ms(sound, range, frames) as f32;
        return Some(length * ((piece.pitch_cents - range.natural_pitch) / 1200.0).exp2());
    }
    // A recording in the tag knows its rate; a bank's comes from the tag's
    // `sample rate` (Reach details schedule by the generated frame count
    // over it, reach-rows.md, reach-timing.md).
    let rate = match sound.media.iter().find(|m| m.id == piece.media).map(|m| &m.source) {
        Some(MediaSource::InTag { sample_rate, .. } | MediaSource::Synthetic { sample_rate, .. }) => *sample_rate,
        Some(MediaSource::Fmod { .. } | MediaSource::WwiseEvent { .. } | MediaSource::Wem { .. }) | None => sound.sample_rate?,
    };
    if rate == 0 {
        return None;
    }
    Some(frames as f32 * 1000.0 / rate as f32 * (piece.pitch_cents / 1200.0).exp2())
}

/// The most pieces a track queues ahead beyond
/// [`SoundSettings::queue_depth`] to reach its time coverage (a guard
/// against a table of very short pieces).
const MAX_COVERAGE_PIECES: usize = 64;

/// How long the pieces queued behind the one playing play together,
/// milliseconds, and how many there are; `None` when any one's length is
/// unknown ([`piece_duration_ms`]). The piece playing (`playing`, its
/// sequence; it stays in `pending` until consumed) is not coverage: what
/// it has left is unknown here, and counting its whole length let a long
/// piece stand for the queue, so nothing followed it and the voice ran dry
/// at every seam (forge_halo's ambience, 2026-12-16).
fn queued_coverage_ms(pending: &VecDeque<QueuedPiece>, playing: Option<u32>) -> Option<(f32, usize)> {
    pending
        .iter()
        .filter(|q| playing.is_none_or(|seq| q.seq > seq))
        .try_fold((0.0f32, 0usize), |(sum, n), q| piece_duration_ms(&q.sound, &q.piece).map(|ms| (sum + ms.max(0.0), n + 1)))
}

/// Whether a voice has enough queued ahead
/// ([`LoopingSoundController::draw_ahead`]).
fn queue_covered(pending: &VecDeque<QueuedPiece>, playing: Option<u32>, settings: &SoundSettings) -> bool {
    let depth = settings.queue_depth.max(1);
    let covered = match queued_coverage_ms(pending, playing) {
        Some((ms, queued)) => queued > 0 && ms >= settings.queue_ahead_ms,
        None => pending.len() >= depth,
    };
    covered || pending.len() >= depth + MAX_COVERAGE_PIECES
}

/// Reach's scheduled length for a piece whose permutation has no runtime
/// row (no scheduling frame count, [`SoundPermutation::sample_count`]):
/// zero, so `relative to end of playback` counts from now
/// (reach-timing.md). `None` for the other titles (the world waits for the
/// piece's end) and for a piece that does not name a permutation.
///
/// [`SoundPermutation::sample_count`]: crate::sound::sound_definitions::SoundPermutation::sample_count
fn reach_missing_row_duration(game: GameId, sound: &SoundDefinition, piece: &Piece) -> Option<f32> {
    let permutation = sound.pitch_ranges.get(piece.choice.pitch_range as usize)?.permutations.get(piece.choice.permutation as usize)?;
    (game == GameId::HaloReach && permutation.sample_count.is_none()).then_some(0.0)
}

/// Reach's sound `+168`, milliseconds: the sound postprocess (`0x140264820`) zeroes
/// it, then for each pitch range that postprocesses
/// keeps the largest `0x140269790` length
/// ([`reach_permutation_length_ms`]) of every permutation of the range,
/// usable or not, and every one of its language rows (12 when the sound's
/// class `class` keeps every language, else one) [traced: `0x140264820`,
/// `0x140269580`], truncated to an integer at each step. `None` when no
/// permutation's frame count is known.
///
/// [`reach_permutation_length_ms`]: crate::sound::sound_definitions::reach_permutation_length_ms
fn longest_duration_ms(sound: &SoundDefinition, class: Option<&SoundClass>) -> Option<f32> {
    let every_language = class.is_some_and(|class| class.keeps_every_language());
    let mut longest: Option<f32> = None;
    for range in &sound.pitch_ranges {
        for permutation in &range.permutations {
            let rows = if every_language && !permutation.language_sample_counts.is_empty() { &permutation.language_sample_counts[..] } else { permutation.sample_count.as_slice() };
            for &frames in rows {
                let ms = crate::sound::sound_definitions::reach_permutation_length_ms(sound, range, frames) as f32;
                longest = Some(longest.map_or(ms, |l: f32| l.max(ms)));
            }
        }
    }
    longest
}

impl LoopingSoundController {
    /// A controller for `definition`, seeded from its owner and slot.
    ///
    /// Halo 2 paired loops (h2-paired-loops.md): hand the original
    /// definition; in remastered mode the controller creates the peer for
    /// its `remastered looping sound` itself (the module documentation).
    pub fn new(definition: Arc<LoopingSoundDefinition>, seed: u32) -> Self {
        // Reach: a generator per track; one seed for all when the loop
        // synchronizes (`0x14027CAF0`, flags `0x30`), else one per track.
        // Halo 2 draws a track's start and wraps from the track's own seed
        // when the loop synchronizes (`0x4F3B30` `&track+8`, `0x4F26B0`,
        // flags `0x30`), else from the global one (research w9 g1:269).
        // Synchronized tracks share one initial seed **[traced:
        // `halo2_tag_test` `0x4F1E30` writes every track's `+8` from
        // `0x4F6F00` on the loop's playback controller, which reads the
        // controller's one seed (`+8`, drawn once by `0x4F7020`) and
        // advances nothing]**.
        let synchronized = definition.flags.synchronize_playback || definition.flags.synchronize_tracks;
        let per_track = definition.game == GameId::HaloReach || (definition.game == GameId::Halo2 && synchronized);
        let tracks = (0..definition.tracks.len())
            .map(|t| {
                let mut rt = TrackRuntime::new();
                if per_track {
                    let lane = if synchronized { 0 } else { t as u64 + 1 };
                    rt.random = Some(track_random(seed, lane));
                }
                rt
            })
            .collect();
        let details = definition.details.iter().map(|_| DetailRuntime { deadline_ms: None, waiting: None, voices: Vec::new(), silenced: false, last_fire: None, stop_fading: Vec::new(), never_tracked: Vec::new() }).collect();
        LoopingSoundController {
            definition,
            random: SoundRandom::seeded(&[u64::from(seed)]),
            histories: HashMap::new(),
            tracks,
            details,
            started: false,
            stopped: false,
            forced_stop: false,
            unsupported: false,
            reported: Vec::new(),
            peer: None,
            is_peer: false,
            muted: false,
            seed,
            layer_mask: 0,
            marker_counter: 0,
            sync_members: Vec::new(),
            entry_fade_ms: None,
            continue_start: false,
            untracked_details: Vec::new(),
            pitch_time_s: None,
        }
    }

    /// Start every track with its first piece fading in over `fade_ms`
    /// rather than the track's own start fade: a Reach loop recreated on the
    /// refresh after a missed one (reach-expiry.md "Return": the same record
    /// resumed with a new loop and voice and a 500 ms re-entry fade on all
    /// three placements, [`REACH_REENTRY_FADE_MS`]). Takes effect at the next
    /// [`Self::start`]; a started controller is unchanged.
    pub fn set_entry_fade(&mut self, fade_ms: f32) {
        if !self.started && fade_ms.is_finite() && fade_ms >= 0.0 {
            self.entry_fade_ms = Some(fade_ms);
        }
    }

    /// The loop is created by a refresh that continues a running record
    /// rather than starting it: Halo 2 deletes a loop no refresh reached on
    /// a game update (`halo2_tag_test` `0x4F2830`: the loop's refresh
    /// stamp, `+83`, set by `0x4F3B30`, differs from the frame's), and the
    /// record, still active, refreshes with the loop command when the
    /// listener returns (`0x457FB0`), which creates a new loop. Its tracks
    /// do not play `in` (that is the start command's alone) but begin as
    /// tracks found without a sound: the body, fading in over
    /// [`LOOP_COMPONENT_FADE_BACK_IN_MS`] (`Self::resume_track`; Ares
    /// `looping_sound_manager.cpp:700–812`; Halo 2 `0x4F3B30` creates the
    /// loop for refresh states 0 and 1, plays `in` only under state 0, and
    /// under state 1 starts the loop sound with `0x432530(1, 2, 0.5)`, the
    /// 0.5 s fade-in). Takes effect at the
    /// next [`Self::start`]; a started controller is unchanged.
    pub fn set_continue_start(&mut self) {
        if !self.started {
            self.continue_start = true;
        }
    }

    /// Whether the controller's start is the loop command (no `in`):
    /// [`Self::set_continue_start`] was called and the controller has not
    /// started. Read for a Halo 2 `combine all 3d playback` member, which
    /// never starts its own controller: its refresh state decides whether
    /// the shared loop replays its `in` ([`Self::replay_in`]).
    pub fn continues_on_start(&self) -> bool {
        !self.started && self.continue_start
    }

    /// Halo 2: a start refresh (refresh state 0) that finds the loop
    /// already running. `halo2_tag_test` `0x4F3B30` (read whole) creates
    /// no loop when one of the identifier exists, but its track walk still
    /// tests `!refresh_state && track +32 != NONE` (the track's `in`) for
    /// every track: so each record that start-refreshes a running
    /// definition-keyed (`combine all 3d playback`) loop plays each
    /// track's `in` again. Ares `sound_refresh_looping`
    /// (`looping_sound_manager.cpp`, the `refresh_state ==
    /// _looping_sound_refresh_start && start_sound != NONE` branch) is the
    /// same function in Halo 3. What is played, per track with an `in`:
    ///
    /// - `fade in at start` set: the `in` as an **impulse** (`0x4F2010`
    ///   with sound kind 0; Ares `_sound_impulse`), here an overlap voice
    ///   (`Self::start_overlap`). The game also restarts the fade-in of
    ///   the track's playing loop sounds over its `fade in duration`
    ///   (`0x432530(1, 1, +12, sound, NONE)` on each linked sound of kind
    ///   2; Ares `loop_track_fade_in`) and fades the track's `out`, if one
    ///   plays, out over the same time. The fade-in starts from −64 dB
    ///   unless a fade is active on the sound (`0x432530`: `+184` is −64
    ///   dB when the sound's fade flag, `+4` bit `0x80`, is clear, else its
    ///   current level `0x42E1B0`), and the fade update clears that flag
    ///   once a fade-in has ended (`0x4342C0` at `0x4345AA`): so a body
    ///   playing at full level drops to −64 dB and fades back in; a body
    ///   still fading starts from its current level. The mixer reads each
    ///   body's own envelope at the refresh (`restart_body_fade_in`).
    /// - otherwise: the `in` as the track's new primary sound (`0x4F2010`
    ///   kind 1, `_sound_start_track`), linked into the track's sound list
    ///   after the playing one (`+108`/`+112`), and the track's playback
    ///   states set back to `in` (`+148 = +149 = 0`); the same walk then
    ///   queues the body after it (`+149` = the successor of `in`). The
    ///   channel update (`0x4F4E00`) commits a state change only on the
    ///   primary sound, at its last chunk (`0x4F38B0`), so the `in` plays
    ///   once and its voice goes on into a new body; the former primary,
    ///   now a plain track sound, takes no state change and draws its next
    ///   permutation at each last chunk, looping on. Here the `in` starts a
    ///   new main voice (a new generation: `in`, then the body) and the old
    ///   main voice is kept as a handed-over voice (`HandedVoice`) that
    ///   keeps queuing its body (`Self::feed_handed`), drawing from its
    ///   own copy of the selection state (sound `+104`, and `+100` when the
    ///   loop synchronizes; `HandedVoice`). A stop that fades the track's
    ///   linked voices fades it too (`0x4F1AD0` walks the list); a normal
    ///   stop that does not fade leaves it looping (`0x4F3B30` state 2
    ///   touches the primary alone), as does the game, whose loop then
    ///   stays while the voice plays.
    ///
    /// With `fade in at start`, a playing `out` of the track (one only:
    /// `0x4F1BF0` returns the first in the list) is faded out over the
    /// `fade in duration` (`Self::fade_out_playing_out`). In the preview
    /// only a stop plays an `out`, so that fade is reached through a start
    /// refresh of a **stopping** loop, which this replay skips: `0x4F3B30`
    /// finds it by definition and identifier, walks it under state 0 and
    /// ends by writing the loop's refresh state `+82 = 0`, so the loop runs
    /// again ([`Self::resume_from_stop`]).
    ///
    /// Record flag `0x10` (`0x457FB0` passes the record's `+4` low byte as
    /// the playback flags) turns a start into the loop command for an
    /// existing loop; an attachment's record (`+4 = 0x100`, `0x44F8D0`)
    /// and an effect's (`0x0101`, `0x44F760`) leave it clear. Nothing on a
    /// controller that has not started, is stopping, or is not Halo 2's.
    pub fn replay_in(&mut self, ctx: &mut LoopContext<'_>, out: &mut Vec<LoopEmit>) {
        if self.definition.game != GameId::Halo2 || !self.started || self.stopped || self.unsupported {
            return;
        }
        let from = out.len();
        for t in 0..self.tracks.len() {
            if !self.has(t, LoopState::In) {
                continue;
            }
            if self.definition.tracks.get(t).is_some_and(|track| track.flags.fade_in_at_start) {
                // The `out` is looked up before the `in` is created
                // (`0x4F1BF0` precedes `0x4F2010` in `0x4F3B30`).
                let playing_out = self.playing_out(t, ctx);
                self.start_overlap(t, LoopState::In, ctx, out);
                if let Some(request) = playing_out {
                    let ms = self.definition.tracks.get(t).map_or(0.0, |track| track.fade_in_s.max(0.0) * 1000.0);
                    self.fade_out_playing_out(t, request, ms, ctx, out);
                }
                self.restart_body_fade_in(t, ctx.now, out);
            } else {
                self.hand_over_to_in(t, ctx, out);
            }
        }
        self.mute_new_starts(from, out);
    }

    /// Halo 2: a start refresh (refresh state 0) that finds the loop still
    /// stopping (its normal stop played and something of it still sounds).
    /// `halo2_tag_test` `0x4F3B30` (read whole) finds the loop by
    /// definition and identifier, walks its tracks under state 0 (the
    /// stop branch is taken only for state 2) and ends by writing the
    /// loop's refresh state `+82 = 0`: the loop runs again. Per track:
    ///
    /// - With an `in` and `fade in at start`: the `in` as an impulse
    ///   (`0x4F2010` sound kind 0, an overlap voice here), the track's
    ///   playing `out` (`0x4F1BF0(loop, track +64, NONE, track)`, the first
    ///   sound in the track's list on the `out`'s definition) faded out
    ///   over the `fade in duration` (`0x432530(1, 1, +12, NONE, out)`,
    ///   `Self::fade_out_playing_out`), and every linked sound of kind 2
    ///   (a body) fading in again over the same time
    ///   (`Self::restart_body_fade_in`).
    /// - With an `in` and no `fade in at start`: the `in` becomes the
    ///   track's primary (`0x4F2010` kind 1, the track's states set to `in`,
    ///   `+148 = +149 = 0`) and the walk queues the body after it; the
    ///   former primary stays linked and finishes what it plays: its `out`,
    ///   or the fade its stop gave it (`Self::hand_over_to_in`; a released
    ///   voice is not handed over, it plays out).
    /// - A primary still finishing its stop on a track not given a new one
    ///   above (its queued `out`: the successor of `out` is `out`,
    ///   `0xC37E00`, so the walk changes nothing; or the fade-out of a
    ///   `fade out at stop`: the walk does not touch a fading primary)
    ///   plays on. Its end deletes it (`0x4326E0` reason 2 or 4, the
    ///   tracker's stop callback `0x4F0F40` clearing the track's primary);
    ///   the next refresh, now state 1 (the record's `+2` is 0), finds the
    ///   track without a primary and creates its body fading in over 0.5 s
    ///   (`0x432530(1, 2, 0.5, …)`): here the track waits for the voice's
    ///   `Ended` and restarts at the next update (`Self::resume_track`);
    ///   a stop in the meantime cancels the restart, and the voice's
    ///   queued `out` stays the only one.
    /// - A track with no primary (its stop ended already): the walk sets
    ///   its states to `in` (`alt trans in` in the alternate, `LABEL_127`)
    ///   and creates the body (`0x4F2010` kind 2) as at a start: fading in
    ///   over the `fade in duration` with `fade in at start`
    ///   (`0x432530(1, 1, +12, …)`), else with no fade; the transitions it
    ///   passes play as impulses (`Self::resume_track_with`).
    ///
    /// Details resume from the deadlines they held: `0x4F2830` fires none
    /// for a loop whose `+82` is 2 and leaves each detail's next time
    /// (`+88 + 4·d`) as it was, so a Halo 2 normal stop keeps them
    /// (`Self::stop_own`) and an overdue one fires at the next update.
    ///
    /// **Preview deviation:** with `fade in at start`, a body the stop was
    /// fading out (`fade out at stop`, or no `out`) is faded in again on
    /// the same sound in the game (its fade flag is set, so the new fade
    /// starts from its current level, `0x432530`); the preview's stop
    /// released that voice with its fade, which the session cannot take
    /// back, so the track starts a new body fading in over the `fade in
    /// duration` beside it while the old one finishes its fade.
    ///
    /// Nothing on a controller that has not started, is not stopping, was
    /// stopped by a forced stop, or is not Halo 2's
    /// ([`Self::resumable_from_stop`]); the peer is the world's own slot (a
    /// split peer) or follows its original's resume.
    pub fn resume_from_stop(&mut self, ctx: &mut LoopContext<'_>, out: &mut Vec<LoopEmit>) {
        if !self.resumable_from_stop() {
            return;
        }
        self.stopped = false;
        let from = out.len();
        for t in 0..self.tracks.len() {
            self.resume_track_from_stop(t, ctx, out);
        }
        self.mute_new_starts(from, out);
        if let Some(peer) = self.peer.as_mut() {
            peer.resume_from_stop(ctx, out);
        }
    }

    /// Whether a Halo 2 refresh under state 0 or 1 would find this loop
    /// stopping and run it again ([`Self::resume_from_stop`],
    /// [`Self::continue_from_stop`]): started, stopped by the game's stop
    /// refresh (a [`LoopStop::Normal`]; a forced stop is the datum's end,
    /// not a refresh), and its definition read.
    pub fn resumable_from_stop(&self) -> bool {
        self.definition.game == GameId::Halo2 && self.started && self.stopped && !self.forced_stop && !self.unsupported
    }

    /// Halo 2: a continue refresh (refresh state 1) that finds the loop
    /// still stopping: a `combine all 3d playback` loop's other records
    /// refresh the one datum each update, so one record's stop refresh is
    /// followed by the others' continues. `halo2_tag_test` `0x4F3B30`
    /// (read whole): the stop branch is taken only under state 2 (or loop
    /// flag `+80 & 8`); under state 1 the track walk runs as for a running
    /// loop with no `in` (`!refresh_state && track +32 != NONE` fails), and
    /// the function ends with `+82 = refresh state` (1), so the loop runs
    /// again. Per track:
    ///
    /// - No primary (its stop ended): the body is created fading in over
    ///   0.5 s (`0x432530(1, 2, 0.5, …)`; `Self::resume_track`).
    /// - A primary finishing its stop (its queued `out`, or the fade of
    ///   `fade out at stop`): the walk changes nothing on it; its end
    ///   deletes it (`0x4F0F40`) and the next refresh creates the body as
    ///   above (here at the update after its `Ended`, as
    ///   [`Self::resume_from_stop`] does).
    /// - A primary not released took no stop and plays on.
    ///
    /// Details resume from the deadlines they held, as for a start
    /// refresh. Nothing unless [`Self::resumable_from_stop`].
    pub fn continue_from_stop(&mut self, ctx: &mut LoopContext<'_>, out: &mut Vec<LoopEmit>) {
        if !self.resumable_from_stop() {
            return;
        }
        self.stopped = false;
        let from = out.len();
        for t in 0..self.tracks.len() {
            let Some((primary, released)) = self.tracks.get(t).map(|rt| (rt.request.is_some(), rt.released)) else { continue };
            match (primary, released) {
                (false, _) => self.resume_track(t, ctx, out),
                (true, true) => {
                    if let Some(rt) = self.tracks.get_mut(t) {
                        rt.resume_after_end = true;
                    }
                }
                (true, false) => {}
            }
        }
        self.mute_new_starts(from, out);
        if let Some(peer) = self.peer.as_mut() {
            peer.continue_from_stop(ctx, out);
        }
    }

    /// One track of [`Self::resume_from_stop`].
    fn resume_track_from_stop(&mut self, t: usize, ctx: &mut LoopContext<'_>, out: &mut Vec<LoopEmit>) {
        let Some(track) = self.definition.tracks.get(t).cloned() else { return };
        let fade_in_ms = track.fade_in_s.max(0.0) * 1000.0;
        let fade_in_at_start = track.flags.fade_in_at_start;
        let has_in = self.has(t, LoopState::In);
        if has_in && !fade_in_at_start {
            self.hand_over_to_in(t, ctx, out);
            return;
        }
        if has_in {
            // The `out` is looked up before the `in` is created (`0x4F1BF0`
            // precedes `0x4F2010` in `0x4F3B30`).
            let playing_out = self.playing_out(t, ctx);
            self.start_overlap(t, LoopState::In, ctx, out);
            if let Some(request) = playing_out {
                self.fade_out_playing_out(t, request, fade_in_ms, ctx, out);
            }
            self.restart_body_fade_in(t, ctx.now, out);
        }
        let Some(rt) = self.tracks.get(t) else { return };
        let finishing_stop = matches!(rt.current, LoopState::Out | LoopState::AltOut) || rt.pending.iter().any(|p| matches!(p.state, LoopState::Out | LoopState::AltOut));
        let (primary, released) = (rt.request, rt.released);
        match primary {
            None => {
                let fade_ms = if fade_in_at_start { fade_in_ms } else { 0.0 };
                self.resume_track_with(t, fade_ms, ctx, out);
            }
            Some(request) if released && has_in && !finishing_stop => {
                // A body the stop is fading out (the deviation above): it
                // finishes its fade as a linked voice, and a new body fades
                // in now.
                if let Some(rt) = self.tracks.get_mut(t) {
                    if let Some(sound) = rt.sound.clone() {
                        rt.overlaps.push(Voice { request, sound, offset: None, track: rt.voice });
                    }
                    rt.request = None;
                    rt.pending.clear();
                    rt.playing = None;
                }
                self.resume_track_with(t, fade_in_ms, ctx, out);
            }
            Some(_) if released => {
                // The primary finishes its stop; the track restarts at the
                // update after its end.
                if let Some(rt) = self.tracks.get_mut(t) {
                    rt.resume_after_end = true;
                }
            }
            // A primary not released has not taken a stop (none reaches
            // here after a stop): it plays on.
            Some(_) => {}
        }
    }

    /// Forget `request`, one of a track's overlap voices (a transition, or
    /// `in` / `out` played as an impulse: [`LoopPart::TrackOverlap`]), so a
    /// stop no longer fades or cuts it and the loop no longer waits for it:
    /// Halo 2 keeps such a sound playing, untracked, when its loop is
    /// deleted (the world's [`crate::sound::sound_world`] Halo 2 loop
    /// deletion; `halo2_tag_test` `0x42D490`: a sound of kind 0 whose
    /// tracker `0x4F0C10` fails plays on unless its class stops when
    /// attached). Returns whether the request was one.
    pub fn forget_overlap(&mut self, request: RequestId) -> bool {
        if !self.owns_own(request) {
            return self.peer.as_mut().is_some_and(|peer| peer.forget_overlap(request));
        }
        for rt in &mut self.tracks {
            if rt.handed.iter().any(|h| h.request == request) {
                return false;
            }
            if let Some(i) = rt.overlaps.iter().position(|v| v.request == request) {
                rt.overlaps.remove(i);
                return true;
            }
        }
        false
    }

    /// [`Self::replay_in`] without `fade in at start`: track `t`'s `in`
    /// becomes its primary (a new main voice, `in` then the body) and the
    /// playing main voice is handed over ([`HandedVoice`]).
    ///
    /// When the `in` draws nothing, the track's primary becomes `NONE` all
    /// the same and the same walk starts a new body \[traced:
    /// `halo2_tag_test` `0x4F3B30` writes `0x4F2010`'s result, `NONE`
    /// included, to the track's primary and sets its states to `in`; the
    /// walk then takes the successor body, looks for a sound of it in the
    /// track's list from the primary (`0x4F1BF0`, which finds nothing from
    /// `NONE`) and creates one (`0x4F2010` kind 2, no fade at refresh state
    /// 0 without `fade in at start`), which becomes the primary in the
    /// body's state; `0x4F2010` links a new sound to nothing when the
    /// primary is `NONE`\]. The old voice is handed over as an orphan
    /// ([`HandedVoice::orphaned`]): it loops on outside the track's list. A
    /// body that draws nothing too leaves the track without a primary, and
    /// the next refresh restarts it ([`Self::retry_track`]).
    fn hand_over_to_in(&mut self, t: usize, ctx: &mut LoopContext<'_>, out: &mut Vec<LoopEmit>) {
        // The old primary's own selection state is the track's as of its
        // last channel update, before the `in` is created (`0x4F4E00` copies
        // track `+4`/`+8` into sound `+104`/`+100` while it is the primary;
        // [`HandedVoice`]): taken before the `in`'s draw advances the
        // track's generator.
        //
        // The preview drew the old voice's queue ahead
        // ([`SoundSettings::queue_ahead_ms`]): the pieces queued after the
        // one playing are already in the session and play on that voice,
        // and they are the draws the game's sound makes from its copy, in
        // order (from the state after the playing piece's draw, `0x4F4E00`
        // at each last chunk). So the voice's copy is the track's state
        // after them (`held`, taken now), and it draws on from there
        // ([`Self::feed_handed`]). The track itself is the game's: it has
        // drawn only up to the playing piece, so it is rewound to that
        // state ([`Self::game_selection`]) before the `in` is drawn
        // (`0x4F3B30` → `0x4F2010` draws the `in` from track `+8` / `+4`),
        // and the new primary's body draws continue from there.
        let held = self.tracks.get(t).map(|rt| (rt.random, rt.histories.clone()));
        if let Some((random, histories)) = self.game_selection(t)
            && let Some(rt) = self.tracks.get_mut(t)
        {
            rt.random = Some(random);
            rt.histories = histories;
        }
        // `NONE` when the `in` draws nothing: the old voice is then cut off
        // from the track's list, and the body starts alone.
        let drawn_in = self.draw(t, LoopState::In, 0, ctx, out);
        let orphaned = drawn_in.is_none();
        let definition = Arc::clone(&self.definition);
        let Some(rt) = self.tracks.get_mut(t) else { return };
        if let Some(request) = rt.request.take() {
            // The old voice keeps looping the body it queued last; a voice
            // still on `in` or a transition loops the body it was heading
            // for.
            let state = rt.pending.back().map(|p| p.state).or(rt.tail).filter(|s| s.is_body()).or_else(|| Some(rt.current).filter(|s| s.is_body()));
            let old_sound = rt.sound.clone();
            match (state, rt.released) {
                (Some(state), false) => {
                    // A synchronized loop's track keeps its own generator and
                    // history (`rt.random`, `rt.histories`: track `+8`, `+4`),
                    // which the voice takes copies of. An unsynchronized
                    // loop's primary draws from the definition's history
                    // (`0x4F2760` → `0x4EA2A0`) and never writes track `+4`
                    // (`0x4F27D0` writes the definition's), so the copy the
                    // voice draws from is the track's untouched `+4`: an
                    // empty history **[traced: the loop datum is zeroed at
                    // its allocation (`0x4F1E30` → `0x4A2BB0` → `0x4A2A00`
                    // → `datum_initialize` `0x4A2A80`: `memset(datum, 0,
                    // size)`), and neither `0x4F1E30` nor `0x4F3B30`
                    // writes track `+4`]**;
                    // and it draws from the global seed (`0x4F26B0`).
                    let (random, history) = match &held {
                        Some((Some(random), histories)) => {
                            let key = definition.tracks.get(t).and_then(|track| component(track, state)).map(|path| path.to_ascii_lowercase());
                            (Some(*random), key.and_then(|key| histories.get(&key).cloned()).unwrap_or_default())
                        }
                        _ => (None, PermutationHistory::default()),
                    };
                    let pending = std::mem::take(&mut rt.pending);
                    rt.handed.push(HandedVoice {
                        request,
                        generation: rt.generation,
                        next_seq: rt.next_seq,
                        pending,
                        playing: rt.playing,
                        ordered_left: rt.ordered_left,
                        released: false,
                        state,
                        history,
                        random,
                        orphaned,
                    });
                }
                // Already finishing on its own (a released or `not a loop`
                // voice), or nothing to loop: it plays out.
                _ if !rt.released => out.push(LoopEmit::Release { request, at: ctx.now, fade_ms: 0.0 }),
                _ => {}
            }
            if let Some(old_sound) = old_sound {
                rt.overlaps.push(Voice { request, sound: old_sound, offset: None, track: rt.voice });
            }
            if orphaned {
                // The primary is `NONE` when the body is created: it is
                // linked to nothing (`0x4F2010`).
                rt.unlink_all();
            } else {
                // The `in` is linked right after the old primary and becomes
                // the primary (`0x4F2010`, then `0x4F3B30`): the list from it
                // runs through what followed the old primary and ends at the
                // old primary ([`TrackRuntime::linked`]).
                rt.linked.push(request);
            }
        } else {
            // No primary: the new sound is created alone (`0x4F2010`).
            rt.unlink_all();
        }
        rt.generation = rt.generation.next();
        rt.pending.clear();
        rt.playing = None;
        rt.released = false;
        rt.retry = false;
        if orphaned && std::mem::take(&mut rt.awaiting_range) {
            // The body is the new sound, not a retried `in`; a later start
            // refresh tries the `in` again (`0x4F3B30` creates it anew each
            // time), so its refusal by range marks it absent no longer.
            rt.broken.retain(|s| *s != LoopState::In);
        }
        rt.restart = None;
        rt.resume = false;
        rt.tail = Some(LoopState::In);
        rt.current = LoopState::In;
        let mut pieces = Vec::new();
        match drawn_in {
            Some((piece, sound)) => {
                rt.next_seq = 1;
                rt.pending.push_back(QueuedPiece { seq: 0, state: LoopState::In, sound, choice: piece.choice.note.clone(), piece: piece.clone() });
                pieces.push(piece);
            }
            None => rt.next_seq = 0,
        }
        let more = self.draw_ahead(t, true, ctx, out);
        pieces.extend(more);
        if pieces.is_empty() {
            // The body drew nothing either: no primary until a refresh
            // creates one (`retry` / `awaiting_range`, set by the draw).
            return;
        }
        self.start_main(t, pieces, ctx, out);
    }

    /// Halo 2: the voice of track `t` playing the track's `out`, if one
    /// does (`0x4F1BF0(loop, track +64, NONE, track)`: the first sound in
    /// the track's list, from the primary, whose definition is the `out`,
    /// any pitch range). The list runs from the primary to the sounds
    /// linked after it, newest first (`0x4F2010` links each new sound
    /// right after the primary, `+108`/`+112`): here the main voice, then
    /// the overlap voices from the newest.
    /// The `out` is matched by its definition as the lookup resolves the
    /// track's reference (the game compares definition indices, sound
    /// `+12`).
    fn playing_out(&self, t: usize, ctx: &LoopContext<'_>) -> Option<RequestId> {
        let reference = self.definition.tracks.get(t)?.out.as_deref()?;
        let resolved = ctx.sounds.sound(reference)?;
        let rt = self.tracks.get(t)?;
        let is_out = |sound: &SoundDefinition| sound.path == resolved.path;
        if let Some(request) = rt.request
            && rt.current == LoopState::Out
            && rt.sound.as_deref().is_some_and(is_out)
        {
            return Some(request);
        }
        rt.overlaps.iter().rev().find(|v| is_out(v.sound.as_ref())).map(|v| v.request)
    }

    /// Halo 2: fade track `t`'s playing `out` (`request`, from
    /// [`Self::playing_out`]) out over `ms`, the track's `fade in
    /// duration`: a start refresh replaying the `in` of a `fade in at
    /// start` track calls `0x432530(1, 1, +12, NONE, out)` (the sound to
    /// fade out is the fifth argument, as in the alternate crossfade
    /// `0x432530(1, 3, …, new, old)`); the fade's end at −64 dB deletes the
    /// sound (`0x4342C0`, reason 4). A main voice faded this way is the
    /// track's no more: it is released, and the track has nothing after
    /// its stop.
    fn fade_out_playing_out(&mut self, t: usize, request: RequestId, ms: f32, ctx: &LoopContext<'_>, out: &mut Vec<LoopEmit>) {
        fade_out(request, ms, ctx, out);
        if let Some(rt) = self.tracks.get_mut(t)
            && rt.request == Some(request)
        {
            rt.released = true;
            rt.tail = None;
        }
    }

    /// Halo 2: restart the fade-in of track `t`'s body voices (its main
    /// voice when it plays a body, and its handed-over voices still in the
    /// track's list: not an orphan, [`HandedVoice::orphaned`]) over the
    /// track's `fade in duration` (`0x4F3B30` → `0x432530(1, 1, +12, sound,
    /// NONE)` on each linked sound of kind 2). A muted track is left alone.
    /// A body fading out for another pitch range comes back too.
    fn restart_body_fade_in(&mut self, t: usize, at: TickTime, out: &mut Vec<LoopEmit>) {
        let Some(track) = self.definition.tracks.get(t) else { return };
        let fade_ms = track.fade_in_s.max(0.0) * 1000.0;
        let gain_db = self.track_db(t);
        if gain_db <= SILENT_DB {
            return;
        }
        let Some(rt) = self.tracks.get_mut(t) else { return };
        let mut voices: Vec<RequestId> = rt.handed.iter().filter(|h| !h.orphaned).map(|h| h.request).collect();
        if let Some(request) = rt.request
            && !rt.released
            && rt.current.is_body()
        {
            voices.insert(0, request);
        }
        for request in voices {
            if let Some((_, sound)) = rt.track_sound(request)
                && sound.retires_ms.is_some()
            {
                rt.set_retirement(request, None);
                out.push(LoopEmit::SetGain { request, gain_db: gain_db + sound.edited_db, ramp_ms: fade_ms + 1.0 });
            }
            out.push(LoopEmit::RestartHalo2BodyFade { request, at, fade_ms });
        }
    }

    /// Feedback on `request`, a looping voice of track `t` beside its
    /// primary: keep its queue in step and fed.
    fn handed_feedback(&mut self, t: usize, request: RequestId, feedback: &PlaybackFeedback, ctx: &mut LoopContext<'_>, out: &mut Vec<LoopEmit>) {
        let Some(TrackRuntime { handed, overlaps, .. }) = self.tracks.get_mut(t) else { return };
        let Some(voice) = handed.iter_mut().find(|h| h.request == request) else { return };
        match feedback {
            PlaybackFeedback::PieceStarted { generation, seq, .. } if *generation == voice.generation => {
                while voice.pending.front().is_some_and(|q| q.seq < *seq) {
                    voice.pending.pop_front();
                }
                if let Some(front) = voice.pending.front().filter(|q| q.seq == *seq) {
                    voice.playing = Some((*generation, *seq, front.piece.media));
                    if let Some(entry) = overlaps.iter_mut().find(|v| v.request == request) {
                        entry.sound = Arc::clone(&front.sound);
                        if let Some(sound) = entry.track.as_mut() {
                            sound.follow(front);
                        }
                    }
                }
            }
            PlaybackFeedback::PieceConsumed { generation, seq, .. } if *generation == voice.generation => {
                while voice.pending.front().is_some_and(|q| q.seq <= *seq) {
                    voice.pending.pop_front();
                }
            }
            PlaybackFeedback::Unplayed { generation, seqs, .. } if *generation == voice.generation => voice.pending.retain(|q| !seqs.contains(&q.seq)),
            PlaybackFeedback::Starved { .. } => {}
            _ => return,
        }
        self.feed_handed(t, request, ctx, out);
    }

    /// Queue the next pieces of `request`, a looping voice of track `t`
    /// beside its primary, as far ahead as a primary's (Halo 2 `0x4F4E00`, a
    /// non-primary track sound at its last
    /// chunk: the next permutation, chunk 0), drawn from the
    /// voice's own selection state ([`HandedVoice`]): `0x4E8520` on sound
    /// `+104`, written back to `+104` alone, so neither the definition's
    /// history nor the world's shared masks see it. It stays in its pitch
    /// range, at its random pitch.
    ///
    /// A loop that stopped keeps feeding it: a normal stop that does not
    /// fade touches the primary alone (`0x4F3B30` refresh state 2: the
    /// primary's queued state becomes `out` / `alt out` and its type 3;
    /// `0x4F1AD0`, the walk of the linked sounds, is not called), and the
    /// channel update's non-primary path tests no stop. The loop stays
    /// while it has sounds (`0x4F3B30` deletes it under state 2 only at a
    /// zero component count `+81`, and `0x457FB0` keeps refreshing the
    /// stopping record while the loop is not deleted). A voice a stop or a
    /// forced stop faded is no longer handed ([`Self::fade_linked_voices`],
    /// [`Self::cut_track`]) and is fed nothing.
    fn feed_handed(&mut self, t: usize, request: RequestId, ctx: &mut LoopContext<'_>, out: &mut Vec<LoopEmit>) {
        let Some(rt) = self.tracks.get(t) else { return };
        let Some(voice) = rt.handed.iter().find(|h| h.request == request && !h.released) else { return };
        let state = voice.state;
        // The last piece queued on it, else what it plays.
        let queued = voice.pending.back().filter(|q| q.state == state).map(|q| (q.piece.choice.pitch_range, random_pitch(&q.sound, &q.piece)));
        let Some((range, random_pitch)) = queued.or_else(|| rt.track_sound(request).map(|(_, sound)| (sound.range, sound.random_pitch))) else { return };
        let edited_sound_db = rt.track_sound(request).map_or(0.0, |(_, sound)| sound.edited_sound_db);
        let Some(path) = self.definition.tracks.get(t).and_then(|track| component(track, state)).cloned() else { return };
        // A definition that no longer reads ends the voice with its queue,
        // as a draw that finds no permutation does (`0x4F4E00`: `0x4E8520`
        // returned `NONE`, the sound's `+4 |= 0x40` and `0x42BA20`).
        let Some(sound) = ctx.sounds.sound(&path) else { return };
        let in_order = self.definition.flags.not_a_loop && state.is_body();
        let selection = SelectionRequest { game: ctx.game, pitch_cents: random_pitch, skip_modifier: 0.0, in_order, invert_skip: false, stage: DrawStage::LoopWrap, pitch_range: Some(range) };
        let LoopingSoundController { tracks, random: loop_random, .. } = self;
        let Some(h) = tracks.get_mut(t).and_then(|rt| rt.handed.iter_mut().find(|h| h.request == request)) else { return };
        let generation = h.generation;
        let playing = h.playing.filter(|(g, _, _)| *g == generation).map(|(_, seq, _)| seq);
        let mut pieces = Vec::new();
        while !queue_covered(&h.pending, playing, ctx.settings) {
            if in_order {
                let left = h.ordered_left.unwrap_or_else(|| sound.pitch_ranges.get(usize::from(range)).map_or(1, |r| r.playable().len()));
                if left == 0 {
                    h.released = true;
                    break;
                }
                h.ordered_left = Some(left - 1);
            }
            let random = match h.random.as_mut() {
                Some(random) => random,
                None => ctx.shared_random.as_deref_mut().unwrap_or(&mut *loop_random),
            };
            let Ok(chosen) = choose_permutation(&sound, &selection, &mut h.history, random, ctx.sounds.tables()) else { break };
            let mut piece = chosen.piece(h.next_seq, state.kind());
            piece.gain_db -= edited_sound_db;
            h.pending.push_back(QueuedPiece { seq: h.next_seq, state, sound: Arc::clone(&sound), choice: piece.choice.note.clone(), piece: piece.clone() });
            h.next_seq = h.next_seq.wrapping_add(1);
            pieces.push(piece);
        }
        if !pieces.is_empty() {
            out.push(LoopEmit::Queue { request, generation, mode: QueueMode::Append, pieces });
        }
        if h.released {
            out.push(LoopEmit::Release { request, at: ctx.now, fade_ms: 0.0 });
        }
    }

    /// The control gain the controller holds `request` at now (its
    /// edition mute or Reach layer, else what tag edits changed since it
    /// started; a voice fading out for an alternate or another pitch range is
    /// on its way to silence), or `None` when the request is not this loop's.
    /// What a voice faded by something outside the controller (the Halo
    /// 2 / Halo 3 inaudible fade) returns to.
    pub fn held_gain_db(&self, request: RequestId) -> Option<f32> {
        if !self.owns_own(request) {
            return self.peer.as_ref()?.held_gain_db(request);
        }
        for (t, rt) in self.tracks.iter().enumerate() {
            if rt.crossfade.as_ref().is_some_and(|c| c.outgoing.request == Some(request)) || rt.track_sound(request).is_some_and(|(_, sound)| sound.retires_ms.is_some()) {
                return Some(SILENT_DB);
            }
            if rt.request == Some(request) || rt.overlaps.iter().any(|v| v.request == request) {
                return Some(self.voice_db(t, request));
            }
        }
        Some(self.held_db())
    }

    /// Reach's per-tag cull of one track voice (reach-competition.md,
    /// `0x140272c61`: a loop at or beyond its tag's cutoff gets flag `0x10`,
    /// and the voice scan retires the component with reason 3 at once:
    /// `crate::sound::sound_world::SOURCE_LOSS_STOP`). The track forgets
    /// `request` (the caller cancels it) and stays the loop's, culled,
    /// until [`Self::restore_culled`]. Returns the track and the sound it
    /// was playing (what the world ranks it by while culled); `None` when
    /// `request` is not a track's main voice or the loop is stopped.
    pub fn cull_request(&mut self, request: RequestId) -> Option<(u16, Arc<SoundDefinition>)> {
        if self.stopped {
            return None;
        }
        let t = self.tracks.iter().position(|rt| rt.request == Some(request))?;
        let rt = self.tracks.get_mut(t)?;
        let sound = rt.sound.clone().or_else(|| rt.pending.front().map(|p| p.sound.clone()))?;
        if self.definition.game == GameId::HaloReach {
            rt.discard_reach_draws();
        }
        rt.request = None;
        rt.pending.clear();
        rt.tail = None;
        rt.released = false;
        rt.retry = false;
        rt.restart = None;
        rt.crossfade = None;
        rt.culled = true;
        rt.sound = Some(Arc::clone(&sound));
        // The cull takes the loop's other sounds too, at the next update.
        let handed: Vec<RequestId> = rt.handed.iter().filter(|h| !h.orphaned).map(|h| h.request).collect();
        for request in handed {
            rt.set_retirement(request, Some(i64::MIN));
        }
        Some((t as u16, sound))
    }

    /// The pitch and level the controller gives `request`, one of its
    /// tracks' looping sounds (or its Halo 2 peer's). The pitch takes the
    /// place of the one the loop's scale gives; the level is on top of every
    /// other. `None` leaves both to the scale: impulses and details, and a
    /// Halo CE voice before its first update.
    pub fn track_voice(&self, request: RequestId) -> Option<TrackVoice> {
        let Some((rt, sound, voice)) = self.tracks.iter().find_map(|rt| rt.track_sound(request).map(|(sound, voice)| (rt, sound, voice))) else {
            return self.peer.as_ref()?.track_voice(request);
        };
        if voice.kind == TrackSoundKind::Impulse {
            return None;
        }
        if self.halo1() {
            return voice.halo1_cents.map(|pitch_cents| TrackVoice { pitch_cents, gain_db: 0.0 });
        }
        let pitch = voice.random_pitch + scale_modifiers(sound, rt.pitch_scale).1;
        // The piece carries the random pitch.
        Some(TrackVoice { pitch_cents: played_pitch(sound, usize::from(voice.range), pitch) - voice.random_pitch, gain_db: voice.range_gain_db })
    }

    /// Whether `request` is a looping sound of a track beside its main
    /// voice: another pitch range, or a former main voice.
    pub fn is_linked_voice(&self, request: RequestId) -> bool {
        self.tracks.iter().any(|rt| rt.handed.iter().any(|h| h.request == request)) || self.peer.as_ref().is_some_and(|peer| peer.is_linked_voice(request))
    }

    /// The tracks culled by [`Self::cull_request`], each with the sound it
    /// last played: the loop still competes for its tag with these
    /// (reach-competition.md: "the loop remains eligible on the next
    /// refresh").
    pub fn culled_tracks(&self) -> Vec<(u16, Arc<SoundDefinition>)> {
        if self.stopped {
            return Vec::new();
        }
        self.tracks.iter().enumerate().filter(|(_, rt)| rt.culled).filter_map(|(t, rt)| Some((t as u16, rt.sound.clone()?))).collect()
    }

    /// Whether track `t`'s queued playback state names a sound (Ares
    /// `looping_sound_track_datum::get_queued_definition_index`, valid; the
    /// test `get_first_track_definition_index_from_looping_sound` makes
    /// before grouping a loop for the cull,
    /// [`crate::sound::sound_loops_halo3::first_track_sound`]). The queued
    /// state is where the refresh walk (`looping_sound_manager.cpp:756–780`)
    /// leaves the track: from the last piece queued (else the playing
    /// state), past absent components and the transitions that play as
    /// impulses, to the first state that plays or to a fixed point
    /// (`Self::successor`); a stop state is its own fixed point (the stop
    /// sets it, `:871–882`). A fixed point with no component (an `in` with
    /// no `loop`: the walk ends on `loop`) names no sound.
    pub fn queued_state_has_sound(&self, t: usize) -> bool {
        let Some(rt) = self.tracks.get(t) else { return false };
        let state = rt.pending.back().map_or(rt.current, |q| q.state);
        if matches!(state, LoopState::Out | LoopState::AltOut) {
            return self.has(t, state);
        }
        let alternate = self.track_alternate(t, rt.alternate);
        self.successor(t, state, alternate).0.is_some()
    }

    /// Bring culled track `t` back: a new voice with Reach's re-entry fade
    /// on its first piece (reach-competition.md: returning to A "brought 12
    /// back with a new voice and fade", −64 dB at 5,800 ms to 0 dB at 6,301
    /// ms, the 501 ms endpoint of a 500 ms fade, [`REACH_REENTRY_FADE_MS`]).
    /// The culled voice's sound was deleted, so the track has no primary
    /// sound and restarts as any such track does (`Self::resume_track`:
    /// the body, not `in`). The track's generator and history are kept.
    pub fn restore_culled(&mut self, t: u16, ctx: &mut LoopContext<'_>, out: &mut Vec<LoopEmit>) {
        let t = usize::from(t);
        if self.stopped || !self.tracks.get(t).is_some_and(|rt| rt.culled) {
            return;
        }
        self.resume_track(t, ctx, out);
    }

    /// The world's admission took `request`, a track's main voice, from
    /// this loop (displaced by a stronger sound): the voice is stopped (the
    /// caller cancels it) and its sound is gone, as the games delete a
    /// preempted sound and notify its tracker (H3 `0x1800AB4F0`,
    /// h3-capacity.md "Deferred notification"; Reach reason 12,
    /// reach-channels.md "Two mono slots"; the loop tracker's stop clears
    /// the track's primary sound: Ares `looping_sound_stop`
    /// `looping_sound_manager.cpp:1646`, Reach `0x14026ED50`). The track
    /// keeps its place and its logical state (generator, history, layer,
    /// alternate) and starts a new sound at the next update
    /// (`Self::resume_track`), which asks admission again (Reach: "the
    /// next refresh rebound sparks to its original loop owner"). A new
    /// sound refused a channel is lost the same way on Halo CE, Halo 2,
    /// Halo 3 and Reach ([`SoundRules::refused_loop_sound_is_lost`]: the
    /// games delete it), and held by the world without a session voice
    /// until a channel frees elsewhere (ODST).
    ///
    /// Halo 2, Halo 3 and ODST: when the track has another sound linked after its primary,
    /// that sound becomes the main voice instead and nothing restarts
    /// (`0x4F0F40`; Ares `looping_sound_stop`, `0x18037F1B0`;
    /// `promote_next_linked`): a looping voice
    /// loops on as the primary; an impulse or a released former primary
    /// plays out, and the track restarts only after its end. Reach: the
    /// next linked sound of the lost one's definition becomes the main
    /// voice the same way, else the track restarts (`0x14026ED50`,
    /// `Self::promote_same_definition`).
    ///
    /// Returns the track; `None` when `request` is not a track's main voice
    /// (an overlap, a detail) or the loop is stopping: those just end. A
    /// looping sound beside the primary leaves the track's list, and the
    /// next update starts its pitch range again where that range still
    /// plays.
    pub fn lose_voice(&mut self, request: RequestId) -> Option<u16> {
        if !self.owns_own(request) {
            return self.peer.as_mut()?.lose_voice(request);
        }
        for rt in &mut self.tracks {
            rt.handed.retain(|h| h.request != request);
            rt.linked.retain(|linked| *linked != request || rt.request == Some(request));
        }
        if self.stopped {
            return None;
        }
        let t = self.tracks.iter().position(|rt| rt.request == Some(request))?;
        // The deleted sound's definition as the game holds it (Reach sound
        // `+16`: the latest piece queued on it, [`TrackRuntime::queued_definition`]).
        let lost = self.tracks.get(t).and_then(TrackRuntime::queued_definition);
        if self.definition.game == GameId::HaloReach {
            self.tracks.get_mut(t)?.discard_reach_draws();
        }
        if self.promote_linked(t, lost.as_deref()) {
            return Some(t as u16);
        }
        let rt = self.tracks.get_mut(t)?;
        rt.request = None;
        rt.pending.clear();
        rt.tail = None;
        rt.released = false;
        rt.retry = false;
        rt.restart = None;
        rt.crossfade = None;
        rt.playing = None;
        rt.reach_chunk = None;
        rt.resume = true;
        rt.unlink_all();
        Some(t as u16)
    }

    /// The tracker's stop callback for track `t`, whose primary (playing
    /// `lost`) was deleted: Halo 2, Halo 3 and ODST promote the next linked sound
    /// ([`Self::promote_next_linked`]), Reach the next linked sound of the
    /// same definition ([`Self::promote_same_definition`]). Returns whether
    /// the track has a primary again; other titles keep no list here.
    fn promote_linked(&mut self, t: usize, lost: Option<&SoundDefinition>) -> bool {
        match self.definition.game {
            GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst => self.promote_next_linked(t),
            GameId::HaloReach => self.promote_same_definition(t, lost),
            GameId::HaloCe | GameId::Halo2Amp | GameId::Halo4 | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => false,
        }
    }

    /// Reach: track `t`'s primary, playing `lost`, was deleted (refused a
    /// channel, displaced, or ended). `reach_tag_test` `0x14026ED50` (the
    /// loop-track tracker's stop callback, read whole): the sound is
    /// unlinked from the track's circular list (sound `+160` next, `+164`
    /// prev; the loop's component count `+129` drops) and, when it was the
    /// track's primary (loop `+192 + 56·track + 4`), the list is walked from
    /// its next sound for the first whose definition (`+16`) is the deleted
    /// sound's; the walk asserts that any loop-track sound it passes
    /// (`+2 == 2`) is not playing or is fading out. That sound becomes the
    /// primary, `NONE` when none matches, and the refresh (`0x140273020`)
    /// creates the track's sound again only for a `NONE` primary.
    ///
    /// Which sounds are in the list: every track sound `0x140270D00` (read
    /// whole) creates is linked right after the primary (`new +160 =
    /// primary +160`, `new +164 = primary`, `primary +160 = new`), of any
    /// kind (`+2`): from `0x140273020` (read whole) the `in` as an impulse
    /// under `fade in at start` (kind 0) or as the track start (kind 1),
    /// the body through `0x140270510` (kind 2: `0x140270580` first reuses
    /// a sound of that definition already in the list, the crossfade's
    /// reversal), the transitions and the `out`s as impulses (kind 0) or a
    /// stop (kind 3), and the alternate crossfade's incoming body, after
    /// which the outgoing one (faded by `0x140270190`) is last
    /// ([`TrackRuntime::linked`]). So a same-definition sound behind the
    /// primary is a fading voice (the crossfade's outgoing body when both
    /// bodies are one definition) or an impulse of the primary's
    /// definition; it is promoted as it is, playing out, and the track
    /// restarts once it ends ([`TrackRuntime::play_out_as_primary`]). Or it
    /// is the definition's sound in another pitch range, which loops on as
    /// the primary ([`TrackRuntime::adopt`]).
    ///
    /// The definition compared is the deleted sound's `+16` **as of its
    /// latest queued piece**: `0x1400CEB90` (read whole) is the sound's
    /// queue (`+212` pitch range, `+213` permutation, `+214` chunk, `+16`
    /// definition, all written together), and its callers on a loop-track
    /// sound are its creation (`0x140270D00`), the next permutation of the
    /// same state (`0x140274610`, which passes the sound's own `+16`) and
    /// the state change (`0x140272D70`, read whole, from `0x140274610`:
    /// it passes the **next state's** definition, so `+16` follows a state
    /// change the moment it is queued, before it plays). The loop-track
    /// update queues ahead of the playing chunk whenever nothing is
    /// pending (`+4 & 0x40` clear) and the channel takes it (`0x1400D00E0`
    /// → `0x1400CCD30`, the chunk's data resident), so `+16` is the
    /// definition of the last piece queued on the sound, not of the one
    /// playing. The preview's queue stands for the channel's: the lost
    /// sound's definition is its track's last queued piece
    /// ([`TrackRuntime::queued_definition`]); a linked sound's is the one
    /// sound its voice plays (an impulse or a crossfade's outgoing body
    /// queue nothing after their piece).
    fn promote_same_definition(&mut self, t: usize, lost: Option<&SoundDefinition>) -> bool {
        let Some(lost) = lost else { return false };
        let Some(rt) = self.tracks.get_mut(t) else { return false };
        let overlaps = &rt.overlaps;
        rt.linked.retain(|r| overlaps.iter().any(|v| v.request == *r));
        let same = |r: &RequestId| rt.overlaps.iter().any(|v| v.request == *r && v.sound.path.eq_ignore_ascii_case(&lost.path));
        let Some(next) = rt.linked.iter().copied().find(same) else { return false };
        rt.make_primary(next);
        true
    }

    /// Halo 2, Halo 3 and ODST: track `t`'s primary was deleted (refused a channel, reason
    /// 7, or displaced; `0x4326E0` calls the tracker's stop callback): its
    /// next linked sound becomes the primary (Halo 3 as Halo 2: Ares
    /// `looping_sound_stop`, `0x18037F1B0`). `halo2_tag_test` `0x4F0F40`
    /// (read whole, disassembly): when the deleted sound's next (`+108`) is
    /// not itself, it is unlinked (`prev +108 = next`, `next +112 = prev`),
    /// the loop's component count `+81` drops, and the track's primary (at
    /// loop `+136`, `0x4F13E0`) is set to that next sound when it was the
    /// deleted one; `NONE` only when it was alone. The refresh
    /// (`0x4F3B30`) recreates a track only when its primary is `NONE`, so a
    /// track with another sound restarts nothing.
    ///
    /// Modelled when the next linked sound is a handed-over voice
    /// ([`HandedVoice`]: the former primary a start refresh handed over to
    /// an `in`, the case where an `in` refused a channel leaves the body
    /// looping): it becomes the main voice again, at its queue generation,
    /// and its later pieces are drawn from the track's selection state as a
    /// primary's are (`0x4F4E00` draws a primary's next permutation from
    /// track `+4` / `+8` and copies them into sound `+104` / `+100`), the
    /// track rewound to the game's state at the deleted primary's playing
    /// piece ([`Self::game_selection`]: the preview drew its queue ahead).
    ///
    /// When the next linked sound is not a handed voice (an impulse: the
    /// `in` of `fade in at start` or a transition, `0x4F2010` sound kind 0;
    /// or a released former primary playing out its `out` or its stop's
    /// fade), the game makes it the primary all the same, and it plays on
    /// as what it is: the channel walk `0x4342C0` (read whole) sends a
    /// sound of kind 0 to the impulse update `0x433BA0` and only kinds 1–4
    /// to the loop-track update `0x4F4E00` (`(kind − 1) > 3` →
    /// `0x433BA0`), whichever track slot points at it, and `0x4F4E00`
    /// (read whole) asserts `sound->type != _sound_impulse`; for kinds 1–3
    /// it takes state changes and next-permutation draws once the sound
    /// has started (`+4 & 0x200`, set with its first chunk) and marks
    /// any other kind finished (`+4 |= 0x40`, `0x42BA20`), so a former
    /// primary queued on its `out` (kind 4) or fading plays that out. The
    /// track then has a primary, and the refresh (`0x4F3B30`) creates
    /// nothing for it until that sound too is deleted (its end, `0x4326E0`
    /// reason 2 or 4) and `0x4F0F40` runs again: the next linked sound, or
    /// `NONE` and the track's body is created anew. Here that voice becomes
    /// the track's main voice as a released one (nothing is queued on it
    /// until a stop refresh, [`Self::finish_stop`]), and
    /// its `Ended` promotes again or restarts the track at the next update
    /// ([`TrackRuntime::resume_after_end`], the `Ended` arm of
    /// `track_feedback`). A stop refresh (state 2) that finds such a
    /// primary treats it as the primary it is (`0x4F3B30` reads only the
    /// track's primary pointer): it is faded, or the end follows what it
    /// plays, or the end plays as an impulse beside it ([`Self::finish_stop`]).
    fn promote_next_linked(&mut self, t: usize) -> bool {
        let rewound = self.game_selection(t);
        let Some(rt) = self.tracks.get_mut(t) else { return false };
        let overlaps = &rt.overlaps;
        rt.linked.retain(|r| overlaps.iter().any(|v| v.request == *r));
        let Some(&next) = rt.linked.first() else { return false };
        // The track's own selection state (`+4` / `+8`) is the game's at the
        // deleted primary's playing piece whichever sound follows: a sound
        // that is not the primary never writes it (`0x4F4E00`: `Code_3 ==
        // Code_2`, track `+0` is the sound, gates the track writes).
        if let Some((random, histories)) = rewound {
            rt.random = Some(random);
            rt.histories = histories;
        }
        rt.make_primary(next);
        true
    }

    /// Set the Reach layer mask: bit `n` turns layer `n` (1–4) on. Fed by
    /// the owner (Reach scripts' `sound_looping_activate_layer` /
    /// `sound_looping_deactivate_layer`); applied at the next update, each
    /// changed track ramping over its layer fade.
    pub fn set_layer_mask(&mut self, mask: u32) {
        self.layer_mask = mask;
    }

    /// Turn one Reach layer (1–4) on or off in the mask.
    pub fn set_layer_active(&mut self, layer: u16, active: bool) {
        let Some(bit) = 1u32.checked_shl(u32::from(layer)) else { return };
        if active {
            self.layer_mask |= bit;
        } else {
            self.layer_mask &= !bit;
        }
    }

    pub fn layer_mask(&self) -> u32 {
        self.layer_mask
    }

    /// Advance the marker counter (the unit the Reach marker gate counts
    /// in, `0x1405B97C0`; not milliseconds). Fed by the session's channel
    /// updates.
    pub fn set_marker_counter(&mut self, counter: i32) {
        self.marker_counter = counter;
        if let Some(peer) = self.peer.as_mut() {
            peer.set_marker_counter(counter);
        }
    }

    /// The marker counter now ([`Self::set_marker_counter`]).
    pub fn marker_counter(&self) -> i32 {
        self.marker_counter
    }

    /// A chunk carrying a marker (chunk flag bit 27 or 29) played on
    /// `track`'s voice at `counter`: stamp it (`0x1405B8DB7`, `0x1405B9299`,
    /// `0x1405BA458`). The counter itself moves with
    /// [`Self::set_marker_counter`].
    pub fn stamp_marker(&mut self, track: u16, counter: i32) {
        if let Some(rt) = self.tracks.get_mut(track as usize) {
            rt.marker_stamp = Some(counter);
        }
    }

    /// Whether `track`'s marker gate is open: a stamp whose signed age is
    /// below 2 (loop-scheduler.md: ages 0 and 1 pass, 2 through 4 fail; an
    /// absent backend, no stamp, fails).
    pub fn marker_gate_open(&self, track: u16) -> bool {
        self.tracks.get(track as usize).and_then(|rt| rt.marker_stamp).is_some_and(|stamp| self.marker_counter.wrapping_sub(stamp) < 2)
    }

    /// The sync group of `request` when it is one of the tracks a
    /// `synchronize tracks` loop started together (sync-pcm.md: a common
    /// output origin once every voice is ready); the world puts it in the
    /// start's [`crate::sound::sound_commands::VoiceParams::sync_group`].
    /// The group is the members' lowest request serial (unique in the
    /// world). `None` for any other request, and for a single member.
    pub fn sync_group(&self, request: RequestId) -> Option<u32> {
        if self.sync_members.len() < 2 || !self.sync_members.contains(&request) {
            return None;
        }
        self.sync_members.iter().map(|r| r.serial).min().map(|serial| serial as u32)
    }

    /// Whether track `t`'s layer is active under the mask: layer zero (no
    /// layer) always; 1–4 by their mask bit (loop-scheduler.md "Layer
    /// selection").
    fn layer_active(&self, t: usize) -> bool {
        match self.definition.tracks.get(t).and_then(|track| track.layer) {
            None | Some(0) => true,
            Some(layer) => 1u32.checked_shl(u32::from(layer)).is_some_and(|bit| self.layer_mask & bit != 0),
        }
    }

    /// The control gain track `t`'s voices are held at: silence when the
    /// edition mutes the loop or its layer is off, else unity.
    fn track_db(&self, t: usize) -> f32 {
        if self.muted || self.tracks.get(t).is_some_and(|rt| !rt.layer_on) { SILENT_DB } else { 0.0 }
    }

    /// [`Self::track_db`] for `request`, one of track `t`'s voices: silence
    /// where the track is silent, else what tag edits changed about its
    /// level since it started ([`TrackSound::edited_db`]).
    fn voice_db(&self, t: usize, request: RequestId) -> f32 {
        let held = self.track_db(t);
        if held <= SILENT_DB {
            return held;
        }
        held + self.tracks.get(t).and_then(|rt| rt.track_sound(request)).map_or(0.0, |(_, voice)| voice.edited_db)
    }

    /// Track `t`'s live voices, without those a crossfade is taking out
    /// (they keep ramping to silence).
    fn track_voices(&self, t: usize) -> Vec<RequestId> {
        let Some(rt) = self.tracks.get(t) else { return Vec::new() };
        let fading = rt.crossfade.as_ref().and_then(|c| c.outgoing.request);
        let retiring = |request: RequestId| rt.track_sound(request).is_some_and(|(_, sound)| sound.retires_ms.is_some());
        rt.request.into_iter().chain(rt.overlaps.iter().map(|v| v.request)).filter(|r| Some(*r) != fading && !retiring(*r)).collect()
    }

    /// Apply a changed layer mask (Reach, `0x140272D00`): a track whose
    /// layer turns on or off ramps its voices' control gain over its layer
    /// fade (`D + 1` ms, the games' fade endpoint), once per change; with
    /// `make layer wait for markers` and a closed gate the prior state
    /// stays.
    fn update_layers(&mut self, out: &mut Vec<LoopEmit>) {
        for t in 0..self.tracks.len() {
            let want = self.layer_active(t);
            if self.tracks.get(t).is_none_or(|rt| rt.layer_on == want) {
                continue;
            }
            let Some(track) = self.definition.tracks.get(t) else { continue };
            if track.flags.layer_wait_for_marker && !self.marker_gate_open(t as u16) {
                continue;
            }
            let fade_s = if want { track.layer_fade_in_s } else { track.layer_fade_out_s };
            let ramp_ms = fade_s.max(0.0) * 1000.0 + 1.0;
            if let Some(rt) = self.tracks.get_mut(t) {
                rt.layer_on = want;
            }
            for request in self.track_voices(t) {
                out.push(LoopEmit::SetGain { request, gain_db: self.voice_db(t, request), ramp_ms });
            }
        }
    }

    /// Whether the Halo 2 edition silences this loop's voices: `legacy
    /// only` in remastered mode, `remastered only` in legacy mode (the loop
    /// flags, `0x4F21E8`; an unrestricted loop is audible in both).
    fn edition_muted(&self, remastered: bool) -> bool {
        self.definition.game == GameId::Halo2 && if remastered { self.definition.flags.legacy_only } else { self.definition.flags.remastered_only }
    }

    /// The level a voice of this controller is held at: silence when the
    /// edition mutes it, else its own.
    fn held_db(&self) -> f32 {
        if self.muted { SILENT_DB } else { 0.0 }
    }

    /// Silence every voice this op started while the edition mutes the
    /// loop or (a track's voice) its Reach layer is off.
    fn mute_new_starts(&self, from: usize, out: &mut Vec<LoopEmit>) {
        let held: Vec<(RequestId, f32)> = out
            .get(from..)
            .unwrap_or_default()
            .iter()
            .filter_map(|e| match e {
                LoopEmit::Start { request, part, .. } => {
                    let gain_db = match part {
                        LoopPart::Track(t) | LoopPart::TrackOverlap(t) | LoopPart::TrackRange(t) | LoopPart::HaloCePitchChange { track: t, .. } => self.track_db(*t as usize),
                        LoopPart::Detail(_) => self.held_db(),
                    };
                    (gain_db <= SILENT_DB).then_some((*request, gain_db))
                }
                _ => None,
            })
            .collect();
        for (request, gain_db) in held {
            out.push(LoopEmit::SetGain { request, gain_db, ramp_ms: 0.0 });
        }
    }

    /// Apply the edition to this controller and its peer: a changed mute
    /// sets every live voice's gain at once (h2-frontend.md: the next
    /// refresh writes the levels; no fade, no cursor change), and in
    /// remastered mode a missing peer is created and started.
    fn apply_edition(&mut self, ctx: &mut LoopContext<'_>, out: &mut Vec<LoopEmit>) {
        if self.definition.game != GameId::Halo2 {
            return;
        }
        let remastered = ctx.settings.h2_remastered;
        let muted = self.edition_muted(remastered);
        if muted != self.muted {
            self.muted = muted;
            // A crossfade's outgoing voice keeps ramping to silence.
            for t in 0..self.tracks.len() {
                for request in self.track_voices(t) {
                    out.push(LoopEmit::SetGain { request, gain_db: self.voice_db(t, request), ramp_ms: 0.0 });
                }
            }
            let gain_db = self.held_db();
            for rt in &self.details {
                for v in &rt.voices {
                    out.push(LoopEmit::SetGain { request: v.request, gain_db, ramp_ms: 0.0 });
                }
            }
        }
        if remastered && !self.is_peer && self.peer.is_none() && self.started && !self.stopped {
            self.create_peer(ctx, out);
        }
        if let Some(peer) = self.peer.as_mut() {
            peer.apply_edition(ctx, out);
        }
    }

    /// Create and start the remastered peer (`0x455790`): the redirect's
    /// definition, its own generator; `None` when the redirect is absent
    /// or not prepared (an absent peer, not a failure).
    fn create_peer(&mut self, ctx: &mut LoopContext<'_>, out: &mut Vec<LoopEmit>) {
        let Some(redirect) = self.definition.remastered.clone() else { return };
        let Some(definition) = ctx.sounds.looping(&redirect) else {
            // The redirect was not prepared (its tag did not read): no peer
            // plays, and the edition's own side stays muted (audit g4:278).
            out.push(LoopEmit::Silent { part: LoopPart::Track(0), reason: SilenceReason::MissingTag, detail: format!("{}: remastered looping sound {redirect} is not in the plan; no remastered peer plays", self.definition.path) });
            return;
        };
        let mut peer = LoopingSoundController::new(definition, self.seed ^ 0x5045_4552);
        peer.is_peer = true;
        peer.muted = peer.edition_muted(ctx.settings.h2_remastered);
        let from = out.len();
        peer.start_own(ctx, out);
        peer.mute_new_starts(from, out);
        self.peer = Some(Box::new(peer));
    }

    /// This controller's live requests, without the peer's.
    fn own_live_requests(&self) -> Vec<(RequestId, Arc<SoundDefinition>, Option<[f32; 3]>)> {
        let mut out = Vec::new();
        for rt in &self.tracks {
            if let (Some(request), Some(sound)) = (rt.request, &rt.sound) {
                out.push((request, sound.clone(), None));
            }
            out.extend(rt.overlaps.iter().map(|v| (v.request, v.sound.clone(), v.offset)));
        }
        for rt in &self.details {
            out.extend(rt.voices.iter().map(|v| (v.request, v.sound.clone(), v.offset)));
        }
        out
    }

    fn owns_own(&self, request: RequestId) -> bool {
        self.tracks.iter().any(|rt| rt.request == Some(request) || rt.overlaps.iter().any(|v| v.request == request))
            || self.details.iter().any(|rt| rt.voices.iter().any(|v| v.request == request))
    }

    /// The tracks whose voices share one output origin: every live main
    /// request of a loop flagged `synchronize tracks`, in track order
    /// (sync-pcm.md, reach-timing.md: "give synchronized tracks a common
    /// output sample origin, and discharge canceled partners"). `None`
    /// when the loop does not synchronize or fewer than two tracks play.
    /// The tracks start in the same call at the same `at`; the mixer aligns
    /// their first samples and drops a cancelled partner from the group.
    pub fn synchronized_requests(&self) -> Option<Vec<RequestId>> {
        if !self.definition.flags.synchronize_tracks {
            return None;
        }
        let requests: Vec<RequestId> = self.tracks.iter().filter_map(|rt| rt.request).collect();
        (requests.len() > 1).then_some(requests)
    }

    fn halo1(&self) -> bool {
        self.definition.game == GameId::HaloCe
    }

    /// Whether `state`'s component is there to play: a reference that has
    /// not failed.
    fn has(&self, t: usize, state: LoopState) -> bool {
        let (Some(track), Some(rt)) = (self.definition.tracks.get(t), self.tracks.get(t)) else { return false };
        component(track, state).is_some() && !rt.broken.contains(&state)
    }

    /// Whether the track takes the loop's alternate: Ares
    /// `looping_sound_manager.cpp:705–713` ignores it on a track with no
    /// alternate component and neither alternate flag; Halo CE's alternate
    /// is its `alternate loop` (MCC `0x884620` substitutes it only when it
    /// exists).
    fn track_alternate(&self, t: usize, alternate: bool) -> bool {
        let Some(track) = self.definition.tracks.get(t) else { return false };
        if self.halo1() {
            return alternate && track.alt_loop.is_some();
        }
        alternate
            && (track.alt_trans_in.is_some() || track.alt_loop.is_some() || track.alt_out.is_some() || track.alt_trans_out.is_some() || track.flags.crossfade_alt_loop || track.flags.fade_out_at_alt_stop)
    }

    /// The states that play as separate impulses rather than in the queue
    /// (Ares `looping_sound_manager.cpp:750–755`): the transitions of a
    /// crossfading track.
    fn plays_as_impulse(&self, t: usize, state: LoopState) -> bool {
        let Some(track) = self.definition.tracks.get(t) else { return false };
        match state {
            LoopState::In => track.flags.fade_in_at_start,
            LoopState::Out | LoopState::AltOut => track.flags.fade_out_at_stop,
            LoopState::AltTransIn | LoopState::AltTransOut => track.flags.crossfade_alt_loop,
            LoopState::Loop | LoopState::AltLoop => false,
        }
    }

    /// The next queued state after `from` (Ares
    /// `looping_sound_manager.cpp:756–780`): follow the successor table past
    /// absent components, collecting the transitions that play as impulses,
    /// until a component plays or a fixed point ends the search. A body
    /// state at its fixed point stays (the next permutation); any other
    /// fixed point has no successor (stop samples never loop). Halo CE has
    /// no transitions: every state but a stop leads to the body, its
    /// alternate loop when in alternate (MCC `0x884620`).
    fn successor(&self, t: usize, from: LoopState, alternate: bool) -> (Option<LoopState>, Vec<LoopState>) {
        if self.halo1() {
            if matches!(from, LoopState::Out | LoopState::AltOut) {
                return (None, Vec::new());
            }
            let body = if alternate && self.has(t, LoopState::AltLoop) { LoopState::AltLoop } else { LoopState::Loop };
            return (self.has(t, body).then_some(body), Vec::new());
        }
        let mut transitions = Vec::new();
        let mut current = from;
        let mut next = current.next(alternate);
        for _ in 0..8 {
            if next == current {
                let stays = current.is_body() && self.has(t, current) && !self.plays_as_impulse(t, current);
                return (stays.then_some(current), transitions);
            }
            if self.has(t, next) {
                if !self.plays_as_impulse(t, next) {
                    return (Some(next), transitions);
                }
                transitions.push(next);
            }
            current = next;
            next = current.next(alternate);
        }
        (None, transitions)
    }

    /// Draw one piece of `path` for track `t`, or why it cannot play
    /// (reported once per component and then skipped as absent).
    fn draw(&mut self, t: usize, state: LoopState, seq: u32, ctx: &mut LoopContext<'_>, out: &mut Vec<LoopEmit>) -> Option<(Piece, Arc<SoundDefinition>)> {
        let path = self.definition.tracks.get(t).and_then(|track| component(track, state)).cloned()?;
        let in_order = self.definition.flags.not_a_loop && state.is_body();
        let result = match ctx.sounds.sound(&path) {
            None => Err((SilenceReason::MissingTag, format!("{} `{path}` did not read", state.label()))),
            // A new sound (the first piece of a voice) no listener is within
            // range of is not created, and draws nothing (Halo 2 `0x4F2010`
            // tests `0x433370` before its pitch and permutation draws;
            // [`LoopContext::track_sound_gate`]). The track tries again at
            // its next update.
            Some(sound) if seq == 0 && ctx.track_sound_gate.is_some_and(|gate| !gate(&sound)) => {
                if let Some(rt) = self.tracks.get_mut(t) {
                    if !rt.broken.contains(&state) {
                        rt.broken.push(state);
                    }
                    rt.retry = true;
                    rt.awaiting_range = true;
                }
                let key = (t as u16, format!("range:{}", path.to_ascii_lowercase()));
                if !self.reported.contains(&key) {
                    self.reported.push(key);
                    out.push(LoopEmit::Silent {
                        part: LoopPart::Track(t as u16),
                        reason: SilenceReason::GameLimit,
                        detail: format!("{} `{path}`: no listener within its maximum distance, so no sound is created; the track tries again each update", state.label()),
                    });
                }
                return None;
            }
            Some(sound) => {
                // A track's permutation is the selector's alone: the
                // sound-level skip belongs to impulses (Ares
                // `sound_definition_next_permutation_deterministic` takes no
                // modifier; classic.md §2). Halo CE keeps its added skip.
                let skip_modifier = if self.halo1() { skip_modifier(&sound, ctx.scale) } else { 0.0 };
                // Halo 2 draws differently at a track sound's start
                // (`0x4F2010`) and at later permutations (`0x4F4E00`); the
                // first piece of a voice is its start (research w9 g1:269).
                let rt = self.tracks.get(t);
                let previous = rt.filter(|rt| seq != 0 && (rt.request.is_some() || !rt.pending.is_empty())).and_then(TrackRuntime::last_piece);
                let stage = if previous.is_none() { DrawStage::LoopStart } else { DrawStage::LoopWrap };
                // A new sound picks its range at the pitch the track runs
                // at. A playing one keeps its range from permutation to
                // permutation, and at a change of component picks one of the
                // new definition's by its random pitch alone, its old range
                // index first (Halo CE tag_test `0x886E60`, Halo 2 tag_test
                // `0x4F38B0`, ODST tag_test `0x140572B30`, Reach Sapien
                // `0x140754B10`; Ares `sound_commit_looping_definition`).
                let live_pitch = match (previous, rt) {
                    (None, Some(rt)) if !self.halo1() => scale_modifiers(&sound, rt.pitch_scale).1,
                    (None, _) => scale_modifiers(&sound, ctx.scale).1,
                    _ => 0.0,
                };
                let pitch_range = previous.and_then(|(from, range, random)| if from == state { Some(range) } else { choose_pitch_range(&sound, random, Some(range)).map(|(range, _)| range as u16) });
                let selection = SelectionRequest {
                    game: ctx.game,
                    pitch_cents: previous.map_or(live_pitch, |(_, _, random)| random),
                    skip_modifier,
                    in_order,
                    invert_skip: false,
                    stage,
                    pitch_range,
                };
                match self.choose(t, &path, &sound, &selection, None, ctx) {
                    Ok(chosen) => {
                        let mut piece = chosen.piece(seq, state.kind());
                        // The voice gets the live modifier each update in
                        // VoiceSpatial. Store only base minus natural here.
                        piece.pitch_cents -= live_pitch;
                        // On a voice that plays on, what an edit changed about
                        // its sound's gain is in the control gain already.
                        if previous.is_some() {
                            piece.gain_db -= self.tracks.get(t).and_then(TrackRuntime::primary).map_or(0.0, |voice| voice.edited_sound_db);
                        }
                        Ok((piece, sound))
                    }
                    Err(reason) => Err((reason, format!("{} `{path}`: no permutation plays", state.label()))),
                }
            }
        };
        match result {
            Ok(drawn) => Some(drawn),
            Err((reason, detail)) => {
                if let Some(rt) = self.tracks.get_mut(t) {
                    if !rt.broken.contains(&state) {
                        rt.broken.push(state);
                    }
                    // Retried at the next update (reach-refresh.md).
                    rt.retry = true;
                }
                let key = (t as u16, path.to_ascii_lowercase());
                if !self.reported.contains(&key) {
                    self.reported.push(key);
                    out.push(LoopEmit::Silent { part: LoopPart::Track(t as u16), reason, detail });
                }
                None
            }
        }
    }

    /// Choose a permutation of `sound` for track `t`: from the track's own
    /// generator and history (Reach), else the loop's, with the played mask
    /// shared through the world's store where the title shares it. `frame`
    /// takes the generator's place ([`Self::update_pitch_ranges`]).
    fn choose(&mut self, t: usize, path: &str, sound: &SoundDefinition, selection: &SelectionRequest, frame: Option<&mut SoundRandom>, ctx: &mut LoopContext<'_>) -> Result<ChosenPermutation, SilenceReason> {
        let key = path.to_ascii_lowercase();
        let tables = ctx.sounds.tables();
        if let Some(rt) = self.tracks.get_mut(t)
            && let Some(random) = rt.random.as_mut()
        {
            let history = rt.histories.entry(key).or_default();
            return choose_permutation(sound, selection, history, frame.unwrap_or(random), tables);
        }
        let history = self.histories.entry(key).or_default();
        let random = match frame {
            Some(frame) => frame,
            None => ctx.shared_random.as_deref_mut().unwrap_or(&mut self.random),
        };
        match ctx.shared_histories.as_deref_mut() {
            Some(shared) if SoundRules::of(ctx.game).shared_random => shared.with_shared(path, history, |h| choose_permutation(sound, selection, h, random, tables)),
            _ => choose_permutation(sound, selection, history, random, tables),
        }
    }

    /// Draw pieces after the track's tail until its queue covers
    /// [`SoundSettings::queue_ahead_ms`] or nothing follows. Also starts
    /// any separate transition voices, unless the caller already did so
    /// while switching heads.
    ///
    /// Coverage is queued time, not a piece count (h2-starve.md: "refill
    /// from queued frame coverage rather than camera-frame cadence"; one
    /// recording ends in a 1,792-frame chunk, about 41 ms, so a nominal
    /// piece does not bound the refill time): the summed lengths of the
    /// queued pieces ([`queued_coverage_ms`]). While any queued piece's
    /// length is unknown (a bank piece whose tag gives no frame count or
    /// rate) the queue falls back to [`SoundSettings::queue_depth`] pieces.
    fn draw_ahead(&mut self, t: usize, start_transitions: bool, ctx: &mut LoopContext<'_>, out: &mut Vec<LoopEmit>) -> Vec<Piece> {
        let depth = ctx.settings.queue_depth.max(1);
        let reach = self.definition.game == GameId::HaloReach;
        let mut pieces = Vec::new();
        let mut transitions = Vec::new();
        // Each failed draw removes a component, so this ends; the bound
        // guards a malformed table walk (and a run of zero-length pieces)
        // all the same.
        for _ in 0..(depth + MAX_COVERAGE_PIECES + 16) {
            let Some(rt) = self.tracks.get(t) else { break };
            let playing = rt.playing.filter(|(generation, _, _)| *generation == rt.generation).map(|(_, seq, _)| seq);
            if queue_covered(&rt.pending, playing, ctx.settings) {
                break;
            }
            let Some(tail) = rt.tail else { break };
            // A primary that takes no change of state goes round what it
            // plays, whatever the track waits for.
            let (next, found) = if rt.primary_cannot_transition() && self.has(t, tail) {
                (Some(tail), Vec::new())
            } else {
                self.successor(t, tail, rt.alternate)
            };
            if start_transitions {
                if reach {
                    for state in found {
                        // A failed body draw can revisit this edge. Draw a
                        // transition only once, before checkpointing the body.
                        if !transitions.contains(&state) {
                            transitions.push(state);
                            self.start_overlap(t, state, ctx, out);
                        }
                    }
                } else {
                    transitions.extend(found);
                }
            }
            let Some(next) = next else {
                if let Some(rt) = self.tracks.get_mut(t) {
                    rt.tail = None;
                }
                break;
            };
            // A codec change at the transition: nothing more joins this
            // voice and no permutation is drawn now (the game picks only
            // on a match); the voice drains and the state starts as a new
            // sound ([`codec_mismatch`]).
            if self.codec_change_before(t, next, ctx) {
                if let Some(rt) = self.tracks.get_mut(t) {
                    rt.tail = None;
                    rt.restart = Some(CodecRestart { ended_ms: None, stop: None });
                }
                break;
            }
            // `not a loop`: the body's permutations once each, in order.
            let seq = self.tracks.get(t).map_or(0, |rt| rt.next_seq);
            if reach {
                self.note_drawn_selection(t, seq);
            }
            if self.definition.flags.not_a_loop && next.is_body() {
                let left = match self.tracks.get(t).and_then(|rt| rt.ordered_left) {
                    Some(n) => n,
                    None => self
                        .definition
                        .tracks
                        .get(t)
                        .and_then(|track| component(track, next))
                        .and_then(|p| ctx.sounds.sound(p))
                        .and_then(|s| s.pitch_ranges.first().map(|r| r.playable().len()))
                        .unwrap_or(1),
                };
                if left == 0 {
                    if let Some(rt) = self.tracks.get_mut(t) {
                        rt.tail = None;
                    }
                    break;
                }
                if let Some(rt) = self.tracks.get_mut(t) {
                    rt.ordered_left = Some(left - 1);
                }
            }
            if self.definition.game == GameId::Halo2 {
                self.note_drawn_selection(t, seq);
            }
            match self.draw(t, next, seq, ctx, out) {
                Some((piece, sound)) => {
                    if let Some(rt) = self.tracks.get_mut(t) {
                        rt.next_seq = rt.next_seq.wrapping_add(1);
                        rt.tail = Some(next);
                        rt.pending.push_back(QueuedPiece { seq, state: next, sound, choice: piece.choice.note.clone(), piece: piece.clone() });
                    }
                    pieces.push(piece);
                }
                // The component is now marked broken; search again from
                // the same tail.
                None => continue,
            }
        }
        if reach {
            if let Some(rt) = self.tracks.get_mut(t) {
                rt.commit_reach_queued();
            }
        } else {
            for state in transitions {
                self.start_overlap(t, state, ctx, out);
            }
        }
        pieces
    }

    /// Remember track `t`'s selection state before the queue draws
    /// piece `seq` ahead ([`DrawnSelection`]). Reach discards checkpoints
    /// when its chunk queue selects a permutation. For Halo 2 only a
    /// track with its own
    /// generator (a synchronized loop, track `+8`) is kept: a hand-over
    /// rewinds it ([`Self::hand_over_to_in`]); an unsynchronized track
    /// draws from the global seed, which other sounds advance too, so no
    /// rewind could restore it.
    fn note_drawn_selection(&mut self, t: usize, seq: u32) {
        let Some(rt) = self.tracks.get_mut(t) else { return };
        let Some(random) = rt.random else { return };
        let generation = rt.generation;
        // Pieces already playing, and earlier queues, are the game's past.
        if self.definition.game == GameId::Halo2 {
            let playing = rt.playing.filter(|(g, _, _)| *g == generation).map(|(_, s, _)| s);
            rt.drawn.retain(|d| d.generation == generation && playing.is_none_or(|p| d.seq > p));
        }
        // A retried draw of the same piece keeps the state before the first
        // attempt.
        if rt.drawn.iter().any(|d| d.seq == seq) {
            return;
        }
        if self.definition.game == GameId::Halo2 && rt.drawn.len() >= MAX_DRAWN_SELECTIONS {
            rt.drawn.pop_front();
        }
        let histories = rt.histories.clone();
        rt.drawn.push_back(DrawnSelection { generation, seq, random, histories, ordered_left: rt.ordered_left });
    }

    /// Halo 2: track `t`'s own selection state (generator and histories) as
    /// the game holds it now: the state after the draw of the piece the
    /// main voice plays (`0x4F4E00` draws a primary's next permutation at
    /// its last chunk), which is the state before the first piece the
    /// preview queued after it ([`DrawnSelection`]); with nothing queued
    /// after it, the track's state as it stands. A voice with no piece
    /// reported playing yet plays its first. `None` for a track without
    /// its own generator.
    fn game_selection(&self, t: usize) -> Option<(SoundRandom, HashMap<String, PermutationHistory>)> {
        let rt = self.tracks.get(t)?;
        let random = rt.random?;
        let generation = rt.generation;
        let playing = rt.playing.filter(|(g, _, _)| *g == generation).map(|(_, s, _)| s).or_else(|| rt.pending.front().map(|p| p.seq));
        let first_after = rt.drawn.iter().filter(|d| d.generation == generation && playing.is_some_and(|p| d.seq > p)).min_by_key(|d| d.seq);
        Some(match first_after {
            Some(d) => (d.random, d.histories.clone()),
            None => (random, rt.histories.clone()),
        })
    }

    /// Whether `next`'s definition cannot follow on track `t`'s main voice
    /// ([`codec_mismatch`]): compared with the last piece queued on it, else
    /// with what the live voice plays. A track with no voice yet (a start,
    /// a crossfade's incoming body) has nothing to compare with.
    fn codec_change_before(&self, t: usize, next: LoopState, ctx: &LoopContext<'_>) -> bool {
        let Some(rt) = self.tracks.get(t) else { return false };
        let current = match rt.pending.back() {
            Some(q) => Some(Arc::clone(&q.sound)),
            None if rt.request.is_some() => rt.sound.clone(),
            None => None,
        };
        let Some(current) = current else { return false };
        let Some(path) = self.definition.tracks.get(t).and_then(|track| component(track, next)) else { return false };
        let Some(sound) = ctx.sounds.sound(path) else { return false };
        codec_mismatch(ctx.game, &current, &sound)
    }

    /// The codec change's second half (research w9 g3:78: "the next state
    /// begins only when the looping-sound manager starts a new sound for the
    /// track": a new channel and source, a new permutation pick, chunk 0;
    /// no overlap with the drained voice). The drained sound's end clears
    /// the track's primary sound (Ares `looping_sound_stop`; Reach
    /// `0x14026ED50`), and the next refresh restarts the track as any track
    /// without one ([`Self::resume_track`], read in Ares
    /// `looping_sound_manager.cpp:720–812` for H3 and in Reach
    /// `0x140273020`): from `in` / `alt trans in` on the track's alternate
    /// as it is then, landing on the body, fading in over 500 ms. ODST
    /// shares the H3 code (`atlas_tag_test`, traced 2026-12-18): its channel
    /// update `0x140573F30` sets the finished-streaming bit (sound `+4 |=
    /// 0x40`) and signals the channel complete (`0x140334020`) when the
    /// queued definition is `NONE` or the hardware formats differ
    /// (`0x140338390`), as Ares `:1440–1443`; its `looping_sound_stop`
    /// `0x14056FC20` hands the track's primary (track `+148`) to the next
    /// linked track sound, else `NONE`, as Ares; and its refresh
    /// `0x140572E30` puts a track with no primary back to `in` (`alt trans
    /// in` when alternate: states `+12 = +13 = 0` or `3`) and, on a
    /// continuing refresh, creates the body with a 0.5 s fade in
    /// (`0x14033C610(1, 2, 0.5, …)`), as Ares `:705–812`. A stop recorded
    /// during the drain plays alone instead.
    fn restart_after_codec_change(&mut self, t: usize, restart: CodecRestart, ctx: &mut LoopContext<'_>, out: &mut Vec<LoopEmit>) {
        let Some(rt) = self.tracks.get_mut(t) else { return };
        rt.restart = None;
        rt.generation = rt.generation.next();
        rt.pending.clear();
        rt.next_seq = 0;
        rt.released = false;
        if let Some(stop_state) = restart.stop {
            // The stop plays alone, as on a track with no live voice.
            rt.tail = None;
            let Some((piece, sound)) = self.draw(t, stop_state, 0, ctx, out) else { return };
            if let Some(rt) = self.tracks.get_mut(t) {
                rt.next_seq = 1;
                rt.pending.push_back(QueuedPiece { seq: 0, state: stop_state, sound, choice: piece.choice.note.clone(), piece: piece.clone() });
            }
            // `start_main` releases it: the loop is stopped and nothing
            // follows a stop state.
            self.start_main(t, vec![piece], ctx, out);
            if let Some(rt) = self.tracks.get_mut(t) {
                rt.current = stop_state;
            }
            return;
        }
        // The drained sound is gone: the track restarts as any track
        // without a primary sound does (`resume_track`).
        self.resume_track(t, ctx, out);
    }

    /// Play `state`'s component beside track `t`'s main voice, as a
    /// one-piece request (a transition of a crossfading track, `in` under
    /// `fade in at start`, `out` under `fade out at stop`).
    fn start_overlap(&mut self, t: usize, state: LoopState, ctx: &mut LoopContext<'_>, out: &mut Vec<LoopEmit>) {
        let Some((piece, sound)) = self.draw(t, state, 0, ctx, out) else { return };
        let request = ctx.requests.allocate();
        let gain_db = self.definition.tracks.get(t).map_or(0.0, |track| track.gain_db);
        let impulse = TrackSound::new(&sound, &piece, TrackSoundKind::Impulse);
        out.push(LoopEmit::Start {
            request,
            part: LoopPart::TrackOverlap(t as u16),
            sound: sound.clone(),
            at: ctx.now,
            generation: QueueGeneration::default(),
            pieces: vec![piece],
            persistent: false,
            offset: None,
            gain_db,
            promotion_rule: -1,
        });
        // Its kind may claim a successor (`in`, a transition): release it so
        // the session ends it after its one piece instead of reporting it
        // starved.
        out.push(LoopEmit::Release { request, at: ctx.now, fade_ms: 0.0 });
        if let Some(rt) = self.tracks.get_mut(t) {
            rt.overlaps.push(Voice { request, sound, offset: None, track: Some(impulse) });
            // Linked right after the primary (`0x4F2010`); alone when the
            // track has none ([`TrackRuntime::linked`]).
            if rt.request.is_some() {
                rt.linked.insert(0, request);
            }
        }
    }

    /// Start track `t`'s main request with `pieces` (already in `pending`).
    fn start_main(&mut self, t: usize, pieces: Vec<Piece>, ctx: &mut LoopContext<'_>, out: &mut Vec<LoopEmit>) {
        let Some(sound) = self.tracks.get(t).and_then(|rt| rt.pending.front()).map(|p| p.sound.clone()) else { return };
        let request = ctx.requests.allocate();
        let gain_db = self.definition.tracks.get(t).map_or(0.0, |track| track.gain_db);
        let Some(rt) = self.tracks.get_mut(t) else { return };
        rt.request = Some(request);
        if self.definition.game == GameId::HaloReach {
            rt.playing = None;
            rt.reach_chunk = None;
        }
        rt.released = false;
        rt.sound = Some(sound.clone());
        if let Some(front) = rt.pending.front() {
            rt.current = front.state;
            rt.last_choice = Some(front.choice.clone());
            rt.voice = Some(TrackSound::new(&front.sound, &front.piece, if front.state.is_body() { TrackSoundKind::Loop } else { TrackSoundKind::Start }));
            if self.definition.game == GameId::HaloReach {
                // Native creation selects the initial permutation even
                // when admission later refuses its channel.
                rt.drawn.retain(|d| d.generation == rt.generation && d.seq > front.seq);
            }
        }
        out.push(LoopEmit::Start { request, part: LoopPart::Track(t as u16), sound, at: ctx.now, generation: rt.generation, pieces, persistent: true, offset: None, gain_db, promotion_rule: -1 });
        self.release_if_done(t, ctx, out);
    }

    /// Once nothing follows a track's queue, release its main request so it
    /// ends when the queue drains (a track with only an `in`, a finished
    /// `not a loop`; loop-scheduler.md "Empty is not one case").
    ///
    /// A running track with an `out` or `alt out` is not released: its voice
    /// waits (reported `Starved`) so a later stop can still queue the stop
    /// after it, as Ares queues the stop state behind a live primary
    /// (`looping_sound_manager.cpp:880–887`).
    fn release_if_done(&mut self, t: usize, ctx: &LoopContext<'_>, out: &mut Vec<LoopEmit>) {
        // A codec change ends the voice whatever stop the track has: the
        // stop, if one comes, plays on the new sound.
        let restarting = self.tracks.get(t).is_some_and(|rt| rt.restart.is_some());
        if !restarting && !self.stopped && (self.has(t, LoopState::Out) || self.has(t, LoopState::AltOut)) {
            return;
        }
        let Some(rt) = self.tracks.get_mut(t) else { return };
        if rt.tail.is_none()
            && !rt.released
            && let Some(request) = rt.request
        {
            rt.released = true;
            out.push(LoopEmit::Release { request, at: ctx.now, fade_ms: 0.0 });
        }
    }

    /// Supersede what track `t` queued: a new generation, nothing pending.
    fn supersede(&mut self, t: usize) {
        if let Some(rt) = self.tracks.get_mut(t) {
            if self.definition.game == GameId::HaloReach {
                rt.discard_reach_draws();
            }
            rt.generation = rt.generation.next();
            rt.pending.clear();
        }
    }

    /// Start the loop: each detail's first timer, then each track's first
    /// pieces (Ares `looping_sound_new` draws the detail periods before the
    /// first track refresh, `looping_sound_manager.cpp:1727–1741`). Halo 2
    /// in remastered mode also starts the remastered peer.
    pub fn start(&mut self, ctx: &mut LoopContext<'_>, out: &mut Vec<LoopEmit>) {
        if self.started {
            return;
        }
        self.muted = self.edition_muted(ctx.settings.h2_remastered);
        let from = out.len();
        self.start_own(ctx, out);
        self.mute_new_starts(from, out);
        if self.definition.game == GameId::Halo2 && ctx.settings.h2_remastered && !self.is_peer && !self.unsupported {
            self.create_peer(ctx, out);
        }
    }

    fn start_own(&mut self, ctx: &mut LoopContext<'_>, out: &mut Vec<LoopEmit>) {
        if self.started {
            return;
        }
        self.started = true;
        if self.definition.wwise {
            self.unsupported = true;
            out.push(LoopEmit::Silent {
                part: LoopPart::Track(0),
                reason: SilenceReason::UnsupportedVersion,
                detail: format!("{}: a Wwise loop; the classic controller does not play it", self.definition.path),
            });
            return;
        }
        let render = render_ms(ctx);
        for d in 0..self.details.len() {
            let Some(detail) = self.definition.details.get(d).cloned() else { continue };
            // Halo CE has no `start immediately`; its initial period is
            // scaled by the loop's scale between the two `detail sound
            // period` multipliers (MCC `0x884620`:
            // `int((r·(hi−lo)+lo) · ((one−zero)·scale+zero) · 1000 + now)`).
            let period = if detail.flags.start_immediately_with_loop {
                0.0
            } else {
                let bounds = self.period_bounds(&detail, ctx);
                let p = ctx.shared_random.as_deref_mut().unwrap_or(&mut self.random).range(bounds.0, bounds.1);
                match detail.period_scale {
                    Some((zero, one)) => p * ((one - zero) * ctx.scale + zero),
                    None => p,
                }
            };
            if let Some(rt) = self.details.get_mut(d) {
                rt.deadline_ms = Some((period * 1000.0 + render as f32) as i64);
            }
        }
        // Each track's layer as the mask stands at creation.
        for t in 0..self.tracks.len() {
            let on = self.layer_active(t);
            if let Some(rt) = self.tracks.get_mut(t) {
                rt.layer_on = on;
                // A new loop's pitch is its source's at once.
                rt.pitch_scale = ctx.scale;
            }
        }
        let entry_fade = self.entry_fade_ms.take();
        let continuing = std::mem::take(&mut self.continue_start);
        for t in 0..self.tracks.len() {
            if continuing && self.halo1() {
                // Halo CE: a loop created by the loop command starts each
                // track's `loop` with a 2.0 s fade-in (MCC `0x884620`,
                // refresh state nonzero: `0x885EB0(0, 2.0, sound, −1)`).
                self.resume_track_with(t, HALO1_LOOP_COMMAND_FADE_IN_MS, ctx, out);
            } else if continuing {
                self.resume_track(t, ctx, out);
            } else {
                self.start_track_with(t, entry_fade, ctx, out);
            }
        }
        if self.definition.flags.synchronize_tracks {
            self.sync_members = self.tracks.iter().filter_map(|rt| rt.request).collect();
        }
        // The game updates the loop in the frame that creates it: every
        // overlapping range starts with the first.
        let seconds = self.advance_pitch_time(ctx);
        self.update_pitch(seconds, ctx, out);
    }


    /// [`Self::start_track`], the first piece of the main voice fading in
    /// over `fade_ms` when given (a Reach re-entry). A track that ends up
    /// with no voice because a component failed is retried.
    fn start_track_with(&mut self, t: usize, fade_ms: Option<f32>, ctx: &mut LoopContext<'_>, out: &mut Vec<LoopEmit>) {
        let Some(track) = self.definition.tracks.get(t).cloned() else { return };
        let components = [&track.r#in, &track.r#loop, &track.out, &track.alt_loop, &track.alt_out, &track.alt_trans_in, &track.alt_trans_out];
        if components.iter().all(|c| c.is_none()) {
            out.push(LoopEmit::Silent { part: LoopPart::Track(t as u16), reason: SilenceReason::MissingTag, detail: format!("track {t} `{}` names no sound", track.name) });
            return;
        }
        let alternate = self.track_alternate(t, ctx.alternate);
        let initial = if alternate && !self.halo1() { LoopState::AltTransIn } else { LoopState::In };
        if let Some(rt) = self.tracks.get_mut(t) {
            rt.alternate = alternate;
            rt.tail = Some(initial);
            rt.current = initial;
        }
        let mut pieces = Vec::new();
        if self.has(t, LoopState::In) {
            if track.flags.fade_in_at_start {
                // The body fades in while `in` plays on its own voice.
                self.start_overlap(t, LoopState::In, ctx, out);
            } else if let Some((piece, sound)) = self.draw(t, LoopState::In, 0, ctx, out)
                && let Some(rt) = self.tracks.get_mut(t)
            {
                rt.next_seq = 1;
                rt.pending.push_back(QueuedPiece { seq: 0, state: LoopState::In, sound, choice: piece.choice.note.clone(), piece: piece.clone() });
                pieces.push(piece);
            }
            if let Some(rt) = self.tracks.get_mut(t) {
                rt.tail = Some(LoopState::In);
                rt.current = LoopState::In;
            }
        }
        let more = self.draw_ahead(t, true, ctx, out);
        let first_body = pieces.len();
        pieces.extend(more);
        if track.flags.fade_in_at_start
            && let Some(first) = pieces.get_mut(first_body)
        {
            first.fade_in_ms = track.fade_in_s.max(0.0) * 1000.0;
        }
        if let Some(fade) = fade_ms
            && let Some(first) = pieces.first_mut()
        {
            first.fade_in_ms = fade;
        }
        if pieces.is_empty() {
            return;
        }
        self.start_main(t, pieces, ctx, out);
    }

    /// Start a new sound on track `t`, which has none (Ares
    /// `looping_sound_manager.cpp:720–812`, H3; Reach `0x140273020`, the
    /// track handle cleared by the tracker stop `0x14026ED50`): a refresh
    /// that finds the track without a primary sound resets its current and
    /// queued state to `in`, or `alt trans in` when the track is in its
    /// alternate, and walks the successors from there as any refresh does.
    /// `in` itself plays only on the loop's first refresh, so the walk
    /// lands on the body (`loop` or `alt loop`), playing the transitions it
    /// passes as impulses; the body is a new sound (a new permutation from
    /// chunk 0) fading in over [`LOOP_COMPONENT_FADE_BACK_IN_MS`]. Used for
    /// the second half of a codec change, a voice lost to admission
    /// ([`Self::lose_voice`]) and a culled voice brought back
    /// ([`Self::restore_culled`]). The track's generator, history and
    /// `not a loop` count are kept.
    ///
    /// Halo CE fades the new body in over 2.0 s
    /// ([`HALO1_LOOP_COMMAND_FADE_IN_MS`]): a track whose sound was deleted
    /// (`0x886030` clears the loop's track slot `+208`) is found without
    /// one by the next refresh, which for a running loop is refresh state 1
    /// (`0x87B0C0`: an active, walked record with `+2 == 0`); `0x884620`
    /// then creates the track's `loop` (or `alternate loop`) sound and
    /// fades it in with `0x885EB0(0, 2.0, sound, NONE)` (`0x885069`), the
    /// `start` belonging to refresh state 0 alone.
    fn resume_track(&mut self, t: usize, ctx: &mut LoopContext<'_>, out: &mut Vec<LoopEmit>) {
        let fade_ms = match self.definition.game {
            GameId::HaloReach => REACH_REENTRY_FADE_MS,
            GameId::HaloCe => HALO1_LOOP_COMMAND_FADE_IN_MS,
            GameId::Halo2 | GameId::Halo2Amp | GameId::Halo3 | GameId::Halo3Odst | GameId::Halo4 | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => LOOP_COMPONENT_FADE_BACK_IN_MS,
        };
        self.resume_track_with(t, fade_ms, ctx, out);
    }

    /// [`Self::resume_track`] with the body's fade-in `fade_ms` given (Halo
    /// CE's loop command, [`HALO1_LOOP_COMMAND_FADE_IN_MS`]).
    fn resume_track_with(&mut self, t: usize, fade_ms: f32, ctx: &mut LoopContext<'_>, out: &mut Vec<LoopEmit>) {
        let alternate = self.track_alternate(t, ctx.alternate);
        let initial = if alternate && !self.halo1() { LoopState::AltTransIn } else { LoopState::In };
        let Some(rt) = self.tracks.get_mut(t) else { return };
        rt.resume = false;
        rt.culled = false;
        rt.restart = None;
        rt.retry = false;
        rt.crossfade = None;
        rt.playing = None;
        rt.generation = rt.generation.next();
        rt.pending.clear();
        rt.next_seq = 0;
        rt.released = false;
        rt.alternate = alternate;
        rt.tail = Some(initial);
        rt.current = initial;
        // The track has no primary: its new sound is created alone
        // (`halo2_tag_test` `0x4F2010` links nothing when the primary is
        // `NONE`; [`TrackRuntime::linked`]).
        rt.unlink_all();
        let mut pieces = self.draw_ahead(t, true, ctx, out);
        if let Some(first) = pieces.first_mut() {
            first.fade_in_ms = fade_ms;
        }
        if !pieces.is_empty() {
            self.start_main(t, pieces, ctx, out);
        }
    }

    /// Take an edited definition over while the loop runs: `definition` is
    /// the loop's from here on, and `ctx.sounds` gives the sounds as they are
    /// now, edited or not. A change of either is a reason to call. Per track:
    ///
    /// - What plays and what is queued are still the same recordings
    ///   (`same_recordings`): nothing stops and nothing is drawn again, the
    ///   voices keep their generators and histories, and a changed gain moves
    ///   their control gain ([`LoopEmit::SetGain`]). The rest of the edit is
    ///   read where the track next needs it.
    /// - Another recording, another sound in that place, or a body where the
    ///   track had none: its voices are cut and it starts as with the loop.
    ///
    /// A track of a stopping loop plays its end out as it began it. A detail
    /// that plays does too, and its next time stays, unless its new period
    /// does not reach that far.
    ///
    /// A voice's pieces keep the gain its [`LoopEmit::Start`] named, those
    /// queued on it later too: the control gain is on top of that one.
    ///
    /// `false`, with nothing changed, when the edit makes another loop of it
    /// (`same_loop`, the Halo 2 peer's included): the caller replaces the
    /// loop.
    pub fn take_edit(&mut self, definition: Arc<LoopingSoundDefinition>, ctx: &mut LoopContext<'_>, out: &mut Vec<LoopEmit>) -> bool {
        if !same_loop(&self.definition, &definition) {
            return false;
        }
        let peer_definition = match &self.peer {
            None => None,
            Some(peer) => match definition.remastered.as_deref().and_then(|path| ctx.sounds.looping(path)) {
                Some(edited) if same_loop(&peer.definition, &edited) => Some(edited),
                _ => return false,
            },
        };
        self.take_own_edit(definition, ctx, out);
        if let (Some(peer), Some(edited)) = (self.peer.as_mut(), peer_definition) {
            peer.take_own_edit(edited, ctx, out);
        }
        true
    }

    /// [`Self::take_edit`] for this controller alone, its peer aside.
    fn take_own_edit(&mut self, definition: Arc<LoopingSoundDefinition>, ctx: &mut LoopContext<'_>, out: &mut Vec<LoopEmit>) {
        let before = std::mem::replace(&mut self.definition, definition);
        if !self.started || self.unsupported || self.stopped {
            return;
        }
        let from = out.len();
        // What could not play is told again if it still cannot.
        self.reported.clear();
        for t in 0..self.tracks.len() {
            let (Some(old), Some(new)) = (before.tracks.get(t), self.definition.tracks.get(t)) else { continue };
            let track_db = new.gain_db - old.gain_db;
            let Some(rt) = self.tracks.get_mut(t) else { continue };
            // A track that starts by itself at its next update needs no help.
            let starts_anyway = rt.culled || rt.resume || rt.retry || rt.restart.is_some();
            let gained_a_body = old.r#loop.is_none() && new.r#loop.is_some() && !starts_anyway;
            if gained_a_body || rt.plays_other_recordings(new, ctx.sounds) {
                self.replace_track(t, ctx, out);
                continue;
            }
            let EditedVoices { moved, queue } = rt.take_sounds(track_db, ctx.sounds);
            let request = rt.request;
            let generation = rt.generation;
            if self.track_db(t) > SILENT_DB {
                for request in self.track_voices(t) {
                    if moved.contains(&request) {
                        let gain_db = self.voice_db(t, request);
                        out.push(LoopEmit::SetGain { request, gain_db, ramp_ms: 0.0 });
                    }
                }
            }
            if let (Some(request), Some(pieces)) = (request, queue) {
                out.push(LoopEmit::Queue { request, generation, mode: QueueMode::AfterCurrent, pieces });
            }
        }
        let render = render_ms(ctx);
        for d in 0..self.details.len() {
            let Some(detail) = self.definition.details.get(d) else { continue };
            if before.details.get(d) == Some(detail) {
                continue;
            }
            let bounds = self.period_bounds(detail, ctx);
            let latest = render + (bounds.0.max(bounds.1).max(0.0) * 1000.0) as i64;
            if let Some(rt) = self.details.get_mut(d) {
                rt.deadline_ms = rt.deadline_ms.map(|at| at.min(latest));
                rt.silenced = false;
            }
        }
        self.mute_new_starts(from, out);
    }

    /// Cut every voice of track `t` and start it as with the loop: an edit
    /// gave it other recordings, so its queue and its histories name nothing
    /// any more. Its generator goes on, and its layer stays as it is. The cut
    /// voices are the loop's until their `Ended`.
    fn replace_track(&mut self, t: usize, ctx: &mut LoopContext<'_>, out: &mut Vec<LoopEmit>) {
        let render = render_ms(ctx);
        let Some(rt) = self.tracks.get_mut(t) else { return };
        let before = std::mem::replace(rt, TrackRuntime::new());
        rt.generation = before.generation.next();
        rt.random = before.random;
        rt.pitch_scale = before.pitch_scale;
        rt.layer_on = before.layer_on;
        rt.marker_stamp = before.marker_stamp;
        rt.overlaps = before.overlaps;
        if let (Some(request), Some(sound)) = (before.request, before.sound) {
            rt.overlaps.push(Voice { request, sound, offset: None, track: before.voice });
        }
        for voice in &mut rt.overlaps {
            out.push(LoopEmit::Cancel { request: voice.request, fade_ms: 0.0 });
            if let Some(sound) = voice.track.as_mut() {
                sound.retires_ms = Some(render);
            }
        }
        self.start_track_with(t, None, ctx, out);
    }

    /// Advance to `ctx.now`: crossfades that ended, failed tracks to
    /// retry, scale and alternate changes, details due; then the Halo 2
    /// edition and the peer.
    pub fn update(&mut self, ctx: &mut LoopContext<'_>, out: &mut Vec<LoopEmit>) {
        if !self.started || self.unsupported {
            return;
        }
        let from = out.len();
        self.update_own(ctx, out);
        self.mute_new_starts(from, out);
        self.apply_edition(ctx, out);
        if let Some(peer) = self.peer.as_mut() {
            peer.update(ctx, out);
        }
    }

    fn update_own(&mut self, ctx: &mut LoopContext<'_>, out: &mut Vec<LoopEmit>) {
        let render = render_ms(ctx);
        let seconds = self.advance_pitch_time(ctx);
        if self.halo1() {
            self.slew_halo1_pitch(seconds, ctx.scale);
        }
        self.retire_faded(ctx, out);
        // A crossfade's outgoing voice retires at its endpoint (stopped
        // loops too: their stop already faded it).
        for t in 0..self.tracks.len() {
            let ended = self.tracks.get(t).and_then(|rt| rt.crossfade.as_ref()).is_some_and(|c| render >= c.ends_ms);
            if ended
                && let Some(rt) = self.tracks.get_mut(t)
                && let Some(crossfade) = rt.crossfade.take()
                && let Some(request) = crossfade.outgoing.request
            {
                out.push(LoopEmit::Cancel { request, fade_ms: 0.0 });
            }
        }
        // A voice drained for a codec change ended on an earlier update:
        // its state starts now as a new sound (the next update after the
        // end, never overlapping it). A stopped loop starts only the stop
        // it recorded.
        for t in 0..self.tracks.len() {
            let due = self.tracks.get(t).and_then(|rt| rt.restart).filter(|r| r.ended_ms.is_some_and(|e| render > e));
            let Some(restart) = due else { continue };
            if self.stopped && restart.stop.is_none() {
                if let Some(rt) = self.tracks.get_mut(t) {
                    rt.restart = None;
                }
                continue;
            }
            self.restart_after_codec_change(t, restart, ctx, out);
        }
        if self.stopped {
            return;
        }
        self.update_layers(out);
        // A track whose voice admission took starts a new sound.
        for t in 0..self.tracks.len() {
            if self.tracks.get(t).is_some_and(|rt| rt.resume) {
                self.resume_track(t, ctx, out);
            }
        }
        for t in 0..self.tracks.len() {
            if self.tracks.get(t).is_some_and(|rt| rt.retry) {
                self.retry_track(t, ctx, out);
            }
        }
        for t in 0..self.tracks.len() {
            let want = self.track_alternate(t, ctx.alternate);
            // A culled track has no voice to switch; it restarts on the
            // alternate it then wants.
            if self.tracks.get(t).is_some_and(|rt| rt.alternate != want && !rt.culled) {
                self.switch_alternate(t, want, ctx, out);
            } else if self.halo1() && !self.definition.flags.not_a_loop {
                self.check_ce_pitch_range(t, ctx, out);
            }
        }
        self.update_pitch(seconds, ctx, out);
        self.update_details(ctx, out);
    }

    /// Seconds since the pitch was last moved.
    fn advance_pitch_time(&mut self, ctx: &LoopContext<'_>) -> f32 {
        let rate = if ctx.tick_rate > 0.0 { f64::from(ctx.tick_rate) } else { 60.0 };
        let now = ctx.now.as_ticks() / rate;
        let last = self.pitch_time_s.replace(now).unwrap_or(now);
        (now - last).max(0.0) as f32
    }

    /// Halo CE: move the pitch of every channel of the tracks toward the one
    /// the loop's scale gives, by no more than the sound's `maximum bend per
    /// second` (tag_test `0x886E60`: against the channel's current pitch,
    /// from its second update on, whatever component it plays, the loop
    /// stopping or not).
    fn slew_halo1_pitch(&mut self, seconds: f32, scale: f32) {
        for rt in &mut self.tracks {
            let TrackRuntime { request, sound, voice, overlaps, pitch_scale, .. } = rt;
            let last_scale = std::mem::replace(pitch_scale, scale);
            let main = sound.as_ref().zip(voice.as_mut()).filter(|_| request.is_some());
            let beside = overlaps.iter_mut().filter_map(|v| Some((&v.sound, v.track.as_mut()?)));
            for (sound, voice) in main.into_iter().chain(beside).filter(|(_, voice)| voice.kind != TrackSoundKind::Impulse) {
                let current = voice.halo1_cents.unwrap_or_else(|| scale_modifiers(sound, last_scale).1);
                voice.halo1_cents = Some(slew_halo1_cents(sound, current, scale_modifiers(sound, scale).1, seconds));
            }
        }
    }

    /// Move each track's pitch and pick its pitch ranges again, as the game
    /// does at every update of a running loop (Halo 2 tag_test `0x4F2830`;
    /// Halo 3 Sapien `0x1406061A0`, Ares `looping_sound_manager.cpp:
    /// 1127–1253`; ODST tag_test `0x140571CA0`; Reach Sapien `0x140753950`).
    /// The track's pitch scale follows the loop's while the track has a
    /// primary, no faster than the primary's sound allows. A stopping loop's
    /// stays where it was. Halo CE has rules of its own
    /// ([`Self::slew_halo1_pitch`], [`Self::check_ce_pitch_range`]).
    fn update_pitch(&mut self, seconds: f32, ctx: &mut LoopContext<'_>, out: &mut Vec<LoopEmit>) {
        if self.halo1() {
            return;
        }
        for t in 0..self.tracks.len() {
            let Some(rt) = self.tracks.get_mut(t) else { continue };
            let (Some(_), Some(sound)) = (rt.request, rt.sound.clone()) else { continue };
            rt.pitch_scale = slew_pitch_scale(&sound, rt.pitch_scale, ctx.scale, seconds);
            if sound.pitch_ranges.len() > 1 {
                self.update_pitch_ranges(t, &sound, ctx, out);
            }
        }
    }

    /// Pick track `t`'s pitch ranges for its pitch now, `sound` being what
    /// its primary plays. One range at a time: a better one than the
    /// primary's takes over in a crossfade
    /// ([`Self::crossfade_pitch_range`]). Overlapping ranges: every range
    /// the pitch is inside plays ([`Self::update_overlapping_ranges`]).
    ///
    /// The sounds one update creates draw from one copy of the seed the loop
    /// was created with, never written back (Ares `frame_random_seed`).
    ///
    /// A primary playing out what it has queued takes no new range.
    fn update_pitch_ranges(&mut self, t: usize, sound: &Arc<SoundDefinition>, ctx: &mut LoopContext<'_>, out: &mut Vec<LoopEmit>) {
        let Some(rt) = self.tracks.get(t).filter(|rt| !rt.released) else { return };
        let Some(primary) = rt.primary().filter(|voice| voice.kind != TrackSoundKind::Impulse) else { return };
        let (request, state) = (rt.request, rt.current);
        let pitch = primary.random_pitch + scale_modifiers(sound, rt.pitch_scale).1;
        let Some((best, _)) = choose_pitch_range(sound, pitch, Some(primary.range)) else { return };
        let best = NewRangeSound { sound, state, range: best as u16, random_pitch: Some(primary.random_pitch) };
        let mut frame = track_random(self.seed, 0);
        let from = out.len();
        if ranges_overlap(sound) {
            self.update_overlapping_ranges(t, best, pitch, &mut frame, ctx, out);
        } else if best.range != primary.range {
            self.crossfade_pitch_range(t, best, &mut frame, ctx, out);
        }
        if out.len() == from {
            return;
        }
        // Voices that started or changed places have their queues to fill.
        if self.tracks.get(t).is_some_and(|rt| rt.request != request) {
            self.append_ahead(t, false, ctx, out);
        }
        let handed: Vec<RequestId> = self.tracks.get(t).map(|rt| rt.handed.iter().map(|h| h.request).collect()).unwrap_or_default();
        for request in handed {
            self.feed_handed(t, request, ctx, out);
        }
    }

    /// Crossfade track `t` to pitch range `best`, over 0.75 s with equal
    /// power (Ares `sound_start_fade` with `sound_pitch_range_fade_time`,
    /// `looping_sound_manager.cpp:1127–1253`). A sound of that range still
    /// in the track's list, one fading out from the last change included,
    /// comes back; else a new one starts, at the primary's random pitch. It
    /// becomes the primary; the former one loops on until it has faded out.
    fn crossfade_pitch_range(&mut self, t: usize, best: NewRangeSound<'_>, frame: &mut SoundRandom, ctx: &mut LoopContext<'_>, out: &mut Vec<LoopEmit>) {
        let Some(rt) = self.tracks.get(t) else { return };
        let Some(outgoing) = rt.request else { return };
        let playing = rt.range_sound(&best.sound.path, best.range, true);
        let from_silence = playing.and_then(|request| rt.track_sound(request)).is_none_or(|(_, voice)| voice.retires_ms.is_none());
        let Some(incoming) = playing.or_else(|| self.start_range_sound(t, best, frame, ctx, out)) else { return };
        self.lead_with(t, incoming, out);
        let fade_ms = PITCH_RANGE_FADE_MS + 1.0;
        let gain_db = self.voice_db(t, incoming);
        if let Some(rt) = self.tracks.get_mut(t) {
            rt.set_retirement(incoming, None);
            rt.set_retirement(outgoing, Some(render_ms(ctx) + fade_ms as i64));
        }
        out.push(LoopEmit::CrossfadePitchRange { outgoing, incoming, gain_db, from_silence, fade_ms });
    }

    /// Track `t`'s sound has overlapping pitch ranges: a loop sound for each
    /// range `pitch` is inside, at the level the pitch gives that range
    /// ([`range_gain_db`]), and none for the others. `best` is the range the
    /// pitch picks.
    ///
    /// Halo 2, Halo 3 and ODST go through the ranges in order. Only sounds
    /// started as loops count, so a body its `in` led into starts again as
    /// one, and the first loops on beside it. A new sound takes the track
    /// over when its range is the best; one already playing never does.
    ///
    /// Reach counts any sound of the definition, keeps a new sound at the
    /// floor until the next update, always leads with the best range's, and
    /// stops the others last (Reach Sapien `0x140753950`).
    fn update_overlapping_ranges(&mut self, t: usize, best: NewRangeSound<'_>, pitch: f32, frame: &mut SoundRandom, ctx: &mut LoopContext<'_>, out: &mut Vec<LoopEmit>) {
        let reach = self.definition.game == GameId::HaloReach;
        let sound = best.sound;
        let mut inactive = Vec::new();
        for index in 0..sound.pitch_ranges.len() {
            let range = index as u16;
            let playing = self.tracks.get(t).and_then(|rt| rt.range_sound(&sound.path, range, reach));
            let active = is_active(sound, index, pitch);
            let mut gain_db = range_gain_db(sound, index, pitch);
            let request = match playing {
                Some(request) if active => Some(request),
                Some(request) if reach => {
                    inactive.push(request);
                    Some(request)
                }
                Some(request) => {
                    self.stop_track_sound(t, request, ctx, out);
                    None
                }
                None if active => {
                    let created = self.start_range_sound(t, NewRangeSound { range, random_pitch: None, ..best }, frame, ctx, out);
                    if reach {
                        gain_db = MINIMUM_RANGE_GAIN_DB;
                    } else if let Some(request) = created
                        && range == best.range
                    {
                        self.lead_with(t, request, out);
                    }
                    created
                }
                None => None,
            };
            let Some(request) = request else { continue };
            if let Some(rt) = self.tracks.get_mut(t) {
                rt.set_range_gain(request, gain_db);
            }
            if reach && range == best.range {
                self.lead_with(t, request, out);
            }
        }
        for request in inactive {
            self.stop_track_sound(t, request, ctx, out);
        }
    }

    /// Start a loop sound of track `t` in one pitch range, linked right
    /// after the primary (Ares `looping_sound_new_sound`, sound type loop).
    /// Its own copies of the selection state are the track's before its
    /// first draw ([`HandedVoice`]). Nothing starts, and the next update
    /// tries again, where no listener is in range or the range has nothing
    /// to play.
    fn start_range_sound(&mut self, t: usize, new: NewRangeSound<'_>, frame: &mut SoundRandom, ctx: &mut LoopContext<'_>, out: &mut Vec<LoopEmit>) -> Option<RequestId> {
        let NewRangeSound { sound, state, range, .. } = new;
        let natural_pitch = sound.pitch_ranges.get(usize::from(range)).filter(|r| !r.playable().is_empty())?.natural_pitch;
        if ctx.track_sound_gate.is_some_and(|gate| !gate(sound)) {
            return None;
        }
        let track = self.definition.tracks.get(t)?;
        let (path, gain_db) = (component(track, state)?.clone(), track.gain_db);
        let key = path.to_ascii_lowercase();
        let (random, history) = match self.native_selection(t) {
            Some((random, mut histories)) => (Some(random), histories.remove(&key).unwrap_or_default()),
            None => (None, PermutationHistory::default()),
        };
        let live_pitch = scale_modifiers(sound, self.tracks.get(t)?.pitch_scale).1;
        let in_order = self.definition.flags.not_a_loop && state.is_body();
        let selection = SelectionRequest { game: ctx.game, pitch_cents: live_pitch, skip_modifier: 0.0, in_order, invert_skip: false, stage: DrawStage::LoopStart, pitch_range: Some(range) };
        let chosen = self.choose(t, &path, sound, &selection, Some(frame), ctx).ok()?;
        let mut piece = chosen.piece(0, state.kind());
        // The live part comes each update ([`Self::track_voice`]).
        piece.pitch_cents = new.random_pitch.map_or(piece.pitch_cents - live_pitch, |random| random - natural_pitch);
        let request = ctx.requests.allocate();
        let rt = self.tracks.get_mut(t)?;
        // The queue the primary drew ahead is drawn again if the track goes
        // back to the state before it; this draw stands.
        let TrackRuntime { histories, drawn, .. } = rt;
        if let Some(history) = histories.get(&key) {
            for earlier in drawn {
                earlier.histories.entry(key.clone()).or_default().copy_range(history, usize::from(range));
            }
        }
        let generation = rt.generation.next();
        let linked = rt.request.is_some();
        rt.overlaps.push(Voice { request, sound: Arc::clone(sound), offset: None, track: Some(TrackSound::new(sound, &piece, TrackSoundKind::Loop)) });
        rt.handed.push(HandedVoice {
            request,
            generation,
            next_seq: 1,
            pending: VecDeque::from([QueuedPiece { seq: 0, state, sound: Arc::clone(sound), choice: piece.choice.note.clone(), piece: piece.clone() }]),
            playing: None,
            ordered_left: rt.ordered_left,
            released: false,
            state,
            history,
            random,
            orphaned: !linked,
        });
        if linked {
            rt.linked.insert(0, request);
        }
        out.push(LoopEmit::Start { request, part: LoopPart::TrackRange(t as u16), sound: Arc::clone(sound), at: ctx.now, generation, pieces: vec![piece], persistent: true, offset: None, gain_db, promotion_rule: -1 });
        Some(request)
    }

    /// Make `request`, a looping voice of track `t`, its primary. The former
    /// primary loops on beside it as such a voice.
    fn lead_with(&mut self, t: usize, request: RequestId, out: &mut Vec<LoopEmit>) {
        let Some(former) = self.tracks.get(t).map(|rt| rt.request) else { return };
        if former == Some(request) {
            return;
        }
        self.hand_over_primary(t, out);
        if let Some(rt) = self.tracks.get_mut(t) {
            rt.rotate_links(former, request);
            rt.adopt(request);
        }
    }

    /// Turn track `t`'s main voice into a looping voice beside the track
    /// ([`HandedVoice`]), what it plays going round: a change of state queued
    /// behind that is the next primary's to make. The track goes back to the
    /// selection state the game holds, before what the queue drew ahead.
    fn hand_over_primary(&mut self, t: usize, out: &mut Vec<LoopEmit>) {
        let native = self.native_selection(t);
        let Some(rt) = self.tracks.get_mut(t) else { return };
        let state = rt.current;
        let Some(key) = self.definition.tracks.get(t).and_then(|track| component(track, state)).map(|path| path.to_ascii_lowercase()) else { return };
        let (Some(request), Some(sound)) = (rt.request.take(), rt.sound.clone()) else { return };
        let keeps_queue = rt.pending.iter().all(|q| q.state == state);
        let mut generation = rt.generation;
        let mut pending = std::mem::take(&mut rt.pending);
        if !keeps_queue {
            generation = generation.next();
            pending.clear();
            out.push(LoopEmit::Queue { request, generation, mode: QueueMode::AfterCurrent, pieces: Vec::new() });
        }
        // What stays queued on it came from the draws after the game's.
        let ahead = rt.random.filter(|_| keeps_queue).map(|random| (random, rt.histories.get(&key).cloned()));
        let copies = ahead.or_else(|| native.as_ref().map(|(random, histories)| (*random, histories.get(&key).cloned())));
        let ordered_left = rt.ordered_left;
        if let Some((random, histories)) = native {
            rt.random = Some(random);
            rt.histories = histories;
        }
        rt.drawn.clear();
        rt.overlaps.push(Voice { request, sound, offset: None, track: rt.voice });
        rt.handed.push(HandedVoice {
            request,
            generation,
            next_seq: rt.next_seq,
            pending,
            playing: rt.playing,
            ordered_left,
            released: false,
            state,
            random: copies.as_ref().map(|(random, _)| *random),
            history: copies.and_then(|(_, history)| history).unwrap_or_default(),
            orphaned: false,
        });
    }

    /// Track `t`'s own generator and histories as the game holds them now,
    /// without what the queue drew ahead of it; `None` for a track without
    /// its own.
    fn native_selection(&self, t: usize) -> Option<(SoundRandom, HashMap<String, PermutationHistory>)> {
        if self.definition.game != GameId::HaloReach {
            return self.game_selection(t);
        }
        let rt = self.tracks.get(t)?;
        Some(match rt.drawn.front() {
            Some(d) => (d.random, d.histories.clone()),
            None => (rt.random?, rt.histories.clone()),
        })
    }

    /// Stop `request`, a sound of track `t`, at once. It is the loop's until
    /// its `Ended`. Stopping the primary runs the tracker's stop callback
    /// ([`Self::lose_voice`]); in a stopping loop nothing follows it.
    fn stop_track_sound(&mut self, t: usize, request: RequestId, ctx: &LoopContext<'_>, out: &mut Vec<LoopEmit>) {
        out.push(LoopEmit::Cancel { request, fade_ms: 0.0 });
        let Some(rt) = self.tracks.get_mut(t) else { return };
        rt.set_retirement(request, Some(render_ms(ctx)));
        if rt.request != Some(request) {
            rt.handed.retain(|h| h.request != request);
            rt.linked.retain(|r| *r != request);
            return;
        }
        if self.stopped {
            rt.set_retirement(request, None);
            rt.released = true;
            rt.tail = None;
            return;
        }
        let ended = rt.sound.clone().map(|sound| Voice { request, sound, offset: None, track: rt.voice });
        self.lose_voice(request);
        if let Some(rt) = self.tracks.get_mut(t) {
            rt.overlaps.extend(ended);
        }
    }

    /// End every looping voice that has faded out: the range a crossfade
    /// left, a body Reach faded with its primary. A stopped loop's too.
    fn retire_faded(&mut self, ctx: &LoopContext<'_>, out: &mut Vec<LoopEmit>) {
        let render = render_ms(ctx);
        for t in 0..self.tracks.len() {
            let Some(rt) = self.tracks.get(t) else { continue };
            let faded = |request: &RequestId| rt.track_sound(*request).is_some_and(|(_, voice)| voice.retires_ms.is_some_and(|ends| render >= ends));
            let ended: Vec<RequestId> = rt.handed.iter().map(|h| h.request).chain(rt.request).filter(faded).collect();
            for request in ended {
                self.stop_track_sound(t, request, ctx, out);
            }
        }
    }

    /// CE 0x887151–0x8871F9: only the track's playing type-2 sound can
    /// change range. The probe keeps the current range at either inclusive
    /// boundary, at the pitch the channel plays
    /// ([`TrackSound::halo1_cents`]). A replacement uses the fresh-channel
    /// pick at 0x881AF1, at the pitch the scale gives.
    fn check_ce_pitch_range(&mut self, t: usize, ctx: &mut LoopContext<'_>, out: &mut Vec<LoopEmit>) {
        let Some(rt) = self.tracks.get(t) else { return };
        let (Some(outgoing), Some((generation, seq, _)), Some(head)) = (rt.request, rt.playing, rt.pending.front()) else { return };
        if rt.released || generation != rt.generation || seq != head.seq || !head.state.is_body() || head.sound.pitch_ranges.len() < 2 {
            return;
        }
        let current = head.piece.choice.pitch_range;
        let live_pitch = rt.primary().and_then(|voice| voice.halo1_cents).unwrap_or_else(|| scale_modifiers(&head.sound, ctx.scale).1);
        let pitch = random_pitch(&head.sound, &head.piece) + live_pitch;
        let Some((next, _)) = choose_pitch_range(&head.sound, pitch, Some(current)) else { return };
        if next == usize::from(current) || ctx.track_sound_gate.is_some_and(|gate| !gate(&head.sound)) {
            return;
        }
        let state = head.state;
        let Some((piece, sound)) = self.draw(t, state, 0, ctx, out) else { return };
        let gain_db = self.definition.tracks.get(t).map_or(0.0, |track| track.gain_db);
        out.push(LoopEmit::Start {
            request: ctx.requests.allocate(),
            part: LoopPart::HaloCePitchChange { track: t as u16, outgoing },
            sound, at: ctx.now, generation: generation.next(), pieces: vec![piece],
            persistent: true, offset: None, gain_db, promotion_rule: -1,
        });
    }

    /// Commit only after admission. Earlier channels finish their own fades,
    /// including when the driver crosses another boundary during a fade.
    pub(super) fn accept_ce_pitch_change(&mut self, track: u16, outgoing: RequestId, request: RequestId, piece: &Piece, sound: &Arc<SoundDefinition>) {
        let Some(rt) = self.tracks.get_mut(usize::from(track)) else { return };
        if rt.request == Some(outgoing) {
            rt.overlaps.push(Voice { request: outgoing, sound: Arc::clone(sound), offset: None, track: rt.voice });
        }
        rt.request = Some(request);
        rt.voice = Some(TrackSound::new(sound, piece, TrackSoundKind::Loop));
        rt.generation = rt.generation.next();
        rt.playing = None;
        rt.pending.clear();
        rt.pending.push_back(QueuedPiece { seq: piece.seq, state: rt.current, sound: Arc::clone(sound), choice: piece.choice.note.clone(), piece: piece.clone() });
        rt.next_seq = piece.seq + 1;
        rt.tail = Some(rt.current);
        rt.sound = Some(Arc::clone(sound));
        rt.last_choice = Some(piece.choice.note.clone());
        rt.resume = false;
    }

    /// Retry track `t` after a component failed (reach-refresh.md: each
    /// owner refresh tries again; the survivors are untouched). A track
    /// with no voice starts over (Reach: with the 500 ms re-entry fade on
    /// its first piece); a live track whose successor failed continues from
    /// what it queued last.
    ///
    /// A track whose new sound the range gate refused
    /// ([`LoopContext::track_sound_gate`]) is a track the refresh finds
    /// without a sound: once a listener is in range it starts as
    /// [`Self::resume_track`] does (Ares `looping_sound_manager.cpp:
    /// 700–812`: `in` belongs to the start refresh alone, and a later
    /// refresh fades the new body in over 0.5 s; Halo 2 `0x4F3B30` →
    /// `0x4F2010` each refresh **[traced: `0x457FB0` passes refresh state
    /// 0 only for the start (record state byte above 1), 1 after; `0x4F3B30`
    /// creates `in` only at state 0, and a track found without a sound at
    /// state 1 creates its body (`0x4F2010` mode 2) and fades it in with
    /// `0x432530(1, 2, 0.5)`]**).
    fn retry_track(&mut self, t: usize, ctx: &mut LoopContext<'_>, out: &mut Vec<LoopEmit>) {
        let Some(rt) = self.tracks.get_mut(t) else { return };
        rt.retry = false;
        rt.broken.clear();
        let awaiting_range = std::mem::take(&mut rt.awaiting_range);
        if awaiting_range && rt.request.is_none() {
            self.resume_track(t, ctx, out);
            return;
        }
        match rt.request {
            None => {
                rt.generation = rt.generation.next();
                rt.pending.clear();
                rt.next_seq = 0;
                rt.tail = None;
                rt.ordered_left = None;
                rt.released = false;
                rt.restart = None;
                let fade = (self.definition.game == GameId::HaloReach).then_some(REACH_REENTRY_FADE_MS);
                self.start_track_with(t, fade, ctx, out);
            }
            Some(_) if !rt.released && rt.tail.is_none() => {
                rt.tail = Some(rt.pending.back().map_or(rt.current, |p| p.state));
                self.top_up(t, ctx, out);
            }
            Some(_) => {}
        }
    }

    /// An alternate change on track `t` (Ares `looping_sound_manager.cpp:
    /// 756–836`; Halo CE MCC `0x884620`). A crossfading track starts the
    /// incoming body at once as a new voice and ramps the outgoing head to
    /// silence over the alternate crossfade (`D + 1` ms; h2-layers.md: two
    /// admissions, the outgoing retires at 1001 ms of a 1 s fade), with the
    /// transitions as their own voices; switching back before the outgoing
    /// retires reverses the crossfade ([`Self::reverse_crossfade`]).
    /// Otherwise the playing piece finishes (a transition must play
    /// through) and the new path follows it; a primary that takes no change
    /// of state ([`TrackSound::cannot_transition`]) loops on as it is.
    fn switch_alternate(&mut self, t: usize, want: bool, ctx: &mut LoopContext<'_>, out: &mut Vec<LoopEmit>) {
        let Some(track) = self.definition.tracks.get(t).cloned() else { return };
        let crossfade_ms = track.alt_crossfade_s.max(0.0) * 1000.0;
        if track.flags.crossfade_alt_loop && (self.crossfade_to_playing_body(t, want, crossfade_ms, ctx, out) || self.reverse_crossfade(t, want, ctx, out)) {
            return;
        }
        let render = render_ms(ctx);
        let Some(rt) = self.tracks.get_mut(t) else { return };
        rt.alternate = want;
        let from = rt.current;
        let request = rt.request;
        if rt.released || (!track.flags.crossfade_alt_loop && rt.primary_cannot_transition()) {
            return;
        }
        let (next, transitions) = self.successor(t, from, want);
        match request {
            Some(request) if track.flags.crossfade_alt_loop => {
                let reach_head = if self.definition.game == GameId::HaloReach {
                    let Some(rt) = self.tracks.get_mut(t) else { return };
                    let head = rt.head(true);
                    rt.discard_reach_draws();
                    Some(head)
                } else {
                    None
                };
                // These are real streams created by the switch. In Reach
                // they draw after undoing the outgoing queue's speculation.
                for state in transitions {
                    self.start_overlap(t, state, ctx, out);
                }
                let Some(rt) = self.tracks.get_mut(t) else { return };
                // A crossfade already in flight (a third switch before the
                // last one retired): its outgoing voice finishes its ramp.
                if let Some(previous) = rt.crossfade.take()
                    && let Some(old) = previous.outgoing.request
                {
                    fade_out(old, (previous.ends_ms - render).max(0) as f32, ctx, out);
                }
                // The outgoing head keeps its queue and ramps out; it is the
                // side the switch leaves.
                let mut head = reach_head.unwrap_or_else(|| rt.head(false));
                head.alternate = !want;
                out.push(LoopEmit::SetGain { request, gain_db: SILENT_DB, ramp_ms: crossfade_ms + 1.0 });
                if let Some(sound) = head.linked_sound() {
                    rt.overlaps.push(Voice { request, sound, offset: None, track: rt.voice });
                }
                let ends_ms = render + crossfade_ms as i64 + 1;
                if self.definition.game == GameId::HaloReach
                    && let Some(sound) = rt.sound.clone()
                {
                    rt.fade_ranges_of(&sound.path, crossfade_ms + 1.0, ends_ms, out);
                }
                // The incoming body is linked right after the outgoing
                // primary and becomes the primary (Reach `0x140270D00` via
                // `0x140270510`; Halo 2 `0x4F2010`): the list from it runs
                // through what followed the outgoing one and ends at it
                // ([`TrackRuntime::linked`]).
                rt.linked.push(request);
                rt.crossfade = Some(Crossfade { outgoing: head, ends_ms, duration_ms: crossfade_ms });
                rt.request = None;
                rt.sound = None;
                rt.generation = rt.generation.next();
                rt.pending.clear();
                rt.next_seq = 0;
                rt.ordered_left = None;
                let Some(next) = next else {
                    // No incoming body: the track waits with no voice of
                    // its own (Ares `:822`, `sound_index != NONE || next ==
                    // NONE`).
                    rt.current = if want { LoopState::AltLoop } else { LoopState::Loop };
                    rt.tail = None;
                    return;
                };
                rt.tail = Some(from);
                let mut pieces = self.draw_ahead(t, false, ctx, out);
                if let Some(first) = pieces.first_mut() {
                    first.fade_in_ms = crossfade_ms;
                }
                if pieces.is_empty() {
                    if let Some(rt) = self.tracks.get_mut(t) {
                        rt.current = next;
                    }
                    return;
                }
                self.start_main(t, pieces, ctx, out);
            }
            Some(request) => {
                self.supersede(t);
                for state in transitions {
                    self.start_overlap(t, state, ctx, out);
                }
                if let Some(rt) = self.tracks.get_mut(t) {
                    rt.tail = Some(from);
                }
                let pieces = self.draw_ahead(t, false, ctx, out);
                let generation = self.tracks.get(t).map_or_else(QueueGeneration::default, |rt| rt.generation);
                out.push(LoopEmit::Queue { request, generation, mode: QueueMode::AfterCurrent, pieces });
                self.release_if_done(t, ctx, out);
            }
            None => {
                // The track has no voice (its body faded out on an earlier
                // switch that has retired): start again, fading in.
                if next.is_none() {
                    return;
                }
                self.supersede(t);
                for state in transitions {
                    self.start_overlap(t, state, ctx, out);
                }
                if let Some(rt) = self.tracks.get_mut(t) {
                    rt.tail = Some(from);
                    rt.next_seq = 0;
                }
                let mut pieces = self.draw_ahead(t, false, ctx, out);
                if let Some(first) = pieces.first_mut() {
                    first.fade_in_ms = crossfade_ms;
                }
                if !pieces.is_empty() {
                    self.start_main(t, pieces, ctx, out);
                }
            }
        }
    }

    /// A switch to the side `want` names, over the crossfade `crossfade_ms`,
    /// when the first sound of that side's body in the track's list is a
    /// looping voice: another pitch range of a body the last switch left, or
    /// a former main voice (Ares `looping_sound_find_or_create_sound`, any
    /// pitch range). It becomes the primary again, from where its level is.
    /// Nothing is drawn, as in [`Self::reverse_crossfade`]. Returns whether
    /// there was one.
    fn crossfade_to_playing_body(&mut self, t: usize, want: bool, crossfade_ms: f32, ctx: &mut LoopContext<'_>, out: &mut Vec<LoopEmit>) -> bool {
        let Some(rt) = self.tracks.get(t).filter(|rt| !rt.released) else { return false };
        let (Some(outgoing), Some(leaving)) = (rt.request, rt.sound.clone()) else { return false };
        let body = self.successor(t, rt.current, want).0.filter(|state| state.is_body());
        let Some(body) = body.and_then(|state| component(self.definition.tracks.get(t)?, state)).and_then(|path| ctx.sounds.sound(path)) else { return false };
        let first = rt.linked.iter().copied().find_map(|request| rt.track_sound(request).filter(|(sound, voice)| sound.path == body.path && voice.kind != TrackSoundKind::Impulse).map(|(_, voice)| (request, voice)));
        let Some((incoming, voice)) = first.filter(|(request, _)| rt.handed.iter().any(|h| h.request == *request)) else { return false };
        let render = render_ms(ctx);
        let gain_db = self.voice_db(t, incoming);
        self.lead_with(t, incoming, out);
        let Some(rt) = self.tracks.get_mut(t) else { return false };
        rt.alternate = want;
        // An earlier switch's outgoing voice finishes its ramp.
        if let Some(previous) = rt.crossfade.take()
            && let Some(old) = previous.outgoing.request
        {
            fade_out(old, (previous.ends_ms - render).max(0) as f32, ctx, out);
        }
        let (ramp_ms, ends_ms) = (crossfade_ms + 1.0, render + crossfade_ms as i64 + 1);
        if voice.retires_ms.is_none() {
            out.push(LoopEmit::SetGain { request: incoming, gain_db: SILENT_DB, ramp_ms: 0.0 });
        }
        rt.set_retirement(incoming, None);
        out.push(LoopEmit::SetGain { request: incoming, gain_db, ramp_ms });
        rt.set_retirement(outgoing, Some(ends_ms));
        out.push(LoopEmit::SetGain { request: outgoing, gain_db: SILENT_DB, ramp_ms });
        if self.definition.game == GameId::HaloReach {
            rt.fade_ranges_of(&leaving.path, ramp_ms, ends_ms, out);
        }
        self.append_ahead(t, false, ctx, out);
        self.feed_handed(t, outgoing, ctx, out);
        true
    }

    /// Switching back to the side a crossfade in flight is leaving
    /// (h2-layers.md: "reversal changed the track head back to the original
    /// handle without a third allocation"): the outgoing voice ramps back
    /// to its level from wherever it is, the incoming one ramps out over
    /// the crossfade, and the original becomes the head again with its
    /// queue. Nothing is drawn. `false` when no crossfade in flight leaves
    /// the side `want` names.
    fn reverse_crossfade(&mut self, t: usize, want: bool, ctx: &mut LoopContext<'_>, out: &mut Vec<LoopEmit>) -> bool {
        let render = render_ms(ctx);
        let returning = self.tracks.get(t).and_then(|rt| rt.crossfade.as_ref()?.outgoing.request);
        let held = returning.map_or(0.0, |request| self.voice_db(t, request));
        let Some(rt) = self.tracks.get_mut(t) else { return false };
        let reversible = rt.crossfade.as_ref().is_some_and(|c| render < c.ends_ms && c.outgoing.alternate == want && c.outgoing.request.is_some());
        if !reversible || rt.released {
            return false;
        }
        let Some(crossfade) = rt.crossfade.take() else { return false };
        let ramp_ms = crossfade.duration_ms + 1.0;
        let incoming = rt.head(self.definition.game == GameId::HaloReach);
        if let Some(request) = incoming.request {
            out.push(LoopEmit::SetGain { request, gain_db: SILENT_DB, ramp_ms });
            if let Some(sound) = incoming.linked_sound() {
                rt.overlaps.push(Voice { request, sound, offset: None, track: rt.voice });
            }
        }
        let ends_ms = render + crossfade.duration_ms as i64 + 1;
        if self.definition.game == GameId::HaloReach
            && let Some(sound) = &incoming.sound
        {
            rt.fade_ranges_of(&sound.path, ramp_ms, ends_ms, out);
        }
        if let Some(request) = crossfade.outgoing.request {
            out.push(LoopEmit::SetGain { request, gain_db: held, ramp_ms });
            rt.voice = rt.track_sound(request).map(|(_, voice)| voice);
            rt.overlaps.retain(|v| v.request != request);
            // Reach `0x140270580` finds the outgoing body in the list and
            // makes it the primary again without relinking: in the circle
            // from it, the incoming body comes next, then what followed
            // the incoming one.
            rt.linked.retain(|r| *r != request);
        }
        if let Some(request) = incoming.request {
            rt.linked.insert(0, request);
        }
        rt.restore(crossfade.outgoing);
        rt.crossfade = incoming.request.is_some().then_some(Crossfade { outgoing: incoming, ends_ms, duration_ms: crossfade.duration_ms });
        true
    }

    /// Fire every detail that is due (Ares `looping_sound_manager.cpp:
    /// 1256–1284`; H2 `0x4F2830`, Reach `0x140270A20`): strictly after its
    /// deadline, unless the alternate gates hold it (its deadline is kept).
    fn update_details(&mut self, ctx: &mut LoopContext<'_>, out: &mut Vec<LoopEmit>) {
        let render = render_ms(ctx);
        for d in 0..self.details.len() {
            let Some(detail) = self.definition.details.get(d).cloned() else { continue };
            let Some(path) = detail.sound.clone() else { continue };
            let Some(deadline) = self.details.get(d).and_then(|rt| rt.deadline_ms) else { continue };
            if deadline >= render {
                continue;
            }
            if (detail.flags.dont_play_with_alternate && ctx.alternate) || (detail.flags.dont_play_without_alternate && !ctx.alternate) {
                continue;
            }
            let bounds = self.period_bounds(&detail, ctx);
            let Some(sound) = ctx.sounds.sound(&path) else {
                // Preview deviation: the game retries a detail that cannot
                // build every update; with a tag that will not read that
                // would only repeat, so it is reported once and rescheduled.
                self.report_detail(d, SilenceReason::MissingTag, format!("detail `{path}` did not read"), out);
                self.reschedule(d, &detail, bounds, None, render, ctx.shared_random.as_deref_mut());
                continue;
            };
            if !sound.has_media() && !sound.pitch_ranges.iter().all(|r| r.playable().is_empty()) {
                // Nothing of it is in this kit: a start that cannot be made
                // keeps the expired deadline and is tried again (reach-
                // timing.md: status 0/2 retried at the next update; h2-
                // layers.md result 2), drawing nothing meanwhile.
                self.report_detail(d, SilenceReason::MissingMedia, format!("detail `{path}`: no recording in this kit"), out);
                continue;
            }
            let offset = if self.offsets_details(ctx.game) {
                random_offset(&detail, ctx.shared_random.as_deref_mut().unwrap_or(&mut self.random))
            } else {
                [0.0; 3]
            };
            let impulse = ImpulseRequest { sound: sound.clone(), at: ctx.now, pitch_cents: 0.0, scale: detail.flags.inherit_scale.then_some(ctx.scale), gain_db: 0.0 };
            let history = self.histories.entry(path.to_ascii_lowercase()).or_default();
            let random = ctx.shared_random.as_deref_mut().unwrap_or(&mut self.random);
            // Reach: the detail's impulse start selects its promotion rule
            // after the skip gate, on the sound manager clock, from the
            // definition's state the world keeps (`0x140271BB0` →
            // `0x1400CB8D0` → `0x1400CAA40`, research w9 g4:151).
            let promotion = match ctx.promotions.as_deref_mut() {
                Some(states) if ctx.game == GameId::HaloReach && !sound.promotion_rules.is_empty() => Some((states.entry(path.to_ascii_lowercase()).or_default(), render)),
                _ => None,
            };
            let tables = ctx.sounds.tables();
            let chosen = match ctx.shared_histories.as_deref_mut() {
                Some(shared) if SoundRules::of(ctx.game).shared_random => shared.with_shared(&path, history, |h| impulse_piece(&impulse, ctx.game, h, random, tables).map(|p| (p, -1))),
                _ => impulse_piece_promoted(&impulse, ctx.game, history, random, promotion, tables),
            };
            match chosen {
                Ok((mut piece, promotion_rule)) => {
                    piece.kind = PieceKind::Detail;
                    piece.seq = 0;
                    let request = ctx.requests.allocate();
                    // Reach schedules by the runtime row's frames; a
                    // permutation with no row adds zero duration rather than
                    // waiting for the end (reach-timing.md "Missing metadata
                    // matters": removing the row "yielded zero added
                    // duration, not a zero random period").
                    let duration = piece_duration_ms(&sound, &piece).or_else(|| reach_missing_row_duration(ctx.game, &sound, &piece));
                    out.push(LoopEmit::Start {
                        request,
                        part: LoopPart::Detail(d as u16),
                        sound: sound.clone(),
                        at: ctx.now,
                        generation: QueueGeneration::default(),
                        pieces: vec![piece],
                        persistent: false,
                        offset: Some(offset),
                        gain_db: detail.gain_db,
                        promotion_rule,
                    });
                    if let Some(rt) = self.details.get_mut(d) {
                        rt.voices.push(Voice { request, sound, offset: Some(offset), track: None });
                        rt.last_fire = Some((request, deadline));
                    }
                    self.reschedule(d, &detail, bounds, Some((request, duration)), render, ctx.shared_random.as_deref_mut());
                }
                // The chosen permutation's recording is not in this kit: the
                // start failed without a voice; the deadline stays and the
                // next update tries again (classic.md §3: reschedule after a
                // created impulse or an explicit skip, not every failure).
                Err(SilenceReason::MissingMedia) => {
                    self.report_detail(d, SilenceReason::MissingMedia, format!("detail `{path}`: the chosen permutation has no recording"), out);
                }
                // Reach: refused by its promotion (`promotion_suppressed`,
                // status 2). The loop update reschedules a detail only when
                // it started or its status is 1 (`0x140271BB0`: `if (sound
                // != NONE || status == 1)`), so the deadline stays and the
                // next update asks again (its timers counted each time, as
                // the game's do).
                Err(SilenceReason::GameLimit) => {
                    self.report_detail(d, SilenceReason::GameLimit, format!("detail `{path}`: promotion suppressed (0x1400CAA40)"), out);
                }
                // An explicit skip (the sound-level skip) or a sound with
                // nothing to choose: rescheduled with a new period.
                Err(reason) => {
                    if reason != SilenceReason::NoTrigger {
                        self.report_detail(d, reason, format!("detail `{path}`: no permutation plays"), out);
                    }
                    self.reschedule(d, &detail, bounds, None, render, ctx.shared_random.as_deref_mut());
                }
            }
        }
    }

    /// Detail voice `request` is never tracked: Halo CE's delayed bit
    /// (`haloce_mcc_tag_test` `sound_start` `0x883D20` sets `+4 |= 1` for a
    /// travel past 250 ms; the sound update `0x8829A0` never calls the
    /// tracker of such a sound, and nothing clears the bit). Its loop's
    /// stop leaves it alone, and its loop's deletion lets go of it
    /// ([`Self::take_untracked_details`]) whatever its class; [`detail_stop`]
    /// is never asked. Returns whether this controller (or its peer) holds
    /// the voice.
    pub fn detail_never_tracked(&mut self, request: RequestId) -> bool {
        for rt in &mut self.details {
            if rt.voices.iter().any(|v| v.request == request) {
                if !rt.never_tracked.contains(&request) {
                    rt.never_tracked.push(request);
                }
                return true;
            }
        }
        self.peer.as_mut().is_some_and(|peer| peer.detail_never_tracked(request))
    }

    /// The world's admission refused the detail start `request` (a class,
    /// tag, object or channel limit): no sound was created, so the detail
    /// keeps the expired deadline it fired at and asks again at the next
    /// update. H2 `0x4F2830` reschedules a detail only when `0x42F9E0`
    /// returned a sound or reported status 1 (the sound-level skip, which
    /// this controller handles itself: `NoTrigger`); any other refusal
    /// leaves it overdue (h2-layers.md: "result 2 left them overdue and
    /// they retried at 1,002 ms"; Reach `0x140271BB0` `if (sound != NONE ||
    /// status == 1)`, reach-timing.md: "Status 0 or 2 left the expired
    /// deadline unchanged").
    ///
    /// Preview deviation: the admission is decided after the controller
    /// has drawn the next period (the world places and admits the start it
    /// emitted), so that one period draw is spent; the game makes no period
    /// draw on a refusal. The deadline, the retry timing and every other
    /// draw follow the game. Returns whether the request was this loop's
    /// (or its Halo 2 peer's) detail.
    pub fn detail_refused(&mut self, request: RequestId) -> bool {
        for rt in &mut self.details {
            let Some((fired, deadline)) = rt.last_fire else { continue };
            if fired != request {
                continue;
            }
            rt.last_fire = None;
            rt.deadline_ms = Some(deadline);
            if rt.waiting.is_some_and(|(r, _)| r == request) {
                rt.waiting = None;
            }
            rt.voices.retain(|v| v.request != request);
            return true;
        }
        self.peer.as_mut().is_some_and(|peer| peer.detail_refused(request))
    }

    /// A detail's period bounds as the game uses them. Reach's postprocess
    /// (`reach_tag_test` `0x14025B2F0`) replaces bounds within 0.0001 of
    /// `[0, 0]` by the detail sound's runtime duration (an integer
    /// millisecond field at sound `+168`, over 1000: "has a period bound of
    /// [0.0, 0.0], resetting to [%.2f, %.2f]"). The postprocess fills that
    /// field with the longest permutation length (`longest_duration_ms`,
    /// traced 2026-12-18). Other titles and an unknown length keep the
    /// stored bounds (a zero period then waits for the detail to end: never
    /// spin, native.md).
    fn period_bounds(&self, detail: &LoopDetail, ctx: &LoopContext<'_>) -> (f32, f32) {
        let (low, high) = detail.period_bounds;
        let zero = low.abs() < ZERO_PERIOD && high.abs() < ZERO_PERIOD;
        if zero
            && self.definition.game == GameId::HaloReach
            && let Some(sound) = detail.sound.as_deref().and_then(|p| ctx.sounds.sound(p))
            && let Some(seconds) = longest_duration_ms(&sound, ctx.sounds.classes().class(sound.class)).map(|ms| ms.trunc() / 1000.0)
            && seconds > 0.0
        {
            return (seconds, seconds);
        }
        (low, high)
    }

    fn report_detail(&mut self, d: usize, reason: SilenceReason, detail: String, out: &mut Vec<LoopEmit>) {
        if let Some(rt) = self.details.get_mut(d)
            && !rt.silenced
        {
            rt.silenced = true;
            out.push(LoopEmit::Silent { part: LoopPart::Detail(d as u16), reason, detail });
        }
    }

    /// Draw the next period and store `int(period·1000 + now)` (Ares
    /// `looping_sound_manager.cpp:1278–1284`). Reach's `relative to end of
    /// playback` adds the piece's length (reach-timing.md); a zero period
    /// waits for the sound's length too (native.md: never spin a zero
    /// period). When the world does not know the length it waits for the
    /// detail's `Ended` instead.
    /// `shared`: the world stream where the title draws from one
    /// ([`LoopContext::shared_random`]), else the loop's own.
    fn reschedule(&mut self, d: usize, detail: &LoopDetail, bounds: (f32, f32), played: Option<(RequestId, Option<f32>)>, render: i64, shared: Option<&mut SoundRandom>) {
        let period = shared.unwrap_or(&mut self.random).range(bounds.0, bounds.1);
        let zero_period = bounds.0.abs() < ZERO_PERIOD && bounds.1.abs() < ZERO_PERIOD;
        let from_end = detail.period == DetailPeriod::FromEndOfPlayback || zero_period;
        let Some(rt) = self.details.get_mut(d) else { return };
        match (from_end, played) {
            (false, _) => rt.deadline_ms = Some((period * 1000.0 + render as f32) as i64),
            // A zero length with a zero period would fire every update: it
            // waits for the end instead (never spin a zero period).
            (true, Some((_, Some(duration)))) if duration > 0.0 || !zero_period => rt.deadline_ms = Some((duration + period * 1000.0 + render as f32) as i64),
            (true, Some((request, _))) => {
                rt.deadline_ms = None;
                rt.waiting = Some((request, period));
            }
            // Nothing played and nothing to wait for: a zero period would
            // spin, so the detail rests; a positive one counts from now.
            (true, None) if zero_period => rt.deadline_ms = None,
            (true, None) => rt.deadline_ms = Some((period * 1000.0 + render as f32) as i64),
        }
    }

    /// Take one feedback record about one of this loop's requests (or its
    /// Halo 2 peer's).
    pub fn feedback(&mut self, feedback: &PlaybackFeedback, ctx: &mut LoopContext<'_>, out: &mut Vec<LoopEmit>) {
        let Some(request) = feedback.request() else { return };
        if !self.owns_own(request) {
            if let Some(peer) = self.peer.as_mut() {
                peer.feedback(feedback, ctx, out);
            }
            return;
        }
        let from = out.len();
        self.feedback_own(request, feedback, ctx, out);
        self.mute_new_starts(from, out);
    }

    fn feedback_own(&mut self, request: RequestId, feedback: &PlaybackFeedback, ctx: &mut LoopContext<'_>, out: &mut Vec<LoopEmit>) {
        if let Some(t) = self.tracks.iter().position(|rt| rt.request == Some(request)) {
            self.track_feedback(t, feedback, ctx, out);
            return;
        }
        // A looping voice beside the primary goes on looping.
        if let Some(t) = self.tracks.iter().position(|rt| rt.handed.iter().any(|h| h.request == request)) {
            self.handed_feedback(t, request, feedback, ctx, out);
        }
        let counter = self.marker_counter;
        for (t, rt) in self.tracks.iter_mut().enumerate() {
            if let Some(i) = rt.overlaps.iter().position(|v| v.request == request) {
                if matches!(feedback, PlaybackFeedback::Ended { .. }) {
                    rt.handed.retain(|h| h.request != request);
                }
                // A marker chunk retired on the track's outgoing voice still
                // stamps the track (the native stamp is per sound source).
                if matches!(feedback, PlaybackFeedback::ChunkMarker { .. }) {
                    rt.marker_stamp = Some(counter);
                }
                if let PlaybackFeedback::ReachChunkProgress { generation, seq, chunk, count, next_can_transition, following, frame, resync, .. } = feedback
                    && let Some(head) = rt.crossfade.as_mut().map(|crossfade| &mut crossfade.outgoing)
                    && head.request == Some(request) && head.generation == *generation && *count != 0 && chunk <= count
                    && head.reach_chunk.as_ref().is_none_or(|cursor| cursor.seq <= *seq)
                {
                    if head.reach_chunk.as_ref().is_none_or(|cursor| cursor.seq != *seq)
                        && let Some(piece) = head.pending.iter().find(|p| p.seq == *seq)
                    {
                        head.reach_chunk = Some(ReachChunkCursor {
                            request, generation: *generation, seq: *seq, chunk: *chunk, count: *count,
                            next_can_transition: *next_can_transition, following: *following,
                            frame: *frame, media: piece.piece.media, state: piece.state, sound: Arc::clone(&piece.sound),
                        });
                        head.current = piece.state;
                        head.sound = Some(Arc::clone(&piece.sound));
                        head.last_choice = Some(piece.choice.clone());
                        head.pending.retain(|p| p.seq >= *seq);
                    }
                    if let Some(cursor) = head.reach_chunk.as_mut().filter(|cursor| cursor.seq == *seq) {
                        cursor.report(*chunk, *next_can_transition, *following, *frame, *resync);
                        rt.overlaps[i].sound = cursor.queued_definition(&head.pending, head.generation);
                        if let Some(selection) = head.reach_selection.as_mut() {
                            let selected = cursor.selected_successor(&head.pending, head.generation).map_or(cursor.seq, |q| q.seq);
                            selection.drawn.retain(|d| d.generation == head.generation && d.seq > selected);
                        }
                    }
                }
                if let PlaybackFeedback::Ended { reason, .. } = feedback {
                    rt.overlaps.remove(i);
                    // A crossfade whose outgoing voice ended can no longer
                    // be reversed.
                    if rt.crossfade.as_ref().is_some_and(|c| c.outgoing.request == Some(request)) {
                        rt.crossfade = None;
                    }
                    if !reason.is_ordinary() {
                        out.push(LoopEmit::Silent { part: LoopPart::TrackOverlap(t as u16), reason: *reason, detail: format!("track {t} voice ended: {}", reason.label()) });
                    }
                }
                return;
            }
        }
        let render = render_ms(ctx);
        for (d, rt) in self.details.iter_mut().enumerate() {
            if let Some(i) = rt.voices.iter().position(|v| v.request == request) {
                if let PlaybackFeedback::Ended { reason, .. } = feedback {
                    rt.voices.remove(i);
                    rt.stop_fading.retain(|r| *r != request);
                    rt.never_tracked.retain(|r| *r != request);
                    if let Some((waiting, period)) = rt.waiting
                        && waiting == request
                    {
                        rt.waiting = None;
                        rt.deadline_ms = Some((period * 1000.0 + render as f32) as i64);
                    }
                    if !reason.is_ordinary() {
                        out.push(LoopEmit::Silent { part: LoopPart::Detail(d as u16), reason: *reason, detail: format!("detail {d} ended: {}", reason.label()) });
                    }
                }
                return;
            }
        }
    }

    fn track_feedback(&mut self, t: usize, feedback: &PlaybackFeedback, ctx: &mut LoopContext<'_>, out: &mut Vec<LoopEmit>) {
        let Some(rt) = self.tracks.get_mut(t) else { return };
        let current = rt.generation;
        match feedback {
            PlaybackFeedback::PieceStarted { generation, seq, .. } if *generation == current => {
                while rt.pending.front().is_some_and(|p| p.seq < *seq) {
                    rt.pending.pop_front();
                }
                if let Some(front) = rt.pending.front()
                    && front.seq == *seq
                {
                    if let Some(voice) = rt.voice.as_mut() {
                        voice.follow_as_primary(front, rt.current);
                    }
                    rt.current = front.state;
                    rt.sound = Some(front.sound.clone());
                    rt.last_choice = Some(front.choice.clone());
                    rt.playing = Some((*generation, *seq, front.piece.media));
                    rt.reach_chunk = None;
                    if self.definition.game == GameId::HaloReach {
                        rt.drawn.retain(|d| d.generation == current && d.seq > *seq);
                    }
                }
                // The piece now playing no longer counts as coverage
                // ([`queued_coverage_ms`]): queue its successor while it
                // plays, not after it ends.
                self.top_up(t, ctx, out);
            }
            PlaybackFeedback::PieceConsumed { generation, seq, .. } if *generation == current => {
                while rt.pending.front().is_some_and(|p| p.seq <= *seq) {
                    rt.pending.pop_front();
                }
                if let Some(front) = rt.pending.front() {
                    if let Some(voice) = rt.voice.as_mut() {
                        voice.follow_as_primary(front, rt.current);
                    }
                    rt.current = front.state;
                    rt.sound = Some(front.sound.clone());
                }
                self.top_up(t, ctx, out);
            }
            PlaybackFeedback::Unplayed { generation, seqs, .. } if *generation == current => {
                rt.pending.retain(|p| !seqs.contains(&p.seq));
                self.top_up(t, ctx, out);
            }
            PlaybackFeedback::ReachChunkProgress { request, generation, seq, chunk, count, next_can_transition, following, frame, resync }
                if self.definition.game == GameId::HaloReach
                    && *count != 0 && chunk <= count
                    && rt.playing.is_some_and(|(g, s, _)| (g, s) == (*generation, *seq)) =>
            {
                if let Some(cursor) = rt.reach_chunk.as_mut() {
                    cursor.report(*chunk, *next_can_transition, *following, *frame, *resync);
                } else if let (Some(sound), Some((_, _, media))) = (rt.sound.as_ref(), rt.playing) {
                    rt.reach_chunk = Some(ReachChunkCursor {
                        request: *request, generation: *generation, seq: *seq, chunk: *chunk, count: *count,
                        next_can_transition: *next_can_transition, following: *following, frame: *frame, media, state: rt.current, sound: Arc::clone(sound),
                    });
                }
                rt.commit_reach_queued();
            }
            // A marker chunk finished on the track's voice: stamp the
            // gate with the update counter now (`0x1405B8D40`: `source+132
            // = counter` when the retired chunk's flags hold bit 27 or 29;
            // the gate `0x1405B97C0` then passes for this update and the
            // next). Any generation: the stamp is the source's, not the
            // queue's.
            PlaybackFeedback::ChunkMarker { generation, seq, chunk, .. } => {
                rt.marker_stamp = Some(self.marker_counter);
                self.early_marker_transition(t, *generation, *seq, *chunk, out);
            }
            PlaybackFeedback::Starved { .. } => {
                // An underrun is not the end of the loop and loses no
                // selection (h2-starve.md: the voices "resumed at the next
                // unconsumed sample", "Both controllers kept their
                // original track heads"): the queued pieces stay counted
                // until the session reports them consumed or `Unplayed`
                // (the arm above drops only those), and the queue is
                // topped up to its coverage.
                self.top_up(t, ctx, out);
            }
            PlaybackFeedback::Ended { reason, .. } => {
                // Its definition as the game holds it (Reach sound `+16`,
                // the latest piece queued on it), read before the queue is
                // dropped ([`TrackRuntime::queued_definition`]).
                let ended_sound = rt.queued_definition();
                if self.definition.game == GameId::HaloReach {
                    rt.discard_reach_draws();
                }
                rt.request = None;
                rt.reach_chunk = None;
                rt.pending.clear();
                rt.released = true;
                rt.tail = None;
                // Halo 2: a primary that finished its stop after the loop
                // was resumed ([`Self::resume_from_stop`]), or a sound made
                // the primary after the one before it was deleted
                // ([`Self::promote_next_linked`]): its deletion runs the
                // tracker's stop callback `0x4F0F40` again (below), and the
                // next refresh finds the track without a primary only when
                // nothing else was linked after it.
                let after_end = std::mem::take(&mut rt.resume_after_end) && !self.stopped;
                // Another looping voice in its list takes its place too.
                let beside = !self.stopped && rt.handed.iter().any(|h| !h.orphaned);
                // A codec change's drained voice: the restart waits for the
                // next update. A failed voice is retried from the start
                // instead.
                if reason.is_ordinary() {
                    let now = render_ms(ctx);
                    if let Some(restart) = rt.restart.as_mut() {
                        restart.ended_ms = Some(now);
                    }
                } else {
                    rt.restart = None;
                }
                // A voice that failed (not a natural end, not our stop) is
                // retried while the loop runs (reach-refresh.md).
                if !reason.is_ordinary() && !self.stopped {
                    rt.retry = true;
                }
                if !reason.is_ordinary() {
                    out.push(LoopEmit::Silent { part: LoopPart::Track(t as u16), reason: *reason, detail: format!("track {t} ended: {}", reason.label()) });
                }
                if after_end || beside {
                    let promoted = self.promote_linked(t, ended_sound.as_deref());
                    if !promoted && let Some(rt) = self.tracks.get_mut(t) {
                        rt.unlink_all();
                        rt.resume |= after_end;
                    }
                }
            }
            // A stale generation, admission and readiness: nothing to decide.
            _ => {}
        }
    }

    /// An early marker transition (loop-scheduler.md "Markers and hardware
    /// compatibility"; Ares `looping_sound_manager.cpp:391–409,1409–1433`;
    /// Reach `0x14026F580` eligibility, `0x140274CA2` chunk test): when a
    /// chunk carrying the `can transition` bit (27) finishes on the piece
    /// now playing and the piece queued after it is another state, the track
    /// moves to that state at the marker instead of at the piece's end,
    /// unless the pair is barred ([`early_marker_transition_barred`]); an
    /// unchanged state is not a request to restart. The mixer cuts the
    /// playing piece if it has not crossed the seam and the intended
    /// successor is still queued. Ordinary piece feedback advances the
    /// controller, so a stale cut cannot change its queue or selection state.
    /// **Preview deviation:** the session reports
    /// the marker after it played, so the cut lands at the next update, not
    /// on the chunk's last frame. Only recordings that carry transition
    /// chunks ([`SoundDefinition::transition_chunks`], Reach) take it.
    fn early_marker_transition(&mut self, t: usize, generation: QueueGeneration, seq: u32, chunk: u32, out: &mut Vec<LoopEmit>) {
        let Some(rt) = self.tracks.get(t) else { return };
        let Some(request) = rt.request else { return };
        if rt.crossfade.is_some() || rt.culled {
            return;
        }
        // The marker must be the playing piece's, and that piece's chunk
        // must carry the transition bit.
        let Some((playing_generation, playing_seq, media)) = rt.playing else { return };
        if (playing_generation, playing_seq) != (generation, seq) {
            return;
        }
        if rt.reach_chunk.as_ref().is_some_and(|cursor| cursor.chunk == cursor.count) {
            // The session already reached the permutation seam in this
            // span. Its marker still opens the gate, but there is nothing
            // left to cut; a next piece may already be rendering.
            return;
        }
        let transitions = rt.sound.as_ref().and_then(|s| s.transition_chunks.get(s.media.iter().position(|m| m.id == media)?));
        if !transitions.is_some_and(|chunks| chunks.contains(&chunk)) {
            return;
        }
        // What is queued after the playing piece: in its generation, the
        // later sequence numbers; after a supersede (a stop's `out`), the
        // whole new queue.
        let Some(next) = rt.pending.iter().find(|p| rt.generation != playing_generation || p.seq > playing_seq) else { return };
        let from = rt.current;
        let to = next.state;
        if to == from || early_marker_transition_barred(from, to) {
            return;
        }
        out.push(LoopEmit::Queue {
            request,
            generation: rt.generation,
            mode: QueueMode::AdvanceIfCurrent { playing_generation, playing_seq, next_seq: next.seq },
            pieces: Vec::new(),
        });
    }

    /// Draw the next pieces of a running track and append them. A primary
    /// that takes no change of state takes no stop either: it loops on in a
    /// stopped loop.
    fn top_up(&mut self, t: usize, ctx: &mut LoopContext<'_>, out: &mut Vec<LoopEmit>) {
        if self.stopped && !self.tracks.get(t).is_some_and(TrackRuntime::primary_cannot_transition) {
            return;
        }
        self.append_ahead(t, true, ctx, out);
    }

    /// Fill track `t`'s main queue and append what was drawn.
    /// `start_transitions` as [`Self::draw_ahead`].
    fn append_ahead(&mut self, t: usize, start_transitions: bool, ctx: &mut LoopContext<'_>, out: &mut Vec<LoopEmit>) {
        let Some(rt) = self.tracks.get(t) else { return };
        let Some(request) = rt.request else { return };
        if rt.released {
            return;
        }
        let pieces = self.draw_ahead(t, start_transitions, ctx, out);
        if !pieces.is_empty() {
            let generation = self.tracks.get(t).map_or_else(QueueGeneration::default, |rt| rt.generation);
            out.push(LoopEmit::Queue { request, generation, mode: QueueMode::Append, pieces });
        }
        self.release_if_done(t, ctx, out);
    }

    /// Stop the loop.
    ///
    /// A forced stop (`Fade`, `Immediate`) after a normal one still fades or
    /// cuts what the normal stop left playing (its `out`, a fading voice);
    /// a repeated normal stop changes nothing (h2-alternate-interrupt.md:
    /// repeating stop did not re-arm a ramp).
    ///
    /// A Halo 2 peer stops with a normal stop only in remastered mode
    /// (`0x455850` → `0x455720` propagate only when mode, redirect and peer
    /// allow it: commands `(2, 2)` remastered, `(2, 1)` legacy; the muted
    /// peer then runs on until a forced stop); a forced stop (an owner
    /// deleted, the preview closed) retires both (h2-paired-loops.md).
    pub fn stop(&mut self, how: LoopStop, ctx: &mut LoopContext<'_>, out: &mut Vec<LoopEmit>) {
        let from = out.len();
        self.stop_own(how, ctx, out);
        self.mute_new_starts(from, out);
        if let Some(peer) = self.peer.as_mut()
            && (how != LoopStop::Normal || ctx.settings.h2_remastered)
        {
            peer.stop(how, ctx, out);
        }
    }

    fn stop_own(&mut self, how: LoopStop, ctx: &mut LoopContext<'_>, out: &mut Vec<LoopEmit>) {
        if self.stopped && how == LoopStop::Normal {
            return;
        }
        self.stopped = true;
        self.forced_stop |= how != LoopStop::Normal;
        // A culled track has no voice: a stop leaves it nothing to finish.
        // A track waiting for its primary's end to restart
        // ([`Self::resume_from_stop`]) restarts no more.
        for rt in &mut self.tracks {
            rt.culled = false;
            rt.resume_after_end = false;
        }
        if !self.started || self.unsupported {
            return;
        }
        for t in 0..self.tracks.len() {
            match how {
                LoopStop::Immediate => self.cut_track(t, 0.0, ctx, out),
                LoopStop::Fade(ms) => self.cut_track(t, ms, ctx, out),
                LoopStop::Normal if self.halo1() => self.stop_track_halo1(t, ctx, out),
                LoopStop::Normal => self.stop_track(t, ctx, out),
            }
        }
        // Details: each title's tracker rule ([`detail_stop`]) on the
        // loop's stop refresh (`Normal`) or its deletion (`Immediate`). A
        // `Fade` is the preview's own teardown (the world retired, the
        // preview closed), which fades everything.
        let game = self.definition.game;
        // Halo 2's normal stop keeps each detail's next time: `0x4F2830`
        // fires no detail of a loop whose refresh state `+82` is 2 but
        // leaves the times (`+88 + 4·d`) as they are, and a later start
        // refresh of the stopping loop runs them on from there
        // ([`Self::resume_from_stop`]); a detail waiting for its play's end
        // keeps its drawn period too. The stopped controller's update fires
        // nothing in the meantime.
        let keep_deadlines = self.definition.game == GameId::Halo2 && how == LoopStop::Normal;
        for d in 0..self.details.len() {
            let Some(detail) = self.definition.details.get(d) else { continue };
            let Some(rt) = self.details.get_mut(d) else { continue };
            if !keep_deadlines {
                rt.deadline_ms = None;
                rt.waiting = None;
            }
            let mut let_go: Vec<RequestId> = Vec::new();
            for v in &rt.voices {
                let loop_deleted = match how {
                    LoopStop::Fade(ms) => {
                        fade_out(v.request, ms, ctx, out);
                        continue;
                    }
                    LoopStop::Immediate => true,
                    LoopStop::Normal => false,
                };
                // A voice already fading for the loop's stop finishes that
                // fade: its tracker no longer runs.
                if rt.stop_fading.contains(&v.request) {
                    continue;
                }
                // A voice whose tracker never runs plays on: the loop's
                // deletion lets go of it, untracked where it started.
                if rt.never_tracked.contains(&v.request) {
                    if loop_deleted {
                        let_go.push(v.request);
                    }
                    continue;
                }
                let class_stops = crate::sound::sound_loops_halo3::class_stops_when_attached_to_object(ctx.sounds.classes().class(v.sound.class));
                match detail_stop(game, &detail.flags, detail.fade_out_s, loop_deleted, class_stops) {
                    DetailStop::Tracked => {}
                    DetailStop::Fade(ms) => {
                        fade_out(v.request, ms, ctx, out);
                        rt.stop_fading.push(v.request);
                    }
                    DetailStop::Cut => out.push(LoopEmit::Cancel { request: v.request, fade_ms: 0.0 }),
                    DetailStop::Untracked => let_go.push(v.request),
                }
            }
            // An untracked detail is no longer the loop's: it plays to its
            // end where it is, and the loop no longer waits for it.
            if !let_go.is_empty() {
                rt.voices.retain(|v| !let_go.contains(&v.request));
                rt.never_tracked.retain(|r| !let_go.contains(r));
                if rt.last_fire.is_some_and(|(r, _)| let_go.contains(&r)) {
                    rt.last_fire = None;
                }
                self.untracked_details.extend(let_go);
            }
        }
    }

    /// The detail voices let go of when the loop was deleted
    /// ([`DetailStop::Untracked`], [`detail_stop`]), this controller's and
    /// its peer's, emptied by the call. Each still plays: the world keeps
    /// it where its source last was (its tracker no longer runs: Ares
    /// `_sound_stop_tracking_bit`; Halo 2 `+4 |= 0x20`; Reach `+4 |= 0x100`;
    /// Halo CE the cleared callback `+16`) to its natural end, under the
    /// title's running inaudible test.
    pub fn take_untracked_details(&mut self) -> Vec<RequestId> {
        let mut out = std::mem::take(&mut self.untracked_details);
        if let Some(peer) = self.peer.as_mut() {
            out.extend(peer.take_untracked_details());
        }
        out
    }

    /// A forced stop: fade (or cut) the main voice and every overlap (a
    /// crossfade's outgoing voice included; it can no longer be reversed).
    fn cut_track(&mut self, t: usize, ms: f32, ctx: &LoopContext<'_>, out: &mut Vec<LoopEmit>) {
        let Some(rt) = self.tracks.get_mut(t) else { return };
        if let Some(request) = rt.request {
            fade_out(request, ms, ctx, out);
        }
        rt.released = true;
        rt.tail = None;
        rt.retry = false;
        rt.restart = None;
        rt.crossfade = None;
        // Handed-over voices are among the overlaps: faded with them and
        // fed no more.
        rt.handed.clear();
        for v in &rt.overlaps {
            fade_out(v.request, ms, ctx, out);
        }
    }

    /// A normal stop's ramp on every other voice linked to track `t`
    /// (h2-alternate-interrupt.md: stopping during an alternate crossfade
    /// gives `alt_loop`, `alt_trans_in` and the outgoing `in` each a new
    /// ramp; all three retire together `D + 1` ms after the stop, 201 ms
    /// for the 0.2 s fade; `0x4F1AD0` walks the linked voices). A crossfade
    /// in flight ends: its outgoing voice is among them.
    fn fade_linked_voices(&mut self, t: usize, ms: f32, ctx: &LoopContext<'_>, out: &mut Vec<LoopEmit>) {
        let Some(rt) = self.tracks.get_mut(t) else { return };
        rt.crossfade = None;
        // A handed-over voice is a linked sound too (`0x4F1AD0` walks the
        // list from the primary): faded with the rest and fed no more. An
        // orphaned one is in no list the walk reaches: it loops on.
        rt.handed.retain(|h| h.orphaned);
        for v in rt.overlaps.iter().filter(|v| !rt.handed.iter().any(|h| h.request == v.request)) {
            fade_out(v.request, ms, ctx, out);
        }
    }

    /// The game's own stop for Halo 2 through Reach (Ares
    /// `looping_sound_manager.cpp:841–890`, refined by loop-scheduler.md):
    /// from the committed state, an alternate state uses the alternate stop
    /// when it exists or its fade flag is set, else the normal one; the
    /// primary fades when the chosen stop fades or there is no stop and the
    /// loop is not `not a loop`; a fading stop plays its `out` as its own
    /// voice, else `out` follows the playing piece.
    ///
    /// Reach (`0x14027423D`, loop-scheduler.md: 896 cases): with `make
    /// fades wait for markers` and a closed marker gate the authored fade
    /// bits are suppressed; the alternate end is still chosen from the
    /// authored flags, and the missing-end fallback still fades, by the
    /// normal duration.
    fn stop_track(&mut self, t: usize, ctx: &mut LoopContext<'_>, out: &mut Vec<LoopEmit>) {
        let Some(track) = self.definition.tracks.get(t).cloned() else { return };
        let Some(rt) = self.tracks.get(t) else { return };
        let in_alternate = rt.current.is_alternate();
        let treat_as_alternate = in_alternate && (track.flags.fade_out_at_alt_stop || self.has(t, LoopState::AltOut));
        let (stop_state, authored_fade) =
            if treat_as_alternate { (LoopState::AltOut, track.flags.fade_out_at_alt_stop) } else { (LoopState::Out, track.flags.fade_out_at_stop) };
        let gate_closed = self.definition.game == GameId::HaloReach && track.flags.wait_for_marker && !self.marker_gate_open(t as u16);
        let fade_on_stop = authored_fade && !gate_closed;
        let fade_s = if in_alternate && track.flags.fade_out_at_alt_stop && !gate_closed { track.alt_fade_out_s } else { track.fade_out_s };
        self.finish_stop(t, stop_state, fade_on_stop, fade_s, ctx, out);
    }

    /// The game's own stop for Halo CE (MCC `0x884620`, `n2 == 2`): the
    /// alternate end replaces the end only when the end exists; the primary
    /// fades by the one fade-out duration when `fade out at stop` is set or
    /// there is no end and the loop is not `not a loop`.
    fn stop_track_halo1(&mut self, t: usize, ctx: &mut LoopContext<'_>, out: &mut Vec<LoopEmit>) {
        let Some(track) = self.definition.tracks.get(t).cloned() else { return };
        let stop_state = if ctx.alternate && self.has(t, LoopState::Out) && self.has(t, LoopState::AltOut) { LoopState::AltOut } else { LoopState::Out };
        let fade_on_stop = track.flags.fade_out_at_stop;
        // Once the loop's last refresh is stop, 0x8829A0 keeps only its
        // primary and the stop's own type-4 sounds. Old intro/crossfade
        // voices are cut before the new end joins the track.
        if let Some(rt) = self.tracks.get_mut(t) {
            for voice in &rt.overlaps {
                out.push(LoopEmit::Cancel { request: voice.request, fade_ms: 0.0 });
            }
            rt.crossfade = None;
        }
        // CE plays no end on a track with no live voice.
        if self.tracks.get(t).is_some_and(|rt| rt.request.is_none()) {
            return;
        }
        self.finish_stop(t, stop_state, fade_on_stop, track.fade_out_s, ctx, out);
    }

    fn finish_stop(&mut self, t: usize, stop_state: LoopState, fade_on_stop: bool, fade_s: f32, ctx: &mut LoopContext<'_>, out: &mut Vec<LoopEmit>) {
        let has_stop = self.has(t, stop_state);
        let not_a_loop = self.definition.flags.not_a_loop;
        let Some(rt) = self.tracks.get_mut(t) else { return };
        // A voice draining for a codec change is released but still the
        // track's primary: the stop fades it, or follows it as a new sound.
        let draining = rt.restart.take().is_some();
        // Halo 2: a sound the tracker's stop callback made the primary (an
        // impulse, or a released former primary, playing out:
        // [`Self::promote_next_linked`]) is the track's primary to the stop
        // refresh. `halo2_tag_test` `0x4F3B30` state 2 (read whole) reads
        // only the track's primary pointer (`track +0`) and its state bytes,
        // never the sound's kind: it fades that sound (`0x4F1AD0(6, fade out
        // duration, primary)`) under `fade out at stop` or with no end on a
        // loop not `not a loop`; it plays the end as an impulse (kind 0)
        // under `fade out at stop`; otherwise, while the sound has a channel
        // (`+180`, `playing_channel_index`, `0x42D490`), it sets the
        // track's queued state to the stop (`2`, alternate `6`) and the
        // sound's kind to stop (`+2 = 3`). A kind-0 impulse then goes to
        // the loop-track update `0x4F4E00` (read whole; `0x4342C0` sends
        // kinds 1–4 there), which finds it started (`+4 & 0x200`, set by
        // the impulse update `0x433BA0` on its first chunk as by
        // `0x4F4E00`) and changes its state at its last chunk: the end
        // follows what it plays, as for any primary. A track whose current
        // state is already that stop (`track +148 == +149`) changes nothing.
        // Halo 3 and ODST the same (Ares `looping_sound_manager.cpp:841–890`).
        let promoted = matches!(self.definition.game, GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst) && rt.primary_is_promoted();
        let primary = rt.request.filter(|_| !rt.released || draining || promoted);
        // A voice already finishing on its own (released, `not a loop`
        // played out) plays no stop over itself.
        if rt.request.is_some() && primary.is_none() {
            return;
        }
        let promoted_in_stop = promoted && rt.current == stop_state;
        rt.retry = false;
        let fades = fade_on_stop || (!has_stop && !not_a_loop);
        if fades {
            self.fade_linked_voices(t, fade_s.max(0.0) * 1000.0, ctx, out);
        } else if let Some(crossfade) = self.tracks.get_mut(t).and_then(|rt| rt.crossfade.take())
            && let Some(request) = crossfade.outgoing.request
        {
            // The outgoing voice of a crossfade finishes its ramp (it can
            // no longer come back) and retires at its endpoint.
            let left = (crossfade.ends_ms - render_ms(ctx)).max(0) as f32;
            fade_out(request, left, ctx, out);
        }
        if let Some(request) = primary
            && fades
        {
            fade_out(request, fade_s.max(0.0) * 1000.0, ctx, out);
            if let Some(rt) = self.tracks.get_mut(t) {
                rt.released = true;
                rt.tail = None;
            }
        }
        if has_stop {
            if fade_on_stop {
                // The fading primary will drop its lookahead. The separate
                // stop voice's draw must survive that discard.
                if self.definition.game == GameId::HaloReach
                    && let Some(rt) = self.tracks.get_mut(t)
                {
                    rt.discard_reach_draws();
                }
                self.start_overlap(t, stop_state, ctx, out);
                return;
            }
            // Halo 2: a promoted sound whose track already plays that stop
            // takes no state change (`0x4F4E00`: current == queued state).
            if promoted_in_stop {
                return;
            }
            // Nor does a loop sound of overlapping ranges: the stop waits
            // for good and the sound loops on ([`Self::top_up`]).
            if self.tracks.get(t).is_some_and(TrackRuntime::primary_cannot_transition) {
                return;
            }
            self.supersede(t);
            // The stop state is a transition too: in another format than
            // the playing sound (or behind a voice already draining for
            // one), it cannot join the voice; the voice drains and the stop
            // plays as a new sound ([`codec_mismatch`]).
            if let Some(request) = primary
                && (draining || self.codec_change_before(t, stop_state, ctx))
                && let Some(rt) = self.tracks.get_mut(t)
            {
                rt.tail = None;
                rt.restart = Some(CodecRestart { ended_ms: None, stop: Some(stop_state) });
                if !draining {
                    rt.released = true;
                    out.push(LoopEmit::Queue { request, generation: rt.generation, mode: QueueMode::AfterCurrent, pieces: Vec::new() });
                    out.push(LoopEmit::Release { request, at: ctx.now, fade_ms: 0.0 });
                }
                return;
            }
            let seq = self.tracks.get(t).map_or(0, |rt| rt.next_seq);
            let drawn = self.draw(t, stop_state, seq, ctx, out);
            let Some(rt) = self.tracks.get_mut(t) else { return };
            rt.tail = None;
            match (primary, drawn) {
                (Some(request), drawn) => {
                    let pieces = match drawn {
                        Some((piece, sound)) => {
                            rt.next_seq = rt.next_seq.wrapping_add(1);
                            rt.pending.push_back(QueuedPiece { seq, state: stop_state, sound, choice: piece.choice.note.clone(), piece: piece.clone() });
                            vec![piece]
                        }
                        None => Vec::new(),
                    };
                    rt.released = true;
                    out.push(LoopEmit::Queue { request, generation: rt.generation, mode: QueueMode::AfterCurrent, pieces });
                    out.push(LoopEmit::Release { request, at: ctx.now, fade_ms: 0.0 });
                }
                // No live voice: the stop plays alone (Ares `:872`).
                (None, Some((piece, sound))) => {
                    rt.next_seq = seq.wrapping_add(1);
                    rt.pending.push_back(QueuedPiece { seq, state: stop_state, sound, choice: piece.choice.note.clone(), piece: piece.clone() });
                    self.start_main(t, vec![piece], ctx, out);
                    if let Some(rt) = self.tracks.get_mut(t) {
                        rt.current = stop_state;
                    }
                }
                (None, None) => {}
            }
            return;
        }
        // No stop and no fade (`not a loop`): what is queued plays out.
        if let Some(request) = primary
            && let Some(rt) = self.tracks.get_mut(t)
            && !rt.released
        {
            rt.released = true;
            rt.tail = None;
            out.push(LoopEmit::Release { request, at: ctx.now, fade_ms: 0.0 });
        }
    }

    /// Whether each detail plays at a random offset from the loop's source.
    /// Not with Reach's `don't apply random spatialization to details`: the
    /// source is the loop's own (the global zero offset) and the offset's
    /// draws are not made (`reach_tag_test` `0x14026F6A0`: loop flags
    /// `0x200` copies `off_141E05258` and skips `0x14026F9D0`).
    pub(super) fn offsets_details(&self, game: GameId) -> bool {
        game != GameId::HaloReach || !self.definition.flags.dont_apply_random_spatialization_to_details
    }

    /// Whether this request is one of the loop's.
    pub fn owns(&self, request: RequestId) -> bool {
        self.owns_own(request) || self.peer.as_ref().is_some_and(|peer| peer.owns(request))
    }

    /// Every live request and the sound it plays (to place each voice).
    pub fn live_requests(&self) -> Vec<(RequestId, Arc<SoundDefinition>, Option<[f32; 3]>)> {
        let mut out = self.own_live_requests();
        if let Some(peer) = &self.peer {
            out.extend(peer.live_requests());
        }
        out
    }

    /// The component a track's voice started. At a queued component change
    /// every classic engine changes the sound datum's definition and pitch
    /// range in place (Halo CE tag_test `0x886E60`; Halo 2 Sapien
    /// `0x596910`; Ares `sound_set_playing_permutation`,
    /// `sound_manager.cpp:1813`; ODST tag_test `0x14033BE50`; Reach Sapien
    /// `0x140429550`). A crossfade's outgoing voice plays its own queue on.
    pub(super) fn track_piece_definition(&self, request: RequestId, generation: QueueGeneration, seq: u32) -> Option<(Arc<SoundDefinition>, usize)> {
        let own = self.tracks.iter().find_map(|track| {
            let queue = if track.request == Some(request) && track.generation == generation {
                &track.pending
            } else if let Some(voice) = track.handed.iter().find(|h| h.request == request && h.generation == generation) {
                &voice.pending
            } else {
                let outgoing = &track.crossfade.as_ref()?.outgoing;
                (outgoing.request == Some(request) && outgoing.generation == generation).then_some(&outgoing.pending)?
            };
            let piece = queue.iter().find(|piece| piece.seq == seq)?;
            Some((Arc::clone(&piece.sound), usize::from(piece.piece.choice.pitch_range)))
        });
        own.or_else(|| self.peer.as_ref()?.track_piece_definition(request, generation, seq))
    }

    /// Whether every track and detail has ended and nothing is owed.
    pub fn is_finished(&self) -> bool {
        self.own_finished() && self.peer.as_ref().is_none_or(|peer| peer.is_finished())
    }

    fn own_finished(&self) -> bool {
        if !self.started {
            return false;
        }
        if self.unsupported {
            return true;
        }
        let voices = self.tracks.iter().any(|rt| rt.request.is_some() || !rt.overlaps.is_empty()) || self.details.iter().any(|rt| !rt.voices.is_empty());
        // A culled track is still the loop's (reach-competition.md: culling
        // a voice did not remove its loop owner).
        // So is a track between a codec change's drained voice and its new
        // sound.
        // And a track whose voice admission took, until its new sound.
        // And, until the loop stops, a track whose new sound no listener
        // was within range of (it tries again each update).
        if voices || self.tracks.iter().any(|rt| rt.culled || rt.resume || rt.restart.is_some() || (rt.awaiting_range && !self.stopped)) {
            return false;
        }
        // A running loop's details keep firing.
        self.stopped || self.definition.details.iter().all(|d| d.sound.is_none())
    }

    pub fn snapshot(&self) -> Vec<TrackSnapshot> {
        self.tracks
            .iter()
            .enumerate()
            .map(|(t, rt)| TrackSnapshot {
                track: t as u16,
                state: if rt.request.is_some() { rt.current.label() } else { "stopped" },
                request: rt.request,
                queued: rt.pending.len(),
                last_choice: rt.last_choice.clone(),
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::world_clock::Tick;
    use crate::sound::looping_sound_definitions::{DetailFlags, LoopFlags, TrackFlags};
    use crate::sound::sound_definitions::{SkipFraction, SoundPermutation, SoundPitchRange, SoundScale};
    use crate::sound::sound_ids::{MediaId, WorldId};
    use crate::sound::sound_media::MediaRef;

    const GAME: GameId = GameId::Halo3;

    struct Lookup {
        sounds: HashMap<String, Arc<SoundDefinition>>,
        loops: HashMap<String, Arc<LoopingSoundDefinition>>,
        tables: SoundTables,
    }

    impl SoundLookup for Lookup {
        fn sound(&self, path: &str) -> Option<Arc<SoundDefinition>> {
            self.sounds.get(path).cloned()
        }
        fn tables(&self) -> &SoundTables {
            &self.tables
        }
        fn looping(&self, path: &str) -> Option<Arc<LoopingSoundDefinition>> {
            self.loops.get(path).cloned()
        }
    }

    /// A sound with `count` permutations whose media ids start at `base`.
    fn sound(path: &str, base: u64, count: u16) -> Arc<SoundDefinition> {
        let mut def = SoundDefinition::empty(path, GAME);
        let permutations = (0..count)
            .map(|i| SoundPermutation { name: format!("p{i}"), skip: SkipFraction::Fixed(0.0), gain_db: 0.0, media: Some(MediaId(base + u64::from(i))), next_piece: None, sample_count: None, language_sample_counts: Vec::new() })
            .collect();
        def.pitch_ranges.push(SoundPitchRange {
            name: String::new(),
            natural_pitch: 0.0,
            bend_bounds: (0.0, 0.0),
            max_gain_pitch_bounds: (0.0, 0.0),
            playback_bend_bounds: (0.0, 0.0),
            actual_permutation_count: count,
            permutations,
        });
        Arc::new(def)
    }

    fn lookup() -> Lookup {
        let mut sounds = HashMap::new();
        for (path, base) in [("in", 100), ("body", 200), ("out", 300), ("alt in", 400), ("alt body", 500), ("alt out", 600), ("detail", 700)] {
            sounds.insert(path.to_owned(), sound(path, base, 3));
        }
        Lookup { sounds, loops: HashMap::new(), tables: SoundTables::empty(GAME) }
    }

    fn definition(tracks: Vec<LoopTrack>, details: Vec<LoopDetail>) -> Arc<LoopingSoundDefinition> {
        Arc::new(LoopingSoundDefinition {
            path: "loop".to_owned(),
            game: GAME,
            flags: LoopFlags::default(),
            music_time_s: 0.0,
            distance_bounds: (0.0, 0.0),
            sound_class: None,
            tracks,
            details,
            remastered: None,
            wwise: false,
            maximum_radius: 0.0,
            notes: Vec::new(),
        })
    }

    fn track() -> LoopTrack {
        LoopTrack { name: "t".to_owned(), r#in: Some("in".into()), r#loop: Some("body".into()), out: Some("out".into()), ..LoopTrack::default() }
    }

    /// Runs controller calls at world millisecond `ms` (1000 ticks a second).
    struct Harness {
        lookup: Lookup,
        requests: RequestAllocator,
        settings: SoundSettings,
        game: GameId,
        /// The loop's scale.
        scale: f32,
        shared: SharedHistories,
        promotions: HashMap<String, PromotionState>,
    }

    impl Harness {
        fn new() -> Self {
            Harness { lookup: lookup(), requests: RequestAllocator::new(WorldId::default()), settings: SoundSettings::default(), game: GAME, scale: 1.0, shared: SharedHistories::default(), promotions: HashMap::new() }
        }

        fn run(&mut self, ms: u64, alternate: bool, f: impl FnOnce(&mut LoopContext<'_>, &mut Vec<LoopEmit>)) -> Vec<LoopEmit> {
            let mut ctx = LoopContext {
                game: self.game,
                now: TickTime::at(Tick(ms)),
                tick_rate: 1000.0,
                scale: self.scale,
                alternate,
                sounds: &self.lookup,
                requests: &mut self.requests,
                settings: &self.settings,
                shared_histories: Some(&mut self.shared),
                shared_random: None,
                promotions: Some(&mut self.promotions),
                track_sound_gate: None,
            };
            let mut out = Vec::new();
            f(&mut ctx, &mut out);
            out
        }
    }

    fn kinds(pieces: &[Piece]) -> Vec<PieceKind> {
        pieces.iter().map(|p| p.kind).collect()
    }

    fn main_start(emits: &[LoopEmit]) -> (RequestId, Vec<PieceKind>) {
        emits
            .iter()
            .find_map(|e| match e {
                LoopEmit::Start { request, part: LoopPart::Track(0), pieces, .. } => Some((*request, kinds(pieces))),
                _ => None,
            })
            .expect("a track start")
    }

    #[test]
    fn start_queues_in_then_loop() {
        let mut h = Harness::new();
        let mut c = LoopingSoundController::new(definition(vec![track()], Vec::new()), 7);
        let emits = h.run(1000, false, |ctx, out| c.start(ctx, out));
        let (_, kinds) = main_start(&emits);
        assert_eq!(kinds, vec![PieceKind::In, PieceKind::Loop]);
        assert!(matches!(emits[0], LoopEmit::Start { persistent: true, generation: QueueGeneration(0), .. }));
        assert_eq!(c.snapshot()[0].state, "in");
        assert_eq!(c.snapshot()[0].queued, 2);
    }

    /// Ares `get_first_track_definition_index_from_looping_sound`
    /// (`looping_sound_manager.cpp:1014`; ODST `0x1405705B0`): the queued
    /// state of a track heading for its body names the body; a track with
    /// only an `in` heads for a `loop` it does not have, which names no
    /// sound.
    #[test]
    fn the_queued_state_names_a_sound_only_when_its_component_exists() {
        let mut h = Harness::new();
        let mut c = LoopingSoundController::new(definition(vec![track()], Vec::new()), 7);
        h.run(1000, false, |ctx, out| c.start(ctx, out));
        assert!(c.queued_state_has_sound(0));
        let only_in = LoopTrack { name: "t".to_owned(), r#in: Some("in".into()), ..LoopTrack::default() };
        let mut c = LoopingSoundController::new(definition(vec![only_in], Vec::new()), 7);
        h.run(1000, false, |ctx, out| c.start(ctx, out));
        assert!(!c.queued_state_has_sound(0));
    }

    #[test]
    fn a_consumed_piece_tops_up_and_stale_feedback_is_ignored() {
        let mut h = Harness::new();
        let mut c = LoopingSoundController::new(definition(vec![track()], Vec::new()), 7);
        let emits = h.run(1000, false, |ctx, out| c.start(ctx, out));
        let (request, _) = main_start(&emits);
        let consumed = PlaybackFeedback::PieceConsumed { request, generation: QueueGeneration(0), seq: 0, frame: 0 };
        let emits = h.run(1100, false, |ctx, out| c.feedback(&consumed, ctx, out));
        match emits.as_slice() {
            [LoopEmit::Queue { request: r, mode: QueueMode::Append, pieces, .. }] => {
                assert_eq!(*r, request);
                assert_eq!(kinds(pieces), vec![PieceKind::Loop]);
                assert_eq!(pieces[0].seq, 2);
            }
            other => panic!("expected one append, got {other:?}"),
        }
        let stale = PlaybackFeedback::PieceConsumed { request, generation: QueueGeneration(9), seq: 1, frame: 0 };
        assert!(h.run(1200, false, |ctx, out| c.feedback(&stale, ctx, out)).is_empty());
    }

    #[test]
    fn a_normal_stop_queues_out_after_the_current_piece() {
        let mut h = Harness::new();
        let mut c = LoopingSoundController::new(definition(vec![track()], Vec::new()), 7);
        let emits = h.run(1000, false, |ctx, out| c.start(ctx, out));
        let (request, _) = main_start(&emits);
        let emits = h.run(1500, false, |ctx, out| c.stop(LoopStop::Normal, ctx, out));
        match emits.as_slice() {
            [LoopEmit::Queue { request: q, generation, mode: QueueMode::AfterCurrent, pieces }, LoopEmit::Release { request: r, fade_ms, .. }] => {
                assert_eq!((*q, *r), (request, request));
                assert_eq!(*generation, QueueGeneration(1), "the stop supersedes the queued loops");
                assert_eq!(kinds(pieces), vec![PieceKind::Out]);
                assert_eq!(*fade_ms, 0.0);
            }
            other => panic!("unexpected stop: {other:?}"),
        }
        // A second normal stop changes nothing.
        assert!(h.run(1600, false, |ctx, out| c.stop(LoopStop::Normal, ctx, out)).is_empty());
        let ended = PlaybackFeedback::Ended { request, reason: SilenceReason::NaturalEnd, frame: 0 };
        assert!(h.run(2000, false, |ctx, out| c.feedback(&ended, ctx, out)).is_empty());
        assert!(c.is_finished());
    }

    #[test]
    fn fade_out_at_stop_fades_the_loop_and_plays_out_beside_it() {
        let mut h = Harness::new();
        let t = LoopTrack { flags: TrackFlags { fade_out_at_stop: true, ..TrackFlags::default() }, fade_out_s: 0.5, ..track() };
        let mut c = LoopingSoundController::new(definition(vec![t], Vec::new()), 7);
        let emits = h.run(1000, false, |ctx, out| c.start(ctx, out));
        let (request, _) = main_start(&emits);
        let emits = h.run(1500, false, |ctx, out| c.stop(LoopStop::Normal, ctx, out));
        // The endpoint is `T + D + 1` (h2-paired-loops.md).
        assert!(matches!(emits[0], LoopEmit::Release { request: r, fade_ms, .. } if r == request && fade_ms == 501.0));
        assert!(emits.iter().any(|e| matches!(e, LoopEmit::Start { part: LoopPart::TrackOverlap(0), pieces, .. } if kinds(pieces) == vec![PieceKind::Out])));
    }

    #[test]
    fn an_alternate_switch_follows_the_playing_piece() {
        let mut h = Harness::new();
        let t = LoopTrack { r#in: None, alt_trans_in: Some("alt in".into()), alt_loop: Some("alt body".into()), ..track() };
        let mut c = LoopingSoundController::new(definition(vec![t], Vec::new()), 7);
        let emits = h.run(1000, false, |ctx, out| c.start(ctx, out));
        let (request, kinds0) = main_start(&emits);
        assert_eq!(kinds0, vec![PieceKind::Loop, PieceKind::Loop]);
        let emits = h.run(1100, true, |ctx, out| c.update(ctx, out));
        match emits.as_slice() {
            [LoopEmit::Queue { request: r, generation, mode: QueueMode::AfterCurrent, pieces }] => {
                assert_eq!(*r, request);
                assert_eq!(*generation, QueueGeneration(1));
                assert_eq!(kinds(pieces), vec![PieceKind::AltTransIn, PieceKind::AltLoop]);
            }
            other => panic!("unexpected switch: {other:?}"),
        }
        // A repeated alternate refresh does not switch again.
        assert!(h.run(1200, true, |ctx, out| c.update(ctx, out)).is_empty());
    }

    #[test]
    fn a_crossfading_switch_starts_the_alternate_at_once() {
        let mut h = Harness::new();
        let t = LoopTrack {
            r#in: None,
            alt_trans_in: Some("alt in".into()),
            alt_loop: Some("alt body".into()),
            flags: TrackFlags { crossfade_alt_loop: true, ..TrackFlags::default() },
            alt_crossfade_s: 1.0,
            ..track()
        };
        let mut c = LoopingSoundController::new(definition(vec![t], Vec::new()), 7);
        let emits = h.run(1000, false, |ctx, out| c.start(ctx, out));
        let (request, _) = main_start(&emits);
        let emits = h.run(1100, true, |ctx, out| c.update(ctx, out));
        assert!(emits.iter().any(|e| matches!(e, LoopEmit::Start { part: LoopPart::TrackOverlap(0), pieces, .. } if kinds(pieces) == vec![PieceKind::AltTransIn])));
        // The outgoing head ramps to silence over D + 1 and keeps its queue.
        assert!(emits.iter().any(|e| matches!(e, LoopEmit::SetGain { request: r, gain_db, ramp_ms } if *r == request && *gain_db == SILENT_DB && *ramp_ms == 1001.0)));
        let incoming = emits.iter().find_map(|e| match e {
            LoopEmit::Start { request: r, part: LoopPart::Track(0), pieces, .. } if *r != request => Some(pieces.clone()),
            _ => None,
        });
        let pieces = incoming.expect("the incoming body is a new voice");
        assert_eq!(kinds(&pieces)[0], PieceKind::AltLoop);
        assert_eq!(pieces[0].fade_in_ms, 1000.0);
        assert!(c.owns(request), "the outgoing voice stays the loop's until it retires");
        // It retires at T + D + 1.
        assert!(h.run(2100, true, |ctx, out| c.update(ctx, out)).is_empty());
        let emits = h.run(2101, true, |ctx, out| c.update(ctx, out));
        assert!(matches!(emits.as_slice(), [LoopEmit::Cancel { request: r, fade_ms }] if *r == request && *fade_ms == 0.0));
    }

    fn crossfading(alt_crossfade_s: f32) -> LoopTrack {
        LoopTrack {
            r#in: None,
            out: None,
            alt_loop: Some("alt body".into()),
            flags: TrackFlags { crossfade_alt_loop: true, ..TrackFlags::default() },
            alt_crossfade_s,
            ..track()
        }
    }

    #[test]
    fn reversing_a_crossfade_reuses_the_original_voice() {
        // h2-layers.md (glass): reversal at 500 ms of a 1 s crossfade puts
        // the head back on the original handle; no third voice, no draw.
        let mut h = Harness::new();
        let mut c = LoopingSoundController::new(definition(vec![crossfading(1.0)], Vec::new()), 7);
        let (original, _) = main_start(&h.run(1000, false, |ctx, out| c.start(ctx, out)));
        let emits = h.run(1000, true, |ctx, out| c.update(ctx, out));
        let incoming = emits.iter().find_map(|e| if let LoopEmit::Start { request, .. } = e { Some(*request) } else { None }).expect("incoming");
        let emits = h.run(1500, false, |ctx, out| c.update(ctx, out));
        assert!(!emits.iter().any(|e| matches!(e, LoopEmit::Start { .. } | LoopEmit::Queue { .. })), "nothing drawn: {emits:?}");
        assert!(emits.contains(&LoopEmit::SetGain { request: original, gain_db: 0.0, ramp_ms: 1001.0 }));
        assert!(emits.contains(&LoopEmit::SetGain { request: incoming, gain_db: SILENT_DB, ramp_ms: 1001.0 }));
        assert_eq!(c.snapshot()[0].request, Some(original), "the head is the original handle again");
        // The incoming voice retires one crossfade (+1 ms) after the reversal.
        let emits = h.run(2501, false, |ctx, out| c.update(ctx, out));
        assert!(matches!(emits.as_slice(), [LoopEmit::Cancel { request: r, .. }] if *r == incoming));
    }

    #[test]
    fn a_stop_during_an_alternate_crossfade_fades_every_voice() {
        // h2-alternate-interrupt.md (shq__key): 0.5 s crossfade, 0.2 s
        // stops, no alt out, `fade out at alt stop`; stop 250 ms in: the
        // alt loop, the alt trans in and the outgoing in all ramp out over
        // 201 ms, and no `out` plays.
        let mut h = Harness::new();
        let t = LoopTrack {
            alt_trans_in: Some("alt in".into()),
            alt_loop: Some("alt body".into()),
            flags: TrackFlags { crossfade_alt_loop: true, fade_out_at_alt_stop: true, ..TrackFlags::default() },
            alt_crossfade_s: 0.5,
            fade_out_s: 0.2,
            alt_fade_out_s: 0.2,
            ..track()
        };
        let mut c = LoopingSoundController::new(definition(vec![t], Vec::new()), 7);
        let (original, _) = main_start(&h.run(1000, false, |ctx, out| c.start(ctx, out)));
        h.run(1000, true, |ctx, out| c.update(ctx, out));
        let live: Vec<RequestId> = c.live_requests().iter().map(|(r, _, _)| *r).collect();
        assert_eq!(live.len(), 3, "alt loop, alt trans in, outgoing in");
        let emits = h.run(1250, true, |ctx, out| c.stop(LoopStop::Normal, ctx, out));
        let faded: Vec<RequestId> = emits.iter().filter_map(|e| if let LoopEmit::Release { request, fade_ms, .. } = e { (*fade_ms == 201.0).then_some(*request) } else { None }).collect();
        for r in &live {
            assert!(faded.contains(r), "{r:?} faded: {emits:?}");
        }
        assert!(faded.contains(&original));
        assert!(!emits.iter().any(|e| matches!(e, LoopEmit::Start { pieces, .. } if kinds(pieces).contains(&PieceKind::Out))), "no out");
        assert!(h.run(1350, true, |ctx, out| c.stop(LoopStop::Normal, ctx, out)).is_empty(), "a repeated stop re-arms nothing");
    }

    #[test]
    fn a_failed_track_is_retried_and_reach_rejoins_with_500_ms() {
        // reach-refresh.md: the missing exterior track joins on a later
        // refresh with a 500 ms fade; the survivor is untouched.
        let mut h = Harness::new();
        let survivor = LoopTrack { r#in: None, out: None, ..track() };
        let missing = LoopTrack { r#in: None, out: None, r#loop: Some("exterior".into()), ..track() };
        let mut def = (*definition(vec![survivor, missing], Vec::new())).clone();
        def.game = GameId::HaloReach;
        let mut c = LoopingSoundController::new(Arc::new(def), 23);
        let emits = h.run(5000, false, |ctx, out| c.start(ctx, out));
        let (kept, _) = main_start(&emits);
        assert!(emits.iter().any(|e| matches!(e, LoopEmit::Silent { part: LoopPart::Track(1), reason: SilenceReason::MissingTag, .. })));
        // Still missing: tried again, nothing starts and nothing is re-reported.
        assert!(h.run(5033, false, |ctx, out| c.update(ctx, out)).is_empty());
        h.lookup.sounds.insert("exterior".into(), sound("exterior", 900, 5));
        let emits = h.run(5066, false, |ctx, out| c.update(ctx, out));
        let joined = emits.iter().find_map(|e| match e {
            LoopEmit::Start { part: LoopPart::Track(1), pieces, .. } => Some(pieces[0].fade_in_ms),
            _ => None,
        });
        assert_eq!(joined, Some(REACH_REENTRY_FADE_MS));
        assert_eq!(c.snapshot()[0].request, Some(kept), "the survivor keeps its voice");
    }

    #[test]
    fn reach_tracks_draw_from_their_own_generators_and_synchronize() {
        // reach-rows.md: synchronized tracks get one seed each, equal, and
        // their own histories; Boneyard's lanes then pick the same index.
        let mut h = Harness::new();
        let lane = LoopTrack { r#in: None, out: None, ..track() };
        let mut def = (*definition(vec![lane.clone(), lane], Vec::new())).clone();
        def.game = GameId::HaloReach;
        def.flags.synchronize_tracks = true;
        let mut c = LoopingSoundController::new(Arc::new(def), 23);
        h.game = GameId::HaloReach;
        let emits = h.run(5000, false, |ctx, out| c.start(ctx, out));
        let firsts: Vec<u16> = emits
            .iter()
            .filter_map(|e| if let LoopEmit::Start { part: LoopPart::Track(_), pieces, .. } = e { Some(pieces[0].choice.permutation) } else { None })
            .collect();
        assert_eq!(firsts.len(), 2);
        assert_eq!(firsts[0], firsts[1], "equal seeds and fresh histories pick the same index");
        assert_eq!(c.synchronized_requests().map(|r| r.len()), Some(2));
    }

    #[test]
    fn halo2_shares_the_range_mask_through_the_world_store() {
        let mut h = Harness::new();
        h.game = GameId::Halo2;
        let mut c = LoopingSoundController::new(definition(vec![LoopTrack { r#in: None, out: None, ..track() }], Vec::new()), 7);
        h.run(1000, false, |ctx, out| c.start(ctx, out));
        assert!(h.shared.mask("body", 0).iter().any(|w| *w != 0), "the loop's draws marked the shared mask");
        assert!(c.histories.get("body").is_some_and(|own| own.played.iter().all(|m| m.iter().all(|w| *w == 0))), "its own masks stay unused");
    }

    /// h2-wraps.md "Native selection": the classic `shq__key` fixture at
    /// seed 123 on the global generator: one voice-pitch draw, the
    /// one-permutation intro's selection (slot draw and the skip
    /// comparison), then the six-recording loop's twelve selections
    /// `1, 3, 0, 5, 4, 2, 4, 0, 3, 5, 1, 3` with masks `02, 0A, 0B, 2B, 3B,
    /// 3F` and then `14` (the reset keeps the prior choice, bit 2, and adds
    /// the new one, bit 4), each through the native's skip draw at zero
    /// skip fraction.
    #[test]
    fn halo2_shq_key_seed_123_wraps_follow_the_native_selections() {
        let (intro, selections, masks) = shq_key_wraps(123);
        assert_eq!(intro, vec![0], "the intro's one recording");
        assert_eq!(selections[..12], [1, 3, 0, 5, 4, 2, 4, 0, 3, 5, 1, 3]);
        assert_eq!(masks[..7], [0x02, 0x0A, 0x0B, 0x2B, 0x3B, 0x3F, 0x14]);
        // The table's other seed (h2-wraps.md "PCM, cursors and ownership").
        assert_eq!(shq_key_wraps(456).1[..12], [3, 5, 2, 4, 0, 1, 0, 5, 4, 2, 3, 4]);
    }

    /// The `shq__key` fixture's intro choice, first loop selections and
    /// the shared range mask after each, from global seed `seed`.
    fn shq_key_wraps(seed: u32) -> (Vec<u16>, Vec<u16>, Vec<u64>) {
        let mut h = Harness::new();
        h.game = GameId::Halo2;
        for (path, base, count) in [("shq_in", 100, 1), ("shq_loop", 200, 6)] {
            let mut def = (*sound(path, base, count)).clone();
            def.game = GameId::Halo2;
            h.lookup.sounds.insert(path.to_owned(), Arc::new(def));
        }
        let mut def = (*definition(vec![LoopTrack { r#in: Some("shq_in".into()), r#loop: Some("shq_loop".into()), out: None, ..track() }], Vec::new())).clone();
        def.game = GameId::Halo2;
        let mut c = LoopingSoundController::new(Arc::new(def), 0);
        let mut random = SoundRandom(seed);
        let mut call = |h: &mut Harness, ms: u64, f: &mut dyn FnMut(&mut LoopContext<'_>, &mut Vec<LoopEmit>)| {
            let mut ctx = LoopContext {
                game: h.game,
                now: TickTime::at(Tick(ms)),
                tick_rate: 1000.0,
                scale: 1.0,
                alternate: false,
                sounds: &h.lookup,
                requests: &mut h.requests,
                settings: &h.settings,
                shared_histories: Some(&mut h.shared),
                shared_random: Some(&mut random),
                promotions: Some(&mut h.promotions),
                track_sound_gate: None,
            };
            let mut out = Vec::new();
            f(&mut ctx, &mut out);
            out
        };
        let mut selections: Vec<u16> = Vec::new();
        let mut masks: Vec<u64> = Vec::new();
        let mut intro = Vec::new();
        let note = |h: &mut Harness, emits: &[LoopEmit], selections: &mut Vec<u16>, masks: &mut Vec<u64>, intro: &mut Vec<u16>| {
            for e in emits {
                let pieces = match e {
                    LoopEmit::Start { pieces, .. } | LoopEmit::Queue { pieces, .. } => pieces,
                    _ => continue,
                };
                for piece in pieces {
                    match piece.kind {
                        PieceKind::In => intro.push(piece.choice.permutation),
                        PieceKind::Loop => {
                            selections.push(piece.choice.permutation);
                            masks.push(h.shared.mask("shq_loop", 0).first().copied().unwrap_or(0));
                        }
                        _ => {}
                    }
                }
            }
        };
        let emits = call(&mut h, 1000, &mut |ctx, out| c.start(ctx, out));
        let request = emits.iter().find_map(|e| if let LoopEmit::Start { request, part: LoopPart::Track(0), .. } = e { Some(*request) } else { None }).expect("the track starts");
        note(&mut h, &emits, &mut selections, &mut masks, &mut intro);
        let mut seq = 0;
        while selections.len() < 12 && seq < 64 {
            let consumed = PlaybackFeedback::PieceConsumed { request, generation: QueueGeneration(0), seq, frame: 0 };
            let emits = call(&mut h, 1100 + u64::from(seq) * 100, &mut |ctx, out| c.feedback(&consumed, ctx, out));
            note(&mut h, &emits, &mut selections, &mut masks, &mut intro);
            seq += 1;
        }
        (intro, selections, masks)
    }

    fn paired() -> (Harness, LoopingSoundController) {
        let mut h = Harness::new();
        let mut legacy = (*definition(vec![LoopTrack { r#in: None, out: None, ..track() }], Vec::new())).clone();
        legacy.game = GameId::Halo2;
        legacy.flags.legacy_only = true;
        legacy.remastered = Some("loop_r".into());
        let mut remastered = legacy.clone();
        remastered.path = "loop_r".into();
        remastered.flags = LoopFlags { remastered_only: true, ..LoopFlags::default() };
        remastered.remastered = None;
        remastered.tracks = vec![LoopTrack { r#in: None, out: None, r#loop: Some("alt body".into()), ..track() }];
        h.lookup.loops.insert("loop_r".into(), Arc::new(remastered));
        (h, LoopingSoundController::new(Arc::new(legacy), 7))
    }

    #[test]
    fn halo2_pairs_the_remastered_loop_and_the_edition_picks_by_gain() {
        // h2-paired-loops.md: created in remastered mode, both voices run;
        // the edition mutes one by gain, no restart, no transfer.
        let (mut h, mut c) = paired();
        h.settings.h2_remastered = true;
        let emits = h.run(1000, false, |ctx, out| c.start(ctx, out));
        let starts: Vec<RequestId> = emits.iter().filter_map(|e| if let LoopEmit::Start { request, .. } = e { Some(*request) } else { None }).collect();
        assert_eq!(starts.len(), 2, "original and peer");
        let (original, peer) = (starts[0], starts[1]);
        assert!(emits.contains(&LoopEmit::SetGain { request: original, gain_db: SILENT_DB, ramp_ms: 0.0 }), "legacy only is silent in remastered mode");
        assert!(!emits.iter().any(|e| matches!(e, LoopEmit::SetGain { request, .. } if *request == peer)));
        // Switch to legacy: two gain writes, nothing else.
        h.settings.h2_remastered = false;
        let emits = h.run(1100, false, |ctx, out| c.update(ctx, out));
        assert!(emits.contains(&LoopEmit::SetGain { request: original, gain_db: 0.0, ramp_ms: 0.0 }));
        assert!(emits.contains(&LoopEmit::SetGain { request: peer, gain_db: SILENT_DB, ramp_ms: 0.0 }));
        assert_eq!(emits.len(), 2, "{emits:?}");
        assert!(h.run(1200, false, |ctx, out| c.update(ctx, out)).is_empty(), "no redundant writes");
        // A normal stop in legacy mode does not reach the peer; a forced one does.
        let emits = h.run(1300, false, |ctx, out| c.stop(LoopStop::Normal, ctx, out));
        assert!(!emits.iter().any(|e| matches!(e, LoopEmit::Release { request, .. } | LoopEmit::Cancel { request, .. } if *request == peer)));
        let emits = h.run(1400, false, |ctx, out| c.stop(LoopStop::Fade(100.0), ctx, out));
        assert!(emits.iter().any(|e| matches!(e, LoopEmit::Release { request, .. } if *request == peer)));
    }

    #[test]
    fn halo2_creates_a_missing_peer_when_the_edition_turns_remastered() {
        let (mut h, mut c) = paired();
        let emits = h.run(1000, false, |ctx, out| c.start(ctx, out));
        assert_eq!(emits.iter().filter(|e| matches!(e, LoopEmit::Start { .. })).count(), 1, "legacy mode: the original only");
        h.settings.h2_remastered = true;
        let emits = h.run(1100, false, |ctx, out| c.update(ctx, out));
        assert_eq!(emits.iter().filter(|e| matches!(e, LoopEmit::Start { .. })).count(), 1, "the peer is created explicitly");
        assert_eq!(c.live_requests().len(), 2);
    }

    #[test]
    fn a_detail_without_media_keeps_its_deadline() {
        let mut h = Harness::new();
        let mut silent = SoundDefinition::empty("quiet", GAME);
        silent.pitch_ranges = sound("quiet", 0, 2).pitch_ranges.clone();
        for p in &mut silent.pitch_ranges[0].permutations {
            p.media = None;
        }
        h.lookup.sounds.insert("quiet".into(), Arc::new(silent));
        let detail = LoopDetail { sound: Some("quiet".into()), period_bounds: (1.0, 1.0), ..LoopDetail::default() };
        let mut c = LoopingSoundController::new(definition(Vec::new(), vec![detail]), 7);
        h.run(1000, false, |ctx, out| c.start(ctx, out));
        let emits = h.run(2001, false, |ctx, out| c.update(ctx, out));
        assert!(matches!(emits.as_slice(), [LoopEmit::Silent { part: LoopPart::Detail(0), reason: SilenceReason::MissingMedia, .. }]));
        // The media arrives: it fires at the next update, the deadline kept.
        h.lookup.sounds.insert("quiet".into(), sound("quiet", 50, 2));
        assert_eq!(h.run(2002, false, |ctx, out| c.update(ctx, out)).len(), 1);
    }

    #[test]
    fn reach_replaces_a_zero_period_by_the_sound_length() {
        // reach_tag_test 0x14025B2F0: [0, 0] → the sound's duration.
        let mut h = Harness::new();
        let mut timed = (*sound("timed", 40, 1)).clone();
        timed.sample_rate = Some(48_000);
        timed.pitch_ranges[0].permutations[0].sample_count = Some(96_000);
        h.lookup.sounds.insert("timed".into(), Arc::new(timed));
        let detail = LoopDetail { sound: Some("timed".into()), period_bounds: (0.0, 0.0), ..LoopDetail::default() };
        let mut def = (*definition(Vec::new(), vec![detail])).clone();
        def.game = GameId::HaloReach;
        let mut c = LoopingSoundController::new(Arc::new(def), 7);
        h.run(1000, false, |ctx, out| c.start(ctx, out));
        assert!(h.run(3000, false, |ctx, out| c.update(ctx, out)).is_empty(), "due at 3000 (2 s)");
        assert_eq!(h.run(3001, false, |ctx, out| c.update(ctx, out)).len(), 1);
    }

    #[test]
    fn reach_zero_period_takes_the_longest_permutation_of_all() {
        // 0x140264820: sound +168 is the largest 0x140269790 length over
        // every permutation (usable or not), scaled by the sound's lowest
        // pitch and divided by 48 kHz whatever the tag's rate.
        let mut h = Harness::new();
        let mut timed = (*sound("timed", 40, 2)).clone();
        timed.sample_rate = Some(22_050);
        timed.playback.random_pitch_bounds = (-1200.0, 0.0);
        timed.pitch_ranges[0].actual_permutation_count = 1;
        timed.pitch_ranges[0].permutations[0].sample_count = Some(48_000);
        // Not usable, still counted: 96,000 / 48,000 s × 2 = 4 s.
        timed.pitch_ranges[0].permutations[1].sample_count = Some(96_000);
        h.lookup.sounds.insert("timed".into(), Arc::new(timed));
        let detail = LoopDetail { sound: Some("timed".into()), period_bounds: (0.0, 0.0), ..LoopDetail::default() };
        let mut def = (*definition(Vec::new(), vec![detail])).clone();
        def.game = GameId::HaloReach;
        let mut c = LoopingSoundController::new(Arc::new(def), 7);
        h.run(1000, false, |ctx, out| c.start(ctx, out));
        assert!(h.run(5000, false, |ctx, out| c.update(ctx, out)).is_empty(), "due at 5000 (4 s)");
        assert_eq!(h.run(5001, false, |ctx, out| c.update(ctx, out)).len(), 1);
    }

    #[test]
    fn reach_longest_duration_reads_every_language_row() {
        // 0x140264820 / 0x140269580: a class that keeps every language
        // gives the permutation 12 rows; +168 is the largest over all of
        // them, not the English row alone. Another class keeps the one row
        // of the kit's language, whatever rows the tag has.
        let one = SoundClass::unlimited(0, "one", 1.0, 10.0);
        let every = SoundClass { multilingual: true, keeps_every_language: true, ..one.clone() };
        let mut timed = (*sound("timed", 40, 1)).clone();
        timed.game = GameId::HaloReach;
        timed.pitch_ranges[0].permutations[0].sample_count = Some(48_000);
        let mut rows = vec![0u64; 12];
        rows[0] = 48_000;
        rows[2] = 144_000;
        timed.pitch_ranges[0].permutations[0].language_sample_counts = rows;
        assert_eq!(longest_duration_ms(&timed, Some(&every)), Some(3000.0), "the German row's 3 s");
        assert_eq!(longest_duration_ms(&timed, Some(&one)), Some(1000.0), "the one row the class keeps");
        assert_eq!(longest_duration_ms(&timed, None), Some(1000.0), "no class");
        timed.pitch_ranges[0].permutations[0].language_sample_counts.clear();
        assert_eq!(longest_duration_ms(&timed, Some(&every)), Some(1000.0), "a tag without rows: its own 1 s");
    }

    #[test]
    fn reach_piece_duration_is_the_fmod_length_at_the_playing_pitch() {
        // 0x140263D00: 0x140269790 (48 kHz whatever the tag's rate, over
        // 2^(min/1200) with min the sound's lowest pitch, times
        // 2^(natural/1200)) times 2^((pitch − natural)/1200).
        let mut s = (*sound("timed", 40, 1)).clone();
        s.game = GameId::HaloReach;
        s.sample_rate = Some(22_050);
        s.playback.random_pitch_bounds = (-1200.0, 0.0);
        s.pitch_ranges[0].natural_pitch = 600.0;
        s.pitch_ranges[0].permutations[0].sample_count = Some(48_000);
        let at = |pitch_cents: f32| Piece { seq: 0, media: MediaId(40), kind: PieceKind::Detail, gain_db: 0.0, pitch_cents, fade_in_ms: 0.0, overlap_ms: 0.0, start_frame: 0, choice: crate::sound::sound_commands::PieceChoice { pitch_range: 0, permutation: 0, note: String::new() } };
        // 48,000 / 48,000 s × 2^(600/1200) × 2 (min −1200) at the natural pitch.
        let natural = piece_duration_ms(&s, &at(600.0)).expect("frames known");
        assert!((natural - 2000.0 * 2f32.sqrt()).abs() < 0.01, "{natural}");
        // An octave above the natural pitch doubles it.
        let above = piece_duration_ms(&s, &at(1800.0)).expect("frames known");
        assert!((above - 4000.0 * 2f32.sqrt()).abs() < 0.01, "{above}");
        // Other titles keep the tag's rate.
        s.game = GameId::Halo3;
        s.playback.random_pitch_bounds = (0.0, 0.0);
        let h3 = piece_duration_ms(&s, &at(0.0)).expect("frames known");
        assert!((h3 - 48_000.0 * 1000.0 / 22_050.0).abs() < 0.01, "{h3}");
    }

    #[test]
    fn a_detail_fires_strictly_after_its_deadline() {
        let mut h = Harness::new();
        let detail = LoopDetail { name: "d".into(), sound: Some("detail".into()), period_bounds: (1.0, 1.0), gain_db: -3.0, ..LoopDetail::default() };
        let mut c = LoopingSoundController::new(definition(Vec::new(), vec![detail]), 7);
        assert!(h.run(1000, false, |ctx, out| c.start(ctx, out)).is_empty());
        assert!(h.run(2000, false, |ctx, out| c.update(ctx, out)).is_empty(), "due at 2000 ms, fires only after it");
        let emits = h.run(2001, false, |ctx, out| c.update(ctx, out));
        match emits.as_slice() {
            [LoopEmit::Start { part: LoopPart::Detail(0), pieces, persistent: false, offset: Some(offset), gain_db, .. }] => {
                assert_eq!(kinds(pieces), vec![PieceKind::Detail]);
                assert_eq!(*offset, [0.0; 3], "a zero distance draws no angles");
                assert_eq!(*gain_db, -3.0);
            }
            other => panic!("unexpected detail: {other:?}"),
        }
        assert!(h.run(3001, false, |ctx, out| c.update(ctx, out)).is_empty());
        assert_eq!(h.run(3002, false, |ctx, out| c.update(ctx, out)).len(), 1, "rescheduled one period after it fired");
        assert!(!c.is_finished(), "a running loop's details keep firing");
    }

    #[test]
    fn an_immediate_detail_waits_for_the_clock_to_advance() {
        let mut h = Harness::new();
        let detail = LoopDetail {
            sound: Some("detail".into()),
            period_bounds: (5.0, 5.0),
            flags: DetailFlags { start_immediately_with_loop: true, ..DetailFlags::default() },
            ..LoopDetail::default()
        };
        let mut c = LoopingSoundController::new(definition(Vec::new(), vec![detail]), 7);
        h.run(1000, false, |ctx, out| c.start(ctx, out));
        assert!(h.run(1000, false, |ctx, out| c.update(ctx, out)).is_empty());
        assert_eq!(h.run(1001, false, |ctx, out| c.update(ctx, out)).len(), 1);
    }

    #[test]
    fn a_detail_held_by_the_alternate_keeps_its_deadline() {
        let mut h = Harness::new();
        let detail = LoopDetail {
            sound: Some("detail".into()),
            period_bounds: (1.0, 1.0),
            flags: DetailFlags { dont_play_with_alternate: true, ..DetailFlags::default() },
            ..LoopDetail::default()
        };
        let mut c = LoopingSoundController::new(definition(Vec::new(), vec![detail]), 7);
        h.run(1000, false, |ctx, out| c.start(ctx, out));
        assert!(h.run(5000, true, |ctx, out| c.update(ctx, out)).is_empty());
        assert_eq!(h.run(5000, false, |ctx, out| c.update(ctx, out)).len(), 1, "fires as soon as the alternate clears");
    }

    #[test]
    fn a_missing_component_is_silent_and_skipped() {
        let mut h = Harness::new();
        let t = LoopTrack { r#loop: Some("nowhere".into()), ..track() };
        let mut c = LoopingSoundController::new(definition(vec![t], Vec::new()), 7);
        let emits = h.run(1000, false, |ctx, out| c.start(ctx, out));
        assert!(emits.iter().any(|e| matches!(e, LoopEmit::Silent { part: LoopPart::Track(0), reason: SilenceReason::MissingTag, .. })));
        // The `in` still plays; with no body it waits for the stop's `out`.
        let (_, kinds) = main_start(&emits);
        assert_eq!(kinds, vec![PieceKind::In]);
    }

    #[test]
    fn an_error_ending_is_reported() {
        let mut h = Harness::new();
        let mut c = LoopingSoundController::new(definition(vec![track()], Vec::new()), 7);
        let emits = h.run(1000, false, |ctx, out| c.start(ctx, out));
        let (request, _) = main_start(&emits);
        let ended = PlaybackFeedback::Ended { request, reason: SilenceReason::MissingMedia, frame: 0 };
        let emits = h.run(1100, false, |ctx, out| c.feedback(&ended, ctx, out));
        assert!(matches!(emits.as_slice(), [LoopEmit::Silent { part: LoopPart::Track(0), reason: SilenceReason::MissingMedia, .. }]));
        assert!(!c.owns(request));
    }

    #[test]
    fn a_wwise_loop_reports_unsupported_and_finishes() {
        let mut h = Harness::new();
        let mut def = (*definition(vec![track()], Vec::new())).clone();
        def.wwise = true;
        let mut c = LoopingSoundController::new(Arc::new(def), 7);
        let emits = h.run(1000, false, |ctx, out| c.start(ctx, out));
        assert!(matches!(emits.as_slice(), [LoopEmit::Silent { reason: SilenceReason::UnsupportedVersion, .. }]));
        assert!(c.is_finished());
    }

    /// The request of track `t`'s main voice started in `emits`.
    fn track_start(emits: &[LoopEmit], t: u16) -> RequestId {
        emits
            .iter()
            .find_map(|e| match e {
                LoopEmit::Start { request, part: LoopPart::Track(n), .. } if *n == t => Some(*request),
                _ => None,
            })
            .expect("a track start")
    }

    fn reach(tracks: Vec<LoopTrack>) -> Arc<LoopingSoundDefinition> {
        let mut def = (*definition(tracks, Vec::new())).clone();
        def.game = GameId::HaloReach;
        Arc::new(def)
    }

    #[test]
    fn reach_marker_wait_suppresses_the_stop_fade_while_the_gate_is_closed() {
        // loop-scheduler.md (0x14027423D): `make fades wait for markers`
        // with a closed gate suppresses the authored fade bits; the out
        // then follows the playing piece.
        let t = LoopTrack { flags: TrackFlags { fade_out_at_stop: true, wait_for_marker: true, ..TrackFlags::default() }, fade_out_s: 0.5, ..track() };
        let mut h = Harness::new();
        h.game = GameId::HaloReach;
        let mut c = LoopingSoundController::new(reach(vec![t.clone()]), 7);
        let emits = h.run(1000, false, |ctx, out| c.start(ctx, out));
        let (request, _) = main_start(&emits);
        assert!(!c.marker_gate_open(0), "no stamp: closed");
        let emits = h.run(1500, false, |ctx, out| c.stop(LoopStop::Normal, ctx, out));
        assert!(matches!(emits.first(), Some(LoopEmit::Queue { request: r, mode: QueueMode::AfterCurrent, pieces, .. }) if *r == request && kinds(pieces) == vec![PieceKind::Out]), "{emits:?}");
        assert!(!emits.iter().any(|e| matches!(e, LoopEmit::Release { fade_ms, .. } if *fade_ms > 0.0)), "no fade");

        // An open gate (age 1) keeps the authored fade.
        let mut c = LoopingSoundController::new(reach(vec![t]), 7);
        let emits = h.run(2000, false, |ctx, out| c.start(ctx, out));
        let (request, _) = main_start(&emits);
        c.stamp_marker(0, 10);
        c.set_marker_counter(11);
        assert!(c.marker_gate_open(0));
        let emits = h.run(2500, false, |ctx, out| c.stop(LoopStop::Normal, ctx, out));
        assert!(matches!(emits[0], LoopEmit::Release { request: r, fade_ms, .. } if r == request && fade_ms == 501.0));

        // Age 2 closes it again.
        c.set_marker_counter(12);
        assert!(!c.marker_gate_open(0));
    }

    /// reach-timing.md "Missing metadata matters": a Reach permutation
    /// with no runtime row schedules as zero length; a row's frames give
    /// the length; other titles still wait (no duration).
    #[test]
    fn a_reach_permutation_without_a_runtime_row_adds_zero_duration() {
        let mut sound = SoundDefinition::empty("s", GameId::HaloReach);
        sound.pitch_ranges.push(SoundPitchRange {
            name: String::new(),
            natural_pitch: 0.0,
            bend_bounds: (0.0, 0.0),
            max_gain_pitch_bounds: (0.0, 0.0),
            playback_bend_bounds: (0.0, 0.0),
            actual_permutation_count: 2,
            permutations: vec![
                SoundPermutation { name: "a".into(), skip: SkipFraction::Fixed(0.0), gain_db: 0.0, media: None, next_piece: None, sample_count: None, language_sample_counts: Vec::new() },
                SoundPermutation { name: "b".into(), skip: SkipFraction::Fixed(0.0), gain_db: 0.0, media: None, next_piece: None, sample_count: Some(48_000), language_sample_counts: Vec::new() },
            ],
        });
        let piece = |permutation: u16| Piece { seq: 0, media: MediaId(0), kind: PieceKind::Detail, gain_db: 0.0, pitch_cents: 0.0, fade_in_ms: 0.0, overlap_ms: 0.0, start_frame: 0, choice: crate::sound::sound_commands::PieceChoice { pitch_range: 0, permutation, note: String::new() } };
        assert_eq!(reach_missing_row_duration(GameId::HaloReach, &sound, &piece(0)), Some(0.0));
        assert_eq!(reach_missing_row_duration(GameId::HaloReach, &sound, &piece(1)), None, "a row: its own length");
        assert_eq!(reach_missing_row_duration(GameId::Halo3, &sound, &piece(0)), None);
        assert_eq!(reach_missing_row_duration(GameId::HaloReach, &sound, &piece(7)), None);
    }

    /// h2-layers.md: Halo 2 draws from one stream per simulation context;
    /// a lent world stream takes every draw (here the detail's initial
    /// period) and the loop's own generator is untouched.
    #[test]
    fn a_lent_world_stream_takes_the_loops_draws() {
        let detail = LoopDetail { sound: Some("detail".into()), period_bounds: (5.0, 12.0), ..LoopDetail::default() };
        let mut c = LoopingSoundController::new(definition(Vec::new(), vec![detail]), 7);
        let own = c.random;
        let mut world = SoundRandom(123);
        let lookup = lookup();
        let mut requests = RequestAllocator::new(WorldId::default());
        let settings = SoundSettings::default();
        let mut ctx = LoopContext {
            game: GameId::Halo2,
            now: TickTime::at(Tick(1000)),
            tick_rate: 1000.0,
            scale: 1.0,
            alternate: false,
            sounds: &lookup,
            requests: &mut requests,
            settings: &settings,
            shared_histories: None,
            shared_random: Some(&mut world),
            promotions: None,
            track_sound_gate: None,
        };
        let mut out = Vec::new();
        c.start(&mut ctx, &mut out);
        assert_eq!(c.random, own, "the loop's own generator is not drawn");
        let mut expected = SoundRandom(123);
        let period = expected.range(5.0, 12.0);
        assert_eq!(world, expected, "one draw from the world stream");
        // h2-layers.md row 0 (`hits`, 5–12 s) from seed 123 at 1,000 ms: 7,986.
        assert_eq!((period * 1000.0 + 1000.0) as i64, 7_986);
    }

    #[test]
    fn early_marker_transitions_bar_intros_and_transitions() {
        use LoopState::*;
        for (from, to) in [(In, Loop), (In, AltTransIn), (AltTransIn, AltTransOut), (AltTransIn, AltLoop), (AltTransOut, Loop), (AltTransOut, AltTransIn)] {
            assert!(early_marker_transition_barred(from, to), "{from:?} -> {to:?}");
        }
        for (from, to) in [(Loop, Out), (Loop, AltTransIn), (AltLoop, AltTransOut), (AltLoop, AltOut), (In, Out), (AltTransIn, AltOut)] {
            assert!(!early_marker_transition_barred(from, to), "{from:?} -> {to:?}");
        }
    }

    /// loop-scheduler.md: a `can transition` chunk on the playing body,
    /// with the stop's `out` queued after it, moves to the `out` at the
    /// marker; the same marker on the intro (0 → 1) does nothing.
    #[test]
    fn reach_marker_advance_leaves_the_controller_queue_intact_until_piece_feedback() {
        let mut h = Harness::new();
        h.game = GameId::HaloReach;
        for (path, base) in [("in", 100u64), ("body", 200)] {
            let mut def = (*h.lookup.sounds[path]).clone();
            def.game = GameId::HaloReach;
            def.media = (0..3).map(|i| Arc::new(MediaRef { id: MediaId(base + i), ..MediaRef::synthetic("chunk", 48_000, 1, 48_000, 440.0) })).collect();
            def.transition_chunks = vec![vec![0]; 3];
            h.lookup.sounds.insert(path.to_owned(), Arc::new(def));
        }
        let mut c = LoopingSoundController::new(reach(vec![track()]), 7);
        let emits = h.run(1000, false, |ctx, out| c.start(ctx, out));
        let (request, first_kinds) = main_start(&emits);
        assert_eq!(first_kinds.first(), Some(&PieceKind::In));
        // The intro's marker: 0 → 1 is barred.
        let marker = |seq: u32| PlaybackFeedback::ChunkMarker { request, generation: QueueGeneration(0), seq, chunk: 0, frame: 0 };
        let first = PlaybackFeedback::PieceStarted { request, generation: QueueGeneration(0), seq: 0, frame: 0 };
        h.run(1005, false, |ctx, out| c.feedback(&first, ctx, out));
        let intro = h.run(1010, false, |ctx, out| c.feedback(&marker(0), ctx, out));
        assert!(!intro.iter().any(|e| matches!(e, LoopEmit::Queue { mode: QueueMode::AdvanceIfCurrent { .. }, .. })));
        // The intro ends; the body plays; a normal stop queues the out.
        let consumed = PlaybackFeedback::PieceConsumed { request, generation: QueueGeneration(0), seq: 0, frame: 0 };
        h.run(1500, false, |ctx, out| c.feedback(&consumed, ctx, out));
        let started = PlaybackFeedback::PieceStarted { request, generation: QueueGeneration(0), seq: 1, frame: 0 };
        h.run(1500, false, |ctx, out| c.feedback(&started, ctx, out));
        let stop = h.run(1600, false, |ctx, out| c.stop(LoopStop::Normal, ctx, out));
        let (generation, out_seq) = stop.iter().find_map(|emit| match emit {
            LoopEmit::Queue { generation, mode: QueueMode::AfterCurrent, pieces, .. } if kinds(pieces) == [PieceKind::Out] => Some((*generation, pieces[0].seq)),
            _ => None,
        }).expect("the outro is already queued");
        let next_seq = c.tracks[0].next_seq;
        let body = h.run(1700, false, |ctx, out| c.feedback(&marker(1), ctx, out));
        assert_eq!(body, vec![LoopEmit::Queue {
            request,
            generation,
            mode: QueueMode::AdvanceIfCurrent { playing_generation: QueueGeneration(0), playing_seq: 1, next_seq: out_seq },
            pieces: Vec::new(),
        }]);
        assert_eq!(c.tracks[0].current, LoopState::Loop);
        assert_eq!(c.tracks[0].next_seq, next_seq);
        assert_eq!(c.tracks[0].pending.front().map(|p| p.seq), Some(out_seq));

        // The natural seam can already be in the same feedback drain.
        let seam = h.run(1700, false, |ctx, out| {
            c.feedback(&PlaybackFeedback::PieceConsumed { request, generation: QueueGeneration(0), seq: 1, frame: 255 }, ctx, out);
            c.feedback(&PlaybackFeedback::PieceStarted { request, generation, seq: out_seq, frame: 256 }, ctx, out);
        });
        assert!(seam.is_empty());
        assert_eq!(c.tracks[0].current, LoopState::Out);
        assert!(c.tracks[0].playing.is_some_and(|(g, seq, _)| (g, seq) == (generation, out_seq)));
        assert_eq!(c.tracks[0].next_seq, next_seq);
    }

    #[test]
    fn a_chunk_marker_on_a_tracks_voice_stamps_its_gate_at_the_counter_now() {
        // loop-scheduler.md: the source stamps the update counter when it
        // retires a marker chunk; the gate passes at ages 0 and 1.
        let t = LoopTrack { flags: TrackFlags { fade_out_at_stop: true, wait_for_marker: true, ..TrackFlags::default() }, fade_out_s: 0.5, ..track() };
        let mut h = Harness::new();
        h.game = GameId::HaloReach;
        let mut c = LoopingSoundController::new(reach(vec![t]), 7);
        let emits = h.run(1000, false, |ctx, out| c.start(ctx, out));
        let (request, _) = main_start(&emits);
        c.set_marker_counter(40);
        assert!(!c.marker_gate_open(0));
        let marker = PlaybackFeedback::ChunkMarker { request, generation: QueueGeneration(0), seq: 0, chunk: 0, frame: 0 };
        h.run(1010, false, |ctx, out| c.feedback(&marker, ctx, out));
        assert!(c.marker_gate_open(0), "age 0");
        c.set_marker_counter(41);
        assert!(c.marker_gate_open(0), "age 1");
        c.set_marker_counter(42);
        assert!(!c.marker_gate_open(0), "age 2");
        // Another request's marker stamps nothing here.
        let other = PlaybackFeedback::ChunkMarker { request: RequestId { serial: request.serial + 1000, ..request }, generation: QueueGeneration(0), seq: 0, chunk: 0, frame: 0 };
        h.run(1020, false, |ctx, out| c.feedback(&other, ctx, out));
        assert!(!c.marker_gate_open(0));
    }

    #[test]
    fn reach_marker_wait_keeps_the_missing_end_fallback_at_the_normal_duration() {
        // No out: the fallback still fades, by the normal fade duration,
        // even with the alternate-stop fade authored.
        let t = LoopTrack {
            out: None,
            flags: TrackFlags { fade_out_at_stop: true, fade_out_at_alt_stop: true, wait_for_marker: true, ..TrackFlags::default() },
            fade_out_s: 0.25,
            alt_fade_out_s: 2.0,
            ..track()
        };
        let mut h = Harness::new();
        h.game = GameId::HaloReach;
        let mut c = LoopingSoundController::new(reach(vec![t]), 7);
        let emits = h.run(1000, false, |ctx, out| c.start(ctx, out));
        let (request, _) = main_start(&emits);
        let emits = h.run(1500, false, |ctx, out| c.stop(LoopStop::Normal, ctx, out));
        assert!(emits.iter().any(|e| matches!(e, LoopEmit::Release { request: r, fade_ms, .. } if *r == request && *fade_ms == 251.0)), "{emits:?}");
    }

    #[test]
    fn the_marker_gate_is_not_consulted_before_reach() {
        let t = LoopTrack { flags: TrackFlags { fade_out_at_stop: true, wait_for_marker: true, ..TrackFlags::default() }, fade_out_s: 0.5, ..track() };
        let mut h = Harness::new();
        let mut c = LoopingSoundController::new(definition(vec![t], Vec::new()), 7);
        let emits = h.run(1000, false, |ctx, out| c.start(ctx, out));
        let (request, _) = main_start(&emits);
        let emits = h.run(1500, false, |ctx, out| c.stop(LoopStop::Normal, ctx, out));
        assert!(matches!(emits[0], LoopEmit::Release { request: r, fade_ms, .. } if r == request && fade_ms == 501.0));
    }

    fn layered(wait: bool) -> Vec<LoopTrack> {
        let base = LoopTrack { r#in: None, out: None, ..track() };
        let upper = LoopTrack {
            layer: Some(1),
            layer_fade_in_s: 0.5,
            layer_fade_out_s: 0.25,
            flags: TrackFlags { layer_wait_for_marker: wait, ..TrackFlags::default() },
            ..base.clone()
        };
        vec![base, upper]
    }

    #[test]
    fn reach_layer_zero_is_always_on_and_layers_follow_the_mask() {
        // loop-scheduler.md "Layer selection": layer 0 plays under an empty
        // mask; layer 1 tests `mask & (1 << 1)`; a change ramps once.
        let mut h = Harness::new();
        h.game = GameId::HaloReach;
        let mut c = LoopingSoundController::new(reach(layered(false)), 7);
        let emits = h.run(1000, false, |ctx, out| c.start(ctx, out));
        let (base, upper) = (track_start(&emits, 0), track_start(&emits, 1));
        assert!(emits.contains(&LoopEmit::SetGain { request: upper, gain_db: SILENT_DB, ramp_ms: 0.0 }), "layer 1 is off under an empty mask");
        assert!(!emits.iter().any(|e| matches!(e, LoopEmit::SetGain { request, .. } if *request == base)), "layer 0 is on");

        c.set_layer_active(1, true);
        assert_eq!(c.layer_mask(), 0b10);
        let emits = h.run(1100, false, |ctx, out| c.update(ctx, out));
        assert_eq!(emits, vec![LoopEmit::SetGain { request: upper, gain_db: 0.0, ramp_ms: 501.0 }]);
        assert!(h.run(1200, false, |ctx, out| c.update(ctx, out)).is_empty(), "a repeated refresh does not restart the fade");

        c.set_layer_mask(0);
        let emits = h.run(1300, false, |ctx, out| c.update(ctx, out));
        assert_eq!(emits, vec![LoopEmit::SetGain { request: upper, gain_db: SILENT_DB, ramp_ms: 251.0 }]);
    }

    #[test]
    fn reach_a_layer_waiting_for_markers_keeps_its_state_while_the_gate_is_closed() {
        let mut h = Harness::new();
        h.game = GameId::HaloReach;
        let mut c = LoopingSoundController::new(reach(layered(true)), 7);
        let emits = h.run(1000, false, |ctx, out| c.start(ctx, out));
        let upper = track_start(&emits, 1);
        c.set_layer_active(1, true);
        assert!(h.run(1100, false, |ctx, out| c.update(ctx, out)).is_empty(), "closed gate: prior state kept");
        c.stamp_marker(1, 40);
        c.set_marker_counter(40);
        let emits = h.run(1200, false, |ctx, out| c.update(ctx, out));
        assert_eq!(emits, vec![LoopEmit::SetGain { request: upper, gain_db: 0.0, ramp_ms: 501.0 }]);
    }

    #[test]
    fn synchronized_tracks_started_together_share_one_sync_group() {
        // sync-pcm.md: the session holds the group's first pieces until
        // every member is ready.
        let mut h = Harness::new();
        h.game = GameId::HaloReach;
        let lane = LoopTrack { r#in: None, out: None, ..track() };
        let mut def = (*reach(vec![lane.clone(), lane.clone()])).clone();
        def.flags.synchronize_tracks = true;
        let mut c = LoopingSoundController::new(Arc::new(def), 23);
        let emits = h.run(1000, false, |ctx, out| c.start(ctx, out));
        let (a, b) = (track_start(&emits, 0), track_start(&emits, 1));
        let group = c.sync_group(a);
        assert!(group.is_some());
        assert_eq!(group, c.sync_group(b));
        assert_eq!(group, Some(a.serial.min(b.serial) as u32));

        let mut plain = LoopingSoundController::new(reach(vec![lane.clone(), lane]), 23);
        let emits = h.run(1000, false, |ctx, out| plain.start(ctx, out));
        assert_eq!(plain.sync_group(track_start(&emits, 0)), None, "an unsynchronized loop has no group");
    }

    /// `path`'s sound with its `encoding` set (the pools index: mono 0,
    /// stereo 1).
    fn coded(h: &mut Harness, path: &str, encoding: u8) {
        let mut def = (**h.lookup.sounds.get(path).expect("a lookup sound")).clone();
        def.encoding = Some(encoding);
        h.lookup.sounds.insert(path.to_owned(), Arc::new(def));
    }

    fn starts(emits: &[LoopEmit]) -> Vec<(RequestId, Vec<PieceKind>)> {
        emits
            .iter()
            .filter_map(|e| match e {
                LoopEmit::Start { request, part: LoopPart::Track(0), pieces, .. } => Some((*request, kinds(pieces))),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn a_codec_change_drains_the_voice_and_starts_the_state_as_a_new_sound() {
        // research w9 g3:78: H3 `0x18017AA04` lets the current chunk play
        // out with no fade, then the next state starts as a new sound.
        let mut h = Harness::new();
        coded(&mut h, "in", 0);
        coded(&mut h, "body", 1);
        let mut c = LoopingSoundController::new(definition(vec![track()], Vec::new()), 7);
        let emits = h.run(1000, false, |ctx, out| c.start(ctx, out));
        let (first, kinds) = main_start(&emits);
        assert_eq!(kinds, vec![PieceKind::In], "the stereo body does not join the mono intro's voice");
        assert!(
            emits.iter().any(|e| matches!(e, LoopEmit::Release { request, fade_ms, .. } if *request == first && *fade_ms == 0.0)),
            "the intro drains with no fade even though the track has an out"
        );
        assert!(!c.is_finished());
        // Nothing starts while it drains, nor on the update it ends on.
        assert!(starts(&h.run(1500, false, |ctx, out| c.update(ctx, out))).is_empty());
        let ended = PlaybackFeedback::Ended { request: first, reason: SilenceReason::NaturalEnd, frame: 0 };
        assert!(starts(&h.run(2000, false, |ctx, out| c.feedback(&ended, ctx, out))).is_empty());
        assert!(starts(&h.run(2000, false, |ctx, out| c.update(ctx, out))).is_empty(), "not overlapped, not on the ending update");
        let emits = h.run(2001, false, |ctx, out| c.update(ctx, out));
        let started = starts(&emits);
        assert_eq!(started.len(), 1);
        assert_ne!(started[0].0, first, "a new request");
        assert!(!started[0].1.is_empty() && started[0].1.iter().all(|k| *k == PieceKind::Loop), "{:?}", started[0].1);
        assert_eq!(c.snapshot()[0].state, "loop");
        // The new sound fades back in (Ares `sound_inaudible_fade_back_in_time`).
        let fade = emits.iter().find_map(|e| match e {
            LoopEmit::Start { part: LoopPart::Track(0), pieces, .. } => Some(pieces[0].fade_in_ms),
            _ => None,
        });
        assert_eq!(fade, Some(LOOP_COMPONENT_FADE_BACK_IN_MS));
    }

    /// The track pieces each start of track 0 among `emits` carries.
    fn track_starts(emits: &[LoopEmit]) -> Vec<(RequestId, Vec<Piece>)> {
        emits
            .iter()
            .filter_map(|e| match e {
                LoopEmit::Start { request, part: LoopPart::Track(0), pieces, .. } => Some((*request, pieces.clone())),
                _ => None,
            })
            .collect()
    }

    fn alternate_track() -> LoopTrack {
        LoopTrack { alt_trans_in: Some("alt in".into()), alt_loop: Some("alt body".into()), alt_out: Some("alt out".into()), ..track() }
    }

    /// Ares `looping_sound_manager.cpp:720–812` / Reach `0x140273020`: a
    /// codec drain under the alternate restarts at `alt trans in` and walks
    /// on, so the new sound is the alternate body; the transition is not
    /// replayed.
    #[test]
    fn a_codec_restart_under_the_alternate_lands_on_the_alternate_body() {
        let mut h = Harness::new();
        coded(&mut h, "in", 0);
        coded(&mut h, "body", 1);
        let mut c = LoopingSoundController::new(definition(vec![alternate_track()], Vec::new()), 7);
        let (first, first_kinds) = main_start(&h.run(1000, false, |ctx, out| c.start(ctx, out)));
        assert_eq!(first_kinds, vec![PieceKind::In]);
        let ended = PlaybackFeedback::Ended { request: first, reason: SilenceReason::NaturalEnd, frame: 0 };
        h.run(2000, true, |ctx, out| c.feedback(&ended, ctx, out));
        let started = track_starts(&h.run(2001, true, |ctx, out| c.update(ctx, out)));
        assert_eq!(started.len(), 1);
        assert!(kinds(&started[0].1).iter().all(|k| *k == PieceKind::AltLoop), "{:?}", kinds(&started[0].1));
        assert_eq!(started[0].1[0].fade_in_ms, LOOP_COMPONENT_FADE_BACK_IN_MS);
    }

    /// A track voice admission took: the world stops it and the track
    /// starts a new sound at the next update, on the body (not `in`), with
    /// the fade-back-in; the lost voice's late feedback changes nothing.
    #[test]
    fn a_lost_voice_restarts_its_track_on_the_body() {
        let mut h = Harness::new();
        let mut c = LoopingSoundController::new(definition(vec![track()], Vec::new()), 7);
        let (first, kinds_first) = main_start(&h.run(1000, false, |ctx, out| c.start(ctx, out)));
        assert_eq!(kinds_first, vec![PieceKind::In, PieceKind::Loop]);
        assert_eq!(c.lose_voice(first), Some(0));
        assert_eq!(c.lose_voice(first), None, "already forgotten");
        assert_eq!(c.snapshot()[0].request, None);
        assert!(!c.is_finished(), "the track keeps its place");
        let started = track_starts(&h.run(1100, false, |ctx, out| c.update(ctx, out)));
        assert_eq!(started.len(), 1);
        assert_ne!(started[0].0, first, "a new request");
        assert!(kinds(&started[0].1).iter().all(|k| *k == PieceKind::Loop), "{:?}", kinds(&started[0].1));
        assert_eq!(started[0].1[0].fade_in_ms, LOOP_COMPONENT_FADE_BACK_IN_MS);
        assert_eq!(started[0].1[0].start_frame, 0, "chunk 0 of a new sound, not the elapsed phase");
        let ended = PlaybackFeedback::Ended { request: first, reason: SilenceReason::Cancelled, frame: 0 };
        assert!(h.run(1200, false, |ctx, out| c.feedback(&ended, ctx, out)).is_empty());
        assert!(track_starts(&h.run(1300, false, |ctx, out| c.update(ctx, out))).is_empty(), "one restart");

        // Under the alternate it restarts on the alternate body.
        let mut c = LoopingSoundController::new(definition(vec![alternate_track()], Vec::new()), 7);
        let (first, _) = main_start(&h.run(2000, true, |ctx, out| c.start(ctx, out)));
        assert_eq!(c.lose_voice(first), Some(0));
        let started = track_starts(&h.run(2100, true, |ctx, out| c.update(ctx, out)));
        assert_eq!(started.len(), 1);
        assert!(kinds(&started[0].1).iter().all(|k| *k == PieceKind::AltLoop), "{:?}", kinds(&started[0].1));

        // A stopped loop's voice is not restarted: it just ends.
        let mut c = LoopingSoundController::new(definition(vec![track()], Vec::new()), 7);
        let (first, _) = main_start(&h.run(3000, false, |ctx, out| c.start(ctx, out)));
        h.run(3100, false, |ctx, out| c.stop(LoopStop::Normal, ctx, out));
        assert_eq!(c.lose_voice(first), None);
    }

    /// Reach `don't apply random spatialization to details`
    /// (`reach_tag_test` `0x14026F6A0`: loop flags `0x200` takes the global
    /// zero vector and skips `0x14026F9D0`): the detail plays at the loop's
    /// point and its offset draws are not made. Without the flag the same
    /// detail draws its distance (and, nonzero, its angles).
    #[test]
    fn reach_details_without_random_spatialization_draw_no_offset() {
        let fire = |dont_apply: bool, distance_bounds: (f32, f32)| {
            let mut h = Harness::new();
            h.game = GameId::HaloReach;
            let detail = LoopDetail { sound: Some("detail".into()), period_bounds: (1.0, 1.0), distance_bounds, pitch_bounds: (0.1, 0.4), yaw_bounds: (0.5, 1.5), ..LoopDetail::default() };
            let mut def = (*definition(Vec::new(), vec![detail])).clone();
            def.game = GameId::HaloReach;
            def.flags.dont_apply_random_spatialization_to_details = dont_apply;
            let mut c = LoopingSoundController::new(Arc::new(def), 7);
            h.run(1000, false, |ctx, out| c.start(ctx, out));
            let emits = h.run(2001, false, |ctx, out| c.update(ctx, out));
            let offset = emits
                .iter()
                .find_map(|e| match e {
                    LoopEmit::Start { part: LoopPart::Detail(0), offset, .. } => *offset,
                    _ => None,
                })
                .expect("the detail fires");
            (offset, c.random)
        };
        let (flagged, flagged_random) = fire(true, (2.0, 4.0));
        assert_eq!(flagged, [0.0; 3], "no random offset");
        let (_, flagged_zero_random) = fire(true, (0.0, 0.0));
        assert_eq!(flagged_random, flagged_zero_random, "the bounds are never read: no offset draws");
        let (plain, plain_random) = fire(false, (2.0, 4.0));
        assert_ne!(plain, [0.0; 3], "without the flag the detail is offset");
        let (_, plain_zero_random) = fire(false, (0.0, 0.0));
        assert_ne!(plain_zero_random, flagged_zero_random, "without the flag a zero distance still takes its distance draw");
        assert_ne!(plain_random, flagged_random);
    }

    /// research w9 g4:151: a Reach detail's impulse selects its promotion
    /// rule (`0x140271BB0` → `0x1400CB8D0` → `0x1400CAA40`); the rule goes
    /// out with the start, and a suppressed request keeps the detail's
    /// deadline (rescheduled only on a start or status 1) while its timers
    /// are counted.
    #[test]
    fn a_reach_detail_is_promoted_and_a_suppressed_one_retries() {
        use crate::sound::sound_definitions::PromotionRule;
        let mut h = Harness::new();
        h.game = GameId::HaloReach;
        let mut def = (**h.lookup.sounds.get("detail").expect("detail")).clone();
        def.promotion_rules = vec![
            PromotionRule { pitch_range: Some(0), maximum_playing_count: 1, suppression_time_s: 0.1, threshold_ms: 250, increment_ms: 100 },
            PromotionRule { pitch_range: Some(0), maximum_playing_count: 0, suppression_time_s: 0.1, threshold_ms: 0, increment_ms: 100 },
        ];
        h.lookup.sounds.insert("detail".to_owned(), Arc::new(def));
        let detail = LoopDetail { name: "d".into(), sound: Some("detail".into()), period_bounds: (0.01, 0.01), ..LoopDetail::default() };
        let mut c = LoopingSoundController::new(definition(Vec::new(), vec![detail]), 7);
        h.run(1000, false, |ctx, out| c.start(ctx, out));
        let rule = |emits: &[LoopEmit]| emits.iter().find_map(|e| if let LoopEmit::Start { part: LoopPart::Detail(0), promotion_rule, .. } = e { Some(*promotion_rule) } else { None });
        // 1011: timer 0 → 100 < 250: rule 0, suppression until 1111.
        let first = h.run(1011, false, |ctx, out| c.update(ctx, out));
        assert_eq!(rule(&first), Some(0));
        assert_eq!(h.promotions.get("detail").map(|p| (p.active, p.timeout_ms)), Some((0, 1111)));
        // 1022: 89 + 100 = 189 < 250: rule 0 again, suppressed.
        let second = h.run(1022, false, |ctx, out| c.update(ctx, out));
        assert_eq!(rule(&second), None);
        assert!(second.iter().any(|e| matches!(e, LoopEmit::Silent { part: LoopPart::Detail(0), reason: SilenceReason::GameLimit, .. })), "{second:?}");
        // 1023: the deadline stayed; 188 + 100 ≥ 250 carries into rule 1.
        let third = h.run(1023, false, |ctx, out| c.update(ctx, out));
        assert_eq!(rule(&third), Some(1));
        // Other titles select nothing.
        let mut h = Harness::new();
        let detail = LoopDetail { sound: Some("detail".into()), period_bounds: (0.01, 0.01), ..LoopDetail::default() };
        let mut c = LoopingSoundController::new(definition(Vec::new(), vec![detail]), 7);
        h.run(1000, false, |ctx, out| c.start(ctx, out));
        assert_eq!(rule(&h.run(1011, false, |ctx, out| c.update(ctx, out))), Some(-1));
        assert!(h.promotions.is_empty());
    }

    #[test]
    fn matching_codecs_and_older_titles_stay_on_one_voice() {
        for (game, enc_body) in [(GameId::Halo3, 0u8), (GameId::Halo2, 1)] {
            let mut h = Harness::new();
            h.game = game;
            coded(&mut h, "in", 0);
            coded(&mut h, "body", enc_body);
            let mut c = LoopingSoundController::new(definition(vec![track()], Vec::new()), 7);
            let emits = h.run(1000, false, |ctx, out| c.start(ctx, out));
            assert_eq!(main_start(&emits).1, vec![PieceKind::In, PieceKind::Loop], "{game:?}");
            assert!(!emits.iter().any(|e| matches!(e, LoopEmit::Release { .. })), "{game:?}");
        }
        // An unread encoding never mismatches.
        let mut h = Harness::new();
        coded(&mut h, "in", 0);
        let mut c = LoopingSoundController::new(definition(vec![track()], Vec::new()), 7);
        assert_eq!(main_start(&h.run(1000, false, |ctx, out| c.start(ctx, out))).1, vec![PieceKind::In, PieceKind::Loop]);
    }

    #[test]
    fn a_compression_change_alone_is_a_codec_mismatch() {
        let mut a = SoundDefinition::empty("a", GameId::Halo3);
        a.encoding = Some(0);
        a.compression = Some(6);
        let mut b = a.clone();
        assert!(!codec_mismatch(GameId::Halo3, &a, &b));
        b.compression = Some(7);
        assert!(codec_mismatch(GameId::Halo3, &a, &b));
        b.compression = None;
        assert!(!codec_mismatch(GameId::Halo3, &a, &b), "an unread compression does not count");
        b.compression = Some(7);
        assert!(!codec_mismatch(GameId::Halo2, &a, &b));
    }

    #[test]
    fn a_stop_in_another_codec_plays_after_the_body_drains() {
        let mut h = Harness::new();
        h.game = GameId::HaloReach;
        coded(&mut h, "in", 0);
        coded(&mut h, "body", 0);
        coded(&mut h, "out", 1);
        let mut c = LoopingSoundController::new(definition(vec![track()], Vec::new()), 7);
        let emits = h.run(1000, false, |ctx, out| c.start(ctx, out));
        let (body, _) = main_start(&emits);
        let emits = h.run(1500, false, |ctx, out| c.stop(LoopStop::Normal, ctx, out));
        match emits.as_slice() {
            [LoopEmit::Queue { request: q, mode: QueueMode::AfterCurrent, pieces, .. }, LoopEmit::Release { request: r, fade_ms, .. }] => {
                assert_eq!((*q, *r, *fade_ms), (body, body, 0.0));
                assert!(pieces.is_empty(), "the out does not join the voice");
            }
            other => panic!("unexpected stop: {other:?}"),
        }
        let ended = PlaybackFeedback::Ended { request: body, reason: SilenceReason::NaturalEnd, frame: 0 };
        h.run(2000, false, |ctx, out| c.feedback(&ended, ctx, out));
        let started = starts(&h.run(2010, false, |ctx, out| c.update(ctx, out)));
        assert_eq!(started.len(), 1);
        assert_ne!(started[0].0, body);
        assert_eq!(started[0].1, vec![PieceKind::Out]);
        let out_ended = PlaybackFeedback::Ended { request: started[0].0, reason: SilenceReason::NaturalEnd, frame: 0 };
        h.run(3000, false, |ctx, out| c.feedback(&out_ended, ctx, out));
        assert!(c.is_finished());
    }

    #[test]
    fn a_stop_while_draining_plays_its_out_as_the_new_sound() {
        let mut h = Harness::new();
        coded(&mut h, "in", 0);
        coded(&mut h, "body", 1);
        let mut c = LoopingSoundController::new(definition(vec![track()], Vec::new()), 7);
        let (first, _) = main_start(&h.run(1000, false, |ctx, out| c.start(ctx, out)));
        // The intro is draining: the stop adds nothing to its queue.
        let emits = h.run(1200, false, |ctx, out| c.stop(LoopStop::Normal, ctx, out));
        assert!(!emits.iter().any(|e| matches!(e, LoopEmit::Queue { .. } | LoopEmit::Start { .. })), "{emits:?}");
        let ended = PlaybackFeedback::Ended { request: first, reason: SilenceReason::NaturalEnd, frame: 0 };
        h.run(2000, false, |ctx, out| c.feedback(&ended, ctx, out));
        let started = starts(&h.run(2001, false, |ctx, out| c.update(ctx, out)));
        assert_eq!(started.iter().map(|s| s.1.clone()).collect::<Vec<_>>(), vec![vec![PieceKind::Out]], "the stop, not the body");
        // A forced stop while draining cancels the restart.
        let mut c = LoopingSoundController::new(definition(vec![track()], Vec::new()), 7);
        let (first, _) = main_start(&h.run(3000, false, |ctx, out| c.start(ctx, out)));
        h.run(3100, false, |ctx, out| c.stop(LoopStop::Immediate, ctx, out));
        let ended = PlaybackFeedback::Ended { request: first, reason: SilenceReason::Cancelled, frame: 0 };
        h.run(3200, false, |ctx, out| c.feedback(&ended, ctx, out));
        assert!(starts(&h.run(3300, false, |ctx, out| c.update(ctx, out))).is_empty());
        assert!(c.is_finished());
    }

    /// A sound whose pieces each last `ms` milliseconds (a bank-style
    /// sound: frame counts and the tag's sample rate).
    fn timed_sound(path: &str, base: u64, ms: u32) -> Arc<SoundDefinition> {
        let mut def = (*sound(path, base, 3)).clone();
        def.sample_rate = Some(48_000);
        for p in &mut def.pitch_ranges[0].permutations {
            p.sample_count = Some(48 * u64::from(ms));
        }
        Arc::new(def)
    }

    /// h2-starve.md: refill from queued time, not a piece count. With
    /// 100 ms pieces and the default 250 ms ahead, the start queues `in`
    /// and two bodies (300 ms) where two pieces would cover only 200 ms;
    /// pieces of unknown length keep the `queue_depth` count
    /// (`start_queues_in_then_loop`).
    #[test]
    fn the_queue_covers_queue_ahead_ms_of_known_lengths() {
        let mut h = Harness::new();
        for (path, base) in [("in", 100), ("body", 200), ("out", 300)] {
            h.lookup.sounds.insert(path.to_owned(), timed_sound(path, base, 100));
        }
        assert_eq!(h.settings.queue_ahead_ms, 250.0);
        let mut c = LoopingSoundController::new(definition(vec![track()], Vec::new()), 7);
        let emits = h.run(1000, false, |ctx, out| c.start(ctx, out));
        let (_, kinds) = main_start(&emits);
        assert_eq!(kinds, vec![PieceKind::In, PieceKind::Loop, PieceKind::Loop]);
        // 2.5 s pieces: the intro alone covers the window before anything
        // plays; once it starts playing it is no longer coverage, so the
        // body is queued behind it at once (not when it ends: a long piece
        // counted as its own coverage left the voice dry at every seam).
        let mut h = Harness::new();
        for (path, base) in [("in", 100), ("body", 200), ("out", 300)] {
            h.lookup.sounds.insert(path.to_owned(), timed_sound(path, base, 2500));
        }
        let mut c = LoopingSoundController::new(definition(vec![track()], Vec::new()), 7);
        let emits = h.run(1000, false, |ctx, out| c.start(ctx, out));
        let (request, kinds) = main_start(&emits);
        assert_eq!(kinds, vec![PieceKind::In], "250 ms already covered by the 2.5 s intro");
        let started = PlaybackFeedback::PieceStarted { request, generation: QueueGeneration(0), seq: 0, frame: 0 };
        let emits = h.run(1005, false, |ctx, out| c.feedback(&started, ctx, out));
        let queued: Vec<PieceKind> = emits.iter().filter_map(|e| if let LoopEmit::Queue { mode: QueueMode::Append, pieces, .. } = e { Some(pieces.iter().map(|p| p.kind)) } else { None }).flatten().collect();
        assert_eq!(queued, vec![PieceKind::Loop], "the body follows the playing intro");
        // Each body piece that starts queues the next.
        let next = PlaybackFeedback::PieceStarted { request, generation: QueueGeneration(0), seq: 1, frame: 0 };
        let emits = h.run(3500, false, |ctx, out| c.feedback(&next, ctx, out));
        assert!(emits.iter().any(|e| matches!(e, LoopEmit::Queue { mode: QueueMode::Append, pieces, .. } if pieces.iter().all(|p| p.kind == PieceKind::Loop) && !pieces.is_empty())), "{emits:?}");
    }

    /// h2-starve.md: an underrun keeps the selection: the queued pieces
    /// stay counted (only `Unplayed` or consumed pieces leave) and nothing
    /// new is drawn while they still cover the window.
    #[test]
    fn an_underrun_keeps_the_queued_selection() {
        let mut h = Harness::new();
        for (path, base) in [("in", 100), ("body", 200), ("out", 300)] {
            h.lookup.sounds.insert(path.to_owned(), timed_sound(path, base, 100));
        }
        let mut c = LoopingSoundController::new(definition(vec![track()], Vec::new()), 7);
        let emits = h.run(1000, false, |ctx, out| c.start(ctx, out));
        let (request, _) = main_start(&emits);
        let before = c.snapshot()[0].queued;
        let starved = PlaybackFeedback::Starved { request, frame: 0 };
        let emits = h.run(1050, false, |ctx, out| c.feedback(&starved, ctx, out));
        assert!(!emits.iter().any(|e| matches!(e, LoopEmit::Queue { .. })), "no redraw: {emits:?}");
        assert_eq!(c.snapshot()[0].queued, before);
        // The pieces the session says it never played leave; the queue
        // is topped up again.
        let unplayed = PlaybackFeedback::Unplayed { request, generation: QueueGeneration(0), seqs: vec![1, 2] };
        let emits = h.run(1060, false, |ctx, out| c.feedback(&unplayed, ctx, out));
        assert!(emits.iter().any(|e| matches!(e, LoopEmit::Queue { .. })), "{emits:?}");
    }

    /// h2-layers.md "result 2 left them overdue and they retried at
    /// 1,002 ms" (H2 `0x4F2830`): a detail the world refused keeps the
    /// deadline it fired at and fires again at the next update; one that
    /// played is rescheduled.
    #[test]
    fn a_refused_detail_stays_overdue() {
        let detail = LoopDetail { sound: Some("detail".into()), period_bounds: (5.0, 12.0), flags: DetailFlags { start_immediately_with_loop: true, ..DetailFlags::default() }, ..LoopDetail::default() };
        let mut h = Harness::new();
        let mut c = LoopingSoundController::new(definition(Vec::new(), vec![detail]), 7);
        h.run(1000, false, |ctx, out| c.start(ctx, out));
        let detail_starts = |emits: &[LoopEmit]| emits.iter().filter_map(|e| if let LoopEmit::Start { request, part: LoopPart::Detail(0), .. } = e { Some(*request) } else { None }).collect::<Vec<_>>();
        let fired = detail_starts(&h.run(1001, false, |ctx, out| c.update(ctx, out)));
        assert_eq!(fired.len(), 1);
        assert!(c.details[0].deadline_ms.is_some_and(|d| d > 1001), "rescheduled at emission");
        assert!(c.detail_refused(fired[0]));
        assert_eq!(c.details[0].deadline_ms, Some(1000), "the expired deadline is restored");
        assert!(!c.owns(fired[0]), "the refused start is no longer the detail's voice");
        assert!(!c.detail_refused(fired[0]), "consumed once");
        let again = detail_starts(&h.run(1002, false, |ctx, out| c.update(ctx, out)));
        assert_eq!(again.len(), 1, "retried at the next update");
        assert!(c.details[0].deadline_ms.is_some_and(|d| d > 1002));
    }

    /// The eight `spacestation_bigroom` detail rows of h2-layers.md
    /// "Spacestation": periods (s), and whether the row has `start
    /// immediately with loop`.
    const SPACESTATION_ROWS: [((f32, f32), bool); 8] =
        [((5.0, 12.0), false), ((15.0, 35.0), false), ((5.0, 25.0), false), ((5.0, 25.0), true), ((7.0, 25.0), true), ((7.0, 25.0), false), ((7.0, 18.0), false), ((5.0, 15.0), true)];

    /// h2-layers.md "Spacestation", seed 123, clock 1,000 ms: the initial
    /// deadlines of the eight rows (an immediate row takes the clock and
    /// draws no period; the others draw in row order from the world
    /// stream).
    #[test]
    fn h2_spacestation_initial_deadlines_match_the_native_table() {
        let details: Vec<LoopDetail> = SPACESTATION_ROWS
            .iter()
            .map(|&(period_bounds, immediate)| LoopDetail { sound: Some("detail".into()), period_bounds, flags: DetailFlags { start_immediately_with_loop: immediate, ..DetailFlags::default() }, ..LoopDetail::default() })
            .collect();
        let mut c = LoopingSoundController::new(definition(Vec::new(), details), 7);
        let mut world = SoundRandom(123);
        let lookup = lookup();
        let mut requests = RequestAllocator::new(WorldId::default());
        let settings = SoundSettings::default();
        let mut ctx = LoopContext {
            game: GameId::Halo2,
            now: TickTime::at(Tick(1000)),
            tick_rate: 1000.0,
            scale: 1.0,
            alternate: false,
            sounds: &lookup,
            requests: &mut requests,
            settings: &settings,
            shared_histories: None,
            shared_random: Some(&mut world),
            promotions: None,
            track_sound_gate: None,
        };
        let mut out = Vec::new();
        c.start(&mut ctx, &mut out);
        let due: Vec<Option<i64>> = c.details.iter().map(|d| d.deadline_ms).collect();
        let want = [7_986, 24_702, 6_773, 1_000, 1_000, 11_975, 11_953, 1_000];
        assert_eq!(due, want.iter().map(|&d| Some(d)).collect::<Vec<_>>());
    }

    /// A detail row's (distance bounds, period bounds), as the reference
    /// model reads them.
    type DetailRow = ((f32, f32), (f32, f32));

    /// One detail pass of the reference model (`verify_h2_layers.py`
    /// `step`): every row strictly past its deadline, in row order, draws
    /// its distance, the two angles when the distance is not zero, then
    /// `impulse` draws, then its next period. Returns the rows fired.
    fn reference_pass(now: i64, rows: &[DetailRow], due: &mut [i64], random: &mut SoundRandom, impulse: &dyn Fn(&mut SoundRandom) -> bool) -> Vec<usize> {
        let mut fired = Vec::new();
        for (i, &(period, distance)) in rows.iter().enumerate() {
            if due[i] >= now {
                continue;
            }
            let radius = random.range(distance.0, distance.1);
            if radius != 0.0 {
                random.real();
                random.real();
            }
            if impulse(random) {
                fired.push(i);
            }
            due[i] = (random.range(period.0, period.1) * 1000.0 + now as f32) as i64;
        }
        fired
    }

    /// The game's draws for an accepted Halo 2 detail impulse on one
    /// stream (`halo2_tag_test`): the sound-level skip (`0x42E9F0`,
    /// `sound_manager.cpp:1641`; a skipped impulse is status 1, rescheduled
    /// without a sound), the gain variance (`0x42FBA0` → `0x42ACB0`,
    /// `sound_manager_internals.h:518`), the pitch (`:527`), then the
    /// permutation choice (`0x4E82D0` → `0x4E8520`; for one permutation
    /// the selector's slot and skip-test draws, `select_classic`
    /// **[traced: `0x4E82D0` takes the pitch range's queued permutation
    /// (`0x4E65F0`, byte `+7`) without a draw only when one is set; else
    /// `0x4E8520` draws `random_range` (`sound_definitions.cpp:4653`) then
    /// `real_random` (`:4673`) per try and stops on the first try whose
    /// real is at least the skip fraction: one of each for a single
    /// permutation with no skip fraction]**).
    fn native_impulse_draws(random: &mut SoundRandom) -> bool {
        if random.real() <= 0.0 {
            return false;
        }
        random.real();
        random.range(0.0, 0.0);
        random.slot(1);
        random.real();
        true
    }

    /// A one-permutation Halo 2 detail sound with a recording.
    fn h2_detail_sound() -> Arc<SoundDefinition> {
        let mut def = (*sound("detail", 700, 1)).clone();
        def.game = GameId::Halo2;
        Arc::new(def)
    }

    /// Drive `c` (lent `random`, Halo 2) through the reference's update
    /// times and check each pass against [`reference_pass`] with the
    /// game's impulse draws.
    fn check_detail_sequence(c: &mut LoopingSoundController, rows: &[DetailRow], immediate: &[bool], until: i64) -> usize {
        let mut lookup = lookup();
        for detail in &c.definition.details {
            if let Some(path) = &detail.sound {
                lookup.sounds.insert(path.clone(), h2_detail_sound());
            }
        }
        let mut requests = RequestAllocator::new(WorldId::default());
        let settings = SoundSettings::default();
        let mut world = SoundRandom(123);
        let mut expected = SoundRandom(123);
        let mut due: Vec<i64> = rows.iter().zip(immediate).map(|(&(period, _), &now_flag)| if now_flag { 1000 } else { (expected.range(period.0, period.1) * 1000.0 + 1000.0) as i64 }).collect();
        let mut run = |c: &mut LoopingSoundController, ms: i64, start: bool| {
            let mut ctx = LoopContext {
                game: GameId::Halo2,
                now: TickTime::at(Tick(ms as u64)),
                tick_rate: 1000.0,
                scale: 1.0,
                alternate: false,
                sounds: &lookup,
                requests: &mut requests,
                settings: &settings,
                shared_histories: None,
                shared_random: Some(&mut world),
                promotions: None,
                track_sound_gate: None,
            };
            let mut out = Vec::new();
            if start {
                c.start(&mut ctx, &mut out);
            } else {
                c.update(&mut ctx, &mut out);
            }
            out.iter().filter_map(|e| if let LoopEmit::Start { part: LoopPart::Detail(d), .. } = e { Some(usize::from(*d)) } else { None }).collect::<Vec<_>>()
        };
        run(c, 1000, true);
        assert_eq!(c.details.iter().map(|d| d.deadline_ms).collect::<Vec<_>>(), due.iter().map(|&d| Some(d)).collect::<Vec<_>>(), "initial deadlines");
        let mut emissions = 0;
        let mut times = vec![1000, 1001];
        loop {
            for now in times.drain(..) {
                let want = reference_pass(now, rows, &mut due, &mut expected, &native_impulse_draws);
                let got = run(c, now, false);
                assert_eq!(got, want, "rows fired at {now} ms");
                assert_eq!(c.details.iter().map(|d| d.deadline_ms).collect::<Vec<_>>(), due.iter().map(|&d| Some(d)).collect::<Vec<_>>(), "deadlines after {now} ms");
                emissions += got.len();
            }
            let t = *due.iter().min().expect("rows");
            if t >= until {
                break;
            }
            times = vec![t, t + 1];
        }
        emissions
    }

    /// The controller's Halo 2 detail stream follows the game's draw
    /// order ([`SoundRules::shared_random`]): distance, angles, the
    /// impulse's skip, gain, pitch and permutation draws, then the period,
    /// row by row on one world stream (synthetic distance bounds; the kit
    /// fixture `kit_h2_spacestation_detail_sequence` uses the authored
    /// ones).
    #[test]
    fn the_h2_detail_stream_follows_the_native_draw_order() {
        let rows: Vec<((f32, f32), (f32, f32))> = SPACESTATION_ROWS.iter().enumerate().map(|(i, &(p, _))| (p, if i == 2 { (0.0, 0.0) } else { (2.0, 6.0) })).collect();
        let immediate: Vec<bool> = SPACESTATION_ROWS.iter().map(|&(_, f)| f).collect();
        let details: Vec<LoopDetail> = rows
            .iter()
            .zip(&immediate)
            .map(|(&(period_bounds, distance_bounds), &now)| LoopDetail { sound: Some("detail".into()), period_bounds, distance_bounds, flags: DetailFlags { start_immediately_with_loop: now, ..DetailFlags::default() }, ..LoopDetail::default() })
            .collect();
        let mut c = LoopingSoundController::new(definition(Vec::new(), details), 7);
        let emissions = check_detail_sequence(&mut c, &rows, &immediate, 30_000);
        assert!(emissions >= 8, "{emissions}");
    }

    /// h2-layers.md "Spacestation" on the authored `spacestation_bigroom`
    /// rows (H2EK): the research's harness sequence (its stubbed skip, gain
    /// and permutation draws left out) reproduces the table, rows 3, 4 and
    /// 7 firing at 1,001 ms with next deadlines 18,960 / 21,820 / 7,814,
    /// and 18 emissions through 30,000 ms with every row firing; the
    /// controller then follows the game's full draw order on the same rows.
    #[test]
    fn kit_h2_spacestation_detail_sequence() {
        let game = GameId::Halo2;
        let Some(kit) = crate::tag_files::test_kits::kit(game) else { return };
        let tags = kit.tags();
        let path = "sound\\ambience\\spacestation\\spacestation_bigroom\\spacestation_bigroom";
        if !tags.exists((b"lsnd", path)) {
            eprintln!("skip: {path} is not in the Halo 2 kit");
            return;
        }
        let read = tags.runtime::<LoopingSoundDefinition>((b"lsnd", path), &()).expect("the loop reads");
        assert_eq!(read.details.len(), 8);
        for (detail, &(period, immediate)) in read.details.iter().zip(&SPACESTATION_ROWS) {
            assert_eq!(detail.period_bounds, period, "{}", detail.name);
            assert_eq!(detail.flags.start_immediately_with_loop, immediate, "{}", detail.name);
            assert_eq!((detail.yaw_bounds, detail.pitch_bounds), ((0.0, 0.0), (0.0, 0.0)), "the research checked zero angle ranges");
        }
        let rows: Vec<((f32, f32), (f32, f32))> = read.details.iter().map(|d| (d.period_bounds, d.distance_bounds)).collect();
        let immediate: Vec<bool> = read.details.iter().map(|d| d.flags.start_immediately_with_loop).collect();

        // The research's harness: one pitch draw per accepted impulse.
        let mut random = SoundRandom(123);
        let mut due: Vec<i64> = rows.iter().zip(&immediate).map(|(&(p, _), &now)| if now { 1000 } else { (random.range(p.0, p.1) * 1000.0 + 1000.0) as i64 }).collect();
        assert_eq!(due, vec![7_986, 24_702, 6_773, 1_000, 1_000, 11_975, 11_953, 1_000]);
        let harness = |r: &mut SoundRandom| {
            r.range(0.0, 0.0);
            true
        };
        assert!(reference_pass(1000, &rows, &mut due, &mut random, &harness).is_empty(), "deadline < clock: nothing at 1,000 ms");
        let mut fired = reference_pass(1001, &rows, &mut due, &mut random, &harness);
        assert_eq!(fired, vec![3, 4, 7]);
        assert_eq!(due, vec![7_986, 24_702, 6_773, 18_960, 21_820, 11_975, 11_953, 7_814]);
        loop {
            let t = due.iter().copied().min().expect("rows");
            if t >= 30_000 {
                break;
            }
            assert!(reference_pass(t, &rows, &mut due, &mut random, &harness).is_empty());
            fired.extend(reference_pass(t + 1, &rows, &mut due, &mut random, &harness));
        }
        assert_eq!(fired.len(), 18, "{fired:?}");
        assert!((0..8).all(|row| fired.contains(&row)), "every row fired");

        // The controller on the authored rows, with the game's draws.
        let mut def = (*read).clone();
        def.tracks.clear();
        def.remastered = None;
        def.game = game;
        let mut c = LoopingSoundController::new(Arc::new(def), 7);
        let emissions = check_detail_sequence(&mut c, &rows, &immediate, 30_000);
        eprintln!("spacestation_bigroom: {emissions} emissions through 30 s with the game's full draws");
    }

    /// reach-timing.md "M30": a 20–40 s detail, seed 17, clock 1,000 ms:
    /// the first deadline is 25,852 ms; a start at 25,853 ms schedules the
    /// next at `int(duration + period + now)`, the duration the
    /// permutation's scheduling frames over 48 kHz at zero pitch: 92,006 /
    /// 92,599 / 76,452 / 77,001 relative to the end, 62,263 ignoring the
    /// playback time (`0x140270A20`, `0x140263D00`). The native harness
    /// supplied the impulse (no stream draw between the two periods), so the
    /// next period is the stream's second draw here too. Frame counts are
    /// the bank's: the scheduling rows differ by 0, 1, 0 and 1 (reach-rows.md),
    /// within the truncation.
    #[test]
    fn reach_m30_detail_deadlines_match_the_native_table() {
        let mut detail_sound = SoundDefinition::empty("detailtrack", GameId::HaloReach);
        detail_sound.sample_rate = Some(48_000);
        let frames = [1_427_635u64, 1_456_131, 681_047, 707_406];
        detail_sound.pitch_ranges.push(SoundPitchRange {
            name: String::new(),
            natural_pitch: 0.0,
            bend_bounds: (0.0, 0.0),
            max_gain_pitch_bounds: (0.0, 0.0),
            playback_bend_bounds: (0.0, 0.0),
            actual_permutation_count: 4,
            permutations: frames
                .iter()
                .enumerate()
                .map(|(i, &f)| SoundPermutation { name: ["boy1", "boy2", "lowmen1", "lowmen2"][i].to_owned(), skip: SkipFraction::Fixed(0.0), gain_db: 0.0, media: Some(MediaId(900 + i as u64)), next_piece: None, sample_count: Some(f), language_sample_counts: Vec::new() })
                .collect(),
        });
        let piece = |permutation: u16| Piece { seq: 0, media: MediaId(900 + u64::from(permutation)), kind: PieceKind::Detail, gain_db: 0.0, pitch_cents: 0.0, fade_in_ms: 0.0, overlap_ms: 0.0, start_frame: 0, choice: crate::sound::sound_commands::PieceChoice { pitch_range: 0, permutation, note: String::new() } };
        let request = RequestId { world: WorldId::default(), serial: 1 };
        for (permutation, (from_end, ignoring)) in [(92_006, 62_263), (92_599, 62_263), (76_452, 62_263), (77_001, 62_263)].into_iter().enumerate() {
            for (mode, want) in [(DetailPeriod::FromEndOfPlayback, from_end), (DetailPeriod::IgnorePlaybackTime, ignoring)] {
                let detail = LoopDetail { sound: Some("detailtrack".into()), period_bounds: (20.0, 40.0), period: mode, ..LoopDetail::default() };
                let mut def = (*definition(Vec::new(), vec![detail.clone()])).clone();
                def.game = GameId::HaloReach;
                let mut c = LoopingSoundController::new(Arc::new(def), 7);
                c.random = SoundRandom(17);
                let mut h = Harness::new();
                h.game = GameId::HaloReach;
                h.run(1000, false, |ctx, out| c.start(ctx, out));
                assert_eq!(c.details[0].deadline_ms, Some(25_852), "the first deadline");
                let duration = piece_duration_ms(&detail_sound, &piece(permutation as u16));
                c.reschedule(0, &detail, (20.0, 40.0), Some((request, duration)), 25_853, None);
                assert_eq!(c.details[0].deadline_ms, Some(want), "permutation {permutation}, {mode:?}");
            }
        }
    }

    /// reach-unequal.md "Fixture and clock": M60
    /// `sword_base_int_small_half_ext.sound_looping` sets `synchronize tracks`
    /// and has two primary loops, no intros and no layers, both quad 48 kHz
    /// `ambient_nature` with no skip fraction. Served frames per permutation
    /// in runtime order (zero based): interior `_01`, `_02`, `_03`;
    /// exterior `lp1` … `lp5`.
    const SWORD_BASE_INTERIOR_FRAMES: [u64; 3] = [207_307, 230_713, 205_078];
    const SWORD_BASE_EXTERIOR_FRAMES: [u64; 5] = [373_024, 720_766, 648_320, 332_900, 466_647];

    /// A Reach sound whose permutations play `frames` each at 48 kHz (the
    /// scheduling count, [`SoundPermutation::sample_count`]).
    fn framed_sound(path: &str, base: u64, frames: &[u64]) -> Arc<SoundDefinition> {
        let mut def = SoundDefinition::empty(path, GameId::HaloReach);
        def.sample_rate = Some(48_000);
        let count = u16::try_from(frames.len()).expect("a few permutations");
        def.pitch_ranges.push(SoundPitchRange {
            name: String::new(),
            natural_pitch: 0.0,
            bend_bounds: (0.0, 0.0),
            max_gain_pitch_bounds: (0.0, 0.0),
            playback_bend_bounds: (0.0, 0.0),
            actual_permutation_count: count,
            permutations: frames
                .iter()
                .enumerate()
                .map(|(i, &f)| SoundPermutation { name: format!("p{i}"), skip: SkipFraction::Fixed(0.0), gain_db: 0.0, media: Some(MediaId(base + i as u64)), next_piece: None, sample_count: Some(f), language_sample_counts: Vec::new() })
                .collect(),
        });
        Arc::new(def)
    }

    /// The Sword Base half-exterior loop (`synchronize tracks`, two
    /// body-only tracks) over `interior` / `exterior`, in a Reach harness
    /// whose lookup has the interior and, when `exterior_present`, the
    /// exterior; each track's generator is the owner seed `seed` itself, as
    /// the native harness supplies it (`0x14027caf0` gives both tracks the
    /// same seed; reach-rows.md "Why Boneyard tracks pair").
    fn sword_base(seed: u32, exterior_present: bool) -> (Harness, LoopingSoundController) {
        let mut h = Harness::new();
        h.game = GameId::HaloReach;
        h.lookup.sounds.insert("interior".into(), framed_sound("interior", 1_000, &SWORD_BASE_INTERIOR_FRAMES));
        if exterior_present {
            h.lookup.sounds.insert("exterior".into(), framed_sound("exterior", 2_000, &SWORD_BASE_EXTERIOR_FRAMES));
        }
        let lane = |name: &str, sound: &str| LoopTrack { name: name.to_owned(), r#loop: Some(sound.into()), ..LoopTrack::default() };
        let mut def = (*definition(vec![lane("interior", "interior"), lane("exterior", "exterior")], Vec::new())).clone();
        def.game = GameId::HaloReach;
        def.flags.synchronize_tracks = true;
        let mut c = LoopingSoundController::new(Arc::new(def), seed);
        for rt in &mut c.tracks {
            rt.random = Some(SoundRandom(seed));
        }
        (h, c)
    }

    /// Each track's permutations in the order its main start queued them.
    fn track_permutations(emits: &[LoopEmit], t: u16) -> Vec<u16> {
        emits
            .iter()
            .filter_map(|e| match e {
                LoopEmit::Start { part: LoopPart::Track(track), pieces, .. } if *track == t => Some(pieces.iter().map(|p| p.choice.permutation).collect::<Vec<_>>()),
                _ => None,
            })
            .flatten()
            .collect()
    }

    /// The frame (from the common origin) at which each piece of a track
    /// ends: the running sum of the served frames (reach-unequal.md: "The
    /// harness services the earliest page end on a common frame clock at
    /// nominal pitch").
    fn wrap_frames(permutations: &[u16], frames: &[u64]) -> Vec<u64> {
        permutations
            .iter()
            .scan(0u64, |end, &p| {
                *end += frames[usize::from(p)];
                Some(*end)
            })
            .collect()
    }

    /// reach-unequal.md "Fixture and clock", seed 23: the interior goes
    /// 1 → 2 at frame 230,713, 2 → 0 at 435,791, then 0 → 2 at 643,098; the
    /// exterior stays at 1 until 720,766. The other two seeds' first ends:
    /// 12,345 → 207,307 / 373,024; 703,710 → 230,713 / 648,320. The native
    /// path (`0x140274b2b` … `0x140275039`, selection `0x1402644c0`) draws
    /// one pitch step at a track's start, then slots by the high 16 bits
    /// retrying played indices, then one skip draw even at zero skip; a wrap
    /// draws no pitch, and an exhausted mask resets keeping the previous
    /// index (reach-rows.md). The controller queues ahead far enough here
    /// that every wrap up to 643,098 is drawn at the start: each track
    /// draws from its own generator, so when it draws does not change what.
    #[test]
    fn reach_sword_base_wraps_follow_the_native_frames() {
        for (seed, first_interior_end, first_exterior_end) in [(23u32, 230_713u64, 720_766u64), (12_345, 207_307, 373_024), (703_710, 230_713, 648_320)] {
            let (mut h, mut c) = sword_base(seed, true);
            h.settings.queue_ahead_ms = 30_000.0;
            let emits = h.run(5000, false, |ctx, out| c.start(ctx, out));
            let interior = track_permutations(&emits, 0);
            let exterior = track_permutations(&emits, 1);
            let interior_ends = wrap_frames(&interior, &SWORD_BASE_INTERIOR_FRAMES);
            let exterior_ends = wrap_frames(&exterior, &SWORD_BASE_EXTERIOR_FRAMES);
            assert_eq!(interior_ends.first(), Some(&first_interior_end), "seed {seed}: interior {interior:?}");
            assert_eq!(exterior_ends.first(), Some(&first_exterior_end), "seed {seed}: exterior {exterior:?}");
            if seed == 23 {
                assert!(interior.len() >= 4 && exterior.len() >= 2, "{interior:?} / {exterior:?}");
                assert_eq!(&interior[..4], &[1, 2, 0, 2], "interior 1 → 2 → 0 → 2");
                assert_eq!(&interior_ends[..3], &[230_713, 435_791, 643_098], "the interior's first three wraps");
                assert_eq!(exterior[0], 1, "the exterior stays at 1 until 720,766");
                assert!(interior_ends[2] < exterior_ends[0], "three interior recordings end before the first exterior one");
            }
        }
    }

    /// reach-unequal.md "Missing and canceled partners" (seeds 23, 12,345,
    /// 703,710): an exterior refused before selection (the sound unavailable
    /// at `0x1400ca8a0`) keeps its initial state, so when it becomes
    /// available its start picks index / mask 1 / `0x02`, 0 / `0x01`,
    /// 2 / `0x04`; one selected and then removed by the tracker stop
    /// (`0x14026ed50`) before readiness keeps its draw, so its restart picks
    /// 3 / `0x0a`, 4 / `0x11`, 1 / `0x06`. The surviving interior keeps its
    /// voice either way.
    #[test]
    fn reach_sword_base_rejoins_keep_the_exterior_state() {
        let exterior_mask = |c: &LoopingSoundController| c.tracks[1].histories.get("exterior").and_then(|h| h.played.first()).and_then(|m| m.first()).copied();
        for (seed, absent, cancelled) in [(23u32, (1u16, 0x02u64), (3u16, 0x0au64)), (12_345, (0, 0x01), (4, 0x11)), (703_710, (2, 0x04), (1, 0x06))] {
            // Absent at the start, available later: a fresh first draw.
            let (mut h, mut c) = sword_base(seed, false);
            let emits = h.run(5000, false, |ctx, out| c.start(ctx, out));
            let (kept, _) = main_start(&emits);
            assert!(emits.iter().any(|e| matches!(e, LoopEmit::Silent { part: LoopPart::Track(1), reason: SilenceReason::MissingTag, .. })));
            assert!(track_permutations(&h.run(5033, false, |ctx, out| c.update(ctx, out)), 1).is_empty(), "still refused");
            assert_eq!(c.tracks[1].random, Some(SoundRandom(seed)), "seed {seed}: a refused start draws nothing");
            h.lookup.sounds.insert("exterior".into(), framed_sound("exterior", 2_000, &SWORD_BASE_EXTERIOR_FRAMES));
            // The native rejoin came at frame 643,098 (the interior's third
            // wrap), 13,398 ms after the 5,000 ms origin; the clock does not
            // enter the draw.
            let emits = h.run(18_398, false, |ctx, out| c.update(ctx, out));
            assert_eq!(track_permutations(&emits, 1).first(), Some(&absent.0), "seed {seed}: the absent exterior's index");
            assert_eq!(exterior_mask(&c), Some(absent.1), "seed {seed}: the absent exterior's mask");
            assert_eq!(c.snapshot()[0].request, Some(kept), "seed {seed}: the interior keeps its voice");

            // Selected, then stopped before it was ready: the draw is kept.
            let (mut h, mut c) = sword_base(seed, true);
            let emits = h.run(5000, false, |ctx, out| c.start(ctx, out));
            let (kept, _) = main_start(&emits);
            let exterior = track_start(&emits, 1);
            assert_eq!(c.lose_voice(exterior), Some(1));
            let emits = h.run(18_398, false, |ctx, out| c.update(ctx, out));
            assert_eq!(track_permutations(&emits, 1).first(), Some(&cancelled.0), "seed {seed}: the cancelled exterior's index");
            assert_eq!(exterior_mask(&c), Some(cancelled.1), "seed {seed}: the cancelled exterior's mask");
            assert_eq!(c.snapshot()[0].request, Some(kept), "seed {seed}: the interior keeps its voice");
        }
    }

    /// A harness and a one-track definition (`in`, `body`, `out`) on
    /// `game`, its sounds re-made for that title.
    fn titled(game: GameId, flags: TrackFlags) -> (Harness, Arc<LoopingSoundDefinition>) {
        let mut h = Harness::new();
        h.game = game;
        for path in ["in", "body", "out"] {
            let mut def = (*h.lookup.sounds[path]).clone();
            def.game = game;
            h.lookup.sounds.insert(path.to_owned(), Arc::new(def));
        }
        let mut def = (*definition(vec![LoopTrack { flags, ..track() }], Vec::new())).clone();
        def.game = game;
        (h, Arc::new(def))
    }

    /// The overlap starts of track 0 among `emits`, with their pieces' kinds.
    fn overlap_starts(emits: &[LoopEmit]) -> Vec<Vec<PieceKind>> {
        emits
            .iter()
            .filter_map(|e| match e {
                LoopEmit::Start { part: LoopPart::TrackOverlap(0), pieces, .. } => Some(kinds(pieces)),
                _ => None,
            })
            .collect()
    }

    /// `halo2_tag_test` `0x4F3B30` under refresh state 0 on a loop that
    /// exists, the track flagged `fade in at start`: `!refresh_state &&
    /// track +32 != NONE` plays the track's `in` again as an impulse on its
    /// own voice, and restarts the existing body's fade-in
    /// (`0x432530(1, 1, +12, sound, NONE)`). The mixer decides the starting
    /// level from the voice's envelope at the refresh frame.
    #[test]
    fn halo2_start_refresh_with_fade_in_at_start_replays_the_in_and_refades_the_body() {
        let (mut h, def) = titled(GameId::Halo2, TrackFlags { fade_in_at_start: true, ..TrackFlags::default() });
        let fade_ms = def.tracks[0].fade_in_s.max(0.0) * 1000.0;
        let mut c = LoopingSoundController::new(def, 7);
        let first = h.run(1000, false, |ctx, out| c.start(ctx, out));
        let body = c.snapshot()[0].request.expect("the body's voice");
        assert!(!first.is_empty());
        let again = h.run(1100, false, |ctx, out| c.replay_in(ctx, out));
        assert_eq!(overlap_starts(&again), vec![vec![PieceKind::In]], "one `in`, on its own voice");
        assert!(!again.iter().any(|e| matches!(e, LoopEmit::Start { part: LoopPart::Track(0), .. })), "the body is not restarted");
        assert!(!again.iter().any(|e| matches!(e, LoopEmit::Cancel { .. })), "nothing is stopped");
        let refreshes: Vec<_> = again.iter().filter(|e| matches!(e, LoopEmit::RestartHalo2BodyFade { .. })).cloned().collect();
        assert_eq!(refreshes, vec![LoopEmit::RestartHalo2BodyFade { request: body, at: TickTime::at(Tick(1100)), fade_ms }]);
        assert!(!again.iter().any(|e| matches!(e, LoopEmit::SetGain { request, .. } if *request == body)), "the refresh leaves world gain alone");
        assert_eq!(c.snapshot()[0].request, Some(body), "the track keeps its voice");
        // A second record's start refresh adds another.
        let third = h.run(1200, false, |ctx, out| c.replay_in(ctx, out));
        assert_eq!(overlap_starts(&third).len(), 1);
        assert!(third.contains(&LoopEmit::RestartHalo2BodyFade { request: body, at: TickTime::at(Tick(1200)), fade_ms }));
    }

    /// `halo2_tag_test` `0x4F3B30` under refresh state 0 on a loop that
    /// exists, without `fade in at start`: the `in` becomes the track's new
    /// primary (`0x4F2010` kind 1, linked after the playing sound; states
    /// `+148 = +149 = 0`), so a new main voice plays `in` then the body,
    /// and the old body, no longer the primary, loops on (`0x4F4E00`: the
    /// next permutation at each last chunk) until a stop fades the track's
    /// linked voices.
    #[test]
    fn halo2_start_refresh_without_fade_in_at_start_hands_the_track_to_its_in() {
        let (mut h, def) = titled(GameId::Halo2, TrackFlags::default());
        let mut c = LoopingSoundController::new(def, 7);
        let first = h.run(1000, false, |ctx, out| c.start(ctx, out));
        let (body, generation) = first
            .iter()
            .find_map(|e| match e {
                LoopEmit::Start { request, part: LoopPart::Track(0), generation, .. } => Some((*request, *generation)),
                _ => None,
            })
            .expect("the first main voice");
        let again = h.run(1100, false, |ctx, out| c.replay_in(ctx, out));
        assert!(overlap_starts(&again).is_empty(), "no impulse");
        let started = track_starts(&again);
        assert_eq!(started.len(), 1, "{again:?}");
        assert_ne!(started[0].0, body, "a new primary");
        let kinds_new = kinds(&started[0].1);
        assert_eq!(kinds_new.first(), Some(&PieceKind::In), "{kinds_new:?}");
        assert!(kinds_new[1..].iter().all(|k| *k == PieceKind::Loop) && kinds_new.len() > 1, "the body follows the `in`: {kinds_new:?}");
        assert!(!again.iter().any(|e| matches!(e, LoopEmit::Cancel { .. } | LoopEmit::Release { .. })), "the old body is not stopped");
        assert_eq!(c.snapshot()[0].request, Some(started[0].0));
        assert!(c.owns(body), "the old body stays the loop's");
        // The old body keeps looping: each piece it starts queues another.
        let fed = h.run(1200, false, |ctx, out| c.feedback(&PlaybackFeedback::PieceStarted { request: body, generation, seq: 1, frame: 0 }, ctx, out));
        let queued: Vec<Vec<PieceKind>> = fed.iter().filter_map(|e| match e {
            LoopEmit::Queue { request, mode: QueueMode::Append, pieces, .. } if *request == body => Some(kinds(pieces)),
            _ => None,
        }).collect();
        assert_eq!(queued, vec![vec![PieceKind::Loop]]);
        // A forced stop fades both.
        let stopped = h.run(1300, false, |ctx, out| c.stop(LoopStop::Fade(100.0), ctx, out));
        for request in [body, started[0].0] {
            assert!(stopped.iter().any(|e| matches!(e, LoopEmit::Cancel { request: r, .. } | LoopEmit::Release { request: r, .. } | LoopEmit::SetGain { request: r, .. } if *r == request)), "{request:?}: {stopped:?}");
        }
        // Stopped: the old body is fed no more.
        let after = h.run(1400, false, |ctx, out| c.feedback(&PlaybackFeedback::PieceStarted { request: body, generation, seq: 2, frame: 0 }, ctx, out));
        assert!(!after.iter().any(|e| matches!(e, LoopEmit::Queue { request, .. } if *request == body)));
    }

    /// The replay is Halo 2's only, and only on a running loop: not before
    /// the start, not once stopping, not for a track without an `in`.
    #[test]
    fn replay_in_needs_a_running_halo2_loop_with_an_in() {
        let (mut h, def) = titled(GameId::Halo2, TrackFlags::default());
        let mut c = LoopingSoundController::new(Arc::clone(&def), 7);
        assert!(h.run(1000, false, |ctx, out| c.replay_in(ctx, out)).is_empty(), "not started");
        h.run(1000, false, |ctx, out| c.start(ctx, out));
        h.run(1100, false, |ctx, out| c.stop(LoopStop::Normal, ctx, out));
        assert!(overlap_starts(&h.run(1200, false, |ctx, out| c.replay_in(ctx, out))).is_empty(), "stopping");

        let (mut h3, def3) = titled(GameId::Halo3, TrackFlags::default());
        let mut c3 = LoopingSoundController::new(def3, 7);
        h3.run(1000, false, |ctx, out| c3.start(ctx, out));
        assert!(h3.run(1100, false, |ctx, out| c3.replay_in(ctx, out)).is_empty(), "Halo 3");

        let mut no_in = (*def).clone();
        no_in.tracks[0].r#in = None;
        let mut c = LoopingSoundController::new(Arc::new(no_in), 7);
        h.run(2000, false, |ctx, out| c.start(ctx, out));
        assert!(overlap_starts(&h.run(2100, false, |ctx, out| c.replay_in(ctx, out))).is_empty(), "no `in`");
    }

    /// [`LoopingSoundController::continues_on_start`] reports a pending
    /// loop-command start, until the controller starts.
    #[test]
    fn continues_on_start_reports_a_pending_loop_command() {
        let (mut h, def) = titled(GameId::Halo2, TrackFlags::default());
        let mut c = LoopingSoundController::new(def, 7);
        assert!(!c.continues_on_start());
        c.set_continue_start();
        assert!(c.continues_on_start());
        h.run(1000, false, |ctx, out| c.start(ctx, out));
        assert!(!c.continues_on_start(), "started");
    }

    /// Halo CE `0x884620`: a loop created under a nonzero refresh state
    /// plays no `start` and its `loop` fades in over 2.0 s
    /// (`0x885EB0(0, 2.0, sound, NONE)`).
    #[test]
    fn halo1_loop_command_start_fades_the_body_in_over_two_seconds() {
        let (mut h, def) = titled(GameId::HaloCe, TrackFlags::default());
        let mut c = LoopingSoundController::new(def, 7);
        c.set_continue_start();
        let emits = h.run(1000, false, |ctx, out| c.start(ctx, out));
        let started = track_starts(&emits);
        assert_eq!(started.len(), 1, "{emits:?}");
        assert!(started[0].1.iter().all(|p| p.kind == PieceKind::Loop), "no `start`: {:?}", kinds(&started[0].1));
        assert_eq!(started[0].1[0].fade_in_ms, HALO1_LOOP_COMMAND_FADE_IN_MS);
        // Halo 2's loop command keeps the 0.5 s fade (`0x432530(1, 2, 0.5)`).
        let (mut h2, def2) = titled(GameId::Halo2, TrackFlags::default());
        let mut c2 = LoopingSoundController::new(def2, 7);
        c2.set_continue_start();
        let started = track_starts(&h2.run(1000, false, |ctx, out| c2.start(ctx, out)));
        assert_eq!(started[0].1[0].fade_in_ms, LOOP_COMPONENT_FADE_BACK_IN_MS);
    }

    /// Halo CE: a track the refresh finds without a sound (its sound
    /// deleted, `0x886030`) is a refresh-state-1 track restart, the new
    /// `loop` fading in over 2.0 s (`0x884620` at `0x885069`), not the
    /// 500 ms the later titles use.
    #[test]
    fn halo1_track_restart_fades_the_body_in_over_two_seconds() {
        let (mut h, def) = titled(GameId::HaloCe, TrackFlags::default());
        let mut c = LoopingSoundController::new(def, 7);
        let (first, _) = main_start(&h.run(1000, false, |ctx, out| c.start(ctx, out)));
        assert_eq!(c.lose_voice(first), Some(0));
        let started = track_starts(&h.run(1100, false, |ctx, out| c.update(ctx, out)));
        assert_eq!(started.len(), 1);
        assert!(started[0].1.iter().all(|p| p.kind == PieceKind::Loop), "no `start`: {:?}", kinds(&started[0].1));
        assert_eq!(started[0].1[0].fade_in_ms, HALO1_LOOP_COMMAND_FADE_IN_MS);
        // Halo 2 keeps the 0.5 s fade back in.
        let (mut h2, def2) = titled(GameId::Halo2, TrackFlags::default());
        let mut c2 = LoopingSoundController::new(def2, 7);
        let (first, _) = main_start(&h2.run(1000, false, |ctx, out| c2.start(ctx, out)));
        assert_eq!(c2.lose_voice(first), Some(0));
        let started = track_starts(&h2.run(1100, false, |ctx, out| c2.update(ctx, out)));
        assert_eq!(started[0].1[0].fade_in_ms, LOOP_COMPONENT_FADE_BACK_IN_MS);
    }

    /// Start `def`, hand its track to a replayed `in` (Halo 2, no `fade in
    /// at start`) and return the old body's voice and generation.
    fn handed_over(h: &mut Harness, c: &mut LoopingSoundController) -> (RequestId, QueueGeneration) {
        let first = h.run(1000, false, |ctx, out| c.start(ctx, out));
        let handed = first
            .iter()
            .find_map(|e| match e {
                LoopEmit::Start { request, part: LoopPart::Track(0), generation, .. } => Some((*request, *generation)),
                _ => None,
            })
            .expect("the first main voice");
        h.run(1100, false, |ctx, out| c.replay_in(ctx, out));
        assert_eq!(c.tracks[0].handed.len(), 1, "the old body is handed over");
        handed
    }

    /// The queue appends `emits` hold for `request`.
    fn appended(emits: &[LoopEmit], request: RequestId) -> Vec<Vec<PieceKind>> {
        emits
            .iter()
            .filter_map(|e| match e {
                LoopEmit::Queue { request: r, mode: QueueMode::Append, pieces, .. } if *r == request => Some(kinds(pieces)),
                _ => None,
            })
            .collect()
    }

    /// `def` with track 0's fade-in and fade-out durations set (seconds).
    fn with_fades(def: &Arc<LoopingSoundDefinition>, fade_in_s: f32, fade_out_s: f32) -> Arc<LoopingSoundDefinition> {
        let mut def = (**def).clone();
        def.tracks[0].fade_in_s = fade_in_s;
        def.tracks[0].fade_out_s = fade_out_s;
        Arc::new(def)
    }

    /// `halo2_tag_test` `0x4F4E00`: a non-primary track sound draws its
    /// next permutation from its own flags at sound `+104` and writes them
    /// back there, never to the definition's history (`0x4F27D0` is the
    /// primary's). An unsynchronized loop's copy comes from track `+4`,
    /// which only a synchronized loop writes: it starts empty, and the draw
    /// uses the global seed (`0x4F26B0`).
    #[test]
    fn halo2_a_handed_body_draws_from_its_own_history() {
        let (mut h, def) = titled(GameId::Halo2, TrackFlags::default());
        let mut c = LoopingSoundController::new(def, 7);
        let (body, generation) = handed_over(&mut h, &mut c);
        assert_eq!(c.tracks[0].handed[0].history, PermutationHistory::default(), "an empty history");
        assert!(c.tracks[0].handed[0].random.is_none(), "the global seed");
        let loop_histories = c.histories.clone();
        let fed = h.run(1200, false, |ctx, out| c.feedback(&PlaybackFeedback::PieceStarted { request: body, generation, seq: 1, frame: 0 }, ctx, out));
        assert_eq!(appended(&fed, body), vec![vec![PieceKind::Loop]]);
        assert_eq!(c.histories, loop_histories, "the loop's history is not the voice's");
        assert_ne!(c.tracks[0].handed[0].history, PermutationHistory::default(), "the voice keeps its own");
    }

    /// `halo2_tag_test` `0x4F3B30`: a start refresh of a running loop
    /// whose `in` draws nothing (`0x4F2010` returned `NONE`) still makes
    /// that `NONE` the track's primary; the walk finds no body sound from
    /// it (`0x4F1BF0`) and creates one alone (`0x4F2010` kind 2, no fade),
    /// the new primary. The old primary loops on outside the track's list,
    /// where a stop's fade (`0x4F1AD0`, from the primary) does not reach it.
    #[test]
    fn halo2_an_in_that_draws_nothing_starts_a_new_body_and_orphans_the_old() {
        let flags = TrackFlags { fade_out_at_stop: true, ..TrackFlags::default() };
        let (mut h, def) = titled(GameId::Halo2, flags);
        let mut c = LoopingSoundController::new(def, 7);
        let (old, _) = main_start(&h.run(1000, false, |ctx, out| c.start(ctx, out)));
        h.lookup.sounds.remove("in");
        let replay = h.run(1100, false, |ctx, out| c.replay_in(ctx, out));
        let started = track_starts(&replay);
        assert_eq!(started.len(), 1, "a new body: {replay:?}");
        assert!(started[0].1.iter().all(|p| p.kind == PieceKind::Loop), "{:?}", kinds(&started[0].1));
        assert_eq!(started[0].1[0].fade_in_ms, 0.0, "no fade at refresh state 0 without `fade in at start`");
        assert_eq!(c.tracks[0].request, Some(started[0].0), "the new body is the primary");
        assert_ne!(started[0].0, old);
        assert!(c.tracks[0].handed.iter().any(|v| v.request == old && v.orphaned), "the old voice is an orphan");
        assert!(c.tracks[0].linked.is_empty(), "the new body is alone in the list");
        let stop = h.run(1200, false, |ctx, out| c.stop(LoopStop::Normal, ctx, out));
        let touches_old = |e: &LoopEmit| matches!(e, LoopEmit::Release { request, .. } | LoopEmit::Cancel { request, .. } if *request == old);
        assert!(!stop.iter().any(touches_old), "no stop reaches the orphan: {stop:?}");
        assert!(c.tracks[0].handed.iter().any(|v| v.request == old), "it is still fed");
    }

    /// `halo2_tag_test` `0x4F0F40`: the `in` a start refresh made the
    /// primary is deleted (refused a channel, `0x4326E0` reason 7): its
    /// next linked sound, the handed-over body (`0x4F2010` linked the `in`
    /// right after it), becomes the primary again. Nothing restarts at the
    /// next update, and the body is fed as the main voice from then on.
    #[test]
    fn halo2_a_lost_in_gives_the_track_back_to_its_handed_body() {
        let (mut h, def) = titled(GameId::Halo2, TrackFlags::default());
        let mut c = LoopingSoundController::new(def, 7);
        let (body, generation) = handed_over(&mut h, &mut c);
        let new_in = c.tracks[0].request.expect("the `in` is the primary");
        assert_ne!(new_in, body);
        assert_eq!(c.lose_voice(new_in), Some(0));
        assert_eq!(c.tracks[0].request, Some(body), "the handed body is the primary again");
        assert!(c.tracks[0].handed.is_empty());
        assert!(!c.tracks[0].overlaps.iter().any(|v| v.request == body), "no longer a linked voice");
        assert_eq!(c.tracks[0].generation, generation, "its own queue generation");
        assert!(!c.tracks[0].resume, "the track does not restart");
        let update = h.run(1200, false, |ctx, out| c.update(ctx, out));
        assert!(track_starts(&update).is_empty(), "nothing restarts: {update:?}");
        let fed = h.run(1300, false, |ctx, out| c.feedback(&PlaybackFeedback::PieceStarted { request: body, generation, seq: 1, frame: 0 }, ctx, out));
        // The main voice's queue is topped up at the update or at its next
        // piece, under its own generation.
        let mut queued = appended(&update, body);
        queued.extend(appended(&fed, body));
        assert!(!queued.is_empty(), "fed as the main voice: {update:?} {fed:?}");
        assert!(queued.iter().flatten().all(|k| *k == PieceKind::Loop), "the body: {queued:?}");
    }

    /// `0x4F0F40` with the lost primary alone in its list (the handed body
    /// already ended): the primary becomes `NONE` and the next refresh
    /// (`0x4F3B30`) creates the track's body again. Other titles have no
    /// hand-over and always restart.
    #[test]
    fn halo2_a_lost_primary_without_a_linked_voice_restarts_the_track() {
        let (mut h, def) = titled(GameId::Halo2, TrackFlags::default());
        let mut c = LoopingSoundController::new(def, 7);
        let (body, _) = handed_over(&mut h, &mut c);
        h.run(1150, false, |ctx, out| c.feedback(&PlaybackFeedback::Ended { request: body, reason: SilenceReason::NaturalEnd, frame: 0 }, ctx, out));
        let new_in = c.tracks[0].request.expect("the `in` is the primary");
        assert_eq!(c.lose_voice(new_in), Some(0));
        assert_eq!(c.tracks[0].request, None);
        assert!(c.tracks[0].resume, "the track restarts");
        let started = track_starts(&h.run(1200, false, |ctx, out| c.update(ctx, out)));
        assert_eq!(started.len(), 1, "the body is created again");
        assert_eq!(started[0].1[0].fade_in_ms, LOOP_COMPONENT_FADE_BACK_IN_MS);
    }

    /// `halo2_tag_test` `0x4F0F40` with an impulse next in the list: the
    /// `in` a start refresh replayed under `fade in at start` (`0x4F2010`
    /// sound kind 0, linked right after the primary) becomes the primary
    /// when the body is deleted. It plays out as an impulse (the channel
    /// walk `0x4342C0` sends kind 0 to `0x433BA0`, never to `0x4F4E00`),
    /// the refresh creates nothing while the track has a primary, and its
    /// end (`0x4F0F40` again, nothing linked) leaves the track without one:
    /// the body is created again at the next update.
    #[test]
    fn halo2_a_lost_primary_promotes_a_linked_impulse_until_it_ends() {
        let (mut h, def) = titled(GameId::Halo2, TrackFlags { fade_in_at_start: true, ..TrackFlags::default() });
        let mut c = LoopingSoundController::new(def, 7);
        h.run(1000, false, |ctx, out| c.start(ctx, out));
        let body = c.tracks[0].request.expect("the body's voice");
        let again = h.run(1100, false, |ctx, out| c.replay_in(ctx, out));
        let impulse = again
            .iter()
            .find_map(|e| match e {
                LoopEmit::Start { request, part: LoopPart::TrackOverlap(0), .. } => Some(*request),
                _ => None,
            })
            .expect("the replayed `in`");
        assert_eq!(c.lose_voice(body), Some(0));
        assert_eq!(c.tracks[0].request, Some(impulse), "the impulse is the primary");
        assert!(c.tracks[0].released, "it plays out as it is");
        assert!(!c.tracks[0].resume, "the track does not restart yet");
        assert!(!c.tracks[0].overlaps.iter().any(|v| v.request == impulse), "no longer a linked voice");
        let update = h.run(1200, false, |ctx, out| c.update(ctx, out));
        assert!(track_starts(&update).is_empty(), "nothing restarts while it plays: {update:?}");
        assert!(!update.iter().any(|e| matches!(e, LoopEmit::Queue { request, .. } if *request == impulse)), "nothing is queued on the impulse");
        h.run(1300, false, |ctx, out| c.feedback(&PlaybackFeedback::Ended { request: impulse, reason: SilenceReason::NaturalEnd, frame: 0 }, ctx, out));
        assert_eq!(c.tracks[0].request, None);
        assert!(c.tracks[0].resume, "its end leaves the track without a primary");
        let started = track_starts(&h.run(1400, false, |ctx, out| c.update(ctx, out)));
        assert_eq!(started.len(), 1, "the body is created again");
    }

    /// `0x4F0F40` with a released former primary next: a start refresh of a
    /// stopping loop made the `in` the primary and linked the old primary,
    /// queued on its `out` (kind 4), after it ([`LoopingSoundController::
    /// resume_from_stop`]). When the `in` is deleted the old primary becomes
    /// the primary and finishes its `out` (`0x4F4E00` marks kind 4 finished,
    /// `+4 |= 0x40`); the track restarts only after it ends.
    #[test]
    fn halo2_a_lost_primary_promotes_a_released_former_primary_until_it_ends() {
        let (mut h, def) = titled(GameId::Halo2, TrackFlags::default());
        let mut c = LoopingSoundController::new(def, 7);
        let (old, _) = main_start(&h.run(1000, false, |ctx, out| c.start(ctx, out)));
        h.run(1100, false, |ctx, out| c.stop(LoopStop::Normal, ctx, out));
        let resumed = h.run(1200, false, |ctx, out| c.resume_from_stop(ctx, out));
        let new_in = track_starts(&resumed).first().map(|(r, _)| *r).expect("the `in` is the primary");
        assert_eq!(c.lose_voice(new_in), Some(0));
        assert_eq!(c.tracks[0].request, Some(old), "the former primary is the primary again");
        assert!(c.tracks[0].released, "it finishes its `out`");
        let update = h.run(1300, false, |ctx, out| c.update(ctx, out));
        assert!(track_starts(&update).is_empty(), "nothing restarts while it plays: {update:?}");
        assert!(!update.iter().any(|e| matches!(e, LoopEmit::Queue { request, mode: QueueMode::Append, .. } if *request == old)), "nothing more is queued on it");
        h.run(1400, false, |ctx, out| c.feedback(&PlaybackFeedback::Ended { request: old, reason: SilenceReason::NaturalEnd, frame: 0 }, ctx, out));
        assert!(c.tracks[0].resume, "its end leaves the track without a primary");
        assert_eq!(track_starts(&h.run(1500, false, |ctx, out| c.update(ctx, out))).len(), 1, "the body is created again");
    }

    /// A Reach track crossfading to its alternate body (`alt_loop` the
    /// definition `alt_body`): the outgoing body stays linked behind the
    /// incoming one (`0x140270D00` via `0x140270510`).
    fn reach_crossfaded(alt_body: &str) -> (Harness, LoopingSoundController, RequestId, RequestId) {
        let (mut h, def) = titled(GameId::HaloReach, TrackFlags { crossfade_alt_loop: true, ..TrackFlags::default() });
        let mut def = (*def).clone();
        def.tracks[0].r#in = None;
        def.tracks[0].out = None;
        def.tracks[0].alt_loop = Some(alt_body.into());
        def.tracks[0].alt_crossfade_s = 1.0;
        let mut c = LoopingSoundController::new(Arc::new(def), 7);
        let (outgoing, _) = main_start(&h.run(1000, false, |ctx, out| c.start(ctx, out)));
        let emits = h.run(1100, true, |ctx, out| c.update(ctx, out));
        let incoming = emits
            .iter()
            .find_map(|e| match e {
                LoopEmit::Start { request, part: LoopPart::Track(0), .. } if *request != outgoing => Some(*request),
                _ => None,
            })
            .expect("the incoming body");
        assert_eq!(c.tracks[0].linked.last(), Some(&outgoing), "the outgoing body ends the list");
        (h, c, outgoing, incoming)
    }

    /// `reach_tag_test` `0x14026ED50`: the deleted primary's track walks its
    /// list for the next sound of the **same definition**. With both
    /// bodies one definition, the outgoing body of a crossfade is that
    /// sound: it becomes the primary as it is, fading out, and the track is
    /// created again only after it ends (the refresh `0x140273020` creates
    /// a sound only for a `NONE` primary).
    #[test]
    fn reach_a_lost_primary_promotes_a_linked_sound_of_its_definition() {
        let (mut h, mut c, outgoing, incoming) = reach_crossfaded("body");
        assert_eq!(c.lose_voice(incoming), Some(0));
        assert_eq!(c.tracks[0].request, Some(outgoing), "the same-definition sound is the primary");
        assert!(c.tracks[0].released && !c.tracks[0].resume, "it plays out; no restart yet");
        let update = h.run(1200, true, |ctx, out| c.update(ctx, out));
        assert!(track_starts(&update).is_empty(), "nothing restarts while it plays: {update:?}");
        // Its fade-out still ends it at the crossfade's endpoint (T + D + 1).
        let retired = h.run(2101, true, |ctx, out| c.update(ctx, out));
        assert!(retired.iter().any(|e| matches!(e, LoopEmit::Cancel { request, .. } if *request == outgoing)), "{retired:?}");
        h.run(2150, true, |ctx, out| c.feedback(&PlaybackFeedback::Ended { request: outgoing, reason: SilenceReason::Cancelled, frame: 0 }, ctx, out));
        assert!(c.tracks[0].resume, "its end leaves the track without a primary");
        let started = track_starts(&h.run(2200, true, |ctx, out| c.update(ctx, out)));
        assert_eq!(started.len(), 1, "the track is created again");
        assert_eq!(started[0].1[0].fade_in_ms, REACH_REENTRY_FADE_MS);
    }

    /// `0x14026ED50` finds no sound of the lost one's definition (the
    /// outgoing body is the other definition, the walk passes it): the
    /// primary is `NONE` and the track restarts at the next update.
    #[test]
    fn reach_a_lost_primary_without_a_same_definition_sound_restarts_the_track() {
        let (mut h, mut c, outgoing, incoming) = reach_crossfaded("alt body");
        assert_eq!(c.lose_voice(incoming), Some(0));
        assert_eq!(c.tracks[0].request, None);
        assert!(c.tracks[0].resume, "the track restarts");
        assert!(c.tracks[0].overlaps.iter().any(|v| v.request == outgoing), "the outgoing body keeps fading");
        let started = track_starts(&h.run(1200, true, |ctx, out| c.update(ctx, out)));
        assert_eq!(started.len(), 1);
    }

    /// `reach_tag_test` `0x1400CEB90` writes the sound's `+16` with each
    /// piece queued on it, the state change's definition included
    /// (`0x140272D70`), so `0x14026ED50` compares the definition of the
    /// lost primary's **latest queued** piece, not of the one it plays:
    /// with the incoming voice's queue on `alt body`, the outgoing `body`
    /// is passed over even when the voice is still reported playing
    /// `body`; with nothing queued, the playing `body` matches.
    #[test]
    fn reach_a_lost_primary_compares_the_definition_it_queued_last() {
        let (_, mut c, outgoing, incoming) = reach_crossfaded("alt body");
        let body = c.tracks[0].overlaps.iter().find(|v| v.request == outgoing).map(|v| Arc::clone(&v.sound)).expect("the outgoing body");
        assert!(c.tracks[0].pending.back().is_some_and(|p| p.sound.path.eq_ignore_ascii_case("alt body")), "the incoming voice's queue is the alternate body");
        c.tracks[0].sound = Some(Arc::clone(&body));
        assert_eq!(c.lose_voice(incoming), Some(0));
        assert_eq!(c.tracks[0].request, None, "`+16` is the queued `alt body`: nothing of it is linked");
        assert!(c.tracks[0].resume);

        let (_, mut c, outgoing, incoming) = reach_crossfaded("alt body");
        c.tracks[0].pending.clear();
        c.tracks[0].sound = Some(body);
        assert_eq!(c.lose_voice(incoming), Some(0));
        assert_eq!(c.tracks[0].request, Some(outgoing), "nothing queued: `+16` is the playing `body`");
    }

    /// Reach's platform source holds two buffers (`reach_tag_test`
    /// `0x1405B9820`: `m_queued_sound_count < k_number_of_queued_sounds`,
    /// state 4 → 5 "full"), and the loop-track update `0x140274610` draws
    /// nothing into a full source unless a state change waits (then
    /// `0x140272D70` draws it all the same). So the sound's `+16` is the
    /// piece one past the playing one, or the state change two past it,
    /// never the far end of the preview's coverage queue.
    #[test]
    fn reach_queued_definition_follows_the_sources_two_buffers() {
        let (_, mut c, _, _) = reach_crossfaded("alt body");
        let template = c.tracks[0].pending.front().cloned().expect("a queued piece");
        let body = Arc::new(SoundDefinition { path: "body".into(), ..(*template.sound).clone() });
        let alt = Arc::new(SoundDefinition { path: "alt body".into(), ..(*template.sound).clone() });
        let piece = |seq: u32, state: LoopState, sound: &Arc<SoundDefinition>| QueuedPiece { seq, state, sound: Arc::clone(sound), ..template.clone() };
        let rt = &mut c.tracks[0];
        let generation = rt.generation;
        let media = rt.playing.map_or(template.piece.media, |(_, _, m)| m);
        // Playing seq 10; the coverage queue holds body, body: `+16` is the
        // one buffer behind the playing one.
        rt.pending = [piece(10, LoopState::Loop, &body), piece(11, LoopState::Loop, &body), piece(12, LoopState::Loop, &body)].into_iter().collect();
        rt.playing = Some((generation, 10, media));
        assert_eq!(rt.queued_definition().map(|d| d.path.clone()), Some("body".to_owned()), "one buffer behind the playing one");
        // A state change right behind it is drawn into the full source.
        rt.pending = [piece(10, LoopState::Loop, &body), piece(11, LoopState::Loop, &body), piece(12, LoopState::AltLoop, &alt)].into_iter().collect();
        assert_eq!(rt.queued_definition().map(|d| d.path.clone()), Some("alt body".to_owned()), "the state change is drawn even when full");
        // Nothing behind the playing piece: its own definition.
        rt.pending = [piece(10, LoopState::Loop, &body)].into_iter().collect();
        assert_eq!(rt.queued_definition().map(|d| d.path.clone()), Some("body".to_owned()));
    }

    /// A state change queued behind old-state pieces the preview drew ahead
    /// past the source's two buffers: the game never drew those (a full
    /// source with no state change waiting draws nothing, `0x140274610`)
    /// and draws the state change on the next update (`0x140272D70`), so
    /// the sound's `+16` is the state change's definition, and the pieces
    /// drawn ahead behind it (the new state's natural successors) do not
    /// move it.
    #[test]
    fn reach_queued_definition_skips_old_state_pieces_past_two_buffers() {
        let (_, mut c, _, _) = reach_crossfaded("alt body");
        let template = c.tracks[0].pending.front().cloned().expect("a queued piece");
        let body = Arc::new(SoundDefinition { path: "body".into(), ..(*template.sound).clone() });
        let alt = Arc::new(SoundDefinition { path: "alt body".into(), ..(*template.sound).clone() });
        let trans = Arc::new(SoundDefinition { path: "alt trans in".into(), ..(*template.sound).clone() });
        let piece = |seq: u32, state: LoopState, sound: &Arc<SoundDefinition>| QueuedPiece { seq, state, sound: Arc::clone(sound), ..template.clone() };
        let rt = &mut c.tracks[0];
        let generation = rt.generation;
        let media = rt.playing.map_or(template.piece.media, |(_, _, m)| m);
        rt.playing = Some((generation, 10, media));
        // Playing seq 10; body 11 is the queued buffer; body 12 and 13 were
        // drawn ahead before the switch to the alternate.
        rt.pending = [piece(10, LoopState::Loop, &body), piece(11, LoopState::Loop, &body), piece(12, LoopState::Loop, &body), piece(13, LoopState::Loop, &body), piece(14, LoopState::AltLoop, &alt), piece(15, LoopState::AltLoop, &alt)]
            .into_iter()
            .collect();
        assert_eq!(rt.queued_definition().map(|d| d.path.clone()), Some("alt body".to_owned()), "the old-state pieces past two buffers are skipped");
        // An alternate transition in, its body drawn ahead behind it: the
        // transition is the state change.
        rt.pending = [piece(10, LoopState::Loop, &body), piece(11, LoopState::Loop, &body), piece(12, LoopState::Loop, &body), piece(13, LoopState::AltTransIn, &trans), piece(14, LoopState::AltLoop, &alt)].into_iter().collect();
        assert_eq!(rt.queued_definition().map(|d| d.path.clone()), Some("alt trans in".to_owned()));
    }

    #[test]
    fn reach_lost_primary_uses_the_queued_chunk_and_not_the_next_mixer_piece() {
        // The coverage queue holds an alternate from the new generation.
        // The old generation still plays on the same request. Native
        // +16 only takes the alternate once the second source buffer is
        // terminal or explicitly transition-capable.
        for (chunk, count, marker_capable, changes) in [(0, 4, false, false), (1, 4, false, false), (1, 4, true, true), (2, 4, false, true), (0, 1, false, true)] {
            let (mut h, mut c, outgoing, incoming) = reach_crossfaded("alt body");
            let rt = &mut c.tracks[0];
            let body = Arc::clone(&rt.overlaps.iter().find(|v| v.request == outgoing).unwrap().sound);
            let mut alternate = rt.pending.front().cloned().unwrap();
            alternate.seq = 11;
            alternate.piece.seq = 11;
            let playing_generation = rt.generation;
            rt.current = LoopState::Loop;
            rt.sound = Some(body);
            rt.playing = Some((playing_generation, 10, alternate.piece.media));
            rt.generation = rt.generation.next();
            rt.pending = [alternate].into_iter().collect();
            let feedback = |seq, at_chunk, next_can_transition| PlaybackFeedback::ReachChunkProgress {
                request: incoming, generation: playing_generation, seq, chunk: at_chunk, count, next_can_transition, following: None, resync: false, frame: 100,
            };
            h.run(1200, true, |ctx, out| c.feedback(&feedback(9, 0, true), ctx, out));
            assert!(c.tracks[0].reach_chunk.is_none(), "a report for another piece cannot replace the playing cursor");
            h.run(1200, true, |ctx, out| c.feedback(&feedback(10, chunk, marker_capable), ctx, out));
            let expected = if changes { "alt body" } else { "body" };
            assert_eq!(c.tracks[0].queued_definition().as_deref().map(|sound| sound.path.as_str()), Some(expected), "chunk {chunk}/{count}");
            assert_eq!(c.tracks[0].marker_stamp, None, "chunk progress never opens the marker gate");
            assert_eq!(c.lose_voice(incoming), Some(0));
            assert_eq!(c.tracks[0].request, (!changes).then_some(outgoing), "promotion compares the last queued definition");
        }
    }

    #[test]
    fn reach_queue_depth_does_not_commit_draws_before_refusal_or_switch() {
        let run = |depth, chunk, switch: bool| {
            let (mut h, def) = titled(GameId::HaloReach, TrackFlags::default());
            h.settings.queue_depth = depth;
            let mut def = (*def).clone();
            def.tracks[0].r#in = None;
            // Use the same definition so the alternate also consults the
            // played mask, not just the seeded generator.
            def.tracks[0].alt_loop = Some("body".into());
            let mut c = LoopingSoundController::new(Arc::new(def), 123);
            let (request, _) = main_start(&h.run(1000, false, |ctx, out| c.start(ctx, out)));
            assert_eq!(c.tracks[0].pending.len(), depth, "the mixer really drew to the requested depth");
            let generation = c.tracks[0].generation;
            let first = c.tracks[0].pending.front().unwrap().piece.clone();
            if let Some(chunk) = chunk {
                h.run(1050, false, |ctx, out| {
                    c.feedback(&PlaybackFeedback::PieceStarted { request, generation, seq: first.seq, frame: 0 }, ctx, out);
                    c.feedback(&PlaybackFeedback::ReachChunkProgress {
                        request, generation, seq: first.seq, chunk, count: 4, next_can_transition: false,
                        following: None, resync: false, frame: 48,
                    }, ctx, out);
                });
            }
            let checkpoint = c.tracks[0].drawn.front().unwrap().clone();
            assert_eq!(checkpoint.seq, if chunk == Some(3) { 2 } else { 1 }, "only the last chunk can queue the next same-state permutation");
            if !switch {
                assert_eq!(c.lose_voice(request), Some(0));
                assert_eq!(c.tracks[0].random, Some(checkpoint.random));
                assert_eq!(c.tracks[0].histories, checkpoint.histories);
            }
            h.run(1100, switch, |ctx, out| c.update(ctx, out));
            let selected = c.tracks[0].pending.front().expect("the replacement permutation");
            assert_eq!(selected.state, if switch { LoopState::AltLoop } else { LoopState::Loop });
            (first.choice.permutation, selected.piece.choice.permutation, checkpoint.random, checkpoint.histories)
        };
        assert_eq!(run(3, None, false), run(8, None, false), "refused before first sample");
        for chunk in [Some(0), Some(3)] {
            for switch in [false, true] {
                assert_eq!(run(3, chunk, switch), run(8, chunk, switch), "chunk {chunk:?}, switch={switch}");
            }
        }
    }

    #[test]
    fn reach_primary_loss_preserves_the_real_alternate_transition_draw() {
        for depth in [3, 8] {
            let (mut h, def) = titled(GameId::HaloReach, TrackFlags { crossfade_alt_loop: true, ..TrackFlags::default() });
            h.settings.queue_depth = depth;
            for path in ["alt in", "alt body"] {
                Arc::make_mut(h.lookup.sounds.get_mut(path).unwrap()).game = GameId::HaloReach;
            }
            let mut def = (*def).clone();
            def.tracks[0].alt_trans_in = Some("alt in".into());
            def.tracks[0].alt_loop = Some("alt body".into());
            let def = Arc::new(def);
            let mut reference = LoopingSoundController::new(Arc::clone(&def), 123);
            let committed = h.run(1000, true, |ctx, out| {
                assert!(reference.draw(0, LoopState::In, 0, ctx, out).is_some());
                reference.start_overlap(0, LoopState::AltTransIn, ctx, out);
            });
            let transition_piece = |emits: &[LoopEmit]| emits.iter().find_map(|emit| match emit {
                LoopEmit::Start { part: LoopPart::TrackOverlap(0), pieces, .. } => Some(pieces[0].clone()),
                _ => None,
            }).unwrap();
            let mut c = LoopingSoundController::new(def, 123);
            let emits = h.run(1000, true, |ctx, out| c.start(ctx, out));
            let (request, _) = main_start(&emits);
            assert_eq!(overlap_starts(&emits), [vec![PieceKind::AltTransIn]]);
            assert_eq!(transition_piece(&emits), transition_piece(&committed));
            assert_eq!(c.tracks[0].pending.len(), depth);
            assert!(c.tracks[0].histories.contains_key("alt body"), "body permutations were drawn ahead");

            assert_eq!(c.lose_voice(request), Some(0));
            assert_eq!(c.tracks[0].random, reference.tracks[0].random);
            assert_eq!(c.tracks[0].histories, reference.tracks[0].histories);
        }
    }

    #[test]
    fn reach_chunk_resync_moves_the_cursor_back_without_undoing_committed_draws() {
        let (mut h, def) = titled(GameId::HaloReach, TrackFlags::default());
        h.settings.queue_depth = 4;
        let mut c = LoopingSoundController::new(def, 91);
        let (request, _) = main_start(&h.run(1000, false, |ctx, out| c.start(ctx, out)));
        let generation = c.tracks[0].generation;
        let seq = c.tracks[0].pending.front().unwrap().seq;
        h.run(1050, false, |ctx, out| c.feedback(&PlaybackFeedback::PieceStarted { request, generation, seq, frame: 0 }, ctx, out));
        let progress = |chunk, frame, resync| PlaybackFeedback::ReachChunkProgress {
            request, generation, seq, chunk, count: 4, next_can_transition: false, following: None, resync, frame,
        };
        h.run(1050, false, |ctx, out| c.feedback(&progress(3, 100, false), ctx, out));
        let checkpoint = c.tracks[0].drawn.front().unwrap().seq;
        h.run(1051, false, |ctx, out| c.feedback(&progress(1, 99, true), ctx, out));
        assert_eq!(c.tracks[0].reach_chunk.as_ref().unwrap().chunk, 3, "a stale resync cannot move the cursor");
        h.run(1052, false, |ctx, out| c.feedback(&progress(1, 101, true), ctx, out));
        assert_eq!(c.tracks[0].reach_chunk.as_ref().unwrap().chunk, 1);
        assert_eq!(c.tracks[0].drawn.front().unwrap().seq, checkpoint);
        assert!(c.tracks[0].marker_stamp.is_none());
    }

    /// `halo2_tag_test` `0x4F3B30` state 2 reads only the track's primary
    /// pointer: an impulse the tracker's stop callback made the primary
    /// (`0x4F0F40`) takes the stop like any primary. With an end and no
    /// `fade out at stop`, the sound (on a channel, `+180`) gets the stop
    /// as its queued state and kind 3, and `0x4F4E00` plays the end after
    /// what it plays: the `out` is queued after its current piece.
    #[test]
    fn halo2_a_stop_refresh_queues_the_end_after_a_promoted_impulse() {
        let (mut h, def) = titled(GameId::Halo2, TrackFlags { fade_in_at_start: true, ..TrackFlags::default() });
        let mut c = LoopingSoundController::new(def, 7);
        h.run(1000, false, |ctx, out| c.start(ctx, out));
        let body = c.tracks[0].request.expect("the body's voice");
        let again = h.run(1100, false, |ctx, out| c.replay_in(ctx, out));
        let impulse = again
            .iter()
            .find_map(|e| match e {
                LoopEmit::Start { request, part: LoopPart::TrackOverlap(0), .. } => Some(*request),
                _ => None,
            })
            .expect("the replayed `in`");
        assert_eq!(c.lose_voice(body), Some(0));
        assert_eq!(c.tracks[0].request, Some(impulse));
        let stopped = h.run(1200, false, |ctx, out| c.stop(LoopStop::Normal, ctx, out));
        let queued: Vec<Vec<PieceKind>> = stopped
            .iter()
            .filter_map(|e| match e {
                LoopEmit::Queue { request, mode: QueueMode::AfterCurrent, pieces, .. } if *request == impulse => Some(kinds(pieces)),
                _ => None,
            })
            .collect();
        assert_eq!(queued, vec![vec![PieceKind::Out]], "the end follows the impulse: {stopped:?}");
        assert!(stopped.iter().any(|e| matches!(e, LoopEmit::Release { request, fade_ms, .. } if *request == impulse && *fade_ms == 0.0)), "{stopped:?}");
    }

    /// `0x4F3B30` state 2 under `fade out at stop`: the promoted impulse
    /// is faded (`0x4F1AD0(6, fade out duration, primary)`) and the end
    /// plays as an impulse of its own (`0x4F2010` kind 0).
    #[test]
    fn halo2_a_stop_refresh_fades_a_promoted_impulse_under_fade_out_at_stop() {
        let (mut h, def) = titled(GameId::Halo2, TrackFlags { fade_in_at_start: true, fade_out_at_stop: true, ..TrackFlags::default() });
        let def = with_fades(&def, 0.0, 0.5);
        let mut c = LoopingSoundController::new(def, 7);
        h.run(1000, false, |ctx, out| c.start(ctx, out));
        let body = c.tracks[0].request.expect("the body's voice");
        let again = h.run(1100, false, |ctx, out| c.replay_in(ctx, out));
        let impulse = again
            .iter()
            .find_map(|e| match e {
                LoopEmit::Start { request, part: LoopPart::TrackOverlap(0), .. } => Some(*request),
                _ => None,
            })
            .expect("the replayed `in`");
        assert_eq!(c.lose_voice(body), Some(0));
        let stopped = h.run(1200, false, |ctx, out| c.stop(LoopStop::Normal, ctx, out));
        assert!(stopped.iter().any(|e| matches!(e, LoopEmit::Release { request, fade_ms, .. } if *request == impulse && *fade_ms > 0.0)), "the impulse fades: {stopped:?}");
        assert!(
            stopped.iter().any(|e| matches!(e, LoopEmit::Start { part: LoopPart::TrackOverlap(0), pieces, .. } if kinds(pieces) == vec![PieceKind::Out])),
            "the end plays as an impulse: {stopped:?}"
        );
        assert!(!stopped.iter().any(|e| matches!(e, LoopEmit::Queue { request, .. } if *request == impulse)), "nothing is queued on it: {stopped:?}");
    }

    /// `0x4F3B30` state 2 on a promoted sound whose track already plays the
    /// stop (`track +148` is the stop state the refresh queues, `+149`):
    /// `0x4F4E00` takes no state change, so no second end is queued.
    #[test]
    fn halo2_a_stop_refresh_queues_nothing_on_a_promoted_sound_already_in_its_stop() {
        let (mut h, def) = titled(GameId::Halo2, TrackFlags::default());
        let mut c = LoopingSoundController::new(def, 7);
        let (old, _) = main_start(&h.run(1000, false, |ctx, out| c.start(ctx, out)));
        h.run(1100, false, |ctx, out| c.stop(LoopStop::Normal, ctx, out));
        let resumed = h.run(1200, false, |ctx, out| c.resume_from_stop(ctx, out));
        let new_in = track_starts(&resumed).first().map(|(r, _)| *r).expect("the `in` is the primary");
        assert_eq!(c.lose_voice(new_in), Some(0));
        assert_eq!(c.tracks[0].request, Some(old));
        c.tracks[0].current = LoopState::Out;
        let stopped = h.run(1300, false, |ctx, out| c.stop(LoopStop::Normal, ctx, out));
        assert!(!stopped.iter().any(|e| matches!(e, LoopEmit::Queue { request, .. } if *request == old)), "{stopped:?}");
    }

    /// `0x4F2010` / `0x4F4E00`: a synchronized loop's track sound copies the
    /// track's history (`+4`) and seed (`+8`) into `+104` / `+100` while it
    /// is the primary; once handed over it draws from those copies alone.
    #[test]
    fn halo2_a_synchronized_handed_body_copies_the_tracks_state() {
        let (mut h, def) = titled(GameId::Halo2, TrackFlags::default());
        let mut def = (*def).clone();
        def.flags.synchronize_tracks = true;
        let mut c = LoopingSoundController::new(Arc::new(def), 7);
        h.run(1000, false, |ctx, out| c.start(ctx, out));
        let (random, history) = (c.tracks[0].random, c.tracks[0].histories.get("body").cloned().unwrap_or_default());
        assert!(random.is_some(), "a synchronized Halo 2 track has its own generator");
        let body = c.snapshot()[0].request.expect("the body's voice");
        let generation = c.tracks[0].generation;
        h.run(1100, false, |ctx, out| c.replay_in(ctx, out));
        let handed = c.tracks[0].handed.first().expect("handed over").clone();
        assert_eq!(handed.request, body);
        assert_eq!(handed.random, random, "the seed as of the hand-over, before the `in`'s draw");
        assert_eq!(handed.history, history);
        let (track_random, track_histories) = (c.tracks[0].random, c.tracks[0].histories.clone());
        let fed = h.run(1200, false, |ctx, out| c.feedback(&PlaybackFeedback::PieceStarted { request: body, generation, seq: 1, frame: 0 }, ctx, out));
        assert_eq!(appended(&fed, body).len(), 1);
        assert_eq!(c.tracks[0].random, track_random, "the track's seed is the primary's");
        assert_eq!(c.tracks[0].histories, track_histories, "the track's history is the primary's");
        assert!(c.tracks[0].handed[0].random.is_some(), "it keeps its own seed");
        assert!(c.tracks[0].handed[0].history.previous_range.is_some(), "its own history took the draw");
    }

    /// `0x4F3B30` refresh state 2 without a fade: only the primary takes the
    /// stop (queued state `out`, type 3); the linked sounds are not walked
    /// (`0x4F1AD0` is not called) and `0x4F4E00`'s non-primary path tests no
    /// stop, so a handed body loops on, and the loop stays while it plays.
    /// A fading stop fades it with the rest and feeds it no more.
    #[test]
    fn halo2_a_normal_stop_without_fade_leaves_the_handed_body_looping() {
        let (mut h, def) = titled(GameId::Halo2, TrackFlags::default());
        let mut c = LoopingSoundController::new(def, 7);
        let (body, generation) = handed_over(&mut h, &mut c);
        let stopped = h.run(1200, false, |ctx, out| c.stop(LoopStop::Normal, ctx, out));
        assert!(
            !stopped.iter().any(|e| matches!(e, LoopEmit::Cancel { request, .. } | LoopEmit::Release { request, .. } | LoopEmit::SetGain { request, .. } if *request == body)),
            "the handed body is not touched: {stopped:?}"
        );
        let fed = h.run(1300, false, |ctx, out| c.feedback(&PlaybackFeedback::PieceStarted { request: body, generation, seq: 1, frame: 0 }, ctx, out));
        assert_eq!(appended(&fed, body), vec![vec![PieceKind::Loop]], "it keeps looping");
        assert!(!c.is_finished(), "the loop stays while the voice plays");

        let (mut h, def) = titled(GameId::Halo2, TrackFlags { fade_out_at_stop: true, ..TrackFlags::default() });
        let mut c = LoopingSoundController::new(with_fades(&def, 0.0, 0.25), 7);
        let (body, generation) = handed_over(&mut h, &mut c);
        let stopped = h.run(1200, false, |ctx, out| c.stop(LoopStop::Normal, ctx, out));
        assert!(stopped.iter().any(|e| matches!(e, LoopEmit::Release { request, fade_ms, .. } if *request == body && *fade_ms > 0.0)), "faded with the linked voices: {stopped:?}");
        let fed = h.run(1300, false, |ctx, out| c.feedback(&PlaybackFeedback::PieceStarted { request: body, generation, seq: 1, frame: 0 }, ctx, out));
        assert!(appended(&fed, body).is_empty(), "fed no more");
    }

    /// `0x4F3B30`, a start refresh on a `fade in at start` track:
    /// `0x4F1BF0` finds the track's playing `out` (an impulse of a fading
    /// stop, or the primary once it plays the `out`) and `0x432530(1, 1,
    /// +12, NONE, out)` fades it out over the `fade in duration`. Tested on
    /// the helpers: the replay itself skips a stopping loop, the only one
    /// with an `out` playing here.
    #[test]
    fn halo2_replay_fades_a_playing_out_over_the_fade_in_duration() {
        // The `out` as its own voice (`fade out at stop`).
        let flags = TrackFlags { fade_in_at_start: true, fade_out_at_stop: true, ..TrackFlags::default() };
        let (mut h, def) = titled(GameId::Halo2, flags);
        let def = with_fades(&def, 0.5, 0.25);
        let ms = def.tracks[0].fade_in_s * 1000.0;
        let mut c = LoopingSoundController::new(def, 7);
        h.run(1000, false, |ctx, out| c.start(ctx, out));
        h.run(1050, false, |ctx, _| assert_eq!(c.playing_out(0, ctx), None, "no `out` before the stop"));
        let stopped = h.run(1100, false, |ctx, out| c.stop(LoopStop::Normal, ctx, out));
        let out_voice = stopped
            .iter()
            .find_map(|e| match e {
                LoopEmit::Start { request, part: LoopPart::TrackOverlap(0), pieces, .. } if kinds(pieces) == vec![PieceKind::Out] => Some(*request),
                _ => None,
            })
            .expect("the `out` impulse");
        h.run(1150, false, |ctx, _| assert_eq!(c.playing_out(0, ctx), Some(out_voice)));
        let faded = h.run(1200, false, |ctx, out| c.fade_out_playing_out(0, out_voice, ms, ctx, out));
        assert!(faded.iter().any(|e| matches!(e, LoopEmit::Release { request, fade_ms, .. } if *request == out_voice && *fade_ms == ms + 1.0)), "{faded:?}");

        // The `out` on the main voice (no fade at stop): found once it plays.
        let (mut h, def) = titled(GameId::Halo2, TrackFlags { fade_in_at_start: true, ..TrackFlags::default() });
        let mut c = LoopingSoundController::new(def, 7);
        h.run(1000, false, |ctx, out| c.start(ctx, out));
        let main = c.snapshot()[0].request.expect("the body's voice");
        h.run(1100, false, |ctx, out| c.stop(LoopStop::Normal, ctx, out));
        h.run(1150, false, |ctx, _| assert_eq!(c.playing_out(0, ctx), None, "queued, not yet playing"));
        let (generation, seq) = (c.tracks[0].generation, c.tracks[0].pending.back().expect("the queued `out`").seq);
        h.run(1200, false, |ctx, out| c.feedback(&PlaybackFeedback::PieceStarted { request: main, generation, seq, frame: 0 }, ctx, out));
        h.run(1250, false, |ctx, _| assert_eq!(c.playing_out(0, ctx), Some(main)));
        let faded = h.run(1300, false, |ctx, out| c.fade_out_playing_out(0, main, ms, ctx, out));
        assert!(faded.iter().any(|e| matches!(e, LoopEmit::Release { request, .. } if *request == main)), "{faded:?}");
    }

    /// `0x4F4E00` draws a primary's next permutation at its last chunk, so
    /// at a hand-over the game's track state (`+8` / `+4`) is the state
    /// after the playing piece's draw, while the preview has drawn its
    /// queue ahead. The `in` (`0x4F3B30` → `0x4F2010`) and the new
    /// primary's body draw from the game's state; the handed voice's copy
    /// is the state after the pieces already queued on it, which it plays
    /// first (the game's sound draws the same pieces from its copy).
    #[test]
    fn halo2_hand_over_rewinds_the_synchronized_track_to_the_playing_piece() {
        let (mut h, def) = titled(GameId::Halo2, TrackFlags::default());
        let mut def = (*def).clone();
        def.flags.synchronize_tracks = true;
        let mut c = LoopingSoundController::new(Arc::new(def), 7);
        h.run(1000, false, |ctx, out| c.start(ctx, out));
        let ahead = c.tracks[0].random;
        let (rewound, histories) = c.game_selection(0).expect("a synchronized track has its own generator");
        assert_ne!(Some(rewound), ahead, "the preview drew ahead of the game");
        // The game's run: the same loop with its track at the game's state.
        let mut game = c.clone();
        game.tracks[0].random = Some(rewound);
        game.tracks[0].histories = histories;
        game.tracks[0].drawn.clear();
        let (mut h2, _) = titled(GameId::Halo2, TrackFlags::default());
        let want = track_starts(&h2.run(1100, false, |ctx, out| game.replay_in(ctx, out)));
        let got = track_starts(&h.run(1100, false, |ctx, out| c.replay_in(ctx, out)));
        let drawn = |starts: &[(RequestId, Vec<Piece>)]| starts.iter().map(|(_, p)| p.iter().map(|p| (p.kind, p.media)).collect::<Vec<_>>()).collect::<Vec<_>>();
        assert_eq!(drawn(&got), drawn(&want), "the `in` and the body draw from the game's state");
        assert_eq!(c.tracks[0].handed[0].random, ahead, "the handed voice's copy follows the pieces queued on it");
        // An unsynchronized track keeps no snapshots (the global seed).
        let (mut h, def) = titled(GameId::Halo2, TrackFlags::default());
        let mut c = LoopingSoundController::new(def, 7);
        h.run(1000, false, |ctx, out| c.start(ctx, out));
        assert!(c.tracks[0].drawn.is_empty() && c.game_selection(0).is_none());
    }

    /// `0x4F3B30` under refresh state 0 on a stopping loop, no `fade in at
    /// start`: the `in` becomes the primary again and the body follows it;
    /// the former primary finishes its queued `out` untouched; the loop
    /// runs again (`+82 = 0`).
    #[test]
    fn halo2_a_start_refresh_resumes_a_stopping_loop_from_its_in() {
        let (mut h, def) = titled(GameId::Halo2, TrackFlags::default());
        let mut c = LoopingSoundController::new(def, 7);
        let (old, _) = main_start(&h.run(1000, false, |ctx, out| c.start(ctx, out)));
        h.run(1100, false, |ctx, out| c.stop(LoopStop::Normal, ctx, out));
        let resumed = h.run(1200, false, |ctx, out| c.resume_from_stop(ctx, out));
        let started = track_starts(&resumed);
        assert_eq!(started.len(), 1, "{resumed:?}");
        assert_ne!(started[0].0, old);
        let k = kinds(&started[0].1);
        assert_eq!(k.first(), Some(&PieceKind::In), "{k:?}");
        assert!(k[1..].iter().all(|k| *k == PieceKind::Loop) && k.len() > 1, "{k:?}");
        assert!(!resumed.iter().any(|e| matches!(e, LoopEmit::Cancel { request, .. } | LoopEmit::Release { request, .. } if *request == old)), "the old voice finishes its `out`");
        assert!(!c.stopped && !c.is_finished());
        assert!(c.owns(old), "the old voice is still the loop's until it ends");
        // Nothing on a running loop, or on another title.
        assert!(h.run(1300, false, |ctx, out| c.resume_from_stop(ctx, out)).is_empty(), "not stopping");
        let (mut h3, def3) = titled(GameId::Halo3, TrackFlags::default());
        let mut c3 = LoopingSoundController::new(def3, 7);
        h3.run(1000, false, |ctx, out| c3.start(ctx, out));
        h3.run(1100, false, |ctx, out| c3.stop(LoopStop::Normal, ctx, out));
        assert!(h3.run(1200, false, |ctx, out| c3.resume_from_stop(ctx, out)).is_empty(), "Halo 3");
    }

    /// `0x4F3B30` under refresh state 1 on a stopping loop (another record
    /// of a shared loop continuing it): no `in`; the primary finishing its
    /// queued `out` plays on, and its end restarts the track's body at the
    /// next update with the 0.5 s fade; the loop runs again (`+82 = 1`).
    #[test]
    fn halo2_a_continue_refresh_runs_a_stopping_loop_again_without_its_in() {
        let (mut h, def) = titled(GameId::Halo2, TrackFlags::default());
        let mut c = LoopingSoundController::new(def, 7);
        let (old, _) = main_start(&h.run(1000, false, |ctx, out| c.start(ctx, out)));
        h.run(1100, false, |ctx, out| c.stop(LoopStop::Normal, ctx, out));
        assert!(c.resumable_from_stop());
        let continued = h.run(1200, false, |ctx, out| c.continue_from_stop(ctx, out));
        assert!(track_starts(&continued).is_empty(), "no `in`, nothing new while the old voice plays: {continued:?}");
        assert!(!continued.iter().any(|e| matches!(e, LoopEmit::Cancel { request, .. } | LoopEmit::Release { request, .. } if *request == old)), "the old voice finishes its `out`");
        assert!(!c.stopped && !c.resumable_from_stop());
        h.run(1300, false, |ctx, out| c.feedback(&PlaybackFeedback::Ended { request: old, reason: SilenceReason::NaturalEnd, frame: 0 }, ctx, out));
        let started = track_starts(&h.run(1400, false, |ctx, out| c.update(ctx, out)));
        assert_eq!(started.len(), 1, "the body comes back after the `out`");
        assert!(kinds(&started[0].1).iter().all(|k| *k != PieceKind::In), "{:?}", kinds(&started[0].1));
        assert_eq!(started[0].1[0].fade_in_ms, LOOP_COMPONENT_FADE_BACK_IN_MS);
    }

    /// A forced stop (an owner deleted, the world retired) is not the
    /// game's stop refresh: the datum goes, and no refresh finds it to run
    /// it again.
    #[test]
    fn halo2_a_forced_stop_cannot_be_resumed() {
        for how in [LoopStop::Fade(60.0), LoopStop::Immediate] {
            let (mut h, def) = titled(GameId::Halo2, TrackFlags::default());
            let mut c = LoopingSoundController::new(def, 7);
            h.run(1000, false, |ctx, out| c.start(ctx, out));
            h.run(1100, false, |ctx, out| c.stop(how, ctx, out));
            assert!(!c.resumable_from_stop(), "{how:?}");
            assert!(h.run(1200, false, |ctx, out| c.resume_from_stop(ctx, out)).is_empty(), "{how:?}");
            assert!(h.run(1200, false, |ctx, out| c.continue_from_stop(ctx, out)).is_empty(), "{how:?}");
            assert!(c.stopped);
        }
    }

    /// `0x4F3B30` under refresh state 0 on a stopping `fade in at start`
    /// track: the `in` plays as an impulse, the playing `out` impulse of
    /// a fading stop is faded out over the `fade in duration`
    /// (`0x432530(1, 1, +12, NONE, out)`), and the body comes back fading
    /// in over the same time (a new body here: the stop's release of the
    /// old one cannot be taken back, the module's preview deviation).
    #[test]
    fn halo2_a_start_refresh_of_a_fading_stop_fades_the_out_and_brings_the_body_back() {
        let flags = TrackFlags { fade_in_at_start: true, fade_out_at_stop: true, ..TrackFlags::default() };
        let (mut h, def) = titled(GameId::Halo2, flags);
        let def = with_fades(&def, 0.5, 0.25);
        let ms = def.tracks[0].fade_in_s * 1000.0;
        let mut c = LoopingSoundController::new(def, 7);
        h.run(1000, false, |ctx, out| c.start(ctx, out));
        let stopped = h.run(1100, false, |ctx, out| c.stop(LoopStop::Normal, ctx, out));
        let out_voice = stopped
            .iter()
            .find_map(|e| match e {
                LoopEmit::Start { request, part: LoopPart::TrackOverlap(0), pieces, .. } if kinds(pieces) == vec![PieceKind::Out] => Some(*request),
                _ => None,
            })
            .expect("the `out` impulse");
        let resumed = h.run(1200, false, |ctx, out| c.resume_from_stop(ctx, out));
        assert!(overlap_starts(&resumed).contains(&vec![PieceKind::In]), "the `in` impulse: {resumed:?}");
        assert!(resumed.iter().any(|e| matches!(e, LoopEmit::Release { request, fade_ms, .. } if *request == out_voice && *fade_ms == ms + 1.0)), "the `out` fades over the fade-in duration: {resumed:?}");
        let started = track_starts(&resumed);
        assert_eq!(started.len(), 1, "{resumed:?}");
        assert!(started[0].1.iter().all(|p| p.kind == PieceKind::Loop), "{:?}", kinds(&started[0].1));
        assert_eq!(started[0].1[0].fade_in_ms, ms, "the body fades in over the fade-in duration");
    }

    /// A track without an `in` whose primary still plays its queued `out`:
    /// the start refresh's walk leaves it (the successor of `out` is
    /// `out`); its end deletes it, and the next refresh (state 1) creates
    /// the body fading in over 0.5 s (`0x432530(1, 2, 0.5)`).
    #[test]
    fn halo2_a_resumed_track_without_an_in_restarts_after_its_out_ends() {
        let (mut h, def) = titled(GameId::Halo2, TrackFlags::default());
        let mut def = (*def).clone();
        def.tracks[0].r#in = None;
        let mut c = LoopingSoundController::new(Arc::new(def), 7);
        let (old, _) = main_start(&h.run(1000, false, |ctx, out| c.start(ctx, out)));
        h.run(1100, false, |ctx, out| c.stop(LoopStop::Normal, ctx, out));
        let resumed = h.run(1200, false, |ctx, out| c.resume_from_stop(ctx, out));
        assert!(track_starts(&resumed).is_empty(), "the `out` plays on: {resumed:?}");
        assert!(h.run(1300, false, |ctx, out| c.update(ctx, out)).is_empty(), "nothing before its end");
        h.run(1400, false, |ctx, out| c.feedback(&PlaybackFeedback::Ended { request: old, reason: SilenceReason::NaturalEnd, frame: 0 }, ctx, out));
        let started = track_starts(&h.run(1500, false, |ctx, out| c.update(ctx, out)));
        assert_eq!(started.len(), 1);
        assert!(started[0].1.iter().all(|p| p.kind == PieceKind::Loop));
        assert_eq!(started[0].1[0].fade_in_ms, LOOP_COMPONENT_FADE_BACK_IN_MS);
    }

    /// `0x4F2830` fires no detail of a loop whose `+82` is 2 but keeps each
    /// detail's time: a Halo 2 normal stop keeps the deadlines, and a
    /// resumed loop fires an overdue detail at its next update.
    #[test]
    fn halo2_a_normal_stop_keeps_detail_deadlines_for_a_resume() {
        let (mut h, def) = titled(GameId::Halo2, TrackFlags::default());
        let mut d = (*h.lookup.sounds["detail"]).clone();
        d.game = GameId::Halo2;
        h.lookup.sounds.insert("detail".to_owned(), Arc::new(d));
        let mut def = (*def).clone();
        def.details = vec![LoopDetail { name: "d".into(), sound: Some("detail".into()), period_bounds: (1.0, 1.0), ..LoopDetail::default() }];
        let mut c = LoopingSoundController::new(Arc::new(def), 7);
        h.run(1000, false, |ctx, out| c.start(ctx, out));
        let due = c.details[0].deadline_ms;
        assert!(due.is_some());
        h.run(1100, false, |ctx, out| c.stop(LoopStop::Normal, ctx, out));
        assert_eq!(c.details[0].deadline_ms, due, "kept");
        assert!(!h.run(2500, false, |ctx, out| c.update(ctx, out)).iter().any(|e| matches!(e, LoopEmit::Start { part: LoopPart::Detail(_), .. })), "a stopping loop fires none");
        h.run(2600, false, |ctx, out| c.resume_from_stop(ctx, out));
        let fired = h.run(2700, false, |ctx, out| c.update(ctx, out));
        assert!(fired.iter().any(|e| matches!(e, LoopEmit::Start { part: LoopPart::Detail(0), .. })), "the overdue detail fires: {fired:?}");
    }

    /// Halo 2's deleted loop (`0x42D490`): a track impulse is taken from
    /// the controller so the loop's stop no longer cuts it; a main voice is
    /// not an overlap.
    #[test]
    fn forget_overlap_takes_a_track_impulse_from_the_loop() {
        let (mut h, def) = titled(GameId::Halo2, TrackFlags { fade_in_at_start: true, ..TrackFlags::default() });
        let mut c = LoopingSoundController::new(def, 7);
        let (main, _) = main_start(&h.run(1000, false, |ctx, out| c.start(ctx, out)));
        let again = h.run(1100, false, |ctx, out| c.replay_in(ctx, out));
        let impulse = again
            .iter()
            .find_map(|e| match e {
                LoopEmit::Start { request, part: LoopPart::TrackOverlap(0), .. } => Some(*request),
                _ => None,
            })
            .expect("the `in` impulse");
        assert!(!c.forget_overlap(main), "a main voice");
        assert!(c.forget_overlap(impulse));
        assert!(!c.owns(impulse));
        let stopped = h.run(1200, false, |ctx, out| c.stop(LoopStop::Immediate, ctx, out));
        assert!(!stopped.iter().any(|e| matches!(e, LoopEmit::Cancel { request, .. } | LoopEmit::Release { request, .. } if *request == impulse)), "{stopped:?}");
    }

    // ---- details when the loop stops or is deleted (`detail_stop`) ----

    /// A detail-only loop of `game` whose one detail (`flags`, `fade out
    /// duration` `fade_out_s`) plays a sound of a class that stops when
    /// attached to an object (`speech`: the class's `is speech`) or not;
    /// started at 1000 ms and updated until the detail fires. Returns the
    /// harness, the controller and the detail's request.
    fn playing_detail(game: GameId, flags: DetailFlags, fade_out_s: f32, speech: bool) -> (Harness, LoopingSoundController, RequestId) {
        let mut h = Harness::new();
        h.game = game;
        let mut class = SoundClass::unlimited(0, "c", 1.0, 10.0);
        class.is_speech = speech;
        h.lookup.tables.classes = Arc::new(SoundClasses { game, classes: vec![class], source: String::new(), notes: Vec::new() });
        let mut d = (*h.lookup.sounds["detail"]).clone();
        d.game = game;
        d.class = Some(0);
        h.lookup.sounds.insert("detail".to_owned(), Arc::new(d));
        let detail = LoopDetail { name: "d".into(), sound: Some("detail".into()), period_bounds: (1.0, 1.0), flags, fade_out_s, ..LoopDetail::default() };
        let mut def = (*definition(Vec::new(), vec![detail])).clone();
        def.game = game;
        let mut c = LoopingSoundController::new(Arc::new(def), 7);
        h.run(1000, false, |ctx, out| c.start(ctx, out));
        for ms in (1100..=8000).step_by(100) {
            let emits = h.run(ms, false, |ctx, out| c.update(ctx, out));
            if let Some(request) = emits.iter().find_map(|e| match e {
                LoopEmit::Start { request, part: LoopPart::Detail(0), .. } => Some(*request),
                _ => None,
            }) {
                return (h, c, request);
            }
        }
        panic!("{game:?}: the detail never fired");
    }

    /// What the stop emitted for `request`: `Some(fade_ms)` for a release
    /// (a fade, `ms + 1`), `Some(0.0)` for a cut, `None` for nothing.
    fn stop_of(emits: &[LoopEmit], request: RequestId) -> Option<f32> {
        emits.iter().find_map(|e| match e {
            LoopEmit::Release { request: r, fade_ms, .. } | LoopEmit::Cancel { request: r, fade_ms } if *r == request => Some(*fade_ms),
            _ => None,
        })
    }

    #[test]
    fn detail_stop_follows_each_titles_tracker() {
        let none = DetailFlags::default();
        let stop_with_loop = DetailFlags { stop_with_loop: true, ..DetailFlags::default() };
        let dont_fade = DetailFlags { dont_fade_with_loop: true, ..DetailFlags::default() };
        // Halo CE (0x886B30 / 0x8829A0) and Halo 2 (0x4F1150 / 0x42D490):
        // tracked while the loop lives; on deletion untracked, or cut for a
        // class that stops with its object.
        for game in [GameId::HaloCe, GameId::Halo2] {
            assert_eq!(detail_stop(game, &none, 0.0, false, false), DetailStop::Tracked, "{game:?}");
            assert_eq!(detail_stop(game, &none, 0.0, false, true), DetailStop::Tracked, "{game:?}");
            assert_eq!(detail_stop(game, &none, 0.0, true, false), DetailStop::Untracked, "{game:?}");
            assert_eq!(detail_stop(game, &none, 0.0, true, true), DetailStop::Cut, "{game:?}");
        }
        // Halo 3 / ODST: `stop with loop` fades over 3 s on a stop or a
        // deletion, whatever the class (the long tail comes first).
        for game in [GameId::Halo3, GameId::Halo3Odst] {
            for deleted in [false, true] {
                for class_stops in [false, true] {
                    assert_eq!(detail_stop(game, &stop_with_loop, 0.0, deleted, class_stops), DetailStop::Fade(3000.0), "{game:?}");
                }
            }
            assert_eq!(detail_stop(game, &none, 0.0, false, true), DetailStop::Tracked, "{game:?}");
            assert_eq!(detail_stop(game, &none, 0.0, true, false), DetailStop::Untracked, "{game:?}");
            assert_eq!(detail_stop(game, &none, 0.0, true, true), DetailStop::Cut, "{game:?}");
        }
        // Reach (0x14026EF90 / 0x1400C7A10 / 0x1400C7800).
        let reach = GameId::HaloReach;
        assert_eq!(detail_stop(reach, &none, 0.5, false, false), DetailStop::Fade(500.0));
        assert_eq!(detail_stop(reach, &none, 0.5, true, true), DetailStop::Fade(500.0), "the stop bit's fade comes before the class");
        assert_eq!(detail_stop(reach, &none, 0.0, false, false), DetailStop::Cut, "no fade time: retired at once (reason 3)");
        assert_eq!(detail_stop(reach, &none, 0.0, true, false), DetailStop::Cut);
        assert_eq!(detail_stop(reach, &dont_fade, 0.5, false, false), DetailStop::Tracked);
        assert_eq!(detail_stop(reach, &dont_fade, 0.5, true, false), DetailStop::Untracked);
        assert_eq!(detail_stop(reach, &dont_fade, 0.5, true, true), DetailStop::Cut);
    }

    /// Ares `track_loop_detail_impulse_sound` (`:2007–2010`) and
    /// `refresh_sounds` (`sound_manager.cpp:3382–3384`); ODST `0x14056FDB0`
    /// and `0x140335FA0`: a `stop with loop` detail fades linearly over 3 s
    /// on the loop's stop, not cut, and the loop's later deletion leaves
    /// that fade alone.
    #[test]
    fn halo3_and_odst_stop_with_loop_fades_a_detail_over_3_s() {
        for game in [GameId::Halo3, GameId::Halo3Odst] {
            let flags = DetailFlags { stop_with_loop: true, ..DetailFlags::default() };
            let (mut h, mut c, detail) = playing_detail(game, flags, 0.0, false);
            let stopped = h.run(9000, false, |ctx, out| c.stop(LoopStop::Normal, ctx, out));
            assert_eq!(stop_of(&stopped, detail), Some(3001.0), "{game:?}: {stopped:?}");
            assert!(matches!(stopped.iter().find(|e| matches!(e, LoopEmit::Release { request, .. } if *request == detail)), Some(LoopEmit::Release { .. })), "{game:?}: a fade, not a cut");
            let deleted = h.run(9100, false, |ctx, out| c.stop(LoopStop::Immediate, ctx, out));
            assert_eq!(stop_of(&deleted, detail), None, "{game:?}: the fade already under way runs on");
            assert!(c.take_untracked_details().is_empty());
            // Deleted outright: the same 3 s fade.
            let (mut h, mut c, detail) = playing_detail(game, flags, 0.0, true);
            let deleted = h.run(9000, false, |ctx, out| c.stop(LoopStop::Immediate, ctx, out));
            assert_eq!(stop_of(&deleted, detail), Some(3001.0), "{game:?}: {deleted:?}");
        }
    }

    /// A deleted loop's detail without a stop rule plays on untracked in
    /// Halo CE, Halo 2, Halo 3, ODST and (with `don't fade with loop`)
    /// Reach, unless its class stops when attached to an object, which
    /// cuts it. The controller lets go of it and can finish.
    #[test]
    fn a_deleted_loops_detail_plays_on_untracked_unless_its_class_stops() {
        let cases = [
            (GameId::HaloCe, DetailFlags::default()),
            (GameId::Halo2, DetailFlags::default()),
            (GameId::Halo3, DetailFlags::default()),
            (GameId::Halo3Odst, DetailFlags::default()),
            (GameId::HaloReach, DetailFlags { dont_fade_with_loop: true, ..DetailFlags::default() }),
        ];
        for (game, flags) in cases {
            let (mut h, mut c, detail) = playing_detail(game, flags, 0.5, false);
            let deleted = h.run(9000, false, |ctx, out| c.stop(LoopStop::Immediate, ctx, out));
            assert_eq!(stop_of(&deleted, detail), None, "{game:?}: {deleted:?}");
            assert!(!c.owns(detail), "{game:?}: no longer the loop's");
            assert!(c.is_finished(), "{game:?}: the loop does not wait for it");
            assert_eq!(c.take_untracked_details(), vec![detail], "{game:?}");
            assert!(c.take_untracked_details().is_empty(), "{game:?}: taken once");

            let (mut h, mut c, detail) = playing_detail(game, flags, 0.5, true);
            let deleted = h.run(9000, false, |ctx, out| c.stop(LoopStop::Immediate, ctx, out));
            assert_eq!(stop_of(&deleted, detail), Some(0.0), "{game:?}: its class stops it with the loop: {deleted:?}");
            assert!(matches!(deleted.iter().find(|e| matches!(e, LoopEmit::Cancel { request, .. } if *request == detail)), Some(LoopEmit::Cancel { .. })), "{game:?}");
            assert!(c.take_untracked_details().is_empty(), "{game:?}");
        }
    }

    /// While the loop plays its stop, the detail's tracker still follows
    /// it (Halo CE, Halo 2, Halo 3 / ODST without `stop with loop`, Reach
    /// with `don't fade with loop`): a normal stop leaves it playing.
    #[test]
    fn a_normal_stop_leaves_a_tracked_detail_playing() {
        let cases = [
            (GameId::HaloCe, DetailFlags::default()),
            (GameId::Halo2, DetailFlags::default()),
            (GameId::Halo3, DetailFlags::default()),
            (GameId::Halo3Odst, DetailFlags::default()),
            (GameId::HaloReach, DetailFlags { dont_fade_with_loop: true, ..DetailFlags::default() }),
        ];
        for (game, flags) in cases {
            let (mut h, mut c, detail) = playing_detail(game, flags, 0.5, true);
            let stopped = h.run(9000, false, |ctx, out| c.stop(LoopStop::Normal, ctx, out));
            assert_eq!(stop_of(&stopped, detail), None, "{game:?}: {stopped:?}");
            assert!(c.owns(detail), "{game:?}");
            assert!(!c.is_finished(), "{game:?}: the loop waits for it");
        }
    }

    /// Reach `0x14026EF90`: without `don't fade with loop`, the loop's stop
    /// or deletion fades the detail by its own `fade out duration`, and a
    /// zero duration retires it at once (`0x1400C7A10`: `0x1400CF7D0(sound,
    /// 3)`).
    #[test]
    fn reach_a_detail_fades_by_its_own_fade_or_is_cut_without_one() {
        let reach = GameId::HaloReach;
        let (mut h, mut c, detail) = playing_detail(reach, DetailFlags::default(), 0.5, false);
        let stopped = h.run(9000, false, |ctx, out| c.stop(LoopStop::Normal, ctx, out));
        assert_eq!(stop_of(&stopped, detail), Some(501.0), "{stopped:?}");
        let deleted = h.run(9100, false, |ctx, out| c.stop(LoopStop::Immediate, ctx, out));
        assert_eq!(stop_of(&deleted, detail), None, "the fade under way runs on");

        let (mut h, mut c, detail) = playing_detail(reach, DetailFlags::default(), 0.0, false);
        let stopped = h.run(9000, false, |ctx, out| c.stop(LoopStop::Normal, ctx, out));
        assert!(matches!(stopped.iter().find(|e| matches!(e, LoopEmit::Cancel { request, .. } | LoopEmit::Release { request, .. } if *request == detail)), Some(LoopEmit::Cancel { fade_ms, .. }) if *fade_ms == 0.0), "{stopped:?}");

        let (mut h, mut c, detail) = playing_detail(reach, DetailFlags::default(), 0.75, true);
        let deleted = h.run(9000, false, |ctx, out| c.stop(LoopStop::Immediate, ctx, out));
        assert_eq!(stop_of(&deleted, detail), Some(751.0), "the stop bit's fade, whatever the class: {deleted:?}");
    }

    /// The preview's own teardown (`LoopStop::Fade`: the world retired)
    /// fades every detail by its duration, whatever the title's rule.
    #[test]
    fn a_teardown_fade_fades_every_detail() {
        for game in [GameId::HaloCe, GameId::Halo2, GameId::Halo3, GameId::HaloReach] {
            let (mut h, mut c, detail) = playing_detail(game, DetailFlags::default(), 0.0, false);
            let closed = h.run(9000, false, |ctx, out| c.stop(LoopStop::Fade(60.0), ctx, out));
            assert_eq!(stop_of(&closed, detail), Some(61.0), "{game:?}: {closed:?}");
            assert!(c.take_untracked_details().is_empty(), "{game:?}");
        }
    }

    /// The titles that pick a running loop's pitch ranges again at every
    /// update.
    const RANGED: [GameId; 4] = [GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach];

    /// Pitch ranges that touch, and ranges that share 500..700 cents.
    const TOUCHING: [(f32, f32); 2] = [(0.0, 600.0), (600.0, 1200.0)];
    const OVERLAPPING: [(f32, f32); 2] = [(0.0, 700.0), (500.0, 1200.0)];

    /// A loop of `game` whose one track names a `loop` alone. The scale
    /// moves that sound's pitch over 0..1200 cents, and it has a pitch range
    /// at each of `bends`, recorded at the middle.
    fn ranged_loop(game: GameId, bends: &[(f32, f32)], edit: impl FnOnce(&mut SoundDefinition, &mut LoopTrack)) -> (Harness, LoopingSoundController) {
        let (mut h, def) = titled(game, TrackFlags::default());
        let mut def = (*def).clone();
        let mut body = (*h.lookup.sounds["body"]).clone();
        let range = body.pitch_ranges.remove(0);
        body.pitch_ranges = bends.iter().map(|&(low, high)| SoundPitchRange { bend_bounds: (low, high), natural_pitch: (low + high) / 2.0, ..range.clone() }).collect();
        body.scale = SoundScale { pitch_modifier_cents: (0, 1200), pitch_modifier_ratio: (game == GameId::HaloCe).then_some((1.0, 2.0)), present: true, ..SoundScale::default() };
        let track = &mut def.tracks[0];
        track.r#in = None;
        track.out = None;
        edit(&mut body, track);
        h.lookup.sounds.insert("body".to_owned(), Arc::new(body));
        (h, LoopingSoundController::new(Arc::new(def), 7))
    }

    /// Start the loop at 1000 ms: its primary, and all it emitted.
    fn start_at_scale(h: &mut Harness, c: &mut LoopingSoundController, scale: f32) -> (RequestId, Vec<LoopEmit>) {
        h.scale = scale;
        let emits = h.run(1000, false, |ctx, out| c.start(ctx, out));
        (main_start(&emits).0, emits)
    }

    fn update_at_scale(h: &mut Harness, c: &mut LoopingSoundController, ms: u64, scale: f32) -> Vec<LoopEmit> {
        h.scale = scale;
        h.run(ms, false, |ctx, out| c.update(ctx, out))
    }

    /// Report that `request`, still in its first queue, plays piece `seq`.
    fn play_piece(h: &mut Harness, c: &mut LoopingSoundController, ms: u64, request: RequestId, seq: u32) -> Vec<LoopEmit> {
        h.run(ms, false, |ctx, out| c.feedback(&PlaybackFeedback::PieceStarted { request, generation: QueueGeneration(0), seq, frame: 0 }, ctx, out))
    }

    /// The sounds `emits` start in a pitch range of their own, each with its
    /// first piece.
    fn range_starts(emits: &[LoopEmit]) -> Vec<(RequestId, Piece)> {
        emits
            .iter()
            .filter_map(|e| match e {
                LoopEmit::Start { request, part: LoopPart::TrackRange(0), pieces, .. } => Some((*request, pieces[0].clone())),
                _ => None,
            })
            .collect()
    }

    /// The one sound [`range_starts`] finds, and its pitch range.
    fn one_range_start(game: GameId, emits: &[LoopEmit]) -> (RequestId, u16) {
        match range_starts(emits).as_slice() {
            [(request, piece)] => (*request, piece.choice.pitch_range),
            _ => panic!("{game:?}: expected one new range: {emits:?}"),
        }
    }

    fn range_fades(emits: &[LoopEmit]) -> Vec<LoopEmit> {
        emits.iter().filter(|e| matches!(e, LoopEmit::CrossfadePitchRange { .. })).cloned().collect()
    }

    /// The voices `emits` stop at once.
    fn cut(emits: &[LoopEmit]) -> Vec<RequestId> {
        emits
            .iter()
            .filter_map(|e| match e {
                LoopEmit::Cancel { request, fade_ms } if *fade_ms == 0.0 => Some(*request),
                _ => None,
            })
            .collect()
    }

    /// The pitch (cents) and level (dB) the controller gives `request`.
    fn voice_of(c: &LoopingSoundController, request: RequestId) -> (f32, f32) {
        let voice = c.track_voice(request).expect("a loop sound of the track");
        (voice.pitch_cents, voice.gain_db)
    }

    fn near(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-2
    }

    /// `maximum bend per second` holds the pitch of a running loop back in
    /// every title (Halo 2 tag_test `0x4F2830`, Halo 3 Sapien `0x1406061A0`,
    /// ODST tag_test `0x140571CA0`, Reach Sapien `0x140753950`, Halo CE
    /// tag_test `0x886E60`). Once the loop stops, only Halo CE's pitch moves
    /// on.
    #[test]
    fn a_running_loops_pitch_slides_to_its_scale() {
        for game in [GameId::HaloCe, GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach] {
            let halo1 = game == GameId::HaloCe;
            let (mut h, mut c) = ranged_loop(game, &[(0.0, 0.0)], |body, track| {
                body.playback.maximum_bend_per_second = 600.0;
                track.fade_out_s = 1.0;
            });
            let (request, _) = start_at_scale(&mut h, &mut c, 0.0);
            assert_eq!(c.track_voice(request).is_none(), halo1, "{game:?}: a Halo CE channel starts at the scale's own pitch");
            for (ms, scale, expected) in [(1100, 1.0, 60.0), (1600, 1.0, 360.0), (1700, 0.0, 300.0), (4000, 0.0, 0.0), (4100, 1.0, 60.0)] {
                update_at_scale(&mut h, &mut c, ms, scale);
                let (pitch, _) = voice_of(&c, request);
                assert!((pitch - expected).abs() < 0.05, "{game:?} at {ms}: {pitch}, not {expected}");
            }
            h.run(4200, false, |ctx, out| c.stop(LoopStop::Normal, ctx, out));
            update_at_scale(&mut h, &mut c, 4300, 1.0);
            let expected = if halo1 { 180.0 } else { 60.0 };
            let (pitch, _) = voice_of(&c, request);
            assert!((pitch - expected).abs() < 0.05, "{game:?}, stopped: {pitch}, not {expected}");
        }
    }

    /// One pitch range at a time: when another suits the pitch better, a
    /// sound of it takes the track over with the primary's random pitch, in
    /// an equal-power crossfade of 0.75 s. Moving back before that ends
    /// brings the sound that was leaving back.
    #[test]
    fn a_loop_crossfades_to_the_pitch_range_its_pitch_moves_into() {
        for game in RANGED {
            let (mut h, mut c) = ranged_loop(game, &TOUCHING, |body, _| body.playback.random_pitch_bounds = (-50.0, 50.0));
            let (low, emits) = start_at_scale(&mut h, &mut c, 0.25);
            let pieces = track_starts(&emits).remove(0).1;
            assert!(pieces.iter().all(|p| p.choice.pitch_range == 0), "{game:?}: {pieces:?}");
            let random = pieces[0].pitch_cents + 300.0;
            let emits = update_at_scale(&mut h, &mut c, 1100, 0.3);
            assert!(range_starts(&emits).is_empty() && range_fades(&emits).is_empty(), "{game:?}: the range still suits: {emits:?}");

            let emits = update_at_scale(&mut h, &mut c, 1200, 0.75);
            let (high, range) = one_range_start(game, &emits);
            assert_eq!(range, 1, "{game:?}");
            assert!(near(range_starts(&emits)[0].1.pitch_cents + 900.0, random), "{game:?}: the primary's random pitch: {emits:?}");
            assert_eq!(range_fades(&emits), [LoopEmit::CrossfadePitchRange { outgoing: low, incoming: high, gain_db: 0.0, from_silence: true, fade_ms: 751.0 }], "{game:?}");
            assert_eq!(appended(&emits, high), [[PieceKind::Loop]], "{game:?}: its queue is filled");
            assert_eq!(c.snapshot()[0].request, Some(high), "{game:?}");
            assert!(c.is_linked_voice(low) && !c.is_linked_voice(high), "{game:?}");
            assert_eq!((c.held_gain_db(low), c.held_gain_db(high)), (Some(SILENT_DB), Some(0.0)), "{game:?}");
            for request in [low, high] {
                let (pitch, level) = voice_of(&c, request);
                assert!(near(pitch, 900.0) && level == 0.0, "{game:?}: both play the loop's pitch: {pitch} at {level} dB");
            }

            let emits = update_at_scale(&mut h, &mut c, 1500, 0.25);
            assert!(range_starts(&emits).is_empty(), "{game:?}: nothing new: {emits:?}");
            assert_eq!(range_fades(&emits), [LoopEmit::CrossfadePitchRange { outgoing: high, incoming: low, gain_db: 0.0, from_silence: false, fade_ms: 751.0 }], "{game:?}");
            assert_eq!(c.snapshot()[0].request, Some(low), "{game:?}");
            assert!(cut(&update_at_scale(&mut h, &mut c, 2250, 0.25)).is_empty(), "{game:?}");
            assert_eq!(cut(&update_at_scale(&mut h, &mut c, 2251, 0.25)), [high], "{game:?}: the one left behind ends with its fade");
            assert!(c.owns(high), "{game:?}: the loop's until it reports its end");
            h.run(2260, false, |ctx, out| c.feedback(&PlaybackFeedback::Ended { request: high, reason: SilenceReason::Cancelled, frame: 0 }, ctx, out));
            assert!(!c.owns(high) && c.owns(low), "{game:?}");
            let again = one_range_start(game, &update_at_scale(&mut h, &mut c, 2300, 0.75));
            assert!(again.0 != high && again.1 == 1, "{game:?}: an ended sound does not come back");
        }
    }

    /// Overlapping pitch ranges: each range the pitch is inside has a sound
    /// of its own, at the level the pitch gives that range, and a range the
    /// pitch leaves stops at once. Reach starts one at the floor and gives
    /// it its level at the next update.
    #[test]
    fn overlapping_pitch_ranges_play_together() {
        // Halfway through the shared 500..700: half the power, over the floor.
        let floor = 10f32.powf(MINIMUM_RANGE_GAIN_DB / 20.0);
        let shared = 20.0 * (floor + (1.0 - floor) * 0.5f32.sqrt()).log10();
        for game in RANGED {
            let new_level = |level: f32| if game == GameId::HaloReach { MINIMUM_RANGE_GAIN_DB } else { level };
            let (mut h, mut c) = ranged_loop(game, &OVERLAPPING, |_, _| {});
            let (low, emits) = start_at_scale(&mut h, &mut c, 0.25);
            assert!(range_starts(&emits).is_empty(), "{game:?}: {emits:?}");
            assert_eq!(voice_of(&c, low).1, 0.0, "{game:?}");

            let emits = update_at_scale(&mut h, &mut c, 1100, 0.5);
            let (high, range) = one_range_start(game, &emits);
            assert_eq!(range, 1, "{game:?}");
            assert!(range_fades(&emits).is_empty() && cut(&emits).is_empty(), "{game:?}: {emits:?}");
            assert_eq!(c.snapshot()[0].request, Some(low), "{game:?}");
            assert!(near(voice_of(&c, low).1, shared) && near(voice_of(&c, high).1, new_level(shared)), "{game:?}: {:?} {:?}", voice_of(&c, low), voice_of(&c, high));
            let emits = update_at_scale(&mut h, &mut c, 1200, 0.5);
            assert!(range_starts(&emits).is_empty(), "{game:?}: {emits:?}");
            assert!(near(voice_of(&c, low).1, shared) && near(voice_of(&c, high).1, shared), "{game:?}");

            // Out of the lower range: the other one leads the track.
            let emits = update_at_scale(&mut h, &mut c, 1300, 0.75);
            assert_eq!(cut(&emits), [low], "{game:?}: {emits:?}");
            assert!(range_starts(&emits).is_empty() && range_fades(&emits).is_empty(), "{game:?}: {emits:?}");
            assert_eq!(c.snapshot()[0].request, Some(high), "{game:?}");
            assert_eq!(voice_of(&c, high).1, 0.0, "{game:?}");

            // Straight across: a new sound of the lower range leads.
            let emits = update_at_scale(&mut h, &mut c, 1400, 0.25);
            let (again, range) = one_range_start(game, &emits);
            assert_eq!((range, cut(&emits)), (0, vec![high]), "{game:?}: {emits:?}");
            assert_eq!(c.snapshot()[0].request, Some(again), "{game:?}");
            assert_eq!(voice_of(&c, again).1, new_level(0.0), "{game:?}");

            // A loop that starts there starts both.
            let (mut h, mut c) = ranged_loop(game, &OVERLAPPING, |_, _| {});
            let (_, emits) = start_at_scale(&mut h, &mut c, 0.5);
            assert_eq!(one_range_start(game, &emits).1, 1, "{game:?}");
        }
    }

    /// An `in` leads its own sound into the body. Halo 2, Halo 3 and ODST
    /// count only sounds started as loops, so each overlapping range starts
    /// again and the first sound loops on beside them. Reach counts it.
    #[test]
    fn a_body_its_in_led_into_starts_again_before_reach() {
        for game in RANGED {
            let (mut h, mut c) = ranged_loop(game, &OVERLAPPING, |_, track| track.r#in = Some("in".into()));
            let (first, emits) = start_at_scale(&mut h, &mut c, 0.25);
            assert_eq!(main_start(&emits).1, [PieceKind::In, PieceKind::Loop], "{game:?}");
            play_piece(&mut h, &mut c, 1010, first, 0);
            assert!(range_starts(&update_at_scale(&mut h, &mut c, 1100, 0.25)).is_empty(), "{game:?}: the `in` has one range");
            play_piece(&mut h, &mut c, 1200, first, 1);
            let emits = update_at_scale(&mut h, &mut c, 1210, 0.25);
            assert!(cut(&emits).is_empty(), "{game:?}: {emits:?}");
            if game == GameId::HaloReach {
                assert!(range_starts(&emits).is_empty(), "{emits:?}");
                assert_eq!(c.snapshot()[0].request, Some(first));
                continue;
            }
            let (body, range) = one_range_start(game, &emits);
            assert_eq!((range, c.snapshot()[0].request), (0, Some(body)), "{game:?}");
            assert!(c.is_linked_voice(first), "{game:?}");
            assert!(range_starts(&update_at_scale(&mut h, &mut c, 1300, 0.25)).is_empty(), "{game:?}: once");
            assert_eq!(appended(&play_piece(&mut h, &mut c, 1400, first, 2), first), [[PieceKind::Loop]], "{game:?}: the first loops on");
        }
    }

    /// A loop sound of overlapping ranges takes no change of state: neither
    /// an `out` that does not fade nor an alternate that does not crossfade
    /// ever plays on it, and it loops on. A sound of ranges that only touch
    /// takes both.
    #[test]
    fn a_loop_sound_of_overlapping_ranges_takes_no_change_of_state() {
        let changes = |emits: &[LoopEmit]| emits.iter().any(|e| matches!(e, LoopEmit::Queue { mode: QueueMode::AfterCurrent, .. }));
        for game in RANGED {
            for (bends, takes) in [(TOUCHING, true), (OVERLAPPING, false)] {
                let (mut h, mut c) = ranged_loop(game, &bends, |_, track| track.out = Some("out".into()));
                let (request, _) = start_at_scale(&mut h, &mut c, 0.25);
                let emits = h.run(1100, false, |ctx, out| c.stop(LoopStop::Normal, ctx, out));
                assert_eq!(changes(&emits), takes, "{game:?} {bends:?}: {emits:?}");
                let fed = appended(&play_piece(&mut h, &mut c, 1200, request, 1), request);
                assert_eq!(fed.is_empty(), takes, "{game:?} {bends:?}: {fed:?}");

                let (mut h, mut c) = ranged_loop(game, &bends, |_, track| track.alt_loop = Some("alt body".into()));
                start_at_scale(&mut h, &mut c, 0.25);
                let emits = h.run(1100, true, |ctx, out| c.update(ctx, out));
                assert_eq!(changes(&emits), takes, "{game:?} {bends:?}: {emits:?}");
            }
        }
    }

    /// A body after an `in` keeps the random pitch the sound was created
    /// with, and takes the range that pitch alone picks: the scale's is not
    /// counted (Halo CE tag_test `0x886E60`, Halo 2 tag_test `0x4F38B0`,
    /// ODST tag_test `0x140572B30`, Reach Sapien `0x140754B10`).
    #[test]
    fn a_body_after_an_in_keeps_the_sounds_random_pitch() {
        for game in [GameId::HaloCe, GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach] {
            let (mut h, mut c) = ranged_loop(game, &[(-100.0, 100.0), (600.0, 1200.0)], |body, track| {
                body.playback.random_pitch_bounds = (-20.0, 20.0);
                track.r#in = Some("in".into());
            });
            let mut intro = (*h.lookup.sounds["in"]).clone();
            intro.playback.random_pitch_bounds = (-50.0, -40.0);
            h.lookup.sounds.insert("in".to_owned(), Arc::new(intro));
            let (_, emits) = start_at_scale(&mut h, &mut c, 1.0);
            let pieces = track_starts(&emits).remove(0).1;
            assert_eq!(kinds(&pieces), [PieceKind::In, PieceKind::Loop], "{game:?}");
            let random = pieces[0].pitch_cents;
            assert!((-50.1..=-39.9).contains(&random), "{game:?}: {random}");
            assert_eq!(pieces[1].choice.pitch_range, 0, "{game:?}");
            assert!(near(pieces[1].pitch_cents, random), "{game:?}: {} after {random}", pieces[1].pitch_cents);
        }
    }

    /// With overlapping ranges a lost primary's place goes to the sound of
    /// the other range, and the next update starts whichever range has none.
    #[test]
    fn a_lost_sound_of_overlapping_ranges_starts_again() {
        for game in RANGED {
            let (mut h, mut c) = ranged_loop(game, &OVERLAPPING, |_, _| {});
            let (low, emits) = start_at_scale(&mut h, &mut c, 0.5);
            let (high, _) = one_range_start(game, &emits);
            assert_eq!(c.lose_voice(low), Some(0), "{game:?}");
            assert_eq!(c.snapshot()[0].request, Some(high), "{game:?}");
            let emits = update_at_scale(&mut h, &mut c, 1100, 0.5);
            assert!(track_starts(&emits).is_empty(), "{game:?}: the track has a primary: {emits:?}");
            let (again, range) = one_range_start(game, &emits);
            assert_eq!((range, c.snapshot()[0].request), (0, Some(again)), "{game:?}: the best range's new sound leads");
            assert_eq!(c.lose_voice(high), None, "{game:?}: beside the primary");
            assert_eq!(one_range_start(game, &update_at_scale(&mut h, &mut c, 1200, 0.5)).1, 1, "{game:?}");
        }
    }

    /// A crossfade to the alternate body takes out every range's sound of
    /// the body it leaves in Reach. The earlier titles fade the primary and
    /// the others loop on.
    #[test]
    fn an_alternate_crossfade_takes_every_range_out_in_reach_alone() {
        for game in RANGED {
            let reach = game == GameId::HaloReach;
            let (mut h, mut c) = ranged_loop(game, &OVERLAPPING, |_, track| {
                track.flags.crossfade_alt_loop = true;
                track.alt_loop = Some("alt body".into());
                track.alt_crossfade_s = 1.0;
            });
            let (low, emits) = start_at_scale(&mut h, &mut c, 0.5);
            let (high, _) = one_range_start(game, &emits);
            let emits = h.run(1100, true, |ctx, out| c.update(ctx, out));
            let fades = |request: RequestId| emits.contains(&LoopEmit::SetGain { request, gain_db: SILENT_DB, ramp_ms: 1001.0 });
            assert_eq!((fades(low), fades(high)), (true, reach), "{game:?}: {emits:?}");
            let ended = cut(&h.run(2101, true, |ctx, out| c.update(ctx, out)));
            assert_eq!((ended.contains(&low), ended.contains(&high)), (true, reach), "{game:?}: {ended:?}");
            assert_eq!(c.is_linked_voice(high), !reach, "{game:?}");
        }
    }

    /// Halo CE picks a channel's range at the pitch the channel has reached,
    /// not at the one the scale asks for (tag_test `0x886E60`).
    #[test]
    fn halo_ce_changes_pitch_range_when_the_channel_gets_there() {
        let (mut h, mut c) = ranged_loop(GameId::HaloCe, &TOUCHING, |body, _| body.playback.maximum_bend_per_second = 600.0);
        let (request, _) = start_at_scale(&mut h, &mut c, 0.0);
        play_piece(&mut h, &mut c, 1000, request, 0);
        let mut changes = |ms: u64| update_at_scale(&mut h, &mut c, ms, 1.0).iter().any(|e| matches!(e, LoopEmit::Start { part: LoopPart::HaloCePitchChange { outgoing, .. }, .. } if *outgoing == request));
        assert!(!changes(1100), "60 cents");
        assert!(!changes(1900), "540 cents");
        assert!(changes(2100), "660 cents");
    }

    // ---- a tag edit while the loop runs (`take_edit`) ----

    /// A running loop of `tracks`, with the request of its first track.
    fn running(tracks: Vec<LoopTrack>) -> (Harness, LoopingSoundController, RequestId) {
        let mut h = Harness::new();
        let mut c = LoopingSoundController::new(definition(tracks, Vec::new()), 7);
        let (request, _) = main_start(&h.run(1000, false, |ctx, out| c.start(ctx, out)));
        (h, c, request)
    }

    /// The first piece of `request` ends and its second one plays.
    fn second_piece(h: &mut Harness, c: &mut LoopingSoundController, request: RequestId) {
        for event in [
            PlaybackFeedback::PieceStarted { request, generation: QueueGeneration(0), seq: 0, frame: 0 },
            PlaybackFeedback::PieceConsumed { request, generation: QueueGeneration(0), seq: 0, frame: 0 },
            PlaybackFeedback::PieceStarted { request, generation: QueueGeneration(0), seq: 1, frame: 0 },
        ] {
            h.run(1500, false, |ctx, out| c.feedback(&event, ctx, out));
        }
    }

    /// Hands `c` its own definition with `change` made to it.
    fn edit(h: &mut Harness, c: &mut LoopingSoundController, change: impl FnOnce(&mut LoopingSoundDefinition)) -> (bool, Vec<LoopEmit>) {
        let mut edited = (*c.definition).clone();
        change(&mut edited);
        let mut taken = false;
        let emits = h.run(1600, false, |ctx, out| taken = c.take_edit(Arc::new(edited), ctx, out));
        (taken, emits)
    }

    #[test]
    fn a_tracks_edited_gain_moves_its_voice_and_starts_nothing() {
        let (mut h, mut c, request) = running(vec![track()]);
        second_piece(&mut h, &mut c, request);
        assert_eq!(edit(&mut h, &mut c, |_| {}), (true, Vec::new()), "nothing changed");
        assert_eq!(edit(&mut h, &mut c, |d| d.tracks[0].gain_db = -6.0), (true, vec![LoopEmit::SetGain { request, gain_db: -6.0, ramp_ms: 0.0 }]));
        assert_eq!(edit(&mut h, &mut c, |d| d.tracks[0].gain_db = -4.0), (true, vec![LoopEmit::SetGain { request, gain_db: -4.0, ramp_ms: 0.0 }]), "from the gain it started with");
        assert_eq!(edit(&mut h, &mut c, |d| d.tracks[0].gain_db = SILENT_DB), (true, vec![LoopEmit::SetGain { request, gain_db: SILENT_DB, ramp_ms: 0.0 }]), "the edit itself can silence a live voice");
    }

    /// The control gain takes the sound's change over; a piece drawn later
    /// has it in its own gain and must not have it twice.
    #[test]
    fn a_sounds_edited_gain_moves_the_voice_and_not_its_later_pieces() {
        let (mut h, mut c, request) = running(vec![track()]);
        second_piece(&mut h, &mut c, request);
        let mut quieter = (*h.lookup.sounds["body"]).clone();
        quieter.playback.gain_base_db -= 3.0;
        h.lookup.sounds.insert("body".to_owned(), Arc::new(quieter));
        assert_eq!(edit(&mut h, &mut c, |_| {}), (true, vec![LoopEmit::SetGain { request, gain_db: -3.0, ramp_ms: 0.0 }]));
        let consumed = PlaybackFeedback::PieceConsumed { request, generation: QueueGeneration(0), seq: 1, frame: 0 };
        let later = h.run(1700, false, |ctx, out| c.feedback(&consumed, ctx, out));
        assert!(matches!(later.as_slice(), [LoopEmit::Queue { mode: QueueMode::Append, pieces, .. }] if pieces.iter().all(|p| p.gain_db == 0.0)), "{later:?}");
    }

    /// The `in` plays while the edited body waits behind it: the voice keeps
    /// its level and the body is queued again.
    #[test]
    fn a_queued_sounds_edited_gain_is_queued_again() {
        let (mut h, mut c, request) = running(vec![track()]);
        h.run(1500, false, |ctx, out| c.feedback(&PlaybackFeedback::PieceStarted { request, generation: QueueGeneration(0), seq: 0, frame: 0 }, ctx, out));
        let choices: Vec<_> = c.tracks[0].pending.iter().skip(1).map(|q| (q.seq, q.piece.media)).collect();
        let mut quieter = (*h.lookup.sounds["body"]).clone();
        quieter.playback.gain_base_db -= 3.0;
        h.lookup.sounds.insert("body".to_owned(), Arc::new(quieter));
        let (taken, emits) = edit(&mut h, &mut c, |_| {});
        assert!(taken);
        match emits.as_slice() {
            [LoopEmit::Queue { request: r, mode: QueueMode::AfterCurrent, pieces, .. }] => {
                assert_eq!(*r, request);
                assert!(!pieces.is_empty() && pieces.iter().all(|p| p.kind == PieceKind::Loop && p.gain_db == -3.0), "{pieces:?}");
                assert_eq!(pieces.iter().map(|p| (p.seq, p.media)).collect::<Vec<_>>(), choices, "the edit does not draw any new permutations");
            }
            other => panic!("expected the body queued again, got {other:?}"),
        }
    }

    #[test]
    fn other_recordings_restart_their_track_alone() {
        let beside = LoopTrack { name: "beside".to_owned(), r#loop: Some("alt body".into()), ..LoopTrack::default() };
        let (mut h, mut c, request) = running(vec![track(), beside]);
        let replaced = c.snapshot()[1].request.expect("the second track plays");
        h.lookup.sounds.insert("alt body".to_owned(), sound("alt body", 900, 3));
        let (taken, emits) = edit(&mut h, &mut c, |_| {});
        assert!(taken);
        assert!(emits.contains(&LoopEmit::Cancel { request: replaced, fade_ms: 0.0 }), "{emits:?}");
        assert!(emits.iter().any(|e| matches!(e, LoopEmit::Start { part: LoopPart::Track(1), pieces, .. } if pieces.iter().all(|p| p.media.0 >= 900))), "{emits:?}");
        assert_eq!(emits.len(), 2, "{emits:?}");
        assert_eq!(c.snapshot()[0].request, Some(request), "the first track plays on");
    }

    #[test]
    fn an_edit_of_the_tracks_themselves_is_another_loop() {
        let (mut h, mut c, request) = running(vec![track()]);
        assert_eq!(edit(&mut h, &mut c, |d| d.tracks.push(track())), (false, Vec::new()));
        assert_eq!((c.definition.tracks.len(), c.snapshot()[0].request), (1, Some(request)), "the running loop is untouched");
    }
}
