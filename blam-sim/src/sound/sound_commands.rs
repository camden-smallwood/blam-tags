//! The vocabulary between the sound world (this crate) and the playback
//! session (`blam-audio`): what the world asks for, and what playback
//! reports back (spec §2.2, §2.4).
//!
//! **One writer.** Every game-rule decision is made here: which permutation
//! plays, when a loop moves from its intro to its body, when a detail fires,
//! what a stop plays. The session only executes: it plays each request's
//! queue of pieces gaplessly and reports each piece it starts and consumes.
//! The world tops the queue up on its next step (spec §2.3). The session
//! never draws a random number or chooses a successor; when a queue runs dry
//! it reports [`PlaybackFeedback::Starved`] and waits.
//!
//! Times are world times ([`TickTime`]); the session maps them to mix frames
//! (spec §4.1). Ops in one batch apply in order; two ops at the same time
//! keep their order (Stop then Play stays Stop then Play).

use std::path::PathBuf;
use std::sync::Arc;

use crate::game::world_clock::{Discontinuity, Tick, TickTime};
use crate::sound::sound_ids::{MediaId, OwnerId, QueueGeneration, RequestId, RoleId, WorldId};
use crate::sound::sound_environment_definitions::FilterPairs;
use crate::sound::sound_media::MediaRef;

/// Which part of a classic loop or impulse a piece is (Ares
/// `looping_sound_manager`'s track states, plus impulses and details).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PieceKind {
    /// A one-shot impulse.
    Impulse,
    /// A loop track's `in`.
    In,
    /// A loop track's `loop` (one permutation of its body).
    Loop,
    /// A loop track's `out`.
    Out,
    AltTransIn,
    AltLoop,
    AltTransOut,
    AltOut,
    /// A detail sound.
    Detail,
}

impl PieceKind {
    pub fn label(self) -> &'static str {
        match self {
            PieceKind::Impulse => "impulse",
            PieceKind::In => "in",
            PieceKind::Loop => "loop",
            PieceKind::Out => "out",
            PieceKind::AltTransIn => "alt trans in",
            PieceKind::AltLoop => "alt loop",
            PieceKind::AltTransOut => "alt trans out",
            PieceKind::AltOut => "alt out",
            PieceKind::Detail => "detail",
        }
    }

    /// Whether the controller expects another piece after this one.
    pub fn continues(self) -> bool {
        matches!(self, PieceKind::In | PieceKind::Loop | PieceKind::AltTransIn | PieceKind::AltLoop | PieceKind::AltTransOut)
    }
}

/// One recording the session plays in a request's queue, already chosen.
#[derive(Debug, Clone, PartialEq)]
pub struct Piece {
    /// Counts the request's pieces, never repeating within the request.
    pub seq: u32,
    pub media: MediaId,
    pub kind: PieceKind,
    /// The permutation's own gain and any per-piece adjustment, dB.
    pub gain_db: f32,
    /// The permutation's pitch, cents (before Doppler and scale).
    pub pitch_cents: f32,
    /// Fade this piece in over this many milliseconds (0: none).
    pub fade_in_ms: f32,
    /// Start this piece this many milliseconds before the previous one
    /// ends, crossfading the two (Reach's `crossfade alt loop`; 0: gapless).
    pub overlap_ms: f32,
    /// Frames into the recording to start at (a resumed loop).
    pub start_frame: u64,
    /// How the permutation was chosen, for the trace.
    pub choice: PieceChoice,
}

/// How a piece's permutation was chosen (for the trace and the card).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PieceChoice {
    pub pitch_range: u16,
    pub permutation: u16,
    /// The draws the selector made and why it took this one.
    pub note: String,
}

/// What to do with the pieces a request already has queued.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum QueueMode {
    /// Append after what is queued.
    Append,
    /// Drop what is queued but not started; play these after the current
    /// piece ends (a normal stop's `out`).
    AfterCurrent,
    /// Drop what is queued, fade the current piece out over `fade_ms` and
    /// start these at once (an alternate interruption, a forced stop).
    Now { fade_ms: f32 },
    /// Reach marker transition. Cut the named playing piece only if the
    /// named successor is still at the head of this queue generation.
    /// Carries no new pieces: the existing queue advances in place.
    AdvanceIfCurrent { playing_generation: QueueGeneration, playing_seq: u32, next_seq: u32 },
    /// Start these at once while the current piece keeps playing to its end
    /// (a crossfade flag: the incoming loop starts while a transition plays).
    Overlap,
}

/// Which mix bus a voice feeds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Bus {
    #[default]
    Scene,
    /// The listener's background ambience.
    Ambience,
    /// Dialogue, which ducking may lower other buses under.
    Dialogue,
    Music,
    /// An explicit audition; never stopped by the scene.
    Audition,
}

/// Where and how loud a voice is, as the world computed it this step
/// (`game_sound_spatialization`): the session ramps to it over the step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoiceSpatial {
    /// Linear amplitude from distance, cone, class and scale (everything but
    /// the permutation's own gain and the fades).
    pub gain: f32,
    /// The source's direction in listener space, unit: x forward, y left,
    /// z up. Ignored when `spatialized` is false.
    pub direction: [f32; 3],
    /// World units from the listener.
    pub distance: f32,
    /// Doppler and scale pitch, cents, added to the piece's own.
    pub pitch_cents: f32,
    /// Positional (panned by direction) or not (stereo beds, first-person,
    /// the listener's own sounds).
    pub spatialized: bool,
    /// How much feeds the listener's room (`0..=1`).
    pub wet: f32,
    /// Occlusion (a closed door, a room's portal loss), `0` none … `1`
    /// fully. With `obstruction` it moves the direct path's energy from the
    /// clean to the filtered send, and on its own the room send's
    /// (acoustic-dsp.md "Final send split", later-collision.md: dry filtered
    /// share `1 − (1 − obstruction)(1 − occlusion)`, room filtered share
    /// `occlusion`).
    pub occlusion: f32,
    /// Obstruction (structure between the source and the listener), `0`
    /// none … `1` fully: the share of the direct path that goes through the
    /// obstruction filter (h3-native-collision.md, later-collision.md). It
    /// never touches the room send.
    pub obstruction: f32,
    /// The emitter's forward in listener space (x forward, y left, z up),
    /// for cones evaluated in the session (Wwise attenuation cones). A zero
    /// vector: unknown, no cone.
    pub facing: [f32; 3],
    /// The class's LFE routing (classic titles; [`LfeRoute`]).
    pub lfe: LfeRoute,
    /// The voice's own speaker levels, linear amplitudes for front left,
    /// front right, back left and back right, in place of panning by
    /// `direction` (the engine's override speaker output: Ares
    /// `looping_sound_update_output_properties` sets
    /// `_sound_playback_override_speaker_output_bit`; Halo 2's loop
    /// tracker `0x4F0D70` writes the four levels). `None`: panned as usual.
    /// Set only on a `combine all 3d playback` loop's voice, which plays
    /// unspatialized with the summed speaker gains of every instance
    /// (`SoundWorld` "Combined loops"). `gain` still applies on top.
    pub speakers: Option<[f32; 4]>,
}

impl Default for VoiceSpatial {
    fn default() -> Self {
        VoiceSpatial { gain: 1.0, direction: [1.0, 0.0, 0.0], distance: 0.0, pitch_cents: 0.0, spatialized: false, wet: 0.0, occlusion: 0.0, obstruction: 0.0, facing: [0.0; 3], lfe: LfeRoute::default(), speakers: None }
    }
}

/// A voice's LFE routing from its sound class: the speaker router reads it
/// on layouts with an LFE (Halo 2 `0x5D3510`, Reach `0x1405BB790` /
/// `0x1405BB9D0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LfeRoute {
    /// `send (mono) to lfe`.
    pub send_to_lfe: bool,
    /// Halo 2's `bypass lfe`.
    pub bypass_lfe: bool,
    /// Linear gain on the LFE when sent (Reach's `send to lfe gain`).
    pub gain: f32,
}

impl Default for LfeRoute {
    fn default() -> Self {
        LfeRoute { send_to_lfe: false, bypass_lfe: false, gain: 1.0 }
    }
}

/// What the session needs to admit and mix a voice.
#[derive(Debug, Clone, PartialEq)]
pub struct VoiceParams {
    pub bus: Bus,
    /// The sound class index, for the session's per-class accounting.
    pub class: Option<u16>,
    /// Higher plays first when the host budget runs out (the world has
    /// already applied the game's own limits).
    pub priority: i32,
    pub spatial: VoiceSpatial,
    /// A one-shot that cannot start within this many milliseconds of its
    /// time is dropped as expired rather than played late.
    pub max_lateness_ms: f32,
    /// Whether the request is a persistent loop (restored on resume) or a
    /// one-shot (dropped if missed).
    pub persistent: bool,
    /// The shape of this request's fades: a piece's fade-in and every
    /// fade-out (`Release`, `Cancel`, `StopOwner`, `QueueMode::Now`).
    pub fade_curve: FadeCurve,
    /// Requests of one world with the same group share one output start
    /// frame: the tracks of a loop flagged `synchronize tracks`
    /// (`LoopingSoundController::synchronized_requests`; sync-pcm.md,
    /// reach-timing.md "give synchronized tracks a common output sample
    /// origin, and discharge canceled partners"). The session holds each
    /// member's first piece until every live member can start, then starts
    /// them on the same frame; a cancelled or failed partner leaves the
    /// group. `None`: starts on its own.
    pub sync_group: Option<u32>,
}

impl Default for VoiceParams {
    fn default() -> Self {
        VoiceParams { bus: Bus::Scene, class: None, priority: 0, spatial: VoiceSpatial::default(), max_lateness_ms: 250.0, persistent: false, fade_curve: FadeCurve::Linear, sync_group: None }
    }
}

/// The amplitude shape of a fade over `D` milliseconds, as each title
/// evaluates it. `t` below is the elapsed time; `floor` is −64 dB
/// (`10^(−64/20)`) relative to the voice's gain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FadeCurve {
    /// A straight line in linear amplitude from the current level to the
    /// target over `D` (from and to silence, no floor). CE mode 0, and
    /// the preview's approximation for Halo 3 and ODST.
    #[default]
    Linear,
    /// Halo CE mode 1 (0x882F08): a pitch-range transition raises the
    /// elapsed fraction on entry or the remaining fraction on exit to 0.4.
    HaloCePitch,
    /// Reach (`reach-refresh.md`, `0x1400cf660` arms, `0x1400c8d30`
    /// evaluates): `u = sqrt(t / (D + 1))`; entry `floor + (peak − floor)·u`,
    /// exit `floor + (peak − floor)·(1 − u)`; the endpoints are `T` and
    /// `T + D + 1` (6,222 per-millisecond points within 0.002 dB). A stop
    /// interrupting an entry captures the current level.
    ReachSqrt,
    /// Halo 2 (`h2-layers.md`, `0x432530` / `0x42e1b0`): exit
    /// `floor + (start − floor)·sqrt(1 − t / (D + 1))`; entry
    /// `start + (peak − start)·sqrt(t / (D + 1))` from the floor or held level.
    H2Sqrt,
    /// A Wwise curve by its stored index (`CurveShape`: 0 Log3, 1 Sine,
    /// 2 Log1, 3 InvSCurve, 4 Linear, 5 SCurve, 6 Exp1, 7 SineRecip, 8 Exp3,
    /// 9 Constant), mirrored when falling (`wwise-runtime.md`, `0x1413FB660`).
    Wwise(u8),
    /// A loop voice's fade in the class's linear mode (`loop fade out is
    /// linear` set: [`LoopFadeCurve::Linear`](crate::sound::sound_classes::LoopFadeCurve::Linear), h2-paired-loops.md "Fade
    /// controls", `0x4F1AD0` → `0x432530` → `0x42E1B0`): with
    /// `u = t / (D + 1)`, exit `floor + (start − floor)·(1 − u)`, entry
    /// `floor + (peak − floor)·u`; the endpoints are `T` and `T + D + 1`.
    FloorLinear,
}

impl FadeCurve {
    /// The classic fade shape of `game` (see each variant for its source).
    pub fn classic(game: blam_tags::game::GameId) -> Self {
        use blam_tags::game::GameId;
        match game {
            GameId::HaloReach => FadeCurve::ReachSqrt,
            GameId::Halo2 => FadeCurve::H2Sqrt,
            _ => FadeCurve::Linear,
        }
    }

    /// The fade shape of a classic loop voice of `game` whose class selects
    /// `curve` ([`crate::sound::sound_classes::SoundClass::loop_fade_curve`],
    /// Halo 2 through Reach; the class bit is the inverse of the mode). The
    /// square-root mode is the title's measured sqrt shape: Halo 2
    /// `sqrt(1 − u)` on exit (h2-paired-loops.md, the mode-1 row), Reach
    /// `1 − sqrt(u)` (reach-refresh.md, the default-mode table); Halo 3 and
    /// ODST take the class's own formula ([`LoopFadeCurve::level`](crate::sound::sound_classes::LoopFadeCurve::level), Halo 2's
    /// shape). The linear mode is [`FadeCurve::FloorLinear`]. Halo CE has no
    /// loop fade mode: its classic shape.
    pub fn loop_fade(game: blam_tags::game::GameId, curve: crate::sound::sound_classes::LoopFadeCurve) -> Self {
        use crate::sound::sound_classes::LoopFadeCurve;
        use blam_tags::game::GameId;
        match (game, curve) {
            (GameId::HaloCe, _) => FadeCurve::classic(game),
            (_, LoopFadeCurve::Linear) => FadeCurve::FloorLinear,
            (GameId::HaloReach, LoopFadeCurve::SquareRoot) => FadeCurve::ReachSqrt,
            (_, LoopFadeCurve::SquareRoot) => FadeCurve::H2Sqrt,
        }
    }
}

/// The listener (the active preview camera).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ListenerState {
    pub position: [f32; 3],
    pub forward: [f32; 3],
    pub up: [f32; 3],
    /// World units a second.
    pub velocity: [f32; 3],
    /// The listener's scale (1: none). H2AMP's ray distance is divided by
    /// it; the angles and gains are unchanged (h2amp-motion-impulses.md:
    /// "Listener scale 1 → 2 at an unchanged pose: the ray distance
    /// halves"; native listener setter `0x1413ed450`). Applied to the
    /// Wwise titles' distance ([`listener_ray_distance`]); a non-finite or
    /// non-positive scale counts as 1.
    pub scale: f32,
}

impl Default for ListenerState {
    fn default() -> Self {
        ListenerState { position: [0.0; 3], forward: [1.0, 0.0, 0.0], up: [0.0, 0.0, 1.0], velocity: [0.0; 3], scale: 1.0 }
    }
}

/// The ray distance a listener of `scale` measures for a geometric
/// `distance` (h2amp-motion-impulses.md: scale 2 halves it): `distance /
/// scale`, with a non-finite or non-positive scale taken as 1.
pub fn listener_ray_distance(distance: f32, scale: f32) -> f32 {
    if scale.is_finite() && scale > 0.0 { distance / scale } else { distance }
}

/// A room the listener is in, as its environment selection resolved it.
#[derive(Debug, Clone, PartialEq)]
pub struct RoomParams {
    /// The `sound_environment` tag, for the trace.
    pub environment: String,
    /// Reverb parameters (I3DL2-style, as the classic games store them).
    pub room_db: f32,
    pub room_hf_db: f32,
    pub decay_time_s: f32,
    pub decay_hf_ratio: f32,
    pub reflections_db: f32,
    pub reflections_delay_s: f32,
    pub reverb_db: f32,
    pub reverb_delay_s: f32,
    pub diffusion: f32,
    pub density: f32,
    pub hf_reference_hz: f32,
    /// Crossfade to this room over this many milliseconds.
    pub transition_ms: f32,
}

/// One of the listener's two physical reverb slots as the world's slot
/// update left it this step ([`SoundOp::SetRooms`];
/// `sound_environment_state::RoomSlots`). The world has already applied the
/// game's slot rules: slots are matched by environment, a slot is given a
/// new preset only when its weight was at most 0.001 (Halo CE excepted: its
/// one environment is copied), an outgoing slot fades over its own time.
#[derive(Debug, Clone, PartialEq)]
pub struct RoomSlot {
    /// The physical slot, 0 or 1; stable across ops (a slot's identity is
    /// its index, never its order in the list).
    pub slot: u8,
    /// The preset the slot holds; `None` for a slot never given one. A
    /// change of preset updates the slot's parameters in place: the effect
    /// history (a ringing tail) is kept, never cleared (h3-guardian-wet.md:
    /// zero input weight keeps the tail; odst-reverb-handoff.md: the preset
    /// is written at the slot's first nonzero step).
    pub room: Option<RoomParams>,
    /// The slot's input weight (send into the room) at the end of the ramp,
    /// `0..=1`; the two weights are not normalized (h2-rooms.md).
    pub weight: f32,
    /// Ramp the input weight linearly from its current value over this many
    /// milliseconds (the step's length; 0: at once).
    pub ramp_ms: f32,
    /// The room's post-reverb output gains for front left, front right,
    /// rear left and rear right (`[1; 4]`: heard all around); centre and
    /// LFE are unity (h3-guardian-wet.md, reach-reverb-device.md).
    pub directional: [f32; 4],
}

/// The external source a Halo 4 / H2AMP voice post binds (external-tags.md
/// §2–§4): the Wwise Sound node's `external_voice` cookie is given the
/// selected variant's file id (the case-preserving FNV-1 32 of its voice
/// path, `ExternalVoiceVariant::file_id`), codec 4. The session resolves the
/// file id to `%u.wem` in the package's external table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternalSourceBinding {
    pub cookie: u32,
    pub codec: u8,
    pub file_id: u32,
    /// The `deterministic event info` row chosen.
    pub variant: usize,
    /// The row's authored voice path (for the inspector).
    pub voice_path: String,
}

/// One thing the world asks the session to do.
#[derive(Debug, Clone, PartialEq)]
pub enum SoundOp {
    /// Make a recording known (once per media id; repeats are ignored).
    RegisterMedia(Arc<MediaRef>),
    /// Start reading a recording ahead of a start (bank demand).
    Prefetch { media: MediaId },
    SetListener(ListenerState),
    /// Start a request at `at` with its first pieces queued (an impulse is a
    /// queue of one).
    Start { request: RequestId, role: RoleId, at: TickTime, voice: VoiceParams, generation: QueueGeneration, pieces: Vec<Piece> },
    /// Change a request's queue (spec §2.3).
    Queue { request: RequestId, generation: QueueGeneration, mode: QueueMode, pieces: Vec<Piece> },
    /// Move or re-weigh a request (latest value wins; ramps over a step).
    SetSpatial { request: RequestId, spatial: VoiceSpatial },
    /// Ramp a request's control gain (a loop's scale, a fade) to `gain_db`
    /// over `ramp_ms`, from wherever it is now, along `curve` when given,
    /// else the request's own [`VoiceParams::fade_curve`].
    SetGain { request: RequestId, gain_db: f32, ramp_ms: f32, curve: Option<FadeCurve> },
    /// CE `0x8871F7`: crossfade a new body from the previous pitch range
    /// on the sound scan that starts `request`. Retire only `outgoing`.
    CrossfadeHaloCePitch { request: RequestId, outgoing: RequestId },
    /// Halo 2 start refresh: restart a playing loop body's fade-in at `at`.
    /// Its running fade supplies the starting level; otherwise use −64 dB
    /// relative to full level. `fade_ms` is the authored duration, before
    /// the native extra millisecond. The request's control gain is separate.
    RestartHalo2BodyFade { request: RequestId, at: TickTime, fade_ms: f32 },
    /// Finish a request: let its queued pieces play (an `out`), then end;
    /// with `fade_ms` > 0 fade it out first and drop what is queued.
    Release { request: RequestId, at: TickTime, fade_ms: f32 },
    /// Drop a request that has not started; one that has fades out over
    /// `fade_ms`. The narrowest scope the game uses.
    Cancel { request: RequestId, fade_ms: f32 },
    /// Drop a scheduled or waiting request only if playback has not begun.
    /// The session decides at dispatch, since start feedback can be in flight.
    CancelUnstarted { request: RequestId },
    /// Every request of an owner: a classic owner's confirmed deletion, or
    /// the unregister of a removed Wwise emitter whose posts have drained
    /// (`SoundWorld::drain_emitters`; the session then drops the emitter's
    /// runtime state).
    StopOwner { owner: OwnerId, fade_ms: f32 },
    /// Change the listener's room. The sound world publishes
    /// [`SoundOp::SetRooms`] instead; this stays for hosts that set one room
    /// directly (equivalent to slot 0 at weight 1, slot 1 empty).
    SetEnvironment { room: Option<RoomParams> },
    /// The listener's two reverb slots (classic titles: Halo CE through
    /// Reach), published when a slot's preset, weight or directional gains
    /// change. Every voice's room send (`VoiceSpatial::wet`) feeds both
    /// slots, each scaled by its weight; each slot's output is scaled by its
    /// directional gains before the mix.
    SetRooms { slots: Vec<RoomSlot> },
    /// Halo 4 / H2AMP game-defined aux sends: `(aux bus id, level)` rows in
    /// slot order, for one emitter (`Some`) or the shared list (`None`: the
    /// listener's environment, published every update as the emitter
    /// refresh: the runtime registers it on each emitter with a live post;
    /// a dormant emitter keeps its last rows, h2amp-relic-emitter-refresh.md).
    /// Rows replace the previous ones; two rows may
    /// name the same bus (two slots, one mixer: sum them). The level is the
    /// environment's wet times its slot gain, already ramped by the world;
    /// no rows: dry (acoustic-dsp.md §4 aux preparation, valhalla-rooms.md,
    /// h2amp-rooms.md). A bus's room keeps its tail when its send drops to
    /// zero.
    SetAuxSends { owner: Option<OwnerId>, sends: Vec<(u32, f32)> },
    /// Halo 4 / H2AMP: the aux prep's player wet scalar,
    /// `g_player_wet_scalar` (the largest `player wet mix value` of the two
    /// environment slots when above 0, else 1; H4 `0x14034D1D0`, H2AMP
    /// `0x14034A380`). Not a send level: the speaker-matrix callback (H4
    /// `0x14034C500`, H2AMP `0x1403496A0`) multiplies the game-aux output
    /// of player emitters by it (research wave 9, g0:44 / g0:78 (b)).
    /// Published when it changes.
    SetPlayerWetScalar { scalar: f32 },
    /// Halo 4 / H2AMP: whether an emitter plays a sound flagged `radio
    /// combo voice` (`snd!` flags bit 16; `0x14034BEC0`, called from
    /// `0x1400D0EC0`, sets emitter flag `0x100`): the speaker-matrix
    /// callback's rear gain then fades with listener distance 30 → 40
    /// (research wave 9, g0:44). Published when it changes.
    SetRadioCombo { owner: OwnerId, on: bool },
    /// Reach: the listener's two transmission filter pairs as the world
    /// slewed them this step (`SoundWorld::transmission_filters`; the
    /// environment's forced low-pass blended over the `sound_mix` defaults,
    /// reach-reverb-device.md "Controlled secondary `space` substitution",
    /// acoustic-dsp.md §3, `0x1401F49C0` → `0x1400CD7D0`). Published on the
    /// first Reach update and whenever a value moves. The obstruction pair
    /// sets the cutoff and gain of every voice's filtered direct path (the
    /// six-channel obstruction bus), the occlusion pair those of the
    /// filtered room send (the mono occlusion bus). Titles that never send
    /// it keep the session's fixed stand-in filters.
    SetTransmissionFilters { filters: FilterPairs },
    /// A bus's gain (mute, the editor's scene volume, ducking).
    SetBusGain { bus: Bus, gain_db: f32, ramp_ms: f32 },
    /// Freeze or resume the world's transport (an explicit scene pause).
    SetPaused { paused: bool, fade_ms: f32 },
    /// Post a Wwise event on the role's owner (its emitter) at `at`
    /// (Halo 4 / H2AMP, `wwise-execution.md` W1). One request per post: the
    /// session's Wwise runtime executes the event's actions and every voice
    /// they start belongs to `request`, which ends exactly once when its
    /// voices and delayed actions are done or it is stopped. An event the
    /// loaded banks do not index ends [`SilenceReason::UnknownEvent`] (the
    /// world may then post the sound's fallback event once); one with no
    /// actions, or only control actions, ends at once
    /// ([`SilenceReason::EmptyEvent`] / [`SilenceReason::NaturalEnd`]).
    /// `event_id` is the 32-bit lowercase FNV-1 of `event_name`
    /// ([`crate::sound::sound_media::wwise_short_id`]).
    ///
    /// `external`: the external source the post binds (an `is external
    /// source` sound, external-tags.md §4): the session supplies the
    /// cookie's file id and codec with the post. `None` for every other
    /// post. The same binding stays readable from
    /// `SoundWorld::external_source` while the request lives.
    PostEvent { request: RequestId, role: RoleId, at: TickTime, event_id: u32, event_name: String, voice: VoiceParams, external: Option<ExternalSourceBinding> },
    /// Resolve a delayed Wwise retry at the queue's expiry tick. Expire a
    /// still-unaccepted retry, or suppress the paired fallback if the retry
    /// was accepted or withdrawn. The fallback, if any, is the next
    /// `PostEvent` in this batch, with the same `at`.
    ExpireWwiseRetry {
        retry: RequestId,
        fallback: Option<RequestId>,
        at: TickTime,
    },
    /// Set a Wwise switch group's value on one emitter (`player_type` per
    /// owner: native.md §2, `0x14034B210`).
    SetSwitch { owner: OwnerId, group: u32, value: u32 },
    /// Set a Wwise state group's value (global).
    SetState { group: u32, value: u32 },
    /// Set a Wwise game parameter on one emitter (`Some`) or globally
    /// (`None`), ramping from its current value over `ramp_ms`.
    SetGameParameter { owner: Option<OwnerId>, parameter: u32, value: f32, ramp_ms: f32 },
    /// Load the Wwise packages in `packages` (`<game>/sound/pc`, the shared
    /// packages plus the `language` folder's) off the render path. Posts
    /// wait for the load; a load that fails ends them
    /// [`SilenceReason::BankUnavailable`]. Never routed to another title's
    /// packages (`wwise-execution.md`, H2AMP). `scenario` is the level's
    /// scenario tag path (`None` for a standalone object): the session
    /// derives the scenario's bank demand from it, and each posted sound's
    /// own (blam-tags `banks.rs`). `sounds` are the tag paths of every
    /// Wwise sound the plan may post (sorted, once each, as the plan keys
    /// them): the session adds each one's `sound_bank_demand`. `zone_set`
    /// is the level's active zone set (`None`: a standalone object or a
    /// single-BSP selection), the scenario demand's zone set.
    LoadBanks { packages: PathBuf, language: Option<String>, scenario: Option<String>, sounds: Vec<String>, zone_set: Option<u32> },
}

/// How far a batch's ops describe the world.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BatchScope {
    /// Changes since the last batch; absence never means removal.
    #[default]
    Delta,
    /// Everything the world wants playing; a request absent from a full
    /// batch is released. Only a complete install sends one.
    Full,
}

/// One step's ops, in order (spec §2.2 `SoundBatch`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SoundBatch {
    pub world: WorldId,
    pub epoch: u32,
    /// Counts batches, never repeating within a world.
    pub sequence: u64,
    /// The ticks the step covered, `[from, to)`.
    pub from: Tick,
    pub to: Tick,
    pub tick_rate: f32,
    pub discontinuity: Option<Discontinuity>,
    pub scope: BatchScope,
    pub ops: Vec<SoundOp>,
}

impl SoundBatch {
    pub fn new(world: WorldId) -> Self {
        SoundBatch { world, tick_rate: 60.0, ..SoundBatch::default() }
    }

    pub fn push(&mut self, op: SoundOp) {
        self.ops.push(op);
    }

    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }
}

/// Why something made no sound, or stopped (spec §10.3). Stable names: the
/// trace and the tests compare them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SilenceReason {
    NoTrigger,
    InputUnavailable,
    Disabled,
    InvalidOwner,
    MissingMarker,
    MissingTag,
    BankPending,
    BankUnavailable,
    UnsupportedVersion,
    UnknownEvent,
    EmptyEvent,
    MissingTarget,
    MissingMedia,
    UnsupportedCodec,
    CorruptData,
    Starved,
    TimedOut,
    GameLimit,
    HostBudget,
    Stale,
    Cancelled,
    NaturalEnd,
    DeviceLost,
    /// The world was closed or replaced.
    Retired,
    /// Expired before it could start (a late one-shot).
    Expired,
    /// An external-source sound posted with no file bound to its cookie
    /// (streaming.md #1/#3: code 63 when unbound; external-tags.md §4).
    MissingExternalSource,
    /// The package was mounted but has no entry for the stream or bank id
    /// (streaming.md #3: a missing package entry is apart from a missing
    /// bank or event).
    MissingPackageEntry,
    /// A read returned fewer bytes than the entry or chunk promised
    /// (streaming.md #3; h3-short-read.md).
    ShortRead,
    /// A seek into the recording failed (streaming.md #3).
    SeekFailed,
    /// The runtime rejected a bank or stream load (streaming.md #3).
    LoadRejected,
    /// The sound's language bank has no row for the selected language
    /// (classic-language.md #4: apart from an absent id in a present bank).
    MissingLanguage,
    /// The manifest row exists but names no chunks / zero frames
    /// (classic-language.md #4).
    EmptyChunks,
}

impl SilenceReason {
    pub fn label(self) -> &'static str {
        match self {
            SilenceReason::NoTrigger => "NoTrigger",
            SilenceReason::InputUnavailable => "InputUnavailable",
            SilenceReason::Disabled => "Disabled",
            SilenceReason::InvalidOwner => "InvalidOwner",
            SilenceReason::MissingMarker => "MissingMarker",
            SilenceReason::MissingTag => "MissingTag",
            SilenceReason::BankPending => "BankPending",
            SilenceReason::BankUnavailable => "BankUnavailable",
            SilenceReason::UnsupportedVersion => "UnsupportedVersion",
            SilenceReason::UnknownEvent => "UnknownEvent",
            SilenceReason::EmptyEvent => "EmptyEvent",
            SilenceReason::MissingTarget => "MissingTarget",
            SilenceReason::MissingMedia => "MissingMedia",
            SilenceReason::UnsupportedCodec => "UnsupportedCodec",
            SilenceReason::CorruptData => "CorruptData",
            SilenceReason::Starved => "Starved",
            SilenceReason::TimedOut => "TimedOut",
            SilenceReason::GameLimit => "GameLimit",
            SilenceReason::HostBudget => "HostBudget",
            SilenceReason::Stale => "Stale",
            SilenceReason::Cancelled => "Cancelled",
            SilenceReason::NaturalEnd => "NaturalEnd",
            SilenceReason::DeviceLost => "DeviceLost",
            SilenceReason::Retired => "Retired",
            SilenceReason::Expired => "Expired",
            SilenceReason::MissingExternalSource => "MissingExternalSource",
            SilenceReason::MissingPackageEntry => "MissingPackageEntry",
            SilenceReason::ShortRead => "ShortRead",
            SilenceReason::SeekFailed => "SeekFailed",
            SilenceReason::LoadRejected => "LoadRejected",
            SilenceReason::MissingLanguage => "MissingLanguage",
            SilenceReason::EmptyChunks => "EmptyChunks",
        }
    }

    /// Whether this is an ordinary ending rather than a fault.
    pub fn is_ordinary(self) -> bool {
        matches!(self, SilenceReason::NaturalEnd | SilenceReason::Cancelled | SilenceReason::Retired | SilenceReason::NoTrigger | SilenceReason::Disabled)
    }
}

/// What playback reports back, in the order it happened (spec §2.4,
/// "Mixer → session → simulation"). Each accepted request gets exactly one
/// [`PlaybackFeedback::Ended`].
#[derive(Debug, Clone, PartialEq)]
pub enum PlaybackFeedback {
    /// The session accepted a start or post for processing. For Wwise this
    /// does not say whether the event is registered (`WwisePosted`).
    Admitted { request: RequestId, frame: u64 },
    /// Wwise accepted a registered event for execution. Session admission
    /// can precede bank readiness; media and action outcomes come later.
    WwisePosted { request: RequestId, frame: u64 },
    /// A piece's media is not ready yet; the request holds its place.
    Pending { request: RequestId, media: MediaId },
    /// A piece's PCM was handed to its voice at mix frame `frame`: the
    /// submission, distinct from the scheduled deadline and from the
    /// audible start (`PieceStarted`). A synchronized track whose partner
    /// is not ready submits and then waits (reach-timing.md: "a scheduled
    /// deadline, a submitted PCM buffer and an audible start are three
    /// separate observations"; Boneyard's rear lane submitted at 5,000 ms
    /// while its front waited, `0x140274610` → `0x1405B9820`). Once per
    /// piece; informational, the world need not act on it.
    PieceSubmitted { request: RequestId, generation: QueueGeneration, seq: u32, frame: u64 },
    /// A piece began rendering at mix frame `frame`.
    PieceStarted { request: RequestId, generation: QueueGeneration, seq: u32, frame: u64 },
    /// A piece rendered its last frame; the world should queue more if the
    /// request continues.
    PieceConsumed { request: RequestId, generation: QueueGeneration, seq: u32, frame: u64 },
    /// Pieces the world queued that never played (superseded or dropped).
    Unplayed { request: RequestId, generation: QueueGeneration, seqs: Vec<u32> },
    /// The request's queue ran dry while it continues.
    Starved { request: RequestId, frame: u64 },
    /// The request is over, for `reason`. Terminal.
    Ended { request: RequestId, reason: SilenceReason, frame: u64 },
    /// A recording became ready, with what it holds.
    MediaReady { media: MediaId, frames: u64, channels: u16, sample_rate: u32 },
    /// A recording could not be read or decoded. It names no request: the
    /// world attributes it to every live request that used the recording
    /// (`SoundWorld::feedback`).
    MediaFailed { media: MediaId, reason: SilenceReason, detail: String },
    /// A chunk carrying a marker finished playing on `request`'s voice
    /// (Reach: a queued chunk whose flags word, chunk `+4`, has bit 27
    /// `can transition` or bit 29 set; the sound source stamps the sound
    /// update counter when it retires such a chunk, `reach_tag_test`
    /// `0x1405B8D40` / `0x1405B9200` / `0x1405BA3A0`, loop-scheduler.md
    /// "Reach master tracks, marker windows and empty layers"). The
    /// recording's marker chunks are [`MediaRef::marker_chunk_ends`]; `seq`
    /// is the piece that played it and `chunk` the chunk's index among the
    /// recording's marker chunks. The world stamps the owning loop track's
    /// marker gate with its update counter.
    ChunkMarker { request: RequestId, generation: QueueGeneration, seq: u32, chunk: u32, frame: u64 },
    /// Reach's first unretired chunk, at its exact mix-frame boundary.
    /// `chunk == count` retires the last one. `next_can_transition` is the
    /// flag on the chunk that fits behind the playing one in the native
    /// source's two buffers, when both belong to this piece. These are
    /// indices among all chunks; `ChunkMarker` keeps its own ordinals.
    /// `following` names the ready successor (generation, sequence, and
    /// eligibility of its first chunk) if it supplies the second buffer.
    ReachChunkProgress {
        request: RequestId,
        generation: QueueGeneration,
        seq: u32,
        chunk: u32,
        count: u32,
        next_can_transition: bool,
        following: Option<(QueueGeneration, u32, bool)>,
        /// The device discarded rendered audio and resumed this same
        /// piece from an earlier consumed position. This can move the
        /// chunk cursor backwards but must not re-stamp retired markers.
        resync: bool,
        frame: u64,
    },
}

impl PlaybackFeedback {
    /// The request it is about, if any.
    pub fn request(&self) -> Option<RequestId> {
        match self {
            PlaybackFeedback::Admitted { request, .. }
            | PlaybackFeedback::WwisePosted { request, .. }
            | PlaybackFeedback::Pending { request, .. }
            | PlaybackFeedback::PieceSubmitted { request, .. }
            | PlaybackFeedback::PieceStarted { request, .. }
            | PlaybackFeedback::PieceConsumed { request, .. }
            | PlaybackFeedback::Unplayed { request, .. }
            | PlaybackFeedback::Starved { request, .. }
            | PlaybackFeedback::Ended { request, .. }
            | PlaybackFeedback::ReachChunkProgress { request, .. }
            | PlaybackFeedback::ChunkMarker { request, .. } => Some(*request),
            PlaybackFeedback::MediaReady { .. } | PlaybackFeedback::MediaFailed { .. } => None,
        }
    }
}

/// Hands out request ids for one world, in order.
#[derive(Debug, Clone, Default)]
pub struct RequestAllocator {
    pub world: WorldId,
    next: u64,
}

impl RequestAllocator {
    pub fn new(world: WorldId) -> Self {
        RequestAllocator { world, next: 1 }
    }

    pub fn allocate(&mut self) -> RequestId {
        let serial = self.next.max(1);
        self.next = serial + 1;
        RequestId { world: self.world, serial }
    }
}

/// Which weapon of a dual-wielding first-person view an animation channel
/// plays ([`SoundSettings::first_person_arm`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub enum FirstPersonArm {
    /// Not dual wielding: the channel allows neither arm's sounds.
    #[default]
    None,
    /// The primary (right-hand) weapon: `right arm sounds allowed`.
    Primary,
    /// The secondary (left-hand) weapon: `left arm sounds allowed`.
    Secondary,
}

impl FirstPersonArm {
    /// The channel's `(left arm sounds allowed, right arm sounds allowed)`.
    pub fn allowed(self) -> (bool, bool) {
        match self {
            FirstPersonArm::None => (false, false),
            FirstPersonArm::Primary => (false, true),
            FirstPersonArm::Secondary => (true, false),
        }
    }

    /// A stable name, for preferences.
    pub fn name(self) -> &'static str {
        match self {
            FirstPersonArm::None => "none",
            FirstPersonArm::Primary => "primary",
            FirstPersonArm::Secondary => "secondary",
        }
    }

    /// [`Self::name`] back; anything else is `None` (not dual wielding).
    pub fn from_name(name: &str) -> Self {
        match name.trim().to_ascii_lowercase().as_str() {
            "primary" => FirstPersonArm::Primary,
            "secondary" => FirstPersonArm::Secondary,
            _ => FirstPersonArm::None,
        }
    }
}

/// The editor's preview choices the game rules read (spec §10.2). Each is
/// an explicit preview input, never a game default.
#[derive(Debug, Clone, PartialEq)]
pub struct SoundSettings {
    /// Halo 2: play remastered sounds (off by default: legacy audio).
    pub h2_remastered: bool,
    /// Units are player controlled (off by default: a placed object).
    pub player_controlled: bool,
    /// The kit's selected language (`None`: the default).
    pub language: Option<String>,
    /// The footstep material chosen in the preview, by its global material
    /// name; `None` reports `InputUnavailable` for footsteps.
    pub footstep_material: Option<String>,
    /// The standalone object's environment, chosen explicitly; `None`: dry.
    pub audition_environment: Option<String>,
    /// Play frame-by-frame cues on a scrub (off by default).
    pub frame_audition: bool,
    /// Preview override: the standalone root is viewed from its own first-
    /// person camera (off by default: a third-person view). Its animation
    /// cues pass `first-person only` and fail `third-person only`
    /// (`CueContext::first_person`), and its sounds take the first-person
    /// path: unpanned, the sound's `first person gain` in place of its
    /// `positional gain` (Ares `update_spatialization_if_first_person`
    /// `0x180311CB0`, `object_impulse_sound_new` `0x18030EBD0`).
    pub first_person: bool,
    /// Preview override: which dual-wielded first-person weapon the root's
    /// animation channel is (read only with [`Self::first_person`]). The
    /// game sets a channel's `right arm sounds allowed` for the primary
    /// weapon and `left arm sounds allowed` for the secondary, and only for
    /// the `dual` weapon class (Ares `first_person_weapons.cpp:2205-2215`,
    /// `:3240-3250`); every other channel allows neither, so a reference's
    /// `left arm only` / `right arm only` cue is suppressed there
    /// (`animation_definitions.cpp:2249-2250`).
    pub first_person_arm: FirstPersonArm,
    /// How many pieces (and at least how many milliseconds) of a loop the
    /// world keeps queued ahead (spec §2.3).
    pub queue_depth: usize,
    pub queue_ahead_ms: f32,
}

impl Default for SoundSettings {
    fn default() -> Self {
        SoundSettings {
            h2_remastered: false,
            player_controlled: false,
            language: None,
            footstep_material: None,
            audition_environment: None,
            frame_audition: false,
            first_person: false,
            first_person_arm: FirstPersonArm::None,
            queue_depth: 2,
            queue_ahead_ms: 250.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The arm a dual-wielded first-person channel allows, and its name
    /// round trip (Ares `first_person_weapons.cpp:2205-2215`).
    #[test]
    fn a_dual_wield_arm_allows_its_own_side_only() {
        assert_eq!(FirstPersonArm::None.allowed(), (false, false));
        assert_eq!(FirstPersonArm::Primary.allowed(), (false, true));
        assert_eq!(FirstPersonArm::Secondary.allowed(), (true, false));
        for arm in [FirstPersonArm::None, FirstPersonArm::Primary, FirstPersonArm::Secondary] {
            assert_eq!(FirstPersonArm::from_name(arm.name()), arm);
        }
        assert_eq!(FirstPersonArm::from_name("left"), FirstPersonArm::None);
    }

    /// Every reason has its own stable label; the stream and language
    /// failures (streaming.md #3, classic-language.md #4) are faults, not
    /// ordinary ends.
    #[test]
    fn silence_reasons_keep_distinct_labels() {
        let added = [
            SilenceReason::MissingExternalSource,
            SilenceReason::MissingPackageEntry,
            SilenceReason::ShortRead,
            SilenceReason::SeekFailed,
            SilenceReason::LoadRejected,
            SilenceReason::MissingLanguage,
            SilenceReason::EmptyChunks,
        ];
        let mut labels: Vec<&str> = added.iter().map(|r| r.label()).collect();
        labels.extend([SilenceReason::MissingMedia, SilenceReason::BankUnavailable, SilenceReason::CorruptData].iter().map(|r| r.label()));
        let count = labels.len();
        labels.sort_unstable();
        labels.dedup();
        assert_eq!(labels.len(), count);
        assert!(added.iter().all(|r| !r.is_ordinary()));
    }
}
