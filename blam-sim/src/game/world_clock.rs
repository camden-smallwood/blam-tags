//! The world clock: one tick count that the picture and the sound both
//! advance from (unified sound engine spec §4.1).
//!
//! A preview hands the clock the host time that passed since its last
//! frame; the clock turns it into whole game ticks at the game's rate
//! ([`TimeRules::tick_rate`](crate::game::game_time::TimeRules::tick_rate):
//! Halo CE 30, every MCC game after it 60), keeps the remainder for the next
//! frame, and takes from a long gap no more than the game does in one frame
//! ([`WorldClock::accept_frame`]), so a stalled pane never replays seconds of
//! simulation at once. Each call returns a [`Step`]: the half-open
//! tick range `[from, to)` the world advances over, with the fraction into
//! the next tick a renderer interpolates by.
//!
//! The clock has no wall clock of its own: the host supplies elapsed
//! seconds, and a test supplies them too. Two clocks fed the same elapsed
//! times produce the same steps, whatever the redraw rate (gate 2).
//!
//! Simulation code reports what happened during a step in [`StepEvents`]:
//! the moment each effect started, each animation cue was crossed, each
//! device edge was passed, as a tick and a fraction into it. The picture
//! and the sound read the same list, so an onset has one evaluation.

use std::fmt;

use blam_tags::game::GameId;

use crate::game::game_rules::GameRules;
use crate::objects::object_placement::ObjectIndex;

/// A tick count since the world started. Ticks are the game's own (60 Hz
/// for MCC Halo 2 on, 30 Hz for Halo CE).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Tick(pub u64);

impl Tick {
    pub const ZERO: Tick = Tick(0);

    /// The tick `n` after this one.
    pub fn plus(self, n: u64) -> Tick {
        Tick(self.0.saturating_add(n))
    }
}

impl fmt::Display for Tick {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "t{}", self.0)
    }
}

/// A moment inside the world: a tick and how far into it, `[0, 1)`.
/// Ordered by tick, then by the fraction.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Default)]
pub struct TickTime {
    pub tick: Tick,
    /// How far into `tick`, `0 ≤ fraction < 1`.
    pub fraction: f32,
}

impl TickTime {
    pub fn at(tick: Tick) -> Self {
        Self { tick, fraction: 0.0 }
    }

    pub fn new(tick: Tick, fraction: f32) -> Self {
        Self { tick, fraction: fraction.clamp(0.0, 0.999_999) }
    }

    /// Ticks since tick zero, fractional, as `f64`.
    pub fn as_ticks(self) -> f64 {
        self.tick.0 as f64 + f64::from(self.fraction)
    }
}

/// Why a step does not continue the last one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Discontinuity {
    /// The first step of a world.
    Start,
    /// The host jumped the time (a scrub, a seek); nothing between the old
    /// and new time happened.
    Seek,
    /// The camera or an owner jumped; motion history (velocity) resets.
    Teleport,
    /// The host stalled for longer than its hitch cap; the time past the cap
    /// is dropped, not replayed.
    Hitch,
    /// The world was rebuilt (a reload, a zone change); everything that
    /// survives was reconciled.
    Reload,
    /// The host resumed after an explicit pause; nothing happened while
    /// paused.
    Resume,
}

/// One accepted advance of the world: the ticks `[from, to)` it covers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Step {
    /// The world epoch this step belongs to; a new epoch starts on every
    /// [`Discontinuity::Reload`].
    pub epoch: u32,
    /// Counts steps, never repeating within a clock.
    pub sequence: u64,
    /// The first tick the step simulates.
    pub from: Tick,
    /// One past the last tick it simulates; `from == to` for a step that
    /// advances no tick (a frame shorter than a tick).
    pub to: Tick,
    /// How far into tick `to` the host's time is, `[0, 1)`: what a renderer
    /// interpolates the last tick's state by. Never simulated.
    pub fraction: f32,
    /// Set when this step does not continue the previous one.
    pub discontinuity: Option<Discontinuity>,
    /// The game's tick rate, ticks a second.
    pub tick_rate: f32,
}

impl Step {
    /// How many ticks it advances.
    pub fn ticks(&self) -> u64 {
        self.to.0.saturating_sub(self.from.0)
    }

    /// Each tick it simulates, in order.
    pub fn each_tick(&self) -> impl Iterator<Item = Tick> {
        (self.from.0..self.to.0).map(Tick)
    }

    /// Seconds it advances.
    pub fn seconds(&self) -> f64 {
        self.ticks() as f64 / f64::from(self.tick_rate.max(1.0))
    }

    /// The host's moment at the step's end: `to` plus the fraction.
    pub fn end_time(&self) -> TickTime {
        TickTime::new(self.to, self.fraction)
    }
}

/// The most a game takes from one long frame; the rest is dropped and the world
/// goes on where it stopped.
#[derive(Debug, Clone, Copy, PartialEq)]
enum FrameCap {
    /// The frame's time is cut before it becomes ticks: Halo CE, two ticks of
    /// 1/30 s (0x4D7D90).
    Seconds(f64),
    /// The ticks are cut, the part of a tick is kept. At normal game speed two:
    /// Halo 3 0x140402550 and ODST 0x1404642A0 (`trunc(2 · clamp(game speed, 1,
    /// 5) + 0.5)`), Reach 0x140419260, Halo 4 0x14045C0A0, Halo 2 Anniversary
    /// 0x14045A520. Halo 2 three, 0x5D6F60.
    Ticks(u64),
}

impl FrameCap {
    fn for_game(game: GameId) -> Self {
        match game {
            GameId::HaloCe => Self::Seconds(2.0 / 30.0),
            GameId::Halo2 => Self::Ticks(3),
            GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp => Self::Ticks(2),
            // Not read: what the later games do.
            GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => Self::Ticks(2),
        }
    }
}

/// The world's tick clock. See the module documentation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WorldClock {
    tick_rate: f32,
    cap: FrameCap,
    /// The next tick to simulate.
    now: Tick,
    /// Host seconds carried into the next step, `< 1 / tick_rate`.
    carry: f64,
    epoch: u32,
    sequence: u64,
    /// Set until the first step: that step reports [`Discontinuity::Start`].
    pending: Option<Discontinuity>,
    paused: bool,
}

impl Default for WorldClock {
    /// A 60 Hz clock (MCC's rate for every game after Halo CE).
    fn default() -> Self {
        WorldClock::new(crate::game::game_rules::MCC_TICK_RATE)
    }
}

impl WorldClock {
    /// A clock at tick zero for a game ticking `tick_rate` times a second, two
    /// ticks a frame at most. For a known game: [`Self::for_game`].
    pub fn new(tick_rate: f32) -> Self {
        Self {
            tick_rate: if tick_rate > 0.0 { tick_rate } else { 30.0 },
            cap: FrameCap::Ticks(2),
            now: Tick::ZERO,
            carry: 0.0,
            epoch: 0,
            sequence: 0,
            pending: Some(Discontinuity::Start),
            paused: false,
        }
    }

    /// A clock for `game`, at its tick rate (30 for a game without one) and
    /// with its cap on a long frame.
    pub fn for_game(game: GameId) -> Self {
        Self { cap: FrameCap::for_game(game), ..Self::new(GameRules::of(Some(game)).time.tick_rate) }
    }

    pub fn tick_rate(&self) -> f32 {
        self.tick_rate
    }

    /// The next tick the world simulates.
    pub fn now(&self) -> Tick {
        self.now
    }

    pub fn epoch(&self) -> u32 {
        self.epoch
    }

    /// The host's moment: `now` plus the carried fraction.
    pub fn time(&self) -> TickTime {
        TickTime::new(self.now, (self.carry * f64::from(self.tick_rate)) as f32)
    }

    /// Seconds since tick zero, at the host's moment.
    pub fn seconds(&self) -> f64 {
        self.time().as_ticks() / f64::from(self.tick_rate)
    }

    pub fn is_paused(&self) -> bool {
        self.paused
    }

    /// Accept `elapsed` host seconds, at most `cap` of them (a host's own
    /// limit); the rest is dropped and the step says [`Discontinuity::Hitch`].
    /// While paused, a step that advances nothing.
    pub fn accept(&mut self, elapsed: f64, cap: f64) -> Step {
        let cap = if cap > 0.0 { cap } else { f64::INFINITY };
        self.take(elapsed, cap, u64::MAX)
    }

    /// Accept one rendered frame of `elapsed` seconds as the game does: at most
    /// two ticks of it, Halo 2 three; the rest is dropped, the step says
    /// [`Discontinuity::Hitch`] and the world goes on where it stopped. While
    /// paused, a step that advances nothing.
    pub fn accept_frame(&mut self, elapsed: f64) -> Step {
        match self.cap {
            FrameCap::Seconds(cap) => self.take(elapsed, cap, u64::MAX),
            FrameCap::Ticks(most) => self.take(elapsed, f64::INFINITY, most),
        }
    }

    /// The step over `elapsed` seconds, of which at most `seconds` count and at
    /// most `ticks` whole ticks run.
    fn take(&mut self, elapsed: f64, seconds: f64, ticks: u64) -> Step {
        let mut discontinuity = self.pending.take();
        if self.paused {
            return self.step(self.now, self.now, discontinuity);
        }
        let mut elapsed = if elapsed.is_finite() { elapsed.max(0.0) } else { 0.0 };
        if elapsed > seconds {
            elapsed = seconds;
            discontinuity.get_or_insert(Discontinuity::Hitch);
        }
        let period = 1.0 / f64::from(self.tick_rate);
        let total = self.carry + elapsed;
        let whole = (total / period).floor().max(0.0);
        self.carry = (total - whole * period).max(0.0);
        let mut run = whole as u64;
        if run > ticks {
            run = ticks;
            discontinuity.get_or_insert(Discontinuity::Hitch);
        }
        let from = self.now;
        self.now = from.plus(run);
        self.step(from, self.now, discontinuity)
    }

    /// Advance exactly `ticks` ticks (a test, an offline render, a frame
    /// audition), keeping the carried fraction.
    pub fn advance_ticks(&mut self, ticks: u64) -> Step {
        let discontinuity = self.pending.take();
        let from = self.now;
        self.now = from.plus(ticks);
        self.step(from, self.now, discontinuity)
    }

    /// Mark the next step discontinuous for `reason` without moving the
    /// clock. A reload starts a new epoch.
    pub fn discontinuity(&mut self, reason: Discontinuity) {
        if reason == Discontinuity::Reload {
            self.epoch = self.epoch.wrapping_add(1);
        }
        self.pending = Some(match (self.pending, reason) {
            // A start stays a start.
            (Some(Discontinuity::Start), _) => Discontinuity::Start,
            _ => reason,
        });
    }

    /// Jump to `tick` (a scrub or seek): the next step starts there and says
    /// [`Discontinuity::Seek`]. Nothing between is simulated.
    pub fn seek(&mut self, tick: Tick) {
        self.now = tick;
        self.carry = 0.0;
        self.discontinuity(Discontinuity::Seek);
    }

    /// Pause or resume. Resuming makes the next step say
    /// [`Discontinuity::Resume`] so nothing missed is replayed.
    pub fn set_paused(&mut self, paused: bool) {
        if self.paused && !paused {
            self.discontinuity(Discontinuity::Resume);
        }
        self.paused = paused;
    }

    fn step(&mut self, from: Tick, to: Tick, discontinuity: Option<Discontinuity>) -> Step {
        self.sequence = self.sequence.wrapping_add(1);
        Step { epoch: self.epoch, sequence: self.sequence, from, to, fraction: (self.carry * f64::from(self.tick_rate)).clamp(0.0, 0.999_999) as f32, discontinuity, tick_rate: self.tick_rate }
    }
}

/// What kind of thing happened during a step.
#[derive(Debug, Clone, PartialEq)]
pub enum StepEventKind {
    /// An effect was created (its first update ran). `effect` is the
    /// effect tag; `part` and `event` the authored indices that started.
    /// `instance` names this run of the effect among the reporter's live
    /// effects (see [`StartedEffects::events`](crate::effects::effects::started::StartedEffects::events)):
    /// the sound world keys an effect's loop slots and pending
    /// one-shots by it, so two attachments of one effect on one owner stay
    /// apart (effect-producers.md, "Persistent loop ownership").
    ///
    /// `scale` is the effect's A scale where the reporter knows it (an
    /// attachment's primary scale value at rest; a device edge's position,
    /// device-edges.md #6); `None` when it does not. The sound world gives
    /// it to the run's event-bound loop slots; unbound slots take 1
    /// (effect-producers.md #8: "Bound rows used effect scale A (0.375
    /// here); unbound rows used 1").
    ///
    /// `power` is the run's B input where the reporter knows it (a device
    /// edge's current power: device-edges.md "H4 and H2AMP": effects get
    /// the owner, the current position and the power); `None`: not given,
    /// taken as 1 (Ares `effect_new_from_object`'s default B). The world
    /// gives A and B to the one-shot parts whose `A/B scales values` take
    /// `type-specific scale` (their request scale).
    ///
    /// `marker` is where the run stands on its owner when the reporter
    /// placed it at one (an animation effect cue's marker); the world plays
    /// the run's sound parts that name no location of their own there.
    EffectStarted { effect: String, event: u16, part: u16, instance: u32, scale: Option<f32>, power: Option<f32>, marker: Option<String> },
    /// A running effect run's A scale changed: its attachment's primary
    /// scale function moved after the run started (the host's function
    /// values, overrides included).
    /// The game reads the effect's A each update (Ares
    /// `effect_update_attached_sound`: an event-bound loop's scale is
    /// `effect->scale_a`), so the run's event-bound loop slots follow it.
    EffectScaled { effect: String, instance: u32, scale: f32 },
    /// A delayed effect event began after its delay (the onset already
    /// includes the event's rolled delay).
    EffectEventEntered { effect: String, event: u16, instance: u32 },
    /// An effect event's duration ended (`event_update_time` leaves the
    /// event: the picture's `EffectTimes::age` stops answering it). The
    /// sound world stops the loop slots bound to this event of this run
    /// (effect-producers.md, "Persistent loop ownership"). Reported in time
    /// order with the other effect events, and like them never for a range
    /// a seek jumped over.
    EffectEventExited { effect: String, event: u16, instance: u32 },
    /// An effect ended (natural expiry, `cancelled` when stopped early).
    EffectEnded { effect: String, cancelled: bool, instance: u32 },
    /// An animation's sound or effect cue was crossed: the graph that
    /// supplies the clip, the clip's local index, the event table entry and
    /// its ordinal. `reverse`: the clip was crossing the cue playing
    /// backward (a negative rate); the cue's `forward only` / `reverse only`
    /// flags test it (object-cues.md, producers.md).
    AnimationCue { graph: String, animation: u16, frame: u16, table: AnimationCueTable, index: u16, reverse: bool },
    /// An animation channel wrapped to its loop frame.
    AnimationWrapped { graph: String, animation: u16 },
    /// A device's position passed `position` moving in `direction`
    /// (+1 opening, −1 closing).
    DeviceEdge { group: Option<u16>, position: f32, direction: i8 },
    /// A device's motion edge, as its simulation decided it
    /// ([`device_motion_edge`]): the start of a motion (or a reversal: the
    /// new direction's start, no completion) and an arrival (at either end
    /// or at a requested middle position) are distinct edges
    /// (device-edges.md #1/#2, producer-state.md #6). `position` is the
    /// device's current position, the effect's A input (device-edges.md #6).
    /// Prefer it to [`StepEventKind::DeviceEdge`], which infers the edge
    /// from the position.
    DeviceMotion { group: Option<u16>, edge: DeviceMotionEdge, position: f32 },
    /// A device's power changed.
    DevicePower { power: f32 },
    /// A device began waiting out its authored delay before moving: the
    /// first waiting tick only (device-edges.md: the delay cue fires once
    /// per request; a 0 s delay never waits).
    DeviceDelayStarted,
    /// An object's function crossed a threshold an owner asked about.
    FunctionCrossed { function: String, value: f32 },
}

/// A device motion edge (device-edges.md #1/#2): which transition cue the
/// device plays. Opening is the positive direction (toward position 1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeviceMotionEdge {
    /// Motion toward open began (from rest, or reversing a closing): the
    /// `open (up)` cue.
    OpeningStarted,
    /// Motion toward closed began: the `close (down)` cue.
    ClosingStarted,
    /// Opening motion stopped at its target (open, or a requested middle
    /// position): the `opened` cue.
    ArrivedOpen,
    /// Closing motion stopped at its target: the `closed` cue.
    ArrivedClosed,
}

impl DeviceMotionEdge {
    /// The device field's edge name (`opening`, `closing`, `open`, `close`),
    /// as `DeviceSounds` and its effects name them.
    pub fn name(self) -> &'static str {
        match self {
            DeviceMotionEdge::OpeningStarted => "opening",
            DeviceMotionEdge::ClosingStarted => "closing",
            DeviceMotionEdge::ArrivedOpen => "open",
            DeviceMotionEdge::ArrivedClosed => "close",
        }
    }
}

/// The motion edge a device makes when its velocity goes from `old` to
/// `new` (per tick, signed: positive opens), as the device simulation
/// decides it (device-edges.md #2: H3's reversal fixture requested at 19,
/// closing at 26, closed at 46):
///
/// - a nonzero new velocity with `old × new ≤ 0` starts a motion in the new
///   velocity's direction (a reversal is the new direction's start, with no
///   completion of the old one);
/// - a zero new velocity after a nonzero old one is an arrival, in the old
///   velocity's direction (an arrival at a requested middle position plays
///   the completion cue too: producer-state.md #6);
/// - rest, and continued motion in one direction, make no edge (initial rest
///   is not a transition: device-edges.md #12).
///
/// A non-finite velocity is rest.
pub fn device_motion_edge(old: f32, new: f32) -> Option<DeviceMotionEdge> {
    let finite = |v: f32| if v.is_finite() { v } else { 0.0 };
    let (old, new) = (finite(old), finite(new));
    if new != 0.0 && old * new <= 0.0 {
        return Some(if new > 0.0 { DeviceMotionEdge::OpeningStarted } else { DeviceMotionEdge::ClosingStarted });
    }
    if new == 0.0 && old != 0.0 {
        return Some(if old > 0.0 { DeviceMotionEdge::ArrivedOpen } else { DeviceMotionEdge::ArrivedClosed });
    }
    None
}

/// A device power edge (device-edges.md #9).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DevicePowerEdge {
    /// The requested power rose (`repowered`).
    Repowered,
    /// The requested power fell to zero (`depowered`).
    Depowered,
}

/// The power edge of a device whose requested power goes from `previous`
/// to `requested` (both clamped to `0..=1`; a non-finite value is 0):
/// repower fires on any rise (0 → 0.25 and 0.25 → 0.75 both fire; 0 → 1.5
/// → 1 fires once, the clamp leaving the second request unchanged), depower
/// on a fall to zero; an unchanged power, and a fall to a positive value,
/// request nothing (device-edges.md #9).
pub fn device_power_edge(previous: f32, requested: f32) -> Option<DevicePowerEdge> {
    let clamp = |v: f32| if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
    let (previous, requested) = (clamp(previous), clamp(requested));
    if requested > previous {
        Some(DevicePowerEdge::Repowered)
    } else if requested <= 0.0 && previous > 0.0 {
        Some(DevicePowerEdge::Depowered)
    } else {
        None
    }
}

/// Which of an animation's cue tables a cue came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AnimationCueTable {
    Sound,
    Effect,
    Dialogue,
}

/// One thing that happened during a step, and when.
#[derive(Debug, Clone, PartialEq)]
pub struct StepEvent {
    /// The object it happened to; an attached child is an object of its own.
    /// `None`: an effect the scenario places, which hangs on no object.
    pub owner: Option<ObjectIndex>,
    pub at: TickTime,
    pub kind: StepEventKind,
}

/// Everything simulation code reported during one step, in the order it
/// happened (equal times keep the order they were reported in).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StepEvents {
    pub events: Vec<StepEvent>,
    /// Halo 2: the markers of the owners whose animation cues fire in the
    /// step, as each tick a cue fires on began ([`TickMarkers`]). Only for a
    /// tick that began inside the step; the sound world holds the pose the
    /// step began with itself.
    pub tick_markers: Vec<TickMarkers>,
}

/// One owner's markers as `tick` began: the pose a Halo 2 animation cue of
/// that tick reads, when one step covers several ticks. MCC Halo 2 Sapien
/// plays a clip's frame events while the object updates (`game_update`
/// 0x5E9AB0 calls 0x9D9890 at 0x5E9D02, the node matrices are written after
/// it, at 0x5E9D21), so the key event callback 0x9C67B0 reads the marker
/// (0x9C5970) of the tick before.
#[derive(Debug, Clone, PartialEq)]
pub struct TickMarkers {
    pub owner: ObjectIndex,
    pub tick: Tick,
    /// By the marker's place in the owner's planned list, as
    /// `OwnerPose::markers`.
    pub markers: Vec<(u16, [f32; 12])>,
}

impl StepEvents {
    pub fn push(&mut self, event: StepEvent) {
        self.events.push(event);
    }

    /// Sort by time, keeping report order for equal times (stable sort).
    pub fn sort(&mut self) {
        self.events.sort_by(|a, b| a.at.partial_cmp(&b.at).unwrap_or(std::cmp::Ordering::Equal));
    }

    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }

    pub fn clear(&mut self) {
        self.events.clear();
        self.tick_markers.clear();
    }
}

/// The crossings of a cue at `frame` in an animation advanced from `from`
/// to `to` frames (unwrapped, `to ≥ from`) that loops to `loop_frame` at
/// `frame_count`: each lap's crossing of the half-open interval
/// `[from, to)` after the first, as the frame position it was crossed at
/// (unwrapped). H2 on test a half-open interval (Reach / H4
/// `check_animation_frame_range_for_events`); Halo CE checks the discrete
/// frame before advancing, which a caller does by passing `from` rounded
/// down and `to = from + 1`.
pub fn cue_crossings(frame: f32, from: f32, to: f32, frame_count: f32, loop_frame: f32) -> Vec<f32> {
    let mut out = Vec::new();
    if to.partial_cmp(&from) != Some(std::cmp::Ordering::Greater) || frame_count <= 0.0 {
        return out;
    }
    // The first lap runs [0, frame_count); later laps [loop_frame, frame_count).
    let lap = (frame_count - loop_frame.clamp(0.0, frame_count)).max(0.0);
    let mut at = frame;
    // The first lap.
    if at >= from && at < to {
        out.push(at);
    }
    if lap <= 0.0 || frame < loop_frame {
        return out;
    }
    // Later laps: the cue sits at `frame` on each, unwrapped by `lap`.
    at += lap;
    while at < to && out.len() < 4096 {
        if at >= from {
            out.push(at);
        }
        at += lap;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sixty_hz_keeps_the_fraction_between_frames() {
        let mut clock = WorldClock::new(60.0);
        let first = clock.accept(0.0, 0.25);
        assert_eq!(first.discontinuity, Some(Discontinuity::Start));
        assert_eq!(first.ticks(), 0);
        // Two 144 Hz frames: one tick between them.
        let a = clock.accept(1.0 / 144.0, 0.25);
        let b = clock.accept(1.0 / 144.0, 0.25);
        let c = clock.accept(1.0 / 144.0, 0.25);
        assert_eq!(a.ticks() + b.ticks() + c.ticks(), 1);
        assert_eq!(clock.now(), Tick(1));
    }

    #[test]
    fn the_same_time_gives_the_same_ticks_at_any_redraw_rate() {
        let mut fast = WorldClock::new(60.0);
        let mut slow = WorldClock::new(60.0);
        for _ in 0..240 {
            fast.accept(1.0 / 240.0, 0.25);
        }
        for _ in 0..20 {
            slow.accept(1.0 / 20.0, 0.25);
        }
        assert_eq!(fast.now(), slow.now());
        assert_eq!(fast.now(), Tick(60));
    }

    #[test]
    fn a_stall_is_capped_and_says_so() {
        let mut clock = WorldClock::new(60.0);
        clock.accept(0.0, 0.25);
        let step = clock.accept(3.0, 0.25);
        assert_eq!(step.ticks(), 15);
        assert_eq!(step.discontinuity, Some(Discontinuity::Hitch));
    }

    /// A frame of half a second in each game: Halo CE and the games from Halo 3
    /// on take two ticks, Halo 2 three. The later games keep the part of a tick
    /// the whole frame leaves, Halo CE that of the time it takes.
    #[test]
    fn a_long_frame_gives_no_more_than_the_games_ticks() {
        for (game, most) in [
            (GameId::HaloCe, 2),
            (GameId::Halo2, 3),
            (GameId::Halo3, 2),
            (GameId::Halo3Odst, 2),
            (GameId::HaloReach, 2),
            (GameId::Halo4, 2),
            (GameId::Halo2Amp, 2),
        ] {
            let mut clock = WorldClock::for_game(game);
            clock.accept_frame(0.0);
            let whole = clock.accept_frame(1.0 / f64::from(clock.tick_rate()) + 0.000_1);
            assert_eq!((whole.ticks(), whole.discontinuity), (1, None), "{game:?}");
            let long = clock.accept_frame(0.5);
            assert_eq!((long.ticks(), long.discontinuity), (most, Some(Discontinuity::Hitch)), "{game:?}");
            assert_eq!(clock.now(), Tick(1 + most), "{game:?}");
            assert!(long.fraction < 0.05, "{game:?}: {}", long.fraction);
            clock.set_paused(true);
            assert_eq!(clock.accept_frame(0.5).ticks(), 0);
        }
        let mut clock = WorldClock::for_game(GameId::Halo3);
        clock.accept_frame(0.0);
        let step = clock.accept_frame(10.5 / 60.0);
        assert_eq!(step.ticks(), 2);
        assert!((step.fraction - 0.5).abs() < 1e-3, "the part of a tick stays: {}", step.fraction);
    }

    #[test]
    fn a_paused_clock_does_not_advance_and_resumes_discontinuously() {
        let mut clock = WorldClock::new(30.0);
        clock.accept(0.0, 0.25);
        clock.set_paused(true);
        assert_eq!(clock.accept(0.2, 0.25).ticks(), 0);
        clock.set_paused(false);
        let step = clock.accept(0.1, 0.25);
        assert_eq!(step.discontinuity, Some(Discontinuity::Resume));
        assert_eq!(step.ticks(), 3);
    }

    #[test]
    fn device_motion_edges_follow_the_velocity_signs() {
        use DeviceMotionEdge::*;
        // Initial rest and continued motion: nothing.
        assert_eq!(device_motion_edge(0.0, 0.0), None);
        assert_eq!(device_motion_edge(0.1, 0.2), None);
        // Starts from rest.
        assert_eq!(device_motion_edge(0.0, 0.05), Some(OpeningStarted));
        assert_eq!(device_motion_edge(0.0, -0.05), Some(ClosingStarted));
        // A reversal is the new direction's start, with no arrival.
        assert_eq!(device_motion_edge(0.05, -0.05), Some(ClosingStarted));
        assert_eq!(device_motion_edge(-0.05, 0.05), Some(OpeningStarted));
        // An arrival takes the old velocity's sign, wherever it stops.
        assert_eq!(device_motion_edge(0.05, 0.0), Some(ArrivedOpen));
        assert_eq!(device_motion_edge(-0.05, 0.0), Some(ArrivedClosed));
        assert_eq!(device_motion_edge(f32::NAN, 0.0), None);
        assert_eq!(ArrivedOpen.name(), "open");
        assert_eq!(ClosingStarted.name(), "closing");
    }

    #[test]
    fn device_power_edges_fire_on_rises_and_on_zero() {
        use DevicePowerEdge::*;
        let mut previous = 0.0f32;
        let mut edges = Vec::new();
        for requested in [0.25f32, 0.75, 0.75, 1.5, 1.0, 0.5, 0.0] {
            edges.push(device_power_edge(previous, requested));
            previous = requested.clamp(0.0, 1.0);
        }
        assert_eq!(edges, vec![Some(Repowered), Some(Repowered), None, Some(Repowered), None, None, Some(Depowered)]);
    }

    #[test]
    fn a_looping_cue_is_crossed_once_a_lap() {
        // 20-frame clip looping to frame 12; a cue at 15, advanced 0 → 40.
        let laps = cue_crossings(15.0, 0.0, 40.0, 20.0, 12.0);
        assert_eq!(laps, vec![15.0, 23.0, 31.0, 39.0]);
        // A cue before the loop frame plays on the first lap only (H3's
        // frame-1 rows do not repeat after looping to frame 12).
        assert_eq!(cue_crossings(1.0, 0.0, 40.0, 20.0, 12.0), vec![1.0]);
    }
}
