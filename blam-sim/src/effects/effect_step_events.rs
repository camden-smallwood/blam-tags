//! The effects the sound world starts itself, step by step: an animation's
//! effect cue, a footstep's effect slot, a device's effect that is
//! auditioned. The effects the picture runs report their own events
//! (`StartedEffects::events`); both kinds take their times from one
//! [`EffectTimes`], so an effect sounds the same whoever starts it.
//!
//! `EffectClock::start` makes a run inside a step and reports at once what
//! it does in the rest of that step; `EffectClock::events`, called once a
//! step before that step's starts, reports what the runs made in earlier
//! steps do in it. Times are seconds since tick 0. A step `[from, to)`
//! reports the events that begin in `(from, to]`, so consecutive steps
//! partition the timeline and no onset comes twice or not at all, however
//! the host splits it.
//!
//! A run plays each event once, looping effects too: what starts it (a cue,
//! a footfall, a motion) starts it again.
//!
//! An event's exit (its duration over) is reported the same way. A jump of
//! the clock (a seek, a reload) reports, at its start, the exit of each
//! event that was in duration before it and is not after it: one edge an
//! event, and nothing of what lay between. A run stopped early
//! (`EffectClock::cancel`) reports the exits of its running events and
//! `EffectEnded { cancelled: true }` with the next step, and nothing after
//! (effect-producers.md: "stopping during duration prevented further
//! generation calls").
//!
//! # An owner deleted while its effects run
//!
//! What a title does is `SoundRules::owner_removal`, an [`OwnerRemoval`],
//! given to `EffectClock::remove_owner`.
//!
//! **Halo 4 / H2AMP**, [`OwnerRemoval::Detach`] (traced in
//! `halo4_tag_test`; `halo2a_tag_test` the same at the addresses in
//! brackets). The object's teardown hands each attached effect to
//! `0x140370D10` \[`0x14036DED0`\]:
//!
//! - an effect already **stopped** (runtime bit `0x2`, set only by the
//!   effect stop `0x140375AC0`, which also sent its loop slots message 32
//!   then, `0x140375BE0`) is marked deleted (runtime `0x20`) with its
//!   definition's `death_delay` (definition `+16`) as the time left; its
//!   events no longer run (`0x140376D70` \[`0x140373F30`\] returns at once
//!   for a stopped effect). Here: a cancelled run stays cancelled.
//! - any other is marked **object deleted** (runtime `0x40`), its locations
//!   frozen in world space and its object `NONE`.
//! - with runtime bit `0x40000000` the effect is destroyed at once
//!   (`0x14036F930` \[`0x14036CAF0`\]). None of the eleven callers of the
//!   runtime-flags bit setter `0x14037D4E0` sets bit 30 (they set bits 0,
//!   3, 10, 14, 15, 16, 19, 22, 23, 24 and 29); an inline write of it was
//!   not searched for, so no run is treated so.
//!
//! The effects update (`0x140376D70` \[`0x140373F30`\]) then runs an
//! object-deleted effect's events **once more** and deletes it
//! (`0x14036F6B0` \[`0x14036C870`\]: runtime `0x20`, the time left its
//! definition's `death_delay`, the object being `NONE`; that delete does
//! not stop its loops). Each later update takes the update's time off; the
//! first update that finds none left destroys it (`0x14036F930`): its loop
//! slots get message 32 (stop intent: their `out` posts and drains). So a
//! detached run reports the events of the step's first tick, then nothing
//! until `death_delay` has run out, and ends (`EffectEnded { cancelled:
//! true }`, with the exits of the events it was in) at tick `N + ceil(
//! death_delay * rate) + 1`, `N` the tick of the update that deleted it.
//! A jump back while a run is detached ends it at the jump the same way
//! (a rule of the preview, `[inferred]`: the game's clock never runs
//! backwards).
//!
//! **Halo 3, ODST, Reach**, [`OwnerRemoval::LastUpdate`]. Halo 3 (Ares
//! `effects.cpp`): `effect_handle_deleted_object` (`0x1802FDAF0`, from
//! the object's `attachments_delete` `0x1807E3260`) is the same rule (an
//! effect not stopped gets `_effect_object_deleted_bit` `0x40`, its
//! locations frozen in world space and its object `NONE`), but
//! `effect_update_time` (`0x180309870`), after running the effect's events
//! that update, deletes it through `effect_delete_internal`
//! (`0x180307650`), which stops the effect's looping sound at once. So the
//! run's events run one more update (its onsets in it sound) and it ends
//! in that update, its loops stopped. Reach (`reach_tag_test`):
//! `0x14036B010` is `effect_handle_deleted_object` line for line (stopped
//! `0x2` -> deleted `0x20` with definition `+16`; else `0x40`; locations
//! frozen; object `+60 = NONE`); `effect_update` `0x14036F080` runs the
//! events and, `0x40` set, calls `0x1403698E0`, which stops the effect's
//! four looping sounds (`0x14036EFF0`) and marks it deleted with its death
//! delay. ODST (`atlas_tag_test`): the effect update `0x140494160` the
//! same (`0x40` -> `0x14048ECE0`, which stops the looping sound at `+0xC`
//! through `0x1404B1C70`, then `0x20` and the death delay). Its
//! `effect_handle_deleted_object` is `0x140490290` (the object delete
//! `0x140ABA6B0`, whose inlined attachment teardown hands type 0 to the
//! light delete, type 1 to the looping-sound delete `0x1404B2280` and type
//! 2, an effect, to `0x140490290`): the same rule line for line (effect
//! flags `+4`: stopped `0x2` -> deleted `0x20` with the definition's
//! `death_delay` (`+16`) as the time left (`+128`); else object deleted
//! `0x40`; each location's node matrix folded in and its node `NONE`; the
//! location from the first valid one; potentially first person `0x80` and
//! the first-person user mask (`+65`) cleared; object `+48 = NONE`). Its
//! loop stop `0x1404B1C70` sets the looping sound's unattached stop bit
//! (`+4 |= 0x2`), as Ares `effect_looping_sound_stop` (`0x18030E5F0`): the
//! loop goes inactive and takes its ordinary stop, the same as
//! `effect_stop`'s. The sound world keeps such a run's loops playing where
//! the owner last was until this update's `EffectEnded`.
//!
//! **Halo 2 and Halo CE**, [`OwnerRemoval::Cancel`]. Halo 2
//! (`halo2_tag_test`): the object's attachment teardown `0x86E010` hands an
//! effect attachment (type 2) to `0x514920`, which stops the effect's
//! looping sound (`+8` -> `0x44F820`) and either destroys it at once
//! (`0x514C60`) or marks it stopped (`+2 |= 0x84`) with its events' running
//! bit cleared: no onset after. Halo CE (`haloce_mcc_tag_test`): the object
//! delete `0x8023B0` hands an effect attachment (type 2) to `0x524CC0`,
//! which frees its locations and the effect datum at once.

use std::sync::Arc;

use crate::effects::effects::definition::EffectDefinition;
use crate::effects::effects::times::EffectTimes;
use crate::game::world_clock::{Discontinuity, Step, StepEvent, StepEventKind, StepEvents, Tick, TickTime};
use crate::objects::object_placement::ObjectIndex;
use crate::sound::sound_rules::OwnerRemoval;
use crate::sound::sound_scene::{SourceOwner, strip_tag_extension};

/// Runs the sound world starts itself. Instances count from here, so they
/// never meet the picture's, which count from 0 (`RunId`).
pub(crate) const SOUND_RUNS: u32 = 0x8000_0000;

/// A tick of the game clock, in seconds.
const ONE_TICK: f64 = 1.0 / 60.0;

/// How far into its begin an onset is reported: rounding can put the very
/// start of an event before it.
const ONSET_LEAD: f64 = ONE_TICK * 0.5;

/// How far before a run's start its first range opens: an event that begins
/// with the run is inside it, not before it.
const FIRST_LEAD: f64 = ONE_TICK * 0.25;

/// How far past a step's end an exit still belongs to it: an exit is begin
/// plus duration, which rounding can put a hair past the step whose end it
/// falls on. Below any delay a tag holds, above rounding.
const EXIT_SLACK: f64 = ONE_TICK * 0.25;

/// What a run gets from what starts it.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct EffectInputs {
    /// The A scale (a device's current position, device-edges.md #6), held
    /// in `0..=1`; `None`: unknown.
    pub scale: Option<f32>,
    /// The B input (a device's current power: H4 `0x140f2c790` and H2AMP
    /// `0x140f2bcb0` pass the owner, the current position and the power),
    /// held in `0..=1`; `None`: not given.
    pub power: Option<f32>,
    /// The marker the run stands at on its owner (`None` or empty: the
    /// owner's origin).
    pub marker: Option<String>,
}

/// A scale or power as a run takes it: in `0..=1`, `None` when not finite.
fn clamp_input(value: Option<f32>) -> Option<f32> {
    value.filter(|v| v.is_finite()).map(|v| v.clamp(0.0, 1.0))
}

/// The updates a deleted effect's `death_delay` (seconds) lasts at `rate`
/// ticks a second: those that find time left (`0x140376D70`: `if
/// (death_delay > 0) death_delay -= dt`), a hair under a whole tick
/// counting as one.
fn death_delay_ticks(death_delay: f32, rate: f64) -> u64 {
    let ticks = f64::from(death_delay.max(0.0)) * rate;
    if !ticks.is_finite() {
        return 0;
    }
    (ticks - 1e-3).ceil().max(0.0) as u64
}

/// One event of a run: `[begin, end)`, seconds since the run began.
#[derive(Debug, Clone, Copy)]
struct RunEvent {
    /// Its number in [`EffectDefinition::events`].
    event: u16,
    begin: f64,
    end: f64,
}

/// What one run of an effect plays.
#[derive(Debug, Clone)]
struct RunPlan {
    /// The effect's name in the events, as the sound plan keys it.
    effect: String,
    events: Vec<RunEvent>,
    /// The definition's `death_delay`, seconds.
    death_delay: f32,
}

/// Where a run stands (module documentation).
#[derive(Debug, Clone, Copy, PartialEq)]
enum RunState {
    Live,
    /// Stopped: it ends with the next step. `at`: the moment whose events in
    /// duration leave then, world seconds.
    Cancelled { at: f64 },
    /// Its owner was removed: the next step with a tick runs its first tick
    /// (the update that deletes it, `0x140376D70`; Halo 3 `0x180309870`).
    /// `last`: that delete stops its loops in the same update
    /// ([`OwnerRemoval::LastUpdate`]).
    Detached { last: bool },
    /// Deleted at `at` (world seconds): no more events; it ends at tick
    /// `end`, its `death_delay` run out (`0x14036F930`).
    Deleted { at: f64, end: Tick },
    Ended,
}

/// One effect run and how far it has been reported.
#[derive(Debug, Clone)]
struct EffectRun {
    instance: u32,
    owner: SourceOwner,
    plan: RunPlan,
    /// World seconds it was made at.
    began: f64,
    /// Seconds from its start to the end of its last event.
    length: f64,
    /// World seconds the last report went to.
    reported: f64,
    state: RunState,
}

/// What one report covers.
#[derive(Debug, Clone, Copy)]
struct Range {
    /// The step's first tick.
    tick: Tick,
    /// World seconds of the step's start and end.
    from: f64,
    to: f64,
    rate: f64,
}

impl Range {
    fn of(step: &Step) -> Self {
        let rate = f64::from(step.tick_rate.max(1.0));
        Self { tick: step.from, from: step.from.0 as f64 / rate, to: step.to.0 as f64 / rate, rate }
    }
}

/// The runs the sound world started and what each does in a step (module
/// documentation).
#[derive(Debug, Clone, Default)]
pub(crate) struct EffectClock {
    /// In the order they were started; one that ended is gone.
    runs: Vec<EffectRun>,
    /// How many were ever started: the next one's number.
    started: u32,
}

impl EffectClock {
    /// Start `effect` once on `owner` at `at`, a moment inside `step`, timed
    /// by `times`, and append to `out`, in time order, what it does in the
    /// rest of the step: `EffectStarted` at `at`, each onset at its own
    /// time. [`Self::events`] of the next step goes on from this one's end.
    ///
    /// The game makes the effect in the update that crosses the cue
    /// (`effect_new` from the animation callback, animation-sync.md), so an
    /// event with no delay sounds at the cue's tick, not a step later.
    ///
    /// Returns the run's instance. An effect with no event is over as it is
    /// made and reports nothing.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn start(&mut self, owner: SourceOwner, effect: &Arc<EffectDefinition>, times: &EffectTimes, at: TickTime, inputs: EffectInputs, step: &Step, out: &mut StepEvents) -> u32 {
        let events = (0..effect.events.len())
            .filter_map(|index| {
                let begin = f64::from(times.begins_at(index)?);
                // As the run rolled it: a game that bakes durations made it a
                // tick at least; Halo 3, ODST and Reach keep a 0 as authored,
                // an event that enters and leaves in one update while the
                // next begins (`event_update_time`, Reach 0x1405CCD60).
                let duration = f64::from(times.duration(index)?).max(0.0);
                Some(RunEvent { event: u16::try_from(index).ok()?, begin, end: begin + duration })
            })
            .collect();
        let plan = RunPlan { effect: strip_tag_extension(&effect.tag.path, &["effect"]), events, death_delay: effect.death_delay[0] };
        self.begin(owner, plan, at, inputs, step, out)
    }

    /// [`Self::start`] with the run's times read out.
    fn begin(&mut self, owner: SourceOwner, plan: RunPlan, at: TickTime, inputs: EffectInputs, step: &Step, out: &mut StepEvents) -> u32 {
        let instance = SOUND_RUNS | (self.started & !SOUND_RUNS);
        self.started = self.started.wrapping_add(1);
        if plan.events.is_empty() {
            return instance;
        }
        let range = Range::of(step);
        let mut run = EffectRun {
            instance,
            owner,
            began: seconds_of(at, step.tick_rate),
            length: plan.events.iter().map(|event| event.end).fold(0.0, f64::max),
            plan,
            reported: range.to,
            state: RunState::Live,
        };
        let mut found = Vec::new();
        let kind = StepEventKind::EffectStarted {
            effect: run.plan.effect.clone(),
            event: 0,
            part: 0,
            instance,
            scale: clamp_input(inputs.scale),
            power: clamp_input(inputs.power),
            marker: inputs.marker.filter(|marker| !marker.is_empty()),
        };
        found.push(run.event(time_at(run.began.max(range.from).min(range.to), range.rate), kind));
        let opens = run.began - FIRST_LEAD;
        run.report_events(opens, opens, range, &mut found);
        append_in_order(found, out);
        if run.state != RunState::Ended {
            self.runs.push(run);
        }
        instance
    }

    /// Append to `out`, in time order, what the runs made before `step` do
    /// in it: `EffectEventEntered` and `EffectEventExited` for each event
    /// that begins or ends, `EffectEnded` for a run that ends. At equal
    /// times the runs keep the order they were started in, and an event
    /// leaves before the next one begins. Call it once a step, before the
    /// step's [`Self::start`]s.
    pub(crate) fn events(&mut self, step: &Step, out: &mut StepEvents) {
        let range = Range::of(step);
        let jumped = matches!(step.discontinuity, Some(Discontinuity::Seek | Discontinuity::Reload));
        let mut found = Vec::new();
        for run in &mut self.runs {
            run.report(step, range, jumped, &mut found);
        }
        self.runs.retain(|run| run.state != RunState::Ended);
        append_in_order(found, out);
    }

    /// `owner` was deleted: its runs end as the title's `removal` rule says
    /// (`SoundRules::owner_removal`; module documentation). A run already
    /// stopped or detached is left alone.
    pub(crate) fn remove_owner(&mut self, owner: SourceOwner, removal: OwnerRemoval) {
        for run in self.runs.iter_mut().filter(|run| run.owner == owner && run.state == RunState::Live) {
            run.state = match removal {
                OwnerRemoval::Cancel => RunState::Cancelled { at: run.reported },
                OwnerRemoval::LastUpdate => RunState::Detached { last: true },
                OwnerRemoval::Detach => RunState::Detached { last: false },
            };
        }
    }

    /// Stop run `instance`: the next step reports the exits of its events in
    /// duration and `EffectEnded { cancelled: true }` at its start, and
    /// nothing of it after.
    pub(crate) fn cancel(&mut self, instance: u32) {
        for run in self.runs.iter_mut().filter(|run| run.instance == instance) {
            run.state = match run.state {
                RunState::Live | RunState::Detached { .. } => RunState::Cancelled { at: run.reported },
                RunState::Deleted { at, .. } => RunState::Cancelled { at },
                state @ (RunState::Cancelled { .. } | RunState::Ended) => state,
            };
        }
    }

    /// Whether the clock still owes run `instance`'s `EffectEnded` with
    /// nothing more asked of it: the run is detached from its removed owner
    /// (its last update or its `death_delay` still to come) or its stop has
    /// not been reported yet. A live run ends only when its times run out,
    /// which who lost its owner cannot wait for. What the world asks before
    /// it ends a run's sound itself.
    pub(crate) fn will_end(&self, instance: u32) -> bool {
        self.runs.iter().any(|run| run.instance == instance && run.state != RunState::Live)
    }
}

impl EffectRun {
    fn event(&self, at: TickTime, kind: StepEventKind) -> StepEvent {
        let owner: Option<ObjectIndex> = match self.owner {
            SourceOwner::Object(object) => Some(object),
            SourceOwner::PlacedEffect(_) => None,
        };
        StepEvent { owner, at, kind }
    }

    fn exit(&self, event: u16, at: TickTime) -> StepEvent {
        self.event(at, StepEventKind::EffectEventExited { effect: self.plan.effect.clone(), event, instance: self.instance })
    }

    /// Whether `event` is in its duration at `time` (world seconds).
    fn in_duration(&self, event: &RunEvent, time: f64) -> bool {
        let since = time - self.began;
        event.begin <= since && since < event.end
    }

    /// Everything the run does in `step` ([`EffectClock::events`]).
    fn report(&mut self, step: &Step, range: Range, jumped: bool, found: &mut Vec<StepEvent>) {
        let previous = self.reported;
        // A jump back: the deleted effect has no time to wait out there, for
        // it was deleted after that moment. It ends at the jump instead of
        // lingering until the clock comes past its end tick again.
        let jumped_back = range.from < previous;
        match self.state {
            RunState::Ended => {}
            RunState::Cancelled { at } => self.end_early(at, TickTime::at(range.tick), found),
            RunState::Detached { .. } if jumped_back => self.end_early(previous, TickTime::at(range.tick), found),
            RunState::Deleted { at, .. } if jumped_back => self.end_early(at.min(previous), TickTime::at(range.tick), found),
            RunState::Live => self.report_live(range, jumped, found),
            RunState::Detached { last } => {
                // The update that deletes it (`0x140376D70` ->
                // `0x14036F6B0`) is the step's first tick; a step with no
                // tick has none.
                if step.ticks() == 0 {
                    return;
                }
                let deleted = range.tick;
                let at = (deleted.plus(1).0 as f64 / range.rate).min(range.to);
                // Its events run that one update.
                let before = found.len();
                self.report_live(Range { to: at, ..range }, jumped, found);
                if self.state == RunState::Ended {
                    return;
                }
                if last {
                    // Halo 3, ODST, Reach: it is deleted after that update's
                    // events, its looping sounds stopped then
                    // (`effect_delete_internal` `0x180307650`), so it ends
                    // at the latest of them, the update's tick when none.
                    let when = found[before..].iter().map(|event| event.at).fold(TickTime::at(deleted), |latest, at| if at > latest { at } else { latest });
                    self.end_early(at, when, found);
                    return;
                }
                self.reported = range.to;
                let end = deleted.plus(death_delay_ticks(self.plan.death_delay, range.rate).saturating_add(1));
                self.state = RunState::Deleted { at, end };
                // The rest of this step may already hold its end.
                self.wait_out(step, at, end, found);
            }
            RunState::Deleted { at, end } => {
                self.reported = range.to;
                self.wait_out(step, at, end, found);
            }
        }
    }

    /// A run deleted at `at` in `step`: nothing until its `death_delay` has
    /// run out at tick `end` (`0x14036F930`: its loops' stop intent).
    fn wait_out(&mut self, step: &Step, at: f64, end: Tick, found: &mut Vec<StepEvent>) {
        if end < step.to {
            self.end_early(at, TickTime::at(end.max(step.from)), found);
        }
    }

    /// End the run at `when`, before its time: the exits of the events in
    /// duration at `at` (world seconds), then its end.
    fn end_early(&mut self, at: f64, when: TickTime, found: &mut Vec<StepEvent>) {
        for event in &self.plan.events {
            if self.in_duration(event, at) {
                found.push(self.exit(event.event, when));
            }
        }
        found.push(self.event(when, StepEventKind::EffectEnded { effect: self.plan.effect.clone(), cancelled: true, instance: self.instance }));
        self.state = RunState::Ended;
    }

    /// A running effect in `range`.
    fn report_live(&mut self, range: Range, jumped: bool, found: &mut Vec<StepEvent>) {
        let previous = std::mem::replace(&mut self.reported, range.to);
        if jumped {
            // One exit at the jump for each event it leaves, never those
            // that lay between.
            for event in &self.plan.events {
                if self.in_duration(event, previous) && !self.in_duration(event, range.from) {
                    found.push(self.exit(event.event, TickTime::at(range.tick)));
                }
            }
            self.report_events(range.from, range.from, range, found);
        } else {
            // The step before took the exits a slack past its end.
            self.report_events(range.from, range.from + EXIT_SLACK, range, found);
        }
    }

    /// The onsets after `opens`, the exits after `exits_open` and the end of
    /// the run, up to `range`'s end (world seconds).
    fn report_events(&mut self, opens: f64, exits_open: f64, range: Range, found: &mut Vec<StepEvent>) {
        // The latest onset of an event of no time, which the run's end may
        // not come before.
        let mut last_onset = None;
        for event in &self.plan.events {
            let begin = self.began + event.begin;
            if opens < begin && begin <= range.to {
                // Event 0's too: `EffectStarted` marks only the effect's
                // creation (the loop slots it holds for its life), never an
                // event's sounds.
                let onset = (begin + ONSET_LEAD).max(range.from);
                let at = time_at(onset, range.rate);
                found.push(self.event(at, StepEventKind::EffectEventEntered { effect: self.plan.effect.clone(), event: event.event, instance: self.instance }));
                if event.end <= event.begin {
                    // It leaves in the update it entered.
                    found.push(self.exit(event.event, at));
                    last_onset = Some(last_onset.map_or(onset, |last: f64| last.max(onset)));
                }
            }
        }
        let run_end = self.began + self.length;
        let over = run_end <= range.to;
        for event in self.plan.events.iter().filter(|event| event.end > event.begin) {
            let end = self.began + event.end;
            if exits_open < end && end <= range.to + EXIT_SLACK {
                found.push(self.exit(event.event, time_at(end.max(range.from), range.rate)));
            }
        }
        if over {
            self.state = RunState::Ended;
            let end = last_onset.map_or(run_end, |onset| onset.max(run_end)).max(range.from);
            found.push(self.event(time_at(end, range.rate), StepEventKind::EffectEnded { effect: self.plan.effect.clone(), cancelled: false, instance: self.instance }));
        }
    }
}

/// `found` in time order at the end of `out`; equal times keep the order
/// they were found in.
fn append_in_order(mut found: Vec<StepEvent>, out: &mut StepEvents) {
    found.sort_by(|a, b| a.at.partial_cmp(&b.at).unwrap_or(std::cmp::Ordering::Equal));
    out.events.extend(found);
}

/// `at` in seconds since tick zero at `tick_rate` ticks a second.
fn seconds_of(at: TickTime, tick_rate: f32) -> f64 {
    at.as_ticks() / f64::from(tick_rate.max(1.0))
}

/// `seconds` since tick zero as a tick and a fraction into it; a hair off a
/// whole tick (rounding) is that tick.
fn time_at(seconds: f64, rate: f64) -> TickTime {
    let ticks = (seconds * rate).max(0.0);
    let nearest = ticks.round();
    if (ticks - nearest).abs() < 1e-3 {
        return TickTime::at(Tick(nearest as u64));
    }
    let whole = ticks.floor();
    TickTime::new(Tick(whole as u64), (ticks - whole) as f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::world_clock::WorldClock;

    const OWNER: SourceOwner = SourceOwner::Object(ObjectIndex(4));

    /// What a run plays of these `(delay, duration)` events, one after
    /// another.
    fn effect(events: &[(f64, f64)], death_delay: f32) -> RunPlan {
        let mut at = 0.0;
        let events = (0u16..)
            .zip(events)
            .map(|(event, &(delay, duration))| {
                let begin = at + delay;
                at = begin + duration;
                RunEvent { event, begin, end: at }
            })
            .collect();
        RunPlan { effect: "fx\\a".to_owned(), events, death_delay }
    }

    /// Event 0 runs 0.5 s; event 1 waits 0.1 s and runs 0.2 s: 0.8 s.
    fn two_events() -> RunPlan {
        effect(&[(0.0, 0.5), (0.1, 0.2)], 0.0)
    }

    /// Start `effect` on `owner` at `at`, inside `step`.
    fn start(clock: &mut EffectClock, owner: SourceOwner, effect: &RunPlan, at: u64, step: &Step, out: &mut StepEvents) -> u32 {
        clock.begin(owner, effect.clone(), TickTime::at(Tick(at)), EffectInputs::default(), step, out)
    }

    /// A clock with one run of `effect` made at tick 0 in a step of `ticks`,
    /// and the world clock after that step.
    fn running(effect: &RunPlan, ticks: u64) -> (EffectClock, WorldClock, u32) {
        let (mut effects, mut world, mut out) = (EffectClock::default(), WorldClock::new(60.0), StepEvents::default());
        let step = world.advance_ticks(ticks);
        let instance = start(&mut effects, OWNER, effect, 0, &step, &mut out);
        (effects, world, instance)
    }

    /// What `effects` reports over `ticks` more ticks in one step.
    fn next(effects: &mut EffectClock, world: &mut WorldClock, ticks: u64) -> Vec<StepEvent> {
        let mut out = StepEvents::default();
        effects.events(&world.advance_ticks(ticks), &mut out);
        out.events
    }

    fn entered(events: &[StepEvent], wanted: u16) -> Vec<u64> {
        events.iter().filter(|e| matches!(e.kind, StepEventKind::EffectEventEntered { event, .. } if event == wanted)).map(|e| e.at.tick.0).collect()
    }

    fn exited(events: &[StepEvent], wanted: u16) -> Vec<u64> {
        events.iter().filter(|e| matches!(e.kind, StepEventKind::EffectEventExited { event, .. } if event == wanted)).map(|e| e.at.tick.0).collect()
    }

    /// When each run ended early (`cancelled`) or in its time, and which.
    fn ended(events: &[StepEvent], wanted: bool) -> Vec<(TickTime, u32)> {
        events
            .iter()
            .filter_map(|e| match e.kind {
                StepEventKind::EffectEnded { cancelled, instance, .. } if cancelled == wanted => Some((e.at, instance)),
                _ => None,
            })
            .collect()
    }

    /// A run made inside a step starts at its tick, its undelayed onset
    /// comes in the same step, and the next step does not repeat them; a
    /// placed effect's run names no object.
    #[test]
    fn a_run_made_inside_a_step_sounds_at_its_tick() {
        let (mut effects, mut world, mut out) = (EffectClock::default(), WorldClock::new(60.0), StepEvents::default());
        world.advance_ticks(10);
        let step = world.advance_ticks(10);
        let first = start(&mut effects, OWNER, &two_events(), 14, &step, &mut out);
        assert_eq!(first, SOUND_RUNS);
        assert!(matches!(&out.events[0].kind, StepEventKind::EffectStarted { effect, event: 0, part: 0, .. } if effect == "fx\\a"));
        assert_eq!((out.events[0].at, out.events[0].owner), (TickTime::at(Tick(14)), Some(ObjectIndex(4))));
        assert_eq!(entered(&out.events, 0), vec![14]);
        assert_eq!(out.events.len(), 2, "{out:?}");
        out.clear();
        assert_eq!(start(&mut effects, SourceOwner::PlacedEffect(2), &two_events(), 14, &step, &mut out), SOUND_RUNS + 1);
        assert!(out.events.iter().all(|e| e.owner.is_none()), "{out:?}");
        assert!(next(&mut effects, &mut world, 10).is_empty());
    }

    /// Each event once, exits at the end of each duration, the end after the
    /// last exit, the same at every host rate, and never again after a jump
    /// back.
    #[test]
    fn a_run_plays_once_at_every_host_rate() {
        let whole = |ticks: u64| {
            let (mut effects, mut world, mut out) = (EffectClock::default(), WorldClock::new(60.0), StepEvents::default());
            start(&mut effects, OWNER, &two_events(), 0, &world.advance_ticks(ticks), &mut out);
            for _ in 1..120 / ticks {
                effects.events(&world.advance_ticks(ticks), &mut out);
            }
            world.seek(Tick(0));
            assert!(next(&mut effects, &mut world, 60).is_empty());
            out.events
        };
        let events = whole(1);
        assert_eq!(events, whole(3));
        assert_eq!((entered(&events, 0), entered(&events, 1)), (vec![0], vec![36]));
        assert_eq!((exited(&events, 0), exited(&events, 1)), (vec![30], vec![48]));
        assert_eq!(ended(&events, false), vec![(TickTime::at(Tick(48)), SOUND_RUNS)]);
        assert!(matches!(events.last().map(|e| &e.kind), Some(StepEventKind::EffectEnded { .. })));
    }

    #[test]
    fn an_own_run_keeps_the_definition_event_numbers_and_rolled_duration() {
        use blam_tags::game::GameId;
        use blam_tags_definitions::runtime::TagReference;
        use crate::effects::effects::definition::{EffectEvent, EffectFlags};

        let event = |duration, skip_fraction| EffectEvent { delay: [0.0; 2], duration, skip_fraction, parts: Vec::new(), ce_particles: Vec::new() };
        let definition = Arc::new(EffectDefinition {
            tag: TagReference { group: Some(u32::from_be_bytes(*b"effe")), path: "fx\\sequence".to_owned() },
            game: GameId::Halo4,
            flags: EffectFlags::default(),
            death_delay: [0.0; 2],
            loop_start: None,
            always_visible_distance: 0.0,
            size_scale: 1.0,
            locations: Vec::new(),
            events: vec![event([0.1; 2], 1.0), event([0.2, 0.8], 0.0)],
        });
        let times = EffectTimes::of(&definition, 17);
        let end = f64::from(times.begins_at(1).expect("the event starts")) + f64::from(times.duration(1).expect("the duration roll"));
        let (mut effects, mut world, mut out) = (EffectClock::default(), WorldClock::new(60.0), StepEvents::default());
        effects.start(OWNER, &definition, &times, TickTime::at(Tick(0)), EffectInputs::default(), &world.advance_ticks(60), &mut out);

        assert!(entered(&out.events, 0).is_empty(), "the skipped event has no onset");
        assert_eq!(entered(&out.events, 1).len(), 1);
        let exit = out.events.iter().find(|event| matches!(event.kind, StepEventKind::EffectEventExited { event: 1, .. })).expect("the rolled event ends");
        assert!((exit.at.as_ticks() / 60.0 - end).abs() < 1e-5);
    }

    /// Halo 3, ODST and Reach keep an event's 0 duration (`event_update_time`,
    /// Reach 0x1405CCD60): it enters and leaves in one update, the next event
    /// begins at once, and a run of nothing else ends there too, each in order.
    #[test]
    fn an_event_of_no_time_enters_and_leaves_in_its_update() {
        use blam_tags::game::GameId;
        use blam_tags_definitions::runtime::TagReference;
        use crate::effects::effects::definition::{EffectEvent, EffectFlags};

        let event = |duration| EffectEvent { delay: [0.0; 2], duration, skip_fraction: 0.0, parts: Vec::new(), ce_particles: Vec::new() };
        let definition = |game, events| Arc::new(EffectDefinition {
            tag: TagReference { group: Some(u32::from_be_bytes(*b"effe")), path: "fx\\instant".to_owned() },
            game,
            flags: EffectFlags::default(),
            death_delay: [0.0; 2],
            loop_start: None,
            always_visible_distance: 0.0,
            size_scale: 1.0,
            locations: Vec::new(),
            events,
        });
        let run = |definition: &Arc<EffectDefinition>| {
            let times = EffectTimes::of(definition, 3);
            let (mut effects, mut world, mut out) = (EffectClock::default(), WorldClock::new(60.0), StepEvents::default());
            effects.start(OWNER, definition, &times, TickTime::at(Tick(0)), EffectInputs::default(), &world.advance_ticks(60), &mut out);
            out.events
        };
        for game in [GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach] {
            let events = run(&definition(game, vec![event([0.0; 2]), event([0.5; 2])]));
            assert_eq!((entered(&events, 0), exited(&events, 0)), (vec![0], vec![0]), "{game:?}");
            assert_eq!((entered(&events, 1), exited(&events, 1)), (vec![0], vec![30]), "{game:?}: the next begins at once");
            let at = |wanted: &dyn Fn(&StepEventKind) -> bool| events.iter().position(|e| wanted(&e.kind));
            let (enters, exits) = (
                at(&|kind| matches!(kind, StepEventKind::EffectEventEntered { event: 0, .. })),
                at(&|kind| matches!(kind, StepEventKind::EffectEventExited { event: 0, .. })),
            );
            assert!(enters < exits, "{game:?}: it leaves after it entered");

            let alone = run(&definition(game, vec![event([0.0; 2])]));
            let kinds: Vec<&StepEventKind> = alone.iter().map(|e| &e.kind).collect();
            assert!(matches!(
                kinds.as_slice(),
                [StepEventKind::EffectStarted { .. }, StepEventKind::EffectEventEntered { .. }, StepEventKind::EffectEventExited { .. }, StepEventKind::EffectEnded { .. }]
            ), "{game:?}: {kinds:?}");
        }
    }

    /// device-edges.md (H4 `0x140f2c790`, H2AMP `0x140f2bcb0`): the scale
    /// and the power ride on the run's start, held in `0..=1`; an empty
    /// marker is the owner's origin.
    #[test]
    fn the_inputs_ride_on_the_start() {
        let inputs = |scale: f32, power: f32, marker: &str| {
            let (mut effects, mut out) = (EffectClock::default(), StepEvents::default());
            let step = WorldClock::new(60.0).advance_ticks(1);
            effects.begin(OWNER, two_events(), TickTime::at(Tick(0)), EffectInputs { scale: Some(scale), power: Some(power), marker: Some(marker.to_owned()) }, &step, &mut out);
            out.events.into_iter().find_map(|e| if let StepEventKind::EffectStarted { scale, power, marker, .. } = e.kind { Some((scale, power, marker)) } else { None })
        };
        assert_eq!(inputs(0.625, 0.375, "hinge"), Some((Some(0.625), Some(0.375), Some("hinge".to_owned()))));
        assert_eq!(inputs(4.0, f32::NAN, ""), Some((Some(1.0), None, None)));
    }

    /// A seek over the end of an event: one exit at the jump, none of what
    /// lay between.
    #[test]
    fn a_seek_exits_once_and_never_bursts() {
        let (mut effects, mut world, _) = running(&effect(&[(0.0, 0.5), (0.0, 1.0), (1.0, 1.0)], 0.0), 10);
        // 2.0 s: in event 2's delay (1.5 s to 2.5 s).
        world.seek(Tick(120));
        let events = next(&mut effects, &mut world, 1);
        assert!(matches!(events.as_slice(), [StepEvent { at, kind: StepEventKind::EffectEventExited { event: 0, .. }, .. }] if *at == TickTime::at(Tick(120))), "{events:?}");
    }

    /// Stopping a run: its events in duration exit, it ends cancelled once,
    /// and nothing of it follows, even after a jump back; a run on another
    /// owner goes on (effect-producers.md).
    #[test]
    fn a_cancelled_run_exits_ends_and_stays_stopped() {
        let (mut effects, mut world, instance) = running(&two_events(), 10);
        let step = world.advance_ticks(1);
        let other = start(&mut effects, SourceOwner::Object(ObjectIndex(5)), &two_events(), 10, &step, &mut StepEvents::default());
        effects.cancel(instance);
        effects.cancel(instance);
        assert!(effects.will_end(instance) && !effects.will_end(other));
        let events = next(&mut effects, &mut world, 1);
        assert!(matches!(events.as_slice(), [StepEvent { kind: StepEventKind::EffectEventExited { event: 0, .. }, .. }, StepEvent { kind: StepEventKind::EffectEnded { cancelled: true, .. }, .. }]), "{events:?}");
        assert!(!effects.will_end(instance));
        world.seek(Tick(0));
        let events = next(&mut effects, &mut world, 60);
        assert!(events.iter().all(|e| e.owner == Some(ObjectIndex(5))), "{events:?}");
    }

    /// Halo 3 / ODST / Reach (`effect_update_time` `0x180309870` ->
    /// `effect_delete_internal` `0x180307650`): a removed owner's run plays
    /// the onsets of the next step's first tick, then ends in that tick,
    /// after them; its `death_delay` does not hold it.
    #[test]
    fn a_last_update_run_plays_that_updates_onsets_then_ends_in_it() {
        // Event 1 begins at 0.605 s, inside tick 36.
        let (mut effects, mut world, instance) = running(&effect(&[(0.0, 0.5), (0.105, 1.0)], 1.0), 36);
        effects.remove_owner(OWNER, OwnerRemoval::LastUpdate);
        assert!(effects.will_end(instance));
        let events = next(&mut effects, &mut world, 4);
        assert!(
            matches!(
                events.as_slice(),
                [
                    StepEvent { kind: StepEventKind::EffectEventEntered { event: 1, .. }, .. },
                    StepEvent { kind: StepEventKind::EffectEventExited { event: 1, .. }, .. },
                    StepEvent { kind: StepEventKind::EffectEnded { cancelled: true, .. }, .. },
                ]
            ),
            "{events:?}"
        );
        assert!(events.iter().all(|e| e.at == events[0].at), "{events:?}");
        assert!(!effects.will_end(instance));
        assert!(next(&mut effects, &mut world, 120).is_empty());
    }

    /// Halo 4 (`0x140370D10` -> `0x140376D70` -> `0x14036F6B0` ->
    /// `0x14036F930`): the run's events run the next step's first tick, then
    /// nothing; it ends at tick `N + ceil(death_delay * rate) + 1` with the
    /// exits of the events it was in when it was deleted. A step with no
    /// tick deletes nothing.
    #[test]
    fn a_detached_run_runs_one_update_then_waits_out_its_death_delay() {
        // 0.05 s at 60 Hz: three updates.
        let (mut effects, mut world, instance) = running(&effect(&[(0.0, 0.5), (0.105, 0.2)], 0.05), 36);
        effects.remove_owner(OWNER, OwnerRemoval::Detach);
        assert!(next(&mut effects, &mut world, 0).is_empty());
        let events = next(&mut effects, &mut world, 4);
        assert!(matches!(events.as_slice(), [StepEvent { kind: StepEventKind::EffectEventEntered { event: 1, .. }, .. }]), "{events:?}");
        assert!(effects.will_end(instance));
        let events = next(&mut effects, &mut world, 2);
        let end = TickTime::at(Tick(40));
        assert!(matches!(events.as_slice(), [StepEvent { kind: StepEventKind::EffectEventExited { event: 1, .. }, .. }, StepEvent { kind: StepEventKind::EffectEnded { cancelled: true, .. }, .. }]), "{events:?}");
        assert!(events.iter().all(|e| e.at == end), "{events:?}");
        assert!(next(&mut effects, &mut world, 60).is_empty());
    }

    /// A jump back ends a detached run at the jump, deleted already or not;
    /// a jump ahead that stops short of its end leaves it waiting.
    #[test]
    fn only_a_jump_back_ends_a_detached_run_early() {
        let long = effect(&[(0.0, 10.0)], 1.0);
        for deleted in [false, true] {
            let (mut effects, mut world, instance) = running(&long, 36);
            effects.remove_owner(OWNER, OwnerRemoval::Detach);
            if deleted {
                assert!(next(&mut effects, &mut world, 4).is_empty());
                world.seek(Tick(50));
                assert!(next(&mut effects, &mut world, 1).is_empty());
            }
            world.seek(Tick(10));
            let events = next(&mut effects, &mut world, 1);
            assert_eq!(ended(&events, true), vec![(TickTime::at(Tick(10)), instance)], "{events:?}");
            assert_eq!(exited(&events, 0), vec![10]);
            assert!(next(&mut effects, &mut world, 200).is_empty());
        }
    }

    /// Halo CE and Halo 2 stop an effect with its object; a run stopped
    /// before (the stopped bit `0x2`) is not detached; another owner's run
    /// is not touched.
    #[test]
    fn removal_leaves_stopped_runs_and_other_owners_alone() {
        let (mut effects, mut world, stopped) = running(&effect(&[(0.0, 10.0)], 1.0), 10);
        effects.cancel(stopped);
        effects.remove_owner(OWNER, OwnerRemoval::Detach);
        let step = world.advance_ticks(1);
        let mut out = StepEvents::default();
        effects.events(&step, &mut out);
        assert_eq!(ended(&out.events, true), vec![(TickTime::at(Tick(10)), stopped)]);
        let mine = start(&mut effects, OWNER, &two_events(), 10, &step, &mut out);
        let other = start(&mut effects, SourceOwner::PlacedEffect(4), &two_events(), 10, &step, &mut out);
        effects.remove_owner(OWNER, OwnerRemoval::Cancel);
        assert!(effects.will_end(mine) && !effects.will_end(other));
        assert_eq!(ended(&next(&mut effects, &mut world, 1), true), vec![(TickTime::at(Tick(11)), mine)]);
    }

    /// `death_delay` in whole updates (`0x140376D70` counts it down by the
    /// update's time while it is above 0).
    #[test]
    fn death_delay_counts_whole_updates() {
        for (seconds, updates) in [(0.0, 0), (-1.0, 0), (1.0 / 60.0, 1), (0.05, 3), (0.051, 4), (f32::NAN, 0)] {
            assert_eq!(death_delay_ticks(seconds, 60.0), updates, "{seconds}");
        }
    }
}
