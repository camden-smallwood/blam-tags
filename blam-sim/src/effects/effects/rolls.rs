//! An effect's events as the game rolls them: every pass's delay and duration
//! drawn from the effect's own random seed, in the order the game draws from
//! it.
//!
//! Halo 3's `effect_start_event` (Ares `effects.cpp:5491`, halo3.dll
//! 0x1803063E0) draws an event's delay when its bounds differ, and its
//! duration when it enters it, each pass, from `effect->random_seed`
//! (`effect_real_random_range_forced`: `effect_seed` is the effect's own
//! unless it must be deterministic). Between them the same stream gives
//! `effect_should_skip_event`'s draw (an event with a skip fraction, each time
//! `effect_get_next_event_index` considers it), `event_create_particle_systems`'
//! seed for each system it asks for (each allowed one, on the first pass of an
//! event, or every pass under `do not re-use parts`, `running_already`), and
//! `event_generate_parts`' draws: an `offset origin away from geometry`
//! radius each pass, and for a beam, contrail or light volume, while the
//! event has not run already, its location's velocity (a speed, a cone
//! fraction and, where the cone is not 0, a direction: `effect_part_random_
//! translational_velocity`) then its seed (`event_request_*_system_location`,
//! Ares `effects.cpp:5017`; Reach's 0x82EB6A30 alike), each location. Halo 4
//! draws in the same order (Sapien: delay, then duration 0x1406523B0, the skip
//! 0x14064D0A0). The seed itself is [`crate::effects::effects::times::effect_seed`]'s.
//!
//! An effect that must be deterministic (one with a damage, object or
//! character part, `EffectRules::deterministic_groups`) draws its delays,
//! durations, skips and offset radii from the game's global seed instead
//! (`effect_seed(true, …)`), whose state nobody can know: a stream of its own
//! stands in for it.
//!
//! Sequential events run one after another (looping from `loop start event`,
//! 0 when none, as `effect_new_looping`'s effects all loop); parallel ones
//! all start together, each takes its duration when its delay ends, and all
//! restart once every one has finished (`effect_update_time`).
//!
//! Halo CE's machine is another ([`Repeat::Halo1`]): it draws always, tests a
//! skip only on the way to the next event, loops between two events, goes on
//! past the loop when its function goes off, and starts again from the first
//! event on the tick after it is through (`effect_update` 0x4D41D0).
//!
//! The passes are rolled as far as asked, from the effect's making at 0, and
//! the old ones are forgotten; one asked for again is rolled again from the
//! seed, so what [`Rolls`] answers hangs on the seed and the time alone.

use crate::effects::effects::definition::{EffectDefinition, EffectPart, EffectPartKind, EffectSetup, PartRun};
use crate::effects::effects::times::ONE_TICK;
use crate::effects::light_volumes::LightVolumeDefinition;
use crate::effects::trail_world::TrailDefinition;
use crate::game::game_rules::GameRules;
use crate::math::random_math::{high16_times_inverse_65535, lcg_step, Random};
use blam_tags::game::GameId;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// What one event draws, from its tag.
#[derive(Debug, Clone, PartialEq)]
pub struct EventDraws {
    /// `delay bounds`.
    pub delay: [f32; 2],
    /// `duration bounds`, after the load's bake (one that can be 0 is a tick,
    /// both bounds: no draw).
    pub duration: [f32; 2],
    /// `skip fraction`.
    pub skip: f32,
    /// The systems that draw a seed: allowed by environment, disposition
    /// and camera, in block order, by their index in the event's block.
    pub systems: Vec<usize>,
    /// What its parts draw, in block order ([`PartDraw`]).
    pub part_draws: Vec<PartDraw>,
}

/// One part's draws at one location, as `event_generate_parts` makes them
/// part by part (MCC haloreach.dll 0x18011FD48; the 360's 0x82EB4108): the
/// offset-origin radius first (0x18011FFE3), then `event_generate_part`'s
/// location request (0x180120238).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PartDraw {
    /// `offset origin away from geometry`: a radius every pass, potentially
    /// deterministic.
    Radius { part: u16 },
    /// A beam's, contrail's or light volume's location
    /// (`event_request_*_system_location`, MCC 0x18011DD20, 0x18011CD14,
    /// 0x18011D5B0), from the effect's own seed and only while the event has
    /// not run already: `effect_part_random_translational_velocity`
    /// (0x18011AB6C → 0x18011A8D8) draws a speed and a cone fraction, and a
    /// direction only where fraction × cone is not 0; then the seed.
    /// `cone`: the part's `velocity cone angle` is not 0.
    Location { cone: bool },
}

/// How a game turns a state into an effect draw.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub enum DrawMap {
    /// The high 16 bits over 65535, a seed saturating at `u32::MAX`.
    #[default]
    Quotient,
    /// Reach MCC's `effect_real_random_range` (haloreach.dll 0x18011A850,
    /// inlined alike in 0x18011C010 and the location requests): the high 16
    /// bits times the `f32` 1/65535 (0x37800080), times the span, plus the
    /// lower bound; a seed `cvttss2si`'s that × 2^32 into 64 bits and keeps
    /// the low 32 (1.0 makes 0). Halo CE's `real_seed_random_range` (0x4D3AD0)
    /// scales alike.
    Product,
}

impl DrawMap {
    /// `[0, 1]`.
    fn fraction(self, random: &mut Random) -> f32 {
        match self {
            Self::Quotient => random.unit(),
            Self::Product => {
                random.0 = lcg_step(random.0);
                high16_times_inverse_65535(random.0)
            }
        }
    }

    /// `_real_random_range`.
    fn range(self, random: &mut Random, lower: f32, upper: f32) -> f32 {
        match self {
            Self::Quotient => random.range(lower, upper),
            Self::Product => self.fraction(random) * (upper - lower) + lower,
        }
    }

    /// `event_create_particle_systems`' (and a location's) seed:
    /// `effect_real_random_range(0, 1) * UNSIGNED_LONG_MAX`.
    fn seed(self, random: &mut Random) -> u32 {
        let scaled = self.range(random, 0.0, 1.0) * 4_294_967_295.0;
        match self {
            Self::Quotient => scaled as u32,
            Self::Product => (scaled as i64) as u32,
        }
    }
}

/// How an effect's events follow each other.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Repeat {
    /// One after another, a looping run back to `start` after the last.
    Sequence { start: usize },
    /// All at once, a looping run again when all are through.
    Parallel,
    /// Halo CE: one after another, a looping run from the second of `pair`
    /// (`loop stop event`) back to the first (`loop start event`), and from the
    /// top again once it is through.
    Halo1 { pair: Option<(usize, usize)> },
}

/// What an effect draws, and in what order: one for every run of it.
#[derive(Debug, Clone, PartialEq)]
pub struct EffectDraws {
    pub events: Vec<EventDraws>,
    pub repeat: Repeat,
    /// Not `do not re-use parts when looping`.
    pub reuse_parts: bool,
    pub map: DrawMap,
    /// Its timing draws come from the global seed's stand-in.
    pub deterministic: bool,
    /// What the load makes of a duration that can be 0, in seconds; 0 where it
    /// leaves such a one alone.
    pub tick: f32,
}

impl EffectDraws {
    /// Of `effect`. A part draws only where it is made at all, and every run is
    /// one in the air, in the dry, seen from outside: the draws of the others
    /// would follow the camera.
    pub(super) fn of(effect: &EffectDefinition, setup: &EffectSetup) -> Self {
        let rules = GameRules::of(Some(effect.game)).effects;
        let halo1 = effect.game == GameId::HaloCe;
        let events = (0u16..).zip(&effect.events).map(|(number, event)| {
            let made = |part: &&EffectPart| part.conditions.runs(&PartRun::OUTSIDE) && usize::from(part.location) < effect.locations.len();
            let mut part_draws = Vec::new();
            for part in event.parts.iter().filter(|part| !part.is_system() && part.loop_slot().is_none()).filter(made) {
                if setup.offset.contains(&(number, part.index)) {
                    part_draws.push(PartDraw::Radius { part: part.index });
                }
                if asks_for_location(&part.kind) {
                    part_draws.push(PartDraw::Location { cone: part.cone_angle != 0.0 });
                }
            }
            EventDraws {
                delay: event.delay,
                duration: event.duration,
                skip: event.skip_fraction,
                systems: event.parts.iter().filter(|part| part.is_system()).filter(made).map(|part| usize::from(part.index)).collect(),
                part_draws,
            }
        });
        Self {
            events: events.collect(),
            repeat: if halo1 {
                Repeat::Halo1 { pair: setup.loop_pair }
            } else if effect.flags.parallel_events {
                Repeat::Parallel
            } else {
                Repeat::Sequence { start: effect.loop_start.map_or(0, usize::from) }
            },
            reuse_parts: effect.flags.reuse_parts,
            map: if halo1 || rules.draws_by_product { DrawMap::Product } else { DrawMap::Quotient },
            deterministic: effect.flags.must_be_deterministic,
            tick: match (rules.bakes_event_durations, effect.game) {
                (false, _) => 0.0,
                (true, GameId::Halo2) => HALO2_TICK,
                (true, _) => ONE_TICK,
            },
        }
    }
}

/// Halo 2 bakes a duration to a tick of the old clock (0x6C56E0).
const HALO2_TICK: f32 = 1.0 / 30.0;

/// Whether the game asks a system of its own for a place for the part: a beam,
/// a later contrail, a later light volume.
fn asks_for_location(kind: &EffectPartKind) -> bool {
    match kind {
        EffectPartKind::Trail(trail) => matches!(**trail, TrailDefinition::Strip(_)),
        EffectPartKind::Volume(volume) => matches!(**volume, LightVolumeDefinition::Later(_)),
        // One whose tag did not load drew all the same.
        EffectPartKind::Other(tag) => tag.group.is_some_and(|group| [*b"beam", *b"cntl", *b"ltvl"].contains(&group.to_be_bytes())),
        _ => false,
    }
}

/// One pass of one event: it starts its delay at `start`, in seconds since the
/// effect was made.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RolledPass {
    pub event: usize,
    pub start: f64,
    pub delay: f32,
    pub duration: f32,
    /// Where Halo CE's function going off ended it early.
    pub cut: Option<f64>,
    part_seed: Option<PartDrawSeed>,
}

/// Streams at `event_generate_parts`, after duration and system seed draws.
#[derive(Debug, Clone, Copy, PartialEq)]
struct PartDrawSeed {
    random: Random,
    timing: Option<Random>,
    first: bool,
}

impl PartDrawSeed {
    fn draw(&mut self, map: DrawMap, draw: PartDraw) -> Option<f32> {
        match draw {
            PartDraw::Radius { .. } => Some(map.fraction(self.timing.as_mut().unwrap_or(&mut self.random))),
            PartDraw::Location { cone } if self.first => {
                map.fraction(&mut self.random);
                let fraction = map.fraction(&mut self.random);
                if cone && fraction != 0.0 {
                    map.fraction(&mut self.random);
                }
                map.seed(&mut self.random);
                None
            }
            PartDraw::Location { .. } => None,
        }
    }
}

impl RolledPass {
    /// When its duration begins.
    pub fn begins(&self) -> f64 {
        self.start + f64::from(self.delay)
    }

    pub fn ends(&self) -> f64 {
        let end = self.start + f64::from(self.delay) + f64::from(self.duration);
        self.cut.map_or(end, |cut| cut.min(end))
    }

    /// Whether it came to its duration at all.
    pub fn entered(&self) -> bool {
        self.cut.is_none_or(|cut| self.begins() < cut)
    }
}

/// Halo CE's ticks a second.
const HALO1_RATE: f64 = 30.0;

/// Halo CE's `effect_update` enters or leaves at most so many events a tick.
const HALO1_MOST_A_TICK: u32 = 8;

/// Passes that ended so long before the last moment asked for are forgotten:
/// the longest pre-roll of a family (6 s), the longest gap that is stepped
/// through (1 s), and one second over.
const KEPT_SECONDS: f64 = 8.0;

#[derive(Debug, Clone)]
struct RollState {
    random: Random,
    /// The global seed's stand-in, for an effect that must be deterministic:
    /// its timing draws.
    timing: Option<Random>,
    passes: VecDeque<RolledPass>,
    /// Per event, its last pass among the forgotten ones.
    forgotten: Vec<Option<RolledPass>>,
    /// Before this the passes no longer tell what ran.
    known_from: f64,
    /// Per event, the seed each of its systems drew on its first pass.
    system_seeds: Vec<Vec<(usize, u32)>>,
    /// Sequential: the event last run, whether it ran already, when the
    /// next pass starts. Parallel: when the next restart is.
    last: Option<usize>,
    running_already: Vec<bool>,
    next_start: f64,
    /// The end of the last pass so far.
    ended: f64,
    done: bool,
    /// Events since time last moved on (Halo CE, and a sequence whose events
    /// take no time), and, Halo CE, where this time through the events began.
    still: u32,
    through_from: f64,
    /// Halo CE: it went past its loop.
    stopping: bool,
}

impl RollState {
    /// Where the "potentially deterministic" draws come from.
    fn timing(&mut self) -> &mut Random {
        self.timing.as_mut().unwrap_or(&mut self.random)
    }

    fn push(&mut self, pass: RolledPass) {
        self.ended = self.ended.max(pass.ends());
        self.passes.push_back(pass);
    }

    /// Forgets what ended before `before`, whole starts at a time: parallel
    /// events share one.
    fn forget(&mut self, before: f64) {
        while let Some(front) = self.passes.front().copied() {
            let Some(next) = self.passes.iter().map(|pass| pass.start).find(|&start| start > front.start) else { return };
            if next > before {
                return;
            }
            self.passes.pop_front();
            self.known_from = next;
            if front.entered() {
                self.forgotten[front.event] = Some(front);
            }
        }
    }
}

/// The preview's stand-in for the game's global seed, which a deterministic
/// effect's timing draws come from: one of its own, from the effect's seed.
fn global_seed_stand_in(seed: u32) -> u32 {
    seed.rotate_left(16) ^ 0x9E37_79B9
}

/// What Halo CE does to an attached effect whose function goes off.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Halo1Stop {
    /// It went past its loop on an earlier run and stays marked: its function
    /// going off does not cut it short any more, and it does not loop.
    pub marked: bool,
    /// Its function went off so many seconds into the run.
    pub off: Option<f64>,
}

/// An effect's rolled passes (module doc), made as far as asked.
#[derive(Debug)]
pub struct Rolls {
    draws: Arc<EffectDraws>,
    seed: u32,
    looping: bool,
    stop: Halo1Stop,
    state: Mutex<RollState>,
}

/// `_real_random_range` only where the bounds differ, as `effect_start_event` draws.
fn roll(map: DrawMap, random: &mut Random, [lower, upper]: [f32; 2]) -> f32 {
    if lower == upper { lower } else { map.range(random, lower, upper) }
}

impl Rolls {
    /// A run of `draws`, seeded `seed`, made at 0.
    pub fn new(draws: Arc<EffectDraws>, seed: u32, looping: bool, stop: Halo1Stop) -> Self {
        let state = Mutex::new(Self::fresh(&draws, seed, stop));
        Self { draws, seed, looping, stop, state }
    }

    fn fresh(draws: &EffectDraws, seed: u32, stop: Halo1Stop) -> RollState {
        let count = draws.events.len();
        RollState {
            random: Random(seed),
            timing: draws.deterministic.then(|| Random(global_seed_stand_in(seed))),
            passes: VecDeque::new(),
            forgotten: vec![None; count],
            known_from: f64::NEG_INFINITY,
            system_seeds: vec![Vec::new(); count],
            last: None,
            running_already: vec![false; count],
            next_start: 0.0,
            ended: 0.0,
            done: count == 0,
            still: 0,
            through_from: 0.0,
            stopping: stop.marked,
        }
    }

    /// The same run with another stop: rolled again from its seed.
    pub fn stopped(&self, stop: Halo1Stop) -> Self {
        Self::new(Arc::clone(&self.draws), self.seed, self.looping, stop)
    }

    pub fn draws(&self) -> &Arc<EffectDraws> {
        &self.draws
    }

    pub fn stop(&self) -> Halo1Stop {
        self.stop
    }

    pub fn seed(&self) -> u32 {
        self.seed
    }

    /// Whether it plays its events again and again.
    pub fn looping(&self) -> bool {
        self.looping
    }

    fn lock(&self) -> MutexGuard<'_, RollState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// One more pass (sequential) or cycle (parallel), unless the run ended.
    fn extend(&self, state: &mut RollState) {
        if state.done {
            return;
        }
        match self.draws.repeat {
            Repeat::Sequence { start } => self.next_pass(state, start),
            Repeat::Parallel => self.restart_all(state),
            Repeat::Halo1 { pair } => self.next_halo1_pass(state, pair),
        }
    }

    /// The passes from `from` to `to`, seconds since it was made: all that were
    /// under way in between, and of each event the last before.
    fn rolled(&self, from: f64, to: f64) -> MutexGuard<'_, RollState> {
        let mut state = self.lock();
        if from < state.known_from {
            *state = Self::fresh(&self.draws, self.seed, self.stop);
        }
        while !state.done && state.next_start <= to {
            self.extend(&mut state);
            if state.passes.len() > 1024 {
                state.forget(from.min(to - KEPT_SECONDS));
            }
        }
        state.forget(from.min(to - KEPT_SECONDS));
        state
    }

    /// The pass of `event` that began its duration last by `time`.
    pub fn last_begun(&self, event: usize, time: f64) -> Option<RolledPass> {
        let state = self.rolled(time, time);
        let begun = |pass: &&RolledPass| pass.event == event && pass.entered() && pass.begins() <= time;
        state.passes.iter().rev().find(begun).or_else(|| state.forgotten.get(event)?.as_ref().filter(begun)).copied()
    }

    /// The pass of `event` under way at `time`, its delay too.
    pub fn under_way(&self, event: usize, time: f64) -> Option<RolledPass> {
        self.rolled(time, time).passes.iter().rev().find(|pass| pass.event == event && pass.start <= time && time < pass.ends()).copied()
    }

    /// Every pass that starts by `to` and ends after `from`, in the order the
    /// game makes them, put after what `passes` holds.
    pub fn passes_within(&self, from: f64, to: f64, passes: &mut Vec<RolledPass>) {
        let state = self.rolled(from, to);
        passes.extend(state.passes.iter().filter(|pass| pass.start <= to && pass.ends() > from));
    }

    /// The passes to `time`, copied.
    #[cfg(test)]
    pub fn passes_to(&self, time: f64) -> Vec<RolledPass> {
        self.rolled(f64::NEG_INFINITY, time).passes.iter().copied().collect()
    }

    /// Event `event`'s first pass, rolling only as far as that: none where the
    /// run ends first or every pass for a long while skips it.
    pub fn first_pass(&self, event: usize) -> Option<RolledPass> {
        // From the seed again: what is kept may no longer hold it.
        let mut state = Self::fresh(&self.draws, self.seed, self.stop);
        // Every event has run within a few cycles unless skips keep passing it.
        for _ in 0..=64 * self.draws.events.len().max(1) {
            if let Some(pass) = state.passes.iter().find(|pass| pass.event == event && pass.entered()) {
                return Some(*pass);
            }
            if state.done {
                return None;
            }
            state.passes.clear();
            self.extend(&mut state);
        }
        None
    }

    /// When a run that ends is through: none for one that never does.
    pub fn finished(&self) -> Option<f64> {
        if self.looping && !matches!((self.draws.repeat, self.stop.off), (Repeat::Halo1 { .. }, Some(_))) {
            return None;
        }
        let mut state = self.lock();
        while !state.done {
            self.extend(&mut state);
        }
        Some(state.ended)
    }

    /// Whether it is through by `time`.
    pub fn is_over(&self, time: f64) -> bool {
        {
            let state = self.lock();
            if !state.done && state.next_start > time {
                return false;
            }
        }
        self.finished().is_some_and(|end| time >= end)
    }

    /// The seed system `system` of event `event` drew on its first pass, if
    /// it drew one: the passes are rolled until that event has run.
    pub fn system_seed(&self, event: usize, system: usize) -> Option<u32> {
        let mut state = self.lock();
        // Every event has run within a cycle of every event's first pass.
        for _ in 0..=4 * self.draws.events.len().max(1) {
            if let Some(seeds) = state.system_seeds.get(event).filter(|seeds| !seeds.is_empty()) {
                return seeds.iter().find(|(at, _)| *at == system).map(|(_, seed)| *seed);
            }
            if state.done {
                return None;
            }
            self.extend(&mut state);
        }
        None
    }

    /// The draws one event makes as it enters its duration: its duration,
    /// its systems' seeds where it has not run already, its parts'.
    fn enter_duration(&self, state: &mut RollState, event: usize) -> (f32, Option<PartDrawSeed>) {
        let draws = &self.draws.events[event];
        let map = self.draws.map;
        let duration = roll(map, state.timing(), draws.duration);
        let first = !state.running_already[event];
        if first {
            let seeds: Vec<(usize, u32)> = draws.systems.iter().map(|&system| (system, map.seed(&mut state.random))).collect();
            if state.system_seeds[event].is_empty() {
                state.system_seeds[event] = seeds;
            }
        }
        // `event_generate_parts`, before the event is marked as run.
        let mut parts = PartDrawSeed { random: state.random, timing: state.timing, first };
        let seed = draws.part_draws.iter().any(|draw| matches!(draw, PartDraw::Radius { .. })).then_some(parts);
        for &draw in &draws.part_draws {
            parts.draw(map, draw);
        }
        (state.random, state.timing) = (parts.random, parts.timing);
        if self.draws.reuse_parts {
            state.running_already[event] = true;
        }
        // Without the load's bake (Halo 3, ODST, Reach) a duration of 0 stays
        // 0: `event_update_time` (Halo 3 0x1405027E0, ODST 0x14056A0D0, Reach
        // 0x1405CCD60) finds no time left in it, generates its parts with a
        // step of 0 and goes on within the same update.
        (duration.max(0.0), seed)
    }

    pub(super) fn offset_radius(&self, pass: &RolledPass, index: u16, [low, high]: [f32; 2]) -> Option<f32> {
        let mut seed = pass.part_seed?;
        for &draw in &self.draws.events.get(pass.event)?.part_draws {
            let fraction = seed.draw(self.draws.map, draw);
            if matches!(draw, PartDraw::Radius { part } if part == index) {
                return fraction.map(|fraction| fraction * (high - low) + low);
            }
        }
        None
    }

    /// `effect_get_next_event_index` then `effect_set_event`: one pass of
    /// the next event, sequentially.
    fn next_pass(&self, state: &mut RollState, loop_start: usize) {
        let count = self.draws.events.len();
        let map = self.draws.map;
        let mut next = state.last;
        let mut considered = 0;
        let chosen = loop {
            considered += 1;
            if considered > 4 * count {
                // Every event skipped, over and over.
                break None;
            }
            let candidate = match next {
                Some(at) if self.looping && at + 1 >= count => loop_start.min(count - 1),
                Some(at) => at + 1,
                None => 0,
            };
            if candidate >= count {
                break None;
            }
            let skip = self.draws.events[candidate].skip;
            if skip > 0.0 && map.range(state.timing(), 0.0, 1.0) < skip {
                next = Some(candidate);
                continue;
            }
            break Some(candidate);
        };
        let Some(event) = chosen else {
            state.done = true;
            return;
        };
        if state.last != Some(event) {
            // `effect_set_event`: a new block index has not run.
            state.running_already[event] = false;
        }
        state.last = Some(event);
        let delay = roll(map, state.timing(), self.draws.events[event].delay).max(0.0);
        let (duration, part_seed) = self.enter_duration(state, event);
        let pass = RolledPass { event, start: state.next_start, delay, duration, cut: None, part_seed };
        state.next_start = pass.ends();
        // The next event starts at the moment one of no time ends, as
        // `event_update_time` goes on within its update. A run that loops
        // round all its events without time passing never leaves that update
        // in the game (Reach 0x1405CCEC0 loops while time is left); here the
        // next round starts a tick later, so the preview does not stop.
        if pass.ends() > pass.start {
            state.still = 0;
        } else {
            state.still += 1;
            if state.still as usize >= count {
                state.still = 0;
                state.next_start += f64::from(ONE_TICK);
            }
        }
        state.push(pass);
        if !self.looping && event + 1 >= count {
            state.done = true;
        }
    }

    /// `effect_restart_all_events`, then each delayed event entering its
    /// duration in the order the game's ticks reach them.
    fn restart_all(&self, state: &mut RollState) {
        let start = state.next_start;
        let count = self.draws.events.len();
        let mut delays = vec![0.0f32; count];
        let mut durations = vec![None; count];
        for event in 0..count {
            delays[event] = roll(self.draws.map, state.timing(), self.draws.events[event].delay).max(0.0);
            if delays[event] == 0.0 {
                durations[event] = Some(self.enter_duration(state, event));
            }
        }
        // The rest as their delays end: by tick, then in the events' order.
        let tick = |delay: f32| (delay / ONE_TICK).ceil() as i64;
        let mut waiting: Vec<usize> = (0..count).filter(|&event| durations[event].is_none()).collect();
        waiting.sort_by_key(|&event| (tick(delays[event]), event));
        for event in waiting {
            durations[event] = Some(self.enter_duration(state, event));
        }
        let mut end = start + f64::from(ONE_TICK);
        for event in 0..count {
            let (duration, part_seed) = durations[event].unwrap_or((ONE_TICK, None));
            let pass = RolledPass { event, start, delay: delays[event], duration, cut: None, part_seed };
            end = end.max(pass.ends());
            state.push(pass);
        }
        state.next_start = end;
        if !self.looping {
            state.done = true;
        }
    }

    /// `effect_update`'s way from one event to the next (0x4D41D0, 0x4D4D30),
    /// and `effect_stop`'s past the loop. `state.last` is none where the run
    /// stands before its first event, which no skip passes over.
    fn next_halo1_pass(&self, state: &mut RollState, pair: Option<(usize, usize)>) {
        let count = self.draws.events.len();
        let map = self.draws.map;
        let start = state.next_start;
        let event = match state.last {
            None => {
                state.through_from = start;
                0
            }
            Some(last) => {
                let mut next = match pair {
                    Some((first, stop)) if self.looping && last == stop && !state.stopping => first,
                    Some(_) | None => last + 1,
                };
                while next < count && map.fraction(state.timing()) < self.draws.events[next].skip {
                    next += 1;
                }
                if next >= count {
                    return self.halo1_through(state, start);
                }
                next
            }
        };
        let draws = &self.draws.events[event];
        let delay = map.range(state.timing(), draws.delay[0], draws.delay[1]).max(0.0);
        let mut pass = RolledPass { event, start, delay, duration: 0.0, cut: None, part_seed: None };
        // `effect_stop` leaves the event where it stands, once.
        let off = self.stop.off.filter(|_| !state.stopping);
        if let Some(off) = off.filter(|&off| off <= pass.begins()) {
            pass.cut = Some(off.max(start));
            return self.halo1_stop(state, pass, pair);
        }
        pass.duration = map.range(state.timing(), draws.duration[0], draws.duration[1]).max(0.0);
        if let Some(off) = off.filter(|&off| off < pass.ends()) {
            pass.cut = Some(off);
            return self.halo1_stop(state, pass, pair);
        }
        state.last = Some(event);
        state.next_start = pass.ends();
        if state.next_start > start {
            state.still = 0;
        } else {
            state.still += 1;
            if state.still >= HALO1_MOST_A_TICK {
                state.still = 0;
                state.next_start = ((start * HALO1_RATE + 1e-6).floor() + 1.0) / HALO1_RATE;
            }
        }
        state.push(pass);
    }

    /// On to what follows the loop, or done.
    fn halo1_stop(&self, state: &mut RollState, pass: RolledPass, pair: Option<(usize, usize)>) {
        let at = pass.ends();
        state.push(pass);
        state.stopping = true;
        state.next_start = at;
        let after = pair.map(|(_, stop)| stop + 1).filter(|&next| next < self.draws.events.len());
        let Some(next) = after else {
            state.done = true;
            return;
        };
        let draws = &self.draws.events[next];
        let map = self.draws.map;
        let delay = map.range(state.timing(), draws.delay[0], draws.delay[1]).max(0.0);
        let duration = map.range(state.timing(), draws.duration[0], draws.duration[1]).max(0.0);
        let pass = RolledPass { event: next, start: at, delay, duration, cut: None, part_seed: None };
        state.last = Some(next);
        state.next_start = pass.ends();
        state.push(pass);
    }

    /// Through all events at `end`: one that is attached and on starts from the
    /// top with the first tick that begins then or later, and never in the tick
    /// it started in.
    fn halo1_through(&self, state: &mut RollState, end: f64) {
        let ticks = ((end * HALO1_RATE - 1e-6).ceil()).max((state.through_from * HALO1_RATE + 1e-6).floor() + 1.0);
        let again = ticks / HALO1_RATE;
        if !self.looping || self.stop.off.is_some_and(|off| off < again) {
            state.done = true;
            return;
        }
        state.last = None;
        state.next_start = again;
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    fn draws(events: Vec<EventDraws>, repeat: Repeat, reuse_parts: bool, map: DrawMap) -> Arc<EffectDraws> {
        Arc::new(EffectDraws { events, repeat, reuse_parts, map, deterministic: false, tick: ONE_TICK })
    }

    /// A run of a sequence that loops to its first event, as the later games'
    /// attachments.
    fn looped(seed: u32, events: Vec<EventDraws>, reuse_parts: bool) -> Rolls {
        Rolls::new(draws(events, Repeat::Sequence { start: 0 }, reuse_parts, DrawMap::Quotient), seed, true, Halo1Stop::default())
    }

    fn pass(event: usize, start: f64, delay: f32, duration: f32) -> RolledPass {
        RolledPass { event, start, delay, duration, cut: None, part_seed: None }
    }

    fn fixed(delay: f32, duration: f32) -> EventDraws {
        EventDraws { delay: [delay; 2], duration: [duration; 2], skip: 0.0, systems: Vec::new(), part_draws: Vec::new() }
    }

    /// The seed the default map draws.
    fn system_seed(random: &mut Random) -> u32 {
        DrawMap::Quotient.seed(random)
    }

    /// Fixed bounds draw nothing: the passes are the tag's, one after
    /// another from the origin. Control: a random duration draws from the
    /// seed, and a second effect of the same seed draws the same.
    #[test]
    fn fixed_bounds_draw_nothing_and_random_ones_follow_the_seed() {
        let rolls = looped(7, vec![fixed(0.5, 1.0), fixed(0.0, 2.0)], true);
        let passes = rolls.passes_to(10.0);
        assert_eq!(passes[0], pass(0, 0.0, 0.5, 1.0));
        assert_eq!(passes[1], pass(1, 1.5, 0.0, 2.0));
        assert_eq!(passes[2].start, 3.5);
        let random = |seed| looped(seed, vec![EventDraws { duration: [0.2, 2.5], ..fixed(0.0, 0.0) }], true);
        let (a, b, c) = (random(7).passes_to(10.0), random(7).passes_to(10.0), random(8).passes_to(10.0));
        assert_eq!(a, b, "the same seed rolls the same");
        assert_ne!(a[0].duration, c[0].duration, "another seed rolls another");
        let mut expected = Random(7);
        assert_eq!(a[0].duration, expected.range(0.2, 2.5), "the first draw is the first pass's duration");
        assert_eq!(a[1].duration, expected.range(0.2, 2.5), "the event ran already: no system draws between");
        assert!(a.iter().all(|pass| (0.2..=2.5).contains(&pass.duration)));
    }

    /// A beam's, contrail's or light volume's location draws
    /// (velocity, then seed) come only while its event has not run already
    /// (`event_request_*_system_location`), after the systems' seeds. A
    /// single looping event runs already after its first pass, so its second
    /// duration follows the first and the three location draws directly.
    /// Control: offset radii (`part_draws`) draw every pass, so the same
    /// three draws come before the second duration too.
    #[test]
    fn location_draws_come_only_on_an_events_first_pass() {
        let event = |part_draws| EventDraws { duration: [0.5, 2.0], part_draws, ..fixed(0.0, 0.0) };
        let location = || vec![PartDraw::Location { cone: false }];
        let first_only = looped(5, vec![event(location())], true).passes_to(10.0);
        let mut expected = Random(5);
        assert_eq!(first_only[0].duration, expected.range(0.5, 2.0));
        (0..3).for_each(|_| { expected.unit(); });
        assert_eq!(first_only[1].duration, expected.range(0.5, 2.0), "after the first pass's location draws");
        assert_eq!(first_only[2].duration, expected.range(0.5, 2.0), "the event ran already: no location draws");
        let every = looped(5, vec![event(vec![PartDraw::Radius { part: 0 }; 3])], true).passes_to(10.0);
        assert_eq!(every[1].duration, first_only[1].duration);
        assert_ne!(every[2].duration, first_only[2].duration, "the control: offset radii draw every pass");
        let unreused = looped(5, vec![event(location())], false).passes_to(10.0);
        assert_eq!(unreused[2].duration, every[2].duration, "`do not re-use parts`: every pass is a first pass");
    }

    #[test]
    fn offset_radius_uses_the_draw_consumed_by_the_pass() {
        let parts = vec![PartDraw::Location { cone: false }, PartDraw::Radius { part: 2 }, PartDraw::Radius { part: 4 }];
        let rolls = looped(17, vec![EventDraws { part_draws: parts, ..fixed(0.0, 1.0) }], true);
        let passes = rolls.passes_to(1.5);
        let mut expected = Random(17);
        for _ in 0..3 {
            expected.unit();
        }
        for pass in &passes[..2] {
            assert_eq!(rolls.offset_radius(pass, 2, [0.0, 1.0]), Some(expected.unit()));
            assert_eq!(rolls.offset_radius(pass, 4, [0.0, 1.0]), Some(expected.unit()));
            assert_eq!(rolls.offset_radius(pass, 3, [0.0, 1.0]), None);
        }
    }

    /// An effect that must be deterministic draws its times
    /// from the global seed's stand-in and leaves its own seed to its systems,
    /// so its first system's seed is the effect seed's first draw. Control:
    /// otherwise the duration draws first and the seed is the second draw.
    #[test]
    fn a_deterministic_effects_times_leave_its_own_seed_to_its_systems() {
        let event = EventDraws { duration: [0.5, 2.0], systems: vec![0], ..fixed(0.0, 0.0) };
        let deterministic = EffectDraws { deterministic: true, ..(*draws(vec![event.clone()], Repeat::Sequence { start: 0 }, true, DrawMap::Quotient)).clone() };
        let global = Rolls::new(Arc::new(deterministic), 11, true, Halo1Stop::default());
        let passes = global.passes_to(5.0);
        assert_eq!(passes[0].duration, Random(global_seed_stand_in(11)).range(0.5, 2.0), "the duration from the global stream");
        assert_eq!(global.system_seed(0, 0), Some(system_seed(&mut Random(11))), "the system's seed is the effect's first draw");
        let own = looped(11, vec![event], true);
        let mut expected = Random(11);
        assert_eq!(own.passes_to(5.0)[0].duration, expected.range(0.5, 2.0));
        assert_eq!(own.system_seed(0, 0), Some(system_seed(&mut expected)), "the control: the seed after the duration");
        assert_ne!(own.system_seed(0, 0), global.system_seed(0, 0));
    }

    /// On its first pass an event draws its systems' seeds after its delay
    /// and duration; a single looping event runs already after it, so later
    /// passes draw none (a restart). Control: a sequence of two events makes
    /// each new block index draw again.
    #[test]
    fn systems_draw_on_an_events_first_pass_after_its_times() {
        let event = EventDraws { delay: [0.0, 1.0], duration: [1.0, 2.0], skip: 0.0, systems: vec![0, 2], part_draws: Vec::new() };
        let rolls = looped(3, vec![event.clone()], true);
        let passes = rolls.passes_to(20.0);
        let mut expected = Random(3);
        assert_eq!(passes[0].delay, expected.range(0.0, 1.0));
        assert_eq!(passes[0].duration, expected.range(1.0, 2.0));
        assert_eq!(rolls.system_seed(0, 0), Some(system_seed(&mut expected)));
        assert_eq!(rolls.system_seed(0, 2), Some(system_seed(&mut expected)));
        assert_eq!(rolls.system_seed(0, 1), None, "an unallowed system draws nothing");
        assert_eq!(passes[1].delay, expected.range(0.0, 1.0), "the second pass draws no seeds");
        let two = looped(3, vec![event.clone(), event], true);
        let passes = two.passes_to(20.0);
        let mut expected = Random(3);
        let mut skip = |n: usize| (0..n).for_each(|_| { expected.unit(); });
        skip(4);
        assert_eq!(passes[1].delay, expected.range(0.0, 1.0), "event 1 after event 0's four draws");
    }

    /// Parallel events start together, draw their delays in order, enter their
    /// durations as their delays end, and restart when all have finished.
    #[test]
    fn parallel_events_restart_together() {
        let rolls = Rolls::new(draws(vec![fixed(0.5, 1.0), fixed(0.0, 0.25)], Repeat::Parallel, true, DrawMap::Quotient), 1, true, Halo1Stop::default());
        let passes = rolls.passes_to(2.0);
        assert_eq!(&passes[..2], &[
            pass(0, 0.0, 0.5, 1.0),
            pass(1, 0.0, 0.0, 0.25),
        ]);
        assert_eq!(passes[2].start, 1.5, "the next cycle after the longer");
    }

    /// A run that does not loop ends after its last event, and a skipped
    /// event takes a draw and no pass.
    #[test]
    fn a_run_ends_and_skips_take_a_draw() {
        let skipped = EventDraws { skip: 1.0, ..fixed(0.0, 1.0) };
        let rolls = Rolls::new(draws(vec![fixed(0.0, 1.0), skipped, fixed(0.0, 0.5)], Repeat::Sequence { start: 0 }, true, DrawMap::Quotient), 5, false, Halo1Stop::default());
        let passes = rolls.passes_to(100.0);
        assert_eq!(passes.iter().map(|pass| pass.event).collect::<Vec<_>>(), vec![0, 2]);
        assert_eq!(rolls.finished(), Some(1.5));
    }

    /// A seed whose `draw`th draw has high bits `high` (the generator run
    /// backwards from that state).
    fn seed_drawing(high: u32, draw: usize) -> u32 {
        const INVERSE: u32 = 4_276_115_653; // 1664525⁻¹ mod 2³²
        (0..draw).fold(high << 16, |state, _| state.wrapping_sub(1_013_904_223).wrapping_mul(INVERSE))
    }

    /// A light volume's location draws a direction only where
    /// its cone fraction × cone is not 0 (haloreach.dll 0x18011A8D8): a
    /// fraction of exactly 0 (high bits 0) draws speed, fraction and seed,
    /// so the second pass's duration is the fifth draw. Control: a fraction
    /// that is not 0 draws the direction too (the sixth), and a part with no
    /// cone never does.
    #[test]
    fn a_location_whose_cone_fraction_is_zero_draws_no_direction() {
        let event = |cone| EventDraws { duration: [0.5, 2.0], part_draws: vec![PartDraw::Location { cone }], ..fixed(0.0, 0.0) };
        let second = |seed, cone| looped(seed, vec![event(cone)], true).passes_to(10.0)[1].duration;
        let nth = |seed, draw: usize| {
            let mut random = Random(seed);
            (1..draw).for_each(|_| { random.unit(); });
            random.range(0.5, 2.0)
        };
        // Draws: duration, speed, fraction (3rd), [direction], seed.
        let zero = seed_drawing(0, 3);
        assert_eq!(second(zero, true), nth(zero, 5), "fraction 0: no direction");
        assert_eq!(second(zero, false), nth(zero, 5));
        let some = seed_drawing(0x1234, 3);
        assert_eq!(second(some, true), nth(some, 6), "the control: a direction is drawn");
        assert_eq!(second(some, false), nth(some, 5), "the control: no cone, no direction");
    }

    /// Reach's draws multiply the high bits by the `f32` 1/65535
    /// (haloreach.dll 0x18011A850, constant 0x37800080), which differs from
    /// dividing by 65535 in the last bit for 512 of the 65536 states (high
    /// bits 257 is the first), and a seed of fraction 1.0 wraps to 0
    /// (`cvttss2si rax`). Control: the quotient map keeps the quotient and
    /// saturates.
    #[test]
    fn reach_draws_multiply_by_the_inverse_of_65535() {
        let event = EventDraws { duration: [0.0, 1.0], systems: vec![0], ..fixed(0.0, 0.0) };
        let rolls = |seed, map| Rolls::new(draws(vec![event.clone()], Repeat::Sequence { start: 0 }, true, map), seed, true, Halo1Stop::default());
        let seed = seed_drawing(257, 1);
        let product = rolls(seed, DrawMap::Product).passes_to(1.0)[0].duration;
        let quotient = rolls(seed, DrawMap::Quotient).passes_to(1.0)[0].duration;
        assert_eq!(product, 257.0 * 1.525_902_2e-5);
        assert_eq!(quotient, 257.0 / 65_535.0);
        assert_ne!(product, quotient, "the control: the two maps differ here");
        let full = seed_drawing(0xFFFF, 2);
        assert_eq!(rolls(full, DrawMap::Product).system_seed(0, 0), Some(0), "1.0 × 2³² wraps to 0");
        assert_eq!(rolls(full, DrawMap::Quotient).system_seed(0, 0), Some(u32::MAX), "the control: saturates");
    }

    /// What was forgotten is rolled again from the seed: a run answers alike
    /// whatever it was asked before, and holds only the last seconds.
    #[test]
    fn a_question_about_long_ago_gets_the_same_answer() {
        let events = || vec![EventDraws { delay: [0.0, 0.1], duration: [0.05, 0.2], ..fixed(0.0, 0.0) }, fixed(0.0, 0.1)];
        let (asked, fresh) = (looped(9, events(), true), looped(9, events(), true));
        let early = asked.last_begun(1, 2.0);
        assert!(early.is_some());
        asked.last_begun(1, 900.0);
        assert!(asked.lock().passes.len() < 200, "only what is near the last question");
        assert_eq!(asked.last_begun(1, 2.0), early);
        assert_eq!(asked.last_begun(0, 900.0), fresh.last_begun(0, 900.0));
    }

    fn halo1(events: Vec<EventDraws>, pair: Option<(usize, usize)>, stop: Halo1Stop) -> Rolls {
        Rolls::new(draws(events, Repeat::Halo1 { pair }, true, DrawMap::Product), 1, true, stop)
    }

    fn order(rolls: &Rolls, time: f64) -> Vec<usize> {
        rolls.passes_to(time).iter().map(|pass| pass.event).collect()
    }

    /// Halo CE loops between its two events while it is on; its function going
    /// off cuts the event short and plays what follows the loop, once.
    #[test]
    fn halo_ce_goes_on_past_its_loop_when_its_function_goes_off() {
        let events = || vec![fixed(0.0, 0.5), fixed(0.0, 0.5), fixed(0.0, 0.5)];
        let on = halo1(events(), Some((1, 1)), Halo1Stop::default());
        assert_eq!(order(&on, 1.9), vec![0, 1, 1, 1]);
        assert_eq!(on.finished(), None);
        let off = on.stopped(Halo1Stop { marked: false, off: Some(1.2) });
        assert_eq!(order(&off, 10.0), vec![0, 1, 1, 2]);
        assert_eq!(off.passes_to(10.0)[2].ends(), 1.2, "the event it was in is cut short");
        assert_eq!(off.finished(), Some(1.7));
        // One that went past its loop before neither loops nor stops.
        let marked = on.stopped(Halo1Stop { marked: true, off: Some(0.2) });
        assert_eq!(order(&marked, 10.0), vec![0, 1, 2]);
    }

    /// Without a loop Halo CE's effect is through after its last event, and one
    /// that is still on starts from the top with the next tick.
    #[test]
    fn halo_ce_starts_again_on_the_tick_after_it_is_through() {
        let rolls = halo1(vec![fixed(0.0, 0.05), fixed(0.0, 0.0)], None, Halo1Stop::default());
        let passes = rolls.passes_to(0.2);
        assert_eq!(passes[2].event, 0);
        assert!((passes[2].start - 2.0 / 30.0).abs() < 1e-9, "{passes:?}");
        // Nothing in it lasts: once a tick, not over and over in one.
        let still = halo1(vec![fixed(0.0, 0.0)], None, Halo1Stop::default());
        assert_eq!(still.passes_to(0.99).len(), 30);
    }

    use crate::effects::effects::times::EffectTimes;

    /// One after another, and a looping run goes back to its `loop start event`,
    /// not to the first: the first event never comes round again.
    #[test]
    fn events_follow_each_other_and_loop_from_the_loop_start() {
        let draws = draws(vec![fixed(0.0, 1.0), fixed(0.0, 2.0)], Repeat::Sequence { start: 1 }, true, DrawMap::Quotient);
        let rolls = Rolls::new(Arc::clone(&draws), 1, true, Halo1Stop::default());
        let passes = rolls.passes_to(7.5);
        assert_eq!(&passes[..4], &[pass(0, 0.0, 0.0, 1.0), pass(1, 1.0, 0.0, 2.0), pass(1, 3.0, 0.0, 2.0), pass(1, 5.0, 0.0, 2.0)]);
        assert!(passes.iter().skip(1).all(|pass| pass.event == 1));
        let times = EffectTimes::looping(&draws, 1, false);
        assert_eq!(times.age(0, 0.5), Some(0.5));
        assert_eq!(times.age(1, 0.5), None);
        assert_eq!(times.age(1, 2.0), Some(0.5));
        assert_eq!(times.age(0, 3.5), None, "the first event never comes round again");
        assert_eq!(times.age(1, 3.5), Some(0.25));
    }

    /// A duration the load baked to a tick is seen at age 0 whenever it runs,
    /// and a single such event that loops without a delay never changes.
    #[test]
    fn a_duration_that_can_be_zero_bakes_to_a_tick_and_stays_at_age_zero() {
        let draws = draws(vec![fixed(0.0, ONE_TICK)], Repeat::Sequence { start: 0 }, true, DrawMap::Quotient);
        let times = EffectTimes::looping(&draws, 1, false);
        for time in [0.0, 0.001, 7.3] {
            assert_eq!(times.age(0, time), Some(0.0), "{time}");
        }
        assert!(!times.moves());
        let longer = EffectTimes::looping(&self::draws(vec![fixed(0.0, 2.0)], Repeat::Sequence { start: 0 }, true, DrawMap::Quotient), 1, false);
        assert!(longer.moves(), "the control: one of 2 s ages");
    }

    /// Where the load leaves a duration that can be 0 alone (MCC Halo 3, ODST
    /// and Reach Sapien, `tick` 0), it is rolled as authored (Reach
    /// `effect_start_event` 0x1405C4621), and one of nothing at all takes no
    /// time: `event_update_time` (Reach 0x1405CCD60) goes on to the next event
    /// within the same update, so that event starts at the same moment. The
    /// old test gave it a tick, which no traced Sapien does.
    #[test]
    fn an_unbaked_duration_that_can_be_zero_is_rolled_as_authored() {
        let unbaked = |events: Vec<EventDraws>, looping: bool| {
            let draws = EffectDraws { tick: 0.0, ..(*draws(events, Repeat::Sequence { start: 0 }, true, DrawMap::Quotient)).clone() };
            Rolls::new(Arc::new(draws), 3, looping, Halo1Stop::default())
        };
        let rolled = unbaked(vec![EventDraws { duration: [0.0, 3.0], ..fixed(0.0, 0.0) }], false);
        assert_eq!(rolled.passes_to(10.0)[0].duration, Random(3).range(0.0, 3.0));
        let passes = unbaked(vec![fixed(0.0, 0.0), fixed(0.0, 1.0)], false).passes_to(10.0);
        assert_eq!(&passes[..], &[pass(0, 0.0, 0.0, 0.0), pass(1, 0.0, 0.0, 1.0)], "the next event starts as one of no time does");
        // Looping round events that all take no time never leaves the game's
        // update; the preview's next round starts a tick later.
        let rounds = unbaked(vec![fixed(0.0, 0.0), fixed(0.0, 0.0)], true).passes_to(2.5 * f64::from(ONE_TICK));
        let starts: Vec<f64> = rounds.iter().map(|pass| pass.start).collect();
        let tick = f64::from(ONE_TICK);
        assert_eq!(starts, [0.0, 0.0, tick, tick, 2.0 * tick, 2.0 * tick]);
    }

    /// The `effect` `path` of `game`'s kit, and what it draws.
    fn kit_draws(game: GameId, path: &str) -> Option<(Arc<EffectDefinition>, Arc<EffectDraws>)> {
        let kit = crate::tag_files::test_kits::kit(game)?;
        let effect = kit.tags().runtime::<EffectDefinition>((b"effe", path), &()).unwrap_or_else(|error| panic!("{path}: {error}"));
        let draws = Arc::new(EffectDraws::of(&effect, &EffectSetup::default()));
        Some((effect, draws))
    }

    /// With `BLAM_TEST_HREK`: a parallel effect restarts every event each cycle
    /// (`effect_restart_all_events`, the 360's 0x82EB2548) without asking
    /// `effect_get_next_event_index`, so no skip is drawn. The large ceiling
    /// dust is parallel, so its skip fractions (0.67, 0.67, 0.33) never apply.
    /// Control: the same events in sequence skip, the dust (0.33) running more
    /// often than the debris (0.67).
    #[test]
    fn kit_reach_parallel_ceiling_dust_never_skips() {
        let path = r"fx\fx_library\ambient\ceiling_dust\human_dust_fall_large\human_dust_fall_large";
        let Some((_, draws)) = kit_draws(GameId::HaloReach, path) else { return };
        assert_eq!(draws.repeat, Repeat::Parallel);
        assert_eq!(draws.events.iter().map(|event| event.skip).collect::<Vec<_>>(), vec![0.67, 0.67, 0.33]);
        let count = |passes: &[RolledPass], event: usize| passes.iter().filter(|pass| pass.event == event).count();
        let passes = Rolls::new(Arc::clone(&draws), 7, true, Halo1Stop::default()).passes_to(60.0);
        assert!(count(&passes, 0) > 10, "the dust loops");
        assert_eq!([count(&passes, 0), count(&passes, 1)], [count(&passes, 2); 2], "parallel: every event every cycle");
        let sequential = EffectDraws { repeat: Repeat::Sequence { start: 0 }, ..(*draws).clone() };
        let passes = Rolls::new(Arc::new(sequential), 7, true, Halo1Stop::default()).passes_to(60.0);
        assert!(count(&passes, 2) > count(&passes, 0), "the control: in sequence the debris skips more: {} against {}", count(&passes, 2), count(&passes, 0));
    }

    /// With `BLAM_TEST_H2EK`: Halo 2 rolls an event's delay and duration each
    /// pass (`sub_7D1C00`, `sub_7D28C0`, MCC halo2_mcc_tool). `sparking_light`,
    /// one looping event, begins its passes at gaps that vary within its
    /// bounds. Control: the same event at its middles begins them at one gap.
    #[test]
    fn kit_halo2_event_times_roll_each_pass() {
        assert!(GameRules::of(Some(GameId::Halo2)).effects.rolls_event_times, "Halo 2 rolls");
        let path = r"effects\scenery\sparks\sparking_light";
        let Some((effect, draws)) = kit_draws(GameId::Halo2, path) else { return };
        let ([delay_low, delay_high], [duration_low, duration_high]) = (effect.events[0].delay, effect.events[0].duration);
        assert!(delay_high > delay_low && duration_high > duration_low, "{path}: its times are ranges");
        let gaps = |draws: Arc<EffectDraws>| {
            let begins: Vec<f64> = Rolls::new(draws, 5, true, Halo1Stop::default()).passes_to(20.0).iter().filter(|pass| pass.event == 0).map(RolledPass::begins).collect();
            begins.windows(2).map(|pair| (pair[1] - pair[0]) as f32).collect::<Vec<f32>>()
        };
        let rolled = gaps(Arc::clone(&draws));
        let (least, most) = (delay_low + duration_low - 1e-4, delay_high + duration_high + 1e-4);
        assert!(rolled.len() > 5 && rolled.iter().all(|gap| (least..=most).contains(gap)), "each pass within its bounds: {rolled:?}");
        let spread = rolled.iter().copied().fold(f32::MIN, f32::max) - rolled.iter().copied().fold(f32::MAX, f32::min);
        assert!(spread > 0.05, "the gaps vary: {rolled:?}");
        let middle = |[low, high]: [f32; 2]| [(low + high) * 0.5; 2];
        let mut fixed = (*draws).clone();
        for event in &mut fixed.events {
            (event.delay, event.duration) = (middle(event.delay), middle(event.duration));
        }
        let plain = gaps(Arc::new(fixed));
        assert!(plain.windows(2).all(|pair| (pair[0] - pair[1]).abs() < 1e-4), "the control: one gap: {plain:?}");
    }
}
