//! One object's functions, for whatever reads them at any time.
//!
//! A state is a definition's functions, the numbers one object feeds them
//! ([`FunctionInputs`]), whom it asks for what it does not answer, and what
//! drives it past the clock. It never changes: a panel, a jeep or a device
//! that moves makes the next state from it ([`ObjectFunctionState::with_inputs`]).
//! So a paused or rewound frame reads what it read before, and what a
//! frame costs does not depend on how many read it.
//!
//! Times are seconds on the world's clock, 0 as its view opens and for a
//! still. By then the periodic functions of Halo 2 and later have run
//! [`STILL_TIME`]; a gear, loose equipment and all of Halo CE count from 0.
//!
//! # Whom an object asks
//!
//! `object_get_function_value` hands a name that nothing on the object
//! answers to the object's parent, but only for one made by its parent's model
//! variant (`_object_created_with_parent_bit`, Ares `objects.cpp:4076`; Halo 2
//! object flags `+4` mask `0x4000000`, which `object_create_children`
//! `0x86D8A0` alone sets). An attached or placed object asks nobody. A held
//! weapon asks its unit for the few names its game passes on. Halo CE has no
//! such walk.
//!
//! # Loose equipment
//!
//! Only game ticks advance equipment nobody holds:
//!
//! - its mine's timeout, which creation starts in Halo 3 and ODST for one
//!   without `charges` (Halo 3 Sapien `0x1409D4DF0`, ODST `0x140A78B10`), in
//!   Reach for a `tree of life` alone (`0x141147540` → `0x14112A1D0` →
//!   `0x14112A6F0`) and in Halo 4 and Halo 2 Anniversary for either (Halo 4
//!   tag_test `0x140F1EE20` → `0x140F17D40`, H2A Sapien `0x1412534B0` →
//!   `0x14124C3A0`);
//! - from Reach on the energy of its one mine or tree of life;
//! - functions that run after their target at a constant velocity, where the
//!   target follows the vitality alone.
//!
//! No unit holds it, nothing touches it and nothing damages it. Run out, it
//! stays in the level with its depleted functions: an editor still shows what
//! is placed there.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use blam_tags::game::GameId;

use crate::game::game_rules::{HALO1_TICK_RATE, MCC_TICK_RATE};
use crate::game::game_time::STILL_TIME;
use crate::items::equipment::{EquipmentAbility, EquipmentCharge, EquipmentDefinition};
use crate::objects::object_functions::evaluate::Moment;
use crate::objects::object_functions::names::{FunctionName, FunctionValue};
use crate::objects::object_functions::object_functions_halo1::CeObjectFunctions;
use crate::objects::object_functions::read::{FunctionInputs, NamedObjectFunctions, ObjectFunctions, loop_at, object_share};
use crate::objects::object_placement::ObjectIndex;

/// How many parents up an object asks at most: a child of a child asks on up,
/// capped as the variant children are created (`create_variant_children`'s
/// depth, four levels, with room to spare).
const DEEPEST_PARENT: u8 = 8;

/// How many ticks before or after a moment a function's turn is looked for:
/// two minutes of Halo 2 and later.
const LOOKED_THROUGH: u32 = 2 * 60 * MCC_TICK_RATE as u32;

/// How many ticks are looked through at once.
const STRIDE: u32 = 64;

/// The most turns of one function that are kept.
const MOST_TURNS: usize = 16_384;

const TICK_LENGTH: f32 = 1.0 / MCC_TICK_RATE;
const TICKS_A_SECOND: u32 = MCC_TICK_RATE as u32;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// One object's functions. See the [module](self).
#[derive(Debug, Clone)]
pub struct ObjectFunctionState {
    functions: Option<Arc<ObjectFunctions>>,
    inputs: FunctionInputs,
    object: ObjectIndex,
    parent: Option<Parent>,
    /// How many parents there are above it.
    depth: u8,
    driver: Driver,
    /// When it was made; 0 for all that stands as the world opens.
    created: f64,
    /// Halo CE: what its additive functions came to before its inputs last
    /// changed.
    ticked: Ticked,
    memory: Arc<Memory>,
}

#[derive(Debug, Clone)]
enum Parent {
    /// The object whose model variant made this one.
    Variant(Arc<ObjectFunctionState>),
    /// Who holds this weapon, asked for these alone.
    Holder(Arc<ObjectFunctionState>, Arc<[FunctionName]>),
}

/// What moves an object's functions past the clock.
#[derive(Debug, Clone, Default)]
pub enum FunctionDriver {
    /// Nothing: its inputs hold.
    #[default]
    Clock,
    /// A machine of type `gear`.
    Gear(TurningGear),
    /// Equipment no one holds, counting from its creation.
    Equipment(Arc<EquipmentDefinition>),
}

/// How a gear's position runs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TurningGear {
    /// Its position at the time `since`.
    pub start: f32,
    pub since: f64,
    /// [`GearRates::velocity`](crate::devices::devices::GearRates::velocity).
    pub velocity: f32,
    /// [`GearRates::wrap`](crate::devices::devices::GearRates::wrap).
    pub wrap: f32,
}

impl TurningGear {
    /// Its position at `time`. It stands before `since`.
    pub fn position_at(&self, time: f64) -> f32 {
        if self.velocity == 0.0 || self.wrap <= 0.0 {
            return self.start;
        }
        let run = f64::from(self.start) + f64::from(self.velocity) * (time - self.since).max(0.0);
        let position = run.rem_euclid(f64::from(self.wrap)) as f32;
        // Rounded up to the wrap itself, it has begun again.
        if position >= self.wrap { 0.0 } else { position }
    }
}

#[derive(Debug, Clone)]
enum Driver {
    Clock,
    Gear(TurningGear),
    Equipment(Arc<LooseEquipment>),
}

/// A stretch of time a function was on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OnSpan {
    pub begins: f64,
    /// `None` while it still is.
    pub ends: Option<f64>,
}

/// What a state has worked out so far. All of it follows from the state, so
/// its copies share it.
#[derive(Debug, Default)]
struct Memory {
    followed: Mutex<Vec<(FunctionName, Followed)>>,
    /// Halo CE's outputs at the time last asked: a frame's draws ask again.
    outputs: Mutex<Option<(u64, [FunctionValue; 4])>>,
    /// Halo CE's outputs after each whole second of ticks since `ticked`.
    seconds: Mutex<Vec<[FunctionValue; 4]>>,
}

/// Halo CE's outputs after some of the object's ticks.
#[derive(Debug, Clone, Copy, Default)]
struct Ticked {
    ticks: u32,
    outputs: [FunctionValue; 4],
}

/// When one function turned on and off, over the ticks it was looked at in.
#[derive(Debug, Clone)]
struct Followed {
    from: u32,
    to: u32,
    /// Whether it was on at `from`.
    on: bool,
    /// The ticks after `from` at which it turned, in order.
    turns: Vec<u32>,
    /// The object was another state before `from`; there is no looking
    /// further back.
    closed: bool,
}

impl Followed {
    fn at(tick: u32, on: bool) -> Self {
        Self { from: tick, to: tick, on, turns: Vec::new(), closed: false }
    }

    /// How many of its turns came by `tick`.
    fn turns_by(&self, tick: u32) -> usize {
        self.turns.partition_point(|turn| *turn <= tick)
    }

    fn on_at(&self, tick: u32) -> bool {
        self.on ^ (self.turns_by(tick) % 2 == 1)
    }

    /// Look at the ticks up to `to`. `switches`: it can turn by itself.
    fn onward(&mut self, to: u32, switches: bool, is_on: &dyn Fn(u32) -> bool) {
        if to <= self.to {
            return;
        }
        let mut on = self.on_at(self.to);
        if switches {
            for tick in self.to + 1..=to {
                if is_on(tick) != on {
                    self.turns.push(tick);
                    on = !on;
                }
            }
        } else if is_on(to) != on {
            // What turned it was the state before this one ending.
            self.turns.push(self.to + 1);
        }
        self.to = to;
        if self.turns.len() > MOST_TURNS {
            // An even count of them, so it is as on at the new start.
            let dropped = MOST_TURNS / 4;
            self.from = self.turns[dropped - 1];
            self.turns.drain(..dropped);
        }
    }

    /// Look at the ticks back to `from`.
    fn back(&mut self, from: u32, switches: bool, is_on: &dyn Fn(u32) -> bool) {
        if from >= self.from {
            return;
        }
        if switches {
            let mut earlier = Vec::new();
            for tick in (from..self.from).rev() {
                if is_on(tick) != self.on {
                    earlier.push(tick + 1);
                    self.on = !self.on;
                }
            }
            earlier.reverse();
            self.turns.splice(..0, earlier);
        }
        self.from = from;
    }

    /// The last stretch it was on by `tick`, looking back through at most
    /// [`LOOKED_THROUGH`] ticks: the ticks it came on and went off at. On all
    /// that while, it has been since the first tick.
    fn last_on(&mut self, tick: u32, switches: bool, is_on: &dyn Fn(u32) -> bool) -> Option<(u32, Option<u32>)> {
        let on = self.on_at(tick);
        let wanted = if on { 1 } else { 2 };
        while self.turns_by(tick) < wanted && !self.closed && self.from > 0 && tick - self.from < LOOKED_THROUGH {
            self.back(self.from.saturating_sub(STRIDE), switches, is_on);
        }
        let turns = &self.turns[..self.turns_by(tick)];
        if on {
            return Some((turns.last().copied().unwrap_or(0), None));
        }
        let (ended, before) = turns.split_last()?;
        Some((before.last().copied().unwrap_or(0), Some(*ended)))
    }
}

impl ObjectFunctionState {
    /// The object `object`, standing since the world opened. No `functions`
    /// for a definition without the block.
    pub fn new(functions: Option<Arc<ObjectFunctions>>, inputs: FunctionInputs, object: ObjectIndex) -> Self {
        Self {
            functions,
            inputs,
            object,
            parent: None,
            depth: 0,
            driver: Driver::Clock,
            created: 0.0,
            ticked: Ticked::default(),
            memory: Arc::default(),
        }
    }

    /// The same, made at `time` as the world plays: its equipment and its
    /// additive functions count from there, and nothing of it was on before.
    pub fn created_at(mut self, time: f64) -> Self {
        self.created = time;
        self.memory = Arc::default();
        self
    }

    /// Made by `parent`'s model variant: it asks `parent` for what it does
    /// not answer. Also what `parent` is from `time` on.
    pub fn child_of(&self, parent: Arc<Self>, time: f64) -> Self {
        self.until(time).under(parent.depth, Parent::Variant(parent))
    }

    /// A weapon that `holder` holds from `time` on. It asks for `exports`
    /// alone, before its own type
    /// ([`SoundRules::held_weapon_exports`](crate::sound::sound_rules::SoundRules)).
    pub fn held_by(&self, holder: Arc<Self>, exports: &[&str], time: f64) -> Self {
        let exports = exports.iter().map(|name| FunctionName::of(name)).collect();
        self.until(time).under(holder.depth, Parent::Holder(holder, exports))
    }

    /// Under `parent`, itself `depth` deep; under nobody where that is too
    /// deep.
    fn under(mut self, depth: u8, parent: Parent) -> Self {
        let near = depth < DEEPEST_PARENT;
        self.depth = if near { depth + 1 } else { 0 };
        self.parent = near.then_some(parent);
        self
    }

    /// The same object with `inputs` from `time` on. What its functions came
    /// to by then stays: an additive one's sum, and since when one that
    /// [`Self::last_on`] was asked about has been on. A name asked about for
    /// the first time after that reads as if the inputs had always been these.
    pub fn with_inputs(&self, inputs: FunctionInputs, time: f64) -> Self {
        let mut next = self.until(time);
        // Where cached functions run to follows from the inputs.
        if let Driver::Equipment(loose) = &self.driver {
            next.driver = next.driven(FunctionDriver::Equipment(Arc::clone(&loose.definition)), &inputs);
        }
        next.inputs = inputs;
        next
    }

    /// The same object with `driver` from `time` on.
    pub fn with_driver(&self, driver: FunctionDriver, time: f64) -> Self {
        let mut next = self.until(time);
        next.driver = next.driven(driver, &next.inputs);
        next
    }

    fn driven(&self, driver: FunctionDriver, inputs: &FunctionInputs) -> Driver {
        match (driver, self.functions.as_deref()) {
            (FunctionDriver::Gear(gear), _) => Driver::Gear(gear),
            (FunctionDriver::Equipment(definition), Some(ObjectFunctions::Named(functions))) => {
                Driver::Equipment(Arc::new(LooseEquipment::new(definition, functions, inputs, self.object)))
            }
            (FunctionDriver::Clock | FunctionDriver::Equipment(_), _) => Driver::Clock,
        }
    }

    /// The state to change from `time` on, with what is remembered up to there.
    fn until(&self, time: f64) -> Self {
        let mut next = self.clone();
        if let Some(ObjectFunctions::Ce(functions)) = self.functions.as_deref()
            && functions.adds_up()
            && time > self.created
        {
            next.ticked = Ticked { ticks: self.halo1_ticks(time), outputs: self.halo1_outputs(functions, time) };
        }
        // The tick at `time` is already the next state's.
        let last = self.tick_at(time).filter(|_| time > self.created).and_then(|tick| tick.checked_sub(1));
        let followed = last.map_or_else(Vec::new, |tick| {
            let names: Vec<FunctionName> = lock(&self.memory.followed).iter().map(|(name, _)| *name).collect();
            names.into_iter().map(|name| (name, self.followed_until(name, tick))).collect()
        });
        next.memory = Arc::new(Memory { followed: Mutex::new(followed), ..Memory::default() });
        next
    }

    /// `name`'s last stretch by `tick` and what of it is still to come, for
    /// the state after this one.
    fn followed_until(&self, name: FunctionName, tick: u32) -> Followed {
        let on = self.is_on_at(name, tick);
        let begun = self.last_on_at(name, tick);
        let mut turns = Vec::new();
        let mut from = tick;
        if let Some((begins, ends)) = begun {
            // On from tick 0 is on from the start: no turn there.
            from = begins.saturating_sub(1);
            turns.extend((begins > 0).then_some(begins).into_iter().chain(ends));
        }
        let starts_on = on ^ (turns.len() % 2 == 1);
        Followed { from, to: tick, on: starts_on, turns, closed: true }
    }

    pub fn inputs(&self) -> &FunctionInputs {
        &self.inputs
    }

    pub fn functions(&self) -> Option<&Arc<ObjectFunctions>> {
        self.functions.as_ref()
    }

    /// `object_get_function_value` of `name` at `time`.
    pub fn value_at(&self, name: FunctionName, time: f64) -> FunctionValue {
        match self.functions.as_deref() {
            Some(ObjectFunctions::Named(functions)) => self.named_value(functions, name, time),
            Some(ObjectFunctions::Ce(functions)) => match name.halo1_output() {
                Some(slot) => self.halo1_outputs(functions, time)[slot],
                None => name.constant().unwrap_or_else(|| FunctionValue::exported(self.halo1_input(functions, name))),
            },
            None => name.constant().unwrap_or_else(|| match (&self.parent, self.counted(None, name, time)) {
                (_, Some(value)) => value,
                (Some(Parent::Variant(parent)), None) => parent.value_at(name, time),
                (Some(Parent::Holder(..)) | None, None) => FunctionValue::exported(self.inputs.get(name).unwrap_or(0.0)),
            }),
        }
    }

    /// What a sound reads for `name`: no number while the function is off,
    /// so that it does not play. A jeep's `fake_audio_speed` it reads as the
    /// tick before left it.
    pub fn sound_value(&self, name: FunctionName, time: f64) -> f32 {
        if name == FunctionName::FAKE_AUDIO_SPEED
            && let Some(before) = self.inputs.audio_speed_before
        {
            return before;
        }
        let FunctionValue { value, on } = self.value_at(name, time);
        if on { value } else { f32::NAN }
    }

    /// Last span in which it was on, ending no later than `time`: what an
    /// attachment's effect runs by. `attachments_update` asks its scale each
    /// tick, and makes a new effect on the one it comes on (Ares
    /// `objects.cpp:10586`; Reach Sapien `0x1405C5A20`, Halo 4 Sapien
    /// `0x140652E00`). Looks back two minutes; one on all that while has been
    /// on from the start.
    pub fn last_on(&self, name: FunctionName, time: f64) -> Option<OnSpan> {
        let (begins, ends) = self.last_on_at(name, self.tick_at(time)?)?;
        Some(OnSpan { begins: self.time_of(begins), ends: ends.map(|tick| self.time_of(tick)) })
    }

    fn last_on_at(&self, name: FunctionName, tick: u32) -> Option<(u32, Option<u32>)> {
        let switches = self.switches(name);
        let is_on = |tick| self.is_on_at(name, tick);
        let mut all = lock(&self.memory.followed);
        follow(&mut all, name, tick, switches, &is_on).last_on(tick, switches, &is_on)
    }

    /// First time after `time` at which it turns on or off; `None` for a
    /// still one, and for one that does not turn for two minutes.
    pub fn next_change(&self, name: FunctionName, time: f64) -> Option<f64> {
        if !self.switches(name) {
            return None;
        }
        let tick = self.tick_at(time).unwrap_or(0);
        let is_on = |tick| self.is_on_at(name, tick);
        let mut all = lock(&self.memory.followed);
        let followed = follow(&mut all, name, tick, true, &is_on);
        loop {
            if let Some(turn) = followed.turns.get(followed.turns_by(tick)) {
                return Some(self.time_of(*turn));
            }
            if followed.to - tick >= LOOKED_THROUGH {
                return None;
            }
            followed.onward(followed.to + STRIDE, true, &is_on);
        }
    }

    /// Whether `name`'s value moves as the world plays.
    pub fn moves(&self, name: FunctionName) -> bool {
        self.ask_moves(name, |functions, outside| functions.moves(name, &self.inputs, outside))
    }

    /// Whether `name` turns on or off by itself.
    fn switches(&self, name: FunctionName) -> bool {
        self.ask_moves(name, |functions, outside| functions.switches(name, &self.inputs, outside))
    }

    fn ask_moves(&self, name: FunctionName, named: impl FnOnce(&NamedObjectFunctions, &dyn Fn(FunctionName) -> bool) -> bool) -> bool {
        match self.functions.as_deref() {
            Some(ObjectFunctions::Named(functions)) => named(functions, &|asked| self.moved(Some(functions), asked)),
            Some(ObjectFunctions::Ce(functions)) => functions.moves(&[name], &self.inputs),
            None => name.constant().is_none() && self.moved(None, name),
        }
    }

    /// Whether something past the clock moves `name`.
    fn moved(&self, functions: Option<&NamedObjectFunctions>, name: FunctionName) -> bool {
        let driven = match &self.driver {
            Driver::Clock => false,
            Driver::Gear(gear) => gear.velocity != 0.0 && matches!(name, FunctionName::POSITION | FunctionName::LOOP),
            Driver::Equipment(loose) => functions.is_some_and(|functions| {
                loose.runs(name) || (self.inputs.get(name).is_none() && functions.type_exports(name) && loose.counts(name))
            }),
        };
        driven
            || match &self.parent {
                None => false,
                Some(Parent::Variant(parent)) => functions.is_none_or(|functions| !functions.answers(name)) && parent.moves(name),
                Some(Parent::Holder(holder, exports)) => self.inputs.get(name).is_none() && exports.contains(&name) && holder.moves(name),
            }
    }

    /// What drives the object, or holds it, answers for `name` in place of its
    /// inputs.
    fn counted(&self, functions: Option<&NamedObjectFunctions>, name: FunctionName, time: f64) -> Option<FunctionValue> {
        if let Driver::Gear(gear) = &self.driver {
            match name {
                FunctionName::POSITION => return Some(FunctionValue::exported(gear.position_at(time))),
                FunctionName::LOOP => return Some(FunctionValue::exported(loop_at(gear.position_at(time)))),
                _ => {}
            }
        }
        if self.inputs.get(name).is_some() {
            return None;
        }
        if let Some(Parent::Holder(holder, exports)) = &self.parent
            && exports.contains(&name)
        {
            return Some(holder.value_at(name, time));
        }
        match &self.driver {
            Driver::Equipment(loose) if functions.is_some_and(|functions| functions.type_exports(name)) => {
                loose.value(name, self.updates(time)).map(FunctionValue::exported)
            }
            Driver::Clock | Driver::Gear(_) | Driver::Equipment(_) => None,
        }
    }

    fn named_value(&self, functions: &NamedObjectFunctions, name: FunctionName, time: f64) -> FunctionValue {
        let counted = |name: FunctionName| self.counted(Some(functions), name, time);
        let ask = |name: FunctionName| match &self.parent {
            Some(Parent::Variant(parent)) => parent.value_at(name, time),
            Some(Parent::Holder(..)) | None => FunctionValue::OFF,
        };
        let parent: Option<&dyn Fn(FunctionName) -> FunctionValue> = match &self.parent {
            Some(Parent::Variant(_)) => Some(&ask),
            Some(Parent::Holder(..)) | None => None,
        };
        let run = match &self.driver {
            Driver::Equipment(loose) => Some(loose.after(self.updates(time))),
            Driver::Clock | Driver::Gear(_) => None,
        };
        let moment = Moment {
            inputs: &self.inputs,
            counted: &counted,
            traveling: run.as_deref().map(|run| run.traveled.as_slice()).unwrap_or_default(),
            time: f64::from(STILL_TIME) + time,
            offset: object_share(self.object),
            parent,
        };
        functions.value(name, &moment)
    }

    /// How many updates the object has had by `time`, from Halo 2 on.
    fn updates(&self, time: f64) -> u32 {
        whole_ticks((time - self.created) * f64::from(MCC_TICK_RATE))
    }

    // ---- ticks a function is followed by

    fn is_halo1(&self) -> bool {
        matches!(self.functions.as_deref(), Some(ObjectFunctions::Ce(_)))
    }

    fn tick_rate(&self) -> f64 {
        f64::from(if self.is_halo1() { HALO1_TICK_RATE } else { MCC_TICK_RATE })
    }

    /// When its first tick was: what stands as the world opens has run
    /// [`STILL_TIME`], but in Halo CE.
    fn first_tick(&self) -> f64 {
        if self.created > 0.0 || self.is_halo1() { self.created } else { self.created - f64::from(STILL_TIME) }
    }

    /// The tick last begun by `time`; none before its first.
    fn tick_at(&self, time: f64) -> Option<u32> {
        let run = (time - self.first_tick()) * self.tick_rate();
        (run > -1e-6).then(|| whole_ticks(run))
    }

    fn time_of(&self, tick: u32) -> f64 {
        self.first_tick() + f64::from(tick) / self.tick_rate()
    }

    fn is_on_at(&self, name: FunctionName, tick: u32) -> bool {
        self.value_at(name, self.time_of(tick)).on
    }

    // ---- Halo CE

    /// What the object's type exports as `name`.
    fn halo1_input(&self, functions: &CeObjectFunctions, name: FunctionName) -> f32 {
        let slot = functions.inputs.iter().position(|source| source.name() == Some(name));
        slot.map_or_else(|| self.inputs.get(name).unwrap_or(0.0), |slot| functions.input_values(&self.inputs)[slot])
    }

    fn halo1_outputs(&self, functions: &CeObjectFunctions, time: f64) -> [FunctionValue; 4] {
        let mut last = lock(&self.memory.outputs);
        if let Some((at, outputs)) = *last
            && at == time.to_bits()
        {
            return outputs;
        }
        let inputs = functions.input_values(&self.inputs);
        let sums = if functions.adds_up() { self.halo1_sums(functions, &inputs, time) } else { [0.0; 4] };
        let outputs = functions.outputs(&inputs, CeObjectFunctions::clock(self.object.0, time), &sums);
        *last = Some((time.to_bits(), outputs));
        outputs
    }

    /// How many ticks have run by `time`, the one it was made in counted.
    fn halo1_ticks(&self, time: f64) -> u32 {
        whole_ticks((time - self.created) * f64::from(HALO1_TICK_RATE)).saturating_add(1)
    }

    /// What the additive functions have come to by `time`.
    fn halo1_sums(&self, functions: &CeObjectFunctions, inputs: &[f32; 4], time: f64) -> [f32; 4] {
        const SECOND: u32 = HALO1_TICK_RATE as u32;
        let before = self.ticked.outputs;
        let more = self.halo1_ticks(time).saturating_sub(self.ticked.ticks);
        if let Some(steps) = functions.steps(inputs) {
            return std::array::from_fn(|slot| {
                let sum = f64::from(before[slot].value) + f64::from(steps[slot]) * f64::from(more);
                (sum % 1.0) as f32
            });
        }
        let ticks = |outputs: &mut [FunctionValue; 4], from: u32, to: u32| {
            for tick in from..to {
                let at = self.created + f64::from(self.ticked.ticks + tick) / f64::from(HALO1_TICK_RATE);
                functions.tick(inputs, CeObjectFunctions::clock(self.object.0, at), outputs);
            }
        };
        let mut seconds = lock(&self.memory.seconds);
        let whole = more / SECOND;
        for second in seconds.len() as u32..whole {
            let mut outputs = seconds.last().copied().unwrap_or(before);
            ticks(&mut outputs, second * SECOND, (second + 1) * SECOND);
            seconds.push(outputs);
        }
        let mut outputs = whole.checked_sub(1).and_then(|last| seconds.get(last as usize)).copied().unwrap_or(before);
        ticks(&mut outputs, whole * SECOND, more);
        outputs.map(|output| output.value)
    }
}

/// `name`'s entry of `all`, looked at up to `tick`.
fn follow<'a>(
    all: &'a mut Vec<(FunctionName, Followed)>,
    name: FunctionName,
    tick: u32,
    switches: bool,
    is_on: &dyn Fn(u32) -> bool,
) -> &'a mut Followed {
    let at = all.iter().position(|(held, _)| *held == name).unwrap_or_else(|| {
        all.push((name, Followed::at(tick, is_on(tick))));
        all.len() - 1
    });
    let followed = &mut all[at].1;
    let before = tick < followed.from && (followed.closed || followed.from - tick > LOOKED_THROUGH);
    let far_on = switches && tick > followed.to.saturating_add(LOOKED_THROUGH);
    if before || far_on {
        *followed = Followed::at(tick, is_on(tick));
    }
    followed.back(tick, switches, is_on);
    followed.onward(tick, switches, is_on);
    followed
}

/// Whole ticks in `ticks`, none below 0. A time that was made from a count of
/// ticks can come back a hair short of it.
fn whole_ticks(ticks: f64) -> u32 {
    (ticks + 1e-6) as u32
}

/// What a mine last used `used_for` seconds ago exports as `death`: how far
/// it is into its last five seconds (Ares `items/equipment.cpp:486`, Reach
/// Sapien 0x141146A40, H4 Sapien 0x1412BF760, H2A Sapien 0x1412BE530).
pub(super) fn mine_death(timeout: f32, used_for: f32) -> f32 {
    (1.0 - (timeout - used_for).max(0.0) / 5.0).clamp(0.0, 1.0)
}

fn round_ticks(seconds: f32) -> u32 {
    (seconds * MCC_TICK_RATE + 0.5) as u32
}

/// One loose piece of equipment as it counts.
#[derive(Debug)]
struct LooseEquipment {
    definition: Arc<EquipmentDefinition>,
    /// Reach's rules of an ability, not Halo 4's.
    in_reach: bool,
    travels: Vec<Travel>,
    /// After each whole second.
    seconds: Mutex<Vec<EquipmentRun>>,
    last: Mutex<Option<(u32, Arc<EquipmentRun>)>>,
}

/// Loose equipment after some updates.
#[derive(Debug, Clone, PartialEq)]
struct EquipmentRun {
    charge: Charge,
    /// Where each of its [`Travel`]s is.
    traveled: Vec<(FunctionName, f32)>,
}

/// An ability's energy.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Charge {
    active: bool,
    energy: f32,
    /// Updates the energy still waits after a deactivation before it moves.
    recovery: u32,
}

/// A function that runs after its target at a constant velocity.
#[derive(Debug, Clone, Copy)]
struct Travel {
    name: FunctionName,
    /// Seconds up and down.
    seconds: [f32; 2],
    alive: f32,
    depleted: f32,
}

impl Travel {
    /// One update from `current`. H2AMP Sapien 0x14120EF90: one rounded
    /// addition per simulation update; a step times the tick count gives
    /// different bits.
    fn step(&self, current: f32, depleted: bool) -> f32 {
        let target = if depleted { self.depleted } else { self.alive };
        if current == target {
            return current;
        }
        let falls = target < current;
        let seconds = self.seconds[usize::from(falls)];
        if seconds == 0.0 {
            return target;
        }
        let step = 1.0 / (seconds * MCC_TICK_RATE);
        if falls { (current - step).max(target) } else { (current + step).min(target) }
    }
}

impl LooseEquipment {
    fn new(definition: Arc<EquipmentDefinition>, functions: &NamedObjectFunctions, inputs: &FunctionInputs, object: ObjectIndex) -> Self {
        let mut travels: Vec<Travel> = Vec::new();
        for function in &functions.functions {
            let name = function.export;
            // A cache whose target moves with anything else than the
            // vitality keeps the ordinary evaluation.
            let vitality = |source: &FunctionName| source.constant().is_some() || definition.damage.value(*source, true).is_some();
            let steady = [function.import, function.range, function.scale_by, function.turn_off_with].iter().all(vitality);
            if name.constant().is_some()
                || functions.type_exports(name)
                || travels.iter().any(|travel| travel.name == name)
                || function.is_periodic()
                || !steady
                || !functions.function_named(name).is_some_and(|first| std::ptr::eq(first, function))
            {
                continue;
            }
            let Some(seconds) = definition.travel.iter().find(|(export, _)| *export == name).and_then(|(_, seconds)| *seconds) else {
                continue;
            };
            let target = |alive: bool| {
                let counted = |name: FunctionName| {
                    let own = inputs.get(name).is_none() && functions.type_exports(name);
                    definition.damage.value(name, alive).filter(|_| own).map(FunctionValue::exported)
                };
                let offset = object_share(object);
                let moment = Moment { inputs, counted: &counted, traveling: &[], time: 0.0, offset, parent: None };
                functions.value(name, &moment).value
            };
            travels.push(Travel { name, seconds, alive: target(true), depleted: target(false) });
        }
        let game = functions.exports.as_ref().map(|exports| exports.game);
        let in_reach = matches!(game, Some(GameId::HaloReach | GameId::CampaignEvolved));
        Self { definition, in_reach, travels, seconds: Mutex::default(), last: Mutex::default() }
    }

    /// From Reach on: the ability whose energy it exports.
    fn ability(&self) -> Option<LooseAbility<'_>> {
        self.definition.ability.as_ref().map(|of| LooseAbility { of, in_reach: self.in_reach })
    }

    fn created(&self) -> EquipmentRun {
        let charge = self.ability().map(LooseAbility::created).unwrap_or_default();
        EquipmentRun { charge, traveled: self.travels.iter().map(|travel| (travel.name, 0.0)).collect() }
    }

    /// The update `tick` updates after its creation. The one that depletes the
    /// body has already run the caches while it lived (H2AMP Sapien
    /// 0x1411DBB60, H4 tag_test 0x140E54200).
    fn update(&self, run: &mut EquipmentRun, tick: u32) {
        if let Some(ability) = self.ability() {
            ability.update(&mut run.charge, tick);
        }
        let depleted = self.definition.depletion_update.is_some_and(|death| tick >= death);
        for (travel, (_, value)) in self.travels.iter().zip(&mut run.traveled) {
            *value = travel.step(*value, depleted);
        }
    }

    /// What `updates` updates after its creation leave.
    fn after(&self, updates: u32) -> Arc<EquipmentRun> {
        let mut last = lock(&self.last);
        let near = last.take().filter(|(at, _)| (*at..=at.saturating_add(TICKS_A_SECOND)).contains(&updates));
        let (from, mut run) = near.unwrap_or_else(|| {
            let (from, run) = self.after_seconds(updates / TICKS_A_SECOND);
            (from, Arc::new(run))
        });
        if from < updates {
            let run = Arc::make_mut(&mut run);
            (from..updates).for_each(|tick| self.update(run, tick));
        }
        *last = Some((updates, Arc::clone(&run)));
        run
    }

    fn after_seconds(&self, wanted: u32) -> (u32, EquipmentRun) {
        let mut seconds = lock(&self.seconds);
        let quiet_after = self.ability().map_or(0, LooseAbility::quiet_after).max(self.definition.depletion_update.unwrap_or(0));
        while (seconds.len() as u32) < wanted {
            let from = seconds.len() as u32 * TICKS_A_SECOND;
            // A second that left all as it was, past everything that
            // ends, is followed by others like it.
            if let [.., before, after] = seconds.as_slice()
                && before == after
                && from > quiet_after.saturating_add(TICKS_A_SECOND)
            {
                break;
            }
            let mut run = seconds.last().cloned().unwrap_or_else(|| self.created());
            (from..from + TICKS_A_SECOND).for_each(|tick| self.update(&mut run, tick));
            seconds.push(run);
        }
        let run = match (wanted as usize).min(seconds.len()).checked_sub(1) {
            Some(at) => seconds[at].clone(),
            None => self.created(),
        };
        (wanted * TICKS_A_SECOND, run)
    }

    fn runs(&self, name: FunctionName) -> bool {
        self.travels.iter().any(|travel| travel.name == name)
    }

    /// Whether [`Self::value`] of `name` can change.
    fn counts(&self, name: FunctionName) -> bool {
        match name {
            FunctionName::AGE => true,
            FunctionName::DEATH => self.definition.mine.is_some(),
            FunctionName::IS_ON | FunctionName::ENERGY | FunctionName::ENERGY_BURNED => self.definition.ability.is_some(),
            _ => self.definition.depletion_update.is_some() && self.definition.damage.value(name, false).is_some(),
        }
    }

    /// What it exports as `name` after `updates` updates, where that is not
    /// what its type exports at rest.
    fn value(&self, name: FunctionName, updates: u32) -> Option<f32> {
        let charge = || self.ability().map(|ability| ability.exports(self.after(updates).charge, updates));
        match name {
            FunctionName::AGE => Some((updates as f32 * TICK_LENGTH / 5.0).min(1.0)),
            FunctionName::DEATH => self.definition.mine.map(|mine| {
                // A mine never used holds a last use time of NONE, which is -1.
                let ticks = updates as f32 + if mine.used_at_creation { 0.0 } else { 1.0 };
                mine_death(mine.timeout, ticks * TICK_LENGTH)
            }),
            FunctionName::IS_ON => charge().map(|charge| charge.on),
            FunctionName::ENERGY => charge().map(|charge| charge.energy),
            FunctionName::ENERGY_BURNED => charge().map(|charge| charge.burned),
            _ => {
                let depleted = self.definition.depletion_update.is_some_and(|death| updates >= death);
                self.definition.damage.value(name, false).filter(|_| depleted)
            }
        }
    }
}

/// The energy of an ability nobody owns, update by update.
#[derive(Clone, Copy)]
struct LooseAbility<'a> {
    of: &'a EquipmentAbility,
    /// Reach's rules, not Halo 4's.
    in_reach: bool,
}

impl LooseAbility<'_> {
    fn created(self) -> Charge {
        let active = self.starts();
        let energy = if active { (self.of.energy + self.of.activation_cost).clamp(0.0, 1.0) } else { self.of.energy };
        Charge { active, energy, recovery: 0 }
    }

    /// The last update at which something of it ends.
    fn quiet_after(self) -> u32 {
        round_ticks(self.of.warmup).max(self.last_tick().unwrap_or(0))
    }

    /// Whether creation activates it. H4 tag_test 0x140F18410, Reach Sapien
    /// 0x14112B0E0 and 0x14112AAB0: the signed cost is added, and a positive
    /// (grant) cost also permits activation below minimum energy. NONE owner
    /// passes the owner restrictions, but a named animation needs one.
    fn starts(self) -> bool {
        self.of.activates_itself
            && self.of.charges != 0
            && !self.of.needs_owner_animation
            && (self.of.energy >= self.of.minimum_energy || self.of.activation_cost > 0.0)
    }

    /// The tick an activation at creation runs out on, or none for one that
    /// lasts until something ends it.
    fn last_tick(self) -> Option<u32> {
        if self.of.duration < 0.0 {
            None
        } else if self.of.duration <= 0.001 {
            Some(0)
        } else {
            Some(round_ticks(self.of.duration).max(1))
        }
    }

    /// The equipment's energy update `tick` updates after its creation (Reach
    /// Sapien 0x14112D360, H4 Sapien 0x141270AF0).
    fn update(self, charge: &mut Charge, tick: u32) {
        let runs_out = charge.active && self.last_tick().is_some_and(|last| tick >= last);
        if runs_out {
            self.deactivate(charge, tick);
        }
        if charge.active {
            if tick >= round_ticks(self.of.warmup) {
                charge.energy += self.of.energy_rate * TICK_LENGTH;
            }
        } else if !runs_out || !self.in_reach {
            // Reach's update leaves the energy alone on the tick it runs
            // out; Halo 4's already counts that tick as idle.
            if charge.recovery > 0 {
                charge.recovery -= 1;
            } else {
                charge.energy += self.of.idle_energy_rate / MCC_TICK_RATE;
            }
        }
        charge.energy = charge.energy.clamp(0.0, 1.0);
        if charge.active && charge.energy <= 0.0 {
            self.deactivate(charge, tick);
        }
    }

    /// Reach Sapien 0x14112B780, H4 Sapien 0x14126DCB0: one ended while it
    /// still warms up pays no cost and recovers at once, unless Halo 4's
    /// flag charges it.
    fn deactivate(self, charge: &mut Charge, tick: u32) {
        let warmup = round_ticks(self.of.warmup);
        let warmed = if self.in_reach { tick >= warmup } else { tick > warmup };
        charge.active = false;
        if warmed || self.of.warmup_end_costs {
            charge.recovery = round_ticks(self.of.recovery);
            charge.energy = (charge.energy + self.of.deactivation_cost).clamp(0.0, 1.0);
        }
    }

    /// `equipment_compute_function_value` (Reach Sapien 0x14112B2A0, H4 Sapien
    /// 0x141273670, H2A Sapien 0x1412529D0). `energy_burned` is Reach's
    /// seconds active past the warmup times its `active energy rate`; Halo 4's
    /// and H2A's case runs on into the next (H4 Sapien 0x14127383E, H2A
    /// 0x141252B9E) and answers with `jetpack_height`, which loose equipment
    /// has none of.
    fn exports(self, charge: Charge, updates: u32) -> EquipmentCharge {
        let lasts = charge.active && self.last_tick().is_none_or(|last| updates < last);
        let burned = if charge.active && self.in_reach {
            updates.saturating_sub(round_ticks(self.of.warmup)) as f32 * TICK_LENGTH * self.of.energy_rate.abs()
        } else {
            0.0
        };
        EquipmentCharge { on: f32::from(u8::from(lasts)), energy: charge.energy.clamp(0.0, 1.0), burned: burned.clamp(0.0, 1.0) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::items::equipment::EquipmentMine;
    use crate::objects::object_functions::halo3::{DamageExports, blink_test_function, halo3_test_functions};
    use blam_tags::{StringIdData, TagFieldData, TagFile};

    fn name(name: &str) -> FunctionName {
        FunctionName::of(name)
    }

    fn object(functions: ObjectFunctions, index: u32) -> ObjectFunctionState {
        ObjectFunctionState::new(Some(Arc::new(functions)), FunctionInputs::default(), ObjectIndex(index))
    }

    /// `blink` runs up from 0 to 1 over every second of the clock and is on
    /// for its later half, `steady` is 0.5.
    fn blinking() -> ObjectFunctionState {
        let mut functions = halo3_test_functions(*b"vehi", 0, &[("one", "blink", 1.0), ("one", "steady", 0.5)]);
        blink_test_function(&mut functions, 0);
        object(functions, 0)
    }

    fn own() -> ObjectFunctionState {
        object(halo3_test_functions(*b"vehi", 0, &[("one", "own", 0.25)]), 1)
    }

    #[test]
    fn a_variant_child_asks_its_parent_and_a_placed_object_nobody() {
        let parent = Arc::new(blinking());
        let child = own().child_of(Arc::clone(&parent), 0.0);
        for (time, on) in [(0.0, false), (0.25, false), (0.75, true), (1.25, false), (0.25, false)] {
            assert_eq!(parent.value_at(name("blink"), time).on, on, "{time}");
            assert_eq!(child.value_at(name("blink"), time), parent.value_at(name("blink"), time), "{time}");
            assert_eq!(own().value_at(name("blink"), time), FunctionValue::OFF, "{time}");
        }
        assert_eq!(child.value_at(name("own"), 7.0).value, 0.25);
        assert_eq!(child.value_at(FunctionName::ZERO, 7.0), FunctionValue::OFF, "never the parent's");
        let moves = |state: &ObjectFunctionState, asked: &str| state.moves(name(asked));
        assert_eq!(["blink", "steady", "own"].map(|asked| moves(&child, asked)), [true, false, false]);
        assert_eq!(["blink", "own"].map(|asked| moves(&own(), asked)), [false, false]);
        // An object without functions asks on, too.
        let bare = ObjectFunctionState::new(None, FunctionInputs::default(), ObjectIndex(2)).child_of(child.into(), 0.0);
        assert_eq!(bare.value_at(name("steady"), 0.0).value, 0.5);
        assert!(bare.moves(name("blink")));
    }

    #[test]
    fn an_object_asks_at_most_eight_parents_up() {
        let mut deepest = Arc::new(blinking());
        for depth in 1..=9 {
            deepest = Arc::new(own().child_of(deepest, 0.0));
            let value = deepest.value_at(name("steady"), 0.0).value;
            assert_eq!(value, if depth <= 8 { 0.5 } else { 0.0 }, "{depth}");
        }
    }

    #[test]
    fn a_held_weapon_asks_its_holder_for_the_given_names_alone() {
        let mut inputs = FunctionInputs::default();
        inputs.set(name("active_camouflage"), Some(0.75));
        let unit = halo3_test_functions(*b"bipd", 0, &[("", "engine", 0.5)]);
        let unit = Arc::new(ObjectFunctionState::new(Some(Arc::new(unit)), inputs, ObjectIndex(0)));
        let weapon = object(halo3_test_functions(*b"weap", 0, &[("", "idle", 0.25)]), 1);
        let camouflage = |state: &ObjectFunctionState| state.value_at(name("active_camouflage"), 0.0).value;
        let held = weapon.held_by(Arc::clone(&unit), &["active_camouflage"], 0.0);
        assert_eq!((camouflage(&held), held.value_at(name("engine"), 0.0)), (0.75, FunctionValue::OFF));
        assert_eq!((camouflage(&weapon), camouflage(&weapon.held_by(unit, &[], 0.0))), (0.0, 0.0));
    }

    #[test]
    fn a_held_weapon_keeps_the_exported_magnitude_and_activity() {
        let mut unit = halo3_test_functions(*b"bipd", 0, &[("one", "authored_scale", 0.75)]);
        let ObjectFunctions::Named(functions) = &mut unit else { panic!("Halo 3 uses named functions") };
        let function = &mut functions.functions[0];
        function.turn_off_with = FunctionName::ZERO;
        function.flags.always_exports_value = true;
        let unit = Arc::new(object(unit, 0));
        let weapon = object(halo3_test_functions(*b"weap", 0, &[]), 1).held_by(unit, &["authored_scale"], 0.0);
        let scale = name("authored_scale");
        assert_eq!(weapon.value_at(scale, 0.0), FunctionValue { value: 0.75, on: false });
        assert!(weapon.sound_value(scale, 0.0).is_nan());
    }

    /// The stretch a function was last on, whatever order it is asked in.
    #[test]
    fn a_function_knows_when_it_last_came_on() {
        let blink = blinking();
        let near = |time: f64, begins: f64, ends: Option<f64>| {
            let span = blink.last_on(name("blink"), time).expect("it has been on");
            assert!((span.begins - begins).abs() < 0.05, "{span:?}, not from {begins}");
            assert_eq!(span.ends.is_some(), ends.is_some(), "{span:?}");
            assert!(span.ends.zip(ends).is_none_or(|(a, b)| (a - b).abs() < 0.05), "{span:?}, not to {ends:?}");
        };
        // The effects have run two seconds as the world's clock starts.
        assert_eq!(blink.last_on(name("blink"), -1.75), None, "not on yet");
        near(-1.25, -1.5, None);
        near(0.25, -0.5, Some(0.0));
        near(0.75, 0.5, None);
        near(600.75, 600.5, None);
        near(0.25, -0.5, Some(0.0));
        assert_eq!(blink.last_on(name("steady"), 5.0), Some(OnSpan { begins: -2.0, ends: None }));
        assert_eq!(blink.last_on(name("missing"), 5.0), None);
        assert_eq!(blink.last_on(name("steady"), -3.0), None, "before it was made");
        let later = blinking().created_at(5.0);
        assert_eq!(later.last_on(name("steady"), 6.0), Some(OnSpan { begins: 5.0, ends: None }));
    }

    #[test]
    fn a_still_function_never_changes() {
        let blink = blinking();
        for (time, next) in [(0.25, 0.5), (0.75, 1.0), (30.25, 30.5), (0.25, 0.5)] {
            let found = blink.next_change(name("blink"), time);
            assert!(found.is_some_and(|found| (found - next).abs() < 0.05), "after {time}: {found:?}");
        }
        assert_eq!(["steady", "missing", "one"].map(|still| blink.next_change(name(still), 0.0)), [None; 3]);
        // Looking ahead leaves what came before as it was.
        assert!(blink.last_on(name("blink"), 0.25).is_some_and(|span| span.ends.is_some_and(|ends| ends <= 0.25)));
    }

    #[test]
    fn an_input_that_changes_starts_and_ends_a_stretch() {
        let gate = name("a_gate_of_no_game");
        let set = |state: &ObjectFunctionState, value: Option<f32>, time: f64| {
            let mut inputs = state.inputs().clone();
            inputs.set(gate, value);
            state.with_inputs(inputs, time)
        };
        let shut = own();
        assert_eq!(shut.last_on(gate, 0.5), None);
        let open = set(&shut, Some(1.0), 1.0);
        let near = |span: Option<OnSpan>, begins: f64, ends: Option<f64>| {
            let span = span.expect("on by now");
            assert!((span.begins - begins).abs() < 0.02 && span.ends.is_some() == ends.is_some(), "{span:?}");
            assert!(span.ends.zip(ends).is_none_or(|(a, b)| (a - b).abs() < 0.02), "{span:?}");
        };
        near(open.last_on(gate, 1.5), 1.0, None);
        let half = set(&open, Some(0.5), 2.0);
        near(half.last_on(gate, 2.5), 1.0, None);
        let shut = set(&half, None, 3.0);
        near(shut.last_on(gate, 3.5), 1.0, Some(3.0));
        near(set(&shut, Some(1.0), 4.0).last_on(gate, 4.5), 4.0, None);
    }

    #[test]
    fn a_gear_turns_its_position_and_its_loop() {
        let gear = TurningGear { start: 0.5, since: 0.0, velocity: 0.25, wrap: 1.0 };
        let machine = object(halo3_test_functions(*b"mach", 0, &[]), 0).with_driver(FunctionDriver::Gear(gear), 0.0);
        let at = |time: f64| [FunctionName::POSITION, FunctionName::LOOP].map(|name| machine.value_at(name, time).value);
        assert_eq!([at(0.0), at(1.0), at(2.0)], [[0.5, 1.0], [0.75, 1.0], [0.0, 1.0]]);
        assert_eq!(at(1.8)[1], 0.0, "past 0.9");
        assert!(machine.moves(FunctionName::POSITION) && !machine.moves(FunctionName::POWER));
        let short = TurningGear { wrap: 0.75, ..gear };
        assert_eq!([short.position_at(-1.0), short.position_at(1.0)], [0.5, 0.0]);
        let back = TurningGear { velocity: -0.25, ..gear };
        assert_eq!(back.position_at(3.0), 0.75);
    }

    const GEN3: [GameId; 5] = [GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp];

    fn has_abilities(game: GameId) -> bool {
        matches!(game, GameId::Halo4 | GameId::Halo2Amp)
    }

    /// The functions of equipment of `game` with a mine, and a body and a
    /// shield.
    fn mine_functions(game: GameId) -> Arc<ObjectFunctions> {
        let definitions = blam_tags::test_kits::definitions_root().join(game.as_str());
        let new = |group: &str| TagFile::new(definitions.join(format!("{group}.json"))).expect(group);
        let add = |tag: &mut TagFile, path: &str| {
            tag.root_mut().field_path_mut(path).expect(path).as_block_mut().expect(path).add_element();
        };
        let set = |tag: &mut TagFile, path: &str, value: TagFieldData| {
            tag.root_mut().field_path_mut(path).expect(path).set(value).expect(path);
        };
        let mut equipment = new("equipment");
        if has_abilities(game) {
            add(&mut equipment, "abilities");
            add(&mut equipment, "abilities[0]/proximity mine");
        } else {
            add(&mut equipment, "proximity mine");
        }
        let mut model = new("model");
        if matches!(game, GameId::Halo3 | GameId::Halo3Odst) {
            add(&mut model, "new damage info");
            set(&mut model, "new damage info[0]/body/maximum vitality", TagFieldData::Real(50.0));
            set(&mut model, "new damage info[0]/shield/maximum shield vitality", TagFieldData::Real(50.0));
        } else {
            set(&mut model, "damage info/maximum vitality", TagFieldData::Real(50.0));
            add(&mut model, "damage info/damage sections");
            set(&mut model, "damage info/damage sections[0]/vitality percentage", TagFieldData::RealFraction(1.0));
            let material = StringIdData { string: "energy_shield_thick".to_owned() };
            set(&mut model, "damage info/damage sections[0]/shield material name", TagFieldData::StringId(material));
        }
        Arc::new(ObjectFunctions::read(&equipment.root(), Some(&model.root()), game).expect("the object's functions"))
    }

    fn loose(functions: &Arc<ObjectFunctions>, definition: EquipmentDefinition) -> ObjectFunctionState {
        ObjectFunctionState::new(Some(Arc::clone(functions)), FunctionInputs::default(), ObjectIndex(0))
            .with_driver(FunctionDriver::Equipment(Arc::new(definition)), 0.0)
    }

    fn mine(functions: &ObjectFunctions, timeout: f32, used_at_creation: bool, depletion_update: Option<u32>) -> EquipmentDefinition {
        let ObjectFunctions::Named(functions) = functions else { panic!("no Halo CE equipment") };
        let damage = functions.exports.as_ref().map(|exports| exports.damage).unwrap_or_default();
        let mine = Some(EquipmentMine { timeout, used_at_creation });
        EquipmentDefinition { damage, mine, depletion_update, travel: Vec::new(), ability: None }
    }

    #[test]
    fn a_loose_mine_exports_its_last_seconds_and_its_depletion() {
        for game in GEN3 {
            let functions = mine_functions(game);
            let running = loose(&functions, mine(&functions, 15.0, true, Some(901)));
            let at = |tick: u32, asked: &str| running.value_at(name(asked), f64::from(tick) / 60.0).value;
            for asked in ["alive", "body_vitality", "shield_vitality"] {
                assert_eq!([at(900, asked), at(901, asked), at(900, asked)], [1.0, 0.0, 1.0], "{game:?}: {asked}");
            }
            assert_eq!([at(900, "shield_depleted"), at(901, "shield_depleted")], [0.0, 1.0], "{game:?}");
            // Halo 3's object part has no such name.
            let active = if matches!(game, GameId::Halo3 | GameId::Halo3Odst) { 0.0 } else { 1.0 };
            assert_eq!([at(900, "active_shield_vitality"), at(901, "active_shield_vitality")], [active, 0.0], "{game:?}");
            assert_eq!([at(0, "age"), at(300, "age")], [0.0, 1.0], "{game:?}");
            assert_eq!([at(590, "death"), at(900, "death")], [0.0, 1.0], "{game:?}");
            assert!((at(750, "death") - 0.5).abs() < 1e-5, "{game:?}: {}", at(750, "death"));
            // One never started still counts, from a tick before the game.
            let idle = loose(&functions, mine(&functions, 15.0, false, None));
            let death = idle.value_at(FunctionName::DEATH, 749.0 / 60.0).value;
            assert!((death - 0.5).abs() < 1e-5, "{game:?}: {death}");
            assert_eq!(idle.value_at(FunctionName::ALIVE, 20.0).value, 1.0, "{game:?}: never started");
            assert_eq!([&running, &idle].map(|state| state.moves(FunctionName::ALIVE)), [true, false], "{game:?}");
            let died = running.next_change(FunctionName::ALIVE, 0.0);
            assert!(died.is_some_and(|died| (died - 901.0 / 60.0).abs() < 1e-3), "{game:?}: {died:?}");
        }
    }

    /// `on`, `energy` and `energy_burned` of a mine active from its creation,
    /// and of equipment nothing activates.
    #[test]
    fn loose_equipment_exports_its_energy_from_reach_on() {
        for game in [GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp] {
            let functions = mine_functions(game);
            // Twelve seconds active, the first two warming up, then a rest of
            // one second before it refills.
            let ability = EquipmentAbility {
                activates_itself: true,
                charges: -1,
                energy: 1.0,
                minimum_energy: 0.0,
                activation_cost: 0.0,
                deactivation_cost: 0.0,
                warmup_end_costs: false,
                energy_rate: -0.05,
                idle_energy_rate: 0.25,
                recovery: 1.0,
                duration: 12.0,
                warmup: 2.0,
                needs_owner_animation: false,
            };
            let with = |ability| loose(&functions, EquipmentDefinition { ability: Some(ability), ..mine(&functions, 15.0, true, None) });
            let running = with(ability);
            let names = [FunctionName::IS_ON, FunctionName::ENERGY, FunctionName::ENERGY_BURNED];
            let near = |seconds: f64, want: [f32; 3]| {
                let got = names.map(|name| running.value_at(name, seconds));
                for (got, want) in got.into_iter().zip(want) {
                    assert!((got.value - want).abs() < 1e-3 && got.on == (got.value > 0.0), "{game:?} at {seconds}: {got:?}, not {want}");
                }
            };
            // Halo 4's and H2A's `energy_burned` answers with the height of a
            // jet pack.
            let burned = |value: f32| if game == GameId::HaloReach { value } else { 0.0 };
            // Halo 4 already counts the update it runs out on as idle.
            let refilled = if game == GameId::HaloReach { 59.0 } else { 60.0 };
            // Twice: a rewind reads what the first pass did.
            for _ in 0..2 {
                near(0.0, [1.0, 1.0, 0.0]);
                near(2.0, [1.0, 1.0, 0.0]);
                near(6.0, [1.0, 0.8, burned(0.2)]);
                near(11.5, [1.0, 0.525, burned(0.475)]);
                near(12.5, [0.0, 0.5, 0.0]);
                near(14.0, [0.0, 0.5 + refilled * 0.25 / MCC_TICK_RATE, 0.0]);
                near(60.0, [0.0, 1.0, 0.0]);
                near(9000.0, [0.0, 1.0, 0.0]);
            }
            // One nothing activates only holds its energy.
            let idle = with(EquipmentAbility { charges: 0, ..ability });
            assert_eq!(names.map(|name| idle.value_at(name, 30.0).value), [0.0, 1.0, 0.0], "{game:?}");
        }
    }

    /// A cached function climbs to its target at its own speed, whatever
    /// order its moments are asked in, and falls once the body is depleted.
    #[test]
    fn a_cached_function_runs_after_its_target() {
        let functions = Arc::new(halo3_test_functions(*b"eqip", 0, &[("one", "shell", 1.0)]));
        let glow = name("shell");
        let definition = EquipmentDefinition {
            damage: DamageExports { body: true, ..DamageExports::default() },
            mine: None,
            depletion_update: None,
            travel: vec![(glow, Some([2.0, 1.0]))],
            ability: None,
        };
        let shell = loose(&functions, definition);
        for (time, value) in [(1.0, 0.5), (0.0, 0.0), (3.0, 1.0), (0.5, 0.25), (100.0, 1.0)] {
            let got = shell.value_at(glow, time).value;
            assert!((got - value).abs() < 1e-3, "{got} at {time}, not {value}");
        }
        assert!(shell.moves(glow));
        assert_eq!(object(halo3_test_functions(*b"eqip", 0, &[("one", "shell", 1.0)]), 0).value_at(glow, 0.0).value, 1.0);
    }

    #[test]
    fn a_sound_reads_no_number_from_a_function_that_is_off() {
        let blink = blinking();
        assert!(blink.sound_value(name("blink"), 0.25).is_nan() && blink.sound_value(name("missing"), 0.25).is_nan());
        assert_eq!(blink.sound_value(name("steady"), 0.25), 0.5);
        let mut inputs = FunctionInputs::default();
        inputs.set(FunctionName::FAKE_AUDIO_SPEED, Some(0.5));
        inputs.audio_speed_before = Some(0.0);
        let jeep = own().with_inputs(inputs, 0.0);
        assert_eq!(jeep.sound_value(FunctionName::FAKE_AUDIO_SPEED, 0.0), 0.0, "the tick before's, at 0 too");
    }
}
