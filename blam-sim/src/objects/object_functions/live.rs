//! A level's objects' functions as the level plays. In a level no one plays
//! most objects' hold still. What moves by itself is a periodic function, a
//! turning gear's position and what loose equipment counts.
//! [`LiveObjects`] keeps the objects that have one of those, and each is
//! read at any time without being stepped: a paused or rewound frame reads
//! what it read before.
//!
//! Times are seconds on the level's clock, 0 as its view opens and for a
//! still. A gear turns and equipment counts from there. Periodic functions,
//! as the effects, have by then run [`STILL_TIME`].

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, PoisonError};

use crate::devices::devices::{DeviceAnimation, DeviceFunctions};
use crate::effects::effects::{EffectOnsets, EffectTimes};
use crate::game::game_rules::MCC_TICK_RATE;
use crate::game::game_time::STILL_TIME;
use crate::items::equipment::{PlacedEquipmentFunctions, completed_updates};
use crate::objects::object_functions::{DEEPEST_REST_PARENT, FunctionValues, ObjectFunctions, ParentValue, rest_value};
use crate::objects::object_placement::LevelObjects;

/// What drives an object's functions, past the clock.
#[derive(Debug)]
enum Driver {
    /// Nothing: its placement's inputs hold.
    Clock { functions: Option<Arc<ObjectFunctions>>, inputs: FunctionValues },
    /// A device at its `rest` position, or `turning` through it.
    Device { functions: DeviceFunctions, rest: f32, turning: Option<Arc<DeviceAnimation>> },
    /// Equipment no one holds.
    Equipment(PlacedEquipmentFunctions),
}

/// The game tick a function was followed to ([`LiveObject::last_on`]),
/// from [`STILL_TIME`] before the level's clock.
#[derive(Debug, Clone, Copy)]
struct Followed {
    tick: u32,
    on: bool,
    /// The ticks it last came on and went off at, once it has been on.
    began: Option<u32>,
    ended: u32,
}

/// How many ticks the effects have run as the level's clock starts.
const STILL_TICKS: u32 = (STILL_TIME * MCC_TICK_RATE) as u32;

/// When [`Followed`]'s `tick` is on the level's clock.
fn followed_at(tick: u32) -> f32 {
    ((f64::from(tick) - f64::from(STILL_TICKS)) / f64::from(MCC_TICK_RATE)) as f32
}

/// The last stretch of time a function was on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OnSpan {
    pub began: f32,
    /// `None` while it still is.
    pub ended: Option<f32>,
}

/// One level object whose functions move, or that a moving one asks.
#[derive(Debug)]
pub struct LiveObject {
    object: u32,
    /// Its `Level::objects` index, `u32::MAX` for a model variant's child.
    created: u32,
    driver: Driver,
    /// The object whose model variant made it, for what it does not answer.
    parent: Option<Arc<LiveObject>>,
    /// The last time asked and every value then: a frame's draws ask again.
    values: Mutex<Option<(u32, Arc<FunctionValues>)>>,
    followed: Mutex<HashMap<String, Followed>>,
}

impl LiveObject {
    fn new(object: u32, created: u32, driver: Driver, parent: Option<Arc<LiveObject>>) -> Self {
        Self { object, created, driver, parent, values: Mutex::default(), followed: Mutex::default() }
    }

    /// The placed object of `Level::objects` index `created`, whose
    /// `functions` only the clock moves, over what its placement gives.
    pub fn clocked(functions: Arc<ObjectFunctions>, inputs: FunctionValues, created: u32) -> Self {
        Self::new(created, created, Driver::Clock { functions: Some(functions), inputs }, None)
    }

    /// A device whose gear `turning` turns, its values from `functions`.
    pub fn turning_device(functions: DeviceFunctions, turning: Arc<DeviceAnimation>) -> Self {
        Self::new(0, 0, Driver::Device { functions, rest: 0.0, turning: Some(turning) }, None)
    }

    fn functions(&self) -> Option<&ObjectFunctions> {
        match &self.driver {
            Driver::Clock { functions, .. } => functions.as_deref(),
            Driver::Device { functions, .. } => functions.functions(),
            Driver::Equipment(equipment) => Some(equipment.functions()),
        }
    }

    /// Whether `name`'s value moves as the level plays.
    pub fn moves(&self, name: &str) -> bool {
        let asks_a_moving_parent = |name: &str| self.parent.as_ref().is_some_and(|parent| parent.moves(name));
        let Some(functions) = self.functions() else {
            return asks_a_moving_parent(name);
        };
        let reached = functions.reaching(&[name.to_owned()]);
        functions.clock_moves(&reached)
            || reached.iter().any(|name| match &self.driver {
                Driver::Equipment(_) => functions.type_exports(name),
                Driver::Device { turning: Some(_), .. } => matches!(name.as_str(), "position" | "loop"),
                Driver::Device { turning: None, .. } | Driver::Clock { .. } => !functions.answers(name) && asks_a_moving_parent(name),
            })
    }

    /// Whether `name` is on in a still, or comes on as the level plays
    /// ([`first_two_minutes`]).
    pub fn comes_on(&self, name: &str) -> bool {
        self.value_at(name, 0.0).1 || (self.moves(name) && first_two_minutes().any(|time| self.value_at(name, time).1))
    }

    /// `object_get_function_value` of `name` at `time`: the value and
    /// whether it is on.
    pub fn value_at(&self, name: &str, time: f32) -> (f32, bool) {
        match &self.driver {
            Driver::Equipment(equipment) => equipment.value_at(name, time),
            Driver::Device { functions, rest, turning } => {
                let position = turning.as_ref().map_or(*rest, |turning| turning.position_at(time));
                functions.value_at(name, position, STILL_TIME + time)
            }
            Driver::Clock { functions, inputs } => {
                let ask = |name: &str| self.parent.as_ref().map_or((0.0, false), |parent| parent.value_at(name, time));
                let parent: Option<ParentValue<'_>> = if self.parent.is_some() { Some(&ask) } else { None };
                rest_value(functions.as_deref(), name, || inputs, STILL_TIME + time, self.object, parent)
            }
        }
    }

    /// Every name its functions make or read at `time`, and a device's
    /// `position` and `power`.
    pub fn values_at(&self, time: f32) -> Arc<FunctionValues> {
        let key = time.to_bits();
        let mut last = self.values.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((at, values)) = last.as_ref()
            && *at == key
        {
            return Arc::clone(values);
        }
        let values = Arc::new(match &self.driver {
            Driver::Equipment(equipment) => equipment.values_at(time),
            Driver::Device { functions, rest, turning } => {
                let position = turning.as_ref().map_or(*rest, |turning| turning.position_at(time));
                functions.values_at(position, STILL_TIME + time)
            }
            Driver::Clock { functions, inputs } => {
                let ask = |name: &str| self.parent.as_ref().map_or((0.0, false), |parent| parent.value_at(name, time));
                let parent: Option<ParentValue<'_>> = if self.parent.is_some() { Some(&ask) } else { None };
                functions.as_ref().map(|f| f.values_at_rest_under(inputs, &[], STILL_TIME + time, self.object, parent)).unwrap_or_default()
            }
        });
        *last = Some((key, Arc::clone(&values)));
        values
    }

    /// Each of `names` at `time`.
    pub fn values_of(&self, names: &[String], time: f32) -> FunctionValues {
        names.iter().map(|name| (name.clone(), self.value_at(name, time).0)).collect()
    }

    /// [`Self::values_at`] and each of `names`.
    pub fn values_with(&self, names: &[String], time: f32) -> FunctionValues {
        let mut values = FunctionValues::clone(&self.values_at(time));
        values.extend(self.values_of(names, time));
        values
    }

    /// When `name` was last on, up to `time`, taken a game tick at a time
    /// from where the effects start: `attachments_update` runs each tick,
    /// and makes an attachment's effect on the one its scale comes on
    /// (Ares `objects.cpp:10586`). `None`: it has not been on.
    pub fn last_on(&self, name: &str, time: f32) -> Option<OnSpan> {
        let last = if time >= 0.0 { STILL_TICKS + completed_updates(time) } else { completed_updates((STILL_TIME + time).max(0.0)) };
        let mut all = self.followed.lock().unwrap_or_else(PoisonError::into_inner);
        // Followed on from where it was; a rewind starts again.
        let mut at = all.get(name).copied().filter(|followed| followed.tick <= last).unwrap_or_else(|| {
            let on = self.value_at(name, followed_at(0)).1;
            Followed { tick: 0, on, began: on.then_some(0), ended: 0 }
        });
        while at.tick < last {
            at.tick += 1;
            let on = self.value_at(name, followed_at(at.tick)).1;
            match (at.on, on) {
                (false, true) => at.began = Some(at.tick),
                (true, false) => at.ended = at.tick,
                _ => {}
            }
            at.on = on;
        }
        all.insert(name.to_owned(), at);
        at.began.map(|began| OnSpan { began: followed_at(began), ended: (!at.on).then(|| followed_at(at.ended)) })
    }
}

/// The same object of a level.
impl PartialEq for LiveObject {
    fn eq(&self, other: &Self) -> bool {
        (self.object, self.created) == (other.object, other.created)
    }
}

/// One function of a level object, read as the level plays.
#[derive(Debug, Clone, PartialEq)]
pub struct LiveFunction {
    object: Arc<LiveObject>,
    name: String,
}

impl LiveFunction {
    /// Its value at `time` and whether it is on.
    pub fn at(&self, time: f32) -> (f32, bool) {
        self.object.value_at(&self.name, time)
    }

    /// Its value at `time`, 0 while it is off
    /// (`object_get_function_value_simple`, Reach Sapien 0x141080E70).
    pub fn while_on(&self, time: f32) -> f32 {
        let (value, on) = self.at(time);
        if on { value } else { 0.0 }
    }

    /// [`LiveObject::last_on`] of it.
    pub fn last_on(&self, time: f32) -> Option<OnSpan> {
        self.object.last_on(&self.name, time)
    }
}

/// When an object's effect attachment runs: from the level's start, or each
/// time the scale it names comes on (`attachments_update`; Reach Sapien
/// 0x1405C5A20 and Halo 4 Sapien 0x140652E00 ask it again every tick).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EffectRuns(Option<LiveFunction>);

impl EffectRuns {
    /// Object `index`'s, its attachment's primary scale named `scale`; none
    /// where it never starts.
    pub fn of(objects: &LevelObjects, index: usize, scale: &str) -> Option<Self> {
        match objects.live.function(index, scale) {
            Some(gate) => Some(Self(Some(gate))),
            None => objects.function_at(index, scale, 0.0).1.then(Self::default),
        }
    }

    /// The scale that starts and stops it, where one does.
    pub fn gate(&self) -> Option<&LiveFunction> {
        self.0.as_ref()
    }

    /// How long it has run at `time`; none while it is stopped.
    pub fn elapsed(&self, time: f32) -> Option<f32> {
        let Some(gate) = &self.0 else { return Some(STILL_TIME + time) };
        gate.last_on(time).filter(|run| run.ended.is_none()).map(|run| time - run.began)
    }

    /// How far its `event` is through its duration at `time`; none while it
    /// does not run.
    pub fn event_age(&self, times: &EffectTimes, event: usize, time: f32) -> Option<f32> {
        times.age(event, self.elapsed(time)?)
    }
}

/// What the effects of an object's attachments read by name, as it holds
/// still or as it moves: every function of the object, and each effect's
/// primary scale, 0 while it is off. Times are on the effects' clock,
/// [`STILL_TIME`] ahead of the level's.
#[derive(Debug, Clone, PartialEq)]
pub enum EffectValues {
    Still(Arc<FunctionValues>),
    /// The object they move with, and its effects' scales.
    Live(Arc<LiveObject>, Arc<[String]>),
}

impl EffectValues {
    /// `object`'s, whose effects `scales` start and stop; none where no
    /// scale comes on.
    pub fn following(object: Arc<LiveObject>, scales: &[String]) -> Option<Self> {
        scales.iter().any(|scale| object.comes_on(scale)).then(|| Self::Live(object, given_names(scales).into()))
    }

    /// Their values at `time`.
    pub fn at(&self, time: f32) -> Arc<FunctionValues> {
        match self {
            Self::Still(values) => Arc::clone(values),
            Self::Live(object, scales) => {
                let time = time - STILL_TIME;
                let mut values = FunctionValues::clone(&object.values_at(time));
                for scale in scales.iter() {
                    let (value, on) = object.value_at(scale, time);
                    values.insert(scale.clone(), if on { value } else { 0.0 });
                }
                Arc::new(values)
            }
        }
    }

    /// When the effect `scale` starts began, as it runs at `time`; none while
    /// it is stopped. `attachments_update` makes a new one each time the
    /// scale comes on (Ares `objects.cpp:10586`; Reach Sapien 0x1405C5A20
    /// and Halo 4 Sapien 0x140652E00 ask the scale again every tick).
    pub fn onset(&self, scale: &str, time: f32) -> Option<f32> {
        if scale.is_empty() {
            return Some(0.0);
        }
        match self {
            Self::Still(values) => values.get(scale).is_none_or(|value| *value > 0.0).then_some(0.0),
            Self::Live(object, _) => object.last_on(scale, time - STILL_TIME).filter(|run| run.ended.is_none()).map(|run| STILL_TIME + run.began),
        }
    }

    /// [`Self::at`], with each effect's run at `time` told to `onsets`.
    pub fn follow(&self, onsets: &mut EffectOnsets, time: f32) -> Arc<FunctionValues> {
        if let Self::Live(_, scales) = self {
            for scale in scales.iter() {
                onsets.follow(0, scale, self.onset(scale, time));
            }
        }
        self.at(time)
    }

    /// What the effect `scale` starts reads at `time` and when it began;
    /// none while it is stopped. One with no `values` has run all along.
    pub fn run(values: Option<&Self>, scale: &str, time: f32) -> Option<(Option<Arc<FunctionValues>>, f32)> {
        let Some(values) = values else { return Some((None, 0.0)) };
        let onset = values.onset(scale, time)?;
        Some((Some(values.at(time)), onset))
    }
}

/// What a frame draws something by, worked out for the frame's time on the
/// level's clock.
pub struct Live<T>(Arc<dyn Fn(f32) -> T + Send + Sync>);

impl<T> Live<T> {
    pub fn new(at: impl Fn(f32) -> T + Send + Sync + 'static) -> Self {
        Self(Arc::new(at))
    }

    pub fn at(&self, time: f32) -> T {
        (self.0)(time)
    }
}

impl<T> Clone for Live<T> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl<T: std::fmt::Debug> std::fmt::Debug for Live<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Live").field(&self.at(0.0)).finish()
    }
}

/// The same one, not one that works out the same.
impl<T> PartialEq for Live<T> {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// The functions one thing on a level object reads by name, as they hold
/// still or as they move.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct NamedFunctions {
    still: Arc<FunctionValues>,
    /// The object, and which of its functions (none: every one).
    live: Option<(Arc<LiveObject>, NamedOnly)>,
}

/// Which of an object's functions are read (none: every one).
type NamedOnly = Option<Arc<[String]>>;

impl NamedFunctions {
    /// Object `index`'s, for something that reads `names` (an empty one
    /// names nothing).
    pub fn of(objects: &LevelObjects, index: usize, names: impl IntoIterator<Item = impl AsRef<str>>) -> Self {
        let names = given_names(names);
        let live = objects.live.moving(index, names.iter().map(String::as_str)).cloned();
        Self { still: Arc::new(objects.function_values_at(index, &names, 0.0)), live: live.map(|object| (object, Some(names.into()))) }
    }

    /// Every one of object `index`'s.
    pub fn every(objects: &LevelObjects, index: usize) -> Self {
        let live = objects.live.get(index).cloned();
        Self { still: Arc::new(objects.function_values_at(index, &[], 0.0)), live: live.map(|object| (object, None)) }
    }

    /// `names`, each holding at `value`.
    pub fn holding(names: impl IntoIterator<Item = impl AsRef<str>>, value: f32) -> Self {
        Self { still: Arc::new(given_names(names).into_iter().map(|name| (name, value)).collect()), live: None }
    }

    /// `object`'s, for something that reads `names`.
    pub fn following(object: Arc<LiveObject>, names: impl IntoIterator<Item = impl AsRef<str>>) -> Self {
        let names = given_names(names);
        Self { still: Arc::new(object.values_of(&names, 0.0)), live: Some((object, Some(names.into()))) }
    }

    /// The object, where one of the names moves.
    pub fn live(&self) -> Option<&Arc<LiveObject>> {
        self.live.as_ref().map(|(object, _)| object)
    }

    /// Their values at `time`.
    pub fn at(&self, time: f32) -> Cow<'_, FunctionValues> {
        match &self.live {
            Some((object, Some(names))) => Cow::Owned(object.values_of(names, time)),
            Some((object, None)) => Cow::Owned(FunctionValues::clone(&object.values_at(time))),
            None => Cow::Borrowed(&self.still),
        }
    }

    /// What `show` first gives of the values and their time as the level
    /// plays: what something that is off in a still is built from
    /// ([`first_two_minutes`]).
    pub fn first_shown<T>(&self, show: impl Fn(&FunctionValues, f32) -> Option<T>) -> Option<T> {
        first_two_minutes().find_map(|time| show(&self.at(time), time))
    }
}

/// The times at which something off in a still is looked for as the level
/// plays: over two minutes, closely for the first ten seconds. What never
/// shows then is not drawn.
pub fn first_two_minutes() -> impl Iterator<Item = f32> {
    let closely = (0..100u8).map(|tenths| f32::from(tenths) * 0.1);
    closely.chain((10..120u8).map(f32::from))
}

/// Something an object's functions show, and how it changes.
#[derive(Debug, Clone, PartialEq)]
pub struct Shown<T> {
    /// As it is in a still or, for what is off then, as it first shows.
    pub first: T,
    /// As it is at each time, for what changes; none while it is off.
    pub live: Option<Live<Option<T>>>,
}

impl<T: 'static> Shown<T> {
    /// What `show` makes of `functions` at a time on the level's clock, with
    /// which it changes by itself if it `runs`. `None`: it never shows.
    pub fn of(functions: NamedFunctions, runs: bool, show: impl Fn(&FunctionValues, f32) -> Option<T> + Send + Sync + 'static) -> Option<Self> {
        if !runs && functions.live().is_none() {
            return show(&functions.at(0.0), 0.0).map(|first| Self { first, live: None });
        }
        let first = functions.first_shown(&show)?;
        Some(Self { first, live: Some(Live::new(move |time| show(&functions.at(time), time))) })
    }

    /// Something that never changes.
    pub fn always(first: T) -> Self {
        Self { first, live: None }
    }

    /// As it is at `time`; none while it is off.
    pub fn at(&self, time: f32) -> Option<T>
    where
        T: Clone,
    {
        match &self.live {
            Some(live) => live.at(time),
            None => Some(self.first.clone()),
        }
    }

    /// Whether a still shows it.
    pub fn in_a_still(&self) -> bool {
        self.live.as_ref().is_none_or(|live| live.at(0.0).is_some())
    }

    /// [`Self::first`], and as it is at each time, `off` while it is.
    pub fn or_off(self, off: T) -> (T, Option<Live<T>>)
    where
        T: Clone + Send + Sync,
    {
        (self.first, self.live.map(|live| Live::new(move |time| live.at(time).unwrap_or_else(|| off.clone()))))
    }

    /// The same, each as `turn` makes it.
    pub fn map<U>(self, turn: impl Fn(T) -> U + Send + Sync + 'static) -> Shown<U> {
        let first = turn(self.first);
        Shown { first, live: self.live.map(|live| Live::new(move |time| live.at(time).map(&turn))) }
    }
}

fn given_names(names: impl IntoIterator<Item = impl AsRef<str>>) -> Vec<String> {
    names.into_iter().filter(|name| !name.as_ref().is_empty()).map(|name| name.as_ref().to_owned()).collect()
}

/// The objects of a level whose functions move, by index in
/// [`LevelObjects::objects`].
#[derive(Debug, Clone, Default)]
pub struct LiveObjects(Arc<BTreeMap<u32, Arc<LiveObject>>>);

impl LiveObjects {
    /// `objects`' own, their gears turning as `turning` has them (by object
    /// index; past its end, none).
    pub fn of(objects: &LevelObjects, turning: &[Option<Arc<DeviceAnimation>>]) -> Self {
        let mut out = BTreeMap::new();
        for index in 0..objects.objects.len() {
            // A model variant's child moves with what it asks.
            let mut at = Some(index);
            let mut moves = false;
            for _ in 0..DEEPEST_REST_PARENT {
                let Some(asked) = at else { break };
                moves |= moves_by_itself(objects, asked, turning);
                at = objects.variant_parent(asked);
            }
            if moves {
                live_object(&mut out, objects, turning, index, 0);
            }
        }
        Self(Arc::new(out))
    }

    /// Object `index`'s, if its functions move.
    pub fn get(&self, index: usize) -> Option<&Arc<LiveObject>> {
        self.0.get(&u32::try_from(index).ok()?)
    }

    /// The one the placement of `Level::objects` index `created` made.
    pub fn of_created(&self, created: usize) -> Option<&Arc<LiveObject>> {
        let created = u32::try_from(created).ok().filter(|&created| created != u32::MAX)?;
        self.0.values().find(|object| object.created == created)
    }

    /// Object `index`'s, if one of `names` moves.
    pub fn moving<'a>(&self, index: usize, names: impl IntoIterator<Item = &'a str>) -> Option<&Arc<LiveObject>> {
        self.get(index).filter(|object| names.into_iter().any(|name| object.moves(name)))
    }

    /// Object `index`'s function `name`, if it moves.
    pub fn function(&self, index: usize, name: &str) -> Option<LiveFunction> {
        let object = self.moving(index, [name])?;
        Some(LiveFunction { object: Arc::clone(object), name: name.to_owned() })
    }

    /// Take the objects `family` as `built` has them.
    pub(crate) fn splice(&mut self, built: &Self, family: &[u32]) {
        let changes = |index: &u32| self.0.contains_key(index) || built.0.contains_key(index);
        if !family.iter().any(changes) {
            return;
        }
        let objects = Arc::make_mut(&mut self.0);
        for index in family {
            match built.0.get(index) {
                Some(object) => objects.insert(*index, Arc::clone(object)),
                None => objects.remove(index),
            };
        }
    }
}

/// Object `index`'s [`PlacedEquipmentFunctions`], for one no one holds.
/// `item_new` gives an authored placement no inventory owner; what a
/// scenario or model attaches to a marker is no pickup.
fn loose_equipment(objects: &LevelObjects, index: usize) -> Option<PlacedEquipmentFunctions> {
    let definition = objects.definition_of(index)?;
    let equipment = definition.placed_equipment.as_ref().filter(|_| objects.objects[index].placement != u32::MAX)?;
    let functions = Arc::clone(definition.functions.as_ref()?);
    Some(PlacedEquipmentFunctions::new(equipment, functions, objects.rest_inputs(index), index as u32))
}

fn turning_gear(turning: &[Option<Arc<DeviceAnimation>>], index: usize) -> Option<Arc<DeviceAnimation>> {
    turning.get(index).cloned().flatten()
}

fn moves_by_itself(objects: &LevelObjects, index: usize, turning: &[Option<Arc<DeviceAnimation>>]) -> bool {
    let definition = objects.definition_of(index);
    let placed = objects.objects.get(index).is_some_and(|object| object.placement != u32::MAX);
    turning_gear(turning, index).is_some()
        || definition.is_some_and(|d| d.functions.as_ref().is_some_and(|functions| functions.has_periodic() || (placed && d.placed_equipment.is_some())))
}

/// Object `index` in `out`, made with what it asks if it is not there yet.
fn live_object(out: &mut BTreeMap<u32, Arc<LiveObject>>, objects: &LevelObjects, turning: &[Option<Arc<DeviceAnimation>>], index: usize, depth: usize) -> Arc<LiveObject> {
    if let Some(known) = out.get(&(index as u32)) {
        return Arc::clone(known);
    }
    let parent = objects
        .variant_parent(index)
        .filter(|_| depth < DEEPEST_REST_PARENT)
        .map(|parent| live_object(out, objects, turning, parent, depth + 1));
    let object = &objects.objects[index];
    let driver = if let Some(equipment) = loose_equipment(objects, index) {
        Driver::Equipment(equipment)
    } else if let Some((functions, device)) = DeviceFunctions::of(objects, index).zip(object.device) {
        Driver::Device { functions, rest: device.position, turning: turning_gear(turning, index) }
    } else {
        let functions = objects.definition_of(index).and_then(|d| d.functions.clone());
        Driver::Clock { functions, inputs: objects.rest_inputs(index) }
    };
    let made = Arc::new(LiveObject::new(index as u32, object.created, driver, parent));
    out.insert(index as u32, Arc::clone(&made));
    made
}

/// For tests: a level of three objects. The first makes `blink`, up from 0
/// to 1 over every second of the clock and on for its later half, and
/// `steady`, 0.5. The second is its model variant's child, which makes
/// `own`, 0.25. The third is as the second, placed on its own.
#[cfg(any(test, feature = "test-support"))]
pub fn blinking_test_level() -> LevelObjects {
    use crate::objects::object_definitions::Halo3ObjectDefinition;
    use crate::objects::object_functions::{blink_test_function, halo3_test_functions};
    let mut blinking = halo3_test_functions(*b"vehi", 0, &[("one", "blink", 1.0), ("one", "steady", 0.5)]);
    blink_test_function(&mut blinking, 0);
    let own = halo3_test_functions(*b"vehi", 0, &[("one", "own", 0.25)]);
    let definition = |functions| Halo3ObjectDefinition { functions: Some(Arc::new(functions)), ..Default::default() };
    let mut objects = LevelObjects { definitions: vec![definition(blinking), definition(own)], ..Default::default() };
    for (index, definition) in [0, 1, 1].into_iter().enumerate() {
        let mut object = crate::objects::object_placement::test_placed_object(definition, "", blam_tags::math::matrix_math::IDENTITY_TRANSFORM);
        object.created = if index == 1 { u32::MAX } else { index as u32 };
        objects.objects.push(object);
    }
    objects.variant_children.push(crate::objects::object_definitions::VariantChild { object: 1, parent: 0, variant_object: 0 });
    objects.find_live(&[]);
    objects
}

#[cfg(test)]
mod tests {
    use super::*;

    fn level() -> LevelObjects {
        blinking_test_level()
    }

    /// Only what moves is kept: a periodic function, and a variant child
    /// through the parent it asks. A constant beside it holds still, and an
    /// object with nothing but constants is not kept.
    #[test]
    fn only_moving_functions_are_live() {
        let objects = level();
        let function = |index, name| objects.live.function(index, name);
        let blink = function(0, "blink").expect("a periodic function moves");
        let asked = function(1, "blink").expect("the child asks its parent");
        for (time, on) in [(0.0, false), (0.25, false), (0.75, true), (1.25, false), (0.25, false)] {
            assert_eq!(blink.at(time).1, on, "{time}");
            assert_eq!(asked.at(time), blink.at(time), "{time}");
            assert_eq!(objects.function_at(1, "blink", time), blink.at(time), "{time}");
        }
        assert!(function(0, "steady").is_none(), "a constant");
        assert!(function(1, "own").is_none(), "the child's own constant");
        assert!(function(2, "blink").is_none(), "a placed object asks no parent");
        assert!(objects.live.get(2).is_none());
        assert!(objects.live.of_created(0).is_some() && objects.live.of_created(u32::MAX as usize).is_none());
        // The level's own reads give the same, a still's moment STILL_TIME in.
        assert_eq!(objects.function_at_rest(1, "blink", STILL_TIME + 0.75), blink.at(0.75));
        for (time, name, value) in [(0.75, "blink", blink.at(0.75).0), (0.25, "blink", 0.0), (0.75, "steady", 0.5)] {
            assert_eq!(objects.function_values_at(0, &[], time)[name], value, "{name} at {time}");
            assert_eq!(objects.function_values_at_rest(0, &[], STILL_TIME + time)[name], value, "{name} at {time}");
        }
        // One with nothing live holds its rest values.
        assert_eq!(objects.function_at(2, "own", 7.0), objects.function_at_rest(2, "own", STILL_TIME));
        assert_eq!(objects.function_values_at(2, &["own".to_owned()], 7.0)["own"], 0.25);
    }

    /// What something on an object reads by name holds still unless one of
    /// its own names moves.
    #[test]
    fn named_functions_move_only_with_a_name_that_does() {
        let objects = level();
        let named = |object: usize, names: &[&str]| NamedFunctions::of(&objects, object, names);
        for (object, names, moves) in [(0, &["blink", "steady"][..], true), (1, &["blink"], true), (0, &["steady"], false), (2, &["own"], false), (0, &[], false)] {
            let named = named(object, names);
            assert_eq!(named.live().is_some(), moves, "{object} {names:?}");
            for time in [0.0, 0.75] {
                for &name in names {
                    assert_eq!(named.at(time).get(name).copied(), Some(objects.function_at(object, name, time).0), "{object} {name} at {time}");
                }
            }
        }
        assert_eq!(named(0, &["blink", ""]).at(0.0)["blink"], 0.0, "off in a still");
        // Something off in a still is built from when it is on; one whose
        // names hold it off is not.
        let shown = |object: usize, name: &str| named(object, &[name]).first_shown(|values, time| (values[name] > 0.0).then_some((values[name], time)));
        for object in [0, 1] {
            let (value, time) = shown(object, "blink").expect("on in the later half of the second");
            assert!((0.4..0.7).contains(&value) && (value - time).abs() < 0.05, "{value} at {time}");
        }
        assert_eq!([shown(0, "steady"), shown(2, "blink")], [Some((0.5, 0.0)), None]);
        let far = |after: f32| named(0, &["steady"]).first_shown(|_, time| (time > after).then_some(time));
        assert_eq!([far(50.5), far(500.0)], [Some(51.0), None]);
        assert_eq!(NamedFunctions::holding(["scale", ""], 1.0).at(3.0).into_owned(), FunctionValues::from([("scale".to_owned(), 1.0)]));
    }

    /// Something shown holds as a still has it, unless a function it reads
    /// moves or it runs by itself; what never shows is left out.
    #[test]
    fn something_shown_changes_with_what_it_reads() {
        let objects = level();
        let shown = |object: usize, name: &'static str, runs: bool| {
            Shown::of(NamedFunctions::of(&objects, object, [name]), runs, move |values, time| (values[name] > 0.0).then_some(if runs { time } else { values[name] }))
        };
        let steady = shown(0, "steady", false).expect("on");
        assert!(steady.live.is_none() && steady.in_a_still());
        assert_eq!(steady.map(|value| value * 2.0).first, 1.0);
        assert_eq!([shown(2, "blink", false), shown(2, "blink", true)], [None, None]);
        let blink = shown(0, "blink", false).expect("it comes on");
        assert!(blink.first > 0.0 && !blink.in_a_still());
        let (_, held) = blink.clone().or_off(-1.0);
        assert_eq!(held.expect("moves").at(0.25), -1.0);
        let doubled = blink.map(|value| value * 2.0).live.expect("moves");
        assert_eq!(doubled.at(0.25), None);
        assert!(doubled.at(0.75).is_some_and(|value| (value - 1.5).abs() < 1e-2), "{:?}", doubled.at(0.75));
        let runs = shown(0, "steady", true).expect("on");
        assert_eq!((runs.first, runs.live.expect("it runs").at(5.0)), (0.0, Some(5.0)));
    }

    /// The stretch a function was last on, whatever order it is asked in.
    #[test]
    fn a_function_knows_when_it_last_came_on() {
        let objects = level();
        let blink = objects.live.function(0, "blink").expect("moves");
        let near = |span: Option<OnSpan>, began: f32, ended: Option<f32>| {
            let span = span.expect("it has been on");
            assert!((span.began - began).abs() < 0.05, "{span:?}, not from {began}");
            assert_eq!(span.ended.is_some(), ended.is_some(), "{span:?}");
            assert!(span.ended.zip(ended).is_none_or(|(a, b)| (a - b).abs() < 0.05), "{span:?}, not to {ended:?}");
        };
        // The effects have run two seconds as the level's clock starts.
        assert_eq!(blink.last_on(-1.75), None, "not on yet");
        near(blink.last_on(-1.25), -1.5, None);
        near(blink.last_on(0.25), -0.5, Some(0.0));
        near(blink.last_on(0.75), 0.5, None);
        near(blink.last_on(0.25), -0.5, Some(0.0));
        let never = LiveFunction { object: Arc::clone(objects.live.get(0).expect("kept")), name: "missing".to_owned() };
        assert_eq!(never.last_on(5.0), None);
    }

    /// An effect runs from the level's start where its scale holds on or it
    /// names none, never where the scale holds off, and from each time a
    /// moving one comes on.
    #[test]
    fn an_effect_runs_while_its_scale_is_on() {
        let objects = level();
        let runs = |object: usize, scale: &str| EffectRuns::of(&objects, object, scale);
        assert_eq!([runs(2, "blink"), runs(2, "missing")], [None, None], "a name no one answers");
        for (object, scale) in [(0, ""), (0, "steady"), (1, "own")] {
            assert_eq!([0.0, 1.5].map(|time| runs(object, scale).and_then(|runs| runs.elapsed(time))), [Some(STILL_TIME), Some(STILL_TIME + 1.5)], "{scale}");
        }
        for object in [0, 1] {
            let runs = runs(object, "blink").expect("it comes on");
            assert!(runs.gate().is_some());
            assert_eq!([runs.elapsed(0.0), runs.elapsed(1.25)], [None, None]);
            for (time, elapsed) in [(0.75, 0.25), (1.9, 0.4)] {
                assert!(runs.elapsed(time).is_some_and(|run| (run - elapsed).abs() < 0.05), "at {time}: {:?}", runs.elapsed(time));
            }
        }
    }

    /// An object's effects read its functions on the effects' clock. One its
    /// scale stops reads 0 and is not running; one that runs is as old as
    /// the scale's last start, after a rewind too.
    #[test]
    fn effects_start_and_stop_with_their_scales() {
        let objects = level();
        let following = |object: usize, scales: &[&str]| {
            let scales: Vec<String> = scales.iter().map(|&scale| scale.to_owned()).collect();
            EffectValues::following(Arc::clone(objects.live.get(object).expect("kept")), &scales)
        };
        assert_eq!([following(0, &["missing"]), following(0, &[])], [None, None], "nothing comes on");
        assert!(following(0, &["missing", ""]).is_some(), "an unset scale holds its effect on");
        let moments: [(f32, Option<f32>); 5] = [(2.25, None), (2.75, Some(2.5)), (3.25, None), (4.75, Some(4.5)), (2.75, Some(2.5))];
        for object in [0, 1] {
            let values = following(object, &["blink", "missing"]).expect("it comes on");
            let mut onsets = EffectOnsets::default();
            for (time, began) in moments {
                let onset = values.onset("blink", time);
                assert_eq!(onset.is_some(), began.is_some(), "{object} at {time}");
                assert!(onset.zip(began).is_none_or(|(onset, began)| (onset - began).abs() < 0.05), "{object} at {time}: {onset:?}");
                let now = values.follow(&mut onsets, time);
                assert_eq!(now, values.at(time));
                assert_eq!((now["blink"] > 0.0, now["missing"]), (began.is_some(), 0.0), "{object} at {time}");
                if let Some(onset) = onset {
                    assert_eq!(onsets.of(0, "blink", Some(&now), time), onset, "{object} at {time}");
                }
                assert_eq!(EffectValues::run(Some(&values), "blink", time), onset.map(|onset| (Some(now), onset)));
                assert_eq!((values.onset("", time), values.onset("missing", time)), (Some(0.0), None));
            }
        }
        let still = EffectValues::Still(Arc::new(FunctionValues::from([("on".to_owned(), 0.5), ("off".to_owned(), 0.0)])));
        assert_eq!(["on", "off", ""].map(|scale| still.onset(scale, 7.0)), [Some(0.0), None, Some(0.0)]);
        assert_eq!(EffectValues::run(None, "off", 7.0), Some((None, 0.0)), "nothing to follow");
    }

    /// An edit's rebuilt objects replace their own entries alone.
    #[test]
    fn a_splice_takes_the_family_alone() {
        let mut objects = level();
        let before = objects.live.clone();
        objects.live.splice(&LiveObjects::default(), &[2]);
        assert!(objects.live.get(0).is_some(), "nothing of the family was live");
        objects.live.splice(&LiveObjects::default(), &[1]);
        assert!(objects.live.get(0).is_some() && objects.live.get(1).is_none());
        objects.live.splice(&before, &[1]);
        assert!(objects.live.get(1).is_some());
    }
}
