//! Every effect that runs in a world, and what each did in the last step: one
//! decision for the picture and the sound, for a level and an object opened
//! alone.
//!
//! An attached effect runs while its `primary scale` is on
//! (`attachments_update`, Ares `objects.cpp:10586`; Halo 4 Sapien
//! 0x140652E00): it stops when that goes off and is made anew, with a seed of
//! its own, when it comes on again. Halo CE keeps the one it made with the
//! object: off, it goes on past its loop to its last event (`effect_stop`
//! 0x4D4D30), and it never comes back once the switch deleted it. An object the
//! scenario marks `not placed` runs its effects like any other, as Sapien shows
//! it.
//!
//! What starts by itself besides: Halo CE's `creation effect`, the effects of
//! a device's edges, a shield or a weapon shot, those a panel switches on by their
//! function, the scenario's own, and an effect that a part of another names.
//! Anything else is started by hand ([`StartedEffects::play`]).
//!
//! The kinds of things that effects make each have a world of their own, which
//! asks `StartedEffects::parts` what there is, and `StartedEffects::onsets`
//! what began in the last step.

use crate::devices::devices::{DeviceDefinition, DeviceRest};
use crate::effects::classic_effects::ActiveClusters;
use crate::effects::effect_rules::EffectRules;
use crate::effects::effect_world::{CarriedNow, PartKey, PartLocation};
use crate::effects::effects::definition::{
    CreateIn, EffectDefinition, EffectPart, EffectPartKind, EffectSetup, EffectTrigger, EventEffect, PartFacing, PartRun,
};
use crate::effects::effects::placement::{MOST_MARKERS, ORIGIN, PlaceAt, Wearer, host_places, on_host, part_frame};
use crate::effects::effects::projectiles::ProjectileDefinition;
use crate::effects::effects::rolls::{EffectDraws, RolledPass};
use crate::effects::effects::times::{EffectTimes, effect_seed, synchronized_value};
use crate::effects::surroundings::Surroundings;
use crate::effects::trail_world::TrailDefinition;
use crate::game::game_rules::GameRules;
use crate::game::world_clock::{
    DeviceMotionEdge, DevicePowerEdge, Discontinuity, StepEvent, StepEventKind, Tick, TickTime, device_motion_edge, device_power_edge,
};
use crate::items::weapons::WeaponDefinition;
use crate::math::random_math::Random;
use crate::objects::object_attachments::{CarriedSource, CarriedThings, Scales};
use crate::objects::object_definitions::{AttachmentPolicy, ObjectAttachment, ObjectModel, ObjectRole};
use crate::objects::object_functions::names::{FunctionName, FunctionValue, FunctionsAt};
use crate::objects::object_functions::shield::{ShieldEvent, ShieldState};
use crate::objects::object_functions::state::OnSpan;
use crate::objects::object_markers::{Follow, MarkerAt};
use crate::objects::object_placement::{LevelObjects, ObjectIndex, ObjectOrigin, ObjectType};
use crate::objects::object_states::{ObjectMoment, ObjectStates};
use crate::physics::point_physics::Medium;
use crate::scenario::scenario_fog_halo2::OwnedSkies;
use crate::sound::sound_scene::strip_tag_extension;
use crate::structures::cluster_partitions::{MAXIMUM_CLUSTERS_PER_OBJECT, casts_lightmap_shadow, object_clusters_in_sphere};
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::tag_files::Tags;
use crate::visibility::visibility_collection::PortalGraph;
use blam_tags::game::GameId;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use blam_tags::math::real_math::{length, minus};
use blam_tags_definitions::runtime::TagReference;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// Names one run. A world never gives a number twice, and counts them from 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RunId(pub u32);

/// What an effect hangs on.
#[derive(Debug, Clone)]
pub enum EffectHost {
    Object(MarkerAt),
    /// Scenario effect scenery, Halo 4 `attached at flag`, an effect opened
    /// alone: a place in the world.
    World { frame: [f32; 12], cluster: Option<ClusterReference> },
    /// On a projectile in flight.
    Flight { projectile: u32 },
}

/// One run of an effect.
#[derive(Debug, Clone)]
pub struct StartedEffect {
    pub id: RunId,
    pub definition: Arc<EffectDefinition>,
    pub host: EffectHost,
    pub owner: Option<ObjectIndex>,
    pub scales: Scales,
    pub policy: AttachmentPolicy,
    pub trigger: EffectTrigger,
    pub times: EffectTimes,
    /// World clock.
    pub began: f64,
    /// Stopped, its scale gone off, or through all its events. What of it then
    /// dies at once and what lives on is the game's rule.
    pub ended: Option<f64>,
    /// No event of it has begun a second time (`looping effect light once`).
    pub first_pass: bool,
    /// Position in the list of [`PlacedEffect`]s given to
    /// [`StartedEffects::new`]; `None`: on an object.
    pub placed: Option<u32>,
}

impl StartedEffect {
    /// How long the game keeps it once it has ended, in seconds: a free effect
    /// for its `death_delay`, one on an object for `runtime
    /// local_space_death_delay`, which nothing sets; then the update that
    /// deletes it (Halo 4 Sapien 0x14064C280, 0x140653940, Halo 2 Anniversary
    /// 0x14064A160, 0x140651820).
    fn kept_when_ended(&self) -> f64 {
        let delay = match self.host {
            EffectHost::World { .. } => self.definition.death_delay[0],
            EffectHost::Object(_) | EffectHost::Flight { .. } => 0.0,
        };
        f64::from(delay) + ONE_TICK
    }
}

/// An effect of the scenario that no object carries.
#[derive(Debug, Clone)]
pub struct PlacedEffect {
    pub effect: TagReference,
    pub frame: [f32; 12],
    pub cluster: Option<ClusterReference>,
    pub placement: u32,
}

/// How long an effect that runs since its object was made has run at the
/// world's first step: as long as the slowest of what it makes takes to
/// settle.
const PRE_ROLL: f64 = 6.0;
/// The most time one step goes through; what a longer gap skips is not
/// reported.
const MOST_GAP: f64 = 1.0;
/// How long a run that ended is kept for what lives on of it.
const KEPT: f64 = 10.0;

/// The tick an event with no length of its own stands for, in seconds.
const ONE_TICK: f64 = 1.0 / 60.0;
/// How far into its begin an onset is reported, in seconds: after what ends at
/// that very moment.
const ONSET_LEAD: f64 = 1e-6;
/// How far before a run's start its first range opens: an event that begins
/// with the run is inside it, not before it.
const FIRST_LEAD: f64 = ONE_TICK * 0.25;
/// How far past a step's end an exit still belongs to it: an exit is begin
/// plus duration, which rounding can put a hair past the step whose end it
/// falls on. Below any delay a tag holds, above rounding.
const EXIT_SLACK: f64 = ONE_TICK * 0.25;

/// Where the seeds of one object's effects begin, by what starts them: an
/// attachment has its index.
const EVENT_SLOTS: u32 = 1 << 16;
const CREATION_SLOT: u32 = 2 << 16;
const DEVICE_SLOTS: u32 = 3 << 16;
const SHIELD_SLOTS: u32 = 4 << 16;
const PLAYED_SLOT: u32 = 5 << 16;
const FLIGHT_SLOTS: u32 = 6 << 16;
const BODY_SLOT: u32 = 7 << 16;
const WEAPON_SLOTS: u32 = 8 << 16;
const PART_SLOTS: u32 = 1 << 31;

/// [`EffectPart`] of [`StepEventKind::EffectStarted`] when the effect itself is
/// made and no part of it yet.
const NO_PART: u16 = u16::MAX;

/// One `effect` tag with what all its runs share.
#[derive(Debug)]
struct Opened {
    definition: Arc<EffectDefinition>,
    setup: Arc<EffectSetup>,
    draws: Arc<EffectDraws>,
    /// As a [`StepEvent`] names it.
    name: String,
    /// It is no `effect` but what a projectile carries, of which nothing is
    /// reported.
    unnamed: bool,
}

/// What starts a [`Hanger`]'s effect.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Hung {
    /// An attachment: while its function is on, or always. `forced`: while its
    /// function has a value, off or not (`force always on`).
    Attachment { forced: bool },
    /// Something that the object does, which a switch of a panel stands for.
    Switch { looping: bool },
    /// The making of the object.
    Creation,
}

/// An effect that hangs on an object, running or not.
#[derive(Debug, Clone)]
struct Hanger {
    /// Whose definition names it. A weapon that extends its holder hangs its
    /// effects on that one.
    wearer: ObjectIndex,
    at: MarkerAt,
    marker: Arc<str>,
    opened: Arc<Opened>,
    scales: Scales,
    change_color: Option<u8>,
    policy: AttachmentPolicy,
    trigger: EffectTrigger,
    hung: Hung,
    slot: u32,
    /// No step has seen its object yet.
    fresh: bool,
    run: Option<RunId>,
    /// Halo CE: it went past its loop once and stays marked.
    marked: bool,
    /// Halo CE: its function went off, and it goes on to its last event.
    leaving: bool,
    /// Halo CE: deleted for good.
    gone: bool,
}

/// A device's effects, by what it does.
#[derive(Debug, Clone)]
struct DeviceWatch {
    object: ObjectIndex,
    at: MarkerAt,
    definition: Arc<DeviceDefinition>,
    motion: Vec<(DeviceMotionEdge, Arc<Opened>)>,
    power: Vec<(DevicePowerEdge, Arc<Opened>)>,
    delay: Option<Arc<Opened>>,
    reported_delay: Option<f64>,
    before: Option<DeviceRest>,
    velocity: f32,
    /// Its power rose in the last step, too: one rise is one edge.
    rising: bool,
}

/// A shield's effects.
#[derive(Debug, Clone)]
struct ShieldWatch {
    object: ObjectIndex,
    /// By [`ShieldEvent`], with the marker each is made at.
    effects: [Option<ShieldCue>; 3],
    state: Option<ShieldState>,
}

#[derive(Debug, Clone)]
struct ShieldCue {
    opened: Arc<Opened>,
    place: MarkerAt,
    marker: Arc<str>,
}

#[derive(Debug, Clone)]
struct WeaponCue {
    opened: Arc<Opened>,
    marker: Arc<str>,
    trigger: EffectTrigger,
    slot: u32,
}

#[derive(Debug, Clone)]
struct WeaponWatch {
    object: ObjectIndex,
    host: ObjectIndex,
    cues: Vec<WeaponCue>,
    /// The producer can retain shots on the step boundary, including several
    /// at the same time if more than one trigger fired.
    reported: Option<(f64, usize)>,
}

/// What a new run is made from.
struct Start<'a> {
    opened: &'a Arc<Opened>,
    host: EffectHost,
    owner: Option<ObjectIndex>,
    marker: Arc<str>,
    scales: Scales,
    /// Scales that do not follow a function.
    inputs: Option<[f32; 2]>,
    change_color: Option<u8>,
    policy: AttachmentPolicy,
    trigger: EffectTrigger,
    slot: u32,
    began: f64,
    looping: bool,
    marked: bool,
    attached: bool,
    depth: u8,
    placed: Option<u32>,
}

impl<'a> Start<'a> {
    /// One that plays through once and follows no function.
    fn once(opened: &'a Arc<Opened>, host: EffectHost, trigger: EffectTrigger, slot: u32, began: f64) -> Self {
        let owner = match &host {
            EffectHost::Object(at) => Some(at.object),
            EffectHost::World { .. } | EffectHost::Flight { .. } => None,
        };
        Self {
            opened,
            host,
            owner,
            marker: Arc::from(""),
            scales: UNSCALED,
            inputs: None,
            change_color: None,
            policy: AttachmentPolicy::default(),
            trigger,
            slot,
            began,
            looping: false,
            marked: false,
            attached: false,
            depth: 0,
            placed: None,
        }
    }
}

const UNSCALED: Scales = Scales { primary: FunctionName::NONE, secondary: FunctionName::NONE };

/// The forward, left and up of a Halo 2 part that faces down: `global_down3d`,
/// their cross, `global_forward3d` (H2 MCC Sapien 0x6FDCF1, 0xC90CF0 and
/// 0xC90CA4).
const FACE_DOWN_AXES: [f32; 9] = [0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0];

/// Where a part that stays where it was made is left, `pose` being its place.
/// Halo 2 turns the world frame a part is made in to face down when it asks
/// (H2 MCC Sapien 0x6FDCF1); a light takes that frame only when it is made
/// unattached (`light_new_unattached` without an object, 0x6FD9A7), and keeps
/// its position. An attached one takes its location's own frame.
fn left_pose(game: GameId, face: PartFacing, light: bool, mut pose: [f32; 12]) -> [f32; 12] {
    if game == GameId::Halo2 && light && face == PartFacing::Down {
        pose[..9].copy_from_slice(&FACE_DOWN_AXES);
    }
    pose
}

/// What an event made as it last began.
#[derive(Debug, Clone, Default, PartialEq)]
struct Made {
    /// How often it has begun.
    times: u32,
    /// By position in [`EffectEvent::parts`](crate::effects::effects::definition::EffectEvent::parts):
    /// whether its conditions held.
    parts: Vec<bool>,
    /// Parts that stay behind, by position and marker, and where.
    left: Vec<((usize, usize), [f32; 12])>,
}

#[derive(Debug, Clone)]
struct Run {
    effect: StartedEffect,
    opened: Arc<Opened>,
    marker: Arc<str>,
    inputs: Option<[f32; 2]>,
    change_color: Option<u8>,
    slot: u32,
    attached: bool,
    /// Halo CE and Halo 2: no view's PVS has its cluster ([`sleeps`]).
    asleep: bool,
    /// It plays until it is stopped, and so runs on while it is hidden.
    loops: bool,
    /// Effects it is within.
    depth: u8,
    /// By location; none until a step has looked them up.
    places: Option<Vec<Vec<PlaceAt>>>,
    made: Vec<Made>,
    /// The time of the last report.
    reported: Option<f64>,
    /// The A scale as last reported.
    scale: f32,
    /// Its end was reported.
    over: Option<f64>,
}

/// An event of a run that began.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Onset {
    pub run: RunId,
    pub event: usize,
    /// World clock.
    pub at: f64,
    /// Projectiles and decals consume each pass, even where an event began
    /// again before the frame ended.
    made: Option<Made>,
}

/// One part of a running effect at one of its places.
#[derive(Clone, Copy)]
pub(crate) struct PartAt<'a> {
    pub run: &'a StartedEffect,
    pub event: usize,
    pub part: &'a EffectPart,
    /// The same as long as the run lives.
    pub key: PartKey,
    /// The part's own frame in its location.
    pub place: PlaceAt,
    /// For a part that stays where it was made ([`EffectPart::detached`]):
    /// where that is.
    pub left: Option<[f32; 12]>,
    /// `secondary location (beams)`.
    pub end: Option<PlaceAt>,
    /// The object's change color that tints it.
    pub change_color: Option<u8>,
    inputs: Option<[f32; 2]>,
}

impl PartAt<'_> {
    /// Whether this part asks to generate again on the current step.
    pub fn makes_every_tick(&self, time: f64) -> bool {
        self.part.make_every_tick && self.age(time).is_some()
    }

    /// How far through its event it is, 0 to 1; none while the event does not
    /// run, or the effect has ended.
    pub fn age(&self, time: f64) -> Option<f32> {
        if self.run.ended.is_some_and(|ended| ended <= time) {
            return None;
        }
        self.run.times.age(self.event, time - self.run.began)
    }

    /// The age its lens flares are drawn at: [`Self::age`], and with
    /// [`flares_when_stopped`](crate::effects::effects::definition::EffectFlags::flares_when_stopped)
    /// one also when its event is through or its effect has ended, whose events
    /// then stand still (Halo 4 Sapien 0x140653940, Halo 2 Anniversary
    /// 0x140651820). An effect that runs its events in turn holds only the one
    /// it came to last.
    pub fn flare_age(&self, time: f64) -> Option<f32> {
        let run = self.run;
        let flags = &run.definition.flags;
        if !flags.flares_when_stopped {
            return self.age(time);
        }
        let ended = run.ended.filter(|&ended| ended <= time);
        if ended.is_some_and(|ended| time - ended > run.kept_when_ended() - EXIT_SLACK) {
            return None;
        }
        let at = ended.unwrap_or(time) - run.began;
        let since = run.times.since_begun(self.event, at)?;
        let left = !flags.parallel_events
            && (0..run.definition.events.len()).filter(|&other| other != self.event).any(|other| {
                run.times.delay_progress(other, at).is_some()
                    || run.times.since_begun(other, at).is_some_and(|began| (began, self.event) < (since, other))
            });
        if left { None } else { run.times.kept_age(self.event, at) }
    }

    /// Seconds since its event last began, for what outlives the event.
    pub fn since_begun(&self, time: f64) -> Option<f64> {
        self.run.times.since_begun(self.event, time - self.run.began)
    }
}

/// Every effect that runs, in the order it was started.
#[derive(Debug, Clone, Default)]
pub struct StartedEffects {
    /// Every effect that can start, by path in lower case.
    library: BTreeMap<String, Arc<Opened>>,
    /// What every projectile carries itself that can fly, by its path.
    bodies: BTreeMap<String, Arc<Opened>>,
    hangers: Vec<Hanger>,
    devices: Vec<DeviceWatch>,
    shields: Vec<ShieldWatch>,
    weapons: Vec<WeaponWatch>,
    placed: Vec<(u32, Arc<Opened>, PlacedEffect)>,
    /// By number.
    runs: Vec<Run>,
    next: u32,
    /// How often each has started: by object, slot and marker.
    starts: BTreeMap<(Option<ObjectIndex>, u32, u16), u32>,
    /// The last step.
    last: Option<Range>,
    events: Vec<StepEvent>,
    /// What the step has found so far, with its second on the world clock.
    found: Vec<(f64, StepEvent)>,
    onsets: Vec<Onset>,
    /// Projectiles, by number, and where each is.
    flights: BTreeMap<u32, [f32; 12]>,
    /// What tells water from air; without it all is air.
    around: Option<Arc<dyn Surroundings>>,
    /// From Halo 3 on: the clusters whose objects are active
    /// ([`Self::set_active_clusters`]).
    active: ActiveClusters,
    /// The roots that are active whatever the clusters are.
    always_active: BTreeSet<ObjectIndex>,
    /// Halo CE and Halo 2: the clusters whose effects are awake
    /// ([`Self::set_awake_clusters`]).
    awake: ActiveClusters,
    /// Halo 2: the clusters that own a sky the views see
    /// ([`Self::set_owned_skies`]).
    skies: OwnedSkies,
    /// The level's portals, which tell the clusters an object reaches.
    portals: Option<Arc<PortalGraph>>,
}

/// The time a step covers, in seconds on the world clock.
#[derive(Debug, Clone, Copy)]
struct Range {
    from: f64,
    to: f64,
    /// The world's first step.
    first: bool,
    /// Between the last step and `from` lies time in which nothing happened.
    jumped: bool,
    /// The step's ticks, which reports keep to.
    ticks: [f64; 2],
    rate: f64,
}

impl Range {
    fn of(moment: &ObjectMoment<'_>, last: Option<f64>) -> Self {
        let to = moment.time;
        let rate = f64::from(moment.step.tick_rate.max(1.0));
        let ticks = [moment.step.from, moment.step.to].map(|tick| tick.0 as f64);
        let opens = (ticks[0] / rate).min(to);
        let sought = matches!(moment.step.discontinuity, Some(Discontinuity::Seek | Discontinuity::Reload));
        let (from, jumped) = match last {
            None => (opens, false),
            Some(_) if sought => (opens, true),
            Some(last) if to - last > MOST_GAP => (to - MOST_GAP, true),
            Some(last) => (last.min(to), false),
        };
        Self { from, to, first: last.is_none(), jumped, ticks, rate }
    }

    /// `seconds` as a time of the step; a hair off a whole tick (rounding) is
    /// that tick.
    fn at(&self, seconds: f64) -> TickTime {
        let ticks = (seconds * self.rate).clamp(self.ticks[0], self.ticks[1].max(self.ticks[0])).max(0.0);
        let nearest = ticks.round();
        if (ticks - nearest).abs() < 1e-3 {
            return TickTime::at(Tick(nearest as u64));
        }
        let whole = ticks.floor();
        TickTime::new(Tick(whole as u64), (ticks - whole) as f32)
    }

    /// Commands and live inputs can change before the clock has advanced.
    fn holds(&self, time: f64) -> bool {
        self.from <= time && time <= self.to
    }

    /// A shot requested since the last game tick may only reach the object
    /// row on this tick, after a frame that rendered with no tick.
    fn holds_shot(&self, time: f64) -> bool {
        let from = if self.jumped { self.from } else { self.from.min(self.ticks[0] / self.rate) };
        from <= time && time <= self.to
    }
}

fn key_of(effect: &TagReference) -> String {
    effect.path.to_ascii_lowercase()
}

fn is_effect(tag: &TagReference) -> bool {
    tag.group == Some(u32::from_be_bytes(*b"effe"))
}

fn same_effect(a: &TagReference, b: &TagReference) -> bool {
    a.group == b.group && a.path.eq_ignore_ascii_case(&b.path)
}

/// The first marker of `name` on `object`, or its origin.
fn marker_or_origin(objects: &LevelObjects, object: ObjectIndex, name: &str) -> MarkerAt {
    let permutations = objects.get(object).map(|object| &*object.permutations).unwrap_or_default();
    find_marker_or_origin(objects, object, name, permutations)
}

fn find_marker_or_origin(objects: &LevelObjects, object: ObjectIndex, name: &str, permutations: &[Option<u16>]) -> MarkerAt {
    let without = ObjectModel::default();
    let model = objects.model_of(object).map_or(&without, |model| &**model);
    let found = model.find(object, name, permutations, &ORIGIN).into_iter().next();
    found.unwrap_or(MarkerAt { object, marker: None, node: 0, local: IDENTITY_TRANSFORM, follow: Follow::Node })
}

impl StartedEffects {
    /// Opens every effect that an object of `objects` can start and everything
    /// nested in it, once per tag. `placed`: scenario effects with no object.
    pub fn new(objects: &LevelObjects, carried: &CarriedThings, placed: &[PlacedEffect], tags: &Tags) -> Self {
        let mut started = Self::default();
        let mut opened = BTreeSet::new();
        let every: Vec<ObjectIndex> = objects.iter().map(|(index, _)| index).collect();
        started.attach(objects, &every, carried, tags, &mut opened);
        for (number, effect) in (0..).zip(placed) {
            if let Some(tag) = started.open(&effect.effect, tags, &mut opened) {
                started.placed.push((number, tag, effect.clone()));
            }
        }
        started
    }

    /// `effect` and what its parts start, read again if the tag has changed
    /// since `done` was empty.
    fn open(&mut self, effect: &TagReference, tags: &Tags, done: &mut BTreeSet<String>) -> Option<Arc<Opened>> {
        let key = key_of(effect);
        if !done.insert(key.clone()) {
            return self.library.get(&key).cloned();
        }
        let Some((definition, setup)) = tags.noted(tags.runtime::<EffectDefinition>(effect, &()))
            .and_then(|definition| tags.noted(tags.runtime::<EffectSetup>(effect, &())).map(|setup| (definition, setup)))
        else {
            self.library.remove(&key);
            return None;
        };
        let known = self.library.get(&key);
        let known = known.filter(|known| Arc::ptr_eq(&known.definition, &definition) && Arc::ptr_eq(&known.setup, &setup)).cloned();
        let opened = known.unwrap_or_else(|| {
            Arc::new(Opened {
                draws: Arc::new(EffectDraws::of(&definition, &setup)),
                name: strip_tag_extension(&definition.tag.path, &["effect"]),
                unnamed: false,
                definition,
                setup,
            })
        });
        // In the library before its parts are looked at: effects may name each
        // other in a circle.
        self.library.insert(key, Arc::clone(&opened));
        let nested = GameRules::of(Some(opened.definition.game)).effects.parts_play_effects;
        for part in opened.definition.events.iter().flat_map(|event| &event.parts) {
            if nested && let EffectPartKind::Effect(tag) = &part.kind {
                self.open(tag, tags, done);
            }
            if let EffectPartKind::Projectile(projectile) = &part.kind {
                for attached in projectile.attached.iter().filter(|attached| is_effect(&attached.tag)) {
                    self.open(&attached.tag, tags, done);
                }
                self.open_body(projectile, tags);
            }
        }
        // Halo CE's particles start one where they hit and where they die.
        for particle in opened.definition.events.iter().flat_map(|event| &event.ce_particles) {
            for effect in [&particle.particle.collision_effect, &particle.particle.death_effect].into_iter().flatten() {
                self.open(effect, tags, done);
            }
        }
        Some(opened)
    }

    fn open_body(&mut self, projectile: &ProjectileDefinition, tags: &Tags) {
        let key = key_of(&projectile.tag);
        let Some(definition) = EffectDefinition::of_projectile(projectile, tags) else {
            self.bodies.remove(&key);
            return;
        };
        let setup = EffectSetup::default();
        let draws = Arc::new(EffectDraws::of(&definition, &setup));
        let body = Opened { definition: Arc::new(definition), setup: Arc::new(setup), draws, name: String::new(), unnamed: true };
        self.bodies.insert(key, Arc::new(body));
    }

    /// Hangs up what the objects of `family` can start.
    fn attach(&mut self, objects: &LevelObjects, family: &[ObjectIndex], carried: &CarriedThings, tags: &Tags, done: &mut BTreeSet<String>) {
        let mut children: BTreeMap<ObjectIndex, Vec<ObjectIndex>> = BTreeMap::new();
        for (index, object) in objects.iter() {
            if let Some(parent) = object.parent {
                children.entry(parent).or_default().push(index);
            }
        }
        for effect in &carried.effects {
            let Some(opened) = self.open(&effect.definition.tag, tags, done) else { continue };
            let CarriedSource::Attachment { index } = effect.source else { continue };
            let named = |object: ObjectIndex| -> Option<&ObjectAttachment> {
                let attachments = &objects.definition_of(object)?.attachments;
                attachments.iter().find(|attachment| attachment.index == index && key_of(&attachment.tag) == key_of(&effect.definition.tag))
            };
            // Its place says where it hangs, and not of what name: a marker the
            // model lacks is the origin there.
            let below = children.get(&effect.at.object).into_iter().flatten().copied();
            let found = std::iter::once(effect.at.object).chain(below).find_map(|object| Some((object, named(object)?)));
            let [primary, secondary] = opened.setup.scales;
            let scales = Scales {
                primary: if primary.is_none() { effect.scales.primary } else { primary },
                secondary: if secondary.is_none() { effect.scales.secondary } else { secondary },
            };
            self.hangers.push(Hanger {
                wearer: found.map_or(effect.at.object, |(object, _)| object),
                at: effect.at,
                marker: found.map(|(_, attachment)| attachment.marker.as_str()).unwrap_or_default().into(),
                opened,
                scales,
                change_color: effect.change_color,
                policy: effect.policy,
                trigger: EffectTrigger::Attachment,
                hung: Hung::Attachment { forced: found.is_some_and(|(_, attachment)| attachment.force_on) },
                slot: u32::from(index),
                fresh: true,
                run: None,
                marked: false,
                leaving: false,
                gone: false,
            });
        }
        for &object in family {
            let (Some(made), Some(definition)) = (objects.get(object), objects.definition_of(object)) else { continue };
            if matches!(made.origin, ObjectOrigin::Sky { .. }) {
                continue;
            }
            let hanger = |opened: Arc<Opened>, marker: &str, function: FunctionName, trigger: EffectTrigger, hung: Hung, slot: u32| Hanger {
                wearer: object,
                at: marker_or_origin(objects, object, marker),
                marker: marker.into(),
                opened,
                scales: Scales { primary: function, secondary: FunctionName::NONE },
                change_color: None,
                policy: AttachmentPolicy::default(),
                trigger,
                hung,
                slot,
                fresh: true,
                run: None,
                marked: false,
                leaving: false,
                gone: false,
            };
            if let Some(opened) = definition.effects.created().and_then(|effect| self.open(effect, tags, done)) {
                self.hangers.push(hanger(opened, "", FunctionName::NONE, EffectTrigger::Named, Hung::Creation, CREATION_SLOT));
            }
            // An opened object also exposes its event effects as manual
            // switches, independent of shots or other object events.
            let alone = objects.get(made.root).is_some_and(|root| root.origin == ObjectOrigin::Opened);
            let named = if alone || matches!(&definition.role, ObjectRole::Weapon(_)) { definition.effects.events(tags) } else { Arc::from([]) };
            for (slot, event) in (EVENT_SLOTS..).zip(named.iter()).filter(|_| alone) {
                if let Some(opened) = self.open(&event.effect, tags, done) {
                    // `looping effect` and its like go on until they are
                    // switched off.
                    let hung = Hung::Switch { looping: event.name.split(':').next().is_some_and(|field| field.contains("looping")) };
                    self.hangers.push(hanger(opened, &event.marker, event.function, event.trigger, hung, slot));
                }
            }
            if let ObjectRole::Device(device) = &definition.role {
                let mut motion = Vec::new();
                for (edge, effect) in &device.effects {
                    motion.extend(self.open(effect, tags, done).map(|opened| (*edge, opened)));
                }
                let mut power = Vec::new();
                for (edge, effect) in &device.power_effects {
                    power.extend(self.open(effect, tags, done).map(|opened| (*edge, opened)));
                }
                let delay = device.delay_effect.as_ref().and_then(|effect| self.open(effect, tags, done));
                self.devices.push(DeviceWatch {
                    object,
                    at: marker_or_origin(objects, object, ""),
                    definition: Arc::clone(device),
                    motion,
                    power,
                    delay,
                    reported_delay: None,
                    before: None,
                    velocity: 0.0,
                    rising: false,
                });
            }
            if let Some(shield) = definition.shield.as_ref().filter(|shield| shield.effects.iter().any(Option::is_some)) {
                let effects = [ShieldEvent::Depleted, ShieldEvent::Recharging, ShieldEvent::Precharge].map(|event| {
                    let effect = shield.effect(event)?;
                    let opened = self.open(effect, tags, done)?;
                    let beside = named.iter().find(|switch| switch.trigger == EffectTrigger::Shield(event) && same_effect(&switch.effect, effect));
                    let marker = beside.map(|switch| switch.marker.as_str()).unwrap_or_default();
                    Some(ShieldCue { opened, place: marker_or_origin(objects, object, marker), marker: Arc::from(marker) })
                });
                self.shields.push(ShieldWatch { object, effects, state: None });
            }
            if let ObjectRole::Weapon(weapon) = &definition.role {
                self.watch_weapon_tags(objects, object, weapon, &named, tags, done);
            }
        }
    }

    /// Open the tags selected by the shot producer, including effects that
    /// only make a sound and have no preview switch.
    fn watch_weapon_tags(
        &mut self, objects: &LevelObjects, object: ObjectIndex, weapon: &WeaponDefinition,
        named: &[EventEffect], tags: &Tags, done: &mut BTreeSet<String>,
    ) {
        let mut cues = Vec::<WeaponCue>::new();
        for (barrel, authored) in (0..=u8::MAX).zip(&weapon.triggers) {
            for (slot, (_, effect)) in (0..=u8::MAX).zip(&authored.effects) {
                let Some(effect) = effect.as_ref().filter(|effect| is_effect(effect)) else { continue };
                if cues.iter().any(|cue| same_effect(&cue.opened.definition.tag, effect)) {
                    continue;
                }
                let Some(opened) = self.open(effect, tags, done) else { continue };
                let info = named.iter().find(|event| {
                    matches!(event.trigger, EffectTrigger::Fire { .. }) && same_effect(&event.effect, effect)
                });
                let trigger = info.map_or(EffectTrigger::Fire { barrel, slot }, |event| event.trigger);
                let marker = info.map_or("", |event| event.marker.as_str()).into();
                let slot = WEAPON_SLOTS + ((u32::from(barrel) << 8) | u32::from(slot));
                cues.push(WeaponCue { opened, marker, trigger, slot });
            }
        }
        if !cues.is_empty() {
            // CE's model-less vehicle gun runs its effect on the vehicle's
            // markers. A weapon extending its parent also uses the holder.
            let on_parent = weapon.extension_of_parent || (objects.game == GameId::HaloCe && objects.model_of(object).is_none());
            let host = objects.get(object).and_then(|row| row.parent).filter(|_| on_parent).unwrap_or(object);
            self.weapons.push(WeaponWatch { object, host, cues, reported: None });
        }
    }

    /// The effects of `family`'s objects end, and those they have now start.
    /// A tag that changed is read again.
    pub(crate) fn replace(&mut self, objects: &LevelObjects, family: &[ObjectIndex], carried: &CarriedThings, tags: &Tags) {
        let at = self.last.map_or(0.0, |last| last.to);
        self.hangers.retain(|hanger| !family.contains(&hanger.wearer));
        self.devices.retain(|device| !family.contains(&device.object));
        self.shields.retain(|shield| !family.contains(&shield.object));
        self.weapons.retain(|weapon| !family.contains(&weapon.object));
        for run in &mut self.runs {
            if run.effect.owner.is_some_and(|owner| family.contains(&owner)) {
                run.stop(at);
            }
        }
        self.attach(objects, family, carried, tags, &mut BTreeSet::new());
    }

    /// The objects of `changed` draw other permutations now: the effects of
    /// their attachments find their markers and locations again, and run on
    /// (`attachments_model_state_changed` gives each attached effect
    /// `effect_refresh_locations`, Halo 3 Sapien 0x14094EA00 to 0x1404FA190,
    /// which builds its locations anew). Other effects keep theirs.
    pub(crate) fn follow(&mut self, states: &ObjectStates, changed: &[ObjectIndex]) {
        let mut moved = Vec::new();
        for hanger in self.hangers.iter_mut().filter(|hanger| matches!(hanger.hung, Hung::Attachment { .. })) {
            let object = hanger.at.object;
            if !changed.contains(&object) || object.at() >= states.len() {
                continue;
            }
            hanger.at = find_marker_or_origin(states.objects(), object, &hanger.marker, &states.row(object).permutations);
            moved.extend(hanger.run.map(|run| (run, hanger.at)));
        }
        for (id, at) in moved {
            if let Some(run) = self.run_mut(id) {
                run.effect.host = EffectHost::Object(at);
                run.places = None;
            }
        }
    }

    /// What tells a part whether it is under water.
    pub(crate) fn set_surroundings(&mut self, around: Arc<dyn Surroundings>) {
        self.around = Some(around);
    }

    /// The clusters that are active for any view of a level; `None`, as in an
    /// object preview, leaves every object active. The attached effects of an
    /// object outside them stop, and begin anew when it is active again.
    pub fn set_active_clusters(&mut self, clusters: Option<&[ClusterReference]>) {
        match clusters {
            Some(clusters) => self.active.set(clusters),
            None => self.active.clear(),
        }
    }

    /// Halo CE and Halo 2: the clusters of a level in the stored PVS of any
    /// view; `None`: all of them. An effect elsewhere sleeps: an attached one
    /// makes nothing until it is back in them, though its time goes on, and any
    /// other is over (Halo CE Sapien 0x4D4D30, Halo 2 Sapien 0x7014C0). What
    /// either made before lives on.
    pub fn set_awake_clusters(&mut self, clusters: Option<&[ClusterReference]>) {
        self.awake.set_level(clusters);
    }

    /// Halo 2: the clusters that own a sky the views see. An effect on an object
    /// there never sleeps (0x7014C0), and its places go with that sky
    /// (0x6FB990, 0x6FE300).
    pub fn set_owned_skies(&mut self, skies: OwnedSkies) {
        self.skies = skies;
    }

    /// What [`Self::set_owned_skies`] was given last.
    pub fn owned_skies(&self) -> &OwnedSkies {
        &self.skies
    }

    /// Whether the views' clusters leave an effect in `cluster` awake.
    pub fn awake_in(&self, cluster: ClusterReference) -> bool {
        self.awake.admits(Some(cluster))
    }

    /// Whether the views' clusters put `id` to sleep in the last step.
    pub(crate) fn is_asleep(&self, id: RunId) -> bool {
        self.run(id).is_some_and(|run| run.asleep)
    }

    /// The mask of [`Self::set_active_clusters`], which is the views' PVS too.
    pub(crate) fn active_clusters(&self) -> &ActiveClusters {
        &self.active
    }

    /// Root objects whose activity their own cluster does not tell
    /// ([`always_active_roots`](crate::visibility::visibility_doors_level::always_active_roots)).
    pub fn set_always_active(&mut self, roots: BTreeSet<ObjectIndex>) {
        self.always_active = roots;
    }

    /// Whether `run` is in no view's PVS: `effect_update_visibility` then marks
    /// it invisible, and `effects_submit_cheap_attachments` passes over it, with
    /// its cheap emitters, cheap lights, camouflage and shields, and an effect
    /// that does not loop is deleted (Halo 3 Sapien 0x1404FB1C0, Reach
    /// 0x1405C49D0, 0x1405C84B0, Halo 4 0x140653A90, 0x140648D50).
    pub fn hides(&self, run: &StartedEffect, states: &ObjectStates) -> bool {
        if self.active.admits_all() || run.definition.flags.through_walls {
            return false;
        }
        let at = |frame: &[f32; 12]| {
            self.around.as_ref().map_or(PartLocation::Unknown, |around| PartLocation::found(around.cluster([frame[9], frame[10], frame[11]])))
        };
        let location = match &run.host {
            EffectHost::Object(on) => self.location_on(on.object, states),
            EffectHost::World { cluster: Some(cluster), .. } => PartLocation::Cluster(*cluster),
            EffectHost::World { frame, cluster: None } => at(frame),
            EffectHost::Flight { projectile } => self.flights.get(projectile).map_or(PartLocation::Unknown, at),
        };
        !self.active.admits_location(location)
    }

    /// Where the light volumes, beams and contrails of an effect on `object`
    /// stand for the PVS. Their submits ask whether the effect runs and never
    /// whether it is hidden (Reach 0x1405BFEB0), and an effect runs while its
    /// root is active: those of a root that is active out of its own cluster's
    /// PVS have nothing to test.
    pub(crate) fn strip_location(&self, object: ObjectIndex, states: &ObjectStates) -> PartLocation {
        let root = states.objects().get(object).map_or(object, |placed| placed.root);
        if self.always_active.contains(&root) { PartLocation::Unknown } else { self.location_on(object, states) }
    }

    pub fn set_portals(&mut self, portals: Arc<PortalGraph>) {
        self.portals = Some(portals);
    }

    /// Where an effect on `object` stands: at its root's location and, where
    /// that cluster is not active, in the first active one of those the root
    /// reaches (Halo 3 Sapien 0x1404F6DA0, ODST 0x14055E890, Reach 0x1405C0130).
    pub fn location_on(&self, object: ObjectIndex, states: &ObjectStates) -> PartLocation {
        let own = states.effect_location(object);
        let PartLocation::Cluster(cluster) = own else { return own };
        if self.active.admits(Some(cluster)) {
            return own;
        }
        let root = states.objects().get(object).map_or(object, |placed| placed.root);
        let reached = self.reached(states, root, cluster).into_iter().find(|&reached| self.active.admits(Some(reached)));
        reached.map_or(own, PartLocation::Cluster)
    }

    /// The clusters that `root`, which stands in `start`, is listed in.
    fn reached(&self, states: &ObjectStates, root: ObjectIndex, start: ClusterReference) -> Vec<ClusterReference> {
        let Some(portals) = self.portals.as_deref() else { return Vec::new() };
        let casts = casts_lightmap_shadow(states.objects(), root);
        object_clusters_in_sphere(portals, start, states.attached_sphere(root), casts, MAXIMUM_CLUSTERS_PER_OBJECT)
    }

    /// Whether the object that `hanger` hangs on is active: the root's own
    /// cluster is (`object_should_be_active`: Halo 3 Sapien 0x1409578B0, ODST
    /// 0x1409F3880, Reach 0x14108E3E0, Halo 4 0x14121EFC0, Halo 2 Anniversary
    /// 0x1411DB560), one in no cluster never. Scenery with `use complex
    /// activation` is as soon as any cluster it reaches is (ODST 0x140A69010).
    ///
    /// Other rules hold for a sky and for sound scenery, which is active in
    /// every cluster it is heard in: they count as active here. So does what
    /// flies in a flock, whose row does not follow it.
    fn is_active(&self, hanger: &Hanger, states: &ObjectStates) -> bool {
        if self.active.admits_all() || hanger.opened.definition.flags.on_hidden_objects {
            return true;
        }
        let objects = states.objects();
        let root = objects.get(hanger.at.object).map_or(hanger.at.object, |object| object.root);
        let own_rule = self.always_active.contains(&root)
            || objects.get(root).is_none_or(|object| {
                matches!(object.origin, ObjectOrigin::Sky { .. } | ObjectOrigin::Made | ObjectOrigin::Opened) || object.kind == ObjectType::SoundScenery
            });
        let cluster = states.row(root).cluster;
        own_rule || self.active.admits(cluster)
            || objects.definition_of(root).is_some_and(|definition| definition.complex_activation)
                && cluster.is_some_and(|start| self.reached(states, root, start).into_iter().any(|reached| self.active.admits(Some(reached))))
    }

    /// Every effect that can start, and what every projectile that can fly
    /// carries, each once and always in the same order.
    pub(crate) fn opened(&self) -> impl Iterator<Item = &Arc<EffectDefinition>> {
        self.library.values().chain(self.bodies.values()).map(|opened| &opened.definition)
    }

    /// After [`ObjectStates::step`]: starts and stops what the objects say, and
    /// works out what every run did since the last step. A clock set back opens
    /// the world anew.
    pub fn step(&mut self, states: &ObjectStates, moment: &ObjectMoment<'_>) {
        self.events.clear();
        self.onsets.clear();
        if self.last.is_some_and(|last| moment.time < last.to) {
            self.start_over(moment);
        }
        let range = Range::of(moment, self.last.map(|last| last.to));
        if range.first {
            for (number, opened, effect) in std::mem::take(&mut self.placed) {
                let host = EffectHost::World { frame: effect.frame, cluster: effect.cluster };
                let start = Start::once(&opened, host, EffectTrigger::Attachment, effect.placement, range.to - PRE_ROLL);
                self.begin(Start { looping: true, placed: Some(number), ..start });
                self.placed.push((number, opened, effect));
            }
        }
        let mut hangers = std::mem::take(&mut self.hangers);
        for hanger in &mut hangers {
            self.hold(hanger, states, &range);
        }
        self.hangers = hangers;
        self.watch_devices(states, moment, &range);
        self.watch_shields(states, &range);
        self.watch_weapons(states, &range);
        self.report(states, &range);
        self.last = Some(range);
        self.runs.retain(|run| run.over.is_none_or(|over| range.to - over < KEPT));
        self.settle();
    }

    /// What was found becomes the step's events. What happens at one time
    /// keeps the order it was found in.
    fn settle(&mut self) {
        self.found.sort_by(|(a, _), (b, _)| a.total_cmp(b));
        self.events.extend(self.found.drain(..).map(|(_, event)| event));
    }

    /// Puts the projectiles in flight where they are at the end of the step,
    /// and takes up what they carry since. One that is gone leaves its last
    /// place to what is still there of its effects.
    pub(super) fn fly(&mut self, flights: BTreeMap<u32, [f32; 12]>, states: &ObjectStates) {
        let followed: BTreeSet<_> = self.runs.iter().filter_map(|run| match run.effect.host {
            EffectHost::Flight { projectile } => Some(projectile),
            EffectHost::World { .. } | EffectHost::Object(_) => None,
        }).collect();
        self.flights.retain(|flight, _| followed.contains(flight));
        self.flights.extend(flights);
        let Some(last) = self.last else { return };
        if self.runs.iter().all(|run| {
            run.over.is_some() || (run.reported.is_some() && run.effect.ended.is_none_or(|ended| last.to < ended))
        }) {
            return;
        }
        self.report(states, &Range { from: last.to, jumped: false, ..last });
        self.settle();
        self.events.sort_by(|a, b| a.at.as_ticks().total_cmp(&b.at.as_ticks()));
    }

    /// Ends all there is, as if no step had been.
    fn start_over(&mut self, moment: &ObjectMoment<'_>) {
        let range = Range::of(moment, None);
        let last = self.last.take().map_or(moment.time, |last| last.to);
        for mut run in std::mem::take(&mut self.runs) {
            if run.over.is_none() && run.reported.is_some() {
                run.leave(last, range.from, &range, &mut self.found);
            }
        }
        for hanger in &mut self.hangers {
            hanger.reset();
        }
        for device in &mut self.devices {
            (device.before, device.velocity, device.rising) = (None, 0.0, false);
            device.reported_delay = None;
        }
        for shield in &mut self.shields {
            shield.state = None;
        }
        for weapon in &mut self.weapons {
            weapon.reported = None;
        }
        self.starts.clear();
        self.flights.clear();
    }

    pub fn iter(&self) -> impl Iterator<Item = &StartedEffect> {
        self.runs.iter().map(|run| &run.effect)
    }

    pub fn get(&self, id: RunId) -> Option<&StartedEffect> {
        self.run(id).map(|run| &run.effect)
    }

    /// What the systems of `id` with `use synchronized random seed` start their
    /// streams from ([`synchronized_value`]).
    pub(crate) fn synchronized_value(&self, id: RunId) -> u32 {
        self.run(id).map_or(0, |run| synchronized_value(run.opened.setup.fixed_seed, run.effect.times.seed()))
    }

    /// Whether an attachment of an object made `id`, and not a shot, a device
    /// or a hand, whatever it stands on.
    pub(in crate::effects) fn is_attached(&self, id: RunId) -> bool {
        self.run(id).is_some_and(|run| run.attached)
    }

    fn run(&self, id: RunId) -> Option<&Run> {
        let at = self.runs.binary_search_by_key(&id, |run| run.effect.id).ok()?;
        self.runs.get(at)
    }

    fn run_mut(&mut self, id: RunId) -> Option<&mut Run> {
        let at = self.runs.binary_search_by_key(&id, |run| run.effect.id).ok()?;
        self.runs.get_mut(at)
    }

    /// Plays `effect` through at time `at`: by hand, a shot, a device's edge.
    /// `None` for one that the load did not open.
    ///
    /// Made at a point of the world, one that runs nearer than `continue if
    /// within` goes on in its place, and one nearer than `restart if within`
    /// ends (Halo 3 0x1404FAC70, ODST 0x140562890, Halo 4 0x1406520C0); on an
    /// object neither distance is asked.
    pub fn play(&mut self, effect: &TagReference, host: EffectHost, trigger: EffectTrigger, scales: Scales, at: f64) -> Option<RunId> {
        self.play_with(effect, host, trigger, scales, None, at)
    }

    /// A particle's effect starts with its impact as the primary input and no
    /// secondary input, including the parts the classic simulator doesn't draw.
    pub(in crate::effects) fn play_particle(&mut self, effect: &TagReference, host: EffectHost, impact: f32, at: f64) -> Option<RunId> {
        self.play_with(effect, host, EffectTrigger::Named, UNSCALED, Some([impact, 0.0]), at)
    }

    fn play_with(
        &mut self, effect: &TagReference, host: EffectHost, trigger: EffectTrigger, scales: Scales, inputs: Option<[f32; 2]>, at: f64,
    ) -> Option<RunId> {
        let opened = Arc::clone(self.library.get(&key_of(effect))?);
        if let EffectHost::World { frame, .. } = &host {
            let place = [frame[9], frame[10], frame[11]];
            if let Some(near) = self.near(&opened, place, opened.setup.continue_within, at) {
                return Some(near);
            }
            if let Some(near) = self.near(&opened, place, opened.setup.restart_within, at) {
                self.stop(near, at);
            }
        }
        // Halo 4's `force looping`; Halo CE loops only what is attached.
        let looping = opened.definition.flags.loops && opened.definition.game != GameId::HaloCe;
        Some(self.begin(Start { scales, inputs, looping, ..Start::once(&opened, host, trigger, PLAYED_SLOT, at) }))
    }

    /// A run of `opened` in the world nearer to `place` than `within`.
    fn near(&self, opened: &Arc<Opened>, place: [f32; 3], within: f32, at: f64) -> Option<RunId> {
        let is_near = |run: &&Run| {
            let EffectHost::World { frame, .. } = &run.effect.host else { return false };
            Arc::ptr_eq(&run.opened, opened)
                && run.effect.ended.is_none_or(|ended| at < ended)
                && length(minus([frame[9], frame[10], frame[11]], place)) < within
        };
        if within > 0.0 { self.runs.iter().find(is_near).map(|run| run.effect.id) } else { None }
    }

    pub fn stop(&mut self, id: RunId, at: f64) {
        if let Some(run) = self.run_mut(id) {
            run.stop(at);
        }
    }

    /// What happened in the last step, in time order: [`StepEventKind::EffectStarted`]
    /// as an effect is made (no part has that number) and then for each of an
    /// event's `parts` that is made as the event begins, just before its
    /// `EffectEventEntered`; `EffectEventExited`, `EffectScaled` and
    /// `EffectEnded`; a device's edges. `event` and `part` are the tag's
    /// numbers. An event without an owner is a [`PlacedEffect`]'s, or of what
    /// flies off: [`Self::get`] of its `instance` tells.
    pub fn events(&self) -> &[StepEvent] {
        &self.events
    }

    /// The events that began in the last step, run by run. Of a run that is
    /// older than the world's first step, or older than a jump of the clock,
    /// they are those of the last six seconds.
    pub(crate) fn onsets(&self) -> &[Onset] {
        &self.onsets
    }

    /// Every part of an event that has begun, at each of its places, by key:
    /// those whose conditions held as the event last began. An event that is
    /// through is still there, and so is a run that ended, for a while:
    /// [`PartAt::age`] tells.
    pub(crate) fn parts(&self) -> impl Iterator<Item = PartAt<'_>> {
        self.runs.iter().flat_map(|run| run.made.iter().enumerate().flat_map(move |(event, made)| run.parts_of(event, made)))
    }

    /// The parts that `onset` made.
    pub(crate) fn parts_at<'a>(&'a self, onset: &'a Onset) -> impl Iterator<Item = PartAt<'a>> {
        let event = onset.event;
        self.run(onset.run).and_then(|run| onset.made.as_ref().or_else(|| run.made.get(event)).map(|made| (run, made)))
            .into_iter().flat_map(move |(run, made)| run.parts_of(event, made))
    }

    /// The places of location `location` of a run, in the order of their
    /// markers: what has a location and is no [`EffectPart`].
    pub(crate) fn places(&self, id: RunId, location: u16) -> &[PlaceAt] {
        self.run(id).map(|run| run.places_at(location)).unwrap_or_default()
    }

    /// The markers location `location` of a run is placed at, those on an
    /// object.
    pub fn location_markers(&self, id: RunId, location: u16) -> Vec<MarkerAt> {
        self.places(id, location).iter().filter_map(PlaceAt::marker).copied().collect()
    }

    /// Where a place of `run` is now.
    pub(crate) fn frame(&self, run: &StartedEffect, place: &PlaceAt, states: &ObjectStates) -> [f32; 12] {
        frame_of(&run.host, place, &self.flights, states, &self.skies)
    }

    /// What `part` is worked out by, now.
    pub(crate) fn now<'s>(&self, part: &PartAt<'_>, states: &'s ObjectStates) -> CarriedNow<'s> {
        let object = part.place.marker().map(|at| at.object);
        let functions = object.map_or(FunctionsAt::EMPTY, |object| states.functions(object));
        let (scales, change_color) = read_inputs(part.run.scales, part.inputs, part.change_color, object, functions, states);
        let time = states.time();
        CarriedNow {
            object,
            frame: part.left.unwrap_or_else(|| self.frame(part.run, &part.place, states)),
            functions,
            change_color,
            scales,
            time,
            age: part.since_begun(time).unwrap_or_default() as f32,
            made_by_effect: true,
        }
    }

    /// The scales and tint shared by the CE sprites and the parts stepped
    /// separately from them.
    pub(in crate::effects) fn inputs_of(&self, effect: &StartedEffect, states: &ObjectStates) -> ([FunctionValue; 2], Option<[f32; 3]>) {
        let object = match &effect.host {
            EffectHost::Object(at) => Some(at.object),
            EffectHost::World { .. } | EffectHost::Flight { .. } => None,
        };
        let run = self.run(effect.id);
        let functions = object.map_or(FunctionsAt::EMPTY, |object| states.functions(object));
        read_inputs(effect.scales, run.and_then(|run| run.inputs), run.and_then(|run| run.change_color), object, functions, states)
    }

    /// Whether an event is still to begin or to end that shows, sounds or makes
    /// anything. What changes with the age of a running event is the business
    /// of what it made.
    pub(crate) fn moves(&self) -> bool {
        self.runs.iter().any(|run| {
            let effect = &run.effect;
            effect.ended.is_none() && (effect.times.switches() || run.makes_anew())
        })
    }

    /// What `projectile` carries starts with it: its effects, and the rest of
    /// it. Of its attachments those without a function; a projectile that flies
    /// answers none.
    pub(super) fn launch(&mut self, projectile: &ProjectileDefinition, flight: u32, at: f64) -> Vec<RunId> {
        let mut runs = Vec::new();
        let host = EffectHost::Flight { projectile: flight };
        for attached in projectile.attached.iter().filter(|attached| is_effect(&attached.tag) && attached.primary_scale.is_none()) {
            if let Some(opened) = self.library.get(&key_of(&attached.tag)).cloned() {
                let start = Start::once(&opened, host.clone(), EffectTrigger::Attachment, FLIGHT_SLOTS | u32::from(attached.index), at);
                runs.push(self.begin(Start { looping: true, attached: true, ..start }));
            }
        }
        if let Some(body) = self.bodies.get(&key_of(&projectile.tag)).cloned() {
            runs.push(self.begin(Start::once(&body, host, EffectTrigger::Attachment, BODY_SLOT, at)));
        }
        runs
    }

    /// `velocity orientation (yaw, pitch)` of `part`, in radians: where what it
    /// lets go flies, in its own frame.
    pub(crate) fn aim(&self, part: &PartAt<'_>) -> [f32; 2] {
        let Some(run) = self.run(part.run.id) else { return [0.0; 2] };
        let aims = &run.opened.setup.aims;
        let aim = aims.iter().find(|(at, _)| usize::from(at.0) == part.event && at.1 == part.part.index && !part.part.is_system());
        aim.map_or([0.0; 2], |(_, aim)| *aim)
    }

    fn begin(&mut self, start: Start<'_>) -> RunId {
        let Start { opened, host, owner, marker, scales, inputs, change_color, policy, trigger, slot, began, looping, marked, attached, depth, placed } =
            start;
        let (object, on) = match &host {
            EffectHost::Object(at) => (Some(at.object), at.marker.unwrap_or(u16::MAX)),
            EffectHost::World { .. } | EffectHost::Flight { .. } => (None, u16::MAX),
        };
        let definition = Arc::clone(&opened.definition);
        let starts = self.starts.entry((object, slot, on)).or_default();
        let seed = effect_seed(definition.game, opened.setup.fixed_seed, object, slot, on, *starts);
        *starts = starts.wrapping_add(1);
        let times = if looping { EffectTimes::looping(&opened.draws, seed, marked) } else { EffectTimes::once(&opened.draws, seed) };
        let id = RunId(self.next);
        self.next += 1;
        self.runs.push(Run {
            made: vec![Made::default(); definition.events.len()],
            effect: StartedEffect { id, definition, host, owner, scales, policy, trigger, times, began, ended: None, first_pass: true, placed },
            opened: Arc::clone(opened),
            marker,
            inputs,
            change_color,
            slot,
            attached,
            asleep: false,
            loops: looping,
            depth,
            places: None,
            reported: None,
            scale: 1.0,
            over: None,
        });
        id
    }

    /// Starts and stops the effect of `hanger` by what its object says now.
    fn hold(&mut self, hanger: &mut Hanger, states: &ObjectStates, range: &Range) {
        // `object_deactivate` stops an object's attached effects and
        // `object_activate` starts them again: as new effects, which draw their
        // own numbers and play their first events once more. What the old one
        // let go of lives out its time.
        let sleeps = matches!(hanger.hung, Hung::Attachment { .. }) && !self.is_active(hanger, states);
        if sleeps || !states.row(hanger.at.object).shown {
            if let Some(run) = hanger.run {
                self.stop(run, range.from);
            }
            hanger.reset();
            return;
        }
        let fresh = std::mem::take(&mut hanger.fresh);
        let looping = match hanger.hung {
            Hung::Creation => {
                if fresh {
                    let began = if range.first { range.to - states.age(hanger.at.object) } else { range.from };
                    hanger.run = Some(self.start(hanger, began, false));
                }
                return;
            }
            Hung::Attachment { .. } => true,
            Hung::Switch { looping } => looping,
        };
        let value = states.function(hanger.at.object, hanger.scales.primary);
        let on = value.on || (hanger.hung == Hung::Attachment { forced: true } && value.value > 0.0);
        // Start watching a named function before its first transition. The
        // next ObjectFunctionState retains history for names already watched.
        let span = if hanger.scales.primary.is_none() {
            None
        } else {
            states.function_state(hanger.at.object).and_then(|state| state.last_on(hanger.scales.primary, range.to))
        };
        if hanger.opened.definition.game == GameId::HaloCe && looping {
            self.hold_halo1(hanger, on, fresh, states, range, span);
            return;
        }
        match (on, hanger.run) {
            (true, None) => {
                let began = came_on(hanger, fresh, states, range, span);
                hanger.run = Some(self.start(hanger, began, looping));
            }
            (false, Some(run)) => {
                hanger.run = None;
                self.stop(run, went_off(span, range));
            }
            (true, Some(_)) | (false, None) => {}
        }
    }

    /// Halo CE's: one effect for the object's life, which its function sends
    /// past its loop and lets begin again.
    fn hold_halo1(&mut self, hanger: &mut Hanger, on: bool, fresh: bool, states: &ObjectStates, range: &Range, span: Option<OnSpan>) {
        if hanger.gone {
            return;
        }
        let run = hanger.run.and_then(|id| self.run(id)).map(|run| (run.effect.id, run.effect.began, run.effect.ended));
        let live = run.filter(|(_, _, ended)| ended.is_none());
        match (on, live) {
            (true, None) => {
                let since = came_on(hanger, fresh, states, range, span);
                let through = run.and_then(|(_, _, ended)| ended).unwrap_or(f64::NEG_INFINITY);
                hanger.leaving = false;
                hanger.run = Some(self.start(hanger, since.max(through), true));
            }
            (true, Some((id, ..))) if hanger.leaving => {
                // One that was cut short plays on to its end first.
                if let Some(run) = self.run_mut(id).filter(|run| run.effect.times.stays_marked()) {
                    run.effect.times = run.effect.times.switched_off(None);
                    hanger.leaving = false;
                }
            }
            (false, Some((id, began, _))) if !hanger.leaving => {
                let off = went_off(span, range);
                if hanger.opened.definition.flags.deleted_when_inactive {
                    self.stop(id, off);
                    hanger.gone = true;
                } else if let Some(run) = self.run_mut(id) {
                    run.effect.times = run.effect.times.switched_off(Some((off - began).max(0.0)));
                    (hanger.leaving, hanger.marked) = (true, true);
                }
            }
            (true, Some(_)) | (false, _) => {}
        }
    }

    fn start(&mut self, hanger: &Hanger, began: f64, looping: bool) -> RunId {
        let host = EffectHost::Object(hanger.at);
        let start = Start::once(&hanger.opened, host, hanger.trigger, hanger.slot, began);
        self.begin(Start {
            owner: Some(hanger.wearer),
            marker: Arc::clone(&hanger.marker),
            scales: hanger.scales,
            change_color: hanger.change_color,
            policy: hanger.policy,
            looping,
            marked: hanger.marked,
            attached: matches!(hanger.hung, Hung::Attachment { .. }),
            ..start
        })
    }

    /// The edges of every device's motion and power, and the effects that hang
    /// on them, with its position as their A scale and its power as their B
    /// (Halo 4 0x140F2C790, Halo 2 Anniversary 0x140F2BCB0).
    fn watch_devices(&mut self, states: &ObjectStates, moment: &ObjectMoment<'_>, range: &Range) {
        let mut devices = std::mem::take(&mut self.devices);
        for device in &mut devices {
            let Some(now) = states.row(device.object).device else { continue };
            let inputs = Some([now.position, now.power]);
            let delay = states.device_delay_started(device.object).filter(|&at| {
                range.holds(at) && device.reported_delay != Some(at)
            });
            if let Some(at) = delay {
                device.reported_delay = Some(at);
                self.found.push((at, StepEvent { owner: Some(device.object), at: range.at(at), kind: StepEventKind::DeviceDelayStarted }));
                if let Some(opened) = &device.delay {
                    let start = Start::once(opened, EffectHost::Object(device.at), EffectTrigger::Named, DEVICE_SLOTS + 32, at);
                    self.begin(Start { inputs, ..start });
                }
            }
            if moment.dt <= 0.0 && !range.first {
                continue;
            }
            // A gear turns in a circle; the way it goes is its power's.
            let velocity = |before: &DeviceRest| match device.definition.gear {
                Some(gear) => gear.velocity(now.power),
                None => (now.position - before.position) / moment.dt.max(f32::EPSILON),
            };
            let before = device.before.replace(now);
            let Some(before) = before.filter(|_| !range.jumped) else {
                device.velocity = device.definition.gear.map_or(0.0, |gear| gear.velocity(now.power));
                device.rising = false;
                continue;
            };
            let velocity = velocity(&before);
            let old = std::mem::replace(&mut device.velocity, velocity);
            let mut event = |kind| self.found.push((range.from, StepEvent { owner: Some(device.object), at: range.at(range.from), kind }));
            let motion = device_motion_edge(old, velocity);
            if let Some(edge) = motion {
                event(StepEventKind::DeviceMotion { group: None, edge, position: now.position });
            }
            let rose = now.power > before.power;
            let was_rising = std::mem::replace(&mut device.rising, rose);
            let power = device_power_edge(before.power, now.power).filter(|_| !(rose && was_rising));
            if power.is_some() {
                event(StepEventKind::DevicePower { power: now.power });
            }
            for (slot, (edge, opened)) in (DEVICE_SLOTS..).zip(&device.motion) {
                if motion == Some(*edge) {
                    let start = Start::once(opened, EffectHost::Object(device.at), EffectTrigger::Device(*edge), slot, range.from);
                    self.begin(Start { inputs, ..start });
                }
            }
            for (slot, (edge, opened)) in (DEVICE_SLOTS + 16..).zip(&device.power) {
                if power == Some(*edge) {
                    let start = Start::once(opened, EffectHost::Object(device.at), EffectTrigger::Named, slot, range.from);
                    self.begin(Start { inputs, ..start });
                }
            }
        }
        self.devices = devices;
    }

    /// The effects a play of a shield makes: its own, and the recharge's and
    /// the warning's when the shield comes to them.
    fn watch_shields(&mut self, states: &ObjectStates, range: &Range) {
        let mut shields = std::mem::take(&mut self.shields);
        let earliest = if range.first || range.jumped { range.to - PRE_ROLL } else { range.from };
        for shield in &mut shields {
            let now = states.shield_state(shield.object).copied().filter(|now| now.play.at <= range.to).map(|mut now| {
                now.precharge_began = now.precharge_began.filter(|&at| at <= range.to);
                now.recharge_began = now.recharge_began.filter(|&at| at <= range.to);
                now
            });
            let before = std::mem::replace(&mut shield.state, now);
            let Some(now) = now else { continue };
            let before = before.filter(|before| before.play == now.play);
            let made = [
                (now.play.kind, before.is_none().then_some(now.play.at)),
                (ShieldEvent::Precharge, now.precharge_began.filter(|&at| now.play.kind != ShieldEvent::Precharge
                    && before.and_then(|before| before.precharge_began) != Some(at))),
                (ShieldEvent::Recharging, now.recharge_began.filter(|&at| now.play.kind != ShieldEvent::Recharging
                    && before.and_then(|before| before.recharge_began) != Some(at))),
            ];
            for (event, at) in made {
                let Some(at) = at.filter(|&at| earliest <= at) else { continue };
                let Some(ShieldCue { opened, place, marker }) = &shield.effects[event as usize] else { continue };
                let start = Start::once(opened, EffectHost::Object(*place), EffectTrigger::Shield(event), SHIELD_SLOTS + event as u32, at);
                self.begin(Start { marker: Arc::clone(marker), ..start });
            }
        }
        self.shields = shields;
    }

    fn watch_weapons(&mut self, states: &ObjectStates, range: &Range) {
        let mut weapons = std::mem::take(&mut self.weapons);
        for weapon in &mut weapons {
            let object = weapon.object;
            let shots = weapon.new_shots(states.weapon_effects(object), range);
            for (at, effect) in shots {
                let Some(cue) = weapon.cues.iter().find(|cue| same_effect(&cue.opened.definition.tag, effect)) else { continue };
                let permutations = &states.row(weapon.host).permutations;
                let marker = find_marker_or_origin(states.objects(), weapon.host, &cue.marker, permutations);
                let [primary, secondary] = cue.opened.setup.scales;
                let start = Start::once(&cue.opened, EffectHost::Object(marker), cue.trigger, cue.slot, *at);
                self.begin(Start {
                    owner: Some(object),
                    marker: Arc::clone(&cue.marker),
                    scales: Scales { primary, secondary },
                    ..start
                });
            }
        }
        self.weapons = weapons;
    }

    /// Brings every run to the end of the step, those too that one of them
    /// starts.
    fn report(&mut self, states: &ObjectStates, range: &Range) {
        let around = self.around.clone();
        let mut at = 0;
        while let Some(hidden) = self.runs.get(at).map(|run| run.over.is_none() && !run.loops && self.hides(&run.effect, states)) {
            let run = &mut self.runs[at];
            if run.over.is_none() {
                run.asleep = sleeps(&run.effect, (&self.awake, &self.skies), states, &self.flights, around.as_deref());
                // `effect_update` deletes an effect that does not loop as it is
                // hidden, one just made too, which has begun its first event by
                // then (Halo 3 Sapien 0x1404FB1C0 and the end of 0x1404F8380,
                // ODST 0x140562DF0, Reach 0x1405C49D0 after 0x1405C4210 in
                // 0x1405C1590, Halo 4 0x140653A90).
                if hidden || run.asleep && !run.attached && run.effect.placed.is_none() {
                    run.stop(range.from);
                }
                let mut report = Report {
                    range,
                    states,
                    around: around.as_deref(),
                    flights: &self.flights,
                    skies: &self.skies,
                    found: &mut self.found,
                    onsets: &mut self.onsets,
                    nested: Vec::new(),
                };
                run.report(&mut report);
                for (event, slot, began) in report.nested {
                    self.nest(at, event, slot, began);
                }
            }
            at += 1;
        }
    }

    /// The effect that part `slot` of event `event` names, at each place of
    /// the part: one that plays through beside the outer one.
    fn nest(&mut self, outer: usize, event: usize, slot: usize, began: f64) {
        let Some(outer) = self.runs.get(outer) else { return };
        let rules = GameRules::of(Some(outer.effect.definition.game)).effects;
        if outer.depth + 1 >= rules.deepest {
            return;
        }
        let Some(part) = outer.effect.definition.events.get(event).and_then(|event| event.parts.get(slot)) else { return };
        let EffectPartKind::Effect(tag) = &part.kind else { return };
        let Some(opened) = self.library.get(&key_of(tag)).cloned() else { return };
        let own = part_frame(&part.place);
        let seeded = Random::seeded(&[outer.slot, event as u32, slot as u32]).0;
        let hosts: Vec<EffectHost> = outer
            .places_at(part.location)
            .iter()
            .map(|place| match (place.holding(&own), &outer.effect.host) {
                (PlaceAt::Object(at), _) => EffectHost::Object(at),
                (PlaceAt::Host { .. }, EffectHost::Object(at)) => EffectHost::Object(*at),
                (PlaceAt::Host { local, follow }, EffectHost::World { frame, cluster }) => {
                    EffectHost::World { frame: on_host(frame, &local, follow), cluster: *cluster }
                }
                (PlaceAt::Host { .. }, EffectHost::Flight { projectile }) => EffectHost::Flight { projectile: *projectile },
            })
            .collect();
        let (owner, scales, inputs, change_color, policy) = (outer.effect.owner, outer.effect.scales, outer.inputs, outer.change_color, outer.effect.policy);
        let (trigger, depth, placed) = (outer.effect.trigger, outer.depth + 1, outer.effect.placed);
        for host in hosts {
            let start = Start::once(&opened, host, trigger, PART_SLOTS | seeded, began);
            self.begin(Start { owner, scales, inputs, change_color, policy, depth, placed, ..start });
        }
    }
}

fn read_inputs(
    scales: Scales, inputs: Option<[f32; 2]>, change_color: Option<u8>, object: Option<ObjectIndex>, functions: FunctionsAt<'_>, states: &ObjectStates,
) -> ([FunctionValue; 2], Option<[f32; 3]>) {
    let values = match inputs {
        Some(inputs) => inputs.map(|value| FunctionValue { value, on: true }),
        None => [scales.primary, scales.secondary].map(|name| functions.get(name)),
    };
    let color = object.zip(change_color).and_then(|(object, color)| states.row(object).change_colors.get(usize::from(color)).copied());
    (values, color)
}

/// Whether a Halo CE or Halo 2 effect stands where the PVS of no view reaches,
/// by the cluster of its location: that of its object's root, or its own. One
/// that is in no cluster sleeps too.
///
/// A Halo 2 effect on an object (its `+48h` is not NONE, 0x701538) whose location
/// is in a cluster that owns a visible sky is awake whatever the PVS
/// (0x70152C to 0x70153C).
fn sleeps(
    effect: &StartedEffect,
    (awake, skies): (&ActiveClusters, &OwnedSkies),
    states: &ObjectStates,
    flights: &BTreeMap<u32, [f32; 12]>,
    around: Option<&dyn Surroundings>,
) -> bool {
    if !matches!(effect.definition.game, GameId::HaloCe | GameId::Halo2) || awake.admits_all() {
        return false;
    }
    let found = |frame: &[f32; 12]| around.map_or(PartLocation::Unknown, |around| PartLocation::found(around.cluster([frame[9], frame[10], frame[11]])));
    let location = match &effect.host {
        EffectHost::Object(at) => states.effect_location(at.object),
        EffectHost::World { cluster: Some(cluster), .. } => PartLocation::Cluster(*cluster),
        EffectHost::World { frame, cluster: None } => found(frame),
        EffectHost::Flight { projectile } => flights.get(projectile).map_or(PartLocation::Unknown, found),
    };
    let on_object = matches!(effect.host, EffectHost::Object(_));
    if on_object && location.cluster().is_some_and(|cluster| skies.owns(cluster)) {
        return false;
    }
    !awake.admits_location(location)
}

/// What Halo 2 works out from an event for as long as that runs, and does not
/// make as it begins: particle systems (0x6FFEF0), lens flares, light volumes
/// and liquids (0x6FCDD0), and beams (0x6FCC20). They are back as soon as their
/// effect wakes.
fn is_held_halo2(part: &EffectPart) -> bool {
    match &part.kind {
        EffectPartKind::Volume(_) | EffectPartKind::Liquid(_) | EffectPartKind::Flare(_) => true,
        EffectPartKind::Trail(trail) => matches!(**trail, TrailDefinition::Halo2Beam(_)),
        _ => part.is_system(),
    }
}

/// When a hanger's function, on now, came on.
fn came_on(hanger: &Hanger, fresh: bool, states: &ObjectStates, range: &Range, span: Option<OnSpan>) -> f64 {
    let settled = range.to - PRE_ROLL;
    if matches!(hanger.hung, Hung::Switch { .. }) || (fresh && !range.first) {
        return if fresh && !range.first { range.from } else { range.to };
    }
    let name = hanger.scales.primary;
    if name.is_none() {
        return if range.first { settled } else { range.from };
    }
    let span = span.filter(|span| span.ends.is_none());
    if !range.first {
        // One that a panel moved tells nothing of when.
        return span.map(|span| span.begins).filter(|&begins| range.holds(begins)).unwrap_or(range.to);
    }
    let made = range.to - states.age(hanger.at.object);
    span.map(|span| span.begins).filter(|&begins| begins > made).map_or(settled, |begins| begins.max(settled))
}

/// When a hanger's function, off now, went off.
fn went_off(span: Option<OnSpan>, range: &Range) -> f64 {
    span.and_then(|span| span.ends).filter(|&ends| range.holds(ends)).unwrap_or(range.to)
}

impl WeaponWatch {
    fn new_shots<'a>(&mut self, shots: &'a [(f64, TagReference)], range: &Range) -> Vec<&'a (f64, TagReference)> {
        let previous = self.reported;
        let mut shots: Vec<_> = shots.iter().filter(|(at, _)| {
            range.holds_shot(*at) && previous.is_none_or(|(last, _)| last <= *at)
        }).collect();
        shots.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut duplicate = previous.map_or(0, |(_, count)| count);
        shots.retain(|(at, _)| {
            if previous.is_some_and(|(last, _)| last == *at) && duplicate > 0 {
                duplicate -= 1;
                return false;
            }
            let count = self.reported.filter(|(last, _)| *last == *at).map_or(1, |(_, count)| count + 1);
            self.reported = Some((*at, count));
            true
        });
        shots
    }
}

/// Where a place of an effect on `host` is. Halo 2 carries that of an effect on
/// an object along with the sky that the effect's cluster owns, by the object's
/// own position and not its root's: when it builds the location (0x6FB990) and
/// whenever it asks for the marker (0x6FE300), both through 0x81DA20.
fn frame_of(
    host: &EffectHost, place: &PlaceAt, flights: &BTreeMap<u32, [f32; 12]>, states: &ObjectStates, skies: &OwnedSkies,
) -> [f32; 12] {
    let frame = match place {
        PlaceAt::Object(at) => states.marker(at),
        PlaceAt::Host { local, follow } => {
            let frame = match host {
                EffectHost::Object(at) => states.marker(at),
                EffectHost::World { frame, .. } => *frame,
                EffectHost::Flight { projectile } => flights.get(projectile).copied().unwrap_or(IDENTITY_TRANSFORM),
            };
            on_host(&frame, local, *follow)
        }
    };
    let EffectHost::Object(at) = host else { return frame };
    let sky = states.effect_location(at.object).cluster().and_then(|cluster| skies.place(cluster));
    sky.map_or(frame, |sky| sky.carrying(states.own_position(at.object)).frame(&frame))
}

impl Hanger {
    /// As if its object had not been seen yet.
    fn reset(&mut self) {
        (self.fresh, self.run) = (true, None);
        (self.marked, self.leaving, self.gone) = (false, false, false);
    }
}

/// What a run needs to bring itself to the end of a step, and where it puts
/// what it did.
struct Report<'a> {
    range: &'a Range,
    states: &'a ObjectStates,
    around: Option<&'a dyn Surroundings>,
    flights: &'a BTreeMap<u32, [f32; 12]>,
    skies: &'a OwnedSkies,
    found: &'a mut Vec<(f64, StepEvent)>,
    onsets: &'a mut Vec<Onset>,
    /// Parts that name another effect: event, position, when.
    nested: Vec<(usize, usize, f64)>,
}

impl Run {
    fn stop(&mut self, at: f64) {
        if self.effect.ended.is_none() {
            self.effect.ended = Some(at.max(self.effect.began));
        }
    }

    fn places_at(&self, location: u16) -> &[PlaceAt] {
        self.places.as_ref().and_then(|places| places.get(usize::from(location))).map(Vec::as_slice).unwrap_or_default()
    }

    fn find_places(&self, states: &ObjectStates, flights: &BTreeMap<u32, [f32; 12]>) -> Vec<Vec<PlaceAt>> {
        let definition = &self.effect.definition;
        let rules: &EffectRules = GameRules::of(Some(definition.game)).effects;
        match &self.effect.host {
            EffectHost::Object(at) => {
                let objects = states.objects();
                let without = ObjectModel::default();
                let wearer = Wearer {
                    game: definition.game,
                    rules,
                    at: *at,
                    marker: &self.marker,
                    model: objects.model_of(at.object).map_or(&without, |model| &**model),
                    permutations: &states.row(at.object).permutations,
                    attached: self.attached,
                    node: &|node| states.node_world(at.object, node),
                };
                definition.locations.iter().map(|location| wearer.places(location)).collect()
            }
            EffectHost::World { .. } => definition.locations.iter().map(|location| host_places(location, rules, None)).collect(),
            EffectHost::Flight { projectile } => {
                let flight = flights.get(projectile);
                definition.locations.iter().map(|location| host_places(location, rules, flight)).collect()
            }
        }
    }

    /// The parts event `event` made as it last began.
    fn parts_of<'a>(&'a self, event: usize, made: &'a Made) -> impl Iterator<Item = PartAt<'a>> {
        let parts = self.effect.definition.events.get(event).map(|event| event.parts.as_slice()).unwrap_or_default();
        // Halo 2 draws none of these of an effect that sleeps (0x701F00). Its
        // particle systems stay, and only let nothing go.
        let asleep = self.asleep && self.effect.definition.game == GameId::Halo2;
        let hidden = move |part: &EffectPart| asleep && is_held_halo2(part) && !part.is_system();
        let runs = parts.iter().zip(&made.parts).enumerate().filter(move |(_, (part, made))| **made && !hidden(part));
        runs.flat_map(move |(slot, (part, _))| {
            let own = part_frame(&part.place);
            let ends = &self.opened.setup.ends;
            let end = ends.iter().find(|(at, _)| usize::from(at.0) == event && at.1 == part.index && !part.is_system());
            let end = end.and_then(|(_, location)| self.places_at(*location).first().copied());
            self.places_at(part.location).iter().enumerate().take(MOST_MARKERS).map(move |(marker, place)| PartAt {
                run: &self.effect,
                event,
                part,
                key: PartKey { run: self.effect.id.0, slot: (event as u32) << 16 | (slot as u32 & 0xFFF) << 4 | marker as u32 },
                place: place.holding(&own),
                left: made.left.iter().find(|(at, _)| *at == (slot, marker)).map(|(_, frame)| *frame),
                end,
                change_color: self.change_color,
                inputs: self.inputs,
            })
        })
    }

    /// Whether an event of it makes something as it begins, and not only
    /// something that is there while it runs.
    fn makes_anew(&self) -> bool {
        self.effect.definition.events.iter().any(|event| {
            !event.ce_particles.is_empty()
                || event.parts.iter().any(|part| match &part.kind {
                    EffectPartKind::Particles(_)
                    | EffectPartKind::CheapEmitter(_)
                    | EffectPartKind::Ripple(_)
                    | EffectPartKind::ScreenEffect(_)
                    | EffectPartKind::Decal(_)
                    | EffectPartKind::Projectile(_)
                    | EffectPartKind::Effect(_) => true,
                    EffectPartKind::Sound(_) => part.loop_slot().is_none(),
                    EffectPartKind::Trail(_)
                    | EffectPartKind::Volume(_)
                    | EffectPartKind::Tracer(_)
                    | EffectPartKind::Light(_)
                    | EffectPartKind::CheapLight(_)
                    | EffectPartKind::Flare(_)
                    | EffectPartKind::Liquid(_)
                    | EffectPartKind::CeSystem(_)
                    | EffectPartKind::Shield(_)
                    | EffectPartKind::Camo(_)
                    | EffectPartKind::Object(_)
                    | EffectPartKind::Other(_) => false,
                })
        })
    }

    /// Something that happens to it at `at`, in seconds on the world clock;
    /// none where it is nobody's business.
    fn event(&self, at: f64, range: &Range, kind: StepEventKind) -> Option<(f64, StepEvent)> {
        (!self.opened.unnamed).then(|| (at, StepEvent { owner: self.effect.owner, at: range.at(at), kind }))
    }

    fn exit(&self, event: usize, at: f64, range: &Range) -> Option<(f64, StepEvent)> {
        self.event(at, range, StepEventKind::EffectEventExited { effect: self.opened.name.clone(), event: event as u16, instance: self.effect.id.0 })
    }

    fn end(&self, at: f64, cancelled: bool, range: &Range) -> Option<(f64, StepEvent)> {
        self.event(at, range, StepEventKind::EffectEnded { effect: self.opened.name.clone(), cancelled, instance: self.effect.id.0 })
    }

    fn started(&self, event: usize, part: u16, at: f64, range: &Range) -> Option<(f64, StepEvent)> {
        let kind = StepEventKind::EffectStarted {
            effect: self.opened.name.clone(),
            event: event as u16,
            part,
            instance: self.effect.id.0,
            scale: Some(self.scale),
            power: self.inputs.map(|[_, power]| power),
            marker: (!self.marker.is_empty()).then(|| self.marker.to_string()),
        };
        self.event(at, range, kind)
    }

    /// The A scale now.
    fn scale_now(&self, states: &ObjectStates) -> f32 {
        match (self.inputs, &self.effect.host) {
            (Some([scale, _]), _) => scale,
            (None, EffectHost::Object(at)) => states.function(at.object, self.effect.scales.primary).or_zero(),
            (None, EffectHost::World { .. } | EffectHost::Flight { .. }) => 1.0,
        }
    }

    /// Whether event `event` runs at `at` and its exit is still to be told: one
    /// that ends a hair later was told with what ended by `at`.
    fn is_inside(&self, event: usize, at: f64) -> bool {
        let since = at - self.effect.began;
        let times = &self.effect.times;
        times.age(event, since).is_some() && times.age(event, since + EXIT_SLACK).is_some()
    }

    /// Its end at `at`, before its time: the exits of the events that ran at
    /// `then`, and it is over.
    fn leave(&mut self, then: f64, at: f64, range: &Range, found: &mut Vec<(f64, StepEvent)>) {
        for event in 0..self.made.len() {
            if self.is_inside(event, then) {
                found.extend(self.exit(event, at, range));
            }
        }
        found.extend(self.end(at, true, range));
        self.effect.ended.get_or_insert(at);
        self.over = Some(at);
    }

    /// Everything it does up to the step's end.
    fn report(&mut self, cx: &mut Report<'_>) {
        let range = cx.range;
        if self.places.is_none() {
            self.places = Some(self.find_places(cx.states, cx.flights));
        }
        let began = self.effect.began;
        let times = self.effect.times.clone();
        let ends = times.ends_at().map(|end| began + end);
        let before = self.reported.replace(range.to);
        let scale = self.scale_now(cx.states);
        let opens = match before {
            // One that runs since before the world's first step is taken up at
            // that, one made since the last step where it began.
            None if range.first => began.max(range.from) - FIRST_LEAD,
            None => began.max(range.to - 2.0 * MOST_GAP) - FIRST_LEAD,
            Some(_) => range.from,
        };
        match before {
            None => {
                // Through before anybody saw it: nothing of it is in the world.
                if let Some(end) = ends.filter(|&end| end < opens) {
                    (self.effect.ended, self.over) = (Some(end), Some(end));
                    return;
                }
                self.scale = scale;
                cx.found.extend(self.started(0, NO_PART, began.max(range.from), range));
                self.take_up(f64::NEG_INFINITY, opens, cx);
            }
            Some(before) => {
                if scale != self.scale {
                    self.scale = scale;
                    let kind = StepEventKind::EffectScaled { effect: self.opened.name.clone(), instance: self.effect.id.0, scale };
                    cx.found.extend(self.event(range.from, range, kind));
                }
                if range.jumped {
                    // One exit at the jump for each event it leaves, never
                    // those that lay between.
                    for event in 0..self.made.len() {
                        if self.is_inside(event, before) && times.age(event, opens - began).is_none() {
                            cx.found.extend(self.exit(event, range.from, range));
                        }
                    }
                    self.take_up(before, opens, cx);
                }
            }
        }

        let stopped = self.effect.ended;
        let closes = stopped.map_or(range.to, |at| at.min(range.to));
        let mut passes: Vec<RolledPass> = Vec::new();
        times.passes_within(opens - began, closes - began, &mut passes);
        for pass in passes.iter().filter(|pass| pass.entered()) {
            let at = began + pass.begins();
            if opens < at && at <= closes {
                self.enter(pass, at, true, cx);
            }
        }

        // The step before took the exits a slack past its end.
        let exits_open = if before.is_some() { opens + EXIT_SLACK } else { opens };
        let through = ends.filter(|&end| end <= closes);
        let exits_close = through.map_or(closes, |end| end.max(closes)) + EXIT_SLACK;
        passes.clear();
        times.passes_within(exits_open - began, exits_close - began, &mut passes);
        for pass in passes.iter().filter(|pass| pass.entered()) {
            let end = began + pass.ends();
            // One that runs straight on into its next pass does not exit.
            let goes_on = through.is_none() && times.age(pass.event, end - began + EXIT_SLACK).is_some();
            if exits_open < end && end <= exits_close && !goes_on {
                cx.found.extend(self.exit(pass.event, end, range));
            }
        }
        if let Some(end) = through {
            cx.found.extend(self.end(end, false, range));
            self.effect.ended.get_or_insert(end);
            self.over = Some(end);
        } else if let Some(stopped) = stopped.filter(|&stopped| stopped <= range.to) {
            self.leave(stopped, stopped, range, cx.found);
        }
    }

    /// What began of it after `since` and by `opens`, without a word: what is
    /// there of it, though nobody saw it start.
    fn take_up(&mut self, since: f64, opens: f64, cx: &mut Report<'_>) {
        let began = self.effect.began;
        let mut passes: Vec<RolledPass> = Vec::new();
        self.effect.times.passes_within(opens - began - PRE_ROLL, opens - began, &mut passes);
        for pass in passes.iter().filter(|pass| pass.entered()) {
            let at = began + pass.begins();
            if since < at && at <= opens {
                self.enter(pass, at, false, cx);
            }
        }
    }

    /// Event `event` begins at `at`: its parts are made where their conditions
    /// hold. `told`: it is reported.
    fn enter(&mut self, pass: &RolledPass, at: f64, told: bool, cx: &mut Report<'_>) {
        let event = pass.event;
        let definition = Arc::clone(&self.effect.definition);
        let Some(tag) = definition.events.get(event) else { return };
        let mut parts = Vec::with_capacity(tag.parts.len());
        let mut left = Vec::new();
        for (slot, part) in tag.parts.iter().enumerate() {
            let places = self.places_at(part.location);
            let frame = |place: &PlaceAt| frame_of(&self.effect.host, place, cx.flights, cx.states, cx.skies);
            let medium = match part.conditions.create_in {
                CreateIn::AirOnly | CreateIn::WaterOnly => {
                    let place = places.first().map(frame);
                    match (place, cx.around) {
                        (Some(place), Some(around)) if around.underwater([place[9], place[10], place[11]]) => Medium::Water,
                        _ => Medium::Air,
                    }
                }
                CreateIn::Any | CreateIn::SpaceOnly | CreateIn::WetOnly | CreateIn::DryOnly => Medium::Air,
            };
            // Cheap emitters are asked for whatever the part says.
            let runs = if matches!(part.kind, EffectPartKind::CheapEmitter(_)) {
                !part.conditions.never
            } else {
                part.conditions.runs(&PartRun { medium, ..PartRun::OUTSIDE })
            };
            // One that sleeps makes nothing as its event begins, and does not
            // make up for it later (Halo CE 0x4D6600, Halo 2 0x6FDB10).
            let runs = runs && (!self.asleep || definition.game == GameId::Halo2 && is_held_halo2(part));
            if runs && part.detached {
                let own = part_frame(&part.place);
                let offset = matches!(part.kind, EffectPartKind::Light(_))
                    .then(|| self.effect.times.offset_radius(pass, part.index, part.radius)).flatten();
                let light = matches!(part.kind, EffectPartKind::Light(_));
                left.extend(places.iter().enumerate().take(MOST_MARKERS).map(|(marker, place)| {
                    let mut pose = left_pose(definition.game, part.place.face, light, frame(&place.holding(&own)));
                    if let Some((around, radius)) = cx.around.zip(offset) {
                        let point = around.unobstructed_point([pose[9], pose[10], pose[11]], radius);
                        pose[9..12].copy_from_slice(&point);
                    }
                    ((slot, marker), pose)
                }));
            }
            parts.push(runs);
        }
        let plays_effects = GameRules::of(Some(definition.game)).effects.parts_play_effects;
        for (slot, (part, runs)) in tag.parts.iter().zip(&parts).enumerate() {
            if !runs {
                continue;
            }
            if plays_effects && matches!(part.kind, EffectPartKind::Effect(_)) {
                cx.nested.push((event, slot, at));
            }
            // By the number in the tag's `parts`: neither a particle system nor
            // a looping sound of the effect has one there.
            if told && part.is_tag_part() {
                cx.found.extend(self.started(event, part.index, at + ONSET_LEAD, cx.range));
            }
        }
        if told {
            let kind = StepEventKind::EffectEventEntered { effect: self.opened.name.clone(), event: event as u16, instance: self.effect.id.0 };
            cx.found.extend(self.event(at + ONSET_LEAD, cx.range, kind));
        }
        if let Some(made) = self.made.get_mut(event) {
            *made = Made { times: made.times.saturating_add(1), parts, left };
            self.effect.first_pass &= made.times <= 1;
            let one_shot = tag.parts.iter().any(|part| matches!(part.kind, EffectPartKind::Projectile(_) | EffectPartKind::Decal(_)));
            cx.onsets.push(Onset { run: self.effect.id, event, at, made: one_shot.then(|| made.clone()) });
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::animations::clip_poses::ObjectClips;
    use crate::effects::effects::definition::{EffectEvent, EffectFlags};
    use crate::game::world_clock::WorldClock;
    use crate::tag_files::test_kits::documents;

    /// A world with one effect at a place, whose events last as `events` say
    /// (delay, duration).
    fn world(events: &[([f32; 2], [f32; 2])]) -> StartedEffects {
        let event =
            |&(delay, duration): &([f32; 2], [f32; 2])| EffectEvent { delay, duration, skip_fraction: 0.0, parts: Vec::new(), ce_particles: Vec::new() };
        let tag = TagReference { group: Some(u32::from_be_bytes(*b"effe")), path: r"fx\steam".to_owned() };
        let definition = EffectDefinition {
            tag: tag.clone(),
            game: GameId::Halo3,
            flags: EffectFlags { reuse_parts: true, ..EffectFlags::default() },
            death_delay: [0.0; 2],
            loop_start: None,
            always_visible_distance: 0.0,
            size_scale: 1.0,
            locations: Vec::new(),
            events: events.iter().map(event).collect(),
        };
        let setup = EffectSetup::default();
        let draws = Arc::new(EffectDraws::of(&definition, &setup));
        let name = definition.tag.path.clone();
        let opened = Arc::new(Opened { definition: Arc::new(definition), setup: Arc::new(setup), draws, name, unnamed: false });
        let effect = PlacedEffect { effect: tag.clone(), frame: IDENTITY_TRANSFORM, cluster: None, placement: 7 };
        StartedEffects { library: BTreeMap::from([(key_of(&tag), Arc::clone(&opened))]), placed: vec![(0, opened, effect)], ..StartedEffects::default() }
    }

    fn step(started: &mut StartedEffects, clock: &mut WorldClock, ticks: u64) {
        let kit = documents(GameId::Halo3, Vec::new());
        let states = ObjectStates::new(Arc::default(), &ObjectClips::new(&kit.tags()));
        let step = clock.advance_ticks(ticks);
        started.step(&states, &ObjectMoment { time: clock.seconds(), dt: step.seconds() as f32, step, eyes: &[] });
    }

    /// The events that began and ended in the last step, by number.
    fn switched(started: &StartedEffects) -> Vec<(bool, u16)> {
        let of = |event: &StepEvent| match event.kind {
            StepEventKind::EffectEventEntered { event, .. } => Some((true, event)),
            StepEventKind::EffectEventExited { event, .. } => Some((false, event)),
            _ => None,
        };
        started.events().iter().filter_map(of).collect()
    }

    /// What an effect does does not hang on how long the steps are, and each
    /// event that began ends once.
    #[test]
    fn long_steps_and_short_ones_report_alike() {
        let events = [([0.05, 0.3], [0.1, 0.4]), ([0.0, 0.0], [0.0, 0.0]), ([0.0, 0.0], [0.2, 0.25])];
        let told = |ticks: u64| {
            let (mut started, mut clock) = (world(&events), WorldClock::for_game(GameId::Halo3));
            clock.seek(Tick(600));
            step(&mut started, &mut clock, 0);
            let (mut told, mut onsets) = (Vec::new(), Vec::new());
            for _ in 0..240 / ticks {
                step(&mut started, &mut clock, ticks);
                told.extend(switched(&started));
                onsets.extend_from_slice(started.onsets());
            }
            (told, onsets)
        };
        let (short, onsets) = told(1);
        assert!(short.len() > 12, "{short:?}");
        assert_eq!((short, onsets), told(3));
    }

    /// The world opens on an effect that has run for a while: nothing of what
    /// it did before is told, and a step that skips time tells of its last
    /// second alone.
    #[test]
    fn what_nobody_saw_is_not_told() {
        let (mut started, mut clock) = (world(&[([0.1, 0.1], [0.4, 0.4])]), WorldClock::for_game(GameId::Halo3));
        clock.seek(Tick(600));
        step(&mut started, &mut clock, 0);
        assert!(switched(&started).len() <= 1);
        assert!(started.onsets().len() > 6, "what is there of it began before");
        step(&mut started, &mut clock, 3600);
        assert!((3..=6).contains(&switched(&started).len()), "{:?}", switched(&started));
    }

    /// Stopped by hand it ends at that moment, once.
    #[test]
    fn a_stopped_run_ends_once() {
        let (mut started, mut clock) = (world(&[([0.0, 0.0], [0.4, 0.4])]), WorldClock::for_game(GameId::Halo3));
        clock.seek(Tick(600));
        step(&mut started, &mut clock, 0);
        started.stop(RunId(0), clock.seconds());
        let mut ended = 0;
        for _ in 0..4 {
            step(&mut started, &mut clock, 1);
            ended += started.events().iter().filter(|event| matches!(event.kind, StepEventKind::EffectEnded { cancelled: true, .. })).count();
        }
        assert_eq!(ended, 1);
        assert!(!started.moves());
    }

    #[test]
    fn simultaneous_shots_are_delivered_once_even_when_the_row_keeps_them() {
        let object = ObjectIndex(1);
        let mut weapon = WeaponWatch { object, host: object, cues: Vec::new(), reported: None };
        let range = Range { from: 10.01, to: 10.1, first: false, jumped: false, ticks: [300.0, 303.0], rate: 30.0 };
        let shot = |at| (at, TagReference { group: Some(u32::from_be_bytes(*b"effe")), path: r"fx\shot".to_owned() });
        let mut rows = vec![shot(10.0), shot(9.8), shot(10.0)];
        assert_eq!(weapon.new_shots(&rows, &range).len(), 2, "both shots from the accepted ticks");
        assert!(weapon.new_shots(&rows, &range).is_empty(), "a paused or repeated frame must not fire again");
        rows.push(shot(10.0));
        assert_eq!(weapon.new_shots(&rows, &range).len(), 1, "another shot at that time is distinct");
    }

    use crate::effects::cheap_particles_reach::{CheapEmitterDefinition, CheapTexels};
    use crate::effects::effects::definition::{CameraMode, EffectLocation, PartConditions, PartPlacement, PartScales, ViolenceMode};
    use crate::objects::object_markers::{MarkerRule, MarkerUse};
    use crate::objects::object_placement::{LevelObject, test_placed_object};
    use blam_tags::TagFunction;
    use blam_tags::tag_function::BlobFunction;

    fn effect_tag(path: &str) -> TagReference {
        TagReference { group: Some(u32::from_be_bytes(*b"effe")), path: path.to_owned() }
    }

    /// An effect of `game` at `path` with one location, and its events: each
    /// its delay, its duration and its parts.
    fn opened(game: GameId, path: &str, events: Vec<([f32; 2], [f32; 2], Vec<EffectPart>)>) -> Arc<Opened> {
        let location = EffectLocation { marker: String::new(), rule: *MarkerRule::of(game, MarkerUse::EffectLocation), follow: Follow::Node };
        let events = events
            .into_iter()
            .map(|(delay, duration, parts)| EffectEvent { delay, duration, skip_fraction: 0.0, parts, ce_particles: Vec::new() })
            .collect();
        let definition = EffectDefinition {
            tag: effect_tag(path),
            game,
            flags: EffectFlags { reuse_parts: true, ..EffectFlags::default() },
            death_delay: [0.0; 2],
            loop_start: None,
            always_visible_distance: 0.0,
            size_scale: 1.0,
            locations: vec![location],
            events,
        };
        let setup = EffectSetup::default();
        let draws = Arc::new(EffectDraws::of(&definition, &setup));
        let name = definition.tag.path.clone();
        Arc::new(Opened { definition: Arc::new(definition), setup: Arc::new(setup), draws, name, unnamed: false })
    }

    /// Part `index` of an event, at the effect's one location.
    fn part(index: u16, kind: EffectPartKind, conditions: PartConditions) -> EffectPart {
        EffectPart {
            index,
            location: 0,
            kind,
            place: PartPlacement { offset: [0.0; 3], yaw: 0.0, pitch: 0.0, face: PartFacing::Location },
            conditions,
            scales_a: PartScales::default(),
            scales_b: PartScales::default(),
            detached: false,
            every_pass: false,
            make_every_tick: false,
            draw_regardless_of_distance: false,
            bind_scale_to_event: false,
            type_specific: [false; 2],
            count: [1.0; 2],
            velocity: [0.0; 2],
            angular_velocity: [0.0; 2],
            cone_angle: 0.0,
            radius: [0.0; 2],
            priority: crate::effects::effect_globals::EffectPriority::default(),
        }
    }

    /// A world that can play `effects` and places none of them.
    fn library(effects: &[&Arc<Opened>]) -> StartedEffects {
        let library = effects.iter().map(|opened| (key_of(&opened.definition.tag), Arc::clone(opened))).collect();
        StartedEffects { library, ..StartedEffects::default() }
    }

    /// A world of `game` stepped once, and the time it stands at.
    fn opened_world(game: GameId, effects: &[&Arc<Opened>]) -> (StartedEffects, WorldClock, f64) {
        let (mut started, mut clock) = (library(effects), WorldClock::for_game(game));
        clock.seek(Tick(600));
        step(&mut started, &mut clock, 0);
        let at = clock.seconds();
        (started, clock, at)
    }

    const HOME: ClusterReference = ClusterReference { bsp: 0, cluster: 0 };
    const AWAY: ClusterReference = ClusterReference { bsp: 0, cluster: 1 };

    /// An effect with a burst at its start and nothing for 100 seconds after,
    /// attached to an object of `origin` in cluster [`HOME`], stepped once.
    fn attached(origin: ObjectOrigin, on_hidden_objects: bool, active: Option<&[ClusterReference]>) -> (StartedEffects, WorldClock, ObjectStates) {
        let game = GameId::Halo4;
        let mut effect = opened(game, r"fx\burst", vec![([0.0; 2], [100.0; 2], Vec::new())]);
        let definition = Arc::get_mut(&mut effect).and_then(|effect| Arc::get_mut(&mut effect.definition)).expect("nobody else holds it");
        definition.flags.on_hidden_objects = on_hidden_objects;
        let object = LevelObject { origin, definition: None, model: None, cluster: Some(HOME), ..test_placed_object(0, "", IDENTITY_TRANSFORM) };
        let objects = LevelObjects { game, objects: vec![object], ..LevelObjects::default() };
        let states = ObjectStates::new(Arc::new(objects), &ObjectClips::new(&documents(game, Vec::new()).tags()));
        let mut started = library(&[&effect]);
        started.hangers.push(Hanger {
            wearer: ObjectIndex(0),
            at: MarkerAt { object: ObjectIndex(0), marker: None, node: 0, local: IDENTITY_TRANSFORM, follow: Follow::Node },
            marker: Arc::from(""),
            opened: effect,
            scales: UNSCALED,
            change_color: None,
            policy: AttachmentPolicy::default(),
            trigger: EffectTrigger::Attachment,
            hung: Hung::Attachment { forced: false },
            slot: 0,
            fresh: true,
            run: None,
            marked: false,
            leaving: false,
            gone: false,
        });
        started.set_active_clusters(active);
        let mut clock = WorldClock::for_game(game);
        clock.seek(Tick(600));
        step_with(&mut started, &states, &mut clock, 0);
        (started, clock, states)
    }

    fn step_with(started: &mut StartedEffects, states: &ObjectStates, clock: &mut WorldClock, ticks: u64) {
        let step = clock.advance_ticks(ticks);
        started.step(states, &ObjectMoment { time: clock.seconds(), dt: step.seconds() as f32, step, eyes: &[] });
    }

    fn running(started: &StartedEffects) -> Vec<RunId> {
        started.iter().filter(|run| run.ended.is_none()).map(|run| run.id).collect()
    }

    const PLACED: ObjectOrigin = ObjectOrigin::Placed { created: 0, placement: 0 };

    /// Out of the active clusters it stops where it is; back in them a new one
    /// begins there and then, with its burst.
    #[test]
    fn an_attached_effect_starts_again_when_its_object_is_active_again() {
        let (mut started, mut clock, states) = attached(PLACED, false, Some(&[HOME, AWAY]));
        let [first] = running(&started)[..] else { panic!("one runs") };
        step_with(&mut started, &states, &mut clock, 3);
        assert_eq!(running(&started), [first]);
        assert!(started.onsets().is_empty(), "its burst is long over");

        let left = clock.seconds();
        started.set_active_clusters(Some(&[AWAY]));
        step_with(&mut started, &states, &mut clock, 3);
        assert_eq!(started.get(first).and_then(|run| run.ended), Some(left), "it is kept for what it let go of");
        step_with(&mut started, &states, &mut clock, 3);
        assert!(running(&started).is_empty());

        let back = clock.seconds();
        started.set_active_clusters(Some(&[HOME]));
        step_with(&mut started, &states, &mut clock, 3);
        let [second] = running(&started)[..] else { panic!("one runs") };
        assert_ne!(second, first);
        assert_eq!(started.get(second).map(|run| run.began), Some(back));
        assert!(started.onsets().iter().any(|onset| onset.run == second && onset.event == 0), "its burst");
        step_with(&mut started, &states, &mut clock, 3);
        assert_eq!(running(&started), [second]);
    }

    /// A looping effect of Reach with one part of `kind`, in a cluster that
    /// some view's PVS has or none has, and the time of the last step.
    pub(crate) fn started_in_view(kind: EffectPartKind, in_view: bool) -> (StartedEffects, f64) {
        let game = GameId::HaloReach;
        let effect = opened(game, r"fx\part", vec![([0.0; 2], [100.0; 2], vec![part(0, kind, PartConditions::default())])]);
        let (mut started, mut clock, at) = opened_world(game, &[&effect]);
        let host = EffectHost::World { frame: IDENTITY_TRANSFORM, cluster: Some(HOME) };
        started.begin(Start { looping: true, ..Start::once(&effect, host, EffectTrigger::Named, PLAYED_SLOT, at) });
        let active = [if in_view { HOME } else { AWAY }];
        started.set_active_clusters(Some(&active));
        step(&mut started, &mut clock, 3);
        (started, clock.seconds())
    }

    /// A door's beams are drawn while it is active, whatever its own cluster;
    /// the control: any other object's go by their cluster.
    #[test]
    fn the_strips_of_an_always_active_root_have_no_pvs_to_test() {
        let (mut started, _, states) = attached(PLACED, false, None);
        assert_eq!(started.strip_location(ObjectIndex(0), &states), PartLocation::Cluster(HOME));
        started.set_always_active(BTreeSet::from([ObjectIndex(0)]));
        assert_eq!(started.strip_location(ObjectIndex(0), &states), PartLocation::Unknown);
    }

    /// `effect_update` deletes an effect that doesn't loop once the PVS of every
    /// view hides it (Halo 3 Sapien 0x1404FB1C0); one that loops, or that
    /// penetrates walls, runs on.
    #[test]
    fn an_effect_that_does_not_loop_ends_when_it_is_hidden() {
        let runs_on = |pvs: Option<&[ClusterReference]>, cluster, through_walls, looping| {
            let mut effect = opened(GameId::Halo3, r"fx\once", vec![([0.0; 2], [100.0; 2], Vec::new())]);
            let definition = Arc::get_mut(&mut effect).and_then(|effect| Arc::get_mut(&mut effect.definition)).expect("nobody else holds it");
            definition.flags.through_walls = through_walls;
            let (mut started, mut clock, at) = opened_world(GameId::Halo3, &[&effect]);
            let host = EffectHost::World { frame: IDENTITY_TRANSFORM, cluster };
            let id = started.begin(Start { looping, ..Start::once(&effect, host, EffectTrigger::Attachment, 0, at) });
            step(&mut started, &mut clock, 3);
            assert_eq!(running(&started), [id]);
            started.set_active_clusters(pvs);
            step(&mut started, &mut clock, 3);
            !running(&started).is_empty()
        };
        let away: Option<&[ClusterReference]> = Some(&[AWAY]);
        assert!(!runs_on(away, Some(HOME), false, false));
        assert!(runs_on(away, Some(AWAY), false, false), "in view");
        assert!(runs_on(None, Some(HOME), false, false), "a preview has no mask");
        assert!(runs_on(away, Some(HOME), true, false), "through walls");
        assert!(runs_on(away, Some(HOME), false, true), "looping");
    }

    /// One made where no view sees it has begun its first event by the time it
    /// is deleted.
    #[test]
    fn an_effect_made_hidden_begins_its_first_event() {
        let effect = opened(GameId::Halo3, r"fx\once", vec![([0.0; 2], [100.0; 2], Vec::new())]);
        let (mut started, mut clock, at) = opened_world(GameId::Halo3, &[&effect]);
        started.set_active_clusters(Some(&[AWAY]));
        let host = EffectHost::World { frame: IDENTITY_TRANSFORM, cluster: Some(HOME) };
        let id = started.begin(Start::once(&effect, host, EffectTrigger::Attachment, 0, at));
        step(&mut started, &mut clock, 3);
        assert!(started.onsets().iter().any(|onset| onset.run == id && onset.event == 0));
        assert!(running(&started).is_empty());
    }

    /// Scenery with `use complex activation` is active with any cluster it
    /// reaches (ODST Sapien 0x140A69010), and an effect whose object's own
    /// cluster is not active stands in the one that is (0x14055E890).
    #[test]
    fn large_scenery_is_active_in_every_cluster_it_reaches() {
        use crate::objects::object_definitions::ObjectDefinition;
        use crate::visibility::visibility_collection::{BspPortals, ClusterPortals, Portal, PortalFlags};
        use blam_tags::TagFile;
        use blam_tags::math::{RealPlane3d, RealPoint3d};
        let game = GameId::Halo3Odst;
        // A portal through the object, between its own cluster and the next.
        let portals = || {
            let corner = |y: f32, z: f32| RealPoint3d { x: 0.0, y, z };
            let portal = Portal {
                back: 0,
                front: 1,
                plane: RealPlane3d { i: 1.0, j: 0.0, k: 0.0, d: 0.0 },
                vertices: vec![corner(-1.0, -1.0), corner(1.0, -1.0), corner(1.0, 1.0), corner(-1.0, 1.0)],
                flags: PortalFlags::default(),
                centroid: corner(0.0, 0.0),
                radius: 2f32.sqrt(),
            };
            let cluster = ClusterPortals { portals: vec![0], ..ClusterPortals::default() };
            let bsp = BspPortals { index: 0, portals: vec![portal], clusters: vec![cluster; 2], ..BspPortals::default() };
            Arc::new(PortalGraph { bsps: vec![bsp], ..PortalGraph::default() })
        };
        let runs_on = |complex: bool| {
            let mut tag = TagFile::new(blam_tags::test_kits::definition("halo3odst_mcc/scenery.json")).expect("a definition");
            if complex {
                let mut root = tag.root_mut();
                let mut flags = root.field_path_mut("flags").expect("the scenery's flags");
                flags.flag_mut("use complex activation").expect("the option").set(true).expect("set");
            }
            let kit = documents(game, vec![(b"scen", "tower", tag)]);
            let definition = kit.tags().runtime::<ObjectDefinition>((b"scen", "tower"), &()).unwrap_or_else(|error| panic!("{error}"));
            assert_eq!(definition.complex_activation, complex);
            let (mut started, mut clock, _) = attached(PLACED, false, None);
            let object = LevelObject { kind: ObjectType::Scenery, model: None, cluster: Some(HOME), ..test_placed_object(0, "", IDENTITY_TRANSFORM) };
            let objects = LevelObjects { game, objects: vec![object], definitions: vec![definition], ..LevelObjects::default() };
            let states = ObjectStates::new(Arc::new(objects), &ObjectClips::new(&kit.tags()));
            let before = running(&started);
            started.set_portals(portals());
            started.set_active_clusters(Some(&[AWAY]));
            assert_eq!(started.location_on(ObjectIndex(0), &states), PartLocation::Cluster(AWAY));
            step_with(&mut started, &states, &mut clock, 3);
            assert_eq!(before.len(), 1);
            running(&started) == before
        };
        assert!(runs_on(true));
        assert!(!runs_on(false), "by its own cluster alone");
    }

    /// What is active wherever the camera is: every object of a preview, a sky,
    /// a root the level names, and an effect that plays on hidden objects.
    #[test]
    fn what_no_cluster_puts_to_sleep_runs_on() {
        let stays = |origin, on_hidden_objects, active: Option<&[ClusterReference]>, named: bool| {
            let (mut started, mut clock, states) = attached(origin, on_hidden_objects, None);
            let before = running(&started);
            started.set_active_clusters(active);
            if named {
                started.set_always_active(BTreeSet::from([ObjectIndex(0)]));
            }
            step_with(&mut started, &states, &mut clock, 3);
            assert_eq!(before.len(), 1);
            running(&started) == before
        };
        let away: Option<&[ClusterReference]> = Some(&[AWAY]);
        assert!(!stays(PLACED, false, away, false), "the control");
        assert!(!stays(PLACED, false, Some(&[]), false), "no cluster is active");
        assert!(stays(PLACED, false, None, false), "a preview has no mask");
        assert!(stays(ObjectOrigin::Opened, false, None, false));
        assert!(stays(ObjectOrigin::Sky { index: 0 }, false, away, false));
        assert!(stays(PLACED, false, away, true));
        assert!(stays(PLACED, true, away, false));
    }

    /// A free effect stopped halfway through its event keeps the lens flares of
    /// one flagged `draw lens flares when stopped` where they stood, for its
    /// death delay and a tick; one on an object for the tick alone. Without the
    /// flag they go at once.
    #[test]
    fn a_stopped_effect_keeps_its_flares_while_the_game_keeps_it() {
        let kept = |flagged: bool| {
            let mut effect = opened(GameId::Halo4, r"fx\flare", vec![([0.0; 2], [2.0; 2], vec![part(0, EffectPartKind::CheapEmitter(Arc::new(cheap_emitter())), PartConditions::default())])]);
            let definition = Arc::get_mut(&mut effect).and_then(|effect| Arc::get_mut(&mut effect.definition)).expect("nobody else holds it");
            definition.flags.flares_when_stopped = flagged;
            definition.death_delay = [0.1; 2];
            let (mut started, mut clock, at) = opened_world(GameId::Halo4, &[&effect]);
            let run = started.play(&effect.definition.tag, NOWHERE, EffectTrigger::Named, UNSCALED, at).expect("it is in the library");
            step(&mut started, &mut clock, 60);
            let stopped = clock.seconds();
            started.stop(run, stopped);
            step(&mut started, &mut clock, 1);
            let ages = {
                let found = started.parts().next().expect("its part");
                [0.0, 0.1, 0.13].map(|after| found.flare_age(stopped + after))
            };
            let mut worn = started.get(run).expect("it is kept").clone();
            worn.host = EffectHost::Flight { projectile: 0 };
            (ages, worn.kept_when_ended(), (stopped - at) as f32 / 2.0)
        };
        let ([first, last, gone], worn, age) = kept(true);
        assert!(first.is_some_and(|first| (first - age).abs() < 1e-3), "{first:?} {age}");
        assert_eq!(last, first, "it stands still");
        assert_eq!(gone, None);
        assert_eq!(worn, ONE_TICK, "on something else than the world");
        assert_eq!(kept(false).0, [None; 3], "the control: no flag");
    }

    /// An event of a flagged effect that is through stays at its full age, one
    /// of no length at 0, beside the event that still runs; run in turn, only
    /// the event it came to last is there.
    #[test]
    fn a_flagged_effect_draws_the_flares_of_an_event_that_is_through() {
        let ages = |parallel: bool| {
            let event = |seconds: f32| ([0.0; 2], [seconds; 2], vec![part(0, EffectPartKind::CheapEmitter(Arc::new(cheap_emitter())), PartConditions::default())]);
            let made = opened(GameId::Halo4, r"fx\flare", vec![event(0.0), event(0.25), event(4.0)]);
            let mut effect = Arc::into_inner(made).expect("nobody else holds it");
            let definition = Arc::get_mut(&mut effect.definition).expect("nobody else holds it");
            definition.flags = EffectFlags { flares_when_stopped: true, parallel_events: parallel, ..definition.flags };
            effect.draws = Arc::new(EffectDraws::of(&effect.definition, &effect.setup));
            let effect = Arc::new(effect);
            let (mut started, mut clock, at) = opened_world(GameId::Halo4, &[&effect]);
            started.play(&effect.definition.tag, NOWHERE, EffectTrigger::Named, UNSCALED, at).expect("it is in the library");
            step(&mut started, &mut clock, 60);
            let time = clock.seconds();
            started.parts().map(|part| (part.event, part.flare_age(time), part.age(time).is_some())).collect::<Vec<_>>()
        };
        let parallel = ages(true);
        assert_eq!(parallel.len(), 3, "{parallel:?}");
        assert_eq!([parallel[0].1, parallel[1].1], [Some(0.0), Some(1.0)]);
        assert!(!parallel[0].2 && !parallel[1].2, "the control: neither runs");
        assert!(parallel[2].1.is_some_and(|age| (0.2..0.3).contains(&age)), "{parallel:?}");
        let in_turn = ages(false);
        assert_eq!(in_turn.iter().filter(|(_, age, _)| age.is_some()).map(|(event, ..)| *event).collect::<Vec<_>>(), [2]);
    }

    const NOWHERE: EffectHost = EffectHost::World { frame: IDENTITY_TRANSFORM, cluster: None };

    /// An effect that the PVS of every view hides submits nothing; the controls:
    /// one in the PVS, one that penetrates walls, and any where there is no mask.
    #[test]
    fn a_hidden_effect_submits_no_cheap_emitter_or_light() {
        let submits = |active: Option<&[ClusterReference]>, through_walls: bool| {
            let mut effect = opened(GameId::Halo4, r"fx\cheap", vec![([0.0; 2], [100.0; 2], Vec::new())]);
            let definition = Arc::get_mut(&mut effect).and_then(|effect| Arc::get_mut(&mut effect.definition)).expect("nobody else holds it");
            definition.flags.through_walls = through_walls;
            let (mut started, _, at) = opened_world(GameId::Halo4, &[&effect]);
            let host = EffectHost::World { frame: IDENTITY_TRANSFORM, cluster: Some(HOME) };
            let id = started.play(&effect.definition.tag, host, EffectTrigger::Named, UNSCALED, at).expect("the effect is opened");
            started.set_active_clusters(active);
            let (_, _, states) = attached(ObjectOrigin::Made, false, None);
            !started.hides(started.get(id).expect("it runs"), &states)
        };
        assert!(!submits(Some(&[AWAY]), false));
        assert!(submits(Some(&[HOME]), false), "in the PVS");
        assert!(submits(Some(&[AWAY]), true), "through walls");
        assert!(submits(None, false), "no mask");
    }

    /// A looping effect of `game` with one part of `kind`, in a cluster that the
    /// PVS of some view has or none has, and the time of its last step.
    pub(crate) fn part_in_view(game: GameId, kind: EffectPartKind, in_view: bool) -> (StartedEffects, f64) {
        let effect = opened(game, r"fx\cheap", vec![([0.0; 2], [100.0; 2], vec![part(0, kind, PartConditions::default())])]);
        let (mut started, mut clock, at) = opened_world(game, &[&effect]);
        let host = EffectHost::World { frame: IDENTITY_TRANSFORM, cluster: Some(HOME) };
        started.begin(Start { looping: true, ..Start::once(&effect, host, EffectTrigger::Named, 0, at) });
        let active = [if in_view { HOME } else { AWAY }];
        started.set_active_clusters(Some(&active));
        step(&mut started, &mut clock, 3);
        (started, clock.seconds())
    }

    /// A cheap particle emitter that does nothing of note.
    fn cheap_emitter() -> CheapEmitterDefinition {
        let texels = || Arc::new(CheapTexels { width: 1, height: 1, texels: vec![[0.0; 4]] });
        CheapEmitterDefinition {
            correlate: false,
            position_local: false,
            velocity_local: false,
            normalize: false,
            rotate_up: false,
            spawn_rate: Arc::new(TagFunction::Blob(BlobFunction::new_constant(1.0))),
            input: FunctionName::NONE,
            range: FunctionName::NONE,
            lod: [0.0; 2],
            parameters: [[0.0; 4]; 5],
            lifetime: 1.0,
            lighting: [0.0; 4],
            position: texels(),
            velocity: texels(),
        }
    }

    /// A cheap particle part is made out of the environment, violence and
    /// camera it asks for, and kept out only when disabled; any other part
    /// keeps all those tests.
    #[test]
    fn a_cheap_particle_part_skips_all_but_the_disabled_test() {
        let emitter = || EffectPartKind::CheapEmitter(Arc::new(cheap_emitter()));
        let other = || EffectPartKind::Other(TagReference { group: Some(u32::from_be_bytes(*b"ltvl")), path: r"fx\volume".to_owned() });
        let all = PartConditions {
            create_in: CreateIn::WaterOnly,
            violence: ViolenceMode::NonviolentOnly,
            camera: CameraMode::FirstPersonOnly,
            never: false,
        };
        let parts = vec![
            part(0, emitter(), all),
            part(1, emitter(), PartConditions { never: true, ..PartConditions::default() }),
            part(2, other(), PartConditions { create_in: CreateIn::WaterOnly, ..PartConditions::default() }),
            part(3, other(), PartConditions { violence: ViolenceMode::NonviolentOnly, ..PartConditions::default() }),
            part(4, other(), PartConditions { camera: CameraMode::FirstPersonOnly, ..PartConditions::default() }),
            part(5, other(), PartConditions::default()),
        ];
        let effect = opened(GameId::HaloReach, r"fx\cheap", vec![([0.1; 2], [0.5; 2], parts)]);
        let (mut started, mut clock, at) = opened_world(GameId::HaloReach, &[&effect]);
        started.play(&effect.definition.tag, NOWHERE, EffectTrigger::Named, UNSCALED, at).expect("the effect is opened");
        let mut made = Vec::new();
        for _ in 0..60 {
            step(&mut started, &mut clock, 1);
            made.extend(started.events().iter().filter_map(|event| match &event.kind {
                StepEventKind::EffectStarted { part, .. } if *part != NO_PART => Some(*part),
                _ => None,
            }));
        }
        assert_eq!(made, [0, 5]);
    }

    /// An event's part that names an effect starts it as the event begins, and
    /// not before: where the game's parts play effects (Halo CE, Halo 4). Halo
    /// 3's play none (`EffectRules::parts_play_effects`).
    #[test]
    fn a_nested_effect_waits_for_the_event_that_makes_it() {
        for (game, plays) in [(GameId::HaloCe, true), (GameId::Halo3, false), (GameId::Halo4, true)] {
            let inner = opened(game, r"fx\inner", vec![([0.0; 2], [0.5; 2], Vec::new())]);
            let nested = part(0, EffectPartKind::Effect(effect_tag(r"fx\inner")), PartConditions::default());
            let outer = opened(game, r"fx\outer", vec![([1.0; 2], [0.5; 2], vec![nested])]);
            let (mut started, mut clock, at) = opened_world(game, &[&inner, &outer]);
            started.play(&outer.definition.tag, NOWHERE, EffectTrigger::Named, UNSCALED, at).expect("the effect is opened");
            let inner_runs = |started: &StartedEffects| -> Vec<f64> {
                started.iter().filter(|run| run.definition.tag.path == r"fx\inner").map(|run| run.began).collect()
            };
            while clock.seconds() < at + 0.9 {
                step(&mut started, &mut clock, 1);
                assert!(inner_runs(&started).is_empty(), "{game:?}: begun before its event at {}", clock.seconds() - at);
            }
            while clock.seconds() < at + 1.5 {
                step(&mut started, &mut clock, 1);
            }
            let began = inner_runs(&started);
            if plays {
                assert_eq!(began.len(), 1, "{game:?}: {began:?}");
                assert!((began[0] - (at + 1.0)).abs() < 1e-3, "{game:?}: began {} after the play", began[0] - at);
            } else {
                assert!(began.is_empty(), "{game:?}: {began:?}");
            }
        }
    }

    /// Halo CE 0x4D4D30, Halo 2 0x7014C0: out of the views' clusters an
    /// attached effect keeps its time and makes nothing as an event begins, not
    /// later either; but Halo 2's beams and particle systems, which an event
    /// holds as long as it runs, are back with it. An effect that no attachment
    /// made is over.
    #[test]
    fn an_effect_out_of_the_views_clusters_makes_nothing() {
        use crate::effects::strips::H2BeamDefinition;
        // An event begins at half a second and runs on. By half that again the
        // effect may have come into view.
        let made = |game: GameId, attached: bool, before: &[ClusterReference], then: &[ClusterReference]| {
            let named = |group: &[u8; 4]| EffectPartKind::Other(TagReference { group: Some(u32::from_be_bytes(*group)), path: r"fx\part".to_owned() });
            let beam = EffectPartKind::Trail(Arc::new(TrailDefinition::Halo2Beam(H2BeamDefinition::for_test())));
            let parts = [named(b"snd!"), beam, named(b"prt3")];
            let parts = (0..).zip(parts).map(|(index, kind)| part(index, kind, PartConditions::default())).collect();
            let effect = opened(game, r"fx\sleeper", vec![([0.5; 2], [10.0; 2], parts)]);
            let (mut started, mut clock, at) = opened_world(game, &[&effect]);
            let host = EffectHost::World { frame: IDENTITY_TRANSFORM, cluster: Some(HOME) };
            let id = started.begin(Start { attached, ..Start::once(&effect, host, EffectTrigger::Attachment, 0, at) });
            let there = |started: &StartedEffects| started.parts().map(|part| part.part.index).collect::<Vec<u16>>();
            started.set_awake_clusters(Some(before));
            while clock.seconds() < at + 1.0 {
                step(&mut started, &mut clock, 1);
            }
            let first = there(&started);
            started.set_awake_clusters(Some(then));
            step(&mut started, &mut clock, 3);
            let runs = started.get(id).is_some_and(|run| run.ended.is_none());
            (first, there(&started), runs)
        };
        for game in [GameId::HaloCe, GameId::Halo2] {
            assert_eq!(made(game, true, &[HOME], &[HOME]), (vec![0, 1, 2], vec![0, 1, 2], true), "{game}: the control");
            assert!(!made(game, false, &[AWAY], &[HOME]).2, "{game}: over for good");
            assert!(made(game, false, &[HOME], &[HOME]).2, "{game}: the control");
        }
        assert_eq!(made(GameId::HaloCe, true, &[AWAY], &[HOME]), (vec![], vec![], true));
        assert_eq!(made(GameId::HaloCe, true, &[HOME], &[AWAY]), (vec![0, 1, 2], vec![0, 1, 2], true), "what it made lives on");
        assert_eq!(made(GameId::Halo2, true, &[AWAY], &[HOME]), (vec![2], vec![1, 2], true));
        assert_eq!(made(GameId::Halo2, true, &[HOME], &[AWAY]), (vec![0, 1, 2], vec![0, 2], true), "its beam is hidden");
        assert_eq!(made(GameId::Halo3, true, &[AWAY], &[AWAY]).0, [0, 1, 2], "later games have their own rule");
    }

    /// Halo 2 0x7014C0 at 0x70152C to 0x70153C: out of the PVS, but in the cluster
    /// that owns the visible sky, an effect on an object is awake and one on none
    /// sleeps. Its places go with the sky, by the object's own position (0x6FE300).
    #[test]
    fn an_effect_on_an_object_of_the_sky_is_awake_and_goes_with_it() {
        use crate::scenario::scenario_fog_halo2::{Halo2FogLevel, Halo2Sky};
        use blam_tags::math::matrix_math::translation;
        let game = GameId::Halo2;
        let sound = TagReference { group: Some(u32::from_be_bytes(*b"snd!")), path: r"fx\part".to_owned() };
        let made = part(0, EffectPartKind::Other(sound), PartConditions::default());
        let effect = opened(game, r"fx\meteors", vec![([0.05; 2], [10.0; 2], vec![made])]);
        let object = LevelObject { definition: None, model: None, cluster: Some(AWAY), ..test_placed_object(0, "", translation([4.0, 5.0, 6.0])) };
        let objects = LevelObjects { game, objects: vec![object], ..LevelObjects::default() };
        let states = ObjectStates::new(Arc::new(objects), &ObjectClips::new(&documents(game, Vec::new()).tags()));
        let level = Halo2FogLevel::owning(Halo2Sky { render_model_scale: 50.0, movement_scale: 0.5, ..Halo2Sky::default() });
        let on_object = EffectHost::Object(MarkerAt {
            object: ObjectIndex(0), marker: None, node: 0, local: IDENTITY_TRANSFORM, follow: Follow::Node,
        });
        let on_none = EffectHost::World { frame: IDENTITY_TRANSFORM, cluster: Some(AWAY) };
        let made = |host: EffectHost, camera: Option<ClusterReference>| {
            let (mut started, mut clock, at) = opened_world(game, &[&effect]);
            started.set_awake_clusters(Some(&[HOME]));
            started.set_owned_skies(OwnedSkies::seen_by(&level, [([2.0, 4.0, 8.0], camera)]));
            started.begin(Start { attached: true, ..Start::once(&effect, host, EffectTrigger::Attachment, 0, at) });
            step_with(&mut started, &states, &mut clock, 6);
            started.parts().map(|part| started.now(&part, &states).frame).next()
        };
        let frame = made(on_object.clone(), Some(HOME)).expect("it is awake");
        assert_eq!(frame, [50.0, 0.0, 0.0, 0.0, 50.0, 0.0, 0.0, 0.0, 50.0, 1.0, 2.0, 4.0]);
        assert!(made(on_object, None).is_none(), "no camera sees the sky");
        assert!(made(on_none, Some(HOME)).is_none(), "an effect on no object sleeps");
    }

    /// H2 MCC Sapien 0x6FDCF1: a Halo 2 light that stays where it was made
    /// and asks to face down looks down, its forward `global_down3d` and its
    /// up `global_forward3d`, where it was made; one that asks nothing keeps
    /// the frame it was made in.
    #[test]
    fn a_halo2_light_left_behind_faces_down_where_it_was_made() {
        // Turned a quarter about z, at (1, 2, 3).
        let made = [0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 3.0];
        let down = left_pose(GameId::Halo2, PartFacing::Down, true, made);
        assert_eq!(down, [0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 2.0, 3.0]);
        assert_eq!(left_pose(GameId::Halo2, PartFacing::Location, true, made), made);
    }

    /// H2 MCC Sapien 0x6FDB10: a part flagged `never attached to object` is
    /// made unattached (bit 2 at 0x6FDC38), and `effect_generate_part`'s light
    /// branch (0x6FD99F) then takes no object (0x6FD9A7): the light stays where
    /// it was made while what made it moves on. Control: the same light
    /// attached rides its place.
    #[test]
    fn a_halo2_unattached_light_stays_where_it_was_made() {
        let light = blam_tags::TagFile::new(blam_tags::test_kits::definition("halo2_mcc/light.json")).expect("a light");
        let lights = documents(GameId::Halo2, vec![(b"ligh", r"fx\lamp", light)]);
        let light = lights.tags().runtime::<crate::objects::light_definitions::LightDefinition>((b"ligh", r"fx\lamp"), &()).expect("the light reads");
        let lamp = |index, detached| EffectPart { detached, ..part(index, EffectPartKind::Light(Arc::clone(&light)), PartConditions::default()) };
        let effect = opened(GameId::Halo2, r"fx\lamp", vec![([0.05; 2], [10.0; 2], vec![lamp(0, true), lamp(1, false)])]);
        let (mut started, mut clock, at) = opened_world(GameId::Halo2, &[&effect]);
        let kit = documents(GameId::Halo3, Vec::new());
        let states = ObjectStates::new(Arc::default(), &ObjectClips::new(&kit.tags()));
        let flight = |place| BTreeMap::from([(1, blam_tags::math::matrix_math::translation(place))]);
        let host = EffectHost::Flight { projectile: 1 };
        let id = started.play(&effect.definition.tag, host, EffectTrigger::Named, UNSCALED, at).expect("the effect is opened");
        started.fly(flight([1.0, 2.0, 3.0]), &states);
        step(&mut started, &mut clock, 4);
        started.fly(flight([5.0, 6.0, 7.0]), &states);
        step(&mut started, &mut clock, 1);
        let places: Vec<(u16, [f32; 3])> = started
            .parts()
            .filter(|part| part.run.id == id)
            .map(|part| {
                let frame = started.now(&part, &states).frame;
                (part.part.index, [frame[9], frame[10], frame[11]])
            })
            .collect();
        assert_eq!(places, [(0, [1.0, 2.0, 3.0]), (1, [5.0, 6.0, 7.0])], "the unattached one stays, the other moves on");
    }

    /// A beam's far end is a location as its start is (`effect_build_locations`
    /// builds every location of the effect, and the part's `secondary location
    /// (beams)` names one of them): played on an object turned to (−y, −x, −z)
    /// at (10, 20, 30), a beam at its marker `beam_start` with its far end at
    /// `up`, which the model lacks, ends at the object's origin looking along
    /// the event's up in the object's space, so along the world's −z; its start
    /// stays at its marker. Control: a far end at the marker `beam_end` stands
    /// there, and the start is the same.
    #[test]
    fn a_beams_far_end_is_placed_by_its_own_location() {
        use crate::objects::object_definitions::ModelMarker;
        use blam_tags::math::matrix_math::translation;
        let turned = [0.0, -1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 10.0, 20.0, 30.0];
        let marker = |name: &str, at: [f32; 3]| ModelMarker {
            group: name.to_owned(),
            region: None,
            permutation: None,
            node: 0,
            frame: translation(at),
            local: translation(at),
        };
        let model = ObjectModel { markers: vec![marker("beam_start", [1.0, 0.0, 0.0]), marker("beam_end", [0.0, 2.0, 0.0])], ..ObjectModel::default() };
        let objects = LevelObjects { objects: vec![test_placed_object(0, "", turned)], models: vec![Arc::new(model)], ..LevelObjects::default() };
        let kit = documents(GameId::Halo3, Vec::new());
        let states = ObjectStates::new(Arc::new(objects), &ObjectClips::new(&kit.tags()));
        let beam = TagReference { group: Some(u32::from_be_bytes(*b"beam")), path: r"fx\beam".to_owned() };
        // The beam and where its two ends are: (start, far end).
        let ends = |end: u16| -> ([f32; 12], [f32; 12]) {
            let base = opened(GameId::Halo3, r"fx\beam", vec![([0.05; 2], [10.0; 2], vec![part(0, EffectPartKind::Other(beam.clone()), PartConditions::default())])]);
            let location = |name: &str| EffectLocation { marker: name.to_owned(), ..base.definition.locations[0].clone() };
            let definition = EffectDefinition {
                tag: base.definition.tag.clone(),
                game: GameId::Halo3,
                flags: base.definition.flags,
                death_delay: [0.0; 2],
                loop_start: None,
                always_visible_distance: 0.0,
                size_scale: 1.0,
                locations: vec![location("beam_start"), location("beam_end"), location("up")],
                events: vec![EffectEvent { delay: [0.05; 2], duration: [10.0; 2], skip_fraction: 0.0, parts: vec![part(0, EffectPartKind::Other(beam.clone()), PartConditions::default())], ce_particles: Vec::new() }],
            };
            let setup = EffectSetup { ends: vec![((0, 0), end)], ..EffectSetup::default() };
            let draws = Arc::new(EffectDraws::of(&definition, &setup));
            let effect = Arc::new(Opened { definition: Arc::new(definition), setup: Arc::new(setup), draws, name: base.name.clone(), unnamed: false });
            let (mut started, mut clock, at) = opened_world(GameId::Halo3, &[&effect]);
            let host = EffectHost::Object(MarkerAt { object: ObjectIndex(0), marker: None, node: 0, local: IDENTITY_TRANSFORM, follow: Follow::Node });
            let id = started.play(&effect.definition.tag, host, EffectTrigger::Named, UNSCALED, at).expect("the effect is opened");
            let step = clock.advance_ticks(6);
            started.step(&states, &ObjectMoment { time: clock.seconds(), dt: step.seconds() as f32, step, eyes: &[] });
            let part = started.parts().find(|part| part.run.id == id && part.part.index == 0).expect("the beam is made");
            let far = part.end.expect("it has a far end");
            (started.frame(part.run, &part.place, &states), started.frame(part.run, &far, &states))
        };
        let close = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-5);
        let (start, far) = ends(2);
        assert!(close(&start[9..12], &[10.0, 19.0, 30.0]), "the start at its marker: {start:?}");
        assert!(close(&far[9..12], &[10.0, 20.0, 30.0]), "the far end at the origin: {far:?}");
        assert!(close(&far[0..3], &[0.0, 0.0, -1.0]), "looking along the object's up: {far:?}");
        let (control_start, control_far) = ends(1);
        assert!(close(&control_far[9..12], &[8.0, 20.0, 30.0]), "the control's far end at its marker: {control_far:?}");
        assert!(close(&control_start, &start), "the start does not hang on the far end");
    }
}
