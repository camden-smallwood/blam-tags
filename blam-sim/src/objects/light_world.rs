//! The lights of a world that hang on objects or come from effects: where each
//! stands, how it shines, and which clusters list it. A level's own lights
//! (scenario, structure) are not among them.
//!
//! An object's light is there as long as its object is, dark or not. One that
//! an effect's part makes comes and goes by one of two rules:
//! - `light_new_unattached` makes it as a pass of its event begins, and it lives
//!   `destroy light after` seconds, whether or not the event or the effect still
//!   runs; at 0 or less it stays (Ares `lights.cpp:762`, `effects.cpp:6499`);
//! - a cheap light, and a `light` of Halo 4 and Halo 2 Anniversary, is added
//!   each frame its event runs (`EffectsSubmitCheapAttachment`, Halo 4 X360
//!   0x82F0A568; Reach 0x140372B60) and is nothing between.

use crate::effects::effect_world::{CarriedNow, PartKey, WorldStep};
use crate::effects::effects::definition::{EffectDefinition, EffectPart, EffectPartKind};
use crate::effects::effects::placement::PlaceAt;
use crate::effects::effects::started::{EffectHost, PartAt, RunId, StartedEffect};
use crate::game::game_rules::{GameRules, HALO1_TICK_RATE};
use crate::objects::light_definitions::{CheapLightDefinition, LightDefinition, LitLight};
use crate::objects::light_locations::{LightListing, LightOwner, LightSearch};
use crate::objects::light_priority::LightPriority;
use crate::objects::light_rules::{LightRules, LooseWeapon};
use crate::objects::object_attachments::{Carried, Scales};
use crate::objects::object_functions::names::{FunctionName, FunctionValue, FunctionsAt};
use crate::objects::object_markers::MarkerAt;
use crate::objects::object_placement::{LevelObjects, ObjectIndex, ObjectOrigin, ObjectType};
use crate::objects::object_states::ObjectStates;
use blam_tags::game::GameId;
use blam_tags::math::real_math::{BoundingSphere, distance};
use blam_tags_definitions::runtime::TagReference;
use std::collections::BTreeMap;
use std::sync::Arc;

/// The first `PartKey::run` of the lights objects hang on themselves, by their
/// object. Below it a run is an effect's.
const ATTACHMENTS: u32 = 0x8000_0000;

/// A light that is made once counts as made half a tick before its event
/// begins, so that a step on the very tick has it.
const HALF_TICK: f64 = 0.5 / 60.0;

/// Two passes of an event never begin closer to each other than this.
const SAME_PASS: f64 = 1e-4;

/// How much larger than it is listed a light may get before it is listed again.
const LISTED_SLACK: f32 = 1e-3;

/// Which views draw a light, and with what.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LightPolicy {
    pub first_person_only: bool,
    pub third_person_only: bool,
    pub no_shadow: bool,
    pub no_specular: bool,
    pub never_priority_cull: bool,
    /// `None`: the game has no priorities (Halo CE, Halo 2) or it is a cheap
    /// light. Reach takes 120 cheap lights a frame in the order structure,
    /// visible objects, effects ([`LightRules::cheap_lights`]).
    pub priority: Option<LightPriority>,
}

/// One light of a [`LightWorld`] as of its last step.
#[derive(Debug, Clone)]
pub struct RunningLight {
    pub key: PartKey,
    /// The object it hangs on, or the one its effect hangs on.
    pub object: Option<ObjectIndex>,
    pub tag: TagReference,
    pub cheap: bool,
    /// `None`: dark at the moment (it keeps its place in the list and in each
    /// game's limit rule).
    pub lit: Option<LitLight>,
    /// What it hangs on lets it shine: a shown object, no weapon that keeps it
    /// dark while nobody holds it.
    pub on: bool,
    pub search: LightSearch,
    /// `Surroundings::light_listing(&search)`, worked out again when the light
    /// has moved. `None` in a preview too: there `LightPartition::everywhere`.
    pub listing: Option<LightListing>,
    pub made_by_effect: bool,
    pub policy: LightPolicy,
}

/// What a light shines by.
#[derive(Debug, Clone)]
enum Source {
    Light(Arc<LightDefinition>),
    Cheap(Arc<CheapLightDefinition>),
}

/// What the `light` tags of all games say alike.
struct Common<'a> {
    tag: &'a TagReference,
    policy: LightPolicy,
    /// Whether it shines on a weapon nobody holds, where the game asks.
    always_on: bool,
    /// How many seconds one lives that an effect made; `None`: for good.
    life: Option<f32>,
}

fn common(definition: &LightDefinition) -> Common<'_> {
    let above_zero = |seconds: f32| (seconds > 0.0).then_some(seconds);
    match definition {
        LightDefinition::Halo1(light) => Common {
            tag: &light.tag,
            policy: LightPolicy { no_shadow: true, no_specular: light.no_specular, ..LightPolicy::default() },
            always_on: false,
            // `lights_preprocess_scene`: past its duration it is none, one
            // without a duration at once.
            life: Some(light.duration_ticks / HALO1_TICK_RATE),
        },
        LightDefinition::Halo2(light) => Common {
            tag: &light.tag,
            policy: LightPolicy {
                first_person_only: light.first_person_only,
                third_person_only: light.third_person_only,
                no_shadow: light.no_shadow,
                no_specular: light.no_specular,
                ..LightPolicy::default()
            },
            always_on: false,
            life: above_zero(light.effect_duration),
        },
        LightDefinition::Halo3(light) => Common {
            tag: &light.tag,
            policy: LightPolicy {
                first_person_only: light.first_person_only,
                third_person_only: false,
                no_shadow: !light.shadow_casting,
                no_specular: false,
                never_priority_cull: light.never_priority_cull,
                priority: Some(light.priority),
            },
            always_on: false,
            life: above_zero(light.destroy_after),
        },
        LightDefinition::Reach(light) => Common {
            tag: &light.tag,
            policy: LightPolicy {
                first_person_only: light.first_person_only,
                third_person_only: false,
                no_shadow: !light.shadow_casting,
                no_specular: !light.specular,
                never_priority_cull: light.never_priority_cull,
                priority: Some(light.priority),
            },
            always_on: light.always_on_for_weapon,
            life: above_zero(light.destroy_after),
        },
        LightDefinition::Halo4(light) => Common {
            tag: &light.tag,
            policy: LightPolicy {
                first_person_only: light.first_person_only,
                third_person_only: false,
                no_shadow: !light.shadow_casting,
                no_specular: light.specular <= 0.0,
                never_priority_cull: light.never_priority_cull,
                // Numbers of the code, the same in Halo 2 Anniversary.
                priority: Some(LightPriority::of(GameId::Halo4, "", "", "")),
            },
            always_on: light.always_on_for_weapon,
            life: above_zero(light.destroy_after),
        },
    }
}

impl Source {
    /// Of a part that makes a light.
    fn of_part(part: &EffectPart) -> Option<Self> {
        match &part.kind {
            EffectPartKind::Light(light) => Some(Self::Light(Arc::clone(light))),
            EffectPartKind::CheapLight(light) => Some(Self::Cheap(Arc::clone(light))),
            EffectPartKind::Particles(_)
            | EffectPartKind::Trail(_)
            | EffectPartKind::Volume(_)
            | EffectPartKind::Tracer(_)
            | EffectPartKind::Flare(_)
            | EffectPartKind::CheapEmitter(_)
            | EffectPartKind::Ripple(_)
            | EffectPartKind::ScreenEffect(_)
            | EffectPartKind::Liquid(_)
            | EffectPartKind::CeSystem(_)
            | EffectPartKind::Shield(_)
            | EffectPartKind::Camo(_)
            | EffectPartKind::Decal(_)
            | EffectPartKind::Projectile(_)
            | EffectPartKind::Effect(_)
            | EffectPartKind::Sound(_)
            | EffectPartKind::Object(_)
            | EffectPartKind::Other(_) => None,
        }
    }

    fn is(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Light(light), Self::Light(other)) => Arc::ptr_eq(light, other),
            (Self::Cheap(light), Self::Cheap(other)) => Arc::ptr_eq(light, other),
            (Self::Light(_), Self::Cheap(_)) | (Self::Cheap(_), Self::Light(_)) => false,
        }
    }

    /// Whether an effect adds it anew each frame, and does not make it once.
    fn is_added_each_frame(&self) -> bool {
        match self {
            Self::Light(light) => matches!(**light, LightDefinition::Halo4(_)),
            Self::Cheap(_) => true,
        }
    }

    /// How many seconds one lives that an effect made; `None`: for good.
    fn life(&self) -> Option<f32> {
        match self {
            Self::Light(light) => common(light).life,
            Self::Cheap(_) => None,
        }
    }

    /// It as it shines `now`, `before` being itself at the last step; none when
    /// it is off, or too dark or too small for the game to make.
    fn lit(&self, now: &CarriedNow<'_>, key: PartKey, rules: &LightRules, before: Option<&LitLight>) -> Option<LitLight> {
        let light = match self {
            Self::Cheap(light) => return light.lit(now),
            Self::Light(light) => light,
        };
        let (lit, color, radius) = match &**light {
            LightDefinition::Halo1(light) => {
                let before = if let Some(LitLight::Halo1(before)) = before { Some(before) } else { None };
                let lit = light.lit_after(now, before)?;
                let (color, radius) = (lit.color, lit.radius);
                (LitLight::Halo1(lit), color, radius)
            }
            // These two test the color themselves: Halo 2 before its brightness
            // is in, Halo 4 before its target color is.
            LightDefinition::Halo2(light) => return light.lit(now, key).map(LitLight::Halo2),
            LightDefinition::Halo4(light) => return light.lit(now).map(LitLight::Halo4),
            LightDefinition::Halo3(light) => {
                let lit = light.lit(now)?;
                let (color, radius) = (lit.color, lit.geometry.radius);
                (LitLight::Halo3(lit), color, radius)
            }
            LightDefinition::Reach(light) => {
                let lit = light.lit(now)?;
                let (color, [end, _]) = (lit.color, lit.range);
                (LitLight::Reach(lit), color, end)
            }
        };
        (radius > rules.least_radius && rules.dark.lets(color)).then_some(lit)
    }

    fn reach(&self, now: &CarriedNow<'_>) -> BoundingSphere {
        match self {
            Self::Light(light) => light.reach(now),
            Self::Cheap(light) => light.reach(now),
        }
    }

    /// The last point Halo 4 looks for it at.
    fn beyond(&self, now: &CarriedNow<'_>, bounds: &BoundingSphere) -> Option<[f32; 3]> {
        match self {
            Self::Light(light) => match &**light {
                LightDefinition::Halo4(light) => Some(light.beyond(now, bounds)),
                LightDefinition::Halo1(_) | LightDefinition::Halo2(_) | LightDefinition::Halo3(_) | LightDefinition::Reach(_) => None,
            },
            Self::Cheap(_) => None,
        }
    }

    /// Whether it changes with time alone on an object.
    fn animates(&self) -> bool {
        match self {
            Self::Light(light) => light.animates(),
            Self::Cheap(light) => light.animates(),
        }
    }

    /// Whether one that an effect made changes with its age.
    fn ages(&self) -> bool {
        match self {
            Self::Light(light) => match &**light {
                LightDefinition::Reach(light) => light.ages(),
                LightDefinition::Halo1(_) | LightDefinition::Halo2(_) | LightDefinition::Halo3(_) | LightDefinition::Halo4(_) => light.animates(),
            },
            Self::Cheap(light) => light.animates(),
        }
    }

    /// Whether it reads object functions besides its scales.
    fn reads_functions(&self) -> bool {
        match self {
            Self::Light(light) => !light.function_names().is_empty(),
            Self::Cheap(_) => false,
        }
    }
}

/// Whether `object` is a weapon that nobody holds: one placed alone. A weapon
/// opened by itself is looked at as if somebody held it.
fn is_loose_weapon(objects: &LevelObjects, object: ObjectIndex) -> bool {
    objects
        .get(object)
        .is_some_and(|object| object.kind == ObjectType::Weapon && object.parent.is_none() && object.origin != ObjectOrigin::Opened)
}

/// Where the lights of `object` are listed when their own place is in no
/// cluster: where the object they all hang on is.
fn owner_of(states: &ObjectStates, object: ObjectIndex) -> Option<LightOwner> {
    let root = states.row(states.objects().get(object)?.root);
    Some(LightOwner { sphere: root.sphere, position: place_of(&root.transform) })
}

fn place_of(frame: &[f32; 12]) -> [f32; 3] {
    [frame[9], frame[10], frame[11]]
}

/// A light and what it was last worked out from.
#[derive(Debug, Clone)]
struct Row {
    light: RunningLight,
    source: Source,
    always_on: bool,
    /// Its frame at the last step.
    frame: Option<[f32; 12]>,
    /// Its search and its listing are of that frame and of the world as it is.
    listed: bool,
}

impl Row {
    fn new(key: PartKey, object: Option<ObjectIndex>, source: Source, made_by_effect: bool) -> Self {
        let (tag, cheap, policy, always_on) = match &source {
            Source::Light(light) => {
                let common = common(light);
                (common.tag.clone(), false, common.policy, common.always_on)
            }
            // `render_object_attachments` asks a cheap light's object nothing.
            Source::Cheap(light) => (light.tag.clone(), true, LightPolicy { no_shadow: true, no_specular: true, ..LightPolicy::default() }, true),
        };
        let nowhere = LightSearch { point: [0.0; 3], bounds: BoundingSphere::default(), falls_back: true, owner: None, end: None };
        let light = RunningLight { key, object, tag, cheap, lit: None, on: false, search: nowhere, listing: None, made_by_effect, policy };
        Self { light, source, always_on, frame: None, listed: false }
    }

    /// Whether what it hangs on leaves it dark: a hidden object, or a weapon
    /// nobody holds.
    fn is_off(&self, states: &ObjectStates, rules: &LightRules) -> bool {
        let Some(object) = self.light.object else { return false };
        if !states.row(object).shown {
            return true;
        }
        !self.light.cheap
            && is_loose_weapon(states.objects(), object)
            && match rules.loose_weapon {
                LooseWeapon::Shines => false,
                LooseWeapon::AlwaysDark => true,
                LooseWeapon::UnlessAlwaysOn => !self.always_on,
            }
    }

    /// Works it out as it is `now`, dark unless `on`. Whether it is listed
    /// otherwise than before.
    fn shine(&mut self, now: &CarriedNow<'_>, on: bool, cx: &WorldStep<'_>) -> bool {
        let rules = GameRules::of(Some(cx.states.objects().game)).lights;
        let before = self.light.lit.take();
        self.light.on = on && !self.is_off(cx.states, rules);
        if self.light.on {
            self.light.lit = self.source.lit(now, self.light.key, rules, before.as_ref());
        }
        let bounds = self.source.reach(now);
        let listed = &self.light.search.bounds;
        let owner = self.light.object.and_then(|object| owner_of(cx.states, object));
        let within = distance(bounds.center, listed.center) + bounds.radius <= listed.radius + LISTED_SLACK;
        let stays = self.listed && self.frame == Some(now.frame) && within && self.light.search.owner == owner;
        (self.frame, self.listed) = (Some(now.frame), true);
        if stays {
            return false;
        }
        self.light.search = LightSearch {
            point: place_of(&now.frame),
            bounds,
            falls_back: rules.shadow_lights_fall_back || self.light.policy.no_shadow,
            owner,
            end: self.source.beyond(now, &bounds),
        };
        let listing = cx.around.light_listing(&self.light.search);
        let changed = listing != self.light.listing;
        self.light.listing = listing;
        changed
    }
}

/// How a light hangs on its object.
#[derive(Debug, Clone)]
enum Hung {
    Light(Carried<LightDefinition>),
    Cheap(Carried<CheapLightDefinition>),
}

impl Hung {
    fn now<'s>(&self, states: &'s ObjectStates) -> CarriedNow<'s> {
        match self {
            Self::Light(light) => states.now(light),
            Self::Cheap(light) => states.now(light),
        }
    }

    fn at(&self) -> &MarkerAt {
        match self {
            Self::Light(light) => &light.at,
            Self::Cheap(light) => &light.at,
        }
    }

    fn scales(&self) -> Scales {
        match self {
            Self::Light(light) => light.scales,
            Self::Cheap(light) => light.scales,
        }
    }
}

/// A light that an object hangs on itself.
#[derive(Debug, Clone)]
struct AttachedLight {
    row: Row,
    hung: Hung,
    /// It reads neither a function nor a clock, so it is as it was while its
    /// object is.
    steady: bool,
    /// Of its object, at the last step.
    revision: Option<u64>,
}

impl AttachedLight {
    fn new(key: PartKey, hung: Hung) -> Self {
        let source = match &hung {
            Hung::Light(light) => Source::Light(Arc::clone(&light.definition)),
            Hung::Cheap(light) => Source::Cheap(Arc::clone(&light.definition)),
        };
        let Scales { primary, secondary } = hung.scales();
        let steady = primary.is_none() && secondary.is_none() && !source.reads_functions() && !source.animates();
        Self { row: Row::new(key, Some(hung.at().object), source, false), hung, steady, revision: None }
    }

    /// Whether it is listed otherwise than before.
    fn step(&mut self, cx: &WorldStep<'_>) -> bool {
        let revision = Some(cx.states.revision(self.hung.at().object));
        if self.steady && self.revision == revision {
            return false;
        }
        self.revision = revision;
        self.row.shine(&self.hung.now(cx.states), true, cx)
    }
}

/// What tells whether a light that an effect made is still there.
#[derive(Debug, Clone, Copy)]
enum Clock {
    /// Its own, from when it was made.
    Own { made: f64, life: Option<f32> },
    /// Its event: the step that last saw it run.
    Event { seen: u64 },
}

/// A light that an effect's part made.
#[derive(Debug, Clone)]
struct MadeLight {
    row: Row,
    /// The part and the place that made it.
    by: PartKey,
    clock: Clock,
    place: PlaceAt,
    /// Where it stays, when it does not follow its place.
    stays: Option<[f32; 12]>,
    /// On a projectile, with which it goes.
    in_flight: bool,
    scales: [FunctionValue; 2],
    change_color: Option<u8>,
    /// While this is off, it is dark.
    switch: FunctionName,
    /// Seconds since it was made; of one that is added each frame, how much of
    /// its event is over.
    age: f32,
    moves: bool,
}

impl MadeLight {
    fn now<'s>(&self, frame: [f32; 12], states: &'s ObjectStates) -> CarriedNow<'s> {
        let object = self.row.light.object;
        CarriedNow {
            object,
            frame,
            functions: object.map_or(FunctionsAt::EMPTY, |object| states.functions(object)),
            change_color: object.zip(self.change_color).and_then(|(object, slot)| states.row(object).change_colors.get(usize::from(slot)).copied()),
            scales: self.scales,
            time: states.time(),
            age: self.age,
            made_by_effect: true,
        }
    }

    /// Where it is now; what no object holds stays where it was once its effect
    /// is forgotten.
    fn frame(&self, cx: &WorldStep<'_>) -> Option<[f32; 12]> {
        if self.stays.is_some() {
            return self.stays;
        }
        if let Some(at) = self.place.marker() {
            return Some(cx.states.marker(at));
        }
        let run = cx.started.get(RunId(self.by.run));
        run.map(|run| cx.started.frame(run, &self.place, cx.states)).or(self.row.frame)
    }

    /// Whether it is listed otherwise than before; none when it is over.
    /// `step`: the number of this one.
    fn step(&mut self, step: u64, cx: &WorldStep<'_>) -> Option<bool> {
        let time = cx.moment.time;
        match self.clock {
            Clock::Own { made, life } => {
                let age = (time - made) as f32;
                let ended = |run: &StartedEffect| run.ended.is_some_and(|ended| ended <= time);
                let lost = self.in_flight && cx.started.get(RunId(self.by.run)).is_none_or(ended);
                if age < 0.0 || life.is_some_and(|life| age >= life) || lost {
                    return None;
                }
                self.age = age;
            }
            Clock::Event { seen } if seen != step => return None,
            Clock::Event { .. } => {}
        }
        let now = self.now(self.frame(cx)?, cx.states);
        let on = now.functions.get(self.switch).or_zero() > 0.0;
        Some(self.row.shine(&now, on, cx))
    }
}

/// Whether only the first pass of `event` makes a light: `event_generate_part`
/// makes one only while the event is not `_event_running_already` (Ares
/// `effects.cpp:6499`), which `effect_start_event` sets after its first start
/// unless the effect has `do not re-use parts when looping`
/// (`effects.cpp:5544`), and `effect_set_event` clears only when the event datum
/// moves to another event index (`effects.cpp:4084`). So the events of a
/// parallel effect, or one that loops back to itself, light once. Halo CE's and
/// Halo 2's light each time.
fn lights_once(effect: &EffectDefinition, event: usize, every_pass: bool) -> bool {
    match effect.game {
        GameId::HaloCe | GameId::Halo2 => return false,
        GameId::Halo3
        | GameId::Halo3Odst
        | GameId::HaloReach
        | GameId::Halo4
        | GameId::Halo2Amp
        | GameId::CampaignEvolved
        | GameId::Halo5
        | GameId::HaloCeSpeartest => {}
    }
    let start = usize::from(effect.loop_start.unwrap_or(0));
    let same_event_again = effect.flags.parallel_events || effect.events.len().saturating_sub(start) <= 1 || event < start;
    effect.flags.reuse_parts && same_event_again && !every_pass
}

/// When the light that `part` has at `time` was made, on the world's clock;
/// none before its event first begins. `once`: a later pass makes no other.
/// What passes after the effect stopped makes none.
fn born_at(part: &PartAt<'_>, once: bool, time: f64) -> Option<f64> {
    let StartedEffect { times, began, ended, .. } = part.run;
    let ran = ended.map_or(time, |ended| time.min(ended)) - began;
    if once {
        let first = f64::from(times.begins_at(part.event)?) - HALF_TICK;
        return (ran >= first).then_some(began + first);
    }
    times.since_begun(part.event, ran).map(|since| began + ran - since)
}

/// The scales of its effect as the game gives them to a light that `part`
/// makes.
fn scales_of(part: &PartAt<'_>, source: &Source, cx: &WorldStep<'_>) -> [FunctionValue; 2] {
    given_scales(part.run.definition.game, source, cx.started.now(part, cx.states).scales, part.part.type_specific)
}

/// What a light `source` gets of its effect's `scales`. Halo CE's, Halo 2's,
/// Halo 3's, ODST's and Reach's `light` takes only those that its part asks for
/// (`type_specific`), all but Halo 2's as one product. Halo 3 Sapien 0x1405013D4
/// makes it of the effect's two values (ODST 0x140568E97, Reach 0x1405CBC05) and
/// leaves it in the light, whose lens flare alone reads it.
fn given_scales(game: GameId, source: &Source, scales: [FunctionValue; 2], type_specific: [bool; 2]) -> [FunctionValue; 2] {
    let asked: [FunctionValue; 2] = std::array::from_fn(|at| if type_specific[at] { scales[at] } else { FunctionValue::ON });
    let one = |[a, b]: [f32; 2]| [FunctionValue { value: a * b, on: true }, FunctionValue::ON];
    match (game, source) {
        (GameId::HaloCe, _) => one(asked.map(|scale| scale.value)),
        (GameId::Halo2, _) => asked,
        (GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::CampaignEvolved, Source::Light(_)) => one(asked.map(FunctionValue::or_zero)),
        (
            GameId::Halo3
            | GameId::Halo3Odst
            | GameId::HaloReach
            | GameId::Halo4
            | GameId::Halo2Amp
            | GameId::CampaignEvolved
            | GameId::Halo5
            | GameId::HaloCeSpeartest,
            _,
        ) => scales,
    }
}

/// A place where a part of a running effect makes lights.
#[derive(Debug, Clone, Copy, Default)]
struct Spot {
    /// When its last one was made.
    made: Option<f64>,
    /// How many it made.
    count: u32,
    /// The step that last saw its effect.
    seen: u64,
}

/// All lights that hang on objects or come from effects, of a level and of a
/// preview alike.
#[derive(Debug, Clone, Default)]
pub struct LightWorld {
    /// By key: by object, its lights before its cheap lights, each in the order
    /// of its attachments and their markers.
    attached: Vec<AttachedLight>,
    /// By key: by run, event, part and marker.
    made: Vec<MadeLight>,
    /// By [`PartAt::key`], for the lights that are made once a pass.
    spots: BTreeMap<PartKey, Spot>,
    steps: u64,
    revision: u64,
}

impl LightWorld {
    /// `lights` and `cheap`: those that objects hang on themselves. An effect's
    /// come with their effect.
    pub(crate) fn new(lights: Vec<Carried<LightDefinition>>, cheap: Vec<Carried<CheapLightDefinition>>) -> Self {
        let mut world = Self::default();
        world.hang(lights, cheap);
        world
    }

    /// The lights of `family` go, those too that its effects made, and those it
    /// carries now come.
    pub(crate) fn replace(&mut self, family: &[ObjectIndex], lights: Vec<Carried<LightDefinition>>, cheap: Vec<Carried<CheapLightDefinition>>) {
        self.attached.retain(|light| !family.contains(&light.hung.at().object));
        self.made.retain(|light| light.row.light.object.is_none_or(|object| !family.contains(&object)));
        self.hang(lights, cheap);
        self.revision += 1;
    }

    /// What `family` hangs on itself is now `lights` and `cheap`: it draws
    /// other permutations. What its effects made stays.
    pub(crate) fn rehang(&mut self, family: &[ObjectIndex], lights: Vec<Carried<LightDefinition>>, cheap: Vec<Carried<CheapLightDefinition>>) {
        self.attached.retain(|light| !family.contains(&light.hung.at().object));
        self.hang(lights, cheap);
        self.revision += 1;
    }

    fn hang(&mut self, lights: Vec<Carried<LightDefinition>>, cheap: Vec<Carried<CheapLightDefinition>>) {
        let mut slots: BTreeMap<ObjectIndex, u32> = BTreeMap::new();
        for hung in lights.into_iter().map(Hung::Light).chain(cheap.into_iter().map(Hung::Cheap)) {
            let object = hung.at().object;
            let slot = slots.entry(object).or_default();
            self.attached.push(AttachedLight::new(PartKey { run: ATTACHMENTS | object.0, slot: *slot }, hung));
            *slot += 1;
        }
        self.attached.sort_by_key(|light| light.row.light.key);
    }

    /// The surroundings are others now: the next step lists every light anew.
    pub(crate) fn relist(&mut self) {
        for light in &mut self.attached {
            (light.row.listed, light.revision) = (false, None);
        }
        for light in &mut self.made {
            light.row.listed = false;
        }
    }

    /// After the effects' own step.
    pub(crate) fn step(&mut self, cx: &WorldStep<'_>) {
        self.steps += 1;
        let mut changed = self.make(cx);
        for light in &mut self.attached {
            changed |= light.step(cx);
        }
        let step = self.steps;
        self.made.retain_mut(|light| {
            let listed = light.step(step, cx);
            changed |= listed.unwrap_or(true);
            listed.is_some()
        });
        if changed {
            self.revision += 1;
        }
    }

    /// Makes the lights whose event has begun since the last step, and takes in
    /// how the others' effects stand. Whether there is a new one.
    fn make(&mut self, cx: &WorldStep<'_>) -> bool {
        let Self { made, spots, steps, .. } = self;
        let (step, time) = (*steps, cx.moment.time);
        let mut fresh: Vec<MadeLight> = Vec::new();
        let mut last: Option<PartAt<'_>> = None;
        for part in cx.started.parts() {
            let Some(source) = Source::of_part(part.part) else { continue };
            let game = part.run.definition.game;
            let same_part = |last: PartAt<'_>| last.run.id == part.run.id && last.event == part.event && std::ptr::eq(last.part, part.part);
            // Halo 2 makes one at the first marker alone.
            if last.replace(part).is_some_and(same_part) && game == GameId::Halo2 {
                continue;
            }
            let standing = made.binary_search_by_key(&part.key, |light| light.row.light.key).ok();
            let (key, clock, age) = if source.is_added_each_frame() {
                let Some(age) = part.age(time).filter(|_| !cx.started.hides(part.run, cx.states)) else { continue };
                if let Some(light) = standing.and_then(|at| made.get_mut(at)) {
                    (light.age, light.clock) = (age, Clock::Event { seen: step });
                    (light.scales, light.stays) = (scales_of(&part, &source, cx), part.left);
                    continue;
                }
                (part.key, Clock::Event { seen: step }, age)
            } else {
                let life = source.life();
                // One for good is not made a second time over the first.
                let once = life.is_none() || lights_once(&part.run.definition, part.event, part.part.every_pass);
                let Some(born) = born_at(&part, once, time) else { continue };
                let spot = spots.entry(part.key).or_default();
                spot.seen = step;
                if spot.made.is_some_and(|made| (made - born).abs() < SAME_PASS) {
                    // The others' keep the scale they had as they were made
                    // (Halo 3 Sapien 0x1409670A0 alone writes it).
                    if let Some(light) = standing.and_then(|at| made.get_mut(at)).filter(|_| game == GameId::Halo2) {
                        light.scales = scales_of(&part, &source, cx);
                    }
                    continue;
                }
                spot.made = Some(born);
                // Halo CE's of one place live side by side, each with a number
                // of its own above the event's, which stays under 32.
                let key = if game == GameId::HaloCe { PartKey { slot: part.key.slot | (spot.count & 0xFF) << 24, ..part.key } } else { part.key };
                spot.count = spot.count.wrapping_add(1);
                let age = time - born;
                if life.is_some_and(|life| age >= f64::from(life)) {
                    continue;
                }
                let place = part.left.unwrap_or_else(|| cx.started.frame(part.run, &part.place, cx.states));
                made.retain(|old| !replaces(&part, &source, &place, old));
                (key, Clock::Own { made: born, life }, age as f32)
            };
            let object = part.place.marker().map(|at| at.object);
            let moves = match clock {
                Clock::Event { .. } => part.run.times.moves() || source.animates(),
                Clock::Own { life, .. } => life.is_some() || source.ages(),
            };
            fresh.push(MadeLight {
                // Halo 2's go dark with the function that scales their effect.
                switch: if game == GameId::Halo2 && object.is_some() { part.run.scales.primary } else { FunctionName::NONE },
                scales: scales_of(&part, &source, cx),
                change_color: part.change_color,
                row: Row::new(key, object, source, true),
                by: part.key,
                clock,
                place: part.place,
                stays: part.left,
                in_flight: matches!(part.run.host, EffectHost::Flight { .. }),
                age,
                moves,
            });
        }
        spots.retain(|_, spot| spot.seen == step);
        let any = !fresh.is_empty();
        if any {
            made.append(&mut fresh);
            made.sort_by_key(|light| light.row.light.key);
        }
        any
    }

    fn rows(&self) -> impl Iterator<Item = &Row> {
        self.attached.iter().map(|light| &light.row).chain(self.made.iter().map(|light| &light.row))
    }

    fn attached_at(&self, key: PartKey) -> Option<&AttachedLight> {
        let at = self.attached.binary_search_by_key(&key, |light| light.row.light.key).ok()?;
        self.attached.get(at)
    }

    fn made_at(&self, key: PartKey) -> Option<&MadeLight> {
        let at = self.made.binary_search_by_key(&key, |light| light.row.light.key).ok()?;
        self.made.get(at)
    }

    fn row(&self, key: PartKey) -> Option<&Row> {
        if key.run & ATTACHMENTS != 0 { self.attached_at(key).map(|light| &light.row) } else { self.made_at(key).map(|light| &light.row) }
    }

    /// Every light: objects' own by object, then effects' by run.
    pub fn iter(&self) -> impl Iterator<Item = &RunningLight> {
        self.rows().map(|row| &row.light)
    }

    pub fn get(&self, key: PartKey) -> Option<&RunningLight> {
        self.row(key).map(|row| &row.light)
    }

    /// The definition light `key` shines by, its flare too; none for a cheap
    /// light.
    pub fn definition(&self, key: PartKey) -> Option<&Arc<LightDefinition>> {
        match &self.row(key)?.source {
            Source::Light(light) => Some(light),
            Source::Cheap(_) => None,
        }
    }

    /// What light `key` is worked out by, as of the last step: for its flare,
    /// which may show while the light itself is dark.
    pub fn now<'s>(&self, key: PartKey, states: &'s ObjectStates) -> Option<CarriedNow<'s>> {
        if key.run & ATTACHMENTS != 0 {
            return self.attached_at(key).map(|light| light.hung.now(states));
        }
        let light = self.made_at(key)?;
        Some(light.now(light.row.frame?, states))
    }

    /// How much of light `key` a camera `distance` away sees: Halo 4's and Halo
    /// 2 Anniversary's fades by the camera's distance. 1 in every other game:
    /// Halo 2's fades by its sphere
    /// ([`H2LightDefinition::fade`](crate::objects::lights_halo2::H2LightDefinition::fade)),
    /// and Reach's `near fading distance` stands in the lit light.
    pub fn camera_fade(&self, key: PartKey, distance: f32) -> f32 {
        let Some(row) = self.row(key) else { return 1.0 };
        match &row.source {
            Source::Light(light) => match &**light {
                LightDefinition::Halo4(light) => light.camera_fade(distance),
                LightDefinition::Halo1(_) | LightDefinition::Halo2(_) | LightDefinition::Halo3(_) | LightDefinition::Reach(_) => 1.0,
            },
            // An object's cheap light does not fade.
            Source::Cheap(light) if row.light.made_by_effect => light.camera_fade(distance),
            Source::Cheap(_) => 1.0,
        }
    }

    /// How much of light `key`'s lens flare an eye at `eye` is left: Halo 2
    /// fades it as it fades the light. Halo 4 and Halo 2 Anniversary fade a
    /// light by the camera where they draw it (H4 Sapien 0x140C5BB20), and
    /// submit the flares of the visible lights without (0x140C7F680, H2AMP
    /// 0x140C7DD00).
    pub fn flare_fade(&self, key: PartKey, eye: [f32; 3]) -> f32 {
        if let Some(row) = self.row(key)
            && let Source::Light(light) = &row.source
            && let LightDefinition::Halo2(definition) = &**light
            && let Some(LitLight::Halo2(lit)) = &row.light.lit
        {
            definition.fade(lit, eye)
        } else {
            1.0
        }
    }

    /// Changes when a light was added, went away or is listed otherwise than
    /// before, in other clusters or with other bounds: `LightPartition` is built
    /// again only then.
    pub fn list_revision(&self) -> u64 {
        self.revision
    }

    /// Whether a view that stands still sees any of them change though no
    /// object does.
    pub fn moves(&self) -> bool {
        self.attached.iter().any(|light| light.row.source.animates()) || self.made.iter().any(|light| light.moves)
    }
}

/// Whether `old` goes when `part` makes a light by `source` at `place`: a part
/// has one light a marker, and a light for good stays until its effect, started
/// again, makes it anew. Halo CE's live side by side.
fn replaces(part: &PartAt<'_>, source: &Source, place: &[f32; 12], old: &MadeLight) -> bool {
    if old.by == part.key {
        return part.run.definition.game != GameId::HaloCe;
    }
    let object = part.place.marker().map(|at| at.object);
    source.life().is_none()
        && old.by.slot == part.key.slot
        && old.row.source.is(source)
        && old.place == part.place
        && old.row.light.object == object
        && (object.is_some() || old.row.frame.as_ref() == Some(place))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effects::effects::definition::{EffectEvent, EffectFlags};

    fn effect(game: GameId, events: usize, loop_start: Option<u16>, flags: EffectFlags) -> EffectDefinition {
        let event = || EffectEvent { delay: [0.0; 2], duration: [1.0; 2], skip_fraction: 0.0, parts: Vec::new(), ce_particles: Vec::new() };
        EffectDefinition {
            tag: TagReference { group: None, path: String::new() },
            game,
            flags,
            death_delay: [0.0; 2],
            loop_start,
            always_visible_distance: 0.0,
            size_scale: 1.0,
            locations: Vec::new(),
            events: std::iter::repeat_with(event).take(events).collect(),
        }
    }

    /// An event that follows itself, comes before the loop or runs beside the
    /// others makes its light once; one that the loop comes back to from
    /// another event, or whose parts are not used again, each time. Halo CE and
    /// Halo 2 know no such rule.
    #[test]
    fn an_event_that_loops_back_to_itself_lights_once() {
        let reuse = EffectFlags { reuse_parts: true, ..EffectFlags::default() };
        assert!(lights_once(&effect(GameId::Halo3, 1, None, reuse), 0, false));
        assert!(!lights_once(&effect(GameId::Halo3, 1, None, EffectFlags::default()), 0, false));
        assert!(!lights_once(&effect(GameId::HaloCe, 1, None, reuse), 0, false) && !lights_once(&effect(GameId::Halo2, 1, None, reuse), 0, false));
        let looped = effect(GameId::HaloReach, 3, Some(1), reuse);
        assert_eq!([0, 1, 2].map(|event| lights_once(&looped, event, false)), [true, false, false]);
        assert!(lights_once(&effect(GameId::HaloReach, 3, Some(1), EffectFlags { parallel_events: true, ..reuse }), 2, false));
        assert!(!lights_once(&effect(GameId::HaloReach, 1, None, reuse), 0, true));
    }

    /// The cheap light of an effect that no view's PVS has is not made (Halo 4
    /// Sapien 0x140648D50, 0x140653A90).
    #[test]
    fn a_hidden_halo_4_effect_has_no_cheap_light() {
        use crate::animations::clip_poses::ObjectClips;
        use crate::effects::effects::started::tests::part_in_view;
        use crate::effects::particles::collision_heap::ParticleHeap;
        use crate::effects::surroundings::GridSurroundings;
        use crate::game::world_clock::WorldClock;
        use crate::objects::lights::tests::curve;
        use crate::objects::object_lights_reach::CheapFalloff;
        use crate::objects::object_placement::LevelObjects;
        use crate::objects::object_states::{ObjectMoment, ObjectStates};
        use crate::render::rasterizer_performance_throttles::LevelThrottles;
        use crate::tag_files::test_kits::documents;
        for game in [GameId::Halo4, GameId::Halo2Amp] {
            let lights = |in_view| {
                let light = CheapLightDefinition {
                    tag: TagReference { group: None, path: String::new() },
                    color: curve(Some(1.0)),
                    intensity: curve(Some(1.0)),
                    radius: curve(Some(4.0)),
                    falloff: CheapFalloff::BeginRatio(0.5),
                    fades: [0.0; 3],
                    on_time: true,
                };
                let (started, time) = part_in_view(game, EffectPartKind::CheapLight(Arc::new(light)), in_view);
                let objects = LevelObjects { game, ..LevelObjects::default() };
                let mut world = LightWorld::new(Vec::new(), Vec::new());
                world.step(&WorldStep {
                    states: &ObjectStates::new(Arc::new(objects), &ObjectClips::new(&documents(game, Vec::new()).tags())),
                    started: &started,
                    around: &GridSurroundings { floor: -1.0e6 },
                    moment: ObjectMoment { time, dt: 1.0 / 60.0, step: WorldClock::new(60.0).advance_ticks(0), eyes: &[] },
                    throttles: &LevelThrottles::default(),
                    heap: &ParticleHeap::default(),
                });
                world.iter().count()
            };
            assert_eq!((lights(true), lights(false)), (1, 0), "{game}");
        }
    }

    /// Halo 3 wants one channel above its limit, Reach above a lower one, and
    /// Halo CE takes any light.
    #[test]
    fn a_dark_light_is_none() {
        let dim = [0.08, 0.05, 0.0];
        assert!(!LightRules::HALO3.dark.lets(dim) && LightRules::HALO3.dark.lets([0.09, 0.0, 0.0]));
        assert!(LightRules::REACH.dark.lets(dim) && !LightRules::REACH.dark.lets([0.01; 3]));
        assert!(LightRules::HALO1.dark.lets([0.0; 3]));
    }

    /// An object that is gone takes its lights with it, and the lights of the
    /// others stay: an edit replaces its family's lights with what it carries
    /// now, which for a deleted object is nothing.
    #[test]
    fn an_object_that_is_gone_takes_its_light() {
        use crate::objects::lights::tests::curve;
        use crate::objects::object_attachments::{CarriedSource, Scales};
        use crate::objects::object_definitions::AttachmentPolicy;
        use crate::objects::object_functions::names::FunctionName;
        use crate::objects::object_lights_reach::CheapFalloff;
        use crate::objects::object_markers::{Follow, MarkerAt};
        let cheap = Arc::new(CheapLightDefinition {
            tag: TagReference { group: None, path: String::new() },
            color: curve(Some(1.0)),
            intensity: curve(Some(1.0)),
            radius: curve(Some(4.0)),
            falloff: CheapFalloff::BeginRatio(0.5),
            fades: [0.0; 3],
            on_time: true,
        });
        let on = |object: u32| Carried {
            definition: Arc::clone(&cheap),
            at: MarkerAt { object: ObjectIndex(object), marker: None, node: 0, local: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], follow: Follow::Node },
            scales: Scales { primary: FunctionName::NONE, secondary: FunctionName::NONE },
            change_color: None,
            source: CarriedSource::Attachment { index: 0 },
            policy: AttachmentPolicy::default(),
        };
        let mut world = LightWorld::new(Vec::new(), vec![on(0), on(1)]);
        let owners = |world: &LightWorld| world.iter().map(|light| light.object).collect::<Vec<_>>();
        assert_eq!(owners(&world), [Some(ObjectIndex(0)), Some(ObjectIndex(1))]);
        let revision = world.list_revision();
        world.replace(&[ObjectIndex(0)], Vec::new(), Vec::new());
        assert_eq!(owners(&world), [Some(ObjectIndex(1))], "object 0 is gone, and its light");
        assert_ne!(world.list_revision(), revision);
        world.replace(&[ObjectIndex(1)], Vec::new(), vec![on(1)]);
        assert_eq!(owners(&world), [Some(ObjectIndex(1))], "control: an edit that keeps it hangs it again");
    }

    /// A light that changes with time keeps a still view drawing, and with it
    /// the flare the light submits, though nothing of the flare's own moves;
    /// a steady one does not.
    #[test]
    fn a_flare_moves_with_a_light_that_moves() {
        use crate::objects::lights::tests::curve;
        use crate::objects::object_attachments::CarriedSource;
        use crate::objects::object_definitions::AttachmentPolicy;
        use crate::objects::object_lights_reach::CheapFalloff;
        use crate::objects::object_markers::{Follow, MarkerAt};
        let light = |radius| Carried {
            definition: Arc::new(CheapLightDefinition {
                tag: TagReference { group: None, path: String::new() },
                color: curve(Some(1.0)),
                intensity: curve(Some(1.0)),
                radius,
                falloff: CheapFalloff::BeginRatio(0.5),
                fades: [0.0; 3],
                on_time: true,
            }),
            at: MarkerAt { object: ObjectIndex(0), marker: None, node: 0, local: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], follow: Follow::Node },
            scales: Scales { primary: FunctionName::NONE, secondary: FunctionName::NONE },
            change_color: None,
            source: CarriedSource::Attachment { index: 0 },
            policy: AttachmentPolicy::default(),
        };
        assert!(LightWorld::new(Vec::new(), vec![light(curve(None))]).moves(), "a radius that runs on time");
        assert!(!LightWorld::new(Vec::new(), vec![light(curve(Some(4.0)))]).moves(), "control: a steady light");
    }

    /// The cheap light of an effect that no view's PVS has is not submitted,
    /// so it takes none of the 120 places (Reach Sapien 0x1405C84B0).
    #[test]
    fn an_effect_out_of_view_has_no_cheap_light() {
        use crate::animations::clip_poses::ObjectClips;
        use crate::effects::effects::started::tests::started_in_view;
        use crate::effects::particles::collision_heap::ParticleHeap;
        use crate::effects::surroundings::GridSurroundings;
        use crate::game::world_clock::WorldClock;
        use crate::objects::lights::tests::curve;
        use crate::objects::object_lights_reach::CheapFalloff;
        use crate::objects::object_states::{ObjectMoment, ObjectStates};
        use crate::render::rasterizer_performance_throttles::LevelThrottles;
        use crate::tag_files::test_kits::documents;
        let lights = |in_view| {
            let light = CheapLightDefinition {
                tag: TagReference { group: None, path: String::new() },
                color: curve(Some(1.0)),
                intensity: curve(Some(1.0)),
                radius: curve(Some(4.0)),
                falloff: CheapFalloff::BeginRatio(0.5),
                fades: [0.0; 3],
                on_time: true,
            };
            let (started, time) = started_in_view(EffectPartKind::CheapLight(Arc::new(light)), in_view);
            let mut world = LightWorld::new(Vec::new(), Vec::new());
            world.step(&WorldStep {
                states: &ObjectStates::new(Arc::default(), &ObjectClips::new(&documents(GameId::HaloReach, Vec::new()).tags())),
                started: &started,
                around: &GridSurroundings { floor: -1.0e6 },
                moment: ObjectMoment { time, dt: 1.0 / 60.0, step: WorldClock::new(60.0).advance_ticks(0), eyes: &[] },
                throttles: &LevelThrottles::default(),
                heap: &ParticleHeap::default(),
            });
            world.iter().count()
        };
        assert_eq!((lights(true), lights(false)), (1, 0));
    }

    /// An effect's light of Halo 3, ODST and Reach gets the product of the
    /// scales that its part asks for; a Halo 4 light gets both as they are.
    #[test]
    fn an_effect_gives_its_light_the_scales_its_part_asks_for() {
        use crate::objects::object_lights_halo4::tests::light;
        let source = Source::Light(Arc::new(LightDefinition::Halo4(light(Some(1.0)))));
        let scales = [FunctionValue { value: 0.5, on: true }, FunctionValue { value: 0.25, on: true }];
        for game in [GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach] {
            let given = |asked| given_scales(game, &source, scales, asked)[0];
            assert_eq!([[true, true], [true, false], [false, true], [false, false]].map(|asked| given(asked).value), [0.125, 0.5, 0.25, 1.0], "{game:?}");
            let off = given_scales(game, &source, [FunctionValue { value: 0.5, on: false }, scales[1]], [true, false]);
            assert_eq!(off[0].value, 0.0, "{game:?}: a function that is off reads 0");
        }
        assert_eq!(given_scales(GameId::Halo4, &source, scales, [false, false]), scales, "the control");
    }

    /// Past its `Camera Distance Fade End` a Halo 4 light is gone, and its
    /// flare is not.
    #[test]
    fn a_halo_4_flare_outlasts_its_lights_camera_fade() {
        use crate::objects::object_attachments::CarriedSource;
        use crate::objects::object_definitions::AttachmentPolicy;
        use crate::objects::object_lights_halo4::tests::light;
        use crate::objects::object_markers::{Follow, MarkerAt};
        let hung = Carried {
            definition: Arc::new(LightDefinition::Halo4(light(Some(1.0)))),
            at: MarkerAt { object: ObjectIndex(0), marker: None, node: 0, local: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], follow: Follow::Node },
            scales: Scales { primary: FunctionName::NONE, secondary: FunctionName::NONE },
            change_color: None,
            source: CarriedSource::Attachment { index: 0 },
            policy: AttachmentPolicy::default(),
        };
        let world = LightWorld::new(vec![hung], Vec::new());
        let key = world.iter().next().expect("the light").key;
        assert_eq!(world.camera_fade(key, 30.0), 0.0, "the control: it fades out at 20");
        assert_eq!(world.flare_fade(key, [30.0, 0.0, 0.0]), 1.0);
    }
}
