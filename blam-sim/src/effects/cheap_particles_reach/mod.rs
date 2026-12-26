//! Cheap particles (`cheap_particle_emitter`, `cpem`) of Reach, Halo 4 and Halo
//! 2 Anniversary: one pool of 8192 the card spawns, moves and draws every
//! frame, from emitters that an effect's parts submit while their event runs.
//! Here is what the game does on the processor, one pool for a world and all
//! its emitters ([`CheapParticleWorld`]): which emitter spawns what, when and
//! from where. The renderer runs the kits' compute shaders by its steps.

use std::cell::Cell;
use std::ops::Range;
use std::sync::Arc;


use crate::effects::effect_world::{PartKey, WorldStep};
use crate::effects::effects::definition::EffectPartKind;
use crate::effects::effects::started::PartAt;
use crate::game::game_clock::{SimClock, StepPolicy};
use crate::game::game_rules::GameRules;
use crate::math::random_math::Random;
use crate::objects::object_attachments::{Carried, CarriedSource};
use crate::objects::object_functions::names::FunctionsAt;
use crate::objects::object_placement::ObjectIndex;
use crate::objects::object_states::ObjectStates;
use crate::effects::effect_lightprobe::effect_light;
use crate::tag_files::Tags;

mod cheap_particle_emitters;
mod cheap_particle_pool;
mod cheap_particle_type_library;
#[cfg(test)]
mod tests;

pub use cheap_particle_emitters::CheapEmitterDefinition;
pub use cheap_particle_pool::{CheapSpawn, CheapStep, MOST_PARTICLES};
pub use cheap_particle_type_library::{CheapLibrary, CheapTexels, CheapTurbulenceMap, CheapType};

use cheap_particle_emitters::{CheapSubmission, lod_scale, manhattan, turned_up};
use cheap_particle_pool::CheapPool;

/// The intensity an emitter is submitted at without a lightprobe: an
/// object's own (`c_object_renderer::render_object_attachments`, Reach Sapien
/// 0x140BDCA0B, Halo 4 0x140C9B157, Halo 2 Anniversary 0x140C9E3D7), and an
/// effect's that has none (Reach 0x1405C8999, Halo 4 0x140648C45, Halo 2
/// Anniversary 0x140646B3B).
const NO_PROBE_INTENSITY: f32 = 1.0;
/// How long an emitter that runs since before a moment has filled the pool.
const PRE_ROLL: f32 = 6.0;

/// The type texture's rows (`cheap_particles_common.hlsl`'s `TYPE_DATA_*`).
const PHYSICS: usize = 0;
const COLLISION: usize = 1;
const COLOR0: usize = 2;
const FADE: usize = 3;
const RENDER: usize = 4;

/// The first `PartKey::run` of the emitters that objects hang on themselves, by
/// their object. Below it a run is an effect's.
const ATTACHMENTS: u32 = 0x8000_0000;

/// The key of an emitter that an object hangs on itself: one of each
/// attachment for each of its markers.
fn key_of(emitter: &Carried<CheapEmitterDefinition>) -> PartKey {
    let attachment = match emitter.source {
        CarriedSource::Attachment { index } => index,
        CarriedSource::Effect(_) | CarriedSource::Widget { .. } | CarriedSource::Particle { .. } => u16::MAX,
    };
    let marker = emitter.at.marker.unwrap_or(u16::MAX);
    PartKey { run: ATTACHMENTS | emitter.at.object.0, slot: u32::from(attachment) << 16 | u32::from(marker) }
}

fn root_of(states: &ObjectStates, object: ObjectIndex) -> ObjectIndex {
    states.objects().get(object).map_or(object, |placed| placed.root)
}

/// An emitter in one step, wherever it comes from.
struct Emitter<'a> {
    key: PartKey,
    definition: &'a CheapEmitterDefinition,
    /// What it is a part of; none for an attachment.
    part: Option<PartAt<'a>>,
    frame: [f32; 12],
    /// Its object's.
    functions: Option<FunctionsAt<'a>>,
    /// `effect_scale` by what of it the part takes (`type-specific scale`); 0
    /// while its effect is off.
    scale: f32,
    intensity: f32,
    random: Random,
    /// The object it hangs on, which what it spawns is drawn with.
    owner: Option<ObjectIndex>,
}

impl Emitter<'_> {
    /// `effects_submit_cheap_attachments` and `add_emitter` at `time`: none
    /// unless its event is in its duration, and none at no scale, which the
    /// distance from the eye takes from too: from the nearest of `eyes`, as
    /// every player's view submits by its own. `needs_duration`: an event of no
    /// length never is in it. Its up is turned once there is room for it.
    fn submission(&self, eyes: &[[f32; 3]], time: f64, needs_duration: bool) -> Option<CheapSubmission> {
        if let Some(part) = &self.part {
            part.age(time)?;
            if needs_duration && !part.run.times.duration(part.event).is_some_and(|duration| duration > 0.0) {
                return None;
            }
        }
        let [fx, fy, fz, _, _, _, ux, uy, uz, x, y, z] = self.frame;
        let position = [x, y, z];
        let lod = eyes.iter().map(|&eye| lod_scale(self.definition.lod, manhattan(position, eye))).fold(0.0, f32::max);
        let scale = self.scale * lod;
        (scale > 0.0).then_some(CheapSubmission { position, forward: [fx, fy, fz], up: [ux, uy, uz], scale, intensity: self.intensity })
    }
}

/// What lights the particles of an effect's emitter at `at`: the
/// `get_intensity` of the effect's lightprobe (`effects_submit_cheap_attachments`,
/// Reach Sapien 0x1405C8999, Halo 4 0x140648C45, Halo 2 Anniversary
/// 0x140646B3B), which an effect has where a part asks for one
/// ([`effect_light`]). An emitter that does not `requires_lighting_sample`
/// packs the same lighting whatever it is given, so it is given 1 here even
/// where another part of its effect made the game take a sample (which differs
/// only for a sample of exactly 0 and no contrast, which packs a NaN).
fn intensity_of(definition: &CheapEmitterDefinition, part: &PartAt<'_>, at: [f32; 3], cx: &WorldStep<'_>) -> f32 {
    if !definition.requires_lighting_sample() {
        return NO_PROBE_INTENSITY;
    }
    effect_light(cx.states, cx.around, Some(part.run), at).map_or(NO_PROBE_INTENSITY, |light| light.intensity)
}

/// The cheap particles of a world: one ring of [`MOST_PARTICLES`] that all its
/// emitters write, objects' own first, then those of the running effects.
#[derive(Default)]
pub struct CheapParticleWorld {
    /// What every emitter runs by; none where none can run.
    library: Option<Arc<CheapLibrary>>,
    /// By object, each one's by attachment and marker.
    carried: Vec<Carried<CheapEmitterDefinition>>,
    /// Each emitter's draws, by key.
    randoms: Vec<(PartKey, Random)>,
    clock: SimClock,
    pool: CheapPool,
    /// What was submitted in the last step, by place among the step's emitters.
    submitted: Vec<(usize, CheapSubmission)>,
    /// The roots among [`Self::carriers`] that a view collected; none: all of
    /// them ([`Self::set_seen`]).
    seen: Option<Vec<ObjectIndex>>,
}

impl CheapParticleWorld {
    /// `carried`: the emitters that objects hang on themselves. `runnable`:
    /// every one that any effect can start, too. Without one there is no
    /// library, and nothing is ever stepped.
    pub(crate) fn new(carried: Vec<Carried<CheapEmitterDefinition>>, runnable: &[Arc<CheapEmitterDefinition>], tags: &Tags) -> Self {
        let mut world = Self::default();
        world.replace(&[], carried, runnable, tags);
        world
    }

    /// The emitters of `family` go, and those it hangs on itself now come. What
    /// they emitted lives on.
    pub(crate) fn replace(&mut self, family: &[ObjectIndex], carried: Vec<Carried<CheapEmitterDefinition>>, runnable: &[Arc<CheapEmitterDefinition>], tags: &Tags) {
        self.carried.retain(|emitter| !family.contains(&emitter.at.object));
        self.carried.extend(carried);
        self.carried.sort_by_key(key_of);
        self.randoms.retain(|(key, _)| {
            key.run & ATTACHMENTS == 0 || !family.contains(&ObjectIndex(key.run & !ATTACHMENTS))
        });
        if self.carried.is_empty() && runnable.is_empty() && self.pool.is_empty() {
            self.library = None;
        } else if let Some(library) = CheapLibrary::global(tags) {
            // A ring slot holds a packed type index, which only has meaning
            // against the library it was spawned with.
            if self.library.as_ref().is_none_or(|old| !Arc::ptr_eq(old, &library)) {
                self.pool.clear();
                self.submitted.clear();
                self.randoms.clear();
                self.clock = SimClock::default();
            }
            self.library = Some(library);
        } else {
            self.library = None;
            self.pool.clear();
            self.submitted.clear();
        }
    }

    /// What `family` hangs on itself is now `carried`: it draws other
    /// permutations. The library stays: it was made for every emitter an
    /// object can hang.
    pub(crate) fn rehang(&mut self, family: &[ObjectIndex], carried: Vec<Carried<CheapEmitterDefinition>>) {
        self.carried.retain(|emitter| !family.contains(&emitter.at.object));
        self.carried.extend(carried);
        self.carried.sort_by_key(key_of);
        self.randoms.retain(|(key, _)| {
            key.run & ATTACHMENTS == 0 || !family.contains(&ObjectIndex(key.run & !ATTACHMENTS))
        });
    }

    /// The roots of the objects that hang emitters on themselves, each once.
    pub fn carriers(&self, states: &ObjectStates) -> Vec<ObjectIndex> {
        let mut roots: Vec<_> = self.carried.iter().map(|emitter| root_of(states, emitter.at.object)).collect();
        roots.sort_unstable();
        roots.dedup();
        roots
    }

    /// Which of [`Self::carriers`] a view collected for the next step. A view
    /// submits what hangs on the objects it collected and no other's (Reach
    /// Sapien 0x140BDC8B0), a child with its root, which alone is tested
    /// (0x140A53C30). `None`, as in an object preview: every object's.
    pub fn set_seen(&mut self, roots: Option<Vec<ObjectIndex>>) {
        self.seen = roots;
    }

    /// As `c_player_view::render` (the 360's 0x82729774) does each frame: the
    /// emitters alive are submitted, then `s_cheap_particle_system::update`'s
    /// `update_particles` and `spawn_particles`. The first step starts a
    /// pre-roll before its moment, so a held pose has particles in flight.
    ///
    /// Spawning, update and drawing each ask the level's throttle (Reach Sapien
    /// 0x1405BBD40, 0x1405BC150, 0x1405BAD10; Halo 4 0x1406A7C30, 0x1406A7E60,
    /// 0x1406A7350).
    pub(crate) fn step(&mut self, cx: &WorldStep<'_>) {
        if cx.throttles.set.flags.disable_cheap_particles {
            return;
        }
        let Self { library, carried, randoms, clock, pool, submitted, seen } = self;
        let Some(library) = library.as_deref() else { return };
        let (states, started) = (cx.states, cx.started);
        let time = cx.moment.time;
        if clock.last().is_some_and(|last| cx.moment.time < last) {
            randoms.clear();
        }
        let from = clock.last().filter(|&last| last <= time).unwrap_or(time - f64::from(PRE_ROLL));
        // A new one draws from what started it and where, not from its place in
        // a list.
        let random_of = |key: PartKey, seed: u32| {
            randoms.binary_search_by_key(&key, |(key, _)| *key).map_or_else(|_| Random::seeded(&[seed, key.slot]), |at| randoms[at].1)
        };
        let mut emitters: Vec<Emitter<'_>> = Vec::new();
        let is_seen = |object| seen.as_ref().is_none_or(|seen| seen.contains(&root_of(states, object)));
        for emitter in carried.iter().filter(|emitter| states.row(emitter.at.object).shown && is_seen(emitter.at.object)) {
            let key = key_of(emitter);
            let now = states.now(emitter);
            emitters.push(Emitter {
                key,
                definition: &emitter.definition,
                part: None,
                frame: now.frame,
                functions: Some(now.functions),
                scale: now.scales.iter().map(|scale| scale.or_zero()).product(),
                intensity: NO_PROBE_INTENSITY,
                random: random_of(key, emitter.at.object.0),
                owner: Some(emitter.at.object),
            });
        }
        for part in started.parts() {
            let EffectPartKind::CheapEmitter(definition) = &part.part.kind else { continue };
            if part.run.ended.is_some_and(|ended| ended <= from) || started.hides(part.run, states) {
                continue;
            }
            let now = started.now(&part, states);
            if now.object.is_some_and(|object| !states.row(object).shown) {
                continue;
            }
            let [a, b] = now.scales.map(|scale| scale.or_zero());
            let [by_a, by_b] = part.part.type_specific;
            let scale = (if by_a { a } else { 1.0 }) * (if by_b { b } else { 1.0 });
            let frame = part.left.unwrap_or(now.frame);
            let intensity = intensity_of(definition, &part, [frame[9], frame[10], frame[11]], cx);
            emitters.push(Emitter {
                key: part.key,
                definition,
                part: Some(part),
                frame,
                functions: now.object.map(|_| now.functions),
                // `attachments_update` runs the effect while its function is on.
                scale: if a > 0.0 { scale } else { 0.0 },
                intensity,
                random: random_of(part.key, part.run.times.seed()),
                owner: now.object,
            });
        }

        let rules = GameRules::of(Some(states.objects().game)).particles;
        let eyes: Vec<[f32; 3]> = cx.moment.eyes.iter().map(|view| view.position).collect();
        let anew = Cell::new(false);
        clock.advance(time, 0, &StepPolicy::PerFrame, PRE_ROLL, &mut || anew.set(true), &mut |now, dt| {
            if anew.take() {
                pool.clear();
            }
            submitted.clear();
            if emitters.is_empty() && pool.is_empty() {
                return;
            }
            for (index, emitter) in emitters.iter_mut().enumerate() {
                let Some(mut at) = emitter.submission(&eyes, now, rules.cheap_needs_event_duration) else { continue };
                if emitter.definition.rotate_up {
                    at.up = turned_up(at.forward, &mut emitter.random);
                }
                submitted.push((index, at));
            }
            let mut spawns = Vec::new();
            for (index, at) in submitted.iter() {
                let emitter = &mut emitters[*index];
                let count = emitter.definition.spawns(emitter.functions, at.scale, now, dt, &mut emitter.random);
                if count > 0 {
                    let slots = pool.allot(count, emitter.owner, rules.cheap_ring_skips);
                    spawns.push(emitter.definition.spawn(at, slots, &mut emitter.random));
                }
            }
            pool.step(library, dt, spawns);
        });
        randoms.clear();
        randoms.extend(emitters.iter().map(|emitter| (emitter.key, emitter.random)));
        randoms.sort_unstable_by_key(|(key, _)| *key);
    }

    /// The type library every emitter runs by; none where nothing of this
    /// world can emit. Its `render` is what the particles are drawn with.
    pub fn library(&self) -> Option<&Arc<CheapLibrary>> {
        self.library.as_ref()
    }

    /// The steps whose particles may live, the oldest first: all that a pool
    /// needs to hold what lives now.
    pub fn steps(&self) -> Vec<Arc<CheapStep>> {
        if self.library.is_none() { Vec::new() } else { self.pool.steps() }
    }

    /// Whether a view that stands still shows anything of them that changes.
    pub fn moves(&self) -> bool {
        !(self.pool.is_empty() && self.submitted.is_empty())
    }

    /// The slots of the pool that a view draws, in runs: all but those of the
    /// objects `shown` refuses. The pool is shared by every view, and one that
    /// hides an object's type leaves out what its emitters spawned.
    pub fn slots_shown(&self, shown: &dyn Fn(ObjectIndex) -> bool) -> Vec<Range<u32>> {
        if self.library.is_none() || self.pool.is_empty() { Vec::new() } else { self.pool.slots_where(shown) }
    }
}
