//! Cheap particles (`cheap_particle_emitter`, `cpem`) of Reach, Halo 4 and Halo
//! 2 Anniversary: one pool of 8192 the card spawns, moves and draws every
//! frame, from emitters that an effect's parts submit while their event runs.
//! Here they run on the processor, one pool for a world and all its emitters
//! ([`CheapParticleWorld`]), and draw as one batch after every other
//! transparent.

use std::cell::Cell;
use std::sync::Arc;

use blam_tags::game::GameId;

use crate::effects::effect_world::{PartKey, WorldStep};
use crate::effects::effects::definition::EffectPartKind;
use crate::effects::effects::started::PartAt;
use crate::game::game_clock::{SimClock, StepPolicy};
use crate::game::game_rules::GameRules;
use crate::math::random_math::Random;
use crate::objects::object_attachments::{Carried, CarriedSource};
use crate::objects::object_functions::names::FunctionsAt;
use crate::objects::object_placement::ObjectIndex;
use crate::effects::effect_lightprobe::effect_light;
use crate::render::render_view::{View, view_frame_of};
use crate::tag_files::Tags;

mod cheap_particle_emitters;
mod cheap_particle_field;
mod cheap_particle_type_library;
mod collision_surface;
#[cfg(test)]
mod tests;

pub use cheap_particle_emitters::CheapEmitterDefinition;
pub use cheap_particle_field::CheapVertex;
pub use cheap_particle_type_library::{CheapLibrary, CheapTexels, CheapTurbulence, CheapType};
pub use collision_surface::CheapCollisionSurface;
use collision_surface::{is_perspective, same_camera};

use cheap_particle_emitters::{CheapParticle, CheapSubmission, lod_scale, manhattan, turned_up};
use cheap_particle_field::CheapField;

/// `s_cheap_particle_system::k_max_particles`: the ring every emitter writes.
pub const MOST_PARTICLES: usize = 0x2000;
/// `add_emitter`'s room (the 360's 0x82DB1D68, MCC 0x1403E7E10): past it,
/// "too many cheap particle emitters".
const MOST_EMITTERS: usize = 200;
/// `shader_setup_global_state` (the 360's 0x82DB2368): the shaders'
/// `delta_time.x` is the frame's, at most this.
const MOST_SHADER_STEP: f32 = 0.5;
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

/// `cheap_particles_initialize.hlsl`: an empty slot, `(0, 0, 0, 2)` and
/// `(0, 1, 0, 0)`, dead by its age.
const EMPTY: CheapParticle = CheapParticle { position: [0.0; 3], age: 2.0, velocity: [0.0, 1.0, 0.0], delta_age: 0.0, parameters: [0; 4] };

/// HLSL's `frac`.
fn frac(x: f32) -> f32 {
    x - x.floor()
}

/// HLSL's `sign`: 0 at 0, which Rust's `signum` is not.
fn sign(x: f32) -> f32 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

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
    /// distance from `eye` takes from too. `needs_duration`: an event of no
    /// length never is in it. Its up is turned once there is room for it.
    fn submission(&self, eye: [f32; 3], time: f64, needs_duration: bool) -> Option<CheapSubmission> {
        if let Some(part) = &self.part {
            part.age(time)?;
            if needs_duration && !part.run.times.duration(part.event).is_some_and(|duration| duration > 0.0) {
                return None;
            }
        }
        let [fx, fy, fz, _, _, _, ux, uy, uz, x, y, z] = self.frame;
        let position = [x, y, z];
        let scale = self.scale * lod_scale(self.definition.lod, manhattan(position, eye));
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
    field: CheapField,
    collision_surface: Arc<CheapCollisionSurface>,
    collision_eye: Option<View>,
    collision_step: u64,
    /// What was submitted in the last step, by place among the step's emitters.
    submitted: Vec<(usize, CheapSubmission)>,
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
        self.collision_surface.invalidate();
        self.carried.retain(|emitter| !family.contains(&emitter.at.object));
        self.carried.extend(carried);
        self.carried.sort_by_key(key_of);
        self.randoms.retain(|(key, _)| {
            key.run & ATTACHMENTS == 0 || !family.contains(&ObjectIndex(key.run & !ATTACHMENTS))
        });
        if self.carried.is_empty() && runnable.is_empty() && self.field.is_empty() {
            self.library = None;
        } else if let Some(library) = CheapLibrary::global(tags) {
            // A ring slot holds a packed type index, which only has meaning
            // against the library it was spawned with.
            if self.library.as_ref().is_none_or(|old| !Arc::ptr_eq(old, &library)) {
                self.field.clear();
                self.submitted.clear();
                self.randoms.clear();
                self.clock = SimClock::default();
            }
            self.library = Some(library);
        } else {
            self.library = None;
            self.field.clear();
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

    /// As `c_player_view::render` (the 360's 0x82729774) does each frame: the
    /// emitters alive are submitted, then `s_cheap_particle_system::update`'s
    /// `update_particles` and `spawn_particles`. The first step starts a
    /// pre-roll before its moment, so a held pose has particles in flight.
    pub(crate) fn step(&mut self, cx: &WorldStep<'_>) {
        let Self { library, carried, randoms, clock, field, submitted, collision_surface, collision_eye, collision_step } = self;
        let Some(library) = library.as_deref() else { return };
        let (states, started) = (cx.states, cx.started);
        let time = cx.moment.time;
        if clock.last().is_some_and(|last| cx.moment.time < last) {
            randoms.clear();
            collision_surface.invalidate();
        }
        let eye = cx.moment.eyes.first().copied().filter(|view| {
            matches!(states.objects().game, GameId::Halo4 | GameId::Halo2Amp) && is_perspective(view)
        });
        if collision_eye.is_some() && eye.is_none() {
            collision_surface.invalidate();
        }
        *collision_eye = eye;
        if clock.last() != Some(time) {
            *collision_step = collision_step.wrapping_add(1);
        }
        let was_empty = field.is_empty();
        let surface = collision_eye.as_ref().filter(|_| !was_empty).and_then(|view| collision_surface.for_view(view, *collision_step));
        let from = clock.last().filter(|&last| last <= time).unwrap_or(time - f64::from(PRE_ROLL));
        // A new one draws from what started it and where, not from its place in
        // a list.
        let random_of = |key: PartKey, seed: u32| {
            randoms.binary_search_by_key(&key, |(key, _)| *key).map_or_else(|_| Random::seeded(&[seed, key.slot]), |at| randoms[at].1)
        };
        let mut emitters: Vec<Emitter<'_>> = Vec::new();
        for emitter in carried.iter().filter(|emitter| states.row(emitter.at.object).shown) {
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
            if part.run.ended.is_some_and(|ended| ended <= from) {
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

        let needs_duration = GameRules::of(Some(states.objects().game)).particles.cheap_needs_event_duration;
        let eye = cx.moment.eyes.first().map(|view| view.position);
        let anew = Cell::new(false);
        clock.advance(time, 0, &StepPolicy::PerFrame, PRE_ROLL, &mut || anew.set(true), &mut |now, dt| {
            if anew.take() {
                field.clear();
            }
            submitted.clear();
            if emitters.is_empty() && field.is_empty() {
                return;
            }
            if let Some(eye) = eye {
                for (index, emitter) in emitters.iter_mut().enumerate() {
                    if submitted.len() >= MOST_EMITTERS {
                        break;
                    }
                    let Some(mut at) = emitter.submission(eye, now, needs_duration) else { continue };
                    if emitter.definition.rotate_up {
                        at.up = turned_up(at.forward, &mut emitter.random);
                    }
                    submitted.push((index, at));
                }
            }
            field.update(library, cx.around, surface.as_deref(), dt);
            for (index, at) in submitted.iter() {
                let emitter = &mut emitters[*index];
                let count = emitter.definition.spawns(emitter.functions, at.scale, now, dt, &mut emitter.random);
                field.owner = emitter.owner;
                field.spawn(library, emitter.definition, at, count, dt, &mut emitter.random);
            }
        });
        if !was_empty && field.is_empty() {
            collision_surface.invalidate();
        }
        randoms.clear();
        randoms.extend(emitters.iter().map(|emitter| (emitter.key, emitter.random)));
        randoms.sort_unstable_by_key(|(key, _)| *key);
    }

    /// The type library every emitter runs by; none where nothing of this
    /// world can emit. Its `render` is what the particles are drawn with.
    pub fn library(&self) -> Option<&Arc<CheapLibrary>> {
        self.library.as_ref()
    }

    /// Only the world's primary perspective view supplies the collision
    /// targets. Other views render the same simulation state.
    pub fn collision_capture(&self, view: &View) -> Option<(&Arc<CheapCollisionSurface>, u64)> {
        let eye = self.collision_eye.as_ref()?;
        let library = self.library()?;
        (same_camera(eye, view) && self.field.needs_collision_surface(library))
            .then_some((&self.collision_surface, self.collision_step))
    }

    /// Whether a view that stands still shows anything of them that changes.
    pub fn moves(&self) -> bool {
        !(self.field.is_empty() && self.submitted.is_empty())
    }

    /// The quads of all particles as `view` sees them, two triangles each, put
    /// after what `out` holds.
    pub fn vertices(&self, view: &View, out: &mut Vec<CheapVertex>) {
        self.vertices_shown(view, &|_| true, out);
    }

    /// [`Self::vertices`] without the particles of the objects `shown`
    /// refuses: the pool is shared by every view, and one that hides an
    /// object's type leaves out what its emitters spawned.
    pub fn vertices_shown(&self, view: &View, shown: &dyn Fn(ObjectIndex) -> bool, out: &mut Vec<CheapVertex>) {
        if let Some(library) = &self.library
            && !self.field.is_empty()
        {
            self.field.vertices_where(library, &view_frame_of(view), shown, out);
        }
    }
}
