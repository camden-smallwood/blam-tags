//! The simulation: every running particle system of a world, stepped a frame at
//! a time. One world has one clock, one pool and one collision heap, whatever
//! its systems hang on; a system knows nothing of levels or previews.
//!
//! Particles of a `world` coordinate system are in the world, those of a local
//! one in their emitter's frame, and what reads them places them.

use std::collections::{BTreeMap, BTreeSet, HashMap, hash_map::Entry};
use std::sync::Arc;

use blam_tags::game::GameId;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use blam_tags::math::real_math::{
    Aabb, BoundingSphere, IDENTITY3, SphereTest, basis_apply, clamped_unit, cross, dot, length, minus, plus, plus_scaled, scaled,
    sphere_test,
};

use crate::effects::effect_world::{CarriedNow, PartKey, PartLocation, RunningPart, WorldStep};
use crate::effects::effects::definition::{EffectDefinition, EffectFlags, EffectPart, EffectPartKind};
use crate::effects::effects::started::{EffectHost, RunId, StartedEffect};
use crate::effects::effects::times::{EffectTimes, ONE_TICK};
use crate::effects::particles::collision_heap::ParticleHeap;
use crate::effects::particles::emitter::{EmissionShape, Emitter, ParticleAxis, ParticleTrigger, emit_from_points, emitter_in_view, particle_radius};
use crate::effects::particles::emitter_terms_halo4::EmitterTerms;
use crate::effects::particles::global_force::{PlacedForce, card_push, processor_push};
use crate::effects::particles::live::LiveEmitter;
use crate::effects::particles::look::{ParticleLighting, ParticleLook};
use crate::effects::particles::movement::{DiesOn, ParticleHit, ParticleSpace};
use crate::effects::particles::property::ParticleState;
use crate::effects::particles::rules::{
    ParticleController, ParticlePool, ParticleUpdate, SEEDS, SYSTEM_SEEDS, comes_to_rest, starting_rotation,
};
use crate::effects::particles::shader::{ParticleCorner, ParticleDraw};
use crate::effects::particles::system::{ChildPlay, ParticleSystemDefinition};
use crate::effects::surroundings::{SurroundingLight, Surroundings};
use crate::effects::trail_world::TrailCarrier;
use crate::game::game_clock::{SimClock, StepPolicy, TimeWrap, game_tick_at, game_time_input};
use crate::math::random_math::Random;
use crate::objects::object_functions::names::{FunctionValue, FunctionsAt};
use crate::objects::object_placement::ObjectIndex;
use crate::objects::object_states::{ObjectFunctionSnapshot, ObjectLight, ObjectStates};
use crate::physics::point_physics::PhysicsConstants;
use crate::render::render_view::{Mat4, View, ViewFrustum};
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::tag_files::Tags;

/// What the clock steps through before the first moment it is asked for, in
/// seconds: a view that opens on a running effect finds its particles in flight.
/// An effect that is to be seen running began at least that long before.
pub(crate) const PRE_ROLL: f32 = 6.0;

/// `particle_block.h`'s limit on systems: how many of one kind one location's
/// particles keep running.
const MOST_INSTANCES: usize = 320;

/// The first [`PartKey::run`] of what particles started. An effect's own parts
/// have its [`RunId`], which counts from 0.
const CHILDREN: u32 = 0x8000_0000;

/// From how many particles on the systems of a step are spread over threads.
const SPREAD_FROM: usize = 4096;

/// How far two starts of an event may lie apart and be one, in seconds.
const SAME_START: f64 = 1e-3;

/// How a system's random seeds are drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SystemSeeding {
    /// Halo 2's, untraced: our own, each emitter on a stream of its own.
    Indexed,
    /// Halo 3's and later (`c_particle_system::create`, Ares
    /// `particle_system.cpp` 381-386; Reach 0x82ECE4D0; Halo 4 0x140656380,
    /// 0x1409B9490): one stream per system, seeded with what
    /// `event_create_particle_systems` drew for it from its effect's. The four
    /// system seeds come first, then a byte per location
    /// (`add_particle_location`), and every particle's seeds after them, in
    /// emission order across all its locations and emitters
    /// (`particle_emitter.cpp` 633-635).
    ///
    /// `synchronized` is `use synchronized random seed` (system flag 13 in Reach,
    /// 14 in Halo 4 and Halo 2 Anniversary): `synchronize_random_seed_if_required`
    /// (the 360's 0x82ED0A98), before the locations of a frame are pulsed, sets
    /// the stream to the effect's synchronized value plus `game_time_get()`
    /// (Reach Sapien 0x14092C714..0x14092C727, Halo 4 0x1409B9BA4..0x1409B9BB7,
    /// Halo 2 Anniversary 0x1409B8184..0x1409B8197), so every system of the effect
    /// draws the same randoms on the same tick.
    Stream { synchronized: bool },
}

/// A system's own seeds and the stream they come from, as it is made.
fn fresh_stream(seeding: SystemSeeding, seed: u32) -> ([f32; SYSTEM_SEEDS], Random) {
    let mut stream = match seeding {
        SystemSeeding::Indexed => Random::seeded(&[seed]),
        SystemSeeding::Stream { .. } => Random(seed),
    };
    (std::array::from_fn(|_| stream.next()), stream)
}

/// A synchronized stream at `time`, for an effect of synchronized value `value`
/// ([`StartedEffects::synchronized_value`](crate::effects::effects::started::StartedEffects::synchronized_value)).
/// `game_time_get` (Reach Sapien 0x140418370, Halo 4 0x14045AFF0, Halo 2
/// Anniversary 0x140459470) is the count of game ticks, 60 a second: frames within
/// one tick start the stream at the same number.
fn synchronized_stream(value: u32, time: f64) -> Random {
    Random(value.wrapping_add(game_tick_at(time)))
}

/// Where a location gets its place from.
#[derive(Debug, Clone, Copy)]
enum Place {
    /// Its marker, which the effect knows.
    Effect,
    /// At the camera, along these axes.
    Camera([[f32; 3]; 3]),
    /// Where a particle was or is.
    Particle,
}

/// What runs a system.
#[derive(Debug)]
enum Source {
    /// An event of a running effect. `run`: none for weather, whose effect plays
    /// over and over by itself.
    Event {
        run: Option<RunId>,
        times: EffectTimes,
        event: usize,
        /// Where a weather effect goes back to, in seconds since its start.
        loop_start: f64,
        began: f64,
        ended: Option<f64>,
        /// The effect is no longer known: nothing of it is made again.
        gone: bool,
        /// What it hangs on, and else its cluster if it was given one.
        object: Option<ObjectIndex>,
        force_own_lightprobe: bool,
        cluster: Option<ClusterReference>,
        /// Effect A and effect B.
        values: [FunctionValue; 2],
        /// Where in the run its event last started.
        pass: Option<f64>,
    },
    /// A particle of another system.
    Particle {
        parent: PartKey,
        /// Its place in the parent definition's `children`.
        child: u16,
        /// The particle it goes along with.
        follows: Option<u64>,
        began: f64,
        /// Halo 2's carried systems: the lifespan of the particle that made it,
        /// over which its age runs to 1, and then it emits no more.
        lifetime: Option<f32>,
        /// The effect A it reads: a death's or a hit's `(speed - 0.5)` under
        /// `death_scaled_by_speed`, the parent's for a carried one, else 1. Halo
        /// 2's one evaluator (`sub_5DE890`) reads it off the run's own effect for
        /// the update and the draw alike.
        effect_a: f32,
    },
}

/// What a system reads at one step of what runs it.
#[derive(Debug, Clone, Copy)]
struct SourceNow {
    /// Its age, whether or not it emits.
    age: f32,
    /// Its age while its event runs.
    running: Option<f32>,
    /// Its event started again.
    again: bool,
    /// Its event never runs again.
    over: bool,
    /// Effect A and effect B.
    effect: [f32; 2],
}

impl Source {
    /// At `now`, the end of a step of `dt`.
    fn at(&mut self, now: f64, dt: f32, play: &ChildPlay) -> SourceNow {
        match self {
            Self::Event { run, times, event, loop_start, began, ended, values, pass, .. } => {
                if run.is_none() && times.is_over(now - *began) {
                    (*began, *pass) = (now - *loop_start, None);
                }
                let since = now - *began;
                let off = ended.is_some_and(|ended| now >= ended);
                let begun = times.since_begun(*event, since);
                // An event that came and went within the step is seen half a tick
                // in: a step can be longer than an event.
                let missed = |gone: f64| times.age(*event, since - gone + f64::from(ONE_TICK) * 0.5).unwrap_or(0.0);
                let running = if off { None } else { times.age(*event, since).or_else(|| begun.filter(|&gone| gone < f64::from(dt)).map(missed)) };
                // `process_restart_event` marks an event that starts again
                // reanimated, and `c_particle_system::restart` clears every
                // location's `ever_pulsed`: the emitters take their starting count
                // again (Ares `particle_emitter.cpp:561`).
                let started = begun.map(|gone| since - gone);
                let again = started.is_some_and(|started| pass.is_none_or(|known| (started - known).abs() > SAME_START));
                if again {
                    *pass = started;
                }
                SourceNow {
                    // What was made outlives its event, and reads it as done.
                    age: times.age(*event, since).unwrap_or(1.0),
                    running,
                    again,
                    over: off || run.is_some() && times.is_over(since),
                    effect: values.map(FunctionValue::or_zero),
                }
            }
            Self::Particle { began, lifetime, effect_a, .. } => {
                let since = (now - *began) as f32;
                // Its first step runs whatever its length: an event of a tick can
                // be over before a frame ends.
                let over = since > dt * 1.5 && since >= lifetime.unwrap_or(play.over);
                let running = play.age(since, dt).filter(|_| !over);
                let of_life = |age: f32| lifetime.map_or(age, |lifetime| (since / lifetime).min(1.0));
                SourceNow {
                    age: of_life(running.unwrap_or(1.0)),
                    running: running.map(of_life),
                    again: false,
                    over,
                    effect: [*effect_a, 1.0],
                }
            }
        }
    }

    fn object(&self) -> Option<ObjectIndex> {
        match self {
            Self::Event { object, .. } => *object,
            Self::Particle { .. } => None,
        }
    }
}

/// How many particles the level's pools still take.
#[derive(Debug, Clone, Copy)]
struct Room {
    stepped: usize,
    card: usize,
}

/// What a frame's steps have in common.
#[derive(Clone, Copy)]
struct FrameNow<'a> {
    around: &'a dyn Surroundings,
    /// Every view that is drawn. Without one everything runs as if seen.
    eyes: &'a [View],
    /// The throttle's `x_distance_lod_scale`.
    distance_scale: f32,
    /// The throttle's `disable particles continue offscreen`.
    none_offscreen: bool,
    pool: ParticlePool,
    /// `global_gravity_get`.
    gravity: f32,
}

/// One step for every system.
struct StepAt<'a> {
    now: f64,
    dt: f32,
    frame: FrameNow<'a>,
    heap: &'a ParticleHeap,
    room: Room,
}

/// A particle that something follows, in the world.
#[derive(Debug, Clone, Copy)]
struct Track {
    id: u64,
    place: [f32; 3],
    velocity: [f32; 3],
}

/// One place where a system runs.
#[derive(Debug)]
struct RunningLocation {
    place: Place,
    /// Its marker in the world, and the unit axes its emitters turn from.
    world: [f32; 12],
    axes: [[f32; 3]; 3],
    seed: f32,
    /// Its level of detail at the last step, the greatest of all views, which
    /// everything it holds reads until the next.
    lod: f32,
    /// Its bounding sphere (`c_particle_location::pulse`, Ares
    /// `particle_location.cpp:391`), and in Halo 2 the one around its particles.
    sphere: Option<BoundingSphere>,
    /// Halo 2: frames since a view last saw that sphere.
    unseen: u8,
    /// The object's change color that tints its effect.
    change_color: Option<[f32; 3]>,
    /// Whether its event, as it last began, made it here.
    made: bool,
    emitters: Vec<RunningEmitter>,
    /// What its properties read but what is a particle's.
    state: ParticleState,
    /// Its location, looked up again once it has moved.
    cluster: Option<PartLocation>,
    surroundings: Option<SurroundingLight>,
    bounds: BoundingSphere,
    /// The last step's births, deaths and hits, in the world.
    events: Events,
    /// Its particles by id, for a system whose particles are followed.
    tracks: Vec<Track>,
}

/// A place of a frame.
fn place_of(frame: &[f32; 12]) -> [f32; 3] {
    [frame[9], frame[10], frame[11]]
}

fn framed([forward, left, up]: [[f32; 3]; 3], [x, y, z]: [f32; 3]) -> [f32; 12] {
    let ([a, b, c], [d, e, f], [g, h, i]) = (forward, left, up);
    [a, b, c, d, e, f, g, h, i, x, y, z]
}

/// The axes of a location that looks along what a particle was doing.
fn axes_along(forward: [f32; 3]) -> [[f32; 3]; 3] {
    let forward = if dot(forward, forward) > 0.0 { clamped_unit(forward) } else { [1.0, 0.0, 0.0] };
    let reference = if forward[2].abs() < 0.99 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
    let left = clamped_unit(cross(reference, forward));
    [forward, left, cross(forward, left)]
}

/// The location's bounding sphere after a pulse (`c_particle_location::pulse`):
/// set at the location the first time, radius 0; then a world system's grows to
/// take in a location that has moved out of it, half the excess onto the radius
/// and the center half the excess towards it.
fn grown_bounds(bounds: Option<BoundingSphere>, at: [f32; 3], world: bool) -> BoundingSphere {
    let Some(BoundingSphere { center, radius }) = bounds else { return BoundingSphere { center: at, radius: 0.0 } };
    let away = minus(at, center);
    let distance = length(away);
    if !world || distance <= radius || distance == 0.0 {
        return BoundingSphere { center, radius };
    }
    let half_excess = 0.5 * (distance - radius);
    BoundingSphere { center: plus_scaled(center, away, half_excess / distance), radius: radius + half_excess }
}

/// What a Halo 2 location's bounding sphere reaches past its particles' centers
/// (H2 MCC tag_test `sub_68F470`): the `.particle`'s largest `scale` (its vtable's
/// `+0x4C`, `sub_53CA00`) times the largest `particle size` of its emitters
/// (`sub_5D7B60` each), both by
/// [`h2_range_ends_most`](crate::effects::particles::property::ParticleProperty::h2_range_ends_most).
/// The emitters each carry the one `.particle`'s scale.
fn h2_size_reach(system: &ParticleSystemDefinition) -> f32 {
    let Some(first) = system.emitters.first() else { return 0.0 };
    let size = system.emitters.iter().map(|emitter| emitter.size.h2_range_ends_most()).fold(0.0, f32::max);
    system.look.halo2.as_ref().filter(|_| system.look.model.is_some()).map_or_else(
        || first.scale.h2_range_ends_most() * size,
        |look| {
            let scale = look.scale.iter().map(|property| property.range_most().abs().max(property.range_least().abs())).fold(0.0, f32::max);
            particle_radius(&system.look) * scale * size
        },
    )
}

/// The largest side a particle of `emitter` may have, but for the stretch of
/// its speed.
fn largest_side(look: &ParticleLook, emitter: &Emitter) -> f32 {
    let widest = emitter.update_terms.as_ref().map_or(1.0, |terms| {
        let axes = terms.scale.as_ref().map_or(1.0, |[x, y]| x.range_most().max(y.range_most()));
        terms.size_scale * axes
    });
    (emitter.size.range_most() * emitter.scale.range_most() * widest).abs() * look.aspect.range_most().abs().max(1.0)
}

impl RunningLocation {
    /// Fresh emitters. `random`: what their local generators start from.
    fn new(system: &ParticleSystemDefinition, key: PartKey, place: Place, seed: f32, random: u32) -> Self {
        let number = u64::from(key.run) << 32 | u64::from(key.slot);
        let radius = particle_radius(&system.look);
        let emitters = (0u32..).zip(&system.emitters).map(|(index, emitter)| RunningEmitter {
            particles: Vec::new(),
            number,
            made: 0,
            made_before: 0,
            accumulator: 0.0,
            started: false,
            previous: None,
            random: Random::seeded(&[random, index]),
            frame: None,
            seen: true,
            reach: radius * largest_side(&system.look, emitter),
            stretch: radius * system.look.blur_aspect.map_or(0.0, |stretch| stretch / 30.0),
        });
        Self {
            place,
            world: IDENTITY_TRANSFORM,
            axes: IDENTITY3,
            seed,
            lod: 1.0,
            sphere: None,
            unseen: 0,
            change_color: None,
            made: true,
            emitters: emitters.collect(),
            state: ParticleState { location_seed: seed, ..ParticleState::default() },
            cluster: None,
            surroundings: None,
            bounds: BoundingSphere::default(),
            events: Events::default(),
            tracks: Vec::new(),
        }
    }

    /// Puts it where its marker is now. An object's scale is in the place alone.
    fn stand(&mut self, system: &ParticleSystemDefinition, world: [f32; 12]) {
        if place_of(&world) != place_of(&self.world) {
            self.cluster = None;
        }
        self.world = world;
        let [a, b, c, d, e, f, g, h, i, ..] = world;
        self.axes = if system.world_axes { IDENTITY3 } else { [[a, b, c], [d, e, f], [g, h, i]].map(clamped_unit) };
    }

    fn count(&self) -> usize {
        self.emitters.iter().map(|running| running.particles.len()).sum()
    }

    fn release(&mut self) {
        self.emitters.iter_mut().for_each(|running| running.particles.clear());
        self.tracks.clear();
    }

    /// One step: `c_particle_location::pulse` (Ares `particle_location.cpp:373`;
    /// Halo 4 X 0x82A95EF0) and `c_particle_emitter::frame_advance` (Ares
    /// `particle_emitter.cpp:313`) of its emitters. `base` is the system's part of
    /// what its properties read.
    fn step(&mut self, system: &ParticleSystemDefinition, (now, base): (&SourceNow, ParticleState), stream: &mut Random, at: &StepAt<'_>) {
        let (rules, offscreen, origin) = (system.rules, system.offscreen, place_of(&self.world));
        let FrameNow { around, eyes, distance_scale, none_offscreen, pool, gravity } = at.frame;
        self.events.clear();
        self.tracks.clear();
        self.lod = if eyes.is_empty() {
            1.0
        } else {
            eyes.iter().map(|eye| system.lod_from(origin, eye, distance_scale)).fold(0.0, f32::max)
        };
        let lod = self.lod;
        // Read whether or not it emits: Halo 2's evaluator (`sub_5DE890`) reads
        // `location random` and `system lod` off the location and the effect scales
        // off the owning effect whatever the emission does.
        let rest = ParticleState { system_age: now.age, lod, location_seed: self.seed, ..base };
        self.state = rest;
        let running_age = now.running.filter(|_| self.made && lod > 0.0 && base.effect_a > 0.0);
        let empty = self.count() == 0;
        let Self { emitters, events, tracks, sphere, unseen, axes, .. } = self;
        for running in emitters.iter_mut() {
            running.made_before = running.made;
            running.started &= !now.again;
        }
        if running_age.is_none() && empty {
            // Asleep. What starts next is a new location's, with its burst.
            for running in emitters.iter_mut() {
                (running.started, running.previous, running.frame) = (false, None, None);
            }
            return;
        }
        let watched = !eyes.is_empty() && !system.weather;
        let continues = offscreen.continues && (offscreen.ignores_throttles || !none_offscreen);
        let mut pulsed = false;
        for (index, (emitter, running)) in system.emitters.iter().zip(emitters).enumerate() {
            let seen = !watched || if rules.halo2_layout { *unseen <= 1 } else { running.seen };
            let pulses = lod > 0.0 && (seen || continues);
            // `release_particles`: no level of detail, or off the screen and not
            // frozen. A particle that lives forever is otherwise never recycled.
            let releases = if offscreen.releases { !pulses && (lod <= 0.0 || !seen && !offscreen.freezes) } else { !seen && !continues };
            if releases {
                running.particles.clear();
            }
            let state = running_age.filter(|_| pulses).map(|age| ParticleState { system_age: age, ..rest });
            let reads = state.unwrap_or(rest);
            let frame = emitter.frame(rules.direction, (origin, *axes), &reads);
            running.frame = Some(frame);
            pulsed |= state.is_some();
            if seen || !offscreen.freezes {
                let forces = emitter.global_force.as_ref().map(|global| global.placed(system.world.then_some(frame))).unwrap_or_default();
                let step = EmitterStep {
                    dt: at.dt,
                    space: ParticleSpace { around, location: (!system.world).then_some(frame), time: at.now, gravity },
                    forces: &forces,
                    home: if system.world { origin } else { [0.0; 3] },
                    heap: at.heap,
                };
                let (deaths, hits) = (events.deaths.len(), events.hits.len());
                if let Some(state) = state {
                    let kind = if emitter.update == ParticleUpdate::Gpu { at.room.card } else { at.room.stepped };
                    let room = pool.emitter.saturating_sub(running.particles.len()).min(kind).min(pool.made);
                    emitter.pulse(system, index, state, (&mut *running, &mut *stream), at.dt, frame, room, &mut events.births);
                } else {
                    (running.started, running.previous) = (false, None);
                }
                let dies = DiesOn { structure: system.look.dies_on_ground, media: system.look.dies_in_media };
                emitter.step(reads, running, &step, (dies, system.look.dies_at_rest), events);
                // They were told where the particle lived. A child starts in the
                // world.
                if !system.world {
                    for ended in &mut events.deaths[deaths..] {
                        (ended.place, ended.velocity) = in_world(frame, ended.place, ended.velocity);
                    }
                    for hit in &mut events.hits[hits..] {
                        (hit.place, hit.velocity) = in_world(frame, hit.place, hit.velocity);
                    }
                }
            }
            if !(system.children.is_empty() && system.carried.is_empty()) {
                tracks.extend(running.particles.iter().map(|particle| {
                    let (place, velocity) = if system.world {
                        (particle.position, particle.velocity)
                    } else {
                        in_world(frame, particle.position, particle.velocity)
                    };
                    Track { id: particle.id, place, velocity }
                }));
            }
        }
        tracks.sort_unstable_by_key(|track| track.id);
        if pulsed && !rules.halo2_layout {
            *sphere = Some(grown_bounds(*sphere, origin, system.world));
        }
    }

    /// How far it reaches, once a frame.
    fn measure(&mut self, system: &ParticleSystemDefinition) {
        let origin = place_of(&self.world);
        if system.rules.halo2_layout {
            // As `c_particle_location::frame_advance` leaves it (H2 MCC tag_test
            // `sub_68F470`): a box from the location's place grown by every living
            // particle (`c_particle_emitter::frame_advance`, 0x68E0F0), its center
            // the box's middle and its radius the half diagonal and the largest
            // particle. The game keeps a `local` system's particles in the
            // emitter's frame and grows the box by those numbers as they are, so
            // they are taken so here too.
            let particles = self.emitters.iter().flat_map(|running| &running.particles).map(|particle| particle.position);
            let around = Aabb::from_points(particles.chain([origin]));
            self.bounds = BoundingSphere { center: around.center(), radius: around.radius() + h2_size_reach(system) };
            self.sphere = Some(self.bounds);
            return;
        }
        let (mut around, mut reach) = (Aabb::EMPTY, 0.0f32);
        for running in &self.emitters {
            let Some(frame) = running.frame.filter(|_| !running.particles.is_empty()) else { continue };
            let mut fastest = 0.0f32;
            for particle in &running.particles {
                let place = if system.world { particle.position } else { in_world(frame, particle.position, [0.0; 3]).0 };
                around = around.with_point(place);
                fastest = fastest.max(length(particle.velocity));
            }
            reach = reach.max(running.reach + fastest * running.stretch);
        }
        self.bounds = if around.is_empty() {
            BoundingSphere { center: origin, radius: 0.0 }
        } else {
            BoundingSphere { center: around.center(), radius: around.radius() + reach }
        };
    }

    /// What the views, by their volumes, see of it now. The next step goes by it.
    fn look(&mut self, system: &ParticleSystemDefinition, views: &[ParticleEye]) {
        if system.rules.halo2_layout {
            let sphere = self.sphere.unwrap_or(BoundingSphere { center: place_of(&self.world), radius: h2_size_reach(system) });
            let seen = views.iter().any(|eye| sphere_test(eye.frustum.planes(), &sphere) != SphereTest::Outside);
            self.unseen = if seen || views.is_empty() { 0 } else { self.unseen.saturating_add(1) };
            return;
        }
        let radius = self.sphere.map_or(0.0, |sphere| sphere.radius);
        let stand = (place_of(&self.world), self.axes);
        for (emitter, running) in system.emitters.iter().zip(&mut self.emitters) {
            let place = running.frame.unwrap_or_else(|| emitter.frame(system.rules.direction, stand, &self.state)).0;
            running.seen = views.is_empty() || views.iter().any(|eye| emitter_in_view(eye.frustum.planes(), emitter, place, radius));
        }
    }
}

/// A place and a velocity of a local system's particle in the world.
fn in_world((origin, axes): Frame, place: [f32; 3], velocity: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    (plus(origin, basis_apply(&axes, place)), basis_apply(&axes, velocity))
}

/// A system that runs, at every place of its location.
#[derive(Debug)]
struct RunningSystem {
    /// Its first location's; every further one has the next slot.
    key: PartKey,
    definition: Arc<ParticleSystemDefinition>,
    source: Source,
    /// How many particles started it, one from another.
    depth: u8,
    seed: u32,
    seeds: [f32; SYSTEM_SEEDS],
    stream: Random,
    /// Its effect's synchronized value, where its stream goes by that.
    synchronized: Option<u32>,
    locations: Vec<RunningLocation>,
    /// What ran it at the last step.
    now: Option<SourceNow>,
    /// Its effect can be seen through walls.
    through_walls: bool,
    /// Its effect plays outside every BSP.
    outside_bsps: bool,
}

impl RunningSystem {
    /// `seed`: what the game drew for it; `effect`: its effect's synchronized
    /// value.
    fn new(key: PartKey, definition: &Arc<ParticleSystemDefinition>, source: Source, (depth, seed, effect): (u8, u32, u32)) -> Self {
        let (seeds, stream) = fresh_stream(definition.seeding, seed);
        Self {
            key,
            source,
            depth,
            seed,
            seeds,
            stream,
            synchronized: (definition.seeding == SystemSeeding::Stream { synchronized: true }).then_some(effect),
            locations: Vec::new(),
            now: None,
            through_walls: false,
            outside_bsps: false,
            definition: Arc::clone(definition),
        }
    }

    /// Whether the PVS leaves a location of it alone. `c_particle_system::submit`
    /// asks again whether the system is outside every BSP, and there only `play
    /// effect even outside bsps (expensive)` lets it draw, not `can penetrate
    /// walls (expensive)` (Halo 3 Sapien 0x1406E0024, ODST 0x14076F8F4, Reach
    /// 0x14092D9A2 and 0x14092DB5F, Halo 4 0x1409BAD16, Halo 2 Anniversary
    /// 0x1409B92F6). Contrails, beams and light volumes have no such test.
    fn passes_walls(&self, location: PartLocation) -> bool {
        match location {
            PartLocation::Outside => self.outside_bsps,
            PartLocation::Unknown | PartLocation::Cluster(_) => self.through_walls,
        }
    }

    /// `add_particle_location`: a location draws its byte from the system's
    /// stream, `(u8)(long)(draw * 65535)`, read over 255. All of them are added
    /// before the first particle.
    fn add_location(&mut self, place: Place, world: [f32; 12]) {
        let at = self.locations.len();
        let seed = f32::from((self.stream.next() * 65_535.0) as i64 as u8) / 255.0;
        let random = Random::seeded(&[self.seed, at as u32]).0;
        let mut location = RunningLocation::new(&self.definition, self.key_at(at), place, seed, random);
        location.stand(&self.definition, world);
        self.locations.push(location);
    }

    /// As it was made, its effect begun at `start`.
    fn restart(&mut self, start: f64) {
        if let Source::Event { began, pass, .. } = &mut self.source {
            (*began, *pass) = (start, None);
        }
        (self.seeds, self.stream) = fresh_stream(self.definition.seeding, self.seed);
        self.now = None;
        for location in std::mem::take(&mut self.locations) {
            self.add_location(location.place, location.world);
        }
    }

    fn key_at(&self, location: usize) -> PartKey {
        PartKey { slot: self.key.slot + location as u32, ..self.key }
    }

    fn count(&self) -> usize {
        self.locations.iter().map(RunningLocation::count).sum()
    }

    fn step(&mut self, at: &StepAt<'_>) {
        let definition = &*self.definition;
        let now = self.source.at(at.now, at.dt, &definition.play);
        self.now = Some(now);
        if let Some(value) = self.synchronized {
            self.stream = synchronized_stream(value, at.now);
        }
        let wrap = if definition.rules.later_look { TimeWrap::Seconds7200 } else { TimeWrap::Fraction };
        let [effect_a, effect_b] = now.effect;
        let game_time = game_time_input(wrap, at.now);
        let base = ParticleState { system_seeds: self.seeds, game_time, effect_a, effect_b, ..ParticleState::default() };
        // An event's or a panel's effect runs on while its scale is off.
        let off = match self.source {
            Source::Event { .. } => effect_a <= 0.0,
            Source::Particle { .. } => false,
        };
        for location in &mut self.locations {
            location.step(definition, (&now, base), &mut self.stream, at);
            if definition.die_with_effect && (now.over || off) {
                location.release();
            }
        }
    }

    /// Whether nothing of it runs any more nor will. An effect's stays as long as
    /// the effect is known, which would only make it again.
    fn is_spent(&self) -> bool {
        let over = match self.source {
            Source::Event { gone, .. } => gone,
            Source::Particle { .. } => self.now.is_some_and(|now| now.over),
        };
        over && self.count() == 0
    }

    /// Whether it looks different from step to step under a view that stands
    /// still.
    fn moves(&self) -> bool {
        let emits = self.now.is_none_or(|now| now.running.is_some() && now.effect[0] > 0.0);
        self.count() > 0 || emits && self.locations.iter().any(|location| location.made && location.lod > 0.0)
    }

    /// What its step leaves for the views: its reach, its clusters, and for the
    /// next step what of it they see.
    fn finish(&mut self, states: Option<&ObjectStates>, around: &dyn Surroundings, views: &[ParticleEye], stepped: bool) {
        // H3 Sapien 0x1404FC300 prefers the attached object's probe, even
        // for an offset emitter, unless the effect requests its own.
        let placed_light = if let Source::Event { object: Some(id), force_own_lightprobe: false, .. } = &self.source
            && let Some(states) = states
            && let ObjectLight::Halo3(light) = &states.row(*id).light
        {
            Some(light.for_particles())
        } else {
            None
        };
        let known = match (&self.source, states) {
            (Source::Event { object: Some(object), .. }, Some(states)) => Some(states.effect_location(*object)),
            (Source::Event { cluster: Some(cluster), .. }, _) => Some(PartLocation::Cluster(*cluster)),
            _ => None,
        };
        for location in &mut self.locations {
            location.measure(&self.definition);
            if stepped || !self.definition.rules.halo2_layout {
                location.look(&self.definition, views);
            }
            let place = place_of(&location.world);
            location.cluster = known.or(location.cluster).or_else(|| Some(PartLocation::found(around.cluster(place))));
            let look = &self.definition.look;
            // Lighting and spawn tint are separate options. The jungle's
            // water rings use directional lighting without either tint flag.
            if location.count() > 0
                && (look.shader.lighting != ParticleLighting::None
                    || look.tint_from_lightmap || look.tint_from_diffuse || look.h2_lighting != [false; 2])
            {
                location.surroundings = Some(placed_light.unwrap_or_else(|| around.light(place)));
            }
        }
    }

    fn part_now<'a>(&self, location: &RunningLocation, functions: FunctionsAt<'a>, time: f64) -> CarriedNow<'a> {
        let (scales, age) = match &self.source {
            Source::Event { values, times, event, began, .. } => (*values, times.since_begun(*event, time - began).unwrap_or(0.0)),
            Source::Particle { effect_a, began, .. } => ([FunctionValue { value: *effect_a, on: *effect_a > 0.0 }, FunctionValue::ON], time - began),
        };
        CarriedNow {
            object: self.source.object(),
            frame: location.world,
            functions,
            change_color: location.change_color,
            scales,
            time,
            age: age as f32,
            made_by_effect: true,
        }
    }
}

/// Where in `systems`, which stand by key, the one with the location `key` is,
/// and which of its locations that is.
fn found(systems: &[RunningSystem], key: PartKey) -> Option<(usize, usize)> {
    let at = systems.partition_point(|system| system.key <= key).checked_sub(1)?;
    let system = systems.get(at).filter(|system| system.key.run == key.run)?;
    let location = (key.slot - system.key.slot) as usize;
    (location < system.locations.len()).then_some((at, location))
}

/// Puts the systems that go along with a particle where it is now, of those
/// `depth` deep. Whose particle is gone stays where it was.
fn follow(systems: &mut [RunningSystem], depth: u8) {
    for at in 0..systems.len() {
        let Some(system) = systems.get(at).filter(|system| system.depth == depth) else { continue };
        let Source::Particle { parent, follows: Some(followed), .. } = system.source else { continue };
        let track = found(systems, parent).and_then(|(system, location)| {
            let tracks = &systems[system].locations[location].tracks;
            tracks.binary_search_by_key(&followed, |track| track.id).ok().map(|at| tracks[at])
        });
        let RunningSystem { source, locations, definition, .. } = &mut systems[at];
        match (track, source) {
            (Some(track), _) => {
                let world = framed(axes_along(track.velocity), track.place);
                locations.iter_mut().for_each(|location| location.stand(definition, world));
            }
            (None, Source::Particle { follows, .. }) => *follows = None,
            (None, Source::Event { .. }) => {}
        }
    }
}

/// One step of every system: those a particle started after the ones that
/// started them. What a system does depends on no other of its depth, so they may
/// run side by side.
fn step_all(systems: &mut [RunningSystem], at: &StepAt<'_>) {
    let deepest = systems.iter().map(|system| system.depth).max().unwrap_or(0);
    for depth in 0..=deepest {
        if depth > 0 {
            follow(systems, depth);
        }
        let mut batch: Vec<&mut RunningSystem> = systems.iter_mut().filter(|system| system.depth == depth).collect();
        let particles: usize = batch.iter().map(|system| system.count()).sum();
        let threads = if particles < SPREAD_FROM { 1 } else { std::thread::available_parallelism().map_or(1, |count| count.get()).min(batch.len()) };
        if threads <= 1 {
            batch.into_iter().for_each(|system| system.step(at));
            continue;
        }
        let share = particles / threads + 1;
        std::thread::scope(|scope| {
            let mut rest = batch.as_mut_slice();
            while !rest.is_empty() {
                let mut held = 0;
                let full = rest.iter().position(|system| {
                    held += system.count();
                    held >= share
                });
                let taken = full.map_or(rest.len(), |at| at + 1);
                let (own, others) = std::mem::take(&mut rest).split_at_mut(taken);
                rest = others;
                scope.spawn(move || own.iter_mut().for_each(|system| system.step(at)));
            }
        });
    }
}

/// The volume a simulation eye sees. Draws from that eye use the same planes.
struct ParticleEye {
    view: Mat4,
    projection: Mat4,
    frustum: ViewFrustum,
}

impl ParticleEye {
    fn new(view: &View) -> Self {
        Self { view: view.view, projection: view.projection, frustum: view.frustum_planes() }
    }

    fn matches(&self, view: &View) -> bool {
        // The planes depend only on these matrices; match even their signed zeroes.
        let same = |a: &Mat4, b: &Mat4| {
            a.iter().flatten().zip(b.iter().flatten()).all(|(a, b)| a.to_bits() == b.to_bits())
        };
        same(&self.view, &view.view) && same(&self.projection, &view.projection)
    }
}

/// Whether a particle of `emitter` is the card's.
fn is_on_card(emitter: &Emitter, particle: &Particle) -> bool {
    emitter.update == ParticleUpdate::Gpu || particle.on_card
}

/// How many more particles the pools take.
fn room_left(systems: &[RunningSystem], pool: &ParticlePool, exclude_births: bool) -> Room {
    let (mut stepped, mut card) = (0, 0);
    for system in systems {
        for location in &system.locations {
            for (index, (emitter, running)) in system.definition.emitters.iter().zip(&location.emitters).enumerate() {
                let last = if exclude_births { particle_id(running.made_before, index) } else { u64::MAX };
                for particle in running.particles.iter().take_while(|particle| particle.id <= last) {
                    if is_on_card(emitter, particle) {
                        card += 1;
                    } else {
                        stepped += 1;
                    }
                }
            }
        }
    }
    Room { stepped: pool.stepped.saturating_sub(stepped), card: pool.card.saturating_sub(card) }
}

/// Each emitter made what the pools could still take alone. Together they get
/// that much, in the order of the systems; the rest is not made.
fn hold_to_pool(systems: &mut [RunningSystem], pool: &ParticlePool) {
    let mut room = room_left(systems, pool, true);
    let mut made = pool.made;
    for system in systems.iter_mut() {
        for location in &mut system.locations {
            let RunningLocation { emitters, events, tracks, .. } = location;
            for (index, (emitter, running)) in system.definition.emitters.iter().zip(emitters).enumerate() {
                let oldest = particle_id(running.made_before, index);
                let young = running.particles.iter().rev().take_while(|particle| particle.id > oldest).count();
                let left = if emitter.update == ParticleUpdate::Gpu { &mut room.card } else { &mut room.stepped };
                let kept = young.min(*left).min(made);
                (*left, made) = (*left - kept, made - kept);
                let whole = running.particles.len() - (young - kept);
                for dropped in running.particles.drain(whole..) {
                    events.births.retain(|birth| birth.id != dropped.id);
                    tracks.retain(|track| track.id != dropped.id);
                }
            }
        }
    }
    if room.card == 0 {
        return;
    }
    for system in systems {
        for location in &mut system.locations {
            for (emitter, running) in system.definition.emitters.iter().zip(&mut location.emitters) {
                if !emitter.card_at_rest || emitter.update == ParticleUpdate::Gpu {
                    continue;
                }
                for particle in running.particles.iter_mut().filter(|particle| particle.resting && !particle.on_card) {
                    particle.move_to_card([0.0, 0.0, -1.0]);
                    room.card -= 1;
                    if room.card == 0 {
                        return;
                    }
                }
            }
        }
    }
}

/// What the particles of `systems` started in the step that ended at `now`, the
/// next number of a child being `next`.
fn started_by(systems: &[RunningSystem], now: f64, next: &mut u32) -> Vec<RunningSystem> {
    let starts = |system: &RunningSystem| {
        let quiet = |events: &Events| events.births.is_empty() && events.deaths.is_empty() && events.hits.is_empty();
        !system.definition.children.is_empty() && system.locations.iter().any(|location| !quiet(&location.events))
    };
    let mut made = Vec::new();
    if !systems.iter().any(starts) {
        return made;
    }
    let mut running: BTreeMap<(PartKey, u16), usize> = BTreeMap::new();
    for system in systems {
        if let Source::Particle { parent, child, .. } = system.source {
            *running.entry((parent, child)).or_default() += 1;
        }
    }
    for system in systems.iter().filter(|system| starts(system)) {
        for (at, location) in system.locations.iter().enumerate() {
            let parent = system.key_at(at);
            for (child, (trigger, definition)) in (0u16..).zip(&system.definition.children) {
                let Events { births, deaths, hits } = &location.events;
                let count = running.entry((parent, child)).or_default();
                let room = MOST_INSTANCES.saturating_sub(*count);
                // A hit reports the velocity it bounced away with.
                let hit = |hit: &ParticleHit| ParticleEvent { id: hit.particle, place: hit.place, velocity: hit.velocity, lifespan: 0.0 };
                let events: Vec<ParticleEvent> = match trigger {
                    ParticleTrigger::Birth | ParticleTrigger::Carried => births.iter().take(room).copied().collect(),
                    ParticleTrigger::Death => deaths.iter().take(room).copied().collect(),
                    ParticleTrigger::Collision => hits.iter().take(room).map(hit).collect(),
                };
                *count += events.len();
                for event in events {
                    let scaled_by_speed = || (length(event.velocity) - 0.5).clamp(0.0, 1.0);
                    let (follows, effect_a, lifetime) = match trigger {
                        ParticleTrigger::Birth => (Some(event.id), 1.0, None),
                        // The game makes them under the same effect.
                        ParticleTrigger::Carried => (Some(event.id), location.state.effect_a, Some(event.lifespan)),
                        ParticleTrigger::Death | ParticleTrigger::Collision if system.definition.look.death_scaled_by_speed => (None, scaled_by_speed(), None),
                        ParticleTrigger::Death | ParticleTrigger::Collision => (None, 1.0, None),
                    };
                    let source = Source::Particle { parent, child, follows, began: now, lifetime, effect_a };
                    // From what made it, when: one particle can hit more than once.
                    let own = [system.seed, at as u32, event.id as u32, (event.id >> 32) as u32, (now * 600.0) as u32, u32::from(child)];
                    let (seed, effect) = (Random::seeded(&own).0, Random::seeded(&own[..5]).bits());
                    let key = PartKey { run: CHILDREN | *next, slot: 0 };
                    *next = next.wrapping_add(1) & !CHILDREN;
                    let mut started = RunningSystem::new(key, definition, source, (system.depth.saturating_add(1), seed, effect));
                    started.add_location(Place::Particle, framed(axes_along(event.velocity), event.place));
                    made.push(started);
                }
            }
        }
    }
    made
}

/// A weather location's axes, by the vector it is named after
/// (`build_common_effect_vectors`): `gravity` looks down and `up` up, so that an
/// emitter's offset along its forward goes where the effect means it (snowbound's
/// snow: an offset of -1 along `gravity`'s forward, a unit above the camera).
fn weather_axes(name: &str) -> [[f32; 3]; 3] {
    if name.eq_ignore_ascii_case("gravity") {
        [[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]
    } else if name.eq_ignore_ascii_case("up") {
        [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]
    } else {
        IDENTITY3
    }
}

/// One emitter of a part as a view draws it.
#[derive(Clone, Copy)]
pub(crate) struct EmitterNow<'a> {
    pub emitter: &'a Emitter,
    /// Oldest first.
    pub particles: &'a [Particle],
    /// What its properties read but what is a particle's ([`Particle::state`]).
    pub state: ParticleState,
    /// From where its particles are to the world.
    pub frame: Frame,
    /// The emitter in the world, even if the particles are already in world space.
    pub center: [f32; 3],
    /// Seconds on the world's clock.
    pub time: f64,
    pub surroundings: Option<SurroundingLight>,
}

/// The running particle systems of a world, whatever they hang on: parts of
/// effects, what particles started, a weather round a camera.
pub struct ParticleWorld {
    pool: ParticlePool,
    /// `global_gravity_get`, world units a second squared.
    gravity: f32,
    clock: SimClock,
    /// By key: the effects' first, then the particles' as they were started.
    systems: Vec<RunningSystem>,
    /// The next number of a system that a particle starts.
    next: u32,
    /// Only the owners whose functions the parts can draw with, as of the last step.
    functions: HashMap<ObjectIndex, ObjectFunctionSnapshot>,
    eyes: Vec<ParticleEye>,
    /// The last step's time and throttle, for the views that are drawn after it.
    time: f64,
    distance_scale: f32,
}

impl Default for ParticleWorld {
    fn default() -> Self {
        Self {
            pool: ParticlePool::BY_EMITTER,
            gravity: PhysicsConstants::of(GameId::Halo3).gravity,
            clock: SimClock::default(),
            systems: Vec::new(),
            next: 0,
            functions: HashMap::new(),
            eyes: Vec::new(),
            time: 0.0,
            distance_scale: 1.0,
        }
    }
}

impl ParticleWorld {
    /// Nothing runs yet; the effects say what does.
    pub(crate) fn new(tags: &Tags) -> Self {
        let mut world = Self { pool: tags.rules().particles.pool, ..Self::default() };
        if let Some(game) = tags.game() {
            world.gravity = PhysicsConstants::of(game).gravity;
        }
        world
    }

    /// A weather `effect` (`effect_new_weather`), all of whose locations are the
    /// camera and which plays over and over. [`Self::step_weather`] steps it.
    pub fn weather(effect: &EffectDefinition, game: GameId) -> Self {
        let mut world = Self {
            pool: crate::game::game_rules::GameRules::of(Some(game)).particles.pool,
            gravity: PhysicsConstants::of(game).gravity,
            ..Self::default()
        };
        let times = EffectTimes::of(effect, 0);
        let loop_start = effect.loop_start.filter(|&event| event > 0).and_then(|event| times.begins_at(usize::from(event)));
        for (event, made) in effect.events.iter().enumerate() {
            for part in &made.parts {
                let EffectPartKind::Particles(definition) = &part.kind else { continue };
                let Some(location) = effect.locations.get(usize::from(part.location)).filter(|_| !part.conditions.never) else { continue };
                let slot = world.systems.len() as u32;
                let source = Source::Event {
                    run: None,
                    force_own_lightprobe: effect.flags.force_own_lightprobe,
                    times: times.clone(),
                    event,
                    loop_start: loop_start.map_or(0.0, f64::from),
                    began: 0.0,
                    ended: None,
                    gone: false,
                    object: None,
                    cluster: None,
                    values: [FunctionValue::ON; 2],
                    pass: None,
                };
                let definition = Arc::new(ParticleSystemDefinition::clone(definition).weather());
                let seed = times.system_seed(event, usize::from(part.index)).unwrap_or(slot);
                let axes = weather_axes(&location.marker);
                let mut system = RunningSystem::new(PartKey { run: 0, slot }, &definition, source, (0, seed, 0));
                system.add_location(Place::Camera(axes), framed(axes, [0.0; 3]));
                world.systems.push(system);
            }
        }
        world
    }

    /// Everything a weather can draw, for its materials.
    pub fn definitions(&self) -> impl Iterator<Item = &Arc<ParticleSystemDefinition>> {
        self.systems.iter().filter(|system| system.depth == 0).flat_map(|system| ParticleSystemDefinition::with_children(&system.definition))
    }

    /// Takes the systems of `family` out at once, with what their particles
    /// started.
    pub(crate) fn remove(&mut self, family: &[ObjectIndex]) {
        // By key a child stands after the system that started it.
        let mut gone: BTreeSet<PartKey> = BTreeSet::new();
        self.systems.retain(|system| {
            let taken = match &system.source {
                Source::Event { object, .. } => object.is_some_and(|object| family.contains(&object)),
                Source::Particle { parent, .. } => gone.contains(parent),
            };
            if taken {
                gone.extend((0..system.locations.len()).map(|at| system.key_at(at)));
            }
            !taken
        });
        for object in family {
            self.functions.remove(object);
        }
    }

    /// Runs everything to the moment of `cx`. The first call, and one after time
    /// went back, starts anew and goes through [`PRE_ROLL`] first, as the views of
    /// the moment see it.
    pub(crate) fn step(&mut self, cx: &WorldStep<'_>) {
        let set = &cx.throttles.set;
        let frame = FrameNow {
            around: cx.around,
            eyes: cx.moment.eyes,
            distance_scale: set.effect_lod_scale.unwrap_or(1.0).max(0.001).recip(),
            none_offscreen: set.flags.disable_particles_continue_offscreen,
            pool: self.pool,
            gravity: self.gravity,
        };
        let (fresh, steps) = self.steps_to(cx.moment.time);
        if fresh {
            self.systems.clear();
            self.time = f64::NEG_INFINITY;
        }
        self.update_eyes(frame.eyes);
        self.settle(cx);
        self.run(&frame, cx.heap, &steps, Some(cx.states));
        self.capture_functions(cx.states);
    }

    fn capture_functions(&mut self, states: &ObjectStates) {
        self.functions.clear();
        for object in self.systems.iter().filter_map(|system| system.source.object()) {
            if let Entry::Vacant(entry) = self.functions.entry(object)
                && let Some(snapshot) = states.function_snapshot(object)
            {
                entry.insert(snapshot);
            }
        }
    }

    fn update_eyes(&mut self, eyes: &[View]) {
        self.eyes.truncate(eyes.len());
        for (old, view) in self.eyes.iter_mut().zip(eyes) {
            if !old.matches(view) {
                *old = ParticleEye::new(view);
            }
        }
        self.eyes.extend(eyes[self.eyes.len()..].iter().map(ParticleEye::new));
    }

    fn draw_frustum(&self, view: &View) -> ViewFrustum {
        self.eyes.iter().find(|eye| eye.matches(view)).map_or_else(|| view.frustum_planes(), |eye| eye.frustum)
    }

    /// Puts the effects' systems where they are now, and makes those whose event
    /// has begun since.
    fn settle(&mut self, cx: &WorldStep<'_>) {
        for system in &mut self.systems {
            let Source::Event { run: Some(run), ended, gone, .. } = &mut system.source else { continue };
            match cx.started.get(*run) {
                Some(effect) => *ended = effect.ended,
                None => (*ended, *gone) = (Some(f64::NEG_INFINITY), true),
            }
            system.locations.iter_mut().for_each(|location| location.made = false);
        }
        let mut joined: Vec<RunningSystem> = Vec::new();
        let mut open: Option<&EffectPart> = None;
        for part in cx.started.parts() {
            let EffectPartKind::Particles(definition) = &part.part.kind else { continue };
            let known = found(&self.systems, part.key);
            // What ended before was taken out with its object.
            if known.is_none() && part.run.ended.is_some_and(|ended| ended <= self.time) {
                continue;
            }
            let now = cx.started.now(&part, cx.states);
            if let Some((system, location)) = known {
                let RunningSystem { source, locations, definition, .. } = &mut self.systems[system];
                let location = &mut locations[location];
                (location.made, location.change_color) = (true, now.change_color);
                if let Source::Event { values, ended, .. } = source {
                    *values = now.scales;
                    // What a projectile left behind stays where that was last.
                    if ended.is_none() || !matches!(part.run.host, EffectHost::Flight { .. }) {
                        location.stand(definition, now.frame);
                    }
                }
                continue;
            }
            // The markers of one part follow each other.
            let further = open.is_some_and(|open| std::ptr::eq(open, part.part)) && joined.last().is_some_and(|last| last.key.run == part.key.run);
            if !further {
                let StartedEffect { id, times, began, ended, host, .. } = part.run;
                let source = Source::Event {
                    run: Some(*id),
                    force_own_lightprobe: part.run.definition.flags.force_own_lightprobe,
                    times: times.clone(),
                    event: part.event,
                    loop_start: 0.0,
                    began: *began,
                    ended: *ended,
                    gone: false,
                    object: now.object,
                    cluster: match host {
                        EffectHost::World { cluster, .. } => *cluster,
                        EffectHost::Object(_) | EffectHost::Flight { .. } => None,
                    },
                    values: now.scales,
                    pass: None,
                };
                let number = u32::from(part.part.index);
                let seed = times.system_seed(part.event, usize::from(part.part.index)).unwrap_or_else(|| Random::seeded(&[id.0, part.event as u32, number]).0);
                let EffectFlags { through_walls, outside_bsps, .. } = part.run.definition.flags;
                joined.push(RunningSystem { through_walls, outside_bsps, ..RunningSystem::new(part.key, definition, source, (0, seed, cx.started.synchronized_value(*id))) });
                open = Some(part.part);
            }
            if let Some(system) = joined.last_mut() {
                system.add_location(Place::Effect, now.frame);
                if let Some(location) = system.locations.last_mut() {
                    location.change_color = now.change_color;
                }
            }
        }
        if joined.is_empty() {
            return;
        }
        for RunningSystem { definition, locations, .. } in &mut joined {
            locations.iter_mut().for_each(|location| location.look(definition, &self.eyes));
        }
        self.systems.append(&mut joined);
        self.systems.sort_by_key(|system| system.key);
    }

    /// Runs a weather round the camera of `view` to `time`, seconds on the world's
    /// clock. Its particles stay in the world as the camera moves;
    /// [`Self::move_particles`] brings them back into its tile.
    pub fn step_weather(&mut self, view: &View, around: &dyn Surroundings, time: f64) {
        let eyes = std::slice::from_ref(view);
        let frame = FrameNow { around, eyes, distance_scale: 1.0, none_offscreen: false, pool: self.pool, gravity: self.gravity };
        self.update_eyes(eyes);
        let (fresh, steps) = self.steps_to(time);
        if fresh {
            let start = steps.first().map_or(time, |&(first, dt)| first - f64::from(dt));
            self.systems.retain(|system| system.depth == 0);
            self.systems.iter_mut().for_each(|system| system.restart(start));
        }
        for RunningSystem { definition, locations, .. } in &mut self.systems {
            for location in locations {
                if let Place::Camera(axes) = location.place {
                    location.stand(definition, framed(axes, view.position));
                }
            }
        }
        // No weather has a collider that asks the heap for its turn: those are
        // Reach's, whose rain is no particle system.
        self.run(&frame, &ParticleHeap::default(), &steps, None);
    }

    /// Goes through `steps`.
    fn run(&mut self, frame: &FrameNow<'_>, heap: &ParticleHeap, steps: &[(f64, f32)], states: Option<&ObjectStates>) {
        for &(now, dt) in steps {
            heap.begin_step(frame.eyes);
            let room = room_left(&self.systems, &frame.pool, false);
            step_all(&mut self.systems, &StepAt { now, dt, frame: *frame, heap, room });
            hold_to_pool(&mut self.systems, &frame.pool);
            let mut started = started_by(&self.systems, now, &mut self.next);
            self.systems.append(&mut started);
            self.systems.retain(|system| !system.is_spent());
        }
        for system in &mut self.systems {
            system.finish(states, frame.around, &self.eyes, !steps.is_empty());
        }
        self.distance_scale = frame.distance_scale;
        if let Some(&(now, _)) = steps.last() {
            self.time = now;
        }
    }

    /// The steps that lead to `time`, and whether they start anew.
    fn steps_to(&mut self, time: f64) -> (bool, Vec<(f64, f32)>) {
        let (mut fresh, mut steps) = (false, Vec::new());
        self.clock.advance(time, 0, &StepPolicy::PerFrame, PRE_ROLL, &mut || fresh = true, &mut |now, dt| steps.push((now, dt)));
        (fresh, steps)
    }

    /// Whether a view that stands still shows anything of it that changes. What is
    /// still to begin is the effects' to say.
    pub fn moves(&self) -> bool {
        self.systems.iter().any(RunningSystem::moves)
    }

    /// Every location with particles of a system that is drawn, by key: the
    /// effects' first, then what particles started, in the order they did.
    pub fn parts(&self) -> impl Iterator<Item = RunningPart<'_, ParticleSystemDefinition>> {
        self.systems.iter().filter(|system| !system.definition.hidden).flat_map(move |system| {
            let functions = system.source.object().and_then(|object| self.functions.get(&object))
                .map_or(FunctionsAt::EMPTY, ObjectFunctionSnapshot::functions);
            system.locations.iter().enumerate().filter(|(_, location)| location.count() > 0).map(move |(at, location)| {
                let stands = location.cluster.unwrap_or_default();
                RunningPart {
                    key: system.key_at(at),
                    definition: &system.definition,
                    now: system.part_now(location, functions, self.time),
                    location: stands,
                    bounds: location.bounds,
                    through_walls: system.passes_walls(stands),
                }
            })
        })
    }

    fn find(&self, key: PartKey) -> Option<(&ParticleSystemDefinition, &RunningLocation)> {
        let (system, location) = found(&self.systems, key)?;
        let system = self.systems.get(system)?;
        Some((&*system.definition, system.locations.get(location)?))
    }

    /// How many particles part `key` has.
    pub fn count(&self, key: PartKey) -> usize {
        self.find(key).map_or(0, |(_, location)| location.count())
    }

    /// The emitters of part `key` that `view` draws. A view asks its own level of
    /// detail only whether there is any (ODST's submit, `atlas_tag_test`
    /// 0x1406E3560); what the properties read is the last step's, the greatest of
    /// all views (Halo 2 0x784510, Halo 3 0x1406E45D0, ODST 0x1406E2F20, Reach
    /// 0x140932D90, Halo 4 0x1409C0890). `c_particle_emitter::submit` draws nothing
    /// of an emitter out of view; a weather's are never culled, nor Halo 2's one by
    /// one.
    pub(crate) fn emitters(&self, key: PartKey, view: &View) -> impl Iterator<Item = EmitterNow<'_>> {
        let drawn = self.find(key).filter(|(system, location)| {
            !system.hidden && location.count() > 0 && system.lod_from(place_of(&location.world), view, self.distance_scale) > 0.0
        });
        let time = self.time;
        let frustum = match drawn {
            Some((system, _)) if !system.weather => self.draw_frustum(view),
            _ => ViewFrustum::default(),
        };
        let drawn = drawn.filter(|(system, location)| {
            !system.rules.halo2_layout || sphere_test(frustum.planes(), &location.bounds) != SphereTest::Outside
        });
        drawn.into_iter().flat_map(|(system, location)| system.emitters.iter().zip(&location.emitters).map(move |own| (system, location, own))).filter_map(
            move |(system, location, (emitter, running))| {
                let frame = running.frame.filter(|_| !running.particles.is_empty())?;
                let radius = location.sphere.map_or(0.0, |sphere| sphere.radius);
                if !system.rules.halo2_layout && !emitter_in_view(frustum.planes(), emitter, frame.0, radius) {
                    return None;
                }
                Some(EmitterNow {
                    emitter,
                    particles: &running.particles,
                    state: location.state,
                    frame: if system.world { ([0.0; 3], IDENTITY3) } else { frame },
                    center: frame.0,
                    time,
                    surroundings: location.surroundings,
                })
            },
        )
    }

    /// The triangles of part `key` as `draw`'s view sees them, put after what
    /// `out` holds.
    pub fn vertices(&self, key: PartKey, draw: &ParticleDraw<'_>, out: &mut Vec<ParticleCorner>) {
        let Some((system, _)) = self.find(key) else { return };
        for emitter in self.emitters(key, draw.view) {
            system.emitter_vertices(&emitter, draw, out);
        }
    }

    /// Free geometry also takes one sort place per Reach emitter. Scratch is
    /// reused by the caller and is cleared before each emitter.
    pub fn vertices_by_emitter(
        &self,
        key: PartKey,
        draw: &ParticleDraw<'_>,
        scratch: &mut Vec<ParticleCorner>,
        mut emit: impl FnMut([f32; 3], bool, Option<[[f32; 4]; 10]>, &[ParticleCorner]),
    ) {
        let Some((system, _)) = self.find(key) else { return };
        for emitter in self.emitters(key, draw.view) {
            scratch.clear();
            system.emitter_vertices(&emitter, draw, scratch);
            let bucketed = system.reach_resolution.is_some_and(|resolution| resolution.bucketed(emitter.center, draw.view));
            emit(emitter.center, bucketed, emitter.surroundings.map(|light| light.probe), scratch);
        }
    }

    /// The living particles of part `key` that `view` draws, an emitter at a time,
    /// put after what `out` holds.
    pub fn live(&self, key: PartKey, view: &View, out: &mut Vec<LiveEmitter>) {
        let Some((system, _)) = self.find(key) else { return };
        out.extend(self.emitters(key, view).map(|emitter| system.live_emitter(&emitter, view)));
    }

    /// How far in front of the eye part `key` sorts, before its definition's
    /// [`sort`](ParticleSystemDefinition::sort): its marker, in Halo 2 the middle of
    /// [`Self::sort_sphere`].
    pub fn distance(&self, key: PartKey, view: &View) -> f32 {
        let place = self.sort_sphere(key).map(|sphere| sphere.center);
        let place = place.or_else(|| self.find(key).map(|(_, location)| place_of(&location.world)));
        place.map_or(0.0, |place| view.depth_of(place))
    }

    /// Halo 2: the sphere round part `key`'s particles, which it is also culled by.
    /// `None` in every other game.
    pub fn sort_sphere(&self, key: PartKey) -> Option<BoundingSphere> {
        self.find(key).filter(|(system, _)| system.rules.halo2_layout).map(|(_, location)| location.bounds)
    }

    /// The particles that carry a trail, and where each is.
    pub(crate) fn trail_carriers(&self) -> impl Iterator<Item = TrailCarrier<'_>> {
        self.systems.iter().filter(|system| !system.definition.carried.is_empty()).flat_map(|system| {
            let emitters = system.definition.emitters.len() as u32;
            system.locations.iter().enumerate().flat_map(move |(at, location)| {
                location.tracks.iter().filter_map(move |track| {
                    // Do not reuse a carrier's identity if its width is exhausted.
                    let particle = (track.id >> 16).checked_mul(u64::from(emitters))?.checked_add(track.id & 0xFFFF)?;
                    Some(TrailCarrier {
                        system: system.key_at(at),
                        particle: u32::try_from(particle).ok()?,
                        trails: &system.definition.carried,
                        place: track.place,
                    })
                })
            })
        })
    }

    /// Puts every particle of part `key` where `to` says, from where it is, in the
    /// world: a weather's wrapped into its tile. A local system's are left alone.
    pub fn move_particles(&mut self, key: PartKey, to: impl Fn([f32; 3]) -> [f32; 3]) {
        let Some((_, location)) = self.find_mut(key).filter(|(definition, _)| definition.world) else { return };
        for particle in location.emitters.iter_mut().flat_map(|running| &mut running.particles) {
            particle.position = to(particle.position);
        }
    }

    /// Hides the particles of part `key` where `sheltered` says of a place in the
    /// world, and shows the others. They run on.
    pub fn shelter_particles(&mut self, key: PartKey, mut sheltered: impl FnMut([f32; 3]) -> bool) {
        let Some((definition, location)) = self.find_mut(key) else { return };
        for running in &mut location.emitters {
            let frame = running.frame.filter(|_| !definition.world);
            for particle in &mut running.particles {
                let place = frame.map_or(particle.position, |frame| in_world(frame, particle.position, [0.0; 3]).0);
                particle.sheltered = sheltered(place);
            }
        }
    }

    fn find_mut(&mut self, key: PartKey) -> Option<(&ParticleSystemDefinition, &mut RunningLocation)> {
        let (system, location) = found(&self.systems, key)?;
        let RunningSystem { definition, locations, .. } = self.systems.get_mut(system)?;
        Some((&**definition, locations.get_mut(location)?))
    }
}

#[cfg(test)]
impl ParticleWorld {
    /// `systems`, each at its place along the world's axes and running from
    /// [`PRE_ROLL`] before 0 on, without an effect. Part `n`'s run is `n`.
    pub(crate) fn of_systems(pool: ParticlePool, systems: Vec<(ParticleSystemDefinition, [f32; 3])>) -> Self {
        let mut world = Self { pool, ..Self::default() };
        for (run, (definition, place)) in (0u32..).zip(systems) {
            let key = PartKey { run, slot: 0 };
            let source = Source::Particle { parent: key, child: 0, follows: None, began: -f64::from(PRE_ROLL), lifetime: None, effect_a: 1.0 };
            let mut system = RunningSystem::new(key, &Arc::new(definition), source, (0, run + 1, 0));
            system.add_location(Place::Particle, framed(IDENTITY3, place));
            world.systems.push(system);
        }
        world
    }

    /// Runs [`Self::of_systems`]' to `time`, in open air over a far floor.
    pub(crate) fn step_alone(&mut self, eyes: &[View], time: f64, distance_scale: f32) {
        let around = crate::effects::surroundings::GridSurroundings { floor: -1.0e6 };
        let frame = FrameNow { around: &around, eyes, distance_scale, none_offscreen: false, pool: self.pool, gravity: self.gravity };
        self.update_eyes(eyes);
        let (_, steps) = self.steps_to(time);
        self.run(&frame, &ParticleHeap::default(), &steps, None);
    }
}

/// A particle's birth or death, in the world.
#[derive(Debug, Clone, Copy)]
struct ParticleEvent {
    id: u64,
    place: [f32; 3],
    velocity: [f32; 3],
    /// Seconds it lives.
    lifespan: f32,
}

/// One particle in flight.
#[derive(Debug, Clone, Default)]
pub struct Particle {
    /// Unique in its location, for what follows it.
    pub id: u64,
    /// In contact, so that a collision's attachments play once.
    pub colliding: bool,
    /// Touched a surface it could stand on this step.
    pub landed: bool,
    /// Slow enough on one to have stopped for good.
    pub resting: bool,
    /// Not yet through an update: the card's first after a spawn moves nothing.
    pub spawned_this_frame: bool,
    /// Moved from the processor to the card when it came to rest.
    pub on_card: bool,
    pub axis: [f32; 3],
    pub age: f32,
    pub inverse_lifespan: f32,
    pub position: [f32; 3],
    pub velocity: [f32; 3],
    pub rotation: f32,
    pub rotation_rate: f32,
    pub frame: f32,
    pub frame_rate: f32,
    pub seeds: [f32; SEEDS],
    pub emission_time: f32,
    pub flip: [bool; 3],
    /// Which of the look's `sequences` it draws.
    pub sequence: usize,
    /// Under the weather occlusion at its last update (`HIDE_OCCLUDED_PARTICLES`:
    /// `m_color.w = 0`, so `default_vs` drops it; it runs on).
    pub sheltered: bool,
    /// Halo 2's collider: the updates left before it is tested again
    /// (`sub_53DF20`'s flag bits 13-15).
    pub collision_countdown: u8,
    /// Reach's time to its next hit (`c_particle` +27): above 0 a hit is due that
    /// long ahead, below 0 nothing was found ahead that long ago
    /// (`collide_particle`).
    pub collision_wait: f32,
}

/// One emitter at one location: what it has in flight, and what it owes.
#[derive(Debug)]
struct RunningEmitter {
    particles: Vec<Particle>,
    /// Its location's number in the world, by which the collision heap knows its
    /// particles.
    number: u64,
    made: u64,
    /// [`Self::made`] when the step began.
    made_before: u64,
    accumulator: f32,
    started: bool,
    /// Where it was a step ago, for what it spawns on the way.
    previous: Option<[f32; 3]>,
    /// What `initialize_particle` draws from the local generator (shapes,
    /// mirrors, axes).
    random: Random,
    /// Its place and axes in the world at the last step. `None` until it has
    /// stood somewhere.
    frame: Option<Frame>,
    /// Whether a view saw it after the last step.
    seen: bool,
    /// How far a particle of it can reach past its place, and how much more for
    /// each unit a second it is fast.
    reach: f32,
    stretch: f32,
}

/// A place and unit axes in the world.
pub(crate) type Frame = ([f32; 3], [[f32; 3]; 3]);

/// One step of one emitter.
struct EmitterStep<'a> {
    dt: f32,
    space: ParticleSpace<'a>,
    /// Halo 4's forces, in the particles' space.
    forces: &'a [PlacedForce],
    /// Where a swarm keeps to, in the particles' space.
    home: [f32; 3],
    heap: &'a ParticleHeap,
}

/// What an emitter's particles did in a step, where they live.
#[derive(Debug, Default)]
struct Events {
    births: Vec<ParticleEvent>,
    deaths: Vec<ParticleEvent>,
    hits: Vec<ParticleHit>,
}

impl Events {
    fn clear(&mut self) {
        self.births.clear();
        self.deaths.clear();
        self.hits.clear();
    }
}

/// A particle's id in its location: how many its emitter has made, over the
/// emitter's place in the system.
fn particle_id(made: u64, emitter: usize) -> u64 {
    made << 16 | (emitter as u64 & 0xFFFF)
}

impl Emitter {
    /// `initialize_particle`'s shape, then each axis of the place by `axis
    /// scale` (Reach's, after every shape; ones elsewhere).
    fn emitted<'a>(
        &self,
        radius: f32,
        angle: f32,
        draws: impl Into<ShapeDraws<'a>>,
    ) -> ([f32; 3], [f32; 3]) {
        let mut draws = draws.into();
        let (position, velocity) = if self.shape == EmissionShape::CustomPoints {
            emit_from_points(&self.points, radius, angle, draws.system())
        } else {
            emit(self.shape, radius, angle, self.volume_random, draws)
        };
        (
            std::array::from_fn(|axis| position[axis] * self.axis_scale[axis]),
            velocity,
        )
    }

    /// `c_particle_emitter::pulse` and `spawn_particle`. `index`: its place in
    /// the system; `room`: how many the level's pool still takes.
    #[allow(clippy::too_many_arguments, reason = "one pulse of one emitter")]
    fn pulse(
        &self,
        system: &ParticleSystemDefinition,
        index: usize,
        state: ParticleState,
        (running, stream): (&mut RunningEmitter, &mut Random),
        dt: f32,
        (offset, turned): Frame,
        room: usize,
        births: &mut Vec<ParticleEvent>,
    ) {
        let look = &*system.look;
        let (rules, world) = (system.rules, system.world);
        // `c_particle_emitter::pulse`: spread through the step, not bunched at its end.
        running.accumulator = running.accumulator.fract();
        if !running.started {
            running.started = true;
            running.accumulator += self.starting.scalar(&state);
        }
        if !self.one_at_a_time || running.particles.is_empty() {
            running.accumulator += self.rate.scalar(&state) * dt;
        }
        let most = self.most.scalar(&state);
        if most > 0.0 {
            running.accumulator = running
                .accumulator
                .min(most - running.particles.len() as f32);
        }
        let previous = running.previous.unwrap_or(offset);
        running.previous = Some(offset);
        let count = (running.accumulator + self.spawn_slack).max(0.0).floor();
        let between = if count >= 1.0 {
            running.accumulator.recip()
        } else {
            0.0
        };
        // Each one spent comes off what is owed, which can leave it a hair
        // under nothing for the next pulse.
        running.accumulator -= count;
        // What finds no room is not made.
        for birth in 0..(count as usize).min(room) {
            let along = if self.bunched {
                1.0
            } else {
                birth as f32 * between
            };
            let random = &mut running.random;
            let streamed = !matches!(system.seeding, SystemSeeding::Indexed);
            // A particle's eight seeds: from the system's stream where the
            // game keeps one, else the emitter's own.
            let seeds: [f32; SEEDS] = if streamed {
                std::array::from_fn(|_| stream.next())
            } else {
                std::array::from_fn(|_| random.next())
            };

            let particle_state = ParticleState {
                seeds,
                emission_time: state.system_age,
                ..state
            };
            let (radius, angle) = (
                self.radius.scalar(&particle_state),
                self.angle.scalar(&particle_state),
            );
            let (position, heading) = self.emitted(radius, angle, ShapeDraws::of(streamed, &mut *stream, &mut *random));
            // Halo 4's `spawn_particle` scales the place (not the velocity)
            // by the system's size scale ([`EmitterTerms::spawn_scale`]).
            let position = scaled(position, self.update_terms.as_ref().map_or(1.0, EmitterTerms::spawn_scale));
            let speed = self.speed.scalar(&particle_state);
            let speed = if speed == 0.0 && look.still_moves {
                0.001
            } else {
                speed
            };
            let velocity = scaled(heading, speed / length(heading).max(1e-6));
            let to_world = |vector: [f32; 3]| basis_apply(&turned, vector);
            // Where it is made, on the way from the emitter's last place.
            let placed = plus(plus_scaled(previous, minus(offset, previous), along), to_world(position));
            running.made += 1;
            let id = particle_id(running.made, index);
            // A particle that lives forever has a lifetime all the same.
            let lifespan = if self.update_terms.as_ref().is_some_and(|terms| terms.live_forever) {
                EmitterTerms::FOREVER
            } else {
                self.lifespan.scalar(&particle_state).max(0.01)
            };
            births.push(ParticleEvent { id, place: placed, velocity: to_world(velocity), lifespan });
            let (position, velocity) = if world {
                (placed, to_world(velocity))
            } else {
                (plus_scaled(position, velocity, (1.0 - along) * dt), velocity)
            };
            let inverse_lifespan = lifespan.recip();
            let mut flip = [
                random.next() >= 0.5,
                random.next() >= 0.5,
                random.next() >= 0.5,
            ];
            // Halo 3's and ODST's `particle_render.hlsl` mirrors u and v, and
            // runs a frame animation backwards, by bit 0 of `256 *
            // STATE.m_random.xyz`: the particle's first three random seeds
            // (`m_random_seed[0..3]`, which `spawn_particle` draws, halo3.dll
            // 0x1802696C0, and the card's `rnd_sample` unpacks), not draws of
            // their own. The draws above stay, so what follows them is
            // drawn as it is without them.
            if !rules.halo2_layout && !rules.later_look {
                flip = seed_flips(&seeds);
            }
            // One random word gives both: `& 1` mirrors v, `% count` the
            // sequence. The raw word (`_random`), never 65536.
            let sequence = if look.sequences.is_empty() {
                0
            } else {
                let word = random.bits() as usize;
                flip[1] = word & 1 != 0;
                word % look.sequences.len()
            };
            // Only a particle model turns about an axis of its own, and only
            // it draws one (`get_particle_is_particle_model`, which tool's
            // postprocess sets for a model with a mesh).
            let axis = if look.model.is_some() {
                self.axis.pick(
                    self.reference_axis,
                    self.axis_angle.scalar(&particle_state),
                    ShapeDraws::of(streamed, &mut *stream, &mut *random).system(),
                )
            } else {
                ParticleAxis::Constant.pick(self.reference_axis, 0.0, random)
            };
            running.particles.push(Particle {
                id,
                spawned_this_frame: true,
                axis,
                age: if self.bunched {
                    0.0
                } else {
                    along * dt * inverse_lifespan
                },
                inverse_lifespan,
                position,
                velocity,
                rotation: starting_rotation(look.random_rotation, look.vertical && rules.actual_material, || random.next()),
                rotation_rate: self.rotation_rate.scalar(&particle_state),
                frame_rate: look.rate.scalar(&particle_state),
                seeds,
                emission_time: state.system_age,
                flip,
                sequence,
                ..Particle::default()
            });
        }
    }

    /// `update_particle_state`, one step of `running`'s particles. `dies`: what
    /// kills one that hits it; `dies_at_rest`: one that stops dies.
    fn step(
        &self,
        state: ParticleState,
        running: &mut RunningEmitter,
        step: &EmitterStep<'_>,
        (dies, dies_at_rest): (DiesOn, bool),
        events: &mut Events,
    ) {
        if self.update == ParticleUpdate::Gpu {
            return self.step_on_card(state, &mut running.particles, step, &mut events.deaths);
        }
        let (number, particles) = (running.number, &mut running.particles);
        let EmitterStep { dt, ref space, forces, home, heap } = *step;
        for controller in &self.controllers {
            match controller {
                ParticleController::Flock => {
                    if let Some(flock) = &self.flock {
                        flock.update(particles, state, home, dt, space);
                    }
                }
                ParticleController::Wind => {
                    if let Some(wind) = &self.wind {
                        wind.update(particles, state, dt, space);
                    }
                }
                ParticleController::Collider => {
                    if let Some(collider) = &self.collider {
                        collider.update(particles, state, dies, dt, space, (heap, number), &mut events.hits);
                    }
                }
                ParticleController::Physics => {
                    if let Some(physics) = &self.physics {
                        physics.update(particles, state, dt, space);
                    }
                }
            }
        }
        // Halo 4's global force, last of the controllers
        // (`compare_controllers`' table, X 0x86DD4170: type 5 last), on each
        // particle not at rest (`UpdateParticlesGlobalForce`, Sapien
        // 0x1406DBAE0: flags 9 clear, age to 1).
        if let Some(global) = self.global_force.as_ref().filter(|_| !forces.is_empty()) {
            for particle in particles.iter_mut().filter(|particle| !particle.resting && !particle.on_card && particle.age <= 1.0) {
                let parameter = global.parameter_at(&particle.state(state));
                particle.velocity = plus(particle.velocity, processor_push(forces, particle.position, parameter, dt));
            }
        }
        // `c_particle_emitter::frame_advance`. The processor's turbulence
        // (`update_particles_turbulence`, the 360's 0x82EE0D80) does nothing;
        // what is on the card has the card's.
        let turbulence = self.turbulence.as_ref().map(|turbulence| turbulence.xform_at(&state));
        particles.retain_mut(|particle| {
            if particle.on_card {
                // `set_shader_update_state` gives a processor emitter's no physics.
                let unmoved = EmitterStep { forces: &[], ..*step };
                return self.card_frame(particle, state, &unmoved, [0.0; 3], turbulence, &mut events.deaths);
            }
            // A persistent emitter's ages wrap, so one at 1 or past before
            // this step was killed (the collider's `dies on structure
            // collision`) and is not brought back round.
            let killed = particle.age >= 1.0;
            particle.age += particle.inverse_lifespan * dt;
            if self.persistent && !killed {
                particle.age = particle.age.fract();
            }
            if let Some(terms) = &self.update_terms {
                particle.age = terms.age(particle.age);
            }
            if particle.age > 1.0 || (particle.resting && dies_at_rest) {
                events.deaths.push(particle.event());
                return false;
            }
            // A particle at rest moves no more, and its velocity (which the
            // draw's facing and stretch still read) stays as it came to rest,
            // as the physics and collider leave it.
            if particle.resting {
                return true;
            }
            let state = particle.state(state);
            // `m_self_acceleration`, added to the velocity where it lives.
            particle.velocity = plus_scaled(particle.velocity, self.self_acceleration(&state), dt);
            if comes_to_rest(particle.landed, particle.velocity) {
                particle.resting = true;
                return true;
            }
            particle.landed = false;
            let travel = self.update_terms.as_ref().map_or(dt, |terms| terms.travel(dt));
            particle.position = plus_scaled(particle.position, particle.velocity, travel);
            particle.rotation = (particle.rotation + particle.rotation_rate * dt).rem_euclid(1.0);
            particle.frame = (particle.frame + particle.frame_rate * dt).rem_euclid(1.0);
            true
        });
    }

    /// `particle self-acceleration`: from Reach on straight from one end to the
    /// other, on the processor too (Halo 4 0x140A5DD40).
    fn self_acceleration(&self, state: &ParticleState) -> [f32; 3] {
        if self.card_lerps { self.acceleration.vector(state) } else { self.acceleration.around(state) }
    }

    /// `particle_update.hlsl`'s `update_particle_state`, for an emitter on the
    /// card: a particle's first update after its spawn moves nothing; then it
    /// ages, moves by the velocity it had, and only then is accelerated. Its
    /// physics is the emitter's, and none without the `physics` movement.
    fn step_on_card(&self, state: ParticleState, particles: &mut Vec<Particle>, step: &EmitterStep<'_>, deaths: &mut Vec<ParticleEvent>) {
        let physics = self.physics.as_ref().filter(|_| self.controllers.contains(&ParticleController::Physics));
        let constants = physics.map_or([0.0; 3], |physics| physics.on_card(&state, step.space.gravity));
        let turbulence = self.turbulence.as_ref().map(|turbulence| turbulence.xform_at(&state));
        particles.retain_mut(|particle| self.card_frame(particle, state, step, constants, turbulence, deaths));
    }

    /// One frame of `update_particle_state` for one particle, with the
    /// emitter's gravity, air friction and rotational friction, and Reach's
    /// turbulence at this frame's `xform`; false once it dies.
    fn card_frame(
        &self,
        particle: &mut Particle,
        state: ParticleState,
        &EmitterStep { dt, ref space, forces, .. }: &EmitterStep<'_>,
        [gravity, air_friction, rotational_friction]: [f32; 3],
        turbulence: Option<[f32; 4]>,
        deaths: &mut Vec<ParticleEvent>,
    ) -> bool {
        let dt = if std::mem::take(&mut particle.spawned_this_frame) {
            0.0
        } else {
            dt
        };
        particle.age += particle.inverse_lifespan * dt;
        if let Some(terms) = &self.update_terms {
            particle.age = terms.age(particle.age);
        }
        if particle.age >= 1.0 {
            deaths.push(particle.event());
            return false;
        }
        let velocity = particle.velocity;
        let travel = self.update_terms.as_ref().map_or(dt, |terms| terms.travel(dt));
        particle.position = plus_scaled(particle.position, velocity, travel);
        // `ApplyGlobalForces`' parameter is the emitter's, read once
        // for the draw (Sapien 0x140C63090), not the particle's.
        let emitter_state = state;
        let state = particle.state(state);
        if let (Some(turbulence), Some(xform)) = (&self.turbulence, turbulence) {
            let strength = turbulence.strength.scalar(&state);
            let push = turbulence.push(xform, [particle.emission_time, particle.seeds[4]], strength * dt);
            particle.position = plus(particle.position, push);
        }
        // `ApplyGlobalForces`, after the turbulence and before the
        // self-acceleration (`particle_update.fx`).
        let velocity = match self.global_force.as_ref().filter(|_| !forces.is_empty()) {
            Some(global) => plus(velocity, card_push(forces, particle.position, global.parameter_at(&emitter_state), dt)),
            None => velocity,
        };
        particle.velocity = plus_scaled(plus_scaled(velocity, self.self_acceleration(&state), dt), space.down(), gravity * dt);
        let air = (air_friction * dt).clamp(0.0, 1.0);
        particle.velocity = particle.velocity.map(|axis| axis - air * axis);
        let spin = (rotational_friction * dt).clamp(0.0, 1.0);
        particle.rotation_rate -= spin * particle.rotation_rate;
        particle.rotation = (particle.rotation + particle.rotation_rate * dt).rem_euclid(1.0);
        particle.frame = (particle.frame + particle.frame_rate * dt).rem_euclid(1.0);
        true
    }
}

impl Particle {
    /// What its properties read of it, over its system's states. Its speed
    /// is Reach's `particle velocity`, which no Halo 3 input reads.
    pub fn state(&self, base: ParticleState) -> ParticleState {
        ParticleState {
            age: self.age,
            seeds: self.seeds,
            emission_time: self.emission_time,
            rotation: self.rotation,
            velocity: 0.1 * length(self.velocity),
            ..base
        }
    }

    fn event(&self) -> ParticleEvent {
        ParticleEvent { id: self.id, place: self.position, velocity: self.velocity, lifespan: self.inverse_lifespan.recip() }
    }

    /// `frame_advance`'s move to the card for a particle at rest: it keeps a
    /// thousandth of a unit a second along its way (or straight down), stops
    /// turning, and is queued afresh, so the card's next update moves nothing.
    fn move_to_card(&mut self, down: [f32; 3]) {
        let speed = length(self.velocity);
        let way = if speed > 0.0 { self.velocity.map(|axis| axis / speed) } else { down };
        self.velocity = scaled(way, 0.001);
        self.rotation_rate = 0.0;
        self.on_card = true;
        self.spawned_this_frame = true;
    }
}

/// `TEST_BIT(256 * STATE.m_random.{x,y,z}, 0)`: u mirrored, v mirrored and
/// a frame animation run backwards, from a particle's first three seeds as
/// the card holds them (16-bit unsigned norms).
fn seed_flips(seeds: &[f32; SEEDS]) -> [bool; 3] {
    std::array::from_fn(|k| {
        let stored = (seeds[k].clamp(0.0, 1.0) * 65535.0).round() / 65535.0;
        (256.0 * stored) as i32 & 1 != 0
    })
}

/// The generators `initialize_particle` draws from: the system's stream
/// (`c_particle_system::real_internal_random_range`, the system's `+44`) and
/// the local one (`get_local_random_seed_address`).
pub enum ShapeDraws<'a> {
    /// One generator for both: Halo 2's, each emitter on a stream of its own
    /// ([`SystemSeeding::Indexed`]).
    Shared(&'a mut Random),
    /// From Halo 3 on: every shape up to `custom points`
    /// (Ares `particle_system_definitions.cpp` 186-338; Reach 0x82EE3C98
    /// cases 0-11) and a particle model's axis draw from the system's stream,
    /// in between its particles' seeds; Reach's `cube`, `cylinder`, `plane` and
    /// the radius of an `unweighted line` draw from the local generator,
    /// which the emitter's own stream stands in for (MCC's is the same
    /// generator as [`Random`]).
    Split {
        system: &'a mut Random,
        local: &'a mut Random,
    },
}

impl<'a> ShapeDraws<'a> {
    /// A system's: split where its seeds are `streamed`, else the emitter's
    /// own `local` for both.
    fn of(streamed: bool, system: &'a mut Random, local: &'a mut Random) -> Self {
        if streamed {
            Self::Split { system, local }
        } else {
            Self::Shared(local)
        }
    }
}

impl<'a> From<&'a mut Random> for ShapeDraws<'a> {
    fn from(random: &'a mut Random) -> Self {
        Self::Shared(random)
    }
}

impl ShapeDraws<'_> {
    /// `real_internal_random_range`'s generator.
    fn system(&mut self) -> &mut Random {
        match self {
            Self::Shared(random) | Self::Split { system: random, .. } => random,
        }
    }

    /// `get_local_random_seed_address`'s.
    fn local(&mut self) -> &mut Random {
        match self {
            Self::Shared(random) | Self::Split { local: random, .. } => random,
        }
    }
}

/// `initialize_particle`: where a shape puts a particle and which way it goes,
/// each shape drawing what Ares' (and Reach's) draws, in its order. With
/// `volume_random` (`volume emitter particle velocities are random`) Reach's
/// volumes head any way, not outward. An attached effect has no impact, so
/// the impact shapes spread over nothing, but still make their draws.
pub fn emit<'a>(
    shape: EmissionShape,
    radius: f32,
    angle_degrees: f32,
    volume_random: bool,
    draws: impl Into<ShapeDraws<'a>>,
) -> ([f32; 3], [f32; 3]) {
    let mut draws = draws.into();
    let angle = angle_degrees.to_radians();
    let spread = |turn: f32, cone: f32| {
        let (sin_turn, cos_turn) = turn.sin_cos();
        let (sin, cos) = cone.sin_cos();
        [cos, sin_turn * sin, cos_turn * sin]
    };
    let around = |turn: f32| {
        let (sin, cos) = turn.sin_cos();
        [0.0, sin, cos]
    };
    let turn = |draws: &mut ShapeDraws<'_>| draws.system().range(0.0, std::f32::consts::TAU);
    match shape {
        EmissionShape::Sprayer => {
            let turn = turn(&mut draws);
            ([0.0; 3], spread(turn, draws.system().range(0.0, angle)))
        }
        EmissionShape::Disc => {
            let out = around(turn(&mut draws));
            (scaled(out, radius), out)
        }
        EmissionShape::Globe => {
            let out = draws.system().direction();
            (scaled(out, radius), out)
        }
        EmissionShape::Implode => {
            let out = draws.system().direction();
            (scaled(out, radius), out.map(|axis| -axis))
        }
        EmissionShape::Tube => {
            let turn = turn(&mut draws);
            (scaled(around(turn), radius), spread(turn, angle))
        }
        EmissionShape::Halo => {
            let turn = turn(&mut draws);
            let velocity = spread(turn, draws.system().range(0.0, angle));
            (scaled(draws.system().direction(), radius), velocity)
        }
        EmissionShape::Debris => (
            scaled(around(turn(&mut draws)), radius),
            [0.0, 0.0, 1.0],
        ),
        EmissionShape::Line | EmissionShape::UnweightedLine => {
            let turn = turn(&mut draws);
            let cone = draws.system().range(0.0, angle);
            let along = if shape == EmissionShape::Line {
                draws.system()
            } else {
                draws.local()
            };
            ([0.0, along.range(-radius, radius), 0.0], spread(turn, cone))
        }
        EmissionShape::Cube => {
            let local = draws.local();
            // Drawn z, y, x.
            let [z, y, x] = [(); 3].map(|_| local.range(-radius, radius));
            let place = [x, y, z];
            (place, volume_heading(volume_random, place, local))
        }
        EmissionShape::Cylinder => {
            let local = draws.local();
            // Two units long whatever the radius; `axis scale` stretches it.
            let along = local.range(-1.0, 1.0);
            let (sin, cos) = local.range(0.0, std::f32::consts::TAU).sin_cos();
            let out = local.range(0.0, 1.0) * radius;
            let place = [along, out * sin, out * cos];
            (place, volume_heading(volume_random, place, local))
        }
        EmissionShape::Plane => {
            let local = draws.local();
            ([(); 3].map(|_| local.range(-1.0, 1.0) * radius), [1.0, 0.0, 0.0])
        }
        EmissionShape::ImpactContour => {
            // `internal_random() & 1`: the low bit of the raw word picks the
            // side, then the sign; the impact's size spreads along the other.
            let system = draws.system();
            let vertical = system.bits() & 1 == 0;
            let sign = if system.bits() & 1 != 0 { -1.0 } else { 1.0 };
            // The spread along the impact, which has no size.
            system.next();
            let side = angle.sin() * sign;
            (
                [0.0; 3],
                if vertical {
                    [angle.cos(), side, 0.0]
                } else {
                    [angle.cos(), 0.0, side]
                },
            )
        }
        EmissionShape::ImpactArea => {
            let turn = turn(&mut draws);
            let system = draws.system();
            // The spread across the impact, which has no size.
            system.next();
            system.next();
            ([0.0; 3], spread(turn, angle))
        }
        EmissionShape::Breakable | EmissionShape::CustomPoints => ([0.0; 3], [0.0; 3]),
        // Halo 4 `initialize_particle` (X 0x82BD7A28) case 18: a turn from
        // the local seed, the place `(0, r·sin, r·cos)`, the heading
        // `(0, cos, −sin)` along the circle.
        EmissionShape::PlanarOrbit => {
            let (sin, cos) = draws.local().range(0.0, std::f32::consts::TAU).sin_cos();
            ([0.0, radius * sin, radius * cos], [0.0, cos, -sin])
        }
        // Case 19 (the globe's draw): a direction `d`, the place `d·r`, then
        // further directions `e` until `|d × e| ≥ 1e-4`, the heading
        // `d × e` normalized.
        EmissionShape::SphereOrbit => {
            let out = draws.system().direction();
            let heading = loop {
                let other = draws.system().direction();
                let across = cross(out, other);
                let size = length(across);
                if size >= 1e-4 {
                    break across.map(|axis| axis / size);
                }
            };
            (scaled(out, radius), heading)
        }
    }
}

/// A Reach volume's heading, normalized later: out from its centre, or with
/// `volume_random` any way at all.
fn volume_heading(volume_random: bool, place: [f32; 3], random: &mut Random) -> [f32; 3] {
    if volume_random {
        [(); 3].map(|_| random.range(-1.0, 1.0))
    } else {
        place
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags_definitions::runtime::TagReference;
    use crate::animations::clip_poses::ObjectClips;
    use crate::effects::effects::started::StartedEffects;
    use crate::effects::particles::property::ParticleProperty;
    use crate::effects::particles::rules::ParticleRules;
    use crate::effects::surroundings::GridSurroundings;
    use crate::game::world_clock::WorldClock;
    use crate::objects::object_functions::names::FunctionName;
    use crate::objects::object_placement::{LevelObjects, test_placed_object};
    use crate::objects::object_states::ObjectMoment;
    use crate::render::rasterizer_performance_throttles::LevelThrottles;
    use crate::render::render_view::{look_along, reversed_projection};
    use crate::tag_files::test_kits::documents;

    /// One emitter that makes `rate` particles a second, each for `lifespan`.
    fn steady(rate: f32, lifespan: f32) -> ParticleSystemDefinition {
        let constant = |value: f32| ParticleProperty::fixed(value).expect("a constant");
        let emitter = Emitter { rate: constant(rate), lifespan: constant(lifespan), ..Emitter::for_test() };
        ParticleSystemDefinition::for_test(&ParticleRules::HALO3, vec![emitter])
    }

    #[test]
    fn detached_particles_keep_the_last_steps_functions_without_holding_object_rows() {
        let game = GameId::Halo3;
        let kit = documents(game, Vec::new());
        let objects = LevelObjects { game, objects: vec![test_placed_object(0, "", IDENTITY_TRANSFORM)], ..LevelObjects::default() };
        let mut states = ObjectStates::new(Arc::new(objects), &ObjectClips::new(&kit.tags()));
        let owner = ObjectIndex(0);
        let watched = FunctionName::of("watched particle input");
        let lazy = FunctionName::of("unwatched particle input");
        states.watch(owner, &[watched]);
        states.set_input(owner, watched, Some(0.25));
        states.set_input(owner, lazy, Some(-0.5));

        let mut world = ParticleWorld::of_systems(
            ParticlePool::BY_EMITTER, vec![(steady(60.0, 1.0), [0.0; 3]), (steady(60.0, 1.0), [0.0; 3])],
        );
        world.step_alone(&[], 0.0, 1.0);
        let times = EffectTimes::of(&EffectDefinition {
            tag: TagReference { group: Some(u32::from_be_bytes(*b"effe")), path: "particle_owner".into() },
            game,
            flags: Default::default(),
            death_delay: [0.0; 2],
            loop_start: None,
            always_visible_distance: 0.0,
            size_scale: 1.0,
            locations: Vec::new(),
            events: Vec::new(),
        }, 0);
        world.systems[0].source = Source::Event {
            run: Some(RunId(0)), times, event: 0, loop_start: 0.0, began: -1.0, ended: None, gone: false,
            object: Some(owner), force_own_lightprobe: false, cluster: None, values: [FunctionValue::ON; 2], pass: None,
        };
        let moment = ObjectMoment { time: 0.0, dt: 0.0, step: WorldClock::new(30.0).advance_ticks(0), eyes: &[] };
        let step = |world: &mut ParticleWorld, states: &ObjectStates| world.step(&WorldStep {
            states, started: &StartedEffects::default(), around: &GridSurroundings { floor: -1.0e6 },
            moment, throttles: &LevelThrottles::default(), heap: &ParticleHeap::default(),
        });
        let value = |world: &ParticleWorld, run, name| {
            world.parts().find(|part| part.key.run == run).unwrap().now.functions.get(name)
        };
        step(&mut world, &states);
        assert!(matches!(&world.systems[0].source, Source::Event { gone: true, .. }));
        assert_eq!(world.functions.len(), 1);
        assert_eq!(value(&world, 1, watched), FunctionValue::OFF);

        let row = std::ptr::from_ref(states.row(owner));
        states.set_input(owner, watched, Some(0.75));
        states.set_input(owner, lazy, Some(0.5));
        assert_eq!(std::ptr::from_ref(states.row(owner)), row, "the particle snapshot must not share the row table");
        assert_eq!(value(&world, 0, watched), FunctionValue { value: 0.25, on: true });
        assert_eq!(value(&world, 0, lazy), FunctionValue { value: -0.5, on: false });

        step(&mut world, &states);
        drop(states);
        assert_eq!(value(&world, 0, watched), FunctionValue { value: 0.75, on: true });
        assert_eq!(value(&world, 0, lazy), FunctionValue { value: 0.5, on: true });
        world.remove(&[owner]);
        assert!(world.functions.is_empty());
        assert_eq!(world.parts().map(|part| part.key.run).collect::<Vec<_>>(), [1]);
    }

    #[test]
    fn particle_frusta_follow_each_eye_and_use_the_draw_projection_on_a_miss() {
        let view = |forward, far| View {
            forward,
            view: look_along([0.0; 3], forward, [0.0, 0.0, 1.0]),
            projection: reversed_projection(std::f32::consts::FRAC_PI_2, 1.0, 0.1, far),
            ..View::default()
        };
        let first = view([1.0, 0.0, 0.0], None);
        let turned = view([0.0, 1.0, 0.0], None);
        let mut world = ParticleWorld::default();
        world.update_eyes(&[first, turned]);
        let sphere = BoundingSphere { center: [5.0, 0.0, 0.0], radius: 0.1 };
        let sees = |frustum: ViewFrustum| sphere_test(frustum.planes(), &sphere) != SphereTest::Outside;
        assert_eq!(world.eyes[0].frustum.planes().len(), 5);
        assert!(sees(world.draw_frustum(&first)));
        assert!(!sees(world.draw_frustum(&turned)));

        let clipped = view(first.forward, Some(2.0));
        assert!(world.eyes.iter().all(|eye| !eye.matches(&clipped)));
        assert_eq!(world.draw_frustum(&clipped).planes().len(), 6);
        assert!(!sees(world.draw_frustum(&clipped)));
        world.update_eyes(&[clipped]);
        assert_eq!(world.eyes.len(), 1);
        assert!(!sees(world.eyes[0].frustum));
        world.update_eyes(&[]);
        assert!(world.eyes.is_empty());
        assert!(sees(world.draw_frustum(&first)));
    }

    #[test]
    fn lit_particles_sample_the_scene_without_a_spawn_tint() {
        for mode in [ParticleLighting::None, ParticleLighting::Ambient, ParticleLighting::Directional] {
            let mut system = steady(60.0, 1.0);
            let look = Arc::make_mut(&mut system.look);
            look.tint_from_lightmap = false;
            look.tint_from_diffuse = false;
            Arc::make_mut(&mut look.shader).lighting = mode;
            let mut world = ParticleWorld::of_systems(ParticlePool::BY_EMITTER, vec![(system, [0.0; 3])]);
            world.step_alone(&[], 0.0, 1.0);
            let location = &world.systems[0].locations[0];
            assert!(location.count() > 0);
            assert_eq!(location.surroundings.is_some(), mode != ParticleLighting::None, "{mode:?}");
        }
    }

    /// The pool is the level's, not an emitter's: what comes when it is full is
    /// not made, and the earlier system goes first.
    #[test]
    fn all_systems_share_one_pool() {
        let pool = ParticlePool { stepped: 10, ..ParticlePool::BY_EMITTER };
        let mut world = ParticleWorld::of_systems(pool, vec![(steady(1200.0, 100.0), [0.0; 3]), (steady(1200.0, 100.0), [0.0; 3])]);
        world.step_alone(&[], 0.0, 1.0);
        let counts = [0, 1].map(|run| world.count(PartKey { run, slot: 0 }));
        assert_eq!(counts, [10, 0]);
    }

    #[test]
    fn a_halo4_card_emitter_can_hold_more_than_512_particles() {
        let rate = ParticleProperty::fixed(200.0).expect("a constant");
        let lifespan = ParticleProperty::fixed(100.0).expect("a constant");
        let emitter = Emitter { update: ParticleUpdate::Gpu, rate, lifespan, ..Emitter::for_test() };
        let rules = &ParticleRules::HALO4;
        let system = ParticleSystemDefinition::for_test(rules, vec![emitter]);
        let mut world = ParticleWorld::of_systems(rules.pool, vec![(system, [0.0; 3])]);
        world.step_alone(&[], 0.0, 1.0);
        assert!(world.count(PartKey { run: 0, slot: 0 }) > 512);
        assert_eq!([rules.pool.stepped, rules.pool.card, rules.pool.made], [2048, 7168, 576]);
        assert_eq!(rules.pool, ParticleRules::H2A.pool);
    }

    #[test]
    fn the_emitter_offset_and_location_radius_both_reach_the_visibility_test() {
        let emitter = Emitter { bounding_radius: 1.0, ..Emitter::for_test() };
        let planes = [[1.0, 0.0, 0.0, 2.0]];
        assert!(!emitter_in_view(&planes, &emitter, [5.0, 0.0, 0.0], 1.0));
        assert!(emitter_in_view(&planes, &emitter, [4.0, 0.0, 0.0], 1.0));
        assert!(emitter_in_view(&planes, &emitter, [5.0, 0.0, 0.0], 2.0));
    }

    /// Outside every BSP a particle system needs `play effect even outside
    /// bsps (expensive)` to draw; `can penetrate walls (expensive)` helps it
    /// only inside (Halo 3 Sapien 0x1406E0024, Halo 4 0x1409BAD16).
    #[test]
    fn particles_that_penetrate_walls_stay_hidden_outside_every_bsp() {
        let four = PartLocation::Cluster(ClusterReference { bsp: 0, cluster: 4 });
        let seen = |stands: PartLocation, through_walls: bool, outside_bsps: bool| {
            let mut world = ParticleWorld::of_systems(ParticlePool::BY_EMITTER, vec![(steady(60.0, 1.0), [0.0; 3])]);
            world.step_alone(&[], 0.0, 1.0);
            let system = &mut world.systems[0];
            (system.through_walls, system.outside_bsps) = (through_walls, outside_bsps);
            system.locations[0].cluster = Some(stands);
            let part = world.parts().next().map(|part| part.pvs_location());
            part.expect("a part with particles")
        };
        assert_eq!(seen(PartLocation::Outside, true, false), PartLocation::Outside, "penetrates walls only");
        assert_eq!(seen(PartLocation::Outside, true, true), PartLocation::Unknown, "plays outside");
        assert_eq!(seen(PartLocation::Outside, false, false), PartLocation::Outside);
        assert_eq!(seen(four, true, false), PartLocation::Unknown, "seen through walls inside");
        assert_eq!(seen(four, false, false), four);
    }

    /// A particle's death starts a system, and a birth in that one another.
    #[test]
    fn what_a_particle_started_starts_others() {
        let youngest = Arc::new(steady(1.0, 1.0));
        let child = ParticleSystemDefinition { children: vec![(ParticleTrigger::Birth, youngest)], ..steady(1.0, 1.0) };
        let parent = ParticleSystemDefinition { children: vec![(ParticleTrigger::Death, Arc::new(child))], ..steady(1.0, 1.0) };
        let mut world = ParticleWorld::of_systems(ParticlePool::BY_EMITTER, vec![(parent, [0.0; 3])]);
        world.step_alone(&[], 0.0, 1.0);
        for depth in 1..=2 {
            assert!(world.systems.iter().any(|system| system.depth == depth), "none {depth} deep");
        }
        assert!(world.systems.is_sorted_by_key(|system| system.key));
    }
}

/// Tests of the simulation brought over from the old preview's particle tests,
/// adapted to the running systems.
#[cfg(test)]
mod ported_tests {
    use super::*;
    use blam_tags_definitions::runtime::TagReference;
    use crate::animations::clip_poses::ObjectClips;
    use crate::bitmaps::bitmap_images::TexelReader;
    use crate::effects::effects::definition::EffectEvent;
    use crate::effects::effects::started::StartedEffects;
    use crate::effects::particles::movement::ParticleTurbulence;
    use crate::effects::particles::property::ParticleProperty;
    use crate::effects::particles::rules::ParticleRules;
    use crate::effects::particles::system::Offscreen;
    use crate::effects::surroundings::GridSurroundings;
    use crate::game::world_clock::WorldClock;
    use crate::math::random_math::lcg_step;
    use crate::objects::object_placement::LevelObjects;
    use crate::objects::object_states::ObjectMoment;
    use crate::render::camera_fx_settings::ExposureStops;
    use crate::render::rasterizer_performance_throttles::{LevelThrottles, ThrottleSet};
    use crate::render::render_view::{look_along, reversed_projection};
    use crate::tag_files::test_kits::{documents, kit};

    fn constant(value: f32) -> ParticleProperty {
        ParticleProperty::fixed(value).expect("a constant")
    }

    fn test_particle() -> Particle {
        Particle { id: 1, axis: [0.0, 0.0, 1.0], inverse_lifespan: 0.1, ..Particle::default() }
    }

    fn running(particles: Vec<Particle>) -> RunningEmitter {
        RunningEmitter {
            particles,
            number: 0,
            made: 0,
            made_before: 0,
            accumulator: 0.0,
            started: false,
            previous: None,
            random: Random(0),
            frame: None,
            seen: true,
            reach: 0.0,
            stretch: 0.0,
        }
    }

    /// One `update_particle_state` of `running`'s particles, in the world over
    /// a far floor, under Halo 3's gravity.
    fn step_running(emitter: &Emitter, state: ParticleState, running: &mut RunningEmitter, dt: f32, dies_at_rest: bool) -> Events {
        let around = GridSurroundings { floor: -1.0e6 };
        let heap = ParticleHeap::default();
        let step = EmitterStep {
            dt,
            space: ParticleSpace { around: &around, location: None, time: 0.0, gravity: PhysicsConstants::of(GameId::Halo3).gravity },
            forces: &[],
            home: [0.0; 3],
            heap: &heap,
        };
        let mut events = Events::default();
        emitter.step(state, running, &step, (DiesOn::default(), dies_at_rest), &mut events);
        events
    }

    fn step_particles(emitter: &Emitter, state: ParticleState, particles: &mut Vec<Particle>, dt: f32) -> Events {
        let mut own = running(std::mem::take(particles));
        let events = step_running(emitter, state, &mut own, dt, false);
        *particles = own.particles;
        events
    }

    /// The first particle system of the first event of `effect` in `game`'s
    /// kit, or `None` without the kit.
    fn kit_system(game: GameId, effect: &str) -> Option<Arc<ParticleSystemDefinition>> {
        let kit = kit(game)?;
        let tags = kit.tags();
        let tag = tags.tag((b"effe", effect)).expect("an effect of the kit");
        let event = tag.root().elements("events")[0];
        let system = event.elements("particle systems")[0];
        Some(Arc::new(ParticleSystemDefinition::read(system, event, 1.0, &tags).expect("a particle system that reads")))
    }

    fn effect_of(events: Vec<EffectEvent>) -> EffectDefinition {
        EffectDefinition {
            tag: TagReference { group: Some(u32::from_be_bytes(*b"effe")), path: "ported".into() },
            game: GameId::Halo3,
            flags: Default::default(),
            death_delay: [0.0; 2],
            loop_start: None,
            always_visible_distance: 0.0,
            size_scale: 1.0,
            locations: Vec::new(),
            events,
        }
    }

    /// An eye at the origin with a frustum, looking along `forward`.
    fn eye_along(forward: [f32; 3]) -> View {
        View {
            forward,
            view: look_along([0.0; 3], forward, [0.0, 0.0, 1.0]),
            projection: reversed_projection(std::f32::consts::FRAC_PI_2, 1.0, 0.1, None),
            ..View::default()
        }
    }

    /// [`ParticleWorld::step_alone`] with the throttle's `disable particles
    /// continue offscreen` given.
    fn run_to(world: &mut ParticleWorld, eyes: &[View], time: f64, none_offscreen: bool) {
        let around = GridSurroundings { floor: -1.0e6 };
        let frame = FrameNow { around: &around, eyes, distance_scale: 1.0, none_offscreen, pool: world.pool, gravity: world.gravity };
        world.update_eyes(eyes);
        let (_, steps) = world.steps_to(time);
        world.run(&frame, &ParticleHeap::default(), &steps, None);
    }

    const FIRST: PartKey = PartKey { run: 0, slot: 0 };

    /// Reach's `axis scale` scales each axis of the place after the shape: a
    /// plane scaled (2, 1, 0) is the plane's place with x doubled and z 0.
    #[test]
    fn reachs_axis_scale_flattens_what_its_shape_emits() {
        let emitter = Emitter { shape: EmissionShape::Plane, axis_scale: [2.0, 1.0, 0.0], ..Emitter::for_test() };
        let (place, heading) = emitter.emitted(1.0, 0.0, &mut Random(5));
        let (plain, plain_heading) = emit(EmissionShape::Plane, 1.0, 0.0, false, &mut Random(5));
        assert_eq!(place, [plain[0] * 2.0, plain[1], 0.0]);
        assert_eq!(heading, plain_heading, "the heading is not scaled");
    }

    #[test]
    fn an_impact_with_no_size_sprays_from_one_point_at_its_angle() {
        let mut random = Random(5);
        for shape in [EmissionShape::ImpactContour, EmissionShape::ImpactArea] {
            let (place, velocity) = emit(shape, 9.0, 60.0, false, &mut random);
            assert_eq!(place, [0.0; 3]);
            assert!((velocity[0] - 0.5).abs() < 1e-5, "{velocity:?}");
            assert!((dot(velocity, velocity) - 1.0).abs() < 1e-5, "{velocity:?}");
        }
    }

    #[test]
    fn a_particles_axes_look_along_it_and_a_still_one_gets_a_default() {
        let axes = axes_along([0.0, 2.0, 0.0]);
        assert_eq!(axes[0], [0.0, 1.0, 0.0]);
        assert!(dot(axes[1], axes[0]).abs() < 1e-6 && dot(axes[2], axes[0]).abs() < 1e-6);
        assert_eq!(axes_along([0.0; 3])[0], [1.0, 0.0, 0.0]);
    }

    #[test]
    fn a_sprayer_starts_at_the_origin_inside_its_cone() {
        let mut random = Random(7);
        for _ in 0..50 {
            let (place, direction) = emit(EmissionShape::Sprayer, 2.0, 10.0, false, &mut random);
            assert_eq!(place, [0.0; 3]);
            assert!(direction[0] >= 10f32.to_radians().cos() - 1e-5, "{direction:?}");
        }
    }

    #[test]
    fn a_globe_starts_on_its_radius_heading_out_and_an_implode_in() {
        let mut random = Random(9);
        let (place, direction) = emit(EmissionShape::Globe, 2.0, 0.0, false, &mut random);
        assert!((dot(place, place).sqrt() - 2.0).abs() < 1e-4);
        assert!(dot(place, direction) > 0.0);
        let (place, direction) = emit(EmissionShape::Implode, 2.0, 0.0, false, &mut random);
        assert!(dot(place, direction) < 0.0);
    }

    /// With `BLAM_TEST_H3EK`: a particle of a card emitter (`halochunk_impact`,
    /// physics alone) moves nothing on its spawn frame, then moves by the
    /// velocity it had, and only then loses some to friction
    /// (`particle_update.hlsl`'s `update_particle_state`).
    #[test]
    fn a_particle_on_the_card_waits_a_frame_then_moves_before_it_accelerates() {
        let Some(system) = kit_system(GameId::Halo3, r"fx\cinematics\120lc_activation\02\shot_03\halochunk_impact") else { return };
        let emitter = &system.emitters[0];
        assert_eq!(emitter.update, ParticleUpdate::Gpu);
        let particle = Particle { spawned_this_frame: true, velocity: [1.0, 0.0, 0.0], ..test_particle() };
        let (mut particles, dt) = (vec![particle], 1.0 / 60.0);
        let state = ParticleState { system_age: 0.5, effect_a: 1.0, effect_b: 1.0, lod: 1.0, ..ParticleState::default() };
        step_particles(emitter, state, &mut particles, dt);
        assert_eq!((particles[0].position, particles[0].age), ([0.0; 3], 0.0), "the spawn frame");
        step_particles(emitter, state, &mut particles, dt);
        assert_eq!(particles[0].position[0], dt, "it moved by the velocity it had");
        assert_eq!(particles[0].velocity[0], 1.0 - 2.0 * dt, "then friction took some off");
    }

    /// With `BLAM_TEST_H3EK`: a colliding emitter's particle that stops on the
    /// ground moves to the card, with a thousandth of a unit a second left and
    /// no turn; its first frame there moves nothing, and there it no longer
    /// dies at rest.
    #[test]
    fn a_particle_at_rest_moves_to_the_card_and_drifts() {
        let Some(definition) = kit_system(GameId::Halo3, r"fx\cinematics\100ld_confront_truth\07\shot_04\tentacle_erupt") else { return };
        let emitter = Arc::clone(&definition.emitters[0]);
        assert_eq!((emitter.update, emitter.card_at_rest), (ParticleUpdate::Cpu, true));
        let source = Source::Particle { parent: FIRST, child: 0, follows: None, began: 0.0, lifetime: None, effect_a: 1.0 };
        let mut systems = vec![RunningSystem::new(FIRST, &definition, source, (0, 1, 0))];
        systems[0].add_location(Place::Particle, framed(IDENTITY3, [0.0; 3]));
        let particle = Particle { landed: true, velocity: [0.1, 0.0, 0.0], rotation_rate: 0.5, ..test_particle() };
        systems[0].locations[0].emitters[0].particles.push(particle);
        let state = ParticleState { system_age: 0.5, effect_a: 1.0, effect_b: 1.0, lod: 1.0, ..ParticleState::default() };
        let dt = 1.0 / 60.0;
        let step = |systems: &mut Vec<RunningSystem>| {
            step_running(&emitter, state, &mut systems[0].locations[0].emitters[0], dt, true);
        };
        step(&mut systems);
        assert!(systems[0].locations[0].emitters[0].particles[0].resting, "it came to rest");
        hold_to_pool(&mut systems, &ParticlePool::BY_EMITTER);
        let rested = systems[0].locations[0].emitters[0].particles[0].clone();
        assert!(rested.on_card && rested.rotation_rate == 0.0, "{rested:?}");
        assert!((length(rested.velocity) - 0.001).abs() < 1e-6);
        step(&mut systems);
        let particles = &systems[0].locations[0].emitters[0].particles;
        assert_eq!(particles.len(), 1, "on the card it no longer dies at rest");
        assert_eq!(particles[0].position, rested.position, "its first frame there");
        step(&mut systems);
        let moved = plus_scaled(rested.position, rested.velocity, dt);
        let at = systems[0].locations[0].emitters[0].particles[0].position;
        assert!(at.iter().zip(moved).all(|(at, moved)| (at - moved).abs() < 1e-7), "it drifts by what it kept: {at:?}");
    }

    #[test]
    fn reachs_volumes_fill_their_boxes_and_a_plane_heads_along_x() {
        assert_eq!(EmissionShape::named("cube"), Some(EmissionShape::Cube));
        assert_eq!(EmissionShape::named("unweighted line"), Some(EmissionShape::UnweightedLine));
        assert_eq!(EmissionShape::named("boat hull surface"), None);
        assert_eq!(EmissionShape::named("jetwash"), None);
        let mut random = Random(11);
        for _ in 0..50 {
            let (place, heading) = emit(EmissionShape::Cube, 2.0, 0.0, false, &mut random);
            assert!(place.iter().all(|axis| axis.abs() <= 2.0) && heading == place, "out from the centre");
            let (place, heading) = emit(EmissionShape::Cylinder, 3.0, 0.0, false, &mut random);
            assert!(place[0].abs() <= 1.0, "two units long whatever the radius: {place:?}");
            assert!((place[1] * place[1] + place[2] * place[2]).sqrt() <= 3.0 && heading == place);
            let (place, heading) = emit(EmissionShape::Plane, 2.0, 0.0, false, &mut random);
            assert!(place.iter().all(|axis| axis.abs() <= 2.0) && heading == [1.0, 0.0, 0.0]);
            let (place, _) = emit(EmissionShape::UnweightedLine, 2.0, 0.0, false, &mut random);
            assert!(place[0] == 0.0 && place[2] == 0.0 && place[1].abs() <= 2.0);
        }
        let (place, heading) = emit(EmissionShape::Cube, 2.0, 0.0, true, &mut random);
        assert_ne!(heading, place, "volume velocities are random");
    }

    /// A card particle under turbulence moves by its velocity, then is pushed
    /// by the texel at `(birth, seed 5) · scale + offset` less a half, times the
    /// strength over the frame. Without the movement it is not pushed.
    #[test]
    fn a_turbulent_particle_on_the_card_is_pushed_after_it_moves() {
        let turbulence = ParticleTurbulence {
            strength: constant(2.0),
            xform: [1.0, 0.3, 0.25, 0.0].map(constant),
            texels: Arc::new(TexelReader::of_rgba8(2, 1, vec![255, 0, 128, 255, 0, 255, 128, 255])),
        };
        let emitter = Emitter { update: ParticleUpdate::Gpu, turbulence: Some(turbulence), ..Emitter::for_test() };
        let particle = Particle { spawned_this_frame: true, velocity: [1.0, 0.0, 0.0], ..test_particle() };
        let (mut particles, dt) = (vec![particle], 0.5);
        step_particles(&emitter, ParticleState::default(), &mut particles, dt);
        assert_eq!(particles[0].position, [0.0; 3], "the spawn frame");
        step_particles(&emitter, ParticleState::default(), &mut particles, dt);
        // Moved a half along x, then pushed by the left texel less a half,
        // (0.5, -0.5, 0.002), at a strength of 2 over half a second.
        let [x, y, z] = particles[0].position;
        let near = (x - 1.0).abs() < 1e-4 && (y + 0.5).abs() < 1e-4 && (z - 0.00196).abs() < 1e-4;
        assert!(near, "{:?}", particles[0].position);
        let calm = Emitter { update: ParticleUpdate::Gpu, ..Emitter::for_test() };
        let mut particles = vec![Particle { velocity: [1.0, 0.0, 0.0], ..test_particle() }];
        step_particles(&calm, ParticleState::default(), &mut particles, dt);
        assert_eq!(particles[0].position, [0.5, 0.0, 0.0], "none without the movement");
    }

    /// Opposite self-accelerations ((-0.1, 0.1, 0) to the other way, as Halo
    /// 4's `muzzle_smoke`): on Reach's and Halo 4's card a straight line through
    /// nothing, where Halo 3's turn is the limit `from · cos(t π)`.
    #[test]
    fn reach_and_halo_4_lerp_opposite_accelerations_on_the_card() {
        let acceleration = ParticleProperty { ends: [[-0.1, 0.1, 0.0], [0.1, -0.1, 0.0]], ..constant(0.25) };
        let turned = acceleration.around(&ParticleState::default());
        let limit = std::f32::consts::FRAC_PI_4.cos();
        assert!(
            (turned[0] + 0.1 * limit).abs() < 1e-4 && (turned[1] - 0.1 * limit).abs() < 1e-4,
            "control: the turn's limit, not the lerp's (-0.05, 0.05, 0): {turned:?}"
        );
        let emitter = Emitter { update: ParticleUpdate::Gpu, card_lerps: true, acceleration, ..Emitter::for_test() };
        let mut particles = vec![Particle { velocity: [1.0, 0.0, 0.0], ..test_particle() }];
        step_particles(&emitter, ParticleState::default(), &mut particles, 1.0);
        let [x, y, z] = particles[0].velocity;
        let near = (x - 0.95).abs() < 1e-6 && (y - 0.05).abs() < 1e-6 && z == 0.0;
        assert!(near, "a quarter of the way from one end to the other: {:?}", particles[0].velocity);
    }

    /// A particle at rest on the processor gathers no velocity from its
    /// self-acceleration, and never moves again.
    #[test]
    fn a_resting_particle_gathers_no_velocity_from_its_acceleration() {
        let acceleration = ParticleProperty::fixed_vector([0.0, 0.0, -9.0]).expect("a constant");
        let emitter = Emitter { update: ParticleUpdate::Cpu, acceleration, ..Emitter::for_test() };
        let mut particles = vec![Particle { resting: true, velocity: [0.0, 0.0, 0.001], ..test_particle() }];
        for _ in 0..3 {
            step_particles(&emitter, ParticleState::default(), &mut particles, 1.0 / 60.0);
        }
        assert_eq!(particles[0].velocity, [0.0, 0.0, 0.001]);
        assert_eq!(particles[0].position, [0.0; 3]);
    }

    /// A system with 256 or more emitters still gives each particle its own id.
    #[test]
    fn particles_of_emitters_256_apart_have_their_own_ids() {
        assert_ne!(particle_id(1, 0), particle_id(0, 256));
        assert_ne!(particle_id(2, 3), particle_id(1, 259));
        assert_eq!(particle_id(1, 4), particle_id(1, 4));
    }

    /// A persistent emitter's particle that the collider killed (age set to 1)
    /// dies, rather than having its age wrapped back round.
    #[test]
    fn a_killed_particle_of_a_persistent_emitter_stays_dead() {
        let emitter = Emitter { update: ParticleUpdate::Cpu, persistent: true, ..Emitter::for_test() };
        let living = Particle { age: 0.95, inverse_lifespan: 6.0, ..test_particle() };
        let killed = Particle { id: 2, age: 1.0, ..test_particle() };
        let mut particles = vec![living, killed];
        let events = step_particles(&emitter, ParticleState::default(), &mut particles, 1.0 / 60.0);
        assert_eq!(particles.len(), 1, "the killed one ends");
        assert_eq!(particles[0].id, 1);
        assert!(particles[0].age < 0.1, "the living one wraps: {}", particles[0].age);
        assert_eq!(events.deaths.len(), 1);
    }

    /// While its system emits nothing (effect A off), a location keeps the
    /// state its particles step and draw by: its own seed, its level of
    /// detail and the effect's B; none of them drops to 0.
    #[test]
    fn a_resting_location_keeps_its_seed_lod_and_effect_b() {
        let system = ParticleSystemDefinition::for_test(&ParticleRules::HALO3, vec![Emitter::for_test()]);
        let mut world = ParticleWorld::of_systems(ParticlePool::BY_EMITTER, vec![(system, [3.0, 0.0, 0.0])]);
        let event = EffectEvent { delay: [0.0; 2], duration: [100.0; 2], skip_fraction: 0.0, parts: Vec::new(), ce_particles: Vec::new() };
        world.systems[0].source = Source::Event {
            run: Some(RunId(0)), times: EffectTimes::of(&effect_of(vec![event]), 0), event: 0, loop_start: 0.0, began: -10.0, ended: None,
            gone: false, object: None, force_own_lightprobe: false, cluster: None,
            values: [FunctionValue::OFF, FunctionValue { value: 0.5, on: true }], pass: None,
        };
        let eye = View { position: [-5.0, 0.0, 0.0], forward: [1.0, 0.0, 0.0], observer_scale: 1.0, ..View::default() };
        world.step_alone(&[eye], 0.0, 1.0);
        let location = &world.systems[0].locations[0];
        assert_eq!(location.count(), 0, "effect A is off: nothing is made");
        assert_eq!(location.state.location_seed, location.seed);
        assert_eq!(location.state.effect_b, 0.5);
        assert_eq!(location.state.effect_a, 0.0);
        assert_eq!(location.state.lod, 1.0, "no LOD block reads whole");
    }

    /// A child system is run by the effect A it was made with and, carried, by
    /// its age over the particle's lifespan, held at 1 once that is over.
    #[test]
    fn a_child_run_is_drawn_by_its_own_effect_a_and_age() {
        let dt = 1.0 / 60.0;
        let child = |effect_a, lifetime| Source::Particle { parent: FIRST, child: 0, follows: None, began: 1.0, lifetime, effect_a };
        let now = child(0.25, None).at(3.0, dt, &ChildPlay::LASTING);
        assert_eq!(now.effect, [0.25, 1.0], "a slow death's spark, not full");
        assert_eq!(child(1.0, None).at(3.0, dt, &ChildPlay::LASTING).effect[0], 1.0);
        let now = child(0.5, Some(4.0)).at(3.0, dt, &ChildPlay::LASTING);
        assert_eq!((now.effect[0], now.age), (0.5, 0.5));
        let late = child(0.5, Some(4.0)).at(9.0, dt, &ChildPlay::LASTING);
        assert_eq!((late.age, late.running), (1.0, None), "held at the end of its lifespan");
    }

    /// Halo 3 on: a system's four seeds are four consecutive draws of one
    /// stream seeded by its system seed, each location's seed the next draw as
    /// a byte over 255, and what its particles read is those four.
    #[test]
    fn a_systems_seeds_are_consecutive_draws_of_its_own_stream() {
        let seeding = SystemSeeding::Stream { synchronized: false };
        let mut expected = Random(12_345);
        let draws: Vec<f32> = (0..7).map(|_| expected.next()).collect();
        let (seeds, _) = fresh_stream(seeding, 12_345);
        assert_eq!(seeds, [draws[0], draws[1], draws[2], draws[3]]);
        let definition = ParticleSystemDefinition { seeding, ..ParticleSystemDefinition::for_test(&ParticleRules::HALO3, vec![Emitter::for_test()]) };
        let source = Source::Particle { parent: FIRST, child: 0, follows: None, began: 0.0, lifetime: None, effect_a: 1.0 };
        let mut system = RunningSystem::new(FIRST, &Arc::new(definition.clone()), source, (0, 12_345, 0));
        system.add_location(Place::Particle, framed(IDENTITY3, [0.0; 3]));
        system.add_location(Place::Particle, framed(IDENTITY3, [1.0, 0.0, 0.0]));
        let byte = |draw: f32| f32::from((draw * 65_535.0) as i64 as u8) / 255.0;
        assert_eq!(system.locations[0].seed, byte(draws[4]));
        assert_eq!(system.locations[1].seed, byte(draws[5]), "the second location's is the draw after");
        assert_eq!(system.stream.next(), draws[6], "the particles draw on from there");

        let mut world = ParticleWorld::of_systems(ParticlePool::BY_EMITTER, vec![(definition, [0.0; 3])]);
        world.step_alone(&[], 0.0, 1.0);
        assert_eq!(world.systems[0].locations[0].state.system_seeds, fresh_stream(seeding, 1).0);
    }

    /// The shapes up to `custom points` draw from the system's stream, Reach's
    /// volumes from the local generator, each only what `initialize_particle`
    /// draws (Reach 0x82EE3C98).
    #[test]
    fn a_shape_draws_from_the_generator_the_game_does() {
        let drawn = |shape: EmissionShape| {
            let (mut system, mut local) = (Random(11), Random(23));
            emit(shape, 2.0, 30.0, false, ShapeDraws::Split { system: &mut system, local: &mut local });
            // How many steps take the generator from `start` to where it ended.
            let count = |start: u32, end: Random| {
                let mut state = start;
                (0..16).find(|_| {
                    let there = state == end.0;
                    state = lcg_step(state);
                    there
                })
            };
            (count(11, system), count(23, local))
        };
        assert_eq!(drawn(EmissionShape::Sprayer), (Some(2), Some(0)), "turn, then cone");
        assert_eq!(drawn(EmissionShape::Disc), (Some(1), Some(0)));
        assert_eq!(drawn(EmissionShape::Globe), (Some(2), Some(0)), "a direction and no turn");
        assert_eq!(drawn(EmissionShape::Halo), (Some(4), Some(0)));
        assert_eq!(drawn(EmissionShape::Line), (Some(3), Some(0)));
        assert_eq!(drawn(EmissionShape::UnweightedLine), (Some(2), Some(1)), "its radius is local");
        assert_eq!(drawn(EmissionShape::ImpactContour), (Some(3), Some(0)));
        assert_eq!(drawn(EmissionShape::ImpactArea), (Some(3), Some(0)), "one turn, two spreads");
        assert_eq!(drawn(EmissionShape::Breakable), (Some(0), Some(0)));
        assert_eq!(drawn(EmissionShape::Cube), (Some(0), Some(3)));
        assert_eq!(drawn(EmissionShape::Cylinder), (Some(0), Some(3)));
        assert_eq!(drawn(EmissionShape::Plane), (Some(0), Some(3)));
    }

    /// Halo 4's orbit shapes (`initialize_particle` X 0x82BD7A28, cases 18 and
    /// 19): a planar orbit sits on the radius' circle about x and heads along
    /// it; a sphere orbit sits on the sphere and heads square to the way out.
    /// The control: the globe from the same draws heads straight out.
    #[test]
    fn halo4_orbits_head_around_their_centre() {
        for seed in 1..20 {
            let mut system = Random(seed);
            let mut local = Random(seed * 7 + 3);
            let (place, heading) = emit(EmissionShape::PlanarOrbit, 2.0, 0.0, false, ShapeDraws::Split { system: &mut system, local: &mut local });
            assert_eq!(place[0], 0.0);
            assert!((dot(place, place).sqrt() - 2.0).abs() < 1e-4, "{place:?}");
            assert!(dot(place, heading).abs() < 1e-4 && (dot(heading, heading) - 1.0).abs() < 1e-4 && heading[0] == 0.0);
            let (place, heading) = emit(EmissionShape::SphereOrbit, 3.0, 0.0, false, &mut Random(seed));
            assert!((dot(place, place).sqrt() - 3.0).abs() < 1e-3);
            assert!(dot(place, heading).abs() < 1e-3 && (dot(heading, heading) - 1.0).abs() < 1e-4);
            let (globe, out) = emit(EmissionShape::Globe, 3.0, 0.0, false, &mut Random(seed));
            assert_eq!(globe, place, "the same first draw");
            assert!((dot(globe, out) - 3.0).abs() < 1e-3, "the control heads out");
        }
        assert_eq!(EmissionShape::named("sphere orbit"), Some(EmissionShape::SphereOrbit));
        assert_eq!(EmissionShape::named("planar orbit"), Some(EmissionShape::PlanarOrbit));
    }

    /// An impact contour's first low bit picks the side its velocity leans
    /// to, its second the sign.
    #[test]
    fn an_impact_contour_picks_its_side_then_its_sign_by_low_bits() {
        for seed in 0..64 {
            let mut bits = Random(seed);
            let (vertical, negative) = (bits.bits() & 1 == 0, bits.bits() & 1 != 0);
            let (_, velocity) = emit(EmissionShape::ImpactContour, 0.0, 90.0, false, &mut Random(seed));
            let sign = if negative { -1.0 } else { 1.0 };
            let expected = if vertical { [0.0, sign, 0.0] } else { [0.0, 0.0, sign] };
            for axis in 0..3 {
                assert!((velocity[axis] - expected[axis]).abs() < 1e-6, "seed {seed}: {velocity:?}");
            }
        }
    }

    /// A streamed system's locations all draw from its one stream: the second
    /// location's first particle takes the draws after the first's (its eight
    /// seeds, then the sprayer's turn and cone). Control: another system keeps
    /// its own stream.
    #[test]
    fn a_systems_locations_share_one_stream() {
        let emitter = || Emitter { starting: constant(1.0), rate: constant(0.0), lifespan: constant(100.0), ..Emitter::for_test() };
        let system = || ParticleSystemDefinition::for_test(&ParticleRules::HALO3, vec![emitter()]);
        let seeding = system().seeding;
        assert_eq!(seeding, SystemSeeding::Stream { synchronized: false });
        let mut world = ParticleWorld::of_systems(ParticlePool::BY_EMITTER, vec![(system(), [0.0; 3]), (system(), [5.0, 0.0, 0.0])]);
        world.systems[0].add_location(Place::Particle, framed(IDENTITY3, [1.0, 0.0, 0.0]));
        world.step_alone(&[], 0.0, 1.0);
        let first_seeds = |system: usize, location: usize| world.systems[system].locations[location].emitters[0].particles[0].seeds;

        let (_, mut stream) = fresh_stream(seeding, 1);
        stream.next();
        stream.next();
        let first: [f32; SEEDS] = std::array::from_fn(|_| stream.next());
        stream.next();
        stream.next();
        let second: [f32; SEEDS] = std::array::from_fn(|_| stream.next());
        assert_eq!(first_seeds(0, 0), first);
        assert_eq!(first_seeds(0, 1), second, "the second location draws on from the first's");

        let (_, mut own) = fresh_stream(seeding, 2);
        own.next();
        let other: [f32; SEEDS] = std::array::from_fn(|_| own.next());
        assert_eq!(first_seeds(1, 0), other, "control: another system's stream is its own");
    }

    /// Under `use synchronized random seed` the stream is the effect's
    /// synchronized value plus the game's ticks, 60 a second, and each effect has
    /// its own value.
    #[test]
    fn a_synchronized_stream_is_its_value_plus_the_ticks() {
        assert_eq!(synchronized_stream(1_000, 2.0).0, 1_120);
        assert_eq!(synchronized_stream(1_000, 1.0 / 30.0).0, 1_002, "not one of 30 a second");
        assert_eq!(synchronized_stream(1_000, 2.0 + 1.0 / 120.0).0, 1_120, "a frame within the tick draws the same");
        assert_eq!(synchronized_stream(1_000, -1.0).0, 940, "each tick of the pre-roll has its own");
        let synchronized = |seeding, effect| {
            let definition = ParticleSystemDefinition { seeding, ..ParticleSystemDefinition::for_test(&ParticleRules::REACH, vec![]) };
            let source = Source::Particle { parent: FIRST, child: 0, follows: None, began: 0.0, lifetime: None, effect_a: 1.0 };
            RunningSystem::new(FIRST, &Arc::new(definition), source, (0, 1, effect)).synchronized
        };
        let on = SystemSeeding::Stream { synchronized: true };
        assert_eq!(synchronized(on, 1), Some(1), "the effect's value as it is");
        assert_ne!(synchronized(on, 1), synchronized(on, 2));
        assert_eq!(synchronized(SystemSeeding::Stream { synchronized: false }, 1), None, "control: unsynchronized");
    }

    /// Each pass of a looping event restarts its systems
    /// (`process_restart_event`, `c_particle_system::restart`), so an emitter
    /// of starting count alone bursts again on every pass, as s3d_turf's
    /// sparks. Ten sparks living 0.4 s on a 1 s event: in flight 0.2 s into a
    /// pass; control: none 0.7 s into it.
    #[test]
    fn a_looping_event_bursts_its_starting_count_every_pass() {
        let at = |time: f64| {
            let emitter = Emitter { starting: constant(10.0), rate: constant(0.0), lifespan: constant(0.4), ..Emitter::for_test() };
            let system = ParticleSystemDefinition::for_test(&ParticleRules::HALO3, vec![emitter]);
            let mut world = ParticleWorld::of_systems(ParticlePool::BY_EMITTER, vec![(system, [0.0; 3])]);
            let event = EffectEvent { delay: [0.0; 2], duration: [1.0; 2], skip_fraction: 0.0, parts: Vec::new(), ce_particles: Vec::new() };
            // No run: it plays over and over by itself.
            world.systems[0].source = Source::Event {
                run: None, times: EffectTimes::of(&effect_of(vec![event]), 0), event: 0, loop_start: 0.0, began: 0.0, ended: None,
                gone: false, object: None, force_own_lightprobe: false, cluster: None, values: [FunctionValue::ON; 2], pass: None,
            };
            world.step_alone(&[], time, 1.0);
            world.count(FIRST)
        };
        assert_eq!(at(5.2), 10, "the fifth pass's burst is in flight");
        assert_eq!(at(5.7), 0, "control: the burst is over before the next pass");
    }

    /// With `BLAM_TEST_H3EK`: s3d_turf's vent steam, whose self-acceleration
    /// runs between opposite ends, stays finite and is drawn three seconds on.
    /// Control: the ends as read are the stored ones, (0.05, 0.05, 0.05) and
    /// its opposite, with the second moved along x by 0.01 of its length
    /// (Halo 3 Sapien 0x140741770). That turns them by less than Sapien's
    /// own test for opposite ends, so no cosine bound tells them apart: the
    /// moved end itself does.
    #[test]
    fn s3d_turf_vent_steam_is_drawn() {
        let Some(definition) = kit_system(GameId::Halo3, r"levels\multi\s3d_turf\fx\steam_slow_heavy_large\steam_slow_heavy_large") else { return };
        let [from, to] = definition.emitters[0].acceleration.ends;
        let stored = from.map(|axis| -axis);
        assert_eq!(from, [0.05; 3], "the kit's stored start");
        assert_eq!(to, crate::effects::particles::property::nudge_opposite_ends(from, stored), "control: {from:?} {to:?}");
        assert!(to[0] != stored[0] && to[1..] == stored[1..], "the end was moved along x: {to:?}");
        let eye = View { position: [-10.0, 0.0, 2.0], forward: [1.0, 0.0, 0.0], observer_scale: 1.0, ..View::default() };
        let mut world = ParticleWorld::of_systems(ParticlePool::BY_EMITTER, vec![(ParticleSystemDefinition::clone(&definition), [0.0; 3])]);
        world.step_alone(&[eye], 3.0, 1.0);
        assert!(world.count(FIRST) > 0, "the steam is in flight");
        let draw = ParticleDraw { view: &eye, lighting: &[[0.0; 4]; 10], exposure: ExposureStops::default(), fade: 1.0 };
        let mut corners = Vec::new();
        world.vertices(FIRST, &draw, &mut corners);
        assert!(!corners.is_empty(), "the steam is drawn");
        assert!(corners.iter().all(|corner| corner.place.iter().chain(&corner.color).all(|value| value.is_finite())), "every corner is finite");
        assert!(corners.iter().any(|corner| corner.color[3] > 0.0), "some steam shows");
    }

    /// Halo 3's and ODST's mirrors read bit 0 of `256 ·` the particle's first
    /// three seeds as the card stores them: 1.5/256 sets it, 2.5/256 does not,
    /// and 0.5 + 1.5/256 does. Control: each flip reads its own seed.
    #[test]
    fn halo3_mirrors_read_the_particles_seeds() {
        let mut seeds = [0.0; SEEDS];
        seeds[0] = 1.5 / 256.0;
        seeds[1] = 2.5 / 256.0;
        seeds[2] = 0.5 + 1.5 / 256.0;
        assert_eq!(seed_flips(&seeds), [true, false, true]);
        seeds[0] = 2.5 / 256.0;
        assert_eq!(seed_flips(&seeds), [false, false, true], "control: u alone changes");
    }

    /// Off the screen a location is released, pulses on with `particles
    /// continue as usual when offscreen` (unless the throttle disables that and
    /// the system does not ignore throttles), or with `particles freeze when
    /// offscreen` is kept as it is; with no level of detail it is released on
    /// the screen too.
    #[test]
    fn offscreen_locations_pulse_release_and_freeze_as_the_game_does() {
        let plain = Offscreen { continues: false, freezes: false, ignores_throttles: false, lod_unscaled: false, releases: true };
        let away = eye_along([1.0, 0.0, 0.0]);
        let system = |offscreen: Offscreen, lod: Option<[f32; 4]>| {
            let emitter = Emitter { rate: constant(30.0), lifespan: constant(100.0), ..Emitter::for_test() };
            ParticleSystemDefinition { offscreen, lod, ..ParticleSystemDefinition::for_test(&ParticleRules::HALO3, vec![emitter]) }
        };
        // Seen through the first run, behind the eye after it.
        let offscreen = |offscreen: Offscreen, throttled: bool| {
            let mut world = ParticleWorld::of_systems(ParticlePool::BY_EMITTER, vec![(system(offscreen, None), [-10.0, 0.0, 0.0])]);
            run_to(&mut world, &[away], 0.0, throttled);
            let before = (world.count(FIRST), world.systems[0].locations[0].emitters[0].particles[0].age);
            run_to(&mut world, &[away], 0.5, throttled);
            let after = (world.count(FIRST), world.systems[0].locations[0].emitters[0].particles.first().map(|particle| particle.age));
            (before, after)
        };
        let ((made, _), (left, _)) = offscreen(plain, false);
        assert!(made > 0);
        assert_eq!(left, 0, "off the screen: released");
        let continues = Offscreen { continues: true, ..plain };
        let ((made, _), (left, _)) = offscreen(continues, false);
        assert!(left > made, "control: continuing, it pulses on");
        let ((made, age), (left, kept)) = offscreen(Offscreen { freezes: true, ..plain }, false);
        assert_eq!((left, kept), (made, Some(age)), "control: frozen, kept and still");
        let ((_, _), (left, _)) = offscreen(continues, true);
        assert_eq!(left, 0, "the throttle stops continuing");
        let ((made, _), (left, _)) = offscreen(Offscreen { ignores_throttles: true, ..continues }, true);
        assert!(left > made, "control: unless it ignores throttles");

        // Made with no view, then seen nearer than its LOD in.
        let toward = eye_along([-1.0, 0.0, 0.0]);
        let near_lod = |lod| {
            let mut world = ParticleWorld::of_systems(ParticlePool::BY_EMITTER, vec![(system(plain, lod), [-10.0, 0.0, 0.0])]);
            run_to(&mut world, &[], 0.0, false);
            let made = world.count(FIRST);
            run_to(&mut world, &[toward], 0.5, false);
            (made, world.count(FIRST))
        };
        let (made, left) = near_lod(Some([20.0, 100.0, 1.0, 1.0]));
        assert!(made > 0);
        assert_eq!(left, 0, "no LOD: released on the screen too");
        let (made, left) = near_lod(None);
        assert!(left > made, "control: seen whole, it runs on");
    }

    /// `x_distance_lod_scale` = 1 / max(0.001, `effect lod distance scale`)
    /// (Ares `particle_system.cpp:578`): no throttle leaves distances alone;
    /// the control, a throttle of 0.5, doubles them; 0 is held at 0.001.
    #[test]
    fn the_distance_lod_scale_is_the_throttles_inverse() {
        let game = GameId::Halo3;
        let kit = documents(game, Vec::new());
        let objects = LevelObjects { game, ..LevelObjects::default() };
        let states = ObjectStates::new(Arc::new(objects), &ObjectClips::new(&kit.tags()));
        let scale = |effect_lod_scale: Option<f32>| {
            let throttles = LevelThrottles { set: ThrottleSet { effect_lod_scale, ..ThrottleSet::default() }, ..LevelThrottles::default() };
            let mut world = ParticleWorld::default();
            let moment = ObjectMoment { time: 0.0, dt: 0.0, step: WorldClock::new(30.0).advance_ticks(0), eyes: &[] };
            world.step(&WorldStep {
                states: &states, started: &StartedEffects::default(), around: &GridSurroundings { floor: -1.0e6 },
                moment, throttles: &throttles, heap: &ParticleHeap::default(),
            });
            world.distance_scale
        };
        assert_eq!(scale(None), 1.0);
        assert_eq!(scale(Some(1.0)), 1.0);
        assert_eq!(scale(Some(0.5)), 2.0, "the control: a throttled entry");
        assert!((scale(Some(0.0)) - 1000.0).abs() < 1e-2, "held at 0.001: 1/0.001 in f32");
    }
}
