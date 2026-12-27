//! The running particle systems of a level: their types' states, the particles
//! those make and how they move, a rendered frame at a time
//! (`particle_systems_update`, 0x5C6B60).

use crate::effects::classic_effects::{ActiveClusters, CeSprite, Screen, StreamKey, Streams};
use crate::effects::effect_world::WorldStep;
use crate::effects::effects_halo1::particle::step_point;
use crate::effects::particle_systems_halo1::draw::system_sprites;
use crate::effects::particle_systems_halo1::read::{
    CeParticleState, CeParticleSystemDefinition, CreationPhysics, ParticleType, ParticleVariables, TypeVariables,
};
use crate::effects::surroundings::Surroundings;
use crate::game::game_time_halo1::STEP;
use crate::math::random_math_halo1::CeRandom;
use crate::objects::object_attachments::Carried;
use crate::objects::object_markers::MarkerAt;
use crate::objects::object_placement::ObjectIndex;
use crate::physics::point_physics::Medium;
use crate::structures::structure_bsp_constants::ClusterReference;
use blam_tags::math::real_math::{cross, distance, plus};
use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;


/// `particle_systems_initialize`'s `particle system particles` array, which
/// every system shares, attached or made by an effect.
const MOST_SYSTEM_PARTICLES: usize = 512;

/// [`PartKey::run`](crate::effects::effect_world::PartKey::run) of the systems
/// an object carries: this and its index. Those of an effect have the effect's.
const ATTACHMENTS: u32 = 0x8000_0000;

/// How long `particle_system_initialize` steps a new system at once.
const FIRST_STEP: f32 = 0.001;

/// The most states one step may pass through. The game has no such bound
/// (`particle_system_update`), but a state whose durations are all zero or
/// less would never let it out; tool rejects such tags, the editor does not.
const MOST_STATE_CHANGES: u32 = 256;

/// Counts a state change; past [`MOST_STATE_CHANGES`] the step stops where it
/// is, as caught up.
fn caught_up(changes: &mut u32, time_left: &mut f32) -> bool {
    *changes += 1;
    if *changes > MOST_STATE_CHANGES {
        *time_left = 0.0;
        return true;
    }
    false
}

/// What [`advance_state`] steps: a type's or a particle's state, the
/// transition it is in (if any), which way it runs through the list, and the
/// time left of the state or transition and its whole length.
pub(crate) struct StateRun<'a> {
    pub state: &'a mut Option<usize>,
    pub transition: &'a mut Option<usize>,
    pub forward: &'a mut bool,
    pub time_left: &'a mut f32,
    pub length: &'a mut f32,
}

/// The states [`advance_state`] steps through: how many, whether they go
/// round again or come back, and each one's duration bounds (`false`) or
/// transition bounds (`true`).
pub(crate) struct StateList<B: Fn(usize, bool) -> [f32; 2]> {
    pub count: usize,
    pub looping: bool,
    pub bounce: bool,
    pub bounds: B,
}

/// `particle_system_update`'s state loop, which types and particles share:
/// while time is owed, a state passes into its transition (to the next
/// state, or out of all states when there is none) for a random time within
/// its transition bounds, and a transition ends in its state for a random
/// time within that state's duration. `entered` hears the transition each
/// change leaves running, after its time is drawn.
pub(crate) fn advance_state<B: Fn(usize, bool) -> [f32; 2]>(
    run: &mut StateRun<'_>,
    list: &StateList<B>,
    random: &mut CeRandom,
    mut entered: impl FnMut(Option<usize>, &mut CeRandom),
) {
    let mut changes = 0;
    while let Some(state) = *run.state {
        if *run.time_left >= 0.0 {
            break;
        }
        if caught_up(&mut changes, run.time_left) {
            break;
        }
        let bounds = match *run.transition {
            None => {
                *run.transition = next_state(state, run.forward, list.count, list.looping, list.bounce);
                if run.transition.is_none() {
                    *run.state = None;
                }
                (list.bounds)(state, true)
            }
            Some(next) => {
                *run.state = Some(next);
                *run.transition = None;
                (list.bounds)(next, false)
            }
        };
        let length = random.range(bounds[0], bounds[1]);
        *run.time_left += length;
        *run.length = length;
        entered(*run.transition, random);
    }
}

/// `ps_particle_datum`.
#[derive(Debug, Clone)]
pub(crate) struct PsParticle {
    /// Counts those of its system in the order they were made.
    pub number: u32,
    pub forward: bool,
    pub valid: bool,
    pub state: Option<usize>,
    pub transition: Option<usize>,
    pub time_left: f32,
    pub length: f32,
    pub position: [f32; 3],
    pub cluster: Option<ClusterReference>,
    pub velocity: [f32; 3],
    pub axis: [f32; 3],
    pub rotation: f32,
    /// -1 until it first has a state with sprites, which picks one at random.
    pub sprite: f32,
    pub variables: ParticleVariables,
    pub transition_variables: ParticleVariables,
}

/// `particle_type`.
#[derive(Debug, Clone, Default)]
pub(crate) struct RunningType {
    pub state: Option<usize>,
    pub transition: Option<usize>,
    pub time_left: f32,
    pub length: f32,
    pub variables: TypeVariables,
    pub fractional: f32,
    pub forward: bool,
    /// The first made is last: each new one goes in front.
    pub particles: VecDeque<PsParticle>,
}

/// Where a system makes its particles.
#[derive(Debug)]
enum Stand {
    /// At the markers of an object's attachment. A name that no node has gives
    /// no marker and makes nothing.
    Attachment { carried: Carried<CeParticleSystemDefinition>, markers: Vec<MarkerAt> },
    /// On no object: `physics` of its tag moves it.
    Free,
}

/// `particle_system_datum`.
#[derive(Debug)]
pub(crate) struct RunningSystem {
    pub definition: Arc<CeParticleSystemDefinition>,
    /// [`PartKey::run`](crate::effects::effect_world::PartKey::run) of its
    /// sprites, and which system of that run it is.
    pub run: u32,
    pub slot: u32,
    stream: StreamKey,
    stand: Stand,
    /// Where it makes particles and which way that faces: its markers, or the
    /// one place it is.
    places: Vec<([f32; 3], [f32; 3])>,
    velocity: [f32; 3],
    /// Makes new particles.
    on: bool,
    /// Its object shows; a hidden attachment has no running particles.
    pub shown: bool,
    /// Where the game has it: its object's cluster, or that of its own place.
    cluster: Option<ClusterReference>,
    /// That cluster is active. Only the drawing asks (0x505690): the update
    /// (0x5C6B60) and the new particles (0x5C5E60) go on without it.
    active: bool,
    scale: f32,
    /// Alpha, red, green, blue.
    color: [f32; 4],
    /// What `light_particle` found under it; alpha-blended sprites take it.
    pub lighting: [f32; 3],
    /// To the nearest eye.
    distance: f32,
    /// None before the first step.
    pub types: Vec<RunningType>,
    /// Before the end of its first step.
    first: bool,
    /// Particles it made, in all.
    made: u32,
}

/// How an effect's part starts a system on no object: where, going how fast,
/// tinted and scaled.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SystemStart {
    /// [`PartKey::run`](crate::effects::effect_world::PartKey::run) of the
    /// effect.
    pub run: u32,
    pub stream: StreamKey,
    pub position: [f32; 3],
    pub velocity: [f32; 3],
    /// Alpha, red, green, blue.
    pub color: [f32; 4],
    pub scale: f32,
}

/// One step of a system.
#[derive(Clone, Copy)]
struct Through<'a> {
    around: &'a dyn Surroundings,
    /// In a level, not in a preview, which has no clusters.
    level: bool,
    /// When it ends.
    now: f64,
    dt: f32,
}

impl Through<'_> {
    /// Whether something in `cluster` is inside the map. A preview has no
    /// outside.
    fn in_map(&self, cluster: Option<ClusterReference>) -> bool {
        !self.level || cluster.is_some()
    }
}

/// Every particle system of a level.
#[derive(Debug, Default)]
pub(crate) struct ParticleSystems {
    /// Nearest to an eye first.
    systems: Vec<RunningSystem>,
    /// Systems that effects started, in all.
    started: u32,
}

impl ParticleSystems {
    /// `carried`: those of the objects' attachments.
    pub fn new(carried: Vec<Carried<CeParticleSystemDefinition>>) -> Self {
        let mut systems = Self::default();
        systems.hang(carried);
        systems
    }

    /// The systems on the objects of `family` end, and `carried` start.
    pub fn replace(&mut self, family: &[ObjectIndex], carried: Vec<Carried<CeParticleSystemDefinition>>) {
        self.systems.retain(|system| match &system.stand {
            Stand::Attachment { carried, .. } => !family.contains(&carried.at.object),
            Stand::Free => true,
        });
        self.hang(carried);
    }

    /// The markers of one attachment follow each other: one system for all of
    /// them.
    fn hang(&mut self, carried: Vec<Carried<CeParticleSystemDefinition>>) {
        let mut slots: BTreeMap<ObjectIndex, u32> = BTreeMap::new();
        let first = self.systems.len();
        for one in carried {
            if let Some(Stand::Attachment { carried, markers }) = self.systems[first..].last_mut().map(|system| &mut system.stand)
                && (carried.at.object, carried.source) == (one.at.object, one.source)
            {
                markers.push(one.at);
                continue;
            }
            let object = one.at.object;
            let slot = slots.entry(object).or_default();
            let stream = StreamKey { object: Some(object), deterministic: false };
            self.systems.push(RunningSystem {
                stand: Stand::Attachment { markers: vec![one.at], carried: one.clone() },
                ..RunningSystem::new(one.definition, ATTACHMENTS | object.0, *slot, stream)
            });
            *slot += 1;
        }
    }

    /// As if no step had been.
    pub fn restart(&mut self) {
        self.systems.retain_mut(|system| {
            system.types.clear();
            (system.first, system.made) = (true, 0);
            matches!(system.stand, Stand::Attachment { .. })
        });
        self.started = 0;
    }

    /// Where the systems stand now and what their objects give them, before the
    /// steps of a frame.
    pub fn follow(&mut self, cx: &WorldStep<'_>, active_clusters: &ActiveClusters) {
        for system in &mut self.systems {
            if let Stand::Attachment { carried, markers } = &system.stand {
                let row = cx.states.row(carried.at.object);
                system.shown = row.shown;
                if !system.shown {
                    system.types.clear();
                    system.first = true;
                    continue;
                }
                system.cluster = row.cluster;
                let now = cx.states.now(carried);
                // `object_get_function_value`: no function is on, at one. An
                // object outside the map makes nothing (0x5C6B60).
                let in_map = system.cluster.is_some() || is_preview(active_clusters);
                (system.scale, system.on) = (now.scales[0].value, now.scales[0].on && in_map);
                let [red, green, blue] = now.change_color.unwrap_or([1.0; 3]);
                system.color = [1.0, red, green, blue];
                system.places.clear();
                system.places.extend(markers.iter().map(|marker| {
                    let frame = cx.states.marker(marker);
                    ([frame[9], frame[10], frame[11]], [frame[0], frame[1], frame[2]])
                }));
            }
            system.look_from(cx);
        }
        // The particles all systems share go to the nearest first.
        self.systems.sort_unstable_by(|a, b| a.distance.total_cmp(&b.distance).then((a.run, a.slot).cmp(&(b.run, b.slot))));
    }

    /// `particle_system_new_unattached` (0x529D90), as an effect's part makes a
    /// system: lit by what `light_particle` finds below it, and stepped a
    /// thousandth of a second at once.
    pub fn start(
        &mut self,
        definition: &Arc<CeParticleSystemDefinition>,
        start: SystemStart,
        cx: &WorldStep<'_>,
        now: f64,
        random: &mut CeRandom,
        active_clusters: &ActiveClusters,
    ) {
        let mut system = RunningSystem {
            places: vec![(start.position, [0.0; 3])],
            velocity: start.velocity,
            scale: start.scale,
            color: start.color,
            lighting: cx.around.light(start.position).ambient,
            ..RunningSystem::new(Arc::clone(definition), start.run, self.started, start.stream)
        };
        self.started = self.started.wrapping_add(1);
        system.look_from(cx);
        let mut room = self.room();
        let through = Through { around: cx.around, level: !is_preview(active_clusters), now, dt: FIRST_STEP };
        if system.step(through, random, &mut room) {
            system.active = active_clusters.admits(system.cluster);
            self.systems.push(system);
        }
    }

    /// The frame, or part of one, of `dt` seconds that ends at `now`.
    pub fn step(&mut self, cx: &WorldStep<'_>, now: f64, dt: f32, streams: &mut Streams, active_clusters: &ActiveClusters) {
        let mut room = self.room();
        let through = Through { around: cx.around, level: !is_preview(active_clusters), now, dt };
        self.systems.retain_mut(|system| {
            let runs = !system.shown || system.step(through, streams.of(system.stream, cx.states.objects()), &mut room);
            system.active = active_clusters.admits(system.cluster);
            // `particle_system_delete` takes one on no object once no type is
            // in a state.
            let keep = runs || matches!(system.stand, Stand::Attachment { .. });
            if !keep {
                room += system.particles();
            }
            keep
        });
    }

    fn room(&self) -> usize {
        MOST_SYSTEM_PARTICLES.saturating_sub(self.systems.iter().map(RunningSystem::particles).sum())
    }

    pub fn moves(&self) -> bool {
        self.systems.iter().any(RunningSystem::moves)
    }

    /// `particle_system_render` for every system in an active cluster
    /// (0x505690). Each particle's own cluster is the view's to test.
    pub fn sprites(&self, screen: &Screen, out: &mut Vec<CeSprite>) {
        for system in self.systems.iter().filter(|system| system.shown && system.active) {
            system_sprites(system, screen, out);
        }
    }
}

impl RunningSystem {
    /// The object it goes with: the one it hangs on, or its effect's.
    pub(crate) fn object(&self) -> Option<ObjectIndex> {
        self.stream.object
    }

    /// `particle_system_new_attached`, but for what its first step does.
    fn new(definition: Arc<CeParticleSystemDefinition>, run: u32, slot: u32, stream: StreamKey) -> Self {
        Self {
            definition,
            run,
            slot,
            stream,
            stand: Stand::Free,
            places: Vec::new(),
            velocity: [0.0; 3],
            on: true,
            shown: true,
            cluster: None,
            active: true,
            scale: 1.0,
            color: [1.0; 4],
            lighting: [1.0; 3],
            distance: f32::INFINITY,
            types: Vec::new(),
            first: true,
            made: 0,
        }
    }

    fn look_from(&mut self, cx: &WorldStep<'_>) {
        let far = |at: [f32; 3]| cx.moment.eyes.iter().map(|eye| distance(eye.position, at)).fold(f32::INFINITY, f32::min);
        self.distance = self.places.first().map_or(f32::INFINITY, |&(at, _)| far(at));
    }

    fn particles(&self) -> usize {
        self.types.iter().map(|run| run.particles.len()).sum()
    }

    fn moves(&self) -> bool {
        let runs = |(kind, run): (&ParticleType, &RunningType)| !kind.flags.disabled && run.state.is_some();
        self.shown
            && (self.types.is_empty()
                || ((self.on || self.particles() > 0) && self.definition.types.iter().zip(&self.types).any(runs)))
    }

    /// `particle_system_update`: a system on no object moves by its own point
    /// physics; then the types go through their states, making and moving
    /// their particles. True while any type is in a state. It makes no more
    /// than `room` particles, which it takes from.
    fn step(&mut self, through: Through<'_>, random: &mut CeRandom, room: &mut usize) -> bool {
        let definition = Arc::clone(&self.definition);
        if self.types.is_empty() {
            // `particle_system_initialize`: every type in its first state for a
            // time from its bounds.
            self.types.extend(definition.types.iter().map(|kind| {
                let [low, high] = kind.states.first().map_or([0.0; 2], |state| state.duration);
                let length = random.range(low, high);
                RunningType { state: Some(0), time_left: length, length, forward: true, ..RunningType::default() }
            }));
        }
        let first = std::mem::replace(&mut self.first, false);
        let through = if first { Through { dt: FIRST_STEP, ..through } } else { through };
        let attached = matches!(self.stand, Stand::Attachment { .. });
        // `particle_system_update_default`, which explosion uses too.
        if !attached
            && let (Some(physics), Some((position, _))) = (definition.physics.as_deref(), self.places.first_mut())
        {
            step_point(physics, position, &mut self.velocity, 1.0, through.around, through.now, through.dt);
        }
        if !attached {
            self.cluster = self.places.first().and_then(|&(position, _)| through.around.cluster(position));
        }
        // One outside the map still runs its states, and makes nothing.
        let places = if through.in_map(self.cluster) { self.places.as_slice() } else { &[] };
        let mut active = false;
        for (kind, run) in definition.types.iter().zip(&mut self.types) {
            if kind.flags.disabled {
                continue;
            }
            run.time_left -= through.dt;
            advance_state(
                &mut StateRun {
                    state: &mut run.state,
                    transition: &mut run.transition,
                    forward: &mut run.forward,
                    time_left: &mut run.time_left,
                    length: &mut run.length,
                },
                &StateList {
                    count: kind.states.len(),
                    // A system on no object never goes round again.
                    looping: kind.flags.type_states_loop && attached,
                    bounce: kind.flags.type_states_bounce,
                    bounds: |at, into_transition| {
                        let state = &kind.states[at];
                        if into_transition { state.transition } else { state.duration }
                    },
                },
                random,
                |_, _| {},
            );
            let Some(state) = run.state else {
                *room += run.particles.len();
                run.particles.clear();
                continue;
            };
            run.variables = match run.transition {
                None => kind.states[state].variables,
                Some(next) => kind.states[state].variables.mix(&kind.states[next].variables, share_left(run.time_left, run.length)),
            };
            if kind.flags.tint_by_effect_color {
                for channel in 0..4 {
                    run.variables.color[channel] *= self.color[channel];
                }
            }
            let flags = &kind.flags;
            let variables = &mut run.variables;
            for (scales, value) in [
                (flags.minimum_count_scales, &mut variables.minimum),
                (flags.creation_rate_scales, &mut variables.rate),
                (flags.scale_scales, &mut variables.scale),
                (flags.animation_rate_scales, &mut variables.animation),
                (flags.rotation_rate_scales, &mut variables.rotation),
            ] {
                if scales {
                    *value *= self.scale;
                }
            }
            if self.on {
                let from = Making { first, scale: self.scale, places, velocity: self.velocity, made: &mut self.made };
                new_particles(kind, run, from, through, random, room);
            }
            let before = run.particles.len();
            update_particles(kind, run, through, random);
            *room += before - run.particles.len();
            active = true;
        }
        active
    }
}

/// An object opened alone, which has no mask of active clusters.
fn is_preview(active_clusters: &ActiveClusters) -> bool {
    active_clusters.admits(None)
}

/// How much of a state's or a transition's time is left, of 1.
pub(crate) fn share_left(time_left: f32, length: f32) -> f32 {
    if length != 0.0 { (time_left / length).clamp(0.0, 1.0) } else { 0.0 }
}

/// The system a type makes particles for: whether this is its first step, its
/// scale, the places it makes them at, and its own velocity, which they start
/// with.
struct Making<'a> {
    first: bool,
    scale: f32,
    places: &'a [([f32; 3], [f32; 3])],
    velocity: [f32; 3],
    made: &'a mut u32,
}

/// `particle_system_new_particles`: the type's initial count the first time,
/// else what its creation rate makes of the time, at random among the
/// attachment's markers. It does not ask for an active cluster (0x5C5E60), and
/// gives one that starts outside the map back at once.
fn new_particles(kind: &ParticleType, run: &mut RunningType, from: Making<'_>, through: Through<'_>, random: &mut CeRandom, room: &mut usize) {
    let Making { first, scale, places, velocity: system_velocity, made: number } = from;
    let Some(state) = run.state else {
        return;
    };
    let wanted = if first {
        if kind.flags.initial_count_scales { (kind.initial_count as f32 * scale + 0.5) as i32 } else { kind.initial_count }
    } else {
        let made = run.variables.rate * through.dt;
        let whole = made as i32;
        let mut wanted = (run.particles.len() as i32).saturating_add(whole);
        run.fractional += made - whole as f32;
        if run.fractional > 1.0 {
            run.fractional -= 1.0;
            wanted = wanted.saturating_add(1);
        }
        wanted
    };
    let physics = if first { kind.initial_physics } else { kind.states[state].creation_physics };
    // One try each: a place may lie outside the map. The game also stops at 128
    // a call, whatever the tag asks for.
    let tries = wanted.saturating_sub(run.particles.len() as i32);
    for _ in 0..tries {
        if places.is_empty() || *room == 0 {
            break;
        }
        let rotation = random.range(0.0, std::f32::consts::TAU);
        let (position, forward) = places[random.index(places.len())];
        // Each creation adds the system's own velocity; a jet adds it before
        // it works out its axis.
        let (position, velocity, axis) = match physics {
            CreationPhysics::Explosion => {
                let (position, velocity, axis) = explosion(kind, position, random);
                (position, plus(velocity, system_velocity), axis)
            }
            CreationPhysics::Jet => jet(kind.constants, position, forward, system_velocity, random),
            CreationPhysics::Default => (position, system_velocity, [0.0; 3]),
        };
        let cluster = through.around.cluster(position);
        if !through.in_map(cluster) {
            continue;
        }
        *room -= 1;
        run.particles.push_front(PsParticle {
            number: *number,
            forward: true,
            valid: true,
            state: None,
            transition: None,
            time_left: 0.0,
            length: 0.0,
            position,
            cluster,
            velocity,
            axis,
            rotation,
            sprite: -1.0,
            variables: ParticleVariables::default(),
            transition_variables: ParticleVariables::default(),
        });
        *number = number.wrapping_add(1);
    }
    // Short of the minimum, the state hurries on.
    if (run.particles.len() as f32) < run.variables.minimum {
        run.time_left *= 0.3;
    }
}

/// `randomize_particle_variables`: scale, rates and alpha at random, the
/// color's channels together.
pub(crate) fn randomize(state: &CeParticleState, random: &mut CeRandom) -> ParticleVariables {
    let together = random.range(0.0, 1.0);
    let animation = random.range(state.animation_rate[0], state.animation_rate[1]);
    let rotation = random.range(state.rotation_rate[0], state.rotation_rate[1]);
    let scale = random.range(state.scale[0], state.scale[1]);
    let [low, high] = state.colors;
    let alpha = random.range(low[0], high[0]);
    ParticleVariables {
        scale,
        animation,
        rotation,
        color: [
            alpha,
            (high[1] - low[1]) * together + low[1],
            (high[2] - low[2]) * together + low[2],
            (high[3] - low[3]) * together + low[3],
        ],
    }
}

/// `particle_system_next_type_state_index` and
/// `particle_system_next_particle_state_index`: the next state, round again
/// or back again if the flags say, else none.
pub(crate) fn next_state(
    state: usize,
    forward: &mut bool,
    count: usize,
    looping: bool,
    bounce: bool,
) -> Option<usize> {
    let step: isize = if *forward { 1 } else { -1 };
    let next = state as isize + step;
    if next >= 0 && (next as usize) < count {
        return Some(next as usize);
    }
    if !looping || count == 0 {
        return None;
    }
    if bounce {
        *forward = !*forward;
        let back = state as isize - step;
        return Some(if back >= 0 {
            (back as usize).min(count - 1)
        } else {
            0
        });
    }
    Some(0)
}

/// `particle_system_new_particle_explosion`: out from the marker at random,
/// spread across by the first constant and up by the second, going at the
/// third times that; the axis lies flat, square to the way out.
fn explosion(
    kind: &ParticleType,
    marker: [f32; 3],
    random: &mut CeRandom,
) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let [across, up, speed] = kind.constants;
    let direction = random.direction3d();
    let out = [
        direction[0] * across,
        direction[1] * across,
        direction[2] * up,
    ];
    let position = std::array::from_fn(|axis| marker[axis] + out[axis]);
    let velocity = out.map(|axis| axis * speed);
    // `rotate_vector_about_axis` by a quarter turn about up.
    let axis = [-out[1], out[0], 0.0];
    (position, velocity, axis)
}

/// `particle_system_new_particle_jet` (HCEX 0x8373B830): along the marker's
/// forward at the first constant per tick, a share (the second) of it at
/// random, plus the system's velocity; the axis is square to the way it then
/// goes (the system's velocity included, as the game crosses after the add)
/// and the forward, or to up when the third constant is set.
pub(crate) fn jet(
    [speed, spread, upright]: [f32; 3],
    marker: [f32; 3],
    forward: [f32; 3],
    system_velocity: [f32; 3],
    random: &mut CeRandom,
) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let per_tick = speed * STEP;
    let scattered = spread * per_tick;
    let straight = (1.0 - spread) * per_tick;
    let direction = random.direction3d();
    let velocity: [f32; 3] = std::array::from_fn(|axis| {
        direction[axis] * scattered + forward[axis] * straight + system_velocity[axis]
    });
    let axis = if upright == 0.0 {
        cross(forward, velocity)
    } else {
        cross(velocity, [0.0, 0.0, 1.0])
    };
    (marker, velocity, axis)
}

/// The particles of one type through their states, turned, animated and
/// moved; those out of states, or killed where the flags say, go.
fn update_particles(kind: &ParticleType, run: &mut RunningType, through: Through<'_>, random: &mut CeRandom) {
    let Through { around, now, dt, .. } = through;
    let multipliers = run.variables;
    let states = &kind.particle_states;
    run.particles.retain_mut(|particle| {
        particle.time_left -= dt;
        if particle.state.is_none() && !states.is_empty() {
            particle.state = Some(0);
            let length = random.range(states[0].duration[0], states[0].duration[1]);
            particle.time_left = length;
            particle.length = length;
            particle.variables = randomize(&states[0], random);
        }
        if !particle.valid {
            particle.state = None;
        }
        let (variables, transition_variables) =
            (&mut particle.variables, &mut particle.transition_variables);
        advance_state(
            &mut StateRun {
                state: &mut particle.state,
                transition: &mut particle.transition,
                forward: &mut particle.forward,
                time_left: &mut particle.time_left,
                length: &mut particle.length,
            },
            &StateList {
                count: states.len(),
                looping: kind.flags.particle_states_loop,
                bounce: kind.flags.particle_states_bounce,
                bounds: |at, into_transition| {
                    let state = &states[at];
                    if into_transition { state.transition } else { state.duration }
                },
            },
            random,
            // Into a transition, the next state's variables are drawn; out
            // of it, they become the particle's.
            |transition, random| match transition {
                None => *variables = *transition_variables,
                Some(next) => *transition_variables = randomize(&states[next], random),
            },
        );
        let Some(state) = particle.state else {
            return false;
        };
        let t = share_left(particle.time_left, particle.length);
        let rates = match particle.transition {
            None => particle.variables,
            Some(_) => particle.variables.mix(&particle.transition_variables, t),
        };
        particle.rotation += rates.rotation * multipliers.rotation * dt;
        particle.sprite += rates.animation * multipliers.animation * dt;
        // `particle_system_update_particle_default`.
        let current = &states[state];
        let (physics, radius) = match particle.transition.map(|next| &states[next]) {
            None => (current.physics.as_deref().cloned(), current.radius),
            Some(next) => {
                // The physics and the radius blend in opposite directions on
                // purpose: `point_physics_definition_interpolate(current,
                // next, t)` (HCEX 0x836E06C0) gives `current * (1 - t) + next
                // * t`, while the radius is `current * t + next * (1 - t)`.
                // That is the game's, so it stays.
                let physics = match (current.physics.as_deref(), next.physics.as_deref()) {
                    (Some(a), Some(b)) => Some(a.lerp(b, t)),
                    (a, b) => a.or(b).cloned(),
                };
                (physics, current.radius * t + next.radius * (1.0 - t))
            }
        };
        if let Some(physics) = physics {
            let radius = radius * multipliers.radius * kind.radius;
            let (medium, step) = step_point(&physics, &mut particle.position, &mut particle.velocity, radius, around, now, dt);
            // tag_test 0x52B220: `point_physics_update`'s answer, in air (1), in
            // water (2) or touching (4), against the type's `particles die in
            // air` (0x20), `in water` (0x10), `on ground` (0x40).
            let dies = match medium {
                Medium::Air => kind.flags.die_in_air,
                Medium::Water => kind.flags.die_in_water,
            };
            if dies || (step.died && kind.flags.die_on_ground) {
                particle.valid = false;
            }
        }
        // `particle_system_render` picks the first sprite of one that has none.
        // Picked here, a frame may be drawn any number of times.
        if particle.sprite == -1.0
            && let Some((_, count @ 1..)) = current.sheet
        {
            particle.sprite = random.index(count) as f32;
        }
        particle.cluster = around.cluster(particle.position);
        particle.valid
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effects::surroundings::GridSurroundings;
    use crate::tag_files::test_kits::kit;
    use blam_tags::game::GameId;

    /// Every system shares `particle system particles`, 512 of them
    /// (`particle_systems_initialize`, MCC Sapien 0x4BBE17: a data array of
    /// 0x200 elements of 0x80 bytes). With all but ten taken by other
    /// systems, `effects\particle systems\explosion large`, whose one type
    /// starts with 30 (its `initial particle count`), makes some, up to the
    /// ten left; with none left it makes none; alone it makes more than ten.
    /// (Not the steam jet: unattached, it makes about one particle a few
    /// steps in and its `ON` state is cut by 0.3 on every step short of its
    /// minimum count, 0x5C6508-0x5C6533, so it is over before ten.)
    #[test]
    fn particle_systems_make_only_what_the_shared_array_has_room_for() {
        assert_eq!(MOST_SYSTEM_PARTICLES, 512);
        let Some(kit) = kit(GameId::HaloCe) else { return };
        let path = r"effects\particle systems\explosion large";
        let definition = kit.tags().runtime::<CeParticleSystemDefinition>((b"pctl", path), &()).expect(path);
        let around = GridSurroundings { floor: 0.0 };
        let made = |others: usize| {
            let stream = StreamKey { object: None, deterministic: false };
            let mut system = RunningSystem { places: vec![([0.0, 0.0, 10.0], [0.0, 0.0, 1.0])], ..RunningSystem::new(Arc::clone(&definition), 1, 0, stream) };
            let mut random = CeRandom::seeded(7);
            let mut most = 0;
            for step in 1..=90 {
                let mut room = MOST_SYSTEM_PARTICLES.saturating_sub(others + system.particles());
                let through = Through { around: &around, level: false, now: f64::from(step) / 30.0, dt: 1.0 / 30.0 };
                system.step(through, &mut random, &mut room);
                assert!(others + system.particles() <= MOST_SYSTEM_PARTICLES, "step {step}: past the shared array");
                most = most.max(system.particles());
            }
            most
        };
        let left = 10;
        assert!(made(0) > left, "on its own it makes more than {left}");
        // Some, up to the room left: none at all would pass a bare `<=`.
        assert!((1..=left).contains(&made(MOST_SYSTEM_PARTICLES - left)));
        assert_eq!(made(MOST_SYSTEM_PARTICLES), 0, "a full array leaves no room");
    }

    /// In a level a system outside the map makes nothing (0x5C5E60 wants a
    /// cluster, whichever), and what it does not make takes no room. The grid
    /// has no clusters, so all of it is outside; a preview does not ask.
    #[test]
    fn a_system_outside_the_map_makes_nothing() {
        let Some(kit) = kit(GameId::HaloCe) else { return };
        let path = r"effects\particle systems\explosion large";
        let definition = kit.tags().runtime::<CeParticleSystemDefinition>((b"pctl", path), &()).expect(path);
        let around = GridSurroundings { floor: 0.0 };
        let made = |level: bool| {
            let stream = StreamKey { object: None, deterministic: false };
            let mut system = RunningSystem { places: vec![([0.0, 0.0, 10.0], [0.0, 0.0, 1.0])], ..RunningSystem::new(Arc::clone(&definition), 1, 0, stream) };
            let mut room = MOST_SYSTEM_PARTICLES;
            system.step(Through { around: &around, level, now: 0.0, dt: FIRST_STEP }, &mut CeRandom::seeded(7), &mut room);
            assert_eq!(room, MOST_SYSTEM_PARTICLES - system.particles());
            system.particles()
        };
        assert_eq!(made(true), 0);
        assert!(made(false) > 0, "control: a preview has no outside");
    }
}
