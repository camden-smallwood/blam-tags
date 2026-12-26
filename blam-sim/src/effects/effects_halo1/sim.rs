//! Halo CE's effects as their events let particles go, tick by tick, and the
//! level's one pool of those.

use crate::effects::classic_effects::{ActiveClusters, CeSprite, Screen, StreamKey, Streams};
use crate::effects::effect_rules::EffectRules;
use crate::effects::effect_world::{DecalRequest, PartKey, PartLocation, WorldStep};
use crate::effects::effects::definition::{EffectDefinition, EffectEvent, EffectPart, EffectPartKind, PartFacing, PartRun, PartScales};
use crate::effects::effects::placement::{PlaceAt, vector_axes};
use crate::effects::effects::rolls::RolledPass;
use crate::effects::effects::started::{EffectHost, RunId, StartedEffect};
use crate::effects::effects::times::EffectTimes;
use crate::effects::effects_halo1::draw::{is_seen, particle_sprite};
use crate::effects::effects_halo1::events::{event_particle_count, integral};
use crate::effects::effects_halo1::particle::{BACKWARDS, CeParticle, Fate, MIRROR_U, MIRROR_V, Pose, Ride, next_sequence, update_particle};
use crate::effects::effects_halo1::read::CeParticlePart;
use crate::effects::particle_systems_halo1::sim::{ParticleSystems, SystemStart};
use crate::effects::surroundings::{Surroundings, SurroundingLight};
use crate::game::game_time_halo1::STEP;
use crate::math::random_math::Random;
use crate::math::random_math_halo1::CeRandom;
use crate::objects::object_placement::ObjectIndex;
use crate::physics::point_physics::Medium;
use crate::structures::structure_bsp_constants::ClusterReference;
use blam_tags::game::GameId;
use blam_tags::math::color_math::rgb_colors_interpolate_halo1;
use blam_tags::math::matrix_math::{affine_inverse, frame, transform_point, transform_vector};
use blam_tags::math::real_math::{distance, plus, rotate_about_scaled_last};
use blam_tags_definitions::runtime::TagReference;
use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::sync::Arc;

/// The `particle` array, one for the whole game (0x4BB6F0).
pub const MOST_PARTICLES: usize = 1024;

/// `particles_update` deletes a particle not drawn for more than this many
/// rendered frames; `render_particles` leaves one at or below its `fade end
/// size` on screen undrawn, so small and distant ones die.
pub const MOST_UNDRAWN_FRAMES: u32 = 15;

/// The most effects that particles made and that run at once. The game's array
/// holds 256 effects of every kind; this only stops effects that make each other
/// without end.
const MOST_MADE: usize = 1024;

/// Idle allocation slots retained for the per-event particle counts.
const MOST_SPARE_COUNTS: usize = 32;

/// The one effect whose `decal` parts the game does not make: 0x4D6A90
/// compares the effect's path with this (0x4D6B14 to 0x4D6B47) and returns for
/// a `deca` (0x4D6B49).
const NO_DECALS: &str = r"scenery\emitters\burning_flame\effects\burning";

/// `A scales values` and `B scales values` of an event's `particles`, beyond
/// those they share with its parts.
const COUNT: u32 = 1 << 5;
const COUNT_DELTA: u32 = 1 << 6;
const DISTRIBUTION_RADIUS: u32 = 1 << 7;
const DISTRIBUTION_RADIUS_DELTA: u32 = 1 << 8;
const RADIUS: u32 = 1 << 9;
const RADIUS_DELTA: u32 = 1 << 10;
const TINT: u32 = 1 << 11;

/// [`PartKey::run`] of the effects that particles make; the others have their
/// [`RunId`].
const MADE: u32 = 0x4000_0000;

const TICK: f64 = 1.0 / 30.0;

/// The particles of a level.
#[derive(Debug, Default)]
pub(crate) struct ParticlePool(pub(super) Vec<CeParticle>);

impl ParticlePool {
    /// `particle_new` looks for the first free place and makes nothing where
    /// there is none (0x5E4C30, 0x4CFDA0): no old one goes for a new one.
    pub fn is_full(&self) -> bool {
        self.count() >= MOST_PARTICLES
    }

    pub fn add(&mut self, particle: CeParticle) {
        if !self.is_full() {
            self.0.push(particle);
        }
    }

    pub fn count(&self) -> usize {
        self.0.len()
    }

    /// Every particle's sprite, `share` of the way into the next tick, in the
    /// order the game builds them: by `particle` tag and then by cluster,
    /// whatever effect let them go (0x673CB2).
    pub fn sprites(&self, screen: &Screen, share: f32, out: &mut Vec<CeSprite>) {
        let mut built: Vec<&CeParticle> = self.0.iter().collect();
        built.sort_by(|a, b| build_order(a, b));
        out.extend(built.into_iter().filter_map(|particle| particle_sprite(particle, screen, share)));
    }
}

/// The game compares the tags by their index, the order they were loaded in;
/// here it is their path's.
fn build_order(a: &CeParticle, b: &CeParticle) -> Ordering {
    let place = |particle: &CeParticle| particle.cluster.map(|cluster| (cluster.bsp, cluster.cluster));
    let by_tag = if Arc::ptr_eq(&a.definition, &b.definition) {
        Ordering::Equal
    } else {
        // Two of one path: the tag was edited while the old one's lived.
        a.definition.tag.path.cmp(&b.definition.tag.path).then_with(|| Arc::as_ptr(&a.definition).cmp(&Arc::as_ptr(&b.definition)))
    };
    by_tag.then_with(|| place(a).cmp(&place(b)))
}

/// An effect that a particle made as it hit something or died.
#[derive(Debug, Clone)]
pub(crate) struct MadeEffect {
    pub definition: Arc<EffectDefinition>,
    /// Where it was made, forward along the particle's way.
    pub frame: [f32; 12],
    pub cluster: Option<ClusterReference>,
    pub at: f64,
    pub impact: f32,
}

/// One place of a location.
#[derive(Debug, Clone, Copy)]
struct Standing {
    /// In the world.
    frame: [f32; 12],
    /// For what stays attached to it.
    ride: Ride,
}

/// What let a run go.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Source {
    Started(RunId),
    Particle,
}

/// How much of a run was there before its next tick.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Seen {
    /// It began with this tick: an event at its very start is in it.
    Not,
    /// It began before; what its events let go until now is past.
    Late,
    Before,
}

/// A pass of an event that lets particles go.
#[derive(Debug)]
struct Entered {
    event: usize,
    /// [`RolledPass::start`].
    start: f64,
    /// By element of the event's `particles`.
    counts: Vec<f32>,
    /// How far it was when it last let some go; -1 before the first time.
    share: f32,
}

/// One run of an effect that shows sprites or asks for decals.
#[derive(Debug)]
struct EffectRun {
    source: Source,
    /// [`PartKey::run`].
    key: u32,
    definition: Arc<EffectDefinition>,
    stream: StreamKey,
    /// How many effects made each other up to it.
    depth: u8,
    times: EffectTimes,
    began: f64,
    ended: Option<f64>,
    /// By location.
    places: Vec<Vec<Standing>>,
    shown: bool,
    /// Where `effect_update` (0x4D4D30) looks for an active cluster: at the
    /// root of the object it stands on, else where it was made.
    location: PartLocation,
    /// An object's attachment made it (0x4D2D20 alone sets flag 2). Out of the
    /// active clusters it pauses, and every other effect is deleted.
    attached: bool,
    deleted: bool,
    /// Attached effects ask `scenario_location_underwater` at their object;
    /// a free effect asks at each location (0x8719D0).
    creation_origin: Option<[f32; 3]>,
    scales: [f32; 2],
    color: [f32; 3],
    /// What all it makes goes with: that of the particle that made it.
    velocity: [f32; 3],
    /// To the nearest eye.
    distance: f32,
    seen: Seen,
    entered: Vec<Entered>,
}

/// What a run needs of the tick it goes through.
struct Tick<'a, 'w> {
    cx: &'a WorldStep<'w>,
    now: f64,
    /// Ticks were dropped before it.
    resumed: bool,
    random: &'a mut CeRandom,
    pool: &'a mut ParticlePool,
    passes: &'a mut Vec<RolledPass>,
    spare_counts: &'a mut Vec<Vec<f32>>,
    systems: &'a mut ParticleSystems,
    decals: &'a mut Vec<DecalRequest>,
    active_clusters: &'a ActiveClusters,
}

fn place_of(frame: &[f32; 12]) -> [f32; 3] {
    [frame[9], frame[10], frame[11]]
}

/// A range as its lower bound and its delta, each times the scales that work on
/// it.
fn scaled(range: [f32; 2], by: [PartScales; 2], bits: [u32; 2], scales: [f32; 2]) -> [f32; 2] {
    [times(range[0], by, bits[0], scales), times(range[1] - range[0], by, bits[1], scales)]
}

/// `value` times those of `scales` that `by` puts on `bit`.
fn times(value: f32, by: [PartScales; 2], bit: u32, scales: [f32; 2]) -> f32 {
    by.iter().zip(scales).filter(|(by, _)| by.has(bit)).fold(value, |value, (_, scale)| value * scale)
}

/// `effect_real_random_range`.
fn roll([lower, delta]: [f32; 2], random: &mut CeRandom) -> f32 {
    random.range(0.0, delta) + lower
}

/// `effect_random_translational_velocity`'s direction: `forward` turned by a
/// share of `cone` about any axis.
fn within_cone(forward: [f32; 3], cone: f32, random: &mut CeRandom) -> [f32; 3] {
    let angle = random.next() * cone;
    if angle == 0.0 {
        return forward;
    }
    let (sine, cosine) = angle.sin_cos();
    rotate_about_scaled_last(forward, random.direction3d(), sine, cosine)
}

/// The place an effect part or particle asks its conditions of.
fn run_at(point: [f32; 3], around: &dyn Surroundings) -> PartRun {
    PartRun { medium: if around.underwater(point) { Medium::Water } else { Medium::Air }, ..PartRun::OUTSIDE }
}

/// Whether an effect makes anything of what is made here.
fn makes_sprites(definition: &EffectDefinition) -> bool {
    definition.events.iter().any(|event| {
        !event.ce_particles.is_empty()
            || event.parts.iter().any(|part| matches!(part.kind, EffectPartKind::CeSystem(_) | EffectPartKind::Decal(_)))
    })
}

impl EffectRun {
    /// `before`: where the next tick begins.
    fn new(effect: &StartedEffect, before: f64, cx: &WorldStep<'_>) -> Self {
        let mut run = Self {
            source: Source::Started(effect.id),
            key: effect.id.0,
            definition: Arc::clone(&effect.definition),
            stream: StreamKey { object: effect.owner, deterministic: effect.definition.flags.must_be_deterministic },
            depth: 0,
            times: effect.times.clone(),
            began: effect.began,
            ended: effect.ended,
            places: vec![Vec::new(); effect.definition.locations.len()],
            shown: true,
            location: PartLocation::Unknown,
            attached: cx.started.is_attached(effect.id),
            deleted: false,
            creation_origin: None,
            scales: [1.0; 2],
            color: [1.0; 3],
            velocity: [0.0; 3],
            distance: 0.0,
            // Between two frames a run can begin up to two ticks before the
            // next one.
            seen: if effect.began >= before - 2.0 * TICK { Seen::Not } else { Seen::Late },
            entered: Vec::new(),
        };
        run.refresh(effect, cx);
        if let EffectHost::World { cluster, .. } = &effect.host {
            let place = run.places.iter().flatten().next().map(|standing| place_of(&standing.frame));
            run.location = PartLocation::found(cluster.or_else(|| cx.around.cluster(place?)));
        }
        run
    }

    /// What of `effect` moves or changes.
    fn refresh(&mut self, effect: &StartedEffect, cx: &WorldStep<'_>) {
        self.times.clone_from(&effect.times);
        self.ended = effect.ended;
        for (location, standing) in (0u16..).zip(&mut self.places) {
            standing.clear();
            standing.extend(cx.started.places(effect.id, location).iter().map(|place| Standing {
                frame: cx.started.frame(effect, place, cx.states),
                ride: match (place, &effect.host) {
                    (PlaceAt::Object(at), _) => Ride::Object(*at),
                    (PlaceAt::Host { .. }, EffectHost::World { .. }) => Ride::Still,
                    (PlaceAt::Host { .. }, EffectHost::Object(_) | EffectHost::Flight { .. }) => Ride::Run(effect.id, *place),
                },
            }));
        }
        self.shown = effect.owner.is_none_or(|object| cx.states.row(object).shown);
        self.creation_origin = match &effect.host {
            EffectHost::Object(at) => Some(place_of(&cx.states.row(at.object).transform)),
            EffectHost::World { .. } | EffectHost::Flight { .. } => None,
        };
        match &effect.host {
            EffectHost::Object(at) => self.location = cx.states.effect_location(at.object),
            EffectHost::Flight { .. } => {
                let place = self.places.iter().flatten().next().map(|standing| place_of(&standing.frame));
                self.location = place.map_or(PartLocation::Unknown, |place| PartLocation::found(cx.around.cluster(place)));
            }
            EffectHost::World { .. } => {}
        }
        let ([primary, secondary], color) = cx.started.inputs_of(effect, cx.states);
        // The value as it is, off or on (`object_get_function_value`).
        self.scales = [primary.value, secondary.value];
        self.color = color.unwrap_or([1.0; 3]);
        self.look_from(cx);
    }

    fn look_from(&mut self, cx: &WorldStep<'_>) {
        let stands = self.places.iter().flatten().next().map(|standing| place_of(&standing.frame));
        let far = |at: [f32; 3]| cx.moment.eyes.iter().map(|eye| distance(eye.position, at)).fold(f32::INFINITY, f32::min);
        self.distance = stands.map_or(f32::INFINITY, far);
    }

    /// `effect_update` over one tick: every event that runs in it, in order.
    fn tick(&mut self, tick: &mut Tick<'_, '_>) {
        let until = self.ended.map_or(tick.now, |ended| ended.min(tick.now)) - self.began;
        let before = tick.now - TICK - self.began;
        if until < 0.0 || self.deleted {
            return;
        }
        // Its time and its events go on while it pauses (0x4D4D30), and it
        // makes nothing: `effect_generate_parts` and `_particles` are left out.
        // What its event owes by then comes at once when it wakes, because only
        // the latter writes how far the event was.
        let awake = tick.active_clusters.admits_location(self.location);
        if !awake && !self.attached {
            self.deleted = true;
            self.recycle_counts(self.entered.len(), tick);
            return;
        }
        let seen = std::mem::replace(&mut self.seen, Seen::Before);
        if seen != Seen::Not && until <= before {
            self.recycle_counts(self.entered.len(), tick);
            return;
        }
        tick.passes.clear();
        let from = if seen == Seen::Not { f64::NEG_INFINITY } else { before };
        self.times.passes_within(from, until, tick.passes);
        let definition = Arc::clone(&self.definition);
        // Those that go on are put back behind the others.
        let known = self.entered.len();
        for at in 0..tick.passes.len() {
            let pass = tick.passes[at];
            let Some(event) = definition.events.get(pass.event).filter(|_| pass.entered() && pass.begins() <= until) else { continue };
            let share = |time: f64| {
                if pass.duration <= 0.0 { 1.0 } else { ((time - pass.begins()) / f64::from(pass.duration)).clamp(0.0, 1.0) as f32 }
            };
            let entered = self.entered[..known].iter_mut().find(|entered| entered.event == pass.event && entered.start == pass.start);
            let missed_start = (seen == Seen::Late || tick.resumed) && pass.begins() < before;
            let mut entered = match entered {
                Some(entered) => Entered { counts: std::mem::take(&mut entered.counts), ..*entered },
                None => self.enter(event, &pass, !missed_start && self.shown && awake, tick),
            };
            // What it would have let go in time that nothing ran in is not made
            // up for.
            if missed_start {
                entered.share = share(before);
            }
            let reached = share(pass.cut.map_or(until, |cut| cut.min(until)));
            if awake {
                if self.shown {
                    self.let_go(event, &entered, reached, tick);
                }
                entered.share = reached;
            }
            self.entered.push(entered);
        }
        self.recycle_counts(known, tick);
    }

    fn recycle_counts(&mut self, count: usize, tick: &mut Tick<'_, '_>) {
        for mut entered in self.entered.drain(..count) {
            if entered.counts.capacity() != 0 && tick.spare_counts.len() < MOST_SPARE_COUNTS {
                entered.counts.clear();
                tick.spare_counts.push(entered.counts);
            }
        }
    }

    /// An event's duration begins: how many of each particle it will let go,
    /// and what its parts make, in the tag's order (`effect_generate_parts`,
    /// 0x4D6600).
    fn enter(&self, event: &EffectEvent, pass: &RolledPass, make_parts: bool, tick: &mut Tick<'_, '_>) -> Entered {
        let mut counts = if event.ce_particles.is_empty() { Vec::new() } else { tick.spare_counts.pop().unwrap_or_default() };
        counts.reserve(event.ce_particles.len());
        for entry in &event.ce_particles {
            let count = scaled(entry.count, [entry.scales_a, entry.scales_b], [COUNT, COUNT_DELTA], self.scales);
            counts.push(event_particle_count(roll(count, tick.random)));
        }
        if make_parts {
            for part in &event.parts {
                self.make_part(part, tick);
            }
        }
        Entered { event: pass.event, start: pass.start, counts, share: -1.0 }
    }

    /// `effect_generate_part` (0x4D6A90) for a particle system and for a decal,
    /// at every place of its location; one without a location makes nothing
    /// (0x4D6600).
    fn make_part(&self, part: &EffectPart, tick: &mut Tick<'_, '_>) {
        let system = if let EffectPartKind::CeSystem(system) = &part.kind { Some(system) } else { None };
        let decal = if let EffectPartKind::Decal(decal) = &part.kind { Some(decal) } else { None };
        if (system.is_none() && decal.is_none()) || (decal.is_some() && self.definition.tag.path.eq_ignore_ascii_case(NO_DECALS)) {
            return;
        }
        let by = [part.scales_a, part.scales_b];
        for standing in self.places.get(usize::from(part.location)).into_iter().flatten() {
            let frame = &standing.frame;
            let point = place_of(frame);
            if !part.conditions.runs(&run_at(self.creation_origin.unwrap_or(point), tick.cx.around)) {
                continue;
            }
            // Down is the world's.
            let forward = match part.place.face {
                PartFacing::Location => [frame[0], frame[1], frame[2]],
                PartFacing::Down => [0.0, 0.0, -1.0],
                PartFacing::Up => [0.0, 0.0, 1.0],
            };
            let speed = roll(scaled(part.velocity, by, [PartScales::VELOCITY, PartScales::VELOCITY_DELTA], self.scales), tick.random);
            let cone = times(part.cone_angle, by, PartScales::VELOCITY_CONE, self.scales);
            let direction = within_cone(forward, cone, tick.random);
            if let Some(system) = system {
                let [red, green, blue] = self.color;
                let start = SystemStart {
                    run: self.key,
                    stream: self.stream,
                    position: point,
                    velocity: std::array::from_fn(|axis| direction[axis] * speed + self.velocity[axis]),
                    color: [1.0, red, green, blue],
                    scale: times(1.0, by, PartScales::TYPE_SPECIFIC, self.scales),
                };
                // Not where its own point is active or not (0x4D6A90).
                tick.systems.start(system, start, tick.cx, tick.now, tick.random, tick.active_clusters);
            }
            if let Some(decal) = decal {
                // Not with the effect's own velocity.
                tick.decals.push(DecalRequest {
                    decal: decal.clone(),
                    origin: point,
                    direction: direction.map(|axis| axis * speed),
                    up: [frame[6], frame[7], frame[8]],
                    scale: tick.random.range(part.radius[0], part.radius[1]),
                    seed: tick.random.0,
                    bsp: tick.cx.around.cluster(point).map(|cluster| cluster.bsp),
                    time: tick.now,
                    owner: self.stream.object,
                    priority: part.priority,
                    object_ahead: None,
                });
            }
        }
    }

    /// `effect_generate_particles` (0x4D5620): what the event lets go between
    /// `entered.share` and `reached` of its duration.
    fn let_go(&self, event: &EffectEvent, entered: &Entered, reached: f32, tick: &mut Tick<'_, '_>) {
        // The creation's color on the stack (tag_test 0x5260C8): a hue of
        // exactly 1 leaves the previous particle's; undefined before the first,
        // black here.
        let mut held = [0.0; 3];
        for (entry, &count) in event.ce_particles.iter().zip(&entered.counts) {
            let let_go = |share: f32| (integral(entry.distribution, share) * count) as i32;
            let due = let_go(reached) - let_go(entered.share);
            for standing in self.places.get(usize::from(entry.location)).into_iter().flatten() {
                let origin = self.creation_origin.unwrap_or_else(|| place_of(&standing.frame));
                if due <= 0 || !entry.conditions.runs(&run_at(origin, tick.cx.around)) {
                    continue;
                }
                for _ in 0..due {
                    // A full pool refuses the rest, and what it refused does
                    // not come when room frees up.
                    if tick.pool.is_full() {
                        return;
                    }
                    if let Some(particle) = self.new_particle(entry, standing, &mut held, tick) {
                        tick.pool.add(particle);
                    }
                }
            }
        }
    }

    /// `particle_new` (0x5E4C30) as an effect asks for it. None where the point
    /// is outside the level (0x4B3700), or the particle has no sequence.
    fn new_particle(&self, entry: &CeParticlePart, standing: &Standing, held: &mut [f32; 3], tick: &mut Tick<'_, '_>) -> Option<CeParticle> {
        let definition = &entry.particle;
        let flags = &definition.flags;
        let by = [entry.scales_a, entry.scales_b];
        let random = &mut *tick.random;
        let frame = &standing.frame;

        // In the location's space.
        let away = roll(scaled(entry.distribution_radius, by, [DISTRIBUTION_RADIUS, DISTRIBUTION_RADIUS_DELTA], self.scales), random);
        let spread = random.direction3d();
        let place: [f32; 3] = std::array::from_fn(|axis| spread[axis] * away + entry.offset[axis]);
        let speed = roll(scaled(entry.velocity, by, [PartScales::VELOCITY, PartScales::VELOCITY_DELTA], self.scales), random);
        let direction = within_cone(entry.direction, times(entry.cone, by, PartScales::VELOCITY_CONE, self.scales), random);
        let velocity = direction.map(|axis| axis * speed);
        let point = transform_point(frame, place);
        let (place, direction, velocity) = if entry.stay_attached {
            let with = if self.velocity == [0.0; 3] { self.velocity } else { transform_vector(&affine_inverse(frame), self.velocity) };
            (place, direction, plus(velocity, with))
        } else {
            (point, transform_vector(frame, direction), plus(transform_vector(frame, velocity), self.velocity))
        };

        let radius = roll(scaled(entry.radius, by, [RADIUS, RADIUS_DELTA], self.scales), random);
        let spin = [PartScales::ANGULAR_VELOCITY, PartScales::ANGULAR_VELOCITY_DELTA];
        let angular_velocity = roll(scaled(entry.angular_velocity, by, spin, self.scales), random);
        let rotation = if entry.random_initial_angle { random.range(0.0, std::f32::consts::TAU) } else { 0.0 };
        let mix = if by.iter().any(|by| by.has(TINT)) { times(1.0, by, TINT, self.scales) } else { random.next() };
        let [[red, green, blue, alpha], high] = entry.tint;
        rgb_colors_interpolate_halo1(entry.tint_interpolation, [red, green, blue], [high[0], high[1], high[2]], mix, held);
        let mut color = *held;
        if entry.tint_from_object {
            color = std::array::from_fn(|channel| color[channel] * self.color[channel]);
        }

        let cluster = tick.cx.around.cluster(point);
        if !tick.active_clusters.admits(cluster) {
            return None;
        }
        // `light_particle` (tag_test 0x7F9BE0) finds the light under it, which
        // it takes unless it is self-illuminated, and the color of the surface.
        if !flags.self_illuminated || flags.tint_from_diffuse {
            let SurroundingLight { ambient, diffuse, .. } = tick.cx.around.light(point);
            for channel in 0..3 {
                if !flags.self_illuminated {
                    color[channel] *= ambient[channel];
                }
                if flags.tint_from_diffuse {
                    color[channel] *= diffuse[channel];
                }
            }
        }

        let lifespan = random.range(definition.lifespan[0], definition.lifespan[1]);
        let [slowest, fastest] = definition.animation_rate;
        let frame_span = if fastest == 0.0 { f32::MAX } else { 1.0 / random.range(slowest, fastest) };
        let mut state = 0;
        for (may, bit, flag) in [
            (flags.can_animate_backwards, 1, BACKWARDS),
            (flags.random_horizontal_mirror, 4, MIRROR_U),
            (flags.random_vertical_mirror, 8, MIRROR_V),
        ] {
            if may && random.bits() & bit != 0 {
                state |= flag;
            }
        }
        let pose = Pose { place, direction, rotation };
        let mut particle = CeParticle {
            definition: Arc::clone(definition),
            key: PartKey { run: self.key, slot: self.kind_of(entry) },
            stream: self.stream,
            depth: self.depth,
            ride: entry.stay_attached.then_some(standing.ride),
            frame: *frame,
            pose,
            before: pose,
            velocity,
            age: 0.0,
            lifespan: if lifespan <= 0.0 { 0.0001 } else { lifespan },
            frame_time: -1.0,
            frame_span,
            sequence: -1,
            sprite: -1,
            phase: 0,
            angular_velocity,
            radius,
            color: [color[0], color[1], color[2], (1.0 - mix) * alpha + high[3] * mix],
            flags: state,
            undrawn: 0,
            cluster,
        };
        if !next_sequence(&mut particle, definition, random) {
            return None;
        }
        let backwards = state & BACKWARDS != 0;
        let sprites = definition.sheet.count(particle.sequence) as i32;
        particle.sprite = match (flags.starts_on_random_frame, backwards) {
            (true, _) => (if backwards { 1 } else { -1 }) + (random.next() * sprites as f32) as i32,
            (false, true) => sprites,
            (false, false) => -1,
        };
        Some(particle)
    }

    /// Which of the effect's kinds of particle `entry` lets go: the first of
    /// its elements with the same tag. `render_particles` draws a kind at once.
    fn kind_of(&self, entry: &CeParticlePart) -> u32 {
        let mut kinds = self.definition.events.iter().flat_map(|event| &event.ce_particles);
        kinds.position(|kind| Arc::ptr_eq(&kind.particle, &entry.particle)).unwrap_or_default() as u32
    }

    /// Whether it still lets something go.
    fn goes_on(&self, now: f64) -> bool {
        self.shown && !self.deleted && self.ended.is_none() && !self.times.is_over(now - self.began)
    }
}

/// All Halo CE effects of a world as far as they show sprites, with the
/// particles they let go.
#[derive(Debug, Default)]
pub(crate) struct EffectParticles {
    /// Nearest to an eye first.
    runs: Vec<EffectRun>,
    /// Every started run that was looked at, those too that show nothing here.
    known: BTreeSet<RunId>,
    pool: ParticlePool,
    /// Where the last tick ended.
    last: Option<f64>,
    /// How far the last frame is into the next tick.
    share: f32,
    /// The frame [`CeParticle::undrawn`] was last counted for.
    counted: Option<f64>,
    /// Effects made by particles, in all.
    number: u32,
    /// Those made since they were last taken.
    made: Vec<MadeEffect>,
    /// Kept for their room from tick to tick.
    passes: Vec<RolledPass>,
    spare_counts: Vec<Vec<f32>>,
    eyes: Vec<Screen>,
}

impl EffectParticles {
    /// As if no step had been.
    pub fn clear(&mut self) {
        self.runs.clear();
        self.known.clear();
        self.pool.0.clear();
        self.made.clear();
        (self.last, self.counted) = (None, None);
    }

    pub fn count(&self) -> usize {
        self.pool.count()
    }

    /// What is attached to an object of `family` goes with it. Its effects end
    /// by themselves.
    pub fn leave(&mut self, family: &[ObjectIndex]) {
        self.pool.0.retain(|particle| !matches!(particle.ride, Some(Ride::Object(at)) if family.contains(&at.object)));
    }

    /// Looks at what runs now, before the ticks of a frame; the next one begins
    /// at `before`.
    pub fn follow(&mut self, cx: &WorldStep<'_>, before: f64) {
        let started = cx.started;
        self.known.retain(|id| started.get(*id).is_some());
        self.runs.retain_mut(|run| match run.source {
            Source::Started(id) => started.get(id).is_some_and(|effect| {
                run.refresh(effect, cx);
                true
            }),
            Source::Particle => {
                run.look_from(cx);
                true
            }
        });
        for effect in started.iter().filter(|effect| effect.definition.game == GameId::HaloCe) {
            if self.known.insert(effect.id) && makes_sprites(&effect.definition) {
                self.runs.push(EffectRun::new(effect, before, cx));
            }
        }
        // The game's pool holds only what is made near a player (0x4B3EA0): so
        // when there is too little room, it goes to what is near an eye.
        self.runs.sort_unstable_by(|a, b| a.distance.total_cmp(&b.distance).then(a.key.cmp(&b.key)));
        let time = cx.moment.time;
        self.pool.0.retain_mut(|particle| {
            let frame = match particle.ride {
                None | Some(Ride::Still) => Some(particle.frame),
                Some(Ride::Object(at)) => cx.states.row(at.object).shown.then(|| cx.states.marker(&at)),
                Some(Ride::Run(id, place)) => started
                    .get(id)
                    .filter(|effect| effect.ended.is_none_or(|ended| time < ended))
                    .map(|effect| started.frame(effect, &place, cx.states)),
            };
            particle.frame = frame.unwrap_or(particle.frame);
            frame.is_some()
        });
    }

    /// The tick of a level that ends at `now`: every effect's events, then
    /// every particle.
    pub fn tick(
        &mut self,
        cx: &WorldStep<'_>,
        now: f64,
        streams: &mut Streams,
        systems: &mut ParticleSystems,
        decals: &mut Vec<DecalRequest>,
        active_clusters: &ActiveClusters,
    ) {
        let resumed = self.last.replace(now).is_some_and(|last| now - last > 1.5 * TICK);
        let objects = cx.states.objects();
        let Self { runs, pool, number, made, passes, spare_counts, .. } = self;
        for run in runs.iter_mut() {
            let random = streams.of(run.stream, objects);
            run.tick(&mut Tick {
                cx,
                now,
                resumed,
                random,
                pool: &mut *pool,
                passes: &mut *passes,
                spare_counts: &mut *spare_counts,
                systems: &mut *systems,
                decals: &mut *decals,
                active_clusters,
            });
        }
        runs.retain(|run| run.source != Source::Particle || !(run.deleted || run.times.is_over(now - run.began)));
        let mut making = Making { cx, now, runs, made, number };
        pool.0.retain_mut(|particle| {
            if particle.undrawn > MOST_UNDRAWN_FRAMES {
                return false;
            }
            let (fate, collided) = update_particle(particle, streams.of(particle.stream, objects), cx.around, now, STEP);
            particle.cluster = cx.around.cluster(particle.in_world(particle.pose).place);
            // `particle_effect_new` for what it hit, then what it died of.
            if let (Some(scale), Some(effect)) = (collided, &particle.definition.collision_effect) {
                making.effect(effect, particle, scale);
            }
            if let (Fate::Died, Some(effect)) = (fate, &particle.definition.death_effect) {
                making.effect(effect, particle, 0.0);
            }
            fate == Fate::Alive
        });
    }

    /// After the ticks of a frame that stands `share` of the way into the next
    /// one: counts the frames in which no eye saw a particle. `drawn`: the
    /// clusters the views draw (0x673AF0), not those that are active.
    pub fn show(&mut self, cx: &WorldStep<'_>, share: f32, drawn: &ActiveClusters) {
        self.share = share;
        if self.counted.replace(cx.moment.time) == Some(cx.moment.time) {
            return;
        }
        self.eyes.clear();
        self.eyes.extend(cx.moment.eyes.iter().map(Screen::of));
        for particle in &mut self.pool.0 {
            let seen = drawn.admits(particle.cluster) && (self.eyes.is_empty() || self.eyes.iter().any(|eye| is_seen(particle, eye)));
            particle.undrawn = if seen { 0 } else { particle.undrawn.saturating_add(1) };
        }
    }

    /// The effects particles made since the last call.
    pub fn take_made(&mut self) -> Vec<MadeEffect> {
        std::mem::take(&mut self.made)
    }

    /// `run` shows nothing here: its sprites are made already.
    pub fn leave_out(&mut self, run: Option<RunId>) {
        self.known.extend(run);
    }

    pub fn moves(&self) -> bool {
        self.pool.count() > 0 || self.runs.iter().any(|run| run.goes_on(self.last.unwrap_or(run.began)))
    }

    pub fn sprites(&self, screen: &Screen, out: &mut Vec<CeSprite>) {
        self.pool.sprites(screen, self.share, out);
    }
}

/// What a tick's particles make effects in.
struct Making<'a, 'w> {
    cx: &'a WorldStep<'w>,
    now: f64,
    runs: &'a mut Vec<EffectRun>,
    made: &'a mut Vec<MadeEffect>,
    number: &'a mut u32,
}

impl Making<'_, '_> {
    /// `particle_effect_new`: `effect` where `particle` is, at a scale A of
    /// `scale` and a B of nothing, with the particle's velocity
    /// (`effect_new_unattached_from_markers`). It has two markers, one along
    /// the particle's way and `gravity` straight down; a location that names
    /// neither takes the first.
    fn effect(&mut self, effect: &TagReference, particle: &CeParticle, scale: f32) {
        let depth = particle.depth + 1;
        let full = || self.runs.iter().filter(|run| run.source == Source::Particle).count() >= MOST_MADE;
        if depth >= EffectRules::HALO1.deepest || full() {
            return;
        }
        let Some(definition) = self.cx.started.opened().find(|opened| opened.tag.path.eq_ignore_ascii_case(&effect.path)) else { return };
        let pose = particle.in_world(particle.pose);
        let facing = |direction: [f32; 3]| frame(vector_axes(direction), pose.place, 1.0);
        let along = facing(pose.direction);
        let standing = |frame: [f32; 12]| vec![Standing { frame, ride: Ride::Still }];
        let places = definition.locations.iter().map(|location| {
            standing(if location.marker.eq_ignore_ascii_case("gravity") { facing([0.0, 0.0, -1.0]) } else { along })
        });
        let cluster = particle.cluster;
        self.made.push(MadeEffect { definition: Arc::clone(definition), frame: along, cluster, at: self.now, impact: scale });
        let number = *self.number;
        *self.number = number.wrapping_add(1);
        let object = particle.stream.object.map_or(u32::MAX, |object| object.0);
        let mut run = EffectRun {
            source: Source::Particle,
            key: MADE | (number & (MADE - 1)),
            definition: Arc::clone(definition),
            stream: StreamKey { deterministic: definition.flags.must_be_deterministic, ..particle.stream },
            depth,
            times: EffectTimes::of(definition, Random::seeded(&[object, number]).0),
            began: self.now,
            ended: None,
            places: places.collect(),
            shown: true,
            location: PartLocation::found(cluster),
            attached: false,
            deleted: false,
            creation_origin: None,
            scales: [scale, 0.0],
            color: [1.0; 3],
            velocity: particle.world_velocity(),
            distance: 0.0,
            seen: Seen::Not,
            entered: Vec::new(),
        };
        run.look_from(self.cx);
        self.runs.push(run);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::animations::clip_poses::ObjectClips;
    use crate::effects::effects::definition::{EffectFlags, PartConditions};
    use crate::effects::effects::started::StartedEffects;
    use crate::effects::effects_halo1::events::Distribution;
    use crate::effects::effects_halo1::tests::definition;
    use crate::effects::particles::collision_heap::ParticleHeap;
    use crate::effects::surroundings::{GridSurroundings, SurfaceHit, SurfaceTest, WindUse};
    use crate::game::world_clock::WorldClock;
    use crate::objects::light_locations::{LightListing, LightSearch};
    use crate::objects::object_placement::LevelObjects;
    use crate::objects::object_states::{ObjectMoment, ObjectStates};
    use crate::render::rasterizer_performance_throttles::LevelThrottles;
    use crate::tag_files::test_kits::documents;
    use blam_tags::math::color_math::RgbInterpolation;
    use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;

    const HERE: ClusterReference = ClusterReference { bsp: 0, cluster: 0 };

    /// Open air, all of it in one cluster.
    #[derive(Debug)]
    struct OneCluster(GridSurroundings);

    impl Surroundings for OneCluster {
        fn first_hit(&self, from: [f32; 3], step: [f32; 3], test: &SurfaceTest) -> Option<SurfaceHit> {
            self.0.first_hit(from, step, test)
        }

        fn medium(&self, at: [f32; 3]) -> Medium {
            self.0.medium(at)
        }

        fn current(&self, at: [f32; 3]) -> [f32; 3] {
            self.0.current(at)
        }

        fn wind(&self, at: [f32; 3], time: f64, use_: WindUse) -> [f32; 3] {
            self.0.wind(at, time, use_)
        }

        fn cluster(&self, _: [f32; 3]) -> Option<ClusterReference> {
            Some(HERE)
        }

        fn light(&self, at: [f32; 3]) -> SurroundingLight {
            self.0.light(at)
        }

        fn sheltered(&self, at: [f32; 3], top: f32) -> bool {
            self.0.sheltered(at, top)
        }

        fn light_listing(&self, search: &LightSearch) -> Option<LightListing> {
            self.0.light_listing(search)
        }
    }

    /// An event of a second that lets 30 particles go, evenly.
    fn effect() -> Arc<EffectDefinition> {
        let part = CeParticlePart {
            index: 0,
            location: 0,
            conditions: PartConditions::default(),
            direction: [1.0, 0.0, 0.0],
            offset: [0.0; 3],
            particle: definition(),
            stay_attached: false,
            random_initial_angle: false,
            tint_from_object: false,
            tint_interpolation: RgbInterpolation::default(),
            distribution: Distribution::Constant,
            count: [30.0; 2],
            distribution_radius: [0.0; 2],
            velocity: [0.0; 2],
            cone: 0.0,
            angular_velocity: [0.0; 2],
            radius: [1.0; 2],
            tint: [[1.0; 4]; 2],
            scales_a: PartScales(0),
            scales_b: PartScales(0),
        };
        Arc::new(EffectDefinition {
            tag: TagReference { group: None, path: String::new() },
            game: GameId::HaloCe,
            flags: EffectFlags::default(),
            death_delay: [0.0; 2],
            loop_start: None,
            always_visible_distance: 0.0,
            size_scale: 1.0,
            locations: Vec::new(),
            events: vec![EffectEvent { delay: [0.0; 2], duration: [1.0; 2], skip_fraction: 0.0, parts: Vec::new(), ce_particles: vec![part] }],
        })
    }

    /// `effect_update` (0x4D4D30) asks for the cluster of the whole effect. Out
    /// of the active ones an attached effect pauses while its event goes on,
    /// and lets what it owes go at once when it wakes; any other is deleted and
    /// does not come back.
    #[test]
    fn an_effect_out_of_the_active_clusters_pauses_or_is_deleted() {
        let kit = documents(GameId::HaloCe, Vec::new());
        let objects = LevelObjects { game: GameId::HaloCe, ..LevelObjects::default() };
        let states = ObjectStates::new(Arc::new(objects), &ObjectClips::new(&kit.tags()));
        let (started, around) = (StartedEffects::default(), OneCluster(GridSurroundings { floor: -1.0e6 }));
        let (throttles, heap) = (LevelThrottles::default(), ParticleHeap::default());
        let moment = ObjectMoment { time: 0.0, dt: 0.0, step: WorldClock::new(30.0).advance_ticks(0), eyes: &[] };
        let cx = WorldStep { states: &states, started: &started, around: &around, moment, throttles: &throttles, heap: &heap };
        let definition = effect();
        // Asleep up to tick `wakes`: what there is after each of 20 ticks, and
        // whether it still goes on.
        let run = |attached: bool, wakes: usize| {
            let mut run = EffectRun {
                source: Source::Particle,
                key: MADE,
                definition: Arc::clone(&definition),
                stream: StreamKey { object: None, deterministic: false },
                depth: 0,
                times: EffectTimes::of(&definition, 1),
                began: 0.0,
                ended: None,
                places: vec![vec![Standing { frame: IDENTITY_TRANSFORM, ride: Ride::Still }]],
                shown: true,
                location: PartLocation::Cluster(HERE),
                attached,
                deleted: false,
                creation_origin: None,
                scales: [1.0; 2],
                color: [1.0; 3],
                velocity: [0.0; 3],
                distance: 0.0,
                seen: Seen::Not,
                entered: Vec::new(),
            };
            let (mut pool, mut random, mut systems) = (ParticlePool::default(), CeRandom(1), ParticleSystems::default());
            let (mut passes, mut spare_counts, mut decals) = (Vec::new(), Vec::new(), Vec::new());
            let mut active_clusters = ActiveClusters::default();
            let counts: Vec<usize> = (1..=20)
                .map(|number| {
                    active_clusters.set(if number < wakes { &[] } else { &[HERE] });
                    run.tick(&mut Tick {
                        cx: &cx,
                        now: number as f64 * TICK,
                        resumed: false,
                        random: &mut random,
                        pool: &mut pool,
                        passes: &mut passes,
                        spare_counts: &mut spare_counts,
                        systems: &mut systems,
                        decals: &mut decals,
                        active_clusters: &active_clusters,
                    });
                    pool.count()
                })
                .collect();
            (counts, run.goes_on(20.0 * TICK))
        };
        let (awake, goes_on) = run(false, 0);
        assert!(goes_on && awake[9] > 0 && awake[19] > awake[9], "control: {awake:?}");
        let (paused, goes_on) = run(true, 15);
        assert!(goes_on && paused[..14] == [0; 14]);
        assert_eq!(paused[14..], awake[14..], "all it owes at once");
        assert_eq!(run(false, 15), (vec![0; 20], false), "deleted");
    }
}
