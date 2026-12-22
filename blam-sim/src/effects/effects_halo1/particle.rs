//! One effect particle: its frames, its way through the world, and how it
//! ends.

use crate::effects::classic_effects::StreamKey;
use crate::effects::effect_world::PartKey;
use crate::effects::effects::placement::PlaceAt;
use crate::effects::effects::started::RunId;
use crate::effects::effects_halo1::read::CeParticleDefinition;
use crate::effects::surroundings::{Surroundings, WindUse};
use crate::math::random_math_halo1::CeRandom;
use crate::objects::object_markers::MarkerAt;
use crate::physics::point_physics::{Medium, PhysicsConstants, PointPhysicsDefinition, PointStep};
use crate::structures::structure_bsp_constants::ClusterReference;
use blam_tags::game::GameId;
use blam_tags::math::matrix_math::{transform_point, transform_vector};
use blam_tags::math::real_math::{dot, lerp, lerp_points, plus};
use std::sync::Arc;

/// `particle_datum` flags.
pub(crate) const BACKWARDS: u8 = 1;

pub(crate) const AT_REST: u8 = 2;

pub(crate) const MIRROR_U: u8 = 4;

pub(crate) const MIRROR_V: u8 = 8;

/// The space a particle moves in that stays attached to its marker.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Ride {
    Object(MarkerAt),
    /// A place of a run that hangs on no object but moves: a projectile's.
    Run(RunId, PlaceAt),
    /// A place that never moves.
    Still,
}

/// What a sprite is turned and placed by, as a tick left it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Pose {
    pub place: [f32; 3],
    pub direction: [f32; 3],
    pub rotation: f32,
}

impl Pose {
    /// `share` of the way from this tick's to `next`'s (0x673F6B to 0x673FEE).
    pub fn toward(&self, next: &Self, share: f32) -> Self {
        Self {
            place: lerp_points(self.place, next.place, share),
            direction: lerp_points(self.direction, next.direction, share),
            rotation: lerp(self.rotation, next.rotation, share),
        }
    }
}

/// `particle_datum`, what of it shows.
#[derive(Debug, Clone)]
pub(crate) struct CeParticle {
    pub definition: Arc<CeParticleDefinition>,
    /// Its draw: the run that let it go, and which of the effect's kinds of
    /// particle it is.
    pub key: PartKey,
    /// The random numbers of what let it go.
    pub stream: StreamKey,
    /// How many effects made each other up to it.
    pub depth: u8,
    /// Where it has one (`stay attached to marker`), its place, direction and
    /// velocity are in that space, and `frame` is where that is now; else they
    /// are the world's.
    pub ride: Option<Ride>,
    pub frame: [f32; 12],
    pub pose: Pose,
    /// As of the tick before.
    pub before: Pose,
    pub velocity: [f32; 3],
    pub age: f32,
    pub lifespan: f32,
    pub frame_time: f32,
    pub frame_span: f32,
    pub sequence: i32,
    pub sprite: i32,
    pub phase: u8,
    pub angular_velocity: f32,
    pub radius: f32,
    /// Red, green, blue, alpha.
    pub color: [f32; 4],
    pub flags: u8,
    /// Rendered frames since a view last showed it.
    pub undrawn: u32,
    pub cluster: Option<ClusterReference>,
}

impl CeParticle {
    /// `pose` of its own space in the world. A direction turns, it does not
    /// move.
    pub fn in_world(&self, pose: Pose) -> Pose {
        match self.ride {
            Some(_) => {
                Pose { place: transform_point(&self.frame, pose.place), direction: transform_vector(&self.frame, pose.direction), ..pose }
            }
            None => pose,
        }
    }

    /// Its velocity in the world.
    pub fn world_velocity(&self) -> [f32; 3] {
        if self.ride.is_some() { transform_vector(&self.frame, self.velocity) } else { self.velocity }
    }

    /// Its radius now.
    pub fn radius(&self) -> f32 {
        self.definition.radius_scale(self.age, self.lifespan) * self.radius
    }
}

/// How a particle's update ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Fate {
    Alive,
    /// `datum_delete`: gone, and nothing more.
    Deleted,
    /// `particle_die`: gone, making its death effect.
    Died,
}

/// `particle_next_sequence`: false where the particle dies.
pub(crate) fn next_sequence(particle: &mut CeParticle, definition: &CeParticleDefinition, random: &mut CeRandom) -> bool {
    let [initial, looping, last] = definition.sequence_counts;
    let mut pick = |offset: i32, count: i32| definition.first_sequence + offset + (random.next() * count as f32) as i32;
    particle.sequence = -1;
    if particle.phase == 0 {
        if initial > 0 {
            particle.sequence = pick(0, initial);
        }
        particle.phase += 1;
    }
    if particle.sequence == -1 && particle.phase == 1 {
        particle.phase = 2;
    }
    if particle.phase == 2 {
        if particle.age >= particle.lifespan || looping <= 0 {
            particle.phase += 1;
        } else {
            particle.sequence = pick(initial, looping);
        }
    }
    if particle.sequence == -1 && particle.phase == 3 {
        if last > 0 {
            particle.sequence = pick(initial + looping, last);
        }
        particle.phase += 1;
    }
    let sequences = &definition.sheet.sequences;
    if particle.sequence == -1 || sequences.is_empty() {
        return false;
    }
    particle.sequence = particle.sequence.clamp(0, sequences.len() as i32 - 1);
    true
}

/// `particle_next_frame`: false where the particle dies.
fn next_frame(particle: &mut CeParticle, definition: &CeParticleDefinition, random: &mut CeRandom) -> bool {
    particle.frame_time = 0.0;
    if particle.flags & BACKWARDS != 0 {
        if particle.sprite <= 0 {
            if !next_sequence(particle, definition, random) {
                return false;
            }
            particle.sprite = definition.sheet.count(particle.sequence) as i32 - 1;
        } else {
            particle.sprite -= 1;
        }
        true
    } else {
        let next = particle.sprite + 1;
        if next >= definition.sheet.count(particle.sequence) as i32 {
            let alive = next_sequence(particle, definition, random);
            particle.sprite = 0;
            alive
        } else {
            particle.sprite = next;
            true
        }
    }
}

/// `particle_update_frame_time`: false where the particle dies.
fn animate(particle: &mut CeParticle, definition: &CeParticleDefinition, random: &mut CeRandom, dt: f32) -> bool {
    if definition.flags.animation_stops_at_rest && particle.flags & AT_REST != 0 {
        return true;
    }
    if definition.flags.animate_once_per_frame {
        return next_frame(particle, definition, random);
    }
    if particle.frame_time == -1.0 {
        let alive = next_frame(particle, definition, random);
        particle.frame_time = 0.0;
        if !alive {
            return false;
        }
    }
    let mut left = dt;
    loop {
        let span = particle.frame_span - particle.frame_time;
        if span > left {
            particle.frame_time += left;
            return true;
        }
        if !next_frame(particle, definition, random) {
            return false;
        }
        left -= span;
        if left <= 0.0 {
            return true;
        }
    }
}

/// `particles_update` for one particle over the tick that ends at `now`
/// (0x5E5910): how it ends, and the scale of any collision effect its hitting
/// structure makes.
pub(crate) fn update_particle(particle: &mut CeParticle, random: &mut CeRandom, around: &dyn Surroundings, now: f64, dt: f32) -> (Fate, Option<f32>) {
    let definition = Arc::clone(&particle.definition);
    let definition = &*definition;
    particle.before = particle.pose;
    let first = particle.age == 0.0;
    particle.age += dt;
    if particle.age >= particle.lifespan && !first && definition.sequence_counts[2] == 0 {
        return (Fate::Died, None);
    }
    if !animate(particle, definition, random, dt) {
        return (Fate::Died, None);
    }
    // `particle_update_physics`.
    if particle.flags & AT_REST != 0 {
        return (Fate::Alive, None);
    }
    let radius = particle.radius();
    let mut resting = false;
    let mut collided = None;
    match (particle.ride.is_some(), definition.physics.as_deref()) {
        (true, physics) => {
            // On its marker nothing falls, drifts or hits; its own drag alone
            // slows it.
            let keep = physics.map_or(1.0, |physics| {
                let drag = physics.air_friction * radius * radius;
                let mass = physics.mass(radius);
                if mass != 0.0 {
                    (1.0 - drag / mass * dt).clamp(0.0, 1.0)
                } else if drag == 0.0 {
                    1.0
                } else {
                    0.0
                }
            });
            particle.velocity = particle.velocity.map(|axis| axis * keep);
            drift(particle, dt);
        }
        (false, Some(physics)) => {
            let (medium, step) = step_point(physics, &mut particle.pose.place, &mut particle.velocity, radius, around, now, dt);
            // At rest only on a surface facing up, water's too.
            resting = step.rested;
            if step.died {
                // `particle_update_physics`: what it hit sets off its
                // collision effect, as hard as it is going past half a unit.
                // Water's surface does not (0x5E5910).
                let speed = dot(particle.velocity, particle.velocity).sqrt();
                collided = Some((speed - 0.5).clamp(0.0, 1.0));
                if definition.flags.dies_on_structure {
                    let fate = if definition.collision_effect.is_none() { Fate::Died } else { Fate::Deleted };
                    return (fate, collided);
                }
                particle.frame_span += definition.contact_deterioration;
            }
            let dies = match medium {
                Medium::Air => definition.flags.dies_in_air,
                Medium::Water => definition.flags.dies_in_water,
            };
            if dies {
                return (Fate::Died, collided);
            }
        }
        (false, None) => drift(particle, dt),
    }
    let speed = dot(particle.velocity, particle.velocity);
    if speed >= 0.0625 {
        particle.pose.direction = particle.velocity;
    } else if resting {
        if definition.flags.dies_at_rest {
            return (Fate::Died, collided);
        }
        particle.flags |= AT_REST;
    }
    particle.pose.rotation += particle.angular_velocity * dt;
    (Fate::Alive, collided)
}

/// `point_physics_update` for a point of the world on its own, and what it was
/// in as the step began: that is asked once, for its drag and for what kills
/// it. The air pulls it along with the wind (0x5A59D0, 0x5E65B0, 0x5E66E0),
/// water with its flow (0x5A5C3B to 0x5A5C78).
pub(crate) fn step_point(
    physics: &PointPhysicsDefinition,
    place: &mut [f32; 3],
    velocity: &mut [f32; 3],
    radius: f32,
    around: &dyn Surroundings,
    now: f64,
    dt: f32,
) -> (Medium, PointStep) {
    let medium = around.medium(*place);
    let wind = around.wind(*place, now, WindUse { simple: physics.simple_wind, damped: physics.damped_wind });
    let current = plus(around.current(*place), wind);
    let constants = PhysicsConstants::of(GameId::HaloCe);
    (medium, physics.update(place, velocity, radius, medium, current, around, constants, dt))
}

/// On at its velocity, past everything.
fn drift(particle: &mut CeParticle, dt: f32) {
    for axis in 0..3 {
        particle.pose.place[axis] += particle.velocity[axis] * dt;
    }
}
