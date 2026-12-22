//! Movement controllers, read and run: physics, the collider, swarms, wind and
//! turbulence.

use std::sync::Arc;

use blam_tags::TagStruct;
use blam_tags::bitmap::BitmapHeader;
use blam_tags::math::real_math::{basis_apply, clamped_unit, dot, length, minus, plus, plus_scaled, scaled};

use crate::bitmaps::bitmap_images::TexelReader;
use crate::effects::particles::collision_heap::ParticleHeap;
use crate::effects::particles::property::{ParticleProperty, ParticleState};
use crate::effects::particles::rules::{ParticleRules, any_flag, movement_parameter, movement_parameter_or};
use crate::effects::particles::seeds::{SeedRule, allocate_seeds};
use crate::effects::particles::sim::Particle;
use crate::effects::surroundings::{SurfaceTest, Surroundings, WindUse};
use crate::objects::object_placement::ObjectKinds;
use crate::scenario::wind_halo2::periodic_noise;
use crate::tag_files::Tags;

/// The movements of an emitter, each one there while the emitter's own flags
/// name it. `particle_physics` and the `particle movement` of an emitter hold
/// the same fields, so this is one reader for all games
/// (`postprocess_internal`: Halo 2 0x6C7300, Halo 3 0x1405C2950, ODST
/// 0x140648C70, Reach 0x140641FF0, Halo 4 0x1406DB5F0, Halo 2 Anniversary
/// 0x1406D9CE0: a controller without its flag is removed, a parameter that is
/// missing is filled in).
#[derive(Debug, Clone, Default)]
pub struct ParticleMovements {
    pub physics: Option<ParticlePhysics>,
    pub flock: Option<ParticleFlock>,
    pub wind: Option<ParticleWind>,
    pub collider: Option<ParticleCollider>,
    pub turbulence: Option<ParticleTurbulence>,
}

impl ParticleMovements {
    /// `movement` holds the flags: an emitter's `particle movement`, or Halo 2's
    /// `particle_physics`. No random input has its seeds yet.
    pub(crate) fn read(tags: &Tags, movement: TagStruct<'_>, rules: &ParticleRules) -> Self {
        Self {
            physics: ParticlePhysics::read(tags, movement),
            flock: ParticleFlock::read(tags, movement, rules),
            wind: ParticleWind::read(tags, movement, rules),
            collider: ParticleCollider::read(tags, movement, rules),
            turbulence: rules.postprocess_seeds.then(|| ParticleTurbulence::read(tags, movement)).flatten(),
        }
    }

    /// Halo 3's and ODST's order of seeds, after the emitter's own properties.
    pub(crate) fn in_block_order(&mut self) -> Vec<&mut ParticleProperty> {
        let mut properties = Vec::new();
        properties.extend(self.physics.iter_mut().flat_map(ParticlePhysics::properties));
        properties.extend(self.flock.iter_mut().flat_map(ParticleFlock::properties));
        properties.extend(self.collider.iter_mut().flat_map(ParticleCollider::properties));
        properties
    }

    /// Halo 2's order: physics, collider, swarm, wind.
    pub(crate) fn in_halo2_order(&mut self) -> Vec<&mut ParticleProperty> {
        let mut properties = Vec::new();
        properties.extend(self.physics.iter_mut().flat_map(ParticlePhysics::properties));
        properties.extend(self.collider.iter_mut().flat_map(ParticleCollider::properties));
        properties.extend(self.flock.iter_mut().flat_map(ParticleFlock::properties));
        properties.extend(self.wind.iter_mut().flat_map(ParticleWind::properties));
        properties
    }

    /// `c_particle_controller::fully_index_parameters_and_postprocess` (tool
    /// 0x140DD92D0), Reach on: every controller takes seeds with a mask of its
    /// own, before the emitter. The states they take together.
    pub(crate) fn allocate_apart(&mut self) -> u32 {
        let of = |properties: Option<Vec<&mut ParticleProperty>>| {
            properties.map_or(0, |mut properties| allocate_seeds(&mut properties, SeedRule::HighestFreeEach, 0))
        };
        of(self.physics.as_mut().map(ParticlePhysics::properties))
            | of(self.flock.as_mut().map(ParticleFlock::properties))
            | of(self.collider.as_mut().map(ParticleCollider::properties))
            | of(self.turbulence.as_mut().map(ParticleTurbulence::properties))
            | of(self.wind.as_mut().map(ParticleWind::properties))
    }
}

/// Where an emitter's particles are and what they meet there. Those of a system
/// in world coordinates are in the world, those of a local one in the space of
/// their location.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ParticleSpace<'a> {
    pub around: &'a dyn Surroundings,
    /// The location's place and unit axes in the world; `None`: the world.
    pub location: Option<([f32; 3], [[f32; 3]; 3])>,
    /// Seconds on the world's clock.
    pub time: f64,
    /// `global_gravity_get`, world units a second squared.
    pub gravity: f32,
}

/// What a step meets, in the particles' space.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Contact {
    point: [f32; 3],
    normal: [f32; 3],
    /// Whether it holds a particle up ([`AT_REST_NORMAL_Z`], in the world).
    stands: bool,
    media: bool,
}

impl ParticleSpace<'_> {
    pub fn point_to_world(&self, at: [f32; 3]) -> [f32; 3] {
        self.location.map_or(at, |(place, axes)| plus(place, basis_apply(&axes, at)))
    }

    fn vector_to_world(&self, vector: [f32; 3]) -> [f32; 3] {
        self.location.map_or(vector, |(_, axes)| basis_apply(&axes, vector))
    }

    fn vector_from_world(&self, vector: [f32; 3]) -> [f32; 3] {
        self.location.map_or(vector, |(_, axes)| axes.map(|axis| dot(axis, vector)))
    }

    fn point_from_world(&self, at: [f32; 3]) -> [f32; 3] {
        self.location.map_or(at, |(place, _)| self.vector_from_world(minus(at, place)))
    }

    /// Where gravity pulls: down the particles' own z, which in a local system
    /// is its location's (`update_particles_physics` takes it off the
    /// velocity's z wherever that stands).
    pub fn down(&self) -> [f32; 3] {
        [0.0, 0.0, -1.0]
    }

    /// Whether its particles stand in the world.
    pub fn is_world(&self) -> bool {
        self.location.is_none()
    }

    fn contact(&self, from: [f32; 3], step: [f32; 3], test: &SurfaceTest) -> Option<Contact> {
        let hit = self.around.first_hit(self.point_to_world(from), self.vector_to_world(step), test)?;
        Some(Contact {
            point: self.point_from_world(hit.point),
            normal: self.vector_from_world(hit.normal),
            stands: hit.normal[2] > AT_REST_NORMAL_Z,
            media: hit.media,
        })
    }

    fn wind(&self, at: [f32; 3]) -> [f32; 3] {
        self.vector_from_world(self.around.wind(self.point_to_world(at), self.time, WindUse::default()))
    }
}

/// `update_particles_collider`'s at-rest test: a surface whose normal's world
/// `z` passes this holds a particle up (halo3.dll 0x180270AF8, the
/// `dword_180846E00` compare).
const AT_REST_NORMAL_Z: f32 = 0.8;

/// `update_particles_collider`'s `push_out_distance`.
const PUSH_OUT: f32 = 0.005;

/// A particle's hit on something, for what its collisions start.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ParticleHit {
    pub particle: u64,
    pub place: [f32; 3],
    /// Where it goes on to.
    pub velocity: [f32; 3],
}

/// What kills a particle that hits: the look's `dies on structure collision`
/// and `dies in media`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct DiesOn {
    pub structure: bool,
    pub media: bool,
}

/// A swarm's `update_particles_flocking` parameters: separation, cohesion and
/// alignment (0 to 4), the avoidance (5), then the speed and acceleration
/// limits (6 to 8).
#[derive(Debug, Clone)]
pub struct ParticleFlock {
    separation_distance: ParticleProperty,
    separation_weight: ParticleProperty,
    cohesion_distance: ParticleProperty,
    cohesion_weight: ParticleProperty,
    alignment_weight: ParticleProperty,
    minimum_velocity: ParticleProperty,
    maximum_velocity: ParticleProperty,
    maximum_acceleration: ParticleProperty,
    /// How far ahead along its velocity a particle looks for the world.
    avoidance: Option<ParticleProperty>,
    /// Halo 3 passes stored coordinates straight to `collision_test_vector`.
    avoidance_stored_coordinates: bool,
    /// Halo 4: the avoidance's Havok ray layer (27, `physical_projectile`);
    /// none for Halo 2's structure cast.
    avoidance_layer: Option<u8>,
}

impl ParticleFlock {
    /// A `swarm` movement. Halo 2 (`sub_53E900`, halo2_tag_test, the third case
    /// of `sub_53DE50`) reads parameters 0..4 and 6..8 as Halo 3's does, and
    /// casts its avoidance from the particle along its unit velocity times
    /// parameter 5. Halo 3 (Sapien 0x1405C410B) tests front-facing structure
    /// and instances (0x809). Halo 4 (0x1406DDF80) casts on Havok layer 27
    /// unless the movement's `disable swarm collision` (0x800) is set.
    fn read(tags: &Tags, movement: TagStruct<'_>, rules: &ParticleRules) -> Option<Self> {
        if !any_flag(movement, "flags", &["swarm"]) {
            return None;
        }
        let by_id = |id: i64| movement_parameter(tags, movement, "swarm", id);
        let avoidance_layer = rules.swarm_avoidance_layer.filter(|_| !any_flag(movement, "flags", &["disable swarm collision"]));
        let avoids = rules.halo2_layout || rules.swarm_avoidance_structure || avoidance_layer.is_some();
        Some(Self {
            separation_distance: by_id(0)?,
            separation_weight: by_id(1)?,
            cohesion_distance: by_id(2)?,
            cohesion_weight: by_id(3)?,
            alignment_weight: by_id(4)?,
            minimum_velocity: by_id(6)?,
            maximum_velocity: by_id(7)?,
            maximum_acceleration: by_id(8)?,
            avoidance: if avoids { Some(by_id(5)?) } else { None },
            avoidance_stored_coordinates: rules.swarm_avoidance_structure,
            avoidance_layer,
        })
    }

    /// In the order they take their seeds: by id, but Halo 2's avoidance last.
    fn properties(&mut self) -> Vec<&mut ParticleProperty> {
        let mut properties = vec![
            &mut self.separation_distance,
            &mut self.separation_weight,
            &mut self.cohesion_distance,
            &mut self.cohesion_weight,
            &mut self.alignment_weight,
        ];
        let limits = [&mut self.minimum_velocity, &mut self.maximum_velocity, &mut self.maximum_acceleration];
        if self.avoidance_layer.is_some() || self.avoidance_stored_coordinates {
            properties.extend(self.avoidance.as_mut());
            properties.extend(limits);
        } else {
            properties.extend(limits);
            properties.extend(self.avoidance.as_mut());
        }
        properties
    }

    fn avoidance_normal(&self, particle: &Particle, state: &ParticleState, space: &ParticleSpace<'_>) -> Option<[f32; 3]> {
        let distance = self.avoidance.as_ref()?.scalar(state);
        if self.avoidance_stored_coordinates {
            // `sub_14005EFA0` leaves a short velocity unchanged. Even zero or
            // negative avoidance distance is passed to the collision query.
            let speed = length(particle.velocity);
            let along = if speed >= 0.0001 { scaled(particle.velocity, speed.recip()) } else { particle.velocity };
            return space.around.halo3_swarm_normal(particle.position, scaled(along, distance));
        }
        if !space.is_world() {
            return None;
        }
        let test = SurfaceTest {
            structure: true,
            media: false,
            objects: ObjectKinds::NONE,
            layer: self.avoidance_layer,
            ignore: None,
            two_sided: false,
        };
        let ahead = scaled(clamped_unit(particle.velocity), distance);
        space.contact(particle.position, ahead, &test).map(|contact| contact.normal)
    }

    /// `update_particles_flocking`, over the processor's particles: those moved
    /// to the card are off its list. A particle keeps from its nearest, turns
    /// with it, and draws to `home`, the emitter's own place; the change is
    /// clamped to the most acceleration, eased a quarter, the speed clamped.
    pub(crate) fn update(&self, particles: &mut [Particle], base: ParticleState, home: [f32; 3], dt: f32, space: &ParticleSpace<'_>) {
        let places: Vec<Option<([f32; 3], [f32; 3])>> =
            particles.iter().map(|particle| (!particle.on_card).then_some((particle.position, particle.velocity))).collect();
        for (at, particle) in particles.iter_mut().enumerate().filter(|(_, particle)| !particle.on_card) {
            let state = particle.state(base);
            // The first of the nearest, each distance worked out once.
            let nearest = places
                .iter()
                .enumerate()
                .filter(|(index, _)| *index != at)
                .filter_map(|(_, other)| other.as_ref())
                .map(|other| {
                    let apart = minus(other.0, particle.position);
                    (dot(apart, apart), other)
                })
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .map(|(_, other)| other);
            let (low, high) = (self.minimum_velocity.scalar(&state), self.maximum_velocity.scalar(&state));
            let most = self.maximum_acceleration.scalar(&state);
            let mut force = [0.0; 3];
            if let Some((place, velocity)) = nearest {
                let weight = self.separation_weight.scalar(&state);
                let distance = self.separation_distance.scalar(&state);
                if weight != 0.0 {
                    let toward = minus(*place, particle.position);
                    let ratio = length(toward) / distance.max(0.1);
                    let scale = if ratio < 1.0 { -ratio * weight } else { weight };
                    force = plus_scaled(force, clamped_unit(toward), scale);
                }
                let (mine, theirs) = (clamped_unit(particle.velocity), clamped_unit(*velocity));
                force = plus_scaled(force, minus(theirs, mine), self.alignment_weight.scalar(&state));
            }
            let cohesion = self.cohesion_weight.scalar(&state);
            let reach = self.cohesion_distance.scalar(&state);
            if reach > 0.0 {
                let toward = minus(home, particle.position);
                let weight = cohesion * length(toward) / reach;
                force = plus_scaled(force, clamped_unit(toward), weight);
            }
            if let Some(normal) = self.avoidance_normal(particle, &state, space) {
                force = plus(force, normal);
            }
            let mut change = scaled(force, dt);
            if length(change) > most {
                change = scaled(clamped_unit(change), most);
            }
            let eased: [f32; 3] = std::array::from_fn(|axis| {
                (particle.velocity[axis] + change[axis]) * 0.25 + particle.velocity[axis] * 0.75
            });
            let speed = length(eased);
            particle.velocity = if speed > high {
                scaled(clamped_unit(eased), high)
            } else if speed < low {
                scaled(clamped_unit(eased), low)
            } else {
                eased
            };
        }
    }
}

/// `update_particles_collider`'s parameters and what it collides with.
#[derive(Debug, Clone)]
pub struct ParticleCollider {
    friction: ParticleProperty,
    elasticity: ParticleProperty,
    /// `collide with structure`, `collide with media` (water), and the placed
    /// objects its flags name, one type a flag: `collide with scenery` the
    /// scenery alone, machines and crates have bits of their own that a particle
    /// never sets (Halo 2 `sub_53DF20`, Halo 3 `update_particles_collider`,
    /// Reach, the 360's 0x82EDE488 to 0x82EDE4F0).
    structure: bool,
    media: bool,
    objects: ObjectKinds,
    cast: ColliderCast,
}

/// How a collider looks for what it meets.
#[derive(Debug, Clone)]
enum ColliderCast {
    /// Halo 2 (`sub_53DF20`, halo2_tag_test): from a step behind the particle
    /// along twelve steps, a hit counting within the first sixth, so the
    /// segment one step behind to one step ahead.
    FromBehind,
    /// Halo 3 and ODST: from the particle along its step.
    Step,
    /// Reach on: only the particles the level's heap picked, five frames ahead.
    Budgeted(ReachColliderTerms),
}

/// What Reach's collider reads past friction and elasticity: its nine
/// parameters as constants (`update_particles_collider` evaluates those
/// constant per instance, the rest read 0) for `get_particle_priority`.
#[derive(Debug, Clone)]
struct ReachColliderTerms {
    params: [f32; 9],
    /// Parameters 2 to 8, which take seeds with the first two.
    rest: Vec<ParticleProperty>,
}

/// `c_particle_movement_definition::get_default_value`'s collider table (the
/// 360's 0x852716C8), which `fully_index_parameters_and_postprocess`
/// (0x82EE1570) fills a missing parameter from: friction 0, elasticity 1,
/// priority 1, off-view factor 0, 0.7, near 2, far 10, 0, 2.
const REACH_COLLIDER_DEFAULTS: [f32; 9] = [0.0, 1.0, 1.0, 0.0, 0.7, 2.0, 10.0, 0.0, 2.0];

/// `collide_particle`'s look-ahead in frames: the cast runs five frames of the
/// particle's velocity and gravity, and a hit within the first fifth (this
/// frame) is met.
const REACH_LOOK_AHEAD: f32 = 5.0;

/// The updates a Halo 2 particle whose cast met nothing skips (`sub_53DF20`:
/// `0xA000`, a count of 5 in flag bits 13-15).
const HALO2_COLLISION_REST: u8 = 5;

impl ParticleCollider {
    /// A `collider` movement, while the flags name anything to collide with
    /// (any object flag too): friction is parameter 0 and elasticity 1. A
    /// missing parameter is 1 up to ODST (Halo 2's `sub_6A1360`), and Reach's
    /// [`REACH_COLLIDER_DEFAULTS`] from there on.
    fn read(tags: &Tags, movement: TagStruct<'_>, rules: &ParticleRules) -> Option<Self> {
        let flagged = |options: &[&str]| any_flag(movement, "flags", options);
        let structure = flagged(&["collide with structure"]);
        // Reach on calls it water.
        let media = flagged(if rules.collision_budget { &["collide with water"] } else { &["collide with media"] });
        let objects = [
            ("collide with scenery", ObjectKinds::SCENERY),
            ("collide with vehicles", ObjectKinds::VEHICLES),
            ("collide with bipeds", ObjectKinds::BIPEDS),
        ]
        .into_iter()
        .filter(|(option, _)| flagged(&[*option]))
        .fold(ObjectKinds::NONE, |kinds, (_, kind)| kinds.union(kind));
        if !structure && !media && objects == ObjectKinds::NONE {
            return None;
        }
        if !rules.collision_budget {
            return Some(Self {
                friction: movement_parameter(tags, movement, "collider", 0)?,
                elasticity: movement_parameter(tags, movement, "collider", 1)?,
                structure,
                media,
                objects,
                cast: if rules.halo2_layout { ColliderCast::FromBehind } else { ColliderCast::Step },
            });
        }
        let mut properties = Vec::with_capacity(REACH_COLLIDER_DEFAULTS.len());
        for (id, default) in (0i64..).zip(REACH_COLLIDER_DEFAULTS) {
            properties.push(movement_parameter_or(tags, movement, "collider", id, default)?);
        }
        // Constant per instance: no state the property reads.
        let mut params: [f32; 9] = std::array::from_fn(|id| {
            let property = &properties[id];
            if property.used_states() == 0 { property.scalar(&ParticleState::default()) } else { 0.0 }
        });
        // `fully_index_parameters_and_postprocess` forces 5 and 6 to constants 0
        // and 10, the far kept past the near. A property authored as a forced
        // constant would keep its value; the kit's tags force none.
        params[5] = 0.0;
        params[6] = 10.0;
        let mut properties = properties.into_iter();
        Some(Self {
            friction: properties.next()?,
            elasticity: properties.next()?,
            structure,
            media,
            objects,
            cast: ColliderCast::Budgeted(ReachColliderTerms { params, rest: properties.collect() }),
        })
    }

    fn properties(&mut self) -> Vec<&mut ParticleProperty> {
        let mut properties = vec![&mut self.friction, &mut self.elasticity];
        if let ColliderCast::Budgeted(terms) = &mut self.cast {
            properties.extend(&mut terms.rest);
        }
        properties
    }

    fn test(&self) -> SurfaceTest {
        SurfaceTest { structure: self.structure, media: self.media, objects: self.objects, layer: None, ignore: None, two_sided: false }
    }

    /// `c_particle_controller::update_particles_collider` (halo3.dll
    /// 0x180270AF8). `field` tells the emitter's particles from all others in
    /// `heap`.
    #[allow(clippy::too_many_arguments, reason = "one step of one emitter")]
    pub(crate) fn update(
        &self,
        particles: &mut [Particle],
        base: ParticleState,
        dies: DiesOn,
        dt: f32,
        space: &ParticleSpace<'_>,
        (heap, field): (&ParticleHeap, u64),
        hits: &mut Vec<ParticleHit>,
    ) {
        let test = self.test();
        for particle in particles.iter_mut().filter(|particle| !particle.resting) {
            match &self.cast {
                ColliderCast::FromBehind => self.cast_from_behind(particle, base, dies, dt, space, &test, hits),
                ColliderCast::Step => match space.contact(particle.position, scaled(particle.velocity, dt), &test) {
                    Some(contact) => self.meet(particle, base, contact, dies, hits),
                    None => particle.colliding = false,
                },
                ColliderCast::Budgeted(terms) => {
                    let key = (field, particle.id);
                    if heap.picked(key) {
                        self.cast_ahead(particle, base, dies, dt, space, &test, hits);
                    }
                    if particle.collision_wait > 0.0 {
                        particle.collision_wait = (particle.collision_wait - dt).max(0.0);
                    } else if particle.collision_wait < 0.0 {
                        particle.collision_wait = (particle.collision_wait + dt).min(0.0);
                    }
                    heap.score(key, space.point_to_world(particle.position), particle.collision_wait, &terms.params, dt);
                }
            }
        }
    }

    /// Halo 2 (`sub_53DF20`): a particle counting down (flag bits 13-15) skips
    /// this update. A hit within the first sixth is met, one farther keeps the
    /// particle tested every update, none rests it five and ends its contact.
    #[allow(clippy::too_many_arguments, reason = "one step of one particle")]
    fn cast_from_behind(
        &self,
        particle: &mut Particle,
        base: ParticleState,
        dies: DiesOn,
        dt: f32,
        space: &ParticleSpace<'_>,
        test: &SurfaceTest,
        hits: &mut Vec<ParticleHit>,
    ) {
        if particle.collision_countdown > 0 {
            particle.collision_countdown -= 1;
            return;
        }
        let step = scaled(particle.velocity, dt);
        let from = minus(particle.position, step);
        let along = scaled(step, 12.0);
        match space.contact(from, along, test) {
            None => {
                particle.collision_countdown = HALO2_COLLISION_REST;
                particle.colliding = false;
            }
            Some(contact) if fraction_along(from, along, contact.point) >= 1.0 / 6.0 => {}
            Some(contact) => self.meet(particle, base, contact, dies, hits),
        }
    }

    /// Reach's `collide_particle` (the 360's 0x82EDE3B8): a cast of five frames
    /// of the particle's velocity, gravity's drop over them taken off along the
    /// world's down (`0.5 g L (L - dt)`). A hit past the first fifth only sets
    /// its time to hit, one within it is met, and none sets the time to -L.
    #[allow(clippy::too_many_arguments, reason = "one step of one particle")]
    fn cast_ahead(
        &self,
        particle: &mut Particle,
        base: ParticleState,
        dies: DiesOn,
        dt: f32,
        space: &ParticleSpace<'_>,
        test: &SurfaceTest,
        hits: &mut Vec<ParticleHit>,
    ) {
        let span = dt * REACH_LOOK_AHEAD;
        let drop = 0.5 * space.gravity * span * (span - dt);
        let along = plus_scaled(scaled(particle.velocity, span), space.down(), drop);
        match space.contact(particle.position, along, test) {
            Some(contact) => {
                let share = fraction_along(particle.position, along, contact.point);
                if share >= 1.0 / REACH_LOOK_AHEAD {
                    particle.collision_wait = share * span;
                } else {
                    self.meet(particle, base, contact, dies, hits);
                    particle.collision_wait = 0.0;
                }
            }
            None => {
                particle.collision_wait = -span;
                particle.colliding = false;
            }
        }
    }

    /// A hit (halo3.dll 0x180270AF8): the velocity split about the surface's
    /// normal (`sub_1800A0798`), the part along it kept by `1 - friction` and
    /// the part into it turned back by `elasticity`; the particle set at the hit
    /// point, pushed out along the normal by [`PUSH_OUT`].
    fn meet(&self, particle: &mut Particle, base: ParticleState, contact: Contact, dies: DiesOn, hits: &mut Vec<ParticleHit>) {
        let state = particle.state(base);
        let (elasticity, friction) = (self.elasticity.scalar(&state), self.friction.scalar(&state));
        let keep = 1.0 - friction;
        let into = dot(particle.velocity, contact.normal);
        particle.position = plus_scaled(contact.point, contact.normal, PUSH_OUT);
        particle.velocity = std::array::from_fn(|axis| {
            let across = particle.velocity[axis] - contact.normal[axis] * into;
            keep * across - elasticity * contact.normal[axis] * into
        });
        particle.rotation_rate *= keep;
        // The game's at-rest bit, 0x10.
        particle.landed = contact.stands;
        if !particle.colliding {
            hits.push(ParticleHit { particle: particle.id, place: particle.position, velocity: particle.velocity });
            particle.colliding = true;
        }
        let ends = if contact.media { dies.media } else { dies.structure };
        if ends {
            particle.age = 1.0;
        }
    }
}

/// How far along `along` from `from` the point `at` lies, as a fraction.
fn fraction_along(from: [f32; 3], along: [f32; 3], at: [f32; 3]) -> f32 {
    let length = dot(along, along);
    if length <= 0.0 {
        return 0.0;
    }
    dot(minus(at, from), along) / length
}

/// A `wind` movement (Halo 2 `sub_53FF00`, halo2_tag_test; Reach and Halo 4
/// `update_particles_wind`, the 360's 0x82EE0898): parameters 0 (strength), 1
/// (rate) and 2 (spin), read per particle; the world's wind at the particle
/// times `(noise(game time + rate dt) - 0.5) dt` times the strength joins its
/// velocity, the same factor times the spin its spin. A particle at rest or
/// ended is left (`flags & 9`, age above 1).
///
/// Reach's own `v` is a stack vector its 360 build never writes (`var_260`,
/// read at 0x82EE0D44 and nowhere stored); MCC's (0x18024DF30, case 3 at
/// 0x18024E31C) is the low half of a stack slot holding a tag pointer: no wind
/// in either build, only leftover memory. The world's wind stands in for it,
/// and no Reach level has any.
#[derive(Debug, Clone)]
pub struct ParticleWind {
    strength: ParticleProperty,
    rate: ParticleProperty,
    spin: ParticleProperty,
    /// Reach on: the spin joins the particle's own spin as it is (`c_particle`
    /// +17, turns), not over 360.
    in_turns: bool,
}

/// `get_default_value`'s wind table (the 360's 0x85271698): strength 1, rate 0,
/// spin 1.
const REACH_WIND_DEFAULTS: [f32; 3] = [1.0, 0.0, 1.0];

impl ParticleWind {
    /// Halo 3's and ODST's is left out: what it does there was not traced.
    fn read(tags: &Tags, movement: TagStruct<'_>, rules: &ParticleRules) -> Option<Self> {
        if !(rules.halo2_layout || rules.collision_budget) || !any_flag(movement, "flags", &["wind"]) {
            return None;
        }
        let [strength, rate, spin] = if rules.halo2_layout { [1.0; 3] } else { REACH_WIND_DEFAULTS };
        let by_id = |id: i64, default: f32| movement_parameter_or(tags, movement, "wind", id, default);
        Some(Self { strength: by_id(0, strength)?, rate: by_id(1, rate)?, spin: by_id(2, spin)?, in_turns: !rules.halo2_layout })
    }

    fn properties(&mut self) -> Vec<&mut ParticleProperty> {
        vec![&mut self.strength, &mut self.rate, &mut self.spin]
    }

    /// A local system's particles feel none.
    pub(crate) fn update(&self, particles: &mut [Particle], base: ParticleState, dt: f32, space: &ParticleSpace<'_>) {
        if !space.is_world() {
            return;
        }
        for particle in particles.iter_mut().filter(|particle| !particle.resting && particle.age <= 1.0) {
            let state = particle.state(base);
            let (strength, rate, spin) = (self.strength.scalar(&state), self.rate.scalar(&state), self.spin.scalar(&state));
            let k = (periodic_noise(base.game_time + rate * dt) - 0.5) * dt;
            particle.velocity = plus_scaled(particle.velocity, space.wind(particle.position), k * strength);
            particle.rotation_rate += if self.in_turns { k * spin } else { k * spin / 360.0 };
        }
    }
}

/// `set_shader_update_state`'s three: gravity is parameter 0, air friction 1
/// and rotational friction 2.
#[derive(Debug, Clone)]
pub struct ParticlePhysics {
    pub gravity: ParticleProperty,
    pub air_friction: ParticleProperty,
    pub rotational_friction: ParticleProperty,
}

impl ParticlePhysics {
    fn read(tags: &Tags, movement: TagStruct<'_>) -> Option<Self> {
        if !any_flag(movement, "flags", &["physics"]) {
            return None;
        }
        let by_id = |id: i64| movement_parameter(tags, movement, "physics", id);
        Some(Self { gravity: by_id(0)?, air_friction: by_id(1)?, rotational_friction: by_id(2)? })
    }

    fn properties(&mut self) -> Vec<&mut ParticleProperty> {
        vec![&mut self.gravity, &mut self.air_friction, &mut self.rotational_friction]
    }

    /// `c_particle_emitter_gpu::set_shader_update_state`: gravity, air friction
    /// and rotational friction, once for the emitter at its system's states.
    pub(crate) fn on_card(&self, state: &ParticleState, gravity: f32) -> [f32; 3] {
        [self.gravity.scalar(state) * gravity, self.air_friction.scalar(state), self.rotational_friction.scalar(state)]
    }

    /// `c_particle_controller::update_particles_physics`: gravity takes
    /// `global_gravity_get() dt scale` off the world's z.
    pub(crate) fn update(&self, particles: &mut [Particle], base: ParticleState, dt: f32, space: &ParticleSpace<'_>) {
        let down = space.down();
        for particle in particles.iter_mut().filter(|particle| !particle.resting) {
            let state = particle.state(base);
            particle.velocity = plus_scaled(particle.velocity, down, self.gravity.scalar(&state) * space.gravity * dt);
            let air = (self.air_friction.scalar(&state) * dt).clamp(0.0, 1.0);
            particle.velocity = particle.velocity.map(|axis| axis - air * axis);
            let spin = (self.rotational_friction.scalar(&state) * dt).clamp(0.0, 1.0);
            particle.rotation_rate -= spin * particle.rotation_rate;
        }
    }
}

/// Reach's `turbulence` movement, which `particle_update.hlsl` runs on the
/// card: after a particle moves and before it accelerates, it is pushed by a
/// texel of the movement's texture, picked by its birth time along u and its
/// fifth seed along v.
#[derive(Debug, Clone)]
pub struct ParticleTurbulence {
    /// Parameter 0, read for each particle: `_index_emitter_movement_turbulence`,
    /// from `get_parameter_by_id_indexed(turbulence, 0)` in `populate_gpu_data`
    /// (the 360's 0x82EE8350).
    pub strength: ParticleProperty,
    /// `c_particle_emitter_gpu::frame_advance<update>` (the 360's 0x826CAF88):
    /// parameters 3, 4, 1 and 2, read once a frame at the system's states, as
    /// u's and v's scale and then their offsets.
    pub xform: [ParticleProperty; 4],
    /// The movement's `turbulence texture`: one reader for every emitter that
    /// names it.
    pub texels: Arc<TexelReader>,
}

/// What tool's `postprocess_internal` gives a turbulence movement that, nor its
/// template, names a texture.
const DEFAULT_TURBULENCE: &str = r"fx\bitmaps\turbulence\default_turbulence";

impl ParticleTurbulence {
    /// Tool's table (0x1427E4208) fills in a missing parameter 0 with 1, 1 and 2
    /// with 0, 3 with 1 and 4 with 0.3.
    fn read(tags: &Tags, movement: TagStruct<'_>) -> Option<Self> {
        if !any_flag(movement, "flags", &["turbulence"]) {
            return None;
        }
        let parameter = |id: i64, default: f32| movement_parameter_or(tags, movement, "turbulence", id, default);
        let template = movement.reference("template").and_then(|template| tags.noted(tags.tag(template)));
        let named = movement
            .reference("turbulence texture")
            .or_else(|| template.as_ref().and_then(|template| template.root().reference("turbulence texture")));
        let header = match named {
            Some(named) => tags.runtime::<BitmapHeader>(named, &()),
            None => tags.runtime::<BitmapHeader>((b"bitm", DEFAULT_TURBULENCE), &()),
        };
        let header = tags.noted(header)?;
        let texels = tags.noted(TexelReader::load(tags, &header, 0, 0))?;
        if texels.size().contains(&0) {
            return None;
        }
        Some(Self {
            strength: parameter(0, 1.0)?,
            xform: [parameter(3, 1.0)?, parameter(4, 0.3)?, parameter(1, 0.0)?, parameter(2, 0.0)?],
            texels: Arc::new(texels),
        })
    }

    /// By id.
    fn properties(&mut self) -> Vec<&mut ParticleProperty> {
        let [u_scale, v_scale, u_offset, v_offset] = &mut self.xform;
        vec![&mut self.strength, u_offset, v_offset, u_scale, v_scale]
    }

    pub(crate) fn xform_at(&self, state: &ParticleState) -> [f32; 4] {
        self.xform.each_ref().map(|property| property.scalar(state))
    }

    /// `particle_update.hlsl`'s push: the texel at `(birth time, seed 5) ·
    /// xform.xy + xform.zw`, less a half, times `scale` (the strength over the
    /// frame).
    pub(crate) fn push(&self, xform: [f32; 4], [birth, seed]: [f32; 2], scale: f32) -> [f32; 3] {
        let uv = [birth * xform[0] + xform[2], seed * xform[1] + xform[3]];
        sample_wrapped(self.texels.size(), |x, y| self.texels.rgba8(x, y), uv).map(|channel| (channel - 0.5) * scale)
    }
}

/// `tex2Dlod` at level 0 on the sampler the turbulence is bound with (vertex
/// sampler 22): address mode 0, wrap, and filter 2, bilinear.
fn sample_wrapped([width, height]: [u32; 2], texel: impl Fn(u32, u32) -> [u8; 4], [u, v]: [f32; 2]) -> [f32; 3] {
    let (x, y) = (u * width as f32 - 0.5, v * height as f32 - 0.5);
    let (left, top) = (x.floor(), y.floor());
    let (across, down) = (x - left, y - top);
    let at = |column: i64, row: i64| -> [f32; 3] {
        let [red, green, blue, _] = texel(column.rem_euclid(i64::from(width)) as u32, row.rem_euclid(i64::from(height)) as u32);
        [red, green, blue].map(|channel| f32::from(channel) / 255.0)
    };
    let (left, top) = (left as i64, top as i64);
    let [a, b, c, d] = [at(left, top), at(left + 1, top), at(left, top + 1), at(left + 1, top + 1)];
    std::array::from_fn(|channel| {
        let upper = a[channel] + (b[channel] - a[channel]) * across;
        let lower = c[channel] + (d[channel] - c[channel]) * across;
        upper + (lower - upper) * down
    })
}

#[cfg(test)]
impl ParticleCollider {
    /// Halo 3's, of structure alone.
    pub(crate) fn fixed(elasticity: f32, friction: f32) -> Self {
        Self {
            friction: ParticleProperty::fixed(friction).expect("a constant"),
            elasticity: ParticleProperty::fixed(elasticity).expect("a constant"),
            structure: true,
            media: false,
            objects: ObjectKinds::NONE,
            cast: ColliderCast::Step,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effects::surroundings::GridSurroundings;

    fn space(floor: &GridSurroundings, location: Option<([f32; 3], [[f32; 3]; 3])>) -> ParticleSpace<'_> {
        ParticleSpace { around: floor, location, time: 0.0, gravity: 4.0 }
    }

    fn falling(position: [f32; 3], velocity: [f32; 3]) -> Particle {
        Particle { position, velocity, rotation_rate: 1.0, ..Particle::default() }
    }

    #[test]
    fn halo3_swarm_casts_from_stored_coordinates_and_steers_without_a_bounce() {
        use blam_tags::math::real_math::IDENTITY3;

        let fixed = |value| ParticleProperty::fixed(value).expect("a constant property");
        let mut flock = ParticleFlock {
            separation_distance: fixed(0.0),
            separation_weight: fixed(0.0),
            cohesion_distance: fixed(0.0),
            cohesion_weight: fixed(0.0),
            alignment_weight: fixed(0.0),
            minimum_velocity: fixed(0.0),
            maximum_velocity: fixed(10.0),
            maximum_acceleration: fixed(10.0),
            avoidance: Some(fixed(2.0)),
            avoidance_stored_coordinates: ParticleRules::HALO3.swarm_avoidance_structure,
            avoidance_layer: None,
        };
        let floor = GridSurroundings { floor: 0.0 };
        let local = space(&floor, Some(([0.0, 0.0, 50.0], IDENTITY3)));
        let position = [0.0, 0.0, 1.0];
        let mut particles = [falling(position, [0.0, 0.0, -1.0])];
        flock.update(&mut particles, ParticleState::default(), [0.0; 3], 0.5, &local);
        assert_eq!(particles[0].position, position);
        assert_eq!(particles[0].velocity, [0.0, 0.0, -0.875]);
        assert!(!particles[0].colliding);

        let state = ParticleState::default();
        assert_eq!(flock.avoidance_normal(&falling(position, [0.0, 0.0, -0.000_05]), &state, &local), None);
        flock.avoidance = Some(fixed(-2.0));
        assert_eq!(flock.avoidance_normal(&falling(position, [0.0, 0.0, 1.0]), &state, &local), Some([0.0, 0.0, 1.0]));
        const {
            assert!(!ParticleRules::ODST.swarm_avoidance_structure);
            assert!(!ParticleRules::REACH.swarm_avoidance_structure);
        }
    }

    /// A particle of a system turned on its side falls and lands as the world
    /// has it, though its own z is the world's x.
    #[test]
    fn a_local_systems_particles_land_on_the_worlds_floor() {
        let floor = GridSurroundings { floor: 0.0 };
        let turned = [[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]];
        let space = space(&floor, Some(([5.0, 0.0, 1.0], turned)));
        let mut particles = [falling([0.95, 0.0, 0.0], [1.0, 0.0, 2.0])];
        let mut hits = Vec::new();
        let heap = ParticleHeap::default();
        let collider = ParticleCollider::fixed(0.5, 0.25);
        collider.update(&mut particles, ParticleState::default(), DiesOn::default(), 0.1, &space, (&heap, 0), &mut hits);
        let particle = &particles[0];
        assert!((space.point_to_world(particle.position)[2] - PUSH_OUT).abs() < 1e-5, "{:?}", particle.position);
        assert!((particle.velocity[0] + 0.5).abs() < 1e-5 && (particle.velocity[2] - 1.5).abs() < 1e-5, "{:?}", particle.velocity);
        assert!(particle.landed && particle.colliding);
        assert_eq!(hits.len(), 1);
    }

    /// Texels blend across the edge they wrap around.
    #[test]
    fn turbulence_wraps_and_blends() {
        let texel = |x: u32, _: u32| if x == 0 { [255, 0, 0, 0] } else { [0, 255, 0, 0] };
        let close = |got: [f32; 3], want: [f32; 3]| got.iter().zip(want).all(|(got, want)| (got - want).abs() < 1e-5);
        assert!(close(sample_wrapped([2, 1], texel, [0.25, 0.5]), [1.0, 0.0, 0.0]));
        assert!(close(sample_wrapped([2, 1], texel, [1.25, 0.5]), [1.0, 0.0, 0.0]));
        assert!(close(sample_wrapped([2, 1], texel, [0.0, 0.5]), [0.5, 0.5, 0.0]));
    }
}
