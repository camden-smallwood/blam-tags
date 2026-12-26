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

    /// Halo 2's order: physics, collider, swarm, wind.
    pub(crate) fn in_halo2_order(&mut self) -> Vec<&mut ParticleProperty> {
        let mut properties = Vec::new();
        properties.extend(self.physics.iter_mut().flat_map(ParticlePhysics::properties));
        properties.extend(self.collider.iter_mut().flat_map(ParticleCollider::properties));
        properties.extend(self.flock.iter_mut().flat_map(ParticleFlock::properties));
        properties.extend(self.wind.iter_mut().flat_map(ParticleWind::properties));
        properties
    }

    /// Every controller takes seeds with a mask of its own: Reach on
    /// (`c_particle_controller::fully_index_parameters_and_postprocess`, tool
    /// 0x140DD92D0) by [`SeedRule::HighestFreeEach`], before the emitter; Halo 3
    /// and ODST (the movement's postprocess, Halo 3 MCC Sapien 0x1405C2DF0, ODST
    /// 0x140649110, a mask from nothing for each controller) by
    /// [`SeedRule::InTurnEach`]. The states they take together.
    pub(crate) fn allocate_apart(&mut self, rule: SeedRule) -> u32 {
        let of = |properties: Option<Vec<&mut ParticleProperty>>| {
            properties.map_or(0, |mut properties| allocate_seeds(&mut properties, rule, 0))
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

/// The movements against what the game does: casts, rests, swarms, wind,
/// gravity and the turbulence's push, each on a world made for the test.
#[cfg(test)]
mod game_tests {
    use super::*;
    use crate::effects::surroundings::{GridSurroundings, SurfaceHit, SurroundingLight, WindUse};
    use crate::objects::light_locations::{LightListing, LightSearch};
    use crate::objects::object_placement::ObjectType;
    use crate::physics::point_physics::Medium;
    use crate::render::render_view::View;
    use crate::structures::structure_bsp_constants::ClusterReference;
    use crate::tag_files::test_kits::{documents, kit};
    use blam_tags::TagFile;
    use blam_tags::game::GameId;

    type Answer = Box<dyn Fn([f32; 3], [f32; 3], &SurfaceTest) -> Option<SurfaceHit> + Send + Sync>;

    /// A world whose casts `answer` gives, with `wind` everywhere; the rest is
    /// the preview's.
    struct Scripted {
        answer: Answer,
        wind: [f32; 3],
    }

    impl std::fmt::Debug for Scripted {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "Scripted(wind {:?})", self.wind)
        }
    }

    impl Surroundings for Scripted {
        fn first_hit(&self, from: [f32; 3], step: [f32; 3], test: &SurfaceTest) -> Option<SurfaceHit> {
            (self.answer)(from, step, test)
        }
        fn medium(&self, at: [f32; 3]) -> Medium {
            GridSurroundings::default().medium(at)
        }
        fn current(&self, at: [f32; 3]) -> [f32; 3] {
            GridSurroundings::default().current(at)
        }
        fn wind(&self, _: [f32; 3], _: f64, _: WindUse) -> [f32; 3] {
            self.wind
        }
        fn cluster(&self, at: [f32; 3]) -> Option<ClusterReference> {
            GridSurroundings::default().cluster(at)
        }
        fn light(&self, at: [f32; 3]) -> SurroundingLight {
            GridSurroundings::default().light(at)
        }
        fn sheltered(&self, at: [f32; 3], top: f32) -> bool {
            GridSurroundings::default().sheltered(at, top)
        }
        fn light_listing(&self, search: &LightSearch) -> Option<LightListing> {
            GridSurroundings::default().light_listing(search)
        }
    }

    fn scripted(answer: impl Fn([f32; 3], [f32; 3], &SurfaceTest) -> Option<SurfaceHit> + Send + Sync + 'static) -> Scripted {
        Scripted { answer: Box::new(answer), wind: [0.0; 3] }
    }

    fn hit(point: [f32; 3], normal: [f32; 3], media: bool) -> SurfaceHit {
        SurfaceHit {
            point,
            normal,
            distance: 0.0,
            bsp: None,
            instance: None,
            object: None,
            surface: -1,
            triangle: None,
            weights: [0.0; 3],
            material: None,
            media,
        }
    }

    /// A floor at z = 0 met from above only: what is under it already is not
    /// caught.
    fn floor_at_zero(from: [f32; 3], step: [f32; 3]) -> Option<SurfaceHit> {
        let end = from[2] + step[2];
        if from[2] < 0.0 || end > 0.0 || step[2] == 0.0 {
            return None;
        }
        let t = from[2] / -step[2];
        Some(hit([from[0] + step[0] * t, from[1] + step[1] * t, 0.0], [0.0, 0.0, 1.0], false))
    }

    /// Particles in the world.
    fn world(around: &dyn Surroundings) -> ParticleSpace<'_> {
        ParticleSpace { around, location: None, time: 0.0, gravity: 4.0 }
    }

    fn fixed(value: f32) -> ParticleProperty {
        ParticleProperty::fixed(value).expect("a constant")
    }

    fn moving(position: [f32; 3], velocity: [f32; 3]) -> Particle {
        Particle { position, velocity, inverse_lifespan: 0.1, ..Particle::default() }
    }

    fn collide(collider: &ParticleCollider, particle: Particle, around: &dyn Surroundings, dies: DiesOn) -> (Particle, usize) {
        let mut particles = [particle];
        let mut hits = Vec::new();
        let heap = ParticleHeap::default();
        collider.update(&mut particles, ParticleState::default(), dies, 0.1, &world(around), (&heap, 0), &mut hits);
        let [particle] = particles;
        (particle, hits.len())
    }

    /// A swarm that keeps no company and only looks ahead `avoidance`.
    fn avoiding(avoidance: f32, layer: Option<u8>) -> ParticleFlock {
        ParticleFlock {
            separation_distance: fixed(0.0),
            separation_weight: fixed(0.0),
            cohesion_distance: fixed(0.0),
            cohesion_weight: fixed(0.0),
            alignment_weight: fixed(0.0),
            minimum_velocity: fixed(0.0),
            maximum_velocity: fixed(10.0),
            maximum_acceleration: fixed(10.0),
            avoidance: Some(fixed(avoidance)),
            avoidance_stored_coordinates: false,
            avoidance_layer: layer,
        }
    }

    fn swarm_speed(flock: &ParticleFlock, around: &dyn Surroundings) -> f32 {
        let mut particles = [moving([0.0; 3], [2.0, 0.0, 0.0])];
        flock.update(&mut particles, ParticleState::default(), [0.0; 3], 0.5, &world(around));
        particles[0].velocity[0]
    }

    /// On a level's surface a particle lands (the game's at-rest bit) only where
    /// the normal's world `z` passes 0.8 (halo3.dll 0x180270AF8, the
    /// `dword_180846E00` compare); it collides, and plays its collision once,
    /// either way.
    #[test]
    fn a_particle_lands_only_on_a_surface_it_can_stand_on() {
        let collider = ParticleCollider::fixed(0.5, 0.25);
        let run = |normal: [f32; 3]| {
            let surface = scripted(move |_, _, _| Some(hit([0.0; 3], normal, false)));
            let (particle, hits) = collide(&collider, moving([0.0, 0.0, 0.1], [1.0, 0.0, -2.0]), &surface, DiesOn::default());
            (particle.landed, particle.colliding, hits)
        };
        assert_eq!(run([-1.0, 0.0, 0.0]), (false, true, 1), "a wall holds nothing up");
        assert_eq!(run([0.0, 0.6, 0.8]), (false, true, 1), "0.8 itself is too steep (the game's `>`)");
        assert_eq!(run([0.0, 0.0, 1.0]), (true, true, 1));
    }

    /// A collider that `collide with media` meets the water and bounces off it;
    /// `dies in media` kills on a water hit only, `dies on structure collision`
    /// on a structure hit only. Controls: a collider without the media flag
    /// passes the water by; a media-only one passes through structure.
    #[test]
    fn a_media_collider_meets_the_water_and_dies_in_it() {
        let pond = |structure: bool, water: bool| {
            scripted(move |_, _, test| {
                if test.structure && structure {
                    Some(hit([0.0; 3], [0.0, 0.0, 1.0], false))
                } else if test.media && water {
                    Some(hit([0.0; 3], [0.0, 0.0, 1.0], true))
                } else {
                    None
                }
            })
        };
        let (water, floor) = (pond(false, true), pond(true, false));
        let run = |collider: &ParticleCollider, around: &Scripted, structure: bool, media: bool| {
            let (particle, _) = collide(collider, moving([0.0, 0.0, 0.1], [1.0, 0.0, -2.0]), around, DiesOn { structure, media });
            (particle.colliding, particle.age >= 1.0)
        };
        let both = ParticleCollider { media: true, ..ParticleCollider::fixed(0.5, 0.25) };
        assert_eq!(run(&both, &water, false, true), (true, true), "dies in media on the water");
        assert_eq!(run(&both, &water, true, false), (true, false), "dies on structure: not on water");
        assert_eq!(run(&both, &floor, false, true), (true, false), "control: dies in media lives on structure");
        assert_eq!(run(&both, &floor, true, false), (true, true), "dies on structure on the floor");
        let structure_only = ParticleCollider::fixed(0.5, 0.25);
        assert_eq!(run(&structure_only, &water, false, true), (false, false), "control: no media flag, the water is passed by");
        let media_only = ParticleCollider { structure: false, media: true, ..ParticleCollider::fixed(0.5, 0.25) };
        assert_eq!(run(&media_only, &floor, true, true), (false, false), "a media-only collider passes through structure");
    }

    /// Halo 3's collider tests a particle on every update from its first: the
    /// emitter starts its `m_collision_countdown` at `local_random_range(0, 1)`,
    /// which is 0 for every seed (Ares `particle_emitter.cpp:627`), and the
    /// countdown resets to 1 after a test. A new particle meets a floor on its
    /// first step.
    #[test]
    fn a_collider_tests_every_particle_from_its_first_frame() {
        let floor = GridSurroundings { floor: 0.0 };
        let (particle, hits) = collide(&ParticleCollider::fixed(0.5, 0.25), moving([0.0, 0.0, 0.1], [0.0, 0.0, -2.0]), &floor, DiesOn::default());
        assert_eq!(hits, 1, "met on the first step");
        assert!(particle.colliding);
    }

    /// Reach's budgeted cast (`collide_particle`, the 360's 0x82EDE3B8) asks for
    /// the placed objects its flags name (`collide with scenery` → the scenery
    /// bit): a particle the heap picked over a scenery object is met on the
    /// second frame, the first only scoring it. Control: a collider without the
    /// scenery bit falls through it.
    #[test]
    fn a_budgeted_collider_meets_the_objects_its_flags_name() {
        let scenery = scripted(|from, step, test| test.objects.contains(ObjectType::Scenery).then(|| floor_at_zero(from, step)).flatten());
        let eye = View { position: [0.0, 0.0, 0.05], forward: [1.0, 0.0, 0.0], ..View::default() };
        let mut params = REACH_COLLIDER_DEFAULTS;
        params[5] = 0.0;
        params[6] = 10.0;
        let run = |objects: ObjectKinds| {
            let collider = ParticleCollider {
                structure: false,
                objects,
                cast: ColliderCast::Budgeted(ReachColliderTerms { params, rest: Vec::new() }),
                ..ParticleCollider::fixed(0.0, 0.0)
            };
            let heap = ParticleHeap::default();
            let mut particles = [Particle { id: 1, ..moving([2.0, 0.0, 0.05], [0.0, 0.0, -3.0]) }];
            let mut hits = Vec::new();
            let mut met = Vec::new();
            for _ in 0..2 {
                heap.begin_step(&[eye]);
                collider.update(&mut particles, ParticleState::default(), DiesOn::default(), 1.0 / 30.0, &world(&scenery), (&heap, 1), &mut hits);
                met.push(hits.len());
            }
            met
        };
        assert_eq!(run(ObjectKinds::SCENERY), [0, 1], "scored, then met on the scenery");
        assert_eq!(run(ObjectKinds::NONE), [0, 0], "the control: no scenery bit, no hit");
    }

    /// Halo 3's collider (Ares `particle_movement_definitions.cpp:294`) sets one
    /// objects bit per flag: `collide with scenery` meets scenery alone, not
    /// machines or crates, and vehicles and bipeds their own. Control: no object
    /// flag, no objects.
    #[test]
    fn a_halo3_collider_meets_the_object_types_its_flags_name() {
        let kit = documents(GameId::Halo3, Vec::new());
        let tags = kit.tags();
        let kinds = |flags: &[&str]| {
            let mut tag = TagFile::new(blam_tags::test_kits::definition("halo3_mcc/particle_physics.json")).expect("a particle physics");
            assert_eq!(tag.root_mut().set_flags("flags", flags, true), flags.len(), "{flags:?}");
            ParticleCollider::read(&tags, tag.root(), &ParticleRules::HALO3).expect("a collider").objects
        };
        let scenery = kinds(&["collide with scenery"]);
        assert!(scenery.contains(ObjectType::Scenery));
        assert!(!scenery.contains(ObjectType::Machine) && !scenery.contains(ObjectType::Crate), "scenery is the scenery bit alone");
        let all = kinds(&["collide with scenery", "collide with vehicles", "collide with bipeds", "collide with structure"]);
        assert!(all.contains(ObjectType::Vehicle) && all.contains(ObjectType::Biped) && all.contains(ObjectType::Scenery));
        assert!(kinds(&["collide with structure", "collide with media"]).is_empty(), "control: no object flag, no objects");
    }

    /// Halo 2's collider (`sub_53DF20`, halo2_tag_test) casts from a step behind
    /// the particle over twelve steps, a hit counting within the first sixth, so
    /// a particle that slipped a little under a floor is still caught and set
    /// back on it (0.005 above). Control: Halo 3's cast, from the particle along
    /// its step, misses it.
    #[test]
    fn a_halo2_collider_casts_from_a_step_behind() {
        let floor = scripted(|from, step, _| floor_at_zero(from, step));
        let run = |collider: &ParticleCollider| {
            let (particle, hits) = collide(collider, moving([0.0, 0.0, -0.05], [0.0, 0.0, -1.0]), &floor, DiesOn::default());
            (hits, particle.position[2])
        };
        let (hits, z) = run(&ParticleCollider { cast: ColliderCast::FromBehind, ..ParticleCollider::fixed(0.5, 0.25) });
        assert_eq!(hits, 1, "Halo 2 meets the floor it slipped under");
        assert!((z - PUSH_OUT).abs() < 1e-6, "set back on it, pushed out: {z}");
        assert_eq!(run(&ParticleCollider::fixed(0.5, 0.25)), (0, -0.05), "control: Halo 3's cast misses it");
    }

    /// Halo 2's collider rests a particle whose twelve-step cast met nothing for
    /// five updates (`sub_53DF20`, `0xA000`), and keeps one whose cast meets a
    /// surface beyond the step ahead tested every update. A resting particle
    /// passes a floor by; control: the same particle with its count at 0 meets
    /// it.
    #[test]
    fn a_halo2_collider_rests_particles_whose_cast_meets_nothing() {
        let floor = scripted(|from, step, _| floor_at_zero(from, step));
        let collider = ParticleCollider { cast: ColliderCast::FromBehind, ..ParticleCollider::fixed(0.5, 0.25) };
        let step = |z: f32, countdown: u8| {
            let particle = Particle { collision_countdown: countdown, ..moving([0.0, 0.0, z], [0.0, 0.0, -1.0]) };
            let (particle, hits) = collide(&collider, particle, &floor, DiesOn::default());
            (hits, particle.collision_countdown)
        };
        assert_eq!(step(10.0, 0), (0, HALO2_COLLISION_REST), "nothing within twelve steps: rest five updates");
        assert_eq!(step(0.5, 0), (0, 0), "a floor five steps ahead: tested again next update");
        assert_eq!(step(-0.05, 3), (0, 2), "a resting particle passes the floor by, counting down");
        assert_eq!(step(-0.05, 0), (1, 0), "control: counted down, it meets the floor");
    }

    /// Halo 2's swarm looks `parameter 5` ahead along its velocity (`sub_53E900`,
    /// halo2_tag_test) and a surface there pushes it back along the surface's
    /// normal: a particle running at a wall slows. Control: with nothing ahead
    /// it keeps its speed.
    #[test]
    fn a_halo2_swarm_turns_from_the_world_ahead() {
        let wall = scripted(|_, step, test| (test.structure && step[0] > 0.0).then(|| hit([0.5, 0.0, 0.0], [-1.0, 0.0, 0.0], false)));
        let open = scripted(|_, _, _| None);
        let halo2 = avoiding(1.0, None);
        assert!(swarm_speed(&halo2, &wall) < 2.0, "the wall ahead slows it");
        assert!((swarm_speed(&halo2, &open) - 2.0).abs() < 1e-6, "control: nothing ahead");
    }

    /// Halo 4's swarm (MCC Sapien 0x1406DDF80) casts its avoidance on Havok
    /// layer 27 (`mov [rbp+...], 1Bh` at 0x1406DE518), and a wall there pushes it
    /// back along its normal. Controls: the same swarm casting the structure
    /// (Halo 2's, no layer) misses a wall only layer 27 answers, and a wall on
    /// another layer leaves it.
    #[test]
    fn a_halo4_swarm_avoids_what_layer_27_meets() {
        let on_layer = |layer: u8| scripted(move |_, _, test| (test.layer == Some(layer)).then(|| hit([0.5, 0.0, 0.0], [-1.0, 0.0, 0.0], false)));
        let halo4 = avoiding(1.0, ParticleRules::HALO4.swarm_avoidance_layer);
        assert!(swarm_speed(&halo4, &on_layer(27)) < 2.0, "the layer-27 wall ahead slows it");
        assert!((swarm_speed(&avoiding(1.0, None), &on_layer(27)) - 2.0).abs() < 1e-6, "control: the structure cast misses it");
        assert!((swarm_speed(&halo4, &on_layer(5)) - 2.0).abs() < 1e-6, "control: a wall on another layer");
    }

    /// With `BLAM_TEST_H4EK`: ca_dropoff's flies (`doff_flies_01`, movement flag
    /// `swarm`) read their avoidance (parameter 5) on layer 27; control: the
    /// movement's `disable swarm collision` set (flag 0x800, tested at MCC
    /// Sapien 0x1406DE466) leaves the swarm with no avoidance and no layer.
    #[test]
    fn kit_halo4_swarm_avoids_on_layer_27_unless_disabled() {
        let Some(kit) = kit(GameId::Halo4) else { return };
        let tags = kit.tags();
        let rules = tags.rules().particles;
        let path = r"levels\dlc\ca_dropoff\fx\doff_flies_01";
        let effect = tags.tag((b"effe", path)).expect(path);
        fn movement_of(root: TagStruct<'_>) -> TagStruct<'_> {
            let system = root.elements("events")[0].elements("particle systems")[0];
            system.elements("emitters")[0].descend("particle movement").expect("the flies' movement")
        }
        let movement = movement_of(effect.root());
        assert!(any_flag(movement, "flags", &["swarm"]) && !any_flag(movement, "flags", &["disable swarm collision"]));
        let flock = ParticleFlock::read(&tags, movement, rules).expect("the swarm reads");
        assert_eq!((flock.avoidance.is_some(), flock.avoidance_layer), (true, Some(27)));

        let mut disabled = (*tags.raw((b"effe", r"levels\dlc\ca_dropoff\fx\doff_flies_01")).expect("the flies' file")).clone();
        disabled
            .root_mut()
            .field_path_mut("events[0]/particle systems[0]/emitters[0]/particle movement/flags")
            .expect("the movement's flags")
            .flag_mut("disable swarm collision")
            .expect("the flag")
            .set(true)
            .expect("set");
        let control = ParticleFlock::read(&tags, movement_of(disabled.root()), rules).expect("the swarm reads");
        assert_eq!((control.avoidance.is_some(), control.avoidance_layer), (false, None), "control: disable swarm collision");
    }

    /// Halo 2's `wind` movement (`sub_53FF00`) adds the world's wind times
    /// `(noise(game time + rate · dt) − 0.5) · dt · strength` to a particle's
    /// velocity, and that factor times the spin over 360 to its spin.
    /// Controls: no wind moves nothing; a resting particle is left.
    #[test]
    fn a_halo2_wind_blows_by_the_periodic_noise() {
        let state = ParticleState { game_time: 2.0, ..ParticleState::default() };
        let wind = ParticleWind { strength: fixed(3.0), rate: fixed(0.5), spin: fixed(90.0), in_turns: false };
        let run = |blowing: [f32; 3], resting: bool| {
            let around = Scripted { wind: blowing, ..scripted(|_, _, _| None) };
            let mut particles = [Particle { resting, ..moving([0.0; 3], [0.0; 3]) }];
            wind.update(&mut particles, state, 0.1, &world(&around));
            (particles[0].velocity, particles[0].rotation_rate)
        };
        let k = (periodic_noise(2.0 + 0.5 * 0.1) - 0.5) * 0.1;
        let (velocity, spin) = run([2.0, 0.0, 0.0], false);
        assert!(k != 0.0 && (velocity[0] - 2.0 * k * 3.0).abs() < 1e-6 && velocity[1] == 0.0, "{velocity:?}");
        assert!((spin - k * 90.0 / 360.0).abs() < 1e-6);
        assert_eq!(run([0.0; 3], false).0, [0.0; 3], "control: no wind");
        assert_eq!(run([2.0, 0.0, 0.0], true).0, [0.0; 3], "control: at rest");
    }

    /// Reach's wind (`update_particles_wind`, the 360's 0x82EE0898) is Halo 2's
    /// factor; its spin joins whole (+17, turns), and with no wind (a Reach
    /// level's: the 360 build's vector is never written) the velocity is left.
    /// Control: Halo 2's spin is over 360.
    #[test]
    fn a_reach_wind_spins_whole_and_blows_no_velocity() {
        let state = ParticleState { game_time: 2.0, ..ParticleState::default() };
        let still = scripted(|_, _, _| None);
        let spun = |in_turns: bool| {
            let wind = ParticleWind { strength: fixed(3.0), rate: fixed(0.5), spin: fixed(90.0), in_turns };
            let mut particles = [moving([0.0; 3], [0.0; 3])];
            wind.update(&mut particles, state, 0.1, &world(&still));
            (particles[0].velocity, particles[0].rotation_rate)
        };
        let k = (periodic_noise(2.0 + 0.5 * 0.1) - 0.5) * 0.1;
        let (velocity, spin) = spun(true);
        assert_eq!(velocity, [0.0; 3]);
        assert!((spin - k * 90.0).abs() < 1e-6);
        assert!((spun(false).1 - k * 90.0 / 360.0).abs() < 1e-6, "the control: Halo 2's over 360");
    }

    /// `particle_update.hlsl`'s push: the texel at `(birth, seed 5) · scale +
    /// offset`, wrapped and blended, less a half and times the strength over the
    /// frame. A 2 by 1 picture: red on the left, green on the right, half blue;
    /// u = birth · 1 + 0.25 is the left texel.
    #[test]
    fn turbulence_pushes_by_a_wrapped_blended_texel_less_a_half() {
        let texels = crate::bitmaps::bitmap_images::TexelReader::of_rgba8(2, 1, vec![255, 0, 128, 255, 0, 255, 128, 255]);
        let turbulence = ParticleTurbulence { strength: fixed(1.0), xform: [0.0, 0.0, 0.0, 0.0].map(fixed), texels: Arc::new(texels) };
        let close = |a: [f32; 3], b: [f32; 3]| a.iter().zip(&b).all(|(a, b)| (a - b).abs() < 1e-3);
        let push = turbulence.push([1.0, 0.3, 0.25, 0.0], [0.0, 0.7], 2.0);
        assert!(close(push, [1.0, -1.0, 0.004]), "{push:?}");
        let blended = turbulence.push([1.0, 0.3, 0.25, 0.0], [0.25, 0.7], 2.0);
        assert!(close(blended, [0.0, 0.0, 0.004]), "halfway between the texels: {blended:?}");
    }

    /// The game's sums for one particle in the world, a step at a time: gravity
    /// off the world's z, then air friction, then the move (the processor's
    /// order, `update_particles_physics` before `frame_advance` moves it).
    fn game_heights(velocity: [f32; 3], gravity: f32, friction: f32, g: f32, dt: f32, steps: usize) -> Vec<[f32; 3]> {
        let (mut place, mut velocity) = ([0.0_f32; 3], velocity);
        (0..steps)
            .map(|_| {
                velocity[2] -= g * gravity * dt;
                let keep = 1.0 - (friction * dt).clamp(0.0, 1.0);
                velocity = velocity.map(|axis| axis * keep);
                place = std::array::from_fn(|axis| place[axis] + velocity[axis] * dt);
                place
            })
            .collect()
    }

    /// Ours, the physics movement in a world system's space and the move after.
    fn our_heights(physics: &ParticlePhysics, velocity: [f32; 3], dt: f32, steps: usize) -> Vec<[f32; 3]> {
        let around = GridSurroundings { floor: -1.0e6 };
        let space = world(&around);
        let mut particles = [moving([0.0; 3], velocity)];
        (0..steps)
            .map(|_| {
                physics.update(&mut particles, ParticleState::default(), dt, &space);
                particles[0].position = plus_scaled(particles[0].position, particles[0].velocity, dt);
                particles[0].position
            })
            .collect()
    }

    /// s3d_turf's sparks (`sparks_large`, `sparks_medium`: `world` systems) of a
    /// placement turned upside down leave along its forward, (0.94, 0.33,
    /// -0.11), and fall down the world's z, as the game's sums do, though the
    /// placement's own z points down and sideways. A world system's particles
    /// are in the world, so gravity is the world's.
    #[test]
    fn an_upturned_placements_world_sparks_fall_down_the_world() {
        let (gravity, friction, dt) = (1.2_f32, 1.5_f32, 1.0 / 60.0);
        let velocity = [0.936_466_3, 0.334_234_95, -0.106_385_64].map(|axis| axis * 3.5);
        let physics = ParticlePhysics { gravity: fixed(gravity), air_friction: fixed(friction), rotational_friction: fixed(0.0) };
        let around = GridSurroundings::default();
        assert_eq!(world(&around).down(), [0.0, 0.0, -1.0], "a world system's down is the world's");
        let game = game_heights(velocity, gravity, friction, 4.0, dt, 60);
        let ours = our_heights(&physics, velocity, dt, 60);
        for (step, (game, ours)) in game.iter().zip(&ours).enumerate() {
            assert!((0..3).all(|axis| (game[axis] - ours[axis]).abs() < 1e-4), "step {step}: game {game:?}, ours {ours:?}");
        }
        assert!(ours.windows(2).all(|pair| pair[1][2] < pair[0][2]), "the spark only falls");
    }

    /// s3d_turf's waterpipe drips (`dripping_waterpipe_point_bright`, `world`
    /// systems; placement 640 leans 6 degrees) fall straight down the world to
    /// the splash placed below: a drip let go at rest never leaves its x and y.
    #[test]
    fn a_leaning_placements_drips_land_straight_below() {
        let physics = ParticlePhysics { gravity: fixed(1.0), air_friction: fixed(0.0), rotational_friction: fixed(0.0) };
        let fallen = our_heights(&physics, [0.0; 3], 1.0 / 60.0, 120);
        let last = fallen[fallen.len() - 1];
        assert_eq!((last[0], last[1]), (0.0, 0.0), "straight below: {last:?}");
        assert!(last[2] < 0.0, "it fell: {last:?}");
    }
}
