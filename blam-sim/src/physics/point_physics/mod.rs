//! Point physics: how a point that is not a rigid body falls, floats, drifts
//! with what flows around it and bounces. Halo CE's particles, particle
//! systems, contrails, flags, antennas and weather, Halo 2's contrails and the
//! later games' antennas all move by a `point_physics` tag and the one step
//! here.

use blam_tags::game::GameId;
use blam_tags::math::real_math::dot;

use crate::effects::surroundings::{SurfaceHit, SurfaceTest, Surroundings};
use crate::objects::object_placement::ObjectKinds;
use crate::tag_files::TagLoadError;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};

/// What the load step makes of a density of 1 g/mL: the mass of a sphere of
/// radius 1, `4/3 π` times the milliliters in a cubic world unit, in kilograms.
const MASS_OF_DENSITY: f32 = 0.001 * 4.188_790_3 * 28_316_846.0;

/// What the load step multiplies the tag's two medium frictions by.
const FRICTION_SCALE: f32 = 10_000.0;

/// How often a step may be turned by what the point meets.
const MOST_HITS: usize = 3;

/// How far off a surface a point is set down at most.
const SURFACE_GAP: f32 = 0.005;

/// How far up a surface has to face for a point to rest on it: the `z` of its
/// normal (`particles_update`, 0x52C850).
const REST_NORMAL: f32 = 0.8;

/// `physics constants` of a game: Halo CE gravity 3.2087 (all of its families), later games 4.1712594; air density 0.0011.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhysicsConstants {
    /// World units per second squared, downward.
    pub gravity: f32,
    /// Grams per milliliter.
    pub air_density: f32,
    pub water_density: f32,
}

impl PhysicsConstants {
    /// Halo CE writes 0.0035651794 units per tick squared (0x3B69A5C9, written
    /// at start-up 0x4BB85E and for a new map 0x4BD0AB), and
    /// `point_physics_update` takes it times 30 × 30 (0x5A5B8F).
    const HALO1: Self = Self { gravity: 0.003_565_179_4 * 30.0 * 30.0, air_density: 0.0011, water_density: 1.0 };
    /// `physics_constants_reset` of the games from Halo 2 on.
    const LATER: Self = Self { gravity: 4.171_259_4, ..Self::HALO1 };

    pub fn of(game: GameId) -> &'static Self {
        match game {
            GameId::HaloCe => &Self::HALO1,
            GameId::Halo2
            | GameId::Halo2Amp
            | GameId::Halo3
            | GameId::Halo3Odst
            | GameId::HaloReach
            | GameId::Halo4
            | GameId::CampaignEvolved
            | GameId::Halo5
            | GameId::HaloCeSpeartest => &Self::LATER,
        }
    }

    /// The mass of a sphere of radius 1 of `medium`.
    fn medium_mass(&self, medium: Medium) -> f32 {
        MASS_OF_DENSITY
            * match medium {
                Medium::Air => self.air_density,
                Medium::Water => self.water_density,
            }
    }
}

/// A `point_physics` tag as its load step leaves it.
#[derive(Debug, Clone, PartialEq)]
pub struct PointPhysicsDefinition {
    /// The point's mass, over its radius cubed.
    pub mass_over_radius_cubed: f32,
    /// The share of gravity that acts on it in air: -1 for something heavy, up
    /// to 1 for something without weight; 0 with `no gravity`.
    pub air_buoyancy: f32,
    pub water_buoyancy: f32,
    pub air_friction: f32,
    pub water_friction: f32,
    /// How much of its way along a surface a hit takes.
    pub surface_friction: f32,
    /// How much of its way into a surface a hit gives back.
    pub elasticity: f32,
    pub no_gravity: bool,
    pub collides_with_structure: bool,
    /// Vehicles and scenery: `flamethrower particle collision`, Halo CE alone.
    pub collides_with_objects: bool,
    pub collides_with_water_surface: bool,
    /// Which wind moves it, for [`Surroundings::wind`]'s `WindUse`.
    pub simple_wind: bool,
    pub damped_wind: bool,
}

/// What a point is in.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Medium {
    Air,
    Water,
}

/// What a step did to a point besides moving it.
#[derive(Debug, Clone, Copy, Default)]
pub struct PointStep {
    /// The last surface it touched, water's too.
    pub hit: Option<SurfaceHit>,
    /// It touched structure or an object: what kills a point that dies on
    /// contact, and sets off its collision effect. Water does neither (0x5E5910
    /// tests the two result bits, 4 and 8, apart).
    pub died: bool,
    /// The last surface it touched faces up, so it may come to rest there.
    pub rested: bool,
}

impl PointPhysicsDefinition {
    /// Velocity is pulled toward `current`, never toward zero: `pull = clamp(friction r^2 dt / ((medium + particle) r^3), 0, 1)` (0x5A59D0). A hit on water
    /// bounces or rests, it neither kills nor plays a collision effect. One step for every point of every game: world space.
    ///
    /// `current` is what flows at the point: the wind, in water the water's own
    /// flow. Gravity acts first, then the pull, then the point moves. Each of
    /// up to three casts of what is left of the step that meets something splits
    /// the velocity on the surface's normal: along it, times one less the
    /// surface friction; into it, turned back times the elasticity. The point
    /// then stands just off the surface, and the time left shrinks by the share
    /// of the way it went.
    #[allow(clippy::too_many_arguments, reason = "one step, asked for by every family with its own state")]
    pub fn update(
        &self,
        place: &mut [f32; 3],
        velocity: &mut [f32; 3],
        radius: f32,
        medium: Medium,
        current: [f32; 3],
        around: &dyn Surroundings,
        constants: &PhysicsConstants,
        dt: f32,
    ) -> PointStep {
        let (buoyancy, friction) = match medium {
            Medium::Air => (self.air_buoyancy, self.air_friction),
            Medium::Water => (self.water_buoyancy, self.water_friction),
        };
        velocity[2] += constants.gravity * buoyancy * dt;
        let bulk = self.bulk(radius, medium, constants);
        let drag = friction * radius * radius;
        let pull = if bulk != 0.0 {
            // A comparison, not `clamp`: what is not a number pulls nothing.
            let pull = drag * (dt / bulk);
            if pull >= 0.0 { pull.min(1.0) } else { 0.0 }
        } else if drag != 0.0 {
            1.0
        } else {
            0.0
        };
        for axis in 0..3 {
            velocity[axis] += (current[axis] - velocity[axis]) * pull;
        }

        let mut done = PointStep::default();
        let test = self.surface_test();
        let mut left = dt;
        for _ in 0..MOST_HITS {
            let step = velocity.map(|axis| axis * left);
            let hit = test.as_ref().and_then(|test| around.first_hit(*place, step, test));
            let Some(hit) = hit else {
                for axis in 0..3 {
                    place[axis] += step[axis];
                }
                break;
            };
            let gone: [f32; 3] = std::array::from_fn(|axis| hit.point[axis] - place[axis]);
            let whole = dot(step, step);
            let share = if whole > 0.0 { (dot(gone, gone) / whole).sqrt().min(1.0) } else { 1.0 };
            let into = dot(*velocity, hit.normal);
            *velocity = std::array::from_fn(|axis| {
                let into = hit.normal[axis] * into;
                (1.0 - self.surface_friction) * (velocity[axis] - into) - self.elasticity * into
            });
            let off = radius.min(SURFACE_GAP);
            *place = std::array::from_fn(|axis| hit.point[axis] + hit.normal[axis] * off);
            done.died |= !hit.media;
            done.rested = hit.normal[2] > REST_NORMAL;
            done.hit = Some(hit);
            left -= share * left;
            if left <= 0.0 {
                break;
            }
        }
        done
    }

    /// What `force` does to the velocity over `dt`: it moves the point and the
    /// medium it takes along (`flag_update` pushes each point of a flag so
    /// before its step).
    pub fn push(&self, velocity: &mut [f32; 3], force: [f32; 3], radius: f32, medium: Medium, constants: &PhysicsConstants, dt: f32) {
        let bulk = self.bulk(radius, medium, constants);
        if bulk != 0.0 {
            for (velocity, force) in velocity.iter_mut().zip(force) {
                *velocity += force * (dt / bulk);
            }
        }
    }

    /// The point's own mass at `radius`.
    pub fn mass(&self, radius: f32) -> f32 {
        self.mass_over_radius_cubed * radius * radius * radius
    }

    /// `point_physics_definition_interpolate` (HCEX 0x836E06C0): the finished
    /// values from this one to `other` by `t`; the flags stay this one's.
    pub fn lerp(&self, other: &Self, t: f32) -> Self {
        let mix = |a: f32, b: f32| a * (1.0 - t) + b * t;
        Self {
            mass_over_radius_cubed: mix(self.mass_over_radius_cubed, other.mass_over_radius_cubed),
            air_buoyancy: mix(self.air_buoyancy, other.air_buoyancy),
            water_buoyancy: mix(self.water_buoyancy, other.water_buoyancy),
            air_friction: mix(self.air_friction, other.air_friction),
            water_friction: mix(self.water_friction, other.water_friction),
            surface_friction: mix(self.surface_friction, other.surface_friction),
            elasticity: mix(self.elasticity, other.elasticity),
            ..self.clone()
        }
    }

    /// The mass that moves: the point's and that of as much of the medium.
    fn bulk(&self, radius: f32, medium: Medium, constants: &PhysicsConstants) -> f32 {
        (constants.medium_mass(medium) + self.mass_over_radius_cubed) * radius * radius * radius
    }

    /// What a step is tested against, by the tag's flags (0x5A5C3B): vehicles
    /// and scenery (`| 0x80 | 0x4200`), structure (`| 0x20`), the water's
    /// surface (`| 0x40`). `None`: nothing, so nothing is cast.
    fn surface_test(&self) -> Option<SurfaceTest> {
        let objects = if self.collides_with_objects { ObjectKinds::VEHICLES.union(ObjectKinds::SCENERY) } else { ObjectKinds::NONE };
        let test = SurfaceTest {
            structure: self.collides_with_structure,
            media: self.collides_with_water_surface,
            objects,
            layer: None,
            ignore: None,
            two_sided: false,
        };
        (test.structure || test.media || !objects.is_empty()).then_some(test)
    }

    /// `point_physics_postprocess` (Halo CE 0x5A5930, Halo 2 0x6C9D70, Halo 3
    /// 0x1405C4D50, ODST 0x14064B070, Reach 0x140646560, Halo 4 0x1406DFD50,
    /// Halo 2 Anniversary 0x1406DE440): turns the stored density and frictions,
    /// which are in the three fields already, into what a step reads.
    fn point_physics_postprocess(&mut self, density: f32, constants: &PhysicsConstants) {
        let buoyancy = |medium: f32| if self.no_gravity { 0.0 } else { 1.0 - 2.0 * density / (density + medium) };
        (self.air_buoyancy, self.water_buoyancy) = (buoyancy(constants.air_density), buoyancy(constants.water_density));
        self.mass_over_radius_cubed = density * MASS_OF_DENSITY;
        self.air_friction *= FRICTION_SCALE;
        self.water_friction *= FRICTION_SCALE;
    }
}

impl RuntimeTag for PointPhysicsDefinition {
    type Params = ();
    const LAYER: u8 = layer::LEAF;

    fn build(cx: &BuildContext<'_>, _: &()) -> Result<Self, TagLoadError> {
        let tag = cx.own()?;
        let root = tag.root();
        let set = |option: &str| root.has_flag("flags", option);
        let game = cx.game();
        let mut physics = Self {
            mass_over_radius_cubed: 0.0,
            air_buoyancy: 0.0,
            water_buoyancy: 0.0,
            air_friction: root.real("air friction"),
            water_friction: root.real("water friction"),
            surface_friction: root.real("surface friction"),
            elasticity: root.real("elasticity"),
            no_gravity: set("no gravity"),
            collides_with_structure: set("collides with structures"),
            // The later games' tags have no such option.
            collides_with_objects: game == Some(GameId::HaloCe) && set("flamethrower particle collision"),
            collides_with_water_surface: set("collides with water surface"),
            simple_wind: set("uses simple wind"),
            damped_wind: set("uses damped wind"),
        };
        let constants = game.map_or(&PhysicsConstants::LATER, PhysicsConstants::of);
        physics.point_physics_postprocess(root.real("density"), constants);
        Ok(physics)
    }

    fn heap_bytes(&self) -> usize {
        0
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

#[cfg(test)]
mod own_tests;
