//! Tests of `crate::physics::point_physics`.

use super::*;
use crate::effects::surroundings::{SurroundingLight, WindUse};
use crate::objects::light_locations::{LightListing, LightSearch};
use crate::structures::structure_bsp_constants::ClusterReference;

const CE: PhysicsConstants = PhysicsConstants::HALO1;

/// One endless plane: a point's distance from it is `normal · point - height`,
/// and it is met from in front. `media`: it is the surface of a water.
#[derive(Debug)]
struct Plane {
    normal: [f32; 3],
    height: f32,
    media: bool,
}

impl Plane {
    fn floor(height: f32) -> Self {
        Self { normal: [0.0, 0.0, 1.0], height, media: false }
    }
}

impl Surroundings for Plane {
    fn first_hit(&self, from: [f32; 3], step: [f32; 3], test: &SurfaceTest) -> Option<SurfaceHit> {
        if !(if self.media { test.media } else { test.structure }) {
            return None;
        }
        let at = dot(from, self.normal) - self.height;
        let along = dot(step, self.normal);
        if at < 0.0 || along >= 0.0 || at + along > 0.0 {
            return None;
        }
        let t = at / -along;
        Some(SurfaceHit {
            point: std::array::from_fn(|axis| from[axis] + step[axis] * t),
            normal: self.normal,
            distance: t * dot(step, step).sqrt(),
            bsp: None,
            instance: None,
            object: None,
            surface: 0,
            triangle: None,
            weights: [0.0; 3],
            material: None,
            media: self.media,
        })
    }
    fn medium(&self, _: [f32; 3]) -> Medium {
        Medium::Air
    }
    fn current(&self, _: [f32; 3]) -> [f32; 3] {
        [0.0; 3]
    }
    fn wind(&self, _: [f32; 3], _: f64, _: WindUse) -> [f32; 3] {
        [0.0; 3]
    }
    fn cluster(&self, _: [f32; 3]) -> Option<ClusterReference> {
        None
    }
    fn light(&self, _: [f32; 3]) -> SurroundingLight {
        SurroundingLight { diffuse: [1.0; 3], ambient: [1.0; 3], probe: [[0.0; 4]; 10], intensity: None, color: None }
    }
    fn sheltered(&self, _: [f32; 3], _: f32) -> bool {
        false
    }
    fn light_listing(&self, _: &LightSearch) -> Option<LightListing> {
        None
    }
}

/// Weightless, half of everything lost at a hit.
fn bouncy() -> PointPhysicsDefinition {
    PointPhysicsDefinition {
        mass_over_radius_cubed: 1.0,
        air_buoyancy: 0.0,
        water_buoyancy: 0.0,
        air_friction: 0.0,
        water_friction: 0.0,
        surface_friction: 0.5,
        elasticity: 0.5,
        no_gravity: true,
        collides_with_structure: true,
        collides_with_objects: false,
        collides_with_water_surface: false,
        simple_wind: false,
        damped_wind: false,
    }
}

/// What the load step makes of a stored density and two stored frictions.
fn loaded(density: f32, air_friction: f32, water_friction: f32) -> PointPhysicsDefinition {
    let mut physics = PointPhysicsDefinition { air_friction, water_friction, no_gravity: false, collides_with_structure: false, ..bouncy() };
    physics.point_physics_postprocess(density, &CE);
    physics
}

fn step(physics: &PointPhysicsDefinition, place: &mut [f32; 3], velocity: &mut [f32; 3], around: &Plane) -> PointStep {
    physics.update(place, velocity, 0.01, Medium::Air, [0.0; 3], around, &CE, 1.0 / 30.0)
}

#[test]
fn a_point_on_the_floor_bounces_by_its_elasticity() {
    let (mut place, mut velocity) = ([0.0, 0.0, 0.1], [2.0, 0.0, -6.0]);
    let done = step(&bouncy(), &mut place, &mut velocity, &Plane::floor(0.0));
    assert!(done.died && done.rested, "structure that faces up");
    assert!((velocity[2] - 3.0).abs() < 1e-4, "{velocity:?}");
    assert!((velocity[0] - 1.0).abs() < 1e-4, "{velocity:?}");
    assert!(place[2] >= 0.0);
}

/// A wall facing -x turns a point going +x back by the elasticity and keeps the
/// friction's share along it; nothing rests on it. Without `collides with
/// structures` the point goes through.
#[test]
fn a_wall_splits_the_velocity_on_its_normal() {
    let wall = Plane { normal: [-1.0, 0.0, 0.0], height: 0.0, media: false };
    let (mut place, mut velocity) = ([-0.05, 0.0, 0.0], [3.0, 1.0, 0.0]);
    let done = step(&bouncy(), &mut place, &mut velocity, &wall);
    assert!((velocity[0] + 1.5).abs() < 1e-4 && (velocity[1] - 0.5).abs() < 1e-4, "bounced back: {velocity:?}");
    assert!(place[0] <= 0.0, "kept on its side: {place:?}");
    assert!(done.died && !done.rested);

    let ghost = PointPhysicsDefinition { collides_with_structure: false, ..bouncy() };
    let (mut place, mut velocity) = ([-0.05, 0.0, 0.0], [3.0, 1.0, 0.0]);
    let done = step(&ghost, &mut place, &mut velocity, &wall);
    assert!(done.hit.is_none() && !done.died);
    assert!(place[0] > 0.0 && velocity[0] == 3.0, "through the wall: {place:?} {velocity:?}");
}

/// The water's surface turns a point back like any other, but kills nothing,
/// and only a tag that asks for it meets it.
#[test]
fn waters_surface_bounces_and_does_not_kill() {
    let water = Plane { media: true, ..Plane::floor(0.0) };
    let floats = PointPhysicsDefinition { collides_with_structure: false, collides_with_water_surface: true, ..bouncy() };
    let (mut place, mut velocity) = ([0.0, 0.0, 0.1], [0.0, 0.0, -6.0]);
    let done = step(&floats, &mut place, &mut velocity, &water);
    assert!(done.hit.is_some_and(|hit| hit.media) && done.rested && !done.died);
    assert!(velocity[2] > 0.0);
    let (mut place, mut velocity) = ([0.0, 0.0, 0.1], [0.0, 0.0, -6.0]);
    assert!(step(&bouncy(), &mut place, &mut velocity, &water).hit.is_none());
}

/// Halo CE pulls at 3.2087 units per second squared, the later games at 4.1713.
#[test]
fn a_heavy_point_falls_with_its_games_gravity() {
    for (game, gravity) in [(GameId::HaloCe, 3.208_7), (GameId::Halo2, 4.171_26), (GameId::HaloReach, 4.171_26)] {
        let (mut place, mut velocity) = ([0.0; 3], [0.0; 3]);
        let steel = loaded(7.7, 0.0, 0.0);
        for _ in 0..30 {
            steel.update(&mut place, &mut velocity, 0.1, Medium::Air, [0.0; 3], &Plane::floor(-100.0), PhysicsConstants::of(game), 1.0 / 30.0);
        }
        assert!((velocity[2] + gravity).abs() < 0.002, "{game:?}: {velocity:?}");
    }
}

/// Friction takes a point along with what flows around it, not to a halt.
#[test]
fn friction_pulls_toward_the_current() {
    let smoke = PointPhysicsDefinition { no_gravity: true, ..loaded(0.0011, 0.01, 0.01) };
    let (mut place, mut velocity) = ([0.0; 3], [0.0; 3]);
    for _ in 0..600 {
        smoke.update(&mut place, &mut velocity, 0.5, Medium::Air, [1.5, -0.5, 0.0], &Plane::floor(-100.0), &CE, 1.0 / 30.0);
    }
    assert!((velocity[0] - 1.5).abs() < 0.01 && (velocity[1] + 0.5).abs() < 0.01, "{velocity:?}");
    assert!(place[0] > 0.0);
}

/// Debris sinks through water at the speed at which the friction holds what is
/// left of its weight, and in air falls on.
#[test]
fn a_point_settles_in_water_at_its_terminal_speed() {
    let chip = loaded(2.0, 0.001, 1.0);
    let radius = 0.03;
    let settle = |medium: Medium| {
        let (mut place, mut velocity) = ([0.0; 3], [0.0; 3]);
        for _ in 0..3000 {
            chip.update(&mut place, &mut velocity, radius, medium, [0.0; 3], &Plane::floor(-1.0e9), &CE, 1.0 / 30.0);
        }
        -velocity[2]
    };
    // The force: a third of its weight, for the water carries the rest, over the
    // mass of the chip and its water; the friction goes by the area.
    let expected = CE.gravity / 3.0 * chip.bulk(radius, Medium::Water, &CE) / (chip.water_friction * radius * radius);
    let in_water = settle(Medium::Water);
    assert!((in_water / expected - 1.0).abs() < 0.05, "{in_water} of {expected}");
    assert!(settle(Medium::Air) > 10.0 * in_water);
}

/// The flags of a blend stay the first's, the values go over.
#[test]
fn a_blend_keeps_the_first_ones_flags() {
    let (a, b) = (loaded(1.0, 0.1, 0.2), PointPhysicsDefinition { collides_with_structure: true, ..loaded(3.0, 0.3, 0.4) });
    let half = a.lerp(&b, 0.5);
    assert!((half.mass_over_radius_cubed / loaded(2.0, 0.0, 0.0).mass_over_radius_cubed - 1.0).abs() < 1e-5);
    assert!((half.water_friction - 3000.0).abs() < 0.1);
    assert!(!half.collides_with_structure);
}

/// What is lighter than the air around it rises, what is heavier falls, and a
/// tag flagged `no gravity` neither rises nor falls: the buoyancy
/// `point_physics_postprocess` makes of the density.
#[test]
fn smoke_lighter_than_air_rises_and_what_is_heavier_falls() {
    let rise = |density: f32, no_gravity: bool| {
        let mut physics = PointPhysicsDefinition { no_gravity, collides_with_structure: false, ..bouncy() };
        physics.point_physics_postprocess(density, &CE);
        let (mut place, mut velocity) = ([0.0; 3], [0.0; 3]);
        for _ in 0..30 {
            physics.update(&mut place, &mut velocity, 0.05, Medium::Air, [0.0; 3], &Plane::floor(-100.0), &CE, 1.0 / 30.0);
        }
        place[2]
    };
    assert!(rise(CE.air_density * 0.5, false) > 0.0);
    assert!(rise(1.0, false) < 0.0);
    assert_eq!(rise(CE.air_density * 0.5, true), 0.0);
}
