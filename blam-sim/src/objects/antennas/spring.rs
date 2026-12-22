//! One spring per posed antenna, shared by every view.

use blam_tags::math::real_math::{minus, nonzero_unit, plus, scaled};

use super::AntennaSpring;
use crate::effects::surroundings::{Surroundings, WindUse};
use crate::physics::point_physics::{Medium, PhysicsConstants, PointPhysicsDefinition};

/// The radius `antenna_update` (the 360's 0x82C93390) gives the far end's
/// `point_physics_update`, also used for Halo CE flag points.
pub const POINT_RADIUS: f32 = 0.02;
/// How far `antenna_update_attachment` (the 360's 0x82C93898) lets its marker
/// move along any axis in a tick before it carries both ends along.
pub const TELEPORT: f32 = 1.0;

pub(crate) fn step_point(
    physics: &PointPhysicsDefinition, place: &mut [f32; 3], velocity: &mut [f32; 3],
    around: &dyn Surroundings, constants: &PhysicsConstants, time: f64, dt: f32,
) {
    let medium = around.medium(*place);
    let current = match medium {
        Medium::Air => around.wind(*place, time, WindUse { simple: physics.simple_wind, damped: physics.damped_wind }),
        Medium::Water => around.current(*place),
    };
    physics.update(place, velocity, POINT_RADIUS, medium, current, around, constants, dt);
}

pub(super) struct Tip {
    attach: [f32; 3],
    pub(super) place: [f32; 3],
    velocity: [f32; 3],
}

impl Tip {
    pub(super) fn at_rest(marker: [f32; 3], forward: [f32; 3], spring: &AntennaSpring) -> Self {
        Self { attach: marker, place: plus(marker, scaled(forward, spring.length)), velocity: [0.0; 3] }
    }

    pub(super) fn step(&mut self, marker: [f32; 3], forward: [f32; 3], spring: &AntennaSpring, around: &dyn Surroundings, constants: &PhysicsConstants, dt: f32) {
        let moved = minus(marker, self.attach);
        if moved.iter().any(|axis| axis.abs() > TELEPORT) {
            self.place = plus(self.place, moved);
        }
        self.attach = marker;
        let mut place = self.place;
        if let Some(physics) = &spring.physics {
            let medium = around.medium(place);
            let current = match medium {
                // Halo 3 0x1409FC260 applies point physics here; its
                // procedural cloth/leaf force is not part of this update.
                Medium::Air => [0.0; 3],
                Medium::Water => around.current(place),
            };
            physics.update(&mut place, &mut self.velocity, POINT_RADIUS, medium, current, around, constants, dt);
        }
        let out = nonzero_unit(minus(place, marker)).unwrap_or(forward);
        let pull = spring.strength;
        let offset = plus(scaled(out, 1.0 - pull), scaled(forward, pull));
        place = plus(marker, scaled(offset, spring.length));
        self.velocity = scaled(minus(place, self.place), dt.recip());
        self.place = place;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::game::GameId;
    use crate::effects::surroundings::GridSurroundings;

    #[test]
    fn a_small_marker_move_leaves_lag_but_a_teleport_carries_the_tip() {
        let spring = AntennaSpring { strength: 0.1, length: 0.4, physics: None };
        let forward = [0.0, 0.0, 1.0];
        let around = GridSurroundings::default();
        let constants = PhysicsConstants::of(GameId::HaloReach);
        let mut moves = Tip::at_rest([0.0; 3], forward, &spring);
        moves.step([0.5, 0.0, 0.0], forward, &spring, &around, constants, 1.0 / 60.0);
        assert!(moves.place[0] < 0.5);

        let mut jumps = Tip::at_rest([0.0; 3], forward, &spring);
        jumps.step([2.0, 0.0, 0.0], forward, &spring, &around, constants, 1.0 / 60.0);
        assert_eq!(jumps.place, [2.0, 0.0, 0.4]);
    }
}
