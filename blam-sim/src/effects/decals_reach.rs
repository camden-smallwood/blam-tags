//! What Halo: Reach's effects ask of the decal pool
//! ([`effect_decals_reach`](crate::structures::effect_decals_reach)): a
//! `decal_system` part, once at each marker of its location as its event begins
//! (Reach MCC Sapien 0x1405CB480, 0x1405CA510). Neither a distance nor a chance
//! keeps one out.
//!
//! - **Where to** (0x1405CC6C0). Along the location's forward, or straight down
//!   under `face down regardless of location (decals)` (0x1405C06E0), at a speed
//!   within `velocity bounds` and turned within `velocity cone angle`. The cast
//!   takes the direction alone (0x1404FAAD0): the speed says nothing of its
//!   reach, and without one the direction is the forward itself.
//! - **What is in the way** (0x1404FECF0). The cast meets objects too, all but
//!   the effect's own, and a hit on one makes no decal (0x1404FAD90).
//!
//! `[deviation]` the rolls come from a stream of the part's own, as Halo 2's do,
//! and the axis of the cone from two rolls: the game takes one of 1026 stored
//! directions (0x1404634F0).

use blam_tags::game::GameId;
use blam_tags::math::real_math::checked_unit;

use super::decals_halo2::decal_velocity;
use crate::effects::effect_world::{DecalRequest, WorldStep};
use crate::effects::effects::definition::{EffectPart, EffectPartKind, PartFacing, PartScales};
use crate::effects::surroundings::{SurfaceTest, Surroundings};
use crate::math::random_math::Random;
use crate::objects::object_placement::{ObjectIndex, ObjectKinds};
use crate::structures::structure_runtime_decals::DECAL_CAST_BACK;

/// A direction nearer to straight up or down than this takes another up
/// (0x1404FB8C0).
const UPRIGHT: f32 = 0.9999;

pub(crate) fn request_decals_reach(cx: &WorldStep<'_>, out: &mut Vec<DecalRequest>) {
    if cx.states.objects().game != GameId::HaloReach {
        return;
    }
    for onset in cx.started.onsets() {
        for at in cx.started.parts_at(onset) {
            let EffectPartKind::Decal(decal) = &at.part.kind else { continue };
            let now = cx.started.now(&at, cx.states);
            let frame = now.frame;
            let origin = [frame[9], frame[10], frame[11]];
            let time_bits = onset.at.to_bits();
            let mut random = Random::seeded(&[at.run.times.seed(), at.key.slot, time_bits as u32, (time_bits >> 32) as u32]);
            let scale = now.scales.map(|scale| scale.or_zero());
            let direction = PartThrow::of(at.part).direction(&mut random, scale, [frame[0], frame[1], frame[2]]);
            out.push(DecalRequest {
                decal: decal.clone(),
                origin,
                direction,
                up: up_of(direction),
                scale: 1.0,
                seed: random.0,
                bsp: None,
                time: onset.at,
                owner: at.run.owner,
                priority: at.part.priority,
                object_ahead: object_ahead(cx.around, origin, direction, at.run.owner),
            });
        }
    }
}

/// What a part says of where its decal goes.
#[derive(Debug, Clone, Copy, Default)]
struct PartThrow {
    face: PartFacing,
    /// `velocity bounds`.
    velocity: [f32; 2],
    /// `velocity cone angle`, radians.
    cone: f32,
    scales: [PartScales; 2],
}

impl PartThrow {
    fn of(part: &EffectPart) -> Self {
        Self { face: part.place.face, velocity: part.velocity, cone: part.cone_angle, scales: [part.scales_a, part.scales_b] }
    }

    /// A unit vector; one that has no length is x (0x1404FBACC). `forward` is
    /// the location's.
    fn direction(&self, random: &mut Random, scale: [f32; 2], forward: [f32; 3]) -> [f32; 3] {
        let forward = match self.face {
            PartFacing::Location => forward,
            PartFacing::Down => [0.0, 0.0, -1.0],
            PartFacing::Up => [0.0, 0.0, 1.0],
        };
        let velocity = if self.velocity == [0.0; 2] {
            forward
        } else {
            decal_velocity(random, self.velocity, self.cone, self.scales, scale, forward)
        };
        checked_unit(velocity).unwrap_or([1.0, 0.0, 0.0])
    }
}

fn up_of(direction: [f32; 3]) -> [f32; 3] {
    if direction[2].abs() > UPRIGHT { [0.0, 1.0, 0.0] } else { [0.0, 0.0, 1.0] }
}

/// How far along the decal's cast the first object is, as a part of its length,
/// which is one world unit.
fn object_ahead(around: &dyn Surroundings, origin: [f32; 3], direction: [f32; 3], owner: Option<ObjectIndex>) -> Option<f32> {
    let from = std::array::from_fn(|axis| origin[axis] - DECAL_CAST_BACK * direction[axis]);
    let test = SurfaceTest { structure: false, media: false, objects: ObjectKinds(u32::MAX), layer: None, ignore: owner, two_sided: false };
    around.first_hit(from, direction, &test).map(|hit| hit.distance)
}

#[cfg(test)]
mod tests {
    use super::*;

    const FORWARD: [f32; 3] = [0.0, 1.0, 0.0];

    /// Without a velocity a part draws nothing, not even its cone, and points
    /// where its location does, or down when it asks.
    #[test]
    fn a_part_without_a_velocity_points_ahead() {
        let mut random = Random(7);
        let still = PartThrow { cone: 0.5, ..PartThrow::default() };
        assert_eq!(still.direction(&mut random, [1.0; 2], FORWARD), FORWARD);
        assert_eq!(random, Random(7));
        let down = PartThrow { face: PartFacing::Down, ..still };
        assert_eq!(down.direction(&mut random, [1.0; 2], FORWARD), [0.0, 0.0, -1.0]);
    }

    /// The speed is not the length of the cast, and the cone turns it no
    /// further than it says.
    #[test]
    fn a_throw_keeps_its_direction_alone() {
        let thrown = PartThrow { velocity: [0.5, 4.0], ..PartThrow::default() };
        assert_eq!(thrown.direction(&mut Random(7), [1.0; 2], FORWARD), FORWARD);
        let coned = PartThrow { cone: 0.3, ..thrown };
        let mut random = Random(7);
        let directions: Vec<_> = (0..200).map(|_| coned.direction(&mut random, [1.0; 2], FORWARD)).collect();
        assert!(directions.iter().all(|direction| direction[1] >= 0.3f32.cos() - 1.0e-4));
        assert!(directions.iter().any(|direction| direction[1] < 0.2f32.cos()), "some turn far");
    }

    #[test]
    fn a_cast_straight_down_takes_another_up() {
        assert_eq!(up_of([0.0, 0.0, -1.0]), [0.0, 1.0, 0.0]);
        assert_eq!(up_of(FORWARD), [0.0, 0.0, 1.0]);
    }
}
