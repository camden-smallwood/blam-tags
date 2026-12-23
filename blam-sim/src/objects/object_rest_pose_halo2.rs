//! What a parked vehicle lays over its base clip: its wheels on the ground,
//! and in Halo 2 the overlays of a vehicle that stands still. The rest of a
//! placed object's pose is [`object_rest_pose`](super::object_rest_pose).
//!
//! # Suspension
//!
//! From Halo 2 on the physics tick casts a ray for each element of the
//! graph's `vehicle suspension` from its marker down the full extension
//! (Halo 2 S `0xA369A0`) and keeps how far the wheel is pressed in as a byte;
//! the element's clip plays at that ratio (S `0xA3AB30`). A vehicle that
//! settled on the ground keeps its contact.
//!
//! # Halo 2's vehicle overlays
//!
//! `vehicles.cpp` (S `0xA3AB30`) lays them in this order, each at full weight
//! and at a ratio taken from the vehicle's state, which `vehicle_new` (S
//! `0xA3B520`) sets to zero:
//!
//! - six it looks up once per graph under the channel's mode, class and type
//!   (`animation_manager_get_overlay` S `0x747120`): `steering` at the
//!   vehicle's steering; `roll`, `throttle` and `velocity` at 0.5 + the value
//!   / 2 x its maximum; `ground_speed` and `ground_speed_rear` at the speed
//!   over the definition's maximum. The last name is inferred: string id
//!   `0x110000D5` has 17 characters, and the kit's warthog has an overlay
//!   called so;
//! - the suspension;
//! - the seat acceleration (S `0x7467B0`) at `clamp(0.5 x a + 0.5)` of the
//!   unit's smoothed acceleration (S `0x9EE010`).

use blam_tags::animation::graph::GraphSuspension;
use blam_tags::math::matrix_math::{transform_point, transform_vector};
use blam_tags::math::real_math::{dot, unit_or_unchanged};

use crate::animations::model_animations::{AnimationGraphChain, ClipRef};
use crate::effects::surroundings::StructureGround;
use crate::objects::object_definitions::ObjectModel;
use crate::objects::object_functions::names::FunctionName;
use crate::objects::object_rest_pose::{OverlayDrive, RestOverlay, resolved_rows};

/// The six of a vehicle at rest and the ratio each plays at.
const VEHICLE_OVERLAYS: [(&str, f32); 6] =
    [("steering", 0.0), ("roll", 0.5), ("throttle", 0.5), ("velocity", 0.5), ("ground_speed", 0.0), ("ground_speed_rear", 0.0)];

/// The seat acceleration of a unit at rest.
const SEAT_OVERLAYS: [(&str, f32); 3] = [("acc_front_back", 0.5), ("acc_left_right", 0.5), ("acc_up_down", 0.5)];

/// What Halo 2 lays over a vehicle at rest before its suspension.
pub(super) fn vehicle_overlays(chain: &AnimationGraphChain) -> Vec<RestOverlay> {
    fixed_overlays(chain, &VEHICLE_OVERLAYS)
}

/// What Halo 2 lays over a vehicle at rest after its suspension.
pub(super) fn seat_overlays(chain: &AnimationGraphChain) -> Vec<RestOverlay> {
    fixed_overlays(chain, &SEAT_OVERLAYS)
}

fn fixed_overlays(chain: &AnimationGraphChain, names: &[(&str, f32)]) -> Vec<RestOverlay> {
    names
        .iter()
        .filter_map(|&(name, ratio)| Some(fixed(chain.find_overlay(["combat", "unarmed", "any"], name)?, ratio)))
        .collect()
}

fn fixed(clip: ClipRef, ratio: f32) -> RestOverlay {
    RestOverlay { clip, drive: OverlayDrive::Fixed(ratio), weight: FunctionName::NONE }
}

/// The suspension of a vehicle that stands nowhere: every wheel hangs at its
/// full extension.
pub(super) fn hanging_suspension(chain: &AnimationGraphChain) -> Vec<RestOverlay> {
    suspensions(chain).into_iter().map(|(clip, _)| fixed(clip, 0.0)).collect()
}

/// The same resolved suspension slots for the hanging pose and ground
/// settling, so each computed wheel ratio reaches the clip it drives.
fn suspensions(chain: &AnimationGraphChain) -> Vec<(ClipRef, &GraphSuspension)> {
    resolved_rows(
        chain,
        chain.merged_suspensions(),
        |graph| graph.suspensions.as_slice(),
        |suspension| &suspension.label,
        |suspension| suspension.animation,
    )
}

/// Ratio of each wheel on the ground under a vehicle placed by `transform`,
/// for the [`OverlayDrive::Fixed`] of the same clip. `model` has the markers
/// the rays start at, in the default pose.
pub fn rest_suspension(chain: &AnimationGraphChain, model: &ObjectModel, transform: &[f32; 12], ground: &StructureGround<'_>) -> Vec<(ClipRef, f32)> {
    suspensions(chain).into_iter().map(|(clip, suspension)| (clip, wheel_ratio(suspension, model, transform, ground))).collect()
}

/// One wheel (Halo 2 S `0xA369A0`): the ray starts at the first marker of its
/// name, moved along the vehicle's up by the mass point offset, and goes down
/// the full extension. A model without the marker keeps `vehicle_new`'s 0.
fn wheel_ratio(suspension: &GraphSuspension, model: &ObjectModel, transform: &[f32; 12], ground: &StructureGround<'_>) -> f32 {
    let marker = model.markers.iter().find(|marker| !suspension.marker.is_empty() && marker.group.eq_ignore_ascii_case(&suspension.marker));
    let Some(marker) = marker else { return 0.0 };
    let up = unit_or_unchanged(transform_vector(transform, [0.0, 0.0, 1.0]));
    let at = transform_point(transform, [marker.frame[9], marker.frame[10], marker.frame[11]]);
    let start: [f32; 3] = std::array::from_fn(|axis| at[axis] + up[axis] * suspension.mass_point_offset);
    let step = up.map(|axis| -axis * suspension.full_extension);
    let ratio = match ground.hit_point(start, step) {
        Some(point) => {
            let length_squared = dot(step, step);
            let along = dot(std::array::from_fn(|axis| point[axis] - start[axis]), step);
            pressed_in(if length_squared > 0.0 { along / length_squared } else { 0.0 }, suspension.full_extension, suspension.full_compression)
        }
        // A ray that starts inside the structure meets nothing and reads as
        // pressed in all the way (`collision_test_point` S `0x5CCED0`): its
        // start is in no cluster, where the vehicle itself is in one.
        None => {
            let origin = [transform[9], transform[10], transform[11]];
            let inside = ground.cluster(start).is_none() && ground.cluster(origin).is_some();
            if inside { 1.0 } else { 0.0 }
        }
    };
    as_byte(ratio)
}

/// How far a wheel is pressed in whose ray hit the ground at the share `along`
/// of its length: 1 at the full compression, 0 at the full extension. Equal
/// depths read 0.
fn pressed_in(along: f32, full_extension: f32, full_compression: f32) -> f32 {
    let span = full_extension - full_compression;
    if span.abs() <= f32::EPSILON {
        return 0.0;
    }
    (1.0 - (along * full_extension - full_compression) / span).clamp(0.0, 1.0)
}

/// `ratio` as the vehicle keeps it: the largest byte not past it
/// (`real_to_byte` S `0x586960`), read back over 255 (S `0xA3AB30`).
fn as_byte(ratio: f32) -> f32 {
    f32::from((ratio * 255.0) as u8) / 255.0
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use blam_tags::animation::graph::AnimationId;
    use blam_tags::game::GameId;

    use super::*;
    use crate::objects::object_definitions::ModelMarker;
    use crate::physics::collision_bsp::tests::floor;
    use crate::physics::collisions::{BspCollision, LevelCollision};
    use crate::scenario::scenario_constants::BspMask;

    /// A hit at the full compression reads 1, at the full extension 0,
    /// halfway between 0.5; past either end it stops.
    #[test]
    fn a_wheel_is_pressed_in_by_the_ground() {
        assert!((pressed_in(0.2, 1.0, 0.2) - 1.0).abs() < 1e-6);
        assert!(pressed_in(1.0, 1.0, 0.2).abs() < 1e-6);
        assert!((pressed_in(0.6, 1.0, 0.2) - 0.5).abs() < 1e-6);
        assert_eq!(pressed_in(0.0, 1.0, 0.2), 1.0);
        assert_eq!(pressed_in(0.5, 0.3, 0.3), 0.0, "equal depths");
        assert_eq!(as_byte(0.5), 127.0 / 255.0);
        assert_eq!(as_byte(1.0), 1.0);
    }

    /// The ray starts at the marker, placed by the vehicle and moved up by
    /// the mass point offset, and goes down the full extension. A marker the
    /// model lacks and a floor out of reach read 0.
    #[test]
    fn a_wheels_ray_starts_at_its_marker() {
        let frame = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.25, 0.25, 0.125];
        let marker = ModelMarker { group: "lf_wheel".to_owned(), region: None, permutation: None, node: 0, frame, local: frame };
        let model = ObjectModel { markers: vec![marker], ..ObjectModel::default() };
        let wheel = |marker: &str| GraphSuspension {
            label: "wheel".to_owned(),
            animation: AnimationId { graph: -1, index: 0 },
            function: String::new(),
            marker: marker.to_owned(),
            contact_marker: String::new(),
            mass_point_offset: 0.25,
            full_extension: 1.0,
            full_compression: 0.0,
        };
        let mut collision = LevelCollision::new();
        collision.insert(2, Arc::new(BspCollision { structure: Arc::new(floor()), leaf_clusters: Arc::from([0]), ..BspCollision::default() }));
        let ground = StructureGround::new(&collision, BspMask::EMPTY.with(2), Some(GameId::Halo2));

        // At (0.25, 0.25, 0.125), the marker and offset put the
        // start at (0.5, 0.5, 0.5), halfway up the wheel's travel.
        let mut transform = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.25, 0.25, 0.125];
        assert_eq!(wheel_ratio(&wheel("LF_WHEEL"), &model, &transform, &ground), 127.0 / 255.0);
        assert_eq!(wheel_ratio(&wheel("no_marker"), &model, &transform, &ground), 0.0);
        let inactive = StructureGround::new(&collision, BspMask::EMPTY, Some(GameId::Halo2));
        assert_eq!(wheel_ratio(&wheel("lf_wheel"), &model, &transform, &inactive), 0.0);
        transform[11] = 1.0;
        assert_eq!(wheel_ratio(&wheel("lf_wheel"), &model, &transform, &ground), 0.0);

        // The vehicle is in a cluster but the wheel starts inside solid.
        transform[11] = 0.125;
        let inside = GraphSuspension { mass_point_offset: -0.5, ..wheel("lf_wheel") };
        assert_eq!(wheel_ratio(&inside, &model, &transform, &ground), 1.0);
        assert_eq!(wheel_ratio(&inside, &model, &transform, &inactive), 0.0);
    }
}
