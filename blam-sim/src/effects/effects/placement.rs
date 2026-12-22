//! Where a part sits: its marker, rotation and frame.

use crate::effects::effects::{
    MOST_MARKERS, MarkerFrame, ObjectEffect, RELOCATED_PART_MARKER, REPLACE, WORLD_AXES, part_location, vector_axes,
};
use crate::game::game_rules::SimRules;
use crate::objects::object_lights_reach::{placed_markers, world_frame};
use crate::objects::object_placement::LevelObjects;
use crate::render::render_view::{PartFollow, PlacementTurn};
use blam_tags::TagStruct;
use blam_tags::math::matrix_math::{IDENTITY_TRANSFORM, transform_point, transform_vector};
use blam_tags::math::real_math::unit_or_unchanged;

pub fn marker_name(holder: TagStruct<'_>, field: &str) -> String {
    holder
        .read_string_id(field)
        .or_else(|| holder.read_string(field))
        .unwrap_or_default()
}

/// `matrix4x3_rotation_from_angles` at no roll: forward, left and up.
pub fn part_rotation(yaw: f32, pitch: f32) -> [[f32; 3]; 3] {
    let (sin_yaw, cos_yaw) = yaw.sin_cos();
    let (sin_pitch, cos_pitch) = pitch.sin_cos();
    [
        [cos_pitch * cos_yaw, sin_yaw, sin_pitch * cos_yaw],
        [-cos_pitch * sin_yaw, cos_yaw, -sin_pitch * sin_yaw],
        [-sin_pitch, 0.0, cos_pitch],
    ]
}

/// `effect_get_part_to_node`: a part's own frame within its location's.
pub fn part_frame(
    location: &MarkerFrame,
    offset: [f32; 3],
    yaw: f32,
    pitch: f32,
) -> MarkerFrame {
    let of_location = |vector: [f32; 3]| -> [f32; 3] {
        std::array::from_fn(|axis| (0..3).map(|at| location.axes[at][axis] * vector[at]).sum())
    };
    let moved = of_location(offset);
    MarkerFrame {
        axes: part_rotation(yaw, pitch).map(of_location),
        position: std::array::from_fn(|axis| location.position[axis] + moved[axis]),
        node: location.node,
        bind: None,
    }
}

/// The offset and turn `part_frame` wants, from the tag.
pub fn read_part_placement(
    part: TagStruct<'_>,
) -> ([f32; 3], f32, f32) {
    let offset = part.read_point3d("relative offset");
    let angles = part.read_euler2d("relative orientation (yaw, pitch)");
    ([offset.x, offset.y, offset.z], angles.yaw, angles.pitch)
}

/// Where a part of an effect asks to sit.
#[derive(Debug, Clone, PartialEq)]
pub struct PartPlace {
    /// Its location's `marker name`; an empty one places nothing.
    pub marker: String,
    /// Its `relative offset` and `relative orientation (yaw, pitch)` on its
    /// location (`effect_get_part_to_node`).
    pub placement: ([f32; 3], f32, f32),
    /// Its effect's `use parent position but world orientation`.
    pub world_oriented: bool,
}

impl PartPlace {
    /// `part`'s, of the effect with `locations`; none for a part its game
    /// deletes for want of a location ([`part_location`]).
    pub fn read(effect: TagStruct<'_>, locations: &[TagStruct<'_>], part: TagStruct<'_>, rules: &SimRules) -> Option<Self> {
        let marker = match part_location(locations, part, rules.particles.relocates_unplaced_parts)? {
            Ok(location) => marker_name(location, "marker name"),
            Err(()) => RELOCATED_PART_MARKER.to_owned(),
        };
        Some(Self { marker, placement: read_part_placement(part), world_oriented: ObjectEffect::world_oriented(effect) })
    }

    /// Its frames in the world on object `index` of a level's `objects`, its
    /// effect attached at `attachment_marker`, by `rules` (the game's):
    /// laid out as every effect part is in the object's space (its location a
    /// marker, or one of the effect's world vectors, `effect_new_looping`,
    /// halo3.dll 0x18014D0B8; on world axes when world-oriented,
    /// `effect_get_node_matrix` 0x180154CE0; then its own offset and turn),
    /// then put in the world through the object's placement by the shared
    /// rule ([`PartFollow::placed_by`]). One for each marker its location
    /// names, 16 at most; none when no marker answers, but for `root`, the
    /// object's own origin (`effect_build_locations`, halo3.dll 0x1803005F0).
    pub fn level_frames(&self, objects: &LevelObjects, index: usize, attachment_marker: &str, rules: &SimRules) -> Vec<MarkerFrame> {
        let name = if self.marker.eq_ignore_ascii_case(REPLACE) { attachment_marker } else { self.marker.as_str() };
        let Some(object) = objects.objects.get(index).filter(|_| !name.is_empty()) else { return Vec::new() };
        let effect = ObjectEffect {
            path: String::new(),
            marker: attachment_marker.to_owned(),
            scale_by: String::new(),
            secondary_by: String::new(),
            change_color: None,
            once: false,
            vectors: rules.effect_vectors,
            vectors_at_origin: rules.effect_vectors_at_origin,
            vector_up_in_world: rules.effect_vector_up_in_world,
            offset: 0.0,
        };
        let locations: Vec<MarkerFrame> = match effect.vector(name) {
            Some(direction) => vec![MarkerFrame { axes: vector_axes(direction), ..MarkerFrame::ORIGIN }],
            None => {
                let model = object.model.and_then(|model| objects.models.get(model as usize));
                placed_markers(model, &object.permutations, &IDENTITY_TRANSFORM, name, MOST_MARKERS).iter().map(|marker| world_frame(marker).0).collect()
            }
        };
        let to_world = &object.transform;
        let (offset, yaw, pitch) = self.placement;
        locations
            .into_iter()
            .map(|location| {
                // The level's markers carry no node binds: a world-oriented part keeps
                // its place and the world's axes (`EffectPart::placed`'s unanchored form).
                let (location, follow) = if self.world_oriented {
                    (MarkerFrame { axes: WORLD_AXES, ..location }, PartFollow::World { anchor: None })
                } else {
                    (location, effect.location_follow(name))
                };
                let part = part_frame(&location, offset, yaw, pitch);
                let (position, axes) = match follow.placed_by(&PlacementTurn::of(to_world)) {
                    Some(placed) => (placed.point(part.position), part.axes.map(|axis| placed.direction(axis))),
                    None => (part.position, part.axes),
                };
                MarkerFrame {
                    position: transform_point(to_world, position),
                    axes: axes.map(|axis| unit_or_unchanged(transform_vector(to_world, axis))),
                    ..MarkerFrame::ORIGIN
                }
            })
            .collect()
    }
}
