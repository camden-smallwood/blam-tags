//! An object's water ripple parts: the `render_water_ripple` (`rwrd`) parts
//! of its attached effects, at their markers.
//!
//! Halo 3's `event_generate_part` (halo3.dll 0x180154288, case `rwrd`; Ares
//! `effects.cpp:6428-6447`) makes nothing to draw: it tests a 0.01 sphere
//! 0.025 below the part's origin against the water volumes
//! (`water_physics_test_sphere`), takes the point straight up by the found
//! surface distance, and when a player's camera is within 40 units of it
//! (`active_user_close_to_point_not_deterministic`) adds an interaction
//! event with the part's ripple (`game_interation_event_add`). The parts are
//! made as any part is: once as their event enters its duration, and every
//! tick of it under `make every tick` (`event_generate_parts`). The level
//! view turns them into ripples (`next::games::halo3::ripples`).

use crate::objects::object_markers::MarkerFrame;
use crate::render::render_view::{PartFollow, PlacementTurn};
use crate::models::render_model_markers::RenderModelPreviewMarker;
use crate::effects::effects::EffectTimes;
use crate::effects::effects::for_each_attached_part;
use crate::effects::effects::part_frame;
use crate::effects::effects::read_part_placement;
use crate::tag_files::tag_fields::has_flag;
use crate::tag_files::tag_loader::TagLoader;
use std::sync::Arc;

/// `_effect_part_definition_make_every_tick_bit`, by its option's name.
const EVERY_TICK: &str = "make every tick";

/// One ripple part at one marker of the object its effect is attached to.
#[derive(Debug, Clone)]
pub struct Gen3RippleAt {
    pub node: usize,
    /// The part's origin in the object's space at rest.
    pub position: [f32; 3],
    pub follow: PartFollow,
    /// The attachment's `primary scale`, which decides whether it starts.
    pub scale_by: String,
    /// The `render_water_ripple` tag.
    pub path: String,
    /// `make every tick`: made each tick of its event's duration, not only
    /// as it enters it.
    pub every_tick: bool,
    pub times: Arc<EffectTimes>,
    pub event: usize,
}

impl Gen3RippleAt {
    /// Its origin in the object's space, at rest.
    pub fn origin(&self) -> [f32; 3] {
        self.follow.place(self.node, self.position, None)
    }

    pub fn scale_name(&self) -> &str {
        &self.scale_by
    }

    /// Itself on an object placed with `turn`, if it kept the world's axes
    /// when its effect was made ([`PartFollow::placed_by`]); none if it
    /// turns with its object.
    pub fn placed_by(&self, turn: &PlacementTurn) -> Option<Self> {
        let placed = self.follow.placed_by(turn)?;
        Some(Self { position: placed.point(self.position), ..self.clone() })
    }

    /// Whether the event makes it in the step `(from, to]` of the effect's
    /// clock: its event begins in it, or under `make every tick` the event
    /// is in its duration at `to`.
    pub fn made_within(&self, from: f32, to: f32) -> bool {
        if self.every_tick {
            return self.times.age(self.event, to).is_some();
        }
        self.times.begins_within(self.event, from, to).is_some()
    }
}

/// The ripple parts an object's attached effects run, one at each marker of
/// a location.
pub fn read_h3_ripples(
    reader: &dyn TagLoader,
    object: &blam_tags::TagFile,
    markers: &[RenderModelPreviewMarker],
    frame: impl Fn(&RenderModelPreviewMarker) -> (MarkerFrame, usize),
) -> Vec<Gen3RippleAt> {
    let mut ripples = Vec::new();
    let ripple_group = u32::from_be_bytes(*b"rwrd");
    for_each_attached_part(reader, object, |part| {
        if part.group != ripple_group {
            return;
        }
        let (offset, yaw, pitch) = read_part_placement(part.part);
        let every_tick = has_flag(part.part, "flags", EVERY_TICK);
        for marker in &part.effect.locations(markers, &part.marker, &frame) {
            let (place, node) = frame(marker);
            let (place, node, follow) = part.placed(place, node);
            let place = part_frame(&place, offset, yaw, pitch);
            ripples.push(Gen3RippleAt {
                node,
                position: place.position,
                follow,
                scale_by: part.effect.scale_by.clone(),
                path: part.path.clone(),
                every_tick,
                times: Arc::clone(&part.times),
                event: part.event,
            });
        }
    });
    ripples
}
