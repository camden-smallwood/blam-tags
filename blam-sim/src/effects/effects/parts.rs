//! An effect's parts: which run, for whom, and what each makes.

use crate::tag_files::tag_loader::TagLoader;
use crate::effects::effects::events::{NO_NODE, WORLD_AXES};
use crate::effects::effects::object::{ObjectEffect, object_effects};
use crate::effects::effects::times::{
    AIR, ANYWHERE, DISABLED, EffectTimes, ONLY_FIRST_PERSON, ONLY_NONVIOLENT, PART_SCALE,
};
use crate::effects::effects::{MarkerFrame, elements, has_flag};
use crate::render::render_view::PartFollow;
use blam_tags::{TagFieldData, TagFile, TagStruct};
use std::sync::Arc;

/// An event's part on an attachment's effect.
pub struct EffectPart<'a> {
    pub effect: &'a ObjectEffect,
    pub part: TagStruct<'a>,
    pub group: u32,
    pub path: String,
    /// The marker its location resolves to, by name.
    pub marker: String,
    /// `secondary location (beams)`, by name.
    pub secondary_marker: Option<String>,
    /// `use parent position but world orientation`, of its effect.
    pub world_oriented: bool,
    /// `never attached to object`: it stays where it began.
    pub unattached: bool,
    /// `A scales values` takes in the attachment's scale.
    pub scaled: bool,
    /// `B scales values` does, for the secondary scale.
    pub b_scaled: bool,
    pub times: Arc<EffectTimes>,
    /// Which of the effect's events it belongs to.
    pub event: usize,
}

/// Whether `event_generate_parts` makes a part on an object in third person:
/// out of the water, and not asked to be nonviolent.
pub fn part_runs(part: TagStruct<'_>) -> bool {
    part_runs_by(part, "create in", part_violence(part))
}

/// Where a part keeps its violence mode. Halo 2 names both of its part's
/// settings `create in`, and the second is the violence (`halo2_tag_test`
/// 0x515FC0 reads the part's second short). Only where there is no `violence
/// mode`: an ordinal that misses falls back to the first `create in`.
pub fn part_violence(part: TagStruct<'_>) -> &'static str {
    if part.field("violence mode").is_some() {
        "violence mode"
    } else {
        "create in#1"
    }
}

/// `part_runs`, for parts and particle systems, which name these two apart.
/// Each is a field path, so a `#ordinal` picks one of two of a name.
pub fn part_runs_by(
    part: TagStruct<'_>,
    environment: &str,
    violence: &str,
) -> bool {
    let named = |path: &str| match part.field_path(path).and_then(|field| field.value()) {
        Some(
            TagFieldData::CharEnum { name, .. }
            | TagFieldData::ShortEnum { name, .. }
            | TagFieldData::LongEnum { name, .. },
        ) => name.map_or_else(String::new, |name| {
            blam_tags::option_display_name(&name).into_owned()
        }),
        _ => String::new(),
    };
    let environment = named(environment);
    matches!(environment.as_str(), "" | ANYWHERE | AIR)
        && named(violence) != ONLY_NONVIOLENT
        && named("camera mode") != ONLY_FIRST_PERSON
        && !part_disabled(part)
}

/// [`part_runs_by`] without the `disabled for debugging` scrub: what the
/// game's run checks before it draws for a part or system
/// (`effect_allowed_by_environment`, the disposition and camera mode), which
/// Halo 3's still do for a disabled one (`event_create_particle_systems`
/// draws its seed before `c_particle_system::create` refuses it).
pub fn allowed_by(part: TagStruct<'_>, environment: &str, violence: &str) -> bool {
    let named = |path: &str| match part.field_path(path).and_then(|field| field.value()) {
        Some(
            TagFieldData::CharEnum { name, .. }
            | TagFieldData::ShortEnum { name, .. }
            | TagFieldData::LongEnum { name, .. },
        ) => name.map_or_else(String::new, |name| {
            blam_tags::option_display_name(&name).into_owned()
        }),
        _ => String::new(),
    };
    matches!(named(environment).as_str(), "" | ANYWHERE | AIR)
        && named(violence) != ONLY_NONVIOLENT
        && named("camera mode") != ONLY_FIRST_PERSON
}

/// `disabled for debugging`, which the cache build's `s_effect_scrubber::scrub`
/// drops.
pub fn part_disabled(part: TagStruct<'_>) -> bool {
    has_flag(part, "flags", DISABLED)
}

/// A `cheap_particle_emitter` part's group.
pub const CHEAP_PARTICLE_EMITTER: u32 = u32::from_be_bytes(*b"cpem");

/// Whether a part of `group` is made, given whether it passes `part_runs`
/// (`generated`: environment, violence, camera and the scrub) and whether it
/// is `disabled`. Reach's `effects_submit_cheap_attachments` (the 360's
/// 0x82EA9570) submits a cheap particle part on its location and tag alone,
/// so only the scrubber's drop keeps one out.
pub fn part_made(group: u32, generated: bool, disabled: bool) -> bool {
    if group == CHEAP_PARTICLE_EMITTER {
        !disabled
    } else {
        generated
    }
}

/// Whether the effect part `part`, of `group`, is made: [`part_made`] on
/// what the part says. One place, for every reader of an effect's parts.
pub fn part_is_made(part: TagStruct<'_>, group: u32) -> bool {
    part_made(group, part_runs(part), part_disabled(part))
}

/// One effect an object attaches, held open: its root, its locations, its
/// events' times and whether it keeps world orientation, as every walk of
/// its parts and particle systems reads them.
pub struct OpenEffect<'a> {
    pub effect: &'a ObjectEffect,
    pub root: TagStruct<'a>,
    pub locations: Vec<TagStruct<'a>>,
    pub times: Arc<EffectTimes>,
    /// `use parent position but world orientation`.
    pub world_oriented: bool,
    /// Its game's scrubber deletes `disabled for debugging` events
    /// (`crate::effects::effects::times::effect_events`).
    pub scrubbed: bool,
    /// Its game's scrubber moves a part with no location ([`part_location`]).
    pub relocates: bool,
}

impl<'a> OpenEffect<'a> {
    /// Its events as its game keeps them, each with its index.
    pub fn events(&self) -> impl Iterator<Item = (usize, TagStruct<'a>)> {
        crate::effects::effects::times::effect_events(self.root, self.scrubbed).into_iter().enumerate()
    }

    /// The location an element's `field` names, if it names one.
    pub fn location(&self, element: TagStruct<'_>, field: &str) -> Option<TagStruct<'a>> {
        let at = usize::try_from(element.read_block_index(field)).ok()?;
        self.locations.get(at).copied()
    }
}

/// The marker name Reach's scrubber gives a part whose location is missing or
/// blank: it moves the part to the effect's first location named `up`
/// (string id 237), adding one where there is none (MCC tool.exe
/// `scrub_event_parts` 0x140DD62C0).
pub const RELOCATED_PART_MARKER: &str = "up";

/// Where a part's `location` puts it, as its game's postprocess leaves it:
/// `Ok` its location; `Err(())` Reach's scrubber (`relocates`) moved it to
/// [`RELOCATED_PART_MARKER`]; none where the location is missing and the
/// part is not moved (Halo 3's `effect_validate_event_parts`, MCC tool.exe
/// 0x140A82B20, deletes it).
pub fn part_location<'a>(
    locations: &[TagStruct<'a>],
    part: TagStruct<'_>,
    relocates: bool,
) -> Option<Result<TagStruct<'a>, ()>> {
    let location = usize::try_from(part.read_block_index("location")).ok().and_then(|at| locations.get(at).copied());
    match location {
        Some(location) if !(relocates && crate::effects::effects::placement::marker_name(location, "marker name").is_empty()) => Some(Ok(location)),
        _ if relocates => Some(Err(())),
        _ => None,
    }
}

/// Every effect `object` attaches that loads, held open.
pub fn for_each_attached_effect(
    reader: &dyn TagLoader,
    object: &TagFile,
    mut visit: impl for<'a> FnMut(&OpenEffect<'a>),
) {
    for object_effect in object_effects(reader, object) {
        let Ok(effect) = reader.load(&object_effect.path, "effect", *b"effe") else {
            continue;
        };
        let root = effect.root();
        let rules = reader.rules().particles;
        let baked = rules.bakes_event_durations;
        let mut times = object_effect.times_of(root, baked, rules.scrubs_disabled);
        if rules.rolls_event_times {
            let seed = crate::effects::effects::times::effect_seed(root, &object_effect.path);
            // The scrub's object groups are Reach's hierarchy's, for every game.
            let is_a = |group, ancestor| reader.group_is_a(blam_tags::game::GameId::HaloReach, group, ancestor);
            times = times.rolled_by(root, seed, baked, crate::effects::effects::times::Scrub::of(&rules), &is_a);
        }
        visit(&OpenEffect {
            effect: &object_effect,
            root,
            locations: elements(root, "locations"),
            times: Arc::new(times),
            world_oriented: ObjectEffect::world_oriented(root),
            scrubbed: rules.scrubs_disabled,
            relocates: rules.relocates_unplaced_parts,
        });
    }
}

/// Every part of every effect `object` attaches, with its effect held open.
pub fn for_each_attached_part(
    reader: &dyn TagLoader,
    object: &TagFile,
    mut visit: impl for<'a> FnMut(EffectPart<'a>),
) {
    for_each_attached_effect(reader, object, |open| {
        let object_effect = open.effect;
        for (at, event) in open.events() {
            for part in elements(event, "parts") {
                let Some((group, path)) = part.read_tag_ref_with_group("type") else {
                    continue;
                };
                let location = part_location(&open.locations, part, open.relocates);
                let made = part_is_made(part, group);
                let (false, Some(location), true) = (path.is_empty(), location, made) else {
                    continue;
                };
                let marker = match location {
                    Ok(location) => object_effect.marker_of(location),
                    Err(()) => RELOCATED_PART_MARKER.to_owned(),
                };
                let secondary_marker = open
                    .location(part, "secondary location (beams)")
                    .map(|at| object_effect.marker_of(at));
                let unattached = has_flag(part, "flags", "never attached to object");
                let scaled = has_flag(part, "A scales values", PART_SCALE);
                let b_scaled = has_flag(part, "B scales values", PART_SCALE);
                visit(EffectPart {
                    effect: object_effect,
                    part,
                    group,
                    path,
                    marker,
                    secondary_marker,
                    world_oriented: open.world_oriented,
                    unattached,
                    scaled,
                    b_scaled,
                    times: Arc::clone(&open.times),
                    event: at,
                });
            }
        }
    });
}

impl EffectPart<'_> {
    /// Where a marker puts this part: its frame, the node it follows and how
    /// it follows it. A `use parent position but world orientation` part
    /// whose marker carries its node's bind ([`MarkerFrame::unturned`], a
    /// Reach object's own) is laid out as `effect_get_part_to_world` (Reach
    /// 0x82ea9258) lays it: the node's origin with no turn, times the
    /// location's node-local frame. One without (an attached object's
    /// markers, mapped rigidly onto the parent's node) keeps the posed marker
    /// place on world axes.
    pub fn placed(
        &self,
        place: MarkerFrame,
        node: usize,
    ) -> (MarkerFrame, usize, PartFollow) {
        self.placed_on(place, node, &self.marker)
    }

    /// [`Self::placed`] at a location named `marker`: its `secondary
    /// location (beams)` as well as its own, which the effect builds the
    /// same way (`effect_build_locations` makes every location of it).
    pub fn placed_on(
        &self,
        place: MarkerFrame,
        node: usize,
        marker: &str,
    ) -> (MarkerFrame, usize, PartFollow) {
        let node = if self.unattached { NO_NODE } else { node };
        if !self.world_oriented {
            return (place, node, self.effect.location_follow(marker));
        }
        match place.unturned() {
            Some((unturned, anchor)) => (
                unturned,
                node,
                PartFollow::World {
                    anchor: Some(anchor),
                },
            ),
            None => (
                MarkerFrame {
                    axes: WORLD_AXES,
                    ..place
                },
                node,
                PartFollow::World { anchor: None },
            ),
        }
    }
}
