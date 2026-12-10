//! Halo 2 objects at rest: the animation, and the frame of it, a placed
//! object holds in a still level with no scripts running (package G-H2c).
//! Read in the 2003 symbolled build (`halo2tagdebug.xbe`, "X" below) and
//! checked against MCC Sapien (`sapien.exe`, "S") where the MCC function was
//! found; no Ares counterpart (Halo 2 is the earlier engine).
//!
//! - **Units** (bipeds, vehicles). `unit_new` (X `0x80240`; S `0x9EC4A0`)
//!   gives the unit no clip: S stores `combat` (string id `0x6000086`) as the
//!   unit's resting seat (unit +0x158) and sets seat, class, type and state
//!   to `default` (S `0xA2C8A0` → `unit_animation_set_mode_state`
//!   `0xA2C8D0`, which with all four `default` looks nothing up). X sets the
//!   seat `stand`, which no kit graph has. Then `unit_add_initial_weapons`
//!   (X, from `unit_new`) arms it from the definition's `weapons` block. The
//!   animation comes from the per-tick update (`unit_animation_update`
//!   chain, S `0xA2E070`): the seat is the resting `combat`, the class and
//!   type the held weapon's (`unarmed` with none), the state `idle` while
//!   nothing moves it. Sapien ticks the world (5-h2 §B4: `machine_update`
//!   runs), so a placed unit loops `combat:<class>:<type>:idle`; the still
//!   view holds its first frame. The clip is found by the graph's search
//!   (mode, class, type, falling back to `any`), which the caller owns.
//! - **Dead units.** `unit_place` (X `0x7DE20`) on the placement's `dead`
//!   flag kills the unit (`unit_animation_ping_or_kill`) and, when the death
//!   left it in `landing_dead`, sets that clip's frame to `frame count − 4`
//!   (0 when shorter), clipped to the clip (`clip_frame_time_and_warn`).
//!   The MCC `unit_place` was not read `[X only]`.
//! - **Scenery.** `scenery_new` (X `0x24C2B0`) calls `scenery_animation_idle`
//!   (X `0x24C150`): the graph's animation named `idle`, from its start.
//!   Scenery without one keeps its default pose. `scenery_place` (MCC tag
//!   test `0x901670`, G-H2b) sets nothing more `[MCC scenery_new not read]`.
//! - **Devices.** `device_place` sets the position directly to the group's
//!   value (2-h2 §10) and the position channel plays the graph's
//!   `device:position` at that playback ratio, `1 − position` when the
//!   placement is `position reversed`; the frame is `ratio × (frame count −
//!   1)` (Ares `c_model_animation::get_frame_position_from_playback_ratio`,
//!   `devices.cpp` `device_update`; the Halo 2 binding is `[inferred: same as
//!   Ares]`). The power channel (`power` overlay) is not applied.
//!
//! Everything else (weapons, equipment, crates, creatures, sound scenery)
//! keeps its default pose.

use blam_tags::TagStruct;

use crate::geometry::geometry_sampling::read_tag;
use crate::objects::object_placement::ObjectType;
use crate::scenario::scenario::Placement;
use crate::structures::structures::tag_ref_field;
use crate::tag_files::{TagProvider, TagRef};

/// The seat a unit nobody controls rests in (`unit_new`, S `0x9EC8F8`).
pub const RESTING_MODE: &str = "combat";
/// The class of a unit holding nothing.
pub const UNARMED: &str = "unarmed";
/// What every level of a graph's search falls back on.
pub const ANY: &str = "any";
/// The state a still unit is in, and the animation `scenery_animation_idle`
/// names.
pub const IDLE: &str = "idle";
/// The state a unit placed dead ends in (`unit_place`'s `landing-dead`, the
/// MCC graphs' `landing_dead`).
pub const LANDING_DEAD: &str = "landing_dead";
/// A device's position animation.
pub const DEVICE_POSITION: &str = "device:position";
/// `unit_place`: a dead unit's clip stands this many frames before its end.
pub const DEAD_FRAMES_FROM_END: u16 = 4;

/// Which animation an object holds at rest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Halo2RestClip {
    /// A unit's action, found by the graph's `mode:class:type` search for a
    /// slot labelled `action`.
    UnitAction { mode: String, class: String, kind: String, action: &'static str },
    /// The animation of this name.
    Named(&'static str),
}

/// Where in the clip the object rests.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Halo2RestFrame {
    First,
    /// A playback ratio, 0 at the first frame and 1 at the last.
    Ratio(f32),
    /// This many frames before the clip's frame count, not below 0.
    FromEnd(u16),
}

impl Halo2RestFrame {
    /// The frame position in a clip of `frame_count` frames, within
    /// `0..=frame_count − 1`.
    pub fn frame(self, frame_count: usize) -> f32 {
        let last = frame_count.saturating_sub(1) as f32;
        match self {
            Halo2RestFrame::First => 0.0,
            Halo2RestFrame::Ratio(ratio) => (ratio * last).clamp(0.0, last),
            Halo2RestFrame::FromEnd(frames) => (frame_count as f32 - f32::from(frames)).clamp(0.0, last),
        }
    }
}

/// An object's rest pose: the clip and the frame of it.
#[derive(Debug, Clone, PartialEq)]
pub struct Halo2RestPose {
    pub clip: Halo2RestClip,
    pub frame: Halo2RestFrame,
}

impl Halo2RestPose {
    /// A key two placements with the same pose share (for caching a posed
    /// mesh): the clip and the frame rule, the ratio to 1/1000.
    pub fn key(&self) -> String {
        let clip = match &self.clip {
            Halo2RestClip::UnitAction { mode, class, kind, action } => format!("{mode}:{class}:{kind}:{action}"),
            Halo2RestClip::Named(name) => (*name).to_owned(),
        };
        let frame = match self.frame {
            Halo2RestFrame::First => "first".to_owned(),
            Halo2RestFrame::Ratio(ratio) => format!("ratio {}", (ratio * 1000.0).round() as i32),
            Halo2RestFrame::FromEnd(frames) => format!("end-{frames}"),
        };
        format!("{clip}@{frame}")
    }
}

/// The weapon `unit_add_initial_weapons` puts in a unit's hand: its `weapon
/// class` and `weapon name` (the graph's class and type).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Halo2UnitWeapon {
    pub class: String,
    pub kind: String,
}

/// A device's rest values for its pose.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Halo2DeviceRest {
    /// The position group's value at placement (2-h2 §10).
    pub position: f32,
    /// The placement's `position reversed`.
    pub reversed: bool,
}

/// The rest pose of an object of `kind` (see the module doc): `dead` is the
/// placement's flag, `device` a device's rest values, `weapon` a unit's
/// initial weapon. `None` keeps the default pose.
pub fn halo2_rest_pose(kind: ObjectType, dead: bool, device: Option<Halo2DeviceRest>, weapon: Option<&Halo2UnitWeapon>) -> Option<Halo2RestPose> {
    match kind {
        ObjectType::Biped | ObjectType::Vehicle => {
            let (class, weapon_kind) = match weapon.filter(|w| !w.class.is_empty()) {
                Some(w) => (w.class.clone(), if w.kind.is_empty() { ANY.to_owned() } else { w.kind.clone() }),
                None => (UNARMED.to_owned(), ANY.to_owned()),
            };
            let (action, frame) = if dead { (LANDING_DEAD, Halo2RestFrame::FromEnd(DEAD_FRAMES_FROM_END)) } else { (IDLE, Halo2RestFrame::First) };
            Some(Halo2RestPose { clip: Halo2RestClip::UnitAction { mode: RESTING_MODE.to_owned(), class, kind: weapon_kind, action }, frame })
        }
        ObjectType::Scenery => Some(Halo2RestPose { clip: Halo2RestClip::Named(IDLE), frame: Halo2RestFrame::First }),
        ObjectType::Machine | ObjectType::Control | ObjectType::LightFixture => {
            let device = device?;
            let ratio = if device.reversed { 1.0 - device.position } else { device.position };
            Some(Halo2RestPose { clip: Halo2RestClip::Named(DEVICE_POSITION), frame: Halo2RestFrame::Ratio(ratio.clamp(0.0, 1.0)) })
        }
        _ => None,
    }
}

/// [`halo2_rest_pose`] for a placement: its type and `dead` flag, its device
/// data with `device_position` (`CreatedObject::device_position`).
pub fn halo2_placement_rest_pose(p: &Placement, device_position: Option<f32>, weapon: Option<&Halo2UnitWeapon>) -> Option<Halo2RestPose> {
    let device = match (&p.device, device_position) {
        (Some(d), Some(position)) => Some(Halo2DeviceRest { position, reversed: d.position_reversed }),
        _ => None,
    };
    halo2_rest_pose(p.kind, p.flags.dead, device, weapon)
}

/// The struct of `s` (or of its nested structs, depth first, not blocks)
/// holding a field named `name`.
fn holder<'a>(s: TagStruct<'a>, name: &str, depth: u32) -> Option<TagStruct<'a>> {
    if s.field(name).is_some() {
        return Some(s);
    }
    if depth >= 4 {
        return None;
    }
    s.fields()
        .filter(|f| f.field_type() == blam_tags::fields::TagFieldType::Struct)
        .filter_map(|f| f.as_struct())
        .find_map(|inner| holder(inner, name, depth + 1))
}

/// `unit_add_initial_weapons` (X, from `unit_new`): the first weapon of the
/// unit definition's `weapons` block, as its `weapon class` and `weapon
/// name`. `None` with no weapon (most units: 6 of the kit's bipeds have
/// one) or for a definition that will not read.
pub fn halo2_initial_weapon(p: &mut dyn TagProvider, definition: &TagRef, warnings: &mut Vec<String>) -> Option<Halo2UnitWeapon> {
    let weapon_ref = {
        let tag = read_tag(p, definition, warnings)?;
        let unit = holder(tag.root(), "seats", 0)?;
        let weapons = unit.field("weapons")?.as_block()?;
        weapons.iter().find_map(|element| tag_ref_field(&element, "weapon"))?
    };
    let weapon = read_tag(p, &weapon_ref, warnings)?;
    let class = holder(weapon.root(), "weapon class", 0)?.read_string_id("weapon class").unwrap_or_default();
    let kind = holder(weapon.root(), "weapon name", 0).and_then(|s| s.read_string_id("weapon name")).unwrap_or_default();
    Some(Halo2UnitWeapon { class, kind })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_fall_inside_the_clip() {
        assert_eq!(Halo2RestFrame::First.frame(30), 0.0);
        assert_eq!(Halo2RestFrame::Ratio(1.0).frame(31), 30.0);
        assert_eq!(Halo2RestFrame::Ratio(0.5).frame(31), 15.0);
        assert_eq!(Halo2RestFrame::Ratio(2.0).frame(31), 30.0, "clamped");
        assert_eq!(Halo2RestFrame::FromEnd(4).frame(37), 33.0);
        assert_eq!(Halo2RestFrame::FromEnd(4).frame(3), 0.0, "a short clip starts at 0");
        assert_eq!(Halo2RestFrame::FromEnd(4).frame(0), 0.0);
        // The control: a different rule lands elsewhere.
        assert_ne!(Halo2RestFrame::FromEnd(4).frame(37), Halo2RestFrame::First.frame(37));
    }

    #[test]
    fn units_idle_unarmed_unless_armed_or_dead() {
        let idle = halo2_rest_pose(ObjectType::Biped, false, None, None).unwrap();
        assert_eq!(
            idle.clip,
            Halo2RestClip::UnitAction { mode: "combat".into(), class: "unarmed".into(), kind: "any".into(), action: "idle" }
        );
        assert_eq!(idle.frame, Halo2RestFrame::First);
        let rifle = Halo2UnitWeapon { class: "rifle".into(), kind: "ar".into() };
        let armed = halo2_rest_pose(ObjectType::Biped, false, None, Some(&rifle)).unwrap();
        assert_ne!(armed.clip, idle.clip);
        assert_ne!(armed.key(), idle.key());
        let dead = halo2_rest_pose(ObjectType::Biped, true, None, None).unwrap();
        assert!(matches!(dead.clip, Halo2RestClip::UnitAction { action: "landing_dead", .. }));
        assert_eq!(dead.frame, Halo2RestFrame::FromEnd(4));
        assert!(halo2_rest_pose(ObjectType::Vehicle, false, None, None).is_some());
    }

    #[test]
    fn scenery_idles_devices_take_their_position_others_rest() {
        let scenery = halo2_rest_pose(ObjectType::Scenery, false, None, None).unwrap();
        assert_eq!(scenery.clip, Halo2RestClip::Named("idle"));
        let open = halo2_rest_pose(ObjectType::Machine, false, Some(Halo2DeviceRest { position: 1.0, reversed: false }), None).unwrap();
        assert_eq!(open.clip, Halo2RestClip::Named("device:position"));
        assert_eq!(open.frame, Halo2RestFrame::Ratio(1.0));
        let reversed = halo2_rest_pose(ObjectType::Machine, false, Some(Halo2DeviceRest { position: 1.0, reversed: true }), None).unwrap();
        assert_eq!(reversed.frame, Halo2RestFrame::Ratio(0.0));
        assert!(halo2_rest_pose(ObjectType::Machine, false, None, None).is_none(), "no device data: no pose");
        for kind in [ObjectType::Weapon, ObjectType::Equipment, ObjectType::Crate, ObjectType::SoundScenery] {
            assert!(halo2_rest_pose(kind, false, None, None).is_none(), "{kind:?}");
        }
    }
}
