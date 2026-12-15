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
//!
//! **When the graph has no clip for the unit** (G-H2d, read in MCC Sapien):
//! the per-tick update (S `0xA2E070`) asks `unit_animation_set_mode_state`
//! (S `0xA2C8D0`) for the resting seat with class, type and state
//! `default`; the channel's `set_mode_state` (S `0x748A10`) fills each
//! `default` from the channel (S `0x747DC0`: an unset seat reads `combat`,
//! an unset class `unarmed`, an unset type `any`, an unset state `idle`;
//! a type the graph maps to a class takes that class) and searches the
//! graph (S `0x6889D0`) along `animation_search_path_iterator` (S
//! `0x7CB820`): eight steps over (mode, class, type), each `any` in turn in
//! the order type, class, mode ([`halo2_animation_search_path`]), a step
//! asking for `any` again skipped, the first step whose type entry holds
//! the state winning. Nothing found: `set_mode_state` returns false and
//! leaves the channel as it was; a placed unit's channel was emptied by
//! `reset_graph` (S `0x7487A0`, whose own `combat:unarmed:any:idle` search
//! fails the same way), so the unit keeps **no animation: its default
//! pose**. There is no further fallback (the `idle` retry, flag 2, and the
//! existence test, flag 4, are not asked by the tick's call, flags `0x401`).
//! The kit's live elites and grunts do not take this path: both graphs
//! have `combat:unarmed:any` with an `idle` action. No clip in either graph
//! is called `combat:unarmed:idle` (`[inferred]` from the elite tag's
//! import log, the slot names `combat:sword:idle`), but the search goes by
//! the slot, not by the clip's name, so
//! an unarmed one holds that clip's first frame ([`halo2_rest_search`];
//! `tests/halo2_rest_search.rs`). An earlier reading (G-H2c, G-H2d) that
//! said they keep the default pose was never run against the kit, and it
//! was wrong.
//!
//! **Vehicles** are units: the same search, and no kit vehicle graph has an
//! idle on that path (turrets' `combat:fixed:idle` needs a weapon of class
//! `fixed`), so the base channel stays empty: default pose. Over it the
//! vehicle's overlays run (`vehicles.cpp` S `0xA3AB30`), each at a ratio
//! from the vehicle's state, which `vehicle_new` (S `0xA3B520`) zeroes:
//! `steering` at the vehicle's steering (+932, zeroed), the angular-velocity
//! and velocity overlays at `0.5 + v/2·max` (0.5 at rest), the two others at
//! their value over the definition's maximum (0 at rest), and each
//! `suspension` at its byte (+992), which the physics tick (S `0xA369A0`)
//! sets from a ray from the suspension marker down the definition's length
//! against the level (a still vehicle settled on the ground reads its
//! contact). The overlays' names, their ratios at rest (steering 0, roll,
//! throttle and velocity 0.5, the two ground speeds 0, each suspension its
//! byte over 255, then the seat acceleration overlays `acc_front_back`,
//! `acc_left_right`, `acc_up_down` at 0.5) and the suspension ray's rule
//! are read in G-H2f and applied by the GL preview's level view
//! (`next::games::halo2::rest_pose::vehicle_rest_skinning`), which casts
//! the rays against the level's structure; this module only finds the
//! (absent) base clip.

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
        .filter(|f| f.field_type() == blam_tags::tag_files::tag_fields::TagFieldType::Struct)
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

/// The (mode, class, type) steps `animation_search_path_iterator` walks (S
/// `0x7CB820`): a three-bit counter whose bit 0 asks `any` for the type, bit
/// 1 for the class and bit 2 for the mode, from 0 to 7; a step asking `any`
/// for a value that already is `any` is skipped.
pub fn halo2_animation_search_path(mode: &str, class: &str, kind: &str) -> Vec<(String, String, String)> {
    (0..8u8)
        .filter(|step| !((step & 4 != 0 && mode == ANY) || (step & 2 != 0 && class == ANY) || (step & 1 != 0 && kind == ANY)))
        .map(|step| {
            let pick = |bit: u8, value: &str| if step & bit != 0 { ANY.to_owned() } else { value.to_owned() };
            (pick(4, mode), pick(2, class), pick(1, kind))
        })
        .collect()
}

/// One `mode:class:type` entry of a Halo 2 animation graph and its actions'
/// labels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Halo2GraphEntry {
    pub mode: String,
    pub class: String,
    pub kind: String,
    pub actions: Vec<String>,
}

/// A graph root's `modes` (under `content`, wherever it sits): every
/// mode, class and type with its actions' labels.
pub fn halo2_graph_entries(root: TagStruct<'_>) -> Vec<Halo2GraphEntry> {
    fn label(s: &TagStruct<'_>) -> String {
        s.read_string_id("label").unwrap_or_default()
    }
    let mut out = Vec::new();
    let Some(holder) = holder(root, "modes", 0) else { return out };
    let Some(modes) = holder.field("modes").and_then(|f| f.as_block()) else { return out };
    for mode in modes.iter() {
        let Some(classes) = mode.field("weapon class").and_then(|f| f.as_block()) else { continue };
        for class in classes.iter() {
            let Some(kinds) = class.field("weapon type").and_then(|f| f.as_block()) else { continue };
            for kind in kinds.iter() {
                let actions = kind.field("actions").and_then(|f| f.as_block()).map(|b| b.iter().map(|e| label(&e)).collect()).unwrap_or_default();
                out.push(Halo2GraphEntry { mode: label(&mode), class: label(&class), kind: label(&kind), actions });
            }
        }
    }
    out
}

/// The graph's search (S `0x6889D0` over [`halo2_animation_search_path`]):
/// the first step whose entry has an action labelled `action`. `None`
/// leaves the unit's channel empty (module doc): its default pose.
pub fn halo2_rest_search(entries: &[Halo2GraphEntry], mode: &str, class: &str, kind: &str, action: &str) -> Option<(String, String, String)> {
    halo2_animation_search_path(mode, class, kind)
        .into_iter()
        .find(|(m, c, k)| entries.iter().any(|e| e.mode == *m && e.class == *c && e.kind == *k && e.actions.iter().any(|a| a == action)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The iterator's order: type, class, both, then the same under `any`
    /// mode; `any` already asked is skipped (the control: a full path has
    /// all eight).
    #[test]
    fn the_search_path_relaxes_type_class_then_mode() {
        let path = halo2_animation_search_path("combat", "rifle", "ar");
        let names: Vec<String> = path.iter().map(|(m, c, k)| format!("{m}:{c}:{k}")).collect();
        assert_eq!(
            names,
            ["combat:rifle:ar", "combat:rifle:any", "combat:any:ar", "combat:any:any", "any:rifle:ar", "any:rifle:any", "any:any:ar", "any:any:any"]
        );
        let unarmed = halo2_animation_search_path("combat", "unarmed", "any");
        assert_eq!(unarmed.len(), 4, "{unarmed:?}");
        assert_eq!(unarmed[1], ("combat".to_owned(), "any".to_owned(), "any".to_owned()));
    }

    /// A graph with an idle only for rifles finds nothing for an unarmed
    /// unit (default pose); the control: a rifle finds `combat:rifle:any`.
    #[test]
    fn a_class_without_idle_finds_nothing() {
        let entry = |mode: &str, class: &str, actions: &[&str]| Halo2GraphEntry {
            mode: mode.to_owned(),
            class: class.to_owned(),
            kind: "any".to_owned(),
            actions: actions.iter().map(|a| (*a).to_owned()).collect(),
        };
        let graph = [entry("combat", "rifle", &["idle"]), entry("combat", "unarmed", &["mortal_wound"])];
        assert_eq!(halo2_rest_search(&graph, "combat", "unarmed", "any", "idle"), None);
        assert_eq!(halo2_rest_search(&graph, "combat", "rifle", "ar", "idle"), Some(("combat".to_owned(), "rifle".to_owned(), "any".to_owned())));
        let with_any = [entry("any", "any", &["idle"])];
        assert!(halo2_rest_search(&with_any, "combat", "unarmed", "any", "idle").is_some(), "the last step reaches any:any:any");
    }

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
