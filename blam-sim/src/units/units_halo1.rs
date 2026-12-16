//! What a Halo CE object brings with it at spawn. A unit's weapons are objects
//! of their own: a tank's gun is not in its model. `unit_add_initial_weapons`
//! makes them, and `unit_ready_desired_weapon` hangs the first on a marker
//! the unit's animation graph names. Halo CE's units (Ares `units/units.cpp`;
//! the game's own functions named where they are followed).

use crate::tag_files::tag_fields::{elements, object_block, object_reference};
use blam_tags::{TagFile, TagStruct};

use crate::animations::animation_ik::weapon::attached_marker_frame;
use crate::animations::animation_ik::weapon::weapon_ik;
use crate::animations::animation_playback::PreviewAnimationEntry;
use crate::models::models::LoadedRenderModel;
use crate::models::render_model_markers::RenderModelPreviewMarker;
use crate::models::render_models::render_model_geometry;
use crate::models::render_models_merge::merge_attached;
use crate::objects::object_attachments::rename_region;
use crate::objects::object_functions::ChangeColors;
use crate::objects::object_functions::object_functions_halo1::CeObjectFunctions;
use crate::objects::object_functions::object_functions_halo1::read_ce_forced_permutation;
use crate::objects::object_functions::object_functions_halo1::read_ce_object_functions;
use crate::objects::object_functions::read_change_colors;
use crate::objects::object_markers::MarkerFrame;
use crate::tag_files::tag_loader::TagLoader;
use crate::units::units::WeaponOption;

/// The stance a unit nobody is driving stands in.
const RESTING_SEAT: &str = "stand";

/// An object hung off the one that was opened.
#[derive(Debug, Clone, Default)]
pub struct CeAttachedObject {
    pub name: String,
    /// The weapon's tag, and its markers where the hand holds them, on the
    /// hand's node, under its regions as the preview names them: what its
    /// attachments and widgets hang on.
    pub path: String,
    pub markers: Vec<RenderModelPreviewMarker>,
    /// Its own origin, where it is held: what a name it lacks finds.
    pub origin: crate::objects::object_markers_halo1::CeMarker,
    /// It has no model, so stays hidden (`object_set_visibility`), and
    /// `weapon_effect_new` plays its effects on the unit.
    pub hidden: bool,
    pub functions: Option<CeObjectFunctions>,
    pub change_colors: ChangeColors,
}

/// `weapon_class_animation_block` slots of the aiming screens.
const AIM_STILL: usize = 25;
const AIM_MOVE: usize = 26;
/// `unit_seat_animation_block` slot of the looking screen.
const LOOK: usize = 9;

/// Which aiming screen `unit_animation_state_get_aiming_screen_index` gives a
/// clip's state. The screens run on through an overlay, not an action.
fn aiming_screen_of(clip: &str) -> Option<usize> {
    let last = clip.rsplit(' ').next()?;
    match last.split('%').next()? {
        "idle" | "turn-left" | "turn-right" | "airborne" | "land-soft" | "land-hard" | "fire-1"
        | "fire-2" | "chamber-1" | "chamber-2" | "charged-1" | "charged-2" => Some(AIM_STILL),
        name if name.starts_with("move-")
            || name.starts_with("stunned-")
            || name.starts_with("slide-") =>
        {
            Some(AIM_MOVE)
        }
        _ => None,
    }
}

/// `aiming_screen_apply`'s frame for no yaw or pitch off the facing: screens
/// run right to left, then down to up.
fn resting_screen_frame(holder: TagStruct<'_>) -> usize {
    let count = |name: &str| holder.read_int_any(name).unwrap_or(0).max(0) as usize;
    let yaws = count("right frame count") + count("left frame count") + 1;
    count("right frame count") + count("down pitch frame count") * yaws
}

/// The screens over a clip for a unit aiming and looking straight ahead, in
/// the order `unit_preprocess_node_orientations` applies them, each as an
/// animation index and its frame.
pub fn resting_aim(
    graph: &TagFile,
    clip: &str,
) -> Vec<(usize, usize)> {
    let Some(screen) = aiming_screen_of(clip) else {
        return Vec::new();
    };
    let mut words = clip.split(' ');
    let (Some(seat_label), Some(class)) = (words.next(), words.next()) else {
        return Vec::new();
    };
    // As `weapon_hold`, the last seat and weapon that match stand, so the
    // screens come from the entry that holds the weapon: the last seat
    // with the weapon, or the last seat without one when none has it.
    let seats = elements(graph.root(), "UNITS");
    let is_seat = |seat: &&TagStruct<'_>| {
        seat.read_string("label")
            .is_some_and(|label| label.eq_ignore_ascii_case(seat_label))
    };
    let weapon_in = |seat| {
        elements(seat, "weapons").into_iter().rev().find(|weapon| {
            weapon
                .read_string("name")
                .is_some_and(|name| name.eq_ignore_ascii_case(class))
        })
    };
    let held = seats
        .iter()
        .rev()
        .filter(is_seat)
        .find_map(|seat| Some((*seat, weapon_in(*seat)?)));
    let (seat, weapon) = match held {
        Some((seat, weapon)) => (seat, Some(weapon)),
        None => match seats.iter().rev().find(is_seat) {
            Some(seat) => (*seat, None),
            None => return Vec::new(),
        },
    };
    let clip_at = |holder: TagStruct<'_>, slot: usize| {
        let entry = *elements(holder, "animations").get(slot)?;
        usize::try_from(entry.read_block_index("animation")).ok()
    };
    let aim =
        weapon.and_then(|weapon| Some((clip_at(weapon, screen)?, resting_screen_frame(weapon))));
    let look = clip_at(seat, LOOK).map(|look| (look, resting_screen_frame(seat)));
    aim.into_iter().chain(look).collect()
}

/// What the animations say of a held weapon.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WeaponHold {
    pub class: String,
    pub hand: String,
    pub grip: String,
    /// Marker on the unit, then the marker on the weapon it holds to.
    pub ik_points: Vec<(String, String)>,
}

/// A weapon a biped's animations can hold: the picker's row for it (its
/// class the `weapons` entry of the animations that holds it), and its label.
#[derive(Debug, Clone, PartialEq)]
pub struct CeEquippable {
    pub option: WeaponOption,
    /// The weapon's `label`, which the animations' weapon types name.
    pub label: String,
}

#[cfg(any(test, feature = "test-support"))]
impl CeEquippable {
    /// A weapon at `path` the biped can hold, for a test of the panel.
    pub fn for_test(path: &str) -> Self {
        Self {
            option: WeaponOption {
                path: path.to_owned(),
                name: path.to_owned(),
                class: String::new(),
            },
            label: String::new(),
        }
    }
}

/// What a biped can hold, and which clips the held weapon leaves out.
#[derive(Debug, Clone, Default)]
pub struct CeBipedWeapons {
    /// The kit's weapons it can hold: none until listed, which the picker
    /// asks for when first opened (the host's kit listing).
    pub equippable: Option<Vec<CeEquippable>>,
    pub hidden_clips: std::collections::BTreeSet<usize>,
}

/// The game's own name for holding nothing, an empty type label in the tags.
const UNARMED: &str = "unarmed";

fn type_matches(kind: TagStruct<'_>, weapon_label: &str) -> bool {
    kind.read_string("label").is_some_and(|label| {
        label.eq_ignore_ascii_case(weapon_label) || (label.is_empty() && weapon_label == UNARMED)
    })
}

/// `unit_set_or_test_seat_and_weapon_label`: every seat and weapon is tried
/// and the last that matches stands. An empty type label is for `unarmed`.
pub fn weapon_hold(graph: &TagFile, weapon_label: &str) -> Option<WeaponHold> {
    let mut found = None;
    for seat in elements(graph.root(), "UNITS") {
        if !seat
            .read_string("label")
            .is_some_and(|label| label.eq_ignore_ascii_case(RESTING_SEAT))
        {
            continue;
        }
        for weapon in elements(seat, "weapons") {
            if elements(weapon, "weapon types")
                .iter()
                .any(|kind| type_matches(*kind, weapon_label))
            {
                found = Some(WeaponHold {
                    class: weapon.read_string("name").unwrap_or_default(),
                    hand: weapon.read_string("hand marker").unwrap_or_default(),
                    grip: weapon.read_string("grip marker").unwrap_or_default(),
                    ik_points: elements(weapon, "ik points")
                        .iter()
                        .map(|point| {
                            (
                                point.read_string("marker").unwrap_or_default(),
                                point.read_string("attach to marker").unwrap_or_default(),
                            )
                        })
                        .collect(),
                });
            }
        }
    }
    found
}

/// Every clip a block of `animation` indices starts, with the permutations
/// hanging off each by `next animation`.
fn add_clips(holder: TagStruct<'_>, next: &[i16], clips: &mut std::collections::BTreeSet<usize>) {
    for entry in elements(holder, "animations") {
        let mut clip = usize::try_from(entry.read_block_index("animation")).ok();
        while let Some(index) = clip.filter(|index| *index < next.len()) {
            if !clips.insert(index) {
                break;
            }
            clip = usize::try_from(next[index]).ok();
        }
    }
}

/// Clips of weapons not held. Whatever no weapon names stays. A seat with
/// nothing for this weapon takes what `unit_enter_seat` does with no label:
/// the first type of the last weapon that has one.
fn hidden_clips(graph: &TagFile, weapon_label: &str) -> std::collections::BTreeSet<usize> {
    let next: Vec<i16> = elements(graph.root(), "animations")
        .iter()
        .map(|animation| animation.read_block_index("next animation"))
        .collect();
    let (mut held, mut other) = Default::default();
    for seat in elements(graph.root(), "UNITS") {
        let weapons = elements(seat, "weapons");
        let found = weapons
            .iter()
            .enumerate()
            .rev()
            .find_map(|(index, weapon)| {
                let kinds = elements(*weapon, "weapon types");
                let kind = kinds
                    .iter()
                    .position(|kind| type_matches(*kind, weapon_label))?;
                Some((index, kind))
            });
        let any = || {
            let has_types = |weapon: &TagStruct<'_>| !elements(*weapon, "weapon types").is_empty();
            Some((weapons.iter().rposition(has_types)?, 0))
        };
        let Some((held_weapon, held_kind)) = found.or_else(any) else {
            continue;
        };
        for (index, weapon) in weapons.iter().enumerate() {
            let set = if index == held_weapon {
                &mut held
            } else {
                &mut other
            };
            add_clips(*weapon, &next, set);
            for (kind_index, kind) in elements(*weapon, "weapon types").iter().enumerate() {
                let is_held = index == held_weapon && kind_index == held_kind;
                add_clips(*kind, &next, if is_held { &mut held } else { &mut other });
            }
        }
    }
    other.difference(&held).copied().collect()
}

/// A biped's weapons, with `chosen` held: `known` is an earlier load's list,
/// or none, which leaves the weapons to the host's kit listing; `chosen` is
/// held either way. None for a biped with no animations, which holds
/// nothing.
pub fn biped_weapons(
    reader: &TagLoader,
    object: &TagFile,
    chosen: Option<&str>,
    known: Option<&[CeEquippable]>,
) -> Option<CeBipedWeapons> {
    let graph = object_reference(object, "animation graph")
        .and_then(|graph| reader.load(&graph, "model_animations", *b"antr").ok())?;
    let equippable = known.map(<[_]>::to_vec);
    // The held weapon's label: from the list, or, before one, its own tag.
    let label = chosen.and_then(|path| match &equippable {
        Some(listed) => listed
            .iter()
            .find(|weapon| weapon.option.path == path)
            .map(|weapon| weapon.label.clone()),
        None => reader
            .load(path, "weapon", *b"weap")
            .ok()?
            .root()
            .read_string("label"),
    });
    // With nothing held every clip stays.
    let hidden_clips = label.map_or_else(Default::default, |label| hidden_clips(&graph, &label));
    Some(CeBipedWeapons {
        equippable,
        hidden_clips,
    })
}

/// Once a Halo CE unit's clips are listed after a weapon change, the clip to
/// play for `clip` with the weapon at `held` in hand.
pub fn clip_after_listing(
    weapons: &CeBipedWeapons,
    clips: &[PreviewAnimationEntry],
    clip: &str,
    held: Option<&str>,
) -> Option<usize> {
    let held = weapons
        .equippable
        .iter()
        .flatten()
        .find(|weapon| Some(weapon.option.path.as_str()) == held);
    let class = held.map_or(UNARMED, |weapon| weapon.option.class.as_str());
    clip_after_weapon_change(clips, &weapons.hidden_clips, clip, class)
}

/// The clip to play after a weapon change: the same one if it is still shown,
/// or this weapon's idle in the same seat.
pub fn clip_after_weapon_change(
    clips: &[PreviewAnimationEntry],
    hidden: &std::collections::BTreeSet<usize>,
    clip: &str,
    class: &str,
) -> Option<usize> {
    let shown = |name: &str| {
        // A clip with permutations is named for its first, `idle%0`.
        let matches = |entry: &PreviewAnimationEntry| entry.name.split('%').next() == Some(name);
        (0..clips.len()).find(|index| matches(&clips[*index]) && !hidden.contains(index))
    };
    let seat = clip.split(' ').next()?;
    shown(clip.split('%').next()?).or_else(|| shown(&format!("{seat} {class} idle")))
}

/// The unit's first weapon, which it has ready, by path.
pub fn first_weapon(object: &TagFile) -> Option<String> {
    let weapons = object_block(object, "weapons")?
        .field("weapons")?
        .as_block()?;
    weapons
        .iter()
        .filter_map(|weapon| weapon.read_tag_ref_path("weapon"))
        .find(|path| !path.is_empty())
}

/// Hang the unit's ready weapon on it, returning the object that adds.
pub fn attach_ce_weapon(
    reader: &TagLoader,
    object: &TagFile,
    path: &str,
    preview: &mut LoadedRenderModel,
) -> Option<CeAttachedObject> {
    let weapon = reader.load(path, "weapon", *b"weap").ok()?;
    let name = blam_tags::paths::name(path).to_owned();
    // Its functions and change colors are Game Shaders' alone
    // ([`TagLoader::game_shaders`]).
    let game_shaders = reader.game_shaders();
    let attached_object = |markers, origin, hidden| CeAttachedObject {
        name: name.clone(),
        path: path.to_owned(),
        markers,
        origin,
        hidden,
        functions: game_shaders
            .then(|| read_ce_object_functions(&weapon))
            .flatten(),
        change_colors: if game_shaders {
            read_change_colors(&weapon)
        } else {
            Default::default()
        },
    };
    // `unit_ready_desired_weapon` hangs it on the unit's hand marker by its
    // grip, the pair the unit's animations name for its label.
    let label = weapon.root().read_string("label").unwrap_or_default();
    let hold = object_reference(object, "animation graph")
        .and_then(|graph| reader.load(&graph, "model_animations", *b"antr").ok())
        .and_then(|graph| weapon_hold(&graph, &label))
        .unwrap_or_default();
    let parent = MarkerFrame::find(&preview.markers, &hold.hand);
    let origin = RenderModelPreviewMarker {
        axes: MarkerFrame::ORIGIN.axes,
        ..Default::default()
    };
    // One with no model, as the scorpion's cannon is (its barrel is the
    // tank's), stays hidden: `object_set_visibility` only shows an object
    // with a model. It has no markers, so all it hangs is at its origin,
    // where it is held.
    let Some(model) = object_reference(&weapon, "model") else {
        let held = attached_marker_frame(&origin, &parent, &MarkerFrame::ORIGIN);
        return Some(attached_object(Vec::new(), held.into(), true));
    };
    let render = reader.load(&model, "gbxmodel", *b"mod2").ok()?;
    let mut attached = render_model_geometry(&render, reader.game()).ok()?;
    let forced = read_ce_forced_permutation(&weapon);
    if forced != 0 {
        attached
            .materials
            .iter_mut()
            .for_each(|material| material.ce.permutation = forced);
    }
    let child = MarkerFrame::find(&attached.markers, &hold.grip);
    for (marker, attach_to) in &hold.ik_points {
        preview.weapon_ik.extend(weapon_ik(
            (&preview.markers, &preview.nodes),
            &attached.markers,
            &hold.class,
            parent,
            child,
            marker,
            attach_to,
        ));
    }
    // Where its markers are in the hand, under its regions as
    // `merge_attached` renames them.
    let markers = attached
        .markers
        .iter()
        .map(|marker| {
            let held = attached_marker_frame(marker, &parent, &child);
            let mut only_under = marker.only_under.clone();
            rename_region(&mut only_under, &name);
            RenderModelPreviewMarker {
                position: held.position,
                axes: held.axes,
                node_index: held.node,
                only_under,
                ..marker.clone()
            }
        })
        .collect();
    let held_origin = attached_marker_frame(&origin, &parent, &child);
    merge_attached(preview, attached, parent, child, 1, &name, None);
    Some(attached_object(markers, held_origin.into(), false))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_state_takes_its_aiming_screen() {
        assert_eq!(aiming_screen_of("stand rifle idle"), Some(AIM_STILL));
        assert_eq!(aiming_screen_of("stand pistol idle%0"), Some(AIM_STILL));
        assert_eq!(aiming_screen_of("stand rifle move-front"), Some(AIM_MOVE));
        assert_eq!(aiming_screen_of("stand rifle ar fire-1"), Some(AIM_STILL));
        // Actions, and states past the aiming ones, keep the screens off.
        assert_eq!(aiming_screen_of("stand rifle ar melee"), None);
        assert_eq!(aiming_screen_of("stand rifle ar reload-1"), None);
        assert_eq!(aiming_screen_of("stand rifle throw-grenade"), None);
        assert_eq!(aiming_screen_of("stand rifle gesture"), None);
    }

    #[test]
    fn a_hidden_clip_gives_way_to_the_weapons_idle() {
        let clip = |name: &str| PreviewAnimationEntry {
            name: name.to_owned(),
            frame_count: 2,
            kind: "jma",
            playable: true,
        };
        let clips = [
            clip("stand rifle idle"),
            clip("stand pistol idle"),
            clip("stand gut"),
        ];
        let hidden = std::collections::BTreeSet::from([0]);
        let after = |name, class| clip_after_weapon_change(&clips, &hidden, name, class);
        assert_eq!(after("stand gut", "pistol"), Some(2));
        assert_eq!(after("stand rifle idle", "pistol"), Some(1));
        assert_eq!(after("stand rifle idle", "sword"), None);
        let clips = [clip("stand pistol idle%0"), clip("stand pistol idle%1")];
        let none = Default::default();
        assert_eq!(
            clip_after_weapon_change(&clips, &none, "stand rifle idle", "pistol"),
            Some(0)
        );
    }
}
