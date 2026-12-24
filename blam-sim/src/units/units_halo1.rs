//! Halo CE's stand-seat weapon and straight-ahead aiming rules.

use blam_tags::animation::GraphWeaponClass;

use crate::animations::model_animations::{AnimationGraphChain, ClipRef};

/// `unit_set_or_test_seat_and_weapon_label`: the last matching seat and class
/// of a graph stand. An empty type label is the graph's unarmed label.
pub(super) fn weapon_class<'a>(chain: &'a AnimationGraphChain, label: &str) -> Option<&'a GraphWeaponClass> {
    if label.is_empty() {
        return None;
    }
    chain.graphs.iter().find_map(|graph| {
        graph.modes.iter().rev().filter(|mode| mode.label.eq_ignore_ascii_case("stand"))
            .flat_map(|mode| mode.weapon_classes.iter().rev())
            .find(|class| class.weapon_types.iter().any(|kind| {
                kind.label != "any" && kind.label.eq_ignore_ascii_case(label)
            }))
    })
}

fn aiming_screen_of(clip: &str) -> Option<&'static str> {
    let last = clip.rsplit(' ').next()?.split('%').next()?;
    match last {
        "idle" | "turn-left" | "turn-right" | "airborne" | "land-soft" | "land-hard" | "fire-1"
        | "fire-2" | "chamber-1" | "chamber-2" | "charged-1" | "charged-2" => Some("aim-still"),
        name if name.starts_with("move-") || name.starts_with("stunned-") || name.starts_with("slide-") => Some("aim-move"),
        _ => None,
    }
}

/// Aiming then looking, at the exact center frame. The frame grid runs
/// right to left, then down to up (`aiming_screen_apply`).
pub(super) fn resting_screens(chain: &AnimationGraphChain, clip: ClipRef) -> Vec<(ClipRef, usize)> {
    let name = &chain.clip(clip).name;
    let Some(screen) = aiming_screen_of(name) else { return Vec::new() };
    let mut words = name.split(' ');
    let (Some(seat), Some(class)) = (words.next(), words.next()) else { return Vec::new() };
    let owners = std::iter::once(usize::from(clip.graph)).chain((0..chain.graphs.len()).filter(|&owner| owner != usize::from(clip.graph)));
    let search = |label: String| {
        owners.clone().find_map(|owner| {
            let graph = chain.graphs.get(owner)?;
            let screen = graph.blend_screens.iter().rev().find(|screen| screen.name.eq_ignore_ascii_case(&label))?;
            let frame = usize::from(screen.frames[0]) + usize::from(screen.frames[2])
                * (usize::from(screen.frames[0]) + usize::from(screen.frames[1]) + 1);
            Some((chain.resolve(owner, screen.animation?)?, frame))
        })
    };
    [format!("{seat}:{class}:any:{screen}"), format!("{seat}:any:any:look")].into_iter().filter_map(search).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ce_uses_the_state_to_choose_its_aiming_screen() {
        assert_eq!(aiming_screen_of("stand pistol idle%0"), Some("aim-still"));
        assert_eq!(aiming_screen_of("stand rifle ar fire-1"), Some("aim-still"));
        assert_eq!(aiming_screen_of("stand rifle move-front"), Some("aim-move"));
        assert_eq!(aiming_screen_of("stand rifle ar reload-1"), None);
        assert_eq!(aiming_screen_of("stand rifle throw-grenade"), None);
    }

    /// The kit's units hold their weapons by the markers their graphs name:
    /// the Warthog's gun, the empty pair a Scorpion's cannon leaves, the
    /// cyborg's rifle in its right hand with the left on the rifle's own
    /// marker; and an idle aims at the centre of its screens.
    #[test]
    fn a_unit_finds_its_weapons_markers_in_its_animations() {
        use std::sync::Arc;
        use blam_tags::game::GameId;
        use crate::animations::clip_poses::ObjectClips;
        use crate::objects::object_definitions::ObjectDefinition;
        let Some(kit) = crate::tag_files::test_kits::kit(GameId::HaloCe) else { return };
        let tags = kit.tags();
        let clips = ObjectClips::new(&tags);
        let chain = |group: &[u8; 4], path: &str| -> Arc<AnimationGraphChain> {
            let object = tags.runtime::<ObjectDefinition>((group, path), &()).unwrap_or_else(|error| panic!("{path}: {error}"));
            clips.chain(&object).unwrap_or_else(|| panic!("{path}: its graph"))
        };
        let warthog = chain(b"vehi", r"vehicles\warthog\warthog");
        let scorpion = chain(b"vehi", r"vehicles\scorpion\scorpion");
        let cyborg = chain(b"bipd", r"characters\cyborg\cyborg");
        let marine = chain(b"bipd", r"characters\marine\marine");
        let hand = |chain: &AnimationGraphChain, label| weapon_class(chain, label).map(|class| class.hand_marker.clone());
        assert_eq!(hand(&warthog, "cg").as_deref(), Some("gun"));
        assert_eq!(hand(&scorpion, "cannon").as_deref(), Some(""));
        assert_eq!(hand(&scorpion, "nothing"), None);
        let rifle = weapon_class(&cyborg, "ar").expect("the cyborg holds a rifle");
        assert_eq!(rifle.label, "rifle");
        assert_eq!(rifle.hand_marker, "right hand");
        let points: Vec<_> = rifle.weapon_ik.iter().map(|point| (point.marker.as_str(), point.attach_to.as_str())).collect();
        assert_eq!(points, [("left hand", "left hand cyborg")]);
        assert_eq!(weapon_class(&marine, "ar").map(|class| class.label.as_str()), Some("rifle"));
        assert!(weapon_class(&marine, "fb").is_none());

        let idle = cyborg.find("stand rifle idle").expect("the cyborg's rifle idle");
        let screens = resting_screens(&cyborg, idle);
        let names: Vec<_> = screens.iter().map(|&(clip, frame)| (cyborg.clip(clip).name.as_str(), frame)).collect();
        assert_eq!(names.len(), 2, "{names:?}");
        assert_eq!(names[0], ("stand rifle aim-still", 4));
        assert_eq!(names[1].0, "stand look");
        // An action shuts the screens off.
        let melee = cyborg.find("stand rifle melee").or_else(|| cyborg.find("stand rifle ar melee")).expect("the cyborg's rifle melee");
        assert!(resting_screens(&cyborg, melee).is_empty());
    }
}
