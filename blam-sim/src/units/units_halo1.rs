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
}
