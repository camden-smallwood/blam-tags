//! How much a light matters to a view: the priority a game gives it by the
//! share of the view it fills, and the weight it fades by as that share gets
//! small (`light_prepare_for_window`: Halo 3 Sapien `0x140969980`, ODST Sapien
//! `0x140A06650`, reach_tag_test `0x140D5EBF0`).

use blam_tags::game::GameId;

use crate::game::game_rules::GameRules;

/// The options of `near priority` and `far priority`, in the tag's order.
const PRIORITY_OPTIONS: [&str; 12] = [
    "default",
    "insanely high",
    "1 --- very high",
    "2",
    "3 --- high",
    "4",
    "5 --- default",
    "6",
    "7 --- low",
    "8",
    "9 --- very low",
    "next to nothing",
];

/// The options of `transition distance` (Halo 3 and ODST), in the tag's order.
const TRANSITION_OPTIONS: [&str; 6] = ["default", "very close", "close", "middle", "far", "very far"];

/// No light counts as nearer than this, in world units.
const LEAST_DISTANCE: f32 = 0.1;

/// Numbers of a light's three priority fields.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightPriority {
    /// Its priority where it fills the view.
    pub near: f32,
    /// Its priority where it is a point.
    pub far: f32,
    /// How the share of the view it fills leads from one to the other.
    pub power: f32,
}

impl LightPriority {
    /// By option names of `near priority`, `far priority` and `transition
    /// distance`; an unknown name is the first option. A game without the
    /// fields has one row in its tables, which every name gives.
    pub fn of(game: GameId, near: &str, far: &str, transition: &str) -> Self {
        let rules = GameRules::of(Some(game)).lights;
        Self {
            near: row(rules.near, &PRIORITY_OPTIONS, near).unwrap_or(0.0),
            far: row(rules.far, &PRIORITY_OPTIONS, far).unwrap_or(0.0),
            power: row(rules.power, &TRANSITION_OPTIONS, transition).unwrap_or(1.0),
        }
    }

    /// Its priority for a light of `radius` seen from `distance`, which the
    /// caller has scaled by the view's field of view (`camera_fov_scale`).
    pub fn at(&self, distance: f32, radius: f32) -> f32 {
        let share = (radius / (distance.max(LEAST_DISTANCE) * 2.0)).clamp(0.0, 1.0).powf(self.power);
        (1.0 - share) * self.far + share * self.near
    }

    /// The weight that priority leaves the light, 0 to 1. A light marked
    /// `never priority cull` is never asked.
    pub fn weight(&self, distance: f32, radius: f32) -> f32 {
        ((self.at(distance, radius) - 0.3) / 0.2).clamp(0.0, 1.0)
    }
}

/// The value of the option named `name`, the first one's for an unknown name.
fn row(values: &[f32], options: &[&str], name: &str) -> Option<f32> {
    let index = options.iter().position(|option| option.eq_ignore_ascii_case(name)).unwrap_or(0);
    values.get(index).or_else(|| values.first()).copied()
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::option_display_name;
    use blam_tags::{TagFile, TagOptions};

    /// Every option of the two fields has its own row, and the names are the
    /// tags': a name the table misses would read as the first option forever.
    #[test]
    fn options_are_found_by_their_names() {
        let default = LightPriority::of(GameId::Halo3, "default", "default", "default");
        assert_eq!(default, LightPriority { near: 5.0, far: 0.0, power: 1.0 });
        assert_eq!(LightPriority::of(GameId::Halo3, "9 --- very low", "next to nothing", "very far"), LightPriority { near: 1.0, far: -10.0, power: 0.3 });
        assert_eq!(LightPriority::of(GameId::HaloReach, "default", "default", ""), LightPriority { near: 4.0, far: -0.5, power: 1.0 });
        assert_eq!(LightPriority::of(GameId::HaloReach, "insanely high", "1 --- very high", ""), LightPriority { near: 20.0, far: 3.0, power: 1.0 });
        for game in [GameId::Halo4, GameId::Halo2Amp] {
            assert_eq!(LightPriority::of(game, "", "", ""), LightPriority { near: 5.0, far: 0.0, power: 1.0 }, "{game:?}");
        }
        for (game, group) in [(GameId::Halo3, "halo3_mcc"), (GameId::Halo3Odst, "halo3odst_mcc"), (GameId::HaloReach, "haloreach_mcc")] {
            let tag = TagFile::new(blam_tags::test_kits::definition(&format!("{group}/light.json"))).expect("a definition");
            let root = tag.root();
            for (field, options) in [("near priority", &PRIORITY_OPTIONS[..]), ("far priority", &PRIORITY_OPTIONS[..]), ("transition distance", &TRANSITION_OPTIONS[..])] {
                let Some(TagOptions::Enum { names, .. }) = root.field(field).and_then(|field| field.options()) else {
                    assert_eq!((game, field), (GameId::HaloReach, "transition distance"), "a field is missing");
                    continue;
                };
                let names: Vec<_> = names.into_iter().map(option_display_name).collect();
                assert_eq!(names, options, "{game:?}: {field}");
            }
        }
    }

    /// A default Halo 3 light is whole up to five radii (a tenth of the view)
    /// and gone at eight and a third.
    #[test]
    fn a_default_light_fades_from_five_radii_to_eight_and_a_third() {
        let default = LightPriority::of(GameId::Halo3, "default", "default", "default");
        assert_eq!(default.weight(4.9, 1.0), 1.0);
        assert!((default.weight(6.25, 1.0) - 0.5).abs() < 1e-3, "{}", default.weight(6.25, 1.0));
        assert_eq!(default.weight(8.4, 1.0), 0.0);
        assert_eq!(default.at(0.0, 1.0), 5.0, "inside it the light fills the view");
    }
}
