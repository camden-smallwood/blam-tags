//! The scenario's `chocolate_mountain_new` (`chmt`): per object type
//! lighting adjustments the game makes to a placed object's light at draw
//! (todo/scenario-preview/briefs/notes-f15-chmt.md). Objects only: the
//! structure's instances never take it in any of these games.
//!
//! - Halo 3 and ODST (`apply_chocalate_mountain_lighting`, H3 MCC Sapien
//!   `0x1407FFC90`, ODST `0x140889830`; Ares
//!   `render/chocalate_mountain_definitions.cpp`): one `min luminance` per
//!   type; above 0 the light's ravi constants are scaled by
//!   `max(√(min / E) / L, 1)` ([`halo3_lighting_scale`]).
//! - Reach (haloreach.dll `0x1802A2148`, Sapien `0x140B326C0`): five values
//!   per type: a minimum luminance, a contrast clamp, bounce to ambient and
//!   a bounce scale ([`reach_mountain`]).
//!
//! Halo 4 and Halo 2 Anniversary have no chocolate mountain (no `chmt`
//! group, no scenario field, nothing per type in their
//! `setup_object_lighting_for_pass`).

use crate::geometry::geometry_sampling::Sh9Light;
use crate::objects::object_placement::ObjectType;
use crate::scenario::scenario_zone_sets::BspSelection;
use crate::scenario::scenario_zone_state::Level;
use crate::tag_files::BackendTags;
use blam_tags::game::GameId;

/// The `chmt` group by its tags' extension.
pub const CHOCOLATE_MOUNTAIN_GROUP: &str = "chocolate_mountain_new";

/// One `per object type settings` element (`s_per_object_type_mountain_data`,
/// Reach's 20 bytes; Halo 3 and ODST store only `min luminance`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MountainData {
    pub min_luminance: f32,
    pub max_contrast: f32,
    pub max_contrast_distant: f32,
    pub bounce_to_ambient: f32,
    pub bounce_scale: f32,
}

impl MountainData {
    /// Reach's values with no tag or no element for the type
    /// (`0x1802A2148`'s initial values): no minimum, no contrast, bounce
    /// to ambient 2, bounce scale 1.
    pub const REACH_NONE: MountainData = MountainData { min_luminance: -1.0, max_contrast: 0.0, max_contrast_distant: 0.0, bounce_to_ambient: 2.0, bounce_scale: 1.0 };
}

/// A level's chocolate mountain: its elements by the game's object type
/// index ([`object_type_index`]).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ChocolateMountain {
    pub path: String,
    pub per_type: Vec<MountainData>,
}

impl ChocolateMountain {
    /// The element of `kind` in `game`, if the block holds one.
    pub fn for_type(&self, game: GameId, kind: ObjectType) -> Option<MountainData> {
        object_type_index(game, kind).and_then(|i| self.per_type.get(i).copied())
    }
}

/// `object_type_enum_definition` of Halo 3 and Reach (definitions
/// `halo3_mcc`/`haloreach_mcc` `scenario.json`).
const HALO3_TYPES: [&str; 14] =
    ["biped", "vehicle", "weapon", "equipment", "terminal", "projectile", "scenery", "machine", "control", "sound_scenery", "crate", "creature", "giant", "effect_scenery"];

/// ODST's (`arg_device` at 4).
const ODST_TYPES: [&str; 15] = [
    "biped",
    "vehicle",
    "weapon",
    "equipment",
    "arg_device",
    "terminal",
    "projectile",
    "scenery",
    "machine",
    "control",
    "sound_scenery",
    "crate",
    "creature",
    "giant",
    "effect_scenery",
];

fn type_name(kind: ObjectType) -> &'static str {
    match kind {
        ObjectType::Biped => "biped",
        ObjectType::Vehicle => "vehicle",
        ObjectType::Weapon => "weapon",
        ObjectType::Equipment => "equipment",
        ObjectType::Scenery => "scenery",
        ObjectType::Machine => "machine",
        ObjectType::Control => "control",
        ObjectType::Terminal => "terminal",
        ObjectType::SoundScenery => "sound_scenery",
        ObjectType::Crate => "crate",
        ObjectType::Creature => "creature",
        ObjectType::Giant => "giant",
        ObjectType::EffectScenery => "effect_scenery",
        ObjectType::LightFixture => "light_fixture",
        ObjectType::ArgDevice => "arg_device",
        ObjectType::Dispenser => "dispenser",
        ObjectType::Spawner => "spawner",
    }
}

/// `kind`'s index in `game`'s object type enum, by option name (the index
/// the game reads the block at: the object header's type byte).
pub fn object_type_index(game: GameId, kind: ObjectType) -> Option<usize> {
    let names: &[&str] = match game {
        GameId::Halo3 | GameId::HaloReach => &HALO3_TYPES,
        GameId::Halo3Odst => &ODST_TYPES,
        _ => return None,
    };
    let name = type_name(kind);
    names.iter().position(|n| *n == name)
}

fn mountain_data(e: &blam_tags::TagStruct<'_>) -> MountainData {
    MountainData {
        min_luminance: e.read_real("min luminance").unwrap_or(0.0),
        max_contrast: e.read_real("max contrast").unwrap_or(0.0),
        max_contrast_distant: e.read_real("max contrast distant").unwrap_or(0.0),
        bounce_to_ambient: e.read_real("bounce to ambient").unwrap_or(0.0),
        bounce_scale: e.read_real("bounce scale").unwrap_or(0.0),
    }
}

/// The level's chocolate mountain: Halo 3 and ODST take the current zone
/// set's `chocalate mountain override` (a `chocalate mountains` element
/// naming a tag) over the scenario's `chocalate mountain` (H3 Sapien
/// `0x1407FFC90`: the zone set's +36, the element's reference); Reach reads
/// the scenario's (`scenario+1796`). `None` without one (Reach then takes
/// [`MountainData::REACH_NONE`] for every type).
pub fn chocolate_mountain_load(p: &BackendTags, level: &Level, warnings: &mut Vec<String>) -> Option<ChocolateMountain> {
    let scenario = match p.read_tag_shared("scenario", &level.scenario.path) {
        Ok(t) => t,
        Err(e) => {
            warnings.push(format!("chocolate mountain: scenario: {e}"));
            return None;
        }
    };
    let root = scenario.root();
    let path_of = |s: &blam_tags::TagStruct<'_>| s.read_tag_ref_with_group("chocalate mountain").map(|(_, path)| path).filter(|path| !path.is_empty());
    let override_path = match level.selection {
        BspSelection::ZoneSet(z) => root
            .field("zone sets")
            .and_then(|f| f.as_block())
            .and_then(|b| b.iter().nth(usize::from(z)))
            .and_then(|set| set.read_int_any("chocalate mountain override"))
            .and_then(|i| usize::try_from(i).ok())
            .and_then(|i| root.field("chocalate mountains").and_then(|f| f.as_block()).and_then(|b| b.iter().nth(i)))
            .and_then(|element| path_of(&element)),
        BspSelection::SingleBsp(_) => None,
    };
    let path = override_path.or_else(|| path_of(&root))?;
    let path = path.strip_suffix(".chocolate_mountain_new").unwrap_or(&path).to_owned();
    drop(scenario);
    match p.read_tag_shared(CHOCOLATE_MOUNTAIN_GROUP, &path) {
        Ok(t) => {
            let per_type = t.root().field("per object type settings").and_then(|f| f.as_block()).map(|b| b.iter().map(|e| mountain_data(&e)).collect()).unwrap_or_default();
            Some(ChocolateMountain { path, per_type })
        }
        Err(e) => {
            warnings.push(format!("chocolate mountain {path}: {e}"));
            None
        }
    }
}

// ---------------------------------------------------------------------------
// Halo 3 and ODST

/// `m_chocalate_mountain_scale` (H3 Sapien `0x1407FFC90`): `√(min / E)` for
/// `min > 0`, E the view's render exposure (`m_render_exposure`); −1 (off)
/// otherwise.
pub fn halo3_mountain_scale(min_luminance: f32, render_exposure: f32) -> f32 {
    if min_luminance > 0.0 && render_exposure > 0.0 { (min_luminance / render_exposure).sqrt() } else { -1.0 }
}

/// The scale `setup_object_lighting_for_entry_point` hands
/// `calculate_and_set_ravi_constants` (H3 Sapien `0x14082C940`, Ares
/// `render/lighting_interface.cpp:261`): with `mountain > 0`, `max(mountain
/// / max(L, 0.001), 1)`, `L` the first four SH terms' absolute values
/// weighted (0.212656, 0.715158, 0.0721856); else 1.
pub fn halo3_lighting_scale(mountain: f32, light: &Sh9Light) -> f32 {
    if mountain <= 0.0 {
        return 1.0;
    }
    let [r, g, b] = &light.sh.0;
    let l: f32 = (0..4).map(|i| r[i].abs() * 0.212_656 + g[i].abs() * 0.715_158 + b[i].abs() * 0.072_185_6).sum();
    (mountain / l.max(0.001)).max(1.0)
}

#[cfg(test)]
mod tests {

    use super::*;

    #[test]
    fn object_types_resolve_by_each_games_enum() {
        assert_eq!(object_type_index(GameId::Halo3, ObjectType::Scenery), Some(6));
        assert_eq!(object_type_index(GameId::Halo3Odst, ObjectType::Scenery), Some(7), "ODST's arg_device moves it");
        assert_eq!(object_type_index(GameId::HaloReach, ObjectType::Crate), Some(10));
        assert_eq!(object_type_index(GameId::Halo4, ObjectType::Scenery), None, "control: Halo 4 has none");
    }

    /// Halo 3: a dim object under a positive minimum is raised to √(min/E)
    /// over its luminance; a bright one, or a type at 0, is left alone.
    #[test]
    #[allow(clippy::needless_range_loop, reason = "the index reads parallel arrays")]
    fn halo3_raises_a_dim_object_to_the_minimum() {
        let mut dim = Sh9Light::default_sample();
        dim.sh.0 = [[0.0; 9]; 3];
        for c in 0..3 {
            dim.sh.0[c][0] = 0.01;
        }
        let m = halo3_mountain_scale(0.25, 1.0);
        assert_eq!(m, 0.5);
        let l = 0.01 * (0.212_656 + 0.715_158 + 0.072_185_6);
        assert!((halo3_lighting_scale(m, &dim) - 0.5 / l).abs() < 1e-3);
        let mut bright = dim;
        for c in 0..3 {
            bright.sh.0[c][0] = 10.0;
        }
        assert_eq!(halo3_lighting_scale(m, &bright), 1.0, "already above the minimum");
        assert_eq!(halo3_mountain_scale(0.0, 1.0), -1.0, "control: a zero minimum is off");
        assert_eq!(halo3_lighting_scale(-1.0, &dim), 1.0);
    }
}
