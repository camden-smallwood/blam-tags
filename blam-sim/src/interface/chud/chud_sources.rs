//! Which HUDs an object draws: a weapon's own and its alt state's, a
//! vehicle's or biped's and each seat's, and a player biped's, which the
//! globals' player representations pair with it.

use blam_tags::TagFile;
use blam_tags::game::GameId;
use blam_tags_definitions::runtime::{TagReference, TagStructDecode};
use blam_tags_definitions::game::game_globals::{GameGlobalsGrenade, GameGlobalsPlayerRepresentation};
use blam_tags_definitions::items::weapon_definitions::WeaponDefinition;
use blam_tags_definitions::units::unit_definitions::{UnitHudReference, UnitSeat2};

use super::named;
use crate::tag_files::decode_block;
use crate::tag_files::tag_fields::object_block;
use crate::tag_files::{LoadedTag, Tags};

/// The game globals: whose player representations give each player biped its
/// HUD, the grenades and the crosshair's place.
pub(super) fn game_globals(tags: &Tags) -> Option<LoadedTag> {
    tags.tag((b"matg", r"globals\globals")).ok()
}

/// The skins' names, in the order the HUD globals list them.
pub const SKIN_NAMES: [&str; 6] =
    ["Default", "Dervish", "Monitor", "Multiplayer FFA", "Multiplayer Red Team", "Multiplayer Blue Team"];

/// One HUD an object draws.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HudChoice {
    /// What it is called ("Driver Seat").
    pub label: String,
    /// Its tag path.
    pub path: String,
    /// The skin it draws in: a player biped's own, else the default.
    pub skin: usize,
}

/// Adds a HUD to `choices` where `path` names one not there yet.
fn add(choices: &mut Vec<HudChoice>, label: &str, path: &str, skin: usize) {
    if !path.is_empty() && !choices.iter().any(|choice| choice.path == path) {
        choices.push(HudChoice { label: label.to_owned(), path: path.to_owned(), skin });
    }
}

/// The path a reference field names, empty in a game without the field.
fn path_of(reference: Option<&TagReference>) -> &str {
    reference.map_or("", |reference| &reference.path)
}

/// Whether an object of `group_tag` can name HUDs.
pub fn may_reference_huds(group_tag: u32) -> bool {
    [*b"weap", *b"vehi", *b"bipd"].map(u32::from_be_bytes).contains(&group_tag)
}

/// The HUDs `tag` (at `tag_path`, a tag path with or without its extension)
/// names, the globals' first, in the order its fields hold them.
pub fn object_huds(tags: &Tags, tag: &TagFile, tag_path: &str) -> Vec<HudChoice> {
    let mut choices = player_huds(tags, tag_path);
    if let Some(game) = tags.game() {
        for own in own_huds(tag, game) {
            add(&mut choices, &own.label, &own.path, own.skin);
        }
    }
    choices
}

/// The HUDs the game globals give the object at `tag_path`, a player biped,
/// each in the skin of its representation: the globals list Spartan, Elite
/// and Monitor as the skins are listed.
pub fn player_huds(tags: &Tags, tag_path: &str) -> Vec<HudChoice> {
    let mut choices = Vec::new();
    // Only Reach's representations name a HUD.
    let Some(game @ GameId::HaloReach) = tags.game() else {
        return choices;
    };
    let Some(globals) = game_globals(tags) else {
        return choices;
    };
    let own = tag_path_key(tag_path);
    // The block is named with its `@` mark.
    let (representations, _) = decode_block::<GameGlobalsPlayerRepresentation>(globals.root(), "@player representation", game);
    for (index, representation) in representations.iter().enumerate() {
        if tag_path_key(&representation.third_person_unit.path) == own {
            let skin = if index < 3 { index } else { 0 };
            add(&mut choices, "Player HUD", path_of(representation.chud_reference.as_ref()), skin);
        }
    }
    choices
}

/// The path of the HUD a unit's interface element names, in its game's field.
fn unit_hud(interface: &UnitHudReference, game: GameId) -> &str {
    match game {
        GameId::HaloCe => path_of(interface.unit_hud_interface.as_ref()),
        GameId::Halo2 => path_of(interface.new_unit_hud_interface.as_ref()),
        GameId::Halo2Amp | GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4
        | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => path_of(interface.chud.as_ref()),
    }
}

/// The HUDs `tag`, an object of `game`, names in its own fields.
pub fn own_huds(tag: &TagFile, game: GameId) -> Vec<HudChoice> {
    let mut choices = Vec::new();
    if tag.group().tag == u32::from_be_bytes(*b"weap") {
        let (weapon, _) = WeaponDefinition::decode_root(tag.root(), game);
        add(&mut choices, "HUD", weapon_hud_path(&weapon, game), 0);
        let alt = weapon.interface_definition.as_ref().and_then(|interface| interface.alt_state_chud_interface.as_ref());
        add(&mut choices, "Alt State HUD", path_of(alt), 0);
        return choices;
    }
    if let Some(unit) = object_block(tag, "NEW HUD INTERFACES") {
        for interface in decode_block::<UnitHudReference>(unit, "NEW HUD INTERFACES", game).0 {
            add(&mut choices, "HUD", unit_hud(&interface, game), 0);
        }
    }
    // A Halo CE seat's HUD is the one HUD its vehicle has.
    if game != GameId::HaloCe
        && let Some(unit) = object_block(tag, "seats")
    {
        for seat in decode_block::<UnitSeat2>(unit, "seats", game).0 {
            let label = seat_label(seat.marker.as_ref().map_or("", |marker| &marker.0));
            for interface in seat.seat_huds.iter().flatten() {
                add(&mut choices, &label, unit_hud(interface, game), 0);
            }
        }
    }
    choices
}

/// The HUD of the first grenade Halo CE's game globals list.
pub fn ce_grenade_hud(tags: &Tags) -> Option<String> {
    let globals = game_globals(tags)?;
    decode_block::<GameGlobalsGrenade>(globals.root(), "grenades", GameId::HaloCe)
        .0
        .iter()
        .find_map(|grenade| named(path_of(grenade.hud_interface.as_ref())))
}

/// The grenades the game globals list, by name ("frag grenade"), in their
/// order: the order a HUD's grenade collection is drawn in.
pub fn grenade_names(tags: &Tags) -> Vec<String> {
    let (Some(globals), Some(game)) = (game_globals(tags), tags.game()) else {
        return Vec::new();
    };
    decode_block::<GameGlobalsGrenade>(globals.root(), "grenades", game)
        .0
        .iter()
        .enumerate()
        .map(|(index, grenade)| match grenade.equipment.path.rsplit('\\').next() {
            Some(name) if !name.is_empty() => name.replace('_', " "),
            _ => format!("grenade {}", index + 1),
        })
        .collect()
}

fn weapon_hud_path(weapon: &WeaponDefinition, game: GameId) -> &str {
    let interface = weapon.interface_definition.as_ref();
    path_of(match game {
        GameId::HaloCe => weapon.hud_interface.as_ref(),
        GameId::Halo2 => interface.and_then(|interface| interface.new_hud_interface.as_ref()),
        GameId::Halo2Amp | GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4
        | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => interface.and_then(|interface| interface.chud_interface.as_ref()),
    })
}

/// A weapon's own HUD.
pub fn weapon_hud(weapon: &TagFile, game: GameId) -> Option<String> {
    let (weapon, _) = WeaponDefinition::decode_root(weapon.root(), game);
    named(weapon_hud_path(&weapon, game))
}

/// The game values a weapon's HUD reads at rest that aren't nothing. Halo
/// CE's ammo counts: a full magazine and the rounds a weapon starts with.
/// The others' bloom (`weapon barrel error scale`): the first barrel's least
/// error over its most, as a gun at rest still has its least error. Measured
/// in game, Reach's magnum's and assault rifle's crosshair dashes rest there.
pub fn resting_values(weapon: &TagFile, game: GameId) -> Vec<(String, f32)> {
    let (weapon, _) = WeaponDefinition::decode_root(weapon.root(), game);
    if game == GameId::HaloCe {
        let Some(magazine) = weapon.magazines.first() else { return Vec::new() };
        let (loaded, total) = (f32::from(magazine.rounds_loaded_maximum), f32::from(magazine.rounds_total_initial));
        let mut values = vec![("weapon loaded ammo".to_owned(), loaded), ("weapon total ammo".to_owned(), total)];
        if loaded > 0.0 {
            values.push(("weapon magazines".to_owned(), (total / loaded).floor()));
        }
        return values;
    }
    let Some(barrel) = weapon.barrels.as_ref().and_then(|barrels| barrels.first()) else { return Vec::new() };
    let error = barrel.error_angle_2;
    if error.lower > 0.0 && error.upper > error.lower {
        vec![("weapon barrel error scale".to_owned(), error.lower / error.upper)]
    } else {
        Vec::new()
    }
}

/// A seat's HUD by its marker: "Driver Seat" for `driver`.
fn seat_label(marker: &str) -> String {
    let words: Vec<String> = marker
        .split(['_', ' '])
        .filter(|word| !word.is_empty())
        .map(|word| {
            let mut letters = word.chars();
            letters.next().map_or_else(String::new, |first| first.to_uppercase().chain(letters).collect())
        })
        .collect();
    if words.is_empty() { "Seat".to_owned() } else { format!("{} Seat", words.join(" ")) }
}

/// A tag path compared without its case, extension or kind of slash.
pub fn tag_path_key(path: &str) -> String {
    let mut key = path.replace('/', "\\").to_ascii_lowercase();
    let name = key.rfind('\\').map_or(0, |separator| separator + 1);
    // A dot in a folder, or one that starts the name, is not an extension.
    if let Some(dot) = key[name..].rfind('.').filter(|dot| *dot > 0) {
        key.truncate(name + dot);
    }
    key
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_seat_is_named_by_its_marker() {
        assert_eq!(seat_label("driver"), "Driver Seat");
        assert_eq!(seat_label("warthog_b_d"), "Warthog B D Seat");
        assert_eq!(seat_label(""), "Seat");
    }

    #[test]
    fn tag_paths_match_whatever_their_spelling() {
        assert_eq!(tag_path_key("objects/Characters/spartans/spartans.biped"), r"objects\characters\spartans\spartans");
        assert_eq!(tag_path_key(r"objects\characters\spartans\spartans"), r"objects\characters\spartans\spartans");
        // A dot in a folder name is not an extension.
        assert_eq!(tag_path_key(r"a.b\c"), r"a.b\c");
    }
}
