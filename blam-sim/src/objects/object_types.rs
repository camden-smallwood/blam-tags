//! Each game's object types (Ares `objects/object_types.cpp`
//! `object_type_definitions`): the type's group name and tag in the game's
//! enum order, which `object_type_from_group_tag` walks. One table per
//! game, read from that game's binary; every group-name and group-tag map
//! of object definitions reads it.
//!
//! - **Halo CE**: MCC table `0xC50FDC` (the order `ObjectType::creation_order`
//!   always cited; garbage, projectile and placeholder have no placement
//!   block).
//! - **Halo 2**: `object_type_definitions` M `0xEAB48C`, 13 entries, walked by
//!   `object_type_from_group_tag` M `0x8D92A0` (object_types.cpp:990;
//!   `ida_q_halo2.md` §4). No terminal, giant, effect scenery, arg device,
//!   dispenser or spawner; garbage is 4 and light fixture 9.
//! - **Halo 3**: halo3.dll `0x180815160`, 14 entries (`ida_q_halo3_odst.md`,
//!   "group tag to object type"); Ares' table. No `lifi`, `argd` or `garb`.
//! - **ODST**: `0x1419A3D60`, arg device at 4 (the existing creation-order
//!   cite); the order is the definitions' `object_type_enum_definition`
//!   (`halo3odst_mcc` `scenario.json`), projectile at 6.
//! - **Reach**: X `0x82BD76A0` (the existing creation-order cite); Halo 3's
//!   order, as the definitions' `object_type_enum_definition` has it.
//! - **Halo 4** (and Halo 2 Anniversary Multiplayer, its engine): the MCC
//!   name table `0x1428BC518`, matching X360 `0x86F0ABC0`, 16 entries
//!   (`ida_q_halo4.md` §1).
//!
//! - **The 1999 Halo CE**: one group for all, `obje`.
//!
//! Campaign Evolved reads Reach's (its tags are Reach's format); Halo 5 has
//! no table read and reads Halo 4's.

use blam_tags::game::GameId;
use blam_tags_definitions::runtime::TagReference;

use crate::objects::object_placement::ObjectType;

/// One entry of a game's `object_type_definitions`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ObjectTypeDefinition {
    pub object_type: ObjectType,
    /// The definitions' group name (what a scenario palette references).
    pub group_name: &'static str,
    pub group_tag: [u8; 4],
}

const fn entry(object_type: ObjectType, group_name: &'static str, group_tag: [u8; 4]) -> ObjectTypeDefinition {
    ObjectTypeDefinition { object_type, group_name, group_tag }
}

use ObjectType::*;

const BIPED: ObjectTypeDefinition = entry(Biped, "biped", *b"bipd");
const VEHICLE: ObjectTypeDefinition = entry(Vehicle, "vehicle", *b"vehi");
const WEAPON: ObjectTypeDefinition = entry(Weapon, "weapon", *b"weap");
const EQUIPMENT: ObjectTypeDefinition = entry(Equipment, "equipment", *b"eqip");
const GARBAGE: ObjectTypeDefinition = entry(Garbage, "garbage", *b"garb");
const PROJECTILE: ObjectTypeDefinition = entry(Projectile, "projectile", *b"proj");
const SCENERY: ObjectTypeDefinition = entry(Scenery, "scenery", *b"scen");
const MACHINE: ObjectTypeDefinition = entry(Machine, "device_machine", *b"mach");
const CONTROL: ObjectTypeDefinition = entry(Control, "device_control", *b"ctrl");
const LIGHT_FIXTURE: ObjectTypeDefinition = entry(LightFixture, "device_light_fixture", *b"lifi");
const PLACEHOLDER: ObjectTypeDefinition = entry(Placeholder, "placeholder", *b"plac");
const SOUND_SCENERY: ObjectTypeDefinition = entry(SoundScenery, "sound_scenery", *b"ssce");
const CRATE: ObjectTypeDefinition = entry(Crate, "crate", *b"bloc");
const CREATURE: ObjectTypeDefinition = entry(Creature, "creature", *b"crea");
const TERMINAL: ObjectTypeDefinition = entry(Terminal, "device_terminal", *b"term");
const GIANT: ObjectTypeDefinition = entry(Giant, "giant", *b"gint");
const EFFECT_SCENERY: ObjectTypeDefinition = entry(EffectScenery, "effect_scenery", *b"efsc");
const ARG_DEVICE: ObjectTypeDefinition = entry(ArgDevice, "device_arg_device", *b"argd");
const DISPENSER: ObjectTypeDefinition = entry(Dispenser, "device_dispenser", *b"dspn");
const SPAWNER: ObjectTypeDefinition = entry(Spawner, "spawner", *b"spnr");

const HALO1: &[ObjectTypeDefinition] = &[BIPED, VEHICLE, WEAPON, EQUIPMENT, GARBAGE, PROJECTILE, SCENERY, MACHINE, CONTROL, LIGHT_FIXTURE, PLACEHOLDER, SOUND_SCENERY];
/// The 1999 build's objects are all of one group, and their type is what they
/// refer to (`object_definitions_speartest`).
const HALO1_1999: &[ObjectTypeDefinition] = &[entry(Placeholder, "objects", *b"obje")];
const HALO2: &[ObjectTypeDefinition] = &[BIPED, VEHICLE, WEAPON, EQUIPMENT, GARBAGE, PROJECTILE, SCENERY, MACHINE, CONTROL, LIGHT_FIXTURE, SOUND_SCENERY, CRATE, CREATURE];
const HALO3: &[ObjectTypeDefinition] =
    &[BIPED, VEHICLE, WEAPON, EQUIPMENT, TERMINAL, PROJECTILE, SCENERY, MACHINE, CONTROL, SOUND_SCENERY, CRATE, CREATURE, GIANT, EFFECT_SCENERY];
const HALO3_ODST: &[ObjectTypeDefinition] =
    &[BIPED, VEHICLE, WEAPON, EQUIPMENT, ARG_DEVICE, TERMINAL, PROJECTILE, SCENERY, MACHINE, CONTROL, SOUND_SCENERY, CRATE, CREATURE, GIANT, EFFECT_SCENERY];
const REACH: &[ObjectTypeDefinition] =
    &[BIPED, VEHICLE, WEAPON, EQUIPMENT, TERMINAL, PROJECTILE, SCENERY, MACHINE, CONTROL, SOUND_SCENERY, CRATE, CREATURE, GIANT, EFFECT_SCENERY];
const HALO4: &[ObjectTypeDefinition] = &[
    BIPED, VEHICLE, WEAPON, EQUIPMENT, TERMINAL, PROJECTILE, SCENERY, MACHINE, CONTROL, DISPENSER, SOUND_SCENERY, CRATE, CREATURE, GIANT, EFFECT_SCENERY, SPAWNER,
];

/// `game`'s `object_type_definitions`, in its enum order (module doc).
pub fn object_type_definitions(game: GameId) -> &'static [ObjectTypeDefinition] {
    match game {
        GameId::HaloCe => HALO1,
        GameId::Halo2 => HALO2,
        GameId::Halo3 => HALO3,
        GameId::Halo3Odst => HALO3_ODST,
        GameId::HaloReach | GameId::CampaignEvolved => REACH,
        GameId::Halo4 | GameId::Halo2Amp | GameId::Halo5 => HALO4,
        GameId::HaloCeSpeartest => HALO1_1999,
    }
}

/// `object_type_from_group_tag`: the type of `game` whose group is `tag`;
/// `None` for a group that is no object type of the game.
pub fn object_type_from_group_tag(game: GameId, tag: [u8; 4]) -> Option<ObjectType> {
    object_type_definitions(game).iter().find(|d| d.group_tag == tag).map(|d| d.object_type)
}

/// The group tag of `game`'s object definition group named `group` (the
/// name a scenario palette references; names are the definitions' own, in
/// lower case); `None` for a group that is no object type of the game.
pub fn object_group_tag(game: GameId, group: &str) -> Option<[u8; 4]> {
    object_type_definitions(game).iter().find(|d| d.group_name == group).map(|d| d.group_tag)
}

/// The type of `game` whose group is named `group`.
pub fn object_type_of_group(game: GameId, group: &str) -> Option<ObjectType> {
    object_type_definitions(game).iter().find(|d| d.group_name == group).map(|d| d.object_type)
}

/// The type of the object `tag` names; `None` for a reference to no object of
/// the game.
pub fn object_type_of_tag(game: GameId, tag: &TagReference) -> Option<ObjectType> {
    object_type_from_group_tag(game, tag.group?.to_be_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each table's length and the places the reports read: Halo 2's 13
    /// (garbage 4, light fixture 9, `ssce` and `proj` present), Halo 3's
    /// 14 (terminal 4, no `lifi`/`argd`/`garb`), ODST's arg device at 4,
    /// Halo 4's 16 (dispenser 9, spawner 15).
    #[test]
    fn each_game_has_its_own_table() {
        let tags = |game| object_type_definitions(game).iter().map(|d| &d.group_tag).collect::<Vec<_>>();
        assert_eq!(object_type_definitions(GameId::Halo2).len(), 13);
        assert_eq!(tags(GameId::Halo2)[4], b"garb");
        assert_eq!(tags(GameId::Halo2)[9], b"lifi");
        assert_eq!(object_type_from_group_tag(GameId::Halo2, *b"ssce"), Some(SoundScenery));
        assert_eq!(object_type_from_group_tag(GameId::Halo2, *b"proj"), Some(Projectile));
        assert_eq!(object_type_from_group_tag(GameId::Halo2, *b"term"), None, "the control: no terminal in Halo 2");
        assert_eq!(object_type_definitions(GameId::Halo3).len(), 14);
        assert_eq!(tags(GameId::Halo3)[4], b"term");
        for absent in [*b"lifi", *b"argd", *b"garb"] {
            assert_eq!(object_type_from_group_tag(GameId::Halo3, absent), None);
        }
        assert_eq!(tags(GameId::Halo3Odst)[4], b"argd");
        assert_eq!(object_type_definitions(GameId::Halo4).len(), 16);
        assert_eq!((tags(GameId::Halo4)[9], tags(GameId::Halo4)[15]), (b"dspn", b"spnr"));
        assert_eq!(object_group_tag(GameId::Halo2, "sound_scenery"), Some(*b"ssce"));
        assert_eq!(object_group_tag(GameId::Halo3, "Scenery"), None, "names are the definitions' own, lower case");
    }
}
