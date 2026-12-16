//! Effect scenery and the objects whose attachments start effects (Ares
//! `effects/effect_scenery.cpp`): an object definition's group by the name a
//! scenario's palettes reference it by.

/// An object definition group's tag, by the group name the scenario's
/// palettes reference.
pub fn object_group_tag(group: &str) -> Option<[u8; 4]> {
    Some(match group {
        "biped" => *b"bipd",
        "vehicle" => *b"vehi",
        "weapon" => *b"weap",
        "equipment" => *b"eqip",
        "scenery" => *b"scen",
        "crate" => *b"bloc",
        "creature" => *b"crea",
        "giant" => *b"gint",
        "effect_scenery" => *b"efsc",
        "sound_scenery" => *b"ssce",
        "device_machine" => *b"mach",
        "device_control" => *b"ctrl",
        "device_terminal" => *b"term",
        "device_light_fixture" => *b"lifi",
        "device_arg_device" => *b"argd",
        "garbage" => *b"garb",
        _ => return None,
    })
}
