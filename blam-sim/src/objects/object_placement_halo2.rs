//! Halo 2's placements as its level makes objects of them (from Baboon's
//! `next/level/halo2_compose`): an object definition group's tag, and a
//! placement's transform by Halo 2's rotation (Sapien's
//! `matrix4x3_rotation_from_angles`), beside Halo 3's
//! [`object_placement`](crate::objects::object_placement).

/// A Halo 2 object definition group's tag (the definitions' group names
/// the scenario's palettes reference).
pub fn object_group_tag(group: &str) -> Option<[u8; 4]> {
    Some(match group {
        "biped" => *b"bipd",
        "vehicle" => *b"vehi",
        "weapon" => *b"weap",
        "equipment" => *b"eqip",
        "scenery" => *b"scen",
        "crate" => *b"bloc",
        "creature" => *b"crea",
        "device_machine" => *b"mach",
        "device_control" => *b"ctrl",
        "device_light_fixture" => *b"lifi",
        "garbage" => *b"garb",
        _ => return None,
    })
}

/// A placement's transform: forward, left and up from its yaw, pitch and
/// roll (`rotate_euler`: Sapien's `matrix4x3_rotation_from_angles`
/// `0x5C3F60`, yaw about world Z, then pitch about Y, then roll about X),
/// each × its scale, then its position.
pub fn placement_transform(position: [f32; 3], rotation: blam_tags::math::RealEulerAngles3d, scale: f32) -> [f32; 12] {
    use crate::render::render_objects_static_lighting_halo2::rotate_euler;
    let [f, l, u] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]].map(|axis| rotate_euler(rotation, axis).map(|c| c * scale));
    [f[0], f[1], f[2], l[0], l[1], l[2], u[0], u[1], u[2], position[0], position[1], position[2]]
}
