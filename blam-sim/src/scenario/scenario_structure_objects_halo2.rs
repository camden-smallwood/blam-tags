//! Halo 2's environment objects: objects exported with a BSP's source file
//! (`sbsp.environment objects`) become, or re-sync, scenario placements when
//! the BSP is post-processed (MCC `halo2_tag_test.exe`,
//! `scenario\scenario_definitions.cpp`: `scenario_structure_objects_sync`
//! M `0x546670`, `scenario_structure_objects_create` M `0x544370`, called
//! from `structure_bsp_postprocess` M `0x4C0210` through M `0x546360`; 2-h2
//! §1.8, 3-h2 §12). No Ares counterpart. `ScenarioModel::load` runs it for
//! each BSP, once the BSP's own objects are read.
//!
//! Per object type, first the sync over the type's placements whose object
//! id `source` is `structure`:
//!
//! - origin BSP NONE: the placement is deleted;
//! - origin BSP this BSP: the environment object with the same `unique id`
//!   (and not taken yet) re-syncs it (palette, transform and name through
//!   M `0x546420`) unless the placement has `lock type to env. object` and the
//!   object's `exported object type` is another type; with no such object, a
//!   placement with `lock type` or `lock transform` is deleted, others kept.
//!
//! then the create: every environment object not taken whose exported type
//! is this type gets a new placement, flags `|= 0xB0` (lock type, lock
//! transform, lock name), object id `(unique id, this BSP, type, structure)`.
//!
//! Here a deleted placement is kept in place with `never placed` set, so the
//! placement indices other blocks hold stay valid; the game removes it.
//! MCC Sapien `0x574000` maps BSP palette entries by name into the scenario
//! palette for the receiving object type, using that type's group tag for a
//! new reference. The BSP's stored `definition` group can be `scen` even for
//! machines. `0x5739B0` (tag test M `0x546420`) applies this map when type
//! is locked.

use blam_tags::{TagFieldData, TagStruct};
use blam_tags::math::{RealEulerAngles3d, RealPoint3d, RealQuaternion};

use crate::objects::object_placement::ObjectType;
use crate::objects::object_types::object_type_definitions;
use crate::scenario::scenario::{BspPolicy, ObjectIdSource, Placement, PlacementFlags, PlacementSource, ScenarioModel};
use crate::scenario::scenario_constants::{BspIndex, BspMask, FIRST_COPIED_ROW, PlacementSlot};
use crate::scenario::scenario_layers::reference;
use blam_tags_definitions::runtime::TagReference;

/// One `environment objects` element with its palette entry.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Halo2EnvironmentObject {
    pub rotation: RealQuaternion,
    pub translation: RealPoint3d,
    pub definition: Option<TagReference>,
    pub unique_id: i32,
    /// `exported object type` (a group tag) as an object type; `None` for a
    /// group that is no object type.
    pub exported_type: Option<ObjectType>,
    pub scenario_object_name: String,
}

/// An object group tag as an object type (`object_type_from_group_tag`
/// M `0x8D92A0`, Halo 2's table: garbage and projectiles too,
/// `ida_q_halo2.md` §4).
fn object_type_of_group(tag: u32) -> Option<ObjectType> {
    crate::objects::object_types::object_type_from_group_tag(blam_tags::game::GameId::Halo2, tag.to_be_bytes())
}

/// An sbsp's `environment objects` with their palette's definitions.
pub(crate) fn read_environment_objects_halo2(root: &TagStruct<'_>) -> Vec<Halo2EnvironmentObject> {
    let palette: Vec<Option<TagReference>> = root.elements("environment object palette").into_iter().map(|e| reference(e, "definition")).collect();
    let read = |e: TagStruct<'_>| {
        let group = match e.field("exported object type").and_then(|f| f.value()) {
            Some(TagFieldData::Tag(t)) => Some(t),
            _ => None,
        };
        Halo2EnvironmentObject {
            rotation: e.read_quat("rotation"),
            translation: e.read_point3d("translation"),
            definition: e.read_int_any("palette_index").and_then(|i| usize::try_from(i).ok()).and_then(|i| palette.get(i).cloned().flatten()),
            unique_id: e.read_int_any("unique id").unwrap_or(0) as i32,
            exported_type: group.and_then(object_type_of_group),
            scenario_object_name: e.read_string("scenario object name").unwrap_or_default(),
        }
    };
    root.elements("environment objects").into_iter().map(read).collect()
}

/// A quaternion's yaw, pitch and roll: the angles whose placement matrix
/// (Sapien `0x5C3F60`, [`rotate_euler`](crate::render::render_objects_static_lighting_halo2::rotate_euler):
/// yaw about world Z, pitch about world Y, roll about world X) is the
/// quaternion's rotation. With that matrix's forward `(cy·cp, ·, ·)`, left
/// `(−sy·cp, ·, ·)` and up `(−sp, −cp·sr, cp·cr)`: pitch from up's x, roll
/// from up's y and z, yaw from forward's and left's x.
pub fn euler_of_quaternion(q: RealQuaternion) -> RealEulerAngles3d {
    let (x, y, z, w) = (q.i, q.j, q.k, q.w);
    let forward_x = 1.0 - 2.0 * (y * y + z * z);
    let left_x = 2.0 * (x * y - w * z);
    let up = [2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)];
    let pitch = (-up[0]).clamp(-1.0, 1.0).asin();
    if pitch.cos() < 1e-4 {
        // Straight up or down: yaw and roll turn about the same line; all of
        // it is yaw (from left, which no roll then moves out of the plane).
        let left_y = 1.0 - 2.0 * (x * x + z * z);
        return RealEulerAngles3d { yaw: (-left_x).atan2(left_y), pitch, roll: 0.0 };
    }
    RealEulerAngles3d { yaw: (-left_x).atan2(forward_x), pitch, roll: (-up[1]).atan2(up[2]) }
}

fn apply(m: &mut ScenarioModel, placement: PlacementSlot, o: &Halo2EnvironmentObject, group: u32) {
    let name = m.object_names.iter().position(|n| !o.scenario_object_name.is_empty() && n.name.eq_ignore_ascii_case(&o.scenario_object_name)).map(|i| i as u16);
    let p = m.placements.edit(placement);
    if p.flags.lock_type_to_env_object
        && let Some(definition) = &o.definition
    {
        let existing = m.palettes.get(p.source, p.kind).iter().flatten().find(|entry| entry.path.eq_ignore_ascii_case(&definition.path));
        p.definition = Some(existing.cloned().unwrap_or_else(|| TagReference { group: Some(group), path: definition.path.clone() }));
    }
    p.position = o.translation;
    p.rotation = euler_of_quaternion(o.rotation);
    if name.is_some() {
        p.name = name;
    }
}

/// The sync and create for BSP `bsp` (module doc).
pub(crate) fn scenario_structure_objects_sync_halo2(m: &mut ScenarioModel, bsp: BspIndex, objects: &[Halo2EnvironmentObject]) {
    let mut taken = vec![false; objects.len()];
    for ty in object_type_definitions(m.game).iter().filter(|ty| ty.object_type.is_placeable()) {
        let t = ty.object_type;
        let group = u32::from_be_bytes(ty.group_tag);
        // The sync.
        let from_structure = |p: &Placement| p.kind == t && p.id_source == Some(ObjectIdSource::Structure) && !p.flags.never_placed;
        let rows: Vec<PlacementSlot> = m.placements.living().filter(|(_, p)| from_structure(p)).map(|(slot, _)| slot).collect();
        for slot in rows {
            let p = &m.placements[slot];
            let (origin, unique_id) = (p.origin_bsp, p.unique_id);
            let lock_type = p.flags.lock_type_to_env_object;
            let lock_transform = p.flags.lock_transform_to_env_object;
            match origin {
                None => m.placements.edit(slot).flags.never_placed = true,
                Some(b) if b == bsp => {
                    let found = objects.iter().enumerate().find(|(k, o)| !taken[*k] && o.unique_id as u32 == unique_id).map(|(k, _)| k);
                    match found {
                        Some(k) if !lock_type || objects[k].exported_type.is_none() || objects[k].exported_type == Some(t) => {
                            taken[k] = true;
                            apply(m, slot, &objects[k], group);
                        }
                        // Retyped: deleted here, re-created as its new type.
                        Some(_) => m.placements.edit(slot).flags.never_placed = true,
                        None if lock_type || lock_transform => m.placements.edit(slot).flags.never_placed = true,
                        None => {}
                    }
                }
                Some(_) => {}
            }
        }
        // The create.
        for (k, o) in objects.iter().enumerate() {
            if taken[k] || o.exported_type != Some(t) {
                continue;
            }
            taken[k] = true;
            let block_index = FIRST_COPIED_ROW + m.placements.slots() as u32;
            let slot = m.placements.push(Placement {
                kind: t,
                definition: None,
                name: None,
                position: o.translation,
                rotation: euler_of_quaternion(o.rotation),
                scale: 1.0,
                flags: PlacementFlags {
                    lock_type_to_env_object: true,
                    lock_transform_to_env_object: true,
                    lock_name_to_env_object: true,
                    ..PlacementFlags::default()
                },
                stored_can_attach: BspMask::EMPTY,
                manual_bsps: BspMask::EMPTY,
                origin_bsp: Some(bsp),
                unique_id: o.unique_id as u32,
                source: PlacementSource::Scenario,
                editor_folder: None,
                parent: None,
                variant: None,
                change_colors: None,
                device: None,
                multiplayer: None,
                id_source: Some(ObjectIdSource::Structure),
                bsp_policy: BspPolicy::Default,
                block_index,
                bounds: None,
                palette: None,
                editing_bsp: None,
                stored_pose: None,
                light_airprobe: None,
                lightmap_policy: None,
                light_channels: u32::MAX,
                sound: None,
                gone: false,
            });
            apply(m, slot, o, group);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn group_tags_map_to_types() {
        assert_eq!(object_type_of_group(u32::from_be_bytes(*b"mach")), Some(ObjectType::Machine));
        assert_eq!(object_type_of_group(u32::from_be_bytes(*b"scen")), Some(ObjectType::Scenery));
        assert_eq!(object_type_of_group(u32::from_be_bytes(*b"proj")), Some(ObjectType::Projectile), "Halo 2 has projectiles (M 0xEAB48C, ida_q_halo2.md section 4)");
        assert_eq!(object_type_of_group(u32::from_be_bytes(*b"term")), None);
    }

    /// The angles read back through the placement matrix give the
    /// quaternion's axes (yaw, pitch and roll all set; the control: the
    /// identity and a quarter yaw below).
    #[test]
    fn quaternion_round_trips_through_the_placement_matrix() {
        use crate::render::render_objects_static_lighting_halo2::rotate_euler;
        let (h, s) = (0.3f32, 0.5f32);
        let n = (h * h + s * s + 0.2 * 0.2 + 0.8 * 0.8f32).sqrt();
        let q = RealQuaternion { i: h / n, j: s / n, k: 0.2 / n, w: 0.8 / n };
        let (x, y, z, w) = (q.i, q.j, q.k, q.w);
        let forward = [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)];
        let up = [2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)];
        let e = euler_of_quaternion(q);
        let (f, u) = (rotate_euler(e, [1.0, 0.0, 0.0]), rotate_euler(e, [0.0, 0.0, 1.0]));
        for k in 0..3 {
            assert!((f[k] - forward[k]).abs() < 1e-4 && (u[k] - up[k]).abs() < 1e-4, "{e:?}: {f:?} {forward:?} / {u:?} {up:?}");
        }
    }

    #[test]
    fn quaternion_to_euler() {
        // 90° about z: yaw π/2.
        let h = std::f32::consts::FRAC_1_SQRT_2;
        let e = euler_of_quaternion(RealQuaternion { i: 0.0, j: 0.0, k: h, w: h });
        assert!((e.yaw - std::f32::consts::FRAC_PI_2).abs() < 1e-5 && e.pitch.abs() < 1e-5 && e.roll.abs() < 1e-5, "{e:?}");
        // Identity.
        let i = euler_of_quaternion(RealQuaternion { i: 0.0, j: 0.0, k: 0.0, w: 1.0 });
        assert!(i.yaw.abs() < 1e-6 && i.pitch.abs() < 1e-6 && i.roll.abs() < 1e-6);
    }
}
