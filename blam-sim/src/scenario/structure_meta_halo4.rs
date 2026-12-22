//! Halo 4's `structure_meta` merge: each scenario BSP's `structure metadata`
//! (`smet`) copied into the scenario at load (Halo 4's
//! `structures/structuremetadata.cpp`; no Ares counterpart). The prefab merge
//! is `structures::structure_prefabs_halo4`.
//!
//! `StructureMetadata::CopyDataToScenario(scenario, bsp)` (X `0x82D85898`, M
//! `0x1401622B0`) runs for every `structure bsps[i]` whose `structure
//! metadata` is set:
//!
//! - `CopyMarkers` (X `0x82D85D40`, M `0x140162460`): the cutscene flags whose
//!   `source bsp` is `i` are deleted first (and the attached blocks that name
//!   them); each `Effects markers` element becomes a cutscene flag (name,
//!   position, facing from its quaternion, source BSP `i`), and with an
//!   `effe` reference a `scenario attached effects` element, with a `lens`
//!   reference a `scenario attached lens flares` element; each `Light Cones`
//!   element becomes a cutscene flag and a `scenario attached light cones`
//!   element;
//! - `CopyObjects` (X `0x82D86EA0`): `DeleteOldObjects` (placements whose
//!   object id says structure, BSP `i`), `UpdateObjectPalettes`, then
//!   `AddNewObjects` (X `0x82D87828`): each `Objects` element with a palette
//!   entry becomes a placement of the type its definition's group names,
//!   appended to that type's block, with `lock type`, `lock transform` and
//!   `lock name to env. object` set, object id (structure, BSP `i`, `unique
//!   id`), and `CopyScenarioObjectFromStructureObject` (X `0x82D87F18`, M
//!   `0x140162F40`): position, scale, rotation (quaternion → matrix →
//!   angles), the variant for the types of mask `0x2BD7`, and a new object
//!   name unless the name is already taken (then none);
//! - `CopyAirprobes` (X `0x82D86A00`): the scenario airprobes of BSP `i`
//!   deleted, then each `Airprobes` element appended with BSP `i + 1`.
//!
//! The loose kit scenarios hold none of this (2-h4 §1.5, §8.7): no
//! structure placement, no attached block, and none of the 2,098 cutscene
//! flags has a source BSP, so the deletions find nothing.

use std::sync::Arc;

use blam_tags::math::matrix_math::{quaternion_basis, quaternion_to_euler_angles, rotation_to_angles};
use blam_tags::math::{RealArgbColor, RealPoint3d};
use blam_tags::{TagFieldData, TagStruct};
use blam_tags_definitions::runtime::TagReference;

use crate::models::render_model_markers::RenderModelPreviewMarker;
use crate::objects::object_placement::ObjectType;
use crate::objects::object_types::object_type_from_group_tag;
use crate::scenario::scenario::{
    BspPolicy, CutsceneFlag, DeviceData, ObjectIdSource, ObjectName, Placement, PlacementFlags, PlacementSource, ScenarioModel,
};
use crate::scenario::scenario_constants::{BspIndex, BspMask, FIRST_COPIED_ROW, PlacementSlot};
use crate::scenario::scenario_layers::reference;
use crate::scenario::scenario_level_assembly::AttachedThing;
use crate::sky_atm::atmosphere::AttachmentKind;
use crate::tag_files::Tags;

/// A `scenario attached effects` or `scenario attached lens flares` element.
#[derive(Debug, Clone, PartialEq)]
pub struct AttachedMarker {
    /// The cutscene flag it sits at (a [`ScenarioModel::cutscene_flags`]
    /// index).
    pub flag: u32,
    pub tag: TagReference,
    pub bsp: BspIndex,
}

/// A `scenario attached light cones` element.
#[derive(Debug, Clone, PartialEq)]
pub struct AttachedLightCone {
    pub flag: u32,
    pub light_cone: Option<TagReference>,
    pub color: RealArgbColor,
    pub length: f32,
    pub width: f32,
    pub intensity: f32,
    pub intensity_curve: Option<TagReference>,
    pub bsp: BspIndex,
}

/// A scenario airprobe from a `structure_meta`.
#[derive(Debug, Clone, PartialEq)]
pub struct StructureAirprobe {
    pub position: RealPoint3d,
    pub name: String,
    pub bsp: BspIndex,
}

/// What the merge added beside the placements, names and cutscene flags it
/// writes into the [`ScenarioModel`] (which has no blocks for these).
#[derive(Debug, Clone, Default)]
pub struct StructureMetaMerge {
    pub attached_effects: Vec<AttachedMarker>,
    pub attached_lens_flares: Vec<AttachedMarker>,
    pub light_cones: Vec<AttachedLightCone>,
    pub airprobes: Vec<StructureAirprobe>,
    /// Effects markers whose attached reference is neither an effect nor a
    /// lens flare (or NONE): a cutscene flag only.
    pub bare_markers: usize,
    pub placements_added: usize,
    pub names_added: usize,
    /// Objects whose name another object already holds (left unnamed, as
    /// the engine does).
    pub duplicate_names: usize,
    pub flags_added: usize,
    pub placements_deleted: usize,
    /// `smet` tags read.
    pub tags_read: usize,
    pub warnings: Vec<String>,
}

impl StructureMetaMerge {
    /// What starts at the cutscene flags of the `active` BSPs, for
    /// `LevelAssembly::attached`: the lens flares, then the effects
    /// ([`spawned_flag_effects`]). `flags` are the merged model's.
    pub(super) fn attached(&self, flags: &[CutsceneFlag], active: BspMask) -> Vec<AttachedThing> {
        let at_flags = |markers: &[AttachedMarker], kind: AttachmentKind| -> Vec<AttachedThing> {
            let markers = markers.iter().filter(|marker| active.contains(marker.bsp));
            markers
                .filter_map(|marker| {
                    let flag = flags.get(marker.flag as usize)?;
                    Some(AttachedThing {
                        kind,
                        tag: marker.tag.clone(),
                        bsp: marker.bsp,
                        flag: marker.flag,
                        position: [flag.position.x, flag.position.y, flag.position.z],
                        facing: [flag.facing.yaw, flag.facing.pitch, flag.facing.roll],
                    })
                })
                .collect()
        };
        let mut out = at_flags(&self.attached_lens_flares, AttachmentKind::LensFlare);
        let effects = at_flags(&self.attached_effects, AttachmentKind::Effect);
        out.extend(spawned_flag_effects(&effects).into_iter().cloned());
        out
    }
}

/// The types whose variant name the copy writes (mask `0x2BD7` over Halo 4's
/// type enum: biped, vehicle, weapon, terminal, machine, control,
/// dispenser, sound scenery, creature, effect scenery). The engine also
/// requires the type's placement struct to reach the permutation data
/// (184 bytes); that size test is not repeated here.
fn copies_variant(kind: ObjectType) -> bool {
    use ObjectType::*;
    matches!(kind, Biped | Vehicle | Weapon | Terminal | Machine | Control | Dispenser | SoundScenery | Creature | EffectScenery)
}

/// Merge every scenario BSP's `structure_meta` into `m`, in BSP order.
/// `ScenarioModel::load` runs it once, after the child scenarios: the new
/// placements stand behind every other of their type and the new names behind
/// the merged ones. The placements are of the scenario, as the game's are, and
/// numbered from [`FIRST_COPIED_ROW`]: no element holds them.
pub(crate) fn structure_meta_merge_halo4(tags: &Tags, m: &mut ScenarioModel) -> StructureMetaMerge {
    let mut out = StructureMetaMerge::default();
    for b in 0..m.bsps.len() {
        let Some(r) = m.bsps[b].structure_metadata.clone() else { continue };
        let Ok(bsp) = BspIndex::try_from(b) else { continue };
        let Some(tag) = tags.noted(tags.tag(&r)) else { continue };
        out.tags_read += 1;
        let root = tag.root();
        copy_markers(m, &root, bsp, &mut out);
        copy_objects(m, &root, bsp, &mut out);
        copy_airprobes(&root, bsp, &mut out);
    }
    for warning in &out.warnings {
        tags.note(warning.as_str());
    }
    out
}

fn read_argb(e: &TagStruct<'_>, name: &str) -> RealArgbColor {
    match e.field(name).and_then(|f| f.value()) {
        Some(TagFieldData::RealArgbColor(c)) => c,
        _ => RealArgbColor::default(),
    }
}

/// A new cutscene flag; its index.
fn add_flag(m: &mut ScenarioModel, e: &TagStruct<'_>, out: &mut StructureMetaMerge) -> u32 {
    let index = m.cutscene_flags.len() as u32;
    Arc::make_mut(&mut m.cutscene_flags).push(CutsceneFlag {
        name: e.read_string("marker name").unwrap_or_default(),
        position: e.read_point3d("position"),
        facing: quaternion_to_euler_angles(e.read_quat("rotation")),
    });
    out.flags_added += 1;
    index
}

/// `CopyMarkers`. The model's cutscene flags carry no source BSP, so the
/// engine's deletion of BSP `bsp`'s earlier flags is not modelled (none of
/// the kit's 2,098 has one); the attached blocks an earlier copy of this BSP
/// filled are dropped.
fn copy_markers(m: &mut ScenarioModel, root: &TagStruct<'_>, bsp: BspIndex, out: &mut StructureMetaMerge) {
    out.attached_effects.retain(|a| a.bsp != bsp);
    out.attached_lens_flares.retain(|a| a.bsp != bsp);
    out.light_cones.retain(|a| a.bsp != bsp);
    for e in root.elements("Effects markers") {
        let flag = add_flag(m, &e, out);
        match reference(e, "optional attached effect") {
            Some(t) if t.group == Some(u32::from_be_bytes(*b"effe")) => out.attached_effects.push(AttachedMarker { flag, tag: t, bsp }),
            Some(t) if t.group == Some(u32::from_be_bytes(*b"lens")) => out.attached_lens_flares.push(AttachedMarker { flag, tag: t, bsp }),
            _ => out.bare_markers += 1,
        }
    }
    for e in root.elements("Light Cones") {
        let light_cone = reference(e, "light cone tag");
        // A cone with no tag stops the copy (`Invalid light cone tag
        // detected while loading light cone markers`).
        if light_cone.is_none() {
            out.warnings.push(format!("bsp {bsp}: a light cone with no tag stopped the light cone copy"));
            break;
        }
        let flag = add_flag(m, &e, out);
        out.light_cones.push(AttachedLightCone {
            flag,
            light_cone,
            color: read_argb(&e, "light color"),
            length: e.read_real("length").unwrap_or(0.0),
            width: e.read_real("width").unwrap_or(0.0),
            intensity: e.read_real("intensity").unwrap_or(0.0),
            intensity_curve: reference(e, "intensity curve"),
            bsp,
        });
    }
}

/// The type whose block holds placements of `definition`, by its group
/// (`object_type_from_group_tag`); a projectile has none.
fn placed_type(m: &ScenarioModel, definition: &TagReference) -> Option<ObjectType> {
    let group = definition.group?;
    object_type_from_group_tag(m.game, group.to_be_bytes()).filter(|kind| kind.is_placeable())
}

/// `CopyObjects`: delete BSP `bsp`'s structure placements, then append one
/// placement per `Objects` element.
fn copy_objects(m: &mut ScenarioModel, root: &TagStruct<'_>, bsp: BspIndex, out: &mut StructureMetaMerge) {
    // DeleteOldObjects.
    let from_this_bsp = |row: &Placement| row.id_source == Some(ObjectIdSource::Structure) && row.origin_bsp == Some(bsp);
    let old: Vec<PlacementSlot> = m.placements.living().filter(|(_, row)| from_this_bsp(row)).map(|(slot, _)| slot).collect();
    if !old.is_empty() {
        for slot in &old {
            m.placements.edit(*slot).gone = true;
        }
        for name in Arc::make_mut(&mut m.object_names).iter_mut() {
            name.placement = name.placement.filter(|at| !old.contains(&PlacementSlot(*at)));
        }
        out.placements_deleted += old.len();
    }

    // AddNewObjects.
    let palette: Vec<Option<TagReference>> = root.elements("Object Palette").into_iter().map(|e| reference(e, "definition")).collect();
    for e in root.elements("Objects") {
        let Some(entry) = e.read_int_any("palette_index").and_then(|i| usize::try_from(i).ok()) else {
            out.warnings.push(format!("bsp {bsp}: structure object {} has palette entry == NONE", e.read_string("name").unwrap_or_default()));
            continue;
        };
        let definition = palette.get(entry).cloned().flatten();
        let Some(kind) = definition.as_ref().and_then(|definition| placed_type(m, definition)) else {
            out.warnings.push(format!("bsp {bsp}: structure object {entry} has no valid object type"));
            continue;
        };
        let variant = if copies_variant(kind) { e.read_string_id("variant name") } else { None };
        let block_index = FIRST_COPIED_ROW + m.placements.slots() as u32;
        let slot = m.placements.push(Placement {
            kind,
            definition,
            name: None,
            position: e.read_point3d("translation"),
            rotation: rotation_to_angles(quaternion_basis(e.read_quat("rotation"))),
            scale: e.read_real("scale").unwrap_or(0.0),
            flags: PlacementFlags { lock_type_to_env_object: true, lock_transform_to_env_object: true, lock_name_to_env_object: true, ..Default::default() },
            stored_can_attach: BspMask::EMPTY,
            manual_bsps: BspMask::EMPTY,
            origin_bsp: Some(bsp),
            unique_id: e.read_int_any("unique id").unwrap_or(0) as u32,
            source: PlacementSource::Scenario,
            editor_folder: None,
            parent: None,
            variant,
            change_colors: None,
            device: kind.is_device().then(DeviceData::default),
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
        out.placements_added += 1;
        // A new `object names` element unless one already holds the name.
        if let Some(name) = e.read_string_id("scenario object name") {
            if m.object_names.iter().any(|n| n.name.eq_ignore_ascii_case(&name)) {
                out.duplicate_names += 1;
            } else {
                m.placements.edit(slot).name = u16::try_from(m.object_names.len()).ok();
                Arc::make_mut(&mut m.object_names).push(ObjectName { name, placement: Some(slot.0) });
                out.names_added += 1;
            }
        }
    }
}

/// `CopyAirprobes`: each `Airprobes` element, for BSP `bsp`.
fn copy_airprobes(root: &TagStruct<'_>, bsp: BspIndex, out: &mut StructureMetaMerge) {
    out.airprobes.retain(|a| a.bsp != bsp);
    for e in root.elements("Airprobes") {
        out.airprobes.push(StructureAirprobe {
            position: e.read_point3d("airprobe position"),
            name: e.read_string_id("airprobe name").unwrap_or_default(),
            bsp,
        });
    }
}

// ---------------------------------------------------------------------------
// The `light_cone` a marker names

/// The load step of a `light_cone` tag (Halo 4 0x1406D88B0, Halo 2
/// Anniversary 0x1406D6FA0) on its `far fade range` and `far fade cutoff`:
/// the range is at least 0.0001, so the fade never divides by 0, and the
/// cutoff at least 0, where 0 is a cone that does not fade.
pub fn light_cone_postprocess(far_fade_range: f32, far_fade_cutoff: f32) -> (f32, f32) {
    (far_fade_range.max(1e-4), far_fade_cutoff.max(0.0))
}

// ---------------------------------------------------------------------------
// The effects `structure_meta` starts at its cutscene flags
// (`EffectsSpawnScenarioEffects`): which start, and their frame and markers

const IDENTITY_AXES: [[f32; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// The forward and up `EffectsSpawnScenarioEffects` hands its effect
/// vector from a flag's facing (yaw, pitch, roll):
/// `Vectors3dFromEulerAngles3dYPR` (X 0x829F8A40, M 0x1400A8660). The
/// facing comes from the marker's quaternion (`quaternion_to_euler`), whose
/// roll sits a quarter turn off the quaternion's own up: this "up" is the
/// quaternion's left, and the game keeps it.
pub fn flag_vectors(facing: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let [yaw, pitch, roll] = facing;
    let (sy, cy) = yaw.sin_cos();
    let (sp, cp) = pitch.sin_cos();
    let (sr, cr) = roll.sin_cos();
    let forward = [cp * cy, cp * sy, sp];
    let up = [-sr * cy * sp - cr * sy, -sr * sy * sp + cr * cy, sr * cp];
    (forward, up)
}

/// A flag's frame at its position, scale 1: the effect vector's forward and
/// up ([`flag_vectors`]) through `matrix4x3_from_point_and_vectors`, as
/// `effect_marker_list_get_marker` (X 0x82F10CD0) builds each location's
/// matrix (left = up × forward).
pub fn flag_transform(position: [f32; 3], facing: [f32; 3]) -> [f32; 12] {
    let (forward, up) = flag_vectors(facing);
    blam_tags::math::matrix_math::frame([forward, blam_tags::math::real_math::cross(up, forward), up], position, 1.0)
}

/// The effects of `things` that `EffectsSpawnScenarioEffects` creates, in
/// list order: each with a tag, unless one of the same tag (letter case
/// folded) already stands at the same point [the point comparison's
/// tolerance is not read: exact].
pub fn spawned_flag_effects(things: &[AttachedThing]) -> Vec<&AttachedThing> {
    let mut spawned: Vec<&AttachedThing> = Vec::new();
    for effect in things {
        if effect.kind != AttachmentKind::Effect || effect.tag.path.is_empty() {
            continue;
        }
        let standing = spawned.iter().any(|known| known.position == effect.position && known.tag.path.eq_ignore_ascii_case(&effect.tag.path));
        if !standing {
            spawned.push(effect);
        }
    }
    spawned
}

/// The markers an effect started at a flag locates at, in the flag's space:
/// every location name in `names` at the flag's origin along the flag's own
/// axes. The spawn's one effect vector is the flag, so no name (`gravity`
/// and `up` included) finds another (module doc).
pub fn flag_markers(names: &[String]) -> Vec<RenderModelPreviewMarker> {
    names
        .iter()
        .map(|name| RenderModelPreviewMarker {
            name: name.clone(),
            node_index: 0,
            position: [0.0; 3],
            axes: IDENTITY_AXES,
            scale: 1.0,
            only_under: None,
        })
        .collect()
}

#[cfg(test)]
mod flag_tests {
    use super::*;

    /// Only what an active BSP places starts, the lens flares first, and an
    /// effect named twice at one point starts once.
    #[test]
    fn a_flags_things_start_once_and_with_their_bsp() {
        use blam_tags::math::RealEulerAngles3d;
        let flag = |x: f32| CutsceneFlag { name: String::new(), position: RealPoint3d { x, y: 0.0, z: 0.0 }, facing: RealEulerAngles3d { yaw: 1.0, pitch: 0.0, roll: 0.0 } };
        let marker = |group: &[u8; 4], path: &str, flag: u32, bsp: BspIndex| AttachedMarker {
            flag,
            tag: TagReference { group: Some(u32::from_be_bytes(*group)), path: path.to_owned() },
            bsp,
        };
        let merge = StructureMetaMerge {
            attached_effects: vec![
                marker(b"effe", r"fx\steam", 0, 0),
                marker(b"effe", r"FX\Steam", 1, 0),
                marker(b"effe", r"fx\steam", 2, 0),
                marker(b"effe", r"fx\fire", 2, 3),
            ],
            attached_lens_flares: vec![marker(b"lens", r"fx\sun", 2, 0), marker(b"lens", r"fx\sun", 9, 0)],
            ..StructureMetaMerge::default()
        };
        // Flags 0 and 1 are one point; there is no flag 9.
        let flags = [flag(5.0), flag(5.0), flag(7.0)];
        let started = |active: BspMask| -> Vec<(AttachmentKind, u32)> { merge.attached(&flags, active).iter().map(|thing| (thing.kind, thing.flag)).collect() };
        assert_eq!(started(BspMask::single(0)), [(AttachmentKind::LensFlare, 2), (AttachmentKind::Effect, 0), (AttachmentKind::Effect, 2)]);
        assert_eq!(started(BspMask::single(3)), [(AttachmentKind::Effect, 2)]);
        assert_eq!(merge.attached(&flags, BspMask::single(3))[0].facing, [1.0, 0.0, 0.0]);
    }

    /// Stored zeros become a range that can be divided by and no fade; what a
    /// tag sets stays.
    #[test]
    fn a_light_cones_far_fade_can_be_divided_by() {
        assert_eq!(light_cone_postprocess(0.0, 0.0), (1e-4, 0.0));
        assert_eq!(light_cone_postprocess(-3.0, -1.0), (1e-4, 0.0));
        assert_eq!(light_cone_postprocess(10.0, 50.0), (10.0, 50.0));
    }

    /// A flag's frame stands at the flag and turns by its facing as the
    /// game's spawn does (`Vectors3dFromEulerAngles3dYPR`, then left = up ×
    /// forward): no facing looks down +x with up on +y; a quarter yaw turns
    /// forward onto +y (the control: the unturned forward stays on +x).
    #[test]
    fn a_flag_places_and_turns_its_effect() {
        let still = flag_transform([1.0, 2.0, 3.0], [0.0; 3]);
        assert_eq!(&still[9..], &[1.0, 2.0, 3.0]);
        assert_eq!(&still[..3], &[1.0, 0.0, 0.0]);
        assert_eq!(&still[6..9], &[0.0, 1.0, 0.0], "up of no facing is +y");
        assert_eq!(&still[3..6], &[0.0, 0.0, -1.0], "left = up × forward");
        let turned = flag_transform([0.0; 3], [std::f32::consts::FRAC_PI_2, 0.0, 0.0]);
        assert!(turned[0].abs() < 1e-6 && (turned[1] - 1.0).abs() < 1e-6, "forward {:?}", &turned[..3]);
        assert!((turned[6] + 1.0).abs() < 1e-6, "up onto −x: {:?}", &turned[6..9]);
        assert_ne!(still[..3], turned[..3]);
    }

    /// z11_valhalla's `structure_meta` markers (quaternions copied from the
    /// kit tag) through the cutscene flag's facing (`quaternion_to_euler`)
    /// and the spawn's vectors: forward is the quaternion's forward, the
    /// effect's up the quaternion's left, its left the quaternion's down.
    /// The east launch pad (`fx_launchpad_rt_04`) points up and west, away
    /// from its base at x 162; the waterfall ridge's sheet stands upright.
    /// The control: the placements' `euler_basis` of the same facing points
    /// the launch pad down into its base (the reported backwards man cannon)
    /// and lays the waterfall's up sideways.
    #[test]
    fn valhalla_markers_face_as_the_game_turns_them() {
        use blam_tags::math::matrix_math::euler_basis;
        use blam_tags::math::{RealEulerAngles3d, RealQuaternion};
        let near = |a: &[f32], b: [f32; 3]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-4);
        let launch_pad = RealQuaternion { i: -0.365283, j: -0.000000000000000022367137, k: -0.9308965, w: 0.00000000000000005700098 };
        let ridge = RealQuaternion { i: 0.30031478, j: -0.6461943, k: -0.63600403, w: 0.29621428 };
        let marker_2 = RealQuaternion { i: -0.13882121, j: -0.3378763, k: -0.35377556, w: 0.86105233 };
        for q in [launch_pad, ridge, marker_2] {
            let a = quaternion_to_euler_angles(q);
            let t = flag_transform([0.0; 3], [a.yaw, a.pitch, a.roll]);
            let [forward, left, up] = quaternion_basis(q);
            assert!(near(&t[..3], forward), "forward {:?} vs the quaternion's {forward:?}", &t[..3]);
            assert!(near(&t[6..9], left), "up {:?} vs the quaternion's left {left:?}", &t[6..9]);
            assert!(near(&t[3..6], up.map(|v| -v)), "left {:?} vs the quaternion's down", &t[3..6]);
        }
        let pad = quaternion_to_euler_angles(launch_pad);
        let t = flag_transform([162.615, 93.3352, 6.0714], [pad.yaw, pad.pitch, pad.roll]);
        assert!(t[0] < -0.7 && t[2] > 0.6, "the launch pad points up and west: {:?}", &t[..3]);
        let control = euler_basis(RealEulerAngles3d { yaw: pad.yaw, pitch: pad.pitch, roll: pad.roll });
        assert!(control[0][2] < -0.6, "the control: the placements' basis points the pad down ({:?})", control[0]);
        let a = quaternion_to_euler_angles(ridge);
        let t = flag_transform([0.0; 3], [a.yaw, a.pitch, a.roll]);
        assert!(t[8] > 0.99, "the ridge sheet's up is the world's: {:?}", &t[6..9]);
        let control = euler_basis(RealEulerAngles3d { yaw: a.yaw, pitch: a.pitch, roll: a.roll });
        assert!(control[2][2].abs() < 0.1, "the control: the placements' basis lays it sideways ({:?})", control[2]);
    }

    /// Every location, `gravity` included, sits at the flag's origin on the
    /// flag's own axes: the spawn's one effect vector is the flag, and a
    /// name no vector carries falls back to it (`effect_build_locations`).
    #[test]
    fn every_location_takes_the_flag() {
        let names = vec![String::new(), "Gravity".to_owned(), "up".to_owned(), "smoke_marker".to_owned()];
        let markers = flag_markers(&names);
        assert_eq!(markers.len(), 4);
        assert!(markers.iter().all(|m| m.position == [0.0; 3] && m.scale == 1.0 && m.axes == IDENTITY_AXES));
        assert_eq!(markers.iter().map(|m| m.name.as_str()).collect::<Vec<_>>(), ["", "Gravity", "up", "smoke_marker"]);
        assert!(flag_markers(&[]).is_empty(), "the control: no names, no markers");
    }
}
