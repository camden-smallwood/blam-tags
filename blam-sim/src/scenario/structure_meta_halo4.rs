//! Halo 4's `structure_meta` merge: each scenario BSP's `structure metadata`
//! (`smet`) copied into the scenario at load (Halo 4's
//! `structures/structuremetadata.cpp`; no Ares counterpart). Package H4-E
//! (E-A left the stub). The prefab merge is
//! `structures::structure_prefabs_halo4`.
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

use blam_tags::math::{RealArgbColor, RealEulerAngles3d, RealPoint3d, RealQuaternion};
use blam_tags::{TagFieldData, TagStruct};

use crate::geometry::geometry_sampling::quaternion_basis;
use crate::models::render_model_markers::RenderModelPreviewMarker;
use crate::scenario::scenario_level_assembly_halo4::Halo4AttachedAtFlag;
use crate::objects::object_placement::ObjectType;
use crate::scenario::scenario::{
    BspPolicy, CutsceneFlag, DeviceData, MergeSource, ObjectIdSource, ObjectName, Placement, PlacementFlags, PlacementSource, ScenarioModel,
};
use crate::scenario::scenario_constants::{BspIndex, BspMask};
use crate::structures::structures::tag_ref_field;
use crate::tag_files::{BackendTags, TagRef};

/// A `scenario attached effects` or `scenario attached lens flares` element.
#[derive(Debug, Clone, PartialEq)]
pub struct AttachedMarker {
    /// The cutscene flag it sits at (a [`ScenarioModel::cutscene_flags`]
    /// index).
    pub flag: u32,
    pub tag: TagRef,
    pub bsp: BspIndex,
}

/// A `scenario attached light cones` element.
#[derive(Debug, Clone, PartialEq)]
pub struct AttachedLightCone {
    pub flag: u32,
    pub light_cone: Option<TagRef>,
    pub color: RealArgbColor,
    pub length: f32,
    pub width: f32,
    pub intensity: f32,
    pub intensity_curve: Option<TagRef>,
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

/// A quaternion's yaw, pitch and roll (`quaternion_to_euler_angles`, M
/// `0x1400B03B0` with ε = 0.0001).
pub fn quaternion_to_euler(q: RealQuaternion) -> RealEulerAngles3d {
    let (x, y, z, w) = (q.i, q.j, q.k, q.w);
    let zz = z * z;
    let xx = x * x;
    let s = z * x - y * w;
    let ww = w * w;
    let yy = y * y;
    let mut twice = s + s;
    let xy2 = yy + xx;
    let norm = (xy2 + zz) + ww;
    if twice - -1.0 < 0.0 {
        twice = -1.0;
    }
    if twice - 1.0 >= 0.0 {
        twice = 1.0;
    }
    let mut ratio = twice / norm;
    if ratio - -1.0 < 0.0 {
        ratio = -1.0;
    }
    if ratio - 1.0 >= 0.0 {
        ratio = 1.0;
    }
    let mut pitch = ratio.asin();
    let (yaw, roll);
    if 0.0001 <= (s.abs() - 0.5).abs() {
        let r = x * w + z * y;
        roll = (r + r).atan2((zz - xy2) + ww);
        let a = z * w + x * y;
        yaw = (a + a).atan2(((xx - yy) - zz) + ww);
    } else {
        roll = 0.0;
        let sign = if s == 0.0 { 0.0 } else { s.signum() };
        yaw = x.atan2(w) * (sign + sign);
        pitch = sign * 1.570_796_4;
    }
    RealEulerAngles3d { yaw, pitch, roll }
}

/// A rotation's yaw, pitch and roll (`matrix4x3_rotation_to_angles`, M
/// `0x1401EBC60`, Ares `math/matrix_math.cpp:297`), from forward, left, up.
pub fn rotation_to_angles(basis: [[f32; 3]; 3]) -> RealEulerAngles3d {
    let [forward, left, up] = basis;
    let pitch = -up[0].clamp(-1.0, 1.0).asin();
    let c = pitch.cos();
    if c > 0.0001 {
        let roll = (-(up[1] / c)).atan2(up[2] / c);
        let yaw = (-(left[0] / c)).atan2(forward[0] / c);
        RealEulerAngles3d { yaw, pitch, roll }
    } else {
        RealEulerAngles3d { yaw: forward[1].atan2(left[1]), pitch, roll: 0.0 }
    }
}

/// The placement type a definition's group gives
/// (`object_type_from_group_tag`); `None` for a group with no scenario block.
pub fn object_type_from_group(group: &str) -> Option<ObjectType> {
    Some(match group {
        "biped" => ObjectType::Biped,
        "vehicle" => ObjectType::Vehicle,
        "weapon" => ObjectType::Weapon,
        "equipment" => ObjectType::Equipment,
        "device_terminal" => ObjectType::Terminal,
        "scenery" => ObjectType::Scenery,
        "device_machine" => ObjectType::Machine,
        "device_control" => ObjectType::Control,
        "device_dispenser" => ObjectType::Dispenser,
        "sound_scenery" => ObjectType::SoundScenery,
        "crate" => ObjectType::Crate,
        "creature" => ObjectType::Creature,
        "giant" => ObjectType::Giant,
        "effect_scenery" => ObjectType::EffectScenery,
        "spawner" => ObjectType::Spawner,
        _ => return None,
    })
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

/// Merge every scenario BSP's `structure_meta` into `m` (Halo 4), in BSP
/// order. Placements are inserted at the end of their type's run in
/// [`ScenarioModel::placements`] (which keeps the family's creation order),
/// with every placement index in [`ScenarioModel::object_names`] moved to
/// match. Run after the child-scenario merge.
pub fn structure_meta_merge_halo4(p: &BackendTags, m: &mut ScenarioModel) -> StructureMetaMerge {
    let mut out = StructureMetaMerge::default();
    for b in 0..m.bsps.len() {
        let Some(r) = m.bsps[b].structure_metadata.clone() else { continue };
        let Ok(bsp) = BspIndex::try_from(b) else { continue };
        let tag = match p.read_tag_shared(&r.group, &r.path) {
            Ok(t) => t,
            Err(e) => {
                out.warnings.push(format!("bsp {b} {}: {e}", r.path));
                continue;
            }
        };
        out.tags_read += 1;
        let source = PlacementSource::Merged(m.merges.sources.len() as u16);
        let root = tag.root();
        let blocks = ["Effects markers", "Light Cones", "Objects", "Airprobes"].iter().map(|name| ((*name).to_owned(), block_len(&root, name))).collect();
        m.merges.sources.push(MergeSource { group: r.group.clone(), path: r.path, blocks });
        copy_markers(m, &root, bsp, &mut out);
        copy_objects(m, &root, bsp, source, &mut out);
        copy_airprobes(&root, bsp, &mut out);
    }
    out
}

fn block_len(root: &TagStruct<'_>, name: &str) -> usize {
    root.field_path(name).and_then(|f| f.as_block()).map_or(0, |b| b.len())
}

/// Each element of the block `name`.
fn elements<'a>(root: &TagStruct<'a>, name: &str) -> Vec<TagStruct<'a>> {
    root.field_path(name).and_then(|f| f.as_block()).map(|b| b.iter().collect()).unwrap_or_default()
}

fn read_argb(e: &TagStruct<'_>, name: &str) -> RealArgbColor {
    match e.field(name).and_then(|f| f.value()) {
        Some(TagFieldData::RealArgbColor(c)) => c,
        _ => RealArgbColor::default(),
    }
}

/// A new cutscene flag; its index.
fn add_flag(m: &mut ScenarioModel, e: &TagStruct<'_>, out: &mut StructureMetaMerge) -> u32 {
    m.cutscene_flags.push(CutsceneFlag {
        name: e.read_string("marker name").unwrap_or_default(),
        position: e.read_point3d("position"),
        facing: quaternion_to_euler(e.read_quat("rotation")),
    });
    out.flags_added += 1;
    (m.cutscene_flags.len() - 1) as u32
}

/// `CopyMarkers`. The model's cutscene flags carry no source BSP, so the
/// engine's deletion of BSP `bsp`'s earlier flags is not modelled (none of
/// the kit's 2,098 has one); the attached blocks an earlier copy of this BSP
/// filled are dropped.
fn copy_markers(m: &mut ScenarioModel, root: &TagStruct<'_>, bsp: BspIndex, out: &mut StructureMetaMerge) {
    out.attached_effects.retain(|a| a.bsp != bsp);
    out.attached_lens_flares.retain(|a| a.bsp != bsp);
    out.light_cones.retain(|a| a.bsp != bsp);
    for e in elements(root, "Effects markers") {
        let flag = add_flag(m, &e, out);
        match tag_ref_field(&e, "optional attached effect") {
            Some(t) if t.group == "effect" => out.attached_effects.push(AttachedMarker { flag, tag: t, bsp }),
            Some(t) if t.group == "lens_flare" => out.attached_lens_flares.push(AttachedMarker { flag, tag: t, bsp }),
            _ => out.bare_markers += 1,
        }
    }
    for e in elements(root, "Light Cones") {
        let light_cone = tag_ref_field(&e, "light cone tag");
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
            intensity_curve: tag_ref_field(&e, "intensity curve"),
            bsp,
        });
    }
}

/// `CopyObjects`: delete BSP `bsp`'s structure placements, then append one
/// placement per `Objects` element.
fn copy_objects(m: &mut ScenarioModel, root: &TagStruct<'_>, bsp: BspIndex, source: PlacementSource, out: &mut StructureMetaMerge) {
    // DeleteOldObjects.
    let keep: Vec<bool> = m.placements.iter().map(|pl| !(pl.id_source == Some(ObjectIdSource::Structure) && pl.origin_bsp == Some(bsp))).collect();
    let deleted = keep.iter().filter(|k| !**k).count();
    if deleted > 0 {
        let mut map = vec![None; m.placements.len()];
        let mut next = 0u32;
        for (slot, k) in map.iter_mut().zip(&keep) {
            if *k {
                *slot = Some(next);
                next += 1;
            }
        }
        let mut i = 0;
        m.placements.retain(|_| {
            i += 1;
            keep[i - 1]
        });
        for name in &mut m.object_names {
            name.placement = name.placement.and_then(|p| map.get(p as usize).copied().flatten());
        }
        out.placements_deleted += deleted;
    }

    // AddNewObjects.
    let palette: Vec<Option<TagRef>> = elements(root, "Object Palette").iter().map(|e| tag_ref_field(e, "definition")).collect();
    for e in elements(root, "Objects") {
        let Some(entry) = e.read_int_any("palette_index").filter(|&i| i >= 0) else {
            out.warnings.push(format!("bsp {bsp}: structure object {} has palette entry == NONE", e.read_string("name").unwrap_or_default()));
            continue;
        };
        let definition = palette.get(entry as usize).cloned().flatten();
        let Some(kind) = definition.as_ref().and_then(|d| object_type_from_group(&d.group)) else {
            out.warnings.push(format!("bsp {bsp}: structure object {entry} has no valid object type"));
            continue;
        };
        let variant = if copies_variant(kind) { e.read_string_id("variant name") } else { None };
        let block_index = m.placements.iter().filter(|pl| pl.kind == kind).count() as u32;
        let placement = Placement {
            kind,
            definition,
            name: None,
            position: e.read_point3d("translation"),
            rotation: rotation_to_angles(quaternion_basis(e.read_quat("rotation"))),
            scale: e.read_real("scale").unwrap_or(0.0),
            flags: PlacementFlags { lock_type_to_env_object: true, lock_transform_to_env_object: true, lock_name_to_env_object: true, ..Default::default() },
            stored_can_attach: BspMask(0),
            manual_bsps: BspMask(0),
            origin_bsp: Some(bsp),
            unique_id: e.read_int_any("unique id").unwrap_or(0) as u32,
            source,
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
        };
        let at = insert_placement(m, placement);
        out.placements_added += 1;
        // A new `object names` element unless one already holds the name.
        if let Some(name) = e.read_string_id("scenario object name") {
            if m.object_names.iter().any(|n| n.name.eq_ignore_ascii_case(&name)) {
                out.duplicate_names += 1;
            } else {
                m.object_names.push(ObjectName { name, placement: Some(at as u32) });
                m.placements[at].name = Some((m.object_names.len() - 1) as u16);
                out.names_added += 1;
            }
        }
    }
}

/// Insert `p` after the last placement of its type (else before the first
/// placement of a later type in creation order); returns its index, with
/// every later index in the object names moved up by one.
fn insert_placement(m: &mut ScenarioModel, p: Placement) -> usize {
    let order = ObjectType::creation_order(m.family);
    let rank = |k: ObjectType| order.iter().position(|&o| o == k).unwrap_or(order.len());
    let mine = rank(p.kind);
    let at = m.placements.iter().position(|q| rank(q.kind) > mine).unwrap_or(m.placements.len());
    m.placements.insert(at, p);
    for name in &mut m.object_names {
        if let Some(i) = name.placement.as_mut()
            && *i as usize >= at
        {
            *i += 1;
        }
    }
    at
}

/// `CopyAirprobes`: each `Airprobes` element, for BSP `bsp`.
fn copy_airprobes(root: &TagStruct<'_>, bsp: BspIndex, out: &mut StructureMetaMerge) {
    out.airprobes.retain(|a| a.bsp != bsp);
    for e in elements(root, "Airprobes") {
        out.airprobes.push(StructureAirprobe {
            position: e.read_point3d("airprobe position"),
            name: e.read_string_id("airprobe name").unwrap_or_default(),
            bsp,
        });
    }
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
    crate::math::bounds::frame([forward, crate::math::bounds::cross(up, forward), up], position, 1.0)
}

/// The flagged effects `EffectsSpawnScenarioEffects` creates, in list
/// order: each with a tag, unless one of the same tag (letter case folded)
/// already stands at the same point [the point comparison's tolerance is
/// not read: exact].
pub fn spawned_flag_effects(effects: &[Halo4AttachedAtFlag]) -> Vec<&Halo4AttachedAtFlag> {
    let mut spawned: Vec<&Halo4AttachedAtFlag> = Vec::new();
    for effect in effects {
        if effect.tag.path.is_empty() {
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
        use crate::render::render_objects_static_lighting::euler_basis;
        use blam_tags::math::{RealEulerAngles3d, RealQuaternion};
        let near = |a: &[f32], b: [f32; 3]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-4);
        let launch_pad = RealQuaternion { i: -0.365283, j: -0.000000000000000022367137, k: -0.9308965, w: 0.00000000000000005700098 };
        let ridge = RealQuaternion { i: 0.30031478, j: -0.6461943, k: -0.63600403, w: 0.29621428 };
        let marker_2 = RealQuaternion { i: -0.13882121, j: -0.3378763, k: -0.35377556, w: 0.86105233 };
        for q in [launch_pad, ridge, marker_2] {
            let a = quaternion_to_euler(q);
            let t = flag_transform([0.0; 3], [a.yaw, a.pitch, a.roll]);
            let [forward, left, up] = quaternion_basis(q);
            assert!(near(&t[..3], forward), "forward {:?} vs the quaternion's {forward:?}", &t[..3]);
            assert!(near(&t[6..9], left), "up {:?} vs the quaternion's left {left:?}", &t[6..9]);
            assert!(near(&t[3..6], up.map(|v| -v)), "left {:?} vs the quaternion's down", &t[3..6]);
        }
        let pad = quaternion_to_euler(launch_pad);
        let t = flag_transform([162.615, 93.3352, 6.0714], [pad.yaw, pad.pitch, pad.roll]);
        assert!(t[0] < -0.7 && t[2] > 0.6, "the launch pad points up and west: {:?}", &t[..3]);
        let control = euler_basis(RealEulerAngles3d { yaw: pad.yaw, pitch: pad.pitch, roll: pad.roll });
        assert!(control[0][2] < -0.6, "the control: the placements' basis points the pad down ({:?})", control[0]);
        let a = quaternion_to_euler(ridge);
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
