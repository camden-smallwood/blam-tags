//! Writing the scenario: the field paths an editor writes a placement or a
//! subject element through, the new element Sapien's create tool makes, and
//! the scenario document's own placements for an editor's diff. No Ares
//! counterpart (Ares has no editor code): the new-element rules are read from
//! each game's MCC Sapien and cited where they are used.
//!
//! Every path is a schema name, resolved in the tag's own layout (a kit tag
//! saved in an older layout may lack an optional field; that field is then
//! `None`, never guessed). Enums are written by option name (`editor`,
//! `scenery`), never by number.
//!
//! An edit is addressed as (tag, block, index): the scenario's own block, or
//! the block of a merged tag (a Halo 2 to Reach resource tag, a Halo CE or
//! Halo 4 child scenario), whose block names differ ([`TagRole`]). The
//! resource's names come from the subject table
//! ([`crate::scenario::scenario_subjects`]), the one place that spells them.
//!
//! # A new placement's object id (MCC Sapien)
//!
//! Every game from Halo 2 on gives a new placement `object id / source` =
//! `editor`, `object id / type` = its object type, `name` NONE, and a unique
//! id built from the scenario's `object_salts[type] / salt` (post-incremented:
//! the salt is a document edit too, [`SaltEdit`]) and the time:
//!
//! | Game | Unique id | Origin BSP |
//! |---|---|---|
//! | Halo CE | no object id | – |
//! | Halo 2 | `salt \| (time << 8) & 0xFFFC0000`, salt ≤ 0x3FFFF (M `0x572540`, caller `0x473A26`) | the editor's current BSP (`0xF1B0CC`, compared by `ide_frame_switch_bsp_command`) |
//! | Halo 3 | `salt \| (bsp + 1) << 14 \| (time << 9) & 0xFFF80000`, salt ≤ 0x3FFF, bsp NONE for a new element (S `0x1403EB730`, `0x1403EAF70`; caller `0x1400BE870`) | NONE |
//! | ODST | as Halo 3 (S `0x14044B3B0`, `0x14044A800`; caller `0x1400CD2F0`, which also sets `editing bound to bsp` NONE) | NONE |
//! | Reach | as Halo 2 (S `0x1404471E0`; caller `0x14019CF90`) | NONE |
//! | Halo 4, H2AMP | Reach's id, then hashed: lookup3 over `layer tag path ++ u32 type ++ u32 id`, initval −1 (S `0x1404EF360`, hash `0x1404A9E80`; caller `0x14019AC20`; H2AMP `0x1404ED4F0`) | NONE |
//!
//! `time` is `time64(0)` (seconds), truncated to 32 bits before the shift.
//! Halo 4's layer path is the tag of the scenario layer tree's current layer
//! (`GScenarioLayerTree` +24, a tag handle; its name string is hashed).
//! ODST's and Reach's load-time check (ODST `0x14044BCE0`, Reach
//! `0x140447F30`) re-ids any two elements of one type block whose ids are
//! equal (`c_object_identifier::is_equal`: type, source, unique id, and
//! origin BSP for structure objects): ids are unique per type block.

use std::fmt::{self, Write as _};

use blam_tags::game::GameId;
use blam_tags::math::{RealEulerAngles3d, RealPoint3d};
use blam_tags::{
    TagBlockElement, TagFieldData, TagFieldDefinition, TagFieldPath, TagFile, TagStruct, TagStructDefinition, TagStructMut, clean_field_name,
};

use crate::objects::object_placement::ObjectType;
use crate::scenario::scenario::{MergeLog, Placement, PlacementSource, ScenarioError, scenario_load};
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_subjects::{ElementIndex, NameField, Orientation, SubjectBlock, SubjectBlockId, row};
use crate::tag_files::{TagLoadError, TagProvider};

// ---------------------------------------------------------------------------
// Addresses

/// Which tag an edit goes to.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum EditTag {
    /// The scenario document itself.
    Scenario,
    /// A merged tag: a resource tag (`scenario_scenery_resource` …) or a
    /// child scenario (`scenario`), by its group name and tag path.
    Merged { group: String, path: String },
}

/// Which block names a tag uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TagRole {
    /// A scenario: the root, or a Halo CE / Halo 4 child.
    Scenario,
    /// A `scenario_*_resource` tag of this group (`scenerys`, `names` …).
    Resource(&'static str),
}

/// One placement: its tag, block (by object type) and index in that block.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PlacementAddress {
    pub tag: EditTag,
    pub kind: ObjectType,
    pub index: u32,
}

/// One subject element (marker, volume, AI point …), addressed the same way.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SubjectAddress {
    pub tag: EditTag,
    pub block: SubjectBlockId,
    pub index: ElementIndex,
}

/// The tag a source names: `Merged(i)` is `merges.sources[i]`.
pub fn edit_tag_of(source: PlacementSource, merges: &MergeLog) -> Option<EditTag> {
    match source {
        PlacementSource::Scenario => Some(EditTag::Scenario),
        PlacementSource::Merged(i) => merges.sources.get(i as usize).map(|s| EditTag::Merged { group: s.group.clone(), path: s.path.clone() }),
    }
}

/// A placement's address (`None` when its merge source is not in `merges`).
pub fn address_of(p: &Placement, merges: &MergeLog) -> Option<PlacementAddress> {
    Some(PlacementAddress { tag: edit_tag_of(p.source, merges)?, kind: p.kind, index: p.block_index })
}

/// The block names a tag uses, by its group. Halo 4's `structure_meta`
/// objects are not scenario blocks and have no role (`None`).
pub fn role_of(tag: &EditTag) -> Option<TagRole> {
    match tag {
        EditTag::Scenario => Some(TagRole::Scenario),
        EditTag::Merged { group, .. } if group == "scenario" => Some(TagRole::Scenario),
        EditTag::Merged { group, .. } => crate::scenario::scenario_resources::RESOURCE_TYPES.iter().find(|k| k.group == group).map(|k| TagRole::Resource(k.group)),
    }
}

// ---------------------------------------------------------------------------
// Errors

/// Why an edit path or write was refused.
#[derive(Debug, Clone, PartialEq)]
pub enum EditError {
    /// The game has no block for this object type.
    NoRow { game: GameId, kind: ObjectType },
    /// The paths are for one object type and the address names another.
    KindMismatch { paths: ObjectType, address: ObjectType },
    /// The paths are for one tag role and the address's tag has another.
    RoleMismatch { paths: TagRole, address: Option<TagRole> },
    /// A block or field this needs is not in the tag's layout, by path.
    Unresolved(String),
    /// The element is not there.
    OutOfRange { block: String, index: u32, len: usize },
    /// A value could not be written or read, and why.
    Value(String),
}

impl fmt::Display for EditError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EditError::NoRow { game, kind } => write!(f, "{} has no {kind:?} block", game.as_str()),
            EditError::KindMismatch { paths, address } => write!(f, "{paths:?} paths cannot write a {address:?} placement"),
            EditError::RoleMismatch { paths, address } => write!(f, "paths for {paths:?} cannot write a tag of role {address:?}"),
            EditError::Unresolved(p) => write!(f, "`{p}` is not in this tag's layout"),
            EditError::OutOfRange { block, index, len } => write!(f, "{block}[{index}] is out of range ({len} elements)"),
            EditError::Value(why) => f.write_str(why),
        }
    }
}

impl std::error::Error for EditError {}

// ---------------------------------------------------------------------------
// Placement paths

/// The fields of one placement block, by schema name, as resolved in one
/// tag's layout: the inverse of `read_placements`. Field paths are relative
/// to the element; `None` is a field this layout does not have.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlacementPaths {
    pub game: GameId,
    pub kind: ObjectType,
    pub role: TagRole,
    /// The block at the tag root (`scenery`; a resource's `scenerys`).
    pub block: &'static str,
    /// The palette block at the tag root.
    pub palette: &'static str,
    /// The reference in a palette entry.
    pub palette_reference: &'static str,
    /// The element's palette index (`type`).
    pub type_index: &'static str,
    /// The element's object name index (`name`).
    pub name: &'static str,
    pub position: &'static str,
    /// Euler angles, radians.
    pub rotation: &'static str,
    pub scale: Option<&'static str>,
    /// `object data/placement flags`; Halo CE's `not placed`.
    pub placement_flags: Option<&'static str>,
    /// `permutation data/variant name`; Halo CE's `desired permutation` (a number).
    pub variant: Option<&'static str>,
    pub unique_id: Option<&'static str>,
    pub origin_bsp: Option<&'static str>,
    pub id_type: Option<&'static str>,
    pub id_source: Option<&'static str>,
    pub editor_folder: Option<&'static str>,
    /// ODST's `editing bound to bsp`.
    pub editing_bound_to_bsp: Option<&'static str>,
}

/// The object type's option name in `object id / type` (the same name in
/// every game that has the type).
pub fn object_type_option(kind: ObjectType) -> &'static str {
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

/// The paths of `kind`'s block in a tag of `role` whose root layout is
/// `root` (`TagFile::definitions().root_struct()`).
pub fn placement_paths(root: TagStructDefinition<'_>, game: GameId, kind: ObjectType, role: TagRole) -> Result<PlacementPaths, EditError> {
    let r = row(game, SubjectBlockId::Object(kind)).ok_or(EditError::NoRow { game, kind })?;
    let palette_fields = r.palette.ok_or(EditError::NoRow { game, kind })?;
    let (block, palette) = match role {
        TagRole::Scenario => (r.block[0], palette_fields.block),
        TagRole::Resource(group) => match r.resource {
            Some(res) if res.group == group => (res.block, res.palette.unwrap_or(palette_fields.block)),
            _ => return Err(EditError::Unresolved(format!("{group}: no {kind:?} block"))),
        },
    };
    let element = def_field(root, block).and_then(|f| f.as_block()).map(|b| b.struct_definition()).ok_or_else(|| EditError::Unresolved(block.to_owned()))?;
    if def_field(root, palette).and_then(|f| f.as_block()).is_none() {
        return Err(EditError::Unresolved(palette.to_owned()));
    }
    let has = |p: &'static str| def_field(element, p).map(|_| p);
    let need = |p: &'static str| has(p).ok_or_else(|| EditError::Unresolved(format!("{block}/{p}")));
    let name = match r.name {
        Some(NameField::ObjectName(n)) => n,
        _ => "name",
    };
    let halo1 = game == GameId::HaloCe;
    let o = |p: &'static str, ce: &'static str| if halo1 { ce } else { p };
    let mut paths = PlacementPaths {
        game,
        kind,
        role,
        block,
        palette,
        palette_reference: palette_fields.reference,
        type_index: need(palette_fields.index)?,
        name: need(name)?,
        position: need(o("object data/position", "position"))?,
        rotation: need(o("object data/rotation", "rotation"))?,
        scale: if halo1 { None } else { has("object data/scale") },
        placement_flags: has(o("object data/placement flags", "not placed")),
        variant: has(o("permutation data/variant name", "desired permutation")),
        unique_id: None,
        origin_bsp: None,
        id_type: None,
        id_source: None,
        editor_folder: if halo1 { None } else { has("object data/editor folder") },
        editing_bound_to_bsp: if halo1 { None } else { has("object data/editing bound to bsp") },
    };
    if !halo1 {
        paths.unique_id = Some(need("object data/object id/unique id")?);
        paths.origin_bsp = Some(need("object data/object id/origin bsp index")?);
        paths.id_type = Some(need("object data/object id/type")?);
        paths.id_source = Some(need("object data/object id/source")?);
    }
    Ok(paths)
}

impl PlacementPaths {
    /// `scenery[12]`.
    pub fn element_path(&self, index: u32) -> String {
        format!("{}[{index}]", self.block)
    }

    /// `scenery[12]/object data/position`.
    pub fn field_path(&self, index: u32, field: &str) -> String {
        format!("{}[{index}]/{field}", self.block)
    }

    /// The same field as the Tag Fields tab addresses it (`name#ordinal`,
    /// `[index]` on block hops), resolved in this tag.
    pub fn positional_path(&self, root: TagStruct<'_>, index: u32, field: &str) -> Result<String, EditError> {
        positional_path(root, &self.field_path(index, field))
    }

    /// Refuse an address these paths do not describe.
    pub fn check(&self, address: &PlacementAddress) -> Result<(), EditError> {
        if address.kind != self.kind {
            return Err(EditError::KindMismatch { paths: self.kind, address: address.kind });
        }
        let role = role_of(&address.tag);
        if role != Some(self.role) {
            return Err(EditError::RoleMismatch { paths: self.role, address: role });
        }
        Ok(())
    }
}

/// A `/` path with `name[i]` block hops rewritten as `name#ordinal[i]`,
/// every field resolved by clean name in `root`'s data (a container for
/// every segment but the last).
pub fn positional_path(root: TagStruct<'_>, path: &str) -> Result<String, EditError> {
    let mut out = TagFieldPath::new();
    let mut at = root;
    let mut segments = path.split('/').peekable();
    while let Some(segment) = segments.next() {
        let last = segments.peek().is_none();
        let (name, index) = split_index(segment);
        let field = at
            .fields()
            .find(|f| clean_field_name(f.name()) == name && (last || f.as_struct().is_some() || f.as_block().is_some() || f.as_array().is_some()))
            .ok_or_else(|| EditError::Unresolved(path.to_owned()))?;
        out.push_field(&field);
        if let Some(i) = index {
            out = out.with_index(i);
        }
        if last {
            break;
        }
        at = match index {
            Some(i) => field.as_block().and_then(|b| b.element(i)).or_else(|| field.as_array().and_then(|a| a.element(i))),
            None => field.as_struct(),
        }
        .ok_or_else(|| EditError::Unresolved(path.to_owned()))?;
    }
    Ok(out.to_string())
}

fn split_index(segment: &str) -> (&str, Option<usize>) {
    match segment.strip_suffix(']').and_then(|s| s.rsplit_once('[')) {
        Some((name, i)) => match i.parse() {
            Ok(i) => (name, Some(i)),
            Err(_) => (segment, None),
        },
        None => (segment, None),
    }
}

/// The field at `path` in a layout, matched by clean name: the first field
/// of that name, a container for every segment but the last.
fn def_field<'a>(root: TagStructDefinition<'a>, path: &str) -> Option<TagFieldDefinition<'a>> {
    let mut at = root;
    let mut segments = path.split('/').peekable();
    while let Some(segment) = segments.next() {
        let last = segments.peek().is_none();
        let field = at.fields().find(|f| clean_field_name(f.name()) == segment && (last || container(f).is_some()))?;
        if last {
            return Some(field);
        }
        at = container(&field)?;
    }
    None
}

fn container<'a>(f: &TagFieldDefinition<'a>) -> Option<TagStructDefinition<'a>> {
    f.as_struct().or_else(|| f.as_block().map(|b| b.struct_definition())).or_else(|| f.as_array().map(|a| a.struct_definition()))
}

// ---------------------------------------------------------------------------
// Transforms

/// A placement's transform as stored.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlacementTransform {
    pub position: RealPoint3d,
    /// Radians.
    pub rotation: RealEulerAngles3d,
    /// `None`: leave it (Halo CE has none).
    pub scale: Option<f32>,
}

fn block_len(root: TagStruct<'_>, block: &str) -> Option<usize> {
    root.field(block).and_then(|f| f.as_block()).map(|b| b.len())
}

fn in_range(root: TagStruct<'_>, paths: &PlacementPaths, index: u32) -> Result<(), EditError> {
    let len = block_len(root, paths.block).ok_or_else(|| EditError::Unresolved(paths.block.to_owned()))?;
    if (index as usize) < len { Ok(()) } else { Err(EditError::OutOfRange { block: paths.block.to_owned(), index, len }) }
}

/// The transform of element `index`.
pub fn read_placement_transform(root: TagStruct<'_>, paths: &PlacementPaths, index: u32) -> Result<PlacementTransform, EditError> {
    in_range(root, paths, index)?;
    let value = |field: &str| root.field_path(&paths.field_path(index, field)).and_then(|f| f.value()).ok_or_else(|| EditError::Unresolved(paths.field_path(index, field)));
    let position = match value(paths.position)? {
        TagFieldData::RealPoint3d(p) => p,
        other => return Err(EditError::Value(format!("{}: {:?}, not a point", paths.position, other.field_type()))),
    };
    let rotation = match value(paths.rotation)? {
        TagFieldData::RealEulerAngles3d(r) => r,
        other => return Err(EditError::Value(format!("{}: {:?}, not euler angles", paths.rotation, other.field_type()))),
    };
    let scale = match paths.scale {
        Some(s) => match value(s)? {
            TagFieldData::Real(v) => Some(v),
            other => return Err(EditError::Value(format!("{s}: {:?}, not a real", other.field_type()))),
        },
        None => None,
    };
    Ok(PlacementTransform { position, rotation, scale })
}

fn set(root: &mut TagStructMut<'_>, path: &str, value: TagFieldData) -> Result<(), EditError> {
    root.field_path_mut(path).ok_or_else(|| EditError::Unresolved(path.to_owned()))?.set(value).map_err(|e| EditError::Value(format!("{path}: {e:?}")))
}

/// Write `t` into the element `address` names. Refused (nothing written)
/// when the address is another object type or tag role than the paths', the
/// element is not there, or `t` carries a scale the layout has no field for.
pub fn write_placement_transform(root: &mut TagStructMut<'_>, paths: &PlacementPaths, address: &PlacementAddress, t: &PlacementTransform) -> Result<(), EditError> {
    paths.check(address)?;
    in_range(root.as_ref(), paths, address.index)?;
    if t.scale.is_some() && paths.scale.is_none() {
        return Err(EditError::Unresolved(format!("{}/scale", paths.block)));
    }
    let i = address.index;
    set(root, &paths.field_path(i, paths.position), TagFieldData::RealPoint3d(t.position))?;
    set(root, &paths.field_path(i, paths.rotation), TagFieldData::RealEulerAngles3d(t.rotation))?;
    if let (Some(s), Some(path)) = (t.scale, paths.scale) {
        set(root, &paths.field_path(i, path), TagFieldData::Real(s))?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// New placements

/// What the editor needs to make a new id ([`next_unique_id`]).
#[derive(Debug, Clone, Copy)]
pub struct UniqueIdContext<'a> {
    /// `time64(0)`: seconds since the epoch.
    pub time: i64,
    /// Halo 4 / H2AMP: the current scenario layer's tag path (the scenario's
    /// own path when no layer is chosen).
    pub layer_tag_path: &'a str,
}

/// The salt write a new id makes: `object_salts[type] / salt` in the
/// scenario (always the scenario, also for a placement a resource tag holds).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SaltEdit {
    /// By name: `object_salts[6]/salt`.
    pub path: String,
    /// The Tag Fields form, resolved in the scenario.
    pub positional_path: String,
    pub value: i32,
}

/// A new placement's unique id and the salt edit that goes with it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewUniqueId {
    pub unique_id: i32,
    pub salt: SaltEdit,
}

/// The unique id Sapien gives a new `kind` placement (module docs), read
/// from the scenario's salts. `Ok(None)` for Halo CE (no object ids).
pub fn next_unique_id(scenario_root: TagStruct<'_>, game: GameId, kind: ObjectType, ctx: &UniqueIdContext<'_>) -> Result<Option<NewUniqueId>, EditError> {
    if game == GameId::HaloCe {
        return Ok(None);
    }
    let defs = scenario_root.definition();
    let paths = placement_paths(defs, game, kind, TagRole::Scenario)?;
    let type_field = def_field(defs, &format!("{}/{}", paths.block, paths.id_type.unwrap_or_default())).ok_or_else(|| EditError::Unresolved("object id/type".into()))?;
    let option = object_type_option(kind);
    let type_index = type_field
        .option_names()
        .position(|n| clean_field_name(n) == option)
        .ok_or_else(|| EditError::Unresolved(format!("object id/type option `{option}`")))?;
    let path = format!("object_salts[{type_index}]/salt");
    let salt = match scenario_root.field_path(&path).and_then(|f| f.value()) {
        Some(TagFieldData::LongInteger(v)) => v,
        Some(other) => return Err(EditError::Value(format!("{path}: {:?}", other.field_type()))),
        None => return Err(EditError::Unresolved(path)),
    };
    let unique_id = editor_unique_id(game, salt, type_index as u32, ctx)?;
    let positional_path = positional_path(scenario_root, &path)?;
    Ok(Some(NewUniqueId { unique_id, salt: SaltEdit { path, positional_path, value: salt.wrapping_add(1) } }))
}

/// The id from a salt (module docs). Refused when the salt is past the
/// game's maximum (Sapien asserts there; its bits would reach the time's).
pub fn editor_unique_id(game: GameId, salt: i32, type_index: u32, ctx: &UniqueIdContext<'_>) -> Result<i32, EditError> {
    let time = ctx.time as u32;
    let (max, id) = match game {
        // H3 S 0x1403EAF70 / ODST S 0x14044A800 with editor bsp NONE: the
        // bsp section (bsp + 1) << 14 is 0.
        GameId::Halo3 | GameId::Halo3Odst => (0x3FFF, (salt as u32) | ((time << 9) & 0xFFF8_0000)),
        GameId::Halo2 | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp => (0x3FFFF, (salt as u32) | ((time << 8) & 0xFFFC_0000)),
        GameId::HaloCe => return Err(EditError::Value("Halo CE placements have no unique id".into())),
        other => return Err(EditError::Value(format!("{} has no editor id rule", other.as_str()))),
    };
    if !(0..=max).contains(&salt) {
        return Err(EditError::Value(format!("object salt {salt} is past the maximum {max}")));
    }
    if matches!(game, GameId::Halo4 | GameId::Halo2Amp) {
        // S 0x1404EF360: path bytes, then the type and the id, little-endian.
        let mut bytes = ctx.layer_tag_path.as_bytes().to_vec();
        bytes.extend_from_slice(&type_index.to_le_bytes());
        bytes.extend_from_slice(&id.to_le_bytes());
        return Ok(sapien_hash(0xFFFF_FFFF, &bytes) as i32);
    }
    Ok(id as i32)
}

/// Halo 4 Sapien's hash (S `0x1404A9E80`): Bob Jenkins' lookup3 over whole
/// little-endian words, with a 1–3 byte tail word read big-endian (the
/// binary's `_byteswap_ulong(w) >> (8 × (4 − n))`).
pub fn sapien_hash(initval: u32, data: &[u8]) -> u32 {
    let rot = |x: u32, k: u32| x.rotate_left(k);
    let word = |b: &[u8]| -> u32 {
        if b.len() >= 4 {
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        } else {
            b.iter().fold(0u32, |acc, &x| (acc << 8) | x as u32)
        }
    };
    let mut len = data.len();
    let init = 0xDEAD_BEEFu32.wrapping_add(len as u32).wrapping_add(initval);
    let (mut a, mut b, mut c) = (init, init, init);
    let mut k = data;
    while len > 12 {
        a = a.wrapping_add(word(&k[0..4]));
        b = b.wrapping_add(word(&k[4..8]));
        c = c.wrapping_add(word(&k[8..12]));
        a = a.wrapping_sub(c) ^ rot(c, 4);
        c = c.wrapping_add(b);
        b = b.wrapping_sub(a) ^ rot(a, 6);
        a = a.wrapping_add(c);
        c = c.wrapping_sub(b) ^ rot(b, 8);
        b = b.wrapping_add(a);
        a = a.wrapping_sub(c) ^ rot(c, 16);
        c = c.wrapping_add(b);
        b = b.wrapping_sub(a) ^ rot(a, 19);
        a = a.wrapping_add(c);
        c = c.wrapping_sub(b) ^ rot(b, 4);
        b = b.wrapping_add(a);
        k = &k[12..];
        len -= 12;
    }
    if len == 0 {
        return c;
    }
    a = a.wrapping_add(word(&k[0..len.min(4)]));
    if len > 4 {
        b = b.wrapping_add(word(&k[4..len.min(8)]));
    }
    if len > 8 {
        c = c.wrapping_add(word(&k[8..len]));
    }
    c = (c ^ b).wrapping_sub(rot(b, 14));
    a = (a ^ c).wrapping_sub(rot(c, 11));
    b = (b ^ a).wrapping_sub(rot(a, 25));
    c = (c ^ b).wrapping_sub(rot(b, 16));
    a = (a ^ c).wrapping_sub(rot(c, 4));
    b = (b ^ a).wrapping_sub(rot(a, 14));
    (c ^ b).wrapping_sub(rot(b, 24))
}

/// A new placement as the create tool makes it.
#[derive(Debug, Clone, PartialEq)]
pub struct NewPlacement {
    pub kind: ObjectType,
    /// Into the tag's own palette.
    pub palette_index: u16,
    pub transform: PlacementTransform,
    /// From [`next_unique_id`]; ignored for Halo CE.
    pub unique_id: Option<i32>,
    /// Halo 2 only: the editor's current BSP (Sapien M `0x473A26`). Every
    /// later game writes NONE whatever this is.
    pub origin_bsp: Option<BspIndex>,
}

/// The element for `BlockOpKind::Paste { at: len, elements: [it] }` on the
/// block of `new.kind` in `tag` (a scenario or, with `role`, a resource
/// tag): the block's default element (block indices NONE, so `name` NONE),
/// with palette index, transform and object id set. `tag` is not changed
/// (the element is made in a copy).
pub fn new_placement_element(tag: &TagFile, game: GameId, role: TagRole, new: &NewPlacement) -> Result<TagBlockElement, EditError> {
    let paths = placement_paths(tag.definitions().root_struct(), game, new.kind, role)?;
    let mut scratch = tag.clone();
    let mut root = scratch.root_mut();
    let index = {
        let mut field = root.field_mut(paths.block).ok_or_else(|| EditError::Unresolved(paths.block.to_owned()))?;
        let mut block = field.as_block_mut().ok_or_else(|| EditError::Unresolved(paths.block.to_owned()))?;
        block.add_element() as u32
    };
    let address = PlacementAddress { tag: EditTag::Scenario, kind: new.kind, index };
    let address = match role {
        TagRole::Scenario => address,
        TagRole::Resource(group) => PlacementAddress { tag: EditTag::Merged { group: group.to_owned(), path: String::new() }, ..address },
    };
    set(&mut root, &paths.field_path(index, paths.type_index), TagFieldData::ShortBlockIndex(new.palette_index as i16))?;
    let transform = PlacementTransform { scale: new.transform.scale.filter(|_| paths.scale.is_some()), ..new.transform };
    write_placement_transform(&mut root, &paths, &address, &transform)?;
    if game != GameId::HaloCe {
        let id = new.unique_id.ok_or_else(|| EditError::Value("a new placement needs a unique id (next_unique_id)".into()))?;
        let field = |p: Option<&'static str>| p.map(|p| paths.field_path(index, p)).ok_or_else(|| EditError::Unresolved("object id".into()));
        set(&mut root, &field(paths.unique_id)?, TagFieldData::LongInteger(id))?;
        let origin = if game == GameId::Halo2 { new.origin_bsp.map_or(-1, i16::from) } else { -1 };
        set(&mut root, &field(paths.origin_bsp)?, TagFieldData::ShortBlockIndex(origin))?;
        for (path, option) in [(field(paths.id_type)?, object_type_option(new.kind)), (field(paths.id_source)?, "editor")] {
            root.field_path_mut(&path)
                .ok_or_else(|| EditError::Unresolved(path.clone()))?
                .set_option(option)
                .map_err(|e| EditError::Value(format!("{path} = {option}: {e:?}")))?;
        }
    }
    let snapshot = root.as_ref().field(paths.block).and_then(|f| f.as_block()).and_then(|b| b.element_snapshot(index as usize));
    snapshot.ok_or_else(|| EditError::Value("the new element could not be copied".into()))
}

// ---------------------------------------------------------------------------
// Subject paths

/// A subject row's fields in a tag of one role (the resource's first hop
/// when a resource holds the block).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubjectPaths {
    pub row: &'static SubjectBlock,
    pub role: TagRole,
}

/// The subject row `id` of `game` in a tag of `role` (`None` when the game
/// has no such row, or the resource does not hold it).
pub fn subject_paths(game: GameId, id: SubjectBlockId, role: TagRole) -> Option<SubjectPaths> {
    let row = row(game, id)?;
    match role {
        TagRole::Scenario => {}
        TagRole::Resource(group) => {
            row.resource.filter(|r| r.group == group)?;
        }
    }
    Some(SubjectPaths { row, role })
}

impl SubjectPaths {
    /// The element's path, one index per hop: `squads[3]/spawn points[1]`.
    pub fn element_path(&self, index: &ElementIndex) -> String {
        let mut out = String::new();
        for (n, (hop, i)) in self.row.block.iter().zip(index.as_slice()).enumerate() {
            let hop = match (n, self.role, self.row.resource) {
                (0, TagRole::Resource(_), Some(r)) => r.block,
                _ => hop,
            };
            if !out.is_empty() {
                out.push('/');
            }
            let _ = write!(out, "{hop}[{i}]");
        }
        out
    }

    /// A field of the element.
    pub fn field_path(&self, index: &ElementIndex, field: &str) -> String {
        format!("{}/{field}", self.element_path(index))
    }

    /// The element's position field (`None` where its shape gives it).
    pub fn position_path(&self, index: &ElementIndex) -> Option<String> {
        self.row.position.map(|p| self.field_path(index, p))
    }

    /// The element's orientation fields, in the row's order (yaw, pitch;
    /// forward, up; one field for the rest).
    pub fn orientation_paths(&self, index: &ElementIndex) -> Vec<String> {
        let fields: Vec<&str> = match self.row.orientation {
            Orientation::None | Orientation::Halo1TriggerVolume => vec![],
            Orientation::Yaw(p) | Orientation::Euler2d(p) | Orientation::Euler3d(p) | Orientation::Quaternion(p) | Orientation::Forward(p) => vec![p],
            Orientation::YawPitch { yaw, pitch } | Orientation::DecalYawPitch { yaw, pitch } => vec![yaw, pitch],
            Orientation::ForwardUp { forward, up } => vec![forward, up],
        };
        fields.into_iter().map(|f| self.field_path(index, f)).collect()
    }

    /// Refuse an address of another block or role.
    pub fn check(&self, address: &SubjectAddress) -> Result<(), EditError> {
        if address.block != self.row.id {
            return Err(EditError::Value(format!("{:?} paths cannot write a {:?} element", self.row.id, address.block)));
        }
        let role = role_of(&address.tag);
        if role != Some(self.role) {
            return Err(EditError::RoleMismatch { paths: self.role, address: role });
        }
        if address.index.as_slice().len() != self.row.depth() {
            return Err(EditError::Value(format!("{:?} needs {} indices", self.row.id, self.row.depth())));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// The document's own placements

/// Serves one scenario document and refuses every other tag, so
/// `scenario_load` reads the document alone: resources and children are
/// logged as missing and the inline blocks kept.
struct DocumentOnly<'a> {
    game: GameId,
    tag: &'a TagFile,
}

/// A path no reference can name: only the document answers to it.
const DOCUMENT_PATH: &str = "\u{0}document";

impl TagProvider for DocumentOnly<'_> {
    fn game(&self) -> GameId {
        self.game
    }

    fn read_tag(&mut self, group: &str, path: &str) -> Result<TagFile, TagLoadError> {
        if group == "scenario" && path == DOCUMENT_PATH {
            Ok(self.tag.clone())
        } else {
            Err(TagLoadError::NotFound(path.into()))
        }
    }
}

/// The scenario document's own placements, read as `scenario_load` reads
/// them (the same `Placement`s, in creation order), with no resource or
/// child merged: every one is `PlacementSource::Scenario`. Copies the tag
/// once.
pub fn read_placements_document(tag: &TagFile, game: GameId) -> Result<Vec<Placement>, ScenarioError> {
    Ok(scenario_load(&mut DocumentOnly { game, tag }, DOCUMENT_PATH)?.placements)
}

/// [`read_placements_document`]'s whole model (BSP list, names, palettes as
/// the document holds them), for a caller that runs the creation rules over
/// the document alone.
pub fn scenario_model_document(tag: &TagFile, game: GameId) -> Result<crate::scenario::scenario::ScenarioModel, ScenarioError> {
    scenario_load(&mut DocumentOnly { game, tag }, DOCUMENT_PATH)
}

// ---------------------------------------------------------------------------
// Tests

#[cfg(test)]
mod tests {
    use blam_tags::test_kits::{definition, definitions_root, kit_tags};

    use super::*;
    use crate::objects::object_placement::{CreationOptions, objects_create_from_scenario};
    use crate::physics::collisions::{BspCollision, BspPointQuery, LevelCollision};
    use crate::scenario::scenario_constants::BspMask;
    use crate::tag_files::BackendTags;

    const GAMES: [GameId; 7] = [GameId::HaloCe, GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp];

    fn empty(game: GameId, group: &str) -> TagFile {
        let path = definition(&format!("{}/{group}.json", game.as_str()));
        TagFile::new(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
    }

    fn ctx() -> UniqueIdContext<'static> {
        UniqueIdContext { time: 1_765_400_000, layer_tag_path: "levels\\test\\edit\\edit" }
    }

    fn transform(game: GameId) -> PlacementTransform {
        PlacementTransform {
            position: RealPoint3d { x: 12.5, y: -3.25, z: 7.0 },
            rotation: RealEulerAngles3d { yaw: 0.5, pitch: -0.25, roll: 0.125 },
            scale: (game != GameId::HaloCe).then_some(1.5),
        }
    }

    /// Paste `new` at the end of its block and apply the salt edit, as one
    /// editor action does.
    fn create(tag: &mut TagFile, game: GameId, role: TagRole, new: &NewPlacement, salt: Option<&SaltEdit>) -> u32 {
        let element = new_placement_element(tag, game, role, new).unwrap_or_else(|e| panic!("{}: {e}", game.as_str()));
        let paths = placement_paths(tag.definitions().root_struct(), game, new.kind, role).expect("paths");
        let mut root = tag.root_mut();
        let mut field = root.field_mut(paths.block).expect("block");
        let mut block = field.as_block_mut().expect("block");
        let at = block.len();
        block.paste_element(at, &element).expect("paste");
        if let Some(s) = salt {
            set(&mut root, &s.path, TagFieldData::LongInteger(s.value)).expect("salt");
        }
        at as u32
    }

    #[test]
    fn every_games_scenery_paths_resolve_and_a_write_reads_back() {
        for game in GAMES {
            let mut tag = empty(game, "scenario");
            let root = tag.definitions().root_struct();
            for kind in [ObjectType::Scenery, ObjectType::Biped, ObjectType::Vehicle, ObjectType::Machine] {
                let paths = placement_paths(root, game, kind, TagRole::Scenario).unwrap_or_else(|e| panic!("{} {kind:?}: {e}", game.as_str()));
                assert_eq!(paths.unique_id.is_some(), game != GameId::HaloCe);
            }
            let id = next_unique_id(tag.root(), game, ObjectType::Scenery, &ctx()).expect("id");
            let new = NewPlacement {
                kind: ObjectType::Scenery,
                palette_index: 0,
                transform: transform(game),
                unique_id: id.as_ref().map(|i| i.unique_id),
                origin_bsp: Some(0),
            };
            let index = create(&mut tag, game, TagRole::Scenario, &new, id.as_ref().map(|i| &i.salt));

            // A moved placement, written through the paths, read back by the
            // engine's own reader.
            let paths = placement_paths(tag.definitions().root_struct(), game, ObjectType::Scenery, TagRole::Scenario).expect("paths");
            let moved = PlacementTransform { position: RealPoint3d { x: -40.0, y: 2.0, z: 0.5 }, ..transform(game) };
            let address = PlacementAddress { tag: EditTag::Scenario, kind: ObjectType::Scenery, index };
            write_placement_transform(&mut tag.root_mut(), &paths, &address, &moved).expect("write");
            assert_eq!(read_placement_transform(tag.root(), &paths, index).expect("read"), moved);
            let placements = read_placements_document(&tag, game).expect("document read");
            let p = placements.iter().find(|p| p.kind == ObjectType::Scenery && p.block_index == index).expect("the new scenery");
            assert_eq!(p.position, moved.position, "{}", game.as_str());
            assert_eq!(p.rotation, moved.rotation, "{}", game.as_str());
            assert_eq!(p.source, PlacementSource::Scenario);
            assert_eq!(p.name, None, "{}: a new placement has no name", game.as_str());
            if let Some(id) = &id {
                assert_eq!(p.scale, 1.5);
                assert_eq!(p.unique_id as i32, id.unique_id);
                assert_eq!(p.id_source, Some(crate::scenario::scenario::ObjectIdSource::Editor), "{}", game.as_str());
                // Halo 2 keeps the editor's BSP; every later game writes NONE.
                assert_eq!(p.origin_bsp, (game == GameId::Halo2).then_some(0), "{}", game.as_str());
                // The salt moved on, so the next id differs.
                let next = next_unique_id(tag.root(), game, ObjectType::Scenery, &ctx()).expect("id").expect("an id");
                assert_eq!(next.salt.value, id.salt.value + 1);
                assert_ne!(next.unique_id, id.unique_id, "{}", game.as_str());
                eprintln!("{}: scenery[{index}] id {:#010x}, salt path {} ({})", game.as_str(), id.unique_id, id.salt.path, id.salt.positional_path);
            }
            let typed = tag.root().field_path(&paths.field_path(index, paths.id_type.unwrap_or("type"))).and_then(|f| f.enum_option().map(clean_field_name).map(|c| c.into_owned()));
            if game != GameId::HaloCe {
                assert_eq!(typed.as_deref(), Some("scenery"), "{}", game.as_str());
            }
            if game == GameId::Halo3Odst {
                let bound = tag.root().field_path(&paths.field_path(index, paths.editing_bound_to_bsp.expect("odst field"))).and_then(|f| f.value());
                assert!(matches!(bound, Some(TagFieldData::CharBlockIndex(-1))), "{bound:?}");
            }
            // The Tag Fields form names the same field.
            let positional = paths.positional_path(tag.root(), index, paths.position).expect("positional");
            assert!(positional.contains('#'), "{positional}");
            assert!(matches!(tag.root().field_path(&positional).and_then(|f| f.value()), Some(TagFieldData::RealPoint3d(p)) if p == moved.position));
            eprintln!("{}: {positional}", game.as_str());
        }
    }

    #[test]
    fn writing_through_another_kinds_paths_is_refused_by_name() {
        let game = GameId::Halo3;
        let mut tag = empty(game, "scenario");
        let id = next_unique_id(tag.root(), game, ObjectType::Biped, &ctx()).expect("id").expect("an id");
        let new = NewPlacement { kind: ObjectType::Biped, palette_index: 0, transform: transform(game), unique_id: Some(id.unique_id), origin_bsp: None };
        let index = create(&mut tag, game, TagRole::Scenario, &new, Some(&id.salt));
        let before = tag.root().field("bipeds").and_then(|f| f.as_block()).and_then(|b| b.element_snapshot(0)).map(|e| format!("{e:?}"));

        let scenery = placement_paths(tag.definitions().root_struct(), game, ObjectType::Scenery, TagRole::Scenario).expect("paths");
        let biped = PlacementAddress { tag: EditTag::Scenario, kind: ObjectType::Biped, index };
        let err = write_placement_transform(&mut tag.root_mut(), &scenery, &biped, &transform(game)).unwrap_err();
        eprintln!("refused: {err}");
        assert_eq!(err, EditError::KindMismatch { paths: ObjectType::Scenery, address: ObjectType::Biped });
        // A resource address through the scenario's paths.
        let in_resource = PlacementAddress { tag: EditTag::Merged { group: "scenario_bipeds_resource".into(), path: "x".into() }, ..biped };
        let biped_paths = placement_paths(tag.definitions().root_struct(), game, ObjectType::Biped, TagRole::Scenario).expect("paths");
        assert!(matches!(write_placement_transform(&mut tag.root_mut(), &biped_paths, &in_resource, &transform(game)), Err(EditError::RoleMismatch { .. })));
        // Past the block's end.
        let past = PlacementAddress { index: 9, ..biped };
        assert!(matches!(write_placement_transform(&mut tag.root_mut(), &biped_paths, &past, &transform(game)), Err(EditError::OutOfRange { .. })));
        // Nothing was written by any refusal.
        let after = tag.root().field("bipeds").and_then(|f| f.as_block()).and_then(|b| b.element_snapshot(0)).map(|e| format!("{e:?}"));
        assert_eq!(before, after);

        // Halo 4's dispensers on a Halo 3 scenario: no row, and a block the
        // layout lacks is named.
        assert_eq!(placement_paths(tag.definitions().root_struct(), game, ObjectType::Dispenser, TagRole::Scenario).unwrap_err(), EditError::NoRow {
            game,
            kind: ObjectType::Dispenser
        });
        let h4 = placement_paths(empty(GameId::Halo4, "scenario").definitions().root_struct(), GameId::Halo4, ObjectType::Dispenser, TagRole::Scenario);
        assert!(h4.is_ok());
        let h4_row_on_h3 = placement_paths(tag.definitions().root_struct(), GameId::Halo4, ObjectType::Dispenser, TagRole::Scenario).unwrap_err();
        assert_eq!(h4_row_on_h3, EditError::Unresolved("dispensers".into()));
    }

    #[test]
    fn a_placement_in_a_resource_tag_is_addressed_by_its_own_names() {
        // Halo 3's scenery resource: `scenerys`, its own palette.
        for game in [GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach] {
            let group = "scenario_scenery_resource";
            let mut resource = empty(game, group);
            let scenario = empty(game, "scenario");
            let id = next_unique_id(scenario.root(), game, ObjectType::Scenery, &ctx()).expect("id").expect("an id");
            let role = TagRole::Resource(group);
            let new = NewPlacement { kind: ObjectType::Scenery, palette_index: 0, transform: transform(game), unique_id: Some(id.unique_id), origin_bsp: None };
            let index = create(&mut resource, game, role, &new, None);
            let paths = placement_paths(resource.definitions().root_struct(), game, ObjectType::Scenery, role).expect("paths");
            assert_eq!(paths.block, "scenerys");
            let address = PlacementAddress { tag: EditTag::Merged { group: group.into(), path: "levels\\x\\x_scenery".into() }, kind: ObjectType::Scenery, index };
            assert_eq!(role_of(&address.tag), Some(role));
            let moved = PlacementTransform { position: RealPoint3d { x: 1.0, y: 2.0, z: 3.0 }, ..transform(game) };
            write_placement_transform(&mut resource.root_mut(), &paths, &address, &moved).expect("write");
            assert_eq!(read_placement_transform(resource.root(), &paths, index).expect("read"), moved);
            // The scenario's paths do not resolve in the resource.
            assert_eq!(
                placement_paths(resource.definitions().root_struct(), game, ObjectType::Scenery, TagRole::Scenario).unwrap_err(),
                EditError::Unresolved("scenery".into())
            );
            // Subject paths swap the first hop the same way.
            let s = subject_paths(game, SubjectBlockId::Object(ObjectType::Scenery), role).expect("subject paths");
            assert_eq!(s.position_path(&ElementIndex::new(&[index])).as_deref(), Some(format!("scenerys[{index}]/object data/position").as_str()));
            assert!(subject_paths(game, SubjectBlockId::Object(ObjectType::Scenery), TagRole::Resource("scenario_bipeds_resource")).is_none());
        }
    }

    #[test]
    fn subject_paths_name_every_hop() {
        let s = subject_paths(GameId::Halo3, SubjectBlockId::ScriptPoint, TagRole::Scenario).expect("row");
        let i = ElementIndex::new(&[0, 2, 5]);
        assert_eq!(s.position_path(&i).as_deref(), Some("scripting data[0]/point sets[2]/points[5]/position"));
        let flag = subject_paths(GameId::Halo3, SubjectBlockId::CutsceneFlag, TagRole::Scenario).expect("row");
        assert_eq!(flag.orientation_paths(&ElementIndex::new(&[1])).len(), 1);
        let ok = SubjectAddress { tag: EditTag::Scenario, block: SubjectBlockId::ScriptPoint, index: i };
        assert!(s.check(&ok).is_ok());
        let wrong = SubjectAddress { block: SubjectBlockId::CutsceneFlag, ..ok.clone() };
        assert!(s.check(&wrong).is_err());
        let shallow = SubjectAddress { index: ElementIndex::new(&[5]), ..ok };
        assert!(s.check(&shallow).is_err());
    }

    #[test]
    fn unique_ids_follow_each_games_formula() {
        let c = UniqueIdContext { time: 0x1234_5678, layer_tag_path: "a" };
        // H3: (time << 9) & 0xFFF80000 | salt.
        assert_eq!(editor_unique_id(GameId::Halo3, 7, 6, &c).expect("h3") as u32, ((0x1234_5678u32 << 9) & 0xFFF8_0000) | 7);
        assert!(editor_unique_id(GameId::Halo3, 0x4000, 6, &c).is_err());
        assert!(editor_unique_id(GameId::Halo2, 0x4000, 6, &c).is_ok());
        assert_eq!(editor_unique_id(GameId::HaloReach, 9, 6, &c).expect("reach") as u32, ((0x1234_5678u32 << 8) & 0xFFFC_0000) | 9);
        // Halo 4 hashes the path, type and id: a different layer gives another id.
        let a = editor_unique_id(GameId::Halo4, 9, 6, &c).expect("h4");
        let b = editor_unique_id(GameId::Halo4, 9, 6, &UniqueIdContext { layer_tag_path: "b", ..c }).expect("h4");
        assert_ne!(a, b);
        assert_ne!(editor_unique_id(GameId::Halo4, 9, 7, &c).expect("h4"), a);
        // lookup3's hashlittle on whole words: its published check
        // ("Four score and seven years ago" = 0x17770551, initval 0) verified a
        // reference implementation, whose value for the 24-byte prefix (whole
        // words only) this must equal.
        let key = b"Four score and seven years ago";
        assert_eq!(sapien_hash(0, b""), 0xDEAD_BEEF);
        assert_eq!(sapien_hash(0, &key[..24]), 0x4EAA_9B13);
        // The 6-byte tail is read big-endian, so the full key differs from
        // hashlittle's published value.
        assert_eq!(sapien_hash(0, key), 0x4844_6538);
        assert_ne!(sapien_hash(0, key), 0x1777_0551);
    }

    // --- Kits ---------------------------------------------------------------

    /// One gate level per game: a new scenery at a point inside a BSP is
    /// created by the engine's rules over the document; the same scenery
    /// outside every BSP is not (Halo CE: created, but on no BSP; Halo 2
    /// tests no geometry, so its control is an origin BSP that is not active).
    #[test]
    fn a_new_placement_is_created_on_an_active_bsp_and_not_outside() {
        let levels: [(&str, GameId, &str); 6] = [
            ("BLAM_TEST_HCEEK", GameId::HaloCe, "levels\\a10\\a10"),
            ("BLAM_TEST_H2EK", GameId::Halo2, "scenarios\\multi\\lockout\\lockout"),
            ("BLAM_TEST_H3EK", GameId::Halo3, "levels\\multi\\guardian\\guardian"),
            (blam_tags::test_kits::ODST_KIT, GameId::Halo3Odst, "levels\\atlas\\sc100\\sc100"),
            ("BLAM_TEST_HREK", GameId::HaloReach, "levels\\solo\\m60\\m60"),
            ("BLAM_TEST_H4EK", GameId::Halo4, "levels\\multi\\ca_warhouse\\ca_warhouse"),
        ];
        let mut ran = 0;
        for (var, game, path) in levels {
            let Some(tags) = kit_tags(var) else {
                eprintln!("{}: {var} unset, skipped", game.as_str());
                continue;
            };
            let mut kit = BackendTags::kit_folder(game, tags, definitions_root());
            let Ok(mut tag) = kit.read_tag("scenario", path) else {
                eprintln!("{}: {path} not in this kit", game.as_str());
                continue;
            };
            let model = scenario_model_document(&tag, game).expect("document model");
            let mut collision = LevelCollision::new();
            for (i, b) in model.bsps.iter().enumerate() {
                let Some(r) = &b.structure else { continue };
                let Ok(sbsp) = kit.read_tag_shared(&r.group, &r.path) else { continue };
                if let Ok(c) = BspCollision::from_structure_bsp(i as BspIndex, sbsp.root(), game) {
                    collision.insert(c);
                }
            }
            let all = BspMask((1u32 << model.bsps.len().min(31)) - 1);
            // An inside point: an existing scenery's position that a BSP holds.
            let Some(inside) = model.placements.iter().filter(|p| p.kind == ObjectType::Scenery && p.definition.is_some()).find(|p| collision.bsp_containing(all, p.position).is_some()) else {
                panic!("{}: {path}: no scenery inside a BSP", game.as_str());
            };
            let (position, palette) = (inside.position, palette_index_of(&tag, game, inside.block_index));
            let outside = RealPoint3d { x: 90_000.0, y: 90_000.0, z: 90_000.0 };
            let mut created = Vec::new();
            for (label, at, origin) in [("inside", position, Some(0)), ("outside", outside, Some(1))] {
                let mut doc = tag.clone();
                let id = next_unique_id(doc.root(), game, ObjectType::Scenery, &UniqueIdContext { time: 1_765_400_000, layer_tag_path: path }).expect("id");
                let new = NewPlacement {
                    kind: ObjectType::Scenery,
                    palette_index: palette,
                    transform: PlacementTransform { position: at, rotation: RealEulerAngles3d::default(), scale: None },
                    unique_id: id.as_ref().map(|i| i.unique_id),
                    origin_bsp: origin,
                };
                let index = create(&mut doc, game, TagRole::Scenario, &new, id.as_ref().map(|i| &i.salt));
                let model = scenario_model_document(&doc, game).expect("document model");
                let at_placement = model.placements.iter().position(|p| p.kind == ObjectType::Scenery && p.block_index == index).expect("the new placement") as u32;
                // Halo 2's control: only BSP 0 active, the placement's origin BSP is 1.
                let active = if game == GameId::Halo2 { BspMask(1) } else { all };
                let objects = objects_create_from_scenario(&model, active, &CreationOptions::default(), &collision);
                let made = objects.iter().find(|o| o.placement == at_placement).map(|o| o.bsps);
                eprintln!("{}: {path}: {label} scenery[{index}] at {at:?}: {made:?}", game.as_str());
                created.push(made);
            }
            match game {
                GameId::HaloCe => {
                    assert!(created[0].is_some_and(|b| !b.is_empty()), "CE inside: on a BSP");
                    assert_eq!(created[1], Some(BspMask::EMPTY), "CE outside: created on no BSP");
                }
                _ => {
                    assert!(created[0].is_some_and(|b| !b.is_empty()), "{}: inside is created", game.as_str());
                    assert_eq!(created[1], None, "{}: outside is not created", game.as_str());
                }
            }
            ran += 1;
            tag = kit.read_tag("scenario", path).expect("reread");
            let _ = tag;
        }
        eprintln!("{ran} levels");
    }

    fn palette_index_of(tag: &TagFile, game: GameId, index: u32) -> u16 {
        let paths = placement_paths(tag.definitions().root_struct(), game, ObjectType::Scenery, TagRole::Scenario).expect("paths");
        match tag.root().field_path(&paths.field_path(index, paths.type_index)).and_then(|f| f.value()) {
            Some(TagFieldData::ShortBlockIndex(i)) | Some(TagFieldData::ShortInteger(i)) => i as u16,
            other => panic!("palette index {other:?}"),
        }
    }
}
