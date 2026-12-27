//! Writing the scenario: which of its tags an edit goes to, the field paths an
//! editor writes a placement or a subject element through, the new element
//! Sapien's create tool makes, and what an element needs in another tag. No
//! Ares counterpart (Ares has no editor code): the new-element rules are read
//! from each game's MCC Sapien and cited where they are used.
//!
//! Every path is a schema name, resolved in the tag's own layout (a kit tag
//! saved in an older layout may lack an optional field; that field is then
//! `None`, never guessed). Enums are written by option name (`editor`,
//! `scenery`), never by number.
//!
//! An edit is addressed as (tag, block, index): the scenario's own block, or
//! the block of a tag laid over it (a Halo 2 to Reach resource tag, a Halo 4
//! or Halo 2 Anniversary child scenario), whose block names differ
//! ([`TagRole`]). The resource's names come from the subject table
//! ([`crate::scenario::scenario_subjects`]), the one place that spells them.
//!
//! # Which tag holds an element
//!
//! Sapien edits one merged scenario and splits it again when it saves, so an
//! element goes where the game reads it from ([`target_for_new`],
//! [`target_of`]):
//!
//! | Game | Tag |
//! |---|---|
//! | Halo CE | the scenario (children are read by nothing, `0x53F2B0`) |
//! | Halo 2, Reach | the resource of its kind when the scenario names one, else the scenario (H2 load `0x5EC200`, save `0x5ED850`; Reach load `0x14047E600`, save `0x14047ECA0`) |
//! | Halo 3, ODST | the same, and an element whose `editing bound to bsp` is N in the layer of BSP N (H3 save `0x14010F060`; ODST save `0x140124B00`, maker `0x1400CD2F0`: a new one has NONE) |
//! | Halo 4, H2AMP | the layer picked in the layer tree (`0x1404601C0`); one that is there stays in its own |
//!
//! Every tag numbers its own object names, folders, palette and BSPs, so an
//! element that goes from one tag to another needs its numbers changed and
//! rows it refers to brought along: [`join_rows`].
//!
//! # A new placement's object id (MCC Sapien)
//!
//! Every game from Halo 2 on gives a new placement `object id / source` =
//! `editor`, `object id / type` = its object type, `name` NONE, and a unique
//! id built from a salt and the time. The salt is the larger one of the
//! scenario's `object_salts[type] / salt` and the resource's `next object id
//! salt` (the load merges them so: H2 `0x5EC200`, ODST `0x1404815B0`), and
//! both are moved on ([`IdAlloc::salt_edits`]):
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

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::{self, Write as _};

use blam_tags::game::GameId;
use blam_tags::math::matrix_math::{euler_basis, rotation_to_angles};
use blam_tags::math::real_math::{cross, dot};
use blam_tags::math::{RealEulerAngles3d, RealPoint3d, RealVector3d};
use blam_tags::paths::group_tag_to_extension;
use blam_tags::tag_files::tag_group_editing::block_edits::block_count_fits;
use blam_tags::{
    TagBlock, TagBlockElement, TagField, TagFieldData, TagFieldPath, TagFieldType, TagFile, TagKey, TagReferenceData, TagStruct, TagStructDefinition,
    TagStructMut, clean_field_name,
};
use blam_tags_definitions::runtime::TagReference;

use crate::objects::object_placement::ObjectType;
use crate::scenario::scenario::{Placement, PlacementSource, ScenarioLayer, ScenarioModel};
use crate::scenario::scenario_constants::{BspIndex, FIRST_COPIED_ROW};
use crate::scenario::scenario_layers::{BlockNames, Category, LayerKind, RESOURCE_TYPES, reference, same_reference};
use crate::scenario::scenario_subjects::{
    AI_RESOURCE, ElementIndex, EulerRule, NameField, Orientation, PaletteFields, SubjectBlock, SubjectBlockId, SubjectOrientation, SubjectRef,
    def_field, row,
};

// ---------------------------------------------------------------------------
// Addresses

/// Which tag an edit goes to.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum EditTag {
    /// The scenario document itself.
    Scenario,
    /// A tag laid over it: a resource tag (`scenario_scenery_resource` …) or a
    /// child scenario (`scenario`), by its group name and tag path.
    Merged { group: String, path: String },
}

/// Which block names a tag uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TagRole {
    /// A scenario: the root, or a Halo 4 child.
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

/// The tag a source names: the scenario, or a layer of `scenario`.
pub fn edit_tag_of(source: PlacementSource, scenario: &ScenarioModel) -> Option<EditTag> {
    if source.is_scenario() {
        return Some(EditTag::Scenario);
    }
    let key = &scenario.layers.get(source.layer())?.key;
    let group = group_tag_to_extension(key.group)?;
    Some(EditTag::Merged { group: group.to_owned(), path: key.name.as_str().to_owned() })
}

/// A placement's address. `None` for an object that the game copies into the
/// scenario from a BSP's own tags: no element of a scenario tag holds it.
pub fn address_of(p: &Placement, scenario: &ScenarioModel) -> Option<PlacementAddress> {
    if p.block_index >= FIRST_COPIED_ROW {
        return None;
    }
    Some(PlacementAddress { tag: edit_tag_of(p.source, scenario)?, kind: p.kind, index: p.block_index })
}

/// The block names a tag uses, by its group. `None` for a group that holds no
/// scenario blocks.
pub fn role_of(tag: &EditTag) -> Option<TagRole> {
    match tag {
        EditTag::Scenario => Some(TagRole::Scenario),
        EditTag::Merged { group, .. } => role_of_group(group),
    }
}

fn role_of_group(group: &str) -> Option<TagRole> {
    if group == "scenario" {
        return Some(TagRole::Scenario);
    }
    RESOURCE_TYPES.iter().map(|kind| kind.group).chain([AI_RESOURCE]).find(|known| *known == group).map(TagRole::Resource)
}

/// The block names an open tag uses.
fn role_of_tag(tag: &TagFile) -> Option<TagRole> {
    role_of_group(group_tag_to_extension(tag.header.group_tag)?)
}

// ---------------------------------------------------------------------------
// Where an action writes

/// Where an action writes, by game (see the module doc), with the numbers the
/// owner tag uses.
#[derive(Debug, Clone, PartialEq)]
pub struct WriteTarget {
    pub source: PlacementSource,
    pub key: TagKey,
    pub role: TagRole,
    /// Halo 3, ODST: the element's `editing bound to bsp`, as the tag numbers
    /// its BSPs. `None` is NONE, and also a BSP the tag has no number for.
    pub editing_bsp: Option<BspIndex>,
}

/// Where a new element of `category` goes. `editing_bsp` (Halo 3, ODST): the
/// BSP the element is bound to, `None` the primary resource; only the kinds
/// that are split by BSP have one. `active` (Halo 4, H2A): the picked layer.
///
/// A kind whose named resource could not be read has no owner. The scenario
/// is given then, whose [`ScenarioLayer::categories`] lack the kind: ask them
/// before writing, or the element goes into a copy the game replaces.
pub fn target_for_new(scenario: &ScenarioModel, category: Category, editing_bsp: Option<BspIndex>, active: PlacementSource) -> WriteTarget {
    let split = category.is_split_by_bsp() && matches!(scenario.game, GameId::Halo3 | GameId::Halo3Odst);
    let editing_bsp = editing_bsp.filter(|_| split);
    write_target(scenario.owner(category, editing_bsp, active), editing_bsp)
}

/// Where an element that exists is written: its own tag. `None`: a structure
/// cluster, a row that is not there (any more), a row of a tag that the game
/// replaces, and an object that no element of a scenario tag holds.
pub fn target_of(scenario: &ScenarioModel, subject: &SubjectRef) -> Option<WriteTarget> {
    let category = Category::of_block(subject.block_id()?);
    let layer = scenario.layers.get(subject.source()?.layer())?;
    if !layer.categories.contains(&category) {
        return None;
    }
    let placed = match *subject {
        SubjectRef::Placement { block_index, .. } if block_index >= FIRST_COPIED_ROW => return None,
        SubjectRef::Placement { .. } => scenario.placements[scenario.slot_of(subject)?].editing_bsp,
        SubjectRef::Element { source, block, index } => {
            scenario.subjects.element(block, source, &index)?;
            None
        }
        SubjectRef::Cluster { .. } => return None,
    };
    let of_layer = match layer.kind {
        LayerKind::BspLayer(bsp) => Some(bsp),
        LayerKind::Scenario | LayerKind::Resource | LayerKind::Child => None,
    };
    Some(write_target(layer, placed.or(of_layer)))
}

fn write_target(layer: &ScenarioLayer, editing_bsp: Option<BspIndex>) -> WriteTarget {
    let role = match layer.kind {
        LayerKind::Scenario | LayerKind::Child => None,
        LayerKind::Resource | LayerKind::BspLayer(_) => group_tag_to_extension(layer.key.group).and_then(role_of_group),
    };
    WriteTarget {
        source: layer.source,
        key: layer.key.clone(),
        role: role.unwrap_or(TagRole::Scenario),
        editing_bsp: editing_bsp.and_then(|bsp| layer.own_bsp(bsp)),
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
        ObjectType::Garbage => "garbage",
        ObjectType::Projectile => "projectile",
        ObjectType::Placeholder => "placeholder",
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

/// What a new id is made of beside its salt ([`editor_unique_id`]).
#[derive(Debug, Clone, Copy)]
pub struct UniqueIdContext<'a> {
    /// `time64(0)`: seconds since the epoch.
    pub time: i64,
    /// Halo 4 / H2AMP: the current scenario layer's tag path (the scenario's
    /// own path when no layer is chosen).
    pub layer_tag_path: &'a str,
}

/// The scenario's salt for `kind`: its field, the type's index (also a part
/// of Halo 4's ids) and the value.
fn scenario_salt(scenario_root: TagStruct<'_>, game: GameId, kind: ObjectType) -> Result<(String, u32, i32), EditError> {
    let defs = scenario_root.definition();
    let paths = placement_paths(defs, game, kind, TagRole::Scenario)?;
    let type_field = def_field(defs, &format!("{}/{}", paths.block, paths.id_type.unwrap_or_default())).ok_or_else(|| EditError::Unresolved("object id/type".into()))?;
    let option = object_type_option(kind);
    let type_index = type_field
        .option_names()
        .position(|n| clean_field_name(n) == option)
        .ok_or_else(|| EditError::Unresolved(format!("object id/type option `{option}`")))?;
    let path = format!("object_salts[{type_index}]/salt");
    let salt = salt_at(scenario_root, &path)?;
    Ok((path, type_index as u32, salt))
}

fn salt_at(root: TagStruct<'_>, path: &str) -> Result<i32, EditError> {
    match root.field_path(path).and_then(|f| f.value()) {
        Some(TagFieldData::LongInteger(v)) => Ok(v),
        Some(other) => Err(EditError::Value(format!("{path}: {:?}", other.field_type()))),
        None => Err(EditError::Unresolved(path.to_owned())),
    }
}

/// The field of a resource tag that holds its own salt for `kind`; `None`
/// for a type that no resource holds.
fn resource_salt(kind: ObjectType) -> Option<&'static str> {
    match kind {
        ObjectType::Scenery => Some("next scenery object id salt"),
        ObjectType::Crate => Some("next block object id salt"),
        ObjectType::Machine => Some("next machine id salt"),
        ObjectType::Control => Some("next control id salt"),
        ObjectType::Terminal => Some("next terminal id salt"),
        ObjectType::ArgDevice => Some("next arg device id salt"),
        ObjectType::LightFixture => Some("next light fixture id salt"),
        ObjectType::Biped
        | ObjectType::Vehicle
        | ObjectType::Weapon
        | ObjectType::Equipment
        | ObjectType::SoundScenery
        | ObjectType::Creature
        | ObjectType::EffectScenery => Some("next object id salt"),
        ObjectType::Giant | ObjectType::Dispenser | ObjectType::Spawner | ObjectType::Garbage | ObjectType::Projectile | ObjectType::Placeholder => None,
    }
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
        GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => return Err(EditError::Value(format!("{} has no editor id rule", game.as_str()))),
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
    /// From [`IdAlloc::next`]; ignored for Halo CE.
    pub unique_id: Option<i32>,
    /// Halo 2 only: the editor's current BSP (Sapien M `0x473A26`), as the
    /// tag numbers its BSPs. Every later game writes NONE whatever this is.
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
        let id = new.unique_id.ok_or_else(|| EditError::Value("a new placement needs a unique id (IdAlloc::next)".into()))?;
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
    /// The row's outermost block and its palette, at the root of the tag.
    fn root_blocks(&self) -> (&'static str, Option<&'static str>) {
        self.row.spelled(matches!(self.role, TagRole::Resource(_)))
    }

    /// The element's path, one index per hop: `squads[3]/spawn points[1]`.
    pub fn element_path(&self, index: &ElementIndex) -> String {
        let mut out = String::new();
        let first = self.root_blocks().0;
        for (n, (hop, i)) in self.row.block.iter().zip(index.as_slice()).enumerate() {
            let hop = if n == 0 { first } else { *hop };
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
// Elements in another tag

/// What a pasted or created element needs in another tag, in the order to
/// write: names (Halo 2: name and type), folders, palette entries, then the
/// element with its indices moved. The pairs are a row's number in the tag it
/// comes from and in the other one.
#[derive(Debug, Clone, Default)]
pub struct Joined {
    pub names: Vec<(u16, u16)>,
    pub folders: Vec<(u16, u16)>,
    /// The palette of the elements' own block.
    pub palette: Vec<(u16, u16)>,
    /// The rows the other tag gets, each at the end of its block. One it
    /// already has an equal of is not among them.
    pub added: Vec<JoinedRow>,
}

/// One row for the end of `block`, at the root of the tag it goes into.
#[derive(Debug, Clone)]
pub struct JoinedRow {
    pub block: &'static str,
    pub element: TagBlockElement,
}

/// `elements` of the block of `category` in `from`, as they are written into
/// `to`: a scenario, a resource or a child, of the same level or of another
/// one. Neither tag is changed.
///
/// Refused for a kind that has several blocks (a machine and a control are
/// both devices) or none of whole elements: [`join_block_rows`] takes the
/// block.
pub fn join_rows(from: &TagFile, to: &TagFile, game: GameId, category: Category, elements: &[u32]) -> Result<Joined, EditError> {
    let block = block_of(category).ok_or_else(|| EditError::Value(format!("{category:?}: not one block (join_block_rows)")))?;
    join_block_rows(from, to, game, block, elements, true)
}

/// The block of `category`, when its elements are all in one.
fn block_of(category: Category) -> Option<SubjectBlockId> {
    Some(match category {
        Category::Scenery => SubjectBlockId::Object(ObjectType::Scenery),
        Category::Crates => SubjectBlockId::Object(ObjectType::Crate),
        Category::Bipeds => SubjectBlockId::Object(ObjectType::Biped),
        Category::Vehicles => SubjectBlockId::Object(ObjectType::Vehicle),
        Category::Equipment => SubjectBlockId::Object(ObjectType::Equipment),
        Category::Weapons => SubjectBlockId::Object(ObjectType::Weapon),
        Category::SoundScenery => SubjectBlockId::Object(ObjectType::SoundScenery),
        Category::EffectScenery => SubjectBlockId::Object(ObjectType::EffectScenery),
        Category::Creatures => SubjectBlockId::Object(ObjectType::Creature),
        Category::LightVolumes => SubjectBlockId::LightVolume,
        Category::Decals => SubjectBlockId::Decal,
        Category::CutsceneFlags => SubjectBlockId::CutsceneFlag,
        Category::Cinematics => SubjectBlockId::CutsceneCameraPoint,
        Category::Cubemaps => SubjectBlockId::Cubemap,
        Category::TriggerVolumes => SubjectBlockId::TriggerVolume,
        Category::Comments => SubjectBlockId::Comment,
        Category::Devices
        | Category::Decorators
        | Category::ClusterData
        | Category::Skies
        | Category::StructureLighting
        | Category::Performances
        | Category::Dumplings
        | Category::Ai
        | Category::Scenario => return None,
    })
}

/// [`join_rows`] for one block at the root of the tags. Without `keep_names`
/// the elements lose their own object name, as a copy does: a name names one
/// object, and only what else they refer to by name comes along.
///
/// The same row in both tags is an object name of the same text (Halo 2: and
/// type, as its merge of the tags compares them, `0x5EABA0`), a folder of the
/// same name and parent, a palette entry with the same reference. A list that
/// one of the tags does not have is the scenario's, and its numbers stay.
/// What `to` has no equal of and cannot be given (a squad, a zone set, a BSP
/// that is not in the level) becomes NONE.
pub fn join_block_rows(from: &TagFile, to: &TagFile, game: GameId, block: SubjectBlockId, elements: &[u32], keep_names: bool) -> Result<Joined, EditError> {
    let paths = |tag: &TagFile| {
        role_of_tag(tag).and_then(|role| subject_paths(game, block, role)).ok_or_else(|| EditError::Unresolved(format!("{block:?}")))
    };
    let (source, target) = (paths(from)?, paths(to)?);
    let row = source.row;
    if row.depth() != 1 {
        return Err(EditError::Value(format!("{} lie inside another element", row.label)));
    }
    let ((from_block, from_palette), (to_block, to_palette)) = (source.root_blocks(), target.root_blocks());
    let rows = from.root().field(from_block).and_then(|f| f.as_block()).ok_or_else(|| EditError::Unresolved(from_block.to_owned()))?;
    let palette = row.palette.zip(from_palette).zip(to_palette).map(|((fields, from), to)| JoinPalette { fields, from, to });
    let mut join = Join { from, same: std::ptr::eq(from, to), game, block: to_block, palette, to: to.clone(), numbers: BTreeMap::new() };
    for &index in elements {
        if index as usize >= rows.len() {
            return Err(EditError::OutOfRange { block: from_block.to_owned(), index, len: rows.len() });
        }
        let at = append_row(&mut join.to, to_block, Some((rows, index as usize)))?;
        if !keep_names && let Some(NameField::ObjectName(name)) = row.name {
            set(&mut join.to.root_mut(), &format!("{to_block}[{at}]/{name}"), TagFieldData::ShortBlockIndex(-1))?;
        }
        join.move_numbers(to_block, at)?;
    }
    Ok(join.joined(to))
}

/// The lists at the root of a scenario tag that elements count in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum List {
    Names,
    Folders,
    /// The palette of the elements' own block.
    Palette,
    Bsps,
    DeviceGroups,
    /// Squads, zone sets, the palettes of other blocks.
    Other,
}

const DEVICE_GROUPS: &str = "device groups";
/// A scenario's own BSPs, and those a resource lists for its numbers.
const STRUCTURE_BSPS: &str = "structure bsps";
const STRUCTURE_REFERENCES: &str = "structure references";

#[derive(Clone, Copy)]
struct JoinPalette {
    fields: PaletteFields,
    /// The palette's block in the one tag and in the other.
    from: &'static str,
    to: &'static str,
}

struct Join<'a> {
    from: &'a TagFile,
    /// Both tags are one: its numbers stay.
    same: bool,
    game: GameId,
    /// The elements' block in `to`.
    block: &'static str,
    palette: Option<JoinPalette>,
    /// The other tag with the rows it has got so far.
    to: TagFile,
    /// By list (the name of its block's definition, which is the same in a
    /// scenario and in its resources) and number in `from`: the number in
    /// `to`, `None` for NONE.
    numbers: BTreeMap<(String, i64), Option<i64>>,
}

impl Join<'_> {
    fn list(&self, block: &str) -> List {
        match block {
            _ if self.palette.is_some_and(|palette| block == palette.from || block == palette.to) => List::Palette,
            _ if block == BlockNames::SCENARIO.object_names || block == BlockNames::RESOURCE.object_names => List::Names,
            _ if block == BlockNames::SCENARIO.folders => List::Folders,
            STRUCTURE_BSPS | STRUCTURE_REFERENCES => List::Bsps,
            DEVICE_GROUPS => List::DeviceGroups,
            _ => List::Other,
        }
    }

    /// Gives row `at` of `block` in `to` the numbers that `to` uses.
    fn move_numbers(&mut self, block: &str, at: usize) -> Result<(), EditError> {
        // The elements alone may hold their palette index as a plain number.
        let palette = self.palette.filter(|_| block == self.block).and_then(|palette| {
            let list = def_field(self.from.definitions().root_struct(), palette.from)?.as_block()?;
            Some((palette.fields.index, list.name().to_owned()))
        });
        let mut used = BTreeSet::new();
        if let Some(row) = self.to.root().field(block).and_then(|f| f.as_block()).and_then(|rows| rows.element(at)) {
            numbers_in(row, palette.as_ref(), &mut used);
        }
        for (list, number) in &used {
            self.number(list, *number)?;
        }
        let numbers = &self.numbers;
        change_row(&mut self.to, block, at, |row| put_numbers(row, palette.as_ref(), numbers));
        Ok(())
    }

    /// The number in `to` of row `number` of `list`; `None`: NONE.
    fn number(&mut self, list: &str, number: i64) -> Result<Option<i64>, EditError> {
        let key = (list.to_owned(), number);
        if let Some(&known) = self.numbers.get(&key) {
            return Ok(known);
        }
        // Until it is found: a folder may lie in itself.
        self.numbers.insert(key.clone(), None);
        let new = if self.same { Some(number) } else { self.find_or_add(list, number)? };
        self.numbers.insert(key, new);
        Ok(new)
    }

    fn find_or_add(&mut self, list: &str, number: i64) -> Result<Option<i64>, EditError> {
        let (from_block, to_block) = (root_block(self.from, list), root_block(&self.to, list));
        let Some(kind) = from_block.as_deref().or(to_block.as_deref()).map(|block| self.list(block)) else {
            // A list inside the element: it came along whole.
            return Ok(Some(number));
        };
        if kind == List::Bsps {
            return self.bsp_number(number);
        }
        let (Some(from_block), Some(to_block)) = (from_block, to_block) else {
            return Ok(Some(number));
        };
        let from = self.from;
        let Some(rows) = from.root().field(&from_block).and_then(|f| f.as_block()) else { return Ok(None) };
        let Some((at, row)) = usize::try_from(number).ok().and_then(|at| Some((at, rows.element(at)?))) else {
            return Ok(None);
        };
        let parent = match row.index(PARENT_FOLDER) {
            Some(parent) if kind == List::Folders => self.number(list, parent as i64)?,
            Some(_) | None => None,
        };
        let typed = self.game == GameId::Halo2;
        let entry = self.palette.map_or("name", |palette| palette.fields.reference);
        let is_it = |other: TagStruct<'_>| match kind {
            List::Names => same_name(row, other) && (!typed || named_type(row) == named_type(other)),
            List::Folders => same_name(row, other) && other.index(PARENT_FOLDER).map(|at| at as i64) == parent,
            List::Palette => same_reference(reference(row, entry).as_ref(), reference(other, entry).as_ref()),
            List::DeviceGroups | List::Other => same_name(row, other),
            List::Bsps => false,
        };
        let found = self.to.root().field(&to_block).and_then(|f| f.as_block()).and_then(|rows| rows.iter().position(is_it));
        if found.is_some() || kind == List::Other {
            return Ok(found.map(|at| at as i64));
        }
        let new = append_row(&mut self.to, &to_block, Some((rows, at)))?;
        if kind == List::Names {
            change_row(&mut self.to, &to_block, new, forget_named_object);
        }
        self.move_numbers(&to_block, new)?;
        Ok(Some(new as i64))
    }

    /// A BSP's number goes through the list of BSPs a resource carries; an
    /// empty one means the scenario's numbers.
    fn bsp_number(&mut self, number: i64) -> Result<Option<i64>, EditError> {
        let (from, to) = (BspNumbers::of(self.from), BspNumbers::of(&self.to));
        if from.bsps.is_empty() || to.bsps.is_empty() {
            // One of them counts as the scenario does: the number stays,
            // unless the other is a resource with numbers of its own, which
            // say nothing about the scenario's.
            return Ok((!from.is_own() && !to.is_own()).then_some(number));
        }
        let Some(bsp) = usize::try_from(number).ok().and_then(|at| from.bsps.get(at)?.clone()) else {
            return Ok(None);
        };
        if let Some(at) = to.bsps.iter().position(|known| same_reference(known.as_ref(), Some(&bsp))) {
            return Ok(Some(at as i64));
        }
        if !to.in_resource {
            return Ok(None);
        }
        let new = append_row(&mut self.to, STRUCTURE_REFERENCES, None)?;
        let named = TagReferenceData { group_tag_and_name: bsp.group.map(|group| (group, bsp.path)) };
        set(&mut self.to.root_mut(), &format!("{STRUCTURE_REFERENCES}[{new}]/structure bsp"), TagFieldData::TagReference(named))?;
        Ok(Some(new as i64))
    }

    /// What has come of it, against the tag as it was.
    fn joined(self, before: &TagFile) -> Joined {
        let mut joined = Joined::default();
        for ((list, from), to) in &self.numbers {
            let Some(block) = root_block(self.from, list).or_else(|| root_block(&self.to, list)) else { continue };
            let pairs = match self.list(&block) {
                List::Names => &mut joined.names,
                List::Folders => &mut joined.folders,
                List::Palette => &mut joined.palette,
                List::Bsps | List::DeviceGroups | List::Other => continue,
            };
            if let (Ok(from), Some(Ok(to))) = (u16::try_from(*from), to.map(u16::try_from)) {
                pairs.push((from, to));
            }
        }
        let palette = self.palette.map(|palette| palette.to);
        let blocks = [BlockNames::SCENARIO.object_names, BlockNames::RESOURCE.object_names, BlockNames::SCENARIO.folders]
            .into_iter()
            .chain(palette)
            .chain([STRUCTURE_REFERENCES, DEVICE_GROUPS, self.block]);
        for block in blocks {
            let Some(rows) = self.to.root().field(block).and_then(|f| f.as_block()) else { continue };
            let old = block_len(before.root(), block).unwrap_or(0);
            joined.added.extend((old..rows.len()).filter_map(|at| rows.element_snapshot(at)).map(|element| JoinedRow { block, element }));
        }
        joined
    }
}

/// The BSPs a tag's BSP numbers count.
struct BspNumbers {
    in_resource: bool,
    bsps: Vec<Option<TagReference>>,
}

impl BspNumbers {
    fn of(tag: &TagFile) -> Self {
        let in_resource = matches!(role_of_tag(tag), Some(TagRole::Resource(_)));
        let block = if in_resource { STRUCTURE_REFERENCES } else { STRUCTURE_BSPS };
        BspNumbers { in_resource, bsps: tag.root().elements(block).into_iter().map(|bsp| reference(bsp, "structure bsp")).collect() }
    }

    /// Numbers of the tag's own, not the scenario's.
    fn is_own(&self) -> bool {
        self.in_resource && !self.bsps.is_empty()
    }
}

const PARENT_FOLDER: &str = "parent folder";

/// The block at the root of `tag` that `definition` defines.
fn root_block(tag: &TagFile, definition: &str) -> Option<String> {
    let root = tag.definitions().root_struct();
    let field = root.fields().find(|field| field.as_block().is_some_and(|block| block.name() == definition))?;
    Some(clean_field_name(field.name()).into_owned())
}

/// Two rows of one name. Rows without a name are no equals.
fn same_name(a: TagStruct<'_>, b: TagStruct<'_>) -> bool {
    let name = a.string_id("name");
    !name.is_empty() && name.eq_ignore_ascii_case(b.string_id("name"))
}

/// The object type in a row of the object names: the first of its two
/// numbers. Halo 2 does not name the field.
fn named_type(name: TagStruct<'_>) -> Option<i64> {
    name.fields().find(|field| field.field_type() == TagFieldType::CustomShortBlockIndex)?.value()?.block_index()
}

/// Clears the second number of a row of the object names: which element of
/// the tag it came from has the name.
fn forget_named_object(name: &mut TagStructMut<'_>) {
    let mut numbers = 0;
    name.for_each_field_mut(|mut field| {
        if field.as_ref().field_type() == TagFieldType::CustomShortBlockIndex {
            numbers += 1;
            if numbers == 2 {
                let _ = field.set(TagFieldData::CustomShortBlockIndex(-1));
            }
        }
    });
}

/// Adds a row to the end of `block`: a copy of row `.1` of another tag's
/// block, or an empty one. Its number.
fn append_row(tag: &mut TagFile, block: &str, copy: Option<(TagBlock<'_>, usize)>) -> Result<usize, EditError> {
    let unresolved = || EditError::Unresolved(block.to_owned());
    let mut root = tag.root_mut();
    let mut field = root.field_mut(block).ok_or_else(unresolved)?;
    let mut rows = field.as_block_mut().ok_or_else(unresolved)?;
    let (len, most) = (rows.len(), rows.definition().max_count());
    if !block_count_fits(Some(most), len, len + 1) {
        return Err(EditError::Value(format!("`{block}` is full ({most} elements)")));
    }
    let Some((given, index)) = copy else { return Ok(rows.add_element()) };
    if given.element_snapshot(index).is_some_and(|whole| rows.paste_element(len, &whole).is_ok()) {
        return Ok(len);
    }
    // The tags' layouts differ: a scenario's row in a resource, or one saved
    // by an older tool.
    let at = rows.add_element();
    if let (Some(from), Some(mut to)) = (given.element(index), rows.element_mut(at)) {
        copy_fields(from, &mut to);
    }
    Ok(at)
}

/// Runs `change` on row `at` of `block`, when it is there.
fn change_row(tag: &mut TagFile, block: &str, at: usize, change: impl FnOnce(&mut TagStructMut<'_>)) {
    let mut root = tag.root_mut();
    if let Some(mut field) = root.field_mut(block)
        && let Some(mut rows) = field.as_block_mut()
        && let Some(mut row) = rows.element_mut(at)
    {
        change(&mut row);
    }
}

/// Copies what both layouts have, by name; of several fields of one name the
/// first to the first. A field that cannot hold the value keeps its default.
fn copy_fields(from: TagStruct<'_>, to: &mut TagStructMut<'_>) {
    let mut given: Vec<Option<TagField<'_>>> = from.fields().filter(|field| field.field_type() != TagFieldType::Custom).map(Some).collect();
    to.for_each_field_mut(|mut field| {
        let kind = field.as_ref().field_type();
        if kind == TagFieldType::Custom {
            return;
        }
        let name = clean_field_name(field.as_ref().name()).into_owned();
        // Without a name only the type tells two fields apart.
        let fits = |other: TagField<'_>| clean_field_name(other.name()) == name && (!name.is_empty() || other.field_type() == kind);
        let Some(at) = given.iter().position(|other| other.is_some_and(fits)) else { return };
        let Some(from) = given[at].take() else { return };
        if let (Some(from), Some(mut to)) = (from.as_struct(), field.as_struct_mut()) {
            copy_fields(from, &mut to);
        } else if let (Some(from), Some(mut to)) = (from.as_block(), field.as_block_mut()) {
            for row in from.iter() {
                let at = to.add_element();
                if let Some(mut to) = to.element_mut(at) {
                    copy_fields(row, &mut to);
                }
            }
        } else if let (Some(from), Some(mut to)) = (from.as_array(), field.as_array_mut()) {
            for (at, row) in from.iter().enumerate() {
                if let Some(mut to) = to.element_mut(at) {
                    copy_fields(row, &mut to);
                }
            }
        } else if let Some(value) = from.value() {
            let _ = field.set(value);
        }
    });
}

/// The list (its block definition's name) that `field`'s number or bits
/// count, and its value. `palette`: the field that is a palette index in any
/// case (older layouts store a plain number), and that palette's list.
fn counted(field: TagField<'_>, palette: Option<&(&'static str, String)>) -> Option<(String, TagFieldData)> {
    let definition = field.definition();
    let list = match definition.block_index_target().or_else(|| definition.block_flags_target()) {
        Some(block) => block.name().to_owned(),
        None => palette.filter(|(name, _)| clean_field_name(field.name()) == *name)?.1.clone(),
    };
    Some((list, field.value()?))
}

/// The rows a value names: its number, or its bits. None for NONE.
fn rows_named(value: &TagFieldData) -> Vec<i64> {
    let Some(stored) = value.int_any().and_then(|stored| i64::try_from(stored).ok()) else { return Vec::new() };
    if is_bits(value) {
        (0..32i64).filter(|bit| (stored >> bit) & 1 == 1).collect()
    } else if stored < 0 {
        Vec::new()
    } else {
        vec![stored]
    }
}

fn is_bits(value: &TagFieldData) -> bool {
    matches!(value, TagFieldData::ByteBlockFlags(_) | TagFieldData::WordBlockFlags(_) | TagFieldData::LongBlockFlags(_))
}

/// Every row of a list that `row` names, in its structs and blocks too.
fn numbers_in(row: TagStruct<'_>, palette: Option<&(&'static str, String)>, used: &mut BTreeSet<(String, i64)>) {
    for field in row.fields() {
        if let Some(inner) = field.as_struct() {
            numbers_in(inner, None, used);
        } else if let Some(rows) = field.as_block() {
            rows.iter().for_each(|row| numbers_in(row, None, used));
        } else if let Some(rows) = field.as_array() {
            rows.iter().for_each(|row| numbers_in(row, None, used));
        } else if let Some((list, value)) = counted(field, palette) {
            used.extend(rows_named(&value).into_iter().map(|number| (list.clone(), number)));
        }
    }
}

/// Writes `numbers` over those [`numbers_in`] finds.
fn put_numbers(row: &mut TagStructMut<'_>, palette: Option<&(&'static str, String)>, numbers: &BTreeMap<(String, i64), Option<i64>>) {
    row.for_each_field_mut(|mut field| {
        if let Some(mut inner) = field.as_struct_mut() {
            put_numbers(&mut inner, None, numbers);
            return;
        }
        // An empty block is not touched: opening it to write makes it another.
        if field.as_ref().as_block().is_some_and(|rows| !rows.is_empty())
            && let Some(mut rows) = field.as_block_mut()
        {
            rows.for_each_element_mut(|mut row| put_numbers(&mut row, None, numbers));
            return;
        }
        if let Some(mut rows) = field.as_array_mut() {
            rows.for_each_element_mut(|mut row| put_numbers(&mut row, None, numbers));
            return;
        }
        let Some((list, value)) = counted(field.as_ref(), palette) else { return };
        let mut new = rows_named(&value).into_iter().map(|number| numbers.get(&(list.clone(), number)).copied().flatten());
        let stored = if is_bits(&value) {
            // A bit without a row in the other tag is cleared.
            new.flatten().filter(|bit| (0..32).contains(bit)).fold(0i64, |bits, bit| bits | (1i64 << bit))
        } else {
            match new.next() {
                Some(number) => number.unwrap_or(-1),
                None => return,
            }
        };
        if let Some(value) = value.with_int(stored) {
            let _ = field.set(value);
        }
    });
}

// ---------------------------------------------------------------------------
// The scenario editor's batches, engine half: transform writes (as field
// paths and the field parser's text), mass transforms, new unique ids and
// the fix-ups a copied element needs.

/// One subject's new transform; `None` leaves that part as it is.
#[derive(Debug, Clone, PartialEq)]
pub struct TransformEdit {
    pub subject: SubjectRef,
    pub position: Option<RealPoint3d>,
    /// In the engine's reading of orientations (the subject table's); it is
    /// written in the row's own storage, see [`orientation_edits_at`].
    pub orientation: Option<SubjectOrientation>,
    /// Placements only (Halo 2 on).
    pub scale: Option<f32>,
}

/// Sapien's Transform objects (dialogs 20026–20028, ODST / Reach / Halo 4;
/// undo labels "Mass Transform / Rotate / Reflect", `halo4.md` §2). The
/// rotation's pivot and the reflection plane's meaning are not in the
/// census: the rotation turns about the axis through the world origin, the
/// reflection mirrors in the plane through `point` with `normal`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MassTransform {
    Translate { offset: [f32; 3] },
    Rotate { axis: [f32; 3], degrees: f32 },
    Mirror { point: [f32; 3], normal: [f32; 3] },
}

/// A real as the field parser reads it back exactly: Rust's shortest
/// round-trip form.
fn real_text(v: f32) -> String {
    format!("{v}")
}

/// An angle (radians) in the unit the field parser expects: degrees when
/// `degrees` (the host's preference), else radians.
fn angle_text(radians: f32, degrees: bool) -> String {
    if degrees { real_text(radians.to_degrees()) } else { real_text(radians) }
}

pub fn point_text(p: RealPoint3d) -> String {
    format!("{}, {}, {}", real_text(p.x), real_text(p.y), real_text(p.z))
}

fn vector_text(v: RealVector3d) -> String {
    format!("{}, {}, {}", real_text(v.i), real_text(v.j), real_text(v.k))
}

fn euler_text(e: RealEulerAngles3d, components: usize, degrees: bool) -> String {
    let parts = [e.yaw, e.pitch, e.roll];
    parts[..components].iter().map(|&a| angle_text(a, degrees)).collect::<Vec<_>>().join(", ")
}

fn field_type_at(tag: &TagFile, path: &str) -> Option<TagFieldType> {
    tag.root().field_path(path).map(|f| f.field_type())
}

/// One subject's field edits in `tag`, a tag of `role` (the scenario, or
/// the resource tag holding it), as (field path, the field parser's text);
/// angles in degrees when `degrees`, else radians.
pub fn transform_edits(tag: &TagFile, game: GameId, role: TagRole, edit: &TransformEdit, degrees: bool) -> Result<Vec<(String, String)>, String> {
    let (Some(block), Some(index)) = (edit.subject.block_id(), edit.subject.element_index()) else {
        return Err("not an element".to_owned());
    };
    let paths = subject_paths(game, block, role).ok_or("its block has no row in this game")?;
    let row = paths.row;
    let mut out = Vec::new();
    if let Some(p) = edit.position {
        let field = row.position.ok_or_else(|| format!("{} keep their position in their shape", row.label))?;
        out.push((paths.field_path(&index, field), point_text(p)));
    }
    if let Some(o) = &edit.orientation {
        orientation_edits_at(tag, row, &|field| paths.field_path(&index, field), o, degrees, &mut out)?;
    }
    if let Some(scale) = edit.scale {
        let SubjectRef::Placement { kind, block_index, .. } = edit.subject else {
            return Err("only objects have a scale".to_owned());
        };
        let paths = placement_paths(tag.root().definition(), game, kind, role).map_err(|e| e.to_string())?;
        let field = paths.scale.ok_or("objects of this game have no scale")?;
        out.push((paths.field_path(block_index, field), real_text(scale)));
    }
    Ok(out)
}

/// An orientation's field edits, with the element's field paths from `path_of` (a
/// resource tag names its blocks its own way). Between angles and a basis it
/// goes by the row's own rule ([`SubjectBlock::euler_rule`]).
pub fn orientation_edits_at(
    tag: &TagFile,
    row: &SubjectBlock,
    path_of: &dyn Fn(&str) -> String,
    o: &SubjectOrientation,
    degrees: bool,
    out: &mut Vec<(String, String)>,
) -> Result<(), String> {
    let mismatch = |stored: &str| format!("{} store {stored}, not {}", row.label, orientation_name(o));
    let rule = row.euler_rule();
    match row.orientation {
        Orientation::Yaw(field) | Orientation::Euler2d(field) | Orientation::Euler3d(field) => {
            let e = as_euler(o, rule).ok_or_else(|| mismatch("euler angles"))?;
            let path = path_of(field);
            let input = match field_type_at(tag, &path) {
                Some(TagFieldType::Angle) => angle_text(e.yaw, degrees),
                Some(TagFieldType::RealEulerAngles2d) => euler_text(e, 2, degrees),
                Some(TagFieldType::RealEulerAngles3d) => euler_text(e, 3, degrees),
                other => return Err(format!("{path} is not a facing ({other:?})")),
            };
            out.push((path, input));
        }
        Orientation::YawPitch { yaw, pitch } => {
            let e = as_euler(o, rule).ok_or_else(|| mismatch("a yaw and a pitch"))?;
            out.push((path_of(yaw), angle_text(e.yaw, degrees)));
            out.push((path_of(pitch), angle_text(e.pitch, degrees)));
        }
        Orientation::Quaternion(field) => {
            let SubjectOrientation::Quaternion(q) = o else { return Err(mismatch("a quaternion")) };
            let input = format!("{}, {}, {}, {}", real_text(q.i), real_text(q.j), real_text(q.k), real_text(q.w));
            out.push((path_of(field), input));
        }
        Orientation::Forward(field) => {
            let (forward, _) = as_basis(o, rule).ok_or_else(|| mismatch("a forward vector"))?;
            out.push((path_of(field), vector_text(forward)));
        }
        Orientation::ForwardUp { forward, up } => {
            let (f, u) = as_basis(o, rule).ok_or_else(|| mismatch("a forward and an up vector"))?;
            let u = u.ok_or_else(|| mismatch("a forward and an up vector"))?;
            out.push((path_of(forward), vector_text(f)));
            out.push((path_of(up), vector_text(u)));
        }
        Orientation::DecalYawPitch { yaw, pitch } => {
            let SubjectOrientation::DecalYawPitch { yaw: y, pitch: p } = *o else { return Err(mismatch("a raw decal yaw and pitch")) };
            out.push((path_of(yaw), y.to_string()));
            out.push((path_of(pitch), p.to_string()));
        }
        Orientation::None | Orientation::Halo1TriggerVolume => return Err(format!("{} store no orientation of their own", row.label)),
    }
    Ok(())
}

fn orientation_name(o: &SubjectOrientation) -> &'static str {
    match o {
        SubjectOrientation::None => "no orientation",
        SubjectOrientation::Euler(_) => "euler angles",
        SubjectOrientation::Quaternion(_) => "a quaternion",
        SubjectOrientation::Basis { .. } => "a forward/up basis",
        SubjectOrientation::DecalYawPitch { .. } => "a raw decal yaw and pitch",
    }
}

fn as_euler(o: &SubjectOrientation, rule: EulerRule) -> Option<RealEulerAngles3d> {
    match *o {
        SubjectOrientation::Euler(e) => Some(e),
        SubjectOrientation::Basis { forward, up: Some(up) } => Some(rule.angles(basis_rows(forward.to_array(), up.to_array()))),
        SubjectOrientation::Basis { up: None, .. }
        | SubjectOrientation::None
        | SubjectOrientation::Quaternion(_)
        | SubjectOrientation::DecalYawPitch { .. } => None,
    }
}

fn as_basis(o: &SubjectOrientation, rule: EulerRule) -> Option<(RealVector3d, Option<RealVector3d>)> {
    match *o {
        SubjectOrientation::Basis { forward, up } => Some((forward, up)),
        SubjectOrientation::Euler(e) => {
            let [forward, _, up] = rule.axes(e);
            Some((vector(forward), Some(vector(up))))
        }
        SubjectOrientation::None | SubjectOrientation::Quaternion(_) | SubjectOrientation::DecalYawPitch { .. } => None,
    }
}

fn vector(v: [f32; 3]) -> RealVector3d {
    RealVector3d { i: v[0], j: v[1], k: v[2] }
}

fn normalized(v: [f32; 3]) -> Option<[f32; 3]> {
    let len = dot(v, v).sqrt();
    (len > 1e-6).then(|| v.map(|c| c / len))
}

/// The axes (forward, left, up) of a forward and an up: left is `up ×
/// forward`, as the engine's zero rotation has it.
pub fn basis_rows(forward: [f32; 3], up: [f32; 3]) -> [[f32; 3]; 3] {
    [forward, cross(up, forward), up]
}

/// The placement paths for `kind` in a scenario, resolved in its own layout.
pub fn scenario_placement_paths(tag: &TagFile, game: GameId, kind: ObjectType) -> Result<PlacementPaths, String> {
    placement_paths(tag.root().definition(), game, kind, TagRole::Scenario).map_err(|e| e.to_string())
}

/// Hands out the unique ids new placements get, by Sapien's rule (module
/// docs): the larger salt of the scenario and the tag the placement goes
/// into, then +1. Several ids of one type in a batch take successive salts,
/// and each salt is written once, at the value after the last one used.
pub struct IdAlloc<'a> {
    ctx: UniqueIdContext<'a>,
    /// One for each object type that got an id.
    salts: Vec<TypeSalt>,
}

struct TypeSalt {
    type_index: u32,
    /// The salt the next id takes.
    next: i32,
    /// Where the salt stands, in tags of which role.
    fields: Vec<(TagRole, String)>,
}

impl<'a> IdAlloc<'a> {
    /// An allocator for a batch whose objects go into `layer_path`: the
    /// scenario's path or, in Halo 4 and H2A, that of the picked layer, which
    /// is a part of their ids. The other games' ids do not take it.
    pub fn new(layer_path: &'a str) -> Self {
        let time = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs() as i64);
        IdAlloc { ctx: UniqueIdContext { time, layer_tag_path: layer_path }, salts: Vec::new() }
    }

    /// The next id for a new `kind` in `owner`: the tag its block is in, which
    /// may be `scenario` itself. `None` in Halo CE (no object ids).
    pub fn next(&mut self, scenario: &TagFile, owner: &TagFile, game: GameId, kind: ObjectType) -> Result<Option<i32>, String> {
        self.next_id(scenario, owner, game, kind).map_err(|e| e.to_string())
    }

    fn next_id(&mut self, scenario: &TagFile, owner: &TagFile, game: GameId, kind: ObjectType) -> Result<Option<i32>, EditError> {
        if game == GameId::HaloCe {
            return Ok(None);
        }
        let (path, type_index, mut salt) = scenario_salt(scenario.root(), game, kind)?;
        let mut fields = vec![(TagRole::Scenario, path)];
        if !std::ptr::eq(scenario, owner) {
            match role_of_tag(owner) {
                Some(TagRole::Scenario) => salt = salt.max(scenario_salt(owner.root(), game, kind)?.2),
                Some(role @ TagRole::Resource(_)) => {
                    // The oldest layouts have none of their own.
                    if let Some(field) = resource_salt(kind).filter(|field| owner.root().field(field).is_some()) {
                        salt = salt.max(salt_at(owner.root(), field)?);
                        fields.push((role, field.to_owned()));
                    }
                }
                None => return Err(EditError::Value("the owner is not a tag of a scenario".into())),
            }
        }
        let at = match self.salts.iter().position(|known| known.type_index == type_index) {
            Some(at) => at,
            None => {
                self.salts.push(TypeSalt { type_index, next: salt, fields: Vec::new() });
                self.salts.len() - 1
            }
        };
        let known = &mut self.salts[at];
        known.next = known.next.max(salt);
        let id = editor_unique_id(game, known.next, type_index, &self.ctx)?;
        known.next = known.next.wrapping_add(1);
        for field in fields {
            if !known.fields.contains(&field) {
                known.fields.push(field);
            }
        }
        Ok(Some(id))
    }

    /// The salt writes: which tags of the batch, the field path, the value.
    /// `Scenario` is the scenario and any child the batch adds to,
    /// `Resource(group)` every tag of that group it adds to.
    pub fn salt_edits(&self) -> Vec<(TagRole, String, String)> {
        self.salts.iter().flat_map(|salt| salt.fields.iter().map(move |(role, path)| (*role, path.clone(), salt.next.to_string()))).collect()
    }
}

/// The values a copy of an element of `block` changes once it is in `owner`: a
/// new unique id for a placement, and its object name cleared (`NONE`) unless
/// `keep_name` (a name index names one object). Paths are in the element.
pub fn copy_fixups(
    scenario: &TagFile,
    owner: &TagFile,
    game: GameId,
    block: SubjectBlockId,
    ids: &mut IdAlloc<'_>,
    keep_name: bool,
) -> Result<Vec<(String, String)>, String> {
    let mut out = Vec::new();
    if let SubjectBlockId::Object(kind) = block {
        let role = role_of_tag(owner).ok_or("not a tag of a scenario")?;
        let paths = placement_paths(owner.definitions().root_struct(), game, kind, role).map_err(|e| e.to_string())?;
        if let Some(field) = paths.unique_id
            && let Some(id) = ids.next(scenario, owner, game, kind)?
        {
            out.push((field.to_owned(), id.to_string()));
        }
    }
    if !keep_name
        && let Some(NameField::ObjectName(field)) = row(game, block).and_then(|r| r.name)
    {
        out.push((field.to_owned(), "NONE".to_owned()));
    }
    Ok(out)
}

/// A rotation matrix (rows) turning `angle` radians about unit `axis`.
fn axis_rotation(axis: [f32; 3], angle: f32) -> [[f32; 3]; 3] {
    let [x, y, z] = axis;
    let (s, c) = angle.sin_cos();
    let t = 1.0 - c;
    [
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ]
}

fn apply(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [dot(m[0], v), dot(m[1], v), dot(m[2], v)]
}

/// Where `op` takes a point, and the new rows of a basis (`None`: a
/// translate leaves orientations).
pub fn mass_point(op: MassTransform, p: [f32; 3]) -> [f32; 3] {
    match op {
        MassTransform::Translate { offset } => [p[0] + offset[0], p[1] + offset[1], p[2] + offset[2]],
        MassTransform::Rotate { axis, degrees } => match normalized(axis) {
            Some(axis) => apply(&axis_rotation(axis, degrees.to_radians()), p),
            None => p,
        },
        MassTransform::Mirror { point, normal } => match normalized(normal) {
            Some(n) => {
                let d = dot([p[0] - point[0], p[1] - point[1], p[2] - point[2]], n);
                [p[0] - 2.0 * d * n[0], p[1] - 2.0 * d * n[1], p[2] - 2.0 * d * n[2]]
            }
            None => p,
        },
    }
}

/// The orientation `op` gives an object turned by `e`: its forward and up
/// turned (or mirrored) and left rebuilt as `up × forward`, so a mirrored
/// object keeps a proper rotation. `None` for a translate.
pub fn mass_rotation(op: MassTransform, e: RealEulerAngles3d) -> Option<RealEulerAngles3d> {
    let [f, _, u] = euler_basis(e);
    let turn = |v: [f32; 3]| -> [f32; 3] {
        match op {
            MassTransform::Translate { .. } => v,
            MassTransform::Rotate { axis, degrees } => normalized(axis).map_or(v, |axis| apply(&axis_rotation(axis, degrees.to_radians()), v)),
            MassTransform::Mirror { normal, .. } => normalized(normal).map_or(v, |n| {
                let d = dot(v, n);
                [v[0] - 2.0 * d * n[0], v[1] - 2.0 * d * n[1], v[2] - 2.0 * d * n[2]]
            }),
        }
    };
    match op {
        MassTransform::Translate { .. } => None,
        _ => Some(rotation_to_angles(basis_rows(turn(f), turn(u)))),
    }
}

#[cfg(test)]
mod tests {
    use blam_tags::test_kits::definition;

    use super::*;
    use crate::tag_files::test_kits::documents;

    const GAMES: [GameId; 7] = [GameId::HaloCe, GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp];

    fn empty(game: GameId, group: &str) -> TagFile {
        let path = definition(&format!("{}/{group}.json", game.as_str()));
        TagFile::new(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
    }

    fn transform(game: GameId) -> PlacementTransform {
        PlacementTransform {
            position: RealPoint3d { x: 12.5, y: -3.25, z: 7.0 },
            rotation: RealEulerAngles3d { yaw: 0.5, pitch: -0.25, roll: 0.125 },
            scale: (game != GameId::HaloCe).then_some(1.5),
        }
    }

    /// Paste `new` at the end of its block, as one editor action does.
    fn create(tag: &mut TagFile, game: GameId, role: TagRole, new: &NewPlacement) -> u32 {
        let element = new_placement_element(tag, game, role, new).unwrap_or_else(|e| panic!("{}: {e}", game.as_str()));
        let paths = placement_paths(tag.definitions().root_struct(), game, new.kind, role).expect("paths");
        paste(tag, paths.block, &element)
    }

    fn paste(tag: &mut TagFile, block: &str, element: &TagBlockElement) -> u32 {
        let mut root = tag.root_mut();
        let mut field = root.field_mut(block).expect("block");
        let mut block = field.as_block_mut().expect("block");
        let at = block.len();
        block.paste_element(at, element).expect("paste");
        at as u32
    }

    /// The batch's salt edits for the tags of `role`.
    fn write_salts(tag: &mut TagFile, role: TagRole, ids: &IdAlloc<'_>) {
        for (_, path, value) in ids.salt_edits().into_iter().filter(|(of, ..)| *of == role) {
            put(tag, &path, TagFieldData::LongInteger(value.parse().expect("a number")));
        }
    }

    fn put(tag: &mut TagFile, path: &str, value: TagFieldData) {
        set(&mut tag.root_mut(), path, value).unwrap_or_else(|e| panic!("{e}"));
    }

    fn add(tag: &mut TagFile, block: &str) -> usize {
        let mut root = tag.root_mut();
        let mut field = root.field_path_mut(block).unwrap_or_else(|| panic!("{block}"));
        field.as_block_mut().expect("a block").add_element()
    }

    /// Adds an element to `block` and puts `value` into its field.
    fn add_with(tag: &mut TagFile, block: &str, field: &str, value: TagFieldData) {
        let at = add(tag, block);
        put(tag, &format!("{block}[{at}]/{field}"), value);
    }

    fn names(group: [u8; 4], path: &str) -> TagFieldData {
        TagFieldData::TagReference(TagReferenceData { group_tag_and_name: Some((u32::from_be_bytes(group), path.to_owned())) })
    }

    fn number_at(tag: &TagFile, path: &str) -> i64 {
        let value = tag.root().field_path(path).and_then(|f| f.value()).unwrap_or_else(|| panic!("{path}"));
        value.int_any().unwrap_or_else(|| panic!("{path}: {value:?}")) as i64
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
            let mut ids = IdAlloc::new("levels\\test\\edit\\edit");
            let id = ids.next(&tag, &tag, game, ObjectType::Scenery).expect("id");
            let new = NewPlacement { kind: ObjectType::Scenery, palette_index: 0, transform: transform(game), unique_id: id, origin_bsp: Some(0) };
            let index = create(&mut tag, game, TagRole::Scenario, &new);
            write_salts(&mut tag, TagRole::Scenario, &ids);

            // A moved placement, written through the paths, read back by the
            // engine's own reader.
            let paths = placement_paths(tag.definitions().root_struct(), game, ObjectType::Scenery, TagRole::Scenario).expect("paths");
            let moved = PlacementTransform { position: RealPoint3d { x: -40.0, y: 2.0, z: 0.5 }, ..transform(game) };
            let address = PlacementAddress { tag: EditTag::Scenario, kind: ObjectType::Scenery, index };
            write_placement_transform(&mut tag.root_mut(), &paths, &address, &moved).expect("write");
            assert_eq!(read_placement_transform(tag.root(), &paths, index).expect("read"), moved);
            let level = ScenarioModel::load(&documents(game, vec![(b"scnr", "a", tag.clone())]).tags(), "a").expect("the level");
            let (_, p) = level.placements.living().find(|(_, p)| p.kind == ObjectType::Scenery && p.block_index == index).expect("the new scenery");
            assert_eq!(p.position, moved.position, "{}", game.as_str());
            assert_eq!(p.rotation, moved.rotation, "{}", game.as_str());
            assert_eq!(p.source, PlacementSource::Scenario);
            assert_eq!(p.name, None, "{}: a new placement has no name", game.as_str());
            if let Some(id) = id {
                assert_eq!(p.scale, 1.5);
                assert_eq!(p.unique_id as i32, id);
                assert_eq!(p.id_source, Some(crate::scenario::scenario::ObjectIdSource::Editor), "{}", game.as_str());
                // Halo 2 keeps the editor's BSP; every later game writes NONE.
                assert_eq!(p.origin_bsp, (game == GameId::Halo2).then_some(0), "{}", game.as_str());
                // The salt moved on, so the next id differs.
                assert_eq!(number_at(&tag, &ids.salt_edits()[0].1), 1);
                let next = IdAlloc::new("levels\\test\\edit\\edit").next(&tag, &tag, game, ObjectType::Scenery).expect("id");
                assert_ne!(next, Some(id), "{}", game.as_str());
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
        }
    }

    #[test]
    fn writing_through_another_kinds_paths_is_refused_by_name() {
        let game = GameId::Halo3;
        let mut tag = empty(game, "scenario");
        let new = NewPlacement { kind: ObjectType::Biped, palette_index: 0, transform: transform(game), unique_id: Some(1), origin_bsp: None };
        let index = create(&mut tag, game, TagRole::Scenario, &new);
        let before = tag.root().field("bipeds").and_then(|f| f.as_block()).and_then(|b| b.element_snapshot(0)).map(|e| format!("{e:?}"));

        let scenery = placement_paths(tag.definitions().root_struct(), game, ObjectType::Scenery, TagRole::Scenario).expect("paths");
        let biped = PlacementAddress { tag: EditTag::Scenario, kind: ObjectType::Biped, index };
        let err = write_placement_transform(&mut tag.root_mut(), &scenery, &biped, &transform(game)).unwrap_err();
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
            let role = TagRole::Resource(group);
            let new = NewPlacement { kind: ObjectType::Scenery, palette_index: 0, transform: transform(game), unique_id: Some(1), origin_bsp: None };
            let index = create(&mut resource, game, role, &new);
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

    const SCENERY_RESOURCE: &str = "scenario_scenery_resource";

    /// An id takes the larger salt of the scenario and the tag that owns the
    /// block, and both are moved on, once for the whole batch.
    #[test]
    fn an_id_takes_the_larger_salt_and_both_tags_move_on() {
        for game in [GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach] {
            for (of_scenario, of_resource) in [(3, 7), (7, 3)] {
                let (mut scenario, mut resource) = (empty(game, "scenario"), empty(game, SCENERY_RESOURCE));
                let field = scenario_salt(scenario.root(), game, ObjectType::Scenery).expect("salt").0;
                put(&mut scenario, &field, TagFieldData::LongInteger(of_scenario));
                put(&mut resource, "next scenery object id salt", TagFieldData::LongInteger(of_resource));
                let mut ids = IdAlloc::new("a");
                for salt in [7, 8] {
                    let id = ids.next(&scenario, &resource, game, ObjectType::Scenery).expect("id").expect("an id");
                    assert_eq!(id & 0x3FFF, salt, "{}", game.as_str());
                }
                let edits = ids.salt_edits();
                let role = TagRole::Resource(SCENERY_RESOURCE);
                assert_eq!(edits, [(TagRole::Scenario, field, "9".to_owned()), (role, "next scenery object id salt".to_owned(), "9".to_owned())]);
                write_salts(&mut resource, role, &ids);
                assert_eq!(number_at(&resource, "next scenery object id salt"), 9);
            }
        }
        let halo1 = empty(GameId::HaloCe, "scenario");
        let mut ids = IdAlloc::new("a");
        assert_eq!(ids.next(&halo1, &halo1, GameId::HaloCe, ObjectType::Scenery), Ok(None));
        assert!(ids.salt_edits().is_empty());
    }

    /// Scenario `a` of `game` with two BSPs, a scenery and a weapon, and what
    /// that game lays over it: a scenery resource and (Halo 3, ODST) its layer
    /// of BSP 1, or a child scenario. Each has a scenery too.
    fn level(game: GameId) -> ScenarioModel {
        let mut scenario = empty(game, "scenario");
        for bsp in ["b0", "b1"] {
            add_with(&mut scenario, "structure bsps", "structure bsp", names(*b"sbsp", bsp));
        }
        add(&mut scenario, "scenery");
        add(&mut scenario, "weapons");
        let resource = || {
            let mut resource = empty(game, SCENERY_RESOURCE);
            add(&mut resource, "scenerys");
            resource
        };
        let mut tags: Vec<(&[u8; 4], &str, TagFile)> = Vec::new();
        match game {
            GameId::HaloCe => {}
            GameId::Halo2 => {
                add(&mut scenario, "scenario resources");
                add_with(&mut scenario, "scenario resources[0]/references", "reference", names(*b"*cen", "a_scenery"));
                tags.push((b"*cen", "a_scenery", resource()));
            }
            GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach => {
                add(&mut scenario, "scenario resources");
                add_with(&mut scenario, "scenario resources[0]/new split resources", "scenery resource", names(*b"*cen", "a_scenery"));
                tags.push((b"*cen", "a_scenery", resource()));
                if game != GameId::HaloReach {
                    let layers = "scenario resources[0]/new split resources[0]/scenery per-bsp resources";
                    add_with(&mut scenario, layers, "reference", names(*b"*cen", "b1_scenery"));
                    let mut layer = resource();
                    put(&mut layer, "layer identifier/bsp layer reference", names(*b"sbsp", "b1"));
                    add_with(&mut layer, "structure references", "structure bsp", names(*b"sbsp", "b1"));
                    tags.push((b"*cen", "b1_scenery", layer));
                }
            }
            GameId::Halo4 | GameId::Halo2Amp => {
                add_with(&mut scenario, "child scenarios", "tag", names(*b"scnr", "a_child"));
                let mut child = empty(game, "scenario");
                add(&mut child, "scenery");
                tags.push((b"scnr", "a_child", child));
            }
            GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => panic!("no levels"),
        }
        tags.push((b"scnr", "a", scenario));
        ScenarioModel::load(&documents(game, tags).tags(), "a").unwrap_or_else(|e| panic!("{}: {e:?}", game.as_str()))
    }

    const IN_SCENARIO: (PlacementSource, TagRole) = (PlacementSource::Scenario, TagRole::Scenario);
    const IN_RESOURCE: (PlacementSource, TagRole) = (PlacementSource::Merged(0), TagRole::Resource(SCENERY_RESOURCE));

    #[test]
    fn a_missing_named_resource_does_not_expose_the_stale_rows() {
        let game = GameId::HaloReach;
        let mut scenario = empty(game, "scenario");
        add(&mut scenario, "scenery");
        add(&mut scenario, "scenario resources");
        add_with(&mut scenario, "scenario resources[0]/new split resources", "scenery resource", names(*b"*cen", "missing"));
        let level = ScenarioModel::load(&documents(game, vec![(b"scnr", "a", scenario)]).tags(), "a").expect("scenario");
        let target = target_for_new(&level, Category::Scenery, None, PlacementSource::Scenario);
        assert_eq!(target.source, PlacementSource::Scenario);
        assert!(!level.layer(target.source).categories.contains(&Category::Scenery));
        assert_eq!(level.subjects.count(SubjectBlockId::Object(ObjectType::Scenery)), 0);
        assert!(target_of(&level, &SubjectRef::Placement { source: target.source, kind: ObjectType::Scenery, block_index: 0 }).is_none());
    }

    #[test]
    fn child_profiles_keep_preorder_and_document_indices() {
        for game in [GameId::Halo4, GameId::Halo2Amp] {
            let make = |name: &str, children: &[&str]| {
                let mut scenario = empty(game, "scenario");
                add_with(&mut scenario, "player starting profile", "name", text(name));
                for child in children {
                    add_with(&mut scenario, "child scenarios", "tag", names(*b"scnr", child));
                }
                scenario
            };
            let tags = documents(game, vec![
                (b"scnr", "root", make("root", &["child", "grandchild", "sibling"])),
                (b"scnr", "child", make("child", &["grandchild"])),
                (b"scnr", "grandchild", make("grandchild", &["root"])),
                (b"scnr", "sibling", make("sibling", &[])),
            ]);
            let model = ScenarioModel::load(&tags.tags(), "root").expect("scenario");
            let profiles: Vec<_> = model.settings.player_profiles.iter().map(|p| (p.name.as_str(), p.source, p.block_index)).collect();
            assert_eq!(profiles, [
                ("root", PlacementSource::Scenario, 0),
                ("child", PlacementSource::Merged(0), 0),
                ("grandchild", PlacementSource::Merged(1), 0),
                ("sibling", PlacementSource::Merged(2), 0),
            ]);
        }
    }

    #[test]
    fn a_new_element_goes_where_its_game_reads_it() {
        for game in GAMES {
            let level = level(game);
            let target = |category, bsp, active| {
                let target = target_for_new(&level, category, bsp, active);
                assert_eq!(target.key, level.layer(target.source).key);
                ((target.source, target.role), target.editing_bsp)
            };
            let (root, child) = (PlacementSource::Scenario, PlacementSource::Merged(0));
            let children = matches!(game, GameId::Halo4 | GameId::Halo2Amp);
            let owner = if children || game == GameId::HaloCe { IN_SCENARIO } else { IN_RESOURCE };
            let what = game.as_str();
            assert_eq!(target(Category::Scenery, None, root), (owner, None), "{what}");
            assert_eq!(target(Category::Weapons, None, root), (IN_SCENARIO, None), "{what}: no resource of the kind");
            // Only Halo 3 and ODST split a kind by BSP, and only some kinds.
            let split = matches!(game, GameId::Halo3 | GameId::Halo3Odst);
            let of_bsp = if split { ((PlacementSource::Merged(1), IN_RESOURCE.1), Some(0)) } else { (owner, None) };
            assert_eq!(target(Category::Scenery, Some(1), root), of_bsp, "{what}");
            assert_eq!(target(Category::Weapons, Some(1), root), (IN_SCENARIO, None), "{what}");
            // The picked layer counts where there are children.
            let picked = if children { (child, TagRole::Scenario) } else { owner };
            assert_eq!(target(Category::Scenery, None, child), (picked, None), "{what}");
        }
    }

    #[test]
    fn an_element_is_written_in_its_own_tag_and_a_replaced_copy_nowhere() {
        for game in GAMES {
            let level = level(game);
            let target = |source, kind, block_index| target_of(&level, &SubjectRef::Placement { source, kind, block_index });
            let what = game.as_str();
            let weapon = target(PlacementSource::Scenario, ObjectType::Weapon, 0).expect("the weapon");
            assert_eq!((weapon.source, weapon.role), IN_SCENARIO, "{what}");
            let own = target(PlacementSource::Scenario, ObjectType::Scenery, 0);
            let replaced = matches!(game, GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach);
            assert_eq!(own.is_none(), replaced, "{what}");
            let over = target(PlacementSource::Merged(0), ObjectType::Scenery, 0);
            assert_eq!(over.map(|target| target.key), level.layers.get(1).map(|layer| layer.key.clone()), "{what}");
            if matches!(game, GameId::Halo3 | GameId::Halo3Odst) {
                let of_bsp = target(PlacementSource::Merged(1), ObjectType::Scenery, 0).expect("the layer's scenery");
                assert_eq!(of_bsp.editing_bsp, Some(0), "{what}: BSP 1, as its layer numbers it");
            }
            assert_eq!(target(PlacementSource::Scenario, ObjectType::Weapon, 7), None, "{what}");
            assert_eq!(target(PlacementSource::Scenario, ObjectType::Weapon, FIRST_COPIED_ROW), None, "{what}");
            assert_eq!(target_of(&level, &SubjectRef::Cluster { bsp: 0, cluster: 0 }), None, "{what}");
        }
    }

    fn text(name: &str) -> TagFieldData {
        TagFieldData::String(name.to_owned())
    }

    fn folder(tag: &mut TagFile, name: &str, parent: i32) {
        add_with(tag, "editor folders", "name", TagFieldData::LongString(name.to_owned()));
        let at = block_len(tag.root(), "editor folders").expect("folders") - 1;
        put(tag, &format!("editor folders[{at}]/parent folder"), TagFieldData::LongBlockIndex(parent));
    }

    /// A Halo 3 scenario whose one scenery uses something of every list.
    fn scenario_with_a_scenery() -> TagFile {
        let mut tag = empty(GameId::Halo3, "scenario");
        for bsp in ["b0", "b1"] {
            add_with(&mut tag, "structure bsps", "structure bsp", names(*b"sbsp", bsp));
        }
        for name in ["rock", "tree"] {
            add_with(&mut tag, "object names", "name", text(name));
        }
        folder(&mut tag, "props", -1);
        folder(&mut tag, "trees", 0);
        for path in ["objects\\x", "objects\\y"] {
            add_with(&mut tag, "scenery palette", "name", names(*b"scen", path));
        }
        add_with(&mut tag, "scenery", "type", TagFieldData::ShortBlockIndex(1));
        put(&mut tag, "scenery[0]/name", TagFieldData::ShortBlockIndex(1));
        put(&mut tag, "scenery[0]/object data/editor folder", TagFieldData::ShortBlockIndex(1));
        put(&mut tag, "scenery[0]/object data/parent id/parent object", TagFieldData::ShortBlockIndex(0));
        put(&mut tag, "scenery[0]/object data/object id/origin bsp index", TagFieldData::ShortBlockIndex(1));
        put(&mut tag, "scenery[0]/object data/manual bsp flags", TagFieldData::WordBlockFlags(0b10));
        tag
    }

    fn write_joined(tag: &mut TagFile, joined: &Joined) {
        for row in &joined.added {
            paste(tag, row.block, &row.element);
        }
    }

    /// The joined scenery's numbers: palette, name, folder, parent object,
    /// origin BSP, manual BSPs.
    fn numbers_of(tag: &TagFile, element: &str) -> [i64; 6] {
        [
            "type",
            "name",
            "object data/editor folder",
            "object data/parent id/parent object",
            "object data/object id/origin bsp index",
            "object data/manual bsp flags",
        ]
        .map(|field| number_at(tag, &format!("{element}/{field}")))
    }

    #[test]
    fn a_scenery_brings_its_names_folders_palette_and_bsps_into_a_resource() {
        let game = GameId::Halo3;
        let scenario = scenario_with_a_scenery();
        let mut resource = empty(game, SCENERY_RESOURCE);
        for name in ["bush", "Rock"] {
            add_with(&mut resource, "names", "name", text(name));
        }
        folder(&mut resource, "props", -1);
        for path in ["objects\\z", "objects\\Y"] {
            add_with(&mut resource, "scenery palette", "name", names(*b"scen", path));
        }
        add_with(&mut resource, "structure references", "structure bsp", names(*b"sbsp", "b1"));

        let joined = join_rows(&scenario, &resource, game, Category::Scenery, &[0]).expect("joined");
        assert_eq!(joined.names, [(0, 1), (1, 2)]);
        assert_eq!(joined.folders, [(0, 0), (1, 1)]);
        assert_eq!(joined.palette, [(1, 1)]);
        assert_eq!(joined.added.iter().map(|row| row.block).collect::<Vec<_>>(), ["names", "editor folders", "scenerys"]);
        let mut written = resource.clone();
        write_joined(&mut written, &joined);
        assert_eq!(numbers_of(&written, "scenerys[0]"), [1, 2, 1, 1, 0, 0b1]);
        assert_eq!(written.root().elements("names")[2].string_id("name"), "tree");
        assert_eq!(number_at(&written, "editor folders[1]/parent folder"), 0);

        // A copy has no name of its own; what it hangs on comes along.
        let scenery = SubjectBlockId::Object(ObjectType::Scenery);
        let copied = join_block_rows(&scenario, &resource, game, scenery, &[0], false).expect("joined");
        assert_eq!(copied.names, [(0, 1)]);
        let mut written = resource.clone();
        write_joined(&mut written, &copied);
        assert_eq!(numbers_of(&written, "scenerys[0]"), [1, -1, 1, 1, 0, 0b1]);

        // And back: BSPs go by their reference, and what is there is found.
        let back = join_rows(&written, &scenario, game, Category::Scenery, &[0]).expect("joined");
        let mut again = scenario;
        write_joined(&mut again, &back);
        assert_eq!(numbers_of(&again, "scenery[1]"), [1, -1, 1, 0, 1, 0b10]);
        assert_eq!(back.added.len(), 1);
    }

    #[test]
    fn bsp_numbers_go_by_the_list_a_resource_carries() {
        let game = GameId::Halo3;
        let scenario = scenario_with_a_scenery();
        let bsps_of = |tag: &TagFile, element: &str| {
            let [.., origin, manual] = numbers_of(tag, element);
            (origin, manual)
        };
        // An empty list: the scenario's numbers.
        let mut resource = empty(game, SCENERY_RESOURCE);
        let joined = join_rows(&scenario, &resource, game, Category::Scenery, &[0]).expect("joined");
        write_joined(&mut resource, &joined);
        assert_eq!(bsps_of(&resource, "scenerys[0]"), (1, 0b10));
        // A list without the BSP gets it.
        let mut resource = empty(game, SCENERY_RESOURCE);
        add_with(&mut resource, "structure references", "structure bsp", names(*b"sbsp", "b0"));
        let joined = join_rows(&scenario, &resource, game, Category::Scenery, &[0]).expect("joined");
        write_joined(&mut resource, &joined);
        assert_eq!(bsps_of(&resource, "scenerys[0]"), (1, 0b10));
        let listed = reference(resource.root().elements("structure references")[1], "structure bsp").expect("the added BSP");
        assert_eq!(listed.path, "b1");
        // A level that does not have the BSP cannot get it.
        let mut other = empty(game, "scenario");
        add_with(&mut other, "structure bsps", "structure bsp", names(*b"sbsp", "c0"));
        let joined = join_rows(&scenario, &other, game, Category::Scenery, &[0]).expect("joined");
        write_joined(&mut other, &joined);
        assert_eq!(bsps_of(&other, "scenery[0]"), (-1, 0));
    }

    #[test]
    fn halo_2_tells_names_apart_by_their_type_too() {
        let game = GameId::Halo2;
        let named = |tag: &mut TagFile, block: &str, object_type: i16| {
            add_with(tag, block, "name", text("door"));
            change_row(tag, block, 0, |row| {
                let mut numbers = [object_type, 5].into_iter();
                row.for_each_field_mut(|mut field| {
                    if field.as_ref().field_type() == TagFieldType::CustomShortBlockIndex
                        && let Some(number) = numbers.next()
                    {
                        field.set(TagFieldData::CustomShortBlockIndex(number)).expect("a number");
                    }
                });
            });
        };
        let mut scenario = empty(game, "scenario");
        named(&mut scenario, "object names", 6);
        add_with(&mut scenario, "scenery", "name", TagFieldData::ShortBlockIndex(0));
        for (other_type, number) in [(6, 0), (7, 1)] {
            let mut resource = empty(game, SCENERY_RESOURCE);
            named(&mut resource, "names", other_type);
            let joined = join_rows(&scenario, &resource, game, Category::Scenery, &[0]).expect("joined");
            assert_eq!(joined.names, [(0, number)]);
            write_joined(&mut resource, &joined);
            if let Some(added) = resource.root().elements("names").get(1) {
                assert_eq!(named_type(*added), Some(6));
                // It is no longer the name of the element it had there.
                let numbers: Vec<_> = added.fields().filter_map(|f| f.value()?.block_index()).collect();
                assert_eq!(numbers, [6, -1]);
            }
        }
    }

    #[test]
    fn one_tag_keeps_its_numbers_and_what_is_not_one_block_is_refused() {
        let game = GameId::Halo3;
        let scenario = scenario_with_a_scenery();
        let joined = join_rows(&scenario, &scenario, game, Category::Scenery, &[0, 0]).expect("joined");
        assert_eq!((joined.names.as_slice(), joined.added.len()), ([(0, 0), (1, 1)].as_slice(), 2));
        let mut twice = scenario.clone();
        write_joined(&mut twice, &joined);
        assert_eq!(numbers_of(&twice, "scenery[2]"), numbers_of(&scenario, "scenery[0]"));

        assert!(matches!(join_rows(&scenario, &scenario, game, Category::Scenery, &[1]), Err(EditError::OutOfRange { index: 1, len: 1, .. })));
        assert!(join_rows(&scenario, &scenario, game, Category::Devices, &[]).is_err());
        assert!(join_block_rows(&scenario, &scenario, game, SubjectBlockId::ScriptPoint, &[], true).is_err());

        // A machine goes by its block; its device group by the group's name.
        let mut from = empty(game, "scenario");
        for group in ["lift", "gate"] {
            add_with(&mut from, "device groups", "name", text(group));
        }
        add_with(&mut from, "machines", "device data/power group", TagFieldData::ShortBlockIndex(1));
        let mut to = empty(game, "scenario_devices_resource");
        add_with(&mut to, "device groups", "name", text("Gate"));
        let machine = SubjectBlockId::Object(ObjectType::Machine);
        let joined = join_block_rows(&from, &to, game, machine, &[0], true).expect("joined");
        write_joined(&mut to, &joined);
        assert_eq!((joined.added.len(), number_at(&to, "machines[0]/device data/power group")), (1, 0));
    }
}

#[cfg(test)]
mod transform_tests {
    use blam_tags::test_kits::definition;

    use super::*;

    /// A flag's angles are a facing's, not a placed object's.
    #[test]
    fn a_basis_is_written_by_the_rows_own_rule() {
        let game = GameId::Halo3;
        let mut tag = TagFile::new(definition("halo3_mcc/scenario.json")).expect("scenario.json");
        tag.root_mut().field_mut("cutscene flags").expect("flags").as_block_mut().expect("a block").add_element();
        let index = ElementIndex::new(&[0]);
        let subject = SubjectRef::element(PlacementSource::Scenario, SubjectBlockId::CutsceneFlag, index);
        let [forward, _, up] = EulerRule::Facing.axes(RealEulerAngles3d { yaw: 0.6, pitch: 0.4, roll: 0.0 });
        let orientation = Some(SubjectOrientation::Basis { forward: vector(forward), up: Some(vector(up)) });
        let edit = TransformEdit { subject, position: None, orientation, scale: None };
        let edits = transform_edits(&tag, game, TagRole::Scenario, &edit, false).expect("edits");
        let written: Vec<f32> = edits[0].1.split(", ").map(|number| number.parse().expect("a real")).collect();
        assert!((written[0] - 0.6).abs() < 1e-5 && (written[1] - 0.4).abs() < 1e-5, "{written:?}");
    }

    /// The basis inverse undoes the engine's basis; control: swapping yaw
    /// and roll does not.
    #[test]
    fn the_basis_inverse_matches_the_engines_basis() {
        for (yaw, pitch, roll) in [(0.3, -0.7, 1.1), (-2.0, 0.4, 0.0), (1.0, 1.2, -2.5)] {
            let e = RealEulerAngles3d { yaw, pitch, roll };
            let back = rotation_to_angles(euler_basis(e));
            let (a, b) = (euler_basis(e), euler_basis(back));
            for r in 0..3 {
                for c in 0..3 {
                    assert!((a[r][c] - b[r][c]).abs() < 1e-5, "{e:?} → {back:?}");
                }
            }
            let swapped = euler_basis(RealEulerAngles3d { yaw: roll, pitch, roll: yaw });
            assert!((0..3).any(|r| (0..3).any(|c| (a[r][c] - swapped[r][c]).abs() > 1e-3)));
        }
        // A quarter turn about z moves +x to +y and turns the yaw by 90°.
        let op = MassTransform::Rotate { axis: [0.0, 0.0, 1.0], degrees: 90.0 };
        let p = mass_point(op, [1.0, 0.0, 0.0]);
        assert!(p[0].abs() < 1e-5 && (p[1] - 1.0).abs() < 1e-5, "{p:?}");
        let turned = mass_rotation(op, RealEulerAngles3d { yaw: 0.0, pitch: 0.0, roll: 0.0 }).unwrap();
        assert!((euler_basis(turned)[0][1] - 1.0).abs() < 1e-5, "forward is +y: {turned:?}");
        assert!(mass_rotation(MassTransform::Translate { offset: [1.0, 0.0, 0.0] }, turned).is_none());
    }
}
