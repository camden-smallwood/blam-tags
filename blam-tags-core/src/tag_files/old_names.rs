//! The names that fields and options had in older tags.
//!
//! A definition writes a field's former names in braces behind the name it has
//! today (`attenuation end distance{maximum distance}`), and Sapien uses them
//! to load a tag that was saved before the change: for each of today's fields
//! it looks for the best match in the file, by today's name first and then by
//! the old ones (Reach 0x1406E7350, matcher 0x1406E6AA0; Halo 4 0x140735FA0).
//!
//! Here a tag keeps the names and the bytes it has. Its layout answers to
//! today's names as well ([`TagFile::use_old_names`]), so whoever reads the
//! tag by them finds the value, and a tag that is saved is as old as it was.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use crate::game::GameId;
use crate::io::parse_guid_hex;
use crate::tag_files::single_tag_file::TagFile;
use crate::tag_files::single_tag_file_layout::{locked, struct_fields};
use crate::tag_files::tag_field_names::{clean_field_name, old_names};
use crate::tag_files::tag_fields::{RegistryKind, TagFieldType};
use crate::tag_files::tag_group_definitions::TagFieldDefinition;
use crate::tag_files::tag_group_layout::{TagFieldLayout, TagLayout};
use crate::tag_files::tag_group_table::schema::persisted_string;

/// The names fields and options used to have in one game, from the
/// `{old name}` marks in its definitions, by the name of the struct. Read once
/// per process. Halo CE and Halo 2 have none.
#[derive(Default)]
pub struct OldNames {
    structs: Vec<StructNames>,
    /// Into `structs`: a struct can have several versions under one name.
    by_name: HashMap<Box<str>, Vec<usize>>,
    /// For a tag whose struct was itself called something else.
    by_guid: HashMap<[u8; 16], usize>,
    lists: HashMap<Box<str>, Vec<RenamedOption>>,
}

struct StructNames {
    guid: [u8; 16],
    fields: Vec<RenamedField>,
}

/// A field that had other names, by its clean name of today.
struct RenamedField {
    name: Box<str>,
    /// In the order they are written, which is the order they are tried in.
    old: Box<[Box<str>]>,
    today: FieldOfToday,
    /// The guid of the struct that a container field holds.
    held: Option<[u8; 16]>,
}

/// An enum's or flags' option that had other names.
struct RenamedOption {
    name: Box<str>,
    old: Box<[Box<str>]>,
}

/// What a game's definitions say of a field now, for [`field_fit`].
#[derive(Clone, Debug)]
pub struct FieldOfToday {
    pub field_type: TagFieldType,
    /// An enum's or flags' options in order. For a field that holds structs,
    /// the names of its struct's fields, which tell another version of it from
    /// the same one; empty is taken as the same.
    pub options: Arc<[Box<str>]>,
    /// The definition the type goes with: an option list, a block, a struct,
    /// an array. `None` for a type without one, or if it is not to be asked.
    pub target: Option<Arc<str>>,
}

//================================================================================
// Which field fits
//================================================================================

/// [`field_fit`] of a struct, block or array in another version.
const ANOTHER_VERSION: u8 = 7;

/// The classes within which a value of one type is taken for another (Reach
/// 0x1403E3470).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Class {
    Enum,
    Flags,
    BlockIndex,
    BlockFlags,
    CustomBlockIndex,
    RealColor,
    Text,
    Integer,
    IntegerBounds,
    Real,
    RealBounds,
    /// Holds structs.
    Container,
    /// Goes only with its own type.
    Alone,
    /// Has no value to look for.
    Nothing,
}

fn class(field_type: TagFieldType) -> Class {
    use TagFieldType as T;
    match field_type {
        T::CharEnum | T::ShortEnum | T::LongEnum => Class::Enum,
        T::ByteFlags | T::WordFlags | T::LongFlags => Class::Flags,
        T::CharBlockIndex | T::ShortBlockIndex | T::LongBlockIndex => Class::BlockIndex,
        T::ByteBlockFlags | T::WordBlockFlags | T::LongBlockFlags => Class::BlockFlags,
        T::CustomCharBlockIndex | T::CustomShortBlockIndex | T::CustomLongBlockIndex => Class::CustomBlockIndex,
        T::RealRgbColor | T::RealArgbColor | T::RealHsvColor | T::RealAhsvColor => Class::RealColor,
        T::String | T::LongString | T::StringId | T::OldStringId => Class::Text,
        T::CharInteger | T::ShortInteger | T::LongInteger | T::ByteInteger | T::WordInteger | T::DwordInteger => {
            Class::Integer
        }
        T::ShortIntegerBounds => Class::IntegerBounds,
        T::Real | T::RealSlider | T::RealFraction => Class::Real,
        T::RealBounds | T::FractionBounds => Class::RealBounds,
        T::Struct | T::Block | T::Array | T::PageableResource | T::ApiInterop => Class::Container,
        T::Int64Integer
        | T::QwordInteger
        | T::Angle
        | T::AngleBounds
        | T::Tag
        | T::Point2d
        | T::Rectangle2d
        | T::RgbColor
        | T::ArgbColor
        | T::RealPoint2d
        | T::RealPoint3d
        | T::RealVector2d
        | T::RealVector3d
        | T::RealQuaternion
        | T::RealEulerAngles2d
        | T::RealEulerAngles3d
        | T::RealPlane2d
        | T::RealPlane3d
        | T::RealMatrix3x3
        | T::TagReference
        | T::Data
        | T::VertexBuffer
        | T::Pointer
        | T::NonCacheRuntimeValue => Class::Alone,
        T::Unknown | T::Pad | T::UselessPad | T::Skip | T::Explanation | T::Custom | T::Terminator => Class::Nothing,
    }
}

/// How well a field of a file fits a field of today, 0 best, `None` not at all:
/// Sapien's own table (Reach 0x1409E0AC0, the same in Halo 4 at 0x140A87CC0).
///
/// | Fit | Pair |
/// |---|---|
/// | 0 | the same type with the same options or the same definition |
/// | 1 | the same class in any size: enums or flags with the same options, block indices or block flags of the same block; custom block indices; real colors; strings with string ids |
/// | 2, 3 | flags, enums: another version of the option list of the same name |
/// | 4 | an integer in the file for an enum of today, not the other way round |
/// | 5 | integers and reals of any size: single values, or bounds with bounds |
/// | 6 | an integer and a block index, either way |
/// | 7 | another version of the same struct, block, array, resource or interop |
///
/// Everything else (angles, 64-bit integers, tags, points, vectors,
/// references, data) fits only its own type.
pub fn field_fit(file: &TagFieldDefinition<'_>, today: &FieldOfToday) -> Option<u8> {
    fit(file.layout, file.layout.fields.get(file.index())?, today)
}

fn fit(layout: &TagLayout, stored: &TagFieldLayout, today: &FieldOfToday) -> Option<u8> {
    use Class as C;
    let same_type = stored.field_type == today.field_type;
    let any_size = Some(u8::from(!same_type));
    let same_target = || today.target.as_deref().is_none_or(|target| definition_name(layout, stored) == Some(target));
    match (class(stored.field_type), class(today.field_type)) {
        (C::Enum, C::Enum) | (C::Flags, C::Flags) => {
            let not_asked = today.options.is_empty() && today.target.is_none();
            let options_of_today = today.options.iter().map(|name| clean_field_name(name));
            if not_asked || clean_options(layout, stored.definition as usize).eq(options_of_today) {
                Some(u8::from(!same_type || !same_target()))
            } else if today.target.is_none() || !same_target() {
                None
            } else if class(today.field_type) == C::Flags {
                Some(2)
            } else {
                Some(3)
            }
        }
        (C::BlockIndex, C::BlockIndex) | (C::BlockFlags, C::BlockFlags) => any_size.filter(|_| same_target()),
        (C::CustomBlockIndex, C::CustomBlockIndex) | (C::RealColor, C::RealColor) | (C::Text, C::Text) => any_size,
        (C::Integer, C::Enum) => Some(4),
        (C::Integer | C::Real, C::Integer | C::Real)
        | (C::IntegerBounds | C::RealBounds, C::IntegerBounds | C::RealBounds) => Some(if same_type { 0 } else { 5 }),
        (C::Integer, C::BlockIndex | C::CustomBlockIndex) | (C::BlockIndex | C::CustomBlockIndex, C::Integer) => Some(6),
        (C::Container, C::Container) if same_type && same_target() => {
            let held = held_struct(layout, stored)?;
            let same_version = today.options.is_empty()
                || value_names(layout, held).eq(today.options.iter().map(|name| Cow::Borrowed(&**name)));
            Some(if same_version { 0 } else { ANOTHER_VERSION })
        }
        (C::Alone, C::Alone) if same_type => Some(0),
        _ => None,
    }
}

/// The name of the definition a field's type goes with.
fn definition_name<'a>(layout: &'a TagLayout, field: &TagFieldLayout) -> Option<&'a str> {
    let at = field.definition as usize;
    let offset = match field.field_type.registry_kind()? {
        RegistryKind::EnumFlags => layout.string_lists.get(at)?.offset,
        RegistryKind::Struct => layout.struct_layouts.get(at)?.name_offset,
        RegistryKind::Block => layout.block_layouts.get(at)?.name_offset,
        RegistryKind::Array => layout.array_layouts.get(at)?.name_offset,
        RegistryKind::Resource => layout.resource_layouts.get(at)?.name_offset,
        RegistryKind::Interop => layout.interop_layouts.get(at)?.name_offset,
        RegistryKind::Data => return None,
    };
    layout.get_string(offset)
}

/// The struct that a container field holds.
fn held_struct(layout: &TagLayout, field: &TagFieldLayout) -> Option<usize> {
    let at = field.definition as usize;
    let held = match field.field_type {
        TagFieldType::Struct => field.definition,
        TagFieldType::Block => layout.block_layouts.get(at)?.struct_index,
        TagFieldType::Array => layout.array_layouts.get(at)?.struct_index,
        TagFieldType::PageableResource => layout.resource_layouts.get(at)?.struct_index,
        TagFieldType::ApiInterop => layout.interop_layouts.get(at)?.struct_index,
        _ => return None,
    };
    Some(held as usize)
}

/// The clean names of a struct's fields that hold a value.
fn value_names(layout: &TagLayout, struct_index: usize) -> impl Iterator<Item = Cow<'_, str>> {
    struct_fields(layout, struct_index)
        .filter(|(_, field)| class(field.field_type) != Class::Nothing)
        .map(|(_, field)| clean_field_name(layout.get_string(field.name_offset).unwrap_or("")))
}

/// The clean names of an option list, none for a list the layout does not have.
fn clean_options(layout: &TagLayout, list: usize) -> impl Iterator<Item = Cow<'_, str>> {
    let offsets = layout
        .string_lists
        .get(list)
        .and_then(|list| layout.string_offsets.get(list.first as usize..)?.get(..list.count as usize))
        .unwrap_or_default();
    offsets.iter().map(|&offset| clean_field_name(layout.get_string(offset).unwrap_or("")))
}

/// The fields called `name`, in the struct's order.
fn of_name(fields: &[(Cow<'_, str>, usize)], name: &str) -> impl Iterator<Item = usize> {
    fields.iter().filter(move |(stored, _)| *stored == name).map(|&(_, index)| index)
}

impl RenamedField {
    /// [`field_fit`], and for a container also by the guid of its struct: a
    /// definition that was renamed with its field (`materials` and
    /// `model_material_block`, now `materials old` and
    /// `model_material_block_old`) is still the same one.
    fn fit(&self, layout: &TagLayout, stored: &TagFieldLayout) -> Option<u8> {
        fit(layout, stored, &self.today).or_else(|| {
            let held = layout.struct_layouts.get(held_struct(layout, stored)?)?.guid;
            (stored.field_type == self.today.field_type && self.held == Some(held)).then_some(ANOTHER_VERSION)
        })
    }
}

//================================================================================
// What a layout stores under an old name
//================================================================================

impl OldNames {
    /// `game`'s old names from `definitions_root`, read by the first who asks;
    /// others wait for it.
    pub fn for_definitions(definitions_root: &Path, game: GameId) -> Arc<OldNames> {
        type Slot = Arc<OnceLock<Arc<OldNames>>>;
        type ByGame = HashMap<GameId, HashMap<PathBuf, Slot>>;
        static READ: OnceLock<Mutex<ByGame>> = OnceLock::new();
        let slot = {
            let mut cache = locked(READ.get_or_init(Mutex::default));
            let roots = cache.entry(game).or_default();
            match roots.get(definitions_root) {
                Some(slot) => Arc::clone(slot),
                None => Arc::clone(roots.entry(definitions_root.to_owned()).or_default()),
            }
        };
        Arc::clone(slot.get_or_init(|| Arc::new(Self::read(&definitions_root.join(game.as_str())))))
    }

    /// Whether the game renamed nothing.
    pub(in crate::tag_files) fn is_empty(&self) -> bool {
        self.structs.is_empty() && self.lists.is_empty()
    }

    /// Whether `layout` stores any field or option under an old name.
    pub(in crate::tag_files) fn applies_to(&self, layout: &TagLayout) -> bool {
        (0..layout.struct_layouts.len()).any(|index| !self.renamed_fields(layout, index).is_empty())
            || (0..layout.string_lists.len()).any(|list| {
                self.options_of(layout, list).iter().any(|option| {
                    clean_options(layout, list).all(|stored| *stored != *option.name)
                        && option.stored_in(layout, list).is_some()
                })
            })
    }

    /// The fields of a struct of `layout` that today's names find elsewhere
    /// than at the first field of that name: today's name and the index of the
    /// field. Today's name wins if a field of that name fits, then the old
    /// names in their order; of several fields of one name the best fit, and
    /// of equal ones the first.
    pub(in crate::tag_files) fn renamed_fields(&self, layout: &TagLayout, struct_index: usize) -> Vec<(&str, usize)> {
        let renamed = self.struct_of(layout, struct_index).map(|of| &*of.fields).unwrap_or_default();
        if renamed.is_empty() {
            return Vec::new();
        }
        let stored: Vec<(Cow<'_, str>, usize)> = struct_fields(layout, struct_index)
            .filter_map(|(index, field)| Some((clean_field_name(layout.get_string(field.name_offset)?), index)))
            .collect();
        renamed
            .iter()
            .filter_map(|field| {
                let best = |name: &str| {
                    of_name(&stored, name)
                        .filter_map(|index| Some((field.fit(layout, &layout.fields[index])?, index)))
                        .min()
                };
                let (_, index) = best(&field.name).or_else(|| field.old.iter().find_map(|name| best(name)))?;
                (of_name(&stored, &field.name).next() != Some(index)).then_some((&*field.name, index))
            })
            .collect()
    }

    /// The option of `layout`'s string list `list` that is `name` today and is
    /// stored under an old name. Letter case counts, as in Sapien (Reach
    /// 0x1409E1210).
    pub(in crate::tag_files) fn stored_option(&self, layout: &TagLayout, list: usize, name: &str) -> Option<u32> {
        let name = clean_field_name(name);
        self.options_of(layout, list).iter().find(|option| *option.name == *name)?.stored_in(layout, list)
    }

    /// The struct of the same name, in the same version if there are several;
    /// else the one of the same guid.
    fn struct_of(&self, layout: &TagLayout, struct_index: usize) -> Option<&StructNames> {
        let stored = layout.struct_layouts.get(struct_index)?;
        let versions = layout.get_string(stored.name_offset).and_then(|name| self.by_name.get(name));
        let versions = versions.map(Vec::as_slice).unwrap_or_default();
        let index = versions
            .iter()
            .find(|&&index| self.structs[index].guid == stored.guid)
            .or(versions.first())
            .or_else(|| self.by_guid.get(&stored.guid))?;
        self.structs.get(*index)
    }

    fn options_of(&self, layout: &TagLayout, list: usize) -> &[RenamedOption] {
        layout
            .string_lists
            .get(list)
            .and_then(|list| layout.get_string(list.offset))
            .and_then(|name| self.lists.get(name))
            .map(Vec::as_slice)
            .unwrap_or_default()
    }
}

impl RenamedOption {
    /// The index of the option in a list that has it under an old name.
    fn stored_in(&self, layout: &TagLayout, list: usize) -> Option<u32> {
        let index = self.old.iter().find_map(|old| clean_options(layout, list).position(|stored| *stored == **old))?;
        u32::try_from(index).ok()
    }
}

impl TagFile {
    /// After this, asking for today's name finds a field stored under an old
    /// one, in `field`, paths, plans and options alike. Today's name wins if it
    /// is there and fits ([`field_fit`]); else the old names in the order they
    /// are written, the first with a fit; among fields of one name the best
    /// fit.
    ///
    /// The stored names, the display and the written bytes do not change. A tag
    /// with an old field gets a layout of its own, one per layout and game that
    /// all such tags share; every other tag keeps the one it has.
    ///
    /// The backends call this for the tags they load.
    pub fn use_old_names(&mut self, names: &Arc<OldNames>) {
        let stream = self.main_stream_mut();
        if let Some(layout) = TagLayout::with_old_names(&stream.layout, names) {
            stream.layout = layout;
        }
    }
}

//================================================================================
// Reading the definitions
//================================================================================

/// The parts of a definition file that name things.
#[derive(serde::Deserialize)]
struct Definitions {
    structs: Option<BTreeMap<String, StructDefinition>>,
    blocks: Option<BTreeMap<String, Holder>>,
    arrays: Option<BTreeMap<String, Holder>>,
    resources: Option<BTreeMap<String, Holder>>,
    interops: Option<BTreeMap<String, Holder>>,
    enums_flags: Option<BTreeMap<String, OptionList>>,
}

#[derive(serde::Deserialize)]
struct StructDefinition {
    guid: String,
    fields: Vec<FieldDefinition>,
}

#[derive(serde::Deserialize)]
struct FieldDefinition {
    #[serde(rename = "type")]
    type_name: String,
    name: Option<String>,
    /// A name for the types that go with a definition; a number or an object
    /// for others.
    #[serde(default)]
    definition: serde_json::Value,
}

/// A block, array, resource or interop: what it holds.
#[derive(serde::Deserialize)]
struct Holder {
    #[serde(rename = "struct")]
    struct_name: String,
}

#[derive(serde::Deserialize)]
struct OptionList {
    options: Vec<Option<String>>,
}

impl FieldDefinition {
    /// The type and clean name of a field that holds a value.
    fn value(&self) -> Option<(TagFieldType, Cow<'_, str>)> {
        let field_type = TagFieldType::from_json_name(&self.type_name)?;
        (class(field_type) != Class::Nothing)
            .then(|| (field_type, clean_field_name(self.name.as_deref().unwrap_or(""))))
    }
}

/// The names a raw name says it had.
fn former_names(raw: &str) -> Box<[Box<str>]> {
    old_names(raw)
        .map(clean_field_name)
        .filter(|old| !old.is_empty())
        .map(|old| Box::from(old.as_ref()))
        .collect()
}

impl Definitions {
    /// The fields of a struct that had other names. Of several fields of one
    /// name only the first counts, as a lookup finds that one.
    fn renamed(&self, definition: &StructDefinition) -> Vec<RenamedField> {
        let fields = &definition.fields;
        fields
            .iter()
            .enumerate()
            .filter_map(|(position, field)| {
                let old = former_names(field.name.as_deref()?);
                if old.is_empty() {
                    return None;
                }
                let (field_type, name) = field.value()?;
                let mut earlier = fields.iter().take(position).filter_map(FieldDefinition::value);
                if earlier.any(|(_, earlier)| earlier == name) {
                    return None;
                }
                let (today, held) = self.field_of_today(field_type, field.definition.as_str());
                Some(RenamedField { name: Box::from(&*name), old, today, held })
            })
            .collect()
    }

    fn field_of_today(&self, field_type: TagFieldType, definition: Option<&str>) -> (FieldOfToday, Option<[u8; 16]>) {
        let named = definition.filter(|_| field_type.registry_kind().is_some_and(|kind| kind != RegistryKind::Data));
        let held = named.and_then(|name| self.held_struct(field_type, name));
        let list = named.and_then(|name| self.enums_flags.as_ref()?.get(name));
        let options: Arc<[Box<str>]> = match (held, class(field_type)) {
            (Some(held), _) => {
                held.fields.iter().filter_map(FieldDefinition::value).map(|(_, name)| Box::from(&*name)).collect()
            }
            (None, Class::Enum | Class::Flags) => list
                .into_iter()
                .flat_map(|list| &list.options)
                .map(|name| Box::from(&*clean_field_name(name.as_deref().unwrap_or(""))))
                .collect(),
            (None, _) => Arc::from(Vec::new()),
        };
        let today = FieldOfToday { field_type, options, target: named.map(|name| Arc::from(persisted_string(name))) };
        // Halo 2's structs have no guid; theirs is all zero.
        (today, held.and_then(|held| parse_guid_hex(&held.guid)).filter(|guid| *guid != [0; 16]))
    }

    fn held_struct(&self, field_type: TagFieldType, name: &str) -> Option<&StructDefinition> {
        let structs = self.structs.as_ref()?;
        let holders = match field_type {
            TagFieldType::Struct => return structs.get(name),
            TagFieldType::Block => &self.blocks,
            TagFieldType::Array => &self.arrays,
            TagFieldType::PageableResource => &self.resources,
            TagFieldType::ApiInterop => &self.interops,
            _ => return None,
        };
        structs.get(&holders.as_ref()?.get(name)?.struct_name)
    }
}

impl OldNames {
    /// The old names in one game's folder of definitions. Several files
    /// can describe the same struct or list. The first file for a struct
    /// version counts, and the first with any aliases counts for each list.
    fn read(folder: &Path) -> Self {
        let mut files: Vec<PathBuf> = std::fs::read_dir(folder)
            .into_iter()
            .flatten()
            .flatten()
            .map(|entry| entry.path())
            .filter(|path| {
                path.extension().is_some_and(|extension| extension == "json")
                    && path.file_name().is_some_and(|name| !name.to_string_lossy().starts_with('_'))
            })
            .collect();
        files.sort();
        let mut names = Self::default();
        for file in files {
            let definitions: Option<Definitions> =
                std::fs::read(file).ok().and_then(|bytes| serde_json::from_slice(&bytes).ok());
            if let Some(definitions) = definitions {
                names.add(&definitions);
            }
        }
        if names.lists.is_empty() && names.structs.iter().all(|of| of.fields.is_empty()) {
            return Self::default();
        }
        names
    }

    fn add(&mut self, definitions: &Definitions) {
        for (name, definition) in definitions.structs.iter().flatten() {
            let Some(guid) = parse_guid_hex(&definition.guid) else { continue };
            let versions = self.by_name.entry(Box::from(persisted_string(name))).or_default();
            if versions.iter().any(|&index| self.structs[index].guid == guid) {
                continue;
            }
            let index = self.structs.len();
            versions.push(index);
            if guid != [0; 16] {
                self.by_guid.entry(guid).or_insert(index);
            }
            // Kept without old names too: a tag with this version of the
            // struct is not to be asked for another version's.
            self.structs.push(StructNames { guid, fields: definitions.renamed(definition) });
        }
        for (name, list) in definitions.enums_flags.iter().flatten() {
            let name = persisted_string(name);
            if self.lists.contains_key(name) {
                continue;
            }
            let renamed: Vec<RenamedOption> = list
                .options
                .iter()
                .flatten()
                .filter_map(|raw| {
                    let old = former_names(raw);
                    (!old.is_empty()).then(|| RenamedOption { name: Box::from(&*clean_field_name(raw)), old })
                })
                .collect();
            if !renamed.is_empty() {
                self.lists.insert(Box::from(name), renamed);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_kits::{TempDir, definition, definitions_root};

    #[test]
    fn the_first_struct_version_and_first_alias_bearing_list_win_in_file_order() {
        let root = TempDir::new("blam-tags-old-names");
        let folder = root.join(GameId::HaloReach.as_str());
        std::fs::create_dir(&folder).unwrap();
        let write = |file: &str, json: &str| std::fs::write(folder.join(file), json).unwrap();
        write("c.json", r#"{
            "structs": {
                "example": {
                    "guid": "01010101010101010101010101010101",
                    "fields": [{"type": "real", "name": "field{losing alias}"}]
                }
            },
            "enums_flags": {"example_flags": {"options": ["option{losing alias}"]}}
        }"#);
        write("b.json", r#"{
            "structs": {
                "example": {
                    "guid": "02020202020202020202020202020202",
                    "fields": [{"type": "real", "name": "field{older|oldest}"}]
                }
            },
            "enums_flags": {"example_flags": {"options": [null, "option{older|oldest}"]}}
        }"#);
        write("a.json", r#"{
            "structs": {
                "example": {
                    "guid": "01010101010101010101010101010101",
                    "fields": [{"type": "real", "name": "field"}]
                }
            },
            "enums_flags": {"example_flags": {"options": ["option"]}}
        }"#);

        let names = OldNames::for_definitions(&root, GameId::HaloReach);
        let versions = &names.by_name["example"];
        assert_eq!(versions.len(), 2);
        assert_eq!(names.by_guid[&[1; 16]], versions[0]);
        assert!(names.structs[versions[0]].fields.is_empty());
        assert_eq!(names.by_guid[&[2; 16]], versions[1]);
        let field = &names.structs[versions[1]].fields[0];
        assert_eq!((&*field.old[0], &*field.old[1]), ("older", "oldest"));
        let options = &names.lists["example_flags"];
        assert_eq!(options.len(), 1);
        assert_eq!((&*options[0].old[0], &*options[0].old[1]), ("older", "oldest"));

        assert!(Arc::ptr_eq(&names, &OldNames::for_definitions(&root, GameId::HaloReach)));
        assert!(OldNames::for_definitions(&root, GameId::Halo4).is_empty());
        let other_root = TempDir::new("blam-tags-other-old-names");
        assert!(OldNames::for_definitions(&other_root, GameId::HaloReach).is_empty());
    }

    /// What `layout` says of its field `index`, as a definition of today.
    fn as_today(layout: &TagLayout, index: usize) -> FieldOfToday {
        let field = &layout.fields[index];
        let options: Arc<[Box<str>]> = match class(field.field_type) {
            Class::Enum | Class::Flags => {
                clean_options(layout, field.definition as usize).map(|name| Box::from(&*name)).collect()
            }
            Class::Container => {
                let held = held_struct(layout, field).expect("a container holds a struct");
                value_names(layout, held).map(|name| Box::from(&*name)).collect()
            }
            _ => Arc::from(Vec::new()),
        };
        FieldOfToday {
            field_type: field.field_type,
            options,
            target: definition_name(layout, field).map(Arc::from),
        }
    }

    /// The eight fits, and pairs of each kind that do not fit.
    #[test]
    fn a_field_fits_as_in_sapiens_table() {
        use TagFieldType as T;
        let layout = TagLayout::from_json(definition("haloreach_mcc/scenario.json")).expect("the Reach layout");
        let of_type = |field_type: T| {
            let index = layout.fields.iter().position(|field| {
                field.field_type == field_type
                    && match class(field_type) {
                        Class::Enum | Class::Flags => clean_options(&layout, field.definition as usize).count() > 1,
                        _ => true,
                    }
            });
            index.unwrap_or_else(|| panic!("no {field_type:?} in the layout"))
        };
        let fits = |file: T, today: &FieldOfToday| field_fit(&TagFieldDefinition::new(&layout, of_type(file)), today);
        let plain = |field_type: T| FieldOfToday { field_type, options: Arc::from(Vec::new()), target: None };
        let other = |today: &FieldOfToday| FieldOfToday { target: Some(Arc::from("no such definition")), ..today.clone() };

        for (index, field) in layout.fields.iter().enumerate() {
            let itself = field_fit(&TagFieldDefinition::new(&layout, index), &as_today(&layout, index));
            let expected = (class(field.field_type) != Class::Nothing).then_some(0);
            assert_eq!(itself, expected, "field {index} of type {:?} with itself", field.field_type);
        }

        let short_enum = as_today(&layout, of_type(T::ShortEnum));
        assert_eq!(fits(T::ShortEnum, &FieldOfToday { field_type: T::LongEnum, ..short_enum.clone() }), Some(1));
        assert_eq!(fits(T::String, &plain(T::StringId)), Some(1));

        let fewer = |today: &FieldOfToday| {
            let options = today.options.iter().skip(1).cloned().collect();
            FieldOfToday { options, ..today.clone() }
        };
        let long_flags = as_today(&layout, of_type(T::LongFlags));
        assert_eq!(fits(T::LongFlags, &fewer(&long_flags)), Some(2));
        assert_eq!(fits(T::ShortEnum, &fewer(&short_enum)), Some(3));
        assert_eq!(fits(T::ShortEnum, &other(&fewer(&short_enum))), None);
        assert_eq!(fits(T::ShortEnum, &long_flags), None);

        assert_eq!(fits(T::LongInteger, &short_enum), Some(4));
        assert_eq!(fits(T::ShortEnum, &plain(T::LongInteger)), None);

        assert_eq!(fits(T::ShortInteger, &plain(T::Real)), Some(5));
        assert_eq!(fits(T::Real, &plain(T::CharInteger)), Some(5));
        assert_eq!(fits(T::ShortIntegerBounds, &plain(T::RealBounds)), Some(5));
        assert_eq!(fits(T::Real, &plain(T::RealBounds)), None);
        assert_eq!(fits(T::Angle, &plain(T::Real)), None);

        assert_eq!(fits(T::ShortInteger, &plain(T::ShortBlockIndex)), Some(6));
        assert_eq!(fits(T::ShortBlockIndex, &plain(T::LongInteger)), Some(6));
        assert_eq!(fits(T::Real, &plain(T::ShortBlockIndex)), None);
        assert_eq!(fits(T::ShortBlockIndex, &other(&plain(T::ShortBlockIndex))), None);

        for container in [T::Struct, T::Block] {
            let today = as_today(&layout, of_type(container));
            let another_version = FieldOfToday { options: Arc::from([Box::from("only")]), ..today.clone() };
            assert_eq!(fits(container, &another_version), Some(7));
            assert_eq!(fits(container, &other(&today)), None);
        }
    }

    /// Add a name to a layout's strings; where it is there.
    fn put_string(layout: &mut TagLayout, text: &str) -> u32 {
        let offset = layout.string_data.len() as u32;
        layout.string_data.extend_from_slice(text.as_bytes());
        layout.string_data.push(0);
        offset
    }

    fn written(layout: &TagLayout) -> Vec<u8> {
        let mut bytes = Vec::new();
        layout.write(&mut bytes).expect("write to memory");
        bytes
    }

    /// A Reach light from before `maximum distance` was renamed, as
    /// `covenant_explosion_tiny` is: today's name finds the field, the stored
    /// one still does, and what is written is what was read.
    #[test]
    fn a_field_stored_under_an_old_name_answers_to_todays() {
        let names = OldNames::for_definitions(&definitions_root(), GameId::HaloReach);
        let today = Arc::new(TagLayout::from_json(definition("haloreach_mcc/light.json")).expect("the Reach layout"));
        assert!(TagLayout::with_old_names(&today, &names).is_none(), "a tag of today keeps its layout");

        let (struct_index, field) = (0..today.struct_layouts.len())
            .find_map(|index| Some((index, today.find_field(index, "attenuation end distance")?)))
            .expect("the field is in the layout");
        let mut old = TagLayout::clone(&today);
        old.fields[field].name_offset = put_string(&mut old, "maximum distance");
        let old = Arc::new(old);
        assert_eq!(old.find_field(struct_index, "attenuation end distance"), None);

        let read = TagLayout::with_old_names(&old, &names).expect("the layout has an old name");
        assert_eq!(read.find_field(struct_index, "attenuation end distance"), Some(field));
        assert_eq!(read.find_field(struct_index, "maximum distance"), Some(field));
        assert_eq!(read.get_string(read.fields[field].name_offset), Some("maximum distance"));
        assert_eq!(written(&read), written(&old));
        let again = TagLayout::with_old_names(&old, &names).expect("the layout has an old name");
        assert!(Arc::ptr_eq(&read, &again), "all tags of the layout share it");

        // A mixed layout can contain both names. The stored field with the
        // current name wins even when the older one stands before it.
        let mut mixed = TagLayout::clone(&old);
        let current = struct_fields(&mixed, struct_index)
            .find(|(index, candidate)| *index != field && candidate.field_type == mixed.fields[field].field_type)
            .map(|(index, _)| index)
            .expect("another real in the same struct");
        mixed.fields[current].name_offset = put_string(&mut mixed, "attenuation end distance");
        assert!(names.renamed_fields(&mixed, struct_index).iter().all(|(name, _)| *name != "attenuation end distance"));
        assert_eq!(mixed.find_field(struct_index, "attenuation end distance"), Some(current));
        assert_eq!(mixed.find_field(struct_index, "maximum distance"), Some(field));

        // A field of the old name that was something else is not taken.
        let mut unlike = TagLayout::clone(&old);
        unlike.fields[field].field_type = TagFieldType::Angle;
        assert!(TagLayout::with_old_names(&Arc::new(unlike), &names).is_none());
    }

    /// The same for an option: `first person{first person only}`.
    #[test]
    fn an_option_stored_under_an_old_name_answers_to_todays() {
        let names = OldNames::for_definitions(&definitions_root(), GameId::HaloReach);
        let mut layout =
            TagLayout::from_json(definition("haloreach_mcc/area_screen_effect.json")).expect("the Reach layout");
        let list = (0..layout.string_lists.len())
            .find(|&list| layout.get_string(layout.string_lists[list].offset) == Some("area_screen_effect_flags_definition"))
            .expect("the list is in the layout");
        let option = clean_options(&layout, list).position(|name| name == "first person").expect("the option of today");
        let at = layout.string_lists[list].first as usize + option;
        let stored = layout.string_offsets[at];
        layout.string_offsets[at] = put_string(&mut layout, "first person only");

        let old = TagLayout::with_old_names(&Arc::new(layout.clone()), &names).expect("the layout has an old option");
        assert_eq!(old.old_option_index(list as u32, "first person"), Some(option as u32));
        assert_eq!(old.old_option_index(list as u32, "First Person"), None);
        assert_eq!(old.old_option_index(list as u32, "unattached"), None);

        let current = usize::from(option == 0);
        let first = layout.string_lists[list].first as usize;
        layout.string_offsets[first + current] = stored;
        let field = layout.fields.iter().find(|field| {
            field.definition as usize == list && matches!(class(field.field_type), Class::Enum | Class::Flags)
        }).expect("a field using the list");
        assert_eq!(crate::tag_files::tag_fields::find_option_index(&layout, field, "first person"), Some(current as u32));
    }
}
