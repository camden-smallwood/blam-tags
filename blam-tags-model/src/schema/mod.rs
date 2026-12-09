//! One game's definitions, every group file read into a single table of
//! structs, blocks, arrays, option lists, datas, resources and interops, each
//! referenced by index.
//!
//! Group files are self-contained apart from their parent groups (`biped.json`
//! uses `unit.json`'s structs), so a name is looked up in the group's file and
//! then up its parent chain. Names are not unique across files — classic option
//! lists are all called `flags` or `type`, and Bungie reused struct names across
//! source files — so identity comes from content: definitions are merged when
//! their names, contents and everything they reference agree
//! ([`load::merge_identical`]). From Halo 3 on, a struct's guid identifies it
//! outright; where two files disagree on a guid's fields (a render method
//! expanded in `beam_system.json`, wrapped in `shader_beam.json`), the file the
//! struct is the root of wins.

mod field_type;
mod load;

pub use field_type::FieldType;

use serde::{Deserialize, Serialize};

use crate::games::Game;
use crate::markup::DisplayName;

pub type StructId = u32;
pub type BlockId = u32;
pub type ArrayId = u32;
pub type ListId = u32;
pub type DataId = u32;
pub type ResourceId = u32;
pub type InteropId = u32;

/// One game's definitions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GameSchema {
    pub game: Game,
    pub groups: Vec<GameGroup>,
    pub structs: Vec<GameStruct>,
    pub blocks: Vec<GameBlock>,
    pub arrays: Vec<GameArray>,
    pub lists: Vec<GameList>,
    pub datas: Vec<GameData>,
    pub resources: Vec<GameResource>,
    pub interops: Vec<GameInterop>,
    /// Anything that didn't read cleanly: unresolved names, size
    /// disagreements, guid conflicts. Empty is the expectation.
    pub report: Vec<String>,
}

/// A tag group.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GameGroup {
    pub name: String,
    /// The group tag (`weap`).
    pub tag: String,
    /// The parent group's name, resolved from a tag where the dump gives one.
    pub parent: Option<String>,
    pub version: u32,
    pub flags: u32,
    /// The block whose single element is the tag's root.
    pub root: BlockId,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GameStruct {
    pub name: String,
    /// Bungie's persistent identifier (Halo 3 on); `None` in the classic games.
    pub guid: Option<String>,
    /// Bytes, summed from the fields.
    pub size: u32,
    /// The size the dump declares; equal to `size` except where reported.
    pub declared_size: u32,
    pub size_string: Option<String>,
    /// The `.cpp` it was compiled in (Halo 3 on).
    pub source_file: Option<String>,
    pub flags: Option<u64>,
    pub fields: Vec<GameField>,
    /// Halo 2: this struct's older versions, oldest first (`…__v0`, `…__v1`).
    pub versions: Vec<StructId>,
    /// Halo 2: for an old version, the current struct and the version number.
    pub version_of: Option<(StructId, u32)>,
    /// The groups whose definitions reach it.
    pub groups: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GameField {
    pub ty: FieldType,
    /// The name as dumped, markup included.
    pub raw_name: Option<String>,
    pub name: DisplayName,
    pub def: FieldDef,
    /// Byte offset in the struct.
    pub offset: u32,
    pub size: u32,
    /// `sted` for a string id with a string editor.
    pub group_tag: Option<String>,
    pub string_editor: Option<String>,
    /// Editor rule for a block index's target (`index-targets.md`).
    pub index_target: Option<serde_json::Value>,
}

/// What a field's `definition` names.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum FieldDef {
    None,
    Struct(StructId),
    Block(BlockId),
    Array(ArrayId),
    /// An enum's or flags' option list.
    List(ListId),
    Data(DataId),
    Resource(ResourceId),
    Interop(InteropId),
    /// A block index or block flags field: the block it indexes, when the
    /// name resolves in the field's group.
    IndexedBlock { block: Option<BlockId>, name: String },
    /// A custom block index: the search name tool resolves at edit time.
    CustomSearch(String),
    /// Pad and skip byte counts.
    Bytes(u32),
    /// An explanation's text.
    Text(String),
    /// A tag reference's allowed groups (tags) and flags.
    Reference { flags: u32, allowed: Vec<String> },
    /// Slider bounds on a number.
    Slider { min: f64, max: f64, step: f64 },
    /// Anything else, as dumped (custom fields' arguments).
    Other(serde_json::Value),
    /// A name that didn't resolve in the field's group or its parents.
    Unresolved(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GameBlock {
    pub name: String,
    pub structure: StructId,
    pub max_count: u32,
    pub max_count_string: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GameArray {
    pub name: String,
    pub structure: StructId,
    pub count: u32,
    pub count_string: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GameList {
    pub name: String,
    /// Options in value order (an enum's value, a flag's bit), parsed.
    pub options: Vec<DisplayName>,
    pub raw: Vec<String>,
    pub source_file: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GameData {
    pub name: String,
    pub flags: u32,
    pub alignment_bits: u32,
    pub max_size: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GameResource {
    pub name: String,
    pub flags: u32,
    pub structure: StructId,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GameInterop {
    pub name: String,
    pub guid: Option<String>,
    pub structure: StructId,
}

impl GameSchema {
    /// Read every group of `game` from `definitions/<game>/`.
    pub fn load(definitions: &std::path::Path, game: Game) -> Result<GameSchema, String> {
        load::load(definitions, game)
    }

    pub fn group(&self, name: &str) -> Option<&GameGroup> {
        self.groups.iter().find(|g| g.name == name)
    }

    /// The struct of a group's root block.
    pub fn root_struct(&self, group: &GameGroup) -> StructId {
        self.blocks[group.root as usize].structure
    }

    /// The struct a struct, block or array field holds elements of.
    pub fn element_struct(&self, field: &GameField) -> Option<StructId> {
        match field.def {
            FieldDef::Struct(s) => Some(s),
            FieldDef::Block(b) => Some(self.blocks[b as usize].structure),
            FieldDef::Array(a) => Some(self.arrays[a as usize].structure),
            FieldDef::Resource(r) => Some(self.resources[r as usize].structure),
            FieldDef::Interop(i) => Some(self.interops[i as usize].structure),
            _ => None,
        }
    }
}
