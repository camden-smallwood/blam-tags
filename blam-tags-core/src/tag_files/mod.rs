//! The tag system, laid out as the MCC tools' `tag_files/` (reach-tool_faux,
//! the bit-exact decompilation of Reach's `tool.exe`; Ares for the game side):
//! single tag files and their layouts, the per-field data and its codecs, group
//! definitions and the group table, the tag-group access and editing
//! primitives, field locators, and the files a kit's tags live in.

#[doc(hidden)]
pub mod definitions_folder;
pub mod schema_compare;
pub mod schema_compat;
pub mod tag_group_editing;
pub mod single_tag_file_layout;
pub mod tag_import_definitions;
pub mod tag_group_definitions;
pub mod tag_field_names;
pub mod tag_field_locator;
pub mod tag_data_text;
#[doc(hidden)]
pub mod tag_heap_size;
pub mod tag_files_dx9;
pub mod tag_group_layout;
pub mod tag_group_stream_runtime;
pub mod tag_fields;
pub mod tag_group_table;
#[cfg(feature = "halo5")]
pub mod single_tag_file_halo5;
pub mod single_tag_file;
pub mod tag_data;
#[doc(hidden)]
pub mod tag_field_resolve;
pub mod tag_groups;
pub mod tag_field_visitor;
pub mod tag_group_dependencies;
pub mod tag_dependency_definitions;
pub mod files;
pub mod tag_files_sync;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::game::GameId;
use crate::tag_files::single_tag_file::TagFile;
use crate::tag_files::tag_files_sync::TagFileStamp;

/// A tag as a store names it: its group, by tag and by name, and its path.
///
/// The tools name a tag by group tag and path (`s_tag_files_shim`'s slots
/// all take `tag group_tag, char const *name`); the name is carried too
/// because a loose file's extension, and a classic tag's layout, are the
/// group's name in the game's definitions.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TagFileName {
    /// The group's four-character code (`scnr`).
    pub group_tag: u32,
    /// The group's name in the game's definitions (`scenario`), which is a
    /// loose tag's file extension.
    pub group_name: String,
    /// The tag path, `\`-separated, without the extension, in the case the
    /// caller spelled it.
    pub name: String,
}

impl TagFileName {
    pub fn new(group_tag: u32, group_name: impl Into<String>, name: impl Into<String>) -> Self {
        Self { group_tag, group_name: group_name.into(), name: name.into() }
    }

    /// The name as tags compare: `\`-separated and lower case (the games'
    /// tag names ignore case, and references spell them in any).
    pub fn normalized_name(&self) -> String {
        self.name.replace('/', "\\").to_ascii_lowercase()
    }
}

/// Why a store could not hand over a tag. Each holds the store's own error,
/// whole, so its message and the chain behind it read as the store said them.
#[derive(Debug)]
pub enum TagFilesError {
    /// The store has no tag of that name.
    NotFound(Box<dyn std::error::Error + Send + Sync>),
    /// The store holds it, but it could not be read or parsed.
    Unreadable(Box<dyn std::error::Error + Send + Sync>),
}

impl TagFilesError {
    /// The store's error.
    pub fn error(&self) -> &(dyn std::error::Error + Send + Sync + 'static) {
        match self {
            TagFilesError::NotFound(error) | TagFilesError::Unreadable(error) => &**error,
        }
    }

    /// The store's error, taken.
    pub fn into_error(self) -> Box<dyn std::error::Error + Send + Sync> {
        match self {
            TagFilesError::NotFound(error) | TagFilesError::Unreadable(error) => error,
        }
    }
}

impl std::fmt::Display for TagFilesError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(self.error(), f)
    }
}

impl std::error::Error for TagFilesError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.error().source()
    }
}

/// Where a game's tags are kept, and how a tag is read out of it: the tools'
/// `s_tag_files_shim` (reach-tool_faux `tag_files.h:28`), "one table per kind
/// of store" — single tag files, monolithic ones, the cache file builders —
/// of which `tag_files_set_backend` (0x140A13580) installs one.
///
/// Every read is raw: a fresh parse, not kept. The instance table
/// ([`tag_groups::tag_instances::TagInstances`]) is what keeps tags; it
/// reads through here.
pub trait TagFilesBackend: Send + Sync {
    /// The game whose tags this store holds, where it says.
    fn game(&self) -> Option<GameId>;

    /// The folder (or file) the store was opened from
    /// (`get_root_directory_path`).
    fn root_directory_path(&self) -> &Path;

    /// The tag `tag`, read and parsed (`load_from_backend`).
    fn load_from_backend(&self, tag: &TagFileName) -> Result<Arc<TagFile>, TagFilesError>;

    /// Whether the store holds `tag` (`tag_file_exists`).
    fn tag_file_exists(&self, tag: &TagFileName) -> bool;

    /// Whether `tag` cannot be written back to the store
    /// (`tag_file_read_only`).
    fn tag_file_read_only(&self, tag: &TagFileName) -> bool;

    /// What `tag`'s file looks like now, by its metadata
    /// (`tag_file_checksum` / `tag_file_get_last_modification_date`), or
    /// `None` for a store that cannot tell: a tag from such a store is not
    /// kept, as nothing would say when it changed.
    fn tag_file_stamp(&self, tag: &TagFileName) -> Option<TagFileStamp>;

    /// The file holding `tag`, for a store of files
    /// (`tag_file_get_file_reference`); `None` for one that keeps tags
    /// inside other files.
    fn tag_file_path(&self, tag: &TagFileName) -> Option<PathBuf>;

    /// The tag a file of the store holds
    /// (`tag_file_get_name_and_group_tag_from_path`); `None` for a path
    /// outside it, or a store whose tags are not files.
    fn tag_file_name_from_path(&self, path: &Path) -> Option<TagFileName>;
}
