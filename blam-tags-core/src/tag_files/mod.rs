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
pub mod files;
