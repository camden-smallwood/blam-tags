//! The tag system the rest of the workspace stands on: tag files and their
//! layouts, the field data, definitions and group schema, the per-field
//! codecs, editing primitives, paths, and the maths and game identities
//! they need (decision U-A: the generated lineage types in
//! `blam-tags-definitions` sit on this crate, and blam-tags' concept
//! readers sit on them). blam-tags re-exports everything here, so callers
//! keep writing `blam_tags::…`.

pub mod math;
pub mod io;
pub mod error;
pub mod fields;
pub mod field_name;
pub mod element_label;
pub mod string_editor;
pub mod index_targets;
pub mod block_remap;
pub mod string_list;
pub mod layout;
pub mod layout_cache;
pub mod schema;
pub mod schema_compare;
pub mod schema_compat;
pub mod data;
pub mod data_text;
pub mod field_path;
/// `/`-separated path navigation.
#[doc(hidden)]
pub mod path;
pub mod stream;
pub mod file;
pub mod classic;
pub mod api;
pub mod definition;
pub mod game;
/// The tag-resource xsync state (the monolithic caches' resource format).
pub mod xsync;
pub mod tag_function;
pub mod paths;
pub mod fs;
pub mod import_info;
pub mod typed_enums;
pub mod text;
#[doc(hidden)]
pub mod heap_size;
#[doc(hidden)]
pub mod sort;
#[doc(hidden)]
pub mod definitions_folder;
#[doc(hidden)]
pub mod fast_hash;
// Public to downstream crates' tests under the `test-kits` feature.
#[cfg(any(test, feature = "test-kits"))]
pub mod test_kits;
// The never-panics source scan, for every crate's tests (`test-kits`).
#[cfg(any(test, feature = "test-kits"))]
pub mod panic_scan;
#[cfg(feature = "halo5")]
pub mod halo5;

pub use api::{
    TagArray, TagArrayMut, TagBlock, TagBlockElement, TagBlockMut, TagField, TagFieldMut, TagFlag,
    TagFlagMut, TagFlagOption, TagGroup, TagIndexError, TagOptions, TagPasteError, TagResource,
    TagResourceCopyError, TagResourceKind, TagSetError, TagStruct, TagStructMut,
};
pub use definition::{
    TagApiInteropDefinition, TagArrayDefinition, TagBlockDefinition, TagDefinitions,
    TagFieldDefinition, TagResourceDefinition, TagStructDefinition,
};
pub use fields::{
    format_group_tag, parse_group_tag, ApiInteropData, StringIdData, TagFieldData, TagFieldType,
    TagReferenceData,
};
pub use field_name::{clean_field_name, option_display_name, parse_field_name, FieldNameInfo};
pub use field_path::{TagFieldPath, TagFieldPathSegment};
pub use error::TagReadError;
pub use typed_enums::{Enum, EnumRead, Flags, SchemaEnum, TagInt};
pub use file::{
    BIG_ENDIAN_UNSAVEABLE_REASON, MONOLITHIC_UNSAVEABLE_REASON, TagFile, TagFileHeader,
};
pub use heap_size::TagHeapSize;
pub use io::Endian;
pub use layout::{TagLayout, TagTemplateHole};
pub use schema::{TagGroupMeta, TagSchemaError};
pub use schema_compare::{
    compare_root_layout, field_key, FieldDiff, FieldKey, LayoutComparison, LayoutSeverity,
};
pub use schema_compat::{
    compare_group_layouts, struct_trees_are_wire_identical, AliasIndex, BlockReason,
    CompatSeverity, FieldComparison, FieldFacts, FieldVerdict, GroupComparison, StructComparison,
    StructIndexMap, StructPairId, TypeEquivalence, WireMismatch,
};
pub use tag_function::{
    BlobFunction, ColorGraphType, FunctionCurve, FunctionEncoding, FunctionFlags, FunctionType,
    H2Function, H2FunctionError, TagFunction, TagFunctionError, TagFunctionHeader,
    default_function_definition_bytes,
};
