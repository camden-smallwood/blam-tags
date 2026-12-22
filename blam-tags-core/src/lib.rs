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
pub mod element_label;
pub mod string_editor;
pub mod string_list;
pub mod game;
/// The tag-resource xsync state (the monolithic caches' resource format).
pub mod xsync;
pub mod tag_function;
pub mod paths;
pub mod typed_enums;
pub mod text;
#[doc(hidden)]
pub mod sort;
#[doc(hidden)]
pub mod fast_hash;
// Public to downstream crates' tests under the `test-kits` feature.
#[cfg(any(test, feature = "test-kits"))]
pub mod test_kits;
// The never-panics source scan, for every crate's tests (`test-kits`).
#[cfg(any(test, feature = "test-kits"))]
pub mod panic_scan;
pub mod tag_files;

pub use game::GameSet;
pub use tag_files::{TagFileName, TagFilesBackend, TagFilesError};
pub use tag_files::old_names::{field_fit, FieldOfToday, OldNames};
pub use tag_files::read_plan::{Column, ReadPlan, Reads, Want};
pub use tag_files::tag_change::{ChangeCause, ChangedParts, TagChange};
pub use tag_files::tag_groups::{
    TagArray, TagArrayMut, TagBlock, TagBlockElement, TagBlockMut, TagField, TagFieldMut, TagFlag,
    TagFlagMut, TagFlagOption, TagGroup, TagIndexError, TagOptions, TagPasteError, TagReferenceAt,
    TagResource, TagResourceCopyError, TagResourceKind, TagSetError, TagStruct, TagStructMut,
};
pub use tag_files::tag_groups::tag_instances::{
    OpenTag, OpenTags, TagInstances, TagInstancesPolicy, TagInstancesStats, TagReadList, TagStore,
    TagView,
};
pub use tag_files::tag_key::{MountId, StoreId, TagHandle, TagKey, TagName, TagVersion};
pub use tag_files::tag_load_error::TagLoadError;
pub use tag_files::tag_payload::TagBytes;
pub use tag_files::tag_skim::{SkimmedFile, TagDataAt, TagSkim};
pub use tag_files::tag_group_definitions::{
    TagApiInteropDefinition, TagArrayDefinition, TagBlockDefinition, TagDefinitions,
    TagFieldDefinition, TagResourceDefinition, TagStructDefinition,
};
pub use tag_files::tag_fields::{
    format_group_tag, parse_group_tag, ApiInteropData, StringIdData, TagFieldData, TagFieldType,
    TagReferenceData,
};
pub use tag_files::tag_field_names::{clean_field_name, option_display_name, parse_field_name, FieldNameInfo};
pub use tag_files::tag_field_locator::{TagFieldPath, TagFieldPathSegment};
pub use error::TagReadError;
pub use typed_enums::{Enum, EnumRead, Flags, SchemaEnum, TagInt};
pub use tag_files::single_tag_file::{
    BIG_ENDIAN_UNSAVEABLE_REASON, MONOLITHIC_UNSAVEABLE_REASON, TagFile, TagFileHeader,
};
pub use tag_files::tag_heap_size::{SeenBlocks, TagHeapSize};
pub use io::Endian;
pub use tag_files::tag_group_layout::{TagLayout, TagTemplateHole};
pub use tag_files::tag_group_table::{TagGroupMeta, TagSchemaError};
pub use tag_files::schema_compare::{
    compare_root_layout, field_key, FieldDiff, FieldKey, LayoutComparison, LayoutSeverity,
};
pub use tag_files::schema_compat::{
    compare_group_layouts, struct_trees_are_wire_identical, AliasIndex, BlockReason,
    CompatSeverity, FieldComparison, FieldFacts, FieldVerdict, GroupComparison, StructComparison,
    StructIndexMap, StructPairId, TypeEquivalence, WireMismatch,
};
pub use tag_function::{
    BlobFunction, ColorGraphType, FunctionCurve, FunctionEncoding, FunctionFlags, FunctionType,
    H2Function, H2FunctionError, TagFunction, TagFunctionError, TagFunctionHeader,
    default_function_definition_bytes,
};
