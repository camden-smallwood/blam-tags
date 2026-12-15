//! Tag-aware edits (faux `tag_group_editing.cpp`): setting a field from what was
//! typed for it, adding and removing elements with a rollback when a later step
//! fails, and what an edit to a block does to the indices and references that
//! point into it.
//!
//! The primitives the edits are built from are [`crate::TagBlockMut`]'s and
//! [`crate::TagFieldMut`]'s (faux `tag_block_add_element`,
//! `tag_block_delete_element`, `tag_block_delete_all_elements`, …). What this
//! module adds is the path-addressed, error-typed layer an editor applies its
//! edits through: every failure is a [`TagEditError`], and a function that
//! fails before writing leaves the tag as it was.
//!
//! The engine does not parse typed text. An edit that carries text (a value
//! typed into a new row, a grown slot's value) takes a [`FieldInputParser`]
//! from the caller, which owns the units and the game's group names.

pub mod block_edits;
pub mod block_index_targets;
pub mod block_references;

use crate::typed_enums::SchemaEnum;
use crate::{TagField, TagFieldData, TagFieldType, TagFile, TagIndexError, TagOptions, TagPasteError, TagSetError};

/// Why an edit through this module failed. The messages are the ones an editor
/// shows after its own prefix (`Block edit failed for …: `).
#[derive(Debug)]
pub enum TagEditError {
    /// The field path names no field in the tag (any more).
    FieldPathUnresolved,
    /// A block edit's path names no field in the tag (any more).
    BlockPathUnresolved,
    /// The path names a field that is not a block.
    NotABlock,
    /// A block edit's path names a field that is neither a block nor an array.
    NotABlockOrArray,
    /// A block the edit needs is missing.
    BlockNotFound { path: String },
    /// The field at `path` is not a block.
    NotABlockAt { path: String },
    /// A field the edit writes is missing.
    FieldNotFound { path: String },
    /// `path[index]` is past the end of its block.
    ElementOutOfRange { path: String, index: usize },
    /// A block edit's index is past the end of the block.
    IndexOutOfRange { index: usize, len: usize },
    /// A run of deletes names an index past the end of the block as the
    /// deletes before it left it.
    DeleteOutOfRange { path: String },
    /// A grow-and-set names a slot past the length it grows to.
    GrowIndexPastLength { index: usize, len: usize },
    /// The edit would grow the block past its definition's maximum count.
    ExceedsMaximum { path: String, max_count: u32 },
    /// A reorder does not name every element.
    ReorderIncomplete,
    /// A reorder names an element twice, or one the block lacks.
    ReorderInvalid,
    /// Arrays are fixed-count; only an element replaced in place applies.
    ArrayFixedSize,
    /// A replacement carried no element.
    NoCopiedElement,
    /// The field's sub-chunk is absent in this tag version.
    FieldDataAbsent,
    /// The field at `path` is not an enum.
    NotAnEnum { path: String },
    /// The enum at `path` has no option of this name.
    NoSuchOption { path: String, option: &'static str },
    /// The field at `path` is not a `data` field.
    NotDataField { path: String, type_name: String },
    /// The bytes are not a Halo 2 `mapping_function`.
    InvalidFunctionData,
    /// No function byte block at `path`.
    FunctionByteBlockNotFound { path: String },
    /// A function byte element could not be read back after it was added.
    FunctionByteElementMissing,
    /// A function byte element has no `Value` field.
    FunctionByteElementWithoutValue,
    /// The engine refused the value ([`crate::TagFieldMut::set`]).
    Set(TagSetError),
    /// The engine refused the value for the field at `path`.
    SetAt { path: String, error: TagSetError },
    /// A block's element operation refused its index.
    Index(TagIndexError),
    /// A copied element could not be pasted.
    Paste(TagPasteError),
    /// The caller's [`FieldInputParser`] refused the text, with its message.
    Input(String),
    /// Repairing block-index references failed
    /// ([`block_references::remap_block_index_references`]).
    References(String),
    /// The edit panicked ([`caught_edit_panic`]), with the panic's message
    /// when it had one.
    Panic(Option<String>),
    /// The edit failed after it had started changing the tag: a structure op
    /// of several steps, or a reference remap after the structure landed. The
    /// tag may be part-changed.
    Partial(Box<TagEditError>),
}

impl TagEditError {
    /// Whether the edit may have changed the tag before it failed: it failed
    /// part-way ([`TagEditError::Partial`]) or panicked.
    pub fn may_have_changed_tag(&self) -> bool {
        matches!(self, Self::Partial(_) | Self::Panic(_))
    }
}

impl std::fmt::Display for TagEditError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::FieldPathUnresolved => f.write_str("field path no longer resolves"),
            Self::BlockPathUnresolved => f.write_str("block path no longer resolves"),
            Self::NotABlock => f.write_str("field is not a block"),
            Self::NotABlockOrArray => f.write_str("field is not a block or array"),
            Self::BlockNotFound { path } => write!(f, "{path} block not found"),
            Self::NotABlockAt { path } => write!(f, "{path} is not a block"),
            Self::FieldNotFound { path } => write!(f, "field not found: {path}"),
            Self::ElementOutOfRange { path, index } => write!(f, "{path}[{index}] is out of range"),
            Self::IndexOutOfRange { index, len } => {
                write!(f, "index {index} is out of range for block of length {len}")
            }
            Self::DeleteOutOfRange { path } => write!(f, "a delete in {path} is out of range"),
            Self::GrowIndexPastLength { index, len } => {
                write!(f, "index {index} is past the grown length {len}")
            }
            Self::ExceedsMaximum { path, max_count } => {
                write!(f, "Edit would exceed the maximum of {max_count} entries in {path}")
            }
            Self::ReorderIncomplete => f.write_str("Reorder must include every block entry exactly once"),
            Self::ReorderInvalid => f.write_str("Reorder contains a duplicate or invalid entry index"),
            Self::ArrayFixedSize => {
                f.write_str("arrays are fixed-size — only replacing an element in place is supported")
            }
            Self::NoCopiedElement => f.write_str("clipboard has no element"),
            Self::FieldDataAbsent => f.write_str("field data is absent in this tag version"),
            Self::NotAnEnum { path } => write!(f, "{path} is not an enum"),
            Self::NoSuchOption { path, option } => write!(f, "{path} has no option {option:?}"),
            Self::NotDataField { path, type_name } => write!(f, "{path} is a {type_name} field, not data"),
            Self::InvalidFunctionData => f.write_str("invalid mapping_function data"),
            Self::FunctionByteBlockNotFound { path } => write!(f, "function byte block not found: {path}"),
            Self::FunctionByteElementMissing => f.write_str("failed to create function byte element"),
            Self::FunctionByteElementWithoutValue => f.write_str("function byte element missing Value field"),
            // The engine's errors read as their variants, as editors have
            // always shown them.
            Self::Set(error) => write!(f, "{error:?}"),
            Self::SetAt { path, error } => write!(f, "{path}: {error:?}"),
            Self::Index(error) => write!(f, "{error:?}"),
            Self::Paste(error) => write!(f, "{error:?}"),
            Self::Input(message) | Self::References(message) => f.write_str(message),
            Self::Panic(Some(message)) => write!(f, "internal edit panic: {message}"),
            Self::Panic(None) => f.write_str("internal edit panic"),
            Self::Partial(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for TagEditError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Set(error) | Self::SetAt { error, .. } => Some(error),
            Self::Index(error) => Some(error),
            Self::Partial(error) => Some(error.as_ref()),
            _ => None,
        }
    }
}

impl From<TagSetError> for TagEditError {
    fn from(error: TagSetError) -> Self {
        Self::Set(error)
    }
}

impl From<TagIndexError> for TagEditError {
    fn from(error: TagIndexError) -> Self {
        Self::Index(error)
    }
}

impl From<TagPasteError> for TagEditError {
    fn from(error: TagPasteError) -> Self {
        Self::Paste(error)
    }
}

/// Text typed for a field, parsed into the value it stores. The front end owns
/// the parse (the unit an angle is typed in, the game whose group names a tag
/// reference spells), so an edit that carries text takes one. Its error is the
/// message shown for the field, kept as [`TagEditError::Input`].
pub trait FieldInputParser {
    fn parse_field_input(&self, field: &TagField<'_>, input: &str) -> Result<TagFieldData, String>;
}

impl<F> FieldInputParser for F
where
    F: Fn(&TagField<'_>, &str) -> Result<TagFieldData, String>,
{
    fn parse_field_input(&self, field: &TagField<'_>, input: &str) -> Result<TagFieldData, String> {
        self(field, input)
    }
}

/// Run one edit, turning an engine panic into an error. Engine setters have
/// panicked on real tags before, and without this one would take down an
/// editor's UI thread rather than fail the edit.
pub fn catch_edit_unwind<T>(f: impl FnOnce() -> Result<T, TagEditError>) -> Result<T, TagEditError> {
    caught_edit_panic(f)?
}

/// Run `f`, returning its value, or the panic as [`TagEditError::Panic`]. For
/// a caller that must tell a panic (which may have left the tag half-changed)
/// from an ordinary failure.
pub fn caught_edit_panic<T>(f: impl FnOnce() -> T) -> Result<T, TagEditError> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).map_err(|panic| panic_error(&*panic))
}

fn panic_error(panic: &(dyn std::any::Any + Send)) -> TagEditError {
    if let Some(message) = panic.downcast_ref::<String>() {
        TagEditError::Panic(Some(message.clone()))
    } else if let Some(message) = panic.downcast_ref::<&'static str>() {
        TagEditError::Panic(Some((*message).to_owned()))
    } else {
        TagEditError::Panic(None)
    }
}

/// Set the field at `path` from the text `input`, parsed by `parser` for the
/// field. A sub-chunk-backed field whose data this tag version lacks is
/// refused rather than given a sub-chunk.
pub fn set_field_from_input(
    tag: &mut TagFile,
    path: &str,
    input: &str,
    parser: &dyn FieldInputParser,
) -> Result<(), TagEditError> {
    let mut root = tag.root_mut();
    let mut field = root.field_path_mut(path).ok_or(TagEditError::FieldPathUnresolved)?;
    let field_ref = field.as_ref();
    if is_subchunk_backed_field(field_ref.field_type()) && field_ref.value().is_none() {
        return Err(TagEditError::FieldDataAbsent);
    }
    let value = parser.parse_field_input(&field_ref, input).map_err(TagEditError::Input)?;
    field.set(value).map_err(TagEditError::Set)
}

/// Set the enum field at `path` to `variant`: the option of the tag's own
/// list whose name is `variant`'s, matched as [`SchemaEnum::from_schema_name`]
/// matches (markup and the enum's aliases, such as a render method's
/// `value` for `real`). Never by index: the same option sits at different
/// indices in different enums and schema revisions. An option the list
/// lacks is an error. The option's index is written through `parser`, as
/// typing it would write it.
pub fn set_enum_field<T: SchemaEnum + PartialEq>(
    tag: &mut TagFile,
    path: &str,
    variant: T,
    parser: &dyn FieldInputParser,
) -> Result<(), TagEditError> {
    let mut root = tag.root_mut();
    let mut field = root.field_path_mut(path).ok_or(TagEditError::FieldPathUnresolved)?;
    let field_ref = field.as_ref();
    let Some(TagOptions::Enum { names, .. }) = field_ref.options() else {
        return Err(TagEditError::NotAnEnum { path: path.to_owned() });
    };
    let index = names
        .iter()
        .position(|name| T::from_schema_name(name) == Some(variant))
        .ok_or_else(|| TagEditError::NoSuchOption { path: path.to_owned(), option: variant.schema_name() })?;
    let value = parser.parse_field_input(&field_ref, &index.to_string()).map_err(TagEditError::Input)?;
    field.set(value).map_err(TagEditError::Set)
}

/// Set the `data` field at `path` to `bytes`: the edit typing their hex
/// would make, without the hex. A blob the tag version has no data for is
/// refused, as [`set_field_from_input`] refuses it.
pub fn set_data_field(tag: &mut TagFile, path: &str, bytes: &[u8]) -> Result<(), TagEditError> {
    let mut root = tag.root_mut();
    let mut field = root.field_path_mut(path).ok_or(TagEditError::FieldPathUnresolved)?;
    let field_ref = field.as_ref();
    if field_ref.field_type() != TagFieldType::Data {
        return Err(TagEditError::NotDataField {
            path: path.to_owned(),
            type_name: field_ref.type_name().to_owned(),
        });
    }
    if field_ref.value().is_none() {
        return Err(TagEditError::FieldDataAbsent);
    }
    field.set(TagFieldData::Data(bytes.to_vec())).map_err(TagEditError::Set)
}

/// Set the field at `path` to `value`, already parsed for it.
pub fn set_field_value(tag: &mut TagFile, path: &str, value: TagFieldData) -> Result<(), TagEditError> {
    let mut root = tag.root_mut();
    let mut field = root.field_path_mut(path).ok_or(TagEditError::FieldPathUnresolved)?;
    field.set(value).map_err(TagEditError::Set)
}

/// Field types whose value lives in a sub-chunk a tag version can lack.
fn is_subchunk_backed_field(field_type: TagFieldType) -> bool {
    matches!(
        field_type,
        TagFieldType::StringId
            | TagFieldType::OldStringId
            | TagFieldType::TagReference
            | TagFieldType::Data
            | TagFieldType::ApiInterop
    )
}

/// Append a zero-filled element to the block at `path` (faux
/// `tag_block_add_element`), returning its index.
pub fn add_block_element(tag: &mut TagFile, path: &str) -> Result<usize, TagEditError> {
    let mut root = tag.root_mut();
    let mut field = root
        .field_path_mut(path)
        .ok_or_else(|| TagEditError::BlockNotFound { path: path.to_owned() })?;
    let mut block = field
        .as_block_mut()
        .ok_or_else(|| TagEditError::NotABlockAt { path: path.to_owned() })?;
    Ok(block.add_element())
}

/// Add an element to the block at `path` and fill it with `fill`. If filling
/// fails, the element is deleted again, so a failed op leaves the tag as it
/// found it.
///
/// Ops that add an element and then write its fields used to stop at the
/// first failed write and leave the half-built element behind. Their callers
/// only mark the document dirty on success, so that element was an unsaved
/// change nothing knew about.
pub fn with_new_element<T>(
    tag: &mut TagFile,
    path: &str,
    fill: impl FnOnce(&mut TagFile, usize) -> Result<T, TagEditError>,
) -> Result<T, TagEditError> {
    let index = add_block_element(tag, path)?;
    fill(tag, index).inspect_err(|_| delete_block_element(tag, path, index))
}

/// Undo an element added by an edit (faux `tag_block_delete_element`). Best
/// effort: it runs on a path that is already reporting an error.
pub fn delete_block_element(tag: &mut TagFile, path: &str, index: usize) {
    let mut root = tag.root_mut();
    if let Some(mut field) = root.field_path_mut(path)
        && let Some(mut block) = field.as_block_mut()
    {
        let _ = block.delete_element(index);
    }
}

/// An element found by name, or created because it was missing. A caller that
/// fails later removes it only if it made it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ensured {
    pub index: usize,
    pub created: bool,
}

/// Delete every element of the block at `path` (faux
/// `tag_block_delete_all_elements`).
pub fn clear_block(tag: &mut TagFile, path: &str) -> Result<(), TagEditError> {
    let mut root = tag.root_mut();
    let mut field = root
        .field_path_mut(path)
        .ok_or_else(|| TagEditError::BlockNotFound { path: path.to_owned() })?;
    let mut block = field
        .as_block_mut()
        .ok_or_else(|| TagEditError::NotABlockAt { path: path.to_owned() })?;
    block.clear();
    Ok(())
}

/// Whether the block at `path` has an element `index`.
pub fn ensure_block_element_exists(tag: &TagFile, path: &str, index: usize) -> Result<(), TagEditError> {
    let block = tag
        .root()
        .field_path(path)
        .and_then(|field| field.as_block())
        .ok_or_else(|| TagEditError::BlockNotFound { path: path.to_owned() })?;
    if index < block.len() {
        Ok(())
    } else {
        Err(TagEditError::ElementOutOfRange { path: path.to_owned(), index })
    }
}

/// The first element of the block at `block_path` whose string-id field
/// `name_field` holds `name` (faux `tag_block_find_element_with_name`,
/// `tag_group_editing.h:95`).
pub fn find_element_with_name(tag: &TagFile, block_path: &str, name_field: &str, name: &str) -> Option<usize> {
    let block = tag.root().field_path(block_path).and_then(|field| field.as_block())?;
    block
        .iter()
        .enumerate()
        .find_map(|(index, element)| (element.read_string_id(name_field).as_deref() == Some(name)).then_some(index))
}

/// The signed index held by any block-index value variant.
pub fn block_index_value(value: &TagFieldData) -> Option<i64> {
    match value {
        TagFieldData::CharBlockIndex(v) | TagFieldData::CustomCharBlockIndex(v) => Some(*v as i64),
        TagFieldData::ShortBlockIndex(v) | TagFieldData::CustomShortBlockIndex(v) => Some(*v as i64),
        TagFieldData::LongBlockIndex(v) | TagFieldData::CustomLongBlockIndex(v) => Some(*v as i64),
        _ => None,
    }
}

/// The parser the engine's own editing tests type through: the shared text
/// parser ([`crate::text::parse_value`]) with no group names.
#[cfg(any(test, feature = "test-kits"))]
pub fn test_parser(field: &TagField<'_>, input: &str) -> Result<TagFieldData, String> {
    crate::text::parse_value(&crate::text::TagNameIndex::default(), field, input).map_err(|error| error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A panic inside an edit becomes an error naming it, distinct from the
    /// edit's own result, so the op loops can fail the edit instead of the UI
    /// thread.
    #[test]
    fn a_panicking_edit_is_caught_as_an_internal_edit_panic() {
        let caught = caught_edit_panic(|| -> Result<(), TagEditError> { panic!("engine setter broke") });
        assert_eq!(caught.unwrap_err().to_string(), "internal edit panic: engine setter broke");
        let refused = caught_edit_panic(|| Err::<(), _>(TagEditError::NoCopiedElement));
        assert!(matches!(refused, Ok(Err(TagEditError::NoCopiedElement))));
        let caught = catch_edit_unwind(|| -> Result<(), TagEditError> { panic!("again") });
        assert_eq!(caught.unwrap_err().to_string(), "internal edit panic: again");
    }

    #[test]
    fn block_index_value_reads_all_variants() {
        use crate::TagFieldData::*;
        assert_eq!(block_index_value(&CharBlockIndex(-1)), Some(-1));
        assert_eq!(block_index_value(&ShortBlockIndex(5)), Some(5));
        assert_eq!(block_index_value(&LongBlockIndex(42)), Some(42));
        assert_eq!(block_index_value(&CustomShortBlockIndex(3)), Some(3));
        // Non-block-index values don't read as a block index.
        assert_eq!(block_index_value(&LongInteger(7)), None);
    }
}
