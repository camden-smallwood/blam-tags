//! Field-level types.
//!
//! [`TagFieldType`] is the resolved, dispatch-ready enum form of a tag
//! field's type-name string — computed once per field during layout read
//! and then used in every hot read/write path to avoid re-comparing
//! strings.
//!
//! [`TagFieldData`] is the typed, per-field value representation
//! produced by `deserialize_field` and consumed by `serialize_field`.
//! It sits on top of the raw-data + sub-chunks roundtrip path in
//! [`crate::tag_files::tag_data`] — sub-chunk payloads come in already
//! stripped of their outer chunk header, so the parse functions here
//! operate on payload bytes rather than readers.
//!
//! `read_number`, `read_text` and `read_reference` are the short way for a
//! field that holds one number, a text or a reference: its value without a
//! [`TagFieldData`], the text borrowed from the tag. `FieldNumber` also says
//! what a number is for a reader that asks for another type.

use crate::tag_files::tag_data::TagSubChunkContent;
use crate::io::Endian;
use crate::io::slice;
use crate::tag_files::tag_group_layout::{TagFieldLayout, TagLayout};
use crate::tag_files::tag_payload::TagPayload;
use crate::math;

/// Resolved type of a layout field.
///
/// Computed once per [`crate::tag_files::tag_group_layout::TagFieldLayout`] during
/// [`crate::tag_files::tag_group_layout::TagLayout::read`] by [`TagFieldType::from_name`], so
/// the hot read/write paths can dispatch on an enum instead of comparing
/// type-name strings on every field.
///
/// Variant names mirror the Halo type-name strings (e.g. `"real point 3d"
/// → RealPoint3d`). `Unknown` is the fallback for any unrecognized name
/// and also the initial value before resolution.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum TagFieldType {
    Unknown,
    String,
    LongString,
    StringId,
    OldStringId,
    CharInteger,
    ShortInteger,
    LongInteger,
    Int64Integer,
    ByteInteger,
    WordInteger,
    DwordInteger,
    QwordInteger,
    Angle,
    Tag,
    CharEnum,
    ShortEnum,
    LongEnum,
    LongFlags,
    WordFlags,
    ByteFlags,
    Point2d,
    Rectangle2d,
    RgbColor,
    ArgbColor,
    Real,
    RealSlider,
    RealFraction,
    RealPoint2d,
    RealPoint3d,
    RealVector2d,
    RealVector3d,
    RealQuaternion,
    RealEulerAngles2d,
    RealEulerAngles3d,
    RealPlane2d,
    RealPlane3d,
    RealRgbColor,
    RealArgbColor,
    RealHsvColor,
    RealAhsvColor,
    ShortIntegerBounds,
    AngleBounds,
    RealBounds,
    FractionBounds,
    TagReference,
    Block,
    LongBlockFlags,
    WordBlockFlags,
    ByteBlockFlags,
    CharBlockIndex,
    CustomCharBlockIndex,
    ShortBlockIndex,
    CustomShortBlockIndex,
    LongBlockIndex,
    CustomLongBlockIndex,
    Data,
    VertexBuffer,
    /// Classic (Halo CE / H2) 4-byte cache pointer — opaque, raw-only.
    Pointer,
    /// Classic 3x3 float matrix (36 bytes) — raw-only for now.
    RealMatrix3x3,
    Pad,
    UselessPad,
    Skip,
    Explanation,
    Custom,
    Struct,
    Array,
    PageableResource,
    ApiInterop,
    Terminator,
    NonCacheRuntimeValue,
}

/// Which schema registry a field's `definition` names: the table a JSON
/// definition's name is looked up in, and the one a layout field's
/// `definition` index points into.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum RegistryKind {
    Struct,
    Block,
    Array,
    EnumFlags,
    Data,
    Resource,
    Interop,
}

impl RegistryKind {
    /// The registry's name in error text.
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Struct => "struct",
            Self::Block => "block",
            Self::Array => "array",
            Self::EnumFlags => "enum_or_flags",
            Self::Data => "data",
            Self::Resource => "resource",
            Self::Interop => "interop",
        }
    }
}

/// One field type's facts. Every per-type table reads [`FIELD_TYPES`].
struct FieldTypeRow {
    ty: TagFieldType,
    /// The definitions JSON `"type"` string (snake case, as the dumper writes
    /// it). Empty for [`TagFieldType::Unknown`], which no JSON names.
    json: &'static str,
    /// The name a layout's `string_data` stores.
    canonical: &'static str,
    /// The size a `tgft` registry entry declares for the type.
    size: u32,
    /// The `tgft` entry's `needs_sub_chunk`.
    needs_sub_chunk: bool,
    /// Whether the value codec reads `size` bytes from the element itself
    /// (see [`TagFieldType::inline_width`]).
    inline: bool,
    registry: Option<RegistryKind>,
}

const fn row(
    ty: TagFieldType,
    json: &'static str,
    canonical: &'static str,
    size: u32,
    needs_sub_chunk: bool,
    inline: bool,
    registry: Option<RegistryKind>,
) -> FieldTypeRow {
    FieldTypeRow { ty, json, canonical, size, needs_sub_chunk, inline, registry }
}

/// Every field type, in [`TagFieldType`]'s declaration order, so a type's row
/// is `FIELD_TYPES[ty as usize]` (checked at compile time below).
///
/// Columns: type, JSON name, canonical name, `tgft` size, `needs_sub_chunk`,
/// inline codec width, registry. The sizes and `needs_sub_chunk` values match
/// what the engine packs into each blay's `tgft` registry.
const FIELD_TYPES: &[FieldTypeRow] = {
    use RegistryKind as R;
    use TagFieldType as T;
    const INLINE: bool = true;
    const LAYOUT: bool = false;
    &[
        row(T::Unknown,                "",                          "unknown",                   0,    false,  LAYOUT,  None),
        row(T::String,                 "string",                    "string",                    32,   false,  INLINE,  None),
        row(T::LongString,             "long_string",               "long string",               256,  false,  INLINE,  None),
        row(T::StringId,               "string_id",                 "string id",                 4,    true,   LAYOUT,  None),
        row(T::OldStringId,            "old_string_id",             "old string id",             4,    true,   LAYOUT,  None),
        row(T::CharInteger,            "char_integer",              "char integer",              1,    false,  INLINE,  None),
        row(T::ShortInteger,           "short_integer",             "short integer",             2,    false,  INLINE,  None),
        row(T::LongInteger,            "long_integer",              "long integer",              4,    false,  INLINE,  None),
        row(T::Int64Integer,           "int64_integer",             "int64 integer",             8,    false,  INLINE,  None),
        row(T::ByteInteger,            "byte_integer",              "byte integer",              1,    false,  INLINE,  None),
        row(T::WordInteger,            "word_integer",              "word integer",              2,    false,  INLINE,  None),
        row(T::DwordInteger,           "dword_integer",             "dword integer",             4,    false,  INLINE,  None),
        row(T::QwordInteger,           "qword_integer",             "qword integer",             8,    false,  INLINE,  None),
        row(T::Angle,                  "angle",                     "angle",                     4,    false,  INLINE,  None),
        row(T::Tag,                    "tag",                       "tag",                       4,    false,  INLINE,  None),
        row(T::CharEnum,               "char_enum",                 "char enum",                 1,    false,  INLINE,  Some(R::EnumFlags)),
        row(T::ShortEnum,              "short_enum",                "short enum",                2,    false,  INLINE,  Some(R::EnumFlags)),
        row(T::LongEnum,               "long_enum",                 "long enum",                 4,    false,  INLINE,  Some(R::EnumFlags)),
        row(T::LongFlags,              "long_flags",                "long flags",                4,    false,  INLINE,  Some(R::EnumFlags)),
        row(T::WordFlags,              "word_flags",                "word flags",                2,    false,  INLINE,  Some(R::EnumFlags)),
        row(T::ByteFlags,              "byte_flags",                "byte flags",                1,    false,  INLINE,  Some(R::EnumFlags)),
        row(T::Point2d,                "point_2d",                  "point 2d",                  4,    false,  INLINE,  None),
        row(T::Rectangle2d,            "rectangle_2d",              "rectangle 2d",              8,    false,  INLINE,  None),
        row(T::RgbColor,               "rgb_color",                 "rgb color",                 4,    false,  INLINE,  None),
        row(T::ArgbColor,              "argb_color",                "argb color",                4,    false,  INLINE,  None),
        row(T::Real,                   "real",                      "real",                      4,    false,  INLINE,  None),
        row(T::RealSlider,             "real_slider",               "real slider",               4,    false,  INLINE,  None),
        row(T::RealFraction,           "real_fraction",             "real fraction",             4,    false,  INLINE,  None),
        row(T::RealPoint2d,            "real_point_2d",             "real point 2d",             8,    false,  INLINE,  None),
        row(T::RealPoint3d,            "real_point_3d",             "real point 3d",             12,   false,  INLINE,  None),
        row(T::RealVector2d,           "real_vector_2d",            "real vector 2d",            8,    false,  INLINE,  None),
        row(T::RealVector3d,           "real_vector_3d",            "real vector 3d",            12,   false,  INLINE,  None),
        row(T::RealQuaternion,         "real_quaternion",           "real quaternion",           16,   false,  INLINE,  None),
        row(T::RealEulerAngles2d,      "real_euler_angles_2d",      "real euler angles 2d",      8,    false,  INLINE,  None),
        row(T::RealEulerAngles3d,      "real_euler_angles_3d",      "real euler angles 3d",      12,   false,  INLINE,  None),
        row(T::RealPlane2d,            "real_plane_2d",             "real plane 2d",             12,   false,  INLINE,  None),
        row(T::RealPlane3d,            "real_plane_3d",             "real plane 3d",             16,   false,  INLINE,  None),
        row(T::RealRgbColor,           "real_rgb_color",            "real rgb color",            12,   false,  INLINE,  None),
        row(T::RealArgbColor,          "real_argb_color",           "real argb color",           16,   false,  INLINE,  None),
        row(T::RealHsvColor,           "real_hsv_color",            "real hsv color",            12,   false,  INLINE,  None),
        row(T::RealAhsvColor,          "real_ahsv_color",           "real ahsv color",           16,   false,  INLINE,  None),
        row(T::ShortIntegerBounds,     "short_bounds",              "short integer bounds",      4,    false,  INLINE,  None),
        row(T::AngleBounds,            "angle_bounds",              "angle bounds",              8,    false,  INLINE,  None),
        row(T::RealBounds,             "real_bounds",               "real bounds",               8,    false,  INLINE,  None),
        row(T::FractionBounds,         "fraction_bounds",           "fraction bounds",           8,    false,  INLINE,  None),
        row(T::TagReference,           "tag_reference",             "tag reference",             16,   true,   LAYOUT,  None),
        row(T::Block,                  "block",                     "block",                     12,   true,   LAYOUT,  Some(R::Block)),
        row(T::LongBlockFlags,         "long_block_flags",          "long block flags",          4,    false,  INLINE,  Some(R::Block)),
        row(T::WordBlockFlags,         "word_block_flags",          "word block flags",          2,    false,  INLINE,  Some(R::Block)),
        row(T::ByteBlockFlags,         "byte_block_flags",          "byte block flags",          1,    false,  INLINE,  Some(R::Block)),
        row(T::CharBlockIndex,         "char_block_index",          "char block index",          1,    false,  INLINE,  Some(R::Block)),
        row(T::CustomCharBlockIndex,   "custom_char_block_index",   "custom char block index",   1,    false,  INLINE,  None),
        row(T::ShortBlockIndex,        "short_block_index",         "short block index",         2,    false,  INLINE,  Some(R::Block)),
        row(T::CustomShortBlockIndex,  "custom_short_block_index",  "custom short block index",  2,    false,  INLINE,  None),
        row(T::LongBlockIndex,         "long_block_index",          "long block index",          4,    false,  INLINE,  Some(R::Block)),
        row(T::CustomLongBlockIndex,   "custom_long_block_index",   "custom long block index",   4,    false,  INLINE,  None),
        row(T::Data,                   "data",                      "data",                      20,   true,   LAYOUT,  Some(R::Data)),
        row(T::VertexBuffer,           "vertex_buffer",             "vertex buffer",             32,   false,  LAYOUT,  None),
        row(T::Pointer,                "pointer",                   "pointer",                   4,    false,  LAYOUT,  None),
        row(T::RealMatrix3x3,          "real_matrix_3x3",           "real matrix 3x3",           36,   false,  LAYOUT,  None),
        row(T::Pad,                    "pad",                       "pad",                       0,    false,  LAYOUT,  None),
        row(T::UselessPad,             "useless_pad",               "useless pad",               0,    false,  LAYOUT,  None),
        row(T::Skip,                   "skip",                      "skip",                      0,    false,  LAYOUT,  None),
        row(T::Explanation,            "explanation",               "explanation",               0,    false,  LAYOUT,  None),
        row(T::Custom,                 "custom",                    "custom",                    0,    false,  LAYOUT,  None),
        row(T::Struct,                 "struct",                    "struct",                    0,    true,   LAYOUT,  Some(R::Struct)),
        row(T::Array,                  "array",                     "array",                     0,    false,  LAYOUT,  Some(R::Array)),
        row(T::PageableResource,       "tag_resource",              "pageable resource",         8,    true,   LAYOUT,  Some(R::Resource)),
        row(T::ApiInterop,             "tag_interop",               "api interop",               12,   true,   LAYOUT,  Some(R::Interop)),
        row(T::Terminator,             "terminator",                "terminator X",              0,    false,  LAYOUT,  None),
        row(T::NonCacheRuntimeValue,   "non_cache_runtime_value",   "non-cache runtime value",   4,    false,  LAYOUT,  None),
    ]
};

const _: () = {
    assert!(FIELD_TYPES.len() == TagFieldType::NonCacheRuntimeValue as usize + 1);
    let mut i = 0;
    while i < FIELD_TYPES.len() {
        assert!(FIELD_TYPES[i].ty as usize == i, "FIELD_TYPES is out of declaration order");
        i += 1;
    }
};

impl TagFieldType {
    /// A string id field, current or old-style.
    pub fn is_string_id(self) -> bool {
        matches!(self, TagFieldType::StringId | TagFieldType::OldStringId)
    }

    fn row(self) -> &'static FieldTypeRow {
        &FIELD_TYPES[self as usize]
    }

    /// How many bytes the value codec reads or writes in the element itself,
    /// for a type whose width is the type's own rather than the layout's.
    ///
    /// `None` for containers, sub-chunk leaves, raw-only and custom types,
    /// whose width comes from the layout (or does not touch the element).
    /// A tag's `field_types` table declares every type's size, and nothing
    /// checks that a known type's declared size matches this width, so the
    /// codec bounds itself by the larger of the two rather than trusting the
    /// file's number.
    pub fn inline_width(self) -> Option<usize> {
        let row = self.row();
        row.inline.then_some(row.size as usize)
    }

    /// `true` for the types that carry no user-visible value: pad,
    /// useless pad, skip, explanation and unknown.
    /// [`TagStruct::fields`](crate::TagStruct::fields) and its mutable
    /// mirrors skip these;
    /// a terminator ends the walk before this is asked.
    pub fn is_hidden(self) -> bool {
        matches!(
            self,
            Self::Pad | Self::UselessPad | Self::Skip | Self::Explanation | Self::Unknown,
        )
    }

    /// Parse a field-type name string (as stored in the layout's
    /// `string_data`) into the dispatch enum. Unknown names are
    /// tolerated and returned as [`TagFieldType::Unknown`] — this is
    /// how we detect new or unhandled type names without panicking.
    pub fn from_name(name: &str) -> Self {
        FIELD_TYPES[1..].iter().find(|row| row.canonical == name).map_or(Self::Unknown, |row| row.ty)
    }

    /// The field-type name as the layout's `string_data` stores it — the
    /// inverse of [`Self::from_name`]. [`TagFieldType::Unknown`] reads as
    /// `"unknown"`.
    pub fn name(self) -> &'static str {
        self.row().canonical
    }

    /// The type a definitions JSON `"type"` string names, or `None` for a name
    /// the schema loader does not know.
    pub(crate) fn from_json_name(json: &str) -> Option<Self> {
        FIELD_TYPES[1..].iter().find(|row| row.json == json).map(|row| row.ty)
    }

    /// The size a built layout's `tgft` entry declares for this type.
    pub(crate) fn default_size(self) -> u32 {
        self.row().size
    }

    /// Whether a built layout's `tgft` entry marks this type as emitting a
    /// sub-chunk.
    pub(crate) fn needs_sub_chunk(self) -> bool {
        self.row().needs_sub_chunk
    }

    /// The registry this type's `definition` names, or `None` for a type whose
    /// definition is not a registry reference. The custom block indices are
    /// `None`: their definition is a search name, not a block.
    pub(crate) fn registry_kind(self) -> Option<RegistryKind> {
        self.row().registry
    }

    /// A block index, custom or not.
    pub(crate) fn is_block_index(self) -> bool {
        matches!(self, Self::CharBlockIndex | Self::ShortBlockIndex | Self::LongBlockIndex)
            || self.is_custom_block_index()
    }

    /// A custom block index, whose definition is a search name rather than a
    /// block.
    pub(crate) fn is_custom_block_index(self) -> bool {
        matches!(
            self,
            Self::CustomCharBlockIndex | Self::CustomShortBlockIndex | Self::CustomLongBlockIndex
        )
    }

    /// A block-flags field.
    pub(crate) fn is_block_flags(self) -> bool {
        matches!(self, Self::ByteBlockFlags | Self::WordBlockFlags | Self::LongBlockFlags)
    }

    /// A field whose value is in a sub-chunk of its struct rather than in the
    /// element's own bytes. (A legacy classic `old string id` is the one
    /// exception of its type: it is inline and has no sub-chunk.)
    pub(crate) fn value_in_sub_chunk(self) -> bool {
        matches!(
            self,
            Self::StringId | Self::OldStringId | Self::TagReference | Self::Data | Self::ApiInterop
        )
    }

    /// A field a path segment can descend into: its value holds structs.
    pub(crate) fn is_container(self) -> bool {
        matches!(self, Self::Struct | Self::Block | Self::Array | Self::PageableResource)
    }
}

//================================================================================
// Sub-chunk payload wrappers.
//
// These types own the *parsed* form of a sub-chunk payload — the outer
// chunk header (signature + version + size) is consumed by the data
// layer and never reaches this module. `from_bytes` takes the chunk's
// content bytes; `to_bytes` rebuilds them for serialization.
//================================================================================

/// Parsed form of a `tgrf` tag-reference chunk payload.
///
/// A null reference (payload shorter than the 4-byte group tag) is
/// represented as `None`; a resolved reference is `Some((group_tag,
/// path))`, where `path` is the UTF-8 tag path relative to the tag
/// root. On disk the payload is the group (in the file's byte order), the
/// path, and a NUL; the NUL is stripped from the path held here.
#[derive(Debug, Clone, PartialEq)]
pub struct TagReferenceData {
    pub group_tag_and_name: Option<(u32, String)>,
}

impl TagReferenceData {
    /// Parse a `tgrf` payload (header already consumed). The 4-byte
    /// group tag prefix is read in the file's wire endian; the rest
    /// is the UTF-8 path. Bad UTF-8 in the path is decoded lossily
    /// (U+FFFD replacement) — preserves well-formed-input roundtrip
    /// while making the parser safe to feed corrupt bytes.
    pub fn from_bytes(payload: &[u8], endian: Endian) -> Self {
        let (Ok(group_tag), Some(path)) = (slice::u32_at(payload, 0, endian), payload.get(4..)) else {
            return Self { group_tag_and_name: None };
        };
        // The on-disk path is NUL-terminated; strip the terminator so the
        // stored name is the clean path (re-added by `to_bytes`). Keeps
        // displays/diffs free of an embedded `\0` while staying byte-exact.
        let name = String::from_utf8_lossy(path)
            .trim_end_matches('\0')
            .to_owned();
        Self { group_tag_and_name: Some((group_tag, name)) }
    }

    /// Serialize back to a `tgrf` payload (caller writes the header). The
    /// group FOURCC is emitted in the file's wire `endian`, mirroring
    /// [`Self::from_bytes`], so a re-serialized reference round-trips instead
    /// of reversing the tag class. Halo CE tags are big-endian and store the
    /// reference group forward on disk (`mod2`); a hardcoded little-endian
    /// write turned it into `2dom` the moment a reference was edited, which
    /// corrupted the on-disk tag and made reverse-dependency lookups miss. The
    /// path is re-emitted NUL-terminated (the terminator stripped by
    /// [`Self::from_bytes`]).
    pub fn to_bytes(&self, endian: Endian) -> Vec<u8> {
        match &self.group_tag_and_name {
            None => Vec::new(),
            Some((group_tag, name)) => {
                let mut bytes = Vec::with_capacity(5 + name.len());
                let group = match endian {
                    Endian::Le => group_tag.to_le_bytes(),
                    Endian::Be => group_tag.to_be_bytes(),
                };
                bytes.extend_from_slice(&group);
                bytes.extend_from_slice(name.as_bytes());
                bytes.push(0);
                bytes
            }
        }
    }
}

/// Parsed form of a `ti][` api-interop chunk payload.
///
/// The 12-byte shape matches BCS's `s_tag_interop { descriptor,
/// address, definition_address }`. `address` is the runtime pointer
/// slot — BCS's writer zeroes it to `UINT_MAX` on save, so the
/// canonical on-disk reset pattern is `{ 0, 0xFFFFFFFF, 0 }`.
///
/// `raw` preserves the payload verbatim so non-12-byte variants
/// (if any exist in other games) still roundtrip byte-exactly; the
/// three named fields are convenience accessors over the common case.
/// `endian` is the wire endian the payload was read in — needed to
/// decode the `u32` accessors for X360 / BE tags.
#[derive(Debug, Clone, PartialEq)]
pub struct ApiInteropData {
    pub raw: Vec<u8>,
    pub endian: Endian,
}

impl ApiInteropData {
    /// Parse a `ti][` payload (header already consumed). `endian` is
    /// the file's wire endian; the raw bytes are preserved verbatim.
    pub fn from_bytes(payload: &[u8], endian: Endian) -> Self {
        Self { raw: payload.to_vec(), endian }
    }

    /// Serialize back to a `ti][` payload (caller writes the header).
    pub fn to_bytes(&self) -> Vec<u8> {
        self.raw.clone()
    }

    /// Reset pattern BCS writes on save: `{ descriptor=0,
    /// address=UINT_MAX, definition_address=0 }`. 12 bytes, LE.
    pub fn reset() -> Self {
        Self { raw: Self::reset_bytes(Endian::Le), endian: Endian::Le }
    }

    /// The bytes of [`Self::reset`] in `endian`: the one pattern every new
    /// interop value starts from, whether a converter resets it or a new tag,
    /// element or resource payload is built with it.
    pub fn reset_bytes(endian: Endian) -> Vec<u8> {
        let mut raw = Vec::with_capacity(12);
        for word in [0u32, u32::MAX, 0] {
            raw.extend_from_slice(&match endian {
                Endian::Le => word.to_le_bytes(),
                Endian::Be => word.to_be_bytes(),
            });
        }
        raw
    }

    /// `descriptor` field (u32 at offset 0), if the payload has the
    /// canonical 12-byte shape.
    pub fn descriptor(&self) -> Option<u32> {
        self.u32_at(0)
    }

    /// `address` field (u32 at offset 4), if the payload has the
    /// canonical 12-byte shape.
    pub fn address(&self) -> Option<u32> {
        self.u32_at(4)
    }

    /// `definition_address` field (u32 at offset 8), if the payload
    /// has the canonical 12-byte shape.
    pub fn definition_address(&self) -> Option<u32> {
        self.u32_at(8)
    }

    fn u32_at(&self, off: usize) -> Option<u32> {
        if self.raw.len() < 12 {
            return None;
        }
        slice::u32_at(&self.raw, off, self.endian).ok()
    }
}

/// Parsed form of a `tgsi` string-id chunk payload. Used for both
/// [`TagFieldType::StringId`] and [`TagFieldType::OldStringId`].
/// Empty content represents `string_id::NONE`.
#[derive(Debug, Clone, PartialEq)]
pub struct StringIdData {
    pub string: String,
}

impl StringIdData {
    /// Parse a `tgsi` payload (header already consumed).
    pub fn from_bytes(payload: &[u8]) -> Self {
        Self { string: String::from_utf8_lossy(payload).to_string() }
    }

    /// Serialize back to a `tgsi` payload (caller writes the header).
    pub fn to_bytes(&self) -> Vec<u8> {
        self.string.as_bytes().to_vec()
    }
}

//================================================================================
// TagFieldData
//================================================================================

/// Parsed per-field value.
///
/// Carries only *values* — things that parse to a single Rust datum
/// displayable/editable on its own. Container field types (struct,
/// block, array, pageable_resource) are deliberately absent: they're
/// navigated via the raw-data + sub-chunks tree directly, since
/// materializing them here would duplicate subtree storage.
/// `deserialize_field` returns `None` for container / pad / skip /
/// explanation / terminator / vertex_buffer fields; an api_interop field
/// reads as [`TagFieldData::ApiInterop`].
///
/// **Enum and flags variants** carry the raw integer *and* resolved
/// name(s). Names are informational only — `serialize_field` writes
/// just the integer back to `raw_data`.
///
/// **Sub-chunk-bearing variants** (string_id, old_string_id,
/// tag_reference, data) carry their parsed payload. Sub-chunk
/// outer-header handling stays in [`crate::tag_files::tag_data`].
///
/// `PartialEq` compares reals by value, so a value holding a NaN is not
/// equal to itself; a caller asking whether an edit changes the stored bytes
/// compares those instead.
#[derive(Debug, Clone, PartialEq)]
pub enum TagFieldData {
    // Strings (fixed-size, null-padded on the wire).
    /// 32-byte null-padded UTF-8 buffer.
    String(String),
    /// 256-byte null-padded UTF-8 buffer.
    LongString(String),

    // Sub-chunk leaves.
    StringId(StringIdData),
    OldStringId(StringIdData),
    TagReference(TagReferenceData),
    Data(Vec<u8>),
    ApiInterop(ApiInteropData),

    // Integers.
    CharInteger(i8),
    ShortInteger(i16),
    LongInteger(i32),
    Int64Integer(i64),
    ByteInteger(u8),
    WordInteger(u16),
    DwordInteger(u32),
    QwordInteger(u64),
    Tag(u32),

    // Enums: raw value + resolved variant name (None if out of range
    // or no matching string_list entry).
    CharEnum { value: i8, name: Option<String> },
    ShortEnum { value: i16, name: Option<String> },
    LongEnum { value: i32, name: Option<String> },

    // Flags: raw value + names of set bits (bit index + display name).
    // Unset bits are omitted; bits past the string_list's `count` are
    // preserved in `value` but have no corresponding name entry.
    ByteFlags { value: u8, names: Vec<(u32, String)> },
    WordFlags { value: u16, names: Vec<(u32, String)> },
    LongFlags { value: u32, names: Vec<(u32, String)> },

    // Block flags: value only. TODO: resolve per-bit names against the
    // referenced block's current element count at parse time.
    ByteBlockFlags(u8),
    WordBlockFlags(u16),
    LongBlockFlags(u32),

    // Block indices.
    CharBlockIndex(i8),
    CustomCharBlockIndex(i8),
    ShortBlockIndex(i16),
    CustomShortBlockIndex(i16),
    LongBlockIndex(i32),
    CustomLongBlockIndex(i32),

    // Floats.
    Angle(f32),
    Real(f32),
    RealSlider(f32),
    RealFraction(f32),

    // Math composites.
    Point2d(math::Point2d),
    Rectangle2d(math::Rectangle2d),
    RealPoint2d(math::RealPoint2d),
    RealPoint3d(math::RealPoint3d),
    RealVector2d(math::RealVector2d),
    RealVector3d(math::RealVector3d),
    RealQuaternion(math::RealQuaternion),
    RealEulerAngles2d(math::RealEulerAngles2d),
    RealEulerAngles3d(math::RealEulerAngles3d),
    RealPlane2d(math::RealPlane2d),
    RealPlane3d(math::RealPlane3d),

    // Colors.
    RgbColor(math::RgbColor),
    ArgbColor(math::ArgbColor),
    RealRgbColor(math::RealRgbColor),
    RealArgbColor(math::RealArgbColor),
    RealHsvColor(math::RealHsvColor),
    RealAhsvColor(math::RealAhsvColor),

    // Bounds.
    ShortIntegerBounds(math::ShortBounds),
    AngleBounds(math::AngleBounds),
    RealBounds(math::RealBounds),
    FractionBounds(math::FractionBounds),

    // Opaque.
    Custom(Vec<u8>),
}

impl TagFieldData {
    /// The field type this value belongs to — the only type
    /// [`crate::TagFieldMut::set`] accepts it for.
    pub fn field_type(&self) -> TagFieldType {
        use TagFieldData as D;
        match self {
            D::String(..) => TagFieldType::String,
            D::LongString(..) => TagFieldType::LongString,
            D::StringId(..) => TagFieldType::StringId,
            D::OldStringId(..) => TagFieldType::OldStringId,
            D::TagReference(..) => TagFieldType::TagReference,
            D::Data(..) => TagFieldType::Data,
            D::ApiInterop(..) => TagFieldType::ApiInterop,
            D::CharInteger(..) => TagFieldType::CharInteger,
            D::ShortInteger(..) => TagFieldType::ShortInteger,
            D::LongInteger(..) => TagFieldType::LongInteger,
            D::Int64Integer(..) => TagFieldType::Int64Integer,
            D::ByteInteger(..) => TagFieldType::ByteInteger,
            D::WordInteger(..) => TagFieldType::WordInteger,
            D::DwordInteger(..) => TagFieldType::DwordInteger,
            D::QwordInteger(..) => TagFieldType::QwordInteger,
            D::Tag(..) => TagFieldType::Tag,
            D::CharEnum { .. } => TagFieldType::CharEnum,
            D::ShortEnum { .. } => TagFieldType::ShortEnum,
            D::LongEnum { .. } => TagFieldType::LongEnum,
            D::ByteFlags { .. } => TagFieldType::ByteFlags,
            D::WordFlags { .. } => TagFieldType::WordFlags,
            D::LongFlags { .. } => TagFieldType::LongFlags,
            D::ByteBlockFlags(..) => TagFieldType::ByteBlockFlags,
            D::WordBlockFlags(..) => TagFieldType::WordBlockFlags,
            D::LongBlockFlags(..) => TagFieldType::LongBlockFlags,
            D::CharBlockIndex(..) => TagFieldType::CharBlockIndex,
            D::CustomCharBlockIndex(..) => TagFieldType::CustomCharBlockIndex,
            D::ShortBlockIndex(..) => TagFieldType::ShortBlockIndex,
            D::CustomShortBlockIndex(..) => TagFieldType::CustomShortBlockIndex,
            D::LongBlockIndex(..) => TagFieldType::LongBlockIndex,
            D::CustomLongBlockIndex(..) => TagFieldType::CustomLongBlockIndex,
            D::Angle(..) => TagFieldType::Angle,
            D::Real(..) => TagFieldType::Real,
            D::RealSlider(..) => TagFieldType::RealSlider,
            D::RealFraction(..) => TagFieldType::RealFraction,
            D::Point2d(..) => TagFieldType::Point2d,
            D::Rectangle2d(..) => TagFieldType::Rectangle2d,
            D::RealPoint2d(..) => TagFieldType::RealPoint2d,
            D::RealPoint3d(..) => TagFieldType::RealPoint3d,
            D::RealVector2d(..) => TagFieldType::RealVector2d,
            D::RealVector3d(..) => TagFieldType::RealVector3d,
            D::RealQuaternion(..) => TagFieldType::RealQuaternion,
            D::RealEulerAngles2d(..) => TagFieldType::RealEulerAngles2d,
            D::RealEulerAngles3d(..) => TagFieldType::RealEulerAngles3d,
            D::RealPlane2d(..) => TagFieldType::RealPlane2d,
            D::RealPlane3d(..) => TagFieldType::RealPlane3d,
            D::RgbColor(..) => TagFieldType::RgbColor,
            D::ArgbColor(..) => TagFieldType::ArgbColor,
            D::RealRgbColor(..) => TagFieldType::RealRgbColor,
            D::RealArgbColor(..) => TagFieldType::RealArgbColor,
            D::RealHsvColor(..) => TagFieldType::RealHsvColor,
            D::RealAhsvColor(..) => TagFieldType::RealAhsvColor,
            D::ShortIntegerBounds(..) => TagFieldType::ShortIntegerBounds,
            D::AngleBounds(..) => TagFieldType::AngleBounds,
            D::RealBounds(..) => TagFieldType::RealBounds,
            D::FractionBounds(..) => TagFieldType::FractionBounds,
            D::Custom(..) => TagFieldType::Custom,
        }
    }

    /// Read a single bit from a flags-shaped variant (including
    /// block-flags). Returns `None` for variants that aren't flags.
    pub fn flag_bit(&self, bit: u32) -> Option<bool> {
        let raw = match self {
            TagFieldData::ByteFlags { value, .. } => *value as u64,
            TagFieldData::WordFlags { value, .. } => *value as u64,
            TagFieldData::LongFlags { value, .. } => *value as u64,
            TagFieldData::ByteBlockFlags(v) => *v as u64,
            TagFieldData::WordBlockFlags(v) => *v as u64,
            TagFieldData::LongBlockFlags(v) => *v as u64,
            _ => return None,
        };
        Some((raw & (1u64 << bit)) != 0)
    }

    /// The value of an integer-shaped variant — the integer types and every
    /// block-index width — widened to `i128`. `None` for anything else.
    pub fn integer(&self) -> Option<i128> {
        use TagFieldData as D;
        Some(match *self {
            D::CharInteger(v) => v as i128,
            D::ShortInteger(v) => v as i128,
            D::LongInteger(v) => v as i128,
            D::Int64Integer(v) => v as i128,
            D::ByteInteger(v) => v as i128,
            D::WordInteger(v) => v as i128,
            D::DwordInteger(v) => v as i128,
            D::QwordInteger(v) => v as i128,
            D::CharBlockIndex(v) | D::CustomCharBlockIndex(v) => v as i128,
            D::ShortBlockIndex(v) | D::CustomShortBlockIndex(v) => v as i128,
            D::LongBlockIndex(v) | D::CustomLongBlockIndex(v) => v as i128,
            _ => return None,
        })
    }

    /// A block index's stored value, declared (`short_block_index`) or custom
    /// (`custom_short_block_index`) alike; `None` for any other field. -1 is
    /// NONE.
    pub fn block_index(&self) -> Option<i64> {
        use TagFieldData as D;
        Some(match *self {
            D::CharBlockIndex(v) | D::CustomCharBlockIndex(v) => i64::from(v),
            D::ShortBlockIndex(v) | D::CustomShortBlockIndex(v) => i64::from(v),
            D::LongBlockIndex(v) | D::CustomLongBlockIndex(v) => i64::from(v),
            _ => return None,
        })
    }

    /// [`Self::integer`], also taking an enum's or flags' raw value.
    pub fn int_any(&self) -> Option<i128> {
        use TagFieldData as D;
        self.integer().or(match *self {
            D::CharEnum { value, .. } => Some(value as i128),
            D::ShortEnum { value, .. } => Some(value as i128),
            D::LongEnum { value, .. } => Some(value as i128),
            D::ByteFlags { value, .. } | D::ByteBlockFlags(value) => Some(value as i128),
            D::WordFlags { value, .. } | D::WordBlockFlags(value) => Some(value as i128),
            D::LongFlags { value, .. } | D::LongBlockFlags(value) => Some(value as i128),
            _ => None,
        })
    }

    /// The same variant holding `value` instead, cut to its width as `as`
    /// cuts. An enum's name is dropped — names are resolved from the layout on
    /// read, so the next read names the new value; flags keep theirs. `None`
    /// for a variant [`Self::int_any`] doesn't take.
    pub fn with_int(&self, value: i64) -> Option<Self> {
        use TagFieldData as D;
        Some(match self {
            D::CharInteger(_) => D::CharInteger(value as i8),
            D::ByteInteger(_) => D::ByteInteger(value as u8),
            D::ShortInteger(_) => D::ShortInteger(value as i16),
            D::WordInteger(_) => D::WordInteger(value as u16),
            D::LongInteger(_) => D::LongInteger(value as i32),
            D::DwordInteger(_) => D::DwordInteger(value as u32),
            D::Int64Integer(_) => D::Int64Integer(value),
            D::QwordInteger(_) => D::QwordInteger(value as u64),
            D::CharBlockIndex(_) => D::CharBlockIndex(value as i8),
            D::ShortBlockIndex(_) => D::ShortBlockIndex(value as i16),
            D::LongBlockIndex(_) => D::LongBlockIndex(value as i32),
            D::CustomCharBlockIndex(_) => D::CustomCharBlockIndex(value as i8),
            D::CustomShortBlockIndex(_) => D::CustomShortBlockIndex(value as i16),
            D::CustomLongBlockIndex(_) => D::CustomLongBlockIndex(value as i32),
            D::CharEnum { .. } => D::CharEnum { value: value as i8, name: None },
            D::ShortEnum { .. } => D::ShortEnum { value: value as i16, name: None },
            D::LongEnum { .. } => D::LongEnum { value: value as i32, name: None },
            D::ByteFlags { names, .. } => D::ByteFlags { value: value as u8, names: names.clone() },
            D::WordFlags { names, .. } => D::WordFlags { value: value as u16, names: names.clone() },
            D::LongFlags { names, .. } => D::LongFlags { value: value as u32, names: names.clone() },
            D::ByteBlockFlags(_) => D::ByteBlockFlags(value as u8),
            D::WordBlockFlags(_) => D::WordBlockFlags(value as u16),
            D::LongBlockFlags(_) => D::LongBlockFlags(value as u32),
            _ => return None,
        })
    }

    /// Set or clear a single bit on a flags-shaped variant (including
    /// block-flags). Returns `true` on success, `false` if `self`
    /// isn't a flags variant. The bit is mutated in place; the
    /// variant's `names` field (if any) is left untouched — callers
    /// re-derive it by re-parsing if they need accurate names after
    /// mutation.
    pub fn set_flag_bit(&mut self, bit: u32, on: bool) -> bool {
        let mask = 1u64 << bit;
        let apply = |raw: u64| -> u64 { if on { raw | mask } else { raw & !mask } };
        match self {
            TagFieldData::ByteFlags { value, .. } => {
                *value = apply(*value as u64) as u8;
                true
            }
            TagFieldData::WordFlags { value, .. } => {
                *value = apply(*value as u64) as u16;
                true
            }
            TagFieldData::LongFlags { value, .. } => {
                *value = apply(*value as u64) as u32;
                true
            }
            TagFieldData::ByteBlockFlags(v) => {
                *v = apply(*v as u64) as u8;
                true
            }
            TagFieldData::WordBlockFlags(v) => {
                *v = apply(*v as u64) as u16;
                true
            }
            TagFieldData::LongBlockFlags(v) => {
                *v = apply(*v as u64) as u32;
                true
            }
            _ => false,
        }
    }
}

//================================================================================
// Display
//================================================================================

//================================================================================
// Raw-data read/write helpers.
//
// Multi-byte primitives slice into `raw_data` and dispatch on `endian`
// at read time so X360 (BE) tags work without an upfront byteswap of
// raw_data. The 1-byte helpers don't take endian — endianness is
// meaningless for a single byte.
//
// Writers dispatch on `endian` the same way, so an edit to a BE tag stays
// big-endian in memory. What is *not* symmetric is the file: `TagFile::write`
// emits little-endian headers and chunk wrappers unconditionally, so a BE tag
// has no round trip. Moving one to PC goes through `crate::convert`, which
// reads BE fields and writes LE ones into a fresh target rather than swapping
// this buffer in place.
//================================================================================

#[inline] fn read_i8(raw: &[u8], o: usize) -> Option<i8> { slice::u8_at(raw, o).ok().map(|b| b as i8) }
#[inline] fn read_u8(raw: &[u8], o: usize) -> Option<u8> { slice::u8_at(raw, o).ok() }
#[inline] fn read_i16(raw: &[u8], o: usize, e: Endian) -> Option<i16> { slice::i16_at(raw, o, e).ok() }
#[inline] fn read_u16(raw: &[u8], o: usize, e: Endian) -> Option<u16> { slice::u16_at(raw, o, e).ok() }
#[inline] fn read_i32(raw: &[u8], o: usize, e: Endian) -> Option<i32> { slice::i32_at(raw, o, e).ok() }
#[inline] fn read_u32(raw: &[u8], o: usize, e: Endian) -> Option<u32> { slice::u32_at(raw, o, e).ok() }
#[inline] fn read_i64(raw: &[u8], o: usize, e: Endian) -> Option<i64> { slice::u64_at(raw, o, e).ok().map(|v| v as i64) }
#[inline] fn read_u64(raw: &[u8], o: usize, e: Endian) -> Option<u64> { slice::u64_at(raw, o, e).ok() }
#[inline] fn read_f32(raw: &[u8], o: usize, e: Endian) -> Option<f32> { slice::f32_at(raw, o, e).ok() }

#[inline] fn write_i8(raw: &mut [u8], o: usize, v: i8) { raw[o] = v as u8 }
#[inline] fn write_u8(raw: &mut [u8], o: usize, v: u8) { raw[o] = v }
#[inline] fn write_i16(raw: &mut [u8], o: usize, v: i16, e: Endian) { slice::put_u16(raw, o, v as u16, e) }
#[inline] fn write_u16(raw: &mut [u8], o: usize, v: u16, e: Endian) { slice::put_u16(raw, o, v, e) }
#[inline] fn write_i32(raw: &mut [u8], o: usize, v: i32, e: Endian) { slice::put_u32(raw, o, v as u32, e) }
#[inline] fn write_u32(raw: &mut [u8], o: usize, v: u32, e: Endian) { slice::put_u32(raw, o, v, e) }
#[inline] fn write_i64(raw: &mut [u8], o: usize, v: i64, e: Endian) { slice::put_u64(raw, o, v as u64, e) }
#[inline] fn write_u64(raw: &mut [u8], o: usize, v: u64, e: Endian) { slice::put_u64(raw, o, v, e) }
#[inline] fn write_f32(raw: &mut [u8], o: usize, v: f32, e: Endian) { slice::put_u32(raw, o, v.to_bits(), e) }

/// Read a fixed-size null-padded UTF-8 string out of `bytes`. Stops at
/// the first NUL; invalid UTF-8 sequences are replaced.
fn decode_null_padded_string(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

/// The text stored in `bytes`, borrowed: up to the first NUL, and no further
/// than the bytes are UTF-8.
fn stored_text(bytes: &[u8]) -> &str {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    let text = &bytes[..end];
    match std::str::from_utf8(text) {
        Ok(text) => text,
        Err(error) => std::str::from_utf8(&text[..error.valid_up_to()]).unwrap_or(""),
    }
}

/// Write `s` into a fixed-size buffer, truncating to fit and zero-padding
/// the tail.
///
/// The last byte is always a terminator, as Bungie's writer leaves it
/// (ManagedBlam's `StringCopyAnsi` copies at most `length - 1` characters, and
/// tool asserts `strlen < k_tag_string_length`): a full-width value is cut to
/// `len - 1` bytes, backing off to a character boundary so the cut never
/// splits a UTF-8 sequence into a replacement character.
pub(crate) fn encode_null_padded_string(s: &str, dest: &mut [u8]) {
    let bytes = s.as_bytes();
    let mut n = bytes.len().min(dest.len().saturating_sub(1));
    while !s.is_char_boundary(n) {
        n -= 1;
    }
    dest[..n].copy_from_slice(&bytes[..n]);
    for slot in &mut dest[n..] {
        *slot = 0;
    }
}

//================================================================================
// Enum / flags name resolution.
//================================================================================

/// Validate the declared list before indexing or iterating it. Malformed
/// layouts can overflow `first + count`, or claim billions of missing names.
///
/// Only an enum or a plain flags field names a string list. The block-shaped
/// relatives -- `*_block_flags`, `*_block_index` -- put a *block* index in the
/// same slot, and their options are that block's elements at runtime, which
/// a layout cannot know. Reading `string_lists` at a block index returns
/// whichever list happens to sit there: `manual bsp flags` came back with
/// the fifteen options of `scenario_type_enum`, and a cross-game comparison
/// that pairs options by name then reported every one of them lost. Every
/// name lookup comes through here, so the guard is here once.
pub(crate) fn checked_string_list_offsets<'a>(layout: &'a TagLayout, field: &TagFieldLayout) -> Option<&'a [u32]> {
    let names_a_string_list = matches!(
        field.field_type,
        TagFieldType::CharEnum
            | TagFieldType::ShortEnum
            | TagFieldType::LongEnum
            | TagFieldType::LongFlags
            | TagFieldType::WordFlags
            | TagFieldType::ByteFlags,
    );
    if !names_a_string_list {
        return None;
    }
    let list = layout.string_lists.get(field.definition as usize)?;
    layout.string_offsets.get(list.first as usize..)?.get(..list.count as usize)
}

/// The stored option name of option `value` of an enum or flags field, via
/// the layout's `string_lists[field.definition]`, borrowed from the layout.
/// `None` if `value` is out of range or the string list / offset is missing.
pub(crate) fn option_name<'a>(layout: &'a TagLayout, field: &TagFieldLayout, value: i64) -> Option<&'a str> {
    let offsets = checked_string_list_offsets(layout, field)?;
    let string_offset = *offsets.get(usize::try_from(value).ok()?)?;
    layout.get_string(string_offset)
}

/// Resolve an enum value to its variant name; [`option_name`], owned.
fn resolve_enum_name(layout: &TagLayout, field: &TagFieldLayout, value: i64) -> Option<String> {
    option_name(layout, field, value).map(str::to_string)
}

/// Reverse of the name-resolution step: the index of the option named
/// `name` (case-sensitive) in an enum's or flags field's list, which for
/// flags is its bit. The stored name matches first, so
/// raw names keep working. Otherwise `name` matches an option's display
/// name ([`crate::tag_files::tag_field_names::option_display_name`]: markup such as
/// `#help` or a trailing `!` left out) or its `{alias}`, which is how one
/// game's name for an option reaches another's (ODST's
/// `first person{first person only}`), unless two options match. Last, an
/// option the game has renamed since the tag was saved answers to its name of
/// today ([`TagLayout::old_option_index`]). `None` if the field has no string
/// list or no option matches.
pub(crate) fn find_option_index(layout: &TagLayout, field: &TagFieldLayout, name: &str) -> Option<u32> {
    let offsets = checked_string_list_offsets(layout, field)?;
    let names = offsets.iter().map(|&offset| layout.get_string(offset).unwrap_or(""));
    match crate::tag_files::tag_field_names::find_option(names, name, crate::tag_files::tag_field_names::NameTier::LOOKUP) {
        Some((bit, _)) => u32::try_from(bit).ok(),
        None => layout.old_option_index(field.definition, name),
    }
}

impl TagFieldData {
    /// This value as JSON: numbers as numbers, composites as objects keyed
    /// by their component names, flags as the value and the names of the
    /// set bits, and opaque payloads by size. A tag reference is
    /// `{"group": "<fourcc>", "path": "<path>"}`, or `null` when empty;
    /// [`Self::to_json_with`] renders references another way.
    pub fn to_json(&self) -> serde_json::Value {
        self.to_json_with(|group_tag, path| {
            serde_json::json!({ "group": format_group_tag(group_tag), "path": path })
        })
    }

    /// [`Self::to_json`], with a set tag reference rendered by `reference`
    /// from its group tag and path. An empty reference is always `null`.
    ///
    /// Long flags and long block flags are written unsigned, as the byte and
    /// word ones are, so a mask with bit 31 set is `2147483648`, not negative.
    /// A real that is not finite, which JSON numbers cannot hold, is the
    /// string `"NaN"`, `"inf"` or `"-inf"` rather than `null`, so it neither
    /// disappears nor reads as an unset reference.
    pub fn to_json_with(
        &self,
        reference: impl FnOnce(u32, &str) -> serde_json::Value,
    ) -> serde_json::Value {
        use serde_json::json;
        let flags = |value: serde_json::Value, names: &[(u32, String)]| {
            json!({
                "value": value,
                "set": names.iter().map(|(_, name)| name).collect::<Vec<_>>(),
            })
        };
        match self {
            TagFieldData::String(s) | TagFieldData::LongString(s) => json!(s),
            TagFieldData::StringId(s) | TagFieldData::OldStringId(s) => json!({ "string": s.string }),
            TagFieldData::TagReference(r) => match &r.group_tag_and_name {
                None => serde_json::Value::Null,
                Some((group_tag, path)) => reference(*group_tag, path),
            },
            TagFieldData::Data(d) => json!({ "size": d.len() }),
            TagFieldData::ApiInterop(i) => match (i.descriptor(), i.address(), i.definition_address()) {
                (Some(d), Some(a), Some(da)) => json!({
                    "descriptor": d, "address": a, "definition_address": da,
                }),
                _ => json!({ "raw_size": i.raw.len() }),
            },

            TagFieldData::CharInteger(v) => json!(v),
            TagFieldData::ShortInteger(v) => json!(v),
            TagFieldData::LongInteger(v) => json!(v),
            TagFieldData::Int64Integer(v) => json!(v),
            TagFieldData::ByteInteger(v) => json!(v),
            TagFieldData::WordInteger(v) => json!(v),
            TagFieldData::DwordInteger(v) => json!(v),
            TagFieldData::QwordInteger(v) => json!(v),
            TagFieldData::Tag(v) => json!(format_group_tag(*v)),

            TagFieldData::CharEnum { value, name } => json!({ "value": value, "name": name }),
            TagFieldData::ShortEnum { value, name } => json!({ "value": value, "name": name }),
            TagFieldData::LongEnum { value, name } => json!({ "value": value, "name": name }),

            TagFieldData::ByteFlags { value, names } => flags(json!(value), names),
            TagFieldData::WordFlags { value, names } => flags(json!(value), names),
            TagFieldData::LongFlags { value, names } => flags(json!(*value), names),

            TagFieldData::ByteBlockFlags(v) => json!(v),
            TagFieldData::WordBlockFlags(v) => json!(v),
            TagFieldData::LongBlockFlags(v) => json!(*v),

            TagFieldData::CharBlockIndex(v) | TagFieldData::CustomCharBlockIndex(v) => json!(v),
            TagFieldData::ShortBlockIndex(v) | TagFieldData::CustomShortBlockIndex(v) => json!(v),
            TagFieldData::LongBlockIndex(v) | TagFieldData::CustomLongBlockIndex(v) => json!(v),

            TagFieldData::Angle(v) => real_json(*v),
            TagFieldData::Real(v) | TagFieldData::RealSlider(v) | TagFieldData::RealFraction(v) => real_json(*v),

            TagFieldData::Point2d(p) => json!({ "x": p.x, "y": p.y }),
            TagFieldData::Rectangle2d(r) => json!({
                "top": r.top, "left": r.left, "bottom": r.bottom, "right": r.right
            }),
            TagFieldData::RealPoint2d(p) => json!({ "x": real_json(p.x), "y": real_json(p.y) }),
            TagFieldData::RealPoint3d(p) => json!({
                "x": real_json(p.x), "y": real_json(p.y), "z": real_json(p.z)
            }),
            TagFieldData::RealVector2d(v) => json!({ "i": real_json(v.i), "j": real_json(v.j) }),
            TagFieldData::RealVector3d(v) => json!({
                "i": real_json(v.i), "j": real_json(v.j), "k": real_json(v.k)
            }),
            TagFieldData::RealQuaternion(q) => json!({
                "i": real_json(q.i), "j": real_json(q.j), "k": real_json(q.k), "w": real_json(q.w)
            }),
            TagFieldData::RealEulerAngles2d(e) => json!({
                "yaw": real_json(e.yaw), "pitch": real_json(e.pitch)
            }),
            TagFieldData::RealEulerAngles3d(e) => {
                json!({
                    "yaw": real_json(e.yaw), "pitch": real_json(e.pitch), "roll": real_json(e.roll)
                })
            }
            TagFieldData::RealPlane2d(p) => json!({
                "i": real_json(p.i), "j": real_json(p.j), "d": real_json(p.d)
            }),
            TagFieldData::RealPlane3d(p) => json!({
                "i": real_json(p.i), "j": real_json(p.j), "k": real_json(p.k), "d": real_json(p.d)
            }),

            TagFieldData::RgbColor(c) => json!(c.0),
            TagFieldData::ArgbColor(c) => json!(c.0),
            TagFieldData::RealRgbColor(c) => json!({
                "r": real_json(c.red), "g": real_json(c.green), "b": real_json(c.blue)
            }),
            TagFieldData::RealArgbColor(c) => {
                json!({
                    "a": real_json(c.alpha), "r": real_json(c.red), "g": real_json(c.green), "b": real_json(c.blue)
                })
            }
            TagFieldData::RealHsvColor(c) => json!({
                "h": real_json(c.hue), "s": real_json(c.saturation), "v": real_json(c.value)
            }),
            TagFieldData::RealAhsvColor(c) => {
                json!({
                    "a": real_json(c.alpha), "h": real_json(c.hue), "s": real_json(c.saturation), "v": real_json(c.value)
                })
            }

            TagFieldData::ShortIntegerBounds(b) => json!({ "lower": b.lower, "upper": b.upper }),
            TagFieldData::AngleBounds(b)
            | TagFieldData::RealBounds(b)
            | TagFieldData::FractionBounds(b) => json!({ "lower": real_json(b.lower), "upper": real_json(b.upper) }),

            TagFieldData::Custom(d) => json!({ "size": d.len() }),
        }
    }
}

/// A real as JSON: a number when finite, else `"NaN"`, `"inf"` or `"-inf"`
/// (serde_json would write `null`, the same as an unset reference).
fn real_json(v: f32) -> serde_json::Value {
    if v.is_finite() {
        serde_json::json!(v)
    } else if v.is_nan() {
        serde_json::json!("NaN")
    } else if v > 0.0 {
        serde_json::json!("inf")
    } else {
        serde_json::json!("-inf")
    }
}

/// Render a 4-byte group tag (stored as a BE-packed `u32` with
/// trailing-space padding for short tags) as its ASCII form, with
/// trailing spaces and NULs stripped. Matches the convention used
/// throughout the tag-file wire format. Inverse of [`parse_group_tag`].
pub fn format_group_tag(tag: u32) -> String {
    let bytes = tag.to_be_bytes();
    String::from_utf8_lossy(&bytes)
        .trim_end_matches(['\0', ' '])
        .to_string()
}

/// Parse an ASCII group-tag string (1-4 chars, e.g. `"bipd"` or
/// `"mo"`) into the BE-packed `u32` form used on disk. Short tags are
/// right-padded with spaces to 4 bytes. Returns `None` if the input
/// is longer than 4 bytes. Inverse of [`format_group_tag`].
pub fn parse_group_tag(s: &str) -> Option<u32> {
    let bytes = s.as_bytes();
    if bytes.len() > 4 {
        return None;
    }
    let mut padded = [b' '; 4];
    padded[..bytes.len()].copy_from_slice(bytes);
    Some(u32::from_be_bytes(padded))
}

/// Iterate the option names of an enum or flags field (indexed by
/// `field.definition` into `layout.string_lists`). Yields `""` for
/// empty / missing entries. Returns an empty iterator for fields
/// whose `definition` doesn't reference a valid string list
/// (e.g. block-flags, which index into `block_layouts`).
pub(crate) fn field_option_names<'a>(
    layout: &'a TagLayout,
    field: &TagFieldLayout,
) -> impl Iterator<Item = &'a str> + 'a {
    // Block-shaped fields name no list; `checked_string_list_offsets` says why.
    let offsets = checked_string_list_offsets(layout, field).unwrap_or_default();
    offsets.iter().map(|&offset| layout.get_string(offset).unwrap_or(""))
}

/// The `(bit, name)` pairs of the set bits of a flags value, the names
/// borrowed from the layout. Unset bits and bits past the string list's
/// `count` are omitted — the raw value in `TagFieldData` preserves them
/// regardless.
pub(crate) fn set_flag_names<'a>(
    layout: &'a TagLayout,
    field: &TagFieldLayout,
    value: u64,
    total_bits: u32,
) -> impl Iterator<Item = (u32, &'a str)> + 'a {
    let offsets = checked_string_list_offsets(layout, field).unwrap_or_default();
    (0..total_bits.min(u64::BITS))
        .filter(move |bit| value & (1u64 << bit) != 0)
        .filter_map(move |bit| Some((bit, layout.get_string(*offsets.get(bit as usize)?)?)))
}

/// Resolve the names of the set bits of a flags value; [`set_flag_names`],
/// owned.
fn resolve_flag_names(
    layout: &TagLayout,
    field: &TagFieldLayout,
    value: u64,
    total_bits: u32,
) -> Vec<(u32, String)> {
    set_flag_names(layout, field, value, total_bits).map(|(bit, name)| (bit, name.to_string())).collect()
}

/// The width in bits of an enum-or-flags field's storage word: 8, 16 or
/// 32 for the flags types, `None` for every other type (block flags
/// included, which name no string list).
pub(crate) fn flag_width(field_type: TagFieldType) -> Option<u32> {
    match field_type {
        TagFieldType::ByteFlags => Some(8),
        TagFieldType::WordFlags => Some(16),
        TagFieldType::LongFlags => Some(32),
        _ => None,
    }
}

/// Whether a field's declared bytes lie inside `raw_struct`. A truncated
/// (clamped) element stops short of its later fields, and a field past the
/// on-disk tail reads as absent; see [`deserialize_field`].
fn field_bytes_present(layout: &TagLayout, field: &TagFieldLayout, raw_struct: &[u8]) -> bool {
    let declared = field.byte_width(layout);
    let need = declared.max(field.field_type.inline_width().unwrap_or(0));
    (field.offset as usize).checked_add(need).is_some_and(|end| end <= raw_struct.len())
}

/// The stored integer of an enum or (non-block) flags field, read without
/// resolving any option name: an enum's sign-extended from its width, a
/// flags field's zero-extended. `None` for any other field type, and when
/// the field's bytes are not in `raw_struct`, exactly where
/// [`deserialize_field`] would read the field as absent.
pub(crate) fn read_option_value(
    layout: &TagLayout,
    field: &TagFieldLayout,
    raw_struct: &[u8],
    endian: Endian,
) -> Option<i64> {
    if !field_bytes_present(layout, field, raw_struct) {
        return None;
    }
    let offset = field.offset as usize;
    Some(match field.field_type {
        TagFieldType::CharEnum => i64::from(read_i8(raw_struct, offset)?),
        TagFieldType::ShortEnum => i64::from(read_i16(raw_struct, offset, endian)?),
        TagFieldType::LongEnum => i64::from(read_i32(raw_struct, offset, endian)?),
        TagFieldType::ByteFlags => i64::from(read_u8(raw_struct, offset)?),
        TagFieldType::WordFlags => i64::from(read_u16(raw_struct, offset, endian)?),
        TagFieldType::LongFlags => i64::from(read_u32(raw_struct, offset, endian)?),
        _ => return None,
    })
}

/// The one number a field stores, sorted by the classes in which Sapien turns
/// the number of a file's field into the type a reader asks for (Reach
/// 0x1409E0AC0, classes 0x1403E3470): an integer and a real convert into each
/// other, an integer and a block index too, and everything else is only read
/// as what it is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum FieldNumber {
    /// An integer of up to 32 bits.
    Integer(i64),
    /// A 64-bit integer, which converts into nothing.
    Wide(i128),
    /// A block index, declared or custom; -1 is NONE.
    BlockIndex(i64),
    /// An enum's stored number, or the bits of flags or block flags.
    Options(i64),
    /// A real, slider or fraction.
    Real(f32),
    /// An angle, in radians, which converts into nothing.
    Angle(f32),
}

impl FieldNumber {
    /// The number for a reader of a real.
    pub(crate) fn as_real(self) -> Option<f32> {
        match self {
            Self::Real(value) | Self::Angle(value) => Some(value),
            Self::Integer(value) => Some(value as f32),
            Self::Wide(_) | Self::BlockIndex(_) | Self::Options(_) => None,
        }
    }

    /// The number for a reader of an integer, an enum or flags; a real is cut
    /// toward 0. A 64-bit unsigned one keeps its bits.
    pub(crate) fn as_integer(self) -> Option<i64> {
        match self {
            Self::Integer(value) | Self::BlockIndex(value) | Self::Options(value) => Some(value),
            Self::Wide(value) => Some(value as i64),
            Self::Real(value) => Some(value as i64),
            Self::Angle(_) => None,
        }
    }

    /// The number for a reader of a block index; NONE is still -1.
    pub(crate) fn as_block_index(self) -> Option<i64> {
        match self {
            Self::BlockIndex(value) | Self::Integer(value) => Some(value),
            Self::Wide(_) | Self::Options(_) | Self::Real(_) | Self::Angle(_) => None,
        }
    }
}

/// The number of a field that stores one, read from the element's bytes.
/// `None` for any other field type, and when the field's bytes are not in
/// `raw_struct`, exactly where [`deserialize_field`] would read the field as
/// absent.
pub(crate) fn read_number(
    layout: &TagLayout,
    field: &TagFieldLayout,
    raw_struct: &[u8],
    endian: Endian,
) -> Option<FieldNumber> {
    use FieldNumber as N;
    if !field_bytes_present(layout, field, raw_struct) {
        return None;
    }
    let offset = field.offset as usize;
    Some(match field.field_type {
        TagFieldType::Real | TagFieldType::RealSlider | TagFieldType::RealFraction => {
            N::Real(read_f32(raw_struct, offset, endian)?)
        }
        TagFieldType::Angle => N::Angle(read_f32(raw_struct, offset, endian)?),

        TagFieldType::CharInteger => N::Integer(i64::from(read_i8(raw_struct, offset)?)),
        TagFieldType::ShortInteger => N::Integer(i64::from(read_i16(raw_struct, offset, endian)?)),
        TagFieldType::LongInteger => N::Integer(i64::from(read_i32(raw_struct, offset, endian)?)),
        TagFieldType::ByteInteger => N::Integer(i64::from(read_u8(raw_struct, offset)?)),
        TagFieldType::WordInteger => N::Integer(i64::from(read_u16(raw_struct, offset, endian)?)),
        TagFieldType::DwordInteger => N::Integer(i64::from(read_u32(raw_struct, offset, endian)?)),
        TagFieldType::Int64Integer => N::Wide(i128::from(read_i64(raw_struct, offset, endian)?)),
        TagFieldType::QwordInteger => N::Wide(i128::from(read_u64(raw_struct, offset, endian)?)),

        TagFieldType::CharBlockIndex | TagFieldType::CustomCharBlockIndex => {
            N::BlockIndex(i64::from(read_i8(raw_struct, offset)?))
        }
        TagFieldType::ShortBlockIndex | TagFieldType::CustomShortBlockIndex => {
            N::BlockIndex(i64::from(read_i16(raw_struct, offset, endian)?))
        }
        TagFieldType::LongBlockIndex | TagFieldType::CustomLongBlockIndex => {
            N::BlockIndex(i64::from(read_i32(raw_struct, offset, endian)?))
        }

        TagFieldType::CharEnum => N::Options(i64::from(read_i8(raw_struct, offset)?)),
        TagFieldType::ShortEnum => N::Options(i64::from(read_i16(raw_struct, offset, endian)?)),
        TagFieldType::LongEnum => N::Options(i64::from(read_i32(raw_struct, offset, endian)?)),
        TagFieldType::ByteFlags | TagFieldType::ByteBlockFlags => {
            N::Options(i64::from(read_u8(raw_struct, offset)?))
        }
        TagFieldType::WordFlags | TagFieldType::WordBlockFlags => {
            N::Options(i64::from(read_u16(raw_struct, offset, endian)?))
        }
        TagFieldType::LongFlags | TagFieldType::LongBlockFlags => {
            N::Options(i64::from(read_u32(raw_struct, offset, endian)?))
        }

        _ => return None,
    })
}

/// The text of a string, long string, string id or old string id field,
/// borrowed from the tag. `None` for any other field type, and where
/// [`deserialize_field`] would read the field as absent.
pub(crate) fn read_text<'a>(
    layout: &TagLayout,
    field: &TagFieldLayout,
    raw_struct: &'a [u8],
    sub_chunk: Option<&'a TagSubChunkContent>,
) -> Option<&'a str> {
    if !field_bytes_present(layout, field, raw_struct) {
        return None;
    }
    let inline = |width: usize| slice::bytes(raw_struct, field.offset as usize, width).ok().map(stored_text);
    match field.field_type {
        TagFieldType::String => inline(32),
        TagFieldType::LongString => inline(256),
        // The legacy classic engines keep it in the element's bytes; see
        // `deserialize_field`.
        TagFieldType::OldStringId if layout.field_types[field.type_index as usize].size == 32 => inline(32),
        TagFieldType::StringId | TagFieldType::OldStringId => match sub_chunk? {
            TagSubChunkContent::StringId(payload) | TagSubChunkContent::OldStringId(payload) => {
                Some(stored_text(payload))
            }
            _ => None,
        },
        _ => None,
    }
}

/// The group tag and path of a tag reference field, the path borrowed from the
/// tag. `None` for any other field type, where [`deserialize_field`] would read
/// the field as absent, and for a reference without a path, whatever group it
/// was saved with: it points at nothing.
pub(crate) fn read_reference<'a>(
    layout: &TagLayout,
    field: &TagFieldLayout,
    raw_struct: &[u8],
    sub_chunk: Option<&'a TagSubChunkContent>,
    endian: Endian,
) -> Option<(u32, &'a str)> {
    if field.field_type != TagFieldType::TagReference || !field_bytes_present(layout, field, raw_struct) {
        return None;
    }
    let TagSubChunkContent::TagReference(payload) = sub_chunk? else {
        return None;
    };
    let group = slice::u32_at(payload, 0, endian).ok()?;
    let path = stored_text(payload.get(4..)?);
    (!path.is_empty()).then_some((group, path))
}

//================================================================================
// deserialize_field / serialize_field
//================================================================================

/// A math composite's wire form: its components in order, each at its
/// type's width from the field's offset. One impl per type (by
/// `wire_value!`) gives [`deserialize_field`] and [`serialize_field`] one
/// line per composite instead of a read or write per component.
trait WireValue: Sized {
    fn read(raw: &[u8], offset: usize, endian: Endian) -> Option<Self>;
    fn write(&self, raw: &mut [u8], offset: usize, endian: Endian);
}

/// Implement [`WireValue`] for `$ty`, whose `$field`s are all `$read`/`$write`
/// components `$width` bytes apart, in wire order.
macro_rules! wire_value {
    ($ty:ty, $read:ident, $write:ident, $width:expr; $($field:ident),+) => {
        impl WireValue for $ty {
            // The cursor's last step past the final component is never read.
            #[allow(unused_assignments)]
            fn read(raw: &[u8], offset: usize, endian: Endian) -> Option<Self> {
                let mut at = offset;
                // Struct-expression fields are evaluated in the order written.
                Some(Self { $($field: { let value = $read(raw, at, endian)?; at += $width; value }),+ })
            }
            #[allow(unused_assignments)]
            fn write(&self, raw: &mut [u8], offset: usize, endian: Endian) {
                let mut at = offset;
                $( $write(raw, at, self.$field, endian); at += $width; )+
            }
        }
    };
}

wire_value!(math::Point2d, read_i16, write_i16, 2; x, y);
wire_value!(math::Rectangle2d, read_i16, write_i16, 2; top, left, bottom, right);
wire_value!(math::RealPoint2d, read_f32, write_f32, 4; x, y);
wire_value!(math::RealPoint3d, read_f32, write_f32, 4; x, y, z);
wire_value!(math::RealVector2d, read_f32, write_f32, 4; i, j);
wire_value!(math::RealVector3d, read_f32, write_f32, 4; i, j, k);
wire_value!(math::RealQuaternion, read_f32, write_f32, 4; i, j, k, w);
wire_value!(math::RealEulerAngles2d, read_f32, write_f32, 4; yaw, pitch);
wire_value!(math::RealEulerAngles3d, read_f32, write_f32, 4; yaw, pitch, roll);
wire_value!(math::RealPlane2d, read_f32, write_f32, 4; i, j, d);
wire_value!(math::RealPlane3d, read_f32, write_f32, 4; i, j, k, d);
wire_value!(math::RealRgbColor, read_f32, write_f32, 4; red, green, blue);
wire_value!(math::RealArgbColor, read_f32, write_f32, 4; alpha, red, green, blue);
wire_value!(math::RealHsvColor, read_f32, write_f32, 4; hue, saturation, value);
wire_value!(math::RealAhsvColor, read_f32, write_f32, 4; alpha, hue, saturation, value);
wire_value!(math::ShortBounds, read_i16, write_i16, 2; lower, upper);
wire_value!(math::Bounds<f32>, read_f32, write_f32, 4; lower, upper);

/// Parse the value of a single field.
///
/// `raw_struct` is the slice of the enclosing block's `raw_data`
/// covering exactly this struct's bytes; primitive values slice
/// directly out of it at `field.offset`. Sub-chunk leaf fields consume
/// `sub_chunk` — the caller is responsible for locating the matching
/// [`TagSubChunkContent`] entry in the containing struct's
/// `sub_chunks`.
///
/// Returns `None` for field types that don't carry a value
/// (pad/skip/explanation/terminator, container types handled via
/// sub-chunks navigation, and the not-yet-modeled vertex_buffer).
/// Container fields live in the sub-chunks tree
/// already — the caller walks them directly.
pub(crate) fn deserialize_field(
    layout: &TagLayout,
    field: &TagFieldLayout,
    raw_struct: &[u8],
    sub_chunk: Option<&TagSubChunkContent>,
    endian: Endian,
) -> Option<TagFieldData> {
    let offset = field.offset as usize;

    // Truncated (clamped) element: a field whose declared bytes run past
    // the on-disk element decodes as ABSENT (None) instead of panicking.
    // This mirrors the Halo 2 engine, which reads each block element at
    // its field-set's definition size and ZERO-FILLS the bytes an
    // on-disk element doesn't carry when `stored_size < field_set.size`
    // (read_recursive_tag_block / read_field_set_definition in
    // tag_group_loading.cpp — verified against MCC tool.exe). Within a
    // single field-set version the layout is fixed, so a field past the
    // on-disk tail is genuinely absent; a consumer's `unwrap_or(default)`
    // then yields the same value the engine's zero-fill would. CE is
    // unaffected (headerless — element size always equals the schema).
    if !field_bytes_present(layout, field, raw_struct) {
        return None;
    }

    match field.field_type {
        // No value.
        TagFieldType::Unknown
        | TagFieldType::Pad
        | TagFieldType::UselessPad
        | TagFieldType::Skip
        | TagFieldType::Explanation
        | TagFieldType::Terminator
        | TagFieldType::NonCacheRuntimeValue => None,

        // Containers — navigated via sub_chunks directly.
        TagFieldType::Struct
        | TagFieldType::Block
        | TagFieldType::Array
        | TagFieldType::PageableResource => None,

        // Not yet modeled (raw-only — preserved in raw_data for roundtrip).
        TagFieldType::VertexBuffer | TagFieldType::Pointer | TagFieldType::RealMatrix3x3 => None,

        // Strings (null-padded in raw_data).
        TagFieldType::String => Some(TagFieldData::String(
            decode_null_padded_string(slice::bytes(raw_struct, offset, 32).ok()?),
        )),
        TagFieldType::LongString => Some(TagFieldData::LongString(
            decode_null_padded_string(slice::bytes(raw_struct, offset, 256).ok()?),
        )),

        // Integers.
        TagFieldType::CharInteger => Some(TagFieldData::CharInteger(read_i8(raw_struct, offset)?)),
        TagFieldType::ShortInteger => Some(TagFieldData::ShortInteger(read_i16(raw_struct, offset, endian)?)),
        TagFieldType::LongInteger => Some(TagFieldData::LongInteger(read_i32(raw_struct, offset, endian)?)),
        TagFieldType::Int64Integer => Some(TagFieldData::Int64Integer(read_i64(raw_struct, offset, endian)?)),
        TagFieldType::ByteInteger => Some(TagFieldData::ByteInteger(read_u8(raw_struct, offset)?)),
        TagFieldType::WordInteger => Some(TagFieldData::WordInteger(read_u16(raw_struct, offset, endian)?)),
        TagFieldType::DwordInteger => Some(TagFieldData::DwordInteger(read_u32(raw_struct, offset, endian)?)),
        TagFieldType::QwordInteger => Some(TagFieldData::QwordInteger(read_u64(raw_struct, offset, endian)?)),
        TagFieldType::Tag => Some(TagFieldData::Tag(read_u32(raw_struct, offset, endian)?)),

        // Enums.
        TagFieldType::CharEnum => {
            let value = read_i8(raw_struct, offset)?;
            Some(TagFieldData::CharEnum { value, name: resolve_enum_name(layout, field, value as i64) })
        }
        TagFieldType::ShortEnum => {
            let value = read_i16(raw_struct, offset, endian)?;
            Some(TagFieldData::ShortEnum { value, name: resolve_enum_name(layout, field, value as i64) })
        }
        TagFieldType::LongEnum => {
            let value = read_i32(raw_struct, offset, endian)?;
            Some(TagFieldData::LongEnum { value, name: resolve_enum_name(layout, field, value as i64) })
        }

        // Flags.
        TagFieldType::ByteFlags => {
            let value = read_u8(raw_struct, offset)?;
            Some(TagFieldData::ByteFlags { value, names: resolve_flag_names(layout, field, value as u64, 8) })
        }
        TagFieldType::WordFlags => {
            let value = read_u16(raw_struct, offset, endian)?;
            Some(TagFieldData::WordFlags { value, names: resolve_flag_names(layout, field, value as u64, 16) })
        }
        TagFieldType::LongFlags => {
            let value = read_u32(raw_struct, offset, endian)?;
            Some(TagFieldData::LongFlags { value, names: resolve_flag_names(layout, field, value as u64, 32) })
        }

        // Block flags — value only for now.
        TagFieldType::ByteBlockFlags => Some(TagFieldData::ByteBlockFlags(read_u8(raw_struct, offset)?)),
        TagFieldType::WordBlockFlags => Some(TagFieldData::WordBlockFlags(read_u16(raw_struct, offset, endian)?)),
        TagFieldType::LongBlockFlags => Some(TagFieldData::LongBlockFlags(read_u32(raw_struct, offset, endian)?)),

        // Block indices.
        TagFieldType::CharBlockIndex => Some(TagFieldData::CharBlockIndex(read_i8(raw_struct, offset)?)),
        TagFieldType::CustomCharBlockIndex => Some(TagFieldData::CustomCharBlockIndex(read_i8(raw_struct, offset)?)),
        TagFieldType::ShortBlockIndex => Some(TagFieldData::ShortBlockIndex(read_i16(raw_struct, offset, endian)?)),
        TagFieldType::CustomShortBlockIndex => Some(TagFieldData::CustomShortBlockIndex(read_i16(raw_struct, offset, endian)?)),
        TagFieldType::LongBlockIndex => Some(TagFieldData::LongBlockIndex(read_i32(raw_struct, offset, endian)?)),
        TagFieldType::CustomLongBlockIndex => Some(TagFieldData::CustomLongBlockIndex(read_i32(raw_struct, offset, endian)?)),

        // Floats.
        TagFieldType::Angle => Some(TagFieldData::Angle(read_f32(raw_struct, offset, endian)?)),
        TagFieldType::Real => Some(TagFieldData::Real(read_f32(raw_struct, offset, endian)?)),
        TagFieldType::RealSlider => Some(TagFieldData::RealSlider(read_f32(raw_struct, offset, endian)?)),
        TagFieldType::RealFraction => Some(TagFieldData::RealFraction(read_f32(raw_struct, offset, endian)?)),

        // Math composites.
        TagFieldType::Point2d => Some(TagFieldData::Point2d(WireValue::read(raw_struct, offset, endian)?)),
        TagFieldType::Rectangle2d => Some(TagFieldData::Rectangle2d(WireValue::read(raw_struct, offset, endian)?)),
        TagFieldType::RealPoint2d => Some(TagFieldData::RealPoint2d(WireValue::read(raw_struct, offset, endian)?)),
        TagFieldType::RealPoint3d => Some(TagFieldData::RealPoint3d(WireValue::read(raw_struct, offset, endian)?)),
        TagFieldType::RealVector2d => Some(TagFieldData::RealVector2d(WireValue::read(raw_struct, offset, endian)?)),
        TagFieldType::RealVector3d => Some(TagFieldData::RealVector3d(WireValue::read(raw_struct, offset, endian)?)),
        TagFieldType::RealQuaternion => Some(TagFieldData::RealQuaternion(WireValue::read(raw_struct, offset, endian)?)),
        TagFieldType::RealEulerAngles2d => Some(TagFieldData::RealEulerAngles2d(WireValue::read(raw_struct, offset, endian)?)),
        TagFieldType::RealEulerAngles3d => Some(TagFieldData::RealEulerAngles3d(WireValue::read(raw_struct, offset, endian)?)),
        TagFieldType::RealPlane2d => Some(TagFieldData::RealPlane2d(WireValue::read(raw_struct, offset, endian)?)),
        TagFieldType::RealPlane3d => Some(TagFieldData::RealPlane3d(WireValue::read(raw_struct, offset, endian)?)),

        // Colors.
        TagFieldType::RgbColor => Some(TagFieldData::RgbColor(math::RgbColor(read_u32(raw_struct, offset, endian)?))),
        TagFieldType::ArgbColor => Some(TagFieldData::ArgbColor(math::ArgbColor(read_u32(raw_struct, offset, endian)?))),
        TagFieldType::RealRgbColor => Some(TagFieldData::RealRgbColor(WireValue::read(raw_struct, offset, endian)?)),
        TagFieldType::RealArgbColor => Some(TagFieldData::RealArgbColor(WireValue::read(raw_struct, offset, endian)?)),
        TagFieldType::RealHsvColor => Some(TagFieldData::RealHsvColor(WireValue::read(raw_struct, offset, endian)?)),
        TagFieldType::RealAhsvColor => Some(TagFieldData::RealAhsvColor(WireValue::read(raw_struct, offset, endian)?)),

        // Bounds.
        TagFieldType::ShortIntegerBounds => Some(TagFieldData::ShortIntegerBounds(WireValue::read(raw_struct, offset, endian)?)),
        TagFieldType::AngleBounds => Some(TagFieldData::AngleBounds(WireValue::read(raw_struct, offset, endian)?)),
        TagFieldType::RealBounds => Some(TagFieldData::RealBounds(WireValue::read(raw_struct, offset, endian)?)),
        TagFieldType::FractionBounds => Some(TagFieldData::FractionBounds(WireValue::read(raw_struct, offset, endian)?)),

        // Custom: variable-size opaque bytes. The width is the field's own
        // (`byte_width`: a `tmpl` hole's expansion size), not its type's 0.
        TagFieldType::Custom => Some(TagFieldData::Custom(slice::bytes(raw_struct, offset, field.byte_width(layout)).ok()?.to_vec())),

        // Sub-chunk leaves. A missing sub-chunk returns `None` to
        // match the graceful fall-back the container accessors
        // (`as_block` / `as_array` / `as_struct`) already use —
        // monolithic-hydrated resources have empty `sub_chunks`
        // lists, and we'd rather have the walker show a blank value
        // than abort the whole inspection.
        TagFieldType::StringId => sub_chunk.and_then(|c| match c {
            TagSubChunkContent::StringId(payload) => {
                Some(TagFieldData::StringId(StringIdData::from_bytes(payload)))
            }
            _ => None,
        }),
        TagFieldType::OldStringId => {
            // The legacy classic engines (`ambl` / `LAMB`) keep this as a
            // 32-byte inline null-padded string in the fixed bytes and emit no
            // sub-chunk at all, so there is nothing for the branch below to
            // find and every name read back empty. `read_classic_tag_file`
            // records that width on the field type, which is what says "inline"
            // to a reader that has no engine in hand; every other layout leaves
            // it at the modern 4-byte slot and takes the sub-chunk path.
            if layout.field_types[field.type_index as usize].size == 32 {
                return slice::bytes(raw_struct, offset, 32).ok().map(|bytes| {
                    TagFieldData::OldStringId(StringIdData { string: decode_null_padded_string(bytes) })
                });
            }
            sub_chunk.and_then(|c| match c {
                TagSubChunkContent::OldStringId(payload) => {
                    Some(TagFieldData::OldStringId(StringIdData::from_bytes(payload)))
                }
                _ => None,
            })
        }
        TagFieldType::TagReference => sub_chunk.and_then(|c| match c {
            TagSubChunkContent::TagReference(payload) => Some(TagFieldData::TagReference(
                TagReferenceData::from_bytes(payload, endian),
            )),
            _ => None,
        }),
        TagFieldType::Data => sub_chunk.and_then(|c| match c {
            TagSubChunkContent::Data(payload) => Some(TagFieldData::Data(payload.as_slice().to_vec())),
            _ => None,
        }),
        TagFieldType::ApiInterop => sub_chunk.and_then(|c| match c {
            TagSubChunkContent::ApiInterop(payload) => Some(TagFieldData::ApiInterop(
                ApiInteropData::from_bytes(payload, endian),
            )),
            _ => None,
        }),
    }
}

/// Serialize a [`TagFieldData`] back to its on-disk form.
///
/// Primitive/enum/flag/string/math variants write their bytes into
/// `raw_struct` at `field.offset` and return `None`. Sub-chunk leaf
/// variants (string_id, old_string_id, tag_reference, data) produce a
/// new [`TagSubChunkContent`] that the caller swaps into the owning
/// struct's `sub_chunks`. Names in enum/flag variants are ignored —
/// only the raw value is written.
///
/// The bytes written are the *value's* own width, whatever the field's
/// type: the caller is responsible for passing a value that fits the field
/// (`TagFieldMut::set` checks the type and that the bytes are present).
/// A slice past `raw_struct`'s end panics.
pub(crate) fn serialize_field(
    field: &TagFieldLayout,
    value: TagFieldData,
    raw_struct: &mut [u8],
    endian: Endian,
) -> Option<TagSubChunkContent> {
    // A data blob can be megabytes; it moves into its sub-chunk rather than
    // being copied there.
    let value = match value {
        TagFieldData::Data(bytes) => return Some(TagSubChunkContent::Data(TagPayload::Own(bytes))),
        value => value,
    };
    let offset = field.offset as usize;

    match &value {
        TagFieldData::String(s) => {
            encode_null_padded_string(s, &mut raw_struct[offset..offset + 32]);
            None
        }
        TagFieldData::LongString(s) => {
            encode_null_padded_string(s, &mut raw_struct[offset..offset + 256]);
            None
        }

        TagFieldData::CharInteger(v) => { write_i8(raw_struct, offset, *v); None }
        TagFieldData::ShortInteger(v) => { write_i16(raw_struct, offset, *v, endian); None }
        TagFieldData::LongInteger(v) => { write_i32(raw_struct, offset, *v, endian); None }
        TagFieldData::Int64Integer(v) => { write_i64(raw_struct, offset, *v, endian); None }
        TagFieldData::ByteInteger(v) => { write_u8(raw_struct, offset, *v); None }
        TagFieldData::WordInteger(v) => { write_u16(raw_struct, offset, *v, endian); None }
        TagFieldData::DwordInteger(v) => { write_u32(raw_struct, offset, *v, endian); None }
        TagFieldData::QwordInteger(v) => { write_u64(raw_struct, offset, *v, endian); None }
        TagFieldData::Tag(v) => { write_u32(raw_struct, offset, *v, endian); None }

        TagFieldData::CharEnum { value, .. } => { write_i8(raw_struct, offset, *value); None }
        TagFieldData::ShortEnum { value, .. } => { write_i16(raw_struct, offset, *value, endian); None }
        TagFieldData::LongEnum { value, .. } => { write_i32(raw_struct, offset, *value, endian); None }

        TagFieldData::ByteFlags { value, .. } => { write_u8(raw_struct, offset, *value); None }
        TagFieldData::WordFlags { value, .. } => { write_u16(raw_struct, offset, *value, endian); None }
        TagFieldData::LongFlags { value, .. } => { write_u32(raw_struct, offset, *value, endian); None }

        TagFieldData::ByteBlockFlags(v) => { write_u8(raw_struct, offset, *v); None }
        TagFieldData::WordBlockFlags(v) => { write_u16(raw_struct, offset, *v, endian); None }
        TagFieldData::LongBlockFlags(v) => { write_u32(raw_struct, offset, *v, endian); None }

        TagFieldData::CharBlockIndex(v) => { write_i8(raw_struct, offset, *v); None }
        TagFieldData::CustomCharBlockIndex(v) => { write_i8(raw_struct, offset, *v); None }
        TagFieldData::ShortBlockIndex(v) => { write_i16(raw_struct, offset, *v, endian); None }
        TagFieldData::CustomShortBlockIndex(v) => { write_i16(raw_struct, offset, *v, endian); None }
        TagFieldData::LongBlockIndex(v) => { write_i32(raw_struct, offset, *v, endian); None }
        TagFieldData::CustomLongBlockIndex(v) => { write_i32(raw_struct, offset, *v, endian); None }

        TagFieldData::Angle(v) => { write_f32(raw_struct, offset, *v, endian); None }
        TagFieldData::Real(v) => { write_f32(raw_struct, offset, *v, endian); None }
        TagFieldData::RealSlider(v) => { write_f32(raw_struct, offset, *v, endian); None }
        TagFieldData::RealFraction(v) => { write_f32(raw_struct, offset, *v, endian); None }

        TagFieldData::Point2d(v) => { v.write(raw_struct, offset, endian); None }
        TagFieldData::Rectangle2d(v) => { v.write(raw_struct, offset, endian); None }
        TagFieldData::RealPoint2d(v) => { v.write(raw_struct, offset, endian); None }
        TagFieldData::RealPoint3d(v) => { v.write(raw_struct, offset, endian); None }
        TagFieldData::RealVector2d(v) => { v.write(raw_struct, offset, endian); None }
        TagFieldData::RealVector3d(v) => { v.write(raw_struct, offset, endian); None }
        TagFieldData::RealQuaternion(v) => { v.write(raw_struct, offset, endian); None }
        TagFieldData::RealEulerAngles2d(v) => { v.write(raw_struct, offset, endian); None }
        TagFieldData::RealEulerAngles3d(v) => { v.write(raw_struct, offset, endian); None }
        TagFieldData::RealPlane2d(v) => { v.write(raw_struct, offset, endian); None }
        TagFieldData::RealPlane3d(v) => { v.write(raw_struct, offset, endian); None }

        TagFieldData::RgbColor(c) => { write_u32(raw_struct, offset, c.0, endian); None }
        TagFieldData::ArgbColor(c) => { write_u32(raw_struct, offset, c.0, endian); None }
        TagFieldData::RealRgbColor(v) => { v.write(raw_struct, offset, endian); None }
        TagFieldData::RealArgbColor(v) => { v.write(raw_struct, offset, endian); None }
        TagFieldData::RealHsvColor(v) => { v.write(raw_struct, offset, endian); None }
        TagFieldData::RealAhsvColor(v) => { v.write(raw_struct, offset, endian); None }

        TagFieldData::ShortIntegerBounds(v) => { v.write(raw_struct, offset, endian); None }
        TagFieldData::AngleBounds(v) => { v.write(raw_struct, offset, endian); None }
        TagFieldData::RealBounds(v) => { v.write(raw_struct, offset, endian); None }
        TagFieldData::FractionBounds(v) => { v.write(raw_struct, offset, endian); None }

        TagFieldData::Custom(bytes) => {
            let size = bytes.len();
            raw_struct[offset..offset + size].copy_from_slice(bytes);
            None
        }

        // Sub-chunk leaves — produce a new TagSubChunkContent.
        TagFieldData::StringId(s) => Some(TagSubChunkContent::StringId(s.to_bytes())),
        TagFieldData::OldStringId(s) => Some(TagSubChunkContent::OldStringId(s.to_bytes())),
        TagFieldData::TagReference(r) => {
            Some(TagSubChunkContent::TagReference(r.to_bytes(endian)))
        }
        // Moved out above; kept so the match stays exhaustive.
        TagFieldData::Data(bytes) => Some(TagSubChunkContent::Data(TagPayload::Own(bytes.clone()))),
        TagFieldData::ApiInterop(i) => Some(TagSubChunkContent::ApiInterop(i.to_bytes())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A custom block index reads like a declared one, so the element labels,
    /// the string editors and the index targets accept both; another integer
    /// is no block index.
    #[test]
    fn block_index_reads_declared_and_custom_indices_alike() {
        assert_eq!(TagFieldData::ShortBlockIndex(3).block_index(), Some(3));
        assert_eq!(TagFieldData::CustomShortBlockIndex(3).block_index(), Some(3));
        assert_eq!(TagFieldData::CustomCharBlockIndex(-1).block_index(), Some(-1));
        assert_eq!(TagFieldData::CustomLongBlockIndex(70_000).block_index(), Some(70_000));
        assert_eq!(TagFieldData::ShortInteger(3).block_index(), None);
    }

    #[test]
    fn every_field_type_round_trips_through_its_names() {
        for row in FIELD_TYPES {
            let ty = row.ty;
            if ty == TagFieldType::Unknown {
                assert_eq!(TagFieldType::from_name(ty.name()), ty);
                continue;
            }
            assert_eq!(TagFieldType::from_name(ty.name()), ty, "{ty:?}");
            assert_eq!(TagFieldType::from_json_name(row.json), Some(ty), "{ty:?}");
            // A sub-chunk type never has an inline width, and an inline type's
            // width is its declared size.
            if let Some(width) = ty.inline_width() {
                assert!(!ty.needs_sub_chunk(), "{ty:?}");
                assert_eq!(width, ty.default_size() as usize, "{ty:?}");
            }
        }
        // Disagreeing cases: names no table knows.
        assert_eq!(TagFieldType::from_name("long_integer"), TagFieldType::Unknown);
        assert_eq!(TagFieldType::from_name("not a type"), TagFieldType::Unknown);
        assert_eq!(TagFieldType::from_json_name("long integer"), None);
        assert_eq!(TagFieldType::from_json_name(""), None);
        assert_eq!(TagFieldType::from_json_name("unknown"), None);
    }

    /// A long flags mask with bit 31 set printed negative in JSON while the
    /// byte and word masks and the text output are unsigned.
    #[test]
    fn long_flags_with_the_top_bit_set_are_unsigned_in_json() {
        let flags = TagFieldData::LongFlags { value: 1 << 31, names: Vec::new() };
        assert_eq!(flags.to_json()["value"], serde_json::json!(2_147_483_648u32));
        assert_eq!(TagFieldData::LongBlockFlags(u32::MAX).to_json(), serde_json::json!(u32::MAX));
    }

    /// serde_json writes a non-finite real as `null`, the same as an unset
    /// reference, so the bad value `check` looks for vanished from the JSON.
    #[test]
    fn non_finite_reals_are_named_in_json_rather_than_null() {
        assert_eq!(TagFieldData::Real(f32::NAN).to_json(), serde_json::json!("NaN"));
        assert_eq!(TagFieldData::Angle(f32::INFINITY).to_json(), serde_json::json!("inf"));
        let point = TagFieldData::RealPoint3d(math::RealPoint3d { x: 1.0, y: f32::NEG_INFINITY, z: 0.0 });
        assert_eq!(point.to_json(), serde_json::json!({ "x": 1.0, "y": "-inf", "z": 0.0 }));
    }

    /// Values compare by what they hold, payloads included, so a caller can
    /// tell two reads apart without formatting them.
    #[test]
    fn values_compare_by_their_contents() {
        assert_eq!(TagFieldData::Real(0.5), TagFieldData::Real(0.5));
        assert_ne!(TagFieldData::Real(0.5), TagFieldData::RealSlider(0.5));
        assert_eq!(
            TagFieldData::StringId(StringIdData { string: "a".to_owned() }),
            TagFieldData::StringId(StringIdData { string: "a".to_owned() })
        );
        assert_ne!(
            TagFieldData::StringId(StringIdData { string: "a".to_owned() }),
            TagFieldData::StringId(StringIdData { string: "b".to_owned() })
        );
        assert_ne!(
            TagFieldData::ShortEnum { value: 1, name: None },
            TagFieldData::ShortEnum { value: 2, name: None }
        );
    }

    #[test]
    fn values_become_json_numbers_and_objects_not_debug_text() {
        assert_eq!(TagFieldData::Real(0.5).to_json(), serde_json::json!(0.5));
        assert_eq!(
            TagFieldData::RealPoint3d(math::RealPoint3d { x: 1.0, y: 2.0, z: 3.0 }).to_json(),
            serde_json::json!({ "x": 1.0, "y": 2.0, "z": 3.0 })
        );
        assert_eq!(TagFieldData::ShortBlockIndex(-1).to_json(), serde_json::json!(-1));
        assert_eq!(
            TagFieldData::TagReference(TagReferenceData {
                group_tag_and_name: Some((u32::from_be_bytes(*b"bitm"), "a\\b".to_owned())),
            })
            .to_json(),
            serde_json::json!({ "group": "bitm", "path": "a\\b" })
        );
        assert_eq!(
            TagFieldData::TagReference(TagReferenceData { group_tag_and_name: None }).to_json(),
            serde_json::Value::Null
        );
    }

    #[test]
    fn a_full_width_string_keeps_its_terminator_and_whole_characters() {
        let mut dest = [0xAAu8; 32];
        encode_null_padded_string(&"x".repeat(40), &mut dest);
        assert_eq!(&dest[..31], "x".repeat(31).as_bytes());
        assert_eq!(dest[31], 0, "the last byte is the terminator");
        // A two-byte character straddling the cut is dropped, not split.
        let mut dest = [0xAAu8; 4];
        encode_null_padded_string("abé", &mut dest);
        assert_eq!(dest, [b'a', b'b', 0, 0]);
        assert_eq!(decode_null_padded_string(&dest), "ab");
        let mut dest = [0xAAu8; 8];
        encode_null_padded_string("short", &mut dest);
        assert_eq!(&dest, b"short\0\0\0");
    }

    /// A layout that declares a known type smaller than its wire width (a
    /// crafted or corrupt `field_types` table) reads as absent instead of
    /// slicing past the element.
    #[test]
    fn a_type_declared_narrower_than_its_wire_width_reads_as_absent() {
        let mut layout = TagLayout::from_json(crate::test_kits::definition("halo4_mcc/device_control.json")).unwrap();
        layout.field_types = vec![crate::tag_files::tag_group_layout::TagFieldTypeLayout { name_offset: 0, size: 4, needs_sub_chunk: 0 }];
        let raw = [0u8; 8];
        for field_type in [TagFieldType::String, TagFieldType::RealPoint3d, TagFieldType::RealQuaternion] {
            let field = TagFieldLayout { name_offset: 0, type_index: 0, definition: 0, field_type, offset: 0 };
            assert!(deserialize_field(&layout, &field, &raw, None, crate::io::Endian::Le).is_none(), "{field_type:?}");
        }
        layout.field_types[0].size = 0;
        let field = TagFieldLayout { name_offset: 0, type_index: 0, definition: 0, field_type: TagFieldType::Real, offset: 6 };
        assert!(deserialize_field(&layout, &field, &raw, None, crate::io::Endian::Le).is_none());
        // The real width still decodes.
        let field = TagFieldLayout { name_offset: 0, type_index: 0, definition: 0, field_type: TagFieldType::Real, offset: 4 };
        assert!(deserialize_field(&layout, &field, &raw, None, crate::io::Endian::Le).is_some());
    }

    /// Every field of every struct of a layout, read from a struct cut at
    /// every length, is the value it has in the whole struct while its bytes
    /// are all there and absent once they are not, and no cut panics. Both
    /// byte orders, and the option reader the same way.
    #[test]
    fn every_field_of_a_struct_cut_at_any_length_reads_whole_or_absent() {
        let mut checked = 0usize;
        for schema in ["halo3_mcc/scenario.json", "halo2_mcc/render_model.json"] {
            let layout = TagLayout::from_json(crate::test_kits::definition(schema)).unwrap();
            for struct_layout in &layout.struct_layouts {
                let size = struct_layout.size;
                let whole: Vec<u8> = (0..size).map(|i| (i as u8).wrapping_mul(37).wrapping_add(11)).collect();
                let fields = layout.fields[struct_layout.first_field_index as usize..]
                    .iter()
                    .take_while(|field| field.field_type != TagFieldType::Terminator);
                for field in fields {
                    for endian in [crate::io::Endian::Le, crate::io::Endian::Be] {
                        let full = format!("{:?}", deserialize_field(&layout, field, &whole, None, endian));
                        let option = read_option_value(&layout, field, &whole, endian);
                        number_agrees_with_value(&layout, field, &whole, endian);
                        for length in 0..=size {
                            let cut = &whole[..length];
                            let present = field_bytes_present(&layout, field, cut);
                            let read = deserialize_field(&layout, field, cut, None, endian);
                            if present {
                                assert_eq!(format!("{read:?}"), full, "{schema} {:?} at {length}", field.field_type);
                                assert_eq!(read_option_value(&layout, field, cut, endian), option);
                            } else {
                                assert!(read.is_none(), "{schema} {:?} at {length}", field.field_type);
                                assert_eq!(read_option_value(&layout, field, cut, endian), None);
                                assert_eq!(read_number(&layout, field, cut, endian), None);
                            }
                        }
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 1000, "{checked}");
    }

    /// The short read of a number and the whole value say the same: every
    /// integer-shaped type, every real, and nothing else.
    fn number_agrees_with_value(layout: &TagLayout, field: &TagFieldLayout, raw: &[u8], endian: Endian) {
        let number = read_number(layout, field, raw, endian);
        let (integer, real) = match deserialize_field(layout, field, raw, None, endian) {
            Some(
                TagFieldData::Real(value)
                | TagFieldData::RealSlider(value)
                | TagFieldData::RealFraction(value)
                | TagFieldData::Angle(value),
            ) => (None, Some(value.to_bits())),
            Some(value) => (value.int_any(), None),
            None => (None, None),
        };
        let (read_integer, read_real) = match number {
            Some(FieldNumber::Real(value) | FieldNumber::Angle(value)) => (None, Some(value.to_bits())),
            Some(FieldNumber::Wide(value)) => (Some(value), None),
            Some(FieldNumber::Integer(value) | FieldNumber::BlockIndex(value) | FieldNumber::Options(value)) => {
                (Some(i128::from(value)), None)
            }
            None => (None, None),
        };
        assert_eq!((read_integer, read_real), (integer, real), "{:?}", field.field_type);
    }

    /// The conversions of Sapien's type table (Reach 0x1409E0AC0): integer and
    /// real, integer and block index, and no others.
    #[test]
    fn a_number_converts_only_between_the_classes_sapien_converts() {
        use FieldNumber as N;
        assert_eq!(N::Integer(7).as_real(), Some(7.0));
        assert_eq!(N::Real(-2.75).as_integer(), Some(-2), "a real is cut, not rounded");
        assert_eq!(N::Integer(3).as_block_index(), Some(3));
        assert_eq!(N::BlockIndex(-1).as_integer(), Some(-1));
        assert_eq!(N::Wide(7).as_real(), None);
        assert_eq!(N::Wide(i128::from(u64::MAX)).as_integer(), Some(-1), "the bits stay");
        assert_eq!(N::Wide(7).as_block_index(), None);
        assert_eq!(N::Angle(1.0).as_integer(), None);
        assert_eq!(N::Angle(1.0).as_real(), Some(1.0));
        assert_eq!(N::BlockIndex(2).as_real(), None);
        assert_eq!(N::Options(2).as_real(), None);
        assert_eq!(N::Options(2).as_block_index(), None);
        assert_eq!(N::Real(2.0).as_block_index(), None);
    }

    #[test]
    fn stored_text_stops_at_the_first_nul_and_at_bytes_that_are_no_text() {
        assert_eq!(stored_text(b"objects\\x\\x\0\0"), "objects\\x\\x");
        assert_eq!(stored_text(b"no end"), "no end");
        assert_eq!(stored_text(b"\0left over"), "");
        assert_eq!(stored_text(b"caf\xe9 x"), "caf");
    }

    #[test]
    fn enum_and_flag_names_refuse_invalid_string_lists() {
        let mut layout = TagLayout::from_json(crate::test_kits::definition("halo4_mcc/device_control.json")).unwrap();
        layout.string_data = b"first\0second\0".to_vec();
        layout.string_offsets = vec![0, 6];
        let field = TagFieldLayout {
            name_offset: 0, type_index: 0, definition: 0,
            field_type: TagFieldType::LongFlags, offset: 0,
        };
        for (first, count) in [(u32::MAX, 2), (1, u32::MAX), (1, 2), (3, 1)] {
            layout.string_lists = vec![crate::tag_files::tag_group_layout::TagStringList { offset: 0, first, count }];
            assert!(resolve_flag_names(&layout, &field, 2, 32).is_empty());
            assert_eq!(resolve_enum_name(&layout, &field, 1), None);
            assert_eq!(find_option_index(&layout, &field, "second"), None);
            assert_eq!(field_option_names(&layout, &field).count(), 0);
        }
        layout.string_lists = vec![crate::tag_files::tag_group_layout::TagStringList { offset: 0, first: 0, count: 2 }];
        assert_eq!(resolve_flag_names(&layout, &field, 2, 32), vec![(1, "second".to_owned())]);
        assert_eq!(resolve_enum_name(&layout, &field, 1).as_deref(), Some("second"));
        assert_eq!(resolve_enum_name(&layout, &field, -1), None);
        assert_eq!(resolve_enum_name(&layout, &field, (1i64 << 32) + 1), None);
        assert_eq!(find_option_index(&layout, &field, "second"), Some(1));
        assert_eq!(field_option_names(&layout, &field).collect::<Vec<_>>(), ["first", "second"]);
    }

    /// A block-flags field's definition slot is a block index; read as a
    /// string-list index it names some unrelated enum's options, so the
    /// name lookups refuse it as the option list already did.
    #[test]
    fn a_block_flags_field_names_no_options_even_where_its_index_is_a_list() {
        let mut layout = TagLayout::from_json(crate::test_kits::definition("halo4_mcc/device_control.json")).unwrap();
        layout.string_data = b"first\0second\0".to_vec();
        layout.string_offsets = vec![0, 6];
        layout.string_lists = vec![crate::tag_files::tag_group_layout::TagStringList { offset: 0, first: 0, count: 2 }];
        let field = TagFieldLayout {
            name_offset: 0, type_index: 0, definition: 0,
            field_type: TagFieldType::WordBlockFlags, offset: 0,
        };
        assert_eq!(find_option_index(&layout, &field, "second"), None);
        assert_eq!(checked_string_list_offsets(&layout, &field), None);
        assert_eq!(field_option_names(&layout, &field).count(), 0);
    }

    /// A flag is found by its stored name or, failing that, by the name the
    /// editors show or its alias; two options answering one name match neither.
    #[test]
    fn flags_match_by_stored_then_shown_name() {
        let mut layout = TagLayout::from_json(crate::test_kits::definition("halo4_mcc/device_control.json")).unwrap();
        let options = [
            "plain",
            "with help#what it does",
            "hidden!",
            "twin#one",
            "twin#two",
            "a#x",
            "a",
            "first person{first person only}",
        ];
        layout.string_data = options.iter().flat_map(|name| name.bytes().chain([0])).collect();
        layout.string_offsets = options
            .iter()
            .scan(0, |at, name| {
                let offset = *at;
                *at += name.len() as u32 + 1;
                Some(offset)
            })
            .collect();
        layout.string_lists =
            vec![crate::tag_files::tag_group_layout::TagStringList { offset: 0, first: 0, count: options.len() as u32 }];
        let field = TagFieldLayout {
            name_offset: 0, type_index: 0, definition: 0,
            field_type: TagFieldType::LongFlags, offset: 0,
        };
        let bit = |name: &str| find_option_index(&layout, &field, name);
        assert_eq!(bit("plain"), Some(0));
        assert_eq!(bit("with help"), Some(1), "shown name, help left out");
        assert_eq!(bit("with help#what it does"), Some(1), "stored name still works");
        assert_eq!(bit("hidden"), Some(2), "a hidden option's `!` left out");
        assert_eq!(bit("twin"), None, "two options show `twin`");
        assert_eq!(bit("twin#two"), Some(4));
        assert_eq!(bit("a"), Some(6), "an exact stored name wins over another's shown name");
        assert_eq!(bit("first person"), Some(7));
        assert_eq!(bit("first person only"), Some(7), "the alias another game uses");
        assert_eq!(bit("missing"), None);
    }

    /// `with_int` keeps the variant and cuts the value to its width; `int_any`
    /// reads it back; `integer` takes only integers and block indices.
    #[test]
    fn integer_accessors_keep_the_variant_and_its_width() {
        use TagFieldData as D;
        let names = vec![(0u32, "a".to_owned())];
        let cases = [
            (D::CharInteger(0), -1i128, true),
            (D::ByteInteger(0), 255, true),
            (D::ShortInteger(0), -1, true),
            (D::WordInteger(0), 65535, true),
            (D::LongInteger(0), -1, true),
            (D::DwordInteger(0), 4294967295, true),
            (D::Int64Integer(0), -1, true),
            (D::QwordInteger(0), u64::MAX as i128, true),
            (D::CharBlockIndex(0), -1, true),
            (D::CustomCharBlockIndex(0), -1, true),
            (D::ShortBlockIndex(0), -1, true),
            (D::CustomShortBlockIndex(0), -1, true),
            (D::LongBlockIndex(0), -1, true),
            (D::CustomLongBlockIndex(0), -1, true),
            (D::CharEnum { value: 0, name: Some("x".into()) }, -1, false),
            (D::ShortEnum { value: 0, name: None }, -1, false),
            (D::LongEnum { value: 0, name: None }, -1, false),
            (D::ByteFlags { value: 0, names: names.clone() }, 255, false),
            (D::WordFlags { value: 0, names: names.clone() }, 65535, false),
            (D::LongFlags { value: 0, names: names.clone() }, i128::from(u32::MAX), false),
            (D::ByteBlockFlags(0), 255, false),
            (D::WordBlockFlags(0), 65535, false),
            (D::LongBlockFlags(0), i128::from(u32::MAX), false),
        ];
        for (original, expected, is_integer) in cases {
            let written = original.with_int(-1).expect("integer-shaped");
            assert_eq!(std::mem::discriminant(&written), std::mem::discriminant(&original));
            assert_eq!(written.int_any(), Some(expected), "{written:?}");
            assert_eq!(written.integer().is_some(), is_integer, "{written:?}");
        }
        // An enum's name is re-resolved on read; flags keep theirs.
        assert!(matches!(D::CharEnum { value: 1, name: Some("x".into()) }.with_int(2),
            Some(D::CharEnum { value: 2, name: None })));
        assert!(matches!(D::ByteFlags { value: 1, names: names.clone() }.with_int(3),
            Some(D::ByteFlags { value: 3, names: n }) if n == names));
        assert!(D::Real(1.0).with_int(1).is_none());
        assert_eq!(D::Real(1.0).int_any(), None);
    }

    // A tag_reference's group FOURCC must survive a read -> edit -> write
    // round-trip in the file's wire endian. Halo CE tags are big-endian and
    // store the group forward on disk (`mod2`); serializing it little-endian
    // reversed it to `2dom` on the first edit, corrupting the tag and breaking
    // reverse-dependency lookups. H2 / modern tags are little-endian.
    #[test]
    fn tag_reference_group_round_trips_in_both_endians() {
        let mode = u32::from_be_bytes(*b"mod2");
        for (endian, on_disk_group) in
            [(Endian::Be, *b"mod2"), (Endian::Le, *b"2dom")]
        {
            // On-disk payload: group (in wire endian) + NUL-terminated path.
            let mut payload = on_disk_group.to_vec();
            payload.extend_from_slice(b"weapons\\pistol\\pistol\0");

            let parsed = TagReferenceData::from_bytes(&payload, endian);
            let (group, name) = parsed.group_tag_and_name.clone().expect("resolved");
            assert_eq!(group, mode, "group must decode to logical `mod2` ({endian:?})");
            assert_eq!(name, "weapons\\pistol\\pistol");

            // Re-serializing must reproduce the original on-disk bytes exactly.
            assert_eq!(parsed.to_bytes(endian), payload, "byte-exact round-trip ({endian:?})");
        }
    }
}

