//! Façade API — concept-oriented access on top of the structural
//! types in [`crate::tag_files::tag_data`] / [`crate::tag_files::tag_group_layout`] / `path`.
//!
//! Entry points are reached from [`crate::TagFile`]:
//! [`TagFile::root`][crate::TagFile::root] /
//! [`root_mut`][crate::TagFile::root_mut] for the main payload,
//! plus the optional-stream accessors
//! ([`dependency_list`][crate::TagFile::dependency_list],
//! [`import_info`][crate::TagFile::import_info],
//! [`asset_depot_storage`][crate::TagFile::asset_depot_storage]).
//!
//! From there callers walk the tree via [`TagStruct`] / [`TagField`]
//! / [`TagBlock`] / [`TagArray`] (and their `*Mut` counterparts),
//! reach values via [`TagField::value`], and mutate via
//! [`TagFieldMut::set`] / [`TagBlockMut`]'s element editors. Every
//! borrow is split-borrow safe — there's no `RefCell` or other
//! interior mutability anywhere.
//!
//! ## Examples
//!
//! ```no_run
//! use blam_tags_core::{TagFieldData, TagFile};
//!
//! let mut tag = TagFile::read("masterchief.biped").unwrap();
//!
//! // Read a field by `/`-separated path.
//! let field = tag.root().field_path("jump velocity").unwrap();
//! if let Some(TagFieldData::Real(v)) = field.value() {
//!     println!("jump velocity = {v}");
//! }
//!
//! // Toggle a flag bit by name.
//! tag.root_mut()
//!     .field_path_mut("unit/flags").unwrap()
//!     .flag_mut("has_hull").unwrap()
//!     .toggle().unwrap();
//!
//! // Delete element 3 of a block.
//! tag.root_mut()
//!     .field_path_mut("seats").unwrap()
//!     .as_block_mut().unwrap()
//!     .delete_element(3).unwrap();
//! ```
//!
//! The instance layer sits here too, as in the tools' `tag_groups.cpp`:
//! [`tag_instances`] is the instance table.
//!
//! The views' fields are open to the rest of [`crate::tag_files`]: a plan
//! ([`crate::tag_files::read_plan`]) and a skim
//! ([`crate::tag_files::tag_skim`]) read a tag's rows through the same views
//! and add methods to them.

pub mod tag_instances;
mod tag_struct_reads;

pub use tag_struct_reads::TagReferenceAt;
#[cfg(any(test, feature = "test-kits"))]
pub use tag_struct_reads::flag_reads;

use std::sync::Arc;

use crate::tag_files::tag_data::{
    TagBlockData, TagBlockElements, TagResourceChunk, TagStructData, TagSubChunkContent,
    TagSubChunkEntry,
};
use crate::io::Endian;
use crate::tag_files::tag_field_resolve::{find_field, sub_chunk, sub_chunk_mut};
use crate::tag_files::tag_fields::{
    deserialize_field, field_option_names, find_option_index, FieldNumber, TagFieldData, TagFieldType,
};
use crate::tag_files::single_tag_file::TagFile;
use crate::tag_files::tag_group_layout::{TagFieldLayout, TagLayout};
use crate::tag_files::tag_payload::TagPayload;
use crate::tag_files::tag_skim::TagOrigin;

//================================================================================
// Tag-level entry points
//================================================================================

impl TagFile {
    /// What kind of tag this is — group tag and group version.
    pub fn group(&self) -> TagGroup {
        TagGroup {
            tag: self.header.group_tag,
            version: self.header.group_version,
        }
    }

    /// The tag's root element — the first (and only) element of the
    /// `tag!` stream's root block.
    pub fn root(&self) -> TagStruct<'_> {
        stream_root(self.main_stream()).expect("tag has no root element")
    }

    /// Mutable counterpart of [`TagFile::root`].
    pub fn root_mut(&mut self) -> TagStructMut<'_> {
        stream_root_mut(self.main_stream_mut()).expect("tag has no root element")
    }
}

/// The root element of any of a tag's streams: the main one, or a side
/// stream ([`TagFile::dependency_list`] and its siblings).
pub(crate) fn stream_root(stream: &crate::tag_files::tag_group_stream_runtime::TagStream) -> Option<TagStruct<'_>> {
    let layout = &stream.layout;
    let block = &stream.data;
    let struct_data = block.elements.first()?;
    Some(TagStruct {
        layout,
        struct_data,
        struct_raw: row_bytes(block.raw_data.as_slice(), block.element_size(layout), 0),
        endian: block.endian,
        origin: None,
    })
}

/// Mutable counterpart of [`stream_root`].
pub(crate) fn stream_root_mut(
    stream: &mut crate::tag_files::tag_group_stream_runtime::TagStream,
) -> Option<TagStructMut<'_>> {
    let layout = &stream.layout;
    let block = &mut stream.data;
    let endian = block.endian;

    // Resolve the on-disk element size up front (shared borrow) so we can
    // disjoint-split `block` into its `elements`/`raw_data` fields below.
    // Must use the authoritative `raw_data / count` size, not the schema's
    // latest struct size — versioned classic root structs (e.g. H2
    // masterchief.shader = 120 bytes vs latest 128) are smaller/larger than
    // the schema, and slicing by the schema size overruns `raw_data`.
    let size = block.element_size(layout);

    let struct_data = block.elements.first_mut()?;
    let struct_raw = &mut block.raw_data.to_mut()[0..size];
    Some(TagStructMut { layout, struct_data, struct_raw, endian })
}

/// The bytes of row `index` of `rows`, each `size` bytes long. Empty for
/// a payload that was passed over ([`TagBlock::is_read`]), so its rows read as
/// elements without fields.
fn row_bytes(rows: &[u8], size: usize, index: usize) -> &[u8] {
    let start = index * size;
    rows.get(start..start + size).unwrap_or(&[])
}

/// What kind of tag this is: the 4-byte group tag (e.g. `b"scnr"`)
/// plus its group version. For the authoring-toolset build, format
/// version, and checksum, read [`crate::tag_files::single_tag_file::TagFileHeader`]
/// directly via `tag.header`.
///
/// Use [`crate::tag_files::tag_fields::format_group_tag`] to render `tag` as ASCII.
#[derive(Debug, Clone, Copy)]
pub struct TagGroup {
    /// BE-packed 4-byte group tag — same representation as on disk.
    pub tag: u32,
    pub version: u32,
}

//================================================================================
// Read-side: TagStruct / TagField and their typed views
//================================================================================

/// A struct instance — the unit that fields hang off of. The root
/// element, a block's element, an array's element, and a nested
/// struct field all map to this same type.
///
/// Cheap to copy (a few references); pass by value freely.
#[derive(Clone, Copy)]
pub struct TagStruct<'a> {
    pub(in crate::tag_files) layout: &'a TagLayout,
    pub(in crate::tag_files) struct_data: &'a TagStructData,
    pub(in crate::tag_files) struct_raw: &'a [u8],
    /// Source byte order of `struct_raw` — propagated from the owning
    /// [`TagBlockData::endian`] at construction. Forwarded to every
    /// nested walker so primitive field reads dispatch correctly on
    /// X360 (BE) tags.
    pub(in crate::tag_files) endian: Endian,
    /// The skim it was reached from ([`TagSkim::root`](crate::tag_files::tag_skim::TagSkim::root)),
    /// `None` in a tag that is simply held. Every view below carries it on:
    /// [`TagField::data_at`] needs it.
    pub(in crate::tag_files) origin: Option<&'a TagOrigin>,
}

impl<'a> TagStruct<'a> {
    /// A view of the same struct type over somebody else's bytes.
    ///
    /// For reading a struct that is not part of a tag's chunk tree -- a
    /// monolithic build's control data holds the engine's own memory image,
    /// where the bytes are the schema's struct laid out in the source's byte
    /// order (`endian`) and every pointer is an address rather than a
    /// sub-chunk. Fields that live in the bytes read normally. Fields that
    /// would need a sub-chunk still read *this* struct's sub-chunks, not
    /// anything in `raw`: in that image they are somewhere else entirely, so
    /// a caller reads only the fields that live in the bytes through the view.
    pub fn over_raw(&self, raw: &'a [u8], endian: Endian) -> TagStruct<'a> {
        TagStruct {
            layout: self.layout,
            struct_data: self.struct_data,
            struct_raw: raw,
            endian,
            origin: self.origin,
        }
    }

    /// The schema side of this instance — the struct definition it
    /// conforms to. Bridges to the [`crate::tag_files::tag_group_definitions`] facade.
    pub fn definition(&self) -> crate::TagStructDefinition<'a> {
        crate::TagStructDefinition::new(self.layout, self.struct_data.struct_index as usize)
    }

    /// The struct type's display name (e.g. `"biped"`).
    pub fn name(&self) -> &'a str {
        let definition = &self.layout.struct_layouts[self.struct_data.struct_index as usize];
        self.layout.get_string(definition.name_offset).unwrap_or("")
    }

    /// Size in bytes of one instance of this struct.
    pub fn size(&self) -> usize {
        self.layout.struct_layouts[self.struct_data.struct_index as usize].size
    }

    /// The actual on-disk bytes backing this struct instance. May be
    /// SHORTER than [`Self::size`] for a truncated (clamped) element —
    /// callers reading fields near the tail must tolerate that.
    pub fn raw(&self) -> &'a [u8] {
        self.struct_raw
    }

    /// Walk the struct's fields in declaration order. Skips padding,
    /// explanations, terminators, and unknown types.
    pub fn fields(&self) -> impl Iterator<Item = TagField<'a>> + 'a {
        let owner = *self;
        let layout = owner.layout;
        let start = layout.struct_layouts[owner.struct_data.struct_index as usize].first_field_index as usize;
        (start..)
            .take_while(move |&i| layout.fields[i].field_type != TagFieldType::Terminator)
            .filter(move |&i| !layout.fields[i].field_type.is_hidden())
            .map(move |i| owner.field_view(i))
    }

    /// What identifies this struct's layout for as long as the tag lives: the
    /// layout it was read with and the struct's index in it. Every instance of
    /// one struct in one tag shares it, so per-layout work (binding field
    /// names, say) can be done once and reused.
    pub fn layout_key(&self) -> (usize, u32) {
        (self.layout as *const TagLayout as usize, self.struct_data.struct_index)
    }

    /// The field at `field_index` in the layout's field table: an index
    /// taken from a field of this struct's layout ([`TagField::field_index`]),
    /// as a binder that resolved it once reuses it for every instance.
    pub fn field_by_index(&self, field_index: usize) -> Option<TagField<'a>> {
        (field_index < self.layout.fields.len()).then(|| self.field_view(field_index))
    }

    /// The view of field `field_index` of the layout's field table, which
    /// must be one of this struct's.
    fn field_view(&self, field_index: usize) -> TagField<'a> {
        let TagStruct { layout, struct_data, struct_raw, endian, origin } = *self;
        TagField { layout, struct_data, struct_raw, field_index, endian, origin }
    }

    /// Walk every field, including padding / skip / explanation /
    /// unknown fields. Intended for layout investigation tooling
    /// (e.g. `inspect --all`). Normal consumers should use
    /// [`TagStruct::fields`] which filters these out.
    pub fn fields_all(&self) -> impl Iterator<Item = TagField<'a>> + 'a {
        let owner = *self;
        let layout = owner.layout;
        let start = layout.struct_layouts[owner.struct_data.struct_index as usize].first_field_index as usize;
        (start..)
            .take_while(move |&i| layout.fields[i].field_type != TagFieldType::Terminator)
            .map(move |i| owner.field_view(i))
    }

    /// User-addressable field names in declaration order. Mirrors
    /// `TagStructData::field_names` — used by the CLI's "did you
    /// mean?" path.
    pub fn field_names(&self) -> impl Iterator<Item = &'a str> + 'a {
        self.struct_data.field_names(self.layout)
    }

    /// Resolve a single field by name (case-sensitive, no path
    /// descent). Use [`TagStruct::field_path`] for paths like
    /// `"unit/seats[0]/flags"`.
    pub fn field(&self, name: &str) -> Option<TagField<'a>> {
        let field_index = find_field(self.layout, self.struct_data, name)?;
        Some(self.field_view(field_index))
    }

    /// The first field whose clean name ([`crate::tag_files::tag_field_names::clean_field_name`])
    /// equals `clean` ignoring ASCII letter case, for a caller that knows a
    /// field by its shown name in any case. [`Self::field`] matches the clean
    /// name exactly. Allocates nothing for a name without `/`.
    pub fn field_ci(&self, clean: &str) -> Option<TagField<'a>> {
        self.fields().find(|field| {
            let name = field.name();
            !name.is_empty() && crate::tag_files::tag_field_names::clean_field_name(name).eq_ignore_ascii_case(clean)
        })
    }

    /// The first field whose clean name contains `needle` ignoring ASCII
    /// letter case. An empty `needle` names the first field with a name.
    pub fn field_containing(&self, needle: &str) -> Option<TagField<'a>> {
        self.fields().find(|field| {
            let name = field.name();
            !name.is_empty()
                && crate::tag_files::tag_field_names::contains_ignore_ascii_case(
                    &crate::tag_files::tag_field_names::clean_field_name(name),
                    needle,
                )
        })
    }

    /// The first block field whose clean name contains `needle` ignoring
    /// ASCII letter case: [`Self::field_containing`] over block fields only,
    /// so a non-block field whose name also contains `needle` is passed over.
    pub fn block_containing(&self, needle: &str) -> Option<TagBlock<'a>> {
        self.fields().find_map(|field| {
            let name = field.name();
            let matches = !name.is_empty()
                && crate::tag_files::tag_field_names::contains_ignore_ascii_case(
                    &crate::tag_files::tag_field_names::clean_field_name(name),
                    needle,
                );
            if matches { field.as_block() } else { None }
        })
    }

    /// Walk `path` treating every `/`-separated segment as an
    /// intermediate descent into a struct / block element / array
    /// element — like [`TagStruct::field_path`] but with no
    /// "terminal field lookup" step. Returns the struct at the end
    /// of the walk.
    ///
    /// Use this when you want to reach a struct itself (e.g. to walk
    /// everything underneath it), not a specific field. Paths like
    /// `"unit/seats[2]/variants[0]"` land inside the 0th variant of
    /// the 2nd seat.
    pub fn descend(&self, path: &str) -> Option<TagStruct<'a>> {
        let (struct_data, struct_raw) = crate::tag_files::tag_field_resolve::descend_from_struct(
            self.layout, self.struct_data, self.struct_raw, path,
        )?;
        Some(TagStruct { struct_data, struct_raw, ..*self })
    }

    /// Resolve a `/`-separated field path. Accepts optional
    /// `Type:name` filter and `[N]` block/array index per segment —
    /// same grammar as `crate::tag_files::tag_field_resolve::lookup_from_struct`, documented on
    /// the `crate::tag_files::tag_field_resolve` module.
    pub fn field_path(&self, path: &str) -> Option<TagField<'a>> {
        let cursor = crate::tag_files::tag_field_resolve::lookup_from_struct(
            self.layout, self.struct_data, self.struct_raw, path,
        )?;
        Some(self.field_at_cursor(&cursor))
    }

    /// The field a path walk from this struct ended at.
    fn field_at_cursor(&self, cursor: &crate::tag_files::tag_field_resolve::TagFieldCursor<'a>) -> TagField<'a> {
        TagStruct { struct_data: cursor.struct_data, struct_raw: cursor.struct_raw, ..*self }
            .field_view(cursor.field_index)
    }

    /// Resolve a structured [`crate::TagFieldPath`] to a field. Equivalent to
    /// rendering it and calling [`field_path`](Self::field_path).
    pub fn field_path_at(&self, path: &crate::TagFieldPath) -> Option<TagField<'a>> {
        self.field_path(&path.to_string())
    }

    /// Descend a structured [`crate::TagFieldPath`] to a nested struct.
    pub fn descend_path(&self, path: &crate::TagFieldPath) -> Option<TagStruct<'a>> {
        self.descend(&path.to_string())
    }

    // ---- typed field readers ----
    //
    // Convenience accessors for the common "look up a field by name,
    // pattern-match its value to a typed shape" pattern. Walkers in
    // jms / ass / animation / bitmap reach for these constantly.

    /// Read any integer-shaped field as `i128`. Accepts every
    /// integer-like `TagFieldData` variant (signed/unsigned 8/16/32/
    /// 64-bit integers, block indices, custom block indices, enums,
    /// flags). Returns `None` if the field is missing or not
    /// integer-shaped.
    ///
    /// `i128` is wide enough to losslessly hold every variant —
    /// notably `QwordInteger(u64)` would wrap to negative under `i64`.
    pub fn read_int_any(&self, name: &str) -> Option<i128> {
        self.field(name)?.stored_integer()
    }

    /// Read a real-shaped field as `f32`. Accepts `Real`,
    /// `RealFraction`, `RealSlider`, and `Angle` — every shape that
    /// stores a single 32-bit float.
    pub fn read_real(&self, name: &str) -> Option<f32> {
        match self.field(name)?.number()? {
            FieldNumber::Real(value) | FieldNumber::Angle(value) => Some(value),
            FieldNumber::Integer(_) | FieldNumber::Wide(_) | FieldNumber::BlockIndex(_) | FieldNumber::Options(_) => None,
        }
    }

    /// Read a `long_string` (256-byte fixed-length null-terminated)
    /// field. Returns `None` for missing fields or non-long-string
    /// values. An empty string maps to `Some("")` so callers can
    /// distinguish "field absent" (None) from "field present, empty".
    pub fn read_long_string(&self, name: &str) -> Option<String> {
        match self.field(name)?.value()? {
            TagFieldData::LongString(s) => Some(s),
            _ => None,
        }
    }

    /// Read a fixed-length `string` (32-byte null-terminated) field —
    /// e.g. the `name` field on a scenario `object names` entry. Also
    /// accepts `long_string` for convenience. Returns `None` for missing
    /// fields or non-string values; an empty string maps to `Some("")`
    /// so callers can distinguish absent (None) from present-but-empty.
    pub fn read_string(&self, name: &str) -> Option<String> {
        match self.field(name)?.value()? {
            TagFieldData::String(s) | TagFieldData::LongString(s) => Some(s),
            _ => None,
        }
    }

    /// Read a `string_id` (or legacy `old_string_id`) field's resolved
    /// string. Returns `None` for missing fields, non-string-id values,
    /// or empty strings.
    pub fn read_string_id(&self, name: &str) -> Option<String> {
        match self.field(name)?.value()? {
            TagFieldData::StringId(sid) | TagFieldData::OldStringId(sid) =>
                Some(sid.string).filter(|s| !s.is_empty()),
            _ => None,
        }
    }

    /// Read an enum field's resolved variant name regardless of width
    /// (`char_enum` / `short_enum` / `long_enum` all map the same way).
    pub fn read_enum_name(&self, name: &str) -> Option<String> {
        self.field(name)?.enum_option().map(str::to_owned)
    }

    /// An enum field's option as the editors show it
    /// ([`crate::tag_files::tag_field_names::option_display_name`]), for code that reads
    /// an option by name: `read_enum_option("coordinate system").as_deref()
    /// == Some("world")`. [`Self::read_enum_name`] keeps the stored name.
    pub fn read_enum_option(&self, name: &str) -> Option<String> {
        let stored = self.field(name)?.enum_option()?;
        Some(crate::tag_files::tag_field_names::option_display_name(stored).into_owned())
    }

    /// Read the resolved `(bit, name)` pairs of the set bits of a flags
    /// field, regardless of width. `None` if the field is missing or
    /// isn't a (non-block) flags field.
    pub fn read_flag_names(&self, name: &str) -> Option<Vec<(u32, String)>> {
        let field = self.field(name)?;
        field.flag_bits()?;
        Some(field.flag_names().map(|(bit, name)| (bit, name.to_owned())).collect())
    }

    /// An enum field, resolved by its stored option NAME into `T`: `None`
    /// when the field is absent or not an enum, else
    /// [`EnumRead::Known`](crate::typed_enums::EnumRead::Known) or, for a
    /// value past the end of the tag's option list or an option `T` has no
    /// variant for, [`EnumRead::Unknown`](crate::typed_enums::EnumRead::Unknown)
    /// with what was stored. Never panics: both are facts about a file (the
    /// audit's E01c-02 measured 2,817 of the six kits' 49,392 bitmaps with
    /// one), and the caller decides what they mean.
    pub fn enum_value<T, U>(&self, name: &str) -> Option<crate::typed_enums::EnumRead<T, U>>
    where
        T: crate::typed_enums::SchemaEnum,
        U: crate::typed_enums::TagInt,
    {
        let field = self.field(name)?;
        let raw = field.enum_index()?;
        Some(crate::typed_enums::EnumRead::resolve(i128::from(raw), field.enum_option()))
    }

    /// [`Self::enum_value`], with an absent field and an unknown value both
    /// read as `T`'s `#[default]`, for a reader that has nothing better to
    /// do with either. The default cannot be told from a real value
    /// afterwards; a caller that can report the difference uses
    /// [`Self::enum_value`].
    pub fn enum_or_default<T, U>(&self, name: &str) -> crate::typed_enums::Enum<T, U>
    where
        T: crate::typed_enums::SchemaEnum + Default,
        U: crate::typed_enums::TagInt,
    {
        self.enum_value(name).map(crate::typed_enums::EnumRead::or_default).unwrap_or_default()
    }

    /// A flags field, each set bit resolved by its stored NAME into `T`'s
    /// canonical bit; `None` when the field is absent or not a flags field.
    /// A set bit past the tag's option list, one whose name `T` has no
    /// variant for, and one past `U`'s width are dropped.
    pub fn flags_named<T, U>(&self, name: &str) -> Option<crate::typed_enums::Flags<T, U>>
    where
        T: crate::typed_enums::SchemaEnum,
        U: crate::typed_enums::TagInt,
    {
        let field = self.field(name)?;
        field.flag_bits()?;
        Some(crate::typed_enums::Flags::resolve(field.flag_names().map(|(_, name)| name)))
    }

    /// Read a `tag_reference` field's relative path. Returns `None`
    /// for missing fields, non-reference values, or null/empty refs.
    pub fn read_tag_ref_path(&self, name: &str) -> Option<String> {
        match self.field(name)?.value()? {
            TagFieldData::TagReference(r) => r.group_tag_and_name.map(|(_, p)| p),
            _ => None,
        }
    }

    /// Read a `tag_reference` field's `(group_tag, relative_path)` pair.
    /// Returns `None` for missing fields, non-reference values, or
    /// null/empty refs. Used when the caller needs the FOURCC group
    /// tag to determine the on-disk file extension (e.g. `rmsh` →
    /// `.shader`, `rmtr` → `.shader_terrain`).
    pub fn read_tag_ref_with_group(&self, name: &str) -> Option<(u32, String)> {
        match self.field(name)?.value()? {
            TagFieldData::TagReference(r) => r.group_tag_and_name,
            _ => None,
        }
    }

    /// Read a `real_quaternion` field. Returns
    /// [`crate::math::RealQuaternion::IDENTITY`] when the field is *missing* (not
    /// present in this struct), and the same when it is present with another
    /// type: a tag's own layout decides field types, and an older one can
    /// give the name to a different type.
    pub fn read_quat(&self, name: &str) -> crate::math::RealQuaternion {
        self.read_math(name, crate::math::RealQuaternion::IDENTITY, |data| match data {
            TagFieldData::RealQuaternion(q) => Some(q),
            _ => None,
        })
    }

    /// Read a `real_point_3d` field. Returns [`crate::math::RealPoint3d::ZERO`]
    /// when the field is missing or has another math type — for `real_vector_3d`
    /// use [`Self::read_vec3`].
    pub fn read_point3d(&self, name: &str) -> crate::math::RealPoint3d {
        self.read_math(name, crate::math::RealPoint3d::ZERO, |data| match data {
            TagFieldData::RealPoint3d(p) => Some(p),
            _ => None,
        })
    }

    /// Read a `real_vector_3d` field. Returns [`crate::math::RealVector3d::ZERO`]
    /// when the field is missing. A field of another type reads as missing — see
    /// [`Self::read_point3d`].
    pub fn read_vec3(&self, name: &str) -> crate::math::RealVector3d {
        self.read_math(name, crate::math::RealVector3d::ZERO, |data| match data {
            TagFieldData::RealVector3d(v) => Some(v),
            _ => None,
        })
    }

    /// Read a `real_point_2d` field. Returns [`crate::math::RealPoint2d::ZERO`]
    /// when the field is missing. A field of another type reads as missing.
    pub fn read_point2d(&self, name: &str) -> crate::math::RealPoint2d {
        self.read_math(name, crate::math::RealPoint2d::ZERO, |data| match data {
            TagFieldData::RealPoint2d(p) => Some(p),
            _ => None,
        })
    }

    /// Read a `real_vector_2d` field. Returns the default (zero) when
    /// missing. A field of another type reads as missing.
    pub fn read_vec2(&self, name: &str) -> crate::math::RealVector2d {
        self.read_math(name, crate::math::RealVector2d::default(), |data| match data {
            TagFieldData::RealVector2d(v) => Some(v),
            _ => None,
        })
    }

    /// Read a `real_plane_3d` field. Returns the default (zero
    /// normal, zero offset) when missing. A field of another type reads as missing.
    pub fn read_plane3d(&self, name: &str) -> crate::math::RealPlane3d {
        self.read_math(name, crate::math::RealPlane3d::default(), |data| match data {
            TagFieldData::RealPlane3d(p) => Some(p),
            _ => None,
        })
    }

    /// Read a `real_rgb_color` field. Returns the default (all
    /// zeros) when missing. A field of another type reads as missing.
    pub fn read_rgb(&self, name: &str) -> crate::math::RealRgbColor {
        self.read_math(name, crate::math::RealRgbColor::default(), |data| match data {
            TagFieldData::RealRgbColor(c) => Some(c),
            _ => None,
        })
    }

    /// Read a `real_bounds` field. Returns the default (`lower = 0`,
    /// `upper = 0`) when missing. A field of another type reads as missing.
    pub fn read_real_bounds(&self, name: &str) -> crate::math::RealBounds {
        self.read_math(name, crate::math::RealBounds::default(), |data| match data {
            TagFieldData::RealBounds(b) => Some(b),
            _ => None,
        })
    }

    /// Read a `short_integer_bounds` field. Returns the default
    /// (`lower = 0`, `upper = 0`) when missing. A field of another type reads as missing.
    pub fn read_short_bounds(&self, name: &str) -> crate::math::ShortBounds {
        self.read_math(name, crate::math::ShortBounds::default(), |data| match data {
            TagFieldData::ShortIntegerBounds(b) => Some(b),
            _ => None,
        })
    }

    /// Read a `fraction_bounds` field (two `[0,1]`-range floats).
    /// Returns the default (zero bounds) when missing. A field of another type reads as missing.
    pub fn read_fraction_bounds(&self, name: &str) -> crate::math::FractionBounds {
        self.read_math(name, crate::math::FractionBounds::default(), |data| match data {
            TagFieldData::FractionBounds(b) => Some(b),
            _ => None,
        })
    }

    /// Read an `angle_bounds` field (two radian-angle floats).
    /// Returns the default (zero bounds) when missing. A field of another type reads as missing.
    pub fn read_angle_bounds(&self, name: &str) -> crate::math::AngleBounds {
        self.read_math(name, crate::math::AngleBounds::default(), |data| match data {
            TagFieldData::AngleBounds(b) => Some(b),
            _ => None,
        })
    }

    /// Read a `real_euler_angles_3d` field (yaw/pitch/roll in radians
    /// per Halo convention). Returns the default (all zeros) when
    /// missing. A field of another type reads as missing.
    pub fn read_euler3d(&self, name: &str) -> crate::math::RealEulerAngles3d {
        self.read_math(name, crate::math::RealEulerAngles3d::default(), |data| match data {
            TagFieldData::RealEulerAngles3d(a) => Some(a),
            _ => None,
        })
    }

    /// Read a `real_euler_angles_2d` field (yaw/pitch in radians).
    /// Returns the default (zeros) when missing. A field of another type reads as missing.
    pub fn read_euler2d(&self, name: &str) -> crate::math::RealEulerAngles2d {
        self.read_math(name, crate::math::RealEulerAngles2d::default(), |data| match data {
            TagFieldData::RealEulerAngles2d(a) => Some(a),
            _ => None,
        })
    }

    /// The shared body of the typed math readers: the field's value when
    /// `pick` accepts it, else `fallback`.
    ///
    /// A named field that exists with a different type than the reader asks
    /// for reads as `fallback` too, not a panic: for an MCC tag the field
    /// types come from the tag's own `blay`, so a tag saved under an older
    /// layout where a field of the same name had another type is data, and a
    /// panic here takes a preview or an extraction down with it. The value
    /// read is the same one a tag without the field gets.
    fn read_math<T>(&self, name: &str, fallback: T, pick: impl FnOnce(TagFieldData) -> Option<T>) -> T {
        self.field(name).and_then(|f| f.value()).and_then(pick).unwrap_or(fallback)
    }

    /// Read a block-index field as `i16` with `-1` (none) default.
    /// Convenience for walkers that treat all block-index widths as
    /// 16-bit "index or sentinel."
    pub fn read_block_index(&self, name: &str) -> i16 {
        self.read_int_any(name).map(|v| v as i16).unwrap_or(-1)
    }
}

/// A resolved field within a [`TagStruct`]. Carries the field's
/// schema, current value (for scalar fields), and — for container
/// fields — a way to step into the sub-tree without ever touching
/// `sub_chunks` directly.
///
/// Cheap to copy; pass by value freely.
#[derive(Clone, Copy)]
pub struct TagField<'a> {
    pub(in crate::tag_files) layout: &'a TagLayout,
    pub(in crate::tag_files) struct_data: &'a TagStructData,
    pub(in crate::tag_files) struct_raw: &'a [u8],
    pub(in crate::tag_files) field_index: usize,
    pub(in crate::tag_files) endian: Endian,
    /// See [`TagStruct`]'s.
    pub(in crate::tag_files) origin: Option<&'a TagOrigin>,
}

impl<'a> TagField<'a> {
    /// This field's index in its layout's field table: stable for every
    /// instance of its struct, for [`TagStruct::field_by_index`].
    pub fn field_index(&self) -> usize {
        self.field_index
    }

    /// What identifies this field's definition for as long as the tag lives:
    /// its layout and its index there, shared by every instance of its struct.
    pub fn layout_key(&self) -> (usize, usize) {
        (self.layout as *const TagLayout as usize, self.field_index)
    }

    /// The schema side of this field — its definition in the layout.
    /// Bridges to the [`crate::tag_files::tag_group_definitions`] facade.
    pub fn definition(&self) -> crate::TagFieldDefinition<'a> {
        crate::TagFieldDefinition::new(self.layout, self.field_index)
    }

    /// The definition of the struct this field belongs to. Schema markup such
    /// as `*` and `!` describes one struct's field, so a lookup keyed by the
    /// field's name alone needs this to say which struct it means.
    pub fn parent_definition(&self) -> crate::TagStructDefinition<'a> {
        crate::TagStructDefinition::new(self.layout, self.struct_data.struct_index as usize)
    }

    /// The field's 0-based ordinal position among its containing struct's
    /// direct fields (`field_index - first_field_index`). This is a stable,
    /// unambiguous positional identity — pass it as the `#N` token in a field
    /// path (`name#N`) to target this exact field even when siblings share its
    /// name/type (Foundation-style `tagFields[fieldIndex]` addressing).
    ///
    /// Padding, skips and explanations count. So this is not the position
    /// [`TagStructMut::field_at_mut`] takes, which counts only the fields
    /// [`TagStruct::fields`] yields.
    pub fn ordinal(&self) -> usize {
        let first =
            self.layout.struct_layouts[self.struct_data.struct_index as usize].first_field_index;
        self.field_index - first as usize
    }

    /// The field's **raw** name as stored in the layout, markup and all
    /// (e.g. `"ambient color:[0,255]"`, `"shader flags*"`). For the bare
    /// addressable name use [`clean_name`](Self::clean_name); for the name to
    /// show a user use [`display_name`](Self::display_name).
    pub fn name(&self) -> &'a str {
        self.definition().name()
    }

    /// The bare, addressable field name — Guerilla markup (`:units`, `#help`,
    /// `[range]`, `{alias}`, `*`/`!`/`^` flags) stripped. This is what field
    /// paths use as a segment name. See [`crate::tag_files::tag_field_names`].
    pub fn clean_name(&self) -> std::borrow::Cow<'a, str> {
        crate::tag_files::tag_field_names::clean_field_name(self.name())
    }

    /// The name to show a user: an `&` override or the authored label with
    /// literal bracket annotations, falling back to the clean name.
    pub fn display_name(&self) -> std::borrow::Cow<'a, str> {
        crate::tag_files::tag_field_names::parse_field_name(self.name()).into_display()
    }

    /// Full markup decomposition of the raw name (clean name + units / range /
    /// description / display override / read-only / hidden / block-label flags).
    pub fn name_info(&self) -> crate::tag_files::tag_field_names::FieldNameInfo<'a> {
        crate::tag_files::tag_field_names::parse_field_name(self.name())
    }

    /// The schema type's display name (e.g. `"short_integer"`).
    pub fn type_name(&self) -> &'a str {
        self.definition().type_name()
    }

    /// The field's schema type — callers dispatch on this when they
    /// need to know exactly what kind of field this is.
    pub fn field_type(&self) -> TagFieldType {
        self.layout.fields[self.field_index].field_type
    }

    /// The field's current value. `None` for container and padding
    /// fields — use [`TagField::as_struct`] / [`TagField::as_block`]
    /// / [`TagField::as_array`] / [`TagField::as_resource`] to step
    /// into containers.
    ///
    /// The value is owned, so an enum's option name, a flags field's set-bit
    /// names and data or API interop payloads are copied out of the tag.
    /// The borrowed accessors copy nothing: [`Self::enum_index`] /
    /// [`Self::enum_option`], [`Self::flag_bits`] / [`Self::flag_names`],
    /// [`Self::as_data`], and [`Self::as_api_interop`].
    pub fn value(&self) -> Option<TagFieldData> {
        let field = self.placed();
        // Only a value that is not in the element's own bytes asks for the
        // entry that holds it.
        let sub_chunk = if field.field_type.value_in_sub_chunk() { self.sub_chunk() } else { None };
        deserialize_field(self.layout, &field, self.struct_raw, sub_chunk, self.endian)
    }

    /// The field with its `offset` where it really lies in this element's
    /// bytes (a versioned inline struct ahead of it can move it).
    fn placed(&self) -> TagFieldLayout {
        let offset = self.struct_data.field_offset(self.layout, self.field_index) as u32;
        TagFieldLayout { offset, ..self.layout.fields[self.field_index] }
    }

    /// The stored number of a field that holds one, its kind kept, read from
    /// the element's bytes: no option names and no allocation. `None` for
    /// other types, and for bytes that are not in this element.
    fn number(&self) -> Option<FieldNumber> {
        crate::tag_files::tag_fields::read_number(self.layout, &self.placed(), self.struct_raw, self.endian)
    }

    /// The stored number of an integer, block index, enum or flags field of
    /// any width: what [`TagFieldData::int_any`] gives of [`Self::value`],
    /// without the option names that value carries.
    pub(in crate::tag_files) fn stored_integer(&self) -> Option<i128> {
        match self.number()? {
            FieldNumber::Integer(value) | FieldNumber::BlockIndex(value) | FieldNumber::Options(value) => {
                Some(i128::from(value))
            }
            FieldNumber::Wide(value) => Some(value),
            FieldNumber::Real(_) | FieldNumber::Angle(_) => None,
        }
    }

    /// The stored integer of an enum or (non-block) flags field, without
    /// resolving names; `None` for other types and absent bytes.
    fn option_value(&self) -> Option<i64> {
        crate::tag_files::tag_fields::read_option_value(self.layout, &self.placed(), self.struct_raw, self.endian)
    }

    /// An enum field's stored value, sign-extended from its width: the index
    /// of the option it holds when that is in range. `None` for a field that
    /// is not an enum, and when the field's bytes are not in this element
    /// (as [`Self::value`] reads it absent). Reads no names, so it copies
    /// nothing.
    pub fn enum_index(&self) -> Option<i64> {
        let field_type = self.layout.fields[self.field_index].field_type;
        if !matches!(field_type, TagFieldType::CharEnum | TagFieldType::ShortEnum | TagFieldType::LongEnum) {
            return None;
        }
        self.option_value()
    }

    /// The stored name of the option an enum field holds, markup included
    /// (see [`crate::tag_files::tag_field_names::option_display_name`] for the name to show),
    /// borrowed from the layout: the name [`Self::value`] carries in its
    /// `name`. `None` for a field that is not an enum, for absent bytes, and
    /// for a value past the end of the option list.
    pub fn enum_option(&self) -> Option<&'a str> {
        let index = self.enum_index()?;
        crate::tag_files::tag_fields::option_name(self.layout, &self.layout.fields[self.field_index], index)
    }

    /// A flags field's stored bits, zero-extended from its width. `None` for
    /// a field that is not a (non-block) flags field, and when the field's
    /// bytes are not in this element. Reads no names, so it copies nothing.
    pub fn flag_bits(&self) -> Option<u64> {
        crate::tag_files::tag_fields::flag_width(self.layout.fields[self.field_index].field_type)?;
        self.option_value().map(|bits| bits as u64)
    }

    /// The `(bit, stored name)` pairs of a flags field's set bits, the names
    /// borrowed from the layout: the `names` [`Self::value`] carries. A set
    /// bit past the option list has no name and is left out. Empty for a
    /// field that is not a flags field and for absent bytes; tell those from
    /// "no bit set" with [`Self::flag_bits`].
    pub fn flag_names(&self) -> impl Iterator<Item = (u32, &'a str)> + 'a {
        let field = &self.layout.fields[self.field_index];
        let width = crate::tag_files::tag_fields::flag_width(field.field_type).unwrap_or(0);
        let bits = if width == 0 { 0 } else { self.flag_bits().unwrap_or(0) };
        crate::tag_files::tag_fields::set_flag_names(self.layout, field, bits, width)
    }

    /// Whether bit `bit` of a flags field is set; false for a field that is
    /// not a flags field, for absent bytes, and for a bit past 64.
    fn flag_is_set(&self, bit: u32) -> bool {
        self.flag_bits().is_some_and(|bits| bit_is_set(bits, bit))
    }

    /// Typed step-in accessors for container fields. Each returns
    /// `None` either when this field isn't that specific container
    /// shape OR when the schema says it is but the sub-chunk is
    /// missing on this tag instance. The reader scaffolds a null-sized
    /// `tgst` with default entries (an empty block, a default struct), so
    /// a missing entry means a struct whose sub-chunks were left empty,
    /// such as a monolithic hydration's; callers walking many tags
    /// shouldn't crash on that.
    pub fn as_struct(&self) -> Option<TagStruct<'a>> {
        if self.layout.fields[self.field_index].field_type != TagFieldType::Struct {
            return None;
        }
        let (struct_data, struct_raw) = self
            .struct_data
            .nested_struct(self.layout, self.struct_raw, self.field_index)?;
        Some(TagStruct { layout: self.layout, struct_data, struct_raw, endian: self.endian, origin: self.origin })
    }

    /// Step into a block field. `None` if this isn't a block or if
    /// the on-disk sub-chunk for it is missing.
    pub fn as_block(&self) -> Option<TagBlock<'a>> {
        if self.layout.fields[self.field_index].field_type != TagFieldType::Block {
            return None;
        }
        let (block_index, block_data) = match self.sub_chunk()? {
            TagSubChunkContent::Block(block) => (block.block_index, Some(&**block)),
            TagSubChunkContent::EmptyBlock { block_index, .. } => (*block_index, None),
            _ => return None,
        };
        Some(TagBlock { layout: self.layout, block_index, block_data, origin: self.origin })
    }

    /// Step into a fixed-count array field. `None` if this isn't an
    /// array or if the sub-chunk is missing.
    pub fn as_array(&self) -> Option<TagArray<'a>> {
        let field = &self.layout.fields[self.field_index];
        if field.field_type != TagFieldType::Array {
            return None;
        }
        let elements = self.sub_chunk().and_then(|c| match c {
            TagSubChunkContent::Array(elements) => Some(&elements[..]),
            _ => None,
        })?;
        let array_layout_index = field.definition;
        let array_def = &self.layout.array_layouts[array_layout_index as usize];
        let element_size = self.layout.struct_layouts[array_def.struct_index as usize].size;
        let start = self.struct_data.field_offset(self.layout, self.field_index);
        // A truncated (clamped) parent element may not carry the full
        // array — clamp to what's present (fully-absent → None). Element
        // accessors bounds-check against this slice.
        if start >= self.struct_raw.len() {
            return None;
        }
        let end = (start + elements.len() * element_size).min(self.struct_raw.len());
        let array_raw = &self.struct_raw[start..end];
        Some(TagArray {
            layout: self.layout,
            array_layout_index,
            array_raw,
            elements,
            endian: self.endian,
            origin: self.origin,
        })
    }

    /// Borrowed slice of the bytes carried by a `data` field —
    /// avoids the clone that [`TagField::value`] performs for the
    /// `TagFieldData::Data` variant. Returns `None` for non-data
    /// fields. Empty for bytes a skim passed over, which
    /// [`TagField::data_at`] finds.
    pub fn as_data(&self) -> Option<&'a [u8]> {
        if self.layout.fields[self.field_index].field_type != TagFieldType::Data {
            return None;
        }
        match self.sub_chunk()? {
            TagSubChunkContent::Data(bytes) => Some(bytes.as_slice()),
            _ => None,
        }
    }

    /// Borrow the API interop payload and return its wire endian, without
    /// copying the bytes as [`Self::value`] does. Returns `None` for a
    /// different field type or a missing payload.
    pub fn as_api_interop(&self) -> Option<(&'a [u8], Endian)> {
        if self.field_type() != TagFieldType::ApiInterop {
            return None;
        }
        match self.sub_chunk()? {
            TagSubChunkContent::ApiInterop(bytes) => Some((bytes.as_slice(), self.endian)),
            _ => None,
        }
    }

    /// Decode the field as a [`crate::TagFunction`] (`mapping_function`
    /// data blob). The schema declares these as `data` fields of the
    /// `function_definition_data` definition, holding a 32-byte header +
    /// variable per-type compact data. Returns `None` for any other field —
    /// whatever its bytes: a bitmap's pixels can parse as a function — and
    /// when the bytes don't parse.
    ///
    /// The definition is what the editors go by. Foundation draws a function
    /// editor for the `fned` custom field, and in every game's definitions
    /// that field is followed by the `mapping_function` struct holding the
    /// only `function_definition_data` fields there are.
    pub fn as_function(&self) -> Option<crate::TagFunction> {
        if !self.is_function_data() {
            return None;
        }
        let bytes = self.as_data()?;
        crate::TagFunction::parse(bytes).ok()
    }

    /// The schema name of a `data` field's definition (`function_definition_data`,
    /// `shader_constant_data`, …). `None` for non-data fields.
    ///
    /// This is what tells a caller *what a data field is for* when its bytes
    /// cannot say so themselves — an empty or malformed blob has no header to
    /// read, but the definition name is still there. [`Self::as_function`]
    /// answers "do these bytes parse as a function"; this answers "is this field
    /// meant to hold one", which is the question a UI has to ask before it can
    /// offer to author a function that does not exist yet.
    pub fn data_definition_name(&self) -> Option<&'a str> {
        self.definition().data_definition_name()
    }

    /// Whether this field is declared to hold a `mapping_function`, whatever its
    /// bytes currently say. See [`Self::data_definition_name`].
    pub fn is_function_data(&self) -> bool {
        self.data_definition_name() == Some("function_definition_data")
    }

    /// Step into a `pageable_resource` field. `None` if this isn't a
    /// resource field or if the sub-chunk is missing.
    pub fn as_resource(&self) -> Option<TagResource<'a>> {
        if self.layout.fields[self.field_index].field_type != TagFieldType::PageableResource {
            return None;
        }
        let chunk = self
            .sub_chunk()
            .and_then(|c| match c {
                TagSubChunkContent::Resource(r) => Some(r),
                _ => None,
            })?;
        // Where this struct really keeps the field (a versioned inline
        // struct before it can move it), and empty when a truncated element
        // stops short of the eight bytes.
        let start = self.struct_data.field_offset(self.layout, self.field_index);
        let inline = self.struct_raw.get(start..start + 8).unwrap_or(&[]);
        Some(TagResource {
            layout: self.layout,
            chunk,
            inline,
            field_index: self.field_index,
            endian: self.endian,
            origin: self.origin,
        })
    }

    /// For enum or flags fields: variant / bit names plus current
    /// state. Returns `None` for other field types.
    pub fn options(&self) -> Option<TagOptions<'a>> {
        let field = &self.layout.fields[self.field_index];
        let is_enum = matches!(
            field.field_type,
            TagFieldType::CharEnum | TagFieldType::ShortEnum | TagFieldType::LongEnum,
        );
        let is_flags = matches!(
            field.field_type,
            TagFieldType::ByteFlags | TagFieldType::WordFlags | TagFieldType::LongFlags,
        );
        if !is_enum && !is_flags {
            return None;
        }

        let names = field_option_names(self.layout, field);

        if is_enum {
            Some(TagOptions::Enum { names: names.collect(), current: self.enum_index() })
        } else {
            let bits = self.flag_bits();
            let items = names
                .enumerate()
                .map(|(bit, name)| {
                    let is_set = bits.is_some_and(|bits| bit_is_set(bits, bit as u32));
                    TagFlagOption { name, bit: bit as u32, is_set }
                })
                .collect();
            Some(TagOptions::Flags(items))
        }
    }

    /// Whether an enum field holds the option named `option`, matched as
    /// [`TagField::flag`] matches a flag: the stored name, else the one
    /// option whose display name or `{alias}` is `option`. False for a field
    /// that is not an enum, and for a name no option has or several share.
    pub fn enum_is(&self, option: &str) -> bool {
        let field = &self.layout.fields[self.field_index];
        let Some(index) = find_option_index(self.layout, field, option) else {
            return false;
        };
        self.enum_index() == Some(i64::from(index))
    }

    /// The index of the enum option or flag bit named `name`, matched as
    /// [`TagField::flag`] and [`TagField::enum_is`] match: the stored name,
    /// else the one option whose display name or `{alias}` is `name`. `None`
    /// for a field with no options, a name no option has, or one several
    /// options share.
    ///
    /// Option names carry markup, so anything that turns a typed name into a
    /// stored value goes through this rather than comparing raw names.
    pub fn option_index(&self, name: &str) -> Option<u32> {
        let field = &self.layout.fields[self.field_index];
        find_option_index(self.layout, field, name)
    }

    /// Look up a single flag by name on a flags-typed field.
    pub fn flag(&self, name: &str) -> Option<TagFlag<'a>> {
        let field = &self.layout.fields[self.field_index];
        let bit = find_option_index(self.layout, field, name)?;
        Some(TagFlag { field: *self, bit })
    }

    /// The sub-chunk content entry (if any) owned by this field —
    /// shared plumbing for [`TagField::as_block`] / `as_array` /
    /// `as_resource` and the string-id / tag-reference / data leaf
    /// variants that also live under this field's sub-chunk.
    pub(in crate::tag_files) fn sub_chunk(&self) -> Option<&'a TagSubChunkContent> {
        sub_chunk(self.layout, self.struct_data, self.field_index)
    }
}

/// A variable-count block of same-typed elements. Byte-ownership
/// boundary — a block carries its own `raw_data`.
#[derive(Clone, Copy)]
pub struct TagBlock<'a> {
    pub(in crate::tag_files) layout: &'a TagLayout,
    /// Index into [`TagLayout::block_layouts`].
    pub(in crate::tag_files) block_index: u32,
    /// The block's rows; `None` for a field without elements, which owns no
    /// block ([`TagSubChunkContent::EmptyBlock`]).
    pub(in crate::tag_files) block_data: Option<&'a TagBlockData>,
    /// See [`TagStruct`]'s.
    pub(in crate::tag_files) origin: Option<&'a TagOrigin>,
}

impl<'a> TagBlock<'a> {
    /// The schema side of this block — its block definition.
    /// Bridges to the [`crate::tag_files::tag_group_definitions`] facade.
    pub fn definition(&self) -> crate::TagBlockDefinition<'a> {
        crate::TagBlockDefinition::new(self.layout, self.block_index as usize)
    }

    /// The raw on-disk block header bytes (Halo 2 classic only; `None`
    /// for CE/MCC). Carries the block's signature, version, element
    /// count and on-disk element size — the only structural metadata
    /// H2 self-describes; field layout comes from the external schema.
    pub fn classic_block_header(&self) -> Option<&'a [u8]> {
        self.block_data?.classic.as_ref()?.header.as_deref()
    }

    /// Number of elements currently in this block.
    pub fn len(&self) -> usize { self.block_data.map_or(0, |block| block.elements.len()) }

    /// `true` when this block has zero elements.
    pub fn is_empty(&self) -> bool { self.len() == 0 }

    /// On-disk byte size of one element in this block.
    pub fn element_size(&self) -> usize {
        match self.block_data {
            Some(block) => block.element_size(self.layout),
            None => self.layout.struct_layouts[self.declared_struct_index() as usize].size,
        }
    }

    /// The struct the block's definition gives its elements. A versioned
    /// Halo 2 block's elements can be another version of it
    /// ([`TagStructData::struct_index`]).
    pub(in crate::tag_files) fn declared_struct_index(&self) -> u32 {
        self.layout.block_layouts[self.block_index as usize].struct_index
    }

    /// Get the element at `index`. `None` if out of range.
    pub fn element(&self, index: usize) -> Option<TagStruct<'a>> {
        let block = self.block_data?;
        let struct_data = block.elements.get(index)?;
        let struct_raw = row_bytes(block.raw_data.as_slice(), block.element_size(self.layout), index);
        Some(TagStruct { layout: self.layout, struct_data, struct_raw, endian: block.endian, origin: self.origin })
    }

    /// Iterate every element in declaration order.
    pub fn iter(&self) -> impl Iterator<Item = TagStruct<'a>> + 'a {
        static NO_ELEMENTS: TagBlockElements = TagBlockElements::Tree(Vec::new());
        let TagBlock { layout, block_data, origin, .. } = *self;
        let size = self.element_size();
        let elements: &'a TagBlockElements = block_data.map_or(&NO_ELEMENTS, |block| &block.elements);
        let rows: &'a [u8] = block_data.map(|block| block.raw_data.as_slice()).unwrap_or_default();
        let endian = block_data.map_or(Endian::Le, |block| block.endian);
        elements.iter().enumerate().map(move |(index, struct_data)| TagStruct {
            layout,
            struct_data,
            struct_raw: row_bytes(rows, size, index),
            endian,
            origin,
        })
    }

    /// Take an owned snapshot of element `index` for copy/paste into another
    /// block with the same element struct.
    pub fn element_snapshot(&self, index: usize) -> Option<TagBlockElement> {
        let block = self.block_data?;
        let struct_data = block.elements.get(index)?;
        let size = block.element_size(self.layout);
        let start = index * size;
        let raw = block.raw_data.as_slice().get(start..start + size)?;
        let struct_index = self.declared_struct_index();
        Some(TagBlockElement {
            struct_index,
            layout_fingerprint: struct_tree_fingerprint(self.layout, struct_index),
            endian: block.endian,
            raw: raw.to_vec(),
            data: struct_data.clone(),
        })
    }
}

/// An owned snapshot of one block element.
#[derive(Debug, Clone)]
pub struct TagBlockElement {
    struct_index: u32,
    /// [`struct_tree_fingerprint`] of the element's struct in the layout it
    /// was taken from. `data` names fields, structs and blocks by their
    /// positions in that layout's tables, so it means the same thing in
    /// another layout only when that layout agrees on the whole tree,
    /// positions included; this is how a paste tells.
    layout_fingerprint: u64,
    endian: Endian,
    raw: Vec<u8>,
    data: TagStructData,
}

/// A hash of the struct tree under `struct_index`: every struct's size and
/// GUID, and every field's type, offset and definition, with the layout-local
/// table positions they sit at (the pasted data tree carries those indices).
///
/// Two layouts that agree on it describe an element's bytes *and* its data
/// tree identically, so a snapshot from one can be pasted into the other as
/// it is. A tag saved under an older layout, or another game's tag of the same
/// group, can share the element's struct index and byte size while a nested
/// struct gained a field, and pasting across that would leave a nested block
/// whose bytes no longer match the layout that writes them.
fn struct_tree_fingerprint(layout: &TagLayout, struct_index: u32) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    let mut seen = std::collections::HashSet::new();
    let mut pending = vec![struct_index];
    while let Some(index) = pending.pop() {
        index.hash(&mut hasher);
        if !seen.insert(index) {
            continue;
        }
        let Some(record) = layout.struct_layouts.get(index as usize) else {
            u64::MAX.hash(&mut hasher);
            continue;
        };
        (record.size, record.guid).hash(&mut hasher);
        for (position, field) in
            layout.fields.iter().enumerate().skip(record.first_field_index as usize)
        {
            if field.field_type == TagFieldType::Terminator {
                break;
            }
            position.hash(&mut hasher);
            std::mem::discriminant(&field.field_type).hash(&mut hasher);
            // Names are left out: they are what tools of different versions
            // disagree on (markup, explanations) while the bytes and the data
            // tree, which carries these indices, read the same.
            (field.offset, field.definition, field.type_index).hash(&mut hasher);
            let definition = field.definition as usize;
            let nested = match field.field_type {
                TagFieldType::Struct => Some(field.definition),
                TagFieldType::Block => layout.block_layouts.get(definition).map(|b| b.struct_index),
                TagFieldType::Array => layout.array_layouts.get(definition).map(|a| {
                    a.count.hash(&mut hasher);
                    a.struct_index
                }),
                TagFieldType::PageableResource => {
                    layout.resource_layouts.get(definition).map(|r| r.struct_index)
                }
                _ => None,
            };
            if let Some(nested) = nested {
                pending.push(nested);
            }
        }
    }
    hasher.finish()
}

/// Why a [`TagBlockMut::paste_element`] was rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TagPasteError {
    OutOfRange { index: usize, len: usize },
    Incompatible,
    EndianMismatch,
}

/// A fixed-count inline array. Count is schema-declared; elements'
/// bytes live contiguously in `array_raw` (a slice of the enclosing
/// struct's raw region starting at the array field's offset).
#[derive(Clone, Copy)]
pub struct TagArray<'a> {
    pub(in crate::tag_files) layout: &'a TagLayout,
    pub(in crate::tag_files) array_layout_index: u32,
    pub(in crate::tag_files) array_raw: &'a [u8],
    pub(in crate::tag_files) elements: &'a [TagStructData],
    pub(in crate::tag_files) endian: Endian,
    /// See [`TagStruct`]'s.
    pub(in crate::tag_files) origin: Option<&'a TagOrigin>,
}

impl<'a> TagArray<'a> {
    /// The schema side of this array — its array definition.
    /// Bridges to the [`crate::tag_files::tag_group_definitions`] facade.
    pub fn definition(&self) -> crate::TagArrayDefinition<'a> {
        crate::TagArrayDefinition::new(self.layout, self.array_layout_index as usize)
    }

    /// Schema-declared element count.
    pub fn len(&self) -> usize { self.elements.len() }

    /// `true` when the schema declares zero elements (rare but
    /// permitted).
    pub fn is_empty(&self) -> bool { self.elements.is_empty() }

    /// Get the element at `index`. `None` if out of range.
    pub fn element(&self, index: usize) -> Option<TagStruct<'a>> {
        let struct_data = self.elements.get(index)?;
        let size = self.layout.struct_layouts[self.element_struct_index() as usize].size;
        let start = index * size;
        // Clamp against a truncated parent (array_raw may be short); the
        // inner field reads are guarded in `deserialize_field`.
        if start >= self.array_raw.len() {
            return None;
        }
        let end = (start + size).min(self.array_raw.len());
        let struct_raw = &self.array_raw[start..end];
        Some(TagStruct { layout: self.layout, struct_data, struct_raw, endian: self.endian, origin: self.origin })
    }

    /// Take an owned snapshot of element `index` for copy/paste. Mirrors
    /// [`TagBlock::element_snapshot`] — the result can be pasted (in-place
    /// replace) into another array with the same element struct.
    pub fn element_snapshot(&self, index: usize) -> Option<TagBlockElement> {
        let struct_data = self.elements.get(index)?;
        let size = self.layout.struct_layouts[self.element_struct_index() as usize].size;
        let start = index * size;
        let raw = self.array_raw.get(start..start + size)?;
        let struct_index = self.element_struct_index();
        Some(TagBlockElement {
            struct_index,
            layout_fingerprint: struct_tree_fingerprint(self.layout, struct_index),
            endian: self.endian,
            raw: raw.to_vec(),
            data: struct_data.clone(),
        })
    }

    /// Iterate every element in declaration order.
    pub fn iter(&self) -> impl Iterator<Item = TagStruct<'a>> + 'a {
        let TagArray { layout, array_layout_index, array_raw, elements, endian, origin } = *self;
        let size = element_struct_size(layout, array_layout_index);
        elements.iter().enumerate().map(move |(i, struct_data)| {
            // Clamp against a truncated parent (array_raw may be short).
            let start = (i * size).min(array_raw.len());
            let end = (start + size).min(array_raw.len());
            TagStruct {
                layout,
                struct_data,
                struct_raw: &array_raw[start..end],
                endian,
                origin,
            }
        })
    }

    fn element_struct_index(&self) -> u32 {
        self.layout.array_layouts[self.array_layout_index as usize].struct_index
    }
}

fn element_struct_size(layout: &TagLayout, array_layout_index: u32) -> usize {
    let element_struct_index =
        layout.array_layouts[array_layout_index as usize].struct_index as usize;
    layout.struct_layouts[element_struct_index].size
}

/// Read-only view onto a pageable resource field.
///
/// Three byte regions coexist:
///
/// - The **inline 8 bytes** in the enclosing struct's raw region at
///   this field's offset. The `tag_resource` field type occupies 8
///   inline bytes in every game but Halo 5, whose definitions declare
///   16; this view holds only the first 8 there. Typically a runtime handle stub the
///   engine fills in at load time; on disk it's frequently zeros or
///   leftover memory state. Exposed via [`TagResource::inline_bytes`].
/// - The **resource header struct** — schema described by the
///   resource's layout (`TagResourceDefinition::struct_definition`).
///   For Exploded resources, the struct's raw bytes live in the
///   `tgdt` chunk payload (whose size matches the struct's declared
///   size), and its sub-chunk tree (nested blocks/data/etc.) lives
///   in the trailing `tgst`. Walkable via [`TagResource::as_struct`].
/// - The **post-struct payload** — for Exploded resources whose
///   tgdt is larger than the header struct's size, the trailing bytes
///   are opaque per-group data (e.g. animation codec stream, vertex
///   buffer). Reachable via [`TagResource::exploded_payload`] sliced
///   beyond `struct_size`.
#[derive(Clone, Copy)]
pub struct TagResource<'a> {
    pub(in crate::tag_files) layout: &'a TagLayout,
    pub(in crate::tag_files) chunk: &'a TagResourceChunk,
    /// The 8 inline bytes at this field's offset in the enclosing
    /// element, or empty when the element was stored too short to hold them.
    pub(in crate::tag_files) inline: &'a [u8],
    pub(in crate::tag_files) field_index: usize,
    pub(in crate::tag_files) endian: Endian,
    /// See [`TagStruct`]'s.
    pub(in crate::tag_files) origin: Option<&'a TagOrigin>,
}

impl<'a> TagResource<'a> {
    /// Which on-disk shape this resource carries (Null, Exploded, or
    /// XSync). Distinguishes whether [`Self::as_struct`] /
    /// [`Self::exploded_payload`] / [`Self::xsync_payload`] return data.
    pub fn kind(&self) -> TagResourceKind {
        match self.chunk {
            TagResourceChunk::Null => TagResourceKind::Null,
            TagResourceChunk::Exploded { .. } => TagResourceKind::Exploded,
            TagResourceChunk::Xsync { .. } => TagResourceKind::Xsync,
        }
    }

    /// The schema side of this resource — the resource definition
    /// declared in the layout.
    pub fn definition(&self) -> crate::TagResourceDefinition<'a> {
        let resource_layout_index =
            self.layout.fields[self.field_index].definition as usize;
        crate::TagResourceDefinition::new(self.layout, resource_layout_index)
    }

    /// The first 8 inline bytes for this `tag_resource` field as they
    /// appear in the enclosing struct's raw region (the whole field in
    /// every game but Halo 5, which declares 16). These are
    /// preserved verbatim through roundtrip; their interpretation is
    /// engine-internal (typically a runtime handle). Empty when a
    /// truncated element does not carry them.
    pub fn inline_bytes(&self) -> &'a [u8] {
        self.inline
    }

    /// The resource header as a walkable struct. Returns `Some` only
    /// for Exploded resources, where the header struct's raw bytes
    /// live in the `tgdt` payload and its sub-chunk tree was parsed.
    /// Null and Xsync have no parsed struct to descend into.
    ///
    /// A resource hydrated from a monolithic cache (it carries an xsync
    /// state) has no header struct: its payload is the raw GPU or pixel
    /// buffer, and presenting its leading bytes as the resource's struct would
    /// decode (and let an editor write) texture or vertex data as fields.
    pub fn as_struct(&self) -> Option<TagStruct<'a>> {
        let TagResourceChunk::Exploded { struct_data, exploded, xsync_state: None } = self.chunk else {
            return None;
        };
        let struct_size =
            self.layout.struct_layouts[struct_data.struct_index as usize].size;
        // The struct's raw bytes are the leading `struct_size` bytes
        // of the tgdt payload. Anything past that is opaque
        // per-group data — see [`exploded_payload`].
        let struct_raw = exploded.as_slice().get(..struct_size)?;
        Some(TagStruct {
            layout: self.layout,
            struct_data,
            struct_raw,
            endian: self.endian,
            origin: self.origin,
        })
    }

    /// The raw `tgdt` payload bytes for an Exploded resource. The
    /// leading `struct_size` bytes are the header struct's raw bytes
    /// (also reachable via `as_struct`); any trailing bytes are
    /// opaque per-group data.
    pub fn exploded_payload(&self) -> Option<&'a [u8]> {
        match self.chunk {
            TagResourceChunk::Exploded { exploded, .. } => Some(exploded.as_slice()),
            TagResourceChunk::Null | TagResourceChunk::Xsync { .. } => None,
        }
    }

    /// The opaque XSync payload bytes. Not seen in the Halo 3 / Reach
    /// MCC corpus; present so future tags don't panic.
    pub fn xsync_payload(&self) -> Option<&'a [u8]> {
        match self.chunk {
            TagResourceChunk::Xsync { payload, .. } => Some(payload.as_slice()),
            _ => None,
        }
    }

    /// For resources that were originally a `tgxc` xsync state and
    /// have since been hydrated by `blam_tags::monolithic::MonolithicCache::read_tag`
    /// into the [`TagResourceKind::Exploded`] shape, the parsed xsync
    /// state — control_data, fixups, root address, interop GUIDs.
    /// `None` for MCC-native `tgrc` resources and for any other
    /// resource shape.
    pub fn xsync_state(&self) -> Option<&'a crate::xsync::XSyncState> {
        match self.chunk {
            TagResourceChunk::Exploded { xsync_state: Some(state), .. } => Some(state.as_ref()),
            _ => None,
        }
    }

    /// Whether `target` declares a struct tree this resource's payload can be
    /// read against unchanged.
    ///
    /// The predicate behind [`TagFieldMut::copy_resource_from`]'s gate, exposed
    /// so a caller can decide *before* paying for the copy — a
    /// `model_animation_graph` resource runs to tens of megabytes.
    ///
    /// Note that it compares the resource definitions the two *tags* carry, not
    /// two schema files. Every tag embeds the layout current when it was saved,
    /// so the only authoritative answer for a given file comes from the file.
    pub fn layout_matches(&self, target: &crate::TagResourceDefinition<'_>) -> bool {
        crate::tag_files::schema_compat::struct_trees_are_wire_identical(
            self.definition().struct_definition(),
            target.struct_definition(),
        )
        .is_ok()
    }
}

/// Why a [`TagFieldMut::copy_resource_from`] was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TagResourceCopyError {
    /// The destination field is not a `pageable_resource`.
    NotAResourceField,
    /// The two tags were loaded with different byte orders, so the payload
    /// bytes are not interchangeable.
    EndianMismatch,
    /// The source is an un-hydrated `tgxc` resource. Its payload names
    /// cache-resident data, which a standalone tag cannot carry. Read it
    /// through `blam_tags::monolithic::MonolithicCache` first — hydration turns
    /// it into the exploded shape, which does copy.
    XsyncNotSupported,
    /// The two resource definitions do not describe the same shape, so the
    /// bytes would be read at the wrong offsets on the other side.
    LayoutMismatch(Box<crate::tag_files::schema_compat::WireMismatch>),
    /// A block's byte length disagrees with the destination's declared element
    /// size — the source was saved against a layout that drifted from the one
    /// its own schema now declares.
    ElementSizeMismatch { block: String, expected: usize, got: usize },
    /// The payload holds api-interop data: a pointer into the process that
    /// wrote it, with no meaning anywhere else.
    ApiInterop,
    /// The payload nests a pageable resource inside a resource. Not seen in the
    /// shipped corpora; refused rather than guessed at.
    NestedResource,
    /// The payload carries classic Halo 2 container headers, which describe the
    /// structs they precede and cannot be re-pointed.
    ClassicContainer,
    /// The identity proof did not cover a struct or field the payload uses.
    /// Reachable only if a caller supplies a map from a different comparison
    /// than the one that proved this pair.
    UnmappedStruct,
    /// As [`Self::UnmappedStruct`], for a field.
    UnmappedField,
}

impl std::fmt::Display for TagResourceCopyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotAResourceField => write!(f, "the destination is not a pageable resource field"),
            Self::EndianMismatch => write!(f, "the two tags have different byte orders"),
            Self::XsyncNotSupported => {
                write!(f, "the resource names cache-resident data and has not been hydrated")
            }
            Self::LayoutMismatch(mismatch) => write!(f, "{mismatch}"),
            Self::ElementSizeMismatch { block, expected, got } => write!(
                f,
                "block `{block}` holds {got} bytes where the destination declares {expected}",
            ),
            Self::ApiInterop => write!(f, "the payload holds api-interop runtime pointers"),
            Self::NestedResource => write!(f, "the payload nests a pageable resource"),
            Self::ClassicContainer => write!(f, "the payload carries classic container headers"),
            Self::UnmappedStruct => write!(f, "a struct in the payload was not covered by the proof"),
            Self::UnmappedField => write!(f, "a field in the payload was not covered by the proof"),
        }
    }
}

impl std::error::Error for TagResourceCopyError {}

/// Wire-format shape of a `pageable_resource` field.
#[derive(Debug, Clone, Copy)]
pub enum TagResourceKind {
    /// `tg\0c` — empty / sentinel resource, no payload to walk.
    Null,
    /// `tgrc` — exploded resource. Carries a `tgdt` payload (header
    /// struct bytes + opaque per-group bytes) plus a nested `tgst`.
    Exploded,
    /// `tgxc` — XSync resource. Opaque payload.
    Xsync,
}

impl TagResourceKind {
    /// A stable lowercase name for the kind: `"null"`, `"exploded"` or
    /// `"xsync"`, for output kept as data (bindings, reports).
    pub const fn as_str(self) -> &'static str {
        match self {
            TagResourceKind::Null => "null",
            TagResourceKind::Exploded => "exploded",
            TagResourceKind::Xsync => "xsync",
        }
    }
}

/// Enum or flags option set, as surfaced to the CLI `options`
/// command and to "did you mean?" value parsing.
#[derive(Debug, Clone)]
pub enum TagOptions<'a> {
    /// Enum field — a single integer value picked from a named set.
    /// `current` is the stored value, `None` only when the field holds no
    /// value at all (an unresolved value is still `Some`; see
    /// `TagFieldData`'s enum arms for whether it named an option);
    /// `names` lists every variant name in declaration order.
    Enum { names: Vec<&'a str>, current: Option<i64> },
    /// Flags field — one entry per named bit with its current state.
    Flags(Vec<TagFlagOption<'a>>),
}

/// One named bit in a flags field's declaration.
#[derive(Debug, Clone, Copy)]
pub struct TagFlagOption<'a> {
    /// This bit's stored option name, markup included (see
    /// [`crate::tag_files::tag_field_names::option_display_name`] for the name to show).
    pub name: &'a str,
    /// Bit position (0-based).
    pub bit: u32,
    /// `true` if this bit is set in the field's current value.
    pub is_set: bool,
}

/// A single flag bit addressed by name.
pub struct TagFlag<'a> {
    field: TagField<'a>,
    bit: u32,
}

impl<'a> TagFlag<'a> {
    /// This bit's stored option name, markup included (see
    /// [`crate::tag_files::tag_field_names::option_display_name`] for the name to show).
    pub fn name(&self) -> &'a str { self.field.flag_from_bit(self.bit) }

    /// Bit position (0-based) within the flags field.
    pub fn bit(&self) -> u32 { self.bit }

    /// `true` if this bit is set in the field's current value.
    pub fn is_set(&self) -> bool {
        self.field.flag_is_set(self.bit)
    }
}

//================================================================================
// Write-side: mirrors of the read types
//================================================================================

/// Initialize a freshly created element's fields the way the engine's
/// `tag_field_initialize` does, where the raw zero-fill disagrees: block
/// indices to `NONE` (-1), and tag references to the engine's empty reference.
///
/// **Block indices.** A new element's bytes are zero-filled, but `0` is a *valid* index — it
/// claims a reference to element 0 of the target block. When that block is
/// empty, the engine's load-time postprocess still indexes it and trips
/// `valid_index` (`wrapped_arrays.h`). This is the reported `physics_model`
/// crash: a stock tag stores `NONE` for `materials[].phantom type` and
/// `pills[].base/phantom`, but an importer that left the zero-fill stored `0`
/// into the empty `phantom types` / `phantoms` blocks, and the tag fatally
/// failed to load. `NONE` is the sentinel the loader treats as "no reference",
/// so it is the correct — and strictly safer — default for an unassigned index.
///
/// **Tag references.** `tag_reference_initialize` makes an empty reference
/// group `NONE` and index `NONE`, and that is what Guerilla writes into a new
/// tag's element bytes; every empty reference in the shipped Halo 3 and Reach
/// tags carries the same pair. The reader takes a reference's group and path
/// from its `tgrf` sub-chunk and resets the in-memory reference first, so the
/// zero-fill loaded either way — this only stops a new tag differing from
/// Guerilla's. The middle two words (runtime name pointer and length) stay
/// zero. A classic tag's encoder already writes `NONE` for the group of a
/// pathless reference and takes the index from these bytes, where CE's and
/// Halo 2's own tags store `NONE` too.
///
/// Recurses into inline `Struct` fields (e.g. a shape's `base`) and `Array`
/// elements. Child `Block`s are left empty; their own elements get the same
/// treatment as they are added. All six block-index variants (char/short/long,
/// plain and custom) are covered, each written at its own width.
pub fn default_new_element_fields(mut element: TagStructMut<'_>) {
    element.for_each_field_mut(|mut field| match field.as_ref().field_type() {
        TagFieldType::TagReference => {
            let offset = field.struct_data.field_offset(field.layout, field.field_index);
            // 16 bytes, or 40 where the reference holds its name inline: the
            // group is first and the runtime index last in both.
            let type_index = field.layout.fields[field.field_index].type_index as usize;
            let width = (field.layout.field_types[type_index].size as usize).max(16);
            if let Some(reference) = field.struct_raw.get_mut(offset..offset + width) {
                reference[..4].copy_from_slice(&[0xFF; 4]);
                reference[width - 4..].copy_from_slice(&[0xFF; 4]);
            }
        }
        TagFieldType::CharBlockIndex => { let _ = field.set(TagFieldData::CharBlockIndex(-1)); }
        TagFieldType::CustomCharBlockIndex => { let _ = field.set(TagFieldData::CustomCharBlockIndex(-1)); }
        TagFieldType::ShortBlockIndex => { let _ = field.set(TagFieldData::ShortBlockIndex(-1)); }
        TagFieldType::CustomShortBlockIndex => { let _ = field.set(TagFieldData::CustomShortBlockIndex(-1)); }
        TagFieldType::LongBlockIndex => { let _ = field.set(TagFieldData::LongBlockIndex(-1)); }
        TagFieldType::CustomLongBlockIndex => { let _ = field.set(TagFieldData::CustomLongBlockIndex(-1)); }
        TagFieldType::Struct => {
            if let Some(sub) = field.as_struct_mut() {
                default_new_element_fields(sub);
            }
        }
        TagFieldType::Array => {
            if let Some(mut array) = field.as_array_mut() {
                array.for_each_element_mut(default_new_element_fields);
            }
        }
        _ => {}
    });
}

/// Mutable counterpart of [`TagStruct`].
pub struct TagStructMut<'a> {
    layout: &'a TagLayout,
    struct_data: &'a mut TagStructData,
    struct_raw: &'a mut [u8],
    endian: Endian,
}

impl<'a> TagStructMut<'a> {
    /// Re-borrow as a read-only [`TagStruct`] for inspection.
    pub fn as_ref(&self) -> TagStruct<'_> {
        TagStruct {
            layout: self.layout,
            struct_data: &*self.struct_data,
            struct_raw: &*self.struct_raw,
            endian: self.endian,
            origin: None,
        }
    }

    /// Set (`on`) or clear the bits of flags field `field` that `names` name,
    /// each matched as [`TagField::flag`] matches, leaving every other bit as
    /// it was. Returns how many of `names` named a bit and were written: 0
    /// when the field is absent, is not a flags field, or could not be
    /// written. A name no bit answers to is skipped.
    pub fn set_flags(&mut self, field: &str, names: &[&str], on: bool) -> usize {
        let Some(mut field) = self.field_mut(field) else {
            return 0;
        };
        let view = field.as_ref();
        let Some(mut value) = view.value() else {
            return 0;
        };
        if !matches!(
            value,
            TagFieldData::ByteFlags { .. } | TagFieldData::WordFlags { .. } | TagFieldData::LongFlags { .. }
        ) {
            return 0;
        }
        let layout_field = &view.layout.fields[view.field_index];
        let written = names
            .iter()
            .filter_map(|name| find_option_index(view.layout, layout_field, name))
            .filter(|&bit| value.set_flag_bit(bit, on))
            .count();
        if written == 0 || field.set(value).is_err() {
            return 0;
        }
        written
    }

    /// Resolve a single field by name (case-sensitive, no path
    /// descent).
    pub fn field_mut(&mut self, name: &str) -> Option<TagFieldMut<'_>> {
        let field_index = find_field(self.layout, self.struct_data, name)?;
        Some(TagFieldMut {
            layout: self.layout,
            struct_data: &mut *self.struct_data,
            struct_raw: &mut *self.struct_raw,
            field_index,
            endian: self.endian,
        })
    }

    /// Resolve the field at `position` in [`TagStruct::fields`] order (same
    /// padding/terminator filtering) for mutation. The only way to reach an
    /// **unnamed** field — e.g. Halo 2's inline sound `data` blobs, which carry
    /// no field name and so can't be addressed via [`Self::field_mut`].
    ///
    /// `position` counts only the fields [`TagStruct::fields`] yields, so it
    /// is **not** [`TagField::ordinal`], which counts padding too: pass
    /// `fields().position(..)`, never `field.ordinal()`.
    pub fn field_at_mut(&mut self, position: usize) -> Option<TagFieldMut<'_>> {
        let field_index = self.as_ref().fields().nth(position)?.field_index;
        Some(TagFieldMut {
            layout: self.layout,
            struct_data: &mut *self.struct_data,
            struct_raw: &mut *self.struct_raw,
            field_index,
            endian: self.endian,
        })
    }

    /// Resolve a `/`-separated field path. Mirrors
    /// [`TagStruct::field_path`].
    pub fn field_path_mut(&mut self, path: &str) -> Option<TagFieldMut<'_>> {
        let cursor = crate::tag_files::tag_field_resolve::lookup_mut_from_struct(
            self.layout, &mut *self.struct_data, &mut *self.struct_raw, path,
        )?;
        Some(TagFieldMut {
            layout: self.layout,
            struct_data: cursor.struct_data,
            struct_raw: cursor.struct_raw,
            field_index: cursor.field_index,
            endian: self.endian,
        })
    }

    /// Resolve a structured [`crate::TagFieldPath`] to a mutable field handle.
    /// Equivalent to rendering it and calling
    /// [`field_path_mut`](Self::field_path_mut).
    pub fn field_path_at_mut(&mut self, path: &crate::TagFieldPath) -> Option<TagFieldMut<'_>> {
        self.field_path_mut(&path.to_string())
    }

    /// Walk the struct's fields in declaration order, yielding a
    /// mutable handle for each. Mirrors [`TagStruct::fields`]'s
    /// filtering (skips padding, explanations, terminators, unknown).
    ///
    /// Uses a visitor closure rather than returning an iterator
    /// because each yielded [`TagFieldMut`] reborrows through `self`
    /// — Rust's borrow checker rules out giving out multiple
    /// simultaneous `&mut` iterators.
    pub fn for_each_field_mut<F>(&mut self, mut f: F)
    where
        F: FnMut(TagFieldMut<'_>),
    {
        let layout = self.layout;
        let endian = self.endian;
        let struct_index = self.struct_data.struct_index as usize;
        let start = layout.struct_layouts[struct_index].first_field_index as usize;

        let mut i = start;
        loop {
            let ft = layout.fields[i].field_type;
            if ft == TagFieldType::Terminator {
                break;
            }
            if !ft.is_hidden() {
                f(TagFieldMut {
                    layout,
                    struct_data: &mut *self.struct_data,
                    struct_raw: &mut *self.struct_raw,
                    field_index: i,
                    endian,
                });
            }
            i += 1;
        }
    }
}

/// Mutable counterpart of [`TagField`].
pub struct TagFieldMut<'a> {
    layout: &'a TagLayout,
    struct_data: &'a mut TagStructData,
    struct_raw: &'a mut [u8],
    field_index: usize,
    endian: Endian,
}

impl<'a> TagFieldMut<'a> {
    /// Re-borrow as a read-only [`TagField`] for inspection.
    pub fn as_ref(&self) -> TagField<'_> {
        TagField {
            layout: self.layout,
            struct_data: &*self.struct_data,
            struct_raw: &*self.struct_raw,
            field_index: self.field_index,
            endian: self.endian,
            origin: None,
        }
    }

    /// Write `value`. Returns [`TagSetError::NotAssignable`] for
    /// container fields (struct/block/array/pageable_resource) —
    /// those must be mutated via [`TagFieldMut::as_struct_mut`] /
    /// `as_block_mut` / `as_array_mut` — and
    /// [`TagSetError::TypeMismatch`] when `value`'s variant is not the
    /// field's own type ([`TagFieldData::field_type`]): the bytes are
    /// written at the value's width, so a mismatch would overrun or
    /// under-fill the field. Nothing is written on error.
    pub fn set(&mut self, value: TagFieldData) -> Result<(), TagSetError> {
        let field = &self.layout.fields[self.field_index];
        let ft = field.field_type;
        if matches!(
            ft,
            TagFieldType::Struct
                | TagFieldType::Block
                | TagFieldType::Array
                | TagFieldType::PageableResource,
        ) {
            return Err(TagSetError::NotAssignable);
        }
        let got = value.field_type();
        let value = if got == ft {
            value
        } else {
            match self.coerce_integer(&value) {
                Some(coerced) => coerced,
                // The coercion reads the current value to learn the field's
                // integer type; when the bytes are not there, that is the
                // reason, not the type.
                None if self.as_ref().value().is_none() => return Err(TagSetError::Absent),
                None => {
                    return Err(TagSetError::TypeMismatch { expected: ft.name(), got: got.name() });
                }
            }
        };
        let size = field.byte_width(self.layout);
        if let TagFieldData::Custom(bytes) = &value
            && bytes.len() != size
        {
            return Err(TagSetError::SizeMismatch { expected: size, got: bytes.len() });
        }
        self.struct_data.set_field(self.layout, &mut *self.struct_raw, self.field_index, value, self.endian)
    }

    /// `value` as this field's own integer type, when both are integers and it
    /// fits. Integer-shaped fields differ between games and layouts (`mesh
    /// index` is a short integer in one and a short block index in another; a
    /// field widens from long to int64), and writers that carry a number
    /// across them would otherwise be refused. It fits when the field's range
    /// holds it, or when the two types are the same width, which writes the
    /// same bits a same-width write always did. Enums, flags and every other
    /// type still have to match exactly.
    fn coerce_integer(&self, value: &TagFieldData) -> Option<TagFieldData> {
        let number = value.integer()?;
        let current = self.as_ref().value()?;
        current.integer()?;
        // The low 64 bits, as a bit-cast: a `qword` above `i64::MAX` is still
        // the same eight bytes an `int64` holds, and the width test below
        // accepts it. Any value an integer field holds fits in 64 bits.
        let coerced = current.with_int(number as i64)?;
        let fits = coerced.integer() == Some(number);
        let same_width = integer_width(value) == integer_width(&coerced);
        (fits || same_width).then_some(coerced)
    }

    /// Point an enum field at the option named `name`, matched as
    /// [`TagField::option_index`] matches: the stored name, else the one
    /// option shown as (or once called) `name`. Option names carry markup,
    /// so this is how a typed name becomes a stored value, never a raw
    /// comparison.
    ///
    /// [`TagSetError::NoSuchOption`] when the field is not an enum, no option
    /// answers to `name`, several different ones do, or the option's index
    /// does not fit the field's width; nothing is written then.
    pub fn set_option(&mut self, name: &str) -> Result<(), TagSetError> {
        let no_such_option = || TagSetError::NoSuchOption { name: name.to_owned() };
        let field = &self.layout.fields[self.field_index];
        let index = find_option_index(self.layout, field, name).ok_or_else(no_such_option)?;
        let stored = Some(self.as_ref().flag_from_bit(index).to_owned());
        let value = match field.field_type {
            TagFieldType::CharEnum => TagFieldData::CharEnum {
                value: i8::try_from(index).map_err(|_| no_such_option())?,
                name: stored,
            },
            TagFieldType::ShortEnum => TagFieldData::ShortEnum {
                value: i16::try_from(index).map_err(|_| no_such_option())?,
                name: stored,
            },
            TagFieldType::LongEnum => TagFieldData::LongEnum {
                value: i32::try_from(index).map_err(|_| no_such_option())?,
                name: stored,
            },
            _ => return Err(no_such_option()),
        };
        self.set(value)
    }

    /// Look up a single flag by name and return a mutable handle.
    pub fn flag_mut(&mut self, name: &str) -> Option<TagFlagMut<'_>> {
        let field = &self.layout.fields[self.field_index];
        let bit = find_option_index(self.layout, field, name)?;
        Some(TagFlagMut {
            field: TagFieldMut {
                layout: self.layout,
                struct_data: &mut *self.struct_data,
                struct_raw: &mut *self.struct_raw,
                field_index: self.field_index,
                endian: self.endian,
            },
            bit,
        })
    }

    /// Same shape-vs-missing distinction as [`TagField::as_struct`] —
    /// Returns `None` either when this isn't a struct field OR when
    /// its sub-chunk is missing on the loaded tag.
    pub fn as_struct_mut(&mut self) -> Option<TagStructMut<'_>> {
        if self.layout.fields[self.field_index].field_type != TagFieldType::Struct {
            return None;
        }
        let field_index = self.field_index;
        let endian = self.endian;
        let (struct_data, struct_raw) = self
            .struct_data
            .nested_struct_mut(self.layout, &mut *self.struct_raw, field_index)?;
        Some(TagStructMut { layout: self.layout, struct_data, struct_raw, endian })
    }

    /// Same shape-vs-missing distinction as [`TagField::as_block`].
    ///
    /// A block another version of the tag still shares is copied here, once:
    /// its rows and entries, with its own child blocks still shared. So an
    /// edit copies the blocks on its path and no other, and every block it
    /// did not reach stays the same allocation in both versions.
    pub fn as_block_mut(&mut self) -> Option<TagBlockMut<'_>> {
        if self.layout.fields[self.field_index].field_type != TagFieldType::Block {
            return None;
        }
        let content = sub_chunk_mut(self.layout, self.struct_data, self.field_index)?;
        if let TagSubChunkContent::EmptyBlock { block_index, flags } = *content {
            *content = TagSubChunkContent::Block(Arc::new(TagBlockData {
                block_index,
                flags,
                raw_data: TagPayload::Own(Vec::new()),
                endian: self.endian,
                elements: TagBlockElements::default(),
                classic: None,
            }));
        }
        let TagSubChunkContent::Block(block) = content else {
            return None;
        };
        Some(TagBlockMut { layout: self.layout, block_data: Arc::make_mut(block) })
    }

    /// Same shape-vs-missing distinction as [`TagField::as_array`].
    pub fn as_array_mut(&mut self) -> Option<TagArrayMut<'_>> {
        let field = &self.layout.fields[self.field_index];
        if field.field_type != TagFieldType::Array {
            return None;
        }
        let array_layout_index = field.definition;
        let array_def = &self.layout.array_layouts[array_layout_index as usize];
        let element_size = self.layout.struct_layouts[array_def.struct_index as usize].size;
        let start = self.struct_data.field_offset(self.layout, self.field_index);

        let TagSubChunkContent::Array(elements) = sub_chunk_mut(self.layout, self.struct_data, self.field_index)?
        else {
            return None;
        };
        // Clamp against a truncated parent element exactly as `as_array`
        // does: a Halo 2 element stored shorter than its layout can end
        // part-way through the array, and the element accessors below
        // bounds-check against this shorter slice.
        if start >= self.struct_raw.len() {
            return None;
        }
        let end = (start + elements.len() * element_size).min(self.struct_raw.len());
        let array_raw = &mut self.struct_raw[start..end];
        Some(TagArrayMut {
            layout: self.layout,
            array_layout_index,
            array_raw,
            elements,
            endian: self.endian,
        })
    }

    /// The resource definition this field declares, if it is a
    /// `pageable_resource`.
    fn resource_definition(&self) -> Option<crate::TagResourceDefinition<'_>> {
        let field = &self.layout.fields[self.field_index];
        (field.field_type == TagFieldType::PageableResource)
            .then(|| crate::TagResourceDefinition::new(self.layout, field.definition as usize))
    }

    /// Replace this field's sub-chunk content, inserting an entry if the field
    /// has none yet.
    fn set_sub_chunk(&mut self, content: TagSubChunkContent) {
        if let Some(entry) = sub_chunk_mut(self.layout, self.struct_data, self.field_index) {
            *entry = content;
            return;
        }
        self.struct_data
            .push_sub_chunk(TagSubChunkEntry { field_index: Some(self.field_index as u32), content });
    }

    /// Move `source`'s pageable resource onto this field: payload bytes
    /// verbatim, layout indices retargeted onto this tag's schema.
    ///
    /// Refuses unless the two resource definitions describe the same shape all
    /// the way down. That gate is the whole safety argument, and it is a shape
    /// comparison rather than a GUID one on purpose — struct GUIDs track a
    /// definition's lineage, not its current size, and the animation-graph
    /// corpus contains a struct carrying one GUID at two different sizes.
    ///
    /// Past the header struct the payload is an opaque codec stream that
    /// nothing here can reinterpret, so "verbatim" is not a shortcut: any
    /// transformation would be a bug. What does change is the tree of layout
    /// indices wrapping it, which are positions in the *source* tag's tables
    /// and would name different fields when read against this one.
    ///
    /// Takes the borrowed [`TagResource`] rather than an owned snapshot
    /// deliberately. A `model_animation_graph` payload runs to well over a
    /// hundred megabytes; an intermediate copy would make peak memory three
    /// times the source instead of twice.
    pub fn copy_resource_from(
        &mut self,
        source: &TagResource<'_>,
    ) -> Result<(), TagResourceCopyError> {
        let target = self
            .resource_definition()
            .ok_or(TagResourceCopyError::NotAResourceField)?;

        let (exploded, struct_data) = match source.chunk {
            // Clearing is the honest translation of "the source had none".
            TagResourceChunk::Null => {
                self.set_sub_chunk(TagSubChunkContent::Resource(Box::new(TagResourceChunk::Null)));
                return Ok(());
            }
            TagResourceChunk::Xsync { .. } => return Err(TagResourceCopyError::XsyncNotSupported),
            TagResourceChunk::Exploded { exploded, struct_data, .. } => (exploded, struct_data),
        };

        if source.endian != self.endian {
            return Err(TagResourceCopyError::EndianMismatch);
        }

        let map = crate::tag_files::schema_compat::struct_trees_are_wire_identical(
            source.definition().struct_definition(),
            target.struct_definition(),
        )
        .map_err(|mismatch| TagResourceCopyError::LayoutMismatch(Box::new(mismatch)))?;

        let retargeted = crate::tag_files::tag_data::retarget_struct_data(struct_data, &map, self.layout)?;

        // The eight inline bytes at the field's own offset are a runtime handle
        // stub the engine refills at load. Carrying them is the more faithful
        // reading of "move this resource" than zeroing them, and either is safe.
        let start = self.struct_data.field_offset(self.layout, self.field_index);
        let width = source.inline_bytes().len().min(self.struct_raw.len().saturating_sub(start));
        if let Some(inline) = self.struct_raw.get_mut(start..start + width) {
            inline.copy_from_slice(&source.inline_bytes()[..width]);
        }

        self.set_sub_chunk(TagSubChunkContent::Resource(Box::new(TagResourceChunk::Exploded {
            exploded: exploded.clone(),
            struct_data: retargeted,
            // Dropped on purpose: it describes where a monolithic cache kept
            // the payload, it is never written back, and the hydrated form
            // serializes as a plain `tgrc` regardless.
            xsync_state: None,
        })));
        Ok(())
    }

    /// Walk an `Exploded` resource's header struct for mutation — the
    /// post-copy hook for re-pointing tag references and string ids inside a
    /// payload that has already been moved.
    pub fn as_resource_struct_mut(&mut self) -> Option<TagStructMut<'_>> {
        let field = &self.layout.fields[self.field_index];
        if field.field_type != TagFieldType::PageableResource {
            return None;
        }
        // An out-of-range resource definition is real in shipped tags.
        let resource_layout = self.layout.resource_layouts.get(field.definition as usize)?;
        let struct_size = self.layout.struct_layouts[resource_layout.struct_index as usize].size;
        let TagSubChunkContent::Resource(resource) = sub_chunk_mut(self.layout, self.struct_data, self.field_index)?
        else {
            return None;
        };
        // A hydrated monolithic resource has no header struct.
        let TagResourceChunk::Exploded { exploded, struct_data, xsync_state: None } = &mut **resource else {
            return None;
        };
        // Unlike every other struct, an exploded resource's header bytes live at
        // the head of its own payload rather than in the enclosing block's
        // raw region.
        if exploded.len() < struct_size {
            return None;
        }
        Some(TagStructMut {
            layout: self.layout,
            struct_data,
            struct_raw: &mut exploded.to_mut()[..struct_size],
            endian: self.endian,
        })
    }

    /// Give this resource field an empty payload of its own declared shape,
    /// ready to be filled in through [`Self::as_resource_struct_mut`].
    ///
    /// For a resource being built rather than copied. A 360 monolithic build
    /// keeps an animation graph's payload as a flat control-data buffer, so
    /// there is no exploded resource to copy from -- the members have to be read
    /// out of it and written into a payload made here.
    pub fn init_resource(&mut self) -> Result<(), TagResourceCopyError> {
        let field = &self.layout.fields[self.field_index];
        if field.field_type != TagFieldType::PageableResource {
            return Err(TagResourceCopyError::NotAResourceField);
        }
        // An out-of-range resource definition is real in shipped tags; such a
        // field has no shape to build.
        let struct_index = self
            .layout
            .resource_layouts
            .get(field.definition as usize)
            .ok_or(TagResourceCopyError::NotAResourceField)?
            .struct_index as usize;
        let struct_size = self.layout.struct_layouts[struct_index].size;
        // In the tag's own byte order, as the header struct reached through
        // `as_resource_struct_mut` is read and written.
        let struct_data =
            crate::tag_files::tag_data::TagStructData::new_default(self.layout, struct_index, self.endian);
        self.set_sub_chunk(TagSubChunkContent::Resource(Box::new(TagResourceChunk::Exploded {
            exploded: TagPayload::Own(vec![0u8; struct_size]),
            struct_data,
            xsync_state: None,
        })));
        Ok(())
    }

    /// Reset this resource field to the null shape.
    pub fn clear_resource(&mut self) -> Result<(), TagResourceCopyError> {
        if self.resource_definition().is_none() {
            return Err(TagResourceCopyError::NotAResourceField);
        }
        self.set_sub_chunk(TagSubChunkContent::Resource(Box::new(TagResourceChunk::Null)));
        Ok(())
    }

    /// Seed an exploded resource with a default header struct and `payload`
    /// appended after it.
    ///
    /// Test-only. Real exploded resources arrive from a tag on disk or from
    /// monolithic-cache hydration; this exists so the copy path can be tested
    /// without either an editing kit or a cache, which CI has neither of.
    #[cfg(test)]
    pub(crate) fn seed_exploded_resource(&mut self, payload: &[u8]) -> Option<()> {
        let field = &self.layout.fields[self.field_index];
        if field.field_type != TagFieldType::PageableResource {
            return None;
        }
        let struct_index =
            self.layout.resource_layouts[field.definition as usize].struct_index as usize;
        let struct_size = self.layout.struct_layouts[struct_index].size;
        let mut exploded = vec![0u8; struct_size];
        exploded.extend_from_slice(payload);
        self.set_sub_chunk(TagSubChunkContent::Resource(Box::new(TagResourceChunk::Exploded {
            exploded: TagPayload::Own(exploded),
            struct_data: TagStructData::new_default(self.layout, struct_index, self.endian),
            xsync_state: None,
        })));
        Some(())
    }
}

/// Mutable counterpart of [`TagBlock`]. All structural edits
/// (`add`/`insert`/`delete`/`clear`) funnel through here so callers
/// never touch `TagBlockData` directly.
pub struct TagBlockMut<'a> {
    layout: &'a TagLayout,
    block_data: &'a mut TagBlockData,
}

impl<'a> TagBlockMut<'a> {
    /// The schema side of this block — its block definition.
    /// Bridges to the [`crate::tag_files::tag_group_definitions`] facade.
    pub fn definition(&self) -> crate::TagBlockDefinition<'_> {
        crate::TagBlockDefinition::new(self.layout, self.block_data.block_index as usize)
    }

    /// Number of elements currently in this block.
    pub fn len(&self) -> usize { self.block_data.elements.len() }

    /// `true` when this block has zero elements.
    pub fn is_empty(&self) -> bool { self.block_data.elements.is_empty() }

    /// Mutable handle to the element at `index`. `None` if out of range.
    pub fn element_mut(&mut self, index: usize) -> Option<TagStructMut<'_>> {
        if index >= self.block_data.elements.len() {
            return None;
        }
        let size = self.block_data.element_size(self.layout);
        let start = index * size;
        let endian = self.block_data.endian;
        let struct_data = &mut self.block_data.elements[index];
        let struct_raw = &mut self.block_data.raw_data.to_mut()[start..start + size];
        Some(TagStructMut { layout: self.layout, struct_data, struct_raw, endian })
    }

    /// Walk the block's elements in order, yielding a mutable handle
    /// for each. Visitor-closure form for the same borrow-checker
    /// reason as [`TagStructMut::for_each_field_mut`].
    pub fn for_each_element_mut<F>(&mut self, mut f: F)
    where
        F: FnMut(TagStructMut<'_>),
    {
        let layout = self.layout;
        let size = self.block_data.element_size(layout);
        let endian = self.block_data.endian;
        let count = self.block_data.elements.len();
        let rows = self.block_data.raw_data.to_mut();
        for i in 0..count {
            let start = i * size;
            let struct_data = &mut self.block_data.elements[i];
            let struct_raw = &mut rows[start..start + size];
            f(TagStructMut { layout, struct_data, struct_raw, endian });
        }
    }

    /// Append a default-initialized element. Returns its new index.
    ///
    /// Block-index fields are initialized to `NONE` (-1), not the raw zero-fill's
    /// `0`, and tag references to the engine's empty reference — see
    /// `default_new_element_fields`.
    pub fn add_element(&mut self) -> usize {
        self.block_data.add_element(self.layout);
        let index = self.block_data.elements.len() - 1;
        if let Some(element) = self.element_mut(index) {
            default_new_element_fields(element);
        }
        index
    }

    /// Insert a default element at `index`. Error on out-of-range
    /// (valid range is `0..=len`).
    ///
    /// Block-index fields are initialized to `NONE` (-1), not the raw zero-fill's
    /// `0`, and tag references to the engine's empty reference — see
    /// `default_new_element_fields`.
    pub fn insert_element(&mut self, index: usize) -> Result<(), TagIndexError> {
        let len = self.block_data.elements.len();
        if index > len {
            return Err(TagIndexError::OutOfRange { index, len });
        }
        self.block_data.insert_element(self.layout, index);
        if let Some(element) = self.element_mut(index) {
            default_new_element_fields(element);
        }
        Ok(())
    }

    /// Duplicate element `index`, placing the copy at `index + 1`.
    /// Returns the copy's index.
    pub fn duplicate_element(&mut self, index: usize) -> Result<usize, TagIndexError> {
        let len = self.block_data.elements.len();
        if index >= len {
            return Err(TagIndexError::OutOfRange { index, len });
        }
        self.block_data.duplicate_element(self.layout, index);
        Ok(index + 1)
    }

    /// Remove the element at `index`. Error on out-of-range.
    pub fn delete_element(&mut self, index: usize) -> Result<(), TagIndexError> {
        let len = self.block_data.elements.len();
        if index >= len {
            return Err(TagIndexError::OutOfRange { index, len });
        }
        self.block_data.remove_element(self.layout, index);
        Ok(())
    }

    /// Make the block hold exactly `len` elements: remove from the end, or
    /// append default elements as [`Self::add_element`] makes them. Elements
    /// below `len` are kept as they are.
    pub fn resize(&mut self, len: usize) {
        while self.block_data.elements.len() > len {
            let last = self.block_data.elements.len() - 1;
            self.block_data.remove_element(self.layout, last);
        }
        while self.block_data.elements.len() < len {
            self.add_element();
        }
    }

    /// Swap elements at `i` and `j`.
    pub fn swap_elements(&mut self, i: usize, j: usize) -> Result<(), TagIndexError> {
        let len = self.block_data.elements.len();
        if i >= len {
            return Err(TagIndexError::OutOfRange { index: i, len });
        }
        if j >= len {
            return Err(TagIndexError::OutOfRange { index: j, len });
        }
        self.block_data.swap_elements(self.layout, i, j);
        Ok(())
    }

    /// Move the element at `from` to final position `to` (Vec::remove
    /// + Vec::insert semantics).
    pub fn move_element(&mut self, from: usize, to: usize) -> Result<(), TagIndexError> {
        let len = self.block_data.elements.len();
        if from >= len {
            return Err(TagIndexError::OutOfRange { index: from, len });
        }
        if to >= len {
            return Err(TagIndexError::OutOfRange { index: to, len });
        }
        self.block_data.move_element(self.layout, from, to);
        Ok(())
    }

    /// Remove every element.
    pub fn clear(&mut self) { self.block_data.clear(); }

    /// Layout struct index for this block's elements.
    pub fn element_struct_index(&self) -> u32 {
        self.layout.block_layouts[self.block_data.block_index as usize].struct_index
    }

    /// Insert a copy of `element` at `index`, shifting later elements right.
    pub fn paste_element(
        &mut self,
        index: usize,
        element: &TagBlockElement,
    ) -> Result<usize, TagPasteError> {
        let len = self.block_data.elements.len();
        if index > len {
            return Err(TagPasteError::OutOfRange { index, len });
        }
        if element.endian != self.block_data.endian {
            return Err(TagPasteError::EndianMismatch);
        }
        let size = self.block_data.element_size(self.layout);
        if element.struct_index != self.element_struct_index()
            || element.raw.len() != size
            || element.layout_fingerprint
                != struct_tree_fingerprint(self.layout, self.element_struct_index())
        {
            return Err(TagPasteError::Incompatible);
        }
        let insert_offset = index * size;
        // A previously-empty H2 block has no header; the encoder writes one
        // in its engine's width when the block is saved non-empty.
        self.block_data.mark_classic_structural_dirty();
        self.block_data
            .raw_data
            .to_mut()
            .splice(insert_offset..insert_offset, element.raw.iter().copied());
        self.block_data.elements.insert(index, element.data.clone());
        Ok(index)
    }
}

/// Mutable counterpart of [`TagArray`]. Arrays are fixed-count, so no
/// add/remove — only per-element mutation.
pub struct TagArrayMut<'a> {
    layout: &'a TagLayout,
    array_layout_index: u32,
    array_raw: &'a mut [u8],
    elements: &'a mut [TagStructData],
    endian: Endian,
}

impl<'a> TagArrayMut<'a> {
    /// The schema side of this array — its array definition.
    /// Bridges to the [`crate::tag_files::tag_group_definitions`] facade.
    pub fn definition(&self) -> crate::TagArrayDefinition<'_> {
        crate::TagArrayDefinition::new(self.layout, self.array_layout_index as usize)
    }

    /// Schema-declared element count.
    pub fn len(&self) -> usize { self.elements.len() }

    /// `true` when the schema declares zero elements (rare but
    /// permitted).
    pub fn is_empty(&self) -> bool { self.elements.is_empty() }

    /// Mutable handle to the element at `index`. `None` if out of range.
    pub fn element_mut(&mut self, index: usize) -> Option<TagStructMut<'_>> {
        if index >= self.elements.len() {
            return None;
        }
        let size = element_struct_size(self.layout, self.array_layout_index);
        let start = index * size;
        // Clamp against a truncated parent (array_raw may be short), as
        // `TagArray::element` does.
        if start >= self.array_raw.len() {
            return None;
        }
        let end = (start + size).min(self.array_raw.len());
        let struct_data = &mut self.elements[index];
        let struct_raw = &mut self.array_raw[start..end];
        Some(TagStructMut { layout: self.layout, struct_data, struct_raw, endian: self.endian })
    }

    /// Swap elements at `i` and `j`. Arrays are fixed-count so
    /// reordering is the only structural edit available.
    pub fn swap(&mut self, i: usize, j: usize) -> Result<(), TagIndexError> {
        let len = self.elements.len();
        if i >= len {
            return Err(TagIndexError::OutOfRange { index: i, len });
        }
        if j >= len {
            return Err(TagIndexError::OutOfRange { index: j, len });
        }
        if i == j {
            return Ok(());
        }
        let size = element_struct_size(self.layout, self.array_layout_index);
        let (lo, hi) = if i < j { (i, j) } else { (j, i) };
        let hi_start = hi * size;
        // A truncated parent does not carry every element's bytes; moving
        // a partial element would mix two elements' fields.
        if hi_start + size > self.array_raw.len() {
            return Err(TagIndexError::OutOfRange { index: hi, len: self.array_raw.len() / size.max(1) });
        }
        self.elements.swap(i, j);
        crate::tag_files::tag_data::swap_element_bytes(&mut *self.array_raw, lo, hi, size);
        Ok(())
    }

    /// Overwrite element `index` in place with `element` (copy/paste replace).
    /// Arrays are fixed-count, so this is the only paste available — it never
    /// changes the element count. The source must share this array's element
    /// struct, endian, and size.
    pub fn replace_element(
        &mut self,
        index: usize,
        element: &TagBlockElement,
    ) -> Result<(), TagPasteError> {
        let len = self.elements.len();
        if index >= len {
            return Err(TagPasteError::OutOfRange { index, len });
        }
        let element_struct_index =
            self.layout.array_layouts[self.array_layout_index as usize].struct_index;
        if element.struct_index != element_struct_index
            || element.layout_fingerprint
                != struct_tree_fingerprint(self.layout, element_struct_index)
        {
            return Err(TagPasteError::Incompatible);
        }
        if element.endian != self.endian {
            return Err(TagPasteError::EndianMismatch);
        }
        let size = element_struct_size(self.layout, self.array_layout_index);
        if element.raw.len() != size {
            return Err(TagPasteError::Incompatible);
        }
        let start = index * size;
        // A truncated parent may not carry this element's bytes at all.
        let Some(raw) = self.array_raw.get_mut(start..start + size) else {
            return Err(TagPasteError::OutOfRange { index, len });
        };
        raw.copy_from_slice(&element.raw);
        if !self.elements[index].keeps_tree_on_paste_of(&element.data) {
            self.elements[index] = element.data.clone();
        }
        Ok(())
    }

    /// Walk the array's elements in order, yielding a mutable handle
    /// for each. Visitor-closure form mirroring
    /// [`TagBlockMut::for_each_element_mut`].
    pub fn for_each_element_mut<F>(&mut self, mut f: F)
    where
        F: FnMut(TagStructMut<'_>),
    {
        let layout = self.layout;
        let size = element_struct_size(layout, self.array_layout_index);
        let endian = self.endian;
        let count = self.elements.len();
        for i in 0..count {
            // Clamp against a truncated parent, as `TagArray::iter` does.
            let start = (i * size).min(self.array_raw.len());
            let end = (start + size).min(self.array_raw.len());
            let struct_data = &mut self.elements[i];
            let struct_raw = &mut self.array_raw[start..end];
            f(TagStructMut { layout, struct_data, struct_raw, endian });
        }
    }
}

/// Mutable single-flag handle.
pub struct TagFlagMut<'a> {
    field: TagFieldMut<'a>,
    bit: u32,
}

impl<'a> TagFlagMut<'a> {
    /// This bit's stored option name, markup included (see
    /// [`crate::tag_files::tag_field_names::option_display_name`] for the name to show).
    pub fn name(&self) -> &str {
        self.field.as_ref().flag_from_bit(self.bit)
    }

    /// Bit position (0-based) within the flags field.
    pub fn bit(&self) -> u32 { self.bit }

    /// `true` if this bit is currently set.
    pub fn is_set(&self) -> bool {
        self.field.as_ref().flag_is_set(self.bit)
    }

    /// Set or clear this bit. [`TagSetError::Absent`] when the field's bytes
    /// are not in this element, or when the field's value is not a flags
    /// value at all.
    pub fn set(&mut self, on: bool) -> Result<(), TagSetError> {
        let mut value = self.field.as_ref().value().ok_or(TagSetError::Absent)?;
        if !value.set_flag_bit(self.bit, on) {
            return Err(TagSetError::Absent);
        }
        self.field.set(value)
    }

    /// Toggle and return the new state.
    pub fn toggle(&mut self) -> Result<bool, TagSetError> {
        let new_state = !self.is_set();
        self.set(new_state)?;
        Ok(new_state)
    }
}

impl<'a> TagField<'a> {
    /// Resolve bit `bit`'s display name via this field's string list.
    /// Internal helper shared between [`TagFlag::name`] and
    /// [`TagFlagMut::name`].
    fn flag_from_bit(&self, bit: u32) -> &'a str {
        let field = &self.layout.fields[self.field_index];
        let Some(&string_offset) = crate::tag_files::tag_fields::checked_string_list_offsets(self.layout, field)
            .and_then(|offsets| offsets.get(bit as usize)) else {
            return "";
        };
        self.layout.get_string(string_offset).unwrap_or("")
    }
}

//================================================================================
// Errors
//================================================================================

/// Whether bit `bit` of `bits` is set; false for a bit past 64.
fn bit_is_set(bits: u64, bit: u32) -> bool {
    bits.checked_shr(bit).is_some_and(|rest| rest & 1 != 0)
}

/// The width in bytes of an integer-shaped value, `None` for anything else.
fn integer_width(value: &TagFieldData) -> Option<u8> {
    use TagFieldData as D;
    Some(match value {
        D::CharInteger(_) | D::ByteInteger(_) | D::CharBlockIndex(_) | D::CustomCharBlockIndex(_) => 1,
        D::ShortInteger(_) | D::WordInteger(_) | D::ShortBlockIndex(_) | D::CustomShortBlockIndex(_) => 2,
        D::LongInteger(_) | D::DwordInteger(_) | D::LongBlockIndex(_) | D::CustomLongBlockIndex(_) => 4,
        D::Int64Integer(_) | D::QwordInteger(_) => 8,
        _ => return None,
    })
}

/// Failure modes for [`TagFieldMut::set`].
#[derive(Debug)]
pub enum TagSetError {
    /// The supplied [`TagFieldData`] variant doesn't match the
    /// field's schema type. Both are field-type names as
    /// [`TagFieldType::name`] spells them.
    TypeMismatch { expected: &'static str, got: &'static str },
    /// The field is a container — use `as_block_mut()` / etc.
    NotAssignable,
    /// A [`TagFieldData::Custom`] value whose byte count is not the
    /// field's declared size.
    SizeMismatch { expected: usize, got: usize },
    /// The field's bytes are not all present in this element — a
    /// classic element stored shorter than its definition — or the
    /// sub-chunk that holds its value is missing.
    Absent,
    /// A by-name write ([`TagFieldMut::set_option`]) named no option of the
    /// field: it has no options, none answers to the name, several
    /// different ones do, or the option's index does not fit the field.
    NoSuchOption { name: String },
}

impl std::fmt::Display for TagSetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TypeMismatch { expected, got } => write!(f, "expected a {expected} value, got a {got}"),
            Self::NotAssignable => f.write_str("a struct, block, array or resource field cannot be assigned a value"),
            Self::SizeMismatch { expected, got } => write!(f, "expected {expected} bytes, got {got}"),
            Self::Absent => f.write_str("the field's storage is not present in this element"),
            Self::NoSuchOption { name } => write!(f, "the field has no option named {name:?}"),
        }
    }
}

impl std::error::Error for TagSetError {}

/// Failure modes for block / array structural edits.
#[derive(Debug)]
pub enum TagIndexError {
    /// An index argument was outside the block / array's `0..len` range.
    OutOfRange { index: usize, len: usize },
}

impl std::fmt::Display for TagIndexError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::OutOfRange { index, len } => write!(f, "index {index} is out of range for {len} elements"),
        }
    }
}

impl std::error::Error for TagIndexError {}

#[cfg(test)]
mod binary_payload_tests {
    use super::{TagField, TagFieldType, TagSubChunkContent};
    use crate::{TagFieldData, TagFile};

    #[test]
    fn api_interop_borrows_the_stored_payload() {
        let tag = TagFile::new(crate::test_kits::definition("halo4_mcc/polyart_asset.json")).unwrap();
        let root = tag.root();
        let field = root.field("vertex buffer interop").unwrap();
        let Some(TagSubChunkContent::ApiInterop(stored)) = field.sub_chunk() else {
            panic!("expected an interop sub-chunk");
        };
        let (bytes, endian) = field.as_api_interop().unwrap();
        assert!(std::ptr::eq(bytes, stored.as_slice()));
        let Some(TagFieldData::ApiInterop(owned)) = field.value() else {
            panic!("expected an interop value");
        };
        assert_eq!(bytes, owned.raw.as_slice());
        assert_eq!(endian, owned.endian);

        let other = root.fields().find(|field| field.field_type() != TagFieldType::ApiInterop).unwrap();
        assert!(other.as_api_interop().is_none());

        let mut without_chunks = field.struct_data.clone();
        without_chunks.sub_chunks = Box::new([]);
        let missing = TagField { struct_data: &without_chunks, ..field };
        assert!(missing.as_api_interop().is_none());
        assert!(missing.value().is_none());
    }
}

#[cfg(test)]
mod resource_copy_tests {
    use crate::tag_files::single_tag_file::TagFile;
    use std::path::PathBuf;

    fn definitions() -> PathBuf {
        crate::test_kits::definitions_root()
    }

    fn jmad(game: &str) -> TagFile {
        TagFile::new(definitions().join(game).join("model_animation_graph.json"))
            .unwrap_or_else(|error| panic!("build {game} jmad: {error}"))
    }

    /// A recognizable stand-in for a compressed animation blob: long enough to
    /// straddle chunk boundaries, and byte-varied so a misaligned copy shows up
    /// as a difference rather than as a run of matching zeroes.
    fn payload() -> Vec<u8> {
        (0..4096u32).map(|i| (i.wrapping_mul(31) >> 3) as u8).collect()
    }

    /// Seed a resource on the first `tag resource groups` element and return
    /// the tag.
    fn with_seeded_resource(mut tag: TagFile, payload: &[u8]) -> TagFile {
        {
            let mut root = tag.root_mut();
            let mut groups_field = root
                .field_path_mut("tag resource groups")
                .expect("jmad declares tag resource groups");
            let mut groups = groups_field.as_block_mut().expect("it is a block");
            let index = groups.add_element();
            let mut element = groups.element_mut(index).expect("the element we just added");
            let mut resource = element
                .field_path_mut("tag_resource")
                .expect("a resource group holds a tag_resource");
            resource
                .seed_exploded_resource(payload)
                .expect("tag_resource is a pageable resource");
        }
        tag
    }

    /// The claim the whole Reach-to-Campaign-Evolved animation import rests on,
    /// tested without an editing kit: an exploded resource moved between the two
    /// games' layouts survives a write/read round trip byte-for-byte.
    ///
    /// This is the load-bearing assertion. The copy rewrites every layout index
    /// in the payload's struct tree while touching none of its bytes, and the
    /// writer emits sub-chunks by variant and position without ever reading
    /// those indices. If that reasoning is wrong, the payload comes back
    /// different here.
    #[test]
    fn a_resource_copied_across_games_survives_a_round_trip() {
        let blob = payload();
        let reach = with_seeded_resource(jmad("haloreach_mcc"), &blob);
        let mut evolved = with_seeded_resource(jmad("haloce_evolved"), &[]);

        {
            let source_root = reach.root();
            let source = source_root
                .field_path("tag resource groups[0]/tag_resource")
                .expect("the resource we seeded")
                .as_resource()
                .expect("it is a resource");

            let mut target_root = evolved.root_mut();
            let mut target = target_root
                .field_path_mut("tag resource groups[0]/tag_resource")
                .expect("the destination resource field");
            target
                .copy_resource_from(&source)
                .expect("the two games declare the jmad resource identically");
        }

        let written = evolved.write_to_bytes().expect("serialize the copied tag");
        let reopened = TagFile::read_from_bytes(&written).expect("read the copied tag back");
        let root = reopened.root();
        let resource = root
            .field_path("tag resource groups[0]/tag_resource")
            .expect("the resource survived the write")
            .as_resource()
            .expect("still a resource");

        let payload_back = resource.exploded_payload().expect("an exploded resource");
        assert!(
            payload_back.ends_with(&blob),
            "the animation payload must come back byte-for-byte: {} bytes in, {} out",
            blob.len(),
            payload_back.len(),
        );
    }

    /// The gate. Halo 3 packs animation sizes into a 16-byte struct where Reach
    /// and Campaign Evolved use 68, so the copy must refuse rather than write a
    /// payload the destination would read at the wrong offsets.
    #[test]
    fn a_resource_is_refused_when_the_layouts_disagree() {
        let reach = with_seeded_resource(jmad("haloreach_mcc"), &payload());
        let mut halo3 = with_seeded_resource(jmad("halo3_mcc"), &[]);

        let source_root = reach.root();
        let source = source_root
            .field_path("tag resource groups[0]/tag_resource")
            .expect("the resource we seeded")
            .as_resource()
            .expect("it is a resource");

        let mut target_root = halo3.root_mut();
        let mut target = target_root
            .field_path_mut("tag resource groups[0]/tag_resource")
            .expect("the destination resource field");
        let error = target
            .copy_resource_from(&source)
            .expect_err("Halo 3 packs animation sizes differently");
        assert!(
            matches!(error, super::TagResourceCopyError::LayoutMismatch(_)),
            "{error}",
        );
    }

    /// `layout_matches` answers whether two games lay a resource out the same
    /// way: Reach and Campaign Evolved agree, Reach and Halo 3 do not. It
    /// does not run `copy_resource_from`, whose other refusals (endian, xsync,
    /// nested resources) `layout_matches` does not model.
    #[test]
    fn layout_matches_compares_resource_layouts_across_games() {
        let reach = with_seeded_resource(jmad("haloreach_mcc"), &[1, 2, 3]);
        let root = reach.root();
        let source = root
            .field_path("tag resource groups[0]/tag_resource")
            .expect("the resource we seeded")
            .as_resource()
            .expect("it is a resource");

        for (game, expected) in [("haloce_evolved", true), ("halo3_mcc", false)] {
            let other = jmad(game);
            let other_root = other.root();
            let target = other_root
                .field_path("tag resource groups")
                .expect("jmad declares tag resource groups")
                .as_block()
                .expect("it is a block")
                .definition()
                .struct_definition()
                .fields()
                .find_map(|field| field.as_resource())
                .expect("a resource group declares a tag_resource");
            assert_eq!(
                source.layout_matches(&target),
                expected,
                "{game}",
            );
        }
    }
}

#[cfg(test)]
mod set_type_tests {
    use super::TagSetError;
    use crate::tag_files::tag_fields::TagFieldData;
    use crate::tag_files::single_tag_file::TagFile;
    use crate::math::Rectangle2d;

    /// A Halo 3 GUI model widget: its root holds `render depth bias`, a
    /// `short integer`, directly ahead of the `bounds 720p` rectangle.
    fn widget() -> TagFile {
        let definition = &crate::test_kits::definition("halo3_mcc/gui_model_widget_definition.json");
        TagFile::new(definition).unwrap_or_else(|error| panic!("build widget: {error}"))
    }

    fn bounds(tag: &TagFile) -> Option<TagFieldData> {
        tag.root().field("bounds 720p").and_then(|field| field.value())
    }

    #[test]
    fn a_value_of_another_type_is_refused_and_writes_nothing() {
        let mut tag = widget();
        let before = format!("{:?}", bounds(&tag));

        // Four bytes aimed at a two-byte field.
        let result = tag
            .root_mut()
            .field_mut("render depth bias")
            .expect("render depth bias")
            .set(TagFieldData::LongInteger(0x7fff_7fff));
        assert!(
            matches!(result, Err(TagSetError::TypeMismatch { expected: "short integer", got: "long integer" })),
            "{result:?}"
        );
        assert_eq!(format!("{:?}", bounds(&tag)), before, "the neighbouring field changed");
        assert!(matches!(
            tag.root().field("render depth bias").and_then(|field| field.value()),
            Some(TagFieldData::ShortInteger(0))
        ));
    }

    #[test]
    fn a_value_of_the_field_type_is_written() {
        let mut tag = widget();
        tag.root_mut()
            .field_mut("render depth bias")
            .expect("render depth bias")
            .set(TagFieldData::ShortInteger(-7))
            .expect("same type");
        let rectangle = Rectangle2d { top: 1, left: 2, bottom: 3, right: 4 };
        tag.root_mut()
            .field_mut("bounds 720p")
            .expect("bounds 720p")
            .set(TagFieldData::Rectangle2d(rectangle))
            .expect("same type");
        assert!(matches!(
            tag.root().field("render depth bias").and_then(|field| field.value()),
            Some(TagFieldData::ShortInteger(-7))
        ));
        assert!(matches!(
            bounds(&tag),
            Some(TagFieldData::Rectangle2d(Rectangle2d { top: 1, left: 2, bottom: 3, right: 4 }))
        ));
    }

    /// Integer-shaped fields differ between games and layouts (a `mesh index`
    /// is a short integer in one and a short block index in another), so an
    /// integer of another shape is written as the field's own type when it
    /// fits. A value that does not fit, and anything that is not an integer,
    /// is still refused.
    #[test]
    fn an_integer_of_another_shape_is_written_as_the_fields_own_type_when_it_fits() {
        let mut tag = widget();
        let read = |tag: &TagFile| tag.root().field("render depth bias").and_then(|field| field.value());
        tag.root_mut()
            .field_mut("render depth bias")
            .expect("render depth bias")
            .set(TagFieldData::LongInteger(-7))
            .expect("a long that fits a short");
        assert!(matches!(read(&tag), Some(TagFieldData::ShortInteger(-7))));
        tag.root_mut()
            .field_mut("render depth bias")
            .expect("render depth bias")
            .set(TagFieldData::ShortBlockIndex(5))
            .expect("a block index of the same width");
        assert!(matches!(read(&tag), Some(TagFieldData::ShortInteger(5))));
        let result = tag
            .root_mut()
            .field_mut("render depth bias")
            .expect("render depth bias")
            .set(TagFieldData::ShortEnum { value: 1, name: None });
        assert!(matches!(result, Err(TagSetError::TypeMismatch { .. })), "{result:?}");
        assert!(matches!(read(&tag), Some(TagFieldData::ShortInteger(5))), "nothing written");
    }

    #[test]
    fn a_sub_chunk_value_for_an_inline_field_is_refused() {
        let mut tag = widget();
        let result = tag
            .root_mut()
            .field_mut("render depth bias")
            .expect("render depth bias")
            .set(TagFieldData::Data(vec![1, 2, 3]));
        assert!(matches!(result, Err(TagSetError::TypeMismatch { .. })), "{result:?}");
    }

    /// `enum_is` answers for the option the field holds and no other, and
    /// for nothing on a name the list lacks or a field that is not an enum.
    #[test]
    fn an_enum_is_the_option_it_holds() {
        let halo3 = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../definitions/halo3_mcc");
        let mut flare = TagFile::new(halo3.join("lens_flare.json")).unwrap();
        let direction = "occlusion offset direction";
        let mut root = flare.root_mut();
        root.field_path_mut(direction).unwrap().set(TagFieldData::ShortEnum { value: 1, name: None }).unwrap();
        let field = flare.root().field(direction).unwrap();
        assert!(field.enum_is("marker forward"));
        assert!(!field.enum_is("toward viewer"));
        assert!(!field.enum_is("missing"));
        assert!(!flare.root().field("flags").unwrap().enum_is("marker forward"), "flags are not an enum");
    }

    /// A field is a function when its definition says so, not when its bytes
    /// happen to parse as one: a Halo 3 bitmap's processed pixels can.
    #[test]
    fn only_function_data_reads_as_a_function() {
        let halo3 = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../definitions/halo3_mcc");
        let function = crate::default_function_definition_bytes(crate::io::Endian::Le);
        let mut bitmap = TagFile::new(halo3.join("bitmap.json")).unwrap();
        let mut root = bitmap.root_mut();
        root.field_path_mut("processed pixel data").unwrap().set(TagFieldData::Data(function.clone())).unwrap();
        let pixels = bitmap.root().field_path("processed pixel data").unwrap();
        assert!(!pixels.is_function_data());
        assert!(pixels.as_function().is_none(), "pixels that parse as a function read as one");

        let mut widget = TagFile::new(halo3.join("gui_widget_color_animation_definition.json")).unwrap();
        let mut root = widget.root_mut();
        root.field_path_mut("default function/data").unwrap().set(TagFieldData::Data(function)).unwrap();
        let data = widget.root().field_path("default function/data").unwrap();
        assert!(data.is_function_data());
        assert!(data.as_function().is_some());
    }

    #[test]
    fn the_errors_read_as_sentences() {
        let error = TagSetError::TypeMismatch { expected: "short integer", got: "long integer" };
        assert_eq!(error.to_string(), "expected a short integer value, got a long integer");
        let error: &dyn std::error::Error = &super::TagIndexError::OutOfRange { index: 3, len: 2 };
        assert_eq!(error.to_string(), "index 3 is out of range for 2 elements");
    }
}

#[cfg(test)]
mod enum_reads {
    use crate::EnumRead;
    use crate::tag_files::tag_fields::TagFieldData;
    use crate::TagFile;

    /// The typed half of a `beam_system`'s `profile shape`, whose layout options are
    /// exactly these three. `typed_enums`' own tests use the same mapping, and the
    /// derive list is what the blanket `SchemaEnum` impl needs.
    #[derive(Clone, Copy, PartialEq, Eq, Debug,
             num_derive::FromPrimitive, num_derive::ToPrimitive,
             strum::EnumString, strum::IntoStaticStr, strum::VariantArray)]
    #[strum(ascii_case_insensitive)]
    #[repr(i8)]
    enum BeamProfileShape {
        #[strum(serialize = "aligned ribbon")] AlignedRibbon = 0,
        #[strum(serialize = "cross")]          Cross = 1,
        #[strum(serialize = "n-gon")]          NGon = 2,
    }

    /// A `beam_system` with one beam, which is the shape the audit's case needs:
    /// three options in the layout, and a value we choose in the tag.
    fn one_beam() -> TagFile {
        let mut tag =
            TagFile::new(crate::test_kits::definition("halo3_mcc/beam_system.json")).expect("a beam_system");
        let mut root = tag.root_mut();
        let mut block_field = root.field_path_mut("beams").expect("the beams block");
        let mut beams = block_field.as_block_mut().expect("beams is a block");
        assert_eq!(beams.add_element(), 0, "a fresh beam_system starts empty");
        tag
    }

    fn set_profile_shape(tag: &mut TagFile, value: i8, name: Option<&str>) {
        let mut root = tag.root_mut();
        let mut block_field = root.field_path_mut("beams").expect("the beams block");
        let mut beams = block_field.as_block_mut().expect("beams is a block");
        let mut beam = beams.element_mut(0).expect("the beam");
        let stored = match name {
            Some(n) => TagFieldData::CharEnum { value, name: Some(n.to_owned()) },
            None => TagFieldData::CharEnum { value, name: None },
        };
        beam.field_mut("profile shape")
            .expect("a profile shape field")
            .set(stored)
            .expect("the value is storable");
    }

    /// An enum value past the end of the tag's option list degrades; it does not end
    /// the process.
    ///
    /// This is the case the audit measured against the H3 corpus: three
    /// `profile shape` options in the layout and a fourth value in the tag. Every
    /// reader here goes through `enum_value`, and the call sites that wrote
    /// `.unwrap_or_default()` were written for a degraded read that could never
    /// happen — the accessor panicked on the way to `None`, taking the tag read and
    /// anything walking a folder of them with it. On b4e48a9 this test aborts in
    /// `Enum::resolve` rather than reaching the assertion.
    #[test]
    fn an_out_of_range_enum_value_degrades_instead_of_taking_the_process_down() {
        let mut tag = one_beam();
        set_profile_shape(&mut tag, 3, None);

        let read: Option<EnumRead<BeamProfileShape, i8>> = {
            let root = tag.root();
            root.field("beams")
                .and_then(|beams| beams.as_block())
                .and_then(|beams| beams.element(0))
                .expect("the beam")
                .enum_value("profile shape")
        };

        assert!(
            matches!(read, Some(EnumRead::Unknown { raw: 3, stored: None })),
            "an out-of-range value read as {read:?}"
        );
    }

    /// A name the layout knows and this build has no variant for is the other half
    /// of the same report, and the case the render-method readers actually met: a
    /// three-option H3 list where the Rust enum had not caught up.
    ///
    /// `PartialProfileShape` is that build — the same field, the same valid value,
    /// one option short. Value 2 is in range for the layout, so the tag keeps its
    /// name for it ("n-gon"), and the resolution is what fails. Before, that was a
    /// panic; on b4e48a9 this test aborts in `Enum::resolve` before reaching the
    /// assertion.
    #[test]
    fn an_option_this_build_never_mapped_degrades_too() {
        /// The layout's three options, minus the one this build never mapped.
        #[derive(Clone, Copy, PartialEq, Eq, Debug,
                 num_derive::FromPrimitive, num_derive::ToPrimitive,
                 strum::EnumString, strum::IntoStaticStr, strum::VariantArray)]
        #[strum(ascii_case_insensitive)]
        #[repr(i8)]
        enum PartialProfileShape {
            #[strum(serialize = "aligned ribbon")] AlignedRibbon = 0,
            #[strum(serialize = "cross")]          Cross = 1,
        }

        let mut tag = one_beam();
        // In range for the layout: the value keeps its embedded name.
        set_profile_shape(&mut tag, 2, Some("n-gon"));

        let read: Option<EnumRead<PartialProfileShape, i8>> = {
            let root = tag.root();
            root.field("beams")
                .and_then(|beams| beams.as_block())
                .and_then(|beams| beams.element(0))
                .expect("the beam")
                .enum_value("profile shape")
        };

        assert!(
            matches!(&read, Some(EnumRead::Unknown { raw: 2, stored: Some(name) }) if name == "n-gon"),
            "an unmapped option name read as {read:?}"
        );
    }

    /// And a value that is in range still resolves, so this cannot quietly become
    /// "nothing reads as an enum any more".
    #[test]
    fn an_in_range_enum_value_still_resolves() {
        let mut tag = one_beam();
        set_profile_shape(&mut tag, 2, Some("n-gon"));

        let read = {
            let root = tag.root();
            root.field("beams")
                .and_then(|beams| beams.as_block())
                .and_then(|beams| beams.element(0))
                .expect("the beam")
                .enum_value::<BeamProfileShape, i8>("profile shape")
        };

        let read = read.and_then(EnumRead::known);
        assert_eq!(read.expect("a known option resolves").get(), BeamProfileShape::NGon);
    }
}

#[cfg(test)]
mod element_paste_tests {
    use super::*;

    fn biped() -> TagFile {
        TagFile::new(crate::test_kits::definition("halo3_mcc/biped.json")).expect("H3 biped schema")
    }

    const SEATS: &str = "unit/seats";

    fn seats_struct_index(tag: &TagFile) -> usize {
        tag.root()
            .field_path(SEATS)
            .and_then(|f| f.as_block())
            .expect("unit/seats is a block")
            .definition()
            .struct_definition()
            .index()
    }

    fn block<'a>(tag: &'a TagFile, path: &str) -> TagBlock<'a> {
        tag.root().field_path(path).and_then(|field| field.as_block()).expect("a block")
    }

    fn add_element(tag: &mut TagFile, path: &str) {
        let mut root = tag.root_mut();
        let mut field = root.field_path_mut(path).expect("a block field");
        field.as_block_mut().expect("a block").add_element();
    }

    /// A copy of a tag shares its blocks, and an edit copies the blocks on its
    /// path and no other: what the edit did not reach stays one allocation in
    /// both, and that is how an unchanged block is told from a changed one.
    #[test]
    fn an_edit_copies_only_the_blocks_on_its_path() {
        const WEAPONS: &str = "unit/weapons";
        const HUDS: &str = "unit/seats[0]/unit hud interface";
        let mut before = biped();
        for path in [SEATS, WEAPONS, HUDS] {
            add_element(&mut before, path);
        }
        let mut after = before.clone();
        let same = |after: &TagFile, path: &str| {
            let held = |tag| block(tag, path).block_data.expect("a block with elements") as *const TagBlockData;
            std::ptr::eq(held(&before), held(after))
        };
        assert!(same(&after, SEATS) && same(&after, WEAPONS) && same(&after, HUDS), "a copy shares every block");

        let label = |tag: &TagFile| tag.root().elements(SEATS)[0].string_id("label").to_owned();
        {
            let mut root = after.root_mut();
            let mut field = root.field_path_mut("unit/seats[0]/label").expect("the seat's label");
            let string = "warthog_d".to_owned();
            field.set(TagFieldData::OldStringId(crate::tag_files::tag_fields::StringIdData { string })).expect("a string id");
        }
        assert_eq!((label(&before).as_str(), label(&after).as_str()), ("", "warthog_d"));
        assert!(!same(&after, SEATS), "the block that holds the label is the edited tag's own");
        assert!(same(&after, WEAPONS), "a block beside it is still shared");
        assert!(same(&after, HUDS), "and so is the one below it");
    }

    /// A field without elements owns no block. It still says what its
    /// elements would be, and takes a first one.
    #[test]
    fn a_block_without_elements_takes_one() {
        let mut tag = biped();
        let empty = block(&tag, SEATS);
        assert!(empty.is_empty() && empty.element(0).is_none() && empty.iter().next().is_none());
        let element = (empty.element_size(), empty.definition().struct_definition().index());
        add_element(&mut tag, SEATS);
        let filled = block(&tag, SEATS);
        assert_eq!(filled.len(), 1);
        assert_eq!((filled.element_size(), filled.definition().struct_definition().index()), element);
        assert_eq!(filled.element(0).map(|seat| seat.raw().len()), Some(element.0));
    }

    /// A snapshot whose element struct has the same index and byte size in
    /// the target, but whose tree differs below it, must not be pasted: its
    /// data names fields by positions in the layout it came from.
    #[test]
    fn an_element_from_a_layout_whose_tree_differs_is_refused() {
        let mut source = biped();
        {
            let mut root = source.root_mut();
            let mut field = root.field_path_mut(SEATS).expect("seats");
            field.as_block_mut().expect("block").add_element();
        }
        let snapshot = source
            .root()
            .field_path(SEATS)
            .and_then(|f| f.as_block())
            .and_then(|block| block.element_snapshot(0))
            .expect("snapshot");

        let mut same = biped();
        {
            let mut root = same.root_mut();
            let mut field = root.field_path_mut(SEATS).expect("seats");
            let mut block = field.as_block_mut().expect("block");
            assert_eq!(block.paste_element(0, &snapshot), Ok(0), "same layout pastes");
        }

        // A field renamed alone still pastes: tools of different versions
        // disagree on names while the bytes and the data tree read the same.
        let mut renamed = biped();
        let first = renamed.main_stream().layout.struct_layouts[seats_struct_index(&renamed)]
            .first_field_index as usize;
        let other_name = renamed.main_stream().layout.fields[first + 1].name_offset;
        Arc::make_mut(&mut renamed.main_stream_mut().layout).fields[first].name_offset = other_name;
        {
            let mut root = renamed.root_mut();
            let mut field = root.field_path_mut(SEATS).expect("seats");
            let mut block = field.as_block_mut().expect("block");
            assert_eq!(block.paste_element(0, &snapshot), Ok(0), "a renamed field pastes");
        }

        // A field whose type changed does not.
        let mut drifted = biped();
        let other_type = drifted.main_stream().layout.fields[first + 1].type_index;
        let drifted_layout = Arc::make_mut(&mut drifted.main_stream_mut().layout);
        if drifted_layout.fields[first].type_index == other_type {
            drifted_layout.fields[first].type_index = other_type.wrapping_add(1);
        } else {
            drifted_layout.fields[first].type_index = other_type;
        }
        let mut root = drifted.root_mut();
        let mut field = root.field_path_mut(SEATS).expect("seats");
        let mut block = field.as_block_mut().expect("block");
        assert_eq!(block.paste_element(0, &snapshot), Err(TagPasteError::Incompatible));
    }

    /// A parent element stored shorter than its layout (a truncated Halo 2
    /// element) can end part-way through an inline array. The mutable view
    /// clamps to the bytes present, as the read-only one does, instead of
    /// slicing past the end.
    #[test]
    fn a_mutable_array_view_clamps_to_a_truncated_parent() {
        let mut tag = TagFile::new(crate::test_kits::definition("halo3_mcc/model.json")).expect("H3 model schema");
        let name = tag
            .root()
            .fields()
            .find(|f| f.field_type() == TagFieldType::Array)
            .map(|f| crate::clean_field_name(f.name()).into_owned())
            .expect("the model root has an inline array");
        let stream = tag.main_stream_mut();
        let layout = &stream.layout;
        let block = &mut stream.data;
        let endian = block.endian;
        let struct_data = block.elements.first_mut().expect("root element");
        let first = layout.struct_layouts[struct_data.struct_index as usize].first_field_index as usize;
        let field_index = (first..layout.fields.len())
            .find(|&i| layout.fields[i].field_type == TagFieldType::Array)
            .expect("the array's field index");
        let start = struct_data.field_offset(layout, field_index);
        // One byte of the array survives.
        let struct_raw = &mut block.raw_data.to_mut()[0..start + 1];
        let mut root = TagStructMut { layout, struct_data, struct_raw, endian };
        let mut field = root.field_mut(&name).expect("the array field");
        let mut array = field.as_array_mut().expect("a partly present array is still an array");
        assert!(array.len() > 1, "the array must have more than one element to straddle");
        assert!(array.element_mut(1).is_none(), "an absent element is None, not a panic");
        let mut visited = 0;
        array.for_each_element_mut(|_| visited += 1);
        assert_eq!(visited, array.len());
    }

    /// A reference whose inline length word was cut off by a truncated
    /// element cannot take a path: the classic writer would emit the path
    /// with no length to find it by, so the setter refuses it.
    #[test]
    fn a_reference_whose_length_word_is_cut_off_refuses_a_path() {
        let mut tag = TagFile::new(crate::test_kits::definition("halo3_mcc/model.json")).expect("H3 model schema");
        let stream = tag.main_stream_mut();
        let layout = &stream.layout;
        let block = &mut stream.data;
        let endian = block.endian;
        let struct_data = block.elements.first_mut().expect("root element");
        let first = layout.struct_layouts[struct_data.struct_index as usize].first_field_index as usize;
        let field_index = (first..layout.fields.len())
            .find(|&i| layout.fields[i].field_type == TagFieldType::TagReference)
            .expect("the model root has a tag reference");
        let name = crate::clean_field_name(layout.get_string(layout.fields[field_index].name_offset).unwrap_or_default()).into_owned();
        let start = struct_data.field_offset(layout, field_index);
        // The group survives; the length word does not.
        let struct_raw = &mut block.raw_data.to_mut()[0..start + 4];
        let mut root = TagStructMut { layout, struct_data, struct_raw, endian };
        let mut field = root.field_mut(&name).expect("the reference field");
        let value = TagFieldData::TagReference(crate::tag_files::tag_fields::TagReferenceData {
            group_tag_and_name: Some((u32::from_be_bytes(*b"mode"), "objects\\x\\x".to_owned())),
        });
        assert!(matches!(field.set(value), Err(TagSetError::Absent)));
    }

    /// A flag bit whose field's bytes were cut off by a truncated element
    /// says so rather than quietly doing nothing.
    #[test]
    fn setting_a_flag_whose_bytes_are_absent_is_an_error() {
        let mut tag = TagFile::new(crate::test_kits::definition("halo3_mcc/model.json")).expect("H3 model schema");
        let stream = tag.main_stream_mut();
        let layout = &stream.layout;
        let block = &mut stream.data;
        let endian = block.endian;
        let struct_data = block.elements.first_mut().expect("root element");
        let first = layout.struct_layouts[struct_data.struct_index as usize].first_field_index as usize;
        let field_index = (first..layout.fields.len())
            .take_while(|&i| layout.fields[i].field_type != TagFieldType::Terminator)
            .find(|&i| matches!(
                layout.fields[i].field_type,
                TagFieldType::ByteFlags | TagFieldType::WordFlags | TagFieldType::LongFlags,
            ))
            .expect("the model root has a flags field");
        let name = crate::clean_field_name(layout.get_string(layout.fields[field_index].name_offset).unwrap_or_default()).into_owned();
        let flag = field_option_names(layout, &layout.fields[field_index])
            .next()
            .expect("the flags field names a bit");
        let start = struct_data.field_offset(layout, field_index);
        let struct_raw = &mut block.raw_data.to_mut()[0..start];
        let mut root = TagStructMut { layout, struct_data, struct_raw, endian };
        let mut field = root.field_mut(&name).expect("the flags field");
        let mut bit = field.flag_mut(flag).expect("the first bit");
        assert!(matches!(bit.set(true), Err(TagSetError::Absent)));
    }

    /// A same-width integer is accepted whatever its value: a `qword` above
    /// `i64::MAX` is the same eight bytes an `int64` field holds.
    #[test]
    fn a_qword_above_the_signed_range_sets_an_int64_field_bit_for_bit() {
        let mut tag = TagFile::new(crate::test_kits::definition("halo3_mcc/bitmap.json")).expect("H3 bitmap schema");
        let mut root = tag.root_mut();
        let mut field = root.field_mut("bitmaps").expect("bitmaps");
        let mut block = field.as_block_mut().expect("a block");
        block.add_element();
        let mut image = block.element_mut(0).expect("the image");
        let mut address = image.field_mut("runtime tag base address").expect("an int64 field");
        address.set(TagFieldData::QwordInteger(u64::MAX)).expect("same width is accepted");
        assert!(matches!(address.as_ref().value(), Some(TagFieldData::Int64Integer(-1))));
    }

    /// `resize` grows with default elements and shrinks from the end,
    /// keeping the elements below the new length.
    #[test]
    fn resize_grows_and_shrinks_from_the_end() {
        let mut tag = TagFile::new(crate::test_kits::definition("halo3_mcc/bitmap.json")).expect("H3 bitmap schema");
        let mut root = tag.root_mut();
        let mut field = root.field_mut("bitmaps").expect("bitmaps");
        let mut block = field.as_block_mut().expect("a block");
        block.resize(3);
        assert_eq!(block.len(), 3);
        let mut first = block.element_mut(0).expect("the first image");
        first.field_mut("runtime tag base address").expect("an int64 field").set(TagFieldData::Int64Integer(7)).expect("set it");
        block.resize(1);
        assert_eq!(block.len(), 1);
        let first = block.element_mut(0).expect("the kept image");
        assert!(matches!(
            first.as_ref().field("runtime tag base address").and_then(|f| f.value()),
            Some(TagFieldData::Int64Integer(7))
        ));
        block.resize(0);
        assert_eq!(block.len(), 0);
    }

    /// A named math field that exists with another type reads as missing,
    /// rather than panicking: an older layout can give a name another type.
    #[test]
    fn a_math_reader_given_a_field_of_another_type_returns_its_default() {
        fn find_vector(value: TagStruct<'_>, depth: usize) -> Option<(TagStruct<'_>, String)> {
            for field in value.fields() {
                if field.field_type() == TagFieldType::RealVector3d {
                    return Some((value, crate::clean_field_name(field.name()).into_owned()));
                }
            }
            if depth == 0 {
                return None;
            }
            value.fields().find_map(|field| find_vector(field.as_struct()?, depth - 1))
        }
        let tag = biped();
        let (holder, name) = find_vector(tag.root(), 4).expect("a real_vector_3d in the biped");
        assert!(holder.field(&name).is_some(), "{name} must resolve for this to test anything");
        assert_eq!(holder.read_point3d(&name), crate::math::RealPoint3d::ZERO);
    }
}

#[cfg(test)]
mod by_name_writes {
    use super::TagSetError;
    use crate::tag_files::tag_fields::TagFieldData;
    use crate::TagFile;

    fn bitmap() -> TagFile {
        TagFile::new(crate::test_kits::definition("haloreach_mcc/bitmap.json")).expect("a Reach bitmap")
    }

    /// An enum is pointed at an option by the name the editors show, its
    /// `#help` left out, and a name no option has is refused, not guessed.
    #[test]
    fn set_option_writes_the_option_its_name_shows() {
        let mut tag = bitmap();
        let mut root = tag.root_mut();
        let mut field = root.field_mut("curve mode").expect("curve mode");
        field.set_option("force PRETTY").expect("an option the field has");
        assert!(matches!(field.as_ref().value(), Some(TagFieldData::CharEnum { value: 2, .. })));
        assert!(field.as_ref().enum_is("force PRETTY"));
        assert!(matches!(
            field.set_option("force UGLY"),
            Err(TagSetError::NoSuchOption { name }) if name == "force UGLY"
        ));
        assert!(matches!(field.as_ref().value(), Some(TagFieldData::CharEnum { value: 2, .. })));
        let mut usage = root.field_mut("curve mode").expect("curve mode");
        usage.set_option("choose best").expect("the first option");
        assert!(matches!(usage.as_ref().value(), Some(TagFieldData::CharEnum { value: 0, .. })));
    }

    /// Flags are set and cleared by name, markup and all: Reach spells the
    /// interop bit `using tag_interop and tag_resource!*#FOR INTERNAL USE ONLY`.
    #[test]
    fn set_flags_touches_only_the_named_bits() {
        let mut tag = bitmap();
        let mut root = tag.root_mut();
        root.field_mut("Flags")
            .expect("Flags")
            .set(TagFieldData::WordFlags { value: 0b1_0011, names: Vec::new() })
            .expect("a word flags value");
        assert_eq!(root.set_flags("Flags", &["using tag_interop and tag_resource", "no such bit"], false), 1);
        let value = |root: &crate::TagStructMut<'_>| match root.as_ref().field("Flags").and_then(|f| f.value()) {
            Some(TagFieldData::WordFlags { value, .. }) => value,
            other => panic!("Flags read {other:?}"),
        };
        assert_eq!(value(&root), 0b0_0011);
        assert_eq!(root.set_flags("Flags", &["dither when compressing"], true), 1);
        assert_eq!(value(&root), 0b0_0111);
        assert_eq!(root.set_flags("Flags", &["no such bit"], true), 0);
        assert_eq!(root.set_flags("no such field", &["dither when compressing"], true), 0);
        assert_eq!(root.set_flags("curve mode", &["force FAST"], true), 0, "an enum is not flags");
    }
}

#[cfg(test)]
mod name_lookup_tests {
    use crate::tag_files::single_tag_file::TagFile;

    /// A Halo CE sound: its root holds `random pitch bounds` (real bounds)
    /// ahead of the `pitch ranges` block, and names carrying `:units#help`.
    fn sound() -> TagFile {
        let definition = &crate::test_kits::definition("haloce_mcc/sound.json");
        TagFile::new(definition).unwrap_or_else(|error| panic!("build sound: {error}"))
    }

    #[test]
    fn field_ci_matches_the_whole_clean_name_in_any_case() {
        let tag = sound();
        let root = tag.root();
        let field = root.field_ci("Skip Fraction").expect("skip fraction");
        // Layouts drop a name's `#help` text, so the stored name is plain.
        assert_eq!(field.name(), "skip fraction");
        assert!(root.field_ci("MINIMUM distance").is_some());
        // Disagreeing cases: part of a name, and a name with its markup.
        assert!(root.field_ci("skip").is_none());
        assert!(root.field_ci("minimum distance:world units").is_none());
    }

    #[test]
    fn containing_lookups_take_the_first_match_and_blocks_skip_other_fields() {
        let tag = sound();
        let root = tag.root();
        let first = root.field_containing("PITCH").expect("a pitch field");
        assert!(first.name().starts_with("random pitch bounds"), "{}", first.name());
        let block = root.block_containing("pitch").expect("pitch ranges");
        assert_eq!(block.len(), 0);
        // Disagreeing cases: a name no field contains, and one only a
        // non-block field contains.
        assert!(root.field_containing("vocali").is_none());
        assert!(root.block_containing("cone").is_none());
    }
}
