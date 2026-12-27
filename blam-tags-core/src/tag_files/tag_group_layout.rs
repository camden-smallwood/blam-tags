//! Tag layout: the schema attached to every tag file. A layout describes
//! the structs, blocks, fields, and field types used to interpret the
//! tag's payload bytes. It lives in the `blay` chunk (wrapping the `tgly`
//! chunk for v2/v3; flat for v1).
//!
//! Everything here is *schema*, not instance data. Per-tag values live in
//! [`crate::tag_files::tag_data`], which dispatches on the [`TagFieldType`] resolved on
//! each [`TagFieldLayout`] during layout read.

use std::io::Write;
use std::sync::Arc;

use crate::error::TagReadError;
use crate::io::limits::check_available;
use crate::io::slice::{Cursor, OutOfBounds};
use crate::io::{check_count_matches_size, write_tag_chunk_content, write_tag_chunk_header};
use crate::tag_files::old_names::OldNames;
use crate::tag_files::read_plan::{ReadPlan, Want};
use crate::tag_files::single_tag_file_layout::{LayoutTables, SingleTagFileLayoutIdentifier};
use crate::tag_files::tag_fields::TagFieldType;
use crate::tag_files::tag_files_dx9::ClassicEngine;

/// An `sz[]` entry: a named list of strings, represented as a slice
/// into [`TagLayout::string_offsets`]. Used for enum/flags value names.
#[derive(Debug, Clone, Copy)]
pub struct TagStringList {
    /// `name_offset`-style index into [`TagLayout::string_data`] — the
    /// display name of this list (e.g. an enum type name).
    pub offset: u32,
    /// Number of entries in this list.
    pub count: u32,
    /// Index into [`TagLayout::string_offsets`] of the first entry.
    /// Entries `[first .. first + count]` are this list's strings.
    pub first: u32,
}

/// An `arr!` entry: a fixed-count inline array of a struct. Array
/// elements have no wrapping `tgst` — their raw bytes live inline in
/// the parent struct's `raw_data`, and their sub-chunks flow inline
/// into the parent's `tgst` content.
#[derive(Debug, Clone, Copy)]
pub struct TagArrayLayout {
    /// Offset into [`TagLayout::string_data`] of the array's name.
    pub name_offset: u32,
    /// Number of elements.
    pub count: u32,
    /// Index into [`TagLayout::struct_layouts`] of the element struct.
    pub struct_index: u32,
}

/// A `tgft` entry: a field-type registry record. Indexed by
/// [`TagFieldLayout::type_index`].
#[derive(Debug, Clone, Copy)]
pub struct TagFieldTypeLayout {
    /// Offset into [`TagLayout::string_data`] of the canonical type name
    /// (e.g. `"real point 3d"`), resolved at read time via
    /// [`TagFieldType::from_name`].
    pub name_offset: u32,
    /// Raw-data byte footprint of a field of this type. Used to advance
    /// the struct offset for primitives that don't need a sub-chunk.
    pub size: u32,
    /// Nonzero if fields of this type emit a sub-chunk inside their
    /// containing `tgst`. Used by [`TagLayout::get_struct_expected_children`]
    /// and as the bug-catching assertion in `read_sub_chunks`.
    pub needs_sub_chunk: u32,
}

/// A `gras` entry: one field within a struct definition. Serialized
/// form is 12 bytes (`name_offset` + `type_index` + `definition`); the
/// derived `field_type` and `offset` are computed at read time and are
/// not on the wire.
#[derive(Debug, Clone, Copy)]
pub struct TagFieldLayout {
    /// Offset into [`TagLayout::string_data`] of the field name.
    pub name_offset: u32,
    /// Index into [`TagLayout::field_types`].
    pub type_index: u32,
    /// Type-specific "definition" payload. For struct/block/array/
    /// pageable_resource/api_interop fields, indexes the matching
    /// definition table; for pad/skip, the byte count; for enum/flags,
    /// the `string_lists` index.
    pub definition: u32,
    /// Dispatch-ready resolved type. Set once during layout read; not
    /// serialized.
    pub field_type: TagFieldType,
    /// Byte offset of this field's raw data within its containing struct. Set
    /// after the layout is fully parsed (after struct sizes are known).
    pub offset: u32,
}

impl TagFieldLayout {
    /// Bytes a leaf field occupies in its struct. A `pad`, `skip` or `custom`
    /// field keeps its width in [`Self::definition`] -- a `tmpl` custom holds
    /// its expansion size there, as [`TagLayout::compute_struct_layout`]
    /// reads it -- because its type's own size is 0. Every other leaf takes
    /// its type's size. Not meaningful for struct, block or array fields,
    /// whose width comes from the definition they index.
    pub fn byte_width(&self, layout: &TagLayout) -> usize {
        match self.field_type {
            TagFieldType::Pad | TagFieldType::Skip | TagFieldType::Custom => self.definition as usize,
            _ => layout.field_types.get(self.type_index as usize).map_or(0, |t| t.size as usize),
        }
    }
}

/// A `blv2` entry (v2/v3) or half of a v1 `agro` record: names a block
/// whose elements are instances of a struct.
#[derive(Debug, Clone, Copy)]
pub struct TagBlockLayout {
    /// Position in [`TagLayout::block_layouts`]. Tracked so
    /// `crate::tag_files::tag_data::TagBlockData` can remember which block it came from.
    pub index: u32,
    /// Offset into [`TagLayout::string_data`] of the block name.
    pub name_offset: u32,
    /// Element-count cap from the schema. Not enforced here — preserved
    /// for roundtrip.
    pub max_count: u32,
    /// Index into [`TagLayout::struct_layouts`] of the element struct.
    pub struct_index: u32,
}

/// An `rcv2` entry: declares a pageable-resource field's shape.
#[derive(Debug, Clone, Copy)]
pub struct TagResourceLayout {
    /// Offset into [`TagLayout::string_data`] of the resource name.
    pub name_offset: u32,
    /// Unknown purpose; preserved verbatim.
    pub unknown: u32,
    /// Index into [`TagLayout::struct_layouts`] of the struct that
    /// wraps the resource payload when it's in
    /// `crate::tag_files::tag_data::TagResourceChunk::Exploded` form.
    pub struct_index: u32,
}

/// A `]==[` entry (v3 only): declares an api-interop field — an opaque
/// runtime-only pointer slot. Not parsed.
#[derive(Debug, Clone, Copy)]
pub struct TagInteropLayout {
    pub name_offset: u32,
    pub struct_index: u32,
    /// Stable identifier for the interop type across versions.
    pub guid: [u8; 16],
}

/// An `stv2` entry (v2/v3) or half of a v1 `agro` record: names a
/// struct and points at its first field. Size is derived at read time
/// by [`TagLayout::compute_struct_layout`] walking fields until the
/// terminator.
#[derive(Debug, Clone, Copy)]
pub struct TagStructLayout {
    /// Position in [`TagLayout::struct_layouts`]. Tracked so
    /// `crate::tag_files::tag_data::TagStructData` can remember which struct it came from.
    pub index: u32,
    /// Stable identifier for the struct type across layout versions.
    pub guid: [u8;16],
    /// Offset into [`TagLayout::string_data`] of the struct name.
    pub name_offset: u32,
    /// Index into [`TagLayout::fields`] of the first field in this
    /// struct; fields continue until a `Terminator`-typed field.
    pub first_field_index: u32,
    /// Derived field-packed size in bytes. Zero until
    /// [`TagLayout::compute_struct_layout`] runs. Not serialized.
    pub size: usize,
    /// Schema-version tag for the struct. Only present in V4 layouts
    /// (serialized as the trailing `u32` of an `stv4` record). Zero
    /// for V1/V2/V3 layouts.
    pub version: u32,
}

/// Counts at the top of the `blay` payload; each field here is the
/// length of the correspondingly named `Vec` on [`TagLayout`]. Which
/// fields are present depends on the block-layout version: v1 flattens
/// structs + blocks + fields into `aggregate_layout_count` records;
/// v2/v3 split them into the modern separate tables, and v3 adds
/// interop definitions.
#[derive(Debug, Clone, Default)]
pub struct TagLayoutHeader {
    /// Index into [`TagLayout::block_layouts`] of the root (tag
    /// group) block. The tag's root `bdat` interprets its elements
    /// through this block's struct. v2/v3 only.
    pub tag_group_block_index: u32,
    pub string_data_size: u32,
    pub string_offset_count: u32,
    pub string_list_count: u32,
    pub custom_block_index_search_names_count: u32,
    pub data_definition_name_count: u32,
    pub array_layout_count: u32,
    pub field_type_count: u32,
    pub field_count: u32,
    /// v1 only. Each aggregate record is a flat (guid, name, max_count,
    /// first_field_index) tuple that the reader splits into a paired
    /// [`TagStructLayout`] and [`TagBlockLayout`].
    pub aggregate_layout_count: u32,
    /// v2/v3 only.
    pub struct_layout_count: u32,
    /// v2/v3 only.
    pub block_layout_count: u32,
    /// v2/v3 only.
    pub resource_layout_count: u32,
    /// v3 only.
    pub interop_layout_count: u32,
}

/// The full `blay` chunk: a tag's schema plus its 24-byte payload
/// header (`root_data_size`, `guid`, `version`). The outer `blay`
/// chunk header is always version 2, even when the inner layout
/// payload `version` (1/2/3/4) differs.
///
/// All name-bearing records reference [`Self::string_data`] by byte
/// offset; use [`Self::get_string`] to resolve.
#[derive(Debug, Clone)]
pub struct TagLayout {
    /// The number of the build that wrote the layout, `u32::MAX` for an
    /// untracked one. With [`Self::guid`] it is the layout's identifier
    /// ([`SingleTagFileLayoutIdentifier`]), which differs from tag to tag
    /// though the rest is the same: a layout that several tags share holds 0
    /// here, and each tag keeps its own beside it.
    pub root_data_size: u32,
    /// The second half of the identifier: a guid made when the layout was
    /// written, zero where the build number says it all.
    pub guid: [u8; 16],
    /// Layout payload version (1, 2, 3, or 4). Distinct from the
    /// outer `blay` chunk-header version (always 2).
    pub version: u32,

    pub header: TagLayoutHeader,
    /// `str*` chunk — concatenated null-terminated UTF-8 strings. All
    /// `name_offset` fields elsewhere index into here.
    pub string_data: Vec<u8>,
    /// `sz+x` chunk — u32 offsets into `string_data`. Referenced by
    /// [`TagStringList::first`] to form enum/flags value lists.
    pub string_offsets: Vec<u32>,
    /// `sz[]` chunk — named string-list records.
    pub string_lists: Vec<TagStringList>,
    /// `csbn` chunk — offsets into `string_data` for custom
    /// block-index search names. Referenced by custom-block-index
    /// field `definition` values.
    pub custom_block_index_search_names_offsets: Vec<u32>,
    /// `dtnm` chunk — offsets into `string_data` for data-field
    /// type names (used to distinguish different `data` field flavors).
    pub data_definition_name_offsets: Vec<u32>,
    /// `arr!` chunk.
    pub array_layouts: Vec<TagArrayLayout>,
    /// `tgft` chunk.
    pub field_types: Vec<TagFieldTypeLayout>,
    /// `gras` chunk. Field definitions are stored flat; each struct's
    /// fields are the range `[first_field_index .. first_field_index +
    /// n]` where `n` is the count of fields up to and including the
    /// `Terminator`.
    pub fields: Vec<TagFieldLayout>,
    /// `blv2` chunk (v2/v3) or reconstructed from v1 aggregate records.
    pub block_layouts: Vec<TagBlockLayout>,
    /// `rcv2` chunk. Empty in v1.
    pub resource_layouts: Vec<TagResourceLayout>,
    /// `]==[` chunk. Empty in v1/v2.
    pub interop_layouts: Vec<TagInteropLayout>,
    /// `stv2` chunk (v2/v3) or reconstructed from v1 aggregate records.
    pub struct_layouts: Vec<TagStructLayout>,
    /// Classic Halo 2 only: per-struct 4-char group tag (0 = none),
    /// parallel to `struct_layouts`. Non-zero for inline structs that
    /// carry a 16-byte block-style header on disk (e.g. `MAPP`). Empty
    /// for MCC layouts (read from `blay`), which have no such headers.
    pub struct_tags: Vec<u32>,
    /// Classic Halo 2 only: per-base-struct version variant table,
    /// parallel to `struct_layouts`. `Some(v)` for a multi-version layout,
    /// where `v[n]` is the `struct_layouts` index of the variant for
    /// on-disk version `n` (gaps padded with the base index). `None` for
    /// single-version structs and for the variant entries themselves.
    /// Empty for MCC layouts. The classic decoder reads a block/struct
    /// header's version field and resolves the matching FieldSet variant.
    pub struct_version_table: Vec<Option<Vec<u32>>>,
    /// Which template group each `tmpl` custom field stands in for.
    ///
    /// A `custom` field tagged `tmpl` is a *hole* in a struct where another
    /// group's render method stands, inlined without a field list. The size
    /// recorded is the width the field really takes in the layout, which is
    /// 0 where the struct reaches its declared size without it (Halo 3 and
    /// Reach `particle`, Reach `beam_system` and `decal_system` name their
    /// render method in the struct that follows). What the hole does not say
    /// is *which* template stands there, and without that a comparison can
    /// only skip it and a converter can only guess whether two holes hold
    /// the same thing.
    ///
    /// Sparse and sorted by `field_index`, in the manner of [`Self::struct_tags`].
    /// **Empty for a layout parsed from a tag's own `blay`**: a shipped layout
    /// records the hole but not its provenance, so this is populated only by
    /// [`TagLayout::from_json`], which can read the template name out of the
    /// schema. Deliberately additive — it changes no size, field list or offset,
    /// so a tag still builds byte-for-byte the way the kits write it.
    pub tmpl_holes: Vec<TagTemplateHole>,
    /// Whether any struct is tagged ([`Self::struct_tags`] non-zero): a
    /// tagged inline struct carries its own version in a header, so an
    /// older Halo 2 tag can store it at another size than this layout gives
    /// it, and every later field moves. With none, a struct's bytes are
    /// exactly the layout's sizes and field offsets, so a field read skips
    /// the walk that measures inline structs. Computed where the layout is
    /// built from `struct_tags`, which nothing changes afterwards.
    pub has_versioned_structs: bool,
    /// The classic engine whose tags these definitions describe, from the
    /// `_meta.json` beside them: a Speartest tag's file header is Halo CE's,
    /// so only this says how its body is read (`engine_of`). `None`
    /// for an MCC game's definitions and a layout read from a tag.
    pub classic_engine: Option<ClassicEngine>,
    /// What was worked out from the fields above, as it was asked for: names,
    /// child slots, plans, adjusted forms. A copy starts without it, so a
    /// layout that is to be changed is copied first ([`Self::adjusted`]).
    pub(crate) tables: LayoutTables,
}

/// Which changed form of a layout [`TagLayout::adjusted`] is asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AdjustKey {
    /// The field offsets and widths of a Halo 2 engine older than `BLM!`.
    Engine(ClassicEngine),
    /// The same engine's sound root with the 44-byte playback struct.
    CompactSound(ClassicEngine),
    /// Today's names of fields and options that the layout stores under old
    /// ones: the address of the [`OldNames`], which the form keeps alive.
    OldNames(usize),
}

/// One `tmpl` custom hole: where it sits, what template fills it, how wide.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TagTemplateHole {
    /// Index into [`TagLayout::fields`].
    pub field_index: u32,
    /// Group tag of the template the hole resolves to (e.g. `?rmp`).
    pub group_tag: u32,
    /// Bytes the hole occupies — the template's inherited root-struct chain.
    /// Zero for a template that resolves to nothing, which is still worth
    /// recording: the hole has an identity even when it has no width.
    pub size: u32,
}

/// How deep [`TagLayout::read`] lets struct and array fields nest. No shipped
/// layout of any game nests structs, arrays and blocks together more than
/// nine deep (measured over every `definitions/` game); a deeper one is a
/// crafted or corrupt file, and following it would recurse until the stack
/// overflows, which aborts the process.
pub const MAX_STRUCT_NESTING: u32 = 64;

/// How many struct instances one struct may expand to — itself, its nested
/// structs and every array element — in a layout [`TagLayout::read`] accepts.
/// The largest in any shipped game is 699 (Halo 4 `globals`). Each instance is
/// built for every element read, so this bounds what one element can cost.
pub const MAX_STRUCT_INSTANCES: u64 = 1 << 14;

#[derive(Clone, Copy)]
enum Measure {
    Unvisited,
    InProgress,
    Done(u64, u64),
}

impl TagLayout {
    /// The template hole at `field_index`, if that field is one.
    pub fn template_hole(&self, field_index: usize) -> Option<&TagTemplateHole> {
        self.tmpl_holes
            .binary_search_by_key(&(field_index as u32), |hole| hole.field_index)
            .ok()
            .map(|position| &self.tmpl_holes[position])
    }

    /// Resolve a `name_offset` into the UTF-8 string at that position
    /// in [`Self::string_data`] (the stored data is null-terminated).
    /// Returns `None` for an out-of-range offset.
    pub fn get_string(&self, offset: u32) -> Option<&str> {
        let start_offset = offset as usize;
        let mut end_offset = start_offset;

        if start_offset >= self.string_data.len() {
            return None;
        }

        while end_offset < self.string_data.len() {
            if self.string_data[end_offset] == 0 {
                break;
            }

            end_offset += 1;
        }

        str::from_utf8(&self.string_data[start_offset..end_offset]).ok()
    }

    /// Whether a block of this struct is stored in the simple shape (`tgbl`
    /// flags bit 0: element bytes only, no `tgst` per element), as Halo 3
    /// MCC's tools store it: no field that writes a sub-chunk
    /// ([`Self::get_struct_expected_children`] is 0) and no `array` field.
    ///
    /// The array half is what [`Self::get_struct_expected_children`] alone
    /// misses: an array writes no chunk of its own, yet the tools store every
    /// block of a struct holding one complex. An H3EK census of 15,956,869
    /// blocks over 57,418 tags found this rule and the stored bit agree on
    /// every block, both ways; the expected-children count alone disagreed on
    /// 1,128,910 blocks of 15 definitions (`error_report_lines_block`,
    /// `gpu_color_block`, `volume_samples_block` and the rest, each holding
    /// an array of plain values).
    ///
    /// Measured on Halo 3 MCC only. New blocks are still created complex
    /// (`flags` 0), the shape every reader accepts; switching them to this
    /// rule waits on the other games' kits (Campaign Evolved's above all).
    pub fn struct_is_stored_simple(&self, struct_index: usize) -> bool {
        if self.get_struct_expected_children(struct_index) != 0 {
            return false;
        }
        let mut field_index = self.struct_layouts[struct_index].first_field_index as usize;
        loop {
            match self.fields[field_index].field_type {
                TagFieldType::Terminator => return true,
                TagFieldType::Array => return false,
                _ => field_index += 1,
            }
        }
    }

    /// Number of direct child chunks a struct produces when serialized — i.e. how many
    /// of its fields have `needs_sub_chunk` (struct/block/tag_reference/string_id/data/
    /// pageable/api_interop). Matches `_calculate_structure_expected_children_by_entry`
    /// in Blam-Creation-Suite (tag_file_reader.cpp).
    pub fn get_struct_expected_children(&self, struct_index: usize) -> u32 {
        self.tables.shape(self, struct_index).map_or(0, |shape| shape.expected_children)
    }

    /// The first field of a struct whose clean name
    /// ([`crate::tag_files::tag_field_names::clean_field_name`]) is `clean`.
    pub(crate) fn find_field(&self, struct_index: usize, clean: &str) -> Option<usize> {
        self.tables.named(self, struct_index, clean)?.first()
    }

    /// The first field of that name which can be entered: a struct, block,
    /// array or resource. A path step asks this, as Halo 2's definitions put a
    /// `custom` marker of the same name ahead of some structs.
    pub(crate) fn find_enterable(&self, struct_index: usize, clean: &str) -> Option<usize> {
        self.tables.named(self, struct_index, clean)?.enterable()
    }

    /// The option of string list `list` that is called `name` today and is
    /// stored under an old name. Asked after the stored names.
    pub(crate) fn old_option_index(&self, list: u32, name: &str) -> Option<u32> {
        self.tables.old_names()?.stored_option(self, list as usize, name)
    }

    /// Where the entry of layout field `field` is in the `sub_chunks` of a
    /// struct that has an entry for each of its fields and no placeholder.
    /// Whoever asks checks the entry it finds there: an element cut short or
    /// one with a placeholder has to be searched.
    pub(crate) fn sub_chunk_slot(&self, struct_index: usize, field: usize) -> Option<usize> {
        let first = self.struct_layouts.get(struct_index)?.first_field_index as usize;
        self.tables.shape(self, struct_index)?.slot(field.checked_sub(first)?)
    }

    /// Whether anything can follow a struct's fixed bytes in a classic file:
    /// a block, data, a reference, a string id, or an inline struct with a
    /// header of its own.
    pub(crate) fn has_trailing(&self, struct_index: usize) -> bool {
        self.tables.shape(self, struct_index).is_some_and(|shape| shape.trailing)
    }

    /// Whether a field can take another size in a tag than here, so that every
    /// field after it lies elsewhere: an inline struct whose version, and with
    /// it its size, is in a header of its own, or one that holds such a struct.
    pub(crate) fn field_can_change_size(&self, field: &TagFieldLayout) -> bool {
        if !self.has_versioned_structs {
            return false;
        }
        let inner = match field.field_type {
            TagFieldType::Struct if self.struct_is_tagged(field.definition) => return true,
            TagFieldType::Struct => field.definition as usize,
            TagFieldType::Array => match self.array_layouts.get(field.definition as usize) {
                Some(array) => array.struct_index as usize,
                None => return false,
            },
            _ => return false,
        };
        self.tables.shape(self, inner).is_some_and(|shape| shape.changes_size)
    }

    /// Whether an inline struct carries a header with its version
    /// ([`Self::struct_tags`]).
    pub(crate) fn struct_is_tagged(&self, struct_index: u32) -> bool {
        self.struct_tags.get(struct_index as usize).is_some_and(|tag| *tag != 0)
    }

    /// Where `reader` finds `fields` in one struct: worked out on the first
    /// question and kept.
    pub(crate) fn plan(&self, struct_index: usize, reader: std::any::TypeId, fields: &'static [Want]) -> Arc<ReadPlan> {
        self.tables.plan(self, struct_index, reader, fields)
    }

    /// The engine of a tag read through this layout, whose file header says
    /// `stored`.
    pub(crate) fn engine_of(&self, stored: ClassicEngine) -> ClassicEngine {
        match (stored, self.classic_engine) {
            (ClassicEngine::HaloCe, Some(ClassicEngine::HaloCeSpeartest)) => ClassicEngine::HaloCeSpeartest,
            _ => stored,
        }
    }

    /// `base` changed by `make`, made once for each `key` and kept on `base`
    /// for as long as it lives: every tag of that form shares it, and with it
    /// what is worked out from it.
    pub(crate) fn adjusted(base: &Arc<TagLayout>, key: AdjustKey, make: impl FnOnce(&mut TagLayout)) -> Arc<TagLayout> {
        base.tables
            .adjusted(key, None, || {
                let mut copy = TagLayout::clone(base);
                make(&mut copy);
                Some(copy)
            })
            .unwrap_or_else(|| Arc::clone(base))
    }

    /// `base` with `names` asked wherever a stored name is not found. `None`
    /// if that would change nothing: no field and no option of the layout has
    /// an old name.
    pub(crate) fn with_old_names(base: &Arc<TagLayout>, names: &Arc<OldNames>) -> Option<Arc<TagLayout>> {
        if names.is_empty() || base.tables.old_names().is_some() {
            return None;
        }
        let key = AdjustKey::OldNames(Arc::as_ptr(names) as usize);
        base.tables.adjusted(key, Some(names), || {
            names.applies_to(base).then(|| {
                let mut copy = TagLayout::clone(base);
                copy.tables = LayoutTables::with_old_names(Arc::clone(names));
                copy
            })
        })
    }

    /// The identifier in front of this layout, as [`Self::write`] writes it.
    pub(crate) fn identifier(&self) -> SingleTagFileLayoutIdentifier {
        SingleTagFileLayoutIdentifier { build_number: self.root_data_size, unique_identifier: self.guid }
    }

    /// Compute [`TagStructLayout::size`] and each
    /// [`TagFieldLayout::offset`] for `struct_index` by walking its
    /// fields, recursing into nested struct/array fields first so their
    /// sizes are known before we accumulate. Idempotent — re-running on
    /// an already-laid-out struct is a no-op.
    pub fn compute_struct_layout(&mut self, struct_index: usize) {
        if self.struct_layouts[struct_index].size != 0 {
            return;
        }

        let mut size = 0;
        let mut field_index = self.struct_layouts[struct_index].first_field_index as usize;

        let mut done = false;

        while !done {
            // Record this field's START offset before accumulating its size.
            self.fields[field_index].offset = size as u32;

            let field = &self.fields[field_index];

            if field.field_type == TagFieldType::Terminator {
                done = true;
            } else if field.field_type == TagFieldType::Struct {
                let child_index = field.definition as usize;
                self.compute_struct_layout(child_index);
                size += self.struct_layouts[child_index].size;
            } else if field.field_type == TagFieldType::Array {
                let (array_struct_index, count) = {
                    let array_layout = &self.array_layouts[field.definition as usize];
                    (array_layout.struct_index as usize, array_layout.count)
                };
                self.compute_struct_layout(array_struct_index);
                size += self.struct_layouts[array_struct_index].size * count as usize;
            } else if field.field_type == TagFieldType::Pad || field.field_type == TagFieldType::Skip {
                size += field.definition as usize;
            } else if field.field_type == TagFieldType::Custom {
                // For `tmpl` customs the JSON importer stashes the
                // template's parent-chain expansion size into the
                // `definition` slot (non-zero means bytes to inline
                // here). Zero for all other custom subtypes (UI-only
                // hints like `hide`/`edih`/`vert`/etc.).
                size += field.definition as usize;
            } else {
                size += self.field_types[field.type_index as usize].size as usize;
            }

            field_index += 1;
        }

        self.struct_layouts[struct_index].size = size;
    }

    /// Parse a `blay` chunk: outer chunk header, 24-byte payload
    /// header (`root_data_size` + `guid[16]` + payload `version`),
    /// then the layout body. The payload `version` (1/2/3/4) controls
    /// which layout-header fields are present and whether the body is
    /// wrapped in a `tgly` chunk with per-section sub-chunk headers.
    ///
    /// After parsing all records, resolves each field's
    /// [`TagFieldType`] and computes the size/offset of every struct
    /// so the data-layer parsing can dispatch cheaply.
    ///
    /// The layout is validated before it is used (see
    /// [`TagReadError::InvalidLayout`]), and no table is allocated for more
    /// entries than the input has bytes left to hold.
    ///
    /// Reads from the cursor's place, which is left behind the chunk.
    pub fn read(input: &mut Cursor<'_>) -> Result<TagLayout, TagReadError> {
        //================================================================================
        // Outer blay chunk header + 24-byte payload header.
        //
        // The blay chunk-header version is always 2 (a wire-format
        // version distinct from the payload version we read below).
        //================================================================================

        let blay_header = input.expect_chunk(u32::from_be_bytes(*b"blay"), 2, "blay")?;
        // Every table below lies inside the blay chunk, so nothing may claim
        // more bytes than it has left.
        let mut blay = input.within(blay_header.size, "blay")?;

        let root_data_size = blay.u32()?;
        let guid = blay.guid()?;
        let version = blay.u32()?;

        if !matches!(version, 1..=4) {
            return Err(TagReadError::UnsupportedLayoutVersion(version));
        }

        //================================================================================
        // Read the tag layout header
        //================================================================================

        let sectioned = version > 1;
        let header = TagLayoutHeader {
            tag_group_block_index: if sectioned { blay.u32()? } else { 0 },
            string_data_size: blay.u32()?,
            string_offset_count: blay.u32()?,
            string_list_count: blay.u32()?,
            custom_block_index_search_names_count: blay.u32()?,
            data_definition_name_count: blay.u32()?,
            array_layout_count: blay.u32()?,
            field_type_count: blay.u32()?,
            field_count: blay.u32()?,
            aggregate_layout_count: if sectioned { 0 } else { blay.u32()? },
            struct_layout_count: if sectioned { blay.u32()? } else { 0 },
            block_layout_count: if sectioned { blay.u32()? } else { 0 },
            resource_layout_count: if sectioned { blay.u32()? } else { 0 },
            interop_layout_count: if matches!(version, 3 | 4) { blay.u32()? } else { 0 },
        };

        //================================================================================
        // The tables: inside a tgly chunk, whose chunk-header version is the
        // layout version (2/3/4), or in v1 bare.
        //================================================================================

        let mut body = if sectioned {
            let tgly_header = blay.expect_chunk(u32::from_be_bytes(*b"tgly"), version, "tgly")?;
            blay.within(tgly_header.size, "tgly")?
        } else {
            blay.clone()
        };

        //================================================================================
        // Read the string data
        //================================================================================

        if sectioned {
            let string_data_header = body.expect_chunk(u32::from_be_bytes(*b"str*"), 0, "str*")?;
            if header.string_data_size != string_data_header.size {
                return Err(TagReadError::CountMismatch {
                    chunk: "str*",
                    header_count: header.string_data_size,
                    derived_count: string_data_header.size,
                });
            }
        }

        check_available(body.remaining(), u64::from(header.string_data_size), "str*")?;
        let string_data = body.take(header.string_data_size as usize)?.to_vec();

        //================================================================================
        // Read the tables. v2/v3/v4 put each in a section chunk whose size
        // must agree with the header's count; v1 has the records bare.
        //================================================================================

        let mut sections = SectionReader { input: &mut body, wrapped: sectioned };
        let string_offsets: Vec<u32> = sections.section("sz+x", header.string_offset_count)?;
        let string_lists = sections.section("sz[]", header.string_list_count)?;
        let custom_block_index_search_names_offsets: Vec<u32> =
            sections.section("csbn", header.custom_block_index_search_names_count)?;
        let data_definition_name_offsets: Vec<u32> = sections.section("dtnm", header.data_definition_name_count)?;
        let array_layouts = sections.section("arr!", header.array_layout_count)?;
        let field_types: Vec<TagFieldTypeLayout> = sections.section("tgft", header.field_type_count)?;
        let field_layouts = sections.section("gras", header.field_count)?;
        let mut block_layouts: Vec<TagBlockLayout>;
        let mut struct_layouts: Vec<TagStructLayout>;
        let resource_layouts: Vec<TagResourceLayout>;
        let interop_layouts: Vec<TagInteropLayout>;

        if !sectioned {
            //================================================================================
            // Read the aggregate definitions
            //================================================================================

            check_available(sections.input.remaining(), u64::from(header.aggregate_layout_count) * 28, "agro")?;
            block_layouts = Vec::with_capacity(header.aggregate_layout_count as usize);
            struct_layouts = Vec::with_capacity(header.aggregate_layout_count as usize);

            for i in 0..header.aggregate_layout_count {
                // Convert v1 agro records (28 bytes: guid[16] + name_offset + max_count + first_field_index)
                // into stv2 (24 bytes: guid[16] + name_offset + first_field_index)
                // and blv2 (12 bytes: name_offset + max_count + struct_index) format.
                let guid = sections.input.guid()?;
                let name_offset = sections.input.u32()?;
                let max_count = sections.input.u32()?;
                let first_field_index = sections.input.u32()?;

                struct_layouts.push(TagStructLayout {
                    index: i,
                    guid,
                    name_offset,
                    first_field_index,
                    size: 0,
                    version: 0,
                });

                block_layouts.push(TagBlockLayout {
                    index: i,
                    name_offset,
                    max_count,
                    struct_index: i,
                });
            }

            // Not present in V1:
            resource_layouts = vec![];
            interop_layouts = vec![];
        } else {
            block_layouts = sections.section("blv2", header.block_layout_count)?;
            resource_layouts = sections.section("rcv2", header.resource_layout_count)?;
            // Interop definitions: not present in V2; present in V3 and V4.
            interop_layouts = if matches!(version, 3 | 4) {
                sections.section("]==[", header.interop_layout_count)?
            } else {
                vec![]
            };

            //================================================================================
            // Read the struct definitions (stv2 for V2/V3, stv4 for V4).
            // stv4 adds a trailing `version: u32` per record → 28 bytes;
            // stv2 is 24 bytes.
            //================================================================================

            let (struct_chunk_name, struct_record_size) = if version == 4 { ("stv4", 28) } else { ("stv2", 24) };
            struct_layouts = sections.records(struct_chunk_name, header.struct_layout_count, struct_record_size, |input, index| {
                let guid = input.guid()?;
                let name_offset = input.u32()?;
                let first_field_index = input.u32()?;
                let version = if version == 4 { input.u32()? } else { 0 };
                Ok(TagStructLayout { index, guid, name_offset, first_field_index, size: 0, version })
            })?;
        }

        //================================================================================
        // Finished reading the tag layout chunk
        //================================================================================

        if sectioned {
            body.finish("tgly")?;
        } else {
            blay = body;
        }
        blay.finish("blay")?;

        let mut result = Self {
            root_data_size,
            guid,
            version,
            header,
            string_data,
            string_offsets,
            string_lists,
            custom_block_index_search_names_offsets,
            data_definition_name_offsets,
            array_layouts,
            field_types,
            fields: field_layouts,
            block_layouts,
            struct_layouts,
            resource_layouts,
            interop_layouts,
            // MCC tags carry no classic inline-struct headers.
            struct_tags: Vec::new(),
            // A shipped `blay` records the hole but never says which template
            // it stands in for, so there is nothing honest to put here.
            tmpl_holes: Vec::new(),
            // MCC tags are single-version (no on-disk FieldSet selection).
            struct_version_table: Vec::new(),
            has_versioned_structs: false,
            classic_engine: None,
            tables: LayoutTables::default(),
        };

        //================================================================================
        // Resolve each field's type-name string into a TagFieldType enum once,
        // so the hot parse loops can dispatch on the enum instead of re-walking
        // string_data and comparing strings for every field read.
        //================================================================================

        // A layout has up to 2,171 fields of 29 to 44 types, so each type's
        // name is looked up once.
        let mut kinds: Vec<Option<TagFieldType>> = vec![None; result.field_types.len()];
        for i in 0..result.fields.len() {
            let type_index = result.fields[i].type_index as usize;
            let Some(known) = kinds.get(type_index).copied() else {
                return Err(TagReadError::InvalidLayout {
                    reason: format!("field {i} has type {type_index} of {}", result.field_types.len()),
                });
            };
            let kind = match known {
                Some(kind) => kind,
                None => {
                    let name = result.get_string(result.field_types[type_index].name_offset).ok_or(
                        TagReadError::InvalidUtf8 { context: "layout field type name" },
                    )?;
                    let kind = TagFieldType::from_name(name);
                    kinds[type_index] = Some(kind);
                    kind
                }
            };
            result.fields[i].field_type = kind;
        }

        // `compute_struct_layout` and the data reader index these tables
        // unchecked and recurse through nested structs; check the layout can
        // take that first.
        result.validate()?;

        for i in 0..result.struct_layouts.len() {
            result.compute_struct_layout(i);
        }

        Ok(result)
    }

    /// Check that a layout read from a file can be walked: every index in
    /// bounds, every struct terminated, no struct containing itself (through
    /// struct or array fields), nesting no deeper than [`MAX_STRUCT_NESTING`],
    /// sizes that fit a `u32`, at most [`MAX_STRUCT_INSTANCES`] structs per
    /// struct, and no array of zero-size elements. Field types must already
    /// be resolved and every `type_index` in bounds.
    fn validate(&self) -> Result<(), TagReadError> {
        let invalid = |reason: String| TagReadError::InvalidLayout { reason };
        let structs = self.struct_layouts.len();

        let root = self.header.tag_group_block_index as usize;
        if root >= self.block_layouts.len() {
            return Err(invalid(format!(
                "root block {root} of {}",
                self.block_layouts.len()
            )));
        }
        for (i, block) in self.block_layouts.iter().enumerate() {
            if block.struct_index as usize >= structs {
                return Err(invalid(format!("block {i} has struct {} of {structs}", block.struct_index)));
            }
        }
        for (i, array) in self.array_layouts.iter().enumerate() {
            if array.struct_index as usize >= structs {
                return Err(invalid(format!("array {i} has struct {} of {structs}", array.struct_index)));
            }
        }
        // The resource and interop tables point at structs the same way, and
        // the definition facade follows them unchecked.
        for (i, resource) in self.resource_layouts.iter().enumerate() {
            if resource.struct_index as usize >= structs {
                return Err(invalid(format!("resource {i} has struct {} of {structs}", resource.struct_index)));
            }
        }
        for (i, interop) in self.interop_layouts.iter().enumerate() {
            if interop.struct_index as usize >= structs {
                return Err(invalid(format!("interop {i} has struct {} of {structs}", interop.struct_index)));
            }
        }
        // A field's own `definition` into those tables (and a block index's or
        // block flags' into the block table) is deliberately NOT refused here:
        // a shipped tag can carry a pageable-resource field whose definition
        // indexes past its own resource table. Those are checked where they are
        // followed -- the definition facade answers `None` for them.

        // Where each field's run ends: the index of the first terminator at
        // or after it. One backward pass, so a crafted layout of many structs
        // sharing one long unterminated run costs linear time, not quadratic.
        let mut next_terminator = vec![usize::MAX; self.fields.len() + 1];
        for i in (0..self.fields.len()).rev() {
            next_terminator[i] = if self.fields[i].field_type == TagFieldType::Terminator {
                i
            } else {
                next_terminator[i + 1]
            };
        }
        let mut checked = vec![false; self.fields.len()];
        for (s, layout) in self.struct_layouts.iter().enumerate() {
            let first = layout.first_field_index as usize;
            if first >= self.fields.len() || next_terminator[first] == usize::MAX {
                return Err(invalid(format!("struct {s} has no terminator")));
            }
            for i in first..next_terminator[first] {
                if std::mem::replace(&mut checked[i], true) {
                    continue;
                }
                let field = &self.fields[i];
                let (table, len) = match field.field_type {
                    TagFieldType::Struct => ("struct_layouts", structs),
                    TagFieldType::Array => ("array_layouts", self.array_layouts.len()),
                    TagFieldType::Block => ("block_layouts", self.block_layouts.len()),
                    _ => continue,
                };
                if field.definition as usize >= len {
                    return Err(invalid(format!(
                        "field {i} names {table} entry {} of {len}",
                        field.definition
                    )));
                }
            }
        }

        let mut state = vec![Measure::Unvisited; structs];
        for s in 0..structs {
            self.measure_struct(s, 0, &mut state, &next_terminator)?;
        }
        Ok(())
    }

    /// The byte size and the number of struct instances (itself, its nested
    /// structs, and every array element) of struct `s`, for [`Self::validate`].
    fn measure_struct(
        &self,
        s: usize,
        depth: u32,
        state: &mut [Measure],
        next_terminator: &[usize],
    ) -> Result<(u64, u64), TagReadError> {
        let invalid = |reason: String| TagReadError::InvalidLayout { reason };
        match state[s] {
            Measure::Done(size, instances) => return Ok((size, instances)),
            Measure::InProgress => return Err(invalid(format!("struct {s} contains itself"))),
            Measure::Unvisited => {}
        }
        if depth > MAX_STRUCT_NESTING {
            return Err(invalid(format!("structs nest more than {MAX_STRUCT_NESTING} deep at struct {s}")));
        }
        state[s] = Measure::InProgress;
        let overflow = || invalid(format!("struct {s} is too large"));
        let mut size = 0u64;
        let mut instances = 1u64;
        let first = self.struct_layouts[s].first_field_index as usize;
        for field in &self.fields[first..next_terminator[first]] {
            let (field_size, field_instances) = match field.field_type {
                TagFieldType::Struct => {
                    self.measure_struct(field.definition as usize, depth + 1, state, next_terminator)?
                }
                TagFieldType::Array => {
                    let array = self.array_layouts[field.definition as usize];
                    let (element_size, element_instances) =
                        self.measure_struct(array.struct_index as usize, depth + 1, state, next_terminator)?;
                    if element_size == 0 && array.count != 0 {
                        return Err(invalid(format!("struct {s} has an array of zero-size elements")));
                    }
                    let count = array.count as u64;
                    (
                        element_size.checked_mul(count).ok_or_else(overflow)?,
                        element_instances.checked_mul(count).ok_or_else(overflow)?,
                    )
                }
                TagFieldType::Pad | TagFieldType::Skip | TagFieldType::Custom => (field.definition as u64, 0),
                _ => (self.field_types[field.type_index as usize].size as u64, 0),
            };
            size = size.checked_add(field_size).ok_or_else(overflow)?;
            instances = instances.checked_add(field_instances).ok_or_else(overflow)?;
        }
        if size > u32::MAX as u64 || instances > MAX_STRUCT_INSTANCES {
            return Err(overflow());
        }
        state[s] = Measure::Done(size, instances);
        Ok((size, instances))
    }

    /// Write this layout as a `blay` chunk. Mirrors [`TagLayout::read`]:
    /// outer `blay` chunk header (always version 2), 24-byte payload
    /// header (root data size, guid, layout version), then the layout
    /// body. The body shape depends on the payload version (`self.version`):
    /// v1 emits flat records directly; v2/v3/v4 wrap them in a `tgly`
    /// chunk with per-section sub-chunks (`str*`, `sz+x`, `sz[]`,
    /// `csbn`, `dtnm`, `arr!`, `tgft`, `gras`, `blv2`, `rcv2`, optional
    /// `]==[`, and `stv2` for v2/v3 / `stv4` for v4).
    pub fn write<W: Write>(&self, writer: &mut W) -> std::io::Result<()> {
        self.write_as(&self.identifier(), writer)
    }

    /// [`Self::write`] with a tag's own identifier in place of the layout's:
    /// a layout that tags share does not hold any one tag's.
    pub(crate) fn write_as<W: Write>(
        &self,
        identifier: &SingleTagFileLayoutIdentifier,
        writer: &mut W,
    ) -> std::io::Result<()> {
        // Buffer the blay body into a Vec so we can emit the outer
        // chunk header with the correct size without pre-computing.
        let mut body = Vec::new();
        body.extend_from_slice(&identifier.build_number.to_le_bytes());
        body.extend_from_slice(&identifier.unique_identifier);
        body.extend_from_slice(&self.version.to_le_bytes());

        self.write_body(&mut body)?;

        write_tag_chunk_content(writer, u32::from_be_bytes(*b"blay"), 2, &body)
    }

    /// The header the tables actually describe: every count read off its
    /// table, only the root block index kept from [`Self::header`]. Writing
    /// this rather than the stored header means an edit to a table that
    /// forgets the count still writes a `blay` the reader accepts.
    pub fn counted_header(&self) -> TagLayoutHeader {
        let count = |len: usize| u32::try_from(len).unwrap_or(u32::MAX);
        TagLayoutHeader {
            tag_group_block_index: self.header.tag_group_block_index,
            string_data_size: count(self.string_data.len()),
            string_offset_count: count(self.string_offsets.len()),
            string_list_count: count(self.string_lists.len()),
            custom_block_index_search_names_count: count(self.custom_block_index_search_names_offsets.len()),
            data_definition_name_count: count(self.data_definition_name_offsets.len()),
            array_layout_count: count(self.array_layouts.len()),
            field_type_count: count(self.field_types.len()),
            field_count: count(self.fields.len()),
            // A v1 record is one struct and one block together.
            aggregate_layout_count: if self.version == 1 { count(self.block_layouts.len()) } else { 0 },
            struct_layout_count: count(self.struct_layouts.len()),
            block_layout_count: count(self.block_layouts.len()),
            resource_layout_count: count(self.resource_layouts.len()),
            interop_layout_count: count(self.interop_layouts.len()),
        }
    }

    /// Write the layout body (everything after the 24-byte payload
    /// header). Private — [`TagLayout::write_as`] owns the outer chunk
    /// wrapping. Uses `self.version` to drive the conditional shape.
    fn write_body<W: Write>(&self, writer: &mut W) -> std::io::Result<()> {
        let block_layout_version = self.version;
        let header = self.counted_header();

        //============================================================
        // Layout header
        //============================================================

        if matches!(block_layout_version, 2..=4) {
            writer.write_all(&header.tag_group_block_index.to_le_bytes())?;
        }
        writer.write_all(&header.string_data_size.to_le_bytes())?;
        writer.write_all(&header.string_offset_count.to_le_bytes())?;
        writer.write_all(&header.string_list_count.to_le_bytes())?;
        writer.write_all(&header.custom_block_index_search_names_count.to_le_bytes())?;
        writer.write_all(&header.data_definition_name_count.to_le_bytes())?;
        writer.write_all(&header.array_layout_count.to_le_bytes())?;
        writer.write_all(&header.field_type_count.to_le_bytes())?;
        writer.write_all(&header.field_count.to_le_bytes())?;
        if block_layout_version == 1 {
            writer.write_all(&header.aggregate_layout_count.to_le_bytes())?;
        }
        if matches!(block_layout_version, 2..=4) {
            writer.write_all(&header.struct_layout_count.to_le_bytes())?;
            writer.write_all(&header.block_layout_count.to_le_bytes())?;
            writer.write_all(&header.resource_layout_count.to_le_bytes())?;
        }
        if matches!(block_layout_version, 3 | 4) {
            writer.write_all(&header.interop_layout_count.to_le_bytes())?;
        }

        //============================================================
        // v1: flat records, no tgly wrapper, no section headers
        //============================================================

        if block_layout_version == 1 {
            self.write_layout_chunks(block_layout_version, writer)?;
            return Ok(());
        }

        //============================================================
        // v2/v3/v4: tgly chunk wrapping per-section chunks. Size is
        // precomputed so the body streams directly to `writer` without
        // buffering into a Vec. tgly.version == block_layout_version
        // (hypothesis-verified on read).
        //============================================================

        assert!(matches!(block_layout_version, 2..=4));

        write_tag_chunk_header(
            writer,
            u32::from_be_bytes(*b"tgly"),
            block_layout_version,
            self.compute_layout_size(block_layout_version),
        )?;
        self.write_layout_chunks(block_layout_version, writer)?;

        Ok(())
    }

    /// Precompute the exact number of bytes `write_layout_chunks` will emit
    /// for a v2/v3/v4 layout, so the enclosing `tgly` chunk header can be
    /// written with the correct size without buffering the body. Each
    /// section is a 12-byte chunk header plus `count * chunk_size`. The
    /// struct-definitions section is 24 bytes/record in `stv2` (v2/v3)
    /// and 28 bytes/record in `stv4` (v4).
    fn compute_layout_size(&self, block_layout_version: u32) -> u32 {
        assert!(matches!(block_layout_version, 2..=4));

        let section_size = |chunk_count: usize, chunk_size: u32| -> u32 {
            (12 + chunk_count * chunk_size as usize) as u32
        };

        let struct_record_size = if block_layout_version == 4 { 28 } else { 24 };

        let mut size = 0u32;
        size += section_size(self.string_data.len(), 1);
        size += section_size(self.string_offsets.len(), u32::SIZE);
        size += section_size(self.string_lists.len(), TagStringList::SIZE);
        size += section_size(self.custom_block_index_search_names_offsets.len(), u32::SIZE);
        size += section_size(self.data_definition_name_offsets.len(), u32::SIZE);
        size += section_size(self.array_layouts.len(), TagArrayLayout::SIZE);
        size += section_size(self.field_types.len(), TagFieldTypeLayout::SIZE);
        size += section_size(self.fields.len(), TagFieldLayout::SIZE);
        size += section_size(self.block_layouts.len(), TagBlockLayout::SIZE);
        size += section_size(self.resource_layouts.len(), TagResourceLayout::SIZE);
        if matches!(block_layout_version, 3 | 4) {
            size += section_size(self.interop_layouts.len(), TagInteropLayout::SIZE);
        }
        size += section_size(self.struct_layouts.len(), struct_record_size);
        size
    }

    /// Write the body of the `tgly` chunk (v2/v3/v4) or the flat chunk
    /// stream (v1). Both forms emit the same logical chunk sequence;
    /// v2/v3/v4 wraps each chunk group in a chunk header, v1 emits raw.
    fn write_layout_chunks<W: Write>(
        &self,
        block_layout_version: u32,
        writer: &mut W,
    ) -> std::io::Result<()> {
        let wrap_sections = matches!(block_layout_version, 2..=4);

        //------------------------------------------------------------
        // str*  — string data
        //------------------------------------------------------------
        if wrap_sections {
            write_tag_chunk_header(
                writer,
                u32::from_be_bytes(*b"str*"),
                0,
                self.string_data.len() as u32,
            )?;
        }
        writer.write_all(&self.string_data)?;

        write_section(writer, wrap_sections, "sz+x", &self.string_offsets)?;
        write_section(writer, wrap_sections, "sz[]", &self.string_lists)?;
        write_section(writer, wrap_sections, "csbn", &self.custom_block_index_search_names_offsets)?;
        write_section(writer, wrap_sections, "dtnm", &self.data_definition_name_offsets)?;
        write_section(writer, wrap_sections, "arr!", &self.array_layouts)?;
        write_section(writer, wrap_sections, "tgft", &self.field_types)?;
        write_section(writer, wrap_sections, "gras", &self.fields)?;

        //------------------------------------------------------------
        // v1 aggregate definitions: flat 28-byte records reconstructed
        // from paired struct/block definitions (1:1, by index).
        //------------------------------------------------------------
        if block_layout_version == 1 {
            assert_eq!(self.struct_layouts.len(), self.block_layouts.len());
            for i in 0..self.struct_layouts.len() {
                let struct_layout = &self.struct_layouts[i];
                let block_layout = &self.block_layouts[i];
                writer.write_all(&struct_layout.guid)?;
                writer.write_all(&struct_layout.name_offset.to_le_bytes())?;
                writer.write_all(&block_layout.max_count.to_le_bytes())?;
                writer.write_all(&struct_layout.first_field_index.to_le_bytes())?;
            }
            return Ok(());
        }

        write_section(writer, true, "blv2", &self.block_layouts)?;
        write_section(writer, true, "rcv2", &self.resource_layouts)?;
        // Interop definitions: v3 and v4 only.
        if matches!(block_layout_version, 3 | 4) {
            write_section(writer, true, "]==[", &self.interop_layouts)?;
        }

        //------------------------------------------------------------
        // stv2 / stv4  — struct definitions.
        // `size` is derived at read time via compute_struct_layout and
        // is not serialized. v4 adds a trailing `version: u32` per
        // record → 28 bytes/record; v2/v3 is 24.
        //------------------------------------------------------------
        let (struct_chunk_name, struct_record_size) =
            if block_layout_version == 4 { ("stv4", 28) } else { ("stv2", 24) };
        write_records(writer, true, struct_chunk_name, struct_record_size, &self.struct_layouts, |struct_layout, writer| {
            writer.write_all(&struct_layout.guid)?;
            writer.write_all(&struct_layout.name_offset.to_le_bytes())?;
            writer.write_all(&struct_layout.first_field_index.to_le_bytes())?;
            if block_layout_version == 4 {
                writer.write_all(&struct_layout.version.to_le_bytes())?;
            }
            Ok(())
        })?;

        Ok(())
    }
}

//================================================================================
// blay table sections
//================================================================================

/// One fixed-size record of a `blay` table, as both the reader and the
/// writer see it, so the two cannot disagree about its size or field order.
trait Record: Sized {
    /// Bytes per record on disk.
    const SIZE: u32;
    /// Read one record; `index` is its position in its table.
    fn read(input: &mut Cursor<'_>, index: u32) -> Result<Self, OutOfBounds>;
    /// Write one record. A layout is always written little-endian.
    fn write<W: Write>(&self, writer: &mut W) -> std::io::Result<()>;
}

/// `sz+x`, `csbn` and `dtnm` entries: a bare offset into the string data.
impl Record for u32 {
    const SIZE: u32 = 4;
    fn read(input: &mut Cursor<'_>, _index: u32) -> Result<Self, OutOfBounds> {
        input.u32()
    }
    fn write<W: Write>(&self, writer: &mut W) -> std::io::Result<()> {
        writer.write_all(&self.to_le_bytes())
    }
}

/// Implement [`Record`] for a record of three `u32`s, read and written in
/// the order named; `index` names a field that takes the record's position,
/// and the `extra` fields, which are not stored, take the values given.
macro_rules! three_u32_record {
    ($record:ident { $a:ident, $b:ident, $c:ident } $(index: $index:ident)? $(extra { $($extra:ident: $value:expr),+ })?) => {
        impl Record for $record {
            const SIZE: u32 = 12;
            fn read(input: &mut Cursor<'_>, index: u32) -> Result<Self, OutOfBounds> {
                let _ = index;
                Ok(Self {
                    $($index: index,)?
                    $a: input.u32()?,
                    $b: input.u32()?,
                    $c: input.u32()?,
                    $($($extra: $value,)+)?
                })
            }
            fn write<W: Write>(&self, writer: &mut W) -> std::io::Result<()> {
                writer.write_all(&self.$a.to_le_bytes())?;
                writer.write_all(&self.$b.to_le_bytes())?;
                writer.write_all(&self.$c.to_le_bytes())
            }
        }
    };
}

three_u32_record!(TagStringList { offset, count, first });
three_u32_record!(TagArrayLayout { name_offset, count, struct_index });
three_u32_record!(TagFieldTypeLayout { name_offset, size, needs_sub_chunk });
// A field's type and offset are resolved from the layout once it is read.
three_u32_record!(TagFieldLayout { name_offset, type_index, definition } extra { field_type: TagFieldType::Unknown, offset: 0 });
three_u32_record!(TagBlockLayout { name_offset, max_count, struct_index } index: index);
three_u32_record!(TagResourceLayout { name_offset, unknown, struct_index });

impl Record for TagInteropLayout {
    const SIZE: u32 = 24;
    fn read(input: &mut Cursor<'_>, _index: u32) -> Result<Self, OutOfBounds> {
        Ok(Self { name_offset: input.u32()?, struct_index: input.u32()?, guid: input.guid()? })
    }
    fn write<W: Write>(&self, writer: &mut W) -> std::io::Result<()> {
        writer.write_all(&self.name_offset.to_le_bytes())?;
        writer.write_all(&self.struct_index.to_le_bytes())?;
        writer.write_all(&self.guid)
    }
}

/// The chunk signature a section is named by: its four-character name.
fn section_signature(name: &'static str) -> [u8; 4] {
    name.as_bytes().try_into().expect("a blay section name is four characters")
}

/// Reads `blay` tables: for a v2/v3/v4 layout (`wrapped`) each sits in a
/// section chunk whose size must agree with the header's count, and in a v1
/// layout the records are bare. Nothing is allocated for more records than
/// the input has bytes left to hold.
struct SectionReader<'r, 'a> {
    input: &'r mut Cursor<'a>,
    wrapped: bool,
}

impl<'a> SectionReader<'_, 'a> {
    /// The `count` records of section `name`.
    fn section<T: Record>(&mut self, name: &'static str, count: u32) -> Result<Vec<T>, TagReadError> {
        self.records(name, count, T::SIZE, T::read)
    }

    /// The `count` records of section `name`, each `size` bytes and read by
    /// `read_one`, for a record whose shape depends on the layout version.
    fn records<T>(
        &mut self,
        name: &'static str,
        count: u32,
        size: u32,
        mut read_one: impl FnMut(&mut Cursor<'a>, u32) -> Result<T, OutOfBounds>,
    ) -> Result<Vec<T>, TagReadError> {
        if self.wrapped {
            let header = self.input.expect_chunk(u32::from_be_bytes(section_signature(name)), 0, name)?;
            check_count_matches_size(name, count, header.size, size)?;
        }
        check_available(self.input.remaining(), u64::from(count) * u64::from(size), name)?;
        let mut records = Vec::with_capacity(count as usize);
        for index in 0..count {
            records.push(read_one(self.input, index)?);
        }
        Ok(records)
    }
}

/// Write section `name`'s records, in a section chunk when `wrapped`.
fn write_section<W: Write, T: Record>(writer: &mut W, wrapped: bool, name: &'static str, records: &[T]) -> std::io::Result<()> {
    write_records(writer, wrapped, name, T::SIZE, records, T::write)
}

/// [`write_section`], with each record `size` bytes and written by
/// `write_one`, for a record whose shape depends on the layout version.
fn write_records<W: Write, T>(
    writer: &mut W,
    wrapped: bool,
    name: &'static str,
    size: u32,
    records: &[T],
    mut write_one: impl FnMut(&T, &mut W) -> std::io::Result<()>,
) -> std::io::Result<()> {
    if wrapped {
        let payload = u32::try_from(records.len() * size as usize).unwrap_or(u32::MAX);
        write_tag_chunk_header(writer, u32::from_be_bytes(section_signature(name)), 0, payload)?;
    }
    for record in records {
        write_one(record, writer)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::Endian;
    use crate::tag_files::tag_data::TagStructData;

    /// E01-a-S6-01: the Halo 3 block definitions the census found always
    /// stored complex although none of their fields writes a sub-chunk. Each
    /// holds an array, so [`TagLayout::struct_is_stored_simple`] calls them
    /// complex where the expected-children count alone would call them
    /// simple; and a plain struct of values with no array is simple. (The
    /// census's fifteenth, `render_model_compound_node_block`, is in old
    /// render_model tags' own layouts only, not in today's definitions.)
    #[test]
    fn structs_holding_an_array_are_stored_complex() {
        let cases: [(&str, &[&str]); 5] = [
            ("structure_seams", &["error_report_lines_block", "error_report_quads_block", "error_report_triangles_block"]),
            (
                "scenario_lightmap_bsp_data",
                &[
                    "scenario_lightmap_mini_lightprobe_value",
                    "scenario_lightmap_device_machine_probe_value",
                    "scenario_lightmap_lightprobe_value",
                    "sorting_position_block",
                ],
            ),
            ("scenario_structure_bsp", &["breakable_surface_set_block"]),
            ("fluid_dynamics", &["gpu_color_block", "gpu_function_block", "gpu_property_block"]),
            ("particle", &["gpu_variants_block", "gpu_sprite_block"]),
        ];
        let mut checked = 0;
        for (group, blocks) in cases {
            let layout = TagLayout::from_json(crate::test_kits::definition(&format!("halo3_mcc/{group}.json")))
                .unwrap_or_else(|e| panic!("{group}: {e}"));
            for &name in blocks {
                let block = layout
                    .block_layouts
                    .iter()
                    .find(|b| layout.get_string(b.name_offset) == Some(name))
                    .unwrap_or_else(|| panic!("{group} has no {name}"));
                let struct_index = block.struct_index as usize;
                assert_eq!(layout.get_struct_expected_children(struct_index), 0, "{name} writes no sub-chunk");
                assert!(!layout.struct_is_stored_simple(struct_index), "{name} holds an array, so it is stored complex");
                checked += 1;
            }
        }
        assert_eq!(checked, 13);
        // `volume_samples_block` holds an array too; render_model's `default
        // node orientations` is plain values.
        let layout = TagLayout::from_json(crate::test_kits::definition("halo3_mcc/render_model.json")).unwrap();
        let struct_of = |name: &str| {
            layout
                .block_layouts
                .iter()
                .find(|b| layout.get_string(b.name_offset) == Some(name))
                .unwrap_or_else(|| panic!("render_model has no {name}"))
                .struct_index as usize
        };
        assert!(!layout.struct_is_stored_simple(struct_of("volume_samples_block")));
        assert!(layout.struct_is_stored_simple(struct_of("default_node_orientations_block")));
    }

    /// A table edited without its header count still writes a layout the
    /// reader accepts: the counts written come from the tables.
    #[test]
    fn a_stale_header_count_does_not_reach_the_written_layout() {
        let mut layout = TagLayout::from_json(crate::test_kits::definition("halo3_mcc/biped.json")).expect("H3 biped layout");
        let fields = layout.fields.len();
        layout.header.field_count = 0;
        layout.header.string_offset_count += 7;
        let mut bytes = Vec::new();
        layout.write(&mut bytes).expect("write");
        let read = TagLayout::read(&mut Cursor::new(&bytes, 0, Endian::Le)).expect("the written layout reads back");
        assert_eq!(read.fields.len(), fields);
        assert_eq!(read.header.field_count as usize, fields);
    }

    /// A layout written at each sectioned version reads back to the same
    /// tables and writes the same bytes again: the reader and writer share
    /// each record's size and field order, and v4's `stv4` adds a struct
    /// version that v2/v3 have no room for.
    #[test]
    fn a_layout_at_each_sectioned_version_reads_back_and_rewrites_byte_for_byte() {
        let mut layout = TagLayout::from_json(crate::test_kits::definition("haloreach_mcc/bitmap.json")).expect("Reach bitmap layout");
        for (index, entry) in layout.struct_layouts.iter_mut().enumerate() {
            entry.version = index as u32 % 3;
        }
        for version in 2..=4 {
            layout.version = version;
            let mut bytes = Vec::new();
            layout.write(&mut bytes).expect("write");
            let mut input = Cursor::new(&bytes, 0, Endian::Le);
            let read = TagLayout::read(&mut input).expect("the written layout reads back");
            assert_eq!(input.remaining(), 0, "the cursor is left behind the chunk");
            let mut again = Vec::new();
            read.write(&mut again).expect("rewrite");
            assert_eq!(again, bytes, "v{version} rewrites byte for byte");
            assert_eq!(read.fields.len(), layout.fields.len());
            assert_eq!(read.string_lists.len(), layout.string_lists.len());
            assert_eq!(read.interop_layouts.len(), if version == 2 { 0 } else { layout.interop_layouts.len() });
            let versions: Vec<u32> = read.struct_layouts.iter().map(|entry| entry.version).collect();
            let expected: Vec<u32> =
                layout.struct_layouts.iter().map(|entry| if version == 4 { entry.version } else { 0 }).collect();
            assert_eq!(versions, expected, "v{version} struct versions");
            assert!(
                read.block_layouts.iter().enumerate().all(|(index, block)| block.index as usize == index),
                "a block record takes its position"
            );
        }
    }

    /// A `custom` field's width is its definition slot, as struct sizing
    /// reads it, not its type's 0: the value API decoded a `tmpl` hole as
    /// zero bytes and refused any value for it.
    #[test]
    fn a_custom_fields_width_is_its_definition_not_its_types() {
        let layout = TagLayout::from_json(crate::test_kits::definition("halo3_mcc/biped.json")).expect("H3 biped layout");
        let index = layout
            .fields
            .iter()
            .position(|field| field.field_type == TagFieldType::Custom)
            .expect("a custom field");
        let mut custom = layout.fields[index];
        custom.definition = 12;
        assert_eq!(custom.byte_width(&layout), 12);
        let integer = layout
            .fields
            .iter()
            .find(|field| field.field_type == TagFieldType::LongInteger)
            .expect("a long integer");
        assert_eq!(integer.byte_width(&layout), 4);
    }

    /// Only a layout with a tagged struct can store a struct at another size
    /// than it gives it, so only that one makes a field read measure inline
    /// structs. An MCC layout has none, from its JSON or read back from a
    /// `blay`; a Halo 2 `damage_effect` has one (its `MAPP` functions);
    /// a Halo 2 `color_table` has none and takes the fast path too.
    #[test]
    fn only_a_layout_with_a_tagged_struct_has_versioned_structs() {
        let mcc = TagLayout::from_json(crate::test_kits::definition("halo3_mcc/biped.json")).expect("H3 biped layout");
        assert!(!mcc.has_versioned_structs);
        let mut bytes = Vec::new();
        mcc.write(&mut bytes).expect("write");
        let read = TagLayout::read(&mut Cursor::new(&bytes, 0, Endian::Le)).expect("the written layout reads back");
        assert!(!read.has_versioned_structs);

        let h2 = TagLayout::from_json(crate::test_kits::definition("halo2_mcc/damage_effect.json"))
            .expect("H2 damage_effect layout");
        assert!(h2.struct_tags.iter().any(|tag| *tag != 0), "the premise: a tagged struct");
        assert!(h2.has_versioned_structs);

        let untagged = TagLayout::from_json(crate::test_kits::definition("halo2_mcc/color_table.json"))
            .expect("H2 color_table layout");
        assert!(!untagged.has_versioned_structs);
    }

    /// The slot a layout gives a field is where a full element's entry for it
    /// is, for every field of every struct: a Halo 3 scenario, a Reach model, and
    /// a Halo 2 scenario with its versions of structs.
    #[test]
    fn a_fields_slot_is_where_a_full_elements_entry_is() {
        for definition in ["halo3_mcc/scenario.json", "haloreach_mcc/render_model.json", "halo2_mcc/scenario.json"] {
            let (layout, _) = TagLayout::from_json_shared(crate::test_kits::definition(definition)).expect(definition);
            for (struct_index, struct_layout) in layout.struct_layouts.iter().enumerate() {
                let element = TagStructData::new_default(&layout, struct_index, Endian::Le);
                let mut field = struct_layout.first_field_index as usize;
                while layout.fields[field].field_type != TagFieldType::Terminator {
                    let entry = element.sub_chunks.iter().position(|entry| entry.field_index == Some(field as u32));
                    assert_eq!(layout.sub_chunk_slot(struct_index, field), entry, "{definition}: struct {struct_index}, field {field}");
                    field += 1;
                }
            }
        }
    }

    /// Every asker of one form gets the same layout, each form is its own, and
    /// the layout they come from stays as it was.
    #[test]
    fn an_adjusted_layout_is_made_once_for_each_form() {
        let layout = TagLayout::from_json(crate::test_kits::definition("halo2_mcc/color_table.json")).expect("H2 color_table layout");
        let base = Arc::new(layout);
        let form = |engine: ClassicEngine| {
            TagLayout::adjusted(&base, AdjustKey::Engine(engine), |layout| layout.version += 40)
        };
        let first = form(ClassicEngine::Halo2V1);
        assert_eq!(first.version, base.version + 40);
        assert!(Arc::ptr_eq(&first, &form(ClassicEngine::Halo2V1)));
        assert!(!Arc::ptr_eq(&first, &form(ClassicEngine::Halo2V2)));
        let sound = TagLayout::adjusted(&base, AdjustKey::CompactSound(ClassicEngine::Halo2V2), |_| {});
        assert!(!Arc::ptr_eq(&sound, &form(ClassicEngine::Halo2V2)), "the sound form is a form of its own");
    }
}
