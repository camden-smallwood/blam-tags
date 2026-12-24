//! Tag data tree: the per-tag instance values shaped by a layout.
//!
//! Byte ownership is **per block**. Each `TagBlockData` has a single
//! `raw_data` run holding all of its elements' bytes laid out
//! contiguously. Nested structs and inline arrays are *offset regions*
//! inside their enclosing block's `raw_data` — they don't own bytes of
//! their own. A block owns its bytes, and so does an exploded
//! pageable resource: its payload, header struct first.
//! Navigating into a sub-block starts a fresh byte region (the
//! sub-block's own `raw_data`).
//!
//! This matches the on-disk `tgbl` chunk layout 1:1: `count + flags +
//! concatenated element bytes + per-element tgst sub-chunks`.
//!
//! Two versions of a tag, one edited from the other, share what the edit did
//! not reach. A child block is counted ([`Arc`]) and an edit copies only the
//! blocks on the way to it; a long run of bytes is a part of the file's buffer
//! until it is written to ([`TagPayload`]).

use std::io::{Read, Seek, SeekFrom};
use std::ops::Range;
use std::sync::Arc;

use crate::error::TagReadError;
use crate::io::limits::check_available;
use crate::io::slice::{self, Cursor};
use crate::io::{
    begin_tag_chunk, end_tag_chunk, write_tag_chunk_content, write_tag_chunk_header, Endian, TagChunkHeader,
};
use crate::tag_files::single_tag_file_layout::{read_layout_shared, SingleTagFileLayoutIdentifier};
use crate::tag_files::tag_field_resolve::{sub_chunk, sub_chunk_mut};
use crate::tag_files::tag_fields::{encode_null_padded_string, serialize_field, TagFieldData, TagFieldType};
use crate::tag_files::tag_group_layout::{TagBlockLayout, TagFieldLayout, TagLayout, TagStructLayout};
use crate::tag_files::tag_groups::TagSetError;
use crate::tag_files::tag_payload::{TagBytes, TagPayload};
use crate::tag_files::tag_skim::TagSkim;
use crate::xsync::XSyncState;

const TGST: u32 = u32::from_be_bytes(*b"tgst");
const TGBL: u32 = u32::from_be_bytes(*b"tgbl");

/// A struct within a tag's data tree. Owns its `sub_chunks` (nested
/// structures + leaf sub-chunks); its *bytes* live in the enclosing
/// [`TagBlockData::raw_data`] at an offset determined by path descent.
#[derive(Debug, Clone)]
pub struct TagStructData {
    /// Index into [`TagLayout::struct_layouts`].
    pub struct_index: u32,
    /// Classic **Halo 2** only: the block-style header that precedes a
    /// tag'd inline struct's fields on disk (e.g. `MAPP`). `None` for MCC,
    /// Halo CE, and untagged H2 structs. Preserved verbatim for byte-exact
    /// write. Boxed so the struct holds one pointer for what almost no
    /// struct has.
    pub classic_struct_header: Option<Box<ClassicStructHeader>>,
    /// Sub-chunks emitted inside this struct's `tgst` chunk, in
    /// emission order. Only populated for fields whose type needs a
    /// sub-chunk. The tgst chunk itself has no raw bytes of its
    /// own — the parent block's `raw_data` carries them. A boxed slice:
    /// the list is built whole and almost never grows afterwards (see
    /// [`Self::push_sub_chunk`]).
    pub sub_chunks: Box<[TagSubChunkEntry]>,
}

/// A classic Halo 2 inline struct's on-disk header, held inline: 16 bytes
/// (4cc, version, count, size), or 12 in the legacy layout whose version is
/// an `i16`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClassicStructHeader {
    bytes: [u8; ClassicStructHeader::MAX_LEN],
    len: u8,
}

impl ClassicStructHeader {
    /// The longest header either layout writes.
    pub const MAX_LEN: usize = 16;

    /// The header of `bytes`, or `None` when they are longer than any
    /// header layout.
    pub fn new(bytes: &[u8]) -> Option<Self> {
        let mut header = Self { bytes: [0; Self::MAX_LEN], len: u8::try_from(bytes.len()).ok()? };
        header.bytes.get_mut(..bytes.len())?.copy_from_slice(bytes);
        Some(header)
    }

    /// The header's bytes, as they stand on disk.
    pub fn as_bytes(&self) -> &[u8] {
        self.bytes.get(..usize::from(self.len)).unwrap_or(&self.bytes)
    }
}

/// One entry in a `tgst` chunk's sub-chunk list. Pairs an owning
/// layout field index with the entry's typed payload so the writer
/// can re-emit each child chunk in its original position.
#[derive(Debug, Clone)]
pub struct TagSubChunkEntry {
    /// Index into [`TagLayout::fields`] for the owning field, or
    /// `None` for empty placeholder `tgst` chunks that don't
    /// correspond to any layout field. See
    /// [`TagSubChunkContent::EmptyPlaceholder`].
    pub field_index: Option<u32>,
    /// Typed payload for this entry (struct / block / array / leaf
    /// chunk / resource / placeholder).
    pub content: TagSubChunkContent,
}

/// Per-shape payload for a `tgst` sub-chunk entry. The variant
/// reflects the on-disk chunk signature; bytes for primitive leaves
/// are preserved verbatim so writes are byte-exact.
///
/// A large tag holds millions of these, so the rare big variants are
/// behind a pointer: a block, an array's elements and a resource each cost one
/// here rather than their whole size in every entry.
#[derive(Debug, Clone)]
pub enum TagSubChunkContent {
    /// Nested struct field. Its raw bytes live in the enclosing
    /// block's `raw_data` at the field's offset within the containing
    /// struct.
    Struct(TagStructData),
    /// Nested block field. Starts a new byte region — the block
    /// carries its own `raw_data`. Shared with the other versions of the tag
    /// that have the same block, so it is written through [`Arc::make_mut`].
    Block(Arc<TagBlockData>),
    /// A block field without elements, as most of a tag's are: no allocation.
    /// The flags word and the block index are the file's. Mutable access makes
    /// a [`Self::Block`] of it first.
    EmptyBlock { block_index: u32, flags: u32 },
    /// Inline fixed-count array. Each element's raw bytes live in the
    /// enclosing block's `raw_data` at `field.offset + i *
    /// element_size`. The vector length equals the schema-declared
    /// array count.
    Array(Box<[TagStructData]>),
    /// `tgrf` chunk payload (4-byte group_tag + null-terminated path).
    /// Header is implicit — signature and size are reconstructible on
    /// write.
    TagReference(Vec<u8>),
    /// `tgsi` chunk payload (utf-8 bytes, empty = string_id::NONE).
    StringId(Vec<u8>),
    /// `tgsi` chunk payload for old-style string ids.
    OldStringId(Vec<u8>),
    /// `tgda` chunk payload.
    Data(TagPayload),
    /// `ti][` chunk payload for an `api_interop` field (`][it` on disk in
    /// a little-endian tag). In the
    /// observed corpus the payload is a fixed 12 bytes matching BCS's
    /// `s_tag_interop { descriptor: u32, address: u32,
    /// definition_address: u32 }`, but we preserve the raw bytes
    /// verbatim so future variants with different sizes still
    /// roundtrip byte-exactly.
    ApiInterop(Vec<u8>),
    /// Pageable resource. Signature distinguishes between concrete
    /// resource chunk shapes. Only the two observed in Halo 3 / Reach
    /// tags are modeled.
    Resource(Box<TagResourceChunk>),
    /// An empty `tgst` chunk (size=0) that doesn't correspond to any
    /// layout field: the chunk of a zero-byte struct that the writer
    /// emits from the code layout although the persisted layout records
    /// the field as a `custom` (see `absorb_empty_tgsts`). It can sit
    /// before any chunk-writing field or trail a struct's contents. Never
    /// created for a new element: the chunk is a writer bug, so an element
    /// added here omits it while its siblings read from disk keep theirs —
    /// which differs from what the kits write, though both read back. Preserved verbatim
    /// (as the entry's position within the parent's `sub_chunks`) so
    /// write-side can re-emit them at the correct byte offset.
    EmptyPlaceholder,
}

/// Pageable-resource on-disk shape. The signature on the chunk
/// distinguishes the variants — only the two observed in Halo 3 /
/// Reach tags are modeled, with `Xsync` covering opaque future
/// payloads.
#[derive(Debug, Clone)]
pub enum TagResourceChunk {
    /// `tg\0c` — empty null resource.
    Null,
    /// `tgrc` — exploded/control resource. Wraps a nested `tgdt`
    /// payload blob and the resource's own struct tree. The header
    /// struct is the first `struct_size` bytes of `exploded`; the
    /// enclosing block holds only the field's 8-byte inline stub.
    ///
    /// Also the post-hydration shape for monolithic-cache xsync
    /// resources — see [`xsync_state`](Self::Exploded::xsync_state).
    Exploded {
        /// `tgdt` payload (content bytes only; header reconstructible
        /// on write).
        exploded: TagPayload,
        /// Nested resource struct tree (sub_chunks only).
        struct_data: TagStructData,
        /// For resources synthesized by the monolithic-cache
        /// hydration pass (`tgxc` → `Exploded`), the parsed xsync
        /// state: the control data (whether to apply its fixups with
        /// [`crate::xsync::XSyncState::apply_control_fixups`] is up to the consumer),
        /// the root address, the pageable and optional fixups, and the
        /// interop GUIDs. `None` for native MCC `tgrc`
        /// resources whose definition lives directly in
        /// `exploded[..struct_size]`. Not written back to disk —
        /// hydrated form serializes back as plain `tgrc`.
        xsync_state: Option<Box<XSyncState>>,
    },
    /// `tgxc` — XSync resource. Opaque payload from the tag stream
    /// (the metadata that points at cache-resident data on
    /// monolithic builds). MCC writes `version = 0`; the Halo 4
    /// X360 dev build writes `version = 3` with a different
    /// internal layout. The version is preserved here so the
    /// monolithic-hydration pass in `blam_tags::monolithic` can pick
    /// the right xsync-state shape.
    Xsync { version: u32, payload: TagPayload },
}

/// Rebuild `source`'s struct tree against `target_layout`, translating every
/// layout-table index through `map` and leaving every byte alone.
///
/// Layout table indices are layout-local: `struct_index`, `field_index` and
/// `block_index` are positions in the tag's *own* tables, so a tree parsed
/// against one layout describes different fields when read against another.
/// This is what makes moving a parsed subtree between two tags expressible —
/// and it is only sound because [`crate::tag_files::schema_compat`] has already proven the
/// two layouts describe the same shape, which is why `map` is the proof's
/// return value rather than something a caller can assemble.
///
/// Entry order in `sub_chunks` is preserved exactly, including
/// [`TagSubChunkContent::EmptyPlaceholder`]. That is what keeps the write
/// byte-exact: `write_sub_chunks` dispatches on the variant and on position and
/// never reads `field_index`, so remapping indices while holding order emits an
/// identical byte stream. Placeholders survive at their original positions for
/// the same reason they can: the identity proof established that both sides
/// declare the same field sequence, so a placeholder emitted before field *k*
/// on one side belongs before field *k* on the other.
pub fn retarget_struct_data(
    source: &TagStructData,
    map: &crate::tag_files::schema_compat::StructIndexMap,
    target_layout: &TagLayout,
) -> Result<TagStructData, crate::tag_files::tag_groups::TagResourceCopyError> {
    use crate::tag_files::tag_groups::TagResourceCopyError as Refusal;

    // A Halo 2 struct carries a 16-byte on-disk header describing itself.
    // Classic tags have no pageable resources, so this is a can't-happen guard
    // rather than a gap: refuse rather than emit a header describing the wrong
    // struct.
    if source.classic_struct_header.is_some() {
        return Err(Refusal::ClassicContainer);
    }
    let struct_index = map
        .struct_index(source.struct_index as usize)
        .ok_or(Refusal::UnmappedStruct)? as u32;

    let mut sub_chunks = Vec::with_capacity(source.sub_chunks.len());
    for entry in &source.sub_chunks {
        let field_index = match entry.field_index {
            Some(index) => Some(map.field_index(index as usize).ok_or(Refusal::UnmappedField)? as u32),
            None => None,
        };
        let content = match &entry.content {
            TagSubChunkContent::Struct(nested) => {
                TagSubChunkContent::Struct(retarget_struct_data(nested, map, target_layout)?)
            }
            TagSubChunkContent::Block(block) => {
                TagSubChunkContent::Block(Arc::new(retarget_block_data(block, map, target_layout)?))
            }
            TagSubChunkContent::EmptyBlock { block_index, flags } => TagSubChunkContent::EmptyBlock {
                block_index: map.block_index(*block_index as usize).ok_or(Refusal::UnmappedStruct)? as u32,
                flags: *flags,
            },
            TagSubChunkContent::Array(elements) => TagSubChunkContent::Array(
                elements
                    .iter()
                    .map(|element| retarget_struct_data(element, map, target_layout))
                    .collect::<Result<_, _>>()?,
            ),
            // Layout-independent payloads: a tag reference is a group tag plus a
            // path, string ids are utf-8, and a `data` payload is opaque bytes
            // whose definition name the identity proof already compared.
            TagSubChunkContent::TagReference(bytes) => {
                TagSubChunkContent::TagReference(bytes.clone())
            }
            TagSubChunkContent::StringId(bytes) => TagSubChunkContent::StringId(bytes.clone()),
            TagSubChunkContent::OldStringId(bytes) => TagSubChunkContent::OldStringId(bytes.clone()),
            TagSubChunkContent::Data(bytes) => TagSubChunkContent::Data(bytes.clone()),
            TagSubChunkContent::EmptyPlaceholder => TagSubChunkContent::EmptyPlaceholder,
            // A runtime pointer into the process that wrote it. Matching
            // schemas do not make one meaningful anywhere else.
            TagSubChunkContent::ApiInterop(_) => return Err(Refusal::ApiInterop),
            // Not seen in the shipped corpora. Refuse rather than guess at what
            // a resource inside a resource means.
            TagSubChunkContent::Resource(_) => return Err(Refusal::NestedResource),
        };
        sub_chunks.push(TagSubChunkEntry { field_index, content });
    }

    Ok(TagStructData { struct_index, classic_struct_header: None, sub_chunks: sub_chunks.into_boxed_slice() })
}

fn retarget_block_data(
    source: &TagBlockData,
    map: &crate::tag_files::schema_compat::StructIndexMap,
    target_layout: &TagLayout,
) -> Result<TagBlockData, crate::tag_files::tag_groups::TagResourceCopyError> {
    use crate::tag_files::tag_groups::TagResourceCopyError as Refusal;

    if source.classic.as_ref().is_some_and(|classic| classic.header.is_some() || classic.trailing.is_some()) {
        return Err(Refusal::ClassicContainer);
    }
    let block_index = map
        .block_index(source.block_index as usize)
        .ok_or(Refusal::UnmappedStruct)? as u32;

    // `block_element_size` infers an element's size from
    // `raw_data.len() / elements.len()`, so a block whose bytes disagree with
    // the target's declared struct size would not fail loudly — it would
    // silently change how every later read slices this block. Check here,
    // where the expected size is known.
    let element_size =
        target_layout.struct_layouts[target_layout.block_layouts[block_index as usize].struct_index as usize].size;
    let expected = element_size * source.elements.len();
    if source.raw_data.len() != expected {
        return Err(Refusal::ElementSizeMismatch {
            block: target_layout
                .get_string(target_layout.block_layouts[block_index as usize].name_offset)
                .unwrap_or("")
                .to_owned(),
            expected,
            got: source.raw_data.len(),
        });
    }

    Ok(TagBlockData {
        block_index,
        flags: source.flags,
        raw_data: source.raw_data.clone(),
        endian: source.endian,
        elements: source.elements.try_map(|element| retarget_struct_data(element, map, target_layout))?,
        classic: None,
    })
}

/// Match a struct field's stored name against a lookup query, comparing the
/// *clean* (markup-free) form of both sides.
///
/// Field names embed markup — `:units`, `#help`, `[range]`, `{alias}`,
/// `*`/`!`/`^` flags, and the Halo 2 `model_animation_graph` `|<code>` dumper
/// suffix (see [`crate::tag_files::tag_field_names`]). Different tag sources store a name at
/// different stages of cleaning (classic `from_json` keeps `[range]`; some
/// modern blays keep `*`; jmad blocks keep `|<code>`), and callers may query
/// with either the clean or a marked-up name. Cleaning both sides makes lookups
/// markup-insensitive regardless of source — this is what lets a path segment
/// built from a raw name like `ambient color:[0,255]` or `animations|ABCDCC`
/// still resolve.
pub fn field_name_matches(stored: Option<&str>, query: &str) -> bool {
    clean_field_name_matches(stored, &crate::tag_files::tag_field_names::clean_field_name(query))
}

/// [`field_name_matches`] for a query that is already clean, so a loop over a
/// struct's fields cleans it once rather than once per field.
pub fn clean_field_name_matches(stored: Option<&str>, clean_query: &str) -> bool {
    let Some(stored) = stored else { return false };
    first_byte_may_match(stored.as_bytes().first().copied(), clean_query)
        && crate::tag_files::tag_field_names::clean_field_name(stored) == clean_query
}

/// [`clean_field_name_matches`] for the layout name at `name_offset`, ruling
/// the field out on its first byte before the name is even read as a string.
pub fn layout_field_name_matches(layout: &TagLayout, name_offset: u32, clean_query: &str) -> bool {
    if !first_byte_may_match(layout.string_data.get(name_offset as usize).copied(), clean_query) {
        return false;
    }
    match stored_name_bytes_match(&layout.string_data, name_offset as usize, clean_query.as_bytes()) {
        Some(verdict) => verdict,
        None => clean_field_name_matches(layout.get_string(name_offset), clean_query),
    }
}

/// Decide [`clean_field_name_matches`] on the stored name's raw bytes when
/// that is simple, skipping the UTF-8 check and the clean: the stored name
/// cleans to `query` exactly when it starts with `query` and what follows is
/// ASCII whitespace up to a markup marker or the end (`query` is clean, so it
/// holds no marker itself). `None` — take the slow path — when the name has a
/// `/` (cleaned to `\`) or anything but ASCII after the prefix.
fn stored_name_bytes_match(strings: &[u8], offset: usize, query: &[u8]) -> Option<bool> {
    let stored = strings.get(offset..)?;
    let stored = &stored[..stored.iter().position(|&b| b == 0).unwrap_or(stored.len())];
    if !stored.starts_with(query) {
        return if stored.contains(&b'/') { None } else { Some(false) };
    }
    let rest = &stored[query.len()..];
    for (i, &byte) in rest.iter().enumerate() {
        if crate::tag_files::tag_field_names::is_name_marker(byte) {
            // The slow path reads the whole name as UTF-8 before cleaning.
            return std::str::from_utf8(&rest[i..]).is_ok().then_some(true);
        }
        if !byte.is_ascii() || byte == b'/' {
            return None;
        }
        // `char::is_whitespace`, as `trim_end` uses — it counts `\x0B`,
        // which `u8::is_ascii_whitespace` does not.
        if !(byte as char).is_whitespace() {
            return Some(false);
        }
    }
    Some(true)
}

/// Whether a stored name starting with `stored_first` can clean to
/// `clean_query`. A stored name's clean form, when not empty, starts with the
/// stored name's own first byte (`/` becoming `\`): cleaning only trims the end
/// and maps `/`. So a first byte that can't match rules the field out without
/// cleaning it — which is almost every field a lookup walks past. A stored
/// name that is empty (first byte the terminator) matches only an empty query.
fn first_byte_may_match(stored_first: Option<u8>, clean_query: &str) -> bool {
    match (stored_first, clean_query.as_bytes().first()) {
        (Some(have), Some(&want)) => have == want || (have == b'/' && want == b'\\'),
        _ => true,
    }
}

/// How many blocks deep a tag is followed when it is read. No shipped
/// layout nests structs, arrays and blocks more than nine deep in all.
pub const MAX_BLOCK_NESTING: u32 = 64;

impl TagStructData {
    /// This struct plus every struct and array element nested in it (not
    /// counting block elements, which are read rather than built).
    fn instance_count(&self) -> u64 {
        1 + self
            .sub_chunks
            .iter()
            .map(|entry| match &entry.content {
                TagSubChunkContent::Struct(nested) => nested.instance_count(),
                TagSubChunkContent::Array(elements) => elements.iter().map(Self::instance_count).sum(),
                _ => 0,
            })
            .sum::<u64>()
    }

    /// Append an entry to [`Self::sub_chunks`]. The list is a boxed slice, so
    /// this reallocates it; only an edit that gives a field a chunk it was
    /// read without comes here.
    pub fn push_sub_chunk(&mut self, entry: TagSubChunkEntry) {
        let mut sub_chunks = std::mem::take(&mut self.sub_chunks).into_vec();
        sub_chunks.push(entry);
        self.sub_chunks = sub_chunks.into_boxed_slice();
    }

    /// Whether this tree holds only the scaffolding its layout implies —
    /// nested structs and arrays, each scaffolding too — and nothing an
    /// element could differ by: no leaf chunk, block, resource, orphan
    /// placeholder or classic header.
    pub fn is_scaffold_only(&self) -> bool {
        self.is_scaffold(false)
    }

    /// [`Self::is_scaffold_only`], or `allow_placeholders` and the tree
    /// differs from scaffolding only by orphan placeholders.
    fn is_scaffold(&self, allow_placeholders: bool) -> bool {
        self.classic_struct_header.is_none()
            && self.sub_chunks.iter().all(|entry| match (&entry.content, entry.field_index) {
                (TagSubChunkContent::Struct(nested), Some(_)) => nested.is_scaffold(allow_placeholders),
                (TagSubChunkContent::Array(elements), Some(_)) => {
                    elements.iter().all(|element| element.is_scaffold(allow_placeholders))
                }
                (TagSubChunkContent::EmptyPlaceholder, None) => allow_placeholders,
                _ => false,
            })
    }

    /// Whether pasting `source` over this tree should leave this tree as it
    /// is: this tree is scaffolding (see [`Self::is_scaffold_only`]) and so is
    /// `source` but for orphan placeholders.
    ///
    /// Two trees of the same shape can then differ only by those
    /// placeholders — the chunk of a writer bug, which a new element never
    /// carries either — and by their struct indices, which in this tree are
    /// already its own layout's. Keeping the tree is also what lets a uniform
    /// block (see [`TagBlockElements`]) share one among all its elements: a
    /// placeholder pasted into the shared tree would be written once per
    /// element.
    pub fn keeps_tree_on_paste_of(&self, source: &Self) -> bool {
        self.is_scaffold_only() && source.is_scaffold(true)
    }

    /// Whether `self` and `other` are the same scaffold-only tree (see
    /// [`Self::is_scaffold_only`]): same struct, same entries, all the way
    /// down. `false` whenever either holds anything but scaffolding.
    pub fn same_scaffold(&self, other: &Self) -> bool {
        self.struct_index == other.struct_index
            && self.classic_struct_header.is_none()
            && other.classic_struct_header.is_none()
            && self.sub_chunks.len() == other.sub_chunks.len()
            && self.sub_chunks.iter().zip(other.sub_chunks.iter()).all(|(a, b)| {
                a.field_index.is_some()
                    && a.field_index == b.field_index
                    && match (&a.content, &b.content) {
                        (TagSubChunkContent::Struct(a), TagSubChunkContent::Struct(b)) => a.same_scaffold(b),
                        (TagSubChunkContent::Array(a), TagSubChunkContent::Array(b)) => {
                            a.len() == b.len() && a.iter().zip(b.iter()).all(|(a, b)| a.same_scaffold(b))
                        }
                        _ => false,
                    }
            })
    }

    /// Parse a `tgst` chunk.
    ///
    /// This method parses only the `tgst` header and its sub-chunks; the raw
    /// bytes themselves stay in the enclosing block's `raw_data`.
    ///
    /// `depth` is how many blocks enclose this struct (see
    /// [`TagBlockData::read`]).
    fn read(
        layout: &TagLayout,
        definition: &TagStructLayout,
        reader: &mut TreeReader<'_>,
        depth: u32,
    ) -> Result<Self, TagReadError> {
        let header_at = reader.at as u64;
        let header = reader.chunk_header()?;
        if header.signature != TGST {
            return Err(TagReadError::BadChunkSignature {
                offset: header_at,
                expected: *b"tgst",
                got: header.signature.to_be_bytes(),
            });
        }
        // tgst.version always equals tgst.size. Treat divergence as
        // size-mismatch since the version field is being used as a
        // duplicate size carrier here.
        if header.version != header.size {
            let content_at = reader.at as u64;
            return Err(TagReadError::ChunkSizeMismatch {
                chunk: "tgst",
                started_at: content_at,
                ended_at: content_at + u64::from(header.version),
                expected_end: content_at + u64::from(header.size),
            });
        }

        // tgst with size=0 is a null struct: no sub-chunks follow.
        let sub_chunks = if header.size != 0 {
            let chunk = reader.enter(header.size, "tgst")?;
            let mut sub_chunks = read_sub_chunks(layout, definition, reader, depth)?;

            // The chunk of a zero-byte struct the layout dropped (see
            // `absorb_empty_tgsts`) lands here when no later field writes a
            // chunk. Preserve them as EmptyPlaceholder entries so write-side
            // re-emits them at the same position.
            absorb_empty_tgsts(reader, "trailing empty tgst", &mut sub_chunks)?;
            reader.leave(&chunk)?;

            // Boxing drops what trailing placeholders grew the list past
            // the capacity `read_sub_chunks` sized it to.
            sub_chunks.into_boxed_slice()
        } else {
            // Empty tgst (size=0): no sub-chunk bytes on disk, but the
            // struct may still hold fixed-size containers (Array,
            // Struct) that need scaffolding to be navigable via the
            // API. Same situation as a simple-block element, and as there
            // the scaffolding is built once per struct and copied.
            reader.cache.empty_default(layout, definition.index as usize, reader.endian).sub_chunks.clone()
        };

        Ok(Self {
            struct_index: definition.index,
            sub_chunks,
            classic_struct_header: None,
        })
    }

    /// Write this struct as a `tgst` chunk. Emits only the sub_chunks
    /// content; the struct's raw bytes flow out through the enclosing
    /// block's `raw_data` concatenation.
    pub fn write(&self, layout: &TagLayout, out: &mut Vec<u8>) -> std::io::Result<()> {
        let start = begin_tag_chunk(out, TGST, 0);
        write_sub_chunks(&self.sub_chunks, layout, out)?;
        // A tgst carries its size in the version slot as well.
        let size = end_tag_chunk(out, start);
        out[start + 4..start + 8].copy_from_slice(&size.to_le_bytes());
        Ok(())
    }

    /// A field with `offset` where it really lies in this struct's bytes.
    fn placed_field(&self, layout: &TagLayout, field_index: usize) -> TagFieldLayout {
        TagFieldLayout { offset: self.field_offset(layout, field_index) as u32, ..layout.fields[field_index] }
    }

    /// Where a field lies in this struct's bytes. The layout's offsets assume
    /// every inline struct is the version it sizes, but a tagged one carries
    /// its own in a header, and an older Halo 2 tag stores the older size: a
    /// `mapping_function` of 32 bytes where the layout allows 12.
    pub fn field_offset(&self, layout: &TagLayout, field_index: usize) -> usize {
        let offset = layout.fields[field_index].offset as usize;
        offset.saturating_add_signed(self.inline_growth(layout, field_index))
    }

    /// This struct's bytes as stored, its inline structs' versions included.
    pub fn stored_size(&self, layout: &TagLayout) -> usize {
        let size = layout.struct_layouts[self.struct_index as usize].size;
        size.saturating_add_signed(self.inline_growth(layout, usize::MAX))
    }

    /// How much further on the inline structs ahead of `field_index` end up
    /// than the layout has them.
    ///
    /// Only a tagged struct can be stored at another size than the layout
    /// gives it (an untagged one is sized as its own `struct_index`, so it
    /// adds only what its own inline structs add), so a layout with none
    /// has no growth anywhere and skips the walk.
    fn inline_growth(&self, layout: &TagLayout, field_index: usize) -> isize {
        if !layout.has_versioned_structs {
            return 0;
        }
        let mut growth = 0;
        for entry in &self.sub_chunks {
            let (Some(at), TagSubChunkContent::Struct(nested)) = (entry.field_index, &entry.content) else {
                continue;
            };
            if (at as usize) < field_index {
                // A tagged struct is sized as its latest, any other as what
                // it is; see `inline_struct_static_index`.
                let definition = layout.fields[at as usize].definition as usize;
                let tagged = layout.struct_tags.get(definition).is_some_and(|tag| *tag != 0);
                let sized = if tagged { definition } else { nested.struct_index as usize };
                growth += nested.stored_size(layout) as isize - layout.struct_layouts[sized].size as isize;
            }
        }
        growth
    }

    /// Write `value` back to this struct.
    ///
    /// Primitive, enum/flag, and math values mutate `struct_raw` at
    /// the field's offset. Sub-chunk leaf values swap the matching
    /// `TagSubChunkEntry.content`; that entry is expected to exist
    /// already (set on read or via `new_default`). The caller has
    /// already checked that `value` is of the field's type; this
    /// refuses a field whose bytes or sub-chunk are not there.
    pub fn set_field(
        &mut self,
        layout: &TagLayout,
        struct_raw: &mut [u8],
        field_index: usize,
        value: TagFieldData,
        endian: Endian,
    ) -> Result<(), TagSetError> {
        let field = &self.placed_field(layout, field_index);
        let size = field.byte_width(layout);
        // A classic legacy `old string id` is 32 inline bytes with no
        // sub-chunk (see `deserialize_field`).
        let inline_old_string_id = field.field_type == TagFieldType::OldStringId && size == 32;
        let in_sub_chunk = !inline_old_string_id
            && matches!(
                field.field_type,
                TagFieldType::StringId
                    | TagFieldType::OldStringId
                    | TagFieldType::TagReference
                    | TagFieldType::Data
                    | TagFieldType::ApiInterop
            );
        // The encoder writes the value's own width, which a doctored layout
        // can declare smaller than it is: bound by the larger of the two.
        // A sub-chunk field still needs its inline header: the classic
        // writer stores a reference's path length and a data field's size
        // there, so a value set where those words were cut off by a
        // truncated element would be emitted with no length to find it by.
        let width = size.max(value.field_type().inline_width().unwrap_or(0));
        if (field.offset as usize).checked_add(width).is_none_or(|end| end > struct_raw.len()) {
            return Err(TagSetError::Absent);
        }
        if inline_old_string_id {
            let TagFieldData::OldStringId(value) = &value else {
                return Err(TagSetError::TypeMismatch { expected: "old string id", got: value.field_type().name() });
            };
            let offset = field.offset as usize;
            encode_null_padded_string(&value.string, &mut struct_raw[offset..offset + 32]);
            return Ok(());
        }
        if in_sub_chunk {
            let content = sub_chunk_mut(layout, self, field_index).ok_or(TagSetError::Absent)?;
            if let Some(new_content) = serialize_field(field, value, struct_raw, endian) {
                *content = new_content;
            }
        } else {
            serialize_field(field, value, struct_raw, endian);
        }
        Ok(())
    }

    /// Build a struct tree with default sub_chunks for every
    /// sub-chunk-bearing field. Used by [`TagBlockData::add_element`]
    /// and friends to initialize a new element's struct tree. Does
    /// not allocate any raw bytes — the caller (the block) provides
    /// them by growing its own `raw_data`.
    ///
    /// This is the engine's `tag_placement_new` — the callback the tag system
    /// runs over a newly created element — so a field whose definition has a
    /// non-empty initial value gets it here rather than starting as garbage or,
    /// in our case, as nothing at all. See `default_data_bytes`.
    pub fn new_default(layout: &TagLayout, struct_index: usize, endian: Endian) -> Self {
        let struct_layout = &layout.struct_layouts[struct_index];
        let mut sub_chunks = Vec::new();
        let mut field_index = struct_layout.first_field_index as usize;

        loop {
            let field = &layout.fields[field_index];
            if field.field_type == TagFieldType::Terminator {
                break;
            }

            let content: Option<TagSubChunkContent> = match field.field_type {
                TagFieldType::Struct => Some(TagSubChunkContent::Struct(
                    // Instantiate the CANONICAL (latest) variant a versioned
                    // struct field points at — new tags use the newest schema.
                    // A corpus sweep confirms this matches real H2 usage (e.g.
                    // 97.5% of `mapping_function` occurrences are the canonical
                    // v1, not the legacy `__v0`).
                    TagStructData::new_default(layout, field.definition as usize, endian),
                )),
                TagFieldType::Block => {
                    let block_layout = &layout.block_layouts[field.definition as usize];
                    Some(TagSubChunkContent::EmptyBlock { block_index: block_layout.index, flags: 0 })
                }
                TagFieldType::Array => {
                    let array_layout = &layout.array_layouts[field.definition as usize];
                    let mut elements = Vec::with_capacity(array_layout.count as usize);
                    for _ in 0..array_layout.count {
                        elements.push(TagStructData::new_default(
                            layout,
                            array_layout.struct_index as usize,
                            endian,
                        ));
                    }
                    Some(TagSubChunkContent::Array(elements.into_boxed_slice()))
                }
                TagFieldType::TagReference => Some(TagSubChunkContent::TagReference(Vec::new())),
                TagFieldType::StringId => Some(TagSubChunkContent::StringId(Vec::new())),
                // A legacy (`ambl`/`LAMB`) old string id is 32 inline bytes with
                // no sub-chunk, the same test `deserialize_field` and
                // `set_field` make. A phantom entry here was later matched by
                // the save's count sync, which wrote its zero length over
                // characters 2-3 of the inline name.
                TagFieldType::OldStringId
                    if layout.field_types.get(field.type_index as usize).is_some_and(|t| t.size == 32) =>
                {
                    None
                }
                TagFieldType::OldStringId => Some(TagSubChunkContent::OldStringId(Vec::new())),
                TagFieldType::Data => {
                    let bytes = Self::default_data_bytes(layout, field, endian);
                    Some(TagSubChunkContent::Data(TagPayload::Own(bytes)))
                }
                TagFieldType::ApiInterop => {
                    // What a new interop payload should hold is not settled:
                    // the tools nest a chunk here, and no shipped tag carries
                    // one to compare against. Kept as it was until it is.
                    Some(TagSubChunkContent::ApiInterop(vec![0u8; 12]))
                }
                TagFieldType::PageableResource => {
                    Some(TagSubChunkContent::Resource(Box::new(TagResourceChunk::Null)))
                }
                _ => None,
            };

            if let Some(content) = content {
                sub_chunks.push(TagSubChunkEntry {
                    field_index: Some(field_index as u32),
                    content,
                });
            }

            field_index += 1;
        }

        // Boxed: held for as long as the element lives, with no growth slack.
        Self {
            struct_index: struct_layout.index,
            sub_chunks: sub_chunks.into_boxed_slice(),
            classic_struct_header: None,
        }
    }

    /// The bytes a newly created `data` field starts with.
    ///
    /// Almost every data definition starts empty, which is what a zeroed
    /// `s_tag_data` means and what this returns. `function_definition_data` is
    /// the exception: the engine hands a fresh `mapping_function` a real
    /// 32-byte Identity function through
    /// `c_function_definition::tag_placement_new`, and treats a blob under 32
    /// bytes as invalid — `ensure_valid` resizes and zeroes one on sight.
    /// Leaving it empty produced a function no shipped tag has (0 empty out of
    /// 361,707 across Reach, Halo 3 and Halo 4) and, in the editor, a field that
    /// fell back to a raw byte row with no function UI at all.
    ///
    /// Keyed on the definition *name* rather than a struct- or field-name
    /// heuristic, because the name is exact: all 248 uses of
    /// `function_definition_data` are `mapping_function*` structs, and no other
    /// data definition in any game is named anything like it. Halo 2 and classic
    /// Halo CE have no such definition — their functions are typed structs
    /// (`MAPP`, `functions_block_struct`), not blobs — so they get `Vec::new()`
    /// here, which is correct: there is no blob to seed.
    fn default_data_bytes(layout: &TagLayout, field: &TagFieldLayout, endian: Endian) -> Vec<u8> {
        let name = layout
            .data_definition_name_offsets
            .get(field.definition as usize)
            .and_then(|offset| layout.get_string(*offset));
        match name {
            Some("function_definition_data") => {
                crate::tag_function::default_function_definition_bytes(endian)
            }
            _ => Vec::new(),
        }
    }

    /// Iterate the user-addressable field names of this struct:
    /// everything except terminator / pad / useless_pad / skip /
    /// explanation / unknown. Empty names are skipped too.
    pub fn field_names<'a>(
        &'a self,
        layout: &'a TagLayout,
    ) -> impl Iterator<Item = &'a str> + 'a {
        let struct_layout = &layout.struct_layouts[self.struct_index as usize];
        let start = struct_layout.first_field_index as usize;
        layout.fields[start..]
            .iter()
            .take_while(|f| f.field_type != TagFieldType::Terminator)
            .filter(|f| !f.field_type.is_hidden())
            .filter_map(|f| layout.get_string(f.name_offset))
            .filter(|name| !name.is_empty())
    }

    /// Step into a nested struct field. Returns `(nested_struct,
    /// nested_raw)` where `nested_raw` is the slice of `element_raw`
    /// covering the nested struct's bytes. Returns `None` if
    /// `field_index` isn't a Struct field or the sub-chunk is
    /// missing.
    pub fn nested_struct<'a>(
        &'a self,
        layout: &TagLayout,
        element_raw: &'a [u8],
        field_index: usize,
    ) -> Option<(&'a TagStructData, &'a [u8])> {
        let field = &layout.fields[field_index];
        if field.field_type != TagFieldType::Struct {
            return None;
        }
        let TagSubChunkContent::Struct(nested) = sub_chunk(layout, self, field_index)? else {
            return None;
        };
        let nested_size = nested.stored_size(layout);
        let offset = self.field_offset(layout, field_index);
        // A truncated (clamped) parent element may not carry this inline
        // struct's full bytes (or any of them). Clamp the sub-slice to
        // what's present — fully-absent → None, partially-present → the
        // available prefix, where each missing inner field then decodes
        // as absent via the guard in `deserialize_field`. Mirrors the H2
        // engine's zero-fill of bytes past `stored_size`.
        if offset >= element_raw.len() {
            return None;
        }
        let end = (offset + nested_size).min(element_raw.len());
        Some((nested, &element_raw[offset..end]))
    }

    /// Mutable counterpart to [`Self::nested_struct`].
    pub fn nested_struct_mut<'a>(
        &'a mut self,
        layout: &TagLayout,
        element_raw: &'a mut [u8],
        field_index: usize,
    ) -> Option<(&'a mut TagStructData, &'a mut [u8])> {
        let field = &layout.fields[field_index];
        if field.field_type != TagFieldType::Struct {
            return None;
        }
        // Pre-compute sizing before borrowing sub_chunks mutably.
        let offset = self.field_offset(layout, field_index);

        let TagSubChunkContent::Struct(nested) = sub_chunk_mut(layout, self, field_index)? else {
            return None;
        };
        let nested_size = nested.stored_size(layout);
        // Same truncated-element clamp as the read-path `nested_struct`.
        if offset >= element_raw.len() {
            return None;
        }
        let end = (offset + nested_size).min(element_raw.len());
        Some((nested, &mut element_raw[offset..end]))
    }
}

//================================================================================
// Reading
//================================================================================

/// Reads the chunks of one stream of a tag, each within the one around it.
///
/// One grammar for a file in memory and for one that a skim reads piece by
/// piece: only the way to the bytes differs.
pub(in crate::tag_files) struct TreeReader<'a> {
    source: Source<'a>,
    endian: Endian,
    /// Where the next read starts, counted from the first byte of the file.
    at: usize,
    /// Where the chunk that is being read ends. No read goes past it, and no
    /// size that does is believed.
    end: usize,
    /// Leave payloads of more than [`TagSkim::PAYLOAD`] bytes where they are.
    skip: bool,
    /// With `skip`: big blocks of plain rows are such payloads too
    /// ([`passes_over_rows`](crate::tag_files::tag_skim::passes_over_rows)).
    pub(in crate::tag_files) skip_rows: bool,
    cache: ReadCache,
}

enum Source<'a> {
    /// The whole file; `bytes` are `file`'s.
    Memory { file: &'a TagBytes, bytes: &'a [u8] },
    File(FileWindow<'a>),
}

/// A chunk that is being read ([`TreeReader::enter`]).
pub(in crate::tag_files) struct OpenChunk {
    chunk: &'static str,
    start: usize,
    /// The end of the chunk around it.
    outer_end: usize,
}

impl<'a> TreeReader<'a> {
    /// What `input` has yet to read. `file` is the same bytes, for the
    /// payloads that stay in them.
    pub(in crate::tag_files) fn in_memory(
        input: &Cursor<'a>,
        file: &'a TagBytes,
        skip: bool,
    ) -> Result<Self, TagReadError> {
        // `TagBytes` stop at 4 GB: a payload behind that has no place in them.
        check_available(file.len(), input.data().len() as u64, "tag file")?;
        Ok(Self {
            source: Source::Memory { file, bytes: input.data() },
            endian: input.endian(),
            at: input.position(),
            end: input.data().len(),
            skip,
            skip_rows: true,
            cache: ReadCache::default(),
        })
    }

    /// The file `input` of `size` bytes from `at` on, without its big payloads:
    /// those are stepped over.
    pub(in crate::tag_files) fn of_file(
        input: &'a mut (impl Read + Seek),
        size: u64,
        at: usize,
        endian: Endian,
    ) -> Result<Self, TagReadError> {
        check_available(u32::MAX as usize, size, "tag file")?;
        let end = size as usize;
        check_available(end, at as u64, "tag file")?;
        Ok(Self {
            source: Source::File(FileWindow { input, size: end, bytes: Vec::new(), start: 0 }),
            endian,
            at,
            end,
            skip: true,
            skip_rows: true,
            cache: ReadCache::default(),
        })
    }

    /// Where the next read starts.
    pub(in crate::tag_files) fn position(&self) -> usize {
        self.at
    }

    /// The bytes left of the chunk that is being read.
    fn remaining(&self) -> usize {
        self.end.saturating_sub(self.at)
    }

    /// The next `size` bytes, without stepping over them.
    #[inline]
    fn view(&mut self, size: usize) -> Result<&[u8], TagReadError> {
        let range = slice::range(self.at, size, self.end)?;
        match &mut self.source {
            Source::Memory { bytes, .. } => Ok(&bytes[range]),
            Source::File(window) => window.view(range),
        }
    }

    fn u32(&mut self) -> Result<u32, TagReadError> {
        let endian = self.endian;
        let value = Cursor::new(self.view(4)?, 0, endian).u32()?;
        self.at += 4;
        Ok(value)
    }

    /// The next chunk header, without stepping over it.
    fn peek_header(&mut self) -> Result<TagChunkHeader, TagReadError> {
        let endian = self.endian;
        Cursor::new(self.view(12)?, 0, endian).chunk_header()
    }

    /// The next chunk header, whatever chunk it is.
    fn chunk_header(&mut self) -> Result<TagChunkHeader, TagReadError> {
        let header = self.peek_header()?;
        self.at += 12;
        Ok(header)
    }

    /// See [`Cursor::expect_chunk`].
    pub(in crate::tag_files) fn expect_chunk(
        &mut self,
        signature: u32,
        version: u32,
        chunk: &'static str,
    ) -> Result<TagChunkHeader, TagReadError> {
        let (at, endian) = (self.at as u64, self.endian);
        let header = Cursor::new(self.view(12)?, 0, endian)
            .expect_chunk(signature, version, chunk)
            .map_err(|error| error.at_base(at))?;
        self.at += 12;
        Ok(header)
    }

    /// Go into a chunk's content of `size` bytes. Nothing past it is read until
    /// [`Self::leave`].
    pub(in crate::tag_files) fn enter(&mut self, size: u32, chunk: &'static str) -> Result<OpenChunk, TagReadError> {
        check_available(self.remaining(), u64::from(size), chunk)?;
        let open = OpenChunk { chunk, start: self.at, outer_end: self.end };
        self.end = self.at + size as usize;
        Ok(open)
    }

    /// Back into the chunk around `open`, all of which must have been read.
    pub(in crate::tag_files) fn leave(&mut self, open: &OpenChunk) -> Result<(), TagReadError> {
        if self.at != self.end {
            return Err(TagReadError::ChunkSizeMismatch {
                chunk: open.chunk,
                started_at: open.start as u64,
                ended_at: self.at as u64,
                expected_end: self.end as u64,
            });
        }
        self.end = open.outer_end;
        Ok(())
    }

    /// The chunk that is next, header and content, if it has `signature`. Of
    /// another chunk, or one that runs past what is around it, no more than
    /// whoever reads the chunk from here needs to report it.
    fn whole_chunk(&mut self, signature: [u8; 4]) -> Result<Cursor<'_>, TagReadError> {
        let header = self.peek_header()?;
        let content = if header.signature == u32::from_be_bytes(signature) { header.size as usize } else { 0 };
        let size = 12 + content.min(self.remaining() - 12);
        let endian = self.endian;
        Ok(Cursor::new(self.view(size)?, 0, endian))
    }

    /// The content of a version-0 chunk that is carried as it is.
    fn leaf(&mut self, signature: [u8; 4], chunk: &'static str) -> Result<Vec<u8>, TagReadError> {
        let start = self.at;
        let mut input = self.whole_chunk(signature)?;
        let content = input.leaf_chunk(signature, chunk).map_err(|error| error.at_base(start as u64))?;
        let content = input.data()[content].to_vec();
        self.at = start + 12 + content.len();
        Ok(content)
    }

    /// The next `size` bytes of `chunk` as a payload; those that `may_pass` are
    /// stepped over if they are many and this is a skim.
    fn payload(&mut self, size: u64, may_pass: bool, chunk: &'static str) -> Result<TagPayload, TagReadError> {
        check_available(self.remaining(), size, chunk)?;
        let range = self.at..self.at + size as usize;
        self.at = range.end;
        if self.skip && may_pass && range.len() > TagSkim::PAYLOAD {
            return Ok(TagPayload::Passed { at: range.start as u64, len: range.len() as u32 });
        }
        match &mut self.source {
            Source::Memory { file, .. } => Ok(TagPayload::of_file(file, range)),
            Source::File(window) => {
                let at = range.start as u64;
                let bytes = window.take(range)?;
                Ok(if bytes.len() < TagPayload::SHARE_FROM {
                    TagPayload::Own(bytes)
                } else {
                    TagPayload::Shared(TagBytes::placed(bytes, at))
                })
            }
        }
    }

    /// Step over a size-0 `tgst` if one is next, saying whether it did.
    /// Anything else is left unread, for [`TagStructData::read`] to read or
    /// report.
    fn skip_empty_tgst(&mut self) -> Result<bool, TagReadError> {
        if self.remaining() < 12 {
            return Ok(false);
        }
        let header = self.peek_header()?;
        let empty = header.signature == TGST && header.version == 0 && header.size == 0;
        if empty {
            self.at += 12;
        }
        Ok(empty)
    }

    /// The `blay` chunk that is next, shared with every tag read before whose
    /// chunk is the same bytes (see [`read_layout_shared`]).
    pub(in crate::tag_files) fn layout(
        &mut self,
    ) -> Result<(Arc<TagLayout>, SingleTagFileLayoutIdentifier), TagReadError> {
        let start = self.at;
        let mut input = self.whole_chunk(*b"blay")?;
        let read = read_layout_shared(&mut input).map_err(|error| error.at_base(start as u64))?;
        let length = input.position();
        self.at = start + length;
        Ok(read)
    }
}

/// A file that is read a piece at a time. The chunks between two payloads are
/// small and close together, so one piece serves many of them.
struct FileWindow<'a> {
    input: &'a mut dyn ReadSeek,
    /// The bytes of the whole file.
    size: usize,
    /// The piece held, and where in the file it starts.
    bytes: Vec<u8>,
    start: usize,
}

trait ReadSeek: Read + Seek {}

impl<T: Read + Seek> ReadSeek for T {}

impl FileWindow<'_> {
    const PIECE: usize = 64 * 1024;
    const PROBE: usize = 4096;

    /// The bytes `range` of the file, which must be within it.
    fn view(&mut self, range: Range<usize>) -> Result<&[u8], TagReadError> {
        let from = match self.held(&range) {
            Some(held) => held.start,
            None => {
                // After a skipped payload the next records are often just a
                // few headers before another payload. Start small there, but
                // keep full read-ahead when walking consecutive records.
                let sequential = !self.bytes.is_empty() && range.start >= self.start
                    && range.start <= self.start + self.bytes.len();
                let ahead = if sequential { Self::PIECE } else { Self::PROBE };
                let size = range.len().max(ahead).min(self.size - range.start);
                let mut piece = std::mem::take(&mut self.bytes);
                piece.resize(size, 0);
                self.input.seek(SeekFrom::Start(range.start as u64))?;
                self.input.read_exact(&mut piece)?;
                (self.bytes, self.start) = (piece, range.start);
                0
            }
        };
        Ok(&self.bytes[from..from + range.len()])
    }

    /// [`Self::view`], to keep. A long run does not go through the piece held.
    fn take(&mut self, range: Range<usize>) -> Result<Vec<u8>, TagReadError> {
        if let Some(held) = self.held(&range) {
            return Ok(self.bytes[held].to_vec());
        }
        let mut bytes = vec![0; range.len()];
        self.input.seek(SeekFrom::Start(range.start as u64))?;
        self.input.read_exact(&mut bytes)?;
        Ok(bytes)
    }

    /// Where `range` of the file is in the piece held, if all of it is.
    fn held(&self, range: &Range<usize>) -> Option<Range<usize>> {
        let from = range.start.checked_sub(self.start)?;
        let held = from..from + range.len();
        (held.end <= self.bytes.len()).then_some(held)
    }
}

#[test]
fn sparse_tag_headers_do_not_pull_in_the_next_payload() {
    let data: Vec<_> = (0..300_000).map(|i| (i % 251) as u8).collect();
    let mut input = std::io::Cursor::new(&data);
    let mut window = FileWindow { input: &mut input, size: data.len(), bytes: Vec::new(), start: 0 };
    for start in [64, 70_000, 145_000] {
        assert_eq!(window.view(start..start + 12).unwrap(), &data[start..start + 12]);
        assert_eq!(window.bytes.len(), FileWindow::PROBE);
    }
    let across = 145_000 + FileWindow::PROBE - 4;
    assert_eq!(window.view(across..across + 12).unwrap(), &data[across..across + 12]);
    assert_eq!(window.bytes.len(), FileWindow::PIECE);
    assert_eq!(window.view(299_988..300_000).unwrap(), &data[299_988..]);
}

/// Consume any empty (size 0) `tgst` chunks at the reader's position as
/// [`TagSubChunkContent::EmptyPlaceholder`] entries, stopping at the first
/// chunk that is anything else. `chunk` is their name in an error.
///
/// These are the chunks of zero-byte structs the tag's own layout no longer
/// lists. The writer walks the code layout and emits a `tgst` for every struct
/// field, including one with no bytes, but the persisted `blay` drops such a
/// field to a `custom` — and a `custom` there is indistinguishable from any
/// other, so nothing in the layout predicts the chunk. Halo 3 / ODST / Reach
/// `scenario_effect_scenery_block` is the shipped case: its `effect scenery
/// data` (`scenario_effect_scenery_datum_struct`, no fields) is a `custom` in
/// every tag, yet each element carries its empty `tgst` — trailing in Halo 3,
/// ahead of `multiplayer data` in Reach. The chunk can sit before any field
/// that writes one, so every such field absorbs ahead of itself.
fn absorb_empty_tgsts(
    reader: &mut TreeReader<'_>,
    chunk: &'static str,
    sub_chunks: &mut Vec<TagSubChunkEntry>,
) -> Result<(), TagReadError> {
    while reader.remaining() >= 12 {
        let header = reader.peek_header()?;
        if header.signature != TGST || header.size != 0 {
            break;
        }
        if header.version != 0 {
            return Err(TagReadError::BadChunkVersion { chunk, version: header.version });
        }
        reader.chunk_header()?;
        sub_chunks.push(TagSubChunkEntry {
            field_index: None,
            content: TagSubChunkContent::EmptyPlaceholder,
        });
    }
    Ok(())
}

/// Walk a struct definition's fields, reading each sub-chunk-producing
/// field's chunk from the stream. Primitive / pad / skip / custom /
/// explanation / terminator fields contribute nothing here — their
/// values live in `raw_data` at the precomputed `field.offset`.
fn read_sub_chunks(
    layout: &TagLayout,
    definition: &TagStructLayout,
    reader: &mut TreeReader<'_>,
    depth: u32,
) -> Result<Vec<TagSubChunkEntry>, TagReadError> {
    const ORPHAN: &str = "empty placeholder tgst";

    // One entry per chunk-writing field; only an orphan placeholder (see
    // `absorb_empty_tgsts`) grows it past that, and the caller boxes the
    // list, which trims it back. Millions of these lists stay alive for as
    // long as the tag does, so growth slack here was a sixth of a large tag's
    // heap.
    let mut sub_chunks = Vec::with_capacity(reader.cache.entry_count(layout, definition.index as usize));
    let first_field_index = definition.first_field_index as usize;

    for field_index in first_field_index.. {
        let field = &layout.fields[field_index];

        let content = match field.field_type {
            TagFieldType::Terminator => break,

            TagFieldType::Struct => {
                let nested_definition = &layout.struct_layouts[field.definition as usize];

                // A struct that expects no sub-chunks writes an empty tgst of its
                // own, which an orphan placeholder cannot be told apart from —
                // so only absorb ahead of a struct whose real tgst has content.
                // Taking the first empty tgst as the struct's own is harmless:
                // any orphan behind it is absorbed by the next field or as a
                // trailer, and position alone drives the write.
                if layout.get_struct_expected_children(field.definition as usize) > 0 {
                    absorb_empty_tgsts(reader, ORPHAN, &mut sub_chunks)?;
                }

                TagSubChunkContent::Struct(TagStructData::read(layout, nested_definition, reader, depth)?)
            }

            TagFieldType::Array => {
                let array_layout = &layout.array_layouts[field.definition as usize];
                let element_definition = &layout.struct_layouts[array_layout.struct_index as usize];

                let mut elements = Vec::with_capacity(array_layout.count as usize);

                for _ in 0..array_layout.count as usize {
                    let element_sub_chunks = read_sub_chunks(layout, element_definition, reader, depth)?;

                    elements.push(TagStructData {
                        struct_index: element_definition.index,
                        sub_chunks: element_sub_chunks.into_boxed_slice(),
                        classic_struct_header: None,
                    });
                }

                TagSubChunkContent::Array(elements.into_boxed_slice())
            }

            TagFieldType::Block => {
                absorb_empty_tgsts(reader, ORPHAN, &mut sub_chunks)?;
                let block_layout = &layout.block_layouts[field.definition as usize];
                let block = TagBlockData::read(layout, block_layout, reader, depth + 1)?;
                if block.elements.is_empty() {
                    TagSubChunkContent::EmptyBlock { block_index: block.block_index, flags: block.flags }
                } else {
                    TagSubChunkContent::Block(Arc::new(block))
                }
            }

            TagFieldType::TagReference => {
                absorb_empty_tgsts(reader, ORPHAN, &mut sub_chunks)?;
                TagSubChunkContent::TagReference(reader.leaf(*b"tgrf", "tgrf")?)
            }

            TagFieldType::StringId => {
                absorb_empty_tgsts(reader, ORPHAN, &mut sub_chunks)?;
                TagSubChunkContent::StringId(reader.leaf(*b"tgsi", "tgsi (string_id)")?)
            }

            TagFieldType::OldStringId => {
                absorb_empty_tgsts(reader, ORPHAN, &mut sub_chunks)?;
                TagSubChunkContent::OldStringId(reader.leaf(*b"tgsi", "tgsi (old_string_id)")?)
            }

            TagFieldType::ApiInterop => {
                absorb_empty_tgsts(reader, ORPHAN, &mut sub_chunks)?;
                TagSubChunkContent::ApiInterop(reader.leaf(*b"ti][", "ti][ (api_interop)")?)
            }

            TagFieldType::Data => {
                absorb_empty_tgsts(reader, ORPHAN, &mut sub_chunks)?;
                let header = reader.expect_chunk(u32::from_be_bytes(*b"tgda"), 0, "tgda")?;
                TagSubChunkContent::Data(reader.payload(u64::from(header.size), true, "tgda")?)
            }

            TagFieldType::PageableResource => {
                // A shipped tag can carry a pageable-resource field whose
                // `definition` indexes past its own `resource_layouts` table.
                // Report it instead of indexing out of bounds: a reader that
                // panics takes the whole app down on one bad tag.
                let resource_layout = layout
                    .resource_layouts
                    .get(field.definition as usize)
                    .ok_or(TagReadError::LayoutIndexOutOfBounds {
                        table: "resource_layouts",
                        index: field.definition,
                        len: layout.resource_layouts.len(),
                    })?;
                let resource_struct_definition = layout
                    .struct_layouts
                    .get(resource_layout.struct_index as usize)
                    .ok_or(TagReadError::LayoutIndexOutOfBounds {
                        table: "struct_layouts",
                        index: resource_layout.struct_index,
                        len: layout.struct_layouts.len(),
                    })?;

                absorb_empty_tgsts(reader, ORPHAN, &mut sub_chunks)?;
                let resource = read_resource(layout, resource_struct_definition, reader, depth)?;
                TagSubChunkContent::Resource(Box::new(resource))
            }

            // Primitives / pad / skip / custom / explanation / useless_pad.
            _ => {
                let field_type = &layout.field_types[field.type_index as usize];

                if field_type.needs_sub_chunk != 0 {
                    let name = layout
                        .get_string(field_type.name_offset)
                        .unwrap_or("<bad name>")
                        .to_owned();
                    return Err(TagReadError::UnsupportedFieldType { type_name: name });
                }
                continue;
            }
        };

        sub_chunks.push(TagSubChunkEntry { field_index: Some(field_index as u32), content });
    }

    Ok(sub_chunks)
}

/// Read a pageable resource's chunk; `definition` is its header struct.
fn read_resource(
    layout: &TagLayout,
    definition: &TagStructLayout,
    reader: &mut TreeReader<'_>,
    depth: u32,
) -> Result<TagResourceChunk, TagReadError> {
    let header = reader.chunk_header()?;
    let chunk = reader.enter(header.size, "pageable resource")?;

    let resource = match &header.signature.to_be_bytes() {
        b"tg\0c" => {
            if header.version != 0 {
                return Err(TagReadError::BadChunkVersion { chunk: "tg\\0c", version: header.version });
            }
            TagResourceChunk::Null
        }

        b"tgrc" => {
            if header.version != 0 {
                return Err(TagReadError::BadChunkVersion { chunk: "tgrc", version: header.version });
            }
            // Read by a skim too: it begins with the header struct, whose
            // values are part of the tag.
            let exploded = reader.expect_chunk(u32::from_be_bytes(*b"tgdt"), 0, "tgdt")?;
            TagResourceChunk::Exploded {
                exploded: reader.payload(u64::from(exploded.size), false, "tgdt")?,
                struct_data: TagStructData::read(layout, definition, reader, depth)?,
                xsync_state: None,
            }
        }

        b"tgxc" => {
            // MCC writes tgxc v0; the Halo 4 X360 dev
            // build writes v3 with a different internal
            // payload format. We preserve both the
            // bytes and the version so the monolithic
            // hydration pass can pick the right xsync
            // state shape downstream.
            let payload = reader.payload(u64::from(header.size), false, "tgxc")?;
            TagResourceChunk::Xsync { version: header.version, payload }
        }

        signature => {
            return Err(TagReadError::UnknownSubChunkSignature {
                context: "pageable resource",
                signature: *signature,
            });
        }
    };

    reader.leave(&chunk)?;
    Ok(resource)
}

/// Whether an element of a struct is nothing but its row: fixed-size values,
/// and inline structs and arrays of them. Such rows are what a skim may pass
/// over; a reference, string id, data field or block among the fields means
/// that somebody looks through them.
pub(in crate::tag_files) fn holds_only_plain_values(layout: &TagLayout, struct_index: usize) -> bool {
    let Some(definition) = layout.struct_layouts.get(struct_index) else { return false };
    layout.fields[definition.first_field_index as usize..]
        .iter()
        .take_while(|field| field.field_type != TagFieldType::Terminator)
        .all(|field| match field.field_type {
            TagFieldType::Struct => holds_only_plain_values(layout, field.definition as usize),
            TagFieldType::Array => layout
                .array_layouts
                .get(field.definition as usize)
                .is_some_and(|array| holds_only_plain_values(layout, array.struct_index as usize)),
            TagFieldType::Block
            | TagFieldType::TagReference
            | TagFieldType::StringId
            | TagFieldType::OldStringId
            | TagFieldType::Data
            | TagFieldType::ApiInterop
            | TagFieldType::PageableResource => false,
            _ => true,
        })
}

/// What a read works out once per struct definition and reuses for every
/// instance of it: how many sub-chunk entries an instance holds, and the
/// scaffolding a size-0 `tgst` stands for. One lives for the whole of a
/// [`TagBlockData::read`] from the root down, so a block of a million
/// elements walks its struct's fields once rather than a million times.
#[derive(Default)]
struct ReadCache {
    /// Per struct index: the number of chunk-writing fields, `u32::MAX`
    /// until worked out.
    entry_counts: Vec<u32>,
    /// Per struct index: [`TagStructData::new_default`], once built.
    empty_defaults: Vec<Option<TagStructData>>,
}

impl ReadCache {
    /// How many entries [`read_sub_chunks`] pushes for `struct_index` when
    /// the stream holds no orphan placeholders: one per field whose type
    /// writes a chunk of its own (or, for an array, one for the whole array).
    fn entry_count(&mut self, layout: &TagLayout, struct_index: usize) -> usize {
        if self.entry_counts.len() <= struct_index {
            self.entry_counts.resize(layout.struct_layouts.len().max(struct_index + 1), u32::MAX);
        }
        if self.entry_counts[struct_index] == u32::MAX {
            let first = layout.struct_layouts[struct_index].first_field_index as usize;
            let count = layout.fields[first..]
                .iter()
                .take_while(|field| field.field_type != TagFieldType::Terminator)
                .filter(|field| {
                    matches!(
                        field.field_type,
                        TagFieldType::Struct
                            | TagFieldType::Array
                            | TagFieldType::Block
                            | TagFieldType::TagReference
                            | TagFieldType::StringId
                            | TagFieldType::OldStringId
                            | TagFieldType::Data
                            | TagFieldType::ApiInterop
                            | TagFieldType::PageableResource
                    )
                })
                .count();
            self.entry_counts[struct_index] = count as u32;
        }
        self.entry_counts[struct_index] as usize
    }

    /// The scaffolding of a `struct_index` instance that has no sub-chunks
    /// on disk, as [`TagStructData::new_default`] builds it.
    fn empty_default(&mut self, layout: &TagLayout, struct_index: usize, endian: Endian) -> &TagStructData {
        if self.empty_defaults.len() <= struct_index {
            self.empty_defaults.resize(layout.struct_layouts.len().max(struct_index + 1), None);
        }
        self.empty_defaults[struct_index]
            .get_or_insert_with(|| TagStructData::new_default(layout, struct_index, endian))
    }
}

//================================================================================
// Writing
//================================================================================

/// Serialize a vec of sub-chunk entries in stored order. Mirrors
/// `read_sub_chunks`.
fn write_sub_chunks(
    entries: &[TagSubChunkEntry],
    layout: &TagLayout,
    writer: &mut Vec<u8>,
) -> std::io::Result<()> {
    for entry in entries {
        match &entry.content {
            TagSubChunkContent::EmptyPlaceholder => {
                write_tag_chunk_header(writer, TGST, 0, 0)?;
            }

            TagSubChunkContent::Struct(nested_struct_data) => {
                nested_struct_data.write(layout, writer)?;
            }

            TagSubChunkContent::Block(nested_block_data) => {
                nested_block_data.write(layout, writer)?;
            }

            // The element count and the flags word of a `tgbl`.
            TagSubChunkContent::EmptyBlock { flags, .. } => {
                let start = begin_tag_chunk(writer, TGBL, 0);
                writer.extend_from_slice(&0u32.to_le_bytes());
                writer.extend_from_slice(&flags.to_le_bytes());
                end_tag_chunk(writer, start);
            }

            TagSubChunkContent::Array(elements) => {
                // Array elements have no wrapping tgst; their sub-chunks
                // flow inline into the parent's tgst content.
                for element in elements {
                    write_sub_chunks(&element.sub_chunks, layout, writer)?;
                }
            }

            TagSubChunkContent::TagReference(content) => {
                write_tag_chunk_content(writer, u32::from_be_bytes(*b"tgrf"), 0, content)?;
            }

            TagSubChunkContent::StringId(content) | TagSubChunkContent::OldStringId(content) => {
                write_tag_chunk_content(writer, u32::from_be_bytes(*b"tgsi"), 0, content)?;
            }

            TagSubChunkContent::Data(content) => {
                write_tag_chunk_content(writer, u32::from_be_bytes(*b"tgda"), 0, content.as_slice())?;
            }

            TagSubChunkContent::ApiInterop(content) => {
                write_tag_chunk_content(writer, u32::from_be_bytes(*b"ti]["), 0, content)?;
            }

            TagSubChunkContent::Resource(resource) => match &**resource {
                TagResourceChunk::Null => {
                    write_tag_chunk_header(writer, u32::from_be_bytes(*b"tg\0c"), 0, 0)?;
                }

                TagResourceChunk::Exploded { exploded, struct_data, .. } => {
                    let start = begin_tag_chunk(writer, u32::from_be_bytes(*b"tgrc"), 0);
                    write_tag_chunk_content(writer, u32::from_be_bytes(*b"tgdt"), 0, exploded.as_slice())?;
                    struct_data.write(layout, writer)?;
                    end_tag_chunk(writer, start);
                }

                TagResourceChunk::Xsync { version, payload } => {
                    write_tag_chunk_content(writer, u32::from_be_bytes(*b"tgxc"), *version, payload.as_slice())?;
                }
            },
        }
    }
    Ok(())
}

/// A `tgbl` chunk: a variable-count array of struct elements.
///
/// `raw_data` is a single concatenated byte buffer of length
/// `elements.len() * element_size`; element `i`'s bytes live at
/// `raw_data[i * element_size..(i + 1) * element_size]`. Nested
/// struct/array fields within an element are offset regions inside
/// this same buffer; nested block fields start fresh buffers in their
/// own `TagBlockData`.
///
/// Two shapes, selected by `flags` bit 0:
/// - **Complex** (bit 0 clear): each element has a `tgst` sub-chunk
///   for its sub-chunk-bearing fields.
/// - **Simple** (bit 0 set, `is_simple_data_type=1` in BCS): element
///   bytes only, no per-element `tgst` and no sub-chunks.
#[derive(Debug, Clone)]
pub struct TagBlockData {
    /// Index into [`TagLayout::block_layouts`].
    pub block_index: u32,
    /// Block flags. Bit 0 toggles simple vs complex shape; other bits
    /// are preserved verbatim for roundtrip.
    pub flags: u32,
    /// Concatenated element bytes; a long run is still in the file's buffer
    /// until it is written to. Resized atomically by the block
    /// operations (`add_element`, `insert_element`, `duplicate_element`,
    /// `remove_element`, `clear`). Held in **source-wire order** — for an
    /// Xbox 360 / BE-loaded tag the integers/floats within these
    /// bytes are big-endian. Field readers in [`crate::tag_files::tag_fields`]
    /// dispatch on [`Self::endian`] when slicing.
    pub raw_data: TagPayload,
    /// Source byte order of [`Self::raw_data`]. Propagated from the
    /// file's when it is read; a new block takes its
    /// parent's.
    pub endian: Endian,
    /// Per-element struct trees. Each element's raw bytes live in
    /// `raw_data` at index `i * element_size`. A simple block read from
    /// disk shares one tree among all its elements; see
    /// [`TagBlockElements`].
    pub elements: TagBlockElements,
    /// What a classic tag file has besides. `None` while there is nothing of
    /// it to say: for every block read from an MCC file, and for a Halo CE
    /// block as it was read.
    pub classic: Option<Box<ClassicBlockData>>,
}

/// What a classic tag file's writer has to know about a block besides its
/// elements.
#[derive(Debug, Clone, Default)]
pub struct ClassicBlockData {
    /// Classic **Halo 2** only: the 16-byte block header (`4cc +
    /// version + count + size`) that precedes this block's elements on
    /// disk. `None` for Halo CE (whose blocks are headerless).
    /// Preserved verbatim for byte-exact write; the count is re-synced
    /// from `elements.len()` on encode. The root block carries one too.
    pub header: Option<Vec<u8>>,
    /// Classic **Halo 2** only: this block's structure was changed after
    /// load (add/insert/delete/clear/paste/reorder). H2 normally treats
    /// inline block-count words as runtime garbage, so unmodified blocks
    /// preserve them byte-exactly. Once edited, the inline presence/count
    /// must match the emitted trailing block data or the next read will
    /// skip/over-read bytes and misalign the tag stream.
    pub structural_dirty: bool,
    /// Classic **Halo 2** only, **root block only**: raw bytes that follow
    /// the entire structured body on disk (appended sample/cache data,
    /// e.g. multi-MB ambience-sound audio) which no layout field
    /// references. Both we and HABT read only the fixed structure; this
    /// blob is preserved verbatim so read→write stays byte-exact. `None`
    /// everywhere else.
    pub trailing: Option<TagPayload>,
}

/// The struct trees of a block's elements.
///
/// Most elements of a large tag carry nothing a tree could differ by: a
/// simple block (`flags` bit 0) has no `tgst` on disk at all, and its
/// elements' trees are only the scaffolding [`TagStructData::new_default`]
/// builds for their inline structs and arrays; a complex block of a struct
/// with no chunk-writing fields (a bsp's raw vertices) reads the same
/// scaffolding from every element's `tgst`. Such a block holds that
/// scaffolding once, as `Uniform`, rather than once per element — on a large
/// structure bsp that was most of the heap. Every element still reads as a
/// [`TagStructData`] of its own through [`Self::get`], [`Self::iter`] and
/// indexing, and a complex uniform block writes the shared tree once per
/// element, which is what writing each element's equal tree wrote.
///
/// `Uniform` keeps the invariant that every element's tree equals
/// `scaffold`: an element joins it only when [`TagStructData::same_scaffold`]
/// says it is the same tree, and anything else turns the block into `Tree`
/// first. Mutable access hands out the shared scaffold. That is sound because
/// a scaffold holds no payload — no leaf chunk, block, resource or
/// placeholder — so its layout gives an edit nothing to reach but the
/// element's bytes, which live in `raw_data`. The one edit that replaces a
/// tree inside it, pasting over an array element, keeps a scaffold tree as it
/// is (see [`TagStructData::keeps_tree_on_paste_of`]); a resource can only be
/// set on a field the layout declares, which a scaffold has none of.
#[derive(Debug, Clone)]
pub enum TagBlockElements {
    /// One tree per element.
    Tree(Vec<TagStructData>),
    /// `count` elements, every one of them `scaffold`.
    Uniform { count: usize, scaffold: Box<TagStructData> },
}

impl Default for TagBlockElements {
    fn default() -> Self {
        Self::Tree(Vec::new())
    }
}

impl From<Vec<TagStructData>> for TagBlockElements {
    fn from(elements: Vec<TagStructData>) -> Self {
        Self::Tree(elements)
    }
}

impl std::ops::Index<usize> for TagBlockElements {
    type Output = TagStructData;

    fn index(&self, index: usize) -> &TagStructData {
        match self {
            Self::Tree(elements) => &elements[index],
            Self::Uniform { count, scaffold } => {
                assert!(index < *count, "element {index} of a block of {count}");
                scaffold
            }
        }
    }
}

impl std::ops::IndexMut<usize> for TagBlockElements {
    fn index_mut(&mut self, index: usize) -> &mut TagStructData {
        match self {
            Self::Tree(elements) => &mut elements[index],
            Self::Uniform { count, scaffold } => {
                assert!(index < *count, "element {index} of a block of {count}");
                scaffold
            }
        }
    }
}

impl<'a> IntoIterator for &'a TagBlockElements {
    type Item = &'a TagStructData;
    type IntoIter = TagBlockElementsIter<'a>;

    fn into_iter(self) -> TagBlockElementsIter<'a> {
        self.iter()
    }
}

/// Every element's tree of a [`TagBlockElements`], in order.
#[derive(Clone)]
pub struct TagBlockElementsIter<'a> {
    elements: &'a TagBlockElements,
    indices: std::ops::Range<usize>,
}

impl<'a> Iterator for TagBlockElementsIter<'a> {
    type Item = &'a TagStructData;

    fn next(&mut self) -> Option<&'a TagStructData> {
        self.indices.next().map(|index| &self.elements[index])
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.indices.size_hint()
    }
}

impl DoubleEndedIterator for TagBlockElementsIter<'_> {
    fn next_back(&mut self) -> Option<Self::Item> {
        self.indices.next_back().map(|index| &self.elements[index])
    }
}

impl ExactSizeIterator for TagBlockElementsIter<'_> {}

impl TagBlockElements {
    /// `count` elements whose trees are all `scaffold`: shared when the
    /// scaffold holds no payload, one copy each otherwise.
    pub fn repeat(scaffold: TagStructData, count: usize) -> Self {
        if scaffold.is_scaffold_only() {
            Self::Uniform { count, scaffold: Box::new(scaffold) }
        } else {
            Self::Tree(vec![scaffold; count])
        }
    }

    /// How many elements the block has.
    pub fn len(&self) -> usize {
        match self {
            Self::Tree(elements) => elements.len(),
            Self::Uniform { count, .. } => *count,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn get(&self, index: usize) -> Option<&TagStructData> {
        (index < self.len()).then(|| &self[index])
    }

    pub fn get_mut(&mut self, index: usize) -> Option<&mut TagStructData> {
        (index < self.len()).then(|| &mut self[index])
    }

    pub fn first(&self) -> Option<&TagStructData> {
        self.get(0)
    }

    pub fn first_mut(&mut self) -> Option<&mut TagStructData> {
        self.get_mut(0)
    }

    pub fn last_mut(&mut self) -> Option<&mut TagStructData> {
        let last = self.len().checked_sub(1)?;
        self.get_mut(last)
    }

    /// Every element's tree, in order (a uniform block's shared one, once per
    /// element).
    pub fn iter(&self) -> TagBlockElementsIter<'_> {
        TagBlockElementsIter { elements: self, indices: 0..self.len() }
    }

    /// The trees as stored, to change: one per element, or the one a uniform
    /// block's elements share. For walks that visit every distinct tree once.
    pub fn stored_mut(&mut self) -> &mut [TagStructData] {
        match self {
            Self::Tree(elements) => elements,
            Self::Uniform { scaffold, .. } => std::slice::from_mut(&mut **scaffold),
        }
    }

    /// The same elements with every stored tree mapped through `map`; a
    /// uniform block stays uniform.
    pub fn try_map<E>(
        &self,
        mut map: impl FnMut(&TagStructData) -> Result<TagStructData, E>,
    ) -> Result<Self, E> {
        Ok(match self {
            Self::Tree(elements) => Self::Tree(elements.iter().map(map).collect::<Result<_, _>>()?),
            Self::Uniform { count, scaffold } => Self::Uniform { count: *count, scaffold: Box::new(map(scaffold)?) },
        })
    }

    /// One tree per element from here on.
    fn tree(&mut self) -> &mut Vec<TagStructData> {
        if let Self::Uniform { count, scaffold } = self {
            *self = Self::Tree(vec![(**scaffold).clone(); *count]);
        }
        match self {
            Self::Tree(elements) => elements,
            Self::Uniform { .. } => unreachable!("made a tree above"),
        }
    }

    /// Insert `element` at `index`, shifting later elements right.
    pub fn insert(&mut self, index: usize, element: TagStructData) {
        match self {
            Self::Uniform { count, scaffold } if index <= *count && scaffold.same_scaffold(&element) => *count += 1,
            _ => self.tree().insert(index, element),
        }
    }

    pub fn push(&mut self, element: TagStructData) {
        self.insert(self.len(), element);
    }

    /// Remove the element at `index`. Panics if out of range.
    pub fn remove(&mut self, index: usize) {
        match self {
            Self::Tree(elements) => {
                elements.remove(index);
            }
            Self::Uniform { count, .. } => {
                assert!(index < *count, "removing element {index} of a block of {count}");
                *count -= 1;
            }
        }
    }

    /// Swap elements `i` and `j`. Panics if either is out of range.
    pub fn swap(&mut self, i: usize, j: usize) {
        match self {
            Self::Tree(elements) => elements.swap(i, j),
            Self::Uniform { count, .. } => assert!(i < *count && j < *count, "swapping {i} and {j} of {count}"),
        }
    }

    /// Move the element at `from` to `to` (remove-then-insert order).
    /// Panics if either is out of range.
    pub fn move_element(&mut self, from: usize, to: usize) {
        match self {
            Self::Tree(elements) => {
                let element = elements.remove(from);
                elements.insert(to, element);
            }
            Self::Uniform { count, .. } => assert!(from < *count && to < *count, "moving {from} to {to} of {count}"),
        }
    }

    pub fn clear(&mut self) {
        match self {
            Self::Tree(elements) => elements.clear(),
            Self::Uniform { count, .. } => *count = 0,
        }
    }
}

impl TagBlockData {
    /// Parse a `tgbl` chunk. Complex vs simple shape is decided by
    /// `flags` bit 0.
    ///
    /// The layout must have passed [`TagLayout::read`]'s validation. `depth`
    /// counts the blocks enclosing this one; past [`MAX_BLOCK_NESTING`] the
    /// read fails rather than recursing on.
    pub(in crate::tag_files) fn read(
        layout: &TagLayout,
        definition: &TagBlockLayout,
        reader: &mut TreeReader<'_>,
        depth: u32,
    ) -> Result<Self, TagReadError> {
        if depth > MAX_BLOCK_NESTING {
            return Err(TagReadError::NestingTooDeep { limit: MAX_BLOCK_NESTING });
        }
        let header = reader.expect_chunk(TGBL, 0, "tgbl")?;
        let chunk = reader.enter(header.size, "tgbl")?;

        let count = reader.u32()?;
        let flags = reader.u32()?;

        let struct_layout = &layout.struct_layouts[definition.struct_index as usize];

        // A validated struct size fits a u32, so this cannot overflow.
        let raw_size = struct_layout.size as u64 * u64::from(count);
        let may_pass = reader.skip
            && reader.skip_rows
            && raw_size > TagSkim::PAYLOAD as u64
            && holds_only_plain_values(layout, struct_layout.index as usize);
        let raw_data = reader.payload(raw_size, may_pass, "tgbl")?;

        let elements = if (flags & 1) == 0 {
            // Each element is at least a 12-byte tgst header.
            let headers = u64::from(count) * 12;
            check_available(reader.remaining(), headers, "tgbl")?;
            if !raw_data.is_read() && reader.remaining() as u64 == headers {
                // Rows that a skim passed over, and no more than a header for
                // each of them: none has content, so the headers go the same
                // way.
                reader.at = reader.end;
                let scaffold = reader.cache.empty_default(layout, struct_layout.index as usize, reader.endian);
                TagBlockElements::repeat(scaffold.clone(), count as usize)
            } else {
                Self::read_elements(layout, struct_layout, count as usize, reader, depth)?
            }
        } else if count > 0 {
            // Simple block: raw bytes only, no per-element tgst on disk.
            // Even so, container fields (Array, Struct, ...) still need
            // in-memory sub_chunk entries for the API to navigate them
            // — those entries don't consume any disk bytes since their
            // payload is fully fixed-size and lives inline in raw_data.
            // Going through new_default builds that scaffolding. Every element
            // gets the same one, so walk the fields once and share it (see
            // `TagBlockElements`).
            let scaffold =
                reader.cache.empty_default(layout, struct_layout.index as usize, reader.endian).clone();
            // These elements are built, not read, so their bytes do not
            // bound them: a zero-size struct costs nothing on disk. Hold
            // each struct instance to at least one byte of the element
            // data or of what is left of the chunk around the block.
            let instances = u64::from(count) * scaffold.instance_count();
            let budget = raw_size + chunk.outer_end.saturating_sub(reader.at) as u64;
            if instances > budget {
                return Err(TagReadError::SizeExceedsInput { chunk: "tgbl", size: instances, available: budget });
            }
            TagBlockElements::repeat(scaffold, count as usize)
        } else {
            TagBlockElements::default()
        };

        reader.leave(&chunk)?;

        Ok(Self {
            block_index: definition.index,
            flags,
            raw_data,
            endian: reader.endian,
            elements,
            classic: None,
        })
    }

    /// Read the `tgst` of each of a complex block's `count` elements.
    ///
    /// Elements that carry nothing but scaffolding, all the same, share one
    /// tree (see [`TagBlockElements`]): the block stays uniform for as long as
    /// each tree read is the same as the first, and becomes one tree per
    /// element at the first that is not.
    fn read_elements(
        layout: &TagLayout,
        struct_layout: &TagStructLayout,
        count: usize,
        reader: &mut TreeReader<'_>,
        depth: u32,
    ) -> Result<TagBlockElements, TagReadError> {
        let mut shared: Option<(TagStructData, usize)> = None;
        // Whether the shared tree is what a size-0 tgst stands for, so an
        // element whose tgst is empty joins it without building one.
        let mut shared_is_empty_default = false;
        let mut trees = Vec::new();
        for _ in 0..count {
            if shared_is_empty_default && reader.skip_empty_tgst()? {
                if let Some((_, same)) = &mut shared {
                    *same += 1;
                }
                continue;
            }
            let tree = TagStructData::read(layout, struct_layout, reader, depth)?;
            match shared.take() {
                Some((first, same)) if first.same_scaffold(&tree) => shared = Some((first, same + 1)),
                Some((first, same)) => {
                    shared_is_empty_default = false;
                    trees.reserve_exact(count);
                    trees.extend(std::iter::repeat_n(first, same));
                    trees.push(tree);
                }
                None if trees.is_empty() && tree.is_scaffold_only() => {
                    let empty = reader.cache.empty_default(layout, struct_layout.index as usize, reader.endian);
                    shared_is_empty_default = tree.same_scaffold(empty);
                    shared = Some((tree, 1));
                }
                None => {
                    if trees.is_empty() {
                        trees.reserve_exact(count);
                    }
                    trees.push(tree);
                }
            }
        }
        Ok(match shared {
            Some((scaffold, count)) => TagBlockElements::Uniform { count, scaffold: Box::new(scaffold) },
            None => TagBlockElements::Tree(trees),
        })
    }

    /// Write this block as a `tgbl` chunk.
    pub fn write(&self, layout: &TagLayout, out: &mut Vec<u8>) -> std::io::Result<()> {
        let start = begin_tag_chunk(out, TGBL, 0);
        let element_count = self.elements.len() as u32;
        out.extend_from_slice(&element_count.to_le_bytes());
        out.extend_from_slice(&self.flags.to_le_bytes());
        out.extend_from_slice(self.raw_data.as_slice());

        if (self.flags & 1) == 0 {
            for element in self.elements.iter() {
                element.write(layout, out)?;
            }
        }

        end_tag_chunk(out, start);
        Ok(())
    }

    /// Size of one element's byte region.
    pub fn element_size(&self, layout: &TagLayout) -> usize {
        // For a populated block the on-disk element size is authoritative
        // as `raw_data / count` — this is what the (classic) encoder uses
        // and is essential for VERSIONED classic blocks, whose elements
        // are a FieldSet variant that may be smaller/larger than the
        // block's base/latest struct (e.g. H2 bitmap_data v1 = 116 bytes
        // vs the latest 140). Empty blocks (and fresh MCC allocations)
        // fall back to the base struct size; for non-versioned blocks both
        // agree, so this is a no-op there.
        if !self.elements.is_empty() && !self.raw_data.is_empty() {
            return self.raw_data.len() / self.elements.len();
        }
        let struct_index = layout.block_layouts[self.block_index as usize].struct_index as usize;
        layout.struct_layouts[struct_index].size
    }

    /// The struct index a newly added element should use: the variant the
    /// existing elements already use (so versioned classic blocks stay on
    /// their on-disk FieldSet), falling back to the block's base struct for
    /// an empty block.
    fn element_struct_index(&self, layout: &TagLayout) -> usize {
        self.elements
            .first()
            .map(|element| element.struct_index as usize)
            .unwrap_or_else(|| layout.block_layouts[self.block_index as usize].struct_index as usize)
    }

    /// Mark this block as structurally edited (element count/order changed)
    /// so the H2 classic encoder rewrites the inline count word and block
    /// header to match the emitted body instead of preserving the original
    /// (possibly runtime-garbage) bytes verbatim.
    pub fn mark_classic_structural_dirty(&mut self) {
        self.classic.get_or_insert_with(Box::default).structural_dirty = true;
    }

    /// Append a fresh zero-initialized element. Grows `raw_data` by
    /// one element_size and pushes a default `TagStructData`. Returns a
    /// mutable reference to the new element.
    pub fn add_element(&mut self, layout: &TagLayout) -> &mut TagStructData {
        let struct_index = self.element_struct_index(layout);
        let element_size = self.element_size(layout);
        self.mark_classic_structural_dirty();
        let rows = self.raw_data.to_mut();
        rows.resize(rows.len() + element_size, 0);
        self.elements.push(TagStructData::new_default(layout, struct_index, self.endian));
        self.elements.last_mut().unwrap()
    }

    /// Insert a fresh zero-initialized element at `index` (shifting
    /// later elements right).
    pub fn insert_element(&mut self, layout: &TagLayout, index: usize) -> &mut TagStructData {
        let struct_index = self.element_struct_index(layout);
        let element_size = self.element_size(layout);
        self.mark_classic_structural_dirty();
        let insert_offset = index * element_size;
        self.raw_data.to_mut().splice(
            insert_offset..insert_offset,
            std::iter::repeat_n(0, element_size),
        );
        self.elements.insert(index, TagStructData::new_default(layout, struct_index, self.endian));
        &mut self.elements[index]
    }

    /// Deep-copy the element at `index` and insert the copy directly
    /// after it. Returns a mutable reference to the new element.
    pub fn duplicate_element(&mut self, layout: &TagLayout, index: usize) -> &mut TagStructData {
        let element_size = self.element_size(layout);
        self.mark_classic_structural_dirty();
        let src_offset = index * element_size;
        let rows = self.raw_data.to_mut();
        let copy_bytes = rows[src_offset..src_offset + element_size].to_vec();
        let insert_offset = (index + 1) * element_size;
        rows.splice(insert_offset..insert_offset, copy_bytes);
        let cloned = self.elements[index].clone();
        self.elements.insert(index + 1, cloned);
        &mut self.elements[index + 1]
    }

    /// Remove the element at `index`. Panics if out of range.
    pub fn remove_element(&mut self, layout: &TagLayout, index: usize) {
        let element_size = self.element_size(layout);
        self.mark_classic_structural_dirty();
        let start = index * element_size;
        self.raw_data.to_mut().drain(start..start + element_size);
        self.elements.remove(index);
    }

    /// Swap elements at `i` and `j`. Panics if either is out of range.
    pub fn swap_elements(&mut self, layout: &TagLayout, i: usize, j: usize) {
        if i == j {
            return;
        }
        self.mark_classic_structural_dirty();
        let size = self.element_size(layout);
        self.elements.swap(i, j);

        swap_element_bytes(self.raw_data.to_mut(), i, j, size);
    }

    /// Move the element at `from` to `to` (Vec::remove + Vec::insert
    /// semantics — `to` is the target index in the final ordering).
    /// Panics if either is out of range.
    pub fn move_element(&mut self, layout: &TagLayout, from: usize, to: usize) {
        if from == to {
            return;
        }
        self.mark_classic_structural_dirty();
        let size = self.element_size(layout);
        move_element_bytes(self.raw_data.to_mut(), from, to, size);

        self.elements.move_element(from, to);
    }

    /// Remove all elements.
    pub fn clear(&mut self) {
        self.mark_classic_structural_dirty();
        self.raw_data = TagPayload::default();
        self.elements.clear();
    }

    /// Block with exactly one zero-filled default element. Used as
    /// the root block of a freshly created tag file so it has a
    /// single, loadable element out of the box. Nested sub-chunks
    /// (including any child blocks, which stay empty) are populated
    /// by [`TagStructData::new_default`].
    pub fn new_root_default(layout: &TagLayout, block_index: u32, endian: Endian) -> Self {
        let block_layout = &layout.block_layouts[block_index as usize];
        let struct_layout = &layout.struct_layouts[block_layout.struct_index as usize];
        let element_size = struct_layout.size;

        Self {
            block_index,
            flags: 0,
            raw_data: TagPayload::Own(vec![0u8; element_size]),
            endian,
            elements: vec![TagStructData::new_default(
                layout,
                block_layout.struct_index as usize,
                endian,
            )]
            .into(),
            classic: None,
        }
    }
}

/// Swap the `size`-byte elements `i` and `j` of `bytes` in place, with no
/// temporary buffer. Panics if either element runs past `bytes`.
pub fn swap_element_bytes(bytes: &mut [u8], i: usize, j: usize, size: usize) {
    if i == j {
        return;
    }
    let (lo, hi) = if i < j { (i, j) } else { (j, i) };
    let (head, tail) = bytes.split_at_mut(hi * size);
    head[lo * size..(lo + 1) * size].swap_with_slice(&mut tail[..size]);
}

/// Move the `size`-byte element at `from` to `to` (remove-then-insert
/// order: `to` is its index afterwards), shifting the ones between by a
/// rotation rather than a drain and a splice. Panics if either element runs
/// past `bytes`.
pub fn move_element_bytes(bytes: &mut [u8], from: usize, to: usize, size: usize) {
    if from < to {
        bytes[from * size..(to + 1) * size].rotate_left(size);
    } else if to < from {
        bytes[to * size..(from + 1) * size].rotate_right(size);
    }
}

#[cfg(test)]
mod element_byte_tests {
    use super::{move_element_bytes, swap_element_bytes};

    /// Four 2-byte elements, each byte naming its element.
    fn elements() -> Vec<u8> {
        vec![0, 0, 1, 1, 2, 2, 3, 3]
    }

    #[test]
    fn swapping_two_elements_exchanges_exactly_their_bytes() {
        let mut bytes = elements();
        swap_element_bytes(&mut bytes, 3, 1, 2);
        assert_eq!(bytes, [0, 0, 3, 3, 2, 2, 1, 1]);
        swap_element_bytes(&mut bytes, 2, 2, 2);
        assert_eq!(bytes, [0, 0, 3, 3, 2, 2, 1, 1]);
    }

    #[test]
    fn moving_an_element_matches_remove_then_insert_both_ways() {
        let mut forward = elements();
        move_element_bytes(&mut forward, 0, 2, 2);
        assert_eq!(forward, [1, 1, 2, 2, 0, 0, 3, 3]);
        let mut back = elements();
        move_element_bytes(&mut back, 3, 1, 2);
        assert_eq!(back, [0, 0, 3, 3, 1, 1, 2, 2]);
    }
}

/// A freshly created `mapping_function` has to arrive as a real function, not as
/// zero bytes. This is the reported defect: adding an element to a block that
/// contains one left `data [0 bytes]`, which no shipped tag has and which the
/// editor cannot draw a function UI for.
#[cfg(test)]
mod new_function_default_tests {
    use crate::{TagFieldType, TagFile, TagStruct};

    fn definition(game: &str, group: &str) -> std::path::PathBuf {
        crate::test_kits::definitions_root().join(format!("{game}/{group}.json"))
    }

    /// Add one element to the hologram block of a fresh `equipment` tag — the
    /// exact case from the report — and return the tag.
    fn equipment_with_a_hologram() -> TagFile {
        let mut tag = TagFile::new(definition("haloreach_mcc", "equipment")).expect("Reach schema");
        let mut root = tag.root_mut();
        let mut field = root
            .field_path_mut("hologram")
            .expect("hologram field resolves");
        let mut hologram = field.as_block_mut().expect("hologram is a block");
        hologram.add_element();
        tag
    }

    /// Every `data` field living inside a struct whose owning field is named like
    /// a function — the same shape the editor keys its function row off.
    fn function_data(s: TagStruct<'_>, owner: &str, trail: &str, out: &mut Vec<(String, Vec<u8>)>) {
        for field in s.fields_all() {
            let here = if trail.is_empty() {
                field.name().to_owned()
            } else {
                format!("{trail}/{}", field.name())
            };
            if field.field_type() == TagFieldType::Data
                && owner.to_ascii_lowercase().contains("function")
                && let Some(data) = field.as_data()
            {
                out.push((here.clone(), data.to_vec()));
            }
            if let Some(nested) = field.as_struct() {
                function_data(nested, field.name(), &here, out);
            } else if let Some(block) = field.as_block() {
                for (i, element) in block.iter().enumerate() {
                    function_data(element, field.name(), &format!("{here}[{i}]"), out);
                }
            } else if let Some(array) = field.as_array() {
                for (i, element) in array.iter().enumerate() {
                    function_data(element, field.name(), &format!("{here}[{i}]"), out);
                }
            }
        }
    }

    #[test]
    fn a_new_block_element_carries_a_real_function() {
        let tag = equipment_with_a_hologram();
        let mut found = Vec::new();
        function_data(tag.root(), "", "", &mut found);
        let holo: Vec<_> = found
            .iter()
            .filter(|(path, _)| path.contains("hologram"))
            .collect();
        assert!(
            !holo.is_empty(),
            "the added hologram element should expose a function; found {:?}",
            found.iter().map(|(p, _)| p).collect::<Vec<_>>()
        );
        for (path, bytes) in &holo {
            assert_eq!(bytes.len(), 32, "{path}: expected a 32-byte function");
            assert_eq!(bytes[0], 0, "{path}: function type should be Identity");
            assert_eq!(bytes[1], 0x24, "{path}: flags should be CLAMPED | GPU");
            assert_eq!(
                f32::from_le_bytes(bytes[8..12].try_into().unwrap()),
                1.0,
                "{path}: clamp_range_max should be 1.0"
            );
        }
    }

    /// And it has to be a function the parser accepts and evaluates — the byte
    /// assertions above would pass on a blob the editor still could not draw.
    #[test]
    fn the_seeded_function_parses_and_evaluates_as_identity() {
        let tag = equipment_with_a_hologram();
        let mut found = Vec::new();
        function_data(tag.root(), "", "", &mut found);
        let (path, bytes) = found
            .iter()
            .find(|(p, _)| p.contains("hologram"))
            .expect("a hologram function");
        let function = crate::TagFunction::parse(bytes)
            .unwrap_or_else(|e| panic!("{path} should parse as a function: {e:?}"));
        for input in [0.0f32, 0.25, 0.5, 1.0] {
            let got = function.evaluate(input, 0.0);
            assert!(
                (got - input).abs() < 1e-6,
                "{path}: identity should map {input} to itself, got {got}"
            );
        }
    }

    /// Halo 2 and classic Halo CE model a function as a typed struct, not as a
    /// `data` blob, so there is nothing to seed and seeding anything would be
    /// wrong. Pinned because the seeding keys on a definition name: a name that
    /// started matching here would corrupt those two games silently.
    #[test]
    fn the_classic_games_have_no_function_blob_to_seed() {
        // The property itself, over every group: what a new `data` field is
        // seeded with. A scan of one layout's fields could only ever find
        // that it had none.
        for game in ["halo2_mcc", "haloce_mcc"] {
            let folder = crate::test_kits::definitions_root().join(game);
            let mut data_fields = 0usize;
            for entry in std::fs::read_dir(&folder).unwrap_or_else(|e| panic!("{game}: {e}")) {
                let path = entry.expect("a directory entry").path();
                let is_group = path.extension().is_some_and(|ext| ext == "json")
                    && path.file_name().is_some_and(|name| name != "_meta.json");
                if !is_group {
                    continue;
                }
                let Ok(layout) = crate::tag_files::tag_group_layout::TagLayout::from_json(&path) else { continue };
                for field in layout.fields.iter().filter(|field| field.field_type == TagFieldType::Data) {
                    data_fields += 1;
                    assert!(
                        super::TagStructData::default_data_bytes(&layout, field, crate::io::Endian::Le).is_empty(),
                        "{}: a {game} data field is seeded",
                        path.display()
                    );
                }
            }
            assert!(data_fields > 0 || game == "haloce_mcc", "{game} has data fields to check");
        }
    }
}

/// A freshly added block element must initialize its block-index fields to
/// `NONE` (-1), not the raw zero-fill's `0`. This is the reported `physics_model`
/// load crash (issue #66): a `0` in `materials[].phantom type` /
/// `pills[].base/phantom` points at element 0 of an *empty* block, and the
/// engine's load-time postprocess indexes it and trips `valid_index`.
#[cfg(test)]
mod new_element_block_index_default_tests {
    use crate::{TagFieldData, TagFile};

    fn definition(game: &str, group: &str) -> std::path::PathBuf {
        crate::test_kits::definitions_root().join(format!("{game}/{group}.json"))
    }

    /// Read a `/`-path block-index field as its raw integer, or `None` if the
    /// field isn't a block index / doesn't resolve.
    fn block_index_at(tag: &TagFile, path: &str) -> Option<i128> {
        match tag.root().field_path(path)?.value()? {
            TagFieldData::CharBlockIndex(v) | TagFieldData::CustomCharBlockIndex(v) => Some(v as i128),
            TagFieldData::ShortBlockIndex(v) | TagFieldData::CustomShortBlockIndex(v) => Some(v as i128),
            TagFieldData::LongBlockIndex(v) | TagFieldData::CustomLongBlockIndex(v) => Some(v as i128),
            _ => None,
        }
    }

    #[test]
    fn new_element_block_indices_default_to_none() {
        let mut tag = TagFile::new(definition("haloreach_mcc", "physics_model"))
            .expect("haloreach physics_model schema");

        // Add one element to each block, through the same public API the
        // importers use.
        for block in ["materials", "pills"] {
            let mut root = tag.root_mut();
            let mut field = root.field_path_mut(block).expect("block field resolves");
            field.as_block_mut().expect("is a block").add_element();
        }

        // Top-level block index (`short_block_index` -> empty `phantom types`).
        assert_eq!(
            block_index_at(&tag, "materials[0]/phantom type"),
            Some(-1),
            "materials[0]/phantom type should default to NONE, not 0",
        );
        // Block index inside an inline sub-struct (`char_block_index` ->
        // empty `phantoms`) — exercises the recursion into `Struct` fields.
        assert_eq!(
            block_index_at(&tag, "pills[0]/base/phantom"),
            Some(-1),
            "pills[0]/base/phantom (inside inline `base` struct) should default to NONE, not 0",
        );
    }

    /// The raw 16 bytes of every tag reference directly in `element`.
    fn references(layout: &crate::TagLayout, element: crate::TagStruct<'_>) -> Vec<(String, [u8; 16])> {
        let structure = layout
            .struct_layouts
            .iter()
            .find(|s| layout.get_string(s.name_offset) == Some(element.name()))
            .unwrap();
        let mut out = Vec::new();
        let mut index = structure.first_field_index as usize;
        while layout.fields[index].field_type != crate::TagFieldType::Terminator {
            let field = &layout.fields[index];
            if field.field_type == crate::TagFieldType::TagReference {
                let at = field.offset as usize;
                out.push((
                    layout.get_string(field.name_offset).unwrap_or_default().to_owned(),
                    element.raw()[at..at + 16].try_into().unwrap(),
                ));
            }
            index += 1;
        }
        out
    }

    /// An empty reference is group `NONE` and index `NONE`, as Guerilla
    /// writes it, in a new tag's root element and in an added element alike.
    /// The zero-fill put group 0 there — loadable, since the reader takes the
    /// group from the `tgrf` sub-chunk, but not the tag Guerilla makes.
    #[test]
    fn new_tag_references_are_the_engines_empty_reference() {
        const EMPTY: [u8; 16] = [0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF];
        let path = definition("halo3_mcc", "model");
        let layout = crate::TagLayout::from_json(&path).unwrap();
        let mut tag = TagFile::new(&path).unwrap();
        {
            let mut root = tag.root_mut();
            let mut parameters = root.field_path_mut("scenario load parameters").unwrap();
            parameters.as_block_mut().unwrap().add_element();
        }
        let bytes = tag.write_to_bytes().unwrap();
        for tag in [tag, TagFile::read_from_bytes(&bytes).unwrap()] {
            let root = references(&layout, tag.root());
            assert_eq!(root.len(), 9, "{root:?}");
            let parameters = tag.root().field_path("scenario load parameters").unwrap();
            let added = references(&layout, parameters.as_block().unwrap().element(0).unwrap());
            assert_eq!(added.len(), 1, "{added:?}");
            for (name, raw) in root.iter().chain(&added) {
                assert_eq!(*raw, EMPTY, "{name}");
            }
        }
    }
}

/// An orphan empty `tgst` — the chunk of a zero-byte struct the persisted
/// layout records as a `custom` — must be absorbed ahead of whatever chunk
/// follows it and re-emitted in place. The shipped tags only ever put one ahead
/// of a struct or at the end of a struct, so these are synthetic: real structs
/// whose first chunk-writing field is each of the other kinds, with an empty
/// `tgst` spliced in front of that field's chunk.
#[cfg(test)]
mod orphan_empty_tgst_tests {
    use super::{read_sub_chunks, write_sub_chunks, TagStructData, TagSubChunkContent, TreeReader};
    use crate::io::slice::Cursor;
    use crate::io::{write_tag_chunk_header, Endian};
    use crate::tag_files::tag_fields::TagFieldType;
    use crate::tag_files::tag_group_layout::TagLayout;
    use crate::tag_files::tag_payload::TagBytes;

    /// The first field of `struct_index` that writes a chunk of its own, if it
    /// is not an array (arrays write none, their elements' fields do).
    fn first_chunk_field(layout: &TagLayout, struct_index: usize) -> Option<TagFieldType> {
        let mut field_index = layout.struct_layouts[struct_index].first_field_index as usize;
        loop {
            let field = &layout.fields[field_index];
            match field.field_type {
                TagFieldType::Terminator | TagFieldType::Array => return None,
                _ if layout.field_types[field.type_index as usize].needs_sub_chunk != 0 => {
                    return Some(field.field_type);
                }
                _ => field_index += 1,
            }
        }
    }

    #[test]
    fn an_orphan_empty_tgst_is_absorbed_ahead_of_any_chunk() {
        let wanted = [
            TagFieldType::Block,
            TagFieldType::TagReference,
            TagFieldType::StringId,
            TagFieldType::Data,
            TagFieldType::PageableResource,
        ];
        let mut covered = Vec::new();

        for group in ["scenario", "render_model", "bitmap", "sound", "model_animation_graph"] {
            let layout = TagLayout::from_json(crate::test_kits::definitions_root().join(format!("halo3_mcc/{group}.json")))
                .unwrap_or_else(|e| panic!("{group}: {e}"));
            for struct_index in 0..layout.struct_layouts.len() {
                let Some(kind) = first_chunk_field(&layout, struct_index) else { continue };
                if !wanted.contains(&kind) || covered.contains(&kind) {
                    continue;
                }

                let data = TagStructData::new_default(&layout, struct_index, Endian::Le);
                let mut clean = Vec::new();
                write_sub_chunks(&data.sub_chunks, &layout, &mut clean).unwrap();

                let mut spliced = Vec::new();
                write_tag_chunk_header(&mut spliced, u32::from_be_bytes(*b"tgst"), 0, 0).unwrap();
                spliced.extend_from_slice(&clean);

                let file = TagBytes::of(spliced.clone());
                let mut reader = TreeReader::in_memory(&Cursor::new(&file, 0, Endian::Le), &file, false)
                    .expect("the cursor is over the file");
                let read = read_sub_chunks(&layout, &layout.struct_layouts[struct_index], &mut reader, 0)
                    .unwrap_or_else(|e| panic!("{group} struct {struct_index} ({kind:?} first): {e}"));
                assert!(
                    matches!(read[0].content, TagSubChunkContent::EmptyPlaceholder) && read[0].field_index.is_none(),
                    "{group} struct {struct_index}: orphan not recorded as a placeholder ahead of the {kind:?}"
                );
                assert_eq!(read.len(), data.sub_chunks.len() + 1);

                let mut rewritten = Vec::new();
                write_sub_chunks(&read, &layout, &mut rewritten).unwrap();
                assert_eq!(rewritten, spliced, "{group} struct {struct_index}: not byte-exact");

                covered.push(kind);
            }
        }
        assert_eq!(covered.len(), wanted.len(), "kinds covered: {covered:?}");
    }
}

#[cfg(test)]
mod field_name_match_tests {
    use super::field_name_matches;

    /// The byte-level shortcut agrees with the full clean-and-compare for
    /// every field name any schema declares, queried by every clean name in
    /// the same layout, plus hand-made edge cases.
    #[test]
    fn the_byte_shortcut_agrees_with_cleaning() {
        use super::{clean_field_name_matches, stored_name_bytes_match};
        let check = |strings: &[u8], offset: usize, query: &str| {
            if let Some(fast) = stored_name_bytes_match(strings, offset, query.as_bytes()) {
                let stored = &strings[offset..];
                let stored = &stored[..stored.iter().position(|&b| b == 0).unwrap_or(stored.len())];
                let slow = clean_field_name_matches(std::str::from_utf8(stored).ok(), query);
                assert_eq!(fast, slow, "{:?} vs {query:?}", String::from_utf8_lossy(stored));
            }
        };
        let mut checked = 0usize;
        // The definitions are an in-repo submodule, so a folder that will not
        // open is a broken checkout, not a reason to check only the edge cases.
        let root = crate::test_kits::definitions_root();
        if let Ok(games) = std::fs::read_dir(&root) {
            for game in games.flatten().filter(|g| g.path().is_dir()) {
                let Ok(files) = std::fs::read_dir(game.path()) else { continue };
                for file in files.flatten().map(|f| f.path()).filter(|p| {
                    p.extension().is_some_and(|e| e == "json")
                        && !p.file_name().unwrap().to_string_lossy().starts_with('_')
                }) {
                    let Ok(layout) = crate::tag_files::tag_group_layout::TagLayout::from_json(&file) else { continue };
                    for structure in &layout.struct_layouts {
                        let mut names = Vec::new();
                        let mut i = structure.first_field_index as usize;
                        while layout.fields[i].field_type != crate::tag_files::tag_fields::TagFieldType::Terminator {
                            names.push(layout.fields[i].name_offset as usize);
                            i += 1;
                        }
                        let queries: Vec<String> = names
                            .iter()
                            .filter_map(|&o| layout.get_string(o as u32))
                            .map(|n| crate::tag_files::tag_field_names::clean_field_name(n).into_owned())
                            .collect();
                        for &offset in &names {
                            for query in &queries {
                                check(&layout.string_data, offset, query);
                                checked += 1;
                            }
                        }
                    }
                }
            }
        }
        let edge: &[(&[u8], &str)] = &[
            (b"flags\0", "flags"), (b"flags \0", "flags"), (b"flags\x0b\0", "flags"),
            (b"flags #help\0", "flags"), (b"flags  x\0", "flags"), (b"flags*\0", "flags"),
            (b"a/b\0", "a\\b"), (b"flags:\xff\0", "flags"), (b"flags\xc2\xa0\0", "flags"),
            (b"#help\0", ""), (b"\0", ""), (b"abc\0", ""), (b"flagsx\0", "flags"),
        ];
        for (bytes, query) in edge {
            check(bytes, 0, query);
        }
        assert!(checked > 0, "no stored names compared under {}", root.display());
        eprintln!("{checked} (name, query) pairs checked");
    }

    #[test]
    fn matches_are_markup_insensitive_on_both_sides() {
        // The reported bug: a range-hint stored name matches its clean query.
        assert!(field_name_matches(Some("ambient color:[0,255]"), "ambient color"));
        assert!(field_name_matches(Some("max sounds [1,16]"), "max sounds"));
        // Symmetric: a marked-up query matches a clean stored name.
        assert!(field_name_matches(Some("ambient color"), "ambient color:[0,255]"));
        // Trailing `*`/`!` flags don't defeat the match (the render_method case).
        assert!(field_name_matches(Some("shader flags*"), "shader flags"));
        assert!(field_name_matches(Some("shader flags"), "shader flags*"));
        // The jmad `|code` dumper suffix is still trimmed (stored side).
        assert!(field_name_matches(Some("animations|ABCDCC"), "animations"));
        // Genuinely different names still don't match.
        assert!(!field_name_matches(Some("ambient color"), "diffuse color"));
        assert!(!field_name_matches(None, "anything"));
        // The first-byte shortcut must agree with cleaning: `/` cleans to `\`,
        // a name that is all markup cleans to empty, and an empty query only
        // matches such a name.
        assert!(field_name_matches(Some("/per bone"), "\\per bone"));
        assert!(field_name_matches(Some("/per bone"), "/per bone"));
        assert!(field_name_matches(Some("#help only"), ""));
        assert!(!field_name_matches(Some("#help only"), "help only"));
        assert!(!field_name_matches(Some(""), "anything"));
        assert!(!field_name_matches(Some("flags"), ""));
    }
}

#[cfg(test)]
mod uniform_element_tests {
    use super::{TagBlockElements, TagStructData, TagSubChunkContent};
    use crate::io::Endian;
    use crate::tag_files::tag_group_layout::TagLayout;

    /// A scaffold-only struct with an array in it, and a struct whose tree
    /// carries a payload (a tag reference), from the Halo 3 bsp schema.
    fn trees() -> (TagStructData, TagStructData) {
        let layout =
            TagLayout::from_json(crate::test_kits::definition("halo3_mcc/scenario_structure_bsp.json")).unwrap();
        let build = |index| TagStructData::new_default(&layout, index, Endian::Le);
        let scaffold = (0..layout.struct_layouts.len())
            .map(build)
            .find(|tree| {
                tree.is_scaffold_only()
                    && tree.sub_chunks.iter().any(|entry| matches!(entry.content, TagSubChunkContent::Array(_)))
            })
            .expect("a struct of only arrays and primitives");
        let payload = (0..layout.struct_layouts.len())
            .map(build)
            .find(|tree| tree.sub_chunks.iter().any(|entry| matches!(entry.content, TagSubChunkContent::TagReference(_))))
            .expect("a struct with a tag reference");
        (scaffold, payload)
    }

    #[test]
    fn a_scaffold_only_block_shares_one_tree_until_an_element_differs() {
        let (scaffold, payload) = trees();
        assert!(!payload.is_scaffold_only());
        assert!(!scaffold.same_scaffold(&payload));
        assert!(scaffold.same_scaffold(&scaffold.clone()));

        let mut elements = TagBlockElements::repeat(scaffold.clone(), 3);
        assert!(matches!(elements, TagBlockElements::Uniform { count: 3, .. }));
        elements.push(scaffold.clone());
        elements.insert(0, scaffold.clone());
        elements.remove(4);
        elements.swap(0, 2);
        elements.move_element(3, 1);
        assert!(matches!(elements, TagBlockElements::Uniform { count: 4, .. }));
        assert_eq!(elements.iter().len(), 4);
        assert!(elements.get(4).is_none());
        assert!(elements.iter().all(|tree| tree.same_scaffold(&scaffold)));

        // An element with anything of its own makes the block one tree each,
        // keeping every element where it was.
        elements.insert(2, payload.clone());
        let TagBlockElements::Tree(trees) = &elements else { panic!("still uniform") };
        assert_eq!(trees.len(), 5);
        assert!(!trees[2].is_scaffold_only());
        assert!([0, 1, 3, 4].iter().all(|&i| trees[i].same_scaffold(&scaffold)));

        // A payload never shares.
        assert!(matches!(TagBlockElements::repeat(payload, 2), TagBlockElements::Tree(trees) if trees.len() == 2));
    }

    /// Pasting over a scaffold tree keeps it when the pasted tree adds only
    /// an orphan placeholder, and replaces it otherwise — the guard that
    /// stops a placeholder reaching a uniform block's shared tree.
    #[test]
    fn a_paste_keeps_a_scaffold_tree_against_only_a_placeholder() {
        let (scaffold, payload) = trees();
        let mut with_placeholder = scaffold.clone();
        with_placeholder.push_sub_chunk(super::TagSubChunkEntry {
            field_index: None,
            content: TagSubChunkContent::EmptyPlaceholder,
        });
        assert!(!with_placeholder.is_scaffold_only());
        assert!(scaffold.keeps_tree_on_paste_of(&scaffold.clone()));
        assert!(scaffold.keeps_tree_on_paste_of(&with_placeholder));
        // A placeholder already in the tree is the tree's own to replace.
        assert!(!with_placeholder.keeps_tree_on_paste_of(&scaffold));
        assert!(!scaffold.keeps_tree_on_paste_of(&payload));
        assert!(!payload.keeps_tree_on_paste_of(&payload.clone()));
    }
}

/// A complex block whose elements' `tgst`s hold the same scaffolding reads
/// back as one shared tree, and writes the bytes it was read from.
#[cfg(test)]
mod complex_uniform_tests {
    use super::{TagBlockData, TagBlockElements, TagPayload, TagStructData, TagSubChunkContent};
    use crate::io::Endian;
    use crate::TagFile;
    use std::sync::Arc;

    #[test]
    fn a_complex_block_of_equal_scaffolds_reads_uniform_and_writes_the_same_bytes() {
        let path = crate::test_kits::definition("halo3_mcc/scenario_structure_bsp.json");
        let mut tag = TagFile::new(&path).expect("the Halo 3 bsp schema");
        let layout = tag.main_stream().layout.clone();
        let scaffold_struct = |block_index: u32| {
            let struct_index = layout.block_layouts[block_index as usize].struct_index as usize;
            let tree = TagStructData::new_default(&layout, struct_index, Endian::Le);
            tree.is_scaffold_only() && !tree.sub_chunks.is_empty()
        };
        let field_index = {
            let root = &mut tag.main_stream_mut().data.elements[0];
            let (entry, block_index, flags) = root
                .sub_chunks
                .iter_mut()
                .find_map(|entry| match entry.content {
                    TagSubChunkContent::EmptyBlock { block_index, flags } if scaffold_struct(block_index) => {
                        Some((entry, block_index, flags))
                    }
                    _ => None,
                })
                .expect("a root block of scaffold-only elements");
            // A new block is written complex (flags 0), one tgst per element.
            assert_eq!(flags & 1, 0);
            let mut block = TagBlockData {
                block_index,
                flags,
                raw_data: TagPayload::default(),
                endian: Endian::Le,
                elements: TagBlockElements::default(),
                classic: None,
            };
            for _ in 0..3 {
                block.add_element(&layout);
            }
            entry.content = TagSubChunkContent::Block(Arc::new(block));
            entry.field_index
        };

        let bytes = tag.write_to_bytes().expect("the tag writes");
        let read = TagFile::read_from_bytes(&bytes).expect("and reads back");
        let block = read.main_stream().data.elements[0]
            .sub_chunks
            .iter()
            .find_map(|entry| match &entry.content {
                TagSubChunkContent::Block(block) if entry.field_index == field_index => Some(block),
                _ => None,
            })
            .expect("the block");
        assert!(matches!(block.elements, TagBlockElements::Uniform { count: 3, .. }), "{:?}", block.elements);
        assert_eq!(read.write_to_bytes().expect("the read tag writes"), bytes);
    }
}

#[cfg(test)]
mod dirty_tests {
    use super::{ClassicBlockData, TagBlockData, TagPayload, TagStructData};
    use crate::io::Endian;
    use crate::tag_files::tag_group_layout::TagLayout;

    fn is_dirty(block: &TagBlockData) -> bool {
        block.classic.as_ref().is_some_and(|classic| classic.structural_dirty)
    }

    #[test]
    fn add_element_preserves_versioned_classic_block_width() {
        let layout = TagLayout::from_json(crate::test_kits::definition("halo2_mcc/model.json")).unwrap();
        let (block_index, base_struct_index, active_struct_index) = layout
            .block_layouts
            .iter()
            .enumerate()
            .find_map(|(block_index, block)| {
                let base_struct_index = block.struct_index as usize;
                let active_struct_index =
                    *layout.struct_version_table.get(base_struct_index)?.as_ref()?.first()? as usize;
                (layout.struct_layouts[active_struct_index].size
                    != layout.struct_layouts[base_struct_index].size)
                    .then_some((block_index, base_struct_index, active_struct_index))
            })
            .unwrap();
        let active_size = layout.struct_layouts[active_struct_index].size;
        assert_ne!(active_size, layout.struct_layouts[base_struct_index].size);

        let mut block = TagBlockData {
            block_index: block_index as u32,
            flags: 0,
            raw_data: TagPayload::Own(vec![0; active_size]),
            endian: Endian::Le,
            elements: vec![TagStructData::new_default(&layout, active_struct_index, Endian::Le)].into(),
            classic: Some(Box::new(ClassicBlockData { header: Some(vec![0; 16]), ..Default::default() })),
        };

        block.add_element(&layout);

        // The new element keeps the existing on-disk variant width, so
        // raw_data stays count * active_size (not base_size).
        assert_eq!(block.raw_data.len(), active_size * 2);
        assert_eq!(block.elements[1].struct_index as usize, active_struct_index);
        assert!(is_dirty(&block));
    }

    #[test]
    fn empty_to_nonempty_and_back_marks_dirty_and_leaves_the_header_to_the_encoder() {
        let layout = TagLayout::from_json(crate::test_kits::definition("halo2_mcc/model.json")).unwrap();
        let block_index = layout
            .block_layouts
            .iter()
            .position(|block| {
                layout
                    .get_string(block.name_offset)
                    // `model_variant_block_2` in the HABT-derived definitions;
                    // the tool.exe-extracted ones (a4ea1ff) drop the suffix.
                    .is_some_and(|name| name == "model_variant_block")
            })
            .unwrap();

        let mut block = TagBlockData {
            block_index: block_index as u32,
            flags: 0,
            raw_data: TagPayload::default(),
            endian: Endian::Le,
            elements: Default::default(),
            classic: None,
        };

        // Empty -> non-empty: the block is marked dirty so the encoder
        // rewrites the inline count word. No header is made here: only the
        // encoder knows the engine, and so the header's width
        // (`a_block_that_gains_elements_gets_its_engine_s_header`).
        block.add_element(&layout);
        assert!(is_dirty(&block));
        assert!(block.classic.as_ref().is_some_and(|classic| classic.header.is_none()));

        // Non-empty -> empty: clearing also marks dirty so the now-empty
        // block emits no trailing header/data on the next encode.
        block.classic = None;
        block.clear();
        assert!(is_dirty(&block));
        assert!(block.elements.is_empty());
    }
}

#[cfg(test)]
mod function_seeding_tests {
    use crate::tag_function::{default_function_definition_bytes, FunctionType, TagFunction};
    use crate::TagFile;

    /// A new Reach equipment whose `hologram` block has one element, seeding
    /// its `shimmer to camo function`.
    fn equipment_with_a_hologram() -> TagFile {
        let mut tag = TagFile::new(crate::test_kits::definition("haloreach_mcc/equipment.json")).expect("the Reach equipment schema loads");
        tag.root_mut()
            .field_path_mut("hologram")
            .expect("hologram field resolves")
            .as_block_mut()
            .expect("hologram is a block")
            .add_element();
        tag
    }

    fn shimmer_function(tag: &TagFile) -> Vec<u8> {
        tag.root()
            .field_path("hologram[0]/shimmer to camo function/function/data")
            .and_then(|field| field.as_data().map(<[u8]>::to_vec))
            .expect("the function's data field")
    }

    /// The seeded function has to be the engine's, not merely non-empty:
    /// Identity, CLAMPED | GPU, clamping to 0..1. Asserting only that it
    /// parses would pass on any 32 bytes that happen to.
    #[test]
    fn a_new_functions_bytes_match_what_the_engine_writes() {
        let bytes = shimmer_function(&equipment_with_a_hologram());
        assert_eq!(
            bytes,
            default_function_definition_bytes(crate::io::Endian::Le),
            "a fresh function must be the blob c_function_definition::tag_placement_new writes"
        );
        let function = TagFunction::parse(&bytes).expect("it parses");
        assert_eq!(function.function_type(), FunctionType::Identity);
        let function = function.as_blob().expect("a blob");
        assert!(function.flags().is_clamped(), "CLAMPED");
        assert!(function.flags().is_gpu(), "GPU");
        assert!(!function.flags().is_optimized(), "postprocess clears OPTIMIZED");
    }

    /// Seeding is worthless if the bytes do not persist: a fresh element's
    /// function comes back byte-identical after a write and read, where a
    /// `data` sub-chunk the writer dropped would look right in memory and be
    /// empty again on reopen.
    #[test]
    fn a_seeded_function_survives_a_save_and_reload() {
        let tag = equipment_with_a_hologram();
        let before = shimmer_function(&tag);
        let bytes = tag.write_to_bytes().expect("the tag serializes");
        let after = shimmer_function(&TagFile::read_from_bytes(&bytes).expect("and reads back"));
        assert_eq!(after, before, "the seeded function changed across a save");
        assert_eq!(after.len(), 32, "and it is still a whole function");
    }
}

/// What one version of a tag shares with the file and with the next version.
#[cfg(test)]
mod shared_tree_tests {
    use super::{sub_chunk, sub_chunk_mut, TagBlockData, TagPayload, TagSubChunkContent};
    use crate::tag_files::tag_fields::TagFieldData;
    use crate::TagFile;
    use std::sync::Arc;

    /// The bytes of a Halo 3 bitmap with a long data field, one element each in
    /// two blocks, and a block without elements that has a flags word.
    fn bitmap() -> Vec<u8> {
        let mut tag =
            TagFile::new(crate::test_kits::definition("halo3_mcc/bitmap.json")).expect("the Halo 3 bitmap schema");
        let mut root = tag.root_mut();
        let pixels = (0..2 * TagPayload::SHARE_FROM).map(|i| i as u8).collect();
        root.field_path_mut("processed pixel data")
            .expect("the pixels' field")
            .set(TagFieldData::Data(pixels))
            .expect("the pixels are set");
        for block in ["sequences", "bitmaps"] {
            root.field_path_mut(block).expect("the field").as_block_mut().expect("a block").add_element();
        }

        let stream = tag.main_stream_mut();
        let root = &mut stream.data.elements[0];
        let field = stream.layout.find_field(root.struct_index as usize, "xenon bitmaps").expect("the field");
        match sub_chunk_mut(&stream.layout, root, field) {
            Some(TagSubChunkContent::EmptyBlock { flags, .. }) => *flags = 1,
            other => panic!("a block without elements: {other:?}"),
        }
        tag.write_to_bytes().expect("the tag writes")
    }

    fn content<'t>(tag: &'t TagFile, name: &str) -> &'t TagSubChunkContent {
        let stream = tag.main_stream();
        let root = &stream.data.elements[0];
        let field = stream.layout.find_field(root.struct_index as usize, name).expect("the field");
        sub_chunk(&stream.layout, root, field).expect("its entry")
    }

    fn block<'t>(tag: &'t TagFile, name: &str) -> &'t Arc<TagBlockData> {
        match content(tag, name) {
            TagSubChunkContent::Block(block) => block,
            other => panic!("{name} is a block with elements: {other:?}"),
        }
    }

    /// The address of the buffer the pixels are in.
    fn pixels_buffer(tag: &TagFile) -> usize {
        match content(tag, "processed pixel data") {
            TagSubChunkContent::Data(pixels) => pixels.shared().expect("a part of the file").buffer().0,
            other => panic!("a data field: {other:?}"),
        }
    }

    #[test]
    fn a_tag_writes_back_the_bytes_it_was_read_from() {
        let bytes = bitmap();
        let tag = TagFile::read_from_bytes(&bytes).expect("the tag reads");
        assert!(matches!(content(&tag, "xenon bitmaps"), TagSubChunkContent::EmptyBlock { flags: 1, .. }));
        assert_ne!(pixels_buffer(&tag), 0);
        assert_eq!(tag.write_to_bytes().expect("the tag writes"), bytes);
    }

    #[test]
    fn an_edit_copies_the_blocks_on_its_way_and_shares_the_rest() {
        let bytes = bitmap();
        let before = TagFile::read_from_bytes(&bytes).expect("the tag reads");
        let mut after = before.clone();
        after
            .root_mut()
            .field_path_mut("bitmaps")
            .expect("the field")
            .as_block_mut()
            .expect("a block")
            .add_element();

        assert!(Arc::ptr_eq(block(&before, "sequences"), block(&after, "sequences")));
        assert_eq!(pixels_buffer(&before), pixels_buffer(&after));
        assert_eq!((block(&before, "bitmaps").elements.len(), block(&after, "bitmaps").elements.len()), (1, 2));

        assert_eq!(before.write_to_bytes().expect("the tag writes"), bytes);
        let edited = after.write_to_bytes().expect("the edited tag writes");
        let again = TagFile::read_from_bytes(&edited).expect("and reads back");
        assert_eq!(again.write_to_bytes().expect("the read tag writes"), edited);
    }
}

/// A large tag holds tens of millions of struct records and sub-chunk
/// entries, so their sizes are the tag's memory: a structure bsp went from
/// 56- and 120-byte records to these. Growing one is a choice to make on
/// purpose, not by adding a field.
#[cfg(test)]
mod record_size_tests {
    use super::{TagBlockElements, TagStructData, TagSubChunkContent, TagSubChunkEntry};
    use std::mem::size_of;

    #[test]
    fn the_per_element_records_stay_small() {
        assert_eq!(size_of::<TagStructData>(), 32);
        assert_eq!(size_of::<TagSubChunkContent>(), 40);
        assert_eq!(size_of::<TagSubChunkEntry>(), 48);
        assert_eq!(size_of::<TagBlockElements>(), 24);
    }
}
