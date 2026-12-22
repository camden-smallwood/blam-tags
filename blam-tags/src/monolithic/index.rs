//! Parser for the `indx` chunk inside `blob_index.dat`.
//!
//! Layout:
//! - 0x3C-byte [`TagFileIndexHeader`] (counts + addresses)
//! - `tag_file_count` × 0x1C-byte compressed entries
//! - `name_buffer_size` bytes — null-delimited names indexed by
//!   `entry.name_offset`
//!
//! Address / size fields in the header (`entries_address`,
//! `name_buffer_address`) are runtime memory pointers from the
//! authoring tool — preserved for round-trip but unused for our
//! read-only path.

use crate::error::TagReadError;
use crate::io::slice::Cursor;

use super::chunk::{records, MonolithicChunk};

/// The 0x3C-byte fixed header at the start of every `indx` chunk.
/// All integers BE.
#[derive(Debug, Clone)]
pub struct TagFileIndexHeader {
    /// Declared total size of the indx content (matches the
    /// containing chunk header's size).
    pub size: u32,
    /// Schema version. Observed value: 6.
    pub version: i32,
    /// Two opaque 32-bit fields; preserve verbatim.
    pub unknown1: i32,
    pub unknown2: i32,
    /// Stable identifier for this tag-cache build's tag-index schema.
    pub guid: [u8; 16],
    /// Number of [`TagFileEntry`] records that follow.
    pub tag_file_count: i32,
    /// Offset (into the name buffer) of the creator/build label —
    /// the name of whoever ran the tool that wrote this cache.
    pub creator_name_offset: u32,
    /// `tag_file_count * 0x1C`. Stored explicitly so the writer can
    /// allocate without re-multiplying.
    pub entries_size: u32,
    /// Runtime memory address of the entries — opaque on disk.
    pub entries_address: u32,
    /// Third opaque 32-bit field; preserve verbatim.
    pub unknown3: i32,
    /// Length of the trailing name buffer in bytes.
    pub name_buffer_size: i32,
    /// Runtime memory address of the name buffer — opaque on disk.
    pub name_buffer_address: i32,
}

impl TagFileIndexHeader {
    /// Read the 0x3C-byte header at the cursor's position.
    pub fn read(input: &mut Cursor<'_>) -> Result<Self, TagReadError> {
        Ok(Self {
            size: input.u32()?,
            version: input.i32()?,
            unknown1: input.i32()?,
            unknown2: input.i32()?,
            guid: input.array()?,
            tag_file_count: input.i32()?,
            creator_name_offset: input.u32()?,
            entries_size: input.u32()?,
            entries_address: input.u32()?,
            unknown3: input.i32()?,
            name_buffer_size: input.i32()?,
            name_buffer_address: input.i32()?,
        })
    }
}

/// One resolved tag-index entry — schema's 0x1C-byte compressed form
/// plus the looked-up name string.
#[derive(Debug, Clone)]
pub struct TagFileEntry {
    /// 4-byte group tag (BE-packed `u32`, e.g. `b"bipd"`).
    pub group_tag: u32,
    /// Two timestamp-shaped opaque fields (likely the FILETIME of
    /// when this entry was written, split into low/high halves).
    /// Preserved for round-trip; not interpreted.
    pub creator_filetime_lo: u32,
    pub creator_filetime_hi: u32,
    /// Packed `(partition_handle: u32, datum_handle: u32)` lookup
    /// key for the `blok` data array. Use `WideDatumHandle::from_u64`
    /// in `heap.rs` to unpack.
    pub wide_block_index: u64,
    /// Stable per-tag id within this cache. Distinct from the entry's
    /// position in the array.
    pub id: u32,
    /// Offset into the name buffer of this entry's null-terminated
    /// name string. Resolved into [`Self::name`] at parse time.
    pub name_offset: u32,
    /// UTF-8 tag-relative path (e.g. `objects\elite\elite`). Empty
    /// for entries whose name string is the zero byte at offset 0
    /// (which the format uses as "no name" / placeholder).
    pub name: String,
}

/// Fully parsed `indx` chunk: every tag entry with its resolved name.
#[derive(Debug)]
pub struct TagFileIndex {
    pub header: TagFileIndexHeader,
    pub entries: Vec<TagFileEntry>,
    /// Verbatim name buffer — kept so callers that want raw access
    /// (e.g. resolving `creator_name_offset`) can slice into it.
    pub name_buffer: Vec<u8>,
}

impl TagFileIndex {
    /// Parse an `indx` chunk.
    pub fn read(chunk: MonolithicChunk<'_>) -> Result<Self, TagReadError> {
        debug_assert_eq!(&chunk.signature.to_be_bytes(), b"indx");

        let mut input = chunk.content;
        let header = TagFileIndexHeader::read(&mut input)?;

        // Both sizes are the file's word: refuse a negative one, and one the
        // chunk has no room for, before allocating for it.
        let count = u32::try_from(header.tag_file_count).map_err(|_| TagReadError::NegativeCount {
            context: "indx tag file",
            count: header.tag_file_count,
        })?;
        let name_buffer_size = u32::try_from(header.name_buffer_size).map_err(|_| TagReadError::NegativeCount {
            context: "indx name buffer",
            count: header.name_buffer_size,
        })?;
        let mut rows = records(&mut input, count, 0x1C, "indx entries")?;
        let mut names = records(&mut input, name_buffer_size, 1, "indx names")?;
        let name_buffer = names.take(names.remaining())?;

        let mut entries = Vec::with_capacity(count as usize);
        for _ in 0..count {
            let row = CompressedEntry::read(&mut rows)?;
            entries.push(TagFileEntry {
                group_tag: row.group_tag,
                creator_filetime_lo: row.unknown1,
                creator_filetime_hi: row.unknown2,
                wide_block_index: row.wide_block_index,
                id: row.id,
                name_offset: row.name_offset,
                name: name_at(name_buffer, row.name_offset as usize),
            });
        }

        Ok(Self { header, entries, name_buffer: name_buffer.to_vec() })
    }
}

/// On-disk 0x1C-byte compressed entry — internal intermediate that we
/// expand into [`TagFileEntry`] with the looked-up name.
struct CompressedEntry {
    group_tag: u32,
    unknown1: u32,
    unknown2: u32,
    wide_block_index: u64,
    id: u32,
    name_offset: u32,
}

impl CompressedEntry {
    fn read(input: &mut Cursor<'_>) -> Result<Self, TagReadError> {
        Ok(Self {
            group_tag: input.u32()?,
            unknown1: input.u32()?,
            unknown2: input.u32()?,
            wide_block_index: input.u64()?,
            id: input.u32()?,
            name_offset: input.u32()?,
        })
    }
}

/// Read a null-terminated UTF-8 (lossy) string starting at `offset`
/// in the name buffer. Empty string for out-of-range or empty entries.
fn name_at(buffer: &[u8], offset: usize) -> String {
    let rest = buffer.get(offset..).unwrap_or_default();
    let name = rest.split(|&b| b == 0).next().unwrap_or_default();
    String::from_utf8_lossy(name).into_owned()
}
