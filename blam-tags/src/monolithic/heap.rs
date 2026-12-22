//! Partition heap, data arrays, and the `blok` tag-block table.
//!
//! All of these structures appear inside `blob_index.dat`'s `mtag`
//! container. The shapes here mirror the on-disk layout exactly;
//! the runtime walkers in [`MonolithicCache`](super::MonolithicCache)
//! consume them to resolve a tag's `wide_block_index` into a
//! `(partition_file, offset, size)` triple.
//!
//! **Cache-format ground truth.** Field orderings here match TagTool
//! (verified against the Aug 22 2011 Halo 4 build's `blok` chunk —
//! datum-1 has 65528 blocks, datum-2 has 49423, sum matches the
//! `!@#$` per-block footer count). BCS's same-named structs in
//! `tag_file_blocks_chunk.h` document a partially-swapped field
//! order; we do **not** use it.
//!
//! **Page size is hard-coded to 512 bytes** (`PAGE_BITS = 9`) because
//! every observed partition stores that value in its
//! [`LruvPersistHeader`]. If a future build varies it, read the value
//! from the header instead.

use crate::error::TagReadError;
use crate::io::slice::Cursor;

use super::chunk::{records, MonolithicChunk};

/// Page-size bit shift used by every observed Halo 4 monolithic
/// cache. Multiply `(first_page_index, page_count)` by
/// `1 << PAGE_BITS` to get byte offsets / sizes.
pub const PAGE_BITS: u32 = 9;

/// `'!@#$'` — per-element footer signature on every `DataArray<T>`
/// element. BE-packed.
const FOOTER_BANG: u32 = 0x21402324;
/// `'d@ft'` — array trailer signature. BE-packed.
const FOOTER_DFT: u32 = 0x64406674;

/// A 32-bit datum handle (`salt: u16 high`, `index: u16 low`).
/// Looking up a slot in a `DataArray` reads `index` and validates
/// the slot's stored salt matches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DatumHandle(pub u32);

impl DatumHandle {
    /// Sentinel value (`0xFFFFFFFF`) — "none / invalid".
    pub const NONE: Self = Self(0xFFFF_FFFF);

    #[inline]
    pub fn salt(self) -> u16 {
        (self.0 >> 16) as u16
    }
    #[inline]
    pub fn index(self) -> u16 {
        self.0 as u16
    }
    #[inline]
    pub fn is_none(self) -> bool {
        self == Self::NONE
    }
}

/// 64-bit handle: `(partition_handle, datum_handle)` packed
/// big-endian. The high 32 bits identify a partition slot in a
/// `WideDataArray`; the low 32 bits identify a datum within that
/// partition's nested `DataArray`.
#[derive(Debug, Clone, Copy)]
pub struct WideDatumHandle {
    pub partition: DatumHandle,
    pub datum: DatumHandle,
}

impl WideDatumHandle {
    /// Unpack the `u64` stored as `wide_block_index` on a
    /// [`super::TagFileEntry`].
    pub fn from_u64(value: u64) -> Self {
        Self {
            partition: DatumHandle((value >> 32) as u32),
            datum: DatumHandle(value as u32),
        }
    }
}

/// 52-byte header that prefixes every `DataArray<T>`.
///
/// `actual_count` is the iteration count — read that many elements
/// from the stream — while `maximum_count` is the slot capacity
/// (the `DatumHandle.index` of any reachable element is `< max`).
#[derive(Debug, Clone)]
pub struct DataArrayHeader {
    pub name: [u8; 32],
    /// Per-element data size (sans the 4-byte index prefix and
    /// 4-byte footer).
    pub size: u32,
    pub maximum_count: u32,
    pub actual_count: u32,
    pub next_identifier: u32,
    pub signature: u32,
}

/// Put `value` in slot `index` (already checked against the array's
/// `maximum_count`), growing the table to reach it.
fn place<T>(slots: &mut Vec<Option<T>>, index: usize, value: T) {
    if slots.len() <= index {
        slots.resize_with(index + 1, || None);
    }
    if let Some(slot) = slots.get_mut(index) {
        *slot = Some(value);
    }
}

impl DataArrayHeader {
    /// An empty slot table for this array, grown by [`place`] only as far
    /// as the elements actually read.
    ///
    /// Reserving `maximum_count` (even capped at the 65,536 a 16-bit index
    /// reaches) up front cost ~1.3 MB per inner `blok` partition for 64 file
    /// bytes, and with every outer slot live a few megabytes of crafted index
    /// demanded tens of gigabytes. Lookups go through `get`, so a table
    /// shorter than `maximum_count` reads its missing tail as unallocated.
    fn slots<T>(&self) -> Vec<Option<T>> {
        Vec::new()
    }

    /// `handle`'s slot, checked against `maximum_count`.
    fn slot(&self, handle: DatumHandle, context: &'static str) -> Result<usize, TagReadError> {
        let index = handle.index() as u32;
        if index >= self.maximum_count {
            return Err(TagReadError::DatumIndexOutOfRange { context, index, maximum_count: self.maximum_count });
        }
        Ok(index as usize)
    }

    pub fn read(input: &mut Cursor<'_>) -> Result<Self, TagReadError> {
        Ok(Self {
            name: input.array()?,
            size: input.u32()?,
            maximum_count: input.u32()?,
            actual_count: input.u32()?,
            next_identifier: input.u32()?,
            signature: input.u32()?,
        })
    }

    /// Display name: the bytes up to the first NUL.
    pub fn display_name(&self) -> String {
        let name = self.name.split(|&b| b == 0).next().unwrap_or_default();
        String::from_utf8_lossy(name).into_owned()
    }
}

/// 48-byte header that prefixes a `WideDataArray<T>` (only used for
/// `blok`). The inner `Partitions` array follows immediately.
#[derive(Debug, Clone)]
pub struct WideDataArrayHeader {
    pub name: [u8; 32],
    pub maximum_count: u32,
    pub datum_size: u32,
    pub unknown1: u32,
    pub signature: u32,
}

impl WideDataArrayHeader {
    pub fn read(input: &mut Cursor<'_>) -> Result<Self, TagReadError> {
        Ok(Self {
            name: input.array()?,
            maximum_count: input.u32()?,
            datum_size: input.u32()?,
            unknown1: input.u32()?,
            signature: input.u32()?,
        })
    }
}

/// Leaf datum in the `blok` chunk's nested array: 16 bytes,
/// stored alongside per-element `datum_index` (4 bytes before) and
/// footer (4 bytes after) inside a `DataArray`.
#[derive(Debug, Clone, Copy)]
pub struct TagFileBlock {
    /// Slot identifier + an opaque u16. The high u16 (`identifier`)
    /// must match the `salt` of the lookup [`WideDatumHandle`]'s
    /// datum component; the low u16 (`unknown1`) is preserved.
    pub identifier_and_unknown1: u32,
    /// Index into the `tags` [`PartitionHeap`]'s `entries`. `-1`
    /// (`0xFFFFFFFF`) means "no tag heap entry for this tag".
    pub tag_heap_entry_index: i32,
    /// Index into the `cash` [`PartitionHeap`]'s `entries`. `-1`
    /// when this tag has no pageable-resource payload (most tags).
    pub cache_heap_entry_index: i32,
    /// Trailing u32; observed value `0`. Preserve for round-trip.
    pub unknown4: u32,
}

impl TagFileBlock {
    fn read(input: &mut Cursor<'_>) -> Result<Self, TagReadError> {
        Ok(Self {
            identifier_and_unknown1: input.u32()?,
            tag_heap_entry_index: input.i32()?,
            cache_heap_entry_index: input.i32()?,
            unknown4: input.u32()?,
        })
    }

    /// High u16 of [`Self::identifier_and_unknown1`] — must match the
    /// salt of the lookup handle.
    pub fn identifier(self) -> u16 {
        (self.identifier_and_unknown1 >> 16) as u16
    }
}

/// Leaf datum in a partition's `LruvCache.blocks` array: 24 bytes,
/// stored alongside `datum_index + footer` (8 bytes overhead) inside
/// a `DataArray`. Total per-element stride is 32 bytes.
#[derive(Debug, Clone, Copy)]
pub struct LruvBlock {
    /// Identifier (high u16) + flags (u8) + padding (u8). The
    /// identifier u16 must match the lookup handle's salt.
    pub identifier_flags: u32,
    /// Number of pages this block occupies. Bytes = `page_count << PAGE_BITS`.
    pub page_count: i32,
    /// First page index inside the partition's blob file. Byte offset
    /// = `first_page_index << PAGE_BITS`.
    pub first_page_index: i32,
    pub next_block_index: i32,
    pub previous_block_index: i32,
    pub last_used_frame_index: i32,
}

impl LruvBlock {
    fn read(input: &mut Cursor<'_>) -> Result<Self, TagReadError> {
        Ok(Self {
            identifier_flags: input.u32()?,
            page_count: input.i32()?,
            first_page_index: input.i32()?,
            next_block_index: input.i32()?,
            previous_block_index: input.i32()?,
            last_used_frame_index: input.i32()?,
        })
    }

    /// High u16 of [`Self::identifier_flags`] — must match salt of
    /// the lookup handle.
    pub fn identifier(self) -> u16 {
        (self.identifier_flags >> 16) as u16
    }
}

/// 60-byte header inside each `part` chunk, just past the 4-byte
/// `file_index`. Drives the `LruvCache` page layout.
#[derive(Debug, Clone)]
pub struct LruvPersistHeader {
    pub name: [u8; 32],
    pub unknown1: u32,
    pub page_size_bits: u32,
    pub unknown_count1: u32,
    pub unknown_count2: u32,
    pub first_datum: u32,
    pub last_datum: u32,
    pub signature: u32,
}

impl LruvPersistHeader {
    fn read(input: &mut Cursor<'_>) -> Result<Self, TagReadError> {
        Ok(Self {
            name: input.array()?,
            unknown1: input.u32()?,
            page_size_bits: input.u32()?,
            unknown_count1: input.u32()?,
            unknown_count2: input.u32()?,
            first_datum: input.u32()?,
            last_datum: input.u32()?,
            signature: input.u32()?,
        })
    }
}

/// One partition (`part` chunk inside `ptls`). Holds an `LruvCache` —
/// the actual mapping from datum-handle to `(offset_pages, size_pages)`.
#[derive(Debug, Clone)]
pub struct LruvCache {
    pub file_index: u32,
    pub header: LruvPersistHeader,
    pub blocks_header: DataArrayHeader,
    /// Sparse array of [`LruvBlock`], indexed by `DatumHandle.index()`.
    /// Slots not populated on disk are `None`. Use [`Self::resolve`]
    /// to look up by handle (with salt validation).
    pub blocks: Vec<Option<(u16, LruvBlock)>>,
}

impl LruvCache {
    /// Parse a `part` chunk's content, which is all `input` reads.
    fn read(input: &mut Cursor<'_>) -> Result<Self, TagReadError> {
        let file_index = input.u32()?;
        let header = LruvPersistHeader::read(input)?;
        let blocks_header = DataArrayHeader::read(input)?;

        let mut blocks: Vec<Option<(u16, LruvBlock)>> = blocks_header.slots();
        // Each: datum index, block, footer.
        let mut rows = records(input, blocks_header.actual_count, 4 + 24 + 4, "part")?;
        for _ in 0..blocks_header.actual_count {
            let handle = DatumHandle(rows.u32()?);
            let block = LruvBlock::read(&mut rows)?;
            read_footer(&mut rows, FOOTER_BANG, "LruvBlock")?;
            place(&mut blocks, blocks_header.slot(handle, "LruvCache blocks")?, (handle.salt(), block));
        }
        read_footer(input, FOOTER_DFT, "LruvCache blocks")?;

        // Trailing `lvft` after the blocks array — verified by TagTool. A
        // chunk that ends before it is accepted.
        if input.remaining() >= 4 {
            read_footer(input, u32::from_be_bytes(*b"lvft"), "LruvCache trailer (lvft)")?;
        }

        Ok(Self { file_index, header, blocks_header, blocks })
    }

    /// Look up a block by datum handle. Returns `None` for
    /// out-of-range / salt-mismatch / unallocated slots.
    pub fn resolve(&self, handle: DatumHandle) -> Option<LruvBlock> {
        if handle.is_none() {
            return None;
        }
        let slot = self.blocks.get(handle.index() as usize)?;
        let &(salt, block) = slot.as_ref()?;
        if salt != handle.salt() {
            return None;
        }
        Some(block)
    }
}

/// One `(partition_index, datum_handle)` entry — produced by the
/// `hpls` chunk inside a partition heap.
#[derive(Debug, Clone, Copy)]
pub struct PartitionedHeapEntry {
    /// Index into the parent [`PartitionHeap::partitions`]. The top
    /// 2 bits of the on-disk u32 are flags; we mask them off here.
    pub partition_index: u32,
    pub block_handle: DatumHandle,
}

impl PartitionedHeapEntry {
    fn read(input: &mut Cursor<'_>) -> Result<Self, TagReadError> {
        let packed = input.u32()?;
        let block_handle = DatumHandle(input.u32()?);
        Ok(Self {
            // Match TagTool's `(packed << 2) >> 2` — strip the top
            // two flag bits.
            partition_index: (packed << 2) >> 2,
            block_handle,
        })
    }
}

/// A `tags` or `cash` chunk's parsed form: a flat heap-entry table
/// plus a list of partitions (each backing one of the
/// `tags_N` / `cache_N` blob files).
#[derive(Debug, Clone)]
pub struct PartitionHeap {
    /// Entries produced by the `hpls` chunk. Indexed by
    /// [`TagFileBlock::tag_heap_entry_index`] /
    /// `cache_heap_entry_index`.
    pub entries: Vec<PartitionedHeapEntry>,
    /// Partitions produced by walking `ptls -> part` chunks. Indexed
    /// by [`PartitionedHeapEntry::partition_index`].
    pub partitions: Vec<LruvCache>,
}

impl PartitionHeap {
    /// Parse a `tags` or `cash` chunk: the leaf chunks `hpls` and `part`,
    /// wherever the container chunks (`mtag` / `disk` / `heap` / `ptls`) hold
    /// them. Unknown chunks are passed over.
    pub fn read(chunk: MonolithicChunk<'_>) -> Result<Self, TagReadError> {
        let mut input = chunk.content;
        let mut heap = Self { entries: Vec::new(), partitions: Vec::new() };
        while input.remaining() > 0 {
            // A container's children follow its header, so walking on from
            // there reads them in order, however deep they nest.
            let mut ahead = input.clone();
            if matches!(&ahead.chunk_header()?.signature.to_be_bytes(), b"mtag" | b"disk" | b"heap" | b"ptls") {
                input = ahead;
                continue;
            }
            let mut chunk = MonolithicChunk::read(&mut input)?;
            match &chunk.signature.to_be_bytes() {
                b"hpls" => heap.read_entries(&mut chunk.content)?,
                b"part" => heap.partitions.push(LruvCache::read(&mut chunk.content)?),
                _ => {}
            }
        }
        Ok(heap)
    }

    /// The entries of a `hpls` chunk, which is all `input` reads.
    fn read_entries(&mut self, input: &mut Cursor<'_>) -> Result<(), TagReadError> {
        let count = input.u32()?;
        let _maximum_count = input.u32()?;
        let mut rows = records(input, count, 8, "hpls")?;
        self.entries.reserve(count as usize);
        for _ in 0..count {
            self.entries.push(PartitionedHeapEntry::read(&mut rows)?);
        }
        Ok(())
    }

    /// Look up a `(partition_file, byte_offset, byte_size)` triple
    /// for the given heap-entry index. Returns `None` if the entry
    /// or its underlying datum doesn't resolve.
    pub fn resolve_entry(&self, entry_index: i32) -> Option<PartitionBlock> {
        if entry_index < 0 {
            return None;
        }
        let entry = self.entries.get(entry_index as usize)?;
        let partition = self.partitions.get(entry.partition_index as usize)?;
        let block = partition.resolve(entry.block_handle)?;
        Some(PartitionBlock {
            file_index: partition.file_index,
            offset: (block.first_page_index as u32 as u64) << PAGE_BITS,
            size: (block.page_count as u32 as u64) << PAGE_BITS,
        })
    }
}

/// Resolved `(file_index, byte_offset, byte_size)` triple — the
/// output of [`PartitionHeap::resolve_entry`] and the input to the
/// blob-file readers in `crate::monolithic::cache`.
#[derive(Debug, Clone, Copy)]
pub struct PartitionBlock {
    /// Index into `tags_N` or `cache_N` (which family depends on
    /// which heap produced it).
    pub file_index: u32,
    /// Absolute byte offset inside the partition blob.
    pub offset: u64,
    /// Byte length of this block.
    pub size: u64,
}

//================================================================================
// `blok` chunk: WideDataArray<TagFileBlock>
//================================================================================

/// Parsed `blok` chunk — a sparse two-level table of [`TagFileBlock`]
/// records, looked up by [`WideDatumHandle`].
#[derive(Debug)]
pub struct TagFileBlocks {
    pub wide_header: WideDataArrayHeader,
    pub partitions_header: DataArrayHeader,
    /// Outer-level partitions, indexed by `WideDatumHandle.partition`.
    /// Each entry stores `(salt, partition)`; `None` for unallocated
    /// slots.
    pub partitions: Vec<Option<(u16, TagFileBlocksPartition)>>,
}

#[derive(Debug)]
pub struct TagFileBlocksPartition {
    pub header: DataArrayHeader,
    /// Inner-level blocks, indexed by `WideDatumHandle.datum`.
    pub blocks: Vec<Option<(u16, TagFileBlock)>>,
}

impl TagFileBlocks {
    /// Parse a `blok` chunk.
    pub fn read(chunk: MonolithicChunk<'_>) -> Result<Self, TagReadError> {
        let mut content = chunk.content;
        let input = &mut content;
        let wide_header = WideDataArrayHeader::read(input)?;
        let partitions_header = DataArrayHeader::read(input)?;

        let mut partitions: Vec<Option<(u16, TagFileBlocksPartition)>> = partitions_header.slots();

        for _ in 0..partitions_header.actual_count {
            let outer_handle = DatumHandle(input.u32()?);

            let inner_header = DataArrayHeader::read(input)?;
            let mut blocks: Vec<Option<(u16, TagFileBlock)>> = inner_header.slots();

            // Each: datum index, block, footer.
            let mut rows = records(input, inner_header.actual_count, 4 + 16 + 4, "blok")?;
            for _ in 0..inner_header.actual_count {
                let handle = DatumHandle(rows.u32()?);
                let block = TagFileBlock::read(&mut rows)?;
                read_footer(&mut rows, FOOTER_BANG, "TagFileBlock")?;
                place(&mut blocks, inner_header.slot(handle, "TagFileBlocks inner array")?, (handle.salt(), block));
            }

            // Inner array footer: `d@ft` + `!@#$`.
            read_footer(input, FOOTER_DFT, "TagFileBlocks inner array")?;
            read_footer(input, FOOTER_BANG, "TagFileBlocks outer element")?;

            place(
                &mut partitions,
                partitions_header.slot(outer_handle, "TagFileBlocks partitions")?,
                (outer_handle.salt(), TagFileBlocksPartition { header: inner_header, blocks }),
            );
        }

        // Outer array trailer: `d@ft` + `load`.
        read_footer(input, FOOTER_DFT, "TagFileBlocks outer array")?;
        read_footer(input, u32::from_be_bytes(*b"load"), "TagFileBlocks `load` trailer")?;

        Ok(Self { wide_header, partitions_header, partitions })
    }

    /// Resolve a [`WideDatumHandle`] to a [`TagFileBlock`]. Returns
    /// `None` for invalid handles (out-of-range, salt mismatch,
    /// unallocated slot).
    pub fn resolve(&self, handle: WideDatumHandle) -> Option<TagFileBlock> {
        if handle.partition.is_none() {
            return None;
        }
        let (psalt, partition) = self
            .partitions
            .get(handle.partition.index() as usize)?
            .as_ref()?;
        if *psalt != handle.partition.salt() {
            return None;
        }
        let (bsalt, block) = partition
            .blocks
            .get(handle.datum.index() as usize)?
            .as_ref()?;
        if *bsalt != handle.datum.salt() {
            return None;
        }
        Some(*block)
    }
}

//================================================================================
// Helpers
//================================================================================

/// Read the footer word that closes `context`. Any other word than
/// `expected` is an error naming which array or trailer it closed and where
/// the word sits.
fn read_footer(input: &mut Cursor<'_>, expected: u32, context: &'static str) -> Result<(), TagReadError> {
    let offset = input.position() as u64;
    let got = input.u32()?;
    if got == expected {
        return Ok(());
    }
    Err(TagReadError::UnexpectedFooter {
        context,
        offset,
        expected: expected.to_be_bytes(),
        got: got.to_be_bytes(),
    })
}

#[cfg(test)]
mod chunk_bound_tests {
    use super::*;
    use crate::io::Endian;

    /// A wrong footer names the array it closed and the offset of the word,
    /// rather than a generic signature error at offset 0.
    #[test]
    fn a_wrong_footer_names_its_array_and_offset() {
        let error = read_footer(&mut Cursor::new(&[0u8; 12], 8, Endian::Be), FOOTER_DFT, "LruvCache blocks").unwrap_err();
        assert!(
            matches!(error, TagReadError::UnexpectedFooter { context: "LruvCache blocks", offset: 8, .. }),
            "{error:?}"
        );
    }

    /// The heap of the chunks `bytes`, as a `tags` chunk holds them.
    fn heap(bytes: &[u8]) -> Result<PartitionHeap, TagReadError> {
        PartitionHeap::read(MonolithicChunk {
            signature: u32::from_be_bytes(*b"tags"),
            version: 0,
            content: Cursor::new(bytes, 0, Endian::Be),
        })
    }

    /// An `hpls` chunk that counts `count` entries and holds one, and the
    /// bytes of a next chunk.
    fn hpls(count: u32) -> Vec<u8> {
        let mut bytes = b"hpls".to_vec();
        for word in [0, 16, count, count, 0, 0] {
            bytes.extend_from_slice(&u32::to_be_bytes(word));
        }
        bytes.extend_from_slice(b"next");
        bytes.extend_from_slice(&[0; 8]);
        bytes
    }

    /// An `hpls` count larger than its chunk holds is refused at the chunk's
    /// end instead of reading the next chunk's bytes as entries.
    #[test]
    fn a_heap_entry_count_past_its_chunk_is_refused() {
        let outcome = heap(&hpls(2));
        assert!(matches!(outcome, Err(TagReadError::SizeExceedsInput { chunk: "hpls", .. })), "{outcome:?}");
        assert_eq!(heap(&hpls(1)).unwrap().entries.len(), 1);
    }

    /// The leaves are found inside their containers, whatever those say their
    /// own size is.
    #[test]
    fn a_heap_reads_the_leaves_of_its_containers() {
        let mut bytes = b"heap".to_vec();
        bytes.extend_from_slice(&[0; 8]);
        bytes.extend_from_slice(&hpls(1));
        assert_eq!(heap(&bytes).unwrap().entries.len(), 1);
    }
}
