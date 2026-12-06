//! The `.utoc` codec: the one parser and the one serializer for an IoStore
//! table of contents.
//!
//! The reader ([`IoStoreArchive`](crate::iostore::IoStoreArchive)), every
//! in-place edit and the override writer go through here, so a check made on a
//! TOC is made once, for all of them. [`Toc::parse`] owns the file's bytes and
//! records where each section lies; [`TocSections`] is the editable, owned form
//! a writer changes and turns back into bytes with [`TocSections::to_bytes`].
//!
//! Layout (all little-endian, version 8 — `ReplaceIoChunkHashWithIoHash`):
//!
//! | Section | Element | Count |
//! |---|---|---|
//! | header | 144 bytes | 1 |
//! | chunk ids | `FIoChunkId`, 12 bytes | entry count |
//! | offsets and lengths | `FIoOffsetAndLength`, 10 bytes | entry count |
//! | perfect-hash seeds | `i32` | seed count |
//! | chunks without a perfect hash | `i32` | overflow count |
//! | compression blocks | 12 bytes | block count |
//! | compression method names | fixed-width, NUL-padded | method count |
//! | signatures (signed TOCs only) | `i32` size, two signatures, block hashes | 1 |
//! | directory index | `FIoDirectoryIndexResource` | its byte size |
//! | chunk metas | 24 bytes | entry count |
//! | anything after | kept verbatim | |

use std::ops::Range;

use crate::io::Endian;
use crate::io::slice;
use crate::iostore::compat::CE_TOC_VERSION;
use crate::iostore::{FIoChunkId, IoStoreError, Result};

/// IoStore TOC magic: `-==--==--==--==-`.
pub(crate) const TOC_MAGIC: &[u8; 16] = b"-==--==--==--==-";
/// The header is a fixed 144 bytes in every version this codec reads.
pub(crate) const TOC_HEADER_SIZE: usize = 144;
/// A v8 chunk meta: a 20-byte hash, a flags byte and three bytes of padding.
pub(crate) const TOC_META_SIZE: usize = 24;
/// `FIoStoreTocCompressedBlockEntry` is 12 bytes; the header says so too.
pub(crate) const TOC_BLOCK_ENTRY_SIZE: usize = 12;
/// The lowest TOC version this codec reads. Earlier ones lay sections out
/// differently (no directory index, no partition size, no perfect hash).
pub(crate) const MIN_TOC_VERSION: u8 = CE_TOC_VERSION as u8;

/// `EIoContainerFlags::Encrypted`.
pub(crate) const FLAG_TOC_ENCRYPTED: u32 = 0x02;
/// `EIoContainerFlags::Signed`.
pub(crate) const FLAG_TOC_SIGNED: u32 = 0x04;
/// `EIoContainerFlags::Indexed`.
pub(crate) const FLAG_TOC_INDEXED: u32 = 0x08;

/// The largest value a 24-bit block field (sizes, the block size) can hold.
pub(crate) const MAX_PACKED_BLOCK_VALUE: u64 = (1 << 24) - 1;
/// The largest value a 40-bit offset or length field can hold.
pub(crate) const MAX_PACKED_OFFSET: u64 = (1 << 40) - 1;

/// Header field offsets.
mod field {
    pub(super) const VERSION: usize = 16;
    pub(super) const HEADER_SIZE: usize = 20;
    pub(super) const ENTRY_COUNT: usize = 24;
    pub(super) const BLOCK_COUNT: usize = 28;
    pub(super) const BLOCK_ENTRY_SIZE: usize = 32;
    pub(super) const METHOD_COUNT: usize = 36;
    pub(super) const METHOD_NAME_LEN: usize = 40;
    pub(super) const BLOCK_SIZE: usize = 44;
    pub(super) const DIRECTORY_SIZE: usize = 48;
    pub(super) const PARTITION_COUNT: usize = 52;
    pub(super) const CONTAINER_ID: usize = 56;
    pub(super) const FLAGS: usize = 80;
    pub(super) const SEED_COUNT: usize = 84;
    pub(super) const PARTITION_SIZE: usize = 88;
    pub(super) const OVERFLOW_COUNT: usize = 96;
}

/// One compression-block entry, unpacked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TocBlock {
    /// Physical byte offset into the partition (`.ucas`).
    pub(crate) offset: u64,
    /// Compressed (on-disk) size.
    pub(crate) comp_size: u32,
    /// Uncompressed size.
    pub(crate) raw_size: u32,
    /// 0 = stored uncompressed; else a 1-based index into the method names.
    pub(crate) method: u8,
}

/// A parsed `.utoc`: the file's bytes, and where each section lies in them.
///
/// Every count and size in the header is the file's word, so [`Toc::parse`]
/// checks that each section fits inside the file before recording it; the
/// accessors index only inside those ranges.
pub(crate) struct Toc {
    bytes: Vec<u8>,
    entry_count: u32,
    block_count: u32,
    block_size: u64,
    container_id: u64,
    partition_size: u64,
    method_name_len: usize,
    chunk_ids: Range<usize>,
    offset_lengths: Range<usize>,
    seeds: Range<usize>,
    overflow: Range<usize>,
    blocks: Range<usize>,
    methods: Range<usize>,
    signatures: Range<usize>,
    directory_index: Range<usize>,
    metas: Range<usize>,
}

impl Toc {
    /// Parse a `.utoc`, taking ownership of its bytes.
    ///
    /// Refuses what no reader can address: a bad magic, a version before
    /// [`MIN_TOC_VERSION`], a header or block-entry size other than the fixed
    /// ones, a block size of zero or past 24 bits (every chunk read divides by
    /// it), an encrypted or multi-partition container, and any section that
    /// does not fit inside the file. A signed TOC is accepted here; the
    /// in-place editors refuse it through [`Toc::parse_editable`].
    pub(crate) fn parse(bytes: Vec<u8>) -> Result<Self> {
        Self::parse_with(bytes, false)
    }

    /// [`Toc::parse`], additionally refusing a TOC an in-place edit cannot
    /// rewrite faithfully: any version other than the one this crate writes,
    /// or a signed one (its signatures and block hashes cannot be kept true
    /// once blocks are spliced in). Both are refused before the sections are
    /// walked, so a signed flag set on a TOC with no signature section says
    /// "signed", not "truncated".
    pub(crate) fn parse_editable(bytes: Vec<u8>) -> Result<Self> {
        Self::parse_with(bytes, true)
    }

    fn parse_with(bytes: Vec<u8>, editable: bool) -> Result<Self> {
        if bytes.len() < TOC_HEADER_SIZE || slice::bytes(&bytes, 0, 16) != Ok(&TOC_MAGIC[..]) {
            return Err(IoStoreError::BadMagic);
        }
        // The header is all there, so these reads are in bounds; they are
        // checked all the same.
        let header = |_| IoStoreError::Truncated("TOC header");
        let version = slice::u8_at(&bytes, field::VERSION).map_err(header)?;
        if version < MIN_TOC_VERSION || (editable && version != CE_TOC_VERSION as u8) {
            return Err(IoStoreError::UnsupportedVersion(version));
        }
        let u32_at = |offset: usize| slice::u32_at(&bytes, offset, Endian::Le).map_err(header);
        let u64_at = |offset: usize| slice::u64_at(&bytes, offset, Endian::Le).map_err(header);

        if u32_at(field::HEADER_SIZE)? as usize != TOC_HEADER_SIZE {
            return Err(IoStoreError::Truncated("unsupported TOC header size"));
        }
        let entry_count = u32_at(field::ENTRY_COUNT)?;
        let block_count = u32_at(field::BLOCK_COUNT)?;
        if u32_at(field::BLOCK_ENTRY_SIZE)? as usize != TOC_BLOCK_ENTRY_SIZE {
            return Err(IoStoreError::Truncated("unsupported compressed-block entry size"));
        }
        let method_count = u32_at(field::METHOD_COUNT)? as usize;
        let method_name_len = u32_at(field::METHOD_NAME_LEN)? as usize;
        let block_size = u32_at(field::BLOCK_SIZE)? as u64;
        if block_size == 0 || block_size > MAX_PACKED_BLOCK_VALUE {
            return Err(IoStoreError::Truncated("unsupported compression block size"));
        }
        let directory_size = u32_at(field::DIRECTORY_SIZE)? as usize;
        let partition_count = u32_at(field::PARTITION_COUNT)?;
        let container_id = u64_at(field::CONTAINER_ID)?;
        let flags = u32_at(field::FLAGS)?;
        let seed_count = u32_at(field::SEED_COUNT)? as usize;
        let partition_size = u64_at(field::PARTITION_SIZE)?;
        let overflow_count = u32_at(field::OVERFLOW_COUNT)? as usize;
        if partition_count != 1 {
            return Err(IoStoreError::MultiPartition(partition_count));
        }
        if flags & FLAG_TOC_ENCRYPTED != 0 {
            return Err(IoStoreError::Encrypted);
        }
        if editable && flags & FLAG_TOC_SIGNED != 0 {
            return Err(IoStoreError::Package(
                "signed TOCs are unsupported for in-place duplication",
            ));
        }

        // Walk the sections in serialized order, each one checked to end
        // inside the file: the counts are untrusted, and an unchecked sum can
        // wrap past a bounds check in a release build.
        let total = bytes.len();
        let mut at = TOC_HEADER_SIZE;
        let mut section = |count: usize, size: usize, what: &'static str| -> Result<Range<usize>> {
            let end = count
                .checked_mul(size)
                .and_then(|len| at.checked_add(len))
                .filter(|&end| end <= total)
                .ok_or(IoStoreError::Truncated(what))?;
            let range = at..end;
            at = end;
            Ok(range)
        };
        let chunk_ids = section(entry_count as usize, 12, "chunk ids")?;
        let offset_lengths = section(entry_count as usize, 10, "offsets and lengths")?;
        let seeds = section(seed_count, 4, "perfect-hash seeds")?;
        let overflow = section(overflow_count, 4, "chunks without perfect hash")?;
        let blocks = section(block_count as usize, TOC_BLOCK_ENTRY_SIZE, "compression blocks")?;
        let methods = section(method_count, method_name_len, "compression method names")?;
        let signatures = if flags & FLAG_TOC_SIGNED != 0 {
            // i32 hash size, TOC signature, block signature, then one
            // 20-byte FSHAHash per compression block.
            let size_at = section(1, 4, "signature header")?;
            let raw = slice::i32_at(&bytes, size_at.start, Endian::Le)
                .map_err(|_| IoStoreError::Truncated("signature header"))?;
            let hash_size = usize::try_from(raw)
                .map_err(|_| IoStoreError::Truncated("negative signature hash size"))?;
            section(hash_size, 2, "signatures")?;
            let hashes = section(block_count as usize, 20, "block hashes")?;
            size_at.start..hashes.end
        } else {
            section(0, 0, "signatures")?
        };
        let directory_index = section(1, directory_size, "directory index")?;
        let metas = section(entry_count as usize, TOC_META_SIZE, "TOC metadata")?;

        Ok(Self {
            bytes,
            entry_count,
            block_count,
            block_size,
            container_id,
            partition_size,
            method_name_len,
            chunk_ids,
            offset_lengths,
            seeds,
            overflow,
            blocks,
            methods,
            signatures,
            directory_index,
            metas,
        })
    }

    /// The exact bytes this TOC was parsed from.
    pub(crate) fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub(crate) fn entry_count(&self) -> u32 {
        self.entry_count
    }

    pub(crate) fn block_count(&self) -> u32 {
        self.block_count
    }

    pub(crate) fn block_size(&self) -> u64 {
        self.block_size
    }

    pub(crate) fn container_id(&self) -> u64 {
        self.container_id
    }

    pub(crate) fn partition_size(&self) -> u64 {
        self.partition_size
    }

    /// Whether the TOC carries a serialized directory index.
    pub(crate) fn has_directory_index(&self) -> bool {
        !self.directory_index.is_empty()
    }

    /// The bytes of one section. Every range was checked against the TOC's
    /// length when it was parsed, so the empty fallback is never taken.
    fn section(&self, range: &std::ops::Range<usize>) -> &[u8] {
        self.bytes.get(range.clone()).unwrap_or_default()
    }

    /// The chunk-id array, one 12-byte slot per chunk.
    pub(crate) fn chunk_id_slots(&self) -> &[[u8; 12]] {
        self.section(&self.chunk_ids).as_chunks::<12>().0
    }

    /// The chunk id at `index`, or `None` past the end of the array.
    pub(crate) fn chunk_id(&self, index: u32) -> Option<FIoChunkId> {
        self.chunk_id_slots().get(index as usize).copied().map(FIoChunkId)
    }

    /// Every chunk id, in slot order.
    pub(crate) fn chunk_ids(&self) -> impl ExactSizeIterator<Item = FIoChunkId> + '_ {
        self.chunk_id_slots().iter().copied().map(FIoChunkId)
    }

    /// The slot holding `id` (linear scan; the first, if it repeats).
    pub(crate) fn chunk_index_of(&self, id: &FIoChunkId) -> Option<u32> {
        self.chunk_id_slots()
            .iter()
            .position(|slot| *slot == id.0)
            .map(|index| index as u32)
    }

    /// The raw `FIoOffsetAndLength` entries.
    pub(crate) fn offset_length_slots(&self) -> &[[u8; 10]] {
        self.section(&self.offset_lengths).as_chunks::<10>().0
    }

    /// `(offset, length)` for a chunk (two 5-byte big-endian fields).
    pub(crate) fn offset_length(&self, index: u32) -> Option<(u64, u64)> {
        let raw = self.offset_length_slots().get(index as usize)?;
        Some((be40(&raw[0..5]), be40(&raw[5..10])))
    }

    pub(crate) fn perfect_hash_seeds(&self) -> &[u8] {
        self.section(&self.seeds)
    }

    /// The chunks-without-perfect-hash section, raw.
    pub(crate) fn overflow_bytes(&self) -> &[u8] {
        self.section(&self.overflow)
    }

    /// The raw compression-block entries.
    pub(crate) fn block_slots(&self) -> &[[u8; 12]] {
        self.section(&self.blocks).as_chunks::<12>().0
    }

    /// A compression-block entry, unpacked, or `None` past the table.
    pub(crate) fn block(&self, index: usize) -> Option<TocBlock> {
        let raw = self.block_slots().get(index)?;
        let packed = slice::u64_at(raw, 0, Endian::Le).ok()?;
        let sizes = slice::u32_at(raw, 8, Endian::Le).ok()?;
        Some(TocBlock {
            offset: packed & MAX_PACKED_OFFSET,
            comp_size: ((packed >> 40) & MAX_PACKED_BLOCK_VALUE) as u32,
            raw_size: sizes & MAX_PACKED_BLOCK_VALUE as u32,
            method: (sizes >> 24) as u8,
        })
    }

    /// The compression-method name section, raw.
    pub(crate) fn compression_methods_raw(&self) -> &[u8] {
        self.section(&self.methods)
    }

    /// The compression method names, NUL padding stripped. A block's method
    /// is a 1-based index into these, 0 meaning stored.
    pub(crate) fn compression_method_names(&self) -> Vec<String> {
        if self.method_name_len == 0 {
            return Vec::new();
        }
        self.compression_methods_raw()
            .chunks_exact(self.method_name_len)
            .map(|raw| {
                let text = raw.split(|&b| b == 0).next().unwrap_or_default();
                String::from_utf8_lossy(text).into_owned()
            })
            .collect()
    }

    /// The serialized directory index (empty when the TOC has none).
    pub(crate) fn directory_index(&self) -> &[u8] {
        self.section(&self.directory_index)
    }

    /// The raw chunk metas.
    pub(crate) fn meta_slots(&self) -> &[[u8; TOC_META_SIZE]] {
        self.section(&self.metas).as_chunks::<TOC_META_SIZE>().0
    }

    /// Whatever follows the metas, kept verbatim.
    pub(crate) fn trailing(&self) -> &[u8] {
        self.bytes.get(self.metas.end..).unwrap_or_default()
    }

    /// An owned, editable copy of every section.
    pub(crate) fn sections(&self) -> TocSections {
        let header = self.bytes.first_chunk::<TOC_HEADER_SIZE>().copied().unwrap_or([0; TOC_HEADER_SIZE]);
        TocSections {
            header,
            chunk_ids: self.chunk_ids().collect(),
            offset_lengths: self.offset_length_slots().to_vec(),
            perfect_hash_seeds: self.perfect_hash_seeds().to_vec(),
            overflow: self.overflow_bytes().to_vec(),
            blocks: self.block_slots().to_vec(),
            compression_methods: self.compression_methods_raw().to_vec(),
            signatures: self.section(&self.signatures).to_vec(),
            directory_index: self.directory_index().to_vec(),
            metas: self.meta_slots().to_vec(),
            trailing: self.trailing().to_vec(),
        }
    }

    /// Serialize this TOC again. Identical to [`Toc::bytes`] for anything
    /// [`Toc::parse`] accepts; the round-trip tests hold it to that.
    #[cfg(test)]
    pub(crate) fn serialize(&self) -> Result<Vec<u8>> {
        self.sections().to_bytes()
    }
}

/// Every section of a TOC as owned, editable values — what a writer changes.
///
/// [`TocSections::to_bytes`] rewrites the header's counts from the vectors, so
/// a section cannot change length without its count following it.
pub(crate) struct TocSections {
    /// The 144-byte header. Counts in it are rewritten on serialization.
    pub(crate) header: [u8; TOC_HEADER_SIZE],
    pub(crate) chunk_ids: Vec<FIoChunkId>,
    pub(crate) offset_lengths: Vec<[u8; 10]>,
    pub(crate) perfect_hash_seeds: Vec<u8>,
    /// The chunks-without-perfect-hash section, raw `i32`s.
    pub(crate) overflow: Vec<u8>,
    pub(crate) blocks: Vec<[u8; 12]>,
    pub(crate) compression_methods: Vec<u8>,
    /// A signed TOC's hash size, signatures and block hashes, raw. Empty for
    /// an unsigned one.
    pub(crate) signatures: Vec<u8>,
    pub(crate) directory_index: Vec<u8>,
    pub(crate) metas: Vec<[u8; TOC_META_SIZE]>,
    pub(crate) trailing: Vec<u8>,
}

impl TocSections {
    /// An empty version-8, unencrypted, single-partition, `Indexed` TOC with
    /// no compression methods, no directory index and an unbounded partition:
    /// the shape an override container has.
    pub(crate) fn new(container_id: u64, block_size: u32) -> Self {
        let mut header = [0u8; TOC_HEADER_SIZE];
        header[..16].copy_from_slice(TOC_MAGIC);
        header[field::VERSION] = CE_TOC_VERSION as u8;
        let mut put = |offset: usize, value: &[u8]| {
            if let Some(field) = header.get_mut(offset..offset + value.len()) {
                field.copy_from_slice(value);
            }
        };
        put(field::HEADER_SIZE, &(TOC_HEADER_SIZE as u32).to_le_bytes());
        put(field::BLOCK_ENTRY_SIZE, &(TOC_BLOCK_ENTRY_SIZE as u32).to_le_bytes());
        put(field::METHOD_NAME_LEN, &32u32.to_le_bytes());
        put(field::BLOCK_SIZE, &block_size.to_le_bytes());
        put(field::PARTITION_COUNT, &1u32.to_le_bytes());
        put(field::CONTAINER_ID, &container_id.to_le_bytes());
        put(field::FLAGS, &FLAG_TOC_INDEXED.to_le_bytes());
        put(field::PARTITION_SIZE, &u64::MAX.to_le_bytes());
        Self {
            header,
            chunk_ids: Vec::new(),
            offset_lengths: Vec::new(),
            perfect_hash_seeds: Vec::new(),
            overflow: Vec::new(),
            blocks: Vec::new(),
            compression_methods: Vec::new(),
            signatures: Vec::new(),
            directory_index: Vec::new(),
            metas: Vec::new(),
            trailing: Vec::new(),
        }
    }

    /// Serialize, rewriting the entry, block, directory-size, seed and
    /// overflow counts from the sections. Refuses sections whose lengths
    /// disagree (one chunk id, offset and meta per chunk) or overflow a count.
    pub(crate) fn to_bytes(&self) -> Result<Vec<u8>> {
        let entry_count = self.chunk_ids.len();
        if self.offset_lengths.len() != entry_count || self.metas.len() != entry_count {
            return Err(IoStoreError::Package(
                "TOC chunk ids, offsets and metas disagree on the chunk count",
            ));
        }
        if !self.perfect_hash_seeds.len().is_multiple_of(4) || !self.overflow.len().is_multiple_of(4) {
            return Err(IoStoreError::Package("TOC hash sections are not whole i32s"));
        }
        let count = |value: usize, what: &'static str| {
            u32::try_from(value).map_err(|_| IoStoreError::Truncated(what))
        };
        let mut header = self.header;
        let mut put = |offset: usize, value: u32| {
            if let Some(field) = header.get_mut(offset..offset + 4) {
                field.copy_from_slice(&value.to_le_bytes());
            }
        };
        put(field::ENTRY_COUNT, count(entry_count, "TOC chunk count overflow")?);
        put(field::BLOCK_COUNT, count(self.blocks.len(), "TOC block count overflow")?);
        put(field::DIRECTORY_SIZE, count(self.directory_index.len(), "directory index is too large")?);
        put(field::SEED_COUNT, count(self.perfect_hash_seeds.len() / 4, "TOC seed count overflow")?);
        put(field::OVERFLOW_COUNT, count(self.overflow.len() / 4, "TOC overflow count overflow")?);

        let mut out = Vec::with_capacity(
            TOC_HEADER_SIZE
                + entry_count * (12 + 10 + TOC_META_SIZE)
                + self.perfect_hash_seeds.len()
                + self.overflow.len()
                + self.blocks.len() * TOC_BLOCK_ENTRY_SIZE
                + self.compression_methods.len()
                + self.signatures.len()
                + self.directory_index.len()
                + self.trailing.len(),
        );
        out.extend_from_slice(&header);
        for id in &self.chunk_ids {
            out.extend_from_slice(id.bytes());
        }
        out.extend(self.offset_lengths.iter().flatten());
        out.extend_from_slice(&self.perfect_hash_seeds);
        out.extend_from_slice(&self.overflow);
        out.extend(self.blocks.iter().flatten());
        out.extend_from_slice(&self.compression_methods);
        out.extend_from_slice(&self.signatures);
        out.extend_from_slice(&self.directory_index);
        out.extend(self.metas.iter().flatten());
        out.extend_from_slice(&self.trailing);
        Ok(out)
    }
}

/// `FIoOffsetAndLength`: 5-byte big-endian offset + 5-byte big-endian length.
pub(crate) fn encode_offset_length(offset: u64, length: u64) -> [u8; 10] {
    let mut b = [0u8; 10];
    b[0..5].copy_from_slice(&offset.to_be_bytes()[3..8]);
    b[5..10].copy_from_slice(&length.to_be_bytes()[3..8]);
    b
}

/// `FIoStoreTocCompressedBlockEntry`: u64 { offset:40, compressed_size:24 } +
/// u32 { uncompressed_size:24, method:8 }, little-endian.
pub(crate) fn encode_block(offset: u64, comp_size: u32, raw_size: u32, method: u8) -> [u8; 12] {
    let v = (offset & MAX_PACKED_OFFSET) | (((comp_size as u64) & MAX_PACKED_BLOCK_VALUE) << 40);
    let u = (raw_size & MAX_PACKED_BLOCK_VALUE as u32) | ((method as u32) << 24);
    let mut b = [0u8; 12];
    b[0..8].copy_from_slice(&v.to_le_bytes());
    b[8..12].copy_from_slice(&u.to_le_bytes());
    b
}

/// The fixed header of an open `.utoc`, read from the file's start alone; [`IoStoreError::BadMagic`] when it is not a TOC.
fn read_toc_header(file: &mut std::fs::File) -> Result<[u8; TOC_HEADER_SIZE]> {
    let mut header = [0u8; TOC_HEADER_SIZE];
    std::io::Read::read_exact(file, &mut header).map_err(IoStoreError::Io)?;
    if header.first_chunk::<16>() != Some(TOC_MAGIC) {
        return Err(IoStoreError::BadMagic);
    }
    Ok(header)
}

/// How many chunks the `.utoc` at `path` holds, reading only its header.
///
/// For a caller that has to look at many TOCs (an app's scan of the backups
/// beside a container) without parsing each one whole; nothing past the
/// magic is checked.
pub fn toc_entry_count(path: &std::path::Path) -> Result<u32> {
    let mut file = std::fs::File::open(path).map_err(IoStoreError::Io)?;
    let header = read_toc_header(&mut file)?;
    slice::u32_at(&header, field::ENTRY_COUNT, Endian::Le).map_err(|_| IoStoreError::Truncated("TOC header"))
}

/// Every chunk id in the `.utoc` at `path`, as its raw 12 bytes and in TOC
/// order, reading only the header and the chunk-id array that follows it.
/// A retired id is returned as stored: type
/// [`EIoChunkType::Invalid`](crate::iostore::EIoChunkType::Invalid) in byte
/// 11, the original type in byte 10.
pub fn toc_chunk_ids(path: &std::path::Path) -> Result<Vec<[u8; 12]>> {
    let mut file = std::fs::File::open(path).map_err(IoStoreError::Io)?;
    let header = read_toc_header(&mut file)?;
    let count = slice::u32_at(&header, field::ENTRY_COUNT, Endian::Le)
        .map_err(|_| IoStoreError::Truncated("TOC header"))? as usize;
    let length = count.checked_mul(12).ok_or(IoStoreError::Truncated("chunk ids"))?;
    let mut bytes = vec![0u8; length];
    std::io::Read::read_exact(&mut file, &mut bytes).map_err(|_| IoStoreError::Truncated("chunk ids"))?;
    Ok(bytes.as_chunks::<12>().0.to_vec())
}

/// Read a 40-bit big-endian integer from a 5-byte slice.
fn be40(b: &[u8]) -> u64 {
    b.iter().fold(0u64, |value, &byte| value << 8 | byte as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id(byte: u8) -> FIoChunkId {
        FIoChunkId([byte; 12])
    }

    /// Two chunks, three blocks, a seed and an overflow entry, method names,
    /// a directory index and trailing bytes: every section non-empty.
    fn every_section() -> TocSections {
        let mut toc = TocSections::new(0xfeed, 0x10000);
        toc.header[field::METHOD_COUNT..field::METHOD_COUNT + 4].copy_from_slice(&1u32.to_le_bytes());
        toc.chunk_ids = vec![id(1), id(2)];
        toc.offset_lengths = vec![encode_offset_length(0, 70_000), encode_offset_length(0x20000, 10)];
        toc.perfect_hash_seeds = 7i32.to_le_bytes().to_vec();
        toc.overflow = 1i32.to_le_bytes().to_vec();
        toc.blocks = vec![
            encode_block(0, 0x10000, 0x10000, 0),
            encode_block(0x10000, 4464, 4464, 0),
            encode_block(0x11170, 10, 10, 0),
        ];
        let mut name = b"Oodle".to_vec();
        name.resize(32, 0);
        toc.compression_methods = name;
        toc.directory_index = vec![0xAB; 37];
        toc.metas = vec![[3; TOC_META_SIZE], [4; TOC_META_SIZE]];
        toc.trailing = vec![0xEE; 5];
        toc
    }

    /// The header-only readers give what a whole parse gives, and refuse a
    /// file that is not a TOC.
    #[test]
    fn the_header_only_readers_agree_with_a_whole_parse() {
        let dir = std::env::temp_dir().join(format!("blam-tags-toc-header-readers-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("a.utoc");
        std::fs::write(&path, every_section().to_bytes().expect("serialize")).expect("write");
        assert_eq!(toc_entry_count(&path).expect("count"), 2);
        assert_eq!(toc_chunk_ids(&path).expect("ids"), [[1u8; 12], [2u8; 12]]);

        let not_a_toc = dir.join("b.utoc");
        std::fs::write(&not_a_toc, [0u8; TOC_HEADER_SIZE + 24]).expect("write");
        assert!(matches!(toc_entry_count(&not_a_toc), Err(IoStoreError::BadMagic)));
        assert!(matches!(toc_chunk_ids(&not_a_toc), Err(IoStoreError::BadMagic)));

        // A header that promises more ids than the file holds.
        let mut short = every_section().to_bytes().expect("serialize");
        short.truncate(TOC_HEADER_SIZE + 12);
        std::fs::write(&path, short).expect("write");
        assert_eq!(toc_entry_count(&path).expect("the header alone is enough"), 2);
        assert!(toc_chunk_ids(&path).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_toc_with_every_section_serializes_back_to_its_own_bytes() {
        let bytes = every_section().to_bytes().expect("serialize");
        let toc = Toc::parse(bytes.clone()).expect("parse");
        assert_eq!(toc.serialize().expect("serialize again"), bytes);
        assert_eq!(toc.entry_count(), 2);
        assert_eq!(toc.block_count(), 3);
        assert_eq!(toc.chunk_index_of(&id(2)), Some(1));
        assert_eq!(toc.chunk_index_of(&id(9)), None);
        assert_eq!(toc.offset_length(0), Some((0, 70_000)));
        assert_eq!(toc.offset_length(2), None);
        assert_eq!(toc.block(2).map(|block| block.raw_size), Some(10));
        assert_eq!(toc.block(3), None);
        assert_eq!(toc.compression_method_names(), ["Oodle"]);
        assert_eq!(toc.directory_index(), &[0xAB; 37]);
        assert_eq!(toc.trailing(), &[0xEE; 5]);
    }

    /// A signed TOC keeps its signature section between the method names and
    /// the directory index. The reader accepts one; the round trip keeps it.
    #[test]
    fn a_signed_toc_round_trips_and_only_the_editors_refuse_it() {
        let mut sections = every_section();
        let flags = FLAG_TOC_INDEXED | FLAG_TOC_SIGNED;
        sections.header[field::FLAGS..field::FLAGS + 4].copy_from_slice(&flags.to_le_bytes());
        let mut signatures = 4i32.to_le_bytes().to_vec();
        signatures.extend_from_slice(&[0x51; 8]); // two 4-byte signatures
        signatures.extend_from_slice(&[0x52; 3 * 20]); // one hash per block
        sections.signatures = signatures;
        let bytes = sections.to_bytes().expect("serialize");

        let toc = Toc::parse(bytes.clone()).expect("the reader accepts a signed TOC");
        assert_eq!(toc.serialize().expect("serialize again"), bytes);
        assert_eq!(toc.directory_index(), &[0xAB; 37], "the signature section was mis-sized");
        assert!(matches!(
            Toc::parse_editable(bytes),
            Err(IoStoreError::Package(message)) if message.contains("signed")
        ));
    }

    /// The disagreeing case: an edited section must change the bytes, and the
    /// header's count must follow the section rather than keep the old value.
    #[test]
    fn an_edited_section_changes_the_bytes_and_its_count_follows() {
        let original = every_section().to_bytes().expect("serialize");
        let mut sections = Toc::parse(original.clone()).expect("parse").sections();
        sections.chunk_ids.push(id(3));
        sections.offset_lengths.push([0; 10]);
        sections.metas.push([0; TOC_META_SIZE]);
        sections.perfect_hash_seeds.clear();
        let edited = sections.to_bytes().expect("serialize edit");
        assert_ne!(edited, original);
        let reparsed = Toc::parse(edited).expect("parse edit");
        assert_eq!(reparsed.entry_count(), 3);
        assert!(reparsed.perfect_hash_seeds().is_empty());
        assert_eq!(reparsed.chunk_id(2), Some(id(3)));

        sections.metas.pop();
        assert!(sections.to_bytes().is_err(), "a chunk without a meta was serialized");
    }

    /// Every malformed header the in-place overwrite used to mis-walk, fed to
    /// the one parser. Each is an error, not a panic, a wrap or a loop.
    #[test]
    fn malformed_tocs_are_refused() {
        let good = every_section().to_bytes().expect("serialize");
        let with = |offset: usize, value: u32| {
            let mut bytes = good.clone();
            bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
            bytes
        };
        let signed_negative = {
            let mut sections = every_section();
            let flags = FLAG_TOC_SIGNED;
            sections.header[field::FLAGS..field::FLAGS + 4].copy_from_slice(&flags.to_le_bytes());
            sections.signatures = (-1i32).to_le_bytes().to_vec();
            sections.to_bytes().expect("serialize")
        };
        for (what, bytes) in [
            ("block size 0", with(field::BLOCK_SIZE, 0)),
            ("block size past 24 bits", with(field::BLOCK_SIZE, 1 << 24)),
            ("header size", with(field::HEADER_SIZE, 128)),
            ("block entry size", with(field::BLOCK_ENTRY_SIZE, 8)),
            ("entry count", with(field::ENTRY_COUNT, u32::MAX)),
            ("method table", with(field::METHOD_NAME_LEN, u32::MAX)),
            ("truncated meta", good[..good.len() - 5 - 1].to_vec()),
            ("negative signature size", signed_negative),
            ("bad magic", good[1..].to_vec()),
        ] {
            assert!(Toc::parse(bytes).is_err(), "{what} was accepted");
        }
    }

    /// A bounded, deterministic fuzz of the one parser: every single-byte
    /// change to the header and to each section boundary, every truncation,
    /// and a run of pseudo-random header words. None may panic, and whatever
    /// is accepted must serialize back to exactly its own bytes: the property
    /// the codec exists for, over inputs nobody wrote by hand.
    #[test]
    fn mutated_tocs_never_panic_and_accepted_ones_round_trip() {
        let mut signed = every_section();
        let flags = FLAG_TOC_INDEXED | FLAG_TOC_SIGNED;
        signed.header[field::FLAGS..field::FLAGS + 4].copy_from_slice(&flags.to_le_bytes());
        signed.signatures = [2i32.to_le_bytes().as_slice(), &[0x51; 4], &[0x52; 60]].concat();
        let seeds = [every_section().to_bytes().unwrap(), signed.to_bytes().unwrap()];

        let mut accepted = 0usize;
        let mut check = |bytes: Vec<u8>| {
            let original = bytes.clone();
            if let Ok(toc) = Toc::parse(bytes) {
                accepted += 1;
                assert_eq!(toc.serialize().expect("an accepted TOC serializes"), original);
                for index in 0..toc.entry_count() {
                    let _ = (toc.chunk_id(index), toc.offset_length(index));
                }
                let _ = (toc.compression_method_names(), toc.block(0), toc.sections());
            }
        };
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for seed in &seeds {
            for at in 0..seed.len() {
                for value in [0x00, 0x01, 0x7F, 0x80, 0xFF] {
                    let mut bytes = seed.clone();
                    bytes[at] = value;
                    check(bytes);
                }
            }
            for len in 0..seed.len() {
                check(seed[..len].to_vec());
            }
            for _ in 0..2000 {
                let mut bytes = seed.clone();
                let word = (next() as usize % (TOC_HEADER_SIZE / 4)) * 4;
                bytes[word..word + 4].copy_from_slice(&(next() as u32).to_le_bytes());
                check(bytes);
            }
        }
        assert!(accepted > 0, "the fuzz accepted nothing, so it checked no round trip");
    }
}
