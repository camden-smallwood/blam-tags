//! The `.utoc` model: parsing a TOC and planning an append to it.

use crate::iostore::{Entry, FIoChunkId, IoStoreError, Result};
use super::directory_index::serialize_directory_index;
use super::override_writer::{encode_block, encode_offset_length};

pub(super) const TOC_MAGIC_BYTES: &[u8; 16] = b"-==--==--==--==-";
pub(super) const FLAG_TOC_ENCRYPTED: u32 = 0x02;
pub(super) const FLAG_TOC_SIGNED: u32 = 0x04;
pub(super) const TOC_HEADER_SIZE: usize = 144;
pub(super) const TOC_META_SIZE: usize = 24;
const MAX_PACKED_BLOCK_VALUE: u64 = (1 << 24) - 1;
const MAX_PACKED_OFFSET: u64 = (1 << 40) - 1;

pub(super) struct ParsedToc {
    pub(super) original: Vec<u8>,
    pub(super) entry_count: u32,
    pub(super) block_count: u32,
    pub(super) block_size: u64,
    pub(super) directory_index_size: usize,
    pub(super) container_id: u64,
    pub(super) partition_size: u64,
    pub(super) chunk_ids: Vec<FIoChunkId>,
    pub(super) offset_lengths: Vec<[u8; 10]>,
    pub(super) perfect_hash_seeds: Vec<u8>,
    pub(super) chunks_without_perfect_hash: Vec<u8>,
    pub(super) blocks: Vec<[u8; 12]>,
    pub(super) compression_methods: Vec<u8>,
    pub(super) directory_index: Vec<u8>,
    pub(super) metas: Vec<[u8; TOC_META_SIZE]>,
    pub(super) trailing: Vec<u8>,
}

pub(super) struct TocAppendItem {
    pub(super) chunk_index: u32,
    pub(super) id: FIoChunkId,
    pub(super) bytes: Vec<u8>,
    path: Option<String>,
}

pub(super) struct NewTocChunk {
    pub(super) id: FIoChunkId,
    pub(super) bytes: Vec<u8>,
    pub(super) path: Option<String>,
}

pub(super) struct ExistingTocReplacement {
    pub(super) chunk_index: u32,
    pub(super) bytes: Vec<u8>,
}

/// A chunk slot retired in place: zero-length payload, retired id, and — this is
/// the point — the index itself stays occupied.
///
/// Removing the slot outright is not an option. A TOC's perfect hash resolves
/// `slot = Hash(seed, id) % entry_count` and then verifies `ChunkIds[slot] == id`,
/// so both the entry count and every chunk's position are part of the mapping.
/// Compacting the arrays would move unrelated chunks — the game's own — off the
/// slots their seeds point at.
pub(super) struct TocTombstone {
    pub(super) chunk_index: u32,
}

pub(super) struct TocAppendPlan {
    pub(super) items: Vec<TocAppendItem>,
    pub(super) new_chunk_indices: Vec<u32>,
    pub(super) retired_chunk_indices: Vec<u32>,
    /// Whether this plan discarded a perfect-hash table the source TOC had.
    pub(super) dropped_perfect_hash: bool,
    pub(super) new_toc: Vec<u8>,
}

/// `EIoChunkType::Invalid`. Nothing constructs a chunk id with this type —
/// [`make_chunk_id`] is only ever called with export-bundle, bulk-data, or
/// container-header — so a retired id can never be resolved, and can never
/// collide with a live chunk or with a later re-creation of the same package.
pub(super) const RETIRED_CHUNK_TYPE: u8 = 0;

/// Retire a chunk id in place, stashing the original type in the pad byte so a
/// retired slot still says what it used to be.
pub(super) fn retire_chunk_id(id: FIoChunkId) -> FIoChunkId {
    let mut bytes = id.0;
    bytes[10] = bytes[11];
    bytes[11] = RETIRED_CHUNK_TYPE;
    FIoChunkId(bytes)
}

/// Read the chunks-without-perfect-hash section as the index list it is.
pub(super) fn toc_overflow_indices(bytes: &[u8]) -> Result<Vec<i32>> {
    if !bytes.len().is_multiple_of(4) {
        return Err(IoStoreError::Truncated(
            "chunks-without-perfect-hash section is not aligned",
        ));
    }
    Ok(bytes
        .as_chunks::<4>().0.iter()
        .map(|raw| i32::from_le_bytes(*raw))
        .collect())
}

pub(super) fn parse_toc(bytes: &[u8]) -> Result<ParsedToc> {
    if bytes.len() < TOC_HEADER_SIZE || &bytes[..16] != TOC_MAGIC_BYTES {
        return Err(IoStoreError::BadMagic);
    }
    if bytes[16] != 8 {
        return Err(IoStoreError::UnsupportedVersion(bytes[16]));
    }
    if toc_u32(bytes, 20)? as usize != TOC_HEADER_SIZE {
        return Err(IoStoreError::Truncated("unsupported TOC header size"));
    }

    let entry_count = toc_u32(bytes, 24)?;
    let block_count = toc_u32(bytes, 28)?;
    if toc_u32(bytes, 32)? != 12 {
        return Err(IoStoreError::Truncated(
            "unsupported compressed-block entry size",
        ));
    }
    let compression_method_count = toc_u32(bytes, 36)? as usize;
    let compression_method_len = toc_u32(bytes, 40)? as usize;
    let block_size = toc_u32(bytes, 44)? as u64;
    if block_size == 0 || block_size > MAX_PACKED_BLOCK_VALUE {
        return Err(IoStoreError::Truncated(
            "unsupported compression block size",
        ));
    }
    let directory_index_size = toc_u32(bytes, 48)? as usize;
    let partition_count = toc_u32(bytes, 52)?;
    if partition_count != 1 {
        return Err(IoStoreError::MultiPartition(partition_count));
    }
    let container_id = toc_u64(bytes, 56)?;
    let flags = toc_u32(bytes, 80)?;
    if flags & FLAG_TOC_ENCRYPTED != 0 {
        return Err(IoStoreError::Encrypted);
    }
    if flags & FLAG_TOC_SIGNED != 0 {
        return Err(IoStoreError::Package(
            "signed TOCs are unsupported for in-place duplication",
        ));
    }
    let seed_count = toc_u32(bytes, 84)? as usize;
    let partition_size = toc_u64(bytes, 88)?;
    let without_hash_count = toc_u32(bytes, 96)? as usize;

    let chunkid_off = TOC_HEADER_SIZE;
    let offlen_off = checked_toc_end(chunkid_off, entry_count as usize, 12, bytes.len())?;
    let seeds_off = checked_toc_end(offlen_off, entry_count as usize, 10, bytes.len())?;
    let without_hash_off = checked_toc_end(seeds_off, seed_count, 4, bytes.len())?;
    let block_off = checked_toc_end(without_hash_off, without_hash_count, 4, bytes.len())?;
    let methods_off = checked_toc_end(block_off, block_count as usize, 12, bytes.len())?;
    let directory_off = checked_toc_end(
        methods_off,
        compression_method_count,
        compression_method_len,
        bytes.len(),
    )?;
    let directory_end = directory_off
        .checked_add(directory_index_size)
        .ok_or(IoStoreError::Truncated("directory index offset overflow"))?;
    if directory_end > bytes.len() {
        return Err(IoStoreError::Truncated("directory index past end of TOC"));
    }
    let meta_end = directory_end
        .checked_add(
            (entry_count as usize)
                .checked_mul(TOC_META_SIZE)
                .ok_or(IoStoreError::Truncated("TOC metadata size overflow"))?,
        )
        .ok_or(IoStoreError::Truncated("TOC metadata offset overflow"))?;
    if meta_end > bytes.len() {
        return Err(IoStoreError::Truncated("TOC metadata past end of TOC"));
    }

    let chunk_ids = bytes[chunkid_off..offlen_off]
        .as_chunks::<12>().0.iter()
        .map(|raw| {
            let mut id = [0u8; 12];
            id.copy_from_slice(raw);
            FIoChunkId(id)
        })
        .collect();
    let offset_lengths = bytes[offlen_off..seeds_off]
        .as_chunks::<10>().0.iter()
        .map(|raw| {
            let mut value = [0u8; 10];
            value.copy_from_slice(raw);
            value
        })
        .collect();
    let blocks = bytes[block_off..methods_off]
        .as_chunks::<12>().0.iter()
        .map(|raw| {
            let mut value = [0u8; 12];
            value.copy_from_slice(raw);
            value
        })
        .collect();
    let metas = bytes[directory_end..meta_end]
        .as_chunks::<TOC_META_SIZE>().0.iter()
        .map(|raw| {
            let mut value = [0u8; TOC_META_SIZE];
            value.copy_from_slice(raw);
            value
        })
        .collect();

    Ok(ParsedToc {
        original: bytes.to_vec(),
        entry_count,
        block_count,
        block_size,
        directory_index_size,
        container_id,
        partition_size,
        chunk_ids,
        offset_lengths,
        perfect_hash_seeds: bytes[seeds_off..without_hash_off].to_vec(),
        chunks_without_perfect_hash: bytes[without_hash_off..block_off].to_vec(),
        blocks,
        compression_methods: bytes[methods_off..directory_off].to_vec(),
        directory_index: bytes[directory_off..directory_end].to_vec(),
        metas,
        trailing: bytes[meta_end..].to_vec(),
    })
}

fn toc_u32(bytes: &[u8], offset: usize) -> Result<u32> {
    let raw = bytes
        .get(offset..offset + 4)
        .ok_or(IoStoreError::Truncated("TOC header field"))?;
    Ok(u32::from_le_bytes(raw.try_into().unwrap()))
}

fn toc_u64(bytes: &[u8], offset: usize) -> Result<u64> {
    let raw = bytes
        .get(offset..offset + 8)
        .ok_or(IoStoreError::Truncated("TOC header field"))?;
    Ok(u64::from_le_bytes(raw.try_into().unwrap()))
}

fn checked_toc_end(start: usize, count: usize, item_size: usize, total: usize) -> Result<usize> {
    let size = count
        .checked_mul(item_size)
        .ok_or(IoStoreError::Truncated("TOC section size overflow"))?;
    let end = start
        .checked_add(size)
        .ok_or(IoStoreError::Truncated("TOC section offset overflow"))?;
    if end > total {
        return Err(IoStoreError::Truncated("TOC section past end of TOC"));
    }
    Ok(end)
}

/// Rebuild a TOC with chunks appended, replaced, and/or retired.
///
/// `entries` is the directory-index entry set the result should carry — the
/// caller passes the archive's own entries for an append, and the surviving
/// subset when retiring slots.
pub(super) fn plan_toc_append(
    toc: &ParsedToc,
    old_ucas_len: u64,
    additions: Vec<NewTocChunk>,
    replacements: Vec<ExistingTocReplacement>,
    tombstones: &[TocTombstone],
    entries: &[Entry],
) -> Result<TocAppendPlan> {
    let new_entry_count = toc
        .entry_count
        .checked_add(additions.len() as u32)
        .ok_or(IoStoreError::Truncated("TOC chunk count overflow"))?;
    let mut chunk_ids = toc.chunk_ids.clone();
    let mut offset_lengths = toc.offset_lengths.clone();
    let mut metas = toc.metas.clone();
    let mut blocks = toc.blocks.clone();
    let mut overflow = toc_overflow_indices(&toc.chunks_without_perfect_hash)?;
    // Whether the chunk-id array itself changes shape. Captured here because
    // `additions` is consumed by the loop below.
    let layout_changes = !additions.is_empty() || !tombstones.is_empty();
    let mut items = Vec::with_capacity(additions.len() + replacements.len());
    let mut new_chunk_indices = Vec::with_capacity(additions.len());

    for (offset, addition) in additions.into_iter().enumerate() {
        let chunk_index = toc.entry_count + offset as u32;
        if addition.bytes.len() as u64 > MAX_PACKED_OFFSET {
            return Err(IoStoreError::Package("new chunk is too large for a TOC"));
        }
        chunk_ids.push(addition.id);
        offset_lengths.push([0; 10]);
        metas.push([0; TOC_META_SIZE]);
        if chunk_index > i32::MAX as u32 {
            return Err(IoStoreError::Package(
                "new chunk index exceeds TOC overflow format",
            ));
        }
        overflow.push(chunk_index as i32);
        new_chunk_indices.push(chunk_index);
        items.push(TocAppendItem {
            chunk_index,
            id: addition.id,
            bytes: addition.bytes,
            path: addition.path,
        });
    }

    for replacement in replacements {
        if replacement.chunk_index >= toc.entry_count {
            return Err(IoStoreError::Truncated(
                "replacement chunk index out of range",
            ));
        }
        if replacement.bytes.len() as u64 > MAX_PACKED_OFFSET {
            return Err(IoStoreError::Package(
                "replacement chunk is too large for a TOC",
            ));
        }
        if items
            .iter()
            .any(|item| item.chunk_index == replacement.chunk_index)
        {
            return Err(IoStoreError::Package("the same chunk was appended twice"));
        }
        items.push(TocAppendItem {
            chunk_index: replacement.chunk_index,
            id: toc.chunk_ids[replacement.chunk_index as usize],
            bytes: replacement.bytes,
            path: None,
        });
    }

    let mut retired_chunk_indices = Vec::with_capacity(tombstones.len());
    for tombstone in tombstones {
        let index = tombstone.chunk_index as usize;
        if tombstone.chunk_index >= toc.entry_count {
            return Err(IoStoreError::Truncated("retired chunk index out of range"));
        }
        if items
            .iter()
            .any(|item| item.chunk_index == tombstone.chunk_index)
        {
            return Err(IoStoreError::Package(
                "the same chunk was both rewritten and retired",
            ));
        }
        if retired_chunk_indices.contains(&tombstone.chunk_index) {
            return Err(IoStoreError::Package("the same chunk was retired twice"));
        }
        // The slot keeps its index and loses everything else: no payload, no
        // content hash, and an id no lookup can construct.
        chunk_ids[index] = retire_chunk_id(chunk_ids[index]);
        offset_lengths[index] = [0; 10];
        metas[index] = [0; TOC_META_SIZE];
        retired_chunk_indices.push(tombstone.chunk_index);
    }
    overflow.retain(|index| !retired_chunk_indices.contains(&(*index as u32)));

    let mut physical_offset = old_ucas_len;
    let mut appended_blocks = Vec::new();
    for item in &items {
        let start_block = toc
            .block_count
            .checked_add(appended_blocks.len() as u32)
            .ok_or(IoStoreError::Truncated("TOC block count overflow"))?;
        let logical_offset = (start_block as u64)
            .checked_mul(toc.block_size)
            .ok_or(IoStoreError::Truncated("TOC logical offset overflow"))?;
        if logical_offset > MAX_PACKED_OFFSET {
            return Err(IoStoreError::Package("new chunk offset exceeds TOC format"));
        }
        let mut block_offset = 0usize;
        while block_offset < item.bytes.len() {
            let block_end = (block_offset + toc.block_size as usize).min(item.bytes.len());
            let block_len = block_end - block_offset;
            if block_len as u64 > MAX_PACKED_BLOCK_VALUE {
                return Err(IoStoreError::Package("new block is too large for a TOC"));
            }
            let physical_end = physical_offset
                .checked_add(block_len as u64)
                .ok_or(IoStoreError::Truncated("UCAS length overflow"))?;
            if physical_offset > MAX_PACKED_OFFSET || physical_end > MAX_PACKED_OFFSET {
                return Err(IoStoreError::Package("UCAS offset exceeds TOC format"));
            }
            appended_blocks.push(encode_block(
                physical_offset,
                block_len as u32,
                block_len as u32,
                0,
            ));
            physical_offset = physical_end;
            block_offset = block_end;
        }
        offset_lengths[item.chunk_index as usize] =
            encode_offset_length(logical_offset, item.bytes.len() as u64);
        let hash = blake3::hash(&item.bytes);
        let mut meta = [0u8; TOC_META_SIZE];
        meta[..20].copy_from_slice(&hash.as_bytes()[..20]);
        metas[item.chunk_index as usize] = meta;
    }
    blocks.extend(appended_blocks);
    let block_count = u32::try_from(blocks.len())
        .map_err(|_| IoStoreError::Truncated("TOC block count overflow"))?;

    // A perfect-hash table maps a chunk id to a *slot in the chunk-id array* —
    // `slot = Hash(seed, id) % entry_count`, verified against `ChunkIds[slot]` —
    // so it survives a plan that only rewrites existing slots: `entry_count` and
    // every position stay put, and the replacement's id is the slot's own.
    // Appending moves the modulo base for every chunk in the container, and
    // retiring an id makes its own slot stop verifying, so those plans cannot
    // keep it. There is no seed generator here to rebuild the table with, so it
    // is dropped: with no seeds the runtime indexes every chunk id directly,
    // which is exactly how the override containers this module has always
    // written are laid out. The overflow list only catches perfect-hash misses,
    // so it goes with the table.
    let drops_perfect_hash = layout_changes && !toc.perfect_hash_seeds.is_empty();
    let perfect_hash_seeds: &[u8] = if drops_perfect_hash {
        &[]
    } else {
        toc.perfect_hash_seeds.as_slice()
    };
    let overflow_bytes: Vec<u8> = if drops_perfect_hash {
        Vec::new()
    } else {
        overflow.iter().flat_map(|index| index.to_le_bytes()).collect()
    };
    let seed_count = u32::try_from(perfect_hash_seeds.len() / 4)
        .map_err(|_| IoStoreError::Truncated("TOC seed count overflow"))?;
    let overflow_count = u32::try_from(overflow_bytes.len() / 4)
        .map_err(|_| IoStoreError::Truncated("TOC overflow count overflow"))?;

    // The index is rebuilt whenever the caller handed over the entry set the
    // result should carry: an append adds paths to it, and a retirement hands
    // back only the survivors. A caller with no entry set to hand over — an
    // in-place overwrite of slots that keep their indices — carries the original
    // bytes instead, so it cannot silently empty the index by passing nothing.
    let names_new_paths = items.iter().any(|item| item.path.is_some());
    let carries_entry_set = !entries.is_empty() || names_new_paths;
    let directory_index = if toc.directory_index_size != 0 && carries_entry_set {
        let mut entries = entries.to_vec();
        for item in &items {
            if let Some(path) = &item.path {
                entries.push(Entry {
                    path: path.clone(),
                    chunk_index: item.chunk_index,
                });
            }
        }
        serialize_directory_index(toc.directory_index.as_slice(), &entries)?
    } else {
        toc.directory_index.clone()
    };
    let directory_size = u32::try_from(directory_index.len())
        .map_err(|e| IoStoreError::package_because("directory index is too large", e))?;

    if toc.partition_size != u64::MAX && physical_offset > toc.partition_size {
        return Err(IoStoreError::Package(
            "appended UCAS data exceeds the partition size",
        ));
    }

    let mut header = toc.original[..TOC_HEADER_SIZE].to_vec();
    header[24..28].copy_from_slice(&new_entry_count.to_le_bytes());
    header[28..32].copy_from_slice(&block_count.to_le_bytes());
    header[48..52].copy_from_slice(&directory_size.to_le_bytes());
    header[84..88].copy_from_slice(&seed_count.to_le_bytes());
    header[96..100].copy_from_slice(&overflow_count.to_le_bytes());

    let mut new_toc = Vec::with_capacity(
        TOC_HEADER_SIZE
            + chunk_ids.len() * 12
            + offset_lengths.len() * 10
            + perfect_hash_seeds.len()
            + overflow_bytes.len()
            + blocks.len() * 12
            + toc.compression_methods.len()
            + directory_index.len()
            + metas.len() * TOC_META_SIZE
            + toc.trailing.len(),
    );
    new_toc.extend_from_slice(&header);
    for id in &chunk_ids {
        new_toc.extend_from_slice(id.bytes());
    }
    for offset_length in &offset_lengths {
        new_toc.extend_from_slice(offset_length);
    }
    new_toc.extend_from_slice(perfect_hash_seeds);
    new_toc.extend_from_slice(&overflow_bytes);
    for block in &blocks {
        new_toc.extend_from_slice(block);
    }
    new_toc.extend_from_slice(&toc.compression_methods);
    new_toc.extend_from_slice(&directory_index);
    for meta in &metas {
        new_toc.extend_from_slice(meta);
    }
    new_toc.extend_from_slice(&toc.trailing);

    Ok(TocAppendPlan {
        items,
        new_chunk_indices,
        retired_chunk_indices,
        dropped_perfect_hash: drops_perfect_hash,
        new_toc,
    })
}
