//! Planning an append to a `.utoc`: new, replaced and retired chunk slots.
//!
//! The TOC itself is parsed and serialized by [`crate::iostore::container::toc`].

use crate::iostore::{Entry, FIoChunkId, IoStoreError, Result};
use crate::iostore::container::toc::{
    MAX_PACKED_BLOCK_VALUE, MAX_PACKED_OFFSET, TOC_META_SIZE, Toc, encode_block, encode_offset_length,
};
use super::directory_index::serialize_directory_index;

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
pub(super) const RETIRED_CHUNK_TYPE: u8 = crate::iostore::EIoChunkType::Invalid as u8;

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

/// Rebuild a TOC with chunks appended, replaced, and/or retired.
///
/// `entries` is the directory-index entry set the result should carry — the
/// caller passes the archive's own entries for an append, and the surviving
/// subset when retiring slots.
pub(super) fn plan_toc_append(
    toc: &Toc,
    old_ucas_len: u64,
    additions: Vec<NewTocChunk>,
    replacements: Vec<ExistingTocReplacement>,
    tombstones: &[TocTombstone],
    entries: &[Entry],
) -> Result<TocAppendPlan> {
    let entry_count = toc.entry_count();
    entry_count
        .checked_add(additions.len() as u32)
        .ok_or(IoStoreError::Truncated("TOC chunk count overflow"))?;
    let mut sections = toc.sections();
    let mut overflow = toc_overflow_indices(&sections.overflow)?;
    // Whether the chunk-id array itself changes shape. Captured here because
    // `additions` is consumed by the loop below.
    let layout_changes = !additions.is_empty() || !tombstones.is_empty();
    let mut items = Vec::with_capacity(additions.len() + replacements.len());
    let mut new_chunk_indices = Vec::with_capacity(additions.len());

    for (offset, addition) in additions.into_iter().enumerate() {
        let chunk_index = entry_count + offset as u32;
        if addition.bytes.len() as u64 > MAX_PACKED_OFFSET {
            return Err(IoStoreError::Package("new chunk is too large for a TOC"));
        }
        sections.chunk_ids.push(addition.id);
        sections.offset_lengths.push([0; 10]);
        sections.metas.push([0; TOC_META_SIZE]);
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
        if replacement.chunk_index >= entry_count {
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
            id: *sections
                .chunk_ids
                .get(replacement.chunk_index as usize)
                .ok_or(IoStoreError::Truncated("rewritten chunk index out of range"))?,
            bytes: replacement.bytes,
            path: None,
        });
    }

    let mut retired_chunk_indices = Vec::with_capacity(tombstones.len());
    for tombstone in tombstones {
        let index = tombstone.chunk_index as usize;
        if tombstone.chunk_index >= entry_count {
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
        let (Some(id), Some(offset_length), Some(meta)) = (
            sections.chunk_ids.get_mut(index),
            sections.offset_lengths.get_mut(index),
            sections.metas.get_mut(index),
        ) else {
            return Err(IoStoreError::Truncated("retired chunk index out of range"));
        };
        *id = retire_chunk_id(*id);
        *offset_length = [0; 10];
        *meta = [0; TOC_META_SIZE];
        retired_chunk_indices.push(tombstone.chunk_index);
    }
    overflow.retain(|index| !retired_chunk_indices.contains(&(*index as u32)));

    let mut physical_offset = old_ucas_len;
    let mut appended_blocks = Vec::new();
    for item in &items {
        let start_block = toc
            .block_count()
            .checked_add(appended_blocks.len() as u32)
            .ok_or(IoStoreError::Truncated("TOC block count overflow"))?;
        let logical_offset = (start_block as u64)
            .checked_mul(toc.block_size())
            .ok_or(IoStoreError::Truncated("TOC logical offset overflow"))?;
        if logical_offset > MAX_PACKED_OFFSET {
            return Err(IoStoreError::Package("new chunk offset exceeds TOC format"));
        }
        let mut block_offset = 0usize;
        while block_offset < item.bytes.len() {
            let block_end = (block_offset + toc.block_size() as usize).min(item.bytes.len());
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
        let hash = blake3::hash(&item.bytes);
        let mut meta = [0u8; TOC_META_SIZE];
        meta[..20].copy_from_slice(&hash.as_bytes()[..20]);
        let index = item.chunk_index as usize;
        let (Some(offset_length), Some(meta_slot)) =
            (sections.offset_lengths.get_mut(index), sections.metas.get_mut(index))
        else {
            return Err(IoStoreError::Truncated("rewritten chunk index out of range"));
        };
        *offset_length = encode_offset_length(logical_offset, item.bytes.len() as u64);
        *meta_slot = meta;
    }
    sections.blocks.extend(appended_blocks);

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
    let drops_perfect_hash = layout_changes && !sections.perfect_hash_seeds.is_empty();
    if drops_perfect_hash {
        sections.perfect_hash_seeds.clear();
        sections.overflow.clear();
    } else {
        sections.overflow = overflow.iter().flat_map(|index| index.to_le_bytes()).collect();
    }

    // The index is rebuilt whenever the caller handed over the entry set the
    // result should carry: an append adds paths to it, and a retirement hands
    // back only the survivors. A caller with no entry set to hand over — an
    // in-place overwrite of slots that keep their indices — carries the original
    // bytes instead, so it cannot silently empty the index by passing nothing.
    let names_new_paths = items.iter().any(|item| item.path.is_some());
    let carries_entry_set = !entries.is_empty() || names_new_paths;
    if toc.has_directory_index() && carries_entry_set {
        let mut entries = entries.to_vec();
        for item in &items {
            if let Some(path) = &item.path {
                entries.push(Entry {
                    path: path.clone(),
                    chunk_index: item.chunk_index,
                });
            }
        }
        sections.directory_index = serialize_directory_index(toc.directory_index(), &entries)?;
    }

    if toc.partition_size() != u64::MAX && physical_offset > toc.partition_size() {
        return Err(IoStoreError::Package(
            "appended UCAS data exceeds the partition size",
        ));
    }

    let new_toc = sections.to_bytes()?;

    Ok(TocAppendPlan {
        items,
        new_chunk_indices,
        retired_chunk_indices,
        dropped_perfect_hash: drops_perfect_hash,
        new_toc,
    })
}
