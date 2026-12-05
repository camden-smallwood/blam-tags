//! Top-level monolithic-cache reader.
//!
//! [`MonolithicCache`] opens a `tag_cache/` directory (an
//! `blob_index.dat` next to a `blobs/` directory of partition files)
//! and exposes:
//!
//! - [`MonolithicCache::iter_tags`] — every [`TagFileEntry`] in the
//!   cache.
//! - [`MonolithicCache::find_tag`] — lookup by `(group_tag, name)`.
//! - [`MonolithicCache::read_tag_bytes`] — raw on-disk bytes for one
//!   tag, sliced out of a `tags_N` partition.
//! - [`MonolithicCache::read_tag`] — fully parsed [`TagFile`].
//!
//! Pageable-resource payloads come from the `cache_N` partitions:
//! [`MonolithicCache::read_tag`] hydrates each resource it can into the
//! loose-tag shape. The `mreg` / `mtdp` chunks are not read.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use crate::data::{TagBlockData, TagResourceChunk, TagStructData, TagSubChunkContent};
use crate::error::TagReadError;
use crate::file::TagFile;
use crate::io::Endian;
use crate::io::slice;

use super::chunk::MonolithicChunk;
use super::heap::{PartitionBlock, PartitionHeap, TagFileBlocks, WideDatumHandle};
use super::index::{TagFileEntry, TagFileIndex};
use super::xsync::XSyncState;

/// 16-byte session GUID at the start of `blob_index.dat`.
pub type SessionGuid = [u8; 16];

/// An opened monolithic tag cache. Holds the parsed `blob_index.dat`
/// and lazily opens partition blob files (`tags_N` / `cache_N`) on
/// demand.
///
/// **Read-only.** Writing back to monolithic caches isn't planned —
/// the format is dev-only and the on-disk graph (datum salts,
/// partition heaps, LRU bookkeeping) is too coupled to the runtime
/// editor to safely round-trip.
pub struct MonolithicCache {
    /// Directory containing `blob_index.dat` (and `blobs/`).
    root: PathBuf,
    /// 16-byte GUID identifying this build's session.
    pub session_guid: SessionGuid,
    /// All tag entries, in original index order.
    pub tag_index: TagFileIndex,
    /// Resolution table from a tag's `wide_block_index` to a
    /// [`crate::monolithic::TagFileBlock`].
    pub tag_blocks: TagFileBlocks,
    /// Partition heap for the `tags_N` blobs.
    pub tag_heap: PartitionHeap,
    /// Partition heap for the `cache_N` blobs (pageable-resource
    /// payloads).
    pub cache_heap: PartitionHeap,
    /// Lookup table from `(group_tag, name)` → entry index. Built
    /// once at open. Keyed by group, then name, so a lookup borrows the
    /// name it is given instead of allocating a key.
    by_group_and_name: HashMap<u32, HashMap<Box<str>, usize>>,
    /// File-handle cache for partition blobs: every partition opened
    /// stays open (there are few, and most reads hit the same handful
    /// of `tags_N`s), behind a mutex so the call-site stays `&self`.
    /// Each partition's open reader and its length, which a cache file does
    /// not change while it is open.
    partition_files: Mutex<HashMap<PartitionKey, (BufReader<File>, u64)>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum PartitionKey {
    Tags(u32),
    Cache(u32),
}

impl MonolithicCache {
    /// Open the cache rooted at `tag_cache_dir`. Parses
    /// `tag_cache_dir/blob_index.dat` eagerly; partition blobs are
    /// opened lazily on the first read that needs them.
    pub fn open(tag_cache_dir: impl AsRef<Path>) -> Result<Self, TagReadError> {
        let root = tag_cache_dir.as_ref().to_path_buf();
        let index_path = root.join("blob_index.dat");
        let file = File::open(&index_path)?;
        let file_len = file.metadata()?.len();
        let mut reader = BufReader::with_capacity(256 * 1024, file);

        let mut session_guid = [0u8; 16];
        reader.read_exact(&mut session_guid)?;

        let tgin = MonolithicChunk::read(&mut reader)?;
        if &tgin.signature.to_be_bytes() != b"tgin" {
            return Err(TagReadError::BadChunkSignature {
                offset: 16,
                expected: *b"tgin",
                got: tgin.signature.to_be_bytes(),
            });
        }

        // A partial copy of the index must fail here, naming the chunk,
        // rather than running the walk into a bare end-of-file error.
        let tgin_end = crate::io::bounded_chunk_end(tgin.payload_start, tgin.payload_size, file_len, "tgin")?;

        let mut tag_index: Option<TagFileIndex> = None;
        let mut tag_heap: Option<PartitionHeap> = None;
        let mut cache_heap: Option<PartitionHeap> = None;
        let mut tag_blocks: Option<TagFileBlocks> = None;

        walk_tgin(
            &mut reader,
            tgin_end,
            crate::io::limits::Depth::new(super::heap::MAX_CHUNK_NESTING),
            &mut tag_index,
            &mut tag_heap,
            &mut cache_heap,
            &mut tag_blocks,
        )?;

        let tag_index = tag_index.ok_or(TagReadError::MissingChunk {
            context: "blob_index.dat",
            signature: *b"indx",
        })?;
        let tag_heap = tag_heap.ok_or(TagReadError::MissingChunk {
            context: "blob_index.dat",
            signature: *b"tags",
        })?;
        let cache_heap = cache_heap.ok_or(TagReadError::MissingChunk {
            context: "blob_index.dat",
            signature: *b"cash",
        })?;
        let tag_blocks = tag_blocks.ok_or(TagReadError::MissingChunk {
            context: "blob_index.dat",
            signature: *b"blok",
        })?;

        // Build (group, name) → index lookup.
        let mut by_group_and_name: HashMap<u32, HashMap<Box<str>, usize>> = HashMap::new();
        for (i, entry) in tag_index.entries.iter().enumerate() {
            by_group_and_name.entry(entry.group_tag).or_default().insert(entry.name.as_str().into(), i);
        }

        Ok(Self {
            root,
            session_guid,
            tag_index,
            tag_blocks,
            tag_heap,
            cache_heap,
            by_group_and_name,
            partition_files: Mutex::new(HashMap::new()),
        })
    }

    /// Iterate every tag in declaration order.
    pub fn iter_tags(&self) -> impl Iterator<Item = &TagFileEntry> {
        self.tag_index.entries.iter()
    }

    /// Number of tags in this cache.
    pub fn len(&self) -> usize {
        self.tag_index.entries.len()
    }

    /// `true` when the cache has zero tag entries.
    pub fn is_empty(&self) -> bool {
        self.tag_index.entries.is_empty()
    }

    /// Look up a tag entry by `(group_tag, name)`. Group tag is the
    /// BE-packed `u32` form (e.g. `u32::from_be_bytes(*b"bipd")`).
    pub fn find_tag(&self, group_tag: u32, name: &str) -> Option<&TagFileEntry> {
        let i = self.by_group_and_name.get(&group_tag)?.get(name)?;
        Some(&self.tag_index.entries[*i])
    }

    /// Resolve a tag entry's tag-heap partition block. `None` when
    /// the entry has no tag-heap data (`tag_heap_entry_index == -1`).
    pub fn resolve_tag_block(&self, entry: &TagFileEntry) -> Option<PartitionBlock> {
        let wide = WideDatumHandle::from_u64(entry.wide_block_index);
        let block = self.tag_blocks.resolve(wide)?;
        self.tag_heap.resolve_entry(block.tag_heap_entry_index)
    }

    /// Resolve a tag entry's cache-heap partition block (pageable
    /// resource payload). `None` when this tag has no cache data.
    pub fn resolve_cache_block(&self, entry: &TagFileEntry) -> Option<PartitionBlock> {
        let wide = WideDatumHandle::from_u64(entry.wide_block_index);
        let block = self.tag_blocks.resolve(wide)?;
        self.cache_heap.resolve_entry(block.cache_heap_entry_index)
    }

    /// Read this tag's raw on-disk bytes from its `tags_N` partition,
    /// trimmed to the tag's actual length (the partition block is
    /// always page-aligned and tail-padded with zeros). Errors if
    /// the entry has no tag-heap block, or the partition blob can't
    /// be opened.
    pub fn read_tag_bytes(&self, entry: &TagFileEntry) -> Result<Vec<u8>, TagReadError> {
        let block = self.resolve_tag_block(entry).ok_or_else(|| {
            TagReadError::TagHasNoDataInCache {
                name: entry.name.clone(),
                group: entry.group_tag.to_be_bytes(),
            }
        })?;

        let mut bytes = self.read_partition_bytes(
            PartitionKey::Tags(block.file_index),
            block.offset,
            block.size,
        )?;
        let actual = actual_tag_size(&bytes, entry.group_tag)?;
        bytes.truncate(actual);
        Ok(bytes)
    }

    /// Parse the tag fully — same shape as [`TagFile::read`] from a
    /// standalone file, just sliced out of a monolithic partition.
    ///
    /// After parsing, performs a **resource-hydration** pass: every
    /// pageable-resource field whose payload is an inline `tgxc`
    /// xsync state is rewritten to a regular
    /// `TagResourceChunk::Exploded` with the primary data slurped
    /// from this tag's `cache_N` partition block. Consumers (bitmap,
    /// render-geometry, etc.) then read the resource bytes via the
    /// same API surface they use for MCC's inline-`Exploded` form.
    pub fn read_tag(&self, entry: &TagFileEntry) -> Result<TagFile, TagReadError> {
        let bytes = self.read_tag_bytes(entry)?;
        let mut tag = TagFile::read_from_bytes(&bytes)?;
        // The build has no writer, and the tag's only address is its entry
        // here, so every save path refuses it (`TagFile::unsaveable_reason`).
        tag.from_monolithic_build = true;
        self.hydrate_resources(entry, &mut tag)?;
        Ok(tag)
    }

    /// Walk a freshly-parsed tag and convert every xsync pageable
    /// resource into a hydrated [`TagResourceChunk::Exploded`] with
    /// the bytes from this tag's `cache_N` partition block. No-op
    /// for tags with no cache block (most non-bitmap/non-geometry
    /// tags). Errors only on bad xsync metadata or partition reads.
    fn hydrate_resources(
        &self,
        entry: &TagFileEntry,
        tag: &mut TagFile,
    ) -> Result<(), TagReadError> {
        let Some(cache_block) = self.resolve_cache_block(entry) else {
            return Ok(()); // tag has no cache data — nothing to hydrate
        };

        // Slurp the whole cache block into memory once. Per-resource
        // slices reference `cache_location_offset..size` inside it.
        let cache_bytes = self.read_cache_bytes(cache_block)?;

        let chunk_version = tag.endian; // unused; kept as cache-mode marker
        let _ = chunk_version;

        // Hydrate the `tag!` stream (the only stream that carries
        // pageable resources — `want`/`info`/`assd` don't).
        hydrate_block(&mut tag.tag_stream.data, &cache_bytes)?;

        // For render-geometry-carrying tags, walk meshes and rebuild
        // author-format `per mesh temporary[i]` blocks from the
        // hydrated GPU resource so downstream JMS/ASS exporters see
        // the same shape as MCC-native tags. No-op when the tag has
        // no geometry struct or its api resource is MCC-native.
        //
        // A geometry that will not decode does not fail the read. The tag
        // itself read fine — one mesh whose buffers lie should not hide it
        // from every viewer that does not need that mesh — and because
        // `hydrate` plans every struct before it writes any, a refusal leaves
        // the tag exactly as it was: the same empty author blocks any
        // un-hydrated 360 tag has. The failure is kept as a read warning, so
        // whoever opens the tag is told why its geometry is missing.
        let result = crate::render_geometry::hydrate(tag, &cache_bytes);
        keep_hydrate_failure(tag, result);
        Ok(())
    }

    /// Convenience: look up by `(group, name)` and parse in one step.
    pub fn read_tag_by_name(
        &self,
        group_tag: u32,
        name: &str,
    ) -> Result<TagFile, TagReadError> {
        let entry = self.find_tag(group_tag, name).ok_or_else(|| TagReadError::TagNotFound {
            group: group_tag.to_be_bytes(),
            name: name.to_owned(),
        })?;
        self.read_tag(entry)
    }

    /// Read a byte range from a `cache_N` partition: the resource
    /// payloads [`Self::read_tag`] hydrates, also exposed so callers can
    /// probe resource layout.
    pub fn read_cache_bytes(
        &self,
        block: PartitionBlock,
    ) -> Result<Vec<u8>, TagReadError> {
        self.read_partition_bytes(PartitionKey::Cache(block.file_index), block.offset, block.size)
    }

    fn partition_path(&self, key: PartitionKey) -> PathBuf {
        let blobs = self.root.join("blobs");
        match key {
            PartitionKey::Tags(i) => blobs.join(format!("tags_{i}")),
            PartitionKey::Cache(i) => blobs.join(format!("cache_{i}")),
        }
    }

    fn read_partition_bytes(
        &self,
        key: PartitionKey,
        offset: u64,
        size: u64,
    ) -> Result<Vec<u8>, TagReadError> {
        // A panic while another read held the lock leaves the readers as they
        // were; each read seeks before it reads, so they are still usable.
        let mut handles = self.partition_files.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let (reader, end) = match handles.entry(key) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) => {
                // Name the partition: a cache copied without its large
                // `cache_N` blobs otherwise fails every bitmap and geometry
                // tag with a bare "No such file or directory".
                let path = self.partition_path(key);
                let file = File::open(&path).map_err(|error| {
                    std::io::Error::new(error.kind(), format!("partition {}: {error}", path.display()))
                })?;
                let mut reader = BufReader::with_capacity(64 * 1024, file);
                // The block's extent comes from the index: it is checked
                // against the partition's length before allocating for it.
                let end = crate::io::stream_len(&mut reader)?;
                entry.insert((reader, end))
            }
        };
        let end = *end;
        reader.seek(SeekFrom::Start(offset))?;
        crate::io::read_bounded_bytes(reader, size, end, "partition block")
    }
}

/// Record a geometry hydration failure on the tag as a read warning, rather
/// than dropping it. Success leaves the tag's warnings alone.
fn keep_hydrate_failure(
    tag: &mut TagFile,
    result: Result<usize, crate::render_geometry::HydrateError>,
) {
    if let Err(error) = result {
        tag.read_warnings.push(format!(
            "the build's geometry for this tag could not be decoded into author \
             geometry, so its meshes are empty: {error}"
        ));
    }
}

/// Compute the byte length of an actual tag inside its partition
/// block — the block is page-aligned and tail-padded with zeros, so
/// we have to walk the chunk headers to find the real end.
///
/// Layout: 64-byte file header + `tag!` chunk + zero-or-more
/// optional `want`/`info`/`assd` chunks. Each chunk header is 12
/// bytes (4 BE signature + 4 BE version + 4 BE size).
fn actual_tag_size(bytes: &[u8], group_tag: u32) -> Result<usize, TagReadError> {
    const HEADER_SIZE: usize = 64;
    // A block too short for the file header is a short read, said as one:
    // no signature was read, so none can be reported as wrong.
    if bytes.len() < HEADER_SIZE {
        return Err(TagReadError::ChunkSizeMismatch {
            chunk: "monolithic tag header",
            started_at: 0,
            ended_at: bytes.len() as u64,
            expected_end: HEADER_SIZE as u64,
        });
    }

    // `tag!` chunk header at offset 64.
    let mut offset = HEADER_SIZE;
    let want_be = u32::from_be_bytes(*b"tag!");
    let sig = read_be_u32_at(bytes, offset)?;
    if sig != want_be {
        return Err(TagReadError::BadChunkSignature {
            offset: offset as u64,
            expected: *b"tag!",
            got: sig.to_be_bytes(),
        });
    }
    let size = read_be_u32_at(bytes, offset + 8)? as usize;
    offset = chunk_end(bytes, offset, size)?;

    // Optional `want` / `info` / `assd` streams, in order, possibly
    // not present.
    while offset + 12 <= bytes.len() {
        let sig = read_be_u32_at(bytes, offset)?;
        let sig_bytes = sig.to_be_bytes();
        if !matches!(&sig_bytes, b"want" | b"info" | b"assd") {
            break;
        }
        let size = read_be_u32_at(bytes, offset + 8)? as usize;
        offset = chunk_end(bytes, offset, size)?;
    }

    if offset > bytes.len() {
        return Err(TagReadError::ChunkSizeMismatch {
            chunk: "monolithic tag content",
            started_at: 0,
            ended_at: bytes.len() as u64,
            expected_end: offset as u64,
        });
    }

    let _ = group_tag; // reserved for future cross-checks
    Ok(offset)
}

fn read_be_u32_at(bytes: &[u8], at: usize) -> Result<u32, TagReadError> {
    slice::u32_at(bytes, at, Endian::Be).map_err(|_| TagReadError::ChunkSizeMismatch {
        chunk: "monolithic tag chunk-header probe",
        started_at: at as u64,
        ended_at: bytes.len() as u64,
        expected_end: at.saturating_add(4) as u64,
    })
}

/// Where the chunk whose 12-byte header is at `offset` and whose content is
/// `size` bytes ends. An end too large to count is past the block's end.
fn chunk_end(bytes: &[u8], offset: usize, size: usize) -> Result<usize, TagReadError> {
    offset.checked_add(12).and_then(|start| start.checked_add(size)).ok_or(TagReadError::ChunkSizeMismatch {
        chunk: "monolithic tag content",
        started_at: 0,
        ended_at: bytes.len() as u64,
        expected_end: u64::MAX,
    })
}

//================================================================================
// Resource hydration walkers
//================================================================================

/// Walk every element of a `tgbl` (`TagBlockData`) and hydrate any
/// xsync resources inside.
fn hydrate_block(
    block: &mut TagBlockData,
    cache_bytes: &[u8],
) -> Result<(), TagReadError> {
    for element in &mut block.elements {
        hydrate_struct(element, cache_bytes)?;
    }
    Ok(())
}

/// Walk every sub-chunk of a `tgst` (`TagStructData`) and hydrate
/// any xsync resources inside.
fn hydrate_struct(
    struct_data: &mut TagStructData,
    cache_bytes: &[u8],
) -> Result<(), TagReadError> {
    for entry in &mut struct_data.sub_chunks {
        match &mut entry.content {
            TagSubChunkContent::Struct(nested) => hydrate_struct(nested, cache_bytes)?,
            TagSubChunkContent::Block(nested_block) => {
                hydrate_block(nested_block, cache_bytes)?;
            }
            TagSubChunkContent::Array(elements) => {
                for elem in elements.iter_mut() {
                    hydrate_struct(elem, cache_bytes)?;
                }
            }
            TagSubChunkContent::Resource(chunk) => {
                hydrate_resource_chunk(chunk, cache_bytes)?;
                // After hydration the resource may have its own
                // nested struct_data to recurse into.
                if let TagResourceChunk::Exploded { struct_data, .. } = chunk {
                    hydrate_struct(struct_data, cache_bytes)?;
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// Hydrate a single resource chunk. No-op for variants other than
/// `Xsync`. Replaces `Xsync { payload }` with `Exploded { ... }`
/// where `exploded` is the concatenation of the optional buffer
/// followed by the primary buffer, both sliced from `cache_bytes`
/// at the offsets declared in the xsync state header.
///
/// The optional-first ordering matches how Halo 4 bitmaps store
/// their high-res mip 0 in the optional slot and the remaining mip
/// chain in the primary slot — consumers like
/// [`crate::Bitmap`] can then walk the concatenated buffer in
/// mip-0-first order.
fn hydrate_resource_chunk(
    chunk: &mut TagResourceChunk,
    cache_bytes: &[u8],
) -> Result<(), TagReadError> {
    let (version, payload) = match chunk {
        TagResourceChunk::Xsync { version, payload } => (*version, std::mem::take(payload)),
        _ => return Ok(()),
    };

    let state = XSyncState::parse(&payload, version)?;

    // Each named pair is one region: its own offset with its own size. The
    // cache_block holds them back to back, the second page-aligned after the
    // first:
    //
    //   [cache_location   : the mip chain, at cache_location_offset]
    //   [alignment padding]
    //   [optional_location: the high-resolution base, at optional_location_offset]
    //
    // A Reach bitmap with mips reads, for example, cache_location (0, 25408)
    // and optional_location (28672, 32768) -- 28672 being 25408 rounded up to a
    // page, and 32768 being exactly one 256x256 DXT1 level. Pairing an offset
    // with the other pair's size lands both reads inside the wrong region,
    // which is invisible on a bitmap with no mips (optional_location is then
    // 0/0) and scrambles every level of one that has them.
    let primary = slice_or_revert(
        cache_bytes,
        state.header.cache_location_offset,
        state.header.cache_location_size,
    );
    let secondary = slice_or_revert(
        cache_bytes,
        state.header.optional_location_offset,
        state.header.optional_location_size,
    );

    let (secondary, primary) = match (secondary, primary) {
        (Ok(s), Ok(p)) => (s, p),
        // Cache offsets out of range — leave the resource un-hydrated
        // rather than failing. Caller's consumer (bitmap / geometry)
        // will report missing data with its own error path.
        _ => {
            *chunk = TagResourceChunk::Xsync { version, payload };
            return Ok(());
        }
    };

    // Concatenate `secondary + primary` so consumers walking the
    // payload in mip-0-first order (e.g. [`crate::Bitmap`] for X360
    // bitmaps) read the high-res buffer first, then the mip chain.
    let mut exploded = Vec::with_capacity(secondary.len() + primary.len());
    exploded.extend_from_slice(secondary);
    exploded.extend_from_slice(primary);

    // An empty struct tree: the payload is the raw buffer, not a header
    // struct, and the `xsync_state` below is what tells the struct views
    // (`TagResource::as_struct`, the path walkers) to offer none -- index 0
    // here is no particular struct. Consumers read the bytes through
    // `TagResource::exploded_payload()`.
    let struct_data = TagStructData {
        struct_index: 0,
        sub_chunks: Vec::new(),
        classic_struct_header: None,
    };

    *chunk = TagResourceChunk::Exploded {
        exploded,
        struct_data,
        xsync_state: Some(Box::new(state)),
    };
    Ok(())
}

/// Slice `cache_bytes[offset..offset+size]` if in range; otherwise
/// return `Err(())`. Zero-size requests return an empty slice
/// (used for resources with no optional buffer).
fn slice_or_revert(cache_bytes: &[u8], offset: u32, size: u32) -> Result<&[u8], ()> {
    if size == 0 {
        return Ok(&[]);
    }
    slice::bytes(cache_bytes, offset as usize, size as usize).map_err(|_| ())
}

/// The chunk name an extent error reports: the known `tgin` children by
/// signature, anything else generically.
fn tgin_chunk_name(signature: u32) -> &'static str {
    match &signature.to_be_bytes() {
        b"mtfi" => "mtfi",
        b"mtag" => "mtag",
        b"indx" => "indx",
        b"tags" => "tags",
        b"cash" => "cash",
        b"blok" => "blok",
        b"mtdp" => "mtdp",
        b"mreg" => "mreg",
        _ => "tgin child",
    }
}

/// Internal: recursive walk of `tgin → mtfi → mtag → {indx, tags,
/// cash, blok}`. Unknown / unhandled chunks (`id#6`, `mtdp`, `mreg`)
/// are skipped at this layer; `mreg` would need embedded layouts
/// plumbed through to be read.
fn walk_tgin<R: Read + Seek>(
    reader: &mut std::io::BufReader<R>,
    end: u64,
    depth: crate::io::limits::Depth,
    tag_index: &mut Option<TagFileIndex>,
    tag_heap: &mut Option<PartitionHeap>,
    cache_heap: &mut Option<PartitionHeap>,
    tag_blocks: &mut Option<TagFileBlocks>,
) -> Result<(), TagReadError> {
    while reader.stream_position()? < end {
        let chunk = MonolithicChunk::read(reader)?;
        // Every chunk must sit inside its parent: an oversized unknown chunk
        // would otherwise skip past the siblings after it (which then read
        // as missing), and an oversized container would claim its parent's
        // siblings as its own children.
        crate::io::bounded_chunk_end(chunk.payload_start, chunk.payload_size, end, tgin_chunk_name(chunk.signature))?;
        match &chunk.signature.to_be_bytes() {
            b"mtfi" | b"mtag" => {
                walk_tgin(reader, chunk.payload_end(), depth.enter("monolithic tag index chunk")?,
                    tag_index, tag_heap, cache_heap, tag_blocks)?;
            }
            b"indx" => {
                *tag_index = Some(TagFileIndex::read(reader, chunk)?);
                reader.seek(SeekFrom::Start(chunk.payload_end()))?;
            }
            b"tags" => {
                *tag_heap = Some(PartitionHeap::read(reader, chunk)?);
                reader.seek(SeekFrom::Start(chunk.payload_end()))?;
            }
            b"cash" => {
                *cache_heap = Some(PartitionHeap::read(reader, chunk)?);
                reader.seek(SeekFrom::Start(chunk.payload_end()))?;
            }
            b"blok" => {
                *tag_blocks = Some(TagFileBlocks::read(reader, chunk)?);
                reader.seek(SeekFrom::Start(chunk.payload_end()))?;
            }
            _ => chunk.skip(reader)?,
        }
    }
    Ok(())
}

#[cfg(test)]
mod malformed {
    //! Synthetic `blob_index.dat` files (the format is big-endian
    //! throughout). The module had no tests; each case below was a panic,
    //! an abort or a misleading error.
    use super::{MonolithicCache, PartitionKey};
    use crate::error::TagReadError;
    use std::path::PathBuf;

    const BANG: u32 = 0x2140_2324; // `!@#$`
    const DFT: u32 = 0x6440_6674; // `d@ft`

    fn chunk(signature: [u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut out = signature.to_vec();
        out.extend_from_slice(&0u32.to_be_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        out.extend_from_slice(payload);
        out
    }

    fn be(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_be_bytes()).collect()
    }

    /// A 0x3C-byte `indx` header and nothing after it unless given.
    fn indx(tag_file_count: i32, name_buffer_size: i32, rest: &[u8]) -> Vec<u8> {
        let mut out = be(&[0, 6, 0, 0]);
        out.extend_from_slice(&[0; 16]);
        out.extend_from_slice(&be(&[tag_file_count as u32, 0, 0, 0, 0, name_buffer_size as u32, 0]));
        out.extend_from_slice(rest);
        chunk(*b"indx", &out)
    }

    /// A data-array header (32-byte name, size, maximum, actual, next id,
    /// signature).
    fn array(maximum_count: u32, actual_count: u32) -> Vec<u8> {
        let mut out = vec![0; 32];
        out.extend_from_slice(&be(&[16, maximum_count, actual_count, 0, 0]));
        out
    }

    /// A `blok` holding a partition (with no blocks of its own) at each datum
    /// index in `partitions`, in an array of `maximum_count` slots.
    fn blok(maximum_count: u32, partitions: &[u32]) -> Vec<u8> {
        let mut out = vec![0; 48]; // the wide header
        out.extend_from_slice(&array(maximum_count, partitions.len() as u32));
        for &index in partitions {
            out.extend_from_slice(&be(&[index]));
            out.extend_from_slice(&array(1, 0));
            out.extend_from_slice(&be(&[DFT, BANG]));
        }
        out.extend_from_slice(&be(&[DFT]));
        out.extend_from_slice(b"load");
        chunk(*b"blok", &out)
    }

    fn blob_index(children: &[Vec<u8>]) -> Vec<u8> {
        let mut out = vec![0x11; 16];
        out.extend_from_slice(&chunk(*b"tgin", &children.concat()));
        out
    }

    fn minimal() -> Vec<Vec<u8>> {
        vec![indx(0, 0, &[]), chunk(*b"tags", &[]), chunk(*b"cash", &[]), blok(4, &[0])]
    }

    fn open(name: &str, bytes: &[u8]) -> (Result<MonolithicCache, TagReadError>, PathBuf) {
        let dir = std::env::temp_dir().join(format!("blam-tags-monolithic-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("blobs")).unwrap();
        std::fs::write(dir.join("blob_index.dat"), bytes).unwrap();
        (MonolithicCache::open(&dir), dir)
    }

    #[test]
    fn a_minimal_cache_opens_and_a_missing_tag_is_not_found() {
        let (cache, dir) = open("minimal", &blob_index(&minimal()));
        let cache = cache.expect("minimal cache");
        assert_eq!(cache.len(), 0);
        let result = cache.read_tag_by_name(u32::from_be_bytes(*b"bipd"), "objects/missing");
        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            matches!(&result, Err(TagReadError::TagNotFound { group, name }) if group == b"bipd" && name == "objects/missing"),
            "{:?}",
            result.err()
        );
    }

    #[test]
    fn a_cache_without_a_block_table_says_so() {
        let mut children = minimal();
        children.pop();
        let (cache, dir) = open("no-blok", &blob_index(&children));
        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            matches!(cache, Err(TagReadError::MissingChunk { signature, .. }) if &signature == b"blok"),
            "{:?}",
            cache.err()
        );
    }

    /// A negative tag count, cast to usize, reserved room for 2^64 entries.
    #[test]
    fn a_negative_tag_count_is_refused() {
        let mut children = minimal();
        children[0] = indx(-1, 0, &[]);
        let (cache, dir) = open("negative", &blob_index(&children));
        let _ = std::fs::remove_dir_all(&dir);
        assert!(matches!(cache, Err(TagReadError::NegativeCount { .. })), "{:?}", cache.err());
    }

    #[test]
    fn a_name_buffer_larger_than_its_chunk_is_refused() {
        let mut children = minimal();
        children[0] = indx(0, 0x7fff_0000, &[]);
        let (cache, dir) = open("names", &blob_index(&children));
        let _ = std::fs::remove_dir_all(&dir);
        assert!(matches!(cache, Err(TagReadError::SizeExceedsInput { .. })), "{:?}", cache.err());
    }

    /// A partition at slot 5 of a 2-slot array indexed past the vector.
    #[test]
    fn a_datum_past_the_maximum_count_is_refused() {
        let mut children = minimal();
        children[3] = blok(2, &[5]);
        let (cache, dir) = open("datum", &blob_index(&children));
        let _ = std::fs::remove_dir_all(&dir);
        assert!(matches!(cache, Err(TagReadError::DatumIndexOutOfRange { .. })), "{:?}", cache.err());
    }

    /// A partition-block slot index past a `part` array's maximum count.
    #[test]
    fn a_partition_block_past_the_maximum_count_is_refused() {
        let mut part = be(&[0]); // file index
        part.extend_from_slice(&[0; 60]); // LRUV persist header
        part.extend_from_slice(&array(1, 1));
        part.extend_from_slice(&be(&[3, 0, 1, 0, 0, 0, 0, BANG, DFT]));
        let mut children = minimal();
        children[1] = chunk(*b"tags", &chunk(*b"part", &part));
        let (cache, dir) = open("part", &blob_index(&children));
        let _ = std::fs::remove_dir_all(&dir);
        assert!(matches!(cache, Err(TagReadError::DatumIndexOutOfRange { .. })), "{:?}", cache.err());
    }

    /// Four billion partition slots claimed: only the slots the file actually
    /// fills are built, never the claimed count (nor even the 65,536 a 16-bit
    /// index could address).
    #[test]
    fn a_huge_maximum_count_allocates_only_addressable_slots() {
        let mut children = minimal();
        children[3] = blok(u32::MAX, &[0]);
        let (cache, dir) = open("huge-max", &blob_index(&children));
        let _ = std::fs::remove_dir_all(&dir);
        let cache = cache.expect("huge maximum count");
        assert!(cache.tag_blocks.partitions.len() <= 1, "{} slots built", cache.tag_blocks.partitions.len());
    }

    /// An unknown chunk claiming more bytes than its parent holds, placed
    /// before the index: the walk must name the overrun instead of skipping
    /// past `indx` and reporting it missing.
    #[test]
    fn an_oversized_unknown_chunk_is_refused_rather_than_hiding_its_siblings() {
        let mut unknown = b"mtdp".to_vec();
        unknown.extend_from_slice(&0u32.to_be_bytes());
        unknown.extend_from_slice(&0x0100_0000u32.to_be_bytes());
        let mut children = vec![unknown];
        children.extend(minimal());
        let (cache, dir) = open("oversized-unknown", &blob_index(&children));
        let _ = std::fs::remove_dir_all(&dir);
        assert!(matches!(cache, Err(TagReadError::SizeExceedsInput { .. })), "{:?}", cache.err());
    }

    /// A `tgin` claiming more than the file holds (a partial copy).
    #[test]
    fn a_truncated_index_file_names_the_overrun() {
        let mut bytes = blob_index(&minimal());
        bytes.truncate(bytes.len() - 8);
        let (cache, dir) = open("truncated-tgin", &bytes);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            matches!(cache, Err(TagReadError::SizeExceedsInput { chunk: "tgin", .. })),
            "{:?}",
            cache.err()
        );
    }

    /// Container chunks nested a hundred thousand deep, twelve bytes each.
    #[test]
    fn containers_nested_past_any_real_cache_are_refused() {
        let mut nested = Vec::new();
        for _ in 0..100_000 {
            nested = chunk(*b"mtag", &nested);
        }
        let (cache, dir) = open("nested", &blob_index(&[nested]));
        let _ = std::fs::remove_dir_all(&dir);
        assert!(matches!(cache, Err(TagReadError::NestingTooDeep { .. })), "{:?}", cache.err());
    }

    /// A whole cache built in the test — index, block table, tag heap and
    /// one partition blob — read back through every step of the
    /// resolution chain to the tag's bytes.
    ///
    /// Every handle carries its own salt, so a resolver that ignored the
    /// salts, or confused the partition handle with the datum handle,
    /// would land on nothing; the tag sits one page into its blob, so one
    /// that ignored the page index would read zeros.
    ///
    /// The tag itself is only the big-endian chunk skeleton a monolithic
    /// build stores — header, `tag!` and a trailing `want` — not a
    /// parseable tag. This crate writes tags little-endian only
    /// (`TagFile::write_to_bytes` ignores `TagFile::endian`), so a real
    /// big-endian tag cannot be produced here, and `read_tag`'s parse and
    /// resource hydration still need a real cache.
    #[test]
    fn a_synthetic_cache_resolves_its_one_tag_to_its_bytes() {
        // 64-byte header (`BLAM` big-endian at 60), a `tag!` chunk, a
        // `want` chunk; then page padding the reader must trim.
        let mut tag_bytes = vec![0u8; 60];
        tag_bytes.extend_from_slice(b"BLAM");
        tag_bytes.extend_from_slice(&chunk(*b"tag!", &[0x5A; 100]));
        tag_bytes.extend_from_slice(&chunk(*b"want", &[0x6B; 20]));
        let pages = tag_bytes.len().div_ceil(512) as u32 + 1;

        const GROUP: u32 = u32::from_be_bytes(*b"wind");
        const NAME: &str = r"environments\synthetic\breeze";
        let (partition_salt, datum_salt, heap_salt) = (0x1111u32, 0x2222u32, 0x3333u32);
        let wide = (u64::from(partition_salt << 16) << 32) | u64::from(datum_salt << 16);

        // `indx`: one entry, its name one byte into the buffer.
        let mut names = vec![0u8];
        names.extend_from_slice(NAME.as_bytes());
        names.push(0);
        let mut entry = be(&[GROUP, 0xAAAA, 0xBBBB]);
        entry.extend_from_slice(&wide.to_be_bytes());
        entry.extend_from_slice(&be(&[42, 1]));
        entry.extend_from_slice(&names);
        let index = indx(1, names.len() as i32, &entry);

        // `blok`: partition slot 0 -> block slot 0 -> tag heap entry 0, no
        // cache entry.
        let mut blok_body = vec![0; 48];
        blok_body.extend_from_slice(&array(4, 1));
        blok_body.extend_from_slice(&be(&[partition_salt << 16]));
        blok_body.extend_from_slice(&array(4, 1));
        blok_body.extend_from_slice(&be(&[datum_salt << 16, datum_salt << 16, 0, u32::MAX, 0, BANG]));
        blok_body.extend_from_slice(&be(&[DFT, BANG, DFT]));
        blok_body.extend_from_slice(b"load");

        // `tags`: heap entry 0 -> partition 0's block slot 0, which spans
        // `pages` pages from page 1 of `tags_7`.
        let hpls = chunk(*b"hpls", &be(&[1, 1, 0, heap_salt << 16]));
        let mut part = be(&[7]);
        part.extend_from_slice(&[0; 60]);
        part.extend_from_slice(&array(1, 1));
        part.extend_from_slice(&be(&[heap_salt << 16, heap_salt << 16, pages, 1, 0, 0, 0, BANG, DFT]));
        let tags = chunk(*b"tags", &[hpls, chunk(*b"ptls", &chunk(*b"part", &part))].concat());

        let children = vec![chunk(*b"mtfi", &chunk(*b"mtag", &[index, tags, chunk(*b"cash", &[]), chunk(*b"blok", &blok_body)].concat()))];
        let (cache, dir) = open("synthetic", &blob_index(&children));
        let mut blob = vec![0u8; 512];
        blob.extend_from_slice(&tag_bytes);
        blob.resize(512 + pages as usize * 512, 0);
        std::fs::write(dir.join("blobs/tags_7"), &blob).unwrap();

        let result = (|| {
            let cache = cache?;
            assert_eq!(cache.session_guid, [0x11; 16]);
            assert_eq!(cache.len(), 1);
            let entry = cache.find_tag(GROUP, NAME).expect("found by group and name").clone();
            assert_eq!((entry.id, entry.name_offset, entry.wide_block_index), (42, 1, wide));
            assert_eq!(cache.iter_tags().map(|e| e.name.as_str()).collect::<Vec<_>>(), [NAME]);

            let block = cache.resolve_tag_block(&entry).expect("the chain resolves");
            assert_eq!((block.file_index, block.offset, block.size), (7, 512, u64::from(pages) * 512));
            assert!(cache.resolve_cache_block(&entry).is_none(), "no pageable resources");

            // The page padding is trimmed back to the tag's own length.
            let bytes = cache.read_tag_bytes(&entry)?;
            assert_eq!(bytes, tag_bytes);

            // A handle with the wrong salt resolves to nothing.
            let mut stale = entry.clone();
            stale.wide_block_index ^= 1 << 16;
            assert!(cache.resolve_tag_block(&stale).is_none());
            assert!(matches!(cache.read_tag(&stale), Err(TagReadError::TagHasNoDataInCache { .. })));
            let mut other_partition = entry;
            other_partition.wide_block_index ^= 1 << 48;
            assert!(cache.resolve_tag_block(&other_partition).is_none());
            Ok::<(), TagReadError>(())
        })();
        let _ = std::fs::remove_dir_all(&dir);
        result.expect("the synthetic cache reads back");
    }

    /// A partition block whose extent runs far past its blob file.
    #[test]
    fn a_partition_block_past_its_file_is_refused() {
        let (cache, dir) = open("blob", &blob_index(&minimal()));
        let cache = cache.expect("minimal cache");
        std::fs::write(dir.join("blobs/tags_0"), [0u8; 64]).unwrap();
        let huge = cache.read_partition_bytes(PartitionKey::Tags(0), 0, 1 << 40);
        let fits = cache.read_partition_bytes(PartitionKey::Tags(0), 32, 32);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(matches!(huge, Err(TagReadError::SizeExceedsInput { .. })), "{:?}", huge.err());
        assert_eq!(fits.expect("in range").len(), 32);
    }
}

#[cfg(test)]
mod tag_size_tests {
    use super::actual_tag_size;
    use crate::error::TagReadError;

    /// A partition block shorter than the file header is reported as short,
    /// not as a `BLAM` signature that was never read.
    #[test]
    fn a_block_shorter_than_the_header_is_a_short_read() {
        let outcome = actual_tag_size(&[0u8; 10], 0);
        assert!(
            matches!(outcome, Err(TagReadError::ChunkSizeMismatch { ended_at: 10, expected_end: 64, .. })),
            "{outcome:?}"
        );
    }

    /// A header, a 4-byte `tag!` chunk and a 2-byte `want` chunk.
    fn block() -> Vec<u8> {
        let mut bytes = vec![0u8; 64];
        for (signature, content) in [(b"tag!", &[1u8, 2, 3, 4][..]), (b"want", &[5, 6][..])] {
            bytes.extend_from_slice(signature);
            bytes.extend_from_slice(&0u32.to_be_bytes());
            bytes.extend_from_slice(&(content.len() as u32).to_be_bytes());
            bytes.extend_from_slice(content);
        }
        bytes
    }

    #[test]
    fn a_whole_block_measures_to_its_last_chunk_and_a_padded_one_ignores_the_padding() {
        let mut bytes = block();
        assert_eq!(actual_tag_size(&bytes, 0).unwrap(), bytes.len());
        let length = bytes.len();
        bytes.resize(length + 32, 0);
        assert_eq!(actual_tag_size(&bytes, 0).unwrap(), length);
    }

    /// Cut anywhere inside the `tag!` chunk, the block is short. Cut inside
    /// the optional `want` chunk's header, the tag ends at `tag!`; inside its
    /// content, it is short. None of it panics.
    #[test]
    fn a_block_cut_at_any_length_is_short_or_ends_at_a_whole_chunk() {
        let bytes = block();
        let tag_end = 64 + 12 + 4;
        for length in 0..bytes.len() {
            let outcome = actual_tag_size(&bytes[..length], 0);
            if (tag_end..tag_end + 12).contains(&length) {
                assert_eq!(outcome.unwrap(), tag_end, "cut at {length}");
            } else {
                assert!(matches!(outcome, Err(TagReadError::ChunkSizeMismatch { .. })), "cut at {length}: {outcome:?}");
            }
        }
    }

    /// A chunk size near `u32::MAX` is past the end, not a wrapped offset.
    #[test]
    fn a_chunk_claiming_more_than_the_block_is_short() {
        let mut bytes = block();
        bytes[64 + 8..64 + 12].copy_from_slice(&u32::MAX.to_be_bytes());
        assert!(matches!(actual_tag_size(&bytes, 0), Err(TagReadError::ChunkSizeMismatch { .. })));
    }
}

#[cfg(test)]
mod hydrate_warning_tests {
    use super::keep_hydrate_failure;
    use crate::render_geometry::HydrateError;
    use crate::TagFile;

    fn new_tag() -> TagFile {
        TagFile::new(crate::test_kits::definition("halo3_mcc/collision_model.json")).expect("a new Halo 3 tag")
    }

    /// A geometry that will not hydrate still lets the tag load, but the
    /// reason is kept for the caller to show, not dropped.
    #[test]
    fn a_hydrate_failure_becomes_a_read_warning_not_silence() {
        let mut tag = new_tag();
        keep_hydrate_failure(
            &mut tag,
            Err(HydrateError::UnknownVertexType { name: "mystery".into(), stride: 52 }),
        );
        assert_eq!(tag.read_warnings().len(), 1);
        let warning = &tag.read_warnings()[0];
        assert!(warning.contains("mystery") && warning.contains("52"), "{warning}");
    }

    #[test]
    fn a_clean_hydrate_leaves_no_warning() {
        let mut tag = new_tag();
        keep_hydrate_failure(&mut tag, Ok(3));
        assert!(tag.read_warnings().is_empty());
    }
}

#[cfg(test)]
mod hydrate_resource_tests {
    use super::hydrate_resource_chunk;
    use crate::data::TagResourceChunk;

    /// A v3 `tgxc` payload with no body: the 8-byte prefix and a header naming
    /// the primary region `(primary_at, primary_size)` and the secondary one
    /// `(secondary_at, secondary_size)`.
    fn xsync(primary_at: u32, primary_size: u32, secondary_at: u32, secondary_size: u32) -> TagResourceChunk {
        let mut payload = vec![0u8; 8];
        for word in [primary_at, primary_size, secondary_at, secondary_size, 0, 0, 0, 0, 0] {
            payload.extend_from_slice(&word.to_be_bytes());
        }
        TagResourceChunk::Xsync { version: 3, payload }
    }

    fn cache_block() -> Vec<u8> {
        (0..=255u8).collect()
    }

    /// The exploded buffer is the secondary region then the primary one, each
    /// read with its own offset and its own size. Pairing an offset with the
    /// other region's size, which this once did, fails here.
    #[test]
    fn a_two_region_resource_explodes_secondary_then_primary() {
        let bytes = cache_block();
        let mut chunk = xsync(0, 100, 128, 50);
        hydrate_resource_chunk(&mut chunk, &bytes).unwrap();
        let TagResourceChunk::Exploded { exploded, xsync_state, .. } = &chunk else {
            panic!("the resource stayed unhydrated");
        };
        let expected: Vec<u8> = bytes[128..178].iter().chain(&bytes[..100]).copied().collect();
        assert_eq!(exploded, &expected);
        assert!(xsync_state.is_some(), "the state is kept for the struct views");
    }

    /// A region past the cache block leaves the resource as it was, payload
    /// intact, for its consumer to report as missing data.
    #[test]
    fn a_region_past_the_cache_block_leaves_the_resource_unhydrated() {
        let bytes = cache_block();
        let mut chunk = xsync(0, 100, 230, 50);
        let before = match &chunk {
            TagResourceChunk::Xsync { payload, .. } => payload.clone(),
            _ => unreachable!(),
        };
        hydrate_resource_chunk(&mut chunk, &bytes).unwrap();
        assert!(
            matches!(&chunk, TagResourceChunk::Xsync { version: 3, payload } if *payload == before),
            "an out-of-range region must not explode"
        );
    }

    /// A resource with one region reads just that one.
    #[test]
    fn a_one_region_resource_explodes_to_its_primary_bytes() {
        let bytes = cache_block();
        let mut chunk = xsync(16, 32, 0, 0);
        hydrate_resource_chunk(&mut chunk, &bytes).unwrap();
        assert!(matches!(&chunk, TagResourceChunk::Exploded { exploded, .. } if exploded[..] == bytes[16..48]));
    }
}
