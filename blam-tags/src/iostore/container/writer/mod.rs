//! Minimal writer for **override/overlay** UE5 IoStore containers (v8,
//! unencrypted, single-partition, uncompressed).
//!
//! An override container replaces specific chunks of a shipping game by reusing
//! their exact [`FIoChunkId`]s; mounted at higher priority (a `_P` suffix) the
//! engine resolves those ids to our bytes (last-mounted-wins). It carries no
//! `ContainerHeader` — the base game already supplies the package-store entry;
//! serving raw chunks by id is sufficient (this mirrors retoc's `pack-raw`).
//!
//! Every override is written as the standard IoStore **triplet**: `.utoc` +
//! `.ucas` + a `.pak` stub. The stock UE loader (`FPakPlatformFile`) discovers
//! containers by scanning `Paks/*.pak` and derives the `.utoc`/`.ucas` from that
//! path, so the (empty) `.pak` is required for the container to be mounted at
//! all — see `empty_pak_stub`.
//!
//! All chunks are stored uncompressed (compression method 0), so no Oodle
//! *encoder* is needed. Layout matches [`crate::iostore::IoStoreArchive`] exactly and is
//! validated by round-tripping through it.

use crate::iostore::imports::ImportTarget;
use crate::iostore::ue_types::FPackageObjectIndex;
use crate::iostore::zen::FZenPackageHeader;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::{BufWriter, Cursor, Write};
use std::path::Path;

use super::header::{EIoContainerHeaderVersion, FIoContainerHeader, StoreEntry};
use crate::iostore::package::ue_types::{FIoContainerId, FPackageId};
use crate::io::atomic::{self, Commit};
use crate::iostore::{Entry, FIoChunkId, IoStoreArchive, IoStoreError, Result};
pub use crate::iostore::package::cityhash::{cityhash64, container_id_from_name};

/// `EIoChunkType` raw on-disk bytes (UE5 numbering, version 8).
pub const CHUNK_TYPE_EXPORT_BUNDLE_DATA: u8 = 1;
pub use crate::iostore::CHUNK_TYPE_BULK_DATA;
const CHUNK_TYPE_CONTAINER_HEADER: u8 = 6;

/// Build a 12-byte `FIoChunkId`: `[package_id u64 LE][index u16 BE][0][type]`.
///
/// The index is big-endian because UE's `CreateIoChunkId` stores it in network
/// order; [`IoStoreArchive::read_bulk_for`] looks a bulk chunk up the same way.
pub fn make_chunk_id(package_id: u64, index: u16, chunk_type: u8) -> FIoChunkId {
    let mut b = [0u8; 12];
    b[0..8].copy_from_slice(&package_id.to_le_bytes());
    b[8..10].copy_from_slice(&index.to_be_bytes());
    b[11] = chunk_type;
    FIoChunkId(b)
}

const COMPRESSION_BLOCK_SIZE: u64 = 0x10000;
const HEADER_SIZE: usize = 144;

/// Accumulates chunks (id + uncompressed bytes) and writes a `.utoc`/`.ucas`
/// override container.
pub struct OverrideContainerWriter {
    mount_point: String,
    chunks: Vec<(FIoChunkId, Vec<u8>)>,
    /// Packages this container declares (for the ContainerHeader's package
    /// store). Needed so a *new* package is locatable by the engine.
    packages: Vec<(FPackageId, StoreEntry)>,
    /// Package-name → new-id redirects (renames): existing references to the
    /// old name resolve to the new package.
    redirects: Vec<(String, FPackageId)>,
}

impl OverrideContainerWriter {
    /// `mount_point` is stored in the header only for completeness; an id-based
    /// override doesn't need a directory index. `"../../../"` matches the game.
    pub fn new(mount_point: impl Into<String>) -> Self {
        Self {
            mount_point: mount_point.into(),
            chunks: Vec::new(),
            packages: Vec::new(),
            redirects: Vec::new(),
        }
    }

    /// Add a chunk, reusing the original `id` verbatim (as read from the base
    /// container via [`crate::iostore::IoStoreArchive::chunk_id`]).
    pub fn add_chunk(&mut self, id: FIoChunkId, data: Vec<u8>) {
        self.chunks.push((id, data));
    }

    /// Add a package chunk (a `.uasset` ExportBundleData) and register it in the
    /// container's package store, so a newly-created package can be located.
    pub fn add_package(
        &mut self,
        id: FIoChunkId,
        data: Vec<u8>,
        package_id: FPackageId,
        store: StoreEntry,
    ) {
        self.chunks.push((id, data));
        self.packages.push((package_id, store));
    }

    /// Redirect an old package name to a new package id (for renames).
    pub fn add_redirect(&mut self, old_package_name: &str, new_id: FPackageId) {
        self.redirects.push((old_package_name.to_string(), new_id));
    }

    /// Write the container. `utoc_path` must end in `.utoc`; the sibling
    /// `.ucas` is written alongside. The container id is derived from the file
    /// stem (CityHash64 of its lowercased UTF-16 name), matching the engine.
    pub fn write(&self, utoc_path: &Path) -> Result<()> {
        let stem = utoc_path
            .file_stem()
            .and_then(|s| s.to_str())
            .ok_or(IoStoreError::Truncated("utoc path has no stem"))?;
        let container_id = container_id_from_name(stem);

        // Two chunks under one id make a TOC the game resolves arbitrarily and
        // the in-place writer refuses forever after, so refuse it here instead.
        let mut seen = std::collections::HashSet::with_capacity(self.chunks.len());
        if self.chunks.iter().any(|(id, _)| !seen.insert(id.0)) {
            return Err(IoStoreError::Package("the container would hold a chunk id twice"));
        }

        // Build the ContainerHeader chunk when this container declares packages
        // or redirects (create/rename). Serialized + 16-byte aligned, written as
        // a chunk with id create(container_id, 0, ContainerHeader).
        let header_chunk: Option<(FIoChunkId, Vec<u8>)> =
            if self.packages.is_empty() && self.redirects.is_empty() {
                None
            } else {
                // A version the target build rejects would escape silently from
                // here; nothing downstream checks it.
                if crate::iostore::compat::check_writable_container_header_version(
                    EIoContainerHeaderVersion::SoftPackageReferences,
                )
                .is_err()
                {
                    return Err(IoStoreError::Package(
                        "unsupported container header version",
                    ));
                }
                let mut header = FIoContainerHeader::new(
                    EIoContainerHeaderVersion::SoftPackageReferences,
                    FIoContainerId(container_id),
                );
                for (pid, store) in &self.packages {
                    header.add_package(*pid, store.clone());
                }
                for (name, nid) in &self.redirects {
                    header
                        .add_package_redirect(name, *nid)
                        .map_err(|e| IoStoreError::package_because("failed to add package redirect", e))?;
                }
                let mut buf = std::io::Cursor::new(Vec::new());
                header
                    .serialize(&mut buf)
                    .map_err(|e| IoStoreError::package_because("failed to serialize container header", e))?;
                let mut bytes = buf.into_inner();
                let aligned = (bytes.len() + 15) & !15; // 16-byte align
                bytes.resize(aligned, 0);
                Some((
                    make_chunk_id(container_id, 0, CHUNK_TYPE_CONTAINER_HEADER),
                    bytes,
                ))
            };

        // --- .ucas + per-chunk TOC arrays ---
        //
        // The `.ucas` streams to a temporary sibling and every file is only
        // renamed into place once all three are complete, so a failure part
        // way leaves whatever was at the destination (an installed copy of the
        // mod, say) whole rather than a new `.ucas` beside an old `.utoc`.
        let ucas_path = utoc_path.with_extension("ucas");
        let (ucas_temp, ucas_file) = atomic::create_temp_sibling(&ucas_path)?;
        let staged = self.write_staged(ucas_file, container_id, header_chunk.as_ref());
        match staged {
            Ok(toc) => {
                let installed = (|| -> Result<()> {
                    atomic::commit_temp(&ucas_temp, &ucas_path, Commit::Rename)?;
                    atomic_replace_file(utoc_path, &toc)?;
                    // The stock-UE loader discovers containers by scanning
                    // `Paks/*.pak` and derives the `.utoc`/`.ucas` from that
                    // path, so without a `.pak` next to us the override is
                    // never mounted.
                    atomic_replace_file(&utoc_path.with_extension("pak"), &empty_pak_stub())
                })();
                if installed.is_err() {
                    let _ = std::fs::remove_file(&ucas_temp);
                }
                installed
            }
            Err(error) => {
                let _ = std::fs::remove_file(&ucas_temp);
                Err(error)
            }
        }
    }

    /// Stream the chunks to the staging `.ucas` and return the TOC that
    /// describes it.
    fn write_staged(
        &self,
        ucas_temp: std::fs::File,
        container_id: u64,
        header_chunk: Option<&(FIoChunkId, Vec<u8>)>,
    ) -> Result<Vec<u8>> {
        let entry_count = self.chunks.len() + header_chunk.is_some() as usize;
        let mut ucas = BufWriter::new(ucas_temp);
        let mut ucas_offset: u64 = 0;

        let mut chunk_ids = Vec::with_capacity(entry_count * 12);
        let mut offset_lengths = Vec::with_capacity(entry_count * 10);
        let mut blocks: Vec<[u8; 12]> = Vec::new();
        let mut metas = Vec::with_capacity(entry_count * 24);

        for (id, data) in self.chunks.iter().chain(header_chunk) {
            let start_block = blocks.len() as u64;
            // Split into 64 KiB uncompressed blocks written straight to .ucas.
            let mut written = 0usize;
            while written < data.len() {
                let end = (written + COMPRESSION_BLOCK_SIZE as usize).min(data.len());
                let block = &data[written..end];
                ucas.write_all(block)?;
                blocks.push(encode_block(
                    ucas_offset,
                    block.len() as u32,
                    block.len() as u32,
                    0,
                ));
                ucas_offset += block.len() as u64;
                written = end;
            }
            chunk_ids.extend_from_slice(id.bytes());
            // Logical offset is block-aligned; physical offset lives in blocks.
            offset_lengths.extend_from_slice(&encode_offset_length(
                start_block * COMPRESSION_BLOCK_SIZE,
                data.len() as u64,
            ));
            // v8 meta: 20-byte Blake3 of the uncompressed chunk + flags + pad.
            let hash = blake3::hash(data);
            metas.extend_from_slice(&hash.as_bytes()[..20]);
            metas.push(0); // flags
            metas.extend_from_slice(&[0u8; 3]); // pad
        }
        ucas.flush()?;
        ucas.get_ref().sync_all()?;
        drop(ucas);

        // --- .utoc ---
        let mut toc = Vec::with_capacity(HEADER_SIZE + chunk_ids.len() + blocks.len() * 12);
        write_header(
            &mut toc,
            entry_count as u32,
            blocks.len() as u32,
            container_id,
        );
        toc.extend_from_slice(&chunk_ids);
        toc.extend_from_slice(&offset_lengths);
        for b in &blocks {
            toc.extend_from_slice(b);
        }
        // No compression method names (all method 0), no directory index (id
        // override), no signatures. Meta array closes it out.
        toc.extend_from_slice(&metas);

        // mount_point kept for API symmetry; unused without a directory index.
        let _ = &self.mount_point;
        Ok(toc)
    }
}

/// Build a minimal, empty UE5 `.pak` stub to sit beside an override container.
///
/// Campaign Evolved (stock UE5 `FPakPlatformFile`) discovers containers by
/// scanning `Paks/*.pak` and derives the sibling `.utoc`/`.ucas` from the `.pak`
/// path — so an IoStore override is only ever mounted when a `.pak` exists next
/// to it. The game's own IoStore-only chunks ship exactly this: a 339-byte pak
/// carrying zero file entries (all real data lives in the `.ucas`). We generate
/// the same thing clean-room.
///
/// `PakFileVersion 11`, unencrypted, mount point `/`, zero entries, with the
/// present-but-empty PathHash + FullDirectory sub-indexes UnrealPak emits. The
/// pak encodes nothing about the mod (its name or chunks), so a single stub
/// serves every override; only the on-disk filename (`<stem>_P.pak`) matters for
/// discovery. Layout matches the shipped stubs byte-for-byte apart from the
/// (arbitrary) `PathHashSeed` and the index hash that depends on it.
fn empty_pak_stub() -> Vec<u8> {
    use sha1::{Digest, Sha1};
    fn sha1(bytes: &[u8]) -> [u8; 20] {
        let mut h = Sha1::new();
        h.update(bytes);
        h.finalize().into()
    }

    const MAGIC: u32 = 0x5A6F_12E1;
    const VERSION: i32 = 11; // PakFileVersion matching the game's own stubs

    // Empty secondary indexes: the path-hash index is a single u64 count (0),
    // the full-directory index a single i32 count (0).
    let path_hash_index = 0u64.to_le_bytes().to_vec(); // 8 bytes
    let full_dir_index = 0i32.to_le_bytes().to_vec(); // 4 bytes

    // Primary index. Its tail after `PathHashSeed` is a fixed 88 bytes:
    //   hasPHI(4) + PHIOffset(8) + PHISize(8) + PHIHash(20)
    // + hasFDI(4) + FDIOffset(8) + FDISize(8) + FDIHash(20)
    // + EncodedEntriesSize(4) + NumFiles(4)
    let mount: &[u8] = b"/\0"; // FString: 2 chars incl. null terminator
    let mut primary = Vec::new();
    primary.extend_from_slice(&(mount.len() as i32).to_le_bytes()); // MountPoint len
    primary.extend_from_slice(mount);
    primary.extend_from_slice(&0i32.to_le_bytes()); // NumEntries
    primary.extend_from_slice(&0u64.to_le_bytes()); // PathHashSeed (arbitrary)
    let primary_size = primary.len() + 88;
    // PHI/FDI offsets are absolute; the primary index sits at file offset 0.
    let phi_offset = primary_size as i64;
    let fdi_offset = (primary_size + path_hash_index.len()) as i64;
    primary.extend_from_slice(&1i32.to_le_bytes()); // bReaderHasPathHashIndex
    primary.extend_from_slice(&phi_offset.to_le_bytes());
    primary.extend_from_slice(&(path_hash_index.len() as i64).to_le_bytes());
    primary.extend_from_slice(&sha1(&path_hash_index));
    primary.extend_from_slice(&1i32.to_le_bytes()); // bReaderHasFullDirectoryIndex
    primary.extend_from_slice(&fdi_offset.to_le_bytes());
    primary.extend_from_slice(&(full_dir_index.len() as i64).to_le_bytes());
    primary.extend_from_slice(&sha1(&full_dir_index));
    primary.extend_from_slice(&0i32.to_le_bytes()); // EncodedPakEntries size
    primary.extend_from_slice(&0i32.to_le_bytes()); // NumFiles
    debug_assert_eq!(primary.len(), primary_size);

    let index_hash = sha1(&primary);

    let mut pak =
        Vec::with_capacity(primary.len() + path_hash_index.len() + full_dir_index.len() + 221);
    pak.extend_from_slice(&primary);
    pak.extend_from_slice(&path_hash_index);
    pak.extend_from_slice(&full_dir_index);
    // Footer (`FPakInfo`), 221 bytes.
    pak.extend_from_slice(&[0u8; 16]); // EncryptionKeyGuid (unencrypted)
    pak.push(0); // bEncryptedIndex
    pak.extend_from_slice(&MAGIC.to_le_bytes());
    pak.extend_from_slice(&VERSION.to_le_bytes());
    pak.extend_from_slice(&0i64.to_le_bytes()); // IndexOffset
    pak.extend_from_slice(&(primary.len() as i64).to_le_bytes()); // IndexSize
    pak.extend_from_slice(&index_hash);
    pak.extend_from_slice(&[0u8; 5 * 32]); // compression method names (none)
    pak
}

/// Write the fixed 144-byte `FIoStoreTocHeader`.
fn write_header(out: &mut Vec<u8>, entry_count: u32, block_count: u32, container_id: u64) {
    let start = out.len();
    out.extend_from_slice(b"-==--==--==--==-"); // magic (16)
    out.push(8); // version = ReplaceIoChunkHashWithIoHash
    out.push(0); // reserved0
    out.extend_from_slice(&0u16.to_le_bytes()); // reserved1
    out.extend_from_slice(&(HEADER_SIZE as u32).to_le_bytes()); // toc_header_size
    out.extend_from_slice(&entry_count.to_le_bytes());
    out.extend_from_slice(&block_count.to_le_bytes());
    out.extend_from_slice(&12u32.to_le_bytes()); // compressed block entry size
    out.extend_from_slice(&0u32.to_le_bytes()); // compression method name count
    out.extend_from_slice(&32u32.to_le_bytes()); // compression method name length
    out.extend_from_slice(&(COMPRESSION_BLOCK_SIZE as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // directory index size
    out.extend_from_slice(&1u32.to_le_bytes()); // partition count
    out.extend_from_slice(&container_id.to_le_bytes());
    out.extend_from_slice(&[0u8; 16]); // encryption key guid
    out.extend_from_slice(&0x08u32.to_le_bytes()); // container flags = Indexed
    out.extend_from_slice(&0u32.to_le_bytes()); // perfect-hash seeds count
    out.extend_from_slice(&u64::MAX.to_le_bytes()); // partition size
    out.extend_from_slice(&0u32.to_le_bytes()); // chunks-without-perfect-hash count
    out.extend_from_slice(&0u32.to_le_bytes()); // reserved7
    out.extend_from_slice(&[0u8; 40]); // reserved8 (5 x u64)
    debug_assert_eq!(out.len() - start, HEADER_SIZE);
}

/// `FIoOffsetAndLength`: 5-byte big-endian offset + 5-byte big-endian length.
fn encode_offset_length(offset: u64, length: u64) -> [u8; 10] {
    let mut b = [0u8; 10];
    b[0..5].copy_from_slice(&be40(offset));
    b[5..10].copy_from_slice(&be40(length));
    b
}

fn be40(v: u64) -> [u8; 5] {
    [
        (v >> 32) as u8,
        (v >> 24) as u8,
        (v >> 16) as u8,
        (v >> 8) as u8,
        v as u8,
    ]
}

/// `FIoStoreTocCompressedBlockEntry`: u64 { offset:40, compressed_size:24 } +
/// u32 { uncompressed_size:24, method:8 }, little-endian.
fn encode_block(offset: u64, comp_size: u32, raw_size: u32, method: u8) -> [u8; 12] {
    let v = (offset & ((1u64 << 40) - 1)) | (((comp_size as u64) & ((1 << 24) - 1)) << 40);
    let u = (raw_size & ((1u32 << 24) - 1)) | ((method as u32) << 24);
    let mut b = [0u8; 12];
    b[0..8].copy_from_slice(&v.to_le_bytes());
    b[8..12].copy_from_slice(&u.to_le_bytes());
    b
}

/// Patch a tag's paired `.uasset` (UE5 Zen package) so its bulk-data map's
/// `SerialSize` matches a new `.ubulk` length. Required for **size-changing**
/// tag edits: UE reads the tag's byte length from here, not from the IoStore
/// chunk length, so a size change corrupts unless this is updated too.
///
/// Locates the single bulk-data entry without parsing the name map: the map
/// ends at `imported_public_export_hashes_offset` (summary field at 0x18), so
/// for one 32-byte entry `SerialSize` is 16 bytes before that. Verifies the
/// entry's signature (`DuplicateSerialOffset == -1`, map size 32, current
/// `SerialSize == old_len`) and refuses to patch anything unexpected. Does not
/// change the package's total length.
pub fn patch_uasset_serial_size(uasset: &mut [u8], old_len: u64, new_len: u64) -> Result<()> {
    if uasset.len() < 0x1c {
        return Err(IoStoreError::Package("too small for a Zen summary"));
    }
    let ipeh = i32::from_le_bytes(uasset[0x18..0x1c].try_into().unwrap());
    if ipeh < 40 || ipeh as usize > uasset.len() {
        return Err(IoStoreError::Package(
            "bad imported_public_export_hashes_offset",
        ));
    }
    let ipeh = ipeh as usize;
    let rd = |off: usize| u64::from_le_bytes(uasset[off..off + 8].try_into().unwrap());

    let map_size = rd(ipeh - 40); // int64 BulkDataMapSize
    let dup = rd(ipeh - 24); // DuplicateSerialOffset (single entry => -1)
    let serial_size_off = ipeh - 16; // SerialSize
    let cur = rd(serial_size_off);
    if map_size != 32 {
        return Err(IoStoreError::Package(
            "expected exactly one bulk-data entry",
        ));
    }
    if dup != u64::MAX {
        return Err(IoStoreError::Package("bulk-data entry signature mismatch"));
    }
    if cur != old_len {
        return Err(IoStoreError::Package(
            "current SerialSize != old .ubulk length",
        ));
    }
    uasset[serial_size_off..serial_size_off + 8].copy_from_slice(&new_len.to_le_bytes());
    Ok(())
}

/// The complete input to [`duplicate_tag_in_place_with`].
///
/// `source_uasset` is intentionally independent of `archive`: a mounted
/// lower-priority provider may supply the wrapper while `archive` is the exact
/// container that receives the new chunks. The two destination filenames are
/// explicit because an indexless mod has no directory resource from which to
/// infer them.
pub struct InPlaceTagDuplicate<'a> {
    pub source_uasset: &'a [u8],
    pub tag_bytes: &'a [u8],
    pub destination_package_path: &'a str,
    pub destination_uasset_path: &'a str,
    pub destination_ubulk_path: &'a str,
}

/// Clone a Campaign Evolved tag package into the exact existing IoStore
/// container represented by `archive`.
///
/// The operation appends all replacement/new bytes to the sibling `.ucas`,
/// then atomically replaces only the `.utoc`. Existing chunks, compression
/// blocks, and directory entries are retained. If reopen or validation fails,
/// the original `.utoc` is restored; an appended UCAS tail can therefore remain
/// only as unreachable dead space.
///
/// A perfect-hash table in the target is **dropped** rather than carried over —
/// see `plan_toc_append` for why an appended entry invalidates one.
pub fn duplicate_tag_in_place_with(
    archive: &IoStoreArchive,
    utoc_path: &Path,
    request: &InPlaceTagDuplicate<'_>,
) -> Result<()> {
    duplicate_tag_in_place_impl(archive, utoc_path, request, None)
}

/// Identity of a tag package to retire from the container that holds it.
///
/// Deliberately narrower than [`InPlaceTagDuplicate`]: the chunk ids are derived
/// from `package_path` exactly as duplication derived them, so there is no
/// second source of truth to disagree with the first.
pub struct InPlaceTagDeletion<'a> {
    /// The UE package path whose `.uasset` and `.ubulk` chunks are retired,
    /// e.g. `/Game/Tags/objects/copy-biped`.
    pub package_path: &'a str,
    /// How many chunks the container held before this caller ever appended to
    /// it. Both target chunks must sit at or past that index.
    ///
    /// This is the only provenance evidence that can exist: a `.utoc` records
    /// nothing about who wrote a chunk, and membership of the
    /// chunks-without-perfect-hash list proves nothing either — the cooking
    /// writer puts shipped chunks there whenever a seed bucket's search fails.
    /// `None` skips the check and trusts the caller entirely.
    pub minimum_appended_index: Option<u32>,
    /// When set, the delete only proceeds if these are exactly the directory
    /// paths currently pointing at the two chunks.
    pub expected_uasset_path: Option<&'a str>,
    pub expected_ubulk_path: Option<&'a str>,
}

/// Retire a previously duplicated tag package from the exact existing IoStore
/// container represented by `archive`.
///
/// Index-stable by construction: the chunk count, every surviving chunk's
/// index, and every existing compression block are left exactly as they were,
/// because a TOC's perfect hash maps an id to a *slot* in the chunk-id array and
/// both the slot count and the slot contents are part of that mapping. Only the
/// two retired slots, the container header chunk, the directory index and the
/// overflow list change.
///
/// The `.ucas` is appended to (the rewritten container header) and never
/// truncated; the retired payload stays behind as dead space. The `.utoc` is
/// replaced atomically and restored if reopen or validation fails.
pub fn delete_tag_in_place_with(
    archive: &IoStoreArchive,
    utoc_path: &Path,
    request: &InPlaceTagDeletion<'_>,
) -> Result<()> {
    delete_tag_in_place_impl(archive, utoc_path, request, None)
}

/// A package to move to a new path inside the container that already holds it.
///
/// Deliberately general over packages rather than shaped like a tag. A tag is
/// exactly a `.uasset` and a `.ubulk`; an arbitrary cooked package can own
/// several bulk chunks, and its identity lives in an export that may not be the
/// first one. Both are handled here, and the tag case is just the two-chunk one.
pub struct InPlacePackageRename<'a> {
    /// The package as the container currently holds it,
    /// e.g. `/Game/Vehicles/Warthog/SM_Warthog`.
    pub old_package_path: &'a str,
    /// Where it should be. May differ in folder, in leaf, or in both.
    pub new_package_path: &'a str,
    /// Replacement export-bundle bytes, when the caller has a rebuilt package —
    /// so an edited document can be renamed in one transaction rather than
    /// saved and then moved. `None` carries the container's own bytes across
    /// with only the header rewritten.
    pub replacement_export_bundle: Option<&'a [u8]>,
    /// Replacement payload for the package's bulk-data chunk, for the same
    /// reason: a tag whose body was edited can be renamed in one transaction.
    ///
    /// Refused unless the package owns exactly one `BulkData` chunk and its
    /// header describes exactly one bulk-data entry starting at offset zero —
    /// otherwise "the new length" does not say which entry grew, and a wrong
    /// `SerialSize` reads the payload off the end of the chunk.
    pub replacement_bulk_data: Option<&'a [u8]>,
    /// How many chunks the container held before this caller ever appended to
    /// it. Every chunk of the package must sit at or past that index. Same
    /// provenance role, and the same limits, as [`InPlaceTagDeletion`].
    pub minimum_appended_index: Option<u32>,
    /// Install an old→new package redirect, so a name that pointed at the old
    /// path still resolves. Off for a move that should leave nothing behind.
    pub redirect: bool,
}

/// Move a package to a new path inside the exact container that holds it.
///
/// One transaction. Composing the existing duplicate and delete would not
/// merely perform worse — it does not work: `validate_delete_result` asserts the
/// chunk count is unchanged, which is false once the duplicate half has run;
/// delete-then-duplicate is impossible because the delete retires the very
/// `.uasset` the duplicate clones; and `resolve_tag_deletion` refuses to delete
/// anything a redirect points at, which the rename's own redirect creates.
///
/// A rename is not a metadata edit. `FPackageId` is a hash of the package path,
/// and every chunk id derives from it, so moving the path moves every chunk id
/// with it. What actually happens is: the package's chunks are re-emitted under
/// the new id, the old ones are retired as tombstones, the directory index is
/// rebuilt around the new paths, and the container header's store entry moves.
///
/// The `.ucas` is appended to and never truncated; the old payload stays behind
/// as dead space. The `.utoc` is replaced atomically and restored if anything
/// fails. A perfect-hash table in the target is **dropped** — see
/// `plan_toc_append`.
pub fn rename_package_in_place_with(
    archive: &IoStoreArchive,
    utoc_path: &Path,
    request: &InPlacePackageRename<'_>,
) -> Result<()> {
    rename_package_in_place_impl(archive, utoc_path, request, None)
}

/// Identity of a Campaign Evolved tag to move inside the container holding it.
///
/// A tag is a package plus a naming contract: `/Game/Tags/<path>-<group>`, where
/// the group half names the wrapper's `Blam<Group>TagDataAsset` class. Nothing
/// else distinguishes it, which is why this is a wrapper and not a second
/// implementation.
pub struct InPlaceTagRename<'a> {
    /// The tag's package path as the container holds it, e.g.
    /// `/Game/Tags/objects/characters/masterchief-biped`.
    pub old_package_path: &'a str,
    /// Where it should be. Same group; the name, the folder, or both may move.
    pub new_package_path: &'a str,
    /// Replacement tag body for the `.ubulk`, when the caller holds an edited
    /// document — so renaming a dirty tag does not have to be a save followed
    /// by a move. `None` carries the stored body across untouched.
    pub tag_bytes: Option<&'a [u8]>,
    /// Same provenance role, and the same limits, as [`InPlaceTagDeletion`].
    pub minimum_appended_index: Option<u32>,
    /// Install an old→new redirect so the old path still resolves.
    pub redirect: bool,
}

/// Move a tag to a new path inside the exact container that holds it.
///
/// Everything mechanical is [`rename_package_in_place_with`]; what this adds is
/// the one contract a tag has and a package does not. The group suffix is the
/// wrapper export's class — `-biped` is a `BlamBipedTagDataAsset` — and the
/// class is a script import hashed into the game's own binary, not something
/// the package path can redefine. So renaming across groups would produce a tag
/// the browser files under one group and the engine loads as another, and the
/// mismatch would not surface until load. Refused here rather than repaired.
///
/// Renaming *within* a group is the whole operation: `-biped` to `-biped`, any
/// name, any folder.
pub fn rename_tag_in_place_with(
    archive: &IoStoreArchive,
    utoc_path: &Path,
    request: &InPlaceTagRename<'_>,
) -> Result<()> {
    let old = crate::iostore::package::imports::split_tag_package(request.old_package_path)
        .ok_or(IoStoreError::Package(
            "the tag to rename is not at a /Game/Tags/<path>-<group> path",
        ))?;
    let new = crate::iostore::package::imports::split_tag_package(request.new_package_path)
        .ok_or(IoStoreError::Package(
            "the destination is not a /Game/Tags/<path>-<group> path",
        ))?;
    if !old.1.eq_ignore_ascii_case(new.1) {
        return Err(IoStoreError::Package(
            "a tag cannot be renamed into a different group",
        ));
    }

    rename_package_in_place_with(
        archive,
        utoc_path,
        &InPlacePackageRename {
            old_package_path: request.old_package_path,
            new_package_path: request.new_package_path,
            replacement_export_bundle: None,
            replacement_bulk_data: request.tag_bytes,
            minimum_appended_index: request.minimum_appended_index,
            redirect: request.redirect,
        },
    )
}

#[cfg(test)]
fn rename_package_in_place_with_failure_for_test(
    archive: &IoStoreArchive,
    utoc_path: &Path,
    request: &InPlacePackageRename<'_>,
    failure: DuplicateFailurePoint,
) -> Result<()> {
    rename_package_in_place_impl(archive, utoc_path, request, Some(failure))
}

/// Where to abort an in-place operation, so the rollback ladder can be tested at
/// every step. Shared by duplication and deletion — they run the same ladder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DuplicateFailurePoint {
    AfterAppend,
    AfterTocWrite,
    BeforeValidation,
}

#[cfg(test)]
fn duplicate_tag_in_place_with_failure_for_test(
    archive: &IoStoreArchive,
    utoc_path: &Path,
    request: &InPlaceTagDuplicate<'_>,
    failure: DuplicateFailurePoint,
) -> Result<()> {
    duplicate_tag_in_place_impl(archive, utoc_path, request, Some(failure))
}

#[cfg(test)]
fn delete_tag_in_place_with_failure_for_test(
    archive: &IoStoreArchive,
    utoc_path: &Path,
    request: &InPlaceTagDeletion<'_>,
    failure: DuplicateFailurePoint,
) -> Result<()> {
    delete_tag_in_place_impl(archive, utoc_path, request, Some(failure))
}

struct ClonedTagPackage {
    source_header: FZenPackageHeader,
    package: Vec<u8>,
    export_payload: Vec<u8>,
    store: StoreEntry,
    package_id: FPackageId,
    uasset_id: FIoChunkId,
    ubulk_id: FIoChunkId,
    object_name: String,
}

fn clone_tag_package(
    request: &InPlaceTagDuplicate<'_>,
    object_name: &str,
) -> Result<ClonedTagPackage> {
    use crate::iostore::compat::{CE_CONTAINER_HEADER_VERSION, CE_TOC_VERSION};

    if request.source_uasset.is_empty() {
        return Err(IoStoreError::Package("source .uasset is empty"));
    }
    let mut source_cursor = Cursor::new(request.source_uasset);
    let source_header = FZenPackageHeader::deserialize(
        &mut source_cursor,
        None,
        CE_TOC_VERSION,
        CE_CONTAINER_HEADER_VERSION,
        None,
    )
    .map_err(|e| IoStoreError::package_because("failed to parse source .uasset", e))?;
    if source_header.export_map.is_empty() {
        return Err(IoStoreError::Package("source .uasset has no export"));
    }
    if source_header.bulk_data.is_empty() {
        return Err(IoStoreError::Package("source .uasset has no bulk entry"));
    }

    let source_header_size = source_header.summary.header_size as usize;
    if source_header_size > request.source_uasset.len() {
        return Err(IoStoreError::Package(
            "source .uasset header exceeds its bytes",
        ));
    }
    for export in &source_header.export_map {
        let start = source_header_size
            .checked_add(export.cooked_serial_offset as usize)
            .ok_or(IoStoreError::Package("source export offset overflow"))?;
        let end = start
            .checked_add(export.cooked_serial_size as usize)
            .ok_or(IoStoreError::Package("source export size overflow"))?;
        if end > request.source_uasset.len() {
            return Err(IoStoreError::Package("source export exceeds its .uasset"));
        }
    }

    let export_payload = request.source_uasset[source_header_size..].to_vec();
    if request.tag_bytes.len() > i64::MAX as usize {
        return Err(IoStoreError::Package(
            "tag body is too large for SerialSize",
        ));
    }

    let mut cloned_header = source_header.clone();
    cloned_header.summary.name = cloned_header
        .name_map
        .store(request.destination_package_path);
    cloned_header.export_map[0].object_name = cloned_header.name_map.store(object_name);
    cloned_header.export_map[0].public_export_hash = crate::iostore::package::imports::public_export_hash(object_name);
    set_sole_bulk_serial_size(&mut cloned_header, request.tag_bytes.len() as i64)?;

    let mut store = StoreEntry::default();
    let mut serialized_header = Cursor::new(Vec::new());
    cloned_header
        .serialize(
            &mut serialized_header,
            &mut store,
            crate::iostore::compat::CE_CONTAINER_HEADER_VERSION,
        )
        .map_err(|e| IoStoreError::package_because("failed to serialize cloned .uasset", e))?;
    let mut package = serialized_header.into_inner();
    package.extend_from_slice(&export_payload);

    let package_id = FPackageId::from_name(request.destination_package_path);
    let uasset_id = make_chunk_id(package_id.0, 0, CHUNK_TYPE_EXPORT_BUNDLE_DATA);
    let ubulk_id = make_chunk_id(package_id.0, 0, CHUNK_TYPE_BULK_DATA);

    Ok(ClonedTagPackage {
        source_header,
        package,
        export_payload,
        store,
        package_id,
        uasset_id,
        ubulk_id,
        object_name: object_name.to_string(),
    })
}

fn validate_destination_path_forms(request: &InPlaceTagDuplicate<'_>) -> Result<String> {
    let package_path = request.destination_package_path;
    if !valid_package_path(package_path) {
        return Err(IoStoreError::Package("invalid destination package path"));
    }
    let uasset_path = request.destination_uasset_path;
    let ubulk_path = request.destination_ubulk_path;
    if !valid_container_path(uasset_path, ".uasset") || !valid_container_path(ubulk_path, ".ubulk")
    {
        return Err(IoStoreError::Package("invalid destination asset path"));
    }
    let uasset_stem = uasset_path
        .strip_suffix(".uasset")
        .ok_or(IoStoreError::Package("destination asset is not a .uasset"))?;
    let ubulk_stem = ubulk_path
        .strip_suffix(".ubulk")
        .ok_or(IoStoreError::Package("destination bulk is not a .ubulk"))?;
    if uasset_stem != ubulk_stem {
        return Err(IoStoreError::Package(
            "destination .uasset and .ubulk stems do not match",
        ));
    }
    let package_leaf = package_path
        .rsplit('/')
        .next()
        .ok_or(IoStoreError::Package("destination package has no leaf"))?;
    let asset_leaf = uasset_stem
        .rsplit('/')
        .next()
        .ok_or(IoStoreError::Package("destination asset has no leaf"))?;
    if package_leaf != asset_leaf {
        return Err(IoStoreError::Package(
            "destination package and asset leaves do not match",
        ));
    }
    let package_relative = package_path
        .strip_prefix("/Game/")
        .ok_or(IoStoreError::Package(
            "destination package is not a /Game path",
        ))?;
    let relative_matches = uasset_stem == package_relative
        || uasset_stem
            .strip_suffix(&format!("/{package_relative}"))
            .is_some();
    if !relative_matches {
        return Err(IoStoreError::Package(
            "destination asset path does not match package path",
        ));
    }
    Ok(package_leaf.to_string())
}

fn valid_package_path(path: &str) -> bool {
    path.starts_with("/Game/")
        && path.len() > "/Game/".len()
        && !path.contains('\\')
        && !path.contains("//")
        && !path.ends_with('/')
        && path
            .strip_prefix('/')
            .unwrap_or(path)
            .split('/')
            .all(|part| !part.is_empty() && part != "." && part != "..")
        && !path.ends_with(".uasset")
        && !path.ends_with(".ubulk")
}

fn valid_container_path(path: &str, extension: &str) -> bool {
    path.ends_with(extension)
        && !path.starts_with('/')
        && !path.contains('\\')
        && !path.contains("//")
        && path
            .split('/')
            .all(|part| !part.is_empty() && part != "." && part != "..")
}

const TOC_MAGIC_BYTES: &[u8; 16] = b"-==--==--==--==-";
const FLAG_TOC_ENCRYPTED: u32 = 0x02;
const FLAG_TOC_SIGNED: u32 = 0x04;
const TOC_HEADER_SIZE: usize = 144;
const TOC_META_SIZE: usize = 24;
const MAX_PACKED_BLOCK_VALUE: u64 = (1 << 24) - 1;
const MAX_PACKED_OFFSET: u64 = (1 << 40) - 1;

struct ParsedToc {
    original: Vec<u8>,
    entry_count: u32,
    block_count: u32,
    block_size: u64,
    directory_index_size: usize,
    container_id: u64,
    partition_size: u64,
    chunk_ids: Vec<FIoChunkId>,
    offset_lengths: Vec<[u8; 10]>,
    perfect_hash_seeds: Vec<u8>,
    chunks_without_perfect_hash: Vec<u8>,
    blocks: Vec<[u8; 12]>,
    compression_methods: Vec<u8>,
    directory_index: Vec<u8>,
    metas: Vec<[u8; TOC_META_SIZE]>,
    trailing: Vec<u8>,
}

struct TocAppendItem {
    chunk_index: u32,
    id: FIoChunkId,
    bytes: Vec<u8>,
    path: Option<String>,
}

struct NewTocChunk {
    id: FIoChunkId,
    bytes: Vec<u8>,
    path: Option<String>,
}

struct ExistingTocReplacement {
    chunk_index: u32,
    bytes: Vec<u8>,
}

/// A chunk slot retired in place: zero-length payload, retired id, and — this is
/// the point — the index itself stays occupied.
///
/// Removing the slot outright is not an option. A TOC's perfect hash resolves
/// `slot = Hash(seed, id) % entry_count` and then verifies `ChunkIds[slot] == id`,
/// so both the entry count and every chunk's position are part of the mapping.
/// Compacting the arrays would move unrelated chunks — the game's own — off the
/// slots their seeds point at.
struct TocTombstone {
    chunk_index: u32,
}

struct TocAppendPlan {
    items: Vec<TocAppendItem>,
    new_chunk_indices: Vec<u32>,
    retired_chunk_indices: Vec<u32>,
    /// Whether this plan discarded a perfect-hash table the source TOC had.
    dropped_perfect_hash: bool,
    new_toc: Vec<u8>,
}

/// `EIoChunkType::Invalid`. Nothing constructs a chunk id with this type —
/// [`make_chunk_id`] is only ever called with export-bundle, bulk-data, or
/// container-header — so a retired id can never be resolved, and can never
/// collide with a live chunk or with a later re-creation of the same package.
const RETIRED_CHUNK_TYPE: u8 = 0;

/// Retire a chunk id in place, stashing the original type in the pad byte so a
/// retired slot still says what it used to be.
fn retire_chunk_id(id: FIoChunkId) -> FIoChunkId {
    let mut bytes = id.0;
    bytes[10] = bytes[11];
    bytes[11] = RETIRED_CHUNK_TYPE;
    FIoChunkId(bytes)
}

/// Read the chunks-without-perfect-hash section as the index list it is.
fn toc_overflow_indices(bytes: &[u8]) -> Result<Vec<i32>> {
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

fn parse_toc(bytes: &[u8]) -> Result<ParsedToc> {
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
fn plan_toc_append(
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

struct DirectoryNode {
    name: Option<String>,
    children: BTreeMap<String, usize>,
    files: BTreeMap<String, u32>,
}

fn serialize_directory_index(original: &[u8], entries: &[Entry]) -> Result<Vec<u8>> {
    if original.is_empty() {
        return Err(IoStoreError::Truncated("missing source directory index"));
    }
    let mut cursor = 0usize;
    let mount = read_directory_fstring(original, &mut cursor)?;
    let mount_encoded = original[..cursor].to_vec();
    let mount_prefix = clean_mount_for_writer(&mount);
    let mut nodes = vec![DirectoryNode {
        name: None,
        children: BTreeMap::new(),
        files: BTreeMap::new(),
    }];

    for entry in entries {
        let relative = if mount_prefix.is_empty() {
            entry.path.as_str()
        } else {
            entry
                .path
                .strip_prefix(&mount_prefix)
                .and_then(|rest| rest.strip_prefix('/'))
                .ok_or(IoStoreError::Package(
                    "destination path does not match directory mount point",
                ))?
        };
        let parts: Vec<&str> = relative.split('/').collect();
        if parts.is_empty() || parts.iter().any(|part| part.is_empty()) {
            return Err(IoStoreError::Package(
                "directory index contains an empty path",
            ));
        }
        let mut node_index = 0usize;
        for (part_index, part) in parts.iter().enumerate() {
            let last = part_index + 1 == parts.len();
            if last {
                if nodes[node_index].children.contains_key(*part) {
                    return Err(IoStoreError::Package(
                        "directory index has a file/directory name collision",
                    ));
                }
                if nodes[node_index]
                    .files
                    .insert((*part).to_string(), entry.chunk_index)
                    .is_some()
                {
                    return Err(IoStoreError::Package(
                        "directory index contains a duplicate path",
                    ));
                }
            } else {
                if nodes[node_index].files.contains_key(*part) {
                    return Err(IoStoreError::Package(
                        "directory index has a file/directory name collision",
                    ));
                }
                let next = if let Some(next) = nodes[node_index].children.get(*part) {
                    *next
                } else {
                    let next = nodes.len();
                    nodes.push(DirectoryNode {
                        name: Some((*part).to_string()),
                        children: BTreeMap::new(),
                        files: BTreeMap::new(),
                    });
                    nodes[node_index].children.insert((*part).to_string(), next);
                    next
                };
                node_index = next;
            }
        }
    }

    let mut string_set = BTreeSet::new();
    for node in &nodes {
        if let Some(name) = &node.name {
            string_set.insert(name.clone());
        }
        string_set.extend(node.files.keys().cloned());
    }
    let strings: Vec<String> = string_set.into_iter().collect();
    let string_indices: BTreeMap<String, u32> = strings
        .iter()
        .enumerate()
        .map(|(index, value)| (value.clone(), index as u32))
        .collect();

    const INVALID: u32 = u32::MAX;
    let mut directories = vec![[INVALID; 4]; nodes.len()];
    for (index, node) in nodes.iter().enumerate() {
        if let Some(name) = &node.name {
            directories[index][0] = *string_indices
                .get(name)
                .ok_or(IoStoreError::Truncated("directory name string missing"))?;
        }
        let children: Vec<usize> = node.children.values().copied().collect();
        if let Some(first) = children.first() {
            directories[index][1] = *first as u32;
            for pair in children.windows(2) {
                directories[pair[0]][2] = pair[1] as u32;
            }
        }
    }

    let mut files: Vec<[u32; 3]> = Vec::with_capacity(entries.len());
    for (directory_index, node) in nodes.iter().enumerate() {
        let mut first_file = INVALID;
        let mut previous_file = None;
        for (name, chunk_index) in &node.files {
            let current = u32::try_from(files.len())
                .map_err(|e| IoStoreError::package_because("directory file count exceeds TOC format", e))?;
            let name_index = *string_indices
                .get(name)
                .ok_or(IoStoreError::Truncated("file name string missing"))?;
            files.push([name_index, INVALID, *chunk_index]);
            if let Some(previous) = previous_file {
                files[previous as usize][1] = current;
            } else {
                first_file = current;
            }
            previous_file = Some(current);
        }
        directories[directory_index][3] = first_file;
    }

    let directory_count = u32::try_from(directories.len())
        .map_err(|e| IoStoreError::package_because("directory count exceeds TOC format", e))?;
    let file_count = u32::try_from(files.len())
        .map_err(|e| IoStoreError::package_because("directory file count exceeds TOC format", e))?;
    let string_count = u32::try_from(strings.len())
        .map_err(|e| IoStoreError::package_because("directory string count exceeds TOC format", e))?;
    let mut out = Vec::new();
    out.extend_from_slice(&mount_encoded);
    out.extend_from_slice(&directory_count.to_le_bytes());
    for directory in directories {
        for field in directory {
            out.extend_from_slice(&field.to_le_bytes());
        }
    }
    out.extend_from_slice(&file_count.to_le_bytes());
    for file in files {
        for field in file {
            out.extend_from_slice(&field.to_le_bytes());
        }
    }
    out.extend_from_slice(&string_count.to_le_bytes());
    for string in strings {
        out.extend_from_slice(&encode_directory_fstring(&string)?);
    }
    Ok(out)
}

fn read_directory_fstring(bytes: &[u8], cursor: &mut usize) -> Result<String> {
    let length_bytes = bytes
        .get(*cursor..*cursor + 4)
        .ok_or(IoStoreError::Truncated("directory FString length"))?;
    let length = i32::from_le_bytes(length_bytes.try_into().unwrap());
    *cursor += 4;
    if length == 0 {
        return Ok(String::new());
    }
    if length > 0 {
        let count = length as usize;
        let raw = bytes
            .get(*cursor..*cursor + count)
            .ok_or(IoStoreError::Truncated("directory FString bytes"))?;
        *cursor += count;
        return Ok(String::from_utf8_lossy(
            raw.split(|byte| *byte == 0).next().unwrap_or_default(),
        )
        .into_owned());
    }
    let count = length
        .checked_neg()
        .ok_or(IoStoreError::Truncated("directory FString length overflow"))?
        as usize;
    let byte_count = count
        .checked_mul(2)
        .ok_or(IoStoreError::Truncated("directory FString size overflow"))?;
    let raw = bytes
        .get(*cursor..*cursor + byte_count)
        .ok_or(IoStoreError::Truncated("directory UTF-16 FString bytes"))?;
    *cursor += byte_count;
    let units: Vec<u16> = raw
        .as_chunks::<2>().0.iter()
        .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
        .collect();
    Ok(String::from_utf16_lossy(&units)
        .trim_end_matches('\0')
        .to_string())
}

fn encode_directory_fstring(value: &str) -> Result<Vec<u8>> {
    if value.is_ascii() {
        let bytes = value.as_bytes();
        let length = i32::try_from(bytes.len() + 1)
            .map_err(|e| IoStoreError::package_because("directory string is too long", e))?;
        let mut out = Vec::with_capacity(4 + bytes.len() + 1);
        out.extend_from_slice(&length.to_le_bytes());
        out.extend_from_slice(bytes);
        out.push(0);
        return Ok(out);
    }
    let units: Vec<u16> = value.encode_utf16().chain(std::iter::once(0)).collect();
    let length = i32::try_from(units.len())
        .map_err(|e| IoStoreError::package_because("directory string is too long", e))?;
    let mut out = Vec::with_capacity(4 + units.len() * 2);
    out.extend_from_slice(&(-length).to_le_bytes());
    for unit in units {
        out.extend_from_slice(&unit.to_le_bytes());
    }
    Ok(out)
}

fn clean_mount_for_writer(mount: &str) -> String {
    let mut value = mount;
    loop {
        if let Some(rest) = value.strip_prefix("../") {
            value = rest;
        } else if let Some(rest) = value.strip_prefix('/') {
            value = rest;
        } else {
            break;
        }
    }
    value.trim_end_matches('/').to_string()
}

/// The target `.utoc` as it is on disk now, proven to be the container
/// `archive` was opened from, byte for byte.
struct FreshToc {
    original_toc_bytes: Vec<u8>,
    toc: ParsedToc,
    /// Every live chunk id, for collision checks against additions.
    raw_ids: BTreeSet<[u8; 12]>,
}

/// The prologue every in-place edit shares: re-read the `.utoc`, refuse a
/// handle that no longer describes it (a game update, another tool, a second
/// editor), and refuse a TOC whose live chunk ids repeat.
///
/// Retired slots are left out of the duplicate check. A tombstone keeps its
/// package id and index, so retiring the same package twice (rename away and
/// back and away again, or delete and re-create and delete) leaves identical
/// tombstones behind; nothing resolves a retired id, so they are not an
/// ambiguity, and counting them locked the container against every later edit.
fn read_fresh_toc(archive: &IoStoreArchive, utoc_path: &Path) -> Result<FreshToc> {
    let original_toc_bytes = std::fs::read(utoc_path)?;
    if !archive.matches_utoc_path(utoc_path) || archive.toc_bytes() != original_toc_bytes {
        return Err(IoStoreError::Package(
            "archive handle is stale or targets another container",
        ));
    }
    let toc = parse_toc(&original_toc_bytes)?;
    if archive.chunk_count() != toc.entry_count {
        return Err(IoStoreError::Package("archive handle chunk count is stale"));
    }
    for (index, expected_id) in toc.chunk_ids.iter().enumerate() {
        if archive.chunk_id(index as u32)? != *expected_id {
            return Err(IoStoreError::Package("archive handle chunk ids are stale"));
        }
    }
    let mut raw_ids = BTreeSet::new();
    for id in toc.chunk_ids.iter().filter(|id| id.chunk_type() != RETIRED_CHUNK_TYPE) {
        if !raw_ids.insert(id.0) {
            return Err(IoStoreError::Package(
                "target TOC contains a duplicate chunk id",
            ));
        }
    }
    Ok(FreshToc { original_toc_bytes, toc, raw_ids })
}

fn duplicate_tag_in_place_impl(
    archive: &IoStoreArchive,
    utoc_path: &Path,
    request: &InPlaceTagDuplicate<'_>,
    failure: Option<DuplicateFailurePoint>,
) -> Result<()> {
    let object_name = validate_destination_path_forms(request)?;
    let FreshToc { original_toc_bytes, toc, raw_ids } = read_fresh_toc(archive, utoc_path)?;

    let cloned = clone_tag_package(request, &object_name)?;
    if toc
        .chunk_ids
        .iter()
        .any(|id| *id == cloned.uasset_id || *id == cloned.ubulk_id)
    {
        return Err(IoStoreError::Package("destination chunk id already exists"));
    }
    if archive.entries().iter().any(|entry| {
        entry.path == request.destination_uasset_path
            || entry.path == request.destination_ubulk_path
    }) {
        return Err(IoStoreError::Package("destination path already exists"));
    }

    let header_indices: Vec<u32> = toc
        .chunk_ids
        .iter()
        .enumerate()
        .filter_map(|(index, id)| {
            (id.chunk_type() == CHUNK_TYPE_CONTAINER_HEADER).then_some(index as u32)
        })
        .collect();
    if header_indices.len() > 1 {
        return Err(IoStoreError::Package(
            "target has multiple ContainerHeader chunks",
        ));
    }
    let new_header_id = make_chunk_id(toc.container_id, 0, CHUNK_TYPE_CONTAINER_HEADER);
    let (header_id, header_bytes, header_replacement) = if let Some(&header_index) =
        header_indices.first()
    {
        let header_id = toc.chunk_ids[header_index as usize];
        if header_id.package_id() != toc.container_id.to_le_bytes() {
            return Err(IoStoreError::Package(
                "ContainerHeader id does not match container id",
            ));
        }
        let old_header_bytes = archive.read_chunk(header_index)?;
        let mut header = FIoContainerHeader::deserialize(&mut Cursor::new(old_header_bytes), None)
            .map_err(|e| IoStoreError::package_because("container package-store header did not parse", e))?;
        if header.container_id.0 != toc.container_id {
            return Err(IoStoreError::Package(
                "ContainerHeader payload id does not match TOC",
            ));
        }
        crate::iostore::compat::check_writable_container_header_version(header.version)
            .map_err(|e| IoStoreError::package_because("unsupported container package-store header", e))?;
        if header.get_store_entry(cloned.package_id).is_some() {
            return Err(IoStoreError::Package(
                "destination package is already in the package store",
            ));
        }
        if let Some(hazard) = header.store_mutation_hazard() {
            return Err(IoStoreError::Package(hazard));
        }
        header.add_package(cloned.package_id, cloned.store.clone());
        let bytes = serialize_aligned_container_header(&header)?;
        (
            header_id,
            bytes,
            Some(ExistingTocReplacement {
                chunk_index: header_index,
                bytes: Vec::new(),
            }),
        )
    } else {
        if toc.chunk_ids.contains(&new_header_id) {
            return Err(IoStoreError::Package(
                "ContainerHeader chunk id already exists",
            ));
        }
        crate::iostore::compat::check_writable_container_header_version(
            crate::iostore::compat::CE_CONTAINER_HEADER_VERSION,
        )
        .map_err(|e| IoStoreError::package_because("unsupported container package-store header", e))?;
        let mut header = FIoContainerHeader::new(
            crate::iostore::compat::CE_CONTAINER_HEADER_VERSION,
            FIoContainerId(toc.container_id),
        );
        header.add_package(cloned.package_id, cloned.store.clone());
        let bytes = serialize_aligned_container_header(&header)?;
        (new_header_id, bytes, None)
    };

    let mut additions = vec![
        NewTocChunk {
            id: cloned.uasset_id,
            bytes: cloned.package.clone(),
            path: Some(request.destination_uasset_path.to_string()),
        },
        NewTocChunk {
            id: cloned.ubulk_id,
            bytes: request.tag_bytes.to_vec(),
            path: Some(request.destination_ubulk_path.to_string()),
        },
    ];
    let mut replacements = Vec::new();
    if let Some(mut replacement) = header_replacement {
        replacement.bytes = header_bytes;
        replacements.push(replacement);
    } else {
        additions.push(NewTocChunk {
            id: header_id,
            bytes: header_bytes,
            path: None,
        });
    }

    if additions
        .iter()
        .any(|addition| raw_ids.contains(&addition.id.0))
    {
        return Err(IoStoreError::Package("destination chunk id already exists"));
    }
    let ucas_path = utoc_path.with_extension("ucas");
    let old_ucas_len = std::fs::metadata(&ucas_path)?.len();
    let plan = plan_toc_append(
        &toc,
        old_ucas_len,
        additions,
        replacements,
        &[],
        archive.entries(),
    )?;

    append_ucas_items(&ucas_path, &plan.items)?;
    if failure == Some(DuplicateFailurePoint::AfterAppend) {
        return restore_original_toc(
            utoc_path,
            &original_toc_bytes,
            IoStoreError::Package("injected post-append failure"),
        );
    }
    if let Err(error) = atomic_replace_file(utoc_path, &plan.new_toc) {
        return restore_original_toc(utoc_path, &original_toc_bytes, error);
    }
    if failure == Some(DuplicateFailurePoint::AfterTocWrite) {
        return restore_original_toc(
            utoc_path,
            &original_toc_bytes,
            IoStoreError::Package("injected post-TOC-write failure"),
        );
    }

    if failure == Some(DuplicateFailurePoint::BeforeValidation) {
        return restore_original_toc(
            utoc_path,
            &original_toc_bytes,
            IoStoreError::Package("injected validation failure"),
        );
    }
    let validation = validate_duplicate_result(
        utoc_path,
        &toc,
        archive.entries(),
        request,
        &cloned,
        header_id,
        &plan,
    );
    if let Err(error) = validation {
        return restore_original_toc(utoc_path, &original_toc_bytes, error);
    }
    Ok(())
}

struct ResolvedTagDeletion {
    package_id: FPackageId,
    uasset_id: FIoChunkId,
    ubulk_id: FIoChunkId,
    uasset_index: u32,
    ubulk_index: u32,
    removed_paths: Vec<String>,
    surviving_entries: Vec<Entry>,
    header_index: u32,
    header_id: FIoChunkId,
    header_bytes: Vec<u8>,
    surviving_package_ids: BTreeSet<FPackageId>,
}

/// Establish, from the TOC and the container header alone, that exactly two
/// slots belong to `package_path` and that nothing else in this container still
/// refers to them: no redirect, soft reference or other package's store-entry
/// import. Importers in *other* containers cannot be seen from here and are the
/// caller's to check.
fn resolve_tag_deletion(
    archive: &IoStoreArchive,
    toc: &ParsedToc,
    request: &InPlaceTagDeletion<'_>,
) -> Result<ResolvedTagDeletion> {
    use crate::iostore::compat::{CE_CONTAINER_HEADER_VERSION, CE_TOC_VERSION};

    if request.package_path.is_empty() {
        return Err(IoStoreError::Package("deletion package path is empty"));
    }
    let package_id = FPackageId::from_name(request.package_path);
    let uasset_id = make_chunk_id(package_id.0, 0, CHUNK_TYPE_EXPORT_BUNDLE_DATA);
    let ubulk_id = make_chunk_id(package_id.0, 0, CHUNK_TYPE_BULK_DATA);
    let index_of = |wanted: &FIoChunkId| {
        toc.chunk_ids
            .iter()
            .position(|id| id == wanted)
            .map(|index| index as u32)
    };
    let (Some(uasset_index), Some(ubulk_index)) = (index_of(&uasset_id), index_of(&ubulk_id)) else {
        return Err(IoStoreError::Package(
            "the package to delete is not in this container",
        ));
    };

    if let Some(minimum) = request.minimum_appended_index
        && (uasset_index < minimum || ubulk_index < minimum)
    {
        return Err(IoStoreError::Package(
            "the package to delete predates this container's appended chunks",
        ));
    }

    // Prove the slot really holds the package the caller named, rather than
    // trusting a hash collision or a stale record.
    let package_bytes = archive.read_chunk(uasset_index)?;
    let header = FZenPackageHeader::deserialize(
        &mut Cursor::new(package_bytes),
        None,
        CE_TOC_VERSION,
        CE_CONTAINER_HEADER_VERSION,
        None,
    )
    .map_err(|e| IoStoreError::package_because("the package to delete did not parse", e))?;
    if !header
        .package_name()
        .eq_ignore_ascii_case(request.package_path)
    {
        return Err(IoStoreError::Package(
            "the package to delete names a different package",
        ));
    }

    // A third chunk sharing the identity (an optional-segment payload, a second
    // bulk index) would be orphaned by retiring only these two.
    let package_id_bytes = package_id.0.to_le_bytes();
    // Tombstones are not chunks: a path deleted and re-created, or renamed
    // away and back, keeps its old retired slots under the same package id.
    if toc.chunk_ids.iter().enumerate().any(|(index, id)| {
        id.package_id() == package_id_bytes
            && id.chunk_type() != RETIRED_CHUNK_TYPE
            && index as u32 != uasset_index
            && index as u32 != ubulk_index
    }) {
        return Err(IoStoreError::Package(
            "the package to delete has more than two chunks",
        ));
    }

    let mut removed_paths = Vec::new();
    let mut surviving_entries = Vec::new();
    for entry in archive.entries() {
        if entry.chunk_index == uasset_index || entry.chunk_index == ubulk_index {
            removed_paths.push(entry.path.clone());
        } else {
            surviving_entries.push(entry.clone());
        }
    }
    let path_matches = |expected: Option<&str>, id: &FIoChunkId, index: u32| match expected {
        None => Ok(()),
        Some(expected) => {
            let listed = archive
                .entries()
                .iter()
                .any(|entry| entry.chunk_index == index && entry.path == expected);
            // An indexless overlay lists nothing, so the id is the only handle
            // there; an indexed container must agree with the caller exactly.
            if listed || (toc.directory_index_size == 0 && index_of(id) == Some(index)) {
                Ok(())
            } else {
                Err(IoStoreError::Package(
                    "the package to delete is at a different path",
                ))
            }
        }
    };
    path_matches(request.expected_uasset_path, &uasset_id, uasset_index)?;
    path_matches(request.expected_ubulk_path, &ubulk_id, ubulk_index)?;

    let header_indices: Vec<u32> = toc
        .chunk_ids
        .iter()
        .enumerate()
        .filter_map(|(index, id)| {
            (id.chunk_type() == CHUNK_TYPE_CONTAINER_HEADER).then_some(index as u32)
        })
        .collect();
    if header_indices.len() != 1 {
        // Duplication always leaves exactly one behind, synthesizing it when the
        // overlay had none. Any other shape means something else wrote this
        // container and the store-entry invariant cannot be established.
        return Err(IoStoreError::Package(
            "target does not have exactly one ContainerHeader chunk",
        ));
    }
    let header_index = header_indices[0];
    let header_id = toc.chunk_ids[header_index as usize];
    if header_id.package_id() != toc.container_id.to_le_bytes() {
        return Err(IoStoreError::Package(
            "ContainerHeader id does not match container id",
        ));
    }
    let mut container_header =
        FIoContainerHeader::deserialize(&mut Cursor::new(archive.read_chunk(header_index)?), None)
            .map_err(|e| IoStoreError::package_because("container package-store header did not parse", e))?;
    if container_header.container_id.0 != toc.container_id {
        return Err(IoStoreError::Package(
            "ContainerHeader payload id does not match TOC",
        ));
    }
    crate::iostore::compat::check_writable_container_header_version(container_header.version)
        .map_err(|e| IoStoreError::package_because("unsupported container package-store header", e))?;
    // Each of these is keyed by store-entry ordinal or by package id, and none
    // of them is rewritten here, so removing a package would silently desync it.
    if let Some(hazard) = container_header.store_mutation_hazard() {
        return Err(IoStoreError::Package(hazard));
    }
    if container_header.redirects_to(package_id) {
        return Err(IoStoreError::Package(
            "another package redirects to the package to delete",
        ));
    }
    if imported_by_another_package(&container_header, package_id) {
        return Err(IoStoreError::Package(
            "another package in this container imports the package to delete",
        ));
    }
    if container_header.is_localized_source(package_id) {
        return Err(IoStoreError::Package(
            "the package to delete is a localized source package",
        ));
    }
    if !container_header.remove_package(package_id) {
        return Err(IoStoreError::Package(
            "the package to delete is not in the package store",
        ));
    }
    let surviving_package_ids: BTreeSet<FPackageId> = container_header.package_ids().collect();
    let header_bytes = serialize_aligned_container_header(&container_header)?;

    Ok(ResolvedTagDeletion {
        package_id,
        uasset_id,
        ubulk_id,
        uasset_index,
        ubulk_index,
        removed_paths,
        surviving_entries,
        header_index,
        header_id,
        header_bytes,
        surviving_package_ids,
    })
}

fn delete_tag_in_place_impl(
    archive: &IoStoreArchive,
    utoc_path: &Path,
    request: &InPlaceTagDeletion<'_>,
    failure: Option<DuplicateFailurePoint>,
) -> Result<()> {
    let FreshToc { original_toc_bytes, toc, .. } = read_fresh_toc(archive, utoc_path)?;

    let resolved = resolve_tag_deletion(archive, &toc, request)?;
    if resolved.header_index == resolved.uasset_index || resolved.header_index == resolved.ubulk_index
    {
        return Err(IoStoreError::Package(
            "the package to delete is the ContainerHeader chunk",
        ));
    }

    let ucas_path = utoc_path.with_extension("ucas");
    let old_ucas_len = std::fs::metadata(&ucas_path)?.len();
    let plan = plan_toc_append(
        &toc,
        old_ucas_len,
        Vec::new(),
        vec![ExistingTocReplacement {
            chunk_index: resolved.header_index,
            bytes: resolved.header_bytes.clone(),
        }],
        &[
            TocTombstone {
                chunk_index: resolved.uasset_index,
            },
            TocTombstone {
                chunk_index: resolved.ubulk_index,
            },
        ],
        &resolved.surviving_entries,
    )?;

    append_ucas_items(&ucas_path, &plan.items)?;
    if failure == Some(DuplicateFailurePoint::AfterAppend) {
        return restore_original_toc(
            utoc_path,
            &original_toc_bytes,
            IoStoreError::Package("injected post-append failure"),
        );
    }
    if let Err(error) = atomic_replace_file(utoc_path, &plan.new_toc) {
        return restore_original_toc(utoc_path, &original_toc_bytes, error);
    }
    if failure == Some(DuplicateFailurePoint::AfterTocWrite) {
        return restore_original_toc(
            utoc_path,
            &original_toc_bytes,
            IoStoreError::Package("injected post-TOC-write failure"),
        );
    }
    if failure == Some(DuplicateFailurePoint::BeforeValidation) {
        return restore_original_toc(
            utoc_path,
            &original_toc_bytes,
            IoStoreError::Package("injected validation failure"),
        );
    }
    if let Err(error) = validate_delete_result(utoc_path, &toc, &resolved, &plan) {
        return restore_original_toc(utoc_path, &original_toc_bytes, error);
    }
    Ok(())
}

/// Move a chunk id to a different package, preserving everything else in it.
///
/// Byte substitution rather than [`make_chunk_id`] on purpose: copying the
/// bytes keeps the chunk's own index and type, and preserves the pad byte that
/// `retire_chunk_id` repurposes.
fn retarget_chunk_id(old: FIoChunkId, new_package_id: FPackageId) -> FIoChunkId {
    let mut bytes = old.0;
    bytes[..8].copy_from_slice(&new_package_id.0.to_le_bytes());
    FIoChunkId(bytes)
}

/// The leaf of a `/Game/...` package path, and everything before it.
fn split_package_path(path: &str) -> (&str, &str) {
    match path.rsplit_once('/') {
        Some((parent, leaf)) => (parent, leaf),
        None => ("", path),
    }
}

/// Rewrite one member's container path for the move.
///
/// The path is taken from the directory index and edited, never synthesized:
/// `chunk_type_extension` has no `.umap` arm while `world` treats `.umap` as a
/// first-class package extension, so building a path from the package name and a
/// chunk type would quietly rename a level's `.umap` to `.uasset`. The extension
/// — including a compound one like `.m.ubulk` — is carried through untouched.
fn rename_entry_path(
    entry_path: &str,
    old_package: &str,
    new_package: &str,
) -> Result<String> {
    let (old_parent, old_leaf) = split_package_path(old_package);
    let (new_parent, new_leaf) = split_package_path(new_package);
    let normalized = entry_path.replace('\\', "/");
    let (dir, file) = match normalized.rsplit_once('/') {
        Some((dir, file)) => (dir.to_owned(), file.to_owned()),
        None => (String::new(), normalized.clone()),
    };
    if !file.len().checked_sub(old_leaf.len()).is_some_and(|_| {
        file.get(..old_leaf.len())
            .is_some_and(|head| head.eq_ignore_ascii_case(old_leaf))
            && file[old_leaf.len()..].starts_with('.')
    }) {
        return Err(IoStoreError::Package(
            "a chunk of the package to rename is at an unexpected path",
        ));
    }
    let file = format!("{new_leaf}{}", &file[old_leaf.len()..]);

    if old_parent.eq_ignore_ascii_case(new_parent) {
        return Ok(if dir.is_empty() {
            file
        } else {
            format!("{dir}/{file}")
        });
    }
    // A folder move. The container's mount prefix (`Meteorite/Content/`) is not
    // derivable from the package path, so match on the tail the two share and
    // replace only that, keeping the container's own spelling of the prefix.
    let old_tail = content_relative(old_parent);
    let new_tail = content_relative(new_parent);
    let Some(cut) = dir.len().checked_sub(old_tail.len()) else {
        return Err(IoStoreError::Package(
            "the package to rename is not under the folder its path names",
        ));
    };
    // `cut` is a byte count, so it can land inside a multi-byte character of
    // the container's own prefix; `get` refuses that instead of panicking. The
    // tail must also start a folder: `MyTags/ai` ends in `Tags/ai` but is not
    // under `Tags`.
    // An empty tail (a package at the content root) is the whole folder.
    let at_folder = cut == 0 || old_tail.is_empty() || dir.as_bytes()[cut - 1] == b'/';
    if !at_folder || !dir.get(cut..).is_some_and(|tail| tail.eq_ignore_ascii_case(old_tail)) {
        return Err(IoStoreError::Package(
            "the package to rename is not under the folder its path names",
        ));
    }
    // The index capitalizes folders the package names do not, and directory
    // nodes are keyed by exact spelling, so the container's spelling is kept
    // for every leading folder the move shares and the new spelling is used
    // only from the first folder that differs. Rewriting the whole tail made
    // `Characters` and `characters` sibling folders.
    let kept: Vec<&str> = dir[cut..].split('/').collect();
    let mut diverged = false;
    let moved: Vec<&str> = new_tail
        .split('/')
        .enumerate()
        .map(|(i, segment)| match kept.get(i) {
            Some(old) if !diverged && old.eq_ignore_ascii_case(segment) => *old,
            _ => {
                diverged = true;
                segment
            }
        })
        .collect();
    // Joined by hand so a move to or from the root neither doubles nor drops
    // the separator between the mount prefix and the folders below it.
    let prefix = dir[..cut].trim_end_matches('/');
    let moved = moved.join("/");
    let dir = match (prefix.is_empty(), moved.is_empty()) {
        (_, true) => prefix.to_owned(),
        (true, false) => moved,
        (false, false) => format!("{prefix}/{moved}"),
    };
    Ok(if dir.is_empty() {
        file
    } else {
        format!("{dir}/{file}")
    })
}

/// A package folder relative to the content root: `/Game/Tags/a` → `Tags/a`,
/// and the root itself, `/Game`, → `""`. The root is matched in any letter case
/// and only as a whole segment, as package names compare case-insensitively.
fn content_relative(parent: &str) -> &str {
    let trimmed = parent.trim_start_matches('/');
    match trimmed.get(..4) {
        Some(root) if root.eq_ignore_ascii_case("game") => match &trimmed[4..] {
            "" => "",
            rest if rest.starts_with('/') => rest.trim_start_matches('/'),
            _ => trimmed,
        },
        _ => trimmed,
    }
}

/// Whether a package other than `package_id` in this container lists it among
/// its store entry's `imported_packages`, the header's own record of who
/// imports whom. Removing or renaming it would leave that import unresolvable.
fn imported_by_another_package(header: &FIoContainerHeader, package_id: FPackageId) -> bool {
    header.package_ids().any(|other| {
        other != package_id
            && header
                .get_store_entry(other)
                .is_some_and(|entry| entry.imported_packages.contains(&package_id))
    })
}

/// Point a wrapper's only bulk-data entry at a tag body of `size` bytes.
///
/// Refuses a map that is empty, holds more than one entry, or whose entry does
/// not start its chunk: then "the new length" does not say which entry grew, or
/// there is nothing to describe the body at all. Shared by duplicate, rename
/// and new-package creation so the three cannot disagree.
fn set_sole_bulk_serial_size(
    header: &mut crate::iostore::package::zen::FZenPackageHeader,
    size: i64,
) -> Result<()> {
    match header.bulk_data.as_mut_slice() {
        [entry] if entry.serial_offset == 0 => {
            entry.serial_size = size;
            Ok(())
        }
        [] => Err(IoStoreError::Package("source .uasset has no bulk entry")),
        [_] => Err(IoStoreError::Package(
            "the bulk-data entry does not start at the beginning of its chunk",
        )),
        _ => Err(IoStoreError::Package("a tag body needs exactly one bulk-data map entry")),
    }
}

/// Rewrite a package's own header so it says what it is now called.
///
/// Splices rather than going through `write_package`: the export payloads are
/// carried across untouched, and rebuilding them would require decoding every
/// export of a package this crate may not have a schema for. Export offsets are
/// relative to the end of the header, so a header that changes size is fine.
fn retarget_package_identity(
    bytes: &[u8],
    old_package: &str,
    new_package: &str,
    bulk_serial_size: Option<i64>,
) -> Result<Vec<u8>> {
    use crate::iostore::compat::{CE_CONTAINER_HEADER_VERSION, CE_TOC_VERSION};

    let mut header = FZenPackageHeader::deserialize(
        &mut Cursor::new(bytes),
        None,
        CE_TOC_VERSION,
        CE_CONTAINER_HEADER_VERSION,
        None,
    )
    .map_err(|e| IoStoreError::package_because("the package to rename did not parse", e))?;
    let tail = package_tail(&header, bytes, "the package to rename has a header longer than its bytes")?.to_vec();

    header.summary.name = header.name_map.store(new_package);

    // The bulk chunk's length lives in the *package's* header, not in the TOC
    // entry, so replacing the payload without this reads the old number of
    // bytes out of the new chunk. Rewritten on the parsed header rather than
    // byte-patched, because the header is being reserialized here anyway.
    if let Some(size) = bulk_serial_size {
        set_sole_bulk_serial_size(&mut header, size)?;
    }

    // Only the export the package is named after, and only when that name
    // actually changes. `public_export_hash` is how *other* packages address
    // this export, so a folder move — which leaves the object name alone — must
    // not touch it.
    let (_, old_leaf) = split_package_path(old_package);
    let (_, new_leaf) = split_package_path(new_package);
    if !old_leaf.eq_ignore_ascii_case(new_leaf) {
        let matches: Vec<usize> = header
            .export_map
            .iter()
            .enumerate()
            .filter(|(_, export)| export.outer_index.is_null())
            .filter(|(_, export)| {
                header
                    .name_map
                    .try_get(export.object_name)
                    .is_some_and(|name| name.eq_ignore_ascii_case(old_leaf))
            })
            .map(|(index, _)| index)
            .collect();
        // Exactly one, or none. Several exports sharing the package's name is a
        // shape this cannot reason about, and guessing which one is the asset
        // would rename the wrong object; leaving them all is recoverable.
        if matches.len() == 1 {
            let index = matches[0];
            header.export_map[index].object_name = header.name_map.store(new_leaf);
            header.export_map[index].public_export_hash =
                crate::iostore::package::imports::public_export_hash(new_leaf);
        }
    }

    let mut store = StoreEntry::default();
    let mut serialized = Cursor::new(Vec::new());
    header
        .serialize(&mut serialized, &mut store, CE_CONTAINER_HEADER_VERSION)
        .map_err(|e| IoStoreError::package_because("failed to serialize the renamed package", e))?;
    let mut package = serialized.into_inner();
    package.extend_from_slice(&tail);
    Ok(package)
}

struct RenamedMember {
    old_index: u32,
    new_id: FIoChunkId,
    bytes: Vec<u8>,
    new_path: Option<String>,
}

struct ResolvedPackageRename {
    new_package_id: FPackageId,
    members: Vec<RenamedMember>,
    surviving_entries: Vec<Entry>,
    header_index: u32,
    header_bytes: Vec<u8>,
    expected_package_ids: BTreeSet<FPackageId>,
}

/// Establish what a rename would move, and prove it is safe, before anything is
/// written.
fn resolve_package_rename(
    archive: &IoStoreArchive,
    toc: &ParsedToc,
    request: &InPlacePackageRename<'_>,
) -> Result<ResolvedPackageRename> {
    if request.old_package_path.is_empty() || request.new_package_path.is_empty() {
        return Err(IoStoreError::Package("rename package path is empty"));
    }
    // The same forms the duplicate path accepts: a `..`, `\` or empty segment
    // would otherwise become a literal folder in the rebuilt directory index.
    if !valid_package_path(request.old_package_path) || !valid_package_path(request.new_package_path) {
        return Err(IoStoreError::Package("rename package path is not a valid /Game/ package path"));
    }
    let old_id = FPackageId::from_name(request.old_package_path);
    let new_id = FPackageId::from_name(request.new_package_path);
    // `FPackageId::from_name` lowercases, so a case-only rename produces the
    // same id — and the addition would collide with its own tombstone.
    if old_id == new_id {
        return Err(IoStoreError::Package(
            "the new package path hashes to the same id as the old one",
        ));
    }

    let old_key = old_id.0.to_le_bytes();
    // Tombstones are skipped, for the same reason the collision check below
    // skips them: `retire_chunk_id` rewrites only the type and pad bytes, so a
    // retired slot keeps the package id it was retired from. A package that has
    // been renamed away from this path before has left some here, and they are
    // neither payload to move nor a shape to refuse -- counting them as members
    // made every second rename fail on the member-type gate.
    let member_indices: Vec<u32> = toc
        .chunk_ids
        .iter()
        .enumerate()
        .filter(|(_, id)| id.package_id() == old_key && id.chunk_type() != RETIRED_CHUNK_TYPE)
        .map(|(index, _)| index as u32)
        .collect();
    if member_indices.is_empty() {
        return Err(IoStoreError::Package(
            "the package to rename is not in this container",
        ));
    }
    if let Some(minimum) = request.minimum_appended_index
        && member_indices.iter().any(|index| *index < minimum)
    {
        return Err(IoStoreError::Package(
            "the package to rename predates this container's appended chunks",
        ));
    }

    let bundles: Vec<u32> = member_indices
        .iter()
        .copied()
        .filter(|index| toc.chunk_ids[*index as usize].chunk_type() == CHUNK_TYPE_EXPORT_BUNDLE_DATA)
        .collect();
    if bundles.len() != 1 {
        return Err(IoStoreError::Package(
            "the package to rename does not have exactly one export bundle chunk",
        ));
    }
    let bundle_index = bundles[0];
    for index in &member_indices {
        let kind = toc.chunk_ids[*index as usize].chunk_type();
        // Anything else sharing the identity is a shape this cannot move, and
        // moving only part of a package is worse than refusing.
        if *index != bundle_index
            && !matches!(
                kind,
                CHUNK_TYPE_BULK_DATA
                    | crate::iostore::CHUNK_TYPE_OPTIONAL_BULK_DATA
                    | crate::iostore::CHUNK_TYPE_MEMORY_MAPPED_BULK_DATA
            )
        {
            return Err(IoStoreError::Package(
                "the package to rename owns a chunk of an unexpected type",
            ));
        }
    }

    // Prove the bundle really holds the package the caller named.
    let bundle_bytes = match request.replacement_export_bundle {
        Some(bytes) => bytes.to_vec(),
        None => archive.read_chunk(bundle_index)?,
    };
    {
        use crate::iostore::compat::{CE_CONTAINER_HEADER_VERSION, CE_TOC_VERSION};
        let header = FZenPackageHeader::deserialize(
            &mut Cursor::new(&bundle_bytes),
            None,
            CE_TOC_VERSION,
            CE_CONTAINER_HEADER_VERSION,
            None,
        )
        .map_err(|e| IoStoreError::package_because("the package to rename did not parse", e))?;
        if !header
            .package_name()
            .eq_ignore_ascii_case(request.old_package_path)
        {
            return Err(IoStoreError::Package(
                "the package to rename names a different package",
            ));
        }
    }

    // A replacement body must name exactly one chunk, or "the new length" does
    // not say which one changed.
    let replacement_bulk = match request.replacement_bulk_data {
        Some(body) => {
            let bulk: Vec<u32> = member_indices
                .iter()
                .copied()
                .filter(|index| toc.chunk_ids[*index as usize].chunk_type() == CHUNK_TYPE_BULK_DATA)
                .collect();
            if bulk.len() != 1 {
                return Err(IoStoreError::Package(
                    "a replacement body needs the package to own exactly one bulk-data chunk",
                ));
            }
            if body.len() > i64::MAX as usize {
                return Err(IoStoreError::Package(
                    "replacement body is too large for SerialSize",
                ));
            }
            Some((bulk[0], body))
        }
        None => None,
    };

    let indexed = toc.directory_index_size != 0;
    let mut members = Vec::new();
    let mut moved_indices = BTreeSet::new();
    for index in &member_indices {
        moved_indices.insert(*index);
        let bytes = if *index == bundle_index {
            retarget_package_identity(
                &bundle_bytes,
                request.old_package_path,
                request.new_package_path,
                replacement_bulk.map(|(_, body)| body.len() as i64),
            )?
        } else if let Some((bulk_index, body)) = replacement_bulk
            && *index == bulk_index
        {
            body.to_vec()
        } else {
            archive.read_chunk(*index)?
        };
        let new_path = if indexed {
            let entry = archive
                .entries()
                .iter()
                .find(|entry| entry.chunk_index == *index)
                .ok_or(IoStoreError::Package(
                    "a chunk of the package to rename has no directory entry",
                ))?;
            Some(rename_entry_path(
                &entry.path,
                request.old_package_path,
                request.new_package_path,
            )?)
        } else {
            None
        };
        members.push(RenamedMember {
            old_index: *index,
            new_id: retarget_chunk_id(toc.chunk_ids[*index as usize], new_id),
            bytes,
            new_path,
        });
    }

    // Retired slots are skipped, and that is the whole reason renaming a package
    // back to a name it once had works. `retire_chunk_id` rewrites only the type
    // and pad bytes, so a tombstone keeps the package id it was retired from --
    // it just holds no payload and can never be resolved. Treating one as an
    // occupant would make every name single-use for the life of the container.
    if toc.chunk_ids.iter().any(|id| {
        id.chunk_type() != RETIRED_CHUNK_TYPE && id.package_id() == new_id.0.to_le_bytes()
    }) {
        return Err(IoStoreError::Package(
            "the destination package already has chunks in this container",
        ));
    }
    let surviving_entries: Vec<Entry> = archive
        .entries()
        .iter()
        .filter(|entry| !moved_indices.contains(&entry.chunk_index))
        .cloned()
        .collect();
    if indexed
        && members.iter().any(|member| {
            member.new_path.as_ref().is_some_and(|path| {
                surviving_entries
                    .iter()
                    .any(|entry| entry.path.eq_ignore_ascii_case(path))
            })
        })
    {
        return Err(IoStoreError::Package("destination path already exists"));
    }

    let header_indices: Vec<u32> = toc
        .chunk_ids
        .iter()
        .enumerate()
        .filter_map(|(index, id)| {
            (id.chunk_type() == CHUNK_TYPE_CONTAINER_HEADER).then_some(index as u32)
        })
        .collect();
    if header_indices.len() != 1 {
        return Err(IoStoreError::Package(
            "target does not have exactly one ContainerHeader chunk",
        ));
    }
    let header_index = header_indices[0];
    if moved_indices.contains(&header_index) {
        return Err(IoStoreError::Package(
            "the package to rename is the ContainerHeader chunk",
        ));
    }
    let mut container_header =
        FIoContainerHeader::deserialize(&mut Cursor::new(archive.read_chunk(header_index)?), None)
            .map_err(|e| IoStoreError::package_because("container package-store header did not parse", e))?;
    if container_header.container_id.0 != toc.container_id {
        return Err(IoStoreError::Package(
            "ContainerHeader payload id does not match TOC",
        ));
    }
    crate::iostore::compat::check_writable_container_header_version(container_header.version)
        .map_err(|e| IoStoreError::package_because("unsupported container package-store header", e))?;
    // Both are keyed by store-entry ordinal, and the store is a BTreeMap over
    // FPackageId — so adding renumbers them exactly as removing does.
    if let Some(hazard) = container_header.store_mutation_hazard() {
        return Err(IoStoreError::Package(hazard));
    }
    if container_header.is_localized_source(old_id) {
        return Err(IoStoreError::Package(
            "the package to rename is a localized source package",
        ));
    }
    // Another package's import would name an id that no longer exists, unless
    // the rename leaves a redirect from it.
    if !request.redirect && imported_by_another_package(&container_header, old_id) {
        return Err(IoStoreError::Package(
            "another package in this container imports the package to rename; rename with a redirect",
        ));
    }
    if container_header.get_store_entry(new_id).is_some() {
        return Err(IoStoreError::Package(
            "the destination package is already in the package store",
        ));
    }
    // Carried over rather than re-derived. Nothing in a store entry depends on
    // the package's own name, and re-deriving one from a header parsed without
    // its store entry would silently drop every shader map hash it had.
    let store = container_header
        .get_store_entry(old_id)
        .ok_or(IoStoreError::Package(
            "the package to rename is not in the package store",
        ))?;
    if !container_header.remove_package(old_id) {
        return Err(IoStoreError::Package(
            "the package to rename is not in the package store",
        ));
    }
    container_header.add_package(new_id, store);
    // Anything that pointed at the old id follows it, so a package can be
    // renamed more than once.
    container_header.retarget_package_redirect(old_id, new_id);
    if request.redirect {
        container_header
            .add_package_redirect(request.old_package_path, new_id)
            .map_err(|e| IoStoreError::package_because("failed to record the rename redirect", e))?;
    }
    let expected_package_ids: BTreeSet<FPackageId> = container_header.package_ids().collect();
    let header_bytes = serialize_aligned_container_header(&container_header)?;

    Ok(ResolvedPackageRename {
        new_package_id: new_id,
        members,
        surviving_entries,
        header_index,
        header_bytes,
        expected_package_ids,
    })
}

fn rename_package_in_place_impl(
    archive: &IoStoreArchive,
    utoc_path: &Path,
    request: &InPlacePackageRename<'_>,
    failure: Option<DuplicateFailurePoint>,
) -> Result<()> {
    let FreshToc { original_toc_bytes, toc, .. } = read_fresh_toc(archive, utoc_path)?;

    let resolved = resolve_package_rename(archive, &toc, request)?;

    let additions: Vec<NewTocChunk> = resolved
        .members
        .iter()
        .map(|member| NewTocChunk {
            id: member.new_id,
            bytes: member.bytes.clone(),
            path: member.new_path.clone(),
        })
        .collect();
    let tombstones: Vec<TocTombstone> = resolved
        .members
        .iter()
        .map(|member| TocTombstone {
            chunk_index: member.old_index,
        })
        .collect();

    let ucas_path = utoc_path.with_extension("ucas");
    let old_ucas_len = std::fs::metadata(&ucas_path)?.len();
    let plan = plan_toc_append(
        &toc,
        old_ucas_len,
        additions,
        vec![ExistingTocReplacement {
            chunk_index: resolved.header_index,
            bytes: resolved.header_bytes.clone(),
        }],
        &tombstones,
        &resolved.surviving_entries,
    )?;

    append_ucas_items(&ucas_path, &plan.items)?;
    if failure == Some(DuplicateFailurePoint::AfterAppend) {
        return restore_original_toc(
            utoc_path,
            &original_toc_bytes,
            IoStoreError::Package("injected post-append failure"),
        );
    }
    if let Err(error) = atomic_replace_file(utoc_path, &plan.new_toc) {
        return restore_original_toc(utoc_path, &original_toc_bytes, error);
    }
    if failure == Some(DuplicateFailurePoint::AfterTocWrite) {
        return restore_original_toc(
            utoc_path,
            &original_toc_bytes,
            IoStoreError::Package("injected post-TOC-write failure"),
        );
    }
    if failure == Some(DuplicateFailurePoint::BeforeValidation) {
        return restore_original_toc(
            utoc_path,
            &original_toc_bytes,
            IoStoreError::Package("injected validation failure"),
        );
    }
    if let Err(error) = validate_rename_result(utoc_path, &toc, request, &resolved, &plan) {
        return restore_original_toc(utoc_path, &original_toc_bytes, error);
    }
    Ok(())
}

/// Reopen the container and prove the rename landed.
///
/// Not `validate_delete_result`: that asserts the chunk count is unchanged, and
/// a rename grows it by one slot per member. The rest of the obligations are the
/// same, plus the ones only a rename has — that the old ids are gone, the new
/// ones resolve, and the store entry moved.
fn validate_rename_result(
    utoc_path: &Path,
    original_toc: &ParsedToc,
    request: &InPlacePackageRename<'_>,
    resolved: &ResolvedPackageRename,
    plan: &TocAppendPlan,
) -> Result<()> {
    let saved_toc_bytes = std::fs::read(utoc_path)?;
    let saved_toc = parse_toc(&saved_toc_bytes)?;

    if saved_toc.entry_count != original_toc.entry_count + resolved.members.len() as u32 {
        return Err(IoStoreError::Package(
            "rename did not add exactly one chunk per member",
        ));
    }
    validate_perfect_hash_result(original_toc, &saved_toc, plan)?;
    if saved_toc.partition_size != original_toc.partition_size
        || saved_toc.container_id != original_toc.container_id
        || saved_toc.block_size != original_toc.block_size
    {
        return Err(IoStoreError::Package("rename changed TOC header fields"));
    }
    if saved_toc.blocks.get(..original_toc.blocks.len()) != Some(original_toc.blocks.as_slice()) {
        return Err(IoStoreError::Package(
            "rename rewrote existing compression blocks",
        ));
    }

    // Each retired slot keeps its position and its retired marker, so the
    // surviving chunks' indices — and the perfect hash's modulo base — are
    // untouched.
    for member in &resolved.members {
        let slot = member.old_index as usize;
        let retired = retire_chunk_id(original_toc.chunk_ids[slot]);
        if saved_toc.chunk_ids.get(slot) != Some(&retired) {
            return Err(IoStoreError::Package(
                "a renamed chunk's old slot was not retired",
            ));
        }
        if saved_toc.offset_lengths.get(slot) != Some(&[0u8; 10]) {
            return Err(IoStoreError::Package(
                "a retired slot still points at payload",
            ));
        }
    }

    let reopened = IoStoreArchive::open(utoc_path)?;
    for member in &resolved.members {
        if reopened.find_chunk(&member.new_id).is_none() {
            return Err(IoStoreError::Package(
                "a renamed chunk is missing from the reopened container",
            ));
        }
        if reopened
            .find_chunk(&original_toc.chunk_ids[member.old_index as usize])
            .is_some()
        {
            return Err(IoStoreError::Package(
                "a renamed chunk's old id still resolves",
            ));
        }
    }

    // Paths are only meaningful where a directory index exists. An indexless
    // overlay reconstructs them, and comparing against that would roll back
    // correct writes over recovered casing.
    if saved_toc.directory_index_size != 0 {
        for member in &resolved.members {
            let Some(path) = &member.new_path else { continue };
            if !reopened
                .entries()
                .iter()
                .any(|entry| entry.path.eq_ignore_ascii_case(path))
            {
                return Err(IoStoreError::Package(
                    "a renamed chunk is not at its new path",
                ));
            }
        }
        for entry in &resolved.surviving_entries {
            if !reopened
                .entries()
                .iter()
                .any(|saved| saved.path == entry.path)
            {
                return Err(IoStoreError::Package("rename dropped a surviving entry"));
            }
        }
    }

    let header_bytes = reopened.read_chunk(resolved.header_index)?;
    let header = FIoContainerHeader::deserialize(&mut Cursor::new(header_bytes), None)
        .map_err(|e| IoStoreError::package_because("rewritten container header did not parse", e))?;
    let saved_ids: BTreeSet<FPackageId> = header.package_ids().collect();
    if saved_ids != resolved.expected_package_ids {
        return Err(IoStoreError::Package(
            "rename did not move the package store entry",
        ));
    }
    if header.get_store_entry(resolved.new_package_id).is_none() {
        return Err(IoStoreError::Package(
            "the renamed package is not in the package store",
        ));
    }
    if request.redirect
        && header
            .lookup_package_redirect(FPackageId::from_name(request.old_package_path))
            != Some(resolved.new_package_id)
    {
        return Err(IoStoreError::Package(
            "the rename redirect was not recorded",
        ));
    }
    Ok(())
}

fn validate_delete_result(
    utoc_path: &Path,
    original_toc: &ParsedToc,
    resolved: &ResolvedTagDeletion,
    plan: &TocAppendPlan,
) -> Result<()> {
    let saved_toc_bytes = std::fs::read(utoc_path)?;
    let saved_toc = parse_toc(&saved_toc_bytes)?;

    // The assertion the whole design rests on. A shrinking chunk count would
    // change the perfect hash's modulo base for chunks nobody asked to touch.
    if saved_toc.entry_count != original_toc.entry_count {
        return Err(IoStoreError::Package("deletion changed the TOC chunk count"));
    }
    validate_perfect_hash_result(original_toc, &saved_toc, plan)?;
    if saved_toc.partition_size != original_toc.partition_size
        || saved_toc.container_id != original_toc.container_id
        || saved_toc.block_size != original_toc.block_size
        || saved_toc.compression_methods != original_toc.compression_methods
    {
        return Err(IoStoreError::Package("deletion changed TOC header fields"));
    }
    if saved_toc.blocks.get(..original_toc.blocks.len()) != Some(original_toc.blocks.as_slice()) {
        return Err(IoStoreError::Package(
            "deletion rewrote existing compression blocks",
        ));
    }

    let retired = [resolved.uasset_index, resolved.ubulk_index];
    for index in retired {
        let original_id = original_toc
            .chunk_ids
            .get(index as usize)
            .ok_or(IoStoreError::Package("retired chunk index out of range"))?;
        if saved_toc.chunk_ids.get(index as usize) != Some(&retire_chunk_id(*original_id)) {
            return Err(IoStoreError::Package("a retired chunk kept its id"));
        }
        if saved_toc.offset_lengths[index as usize] != [0; 10]
            || saved_toc.metas[index as usize] != [0; TOC_META_SIZE]
        {
            return Err(IoStoreError::Package("a retired chunk kept its payload"));
        }
    }
    let mut touched = retired.to_vec();
    touched.push(resolved.header_index);
    validate_untouched_chunks(original_toc, &saved_toc, &touched)?;

    let reopened = IoStoreArchive::open(utoc_path)?;
    if reopened.chunk_count() != original_toc.entry_count {
        return Err(IoStoreError::Package("reopened chunk count is incorrect"));
    }
    if reopened.find_chunk(&resolved.uasset_id).is_some()
        || reopened.find_chunk(&resolved.ubulk_id).is_some()
    {
        return Err(IoStoreError::Package(
            "the deleted package is still resolvable",
        ));
    }
    let indexed = original_toc.directory_index_size != 0;
    if indexed != reopened.has_directory_index() {
        return Err(IoStoreError::Package("directory-index mode changed"));
    }
    // Only an indexed container has paths to check. An indexless overlay
    // addresses everything by id, and the paths it appears to have are
    // reconstructed by the caller's recovery pass, not stored in the file.
    if indexed {
        for entry in &resolved.surviving_entries {
            let expected = original_toc
                .chunk_ids
                .get(entry.chunk_index as usize)
                .ok_or(IoStoreError::Package(
                    "a surviving directory entry has a bad chunk index",
                ))?;
            if reopened.chunk_id_for(&entry.path)? != *expected {
                return Err(IoStoreError::Package("a surviving directory entry changed"));
            }
        }
        for path in &resolved.removed_paths {
            if reopened.contains(path) {
                return Err(IoStoreError::Package(
                    "the deleted package is still listed in the directory index",
                ));
            }
        }
    }
    let saved_header_index = reopened
        .find_chunk(&resolved.header_id)
        .ok_or(IoStoreError::Package("saved ContainerHeader is absent"))?;
    let saved_header = FIoContainerHeader::deserialize(
        &mut Cursor::new(reopened.read_chunk(saved_header_index)?),
        None,
    )
    .map_err(|e| IoStoreError::package_because("saved ContainerHeader did not parse", e))?;
    if saved_header.container_id.0 != original_toc.container_id
        || saved_header.get_store_entry(resolved.package_id).is_some()
    {
        return Err(IoStoreError::Package(
            "the deleted package is still in the package store",
        ));
    }
    if saved_header.package_ids().collect::<BTreeSet<_>>() != resolved.surviving_package_ids {
        return Err(IoStoreError::Package(
            "deletion changed another package's store entry",
        ));
    }
    Ok(())
}

fn serialize_aligned_container_header(header: &FIoContainerHeader) -> Result<Vec<u8>> {
    let mut cursor = Cursor::new(Vec::new());
    header
        .serialize(&mut cursor)
        .map_err(|e| IoStoreError::package_because("container package-store header did not serialize", e))?;
    let mut bytes = cursor.into_inner();
    let aligned = (bytes.len() + 15) & !15;
    bytes.resize(aligned, 0);
    Ok(bytes)
}

fn append_ucas_items(ucas_path: &Path, items: &[TocAppendItem]) -> Result<()> {
    let mut ucas = std::fs::OpenOptions::new().append(true).open(ucas_path)?;
    for item in items {
        ucas.write_all(&item.bytes)?;
    }
    ucas.flush()?;
    ucas.sync_all()?;
    Ok(())
}

fn restore_original_toc(utoc_path: &Path, original: &[u8], error: IoStoreError) -> Result<()> {
    match atomic_replace_file(utoc_path, original) {
        Ok(()) => Err(error),
        Err(rollback_error) => Err(IoStoreError::RollbackFailed {
            cause: Box::new(error),
            rollback: Box::new(rollback_error),
        }),
    }
}

/// Replace a container file (`.utoc`, `.pak`) atomically: a temp file beside
/// it, flushed and synced, renamed into place.
fn atomic_replace_file(path: &Path, bytes: &[u8]) -> Result<()> {
    Ok(atomic::replace_file_with_bytes(path, bytes, Commit::Rename)?)
}

fn validate_duplicate_result(
    utoc_path: &Path,
    original_toc: &ParsedToc,
    old_entries: &[Entry],
    request: &InPlaceTagDuplicate<'_>,
    cloned: &ClonedTagPackage,
    header_id: FIoChunkId,
    plan: &TocAppendPlan,
) -> Result<()> {
    let saved_toc_bytes = std::fs::read(utoc_path)?;
    let saved_toc = parse_toc(&saved_toc_bytes)?;
    validate_perfect_hash_result(original_toc, &saved_toc, plan)?;
    if !plan.dropped_perfect_hash {
        for index in &plan.new_chunk_indices {
            if !toc_overflow_contains(&saved_toc.chunks_without_perfect_hash, *index) {
                return Err(IoStoreError::Package(
                    "new chunk is absent from TOC overflow lookup",
                ));
            }
        }
    }

    let reopened = IoStoreArchive::open(utoc_path)?;
    if reopened.chunk_count() != original_toc.entry_count + plan.new_chunk_indices.len() as u32 {
        return Err(IoStoreError::Package("reopened chunk count is incorrect"));
    }
    let indexed = original_toc.directory_index_size != 0;

    let touched: Vec<u32> = plan.items.iter().map(|item| item.chunk_index).collect();
    validate_untouched_chunks(original_toc, &saved_toc, &touched)?;
    for item in &plan.items {
        let index = reopened
            .find_chunk(&item.id)
            .ok_or(IoStoreError::Package("saved chunk id is absent"))?;
        if reopened.read_chunk(index)? != item.bytes {
            return Err(IoStoreError::Package("saved chunk bytes failed validation"));
        }
    }

    // Only an indexed container has paths to check — the same rule the deletion
    // path follows. An indexless overlay stores no paths at all: the ones it
    // appears to have were reconstructed by the caller, from whichever base
    // containers it had, and those carry the *base's* casing. Re-deriving them
    // here from package names alone disagrees with that for 7,534 of the
    // shipped corpus's 12,329 tag packages — `Tags/objects/Characters/Marine/`
    // against `/Game/Tags/objects/characters/marine/` — so every lookup of a
    // caller-supplied path missed and rolled a correct write back.
    //
    // Nothing is lost by skipping them. Both new chunks are already verified by
    // id and compared byte for byte above, every untouched chunk is checked by
    // `validate_untouched_chunks`, and the package-store entry is checked below.
    if indexed {
        for old_entry in old_entries {
            let id = original_toc
                .chunk_ids
                .get(old_entry.chunk_index as usize)
                .ok_or(IoStoreError::Package(
                    "old directory entry has a bad chunk index",
                ))?;
            if reopened.chunk_id_for(&old_entry.path)? != *id {
                return Err(IoStoreError::Package("an existing directory entry changed"));
            }
        }
        if reopened.chunk_id_for(request.destination_uasset_path)? != cloned.uasset_id
            || reopened.chunk_id_for(request.destination_ubulk_path)? != cloned.ubulk_id
        {
            return Err(IoStoreError::Package(
                "destination directory entries are incorrect",
            ));
        }
    }
    if indexed != reopened.has_directory_index() {
        return Err(IoStoreError::Package("directory-index mode changed"));
    }

    let package_index = reopened
        .find_chunk(&cloned.uasset_id)
        .ok_or(IoStoreError::Package("saved cloned package is absent"))?;
    let package_bytes = reopened.read_chunk(package_index)?;
    validate_cloned_package(cloned, request, &package_bytes)?;

    let saved_header_index = reopened
        .find_chunk(&header_id)
        .ok_or(IoStoreError::Package("saved ContainerHeader is absent"))?;
    let saved_header = FIoContainerHeader::deserialize(
        &mut Cursor::new(reopened.read_chunk(saved_header_index)?),
        None,
    )
    .map_err(|e| IoStoreError::package_because("saved ContainerHeader did not parse", e))?;
    if saved_header.container_id.0 != original_toc.container_id
        || saved_header.get_store_entry(cloned.package_id) != Some(cloned.store.clone())
    {
        return Err(IoStoreError::Package(
            "saved package-store entry is incorrect",
        ));
    }
    Ok(())
}

/// Assert that every chunk the operation did not touch still addresses exactly
/// the bytes it did before: same id, same offset and length, same content hash,
/// and an unchanged prefix of the compression-block array.
///
/// This is deliberately structural rather than a read-back of the whole
/// container. Decompressing every chunk of a shipping pak costs minutes per
/// edit, and — worse — it fails on chunks the bundled Oodle implementation
/// cannot decode at all, which a real game pak contains and which no in-place
/// edit has any bearing on. Those reads never proved anything the offsets and
/// blocks do not: a chunk whose entry and blocks are byte-identical resolves to
/// byte-identical input, whether or not this crate happens to be able to
/// decompress it.
fn validate_untouched_chunks(
    original_toc: &ParsedToc,
    saved_toc: &ParsedToc,
    touched: &[u32],
) -> Result<()> {
    for (index, original_id) in original_toc.chunk_ids.iter().enumerate() {
        if touched.contains(&(index as u32)) {
            continue;
        }
        if saved_toc.chunk_ids.get(index) != Some(original_id) {
            return Err(IoStoreError::Package("an existing chunk id changed"));
        }
        if saved_toc.offset_lengths.get(index) != Some(&original_toc.offset_lengths[index]) {
            return Err(IoStoreError::Package("an existing chunk moved"));
        }
        if saved_toc.metas.get(index) != Some(&original_toc.metas[index]) {
            return Err(IoStoreError::Package("an existing chunk's metadata changed"));
        }
    }
    if saved_toc.blocks.get(..original_toc.blocks.len()) != Some(original_toc.blocks.as_slice()) {
        return Err(IoStoreError::Package(
            "existing compression blocks were rewritten",
        ));
    }
    if saved_toc.block_size != original_toc.block_size
        || saved_toc.compression_methods != original_toc.compression_methods
    {
        return Err(IoStoreError::Package("compression parameters changed"));
    }
    Ok(())
}

/// Assert the saved TOC's perfect-hash state is the one the plan intended:
/// either the table was dropped wholesale (along with the overflow list it
/// serves), or it survived byte-for-byte with the existing overflow entries
/// intact and only the retired indices removed.
///
/// This is checked on the TOC bytes rather than through the reopened reader on
/// purpose. [`IoStoreArchive::find_chunk`] resolves ids with a linear scan, so
/// it would happily confirm every chunk in a container whose hash table no
/// longer addresses them — the failure is invisible until the game mounts it.
fn validate_perfect_hash_result(
    original_toc: &ParsedToc,
    saved_toc: &ParsedToc,
    plan: &TocAppendPlan,
) -> Result<()> {
    if plan.dropped_perfect_hash {
        if !saved_toc.perfect_hash_seeds.is_empty()
            || !saved_toc.chunks_without_perfect_hash.is_empty()
        {
            return Err(IoStoreError::Package(
                "perfect-hash table was not dropped as planned",
            ));
        }
        return Ok(());
    }
    if saved_toc.perfect_hash_seeds != original_toc.perfect_hash_seeds {
        return Err(IoStoreError::Package("perfect-hash seeds changed"));
    }
    let mut expected = toc_overflow_indices(&original_toc.chunks_without_perfect_hash)?;
    expected.retain(|index| !plan.retired_chunk_indices.contains(&(*index as u32)));
    let saved = toc_overflow_indices(&saved_toc.chunks_without_perfect_hash)?;
    if saved.get(..expected.len()) != Some(expected.as_slice()) {
        return Err(IoStoreError::Package(
            "existing perfect-hash overflow changed",
        ));
    }
    Ok(())
}

fn toc_overflow_contains(bytes: &[u8], chunk_index: u32) -> bool {
    bytes
        .as_chunks::<4>().0.iter()
        .any(|raw| i32::from_le_bytes(*raw) == chunk_index as i32)
}

fn validate_cloned_package(
    cloned: &ClonedTagPackage,
    request: &InPlaceTagDuplicate<'_>,
    package_bytes: &[u8],
) -> Result<()> {
    use crate::iostore::compat::{CE_CONTAINER_HEADER_VERSION, CE_TOC_VERSION};

    let mut cursor = Cursor::new(package_bytes);
    let parsed = FZenPackageHeader::deserialize(
        &mut cursor,
        None,
        CE_TOC_VERSION,
        CE_CONTAINER_HEADER_VERSION,
        None,
    )
    .map_err(|e| IoStoreError::package_because("saved cloned .uasset did not parse", e))?;
    if parsed.package_name() != request.destination_package_path {
        return Err(IoStoreError::Package(
            "cloned package identity is incorrect",
        ));
    }
    let export = parsed
        .export_map
        .first()
        .ok_or(IoStoreError::Package("saved cloned .uasset has no export"))?;
    if parsed.name_map.get(export.object_name) != cloned.object_name
        || export.public_export_hash != crate::iostore::package::imports::public_export_hash(&cloned.object_name)
    {
        return Err(IoStoreError::Package("cloned export identity is incorrect"));
    }
    if parsed.bulk_data.first().map(|entry| entry.serial_size)
        != Some(request.tag_bytes.len() as i64)
    {
        return Err(IoStoreError::Package("cloned bulk SerialSize is incorrect"));
    }

    let source = &cloned.source_header;
    if parsed.import_map != source.import_map
        || parsed.imported_packages != source.imported_packages
        || parsed.imported_public_export_hashes != source.imported_public_export_hashes
        || parsed.imported_package_names != source.imported_package_names
        || parsed.shader_map_hashes != source.shader_map_hashes
        || parsed.versioning_info != source.versioning_info
        || parsed.export_bundle_headers != source.export_bundle_headers
        || parsed.export_bundle_entries != source.export_bundle_entries
        || parsed.dependency_bundle_headers != source.dependency_bundle_headers
        || parsed.dependency_bundle_entries != source.dependency_bundle_entries
        || parsed.internal_dependency_arcs != source.internal_dependency_arcs
        || parsed.external_package_dependencies != source.external_package_dependencies
        || parsed.cell_import_map != source.cell_import_map
        || parsed.cell_export_map != source.cell_export_map
        || parsed.is_unversioned != source.is_unversioned
        || parsed.container_header_version != source.container_header_version
        || parsed.summary.has_versioning_info != source.summary.has_versioning_info
        || parsed.summary.package_flags != source.summary.package_flags
        || parsed.summary.cooked_header_size != source.summary.cooked_header_size
        || parsed.summary.source_name != source.summary.source_name
    {
        return Err(IoStoreError::Package("cloned package metadata changed"));
    }

    let mut expected_exports = source.export_map.clone();
    expected_exports[0].object_name = export.object_name;
    expected_exports[0].public_export_hash = export.public_export_hash;
    if parsed.export_map != expected_exports {
        return Err(IoStoreError::Package("cloned export metadata changed"));
    }
    let mut expected_bulk = source.bulk_data.clone();
    expected_bulk[0].serial_size = request.tag_bytes.len() as i64;
    if parsed.bulk_data != expected_bulk {
        return Err(IoStoreError::Package("cloned bulk metadata changed"));
    }

    let source_names = source.name_map.copy_raw_names();
    let parsed_names = parsed.name_map.copy_raw_names();
    if parsed_names.get(..source_names.len()) != Some(source_names.as_slice()) {
        return Err(IoStoreError::Package("cloned name map changed"));
    }
    let header_size = parsed.summary.header_size as usize;
    if header_size > package_bytes.len() || package_bytes[header_size..] != cloned.export_payload {
        return Err(IoStoreError::Package("cloned export payload changed"));
    }
    let source_payloads = crate::iostore::package::builder::read_payloads(
        source,
        request.source_uasset,
    )
    .map_err(|e| IoStoreError::package_because("source export payloads did not parse", e))?;
    let parsed_payloads = crate::iostore::package::builder::read_payloads(&parsed, package_bytes)
        .map_err(|e| IoStoreError::package_because("cloned export payloads did not parse", e))?;
    if parsed_payloads != source_payloads {
        return Err(IoStoreError::Package("cloned export payloads changed"));
    }
    Ok(())
}

/// Write an override container that replaces one tag with `new_tag_bytes`.
///
/// Reuses the original `.ubulk` chunk id from `base`; when the edit changed the
/// tag's size it also overrides the paired `.uasset` with its bulk-data map
/// `SerialSize` patched to the new length (UE reads the tag length from there).
/// The base container is only read, never modified. `out_utoc` should be named
/// with a `_P` suffix (e.g. `mymod-WinGDK_P.utoc`) for patch priority; the
/// sibling `.ucas` and a `.pak` stub are written alongside (the game only mounts
/// containers it discovers via a `Paks/*.pak` scan).
pub fn write_tag_override(
    base: &IoStoreArchive,
    ubulk_path: &str,
    new_tag_bytes: &[u8],
    out_utoc: &std::path::Path,
) -> Result<()> {
    let mut writer = OverrideContainerWriter::new("../../../");
    add_override_to_writer(&mut writer, base, ubulk_path, new_tag_bytes, None)?;
    writer.write(out_utoc)
}

/// A brand-new tag package to add to an override container: a donor `.uasset`
/// to take the package structure from, the new tag `.ubulk` bytes, the target UE
/// package path (`/Game/Tags/<rel>-<group>`), and an optional old→new package
/// redirect for renames.
pub struct NewPackage<'a> {
    /// Any shipped tag's `.uasset`, for its package *structure* only.
    ///
    /// It does not have to be of the destination group. Everything group-shaped
    /// -- the wrapper class, its CDO, the script imports naming them, and the
    /// flag pair -- is derived from `new_package_path`, because the game ships
    /// no tag at all for 38 of the 139 defined groups and those could otherwise
    /// never be created.
    ///
    /// A donor of another group must carry no properties of its own: they are
    /// positional against the donor class's schema and would name different
    /// properties under the destination's. The 47 bare groups all qualify.
    pub template_uasset: &'a [u8],
    pub tag_bytes: &'a [u8],
    pub new_package_path: &'a str,
    pub redirect_from: Option<&'a str>,
    /// What the new tag's `AssetReference` should point at.
    ///
    /// `None` leaves it unset, which is the right default and a change from
    /// what cloning did. The template is a *donor* -- some other tag of the same
    /// group -- and copying its export payload verbatim made a new biped
    /// silently present as whichever biped supplied the template, with that
    /// tag's dependency list attached. Nothing said so.
    ///
    /// Applies to [`WrapperOrigin::Template`] only: a copy keeps its original's
    /// binding, and asking for another is refused.
    pub asset_reference: Option<ImportTarget>,
    /// What the donor is *to* this tag, which decides whether its bindings are
    /// the new tag's bindings. See [`WrapperOrigin`].
    pub origin: WrapperOrigin,
}

/// What a donor `.uasset` is to the new tag being written.
///
/// The two differ in one thing that matters: whether the donor's own bindings
/// -- `AssetReference`, `CookedAssetsReferencedByTag`, and anything else naming
/// another package -- say something true about the tag being created.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum WrapperOrigin {
    /// An unrelated tag, supplying package structure only. Its bindings belong
    /// to it, not to the group, so a clone that kept them would present as the
    /// donor and declare the donor's dependencies. They are stripped.
    #[default]
    Template,
    /// The tag being copied. Its bindings *are* the copy's bindings: a
    /// duplicate of a biped presents as the same Blueprint and depends on the
    /// same assets, so the wrapper carries over whole and only identity
    /// changes.
    ///
    /// This is also the only way a copy of a `model` can work. Stripping
    /// rebuilds the import map from the script slots alone, which orphans
    /// `ModelRegionStringTable` -- a third property, on 364 shipped models,
    /// that names a package the two stripped ones never did.
    Copy,
}

/// Add one same-name override (edited tag, plus the paired `.uasset` with its
/// bulk `SerialSize` patched to the new length) to an in-progress override
/// container writer.
///
/// The `.uasset` rides along even when the edit did not change the tag's length
/// and the patch is a no-op. It costs one small chunk, and it makes the mod
/// self-contained: in-place surgery on a container can only repoint chunks it
/// already has, so a mod that shipped the `.ubulk` alone could never be edited
/// again into a different length.
fn add_override_to_writer(
    w: &mut OverrideContainerWriter,
    archive: &IoStoreArchive,
    ubulk_path: &str,
    new_bytes: &[u8],
    new_uasset: Option<&[u8]>,
) -> Result<()> {
    let ub_id = archive.chunk_id_for(ubulk_path)?;
    let old_len = archive.uncompressed_len(ubulk_path)?;
    let size_changed = new_bytes.len() as u64 != old_len;
    let ua_path = ubulk_path
        .strip_suffix(".ubulk")
        .map(|s| format!("{s}.uasset"))
        .ok_or(IoStoreError::Package("path is not a .ubulk"))?;
    if !archive.contains(&ua_path) {
        // Only fatal when something actually has to be written into it.
        if size_changed || new_uasset.is_some() {
            return Err(IoStoreError::Package(
                "size-changing edit but no paired .uasset to patch",
            ));
        }
    } else {
        let ua_id = archive.chunk_id_for(&ua_path)?;
        // A rebuilt wrapper replaces the shipped one outright. Its bulk-data
        // entry still declares the *original* tag length -- rebuilding changed
        // properties, not the payload it points at -- so the same patch applies
        // to either source.
        let mut ua = match new_uasset {
            Some(bytes) => bytes.to_vec(),
            None => archive.read(&ua_path)?,
        };
        match patch_uasset_serial_size(&mut ua, old_len, new_bytes.len() as u64) {
            Ok(()) => w.add_chunk(ua_id, ua),
            // A same-length edit needs nothing patched into the `.uasset`, so an
            // unrecognised one is not worth failing the export over -- but a
            // rebuilt wrapper still has to ship, or the edit is silently lost.
            Err(e) if size_changed => return Err(e),
            Err(_) => {
                if new_uasset.is_some() {
                    w.add_chunk(ua_id, ua);
                }
            }
        }
    }
    w.add_chunk(ub_id, new_bytes.to_vec());
    Ok(())
}

/// The export data after a parsed package's header.
///
/// `header_size` is the package's own word, read from container bytes, so a
/// header that claims more than the package holds is refused with `what`
/// rather than sliced into a panic.
fn package_tail<'a>(header: &FZenPackageHeader, bytes: &'a [u8], what: &'static str) -> Result<&'a [u8]> {
    bytes
        .get(header.summary.header_size as usize..)
        .ok_or(IoStoreError::Package(what))
}

/// Add one brand-new tag package (retargeting the donor `.uasset` to
/// `new_package_path`'s identity and group, setting the `.ubulk` content, plus
/// an optional redirect) to an in-progress override container writer.
fn add_new_package_to_writer(w: &mut OverrideContainerWriter, pkg: &NewPackage) -> Result<()> {
    use crate::iostore::package::imports::split_tag_package;
    use crate::iostore::package::ue_types::EIoStoreTocVersion;
    use crate::iostore::package::zen::FZenPackageHeader;
    const HV: EIoContainerHeaderVersion = EIoContainerHeaderVersion::SoftPackageReferences;
    let cv = EIoStoreTocVersion::ReplaceIoChunkHashWithIoHash;

    // The new name is hashed into the package id and registered in the
    // container header, so it takes the same forms the duplicate path accepts,
    // and so does a redirect's source.
    if !valid_package_path(pkg.new_package_path) {
        return Err(IoStoreError::Package("a new tag package path is not a valid /Game/ package path"));
    }
    if pkg.redirect_from.is_some_and(|old| !valid_package_path(old)) {
        return Err(IoStoreError::Package("a new tag's redirect source is not a valid /Game/ package path"));
    }

    // Parse the template package and mutate its identity.
    let mut cur = std::io::Cursor::new(pkg.template_uasset);
    let mut hdr = FZenPackageHeader::deserialize(&mut cur, None, cv, HV, None)
        .map_err(|e| IoStoreError::package_because("failed to parse template .uasset", e))?;
    if hdr.export_map.is_empty() {
        return Err(IoStoreError::Package("template .uasset has no export"));
    }
    let export_data = package_tail(&hdr, pkg.template_uasset, "template .uasset header exceeds its bytes")?.to_vec();

    // A donor only supplies structure. Everything that makes the wrapper belong
    // to a *group* is derived from the destination path, so a tag can be created
    // in a group the game ships no instance of -- there are 38 such groups, and
    // before this they could not be created at all.
    let Some((_, group)) = split_tag_package(pkg.new_package_path) else {
        return Err(IoStoreError::Package(
            "a new tag package path must be /Game/Tags/<path>-<group>",
        ));
    };

    // A copy keeps its donor's wrapper whole. Sanitizing exists to stop a new
    // tag inheriting an unrelated donor's bindings; for a copy the donor *is*
    // the original, so the bindings are the copy's own and stripping them is
    // the bug, not the fix.
    if pkg.origin == WrapperOrigin::Copy {
        // A copy ships its donor's binding untouched, so a requested one would
        // be dropped without a word; failing beats that, as the cross-group
        // path decides too.
        if pkg.asset_reference.is_some() {
            return Err(IoStoreError::Package(
                "a copied tag keeps its original's AssetReference; asset_reference applies to templates only",
            ));
        }
        // Structural for a copy, but checked rather than assumed: a donor of
        // another group would leave a property block indexed against another
        // class, which decodes to plausible values instead of failing.
        let class_path = crate::iostore::package::imports::tag_wrapper_class_path(group);
        if hdr.export_map[0].class_index != FPackageObjectIndex::create_script_import(&class_path) {
            return Err(IoStoreError::Package(
                "a copied wrapper must be of the tag's own group",
            ));
        }
        return finish_new_package(w, pkg, hdr, &export_data, group);
    }

    // Strip what belongs to the donor rather than to the new tag, and set the
    // caller's binding if they gave one. Falls back to the verbatim copy only
    // when the wrapper carries nothing to strip.
    // On a scratch copy: the sanitizer rewrites import slots before it touches
    // the payload, so a mid-way bail that fell back to the verbatim export would
    // ship a header describing imports the payload no longer matches.
    let mut sanitized_hdr = hdr.clone();
    let sanitized = sanitize_donated_export(&mut sanitized_hdr, &export_data, pkg);
    // Decided by the class check itself: a same-group donor with nothing to
    // strip is still a same-group donor.
    let donor_was_same_group = !matches!(sanitized, Err(SanitizeSkip::OtherGroup));
    let export_data = match sanitized {
        Ok(bytes) => {
            hdr = sanitized_hdr;
            bytes
        }
        Err(SanitizeSkip::NothingToStrip | SanitizeSkip::OtherGroup) => export_data,
        Err(SanitizeSkip::Failed(e)) => return Err(e),
    };

    if !donor_was_same_group {
        // `sanitize_donated_export` decodes against the donor's own class, and
        // declines when that is not the destination group's. So a cross-group
        // donor arrives here unsanitized, and only an *empty* property block is
        // transferable: a present property is indexed against the donor class's
        // schema and would name a different property under the new class.
        //
        // Nothing shipped needs the general case -- every caller creating a tag
        // donates from one of the 47 bare groups -- so this is a guard, not a
        // limitation to work around.
        if !crate::iostore::object::export::export_block_is_empty(&export_data)
            .map_err(|e| IoStoreError::package_because("could not read a donated wrapper's property block", e))?
        {
            return Err(IoStoreError::Package(
                "a new tag needs a donor of its own group, or one whose wrapper carries no properties",
            ));
        }
        if pkg.asset_reference.is_some() {
            // Applying it would mean encoding against the destination class with
            // a block laid out for the donor's. Failing beats silently dropping
            // the binding the caller asked for.
            return Err(IoStoreError::Package(
                "a new tag's AssetReference needs a donor of its own group",
            ));
        }
    }
    finish_new_package(w, pkg, hdr, &export_data, group)
}

/// Retarget a prepared wrapper to the new tag's identity and group, and add it
/// to the writer.
///
/// Shared by both [`WrapperOrigin`] paths so identity is stamped by one piece of
/// code: a copy and a new tag differ only in what reaches here.
fn finish_new_package(
    w: &mut OverrideContainerWriter,
    pkg: &NewPackage,
    mut hdr: crate::iostore::package::zen::FZenPackageHeader,
    export_data: &[u8],
    group: &str,
) -> Result<()> {
    const HV: EIoContainerHeaderVersion = EIoContainerHeaderVersion::SoftPackageReferences;
    retarget_wrapper_to_group(&mut hdr, group)?;

    let new_obj = pkg
        .new_package_path
        .rsplit('/')
        .next()
        .unwrap_or(pkg.new_package_path);
    hdr.summary.name = hdr.name_map.store(pkg.new_package_path);
    hdr.export_map[0].object_name = hdr.name_map.store(new_obj);
    hdr.export_map[0].public_export_hash = crate::iostore::package::imports::public_export_hash(new_obj);
    // The tag body ships as the package's bulk chunk, so the wrapper has to
    // describe it, through the same check the duplicate and rename paths use.
    set_sole_bulk_serial_size(&mut hdr, pkg.tag_bytes.len() as i64)?;

    let mut store = StoreEntry::default();
    let mut buf = std::io::Cursor::new(Vec::new());
    hdr.serialize(&mut buf, &mut store, HV)
        .map_err(|e| IoStoreError::package_because("failed to serialize .uasset", e))?;
    let mut new_uasset = buf.into_inner();
    new_uasset.extend_from_slice(export_data);

    // Compute new chunk ids from the new package path.
    // A package id, which `FPackageId::from_name` computes; lookups by name
    // find the new package only if both sides hash it the same way.
    let new_pid = FPackageId::from_name(pkg.new_package_path).0;
    let uasset_id = make_chunk_id(new_pid, 0, CHUNK_TYPE_EXPORT_BUNDLE_DATA);
    let ubulk_id = make_chunk_id(new_pid, 0, CHUNK_TYPE_BULK_DATA);

    w.add_package(uasset_id, new_uasset, FPackageId(new_pid), store);
    w.add_chunk(ubulk_id, pkg.tag_bytes.to_vec());
    if let Some(old) = pkg.redirect_from {
        w.add_redirect(old, FPackageId(new_pid));
    }
    Ok(())
}

/// Point a wrapper at `group`'s tag-data-asset class.
///
/// Four things in a tag `.uasset` say which group it is -- the export's class
/// and its CDO, the script imports naming those two, and the flag pair -- and
/// all four are mechanically derivable from the group long name. Deriving them
/// is what lets any tag donate its structure to any other group; without it a
/// donor had to already be of the destination group, and the game ships no tag
/// at all for 38 of the 139 defined groups.
///
/// Identity (package name, object name, `public_export_hash`, bulk size) is the
/// caller's; this only handles what is group-shaped.
fn retarget_wrapper_to_group(hdr: &mut FZenPackageHeader, group: &str) -> Result<()> {
    use crate::iostore::package::imports::{
        read_import_slots, tag_package_flags, tag_wrapper_cdo_path, tag_wrapper_class_path,
        write_import_slots, ImportSlot, TAG_WRAPPER_MODULE_PATH,
    };

    let class = FPackageObjectIndex::create_script_import(&tag_wrapper_class_path(group));
    let cdo = FPackageObjectIndex::create_script_import(&tag_wrapper_cdo_path(group));
    let module = FPackageObjectIndex::create_script_import(TAG_WRAPPER_MODULE_PATH);
    let (object_flags, package_flags) = tag_package_flags(group);

    let export = hdr
        .export_map
        .first_mut()
        .ok_or(IoStoreError::Package("a tag wrapper has no export"))?;
    export.class_index = class;
    export.template_index = cdo;
    export.object_flags = object_flags;
    hdr.summary.package_flags = package_flags;

    // Rewritten in place rather than rebuilt: an export property names an import
    // by slot index, so reordering the map would silently re-point it. Every
    // shipped tag has exactly these three script imports, in this order.
    let mut slots = read_import_slots(hdr)
        .map_err(|e| IoStoreError::package_because("could not read a donated wrapper's import map", e))?;
    let mut retargeted = [class, cdo, module].into_iter();
    for slot in slots.iter_mut() {
        if let ImportSlot::Script(index) = slot {
            *index = retargeted.next().ok_or(IoStoreError::Package(
                "a donated wrapper has more than the three script imports a tag carries",
            ))?;
        }
    }
    if retargeted.next().is_some() {
        return Err(IoStoreError::Package(
            "a donated wrapper has fewer than the three script imports a tag carries",
        ));
    }
    write_import_slots(hdr, &slots)
        .map_err(|e| IoStoreError::package_because("could not rewrite a donated wrapper's import map", e))?;
    Ok(())
}

/// Why a donated export was left as-is.
enum SanitizeSkip {
    /// The wrapper declares nothing that could belong to the donor -- true for
    /// the 47 bare groups, where cloning was always correct.
    NothingToStrip,
    /// The donor's wrapper class is not the destination group's, so its block
    /// cannot be decoded against the new class at all.
    OtherGroup,
    Failed(IoStoreError),
}

/// Remove the donor tag's own bindings from a cloned wrapper, and apply the
/// caller's `AssetReference` if they supplied one.
///
/// `AssetReference` names the Blueprint the tag presents as, and
/// `CookedAssetsReferencedByTag` is the donor's dependency list. Both are
/// properties of the donor, not of the group, so a clone carries them into a
/// tag they say nothing true about.
///
/// `CookedAssetsReferencedByTag` is cleared rather than rebuilt. Deriving the
/// real set means walking the new tag's body for its references, which is a
/// larger job; an empty list is a shape 9,118 shipped tags already have, and
/// resolution is ultimately by name with a group-default fallback, so an absent
/// entry degrades rather than breaks. Rebuilding it properly is the follow-up.
fn sanitize_donated_export(
    hdr: &mut FZenPackageHeader,
    export_data: &[u8],
    pkg: &NewPackage<'_>,
) -> std::result::Result<Vec<u8>, SanitizeSkip> {
    use crate::iostore::object::export::{read_export, write_export};
    use crate::iostore::package::imports::{
        ImportSlot, read_import_slots, split_tag_package, tag_wrapper_class_path,
        write_import_slots,
    };
    use crate::iostore::usmap::Usmap;

    // Without a group the donor cannot be shown to match, so it takes the
    // cross-group path and its stricter checks.
    let Some((_, group)) = split_tag_package(pkg.new_package_path) else {
        return Err(SanitizeSkip::OtherGroup);
    };
    let class_path = tag_wrapper_class_path(group);
    // Verify against the template rather than trusting the name: a donor of a
    // different group would otherwise be decoded against the wrong schema, which
    // does not error -- it produces plausible values.
    let Some(export_entry) = hdr.export_map.first() else {
        return Err(SanitizeSkip::NothingToStrip);
    };
    if export_entry.class_index != FPackageObjectIndex::create_script_import(&class_path) {
        return Err(SanitizeSkip::OtherGroup);
    }
    // Re-encoding changes export 0's length and only its size is patched, so a
    // second export's offset would go stale, and an export 0 that does not
    // start the payload would be decoded from the wrong bytes.
    if hdr.export_map.len() != 1 || export_entry.cooked_serial_offset != 0 {
        return Err(SanitizeSkip::NothingToStrip);
    }
    let class = class_path
        .rsplit('.')
        .next()
        .unwrap_or(&class_path)
        .to_owned();

    let Some(usmap) = Usmap::meteorite_shared() else {
        return Err(SanitizeSkip::Failed(IoStoreError::Package(
            "the bundled .usmap could not be loaded to read the donated wrapper",
        )));
    };
    if usmap.get(&class).is_none() {
        return Err(SanitizeSkip::NothingToStrip);
    }

    let payload_len = export_entry.cooked_serial_size as usize;
    let Some(payload) = export_data.get(..payload_len) else {
        return Err(SanitizeSkip::NothingToStrip);
    };
    let trailing = export_data[payload_len.min(export_data.len())..].to_vec();

    let names = hdr.name_map.copy_raw_names();
    let mut export = read_export(payload, &names, usmap, &class, export_entry.object_flags)
        .map_err(|e| {
            SanitizeSkip::Failed(IoStoreError::package_because("could not read the donated wrapper", e))
        })?;
    let Some(block) = export.properties_mut() else {
        return Err(SanitizeSkip::NothingToStrip);
    };
    let had_donor_data =
        block.get("AssetReference").is_some() || block.get("CookedAssetsReferencedByTag").is_some();
    if !had_donor_data && pkg.asset_reference.is_none() {
        return Err(SanitizeSkip::NothingToStrip);
    }

    block
        .entries
        .retain(|e| &*e.name != "AssetReference" && &*e.name != "CookedAssetsReferencedByTag");

    // Every package import existed to serve one of those two properties, so with
    // both gone only the script imports (class, CDO, module) are still named.
    // Rebuilding from the surviving slots is what drops the donor's packages
    // from `imported_packages` too, rather than leaving them declared.
    let slots: Vec<ImportSlot> = read_import_slots(hdr)
        .map_err(|_| SanitizeSkip::NothingToStrip)?
        .into_iter()
        .filter(|slot| matches!(slot, ImportSlot::Script(_)))
        .collect();
    write_import_slots(hdr, &slots).map_err(|_| SanitizeSkip::NothingToStrip)?;

    if let Some(target) = pkg.asset_reference.clone() {
        let block = export.properties_mut().expect("checked above");
        // Re-inserted through the same path an edit uses, so the import slot and
        // the property index are produced by one piece of code.
        crate::iostore::object::edit::set_object_property(
            hdr,
            block,
            "AssetReference",
            target,
            &class,
            usmap,
        )
        .map_err(|e| {
            // A requested binding that cannot be applied must fail loudly. The
            // fallback path ships the donor's wrapper, which is the exact
            // outcome the caller asked to avoid.
            SanitizeSkip::Failed(IoStoreError::package_because(
                "could not set the requested AssetReference on a new tag",
                e,
            ))
        })?;
    }

    let mut out = write_export(&class, &export, usmap)
        .map_err(|e| SanitizeSkip::Failed(IoStoreError::package_because("re-encode donated wrapper", e)))?;
    hdr.export_map[0].cooked_serial_size = out.len() as u64;
    out.extend_from_slice(&trailing);
    // Any object reference still pointing into the import map is dangling,
    // since every package slot was dropped: it would name past the end of the
    // map or, worse, the slot the new AssetReference just took. Checked at any
    // depth and whether or not a reference was set; only that one is exempt.
    if let Some(block) = export.properties() {
        let mut dangling = false;
        for entry in &block.entries {
            if pkg.asset_reference.is_some() && &*entry.name == "AssetReference" {
                continue;
            }
            entry.value.visit_object_refs(&mut |index| dangling |= index < 0);
        }
        if dangling {
            return Err(SanitizeSkip::Failed(IoStoreError::Package(
                "a donated wrapper kept an import reference after sanitizing",
            )));
        }
    }
    Ok(out)
}

/// Write one package into a standalone `_P` container: an override container
/// that adds a new or renamed tag package.
///
/// Retargets `template_uasset` to `new_package_path` -- identity *and* group,
/// so the donor need not be of the destination group -- sets the tag content in
/// the `.ubulk`, and writes the container with a ContainerHeader package-store
/// entry so the new package is locatable by the engine. `redirect_from` (the
/// old `/Game/Tags/...` package path) adds a rename redirect so existing
/// references resolve to the renamed tag. All hashing/ids derive from the
/// names; nothing depends on retoc at runtime.
///
/// `origin` is what `template_uasset` is *to* the tag being written, and only
/// the caller knows: a tag authored from an unrelated same-group donor is
/// [`WrapperOrigin::Template`], a tag copied from the very package that donated
/// the wrapper is [`WrapperOrigin::Copy`]. Assuming `Template` here is what made
/// a copy lose the bindings that were its own — see [`WrapperOrigin`].
pub fn write_new_tag_container(
    template_uasset: &[u8],
    tag_bytes: &[u8],
    new_package_path: &str,
    redirect_from: Option<&str>,
    origin: WrapperOrigin,
    out_utoc: &std::path::Path,
) -> Result<()> {
    let mut w = OverrideContainerWriter::new("../../../");
    add_new_package_to_writer(
        &mut w,
        &NewPackage {
            template_uasset,
            tag_bytes,
            new_package_path,
            redirect_from,
            asset_reference: None,
            origin,
        },
    )?;
    w.write(out_utoc)
}

/// One rebuilt package to bundle as a same-name override.
///
/// The difference from a tag override is what is being replaced: that path
/// swaps a tag's `.ubulk` blob and patches the paired `.uasset`'s recorded
/// length, leaving the package structure alone. This replaces the *package* —
/// the Zen header, export map and every export payload — which is what an edit
/// to a reflected property produces, since changing a property can move every
/// export after it.
pub struct PackageOverride<'a> {
    /// The container the package came from, used for its chunk id so the
    /// override lands on the same chunk the base container defines.
    pub archive: &'a IoStoreArchive,
    /// The package's `.uasset` path in that container.
    pub uasset_path: &'a str,
    /// The rebuilt package and its store entry, as returned together by
    /// [`write_package`](crate::iostore::package::builder::write_package).
    pub bytes: Vec<u8>,
    pub store: StoreEntry,
}

/// The package-store header of `archive`, and its chunk index.
fn read_store_header(archive: &IoStoreArchive) -> Result<(u32, FIoContainerHeader)> {
    let header_chunk = (0..archive.chunk_count())
        .find(|&index| {
            archive
                .chunk_id(index)
                .is_ok_and(|id| id.chunk_type() == CHUNK_TYPE_CONTAINER_HEADER)
        })
        .ok_or(IoStoreError::Package(
            "container has no writable package-store header",
        ))?;
    let header = FIoContainerHeader::deserialize(
        &mut std::io::Cursor::new(archive.read_chunk(header_chunk)?),
        None,
    )
    .map_err(|e| IoStoreError::package_because("container package-store header did not parse", e))?;
    Ok((header_chunk, header))
}

/// The store entry to install for a rebuilt package: the one built with it,
/// keeping the base entry's shader map hashes when it has none of its own.
///
/// A package parsed without its store entry (as every editor parses one)
/// rebuilds with no shader map hashes, because the header keeps them only in
/// the store entry. Installed as built, the entry would drop every hash a
/// material package had -- in place, permanently, in the game's own container.
fn installed_store_entry(rebuilt: &StoreEntry, base: Option<StoreEntry>) -> StoreEntry {
    let mut entry = rebuilt.clone();
    if entry.shader_map_hashes.is_empty()
        && let Some(base) = base
    {
        entry.shader_map_hashes = base.shader_map_hashes;
    }
    entry
}

/// `base_headers` holds each source archive's package-store header, read once
/// per archive (keyed by its address) for the shader map hashes.
fn add_package_override_to_writer(
    writer: &mut OverrideContainerWriter,
    over: &PackageOverride<'_>,
    base_headers: &mut HashMap<*const IoStoreArchive, Option<FIoContainerHeader>>,
) -> Result<()> {
    use crate::iostore::package::ue_types::EIoStoreTocVersion;
    use crate::iostore::package::zen::FZenPackageHeader;
    const HV: EIoContainerHeaderVersion = EIoContainerHeaderVersion::SoftPackageReferences;
    const CV: EIoStoreTocVersion = EIoStoreTocVersion::ReplaceIoChunkHashWithIoHash;

    let id = over.archive.chunk_id_for(over.uasset_path)?;
    // The package's own name is the identity the store is keyed by, and it is
    // inside the bytes we are about to write — so take it from there rather
    // than from the path, which is a filename convention.
    let header =
        FZenPackageHeader::deserialize(&mut std::io::Cursor::new(&over.bytes), None, CV, HV, None)
            .map_err(|e| IoStoreError::package_because("rebuilt package did not parse", e))?;
    let package_id = FPackageId::from_name(&header.package_name());
    // The chunk id came from the base container's path; the store key came from
    // the rebuilt name. If an edit moved the name, those two now disagree, and
    // the result is a container that builds and cannot be read: the engine
    // resolves a name to a package id and that id to a chunk id, so it would
    // compute one nothing in the container serves.
    //
    // `overwrite_packages_in_place_with` has always refused this. The override
    // path silently accepted it, which made renaming a package look like an
    // ordinary property edit right up until the mod did nothing.
    if id.package_id() != package_id.0.to_le_bytes() {
        return Err(IoStoreError::Package(
            "rebuilt package identity changed; renaming a package needs a new chunk id and a \
             container-header entry, not an override of the old one",
        ));
    }
    // An unreadable base header leaves the entry as built: the hashes are
    // what is kept, not what decides whether the override can be written.
    let base = base_headers
        .entry(std::ptr::from_ref(over.archive))
        .or_insert_with(|| read_store_header(over.archive).ok().map(|(_, header)| header))
        .as_ref()
        .and_then(|header| header.get_store_entry(package_id));
    writer.add_package(id, over.bytes.clone(), package_id, installed_store_entry(&over.store, base));
    Ok(())
}

/// Bundle rebuilt packages into an override (mod) container.
///
/// The store entry is re-declared rather than inherited, because an edit can
/// change `export_bundles_size` and the base container's entry would then
/// describe the old layout. The override container has higher priority, so its
/// entry is the one the engine uses.
pub fn write_package_mod_container(
    overrides: &[PackageOverride<'_>],
    out_utoc: &std::path::Path,
) -> Result<()> {
    write_combined_mod_container(&[], overrides, &[], out_utoc)
}

/// The package-store entries `archive`'s own container header holds for the
/// packages at `uasset_paths`, in order; `None` for one the header does not
/// list. For carrying packages already in an override container forward,
/// unchanged, into the container that replaces it.
pub fn package_store_entries(
    archive: &IoStoreArchive,
    uasset_paths: &[&str],
) -> Result<Vec<Option<StoreEntry>>> {
    let (_, header) = read_store_header(archive)?;
    uasset_paths
        .iter()
        .map(|path| {
            let id = archive.chunk_id_for(path)?;
            Ok(header.get_store_entry(FPackageId(u64::from_le_bytes(id.package_id()))))
        })
        .collect()
}

/// One rebuilt package to install into its existing source container.
pub struct PackageReplacement<'a> {
    pub uasset_path: &'a str,
    pub rebuilt_bytes: &'a [u8],
    pub store: &'a StoreEntry,
}

/// Overwrite several rebuilt packages inside one source container in a single
/// append/update operation. Every export-bundle chunk and the package-store
/// header are validated after reopening. UCAS writes are append-only; the
/// original UTOC is restored if any package fails validation, which makes the
/// newly appended bytes unreachable.
pub fn overwrite_packages_in_place_with(
    archive: &IoStoreArchive,
    utoc_path: &std::path::Path,
    replacements: &[PackageReplacement<'_>],
) -> Result<()> {
    use crate::iostore::package::ue_types::EIoStoreTocVersion;
    use std::io::Cursor;

    const HV: EIoContainerHeaderVersion = EIoContainerHeaderVersion::SoftPackageReferences;
    const CV: EIoStoreTocVersion = EIoStoreTocVersion::ReplaceIoChunkHashWithIoHash;

    if replacements.is_empty() {
        return Ok(());
    }

    let mut packages = Vec::with_capacity(replacements.len());
    let mut seen_chunks = std::collections::BTreeSet::new();
    for replacement in replacements {
        let package_chunk = archive.chunk_index_for(replacement.uasset_path)?;
        if !seen_chunks.insert(package_chunk) {
            return Err(IoStoreError::Package("the same package was replaced twice"));
        }
        let source_id = archive.chunk_id(package_chunk)?;
        if source_id.chunk_type() != CHUNK_TYPE_EXPORT_BUNDLE_DATA {
            return Err(IoStoreError::Package(
                "source path is not an export-bundle package",
            ));
        }
        let rebuilt = FZenPackageHeader::deserialize(
            &mut Cursor::new(replacement.rebuilt_bytes),
            None,
            CV,
            HV,
            None,
        )
        .map_err(|e| IoStoreError::package_because("rebuilt package did not parse", e))?;
        let package_id = FPackageId::from_name(&rebuilt.package_name());
        if source_id.package_id() != package_id.0.to_le_bytes() {
            return Err(IoStoreError::Package("rebuilt package identity changed"));
        }
        packages.push((package_chunk, source_id, package_id, replacement));
    }

    let (header_chunk, mut header) = read_store_header(archive)?;
    let header_id = archive.chunk_id(header_chunk)?;
    crate::iostore::compat::check_writable_container_header_version(header.version)
        .map_err(|e| IoStoreError::package_because("unsupported container package-store header", e))?;
    // What each store entry must read back as. The entries existed before the
    // write, so checking only that they are present would pass a failed update.
    let mut expected_stores = Vec::with_capacity(packages.len());
    for (_, _, package_id, replacement) in &packages {
        let Some(base) = header.get_store_entry(*package_id) else {
            return Err(IoStoreError::Package(
                "package is absent from the container store",
            ));
        };
        let installed = installed_store_entry(replacement.store, Some(base));
        header.add_package(*package_id, installed.clone());
        expected_stores.push((*package_id, installed));
    }
    let mut serialized = Cursor::new(Vec::new());
    header
        .serialize(&mut serialized)
        .map_err(|e| IoStoreError::package_because("container package-store header did not serialize", e))?;
    let mut header_bytes = serialized.into_inner();
    header_bytes.resize((header_bytes.len() + 15) & !15, 0);

    // The chunk indices above came from `archive`; refuse a handle that no
    // longer describes the file before anything is appended.
    let FreshToc { original_toc_bytes: original_toc, .. } = read_fresh_toc(archive, utoc_path)?;
    let mut chunks: Vec<(u32, Vec<u8>)> = packages
        .iter()
        .map(|(chunk, _, _, replacement)| (*chunk, replacement.rebuilt_bytes.to_vec()))
        .collect();
    chunks.push((header_chunk, header_bytes));
    if let Err(error) = overwrite_chunks_from_toc(utoc_path, &original_toc, &chunks) {
        return restore_original_toc(utoc_path, &original_toc, error);
    }

    let validation = (|| -> Result<()> {
        let reopened = IoStoreArchive::open(utoc_path)?;
        for (_, source_id, _, replacement) in &packages {
            let package_index = reopened
                .find_chunk(source_id)
                .ok_or(IoStoreError::Package("saved package chunk is absent"))?;
            if reopened.read_chunk(package_index)? != replacement.rebuilt_bytes {
                return Err(IoStoreError::Package(
                    "saved package bytes failed validation",
                ));
            }
        }
        let header_index = reopened
            .find_chunk(&header_id)
            .ok_or(IoStoreError::Package(
                "saved package-store header is absent",
            ))?;
        let saved_header = FIoContainerHeader::deserialize(
            &mut Cursor::new(reopened.read_chunk(header_index)?),
            None,
        )
        .map_err(|e| IoStoreError::package_because("saved package-store header did not parse", e))?;
        for (package_id, installed) in &expected_stores {
            // Compare what the header's version can hold: fields it does not
            // write (`export_bundles_size` past `Initial`) read back as zero.
            if saved_header.get_store_entry(*package_id)
                != Some(installed.as_stored(saved_header.version))
            {
                return Err(IoStoreError::Package(
                    "saved package-store entry failed validation",
                ));
            }
        }
        Ok(())
    })();
    if let Err(error) = validation {
        return restore_original_toc(utoc_path, &original_toc, error);
    }
    Ok(())
}

/// Overwrite one rebuilt package inside the container that currently supplies
/// it. This compatibility wrapper uses the same transactional batch path.
pub fn overwrite_package_in_place_with(
    archive: &IoStoreArchive,
    utoc_path: &std::path::Path,
    uasset_path: &str,
    rebuilt_bytes: &[u8],
    store: &StoreEntry,
) -> Result<()> {
    overwrite_packages_in_place_with(
        archive,
        utoc_path,
        &[PackageReplacement {
            uasset_path,
            rebuilt_bytes,
            store,
        }],
    )
}

/// Bundle several edited tags into ONE override (mod) container — a portable,
/// non-destructive overlay the game loads on top of the base. Each tag is a
/// same-name override: `(source_archive, ubulk_rel_path, new_tag_bytes)`. The
/// paired `.uasset` is included with its bulk size patched when an edit changed
/// the tag's length. Tags may come from different source paks (chunk ids are
/// globally unique). Writes the `.utoc`/`.ucas`/`.pak` triplet at `out_utoc`.
pub fn write_mod_container(
    tags: &[(&IoStoreArchive, &str, &[u8])],
    out_utoc: &std::path::Path,
) -> Result<()> {
    write_mod_container_ex(tags, &[], out_utoc)
}

/// Like [`write_mod_container`] but also bundles brand-new tag packages
/// (`new_packages`) alongside same-name `overrides`, into one override
/// container. Lets a mod contain both edited base-game tags and net-new tags.
pub fn write_mod_container_ex(
    overrides: &[(&IoStoreArchive, &str, &[u8])],
    new_packages: &[NewPackage],
    out_utoc: &std::path::Path,
) -> Result<()> {
    let full: Vec<TagOverride<'_>> = overrides
        .iter()
        .map(|&(archive, ubulk_path, tag_bytes)| TagOverride {
            archive,
            ubulk_path,
            tag_bytes,
            uasset_bytes: None,
        })
        .collect();
    write_mod_container_full(&full, new_packages, out_utoc)
}

/// One tag in an override container: its body, and optionally a rebuilt Unreal
/// wrapper to ship beside it.
///
/// `uasset_bytes` is what makes a *bridge* edit expressible. Without it an
/// override can only replace the `.ubulk`, so repointing a tag's
/// `AssetReference` at a different Blueprint -- a change that lives entirely in
/// the `.uasset` -- had nowhere to go and would export as a no-op.
pub struct TagOverride<'a> {
    pub archive: &'a IoStoreArchive,
    /// The `.ubulk` path in `archive`, which also names the paired `.uasset`.
    pub ubulk_path: &'a str,
    pub tag_bytes: &'a [u8],
    /// A rebuilt package replacing the shipped `.uasset`, or `None` to patch
    /// the shipped one as before.
    pub uasset_bytes: Option<&'a [u8]>,
}

/// As [`write_mod_container_ex`], with per-tag control over the wrapper.
pub fn write_mod_container_full(
    overrides: &[TagOverride<'_>],
    new_packages: &[NewPackage],
    out_utoc: &std::path::Path,
) -> Result<()> {
    write_combined_mod_container(overrides, &[], new_packages, out_utoc)
}

/// Build one mod container from Halo tag overrides, rebuilt ordinary Unreal
/// packages, and new tag packages.
///
/// Baboon's Campaign Evolved project can carry both kinds of edit at once. Two
/// independently written `_P` containers would make their relative priority a
/// filename accident and could not be published as one reviewed mod, so the
/// backend owns the combined operation.
pub fn write_combined_mod_container(
    tag_overrides: &[TagOverride<'_>],
    package_overrides: &[PackageOverride<'_>],
    new_packages: &[NewPackage],
    out_utoc: &std::path::Path,
) -> Result<()> {
    let mut w = OverrideContainerWriter::new("../../../");
    for over in tag_overrides {
        add_override_to_writer(
            &mut w,
            over.archive,
            over.ubulk_path,
            over.tag_bytes,
            over.uasset_bytes,
        )?;
    }
    let mut base_headers = HashMap::new();
    for over in package_overrides {
        add_package_override_to_writer(&mut w, over, &mut base_headers)?;
    }
    for pkg in new_packages {
        add_new_package_to_writer(&mut w, pkg)?;
    }
    w.write(out_utoc)
}

/// Overwrite a tag INSIDE an existing container, in place — **destructive**:
/// this modifies the game's own pak files. Appends the edited `.ubulk` (and the
/// paired `.uasset` with its bulk size patched, on a size change) to the `.ucas`
/// and rewrites the `.utoc` to point at the new bytes; the original chunk bytes
/// become dead space. Chunk ids/indices are unchanged, so the perfect-hash
/// tables stay valid and are preserved verbatim. Callers should confirm with the
/// user and recommend a backup first.
pub fn overwrite_tag_in_place(
    utoc_path: &std::path::Path,
    ubulk_rel_path: &str,
    new_tag_bytes: &[u8],
) -> Result<()> {
    // Resolve chunk indices + the paired .uasset via a fresh read-only handle.
    let updates = {
        let archive = IoStoreArchive::open(utoc_path)?;
        plan_tag_overwrite(&archive, ubulk_rel_path, new_tag_bytes)?
        // archive (and its mmap) dropped here, before we touch the files.
    };
    overwrite_chunks_in_place(utoc_path, &updates)
}

/// Like [`overwrite_tag_in_place`], but resolves the paths against an
/// already-open `archive` instead of a fresh handle.
///
/// Required for an override/mod container: it addresses chunks by id and ships
/// no directory index, so a freshly opened handle knows no paths at all and
/// every lookup fails with [`IoStoreError::NotFound`]. Only a handle whose file
/// list was rebuilt by [`IoStoreArchive::recover_entries`] can name the chunks —
/// pass that one here. `archive` must be a handle on `utoc_path`.
pub fn overwrite_tag_in_place_with(
    archive: &IoStoreArchive,
    utoc_path: &std::path::Path,
    ubulk_rel_path: &str,
    new_tag_bytes: &[u8],
) -> Result<()> {
    let updates = plan_tag_overwrite(archive, ubulk_rel_path, new_tag_bytes)?;
    overwrite_chunks_with_handle(archive, utoc_path, &updates)
}

/// Resolve what an in-place tag overwrite has to rewrite: the `.ubulk` chunk
/// itself, plus the paired `.uasset` with its bulk size patched when the edit
/// changed the tag's length. Returns `(chunk_index, new_bytes)` pairs ready for
/// [`overwrite_chunks_in_place`].
pub fn plan_tag_overwrite(
    archive: &IoStoreArchive,
    ubulk_rel_path: &str,
    new_tag_bytes: &[u8],
) -> Result<Vec<(u32, Vec<u8>)>> {
    plan_tag_overwrite_with(archive, ubulk_rel_path, new_tag_bytes, None)
}

/// As [`plan_tag_overwrite`], optionally replacing the paired `.uasset` with a
/// rebuilt one -- see [`TagOverride::uasset_bytes`].
pub fn plan_tag_overwrite_with(
    archive: &IoStoreArchive,
    ubulk_rel_path: &str,
    new_tag_bytes: &[u8],
    new_uasset: Option<&[u8]>,
) -> Result<Vec<(u32, Vec<u8>)>> {
    let ub_idx = archive.chunk_index_for(ubulk_rel_path)?;
    let old_len = archive.uncompressed_len(ubulk_rel_path)?;
    let mut updates = vec![(ub_idx, new_tag_bytes.to_vec())];
    if new_tag_bytes.len() as u64 != old_len || new_uasset.is_some() {
        let ua_path = ubulk_rel_path
            .strip_suffix(".ubulk")
            .map(|s| format!("{s}.uasset"))
            .ok_or(IoStoreError::Package("path is not a .ubulk"))?;
        if !archive.contains(&ua_path) {
            return Err(IoStoreError::Package(
                "size-changing edit but no paired .uasset to patch",
            ));
        }
        let ua_idx = archive.chunk_index_for(&ua_path)?;
        let mut ua = match new_uasset {
            Some(bytes) => bytes.to_vec(),
            None => archive.read(&ua_path)?,
        };
        // A rebuilt wrapper whose tag did not change length needs no patch, and
        // an unrecognised bulk entry must not stop it shipping. A changed length
        // must be patched, rebuilt wrapper or not, or UE reads the old one.
        let size_changed = new_tag_bytes.len() as u64 != old_len;
        match patch_uasset_serial_size(&mut ua, old_len, new_tag_bytes.len() as u64) {
            Ok(()) => {}
            Err(e) if size_changed => return Err(e),
            Err(_) => {}
        }
        updates.push((ua_idx, ua));
    }
    Ok(updates)
}

/// Core in-place surgery: append each `(chunk_index, new_bytes)` to the `.ucas`
/// and rewrite the `.utoc` to repoint those chunks at the appended data. Every
/// other section (chunk ids, perfect-hash seeds, method names, directory index)
/// is preserved verbatim, because a plan that only rewrites existing slots moves
/// nothing. The `.utoc` goes through the same atomic replace the other in-place
/// edits use, and the `.ucas` is flushed and synced before it.
///
/// The TOC is parsed by [`parse_toc`], like every other edit in this module. That
/// matters most here, because this rewrites a game's own container, and the
/// hand-rolled walk it replaces read three things wrong:
///
/// - a signed TOC's hash-table size was read as a *signed* integer, so a large
///   one wrapped and the walk landed back inside the file: the edit was accepted
///   and wrote a container the runtime then refused to open;
/// - a signed TOC's compression-method length was sliced before any bounds check,
///   which aborted the process on a container that merely lied about it;
/// - the append loop advanced by the compression block size, so a zero there
///   never ended — it wrote an endless run of empty blocks to the `.ucas`.
///
/// Its one guard, on the meta section, did catch an inflated entry, block, seed
/// or overflow count — by accident, with a message about truncation, and after
/// the slices above had already been taken.
pub fn overwrite_chunks_in_place(
    utoc_path: &std::path::Path,
    updates: &[(u32, Vec<u8>)],
) -> Result<()> {
    let original = std::fs::read(utoc_path)?;
    overwrite_chunks_from_toc(utoc_path, &original, updates)
}

/// [`overwrite_chunks_in_place`] for chunk indices resolved against `archive`.
///
/// The indices only mean anything in the TOC they were read from. If the file
/// on disk is no longer the one `archive` parsed (a game update, another tool,
/// a second editor), a different chunk may sit at that index now, so the write
/// is refused exactly as the duplicate, delete and rename paths refuse it.
fn overwrite_chunks_with_handle(
    archive: &IoStoreArchive,
    utoc_path: &std::path::Path,
    updates: &[(u32, Vec<u8>)],
) -> Result<()> {
    let FreshToc { original_toc_bytes, .. } = read_fresh_toc(archive, utoc_path)?;
    overwrite_chunks_from_toc(utoc_path, &original_toc_bytes, updates)
}

fn overwrite_chunks_from_toc(
    utoc_path: &std::path::Path,
    original: &[u8],
    updates: &[(u32, Vec<u8>)],
) -> Result<()> {
    let toc = parse_toc(original)?;
    let ucas_path = utoc_path.with_extension("ucas");
    let old_ucas_len = std::fs::metadata(&ucas_path)?.len();
    let replacements = updates
        .iter()
        .map(|(chunk_index, bytes)| ExistingTocReplacement {
            chunk_index: *chunk_index,
            bytes: bytes.clone(),
        })
        .collect();
    let plan = plan_toc_append(&toc, old_ucas_len, Vec::new(), replacements, &[], &[])?;
    append_ucas_items(&ucas_path, &plan.items)?;
    atomic_replace_file(utoc_path, &plan.new_toc)
}

/// Prepare the one experiment that decides whether renaming in place is worth
/// shipping at all.
///
/// Everything else about a rename can be proved here: the TOC surgery, the
/// tombstones, the directory index, the store entry, the rollback. What cannot
/// be proved here is whether the *game* loads the result — nothing in a pak
/// records how the runtime resolves a package id. The crate does read a
/// written redirect back (`validate_rename_result` refuses one that does not
/// round-trip), but whether the runtime honours it is unverified. So the
/// answer has to come from running the game, and this is the harness that sets
/// that up and says what to look for.
///
/// Runs only against a **copy** of an install, behind its own environment
/// variable, and refuses to run against the same directory `CE_PAKS` names.
/// Every other gated test in this crate reads paks; this one writes to them.
#[cfg(test)]
mod rename_experiment {
    use super::*;
    use std::collections::HashSet;
    use std::path::PathBuf;

    fn utocs_under(root: &str) -> Vec<PathBuf> {
        let mut utocs: Vec<PathBuf> = std::fs::read_dir(root)
            .expect("read the paks directory")
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .filter(|path| {
                path.extension()
                    .is_some_and(|extension| extension.eq_ignore_ascii_case("utoc"))
            })
            .filter(|path| {
                !path
                    .file_name()
                    .is_some_and(|name| name.eq_ignore_ascii_case("global.utoc"))
            })
            .collect();
        utocs.sort();
        utocs
    }

    fn header_of(bytes: &[u8]) -> Option<FZenPackageHeader> {
        use crate::iostore::compat::{CE_CONTAINER_HEADER_VERSION, CE_TOC_VERSION};
        FZenPackageHeader::deserialize(
            &mut Cursor::new(bytes),
            None,
            CE_TOC_VERSION,
            CE_CONTAINER_HEADER_VERSION,
            None,
        )
        .ok()
    }

    /// Which tag packages nothing imports, and which pak each one is in.
    ///
    /// Read-only, and gated on `CE_PAKS` like every other corpus control,
    /// because it only reads. It exists so the experiment does not have to take
    /// whatever candidate happens to sort first: that is in the largest pak, and
    /// restoring a 37 GB pak to undo a one-package edit is a bad trade. Pick a
    /// candidate in a small pak and pass it as `CE_RENAME_PACKAGE`.
    ///
    /// The count is also the answer to a real design question — how much of the
    /// corpus a zero-referrer restriction would leave usable.
    ///
    ///   CE_PAKS=/path/to/Meteorite/Content/Paks \
    ///     cargo test --release --features iostore rename_experiment \
    ///       -- --ignored --nocapture report_packages
    #[test]
    #[ignore = "requires a Campaign Evolved install; set CE_PAKS"]
    fn report_packages_nothing_imports() {
        let root = std::env::var("CE_PAKS").expect("set CE_PAKS to the game's Content/Paks");
        let utocs = utocs_under(&root);
        assert!(!utocs.is_empty(), "no pakchunk .utoc found under {root}");

        // Referrer count plus one example referrer's pak, per imported package.
        // Counts rather than lists, because the corpus has 122k packages and
        // keeping every edge would cost far more than the question is worth.
        let mut imported: std::collections::HashMap<String, (usize, String)> =
            std::collections::HashMap::new();
        let mut tags: Vec<(String, String)> = Vec::new();
        let mut assets: Vec<(String, String)> = Vec::new();
        for utoc in &utocs {
            let Ok(archive) = IoStoreArchive::open(utoc) else {
                continue;
            };
            let label = utoc
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_default();
            for entry in archive.entries() {
                let lower = entry.path.to_ascii_lowercase().replace('\\', "/");
                if !lower.ends_with(".uasset") {
                    continue;
                }
                let Ok(bytes) = archive.read(&entry.path) else {
                    continue;
                };
                let Some(header) = header_of(&bytes) else {
                    continue;
                };
                for import in &header.imported_package_names {
                    let slot = imported
                        .entry(import.to_ascii_lowercase())
                        .or_insert((0, label.clone()));
                    slot.0 += 1;
                }
                if lower.contains("/content/tags/") {
                    tags.push((label.clone(), header.package_name()));
                } else {
                    // Everything that is not a tag: meshes, textures, materials,
                    // Wwise events. These are what the *runtime* dereferences
                    // through the import path, which a tag wrapper may never do
                    // -- Campaign Evolved reads tag data through its own layer
                    // and reaches the cooked asset directly. A rename experiment
                    // on a tag can therefore pass while proving nothing.
                    assets.push((label.clone(), header.package_name()));
                }
            }
        }

        let mut by_pak: std::collections::BTreeMap<&str, Vec<&str>> =
            std::collections::BTreeMap::new();
        // Exactly one referrer is what experiments B and C need: with more than
        // one, a partial failure cannot be told from a partial success.
        let mut single: Vec<(&str, &str, &str)> = Vec::new();
        for (label, name) in &tags {
            match imported.get(&name.to_ascii_lowercase()) {
                None => by_pak.entry(label).or_default().push(name),
                Some((1, referrer)) => single.push((label, name, referrer)),
                Some(_) => {}
            }
        }
        let free: usize = by_pak.values().map(Vec::len).sum();
        let gb_of = |label: &str| {
            std::fs::metadata(
                std::path::Path::new(&root)
                    .join(label)
                    .with_extension("ucas"),
            )
            .map(|meta| meta.len() as f64 / 1024.0 / 1024.0 / 1024.0)
            .unwrap_or(0.0)
        };

        println!("\ntag packages               {}", tags.len());
        println!("with no importer at all    {free}");
        println!("with exactly one importer  {}\n", single.len());
        for (label, names) in &by_pak {
            println!(
                "{label:<28} {:>5} unimported  {:>6.2} GB ucas  e.g. {}",
                names.len(),
                gb_of(label),
                names[0]
            );
        }

        // Sorted so the cheapest pak to restore comes first, and same-pak
        // referrers before cross-pak ones -- B is the experiment to run before
        // C, because B failing makes C moot.
        println!("\nsingle-importer candidates, cheapest pak first:");
        single.sort_by(|a, b| {
            // Same pak before cross-pak, then cheapest to restore first. The
            // tuple compares a label against a label; comparing the package
            // name against it instead silently sorts by nothing at all.
            (a.0 != a.2).cmp(&(b.0 != b.2)).then(
                gb_of(a.0)
                    .partial_cmp(&gb_of(b.0))
                    .unwrap_or(std::cmp::Ordering::Equal),
            )
        });
        // Both kinds, cheapest of each, rather than the cheapest overall: the
        // two are different experiments and the cost of running them differs by
        // two orders of magnitude, so the choice is the caller's to make.
        for (scope, cross) in [
            ("B, referrer in the same pak", false),
            ("C, referrer elsewhere", true),
        ] {
            println!("\n  experiment {scope}:");
            let mut shown = 0;
            for (label, name, _) in single.iter().filter(|(l, _, r)| (l != r) == cross) {
                println!("  {:>6.2} GB  {label:<26} {name}", gb_of(label));
                shown += 1;
                if shown == 5 {
                    break;
                }
            }
            if shown == 0 {
                println!("  (none)");
            }
        }
        // Non-tag assets with exactly one referrer, in the cheapest paks. These
        // are the only subjects that can actually falsify the redirect question:
        // a mesh or texture that a single material or level imports is on the
        // runtime's import path, so withholding the redirect has to break
        // something visible. A test that cannot break anything cannot prove
        // anything either.
        let mut single_assets: Vec<(&str, &str, &str)> = assets
            .iter()
            .filter_map(
                |(label, name)| match imported.get(&name.to_ascii_lowercase()) {
                    Some((1, referrer)) => Some((label.as_str(), name.as_str(), referrer.as_str())),
                    _ => None,
                },
            )
            .collect();
        single_assets.sort_by(|a, b| {
            gb_of(a.0)
                .partial_cmp(&gb_of(b.0))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        println!(
            "\nnon-tag packages {}, of which {} have exactly one importer",
            assets.len(),
            single_assets.len()
        );
        println!("cheapest paks first:");
        for (label, name, referrer) in single_assets.iter().take(20) {
            println!(
                "  {:>6.2} GB  {label:<26} {name}\n              imported by {referrer}",
                gb_of(label)
            );
        }
        // A named slice of the corpus, for picking a subject by what it *is*
        // rather than by how cheap its pak is. Referrer counts here are UE
        // imports only -- a tag is also reached through Halo's own reference
        // path, which no count in this report can see, so a zero here does not
        // mean nothing points at it.
        if let Ok(filter) = std::env::var("CE_RENAME_FILTER") {
            let filter = filter.to_ascii_lowercase();
            let mut matched: Vec<(&str, &str, usize)> = tags
                .iter()
                .filter(|(_, name)| name.to_ascii_lowercase().contains(&filter))
                .map(|(label, name)| {
                    let count = imported
                        .get(&name.to_ascii_lowercase())
                        .map_or(0, |(count, _)| *count);
                    (label.as_str(), name.as_str(), count)
                })
                .collect();
            matched.sort_by_key(|(_, name, _)| *name);
            println!("\n{} tags matching {filter:?}:", matched.len());
            for (label, name, count) in matched.iter().take(40) {
                println!("  {count:>3} importers  {label:<26} {name}");
            }
        }

        assert!(!tags.is_empty(), "no tag package was found under CE_PAKS");
    }

    /// Move one package inside a copied install, and print what to watch for.
    ///
    /// Which experiment this is depends on what you point it at.
    ///
    /// **A — control.** No `CE_RENAME_PACKAGE`; a tag nothing imports is chosen
    /// for you. This isolates the container surgery from the redirect question
    /// entirely: if the level still loads, the TOC rewrite, the tombstones and
    /// the store re-registration are all sound. If A fails, the redirect was
    /// never the problem and the rest of the plan is moot.
    ///
    /// **B and C.** Name a package that something imports. One referrer in the
    /// same pak is B; one in a different pak is C. B passing and C failing is
    /// the signature of per-container redirect scoping, and it is the outcome
    /// most likely to slip past casual testing.
    ///
    /// The decisive observable is not "does it look right" — it is the game's
    /// own log. `LogStreaming` names the `FPackageId` in hex when a package
    /// import fails to resolve, so the old id printed below is what to search
    /// `Meteorite/Saved/Logs/*.log` for after loading a level.
    ///
    ///   CE_RENAME_EXPERIMENT=/path/to/a/COPY/of/Content/Paks \
    ///     cargo test --release --features iostore rename_experiment \
    ///       -- --ignored --nocapture
    #[test]
    #[ignore = "writes to a copied Campaign Evolved install; set CE_RENAME_EXPERIMENT"]
    fn move_one_package_in_a_copied_install() {
        let root = std::env::var("CE_RENAME_EXPERIMENT")
            .expect("set CE_RENAME_EXPERIMENT to a COPY of the game's Content/Paks");
        // The negative control, and the only thing that makes a positive result
        // mean anything. If the referrer still resolves with no redirect
        // installed, then whatever kept it working was never the redirect, and
        // a passing run with one proves nothing about it.
        let redirect = std::env::var("CE_RENAME_REDIRECT").as_deref() != Ok("0");
        // The other gated tests read; this one writes. Pointing it at the
        // install every other test measures would corrupt the baseline every
        // later answer is compared against.
        if let Ok(live) = std::env::var("CE_PAKS") {
            let same = std::fs::canonicalize(&root)
                .ok()
                .zip(std::fs::canonicalize(&live).ok())
                .is_some_and(|(a, b)| a == b);
            assert!(
                !same,
                "CE_RENAME_EXPERIMENT points at the same directory as CE_PAKS.\n\
                 Copy the Paks folder first — this test rewrites a .utoc in place."
            );
        }

        let utocs = utocs_under(&root);
        assert!(!utocs.is_empty(), "no pakchunk .utoc found under {root}");

        // One pass over every package, collecting what each one imports. Cheaper
        // than asking "who imports X?" per candidate, and it answers that for
        // every package at once.
        let mut imported: HashSet<String> = HashSet::new();
        let mut referrers_of_target: Vec<(String, String)> = Vec::new();
        let mut tags: Vec<(usize, String)> = Vec::new();
        let mut found: Option<(usize, String)> = None;
        let wanted = std::env::var("CE_RENAME_PACKAGE").ok();
        let wanted_lower = wanted.as_ref().map(|name| name.to_ascii_lowercase());

        for (index, utoc) in utocs.iter().enumerate() {
            let Ok(archive) = IoStoreArchive::open(utoc) else {
                continue;
            };
            let label = utoc
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_default();
            for entry in archive.entries() {
                let lower = entry.path.to_ascii_lowercase().replace('\\', "/");
                if !lower.ends_with(".uasset") {
                    continue;
                }
                let Ok(bytes) = archive.read(&entry.path) else {
                    continue;
                };
                let Some(header) = header_of(&bytes) else {
                    continue;
                };
                let name = header.package_name();
                // Located during the same pass that reads it, rather than by a
                // second search afterwards. A named package and a reported
                // candidate then agree by construction — a separate lookup can
                // disagree with the scan about where a package is, and the
                // failure looks like "not in any container" when it is right
                // there.
                if wanted_lower.as_deref() == Some(name.to_ascii_lowercase().as_str()) {
                    found = Some((index, name.clone()));
                }
                for import in &header.imported_package_names {
                    let import = import.to_ascii_lowercase();
                    if wanted_lower.as_deref() == Some(import.as_str()) {
                        referrers_of_target.push((name.clone(), label.clone()));
                    }
                    imported.insert(import);
                }
                if wanted.is_none() && lower.contains("/content/tags/") {
                    tags.push((index, name));
                }
            }
        }

        let (container, package) = match wanted {
            Some(package) => found.unwrap_or_else(|| {
                panic!("no package under {root} is named {package}");
            }),
            None => {
                let free: Vec<&(usize, String)> = tags
                    .iter()
                    .filter(|(_, name)| !imported.contains(&name.to_ascii_lowercase()))
                    .collect();
                println!(
                    "{} of {} tag packages have no importer at all",
                    free.len(),
                    tags.len()
                );
                let chosen = free
                    .first()
                    .expect("no tag package is free of importers; name one with CE_RENAME_PACKAGE");
                (chosen.0, chosen.1.clone())
            }
        };

        let (parent, leaf) = split_package_path(&package);
        let destination = format!("{parent}/baboonmoved-{leaf}");
        let old_id = FPackageId::from_name(&package);
        let new_id = FPackageId::from_name(&destination);
        let utoc = &utocs[container];

        println!("\n--- experiment ---");
        println!("container   {}", utoc.display());
        println!("from        {package}");
        println!("to          {destination}");
        println!("old id      0x{:016X}", old_id.0);
        println!("new id      0x{:016X}", new_id.0);
        println!(
            "redirect    {}",
            if redirect {
                "installed"
            } else {
                "NONE - negative control"
            }
        );
        println!("referrers   {}", referrers_of_target.len());
        for (referrer, label) in &referrers_of_target {
            let elsewhere = if label
                == &utoc
                    .file_name()
                    .map(|name| name.to_string_lossy().into_owned())
                    .unwrap_or_default()
            {
                "same pak"
            } else {
                "OTHER PAK — this is experiment C"
            };
            println!("            {referrer}  [{label}, {elsewhere}]");
        }

        let archive = IoStoreArchive::open(utoc).expect("open the container to write");
        rename_package_in_place_with(
            &archive,
            utoc,
            &InPlacePackageRename {
                old_package_path: &package,
                new_package_path: &destination,
                replacement_export_bundle: None,
                replacement_bulk_data: None,
                minimum_appended_index: None,
                redirect,
            },
        )
        .expect("the rename itself");
        drop(archive);

        // Reopening proves only that the write is well-formed. It says nothing
        // about the runtime, which is the entire point of the experiment.
        let reopened = IoStoreArchive::open(utoc).expect("reopen after the rename");
        assert!(
            reopened
                .find_chunk(&make_chunk_id(new_id.0, 0, CHUNK_TYPE_EXPORT_BUNDLE_DATA))
                .is_some(),
            "the package is at its new id"
        );
        assert!(
            reopened
                .find_chunk(&make_chunk_id(old_id.0, 0, CHUNK_TYPE_EXPORT_BUNDLE_DATA))
                .is_none(),
            "and no longer at the old one"
        );

        // Prove the redirect is in the container before any conclusion is drawn
        // about whether the engine honours it. A negative in-game result means
        // two completely different things depending on this, and the cheaper
        // explanation -- that nothing was written -- has to be eliminated first.
        if redirect {
            let header_index = (0..reopened.chunk_count())
                .find(|slot| {
                    reopened
                        .chunk_id(*slot)
                        .is_ok_and(|id| id.chunk_type() == CHUNK_TYPE_CONTAINER_HEADER)
                })
                .expect("the container has a header chunk");
            let header = FIoContainerHeader::deserialize(
                &mut Cursor::new(reopened.read_chunk(header_index).expect("read header")),
                None,
            )
            .expect("the container header parses");
            match header.lookup_package_redirect(old_id) {
                Some(target) if target == new_id => {
                    println!("redirect verified in container: old -> new")
                }
                Some(other) => panic!("redirect points at 0x{:016X}, not the new id", other.0),
                None => panic!("no redirect was written for 0x{:016X}", old_id.0),
            }
        }

        println!("\nwritten. now run the copied install and load a level, then:");
        println!("  grep -i {:016x} Meteorite/Saved/Logs/*.log", old_id.0);
        println!(
            "a hit is the runtime failing to resolve the old id — the redirect did not apply."
        );
        println!("no hit, and the asset renders: the redirect resolved imports.");
    }
}

#[cfg(test)]
mod tests;
