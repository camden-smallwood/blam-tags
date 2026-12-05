//! The override container writer: chunks in, a `.utoc`/`.ucas`/`.pak` triplet out.

use crate::io::atomic::{self, Commit};
use crate::iostore::{FIoChunkId, IoStoreError, Result};
use crate::iostore::container::header::{EIoContainerHeaderVersion, FIoContainerHeader, StoreEntry};
use crate::iostore::package::cityhash::container_id_from_name;
use crate::iostore::package::ue_types::{FIoContainerId, FPackageId};
use std::io::{BufWriter, Write};
use std::path::Path;
use super::{CHUNK_TYPE_CONTAINER_HEADER, make_chunk_id};
use super::in_place::atomic_replace_file;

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
pub(super) fn empty_pak_stub() -> Vec<u8> {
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
pub(super) fn encode_offset_length(offset: u64, length: u64) -> [u8; 10] {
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
pub(super) fn encode_block(offset: u64, comp_size: u32, raw_size: u32, method: u8) -> [u8; 12] {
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
