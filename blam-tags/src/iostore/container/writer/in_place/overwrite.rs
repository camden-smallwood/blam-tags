//! Overwriting chunks of an installed container with rebuilt tags and packages.

use crate::iostore::{FIoChunkId, IoStoreArchive, IoStoreError, Result};
use crate::iostore::container::header::{FIoContainerHeader, StoreEntry};
use crate::iostore::package::ue_types::FPackageId;
use crate::iostore::package::zen::FZenPackageHeader;
use crate::iostore::container::writer::CHUNK_TYPE_EXPORT_BUNDLE_DATA;
use crate::iostore::container::writer::mod_container::installed_store_entry;
use crate::iostore::container::writer::override_writer::patch_uasset_serial_size;
use crate::iostore::container::writer::toc::{ExistingTocReplacement, TocAppendPlan};
use super::{
    ContainerHeaderChunk, DuplicateFailurePoint, InPlaceTarget, container_header_chunk,
    open_in_place_target, serialize_aligned_container_header,
};
use super::validate::validate_overwrite_result;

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
    overwrite_packages_in_place_impl(archive, utoc_path, replacements, None)
}

pub(super) fn overwrite_packages_in_place_impl(
    archive: &IoStoreArchive,
    utoc_path: &std::path::Path,
    replacements: &[PackageReplacement<'_>],
    failure: Option<DuplicateFailurePoint>,
) -> Result<()> {
    use crate::iostore::compat::{CE_CONTAINER_HEADER_VERSION as HV, CE_TOC_VERSION as CV};
    use std::io::Cursor;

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

    // The chunk ids above came from `archive`; refuse a handle that no longer
    // describes the file before anything is appended.
    let target = open_in_place_target(archive, utoc_path)?;
    let ContainerHeaderChunk { id: header_id, mut header, .. } =
        container_header_chunk(archive, &target.toc, true)?
            .ok_or(IoStoreError::Package("container has no writable package-store header"))?;
    // What each store entry must read back as. The entries existed before the
    // write, so checking only that they are present would pass a failed update.
    let mut expected_stores = Vec::with_capacity(packages.len());
    for (_, _, package_id, replacement) in &packages {
        let Some(base) = header.store_entry(*package_id) else {
            return Err(IoStoreError::Package(
                "package is absent from the container store",
            ));
        };
        let installed = installed_store_entry(replacement.store, Some(base));
        header
            .replace_store_entry(*package_id, installed.clone())
            .map_err(|e| IoStoreError::package_because("the package-store entry cannot be replaced", e))?;
        expected_stores.push((*package_id, installed));
    }
    let header_bytes = serialize_aligned_container_header(&header)?;

    let mut chunks: Vec<(FIoChunkId, Vec<u8>)> = packages
        .iter()
        .map(|(_, source_id, _, replacement)| (*source_id, replacement.rebuilt_bytes.to_vec()))
        .collect();
    chunks.push((header_id, header_bytes));
    let (plan, written) = plan_overwrite(&target, &chunks)?;

    target.commit(&plan, failure, || {
        validate_overwrite_result(utoc_path, &target.toc, &written)?;
        let reopened = IoStoreArchive::open(utoc_path)?;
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
            if saved_header.store_entry(*package_id)
                != Some(&installed.as_stored(saved_header.version))
            {
                return Err(IoStoreError::Package(
                    "saved package-store entry failed validation",
                ));
            }
        }
        Ok(())
    })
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
    // Resolve chunk ids + the paired .uasset via a fresh read-only handle.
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
/// changed the tag's length. Returns `(chunk_id, new_bytes)` pairs ready for
/// [`overwrite_chunks_in_place`].
pub fn plan_tag_overwrite(
    archive: &IoStoreArchive,
    ubulk_rel_path: &str,
    new_tag_bytes: &[u8],
) -> Result<Vec<(FIoChunkId, Vec<u8>)>> {
    plan_tag_overwrite_with(archive, ubulk_rel_path, new_tag_bytes, None)
}

/// As [`plan_tag_overwrite`], optionally replacing the paired `.uasset` with a
/// rebuilt one -- see [`TagOverride::uasset_bytes`](crate::iostore::container::writer::TagOverride::uasset_bytes).
pub fn plan_tag_overwrite_with(
    archive: &IoStoreArchive,
    ubulk_rel_path: &str,
    new_tag_bytes: &[u8],
    new_uasset: Option<&[u8]>,
) -> Result<Vec<(FIoChunkId, Vec<u8>)>> {
    let ub_id = archive.chunk_id_for(ubulk_rel_path)?;
    let old_len = archive.uncompressed_len(ubulk_rel_path)?;
    let mut updates = vec![(ub_id, new_tag_bytes.to_vec())];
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
        let ua_id = archive.chunk_id_for(&ua_path)?;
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
        updates.push((ua_id, ua));
    }
    Ok(updates)
}

/// Core in-place surgery: append each `(chunk_id, new_bytes)` to the `.ucas`
/// and rewrite the `.utoc` to repoint those chunks at the appended data.
///
/// Chunks are named by id and resolved against the `.utoc` as it is on disk
/// when the write happens, never by an index read earlier: an index means
/// something only in the TOC it came from, so a container rewritten since
/// (a game update, another tool) could put a different chunk at it. An id
/// the TOC does not hold exactly once is refused before anything is written. Every
/// other section (chunk ids, perfect-hash seeds, method names, directory index)
/// is preserved verbatim, because a plan that only rewrites existing slots moves
/// nothing. The `.utoc` goes through the same atomic replace the other in-place
/// edits use, and the `.ucas` is flushed and synced before it.
///
/// The TOC is parsed by `Toc::parse_editable`, like every other edit in this module. That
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
    updates: &[(FIoChunkId, Vec<u8>)],
) -> Result<()> {
    overwrite_chunks(&InPlaceTarget::read(utoc_path)?, updates, None)
}

/// [`overwrite_chunks_in_place`] for chunks resolved against `archive`.
///
/// If the file on disk is no longer the one `archive` parsed (a game update,
/// another tool, a second editor), whatever was planned from `archive` (the
/// paired `.uasset`'s bulk size, say) may no longer describe it, so the write
/// is refused exactly as the duplicate, delete and rename paths refuse it.
pub(in crate::iostore::container::writer) fn overwrite_chunks_with_handle(
    archive: &IoStoreArchive,
    utoc_path: &std::path::Path,
    updates: &[(FIoChunkId, Vec<u8>)],
) -> Result<()> {
    overwrite_chunks(&open_in_place_target(archive, utoc_path)?, updates, None)
}

/// Plan, commit and validate an overwrite of existing chunks, rolling the
/// `.utoc` back if anything after the append fails.
pub(super) fn overwrite_chunks(
    target: &InPlaceTarget<'_>,
    updates: &[(FIoChunkId, Vec<u8>)],
    failure: Option<DuplicateFailurePoint>,
) -> Result<()> {
    let (plan, written) = plan_overwrite(target, updates)?;
    target.commit(&plan, failure, || validate_overwrite_result(target.utoc_path, &target.toc, &written))
}

/// One overwritten chunk as validation checks it: `(slot, id, new bytes)`.
type WrittenChunk<'u> = (u32, FIoChunkId, &'u [u8]);

/// Resolve each id to its slot in the target and plan the rewrite. Returns
/// the plan and what each update wrote, for validation.
fn plan_overwrite<'u>(
    target: &InPlaceTarget<'_>,
    updates: &'u [(FIoChunkId, Vec<u8>)],
) -> Result<(TocAppendPlan, Vec<WrittenChunk<'u>>)> {
    let written = updates
        .iter()
        .map(|(id, bytes)| Ok((sole_chunk_index(target, id)?, *id, bytes.as_slice())))
        .collect::<Result<Vec<_>>>()?;
    let replacements = written
        .iter()
        .map(|(chunk_index, _, bytes)| ExistingTocReplacement {
            chunk_index: *chunk_index,
            bytes: bytes.to_vec(),
        })
        .collect();
    let plan = target.plan(Vec::new(), replacements, &[], &[])?;
    Ok((plan, written))
}

/// The one slot holding `id`. Absent, or held twice (a TOC the game would
/// resolve arbitrarily), is refused: either way there is no chunk to rewrite.
fn sole_chunk_index(target: &InPlaceTarget<'_>, id: &FIoChunkId) -> Result<u32> {
    let toc = &target.toc;
    let index = toc
        .chunk_index_of(id)
        .ok_or(IoStoreError::Package("the chunk to overwrite is not in the container"))?;
    if toc.chunk_ids().skip(index as usize + 1).any(|other| other == *id) {
        return Err(IoStoreError::Package("the chunk to overwrite is in the container twice"));
    }
    Ok(index)
}
