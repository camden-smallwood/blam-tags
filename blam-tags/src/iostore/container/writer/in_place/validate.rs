//! What each in-place edit checks after reopening the container it wrote.

use crate::iostore::{Entry, FIoChunkId, IoStoreArchive, IoStoreError, Result};
use crate::iostore::container::header::FIoContainerHeader;
use crate::iostore::package::ue_types::FPackageId;
use crate::iostore::zen::FZenPackageHeader;
use std::collections::BTreeSet;
use std::io::Cursor;
use std::path::Path;
use crate::iostore::container::toc::{TOC_META_SIZE, Toc};
use crate::iostore::container::writer::toc::{TocAppendPlan, retire_chunk_id, toc_overflow_indices};
use super::{InPlacePackageRename, InPlaceTagDuplicate};
use super::delete::ResolvedTagDeletion;
use super::duplicate::ClonedTagPackage;
use super::rename::ResolvedPackageRename;

/// Reopen the container and prove the rename landed.
///
/// Not `validate_delete_result`: that asserts the chunk count is unchanged, and
/// a rename grows it by one slot per member. The rest of the obligations are the
/// same, plus the ones only a rename has — that the old ids are gone, the new
/// ones resolve, and the store entry moved.
pub(in crate::iostore::container::writer) fn validate_rename_result(
    utoc_path: &Path,
    original_toc: &Toc,
    request: &InPlacePackageRename<'_>,
    resolved: &ResolvedPackageRename,
    plan: &TocAppendPlan,
) -> Result<()> {
    let saved_toc = Toc::parse_editable(std::fs::read(utoc_path)?)?;

    if saved_toc.entry_count() != original_toc.entry_count() + resolved.members.len() as u32 {
        return Err(IoStoreError::Package(
            "rename did not add exactly one chunk per member",
        ));
    }
    validate_perfect_hash_result(original_toc, &saved_toc, plan)?;
    if saved_toc.partition_size() != original_toc.partition_size()
        || saved_toc.container_id() != original_toc.container_id()
        || saved_toc.block_size() != original_toc.block_size()
        || saved_toc.compression_methods_raw() != original_toc.compression_methods_raw()
    {
        return Err(IoStoreError::Package("rename changed TOC header fields"));
    }
    if saved_toc.block_slots().get(..original_toc.block_slots().len()) != Some(original_toc.block_slots()) {
        return Err(IoStoreError::Package(
            "rename rewrote existing compression blocks",
        ));
    }
    // Only the moved members' old slots and the rewritten ContainerHeader may
    // differ; every other chunk must still address the bytes it did, as the
    // delete and duplicate validators require.
    let mut touched: Vec<u32> = resolved.members.iter().map(|member| member.old_index).collect();
    touched.push(resolved.header_index);
    validate_untouched_chunks(original_toc, &saved_toc, &touched)?;

    // Each retired slot keeps its position and its retired marker, so the
    // surviving chunks' indices — and the perfect hash's modulo base — are
    // untouched.
    for member in &resolved.members {
        let slot = member.old_index as usize;
        let original_id = original_toc
            .chunk_id(member.old_index)
            .ok_or(IoStoreError::Package("a renamed chunk's old slot is outside the TOC"))?;
        let retired = retire_chunk_id(original_id);
        if saved_toc.chunk_id(slot as u32) != Some(retired) {
            return Err(IoStoreError::Package(
                "a renamed chunk's old slot was not retired",
            ));
        }
        if saved_toc.offset_length_slots().get(slot) != Some(&[0u8; 10]) {
            return Err(IoStoreError::Package(
                "a retired slot still points at payload",
            ));
        }
    }

    let reopened = IoStoreArchive::open(utoc_path)?;
    for member in &resolved.members {
        let Some(index) = reopened.find_chunk(&member.new_id) else {
            return Err(IoStoreError::Package(
                "a renamed chunk is missing from the reopened container",
            ));
        };
        // Read back, not only found: the moved payload must be the bytes the
        // plan wrote, as a duplicate's new chunks are checked.
        if reopened.read_chunk(index)? != member.bytes {
            return Err(IoStoreError::Package("a renamed chunk's bytes failed validation"));
        }
        let old_id = original_toc
            .chunk_id(member.old_index)
            .ok_or(IoStoreError::Package("a renamed chunk's old slot is outside the TOC"))?;
        if reopened.find_chunk(&old_id).is_some() {
            return Err(IoStoreError::Package(
                "a renamed chunk's old id still resolves",
            ));
        }
    }

    // Paths are only meaningful where a directory index exists. An indexless
    // overlay reconstructs them, and comparing against that would roll back
    // correct writes over recovered casing.
    if saved_toc.has_directory_index() {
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
        // Each surviving path must still resolve to the chunk it named, not
        // merely still be listed.
        for entry in &resolved.surviving_entries {
            let expected = original_toc
                .chunk_id(entry.chunk_index)
                .ok_or(IoStoreError::Package("a surviving directory entry has a bad chunk index"))?;
            if !reopened.contains(&entry.path) {
                return Err(IoStoreError::Package("rename dropped a surviving entry"));
            }
            if reopened.chunk_id_for(&entry.path)? != expected {
                return Err(IoStoreError::Package("a surviving directory entry changed"));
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
    // The entry itself, not only its presence: a rename that installed the
    // wrong entry under the right id would pass a presence check.
    match header.store_entry(resolved.new_package_id) {
        None => {
            return Err(IoStoreError::Package(
                "the renamed package is not in the package store",
            ));
        }
        Some(saved) if *saved != resolved.new_store.as_stored(header.version) => {
            return Err(IoStoreError::Package(
                "the renamed package's store entry failed validation",
            ));
        }
        Some(_) => {}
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

pub(super) fn validate_delete_result(
    utoc_path: &Path,
    original_toc: &Toc,
    resolved: &ResolvedTagDeletion,
    plan: &TocAppendPlan,
) -> Result<()> {
    let saved_toc = Toc::parse_editable(std::fs::read(utoc_path)?)?;

    // The assertion the whole design rests on. A shrinking chunk count would
    // change the perfect hash's modulo base for chunks nobody asked to touch.
    if saved_toc.entry_count() != original_toc.entry_count() {
        return Err(IoStoreError::Package("deletion changed the TOC chunk count"));
    }
    validate_perfect_hash_result(original_toc, &saved_toc, plan)?;
    if saved_toc.partition_size() != original_toc.partition_size()
        || saved_toc.container_id() != original_toc.container_id()
        || saved_toc.block_size() != original_toc.block_size()
        || saved_toc.compression_methods_raw() != original_toc.compression_methods_raw()
    {
        return Err(IoStoreError::Package("deletion changed TOC header fields"));
    }
    if saved_toc.block_slots().get(..original_toc.block_slots().len()) != Some(original_toc.block_slots()) {
        return Err(IoStoreError::Package(
            "deletion rewrote existing compression blocks",
        ));
    }

    let retired = [resolved.uasset_index, resolved.ubulk_index];
    for index in retired {
        let original_id = original_toc
            .chunk_id(index)
            .ok_or(IoStoreError::Package("retired chunk index out of range"))?;
        if saved_toc.chunk_id(index) != Some(retire_chunk_id(original_id)) {
            return Err(IoStoreError::Package("a retired chunk kept its id"));
        }
        if saved_toc.offset_length_slots().get(index as usize) != Some(&[0; 10])
            || saved_toc.meta_slots().get(index as usize) != Some(&[0; TOC_META_SIZE])
        {
            return Err(IoStoreError::Package("a retired chunk kept its payload"));
        }
    }
    let mut touched = retired.to_vec();
    touched.push(resolved.header_index);
    validate_untouched_chunks(original_toc, &saved_toc, &touched)?;

    let reopened = IoStoreArchive::open(utoc_path)?;
    if reopened.chunk_count() != original_toc.entry_count() {
        return Err(IoStoreError::Package("reopened chunk count is incorrect"));
    }
    if reopened.find_chunk(&resolved.uasset_id).is_some()
        || reopened.find_chunk(&resolved.ubulk_id).is_some()
    {
        return Err(IoStoreError::Package(
            "the deleted package is still resolvable",
        ));
    }
    let indexed = original_toc.has_directory_index();
    if indexed != reopened.has_directory_index() {
        return Err(IoStoreError::Package("directory-index mode changed"));
    }
    // Only an indexed container has paths to check. An indexless overlay
    // addresses everything by id, and the paths it appears to have are
    // reconstructed by the caller's recovery pass, not stored in the file.
    if indexed {
        for entry in &resolved.surviving_entries {
            let expected = original_toc
                .chunk_id(entry.chunk_index)
                .ok_or(IoStoreError::Package(
                    "a surviving directory entry has a bad chunk index",
                ))?;
            if reopened.chunk_id_for(&entry.path)? != expected {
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
    if saved_header.container_id.0 != original_toc.container_id()
        || saved_header.contains_package(resolved.package_id)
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

pub(super) fn validate_duplicate_result(
    utoc_path: &Path,
    original_toc: &Toc,
    old_entries: &[Entry],
    request: &InPlaceTagDuplicate<'_>,
    cloned: &ClonedTagPackage,
    header_id: FIoChunkId,
    plan: &TocAppendPlan,
) -> Result<()> {
    let saved_toc = Toc::parse_editable(std::fs::read(utoc_path)?)?;
    validate_perfect_hash_result(original_toc, &saved_toc, plan)?;
    if !plan.dropped_perfect_hash {
        for index in &plan.new_chunk_indices {
            if !toc_overflow_contains(saved_toc.overflow_bytes(), *index) {
                return Err(IoStoreError::Package(
                    "new chunk is absent from TOC overflow lookup",
                ));
            }
        }
    }

    let reopened = IoStoreArchive::open(utoc_path)?;
    if reopened.chunk_count() != original_toc.entry_count() + plan.new_chunk_indices.len() as u32 {
        return Err(IoStoreError::Package("reopened chunk count is incorrect"));
    }
    let indexed = original_toc.has_directory_index();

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
                .chunk_id(old_entry.chunk_index)
                .ok_or(IoStoreError::Package(
                    "old directory entry has a bad chunk index",
                ))?;
            if reopened.chunk_id_for(&old_entry.path)? != id {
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
    if saved_header.container_id.0 != original_toc.container_id()
        || saved_header.store_entry(cloned.package_id) != Some(&cloned.store.as_stored(saved_header.version))
    {
        return Err(IoStoreError::Package(
            "saved package-store entry is incorrect",
        ));
    }
    Ok(())
}

/// Reopen the container and prove an overwrite landed: each rewritten slot
/// keeps its id and reads back as the new bytes, every other chunk is
/// untouched, and the chunk count and perfect-hash table are as they were.
///
/// Before this, an overwrite was the one in-place edit with no read-back at
/// all, so a TOC that did not say what was planned stayed installed.
pub(super) fn validate_overwrite_result(
    utoc_path: &Path,
    original_toc: &Toc,
    written: &[(u32, FIoChunkId, &[u8])],
) -> Result<()> {
    let saved_toc = Toc::parse_editable(std::fs::read(utoc_path)?)?;
    if saved_toc.entry_count() != original_toc.entry_count() {
        return Err(IoStoreError::Package("an overwrite changed the chunk count"));
    }
    if saved_toc.perfect_hash_seeds() != original_toc.perfect_hash_seeds()
        || saved_toc.overflow_bytes() != original_toc.overflow_bytes()
    {
        return Err(IoStoreError::Package("an overwrite changed the perfect-hash table"));
    }
    let touched: Vec<u32> = written.iter().map(|(index, _, _)| *index).collect();
    validate_untouched_chunks(original_toc, &saved_toc, &touched)?;
    let reopened = IoStoreArchive::open(utoc_path)?;
    for (index, id, bytes) in written {
        if reopened.chunk_id(*index)? != *id {
            return Err(IoStoreError::Package("an overwritten chunk changed its id"));
        }
        if reopened.read_chunk(*index)? != *bytes {
            return Err(IoStoreError::Package("saved chunk bytes failed validation"));
        }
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
    original_toc: &Toc,
    saved_toc: &Toc,
    touched: &[u32],
) -> Result<()> {
    for (index, original_id) in original_toc.chunk_ids().enumerate() {
        if touched.contains(&(index as u32)) {
            continue;
        }
        if saved_toc.chunk_id(index as u32) != Some(original_id) {
            return Err(IoStoreError::Package("an existing chunk id changed"));
        }
        if saved_toc.offset_length_slots().get(index) != original_toc.offset_length_slots().get(index) {
            return Err(IoStoreError::Package("an existing chunk moved"));
        }
        if saved_toc.meta_slots().get(index) != original_toc.meta_slots().get(index) {
            return Err(IoStoreError::Package("an existing chunk's metadata changed"));
        }
    }
    if saved_toc.block_slots().get(..original_toc.block_slots().len()) != Some(original_toc.block_slots()) {
        return Err(IoStoreError::Package(
            "existing compression blocks were rewritten",
        ));
    }
    if saved_toc.block_size() != original_toc.block_size()
        || saved_toc.compression_methods_raw() != original_toc.compression_methods_raw()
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
    original_toc: &Toc,
    saved_toc: &Toc,
    plan: &TocAppendPlan,
) -> Result<()> {
    if plan.dropped_perfect_hash {
        if !saved_toc.perfect_hash_seeds().is_empty()
            || !saved_toc.overflow_bytes().is_empty()
        {
            return Err(IoStoreError::Package(
                "perfect-hash table was not dropped as planned",
            ));
        }
        return Ok(());
    }
    if saved_toc.perfect_hash_seeds() != original_toc.perfect_hash_seeds() {
        return Err(IoStoreError::Package("perfect-hash seeds changed"));
    }
    let mut expected = toc_overflow_indices(original_toc.overflow_bytes())?;
    expected.retain(|index| !plan.retired_chunk_indices.contains(&(*index as u32)));
    let saved = toc_overflow_indices(saved_toc.overflow_bytes())?;
    if saved.get(..expected.len()) != Some(expected.as_slice()) {
        return Err(IoStoreError::Package(
            "existing perfect-hash overflow changed",
        ));
    }
    Ok(())
}

pub(in crate::iostore::container::writer) fn toc_overflow_contains(bytes: &[u8], chunk_index: u32) -> bool {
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
    let first_export = expected_exports
        .first_mut()
        .ok_or(IoStoreError::Package("the source package has no export"))?;
    first_export.object_name = export.object_name;
    first_export.public_export_hash = export.public_export_hash;
    if parsed.export_map != expected_exports {
        return Err(IoStoreError::Package("cloned export metadata changed"));
    }
    let mut expected_bulk = source.bulk_data.clone();
    expected_bulk
        .first_mut()
        .ok_or(IoStoreError::Package("the source package has no bulk data"))?
        .serial_size = request.tag_bytes.len() as i64;
    if parsed.bulk_data != expected_bulk {
        return Err(IoStoreError::Package("cloned bulk metadata changed"));
    }

    let source_names = source.name_map.copy_raw_names();
    let parsed_names = parsed.name_map.copy_raw_names();
    if parsed_names.get(..source_names.len()) != Some(source_names.as_slice()) {
        return Err(IoStoreError::Package("cloned name map changed"));
    }
    let header_size = parsed.summary.header_size as usize;
    if package_bytes.get(header_size..) != Some(cloned.export_payload.as_slice()) {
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
