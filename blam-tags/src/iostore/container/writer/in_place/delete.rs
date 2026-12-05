//! Deleting a duplicated tag package from its container.

use crate::iostore::{CHUNK_TYPE_BULK_DATA, Entry, FIoChunkId, IoStoreArchive, IoStoreError, Result};
use crate::iostore::container::header::FIoContainerHeader;
use crate::iostore::package::ue_types::FPackageId;
use crate::iostore::zen::FZenPackageHeader;
use std::collections::BTreeSet;
use std::io::Cursor;
use std::path::Path;
use crate::iostore::container::writer::{
    CHUNK_TYPE_CONTAINER_HEADER, CHUNK_TYPE_EXPORT_BUNDLE_DATA, make_chunk_id,
};
use crate::iostore::container::writer::toc::{
    ExistingTocReplacement, ParsedToc, RETIRED_CHUNK_TYPE, TocTombstone, plan_toc_append,
};
use super::{
    DuplicateFailurePoint, FreshToc, InPlaceTagDeletion, append_ucas_items, atomic_replace_file,
    read_fresh_toc, restore_original_toc, serialize_aligned_container_header,
};
use super::rename::imported_by_another_package;
use super::validate::validate_delete_result;

pub(in crate::iostore::container::writer) struct ResolvedTagDeletion {
    pub(in crate::iostore::container::writer) package_id: FPackageId,
    pub(in crate::iostore::container::writer) uasset_id: FIoChunkId,
    pub(in crate::iostore::container::writer) ubulk_id: FIoChunkId,
    pub(in crate::iostore::container::writer) uasset_index: u32,
    pub(in crate::iostore::container::writer) ubulk_index: u32,
    pub(in crate::iostore::container::writer) removed_paths: Vec<String>,
    pub(in crate::iostore::container::writer) surviving_entries: Vec<Entry>,
    pub(in crate::iostore::container::writer) header_index: u32,
    pub(in crate::iostore::container::writer) header_id: FIoChunkId,
    header_bytes: Vec<u8>,
    pub(in crate::iostore::container::writer) surviving_package_ids: BTreeSet<FPackageId>,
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

pub(super) fn delete_tag_in_place_impl(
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
