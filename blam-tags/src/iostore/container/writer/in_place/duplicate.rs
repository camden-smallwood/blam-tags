//! Duplicating a tag package inside its own container.

use crate::iostore::{CHUNK_TYPE_BULK_DATA, FIoChunkId, IoStoreArchive, IoStoreError, Result};
use crate::iostore::container::header::{FIoContainerHeader, StoreEntry};
use crate::iostore::package::ue_types::{FIoContainerId, FPackageId};
use crate::iostore::zen::FZenPackageHeader;
use std::io::Cursor;
use std::path::Path;
use crate::iostore::container::writer::{
    CHUNK_TYPE_CONTAINER_HEADER, CHUNK_TYPE_EXPORT_BUNDLE_DATA, make_chunk_id,
};
use crate::iostore::container::writer::toc::{ExistingTocReplacement, NewTocChunk, plan_toc_append};
use super::{
    DuplicateFailurePoint, FreshToc, InPlaceTagDuplicate, append_ucas_items, atomic_replace_file,
    read_fresh_toc, restore_original_toc, serialize_aligned_container_header,
};
use super::rename::set_sole_bulk_serial_size;
use super::validate::validate_duplicate_result;

pub(in crate::iostore::container::writer) struct ClonedTagPackage {
    pub(in crate::iostore::container::writer) source_header: FZenPackageHeader,
    package: Vec<u8>,
    pub(in crate::iostore::container::writer) export_payload: Vec<u8>,
    pub(in crate::iostore::container::writer) store: StoreEntry,
    pub(in crate::iostore::container::writer) package_id: FPackageId,
    pub(in crate::iostore::container::writer) uasset_id: FIoChunkId,
    pub(in crate::iostore::container::writer) ubulk_id: FIoChunkId,
    pub(in crate::iostore::container::writer) object_name: String,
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

pub(in crate::iostore::container::writer) fn valid_package_path(path: &str) -> bool {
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

pub(super) fn duplicate_tag_in_place_impl(
    archive: &IoStoreArchive,
    utoc_path: &Path,
    request: &InPlaceTagDuplicate<'_>,
    failure: Option<DuplicateFailurePoint>,
) -> Result<()> {
    let object_name = validate_destination_path_forms(request)?;
    let FreshToc { toc, raw_ids } = read_fresh_toc(archive, utoc_path)?;

    let cloned = clone_tag_package(request, &object_name)?;
    if toc
        .chunk_ids()
        .any(|id| id == cloned.uasset_id || id == cloned.ubulk_id)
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
        .chunk_ids()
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
    let new_header_id = make_chunk_id(toc.container_id(), 0, CHUNK_TYPE_CONTAINER_HEADER);
    let (header_id, header_bytes, header_replacement) = if let Some(&header_index) =
        header_indices.first()
    {
        let header_id = FIoChunkId(toc.chunk_id_slots()[header_index as usize]);
        if header_id.package_id() != toc.container_id().to_le_bytes() {
            return Err(IoStoreError::Package(
                "ContainerHeader id does not match container id",
            ));
        }
        let old_header_bytes = archive.read_chunk(header_index)?;
        let mut header = FIoContainerHeader::deserialize(&mut Cursor::new(old_header_bytes), None)
            .map_err(|e| IoStoreError::package_because("container package-store header did not parse", e))?;
        if header.container_id.0 != toc.container_id() {
            return Err(IoStoreError::Package(
                "ContainerHeader payload id does not match TOC",
            ));
        }
        crate::iostore::compat::check_writable_container_header_version(header.version)
            .map_err(|e| IoStoreError::package_because("unsupported container package-store header", e))?;
        if header.contains_package(cloned.package_id) {
            return Err(IoStoreError::Package(
                "destination package is already in the package store",
            ));
        }
        if let Some(hazard) = header.store_mutation_hazard() {
            return Err(IoStoreError::Package(hazard));
        }
        header
            .insert_package(cloned.package_id, cloned.store.clone())
            .map_err(|e| IoStoreError::package_because("the duplicate cannot be added to the package store", e))?;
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
        if toc.chunk_index_of(&new_header_id).is_some() {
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
            FIoContainerId(toc.container_id()),
        );
        header
            .insert_package(cloned.package_id, cloned.store.clone())
            .map_err(|e| IoStoreError::package_because("the duplicate cannot be added to the package store", e))?;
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
            toc.bytes(),
            IoStoreError::Package("injected post-append failure"),
        );
    }
    if let Err(error) = atomic_replace_file(utoc_path, &plan.new_toc) {
        return restore_original_toc(utoc_path, toc.bytes(), error);
    }
    if failure == Some(DuplicateFailurePoint::AfterTocWrite) {
        return restore_original_toc(
            utoc_path,
            toc.bytes(),
            IoStoreError::Package("injected post-TOC-write failure"),
        );
    }

    if failure == Some(DuplicateFailurePoint::BeforeValidation) {
        return restore_original_toc(
            utoc_path,
            toc.bytes(),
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
        return restore_original_toc(utoc_path, toc.bytes(), error);
    }
    Ok(())
}
