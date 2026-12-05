//! Renaming a package inside its container, with the redirect that keeps old references resolving.

use crate::iostore::{CHUNK_TYPE_BULK_DATA, Entry, FIoChunkId, IoStoreArchive, IoStoreError, Result};
use crate::iostore::container::header::{FIoContainerHeader, StoreEntry};
use crate::iostore::package::ue_types::FPackageId;
use crate::iostore::zen::FZenPackageHeader;
use std::collections::BTreeSet;
use std::io::Cursor;
use std::path::Path;
use crate::iostore::container::writer::{CHUNK_TYPE_CONTAINER_HEADER, CHUNK_TYPE_EXPORT_BUNDLE_DATA};
use crate::iostore::container::writer::new_package::package_tail;
use crate::iostore::container::toc::Toc;
use crate::iostore::container::writer::toc::{
    ExistingTocReplacement, NewTocChunk, RETIRED_CHUNK_TYPE, TocTombstone,
    plan_toc_append,
};
use super::{
    DuplicateFailurePoint, FreshToc, InPlacePackageRename, append_ucas_items, atomic_replace_file,
    read_fresh_toc, restore_original_toc, serialize_aligned_container_header,
};
use super::duplicate::valid_package_path;
use super::validate::validate_rename_result;

/// Move a chunk id to a different package, preserving everything else in it.
///
/// Byte substitution rather than [`make_chunk_id`] on purpose: copying the
/// bytes keeps the chunk's own index and type, and preserves the pad byte that
/// `retire_chunk_id` repurposes.
pub(in crate::iostore::container::writer) fn retarget_chunk_id(old: FIoChunkId, new_package_id: FPackageId) -> FIoChunkId {
    let mut bytes = old.0;
    bytes[..8].copy_from_slice(&new_package_id.0.to_le_bytes());
    FIoChunkId(bytes)
}

/// The leaf of a `/Game/...` package path, and everything before it.
pub(in crate::iostore::container::writer) fn split_package_path(path: &str) -> (&str, &str) {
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
pub(in crate::iostore::container::writer) fn rename_entry_path(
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
pub(in crate::iostore::container::writer) fn content_relative(parent: &str) -> &str {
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
pub(in crate::iostore::container::writer) fn imported_by_another_package(header: &FIoContainerHeader, package_id: FPackageId) -> bool {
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
pub(in crate::iostore::container::writer) fn set_sole_bulk_serial_size(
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

pub(in crate::iostore::container::writer) struct RenamedMember {
    pub(in crate::iostore::container::writer) old_index: u32,
    pub(in crate::iostore::container::writer) new_id: FIoChunkId,
    bytes: Vec<u8>,
    pub(in crate::iostore::container::writer) new_path: Option<String>,
}

pub(in crate::iostore::container::writer) struct ResolvedPackageRename {
    pub(in crate::iostore::container::writer) new_package_id: FPackageId,
    pub(in crate::iostore::container::writer) members: Vec<RenamedMember>,
    pub(in crate::iostore::container::writer) surviving_entries: Vec<Entry>,
    pub(in crate::iostore::container::writer) header_index: u32,
    header_bytes: Vec<u8>,
    pub(in crate::iostore::container::writer) expected_package_ids: BTreeSet<FPackageId>,
}

/// Establish what a rename would move, and prove it is safe, before anything is
/// written.
fn resolve_package_rename(
    archive: &IoStoreArchive,
    toc: &Toc,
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
        .chunk_ids()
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
        .filter(|index| FIoChunkId(toc.chunk_id_slots()[*index as usize]).chunk_type() == CHUNK_TYPE_EXPORT_BUNDLE_DATA)
        .collect();
    if bundles.len() != 1 {
        return Err(IoStoreError::Package(
            "the package to rename does not have exactly one export bundle chunk",
        ));
    }
    let bundle_index = bundles[0];
    for index in &member_indices {
        let kind = FIoChunkId(toc.chunk_id_slots()[*index as usize]).chunk_type();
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
                .filter(|index| FIoChunkId(toc.chunk_id_slots()[*index as usize]).chunk_type() == CHUNK_TYPE_BULK_DATA)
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

    let indexed = toc.has_directory_index();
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
            new_id: retarget_chunk_id(FIoChunkId(toc.chunk_id_slots()[*index as usize]), new_id),
            bytes,
            new_path,
        });
    }

    // Retired slots are skipped, and that is the whole reason renaming a package
    // back to a name it once had works. `retire_chunk_id` rewrites only the type
    // and pad bytes, so a tombstone keeps the package id it was retired from --
    // it just holds no payload and can never be resolved. Treating one as an
    // occupant would make every name single-use for the life of the container.
    if toc.chunk_ids().any(|id| {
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
        .chunk_ids()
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
    if container_header.container_id.0 != toc.container_id() {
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

pub(super) fn rename_package_in_place_impl(
    archive: &IoStoreArchive,
    utoc_path: &Path,
    request: &InPlacePackageRename<'_>,
    failure: Option<DuplicateFailurePoint>,
) -> Result<()> {
    let FreshToc { toc, .. } = read_fresh_toc(archive, utoc_path)?;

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
    if let Err(error) = validate_rename_result(utoc_path, &toc, request, &resolved, &plan) {
        return restore_original_toc(utoc_path, toc.bytes(), error);
    }
    Ok(())
}
