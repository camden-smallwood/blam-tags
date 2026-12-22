//! In-place edits of an installed container: the request types, the `*_in_place_with`
//! entry points, and the stale check and commit helpers they share.

mod delete;
pub(super) mod duplicate;
pub(super) mod overwrite;
pub(super) mod rename;
pub(super) mod validate;

use crate::io::atomic::{self, Commit};
use crate::iostore::{FIoChunkId, IoStoreArchive, IoStoreError, Result};
use super::CHUNK_TYPE_CONTAINER_HEADER;
use crate::iostore::container::header::FIoContainerHeader;
use std::collections::BTreeSet;
use std::io::{Cursor, Write};
use std::path::Path;
use delete::delete_tag_in_place_impl;
use duplicate::duplicate_tag_in_place_impl;
use rename::rename_package_in_place_impl;
use crate::iostore::container::toc::Toc;
use crate::iostore::Entry;
use super::toc::{
    ExistingTocReplacement, NewTocChunk, RETIRED_CHUNK_TYPE, TocAppendItem, TocAppendPlan, TocTombstone,
    plan_toc_append,
};
pub use overwrite::{
    PackageReplacement, overwrite_chunks_in_place, overwrite_package_in_place_with,
    overwrite_packages_in_place_with, overwrite_tag_in_place, overwrite_tag_in_place_with,
    plan_tag_overwrite, plan_tag_overwrite_with,
};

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
pub(super) fn rename_package_in_place_with_failure_for_test(
    archive: &IoStoreArchive,
    utoc_path: &Path,
    request: &InPlacePackageRename<'_>,
    failure: DuplicateFailurePoint,
) -> Result<()> {
    rename_package_in_place_impl(archive, utoc_path, request, Some(failure))
}

#[cfg(test)]
pub(super) fn overwrite_chunks_in_place_with_failure_for_test(
    utoc_path: &Path,
    updates: &[(crate::iostore::FIoChunkId, Vec<u8>)],
    failure: DuplicateFailurePoint,
) -> Result<()> {
    overwrite::overwrite_chunks(&InPlaceTarget::read(utoc_path)?, updates, Some(failure))
}

#[cfg(test)]
pub(super) fn overwrite_packages_in_place_with_failure_for_test(
    archive: &IoStoreArchive,
    utoc_path: &Path,
    replacements: &[PackageReplacement<'_>],
    failure: DuplicateFailurePoint,
) -> Result<()> {
    overwrite::overwrite_packages_in_place_impl(archive, utoc_path, replacements, Some(failure))
}

/// Where to abort an in-place operation, so the rollback ladder can be tested at
/// every step. Every in-place edit runs the same ladder, [`InPlaceTarget::commit`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DuplicateFailurePoint {
    AfterAppend,
    AfterTocWrite,
    BeforeValidation,
}

#[cfg(test)]
pub(super) fn duplicate_tag_in_place_with_failure_for_test(
    archive: &IoStoreArchive,
    utoc_path: &Path,
    request: &InPlaceTagDuplicate<'_>,
    failure: DuplicateFailurePoint,
) -> Result<()> {
    duplicate_tag_in_place_impl(archive, utoc_path, request, Some(failure))
}

#[cfg(test)]
pub(super) fn delete_tag_in_place_with_failure_for_test(
    archive: &IoStoreArchive,
    utoc_path: &Path,
    request: &InPlaceTagDeletion<'_>,
    failure: DuplicateFailurePoint,
) -> Result<()> {
    delete_tag_in_place_impl(archive, utoc_path, request, Some(failure))
}

/// The target of an in-place edit: the `.utoc` as it is on disk now, proven
/// to be the container `archive` was opened from, byte for byte.
///
/// Every in-place edit is the same transaction: open the target, resolve what
/// to change against it, [`plan`](Self::plan) the TOC, then
/// [`commit`](Self::commit) — append to the `.ucas`, replace the `.utoc`
/// atomically, validate by reopening, and put the original `.utoc` back if
/// any step after the append fails.
pub(super) struct InPlaceTarget<'a> {
    pub(super) utoc_path: &'a Path,
    /// The TOC as it is on disk; [`Toc::bytes`] is what a rollback restores.
    pub(super) toc: Toc,
    /// Every live chunk id, for collision checks against additions.
    pub(super) raw_ids: BTreeSet<[u8; 12]>,
}

/// The prologue every in-place edit through a handle shares: re-read the
/// `.utoc`, refuse a handle that no longer describes it (a game update,
/// another tool, a second editor), and refuse a TOC whose live chunk ids
/// repeat.
///
/// Retired slots are left out of the duplicate check. A tombstone keeps its
/// package id and index, so retiring the same package twice (rename away and
/// back and away again, or delete and re-create and delete) leaves identical
/// tombstones behind; nothing resolves a retired id, so they are not an
/// ambiguity, and counting them locked the container against every later edit.
pub(super) fn open_in_place_target<'a>(archive: &IoStoreArchive, utoc_path: &'a Path) -> Result<InPlaceTarget<'a>> {
    let original_toc_bytes = std::fs::read(utoc_path)?;
    if !archive.matches_utoc_path(utoc_path) || archive.toc_bytes() != original_toc_bytes {
        return Err(IoStoreError::Package(
            "archive handle is stale or targets another container",
        ));
    }
    let target = InPlaceTarget::read_from(utoc_path, original_toc_bytes)?;
    if archive.chunk_count() != target.toc.entry_count() {
        return Err(IoStoreError::Package("archive handle chunk count is stale"));
    }
    for (index, expected_id) in target.toc.chunk_ids().enumerate() {
        if archive.chunk_id(index as u32)? != expected_id {
            return Err(IoStoreError::Package("archive handle chunk ids are stale"));
        }
    }
    Ok(target)
}

impl<'a> InPlaceTarget<'a> {
    /// The target as it is on disk, with no handle to check it against: for
    /// an edit that names its chunks by id and resolves them here.
    pub(super) fn read(utoc_path: &'a Path) -> Result<Self> {
        Self::read_from(utoc_path, std::fs::read(utoc_path)?)
    }

    fn read_from(utoc_path: &'a Path, bytes: Vec<u8>) -> Result<Self> {
        let toc = Toc::parse_editable(bytes)?;
        let mut raw_ids = BTreeSet::new();
        for id in toc.chunk_ids().filter(|id| id.chunk_type() != RETIRED_CHUNK_TYPE) {
            if !raw_ids.insert(id.0) {
                return Err(IoStoreError::Package(
                    "target TOC contains a duplicate chunk id",
                ));
            }
        }
        Ok(Self { utoc_path, toc, raw_ids })
    }

    fn ucas_path(&self) -> std::path::PathBuf {
        self.utoc_path.with_extension("ucas")
    }

    /// Plan the TOC change against the `.ucas` as long as it is now. See
    /// [`plan_toc_append`] for what each argument does.
    pub(super) fn plan(
        &self,
        additions: Vec<NewTocChunk>,
        replacements: Vec<ExistingTocReplacement>,
        tombstones: &[TocTombstone],
        entries: &[Entry],
    ) -> Result<TocAppendPlan> {
        let old_ucas_len = std::fs::metadata(self.ucas_path())?.len();
        plan_toc_append(&self.toc, old_ucas_len, additions, replacements, tombstones, entries)
    }

    /// Append the plan's bytes to the `.ucas`, replace the `.utoc` atomically,
    /// then run `validate` against the result. If anything after the append
    /// fails — the TOC write, an injected `failure`, or validation — the
    /// original `.utoc` is put back, which leaves the appended bytes as
    /// unreachable dead space; a rollback that fails too reports both errors.
    pub(super) fn commit(
        &self,
        plan: &TocAppendPlan,
        failure: Option<DuplicateFailurePoint>,
        validate: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        // A `.utoc` that cannot be replaced is refused before the `.ucas` grows.
        atomic::write_target(self.utoc_path)?;
        append_ucas_items(&self.ucas_path(), &plan.items)?;
        let inject = |point: DuplicateFailurePoint, what: &'static str| {
            if failure == Some(point) { Err(IoStoreError::Package(what)) } else { Ok(()) }
        };
        let installed = (|| {
            inject(DuplicateFailurePoint::AfterAppend, "injected post-append failure")?;
            atomic_replace_file(self.utoc_path, &plan.new_toc)?;
            inject(DuplicateFailurePoint::AfterTocWrite, "injected post-TOC-write failure")?;
            inject(DuplicateFailurePoint::BeforeValidation, "injected validation failure")?;
            validate()
        })();
        match installed {
            Ok(()) => Ok(()),
            Err(error) => restore_original_toc(self.utoc_path, self.toc.bytes(), error),
        }
    }
}

/// A container's package-store header chunk, checked against its TOC.
pub(super) struct ContainerHeaderChunk {
    pub(super) index: u32,
    pub(super) id: FIoChunkId,
    pub(super) header: FIoContainerHeader,
}

/// Find, read and check the container's package-store header: at most one
/// chunk of that type, whose id names this container, whose payload parses and
/// names the same container, at a version this crate can write back. `None`
/// when the container has none, which is refused when `require_one` is set.
pub(super) fn container_header_chunk(
    archive: &IoStoreArchive,
    toc: &Toc,
    require_one: bool,
) -> Result<Option<ContainerHeaderChunk>> {
    let mut indices = toc
        .chunk_ids()
        .enumerate()
        .filter(|(_, id)| id.chunk_type() == CHUNK_TYPE_CONTAINER_HEADER)
        .map(|(index, id)| (index as u32, id));
    let found = indices.next();
    if indices.next().is_some() {
        return Err(IoStoreError::Package("target has multiple ContainerHeader chunks"));
    }
    let Some((index, id)) = found else {
        if require_one {
            // Duplication always leaves exactly one behind, synthesizing it
            // when the overlay had none. Any other shape means something else
            // wrote this container and the store-entry invariant cannot be
            // established.
            return Err(IoStoreError::Package(
                "target does not have exactly one ContainerHeader chunk",
            ));
        }
        return Ok(None);
    };
    if id.package_id() != toc.container_id().to_le_bytes() {
        return Err(IoStoreError::Package(
            "ContainerHeader id does not match container id",
        ));
    }
    let header = FIoContainerHeader::deserialize(&mut Cursor::new(archive.read_chunk(index)?), None)
        .map_err(|e| IoStoreError::package_because("container package-store header did not parse", e))?;
    if header.container_id.0 != toc.container_id() {
        return Err(IoStoreError::Package(
            "ContainerHeader payload id does not match TOC",
        ));
    }
    crate::iostore::compat::check_writable_container_header_version(header.version)
        .map_err(|e| IoStoreError::package_because("unsupported container package-store header", e))?;
    Ok(Some(ContainerHeaderChunk { index, id, header }))
}

pub(super) fn serialize_aligned_container_header(header: &FIoContainerHeader) -> Result<Vec<u8>> {
    let mut cursor = Cursor::new(Vec::new());
    header
        .serialize(&mut cursor)
        .map_err(|e| IoStoreError::package_because("container package-store header did not serialize", e))?;
    let mut bytes = cursor.into_inner();
    let aligned = (bytes.len() + 15) & !15;
    bytes.resize(aligned, 0);
    Ok(bytes)
}

pub(super) fn append_ucas_items(ucas_path: &Path, items: &[TocAppendItem]) -> Result<()> {
    let mut ucas = std::fs::OpenOptions::new().append(true).open(ucas_path)?;
    for item in items {
        ucas.write_all(&item.bytes)?;
    }
    ucas.flush()?;
    ucas.sync_all()?;
    Ok(())
}

pub(super) fn restore_original_toc(utoc_path: &Path, original: &[u8], error: IoStoreError) -> Result<()> {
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
pub(super) fn atomic_replace_file(path: &Path, bytes: &[u8]) -> Result<()> {
    Ok(atomic::replace_file_with_bytes(path, bytes, Commit::Rename)?)
}
