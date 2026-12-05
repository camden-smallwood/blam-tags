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

use std::collections::HashMap;

use super::header::{EIoContainerHeaderVersion, FIoContainerHeader, StoreEntry};
use crate::iostore::package::ue_types::FPackageId;
use crate::iostore::{FIoChunkId, IoStoreArchive, IoStoreError, Result};
pub use crate::iostore::package::cityhash::{cityhash64, container_id_from_name};

mod override_writer;
mod toc;
mod directory_index;
mod in_place;
mod new_package;

pub use in_place::{
    InPlacePackageRename, InPlaceTagDeletion, InPlaceTagDuplicate, InPlaceTagRename,
    PackageReplacement, delete_tag_in_place_with, duplicate_tag_in_place_with,
    overwrite_chunks_in_place, overwrite_package_in_place_with, overwrite_packages_in_place_with,
    overwrite_tag_in_place, overwrite_tag_in_place_with, plan_tag_overwrite,
    plan_tag_overwrite_with, rename_package_in_place_with, rename_tag_in_place_with,
};
pub use new_package::{NewPackage, WrapperOrigin};
pub use override_writer::{OverrideContainerWriter, patch_uasset_serial_size};
use new_package::{add_new_package_to_writer, add_override_to_writer};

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
mod rename_experiment;

#[cfg(test)]
mod tests;
