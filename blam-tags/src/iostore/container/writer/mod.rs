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

// Not yet converted to checked reads (ENGINE-23): the writers index the
// sections and maps they validated or built a few lines earlier. Remove this
// allow once each site reads with `get` or carries its own written reason.
#![allow(clippy::indexing_slicing, clippy::expect_used, reason = "the container writers are not yet converted; see the comment above")]

use crate::iostore::FIoChunkId;
pub use crate::iostore::package::cityhash::{cityhash64, container_id_from_name};

mod override_writer;
mod toc;
mod directory_index;
mod in_place;
mod new_package;
mod mod_container;

pub use in_place::{
    InPlacePackageRename, InPlaceTagDeletion, InPlaceTagDuplicate, InPlaceTagRename,
    PackageReplacement, delete_tag_in_place_with, duplicate_tag_in_place_with,
    overwrite_chunks_in_place, overwrite_package_in_place_with, overwrite_packages_in_place_with,
    overwrite_tag_in_place, overwrite_tag_in_place_with, plan_tag_overwrite,
    plan_tag_overwrite_with, rename_package_in_place_with, rename_tag_in_place_with,
};
pub use mod_container::{
    PackageOverride, TagOverride, package_store_entries, write_combined_mod_container,
    write_mod_container, write_mod_container_ex, write_mod_container_full, write_new_tag_container,
    write_package_mod_container, write_tag_override,
};
pub use new_package::{NewPackage, WrapperOrigin};
pub use override_writer::{OverrideContainerWriter, patch_uasset_serial_size};

/// [`EIoChunkType::ExportBundleData`](crate::iostore::EIoChunkType) as its raw
/// byte; the same value as [`crate::iostore::CHUNK_TYPE_EXPORT_BUNDLE`].
pub const CHUNK_TYPE_EXPORT_BUNDLE_DATA: u8 = crate::iostore::CHUNK_TYPE_EXPORT_BUNDLE;
pub use crate::iostore::CHUNK_TYPE_BULK_DATA;
const CHUNK_TYPE_CONTAINER_HEADER: u8 = crate::iostore::EIoChunkType::ContainerHeader as u8;

/// Build a 12-byte `FIoChunkId`: `[package_id u64 LE][index u16 BE][0][type]`.
///
/// The index is big-endian because UE's `CreateIoChunkId` stores it in network
/// order; [`IoStoreArchive::read_bulk_for`](crate::iostore::IoStoreArchive::read_bulk_for) looks a bulk chunk up the same way.
pub fn make_chunk_id(package_id: u64, index: u16, chunk_type: u8) -> FIoChunkId {
    let mut b = [0u8; 12];
    b[0..8].copy_from_slice(&package_id.to_le_bytes());
    b[8..10].copy_from_slice(&index.to_be_bytes());
    b[11] = chunk_type;
    FIoChunkId(b)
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
