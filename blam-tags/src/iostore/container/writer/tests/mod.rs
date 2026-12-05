use super::*;
use crate::iostore::{IoStoreArchive, IoStoreError};
use crate::iostore::container::header::{EIoContainerHeaderVersion, FIoContainerHeader, StoreEntry};
use crate::iostore::package::ue_types::FPackageId;
use crate::iostore::Entry;
use crate::iostore::zen::FZenPackageHeader;
use std::io::Cursor;
use super::directory_index::{encode_directory_fstring, serialize_directory_index};
use super::in_place::{
    DuplicateFailurePoint, InPlacePackageRename, InPlaceTagDeletion, InPlaceTagDuplicate,
    InPlaceTagRename, delete_tag_in_place_with, delete_tag_in_place_with_failure_for_test,
    duplicate_tag_in_place_with, duplicate_tag_in_place_with_failure_for_test,
    rename_package_in_place_with, rename_package_in_place_with_failure_for_test,
    rename_tag_in_place_with, restore_original_toc,
};
use super::in_place::overwrite::{
    overwrite_chunks_in_place, overwrite_chunks_with_handle, overwrite_package_in_place_with,
};
use super::in_place::rename::{
    content_relative, imported_by_another_package, rename_entry_path, retarget_chunk_id,
    set_sole_bulk_serial_size, split_package_path,
};
use super::in_place::validate::toc_overflow_contains;
use super::mod_container::{
    PackageOverride, TagOverride, installed_store_entry, read_store_header,
    write_combined_mod_container, write_new_tag_container, write_package_mod_container,
    write_tag_override,
};
use super::new_package::{NewPackage, WrapperOrigin, add_new_package_to_writer, package_tail};
use super::override_writer::{OverrideContainerWriter, empty_pak_stub, patch_uasset_serial_size};
use super::toc::{
    ExistingTocReplacement, FLAG_TOC_ENCRYPTED, FLAG_TOC_SIGNED, NewTocChunk, ParsedToc,
    RETIRED_CHUNK_TYPE, TOC_HEADER_SIZE, TOC_MAGIC_BYTES, TOC_META_SIZE, parse_toc, plan_toc_append,
    retire_chunk_id,
};

/// Campaign Evolved's `pakchunk0-WinGDK.utoc`, named by `BLAM_TEST_CE_PAK0`.
fn pak0() -> Option<std::path::PathBuf> {

    std::env::var_os("BLAM_TEST_CE_PAK0").map(std::path::PathBuf::from)

}

/// Take a real tag's `.ubulk` chunk from pak0, write a same-size override
/// container reusing its id, then read it back through the reader and
/// confirm the id and bytes survive. Skipped when the game is absent.
#[test]
fn override_container_roundtrip() {
    use crate::iostore::{IoStoreArchive, is_tag_payload};
    let Some(pak0) = pak0() else {
        eprintln!("skipped: no BLAM_TEST_CE_PAK0");
        return;
    };
    let base = IoStoreArchive::open(&pak0).expect("open base");
    let entry = base
        .ublock_entries()
        .find(|e| e.path.ends_with("default-sound_combiner.ubulk"))
        .expect("find tag");
    let id = base.chunk_id(entry.chunk_index).expect("id");
    let mut bytes = base.read(&entry.path).expect("read");
    assert!(is_tag_payload(&bytes));

    // Simulate a same-size edit: flip a byte in the tag body (not header).
    let flip = bytes.len() - 1;
    bytes[flip] ^= 0xff;

    let dir = std::env::temp_dir();
    let utoc = dir.join("blamtags_override_test-WinGDK_P.utoc");
    let mut w = OverrideContainerWriter::new("../../../");
    w.add_chunk(id, bytes.clone());
    w.write(&utoc).expect("write override");

    // Read the override back and confirm it round-trips.
    let over = IoStoreArchive::open(&utoc).expect("open override");
    assert_eq!(over.chunk_id(0).unwrap(), id, "chunk id preserved");
    let got = over.read_chunk(0).expect("read override chunk");
    assert_eq!(got, bytes, "override bytes round-trip");

    let _ = std::fs::remove_file(&utoc);
    let _ = std::fs::remove_file(utoc.with_extension("ucas"));
}


/// A mounted container's `.ucas` is memory-mapped, and Windows will not let a
/// mapped file be truncated (`ERROR_USER_MAPPED_FILE`, os error 1224) — so a
/// container this process has open cannot be rewritten until the mapping is
/// released. Prove the full cycle: read, release, replace the file, map it
/// again, read what replaced it. Needs no game files.
#[test]
fn a_released_partition_can_be_replaced_and_mapped_again() {
    use crate::iostore::{CHUNK_TYPE_BULK_DATA, FIoChunkId, IoStoreArchive, IoStoreError};

    let mut id_bytes = [0u8; 12];
    id_bytes[..8].copy_from_slice(&0x1234_5678_9abc_def0u64.to_le_bytes());
    id_bytes[11] = CHUNK_TYPE_BULK_DATA;
    let id = FIoChunkId(id_bytes);

    let utoc = std::env::temp_dir().join(format!(
        "blamtags_release_test-{}_P.utoc",
        std::process::id()
    ));
    let write_with = |payload: &[u8]| {
        let mut writer = OverrideContainerWriter::new("../../../");
        writer.add_chunk(id, payload.to_vec());
        writer.write(&utoc).expect("write container");
    };

    let first = vec![0xAAu8; 4096];
    write_with(&first);
    let mut archive = IoStoreArchive::open(&utoc).expect("open container");
    assert_eq!(archive.read_chunk(0).expect("read mapped"), first);
    assert!(archive.is_partition_mapped());

    archive.release_partition();
    assert!(!archive.is_partition_mapped());
    assert!(
        matches!(archive.read_chunk(0), Err(IoStoreError::PartitionReleased)),
        "a read while released is refused, not served stale or crashed"
    );

    // What the release is for: the file is replaced underneath the archive.
    // Same layout, so the resident `.utoc` still describes it.
    let second = vec![0x55u8; 4096];
    write_with(&second);

    archive.remap_partition().expect("map again");
    assert!(archive.is_partition_mapped());
    assert_eq!(
        archive.read_chunk(0).expect("read remapped"),
        second,
        "the archive reads what replaced the file, not what it mapped before"
    );
    // Idempotent: a caller that cannot tell whether it released may say so
    // twice.
    archive.remap_partition().expect("remap is idempotent");

    for extension in ["utoc", "ucas", "pak"] {
        let _ = std::fs::remove_file(utoc.with_extension(extension));
    }
}

/// The clean-room empty pak stub matches the shipped 339-byte layout: right
/// size, `FPakInfo` footer (magic, version 11, IndexOffset 0, IndexSize 106),
/// and — since they hash only the empty sub-index payloads — PathHashIndex /
/// FullDirectoryIndex hashes identical to the game's own stubs. Needs no game
/// files.
#[test]
fn empty_pak_stub_structure() {
    let b = empty_pak_stub();
    assert_eq!(b.len(), 339, "shipped stub size");

    let magic = 0x5A6F_12E1u32.to_le_bytes();
    let mi = b
        .windows(4)
        .rposition(|w| w == magic)
        .expect("footer magic");
    assert_eq!(&b[mi + 4..mi + 8], &11i32.to_le_bytes(), "PakFileVersion");
    let idx_off = i64::from_le_bytes(b[mi + 8..mi + 16].try_into().unwrap());
    let idx_size = i64::from_le_bytes(b[mi + 16..mi + 24].try_into().unwrap());
    assert_eq!((idx_off, idx_size), (0, 106), "primary index offset/size");
    assert_eq!(b[mi - 17], 0, "bEncryptedIndex = 0 (unencrypted)");

    // Seed-independent sub-index hashes (primary index: PHIHash @0x26,
    // FDIHash @0x4e) — ground truth from the game's shipped level stubs.
    let phi_hash: [u8; 20] = [
        0x05, 0xfe, 0x40, 0x57, 0x53, 0x16, 0x6f, 0x12, 0x55, 0x59, 0xe7, 0xc9, 0xac, 0x55,
        0x86, 0x54, 0xf1, 0x07, 0xc7, 0xe9,
    ];
    let fdi_hash: [u8; 20] = [
        0x90, 0x69, 0xca, 0x78, 0xe7, 0x45, 0x0a, 0x28, 0x51, 0x73, 0x43, 0x1b, 0x3e, 0x52,
        0xc5, 0xc2, 0x52, 0x99, 0xe4, 0x73,
    ];
    assert_eq!(
        &b[0x26..0x3a],
        &phi_hash,
        "PathHashIndex hash matches game stub"
    );
    assert_eq!(
        &b[0x4e..0x62],
        &fdi_hash,
        "FullDirectoryIndex hash matches game stub"
    );
}

/// Writing any override drops the discovery `.pak` stub beside the
/// `.utoc`/`.ucas`, and the stub is the valid empty pak. No game files.
#[test]
fn write_emits_pak_stub_sibling() {
    let utoc = std::env::temp_dir().join("blamtags_pakstub-WinGDK_P.utoc");
    let mut w = OverrideContainerWriter::new("../../../");
    w.add_chunk(
        make_chunk_id(0x1234_5678, 0, CHUNK_TYPE_BULK_DATA),
        vec![1, 2, 3, 4],
    );
    w.write(&utoc).expect("write override");

    for ext in ["utoc", "ucas", "pak"] {
        assert!(utoc.with_extension(ext).exists(), "{ext} written");
    }
    let pak = std::fs::read(utoc.with_extension("pak")).expect("read pak");
    assert_eq!(pak, empty_pak_stub(), "sibling is the empty stub");

    for ext in ["utoc", "ucas", "pak"] {
        let _ = std::fs::remove_file(utoc.with_extension(ext));
    }
}

#[test]
fn combined_mod_carries_tag_and_ordinary_package_overrides() {
    use crate::iostore::IoStoreArchive;
    use crate::iostore::package::builder::{read_payloads, write_package};
    use crate::iostore::package::ue_types::EIoStoreTocVersion;
    use crate::iostore::package::zen::FZenPackageHeader;
    use std::io::Cursor;

    const HV: EIoContainerHeaderVersion = EIoContainerHeaderVersion::SoftPackageReferences;
    const CV: EIoStoreTocVersion = EIoStoreTocVersion::ReplaceIoChunkHashWithIoHash;
    let tag_package =
        include_bytes!("../../../../../tests/fixtures/ce/leading-empty.uasset").to_vec();
    let ordinary_package = include_bytes!("../../../../../tests/fixtures/ce/text.uasset").to_vec();
    let parse = |bytes: &[u8]| {
        let header =
            FZenPackageHeader::deserialize(&mut Cursor::new(bytes), None, CV, HV, None)
                .expect("parse fixture package");
        let payloads = read_payloads(&header, bytes).expect("fixture payloads");
        let (rebuilt, store) =
            write_package(&header, &payloads, HV).expect("fixture package rebuild");
        assert_eq!(rebuilt, bytes, "fixture must rebuild exactly");
        (header, store)
    };
    let (tag_header, tag_store) = parse(&tag_package);
    let (ordinary_header, ordinary_store) = parse(&ordinary_package);
    let tag_id = FPackageId::from_name(&tag_header.package_name());
    let ordinary_id = FPackageId::from_name(&ordinary_header.package_name());

    let ipeh = i32::from_le_bytes(tag_package[0x18..0x1c].try_into().unwrap()) as usize;
    let old_tag_len =
        u64::from_le_bytes(tag_package[ipeh - 16..ipeh - 8].try_into().unwrap()) as usize;
    let old_tag = vec![0x31; old_tag_len];
    let mut new_tag = old_tag.clone();
    new_tag[old_tag_len / 2] ^= 0xff;

    let base_utoc = std::env::temp_dir().join(format!(
        "blamtags_combined_base_{}.utoc",
        std::process::id()
    ));
    let out_utoc = std::env::temp_dir().join(format!(
        "blamtags_combined_output_{}_P.utoc",
        std::process::id()
    ));
    let mut base_writer = OverrideContainerWriter::new("../../../");
    base_writer.add_package(
        make_chunk_id(tag_id.0, 0, CHUNK_TYPE_EXPORT_BUNDLE_DATA),
        tag_package,
        tag_id,
        tag_store,
    );
    base_writer.add_chunk(make_chunk_id(tag_id.0, 0, CHUNK_TYPE_BULK_DATA), old_tag);
    base_writer.add_package(
        make_chunk_id(ordinary_id.0, 0, CHUNK_TYPE_EXPORT_BUNDLE_DATA),
        ordinary_package.clone(),
        ordinary_id,
        ordinary_store.clone(),
    );
    base_writer.write(&base_utoc).expect("write synthetic base");

    let mut base = IoStoreArchive::open(&base_utoc).expect("open synthetic base");
    assert!(base.recover_entries(&[], Some("Meteorite/Content/")) >= 3);
    let tag_ubulk = base
        .entries()
        .iter()
        .find(|entry| {
            entry.path.ends_with(".ubulk")
                && base
                    .chunk_id(entry.chunk_index)
                    .is_ok_and(|id| id.package_id() == tag_id.0.to_le_bytes())
        })
        .expect("tag bulk path")
        .path
        .clone();
    let ordinary_uasset = base
        .entries()
        .iter()
        .find(|entry| {
            entry.path.ends_with(".uasset")
                && base
                    .chunk_id(entry.chunk_index)
                    .is_ok_and(|id| id.package_id() == ordinary_id.0.to_le_bytes())
        })
        .expect("ordinary package path")
        .path
        .clone();

    write_combined_mod_container(
        &[TagOverride {
            archive: &base,
            ubulk_path: &tag_ubulk,
            tag_bytes: &new_tag,
            uasset_bytes: None,
        }],
        &[PackageOverride {
            archive: &base,
            uasset_path: &ordinary_uasset,
            bytes: ordinary_package.clone(),
            store: ordinary_store,
        }],
        &[],
        &out_utoc,
    )
    .expect("write combined mod");

    let output = IoStoreArchive::open(&out_utoc).expect("open combined mod");
    let tag_chunk = (0..output.chunk_count())
        .find(|&index| {
            output.chunk_id(index).is_ok_and(|id| {
                id.package_id() == tag_id.0.to_le_bytes()
                    && id.chunk_type() == CHUNK_TYPE_BULK_DATA
            })
        })
        .expect("combined tag chunk");
    let package_chunk = (0..output.chunk_count())
        .find(|&index| {
            output.chunk_id(index).is_ok_and(|id| {
                id.package_id() == ordinary_id.0.to_le_bytes()
                    && id.chunk_type() == CHUNK_TYPE_EXPORT_BUNDLE_DATA
            })
        })
        .expect("combined package chunk");
    assert_eq!(output.read_chunk(tag_chunk).unwrap(), new_tag);
    assert_eq!(output.read_chunk(package_chunk).unwrap(), ordinary_package);

    for path in [&base_utoc, &out_utoc] {
        for extension in ["utoc", "ucas", "pak"] {
            let _ = std::fs::remove_file(path.with_extension(extension));
        }
    }
}

#[test]
fn package_overwrite_updates_chunk_and_store_entry() {
    use crate::iostore::IoStoreArchive;
    use crate::iostore::package::builder::{read_payloads, write_package};
    use crate::iostore::package::ue_types::EIoStoreTocVersion;
    use crate::iostore::package::zen::FZenPackageHeader;
    use std::io::Cursor;

    const HV: EIoContainerHeaderVersion = EIoContainerHeaderVersion::SoftPackageReferences;
    const CV: EIoStoreTocVersion = EIoStoreTocVersion::ReplaceIoChunkHashWithIoHash;
    let original = include_bytes!("../../../../../tests/fixtures/ce/text.uasset").to_vec();
    let header =
        FZenPackageHeader::deserialize(&mut Cursor::new(&original), None, CV, HV, None)
            .expect("parse fixture package");
    let payloads = read_payloads(&header, &original).expect("read fixture payloads");
    let (_, original_store) =
        write_package(&header, &payloads, HV).expect("rebuild original package");
    let package_id = FPackageId::from_name(&header.package_name());
    let utoc = std::env::temp_dir().join(format!(
        "blamtags_package_inplace_{}.utoc",
        std::process::id()
    ));
    let mut writer = OverrideContainerWriter::new("../../../");
    writer.add_package(
        make_chunk_id(package_id.0, 0, CHUNK_TYPE_EXPORT_BUNDLE_DATA),
        original,
        package_id,
        original_store,
    );
    writer
        .write(&utoc)
        .expect("write package fixture container");

    let mut archive = IoStoreArchive::open(&utoc).expect("open package fixture container");
    archive.recover_entries(&[], Some("Meteorite/Content/"));
    let package_path = archive
        .entries()
        .iter()
        .find(|entry| entry.path.ends_with(".uasset"))
        .expect("recovered package path")
        .path
        .clone();
    let mut edited_payloads = payloads;
    edited_payloads
        .last_mut()
        .expect("package export")
        .push(0x5a);
    let (edited, edited_store) =
        write_package(&header, &edited_payloads, HV).expect("write edited package");
    overwrite_package_in_place_with(&archive, &utoc, &package_path, &edited, &edited_store)
        .expect("overwrite package");
    drop(archive);

    let reopened = IoStoreArchive::open(&utoc).expect("reopen overwritten container");
    let package_chunk = (0..reopened.chunk_count())
        .find(|&index| {
            reopened.chunk_id(index).is_ok_and(|id| {
                id.package_id() == package_id.0.to_le_bytes()
                    && id.chunk_type() == CHUNK_TYPE_EXPORT_BUNDLE_DATA
            })
        })
        .expect("package chunk");
    assert_eq!(reopened.read_chunk(package_chunk).unwrap(), edited);
    let container_header_chunk = (0..reopened.chunk_count())
        .find(|&index| {
            reopened
                .chunk_id(index)
                .is_ok_and(|id| id.chunk_type() == CHUNK_TYPE_CONTAINER_HEADER)
        })
        .expect("container header chunk");
    let container_header = FIoContainerHeader::deserialize(
        &mut Cursor::new(reopened.read_chunk(container_header_chunk).unwrap()),
        None,
    )
    .expect("parse updated container header");
    // The entry must be the edited one, not merely present: it was present
    // before the write too. Shader map hashes are carried from the base.
    let saved = container_header.get_store_entry(package_id).expect("store entry");
    assert_eq!(
        saved,
        installed_store_entry(&edited_store, Some(saved.clone()))
            .as_stored(container_header.version)
    );

    for extension in ["utoc", "ucas", "pak"] {
        let _ = std::fs::remove_file(utoc.with_extension(extension));
    }
}

/// A rebuilt package's store entry keeps the shader map hashes its base
/// container held, in place and in a mod container alike. The rebuild
/// parses the package without its store entry, so it carries none, and
/// installing it as built dropped every hash a material package had.
#[test]
fn a_saved_package_keeps_its_shader_map_hashes() {
    use crate::iostore::IoStoreArchive;
    use crate::iostore::package::builder::{read_payloads, write_package};
    use crate::iostore::package::ue_types::{EIoStoreTocVersion, FSHAHash};
    use crate::iostore::package::zen::FZenPackageHeader;
    use std::io::Cursor;

    const HV: EIoContainerHeaderVersion = EIoContainerHeaderVersion::SoftPackageReferences;
    const CV: EIoStoreTocVersion = EIoStoreTocVersion::ReplaceIoChunkHashWithIoHash;
    let original = include_bytes!("../../../../../tests/fixtures/ce/text.uasset").to_vec();
    let header =
        FZenPackageHeader::deserialize(&mut Cursor::new(&original), None, CV, HV, None)
            .expect("parse fixture package");
    let payloads = read_payloads(&header, &original).expect("read fixture payloads");
    let (_, mut base_store) = write_package(&header, &payloads, HV).expect("rebuild");
    base_store.shader_map_hashes = vec![FSHAHash::default(); 3];
    let package_id = FPackageId::from_name(&header.package_name());
    let dir = std::env::temp_dir();
    let base_utoc = dir.join(format!("blamtags_shadermaps_base_{}.utoc", std::process::id()));
    let mod_utoc = dir.join(format!("blamtags_shadermaps_mod_{}.utoc", std::process::id()));
    let mut writer = OverrideContainerWriter::new("../../../");
    writer.add_package(
        make_chunk_id(package_id.0, 0, CHUNK_TYPE_EXPORT_BUNDLE_DATA),
        original,
        package_id,
        base_store,
    );
    writer.write(&base_utoc).expect("write base container");

    let mut archive = IoStoreArchive::open(&base_utoc).expect("open base container");
    archive.recover_entries(&[], Some("Meteorite/Content/"));
    let package_path = archive
        .entries()
        .iter()
        .find(|entry| entry.path.ends_with(".uasset"))
        .expect("recovered package path")
        .path
        .clone();
    let mut edited_payloads = payloads;
    edited_payloads.last_mut().expect("package export").push(0x5a);
    let (edited, edited_store) = write_package(&header, &edited_payloads, HV).expect("edit");
    assert!(edited_store.shader_map_hashes.is_empty(), "the premise: a rebuild carries none");

    let hashes_in = |utoc: &std::path::Path| {
        let archive = IoStoreArchive::open(utoc).expect("reopen");
        let (_, header) = read_store_header(&archive).expect("store header");
        header.get_store_entry(package_id).expect("entry").shader_map_hashes.len()
    };
    write_package_mod_container(
        &[PackageOverride {
            archive: &archive,
            uasset_path: &package_path,
            bytes: edited.clone(),
            store: edited_store.clone(),
        }],
        &mod_utoc,
    )
    .expect("write mod container");
    assert_eq!(hashes_in(&mod_utoc), 3, "the mod container's entry lost its shader maps");

    overwrite_package_in_place_with(&archive, &base_utoc, &package_path, &edited, &edited_store)
        .expect("overwrite in place");
    drop(archive);
    assert_eq!(hashes_in(&base_utoc), 3, "the in-place entry lost its shader maps");

    for utoc in [base_utoc, mod_utoc] {
        for extension in ["utoc", "ucas", "pak"] {
            let _ = std::fs::remove_file(utoc.with_extension(extension));
        }
    }
}

/// Patch `.uasset` SerialSize to a new length, confirm it changed, patch
/// back, and confirm byte-identity — on 4 real tags. Also confirm a wrong
/// `old_len` is rejected (no accidental corruption).
#[test]
fn serial_size_patch_roundtrip() {
    use crate::iostore::IoStoreArchive;
    let Some(pak0) = pak0() else {
        eprintln!("skipped: no BLAM_TEST_CE_PAK0");
        return;
    };
    let base = IoStoreArchive::open(&pak0).expect("open base");
    for tag in [
        "default-sound_combiner",
        "default-biped",
        "default-weapon",
        "default-effect",
    ] {
        let ua_path = base
            .entries()
            .iter()
            .find(|e| e.path.ends_with(&format!("{tag}.uasset")))
            .expect("uasset")
            .path
            .clone();
        let ub_path = base
            .entries()
            .iter()
            .find(|e| e.path.ends_with(&format!("{tag}.ubulk")))
            .expect("ubulk")
            .path
            .clone();
        let orig = base.read(&ua_path).expect("read uasset");
        let ub_len = base.read(&ub_path).expect("read ubulk").len() as u64;

        let mut ua = orig.clone();
        let new_len = ub_len + 137;
        patch_uasset_serial_size(&mut ua, ub_len, new_len)
            .unwrap_or_else(|e| panic!("{tag}: patch failed: {e}"));
        assert_ne!(ua, orig, "{tag}: patch should change bytes");

        // Patch back → must restore exactly.
        patch_uasset_serial_size(&mut ua, new_len, ub_len).expect("patch back");
        assert_eq!(ua, orig, "{tag}: patch back should restore original");

        // A wrong old_len must be refused.
        assert!(
            patch_uasset_serial_size(&mut ua, 999_999, 1).is_err(),
            "{tag}: wrong old_len should be rejected"
        );
    }
}

/// Full size-CHANGING override: make a real edit that grows the tag
/// (`add_element`), write the new `.ubulk` + the `SerialSize`-patched
/// `.uasset` into one override container, read both chunks back, and confirm
/// the new tag re-parses and the `.uasset` reports the new length.
#[test]
fn size_changing_override_roundtrip() {
    use crate::file::TagFile;
    use crate::iostore::{IoStoreArchive, is_tag_payload};
    let Some(pak0) = pak0() else {
        eprintln!("skipped: no BLAM_TEST_CE_PAK0");
        return;
    };
    let base = IoStoreArchive::open(&pak0).expect("open base");

    for tag_name in [
        "default-biped",
        "default-weapon",
        "default-vehicle",
        "default-effect",
    ] {
        let Some(ua_path) = base
            .entries()
            .iter()
            .find(|e| e.path.ends_with(&format!("{tag_name}.uasset")))
            .map(|e| e.path.clone())
        else {
            continue;
        };
        let Some(ub_path) = base
            .entries()
            .iter()
            .find(|e| e.path.ends_with(&format!("{tag_name}.ubulk")))
            .map(|e| e.path.clone())
        else {
            continue;
        };
        let ua_id = base.chunk_id_for(&ua_path).unwrap();
        let ub_id = base.chunk_id_for(&ub_path).unwrap();

        let old_ubulk = base.read(&ub_path).unwrap();
        let mut tag = TagFile::read_from_bytes(&old_ubulk).unwrap();

        // Find a root-level block and grow it by one element.
        let Some(block_name) = tag
            .root()
            .fields()
            .find_map(|f| f.as_block().map(|_| f.name().to_string()))
        else {
            continue;
        };
        {
            let mut root = tag.root_mut();
            let mut field = root.field_mut(&block_name).unwrap();
            let mut block = field.as_block_mut().unwrap();
            block.add_element();
        }
        let new_ubulk = tag.write_to_bytes().unwrap();
        assert_ne!(
            new_ubulk.len(),
            old_ubulk.len(),
            "{tag_name}: edit should change size"
        );
        assert!(is_tag_payload(&new_ubulk));

        // Patch the .uasset to the new length.
        let mut ua = base.read(&ua_path).unwrap();
        patch_uasset_serial_size(&mut ua, old_ubulk.len() as u64, new_ubulk.len() as u64)
            .unwrap_or_else(|e| panic!("{tag_name}: patch failed: {e}"));

        // Write override with BOTH chunks.
        let utoc = std::env::temp_dir().join("blamtags_sizechange-WinGDK_P.utoc");
        let mut w = OverrideContainerWriter::new("../../../");
        w.add_chunk(ua_id, ua.clone());
        w.add_chunk(ub_id, new_ubulk.clone());
        w.write(&utoc).unwrap();

        // Read both back.
        let over = IoStoreArchive::open(&utoc).unwrap();
        assert_eq!(over.chunk_id(0).unwrap(), ua_id);
        assert_eq!(over.chunk_id(1).unwrap(), ub_id);
        let got_ua = over.read_chunk(0).unwrap();
        let got_ub = over.read_chunk(1).unwrap();
        assert_eq!(got_ua, ua, "{tag_name}: patched uasset round-trips");
        assert_eq!(got_ub, new_ubulk, "{tag_name}: new ubulk round-trips");

        // The patched .uasset reports the new length, and the new tag parses.
        let ipeh = i32::from_le_bytes(got_ua[0x18..0x1c].try_into().unwrap()) as usize;
        let ss = u64::from_le_bytes(got_ua[ipeh - 16..ipeh - 8].try_into().unwrap());
        assert_eq!(
            ss,
            new_ubulk.len() as u64,
            "{tag_name}: SerialSize == new length"
        );
        TagFile::read_from_bytes(&got_ub).expect("new tag re-parses");

        eprintln!(
            "{tag_name}: {} -> {} bytes ({:+}), override OK",
            old_ubulk.len(),
            new_ubulk.len(),
            new_ubulk.len() as i64 - old_ubulk.len() as i64
        );
        let _ = std::fs::remove_file(&utoc);
        let _ = std::fs::remove_file(utoc.with_extension("ucas"));
        return; // one success is enough
    }
    panic!("no tag with a root block found to test");
}

/// In-place chunk overwrite: append + repoint, other chunks untouched.
#[test]
fn overwrite_chunk_in_place_roundtrips() {
    use crate::iostore::IoStoreArchive;
    let utoc = std::env::temp_dir().join("blamtags_inplace_test.utoc");
    let id0 = make_chunk_id(0x1111, 0, CHUNK_TYPE_EXPORT_BUNDLE_DATA);
    let id1 = make_chunk_id(0x1111, 0, CHUNK_TYPE_BULK_DATA);
    let mut w = OverrideContainerWriter::new("../../../");
    w.add_chunk(id0, vec![0xAA; 100]);
    w.add_chunk(id1, vec![0xBB; 200]);
    w.write(&utoc).unwrap();

    // Overwrite chunk 1 with different-size bytes.
    let new_bytes = vec![0xCC; 500];
    overwrite_chunks_in_place(&utoc, &[(1, new_bytes.clone())]).unwrap();

    let a = IoStoreArchive::open(&utoc).unwrap();
    assert_eq!(a.chunk_count(), 2);
    assert_eq!(a.chunk_id(0).unwrap(), id0);
    assert_eq!(a.chunk_id(1).unwrap(), id1);
    assert_eq!(
        a.read_chunk(0).unwrap(),
        vec![0xAA; 100],
        "chunk 0 untouched"
    );
    assert_eq!(a.read_chunk(1).unwrap(), new_bytes, "chunk 1 overwritten");

    let _ = std::fs::remove_file(&utoc);
    let _ = std::fs::remove_file(utoc.with_extension("ucas"));
}

#[test]
fn a_donor_whose_header_claims_more_than_its_bytes_is_refused_not_sliced() {
    use crate::iostore::compat::{CE_CONTAINER_HEADER_VERSION, CE_TOC_VERSION};
    let source = include_bytes!("../../../../../tests/fixtures/ce/leading-empty.uasset");
    let header = FZenPackageHeader::deserialize(&mut Cursor::new(&source[..]), None, CE_TOC_VERSION, CE_CONTAINER_HEADER_VERSION, None)
        .expect("parse fixture");
    let header_size = header.summary.header_size as usize;
    assert_eq!(package_tail(&header, source, "short").unwrap(), &source[header_size..]);
    assert!(matches!(package_tail(&header, &source[..header_size - 1], "short"), Err(IoStoreError::Package("short"))));
}

/// A container written over an existing one replaces all three files and
/// leaves no staging file behind.
#[test]
fn rewriting_a_container_replaces_the_triplet_through_staging_files() {
    use crate::iostore::IoStoreArchive;
    let utoc = two_chunk_container("restage");
    let mut writer = OverrideContainerWriter::new("../../../");
    writer.add_chunk(make_chunk_id(0x3333, 0, CHUNK_TYPE_BULK_DATA), vec![0x77; 300]);
    writer.write(&utoc).expect("rewrite over the existing container");
    let reopened = IoStoreArchive::open(&utoc).unwrap();
    assert_eq!(reopened.chunk_count(), 1);
    assert_eq!(reopened.read_chunk(0).unwrap(), vec![0x77; 300]);
    drop(reopened);
    let stem = utoc.file_stem().unwrap().to_string_lossy().into_owned();
    let leftovers = std::fs::read_dir(utoc.parent().unwrap())
        .unwrap()
        .filter_map(|entry| entry.ok())
        .filter(|entry| {
            let name = entry.file_name().to_string_lossy().into_owned();
            name.starts_with(&format!(".{stem}.")) && name.contains(".blam-save-")
        })
        .count();
    assert_eq!(leftovers, 0, "no staging file survives a successful write");
    for extension in ["utoc", "ucas", "pak"] {
        let _ = std::fs::remove_file(utoc.with_extension(extension));
    }
}

/// An overwrite resolved against a handle on an older copy of the TOC is
/// refused before anything is appended: the index it carries may name a
/// different chunk in the file as it is now.
#[test]
fn an_overwrite_through_a_stale_handle_is_refused_and_writes_nothing() {
    use crate::iostore::IoStoreArchive;
    let utoc = two_chunk_container("stale-handle");
    let archive = IoStoreArchive::open(&utoc).unwrap();
    // Something else rewrites the container after the handle was opened.
    overwrite_chunks_in_place(&utoc, &[(0, vec![0xDD; 10])]).unwrap();
    let toc_now = std::fs::read(&utoc).unwrap();
    let ucas_now = std::fs::metadata(utoc.with_extension("ucas")).unwrap().len();

    let refused = overwrite_chunks_with_handle(&archive, &utoc, &[(1, vec![0xCC; 8])]);
    assert!(matches!(refused, Err(IoStoreError::Package(message)) if message.contains("stale")));
    assert_eq!(std::fs::read(&utoc).unwrap(), toc_now);
    assert_eq!(std::fs::metadata(utoc.with_extension("ucas")).unwrap().len(), ucas_now);

    let fresh = IoStoreArchive::open(&utoc).unwrap();
    overwrite_chunks_with_handle(&fresh, &utoc, &[(1, vec![0xCC; 8])]).expect("a fresh handle writes");
    drop((archive, fresh));
    for extension in ["utoc", "ucas", "pak"] {
        let _ = std::fs::remove_file(utoc.with_extension(extension));
    }
}

/// Write a two-chunk override container and hand back its `.utoc` path. Each
/// caller gets its own file name so a test can corrupt one without touching
/// another's.
fn two_chunk_container(label: &str) -> std::path::PathBuf {
    let utoc = std::env::temp_dir().join(format!(
        "blamtags_inplace_{label}-{}.utoc",
        std::process::id()
    ));
    let id0 = make_chunk_id(0x2222, 0, CHUNK_TYPE_EXPORT_BUNDLE_DATA);
    let id1 = make_chunk_id(0x2222, 0, CHUNK_TYPE_BULK_DATA);
    let mut w = OverrideContainerWriter::new("../../../");
    w.add_chunk(id0, vec![0xAA; 100]);
    w.add_chunk(id1, vec![0xBB; 200]);
    w.write(&utoc).unwrap();
    utoc
}

/// Lay one field of a written TOC's header wrong and say what the edit makes
/// of it.
fn corrupt_toc_header(utoc: &std::path::Path, offset: usize, value: u32) {
    let mut bytes = std::fs::read(utoc).unwrap();
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    std::fs::write(utoc, &bytes).unwrap();
}

/// Every count and size a TOC header carries is untrusted, and an in-place
/// edit now refuses a container whose sections do not fit inside it, whatever
/// the field is called. A header lying like this was refused before as well —
/// by one guard on the meta section, reporting truncation — so what this pins
/// is that the check is one function covering all of them, on every path that
/// rewrites a container, rather than a lucky field ordering.
///
/// The compression-method *name length* is deliberately absent: it is the
/// element size of a section whose element count is zero on every container
/// this module writes, and `count * length` is what bounds the section, so a
/// lone length there is inert. Put a method count beside it and the length
/// does matter — which is what the signed case below covers, and why the walk
/// this replaces could not be trusted to slice it.
#[test]
fn an_in_place_overwrite_refuses_a_toc_whose_sections_do_not_fit_inside_it() {
    for (what, offset, value) in [
        ("the chunk count", 24usize, u32::MAX),
        ("the compressed-block count", 28, u32::MAX),
        ("the compressed-block entry size", 32, 8),
        ("the directory index size", 48, 1 << 28),
        ("the partition count", 52, 2),
        ("the perfect-hash seed count", 84, 1 << 24),
        ("the overflow-list count", 96, 1 << 24),
    ] {
        let utoc = two_chunk_container("lie");
        corrupt_toc_header(&utoc, offset, value);

        let outcome = overwrite_chunks_in_place(&utoc, &[(1, vec![0xCC; 8])]);

        assert!(outcome.is_err(), "{what} at {offset} = {value} was accepted");
        let _ = std::fs::remove_file(&utoc);
        let _ = std::fs::remove_file(utoc.with_extension("ucas"));
    }
}

/// The append loop advances by the compression block size. With a zero there
/// it never reached the end of the payload: the old code pushed empty block
/// entries into the TOC and appended nothing to the `.ucas` for as long as
/// the process lived. A block size of zero is not a container, so it is
/// refused where every other header field is.
#[test]
fn an_in_place_overwrite_refuses_a_zero_compression_block_size() {
    let utoc = two_chunk_container("zero-block");
    corrupt_toc_header(&utoc, 44, 0);

    assert!(overwrite_chunks_in_place(&utoc, &[(1, vec![0xCC; 8])]).is_err());

    let _ = std::fs::remove_file(&utoc);
    let _ = std::fs::remove_file(utoc.with_extension("ucas"));
}

/// A signed TOC keeps its hash table and two signatures between the method
/// names and the directory index, so splicing blocks in and bumping the counts
/// cannot leave them true — the runtime then rejects the container it used to
/// open. Refusing is what the other in-place edits already do, and here it is
/// also the only thing between a lying length field and a broken process: the
/// walk this replaces read the signed sections before any bounds check, so an
/// inflated compression-method length indexed past the end of the buffer
/// (measured: `range start index 4294967507 out of range for slice of length
/// 4240`), and a hash-table size of 0xFFFFFFFF was read as a signed integer,
/// wrapped, and put the walk back *inside* the file — past the one guard and
/// into a container that would no longer open.
#[test]
fn an_in_place_overwrite_refuses_a_signed_or_encrypted_container() {
    for (what, flag, lengthen_methods) in [
        ("signed", FLAG_TOC_SIGNED, false),
        (
            "signed with an inflated method length",
            FLAG_TOC_SIGNED,
            true,
        ),
        ("encrypted", FLAG_TOC_ENCRYPTED, false),
    ] {
        let utoc = two_chunk_container("signed");
        let mut bytes = std::fs::read(&utoc).unwrap();
        let flags = u32::from_le_bytes(bytes[80..84].try_into().unwrap());
        bytes[80..84].copy_from_slice(&(flags | flag).to_le_bytes());
        if lengthen_methods {
            bytes[40..44].copy_from_slice(&u32::MAX.to_le_bytes());
        }
        std::fs::write(&utoc, &bytes).unwrap();

        let outcome = overwrite_chunks_in_place(&utoc, &[(1, vec![0xCC; 8])]);

        assert!(outcome.is_err(), "a {what} container was overwritten in place");
        let _ = std::fs::remove_file(&utoc);
        let _ = std::fs::remove_file(utoc.with_extension("ucas"));
    }
}

/// A TOC carrying a perfect-hash table and an overflow list — the shape a
/// game container has and an override container never does. Built directly,
/// because nothing in this module writes one.
fn synthetic_toc_with_seeds() -> ParsedToc {
    let mut original = vec![0u8; TOC_HEADER_SIZE];
    original[..16].copy_from_slice(TOC_MAGIC_BYTES);
    original[16] = 8;
    for (offset, value) in [
        (20usize, TOC_HEADER_SIZE as u32),
        (24, 2),
        (28, 2),
        (32, 12),
        (44, 65536),
        (52, 1),
        (84, 1),
        (96, 1),
    ] {
        original[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    ParsedToc {
        original,
        entry_count: 2,
        block_count: 2,
        block_size: 65536,
        directory_index_size: 0,
        container_id: 0x2222,
        partition_size: u64::MAX,
        chunk_ids: vec![
            make_chunk_id(0x2222, 0, CHUNK_TYPE_EXPORT_BUNDLE_DATA),
            make_chunk_id(0x2222, 0, CHUNK_TYPE_BULK_DATA),
        ],
        offset_lengths: vec![[0u8; 10], [0u8; 10]],
        perfect_hash_seeds: vec![9, 8, 7, 6],
        chunks_without_perfect_hash: 1i32.to_le_bytes().to_vec(),
        blocks: vec![[1u8; 12], [2u8; 12]],
        compression_methods: Vec::new(),
        directory_index: Vec::new(),
        metas: vec![[0u8; TOC_META_SIZE], [0u8; TOC_META_SIZE]],
        trailing: Vec::new(),
    }
}

/// A plan that only rewrites existing slots keeps `entry_count` and every
/// slot's position, so the seeds still resolve and must survive. Dropping
/// them there would cost a game container its fast index on every tag save;
/// a plan that adds or retires a slot genuinely does break the table, and
/// still has to drop it.
#[test]
fn only_a_plan_that_moves_a_slot_gives_up_the_perfect_hash() {
    let toc = synthetic_toc_with_seeds();

    let replaced = plan_toc_append(
        &toc,
        0,
        Vec::new(),
        vec![ExistingTocReplacement { chunk_index: 1, bytes: vec![0xCC; 40] }],
        &[],
        &[],
    )
    .unwrap();
    assert!(!replaced.dropped_perfect_hash, "a replacement moved nothing");
    assert!(
        replaced.new_toc.windows(4).any(|window| window == [9, 8, 7, 6]),
        "the seeds are gone from the rebuilt TOC"
    );
    assert_eq!(
        u32::from_le_bytes(replaced.new_toc[84..88].try_into().unwrap()),
        1,
        "the header no longer counts the seeds it still carries"
    );

    let appended = plan_toc_append(
        &toc,
        0,
        vec![NewTocChunk {
            id: make_chunk_id(0x2222, 1, CHUNK_TYPE_BULK_DATA),
            bytes: vec![0xDD; 40],
            path: None,
        }],
        Vec::new(),
        &[],
        &[],
    )
    .unwrap();
    assert!(appended.dropped_perfect_hash, "a new slot moves the modulo base");
    assert_eq!(
        u32::from_le_bytes(appended.new_toc[84..88].try_into().unwrap()),
        0,
        "the header still advertises a table the plan threw away"
    );
}

/// Native create/rename: mutate a template `.uasset`'s identity, write a
/// container with a ContainerHeader + package store entry + redirect, and
/// confirm it opens with the expected new chunk ids and a valid tag.
#[test]
fn native_create_tag_container() {
    use crate::file::TagFile;
    use crate::iostore::IoStoreArchive;
    let Some(pak0) = pak0() else {
        eprintln!("skipped: no BLAM_TEST_CE_PAK0");
        return;
    };
    let base = IoStoreArchive::open(&pak0).expect("open base");
    let ua = base
        .entries()
        .iter()
        .find(|e| e.path.ends_with("default-biped.uasset"))
        .expect("uasset")
        .path
        .clone();
    let ub = base
        .entries()
        .iter()
        .find(|e| e.path.ends_with("default-biped.ubulk"))
        .expect("ubulk")
        .path
        .clone();
    let template = base.read(&ua).unwrap();
    let tag_bytes = base.read(&ub).unwrap();

    let new_pkg = "/Game/Tags/Default/mynewbiped-biped";
    let utoc = std::env::temp_dir().join("blamtags_native_create-WinGDK_P.utoc");
    write_new_tag_container(
        &template,
        &tag_bytes,
        new_pkg,
        Some("/Game/Tags/Default/default-biped"),
        WrapperOrigin::Template,
        &utoc,
    )
    .expect("write new tag container");

    let c = IoStoreArchive::open(&utoc).expect("open generated");
    assert_eq!(c.chunk_count(), 3, "uasset + ubulk + ContainerHeader");
    let new_pid = container_id_from_name(new_pkg);
    assert_eq!(
        c.chunk_id(0).unwrap(),
        make_chunk_id(new_pid, 0, CHUNK_TYPE_EXPORT_BUNDLE_DATA)
    );
    assert_eq!(
        c.chunk_id(1).unwrap(),
        make_chunk_id(new_pid, 0, CHUNK_TYPE_BULK_DATA)
    );
    assert_eq!(
        c.chunk_id(2).unwrap().chunk_type(),
        CHUNK_TYPE_CONTAINER_HEADER
    );
    // The generated .ubulk still parses as a Reach tag.
    TagFile::read_from_bytes(&c.read_chunk(1).unwrap()).expect("ubulk is a tag");

    let _ = std::fs::remove_file(&utoc);
    let _ = std::fs::remove_file(utoc.with_extension("ucas"));
}

/// The one-call `write_tag_override` helper: a size-changing edit produces a
/// 2-chunk override (patched uasset + new ubulk); read the ubulk back.
#[test]
fn write_tag_override_helper_works() {
    use crate::file::TagFile;
    use crate::iostore::IoStoreArchive;
    let Some(pak0) = pak0() else {
        eprintln!("skipped: no BLAM_TEST_CE_PAK0");
        return;
    };
    let base = IoStoreArchive::open(&pak0).expect("open base");
    let ub_path = base
        .entries()
        .iter()
        .find(|e| e.path.ends_with("default-biped.ubulk"))
        .expect("biped")
        .path
        .clone();

    let mut tag = TagFile::read_from_bytes(&base.read(&ub_path).unwrap()).unwrap();
    let block_name = tag
        .root()
        .fields()
        .find_map(|f| f.as_block().map(|_| f.name().to_string()))
        .expect("a block");
    {
        let mut root = tag.root_mut();
        let mut field = root.field_mut(&block_name).unwrap();
        field.as_block_mut().unwrap().add_element();
    }
    let new = tag.write_to_bytes().unwrap();

    let utoc = std::env::temp_dir().join("blamtags_helper-WinGDK_P.utoc");
    write_tag_override(&base, &ub_path, &new, &utoc).expect("write override");

    let over = IoStoreArchive::open(&utoc).unwrap();
    assert_eq!(over.chunk_count(), 2, "uasset + ubulk overridden");
    // Helper adds uasset first, then ubulk.
    assert_eq!(
        over.chunk_id(1).unwrap(),
        base.chunk_id_for(&ub_path).unwrap()
    );
    assert_eq!(over.read_chunk(1).unwrap(), new);

    let _ = std::fs::remove_file(&utoc);
    let _ = std::fs::remove_file(utoc.with_extension("ucas"));
}

fn empty_directory_index_for_test() -> Vec<u8> {
    let mut bytes = encode_directory_fstring("../../../").expect("mount FString");
    bytes.extend_from_slice(&1u32.to_le_bytes()); // root directory
    bytes.extend_from_slice(&[u8::MAX; 16]); // no name/children/files
    bytes.extend_from_slice(&0u32.to_le_bytes()); // files
    bytes.extend_from_slice(&0u32.to_le_bytes()); // strings
    bytes
}

fn add_test_perfect_hash_seed(utoc: &std::path::Path, seed: u32) {
    let toc = parse_toc(&std::fs::read(utoc).expect("read test TOC")).expect("parse test TOC");
    assert!(toc.perfect_hash_seeds.is_empty(), "fixture already has seeds");
    let mut header = toc.original[..TOC_HEADER_SIZE].to_vec();
    header[84..88].copy_from_slice(&1u32.to_le_bytes());
    let mut bytes = header;
    for id in &toc.chunk_ids {
        bytes.extend_from_slice(id.bytes());
    }
    for offset_length in &toc.offset_lengths {
        bytes.extend_from_slice(offset_length);
    }
    bytes.extend_from_slice(&seed.to_le_bytes());
    bytes.extend_from_slice(&toc.chunks_without_perfect_hash);
    for block in &toc.blocks {
        bytes.extend_from_slice(block);
    }
    bytes.extend_from_slice(&toc.compression_methods);
    bytes.extend_from_slice(&toc.directory_index);
    for meta in &toc.metas {
        bytes.extend_from_slice(meta);
    }
    bytes.extend_from_slice(&toc.trailing);
    std::fs::write(utoc, bytes).expect("add test perfect-hash seed");
}

fn set_test_partition_size(utoc: &std::path::Path, partition_size: u64) {
    let mut bytes = std::fs::read(utoc).expect("read test TOC");
    bytes[88..96].copy_from_slice(&partition_size.to_le_bytes());
    std::fs::write(utoc, bytes).expect("set test partition size");
}

fn rewrite_test_directory_index(utoc: &std::path::Path, entries: &[Entry]) {
    let toc = parse_toc(&std::fs::read(utoc).expect("read test TOC")).expect("parse test TOC");
    let directory = serialize_directory_index(&empty_directory_index_for_test(), entries)
        .expect("write directory");
    let mut header = toc.original[..TOC_HEADER_SIZE].to_vec();
    header[48..52].copy_from_slice(&(directory.len() as u32).to_le_bytes());
    let mut bytes = header;
    for id in &toc.chunk_ids {
        bytes.extend_from_slice(id.bytes());
    }
    for offset_length in &toc.offset_lengths {
        bytes.extend_from_slice(offset_length);
    }
    bytes.extend_from_slice(&toc.perfect_hash_seeds);
    bytes.extend_from_slice(&toc.chunks_without_perfect_hash);
    for block in &toc.blocks {
        bytes.extend_from_slice(block);
    }
    bytes.extend_from_slice(&toc.compression_methods);
    bytes.extend_from_slice(&directory);
    for meta in &toc.metas {
        bytes.extend_from_slice(meta);
    }
    bytes.extend_from_slice(&toc.trailing);
    std::fs::write(utoc, bytes).expect("rewrite test directory");
}

fn duplicate_fixture(
    name: &str,
    with_header: bool,
    indexed: bool,
) -> (
    std::path::PathBuf,
    Vec<u8>,
    FZenPackageHeader,
    String,
    String,
    Vec<u8>,
) {
    use crate::iostore::compat::{CE_CONTAINER_HEADER_VERSION, CE_TOC_VERSION};
    use crate::iostore::package::builder::{read_payloads, write_package};

    let source_uasset =
        include_bytes!("../../../../../tests/fixtures/ce/leading-empty.uasset").to_vec();
    let source_header = FZenPackageHeader::deserialize(
        &mut Cursor::new(&source_uasset),
        None,
        CE_TOC_VERSION,
        CE_CONTAINER_HEADER_VERSION,
        None,
    )
    .expect("parse source fixture");
    let payloads = read_payloads(&source_header, &source_uasset).expect("read source payloads");
    let (_, source_store) =
        write_package(&source_header, &payloads, CE_CONTAINER_HEADER_VERSION)
            .expect("source store");
    let source_id = FPackageId::from_name(&source_header.package_name());
    let old_bulk = vec![0x31; 73];
    let utoc = std::env::temp_dir().join(format!(
        "blamtags_duplicate_{name}_{}_{}.utoc",
        std::process::id(),
        source_id.0
    ));
    let mut writer = OverrideContainerWriter::new("../../../");
    if with_header {
        writer.add_package(
            make_chunk_id(source_id.0, 0, CHUNK_TYPE_EXPORT_BUNDLE_DATA),
            source_uasset.clone(),
            source_id,
            source_store,
        );
    } else {
        writer.add_chunk(
            make_chunk_id(source_id.0, 0, CHUNK_TYPE_EXPORT_BUNDLE_DATA),
            source_uasset.clone(),
        );
    }
    writer.add_chunk(
        make_chunk_id(source_id.0, 0, CHUNK_TYPE_BULK_DATA),
        old_bulk.clone(),
    );
    writer.write(&utoc).expect("write duplicate fixture");

    let relative = source_header
        .package_name()
        .strip_prefix("/Game/")
        .expect("fixture package is under /Game/")
        .to_string();
    let old_uasset_path = format!("Meteorite/Content/{relative}.uasset");
    let old_ubulk_path = format!("Meteorite/Content/{relative}.ubulk");
    if indexed {
        add_test_perfect_hash_seed(&utoc, 0x1234_5678);
        rewrite_test_directory_index(
            &utoc,
            &[
                Entry {
                    path: old_uasset_path.clone(),
                    chunk_index: 0,
                },
                Entry {
                    path: old_ubulk_path.clone(),
                    chunk_index: 1,
                },
            ],
        );
    }
    (
        utoc,
        source_uasset,
        source_header,
        old_uasset_path,
        old_ubulk_path,
        old_bulk,
    )
}

fn remove_duplicate_fixture(utoc: &std::path::Path) {
    for extension in ["utoc", "ucas", "pak"] {
        let _ = std::fs::remove_file(utoc.with_extension(extension));
    }
}

#[test]
fn duplicate_tag_indexed_existing_header_preserves_package_and_directory() {
    let (utoc, source_uasset, source_header, old_uasset_path, old_ubulk_path, old_bulk) =
        duplicate_fixture("indexed", true, true);
    let destination_package = "/Game/Tags/Fixture/clone-leading-empty";
    let destination_uasset = "Meteorite/Content/Tags/Fixture/clone-leading-empty.uasset";
    let destination_ubulk = "Meteorite/Content/Tags/Fixture/clone-leading-empty.ubulk";
    let request = InPlaceTagDuplicate {
        source_uasset: &source_uasset,
        tag_bytes: &[0x42; 119],
        destination_package_path: destination_package,
        destination_uasset_path: destination_uasset,
        destination_ubulk_path: destination_ubulk,
    };
    let original_toc = std::fs::read(&utoc).expect("original TOC");
    let original = parse_toc(&original_toc).expect("parse original TOC");
    let original_pak = std::fs::read(utoc.with_extension("pak")).expect("original pak");
    let archive = IoStoreArchive::open(&utoc).expect("open indexed fixture");
    assert!(archive.has_directory_index());
    duplicate_tag_in_place_with(&archive, &utoc, &request).expect("duplicate indexed tag");
    assert_eq!(
        std::fs::read(utoc.with_extension("pak")).expect("saved pak"),
        original_pak,
        "same-stem .pak is untouched"
    );

    let reopened = IoStoreArchive::open(&utoc).expect("reopen indexed fixture");
    assert!(reopened.has_directory_index());
    assert_eq!(reopened.read(&old_uasset_path).unwrap(), source_uasset);
    assert_eq!(reopened.read(&old_ubulk_path).unwrap(), old_bulk);
    assert_eq!(
        reopened.read(destination_ubulk).unwrap(),
        vec![0x42; 119],
        "new body is addressable by directory path"
    );
    let new_package = reopened.read(destination_uasset).unwrap();
    let new_header = FZenPackageHeader::deserialize(
        &mut Cursor::new(&new_package),
        None,
        crate::iostore::compat::CE_TOC_VERSION,
        crate::iostore::compat::CE_CONTAINER_HEADER_VERSION,
        None,
    )
    .expect("parse cloned package");
    assert_eq!(new_header.package_name(), destination_package);
    assert_eq!(
        new_header
            .name_map
            .get(new_header.export_map[0].object_name),
        "clone-leading-empty"
    );
    assert_eq!(
        new_header.export_map[0].public_export_hash,
        container_id_from_name("clone-leading-empty")
    );
    assert_eq!(new_header.bulk_data[0].serial_size, 119);
    assert_eq!(new_header.import_map, source_header.import_map);
    assert_eq!(
        new_header.imported_public_export_hashes,
        source_header.imported_public_export_hashes
    );
    assert_eq!(new_header.imported_packages, source_header.imported_packages);
    assert_eq!(new_header.summary.package_flags, source_header.summary.package_flags);
    assert_eq!(new_header.summary.source_name, source_header.summary.source_name);
    let mut expected_exports = source_header.export_map.clone();
    expected_exports[0].object_name = new_header.export_map[0].object_name;
    expected_exports[0].public_export_hash = new_header.export_map[0].public_export_hash;
    assert_eq!(new_header.export_map, expected_exports);
    let mut expected_bulk = source_header.bulk_data.clone();
    expected_bulk[0].serial_size = 119;
    assert_eq!(new_header.bulk_data, expected_bulk);
    assert_eq!(
        &new_package[new_header.summary.header_size as usize..],
        &source_uasset[source_header.summary.header_size as usize..]
    );
    let source_payloads = crate::iostore::package::builder::read_payloads(
        &source_header,
        &source_uasset,
    )
    .expect("read source export payloads");
    let cloned_payloads = crate::iostore::package::builder::read_payloads(
        &new_header,
        &new_package,
    )
    .expect("read cloned export payloads");
    assert_eq!(cloned_payloads, source_payloads);

    let saved = parse_toc(&std::fs::read(&utoc).expect("saved TOC")).expect("parse saved TOC");
    // The fixture ships a live seed, and appending entries changes the
    // modulo base every seeded lookup in the container depends on. There is
    // no seed generator here to rebuild the table with, so it is dropped and
    // the runtime falls back to indexing chunk ids directly.
    assert!(!original.perfect_hash_seeds.is_empty());
    assert!(saved.perfect_hash_seeds.is_empty());
    assert!(saved.chunks_without_perfect_hash.is_empty());
    assert_eq!(
        &saved.blocks[..original.blocks.len()],
        &original.blocks,
        "existing compression blocks are preserved"
    );
    assert_eq!(
        &saved.metas[..original.metas.len() - 1],
        &original.metas[..original.metas.len() - 1],
        "unchanged chunk metadata is preserved"
    );
    assert_eq!(
        &saved.offset_lengths[..original.offset_lengths.len() - 1],
        &original.offset_lengths[..original.offset_lengths.len() - 1],
        "unchanged chunk offsets are preserved"
    );
    assert_eq!(saved.compression_methods, original.compression_methods);
    assert_eq!(
        &saved.chunk_ids[..original.entry_count as usize],
        &original.chunk_ids
    );
    // With the seed table gone the overflow list is empty (asserted above),
    // so the appended chunks resolve through the id index instead — which
    // the `find_chunk` assertions below exercise directly.
    let new_package_id = FPackageId::from_name(destination_package);
    assert_eq!(
        reopened
            .find_chunk(&make_chunk_id(
                new_package_id.0,
                0,
                CHUNK_TYPE_EXPORT_BUNDLE_DATA,
            ))
            .map(|index| reopened.read_chunk(index).unwrap()),
        Some(new_package)
    );
    assert_eq!(
        reopened.find_chunk(&make_chunk_id(new_package_id.0, 0, CHUNK_TYPE_BULK_DATA)),
        Some(4)
    );
    let header_index = reopened
        .find_chunk(&make_chunk_id(
            saved.container_id,
            0,
            CHUNK_TYPE_CONTAINER_HEADER,
        ))
        .expect("updated ContainerHeader");
    let container_header = FIoContainerHeader::deserialize(
        &mut Cursor::new(reopened.read_chunk(header_index).unwrap()),
        None,
    )
    .expect("parse updated ContainerHeader");
    assert!(container_header.get_store_entry(new_package_id).is_some());
    remove_duplicate_fixture(&utoc);
}

/// Upper-case the first letter of every path segment under `Content/`, the
/// way the shipped directory index capitalises folders its package names do
/// not (`Tags/objects/Characters/Marine/` for `/Game/Tags/objects/characters/marine/`).
fn shift_directory_case(path: &str) -> String {
    let Some(split) = path.find("/Content/") else {
        return path.to_owned();
    };
    let cut = split + "/Content/".len();
    let shifted = path[cut..]
        .split('/')
        .map(|segment| match segment.chars().next() {
            Some(first) => format!("{}{}", first.to_ascii_uppercase(), &segment[first.len_utf8()..]),
            None => segment.to_owned(),
        })
        .collect::<Vec<_>>()
        .join("/");
    format!("{}{shifted}", &path[..cut])
}

/// Duplicating into a mod overlay whose entry paths were recovered from the
/// containers it overrides.
///
/// This is the shape Baboon mounts: an overlay carries no directory index,
/// so its paths are reconstructed — and when a base container is available
/// to reconstruct them from, they carry the *base's* casing. The shipped
/// corpus makes that casing differ from the package name's for 7,534 of its
/// 12,329 tag packages, so validating the overlay by re-deriving paths from
/// package names alone cannot find them again.
///
/// `duplicate_tag_indexless_headerless_overlay_recovers_new_paths` cannot
/// catch this: it hands over an archive whose `entries()` is still empty, so
/// the old-entry loop has nothing to walk, and its fixture paths are built
/// from the package name and therefore agree with it by construction.
#[test]
fn duplicate_into_indexless_overlay_whose_paths_came_from_a_base() {
    let (overlay_utoc, source_uasset, _header, package_uasset, package_ubulk, old_bulk) =
        duplicate_fixture("case-overlay", false, false);
    let (base_utoc, ..) = duplicate_fixture("case-base", true, true);
    let based_uasset = shift_directory_case(&package_uasset);
    let based_ubulk = shift_directory_case(&package_ubulk);
    assert_ne!(based_uasset, package_uasset, "fixture must diverge in case");
    rewrite_test_directory_index(
        &base_utoc,
        &[
            Entry {
                path: based_uasset.clone(),
                chunk_index: 0,
            },
            Entry {
                path: based_ubulk.clone(),
                chunk_index: 1,
            },
        ],
    );
    let base = IoStoreArchive::open(&base_utoc).expect("open base fixture");

    let mut overlay = IoStoreArchive::open(&overlay_utoc).expect("open overlay fixture");
    assert!(!overlay.has_directory_index());
    overlay.recover_entries(&[&base], None);
    assert!(
        overlay.entries().iter().any(|e| e.path == based_uasset),
        "the overlay should have taken the base container's casing"
    );

    let request = InPlaceTagDuplicate {
        source_uasset: &source_uasset,
        tag_bytes: &[0x77; 83],
        destination_package_path: "/Game/Tags/Fixture/clone-cased",
        destination_uasset_path: "Meteorite/Content/Tags/Fixture/clone-cased.uasset",
        destination_ubulk_path: "Meteorite/Content/Tags/Fixture/clone-cased.ubulk",
    };
    duplicate_tag_in_place_with(&overlay, &overlay_utoc, &request)
        .expect("duplicate into a recovered overlay");

    let mut reopened = IoStoreArchive::open(&overlay_utoc).expect("reopen overlay");
    reopened.recover_entries(&[&base], None);
    assert_eq!(reopened.read(&based_uasset).unwrap(), source_uasset);
    assert_eq!(reopened.read(&based_ubulk).unwrap(), old_bulk);
    assert_eq!(
        reopened
            .read("Meteorite/Content/Tags/Fixture/clone-cased.ubulk")
            .unwrap(),
        vec![0x77; 83]
    );
    remove_duplicate_fixture(&overlay_utoc);
    remove_duplicate_fixture(&base_utoc);
}

#[test]
fn duplicate_tag_indexless_headerless_overlay_recovers_new_paths() {
    let (utoc, source_uasset, _source_header, old_uasset_path, old_ubulk_path, old_bulk) =
        duplicate_fixture("indexless", false, false);
    let destination_package = "/Game/Tags/Fixture/clone-indexless";
    let destination_uasset = "Meteorite/Content/Tags/Fixture/clone-indexless.uasset";
    let destination_ubulk = "Meteorite/Content/Tags/Fixture/clone-indexless.ubulk";
    let archive = IoStoreArchive::open(&utoc).expect("open indexless fixture");
    assert!(!archive.has_directory_index());
    assert!(archive.entries().is_empty());
    let request = InPlaceTagDuplicate {
        source_uasset: &source_uasset,
        tag_bytes: &[0x53; 91],
        destination_package_path: destination_package,
        destination_uasset_path: destination_uasset,
        destination_ubulk_path: destination_ubulk,
    };
    duplicate_tag_in_place_with(&archive, &utoc, &request).expect("duplicate indexless tag");

    let mut reopened = IoStoreArchive::open(&utoc).expect("reopen indexless fixture");
    assert!(!reopened.has_directory_index());
    assert_eq!(reopened.recover_entries(&[], Some("Meteorite/Content/")), 4);
    assert_eq!(reopened.read(&old_uasset_path).unwrap(), source_uasset);
    assert_eq!(reopened.read(&old_ubulk_path).unwrap(), old_bulk);
    assert_eq!(reopened.read(destination_ubulk).unwrap(), vec![0x53; 91]);
    let saved = parse_toc(&std::fs::read(&utoc).expect("saved TOC")).expect("parse saved TOC");
    assert_eq!(saved.entry_count, 5);
    assert!(
        saved
            .chunk_ids
            .iter()
            .any(|id| id.chunk_type() == CHUNK_TYPE_CONTAINER_HEADER)
    );
    assert!(toc_overflow_contains(&saved.chunks_without_perfect_hash, 2));
    assert!(toc_overflow_contains(&saved.chunks_without_perfect_hash, 3));
    assert!(toc_overflow_contains(&saved.chunks_without_perfect_hash, 4));
    remove_duplicate_fixture(&utoc);
}

#[test]
fn duplicate_tag_rejects_bad_paths_stale_handles_and_repeats() {
    let (utoc, source_uasset, _source_header, _old_uasset_path, _old_ubulk_path, _old_bulk) =
        duplicate_fixture("reject", true, true);
    let valid_package = "/Game/Tags/Fixture/clone-reject";
    let valid_uasset = "Meteorite/Content/Tags/Fixture/clone-reject.uasset";
    let valid_ubulk = "Meteorite/Content/Tags/Fixture/clone-reject.ubulk";
    let archive = IoStoreArchive::open(&utoc).expect("open reject fixture");
    let original_toc = std::fs::read(&utoc).expect("read unchanged TOC");
    let original_ucas_len = std::fs::metadata(utoc.with_extension("ucas"))
        .expect("metadata unchanged UCAS")
        .len();
    for (package, uasset, ubulk) in [
        (
            "/Game/Tags/Fixture/../clone-reject",
            valid_uasset,
            valid_ubulk,
        ),
        ("/Game//Tags/Fixture/clone-reject", valid_uasset, valid_ubulk),
        ("/Game/Tags/Fixture/clone-reject", "/Meteorite/Content/Tags/Fixture/clone-reject.uasset", valid_ubulk),
        ("/Game/Tags/Fixture/clone-reject", "Meteorite\\Content\\Tags\\Fixture\\clone-reject.uasset", valid_ubulk),
        (valid_package, "Meteorite/Content/Tags/Fixture/other.uasset", "Meteorite/Content/Tags/Fixture/other.ubulk"),
        (valid_package, "Other/clone-reject.uasset", "Other/clone-reject.ubulk"),
    ] {
        let invalid = InPlaceTagDuplicate {
            source_uasset: &source_uasset,
            tag_bytes: &[1, 2, 3],
            destination_package_path: package,
            destination_uasset_path: uasset,
            destination_ubulk_path: ubulk,
        };
        assert!(duplicate_tag_in_place_with(&archive, &utoc, &invalid).is_err());
        assert_eq!(std::fs::read(&utoc).unwrap(), original_toc);
        assert_eq!(
            std::fs::metadata(utoc.with_extension("ucas"))
                .unwrap()
                .len(),
            original_ucas_len
        );
    }

    let mut stale = original_toc.clone();
    stale[140] ^= 1;
    std::fs::write(&utoc, &stale).expect("make stale target");
    let stale_request = InPlaceTagDuplicate {
        source_uasset: &source_uasset,
        tag_bytes: &[1, 2, 3],
        destination_package_path: valid_package,
        destination_uasset_path: valid_uasset,
        destination_ubulk_path: valid_ubulk,
    };
    assert!(duplicate_tag_in_place_with(&archive, &utoc, &stale_request).is_err());
    assert_eq!(std::fs::read(&utoc).unwrap(), stale);
    assert_eq!(
        std::fs::metadata(utoc.with_extension("ucas"))
            .unwrap()
            .len(),
        original_ucas_len
    );
    std::fs::write(&utoc, &original_toc).expect("restore stale target");

    let archive = IoStoreArchive::open(&utoc).expect("reopen reject fixture");
    duplicate_tag_in_place_with(&archive, &utoc, &stale_request).expect("first duplicate");
    let after_first = std::fs::read(&utoc).expect("read first duplicate");
    let after_first_ucas = std::fs::metadata(utoc.with_extension("ucas"))
        .expect("metadata first duplicate")
        .len();
    let repeated = IoStoreArchive::open(&utoc).expect("open repeated target");
    assert!(duplicate_tag_in_place_with(&repeated, &utoc, &stale_request).is_err());
    assert_eq!(std::fs::read(&utoc).unwrap(), after_first);
    assert_eq!(
        std::fs::metadata(utoc.with_extension("ucas"))
            .unwrap()
            .len(),
        after_first_ucas
    );
    remove_duplicate_fixture(&utoc);
}

#[test]
fn duplicate_tag_rejects_raw_id_collision_without_directory_collision() {
    let (utoc, source_uasset, source_header, _old_uasset_path, _old_ubulk_path, _old_bulk) =
        duplicate_fixture("raw-id-collision", false, false);
    // The destination is the source's own package under paths no directory
    // entry lists, so only the raw chunk-id check can refuse it. The asset
    // paths follow the package name, or the path-form check refuses first.
    let destination_package = source_header.package_name();
    let relative = destination_package.strip_prefix("/Game/").expect("fixture package is under /Game/");
    let destination_uasset = format!("Other/{relative}.uasset");
    let destination_ubulk = format!("Other/{relative}.ubulk");
    let request = InPlaceTagDuplicate {
        source_uasset: &source_uasset,
        tag_bytes: &[0x29; 17],
        destination_package_path: &destination_package,
        destination_uasset_path: &destination_uasset,
        destination_ubulk_path: &destination_ubulk,
    };
    let archive = IoStoreArchive::open(&utoc).expect("open raw-id fixture");
    assert!(archive.entries().is_empty());
    let original_toc = std::fs::read(&utoc).expect("original raw-id TOC");
    let original_ucas_len = std::fs::metadata(utoc.with_extension("ucas"))
        .expect("original raw-id UCAS")
        .len();
    match duplicate_tag_in_place_with(&archive, &utoc, &request) {
        Err(IoStoreError::Package(message)) => {
            assert_eq!(message, "destination chunk id already exists")
        }
        other => panic!("expected the raw chunk-id refusal, got {other:?}"),
    }
    assert_eq!(std::fs::read(&utoc).unwrap(), original_toc);
    assert_eq!(
        std::fs::metadata(utoc.with_extension("ucas"))
            .unwrap()
            .len(),
        original_ucas_len
    );
    remove_duplicate_fixture(&utoc);
}

#[test]
fn duplicate_tag_rejects_malformed_sources_and_unsupported_toc_flags() {
    let (utoc, source_uasset, _source_header, _old_uasset_path, _old_ubulk_path, _old_bulk) =
        duplicate_fixture("malformed", true, true);
    let archive = IoStoreArchive::open(&utoc).expect("open malformed fixture");
    let original = std::fs::read(&utoc).expect("read valid TOC");
    let original_ucas_len = std::fs::metadata(utoc.with_extension("ucas"))
        .expect("metadata valid UCAS")
        .len();
    let malformed_sources: [&[u8]; 3] = [
        &[],
        b"not a Zen package",
        &source_uasset[..source_uasset.len() / 2],
    ];
    for source in malformed_sources {
        let request = InPlaceTagDuplicate {
            source_uasset: source,
            tag_bytes: &[1, 2, 3],
            destination_package_path: "/Game/Tags/Fixture/clone-malformed",
            destination_uasset_path: "Meteorite/Content/Tags/Fixture/clone-malformed.uasset",
            destination_ubulk_path: "Meteorite/Content/Tags/Fixture/clone-malformed.ubulk",
        };
        assert!(duplicate_tag_in_place_with(&archive, &utoc, &request).is_err());
        assert_eq!(std::fs::read(&utoc).unwrap(), original);
        assert_eq!(
            std::fs::metadata(utoc.with_extension("ucas"))
                .unwrap()
                .len(),
            original_ucas_len
        );
    }

    let valid_request = InPlaceTagDuplicate {
        source_uasset: &source_uasset,
        tag_bytes: &[1, 2, 3],
        destination_package_path: "/Game/Tags/Fixture/clone-malformed",
        destination_uasset_path: "Meteorite/Content/Tags/Fixture/clone-malformed.uasset",
        destination_ubulk_path: "Meteorite/Content/Tags/Fixture/clone-malformed.ubulk",
    };
    let mut encrypted = original.clone();
    encrypted[80..84].copy_from_slice(&FLAG_TOC_ENCRYPTED.to_le_bytes());
    assert!(matches!(
        parse_toc(&encrypted),
        Err(IoStoreError::Encrypted)
    ));
    std::fs::write(&utoc, &encrypted).expect("write encrypted test TOC");
    assert!(duplicate_tag_in_place_with(&archive, &utoc, &valid_request).is_err());
    assert_eq!(std::fs::read(&utoc).unwrap(), encrypted);
    assert_eq!(
        std::fs::metadata(utoc.with_extension("ucas"))
            .unwrap()
            .len(),
        original_ucas_len
    );
    std::fs::write(&utoc, &original).expect("restore encrypted test TOC");

    let mut signed = original.clone();
    signed[80..84].copy_from_slice(&FLAG_TOC_SIGNED.to_le_bytes());
    assert!(matches!(
        parse_toc(&signed),
        Err(IoStoreError::Package(
            "signed TOCs are unsupported for in-place duplication"
        ))
    ));
    std::fs::write(&utoc, &signed).expect("write signed test TOC");
    assert!(duplicate_tag_in_place_with(&archive, &utoc, &valid_request).is_err());
    assert_eq!(std::fs::read(&utoc).unwrap(), signed);
    assert_eq!(
        std::fs::metadata(utoc.with_extension("ucas"))
            .unwrap()
            .len(),
        original_ucas_len
    );
    std::fs::write(&utoc, &original).expect("restore signed test TOC");

    let mut multipart = original;
    multipart[52..56].copy_from_slice(&2u32.to_le_bytes());
    assert!(matches!(
        parse_toc(&multipart),
        Err(IoStoreError::MultiPartition(2))
    ));
    std::fs::write(&utoc, &multipart).expect("write multipart test TOC");
    assert!(duplicate_tag_in_place_with(&archive, &utoc, &valid_request).is_err());
    assert_eq!(std::fs::read(&utoc).unwrap(), multipart);
    assert_eq!(
        std::fs::metadata(utoc.with_extension("ucas"))
            .unwrap()
            .len(),
        original_ucas_len
    );
    remove_duplicate_fixture(&utoc);
}

#[test]
fn duplicate_tag_preserves_finite_partition_size_and_rejects_boundary_crossing() {
    let (utoc, source_uasset, _source_header, _old_uasset_path, _old_ubulk_path, _old_bulk) =
        duplicate_fixture("partition-success", true, true);
    let old_ucas_len = std::fs::metadata(utoc.with_extension("ucas"))
        .expect("metadata finite-partition UCAS")
        .len();
    let finite_partition_size = old_ucas_len + 65_536;
    set_test_partition_size(&utoc, finite_partition_size);
    let original_toc = std::fs::read(&utoc).expect("finite-partition TOC");
    let request = InPlaceTagDuplicate {
        source_uasset: &source_uasset,
        tag_bytes: &[0x61; 211],
        destination_package_path: "/Game/Tags/Fixture/clone-partition-success",
        destination_uasset_path: "Meteorite/Content/Tags/Fixture/clone-partition-success.uasset",
        destination_ubulk_path: "Meteorite/Content/Tags/Fixture/clone-partition-success.ubulk",
    };
    let archive = IoStoreArchive::open(&utoc).expect("open finite-partition fixture");
    duplicate_tag_in_place_with(&archive, &utoc, &request).expect("finite partition append");
    let saved = parse_toc(&std::fs::read(&utoc).expect("saved finite-partition TOC"))
        .expect("parse saved finite-partition TOC");
    assert_eq!(saved.partition_size, finite_partition_size);
    assert_eq!(&saved.original[88..96], &original_toc[88..96]);
    remove_duplicate_fixture(&utoc);

    let (utoc, source_uasset, _source_header, _old_uasset_path, _old_ubulk_path, _old_bulk) =
        duplicate_fixture("partition-boundary", true, true);
    let old_ucas_len = std::fs::metadata(utoc.with_extension("ucas"))
        .expect("metadata boundary UCAS")
        .len();
    set_test_partition_size(&utoc, old_ucas_len + 1);
    let original_toc = std::fs::read(&utoc).expect("boundary TOC");
    let archive = IoStoreArchive::open(&utoc).expect("open boundary fixture");
    let request = InPlaceTagDuplicate {
        source_uasset: &source_uasset,
        tag_bytes: &[0x62; 17],
        destination_package_path: "/Game/Tags/Fixture/clone-partition-boundary",
        destination_uasset_path: "Meteorite/Content/Tags/Fixture/clone-partition-boundary.uasset",
        destination_ubulk_path: "Meteorite/Content/Tags/Fixture/clone-partition-boundary.ubulk",
    };
    assert!(duplicate_tag_in_place_with(&archive, &utoc, &request).is_err());
    assert_eq!(std::fs::read(&utoc).unwrap(), original_toc);
    assert_eq!(
        std::fs::metadata(utoc.with_extension("ucas"))
            .unwrap()
            .len(),
        old_ucas_len
    );
    remove_duplicate_fixture(&utoc);
}

#[test]
fn duplicate_tag_rolls_back_utoc_after_each_injected_failure_point() {
    let (utoc, source_uasset, _source_header, _old_uasset_path, _old_ubulk_path, _old_bulk) =
        duplicate_fixture("rollback", false, false);
    let request = InPlaceTagDuplicate {
        source_uasset: &source_uasset,
        tag_bytes: &[0x71; 37],
        destination_package_path: "/Game/Tags/Fixture/clone-rollback",
        destination_uasset_path: "Meteorite/Content/Tags/Fixture/clone-rollback.uasset",
        destination_ubulk_path: "Meteorite/Content/Tags/Fixture/clone-rollback.ubulk",
    };
    let original_toc = std::fs::read(&utoc).expect("original TOC");
    let original_pak = std::fs::read(utoc.with_extension("pak")).expect("original pak");
    let original_ucas_len = std::fs::metadata(utoc.with_extension("ucas"))
        .expect("original UCAS")
        .len();
    let mut archive = IoStoreArchive::open(&utoc).expect("open rollback fixture");
    archive.recover_entries(&[], Some("Meteorite/Content/"));
    for failure in [
        DuplicateFailurePoint::AfterAppend,
        DuplicateFailurePoint::AfterTocWrite,
        DuplicateFailurePoint::BeforeValidation,
    ] {
        assert!(
            duplicate_tag_in_place_with_failure_for_test(&archive, &utoc, &request, failure)
                .is_err()
        );
        assert_eq!(std::fs::read(&utoc).unwrap(), original_toc);
        assert_eq!(
            std::fs::read(utoc.with_extension("pak")).unwrap(),
            original_pak
        );
        let reopened = IoStoreArchive::open(&utoc).expect("reopen rolled-back target");
        assert_eq!(reopened.chunk_count(), 2);
    }
    assert!(
        std::fs::metadata(utoc.with_extension("ucas"))
            .unwrap()
            .len()
            > original_ucas_len
    );
    remove_duplicate_fixture(&utoc);
}

const DELETE_FIXTURE_PACKAGE: &str = "/Game/Tags/Fixture/clone-leading-empty";
const DELETE_FIXTURE_UASSET: &str = "Meteorite/Content/Tags/Fixture/clone-leading-empty.uasset";
const DELETE_FIXTURE_UBULK: &str = "Meteorite/Content/Tags/Fixture/clone-leading-empty.ubulk";

/// Build a fixture and duplicate one tag into it, returning the container
/// and the TOC as it stood *before* the duplicate — the state a delete is
/// expected to walk the container back to.
fn fixture_with_one_duplicate(
    name: &str,
    with_header: bool,
    indexed: bool,
) -> (std::path::PathBuf, Vec<u8>, Vec<u8>, String, String) {
    let (utoc, source_uasset, _source_header, old_uasset_path, old_ubulk_path, _old_bulk) =
        duplicate_fixture(name, with_header, indexed);
    let before_duplicate = std::fs::read(&utoc).expect("pre-duplicate TOC");
    let request = InPlaceTagDuplicate {
        source_uasset: &source_uasset,
        tag_bytes: &[0x42; 119],
        destination_package_path: DELETE_FIXTURE_PACKAGE,
        destination_uasset_path: DELETE_FIXTURE_UASSET,
        destination_ubulk_path: DELETE_FIXTURE_UBULK,
    };
    let archive = IoStoreArchive::open(&utoc).expect("open fixture");
    duplicate_tag_in_place_with(&archive, &utoc, &request).expect("duplicate fixture tag");
    (
        utoc,
        before_duplicate,
        source_uasset,
        old_uasset_path,
        old_ubulk_path,
    )
}

fn delete_request(minimum: Option<u32>) -> InPlaceTagDeletion<'static> {
    InPlaceTagDeletion {
        package_path: DELETE_FIXTURE_PACKAGE,
        minimum_appended_index: minimum,
        expected_uasset_path: Some(DELETE_FIXTURE_UASSET),
        expected_ubulk_path: Some(DELETE_FIXTURE_UBULK),
    }
}

/// Mark one compression block as compressed with a codec that cannot decode
/// its bytes, so the chunk it belongs to fails to read. A real shipping pak
/// has chunks this crate's Oodle implementation cannot decode either.
fn corrupt_test_block_method(utoc: &std::path::Path, block_index: usize) {
    let bytes = std::fs::read(utoc).expect("read test TOC");
    let toc = parse_toc(&bytes).expect("parse test TOC");
    let entries = toc.entry_count as usize;
    let block_off = TOC_HEADER_SIZE
        + entries * 12
        + entries * 10
        + toc.perfect_hash_seeds.len()
        + toc.chunks_without_perfect_hash.len();
    let mut bytes = bytes;
    let field = block_off + block_index * 12 + 8;
    let mut packed = u32::from_le_bytes(bytes[field..field + 4].try_into().unwrap());
    packed = (packed & 0x00ff_ffff) | (1u32 << 24);
    bytes[field..field + 4].copy_from_slice(&packed.to_le_bytes());
    std::fs::write(utoc, bytes).expect("corrupt test block");
}

#[test]
fn duplicating_does_not_require_decoding_chunks_it_never_touches() {
    // A 40 GB shipping pak contains chunks this crate cannot decompress.
    // They have nothing to do with an in-place edit, and re-reading the
    // whole container to "validate" it made every duplicate fail on them.
    let (utoc, source_uasset, _header, old_uasset_path, _old_ubulk_path, _old_bulk) =
        duplicate_fixture("undecodable", true, true);
    corrupt_test_block_method(&utoc, 1);
    {
        let archive = IoStoreArchive::open(&utoc).expect("open corrupted fixture");
        assert!(
            archive.read_chunk(1).is_err(),
            "the fixture must contain a chunk that cannot be decoded"
        );
    }

    let archive = IoStoreArchive::open(&utoc).expect("open corrupted fixture");
    duplicate_tag_in_place_with(
        &archive,
        &utoc,
        &InPlaceTagDuplicate {
            source_uasset: &source_uasset,
            tag_bytes: &[0x42; 119],
            destination_package_path: DELETE_FIXTURE_PACKAGE,
            destination_uasset_path: DELETE_FIXTURE_UASSET,
            destination_ubulk_path: DELETE_FIXTURE_UBULK,
        },
    )
    .expect("an undecodable neighbour must not block a duplicate");

    let reopened = IoStoreArchive::open(&utoc).expect("reopen");
    assert_eq!(reopened.read(DELETE_FIXTURE_UBULK).unwrap(), vec![0x42; 119]);
    assert_eq!(reopened.read(&old_uasset_path).unwrap(), source_uasset);
    assert!(
        reopened.read_chunk(1).is_err(),
        "the undecodable chunk is left exactly as it was"
    );

    // And it must still be deletable afterwards.
    let archive = IoStoreArchive::open(&utoc).expect("reopen for delete");
    delete_tag_in_place_with(
        &archive,
        &utoc,
        &InPlaceTagDeletion {
            package_path: DELETE_FIXTURE_PACKAGE,
            minimum_appended_index: None,
            expected_uasset_path: None,
            expected_ubulk_path: None,
        },
    )
    .expect("an undecodable neighbour must not block a delete");
    remove_duplicate_fixture(&utoc);
}

#[test]
fn delete_tag_retires_the_duplicate_and_leaves_the_originals_readable() {
    let (utoc, before_duplicate, source_uasset, old_uasset_path, old_ubulk_path) =
        fixture_with_one_duplicate("delete-indexed", true, true);
    let before = parse_toc(&before_duplicate).expect("parse pre-duplicate TOC");
    let after_duplicate =
        parse_toc(&std::fs::read(&utoc).expect("TOC")).expect("parse duplicated TOC");
    let original_pak = std::fs::read(utoc.with_extension("pak")).expect("pak");
    let package_id = FPackageId::from_name(DELETE_FIXTURE_PACKAGE);

    let archive = IoStoreArchive::open(&utoc).expect("open duplicated fixture");
    delete_tag_in_place_with(&archive, &utoc, &delete_request(Some(before.entry_count)))
        .expect("delete the duplicate");

    let saved = parse_toc(&std::fs::read(&utoc).expect("saved TOC")).expect("parse saved TOC");
    assert_eq!(
        saved.entry_count, after_duplicate.entry_count,
        "retiring a slot must not change the chunk count"
    );
    assert_eq!(
        std::fs::read(utoc.with_extension("pak")).expect("saved pak"),
        original_pak,
        "same-stem .pak is untouched"
    );

    let reopened = IoStoreArchive::open(&utoc).expect("reopen after delete");
    assert!(
        reopened
            .find_chunk(&make_chunk_id(package_id.0, 0, CHUNK_TYPE_EXPORT_BUNDLE_DATA))
            .is_none()
    );
    assert!(
        reopened
            .find_chunk(&make_chunk_id(package_id.0, 0, CHUNK_TYPE_BULK_DATA))
            .is_none()
    );
    assert!(!reopened.contains(DELETE_FIXTURE_UASSET));
    assert!(!reopened.contains(DELETE_FIXTURE_UBULK));
    assert_eq!(reopened.read(&old_uasset_path).unwrap(), source_uasset);
    assert_eq!(reopened.read(&old_ubulk_path).unwrap().len(), 73);

    let header_index = reopened
        .find_chunk(&make_chunk_id(
            saved.container_id,
            0,
            CHUNK_TYPE_CONTAINER_HEADER,
        ))
        .expect("container header survives");
    let header = FIoContainerHeader::deserialize(
        &mut Cursor::new(reopened.read_chunk(header_index).unwrap()),
        None,
    )
    .expect("parse saved header");
    assert!(header.get_store_entry(package_id).is_none());
    remove_duplicate_fixture(&utoc);
}

#[test]
fn delete_tag_keeps_every_surviving_chunk_on_its_own_index() {
    // The regression test for the whole design: a TOC's perfect hash maps an
    // id to a slot in the chunk-id array, so shrinking the array or moving a
    // chunk would break lookups for chunks nobody asked to touch. Asserted on
    // the raw TOC because `find_chunk` is a linear scan and cannot see it.
    let (utoc, before_duplicate, _source, _uasset_path, _ubulk_path) =
        fixture_with_one_duplicate("delete-stable", true, true);
    let before = parse_toc(&before_duplicate).expect("parse pre-duplicate TOC");
    let duplicated_bytes = std::fs::read(&utoc).expect("TOC");
    let duplicated = parse_toc(&duplicated_bytes).expect("parse duplicated TOC");
    let package_id = FPackageId::from_name(DELETE_FIXTURE_PACKAGE);
    let retired: Vec<u32> = [
        make_chunk_id(package_id.0, 0, CHUNK_TYPE_EXPORT_BUNDLE_DATA),
        make_chunk_id(package_id.0, 0, CHUNK_TYPE_BULK_DATA),
    ]
    .iter()
    .map(|id| {
        duplicated
            .chunk_ids
            .iter()
            .position(|existing| existing == id)
            .expect("duplicate chunk is present") as u32
    })
    .collect();

    let archive = IoStoreArchive::open(&utoc).expect("open duplicated fixture");
    delete_tag_in_place_with(&archive, &utoc, &delete_request(Some(before.entry_count)))
        .expect("delete the duplicate");

    let saved_bytes = std::fs::read(&utoc).expect("saved TOC");
    let saved = parse_toc(&saved_bytes).expect("parse saved TOC");
    assert_eq!(
        saved_bytes[24..28],
        duplicated_bytes[24..28],
        "the header's chunk count is unchanged"
    );
    for (index, id) in duplicated.chunk_ids.iter().enumerate() {
        if retired.contains(&(index as u32)) {
            assert_eq!(saved.chunk_ids[index], retire_chunk_id(*id));
            assert_eq!(saved.offset_lengths[index], [0; 10]);
            assert_eq!(saved.metas[index], [0; TOC_META_SIZE]);
        } else {
            assert_eq!(saved.chunk_ids[index], *id, "chunk {index} moved or changed");
        }
    }
    assert_eq!(
        &saved.blocks[..duplicated.blocks.len()],
        &duplicated.blocks,
        "existing compression blocks are preserved"
    );
    remove_duplicate_fixture(&utoc);
}

#[test]
fn delete_tag_works_on_an_indexless_headerless_overlay() {
    let (utoc, before_duplicate, _source, _uasset_path, _ubulk_path) =
        fixture_with_one_duplicate("delete-indexless", false, false);
    let before = parse_toc(&before_duplicate).expect("parse pre-duplicate TOC");
    let package_id = FPackageId::from_name(DELETE_FIXTURE_PACKAGE);

    let archive = IoStoreArchive::open(&utoc).expect("open duplicated overlay");
    assert!(!archive.has_directory_index());
    // Duplication synthesizes the container header for a headerless overlay,
    // so the chunks being retired are not the last entries — which is the
    // case tail-truncation could never have handled.
    delete_tag_in_place_with(
        &archive,
        &utoc,
        &InPlaceTagDeletion {
            package_path: DELETE_FIXTURE_PACKAGE,
            minimum_appended_index: Some(before.entry_count),
            expected_uasset_path: None,
            expected_ubulk_path: None,
        },
    )
    .expect("delete the duplicate");

    let reopened = IoStoreArchive::open(&utoc).expect("reopen after delete");
    assert!(!reopened.has_directory_index());
    assert!(
        reopened
            .find_chunk(&make_chunk_id(package_id.0, 0, CHUNK_TYPE_EXPORT_BUNDLE_DATA))
            .is_none()
    );
    let saved = parse_toc(&std::fs::read(&utoc).expect("saved TOC")).expect("parse saved TOC");
    assert_eq!(saved.directory_index_size, 0);
    assert!(
        reopened
            .find_chunk(&make_chunk_id(
                saved.container_id,
                0,
                CHUNK_TYPE_CONTAINER_HEADER
            ))
            .is_some(),
        "the synthesized container header is never removed"
    );
    remove_duplicate_fixture(&utoc);
}

#[test]
fn a_deleted_package_path_can_be_duplicated_again() {
    let (utoc, before_duplicate, source_uasset, _uasset_path, _ubulk_path) =
        fixture_with_one_duplicate("delete-recreate", true, true);
    let before = parse_toc(&before_duplicate).expect("parse pre-duplicate TOC");
    let archive = IoStoreArchive::open(&utoc).expect("open duplicated fixture");
    delete_tag_in_place_with(&archive, &utoc, &delete_request(Some(before.entry_count)))
        .expect("delete the duplicate");

    // A retired id must not keep the path reserved: the retired type is one
    // nothing can construct, so re-creating the same tag is not a collision.
    let archive = IoStoreArchive::open(&utoc).expect("reopen after delete");
    duplicate_tag_in_place_with(
        &archive,
        &utoc,
        &InPlaceTagDuplicate {
            source_uasset: &source_uasset,
            tag_bytes: &[0x43; 64],
            destination_package_path: DELETE_FIXTURE_PACKAGE,
            destination_uasset_path: DELETE_FIXTURE_UASSET,
            destination_ubulk_path: DELETE_FIXTURE_UBULK,
        },
    )
    .expect("re-create the deleted tag");

    let reopened = IoStoreArchive::open(&utoc).expect("reopen after re-create");
    assert_eq!(reopened.read(DELETE_FIXTURE_UBULK).unwrap(), vec![0x43; 64]);

    // The re-created tag still has the first generation's tombstones under
    // its package id. Deleting it again must not count them as chunks, and
    // the second set of identical tombstones must not lock the container
    // against the edit after that.
    delete_tag_in_place_with(&reopened, &utoc, &delete_request(Some(before.entry_count)))
        .expect("delete the re-created tag");
    let archive = IoStoreArchive::open(&utoc).expect("reopen after the second delete");
    assert!(!archive.contains(DELETE_FIXTURE_UBULK));
    duplicate_tag_in_place_with(
        &archive,
        &utoc,
        &InPlaceTagDuplicate {
            source_uasset: &source_uasset,
            tag_bytes: &[0x44; 32],
            destination_package_path: DELETE_FIXTURE_PACKAGE,
            destination_uasset_path: DELETE_FIXTURE_UASSET,
            destination_ubulk_path: DELETE_FIXTURE_UBULK,
        },
    )
    .expect("a third generation after two identical retirements");
    let reopened = IoStoreArchive::open(&utoc).expect("reopen after the third create");
    assert_eq!(reopened.read(DELETE_FIXTURE_UBULK).unwrap(), vec![0x44; 32]);
    remove_duplicate_fixture(&utoc);
}

#[test]
fn delete_tag_refuses_shipped_chunks_and_unknown_packages() {
    use crate::iostore::compat::{CE_CONTAINER_HEADER_VERSION, CE_TOC_VERSION};

    let (utoc, before_duplicate, source, _uasset_path, _ubulk_path) =
        fixture_with_one_duplicate("delete-refuses", true, true);
    let before = parse_toc(&before_duplicate).expect("parse pre-duplicate TOC");
    let untouched = std::fs::read(&utoc).expect("TOC");
    let ucas_len = std::fs::metadata(utoc.with_extension("ucas")).unwrap().len();
    let archive = IoStoreArchive::open(&utoc).expect("open duplicated fixture");

    // The container's own tag predates anything this caller appended. It
    // must be named by the package the fixture really holds, or the delete
    // stops at "not in this container" before reaching this refusal.
    let shipped_package = FZenPackageHeader::deserialize(
        &mut Cursor::new(&source),
        None,
        CE_TOC_VERSION,
        CE_CONTAINER_HEADER_VERSION,
        None,
    )
    .expect("parse source fixture")
    .package_name();
    let shipped = InPlaceTagDeletion {
        package_path: &shipped_package,
        minimum_appended_index: Some(before.entry_count),
        expected_uasset_path: None,
        expected_ubulk_path: None,
    };
    match delete_tag_in_place_with(&archive, &utoc, &shipped) {
        Err(IoStoreError::Package(message)) => assert!(message.contains("predates"), "{message}"),
        other => panic!("expected the shipped-chunk refusal, got {other:?}"),
    }

    // A package that was never in this container at all.
    let absent = InPlaceTagDeletion {
        package_path: "/Game/Tags/Fixture/never-existed",
        minimum_appended_index: None,
        expected_uasset_path: None,
        expected_ubulk_path: None,
    };
    assert!(delete_tag_in_place_with(&archive, &utoc, &absent).is_err());

    // The right package under the wrong path.
    let wrong_path = InPlaceTagDeletion {
        package_path: DELETE_FIXTURE_PACKAGE,
        minimum_appended_index: None,
        expected_uasset_path: Some("Meteorite/Content/Tags/Fixture/elsewhere.uasset"),
        expected_ubulk_path: None,
    };
    assert!(delete_tag_in_place_with(&archive, &utoc, &wrong_path).is_err());

    assert_eq!(
        std::fs::read(&utoc).expect("TOC after refusals"),
        untouched,
        "a refused delete leaves the TOC byte-identical"
    );
    assert_eq!(
        std::fs::metadata(utoc.with_extension("ucas")).unwrap().len(),
        ucas_len,
        "a refused delete does not touch the UCAS"
    );
    remove_duplicate_fixture(&utoc);
}

#[test]
fn delete_tag_rolls_back_utoc_after_each_injected_failure_point() {
    for failure in [
        DuplicateFailurePoint::AfterAppend,
        DuplicateFailurePoint::AfterTocWrite,
        DuplicateFailurePoint::BeforeValidation,
    ] {
        let (utoc, before_duplicate, _source, _uasset_path, _ubulk_path) =
            fixture_with_one_duplicate("delete-rollback", true, true);
        let before = parse_toc(&before_duplicate).expect("parse pre-duplicate TOC");
        let duplicated = std::fs::read(&utoc).expect("TOC");
        let original_pak = std::fs::read(utoc.with_extension("pak")).expect("pak");
        let ucas_len = std::fs::metadata(utoc.with_extension("ucas")).unwrap().len();
        let archive = IoStoreArchive::open(&utoc).expect("open duplicated fixture");

        assert!(
            delete_tag_in_place_with_failure_for_test(
                &archive,
                &utoc,
                &delete_request(Some(before.entry_count)),
                failure,
            )
            .is_err()
        );
        assert_eq!(
            std::fs::read(&utoc).expect("restored TOC"),
            duplicated,
            "{failure:?} must restore the TOC"
        );
        assert_eq!(
            std::fs::read(utoc.with_extension("pak")).expect("pak"),
            original_pak
        );
        assert!(
            std::fs::metadata(utoc.with_extension("ucas")).unwrap().len() >= ucas_len,
            "the UCAS is only ever appended to"
        );
        let reopened = IoStoreArchive::open(&utoc).expect("reopen after rollback");
        assert!(reopened.contains(DELETE_FIXTURE_UBULK), "{failure:?}");
        remove_duplicate_fixture(&utoc);
    }
}

#[test]
fn retired_chunk_ids_are_distinct_and_cannot_be_constructed() {
    let package_id = FPackageId::from_name(DELETE_FIXTURE_PACKAGE);
    let uasset = make_chunk_id(package_id.0, 0, CHUNK_TYPE_EXPORT_BUNDLE_DATA);
    let ubulk = make_chunk_id(package_id.0, 0, CHUNK_TYPE_BULK_DATA);
    let retired_uasset = retire_chunk_id(uasset);
    let retired_ubulk = retire_chunk_id(ubulk);

    assert_ne!(retired_uasset, retired_ubulk, "one package, two live slots");
    assert_eq!(retired_uasset.chunk_type(), RETIRED_CHUNK_TYPE);
    assert_eq!(retired_ubulk.chunk_type(), RETIRED_CHUNK_TYPE);
    for chunk_type in [
        CHUNK_TYPE_EXPORT_BUNDLE_DATA,
        CHUNK_TYPE_BULK_DATA,
        CHUNK_TYPE_CONTAINER_HEADER,
    ] {
        assert_ne!(make_chunk_id(package_id.0, 0, chunk_type), retired_uasset);
        assert_ne!(make_chunk_id(package_id.0, 0, chunk_type), retired_ubulk);
    }
}

/// The id's index and type bytes have to survive the move; only the package
/// half changes. Byte substitution is used rather than `make_chunk_id`
/// because the two disagree about the index field's byte order, and every
/// call site passes zero, so nothing has ever settled it.
#[test]
fn retargeting_a_chunk_id_moves_only_the_package_half() {
    let old = FIoChunkId([1, 2, 3, 4, 5, 6, 7, 8, 0xAA, 0xBB, 0xCC, CHUNK_TYPE_BULK_DATA]);
    let moved = retarget_chunk_id(old, FPackageId(0x1122_3344_5566_7788));
    assert_eq!(&moved.0[..8], &0x1122_3344_5566_7788u64.to_le_bytes());
    assert_eq!(&moved.0[8..], &old.0[8..], "index, pad and type are carried");
    assert_eq!(moved.chunk_type(), CHUNK_TYPE_BULK_DATA);

    // At index 0 it agrees with `make_chunk_id`, which is the only shape
    // anything in this crate has ever produced.
    let zeroed = FIoChunkId([9, 9, 9, 9, 9, 9, 9, 9, 0, 0, 0, CHUNK_TYPE_BULK_DATA]);
    assert_eq!(
        retarget_chunk_id(zeroed, FPackageId(7)),
        make_chunk_id(7, 0, CHUNK_TYPE_BULK_DATA)
    );
}

/// The extension is carried from the directory index, never rebuilt from the
/// chunk type: `chunk_type_extension` has no `.umap` arm, so a level would
/// come back as `.uasset` and stop resolving.
#[test]
fn a_renamed_entry_path_keeps_its_extension_and_folder() {
    let rename = |path: &str, old: &str, new: &str| rename_entry_path(path, old, new).unwrap();

    assert_eq!(
        rename(
            "Meteorite/Content/Vehicles/SM_Warthog.uasset",
            "/Game/Vehicles/SM_Warthog",
            "/Game/Vehicles/SM_Scorpion"
        ),
        "Meteorite/Content/Vehicles/SM_Scorpion.uasset"
    );
    // A level keeps `.umap`.
    assert_eq!(
        rename(
            "Meteorite/Content/Levels/C10.umap",
            "/Game/Levels/C10",
            "/Game/Levels/C20"
        ),
        "Meteorite/Content/Levels/C20.umap"
    );
    // A compound extension survives whole.
    assert_eq!(
        rename(
            "Meteorite/Content/A/Mesh.m.ubulk",
            "/Game/A/Mesh",
            "/Game/A/Other"
        ),
        "Meteorite/Content/A/Other.m.ubulk"
    );
    // A folder move rewrites only the tail the package path names, keeping
    // the container's own spelling of the mount prefix.
    assert_eq!(
        rename(
            "Meteorite/Content/Vehicles/SM_Warthog.uasset",
            "/Game/Vehicles/SM_Warthog",
            "/Game/Props/Broken/SM_Warthog"
        ),
        "Meteorite/Content/Props/Broken/SM_Warthog.uasset"
    );
    // A chunk that is not where its package says it is has to be refused
    // rather than guessed at.
    assert!(
        rename_entry_path(
            "Meteorite/Content/Elsewhere/Other.uasset",
            "/Game/Vehicles/SM_Warthog",
            "/Game/Vehicles/SM_Scorpion"
        )
        .is_err()
    );
}

fn rename_request<'a>(old: &'a str, new: &'a str) -> InPlacePackageRename<'a> {
    InPlacePackageRename {
        old_package_path: old,
        new_package_path: new,
        replacement_export_bundle: None,
        replacement_bulk_data: None,
        minimum_appended_index: None,
        redirect: true,
    }
}

fn container_header_of(archive: &IoStoreArchive) -> FIoContainerHeader {
    let index = (0..archive.chunk_count())
        .find(|index| {
            archive
                .chunk_id(*index)
                .is_ok_and(|id| id.chunk_type() == CHUNK_TYPE_CONTAINER_HEADER)
        })
        .expect("the fixture has a container header");
    FIoContainerHeader::deserialize(
        &mut Cursor::new(archive.read_chunk(index).expect("read header")),
        None,
    )
    .expect("container header parses")
}

#[test]
fn rename_moves_every_chunk_and_retires_the_old_slots() {
    let (utoc, _source, source_header, old_uasset_path, old_ubulk_path, old_bulk) =
        duplicate_fixture("rename", true, true);
    let old_package = source_header.package_name();
    let new_package = "/Game/Tags/Fixture/renamed-leading-empty";
    let old_id = FPackageId::from_name(&old_package);
    let new_id = FPackageId::from_name(new_package);

    let original = parse_toc(&std::fs::read(&utoc).expect("read")).expect("parse");
    let archive = IoStoreArchive::open(&utoc).expect("open fixture");
    rename_package_in_place_with(&archive, &utoc, &rename_request(&old_package, new_package))
        .expect("rename");
    drop(archive);

    let reopened = IoStoreArchive::open(&utoc).expect("reopen");
    // One new slot per member; the old ones stay put, retired.
    assert_eq!(reopened.chunk_count(), original.entry_count + 2);
    for kind in [CHUNK_TYPE_EXPORT_BUNDLE_DATA, CHUNK_TYPE_BULK_DATA] {
        assert!(
            reopened
                .find_chunk(&make_chunk_id(new_id.0, 0, kind))
                .is_some(),
            "the new chunk of type {kind} resolves"
        );
        assert!(
            reopened
                .find_chunk(&make_chunk_id(old_id.0, 0, kind))
                .is_none(),
            "the old chunk of type {kind} is gone"
        );
    }
    // The payload came across untouched.
    let bulk = reopened
        .find_chunk(&make_chunk_id(new_id.0, 0, CHUNK_TYPE_BULK_DATA))
        .expect("bulk chunk");
    assert_eq!(reopened.read_chunk(bulk).expect("read bulk"), old_bulk);

    // The package now says what it is called, and the index agrees.
    let bundle = reopened
        .find_chunk(&make_chunk_id(new_id.0, 0, CHUNK_TYPE_EXPORT_BUNDLE_DATA))
        .expect("bundle chunk");
    let header = FZenPackageHeader::deserialize(
        &mut Cursor::new(reopened.read_chunk(bundle).expect("read bundle")),
        None,
        crate::iostore::compat::CE_TOC_VERSION,
        crate::iostore::compat::CE_CONTAINER_HEADER_VERSION,
        None,
    )
    .expect("the renamed package parses");
    assert_eq!(header.package_name(), new_package);
    let paths: Vec<&str> = reopened.entries().iter().map(|e| e.path.as_str()).collect();
    assert!(
        paths
            .iter()
            .any(|path| path.ends_with("renamed-leading-empty.uasset"))
    );
    assert!(!paths.contains(&old_uasset_path.as_str()));
    assert!(!paths.contains(&old_ubulk_path.as_str()));

    // The store entry moved, and the old name still resolves.
    let container = container_header_of(&reopened);
    assert!(container.get_store_entry(new_id).is_some());
    assert!(container.get_store_entry(old_id).is_none());
    assert_eq!(container.lookup_package_redirect(old_id), Some(new_id));

    drop(reopened);
    remove_duplicate_fixture(&utoc);
}

/// Folders come free: `serialize_directory_index` creates intermediate
/// nodes on demand, so moving into a folder that does not exist makes it.
/// This is the same mechanism the browser's pending folders rely on.
#[test]
fn rename_into_a_new_folder_creates_the_intermediate_directories() {
    let (utoc, _source, source_header, _old_uasset, _old_ubulk, _bulk) =
        duplicate_fixture("renamefolder", true, true);
    let old_package = source_header.package_name();
    let new_package = "/Game/Tags/Fixture/New/Deeper/moved-leading-empty";

    let archive = IoStoreArchive::open(&utoc).expect("open");
    rename_package_in_place_with(&archive, &utoc, &rename_request(&old_package, new_package))
        .expect("rename into a new folder");
    drop(archive);

    let reopened = IoStoreArchive::open(&utoc).expect("reopen");
    assert!(
        reopened.entries().iter().any(|entry| entry
            .path
            .replace('\\', "/")
            .contains("Tags/Fixture/New/Deeper/moved-leading-empty.uasset")),
        "the intermediate folders were materialised: {:?}",
        reopened
            .entries()
            .iter()
            .map(|entry| &entry.path)
            .collect::<Vec<_>>()
    );
    drop(reopened);
    remove_duplicate_fixture(&utoc);
}

/// Renaming A to B installs a redirect targeting B. Without retargeting,
/// renaming B to C would leave the first redirect pointing at a package
/// that is no longer there.
#[test]
fn renaming_twice_retargets_the_first_redirect() {
    let (utoc, _source, source_header, _old_uasset, _old_ubulk, _bulk) =
        duplicate_fixture("renametwice", true, true);
    let first = source_header.package_name();
    let second = "/Game/Tags/Fixture/second-name";
    let third = "/Game/Tags/Fixture/third-name";

    let archive = IoStoreArchive::open(&utoc).expect("open");
    rename_package_in_place_with(&archive, &utoc, &rename_request(&first, second))
        .expect("first rename");
    drop(archive);
    let archive = IoStoreArchive::open(&utoc).expect("reopen");
    rename_package_in_place_with(&archive, &utoc, &rename_request(second, third))
        .expect("second rename");
    drop(archive);

    let reopened = IoStoreArchive::open(&utoc).expect("reopen twice");
    let container = container_header_of(&reopened);
    let third_id = FPackageId::from_name(third);
    assert_eq!(
        container.lookup_package_redirect(FPackageId::from_name(&first)),
        Some(third_id),
        "the original name follows the whole chain"
    );
    assert_eq!(
        container.lookup_package_redirect(FPackageId::from_name(second)),
        Some(third_id)
    );
    drop(reopened);
    remove_duplicate_fixture(&utoc);
}

/// `FPackageId::from_name` lowercases, so a case-only rename produces the
/// same id, and the addition would collide with its own tombstone.
#[test]
fn rename_refuses_a_case_only_change() {
    let (utoc, _source, source_header, _old_uasset, _old_ubulk, _bulk) =
        duplicate_fixture("renamecase", true, true);
    let old_package = source_header.package_name();
    // Shout only below the content root: `/GAME/` is not a package path and
    // is refused before the id check this test is about.
    let tail = old_package.strip_prefix("/Game/").expect("a /Game/ package");
    let shouted = format!("/Game/{}", tail.to_uppercase());
    assert_ne!(shouted, old_package, "the premise: the name has letters to shout");
    let archive = IoStoreArchive::open(&utoc).expect("open");
    let error =
        rename_package_in_place_with(&archive, &utoc, &rename_request(&old_package, &shouted))
            .expect_err("a case-only rename is refused");
    assert!(format!("{error}").contains("same id"), "{error}");
    drop(archive);
    remove_duplicate_fixture(&utoc);
}

/// Every step of the ladder restores the original `.utoc`. The appended
/// `.ucas` tail may remain as dead space, because it is unreachable.
#[test]
fn rename_rolls_back_after_each_injected_failure_point() {
    for failure in [
        DuplicateFailurePoint::AfterAppend,
        DuplicateFailurePoint::AfterTocWrite,
        DuplicateFailurePoint::BeforeValidation,
    ] {
        let (utoc, _source, source_header, _old_uasset, _old_ubulk, _bulk) =
            duplicate_fixture(&format!("renameroll{failure:?}"), true, true);
        let old_package = source_header.package_name();
        let before = std::fs::read(&utoc).expect("original TOC");
        let archive = IoStoreArchive::open(&utoc).expect("open");
        let result = rename_package_in_place_with_failure_for_test(
            &archive,
            &utoc,
            &rename_request(&old_package, "/Game/Tags/Fixture/rolled-back"),
            failure,
        );
        drop(archive);
        assert!(result.is_err(), "{failure:?} must fail");
        assert_eq!(
            std::fs::read(&utoc).expect("restored TOC"),
            before,
            "{failure:?} left the TOC as it was"
        );
        // And the container still opens with the package where it started.
        let reopened = IoStoreArchive::open(&utoc).expect("reopen after rollback");
        let old_id = FPackageId::from_name(&old_package);
        assert!(
            reopened
                .find_chunk(&make_chunk_id(old_id.0, 0, CHUNK_TYPE_EXPORT_BUNDLE_DATA))
                .is_some()
        );
        drop(reopened);
        remove_duplicate_fixture(&utoc);
    }
}

/// An overlay lists nothing, so paths are inert there and only ids matter.
#[test]
fn rename_works_on_an_indexless_container() {
    let (utoc, _source, source_header, _old_uasset, _old_ubulk, _bulk) =
        duplicate_fixture("renamebare", true, false);
    let old_package = source_header.package_name();
    let new_package = "/Game/Tags/Fixture/bare-renamed";
    let archive = IoStoreArchive::open(&utoc).expect("open");
    assert!(!archive.has_directory_index());
    rename_package_in_place_with(&archive, &utoc, &rename_request(&old_package, new_package))
        .expect("rename an indexless container");
    drop(archive);

    let reopened = IoStoreArchive::open(&utoc).expect("reopen");
    let new_id = FPackageId::from_name(new_package);
    assert!(
        reopened
            .find_chunk(&make_chunk_id(new_id.0, 0, CHUNK_TYPE_EXPORT_BUNDLE_DATA))
            .is_some()
    );
    drop(reopened);
    remove_duplicate_fixture(&utoc);
}

/// The operation is reversible, which is a good part of what makes it safe
/// to offer at all.
#[test]
fn a_renamed_package_can_be_renamed_back() {
    let (utoc, _source, source_header, old_uasset_path, _old_ubulk, old_bulk) =
        duplicate_fixture("renameback", true, true);
    let old_package = source_header.package_name();
    let moved = "/Game/Tags/Fixture/temporarily-moved";

    let archive = IoStoreArchive::open(&utoc).expect("open");
    rename_package_in_place_with(&archive, &utoc, &rename_request(&old_package, moved))
        .expect("rename out");
    drop(archive);
    let archive = IoStoreArchive::open(&utoc).expect("reopen");
    rename_package_in_place_with(&archive, &utoc, &rename_request(moved, &old_package))
        .expect("rename back");
    drop(archive);

    let reopened = IoStoreArchive::open(&utoc).expect("reopen twice");
    let old_id = FPackageId::from_name(&old_package);
    let bulk = reopened
        .find_chunk(&make_chunk_id(old_id.0, 0, CHUNK_TYPE_BULK_DATA))
        .expect("the package is back");
    assert_eq!(
        reopened.read_chunk(bulk).expect("read"),
        old_bulk,
        "the payload survived the round trip"
    );
    assert!(
        reopened
            .entries()
            .iter()
            .any(|entry| entry.path == old_uasset_path),
        "and so did its path"
    );
    drop(reopened);
    remove_duplicate_fixture(&utoc);
}

/// A package that has been renamed before must still be renamable.
///
/// It was not: the container header populated its localized-source set from
/// `package_redirects` instead of `localized_packages`, so re-parsing a
/// container reported every redirect's source as a localized package — and
/// both rename and delete refuse one of those. A rename installs a redirect,
/// so the second move of a package was refused, with a message about
/// localization that had nothing to do with what the caller had done.
#[test]
fn a_package_can_be_moved_again_after_a_round_trip_left_redirects_behind() {
    let (utoc, _source, source_header, _old_uasset, _old_ubulk, _bulk) =
        duplicate_fixture("renamerelocalized", true, true);
    let home = source_header.package_name();
    let away = "/Game/Tags/Fixture/away-empty";
    let onward = "/Game/Tags/Fixture/onward-empty";

    for (from, to) in [(home.as_str(), away), (away, home.as_str())] {
        let archive = IoStoreArchive::open(&utoc).expect("open");
        rename_package_in_place_with(&archive, &utoc, &rename_request(from, to))
            .expect("the round trip itself works");
        drop(archive);
    }
    // Home lives at home again, so only away still redirects (to home), and
    // neither path is localized.
    let reopened = IoStoreArchive::open(&utoc).expect("reopen");
    let header = container_header_of(&reopened);
    assert_eq!(header.lookup_package_redirect(FPackageId::from_name(&home)), None, "no redirect shadows the live package");
    assert_eq!(header.lookup_package_redirect(FPackageId::from_name(away)), Some(FPackageId::from_name(&home)));
    assert!(!header.is_localized_source(FPackageId::from_name(&home)));
    assert!(!header.is_localized_source(FPackageId::from_name(away)));
    drop(reopened);

    let archive = IoStoreArchive::open(&utoc).expect("reopen");
    rename_package_in_place_with(&archive, &utoc, &rename_request(&home, onward))
        .expect("and the package can still be moved on");
    drop(archive);

    // That last move retired home's second generation onto the same
    // tombstone ids the first move left; the container must still take
    // another edit afterwards.
    let archive = IoStoreArchive::open(&utoc).expect("reopen after onward");
    rename_package_in_place_with(&archive, &utoc, &rename_request(onward, away))
        .expect("identical tombstones do not lock the container");
    drop(archive);
    remove_duplicate_fixture(&utoc);
}

/// The group half of the leaf names the wrapper's native class, which no
/// package path can redefine — so this is refused rather than written and
/// discovered at load.
#[test]
fn a_tag_cannot_be_renamed_into_a_different_group() {
    let (utoc, _source, source_header, _uasset, _ubulk, _bulk) =
        duplicate_fixture("renametaggroup", true, true);
    let tag_package = source_header.package_name();
    let (stem, group) = tag_package.rsplit_once('-').expect("the fixture is a tag");
    assert_ne!(group, "biped");
    let other_group = format!("{stem}-biped");
    let before = std::fs::read(&utoc).expect("TOC before");

    let archive = IoStoreArchive::open(&utoc).expect("open");
    let error = rename_tag_in_place_with(
        &archive,
        &utoc,
        &InPlaceTagRename {
            old_package_path: &tag_package,
            new_package_path: &other_group,
            tag_bytes: None,
            minimum_appended_index: None,
            redirect: true,
        },
    )
    .expect_err("a group change is refused");
    assert!(format!("{error}").contains("different group"), "{error}");
    drop(archive);
    assert_eq!(
        std::fs::read(&utoc).expect("TOC after"),
        before,
        "and nothing was written"
    );

    // The same move within the group is allowed, so the refusal is about
    // the group and not about the rename.
    let within_group = format!("/Game/Tags/Fixture/Elsewhere/renamed-{group}");
    let archive = IoStoreArchive::open(&utoc).expect("reopen");
    rename_tag_in_place_with(
        &archive,
        &utoc,
        &InPlaceTagRename {
            old_package_path: &tag_package,
            new_package_path: &within_group,
            tag_bytes: None,
            minimum_appended_index: None,
            redirect: true,
        },
    )
    .expect("a rename within the group is a plain move");
    drop(archive);
    remove_duplicate_fixture(&utoc);
}

/// A package outside the tag layout has no group to preserve, so the
/// wrapper cannot speak for it — in either direction. The general primitive
/// still can, which is why this refuses rather than falling back to it.
#[test]
fn a_package_outside_the_tag_layout_is_not_a_tag_rename() {
    let (utoc, _source, source_header, _uasset, _ubulk, _bulk) =
        duplicate_fixture("renamenontag", true, true);
    let tag_package = source_header.package_name();
    let archive = IoStoreArchive::open(&utoc).expect("open");

    for (old, new) in [
        ("/Game/Meshes/SM_Warthog", "/Game/Meshes/SM_Scorpion"),
        (tag_package.as_str(), "/Game/Meshes/SM_Scorpion"),
        ("/Game/Tags/Fixture/no-extension-here/", tag_package.as_str()),
    ] {
        let error = rename_tag_in_place_with(
            &archive,
            &utoc,
            &InPlaceTagRename {
                old_package_path: old,
                new_package_path: new,
                tag_bytes: None,
                minimum_appended_index: None,
                redirect: true,
            },
        )
        .expect_err("the wrapper refuses a non-tag path");
        // Refused on the path alone, before the container is consulted.
        assert!(format!("{error}").contains("/Game/Tags/"), "{error}");
    }
    drop(archive);
    remove_duplicate_fixture(&utoc);
}

/// Renaming a tag whose body was edited is one transaction, not a save
/// followed by a move. The body's length lives in the package header, so
/// the two have to move together or the chunk reads short.
#[test]
fn renaming_a_tag_installs_an_edited_body_in_the_same_transaction() {
    use crate::iostore::compat::{CE_CONTAINER_HEADER_VERSION, CE_TOC_VERSION};

    let (utoc, _source, source_header, _uasset, _ubulk, old_bulk) =
        duplicate_fixture("renametagbody", true, true);
    let tag_package = source_header.package_name();
    let group = tag_package.rsplit_once('-').expect("the fixture is a tag").1;
    let new_package = format!("/Game/Tags/Fixture/edited-{group}");
    let new_package = new_package.as_str();
    let new_body = vec![0x5au8; old_bulk.len() + 41];

    let serial_size_of = |archive: &IoStoreArchive, package: &str| -> i64 {
        let id = FPackageId::from_name(package);
        let index = archive
            .find_chunk(&make_chunk_id(id.0, 0, CHUNK_TYPE_EXPORT_BUNDLE_DATA))
            .expect("the package has an export bundle chunk");
        let bytes = archive.read_chunk(index).expect("read the bundle");
        let header = FZenPackageHeader::deserialize(
            &mut Cursor::new(&bytes),
            None,
            CE_TOC_VERSION,
            CE_CONTAINER_HEADER_VERSION,
            None,
        )
        .expect("the bundle parses");
        assert_eq!(header.bulk_data.len(), 1);
        header.bulk_data[0].serial_size
    };

    let archive = IoStoreArchive::open(&utoc).expect("open");
    let before = serial_size_of(&archive, &tag_package);
    rename_tag_in_place_with(
        &archive,
        &utoc,
        &InPlaceTagRename {
            old_package_path: &tag_package,
            new_package_path: new_package,
            tag_bytes: Some(&new_body),
            minimum_appended_index: None,
            redirect: true,
        },
    )
    .expect("rename and install the edited body");
    drop(archive);

    let reopened = IoStoreArchive::open(&utoc).expect("reopen");
    let new_id = FPackageId::from_name(new_package);
    let bulk = reopened
        .find_chunk(&make_chunk_id(new_id.0, 0, CHUNK_TYPE_BULK_DATA))
        .expect("the renamed tag has a bulk chunk");
    assert_eq!(
        reopened.read_chunk(bulk).expect("read the body"),
        new_body,
        "the edited body is what landed"
    );
    assert_ne!(before, new_body.len() as i64, "the length really changed");
    assert_eq!(
        serial_size_of(&reopened, new_package),
        new_body.len() as i64,
        "and the header says so"
    );
    // The path moved too, so this is a rename and not an overwrite.
    let moved_leaf = format!("{}.ubulk", split_package_path(new_package).1);
    assert!(
        reopened
            .entries()
            .iter()
            .any(|entry| entry.path.ends_with(&moved_leaf))
    );
    drop(reopened);
    remove_duplicate_fixture(&utoc);
}

#[test]
fn a_new_tag_with_a_malformed_path_or_redirect_is_refused_before_anything_is_written() {
    for (path, redirect) in [
        ("/Game/Tags/a/../b-biped", None),
        ("/Game/Tags/a//b-biped", None),
        ("/Game/Tags/a\\b-biped", None),
        ("/Game/Tags/a/b-biped", Some("")),
    ] {
        let pkg = NewPackage {
            template_uasset: &[],
            tag_bytes: &[],
            new_package_path: path,
            redirect_from: redirect,
            asset_reference: None,
            origin: WrapperOrigin::Template,
        };
        let mut w = OverrideContainerWriter::new("../../../");
        let error = add_new_package_to_writer(&mut w, &pkg).unwrap_err();
        assert!(error.to_string().contains("valid /Game/"), "{path:?}: {error}");
    }
}

#[test]
fn a_package_another_package_imports_is_seen_as_imported() {
    use crate::iostore::package::ue_types::FIoContainerId;
    let mut header = FIoContainerHeader::new(EIoContainerHeaderVersion::SoftPackageReferences, FIoContainerId(1));
    let (a, b, c) = (FPackageId(1), FPackageId(2), FPackageId(3));
    header.add_package(a, StoreEntry::default());
    header.add_package(b, StoreEntry { imported_packages: vec![a], ..Default::default() });
    header.add_package(c, StoreEntry::default());
    assert!(imported_by_another_package(&header, a));
    assert!(!imported_by_another_package(&header, c));
}

#[test]
fn a_tag_body_is_only_described_by_a_single_bulk_entry_at_offset_zero() {
    use crate::iostore::package::zen::{FBulkDataMapEntry, FZenPackageHeader};
    let entry = |serial_offset: i64| FBulkDataMapEntry { serial_offset, ..Default::default() };
    let mut header = FZenPackageHeader::default();
    assert!(set_sole_bulk_serial_size(&mut header, 9).is_err());
    header.bulk_data = vec![entry(0), entry(16)];
    assert!(set_sole_bulk_serial_size(&mut header, 9).is_err());
    header.bulk_data = vec![entry(4)];
    assert!(set_sole_bulk_serial_size(&mut header, 9).is_err());
    header.bulk_data = vec![entry(0)];
    set_sole_bulk_serial_size(&mut header, 9).unwrap();
    assert_eq!(header.bulk_data[0].serial_size, 9);
}

#[test]
fn a_container_holding_one_chunk_id_twice_is_refused() {
    let utoc = std::env::temp_dir().join(format!(
        "blamtags_duplicate_id_test-{}_P.utoc",
        std::process::id()
    ));
    let id = make_chunk_id(9, 0, CHUNK_TYPE_BULK_DATA);
    let mut writer = OverrideContainerWriter::new("../../../");
    writer.add_chunk(id, vec![1; 16]);
    writer.add_chunk(id, vec![2; 16]);
    let result = writer.write(&utoc);
    for extension in ["utoc", "ucas"] {
        let _ = std::fs::remove_file(utoc.with_extension(extension));
    }
    assert!(matches!(result, Err(IoStoreError::Package(_))));
}

#[test]
fn a_failed_rollback_keeps_the_error_that_caused_it() {
    // A path under a folder that doesn't exist, so putting the original
    // table of contents back fails as well.
    let utoc = std::env::temp_dir()
        .join(format!("blam-tags-missing-{}", std::process::id()))
        .join("missing")
        .join("x.utoc");
    let error = restore_original_toc(&utoc, b"original", IoStoreError::Package("the cause"))
        .unwrap_err();
    match error {
        IoStoreError::RollbackFailed { cause, .. } => {
            assert!(matches!(*cause, IoStoreError::Package("the cause")));
        }
        other => panic!("expected RollbackFailed, got {other}"),
    }
}


#[test]
fn a_move_to_or_from_the_content_root_and_a_lowercase_root_resolve_to_the_right_folder() {
    assert_eq!(
        rename_entry_path("Meteorite/Content/Tags/a/x.uasset", "/Game/Tags/a/x", "/Game/x").unwrap(),
        "Meteorite/Content/x.uasset"
    );
    assert_eq!(
        rename_entry_path("Meteorite/Content/x.uasset", "/Game/x", "/Game/Tags/b/x").unwrap(),
        "Meteorite/Content/Tags/b/x.uasset"
    );
    assert_eq!(
        rename_entry_path("Meteorite/Content/Tags/a/x.uasset", "/Game/Tags/a/x", "/game/Tags/b/x").unwrap(),
        "Meteorite/Content/Tags/b/x.uasset"
    );
    assert_eq!(content_relative("/Gamer/x"), "Gamer/x");
}

#[test]
fn a_folder_move_whose_tail_only_matches_part_of_a_folder_name_is_refused() {
    assert!(
        rename_entry_path("Meteorite/Content/MyTags/ai/x.uasset", "/Game/Tags/ai/x", "/Game/Tags/b/x")
            .is_err()
    );
}

#[test]
fn a_folder_move_keeps_the_containers_spelling_of_the_folders_it_shares() {
    assert_eq!(
        rename_entry_path(
            "Meteorite/Content/Tags/objects/Characters/Marine/x.uasset",
            "/Game/Tags/objects/characters/marine/x",
            "/Game/Tags/objects/characters/elite/x",
        )
        .unwrap(),
        "Meteorite/Content/Tags/objects/Characters/elite/x.uasset"
    );
}

#[test]
fn a_folder_move_whose_tail_cut_lands_inside_a_character_is_refused_not_a_panic() {
    // The one-byte tail `x` puts the cut in the middle of the two-byte `é`.
    assert!(rename_entry_path("Aé/Mesh.uasset", "/Game/x/Mesh", "/Game/y/Mesh").is_err());
}


#[test]
fn a_bulk_chunk_built_with_a_nonzero_index_is_the_one_read_bulk_for_finds() {
    let package_id = 0x0bad_cafe_1234_5678u64;
    let bulk_id = make_chunk_id(package_id, 3, CHUNK_TYPE_BULK_DATA);
    // UE stores the index in network order.
    assert_eq!(&bulk_id.0[8..10], &[0, 3]);

    let utoc = std::env::temp_dir().join(format!(
        "blamtags_bulk_index_test-{}_P.utoc",
        std::process::id()
    ));
    let mut writer = OverrideContainerWriter::new("../../../");
    writer.add_chunk(
        make_chunk_id(package_id, 0, CHUNK_TYPE_EXPORT_BUNDLE_DATA),
        vec![1; 64],
    );
    writer.add_chunk(bulk_id, vec![7; 64]);
    writer.write(&utoc).expect("write container");
    let archive = IoStoreArchive::open(&utoc).expect("open container");
    let package = archive
        .find_chunk(&make_chunk_id(package_id, 0, CHUNK_TYPE_EXPORT_BUNDLE_DATA))
        .expect("package chunk");
    let bulk = archive.read_bulk_for(package, 3);
    drop(archive);
    for extension in ["utoc", "ucas"] {
        let _ = std::fs::remove_file(utoc.with_extension(extension));
    }
    assert_eq!(bulk.expect("bulk chunk"), vec![7; 64]);
}
