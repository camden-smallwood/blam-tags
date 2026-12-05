use super::*;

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
