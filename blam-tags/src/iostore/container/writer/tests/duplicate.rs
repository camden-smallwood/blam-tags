use super::*;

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
    assert!(!original.perfect_hash_seeds().is_empty());
    assert!(saved.perfect_hash_seeds().is_empty());
    assert!(saved.overflow_bytes().is_empty());
    assert_eq!(
        &saved.block_slots()[..original.block_slots().len()],
        original.block_slots(),
        "existing compression blocks are preserved"
    );
    assert_eq!(
        &saved.meta_slots()[..original.meta_slots().len() - 1],
        &original.meta_slots()[..original.meta_slots().len() - 1],
        "unchanged chunk metadata is preserved"
    );
    assert_eq!(
        &saved.offset_length_slots()[..original.offset_length_slots().len() - 1],
        &original.offset_length_slots()[..original.offset_length_slots().len() - 1],
        "unchanged chunk offsets are preserved"
    );
    assert_eq!(saved.compression_methods_raw(), original.compression_methods_raw());
    assert_eq!(
        &saved.chunk_id_slots()[..original.entry_count() as usize],
        original.chunk_id_slots()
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
            saved.container_id(),
            0,
            CHUNK_TYPE_CONTAINER_HEADER,
        ))
        .expect("updated ContainerHeader");
    let container_header = FIoContainerHeader::deserialize(
        &mut Cursor::new(reopened.read_chunk(header_index).unwrap()),
        None,
    )
    .expect("parse updated ContainerHeader");
    // The entry the duplicate installed, not only its presence: its imports
    // are the ones the new package's own header declares.
    let new_bundle = reopened
        .find_chunk(&make_chunk_id(new_package_id.0, 0, CHUNK_TYPE_EXPORT_BUNDLE_DATA))
        .expect("new package chunk");
    let new_header = FZenPackageHeader::deserialize(
        &mut Cursor::new(reopened.read_chunk(new_bundle).unwrap()),
        None,
        crate::iostore::compat::CE_TOC_VERSION,
        crate::iostore::compat::CE_CONTAINER_HEADER_VERSION,
        None,
    )
    .expect("parse the new package");
    let entry = container_header.store_entry(new_package_id).expect("the new package's store entry");
    assert_eq!(entry.imported_packages, new_header.imported_packages);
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
    assert_eq!(saved.entry_count(), 5);
    assert!(
        saved
            .chunk_ids()
            .any(|id| id.chunk_type() == CHUNK_TYPE_CONTAINER_HEADER)
    );
    assert!(toc_overflow_contains(saved.overflow_bytes(), 2));
    assert!(toc_overflow_contains(saved.overflow_bytes(), 3));
    assert!(toc_overflow_contains(saved.overflow_bytes(), 4));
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
    for (package, uasset, ubulk, refusal) in [
        (
            "/Game/Tags/Fixture/../clone-reject",
            valid_uasset,
            valid_ubulk,
            "invalid destination package path",
        ),
        (
            "/Game//Tags/Fixture/clone-reject",
            valid_uasset,
            valid_ubulk,
            "invalid destination package path",
        ),
        (
            "/Game/Tags/Fixture/clone-reject",
            "/Meteorite/Content/Tags/Fixture/clone-reject.uasset",
            valid_ubulk,
            "invalid destination asset path",
        ),
        (
            "/Game/Tags/Fixture/clone-reject",
            "Meteorite\\Content\\Tags\\Fixture\\clone-reject.uasset",
            valid_ubulk,
            "invalid destination asset path",
        ),
        (
            valid_package,
            "Meteorite/Content/Tags/Fixture/other.uasset",
            "Meteorite/Content/Tags/Fixture/other.ubulk",
            "destination package and asset leaves do not match",
        ),
        (
            valid_package,
            "Other/clone-reject.uasset",
            "Other/clone-reject.ubulk",
            "destination asset path does not match package path",
        ),
    ] {
        let invalid = InPlaceTagDuplicate {
            source_uasset: &source_uasset,
            tag_bytes: &[1, 2, 3],
            destination_package_path: package,
            destination_uasset_path: uasset,
            destination_ubulk_path: ubulk,
        };
        assert_eq!(
            refusal_message(duplicate_tag_in_place_with(&archive, &utoc, &invalid)),
            refusal,
            "{package} / {uasset}"
        );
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
    assert_eq!(
        refusal_message(duplicate_tag_in_place_with(&archive, &utoc, &stale_request)),
        STALE_HANDLE
    );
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
    assert_eq!(
        refusal_message(duplicate_tag_in_place_with(&repeated, &utoc, &stale_request)),
        "destination chunk id already exists"
    );
    assert_eq!(std::fs::read(&utoc).unwrap(), after_first);
    assert_eq!(
        std::fs::metadata(utoc.with_extension("ucas"))
            .unwrap()
            .len(),
        after_first_ucas
    );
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
        // Each refusal is the source's own, not the target's.
        match duplicate_tag_in_place_with(&archive, &utoc, &request) {
            Err(IoStoreError::Package(message)) => {
                assert!(message.contains("source"), "{message}")
            }
            Err(IoStoreError::PackageCause { what, .. }) => {
                assert_eq!(what, "failed to parse source .uasset")
            }
            other => panic!("expected a malformed-source refusal, got {other:?}"),
        }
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
    // No handle can be opened on it, so the editors never see one; a handle
    // opened before the flag was set is refused as stale. The flag itself is
    // what the parse above tests.
    assert!(matches!(IoStoreArchive::open(&utoc), Err(IoStoreError::Encrypted)));
    assert_eq!(
        refusal_message(duplicate_tag_in_place_with(&archive, &utoc, &valid_request)),
        STALE_HANDLE
    );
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
    // The old handle no longer describes the file; the signed flag is what
    // the editable parse above refuses.
    assert_eq!(
        refusal_message(duplicate_tag_in_place_with(&archive, &utoc, &valid_request)),
        STALE_HANDLE
    );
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
    assert!(matches!(
        IoStoreArchive::open(&utoc),
        Err(IoStoreError::MultiPartition(2))
    ));
    assert_eq!(
        refusal_message(duplicate_tag_in_place_with(&archive, &utoc, &valid_request)),
        STALE_HANDLE
    );
    assert_eq!(std::fs::read(&utoc).unwrap(), multipart);
    assert_eq!(
        std::fs::metadata(utoc.with_extension("ucas"))
            .unwrap()
            .len(),
        original_ucas_len
    );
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
    assert_eq!(saved.partition_size(), finite_partition_size);
    assert_eq!(&saved.bytes()[88..96], &original_toc[88..96]);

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
    assert_eq!(
        refusal_message(duplicate_tag_in_place_with(&archive, &utoc, &request)),
        "appended UCAS data exceeds the partition size"
    );
    assert_eq!(std::fs::read(&utoc).unwrap(), original_toc);
    assert_eq!(
        std::fs::metadata(utoc.with_extension("ucas"))
            .unwrap()
            .len(),
        old_ucas_len
    );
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
}

/// A name a package was renamed away from keeps a redirect to where it went.
/// A new package stored under that name would never be reached (the loader
/// follows the redirect first), so duplicating into it is refused and the
/// container is left as it was.
#[test]
fn duplicating_into_a_name_a_redirect_still_claims_is_refused() {
    let (utoc, source_uasset, source_header, _, _, _) = duplicate_fixture("redirect-source", true, true);
    let old_package = source_header.package_name();
    let relative = old_package.strip_prefix("/Game/").expect("fixture under /Game/").to_string();
    let archive = IoStoreArchive::open(&utoc).expect("open fixture");
    rename_package_in_place_with(
        &archive,
        &utoc,
        &InPlacePackageRename {
            old_package_path: &old_package,
            new_package_path: "/Game/Tags/Fixture/moved-away",
            replacement_export_bundle: None,
            replacement_bulk_data: None,
            minimum_appended_index: None,
            redirect: true,
        },
    )
    .expect("rename away, leaving a redirect");
    drop(archive);
    let toc_before = std::fs::read(&utoc).unwrap();

    let archive = IoStoreArchive::open(&utoc).expect("reopen");
    let refused = duplicate_tag_in_place_with(
        &archive,
        &utoc,
        &InPlaceTagDuplicate {
            source_uasset: &source_uasset,
            tag_bytes: &[7; 9],
            destination_package_path: &old_package,
            destination_uasset_path: &format!("Meteorite/Content/{relative}.uasset"),
            destination_ubulk_path: &format!("Meteorite/Content/{relative}.ubulk"),
        },
    );
    drop(archive);

    assert!(
        matches!(&refused, Err(IoStoreError::PackageCause { cause, .. }) if cause.contains("source of a redirect")),
        "{refused:?}"
    );
    assert_eq!(std::fs::read(&utoc).unwrap(), toc_before, "a refused duplicate changed the TOC");
}
