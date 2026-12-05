use super::*;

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
    delete_tag_in_place_with(&archive, &utoc, &delete_request(Some(before.entry_count())))
        .expect("delete the duplicate");

    let saved = parse_toc(&std::fs::read(&utoc).expect("saved TOC")).expect("parse saved TOC");
    assert_eq!(
        saved.entry_count(), after_duplicate.entry_count(),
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
            saved.container_id(),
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
            .chunk_ids()
            .position(|existing| existing == *id)
            .expect("duplicate chunk is present") as u32
    })
    .collect();

    let archive = IoStoreArchive::open(&utoc).expect("open duplicated fixture");
    delete_tag_in_place_with(&archive, &utoc, &delete_request(Some(before.entry_count())))
        .expect("delete the duplicate");

    let saved_bytes = std::fs::read(&utoc).expect("saved TOC");
    let saved = parse_toc(&saved_bytes).expect("parse saved TOC");
    assert_eq!(
        saved_bytes[24..28],
        duplicated_bytes[24..28],
        "the header's chunk count is unchanged"
    );
    for (index, id) in duplicated.chunk_ids().enumerate() {
        if retired.contains(&(index as u32)) {
            assert_eq!(FIoChunkId(saved.chunk_id_slots()[index]), retire_chunk_id(id));
            assert_eq!(saved.offset_length_slots()[index], [0; 10]);
            assert_eq!(saved.meta_slots()[index], [0; TOC_META_SIZE]);
        } else {
            assert_eq!(FIoChunkId(saved.chunk_id_slots()[index]), id, "chunk {index} moved or changed");
        }
    }
    assert_eq!(
        &saved.block_slots()[..duplicated.block_slots().len()],
        duplicated.block_slots(),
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
            minimum_appended_index: Some(before.entry_count()),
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
    assert_eq!(saved.directory_index().len(), 0);
    assert!(
        reopened
            .find_chunk(&make_chunk_id(
                saved.container_id(),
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
    delete_tag_in_place_with(&archive, &utoc, &delete_request(Some(before.entry_count())))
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
    delete_tag_in_place_with(&reopened, &utoc, &delete_request(Some(before.entry_count())))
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
        minimum_appended_index: Some(before.entry_count()),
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
                &delete_request(Some(before.entry_count())),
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
