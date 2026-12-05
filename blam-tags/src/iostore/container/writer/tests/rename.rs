use super::*;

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
    // A chunk whose file is not the package's leaf has to be refused rather
    // than guessed at. (The leaf check refuses this one, before any folder
    // is looked at; the folder guard has its own test below.)
    assert!(
        rename_entry_path(
            "Meteorite/Content/Elsewhere/Other.uasset",
            "/Game/Vehicles/SM_Warthog",
            "/Game/Vehicles/SM_Scorpion"
        )
        .is_err()
    );
}

/// A folder move refuses a chunk whose leaf matches but whose folder is not
/// the one the package path names. The leaf check passes in each case, so
/// only the folder guard can refuse them.
#[test]
fn a_folder_move_refuses_a_chunk_outside_the_named_folder() {
    let refusal = |entry: &str, old: &str, new: &str| {
        rename_entry_path(entry, old, new)
            .expect_err("a chunk outside its package's folder must be refused")
            .to_string()
    };
    let wrong_folder = refusal(
        "Meteorite/Content/Elsewhere/SM_Warthog.uasset",
        "/Game/Vehicles/SM_Warthog",
        "/Game/Props/SM_Warthog",
    );
    assert!(wrong_folder.contains("not under the folder its path names"), "{wrong_folder}");
    // `MyTags/ai` ends in `Tags/ai` but is not under `Tags`.
    let suffix_only = refusal(
        "Meteorite/Content/MyTags/ai/squad.uasset",
        "/Game/Tags/ai/squad",
        "/Game/Tags/other/squad",
    );
    assert!(suffix_only.contains("not under the folder its path names"), "{suffix_only}");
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
    let store_before = container_header_of(&archive)
        .store_entry(old_id)
        .cloned()
        .expect("the fixture's store entry");
    rename_package_in_place_with(&archive, &utoc, &rename_request(&old_package, new_package))
        .expect("rename");
    drop(archive);

    let reopened = IoStoreArchive::open(&utoc).expect("reopen");
    // One new slot per member; the old ones stay put, retired.
    assert_eq!(reopened.chunk_count(), original.entry_count() + 2);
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
    assert_eq!(container.store_entry(new_id), Some(&store_before), "the entry did not move intact");
    assert!(!container.contains_package(old_id));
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
        let mut w = OverrideContainerWriter::new();
        let error = add_new_package_to_writer(&mut w, &pkg).unwrap_err();
        assert!(error.to_string().contains("valid /Game/"), "{path:?}: {error}");
    }
}

#[test]
fn a_package_another_package_imports_is_seen_as_imported() {
    use crate::iostore::package::ue_types::FIoContainerId;
    let mut header = FIoContainerHeader::new(EIoContainerHeaderVersion::SoftPackageReferences, FIoContainerId(1));
    let (a, b, c) = (FPackageId(1), FPackageId(2), FPackageId(3));
    header.insert_package(a, StoreEntry::default()).unwrap();
    header.insert_package(b, StoreEntry { imported_packages: vec![a], ..Default::default() }).unwrap();
    header.insert_package(c, StoreEntry::default()).unwrap();
    assert_eq!(header.importers_of(a).collect::<Vec<_>>(), [b]);
    assert_eq!(header.importers_of(c).count(), 0);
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
    let mut writer = OverrideContainerWriter::new();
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

/// A rename that carries a rebuilt export bundle installs the rebuilt
/// package's imports, not the old entry's: an import the edit added must be
/// declared in the store or the game cannot resolve it. The shader map hashes,
/// which a UE 5.5 package does not carry, come across from the old entry.
#[test]
fn renaming_with_a_rebuilt_bundle_declares_its_imports() {
    use crate::iostore::compat::{CE_CONTAINER_HEADER_VERSION, CE_TOC_VERSION};
    use crate::iostore::package::builder::{read_payloads, write_package};

    let (utoc, source_uasset, source_header, _, _, _) = duplicate_fixture("rename-rebuilt", true, true);
    let old_package = source_header.package_name();
    let new_package = "/Game/Tags/Fixture/rebuilt-leading-empty";
    let added_name = "/Game/Tags/Fixture/newly-imported";
    let added_import = FPackageId::from_name(added_name);

    let mut rebuilt_header = FZenPackageHeader::deserialize(
        &mut Cursor::new(&source_uasset),
        None,
        CE_TOC_VERSION,
        CE_CONTAINER_HEADER_VERSION,
        None,
    )
    .expect("parse the source");
    let payloads = read_payloads(&rebuilt_header, &source_uasset).expect("payloads");
    // A 5.5 package declares its imports by name; the ids derive from them.
    rebuilt_header.imported_package_names.push(added_name.to_string());
    rebuilt_header.imported_packages.push(added_import);
    let (rebuilt, _) = write_package(&rebuilt_header, &payloads, CE_CONTAINER_HEADER_VERSION)
        .expect("rebuild with an extra import");

    let archive = IoStoreArchive::open(&utoc).expect("open fixture");
    let before = container_header_of(&archive)
        .store_entry(FPackageId::from_name(&old_package))
        .cloned()
        .expect("the fixture's entry");
    assert!(!before.imported_packages.contains(&added_import));
    rename_package_in_place_with(
        &archive,
        &utoc,
        &InPlacePackageRename {
            replacement_export_bundle: Some(&rebuilt),
            ..rename_request(&old_package, new_package)
        },
    )
    .expect("rename with a rebuilt bundle");
    drop(archive);

    let reopened = IoStoreArchive::open(&utoc).expect("reopen");
    let saved = container_header_of(&reopened)
        .store_entry(FPackageId::from_name(new_package))
        .cloned()
        .expect("the renamed entry");
    drop(reopened);
    assert_eq!(saved.imported_packages, rebuilt_header.imported_packages);
    assert!(saved.imported_packages.contains(&added_import), "the added import was not declared");
    assert_eq!(saved.shader_map_hashes, before.shader_map_hashes);
    for extension in ["utoc", "ucas", "pak"] {
        let _ = std::fs::remove_file(utoc.with_extension(extension));
    }
}
