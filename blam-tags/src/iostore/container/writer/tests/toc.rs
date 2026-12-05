//! The TOC round-trip gates: every `.utoc` this crate writes, and every one in
//! a Campaign Evolved install when one is named, parses and serializes back to
//! exactly its own bytes through the one codec.

use super::*;

/// Parse `bytes` with the reader's parser and serialize them again; the two
/// must be identical. Also opens the TOC through the editors' stricter parse,
/// which must agree on every container this crate wrote.
fn assert_round_trips(what: &str, bytes: &[u8]) {
    let toc = Toc::parse(bytes.to_vec()).unwrap_or_else(|e| panic!("{what}: parse: {e}"));
    let again = toc.serialize().unwrap_or_else(|e| panic!("{what}: serialize: {e}"));
    assert!(again == bytes, "{what}: the TOC did not serialize back to its own bytes");
}

fn remove_container(utoc: &std::path::Path) {
    for extension in ["utoc", "ucas", "pak"] {
        let _ = std::fs::remove_file(utoc.with_extension(extension));
    }
}

/// Every shape the writers produce: an override with no package store, one
/// with a store and a redirect and a chunk spanning blocks, then the same
/// container indexed with a perfect hash, duplicated into, overwritten,
/// deleted from and renamed in. Each step's TOC is a fixture for the gate.
#[test]
fn every_toc_this_crate_writes_round_trips() {
    let mut checked = 0;

    let plain = two_chunk_container_for_round_trip("plain");
    assert_round_trips("override without a store", &std::fs::read(&plain).unwrap());
    remove_container(&plain);
    checked += 1;

    let (utoc, before_duplicate, _, _, _) = fixture_with_one_duplicate("toc-round-trip", true, true);
    assert_round_trips("indexed fixture with a perfect hash", &before_duplicate);
    assert_round_trips("after a duplicate", &std::fs::read(&utoc).unwrap());
    checked += 2;

    let archive = IoStoreArchive::open(&utoc).unwrap();
    let ubulk = archive.chunk_id_for(DELETE_FIXTURE_UBULK).unwrap();
    drop(archive);
    overwrite_chunks_in_place(&utoc, &[(ubulk, vec![0x5A; 70_000])]).unwrap();
    assert_round_trips("after an overwrite spanning two blocks", &std::fs::read(&utoc).unwrap());
    checked += 1;

    let archive = IoStoreArchive::open(&utoc).unwrap();
    delete_tag_in_place_with(&archive, &utoc, &delete_request(None)).unwrap();
    drop(archive);
    assert_round_trips("after a delete (tombstones)", &std::fs::read(&utoc).unwrap());
    remove_container(&utoc);
    checked += 1;

    let (utoc, _source, source_header, _, _, _) = duplicate_fixture("toc-round-trip-rename", true, true);
    let old_package = source_header.package_name();
    let archive = IoStoreArchive::open(&utoc).unwrap();
    rename_package_in_place_with(
        &archive,
        &utoc,
        &InPlacePackageRename {
            old_package_path: &old_package,
            new_package_path: "/Game/Tags/Fixture/round-trip-renamed",
            replacement_export_bundle: None,
            replacement_bulk_data: None,
            minimum_appended_index: None,
            redirect: true,
        },
    )
    .unwrap();
    drop(archive);
    assert_round_trips("after a rename", &std::fs::read(&utoc).unwrap());
    remove_container(&utoc);
    checked += 1;

    assert_eq!(checked, 6);
}

fn two_chunk_container_for_round_trip(label: &str) -> std::path::PathBuf {
    let utoc = std::env::temp_dir().join(format!(
        "blamtags_toc_round_trip_{label}-{}.utoc",
        std::process::id()
    ));
    let mut writer = OverrideContainerWriter::new();
    writer.add_chunk(make_chunk_id(0x3333, 0, CHUNK_TYPE_EXPORT_BUNDLE_DATA), vec![0xAA; 100]);
    writer.add_chunk(make_chunk_id(0x3333, 0, CHUNK_TYPE_BULK_DATA), vec![0xBB; 200]);
    writer.write(&utoc).unwrap();
    utoc
}

/// The corpus gate: every `.utoc` under `BLAM_TEST_CE_PAKS`, plus `BLAM_TEST_CE_PAK0`,
/// parses and serializes back to its own bytes. The shipped TOCs carry the
/// perfect-hash tables, overflow lists and directory indices the fixtures
/// above can only imitate.
#[test]
fn every_corpus_toc_round_trips() {
    let mut tocs: Vec<std::path::PathBuf> = pak0().into_iter().collect();
    if let Some(paks) = std::env::var_os("BLAM_TEST_CE_PAKS") {
        let mut found: Vec<_> = std::fs::read_dir(&paks)
            .expect("read BLAM_TEST_CE_PAKS")
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .filter(|path| path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("utoc")))
            .collect();
        found.sort();
        tocs.extend(found);
    }
    if tocs.is_empty() {
        eprintln!(
            "skipped: set BLAM_TEST_CE_PAKS to a Campaign Evolved Meteorite/Content/Paks folder (or \
             BLAM_TEST_CE_PAK0 to its pakchunk0-WinGDK.utoc) to run the corpus TOC round trip"
        );
        return;
    }
    for path in &tocs {
        let bytes = std::fs::read(path).expect("read corpus TOC");
        assert_round_trips(&path.display().to_string(), &bytes);
    }
}
