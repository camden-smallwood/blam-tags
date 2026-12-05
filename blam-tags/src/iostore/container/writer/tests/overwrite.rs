use super::*;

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
    let saved = container_header.store_entry(package_id).expect("store entry");
    assert_eq!(
        *saved,
        installed_store_entry(&edited_store, Some(saved))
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
        header.store_entry(package_id).expect("entry").shader_map_hashes.len()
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
    overwrite_chunks_in_place(&utoc, &[(id1, new_bytes.clone())]).unwrap();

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

/// An overwrite resolved against a handle on an older copy of the TOC is
/// refused before anything is appended: the index it carries may name a
/// different chunk in the file as it is now.
#[test]
fn an_overwrite_through_a_stale_handle_is_refused_and_writes_nothing() {
    use crate::iostore::IoStoreArchive;
    let utoc = two_chunk_container("stale-handle");
    let archive = IoStoreArchive::open(&utoc).unwrap();
    // Something else rewrites the container after the handle was opened.
    overwrite_chunks_in_place(&utoc, &[(two_chunk_package(), vec![0xDD; 10])]).unwrap();
    let toc_now = std::fs::read(&utoc).unwrap();
    let ucas_now = std::fs::metadata(utoc.with_extension("ucas")).unwrap().len();

    let refused = overwrite_chunks_with_handle(&archive, &utoc, &[(two_chunk_bulk(), vec![0xCC; 8])]);
    assert!(matches!(refused, Err(IoStoreError::Package(message)) if message.contains("stale")));
    assert_eq!(std::fs::read(&utoc).unwrap(), toc_now);
    assert_eq!(std::fs::metadata(utoc.with_extension("ucas")).unwrap().len(), ucas_now);

    let fresh = IoStoreArchive::open(&utoc).unwrap();
    overwrite_chunks_with_handle(&fresh, &utoc, &[(two_chunk_bulk(), vec![0xCC; 8])]).expect("a fresh handle writes");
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
    let id0 = two_chunk_package();
    let id1 = two_chunk_bulk();
    let mut w = OverrideContainerWriter::new("../../../");
    w.add_chunk(id0, vec![0xAA; 100]);
    w.add_chunk(id1, vec![0xBB; 200]);
    w.write(&utoc).unwrap();
    utoc
}

/// The first chunk of [`two_chunk_container`].
fn two_chunk_package() -> FIoChunkId {
    make_chunk_id(0x2222, 0, CHUNK_TYPE_EXPORT_BUNDLE_DATA)
}

/// The second chunk of [`two_chunk_container`].
fn two_chunk_bulk() -> FIoChunkId {
    make_chunk_id(0x2222, 0, CHUNK_TYPE_BULK_DATA)
}

/// An overwrite names its chunk by id and is resolved against the TOC on disk
/// when it is written. Here the container is rewritten after the plan was
/// made, so the chunk sits at another index: the bytes still land on that
/// chunk, not on whatever now occupies its old slot.
#[test]
fn an_overwrite_follows_its_chunk_id_when_the_chunk_moves_on_disk() {
    use crate::iostore::IoStoreArchive;
    let utoc = two_chunk_container("moved-id");
    let planned = IoStoreArchive::open(&utoc).unwrap();
    let target = planned.chunk_id(1).unwrap();
    drop(planned);

    // Rewrite the container with the two chunks in the other order.
    let mut swapped = OverrideContainerWriter::new("../../../");
    swapped.add_chunk(two_chunk_bulk(), vec![0xBB; 200]);
    swapped.add_chunk(two_chunk_package(), vec![0xAA; 100]);
    swapped.write(&utoc).unwrap();

    overwrite_chunks_in_place(&utoc, &[(target, vec![0xCC; 8])]).unwrap();

    let reopened = IoStoreArchive::open(&utoc).unwrap();
    assert_eq!(reopened.chunk_id(0).unwrap(), target, "the fixture did not move the chunk");
    assert_eq!(reopened.read_chunk(0).unwrap(), vec![0xCC; 8], "the moved chunk was not rewritten");
    assert_eq!(reopened.read_chunk(1).unwrap(), vec![0xAA; 100], "the chunk now at the old index was overwritten");
    drop(reopened);
    for extension in ["utoc", "ucas", "pak"] {
        let _ = std::fs::remove_file(utoc.with_extension(extension));
    }
}

/// An id the container no longer holds (or never did) is refused before
/// anything is appended.
#[test]
fn an_overwrite_of_a_chunk_the_container_does_not_hold_is_refused_and_writes_nothing() {
    let utoc = two_chunk_container("absent-id");
    let toc_before = std::fs::read(&utoc).unwrap();
    let ucas_before = std::fs::metadata(utoc.with_extension("ucas")).unwrap().len();

    let absent = make_chunk_id(0x9999, 0, CHUNK_TYPE_BULK_DATA);
    let refused = overwrite_chunks_in_place(&utoc, &[(two_chunk_bulk(), vec![1]), (absent, vec![2])]);

    assert!(matches!(refused, Err(IoStoreError::Package(message)) if message.contains("not in the container")));
    assert_eq!(std::fs::read(&utoc).unwrap(), toc_before);
    assert_eq!(std::fs::metadata(utoc.with_extension("ucas")).unwrap().len(), ucas_before);
    for extension in ["utoc", "ucas", "pak"] {
        let _ = std::fs::remove_file(utoc.with_extension(extension));
    }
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

        let outcome = overwrite_chunks_in_place(&utoc, &[(two_chunk_bulk(), vec![0xCC; 8])]);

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

    assert!(overwrite_chunks_in_place(&utoc, &[(two_chunk_bulk(), vec![0xCC; 8])]).is_err());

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

        let outcome = overwrite_chunks_in_place(&utoc, &[(two_chunk_bulk(), vec![0xCC; 8])]);

        assert!(outcome.is_err(), "a {what} container was overwritten in place");
        let _ = std::fs::remove_file(&utoc);
        let _ = std::fs::remove_file(utoc.with_extension("ucas"));
    }
}

/// A TOC carrying a perfect-hash table and an overflow list — the shape a
/// game container has and an override container never does. Built directly,
/// because nothing in this module writes one.
fn synthetic_toc_with_seeds() -> Toc {
    let mut sections = TocSections::new(0x2222, 65536);
    sections.chunk_ids = vec![
        make_chunk_id(0x2222, 0, CHUNK_TYPE_EXPORT_BUNDLE_DATA),
        make_chunk_id(0x2222, 0, CHUNK_TYPE_BULK_DATA),
    ];
    sections.offset_lengths = vec![[0u8; 10], [0u8; 10]];
    sections.perfect_hash_seeds = vec![9, 8, 7, 6];
    sections.overflow = 1i32.to_le_bytes().to_vec();
    sections.blocks = vec![[1u8; 12], [2u8; 12]];
    sections.metas = vec![[0u8; TOC_META_SIZE], [0u8; TOC_META_SIZE]];
    Toc::parse(sections.to_bytes().expect("serialize")).expect("parse")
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

/// Every injected failure in a chunk overwrite puts the original `.utoc` back:
/// the overwrite runs the same commit ladder as duplicate, delete and rename,
/// and used to have no rollback at all.
#[test]
fn a_chunk_overwrite_rolls_back_the_utoc_after_each_injected_failure_point() {
    use crate::iostore::IoStoreArchive;
    let utoc = two_chunk_container("overwrite-rollback");
    let original_toc = std::fs::read(&utoc).unwrap();
    for failure in [
        DuplicateFailurePoint::AfterAppend,
        DuplicateFailurePoint::AfterTocWrite,
        DuplicateFailurePoint::BeforeValidation,
    ] {
        let outcome = overwrite_chunks_in_place_with_failure_for_test(
            &utoc,
            &[(two_chunk_bulk(), vec![0xCC; 300])],
            failure,
        );
        assert!(outcome.is_err(), "{failure:?} was not reported");
        assert_eq!(std::fs::read(&utoc).unwrap(), original_toc, "{failure:?} left a new TOC installed");
        let reopened = IoStoreArchive::open(&utoc).unwrap();
        assert_eq!(reopened.read_chunk(1).unwrap(), vec![0xBB; 200], "{failure:?}");
    }
    // The disagreeing case: with no failure injected, the same overwrite lands.
    overwrite_chunks_in_place(&utoc, &[(two_chunk_bulk(), vec![0xCC; 300])]).unwrap();
    assert_ne!(std::fs::read(&utoc).unwrap(), original_toc);
    assert_eq!(IoStoreArchive::open(&utoc).unwrap().read_chunk(1).unwrap(), vec![0xCC; 300]);
    for extension in ["utoc", "ucas", "pak"] {
        let _ = std::fs::remove_file(utoc.with_extension(extension));
    }
}

/// The package overwrite (chunk plus package-store header) rolls back at every
/// injected failure point, leaving the original package and store entry.
#[test]
fn a_package_overwrite_rolls_back_the_utoc_after_each_injected_failure_point() {
    use crate::iostore::IoStoreArchive;
    use crate::iostore::compat::{CE_CONTAINER_HEADER_VERSION as HV, CE_TOC_VERSION as CV};
    use crate::iostore::package::builder::{read_payloads, write_package};

    let original = include_bytes!("../../../../../tests/fixtures/ce/text.uasset").to_vec();
    let header = FZenPackageHeader::deserialize(&mut Cursor::new(&original), None, CV, HV, None)
        .expect("parse fixture package");
    let payloads = read_payloads(&header, &original).expect("read fixture payloads");
    let (_, original_store) = write_package(&header, &payloads, HV).expect("rebuild original");
    let package_id = FPackageId::from_name(&header.package_name());
    let utoc = std::env::temp_dir().join(format!(
        "blamtags_package_rollback_{}.utoc",
        std::process::id()
    ));
    let mut writer = OverrideContainerWriter::new("../../../");
    writer.add_package(
        make_chunk_id(package_id.0, 0, CHUNK_TYPE_EXPORT_BUNDLE_DATA),
        original.clone(),
        package_id,
        original_store,
    );
    writer.write(&utoc).expect("write fixture");
    let original_toc = std::fs::read(&utoc).unwrap();

    let mut archive = IoStoreArchive::open(&utoc).expect("open fixture");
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
    let replacement = [PackageReplacement {
        uasset_path: &package_path,
        rebuilt_bytes: &edited,
        store: &edited_store,
    }];
    for failure in [
        DuplicateFailurePoint::AfterAppend,
        DuplicateFailurePoint::AfterTocWrite,
        DuplicateFailurePoint::BeforeValidation,
    ] {
        let outcome =
            overwrite_packages_in_place_with_failure_for_test(&archive, &utoc, &replacement, failure);
        assert!(outcome.is_err(), "{failure:?} was not reported");
        assert_eq!(std::fs::read(&utoc).unwrap(), original_toc, "{failure:?} left a new TOC installed");
        let reopened = IoStoreArchive::open(&utoc).unwrap();
        assert_eq!(reopened.read_chunk(0).unwrap(), original, "{failure:?}");
    }
    drop(archive);
    for extension in ["utoc", "ucas", "pak"] {
        let _ = std::fs::remove_file(utoc.with_extension(extension));
    }
}
