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

mod rename;
mod delete;
mod duplicate;
mod overwrite;
mod override_container;

/// Campaign Evolved's `pakchunk0-WinGDK.utoc`, named by `BLAM_TEST_CE_PAK0`.
fn pak0() -> Option<std::path::PathBuf> {

    std::env::var_os("BLAM_TEST_CE_PAK0").map(std::path::PathBuf::from)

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
