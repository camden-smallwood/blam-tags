//! Corruption tests: feed deliberately malformed tag bytes to
//! [`TagFile::read_from_bytes`] and check that damage to the main stream
//! produces a specific [`TagReadError`], while damage after it is preserved.
//!
//! Strategy: build a minimal valid tag in memory from the
//! `stereo_system` schema (the smallest definition in the tree —
//! single block, single struct, single 32-bit integer field), serialize it, then
//! mutate specific bytes per test.

mod common;

use blam_tags::{TagFile, TagReadError};

fn schema() -> std::path::PathBuf {
    common::definitions("halo3_mcc").join("stereo_system.json")
}

/// Build a clean valid tag and return its serialized bytes.
fn baseline_bytes() -> Vec<u8> {
    let tag = TagFile::new(schema()).expect("build stereo_system tag from schema");
    tag.write_to_bytes().expect("serialize tag")
}

/// Source-literal → on-disk byte order. The lib stores 4-byte
/// signatures as BE-packed u32s (`from_be_bytes`) and writes them
/// little-endian (`to_le_bytes`), which reverses the bytes on disk.
fn on_disk(sig: [u8; 4]) -> [u8; 4] {
    [sig[3], sig[2], sig[1], sig[0]]
}

/// Locate the first occurrence of a source-literal signature on disk.
fn find_sig(bytes: &[u8], sig: [u8; 4]) -> usize {
    let needle = on_disk(sig);
    bytes.windows(4).position(|w| w == needle).unwrap_or_else(|| {
        panic!(
            "signature {:?} (on-disk {:?}) not found",
            std::str::from_utf8(&sig).unwrap_or("?"),
            std::str::from_utf8(&needle).unwrap_or("?"),
        )
    })
}

#[test]
fn baseline_roundtrips_clean() {
    let bytes = baseline_bytes();
    let _tag = TagFile::read_from_bytes(&bytes).expect("baseline must parse cleanly");
}

#[test]
fn truncated_tag_surfaces_io_error() {
    let bytes = baseline_bytes();
    // Lop off the back half — read_exact will hit EOF inside the
    // payload.
    let truncated = &bytes[..bytes.len() / 2];
    let err = TagFile::read_from_bytes(truncated).expect_err("truncated tag must error");
    // The layout (`blay`) is most of a small tag, so the cut lands inside
    // it: its declared size runs past the end and is caught before any of
    // its bytes are read.
    assert!(
        matches!(err, TagReadError::SizeExceedsInput { chunk: "blay", .. }),
        "expected SizeExceedsInput for blay, got {err:?}",
    );
}

/// Each chunk signature the reader checks, overwritten in turn, is reported
/// as that chunk's bad signature with the bytes that were found.
#[test]
fn a_bad_chunk_signature_names_the_chunk_and_what_was_there() {
    for (expected, written) in [(*b"BLAM", *b"XXXX"), (*b"tag!", *b"yyyy"), (*b"blay", *b"zzzz"), (*b"tgly", *b"qqqq")] {
        let mut bytes = baseline_bytes();
        let pos = find_sig(&bytes, expected);
        bytes[pos..pos + 4].copy_from_slice(&on_disk(written));
        let name = String::from_utf8_lossy(&expected).into_owned();
        let err = TagFile::read_from_bytes(&bytes).expect_err(&format!("bad {name} must error"));
        let TagReadError::BadChunkSignature { expected: e, got, .. } = err else {
            panic!("{name}: expected BadChunkSignature, got {err:?}");
        };
        assert_eq!((e, got), (expected, written), "{name}");
    }
}

#[test]
fn bad_blay_chunk_version() {
    let mut bytes = baseline_bytes();
    // blay chunk-header version sits 4 bytes after the signature
    // (sig + version + size little-endian u32s).
    let pos = find_sig(&bytes, *b"blay");
    bytes[pos + 4..pos + 8].copy_from_slice(&99u32.to_le_bytes());
    let err = TagFile::read_from_bytes(&bytes).expect_err("bad blay version must error");
    let TagReadError::BadChunkVersion { chunk, version } = err else {
        panic!("expected BadChunkVersion, got {err:?}");
    };
    assert_eq!(chunk, "blay");
    assert_eq!(version, 99);
}

#[test]
fn unsupported_layout_payload_version() {
    let mut bytes = baseline_bytes();
    // The blay payload starts 12 bytes after the chunk header. The
    // 24-byte payload header is `root_data_size (4) + guid (16) +
    // version (4)`, so the payload `version` field sits 12 + 4 + 16
    // = 32 bytes after the start of the blay chunk-header signature.
    let pos = find_sig(&bytes, *b"blay");
    let version_offset = pos + 12 + 4 + 16;
    bytes[version_offset..version_offset + 4].copy_from_slice(&7u32.to_le_bytes());
    let err = TagFile::read_from_bytes(&bytes).expect_err("bad payload version must error");
    let TagReadError::UnsupportedLayoutVersion(v) = err else {
        panic!("expected UnsupportedLayoutVersion, got {err:?}");
    };
    assert_eq!(v, 7);
}

#[test]
fn count_mismatch_on_str_chunk() {
    let mut bytes = baseline_bytes();
    // Find str* chunk and bump its declared size so it disagrees
    // with the count in the layout header. str* size lives 8 bytes
    // after the signature.
    let pos = find_sig(&bytes, *b"str*");
    let size_offset = pos + 8;
    let original_size = u32::from_le_bytes(bytes[size_offset..size_offset + 4].try_into().unwrap());
    let bogus = original_size.wrapping_add(123);
    bytes[size_offset..size_offset + 4].copy_from_slice(&bogus.to_le_bytes());
    let err = TagFile::read_from_bytes(&bytes).expect_err("bad str* size must error");
    // The str* chunk's size is checked against the layout header's
    // string_data_size before anything is read from it.
    let TagReadError::CountMismatch { chunk: "str*", header_count, derived_count } = err else {
        panic!("expected CountMismatch for str*, got {err:?}");
    };
    assert_eq!((header_count, derived_count), (original_size, bogus));
}

#[test]
fn unknown_top_level_chunk_is_warned_about_and_preserved() {
    let mut bytes = baseline_bytes();
    // Chunk header: 4-byte sig + 4-byte version + 4-byte size = 12 bytes.
    bytes.extend_from_slice(&on_disk(*b"junk"));
    bytes.extend_from_slice(&0u32.to_le_bytes());
    bytes.extend_from_slice(&0u32.to_le_bytes());
    let tag = TagFile::read_from_bytes(&bytes).expect("the main stream is whole");
    assert_eq!(tag.read_warnings().len(), 1, "{:?}", tag.read_warnings());
    assert!(tag.read_warnings()[0].contains("junk"));
    assert_eq!(tag.write_to_bytes().unwrap(), bytes, "the unknown bytes changed");
}

#[test]
fn partial_chunk_header_survives_edit_and_save() {
    use blam_tags::TagFieldData;

    // Fewer than 12 bytes remain after the main stream, so the next
    // header cannot be read.
    let mut bytes = baseline_bytes();
    let tail = [0xCC; 4];
    bytes.extend_from_slice(&tail);
    let mut tag = TagFile::read_from_bytes(&bytes).expect("the main stream is whole");
    assert_eq!(tag.read_warnings().len(), 1, "{:?}", tag.read_warnings());
    assert_eq!(tag.write_to_bytes().unwrap(), bytes);

    tag.root_mut().field_path_mut("unused").unwrap().set(TagFieldData::LongInteger(42)).unwrap();
    let dir = common::TempDir::new("blam-tags-corruption-tail");
    let path = dir.path().join("edited.stereo_system");
    let output = tag.write_atomic_bytes().unwrap();
    tag.save(&path, &output).expect("save the edit with the damaged tail");

    let saved = std::fs::read(path).unwrap();
    assert!(saved.ends_with(&tail), "the damaged bytes changed");
    let reopened = TagFile::read_from_bytes(&saved).unwrap();
    assert_eq!(reopened.root().int("unused"), 42);
    assert_eq!(reopened.read_warnings().len(), 1, "{:?}", reopened.read_warnings());
}
