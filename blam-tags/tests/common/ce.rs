//! The committed Campaign Evolved package fixtures, shared by the IoStore
//! round-trip and fuzz suites.
//!
//! Each file is one real package's bytes as its IoStore container holds them,
//! picked so that it exercises one decoder feature; `fixtures/ce/manifest.tsv`
//! names the feature, size and shipped source path of each. The generator that
//! picked them was removed, so a fixture is replaced by extracting the package
//! at its listed source path from an install and saving its bytes unchanged.

use std::path::PathBuf;

/// The fixtures, by file stem.
pub const FIXTURES: &[&str] = &[
    "removals",
    "zero-masked",
    "static-array",
    "native-struct",
    "text",
    "leading-empty",
    "multi-export",
    "string",
];

pub fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ce")
}

/// One fixture's bytes.
pub fn load(name: &str) -> Vec<u8> {
    let p = fixture_dir().join(format!("{name}.uasset"));
    std::fs::read(&p).unwrap_or_else(|e| panic!("missing fixture {}: {e}", p.display()))
}
