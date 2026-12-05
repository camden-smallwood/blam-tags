#![no_main]
//! Any byte string opened as a `.utoc` must give `Ok` or `Err`, never a panic,
//! a hang or a runaway allocation. It goes through the one TOC codec and the
//! directory-index reader.
//!
//! The bounded, deterministic version of this is
//! `container::toc::tests::mutated_tocs_never_panic_and_accepted_ones_round_trip`,
//! which runs in CI. This one runs unbounded, needs nightly, and is for a
//! real hunt:
//!
//! ```text
//! cargo +nightly fuzz run read_toc
//! ```
//!
//! The reader opens a path, so each input goes through a file in a per-process
//! temp directory. No `.ucas` sits beside it: an input that parses ends at the
//! missing partition with an I/O error, which is the success case here.
use blam_tags::iostore::IoStoreArchive;
use libfuzzer_sys::fuzz_target;
use std::path::PathBuf;
use std::sync::OnceLock;

fn scratch() -> &'static PathBuf {
    static PATH: OnceLock<PathBuf> = OnceLock::new();
    PATH.get_or_init(|| {
        let dir = std::env::temp_dir().join(format!("blam-tags-fuzz-toc-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create the fuzz scratch directory");
        dir.join("input.utoc")
    })
}

fuzz_target!(|data: &[u8]| {
    let path = scratch();
    std::fs::write(path, data).expect("write the fuzz input");
    let _ = IoStoreArchive::open(path);
});
