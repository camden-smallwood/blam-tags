//! Layer 1 — the bytes of an IoStore container: the `.utoc` index, the `.ucas`
//! data blocks, the legacy `.pak` sibling, and the writer that emits an
//! override triplet.
//!
//! Everything here is about locating and (de)compressing *chunks*. It knows
//! nothing about what a chunk contains; that is [`super::package`]'s business.

// Data reaches every reader here, so none of them may end the process on it:
// a malformed file is an error. Tests may panic; that is how they say no. The
// source scan in `crate::panic_scan` keeps the rule in the test suite too.
#![deny(clippy::panic, clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing, clippy::unreachable)]
#![cfg_attr(test, allow(clippy::panic, clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing, clippy::unreachable))]

pub mod header;
pub mod oodle;
pub mod pak;
pub(crate) mod toc;
pub mod writer;

#[cfg(test)]
mod never_panics_on_data {
    /// Product code in this module reports malformed data instead of ending
    /// the process; a site data cannot reach carries a `data-invariant:` note.
    #[test]
    fn nothing_in_this_module_panics_on_data() {
        crate::panic_scan::assert_module_never_panics(env!("CARGO_MANIFEST_DIR"), "iostore/container", 10);
    }
}
