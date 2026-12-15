//! Layer 2 — one cooked Zen package: its summary, name map, import/export maps
//! and dependency bundles.
//!
//! A package is the unit a container stores and the unit an export lives in. It
//! knows the *extent* of each export's serial data but nothing about the bytes
//! inside it; that is [`super::object`]'s business.

// Data reaches every reader here, so none of them may end the process on it:
// a malformed file is an error. Tests may panic; that is how they say no. The
// source scan in `crate::panic_scan` keeps the rule in the test suite too.
#![deny(clippy::panic, clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing, clippy::unreachable)]
#![cfg_attr(test, allow(clippy::panic, clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing, clippy::unreachable))]

pub mod builder;
pub mod cityhash;
pub mod imports;
pub mod name_map;
pub mod script_objects;
pub mod ser;
pub mod ue_types;
pub mod zen;

#[cfg(test)]
mod never_panics_on_data {
    /// Product code in this module reports malformed data instead of ending
    /// the process; a site data cannot reach carries a `data-invariant:` note.
    #[test]
    fn nothing_in_this_module_panics_on_data() {
        crate::panic_scan::assert_module_never_panics(env!("CARGO_MANIFEST_DIR"), "iostore/package", 8);
    }
}
