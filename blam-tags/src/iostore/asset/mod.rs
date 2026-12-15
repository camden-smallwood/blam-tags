//! Layer 4 — typed decoders built on [`super::object`].
//!
//! Where the layers below are general UE machinery, these read one specific
//! asset kind out of the values that machinery produces.

// Data reaches every reader here, so none of them may end the process on it:
// a malformed file is an error. Tests may panic; that is how they say no. The
// source scan in `crate::panic_scan` keeps the rule in the test suite too.
#![deny(clippy::panic, clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing, clippy::unreachable)]
#![cfg_attr(test, allow(clippy::panic, clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing, clippy::unreachable))]

pub mod actorx;
pub mod instanced_static_mesh;
pub mod mesh_sync;
pub mod nanite;
pub mod skeletal_mesh;
pub mod static_mesh;
pub mod tag_package;
pub mod texture2d;
mod vertex_buffers;
pub mod wwise_event;

#[cfg(test)]
mod never_panics_on_data {
    /// Product code in this module reports malformed data instead of ending
    /// the process; a site data cannot reach carries a `data-invariant:` note.
    #[test]
    fn nothing_in_this_module_panics_on_data() {
        crate::panic_scan::assert_module_never_panics(env!("CARGO_MANIFEST_DIR"), "iostore/asset", 10);
    }
}
