//! What tests and shot tools draw with (`test-support`): no window, paths from
//! the environment, never from a host's manifest.
//!
//! - [`world_shot`]: a level or an object, loaded and drawn as the app does it.
//! - [`shot`]: a frame the test describes itself.
//! - [`gates`]: comparisons, recorded pictures and counted skips.
//! - [`capture_compare`]: a view against a capture of Sapien's.
//! - [`device`], [`glslang`]: the windowless GPU, and glslang where installed.

pub mod capture_compare;
pub mod device;
#[cfg(test)]
pub(crate) mod drawn_parts;
pub mod gates;
pub mod glslang;
pub mod shot;
pub mod world_shot;
