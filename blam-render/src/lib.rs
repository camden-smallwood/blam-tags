//! blam-render draws what blam-sim describes, with wgpu. It owns no window and no UI: a host hands it a
//! device and a surface to draw into. Its layout follows Ares (the Halo 3 MCC source): `rasterizer`, `render`,
//! `render_methods`, `gpu_particle`, `effects`, `cubemaps`, `sky_atm`, `decorators`, `structures`, `interface`, `main`
//! (screenshots) and `cache`; the shot harness is behind `test-support`.

// Whether a draw is `Send` and `Sync` is asked through wgpu's whole device, which goes past the default of 128 with
// the graphics features a host can turn on.
#![recursion_limit = "256"]

pub mod ai;
pub mod cache;
pub mod cubemaps;
pub mod decorators;
pub mod effects;
pub mod gpu_particle;
pub mod interface;
// The explicit path keeps rustc from taking Ares' `main` module for a binary root (`special_module_name`).
#[path = "main/mod.rs"]
pub mod main;
pub mod objects;
pub mod rasterizer;
pub mod render;
pub mod render_methods;
pub mod sky_atm;
pub mod sound;
pub mod structures;
#[cfg(any(test, feature = "test-support"))]
pub mod harness;
#[cfg(test)]
mod hand_written_shader_tests;
#[cfg(test)]
mod missing_kit_file_tests;
