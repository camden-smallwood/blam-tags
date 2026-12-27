//! Level geometry and light probes (Ares `geometry/`).
//!
//! A tag's drawn meshes are its [`render_geometry`] form. Halo CE and Halo 2
//! geometry sits beside the generic reader with a game suffix.

pub mod derived_geometry;
pub mod geometry_definitions;
pub mod geometry_definitions_halo1;
pub mod geometry_definitions_halo2;
pub mod geometry_definitions_speartest;
pub mod geometry_sampling;
pub mod geometry_sampling_halo1;
pub mod geometry_sampling_halo2;
pub mod geometry_sampling_halo4;
pub mod geometry_sampling_reach;
pub mod lightprobe_definitions;
pub mod material_albedo_halo4;
pub mod render_geometry;
pub mod water;
pub mod water_halo4;
pub mod water_reach;
