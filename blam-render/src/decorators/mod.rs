//! Decorators on the GPU (Ares draws them inside `render_structure`; a Rust module here).

pub mod decorator_draw_rules;
pub mod decorator_instances;
#[cfg(test)]
mod decorator_kit_tests;
pub mod decorator_layer;
pub mod decorator_passes;
pub mod decorator_wind;
#[allow(clippy::module_inception)] // Ares' own file name inside its folder
pub mod decorators;
pub mod decorators_halo2;
pub mod decorators_halo4;
pub mod decorators_reach;
