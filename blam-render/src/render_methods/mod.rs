//! Ares `render_methods/`: render methods submitted for drawing: entry points, passes, the constants and textures each draw binds.

pub mod dressed;
pub mod dx9_material;
pub mod engine_rows;
pub mod gen3_entries;
pub mod gen3_material;
pub(crate) mod hook_shader;
pub mod material_build;
pub mod material_pass_rules;
pub mod material_refresh;
pub mod render_method_submit;
pub mod render_method_submit_dx9;
pub mod render_method_submit_halo1;
pub mod render_method_submit_halo2;
pub mod shader_pass;

#[cfg(test)]
mod dx9_material_tests;
#[cfg(test)]
mod engine_rows_tests;
#[cfg(test)]
mod gen3_material_tests;
#[cfg(test)]
mod material_types_tests;
