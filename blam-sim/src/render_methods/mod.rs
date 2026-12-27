//! Render methods as data (Ares `render_methods/`): what a shader or material
//! tag asks for, its options, parameters, bitmaps and functions, finished as
//! the game has it when it draws
//! ([`surface_shader`](surface_shader::surface_shader)). Compiling passes is the
//! renderer's (blam-render), never this crate's.

pub mod halo1_shader;
pub mod material_halo4;
pub mod material_resolve;
pub mod material_rules;
pub mod material_speartest;
pub mod material_submit_halo4;
pub mod render_method_definitions;
pub mod render_method_definitions_halo2;
pub mod render_method_forms;
pub mod render_method_options_halo1;
pub mod render_method_query;
pub mod render_method_types;
pub mod render_state_dx9;
pub mod shader_files;
pub mod surface_shader;
