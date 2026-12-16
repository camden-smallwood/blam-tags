//! Render methods as descriptions (Ares `render_methods/`): what a shader or
//! material tag asks for — its options, parameters, bitmaps and functions —
//! resolved into data a renderer binds. Compiling passes is the renderer's
//! (blam-render), never this crate's.

pub mod material_halo4;
pub mod material_resolve;
pub mod material_submit_halo4;
pub mod render_method_options_halo1;
pub mod render_method_definitions;
pub mod render_method_definitions_halo2;
pub mod render_method_query;
pub mod render_method_types;
pub mod render_state_dx9;
