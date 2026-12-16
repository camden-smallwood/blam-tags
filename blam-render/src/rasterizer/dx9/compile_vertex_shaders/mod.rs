//! The vertex stages the dx9 passes draw with: Halo 2's and Halo CE's, each a
//! [`Dx9VertexStage`] written out here.
//!
//! Halo 2's transparent stages are variations on one program: a Fresnel tint
//! in `color0`, fog in `color1`, and texture coordinates through per-stage 2D
//! transforms. The preview has no fog, and the pixel shaders scale the scene
//! by `color1.a`, so `color1` is left at 1.

use blam_sim::geometry::geometry_definitions_halo2::H2_PRT_REGISTERS;
use crate::render::render_mesh::model_vertex_prelude;

pub mod vertex_stage;
pub use vertex_stage::*;
#[allow(unused_imports)]
use blam_sim::render::render_globals_dx9::DX9_TEXTURE_ROWS;
pub mod source_halo1;
#[allow(unused_imports)]
use blam_sim::render::render_globals_dx9::CE_POINT_LIGHT_ROWS;
pub use source_halo1::CE_BUMPED_FOG;
pub mod source_halo2;
pub mod source;
#[cfg(test)]
mod tests;
