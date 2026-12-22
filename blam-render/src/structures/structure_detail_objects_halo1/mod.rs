//! Halo CE's detail objects with Game Shaders: their colour as Sapien bakes
//! it, and their pass as the game draws it.
//!
//! The pass (`_rasterizer_detail_objects_begin`, 360 0x83712F18) translates
//! the kit's `shaders\vsh\detail_object_type0.vsh` (screen-facing) or
//! `type1.vsh` (viewer-facing) and `shaders\fx\eff_normal_tint_alpha_blend.psh`, blends by
//! alpha, tests depth without writing it, culls nothing, and writes colour
//! alone. The vertex shaders read their constants from tables
//! `detail_object_build_vertices` and the begin fill (`c13` to `c18`, every
//! type's from `c19` with no cap, then a sprite's from `c29`, over the types
//! past the tenth as in the game).
//!
//! [`level`]: a level's detail objects (the cluster palette, placed and drawn);
//! [`object`]: a detail object collection's own view.

pub mod level;
mod object;
pub use level::CeDetailObjects;
