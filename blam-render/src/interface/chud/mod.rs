//! The player's HUD, drawn: what `blam-sim`'s `interface::chud` read and
//! laid out, with the bitmaps and shaders its widgets name
//! ([`chud_load`]), as one scene of quads ([`chud_draw`]) that
//! [`chud_rasterizer`] paints into a render pass a host hands it.
//!
//! Halo 3, ODST and Reach draw through the kit's own HUD shaders
//! ([`chud_shader_definitions`]), Halo 2 through its `pixel_shaders_dx9`
//! sources ([`chud_shaders_halo2`]), and Halo CE through one small pass of
//! ours ([`chud_shaders_halo1`]), as its own were fixed function.

pub mod chud_draw;
pub mod chud_load;
pub mod chud_rasterizer;
pub mod chud_shader_definitions;
pub mod chud_shaders_halo1;
pub mod chud_shaders_halo2;

#[cfg(test)]
mod tests;
