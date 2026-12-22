//! The player's HUD: what its tags say, where each widget lands on the
//! screen, and whether it shows.
//!
//! Halo 3, ODST and Reach share one system, `chud_definition` with
//! `chud_globals_definition` ([`chud_definitions`],
//! [`chud_globals_definitions`]); Reach adds templates and blend modes.
//! Halo 2's `new_hud_definition` ([`new_hud_definitions_halo2`]) and Halo
//! CE's unit, weapon and grenade HUD interfaces ([`hud_interfaces_halo1`])
//! are read into the same shape, so one layout ([`chud_layout`]) places every
//! game's widgets. The HUD, its globals, templates and animation tracks are
//! runtime forms; drawing reads bitmap headers and font glyphs separately.
//!
//! The layout's rules were measured in game: test HUDs of numbered markers
//! and grids, shown in each kit's Tag Test and compared with the shots. A
//! rule's comment says which game and what was measured. `blam-render`'s
//! `interface::chud` draws what this lays out.

pub mod chud_bitmaps;
pub mod chud_definitions;
pub mod chud_globals_definitions;
pub mod chud_layout;
pub mod chud_sources;
pub mod chud_text;
pub mod hud_interfaces_halo1;
pub mod new_hud_definitions_halo2;

#[cfg(test)]
mod tests;

/// A string as a tag's reference or id keeps it, `None` where it is empty.
fn named(text: &str) -> Option<String> {
    (!text.is_empty()).then(|| text.to_owned())
}

/// A tag's `argb_color`, packed in its bytes, as red, green, blue and alpha
/// from 0 to 1.
fn argb_parts(color: blam_tags::math::ArgbColor) -> [f32; 4] {
    let byte = |shift: u32| ((color.0 >> shift) & 0xff) as f32 / 255.0;
    [byte(16), byte(8), byte(0), byte(24)]
}

/// A `real_argb_color` as red, green, blue and alpha.
fn real_argb_parts(color: blam_tags::math::RealArgbColor) -> [f32; 4] {
    [color.red, color.green, color.blue, color.alpha]
}
