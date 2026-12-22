//! ODST's stipple fade: a fading part is drawn twice, first by the `stipple`
//! entry of its shader, which marks the pixels it keeps, then by its own
//! entry, which draws there. There is no pattern over the screen as in
//! Halo 3, Reach and Halo 4.
//!
//! The fade pass is on from the start of the view to the end of the static
//! lighting (`rasterizer_stipple_set_fade_pass_enabled` `0x140999F10`, called
//! at `0x140874718` and `0x140874EF7`), so it covers the albedo and the static
//! lighting passes. In them, for an instance's part
//! (`render_instance_mesh_part` `0x1409403D0`):
//!
//! - fade byte 0: neither draw;
//! - byte 1 to 254: entry 18 [`STIPPLE`] with no color, stencil mode 21 and
//!   [`stipple_threshold`] (`0x1408E4B20`), then the part's own entry in mode
//!   22 (`0x1408E4CB0`);
//! - byte 255: the part's own entry in mode 23, which tests nothing.
//!
//! The first draw keeps a pixel where the dither's texel is at most the
//! threshold. The dither is an 8×8 bitmap ([`dither_bitmap_path`]) that
//! `rasterizer_stipple_initialize` (`0x140999F70`) binds at slot 19. It writes
//! depth as the part's own draw does. The modes and the second draw's
//! reference are in
//! [`rasterizer_stencil_modes`](crate::rasterizer::rasterizer_stencil_modes).
//!
//! An object does the same with the object's fade: all of its parts through
//! the first entry, then all through their own (`0x1408D2880`). A pair for
//! each part leaves the same pixels. The two draws of a pair must stay
//! neighbors in one pass, and are both made or neither: a part between them
//! would borrow the mark or use it up.
//!
//! An object's albedo decals go the same way (`0x1408D26C0`). The object's
//! own draw has used up the mark by then and a decal has no `stipple` entry,
//! so a fading object shows none.

use blam_tags::TagStruct;

use crate::render_methods::render_method_submit::EntryName;

/// The entry of the first draw of a pair, on an opaque method that is no
/// decal. Its state is
/// [`stipple_state`](crate::rasterizer::rasterizer_stencil_modes::stipple_state).
pub const STIPPLE: EntryName = EntryName("odst_stipple");

/// The stencil reference of the first draw: the mark.
pub const STIPPLE_REFERENCE: u32 = 1;

/// `stipple_threshold` of a part of fade `byte`: the dither's texels are 0 to
/// 31 of 255, so the byte counts in steps of eight.
pub fn stipple_threshold(byte: u8) -> f32 {
    f32::from(byte >> 3) / 255.0
}

/// The dither, `stipple_texture` of the first draw: the tenth of
/// `rasterizer_globals`' `default bitmaps`. The shader loads its texels by
/// pixel and samples nothing.
pub fn dither_bitmap_path(globals: TagStruct<'_>) -> Option<String> {
    let bitmaps = globals.field("default bitmaps")?.as_block()?;
    bitmaps.element(9)?.reference("default bitmaps").map(|bitmap| bitmap.name.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// How many of the dither's 64 texels `stipple_test` keeps
    /// (`clip(stipple_threshold - stipple)`). The kit's tile holds each of 0
    /// to 31 twice.
    fn kept(byte: u8) -> usize {
        (0..64).filter(|texel| stipple_threshold(byte) - (texel / 2) as f32 / 255.0 >= 0.0).count()
    }

    #[test]
    fn the_threshold_follows_the_fade_byte() {
        assert_eq!([7, 127, 255].map(stipple_threshold), [0.0, 15.0 / 255.0, 31.0 / 255.0]);
        assert_eq!([1, 8, 127, 254, 255].map(kept), [2, 4, 32, 64, 64]);
        assert_eq!(kept(0), 2, "so byte 0 must be left out, not left to the shader");
    }
}
