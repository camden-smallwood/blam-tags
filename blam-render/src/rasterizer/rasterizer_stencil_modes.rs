//! The stencil modes the games set by number (`set_stencil_mode`), and the
//! stencil reference a fading draw takes.
//!
//! A mode's number means something else in every engine, so [`StencilMode`]
//! names the engine with it. A mode says how a draw compares and writes; the
//! reference is dynamic and belongs to the draw.
//!
//! The games fade a part by leaving pixels of it out, each in a way of its
//! own, and [`fade_reference`] is the one place that turns a fade byte into a
//! reference for all of them:
//!
//! | | what decides | tested bits | written bits | whole |
//! |---|---|---|---|---|
//! | Halo 3 | an 8×8 dither laid over the screen ([`rasterizer_stipple_halo3`](crate::rasterizer::rasterizer_stipple_halo3)) | 0x1F | 0xE0 | 31 |
//! | ODST | a draw before the part's own ([`rasterizer_stipple_odst`](crate::rasterizer::rasterizer_stipple_odst)) | 0x01 | 0xE1 | - |
//! | Reach | a 4×4 pattern laid over the screen ([`rasterizer_stipple_reach`](crate::rasterizer::rasterizer_stipple_reach)) | 0x07 | 0xF8 | 4 |
//! | Halo 4, Halo 2 Anniversary | a 16 step pattern laid over the screen | 0x0F | 0xF0 | 15 |

#[cfg(test)]
use blam_shade::stage::ShaderId;
use wgpu::{CompareFunction as C, StencilOperation as O};

use crate::rasterizer::rasterizer_states::{CompareKey, CullKey, PassState, StencilKey};
use crate::rasterizer::rasterizer_stipple_reach::set_fade_byte;
#[cfg(test)]
use crate::render::render_frame_ids::StageId;
use crate::render::render_stages::StippleMode;
#[cfg(test)]
use crate::render::render_stages::{FullScreenShader, FullScreenStage, StageDesc, TargetRef, TargetSet};

/// The bits Halo 3's mode 16 tests: the dither, against the fade.
pub(crate) const HALO3_DITHER_BITS: u32 = 0x1F;
/// The bits Halo 3's mode 16 writes: what drew the pixel.
const HALO3_FLAG_BITS: u32 = 0xE0;

/// The bits Halo 4's modes 16 and 20 test: the pattern.
const HALO4_PATTERN_BITS: u32 = 0x0F;
/// The bits they write.
const HALO4_FLAG_BITS: u32 = 0xF0;

/// The reference Halo 4's albedo draws under: a whole draw's nibble and no
/// flag (`set_fade_byte(255, 0, 0)`), which passes over any pattern value.
pub const ALBEDO_STENCIL_REFERENCE: u32 = 0x0F;
/// The reference a whole decorator of Halo 4 draws under
/// (`set_fade_byte(255, 160, 0)`).
pub const DECORATOR_STENCIL_REFERENCE: u32 = 0xAF;

/// One of a game's stencil modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StencilMode {
    /// Halo 3's mode 16, `_stencil_mode_object_rendering` (Sapien
    /// `0x14080B440`): every structure and object draw, whole or fading.
    Halo3,
    Odst(OdstStencilMode),
    /// Reach's mode of this number.
    Reach(u8),
    /// The mode of this number in Halo 4 and Halo 2 Anniversary.
    Halo4(u8),
}

impl StencilMode {
    /// The mode as a pass state holds it.
    pub fn key(self) -> StencilKey {
        match self {
            // Keeps the pixels whose dither is at most the reference's fade,
            // and writes the reference's high bits.
            Self::Halo3 => both_faces(C::GreaterEqual, [O::Replace, O::Keep, O::Keep], HALO3_DITHER_BITS, HALO3_FLAG_BITS),
            Self::Odst(mode) => stencil_mode(mode),
            Self::Reach(mode) => reach_stencil_mode(mode),
            Self::Halo4(mode) => h4_stencil_mode(mode),
        }
    }
}

/// A mode that treats front and back faces alike, as all of the games' do.
/// `operations`: where both tests pass, where the stencil test fails, where
/// the depth test fails.
fn both_faces(compare: C, operations: [O; 3], read_mask: u32, write_mask: u32) -> StencilKey {
    let [pass_op, fail_op, depth_fail_op] = operations;
    let face = wgpu::StencilFaceState { compare, fail_op, depth_fail_op, pass_op };
    StencilKey::new(&wgpu::StencilState { front: face, back: face, read_mask, write_mask })
}

/// Halo 3's modes round a shadow's box (Sapien `0x14080B2A0`; ODST's are the
/// same, `0x1408B7067`), all with the reference [`SHADOW_VOLUME_MARK`]. Between
/// them the mark stands where a surface is inside the box, and there alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum ShadowVolumeMode {
    /// 2, the box's far faces: marks the surfaces in front of them.
    FarFaces,
    /// 3, its near faces: takes the mark off the surfaces in front of them.
    NearFaces,
    /// 6 and 13: draws where the mark is and takes it off.
    Marked,
}

/// The reference of every [`ShadowVolumeMode`].
pub(crate) const SHADOW_VOLUME_MARK: u32 = 0x40;
/// The bits they write: the mark, and the dither below it.
const SHADOW_VOLUME_BITS: u32 = 0x7F;

impl ShadowVolumeMode {
    pub(crate) fn key(self) -> StencilKey {
        let (compare, operations, read_mask) = match self {
            Self::FarFaces => (C::Always, [O::Zero, O::Zero, O::Replace], 0x00),
            Self::NearFaces => (C::Equal, [O::Keep, O::Keep, O::Zero], 0xFF),
            Self::Marked => (C::Equal, [O::Zero, O::Keep, O::Keep], 0xFF),
        };
        both_faces(compare, operations, read_mask, SHADOW_VOLUME_BITS)
    }
}

/// ODST's modes for the fade, the decals and the VISR (`set_stencil_mode`
/// `0x14090E330`, `set_stencil_mode_with_value` `0x14090E600`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OdstStencilMode {
    /// 21: marks the pixels a fading part keeps, with reference 1.
    StipplePrePass,
    /// 22, `_stencil_mode_object_rendering_stipple`: draws where the mark is
    /// and takes it off (reference: the part's flags, bit 0 clear).
    ObjectStipple,
    /// 23, `_stencil_mode_object_rendering_no_stipple`: a whole part writes
    /// its flags.
    ObjectNoStipple,
    /// 17, `_stencil_mode_object_rendering`: the VISR's object classes.
    ObjectRendering,
    /// 10: decals stay off what set bit 5 (reference 0x20).
    Decals,
}

/// An ODST mode as a pass state holds it.
pub fn stencil_mode(mode: OdstStencilMode) -> StencilKey {
    let (compare, pass, read_mask, write_mask) = match mode {
        OdstStencilMode::StipplePrePass => (C::Always, O::Replace, 0x00, 0x01),
        OdstStencilMode::ObjectStipple => (C::NotEqual, O::Replace, 0x01, 0xE1),
        OdstStencilMode::ObjectNoStipple => (C::Always, O::Replace, 0x00, 0xE0),
        OdstStencilMode::ObjectRendering => (C::Always, O::Replace, 0xFF, 0xFF),
        OdstStencilMode::Decals => (C::NotEqual, O::Keep, 0x20, 0x00),
    };
    both_faces(compare, [pass, O::Keep, O::Keep], read_mask, write_mask)
}

/// The state of ODST's `stipple` entry: mode 21 and no color. Cull, depth test
/// and depth write are those of the opaque part it goes before:
/// `0x1408E4B20` sets only the color writes (`0x1408936E0`), the threshold
/// and stencil mode 21, and mode 21 (`0x1408947D0`) keeps the depth bits of
/// the state (mask `0x800000000000003F`).
pub fn stipple_state() -> PassState {
    PassState {
        stencil: stencil_mode(OdstStencilMode::StipplePrePass),
        write_mask: [0; 4],
        ..PassState::opaque()
    }
}

/// A Reach mode as a pass state holds it: `g_stencil_mode_settings`
/// (M `0x142030680`, Sapien `0x1423C5AE0`, X `0x851B6220`). Mode 0 and a number
/// past the table are no stencil.
///
/// - 9: decorators and instance imposters stamp 0xA0.
/// - 10: decals stay off what set bit 5 (objects).
/// - 16: structure and objects, faded or whole.
/// - 20: the other half of a fade: imposters, a decorator's next level.
/// - 29, 30: fur marks its base layer and draws its shells there.
/// - 31: an object's albedo decals.
pub fn reach_stencil_mode(mode: u8) -> StencilKey {
    let keep = [O::Keep; 3];
    let replace_passing = [O::Replace, O::Keep, O::Keep];
    let zero_passing = [O::Zero, O::Keep, O::Keep];
    let replace_all = [O::Replace; 3];
    // Compare; where both tests pass, where the stencil fails, where the depth
    // fails; read mask, write mask.
    let (compare, operations, read_mask, write_mask) = match mode {
        1 => (C::Always, replace_passing, 0x00, 0xFF),
        2 => (C::Always, [O::Zero, O::Zero, O::Replace], 0x00, 0x80),
        3 => (C::Equal, [O::Keep, O::Keep, O::Zero], 0x80, 0x80),
        4 => (C::Equal, keep, 0x80, 0x00),
        5 => (C::Always, keep, 0x80, 0x00),
        6 => (C::Equal, zero_passing, 0x80, 0x80),
        7 => (C::Always, replace_all, 0x00, 0xFF),
        8 => (C::Always, keep, 0x00, 0xFF),
        9 => (C::Always, replace_passing, 0x00, 0xA0),
        10 => (C::NotEqual, keep, 0x20, 0x00),
        11 => (C::Always, replace_passing, 0x00, 0xFF),
        12 => (C::Equal, replace_passing, 0xFF, 0x00),
        13 => (C::Equal, zero_passing, 0x80, 0x80),
        14 => (C::Always, replace_all, 0x00, 0xFF),
        15 => (C::Equal, keep, 0xFF, 0x00),
        16 => (C::Greater, replace_passing, 0x07, 0xF8),
        17 => (C::Always, replace_all, 0x00, 0xFF),
        18 => (C::NotEqual, keep, 0xFF, 0x00),
        19 => (C::Always, replace_passing, 0xFF, 0x00),
        20 => (C::LessEqual, replace_passing, 0x07, 0xF8),
        21 => (C::Always, replace_passing, 0xFF, 0xFF),
        22 => (C::Equal, keep, 0xFF, 0x00),
        23 => (C::NotEqual, keep, 0xFF, 0xFF),
        24 => (C::Always, [O::Replace, O::Replace, O::Keep], 0xFF, 0xFF),
        25 => (C::NotEqual, keep, 0x40, 0x40),
        26 => (C::Always, keep, 0x80, 0x00),
        27 => (C::Always, replace_passing, 0x00, 0x77),
        28 => (C::Always, replace_passing, 0x00, 0x80),
        29 => (C::Always, replace_passing, 0x00, 0x10),
        30 => (C::Equal, zero_passing, 0x10, 0x10),
        31 => (C::NotEqual, keep, 0x80, 0x00),
        32 => (C::Always, replace_passing, 0x00, 0xF7),
        33 => (C::Less, zero_passing, 0xFF, 0xF7),
        _ => return StencilKey::NONE,
    };
    both_faces(compare, operations, read_mask, write_mask)
}

/// A mode of Halo 4 and Halo 2 Anniversary as a pass state holds it
/// (`set_stencil_mode` M `0x140857E90`, `set_stencil_mode_with_value` M
/// `0x140858420`). Of the modes nobody draws with here only the number is
/// known; they are no stencil.
///
/// - 9: decorators and imposters stamp 0xA0.
/// - 10: decals stay off what set bit 5 (reference 0x20).
/// - 16: structure, objects and decorators, faded or whole.
/// - 20: the other half of a fade.
/// - 25: only where the single pass drew (reference 0x80).
/// - 29: only where it did not (reference 0x80; Halo 4 Sapien `0x140C7C430`,
///   Halo 2 Anniversary M `0x1408557A0`).
pub fn h4_stencil_mode(mode: u8) -> StencilKey {
    let (compare, pass, read_mask, write_mask) = match mode {
        9 => (C::Always, O::Replace, 0x00, 0xA0),
        10 => (C::NotEqual, O::Keep, 0x20, 0x00),
        16 => (C::GreaterEqual, O::Replace, HALO4_PATTERN_BITS, HALO4_FLAG_BITS),
        20 => (C::LessEqual, O::Replace, HALO4_PATTERN_BITS, HALO4_FLAG_BITS),
        25 => (C::Equal, O::Keep, 0x80, 0x00),
        29 => (C::NotEqual, O::Keep, 0x80, 0x00),
        _ => return StencilKey::NONE,
    };
    both_faces(compare, [pass, O::Keep, O::Keep], read_mask, write_mask)
}

/// What an ordinary albedo draw of Halo 4 takes: mode 16, as the structure's
/// `set_fade_byte(255, 0, 0)` (M `0x14088BAD0`) sets it, which clears bits 4
/// to 7 where it draws. Its reference is [`ALBEDO_STENCIL_REFERENCE`].
pub fn albedo_stencil() -> StencilKey {
    h4_stencil_mode(16)
}

/// Whether a draw under `stencil` tests its fade against Halo 4's pattern:
/// mode 16, also where a read-only attachment turned its writes off.
pub fn h4_tests_fade(stencil: StencilKey) -> bool {
    let state = stencil.state();
    state.front.compare == C::GreaterEqual && state.read_mask == HALO4_PATTERN_BITS
}

/// The reference Halo 4's `set_fade_byte(byte, bits, inverted)` sets (Halo 4
/// Sapien `0x140C96220`, Halo 2 Anniversary `0x140C9A8B0`): the byte's high
/// nibble under the high bits of `bits`.
pub const fn h4_fade_value(byte: u8, bits: u32) -> u32 {
    (bits & HALO4_FLAG_BITS) | (byte >> 4) as u32
}

/// The stencil reference a draw of fade `byte` takes, `bits` being what the
/// pass marks its pixels with. `None`: the draw is left out.
///
/// - Halo 3 (`rasterizer_stipple_set_fade_byte` `0x1408614F0`): the fade in 32
///   steps under the flags. Byte 0 must be left out (`0x1407F4F00`): its step
///   would still keep two pixels of each 8×8 tile.
/// - ODST: the draw's flags, whatever the byte: the draw before it did the
///   choosing. Byte 0 is left out before either (`0x1409403D0`). Bit 0 stays
///   clear, so that drawing a pixel takes the mark off it.
/// - Reach (`0x140BD2BD0`): `(bits & 0xF8) | (3 x byte + 253) / 254`. Byte 0 is
///   left out, inverted byte 255.
/// - Halo 4 and Halo 2 Anniversary: [`h4_fade_value`]. Byte 0 is left out
///   (Halo 4 Sapien `0x140C7C6A0`, `0x140C7AD10`); inverted it draws whole, and
///   nothing is left out.
pub fn fade_reference(mode: StippleMode, byte: u8, bits: u32) -> Option<u32> {
    match mode {
        StippleMode::Halo3 => (byte > 0).then_some((bits & HALO3_FLAG_BITS) | u32::from(byte >> 3)),
        StippleMode::OdstPairs => (byte > 0).then_some(bits & !1),
        StippleMode::Reach { inverted } => {
            let draw = set_fade_byte(byte, bits, inverted);
            draw.draws.then_some(draw.reference)
        }
        StippleMode::Halo4 { inverted } => (inverted || byte > 0).then_some(h4_fade_value(byte, bits)),
    }
}

/// The state a full-screen stage lays part of a pattern with: the reference
/// written under `write_mask` wherever its shader keeps the pixel, no color,
/// depth neither tested nor written.
pub(crate) fn pattern_state(write_mask: u32) -> PassState {
    PassState {
        depth_write: false,
        depth_compare: CompareKey::new(C::Always),
        stencil: both_faces(C::Always, [O::Replace, O::Keep, O::Keep], 0x00, write_mask),
        cull: CullKey::NONE,
        write_mask: [0; 4],
        ..PassState::default()
    }
}

/// The stage that lays `reference` under `write_mask` where `shader` keeps the
/// pixel ([`pattern_state`]), for the tests of the frame.
#[cfg(test)]
pub(crate) fn pattern_stage(shader: ShaderId, write_mask: u32, reference: u32) -> StageDesc {
    StageDesc {
        targets: TargetSet { depth: Some(TargetRef::Depth), ..TargetSet::default() },
        state: Some(pattern_state(write_mask)),
        stencil_reference: reference,
        ..StageDesc::full_screen(StageId::StipplePattern, FullScreenStage { shader: FullScreenShader::One(shader), constants: None })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `(compare, pass, fail, depth fail, read, write)` of a mode; both faces
    /// must be alike.
    fn row(key: StencilKey) -> (C, O, O, O, u32, u32) {
        let state = key.state();
        assert_eq!(state.back, state.front);
        let face = state.front;
        (face.compare, face.pass_op, face.fail_op, face.depth_fail_op, state.read_mask, state.write_mask)
    }

    /// The stencil after a draw of `reference` under `key` over `stored`, as
    /// the device works it out with the depth test passing; `None`: the pixel
    /// is not drawn.
    fn draw(key: StencilKey, reference: u32, stored: u32) -> Option<u32> {
        let state = key.state();
        let (asked, there) = (reference & state.read_mask, stored & state.read_mask);
        let passes = match state.front.compare {
            C::Never => false,
            C::Less => asked < there,
            C::Equal => asked == there,
            C::LessEqual => asked <= there,
            C::Greater => asked > there,
            C::NotEqual => asked != there,
            C::GreaterEqual => asked >= there,
            C::Always => true,
        };
        let written = match state.front.pass_op {
            O::Replace => reference,
            O::Zero => 0,
            _ => stored,
        };
        passes.then_some((stored & !state.write_mask) | (written & state.write_mask))
    }

    #[test]
    fn a_shadow_volume_marks_what_is_inside_and_takes_the_dither_off() {
        let mode = |mode: ShadowVolumeMode| row(mode.key());
        assert_eq!(mode(ShadowVolumeMode::FarFaces), (C::Always, O::Zero, O::Zero, O::Replace, 0x00, 0x7F));
        assert_eq!(mode(ShadowVolumeMode::NearFaces), (C::Equal, O::Keep, O::Keep, O::Zero, 0xFF, 0x7F));
        assert_eq!(mode(ShadowVolumeMode::Marked), (C::Equal, O::Zero, O::Keep, O::Keep, 0xFF, 0x7F));
        // Behind the far faces they pass the depth test: no mark, no dither.
        let behind = draw(ShadowVolumeMode::FarFaces.key(), SHADOW_VOLUME_MARK, 0x35).unwrap();
        assert_eq!(behind, 0);
        assert_eq!(draw(ShadowVolumeMode::Marked.key(), SHADOW_VOLUME_MARK, behind), None);
        // Inside, the near faces pass it and keep the mark for one draw.
        let inside = draw(ShadowVolumeMode::NearFaces.key(), SHADOW_VOLUME_MARK, SHADOW_VOLUME_MARK).unwrap();
        assert_eq!(inside, SHADOW_VOLUME_MARK);
        assert_eq!(draw(ShadowVolumeMode::Marked.key(), SHADOW_VOLUME_MARK, inside), Some(0));
        assert_eq!(inside & HALO3_DITHER_BITS, 0);
    }

    #[test]
    fn halo3_tests_the_dither_and_writes_the_flags() {
        assert_eq!(row(StencilMode::Halo3.key()), (C::GreaterEqual, O::Replace, O::Keep, O::Keep, 0x1F, 0xE0));
    }

    /// ODST's table as `0x14090E330` and `0x14090E600` set it, and a pair of
    /// draws by hand: the first marks bit 0, the second draws there alone and
    /// takes the mark off, so nothing after it borrows the mark.
    #[test]
    fn an_odst_pair_sets_and_uses_up_its_mark() {
        let mode = |mode| row(StencilMode::Odst(mode).key());
        assert_eq!(mode(OdstStencilMode::StipplePrePass), (C::Always, O::Replace, O::Keep, O::Keep, 0x00, 0x01));
        assert_eq!(mode(OdstStencilMode::ObjectStipple), (C::NotEqual, O::Replace, O::Keep, O::Keep, 0x01, 0xE1));
        assert_eq!(mode(OdstStencilMode::ObjectNoStipple), (C::Always, O::Replace, O::Keep, O::Keep, 0x00, 0xE0));
        assert_eq!(mode(OdstStencilMode::ObjectRendering), (C::Always, O::Replace, O::Keep, O::Keep, 0xFF, 0xFF));
        assert_eq!(mode(OdstStencilMode::Decals), (C::NotEqual, O::Keep, O::Keep, O::Keep, 0x20, 0x00));

        let own = stencil_mode(OdstStencilMode::ObjectStipple);
        let reference = fade_reference(StippleMode::OdstPairs, 100, 0x21).unwrap();
        assert_eq!(draw(own, reference, 0x40), None, "no mark");
        let marked = draw(stipple_state().stencil, 1, 0x40).unwrap();
        assert_eq!(marked, 0x41);
        let drawn = draw(own, reference, marked).unwrap();
        assert_eq!(drawn, 0x20);
        assert_eq!(draw(own, reference, drawn), None, "the mark is used up");
    }

    #[test]
    fn the_stipple_entry_writes_the_mark_alone() {
        let state = stipple_state();
        // ODST Sapien 0x1408E4B20 keeps the part's own depth write and cull.
        assert_eq!((state.write_mask, state.depth_write, state.cull), ([0; 4], true, PassState::opaque().cull));
        assert_eq!(state.depth_compare, PassState::opaque().depth_compare);
        assert_eq!(state.stencil, stencil_mode(OdstStencilMode::StipplePrePass));
    }

    #[test]
    fn reach_modes_follow_the_table() {
        let mode = |mode| row(StencilMode::Reach(mode).key());
        assert_eq!(mode(2), (C::Always, O::Zero, O::Zero, O::Replace, 0x00, 0x80));
        assert_eq!(mode(3), (C::Equal, O::Keep, O::Keep, O::Zero, 0x80, 0x80));
        assert_eq!(mode(9), (C::Always, O::Replace, O::Keep, O::Keep, 0x00, 0xA0));
        assert_eq!(mode(10), (C::NotEqual, O::Keep, O::Keep, O::Keep, 0x20, 0x00));
        assert_eq!(mode(16), (C::Greater, O::Replace, O::Keep, O::Keep, 0x07, 0xF8));
        assert_eq!(mode(20), (C::LessEqual, O::Replace, O::Keep, O::Keep, 0x07, 0xF8));
        assert_eq!(mode(29), (C::Always, O::Replace, O::Keep, O::Keep, 0x00, 0x10));
        assert_eq!(mode(30), (C::Equal, O::Zero, O::Keep, O::Keep, 0x10, 0x10));
        assert_eq!(mode(31), (C::NotEqual, O::Keep, O::Keep, O::Keep, 0x80, 0x00));
        for none in [0, 34, u8::MAX] {
            assert_eq!(reach_stencil_mode(none), StencilKey::NONE);
        }
    }

    /// Fur's shells draw where its base marked bit 4, once.
    #[test]
    fn a_fur_shell_uses_up_the_mark_of_its_base() {
        let marked = draw(reach_stencil_mode(29), 0x10, 0xA4).unwrap();
        assert_eq!(marked, 0xB4);
        assert_eq!(draw(reach_stencil_mode(30), 0x10, marked), Some(0xA4));
        assert_eq!(draw(reach_stencil_mode(30), 0x10, 0xA4), None);
    }

    /// A whole decorator stamps bits 4 to 7 with 0xA, and mode 25 passes there
    /// alone; the structure clears them again, over any pattern value.
    #[test]
    fn halo4_decorators_stamp_what_the_single_pass_asks_for() {
        assert_eq!(row(h4_stencil_mode(16)), (C::GreaterEqual, O::Replace, O::Keep, O::Keep, 0x0F, 0xF0));
        assert_eq!(row(h4_stencil_mode(20)), (C::LessEqual, O::Replace, O::Keep, O::Keep, 0x0F, 0xF0));
        for pattern in 0..16 {
            let stamped = draw(h4_stencil_mode(16), DECORATOR_STENCIL_REFERENCE, pattern).unwrap();
            assert_eq!(stamped, 0xA0 | pattern);
            assert!(draw(h4_stencil_mode(25), 0x80, stamped).is_some());
            assert!(draw(h4_stencil_mode(29), 0x80, stamped).is_none());
            let over = draw(albedo_stencil(), ALBEDO_STENCIL_REFERENCE, stamped).unwrap();
            assert_eq!(over, pattern);
            assert!(draw(h4_stencil_mode(25), 0x80, over).is_none());
            assert!(draw(h4_stencil_mode(29), 0x80, over).is_some());
        }
        assert_eq!(h4_fade_value(255, 0), ALBEDO_STENCIL_REFERENCE);
        assert_eq!(h4_fade_value(255, 160), DECORATOR_STENCIL_REFERENCE);
        assert_eq!(h4_stencil_mode(0), StencilKey::NONE);
    }

    #[test]
    fn only_halo4s_mode_16_tests_its_fade() {
        let read_only = {
            let state = albedo_stencil().state();
            StencilKey::new(&wgpu::StencilState { write_mask: 0, ..state })
        };
        assert!(h4_tests_fade(albedo_stencil()) && h4_tests_fade(read_only));
        for other in [h4_stencil_mode(20), h4_stencil_mode(25), StencilMode::Halo3.key(), StencilKey::NONE] {
            assert!(!h4_tests_fade(other));
        }
    }

    /// Each engine's step at both ends and beside its limits, and that the
    /// tested bits are the fade's alone.
    #[test]
    fn a_fade_byte_becomes_each_games_reference() {
        let halo3 = |byte, bits| fade_reference(StippleMode::Halo3, byte, bits);
        assert_eq!([1, 7, 8, 254, 255].map(|byte| halo3(byte, 0)), [0, 0, 1, 31, 31].map(Some));
        assert_eq!(halo3(255, 0x20), Some(0x3F));
        assert_eq!(halo3(127, 0x3F), Some(0x2F), "a whole draw's step gives way to the byte's");

        let odst = |byte, bits| fade_reference(StippleMode::OdstPairs, byte, bits);
        assert_eq!([1, 128, 255].map(|byte| odst(byte, 0x20)), [Some(0x20); 3]);
        assert_eq!(odst(9, 0xFF), Some(0xFE));

        let reach = |byte, bits| fade_reference(StippleMode::Reach { inverted: false }, byte, bits);
        assert_eq!([1, 84, 85, 169, 170, 254, 255].map(|byte| reach(byte, 0)), [1, 1, 2, 2, 3, 3, 4].map(Some));
        assert_eq!(reach(128, 0xFF), Some(0xF8 | 2));

        let halo4 = |byte, bits| fade_reference(StippleMode::Halo4 { inverted: false }, byte, bits);
        assert_eq!([1, 15, 16, 254, 255].map(|byte| halo4(byte, 0)), [0, 0, 1, 15, 15].map(Some));
        assert_eq!(halo4(0x7F, 160), Some(0xA7));
    }

    /// Byte 0 draws nothing. The other half of a fade is whole there; Reach
    /// leaves that half out once the first is whole.
    #[test]
    fn a_draw_that_shows_nothing_is_left_out() {
        for mode in [
            StippleMode::Halo3,
            StippleMode::OdstPairs,
            StippleMode::Reach { inverted: false },
            StippleMode::Halo4 { inverted: false },
        ] {
            assert_eq!(fade_reference(mode, 0, 0xA0), None, "{mode:?}");
            assert!(fade_reference(mode, 1, 0xA0).is_some(), "{mode:?}");
        }
        let reach = StippleMode::Reach { inverted: true };
        assert_eq!([0, 254, 255].map(|byte| fade_reference(reach, byte, 160)), [Some(0xA0), Some(0xA3), None]);
        let halo4 = StippleMode::Halo4 { inverted: true };
        assert_eq!([0, 255].map(|byte| fade_reference(halo4, byte, 160)), [Some(0xA0), Some(0xAF)]);
    }

    #[test]
    fn a_pattern_stage_touches_nothing_but_its_stencil_bits() {
        let shader = blam_shade::stage::ShaderStage::wgsl("pattern test", "", "main").id();
        let stage = pattern_stage(shader, 0x04, 0xFF);
        assert_eq!(stage.targets, TargetSet { color: Vec::new(), depth: Some(TargetRef::Depth), inputs: Vec::new() });
        assert!(stage.clear.is_none() && !stage.depth_read_only);
        let state = stage.state.unwrap();
        assert!(!state.depth_write && state.write_mask == [0; 4] && state.depth_compare == CompareKey::new(C::Always));
        assert_eq!(draw(state.stencil, stage.stencil_reference, 0xA2), Some(0xA6));
    }
}
