//! Reach's stipple cross-fade: the stencil pattern the frame lays and the
//! fade byte every draw tests against it (instances in their imposter
//! transition band, instance imposters, a decorator LOD's two levels). One
//! mechanism for every Reach layer that fades this way.
//!
//! # The pattern (`rasterizer_stipple_initialize`, X `0x827630D8`, Sapien
//! `0x140BD2BA0`)
//!
//! `c_player_view::render` (X `0x82729D1C`) lays it twice: after the
//! initial clear (before the z prepass) and after the screen shadow buffer
//! (before the mask goes onto the single-pass output), the SSAO's stamp
//! having written the low bits (mode 32 writes 0xF7). Each time the whole
//! stencil is cleared to 0 (Sapien `0x140BD2920`, `0x140B04FB0`), then
//! explicit 45 (`explicit\stencil_stipple`) runs twice, for bit 0 and bit 1.
//! Together they leave `((y & 2) >> 1) | ((x ^ y) & 2)` at pixel `(x, y)`:
//! 0–3 over a 4×4 tile, bit 2 clear. [`StipplePattern`] draws it.
//!
//! # The fade (`rasterizer_stipple_set_fade_byte`, X `0x827634C8`)
//!
//! `set_fade_byte(byte, bits, inverted)` sets stencil mode 16 (or 20
//! inverted) with value `bits & 0xF8 | ((3·byte + 253) / 254) & 7` and
//! reports `inverted ? byte < 255 : byte > 0` ([`set_fade_byte`]). Mode 16
//! compares GREATER, 20 LESSEQUAL, both on the low three bits (read 0x07),
//! replacing the high five (write 0xF8) (`g_stencil_mode_settings` X
//! `0x851B6220`, rows 16 and 20). The level `L` is 0–4, so a mode 16 draw
//! keeps the pixels where `L > pattern`, a mode 20 draw where `L ≤
//! pattern`: at one byte the two never overlap and together cover every
//! pixel (`stipple_passes`).
//!
//! Who calls it:
//! - every structure instance, once, just before the first of its parts that
//!   a pass draws (Sapien `0x140B64AE0` → `0x140B628E0` → `0x140BD2BD0`; the
//!   other opaque passes `0x140B633E0`, `0x140B63A10`, `0x140B63F70` the
//!   same), not inverted, with the instance's visibility byte
//!   (`add_single_structure_instance` X `0x82EEAB18`: `255 · pin(alpha)`) and
//!   the pass's bits: the z prepass (`render_shadows_generate` X
//!   `0x826ECC88`) 0, single-pass lighting (X `0x826EC688`) 160, albedo (X
//!   `0x826EC618`) 0, static lighting (X `0x826ECAC8`) 0;
//! - every cluster, before its own parts, with byte 255 (`0x140B62710`);
//! - every instance imposter (`c_imposter_renderer::render_instances` X
//!   `0x8278B7E8`), inverted, bits 160, with the byte its instance stored
//!   (`add_instance_impostor` X `0x82EEAB40`, called with the same alpha
//!   when it is below 1);
//! - a decorator LOD's level and its next (`c_decorator_lod_renderer::render`
//!   X `0x8275DB00`), bits 160.
//!
//! The byte is set where the instance stands in the walk over the clusters,
//! so a fading card's light is drawn there, never after everything. That is
//! why the reference belongs to the draw and a pass's faded instances have no
//! stage of their own.
//!
//! See-through parts take no pattern: the sorted list draws them in stencil
//! mode 0 (`0x140B62780` → `0x140B40630`), so a fading instance's draw whole,
//! and its byte only says whether they draw at all.

use std::sync::Arc;

use blam_shade::shader_library::engine_shaders::{EngineShaderId, REACH_STENCIL_STIPPLE};
use blam_shade::uniform_writer::UniformValue;
use blam_sim::render::render_view::View;

use crate::main::preview_load::{LoadCx, LoadError};
#[cfg(test)]
use crate::rasterizer::rasterizer_states::StencilKey;
use crate::rasterizer::rasterizer_stencil_modes::pattern_state;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{ClearValues, DrawOverrides, StageDesc, TargetRef, TargetSet};
use crate::render::screen_postprocess::{SCREEN_QUAD, ScreenQuad, corner_layout, corner_mesh};
use crate::render_methods::material_build::MaterialBuild;
use crate::render_methods::shader_pass::ShaderPass;

/// The stencil bits the pattern holds (the modes' read mask).
#[cfg(test)]
pub const PATTERN_BITS: u32 = 0x07;
/// The bits a fade draw writes (the modes' write mask).
pub const FADE_WRITE_BITS: u32 = 0xF8;
/// The bits the single-pass structure, the imposters and the decorators
/// pass (`160`).
pub const SINGLE_PASS_BITS: u32 = 0xA0;
/// Fade byte 255, greater than every value in the 4×4 stipple pattern.
pub(crate) const WHOLE_LEVEL: u32 = fade_level(u8::MAX);
/// Mode 16: the fade.
pub const MODE_FADE: u8 = 16;
/// Mode 20: the inverted fade.
pub const MODE_FADE_INVERTED: u8 = 20;

/// The pattern at pixel `(x, y)` (`explicit\stencil_stipple`): 0–3
/// over a 4×4 tile.
#[cfg(test)]
pub fn stipple_pattern(x: u32, y: u32) -> u32 {
    ((y & 2) >> 1) | ((x ^ y) & 2)
}

/// `alpha` as the visibility stores it: `255 · pin(alpha)`, cut and not
/// rounded (Sapien `0x140A54EA0`; `add_single_structure_instance`,
/// `add_instance_impostor`).
pub fn fade_byte(alpha: f32) -> u8 {
    (255.0 * alpha.clamp(0.0, 1.0)) as u8
}

/// The stipple level of `byte`: `((3·byte + 253) / 254) & 7`, 0–4.
pub const fn fade_level(byte: u8) -> u32 {
    (3 * byte as u32).div_ceil(254) & 7
}

/// The stencil value `set_fade_byte` sets: `bits & 0xF8 | level`.
pub fn fade_value(byte: u8, bits: u32) -> u32 {
    (bits & FADE_WRITE_BITS) | fade_level(byte)
}

/// What `rasterizer_stipple_set_fade_byte` decides for one draw.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FadeDraw {
    /// Its return: whether anything can pass (`byte > 0`, or `< 255`
    /// inverted).
    pub draws: bool,
    /// 16, or 20 inverted.
    pub mode: u8,
    /// The stencil reference ([`fade_value`]).
    pub reference: u32,
}

/// `rasterizer_stipple_set_fade_byte(byte, bits, inverted)` (X `0x827634C8`).
pub fn set_fade_byte(byte: u8, bits: u32, inverted: bool) -> FadeDraw {
    FadeDraw {
        draws: if inverted { byte < 255 } else { byte > 0 },
        mode: if inverted { MODE_FADE_INVERTED } else { MODE_FADE },
        reference: fade_value(byte, bits),
    }
}

/// Whether a draw at level `level` passes at pixel `(x, y)`: mode 16
/// `level > pattern`, mode 20 (`inverted`) `level ≤ pattern`.
#[cfg(test)]
pub fn stipple_passes(x: u32, y: u32, level: u32, inverted: bool) -> bool {
    let pattern = stipple_pattern(x, y);
    if inverted { level <= pattern } else { level > pattern }
}

/// The stencil test of `key` (both faces alike) with `reference` against
/// the stored `stencil`, as the device runs it: `(reference & read)
/// compare (stencil & read)`.
#[cfg(test)]
pub fn stencil_test(key: StencilKey, reference: u32, stencil: u32) -> bool {
    let state = key.state();
    let mask = state.read_mask;
    let (r, s) = (reference & mask, stencil & mask);
    use wgpu::CompareFunction as C;
    match state.front.compare {
        C::Never => false,
        C::Less => r < s,
        C::Equal => r == s,
        C::LessEqual => r <= s,
        C::Greater => r > s,
        C::NotEqual => r != s,
        C::GreaterEqual => r >= s,
        C::Always => true,
    }
}

// ---------------------------------------------------------------------------
// The pattern stages

/// The stencil's write mask and `odd_bits` of the two draws.
const PATTERN_PASSES: [(u32, bool); 2] = [(0x01, false), (0x02, true)];
/// `block_size`: pixels that a bit stays the same for.
const PATTERN_BLOCK: f32 = 2.0;

/// A draw of a game's `stencil_stipple` over the screen, for the stencil bits
/// `write_mask`. Halo 3's works as Reach's does.
pub(crate) fn pattern_pass(cx: &MaterialBuild<'_>, shader: EngineShaderId, write_mask: u32, block_size: f32, odd_bits: bool) -> Result<Arc<ShaderPass>, String> {
    ShaderPass::engine(cx, shader, 0)?
        .entry(SCREEN_QUAD)
        .layout(corner_layout().id())
        .state(pattern_state(write_mask))
        .value("block_size", UniformValue::Float(block_size))
        .value("odd_bits", UniformValue::Bool(odd_bits))
        .build()
}

fn pattern_passes(cx: &MaterialBuild<'_>) -> Result<Vec<Arc<ShaderPass>>, String> {
    PATTERN_PASSES.into_iter().map(|(write_mask, odd_bits)| pattern_pass(cx, REACH_STENCIL_STIPPLE, write_mask, PATTERN_BLOCK, odd_bits)).collect()
}

/// `rasterizer_stipple_initialize` (module doc).
pub struct StipplePattern {
    bits: Vec<ScreenQuad>,
}

impl StipplePattern {
    /// `None`: the kit has not the shader, and that was said. Then a fading
    /// instance draws whole.
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        match pattern_passes(cx.materials()?) {
            Ok(passes) => Ok(Some(Self { bits: passes.into_iter().map(|pass| ScreenQuad::on(sink, SCREEN_QUAD, pass, corner_mesh)).collect() })),
            Err(why) => {
                cx.note(format!("fading instances have no stipple: {why}"));
                Ok(None)
            }
        }
    }

    /// The stencil cleared, then a draw for each bit. The frame lays it twice.
    pub fn stages(&self, view: &View) -> Vec<StageDesc> {
        let clear = StageDesc {
            targets: TargetSet { depth: Some(TargetRef::Depth), ..TargetSet::default() },
            clear: Some(ClearValues { stencil: Some(0), ..ClearValues::default() }),
            ..StageDesc::clear(StageId::StipplePattern)
        };
        // The shader has a color, which its state writes nowhere.
        let targets = || TargetSet { color: vec![TargetRef::Frame(TargetId::Albedo)], depth: Some(TargetRef::Depth), inputs: Vec::new() };
        let draw = |bit: &ScreenQuad| StageDesc {
            stencil_reference: 0xFF,
            ..bit.draw(StageId::StipplePattern, view, targets(), &[], DrawOverrides::default())
        };
        std::iter::once(clear).chain(self.bits.iter().map(draw)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rasterizer::rasterizer_stencil_modes::reach_stencil_mode;
    use crate::render::render_stages::StageKind;

    /// The value `set_fade_byte` sets, per the decompile: whole is level 4,
    /// 0 is 0, the steps at 85 and 170; the bits keep only 0xF8. Control:
    /// a plain `byte / 64` gives another level at 170.
    #[test]
    fn the_fade_byte_sets_the_games_value() {
        assert_eq!(fade_value(255, 160), 0xA4);
        assert_eq!(fade_value(0, 160), 0xA0);
        assert_eq!([1u8, 84, 85, 169, 170, 254].map(fade_level), [1, 1, 2, 2, 3, 3]);
        assert_eq!(fade_value(128, 0xFF), 0xF8 | 2, "the low bits are the level's alone");
        assert_ne!(170 / 64, fade_level(170), "control: a plain quarter");
        assert_eq!(set_fade_byte(0, 0, false), FadeDraw { draws: false, mode: 16, reference: 0 });
        assert_eq!(set_fade_byte(255, 160, true), FadeDraw { draws: false, mode: 20, reference: 0xA4 });
        assert!(set_fade_byte(254, 160, true).draws && set_fade_byte(1, 0, false).draws);
        assert_eq!(fade_byte(1.0), 255);
        assert_eq!(fade_byte(0.999), 254, "truncated, not rounded");
    }

    /// Mode 16 and 20 match the X table, and at one byte an instance
    /// (mode 16, bits 0) and its imposter (mode 20, bits 160) cover each
    /// pixel of the laid pattern exactly once, for every byte. Control:
    /// two mode 16 draws overlap and leave holes.
    #[test]
    fn instance_and_imposter_cover_each_pixel_once() {
        let state = reach_stencil_mode(MODE_FADE_INVERTED).state();
        assert_eq!((state.front.compare, state.read_mask, state.write_mask), (wgpu::CompareFunction::LessEqual, 0x07, 0xF8));
        assert_eq!(state.front.pass_op, wgpu::StencilOperation::Replace);
        let (fade, inverted) = (reach_stencil_mode(MODE_FADE), reach_stencil_mode(MODE_FADE_INVERTED));
        let mut control_holes = 0;
        for byte in 0..=255u8 {
            let mut covered = 0;
            for y in 0..8 {
                for x in 0..8 {
                    // The pattern clears the whole stencil before it.
                    let stencil = stipple_pattern(x, y);
                    assert_eq!(stencil & !PATTERN_BITS, 0);
                    let instance = stencil_test(fade, fade_value(byte, 0), stencil);
                    let imposter = stencil_test(inverted, fade_value(byte, SINGLE_PASS_BITS), stencil);
                    assert_ne!(instance, imposter, "byte {byte} at ({x}, {y})");
                    assert_eq!(instance, stipple_passes(x, y, fade_level(byte), false));
                    covered += u32::from(instance);
                    if stencil_test(fade, fade_value(byte, 0), stencil) == stencil_test(fade, fade_value(255 - byte, 0), stencil) {
                        control_holes += 1;
                    }
                }
            }
            assert_eq!(covered, 16 * fade_level(byte), "a quarter of the pattern per level");
        }
        assert!(control_holes > 0, "control: two uninverted draws are not complementary");
    }

    /// The stencil goes to 0, then each bit has its draw.
    #[test]
    fn the_pattern_clears_the_stencil_first() {
        let pattern = StipplePattern { bits: vec![ScreenQuad::placed(0, SCREEN_QUAD), ScreenQuad::placed(1, SCREEN_QUAD)] };
        let stages = pattern.stages(&View::default());
        assert_eq!(stages.len(), 1 + PATTERN_PASSES.len());
        let cleared = stages[0].clear.expect("a clear");
        assert_eq!((cleared.stencil, cleared.depth, cleared.color), (Some(0), None, None));
        for stage in &stages[1..] {
            assert!(stage.clear.is_none() && matches!(stage.kind, StageKind::Draw(_)));
            assert_eq!((stage.id, stage.stencil_reference), (StageId::StipplePattern, 0xFF));
        }
    }

    /// The bit that `explicit\stencil_stipple` keeps at a pixel: of `y`, or of
    /// `x ^ y` for `odd_bits`. Both together are the pattern.
    #[test]
    fn the_two_draws_make_the_pattern() {
        for (x, y) in (0..8).flat_map(|y| (0..8).map(move |x| (x, y))) {
            let block = PATTERN_BLOCK as u32;
            let laid = PATTERN_PASSES.into_iter().filter(|&(_, odd)| ((if odd { x ^ y } else { y }) / block) & 1 != 0).map(|(bit, _)| bit).sum::<u32>();
            assert_eq!(laid, stipple_pattern(x, y), "({x}, {y})");
        }
    }

    /// With a Reach kit: its shader builds and has both constants.
    #[test]
    fn the_kits_shader_lays_the_pattern() {
        use blam_shade::shader_library::{ShaderLibrary, ShaderLibraryConfig};
        use blam_sim::tag_files::test_kits;
        use blam_tags::game::GameId;

        use crate::cache::texture_table::TextureTable;
        use crate::main::load_pool::RequestSink;
        use crate::render::render_world::MaterialStores;
        use crate::render_methods::material_build::PassStore;

        let Some(kit) = test_kits::kit(GameId::HaloReach) else { return };
        let tags = kit.tags();
        let stores = MaterialStores {
            shaders: ShaderLibrary::new(ShaderLibraryConfig::default()),
            passes: PassStore::default(),
            textures: TextureTable::new(kit),
            anisotropy_level: 1.0,
            sink: RequestSink::none(),
        };
        let session = stores.session(&tags);
        let cx = stores.build(GameId::HaloReach, &tags, &session);
        let passes = pattern_passes(&cx).unwrap_or_else(|why| panic!("{why}"));
        assert_eq!(passes.len(), PATTERN_PASSES.len());
    }
}
