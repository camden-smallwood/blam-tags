//! Halo 3's stipple fade: the dither each view lays in the stencil, which
//! every structure and object draw tests its fade byte against. ODST has a
//! draw before each fading part's own instead
//! ([`rasterizer_stipple_odst`](crate::rasterizer::rasterizer_stipple_odst)).
//!
//! `rasterizer_stipple_initialize` (halo3_sapien 0x140861210) runs right
//! before `render_albedo`. It clears the stencil, then draws six full-screen
//! quads through `stencil_stipple.hlsl` in stencil mode 1, each writing one
//! stencil bit where its pattern has it ([`StipplePattern`]). Nothing here has
//! touched the stencil since the frame's clear, so the six quads alone are
//! drawn. A frame whose visible parts are all whole leaves them out: a whole
//! draw passes over a cleared stencil as it does over the dither.
//!
//! `rasterizer_stipple_set_fade_byte` (0x1408614F0) then draws a part in
//! stencil mode 16 ([`StencilMode::Halo3`]) with the reference
//! `(byte >> 3) + flags` ([`fade_reference`]). The mode (0x14080B440) keeps
//! the pixels whose low five bits are at most the reference's, and writes the
//! reference's high three. A structure instance calls it for each part
//! (0x1407F4F00), its transparent parts included (0x1407F59F0), and an object
//! for each context it draws (0x14085DD90, transparents 0x14085E7A0).
//!
//! The object shadows, drawn after the static lighting (`c_player_view::render`
//! 0x1407EA350), mark their boxes in the same stencil and take the dither off
//! (`ShadowVolumeMode`), so a faded transparent part draws whole there.
//!
//! [`StencilMode::Halo3`]: crate::rasterizer::rasterizer_stencil_modes::StencilMode::Halo3
//! [`fade_reference`]: crate::rasterizer::rasterizer_stencil_modes::fade_reference

use blam_shade::shader_library::engine_shaders::HALO3_STENCIL_STIPPLE;
use blam_sim::render::render_view::View;

use crate::main::preview_load::{LoadCx, LoadError};
use crate::rasterizer::rasterizer_stipple_reach::pattern_pass;
use crate::render::render_frame_ids::StageId;
use crate::render::render_mesh::MeshPart;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{DrawOverrides, StageDesc, TargetRef, TargetSet};
use crate::render::screen_postprocess::{SCREEN_QUAD, ScreenQuad, corner_mesh};
use crate::render_methods::render_method_submit::MaterialEntry;

/// The quads, from stencil bit 0: `block_size` in pixels, and `odd_bits`, where
/// the bit is `x ^ y` and not `y` alone. The rows count from the picture's
/// bottom, where our targets begin.
const QUADS: [(f32, bool); 6] = [(4.0, false), (4.0, true), (2.0, false), (2.0, true), (1.0, false), (1.0, true)];

/// The six quads: one triangle, drawn with a material for each bit. The bits
/// lie apart, so their order does not matter.
#[derive(Debug, Clone, Copy)]
pub struct StipplePattern {
    quads: ScreenQuad,
}

impl StipplePattern {
    /// Over the merged scene. `None`, with a note, if the kit's shader is of
    /// no use: a fading part then draws whole.
    pub(crate) fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let materials = cx.materials()?;
        let passes = (0..).zip(QUADS).map(|(bit, (block_size, odd_bits))| pattern_pass(materials, HALO3_STENCIL_STIPPLE, 1 << bit, block_size, odd_bits));
        let passes = passes.collect::<Result<Vec<_>, _>>();
        let mut passes = match passes {
            Ok(passes) => passes.into_iter(),
            Err(why) => {
                cx.note(format!(r"fading parts draw whole (shaders\stencil_stipple_hlsl): {why}"));
                return Ok(None);
            }
        };
        let Some(first) = passes.next() else { return Ok(None) };
        let others: Vec<_> = passes.map(|passes| sink.material(MaterialEntry { passes, origin: None, wants_scope_camera: false })).collect();
        let quads = ScreenQuad::on(sink, SCREEN_QUAD, first, |material| {
            let mut mesh = corner_mesh(material);
            mesh.parts.extend(others.into_iter().map(|material| MeshPart::new(0, 3, material)));
            mesh
        });
        Ok(Some(Self { quads }))
    }

    /// Stands between the frame's clear and the decorators that open
    /// `render_albedo`. Only for a frame that draws a faded part.
    pub(crate) fn stage(&self, view: &View) -> StageDesc {
        let targets = TargetSet { depth: Some(TargetRef::Depth), ..TargetSet::default() };
        StageDesc { stencil_reference: 0xFF, ..self.quads.draw(StageId::StipplePattern, view, targets, &[], DrawOverrides::default()) }
    }
}

#[cfg(test)]
mod tests {
    use blam_shade::shader_library::{PassRequest, ShaderLibrary, ShaderLibraryConfig};
    use blam_sim::render_methods::shader_files::TagShaderFiles;
    use blam_sim::tag_files::test_kits;
    use blam_tags::game::GameId;

    use super::*;
    use crate::rasterizer::rasterizer_states::StencilKey;
    use crate::rasterizer::rasterizer_stencil_modes::{HALO3_DITHER_BITS, StencilMode, fade_reference, pattern_state};
    use crate::rasterizer::rasterizer_stipple_reach::stencil_test;
    use crate::render::render_stages::StippleMode;

    /// The stencil the six quads leave on the 8×8 tile of a cleared surface, by
    /// `stencil_stipple.hlsl`'s rule and their own states.
    fn tile() -> [u32; 64] {
        std::array::from_fn(|at| {
            let (x, y) = ((at % 8) as f32 + 0.5, (at / 8) as f32 + 0.5);
            (0..).zip(QUADS).fold(0, |stencil, (bit, (block, odd))| {
                let [x, y] = [x, y].map(|place| (place / block % 2.0).floor());
                let kept = if odd { (x - y).abs() } else { y } >= 0.5;
                let write = pattern_state(1 << bit).stencil.state().write_mask;
                if kept { stencil | (0xFF & write) } else { stencil }
            })
        })
    }

    /// Each fade byte keeps two pixels of the 8×8 tile per level, as ODST's
    /// 0–31 dither does; a whole draw keeps them all. Read-only passes keep
    /// the same pixels.
    #[test]
    fn a_fade_byte_keeps_its_share_of_the_tile() {
        let mode = StencilMode::Halo3.key();
        let lit = StencilKey::new(&wgpu::StencilState { write_mask: 0, ..mode.state() });
        let tile = tile();
        let kept = |stencil: StencilKey, reference: u32| tile.iter().filter(|&&pattern| stencil_test(stencil, reference, pattern)).count();
        for byte in 1..=u8::MAX {
            let share = 2 * (usize::from(byte >> 3) + 1);
            for bits in [0, 0x20] {
                let reference = fade_reference(StippleMode::Halo3, byte, bits).unwrap();
                assert_eq!(kept(mode, reference), share, "byte {byte}, bits {bits}");
                assert_eq!(kept(lit, reference), share, "byte {byte}, bits {bits}, read only");
            }
        }
        assert_eq!(kept(mode, 0x1F), 64);
        assert_eq!(kept(mode, 0), 2, "so byte 0 must be left out, not drawn");
        // A lower byte's pixels are among a higher one's.
        for pattern in tile {
            let level = (0..32).find(|&level| stencil_test(mode, level, pattern)).unwrap();
            assert_eq!(level, pattern & HALO3_DITHER_BITS);
        }
    }

    /// A frame without the dither draws whole parts as one with it does.
    #[test]
    fn a_whole_draw_needs_no_dither() {
        let mode = StencilMode::Halo3.key();
        let whole = fade_reference(StippleMode::Halo3, u8::MAX, 0).unwrap();
        assert!(stencil_test(mode, whole, 0) && tile().iter().all(|&pattern| stencil_test(mode, whole, pattern)));
    }

    /// The stage lays all bits over the depth buffer's stencil and nothing else.
    #[test]
    fn the_stage_writes_the_stencil_alone() {
        let stage = StipplePattern { quads: ScreenQuad::placed(7, SCREEN_QUAD) }.stage(&View::default());
        assert_eq!((stage.id, stage.stencil_reference), (StageId::StipplePattern, 0xFF));
        assert!(stage.targets.color.is_empty() && stage.reads.is_empty() && !stage.depth_read_only);
        assert_eq!(stage.targets.depth, Some(TargetRef::Depth));
        let written = (0..QUADS.len()).map(|bit| pattern_state(1 << bit)).fold(0, |bits, state| {
            assert!(!state.depth_write && state.write_mask == [0; 4]);
            bits | state.stencil.state().write_mask
        });
        assert_eq!(written, 0x3F);
    }

    /// The kit's shader holds the two names each quad sets.
    #[test]
    fn the_kits_shader_names_what_the_quads_set() {
        let Some(kit) = test_kits::kit(GameId::Halo3) else { return };
        let tags = kit.tags();
        let shaders = ShaderLibrary::new(ShaderLibraryConfig::default());
        let session = shaders.session(TagShaderFiles::new(&tags));
        let pass = session.pass(&PassRequest::Engine { shader: HALO3_STENCIL_STIPPLE, case: 0 }).expect("the kit's stipple translates");
        for name in ["block_size", "odd_bits"] {
            assert!(pass.interface.members().any(|(_, member)| member.name == name), "{name}");
        }
    }
}
