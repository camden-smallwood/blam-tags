//! Halo CE's color correction, the last stage of a frame of a scenario with
//! the flag `color correction (ntsc->srgb)`: the finished picture, the lens
//! flares, the screen effects and the helper lines with it, goes from the
//! phosphors of an NTSC television to those of an sRGB screen.
//!
//! Sapien draws it from `0x5F7FA0`: pixel shader 7, `color_correction.psh`, on
//! the quad of `screen.vsh`. Its `c.x` is 1 while the flag of the scenario is
//! set (+62, read at `0x5F8000`), which chooses the shader's `corr_22`. Without
//! the flag there is no stage, no target and no shader.

use blam_shade::link_dx9::VERTEX_BANK;
use blam_shade::uniform_writer::UniformValue;
use blam_sim::render::render_view::View;

use crate::main::preview_load::{LoadCx, LoadError};
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_layer_filter::Layer;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{Content, DrawOverrides, FrameDesc, StageDesc, TargetDesc, TargetRef, TargetSet};
use crate::render::screen_postprocess::ScreenQuad;
use crate::render::screen_postprocess_halo1::{PIXEL_BANK, WHOLE_SCREEN, built, kit_pass, placed, screen_rows};
use crate::render_methods::render_method_submit::{EntryName, MaterialTexture};

const FILE: &str = "shaders\\psh\\color_correction.psh";
const CORRECTION: EntryName = EntryName("ce color correction");
/// The picture before it.
const COPY: TargetRef = TargetRef::Frame(TargetId::Composited);

pub(crate) struct ColorCorrection {
    quad: ScreenQuad,
}

impl ColorCorrection {
    /// `None` for a scenario without the flag, for an object alone, and for a
    /// kit without the shader.
    pub(crate) fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        if !cx.level.is_some_and(|level| level.scenario.settings.flags.color_correction) {
            return Ok(None);
        }
        let Some(pass) = kit_pass(cx, "screen.vsh", FILE, "main")? else { return Ok(None) };
        let pass = pass
            .entry(CORRECTION)
            .texture("s0", MaterialTexture::frame(COPY, SamplerState::point_clamp()))
            .value(VERTEX_BANK, UniformValue::Rows(&screen_rows(WHOLE_SCREEN, 0.0)))
            .value(PIXEL_BANK, UniformValue::Rows(&[[1.0, 0.0, 0.0, 0.0]]));
        Ok(built(cx, pass).map(|pass| Self { quad: placed(sink, CORRECTION, Layer::Structure, pass, true) }))
    }

    /// Behind every other stage of `frame`: the picture into a target of its
    /// own, and from there corrected back.
    pub(super) fn append(&self, view: &View, frame: &mut FrameDesc) {
        frame.targets.push(TargetDesc::full(TargetId::Composited, wgpu::TextureFormat::Rgba8Unorm));
        frame.stages.push(StageDesc::copy(StageId::FrameCopy, TargetRef::Ldr, COPY));
        let targets = TargetSet { color: vec![TargetRef::Ldr], ..TargetSet::default() };
        frame.stages.push(StageDesc { content: Content::Overwrite, ..self.quad.draw(StageId::Composite, view, targets, &[COPY], DrawOverrides::default()) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::render_stages::StageKind;
    use crate::render::screen_postprocess_halo1::assert_kit_pass;

    #[test]
    fn it_reads_a_copy_of_the_finished_picture() {
        let mut frame = FrameDesc { stages: vec![StageDesc::clear(StageId::HelpersOver)], ..FrameDesc::default() };
        ColorCorrection { quad: ScreenQuad::placed(0, CORRECTION) }.append(&View::default(), &mut frame);
        assert_eq!(frame.targets.len(), 1);
        let ids: Vec<StageId> = frame.stages.iter().map(|stage| stage.id).collect();
        assert_eq!(ids, [StageId::HelpersOver, StageId::FrameCopy, StageId::Composite]);
        assert!(matches!(frame.stages[1].kind, StageKind::Copy { from: TargetRef::Ldr, to } if to == COPY));
        assert!(frame.stages[2].reads.iter().any(|(target, _)| *target == COPY));
    }

    #[test]
    fn the_kits_shader_has_what_the_pass_sets() {
        assert_kit_pass("screen.vsh", FILE, "main", 1, &["s0"]);
    }
}
