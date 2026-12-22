//! Halo CE's color correction, the last stage of a frame of a scenario with
//! the flag `color correction (ntsc->srgb)`: the finished picture, the lens
//! flares, the screen effects and the helper lines with it, goes from the
//! phosphors of an NTSC television to those of an sRGB screen.
//!
//! Sapien draws it from `0x5F7FA0` with pixel shader 7, `corr_22` of
//! `color_correction.psh`, while bit 4 of the scenario's flags is set (+62, set
//! at `0x5F8000`). Without the flag there is no stage, no target and no shader.

use std::sync::Arc;

use blam_shade::stage::ShaderStage;

use crate::main::preview_load::LoadCx;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_stages::{Content, FrameDesc, FullScreenShader, FullScreenStage, StageDesc, TargetDesc, TargetRef, TargetSet};

/// `corr_22`. A channel the matrix takes below 0 is 0 before the root, which has
/// no value there.
const COLOR_CORRECTION_WGSL: &str = r"
@group(0) @binding(0) var picture: texture_2d<f32>;

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let c = textureLoad(picture, vec2<i32>(frag.xy), 0);
    let l = pow(c.rgb, vec3<f32>(2.2));
    let m = vec3<f32>(
        dot(vec3<f32>(1.48584, -0.40334, -0.08251), l),
        dot(vec3<f32>(-0.02512, 0.95416, 0.07096), l),
        dot(vec3<f32>(-0.02723, -0.04408, 1.07131), l));
    return vec4<f32>(pow(max(m, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2)), c.a);
}
";

pub(super) struct ColorCorrection {
    shader: Arc<ShaderStage>,
}

impl ColorCorrection {
    /// `None` for a scenario without the flag, and for an object alone.
    pub(super) fn of(cx: &LoadCx<'_>) -> Option<Self> {
        Self::when_enabled(cx.level.is_some_and(|level| level.scenario.settings.flags.color_correction))
    }

    fn when_enabled(enabled: bool) -> Option<Self> {
        enabled.then(Self::new)
    }

    fn new() -> Self {
        Self { shader: ShaderStage::wgsl("halo 1 color correction", COLOR_CORRECTION_WGSL, "fs_main") }
    }

    /// Behind every other stage of `frame`: the picture into a target of its
    /// own, and from there corrected back.
    pub(super) fn append(&self, frame: &mut FrameDesc) {
        let copy = TargetRef::Frame(TargetId::Composited);
        frame.targets.push(TargetDesc::full(TargetId::Composited, wgpu::TextureFormat::Rgba8Unorm));
        frame.stages.push(StageDesc::copy(StageId::FrameCopy, TargetRef::Ldr, copy));
        let stage = FullScreenStage { shader: FullScreenShader::One(self.shader.id()), constants: None };
        frame.stages.push(StageDesc {
            targets: TargetSet { color: vec![TargetRef::Ldr], depth: None, inputs: vec![copy] },
            content: Content::Overwrite,
            ..StageDesc::full_screen(StageId::Composite, stage)
        });
        frame.shaders.push(Arc::clone(&self.shader));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::render_stages::StageKind;

    /// What the shader makes of a color of 8 bits a channel, with the matrix read
    /// from its own text.
    fn corrected(color: [u8; 3]) -> [i32; 3] {
        let rows: Vec<[f32; 3]> = COLOR_CORRECTION_WGSL
            .lines()
            .filter_map(|line| line.trim().strip_prefix("dot(vec3<f32>("))
            .filter_map(|line| line.split_once(')'))
            .map(|(row, _)| {
                let numbers: Vec<f32> = row.split(',').filter_map(|number| number.trim().parse().ok()).collect();
                <[f32; 3]>::try_from(numbers).expect("three numbers a row")
            })
            .collect();
        assert_eq!(rows.len(), 3);
        let linear = color.map(|channel| (f32::from(channel) / 255.0).powf(2.2));
        std::array::from_fn(|channel| {
            let sum: f32 = rows[channel].iter().zip(linear).map(|(factor, value)| factor * value).sum();
            (sum.max(0.0).powf(1.0 / 2.2) * 255.0).round() as i32
        })
    }

    #[test]
    fn the_matrix_moves_colors_and_leaves_gray() {
        let near = |made: [i32; 3], wanted: [i32; 3]| {
            assert!(made.iter().zip(wanted).all(|(made, wanted)| (made - wanted).abs() <= 1), "{made:?}, not {wanted:?}");
        };
        near(corrected([102, 76, 51]), [113, 74, 47]);
        near(corrected([128, 153, 204]), [105, 158, 208]);
        near(corrected([90, 90, 90]), [90, 90, 90]);
        assert_eq!(corrected([0, 255, 0])[0], 0, "a channel below 0 is black");
    }

    #[test]
    fn it_reads_a_copy_of_the_finished_picture() {
        assert!(ColorCorrection::when_enabled(false).is_none());
        let mut frame = FrameDesc { stages: vec![StageDesc::clear(StageId::HelpersOver)], ..FrameDesc::default() };
        ColorCorrection::when_enabled(true).expect("enabled by the scenario").append(&mut frame);
        assert_eq!(frame.targets.len(), 1);
        assert_eq!(frame.shaders.len(), 1);
        let ids: Vec<StageId> = frame.stages.iter().map(|stage| stage.id).collect();
        assert_eq!(ids, [StageId::HelpersOver, StageId::FrameCopy, StageId::Composite]);
        let copy = TargetRef::Frame(TargetId::Composited);
        assert!(matches!(frame.stages[1].kind, StageKind::Copy { from: TargetRef::Ldr, to } if to == copy));
        assert_eq!(frame.stages[2].targets.inputs, [copy]);
    }
}
