//! Halo 3's ambient occlusion (`render_ssao`, 0x140845880), right after the
//! albedo: the corners of the depth buffer, blurred twice, darken the albedo.
//!
//! Three full-screen passes over full-size targets of 8 bits: the occlusion from
//! the depth and the normals, its blur, and the same blur once more, multiplied
//! into the albedo. ODST has none of it. Reach's is `render_ssao_reach.rs`.
//!
//! The shader takes the depth buffer's raw value for a distance, as the game's
//! does.

use std::fmt::Write as _;

use blam_sim::render::camera_fx_settings::SsaoConstants;
use blam_tags::game::GameId;

use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::rasterizer::rasterizer_states::{BlendKey, PassState};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::Halo3Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{TargetDesc, TargetRef};
use crate::render::screen_postprocess::ScreenPass;
use crate::render::views::game_views::Halo3Game;

/// Stages only in a view whose camera effects switch the occlusion on
/// (`CameraFxValues::runs_ssao`).
#[derive(Debug)]
pub struct Halo3Ssao {
    occlusion: ScreenPass,
    blur: ScreenPass,
}

const OCCLUSION: TargetRef = TargetRef::Frame(TargetId::SsaoLow);
const BLURRED: TargetRef = TargetRef::Frame(TargetId::SsaoMask);
const ALBEDO: TargetRef = TargetRef::Frame(TargetId::Albedo);
const NORMAL: TargetRef = TargetRef::Frame(TargetId::Normal);

/// `_alpha_blend_multiply`.
fn multiply() -> BlendKey {
    let multiply = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Dst, dst_factor: wgpu::BlendFactor::Zero, operation: wgpu::BlendOperation::Add };
    BlendKey::new(Some(wgpu::BlendState { color: multiply, alpha: multiply }))
}

impl Halo3Ssao {
    /// `None` outside Halo 3 and in a level whose throttles forbid it.
    pub fn load(cx: &LoadCx<'_>, _sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let forbidden = cx.level.is_some_and(|level| level.throttles.set.flags.disable_ssao);
        if cx.game != Some(GameId::Halo3) || forbidden {
            return Ok(None);
        }
        let ssao = Self::new();
        for pass in [&ssao.occlusion, &ssao.blur] {
            cx.sink.stage(pass.stage());
        }
        Ok(Some(ssao))
    }

    fn new() -> Self {
        Self { occlusion: ScreenPass::new("halo3 ssao", 2, 3, &occlusion_text()), blur: ScreenPass::new("halo3 ssao blur", 2, 0, BLUR_TEXT) }
    }

    fn push(&self, constants: &SsaoConstants, out: &mut StageList<Halo3Game>) {
        let [x, y, z] = constants.mv1;
        let rows = [constants.params, constants.frustum, [x, y, z, 0.0]];
        out.push(Halo3Slot::Ssao, self.occlusion.draw(StageId::SsaoMask, &[TargetRef::Depth, NORMAL], OCCLUSION, &rows));
        out.push(Halo3Slot::Ssao, self.blur.draw(StageId::SsaoBlur, &[TargetRef::Depth, OCCLUSION], BLURRED, &[]));
        let state = PassState::blended(multiply());
        out.push(Halo3Slot::Ssao, self.blur.draw_over(StageId::SsaoApply, &[TargetRef::Depth, BLURRED], ALBEDO, &[], state));
    }
}

impl FrameFeature<Halo3Game> for Halo3Ssao {
    fn targets(&self, _: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        out.extend([TargetId::SsaoLow, TargetId::SsaoMask].map(|id| TargetDesc::full(id, wgpu::TextureFormat::Rgba8Unorm)));
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo3Game>) {
        let Some(values) = cx.game.halo3().map(|view| &view.camera_effects).filter(|values| values.runs_ssao()) else { return };
        if let Some(view) = &values.view {
            self.push(&view.ssao, out);
        }
    }

    /// Another cluster's camera fx entry can switch the occlusion on that the
    /// opening camera's leaves off.
    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo3Game>) {
        self.stages(cx, out);
        if !out.has_stage(StageId::SsaoMask) {
            self.push(&SsaoConstants { texcoord_scale: [0.0; 2], params: [0.0; 4], frustum: [0.0; 4], mv1: [0.0; 3] }, out);
        }
    }
}

impl LayerOutput for Halo3Ssao {
    fn rebase(&mut self, _: SceneBase) {}
}

/// Eight directions of the half sphere, each with its own length.
fn kernel() -> [[f32; 3]; 8] {
    [
        ([1.0, -1.0, 0.5], 0.1),
        ([-1.0, -1.0, 0.5], 0.09),
        ([1.0, 1.0, 0.5], 0.08),
        ([-1.0, 1.0, 0.5], 0.07),
        ([-1.0, 0.0, 1.0], 0.06),
        ([1.0, 0.0, 1.0], 0.05),
        ([0.0, -1.0, 1.0], 0.045),
        ([0.0, 1.0, 1.0], 0.04),
    ]
    .map(|([x, y, z], scale): ([f32; 3], f32)| {
        let length = (x * x + y * y + z * z).sqrt();
        [x, y, z].map(|part| part / length * scale)
    })
}

/// `InitTextureSSAONoise`: 4 x 4 turns, RGBA8 as the game stores them (the bytes
/// B, G, R, A of `(cos, sin, -sin, cos) x 0.5 + 0.5`, cut).
fn noise() -> [[f32; 4]; 16] {
    const TABLE: [u8; 16] = [0, 8, 1, 9, 4, 12, 5, 13, 11, 3, 15, 7, 6, 14, 10, 2];
    TABLE.map(|step| {
        let angle = f32::from(step) / 16.0 * std::f32::consts::TAU - std::f32::consts::PI;
        let (sin, cos) = angle.sin_cos();
        let byte = |x: f32| (x * 255.0).trunc() / 255.0;
        let [cos, sin, minus_sin] = [cos * 0.5 + 0.5, sin * 0.5 + 0.5, 0.5 - sin * 0.5].map(byte);
        [minus_sin, sin, cos, cos]
    })
}

/// Rows: the radius, 16, 1 / sample z threshold and intensity; the view's
/// frustum; the camera's up, negated.
fn occlusion_text() -> String {
    let mut kernel_list = String::new();
    for [x, y, z] in kernel() {
        let _ = write!(kernel_list, "vec3<f32>({x:?}, {y:?}, {z:?}), ");
    }
    let mut noise_list = String::new();
    for [x, y, z, w] in noise() {
        let _ = write!(noise_list, "vec4<f32>({x:?}, {y:?}, {z:?}, {w:?}), ");
    }
    format!(
        r"
fn load0(p: vec2<i32>) -> f32 {{
    return textureLoad(input0, clamp(p, vec2<i32>(0), vec2<i32>(textureDimensions(input0)) - vec2<i32>(1)), 0).r;
}}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {{
    let p = vec2<i32>(frag.xy);
    let size = vec2<f32>(textureDimensions(input0));
    let uv = frag.xy / size;
    let params = rows[0];
    let frustum = rows[1];
    let distance = load0(p);
    if (distance > 2000.0) {{
        return vec4<f32>(1.0);
    }}
    var directions = array<vec3<f32>, 8>({kernel_list});
    var turns = array<vec4<f32>, 16>({noise_list});
    let normal = textureLoad(input1, p, 0).rgb * 2.0 - 1.0;
    // The game writes one row of the world to view matrix and leaves the other
    // two at 0.
    let axis = normalize(vec3<f32>(dot(normal, rows[2].xyz), 0.0, 0.0) + vec3<f32>(0.0, 0.0, -1.0));
    let turn = turns[(p.x & 3) + (p.y & 3) * 4];
    var kernel: array<vec3<f32>, 8>;
    for (var i = 0; i < 8; i++) {{
        let k = directions[i];
        kernel[i] = reflect(vec3<f32>(dot(k.xy, turn.xy), dot(k.xy, turn.zw), k.z), axis);
    }}
    let sample_scale = vec3<f32>(params.x * (1.4 + distance / 10.0) * clamp(distance * 0.5, 0.0, 1.0));
    let range_scale = params.z / sample_scale.z;
    let softness = 64.0 / sample_scale.z;
    let ray = (vec3<f32>(uv, 1.0) - vec3<f32>(0.5, 0.5, 0.0)) * vec3<f32>(frustum.xy, 1.0);
    let eye = distance * ray / ray.z;
    var open = vec4<f32>(0.0);
    var sum = 0.0;
    for (var i = 0; i < 2; i++) {{
        var d = vec4<f32>(0.0);
        for (var j = 0; j < 4; j++) {{
            let s = kernel[i * 4 + j] * sample_scale + eye;
            let at = s.xy / s.z * frustum.zw + vec2<f32>(0.5);
            d[j] = load0(vec2<i32>(floor(at * size))) - s.z;
        }}
        let scaled = d * range_scale;
        let valid = vec4<f32>(1.0) - (clamp(-scaled, vec4<f32>(0.0), vec4<f32>(1.0)) + clamp(abs(scaled), vec4<f32>(0.0), vec4<f32>(1.0))) * 0.5;
        let w = max(valid, vec4<f32>(0.5));
        open += mix(vec4<f32>(1.0), clamp(d * softness + 1.0, vec4<f32>(0.0), vec4<f32>(1.0)), clamp(valid * 2.0, vec4<f32>(0.0), vec4<f32>(1.0))) * w;
        sum += dot(w, vec4<f32>(1.0));
    }}
    let light = clamp(dot(open, vec4<f32>(1.0 / sum)), 0.0, 1.0);
    let intensity = params.w * clamp(2.0 - distance / 1000.0, 0.0, 1.0);
    return vec4<f32>(mix(1.0, light * light, intensity));
}}
"
    )
}

/// The two diagonals through a pixel, each by the side that lies on the same
/// surface.
const BLUR_TEXT: &str = r"
fn texel_of(t: texture_2d<f32>, p: vec2<i32>) -> f32 {
    return textureLoad(t, clamp(p, vec2<i32>(0), vec2<i32>(textureDimensions(t)) - vec2<i32>(1)), 0).r;
}
fn along(middle: f32, depth: f32, p: vec2<i32>, o0: vec2<i32>, o1: vec2<i32>) -> f32 {
    let dx0 = texel_of(input0, p + o0) - depth;
    let dx1 = depth - texel_of(input0, p + o1);
    let s0 = texel_of(input1, p + o0);
    let s1 = texel_of(input1, p + o1);
    if (abs(1.0 - dx1 / dx0) < 0.5) {
        return (s0 + s1 + middle * 0.5) / 2.5;
    } else if (abs(dx0) < abs(dx1)) {
        return (s0 + middle) / 2.0;
    }
    return (s1 + middle) / 2.0;
}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let p = vec2<i32>(frag.xy);
    let middle = texel_of(input1, p);
    let depth = texel_of(input0, p);
    let a = along(middle, depth, p, vec2<i32>(-1, -1), vec2<i32>(1, 1));
    let b = along(middle, depth, p, vec2<i32>(-1, 1), vec2<i32>(1, -1));
    return vec4<f32>((a + b) * 0.5);
}
";

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::render_stages::Content;

    fn constants() -> SsaoConstants {
        SsaoConstants { texcoord_scale: [160.0, 90.0], params: [0.5, 16.0, 2.0, 1.0], frustum: [1.8, 1.0, 1.0 / 1.8, 1.0], mv1: [0.0, 0.0, -1.0] }
    }

    #[test]
    fn both_texts_are_valid() {
        let ssao = Halo3Ssao::new();
        ssao.occlusion.assert_valid();
        ssao.blur.assert_valid();
    }

    /// The occlusion is multiplied into the albedo; everything before it stays.
    #[test]
    fn the_last_pass_darkens_the_albedo() {
        let mut list = StageList::new();
        Halo3Ssao::new().push(&constants(), &mut list);
        let stages = list.finish();
        assert_eq!(stages.iter().map(|stage| stage.id).collect::<Vec<_>>(), [StageId::SsaoMask, StageId::SsaoBlur, StageId::SsaoApply]);
        let apply = &stages[2];
        assert_eq!(apply.targets.color, [ALBEDO]);
        assert_eq!(apply.content, Content::Keep);
        assert_eq!(apply.state.as_ref().expect("a state").blend[0], multiply());
        assert!(stages[..2].iter().all(|stage| stage.content == Content::Overwrite && stage.state.is_none()));
    }

    /// Each turn is a sine and a cosine, within what 8 bits hold.
    #[test]
    fn the_noise_turns_and_the_directions_get_shorter() {
        for turn in noise() {
            let [minus_sin, sin, cos, _] = turn.map(|value| value * 2.0 - 1.0);
            assert!((sin + minus_sin).abs() < 0.02 && (sin * sin + cos * cos - 1.0).abs() < 0.03, "{turn:?}");
        }
        let lengths = kernel().map(|[x, y, z]| (x * x + y * y + z * z).sqrt());
        assert!(lengths.windows(2).all(|pair| pair[0] > pair[1]), "{lengths:?}");
    }
}
