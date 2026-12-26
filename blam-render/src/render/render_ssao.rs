//! Halo 3's ambient occlusion (`render_ssao`, 0x140845880), right after the
//! albedo: the corners of the depth buffer, blurred twice, darken the albedo.
//!
//! Three full-screen passes over full-size targets of 8 bits: the occlusion from
//! the depth and the normals (`ssao.hlsl`), its blur (`ssao_blur.hlsl`), and the
//! same blur once more, multiplied into the albedo. ODST has none of it. Reach's
//! is `render_ssao_reach.rs`.
//!
//! The shader takes the depth buffer's raw value for a distance, as the game's
//! does.

use std::sync::Arc;

use blam_shade::shader_library::engine_shaders::{EngineShaderId, HALO3_SSAO, HALO3_SSAO_BLUR};
use blam_sim::bitmaps::bitmap_images::{ImageShape, ImageTexels, MadeImage};
use blam_sim::render::camera_fx_settings::SsaoConstants;
use blam_sim::render::render_view::View;
use blam_tags::game::GameId;

use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::{BlendKey, PassState};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::Halo3Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{Content, DrawOverrides, OverrideValue, StageDesc, TargetDesc, TargetRef, TargetSet};
use crate::render::screen_postprocess::{ScreenQuad, corner_layout, screen_state, stored_corner_mesh};
use crate::render::views::game_views::Halo3Game;
use crate::render_methods::material_build::MaterialBuild;
use crate::render_methods::render_method_submit::{EntryName, MaterialTexture};
use crate::render_methods::shader_pass::ShaderPass;

const PASS: EntryName = EntryName("halo3 ssao");

const OCCLUSION: TargetRef = TargetRef::Frame(TargetId::SsaoLow);
const BLURRED: TargetRef = TargetRef::Frame(TargetId::SsaoMask);
const ALBEDO: TargetRef = TargetRef::Frame(TargetId::Albedo);
const NORMAL: TargetRef = TargetRef::Frame(TargetId::Normal);

/// The names [`Halo3Ssao::push`] gives a value to: the occlusion's, then the
/// blur's.
const OCCLUSION_VALUES: [&str; 5] = ["TEXCOORD_SCALE", "VS_FRUSTUM_SCALE", "SSAO_PARAMS", "PS_FRUSTUM_SCALE", "PS_REG_SSAO_MV_1"];
const PIXEL_SIZE: &str = "ps_postprocess_pixel_size";

/// Stages only in a view whose camera effects switch the occlusion on
/// (`CameraFxValues::runs_ssao`).
#[derive(Debug)]
pub struct Halo3Ssao {
    occlusion: ScreenQuad,
    blur: ScreenQuad,
    apply: ScreenQuad,
}

/// `_alpha_blend_multiply`.
fn multiply() -> BlendKey {
    let multiply = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Dst, dst_factor: wgpu::BlendFactor::Zero, operation: wgpu::BlendOperation::Add };
    BlendKey::new(Some(wgpu::BlendState { color: multiply, alpha: multiply }))
}

fn apply_state() -> PassState {
    PassState { blend: [multiply(); 4], ..screen_state() }
}

fn occlusion_pass(cx: &MaterialBuild<'_>) -> Result<Arc<ShaderPass>, String> {
    let point = SamplerState::point_clamp();
    let noise = MadeImage { shape: ImageShape::Flat, width: 4, height: 4, texels: ImageTexels::Linear, levels: vec![noise().concat()] };
    let turns = cx.textures.made(&Arc::new(noise), SamplerState { address: [wgpu::AddressMode::Repeat; 3], ..point });
    engine_pass(cx, HALO3_SSAO)?
        .texture("depth_sampler", MaterialTexture::frame(TargetRef::Depth, point))
        .texture("normal_sampler", MaterialTexture::frame(NORMAL, point))
        .texture("noise_sampler", turns)
        .build()
}

fn blur_pass(cx: &MaterialBuild<'_>, from: TargetRef, state: PassState) -> Result<Arc<ShaderPass>, String> {
    let point = SamplerState::point_clamp();
    engine_pass(cx, HALO3_SSAO_BLUR)?
        .state(state)
        .texture("depth_sampler", MaterialTexture::frame(TargetRef::Depth, point))
        .texture("ssao_sampler", MaterialTexture::frame(from, point))
        .build()
}

fn engine_pass(cx: &MaterialBuild<'_>, shader: EngineShaderId) -> Result<ShaderPass, String> {
    Ok(ShaderPass::engine(cx, shader, 0)?.entry(PASS).layout(corner_layout().id()).state(screen_state()))
}

impl Halo3Ssao {
    /// `None` outside Halo 3, in a level whose throttles forbid it, and with a
    /// note if the kit's shaders are of no use.
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let forbidden = cx.level.is_some_and(|level| level.throttles.set.flags.disable_ssao);
        if cx.game != Some(GameId::Halo3) || forbidden {
            return Ok(None);
        }
        let materials = cx.materials()?;
        let passes = occlusion_pass(materials).and_then(|occlusion| {
            Ok([occlusion, blur_pass(materials, OCCLUSION, screen_state())?, blur_pass(materials, BLURRED, apply_state())?])
        });
        match passes {
            Ok(passes) => {
                let [occlusion, blur, apply] = passes.map(|pass| ScreenQuad::on(sink, PASS, pass, stored_corner_mesh));
                Ok(Some(Self { occlusion, blur, apply }))
            }
            Err(why) => {
                cx.note(format!(r"no ambient occlusion (shaders\ssao_hlsl, shaders\ssao_blur_hlsl): {why}"));
                Ok(None)
            }
        }
    }

    fn push(&self, constants: &SsaoConstants, view: &View, out: &mut StageList<Halo3Game>) {
        let over = |values: Vec<(&'static str, [f32; 4])>| DrawOverrides {
            values: values.into_iter().map(|(name, value)| (None, name, OverrideValue::Vec4(value))).collect(),
            ..DrawOverrides::default()
        };
        let into = |to| TargetSet { color: vec![to], ..TargetSet::default() };
        let [width, height] = view.size.map(|side| 1.0 / side.max(1) as f32);
        let texel = || over(vec![(PIXEL_SIZE, [width, height, 0.0, 0.0])]);
        let occlusion = over(OCCLUSION_VALUES.into_iter().zip(occlusion_values(constants)).collect());

        let occlusion = self.occlusion.draw(StageId::SsaoMask, view, into(OCCLUSION), &[TargetRef::Depth, NORMAL], occlusion);
        out.push(Halo3Slot::Ssao, StageDesc { content: Content::Overwrite, ..occlusion });
        let blurred = self.blur.draw(StageId::SsaoBlur, view, into(BLURRED), &[TargetRef::Depth, OCCLUSION], texel());
        out.push(Halo3Slot::Ssao, StageDesc { content: Content::Overwrite, ..blurred });
        out.push(Halo3Slot::Ssao, self.apply.draw(StageId::SsaoApply, view, into(ALBEDO), &[TargetRef::Depth, BLURRED], texel()));
    }
}

/// The values of [`OCCLUSION_VALUES`]. The game's texture coordinate runs down
/// the picture and ours up the stored rows, so everything that scales its `y`
/// is negated: the kernel then has the game's side up. `PS_REG_SSAO_MV_2` and
/// `_3` keep 0, because the game writes all three rows to the first register.
fn occlusion_values(constants: &SsaoConstants) -> [[f32; 4]; 5] {
    let [u, v] = constants.texcoord_scale;
    let [x, y, per_x, per_y] = constants.frustum;
    let frustum = [x, -y, per_x, -per_y];
    let [i, j, k] = constants.mv1;
    [[u, -v, 0.0, 0.0], frustum, constants.params, frustum, [i, j, k, 0.0]]
}

impl FrameFeature<Halo3Game> for Halo3Ssao {
    fn targets(&self, _: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        out.extend([TargetId::SsaoLow, TargetId::SsaoMask].map(|id| TargetDesc::full(id, wgpu::TextureFormat::Rgba8Unorm)));
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo3Game>) {
        let Some(values) = cx.game.halo3().map(|view| &view.camera_effects).filter(|values| values.runs_ssao()) else { return };
        if let Some(view) = &values.view {
            self.push(&view.ssao, &cx.input.view, out);
        }
    }

    /// Another cluster's camera fx entry can switch the occlusion on that the
    /// opening camera's leaves off.
    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo3Game>) {
        self.stages(cx, out);
        if !out.has_stage(StageId::SsaoMask) {
            let nothing = SsaoConstants { texcoord_scale: [0.0; 2], params: [0.0; 4], frustum: [0.0; 4], mv1: [0.0; 3] };
            self.push(&nothing, &cx.input.view, out);
        }
    }
}

impl LayerOutput for Halo3Ssao {
    fn rebase(&mut self, at: SceneBase) {
        for quad in [&mut self.occlusion, &mut self.blur, &mut self.apply] {
            quad.rebase(at);
        }
    }
}

/// `InitTextureSSAONoise`: 4 x 4 turns, RGBA8 as the game stores them (the bytes
/// B, G, R, A of `(cos, sin, -sin, cos) x 0.5 + 0.5`, cut).
fn noise() -> [[u8; 4]; 16] {
    const TABLE: [u8; 16] = [0, 8, 1, 9, 4, 12, 5, 13, 11, 3, 15, 7, 6, 14, 10, 2];
    TABLE.map(|step| {
        let angle = f32::from(step) / 16.0 * std::f32::consts::TAU - std::f32::consts::PI;
        let (sin, cos) = angle.sin_cos();
        let [cos, sin, minus_sin] = [cos * 0.5 + 0.5, sin * 0.5 + 0.5, 0.5 - sin * 0.5].map(|x| (x * 255.0) as u8);
        [minus_sin, sin, cos, cos]
    })
}

#[cfg(test)]
mod tests {
    use blam_shade::shader_library::{PassRequest, ShaderLibrary, ShaderLibraryConfig};
    use blam_sim::render_methods::shader_files::TagShaderFiles;
    use blam_sim::tag_files::test_kits;

    use super::*;
    use crate::render_methods::shader_pass::named_texture;

    fn constants() -> SsaoConstants {
        SsaoConstants { texcoord_scale: [160.0, 90.0], params: [0.5, 16.0, 2.0, 1.0], frustum: [1.8, 1.0, 1.0 / 1.8, 1.0], mv1: [0.0, 0.0, -1.0] }
    }

    /// The occlusion is multiplied into the albedo; everything before it stays.
    #[test]
    fn the_last_pass_darkens_the_albedo() {
        let quad = |slot| ScreenQuad::placed(slot, PASS);
        let ssao = Halo3Ssao { occlusion: quad(0), blur: quad(1), apply: quad(2) };
        let mut list = StageList::new();
        ssao.push(&constants(), &View::default(), &mut list);
        let stages = list.finish();
        assert_eq!(stages.iter().map(|stage| stage.id).collect::<Vec<_>>(), [StageId::SsaoMask, StageId::SsaoBlur, StageId::SsaoApply]);
        assert_eq!(stages[2].targets.color, [ALBEDO]);
        assert_eq!(stages[2].content, Content::Keep);
        assert!(stages[..2].iter().all(|stage| stage.content == Content::Overwrite));
        assert_eq!(apply_state().blend[0], multiply());
        assert_eq!(screen_state().blend[0], BlendKey::new(None), "the other two replace");
    }

    /// A row of ours and the game's row at the same height give the shader the
    /// same ray, and the ray leads back to the row it came from.
    #[test]
    fn a_stored_row_looks_where_the_games_row_does() {
        let [_, vertex, _, pixel, _] = occlusion_values(&constants());
        let [_, y, _, per_y] = constants().frustum;
        for stored in [0.125, 0.5, 0.875] {
            let ours = (stored - 0.5) * vertex[1];
            let games = ((1.0 - stored) - 0.5) * y;
            assert!((ours - games).abs() < 1e-6, "{stored}: {ours}, not {games}");
            assert!((ours * pixel[3] + 0.5 - stored).abs() < 1e-6, "{stored}");
            assert!((games * per_y + 0.5 - (1.0 - stored)).abs() < 1e-6, "{stored}");
        }
    }

    /// Each turn is a sine and a cosine, within what 8 bits hold.
    #[test]
    fn the_noise_turns() {
        for turn in noise() {
            let [minus_sin, sin, cos, _] = turn.map(|value| f32::from(value) / 255.0 * 2.0 - 1.0);
            assert!((sin + minus_sin).abs() < 0.02 && (sin * sin + cos * cos - 1.0).abs() < 0.03, "{turn:?}");
        }
    }

    /// The kit's two shaders hold every name the passes set.
    #[test]
    fn the_kits_shaders_name_what_the_occlusion_sets() {
        let Some(kit) = test_kits::kit(GameId::Halo3) else { return };
        let tags = kit.tags();
        let shaders = ShaderLibrary::new(ShaderLibraryConfig::default());
        let session = shaders.session(TagShaderFiles::new(&tags));
        let rows: [(_, &[&str], &[&str]); 2] = [
            (HALO3_SSAO, &OCCLUSION_VALUES, &["depth_sampler", "normal_sampler", "noise_sampler"]),
            (HALO3_SSAO_BLUR, &[PIXEL_SIZE], &["depth_sampler", "ssao_sampler"]),
        ];
        for (shader, values, textures) in rows {
            let pass = session.pass(&PassRequest::Engine { shader, case: 0 }).expect("the kit's occlusion translates");
            for name in values {
                assert!(pass.interface.members().any(|(_, member)| member.name == *name), "{name}");
            }
            for name in textures {
                assert!(named_texture(&pass.interface, name).is_some(), "{name}");
            }
        }
    }
}
