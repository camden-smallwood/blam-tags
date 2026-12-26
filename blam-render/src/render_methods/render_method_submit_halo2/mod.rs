//! Draw descriptions of the finished Halo 2 shader form.

use blam_sim::render::render_layers_dx9::Dx9Layer;
use blam_sim::render_methods::render_method_definitions_halo2::{Dx9Pass, Halo2ShaderLevel};

use crate::rasterizer::rasterizer_states::StencilKey;
use crate::render::render_frame_ids::TargetId;
use crate::render::render_stages::TargetRef;
use crate::render_methods::dx9_material::Dx9Place;
use crate::render_methods::render_method_submit_dx9::Dx9DrawPass;

mod prepare;
pub(crate) use prepare::{fill_template, vertex_for};
pub(super) use prepare::{channel_mask, og_xbox_mip_slots};

pub const TEXACCUM_TARGET: TargetRef = TargetRef::Frame(TargetId::TexAccum);
pub const FRAME_COPY_TARGET: TargetRef = TargetRef::Frame(TargetId::Behind);
pub(crate) const WATER_REFRACTION_TARGET: TargetRef = TargetRef::Frame(TargetId::SecondCopy);
pub const SHADOW_MAP_TARGET: TargetRef = TargetRef::Frame(TargetId::SelfShadowMap);
pub const SHADOW_MAP_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// `draw_dx9_shadow`'s marking (`ALWAYS`, ref 1, `KEEP KEEP REPLACE`):
/// every pixel the mask draws takes the stage's reference.
pub fn stencil_mark() -> StencilKey {
    let face = wgpu::StencilFaceState {
        compare: wgpu::CompareFunction::Always,
        fail_op: wgpu::StencilOperation::Keep,
        depth_fail_op: wgpu::StencilOperation::Keep,
        pass_op: wgpu::StencilOperation::Replace,
    };
    StencilKey::new(&wgpu::StencilState { front: face, back: face, read_mask: 0xff, write_mask: 0xff })
}

/// The shadowed layers' test (`EQUAL`, `KEEP` everything): a pass draws
/// only where the stencil holds the stage's reference.
pub fn stencil_equal() -> StencilKey {
    let face = wgpu::StencilFaceState {
        compare: wgpu::CompareFunction::Equal,
        fail_op: wgpu::StencilOperation::Keep,
        depth_fail_op: wgpu::StencilOperation::Keep,
        pass_op: wgpu::StencilOperation::Keep,
    };
    StencilKey::new(&wgpu::StencilState { front: face, back: face, read_mask: 0xff, write_mask: 0 })
}

/// Halo 2’s scene and intermediate color targets.
pub const H2_TARGET_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// Passes in template order within each layer; the material selects its turn
/// and assigns the pixel interval between adjacent template levels.
pub(crate) fn halo2_passes(level: &Halo2ShaderLevel, place: Dx9Place) -> Vec<Dx9DrawPass> {
    Dx9Layer::ALL.into_iter().flat_map(|layer| {
        let drawn = level.layers[layer as usize].iter().filter(move |pass| place == Dx9Place::Hud || pass.draws_geometry());
        drawn.map(move |pass| prepare::draw_pass(pass, layer, place))
    }).collect()
}

pub(super) fn water_grid_pass(form: &Dx9Pass) -> Dx9DrawPass {
    prepare::draw_pass(form, Dx9Layer::Lightmap, Dx9Place::Structure)
}

/// A pass of a screen effect. After the pass's own states the game sets no
/// culling, every channel, no depth and no blending (MCC Sapien `0xAADC40`).
pub(super) fn screen_effect_pass(form: &Dx9Pass) -> Dx9DrawPass {
    use crate::render::views::render_player_view_halo2::entries::SCREEN_EFFECT;
    use crate::render_methods::render_method_submit_dx9::{Dx9Cull, Dx9Depth};

    let mut draw = prepare::draw_pass(form, Dx9Layer::Transparent, Dx9Place::Effect);
    draw.entry = SCREEN_EFFECT;
    draw.cull = Dx9Cull::None;
    draw.channels = [true; 4];
    draw.depth = Dx9Depth::default();
    draw.depth_bias = Default::default();
    draw.blend = None;
    draw
}

/// The sky submits layer 15 with culling and depth writes off. Its vertices
/// are on the far plane, so the depth test only admits uncovered pixels.
pub(crate) fn sky_passes(level: &Halo2ShaderLevel) -> Vec<Dx9DrawPass> {
    use crate::render::views::render_player_view_halo2::entries::SKY;
    use crate::render_methods::render_method_submit_dx9::{Dx9Compare, Dx9Cull};

    let layer = Dx9Layer::Transparent;
    level.layers[layer as usize].iter().filter(|pass| pass.draws_geometry()).map(|pass| {
        let mut draw = prepare::draw_pass(pass, layer, Dx9Place::Sky);
        draw.entry = SKY;
        draw.cull = Dx9Cull::None;
        draw.depth.compare = Some(Dx9Compare::LessOrEqual);
        draw.depth.write = false;
        draw.depth_bias = Default::default();
        draw
    }).collect()
}
