//! Draw descriptions of the finished Halo 2 shader form.

use blam_sim::render::render_layers_dx9::Dx9Layer;
use blam_sim::render_methods::render_method_definitions_halo2::Halo2ShaderLevel;

use crate::rasterizer::rasterizer_states::StencilKey;
use crate::render::render_frame_ids::TargetId;
use crate::render::render_stages::TargetRef;
use crate::render_methods::dx9_material::Dx9Place;
use crate::render_methods::render_method_submit_dx9::Dx9DrawPass;

mod prepare;
pub(crate) use prepare::{fill_template, vertex_for};
pub(super) use prepare::channel_mask;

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
        level.layers[layer as usize].iter().map(move |pass| prepare::draw_pass(pass, layer, place))
    }).collect()
}
