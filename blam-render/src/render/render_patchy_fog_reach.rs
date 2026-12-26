//! Reach's eight noise sheets and the sorted pass that composites them.

use std::sync::Arc;

use blam_shade::shader_library::engine_shaders::{REACH_PATCHY_FOG, REACH_PATCHY_FOG_ALBEDO};
use blam_shade::uniform_writer::UniformValue;
use blam_sim::render::render_view::View;
use blam_tags::math::real_math::Aabb;

use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::{BlendKey, CompareKey, CullKey, PassState};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_instance::DrawableTags;
use crate::render::render_mesh::{MeshDesc, MeshPart, PartKind};
use crate::render::render_patchy_fog_halo4::{proj_to_world_relative, view_depth};
use crate::render::render_stages::{Content, DrawStage, PassFilter, Select, StageDesc, TargetDesc, TargetRef, TargetSet, TargetSize};
use crate::render::render_transparents::TRANSPARENT_ENTRY;
use crate::render_methods::material_build::MaterialBuild;
use crate::render_methods::render_method_submit::{EntryName, MaterialId, MaterialTexture};
use crate::render_methods::shader_pass::ShaderPass;
use crate::sky_atm::atmosphere_fog_halo4::fog_layout;
use crate::sky_atm::screen_fog::draw_view;

pub(super) const PATCHY_PREPASS: EntryName = EntryName("reach_patchy_fog_prepass");
const BUFFERS: [TargetId; 2] = [TargetId::PatchyOpticalDepth, TargetId::PatchyColor];
const SIZE: TargetSize = TargetSize::Divided(4);

pub(super) fn targets() -> [TargetDesc; 2] {
    // Sapien 0x1423D2670: the two patchy surfaces have quarter sides and 8 bits per sheet.
    BUFFERS.map(|id| TargetDesc { id, format: wgpu::TextureFormat::Rgba8Unorm, size: SIZE })
}

pub(super) fn prepass(view: &View, slot: u32) -> StageDesc {
    StageDesc {
        targets: TargetSet { color: BUFFERS.map(TargetRef::Frame).into(), ..TargetSet::default() },
        content: Content::Overwrite,
        view: Some(draw_view(view, [(slot, 1.0)])),
        ..StageDesc::draw(StageId::PatchyFogLayers, DrawStage {
            entry: PATCHY_PREPASS, select: Select { tags: DrawableTags::PATCHY_FOG, pass: PassFilter::All }, ..DrawStage::default()
        })
    }
}

/// A quad over the target. The first row of a target is its bottom one, so
/// that is where the texture coordinate starts.
pub(super) fn quad(material: MaterialId) -> MeshDesc {
    let vertices: Vec<_> = [[-1.0f32, -1.0], [1.0, -1.0], [-1.0, 1.0], [1.0, 1.0]]
        .into_iter().flat_map(|[x, y]| [x, y, (1.0 + x) / 2.0, (1.0 + y) / 2.0, 1.0, 1.0, 1.0, 1.0]).flat_map(f32::to_le_bytes).collect();
    let mut part = MeshPart::new(0, 6, material);
    part.kind = PartKind::Transparent;
    MeshDesc::new(fog_layout(), vertices, vec![0u32, 1, 2, 2, 1, 3], vec![part], Aabb { min: [-1.0; 3], max: [1.0; 3] })
}

/// The kit's `explicit\patchy_fog.hlsl`: `default` over the picture, then
/// `albedo` into the two sheet buffers (Sapien 0x1423D2670).
pub(super) fn passes(cx: &MaterialBuild<'_>, noise: MaterialTexture) -> Result<(Arc<ShaderPass>, Arc<ShaderPass>), String> {
    let state = PassState {
        depth_compare: CompareKey::new(wgpu::CompareFunction::Always), depth_write: false, cull: CullKey::NONE,
        write_mask: [wgpu::ColorWrites::ALL.bits() as u8; 4], ..PassState::default()
    };
    let blend = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::OneMinusSrcAlpha, dst_factor: wgpu::BlendFactor::SrcAlpha, operation: wgpu::BlendOperation::Add };
    let apply_state = PassState {
        blend: [BlendKey::new(Some(wgpu::BlendState { color: blend, alpha: blend })); 4],
        write_mask: [wgpu::ColorWrites::COLOR.bits() as u8; 4], ..state
    };
    let prepass = ShaderPass::engine(cx, REACH_PATCHY_FOG_ALBEDO, 0)?
        .entry(PATCHY_PREPASS).layout(fog_layout().id()).state(state)
        .texture(NOISE, noise)
        .draw_values(&SHEET_VALUES, Arc::new(|draw, slots| {
            let Some(c) = draw.frame.game.reach().and_then(|view| view.patchy.constants.as_ref()) else { return };
            let Some(matrix) = proj_to_world_relative(draw.view) else { return };
            slots.set(0, UniformValue::Vec4([view_depth(draw.view).0; 4]));
            slots.set(1, UniformValue::Matrix(&matrix));
            slots.set(2, UniformValue::Vec4(c.optical_depth_scale));
            slots.set(3, UniformValue::Rows(&c.texcoord_offsets));
            slots.set(4, UniformValue::Rows(&c.texcoord_x_scale));
            // The shader takes its texture coordinate for one that runs down.
            slots.set(5, UniformValue::Rows(&c.texcoord_y_scale.map(|row| row.map(|v| -v))));
            slots.set(6, UniformValue::Rows(&c.height_fade_scales));
            slots.set(7, UniformValue::Rows(&c.height_fade_offset));
            slots.set(8, UniformValue::Rows(&c.sheet_fade));
        })).build()?;
    let apply = ShaderPass::engine(cx, REACH_PATCHY_FOG, 0)?
        .entry(TRANSPARENT_ENTRY).layout(fog_layout().id()).state(apply_state)
        .texture(SCENE_DEPTH, MaterialTexture::frame(TargetRef::Depth, SamplerState::point_clamp()))
        .texture(SHEETS[0], MaterialTexture::frame(TargetRef::Frame(BUFFERS[0]), SamplerState::bilinear_clamp()))
        .texture(SHEETS[1], MaterialTexture::frame(TargetRef::Frame(BUFFERS[1]), SamplerState::bilinear_clamp()))
        .draw_values(&APPLY_VALUES, Arc::new(|draw, slots| {
            let Some(c) = draw.frame.game.reach().and_then(|view| view.patchy.constants.as_ref()) else { return };
            let (depth, inverse_z) = view_depth(draw.view);
            slots.set(0, UniformValue::Vec4([depth; 4]));
            slots.set(1, UniformValue::Vec4(inverse_z));
            slots.set(2, UniformValue::Vec4(c.tint_color));
            slots.set(3, UniformValue::Vec4(c.tint_color2));
            slots.set(4, UniformValue::Vec4(c.optical_depth_scale));
            slots.set(5, UniformValue::Rows(&c.depth_fade_scales));
            slots.set(6, UniformValue::Rows(&c.depth_fade_offset));
        })).build()?;
    Ok((apply, prepass))
}

const NOISE: &str = "k_ps_sampler_tex_noise";
const SCENE_DEPTH: &str = "k_ps_sampler_tex_scene_depth";
const SHEETS: [&str; 2] = ["k_ps_sampler_patchy_buffer0", "k_ps_sampler_patchy_buffer1"];
const SHEET_VALUES: [&str; 9] = [
    "k_vs_z_epsilon", "k_vs_proj_to_world_relative", "k_ps_optical_depth_scale", "k_ps_texcoord_offsets", "k_ps_texcoord_x_scale",
    "k_ps_texcoord_y_scale", "k_ps_height_fade_scales", "k_ps_height_fade_offset", "k_ps_sheet_fade",
];
const APPLY_VALUES: [&str; 7] = [
    "k_vs_z_epsilon", "k_ps_inverse_z_transform", "k_ps_tint_color", "k_ps_tint_color2", "k_ps_optical_depth_scale",
    "k_ps_depth_fade_scales", "k_ps_depth_fade_offset",
];

#[cfg(test)]
mod tests {
    use blam_shade::shader_library::{PassRequest, ShaderLibrary, ShaderLibraryConfig};
    use blam_sim::render_methods::shader_files::TagShaderFiles;
    use blam_sim::tag_files::test_kits;
    use blam_tags::game::GameId;

    use super::*;
    use crate::render_methods::shader_pass::named_texture;

    #[test]
    fn the_sheet_buffers_round_to_nearest_quarter_size() {
        for target in targets() {
            assert_eq!(target.size.at([801, 603]), [200, 151]);
            assert_eq!(target.format, wgpu::TextureFormat::Rgba8Unorm);
        }
    }

    /// The kit's two passes hold every name that [`passes`] sets.
    #[test]
    fn the_kits_shader_names_what_the_fog_sets() {
        let shaders = ShaderLibrary::new(ShaderLibraryConfig::default());
        let Some(kit) = test_kits::kit(GameId::HaloReach) else { return };
        let tags = kit.tags();
        let session = shaders.session(TagShaderFiles::new(&tags));
        let rows: [(_, &[&str], &[&str]); 2] = [
            (REACH_PATCHY_FOG_ALBEDO, &SHEET_VALUES, &[NOISE]),
            (REACH_PATCHY_FOG, &APPLY_VALUES, &[SCENE_DEPTH, SHEETS[0], SHEETS[1]]),
        ];
        for (shader, values, textures) in rows {
            let pass = session.pass(&PassRequest::Engine { shader, case: 0 }).expect("the kit's patchy fog translates");
            for name in values {
                assert!(pass.interface.members().any(|(_, member)| member.name == *name), "{name}");
            }
            for name in textures {
                assert!(named_texture(&pass.interface, name).is_some(), "{name}");
            }
        }
    }
}
