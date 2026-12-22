//! The underwater screen shader: Halo 3 and Reach's shadow-apply entry of
//! water ripple, or Anniversary's explicit shader 58.

use std::sync::Arc;

use blam_shade::shader_library::engine_shaders::EngineShaderId;
use blam_sim::render::render_view::View;

use crate::main::preview_load::LoadCx;
use crate::rasterizer::{PassState, SamplerState};
use crate::rasterizer::rasterizer_states::CullKey;
use crate::rasterizer::rasterizer_vertex_definitions::placeholder_layout;
use crate::render::render_frame_ids::StageId;
use crate::render::render_mesh::MeshPart;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{OverrideValue, Read, StageDesc, StageKind, TargetRef};
use crate::render::render_view_features::UnderwaterView;
use crate::render_methods::material_build::MaterialBuild;
use crate::render_methods::render_method_submit::{EntryName, MaterialTexture};
use crate::render_methods::shader_pass::ShaderPass;

use super::render_water::{UNDERWATER_COPY, WATER_COPY, common_values, quad, quad_mesh, quad_stage};

const UNDERWATER: EntryName = EntryName("underwater");

pub(super) struct UnderwaterPass { slot: u32, anniversary: bool }

impl UnderwaterPass {
    pub(super) fn load(cx: &LoadCx<'_>, build: &MaterialBuild<'_>, sink: &mut SceneSink, shader: EngineShaderId, anniversary: bool) -> Option<Self> {
        let copy = if anniversary { UNDERWATER_COPY } else { WATER_COPY };
        let rgb = if anniversary { wgpu::ColorWrites::COLOR } else { wgpu::ColorWrites::ALL };
        let state = PassState { depth_write: false, cull: CullKey::NONE, write_mask: [rgb.bits() as u8; 4], ..PassState::opaque() };
        let color_sampler = if anniversary { SamplerState::point_clamp() } else { SamplerState::LINEAR_CLAMP };
        let (color_name, depth_name) = if anniversary {
            ("tex_ldr_buffer_texture", "tex_depth_buffer_texture")
        } else {
            ("tex_ldr_buffer", "tex_depth_buffer")
        };
        let pass = ShaderPass::engine(build, shader, 0).and_then(|pass| {
            pass.entry(UNDERWATER).layout(placeholder_layout().id()).state(state)
                .texture(color_name, MaterialTexture::frame(copy, color_sampler))
                .texture(depth_name, MaterialTexture::frame(TargetRef::Depth, SamplerState::point_clamp()))
                .build()
        });
        match pass {
            Ok(pass) => {
                let slot = quad(sink, pass, |id| {
                    let mut mesh = quad_mesh(id);
                    if anniversary {
                        // ca_under_water.fx has six corners in vertex-ID order.
                        mesh.vertices = vec![0u8; 24].into();
                        mesh.indices = vec![0u32, 1, 2, 3, 4, 5].into();
                        mesh.parts = vec![MeshPart::new(0, 6, id)];
                    }
                    mesh
                });
                Some(Self { slot, anniversary })
            }
            Err(error) => { cx.note(format!("underwater: {error}")); None }
        }
    }

    pub(super) fn rebase(&mut self, base: u32) { self.slot += base; }

    pub(super) fn stage(&self, view: &View, under: Option<UnderwaterView>) -> StageDesc {
        let mut stage = quad_stage(view, self.slot, StageId::UnderwaterFog, UNDERWATER, TargetRef::Hdr);
        let copy = if self.anniversary { UNDERWATER_COPY } else { WATER_COPY };
        stage.reads.extend([(copy, Read::Material), (TargetRef::Depth, Read::Material)]);
        let mut values = common_values(view, under, 1.0);
        if self.anniversary {
            // Sapien 0x14089E8C0 converts the tag's extinction to base two.
            let murkiness = under.map_or(0.0, |under| under.murkiness) * std::f32::consts::LOG2_E;
            // This engine shader uses source rows. Its interpolated clip
            // coordinates match the y-turned projection used by Halo 3 fog.
            for (_, name, value) in &mut values.values {
                match *name {
                    "k_water_view_xform_inverse" => *name = "k_ps_water_view_xform_inverse",
                    "k_water_player_view_constant" => *name = "k_ps_water_player_view_constant",
                    "k_ps_underwater_murkiness" => *value = OverrideValue::Vec4([murkiness, 0.0, 0.0, 0.0]),
                    _ => {}
                }
            }
        }
        if let StageKind::Draw(draw) = &mut stage.kind { draw.overrides = Some(Arc::new(values)); }
        stage
    }
}
