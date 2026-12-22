//! Reach shades plants in its single pass, with normal and inverted
//! stencil coverage for a transition between two LODs.

use blam_shade::shader_library::engine_shaders::*;
use blam_sim::decorators::decorator_rules::{DecoratorLodRule, InstanceEncoding};
use blam_sim::decorators::decorator_tag_definitions::{DecoratorSetDefinition, DecoratorShader};
use blam_tags::game::GameId;

use crate::decorators::decorator_layer::DecoratorPass;
use crate::decorators::decorator_passes::{self, SetPass, engine_pass};
use crate::rasterizer::rasterizer_states::{CullKey, PassState};
use crate::rasterizer::rasterizer_stencil_modes::reach_stencil_mode;
use crate::rasterizer::rasterizer_stipple_reach::{MODE_FADE, SINGLE_PASS_BITS};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_instance::DrawableTags;
use crate::render::render_stages::{DrawStage, PassFilter, Select, StageDesc, TargetRef, TargetSet};
use crate::render_methods::material_build::MaterialBuild;
use crate::render_methods::render_method_submit::{EntryName, MaterialEntry};

pub(super) mod bindings;

const DECORATOR: EntryName = EntryName("reach_decorator");

pub struct ReachDecoratorPass;

impl DecoratorPass for ReachDecoratorPass {
    fn game(&self) -> GameId {
        GameId::HaloReach
    }

    fn encoding(&self) -> InstanceEncoding {
        InstanceEncoding::Reach
    }

    fn lod_rule(&self) -> DecoratorLodRule {
        DecoratorLodRule::ReachEdge
    }

    fn material(&self, cx: &MaterialBuild<'_>, set: &DecoratorSetDefinition, _: usize) -> Option<MaterialEntry> {
        let shader = match set.shader {
            DecoratorShader::BillboardWindDynamicLights => REACH_DECORATOR_WIND_BILLBOARD,
            DecoratorShader::BillboardDynamicLights => REACH_DECORATOR_STATIC_BILLBOARD,
            DecoratorShader::SolidMeshDynamicLights => REACH_DECORATOR_MESH,
            DecoratorShader::SolidMesh => REACH_DECORATOR_FAR_OBJECT,
            DecoratorShader::UnderwaterDynamicLights => REACH_DECORATOR_UNDERWATER,
            DecoratorShader::VolumetricBillboardDynamicLights => REACH_DECORATOR_VOLUME,
            DecoratorShader::VolumetricBillboardWindDynamicLights => REACH_DECORATOR_WIND_VOLUME,
            DecoratorShader::WindDynamicLights | DecoratorShader::StillDynamicLights | DecoratorShader::StillNoLights
            | DecoratorShader::StillSunLight | DecoratorShader::WavyDynamicLights | DecoratorShader::ShadedDynamicLights => return None,
        };
        let state = PassState {
            depth_write: true,
            cull: if set.two_sided { CullKey::NONE } else { CullKey::BACK },
            stencil: reach_stencil_mode(MODE_FADE),
            write_mask: [wgpu::ColorWrites::ALL.bits() as u8, 0, 0, 0],
            ..PassState::opaque()
        };
        decorator_passes::material(cx, set, SetPass { entry: DECORATOR, source: engine_pass(shader), encoding: self.encoding(), state })
    }

    fn stage(&self) -> StageDesc {
        StageDesc {
            // The fullscreen single-pass resolve replaces HDR with the contents of surface 16.
            targets: TargetSet { color: vec![TargetRef::Frame(TargetId::Albedo)], depth: Some(TargetRef::Depth), ..TargetSet::default() },
            stencil_reference: SINGLE_PASS_BITS | 4,
            ..StageDesc::draw(StageId::Decorators, DrawStage {
                select: Select { tags: DrawableTags::DECORATOR, pass: PassFilter::All }, entry: DECORATOR, ..DrawStage::default()
            })
        }
    }
}
