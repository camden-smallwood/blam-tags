//! Halo 3 and ODST decorators: pre-lighting albedo and normal, stamped with
//! stencil bit 5 so level decals cannot land on them (Sapien 0x1407EB7E0).

use blam_shade::shader_library::engine_shaders::*;
use blam_sim::decorators::decorator_rules::{DecoratorLodRule, InstanceEncoding};
use blam_sim::decorators::decorator_tag_definitions::{DecoratorSetDefinition, DecoratorShader};
use blam_tags::game::GameId;

use crate::rasterizer::rasterizer_states::{CullKey, PassState, StencilKey};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_instance::DrawableTags;
use crate::render::render_stages::{DrawStage, PassFilter, Select, StageDesc, TargetRef, TargetSet};
use crate::render_methods::material_build::MaterialBuild;
use crate::render_methods::render_method_submit::{EntryName, MaterialEntry};

use super::decorator_layer::DecoratorPass;
use super::decorator_passes::{self, SetPass, engine_pass};

const DECORATOR: EntryName = EntryName("halo3_decorator");

pub struct Halo3DecoratorPass {
    pub odst: bool,
}

impl DecoratorPass for Halo3DecoratorPass {
    fn game(&self) -> GameId {
        if self.odst { GameId::Halo3Odst } else { GameId::Halo3 }
    }

    fn encoding(&self) -> InstanceEncoding {
        if self.odst { InstanceEncoding::Odst } else { InstanceEncoding::Halo3 }
    }

    fn lod_rule(&self) -> DecoratorLodRule {
        DecoratorLodRule::Halo3Fade
    }

    fn material(&self, cx: &MaterialBuild<'_>, set: &DecoratorSetDefinition, _: usize) -> Option<MaterialEntry> {
        let shader = match set.shader {
            DecoratorShader::WindDynamicLights => HALO3_DECORATOR_DEFAULT,
            DecoratorShader::StillDynamicLights => HALO3_DECORATOR_NO_WIND,
            DecoratorShader::StillNoLights => HALO3_DECORATOR_STATIC,
            DecoratorShader::StillSunLight => HALO3_DECORATOR_SUN,
            DecoratorShader::WavyDynamicLights => HALO3_DECORATOR_WAVY,
            DecoratorShader::ShadedDynamicLights => HALO3_DECORATOR_SHADED,
            DecoratorShader::BillboardWindDynamicLights | DecoratorShader::BillboardDynamicLights
            | DecoratorShader::SolidMeshDynamicLights | DecoratorShader::SolidMesh | DecoratorShader::UnderwaterDynamicLights
            | DecoratorShader::VolumetricBillboardDynamicLights | DecoratorShader::VolumetricBillboardWindDynamicLights => return None,
        };
        let face = wgpu::StencilFaceState { compare: wgpu::CompareFunction::Always, pass_op: wgpu::StencilOperation::Replace, ..wgpu::StencilFaceState::IGNORE };
        let state = PassState {
            depth_write: true,
            cull: if set.two_sided { CullKey::NONE } else { CullKey::BACK },
            stencil: StencilKey::new(&wgpu::StencilState { front: face, back: face, read_mask: 0xFF, write_mask: 0x20 }),
            ..PassState::opaque()
        };
        decorator_passes::material(cx, set, SetPass { entry: DECORATOR, source: engine_pass(shader), encoding: self.encoding(), state })
    }

    fn stage(&self) -> StageDesc {
        StageDesc {
            targets: TargetSet { color: vec![TargetRef::Frame(TargetId::Albedo), TargetRef::Frame(TargetId::Normal)], depth: Some(TargetRef::Depth), ..TargetSet::default() },
            stencil_reference: 0x20,
            ..StageDesc::draw(StageId::Decorators, DrawStage {
                select: Select { tags: DrawableTags::DECORATOR, pass: PassFilter::All }, entry: DECORATOR, ..DrawStage::default()
            })
        }
    }
}
