//! Halo 4's single-pass foliage, drawn into albedo and composited in the
//! frame's single-pass slot. Halo 2 Anniversary uses it for a set preview.

use blam_shade::shader_library::{PassRequest, VertexType};
use blam_sim::decorators::decorator_rules::{DecoratorLodRule, InstanceEncoding};
use blam_sim::decorators::decorator_tag_definitions::DecoratorSetDefinition;
use blam_tags::game::GameId;

use crate::rasterizer::rasterizer_states::{CullKey, PassState};
use crate::rasterizer::rasterizer_stencil_modes::{DECORATOR_STENCIL_REFERENCE, h4_stencil_mode};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_instance::DrawableTags;
use crate::render::render_stages::{DrawStage, PassFilter, Select, StageDesc, TargetRef, TargetSet};
use crate::render_methods::material_build::MaterialBuild;
use crate::render_methods::render_method_submit::{EntryName, MaterialEntry};

use super::decorator_layer::DecoratorPass;
use super::decorator_passes::{self, SetPass};

const DECORATOR: EntryName = EntryName("halo4_decorator");

pub struct H4DecoratorPass {
    pub game: GameId,
}

impl DecoratorPass for H4DecoratorPass {
    fn game(&self) -> GameId {
        self.game
    }

    fn encoding(&self) -> InstanceEncoding {
        InstanceEncoding::Halo4
    }

    fn lod_rule(&self) -> DecoratorLodRule {
        DecoratorLodRule::Halo4Center
    }

    fn material(&self, cx: &MaterialBuild<'_>, set: &DecoratorSetDefinition, _: usize) -> Option<MaterialEntry> {
        let source = PassRequest::Technique {
            shader: format!(r"shaders\material_shaders\explicit_shaders\decorators\{}", set.shader.source_file()),
            technique: "_default".to_owned(),
            vertex: VertexType::Decorator,
            vertex_from: None,
            lod_bias: false,
            shared_samplers: None,
        };
        let state = PassState {
            depth_write: true,
            cull: if set.two_sided { CullKey::NONE } else { CullKey::BACK },
            stencil: h4_stencil_mode(16),
            write_mask: [wgpu::ColorWrites::ALL.bits() as u8, 0, 0, 0],
            ..PassState::opaque()
        };
        decorator_passes::material(cx, set, SetPass { entry: DECORATOR, source, encoding: self.encoding(), state })
    }

    fn stage(&self) -> StageDesc {
        StageDesc {
            targets: TargetSet { color: vec![TargetRef::Frame(TargetId::Albedo)], depth: Some(TargetRef::Depth), ..TargetSet::default() },
            stencil_reference: DECORATOR_STENCIL_REFERENCE,
            ..StageDesc::draw(StageId::Decorators, DrawStage {
                select: Select { tags: DrawableTags::DECORATOR, pass: PassFilter::All }, entry: DECORATOR, ..DrawStage::default()
            })
        }
    }
}
