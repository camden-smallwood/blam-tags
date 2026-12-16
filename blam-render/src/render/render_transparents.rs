//! Ares `render/render_transparents`: Halo 3's transparents stage (structure, instance and object parts in one
//! sort, with patchy fog among them; `c_transparency_renderer::sort` + `render`, MCC `0x1806CE870`).

use crate::render::render::FrameSlot;
use crate::render::render::LayerStage;
use crate::render::render::LayerTargets;
use std::sync::{Arc, Mutex};

use blam_tags::TagStruct;

use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use crate::rasterizer::rasterizer_shader_definitions::StageSource;
use crate::cache::texture_cache::TextureKey;
use blam_sim::render::render_view::View;
use crate::rasterizer::rasterizer_states::BlendKey;
use crate::rasterizer::rasterizer_states::CullKey;
use crate::rasterizer::rasterizer_states::PassState;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::ShaderId;
use crate::rasterizer::rasterizer_states::VertexLayoutId;
use blam_sim::math::bounds::Aabb;
use blam_sim::math::bounds::IDENTITY_TRANSFORM;
use blam_sim::math::bounds::cross;
use blam_sim::math::bounds::dot;
use blam_sim::math::bounds::normalize;
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::render_methods::render_method_submit::SortLayer;
use crate::render::render_mesh::VertexAttribute;
use crate::render::render_mesh::VertexFormat;
use crate::render_methods::render_method_submit::DrawContext;
use crate::render::render_instance::DrawableTags;
use crate::render_methods::render_method_submit::EntryName;
use blam_sim::visibility::visibility_collection::FadeRange;
use crate::render::render_instance::Instance;
use crate::render::render_instance::InstanceLighting;
use crate::render_methods::render_method_submit::MaterialEntry;
use crate::render_methods::render_method_submit::MaterialId;
use crate::render_methods::render_method_submit::MaterialPasses;
use crate::render::render_mesh::MeshDesc;
use crate::render::render_mesh::MeshEntry;
use crate::render::render_mesh::MeshId;
use crate::render::render_mesh::MeshPart;
use crate::render::render_mesh::PartKind;
use crate::render_methods::render_method_submit::PassRef;
use crate::render::render_instance::PickId;
use crate::render::render_scene::Scene;
use crate::render::render_mesh::SortPoint;
use crate::render_methods::render_method_submit::VertexKind;
use crate::render::render_mesh::VertexLayout;
use crate::render::render_stages::StageDesc;
use crate::render::render_stages::TargetRef;
use crate::render::render_stages::TargetSet;
#[cfg(test)]
use crate::render::render_stages::DrawOrder;
use crate::render::render_stages::PassFilter;
use crate::render::render_stages::Select;
use crate::render::render_stages::StageKind;
use blam_shade::hlsl::emit::Stage;
use crate::render::views::render_player_view::BlockValue;
use crate::render::views::render_player_view::Halo3LevelState;
use crate::render::views::render_player_view::Halo3ViewGlobals;
use crate::render::views::render_player_view::halo3_global;
use crate::render::views::render_player_view::write_block;
use crate::rasterizer::rasterizer_shader_definitions::Halo3Explicit;
use crate::rasterizer::rasterizer_shader_definitions::Halo3Shaders;
use crate::rasterizer::rasterizer_shader_definitions::Halo3Vertex;

// ---------------------------------------------------------------- tags

/// Decals drawn after static lighting (`_pass_post_static_lighting`). Decals
/// drawn after albedo carry [`DrawableTags::DECAL`]. A B-8 bit, past B-2's
/// seven (`scene/instance.rs`).
pub const DECAL_LIT: DrawableTags = DrawableTags::DECAL_LIT;
/// Post-albedo decals that bump-modulate: their second draw, into the
/// normal target (Ares `decals.cpp:3329`).
pub const DECAL_BUMP: DrawableTags = DrawableTags::DECAL_BUMP;

// ---------------------------------------------------------------- transparents

/// The entry the level frame's sorted transparents stage asks materials
/// for (B-6's `level_frame::TRANSPARENT`; a structure material answers it
/// with entry 3, `static_per_pixel`, rewritten per part: the transparent
/// callbacks pass entry 3, 1-h3 §2.3).
pub const TRANSPARENT_ENTRY: EntryName = EntryName("halo3_transparent");

/// The sorted transparents as B-6's frame draws them: every transparent
/// structure, instance, object and sky part (patchy fog is tagged sky),
/// drawn with `entry` into the lit targets, far to near within each sort
/// layer. Blend, depth and cull are each material's own (the render
/// method's blend mode, 1-h3 §2.4 "Blend").
#[cfg(test)]
pub fn transparents_stage(targets: &LayerTargets, entry: EntryName) -> LayerStage {
    LayerStage {
        slot: FrameSlot::Transparents,
        stage: StageDesc {
            name: "halo3 transparents",
            kind: StageKind::Draw,
            targets: targets.set(&targets.lit),
            clear: None,
            select: Select {
                tags: DrawableTags::STRUCTURE.union(DrawableTags::INSTANCE).union(DrawableTags::OBJECT).union(DrawableTags::SKY),
                pass: PassFilter::Transparent,
            },
            entry,
            order: DrawOrder::BackToFront,
            state_override: None,
            stencil_reference: 0,
            // Patchy fog samples the depth it tests against.
            depth_read_only: true,
            view: None,
            blend_constant: None,
            scissor: None,
        },
    }
}

/// Transparent parts in a scene, and those with a sorting position.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg(test)]
pub struct TransparentCount {
    pub parts: usize,
    pub with_sort_point: usize,
}

/// How many structure and instance parts the transparents stage draws, and
/// how many sort from their own `part sorting position`.
#[cfg(test)]
pub fn structure_transparents(scene: &Scene) -> TransparentCount {
    let mut count = TransparentCount::default();
    let structure = DrawableTags::STRUCTURE.union(DrawableTags::INSTANCE);
    for instance in scene.instances.iter().filter(|i| i.tags.intersects(structure)) {
        let Some(mesh) = scene.meshes.get(instance.mesh.0 as usize) else { continue };
        for part in mesh.desc.parts.iter().filter(|p| p.kind == PartKind::Transparent) {
            count.parts += 1;
            count.with_sort_point += usize::from(part.sort.is_some());
        }
    }
    count
}
