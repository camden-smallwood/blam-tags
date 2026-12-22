//! Halo CE's structure decals on the wgpu renderer: CE-E's decal meshes
//! (`Halo1Decals::meshes`, the runtime decals the sbsp postprocess rebuilds,
//! clipped to the structure as `decal_new` does) drawn as the game's decal
//! batches.
//!
//! The game (3-ce §E.5, `_rasterizer_decals_begin` MCC `0x842880`,
//! `rasterizer_decals_batch_flush` `0x843760`, `set_decal_shader`
//! `0x85B750`): per rendered cluster, by layer, in the frame's order
//! (layers light and alpha-tested before the diffuse multiply, primary and
//! secondary after it, water after the water groups: 1-ce §1.2).
//! `vsh/decal.vsh` + `fx/decal_shader.psh`; texture 0 the `map`'s image,
//! clamped, linear with linear mips; colour write RGBA for blend functions
//! 1 and 2, RGB otherwise; the blend of the framebuffer blend function;
//! depth GE, not written; depth bias 922 (0.000055 × (2²⁴ − 1)), toward the
//! camera under reversed depth; back faces culled (CCW). Pixel c0 selects
//! the shader's branch by function; c1.x is the alpha reference: 127/255 +
//! 0.001 for layer alpha-tested, 0.001 for the others while the view's
//! atmospheric maximum density is 1 (`filthy_decal_fog_hack_enabled`),
//! else 0.

pub mod live;
pub use live::*;

use std::collections::HashMap;
use std::sync::Arc;

use blam_sim::structures::structure_runtime_decals_halo1::Halo1DecalMesh;

use crate::render::views::render_player_view_halo1::level_view::CeLevelView;
use crate::render_methods::render_method_submit_halo1::materials::image_texture;
use crate::render_methods::render_method_submit_halo1::materials::put_register;
use crate::render_methods::render_method_submit_halo1::materials::solid;
use crate::render::render_structure_halo1::CeLinkedPass;
use crate::render::render_structure_halo1::CeStructureBuilder;
use crate::render::render_structure_halo1::put_view;
use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use crate::rasterizer::rasterizer_states::BlendKey;
use crate::rasterizer::rasterizer_states::CompareKey;
use crate::rasterizer::rasterizer_states::DepthBiasKey;
use crate::rasterizer::rasterizer_states::StencilKey;
use crate::rasterizer::Filter;
use crate::rasterizer::PassState;
use crate::rasterizer::SamplerState;
use crate::rasterizer::ShaderId;
use blam_tags::math::real_math::Aabb;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::rasterizer::rasterizer_vertex_definitions::VertexAttribute;
use crate::rasterizer::rasterizer_vertex_definitions::VertexFormat;
use crate::rasterizer::rasterizer_vertex_definitions::VertexLayout;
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
use crate::render_methods::render_method_submit::VertexKind;
use blam_shade::interface::TextureKind as InterfaceTextureKind;
use blam_tags::bitmap::SamplerKind;

/// Decal layers light (2) and alpha-tested (3): before the diffuse texture
/// pass (pass 9).
pub const DECAL_EARLY: EntryName = EntryName("ce decals light, alpha-tested");
/// Decal layers primary (0) and secondary (1): after it (pass 11).
pub const DECAL_LATE: EntryName = EntryName("ce decals primary, secondary");
/// Decal layer water (4): after the water groups (pass 19).
pub const DECAL_WATER: EntryName = EntryName("ce decals water");

pub const DECAL_VERTEX: &str = "decal.vsh";
pub const DECAL_PIXEL: &str = "decal_shader.psh";

/// The decal layer `alpha-tested`.
const ALPHA_TESTED_LAYER: u8 = 3;

/// MCC stencil mode 4 replaces bit 1 after the layer-3 alpha test passes.
pub(crate) const ALPHA_TESTED_DECAL_STENCIL: u32 = 0x02;

/// `rasterizer_dx9_set_decal_zbias`'s 0.000055 as MCC's D3D11 state layer
/// hands it over: `trunc(value × (2²⁴ − 1))` (3-ce §E.5).
pub const DECAL_DEPTH_BIAS: i32 = 922;

/// Bytes of a decal vertex: position, colour (as floats), texcoord.
pub const DECAL_STRIDE: u32 = 36;

/// The stage a layer draws in.
pub fn decal_entry(layer: u8) -> EntryName {
    match layer {
        2 | ALPHA_TESTED_LAYER => DECAL_EARLY,
        4 => DECAL_WATER,
        _ => DECAL_LATE,
    }
}

/// The decal vertex at the fixed locations the translated `decal.vsh`
/// reads by semantic: `POSITION0`, `COLOR0`, `TEXCOORD0`. The game's
/// 20-byte `d3dve_decal` packs colour and uv into bytes; these are their
/// values as the shader receives them.
pub fn decal_layout() -> VertexLayout {
    let at = crate::rasterizer::rasterizer_vertex_definitions::location;
    VertexLayout {
        stride: DECAL_STRIDE,
        attributes: vec![
            VertexAttribute { location: at("POSITION0"), format: VertexFormat::Float32x3, offset: 0 },
            VertexAttribute { location: at("COLOR0"), format: VertexFormat::Float32x4, offset: 12 },
            VertexAttribute { location: at("TEXCOORD0"), format: VertexFormat::Float32x2, offset: 28 },
        ],
    }
}

/// `mesh`'s colour as the shader's `va_color`: the `(a, r, g, b)` bytes
/// as RGBA in 0..1.
pub fn decal_color(mesh: &Halo1DecalMesh) -> [f32; 4] {
    let [a, r, g, b] = mesh.color.map(|byte| f32::from(byte) / 255.0);
    [r, g, b, a]
}

/// `mesh`'s vertices as [`decal_layout`] records.
pub fn decal_vertices(mesh: &Halo1DecalMesh) -> Vec<u8> {
    let color = decal_color(mesh);
    let mut bytes = Vec::with_capacity(mesh.vertices.len() * DECAL_STRIDE as usize);
    for v in &mesh.vertices {
        for value in v.position.iter().chain(&color).chain(&v.texcoord) {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    bytes
}

/// The blend of framebuffer blend function `function`
/// (`rasterizer_set_framebuffer_blend_function` MCC `0x840350`, tables
/// `0xB32168`/`0xB3218C`/`0xB321B0`), and the colour channels a decal batch
/// writes (RGBA for multiply and double multiply).
pub fn decal_blend(function: u8) -> (wgpu::BlendState, u8) {
    use wgpu::{BlendFactor as F, BlendOperation as O};
    let (src_factor, dst_factor, operation) = match function {
        0 => (F::SrcAlpha, F::OneMinusSrcAlpha, O::Add),
        1 => (F::Dst, F::Zero, O::Add),
        2 => (F::Dst, F::Src, O::Add),
        3 => (F::One, F::One, O::Add),
        4 => (F::One, F::One, O::ReverseSubtract),
        5 => (F::One, F::One, O::Min),
        6 => (F::One, F::One, O::Max),
        _ => (F::One, F::OneMinusSrcAlpha, O::Add),
    };
    let component = wgpu::BlendComponent { src_factor, dst_factor, operation };
    let rgb = wgpu::ColorWrites::RED | wgpu::ColorWrites::GREEN | wgpu::ColorWrites::BLUE;
    let mask = if matches!(function, 1 | 2) { wgpu::ColorWrites::ALL } else { rgb };
    (wgpu::BlendState { color: component, alpha: component }, mask.bits() as u8)
}

/// Pixel c0, the branch selector (`set_decal_shader`): alpha blend → w;
/// multiply and component min → y; double multiply → z; add, subtract and
/// component max → x; alpha-multiply add → none.
pub fn decal_branch(function: u8) -> [f32; 4] {
    match function {
        0 => [0.0, 0.0, 0.0, 1.0],
        1 | 5 => [0.0, 1.0, 0.0, 0.0],
        2 => [0.0, 0.0, 1.0, 0.0],
        3 | 4 | 6 => [1.0, 0.0, 0.0, 0.0],
        _ => [0.0; 4],
    }
}

/// Pixel c1.x for a decal of `layer` when the view's atmospheric maximum
/// density is `atmospheric_density` (3-ce §E.5).
pub fn decal_alpha_reference(layer: u8, atmospheric_density: f32) -> f32 {
    if layer == ALPHA_TESTED_LAYER {
        127.0 / 255.0 + 0.001
    } else if atmospheric_density == 1.0 {
        0.001
    } else {
        0.0
    }
}

/// The state of a decal batch of `function`.
pub fn decal_state(function: u8) -> PassState {
    let (blend, mask) = decal_blend(function);
    PassState {
        blend: [BlendKey::new(Some(blend)); 4],
        depth_write: false,
        depth_compare: CompareKey::new(wgpu::CompareFunction::GreaterEqual),
        bias: DepthBiasKey::new(DECAL_DEPTH_BIAS, 0.0),
        write_mask: [mask; 4],
        // `_rasterizer_decals_begin`: cull CCW, as the structure's passes
        // (the decal fan is CW from the front, as structure triangles are).
        cull: crate::render::render_structure_halo1::STRUCTURE_CULL,
        ..PassState::opaque()
    }
}

fn equal_stencil(read_mask: u32, write_mask: u32, pass_op: wgpu::StencilOperation) -> StencilKey {
    let face = wgpu::StencilFaceState { compare: wgpu::CompareFunction::Equal, pass_op, ..wgpu::StencilFaceState::IGNORE };
    crate::rasterizer::rasterizer_states::StencilKey::new(&wgpu::StencilState { front: face, back: face, read_mask, write_mask })
}

fn decal_layer_state(function: u8, layer: u8) -> PassState {
    let mut state = decal_state(function);
    if layer == ALPHA_TESTED_LAYER {
        // Mode 4 compares bit 0 to zero (ref 2, read mask 1), then
        // replaces bit 1. Keep stencil on both test failures.
        state.stencil = equal_stencil(0x01, ALPHA_TESTED_DECAL_STENCIL, wgpu::StencilOperation::Replace);
    }
    state
}

/// MCC mode 5: the diffuse texture multiply skips the first-person mask
/// (bit 0) and the pixels covered by alpha-tested decals (bit 1).
pub(crate) fn structure_diffuse_stencil() -> StencilKey {
    equal_stencil(0x01 | ALPHA_TESTED_DECAL_STENCIL, 0, wgpu::StencilOperation::Keep)
}

/// One decal batch's material: the blend function, layer and image every
/// decal of the batch shares.
pub struct CeDecalMaterial {
    entry: EntryName,
    layer: u8,
    pass: PassRef,
    linked: Arc<CeLinkedPass>,
    textures: Vec<MaterialTexture>,
    block: Vec<u8>,
    view: Option<Arc<CeLevelView>>,
}

impl CeDecalMaterial {

    fn block_for(&self, draw: &DrawContext<'_>) -> Vec<u8> {
        let mut bytes = self.block.clone();
        let block = &self.linked.block;
        put_view(&mut bytes, block, draw.view);
        let density = self.view.as_ref().map_or(0.0, |view| view.fog(draw.view).atmospheric_density);
        put_register(&mut bytes, block, 1, [decal_alpha_reference(self.layer, density), 0.0, 0.0, 0.0]);
        bytes
    }
}

impl MaterialPasses for CeDecalMaterial {
    fn pass(&self, entry: EntryName, _vertex: VertexKind) -> Option<PassRef> {
        (entry == self.entry).then(|| self.pass.clone())
    }

    fn textures(&self, entry: EntryName) -> Vec<MaterialTexture> {
        if entry == self.entry { self.textures.clone() } else { Vec::new() }
    }

    fn draw_block(&self, entry: EntryName, draw: &DrawContext<'_>) -> Option<Vec<u8>> {
        (entry == self.entry).then(|| self.block_for(draw))
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        [&self.linked.vertex, &self.linked.pixel].into_iter().find(|stage| stage.id() == id).cloned()
    }
}

/// What a decal batch is keyed by (`rasterizer_decals_batch_add_decal`:
/// blend function, map and image; the layer picks the stage).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct BatchKey {
    layer: u8,
    blend_function: u8,
    map: Option<String>,
    bitmap_index: usize,
}

impl CeStructureBuilder {
    /// The material of decals like `mesh`.
    pub fn decal(&mut self, mesh: &Halo1DecalMesh) -> Result<CeDecalMaterial, String> {
        let linked = self.shaders.pass(DECAL_VERTEX, DECAL_PIXEL)?;
        let image = mesh.map.as_ref().and_then(|map| self.image(&map.path, SamplerKind::Texture2D, mesh.bitmap_index));
        let sampler = SamplerState { address: [wgpu::AddressMode::ClampToEdge; 3], filter: Filter::Trilinear, anisotropy: 1, border: None, lod: [None; 2] };
        let texture = match &image {
            Some(image) => MaterialTexture { sampler, ..image_texture(image) },
            None => solid(InterfaceTextureKind::D2, None),
        };
        let textures = linked
            .interface
            .textures
            .iter()
            .map(|binding| if binding.name == "s0" { texture.clone() } else { solid(binding.kind, None) })
            .collect();
        let mut block = vec![0u8; linked.block.size as usize];
        put_register(&mut block, &linked.block, 0, decal_branch(mesh.blend_function));
        Ok(CeDecalMaterial {
            entry: decal_entry(mesh.layer),
            layer: mesh.layer,
            pass: PassRef {
                vertex: linked.vertex.id(),
                fragment: Some(linked.pixel.id()),
                layout: decal_layout().id(),
                interface: Some(linked.interface.clone()),
                state: decal_layer_state(mesh.blend_function, mesh.layer),
            },
            linked,
            textures,
            block,
            view: self.fog.clone(),
        })
    }
}

/// What [`ce_place_decals`] added.
#[derive(Debug, Clone, Default)]
pub struct PlacedDecals {
    /// Scene instances added, in order: one per (cluster, batch).
    pub instances: std::ops::Range<u32>,
    pub materials: Vec<Arc<CeDecalMaterial>>,
    /// Decal meshes drawn.
    pub decals: usize,
    pub notes: Vec<String>,
}

impl std::fmt::Debug for CeDecalMaterial {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CeDecalMaterial").field("entry", &self.entry).field("layer", &self.layer).finish()
    }
}

/// `decals` into `scene`: a material per batch key, and per cluster and
/// batch one mesh holding its decals in list order, placed once as a
/// [`DrawableTags::DECAL`] instance of the cluster (the game draws a
/// cluster's decals when the cluster is rendered). `pick` names each
/// instance.
pub fn ce_place_decals(
    builder: &mut CeStructureBuilder,
    decals: &[Halo1DecalMesh],
    scene: &mut Scene,
    mut pick: impl FnMut(u32) -> PickId,
) -> PlacedDecals {
    let first = scene.instances.len() as u32;
    let mut out = PlacedDecals::default();
    let mut materials: HashMap<BatchKey, Option<MaterialId>> = HashMap::new();
    // (bsp, cluster, material) → vertices, indices, bounds, in list order.
    type DecalGroup = ((u8, u16, MaterialId), Vec<u8>, Vec<u32>, Aabb);
    let mut groups: Vec<DecalGroup> = Vec::new();
    for mesh in decals {
        if mesh.vertices.is_empty() || mesh.indices.is_empty() {
            continue;
        }
        let key = BatchKey { layer: mesh.layer, blend_function: mesh.blend_function, map: mesh.map.as_ref().map(|m| m.path.clone()), bitmap_index: mesh.bitmap_index };
        let material = *materials.entry(key).or_insert_with(|| match builder.decal(mesh) {
            Ok(material) => {
                let id = MaterialId(scene.materials.len() as u32);
                let material = Arc::new(material);
                scene.materials.push(MaterialEntry { passes: material.clone() });
                out.materials.push(material);
                Some(id)
            }
            Err(why) => {
                out.notes.push(format!("decal {}: {why}", mesh.definition.path));
                None
            }
        });
        let Some(material) = material else { continue };
        let group_key = (mesh.bsp, mesh.cluster, material);
        let at = match groups.iter().position(|(known, ..)| *known == group_key) {
            Some(at) => at,
            None => {
                groups.push((group_key, Vec::new(), Vec::new(), Aabb::EMPTY));
                groups.len() - 1
            }
        };
        let (_, vertices, indices, bounds) = &mut groups[at];
        let base = (vertices.len() / DECAL_STRIDE as usize) as u32;
        vertices.extend(decal_vertices(mesh));
        indices.extend(mesh.indices.iter().map(|&i| base + i));
        *bounds = bounds.union(Aabb::from_points(mesh.vertices.iter().map(|v| v.position)));
        out.decals += 1;
    }
    for ((bsp, cluster, material), vertices, indices, bounds) in groups {
        let mesh = MeshId(scene.meshes.len() as u32);
        let count = indices.len() as u32;
        scene.meshes.push(MeshEntry {
            desc: MeshDesc {
                layout: decal_layout(),
                vertices: Arc::from(vertices),
                indices: Arc::from(indices),
                parts: vec![MeshPart { index_start: 0, index_count: count, material, kind: PartKind::Opaque, sort: None }],
                streams: Vec::new(),
                bounds,
            },
        });
        let index = scene.instances.len() as u32;
        scene.instances.push(Instance {
            mesh,
            transform: IDENTITY_TRANSFORM,
            lighting: InstanceLighting::None,
            cubemap: None,
            fade: FadeRange::default(),
            cluster: Some((bsp, cluster)),
            tags: DrawableTags::DECAL,
            pick: pick(index - first),
        });
        scene.bounds = scene.bounds.union(bounds);
    }
    out.instances = first..scene.instances.len() as u32;
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::render_structure_halo1::{DIFFUSE, ce_level_frame};
    use wgpu::{CompareFunction, StencilOperation};

    #[test]
    fn ce_alpha_tested_decals_mask_the_following_structure_diffuse_multiply() {
        let state = decal_layer_state(1, ALPHA_TESTED_LAYER);
        assert_eq!(state.depth_compare, CompareKey::new(CompareFunction::GreaterEqual));
        assert!(!state.depth_write);
        let writer = state.stencil.state();
        let reader = structure_diffuse_stencil().state();
        assert_eq!((writer.read_mask, writer.write_mask), (0x01, 0x02));
        assert_eq!((reader.read_mask, reader.write_mask), (0x03, 0x00));
        for face in [writer.front, writer.back] {
            assert_eq!(face.compare, CompareFunction::Equal);
            assert_eq!(face.pass_op, StencilOperation::Replace);
            assert_eq!(face.fail_op, StencilOperation::Keep);
            assert_eq!(face.depth_fail_op, StencilOperation::Keep);
        }
        for face in [reader.front, reader.back] {
            assert_eq!(face.compare, CompareFunction::Equal);
            assert_eq!(face.pass_op, StencilOperation::Keep);
        }
        for layer in [0, 1, 2, 4] {
            assert_eq!(decal_layer_state(1, layer).stencil, StencilKey::NONE);
        }
        assert!(decal_alpha_reference(ALPHA_TESTED_LAYER, 0.0) > 127.0 / 255.0);

        let frame = ce_level_frame([0.0; 3]);
        let early = frame.stages.iter().position(|s| s.entry == DECAL_EARLY).unwrap();
        let diffuse = frame.stages.iter().position(|s| s.entry == DIFFUSE).unwrap();
        assert!(early < diffuse);
        assert_eq!(frame.stages[early].stencil_reference, 0x02);
        assert_eq!(frame.stages[diffuse].stencil_reference, 0);
        assert_eq!(frame.stages[early].targets.depth, frame.stages[diffuse].targets.depth);
        assert!(!frame.stages[early].depth_read_only);
    }
}

