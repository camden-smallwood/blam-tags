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
use std::sync::{Arc, LazyLock};

use blam_sim::structures::structure_runtime_decals_halo1::Halo1DecalMesh;

use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::effects::effect_feed::{EffectStage, EffectStageDraw};
use crate::rasterizer::rasterizer_dynamic_buffer::BindingWriter;
use crate::render::render_frame_ids::StageId;
use crate::render::render_frame_slots::Halo1Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, StepContext};
use crate::render::render_instance::{PartChoice, pick_kind};
use crate::render::render_layer_filter::Layer;
use crate::render::render_lights_reach::carrier_shown;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{DrawOrder, DrawStage, PassFilter, Select, StageDesc, StageView, TargetRef, TargetSet};
use crate::render::render_visibility::VisibleSet;
use crate::render::render_world::SimWorld;
use crate::render::views::game_views::Halo1Game;
use crate::render::render_quad_batches::clip_rows;
use crate::render::screen_postprocess_halo1::PIXEL_BANK;
use crate::render_methods::material_build::{MaterialBuild, fault_text, guarded_result};
use crate::render_methods::render_method_submit::{EntryFacts, Sharing, StorageData};
use crate::render_methods::shader_pass::ShaderPass;
use blam_shade::link_dx9::VERTEX_BANK;
use blam_shade::shader_library::{Halo1Vertex, PassRequest};
use blam_shade::uniform_writer::UniformWriter;
use blam_shade::vertex_feed::FEED_BUFFER;
use blam_shade::interface::{BlockLifetime, TextureKind};
use blam_sim::render_methods::render_method_forms::{BitmapUse, DefaultImage};
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::structures::structure_runtime_decals_halo1::{CeDecalCache, Halo1DecalInputs, halo1_decal_inputs_add};
use blam_tags::render_geometry::{IndexRange, VertexRange};
use crate::rasterizer::rasterizer_states::BlendKey;
use crate::rasterizer::rasterizer_states::CompareKey;
use crate::rasterizer::rasterizer_states::DepthBiasKey;
use crate::rasterizer::rasterizer_states::StencilKey;
use crate::rasterizer::Filter;
use crate::rasterizer::PassState;
use crate::rasterizer::SamplerState;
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
use crate::render_methods::render_method_submit::MaterialPasses;
use crate::render::render_mesh::MeshDesc;
use crate::render::render_mesh::MeshPart;
use crate::render_methods::render_method_submit::PassRef;
use crate::render::render_instance::PickId;
use crate::render_methods::render_method_submit::VertexKind;

/// Decal layers light (2) and alpha-tested (3): before the diffuse texture
/// pass (pass 9).
pub const DECAL_EARLY: EntryName = EntryName("ce decals light, alpha-tested");
/// Decal layers primary (0) and secondary (1): after it (pass 11).
pub const DECAL_LATE: EntryName = EntryName("ce decals primary, secondary");
/// Decal layer water (4): after the water groups (pass 19).
pub const DECAL_WATER: EntryName = EntryName("ce decals water");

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
        cull: crate::rasterizer::rasterizer_states::CullKey::FRONT,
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

/// `decal.vsh` + `decal_shader.psh` with the textures and the state of one
/// batch key. The registers follow the view, so each draw writes them.
struct CeDecalMaterial {
    layer: u8,
    blend: u8,
    pass: Arc<ShaderPass>,
    live: bool,
}

/// What a live batch binds until a stage brings its corners.
static NO_CORNERS: LazyLock<StorageData> = LazyLock::new(|| StorageData::new(Arc::from([0u8; LIVE_DECAL_FLOATS * 4])));

impl MaterialPasses for CeDecalMaterial {
    fn revision(&self) -> u64 {
        self.pass.revision()
    }

    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        self.pass.pass(entry, vertex)
    }

    fn facts(&self, entry: EntryName) -> EntryFacts {
        EntryFacts { sharing: if self.live { Sharing::Draw } else { Sharing::Stage }, ..self.pass.facts(entry) }
    }

    fn bind(&self, entry: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) {
        self.pass.bind(entry, draw, out);
        if let Some(stage) = draw.effect.filter(|_| self.live) {
            out.storage(0, &stage.storage);
        }
    }

    fn bind_draw(&self, _: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) {
        let Some(block) = self.pass.interface().and_then(|interface| interface.block(BlockLifetime::Draw)) else { return };
        let density = draw.frame.game.halo1().map_or(0.0, |view| {
            view.mirror.as_ref().filter(|mirror| &mirror.view == draw.view).map_or(&view.fog, |mirror| &mirror.fog).atmospheric_density
        });
        out.block(BlockLifetime::Draw, block.size, &mut |bytes: &mut [u8]| {
            let mut registers = UniformWriter::new(block, bytes);
            for (at, row) in (0..).zip(clip_rows(draw.view)) {
                registers.write_register(VERTEX_BANK, at, row);
            }
            registers.write_register(PIXEL_BANK, 0, decal_branch(self.blend));
            registers.write_register(PIXEL_BANK, 1, [decal_alpha_reference(self.layer, density), 0.0, 0.0, 0.0]);
        });
    }

    fn images(&self, visit: &mut dyn FnMut(&MaterialTexture, TextureKind)) {
        self.pass.images(visit);
    }

    fn passes(&self, visit: &mut dyn FnMut(EntryName, VertexKind, &PassRef)) {
        self.pass.passes(visit);
    }
}

/// The two shaders that `_rasterizer_decals_begin` (MCC `0x842880`) and
/// `set_decal_shader` (`0x85B750`) bind.
fn decal_request() -> PassRequest {
    PassRequest::Halo1 {
        vertex: Halo1Vertex::Kit("decal.vsh".to_owned()),
        file: r"shaders\fx\decal_shader.psh".to_owned(),
        entry: "main".to_owned(),
        alpha_reference: None,
    }
}

fn material(build: &MaterialBuild<'_>, key: &LiveDecalKey, live: bool) -> Result<MaterialEntry, String> {
    let sampler = SamplerState { address: [wgpu::AddressMode::ClampToEdge; 3], filter: Filter::Trilinear, anisotropy: 1, border: None, lod: [None; 2] };
    let texture = key.map.as_ref()
        .and_then(|map| build.tags.noted(build.tags.key((b"bitm", map.as_str()))))
        .and_then(|map| build.textures.get(build.tags, &BitmapUse::Tag(map), key.bitmap_index as u32, TextureKind::D2, sampler))
        .unwrap_or_else(|| build.textures.bitmap(build.tags, None, DefaultImage::White, TextureKind::D2, sampler));
    let mut translated = build.shaders.pass(&decal_request()).map_err(|fault| fault_text(&fault))?;
    if live {
        translated = Arc::new(LIVE_DECAL_FEED.apply(&translated)?);
    }
    let layout = if live { crate::rasterizer::rasterizer_vertex_definitions::placeholder_layout() } else { decal_layout() };
    let mut pass = ShaderPass::linked(build, "decal_shader.psh main".to_owned(), translated)
        .entry(decal_entry(key.layer))
        .layout(layout.id())
        .state(decal_layer_state(key.blend_function, key.layer))
        .texture("s0", texture);
    if live {
        pass = pass.storage(FEED_BUFFER, NO_CORNERS.clone());
    }
    let passes = Arc::new(CeDecalMaterial { layer: key.layer, blend: key.blend_function, pass: pass.build()?, live });
    Ok(MaterialEntry { passes, origin: None, wants_scope_camera: false })
}

/// [`material`], or `None` with a note when the kit lacks a file of it, or when
/// making it panics: that costs the decals of `key` alone.
fn guarded_decal_material(build: &MaterialBuild<'_>, key: &LiveDecalKey, live: bool) -> Option<MaterialEntry> {
    let bitmap = key.map.as_ref().and_then(|map| build.tags.key((b"bitm", map.as_str())).ok());
    guarded_result(build.tags, bitmap.as_ref(), || material(build, key, live)).map_err(|why| build.tags.note(why)).ok()
}

/// Halo CE's placed and effect decals.
pub struct CeDecalLayer {
    rows: HashMap<(ClusterReference, u8), Vec<u32>>,
    /// By live key; `None`: its material could not be made.
    live_slots: Vec<Option<(u32, u8)>>,
    live: CeLiveDecals,
    inputs: Halo1DecalInputs,
    level: blam_sim::scenario::scenario_zone_state::LoadedLevel,
}

fn decal_instance(mesh: crate::render::render_mesh::MeshId, cluster: Option<(u8, u16)>, pick: PickId) -> Instance {
    Instance {
        mesh, transform: IDENTITY_TRANSFORM, lighting: InstanceLighting::None, cubemap: None,
        fade: FadeRange::default(), cluster, tags: DrawableTags::DECAL, pick,
        object: None, parts: PartChoice::All, layer: Layer::Decals,
    }
}

impl CeDecalLayer {
    pub fn build(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let Some(level) = cx.level else { return Ok(None) };
        let Some(assembly) = level.assembly.halo1() else { return Ok(None) };
        let mut inputs = Halo1DecalInputs::default();
        halo1_decal_inputs_add(cx.tags, &mut inputs, cx.effects.runnable().decals.iter().cloned());
        for warning in &inputs.warnings {
            cx.note(warning.as_str());
        }
        let keys = live_decal_keys(&inputs);
        if keys.is_empty() && assembly.decals.meshes.is_empty() && cx.effects.runnable().decals.is_empty() {
            return Ok(None);
        }
        let build = cx.materials()?;
        let live = CeLiveDecals::new(keys, Vec::new(), Arc::new(CeDecalCache::game(&assembly.decals.meshes)));
        let mut live_slots = Vec::new();
        let bounds = level.bsps.iter().fold(Aabb::EMPTY, |bounds, bsp| {
            let [min, max] = bsp.structure.world_bounds;
            bounds.union(Aabb { min, max })
        });
        let live_vertices = VertexRange::from(vec![0u8; 12]);
        let live_indices = IndexRange::from(vec![0u32, 1, 2]);
        for ((key, cell), at) in live.keys() {
            debug_assert_eq!(at, live_slots.len());
            let Some(entry) = guarded_decal_material(build, &key, true) else {
                live_slots.push(None);
                continue;
            };
            let id = sink.material(entry);
            let desc = MeshDesc::new(crate::rasterizer::rasterizer_vertex_definitions::placeholder_layout(), live_vertices.clone(), live_indices.clone(), vec![MeshPart::new(0, 3, id)], bounds);
            let mesh = sink.mesh(desc);
            live_slots.push(Some((sink.instance(decal_instance(mesh, cell, PickId::NONE)), key.layer)));
        }

        let mut placed: Vec<_> = assembly.decals.meshes.iter().rev()
            .filter(|mesh| !mesh.vertices.is_empty() && mesh.indices.len() >= 3)
            .collect();
        placed.sort_by_key(|mesh| (mesh.bsp, mesh.cluster, mesh.layer));

        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        let mut runs = Vec::new();
        let mut materials = HashMap::new();
        // Only neighbors in a layer's cluster list share a batch (0x4E5270, 0x4E44A0).
        for run in placed.chunk_by(|a, b| {
            (a.bsp, a.cluster) == (b.bsp, b.cluster) && LiveDecalKey::of(a) == LiveDecalKey::of(b)
        }) {
            let first = run[0];
            let key = LiveDecalKey::of(first);
            let made = *materials.entry(key.clone()).or_insert_with(|| guarded_decal_material(build, &key, false).map(|entry| sink.material(entry)));
            let Some(id) = made else { continue };
            let start = indices.len() as u32;
            let mut bounds = Aabb::EMPTY;
            for mesh in run {
                let base = (vertices.len() / DECAL_STRIDE as usize) as u32;
                vertices.extend(decal_vertices(mesh));
                indices.extend(mesh.indices.as_chunks::<3>().0.iter()
                    .filter(|triangle| triangle.iter().all(|&i| (i as usize) < mesh.vertices.len()))
                    .flatten().map(|&i| base + i));
                bounds = bounds.union(Aabb::from_points(mesh.vertices.iter().map(|v| v.position)));
            }
            let count = indices.len() as u32 - start;
            if count != 0 {
                runs.push((first, bounds, MeshPart::new(start, count, id)));
            }
        }
        let vertices = VertexRange::from(vertices);
        let indices = IndexRange::from(indices);
        let mut rows: HashMap<_, Vec<_>> = HashMap::new();
        for (first, bounds, part) in runs {
            let cluster = ClusterReference { bsp: first.bsp, cluster: first.cluster };
            let mesh = sink.mesh(MeshDesc::new(decal_layout(), vertices.clone(), indices.clone(), vec![part], bounds));
            let slot = sink.instance(decal_instance(mesh, Some((first.bsp, first.cluster)), PickId::new(pick_kind::DECAL, first.scenario_decal)));
            rows.entry((cluster, first.layer)).or_default().push(slot);
        }
        Ok(Some(Self { rows, live_slots, live, inputs, level: level.clone() }))
    }

    fn push(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo1Game>, warm: bool) {
        for (slot, id, layer, entry, reference) in [
            (Halo1Slot::DecalsLight, StageId::DecalsLight, 2, DECAL_EARLY, 0),
            (Halo1Slot::DecalsLight, StageId::DecalsLight, ALPHA_TESTED_LAYER, DECAL_EARLY, ALPHA_TESTED_DECAL_STENCIL),
            (Halo1Slot::DecalsPrimary, StageId::DecalsPrimary, 0, DECAL_LATE, 0),
            (Halo1Slot::DecalsPrimary, StageId::DecalsSecondary, 1, DECAL_LATE, 0),
            (Halo1Slot::DecalsWater, StageId::DecalsWater, 4, DECAL_WATER, 0),
        ] {
            let (draws, effects) = if warm {
                let mut draws = Vec::new();
                draws.extend(self.rows.iter().filter(|((_, number), _)| *number == layer).flat_map(|(_, rows)| rows).map(|&slot| (slot, 1.0)));
                draws.sort_unstable_by_key(|&(slot, _)| slot);
                draws.extend(self.live_slots.iter().flatten().filter(|(_, number)| *number == layer).map(|&(slot, _)| (slot, 1.0)));
                (draws, Vec::new())
            } else {
                (Vec::new(), self.ordered(cx, layer).into_iter().map(Arc::new).collect())
            };
            if draws.is_empty() && effects.is_empty() {
                continue;
            }
            out.push(slot, StageDesc {
                targets: TargetSet { color: vec![TargetRef::Ldr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
                view: Some(Arc::new(StageView { view: cx.input.view, visible: Some(VisibleSet::new(draws, Vec::new())), viewport: None })),
                stencil_reference: reference,
                depth_read_only: reference == 0,
                ..StageDesc::draw(id, DrawStage { select: Select { tags: DrawableTags::DECAL, pass: PassFilter::All }, entry, order: DrawOrder::AsListed, effects, ..DrawStage::default() })
            });
        }
    }

    fn ordered(&self, cx: &FrameContext<'_>, layer: u8) -> Option<EffectStage> {
        let mut runs: Vec<EffectStageDraw> = Vec::new();
        let mut indices = Vec::new();
        let mut bytes = Vec::new();
        let mut last_material = None;
        let mut append = |slot, length| {
            let material = cx.world.mesh(cx.world.instance(slot).mesh).desc.parts[0].material;
            if let Some(last) = runs.last_mut().filter(|_| last_material == Some(material)) {
                last.indices.end += length;
            } else {
                let start = runs.last().map_or(0, |last| last.indices.end);
                runs.push(EffectStageDraw::new(slot, start..start + length, None));
                last_material = Some(material);
            }
        };
        for &cluster in &cx.visible.clusters {
            self.live.in_cluster(cluster, |object| carrier_shown(cx.input, cx.world.objects.objects(), object), |key, records| {
                let Some(&Some((slot, number))) = self.live_slots.get(key) else { return };
                if number != layer {
                    return;
                }
                let stride = LIVE_DECAL_FLOATS * 4;
                let first = (bytes.len() / stride) as u32;
                let count = (records.len() / stride) as u32;
                bytes.extend_from_slice(records);
                append(slot, count);
                indices.extend(first..first + count);
            });
            for &slot in self.rows.get(&(cluster, layer)).into_iter().flatten() {
                let mesh = &cx.world.mesh(cx.world.instance(slot).mesh).desc;
                let Some(part) = mesh.parts.first() else { continue };
                let range = part.index_start..part.index_start + part.index_count;
                append(slot, part.index_count);
                indices.extend(range.filter_map(|at| mesh.indices.get(at)));
            }
        }
        (!runs.is_empty()).then(|| EffectStage::new(runs, indices, StorageData::new(bytes.into()), Arc::default()))
    }
}

impl LayerOutput for CeDecalLayer {
    fn rebase(&mut self, at: SceneBase) {
        for slot in self.rows.values_mut().flatten() {
            *slot += at.instance;
        }
        for (slot, _) in self.live_slots.iter_mut().flatten() {
            *slot += at.instance;
        }
    }
}

impl FrameFeature<Halo1Game> for CeDecalLayer {
    fn step(&mut self, cx: &StepContext<'_>, sim: &mut SimWorld) {
        self.live.advance_requests(&self.level, &self.inputs, sim.effects.take_decals(), cx.moment.time);
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo1Game>) {
        self.push(cx, out, false);
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo1Game>) {
        self.push(cx, out, true);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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

        assert!(Halo1Slot::DecalsLight < Halo1Slot::StructureDiffuse);
        assert!(Halo1Slot::StructureDiffuse < Halo1Slot::DecalsPrimary);
    }

    /// The framebuffer blend functions (`rasterizer_set_framebuffer_blend_function`,
    /// MCC 0x840350): each one's factors and operation, RGBA written for the
    /// two multiplies only.
    #[test]
    fn blends_follow_the_framebuffer_table() {
        use wgpu::{BlendFactor as F, BlendOperation as O, ColorWrites};
        let rgb = (ColorWrites::RED | ColorWrites::GREEN | ColorWrites::BLUE).bits() as u8;
        for (function, (src, dst, operation), mask) in [
            (0, (F::SrcAlpha, F::OneMinusSrcAlpha, O::Add), rgb),
            (1, (F::Dst, F::Zero, O::Add), ColorWrites::ALL.bits() as u8),
            (2, (F::Dst, F::Src, O::Add), ColorWrites::ALL.bits() as u8),
            (3, (F::One, F::One, O::Add), rgb),
            (4, (F::One, F::One, O::ReverseSubtract), rgb),
            (5, (F::One, F::One, O::Min), rgb),
            (6, (F::One, F::One, O::Max), rgb),
            (7, (F::One, F::OneMinusSrcAlpha, O::Add), rgb),
        ] {
            let (blend, written) = decal_blend(function);
            let component = wgpu::BlendComponent { src_factor: src, dst_factor: dst, operation };
            assert_eq!((blend.color, blend.alpha, written), (component, component, mask), "function {function}");
        }
        assert_ne!(decal_blend(0).0, decal_blend(3).0, "alpha blend is not add");
    }

    /// `set_decal_shader` (MCC 0x85B750): pixel c0 selects the branch by
    /// function, c1.x is the alpha reference by layer and atmosphere; the
    /// layers draw in their passes; a batch tests depth without writing it,
    /// biased toward the camera, and culls as the structure's passes.
    #[test]
    fn constants_follow_set_decal_shader() {
        assert_eq!(decal_branch(0), [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(decal_branch(1), [0.0, 1.0, 0.0, 0.0]);
        assert_eq!(decal_branch(5), decal_branch(1));
        assert_eq!(decal_branch(2), [0.0, 0.0, 1.0, 0.0]);
        assert_eq!(decal_branch(3), [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(decal_branch(4), decal_branch(3));
        assert_eq!(decal_branch(6), decal_branch(3));
        assert_eq!(decal_branch(7), [0.0; 4]);
        assert!((decal_alpha_reference(3, 0.0) - (127.0 / 255.0 + 0.001)).abs() < 1e-6);
        assert_eq!(decal_alpha_reference(0, 1.0), 0.001);
        assert_eq!(decal_alpha_reference(0, 0.5), 0.0);
        assert_eq!(
            [0, 1, 2, 3, 4].map(decal_entry),
            [DECAL_LATE, DECAL_LATE, DECAL_EARLY, DECAL_EARLY, DECAL_WATER]
        );
        let state = decal_state(3);
        assert!(!state.depth_write);
        assert_eq!(state.depth_compare, CompareKey::new(CompareFunction::GreaterEqual));
        assert_eq!(state.bias, DepthBiasKey::new(DECAL_DEPTH_BIAS, 0.0));
        assert_eq!(state.cull, crate::rasterizer::rasterizer_states::CullKey::FRONT);
    }

    /// The kit's two files make the pass of both kinds of batch, with the names
    /// and registers that [`CeDecalMaterial`] writes.
    #[test]
    fn the_kits_decal_shader_takes_both_batches() {
        use blam_shade::hlsl::emit::Stage;
        use blam_shade::hlsl::naga_check::naga_check;
        use blam_shade::shader_library::{ShaderLibrary, ShaderLibraryConfig};
        use blam_sim::render_methods::shader_files::TagShaderFiles;

        let Some(kit) = blam_sim::tag_files::test_kits::kit(blam_tags::game::GameId::HaloCe) else { return };
        let session = ShaderLibrary::new(ShaderLibraryConfig::default()).session(TagShaderFiles::new(&kit.tags()));
        let placed = session.pass(&decal_request()).unwrap_or_else(|fault| panic!("{}", fault_text(&fault)));
        let live = LIVE_DECAL_FEED.apply(&placed).unwrap_or_else(|why| panic!("{why}"));
        let text = live.vertex.source().text();
        naga_check(text, Stage::Vertex).unwrap_or_else(|why| panic!("{why}\n{text}"));
        assert!(live.interface.attributes.is_empty() && !placed.interface.attributes.is_empty());
        for pass in [&*placed, &live] {
            assert_eq!(pass.interface.textures.iter().map(|texture| texture.name.as_str()).collect::<Vec<_>>(), ["s0"]);
            let block = pass.interface.block(BlockLifetime::Draw).expect("the registers of a draw");
            let mut bytes = vec![0u8; block.size as usize];
            let mut registers = UniformWriter::new(block, &mut bytes);
            for (bank, at) in [(VERTEX_BANK, 0), (VERTEX_BANK, 3), (PIXEL_BANK, 0), (PIXEL_BANK, 1)] {
                registers.write_register(bank, at, [1.0; 4]);
            }
            // c1, the alpha a pixel needs, is a single float in the source.
            let written = bytes.as_chunks::<4>().0.iter().filter(|word| f32::from_le_bytes(**word) == 1.0).count();
            assert!((13..=16).contains(&written), "{written}");
        }
    }

    /// 36-byte records: position, the `(a, r, g, b)` color bytes as RGBA,
    /// texcoord; the layout ends where a record does.
    #[test]
    fn decal_records_carry_rgba() {
        use blam_sim::structures::structure_runtime_decals_halo1::Halo1DecalVertex;
        use blam_tags_definitions::runtime::TagReference;
        let mesh = Halo1DecalMesh {
            runtime_decal: 0,
            scenario_decal: 0,
            definition: TagReference { group: Some(u32::from_be_bytes(*b"deca")), path: "d".to_owned() },
            bsp: 0,
            cluster: 2,
            layer: 0,
            blend_function: 1,
            map: None,
            sequence: 0,
            bitmap_index: 0,
            color: [255, 51, 102, 0],
            vertices: vec![Halo1DecalVertex { position: [1.0, 2.0, 3.0], texcoord: [0.5, 0.25] }],
            indices: vec![0, 0, 0],
            triangle_planes: vec![[0.0, 0.0, 1.0, 0.0]],
            against_polygon: 0,
            wrapped_polygons: 0,
            radius: 1.0,
            intensity: 255,
            lifetime: 0.0,
            decay: 0.0,
            pages: 0,
            cache_id: None,
            locked: true,
        };
        assert_eq!(decal_color(&mesh), [0.2, 0.4, 0.0, 1.0]);
        let bytes = decal_vertices(&mesh);
        assert_eq!(bytes.len(), DECAL_STRIDE as usize);
        let float = |at: usize| f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        assert_eq!(
            [0, 4, 8, 12, 16, 20, 24, 28, 32].map(float),
            [1.0, 2.0, 3.0, 0.2, 0.4, 0.0, 1.0, 0.5, 0.25]
        );
        let layout = decal_layout();
        let end = layout.attributes.iter().map(|attribute| attribute.offset + attribute.format.size()).max().unwrap();
        assert_eq!(end, layout.stride);
    }
}

