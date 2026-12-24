//! Halo 2's shadow and gel programs over existing material entries.

use std::collections::{BTreeMap, HashMap};
use std::ops::Range;
use std::sync::Arc;

use blam_shade::engine_constants::DRAW_WGSL;
use blam_shade::interface::TextureKind;
use blam_shade::stage::ShaderStage;
use blam_shade::uniform_writer::UniformValue;
use blam_sim::render::render_layers_dx9::Dx9Layer;
use blam_sim::render::render_lights_dx9::SHADOW_BIAS;
use blam_sim::render::render_primitive_halo2::render_layer_of;
use blam_sim::render::render_view::View;
use blam_sim::render_methods::render_method_forms::{BitmapUse, ExternTexture};
use blam_tags::{TagKey, game::GameId};

use crate::cache::texture_table::TextureTable;
use crate::main::preview_load::LoadCx;
use crate::rasterizer::rasterizer_dynamic_buffer::BindingWriter;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::{BlendKey, CompareKey, CullKey, PassState, VertexLayoutId};
use crate::rasterizer::rasterizer_vertex_definitions::location;
use crate::rasterizer::rasterizer_wgsl::TO_CLIP_WGSL;
use crate::render::render_frame_ids::TargetId;
use crate::render::render_instance::DrawableTags;
use crate::render::render_mesh::{MeshDesc, PartKind, SortPlane};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_shadow_pass::SHADOW_GENERATE;
use crate::render::render_stages::TargetRef;
use crate::render::render_world::WorldRef;
use crate::render_methods::dressed::Dressed;
use crate::render_methods::dx9_material::{Dx9Material, layer_entry};
use crate::render_methods::material_build::{MaterialBuild, request_ahead};
use crate::render_methods::render_method_submit::{
    DrawContext, EntryFacts, EntryName, MaterialEntry, MaterialPasses, MaterialSort, MaterialTexture, PassRef, VertexKind, next_revision,
};
use crate::render_methods::shader_pass::{DrawSlots, ShaderPass};

pub(super) const LAMP_MAP: TargetRef = TargetRef::Frame(TargetId::LightShadowMap);
pub(super) const LAMP_CASTER: EntryName = EntryName("h2 lamp caster");
pub(super) const LAMP_MASK: EntryName = EntryName("h2 lamp mask");
const PROJECTED_MAP: TargetRef = TargetRef::Frame(TargetId::ShadowMapBlur);

/// Only the extra entries are changed. In particular the source material keeps
/// its transparent sorting, texture animations and ordinary light passes.
pub(crate) struct ShadowEntries {
    revision: u64,
    pub(crate) inner: Arc<dyn MaterialPasses>,
    programs: Programs,
    projected: bool,
    fallback_caster: bool,
}

impl ShadowEntries {
    fn new(inner: Arc<dyn MaterialPasses>, programs: Programs) -> Option<Self> {
        let projected = dx9(inner.as_ref())?.receives().shadows;
        let mut native_caster = false;
        inner.passes(&mut |entry, _, _| native_caster |= entry == SHADOW_GENERATE);
        // A part the game leaves out of the map gets no caster of its own
        // either: one an edit adds is drawn by this entry ([`generates_shadow`]).
        let generates = generates_shadow(inner.as_ref()).unwrap_or(false);
        Some(Self { revision: next_revision(), inner, programs, projected, fallback_caster: generates && !native_caster })
    }

    /// Reuses the layout's programs while taking the edited shader's own
    /// passes and current receiver flags.
    pub(crate) fn around(&self, inner: Arc<dyn MaterialPasses>) -> Option<(Arc<dyn MaterialPasses>, bool)> {
        let next = Self::new(inner, self.programs.clone())?;
        let changed_entries = next.projected != self.projected || next.fallback_caster != self.fallback_caster;
        Some((Arc::new(next), changed_entries))
    }

    pub(crate) fn uses_bitmap(&self, tag: &TagKey) -> bool {
        self.projected && self.programs.near_tag.as_ref() == Some(tag)
    }

    fn extra(&self, entry: EntryName) -> Option<&ShaderPass> {
        if entry == LAMP_CASTER {
            Some(&self.programs.caster)
        } else if entry == layer_entry(Dx9Layer::GelMask) {
            Some(&self.programs.gel)
        } else if entry == LAMP_MASK {
            Some(&self.programs.shadowed_gel)
        } else if entry == layer_entry(Dx9Layer::ShadowCaster) {
            Some(&self.programs.studio_map)
        } else if entry == layer_entry(Dx9Layer::ShadowMask) {
            Some(&self.programs.studio_mask)
        } else if entry == layer_entry(Dx9Layer::ShadowApply) && self.projected {
            Some(&self.programs.projected)
        } else if entry == SHADOW_GENERATE && self.fallback_caster {
            Some(&self.programs.projected_caster)
        } else {
            None
        }
    }

    fn for_entry(&self, entry: EntryName) -> &dyn MaterialPasses {
        match self.extra(entry) {
            Some(pass) => pass,
            None => self.inner.as_ref(),
        }
    }

    /// Whether part `part` of `source` is in the `shadow generate` layer at the
    /// level of detail the camera's `view` draws it at (Sapien 0x82CBE7: the
    /// drawn level's bits, not those of every level). `None`: this material
    /// has no caster of its own.
    fn drawn_in_generate(&self, world: WorldRef<'_>, view: &View, source: u32, part: u32) -> Option<bool> {
        if !self.fallback_caster {
            return None;
        }
        dx9(self.inner.as_ref())?.halo2_drawn_layers(world, view, source, part).map(layers_generate)
    }

    fn extras(&self) -> impl Iterator<Item = &ShaderPass> {
        let passes = &self.programs;
        [&*passes.caster, &*passes.gel, &*passes.shadowed_gel, &*passes.studio_map, &*passes.studio_mask].into_iter()
            .chain(self.projected.then_some(&*passes.projected))
            .chain(self.fallback_caster.then_some(&*passes.projected_caster))
    }
}

impl MaterialPasses for ShadowEntries {
    fn revision(&self) -> u64 { self.revision }
    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> { self.for_entry(entry).pass(entry, vertex) }
    fn facts(&self, entry: EntryName) -> EntryFacts { self.for_entry(entry).facts(entry) }
    fn frame_inputs(&self, entry: EntryName, visit: &mut dyn FnMut(TargetRef)) {
        self.for_entry(entry).frame_inputs(entry, visit);
    }
    fn view_inputs(&self, entry: EntryName, visit: &mut dyn FnMut(ExternTexture)) {
        self.for_entry(entry).view_inputs(entry, visit);
    }
    fn bind(&self, entry: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) { self.for_entry(entry).bind(entry, draw, out); }
    fn bind_draw(&self, entry: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) { self.for_entry(entry).bind_draw(entry, draw, out); }
    fn live_indices(&self, entry: EntryName, draw: &DrawContext<'_>) -> Option<Range<u32>> {
        if entry == SHADOW_GENERATE {
            let source = super::render_lightmap_shadows_halo2::caster_source(draw.world.instance(draw.instance), draw.instance);
            if self.drawn_in_generate(draw.world, &draw.frame.view, source, draw.part) == Some(false) {
                return Some(0..0);
            }
        }
        self.for_entry(entry).live_indices(entry, draw)
    }
    fn images(&self, visit: &mut dyn FnMut(&MaterialTexture, TextureKind)) {
        self.inner.images(visit);
        for pass in self.extras() { pass.images(visit); }
    }
    fn passes(&self, visit: &mut dyn FnMut(EntryName, VertexKind, &PassRef)) {
        self.inner.passes(&mut |entry, vertex, pass| {
            if self.extra(entry).is_none() {
                visit(entry, vertex, pass);
            }
        });
        for pass in self.extras() { pass.passes(visit); }
    }
    fn sort(&self) -> MaterialSort { self.inner.sort() }
    fn view_sort(&self, view: &View) -> Option<([f32; 3], SortPlane)> { self.inner.view_sort(view) }
}

#[derive(Clone)]
struct Programs {
    caster: Arc<ShaderPass>,
    gel: Arc<ShaderPass>,
    shadowed_gel: Arc<ShaderPass>,
    projected: Arc<ShaderPass>,
    projected_caster: Arc<ShaderPass>,
    studio_map: Arc<ShaderPass>,
    studio_mask: Arc<ShaderPass>,
    near_tag: Option<TagKey>,
}

/// Installs the programs once per vertex layout over the merged scene. The
/// source instances keep their own slots and receiver part lists.
pub(super) fn install(cx: &LoadCx<'_>, sink: &mut SceneSink) {
    let Ok(build) = cx.materials() else { return };
    let scene = &mut sink.scene;
    let receivers = DrawableTags::STRUCTURE.union(DrawableTags::INSTANCE).union(DrawableTags::OBJECT);
    let meshes = scene.instances.iter().filter(|row| row.tags.intersects(receivers))
        .filter_map(|row| scene.meshes.get(row.mesh.0 as usize)).map(|entry| &entry.desc);
    install_entries(build, meshes, sink.base.material, &mut scene.materials);
}

/// Edits and preview completion build only the geometry they did not have.
/// Install before publishing the edit; its meshes already name final ids.
pub(crate) fn install_edit(cx: &MaterialBuild<'_>, added: &mut SceneSink) {
    if cx.game == GameId::Halo2 {
        let scene = &mut added.scene;
        install_entries(cx, scene.meshes.iter().map(|entry| &entry.desc), added.base.material, &mut scene.materials);
    }
}

fn install_entries<'a>(
    cx: &MaterialBuild<'_>, meshes: impl Iterator<Item = &'a MeshDesc>, base: u32, entries: &mut [MaterialEntry],
) {
    let mut materials = BTreeMap::new();
    for mesh in meshes {
        let has = |semantic| {
            let at = location(semantic);
            std::iter::once(&mesh.layout).chain(mesh.streams.iter().map(|stream| &stream.layout))
                .any(|layout| layout.attributes.iter().any(|attribute| attribute.location == at))
        };
        if !has("NORMAL0") {
            continue;
        }
        let posed = !mesh.nodes.is_empty() && has("BLENDWEIGHT0") && has("BLENDINDICES0");
        let layout = mesh.layout_id();
        for part in mesh.parts.iter().filter(|part| part.kind == PartKind::Opaque) {
            if let Some(slot) = part.material.0.checked_sub(base) {
                materials.entry(slot as usize).or_insert((layout, posed));
            }
        }
    }
    if materials.is_empty() {
        return;
    }
    let near_tag = cx.tags.key((b"bitm", "rasterizer\\linear_corner_fade")).ok();
    let near = near_tag.as_ref().and_then(|key| cx.textures.get(cx.tags, &BitmapUse::Tag(key.clone()), 0, TextureKind::D2, SamplerState::LINEAR_CLAMP))
        .unwrap_or_else(|| TextureTable::constant(TextureKind::D2, [0, 0, 0, 255], SamplerState::LINEAR_CLAMP));
    let mut programs = HashMap::new();
    for (id, key) in materials {
        let Some(material) = entries.get_mut(id) else { continue };
        if dx9(material.passes.as_ref()).is_none() {
            continue;
        }
        let passes = programs.entry(key).or_insert_with(|| Programs::make(key.0, key.1, near.clone(), near_tag.clone()));
        match passes {
            Ok(passes) => {
                if let Some(entries) = ShadowEntries::new(material.passes.clone(), passes.clone()) {
                    request_ahead(cx.sink, &entries);
                    material.passes = Arc::new(entries);
                }
            }
            Err(error) => cx.tags.note(error.clone()),
        }
    }
}

fn dx9(passes: &dyn MaterialPasses) -> Option<&Dx9Material> {
    let erased = passes as &dyn std::any::Any;
    erased.downcast_ref::<Dx9Material>().or_else(|| dx9(erased.downcast_ref::<Dressed>()?.inner.as_ref()))
}

/// Whether a Halo 2 part drawn by `passes` is drawn into its object's shadow
/// map: its template has a pass in the `shadow generate` layer. Sapien draws the
/// casters by render layer 10 alone (`lightmap_shadow` `0x81581F`, and a
/// dynamic light's `0x813EF8`); a primitive is drawn in a
/// layer only with that layer's bit (`0x82CCB8`), which it takes from its
/// shader's (`0x82CBE7`), set for each layer with a pass (`0x83BF33`, the tag's
/// layer to the render layer by `0x817E50`). `None`: not a DX9 material.
pub(super) fn generates_shadow(passes: &dyn MaterialPasses) -> Option<bool> {
    let erased = passes as &dyn std::any::Any;
    let material = match erased.downcast_ref::<ShadowEntries>() {
        Some(entries) => dx9(entries.inner.as_ref()),
        None => dx9(passes),
    }?;
    Some(layers_generate(material.receives().layers))
}

/// [`ShadowEntries::drawn_in_generate`] of `passes`, for what a kept map holds.
pub(super) fn drawn_in_generate(passes: &dyn MaterialPasses, world: WorldRef<'_>, view: &View, source: u32, part: u32) -> Option<bool> {
    (passes as &dyn std::any::Any).downcast_ref::<ShadowEntries>()?.drawn_in_generate(world, view, source, part)
}

/// Whether the levels of detail of a Halo 2 part's shader differ in the
/// `shadow generate` layer, so that the level drawn decides whether it casts.
pub(super) fn generates_by_level(passes: &dyn MaterialPasses) -> bool {
    let erased = passes as &dyn std::any::Any;
    let material = match erased.downcast_ref::<ShadowEntries>() {
        Some(entries) => dx9(entries.inner.as_ref()),
        None => dx9(passes),
    };
    let layer = render_layer_of("shadow generate").map_or(0, |layer| 1u32 << layer);
    material.is_some_and(|material| material.halo2_levels_differ_in(layer))
}

/// Whether a shader of render `layers` (bit n for render layer n) draws in the
/// `shadow generate` one.
fn layers_generate(layers: u32) -> bool {
    render_layer_of("shadow generate").is_some_and(|layer| layers & (1 << layer) != 0)
}

const POSE_ROWS: usize = 384;

fn pose_rows(draw: &DrawContext<'_>) -> [[f32; 4]; POSE_ROWS] {
    const IDENTITY: [[f32; 4]; 3] = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
    let pose = draw.world.object_of(draw.instance).and_then(|object| object.pose.as_deref());
    let nodes = &draw.world.mesh(draw.mesh).desc.nodes;
    let mut rows = [[0.0; 4]; POSE_ROWS];
    for (node, target) in rows.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        let offset = nodes.get(node).filter(|&&index| index != u16::MAX).map(|&index| usize::from(index) * 3);
        target.copy_from_slice(offset.and_then(|offset| pose?.get(offset..offset + 3)).unwrap_or(&IDENTITY));
    }
    rows
}

fn read_overrides(draw: &DrawContext<'_>, slots: &mut DrawSlots<'_>, first_slot: usize, names: &[&str]) {
    let Some(values) = draw.overrides else { return };
    for (slot, name) in names.iter().enumerate() {
        if let Some((_, _, value)) = values.values.iter().find(|(owner, known, _)| owner.is_none_or(|owner| owner == draw.instance) && known == name) {
            slots.set(first_slot + slot, value.as_uniform());
        }
    }
}

impl Programs {
    fn make(layout: VertexLayoutId, posed: bool, near: MaterialTexture, near_tag: Option<TagKey>) -> Result<Self, String> {
        let vertex = vertex_source(posed, false);
        let vertex = ShaderStage::wgsl("halo 2 shadow receiver", vertex, "vs_receiver");
        let mut caster = ShaderPass::wgsl(vertex.clone(), None, &[]).entry(LAMP_CASTER).layout(layout).state(PassState::depth_only());
        let black = ShaderStage::wgsl("halo 2 projected shadow caster", r"
@fragment fn fs_silhouette() -> @location(0) vec4<f32> { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
", "fs_silhouette");
        let mut projected_caster = ShaderPass::wgsl(vertex.clone(), Some(black), &[])
            .entry(SHADOW_GENERATE).layout(layout).state(PassState::opaque());
        if posed {
            let write = Arc::new(|draw: &DrawContext<'_>, slots: &mut DrawSlots<'_>| slots.set(0, UniformValue::Rows(&pose_rows(draw))));
            caster = caster.draw_values(&["nodes"], write.clone());
            projected_caster = projected_caster.draw_values(&["nodes"], write);
        }
        let blend = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Dst, dst_factor: wgpu::BlendFactor::Zero, operation: wgpu::BlendOperation::Add };
        let test = PassState { depth_write: false, depth_compare: CompareKey::new(wgpu::CompareFunction::Equal), cull: CullKey::NONE, ..PassState::opaque() };
        let rgb = (wgpu::ColorWrites::RED | wgpu::ColorWrites::GREEN | wgpu::ColorWrites::BLUE).bits() as u8;
        let (studio_map, studio_mask) = dx9_shadow_passes(layout, posed, vertex.clone(), &test)?;
        let projected = ShaderPass::wgsl(vertex.clone(), Some(ShaderStage::wgsl("halo 2 projected shadow", PROJECTED_WGSL, "fs_shadow")), &[TextureKind::D2, TextureKind::D2])
            .entry(layer_entry(Dx9Layer::ShadowApply)).layout(layout)
            .state(PassState { write_mask: [rgb, 0, 0, 0], blend: [BlendKey::new(Some(wgpu::BlendState { color: blend, alpha: blend })); 4], ..test })
            .texture("map", MaterialTexture::frame(PROJECTED_MAP, SamplerState::LINEAR_CLAMP)).texture("near", near);
        let projected_names: &'static [&str] = if posed { &["u_shadow", "shadow_fade", "nodes"] } else { &["u_shadow", "shadow_fade"] };
        let projected = projected.draw_values(projected_names, Arc::new(move |draw, slots| {
            read_overrides(draw, slots, 0, &projected_names[..2]);
            if posed { slots.set(2, UniformValue::Rows(&pose_rows(draw))); }
        })).build()?;
        let mask = |shadowed| {
            let source = format!("{GEL_WGSL}{}", if shadowed { LAMP_WGSL } else { UNLIT_GEL_WGSL });
            let entry = if shadowed { LAMP_MASK } else { layer_entry(Dx9Layer::GelMask) };
            let kinds: &'static [TextureKind] = if shadowed { &[TextureKind::D2, TextureKind::D2] } else { &[TextureKind::D2] };
            let mut pass = ShaderPass::wgsl(vertex.clone(), Some(ShaderStage::wgsl("halo 2 projected light mask", source, "fs_mask")), kinds)
                .entry(entry).layout(layout)
                .state(PassState { write_mask: [wgpu::ColorWrites::ALPHA.bits() as u8, 0, 0, 0], ..test })
                .texture("gel", TextureTable::constant(TextureKind::D2, [255; 4], SamplerState::LINEAR_CLAMP));
            if shadowed {
                pass = pass.texture("lamp_map", MaterialTexture::frame(LAMP_MAP, SamplerState::point_clamp()));
            }
            let names: &'static [&str] = match (shadowed, posed) {
                (false, false) => &["u_gel_rows", "u_light_position", "gel"],
                (false, true) => &["u_gel_rows", "u_light_position", "gel", "nodes"],
                (true, false) => &["u_gel_rows", "u_light_position", "gel", "shadow_projection", "lamp_fade"],
                (true, true) => &["u_gel_rows", "u_light_position", "gel", "shadow_projection", "lamp_fade", "nodes"],
            };
            pass.draw_values(names, Arc::new(move |draw, slots| {
                read_overrides(draw, slots, 0, &names[..2]);
                if let Some(gel) = draw.overrides.and_then(|overrides| overrides.role(ExternTexture::AnalyticGobo, draw.instance)) {
                    slots.texture(2, gel.clone());
                }
                if shadowed {
                    read_overrides(draw, slots, 3, &names[3..5]);
                }
                if posed { slots.set(if shadowed { 5 } else { 3 }, UniformValue::Rows(&pose_rows(draw))); }
            })).build()
        };
        Ok(Self {
            caster: caster.build()?, projected, projected_caster: projected_caster.build()?, gel: mask(false)?,
            shadowed_gel: mask(true)?, studio_map, studio_mask, near_tag,
        })
    }
}

fn dx9_shadow_passes(
    layout: VertexLayoutId, posed: bool, vertex: Arc<ShaderStage>, test: &PassState,
) -> Result<(Arc<ShaderPass>, Arc<ShaderPass>), String> {
    let studio = ShaderStage::wgsl("halo 2 preview shadow map", vertex_source(posed, true), "vs_receiver");
    let map = ShaderPass::wgsl(studio, None, &[]).entry(layer_entry(Dx9Layer::ShadowCaster)).layout(layout).state(PassState::depth_only());
    let mask = format!("{STUDIO_BLOCK}{STUDIO_MASK_WGSL}").replace("SHADOW_BIAS", &SHADOW_BIAS.to_string());
    let mask = ShaderPass::wgsl(vertex, Some(ShaderStage::wgsl("halo 2 preview shadow mask", mask, "fs_studio_mask")), &[TextureKind::D2])
        .entry(layer_entry(Dx9Layer::ShadowMask)).layout(layout)
        .state(PassState { write_mask: [0; 4], stencil: crate::render_methods::render_method_submit_halo2::stencil_mark(), ..*test })
        .texture("u_shadow_map", MaterialTexture::frame(TargetRef::Frame(TargetId::SelfShadowMap), SamplerState::point_clamp()));
    let names: &'static [&str] = if posed { &["u_shadow_matrix", "nodes"] } else { &["u_shadow_matrix"] };
    let bind = Arc::new(move |draw: &DrawContext<'_>, slots: &mut DrawSlots<'_>| {
        read_overrides(draw, slots, 0, &names[..1]);
        if posed { slots.set(1, UniformValue::Rows(&pose_rows(draw))); }
    });
    Ok((map.draw_values(names, bind.clone()).build()?, mask.draw_values(names, bind).build()?))
}

/// The receivers' vertex stage. Its passes test `Equal` against the depth the
/// surface's own stage wrote, so its position is `@invariant` as that one's is:
/// without it Metal may work the two out differently in the last bits, and
/// tiles and slivers of the surface fail the test. The sums are written as
/// `moved` and `skin` of `blam_shade::translate::vertex_stages` write them.
fn vertex_source(posed: bool, studio: bool) -> String {
    let arguments = if posed {
        format!("@location({}) weights: vec4<f32>, @location({}) indices: vec4<f32>,", location("BLENDWEIGHT0"), location("BLENDINDICES0"))
    } else { String::new() };
    let (position, normal) = if posed { ("posed(p, 1.0, weights, indices)", "posed(n, 0.0, weights, indices)") } else { ("p", "n") };
    let (matrix, clip) = if studio {
        (STUDIO_BLOCK, "vec4<f32>(mapped.xy, (mapped.w - mapped.z) * 0.5, mapped.w)")
    } else {
        ("", "mapped")
    };
    let project = if studio { "studio.u_shadow_matrix" } else { "view.view_projection" };
    let bone_code = if posed { r"
@group(3) @binding(1) var<uniform> nodes: array<vec4<f32>, 384>;
fn at_node(p: vec4<f32>, index: f32) -> vec3<f32> {
    let start = min(u32(max(index, 0.0) + 0.5), 127u) * 3u;
    return turned(nodes[start], nodes[start + 1u], nodes[start + 2u], p.xyz)
        + p.w * vec3<f32>(nodes[start].w, nodes[start + 1u].w, nodes[start + 2u].w);
}
fn posed(p: vec3<f32>, w: f32, weights: vec4<f32>, indices: vec4<f32>) -> vec3<f32> {
    let v = vec4<f32>(p, w);
    let total = dot(weights, vec4<f32>(1.0));
    if (total <= 0.0001) { return p; }
    return (at_node(v, indices.x) * weights.x + at_node(v, indices.y) * weights.y
        + at_node(v, indices.z) * weights.z + at_node(v, indices.w) * weights.w) / total;
}
" } else { "" };
    format!(r"{DRAW_WGSL}{TO_CLIP_WGSL}{TURNED_WGSL}{bone_code}{matrix}
struct Receiver {{ @builtin(position) @invariant clip: vec4<f32>, @location(0) p: vec3<f32>, @location(1) n: vec3<f32> }};
@vertex fn vs_receiver(@location({pos}) p: vec3<f32>, @location({norm}) n: vec3<f32>, {arguments} @builtin(instance_index) at: u32) -> Receiver {{
    let row = instances[at];
    let placed = {position};
    let position = turned(row.transform[0], row.transform[1], row.transform[2], placed)
        + vec3<f32>(row.transform[0].w, row.transform[1].w, row.transform[2].w);
    let original = {normal};
    let normal = vec3<f32>(dot(row.transform[0].xyz, original), dot(row.transform[1].xyz, original), dot(row.transform[2].xyz, original));
    let mapped = {project} * vec4<f32>(position, 1.0);
    return Receiver(to_clip({clip}), position, normalize(normal));
}}
", pos = location("POSITION0"), norm = location("NORMAL0"))
}

const TURNED_WGSL: &str = r"
fn turned(a: vec4<f32>, b: vec4<f32>, c: vec4<f32>, value: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(a.xyz, value), dot(b.xyz, value), dot(c.xyz, value));
}
";

const STUDIO_BLOCK: &str = r"
struct StudioShadow { u_shadow_matrix: mat4x4<f32> };
@group(3) @binding(3) var<uniform> studio: StudioShadow;
";

const STUDIO_MASK_WGSL: &str = r"
@group(1) @binding(0) var u_shadow_map: texture_depth_2d;
@fragment fn fs_studio_mask(@location(0) p: vec3<f32>) {
    let q = studio.u_shadow_matrix * vec4<f32>(p, 1.0);
    let uv = q.xy * 0.5 + vec2<f32>(0.5);
    let dims = vec2<i32>(textureDimensions(u_shadow_map));
    let texel = clamp(vec2<i32>(uv * vec2<f32>(dims)), vec2<i32>(0), dims - vec2<i32>(1));
    let depth = (1.0 - q.z) * 0.5;
    if (depth + SHADOW_BIAS >= textureLoad(u_shadow_map, texel, 0)) {
        discard;
    }
}
";

const PROJECTED_WGSL: &str = r"
struct Projected { u_shadow: array<vec4<f32>, 8>, shadow_fade: vec4<f32> };
@group(3) @binding(3) var<uniform> draw: Projected;
@group(1) @binding(0) var map: texture_2d<f32>;
@group(1) @binding(1) var map_sampler: sampler;
@group(1) @binding(2) var near: texture_2d<f32>;
@group(1) @binding(3) var near_sampler: sampler;
@fragment fn fs_shadow(@location(0) p: vec3<f32>, @location(1) n: vec3<f32>) -> @location(0) vec4<f32> {
    let d = draw.u_shadow[0].xyz - p;
    let uv = vec2<f32>(dot(d, draw.u_shadow[1].xyz), dot(d, draw.u_shadow[2].xyz)) / dot(d, draw.u_shadow[3].xyz);
    let texel = textureSample(map, map_sampler, uv).rgb;
    let margin = vec2<f32>(1.0 / 512.0);
    let inside = all(uv >= margin) && all(uv <= vec2<f32>(1.0) - margin);
    let q = vec4<f32>(p, 1.0);
    let corner = textureSample(near, near_sampler, vec2<f32>(dot(q, draw.u_shadow[6]), dot(q, draw.u_shadow[7]))).rgb;
    let angle = dot(n, draw.u_shadow[5].xyz);
    let darkness = draw.shadow_fade.x * angle * (vec3<f32>(1.0) - corner);
    return clamp(vec4<f32>(vec3<f32>(1.0) - darkness * (vec3<f32>(1.0) - select(vec3<f32>(1.0), texel, inside)), 1.0), vec4<f32>(0.0), vec4<f32>(1.0));
}
";

const GEL_WGSL: &str = r"
struct Gel { u_gel_rows: array<vec4<f32>, 4>, u_light_position: vec4<f32>, shadow_projection: mat4x4<f32>, lamp_fade: vec4<f32> };
@group(3) @binding(3) var<uniform> draw: Gel;
@group(1) @binding(0) var gel: texture_2d<f32>;
@group(1) @binding(1) var gel_sampler: sampler;
@fragment fn fs_mask(@location(0) p: vec3<f32>) -> @location(0) vec4<f32> {
    let d = draw.u_light_position.xyz - p;
    let rows = draw.u_gel_rows;
    let w = dot(d, rows[2].xyz);
    let uv = vec2<f32>(dot(d, rows[0].xyz) + rows[0].w, dot(d, rows[1].xyz) + rows[1].w) / max(w, 0.00001);
    let value = textureSample(gel, gel_sampler, uv).b;
    let near = dot(d, rows[3].xyz) + rows[3].w;
    let shade = select(1.0 - draw.lamp_fade.x, 1.0, lamp_visible(p));
    return vec4<f32>(1.0, 1.0, 1.0, select(0.0, value * shade, near > 0.5));
}
";

const UNLIT_GEL_WGSL: &str = "fn lamp_visible(p: vec3<f32>) -> bool { return true; }";

const LAMP_WGSL: &str = r"
@group(1) @binding(2) var lamp_map: texture_depth_2d;
fn lamp_visible(p: vec3<f32>) -> bool {
    let clip = draw.shadow_projection * vec4<f32>(p, 1.0);
    let ndc = clip.xyz / clip.w;
    let uv = ndc.xy * 0.5 + vec2<f32>(0.5);
    let dims = vec2<i32>(textureDimensions(lamp_map));
    let at = clamp(vec2<i32>(uv * vec2<f32>(dims)), vec2<i32>(0), dims - vec2<i32>(1));
    return textureLoad(lamp_map, at, 0) <= ndc.z;
}
";

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::render_shadow_pass::tests::assert_valid;
    use crate::render::render_stages::StageKind;
    use blam_tags::game::GameId;

    /// The texts of the preview's self shadow (map and mask), the projected
    /// shadow and the gel masks only meet a compiler when an object or lamp
    /// is drawn. The map stores the near plane (`z` = −`w`) as reversed 1
    /// and the far as 0, and the mask reads it back the same way.
    /// Sapien `0x817E50` puts the tag's `shadow generate` in render layer 10,
    /// the only one its casters are drawn by (`0x81581F`); `shadow apply` is
    /// 11, the receivers' (`0x81583E`).
    #[test]
    fn only_a_template_with_a_shadow_generate_pass_casts() {
        let of = |names: &[&str]| names.iter().fold(0u32, |layers, name| layers | 1 << render_layer_of(name).expect(name));
        assert_eq!((render_layer_of("shadow generate"), render_layer_of("shadow apply")), (Some(10), Some(11)));
        assert!(layers_generate(of(&["texaccum", "shadow generate", "shadow apply"])));
        assert!(!layers_generate(of(&["texaccum", "lightmap (indirect)", "shadow apply"])), "receiving is not casting");
        assert!(!layers_generate(of(&["transparent"])));
    }

    /// Sapien keeps the bits of the level a part is drawn at (0x82CBE7, the
    /// level picked by its size, 0xA7D620): a shader whose near level has a
    /// `shadow generate` pass and whose far one has none casts near and not
    /// far, where the union of its levels would cast at both.
    #[test]
    fn a_part_casts_by_the_level_it_is_drawn_at() {
        use crate::render_methods::dx9_material::{halo2_level_at, halo2_levels_differ_in};
        use blam_sim::render_methods::render_method_definitions_halo2::Halo2ShaderLevel;

        let of = |names: &[&str]| names.iter().fold(0u32, |layers, name| layers | 1 << render_layer_of(name).expect(name));
        let level = |max_pixels, available_layers| Halo2ShaderLevel { max_pixels, layers: std::array::from_fn(|_| Box::default()), available_layers };
        let levels = [level(f32::INFINITY, of(&["texaccum", "shadow generate"])), level(48.0, of(&["texaccum"]))];
        let casts = |pixels| halo2_level_at(&levels, pixels).is_some_and(|level| layers_generate(level.available_layers));
        assert_eq!([500.0, 48.0, 47.9, 0.0].map(casts), [true, true, false, false]);
        assert!(layers_generate(levels[0].available_layers | levels[1].available_layers), "the union would cast at every size");

        let generate = 1 << render_layer_of("shadow generate").unwrap();
        assert!(halo2_levels_differ_in(&levels, generate), "the level drawn decides");
        assert!(!halo2_levels_differ_in(&levels[..1], generate), "control: one level, no choice");
        assert!(halo2_level_at(&levels, -1.0).is_none(), "below the last level nothing is drawn");
    }

    #[test]
    fn self_shadow_and_gel_stages_validate() {
        for posed in [false, true] {
            for studio in [false, true] {
                assert_valid(&vertex_source(posed, studio));
            }
        }
        let studio = vertex_source(false, true);
        assert!(studio.contains("(mapped.w - mapped.z) * 0.5"), "{studio}");
        assert!(!vertex_source(false, false).contains("u_shadow_matrix"), "only the preview's map projects by the shadow matrix");
        let clip = |z: f32, w: f32| (w - z) * 0.5 / w;
        assert_eq!((clip(-1.0, 1.0), clip(1.0, 1.0)), (1.0, 0.0));

        let mask = format!("{STUDIO_BLOCK}{STUDIO_MASK_WGSL}").replace("SHADOW_BIAS", &SHADOW_BIAS.to_string());
        assert!(mask.contains("let depth = (1.0 - q.z) * 0.5;"), "{mask}");
        assert_valid(&mask);
        assert_valid(PROJECTED_WGSL);
        for lamp in [UNLIT_GEL_WGSL, LAMP_WGSL] {
            assert_valid(&format!("{GEL_WGSL}{lamp}"));
        }
    }

    /// The projected shadow and the gel mask are drawn over the surface at
    /// equal depth, from a vertex stage that is not the surface's own. Where
    /// the two places differ in a bit, tiles and slivers of the surface are
    /// left out: turf's barricades and the lamp of its alley, from the
    /// cameras they were seen at. The reference is the same frame with those
    /// passes let through a little behind the surface.
    #[test]
    fn projected_receivers_meet_the_surface_at_equal_depth() {
        use crate::harness::gates::compare;
        use crate::harness::world_shot::WorldShot;
        use crate::rasterizer::rasterizer_states::DepthBiasKey;
        use blam_sim::camera::flying_camera::FlyingCamera;
        use blam_sim::game::game_rules::GameRules;
        use blam_sim::structures::cluster_partitions::engine_point;

        const SIZE: [u32; 2] = [1230, 784];
        let Some(mut shot) = WorldShot::level(GameId::Halo2, r"scenarios\multi\turf\turf", None) else { return };
        let rules = GameRules::of(Some(GameId::Halo2)).camera;
        let views = [
            ("barricade", [-3.90f32, 9.37, 2.62], [-4.4f32, 8.1, 2.0]),
            ("tripod", [-3.02, 10.29, 3.81], [-7.3, 8.8, 1.9]),
            ("alley", [-11.42, -0.02, 2.72], [-13.9, -3.0, 2.4]),
        ];
        let (mut shadows, mut masks) = (0, 0);
        let mut worst = Vec::new();
        for (name, from, to) in views {
            let [x, y, z] = [to[0] - from[0], to[1] - from[1], to[2] - from[2]];
            for step in 0..4 {
                let yaw = y.atan2(x) + step as f32 * 0.03;
                let camera = FlyingCamera { position: engine_point(from), yaw, pitch: z.atan2(x.hypot(y)), ..FlyingCamera::default() };
                let input = shot.input(camera.view(rules, SIZE));
                let drawn = shot.draw(&input);
                assert!(drawn.stats.pipelines_failed == 0 && drawn.stats.errors.is_empty(), "{name}: {:?}", drawn.stats.errors);
                let reference = shot.draw_changed(&input, |frame| {
                    for stage in &mut frame.stages.stages {
                        let StageKind::Draw(draw) = &mut stage.kind else { continue };
                        let blend = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Dst, dst_factor: wgpu::BlendFactor::Zero, operation: wgpu::BlendOperation::Add };
                        let near = PassState { depth_write: false, cull: CullKey::NONE, bias: DepthBiasKey::new(64, 0.0), ..PassState::opaque() };
                        if draw.entry == layer_entry(Dx9Layer::ShadowApply) {
                            shadows += 1;
                            let rgb = (wgpu::ColorWrites::RED | wgpu::ColorWrites::GREEN | wgpu::ColorWrites::BLUE).bits() as u8;
                            draw.state_override = Some(PassState {
                                write_mask: [rgb, 0, 0, 0], blend: [BlendKey::new(Some(wgpu::BlendState { color: blend, alpha: blend })); 4], ..near
                            });
                        } else if draw.entry == layer_entry(Dx9Layer::GelMask) || draw.entry == LAMP_MASK {
                            masks += 1;
                            draw.state_override = Some(PassState { write_mask: [wgpu::ColorWrites::ALPHA.bits() as u8, 0, 0, 0], ..near });
                        }
                    }
                });
                if let Some(folder) = std::env::var_os("BABOON_TEST_SHOT_DIR") {
                    for (kind, picture) in [("drawn", &drawn), ("reference", &reference)] {
                        let rows: Vec<u8> = picture.ldr.chunks_exact(picture.size[0] as usize * 4).rev()
                            .flat_map(|row| row.as_chunks::<4>().0.iter().flat_map(|&[r, g, b, _]| [r, g, b, 255])).collect();
                        let file = std::path::Path::new(&folder).join(format!("turf-{name}-{step}-{kind}.png"));
                        image::save_buffer(&file, &rows, SIZE[0], SIZE[1], image::ExtendedColorType::Rgba8).expect("the picture is written");
                    }
                }
                worst.push((name, step, compare(&drawn.ldr, &reference.ldr, 4.0 / 255.0).differing));
            }
        }
        assert!(shadows > 0 && masks > 0, "the views have {shadows} shadows and {masks} lamp masks");
        assert!(worst.iter().all(|(.., differing)| *differing < 200), "left out of the surface: {worst:?}");
    }
}
