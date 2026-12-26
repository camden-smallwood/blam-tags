//! Halo 2's shadow and gel passes over existing material entries.
//!
//! The game draws them with two passes of the kit, by one implementation
//! each time (Sapien `0x814B70` for the casters, `0x814860` for the receivers):
//!
//! | Pass | Implementation | Drawn for |
//! |---|---|---|
//! | `shadow_generate` | 0 | an object's lightmap shadow |
//! | | 1, 2 | a light's casters: models, the level |
//! | `shadow_apply_combined` | 0, 1 | a light that casts, far from the eye and near it (`0x813FA0`) |
//! | | 2 | a light that casts nothing |
//! | | 4 | an object's lightmap shadow |
//!
//! Implementation 1 of the second is 0 with a map that is lit outside its edge.
//! What a light's flags keep from casting still receives its shadow: they take a
//! part out of the casters' layer alone (`0x81F630`). The one part that receives
//! none is of a first person object (`0x670E70`), which no preview has.
//!
//! [`KitShadow`] is one of them: the kit's pixel shader behind the kit's vertex
//! shader. The self shadow of an object page's own light is no pass of the game
//! and stays ours (`studio_map`, `studio_mask`).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::Range;
use std::sync::{Arc, LazyLock, Mutex, PoisonError};

use blam_shade::engine_constants::{ConstantFamily, DRAW_WGSL, PassScope};
use blam_shade::interface::TextureKind;
use blam_shade::link_dx9::link_dx9;
use blam_shade::shader_library::{ContentHash, Halo2Vertex, ShaderFile, ShaderSources, SourceError, SourceText, TranslatedPass};
use blam_shade::stage::{ShaderStage, StageSource};
use blam_shade::translate::translate_halo2::translate_halo2;
use blam_shade::uniform_writer::UniformValue;
use blam_sim::render::render_layers_dx9::Dx9Layer;
use blam_sim::render::render_lightmap_shadows_halo2::Halo2ShadowRegisters;
use blam_sim::render::render_lights_dx9::SHADOW_BIAS;
use blam_sim::render::render_primitive_halo2::render_layer_of;
use blam_sim::render::render_view::View;
use blam_sim::render_methods::render_method_forms::{BitmapUse, ExternTexture};
use blam_sim::render_methods::shader_files::TagShaderFiles;
use blam_tags::{TagKey, game::GameId};

use crate::cache::texture_table::TextureTable;
use crate::main::preview_load::LoadCx;
use crate::rasterizer::rasterizer_dynamic_buffer::BindingWriter;
use crate::rasterizer::rasterizer_sampler_state_cache::{Filter, SamplerState};
use crate::rasterizer::rasterizer_states::{BlendKey, CompareKey, CullKey, DepthBiasKey, PassState, VertexLayoutId};
use crate::rasterizer::rasterizer_vertex_definitions::location;
use crate::rasterizer::rasterizer_wgsl::TO_CLIP_WGSL;
use crate::render::render_frame_ids::TargetId;
use crate::render::render_instance::DrawableTags;
use crate::render::render_mesh::{MeshDesc, PartKind, SortPlane};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_shadow_pass::{SHADOW_GENERATE, is_posed};
use crate::render::render_stages::{DrawOverrides, OverrideValue, StageDesc, StageKind, TargetRef};
use crate::render::render_world::WorldRef;
use crate::render_methods::dressed::Dressed;
use crate::render_methods::dx9_material::{Dx9Material, layer_entry};
use crate::render_methods::material_build::{MaterialBuild, fault_text, request_ahead};
use crate::render_methods::render_method_submit::{
    DrawContext, EntryFacts, EntryName, MaterialEntry, MaterialPasses, MaterialSort, MaterialTexture, PassRef, VertexKind, next_revision,
};
use crate::render_methods::shader_pass::{DrawSlots, ShaderPass};

pub(super) const LAMP_MAP: TargetRef = TargetRef::Frame(TargetId::LightShadowMap);
pub(super) const LAMP_CASTER: EntryName = EntryName("h2 lamp caster");
pub(super) const LAMP_MASK: EntryName = EntryName("h2 lamp mask");
pub(super) const LAMP_MASK_NEAR: EntryName = EntryName("h2 lamp mask near");
const PROJECTED_MAP: TargetRef = TargetRef::Frame(TargetId::ShadowMapBlur);

/// Only the extra entries are changed. In particular the source material keeps
/// its transparent sorting, texture animations and ordinary light passes.
pub(crate) struct ShadowEntries {
    revision: u64,
    pub(crate) inner: Arc<dyn MaterialPasses>,
    programs: Programs,
    projected: bool,
    generates: bool,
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
        Some(Self { revision: next_revision(), inner, programs, projected, generates, fallback_caster: generates && !native_caster })
    }

    /// Reuses the layout's programs while taking the edited shader's own
    /// passes and current receiver flags.
    pub(crate) fn around(&self, inner: Arc<dyn MaterialPasses>) -> Option<(Arc<dyn MaterialPasses>, bool)> {
        let next = Self::new(inner, self.programs.clone())?;
        let changed_entries = next.projected != self.projected || next.generates != self.generates || next.fallback_caster != self.fallback_caster;
        Some((Arc::new(next), changed_entries))
    }

    pub(crate) fn uses_bitmap(&self, tag: &TagKey) -> bool {
        self.projected && self.programs.near_tag.as_ref() == Some(tag)
    }

    fn extra(&self, entry: EntryName) -> Option<&ShaderPass> {
        let programs = &self.programs;
        let program = if entry == LAMP_CASTER && self.generates {
            &programs.caster
        } else if entry == layer_entry(Dx9Layer::GelMask) {
            &programs.gel
        } else if entry == LAMP_MASK {
            &programs.shadowed_gel
        } else if entry == LAMP_MASK_NEAR {
            &programs.shadowed_gel_near
        } else if entry == layer_entry(Dx9Layer::ShadowCaster) {
            &programs.studio_map
        } else if entry == layer_entry(Dx9Layer::ShadowMask) {
            &programs.studio_mask
        } else if entry == layer_entry(Dx9Layer::ShadowApply) && self.projected {
            &programs.projected
        } else if entry == SHADOW_GENERATE && self.fallback_caster {
            &programs.projected_caster
        } else {
            return None;
        };
        program.as_deref()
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
        [&passes.gel, &passes.shadowed_gel, &passes.shadowed_gel_near, &passes.studio_map, &passes.studio_mask].into_iter()
            .chain(self.generates.then_some(&passes.caster))
            .chain(self.projected.then_some(&passes.projected))
            .chain(self.fallback_caster.then_some(&passes.projected_caster))
            .filter_map(|pass| pass.as_deref())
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

/// `None`: the kit does not have the pass, which was said when it was asked for.
#[derive(Clone)]
struct Programs {
    caster: Option<Arc<ShaderPass>>,
    gel: Option<Arc<ShaderPass>>,
    shadowed_gel: Option<Arc<ShaderPass>>,
    shadowed_gel_near: Option<Arc<ShaderPass>>,
    projected: Option<Arc<ShaderPass>>,
    projected_caster: Option<Arc<ShaderPass>>,
    studio_map: Option<Arc<ShaderPass>>,
    studio_mask: Option<Arc<ShaderPass>>,
    near_tag: Option<TagKey>,
}

/// What a set of programs is made for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Receiver {
    layout: VertexLayoutId,
    /// Which of a vertex shader's codes places its vertices.
    vertices: VertexKind,
    /// Whether it is the level's own, not an object.
    of_level: bool,
    /// Of its caster into a light's map.
    bias: DepthBiasKey,
}

impl Receiver {
    /// The surface is drawn with depth `Equal` after its own stage wrote it, so
    /// the vertices take the code that stage does: the level's instances the
    /// `rigid` one (`render_structure_halo2`), objects the `skinned` one.
    fn of(material: &Dx9Material, layout: VertexLayoutId, tags: DrawableTags) -> Self {
        let mut vertices = if tags.intersects(DrawableTags::INSTANCE) { VertexKind::Rigid } else { VertexKind::World };
        let mut own = DepthBiasKey::NONE;
        material.passes(&mut |entry, kind, pass| {
            if kind != VertexKind::World {
                vertices = kind;
            }
            if entry == layer_entry(Dx9Layer::ShadowCaster) {
                own = pass.state.bias;
            }
        });
        Self { layout, vertices, of_level: !tags.intersects(DrawableTags::OBJECT), bias: lamp_bias(own) }
    }
}

/// Installs the programs once per [`Receiver`] over the merged scene. The
/// source instances keep their own slots and receiver part lists.
pub(super) fn install(cx: &LoadCx<'_>, sink: &mut SceneSink) {
    let Ok(build) = cx.materials() else { return };
    let scene = &mut sink.scene;
    let receivers = DrawableTags::STRUCTURE.union(DrawableTags::INSTANCE).union(DrawableTags::OBJECT);
    let meshes = scene.instances.iter().filter(|row| row.tags.intersects(receivers))
        .filter_map(|row| Some((&scene.meshes.get(row.mesh.0 as usize)?.desc, row.tags)));
    install_entries(build, meshes, sink.base.material, &mut scene.materials);
}

/// Edits and preview completion build only the geometry they did not have.
/// Install before publishing the edit; its meshes already name final ids. An
/// edit makes objects, none of the level's own surfaces.
pub(crate) fn install_edit(cx: &MaterialBuild<'_>, added: &mut SceneSink) {
    if cx.game == GameId::Halo2 {
        let scene = &mut added.scene;
        install_entries(cx, scene.meshes.iter().map(|entry| (&entry.desc, DrawableTags::OBJECT)), added.base.material, &mut scene.materials);
    }
}

/// `meshes`: each with what an instance of it is.
fn install_entries<'a>(
    cx: &MaterialBuild<'_>, meshes: impl Iterator<Item = (&'a MeshDesc, DrawableTags)>, base: u32, entries: &mut [MaterialEntry],
) {
    let mut materials = BTreeMap::new();
    for (mesh, tags) in meshes {
        let normal = location("NORMAL0");
        let mut layouts = std::iter::once(&mesh.layout).chain(mesh.streams.iter().map(|stream| &stream.layout));
        if !layouts.any(|layout| layout.attributes.iter().any(|attribute| attribute.location == normal)) {
            continue;
        }
        let layout = mesh.layout_id();
        for part in mesh.parts.iter().filter(|part| part.kind == PartKind::Opaque) {
            if let Some(slot) = part.material.0.checked_sub(base) {
                materials.entry(slot as usize).or_insert((layout, tags));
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
    let mut left_out = BTreeSet::new();
    for (id, (layout, tags)) in materials {
        let Some(material) = entries.get_mut(id) else { continue };
        let Some(key) = dx9(material.passes.as_ref()).map(|surface| Receiver::of(surface, layout, tags)) else { continue };
        let passes = programs.entry(key).or_insert_with(|| Programs::make(cx, key, &near, near_tag.clone(), &mut left_out));
        if let Some(entries) = ShadowEntries::new(material.passes.clone(), passes.clone()) {
            request_ahead(cx.sink, &entries);
            material.passes = Arc::new(entries);
        }
    }
    for why in left_out {
        cx.tags.note(why);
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
/// `u_bones` of a surface's stage: three rows for each of 64 nodes.
const SURFACE_POSE_ROWS: usize = 192;

/// The nodes as the surface's own stage gets them (`Dx9Source::Nodes`): none
/// without a pose, and nothing for a node the pose does not have. The stages
/// draw a mesh by its placement alone if the first node has nothing.
fn pose_rows(draw: &DrawContext<'_>) -> [[f32; 4]; POSE_ROWS] {
    let mut rows = [[0.0; 4]; POSE_ROWS];
    let Some(pose) = draw.world.object_of(draw.instance).and_then(|object| object.pose.as_deref()) else { return rows };
    let nodes = &draw.world.mesh(draw.mesh).desc.nodes;
    if nodes.is_empty() {
        for (target, from) in rows.iter_mut().zip(pose) {
            *target = *from;
        }
    }
    for (node, target) in nodes.iter().zip(rows.as_chunks_mut::<3>().0) {
        let start = usize::from(*node) * 3;
        if let Some(from) = pose.get(start..start + 3) {
            target.copy_from_slice(from);
        }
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
    /// `left_out` takes a line for each pass that could not be made.
    fn make(
        cx: &MaterialBuild<'_>, receiver: Receiver, near: &MaterialTexture, near_tag: Option<TagKey>,
        left_out: &mut BTreeSet<String>,
    ) -> Self {
        let mut keep = |what: &str, pass: Result<Arc<ShaderPass>, String>| {
            pass.map_err(|why| left_out.insert(format!("Halo 2's {what} is left out: {why}"))).ok()
        };
        let mut kit = |shadow: KitShadow| {
            let pass = shadow.pass(cx, receiver).map(|pass| if shadow == KitShadow::ObjectApply { pass.texture("s1", near.clone()) } else { pass });
            keep(shadow.what(), pass.and_then(ShaderPass::build))
        };
        let caster = kit(if receiver.of_level { KitShadow::LampLevel } else { KitShadow::LampModel });
        let (gel, shadowed_gel, shadowed_gel_near) = (kit(KitShadow::GelMask), kit(KitShadow::LampMask), kit(KitShadow::LampMaskNear));
        let (projected, projected_caster) = (kit(KitShadow::ObjectApply), kit(KitShadow::ObjectMap));
        let (studio_map, studio_mask) = studio_passes(receiver);
        Self {
            caster,
            gel,
            shadowed_gel,
            shadowed_gel_near,
            projected,
            projected_caster,
            studio_map: keep("self shadow map of an object page", studio_map.build()),
            studio_mask: keep("self shadow of an object page", studio_mask.build()),
            near_tag,
        }
    }
}

/// The solid caster of an object's lightmap shadow, for meshes like `desc`.
pub(super) fn solid_caster(cx: &MaterialBuild<'_>, desc: &MeshDesc) -> Result<Arc<ShaderPass>, String> {
    let vertices = if is_posed(desc) { VertexKind::Skinned } else { VertexKind::World };
    KitShadow::ObjectMap.pass(cx, Receiver { layout: desc.layout_id(), vertices, of_level: false, bias: DepthBiasKey::NONE })?.build()
}

/// `stage` with the vertex registers its kit passes read.
pub(super) fn with_registers(mut stage: StageDesc, registers: Halo2ShadowRegisters) -> StageDesc {
    if let StageKind::Draw(draw) = &mut stage.kind {
        let values = vec![(None, VERTEX_REGISTERS, OverrideValue::Rows(registers.into()))];
        draw.overrides = Some(Arc::new(DrawOverrides { values, ..DrawOverrides::default() }));
    }
    stage
}

// ---------------------------------------------------------------- the kit's passes

/// A pass of the kit, by what it draws.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum KitShadow {
    /// `shadow_generate` 1: the depth of a model that a light shines on.
    LampModel,
    /// `shadow_generate` 2: of the level.
    LampLevel,
    /// `shadow_generate` 0: an object's silhouette.
    ObjectMap,
    /// `shadow_apply_combined` 0: gel times shadow, into the picture's alpha.
    LampMask,
    /// `shadow_apply_combined` 1: the same for a light near the eye, lit
    /// outside the map.
    LampMaskNear,
    /// `shadow_apply_combined` 2: the gel alone.
    GelMask,
    /// `shadow_apply_combined` 4: an object's shadow on what is behind it.
    ObjectApply,
}

/// The vertex registers from c31 on, as the kit's stages have them here
/// (`blam_shade`'s `vertex_registers.rs`).
pub(super) const VERTEX_REGISTERS: &str = "shadow_c";
/// `$shadow_fade` of `shadow_apply_combined` 0 and 1, `$lightmap_shadow_darkening` of 4.
pub(super) const C2: &str = "c2";
/// `$lightmap_shadow_fade`.
pub(super) const C1: &str = "c1";

impl KitShadow {
    #[cfg(test)]
    const ALL: [Self; 7] =
        [Self::LampModel, Self::LampLevel, Self::ObjectMap, Self::LampMask, Self::LampMaskNear, Self::GelMask, Self::ObjectApply];

    fn what(self) -> &'static str {
        match self {
            Self::LampModel | Self::LampLevel => "shadow map of a light",
            Self::ObjectMap => "shadow map of an object",
            Self::LampMask | Self::LampMaskNear => "shadow of a light",
            Self::GelMask => "gel of a light",
            Self::ObjectApply => "shadow of an object",
        }
    }

    /// The implementation's `vertex shader`.
    fn vertex(self) -> &'static str {
        match self {
            Self::LampModel | Self::LampLevel => "shadow_buffer_generation",
            Self::ObjectMap => "shadow_buffer_generation_lightmap",
            Self::LampMask | Self::LampMaskNear => "shadow_buffer_application_3tap",
            Self::GelMask => "shadow_buffer_application_1tap",
            Self::ObjectApply => "shadow_buffer_application_lightmap",
        }
    }

    fn pixel(self) -> &'static str {
        match self {
            Self::LampModel => "shadow_generate_1",
            Self::LampLevel => "shadow_generate_2",
            Self::ObjectMap => "shadow_generate_0",
            Self::LampMask => "shadow_apply_combined_0",
            Self::LampMaskNear => "shadow_apply_combined_1",
            Self::GelMask => "shadow_apply_combined_2",
            Self::ObjectApply => "shadow_apply_combined_4",
        }
    }

    /// Whether it is drawn over the surface at equal depth.
    #[cfg(test)]
    fn receives(self) -> bool {
        matches!(self, Self::LampMask | Self::LampMaskNear | Self::GelMask | Self::ObjectApply)
    }

    fn entry(self) -> EntryName {
        match self {
            Self::LampModel | Self::LampLevel => LAMP_CASTER,
            Self::ObjectMap => SHADOW_GENERATE,
            Self::LampMask => LAMP_MASK,
            Self::LampMaskNear => LAMP_MASK_NEAR,
            Self::GelMask => layer_entry(Dx9Layer::GelMask),
            Self::ObjectApply => layer_entry(Dx9Layer::ShadowApply),
        }
    }

    /// What a draw gives: the placement first, then what comes from the stage's
    /// overrides, the light's gel, and last the nodes of a mesh that has any.
    fn names(self, vertices: VertexKind) -> &'static [&'static str] {
        const CASTER: &[&str] = &["u_object", VERTEX_REGISTERS, "u_bones"];
        const LAMP: &[&str] = &["u_object", VERTEX_REGISTERS, C2, "s1", "u_bones"];
        const GEL: &[&str] = &["u_object", VERTEX_REGISTERS, "s1", "u_bones"];
        const OBJECT: &[&str] = &["u_object", VERTEX_REGISTERS, C1, C2, "u_bones"];
        let all = match self {
            Self::LampModel | Self::LampLevel | Self::ObjectMap => CASTER,
            Self::LampMask | Self::LampMaskNear => LAMP,
            Self::GelMask => GEL,
            Self::ObjectApply => OBJECT,
        };
        if vertices == VertexKind::World { &all[..all.len() - 1] } else { all }
    }

    /// The implementation's state. The lamp's map holds depth the game's way
    /// round, 0 near and 1 far, and its shader compares it so; the rows of the
    /// map stand as the game's do, where ours are turned over elsewhere, so
    /// `CW` (1) and `CCW` (2) cull the faces they name in D3D. `bias` is of the
    /// casters into it: an object's map has no depth buffer that it could move.
    fn state(self, bias: DepthBiasKey) -> PassState {
        let all = [wgpu::ColorWrites::ALL.bits() as u8; 4];
        let map = |cull| PassState {
            depth_write: true, depth_compare: CompareKey::new(wgpu::CompareFunction::LessEqual), cull, bias, write_mask: all, ..PassState::default()
        };
        match self {
            Self::LampModel => map(CullKey::FRONT),
            Self::LampLevel => map(CullKey::BACK),
            Self::ObjectMap => super::render_lightmap_shadows_halo2::generate_state(),
            Self::LampMask | Self::LampMaskNear | Self::GelMask => PassState { write_mask: [wgpu::ColorWrites::ALPHA.bits() as u8, 0, 0, 0], ..receiver_state() },
            Self::ObjectApply => {
                let blend = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Dst, dst_factor: wgpu::BlendFactor::Zero, operation: wgpu::BlendOperation::Add };
                let blend = BlendKey::new(Some(wgpu::BlendState { color: blend, alpha: blend }));
                PassState { write_mask: [wgpu::ColorWrites::COLOR.bits() as u8, 0, 0, 0], blend: [blend; 4], ..receiver_state() }
            }
        }
    }

    /// The pass, but for the near fade of [`Self::ObjectApply`]. An error names
    /// the kit's file.
    fn pass(self, cx: &MaterialBuild<'_>, receiver: Receiver) -> Result<ShaderPass, String> {
        let Receiver { layout, vertices, bias, .. } = receiver;
        let linked = self.linked(&*TagShaderFiles::new(cx.tags), vertices)?;
        let pass = ShaderPass::linked(cx, self.pixel().to_owned(), linked).entry(self.entry()).layout(layout).state(self.state(bias));
        let pass = match self {
            Self::LampModel | Self::LampLevel | Self::ObjectMap => pass,
            Self::LampMask => pass.texture("s0", MaterialTexture::frame(LAMP_MAP, bordered([0.0, 0.0, 0.0, 1.0]))).texture("s1", no_gel()),
            Self::LampMaskNear => pass.texture("s0", MaterialTexture::frame(LAMP_MAP, bordered([1.0; 4]))).texture("s1", no_gel()),
            Self::GelMask => pass.texture("s1", no_gel()),
            Self::ObjectApply => pass.texture("s0", MaterialTexture::frame(PROJECTED_MAP, bordered([1.0; 4]))),
        };
        let names = self.names(vertices);
        let nodes = (vertices != VertexKind::World).then(|| names.len() - 1);
        let gel = names.iter().position(|name| *name == "s1");
        let given = 1..gel.or(nodes).unwrap_or(names.len());
        Ok(pass.draw_values(names, Arc::new(move |draw: &DrawContext<'_>, slots: &mut DrawSlots<'_>| {
            slots.set(0, UniformValue::Rows(&object_rows(&draw.world.instance(draw.instance).transform)));
            read_overrides(draw, slots, given.start, &names[given.clone()]);
            if let Some(slot) = gel
                && let Some(texture) = draw.overrides.and_then(|overrides| overrides.role(ExternTexture::AnalyticGobo, draw.instance))
            {
                slots.texture(slot, texture.clone());
            }
            if let Some(slot) = nodes {
                slots.set(slot, UniformValue::Rows(&pose_rows(draw)[..SURFACE_POSE_ROWS]));
            }
        })))
    }

    /// The kit's two shaders as one pass. Each pair of texts is linked once.
    fn linked(self, sources: &dyn ShaderSources, vertices: VertexKind) -> Result<Arc<TranslatedPass>, String> {
        type Key = (KitShadow, VertexKind, ContentHash, ContentHash);
        static LINKED: LazyLock<Mutex<HashMap<Key, Arc<TranslatedPass>>>> = LazyLock::new(Mutex::default);

        let vertex_name = format!(r"rasterizer\vertex_shaders_dx9\{}", self.vertex());
        let field = match vertices {
            VertexKind::World => "geometry classifications dx11[0]/code",
            VertexKind::Rigid => "geometry classifications dx11[1]/code",
            VertexKind::Skinned | VertexKind::SkinnedBlendshaped => "geometry classifications dx11[6]/code",
        };
        // It places a vertex by the lines and the values that every stage of
        // the surface does, so a receiver meets the depth the surface wrote.
        let stage = Halo2Vertex::Translated(ShaderFile::Tag { group: *b"vrtx", name: vertex_name.clone(), field });
        let vertex_file = stage.source_file().ok_or_else(|| format!("{vertex_name} draws no surface"))?;
        let pixel_name = format!(r"tags\rasterizer\pixel_shaders_dx9\shaders_shader_passes_shadow_{}.psh", self.pixel());
        let vertex = source(sources, &vertex_file, &vertex_name)?;
        let pixel = source(sources, &ShaderFile::Kit(pixel_name.clone()), &pixel_name)?;
        let key = (self, vertices, vertex.hash, pixel.hash);
        let kept = || LINKED.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(known) = kept().get(&key) {
            return Ok(known.clone());
        }

        let vertex = stage.text(sources).map_err(|fault| fault_text(&fault))?;
        let pixel = translate_halo2(&pixel.text, &[], None).map_err(|fault| format!("{pixel_name}: {}", fault_text(&fault)))?;
        let linked = link_dx9(&vertex, &pixel, &stage.link_rules()).map_err(|why| format!("{pixel_name}: {why}"))?;
        let stage = |source, fragment| ShaderStage::new("halo 2 shadow", StageSource::Glsl { source, fragment }, "main");
        let made = Arc::new(TranslatedPass {
            vertex: stage(linked.vertex, false),
            fragment: linked.pixel.map(|text| stage(text, true)),
            interface: Arc::new(linked.interface),
            family: ConstantFamily::Dx9,
            scope: PassScope::Surface,
            unknown: Box::default(),
            registers: pixel.registers,
            samplers: pixel.samplers,
        });
        Ok(kept().entry(key).or_insert(made).clone())
    }
}

fn source(sources: &dyn ShaderSources, file: &ShaderFile, name: &str) -> Result<Arc<SourceText>, String> {
    sources.file(file).map_err(|error| match error {
        SourceError::Missing => format!("{name} is missing"),
        SourceError::Unreadable(why) => format!("{name}: {why}"),
    })
}

/// Over the surface at equal depth, both faces, nothing written to depth.
fn receiver_state() -> PassState {
    PassState { depth_write: false, depth_compare: CompareKey::new(wgpu::CompareFunction::Equal), cull: CullKey::NONE, ..PassState::opaque() }
}

/// Externs 13 and 8 at `0xD8E5E0`, bilinear. The border is what the
/// implementation's texture state has (Sapien `0x83C3C0`): black for 0, white
/// for 1 and 4. 4's has no alpha, which its shader does not read.
fn bordered(border: [f32; 4]) -> SamplerState {
    SamplerState { address: [wgpu::AddressMode::ClampToBorder; 3], filter: Filter::Bilinear, anisotropy: 1, border: Some(border), lod: [None; 2] }
}

/// What the casters' layer adds to every depth in a light's map, in steps of a
/// 24-bit depth and by slope (Sapien `0xAA71C0`: `0xF8DD40`, `0xF8DD44`).
const LAMP_BIAS: (i32, f32) = (550, 2.0);

/// [`LAMP_BIAS`] with the shader's own added bias (Sapien `0xA7D860`).
/// `own` is as a view's pass has it, whose depth is the other way round.
fn lamp_bias(own: DepthBiasKey) -> DepthBiasKey {
    let own = own.state();
    DepthBiasKey::new(LAMP_BIAS.0 - own.constant, LAMP_BIAS.1 - own.slope_scale)
}

fn no_gel() -> MaterialTexture {
    TextureTable::constant(TextureKind::D2, [255; 4], SamplerState::LINEAR_CLAMP)
}

fn object_rows(transform: &[f32; 12]) -> [[f32; 4]; 3] {
    std::array::from_fn(|row| std::array::from_fn(|lane| transform[row + 3 * lane]))
}

// ------------------------------------------------- the self shadow of an object page

/// The map and the mask of the light of an object page.
fn studio_passes(Receiver { layout, vertices, .. }: Receiver) -> (ShaderPass, ShaderPass) {
    // Only an object page draws them, and an object's parts are all skinned.
    let posed = vertices == VertexKind::Skinned;
    let stage = |studio| ShaderStage::wgsl("halo 2 preview shadow", vertex_source(posed, studio), "vs_receiver");
    let map = ShaderPass::wgsl(stage(true), None, &[]).entry(layer_entry(Dx9Layer::ShadowCaster)).layout(layout).state(PassState::depth_only());
    let mask = format!("{STUDIO_BLOCK}{STUDIO_MASK_WGSL}").replace("SHADOW_BIAS", &SHADOW_BIAS.to_string());
    let mask = ShaderPass::wgsl(stage(false), Some(ShaderStage::wgsl("halo 2 preview shadow mask", mask, "fs_studio_mask")), &[TextureKind::D2])
        .entry(layer_entry(Dx9Layer::ShadowMask)).layout(layout)
        .state(PassState { write_mask: [0; 4], stencil: crate::render_methods::render_method_submit_halo2::stencil_mark(), ..receiver_state() })
        .texture("u_shadow_map", MaterialTexture::frame(TargetRef::Frame(TargetId::SelfShadowMap), SamplerState::point_clamp()));
    let names: &'static [&str] = if posed { &["u_shadow_matrix", "nodes"] } else { &["u_shadow_matrix"] };
    let bind = Arc::new(move |draw: &DrawContext<'_>, slots: &mut DrawSlots<'_>| {
        read_overrides(draw, slots, 0, &names[..1]);
        if posed { slots.set(1, UniformValue::Rows(&pose_rows(draw))); }
    });
    (map.draw_values(names, bind.clone()), mask.draw_values(names, bind))
}

/// The vertex stage of the page's map and mask. The mask tests `Equal` against
/// the depth the surface's own stage wrote, so its position is `@invariant` as
/// that one's is: without it Metal may work the two out differently in the last
/// bits, and tiles and slivers of the surface fail the test. The sums are written as the
/// kit's `geometry classifications dx11` write them (a weighted sum of the
/// nodes' rows, last to first, then `dp3` and the row's `w`), and the nodes'
/// rows as `node_row` of `blam_shade`'s `vertex_registers.rs`.
fn vertex_source(posed: bool, studio: bool) -> String {
    let arguments = if posed {
        format!("@location({}) weights: vec4<f32>, @location({}) indices: vec4<f32>,", location("BLENDWEIGHT0"), location("BLENDINDICES0"))
    } else { String::new() };
    let rows = if posed { "posed(row.transform, weights, indices)" } else { "row.transform" };
    let (matrix, clip) = if studio {
        (STUDIO_BLOCK, "vec4<f32>(mapped.xy, (mapped.w - mapped.z) * 0.5, mapped.w)")
    } else {
        ("", "mapped")
    };
    let project = if studio { "studio.u_shadow_matrix" } else { "view.view_projection" };
    let bone_code = if posed { r"
@group(3) @binding(1) var<uniform> nodes: array<vec4<f32>, 384>;
fn node_row(placed: vec4<f32>, first: u32) -> vec4<f32> {
    return placed.x * nodes[first] + placed.y * nodes[first + 1u] + placed.z * nodes[first + 2u] + vec4<f32>(0.0, 0.0, 0.0, placed.w);
}
fn posed(object: array<vec4<f32>, 3>, own: vec4<f32>, indices: vec4<f32>) -> array<vec4<f32>, 3> {
    let total = dot(own, vec4<f32>(1.0));
    if (total <= 0.0001 || dot(nodes[0], nodes[0]) + dot(nodes[1], nodes[1]) + dot(nodes[2], nodes[2]) <= 0.0) { return object; }
    let weights = own / total;
    let first = min(vec4<u32>(max(indices, vec4<f32>(0.0)) + vec4<f32>(0.5)), vec4<u32>(127u)) * 3u;
    let rest = -weights.y + (-weights.z + (-weights.w + 1.0));
    var placed = object;
    for (var lane = 0; lane < 3; lane++) {
        let row = placed[lane];
        var sum = weights.w * node_row(row, first.w);
        sum = (weights.z * node_row(row, first.z)) + sum;
        sum = (weights.y * node_row(row, first.y)) + sum;
        placed[lane] = (rest * node_row(row, first.x)) + sum;
    }
    return placed;
}
" } else { "" };
    format!(r"{DRAW_WGSL}{TO_CLIP_WGSL}{ALONG_WGSL}{bone_code}{matrix}
struct Receiver {{ @builtin(position) @invariant clip: vec4<f32>, @location(0) p: vec3<f32> }};
@vertex fn vs_receiver(@location({pos}) p: vec3<f32>, {arguments} @builtin(instance_index) at: u32) -> Receiver {{
    let row = instances[at];
    let rows = {rows};
    let position = vec3<f32>(along(p, rows[0]), along(p, rows[1]), along(p, rows[2]));
    let across = transpose({project});
    let mapped = vec4<f32>(along(position, across[0]), along(position, across[1]), along(position, across[2]), along(position, across[3]));
    return Receiver(to_clip({clip}), position);
}}
", pos = location("POSITION0"))
}

/// `dp3(p, row) + row.w`, as the kit's shaders spell it.
const ALONG_WGSL: &str = r"
fn along(p: vec3<f32>, row: vec4<f32>) -> f32 {
    return (p.x * row.x + p.y * row.y + p.z * row.z) + row.w;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::render_shadow_pass::tests::assert_valid;
    use blam_tags::game::GameId;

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

    /// The texts of the preview's self shadow (map and mask) only meet a
    /// compiler when an object is drawn. The map stores the near plane (`z` =
    /// −`w`) as reversed 1 and the far as 0, and the mask reads it back the
    /// same way.
    #[test]
    fn self_shadow_stages_validate() {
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
    }

    /// Sapien `0xAA71C0` and `0xA7D860`: 550 steps and a slope of 2, and a
    /// shader's own bias added the way the tag has it. `handscanner` has
    /// -0.00001 and -10, which a view's pass has negated.
    #[test]
    fn a_lamps_casters_are_moved_away_from_it() {
        assert_eq!(lamp_bias(DepthBiasKey::NONE), DepthBiasKey::new(550, 2.0));
        assert_eq!(lamp_bias(DepthBiasKey::new(167, 10.0)), DepthBiasKey::new(383, -8.0));
        for map in [KitShadow::LampModel, KitShadow::LampLevel] {
            assert_eq!(map.state(DepthBiasKey::new(550, 2.0)).bias, DepthBiasKey::new(550, 2.0));
        }
        assert_eq!(KitShadow::LampMask.state(DepthBiasKey::new(550, 2.0)).bias, DepthBiasKey::NONE, "the control: a receiver has none");
    }

    /// Every pass translates from the kit, stands in naga and has the members
    /// and textures its draws write. The control: a kit without the files says
    /// which one is missing.
    #[test]
    fn the_kits_shadow_passes_build() {
        use blam_shade::hlsl::emit::Stage;
        use blam_shade::hlsl::naga_check::naga_check;

        let Some(kit) = blam_sim::tag_files::test_kits::kit(GameId::Halo2) else { return };
        let sources = TagShaderFiles::new(&kit.tags());
        for shadow in KitShadow::ALL {
            for vertices in [VertexKind::World, VertexKind::Rigid, VertexKind::Skinned] {
                let pass = shadow.linked(&*sources, vertices).unwrap_or_else(|why| panic!("{shadow:?}, {vertices:?}: {why}"));
                let text = pass.vertex.source().text();
                naga_check(text, Stage::Vertex).unwrap_or_else(|why| panic!("{shadow:?}: {why}\n{text}"));
                assert_eq!(text.contains("baboon_view_row("), shadow.receives(), "{shadow:?}: {text}");
                let pixel = pass.fragment.as_ref().expect("a pixel stage").source().text();
                naga_check(pixel, Stage::Pixel).unwrap_or_else(|why| panic!("{shadow:?}: {why}\n{pixel}"));
                for name in shadow.names(vertices) {
                    let known = pass.interface.members().any(|(_, member)| member.name == *name)
                        || pass.interface.textures.iter().any(|texture| texture.name == *name);
                    assert!(known, "{shadow:?}, {vertices:?}: no {name}");
                }
                assert!(Arc::ptr_eq(&pass, &shadow.linked(&*sources, vertices).expect("linked")), "linked once");
            }
        }
        let none = blam_sim::tag_files::test_kits::documents(GameId::Halo2, Vec::new());
        let missing = KitShadow::LampMask.linked(&*TagShaderFiles::new(&none.tags()), VertexKind::World).expect_err("no files");
        assert!(missing.contains("shadow_buffer_application_3tap"), "{missing}");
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
                        } else if draw.entry == layer_entry(Dx9Layer::GelMask) || draw.entry == LAMP_MASK || draw.entry == LAMP_MASK_NEAR {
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
