//! ODST's instance and object fade: the `stipple` pre-pass and the stencil
//! modes around it (1-odst-level.md section 4.2, read in ODST's
//! `atlas_tag_test.exe`).
//!
//! Per faded instance part (`render_instance_mesh_part`, `0x1409403D0`):
//! a zero `alpha_byte` skips the part. Otherwise, if `alpha_byte != 255`
//! and the fade pass is on (from the start of the
//! view to the end of static lighting, `rasterizer_stipple_set_fade_pass_enabled`
//! `0x140999F10`), colour writes off, `stipple_threshold = (alpha >> 3) /
//! 255`, stencil mode 21, draw entry 18 `stipple`; then the real pass in
//! mode 22 with the part's flags as value. An unfaded part draws in mode
//! 23. So a faded pixel is kept where `dither_pattern2[x & 7, y & 7].r <=
//! threshold` (the dither is `rasterizer_globals` default bitmap 9, bound at
//! slot 19 by `rasterizer_stipple_initialize` `0x140999F70`).
//!
//! An object's context does the same with the object's alpha (ODST Sapien
//! `0x1408D2880`), every part through the pre-pass and then every part
//! through the draw. The pre-pass writes depth as the draw does (only the
//! colour writes and the stencil change, `0x1408E4B20`), so pairing part by
//! part keeps the same pixels. Its albedo decals find bit 0 consumed by that
//! draw and no `stipple` entry of their own (`0x1408D26C0`), so a faded
//! object shows none.
//!
//! Halo 3 MCC differs (Ares `rasterizer/rasterizer_stipple.cpp`): six
//! full-screen passes write an 8×8 dither into stencil bits 0–5 once per
//! frame, and each part tests `stencil_mode_object_rendering` with
//! `flags + (alpha >> 3)`. ODST's binary replaced that with the pre-pass.
//!
//! Each faded part's prepass and colour draw are adjacent in one render
//! pass. Otherwise overlapping parts can borrow or consume each other's
//! stencil bit.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::rasterizer::rasterizer_shader_definitions_odst::OdstShaders;
use blam_tags::render_method::RenderMethodDefinition;
use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use crate::rasterizer::rasterizer_shader_definitions::StageSource;
use blam_sim::render::render_view::View;
use crate::render::views::render_player_view::ALBEDO;
use crate::render::views::render_player_view::BlockValue;
use crate::render::views::render_player_view::BitmapSource;
use crate::render::views::render_player_view::Halo3LevelState;
use crate::render::views::render_player_view::LevelSource;
use crate::render::views::render_player_view::OBJECT_ALBEDO_DECALS_STAGE;
use crate::render::views::render_player_view::STATIC_LIGHTING;
use crate::render::views::render_player_view::constant_texture;
use crate::render::views::render_player_view::halo3_global;
use crate::render::views::render_player_view::node_rows;
use crate::render::views::render_player_view::write_block;
use crate::rasterizer::rasterizer_shader_definitions::Halo3Vertex;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::ShaderId;
use crate::rasterizer::rasterizer_states::StencilKey;
use crate::rasterizer::rasterizer_states::VertexLayoutId;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use crate::render_methods::render_method_submit::DrawContext;
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::render_methods::render_method_submit::SortLayer;
use crate::render::render_instance::DrawableTags;
use crate::render_methods::render_method_submit::EntryName;
use crate::render_methods::render_method_submit::MaterialPasses;
use crate::render_methods::render_method_submit::PassRef;
use crate::render_methods::render_method_submit::VertexKind;
use crate::render::render_visibility::VisibleSet;
use crate::render::render_mesh::PartKind;
use crate::render::render_scene::Scene;
use crate::render::render_stages::DrawOrder;
use crate::render::render_stages::FrameDesc;
use crate::render::render_stages::StageDesc;
use crate::render::render_stages::StageView;
use crate::render::render_stages::TargetSet;
use blam_shade::hlsl::emit::Stage;
use blam_shade::interface::{TextureKind as InterfaceTextureKind, UniformMember, ValueType, WgpuInterface};
use blam_tags::tag_file_backends::TagSource;

/// The pre-pass entry the ODST frame's stipple stages ask for.
pub const STIPPLE: EntryName = EntryName("odst_stipple");
/// A faded instance's albedo (mode 22), drawn after its pre-pass.
pub const ALBEDO_FADED: EntryName = EntryName("odst_albedo_faded");
/// A faded instance's static lighting (mode 22), after its second pre-pass.
pub const STATIC_LIGHTING_FADED: EntryName = EntryName("odst_static_lighting_faded");

/// The stencil modes the fade and VISR use, decoded from ODST's
/// `c_rasterizer::set_stencil_mode` (`0x14090E330`) and
/// `set_stencil_mode_with_value` (`0x14090E600`), 1-odst section 4.2.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OdstStencilMode {
    /// 21: always, replace, read 0x00, write 0x01 (reference 1).
    StipplePrePass,
    /// 22 `_stencil_mode_object_rendering_stipple`: not equal, replace,
    /// read 0x01, write 0xE1 (reference: the part's flags).
    ObjectStipple,
    /// 23 `_stencil_mode_object_rendering_no_stipple`: always, replace,
    /// read 0x00, write 0xE0.
    ObjectNoStipple,
    /// 17 `_stencil_mode_object_rendering`: always, replace, 0xFF / 0xFF
    /// (VISR's object classes).
    ObjectRendering,
    /// 10, decals: not equal, keep, read 0x20, write 0x00 (reference 0x20).
    Decals,
}

/// `mode` as a pipeline's stencil state. The table gives the compare, the
/// pass operation and the masks; fail and depth-fail keep [inferred: the
/// decode lists no other operation].
pub fn stencil_mode(mode: OdstStencilMode) -> StencilKey {
    use wgpu::{CompareFunction as C, StencilOperation as O};
    let (compare, pass, read, write) = match mode {
        OdstStencilMode::StipplePrePass => (C::Always, O::Replace, 0x00, 0x01),
        OdstStencilMode::ObjectStipple => (C::NotEqual, O::Replace, 0x01, 0xE1),
        OdstStencilMode::ObjectNoStipple => (C::Always, O::Replace, 0x00, 0xE0),
        OdstStencilMode::ObjectRendering => (C::Always, O::Replace, 0xFF, 0xFF),
        OdstStencilMode::Decals => (C::NotEqual, O::Keep, 0x20, 0x00),
    };
    let face = wgpu::StencilFaceState { compare, fail_op: O::Keep, depth_fail_op: O::Keep, pass_op: pass };
    StencilKey::new(&wgpu::StencilState { front: face, back: face, read_mask: read, write_mask: write })
}

/// The reference the stencil draw sets (mode 21 writes 1).
pub const STIPPLE_REFERENCE: u32 = 1;

/// `alpha_byte = alpha × 255` (`compute_instance_alpha`, Ares
/// `visibility_collection_structure.cpp:228`, `value_cast<unsigned char>`).
pub fn fade_byte(alpha: f32) -> u8 {
    (alpha.clamp(0.0, 1.0) * 255.0) as u8
}

/// Whether a visible part of fade byte `byte` takes the pre-pass.
pub fn is_faded(byte: u8) -> bool {
    byte != 0 && byte != 255
}

/// `stipple_threshold = (alpha >> 3) / 255`.
pub fn stipple_threshold(byte: u8) -> f32 {
    f32::from(byte >> 3) / 255.0
}

/// Supply the collected fade after relaying the material's albedo values.
pub(crate) fn write_collected_threshold(bytes: &mut [u8], interface: Option<&WgpuInterface>, fade: u8) {
    use blam_sim::render_methods::render_method_types::Gen3Value;
    use crate::render_methods::render_method_submit::{MemberValue, write_member};

    if let Some(member) = interface.and_then(|i| i.block.as_ref()).and_then(|b| b.members.iter().find(|m| m.name == "stipple_threshold")) {
        let value = MemberValue::Value(Gen3Value::Floats([stipple_threshold(fade), 0.0, 0.0, 0.0]));
        write_member(bytes, member, &value);
    }
}

/// `stipple_test`: the pixel survives where the dither texel is at most
/// the threshold (`clip(stipple_threshold - stipple)`).
#[cfg(test)]
pub fn stipple_keeps(dither: f32, threshold: f32) -> bool {
    threshold - dither >= 0.0
}

/// The dither bitmap: `rasterizer_globals` `default bitmaps[9]`
/// (`dither_pattern2` in the kit).
pub fn dither_bitmap_path(root: blam_tags::TagStruct<'_>) -> Option<String> {
    let block = root.field("default bitmaps")?.as_block()?;
    block.element(9)?.read_tag_ref_path("default bitmaps")
}

/// `source`'s dither, or why it has none: its faded parts then draw whole.
pub(crate) fn level_dither(source: &LevelSource) -> Result<MaterialTexture, String> {
    let globals = source.tags().read_tag("rasterizer_globals", "globals\\rasterizer_globals").map_err(|error| format!("rasterizer_globals: {error:?}"))?;
    let path = dither_bitmap_path(globals.root()).ok_or("no dither bitmap (default bitmaps[9]); faded instances and objects draw whole")?;
    Ok(dither_texture(&source.tag_source(), &path))
}

/// Whether a pass's texture `name` is the dither.
pub(crate) fn is_dither(name: &str) -> bool {
    name.trim_start_matches("GlobalTexture_") == "stipple_texture"
}

/// The dither as the pre-pass binds it (read with `Load`, so the sampler
/// is never used).
pub fn dither_texture(source: &TagSource, path: &str) -> MaterialTexture {
    BitmapSource { source: source.clone(), path: path.to_owned(), image: 0, kind: InterfaceTextureKind::D2 }.texture(SamplerState::point_clamp())
}

/// One vertex type's pre-pass, its stages as the shader cache keeps them.
#[derive(Clone)]
pub struct OdstStipplePass {
    pub pass: PassRef,
    pub stages: Vec<ShaderStage>,
}

/// The pre-pass of `definition` with `options` on each of `vertices`, laid
/// out as `layout` (the level vertices the material draws), its stages
/// registered under the cache's ids.
pub fn stipple_passes(
    shaders: &mut OdstShaders,
    definition: &RenderMethodDefinition,
    options: &[usize],
    vertices: &[VertexKind],
    layout: VertexLayoutId,
) -> Result<HashMap<VertexKind, OdstStipplePass>, String> {
    let mut out = HashMap::new();
    for &vertex in vertices {
        let made = shaders.stipple_pass(definition, options, Halo3Vertex::from(vertex))?;
        let mut stages = Vec::new();
        let mut register = |id: ShaderId| -> Result<ShaderId, String> {
            let stage = shaders.stage(id).ok_or("a stipple pass naming a stage not kept")?;
            let cached = ShaderStage {
                label: "odst stipple",
                source: StageSource::Glsl { source: stage.source.clone(), fragment: stage.stage == Stage::Pixel },
                entry: "main".to_owned(),
            };
            let id = cached.id();
            stages.push(cached);
            Ok(id)
        };
        let vertex_id = register(made.vertex)?;
        let fragment = made.fragment.map(&mut register).transpose()?;
        out.insert(vertex, OdstStipplePass { pass: PassRef { vertex: vertex_id, fragment, layout, ..made }, stages });
    }
    Ok(out)
}

/// `(columns, components a column)` of a std140 member.
fn shape(ty: ValueType) -> (usize, usize) {
    match ty {
        ValueType::Float | ValueType::Int | ValueType::UInt => (1, 1),
        ValueType::Vec2 | ValueType::IVec2 | ValueType::UVec2 => (1, 2),
        ValueType::Vec3 | ValueType::IVec3 | ValueType::UVec3 => (1, 3),
        ValueType::Vec4 | ValueType::IVec4 | ValueType::UVec4 => (1, 4),
        ValueType::Mat3 => (3, 3),
        ValueType::Mat4 => (4, 4),
        ValueType::Mat4x3 => (4, 3),
    }
}

/// The bytes a member spans in std140.
fn span(member: &UniformMember) -> usize {
    let (columns, components) = shape(member.ty);
    let element = (columns - 1) * 16 + components * 4;
    member.stride as usize * (member.count.max(1) as usize - 1) + element
}

/// Copy into `to` (laid out by `to_interface`) every member `from` (laid
/// out by `from_interface`) holds under the same name and shape: one
/// material's values carried from its albedo pass's block into another of
/// its passes.
pub fn relay_block(to: &mut [u8], to_interface: &WgpuInterface, from: &[u8], from_interface: &WgpuInterface) -> usize {
    let (Some(to_block), Some(from_block)) = (&to_interface.block, &from_interface.block) else { return 0 };
    let mut copied = 0;
    for member in &to_block.members {
        let Some(source) = from_block
            .members
            .iter()
            .find(|m| m.name == member.name && m.ty == member.ty && m.count == member.count && m.stride == member.stride)
        else {
            continue;
        };
        let n = span(member);
        let (at, src) = (member.offset as usize, source.offset as usize);
        if let (Some(slot), Some(bytes)) = (to.get_mut(at..at + n), from.get(src..src + n)) {
            slot.copy_from_slice(bytes);
            copied += 1;
        }
    }
    copied
}

/// An ODST structure material: the Halo 3 level material it wraps, with
/// the fade's stencil modes on its albedo and static lighting passes and
/// the `stipple` pre-pass beside them.
///
/// - [`STIPPLE`]: the pre-pass, its block the inner albedo block's values
///   by name (the executor supplies `stipple_threshold`), its textures
///   the inner albedo's by name plus the dither at `stipple_texture`.
/// - [`ALBEDO`] / [`STATIC_LIGHTING`]: the inner passes in mode 23.
/// - [`ALBEDO_FADED`] / [`STATIC_LIGHTING_FADED`]: the same passes in mode 22.
/// - everything else (transparents, the debug colourings): the inner's.
pub struct OdstEntries {
    pub inner: Arc<dyn MaterialPasses>,
    stipple: HashMap<VertexKind, OdstStipplePass>,
    dither: MaterialTexture,
    state: Arc<Halo3LevelState>,
}

impl OdstEntries {
    pub fn new(inner: Arc<dyn MaterialPasses>, stipple: HashMap<VertexKind, OdstStipplePass>, dither: MaterialTexture, state: Arc<Halo3LevelState>) -> Self {
        Self { inner, stipple, dither, state }
    }

    /// The inner entry a wrapped entry draws.
    fn base(entry: EntryName) -> EntryName {
        match entry {
            ALBEDO_FADED | STIPPLE => ALBEDO,
            STATIC_LIGHTING_FADED => STATIC_LIGHTING,
            other => other,
        }
    }

    /// The vertex type of one of the pre-passes.
    fn stipple_vertex(&self, pass: &PassRef) -> Option<VertexKind> {
        self.stipple.iter().find(|(_, p)| p.pass.vertex == pass.vertex && p.pass.fragment == pass.fragment).map(|(v, _)| *v)
    }

    fn with_stencil(pass: PassRef, mode: OdstStencilMode) -> PassRef {
        let mut state = pass.state;
        state.stencil = stencil_mode(mode);
        PassRef { state, ..pass }
    }
}

impl MaterialPasses for OdstEntries {
    fn animated_images(&self, visit: &mut dyn FnMut(MaterialTexture, blam_shade::interface::TextureKind)) {
        self.inner.animated_images(visit);
    }

    fn lod_biases(&self) -> Vec<(String, blam_sim::bitmaps::bitmap_images::LodBias)> {
        self.inner.lod_biases()
    }


    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        match entry {
            // Only a part the albedo pass draws (opaque) takes the pre-pass.
            STIPPLE => self.inner.pass(ALBEDO, vertex).and(self.stipple.get(&vertex).map(|p| p.pass.clone())),
            ALBEDO | STATIC_LIGHTING => self.inner.pass(entry, vertex).map(|p| Self::with_stencil(p, OdstStencilMode::ObjectNoStipple)),
            ALBEDO_FADED | STATIC_LIGHTING_FADED => {
                self.inner.pass(Self::base(entry), vertex).map(|p| Self::with_stencil(p, OdstStencilMode::ObjectStipple))
            }
            other => self.inner.pass(other, vertex),
        }
    }

    fn textures(&self, entry: EntryName) -> Vec<MaterialTexture> {
        self.inner.textures(Self::base(entry))
    }

    fn uniforms(&self, entry: EntryName) -> Vec<u8> {
        if entry == STIPPLE { Vec::new() } else { self.inner.uniforms(Self::base(entry)) }
    }

    fn merges_instances(&self, entry: EntryName) -> bool {
        // The pre-pass's threshold is the instance's own.
        entry != STIPPLE && self.inner.merges_instances(Self::base(entry))
    }

    fn draw_block(&self, entry: EntryName, draw: &DrawContext<'_>) -> Option<Vec<u8>> {
        if entry != STIPPLE {
            return self.inner.draw_block(Self::base(entry), draw);
        }
        let interface = draw.pass.interface.as_deref()?;
        let globals = self.state.view();
        let mut bytes = write_block(interface, |name| match name {
            "Nodes" => Some(BlockValue::Floats(node_rows(&draw.scene.placed(draw.instance).unwrap_or(IDENTITY_TRANSFORM)).to_vec())),
            _ => halo3_global(name, draw.view, &globals),
        });
        // The method's own values (the alpha test's map transform and
        // threshold), as its albedo pass holds them for this draw.
        if let Some(inner_pass) = self.stipple_vertex(draw.pass).and_then(|v| self.inner.pass(ALBEDO, v))
            && let Some(inner_interface) = inner_pass.interface.clone()
            && let Some(inner_block) = self.inner.draw_block(ALBEDO, &DrawContext { pass: &inner_pass, ..*draw })
        {
            relay_block(&mut bytes, interface, &inner_block, &inner_interface);
        }
        Some(bytes)
    }

    fn draw_textures(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<MaterialTexture> {
        if entry != STIPPLE {
            return self.inner.draw_textures(Self::base(entry), draw);
        }
        let Some(interface) = draw.pass.interface.as_deref() else { return Vec::new() };
        let inner_pass = self.stipple_vertex(draw.pass).and_then(|v| self.inner.pass(ALBEDO, v));
        let inner_textures = inner_pass.as_ref().map(|p| self.inner.draw_textures(ALBEDO, &DrawContext { pass: p, ..*draw })).unwrap_or_default();
        let inner_names: Vec<&str> =
            inner_pass.as_ref().and_then(|p| p.interface.as_deref()).map(|i| i.textures.iter().map(|t| t.name.as_str()).collect()).unwrap_or_default();
        interface
            .textures
            .iter()
            .map(|texture| {
                if is_dither(&texture.name) {
                    return self.dither.clone();
                }
                inner_names
                    .iter()
                    .position(|name| *name == texture.name)
                    .and_then(|i| inner_textures.get(i).cloned())
                    .unwrap_or_else(|| constant_texture(texture.kind, [255; 4]))
            })
            .collect()
    }

    fn draw_uniforms(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<u8> {
        if entry == STIPPLE { Vec::new() } else { self.inner.draw_uniforms(Self::base(entry), draw) }
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        self.stipple.values().flat_map(|p| p.stages.iter()).find(|s| s.id() == id).cloned().or_else(|| self.inner.stage(id))
    }

    fn blend_constant(&self, entry: EntryName) -> Option<[f64; 4]> {
        self.inner.blend_constant(Self::base(entry))
    }

    fn sort_layer(&self) -> SortLayer {
        self.inner.sort_layer()
    }

    fn sort_offset(&self) -> f32 {
        self.inner.sort_offset()
    }
}

/// The drawables that fade through the pre-pass.
const FADING: DrawableTags = DrawableTags::INSTANCE.union(DrawableTags::OBJECT);

/// A frame's visible set split by the fade rule: instances whose fade byte
/// is 255 draw whole; bytes 1–254 take the pre-pass.
#[derive(Debug, Clone, Default)]
pub struct StippleSets {
    pub whole: VisibleSet,
    pub faded: VisibleSet,
    omitted_zero: bool,
}

impl StippleSets {
    pub fn split(visible: &VisibleSet) -> Self {
        let mut sets = Self::default();
        sets.whole.objects.clone_from(&visible.objects);
        for &(id, alpha) in &visible.instances {
            match fade_byte(alpha) {
                // Atlas `render_instance_mesh_part` (0x1409403D0) rejects
                // byte 0 before either draw, even if the float was positive.
                0 => sets.omitted_zero = true,
                255 => sets.whole.instances.push((id, alpha)),
                _ => sets.faded.instances.push((id, alpha)),
            }
        }
        sets
    }

    /// The loading card submits the normal opaque passes for every candidate.
    /// Also ask for the faded pair on each covered BSP and object mesh: the
    /// first heading that found a placement cannot predict which variant the
    /// next turn uses.
    pub fn for_preload(scene: &Scene, visible: &VisibleSet) -> Self {
        let mut meshes = HashSet::new();
        let faded = visible.instances.iter().filter_map(|&(id, _)| {
            let instance = scene.instances.get(id as usize)?;
            if !instance.tags.intersects(FADING) || !meshes.insert(instance.mesh) {
                return None;
            }
            let mesh = scene.meshes.get(instance.mesh.0 as usize)?;
            mesh.desc.parts.iter().any(|part| part.kind == PartKind::Opaque).then_some((id, 0.5))
        }).collect();
        Self {
            whole: visible.clone(),
            faded: VisibleSet { instances: faded, objects: Vec::new() },
            omitted_zero: false,
        }
    }
}

/// A portal turn can reveal an opaque material outside every sampled
/// frustum. Add representatives for bindings the heading union did not
/// cover. `shown` must use the loading card's layer filter.
pub fn extend_warm_opaque(scene: &Scene, visible: &mut VisibleSet, mut shown: impl FnMut(u32) -> bool) {
    let eligible = DrawableTags::STRUCTURE.union(DrawableTags::INSTANCE).union(DrawableTags::OBJECT);
    let mut seen = HashSet::new();
    let mut adds_opaque = |id: u32| {
        let instance = &scene.instances[id as usize];
        if !instance.tags.intersects(eligible) || instance.tags.intersects(DrawableTags::RIG) {
            return false;
        }
        let Some(mesh) = scene.meshes.get(instance.mesh.0 as usize) else { return false };
        let layout = mesh.desc.layout_id();
        let cube = instance.cluster.map(|(bsp, _)| (bsp, instance.cubemap));
        let mut added = false;
        for part in mesh.desc.parts.iter().filter(|part| part.kind == PartKind::Opaque) {
            added |= seen.insert((instance.tags.0, layout, part.material, cube));
        }
        added
    };
    for &(id, _) in &visible.instances {
        adds_opaque(id);
    }
    for id in 0..scene.instances.len() as u32 {
        if shown(id) && adds_opaque(id) {
            visible.instances.push((id, 1.0));
        }
    }
}

/// The halo3 frame's stage names the fade wraps.
const ALBEDO_STAGE: &str = "halo3 albedo";
const STATIC_LIGHTING_STAGE: &str = "halo3 static lighting";

/// The albedo and static lighting stages draw `sets.whole`, and so do the
/// objects' albedo decals: a faded object's have no pre-pass of their own.
/// Each faded stage records an adjacent stencil/colour pair for each part
/// in one render pass. Its preceding prepass descriptor is logical only.
/// Returns how many descriptors were added.
pub fn insert_stipple_stages(frame: &mut FrameDesc, view: &View, sets: &StippleSets) -> usize {
    let has_faded = !sets.faded.instances.is_empty();
    if !has_faded && !sets.omitted_zero {
        return 0;
    }
    let own = |visible: &VisibleSet| Some(Arc::new(StageView { view: *view, visible: Some(visible.clone()), viewport: None }));
    if let Some(decals) = frame.stages.iter_mut().find(|stage| stage.name == OBJECT_ALBEDO_DECALS_STAGE) {
        decals.view = own(&sets.whole);
    }
    let mut added = 0;
    for (name, faded_entry, pre_name, faded_name) in [
        (ALBEDO_STAGE, ALBEDO_FADED, "odst stipple (albedo)", "odst albedo (faded)"),
        (STATIC_LIGHTING_STAGE, STATIC_LIGHTING_FADED, "odst stipple (static lighting)", "odst static lighting (faded)"),
    ] {
        let Some(at) = frame.stages.iter().position(|s| s.name == name) else { continue };
        frame.stages[at].view = own(&sets.whole);
        if !has_faded {
            continue;
        }
        let main = frame.stages[at].clone();
        let faded_select = crate::render::render_stages::Select { tags: FADING, ..main.select };
        let pre = StageDesc {
            name: pre_name,
            kind: crate::render::render_stages::StageKind::OdstStipplePrepass,
            depth_read_only: false,
            targets: TargetSet { color: Vec::new(), depth: main.targets.depth, inputs: Vec::new() },
            clear: None,
            select: faded_select,
            entry: STIPPLE,
            order: DrawOrder::StateSorted,
            state_override: None,
            stencil_reference: STIPPLE_REFERENCE,
            view: own(&sets.faded),
            ..main
        };
        let faded = StageDesc {
            name: faded_name,
            kind: crate::render::render_stages::StageKind::OdstStipplePairs,
            // Static lighting keeps the albedo depth (its pipeline has
            // depth writes off), but each Atlas pair still has to write
            // and consume bit 0. A read-only attachment locks both aspects.
            depth_read_only: false,
            clear: None,
            select: faded_select,
            entry: faded_entry,
            order: DrawOrder::StateSorted,
            stencil_reference: 0,
            view: own(&sets.faded),
            ..main
        };
        frame.stages.insert(at + 1, faded);
        frame.stages.insert(at, pre);
        added += 2;
    }
    added
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::render::render_view::{DepthConvention, look_along, reversed_infinite_projection};
    use crate::render::render_stages::PassFilter;
    use crate::render::render_stages::Select;
    use crate::render::render_stages::StageKind;

    /// The modes as the decode reads them; 22 passes where the pre-pass
    /// wrote bit 0 (reference 0 ≠ stencil & 1), 23 tests nothing.
    #[test]
    fn stencil_modes_follow_the_decode() {
        let s = stencil_mode(OdstStencilMode::StipplePrePass).state();
        assert_eq!((s.front.compare, s.front.pass_op, s.read_mask, s.write_mask), (wgpu::CompareFunction::Always, wgpu::StencilOperation::Replace, 0, 1));
        let s = stencil_mode(OdstStencilMode::ObjectStipple).state();
        assert_eq!((s.front.compare, s.read_mask, s.write_mask), (wgpu::CompareFunction::NotEqual, 0x01, 0xE1));
        assert_eq!(s.back, s.front, "both faces alike");
        let s = stencil_mode(OdstStencilMode::ObjectNoStipple).state();
        assert_eq!((s.front.compare, s.read_mask, s.write_mask), (wgpu::CompareFunction::Always, 0x00, 0xE0));
        let s = stencil_mode(OdstStencilMode::Decals).state();
        assert_eq!((s.front.compare, s.front.pass_op, s.read_mask, s.write_mask), (wgpu::CompareFunction::NotEqual, wgpu::StencilOperation::Keep, 0x20, 0));
        // Mode 22's test, by hand: reference 0 against stencil bit 0.
        let reference = 0u32;
        let passes = |stencil: u32| (reference & 0x01) != (stencil & 0x01);
        assert!(passes(1) && !passes(0) && passes(0x21));
        assert_ne!(stencil_mode(OdstStencilMode::ObjectStipple), stencil_mode(OdstStencilMode::ObjectNoStipple));
    }

    /// `(alpha >> 3) / 255`: whole parts take no pre-pass; a half-faded
    /// part keeps the dither texels at most 15/255; the control: a part one
    /// step from whole is faded (`!= 255`, not `< 128`).
    #[test]
    fn the_threshold_follows_the_fade_byte() {
        assert_eq!(fade_byte(1.0), 255);
        assert!(!is_faded(fade_byte(1.0)));
        assert!(is_faded(fade_byte(0.999)), "254 takes the pre-pass");
        assert_eq!(fade_byte(0.5), 127);
        assert_eq!(stipple_threshold(127), 15.0 / 255.0);
        assert_eq!(stipple_threshold(255), 31.0 / 255.0);
        assert_eq!(stipple_threshold(7), 0.0);
        assert!(stipple_keeps(15.0 / 255.0, stipple_threshold(127)));
        assert!(!stipple_keeps(16.0 / 255.0, stipple_threshold(127)));
        assert!(!is_faded(0) && is_faded(1));
    }

    #[test]
    fn kit_odst_stipple_zero_threshold_still_keeps_two_pixels() {
        use blam_sim::tag_files::test_kits::{kit_root, kit_source_at};
        use blam_tags::game::GameId;

        let Some(root) = kit_root(GameId::Halo3Odst) else { return };
        let source = kit_source_at(&root, GameId::Halo3Odst);
        let reader = crate::host::loader(&crate::host::test_host(), &source);
        let globals = reader.load(r"globals\rasterizer_globals", "rasterizer_globals", *b"rasg").unwrap();
        let path = dither_bitmap_path(globals.root()).unwrap();
        let bitmap = reader.load(&path, "bitmap", *b"bitm").unwrap();
        let pixels = bitmap.root().field("processed pixel data").unwrap().as_data().unwrap();
        assert_eq!(pixels.len(), 8 * 8 * 4);
        // The kit's linear A8R8G8B8 tile has values 0–31 twice each.
        let kept = |fade| pixels.as_chunks::<4>().0.iter().filter(|p| stipple_keeps(f32::from(p[2]) / 255.0, stipple_threshold(fade))).count();
        assert_eq!(kept(0), 2, "zero must be skipped by the draw, not left to the shader");
        assert_eq!(kept(1), 2, "a byte of one still legitimately draws two pixels");
        assert_eq!(kept(127), 32);
    }

    fn member(name: &str, ty: ValueType, offset: u32, stride: u32, count: u32) -> UniformMember {
        UniformMember { name: name.to_owned(), ty, offset, stride, count }
    }

    fn interface(members: Vec<UniformMember>, size: u32) -> WgpuInterface {
        WgpuInterface {
            block: Some(blam_shade::interface::UniformBlock { size, members }),
            textures: Vec::new(),
            samplers: Vec::new(),
            buffers: Vec::new(),
            attributes: Vec::new(),
            varyings: Vec::new(),
        }
    }

    /// Values move by name between layouts; a member of another shape or
    /// name is left alone (the control).
    #[test]
    fn a_block_is_relayed_by_name_and_shape() {
        let from_interface = interface(
            vec![member("alpha_test_map_xform", ValueType::Vec4, 0, 16, 1), member("Nodes", ValueType::Vec4, 16, 16, 3), member("other", ValueType::Float, 64, 4, 1)],
            80,
        );
        let to_interface = interface(
            vec![
                member("stipple_threshold", ValueType::Float, 0, 4, 1),
                member("Nodes", ValueType::Vec4, 16, 16, 3),
                member("alpha_test_map_xform", ValueType::Vec4, 64, 16, 1),
                member("other", ValueType::Vec2, 80, 8, 1),
            ],
            96,
        );
        let from: Vec<u8> = (0..80u8).collect();
        let mut to = vec![0u8; 96];
        assert_eq!(relay_block(&mut to, &to_interface, &from, &from_interface), 2);
        assert_eq!(&to[64..80], &from[0..16], "the map transform moved");
        assert_eq!(&to[16..64], &from[16..64], "the nodes moved");
        assert_eq!(&to[0..4], &[0; 4], "nothing named stipple_threshold in the albedo block");
        assert_eq!(&to[80..88], &[0; 8], "another shape is not copied");
    }

    #[test]
    fn collected_fade_writes_stipple_threshold_without_changing_other_uniforms() {
        let interface = interface(vec![member("stipple_threshold", ValueType::Vec4, 16, 1, 1)], 48);
        let mut bytes = [0x5a; 48];
        write_collected_threshold(&mut bytes, Some(&interface), fade_byte(0.75));
        assert_eq!(&bytes[16..20], &(23.0f32 / 255.0).to_le_bytes());
        assert_eq!(&bytes[20..32], &[0; 12]);
        assert_eq!(&bytes[..16], &[0x5a; 16]);
        assert_eq!(&bytes[32..], &[0x5a; 16]);
    }

    fn view() -> View {
        let position = [0.0, 0.0, 0.0];
        let forward = [1.0, 0.0, 0.0];
        View {
            position,
            view: look_along(position, forward, [0.0, 0.0, 1.0]),
            projection: reversed_infinite_projection(1.0, 1.0, 0.01),
            size: [64, 64],
            forward,
            depth: DepthConvention::Direct,
        }
    }

    fn stage(name: &'static str) -> StageDesc {
        StageDesc {
            name,
            kind: StageKind::Draw,
            targets: TargetSet { color: vec![crate::render::render_stages::TargetRef::Hdr], depth: Some(crate::render::render_stages::TargetRef::Depth), inputs: Vec::new() },
            select: Select { tags: DrawableTags::STRUCTURE.union(DrawableTags::INSTANCE), pass: PassFilter::Opaque },
            entry: ALBEDO,
            ..StageDesc::default()
        }
    }

    /// The split keeps byte-255 instances whole; the frame gains a pre-pass
    /// before and a faded pass after each of the two stages, each drawing
    /// its own set; with nothing faded it is unchanged (the control).
    #[test]
    fn faded_instances_get_their_own_stages() {
        let visible = VisibleSet { instances: vec![(0, 1.0), (1, 0.5), (2, 0.9999)], objects: vec![7] };
        let sets = StippleSets::split(&visible);
        assert_eq!(sets.whole.instances, vec![(0, 1.0)]);
        assert_eq!(sets.faded.instances.iter().map(|i| i.0).collect::<Vec<_>>(), vec![1, 2]);
        assert_eq!(sets.whole.objects, vec![7]);
        let mut frame = FrameDesc {
            stages: vec![stage("halo3 clear"), stage(ALBEDO_STAGE), stage(OBJECT_ALBEDO_DECALS_STAGE), stage(STATIC_LIGHTING_STAGE), stage("halo3 transparents")],
            ..FrameDesc::default()
        };
        let unchanged = frame.clone();
        assert_eq!(insert_stipple_stages(&mut frame.clone(), &view(), &StippleSets::split(&VisibleSet { instances: vec![(0, 1.0)], objects: vec![] })), 0);
        assert_eq!(insert_stipple_stages(&mut frame, &view(), &sets), 4);
        let names: Vec<_> = frame.stages.iter().map(|s| s.name).collect();
        assert_eq!(
            names,
            vec![
                "halo3 clear",
                "odst stipple (albedo)",
                ALBEDO_STAGE,
                "odst albedo (faded)",
                OBJECT_ALBEDO_DECALS_STAGE,
                "odst stipple (static lighting)",
                STATIC_LIGHTING_STAGE,
                "odst static lighting (faded)",
                "halo3 transparents"
            ]
        );
        let pre = &frame.stages[1];
        assert_eq!((pre.entry, pre.stencil_reference), (STIPPLE, STIPPLE_REFERENCE));
        assert!(pre.targets.color.is_empty(), "the pre-pass writes no colour target");
        assert_eq!(pre.view.as_ref().unwrap().visible.as_ref().unwrap().instances.len(), 2);
        assert_eq!(frame.stages[2].view.as_ref().unwrap().visible.as_ref().unwrap().instances, vec![(0, 1.0)]);
        assert_eq!(frame.stages[3].entry, ALBEDO_FADED);
        assert_eq!(frame.stages[4].view.as_ref().unwrap().visible.as_ref().unwrap().instances, vec![(0, 1.0)], "a faded object shows no albedo decal");
        assert_eq!(frame.stages[7].entry, STATIC_LIGHTING_FADED);
        for faded in [1, 3, 5, 7] {
            let tags = frame.stages[faded].select.tags;
            assert!(tags.intersects(DrawableTags::OBJECT) && tags.intersects(DrawableTags::INSTANCE), "objects dissolve as placed instances do");
            assert!(!tags.intersects(DrawableTags::STRUCTURE), "a cluster never fades");
        }
        assert!(frame.stages[8].view.is_none(), "the transparents draw the whole visible set");
        assert!(unchanged.stages[1].view.is_none());
    }

    #[test]
    fn zero_quantized_instances_leave_both_opaque_stages() {
        let below_one = 0.5 / 255.0;
        let first_faded = 1.5 / 255.0;
        let visible = VisibleSet { instances: vec![(0, 1.0), (1, below_one), (2, 0.0), (3, first_faded)], objects: vec![7] };
        let sets = StippleSets::split(&visible);
        assert_eq!(sets.whole.instances, [(0, 1.0)]);
        assert_eq!(sets.faded.instances, [(3, first_faded)]);

        // A view of only whole and invisible parts still needs the narrowed
        // stage lists, even though it adds no stencil pairs.
        let visible = VisibleSet { instances: visible.instances[..3].to_vec(), objects: visible.objects };
        let mut frame = FrameDesc { stages: vec![stage(ALBEDO_STAGE), stage(STATIC_LIGHTING_STAGE)], ..FrameDesc::default() };
        assert_eq!(insert_stipple_stages(&mut frame, &view(), &StippleSets::split(&visible)), 0);
        for stage in &frame.stages {
            let selected = stage.view.as_ref().unwrap().visible.as_ref().unwrap();
            assert_eq!(selected.instances, [(0, 1.0)]);
            assert_eq!(selected.objects, [7]);
        }
    }

    #[test]
    fn odst_preload_keeps_opaque_candidates_and_requests_both_stipple_variants() {
        use blam_tags::math::real_math::Aabb;
        use crate::rasterizer::rasterizer_vertex_definitions::VertexLayout;
        use crate::render::render_instance::{Instance, InstanceLighting, PickId};
        use crate::render::render_mesh::{MeshDesc, MeshEntry, MeshId, MeshPart};
        use crate::render_methods::render_method_submit::MaterialId;

        let mesh = |material, kind| MeshEntry { desc: MeshDesc {
            layout: VertexLayout::plain(),
            vertices: Arc::from([]),
            indices: Arc::from([]),
            parts: vec![MeshPart { material: MaterialId(material), kind, index_start: 0, index_count: 3, sort: None }],
            streams: Vec::new(),
            bounds: Aabb::EMPTY,
        } };
        let instance = |mesh, tags| Instance {
            mesh: MeshId(mesh), tags, transform: IDENTITY_TRANSFORM, lighting: InstanceLighting::None,
            cubemap: None, fade: Default::default(), cluster: Some((0, 0)), pick: PickId::NONE,
        };
        let scene = Scene {
            meshes: vec![
                mesh(0, PartKind::Opaque),
                mesh(1, PartKind::Transparent),
                mesh(1, PartKind::Opaque),
                mesh(2, PartKind::Opaque),
                mesh(3, PartKind::Opaque),
                mesh(4, PartKind::Opaque),
            ],
            instances: vec![
                instance(0, DrawableTags::INSTANCE),
                instance(0, DrawableTags::INSTANCE),
                instance(1, DrawableTags::OBJECT),
                instance(2, DrawableTags::OBJECT),
                instance(3, DrawableTags::OBJECT),
                instance(4, DrawableTags::INSTANCE),
                instance(5, DrawableTags::OBJECT),
            ],
            ..Scene::default()
        };
        let mut warm = VisibleSet { instances: vec![(0, 0.5), (1, 1.0), (2, 0.5), (5, 1.0), (6, 0.25)], objects: vec![] };
        extend_warm_opaque(&scene, &mut warm, |id| id != 4);
        // The transparent candidate cannot stand in for the same material
        // on a later opaque draw. The disabled layer stays absent.
        assert_eq!(warm.instances, [(0, 0.5), (1, 1.0), (2, 0.5), (5, 1.0), (6, 0.25), (3, 1.0)]);

        let sets = StippleSets::for_preload(&scene, &warm);
        assert_eq!(sets.whole.instances, warm.instances);
        // Both kinds that fade, one per mesh; the transparent mesh has none.
        let faded = [(0, 0.5), (5, 0.5), (6, 0.5), (3, 0.5)];
        assert_eq!(sets.faded.instances, faded);
        let live = StippleSets::split(&warm);
        assert!(!live.whole.instances.contains(&(6, 0.25)), "the live split would omit the object's opaque passes from warm-up");
        assert!(!live.faded.instances.iter().any(|&(id, _)| id == 5), "a whole-only sample needs the faded variant too");
        let mut frame = FrameDesc { stages: vec![stage(ALBEDO_STAGE), stage(STATIC_LIGHTING_STAGE)], ..FrameDesc::default() };
        insert_stipple_stages(&mut frame, &view(), &sets);
        for stage in &frame.stages {
            let selected = stage.view.as_ref().unwrap().visible.as_ref().unwrap();
            if matches!(stage.entry, STIPPLE | ALBEDO_FADED | STATIC_LIGHTING_FADED) {
                assert_eq!(selected.instances, faded);
            } else {
                assert_eq!(selected.instances, warm.instances);
            }
        }
    }
}
