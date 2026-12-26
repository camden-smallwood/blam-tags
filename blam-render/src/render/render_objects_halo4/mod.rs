//! Halo 4's and Halo 2 Anniversary's objects: what each part of a render model
//! is drawn with, and the stage of their painted markings.
//!
//! `render_object_mesh_parts` (X360 0x82A9EC88, H2AMP tag_test 0x1408F3530)
//! asks a part's material where it goes:
//!
//! | Material | Its part draws |
//! |---|---|
//! | volume fog shader | nowhere: only structure instances have fog volumes |
//! | hologram shader | in the hologram passes alone (flag test S 0x140C4F850, their list 0x140C89F40) |
//! | decal shader | in `render_albedo_decals` alone ([`H4ObjectDecals`]) |
//! | opaque, single pass | in the albedo pass alone (S 0x140C28C40, H2A 0x140C27DD0) |
//! | opaque, no fog | among the transparents alone |
//! | opaque | in albedo and lighting; `opaque_alpha_blend` again among the transparents, for the edge that its opaque draw clips away (S 0x140C28130) |
//! | blended | among the transparents, or by its `Transparent Shadow Policy` in one of the two queues that shadows fall on (`add_transparent_mesh_part`, X360 0x83B211B0, M 0x1408F1B90) |
//!
//! An object takes its current probe. An admitted model lightmap can modulate
//! it with the mesh's baked AO (MCC H4 0x140C7CF10, H2A 0x140C7B580).
//!
//! What the structure shares with it is `H4Surface` and `queued`.

pub mod active_camo;
pub mod shield_impact;

use std::any::Any;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_sim::render_methods::render_method_forms::{ExternTexture, FinishedMaterial, MethodPlace};
use blam_sim::render_methods::surface_shader::{SurfaceShader, geometry_shader};
use blam_sim::scenario::scenario_lightmap::LightmapKind;
use blam_sim::scenario::scenario_lightmap_halo4::{Halo4BspLighting, Halo4Entry, MINIMUM_DIRECT_UNDER_SHADOW};
use blam_tags::TagReferenceAt;
use blam_tags::bitmap::PixelId;
use blam_tags::game::GameId;
use blam_tags::material::{TransparentShadowPolicy, shader_flags};
use blam_tags::render_method::AlphaBlendMode;

use crate::cache::texture_cache::{TextureBytes, TextureFault, TextureKey, TextureLevels, TextureShape, TextureSource, TextureView};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::Halo4Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList};
use crate::render::render_instance::DrawableTags;
use crate::render::render_mesh::PartKind;
use crate::render::render_object_model::{ModelAoPiece, ModelRules, ModelSpec, PartMaterial, PartRequest, PartRole, PrtKind};
use crate::render::render_stages::{DrawOrder, DrawStage, PassFilter, Select, StageDesc, TargetRef, TargetSet};
use crate::render::render_structure::LightKind;
use crate::render::render_surface_library::SurfaceKey;
use crate::render::render_transparents::TRANSPARENT_ENTRY;
use crate::render::views::game_views::Halo4Game;
use crate::render_methods::dressed::{Dressed, EntryRest};
use crate::render_methods::gen3_entries::{ALBEDO_DECAL, EntrySpec, FRINGE, H4_SHADOW_POLICY, halo4};
use crate::render_methods::gen3_material::{Gen3Material, NO_PASSES_HERE};
use crate::render_methods::material_build::{MaterialBuild, SurfaceInputs, Unmade, made_or_stand_in};
use crate::render_methods::material_refresh::MaterialOrigin;
use crate::rasterizer::rasterizer_dynamic_buffer::BindingWriter;
use crate::render_methods::render_method_submit::{
    DrawContext, EntryFacts, EntryName, MaterialEntry, MaterialPasses, MaterialTexture, PassRef, Sharing, VertexKind, ViewVariant,
    next_revision,
};

// ------------------------------------------------- what a material says of a part

/// A finished shader that is a Halo 4 material.
#[derive(Clone, Copy)]
pub(super) struct H4Surface<'a> {
    shader: &'a SurfaceShader,
    form: &'a FinishedMaterial,
}

/// Which passes take a material's parts by its blend mode, its passes and its
/// fog, for structure and objects alike.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Blending {
    /// Opaque with `FORCE_SINGLE_PASS`: every pass but the albedo refuses it, the
    /// shadow passes too.
    AlbedoOnly,
    Opaque {
        /// `opaque_alpha_blend`: its soft edge also draws among the transparents.
        soft_edge: bool,
    },
    /// Opaque with the fog off: a transparent of an object or an instance, so
    /// that the screen fog, drawn before, never reaches it. Clusters do not ask
    /// for the fog.
    OpaqueWithoutFog,
    Blended,
}

impl<'a> H4Surface<'a> {
    /// `None` for a shader that could not be made; it has its note.
    pub(super) fn of(shader: &'a SurfaceShader) -> Option<Self> {
        match shader {
            SurfaceShader::Material(form) => Some(Self { shader, form: form.as_ref() }),
            SurfaceShader::Method(_) | SurfaceShader::Halo1(_) | SurfaceShader::Halo2(_) | SurfaceShader::Failed { .. } => None,
        }
    }

    /// The one a scene's material was made of. `None` for our own shaders.
    pub(super) fn in_material(material: &'a MaterialEntry) -> Option<Self> {
        let mut passes: &'a dyn MaterialPasses = &*material.passes;
        loop {
            let any: &'a dyn Any = passes;
            if let Some(made) = any.downcast_ref::<Gen3Material>() {
                return Self::of(made.finished());
            }
            passes = &*any.downcast_ref::<Dressed>()?.inner;
        }
    }

    pub(super) fn blending(self) -> Blending {
        let submit = &self.form.submit;
        if submit.draws_albedo_only() {
            Blending::AlbedoOnly
        } else if submit.draws_opaque_among_transparents() {
            Blending::OpaqueWithoutFog
        } else if self.shader.sort().transparent {
            Blending::Blended
        } else {
            Blending::Opaque { soft_edge: self.form.material.alpha_blend_mode == AlphaBlendMode::OpaqueAlphaBlend }
        }
    }

    pub(super) fn is_volume_fog(self) -> bool {
        self.form.shader_flags & shader_flags::IS_VOLUME_FOG != 0
    }

    /// Plain or blended.
    pub(super) fn is_hologram(self) -> bool {
        self.form.submit.is_hologram()
    }

    fn is_decal(self) -> bool {
        self.form.shader_flags & shader_flags::IS_DECAL != 0
    }

    pub(super) fn shadow_policy(self) -> TransparentShadowPolicy {
        self.form.material.transparent_shadow_policy
    }
}

// ------------------------------------------------------------ making a material

/// The finished shader that `key` names.
pub(super) fn keyed_shader(cx: &MaterialBuild<'_>, key: &SurfaceKey) -> SurfaceShader {
    let slot = key.shader.as_ref().map(|shader| TagReferenceAt { group: shader.group, name: shader.name.as_str() });
    geometry_shader(cx.tags, slot)
}

/// What `make` makes of `shader` as the material of `key`; an error becomes a
/// note. A material we fail to make draws `shaders\missing` in its place, by
/// the rule the game keeps for one that is missing or can't be read (H4
/// 0x140BFA110, [`geometry_shader`]); Halo 2 Anniversary's kit has none, and
/// its part stays undrawn.
pub(super) fn material_entry(
    cx: &MaterialBuild<'_>,
    key: &SurfaceKey,
    shader: &SurfaceShader,
    make: impl Fn(&SurfaceShader) -> Result<Arc<dyn MaterialPasses>, String>,
) -> Option<MaterialEntry> {
    let passes = made_or_stand_in(cx, key.shader.as_ref(), shader, |shader| {
        H4Surface::of(shader).ok_or(Unmade::Nothing)?;
        make(shader).map_err(|why| {
            let unmade = if why == NO_PASSES_HERE { Unmade::Nothing } else { Unmade::Failed };
            cx.tags.note(why);
            unmade
        })
    })?;
    let origin = key.shader.clone().map(|shader| MaterialOrigin { shader, place: key.at.clone() });
    Some(MaterialEntry { passes, origin, wants_scope_camera: false })
}

/// The material of a part in one of the two queues of see-through parts that
/// shadows fall on. `own`: what the place draws a material with elsewhere.
///
/// A shader without the technique of its queue still takes a place there and
/// draws nothing: the queue stops at its capacity before it asks whether a
/// shader can draw, and no other list takes the part instead (M 0x1408CA2E0,
/// S 0x140C29290).
pub(super) fn queued(
    cx: &MaterialBuild<'_>,
    shader: &SurfaceShader,
    own: &'static [EntrySpec],
    light: LightKind,
    prt: PrtKind,
    inputs: SurfaceInputs,
) -> Result<Arc<dyn MaterialPasses>, String> {
    queued_with(cx, shader, own, H4_SHADOW_POLICY, light, prt, inputs)
}

fn queued_with(
    cx: &MaterialBuild<'_>,
    shader: &SurfaceShader,
    own: &'static [EntrySpec],
    queue: &'static [EntrySpec],
    light: LightKind,
    prt: PrtKind,
    inputs: SurfaceInputs,
) -> Result<Arc<dyn MaterialPasses>, String> {
    let made = Gen3Material::new(cx, shader, queue, light, prt, inputs.clone());
    Ok(queue_place(made, || Gen3Material::new(cx, shader, own, light, prt, inputs), |why| cx.tags.note(why)))
}

/// The material of a queued part: `queued` when its shader has the queue's
/// technique, otherwise one that draws nothing. The part keeps its place in
/// either case. Sapien's draw (S 0x140C29290) sets up the entry point it is
/// asked for (0x140C4FCE0) and, when the shader lacks it, only reports "failed
/// to load entry point" (0x140C298EF -> 0x140C29A6D) and draws nothing; it
/// never tries another entry, so a shader with neither technique holds its
/// place the same way.
fn queue_place(
    queued: Result<Arc<Gen3Material>, String>,
    own: impl FnOnce() -> Result<Arc<Gen3Material>, String>,
    mut note: impl FnMut(String),
) -> Arc<dyn MaterialPasses> {
    let why = match queued {
        Ok(passes) => return passes,
        Err(why) => why,
    };
    note(why);
    match own() {
        Ok(own) => {
            let mut silent = Dressed::new(own);
            silent.rest = EntryRest::Nothing;
            silent.build() as Arc<dyn MaterialPasses>
        }
        Err(why) => {
            note(why);
            Arc::new(PlaceHolder(next_revision())) as Arc<dyn MaterialPasses>
        }
    }
}

/// A queued part whose shader could make no material: it draws nothing and
/// keeps its place in the queue.
struct PlaceHolder(u64);

impl MaterialPasses for PlaceHolder {
    fn revision(&self) -> u64 {
        self.0
    }

    fn pass(&self, _entry: EntryName, _vertex: VertexKind) -> Option<PassRef> {
        None
    }

    fn facts(&self, _entry: EntryName) -> EntryFacts {
        EntryFacts { sharing: Sharing::Draw, animates: false, variant: ViewVariant::default(), copies_frame: None, instanced: false }
    }

    fn bind(&self, _entry: EntryName, _draw: &DrawContext<'_>, _out: &mut BindingWriter<'_>) {}

    fn images(&self, _visit: &mut dyn FnMut(&MaterialTexture, TextureKind)) {}

    fn passes(&self, _visit: &mut dyn FnMut(EntryName, VertexKind, &PassRef)) {}
}

/// `material`, answering the sorted transparents with its soft edge and nothing
/// else.
fn soft_edge(material: Arc<Gen3Material>) -> Arc<dyn MaterialPasses> {
    let mut edge = Dressed::new(material);
    edge.entries = Box::new([(TRANSPARENT_ENTRY, FRINGE)]);
    edge.rest = EntryRest::Nothing;
    edge.build()
}

// ------------------------------------------------------------------- the rules

/// The vertex shaders hold 70 node matrices, and one slot is kept for vertices
/// without weights.
static SPEC: ModelSpec = ModelSpec { node_slots: 70, unweighted_slot: true };

/// The object rules of Halo 4 and Halo 2 Anniversary.
#[derive(Debug, Clone, Copy)]
pub struct H4ModelRules {
    pub game: GameId,
}

impl ModelRules for H4ModelRules {
    fn spec(&self) -> &ModelSpec {
        &SPEC
    }

    fn requests(&self, part: &PartRequest<'_>) -> Vec<PartMaterial> {
        self.requests_with_ao(part, None, false)
    }

    fn lightmapped_requests(&self, part: &PartRequest<'_>, lightmap: &ModelAoPiece, excluded: bool) -> Vec<PartMaterial> {
        self.requests_with_ao(part, (!excluded).then_some(lightmap.entry), lightmap.uv.is_some())
    }

    fn material(&self, cx: &MaterialBuild<'_>, key: &SurfaceKey) -> Option<MaterialEntry> {
        Self::material_with_ao(cx, key, None)
    }

    fn lightmapped_material(&self, cx: &MaterialBuild<'_>, key: &SurfaceKey, lightmap: &ModelAoPiece) -> Option<MaterialEntry> {
        Self::material_with_ao(cx, key, Some(lightmap))
    }
}

impl H4ModelRules {
    fn requests_with_ao(self, part: &PartRequest<'_>, ao: Option<Halo4Entry>, uv: bool) -> Vec<PartMaterial> {
        let slot = part.shader.and_then(|shader| Some(TagReferenceAt { group: shader.group?, name: &shader.path }));
        let shader = geometry_shader(part.tags, slot);
        let Some(surface) = H4Surface::of(&shader) else { return Vec::new() };
        let prt = PrtKind::of(self.game, part.mesh);
        let look = Look::of(surface);
        draws(look, part.part_kind)
            .into_iter()
            .map(|Draw { list, kind, role }| {
                // The builder puts the shader's key in.
                let takes_ao = matches!(look, Look::Other(Blending::Opaque { .. })) && list == EntryList::Own;
                let ao = ao.filter(|_| takes_ao);
                let key = SurfaceKey { shader: None, at: MethodPlace::Tag, place: ObjectPlace { list, prt, uv, ao, moves: part.face_moves }.number() };
                PartMaterial { key, kind, role }
            })
            .collect()
    }

    fn material_with_ao(cx: &MaterialBuild<'_>, key: &SurfaceKey, lightmap: Option<&ModelAoPiece>) -> Option<MaterialEntry> {
        let shader = keyed_shader(cx, key);
        H4Surface::of(&shader)?;
        let ObjectPlace { list, prt, uv, ao, moves } = ObjectPlace::from_number(key.place);
        let entries = halo4::object_entries(ao, uv, moves);
        let inputs = match (lightmap, ao) {
            (Some(lightmap), Some(entry)) => model_ao_inputs(cx, lightmap, entry),
            _ => SurfaceInputs::default(),
        };
        material_entry(cx, key, &shader, |shader| {
            let own = || Gen3Material::new(cx, shader, entries, LightKind::Probe, prt, inputs.clone());
            match list {
                EntryList::Own => own().map(|material| material as Arc<dyn MaterialPasses>),
                EntryList::Queue => queued_with(cx, shader, entries, halo4::object_shadow_policy(uv, moves), LightKind::Probe, prt, inputs.clone()),
                EntryList::SoftEdge => own().map(soft_edge),
            }
        })
    }
}

fn model_ao_inputs(cx: &MaterialBuild<'_>, piece: &ModelAoPiece, entry: Halo4Entry) -> SurfaceInputs {
    let LightmapKind::Halo4Vmf { textures } = &piece.map.kind else { return SurfaceInputs::default() };
    let vertex = entry == Halo4Entry::StaticPerVertexAo;
    let mut pages_textures = vec![Default::default(); 8];
    // vmf.fxh: entries 36 and 37 only sample analytic and lite 565,
    // respectively. The object row already supplies the model's current probe.
    let slot = if vertex { 7 } else { 2 };
    if let Some(reference) = textures.get(slot) {
        pages_textures[slot] = reference.clone();
    }
    let info = Halo4BspLighting {
        valid: true,
        textures: pages_textures,
        // VMFDiffuse still reads the minimum direct light in LM_PROBE_AO.
        scale_constants: [1.0, MINIMUM_DIRECT_UNDER_SHADOW, 0.0, 0.0],
        ..Halo4BspLighting::default()
    };
    let mut inputs = SurfaceInputs::halo4(cx, &info);
    if vertex && (piece.offset != 0 || piece.source_vertices.is_some())
        && let Some(pages) = inputs.lightmap.as_mut().and_then(Arc::get_mut)
        && let Some((_, image)) = pages.pages.iter_mut().flatten().find(|(role, _)| *role == ExternTexture::VertexOcclusion)
    {
        *image = remapped_vertex_ao(image, piece);
    }
    inputs
}

const AO_WIDTH: u32 = 1024;

/// Rebase the authored offset and preserve the original addresses after
/// palette splitting, so the shader can use its piece-local SV_VertexID.
fn remapped_vertex_ao(image: &MaterialTexture, piece: &ModelAoPiece) -> MaterialTexture {
    let Some(tag) = image.key.tag() else { return image.clone() };
    let mut hash = DefaultHasher::new();
    "Halo 4 model vertex AO".hash(&mut hash);
    image.key.hash(&mut hash);
    piece.offset.hash(&mut hash);
    piece.vertex_count.hash(&mut hash);
    piece.source_vertices.hash(&mut hash);
    MaterialTexture {
        // Retain the bitmap dependency for material refresh.
        key: TextureKey::of_bitmap(tag, PixelId(hash.finish()), 0, TextureView { kind: TextureKind::D2Array, signed: false, layer: None }),
        sampler: image.sampler,
        source: Arc::new(RemappedVertexAo {
            image: Arc::clone(&image.source), offset: piece.offset, count: piece.vertex_count, vertices: piece.source_vertices.clone(),
        }),
    }
}

#[derive(Debug)]
struct RemappedVertexAo {
    image: Arc<dyn TextureSource>,
    offset: u32,
    count: u32,
    vertices: Option<Arc<[u32]>>,
}

impl TextureSource for RemappedVertexAo {
    fn load(&self) -> Result<TextureLevels, TextureFault> {
        let source = self.image.load()?;
        let invalid = || TextureFault::Unreadable("model AO needs a 32-bit color image".into());
        if !matches!(
            source.format,
            wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Rgba8UnormSrgb |
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        ) {
            return Err(invalid());
        }
        let first = source.parts.first().ok_or_else(invalid)?.clone();
        let pixels = source.bytes.get(first).ok_or_else(invalid)?;
        let bytes = copy_vertex_ao(pixels, [source.width, source.height], self.offset, self.count, self.vertices.as_deref());
        Ok(TextureLevels {
            format: source.format,
            shape: TextureShape::D2Array,
            width: AO_WIDTH,
            height: self.count.div_ceil(AO_WIDTH).max(1),
            layers: 1,
            mips: 1,
            parts: std::iter::once(0..bytes.len()).collect(),
            bytes: TextureBytes::Owned(bytes),
        })
    }

    fn bytes(&self) -> usize {
        let width = AO_WIDTH as usize;
        self.image.bytes().saturating_add((self.count as usize).div_ceil(width).max(1) * width * 4)
    }

    fn name(&self) -> Option<Arc<str>> {
        self.image.name()
    }
}

fn copy_vertex_ao(pixels: &[u8], [width, height]: [u32; 2], offset: u32, count: u32, vertices: Option<&[u32]>) -> Vec<u8> {
    let rows = count.div_ceil(AO_WIDTH).max(1);
    let mut bytes = vec![0; AO_WIDTH as usize * rows as usize * 4];
    let (texels, _) = bytes.as_chunks_mut::<4>();
    for (local, target) in (0..count).zip(texels) {
        let vertex = vertices.map_or(Some(local), |vertices| vertices.get(local as usize).copied());
        let Some(texel) = vertex.filter(|&vertex| vertex != u32::MAX).and_then(|vertex| vertex.checked_add(offset)) else { continue };
        let (x, y) = (texel % AO_WIDTH, texel / AO_WIDTH);
        if x >= width || y >= height {
            continue;
        }
        let start = (y as usize * width as usize + x as usize) * 4;
        if let Some(pixel) = pixels.get(start..start + 4) {
            target.copy_from_slice(pixel);
        }
    }
    bytes
}

/// What decides where a part of an object draws.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Look {
    VolumeFog,
    Hologram,
    Decal,
    Other(Blending),
}

impl Look {
    fn of(surface: H4Surface<'_>) -> Self {
        if surface.is_volume_fog() {
            Self::VolumeFog
        } else if surface.is_hologram() {
            Self::Hologram
        } else if surface.is_decal() {
            Self::Decal
        } else {
            Self::Other(surface.blending())
        }
    }
}

/// One draw of a part's triangles.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Draw {
    list: EntryList,
    kind: PartKind,
    role: PartRole,
}

/// The draws of one part, in their order. `kind`: where a see-through part goes
/// by its material's policy and its own flag `transparent should output depth
/// for DoF`.
fn draws(look: Look, kind: PartKind) -> Vec<Draw> {
    let one = |list, kind, role| vec![Draw { list, kind, role }];
    match look {
        Look::VolumeFog => Vec::new(),
        Look::Hologram => one(EntryList::Own, PartKind::Transparent, PartRole::Drawn),
        Look::Decal => one(EntryList::Own, PartKind::Opaque, PartRole::Decal),
        Look::Other(Blending::AlbedoOnly | Blending::Opaque { soft_edge: false }) => one(EntryList::Own, PartKind::Opaque, PartRole::Drawn),
        Look::Other(Blending::Opaque { soft_edge: true }) => vec![
            Draw { list: EntryList::Own, kind: PartKind::Opaque, role: PartRole::Drawn },
            Draw { list: EntryList::SoftEdge, kind: PartKind::Transparent, role: PartRole::Twin },
        ],
        // Only a material without a policy can turn its fog off.
        Look::Other(Blending::OpaqueWithoutFog) => one(EntryList::Own, PartKind::Transparent, PartRole::Drawn),
        Look::Other(Blending::Blended) => match kind {
            PartKind::TransparentAsDecal | PartKind::ShadowedTransparent => one(EntryList::Queue, kind, PartRole::Drawn),
            PartKind::Opaque | PartKind::Transparent => one(EntryList::Own, PartKind::Transparent, PartRole::Drawn),
        },
    }
}

/// Which entries a material is made with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EntryList {
    Own,
    /// Those of the two queues that shadows fall on.
    Queue,
    SoftEdge,
}

/// [`SurfaceKey::place`] of an object's material.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ObjectPlace {
    list: EntryList,
    /// No shader reads the transfer data, but a mesh that has it has another
    /// vertex layout, and a pass is made for one layout.
    prt: PrtKind,
    uv: bool,
    ao: Option<Halo4Entry>,
    /// The mesh is a face that can move, and so has its passes twice.
    moves: bool,
}

impl ObjectPlace {
    fn number(self) -> u32 {
        let list = match self.list {
            EntryList::Own => 0,
            EntryList::Queue => 1,
            EntryList::SoftEdge => 2,
        };
        let prt = match self.prt {
            PrtKind::None => 0,
            PrtKind::Halo2 => 1,
            PrtKind::Linear => 2,
            PrtKind::Quadratic => 3,
            PrtKind::Ambient => 4,
        };
        let ao = match self.ao {
            Some(Halo4Entry::StaticPerPixelAo) => 1,
            Some(Halo4Entry::StaticPerVertexAo) => 2,
            _ => 0,
        };
        list | (prt << 2) | (u32::from(self.uv) << 5) | (ao << 6) | (u32::from(self.moves) << 8)
    }

    /// Only [`Self::number`] makes the numbers.
    fn from_number(place: u32) -> Self {
        let list = match place & 3 {
            1 => EntryList::Queue,
            2 => EntryList::SoftEdge,
            _ => EntryList::Own,
        };
        let prt = match (place >> 2) & 7 {
            1 => PrtKind::Halo2,
            2 => PrtKind::Linear,
            3 => PrtKind::Quadratic,
            4 => PrtKind::Ambient,
            _ => PrtKind::None,
        };
        let ao = match (place >> 6) & 3 {
            1 => Some(Halo4Entry::StaticPerPixelAo),
            2 => Some(Halo4Entry::StaticPerVertexAo),
            _ => None,
        };
        Self { list, prt, uv: place & (1 << 5) != 0, ao, moves: place & (1 << 8) != 0 }
    }
}

// ----------------------------------------------------------- painted markings

/// The bit that a single pass leaves in the stencil (`part_stencil_reference`).
/// Stencil mode 29 draws the markings only where it is not set.
const SINGLE_PASS_BIT: u32 = 0x80;

/// The painted markings of objects (`c_object_renderer::render_albedo_decals`,
/// S 0x140C7C430, called at 0x140C71AEB; H2AMP tag_test 0x1408F2810, Halo 4's
/// 0x1408F50D0): after everything opaque, over the albedo and the normals, on a
/// depth that is only tested. Part by part in the order of the meshes, with the
/// material's own blend.
#[derive(Debug, Clone, Copy, Default)]
pub struct H4ObjectDecals;

impl FrameFeature<Halo4Game> for H4ObjectDecals {
    fn stages(&self, _cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        // Sapien calls render_albedo_decals after the scenario's albedo decal draw.
        let (slot, stage) = object_decal_stage();
        out.push(slot, stage);
    }
}

fn object_decal_stage() -> (Halo4Slot, StageDesc) {
    let draw = DrawStage {
        select: Select { tags: DrawableTags::OBJECT, pass: PassFilter::All },
        entry: ALBEDO_DECAL,
        order: DrawOrder::AsListed,
        ..DrawStage::default()
    };
    let stage = StageDesc {
        targets: TargetSet {
            color: vec![TargetRef::Frame(TargetId::Albedo), TargetRef::Frame(TargetId::Normal)],
            depth: Some(TargetRef::Depth),
            inputs: Vec::new(),
        },
        depth_read_only: true,
        stencil_reference: SINGLE_PASS_BIT,
        ..StageDesc::draw(StageId::ObjectAlbedoDecals, draw)
    };
    (Halo4Slot::AlbedoDecals, stage)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::render_stages::StageKind;

    fn drawn(look: Look, kind: PartKind) -> Vec<(EntryList, PartKind, PartRole)> {
        draws(look, kind).into_iter().map(|draw| (draw.list, draw.kind, draw.role)).collect()
    }

    #[test]
    fn a_part_draws_where_its_material_says() {
        use EntryList::{Own, Queue, SoftEdge};
        use PartKind::{Opaque, ShadowedTransparent, Transparent, TransparentAsDecal};
        let opaque = |soft_edge| Look::Other(Blending::Opaque { soft_edge });
        assert_eq!(drawn(opaque(false), Opaque), [(Own, Opaque, PartRole::Drawn)]);
        assert_eq!(drawn(opaque(true), Opaque), [(Own, Opaque, PartRole::Drawn), (SoftEdge, Transparent, PartRole::Twin)]);
        assert_eq!(drawn(Look::Other(Blending::AlbedoOnly), Opaque), [(Own, Opaque, PartRole::Drawn)]);
        assert_eq!(drawn(Look::Decal, Transparent), [(Own, Opaque, PartRole::Decal)], "whatever its blend mode");
        assert_eq!(drawn(Look::Hologram, Opaque), [(Own, Transparent, PartRole::Drawn)]);
        assert!(drawn(Look::VolumeFog, Transparent).is_empty());
        for kind in [Opaque, Transparent] {
            assert_eq!(drawn(Look::Other(Blending::OpaqueWithoutFog), kind), [(Own, Transparent, PartRole::Drawn)]);
        }
        let blended = Look::Other(Blending::Blended);
        assert_eq!(drawn(blended, Transparent), [(Own, Transparent, PartRole::Drawn)]);
        for queue in [TransparentAsDecal, ShadowedTransparent] {
            assert_eq!(drawn(blended, queue), [(Queue, queue, PartRole::Drawn)], "only there");
        }
    }

    /// Sapien's draw only reports a missing entry point (S 0x140C29290), so a
    /// part whose shader has neither technique still holds its queue place.
    #[test]
    fn a_queued_part_with_neither_technique_keeps_its_place() {
        let mut notes = Vec::new();
        let held = queue_place(Err("no queue technique".into()), || Err("no own technique".into()), |why| notes.push(why));
        assert_eq!(notes, ["no queue technique", "no own technique"]);
        let mut drawn = 0;
        held.passes(&mut |_, _, _| drawn += 1);
        assert_eq!(drawn, 0, "it draws nothing");
        let again = queue_place(Err(String::new()), || Err(String::new()), |_| {});
        assert_ne!(held.revision(), again.revision(), "each is a material of its own");
    }

    /// With `BLAM_TEST_H4EK` (port of
    /// `shadow_policy_resolution_keeps_a_material_with_no_preview_or_policy_pass`):
    /// Valhalla's vines as an open document, blended, with each shadow policy,
    /// on `forge_lightmap_postprocess`, a screen-only shader with neither an
    /// object pass nor a policy pass. (The vines' tag carries the `Transparent
    /// Shadow Policy` field; the leaves' older layout has none to set.) The part goes to the queue alone and its
    /// material keeps the place there, drawing nothing (S 0x140C29290).
    #[test]
    fn a_queued_material_with_no_object_or_policy_pass_keeps_its_place() {
        use blam_shade::shader_library::{ShaderLibrary, ShaderLibraryConfig};
        use blam_sim::tag_files::{TagKit, test_kits};
        use blam_tags::{OpenTag, OpenTags, TagFieldData, TagFile, TagReferenceData, TagStore, TagVersion};

        use crate::cache::texture_table::TextureTable;
        use crate::main::load_pool::RequestSink;
        use crate::render::render_world::MaterialStores;
        use crate::render_methods::material_build::PassStore;

        const VINES: &str = r"levels\multi\z11_valhalla\materials\valhalla_plant_vines";
        const SCREEN_ONLY: &str = r"shaders\material_shaders\explicit_shaders\lighting\forge_lightmap_postprocess";
        let Some(kit) = test_kits::kit(GameId::Halo4) else { return };
        let policies = [
            ("render as decal (cheap)", TransparentShadowPolicy::RenderAsDecal, PartKind::TransparentAsDecal),
            ("render with material (expensive)", TransparentShadowPolicy::RenderWithMaterial, PartKind::ShadowedTransparent),
        ];
        for (id, (option, policy, kind)) in (1u64..).zip(policies) {
            let mut leaves = TagFile::clone(&kit.tags().raw((b"mat ", VINES)).unwrap_or_else(|why| panic!("{VINES}: {why}")));
            {
                let mut root = leaves.root_mut();
                let shader = TagReferenceData { group_tag_and_name: Some((u32::from_be_bytes(*b"mats"), SCREEN_ONLY.to_owned())) };
                root.field_mut("material shader").expect("its shader").set(TagFieldData::TagReference(shader)).expect("a reference");
                root.field_mut("alpha blend mode").expect("its blend").set_option("alpha_blend").expect("alpha blend");
                root.field_mut("Transparent Shadow Policy").expect("its policy").set_option(option).expect("a policy");
            }
            let open = OpenTags::default();
            let key = kit.tags().key((b"mat ", VINES)).expect("a key");
            open.set(key.clone(), OpenTag { tag: Arc::new(leaves), version: TagVersion::Document { id, revision: 0 } });
            let store = TagStore::new(Arc::clone(kit.store().backend()), kit.store().instances().clone(), open);
            let document = TagKit::new(store, kit.definitions_root().into(), kit.forms().clone());
            let tags = document.tags();
            let stores = MaterialStores {
                shaders: ShaderLibrary::new(ShaderLibraryConfig::default()),
                passes: PassStore::default(),
                textures: TextureTable::new(document),
                anisotropy_level: 1.0,
                sink: RequestSink::none(),
            };
            let session = stores.session(&tags);
            let cx = stores.build(GameId::Halo4, &tags, &session);

            let place = ObjectPlace { list: EntryList::Queue, prt: PrtKind::None, uv: false, ao: None, moves: false };
            let key = SurfaceKey { shader: Some(key), at: MethodPlace::Tag, place: place.number() };
            let shader = keyed_shader(&cx, &key);
            let surface = H4Surface::of(&shader).unwrap_or_else(|| panic!("{option}: the document bakes"));
            assert!(surface.shadow_policy() == policy, "{option}");
            assert_eq!(drawn(Look::of(surface), kind), [(EntryList::Queue, kind, PartRole::Drawn)], "{option}: the queue alone");
            let made = |entries| Gen3Material::new(&cx, &shader, entries, LightKind::Probe, PrtKind::None, SurfaceInputs::default()).is_ok();
            assert!(!made(halo4::object_entries(None, false, false)), "{option}: no object pass");
            assert!(!made(halo4::object_shadow_policy(false, false)), "{option}: no policy pass");
            let entry = H4ModelRules { game: GameId::Halo4 }.material(&cx, &key).unwrap_or_else(|| panic!("{option}: the part keeps its place"));
            let mut passes = 0;
            entry.passes.passes(&mut |_, _, _| passes += 1);
            assert_eq!(passes, 0, "{option}: and draws nothing");
        }
    }

    /// A material is made from the number in its key alone.
    #[test]
    fn a_place_names_its_list_and_its_layout() {
        for list in [EntryList::Own, EntryList::Queue, EntryList::SoftEdge] {
            for prt in [PrtKind::None, PrtKind::Halo2, PrtKind::Linear, PrtKind::Quadratic, PrtKind::Ambient] {
                for (ao, uv) in [
                    (None, false), (None, true),
                    (Some(Halo4Entry::StaticPerPixelAo), true),
                    (Some(Halo4Entry::StaticPerVertexAo), false),
                ] {
                    for moves in [false, true] {
                        let place = ObjectPlace { list, prt, uv, ao, moves };
                        assert_eq!(ObjectPlace::from_number(place.number()), place);
                    }
                }
            }
        }
    }

    #[test]
    fn vertex_ao_uses_the_original_vertex_plus_the_record_offset() {
        let height = 2;
        let mut pixels = vec![0; (AO_WIDTH * height * 4) as usize];
        let end = (AO_WIDTH * 4) as usize;
        pixels[end - 4..end].copy_from_slice(&[1, 2, 3, 4]);
        pixels[end..end + 4].copy_from_slice(&[5, 6, 7, 8]);

        let adjacent = copy_vertex_ao(&pixels, [AO_WIDTH, height], AO_WIDTH - 1, 2, None);
        assert_eq!(&adjacent[..8], &[1, 2, 3, 4, 5, 6, 7, 8]);
        let split = copy_vertex_ao(&pixels, [AO_WIDTH, height], AO_WIDTH - 1, 3, Some(&[1, u32::MAX, 0]));
        assert_eq!(&split[..12], &[5, 6, 7, 8, 0, 0, 0, 0, 1, 2, 3, 4]);
    }

    #[test]
    fn markings_leave_depth_and_stencil_alone() {
        let (_, stage) = object_decal_stage();
        assert_eq!(stage.targets.color, [TargetRef::Frame(TargetId::Albedo), TargetRef::Frame(TargetId::Normal)]);
        assert_eq!((stage.targets.depth, stage.depth_read_only, stage.stencil_reference), (Some(TargetRef::Depth), true, 0x80));
        let StageKind::Draw(draw) = &stage.kind else { panic!("a draw stage") };
        assert_eq!((draw.entry, draw.order), (ALBEDO_DECAL, DrawOrder::AsListed));
    }

    #[test]
    fn markings_draw_after_scenario_decals_and_before_lighting() {
        let mut list = StageList::<Halo4Game>::new();
        let (slot, stage) = object_decal_stage();
        list.push(slot, stage);
        list.push(Halo4Slot::Decals, StageDesc::clear(StageId::DecalsAlbedo));
        list.push(Halo4Slot::StaticLighting, StageDesc::clear(StageId::StaticLighting));
        let order: Vec<_> = list.finish().into_iter().map(|stage| stage.id).collect();
        assert_eq!(order, [StageId::DecalsAlbedo, StageId::ObjectAlbedoDecals, StageId::StaticLighting]);
    }
}
