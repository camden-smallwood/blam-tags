//! Object imposters: the low `imposter_model` that an object's `.model` names,
//! drawn in the model's place in the distance, in Reach, Halo 4 and Halo 2
//! Anniversary's multiplayer.
//!
//! How much of the model and of its stand-in a view shows is one answer,
//! [`ObjectView::choice`] (the games' `compute_lod_and_alpha`: Reach MCC
//! `sub_18024B84C`, Halo 4 M `0x140657DB0`), so an object is never drawn twice
//! or not at all. The geometry is [`ImposterGeometry`]; per region it is the
//! mesh with the number that the **render model's** permutation names, its part
//! 0 alone.
//!
//! # Reach (`c_imposter_renderer::render` MCC `sub_18025AFFC`)
//!
//! Explicit 116 (`explicit\render_imposter`), vertex type 27
//! (`s_object_imposter_vertex`), cull mode 2. With `b` the imposter's byte
//! (`(int)(alpha · 255)`), `sub_18029A73C`:
//! - `b = 255`: the single-pass lighting, right after the instance imposters:
//!   entry `default`, color write 15 (shared surface 16 and the normal), depth
//!   tested and written.
//! - `0 < b < 255`: with the static lighting: entry `albedo`, color write rgb,
//!   alpha blend mode 15 (`src·1 + dst·srcα`). The shader writes
//!   `lit · (1 − a) · shadow mask` with `a = k_ps_imposter_blend_alpha =
//!   1 − b/255`, so `dst = lit·shadow·b/255 + dst·(1 − b/255)`. Depth is
//!   tested, and written too where the model's byte is 0
//!   (`set_z_buffer_mode(model byte ≠ 0)`).
//!
//! Per object (`sub_180299AB4`): the object's lighting, as its model's; the
//! fade byte 255 at bits 0xA0, which passes everywhere (no stipple); the four
//! change colors (`k_ps_imposter_changing_color_0..3`). Then
//! (`sub_180299C64`) `k_ps_imposter_adjustment_constants` = (`brightness
//! adjustment` + 1, 0, 0, 0) and the rigid switch (`node maps` ≤ 1). Rain and
//! exposure come as for the instance imposters (`ImposterWetness`, Sapien
//! `0x140B69A20`).
//!
//! `k_ps_texture_vmf_diffuse` is `rasterizer\diffusetable`. The game also binds
//! the sky's `cloud texture` (`sub_18025AC70`), but no DX11 shader of these
//! reads it: `get_analytical_mask` of `templated\analytical_mask.fx` returns 1
//! outside `SCOPE_LIGHTING`.
//!
//! # Halo 4 (`c_imposter_renderer::render` M `0x1408A2900`)
//!
//! Always in the single-pass lighting, after the instance imposters: cull mode
//! 2, color write 15, depth tested and written, explicit 116
//! (`explicit_shaders\imposters\render_imposter`), vertex type 27, technique
//! `_default`. Per object with a byte above 0
//! (`s_render_type_imposter::render_object` M `0x1408F54E0`): the object's
//! lighting, `rasterizer_stipple_set_fade_byte(255 − byte, 160, 1)`, which is
//! stencil mode 20 at `0xA0 | (255 − byte) >> 4` and keeps the pixels that the
//! model's own stipple leaves, then `k_ps_imposter_adjustment_constants` as in
//! Reach. The pixel stage packs the lit color as RGBk into the albedo, and bit
//! 7 of the stencil has stage 12's composite move it into the light, as for the
//! instance imposters. Halo 4 and Halo 2 Anniversary take the model's own
//! `imposter brightness adjustment` over the tag's (Halo 4 Sapien
//! `0x1406BAB60`, Halo 2 Anniversary Sapien `0x1406B9250`); it is in
//! [`ImposterGeometry::brightness`] already.
//!
//! # The vertex
//!
//! Position in model space (`w` the node number ÷ 255), normal, and the `raw
//! imposter data`: diffuse (`TEXCOORD1`), ambient (2), specular and shininess
//! (3), the change color tints of the diffuse and the specular (4, 5). The game
//! packs the five into UNORM byte dwords (Halo 4 M
//! `0x1404E1450`, which Reach tool's PC branch writes byte for byte; Halo 2
//! Anniversary A `0x1404DDF10`). Here the bytes go up as the floats that UNORM
//! reads them as. The vertex stage finds its matrix by the `node maps`, which
//! name nodes of the render model.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_shade::shader_library::engine_shaders::{EngineShaderId, HALO4_RENDER_IMPOSTER, REACH_RENDER_IMPOSTER, REACH_RENDER_IMPOSTER_ALBEDO};
use blam_shade::uniform_writer::UniformValue;
use blam_sim::models::imposter_models_reach::{ImposterGeometry, ObjectImposterVertex};
use blam_sim::objects::object_definitions::{FarModel, FarModelKind, ModelRegion, ObjectModel};
use blam_sim::objects::object_distances::ObjectLod;
use blam_sim::objects::object_placement::ObjectIndex;
use blam_sim::objects::object_states::ObjectStates;
use blam_sim::render::render_view::View;
use blam_sim::render_methods::render_method_forms::DefaultImage;
use blam_sim::scenario::scenario_lightmap_reach::DIFFUSE_TABLE;
use blam_sim::visibility::visibility_collection::FadeRange;
use blam_tags::game::GameId;
use blam_tags::render_geometry::IndexRange;
use blam_tags_definitions::runtime::TagReference;

use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_stencil_modes::StencilMode;
use crate::rasterizer::rasterizer_stipple_reach::{MODE_FADE, fade_value};
use crate::rasterizer::rasterizer_states::{BlendKey, CullKey, PassState};
use crate::rasterizer::rasterizer_vertex_definitions::{VertexFormat, VertexLayout, attribute};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::{Halo4Slot, ReachSlot};
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, StepContext};
use crate::render::render_instance::{DrawableTags, Instance, InstanceLighting, PartChoice, PickId};
use crate::render::render_layer_filter::Layer;
use crate::render::render_mesh::{MeshDesc, MeshId, MeshPart};
use crate::render::render_object_layer::ObjectView;
use crate::render::render_scene_patch::EditReport;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{
    DrawOrder, DrawOverrides, DrawStage, PassFilter, Read, Select, StageDesc, StageParts, StageView, StippleDraw, TargetRef, TargetSet,
};
use crate::render::render_visibility::{VisibleLevel, VisibleSet};
use crate::render::views::game_views::{Halo4Game, ReachGame};
use crate::render_methods::material_build::MaterialBuild;
use crate::render_methods::render_method_submit::{DrawContext, EntryName, MaterialEntry, MaterialId, MaterialTexture};
use crate::render_methods::shader_pass::{DrawSlots, ShaderPass};
use crate::structures::structure_instance_imposters::{
    IMPOSTER_STENCIL_BITS, IMPOSTER_TAGS, ImposterDraw, ImposterForm, ImposterMode, ImposterRules, fade_byte, single_pass_targets,
};
use crate::structures::structure_instance_imposters_reach::ImposterWetness;

/// In the single-pass lighting.
const WHOLE: EntryName = EntryName("object_imposter");
/// Reach: over the lit picture.
const BLENDED: EntryName = EntryName("object_imposter_blend");

/// The most nodes an Object row holds (`float4 Nodes[70][3]`).
const MOST_NODES: usize = 70;

// -------------------------------------------------------------------- the vertex

/// How a game packs the `raw imposter data` into the vertex's five
/// `byte_vector4d_normalized` dwords (`R8G8B8A8_UNORM`, read as `float4` of the
/// bytes 0..3 ÷ 255). Each color channel is `√max(0, c)`, which the vertex stage
/// squares back, and every byte `(int)(clamp(x, 0, 1) · 255 + 0.5)`; the
/// shininess byte is `clamp(shininess / 100, 0.01, 1)`, which the pixel stage
/// multiplies by 100 again.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ImposterPacking {
    /// Reach too. Diffuse and ambient `(r, g, b, 0)`, specular `(r, g, b,
    /// shininess)`, the change color tints in the tag's `(a, r, g, b)` order
    /// (`halo4_tag_test` M `0x1404E1450`; a flag picks byte 0 or byte 3 for the
    /// first value, and byte 0 is taken as the PC's `[inferred]`: Halo 4's DX11
    /// shader reads `.rgb` with no swizzle).
    Halo4,
    /// Diffuse and ambient `(0, b, g, r)`, specular `(shininess, b, g, r)`, the
    /// tints `(b, g, r, a)` (`halo2a_tag_test` A `0x1404DDF10`, one order only:
    /// the first value in byte 3). Its shader undoes it (`.abgr`; the specular
    /// `.agb`, so its green and blue cross, as in the game).
    Halo2Amp,
}

/// `s_object_imposter_vertex` as fed: semantic, format, offset. Diffuse and
/// ambient are `float3` in the DX11 shader.
const HALO4_ATTRIBUTES: [(&str, VertexFormat, u32); 7] = [
    ("POSITION0", VertexFormat::Float32x4, 0),
    ("NORMAL0", VertexFormat::Float32x3, 16),
    ("TEXCOORD1", VertexFormat::Float32x3, 28),
    ("TEXCOORD2", VertexFormat::Float32x3, 40),
    ("TEXCOORD3", VertexFormat::Float32x4, 52),
    ("TEXCOORD4", VertexFormat::Float32x4, 68),
    ("TEXCOORD5", VertexFormat::Float32x4, 84),
];

/// The same for Halo 2 Anniversary, whose DX11 shader declares all five
/// `float4`.
const HALO2AMP_ATTRIBUTES: [(&str, VertexFormat, u32); 7] = [
    ("POSITION0", VertexFormat::Float32x4, 0),
    ("NORMAL0", VertexFormat::Float32x3, 16),
    ("TEXCOORD1", VertexFormat::Float32x4, 28),
    ("TEXCOORD2", VertexFormat::Float32x4, 44),
    ("TEXCOORD3", VertexFormat::Float32x4, 60),
    ("TEXCOORD4", VertexFormat::Float32x4, 76),
    ("TEXCOORD5", VertexFormat::Float32x4, 92),
];

impl ImposterPacking {
    pub(crate) fn of(game: GameId) -> Self {
        if game == GameId::Halo2Amp { Self::Halo2Amp } else { Self::Halo4 }
    }

    fn attributes(self) -> &'static [(&'static str, VertexFormat, u32); 7] {
        match self {
            Self::Halo4 => &HALO4_ATTRIBUTES,
            Self::Halo2Amp => &HALO2AMP_ATTRIBUTES,
        }
    }

    /// Bytes of one vertex.
    fn stride(self) -> u32 {
        match self {
            Self::Halo4 => 100,
            Self::Halo2Amp => 108,
        }
    }

    pub(crate) fn layout(self) -> VertexLayout {
        VertexLayout {
            stride: self.stride(),
            attributes: self.attributes().iter().map(|&(semantic, format, offset)| attribute(semantic, format, offset)).collect(),
        }
    }

    /// The five dwords of `v` as the shader reads them (bytes 0..3 ÷ 255).
    fn looks(self, v: &ObjectImposterVertex) -> [[f32; 4]; 5] {
        let rgb = |c: [f32; 3]| c.map(|x| unorm(root(x)));
        let shininess = unorm((v.shininess / 100.0).clamp(0.01, 1.0));
        let [d, a, s] = [rgb(v.diffuse), rgb(v.ambient), rgb(v.specular)];
        // The tints as the tag holds them: alpha first.
        let argb = |[r, g, b, alpha]: [f32; 4]| [alpha, r, g, b].map(|x| unorm(root(x)));
        let [cd, cs] = [argb(v.change_diffuse), argb(v.change_specular)];
        match self {
            Self::Halo4 => [[d[0], d[1], d[2], 0.0], [a[0], a[1], a[2], 0.0], [s[0], s[1], s[2], shininess], cd, cs],
            Self::Halo2Amp => {
                let reversed = |x: [f32; 4]| [x[3], x[2], x[1], x[0]];
                [[0.0, d[2], d[1], d[0]], [0.0, a[2], a[1], a[0]], [shininess, s[2], s[1], s[0]], reversed(cd), reversed(cs)]
            }
        }
    }

    fn vertices(self, vertices: &[ObjectImposterVertex]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(vertices.len() * self.stride() as usize);
        for v in vertices {
            let mut put = |x: f32| bytes.extend_from_slice(&x.to_le_bytes());
            let [x, y, z] = v.position;
            for value in [x, y, z, f32::from(v.node) / 255.0] {
                put(value);
            }
            v.normal.iter().for_each(|&c| put(c));
            for (slot, values) in self.looks(v).iter().enumerate() {
                let three = self == Self::Halo4 && slot < 2;
                values[..if three { 3 } else { 4 }].iter().for_each(|&c| put(c));
            }
        }
        bytes
    }
}

/// A `[0, 1]` value as the byte the game writes, read back as UNORM.
fn unorm(x: f32) -> f32 {
    (x.clamp(0.0, 1.0) * 255.0 + 0.5).floor() / 255.0
}

/// The square root that the vertex stage squares back.
fn root(v: f32) -> f32 {
    v.max(0.0).sqrt()
}

// ----------------------------------------------------------------- how they draw

/// How an imposter at byte `far` draws beside its model at byte `near`; `None`:
/// it does not (module doc).
fn mode_of(form: ImposterForm, near: u8, far: u8) -> Option<ImposterMode> {
    match (form, far) {
        (_, 0) => None,
        (ImposterForm::Halo4, _) | (ImposterForm::Reach, 255) => Some(ImposterMode::Whole),
        (ImposterForm::Reach, _) if near != 0 => Some(ImposterMode::Blend),
        (ImposterForm::Reach, _) => Some(ImposterMode::BlendWritesDepth),
    }
}

/// The stencil reference of a stage: Reach's `set_fade_byte(255, 0xA0, 0)`
/// (mode 16 at level 4 passes everywhere); in Halo 4 that of a whole imposter,
/// which the stage's bytes replace.
fn stencil_reference(form: ImposterForm) -> u32 {
    match form {
        ImposterForm::Reach => fade_value(255, IMPOSTER_STENCIL_BITS),
        ImposterForm::Halo4 => IMPOSTER_STENCIL_BITS,
    }
}

/// In the single-pass lighting: back faces culled, depth tested and written,
/// the albedo and the normal written.
fn whole_state(form: ImposterForm) -> PassState {
    let stencil = match form {
        ImposterForm::Reach => StencilMode::Reach(MODE_FADE),
        ImposterForm::Halo4 => StencilMode::Halo4(20),
    };
    PassState {
        depth_write: true,
        cull: CullKey::BACK,
        stencil: stencil.key(),
        write_mask: [wgpu::ColorWrites::ALL.bits() as u8, wgpu::ColorWrites::ALL.bits() as u8, 0, 0],
        ..PassState::default()
    }
}

/// Alpha blend mode 15 (`sub_1802524BC`, `0x3C9444A2`): `src·ONE +
/// dst·SRC_ALPHA`, alpha likewise.
fn blend() -> wgpu::BlendState {
    let component = wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::SrcAlpha,
        operation: wgpu::BlendOperation::Add,
    };
    wgpu::BlendState { color: component, alpha: component }
}

/// Reach, over the lit picture: rgb written, depth tested and only with
/// `writes_depth` written.
fn blended_state(writes_depth: bool) -> PassState {
    PassState {
        blend: [BlendKey::new(Some(blend())), BlendKey::NONE, BlendKey::NONE, BlendKey::NONE],
        depth_write: writes_depth,
        cull: CullKey::BACK,
        stencil: StencilMode::Reach(MODE_FADE).key(),
        write_mask: [wgpu::ColorWrites::COLOR.bits() as u8, 0, 0, 0],
        ..PassState::default()
    }
}

/// The names Reach's draws set, [`write_reach`] in this order. The last is the
/// blended entry's alone.
static REACH_VALUES: [&str; 5] = [
    "k_ps_imposter_changing_color_0",
    "k_ps_imposter_changing_color_1",
    "k_ps_imposter_changing_color_2",
    "k_ps_imposter_changing_color_3",
    "k_ps_imposter_blend_alpha",
];

fn write_reach(blended: bool, draw: &DrawContext<'_>, slots: &mut DrawSlots<'_>) {
    let colors = draw.world.object_of(draw.instance).map_or([[1.0; 3]; 4], |object| object.change_colors);
    for (slot, [r, g, b]) in (0..).zip(colors) {
        slots.set(slot, UniformValue::Vec4([r, g, b, 0.0]));
    }
    if blended {
        let shown = draw.frame.game.reach().map_or(&[][..], |view| view.imposters.objects.as_slice());
        let alpha = shown.binary_search_by_key(&draw.instance, |(slot, _)| *slot).map_or(0.0, |at| shown[at].1.alpha);
        slots.set(4, UniformValue::Vec4([1.0 - f32::from(fade_byte(alpha)) / 255.0; 4]));
    }
}

/// What the passes of one imposter tag say of it.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Look {
    rigid: bool,
    brightness: f32,
}

/// The materials of one [`Look`]; one for each when the first object asks.
struct Materials<'a> {
    cx: &'a MaterialBuild<'a>,
    form: ImposterForm,
    packing: ImposterPacking,
    made: Vec<(Look, Result<Dress, String>)>,
}

#[derive(Debug, Clone, Copy)]
struct Dress {
    whole: MaterialId,
    /// Reach.
    blended: Option<MaterialId>,
}

impl Materials<'_> {
    fn of(&mut self, sink: &mut SceneSink, geometry: &ImposterGeometry) -> Result<Dress, String> {
        let look = Look { rigid: geometry.rigid, brightness: geometry.brightness };
        if let Some((_, made)) = self.made.iter().find(|(made, _)| *made == look) {
            return made.clone();
        }
        let made = self.dress(sink, look);
        self.made.push((look, made.clone()));
        made
    }

    fn dress(&self, sink: &mut SceneSink, look: Look) -> Result<Dress, String> {
        let mut material = |passes: Arc<ShaderPass>| sink.material(MaterialEntry { passes, origin: None, wants_scope_camera: false });
        match self.form {
            ImposterForm::Halo4 => {
                let whole = self.pass(HALO4_RENDER_IMPOSTER, "vs_render_rigid_imposter", look)?.entry(WHOLE).state(whole_state(self.form)).build()?;
                Ok(Dress { whole: material(whole), blended: None })
            }
            ImposterForm::Reach => {
                let whole = self.reach_pass(REACH_RENDER_IMPOSTER, look, false)?.entry(WHOLE).state(whole_state(self.form)).build()?;
                let mask = MaterialTexture::frame(TargetRef::Frame(TargetId::ShadowMask), SamplerState::point_clamp());
                let blended = self
                    .reach_pass(REACH_RENDER_IMPOSTER_ALBEDO, look, true)?
                    .entry(BLENDED)
                    .state(blended_state(false))
                    .texture("shadow_mask_texture", mask)
                    .build()?;
                Ok(Dress { whole: material(whole), blended: Some(material(blended)) })
            }
        }
    }

    fn pass(&self, shader: EngineShaderId, rigid: &'static str, look: Look) -> Result<ShaderPass, String> {
        let pass = ShaderPass::engine(self.cx, shader, 0)?;
        Ok(pass
            .layout(self.packing.layout().id())
            .value(rigid, UniformValue::Bool(look.rigid))
            .value("k_ps_imposter_adjustment_constants", UniformValue::Vec4([look.brightness, 0.0, 0.0, 0.0])))
    }

    fn reach_pass(&self, shader: EngineShaderId, look: Look, blended: bool) -> Result<ShaderPass, String> {
        let table = TagReference { group: Some(u32::from_be_bytes(*b"bitm")), path: DIFFUSE_TABLE.to_owned() };
        let table = self.cx.textures.bitmap(self.cx.tags, Some(&table), DefaultImage::White, TextureKind::D2, SamplerState::LINEAR_CLAMP);
        let names = if blended { &REACH_VALUES[..] } else { &REACH_VALUES[..4] };
        Ok(self.pass(shader, "k_bool_render_rigid_imposter", look)?.texture("k_ps_texture_vmf_diffuse", table).draw_values(
            names,
            Arc::new(move |draw: &DrawContext<'_>, slots: &mut DrawSlots<'_>| write_reach(blended, draw, slots)),
        ))
    }
}

// --------------------------------------------------------------------- the layer

/// One imposter tag in the place of one render model.
#[derive(Debug, Clone)]
struct StandIn {
    geometry: Arc<ImposterGeometry>,
    near: Arc<ObjectModel>,
    /// As the layer's sink counts, while its objects are placed.
    mesh: MeshId,
    /// By the tag's mesh, its part with the whole imposter's material.
    parts: Vec<Option<u16>>,
    /// Reach: how far behind those the same parts with the blended material
    /// are.
    blended: Option<u16>,
}

/// The parts an object's permutations choose.
#[derive(Debug, Clone, Default)]
struct Shown {
    /// What it was worked out from.
    permutations: Arc<[Option<u16>]>,
    whole: Arc<[u16]>,
    blended: Arc<[u16]>,
}

/// An object with an imposter model.
#[derive(Debug, Clone)]
struct Row {
    object: ObjectIndex,
    slot: u32,
    /// Into [`ObjectImposters::models`].
    model: usize,
    shown: Shown,
}

#[derive(Debug, Clone)]
pub(crate) struct EditedImposter {
    row: Row,
    model: StandIn,
}

/// What a shield over an object's imposter has to know of it.
#[derive(Clone, Copy)]
pub(crate) struct ImposterOver<'a> {
    pub slot: u32,
    pub mesh: MeshId,
    pub rigid: bool,
    regions: &'a [ModelRegion],
    parts: &'a [Option<u16>],
}

impl<'a> ImposterOver<'a> {
    fn new(row: &Row, model: &'a StandIn) -> Self {
        Self { slot: row.slot, mesh: model.mesh, rigid: model.geometry.rigid, regions: &model.near.regions, parts: &model.parts }
    }

    /// Every part an object can show: region, permutation, part of the mesh.
    pub fn parts(self) -> impl Iterator<Item = (u8, u16, u16)> + 'a {
        (0..=u8::MAX).zip(self.regions).flat_map(move |(number, region)| {
            (0..=u16::MAX).zip(&region.permutations).filter_map(move |(permutation, _)| Some((number, permutation, part_of(region, permutation, self.parts)?)))
        })
    }
}

/// The games draw a shield over an imposter only where the object's model is
/// gone and the imposter is all there (Halo 4 Sapien `0x140C6EC30`, Halo 2
/// Anniversary Sapien `0x140C6D2F0`).
pub(crate) fn stands_alone(lod: &ObjectLod) -> bool {
    fade_byte(lod.near) == 0 && fade_byte(lod.far) == u8::MAX
}

impl EditedImposter {
    pub(crate) fn over(&self) -> ImposterOver<'_> {
        ImposterOver::new(&self.row, &self.model)
    }

    pub(crate) fn rebase(&mut self, from: SceneBase, to: SceneBase) {
        if let Some(at) = self.row.slot.checked_sub(from.instance) {
            self.row.slot = to.instance + at;
        }
        if let Some(at) = self.model.mesh.0.checked_sub(from.mesh) {
            self.model.mesh.0 = to.mesh + at;
        }
    }
}

pub(crate) struct ImposterBuilder<'a> {
    materials: Materials<'a>,
    models: Vec<StandIn>,
}

impl<'a> ImposterBuilder<'a> {
    pub(crate) fn new(cx: &'a MaterialBuild<'a>) -> Option<Self> {
        let form = ImposterForm::of(cx.game)?;
        let packing = ImposterPacking::of(cx.game);
        Some(Self { materials: Materials { cx, form, packing, made: Vec::new() }, models: Vec::new() })
    }

    pub(crate) fn object(&mut self, sink: &mut SceneSink, states: &ObjectStates, object: ObjectIndex) -> Result<Option<EditedImposter>, String> {
        let objects = states.objects();
        let Some(far) = objects.definition_of(object).and_then(|definition| definition.far_model.as_ref()) else { return Ok(None) };
        let (FarModelKind::Imposter(geometry), Some(near)) = (&far.kind, objects.model_of(object)) else { return Ok(None) };
        let at = self.model(sink, far, geometry, near)?;
        let model = &self.models[at];
        Ok(Some(EditedImposter { row: model.place(sink, object, states, at), model: model.clone() }))
    }

    fn model(&mut self, sink: &mut SceneSink, far: &FarModel, geometry: &Arc<ImposterGeometry>, near: &Arc<ObjectModel>) -> Result<usize, String> {
        if let Some(at) = self.models.iter().position(|model| Arc::ptr_eq(&model.geometry, geometry) && Arc::ptr_eq(&model.near, near)) {
            return Ok(at);
        }
        let dress = self.materials.of(sink, geometry)?;
        let at = self.models.len();
        self.models.push(StandIn::new(sink, self.materials.packing, geometry, &far.model, near, dress));
        Ok(at)
    }
}

/// The object imposters of a level or an object preview: one scene instance for
/// every object with an imposter model, whether it lives or not, so that the
/// imposter of an edited or dead object follows its row.
pub struct ObjectImposters {
    form: ImposterForm,
    rules: ImposterRules,
    /// By instance slot.
    rows: Vec<Row>,
    models: Vec<StandIn>,
    /// Reach.
    wetness: ImposterWetness,
}

impl ObjectImposters {
    pub fn build(cx: &LoadCx<'_>, sink: &mut SceneSink, rules: ImposterRules) -> Result<Option<Self>, LoadError> {
        let Some(form) = ImposterForm::of(rules.game) else { return Ok(None) };
        let objects = cx.states.objects();
        let mut stood_in: Vec<(ObjectIndex, &FarModel, &Arc<ImposterGeometry>, &Arc<ObjectModel>)> = objects
            .iter()
            .filter_map(|(object, _)| {
                let far = objects.definition_of(object)?.far_model.as_ref()?;
                match &far.kind {
                    FarModelKind::Imposter(geometry) => Some((object, far, geometry, objects.model_of(object)?)),
                    FarModelKind::LodRenderModel => None,
                }
            })
            .collect();
        if stood_in.is_empty() && cx.level.is_none() {
            return Ok(None);
        }
        stood_in.sort_by_key(|(object, ..)| *object);

        let Some(mut builder) = ImposterBuilder::new(cx.materials()?) else { return Ok(None) };
        let mut left_out: BTreeMap<String, usize> = BTreeMap::new();
        let mut layer = Self { form, rules, rows: Vec::new(), models: Vec::new(), wetness: ImposterWetness::default() };
        for (object, far, geometry, near) in stood_in {
            match builder.model(sink, far, geometry, near) {
                Ok(model) => layer.rows.push(builder.models[model].place(sink, object, cx.states, model)),
                Err(why) => *left_out.entry(why).or_default() += 1,
            }
        }
        layer.models = builder.models;
        for (why, count) in left_out {
            cx.note(format!("{count} objects without their imposter: {why}"));
        }
        Ok((cx.level.is_some() || !layer.rows.is_empty()).then_some(layer))
    }

    /// The imposter of `object`.
    pub(crate) fn over(&self, object: ObjectIndex) -> Option<ImposterOver<'_>> {
        let row = self.rows.iter().find(|row| row.object == object)?;
        Some(ImposterOver::new(row, &self.models[row.model]))
    }

    /// Called in `GameFrame::visible` after `ObjectView::choose`; adds the
    /// slots it shows to `visible`. Ascending by slot.
    pub fn select(&self, objects: &ObjectView, visible: &mut VisibleLevel) -> Vec<(u32, ImposterDraw)> {
        let mut shown = Vec::new();
        for row in &self.rows {
            let Some(lod) = objects.choice.get(row.object.at()) else { continue };
            if let Some(mode) = mode_of(self.form, fade_byte(lod.near), fade_byte(lod.far)) {
                visible.set.instances.push((row.slot, lod.far));
                shown.push((row.slot, ImposterDraw { alpha: lod.far, mode }));
            }
        }
        shown
    }

    /// What the object of `row` shows of its imposter now.
    fn shown_now(&self, row: &Row, states: &ObjectStates) -> Shown {
        if row.object.at() >= states.len() {
            return row.shown.clone();
        }
        let now = &states.row(row.object).permutations;
        if Arc::ptr_eq(now, &row.shown.permutations) || **now == *row.shown.permutations {
            row.shown.clone()
        } else {
            self.models[row.model].shown(now)
        }
    }

    /// The imposters of `list` that the view shows, with their parts.
    fn drawn(&self, cx: &FrameContext<'_>, list: &[(u32, ImposterDraw)], objects: &ObjectView) -> Vec<Drawn> {
        let shown = list.iter().filter(|(slot, _)| cx.input.shows(cx.world, *slot));
        shown
            .filter_map(|&(slot, draw)| {
                let row = &self.rows[self.rows.binary_search_by_key(&slot, |row| row.slot).ok()?];
                objects.choice.get(row.object.at())?;
                Some(Drawn { slot, draw, shown: self.shown_now(row, cx.world.objects) })
            })
            .collect()
    }

    /// One object for every model, with every part it can show: what the first
    /// picture has to have ready.
    fn warm(&self, mode: ImposterMode) -> Vec<Drawn> {
        let models = self.models.iter().enumerate().filter_map(|(at, model)| Some((self.rows.iter().find(|row| row.model == at)?, model)));
        let mut drawn: Vec<Drawn> = models
            .map(|(row, model)| {
                let every = model.parts.iter().flatten().copied().collect();
                Drawn { slot: row.slot, draw: ImposterDraw { alpha: 1.0, mode }, shown: model.parts_shown(Arc::default(), every) }
            })
            .collect();
        drawn.sort_unstable_by_key(|drawn| drawn.slot);
        drawn
    }

    /// After an edit the objects of the world may show other permutations.
    fn refresh(&mut self, states: &ObjectStates, edit: &EditReport) {
        if edit.moved_only {
            return;
        }
        let retired: BTreeSet<_> = edit.retired.iter().copied().collect();
        self.rows.retain(|row| !retired.contains(&row.slot));
        for (_, slots) in &edit.placed {
            let Some(replacement) = &slots.imposter else { continue };
            let mut row = replacement.row.clone();
            row.model = self.models.iter().position(|model| model.mesh == replacement.model.mesh).unwrap_or_else(|| {
                self.models.push(replacement.model.clone());
                self.models.len() - 1
            });
            self.rows.push(row);
        }
        self.rows.sort_unstable_by_key(|row| row.slot);
        for at in 0..self.rows.len() {
            if edit.objects.binary_search(&self.rows[at].object).is_ok() {
                self.rows[at].shown = self.shown_now(&self.rows[at], states);
            }
        }
    }
}

impl StandIn {
    fn place(&self, sink: &mut SceneSink, object: ObjectIndex, states: &ObjectStates, model: usize) -> Row {
        let state = states.row(object);
        let shown = self.shown(&state.permutations);
        let slot = sink.instance(Instance {
            mesh: self.mesh,
            transform: state.transform,
            lighting: InstanceLighting::None,
            cubemap: None,
            fade: FadeRange::default(),
            cluster: None,
            tags: IMPOSTER_TAGS,
            pick: PickId::object(object.0),
            object: Some(object),
            parts: PartChoice::Some(Arc::clone(&shown.whole)),
            layer: Layer::Imposters,
        });
        Row { object, slot, model, shown }
    }

    fn new(
        sink: &mut SceneSink,
        packing: ImposterPacking,
        geometry: &Arc<ImposterGeometry>,
        far: &ObjectModel,
        near: &Arc<ObjectModel>,
        dress: Dress,
    ) -> Self {
        let mut ranges = Vec::new();
        let mut numbers = Vec::with_capacity(geometry.meshes.len());
        for mesh in &geometry.meshes {
            let range = mesh.as_ref().filter(|range| !range.is_empty());
            numbers.push(range.map(|_| ranges.len() as u16));
            ranges.extend(range.cloned());
        }
        let parts = [Some(dress.whole), dress.blended]
            .into_iter()
            .flatten()
            .flat_map(|material| ranges.iter().map(move |range| MeshPart::new(range.start, range.end - range.start, material)))
            .collect();
        let mesh = MeshDesc::new(
            packing.layout(),
            packing.vertices(&geometry.vertices),
            IndexRange::from(Arc::clone(&geometry.indices)),
            parts,
            geometry.bounds,
        )
        .with_nodes(node_maps(far, near));
        Self {
            geometry: Arc::clone(geometry),
            near: Arc::clone(near),
            mesh: sink.mesh(mesh),
            parts: numbers,
            blended: dress.blended.map(|_| ranges.len() as u16),
        }
    }

    fn shown(&self, permutations: &Arc<[Option<u16>]>) -> Shown {
        self.parts_shown(Arc::clone(permutations), chosen_parts(&self.near.regions, &self.parts, permutations))
    }

    fn parts_shown(&self, permutations: Arc<[Option<u16>]>, whole: Vec<u16>) -> Shown {
        let blended = self.blended.map_or_else(Arc::default, |behind| whole.iter().map(|part| part + behind).collect());
        Shown { permutations, whole: whole.into(), blended }
    }
}

/// For each of the imposter's `node maps`, the node of the render model with
/// that name: whose matrix its vertices follow. The root where there is none.
fn node_maps(far: &ObjectModel, near: &ObjectModel) -> Arc<[u16]> {
    let named = |name: &str| near.nodes.iter().position(|node| node.name.eq_ignore_ascii_case(name));
    let nodes: Vec<u16> = far.nodes.iter().take(MOST_NODES).map(|node| named(&node.name).unwrap_or(0) as u16).collect();
    if nodes.is_empty() { Arc::from([0]) } else { nodes.into() }
}

/// The part of the imposter that a region's permutation draws: that of the mesh
/// with the number of the render model's.
fn part_of(region: &ModelRegion, permutation: u16, parts: &[Option<u16>]) -> Option<u16> {
    let mesh = *region.permutations.get(usize::from(permutation))?.sections.first()?;
    *parts.get(usize::try_from(mesh).ok()?)?
}

/// The parts that `permutations`, by region of the render model, draw: those of
/// the imposter's meshes with the numbers of the render model's. `None` for a
/// region that draws nothing. Ascending, each once.
fn chosen_parts(regions: &[ModelRegion], parts: &[Option<u16>], permutations: &[Option<u16>]) -> Vec<u16> {
    let chosen_part = |(at, region): (usize, &ModelRegion)| {
        part_of(region, permutations.get(at).copied().unwrap_or(Some(0))?, parts)
    };
    let mut chosen: Vec<u16> = regions.iter().enumerate().filter_map(chosen_part).collect();
    chosen.sort_unstable();
    chosen.dedup();
    chosen
}

/// The scene's object numbers are final from the start; the layer's own slots
/// move.
impl LayerOutput for ObjectImposters {
    fn rebase(&mut self, at: SceneBase) {
        for row in &mut self.rows {
            row.slot += at.instance;
        }
        for model in &mut self.models {
            model.mesh.0 += at.mesh;
        }
    }
}

// -------------------------------------------------------------------- the stages

/// An imposter in a stage.
struct Drawn {
    slot: u32,
    draw: ImposterDraw,
    shown: Shown,
}

/// The byte Halo 4 hands the stipple for an imposter of alpha `alpha`: its
/// own byte's complement, inverted (Halo 4 Sapien 0x140C7C980 calls
/// 0x140C7E960 with bits 0xA0, which sets `set_fade_byte(255 − byte, 0xA0, 1)`
/// at 0x140C7EA6B from the object's imposter byte). So the imposter keeps what
/// the model's own stipple leaves while the model fades in, and thins out by
/// itself past the imposter's own `begin`, until its byte is 0.
fn halo4_stipple_byte(alpha: f32) -> u8 {
    255 - fade_byte(alpha)
}

/// The stage of those of `drawn` that go by `mode`. `None`: there are none.
fn stage(view: &View, form: ImposterForm, mode: ImposterMode, drawn: &[Drawn], overrides: Option<Arc<DrawOverrides>>) -> Option<StageDesc> {
    let of_mode = || drawn.iter().filter(move |drawn| drawn.draw.mode == mode);
    of_mode().next()?;
    let mut visible = VisibleSet::default();
    visible.instances.extend(of_mode().map(|drawn| (drawn.slot, drawn.draw.alpha)));
    let whole = mode == ImposterMode::Whole;
    let parts = of_mode().map(|drawn| (drawn.slot, Arc::clone(if whole { &drawn.shown.whole } else { &drawn.shown.blended })));
    let stipple = match form {
        ImposterForm::Reach => None,
        ImposterForm::Halo4 => Some(StippleDraw {
            mode: form.stipple(),
            bytes: of_mode().map(|drawn| (drawn.slot, halo4_stipple_byte(drawn.draw.alpha))).collect(),
        }),
    };
    let draw = DrawStage {
        select: Select { tags: DrawableTags::IMPOSTER, pass: PassFilter::All },
        entry: if whole { WHOLE } else { BLENDED },
        order: DrawOrder::AsListed,
        state_override: (mode == ImposterMode::BlendWritesDepth).then(|| blended_state(true)),
        parts: Some(Arc::new(StageParts(parts.collect()))),
        stipple,
        overrides,
        ..DrawStage::default()
    };
    let (targets, reads) = if whole {
        (single_pass_targets(), Vec::new())
    } else {
        let lit = TargetSet { color: vec![TargetRef::Hdr], depth: Some(TargetRef::Depth), inputs: Vec::new() };
        (lit, vec![(TargetRef::Frame(TargetId::ShadowMask), Read::Material)])
    };
    Some(StageDesc {
        targets,
        reads,
        view: Some(Arc::new(StageView { view: *view, visible: Some(visible), viewport: None })),
        stencil_reference: stencil_reference(form),
        ..StageDesc::draw(StageId::ObjectImposters, draw)
    })
}

/// Reach's three kinds, each where the game draws it.
const REACH_PLACES: [(ReachSlot, ImposterMode); 3] = [
    (ReachSlot::Imposters, ImposterMode::Whole),
    (ReachSlot::StaticLightingFaded, ImposterMode::Blend),
    (ReachSlot::StaticLightingFaded, ImposterMode::BlendWritesDepth),
];

impl FrameFeature<ReachGame> for ObjectImposters {
    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<ReachGame>) {
        let Some(view) = cx.game.reach() else { return };
        let drawn = self.drawn(cx, &view.imposters.objects, &view.objects);
        let wetness = self.wetness.of(self.rules, cx);
        for (slot, mode) in REACH_PLACES {
            if let Some(stage) = stage(&cx.input.view, self.form, mode, &drawn, wetness.clone()) {
                out.push(slot, stage);
            }
        }
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<ReachGame>) {
        for (slot, mode) in REACH_PLACES {
            if let Some(stage) = stage(&cx.input.view, self.form, mode, &self.warm(mode), None) {
                out.push(slot, stage);
            }
        }
    }

    fn edited(&mut self, cx: &StepContext<'_>, edit: &EditReport) {
        self.refresh(cx.world.objects, edit);
    }
}

impl FrameFeature<Halo4Game> for ObjectImposters {
    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        let Some(view) = cx.game.halo4() else { return };
        let drawn = self.drawn(cx, &view.imposters.objects, &view.objects);
        if let Some(stage) = stage(&cx.input.view, self.form, ImposterMode::Whole, &drawn, None) {
            out.push(Halo4Slot::Imposters, stage);
        }
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        if let Some(stage) = stage(&cx.input.view, self.form, ImposterMode::Whole, &self.warm(ImposterMode::Whole), None) {
            out.push(Halo4Slot::Imposters, stage);
        }
    }

    fn edited(&mut self, cx: &StepContext<'_>, edit: &EditReport) {
        self.refresh(cx.world.objects, edit);
    }
}

#[cfg(test)]
mod tests {
    use blam_sim::objects::object_definitions::ModelPermutation;

    use super::*;
    use crate::rasterizer::rasterizer_stencil_modes::fade_reference;
    use crate::render::render_stages::StageKind;

    const DARK: ObjectImposterVertex = ObjectImposterVertex {
        position: [0.0; 3],
        node: 0,
        normal: [0.0, 0.0, 1.0],
        diffuse: [0.0; 3],
        ambient: [0.0; 3],
        specular: [0.0; 3],
        shininess: 0.0,
        change_diffuse: [0.0; 4],
        change_specular: [0.0; 4],
    };

    /// The records lie as the attributes say (position, node in `w`, then the
    /// look's bytes as UNORM reads them: square roots the vertex stage squares
    /// back, the shininess ÷ 100, the tints alpha first); the control: the
    /// tag's color itself is not what is stored.
    #[test]
    fn imposter_records_follow_the_vertex() {
        let v = ObjectImposterVertex {
            position: [1.0, 2.0, 3.0],
            node: 51,
            diffuse: [0.25, 0.04, 0.0],
            ambient: [0.01, 0.0, 0.0],
            specular: [0.09, 0.0, 0.0],
            shininess: 50.0,
            change_diffuse: [0.16, 0.0, 0.0, 1.0],
            ..DARK
        };
        let near = |a: f32, b: f32| (a - b).abs() < 1.0 / 255.0;
        for packing in [ImposterPacking::Halo4, ImposterPacking::Halo2Amp] {
            let bytes = packing.vertices(&[v]);
            assert_eq!(bytes.len(), packing.stride() as usize);
            let f = |at: u32| f32::from_le_bytes(bytes[at as usize..at as usize + 4].try_into().unwrap());
            let at = |semantic: &str| packing.attributes().iter().find(|a| a.0 == semantic).unwrap().2;
            assert_eq!((f(0), f(4), f(8)), (1.0, 2.0, 3.0));
            assert!((f(12) * 255.0 - 51.0).abs() < 1e-3, "the node in w");
            assert_eq!(f(at("NORMAL0") + 8), 1.0);
            // Every value is a byte ÷ 255.
            for k in (at("TEXCOORD1")..packing.stride()).step_by(4) {
                assert!((f(k) * 255.0 - (f(k) * 255.0).round()).abs() < 1e-3, "{packing:?} +{k}: {}", f(k));
            }
            let d = at("TEXCOORD1");
            let s = at("TEXCOORD3");
            let c = at("TEXCOORD4");
            match packing {
                ImposterPacking::Halo4 => {
                    assert!(near(f(d), 0.5) && near(f(d + 4), 0.2) && f(d + 8) == 0.0, "√diffuse (r, g, b)");
                    assert!(near(f(s), 0.3) && near(f(s + 12), 0.5), "√specular, shininess ÷ 100");
                    assert!(near(f(c), 1.0) && near(f(c + 4), 0.4), "tints alpha first");
                }
                ImposterPacking::Halo2Amp => {
                    assert!(f(d) == 0.0 && near(f(d + 8), 0.2) && near(f(d + 12), 0.5), "√diffuse (0, b, g, r)");
                    assert!(near(f(s), 0.5) && near(f(s + 12), 0.3), "shininess ÷ 100, √specular reversed");
                    assert!(near(f(c + 12), 1.0) && near(f(c + 8), 0.4), "tints reversed: (b, g, r, a)");
                }
            }
            assert_ne!(f(d), 0.25, "the control: not stored as is");
            assert_eq!(packing.layout().attributes.len(), 7);
            for &(_, format, offset) in packing.attributes() {
                let size = if matches!(format, VertexFormat::Float32x3) { 12 } else { 16 };
                assert!(offset + size <= packing.stride(), "every attribute ends inside the record");
            }
        }
    }

    /// What each game's vertex stage makes of its own packing is the same lit
    /// material: Halo 4 squares `.rgb`, H2AMP squares `.abgr` (and `.agb` for
    /// the specular, whose green and blue cross as in the game) and reads the
    /// shininess from `.r`. The control: H2AMP's swizzle over Halo 4's records
    /// is not the material.
    #[test]
    fn h2amp_swizzle_undoes_its_packing() {
        let v = ObjectImposterVertex {
            diffuse: [0.36, 0.09, 0.01],
            ambient: [0.04, 0.16, 0.25],
            specular: [0.49, 0.0, 0.81],
            shininess: 64.0,
            change_diffuse: [0.25, 0.5, 0.0, 1.0],
            ..DARK
        };
        let sq = |x: f32| x * x;
        // Halo 4's DX11 stage over its record.
        let h4 = ImposterPacking::Halo4.looks(&v);
        let h4_diffuse = [sq(h4[0][0]), sq(h4[0][1]), sq(h4[0][2])];
        let h4_specular = [sq(h4[2][0]), sq(h4[2][1]), sq(h4[2][2])];
        let h4_change = h4[3].map(sq);
        // H2AMP's: `.abgr` (`.agb`, `.r`).
        let h2a_stage = |r: [[f32; 4]; 5]| {
            let abgr = |x: [f32; 4]| [x[3], x[2], x[1], x[0]].map(sq);
            let diffuse = abgr(r[0]);
            ([diffuse[0], diffuse[1], diffuse[2]], [sq(r[2][3]), sq(r[2][1]), sq(r[2][2])], r[2][0], abgr(r[3]))
        };
        let (diffuse, specular, shininess, change) = h2a_stage(ImposterPacking::Halo2Amp.looks(&v));
        let close = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-6);
        assert!(close(&diffuse, &h4_diffuse), "{diffuse:?} vs {h4_diffuse:?}");
        assert!(close(&change, &h4_change), "{change:?} vs {h4_change:?}");
        assert!((shininess - h4[2][3]).abs() < 1e-6 && (shininess * 100.0 - 64.0).abs() < 0.5);
        assert!(close(&specular, &[h4_specular[0], h4_specular[2], h4_specular[1]]), "{specular:?} vs {h4_specular:?}");
        assert!(h4_diffuse[0] > 0.35 && h4_diffuse[2] < 0.02, "the diffuse is the tag's (squared back)");
        let (wrong, ..) = h2a_stage(h4);
        assert!(!close(&wrong, &h4_diffuse), "{wrong:?}");
    }

    /// The pass a byte picks (Reach `sub_18029A73C`): none at 0, the single pass
    /// whole, blended between, its depth written once the model's byte is 0.
    /// Halo 4 has the one pass.
    #[test]
    fn the_imposter_byte_picks_its_pass() {
        let reach = |far, near| mode_of(ImposterForm::Reach, near, far);
        assert_eq!(reach(0, 255), None);
        assert_eq!(reach(255, 255), Some(ImposterMode::Whole));
        assert_eq!(reach(254, 9), Some(ImposterMode::Blend));
        assert_eq!(reach(1, 0), Some(ImposterMode::BlendWritesDepth));
        assert_eq!(mode_of(ImposterForm::Halo4, 255, 0), None);
        assert_eq!(mode_of(ImposterForm::Halo4, 0, 1), Some(ImposterMode::Whole));
        assert_eq!(stencil_reference(ImposterForm::Reach), 0xA4, "mode 16 at level 4 with bits 0xA0");
        assert!(blended_state(true).depth_write && !blended_state(false).depth_write);
    }

    /// Halo 4 draws an imposter by its own alpha's complement (Sapien
    /// 0x140C7EA6B): whole at alpha 1 (nibble 0 passes over any pattern
    /// value), nothing but the top value at alpha 0's edge (nibble 15), bit 7
    /// always stamped.
    #[test]
    fn imposter_references_complement_the_model() {
        let reference = |alpha: f32| fade_reference(ImposterForm::Halo4.stipple(), halo4_stipple_byte(alpha), IMPOSTER_STENCIL_BITS);
        assert_eq!(reference(1.0), Some(stencil_reference(ImposterForm::Halo4)));
        assert_eq!(reference(0.0), Some(0xAF));
        assert_eq!(reference(0.5), Some(0xA0 | ((255 - 127) >> 4)));
        let mode = whole_state(ImposterForm::Halo4).stencil.state();
        assert_eq!((mode.read_mask, mode.write_mask), (0x0F, 0xF0));
    }

    /// A region draws the imposter's mesh with the render model's number.
    #[test]
    fn permutations_choose_the_parts() {
        let permutation = |mesh: i16| ModelPermutation { name: String::new(), sections: vec![mesh] };
        let region = |meshes: &[i16]| ModelRegion { name: String::new(), permutations: meshes.iter().copied().map(permutation).collect() };
        let regions = [region(&[0, 1]), region(&[3, -1]), region(&[2])];
        // Mesh 2 has no triangles.
        let parts = [Some(0), Some(1), None, Some(2)];
        assert_eq!(chosen_parts(&regions, &parts, &[Some(1), Some(0), Some(0)]), [1, 2]);
        assert!(chosen_parts(&regions, &parts, &[None, Some(1), Some(0)]).is_empty(), "nothing, mesh -1, and an empty mesh");
        assert_eq!(chosen_parts(&regions, &parts, &[]), [0, 2], "the first of each region it knows nothing of");
    }

    fn layer(form: ImposterForm, objects: &[u32]) -> ObjectImposters {
        let rows = (0..).zip(objects).map(|(slot, &object)| Row { object: ObjectIndex(object), slot, model: 0, shown: Shown::default() });
        let game = GameId::HaloReach;
        let rules = ImposterRules { game, per_piece: false, exposure_stops: true, wetness: true, lod_modifier: 1.0, hidden_groups: 0 };
        ObjectImposters { form, rules, rows: rows.collect(), models: Vec::new(), wetness: ImposterWetness::default() }
    }

    /// The object's own answer decides, and the slots move with the layer.
    #[test]
    fn an_imposter_shows_by_its_objects_choice() {
        let lod = |near, far| ObjectLod { near, far, shadow: 1.0, level: 0, detail: [1.0; 2] };
        let mut view = ObjectView::default();
        view.choice = vec![lod(1.0, 0.0), lod(1.0, 0.5), lod(0.0, 1.0)].into();
        let empty = || VisibleLevel { set: VisibleSet::default(), clusters: Vec::new(), start: None, outside: false, overflowed: false, walk: None };
        // Object 7 is past the table.
        let mut layer = layer(ImposterForm::Reach, &[0, 1, 2, 7]);
        layer.rebase(SceneBase { mesh: 5, material: 6, instance: 100 });
        let mut visible = empty();
        let shown = layer.select(&view, &mut visible);
        let draw = |alpha, mode| ImposterDraw { alpha, mode };
        assert_eq!(shown, [(101, draw(0.5, ImposterMode::Blend)), (102, draw(1.0, ImposterMode::Whole))]);
        assert_eq!(visible.set.instances, [(101, 0.5), (102, 1.0)]);
    }

    /// Between the model and the whole imposter no shield is drawn.
    #[test]
    fn a_shield_covers_an_imposter_that_stands_alone() {
        let lod = |near: u8, far: u8| ObjectLod { near: f32::from(near) / 255.0, far: f32::from(far) / 255.0, shadow: 1.0, level: 0, detail: [1.0; 2] };
        assert!(stands_alone(&lod(0, 255)));
        assert!(!stands_alone(&lod(1, 255)));
        assert!(!stands_alone(&lod(0, 254)));
        assert!(!stands_alone(&lod(255, 0)));
    }

    /// A Halo 4 object imposter follows its object through the walk: an object
    /// the walk reached none of its clusters for keeps the whole choice that
    /// `ObjectView::choose` starts every object with, so its imposter is left
    /// out; the reached one past its imposter distance draws whole. Which
    /// clusters reach an object: `an_object_is_in_every_cluster_its_sphere_reaches`.
    #[test]
    fn object_imposters_follow_the_walks_clusters() {
        let unreached = ObjectLod { near: 1.0, far: 0.0, shadow: 1.0, level: 0, detail: [1.0; 2] };
        let reached_far = ObjectLod { near: 0.0, far: 1.0, ..unreached };
        let mut view = ObjectView::default();
        view.choice = vec![unreached, reached_far].into();
        let layer = layer(ImposterForm::Halo4, &[0, 1]);
        let mut visible = VisibleLevel { set: VisibleSet::default(), clusters: Vec::new(), start: None, outside: false, overflowed: false, walk: None };
        let shown = layer.select(&view, &mut visible);
        assert_eq!(shown, [(1, ImposterDraw { alpha: 1.0, mode: ImposterMode::Whole })]);
        assert_eq!(visible.set.instances, [(1, 1.0)]);
    }

    /// With the Reach kit: `generator_x_large` (its `.model` names an
    /// imposter, policy `default`) loads its `impo` and hands its model over
    /// as the camera backs away. Close by only the model is drawn; the
    /// imposter never draws whole beside the model, and while it blends in
    /// the model stays whole (`default` keeps the model until the imposter is
    /// complete, the rule of `the_policy_hands_the_model_over`); farther on
    /// the imposter alone is drawn, and its passes draw without an error.
    /// Past the begin fade distance the imposter fades out with the whole
    /// object (its alpha is the hand-over's times the object's, Sapien
    /// `compute_lod_and_alpha` 0x140AE6EF0): there it falls and the model
    /// stays gone, so only a rising imposter is one blending in.
    #[test]
    fn kit_generator_hands_its_model_to_its_imposter() {
        use crate::harness::world_shot::WorldShot;
        use crate::render::render_layer_filter::Layer;
        use blam_sim::camera::flying_camera::FlyingCamera;
        use blam_sim::game::game_rules::GameRules;
        use blam_sim::structures::cluster_partitions::engine_point;

        let game = GameId::HaloReach;
        let path = r"objects\props\human\unsc\generator_x_large\generator_x_large";
        let Some(mut shot) = WorldShot::object(game, (b"mach", path)) else { return };
        let world = &shot.preview.world;
        let imposters: Vec<u32> = world.instances.iter().filter(|(_, row)| row.layer == Layer::Imposters).map(|(slot, _)| slot).collect();
        let models: Vec<u32> = world.instances.iter().filter(|(_, row)| row.layer == Layer::Objects && row.object.is_some()).map(|(slot, _)| slot).collect();
        assert!(!imposters.is_empty(), "the generator's imposter is placed");
        assert!(!models.is_empty(), "the generator's model is placed");
        let bounds = world.assets.bounds;
        let center: [f32; 3] = std::array::from_fn(|axis| 0.5 * (bounds.min[axis] + bounds.max[axis]));
        let radius = (0..3).map(|axis| bounds.max[axis] - bounds.min[axis]).fold(0.0_f32, f32::max);
        let input_at = |shot: &WorldShot, distance: f32| {
            let camera = FlyingCamera { position: engine_point([center[0] - distance, center[1], center[2]]), yaw: 0.0, pitch: 0.0, ..FlyingCamera::default() };
            shot.input(camera.view(GameRules::of(Some(game)).camera, [640, 360]))
        };

        let mut distance = radius.max(1.0) * 2.0;
        let mut first = None;
        let mut handed_over = None;
        let mut blended = false;
        let mut previous = 0.0_f32;
        while distance < 5000.0 {
            let frame = shot.frame(&input_at(&shot, distance));
            let fade_of = |slots: &[u32]| frame.visible.set.instances.iter().filter(|(slot, _)| slots.contains(slot)).map(|&(_, fade)| fade).fold(0.0_f32, f32::max);
            let (model, imposter) = (fade_of(&models), fade_of(&imposters));
            let seen = (model, imposter);
            first.get_or_insert(seen);
            assert!(!(imposter >= 1.0 && model > 0.0), "at {distance}: the imposter is whole beside the model: {seen:?}");
            if imposter > previous && imposter < 1.0 {
                assert_eq!(model, 1.0, "at {distance}: the model stays whole while the imposter blends in: {seen:?}");
                blended = true;
            }
            if handed_over.is_some() {
                assert_eq!(model, 0.0, "at {distance}: the model does not come back once handed over: {seen:?}");
                assert!(imposter <= previous, "at {distance}: past the hand-over the imposter only fades out with the object: {seen:?}, before {previous}");
            }
            if imposter > 0.0 && model == 0.0 && handed_over.is_none() {
                handed_over = Some(distance);
            }
            previous = imposter;
            distance *= 1.03;
        }
        let first = first.expect("one view at least");
        assert!(first.0 > 0.0 && first.1 == 0.0, "close by only the model: {first:?}");
        let far = handed_over.expect("the model hands over to its imposter in the distance");
        assert!(blended, "the imposter blends in over the model before the hand-over at {far}");
        let picture = shot.draw(&input_at(&shot, far * 1.03));
        assert_eq!(picture.stats.pipelines_failed, 0, "the imposter's passes: {:?}", picture.stats.errors);
        assert!(picture.stats.errors.is_empty(), "{:?}", picture.stats.errors);
    }

    const GORE_VALLEY: &str = r"levels\multi\ca_gore_valley\ca_gore_valley";

    /// The object imposter slots the frame's imposter stages draw, with their alphas.
    fn imposter_stage_slots(frame: &crate::render::views::render_view_frame::ViewFrame) -> Vec<(u32, f32)> {
        frame
            .stages
            .stages
            .iter()
            .filter(|stage| stage.id == StageId::ObjectImposters)
            .filter_map(|stage| stage.view.as_ref()?.visible.as_ref())
            .flat_map(|visible| visible.instances.iter().copied())
            .collect()
    }

    /// Up to `count` of a Halo 4 level's object imposters, each with an input
    /// from which it draws whole and its model is gone, and one nearer from
    /// which only the model draws. The camera backs away from the object's
    /// model along a slanted line.
    fn far_imposters(
        shot: &mut crate::harness::world_shot::WorldShot,
        count: usize,
    ) -> Vec<(u32, crate::render::views::render_view_frame::ViewInput, crate::render::views::render_view_frame::ViewInput)> {
        use crate::render::render_layer_filter::Layer;
        use blam_sim::camera::flying_camera::FlyingCamera;
        use blam_sim::game::game_rules::GameRules;
        use blam_sim::structures::cluster_partitions::engine_point;

        let world = &shot.preview.world;
        let game = world.assets.game.expect("a game");
        let mut rows: Vec<(u32, Vec<u32>)> = world
            .instances
            .iter()
            .filter(|(_, row)| row.layer == Layer::Imposters && row.tags.intersects(DrawableTags::IMPOSTER))
            .filter_map(|(slot, row)| {
                let object = row.object?;
                let models: Vec<u32> = world.instances.iter().filter(|(_, model)| model.layer == Layer::Objects && model.object == Some(object)).map(|(at, _)| at).collect();
                (!models.is_empty()).then_some((slot, models))
            })
            .collect();
        let step = (rows.len() / count.max(1)).max(1);
        rows = rows.into_iter().step_by(step).collect();
        let mut found = Vec::new();
        for (imposter, models) in rows {
            let sphere = shot.preview.world.instances.sphere(models[0]);
            let direction = [-0.55_f32, -0.35, 0.76];
            let length = direction.iter().map(|d| d * d).sum::<f32>().sqrt();
            let input_at = |shot: &crate::harness::world_shot::WorldShot, distance: f32| {
                let eye: [f32; 3] = std::array::from_fn(|k| sphere.center[k] + direction[k] / length * (distance + sphere.radius));
                let to: [f32; 3] = std::array::from_fn(|k| sphere.center[k] - eye[k]);
                let yaw = to[1].atan2(to[0]);
                let pitch = to[2].atan2((to[0] * to[0] + to[1] * to[1]).sqrt());
                let camera = FlyingCamera { position: engine_point(eye), yaw, pitch, ..FlyingCamera::default() };
                shot.input(camera.view(GameRules::of(Some(game)).camera, [640, 360]))
            };
            let mut near = None;
            let mut distance = 1.0_f32;
            while distance < 3000.0 {
                let input = input_at(&*shot, distance);
                let frame = shot.frame(&input);
                let model = frame.visible.set.instances.iter().any(|(slot, _)| models.contains(slot));
                let whole = imposter_stage_slots(&frame).iter().any(|&(slot, alpha)| slot == imposter && alpha >= 1.0);
                if model && !whole && near.is_none() {
                    near = Some(input);
                } else if whole && !model {
                    if let Some(near) = near.take() {
                        found.push((imposter, input, near));
                    }
                    break;
                }
                distance *= 1.05;
            }
            if found.len() == count {
                break;
            }
        }
        found
    }

    /// With `BLAM_TEST_H4EK` and a GPU: `ca_gore_valley`'s objects whose
    /// `.model` keeps its imposter draw it past the imposter distance, and it
    /// changes the picture: the frame differs from the frame without the
    /// object imposter stage. Controls: the stage with nothing visible equals
    /// the frame without it (4 px at most), and nearer the same object shows
    /// its model and no imposter.
    #[test]
    fn gore_valley_object_imposters_change_the_picture() {
        use crate::harness::gates::compare;
        use crate::harness::world_shot::WorldShot;
        use crate::render::render_stages::StageView;

        let Some(mut shot) = WorldShot::level(GameId::Halo4, GORE_VALLEY, None) else { return };
        let found = far_imposters(&mut shot, 6);
        assert!(!found.is_empty(), "ca_gore_valley hands no object over to its imposter");
        let mut best = 0;
        for (imposter, far, near) in found {
            assert!(!imposter_stage_slots(&shot.frame(&near)).iter().any(|(slot, _)| *slot == imposter), "control: near, no imposter");
            let with = shot.draw(&far);
            let bare = shot.draw_changed(&far, |frame| frame.stages.stages.retain(|stage| stage.id != StageId::ObjectImposters));
            let empty = shot.draw_changed(&far, |frame| {
                for stage in frame.stages.stages.iter_mut().filter(|stage| stage.id == StageId::ObjectImposters) {
                    stage.view = stage.view.as_ref().map(|view| Arc::new(StageView { view: view.view, visible: Some(VisibleSet::default()), viewport: view.viewport }));
                }
            });
            let agreed = compare(&empty.ldr, &bare.ldr, 1.0 / 255.0).differing;
            assert!(agreed <= 4, "an empty object imposter stage changed the picture ({agreed} px)");
            best = best.max(compare(&with.ldr, &bare.ldr, 1.0 / 255.0).differing);
        }
        assert!(best >= 50, "no camera saw an object imposter change the picture (best {best} px)");
    }

    /// With `BLAM_TEST_H4EK`: an object's imposter goes with its object when the
    /// editor hides the object's type, and comes back with it.
    #[test]
    fn a_stand_in_goes_with_its_object() {
        use crate::harness::world_shot::WorldShot;
        use blam_sim::objects::object_placement::ObjectType;

        let Some(mut shot) = WorldShot::level(GameId::Halo4, GORE_VALLEY, None) else { return };
        let found = far_imposters(&mut shot, 1);
        let Some((imposter, mut far, _)) = found.into_iter().next() else { panic!("ca_gore_valley hands no object over to its imposter") };
        let drawn = |shot: &mut WorldShot, input: &crate::render::views::render_view_frame::ViewInput| imposter_stage_slots(&shot.frame(input)).iter().any(|(slot, _)| *slot == imposter);
        assert!(drawn(&mut shot, &far), "the imposter draws");
        far.hidden = ObjectType::creation_order(GameId::Halo4).into();
        assert!(!drawn(&mut shot, &far), "the imposter of a hidden object still draws");
        far.hidden = Default::default();
        assert!(drawn(&mut shot, &far), "the imposter did not come back with its object");
    }

    #[test]
    fn rebuilding_an_imposter_retires_its_old_row_and_installs_its_rebased_mesh() {
        use crate::render::render_object_layer::ObjectSlots;
        use crate::render::render_picking::stacked_test_scene;

        let world = stacked_test_scene();
        let mut layer = layer(ImposterForm::Reach, &[0]);
        let geometry = Arc::new(ImposterGeometry {
            tag: TagReference { group: None, path: "imposter".into() },
            vertices: Arc::default(),
            indices: Arc::default(),
            meshes: Vec::new(),
            bounds: Default::default(),
            rigid: true,
            brightness: 1.0,
        });
        let model = StandIn { geometry, near: Arc::default(), mesh: MeshId(2), parts: Vec::new(), blended: None };
        let row = Row { object: ObjectIndex(0), slot: 3, model: 0, shown: Shown::default() };
        let mut replacement = EditedImposter { row, model };
        replacement.rebase(SceneBase { mesh: 2, instance: 3, ..SceneBase::default() }, SceneBase { mesh: 9, instance: 12, ..SceneBase::default() });
        let slots = ObjectSlots { imposter: Some(replacement), ..ObjectSlots::default() };
        layer.refresh(&world.objects, &EditReport { retired: vec![0], placed: vec![(ObjectIndex(0), slots)], ..EditReport::default() });
        assert_eq!(layer.rows.len(), 1);
        assert_eq!(layer.rows[0].slot, 12);
        assert_eq!(layer.models[layer.rows[0].model].mesh, MeshId(9));
    }

    /// Each stage lists only its own mode with that mode's parts; Halo 4 gives
    /// every imposter the complement of its own byte, so one fades out past its
    /// own `begin` where its model is gone (slot 5) rather than popping.
    #[test]
    fn a_stage_draws_one_mode() {
        let parts = |whole: u16, blended: u16| Shown { whole: Arc::from([whole]), blended: Arc::from([blended]), ..Shown::default() };
        let drawn = |slot, alpha, mode| Drawn { slot, draw: ImposterDraw { alpha, mode }, shown: parts(1, 9) };
        let view = View::default();
        let opened = |stage: Option<StageDesc>| {
            let stage = stage.expect("something shows");
            let StageKind::Draw(draw) = stage.kind else { panic!("a draw") };
            (stage.targets, stage.reads, draw)
        };

        let reach = [drawn(3, 1.0, ImposterMode::Whole), drawn(4, 0.5, ImposterMode::Blend)];
        let (targets, reads, draw) = opened(stage(&view, ImposterForm::Reach, ImposterMode::Whole, &reach, None));
        assert_eq!((targets.color.len(), reads.len()), (2, 0));
        assert_eq!(draw.parts.map(|parts| parts.0.clone()), Some(vec![(3, Arc::from([1]))]));
        assert!(draw.stipple.is_none());
        let (targets, reads, draw) = opened(stage(&view, ImposterForm::Reach, ImposterMode::Blend, &reach, None));
        assert_eq!((targets.color, reads.len()), (vec![TargetRef::Hdr], 1));
        assert_eq!(draw.parts.map(|parts| parts.0.clone()), Some(vec![(4, Arc::from([9]))]));
        assert!(stage(&view, ImposterForm::Reach, ImposterMode::BlendWritesDepth, &reach, None).is_none());

        let halo4 = [drawn(3, 1.0, ImposterMode::Whole), drawn(4, 0.5, ImposterMode::Whole), drawn(5, 0.25, ImposterMode::Whole)];
        let (_, _, draw) = opened(stage(&view, ImposterForm::Halo4, ImposterMode::Whole, &halo4, None));
        assert_eq!(draw.stipple.map(|stipple| stipple.bytes.to_vec()), Some(vec![(3, 0), (4, 128), (5, 192)]));
    }
}
