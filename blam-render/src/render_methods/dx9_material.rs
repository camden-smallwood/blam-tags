//! Immutable material plans for the DX9 shader families.

use std::ops::Range;
use std::sync::{Arc, LazyLock};

use blam_shade::interface::{BlockLifetime, TextureKind, UniformBlock, UniformMember};
use blam_shade::shader_library::{Halo1Vertex, Halo2Vertex, PassRequest, ShaderFile, TranslatedPass};
use blam_shade::uniform_writer::{UniformValue, UniformWriter};
use blam_sim::objects::object_functions::names::{FunctionName, FunctionsAt};
use blam_sim::objects::object_states::ObjectLight;
use blam_sim::render::parameter_animation::{AnimationOwner, Dx9Animation, PassAnimation, PassVisibility, animated_vector};
use blam_sim::render::render_active_camo_halo1::{CeActiveCamo, CeUnitCamo};
use blam_sim::render::render_blend_dx9::{Dx9Blend, Dx9BlendEquation, Dx9BlendFactor};
use blam_sim::render::render_fog_halo1::{Halo1ViewFog, read_fog_maps};
use blam_sim::render::render_globals_dx9::DX9_TEXTURE_ROWS;
use blam_sim::render::render_layers_dx9::Dx9Layer;
use blam_sim::render::render_objects_static_lighting_halo1::{DEFAULT_OBJECT_LIGHTING, RenderLighting};
use blam_sim::render::render_objects_static_lighting_halo2::Halo2RenderLighting;
use blam_sim::render::render_view::{mat_row, View};
use blam_sim::render_methods::halo1_shader::{Halo1EnvironmentShader, Halo1ModelShader, Halo1Shader};
use blam_sim::render_methods::material_rules::{ConstantPrecision, MaterialRules};
use blam_sim::render_methods::render_method_definitions_halo2::{Dx9Pass, H2Extern, H2ExternInputs, H2HudValues, H2ShaderLighting, Halo2ShaderLevel, extern_value};
use blam_sim::render_methods::render_method_forms::{BitmapUse, DefaultImage, ExternTexture};
use blam_sim::render_methods::surface_shader::SurfaceShader;
use blam_tags::bitmap::BitmapHeader;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use blam_tags::math::real_math::BoundingSphere;
use blam_tags::render_geometry::vertex_layout::{LevelVertexLayout, VertexStream};

use crate::cache::texture_table::TextureTable;
use crate::rasterizer::rasterizer_dynamic_buffer::BindingWriter;
use crate::rasterizer::rasterizer_sampler_state_cache::{Filter, SamplerState};
use crate::rasterizer::rasterizer_states::{BlendKey, CompareKey, CullKey, DepthBiasKey, PassState, VertexLayoutId};
use crate::rasterizer::rasterizer_vertex_definitions::{VertexLayout, screen_quad_layout};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_instance::InstanceLighting;
use crate::render::render_mesh::{MeshId, StreamDesc, layout_id_with};
use crate::render::render_object_model::PrtKind;
use crate::render::render_objects_halo2;
use crate::decorators::decorators_halo2::view_constant_rows;
use crate::render::render_water_halo2::carried_bumpenv;
use crate::render::views::game_views::Halo2View;
use crate::render::render_world::{WorldKind, WorldRef};
use crate::render::render_stages::{CopyWhen, OverrideValue, TargetRef};
use crate::render::render_structure::LightKind;
use crate::render_methods::engine_rows::{light_texture, view_texture};
use crate::render_methods::gen3_material::{MaterialChange, TextureSlotPlan};
use crate::render_methods::material_build::{MaterialBuild, SurfaceInputs, fault_text, request_ahead};
use crate::render_methods::render_method_submit::{
    DrawContext, EntryFacts, EntryName, MaterialPasses, MaterialSort, MaterialTexture, ObjectRows, PassRef, Sharing, SortLayer, ViewVariant,
    VertexKind, next_revision,
};
use crate::render_methods::render_method_submit_dx9::{
    ALWAYS, DX9_TINT_REGISTERS, Dx9Address, Dx9Compare, Dx9Cull, Dx9Depth, Dx9DepthBias, Dx9DrawPass, Dx9DrawTexture, Dx9Target, Dx9TextureSource,
};
use crate::render_methods::render_method_submit_halo1::{self as ce, halo1_passes};
use crate::render_methods::render_method_submit_halo2::{FRAME_COPY_TARGET, TEXACCUM_TARGET, WATER_REFRACTION_TARGET, fill_template, halo2_passes, screen_effect_pass, sky_passes, vertex_for, water_grid_pass};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dx9Place {
    Structure,
    Object,
    Sky,
    Decal,
    Effect,
    Hud,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dx9Part {
    pub permutation: i16,
    pub turn: u16,
    pub light: LightKind,
    pub prt: PrtKind,
    pub layout: Option<VertexLayoutId>,
    pub classification: Option<u8>,
    pub plane: [f32; 3],
}

impl Default for Dx9Part {
    fn default() -> Self {
        Self {
            permutation: 0, turn: 0, light: LightKind::None, prt: PrtKind::None,
            layout: None, classification: None, plane: [0.0; 3],
        }
    }
}

/// Which vertex stage a Halo 2 pass gets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VertexChoice {
    /// The pass's vertex shader, fed by the renderer's names for what its
    /// registers hold.
    Surface,
    /// The shader with its bank of registers. The water grid's vertices are
    /// the grid's, which the shader places through the registers
    /// `render_water` fills (`decorator_bank`); a surface's are in the world.
    Bank,
}

impl VertexChoice {
    fn of(self, vertex: Halo2Vertex, classification: Option<u8>) -> Halo2Vertex {
        match (self, vertex) {
            (Self::Bank, Halo2Vertex::Translated(ShaderFile::Tag { name, .. })) => Halo2Vertex::Decorator(format!("{name}[{}]", classification.unwrap_or(0))),
            (_, vertex) => vertex,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dx9Receives {
    pub layers: u32,
    pub lights: bool,
    pub shadows: bool,
}

/// The Halo CE device's carried DX9 state. A view's frame store owns one per
/// world and advances it in submission order, after visibility is known.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CeCarryState {
    pub vertex_c15_c25: [[f32; 4]; 11],
    pub stage0_max_lod: Option<u8>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CeCarryWrites {
    /// `None` means a register was not written. A write of zero is retained.
    pub vertex_c15_c25: [Option<[f32; 4]>; 11],
    pub stage0_max_lod: Option<u8>,
}

impl CeCarryWrites {
    /// The transforms of a transparent group's maps, `rows` from c13 on. The
    /// group's draw (MCC Sapien `0x753E10`) uploads the lights first, so the
    /// rows from c15 on lie over the point lights.
    pub(super) fn maps(&mut self, rows: &[[f32; 4]]) {
        for (register, &value) in self.vertex_c15_c25.iter_mut().zip(rows.iter().skip(2)) {
            *register = Some(value);
        }
    }
}

impl CeCarryState {
    pub fn apply(&mut self, writes: CeCarryWrites) {
        for (held, written) in self.vertex_c15_c25.iter_mut().zip(writes.vertex_c15_c25) {
            if let Some(value) = written {
                *held = value;
            }
        }
        if let Some(max) = writes.stage0_max_lod {
            self.stage0_max_lod = Some(max);
        }
    }

    pub fn stage0_sampler(self, mut sampler: SamplerState) -> SamplerState {
        if let Some(max) = self.stage0_max_lod {
            sampler.lod[1] = Some(max);
        }
        sampler
    }

    pub(crate) fn same_bits(self, other: Self) -> bool {
        self.stage0_max_lod == other.stage0_max_lod
            && self.vertex_c15_c25.map(|row| row.map(f32::to_bits)) == other.vertex_c15_c25.map(|row| row.map(f32::to_bits))
    }
}

/// Snapshot names used by FRAME to supply the material with the carried state
/// visible at its place in the actual draw order.
pub const CE_CARRIED_VERTEX: &str = "ce_vertex_c15_c25";
pub const CE_CARRIED_MAX_LOD: &str = "ce_stage0_max_lod";
/// The optional c13..c16 upload by CE structure lightmap submission.
pub const CE_LIGHTMAP_VERTEX: &str = "ce_lightmap_c13_c16";
pub const CE_POINT_ROWS: &str = "u_ce_point";

/// State conversion shared by both games. The differences are per stage.
#[derive(Clone, Copy, Debug)]
pub struct Dx9Rules {
    pub depth_bias: fn(offset: f32, slope: f32) -> DepthBiasKey,
    pub address: fn(&Dx9DrawTexture) -> [Dx9Address; 3],
    pub anisotropy: fn(&Dx9DrawTexture) -> u16,
}

impl Dx9Rules {
    pub const HALO1: Self = Self { depth_bias, address: ce_address, anisotropy };
    pub const HALO2: Self = Self { depth_bias, address: h2_address, anisotropy };
}

fn depth_bias(offset: f32, slope: f32) -> DepthBiasKey {
    // MCC CE and H2 cut toward zero after scaling to a 24-bit depth step.
    DepthBiasKey::new((-(offset * 16_777_215.0)) as i32, 0.0 - slope)
}

fn ce_address(texture: &Dx9DrawTexture) -> [Dx9Address; 3] {
    h2_address(texture)
}

fn h2_address(texture: &Dx9DrawTexture) -> [Dx9Address; 3] {
    texture.address.unwrap_or_else(|| {
        let mode = match &texture.source {
            Dx9TextureSource::Normalization | Dx9TextureSource::FrameCopy | Dx9TextureSource::WaterRefraction | Dx9TextureSource::Texaccum
            | Dx9TextureSource::Falloff | Dx9TextureSource::Gel
            | Dx9TextureSource::Bitmap { bitmap: BitmapUse::Empty(_), .. }
            | Dx9TextureSource::Bitmap { bitmap: BitmapUse::Extern(ExternTexture::LightmapIntensity | ExternTexture::WaterReflection), .. } => Dx9Address::Clamp,
            Dx9TextureSource::Bitmap { .. } | Dx9TextureSource::Frames { .. } => Dx9Address::Wrap,
        };
        [mode; 3]
    })
}

fn anisotropy(texture: &Dx9DrawTexture) -> u16 {
    if texture.filter == Filter::Anisotropic { texture.anisotropy.max(1) } else { 1 }
}

pub(super) fn sampler(rules: &Dx9Rules, texture: &Dx9DrawTexture) -> SamplerState {
    let address = if texture.kind == TextureKind::Cube { [Dx9Address::Clamp; 3] } else { (rules.address)(texture) };
    let mut address = address.map(|mode| match mode {
        Dx9Address::Wrap => wgpu::AddressMode::Repeat,
        Dx9Address::Mirror => wgpu::AddressMode::MirrorRepeat,
        Dx9Address::Clamp => wgpu::AddressMode::ClampToEdge,
    });
    let mut border = None;
    if texture.kind != TextureKind::Cube && let Some((axes, argb)) = texture.halo2_border {
        for (axis, uses_border) in address.iter_mut().zip(axes) {
            if uses_border {
                *axis = wgpu::AddressMode::ClampToBorder;
            }
        }
        let [a, r, g, b] = argb.to_be_bytes();
        border = Some([r, g, b, a].map(|byte| f32::from(byte) / 255.0));
    }
    SamplerState {
        address,
        border,
        filter: texture.filter,
        anisotropy: (rules.anisotropy)(texture),
        ..SamplerState::wrap()
    }
}

fn blend_factor(factor: Dx9BlendFactor) -> wgpu::BlendFactor {
    use wgpu::BlendFactor as W;
    match factor {
        Dx9BlendFactor::Zero => W::Zero,
        Dx9BlendFactor::One => W::One,
        Dx9BlendFactor::SrcColor => W::Src,
        Dx9BlendFactor::OneMinusSrcColor => W::OneMinusSrc,
        Dx9BlendFactor::SrcAlpha => W::SrcAlpha,
        Dx9BlendFactor::OneMinusSrcAlpha => W::OneMinusSrcAlpha,
        Dx9BlendFactor::DstColor => W::Dst,
        Dx9BlendFactor::OneMinusDstColor => W::OneMinusDst,
        Dx9BlendFactor::DstAlpha => W::DstAlpha,
        Dx9BlendFactor::OneMinusDstAlpha => W::OneMinusDstAlpha,
        Dx9BlendFactor::SrcAlphaSaturate => W::SrcAlphaSaturated,
        Dx9BlendFactor::ConstantColor | Dx9BlendFactor::ConstantAlpha => W::Constant,
        Dx9BlendFactor::OneMinusConstantColor | Dx9BlendFactor::OneMinusConstantAlpha => W::OneMinusConstant,
    }
}

pub(crate) fn blend_state(blend: Option<Dx9Blend>) -> (BlendKey, Option<[f64; 4]>) {
    let Some(blend) = blend else { return (BlendKey::NONE, None) };
    let operation = match blend.equation {
        Dx9BlendEquation::Add => wgpu::BlendOperation::Add,
        Dx9BlendEquation::Subtract => wgpu::BlendOperation::Subtract,
        Dx9BlendEquation::ReverseSubtract => wgpu::BlendOperation::ReverseSubtract,
        Dx9BlendEquation::Min => wgpu::BlendOperation::Min,
        Dx9BlendEquation::Max => wgpu::BlendOperation::Max,
    };
    let factors = [blend.source, blend.destination];
    let [src_factor, dst_factor] = if matches!(operation, wgpu::BlendOperation::Min | wgpu::BlendOperation::Max) {
        [wgpu::BlendFactor::One; 2]
    } else {
        factors.map(blend_factor)
    };
    let component = wgpu::BlendComponent { src_factor, dst_factor, operation };
    let [a, r, g, b] = blend.constant.map(|lane| f64::from(lane) / 255.0);
    let constant = factors.iter().any(|factor| matches!(factor, Dx9BlendFactor::ConstantAlpha | Dx9BlendFactor::OneMinusConstantAlpha));
    let value = [src_factor, dst_factor].iter().any(|factor| matches!(factor, wgpu::BlendFactor::Constant | wgpu::BlendFactor::OneMinusConstant));
    (BlendKey::new(Some(wgpu::BlendState { color: component, alpha: component })), value.then_some(if constant { [a; 4] } else { [r, g, b, a] }))
}

fn reversed_compare(compare: Dx9Compare) -> wgpu::CompareFunction {
    use wgpu::CompareFunction as W;
    match compare {
        Dx9Compare::Never => W::Never,
        Dx9Compare::Less => W::Greater,
        Dx9Compare::Equal => W::Equal,
        Dx9Compare::LessOrEqual => W::GreaterEqual,
        Dx9Compare::Greater => W::Less,
        Dx9Compare::NotEqual => W::NotEqual,
        Dx9Compare::GreaterOrEqual => W::LessEqual,
        Dx9Compare::Always => W::Always,
    }
}

fn pass_state(draw: &Dx9DrawPass, rules: &Dx9Rules, place: Dx9Place) -> (PassState, Option<[f64; 4]>) {
    let cull = match (draw.cull, place, &draw.request) {
        (Dx9Cull::Back, Dx9Place::Structure, PassRequest::Halo1 { .. }) => Dx9Cull::Front,
        (Dx9Cull::Front, Dx9Place::Structure, PassRequest::Halo1 { .. }) => Dx9Cull::Back,
        (cull, _, _) => cull,
    };
    state(rules, draw.blend, draw.channels, cull, draw.depth, draw.depth_bias)
}

fn state(
    rules: &Dx9Rules, blend: Option<Dx9Blend>, channels: [bool; 4], cull: Dx9Cull, depth: Dx9Depth, bias: Dx9DepthBias,
) -> (PassState, Option<[f64; 4]>) {
    let (blend, constant) = blend_state(blend);
    let mask = channels.into_iter().enumerate().fold(0, |mask, (lane, yes)| mask | (u8::from(yes) << lane));
    let cull = match cull {
        Dx9Cull::None => CullKey::NONE,
        Dx9Cull::Frame | Dx9Cull::Back => CullKey::BACK,
        Dx9Cull::Front => CullKey::FRONT,
    };
    let state = PassState {
        blend: [blend; 4],
        depth_compare: CompareKey::new(depth.compare.map_or(wgpu::CompareFunction::Always, reversed_compare)),
        depth_write: depth.compare.is_some() && depth.write,
        bias: (rules.depth_bias)(bias.offset, bias.slope_scale),
        cull,
        write_mask: [mask, 0, 0, 0],
        ..PassState::default()
    };
    (state, constant)
}

impl PassState {
    pub fn dx9(pass: &Dx9Pass, rules: &Dx9Rules, _vertex: VertexKind) -> Self {
        use crate::render_methods::render_method_submit_halo2::channel_mask;
        state(rules, pass.blend, channel_mask(pass), pass.cull, pass.depth, pass.depth_bias).0
    }
}

pub fn layer_entry(layer: Dx9Layer) -> EntryName {
    use Dx9Layer as L;
    EntryName(match layer {
        L::Texaccum => "h2 texaccum",
        L::LightAlbedo => "h2 light albedo",
        L::Lightmap | L::LightmapPerPixel | L::LightmapPerVertex => "h2 lightmap",
        L::ObjectLightmap => "h2 object lightmap",
        L::Prt => "h2 prt",
        L::Environment => "h2 environment",
        L::Decal => "h2 decal layer",
        L::SelfIllumination => "h2 self-illumination",
        L::Overlay => "h2 overlay",
        L::LightDiffuse => "h2 light diffuse",
        L::LightDiffuseHigh => "h2 light diffuse high",
        L::LightDiffuseLow => "h2 light diffuse low",
        L::LightDiffuseVeryLow => "h2 light diffuse very low",
        L::LightGel => "h2 light gel",
        L::LightFrustum => "h2 light frustum",
        L::GelMask => "h2 gel mask",
        L::LightSpecular => "h2 light specular",
        L::Hologram => "h2 hologram",
        L::ActiveCamo => "h2 active camo",
        L::FogPlanar => "h2 fog layer",
        L::FogAtmosphericOnly => "h2 fog layer 1",
        L::FogPlanarOnly => "h2 fog layer 2",
        L::WaterEdgeBlend => "h2 water edge blend",
        L::Transparent => "h2 transparent",
        L::Bloom => "h2 selfibloomination",
        L::ShadowCaster => "h2 shadow caster",
        L::ShadowMask => "h2 shadow mask",
        L::ShadowApply => "h2 shadow apply",
    })
}

pub struct Dx9Material {
    revision: u64,
    shader: SurfaceShader,
    inputs: SurfaceInputs,
    place: Dx9Place,
    part: Dx9Part,
    entries: Box<[Dx9PassPlan]>,
    sort: MaterialSort,
    receives: Dx9Receives,
}

pub struct Dx9PassPlan {
    pub entry: EntryName,
    pub layer: Dx9Layer,
    pub pass: PassRef,
    pub facts: EntryFacts,
    pub pixels: Range<f32>,
    pub distance: Range<f32>,
    visible: Option<Arc<dyn PassVisibility>>,
    description: Dx9DrawPass,
    fixed: Box<[u8]>,
    rows: Box<[Row]>,
    textures: Box<[TextureSlotPlan]>,
    stand_ins: Box<[Option<MaterialTexture>]>,
    texture_animations: Box<[Dx9Animation]>,
    blend_constant: Option<[f64; 4]>,
    vertex: VertexKind,
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct Row {
    pub(super) member: UniformMember,
    source: Dx9Source,
    pub(super) lifetime: BlockLifetime,
}

#[derive(Debug, Clone, PartialEq)]
enum Dx9Source {
    Fixed([f32; 4]),
    Register { register: u32, base: [f32; 4], changes: Box<[RegisterChange]> },
    TextureRows,
    TextureRow(usize),
    /// One of the pass's `Vn10` to `Vn15`, from 0.
    Tint(usize),
    /// c21 to c25 of a `water` shader's section (MCC Sapien `0x812340`).
    WaterRows,
    /// Halo 2's view constants c4 to c7, from 0.
    H2ViewRow(usize),
    /// Halo CE's c4 and c5, from 0 ([`ce_eye_rows`]).
    CeEyeRow(usize),
    LightDirect,
    LightIndirect,
    CeLight,
    CePoint,
    H2Fog,
    H2SecondaryFog,
    FogVertex,
    FogVertexRegister(usize),
    FogPixel(usize),
    FogScreenPixel,
    ViewProjection(usize),
    Object,
    Center,
    Nodes,
    PrtClusters,
    PrtDirection,
    CeLightRegister(usize),
}

#[derive(Debug, Clone, PartialEq)]
enum RegisterChange {
    Animated(usize, Vec<Dx9Animation>),
    CeAnimation,
    Eye,
    Color { lane: usize, color: usize },
    Camo(usize),
    Extern(usize, H2Extern),
    CarriedBump(u8),
    WaterSection(u8),
    WaterTint,
    WaterFog,
    WaterRippleBias,
    CeSkyFog,
    ModelFog(usize),
    Glow(usize),
    ReceiverColor,
    ReceiverSpecular,
}

impl Dx9Material {
    pub fn new(cx: &MaterialBuild<'_>, shader: &SurfaceShader, place: Dx9Place, inputs: SurfaceInputs) -> Result<Arc<Self>, String> {
        Self::for_part(cx, shader, place, Dx9Part::default(), inputs)
    }

    pub fn for_part(cx: &MaterialBuild<'_>, shader: &SurfaceShader, place: Dx9Place, part: Dx9Part, inputs: SurfaceInputs) -> Result<Arc<Self>, String> {
        let material = Arc::new(Self::build(cx, shader, place, part, inputs)?);
        request_ahead(cx.sink, &*material);
        Ok(material)
    }

    /// A streamed effect supplies its own vertex bindings before preloading.
    pub(crate) fn for_stream(cx: &MaterialBuild<'_>, shader: &SurfaceShader, part: Dx9Part) -> Result<Arc<Self>, String> {
        Self::build(cx, shader, Dx9Place::Effect, part, SurfaceInputs::default()).map(Arc::new)
    }

    /// `render_water` submits its indirect pass directly with implementation 0.
    /// It uses the rigid vertex classification but has no structure lightmap.
    pub(crate) fn for_water_grid(
        cx: &MaterialBuild<'_>, shader: &SurfaceShader, form: &Dx9Pass, layout: VertexLayoutId,
    ) -> Result<Arc<Self>, String> {
        let place = Dx9Place::Structure;
        let part = Dx9Part { layout: Some(layout), classification: Some(1), ..Dx9Part::default() };
        let description = water_grid_pass(form);
        Self::from_descriptions(cx, shader, place, part, SurfaceInputs::default(), [description], VertexChoice::Bank).map(Arc::new)
    }

    /// One pass of a screen effect, for vertices in clip space.
    pub(crate) fn for_screen_effect(
        cx: &MaterialBuild<'_>, shader: &SurfaceShader, form: &Dx9Pass, layout: VertexLayoutId,
    ) -> Result<Arc<Self>, String> {
        let part = Dx9Part { layout: Some(layout), ..Dx9Part::default() };
        let description = screen_effect_pass(form);
        let material = Self::from_descriptions(cx, shader, Dx9Place::Effect, part, SurfaceInputs::default(), [description], VertexChoice::Surface)?;
        request_ahead(cx.sink, &material);
        Ok(Arc::new(material))
    }

    pub fn turns(shader: &SurfaceShader, place: Dx9Place, part: &Dx9Part) -> u16 {
        descriptions(shader, place, part).iter().map(|(turn, _)| turn.saturating_add(1)).max().unwrap_or(0)
    }

    pub fn receives(&self) -> Dx9Receives {
        self.receives
    }

    pub(crate) fn uses_texture_role(&self, entry: EntryName, role: ExternTexture) -> bool {
        self.plan(entry).is_some_and(|plan| {
            plan.textures.iter().any(|texture| matches!(texture, TextureSlotPlan::Extern(found, _) if *found == role))
        })
    }

    pub(crate) fn texture_rows_for(&self, entry: EntryName, draw: &DrawContext<'_>) -> Option<[[f32; 4]; DX9_TEXTURE_ROWS]> {
        let plan = self.plan(entry)?;
        Some(Moment::new(self, draw, false).texture_rows(&plan.description))
    }

    pub fn again(&self, cx: &MaterialBuild<'_>, shader: &SurfaceShader) -> Result<(Arc<Self>, MaterialChange), String> {
        let made = Self::build(cx, shader, self.place, self.part, self.inputs.clone())?;
        let change = if made.sort != self.sort {
            MaterialChange::Sorting
        } else if made.entries.len() != self.entries.len()
            || made.entries.iter().zip(&self.entries).any(|(a, b)| a.entry != b.entry || a.pass != b.pass || a.pixels != b.pixels || a.distance != b.distance)
        {
            MaterialChange::Passes
        } else if made.entries.iter().zip(&self.entries).any(|(a, b)| !same_textures(a, b)) {
            MaterialChange::Textures
        } else if !same_shader(shader, &self.shader)
            || made.entries.iter().zip(&self.entries).any(|(a, b)| a.fixed != b.fixed || a.rows != b.rows || a.facts != b.facts)
        {
            MaterialChange::Values
        } else {
            MaterialChange::None
        };
        let made = Arc::new(made);
        request_ahead(cx.sink, &*made);
        Ok((made, change))
    }

    fn build(cx: &MaterialBuild<'_>, shader: &SurfaceShader, place: Dx9Place, part: Dx9Part, inputs: SurfaceInputs) -> Result<Self, String> {
        let selected = descriptions(shader, place, &part).into_iter()
            .filter_map(|(turn, description)| (turn == part.turn).then_some(description));
        Self::from_descriptions(cx, shader, place, part, inputs, selected, VertexChoice::Surface)
    }

    fn from_descriptions(
        cx: &MaterialBuild<'_>, shader: &SurfaceShader, place: Dx9Place, part: Dx9Part, inputs: SurfaceInputs,
        descriptions: impl IntoIterator<Item = Dx9DrawPass>, choice: VertexChoice,
    ) -> Result<Self, String> {
        let (rules, receives) = match shader {
            SurfaceShader::Halo1(shader) => {
                let environment = matches!(&**shader, Halo1Shader::Environment(_));
                (Dx9Rules::HALO1, Dx9Receives { layers: 0, lights: environment, shadows: environment })
            }
            SurfaceShader::Halo2(shader) => (Dx9Rules::HALO2, Dx9Receives {
                layers: shader.available_layers,
                lights: shader.levels.iter().any(|level| [Dx9Layer::LightDiffuse, Dx9Layer::LightGel, Dx9Layer::LightSpecular].iter().any(|layer| !level.layers[*layer as usize].is_empty())),
                shadows: shader.available_layers & (1 << 11) != 0,
            }),
            SurfaceShader::Failed { why, .. } => return Err(why.to_string()),
            SurfaceShader::Method(_) | SurfaceShader::Material(_) => return Err("not a DX9 shader".to_owned()),
        };
        let mut sort = shader.sort();
        let mut entries = Vec::new();
        let mut faults = Vec::new();
        for mut description in descriptions {
            if description.entry == ce::TRANSPARENT_WATER {
                sort.layer = u8::from(matches!(shader, SurfaceShader::Halo1(shader) if matches!(&**shader, Halo1Shader::Water(_))));
            }
            let vertex = vertex_kind(place, &part);
            match (&description.template, &mut description.request) {
                (Some(template), PassRequest::Halo2 { vertex: stage, og_xbox_mip_slots, .. }) => {
                    let selected = choice.of(vertex_for(template, place, vertex, part.classification), part.classification);
                    *stage = if place == Dx9Place::Sky { selected.at_far_plane() } else { selected };
                    *og_xbox_mip_slots = crate::render_methods::render_method_submit_halo2::og_xbox_mip_slots(template, cx.tags);
                    if matches!(choice, VertexChoice::Bank) {
                        // `render_water` sets the same bias on the waves'
                        // sampler whatever their bitmap says (0x811FB5).
                        *og_xbox_mip_slots |= 1;
                    }
                }
                (_, PassRequest::Halo1 { vertex: stage, .. }) => *stage = stage.for_mesh(vertex != VertexKind::World),
                _ => {}
            }
            ce_extras(cx, &mut description);
            let translated = match cx.shaders.pass(&description.request) {
                Ok(translated) => translated,
                Err(fault) => {
                    faults.push(fault_text(&fault));
                    continue;
                }
            };
            if let Err(why) = fill_template(&mut description, &translated, cx.tags) {
                faults.push(why);
                continue;
            }
            description.water_section = matches!(shader, SurfaceShader::Halo2(shader) if shader.water());
            entries.push(Dx9PassPlan::build(cx, description, &translated, place, &part, rules, &inputs));
        }
        if entries.iter().all(|plan| ce_fog_screen(plan.entry)) && !faults.is_empty() {
            return Err(faults.join("; "));
        }
        for fault in faults {
            cx.tags.note(fault);
        }
        Ok(Self {
            revision: next_revision(), shader: shader.clone(), inputs, place, part, entries: entries.into_boxed_slice(),
            sort: MaterialSort { layer: SortLayer(sort.layer), offset: sort.offset }, receives,
        })
    }

    /// Registers this submitted pass writes into CE's live bank. The caller
    /// first discards empty/hidden draws, advances this state, then makes the
    /// resulting snapshot available to binding.
    pub fn ce_carry_writes(&self, entry: EntryName, draw: &DrawContext<'_>) -> CeCarryWrites {
        let Some(plan) = self.plan(entry) else { return CeCarryWrites::default() };
        let SurfaceShader::Halo1(_) = &self.shader else { return CeCarryWrites::default() };
        let mut writes = CeCarryWrites { stage0_max_lod: self.ce_reflection_cap(plan), ..CeCarryWrites::default() };
        // Structure lightmap and specular uploads start at c13, so only the
        // tail overlaps. A late reflection writes c10..c12 and cannot erase it.
        let partial = if entry == ce::LIGHTMAP {
            override_rows(draw, CE_LIGHTMAP_VERTEX)
        } else if matches!(entry, CE_SPECULAR | CE_SPOT_SPECULAR) {
            override_rows(draw, "ce_light_rows")
        } else {
            None
        };
        if let Some(partial) = partial {
            for (register, value) in writes.vertex_c15_c25.iter_mut().zip(partial.iter().skip(2).take(3)) {
                *register = Some(*value);
            }
        }
        // The no-queue structure decal branch never calls the full upload.
        let model = self.place == Dx9Place::Object && entry == ce::OPAQUE;
        let queued = matches!(entry, ce::TRANSPARENT | ce::TRANSPARENT_WATER | ce::MIRROR_GLASS);
        if (model || queued) && plan.description.channels.iter().any(|enabled| *enabled) {
            let moment = Moment::new(self, draw, true);
            for (register, value) in writes.vertex_c15_c25[..6].iter_mut().zip(moment.point_rows()) {
                *register = Some(value);
            }
            // c21 to c25 in the order the model upload writes them (0x4C2690).
            let light = moment.ce_lighting();
            let light = override_rows(draw, "u_ce_light").unwrap_or(&light);
            for (register, &value) in writes.vertex_c15_c25[6..].iter_mut().zip(light) {
                *register = Some(value);
            }
        }
        // A group drawn at once uploads no lights, but its maps all the same.
        let maps = usize::from(plan.description.map_registers);
        if maps > 0 && (queued || matches!(entry, ce::IMMEDIATE | ce::DECAL)) && plan.description.channels.iter().any(|enabled| *enabled) {
            let rows = Moment::new(self, draw, true).texture_rows(&plan.description);
            writes.maps(&rows[..maps.min(rows.len())]);
        }
        writes
    }

    fn ce_reflection_cap(&self, plan: &Dx9PassPlan) -> Option<u8> {
        let SurfaceShader::Halo1(shader) = &self.shader else { return None };
        let Halo1Shader::Water(water) = &**shader else { return None };
        // The base and depth-only passes return before the setter in
        // 0x623200, and the reflection only resets the bias afterward.
        ce_water_reflection(&plan.description).then(|| water.ripple_levels.min(4).saturating_sub(1))
    }
}

fn ce_water_reflection(pass: &Dx9DrawPass) -> bool {
    matches!(&pass.request, PassRequest::Halo1 { file, .. } if file.ends_with("transparent_water_reflection.psh"))
}

fn same_shader(left: &SurfaceShader, right: &SurfaceShader) -> bool {
    match (left, right) {
        (SurfaceShader::Halo1(a), SurfaceShader::Halo1(b)) => a == b,
        (SurfaceShader::Halo2(a), SurfaceShader::Halo2(b)) => a == b,
        _ => false,
    }
}

fn same_textures(left: &Dx9PassPlan, right: &Dx9PassPlan) -> bool {
    let same = |a: &MaterialTexture, b: &MaterialTexture| a.key == b.key && a.sampler == b.sampler;
    left.textures.len() == right.textures.len() && left.textures.iter().zip(&right.textures).all(|(a, b)| match (a, b) {
        (TextureSlotPlan::Own(a), TextureSlotPlan::Own(b)) => same(a, b),
        (TextureSlotPlan::Extern(a, sa), TextureSlotPlan::Extern(b, sb)) => a == b && sa == sb,
        (TextureSlotPlan::Frames { images: a, .. }, TextureSlotPlan::Frames { images: b, .. }) => a.len() == b.len() && a.iter().zip(&**b).all(|(a, b)| same(a, b)),
        _ => false,
    }) && left.stand_ins.iter().zip(&right.stand_ins).all(|(a, b)| match (a, b) {
        (Some(a), Some(b)) => same(a, b),
        (None, None) => true,
        (Some(_), None) | (None, Some(_)) => false,
    })
}

pub(crate) fn descriptions(shader: &SurfaceShader, place: Dx9Place, part: &Dx9Part) -> Vec<(u16, Dx9DrawPass)> {
    let have_lightmap = part.light == LightKind::PerPixel;
    let levels = match shader {
        SurfaceShader::Halo1(shader) => {
            let mut passes = halo1_passes(shader, part.permutation, place);
            if place == Dx9Place::Structure && let Halo1Shader::Environment(wall) = &**shader {
                passes.extend(ce_receiver_passes(wall, part.permutation));
            }
            vec![(ALWAYS, passes)]
        }
        SurfaceShader::Halo2(shader) if place == Dx9Place::Sky => {
            vec![(ALWAYS, shader.levels.first().map_or_else(Vec::new, sky_passes))]
        }
        SurfaceShader::Halo2(shader) => shader.levels.iter().enumerate().map(|(at, level)| {
            let below = shader.levels.get(at + 1).map_or(0.0, |next| next.max_pixels);
            let mut passes = halo2_passes(level, place);
            if place == Dx9Place::Hud {
                passes.retain(|draw| draw.template.as_ref().is_some_and(|pass| pass.place == 0 && pass.implementation == 0));
                passes.truncate(1);
            } else {
                add_h2_entry_variants(&mut passes, place);
            }
            (below..level.max_pixels, passes)
        }).collect(),
        SurfaceShader::Method(_) | SurfaceShader::Material(_) | SurfaceShader::Failed { .. } => return Vec::new(),
    };
    // Every entry has its own sequence of turns. A LOD owns its interval and
    // its own turns, so a stage can skip a different pipeline before binding.
    let mut counts: Vec<(EntryName, u16)> = Vec::new();
    let mut all = Vec::new();
    for (pixels, passes) in levels {
        for mut pass in passes {
            if pass.lightmap.is_some_and(|wanted| wanted != have_lightmap) || !uses_layer(shader, place, part, pass.layer) {
                continue;
            }
            pass.pixels = pixels.clone();
            let entry = pass.entry;
            let slot = counts.iter().position(|(known, _)| *known == entry).unwrap_or_else(|| {
                counts.push((entry, 0));
                counts.len() - 1
            });
            let counter = &mut counts[slot].1;
            let turn = *counter;
            *counter = turn.saturating_add(1);
            all.push((turn, pass));
        }
    }
    all
}

fn add_h2_entry_variants(passes: &mut Vec<Dx9DrawPass>, place: Dx9Place) {
    use crate::render::views::render_player_view_halo2::entries;

    let mut variants = Vec::new();
    for pass in passes.iter_mut() {
        if place == Dx9Place::Object {
            if pass.layer == Dx9Layer::LightmapPerVertex {
                // Baked scenery uses implementation 1 of the lightmap pass,
                // submitted in the same stage as other objects.
                pass.entry = entries::OBJECT_LIGHTMAP;
            }
            let entry = match pass.layer {
                Dx9Layer::ObjectLightmap => Some(entries::LIGHTMAP_SHADOWED),
                Dx9Layer::Prt => Some(entries::PRT_SHADOWED),
                _ => None,
            };
            if let Some(entry) = entry {
                variants.push(Dx9DrawPass { entry, ..pass.clone() });
            }
            if let Some(entry) = entries::hologram_group_entry(pass.entry).filter(|entry| *entry != pass.entry) {
                variants.push(Dx9DrawPass { entry, ..pass.clone() });
            }
            if let Some(entry) = entries::camouflage_group_entry(pass.entry) {
                variants.push(Dx9DrawPass { entry, ..pass.clone() });
            }
            let light_pass = match pass.layer {
                Dx9Layer::LightDiffuse => Some(0),
                Dx9Layer::LightSpecular => Some(1),
                _ => None,
            };
            if let Some(light_pass) = light_pass {
                for entry in entries::DEFAULT_LIGHT_ENTRIES.map(|light| light[light_pass])
                    .into_iter().chain([entries::DEFAULT_KEY_OUTSIDE_SHADOW[light_pass]])
                {
                    variants.push(Dx9DrawPass { entry, ..pass.clone() });
                }
            }
        }
    }
    passes.extend(variants);
}

const CE_DIFFUSE: EntryName = EntryName("ce dynamic light diffuse");
const CE_SPECULAR: EntryName = EntryName("ce dynamic light specular");
const CE_SPOT_SPECULAR: EntryName = EntryName("ce dynamic light spot specular");
const CE_SHADOW: EntryName = EntryName("ce shadow receive");

fn ce_receiver_passes(wall: &Halo1EnvironmentShader, permutation: i16) -> [Dx9DrawPass; 4] {
    let image = u32::try_from(permutation).unwrap_or(0);
    let bump = || Dx9DrawTexture::of(0, TextureKind::D2, Dx9TextureSource::Bitmap { bitmap: wall.bump_map.bitmap.clone(), image });
    let gel = |slot| Dx9DrawTexture::of(slot, TextureKind::Cube, Dx9TextureSource::Gel);
    let falloff = |slot| Dx9DrawTexture::of(slot, TextureKind::D3, Dx9TextureSource::Falloff);
    let normalize = |slot| Dx9DrawTexture::of(slot, TextureKind::Cube, Dx9TextureSource::Normalization);
    let make = |entry, layer, vs: &str, ps: &str, function: &str, source, destination| {
        let request = PassRequest::Halo1 {
            vertex: Halo1Vertex::Kit(vs.to_owned()), file: ps.to_owned(), entry: function.to_owned(), alpha_reference: None,
        };
        let mut draw = Dx9DrawPass::new(entry, layer, request, Dx9Depth { compare: Some(Dx9Compare::Equal), write: false });
        // CULLMODE 3, as the walls draw the same triangles: the diffuse
        // lights 0x621A8A, the shadows 0x682F41, the specular lights
        // 0x683785. The other face would fail the equal depth everywhere.
        draw.cull = Dx9Cull::Back;
        draw.channels = [true, true, true, entry == CE_SHADOW];
        draw.blend = Some(Dx9Blend { source, destination, equation: Dx9BlendEquation::Add, constant: [0; 4] });
        let scale = wall.bump_map.scale;
        draw.texture_rows[0] = [scale, scale, 1.0, 1.0];
        draw.texture_rows[1] = [1.0, 0.0, 0.0, 0.0];
        draw.texture_rows[2] = [0.0, 1.0, 0.0, 0.0];
        draw.base_scroll = Some(wall.scroll);
        draw
    };
    use Dx9BlendFactor as B;
    let mut diffuse = make(CE_DIFFUSE, Dx9Layer::LightDiffuse, "environment_diffuse_light.vsh", "env_diffuse_lights.psh", "main", B::One, B::One);
    diffuse.textures = vec![bump(), gel(1), falloff(2), normalize(3)];
    diffuse.named = vec![("c1", row4(wall.material_color, 1.0))];
    let specular = |spot| {
        let (entry, vs, function) = if spot {
            (CE_SPOT_SPECULAR, "environment_specular_spot_light.vsh", "main_T0_P0")
        } else {
            (CE_SPECULAR, "environment_specular_light.vsh", "main_T0_P1")
        };
        let ps = if wall.bump_map_is_specular_mask { "env_spec_light_flat.psh" } else { "env_spec_light_bumped.psh" };
        let mut draw = make(entry, Dx9Layer::LightSpecular, vs, ps, function, B::DstAlpha, B::One);
        draw.textures = vec![bump(), if spot { gel(1) } else { falloff(1) }, normalize(2), normalize(3)];
        draw.named = vec![
            ("c_view_perpendicular_color", row4(wall.perpendicular_color, 1.0)),
            ("c_view_parallel_color", row4(wall.parallel_color, 1.0)),
            ("c_multiplier", [if wall.overbright { 4.0 } else { 2.0 }; 4]),
        ];
        draw
    };
    let shadow = make(CE_SHADOW, Dx9Layer::ShadowApply, "environment_shadow.vsh", "env_shadow.psh", "main", B::Zero, B::OneMinusSrcColor);
    [diffuse, specular(false), specular(true), shadow]
}

fn ce_receiver(entry: EntryName) -> bool {
    matches!(entry, CE_DIFFUSE | CE_SPECULAR | CE_SPOT_SPECULAR | CE_SHADOW)
}

fn uses_layer(shader: &SurfaceShader, place: Dx9Place, part: &Dx9Part, layer: Dx9Layer) -> bool {
    if !matches!(shader, SurfaceShader::Halo2(_)) || place == Dx9Place::Hud {
        return true;
    }
    match layer {
        Dx9Layer::Lightmap => place != Dx9Place::Structure || matches!(part.light, LightKind::None | LightKind::Probe),
        Dx9Layer::LightmapPerPixel => place == Dx9Place::Structure && part.light == LightKind::PerPixel,
        Dx9Layer::LightmapPerVertex => matches!(place, Dx9Place::Structure | Dx9Place::Object) && part.light == LightKind::PerVertex,
        Dx9Layer::ObjectLightmap => place == Dx9Place::Object && part.light != LightKind::PerVertex,
        Dx9Layer::Prt => part.prt == PrtKind::Halo2,
        // `render_lightmap_shadows_dx9` draws it, with the map of the light.
        Dx9Layer::ShadowApply => false,
        _ => true,
    }
}

fn vertex_kind(place: Dx9Place, part: &Dx9Part) -> VertexKind {
    match place {
        Dx9Place::Object | Dx9Place::Sky => match part.classification {
            Some(1 | 2) => VertexKind::Rigid,
            _ => VertexKind::Skinned,
        },
        Dx9Place::Structure | Dx9Place::Decal | Dx9Place::Effect | Dx9Place::Hud => VertexKind::World,
    }
}

fn vertex_layout(place: Dx9Place, part: &Dx9Part, request: &PassRequest) -> VertexLayoutId {
    if let Some(layout) = part.layout {
        return layout;
    }
    if place == Dx9Place::Hud {
        return screen_quad_layout().id();
    }
    let stream = match (request, place, part.light, part.prt) {
        (PassRequest::Halo1 { .. }, Dx9Place::Structure, LightKind::PerPixel, _) => Some(VertexStream::LightmapUv),
        (PassRequest::Halo2 { .. }, Dx9Place::Structure, LightKind::PerPixel | LightKind::PerVertex, _) => Some(VertexStream::Halo2Light),
        (PassRequest::Halo2 { .. }, Dx9Place::Object, _, PrtKind::Halo2) => Some(VertexStream::Halo2Prt),
        _ => None,
    };
    let layout = match (request, place) {
        (PassRequest::Halo1 { .. }, Dx9Place::Structure) => LevelVertexLayout::Halo1Structure,
        (_, Dx9Place::Object | Dx9Place::Sky) => LevelVertexLayout::Skinned,
        _ => LevelVertexLayout::World,
    };
    let streams: Vec<_> = stream.into_iter().map(|stream| StreamDesc::of(stream, None)).collect();
    layout_id_with(&VertexLayout::of(layout), &streams)
}

fn bitmap_use(cx: &MaterialBuild<'_>, path: &str, default: DefaultImage) -> BitmapUse {
    match cx.tags.key((b"bitm", path)) {
        Ok(key) if cx.tags.exists(&key) => BitmapUse::Tag(key),
        Ok(key) => BitmapUse::Missing(key),
        Err(_) => BitmapUse::Empty(default),
    }
}

fn ce_extras(cx: &MaterialBuild<'_>, pass: &mut Dx9DrawPass) {
    if pass.entry != ce::CAMOUFLAGE {
        return;
    }
    pass.copies_frame = Some(CopyWhen::EachGroup);
    match cx.tags.runtime::<CeActiveCamo>((b"matg", "globals\\globals"), &()) {
        Ok(camo) => {
            if camo.tint_edge_density && let PassRequest::Halo1 { entry, .. } = &mut pass.request {
                "main_T0_P1".clone_into(entry);
            }
            // The weight is the unit's `CeUnitCamo::hyper_stealth`, which grows
            // only while its camouflage was given again (flag 4, MCC Sapien
            // 0x54844C), and only the cheats set that flag; no game variant
            // runs here either (0x4F97A0). A unit starts at rest, so none of
            // the second set is mixed in.
            let look = camo.look(CeUnitCamo::default().hyper_stealth);
            // MCC Sapien 0x62E93B divides by 240.
            pass.texture_rows[0] = [look.refraction / 240.0, look.falloff, 0.0, 0.0];
            pass.texture_rows[1] = row4(look.tint, 0.0);
            let bitmap = camo.distortion.as_deref().map_or(BitmapUse::Empty(DefaultImage::Gray), |path| bitmap_use(cx, path, DefaultImage::Gray));
            pass.textures.push(Dx9DrawTexture::bitmap(0, TextureKind::Cube, bitmap));
        }
        Err(fault) => cx.tags.note(fault.to_string()),
    }
}

impl Dx9PassPlan {
    fn build(
        cx: &MaterialBuild<'_>, description: Dx9DrawPass, translated: &TranslatedPass, place: Dx9Place, part: &Dx9Part,
        rules: Dx9Rules, inputs: &SurfaceInputs,
    ) -> Self {
        let (mut state, blend_constant) = pass_state(&description, &rules, place);
        if translated.writes_depth_target() {
            // The game's one blend state holds for both targets, and so does
            // its write mask (`IndependentBlendEnable` 0, tag_test `0xD6F600`).
            state.write_mask[1] = state.write_mask[0];
        }
        if description.entry == ce::DIFFUSE {
            state.stencil = crate::effects::decals_halo1::structure_diffuse_stencil();
        }
        if description.layer == Dx9Layer::ShadowMask {
            state.stencil = crate::render_methods::render_method_submit_halo2::stencil_mark();
        }
        if shadowed_entry(description.entry)
            || crate::render::views::render_player_view_halo2::entries::DEFAULT_KEY_OUTSIDE_SHADOW.contains(&description.entry)
        {
            state.stencil = crate::render_methods::render_method_submit_halo2::stencil_equal();
        }
        if description.entry == CE_SHADOW {
            let color = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, dst_factor: wgpu::BlendFactor::OneMinusSrc, operation: wgpu::BlendOperation::Add };
            let alpha = wgpu::BlendComponent { dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha, ..color };
            state.blend = [BlendKey::new(Some(wgpu::BlendState { color, alpha })); 4];
        }
        let vertex = vertex_kind(place, part);
        let layout = vertex_layout(place, part, &description.request);
        let pass = cx.passes.pass(translated, layout, state, ObjectRows::None);
        let (fixed, rows) = compile_rows(&description, translated);
        let mut texture_animations = Vec::new();
        let mut textures = Vec::new();
        let mut stand_ins = Vec::new();
        let fog_screen = ce_fog_screen(description.entry);
        let fog_maps = (description.planar_fog || fog_screen).then(|| read_fog_maps(cx.tags));
        if let Some(Err(error)) = &fog_maps {
            cx.tags.note(error.to_string());
        }
        for binding in &translated.interface.textures {
            let slot = binding.name.strip_prefix('s').and_then(|name| name.parse::<u32>().ok());
            let unit = slot.and_then(|slot| description.textures.iter().find(|texture| texture.slot == slot));
            let (texture, stand_in) = match (&fog_maps, slot) {
                (_, Some(0)) if fog_screen => (
                    TextureSlotPlan::Own(cx.textures.bitmap(
                        cx.tags, fog_maps.as_ref().and_then(|maps| maps.as_ref().ok()).map(|maps| &maps[1]),
                        DefaultImage::White, binding.kind, SamplerState::LINEAR_CLAMP,
                    )),
                    None,
                ),
                (Some(Ok(maps)), Some(slot @ 0..=1)) if description.planar_fog => (
                    TextureSlotPlan::Own(cx.textures.bitmap(cx.tags, Some(&maps[slot as usize]), DefaultImage::White, binding.kind, SamplerState::LINEAR_CLAMP)),
                    None,
                ),
                (_, Some(0)) if description.entry == CE_SHADOW => (
                    TextureSlotPlan::Own(MaterialTexture::frame(TargetRef::Frame(TargetId::ShadowMapBlur), SamplerState::LINEAR_CLAMP)),
                    None,
                ),
                (_, Some(1)) if description.entry == CE_SHADOW => (
                    TextureSlotPlan::Own(rasterizer_map(cx, "linear corner fade", binding.kind, SamplerState::LINEAR_CLAMP, DefaultImage::Black)),
                    None,
                ),
                _ => build_texture(cx, unit, binding.kind, &rules, &mut texture_animations),
            };
            textures.push(texture);
            stand_ins.push(stand_in);
        }
        let mut animates = rows.iter().any(|row| row.lifetime == BlockLifetime::Material);
        for texture in &textures {
            if let TextureSlotPlan::Frames { animation, .. } = texture {
                animates |= texture_animations[usize::from(*animation)].moves();
            }
        }
        let one_page = inputs.lightmap.as_deref().is_some_and(|pages| pages.pages.len() == 1);
        let sharing = texture_sharing(&textures, |at| object_animation(&texture_animations[usize::from(at)]), one_page);
        let facts = EntryFacts { sharing, animates, variant: ViewVariant(0), copies_frame: description.copies_frame, instanced: false };
        Self {
            entry: description.entry, layer: description.layer, pixels: description.pixels.clone(), distance: description.distance.clone(),
            visible: description.numeric.clone(), description, pass, facts, fixed, rows, textures: textures.into_boxed_slice(),
            stand_ins: stand_ins.into_boxed_slice(), texture_animations: texture_animations.into_boxed_slice(), blend_constant, vertex,
        }
    }
}

fn build_texture(
    cx: &MaterialBuild<'_>, unit: Option<&Dx9DrawTexture>, kind: TextureKind, rules: &Dx9Rules, animations: &mut Vec<Dx9Animation>,
) -> (TextureSlotPlan, Option<MaterialTexture>) {
    let fallback = |sampler| TextureTable::constant(kind, [255; 4], sampler);
    let Some(unit) = unit else {
        return (TextureSlotPlan::Own(fallback(SamplerState::point_clamp())), None);
    };
    let sampler = sampler(rules, unit);
    let read = |bitmap, image| cx.textures.get(cx.tags, bitmap, image, kind, sampler).unwrap_or_else(|| fallback(sampler));
    let own = |texture| (TextureSlotPlan::Own(texture), None);
    match &unit.source {
        Dx9TextureSource::Bitmap { bitmap: BitmapUse::Extern(role), .. } => {
            let default = match role {
                ExternTexture::RippleSlope if cx.game == blam_tags::game::GameId::HaloCe => {
                    TextureTable::constant(kind, [128, 128, 255, 255], sampler)
                }
                ExternTexture::LightmapIntensity if cx.game == blam_tags::game::GameId::Halo2 => {
                    read(&bitmap_use(cx, "rasterizer\\default_2d", DefaultImage::Black), 0)
                }
                _ => fallback(sampler),
            };
            (TextureSlotPlan::Extern(*role, sampler), Some(default))
        }
        Dx9TextureSource::Bitmap { bitmap, image } => own(read(bitmap, *image)),
        Dx9TextureSource::Frames { bitmap, index } => {
            let count = match bitmap {
                BitmapUse::Tag(key) => cx.tags.runtime::<BitmapHeader>(key, &()).map_or(0, |header| header.images.len()),
                BitmapUse::Missing(_) | BitmapUse::Empty(_) | BitmapUse::Extern(_) => 0,
            };
            if count <= 1 {
                return own(read(bitmap, 0));
            }
            let Ok(animation) = u16::try_from(animations.len()) else { return own(read(bitmap, 0)) };
            animations.push(index.clone());
            let images = (0..count).map(|image| read(bitmap, image as u32)).collect::<Vec<_>>().into();
            (TextureSlotPlan::Frames { images, animation }, None)
        }
        Dx9TextureSource::Normalization => own(TextureTable::normalization(sampler)),
        Dx9TextureSource::Texaccum => own(MaterialTexture::frame(TEXACCUM_TARGET, sampler)),
        Dx9TextureSource::FrameCopy => own(MaterialTexture::frame(FRAME_COPY_TARGET, sampler)),
        Dx9TextureSource::WaterRefraction => (
            TextureSlotPlan::Own(MaterialTexture::frame(WATER_REFRACTION_TARGET, sampler)),
            Some(TextureTable::constant(kind, [0; 4], sampler)),
        ),
        Dx9TextureSource::Falloff => {
            let falloff = crate::render::render_lights_halo2::falloff_sampler();
            let sampler = if cx.game == blam_tags::game::GameId::Halo2 { falloff } else { SamplerState { lod: [None; 2], ..falloff } };
            own(rasterizer_map(cx, "distance attenuation", kind, sampler, DefaultImage::White))
        }
        Dx9TextureSource::Gel => (TextureSlotPlan::Extern(ExternTexture::AnalyticGobo, sampler), Some(fallback(sampler))),
    }
}

fn rasterizer_map(cx: &MaterialBuild<'_>, name: &str, kind: TextureKind, sampler: SamplerState, default: DefaultImage) -> MaterialTexture {
    let globals = cx.tags.tag((b"matg", "globals\\globals"));
    let data = globals.as_ref().ok().map(|globals| globals.root().elements("rasterizer data"));
    let reference = data.as_ref().and_then(|data| data.first()?.reference(name));
    let source = match reference {
        Some(reference) => bitmap_use(cx, reference.name, default),
        None => BitmapUse::Empty(default),
    };
    cx.textures.get(cx.tags, &source, 0, kind, sampler).unwrap_or_else(|| TextureTable::constant(kind, [255; 4], sampler))
}

const FOG_NAMES: [&str; 4] = ["c_fog_color_correction_0", "c_fog_color_correction_E", "c_fog_color_correction_1", "c_fog_color"];
const GLOW_NAMES: [&str; 3] = ["c_plasma_animation", "c_primary_color", "c_secondary_color"];

/// Pixel c0 to c2, which a Halo 2 `water` shader's section draw takes from
/// the water definition (MCC Sapien `0x812340` writes 3 rows from 0).
const SECTION_WATER_ROWS: u8 = 3;

/// Halo CE's vertex c4 and c5: the eye with 2 in `w`, and the way the view
/// looks with ½ (MCC Sapien `0x4C2990` uploads them with the view's matrix,
/// c0 to c5, at `0x4C2AC3`). The kit's stages read them as `C_EYE_POSITION`,
/// `C_TWO`, `C_EYE_FORWARD` and `C_ONE_HALF`: the diffuse light's falloff is
/// centered by the ½, the mirror reads the eye's way in tangent space, the
/// detail objects fade by the distance along it.
pub(crate) fn ce_eye_rows(view: &blam_sim::render::render_view::View) -> [[f32; 4]; 2] {
    [row4(view.position, 2.0), row4(view.forward, 0.5)]
}

fn named_register(shader: &TranslatedPass, wanted: &str) -> Option<u32> {
    shader.registers.iter().find(|binding| binding.source == wanted).map(|binding| binding.register)
}

fn array_row(member: &UniformMember, at: usize) -> UniformMember {
    UniformMember { offset: member.offset + member.stride * at as u32, stride: 0, count: 1, ..member.clone() }
}

/// Whether a plan's textures can be bound once for a stage. A texture of its
/// own, a frame target among them, is the same for every draw: the game binds
/// a frame target by its number alone (MCC Sapien `0x5F7EF0`; the camouflage
/// draw `0x62DC00` binds target 2 to stage 2 at `0x62E41E`), and the copy into
/// it is the pass's `copies_frame`. Frames picked by an object function, and
/// every extern but a lightmap of one page, are each object's own.
fn texture_sharing(textures: &[TextureSlotPlan], object_animated: impl Fn(u16) -> bool, one_lightmap_page: bool) -> Sharing {
    let per_object = textures.iter().any(|texture| match texture {
        TextureSlotPlan::Frames { animation, .. } => object_animated(*animation),
        TextureSlotPlan::Extern(role, _) => *role != ExternTexture::LightmapIntensity || !one_lightmap_page,
        TextureSlotPlan::Own(_) => false,
    });
    if per_object { Sharing::Object } else { Sharing::Stage }
}

fn object_animation(animation: &Dx9Animation) -> bool {
    animation.held_input.is_some() || animation.range_input.is_some()
}

fn register_lifetime(changes: &[RegisterChange]) -> BlockLifetime {
    let per_draw = changes.iter().any(|change| match change {
        RegisterChange::Animated(_, animations) => animations.iter().any(object_animation),
        RegisterChange::Glow(_) => false,
        RegisterChange::CeAnimation | RegisterChange::Eye | RegisterChange::Color { .. } | RegisterChange::Camo(_) | RegisterChange::Extern(_, _)
        | RegisterChange::CarriedBump(_) | RegisterChange::WaterSection(_) | RegisterChange::WaterTint | RegisterChange::WaterFog | RegisterChange::WaterRippleBias | RegisterChange::ModelFog(_)
        | RegisterChange::CeSkyFog | RegisterChange::ReceiverColor | RegisterChange::ReceiverSpecular => true,
    });
    if per_draw { BlockLifetime::Draw } else { BlockLifetime::Material }
}

pub(super) fn compile_rows(pass: &Dx9DrawPass, shader: &TranslatedPass) -> (Box<[u8]>, Box<[Row]>) {
    let mut registers = std::collections::BTreeMap::<u32, ([f32; 4], Vec<RegisterChange>)>::new();
    for &(register, value) in &pass.constants {
        registers.entry(register).or_default().0 = value;
    }
    for &(name, value) in &pass.named {
        if let Some(register) = named_register(shader, name) {
            registers.entry(register).or_default().0 = value;
        }
    }
    for (register, lane, animations) in &pass.animated_constants {
        registers.entry(*register).or_default().1.push(RegisterChange::Animated(*lane, animations.clone()));
    }
    if let Some(animation) = &pass.own_animation {
        for color in &animation.colors {
            registers.entry(color.register).or_default().1.push(RegisterChange::CeAnimation);
        }
        if animation.meter.is_some() {
            for register in 0..6 {
                registers.entry(register).or_default().1.push(RegisterChange::CeAnimation);
            }
        }
        if let Some(register) = animation.eye_register {
            registers.entry(register).or_default().1.push(RegisterChange::Eye);
        }
    }
    for &(register, lane, color) in &pass.change_colors {
        registers.entry(register).or_default().1.push(RegisterChange::Color { lane, color });
    }
    for &(register, lane) in &pass.camo_amounts {
        registers.entry(register).or_default().1.push(RegisterChange::Camo(lane));
    }
    for &(target, which) in &pass.externs {
        if let Dx9Target::Constant { register, component } = target {
            registers.entry(register).or_default().1.push(RegisterChange::Extern(component, which));
        }
    }
    for &(register, stage) in &pass.carried_bumps {
        registers.entry(register).or_default().1.push(RegisterChange::CarriedBump(stage));
    }
    if pass.water_section {
        for row in 0..SECTION_WATER_ROWS {
            registers.entry(u32::from(row)).or_default().1.push(RegisterChange::WaterSection(row));
        }
    }
    if matches!(pass.entry, CE_DIFFUSE | CE_SHADOW) {
        // The light's color, or the shadow's `1 - local_shadow_color`: the
        // pixel stage's c0 either way, `w` 1 (MCC Sapien: the diffuse light's
        // at 0x622372, the shadow's at 0x683572). The pixel registers are one
        // bank beside a kit vertex stage, so the draw's `c0` is put here.
        let register = named_register(shader, "c0").unwrap_or(0);
        registers.entry(register).or_default().1.push(RegisterChange::ReceiverColor);
    } else if matches!(pass.entry, CE_SPECULAR | CE_SPOT_SPECULAR) {
        let register = named_register(shader, "c_specular_brightness").unwrap_or(0);
        registers.entry(register).or_default().1.push(RegisterChange::ReceiverSpecular);
    }
    if pass.water_tint.is_some() {
        registers.entry(0).or_default().1.push(RegisterChange::WaterTint);
    }
    if let Some(register) = pass.water_fog {
        registers.entry(register).or_default().1.push(RegisterChange::WaterFog);
    }
    if ce_water_reflection(pass) {
        registers.entry(1).or_default().1.push(RegisterChange::WaterRippleBias);
    }
    if let Some(register) = pass.ce_sky_fog {
        registers.entry(register).or_default().1.push(RegisterChange::CeSkyFog);
    }
    for (at, name) in FOG_NAMES.into_iter().enumerate() {
        if let Some(register) = named_register(shader, name) {
            registers.entry(register).or_default().1.push(RegisterChange::ModelFog(at));
        }
    }
    if pass.glows.is_some() {
        for (at, name) in GLOW_NAMES.into_iter().enumerate() {
            if let Some(register) = named_register(shader, name) {
                registers.entry(register).or_default().1.push(RegisterChange::Glow(at));
            }
        }
    }
    if pass.planar_fog {
        for register in 0..4 {
            registers.entry(register).or_default();
        }
    }

    let mut rows = Vec::new();
    let material = shader.interface.block(BlockLifetime::Material);
    let mut fixed = vec![0; material.map_or(0, |block| block.size as usize)];
    let texture_lifetime = texture_lifetime(pass);
    let fixed_texture_rows = texture_lifetime == BlockLifetime::Material
        && pass.animated_rows.is_empty()
        && pass.animated_row_values.is_empty()
        && pass.own_animation.is_none()
        && pass.base_scroll.is_none();
    for lifetime in [BlockLifetime::Material, BlockLifetime::Draw] {
        let Some(block) = shader.interface.block(lifetime) else { continue };
        for member in &block.members {
            if let Some(register) = member.name.strip_prefix('c').and_then(|digits| digits.parse::<u32>().ok()) {
                pixel_row(pass, &registers, lifetime, member.clone(), register, &mut rows);
            } else if member.name == "c" {
                for &register in registers.keys().filter(|&&register| register < member.count) {
                    pixel_row(pass, &registers, lifetime, array_row(member, register as usize), register, &mut rows);
                }
            } else if member.name == "vertex_c" {
                let texture_row = |row: usize| if fixed_texture_rows {
                    (Dx9Source::Fixed(pass.texture_rows[row]), BlockLifetime::Material)
                } else {
                    (Dx9Source::TextureRow(row), texture_lifetime)
                };
                for at in 0..member.count as usize {
                    let (source, wanted) = if matches!(pass.request, PassRequest::Halo1 { .. }) {
                        match at {
                            0..=3 => (Dx9Source::ViewProjection(at), BlockLifetime::Draw),
                            // The eye and the way it looks (`C_EYE_POSITION`,
                            // `C_TWO`, `C_EYE_FORWARD`, `C_ONE_HALF`), which
                            // the view's upload writes with c0 to c3.
                            4..=5 => (Dx9Source::CeEyeRow(at - 4), BlockLifetime::Draw),
                            // Kit CE vertices (including environment_fog.vsh)
                            // read fog from c6-c9, not the replacement stages' rows.
                            6..=9 => (Dx9Source::FogVertexRegister(at - 6), BlockLifetime::Draw),
                            13..=17 if ce_receiver(pass.entry) => (Dx9Source::CeLightRegister(at - 13), BlockLifetime::Draw),
                            10..20 => texture_row(at - 10),
                            _ => continue,
                        }
                    } else {
                        // Halo 2's bank: the view (MCC Sapien `0xA6E660`), a
                        // pass's `Cn n` at c(18 + n) (`0xA7ED5A`) and `Vn n` at
                        // c(192 + n) (`0xA7ECAB`), and the identity for the
                        // decompression rows, our vertices being whole.
                        match at {
                            0..=3 => (Dx9Source::ViewProjection(at), BlockLifetime::Draw),
                            4..=7 => (Dx9Source::H2ViewRow(at - 4), BlockLifetime::Draw),
                            H2_FIRST_CN..H2_AFTER_CN => texture_row(at - H2_FIRST_CN),
                            H2_POSITION_DECOMPRESSION => (Dx9Source::Fixed([1.0, 1.0, 1.0, 0.0]), BlockLifetime::Material),
                            H2_TEXCOORD_DECOMPRESSION => (Dx9Source::Fixed([1.0, 1.0, 0.0, 0.0]), BlockLifetime::Material),
                            H2_FIRST_TINT..H2_AFTER_TINT => match tint_source(pass, at - H2_FIRST_TINT) {
                                Some(source) => source,
                                None => continue,
                            },
                            _ => continue,
                        }
                    };
                    if lifetime == wanted {
                        rows.push(Row { member: array_row(member, at), source, lifetime });
                    }
                }
            } else if member.name == "u_tints" {
                for at in 0..(member.count as usize).min(DX9_TINT_REGISTERS) {
                    if let Some((source, wanted)) = tint_source(pass, at)
                        && lifetime == wanted
                    {
                        rows.push(Row { member: array_row(member, at), source, lifetime });
                    }
                }
            } else if member.name == "u_texture_rows" && fixed_texture_rows {
                if lifetime == BlockLifetime::Material {
                    for (at, &value) in pass.texture_rows.iter().take(member.count as usize).enumerate() {
                        rows.push(Row { member: array_row(member, at), source: Dx9Source::Fixed(value), lifetime });
                    }
                }
            } else if let Some(source) = vertex_source(pass, &member.name, lifetime) {
                rows.push(Row { member: member.clone(), source, lifetime });
            }
        }
    }
    if let Some(block) = material {
        let mut writer = UniformWriter::new(block, &mut fixed);
        rows.retain(|row| {
            if let (BlockLifetime::Material, Dx9Source::Fixed(value)) = (row.lifetime, &row.source) {
                writer.write(&row.member, UniformValue::Vec4(*value));
                false
            } else {
                true
            }
        });
    }
    (fixed.into_boxed_slice(), rows.into_boxed_slice())
}

fn pixel_row(
    pass: &Dx9DrawPass, registers: &std::collections::BTreeMap<u32, ([f32; 4], Vec<RegisterChange>)>,
    lifetime: BlockLifetime, member: UniformMember, register: u32, rows: &mut Vec<Row>,
) {
    if ce_fog_screen(pass.entry) && register == 0 {
        if lifetime == BlockLifetime::Draw {
            rows.push(Row { member, source: Dx9Source::FogScreenPixel, lifetime });
        }
        return;
    }
    let Some((base, changes)) = registers.get(&register) else { return };
    if pass.planar_fog && register < 4 {
        if lifetime == BlockLifetime::Draw {
            rows.push(Row { member, source: Dx9Source::FogPixel(register as usize), lifetime });
        }
    } else if lifetime == register_lifetime(changes) {
        let source = if changes.is_empty() { Dx9Source::Fixed(*base) } else {
            Dx9Source::Register { register, base: *base, changes: changes.clone().into_boxed_slice() }
        };
        rows.push(Row { member, source, lifetime });
    }
}

fn ce_fog_screen(entry: EntryName) -> bool {
    matches!(entry, ce::FOG_SCREEN_DEPTH | ce::FOG_SCREEN_COVERAGE)
}

fn texture_lifetime(pass: &Dx9DrawPass) -> BlockLifetime {
    let depends_on_draw = pass.entry == ce::CAMOUFLAGE || ce_vertex_fog(pass) || ce_model(pass) || ce_fog_screen(pass.entry) || pass.first_map_by_distance
        || pass.own_animation.as_ref().is_some_and(|animation| animation.reads_outputs())
        || pass.externs.iter().any(|(target, _)| matches!(target, Dx9Target::Row { .. }))
        || pass.animated_row_values.iter().any(|(_, _, list)| list.iter().any(object_animation))
        || pass.animated_rows.iter().any(|row| row.animations.iter().any(object_animation));
    if depends_on_draw { BlockLifetime::Draw } else { BlockLifetime::Material }
}

/// Halo 2's vertex registers: where a pass's `Cn` constants start and end,
/// the decompression rows of position and texture coordinates, and where
/// [`Dx9Tints`](super::render_method_submit_dx9::Dx9Tints) are (`Vn10`).
const H2_FIRST_CN: usize = 18;
const H2_AFTER_CN: usize = H2_FIRST_CN + DX9_TEXTURE_ROWS;
const H2_POSITION_DECOMPRESSION: usize = 170;
const H2_TEXCOORD_DECOMPRESSION: usize = 172;
const H2_FIRST_TINT: usize = 202;
const H2_AFTER_TINT: usize = H2_FIRST_TINT + DX9_TINT_REGISTERS;

/// c21 to c25 for a section of `shader`: only a `water` shader's read the
/// view's (MCC Sapien `0xAA7CF2`, `0xAA8208`); the rest keep the pass's own.
pub(super) fn water_rows(shader: &SurfaceShader, view: Option<&Halo2View>) -> Option<[[f32; 4]; 5]> {
    let SurfaceShader::Halo2(shader) = shader else { return None };
    if !shader.water() {
        return None;
    }
    view?.water_vertex_rows
}

/// Where the tint register `register` comes from, and in which block.
fn tint_source(pass: &Dx9DrawPass, register: usize) -> Option<(Dx9Source, BlockLifetime)> {
    let list = pass.tints.animated.get(register)?;
    let per_draw = pass.externs.iter().any(|(target, _)| matches!(target, Dx9Target::Tint { register: at, .. } if *at == register))
        || list.iter().any(|(_, list)| list.iter().any(object_animation));
    let wanted = if per_draw { BlockLifetime::Draw } else { BlockLifetime::Material };
    let base = pass.tints.values[register];
    Some((if list.is_empty() && !per_draw { Dx9Source::Fixed(base) } else { Dx9Source::Tint(register) }, wanted))
}

fn vertex_source(pass: &Dx9DrawPass, name: &str, lifetime: BlockLifetime) -> Option<Dx9Source> {
    let (source, wanted) = match name {
        "u_texture_rows" => (Dx9Source::TextureRows, texture_lifetime(pass)),
        "u_water_rows" => (Dx9Source::WaterRows, BlockLifetime::Draw),
        "u_light_direct" => (Dx9Source::LightDirect, BlockLifetime::Draw),
        "u_light_indirect" => (Dx9Source::LightIndirect, BlockLifetime::Draw),
        "u_ce_light" => (Dx9Source::CeLight, BlockLifetime::Draw),
        "u_ce_point" => (Dx9Source::CePoint, BlockLifetime::Draw),
        "u_h2_fog" => (Dx9Source::H2Fog, BlockLifetime::Draw),
        "u_h2_secondary_fog" => (Dx9Source::H2SecondaryFog, BlockLifetime::Draw),
        "u_gel_rows" if matches!(pass.request, PassRequest::Halo1 { .. }) => (Dx9Source::FogVertex, BlockLifetime::Draw),
        "u_object" => (Dx9Source::Object, BlockLifetime::Draw),
        "u_object_center" => (Dx9Source::Center, BlockLifetime::Draw),
        "u_bones" => (Dx9Source::Nodes, BlockLifetime::Draw),
        "u_prt" => (Dx9Source::PrtClusters, BlockLifetime::Draw),
        "u_prt_light" => (Dx9Source::PrtDirection, BlockLifetime::Draw),
        _ => return None,
    };
    (lifetime == wanted).then_some(source)
}

static OUTPUTS: LazyLock<[FunctionName; 4]> = LazyLock::new(|| ["A out", "B out", "C out", "D out"].map(FunctionName::of));
const DEFAULT_H2_SHADER_LIGHT: H2ShaderLighting = H2ShaderLighting { specular_brightness: 1.0, ambient_bias: 0.0 };

/// The draw's read-only values. In particular, the view may be the mirror's
/// camera and the light can come from another stage than the one it normally
/// draws under.
struct Moment<'a> {
    draw: &'a DrawContext<'a>,
    owner: AnimationOwner<'a>,
    object_number: Option<u32>,
    time: f64,
    outputs: [f32; 4],
    colors: [[f32; 3]; 4],
    center: [f32; 3],
    fog: Option<&'a Halo1ViewFog>,
    /// Whether Halo CE's object draws with `model_fogged.vsh`.
    planar_fog: bool,
    ce_light: RenderLighting,
    h2_light: Option<Halo2RenderLighting>,
    h2_shader: H2ShaderLighting,
    pixel_precision: ConstantPrecision,
    pass_light: Option<[[f32; 3]; 2]>,
    hud: Option<H2HudValues>,
    camouflage: f32,
}

/// Has the key light of a lone object come from `toward`, none for 0. A page
/// points at its light; both games store the way the light travels.
fn light_from(toward: [f32; 3], halo1: &mut RenderLighting, halo2: Option<&mut Halo2RenderLighting>) {
    let travels = toward.map(|axis| -axis);
    let off = toward == [0.0; 3];
    let key = &mut halo1.distant[0];
    key.direction = travels;
    if off {
        key.color = [0.0; 3];
    }
    if let Some(light) = halo2 {
        light.primary_direction = travels;
        if off {
            light.primary_color = [0.0; 3];
        }
    }
}

impl<'a> Moment<'a> {
    fn new(material: &Dx9Material, draw: &'a DrawContext<'a>, reads_object: bool) -> Self {
        let sky = material.place == Dx9Place::Sky && matches!(material.shader, SurfaceShader::Halo2(_));
        let index = (reads_object && !sky).then(|| draw.world.instance(draw.instance).object).flatten().filter(|index| index.at() < draw.world.objects.len());
        let object = index.map(|index| draw.world.objects.row(index));
        let functions = index.map_or(FunctionsAt::EMPTY, |index| draw.world.objects.functions(index));
        let object_number = index.map(|index| index.0);
        let owner = object_number.map_or(
            AnimationOwner::Level { number: 0.0, interpolators: FunctionsAt::EMPTY },
            |number| AnimationOwner::Object { functions, number: number as f32, interpolators: FunctionsAt::EMPTY },
        );
        let mut ce_light = DEFAULT_OBJECT_LIGHTING;
        let mut h2_light = None;
        if let Some(object) = object {
            match &object.light {
                ObjectLight::Halo1(light) => ce_light = light.lighting,
                ObjectLight::Halo2(light) => h2_light = Some(light.lighting),
                ObjectLight::None | ObjectLight::Halo3(_) | ObjectLight::Reach(_) | ObjectLight::Halo4(_) => {}
            }
        }
        if reads_object
            && h2_light.is_none()
            && material.place == Dx9Place::Object
            && matches!(&material.shader, SurfaceShader::Halo2(_))
            && draw.world.assets.kind == WorldKind::Object
        {
            // A standalone object has no BSP light record. Its material
            // still reads the usual object lighting externs.
            h2_light = Some(render_objects_halo2::preview_light());
        }
        if let Some(toward) = draw.frame.studio_light {
            light_from(toward, &mut ce_light, h2_light.as_mut());
        }
        let fog = draw.frame.game.halo1().and_then(|view| match material.place {
            Dx9Place::Sky | Dx9Place::Hud => None,
            _ if draw.stage == StageId::MirrorView => view.mirror.as_ref().map(|mirror| &mirror.fog),
            _ => Some(&view.fog),
        }).filter(|fog| fog.atmospheric_density > 0.0 || fog.planar.mode != 0);
        // A shader with `true atmospheric fog` takes no planar fog.
        let planar_fog = reads_object && material.place == Dx9Place::Object && match &material.shader {
            SurfaceShader::Halo1(shader) => !matches!(&**shader,
                Halo1Shader::Model(Halo1ModelShader { true_atmospheric_fog: true, .. })
                | Halo1Shader::Environment(Halo1EnvironmentShader { true_atmospheric_fog: true, .. })),
            _ => false,
        } && fog.is_some_and(|fog| {
            let sphere = draw.world.sphere(draw.instance);
            fog.planar_fog_reaches(sphere.center, sphere.radius)
        });
        let (h2_shader, pixel_precision) = match &material.shader {
            SurfaceShader::Halo2(shader) => (shader.lighting, MaterialRules::HALO2.pixel_constants),
            _ => (DEFAULT_H2_SHADER_LIGHT, ConstantPrecision::Float),
        };
        let rgb = |name| reads_object.then(|| override_row(draw, name)).flatten().map(|[r, g, b, _]| [r, g, b]);
        let diffuse = rgb("light_diffuse_color");
        let specular = rgb("light_specular_color");
        let pass_light = (diffuse.is_some() || specular.is_some()).then(|| [diffuse.unwrap_or_default(), specular.unwrap_or_default()]);
        let hud = (reads_object && material.place == Dx9Place::Hud).then(|| H2HudValues {
            fade: override_row(draw, "hud_fade").map_or(1.0, |row| row[0]),
            colors: ["hud_color_0", "hud_color_1", "hud_color_2", "hud_color_3"].map(|name| rgb(name).unwrap_or_default()),
        });
        Self {
            draw, owner, object_number, time: draw.frame.clock,
            outputs: if index.is_some() { (*OUTPUTS).map(|name| functions.get(name).value) } else { [0.0; 4] },
            colors: object.map_or([[1.0; 3]; 4], |object| object.change_colors),
            center: if reads_object { draw.world.sphere(draw.instance).center } else { draw.view.position },
            fog, planar_fog, ce_light, h2_light, h2_shader, pixel_precision, pass_light, hud,
            camouflage: object.map_or(0.0, |object| draw.frame.camouflage(object)),
        }
    }

    fn extern_value(&self, which: H2Extern) -> [f32; 4] {
        extern_value(which, &H2ExternInputs {
            view: Some(self.draw.view),
            light: self.h2_light.as_ref(),
            shader: self.h2_shader,
            change_colors: self.colors,
            camouflage: self.camouflage,
            fog: self.draw.frame.game.halo2().and_then(|view| view.fog.render.as_deref()),
            pass_light: self.pass_light,
            shadow_fade: override_row(self.draw, "shadow_fade").map_or(0.0, |row| row[0]),
            hud: self.hud.as_ref(),
        })
    }

    fn h2_light_vector(&self, pass: &Dx9DrawPass, direct: bool) -> [f32; 3] {
        let mut vector = if direct { pass.light_direct } else { pass.light_indirect };
        for &(target, which) in &pass.externs {
            if let Dx9Target::LightVector { direct: wanted, component } = target && wanted == direct {
                vector[component] = self.extern_value(which)[component];
            }
        }
        vector
    }

    fn texture_rows(&self, pass: &Dx9DrawPass) -> [[f32; 4]; DX9_TEXTURE_ROWS] {
        let mut rows = pass.texture_rows;
        for row in &pass.animated_rows {
            row.apply(&mut rows, self.time, self.owner);
        }
        for (at, lane, animations) in &pass.animated_row_values {
            if let Some(value) = animated_vector(animations, self.time, self.owner) {
                rows[*at][*lane] = value[*lane];
            }
        }
        if let Some(animation) = &pass.own_animation {
            animation.apply_rows(&mut rows, self.time, &self.outputs);
        }
        if let Some([u, v]) = pass.base_scroll {
            rows[1][3] += u.offset(self.time);
            rows[2][3] += v.offset(self.time);
        }
        if pass.entry == ce::CAMOUFLAGE {
            // The bend grows with the amount (MCC Sapien 0x62E943).
            rows[0][0] *= self.camouflage;
        }
        if pass.first_map_by_distance {
            // 0x7B1800 and 0x7B22D0 use depth along the camera, not range.
            let scale = view_depth(self.draw.view, self.center);
            for row in &mut rows[..2] {
                for lane in &mut row[..3] {
                    *lane *= scale;
                }
            }
        }
        if ce_model(pass) || immediate_glass(pass) {
            // Ambient, first color, second direction, second color.
            let light = self.stage_ce_lighting(pass);
            rows[4..8].copy_from_slice(&[light[4], light[1], light[2], light[3]]);
        }
        // The lit model passes alone: a shadow or camouflage pass on the same
        // stage has other uses for the first color's alpha.
        let model_fog = self.planar_fog && ce_model(pass) && pass.named.iter().any(|(name, _)| *name == FOG_NAMES[0]);
        if ce_vertex_fog(pass) || model_fog {
            rows[9] = self.fog.map_or([0.0; 4], |fog| fog.vertex_constants().c9);
        }
        if ce_fog_screen(pass.entry)
            && let Some(fog) = self.draw.frame.game.halo1().and_then(|view| view.weather.fog_screen.as_ref())
        {
            rows[1] = fog.gradient_plane(self.draw.view);
        }
        for &(target, which) in &pass.externs {
            if let Dx9Target::Row { row, component } = target {
                rows[row][component] = self.extern_value(which)[component];
            }
        }
        rows
    }

    fn tint(&self, pass: &Dx9DrawPass, register: usize) -> [f32; 4] {
        let mut tint = pass.tints.values[register];
        for (mask, animations) in &pass.tints.animated[register] {
            if let Some(value) = animated_vector(animations, self.time, self.owner) {
                for (lane, yes) in mask.iter().enumerate() {
                    if *yes {
                        tint[lane] = value[lane];
                    }
                }
            }
        }
        for &(target, which) in &pass.externs {
            if let Dx9Target::Tint { register: wanted, component } = target && register == wanted {
                tint[component] = self.extern_value(which)[component];
            }
        }
        tint
    }

    /// c21 to c25 in the game's order (`RenderLighting::vertex_rows`).
    fn ce_lighting(&self) -> [[f32; 4]; 5] {
        self.ce_light.vertex_rows()
    }

    fn stage_ce_lighting(&self, pass: &Dx9DrawPass) -> [[f32; 4]; 5] {
        if immediate_glass(pass) {
            let bank = self.carried_vertex();
            return std::array::from_fn(|row| bank.get(row + 6).copied().unwrap_or_default());
        }
        self.ce_lighting()
    }

    fn point_rows(&self) -> [[f32; 4]; 6] {
        let rows = override_rows(self.draw, CE_POINT_ROWS).unwrap_or(&[]);
        std::array::from_fn(|row| rows.get(row).copied().unwrap_or_default())
    }

    fn stage_point_rows(&self, pass: &Dx9DrawPass) -> [[f32; 4]; 6] {
        if immediate_glass(pass) {
            let bank = self.carried_vertex();
            return std::array::from_fn(|row| bank.get(row).copied().unwrap_or_default());
        }
        self.point_rows()
    }

    fn carried_vertex(&self) -> &[[f32; 4]] {
        if let Some(carry) = self.draw.ce_carry {
            return &carry.vertex_c15_c25;
        }
        override_rows(self.draw, CE_CARRIED_VERTEX).unwrap_or(&[])
    }

    fn register(
        &self, material: &Dx9Material, pass: &Dx9DrawPass, register: u32, mut value: [f32; 4], changes: &[RegisterChange],
        model_fog: &mut Option<[[f32; 4]; 4]>,
    ) -> [f32; 4] {
        for change in changes {
            match change {
                RegisterChange::Animated(lane, animations) => {
                    if let Some(animated) = animated_vector(animations, self.time, self.owner) {
                        value[*lane] = animated_pixel(self.pixel_precision, *lane, animated);
                    }
                }
                RegisterChange::CeAnimation => {
                    if let Some(animation) = &pass.own_animation {
                        for color in animation.colors.iter().filter(|color| color.register == register) {
                            let phase = self.object_number.filter(|_| color.random_phase).map_or(0.0, ce_phase);
                            color.apply(&mut value, self.time + phase, &self.colors, &self.outputs);
                        }
                        if let Some(meter) = &animation.meter && let Some(row) = meter.constants(&self.outputs).get(register as usize) {
                            value = *row;
                        }
                    }
                }
                RegisterChange::Eye => value = row4(self.draw.view.forward.map(|axis| -axis), value[3]),
                RegisterChange::Color { lane, color } => {
                    if let Some(channel) = self.colors.get(*color).and_then(|rgb| rgb.get(*lane)) {
                        value[*lane] = *channel;
                    }
                }
                RegisterChange::Camo(lane) => value[*lane] = self.camouflage,
                RegisterChange::Extern(lane, which) => value[*lane] = which.encode_pixel(self.extern_value(*which))[*lane],
                RegisterChange::CarriedBump(stage) => {
                    let stage = usize::from(*stage);
                    let names = ["carried_bumpenv_0", "carried_bumpenv_1", "carried_bumpenv_2"];
                    if let Some(carried) = names.get(stage).and_then(|name| override_row(self.draw, name))
                        .or_else(|| carried_bumpenv(self.draw, stage))
                    {
                        value = carried;
                    }
                }
                RegisterChange::WaterSection(row) => {
                    if let Some(rows) = self.draw.frame.game.halo2().and_then(|view| view.water_pixel_rows) {
                        value = rows[usize::from(*row)];
                    }
                }
                RegisterChange::WaterTint => {
                    if let Some(tint) = pass.water_tint {
                        value = tint.constant(material.part.plane, self.draw.view.forward);
                    }
                }
                RegisterChange::WaterFog => {
                    if self.fog.is_some_and(|fog| fog.atmospheric_density > 0.0 || fog.planar.mode != 0) {
                        value = [1.0, 0.0, 0.0, 0.0];
                    }
                }
                RegisterChange::WaterRippleBias => {
                    if let SurfaceShader::Halo1(shader) = &material.shader
                        && let Halo1Shader::Water(water) = &**shader
                    {
                        value[1] = blam_sim::render::render_water_halo1::reflection_mip_bias(
                            self.draw.view.size[1], water.ripple_detail_bias,
                        );
                    }
                }
                RegisterChange::CeSkyFog => {
                    // The sky's vertex fog stays off. This is its separate pixel tint,
                    // from the window's eye and plane rather than the sky projection.
                    if let Some(view) = self.draw.frame.game.halo1() {
                        let fog = if self.draw.stage == StageId::MirrorView {
                            view.mirror.as_ref().map(|mirror| &mirror.fog)
                        } else {
                            Some(&view.fog)
                        };
                        if let Some(fog) = fog {
                            let (color, amount) = fog.sky_planar_fog();
                            value = row4(color, amount);
                        }
                    }
                }
                RegisterChange::ModelFog(at) => {
                    if let Some(fog) = self.fog {
                        let rows = model_fog.get_or_insert_with(|| fog.object_fog_constants(self.center));
                        value = rows[*at];
                    }
                }
                RegisterChange::Glow(at) => {
                    if let Some(glows) = &pass.glows {
                        value = match at {
                            0 => [glows.plasma.value(self.time); 4],
                            1 => row4(glows.primary.color(self.time), 1.0),
                            _ => row4(glows.secondary.color(self.time), 1.0),
                        };
                    }
                }
                RegisterChange::ReceiverColor => {
                    if let Some([r, g, b, _]) = override_row(self.draw, "light_diffuse_color").or_else(|| override_row(self.draw, "c0")) {
                        value = [r, g, b, 1.0];
                    }
                }
                RegisterChange::ReceiverSpecular => {
                    if let (Some(color), SurfaceShader::Halo1(shader)) = (override_row(self.draw, "ce_specular"), &material.shader)
                        && let Halo1Shader::Environment(wall) = &**shader
                    {
                        value = [color[0] * wall.specular_brightness; 4];
                    }
                }
            }
        }
        value
    }

    fn transform(&self, material: &Dx9Material) -> [f32; 12] {
        let mut transform = self.draw.world.object_of(self.draw.instance).map_or_else(
            || self.draw.world.instance(self.draw.instance).transform,
            |object| object.transform,
        );
        // Halo 2 places its sky in the stage's view, including the reflection.
        if material.place == Dx9Place::Sky && matches!(material.shader, SurfaceShader::Halo1(_)) {
            let eye = self.draw.view.position;
            let scale = 1.0 / 1024.0;
            transform = IDENTITY_TRANSFORM.map(|value| value * scale);
            for lane in 0..3 {
                transform[9 + lane] = eye[lane] * (1.0 - scale);
            }
        }
        transform
    }
}

fn ce_model(pass: &Dx9DrawPass) -> bool {
    use blam_shade::shader_library::Halo1Vertex as V;
    match &pass.request {
        PassRequest::Halo1 { vertex: V::Model, .. } => true,
        PassRequest::Halo1 { vertex: V::Kit(file), .. } => file.ends_with("model.vsh") || file.ends_with("model_m.vsh"),
        _ => false,
    }
}

fn immediate_glass(pass: &Dx9DrawPass) -> bool {
    pass.entry == ce::IMMEDIATE
        && matches!(&pass.request, PassRequest::Halo1 { file, .. } if file.ends_with("transparent_glass_diffuse.psh"))
}

fn ce_vertex_fog(pass: &Dx9DrawPass) -> bool {
    use blam_shade::shader_library::Halo1Vertex as V;
    match &pass.request {
        PassRequest::Halo1 { vertex: V::Transparent | V::TransparentCube | V::TransparentLit | V::GlassDiffuseLight | V::ModelReflection, .. } => true,
        PassRequest::Halo1 { vertex: V::Kit(file), .. } => {
            let name = file.rsplit('\\').next().unwrap_or(file);
            name.starts_with("transparent_") || name == "environment_fog.vsh"
        }
        _ => false,
    }
}

pub(super) fn ce_phase(object: u32) -> f64 {
    f64::from(object.wrapping_mul(1_664_525).wrapping_add(1_013_904_223) >> 16) / 65_535.0
}

/// `u_object`: a placement (three axes, then the origin) as three rows,
/// each a coordinate's product with `(p, 1)`: the axes' x, y or z lanes,
/// then the origin's.
fn object_rows(transform: &[f32; 12]) -> [[f32; 4]; 3] {
    std::array::from_fn(|row| std::array::from_fn(|lane| transform[row + 3 * lane]))
}

fn row4([x, y, z]: [f32; 3], w: f32) -> [f32; 4] {
    [x, y, z, w]
}

fn view_depth(view: &View, center: [f32; 3]) -> f32 {
    (0..3).map(|axis| (center[axis] - view.position[axis]) * view.forward[axis]).sum()
}

fn override_row(draw: &DrawContext<'_>, wanted: &str) -> Option<[f32; 4]> {
    let overrides = draw.overrides?;
    let read = |slot| overrides.values.iter().rev().find_map(|(instance, name, value)| {
        if *instance != slot || *name != wanted {
            return None;
        }
        match value {
            OverrideValue::Float(value) => Some([*value; 4]),
            OverrideValue::Vec4(row) => Some(*row),
            OverrideValue::Int(value) => Some([*value as f32; 4]),
            OverrideValue::Rows(_) | OverrideValue::Bool(_) | OverrideValue::Matrix(_) => None,
        }
    });
    read(Some(draw.instance)).or_else(|| read(None))
}

fn override_rows<'a>(draw: &DrawContext<'a>, wanted: &str) -> Option<&'a [[f32; 4]]> {
    let overrides = draw.overrides?;
    let read = |slot| overrides.values.iter().rev().find_map(|(instance, name, value)| {
        if *instance == slot && *name == wanted && let OverrideValue::Rows(rows) = value {
            Some(rows.as_ref())
        } else {
            None
        }
    });
    read(Some(draw.instance)).or_else(|| read(None))
}

pub(super) fn animated_pixel(precision: ConstantPrecision, lane: usize, value: [f32; 4]) -> f32 {
    precision.pixel_constant(value, true)[lane]
}

impl Dx9Material {
    fn plan(&self, entry: EntryName) -> Option<&Dx9PassPlan> {
        self.entries.iter().find(|plan| plan.entry == entry)
    }

    fn projected_part_pixels(&self, draw: &DrawContext<'_>, sphere: BoundingSphere) -> f32 {
        self.part_pixels(draw.world, draw.view, draw.instance, draw.mesh, draw.part, sphere)
    }

    fn part_pixels(&self, world: WorldRef<'_>, view: &View, instance: u32, mesh: MeshId, part: u32, sphere: BoundingSphere) -> f32 {
        if matches!((&self.shader, self.place), (SurfaceShader::Halo2(_), Dx9Place::Structure | Dx9Place::Object)) {
            let mesh = &world.mesh(mesh).desc;
            let scale = mesh.parts.get(part as usize)
                .and_then(|part| mesh.indices.halo2_part_lod_scale(part.index_start, part.index_count));
            if let Some(scale) = scale {
                let structure = if self.place == Dx9Place::Structure {
                    world.assets.origins.instances.get(instance as usize).and_then(|&origin| {
                        world.assets.visibility.as_ref()?.halo2_shader_lod_sphere(origin)
                    })
                } else {
                    None
                };
                let (sphere, instance) = structure.unwrap_or((sphere, false));
                return halo2_part_pixels(view.sphere_pixels(&sphere), view.size[1], sphere.radius, instance, scale);
            }
        }
        // Generated geometry without an authored Halo 2 part uses its prior
        // projected-size rule.
        view.sphere_pixels(&sphere) * 480.0 / view.size[1].max(1) as f32
    }

    /// The render layers of the level of detail that part `part` of
    /// `instance` is drawn at in `view`: Sapien picks the level by the part's
    /// size in the camera's view (0x82082A → 0xA7D620) and puts the primitive
    /// in that level's layers alone (0x82CBE7, skipped by 0x82CCB8). `None`: not
    /// a Halo 2 shader; 0 where no level is drawn at that size.
    pub(crate) fn halo2_drawn_layers(&self, world: WorldRef<'_>, view: &View, instance: u32, part: u32) -> Option<u32> {
        let SurfaceShader::Halo2(shader) = &self.shader else { return None };
        let pixels = self.part_pixels(world, view, instance, world.instance(instance).mesh, part, world.sphere(instance));
        Some(halo2_level_at(&shader.levels, pixels).map_or(0, |level| level.available_layers))
    }

    /// Whether the levels of a Halo 2 shader differ in `layer` (bit n for
    /// render layer n): then which is drawn decides.
    pub(crate) fn halo2_levels_differ_in(&self, layer: u32) -> bool {
        let SurfaceShader::Halo2(shader) = &self.shader else { return false };
        halo2_levels_differ_in(&shader.levels, layer)
    }

    fn bind_rows(&self, plan: &Dx9PassPlan, draw: &DrawContext<'_>, lifetime: BlockLifetime, block: &UniformBlock, bytes: &mut [u8]) {
        let rows = || plan.rows.iter().filter(|row| row.lifetime == lifetime);
        if rows().next().is_none() {
            if lifetime == BlockLifetime::Material {
                bytes.copy_from_slice(&plan.fixed);
            }
            return;
        }
        let moment = Moment::new(self, draw, lifetime == BlockLifetime::Draw);
        let mut writer = UniformWriter::new(block, bytes);
        let mut texture_rows = None;
        let mut model_fog = None;
        let mut pixel_fog = None;
        let mut vertex_fog = None;
        let fog_rows = || moment.fog.map_or(
            [[0.0; 4], [0.0; 4], [0.0; 4], [0.0, 0.0, 0.0, 3.0]],
            |fog| {
                let constants = fog.vertex_constants();
                [constants.c6, constants.c7, constants.c8, constants.c9]
            },
        );
        let mut vp = None;
        let description = &plan.description;
        for row in rows() {
            let member = &row.member;
            let value = match &row.source {
                Dx9Source::Fixed(value) => *value,
                Dx9Source::Register { register, base, changes } => moment.register(self, description, *register, *base, changes, &mut model_fog),
                Dx9Source::TextureRows => {
                    let rows = texture_rows.get_or_insert_with(|| moment.texture_rows(description));
                    writer.write(member, UniformValue::Rows(rows));
                    continue;
                }
                Dx9Source::TextureRow(at) => texture_rows.get_or_insert_with(|| moment.texture_rows(description))[*at],
                Dx9Source::Tint(register) => moment.tint(description, *register),
                Dx9Source::WaterRows => {
                    if let Some(rows) = water_rows(&self.shader, draw.frame.game.halo2()) {
                        writer.write(member, UniformValue::Rows(&rows));
                    }
                    continue;
                }
                Dx9Source::H2ViewRow(at) => view_constant_rows(draw.view)[*at],
                Dx9Source::CeEyeRow(at) => ce_eye_rows(draw.view)[*at],
                Dx9Source::LightDirect => {
                    let vec = match &self.shader {
                        SurfaceShader::Halo1(_) if immediate_glass(description) || ce_model(description) => {
                            let [x, y, z, _] = moment.stage_ce_lighting(description)[0];
                            [x, y, z]
                        }
                        SurfaceShader::Halo2(_) => moment.h2_light_vector(description, true),
                        _ => description.light_direct,
                    };
                    row4(vec, 0.0)
                }
                Dx9Source::LightIndirect if matches!(&self.shader, SurfaceShader::Halo2(_)) => {
                    row4(moment.h2_light_vector(description, false), 0.0)
                }
                Dx9Source::LightIndirect => row4(description.light_indirect, 0.0),
                Dx9Source::CeLight => {
                    writer.write(member, UniformValue::Rows(&moment.stage_ce_lighting(description)));
                    continue;
                }
                Dx9Source::CePoint => {
                    let rows = moment.stage_point_rows(description);
                    writer.write(member, UniformValue::Rows(&rows));
                    continue;
                }
                Dx9Source::H2Fog => {
                    if let Some(view) = draw.frame.game.halo2() {
                        writer.write(member, UniformValue::Rows(&view.fog.atmosphere));
                    }
                    continue;
                }
                Dx9Source::H2SecondaryFog => draw.frame.game.halo2().map_or([0.0; 4], |view| view.fog.layer[1]),
                Dx9Source::FogVertex => {
                    let rows = vertex_fog.get_or_insert_with(fog_rows);
                    writer.write(member, UniformValue::Rows(&rows[..3]));
                    continue;
                }
                Dx9Source::FogVertexRegister(at) => vertex_fog.get_or_insert_with(fog_rows)[*at],
                Dx9Source::FogPixel(at) => pixel_fog.get_or_insert_with(|| moment.fog.map_or([[0.0; 4]; 4], Halo1ViewFog::structure_fog_pass_constants))[*at],
                Dx9Source::FogScreenPixel => draw.frame.game.halo1().and_then(|view| view.weather.fog_screen.as_ref())
                    .map_or([0.0; 4], |fog| [fog.gradient[2], f32::from(u8::from(fog.texture_falloff)), 1.0, 1.0]),
                Dx9Source::ViewProjection(at) => mat_row(vp.get_or_insert_with(|| draw.view.view_projection()), *at),
                Dx9Source::Object => {
                    let rows = object_rows(&moment.transform(self));
                    writer.write(member, UniformValue::Rows(&rows));
                    continue;
                }
                Dx9Source::Center => row4(moment.center, 1.0),
                Dx9Source::Nodes => {
                    let mesh = draw.world.mesh(draw.mesh);
                    if let Some(pose) = draw.world.object_of(draw.instance).and_then(|object| object.pose.as_deref()) {
                        if mesh.desc.nodes.is_empty() {
                            writer.write(member, UniformValue::Rows(pose));
                        } else {
                            let mut local = [[0.0; 4]; 192];
                            let (chunks, _) = local.as_chunks_mut::<3>();
                            for (node, rows) in mesh.desc.nodes.iter().zip(chunks) {
                                let start = usize::from(*node) * 3;
                                if let Some(from) = pose.get(start..start + 3) {
                                    rows.copy_from_slice(from);
                                }
                            }
                            writer.write(member, UniformValue::Rows(&local));
                        }
                    }
                    continue;
                }
                Dx9Source::PrtClusters | Dx9Source::PrtDirection => {
                    let Some(view) = draw.frame.game.halo2() else { continue };
                    let Ok(at) = view.prt.binary_search_by_key(&draw.instance, |row| row.slot) else { continue };
                    let held = &view.prt[at];
                    let light = if moment.pass_light.is_some() || shadowed_entry(plan.entry) { &held.shadowed } else { &held.lit };
                    if row.source == Dx9Source::PrtClusters {
                        writer.write(member, UniformValue::Rows(&light.clusters));
                        continue;
                    }
                    row4(light.light, 0.0)
                }
                Dx9Source::CeLightRegister(at) => draw.overrides.and_then(|overrides| overrides.values.iter().find_map(|(_, name, value)| {
                    if *name == "ce_light_rows" && let OverrideValue::Rows(rows) = value {
                        rows.get(*at).copied()
                    } else {
                        None
                    }
                })).unwrap_or_default(),
            };
            writer.write(member, UniformValue::Vec4(value));
        }
        if lifetime == BlockLifetime::Material {
            // Fixed and changing members occupy disjoint rows.
            for (byte, fixed) in bytes.iter_mut().zip(&plan.fixed) {
                *byte |= *fixed;
            }
        }
    }

    fn place_texture(&self, role: ExternTexture, draw: &DrawContext<'_>) -> Option<MaterialTexture> {
        let pages = &self.inputs.lightmap.as_deref()?.pages;
        let page = match pages.len() {
            0 | 1 => 0,
            _ => match draw.world.instance(draw.instance).lighting {
                InstanceLighting::PerPixel { page, .. } => usize::from(page),
                InstanceLighting::None | InstanceLighting::PerVertex { .. } | InstanceLighting::Prt | InstanceLighting::Probe(_) => return None,
            },
        };
        pages.get(page)?.iter().find(|(known, _)| *known == role).map(|(_, texture)| texture.clone())
    }

    fn extern_texture(&self, role: ExternTexture, sampler: SamplerState, draw: &DrawContext<'_>) -> Option<MaterialTexture> {
        let texture = draw.overrides.and_then(|overrides| overrides.role(role, draw.instance).cloned())
            .or_else(|| self.place_texture(role, draw))
            .or_else(|| light_texture(role, draw.instance, draw.world, draw.frame))
            .or_else(|| view_texture(role, draw.frame))?;
        Some(if role == ExternTexture::AnalyticGobo { texture } else { MaterialTexture { sampler, ..texture } })
    }
}

impl MaterialPasses for Dx9Material {
    fn revision(&self) -> u64 {
        self.revision
    }

    fn pass(&self, entry: EntryName, _vertex: VertexKind) -> Option<PassRef> {
        self.plan(entry).map(|plan| plan.pass.clone())
    }

    fn frame_inputs(&self, entry: EntryName, visit: &mut dyn FnMut(TargetRef)) {
        let Some(plan) = self.plan(entry) else { return };
        for slot in &plan.textures {
            if let TextureSlotPlan::Own(texture) = slot
                && let Some(target @ TargetRef::Frame(_)) = texture.frame_target()
                && target != WATER_REFRACTION_TARGET && target != FRAME_COPY_TARGET
            {
                visit(target);
            }
        }
    }

    fn view_inputs(&self, entry: EntryName, visit: &mut dyn FnMut(ExternTexture)) {
        let Some(plan) = self.plan(entry) else { return };
        for slot in &plan.textures {
            if let TextureSlotPlan::Extern(role, _) = slot {
                visit(*role);
            }
        }
    }

    fn facts(&self, entry: EntryName) -> EntryFacts {
        self.plan(entry).map_or(EntryFacts {
            sharing: Sharing::Stage, animates: false, variant: ViewVariant(0), copies_frame: None, instanced: false,
        }, |plan| plan.facts)
    }

    fn ce_carry_writes(&self, entry: EntryName, draw: &DrawContext<'_>) -> CeCarryWrites {
        Dx9Material::ce_carry_writes(self, entry, draw)
    }

    fn may_write_ce_carry(&self, entry: EntryName) -> bool {
        let SurfaceShader::Halo1(shader) = &self.shader else { return false };
        // The sampler write belongs to the reflection pass even under another entry name.
        matches!(entry, ce::OPAQUE | ce::LIGHTMAP | ce::TRANSPARENT | ce::TRANSPARENT_WATER | ce::MIRROR_GLASS | CE_SPECULAR | CE_SPOT_SPECULAR)
            || matches!(entry, ce::IMMEDIATE | ce::DECAL) && self.plan(entry).is_some_and(|plan| plan.description.map_registers > 0)
            || matches!(&**shader, Halo1Shader::Water(_)) && self.plan(entry).is_some_and(|plan| ce_water_reflection(&plan.description))
    }

    fn reads_ce_vertex_bank(&self, entry: EntryName) -> bool {
        self.plan(entry).is_some_and(|plan| immediate_glass(&plan.description))
    }

    /// Only the ordinary culling: a two-sided pair's halves and a `CCW` pass
    /// keep theirs.
    fn culls_by_frame(&self, entry: EntryName) -> bool {
        self.plan(entry).is_some_and(|plan| plan.description.cull == Dx9Cull::Frame)
    }

    fn ce_stage0_sampler(&self, entry: EntryName) -> Option<u32> {
        let interface = self.plan(entry)?.pass.interface.as_deref()?;
        interface.textures.iter().find(|binding| binding.name == "s0").map(|binding| binding.sampler_slot)
    }

    fn bind(&self, entry: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) {
        let Some(plan) = self.plan(entry) else { return };
        let Some(interface) = plan.pass.interface.as_deref() else { return };
        for (at, (binding, texture)) in interface.textures.iter().zip(&plan.textures).enumerate() {
            let slot = crate::render_methods::shader_pass::texture_index(binding);
            let bind = |out: &mut BindingWriter<'_>, texture: &MaterialTexture| {
                // The interface compacts bindings; the first one need not be
                // the classic stage-0 sampler.
                if draw.ce_carry.is_none() && binding.name == "s0" && matches!(&self.shader, SurfaceShader::Halo1(_)) {
                    let cap = self.ce_reflection_cap(plan).or_else(|| {
                        override_row(draw, CE_CARRIED_MAX_LOD).map(|row| row[0] as u8)
                    });
                    if let Some(cap) = cap {
                        let state = CeCarryState { stage0_max_lod: Some(cap), ..CeCarryState::default() };
                        let texture = MaterialTexture { sampler: state.stage0_sampler(texture.sampler), ..texture.clone() };
                        out.texture(slot, &texture, binding.kind);
                        return;
                    }
                }
                out.texture(slot, texture, binding.kind);
            };
            match texture {
                TextureSlotPlan::Own(texture) => {
                    let picture = plan.stand_ins[at].as_ref().filter(|_| {
                        !draw.frame.stages.targets.iter().any(|target| TargetRef::Frame(target.id) == WATER_REFRACTION_TARGET)
                    }).unwrap_or(texture);
                    bind(out, picture);
                }
                TextureSlotPlan::Frames { images, animation } => {
                    let animation = &plan.texture_animations[usize::from(*animation)];
                    let moment = Moment::new(self, draw, object_animation(animation));
                    let value = animation.scalar(moment.time, moment.owner);
                    let image = images.get((value as usize) % images.len());
                    if let Some(image) = image {
                        bind(out, image);
                    }
                }
                TextureSlotPlan::Extern(role, sampler) => {
                    let texture = self.extern_texture(*role, *sampler, draw);
                    if let Some(texture) = texture.as_ref().or(plan.stand_ins[at].as_ref()) {
                        bind(out, texture);
                    }
                }
            }
        }
        if let Some(block) = interface.block(BlockLifetime::Material) {
            out.block(BlockLifetime::Material, block.size, &mut |bytes| self.bind_rows(plan, draw, BlockLifetime::Material, block, bytes));
        }
        if let Some(value) = plan.blend_constant {
            out.blend_constant(value);
        }
        if plan.layer == Dx9Layer::ShadowMask || shadowed_entry(plan.entry) {
            out.stencil_reference(1);
        }
    }

    fn bind_draw(&self, entry: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) {
        let Some(plan) = self.plan(entry) else { return };
        if let Some(block) = plan.pass.interface.as_deref().and_then(|interface| interface.block(BlockLifetime::Draw)) {
            out.block(BlockLifetime::Draw, block.size, &mut |bytes| self.bind_rows(plan, draw, BlockLifetime::Draw, block, bytes));
        }
    }

    fn live_indices(&self, entry: EntryName, draw: &DrawContext<'_>) -> Option<Range<u32>> {
        let plan = self.plan(entry)?;
        if plan.distance != ALWAYS || plan.pixels != ALWAYS {
            let sphere = draw.world.sphere(draw.instance);
            if plan.distance != ALWAYS {
                let distance = (0..3).map(|axis| (sphere.center[axis] - draw.view.position[axis]).powi(2)).sum::<f32>().sqrt();
                if !plan.distance.contains(&distance) {
                    return Some(0..0);
                }
            }
            if plan.pixels != ALWAYS && !plan.pixels.contains(&self.projected_part_pixels(draw, sphere)) {
                return Some(0..0);
            }
        }
        if let Some(visibility) = &plan.visible && !visibility.shows(&Moment::new(self, draw, true).outputs) {
            return Some(0..0);
        }
        let camouflage = draw.world.object_of(draw.instance).map_or(0.0, |object| draw.frame.camouflage(object));
        if (plan.description.hidden_by_camo && camouflage >= 1.0)
            || (plan.layer == Dx9Layer::ActiveCamo && camouflage <= 0.0)
        {
            return Some(0..0);
        }
        None
    }

    fn images(&self, visit: &mut dyn FnMut(&MaterialTexture, TextureKind)) {
        self.visit_images(None, visit);
    }

    fn entry_images(&self, entry: EntryName, visit: &mut dyn FnMut(&MaterialTexture, TextureKind)) {
        self.visit_images(Some(entry), visit);
    }

    fn passes(&self, visit: &mut dyn FnMut(EntryName, VertexKind, &PassRef)) {
        for plan in &self.entries {
            visit(plan.entry, plan.vertex, &plan.pass);
        }
    }

    fn sort(&self) -> MaterialSort {
        self.sort
    }
}

impl Dx9Material {
    /// A material that exposes only one entry must also report only its images.
    /// Every plan of the entry: a shader of several passes in one layer has
    /// a plan for each.
    pub(crate) fn visit_images(&self, entry: Option<EntryName>, visit: &mut dyn FnMut(&MaterialTexture, TextureKind)) {
        let plans = self.entries.iter().filter(|plan| entry.is_none_or(|entry| plan.entry == entry));
        for plan in plans {
            let Some(interface) = plan.pass.interface.as_deref() else { continue };
            for (at, (binding, texture)) in interface.textures.iter().zip(&plan.textures).enumerate() {
                match texture {
                    TextureSlotPlan::Own(texture) => {
                        // Refraction is view-dependent and declared by the
                        // water-copy recipe. Warm the stand-in for dry views.
                        if texture.frame_target() != Some(WATER_REFRACTION_TARGET) {
                            visit(texture, binding.kind);
                        }
                        if let Some(stand_in) = &plan.stand_ins[at] {
                            visit(stand_in, binding.kind);
                        }
                    }
                    TextureSlotPlan::Frames { images, .. } => images.iter().for_each(|image| visit(image, binding.kind)),
                    TextureSlotPlan::Extern(role, _) => {
                        if let Some(image) = &plan.stand_ins[at] {
                            visit(image, binding.kind);
                        }
                        if let Some(pages) = &self.inputs.lightmap {
                            for (_, image) in pages.pages.iter().flatten().filter(|(known, _)| known == role) {
                                visit(image, binding.kind);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// The level of a Halo 2 shader a part of `pixels` is drawn at: each from the
/// next one's size up to its own (0xA7D620). `None`: none at that size.
pub(crate) fn halo2_level_at(levels: &[Halo2ShaderLevel], pixels: f32) -> Option<&Halo2ShaderLevel> {
    levels.iter().enumerate().find_map(|(at, level)| {
        let below = levels.get(at + 1).map_or(0.0, |next| next.max_pixels);
        (below..level.max_pixels).contains(&pixels).then_some(level)
    })
}

/// Whether some of `levels` draw in `layer` (bit n for render layer n) and
/// some don't.
pub(crate) fn halo2_levels_differ_in(levels: &[Halo2ShaderLevel], layer: u32) -> bool {
    let has = |level: &Halo2ShaderLevel| level.available_layers & layer != 0;
    levels.iter().any(has) && !levels.iter().all(has)
}

/// Sphere diameter in 480 lines (0x7FA6D0), corrected only for small BSP
/// instances (0x673030), packed to a byte (0x81E4A0), then scaled per part
/// (0x81F630). The shader's authored bias is already in the pass thresholds.
pub(super) fn halo2_part_pixels(pixels: f32, viewport_height: u32, radius: f32, instance: bool, part_scale: f32) -> f32 {
    let projected = pixels * (480.0 / viewport_height.max(1) as f32);
    let projected = if instance && radius < 0.13 { projected * 1.75 } else { projected };
    let steps = (projected * 0.25) as u8;
    f32::from(steps) * 4.0 * part_scale * 0.85
}

fn shadowed_entry(entry: EntryName) -> bool {
    use crate::render::views::render_player_view_halo2::entries;
    matches!(entry, entries::LIGHTMAP_SHADOWED | entries::PRT_SHADOWED)
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_shade::engine_constants::{ConstantFamily, PassScope};
    use blam_shade::interface::{ValueType, WgpuInterface};
    use blam_shade::stage::ShaderStage;
    use blam_shade::translate::translate_halo2::ConstantBinding;
    use blam_tags::game::GameId;

    /// The water grid draws its pass with the kit's vertex shader, which
    /// places the grid's vertices through the registers the grid fills; a
    /// section of the same shader (the control) gets the one for a surface.
    #[test]
    fn the_water_grid_takes_the_kits_vertex_shader() {
        let name = r"rasterizer\vertex_shaders_dx9\water_static";
        let stage = || Halo2Vertex::Translated(ShaderFile::Tag { group: *b"vrtx", name: name.to_owned(), field: "geometry classifications dx11[1]/code" });
        assert!(VertexChoice::Surface.of(stage(), Some(1)).uses_scale_rows(), "control: a section draw has a surface's stage");
        let kit = VertexChoice::Bank.of(stage(), Some(1));
        assert_eq!(kit, Halo2Vertex::Decorator(format!("{name}[1]")));
        assert!(!kit.uses_scale_rows());
    }

    /// A pass binds once for a stage unless a texture is an object's own: a
    /// frame target is one target for every draw, as the game binds it.
    #[test]
    fn ce_stage_bindings_reuse_only_fixed_textures() {
        let sampler = SamplerState::wrap();
        let fixed = || TextureSlotPlan::Own(TextureTable::constant(TextureKind::D2, [255; 4], sampler));
        let frame = || TextureSlotPlan::Own(MaterialTexture::frame(FRAME_COPY_TARGET, sampler));
        let frames = || TextureSlotPlan::Frames { images: Arc::from([TextureTable::constant(TextureKind::D2, [0; 4], sampler)]), animation: 0 };
        let lightmap = || TextureSlotPlan::Extern(ExternTexture::LightmapIntensity, sampler);
        let ripples = || TextureSlotPlan::Extern(ExternTexture::RippleSlope, sampler);
        let by_time = |_: u16| false;
        let by_object = |_: u16| true;
        assert_eq!(texture_sharing(&[fixed(), frame()], by_time, false), Sharing::Stage);
        assert_eq!(texture_sharing(&[frames()], by_time, false), Sharing::Stage);
        assert_eq!(texture_sharing(&[fixed(), frames()], by_object, false), Sharing::Object);
        assert_eq!(texture_sharing(&[lightmap()], by_time, true), Sharing::Stage);
        assert_eq!(texture_sharing(&[lightmap()], by_time, false), Sharing::Object, "a lightmap of many pages is each object's");
        assert_eq!(texture_sharing(&[frame(), ripples()], by_time, true), Sharing::Object);
    }

    #[test]
    fn object_rows_take_columns_then_translation() {
        let t = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        assert_eq!(object_rows(&t), [[1.0, 4.0, 7.0, 10.0], [2.0, 5.0, 8.0, 11.0], [3.0, 6.0, 9.0, 12.0]]);
    }

    fn halo1_request() -> PassRequest {
        PassRequest::Halo1 { vertex: Halo1Vertex::Model, file: "test.psh".to_owned(), entry: "main".to_owned(), alpha_reference: None }
    }

    fn halo1_pass() -> Dx9DrawPass {
        Dx9DrawPass::new(ce::OPAQUE, Dx9Layer::Lightmap, halo1_request(), Dx9Depth { compare: Some(Dx9Compare::LessOrEqual), write: true })
    }

    /// A model pass tests GE under reversed depth, writes depth and the
    /// channels it asks for, culls back faces by the frame's rule unless it
    /// asks for its own; no test writes no depth; a bias toward the camera
    /// is positive under reversed depth.
    #[test]
    fn dx9_state_maps_to_reversed_depth() {
        let state = |draw: &Dx9DrawPass| pass_state(draw, &Dx9Rules::HALO1, Dx9Place::Object).0;
        let mut draw = halo1_pass();
        draw.channels = [true, true, true, false];
        draw.cull = Dx9Cull::Frame;
        let model = state(&draw);
        assert_eq!(model.depth_compare.function(), wgpu::CompareFunction::GreaterEqual);
        assert!(model.depth_write);
        assert_eq!(model.write_mask[0], 7);
        assert_eq!(model.cull, CullKey::BACK);
        draw.cull = Dx9Cull::Front;
        assert_eq!(state(&draw).cull, CullKey::FRONT, "a pass's own culling holds");
        draw.cull = Dx9Cull::None;
        assert_eq!(state(&draw).cull, CullKey::NONE);
        draw.depth = Dx9Depth { compare: None, write: true };
        let off = state(&draw);
        assert!(!off.depth_write && off.depth_compare.function() == wgpu::CompareFunction::Always, "no test, no write");
        draw.depth = Dx9Depth { compare: Some(Dx9Compare::LessOrEqual), write: true };
        draw.depth_bias = Dx9DepthBias { offset: -5.5e-5, slope_scale: 0.0 };
        assert!(state(&draw).bias.state().constant > 0, "toward the camera under reversed depth");
    }

    /// A constant-alpha factor takes the stored alpha in every channel; a
    /// constant color keeps its RGB; min and max ignore their factors.
    #[test]
    fn blends_follow_gl() {
        assert_eq!(blend_state(None), (BlendKey::NONE, None));
        let blend = Dx9Blend { equation: Dx9BlendEquation::Add, source: Dx9BlendFactor::ConstantAlpha, destination: Dx9BlendFactor::One, constant: [51, 255, 0, 0] };
        let (key, constant) = blend_state(Some(blend));
        assert_eq!(constant, Some([0.2; 4]));
        assert_eq!(key.state().expect("a blend").color.src_factor, wgpu::BlendFactor::Constant);
        let color = Dx9Blend { source: Dx9BlendFactor::ConstantColor, ..blend };
        assert_eq!(blend_state(Some(color)).1, Some([1.0, 0.0, 0.0, 0.2]));
        let max = Dx9Blend { equation: Dx9BlendEquation::Max, source: Dx9BlendFactor::Zero, ..blend };
        let (key, constant) = blend_state(Some(max));
        assert_eq!(key.state().expect("a blend").color.src_factor, wgpu::BlendFactor::One);
        assert_eq!(constant, None);
    }

    /// Under the y turn a Halo CE structure pass's Direct3D cull is the other
    /// wgpu face, and no cull stays none. Controls: an object keeps its cull,
    /// and so does a Halo 2 structure pass.
    #[test]
    fn structure_culls_turn_with_the_y_flip() {
        let culled = |cull, place, request: PassRequest| {
            let mut draw = Dx9DrawPass::new(ce::OPAQUE, Dx9Layer::Lightmap, request, Dx9Depth::default());
            draw.cull = cull;
            pass_state(&draw, &Dx9Rules::HALO1, place).0.cull
        };
        assert_eq!(culled(Dx9Cull::Back, Dx9Place::Structure, halo1_request()), CullKey::FRONT);
        assert_eq!(culled(Dx9Cull::Front, Dx9Place::Structure, halo1_request()), CullKey::BACK);
        assert_eq!(culled(Dx9Cull::None, Dx9Place::Structure, halo1_request()), CullKey::NONE);
        assert_eq!(culled(Dx9Cull::Back, Dx9Place::Object, halo1_request()), CullKey::BACK);
        let halo2 = PassRequest::Halo2 {
            vertex: blam_shade::shader_library::Halo2Vertex::World, file: blam_shade::shader_library::ShaderFile::Kit("test.psh".to_owned()),
            cases: Box::default(), alpha_test: None, og_xbox_mip_slots: 0, depth_target: false,
        };
        assert_eq!(culled(Dx9Cull::Back, Dx9Place::Structure, halo2), CullKey::BACK);
    }

    /// The four fog registers of a model pass are found by the names the
    /// kit's source defines them with, and change with every draw; a shader
    /// that names none has none (the control).
    #[test]
    fn object_fog_reads_its_registers_by_name() {
        let wanted = [(1, "c_fog_color_correction_0"), (2, "c_fog_color_correction_E"), (3, "c_fog_color_correction_1"), (6, "c_fog_color")];
        let members: Vec<UniformMember> = wanted.iter().enumerate()
            .map(|(at, (register, _))| UniformMember { name: format!("c{register}"), ty: ValueType::Vec4, offset: 16 * at as u32, stride: 0, count: 1 })
            .collect();
        let block = UniformBlock { members, size: 64 };
        let shader = |registers: Box<[ConstantBinding]>| TranslatedPass {
            vertex: ShaderStage::wgsl("test", "", "main"),
            fragment: None,
            interface: Arc::new(WgpuInterface { blocks: [None, Some(block.clone()), None, Some(block.clone())], ..WgpuInterface::default() }),
            family: ConstantFamily::Dx9,
            scope: PassScope::Surface,
            unknown: Box::default(),
            registers,
            samplers: Box::default(),
        };
        let named = wanted.iter().map(|&(register, source)| ConstantBinding { register, components: "rgba".to_owned(), source: source.to_owned() }).collect();
        let (_, rows) = compile_rows(&halo1_pass(), &shader(named));
        for (at, (register, name)) in wanted.into_iter().enumerate() {
            let row = rows.iter().find(|row| row.member.name == format!("c{register}")).unwrap_or_else(|| panic!("{name}: no row"));
            assert_eq!(row.lifetime, BlockLifetime::Draw, "{name}");
            assert_eq!(row.source, Dx9Source::Register { register, base: [0.0; 4], changes: vec![RegisterChange::ModelFog(at)].into_boxed_slice() }, "{name}");
        }
        let (_, rows) = compile_rows(&halo1_pass(), &shader(Box::default()));
        assert!(rows.is_empty(), "control: no names, no fog rows");
    }

    /// A kit CE vertex stage gets the view's c4 and c5, the eye with 2 and the
    /// way it looks with ½, every draw (MCC Sapien `0x4C2990`); the shadow
    /// receiver's pixel c0 is the draw's, as the diffuse light's is. Control:
    /// a model pass has no receiver color.
    #[test]
    fn ce_kit_passes_get_the_eye_rows_and_the_receivers_color() {
        let member = |name: &str, offset, count| UniformMember { name: name.to_owned(), ty: ValueType::Vec4, offset, stride: 16, count };
        let block = UniformBlock { members: vec![member(blam_shade::link_dx9::VERTEX_BANK, 0, 18), member("c", 18 * 16, 1)], size: 19 * 16 };
        let shader = TranslatedPass {
            vertex: ShaderStage::wgsl("test", "", "main"),
            fragment: None,
            interface: Arc::new(WgpuInterface { blocks: [None, Some(block.clone()), None, Some(block)], ..WgpuInterface::default() }),
            family: ConstantFamily::Dx9,
            scope: PassScope::Surface,
            unknown: Box::default(),
            registers: Box::new([ConstantBinding { register: 0, components: "rgba".to_owned(), source: "c0".to_owned() }]),
            samplers: Box::default(),
        };
        let request = PassRequest::Halo1 {
            vertex: Halo1Vertex::Kit("environment_shadow.vsh".to_owned()), file: "env_shadow.psh".to_owned(), entry: "main".to_owned(), alpha_reference: None,
        };
        let shadow = Dx9DrawPass::new(CE_SHADOW, Dx9Layer::ShadowApply, request, Dx9Depth { compare: Some(Dx9Compare::Equal), write: false });
        let (_, rows) = compile_rows(&shadow, &shader);
        for at in 0..2 {
            let row = rows.iter().find(|row| row.source == Dx9Source::CeEyeRow(at)).unwrap_or_else(|| panic!("no c{}", at + 4));
            assert_eq!((row.member.offset, row.lifetime), (16 * (4 + at as u32), BlockLifetime::Draw));
        }
        let color = Dx9Source::Register { register: 0, base: [0.0; 4], changes: vec![RegisterChange::ReceiverColor].into_boxed_slice() };
        assert!(rows.iter().any(|row| row.member.name == "c" && row.source == color), "the shadow's c0 is the draw's");
        let (_, rows) = compile_rows(&halo1_pass(), &shader);
        assert!(!rows.iter().any(|row| row.source == color), "control: a model pass has none");

        let view = blam_sim::render::render_view::View { position: [1.0, 2.0, 3.0], forward: [0.0, 1.0, 0.0], ..Default::default() };
        assert_eq!(ce_eye_rows(&view), [[1.0, 2.0, 3.0, 2.0], [0.0, 1.0, 0.0, 0.5]]);
    }

    /// A wall's specular light passes: `c_multiplier` 4 under `overbright`,
    /// else 2; the bumped or the flat file by `bump map is specular mask`;
    /// added over what is there by the frame's alpha, RGB only, on the
    /// wall's own depth.
    #[test]
    fn the_specular_constants_follow_the_light_and_the_surface() {
        use blam_sim::render::pass_animation_halo1::{CeGlow, CeScroll};
        use blam_sim::render_methods::halo1_shader::{Halo1DetailMap, Halo1EnvironmentReflection, Halo1EnvironmentType, Halo1ScaledMap};
        use blam_sim::render_methods::render_method_options_halo1::CeDetailFunction;
        use blam_sim::tag_files::tag_options_halo1::PeriodicFunction;

        let detail = || Halo1DetailMap { bitmap: BitmapUse::Empty(DefaultImage::Gray), scale: 1.0, wall_scale: [1.0; 2] };
        let still = CeScroll { function: PeriodicFunction::One, period: 1.0, scale: 0.0 };
        let glow = CeGlow { on: [1.0; 3], off: [0.0; 3], function: PeriodicFunction::One, period: 1.0, phase: 0.0 };
        let wall = |overbright, bump_map_is_specular_mask| Halo1EnvironmentShader {
            alpha_tested: false,
            bump_map_is_specular_mask,
            true_atmospheric_fog: false,
            bump_attenuation_variant_2: false,
            kind: Halo1EnvironmentType::Normal,
            base_map: BitmapUse::Empty(DefaultImage::White),
            detail_function: CeDetailFunction::Multiply,
            primary_detail: detail(),
            secondary_detail: detail(),
            micro_detail_function: CeDetailFunction::DoubleBiasedAdd,
            micro_detail: detail(),
            material_color: [1.0; 3],
            bump_map: Halo1ScaledMap { bitmap: BitmapUse::Empty(DefaultImage::FlatNormal), scale: 1.0 },
            scroll: [still, still],
            self_illumination: Halo1ScaledMap { bitmap: BitmapUse::Empty(DefaultImage::White), scale: 1.0 },
            self_illumination_unfiltered: false,
            primary_glow: glow,
            secondary_glow: glow,
            plasma_glow: glow,
            overbright,
            specular_brightness: 0.5,
            perpendicular_color: [1.0; 3],
            parallel_color: [1.0; 3],
            dynamic_mirror: false,
            reflection: Halo1EnvironmentReflection::BumpedCubeMap,
            lightmap_brightness_scale: 1.0,
            perpendicular_brightness: 0.5,
            parallel_brightness: 1.0,
            reflection_cube_map: BitmapUse::Empty(DefaultImage::Black),
            missing: Box::default(),
        };
        let multiplier = |pass: &Dx9DrawPass| pass.named.iter().find(|(name, _)| *name == "c_multiplier").map(|(_, value)| value[0]);
        let file = |pass: &Dx9DrawPass| match &pass.request {
            PassRequest::Halo1 { file, .. } => file.clone(),
            _ => panic!("a Halo CE request"),
        };
        let [_, point, spot, _] = ce_receiver_passes(&wall(true, false), 0);
        assert_eq!((point.entry, spot.entry), (CE_SPECULAR, CE_SPOT_SPECULAR));
        assert_eq!((multiplier(&point), multiplier(&spot)), (Some(4.0), Some(4.0)));
        assert_eq!(file(&point), "env_spec_light_bumped.psh");
        assert_eq!(point.blend.map(|blend| (blend.source, blend.destination)), Some((Dx9BlendFactor::DstAlpha, Dx9BlendFactor::One)));
        assert_eq!(point.channels, [true, true, true, false]);
        assert_eq!(point.depth, Dx9Depth { compare: Some(Dx9Compare::Equal), write: false });
        // Every receiver keeps the faces the walls drew (CULLMODE 3).
        for pass in ce_receiver_passes(&wall(true, false), 0) {
            assert_eq!(pass.cull, Dx9Cull::Back, "{:?}", pass.entry);
        }
        let [_, point, _, _] = ce_receiver_passes(&wall(false, true), 0);
        assert_eq!(multiplier(&point), Some(2.0));
        assert_eq!(file(&point), "env_spec_light_flat.psh");
    }

    /// A Halo CE kit without globals notes why it has no camouflage, rather
    /// than leaving Active Camo to draw the plain model unexplained.
    #[test]
    fn camo_without_globals_says_why() {
        use blam_shade::shader_library::{ShaderLibrary, ShaderLibraryConfig};
        use blam_sim::render::pass_animation_halo1::CeModelAnimation;
        use blam_sim::render_methods::halo1_shader::Halo1ModelShader;
        use blam_sim::render_methods::render_method_options_halo1::{CeDetailFunction, CeDetailMask};
        use blam_sim::tag_files::test_kits::documents;

        use crate::main::load_pool::RequestSink;
        use crate::render::render_world::MaterialStores;
        use crate::render_methods::material_build::PassStore;

        let kit = documents(GameId::HaloCe, Vec::new());
        let tags = kit.tags();
        let stores = MaterialStores {
            shaders: ShaderLibrary::new(ShaderLibraryConfig::default()),
            passes: PassStore::default(),
            textures: TextureTable::new(kit),
            anisotropy_level: 1.0,
            sink: RequestSink::none(),
        };
        let session = stores.session(&tags);
        let cx = stores.build(GameId::HaloCe, &tags, &session);
        let model = Halo1ModelShader {
            detail_after_reflection: false,
            two_sided: false,
            not_alpha_tested: false,
            alpha_blended_decal: false,
            true_atmospheric_fog: false,
            disable_two_sided_culling: false,
            multipurpose_xbox_order: false,
            translucency: 0.0,
            change_color: None,
            map_scale: [1.0; 2],
            base_map: BitmapUse::Empty(DefaultImage::White),
            multipurpose_map: BitmapUse::Empty(DefaultImage::White),
            detail_function: CeDetailFunction::DoubleBiasedMultiply,
            detail_mask: CeDetailMask::None,
            detail_map: BitmapUse::Empty(DefaultImage::Gray),
            detail_scale: [1.0; 2],
            animation: CeModelAnimation::default(),
            reflection_falloff: 0.0,
            reflection_cutoff: 0.0,
            perpendicular: [0.0; 4],
            parallel: [0.0; 4],
            reflection_cube_map: BitmapUse::Empty(DefaultImage::Black),
            missing: Box::default(),
        };
        let shader = SurfaceShader::Halo1(Arc::new(Halo1Shader::Model(model)));
        // The kit has no shader files either; only the note matters here.
        let _ = Dx9Material::new(&cx, &shader, Dx9Place::Object, SurfaceInputs::default());
        let notes = tags.report().notes();
        assert!(notes.iter().any(|note| note.contains(r"globals\globals")), "{notes:?}");
    }

    /// A Halo 2 kit shader built as the app builds it, `None` without the kit.
    fn h2_material(path: &str, place: Dx9Place, part: Dx9Part) -> Option<Arc<Dx9Material>> {
        use blam_shade::shader_library::{ShaderLibrary, ShaderLibraryConfig};
        use blam_sim::render_methods::render_method_definitions_halo2::Halo2Shader;
        use blam_sim::tag_files::test_kits::kit;

        use crate::main::load_pool::RequestSink;
        use crate::render::render_world::MaterialStores;
        use crate::render_methods::material_build::PassStore;

        let kit = kit(GameId::Halo2)?;
        let tags = kit.tags();
        let stores = MaterialStores {
            shaders: ShaderLibrary::new(ShaderLibraryConfig::default()),
            passes: PassStore::default(),
            textures: TextureTable::new(kit),
            anisotropy_level: 1.0,
            sink: RequestSink::none(),
        };
        let session = stores.session(&tags);
        let cx = stores.build(GameId::Halo2, &tags, &session);
        let shader = tags.runtime::<Halo2Shader>((b"shad", path), &()).unwrap_or_else(|why| panic!("{path}: {why}"));
        Some(Dx9Material::for_part(&cx, &SurfaceShader::Halo2(shader), place, part, SurfaceInputs::default()).unwrap_or_else(|why| panic!("{path}: {why}")))
    }

    fn of_layer(material: &Dx9Material, layer: Dx9Layer) -> Vec<&Dx9PassPlan> {
        material.entries.iter().filter(|plan| plan.layer == layer).collect()
    }

    /// With the Halo 2 kit: 05b's gondola (`prt_simple`) builds a PRT pass on
    /// an object with PRT; the control: the structure use has none.
    #[test]
    fn kit_gondola_resolves_a_prt_pass() {
        let path = r"scenarios\objects\solo\deltatemple\gondola\shaders\gondola_wall";
        let prt = Dx9Part { prt: PrtKind::Halo2, ..Dx9Part::default() };
        let Some(object) = h2_material(path, Dx9Place::Object, prt) else { return };
        assert!(!of_layer(&object, Dx9Layer::Prt).is_empty(), "no PRT pass on the object");
        let lit = Dx9Part { light: LightKind::PerPixel, ..Dx9Part::default() };
        let structure = h2_material(path, Dx9Place::Structure, lit).expect("the kit");
        assert!(of_layer(&structure, Dx9Layer::Prt).is_empty());
    }

    /// With the Halo 2 kit: 03b's pool water (`nm_nonrefrac_water`) draws
    /// through the kit's own `water_pool_static` vertex shader, and each
    /// stage takes the address state its pass stores on the axes its mode
    /// has: the reflection (stage 1, stored clamp on U, V and W) clamped on U
    /// and V; a 2D stage's W is the stage default, wrap for a bitmap (MCC
    /// Sapien 0x83C3C0 reads 2 axes for modes 0, 5-8, 11, 14 at 0x83C4F5 and
    /// fills the rest at 0x83C6A0). The bump, mask and fresnel are wrapped.
    #[test]
    fn kit_pool_water_reads_its_own_vertex_shader_and_address_states() {
        let path = r"scenarios\shaders\solo\earthcity\new_mombassa\nm_nonrefrac_water";
        let lit = Dx9Part { light: LightKind::PerPixel, ..Dx9Part::default() };
        let Some(water) = h2_material(path, Dx9Place::Structure, lit) else { return };
        let passes = of_layer(&water, Dx9Layer::Transparent);
        let pass = passes.first().expect("a transparent pass");
        let template = pass.description.template.as_ref().expect("the shader's pass");
        assert!(template.vertex_shader.ends_with("water_pool_static"), "{}", template.vertex_shader);
        let (wrap, clamp) = (Some([Dx9Address::Wrap; 3]), Some([Dx9Address::Clamp, Dx9Address::Clamp, Dx9Address::Wrap]));
        let mut addresses: Vec<(u32, Option<[Dx9Address; 3]>)> = pass.description.textures.iter().map(|unit| (unit.slot, unit.address)).collect();
        addresses.sort_by_key(|(slot, _)| *slot);
        assert_eq!(addresses, [(0, wrap), (1, clamp), (2, wrap), (3, wrap)]);
    }

    /// With the Halo 2 kit: 05a's bridge (`delta_bridge`). Its PRT pass
    /// scales the transfer by the shader's own `prt_diffuse_scale`, which
    /// `prt_simple`'s vertex shader reads at `c[18 + 3].x` (the pass's row
    /// 3); the control: the kit sets another value than the default 1. Its
    /// texaccum pass binds the kit's maps, not stand-ins.
    #[test]
    fn kit_05a_bridge_passes_carry_the_shaders_values() {
        use blam_sim::render_methods::render_method_definitions_halo2::Dx9ParameterValue;

        let path = r"scenarios\objects\solo\deltatemple\bridge\shaders\delta_bridge";
        let prt = Dx9Part { prt: PrtKind::Halo2, ..Dx9Part::default() };
        let Some(object) = h2_material(path, Dx9Place::Object, prt) else { return };
        let passes = of_layer(&object, Dx9Layer::Prt);
        let pass = passes.first().expect("a PRT pass");
        let template = pass.description.template.as_ref().expect("the shader's pass");
        let Some((_, Dx9ParameterValue::Value(scale))) = template.parameters.iter().find(|(name, _)| name == "prt_diffuse_scale") else {
            panic!("the bridge sets prt_diffuse_scale: {:?}", template.parameters);
        };
        assert!((scale - 1.0).abs() > 0.1, "control: the kit's value is not the default ({scale})");
        assert_eq!(pass.description.texture_rows[3][0], *scale, "{:?}", pass.description.texture_rows[3]);

        let texaccum = of_layer(&object, Dx9Layer::Texaccum);
        let maps: Vec<&BitmapUse> = texaccum.iter().flat_map(|plan| &plan.description.textures).filter_map(|unit| match &unit.source {
            Dx9TextureSource::Bitmap { bitmap, .. } => Some(bitmap),
            _ => None,
        }).collect();
        assert!(maps.len() >= 2, "the base and detail maps: {maps:?}");
        assert!(maps.iter().all(|bitmap| matches!(bitmap, BitmapUse::Tag(_))), "{maps:?}");
    }

    /// With the Halo 2 kit: a change-color shader (the jackal's legs) has no
    /// texaccum pass; its light albedo layer fills the texaccum target, which
    /// its diffuse light passes read.
    #[test]
    fn jackal_legs_diffuse_reads_its_light_albedo() {
        let Some(legs) = h2_material(r"objects\characters\jackal\shaders\jackal_legs", Dx9Place::Object, Dx9Part::default()) else { return };
        assert!(of_layer(&legs, Dx9Layer::Texaccum).is_empty());
        assert!(!of_layer(&legs, Dx9Layer::LightAlbedo).is_empty(), "a light albedo pass");
        let diffuse = of_layer(&legs, Dx9Layer::LightDiffuse);
        assert!(!diffuse.is_empty(), "a diffuse light pass");
        for plan in diffuse {
            assert!(plan.description.textures.iter().any(|unit| matches!(unit.source, Dx9TextureSource::Texaccum)), "{:?}", plan.entry);
        }
    }

    /// With the Halo CE kit, a10 drawn as the app draws it: the sky is placed
    /// around the eye at 1/1024 of its size (`p' = eye + (p - eye) / 1024`),
    /// so a point 1024 units out lands one unit from the eye and the eye
    /// stays put; the instance's own transform would leave it 1024 out. A
    /// draw without an object takes the default object lighting
    /// (`default_object_lighting`, MCC 0xB28498): each distant light's
    /// direction and color, then its ambient, a light past the count 0.
    #[test]
    fn the_sky_sits_at_the_camera_scaled_down() {
        use crate::harness::world_shot::WorldShot;
        use crate::render::render_instance::DrawableTags;
        use crate::render::render_world::WorldRef;
        use blam_sim::camera::camera_rules::CameraRules;

        let Some(mut shot) = WorldShot::level(GameId::HaloCe, r"levels\a10\a10", None) else { return };
        let input = shot.input(shot.opening_camera().view(&CameraRules::HALO1, [640, 360]));
        let frame = shot.frame(&input);
        let world = &shot.preview.world;
        let refs = WorldRef { assets: &world.assets, instances: &world.instances, objects: &world.objects };
        let eye = frame.view.position;
        let mut checked = 0;
        for (slot, instance) in world.instances.iter().filter(|(_, instance)| instance.tags.intersects(DrawableTags::SKY)) {
            for (part, mesh_part) in refs.mesh(instance.mesh).desc.parts.iter().enumerate() {
                let passes: &dyn std::any::Any = &*refs.material(mesh_part.material).passes;
                let Some(material) = passes.downcast_ref::<Dx9Material>() else { continue };
                let Some(plan) = material.entries.first().filter(|_| material.place == Dx9Place::Sky) else { continue };
                let draw = DrawContext {
                    stage: StageId::Sky, view: &frame.view, world: refs, frame: &frame, instance: slot, instances: &[slot],
                    mesh: instance.mesh, part: part as u32, pass: &plan.pass, overrides: None, effect: None, effect_draw: None, ce_carry: None,
                };
                let mut moment = Moment::new(material, &draw, false);
                let t = moment.transform(material);
                let place = |p: [f32; 3]| -> [f32; 3] { std::array::from_fn(|k| t[k] * p[0] + t[3 + k] * p[1] + t[6 + k] * p[2] + t[9 + k]) };
                let far = place([eye[0] + 1024.0, eye[1], eye[2]]);
                assert!((far[0] - (eye[0] + 1.0)).abs() < 1e-2 && (far[1] - eye[1]).abs() < 1e-2 && (far[2] - eye[2]).abs() < 1e-2, "{far:?}");
                let at = place(eye);
                assert!((0..3).all(|k| (at[k] - eye[k]).abs() < 1e-2), "{at:?}");
                let own = instance.transform;
                let unplaced: [f32; 3] = std::array::from_fn(|k| own[k] * (eye[0] + 1024.0) + own[3 + k] * eye[1] + own[6 + k] * eye[2] + own[9 + k]);
                let off = (0..3).map(|k| (unplaced[k] - eye[k]).powi(2)).sum::<f32>().sqrt();
                assert!(off > 100.0, "control: its own transform leaves the point far out ({off})");

                let light = DEFAULT_OBJECT_LIGHTING;
                let rows = moment.ce_lighting();
                // c21 to c25 as 0x4C2690 writes them and model.vsh reads them.
                assert_eq!(rows, [
                    row4(light.distant[0].direction, 0.0),
                    row4(light.distant[0].color, 0.0),
                    row4(light.distant[1].direction, 0.0),
                    row4(light.distant[1].color, 0.0),
                    row4(light.ambient, 0.0),
                ]);
                moment.ce_light = RenderLighting { distant_light_count: 1, ..DEFAULT_OBJECT_LIGHTING };
                assert_eq!(moment.ce_lighting()[2..4], [[0.0; 4]; 2], "a light past the count is 0");
                checked += 1;
            }
        }
        assert!(checked > 0, "a10 draws a Halo CE sky");
    }

    /// With the Halo CE kit, a10's transparent groups: a draw leaves its maps'
    /// transforms in c15 and on, over the point lights (MCC Sapien `0x753E10`).
    #[test]
    fn a_transparent_group_leaves_its_maps_in_the_games_registers() {
        use crate::harness::world_shot::WorldShot;
        use crate::render::render_world::WorldRef;
        use blam_sim::camera::camera_rules::CameraRules;

        let Some(mut shot) = WorldShot::level(GameId::HaloCe, r"levels\a10\a10", None) else { return };
        let input = shot.input(shot.opening_camera().view(&CameraRules::HALO1, [640, 360]));
        let frame = shot.frame(&input);
        let world = &shot.preview.world;
        let refs = WorldRef { assets: &world.assets, instances: &world.instances, objects: &world.objects };
        let mut checked = 0;
        for (slot, instance) in world.instances.iter() {
            for (part, mesh_part) in refs.mesh(instance.mesh).desc.parts.iter().enumerate() {
                let passes: &dyn std::any::Any = &*refs.material(mesh_part.material).passes;
                let Some(material) = passes.downcast_ref::<Dx9Material>() else { continue };
                for entry in [ce::TRANSPARENT, ce::TRANSPARENT_WATER, ce::IMMEDIATE, ce::DECAL] {
                    let Some(plan) = material.plan(entry).filter(|plan| plan.description.map_registers > 0) else { continue };
                    if !plan.description.channels.iter().any(|on| *on) {
                        continue;
                    }
                    let draw = DrawContext {
                        stage: StageId::Objects, view: &frame.view, world: refs, frame: &frame, instance: slot, instances: &[slot],
                        mesh: instance.mesh, part: part as u32, pass: &plan.pass, overrides: None, effect: None, effect_draw: None, ce_carry: None,
                    };
                    assert!(material.may_write_ce_carry(entry), "{entry:?}");
                    let rows = Moment::new(material, &draw, true).texture_rows(&plan.description);
                    let writes = material.ce_carry_writes(entry, &draw).vertex_c15_c25;
                    for register in 15..13 + usize::from(plan.description.map_registers) {
                        assert_eq!(writes[register - 15], Some(rows[register - 13]), "{entry:?} c{register}");
                    }
                    let queued = matches!(entry, ce::TRANSPARENT | ce::TRANSPARENT_WATER);
                    assert_eq!(writes[6..].iter().all(|row| row.is_some()), queued, "{entry:?}: c21 to c25 are the lights");
                    checked += 1;
                }
            }
        }
        assert!(checked > 0, "a10 draws transparent groups with maps");
    }

    /// With the Halo CE kit, a10's objects: an opaque model pass leaves c15
    /// to c25 as the model upload writes them (MCC Sapien `0x4C2690`): the
    /// point lights, each distant light's direction and color, then the
    /// object's ambient in c25, where `model.vsh` reads `C_LIGHT_AMBIENT`.
    #[test]
    fn a_model_pass_leaves_the_lights_in_the_games_registers() {
        use crate::harness::world_shot::WorldShot;
        use crate::render::render_instance::DrawableTags;
        use crate::render::render_world::WorldRef;
        use blam_sim::camera::camera_rules::CameraRules;

        let Some(mut shot) = WorldShot::level(GameId::HaloCe, r"levels\a10\a10", None) else { return };
        let input = shot.input(shot.opening_camera().view(&CameraRules::HALO1, [640, 360]));
        let frame = shot.frame(&input);
        let world = &shot.preview.world;
        let refs = WorldRef { assets: &world.assets, instances: &world.instances, objects: &world.objects };
        let mut checked = 0;
        for (slot, instance) in world.instances.iter().filter(|(_, instance)| instance.tags.intersects(DrawableTags::OBJECT)) {
            for (part, mesh_part) in refs.mesh(instance.mesh).desc.parts.iter().enumerate() {
                let passes: &dyn std::any::Any = &*refs.material(mesh_part.material).passes;
                let Some(material) = passes.downcast_ref::<Dx9Material>() else { continue };
                if material.place != Dx9Place::Object || !matches!(material.shader, SurfaceShader::Halo1(_)) {
                    continue;
                }
                let Some(plan) = material.plan(ce::OPAQUE).filter(|plan| plan.description.channels.iter().any(|on| *on)) else { continue };
                let draw = DrawContext {
                    stage: StageId::Objects, view: &frame.view, world: refs, frame: &frame, instance: slot, instances: &[slot],
                    mesh: instance.mesh, part: part as u32, pass: &plan.pass, overrides: None, effect: None, effect_draw: None, ce_carry: None,
                };
                let light = Moment::new(material, &draw, true).ce_light;
                let writes = material.ce_carry_writes(ce::OPAQUE, &draw);
                let rows: Vec<[f32; 4]> = writes.vertex_c15_c25[6..].iter().map(|row| row.expect("c21 to c25 are written")).collect();
                assert_eq!(rows[4], row4(light.ambient, 0.0), "c25 is the ambient");
                for (at, distant) in light.distant.iter().enumerate().take(usize::from(light.distant_light_count)) {
                    assert_eq!(rows[2 * at], row4(distant.direction, 0.0), "c{} is distant light {at}'s direction", 21 + 2 * at);
                    assert_eq!(rows[2 * at + 1], row4(distant.color, 0.0), "c{} is distant light {at}'s color", 22 + 2 * at);
                }
                checked += 1;
            }
        }
        assert!(checked > 0, "a10 draws Halo CE models");
    }
}
