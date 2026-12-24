//! Render pipelines by key, built on worker threads: a cold compile costs
//! about 124 ms, so the UI thread never waits on one.
//!
//! Every fixed-function state wgpu bakes into a pipeline is in the key's
//! [`PassState`], packed into small integers so keys hash and compare
//! cheaply. Only the stencil reference and the blend constant stay dynamic
//! (`set_stencil_reference`, `set_blend_constant`); depth bias is pipeline
//! state, an integer in float steps at the fragment's depth.
//!
//! Winding is `FrontFace::Cw`: OpenGL's counter-clockwise under the y flip
//! that keeps OpenGL clip space, and Direct3D's default front face
//! (clockwise) for stages that write Direct3D clip space.
//!
//! What a visible tab waits for is built first, tabs in turns; then what
//! earlier runs drew with ([`crate::rasterizer::pipeline_list`]), as soon as
//! a load has its stages; then what hidden tabs asked for.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError, Weak};
use std::thread::JoinHandle;

use blam_shade::stage::{ShaderId, ShaderStage};

use crate::cache::cache_budget::Owners;
use crate::rasterizer::pipeline_list::{PipelineList, Start};
use crate::rasterizer::rasterizer::Gpu;
use crate::rasterizer::rasterizer_errors::{CreateError, create};
use crate::rasterizer::rasterizer_render_targets::DEPTH_COMPARE;
use crate::rasterizer::rasterizer_shader_modules::{Begin, ModuleKey, ShaderModules, compile};
use crate::render::views::render_view_frame::OwnerId;

/// A vertex buffer layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VertexLayoutId(pub u32);

/// A set of color and depth target formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TargetSetId(pub u32);

const BLEND_FACTORS: [wgpu::BlendFactor; 17] = [
    wgpu::BlendFactor::Zero,
    wgpu::BlendFactor::One,
    wgpu::BlendFactor::Src,
    wgpu::BlendFactor::OneMinusSrc,
    wgpu::BlendFactor::SrcAlpha,
    wgpu::BlendFactor::OneMinusSrcAlpha,
    wgpu::BlendFactor::Dst,
    wgpu::BlendFactor::OneMinusDst,
    wgpu::BlendFactor::DstAlpha,
    wgpu::BlendFactor::OneMinusDstAlpha,
    wgpu::BlendFactor::SrcAlphaSaturated,
    wgpu::BlendFactor::Constant,
    wgpu::BlendFactor::OneMinusConstant,
    wgpu::BlendFactor::Src1,
    wgpu::BlendFactor::OneMinusSrc1,
    wgpu::BlendFactor::Src1Alpha,
    wgpu::BlendFactor::OneMinusSrc1Alpha,
];

const BLEND_OPERATIONS: [wgpu::BlendOperation; 5] = [
    wgpu::BlendOperation::Add,
    wgpu::BlendOperation::Subtract,
    wgpu::BlendOperation::ReverseSubtract,
    wgpu::BlendOperation::Min,
    wgpu::BlendOperation::Max,
];

/// Index 0 is `Always` in stencil keys; 1..=8 follow wgpu's discriminants.
const COMPARE_FUNCTIONS: [wgpu::CompareFunction; 9] = [
    wgpu::CompareFunction::Always,
    wgpu::CompareFunction::Never,
    wgpu::CompareFunction::Less,
    wgpu::CompareFunction::Equal,
    wgpu::CompareFunction::LessEqual,
    wgpu::CompareFunction::Greater,
    wgpu::CompareFunction::NotEqual,
    wgpu::CompareFunction::GreaterEqual,
    wgpu::CompareFunction::Always,
];

const STENCIL_OPERATIONS: [wgpu::StencilOperation; 8] = [
    wgpu::StencilOperation::Keep,
    wgpu::StencilOperation::Zero,
    wgpu::StencilOperation::Replace,
    wgpu::StencilOperation::Invert,
    wgpu::StencilOperation::IncrementClamp,
    wgpu::StencilOperation::DecrementClamp,
    wgpu::StencilOperation::IncrementWrap,
    wgpu::StencilOperation::DecrementWrap,
];

fn index_of<T: PartialEq>(table: &[T], value: &T) -> u32 {
    table.iter().position(|entry| entry == value).unwrap_or(0) as u32
}

fn field(bits: u64, shift: u32, width: u32) -> usize {
    ((bits >> shift) & ((1 << width) - 1)) as usize
}

/// A color target's blend state, packed.
///
/// `0` is no blending (the source replaces the target). Otherwise bit 31 is
/// set and, low bit first: color source factor (5 bits), color destination
/// factor (5), color operation (3), alpha source factor (5), alpha
/// destination factor (5), alpha operation (3). Factors and operations are
/// indices into wgpu's declaration order (`BlendFactor::Zero` = 0 …
/// `OneMinusSrc1Alpha` = 16; `BlendOperation::Add` = 0 … `Max` = 4).
/// wgpu has no constant-alpha factor: OpenGL's `CONSTANT_ALPHA` is
/// `Constant` with a blend constant of (a, a, a, a).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct BlendKey(pub u32);

impl BlendKey {
    /// No blending.
    pub const NONE: Self = Self(0);

    /// `state` packed; `None` is [`Self::NONE`].
    pub fn new(state: Option<wgpu::BlendState>) -> Self {
        let Some(state) = state else { return Self::NONE };
        let component = |c: wgpu::BlendComponent| {
            index_of(&BLEND_FACTORS, &c.src_factor)
                | index_of(&BLEND_FACTORS, &c.dst_factor) << 5
                | index_of(&BLEND_OPERATIONS, &c.operation) << 10
        };
        Self(1 << 31 | component(state.color) | component(state.alpha) << 13)
    }

    /// Source alpha over destination.
    pub fn alpha() -> Self {
        Self::new(Some(wgpu::BlendState::ALPHA_BLENDING))
    }

    /// Source added to destination.
    pub fn additive() -> Self {
        let add = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        };
        Self::new(Some(wgpu::BlendState { color: add, alpha: add }))
    }

    /// The blend state, `None` for no blending.
    pub fn state(self) -> Option<wgpu::BlendState> {
        if self.0 & 1 << 31 == 0 {
            return None;
        }
        let bits = u64::from(self.0);
        let component = |shift: u32| wgpu::BlendComponent {
            src_factor: BLEND_FACTORS.get(field(bits, shift, 5)).copied().unwrap_or(wgpu::BlendFactor::One),
            dst_factor: BLEND_FACTORS.get(field(bits, shift + 5, 5)).copied().unwrap_or(wgpu::BlendFactor::Zero),
            operation: BLEND_OPERATIONS.get(field(bits, shift + 10, 3)).copied().unwrap_or(wgpu::BlendOperation::Add),
        };
        Some(wgpu::BlendState { color: component(0), alpha: component(13) })
    }
}

/// A depth compare function, packed.
///
/// `0` is the renderer's reversed-depth test, [`DEPTH_COMPARE`]
/// (`GreaterEqual`), so a default state tests depth. The others are wgpu's
/// discriminants (`Never` = 1 … `Always` = 8), without 7: that is
/// `GreaterEqual` again, and one test has one key.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct CompareKey(pub u8);

impl CompareKey {
    /// `function` packed.
    pub fn new(function: wgpu::CompareFunction) -> Self {
        if function == DEPTH_COMPARE { Self(0) } else { Self(function as u8) }
    }

    /// The compare function.
    pub fn function(self) -> wgpu::CompareFunction {
        match self.0 {
            0 => DEPTH_COMPARE,
            n => COMPARE_FUNCTIONS.get(usize::from(n)).copied().unwrap_or(DEPTH_COMPARE),
        }
    }
}

/// Stencil state, packed.
///
/// `0` is no stencil. Low bit first: front face compare (4 bits; 0 =
/// `Always`, else wgpu's discriminant), fail, depth-fail and pass operations
/// (3 bits each, wgpu's order `Keep` = 0 … `DecrementWrap` = 7); the back
/// face likewise from bit 13; read mask (8 bits) from bit 26 and write mask
/// (8 bits) from bit 34. The reference is dynamic (`set_stencil_reference`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct StencilKey(pub u64);

impl StencilKey {
    /// No stencil.
    pub const NONE: Self = Self(0);

    /// `state` packed. Masks keep their low 8 bits (the stencil is 8-bit).
    pub fn new(state: &wgpu::StencilState) -> Self {
        let face = |f: &wgpu::StencilFaceState| {
            let compare = if f.compare == wgpu::CompareFunction::Always { 0 } else { f.compare as u64 };
            compare
                | u64::from(index_of(&STENCIL_OPERATIONS, &f.fail_op)) << 4
                | u64::from(index_of(&STENCIL_OPERATIONS, &f.depth_fail_op)) << 7
                | u64::from(index_of(&STENCIL_OPERATIONS, &f.pass_op)) << 10
        };
        Self(
            face(&state.front)
                | face(&state.back) << 13
                | u64::from(state.read_mask & 0xff) << 26
                | u64::from(state.write_mask & 0xff) << 34,
        )
    }

    /// The stencil state.
    pub fn state(self) -> wgpu::StencilState {
        let bits = self.0;
        let face = |shift: u32| wgpu::StencilFaceState {
            compare: COMPARE_FUNCTIONS.get(field(bits, shift, 4)).copied().unwrap_or(wgpu::CompareFunction::Always),
            fail_op: STENCIL_OPERATIONS[field(bits, shift + 4, 3)],
            depth_fail_op: STENCIL_OPERATIONS[field(bits, shift + 7, 3)],
            pass_op: STENCIL_OPERATIONS[field(bits, shift + 10, 3)],
        };
        wgpu::StencilState {
            front: face(0),
            back: face(13),
            read_mask: field(bits, 26, 8) as u32,
            write_mask: field(bits, 34, 8) as u32,
        }
    }
}

/// Face culling: `0` none, `1` front faces, `2` back faces.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct CullKey(pub u8);

impl CullKey {
    pub const NONE: Self = Self(0);
    pub const FRONT: Self = Self(1);
    pub const BACK: Self = Self(2);

    /// The face culled.
    pub fn face(self) -> Option<wgpu::Face> {
        match self.0 {
            1 => Some(wgpu::Face::Front),
            2 => Some(wgpu::Face::Back),
            _ => None,
        }
    }
}

/// Depth bias, packed: the constant (`i32`) in the low 32 bits, the slope
/// scale's `f32` bits in the high 32. The clamp is 0 (none).
///
/// Under reversed depth a bias that pulls a decal toward the camera is
/// positive (stored depth grows toward the eye); one constant step is one
/// float step at the fragment's depth.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct DepthBiasKey(pub u64);

impl DepthBiasKey {
    /// No bias.
    pub const NONE: Self = Self(0);

    /// `constant` and `slope_scale` packed.
    pub fn new(constant: i32, slope_scale: f32) -> Self {
        Self(u64::from(constant as u32) | u64::from(slope_scale.to_bits()) << 32)
    }

    /// The bias state.
    pub fn state(self) -> wgpu::DepthBiasState {
        wgpu::DepthBiasState {
            constant: self.0 as u32 as i32,
            slope_scale: f32::from_bits((self.0 >> 32) as u32),
            clamp: 0.0,
        }
    }
}

const TOPOLOGIES: [wgpu::PrimitiveTopology; 5] = [
    wgpu::PrimitiveTopology::TriangleList,
    wgpu::PrimitiveTopology::TriangleStrip,
    wgpu::PrimitiveTopology::LineList,
    wgpu::PrimitiveTopology::LineStrip,
    wgpu::PrimitiveTopology::PointList,
];

/// Fill or line, and the topology, packed: bits 0–1 the polygon mode (`0`
/// fill, `1` line, `2` point), bits 2–4 the topology (`0` triangle list,
/// `1` triangle strip, `2` line list, `3` line strip, `4` point list).
/// Line mode needs `POLYGON_MODE_LINE`; lines are one pixel wide.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct PolygonKey(pub u8);

impl PolygonKey {
    /// Filled triangle lists.
    pub const FILL: Self = Self(0);
    /// Triangle lists drawn as lines (wireframe).
    pub const LINE: Self = Self(1);

    /// `mode` and `topology` packed.
    pub fn new(mode: wgpu::PolygonMode, topology: wgpu::PrimitiveTopology) -> Self {
        let mode = match mode {
            wgpu::PolygonMode::Fill => 0,
            wgpu::PolygonMode::Line => 1,
            wgpu::PolygonMode::Point => 2,
        };
        Self(mode | (index_of(&TOPOLOGIES, &topology) as u8) << 2)
    }

    /// The polygon mode.
    pub fn mode(self) -> wgpu::PolygonMode {
        match self.0 & 3 {
            1 => wgpu::PolygonMode::Line,
            2 => wgpu::PolygonMode::Point,
            _ => wgpu::PolygonMode::Fill,
        }
    }

    /// The topology.
    pub fn topology(self) -> wgpu::PrimitiveTopology {
        TOPOLOGIES.get(usize::from(self.0 >> 2 & 7)).copied().unwrap_or(wgpu::PrimitiveTopology::TriangleList)
    }
}

/// A pass's fixed-function state.
///
/// `write_mask` holds `wgpu::ColorWrites` bits per target: a default state
/// writes **no** color (for depth-only passes); [`PassState::opaque`] is
/// the state that writes everything.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct PassState {
    pub blend: [BlendKey; 4],
    pub depth_write: bool,
    pub depth_compare: CompareKey,
    pub stencil: StencilKey,
    pub cull: CullKey,
    pub bias: DepthBiasKey,
    pub polygon: PolygonKey,
    pub write_mask: [u8; 4],
}

impl PassState {
    /// Opaque: no blend, depth tested (reversed) and written, every channel
    /// of every target written, back faces culled.
    pub fn opaque() -> Self {
        Self {
            depth_write: true,
            cull: CullKey::BACK,
            write_mask: [wgpu::ColorWrites::ALL.bits() as u8; 4],
            ..Self::default()
        }
    }

    /// Depth only: tested and written, no color.
    pub fn depth_only() -> Self {
        Self { depth_write: true, cull: CullKey::BACK, ..Self::default() }
    }

    /// Blended over what is drawn: `blend` on every target, depth tested
    /// but not written, nothing culled.
    pub fn blended(blend: BlendKey) -> Self {
        Self {
            blend: [blend; 4],
            depth_write: false,
            write_mask: [wgpu::ColorWrites::ALL.bits() as u8; 4],
            ..Self::default()
        }
    }

    /// Target `i`'s color state in `format` (targets past the fourth take
    /// the fourth's state).
    pub fn color_target(&self, i: usize, format: wgpu::TextureFormat) -> wgpu::ColorTargetState {
        let at = i.min(3);
        wgpu::ColorTargetState {
            format,
            blend: if blends(format) { self.blend[at].state() } else { None },
            write_mask: wgpu::ColorWrites::from_bits_truncate(u32::from(self.write_mask[at])),
        }
    }

    /// The depth and stencil state in `format`.
    pub fn depth_stencil(&self, format: wgpu::TextureFormat) -> wgpu::DepthStencilState {
        let stencil = if format.has_stencil_aspect() { self.stencil.state() } else { wgpu::StencilState::default() };
        wgpu::DepthStencilState {
            format,
            depth_write_enabled: format.has_depth_aspect().then_some(self.depth_write),
            depth_compare: format.has_depth_aspect().then_some(self.depth_compare.function()),
            stencil,
            bias: self.bias.state(),
        }
    }

    /// The primitive state: winding `Cw`, the key's cull, mode and topology.
    pub fn primitive(&self) -> wgpu::PrimitiveState {
        let topology = self.polygon.topology();
        wgpu::PrimitiveState {
            topology,
            strip_index_format: topology.is_strip().then_some(wgpu::IndexFormat::Uint32),
            front_face: wgpu::FrontFace::Cw,
            cull_mode: self.cull.face(),
            unclipped_depth: false,
            polygon_mode: self.polygon.mode(),
            conservative: false,
        }
    }

    /// This state drawn into the light of an object alone, target 0, whose alpha
    /// is what the object hides of the backdrop. The games keep other things
    /// there or nothing at all, so a blend's color says what it covers: what it
    /// leaves of the picture it also leaves of the backdrop, and what only adds
    /// light hides nothing. `packed`: the game's own light has no alpha and
    /// reads as 1.
    ///
    /// Surfaces that multiply the picture by a color, and `inv_alpha_blend`,
    /// cannot be told with one number: they leave the count as it is and are
    /// drawn once more by [`Self::keeping_backdrop`].
    pub fn counting_coverage(mut self, packed: bool) -> Self {
        use wgpu::BlendFactor as F;
        let Some(mut blend) = self.blend[0].state() else { return self };
        if packed {
            for factor in [&mut blend.color.src_factor, &mut blend.color.dst_factor] {
                *factor = match *factor {
                    F::DstAlpha => F::One,
                    F::OneMinusDstAlpha => F::Zero,
                    other => other,
                };
            }
        }
        let over = blend.color.dst_factor == F::OneMinusSrcAlpha && blend.color.operation == wgpu::BlendOperation::Add;
        let (src_factor, dst_factor) = if over { (F::One, F::OneMinusSrcAlpha) } else { (F::Zero, F::One) };
        blend.alpha = wgpu::BlendComponent { src_factor, dst_factor, operation: wgpu::BlendOperation::Add };
        self.blend[0] = BlendKey::new(Some(blend));
        let [color, alpha] = [wgpu::ColorWrites::COLOR, wgpu::ColorWrites::ALPHA].map(|writes| writes.bits() as u8);
        if self.write_mask[0] & color != 0 {
            self.write_mask[0] |= alpha;
        }
        self
    }

    /// This state drawn into what an object alone leaves of its backdrop by
    /// color, target 0, cleared to 1: a surface that multiplies the picture by
    /// its color (`multiply`, `double_multiply`) multiplies it alike in color,
    /// and `inv_alpha_blend`, which keeps the source's alpha of the picture,
    /// multiplies its alpha by that. `None`: the state leaves the backdrop to
    /// [`Self::counting_coverage`].
    pub fn keeping_backdrop(mut self) -> Option<Self> {
        use wgpu::BlendFactor as F;
        let blend = self.blend[0].state()?;
        let [color, alpha] = [wgpu::ColorWrites::COLOR, wgpu::ColorWrites::ALPHA].map(|writes| writes.bits() as u8);
        let writes = self.write_mask[0] & color;
        if writes == 0 || blend.color.operation != wgpu::BlendOperation::Add {
            return None;
        }
        let kept = wgpu::BlendComponent { src_factor: F::Zero, dst_factor: F::One, operation: wgpu::BlendOperation::Add };
        let (blend, mask) = match (blend.color.src_factor, blend.color.dst_factor) {
            (F::Dst, F::Zero | F::Src) => (wgpu::BlendState { color: blend.color, alpha: kept }, writes),
            (F::OneMinusSrcAlpha, F::SrcAlpha) => (wgpu::BlendState { color: kept, alpha: wgpu::BlendComponent { dst_factor: F::SrcAlpha, ..kept } }, alpha),
            _ => return None,
        };
        self.blend = [BlendKey::new(Some(blend)), BlendKey::NONE, BlendKey::NONE, BlendKey::NONE];
        self.write_mask = [mask, 0, 0, 0];
        self.depth_write = false;
        Some(self)
    }

    /// [`Self::counting_coverage`] of active camouflage. What it covers comes
    /// from its second draw ([`Self::letting_through`]), so the count starts
    /// again with what is drawn over it.
    pub fn counting_from_nothing(mut self, packed: bool) -> Self {
        use wgpu::BlendFactor as F;
        let replaces = wgpu::BlendComponent { src_factor: F::One, dst_factor: F::Zero, operation: wgpu::BlendOperation::Add };
        if self.blend[0] == BlendKey::NONE {
            self.blend[0] = BlendKey::new(Some(wgpu::BlendState { color: replaces, alpha: replaces }));
        }
        self = self.counting_coverage(packed);
        if let Some(blend) = self.blend[0].state() {
            let alpha = wgpu::BlendComponent { src_factor: F::Zero, ..replaces };
            self.blend[0] = BlendKey::new(Some(wgpu::BlendState { alpha, ..blend }));
        }
        self
    }

    /// Active camouflage drawn over nothing, target 0: its own part of what
    /// it blends.
    pub fn letting_through(mut self) -> Self {
        if let Some(mut blend) = self.blend[0].state() {
            blend.color.dst_factor = wgpu::BlendFactor::Zero;
            self.blend[0] = BlendKey::new(Some(blend));
        }
        self
    }

    /// This state without what a pass into such targets cannot show: the
    /// blend and the mask of a target that is not there, a blend that nothing
    /// is written with, depth and stencil without theirs. Pipelines that draw
    /// alike are one then ([`Shared::build`]).
    fn for_targets(&self, colors: &[Option<wgpu::TextureFormat>], depth: Option<wgpu::TextureFormat>) -> Self {
        let mut state = self.clone();
        for at in 0..4 {
            // Targets past the fourth take the fourth's state.
            let mut into = colors.iter().enumerate().filter(|(i, _)| (*i).min(3) == at).filter_map(|(_, format)| *format).peekable();
            state.write_mask[at] &= wgpu::ColorWrites::ALL.bits() as u8;
            if into.peek().is_none() {
                state.write_mask[at] = 0;
            }
            if state.write_mask[at] == 0 || !into.any(blends) {
                state.blend[at] = BlendKey::NONE;
            }
        }
        if !depth.is_some_and(|format| format.has_depth_aspect()) {
            state.depth_write = false;
            state.depth_compare = CompareKey::default();
            state.bias = DepthBiasKey::NONE;
        }
        if !depth.is_some_and(|format| format.has_stencil_aspect()) || !state.stencil.state().is_enabled() {
            state.stencil = StencilKey::NONE;
        }
        state
    }
}

/// Whether a target of `format` blends. Those that cannot (integer, 32-bit
/// float without the feature) refuse any blend state.
fn blends(format: wgpu::TextureFormat) -> bool {
    matches!(format.sample_type(None, None), Some(wgpu::TextureSampleType::Float { filterable: true }))
}

/// Which bind group layouts a mesh pass has: worked out from their entries,
/// the same in every run ([`crate::rasterizer::rasterizer_constants`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StandardLayoutId(pub(crate) u64);

/// The bind group layout used to build a cached pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PipelineLayoutKey {
    /// A draw that is not prepared yet, or a pipeline of a test.
    Unspecified,
    /// A mesh pass.
    Standard { id: StandardLayoutId },
    Hud { textures: StandardLayoutId, with_pass: bool },
    FullScreen { inputs: usize, constants: Option<wgpu::BufferBindingType> },
    /// Depth and stencil copies each have a fixed layout determined by their shader.
    DepthCopy,
}

/// Everything a render pipeline is made from.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PipelineKey {
    pub vertex: ShaderId,
    pub fragment: Option<ShaderId>,
    pub layout: VertexLayoutId,
    pub bind_layout: PipelineLayoutKey,
    pub targets: TargetSetId,
    pub state: PassState,
}

impl PipelineKey {
    /// Normalize the fixed-function state before looking up or queuing a pipeline.
    pub(crate) fn for_targets(mut self, colors: &[Option<wgpu::TextureFormat>], depth: Option<wgpu::TextureFormat>) -> Self {
        self.state = self.state.for_targets(colors, depth);
        self
    }
}

/// A vertex buffer's layout, owned.
#[derive(Debug, Clone)]
pub struct VertexBufferDesc {
    pub stride: u64,
    pub step: wgpu::VertexStepMode,
    pub attributes: Vec<wgpu::VertexAttribute>,
}

/// What a worker builds a pipeline from.
pub struct PipelineDesc {
    pub label: String,
    pub vertex: Arc<ShaderStage>,
    pub fragment: Option<Arc<ShaderStage>>,
    pub buffers: Vec<VertexBufferDesc>,
    /// The bind group layouts by group (`None` for a gap). Empty: wgpu
    /// derives the layout from the shaders.
    pub bind_group_layouts: Vec<Option<Arc<wgpu::BindGroupLayout>>>,
    /// Color targets by location (`None` for a gap).
    pub color_formats: Vec<Option<wgpu::TextureFormat>>,
    pub depth_format: Option<wgpu::TextureFormat>,
    /// The worker puts the state of the request's [`PipelineKey`] here, so a
    /// key always names the state its pipeline has.
    pub state: PassState,
    /// Samples a pixel; 0 is 1.
    pub sample_count: u32,
}

impl Default for PipelineDesc {
    /// Nothing at all, with a vertex stage that wgpu refuses.
    fn default() -> Self {
        Self {
            label: String::new(),
            vertex: ShaderStage::wgsl("no stage", "", "vs"),
            fragment: None,
            buffers: Vec::new(),
            bind_group_layouts: Vec::new(),
            color_formats: Vec::new(),
            depth_format: None,
            state: PassState::default(),
            sample_count: 0,
        }
    }
}

/// A pipeline's state in the cache.
#[derive(Clone)]
pub enum PipelineState {
    Ready(Arc<wgpu::RenderPipeline>),
    Pending,
    Failed(String),
}

impl std::fmt::Debug for PipelineState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Ready(_) => f.write_str("Ready"),
            Self::Pending => f.write_str("Pending"),
            Self::Failed(why) => write!(f, "Failed({why})"),
        }
    }
}

/// Whether `desc`'s fragment stage writes back its rasterized depth
/// ([`blam_shade::hlsl::emit::SHADED_DEPTH`], for the stages whose text knows
/// it), so the depth test runs after the fragment shades: on Metal, for an
/// opaque pipeline that writes depth without a bias.
///
/// Tested before it shades, an opaque fragment on an Apple GPU is shaded in
/// quads the hardware forms by the timing of the work, not by the pass
/// alone: a still frame drawn twice took its implicit-LOD samples at
/// another level in a few quads, a few values apart (forge_halo's foliage
/// and blended terrain, along triangle edges; with every sample at level 0
/// the frames matched). A fixed-input probe of forge_halo (`run_frame`
/// and a read-back, 2,500 frames) differed in 21 frames without this and
/// in none with it, nor in 6,000 frames under the load of two more. The
/// depth written is the rasterized one, so every depth test and the depth
/// target are unchanged.
///
/// A pipeline that writes no depth keeps its early test: which surface shows
/// was settled before it, and the early test spares it the pixels other
/// surfaces hide (1 to 3 ms of a lit pass). So does a blended one (no
/// fragment of it hides another, and transparents and particles lean on the
/// test), and a biased one keeps the fixed-function depth (a written depth
/// takes no bias).
fn shades_its_depth(backend: wgpu::Backend, desc: &PipelineDesc) -> bool {
    backend == wgpu::Backend::Metal
        && desc.depth_format.is_some_and(|format| format.has_depth_aspect())
        && desc.fragment.is_some()
        && desc.state.depth_write
        && desc.state.bias == DepthBiasKey::NONE
        && desc.color_formats.iter().enumerate().all(|(i, format)| format.is_none_or(|format| desc.state.color_target(i, format).blend.is_none()))
}

/// `desc`'s pipeline out of its compiled stages. `layout`: `None` has wgpu
/// derive it from them.
fn link_pipeline(
    gpu: &Gpu, desc: &PipelineDesc, layout: Option<&wgpu::PipelineLayout>, vertex: &wgpu::ShaderModule, fragment: Option<&wgpu::ShaderModule>,
    driver: Option<&wgpu::PipelineCache>,
) -> wgpu::RenderPipeline {
    let buffers: Vec<Option<wgpu::VertexBufferLayout<'_>>> = desc
        .buffers
        .iter()
        .map(|buffer| {
            Some(wgpu::VertexBufferLayout {
                array_stride: buffer.stride,
                step_mode: buffer.step,
                attributes: &buffer.attributes,
            })
        })
        .collect();
    let targets: Vec<Option<wgpu::ColorTargetState>> = desc
        .color_formats
        .iter()
        .enumerate()
        .map(|(i, format)| format.map(|format| desc.state.color_target(i, format)))
        .collect();
    gpu.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(desc.label.as_str()),
        layout,
        vertex: wgpu::VertexState {
            module: vertex,
            entry_point: Some(desc.vertex.entry()),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &buffers,
        },
        primitive: desc.state.primitive(),
        depth_stencil: desc.depth_format.map(|format| desc.state.depth_stencil(format)),
        multisample: wgpu::MultisampleState { count: desc.sample_count.max(1), mask: !0, alpha_to_coverage_enabled: false },
        fragment: fragment.zip(desc.fragment.as_ref()).map(|(module, stage)| wgpu::FragmentState {
            module,
            entry_point: Some(stage.entry()),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &targets,
        }),
        multiview_mask: None,
        cache: driver,
    })
}

/// What a job makes its pipeline from.
enum Build {
    /// The request's own closure.
    Asked(BuildRequest),
    /// A pipeline of an earlier run, before anything drew with it.
    Recorded(Start),
    /// All there but a module that another worker compiles.
    Described(Box<PipelineDesc>),
}

/// The order within a tab.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Rank {
    /// A frame's full-screen stages: without them it shows nothing.
    First,
    Rest,
    /// Drawn with in an earlier run, not yet in this one.
    Recorded,
}

struct Job {
    key: PipelineKey,
    generation: usize,
    owner: Option<OwnerId>,
    rank: Rank,
    recorded: bool,
    build: Build,
}

type BuildRequest = Box<dyn FnOnce() -> PipelineDesc + Send>;

/// A pipeline's state and the tabs that drew with it (`ResourceCaches::set_owner`).
struct Entry {
    state: PipelineState,
    owners: Owners,
    generation: usize,
    /// Something asked for it. Until then it is only a guess from the list of
    /// earlier runs, which no view waits for.
    asked: bool,
    /// It failed for want of memory: after a trim it is worth another try.
    no_memory: bool,
    replaying: bool,
    /// A draw arrived while a worker was already replaying the disk recipe.
    /// If replay fails, use this draw's own description without losing its request.
    replay_fallback: Option<(Option<OwnerId>, Rank, BuildRequest)>,
}

type PipelineSlot = Arc<Mutex<Weak<wgpu::RenderPipeline>>>;

/// Only ready entries already noted for this owner can bypass the shared
/// map. Weak references leave the cache and its callers in charge of GPU
/// lifetimes.
struct RecentPipeline {
    generation: usize,
    owner: Option<OwnerId>,
    key: PipelineKey,
    pipeline: Weak<wgpu::RenderPipeline>,
}

const RECENT_PIPELINE_BITS: u32 = 6;
thread_local! {
    static RECENT_PIPELINES: RefCell<[Option<RecentPipeline>; 1 << RECENT_PIPELINE_BITS]> =
        const { RefCell::new([const { None }; 1 << RECENT_PIPELINE_BITS]) };
}

fn recent_pipeline_slot(key: &PipelineKey) -> usize {
    // Use the IDs and stencil to select a slot cheaply; a hit still compares
    // the full key, including the bind layout and all fixed-function state.
    let layout_id = match key.bind_layout {
        PipelineLayoutKey::Standard { id } | PipelineLayoutKey::Hud { textures: id, .. } => id.0,
        PipelineLayoutKey::Unspecified | PipelineLayoutKey::FullScreen { .. } | PipelineLayoutKey::DepthCopy => 0,
    };
    let ids = key.vertex.0
        ^ key.fragment.map_or(0, |id| id.0).rotate_left(17)
        ^ (u64::from(key.layout.0) << 32 | u64::from(key.targets.0))
        ^ layout_id
        ^ key.state.stencil.0.rotate_left(41);
    (ids.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - RECENT_PIPELINE_BITS)) as usize
}

fn next_generation() -> usize {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let mut generation = NEXT.load(Ordering::Relaxed);
    loop {
        let next = generation.checked_add(1).expect("pipeline cache generations exhausted");
        match NEXT.compare_exchange_weak(generation, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return generation,
            Err(current) => generation = current,
        }
    }
}

struct Shared {
    /// Module calls / elapsed ns, then layout + link calls / elapsed ns.
    /// Timings overlap across independent workers.
    #[cfg(feature = "test-support")]
    timings: [std::sync::atomic::AtomicU64; 4],
    states: Mutex<HashMap<PipelineKey, Entry>>,
    /// Compiled stages, shared by all pipeline workers of this device.
    modules: ShaderModules,
    /// The layouts of mesh passes: on Direct3D 12 each is a root signature,
    /// and a switch to another one sets every group again.
    layouts: Mutex<HashMap<StandardLayoutId, wgpu::PipelineLayout>>,
    /// Built pipelines under their key with nothing in it that their targets
    /// cannot show ([`PassState::for_targets`]).
    built: Mutex<HashMap<PipelineKey, PipelineSlot>>,
    /// What earlier runs drew with; not set: nothing is kept.
    list: OnceLock<PipelineList>,
    /// An entry has `no_memory` set.
    no_memory: AtomicBool,
    /// Signaled whenever a request finishes.
    done: Condvar,
    pending: AtomicUsize,
    /// Called on the worker whenever a request finishes ([`PipelineCache::on_done`]).
    on_done: Mutex<Option<DoneHook>>,
}

/// What a worker calls when a pipeline is built (or failed): the app's asks
/// egui for a repaint, so a view drawn while pipelines build is drawn again
/// as each lands, however long the compiles take.
pub type DoneHook = Arc<dyn Fn() + Send + Sync>;

/// What became of a job.
enum Outcome {
    Built(Arc<wgpu::RenderPipeline>),
    Failed(CreateError),
    /// The list of earlier runs does not say enough to build it: the draw
    /// that needs it does.
    NotFromTheList,
    /// Another worker compiles a stage of it: it waits beside the queue.
    Aside,
}

/// Why a worker has no module to link.
enum NoModule {
    Refused(CreateError),
    /// Another worker compiles it.
    Busy(ModuleKey),
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Shared {
    fn states(&self) -> MutexGuard<'_, HashMap<PipelineKey, Entry>> {
        lock(&self.states)
    }

    /// Build `job`'s pipeline, or find that an equal one is there.
    fn build(&self, gpu: &Gpu, queue: &Queue, job: Job) -> Outcome {
        let Job { key, generation, owner, rank, recorded, build } = job;
        let mut desc = match build {
            Build::Asked(build) => Box::new(build()),
            Build::Recorded(start) => match self.list.get().and_then(|list| list.describe(gpu, &start)) {
                Some(desc) => Box::new(desc),
                None => return Outcome::NotFromTheList,
            },
            Build::Described(desc) => desc,
        };
        let equal = key.clone().for_targets(&desc.color_formats, desc.depth_format);
        desc.state = equal.state.clone();
        let linked = Arc::clone(lock(&self.built).entry(equal).or_default());
        if let Some(pipeline) = lock(&linked).upgrade() {
            if !recorded && let Some(list) = self.list.get() {
                list.note(&key, &desc);
            }
            return Outcome::Built(pipeline);
        }

        let shaded_depth = shades_its_depth(gpu.info.backend, &desc);
        let compiled = self.module(gpu, queue, &desc.vertex, false).and_then(|vertex| {
            let fragment = desc.fragment.as_ref().map(|stage| self.module(gpu, queue, stage, shaded_depth)).transpose()?;
            Ok((vertex, fragment))
        });
        let (vertex, fragment) = match compiled {
            Ok(modules) => modules,
            Err(NoModule::Refused(error)) => return Outcome::Failed(error),
            Err(NoModule::Busy(module)) => {
                queue.put_aside(module, Job { key, generation, owner, rank, recorded, build: Build::Described(desc) }, &self.modules);
                return Outcome::Aside;
            }
        };

        let list = self.list.get();
        // The modules may have finished on another worker. Check again while
        // holding this pipeline's slot, so unrelated pipelines still link in parallel.
        let mut slot = lock(&linked);
        let pipeline = match slot.upgrade() {
            Some(pipeline) => pipeline,
            None => {
                #[cfg(feature = "test-support")]
                let start = std::time::Instant::now();
                let made = self.layout(gpu, key.bind_layout, &desc).and_then(|layout| {
                    create(gpu, || link_pipeline(gpu, &desc, layout.as_ref(), &vertex, fragment.as_ref(), list.and_then(PipelineList::driver)))
                });
                #[cfg(feature = "test-support")]
                {
                    self.timings[2].fetch_add(1, Ordering::Relaxed);
                    self.timings[3].fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                let pipeline = match made {
                    Ok(pipeline) => Arc::new(pipeline),
                    Err(error) => return Outcome::Failed(error),
                };
                *slot = Arc::downgrade(&pipeline);
                pipeline
            }
        };
        drop(slot);
        if !recorded && let Some(list) = list {
            list.note(&key, &desc);
        }
        Outcome::Built(pipeline)
    }

    /// `stage` compiled, by this worker or before.
    fn module(&self, gpu: &Gpu, queue: &Queue, stage: &ShaderStage, shaded_depth: bool) -> Result<wgpu::ShaderModule, NoModule> {
        let key = ModuleKey::new(stage, shaded_depth);
        let made = match self.modules.begin(key) {
            Begin::Done(made) => made,
            Begin::Busy => return Err(NoModule::Busy(key)),
            Begin::Mine => {
                #[cfg(feature = "test-support")]
                let start = std::time::Instant::now();
                let made = compile(gpu, stage, key);
                #[cfg(feature = "test-support")]
                {
                    self.timings[0].fetch_add(1, Ordering::Relaxed);
                    self.timings[1].fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                self.modules.finish(key, stage.source().text().len(), &made);
                queue.module_is_done(key);
                made
            }
        };
        made.map_err(NoModule::Refused)
    }

    /// The pipeline layout of `desc`'s groups; `None` for wgpu to derive it.
    /// One for all passes laid out alike: their id is made of the entries.
    fn layout(&self, gpu: &Gpu, key: PipelineLayoutKey, desc: &PipelineDesc) -> Result<Option<wgpu::PipelineLayout>, CreateError> {
        let id = match key {
            PipelineLayoutKey::Standard { id } => Some(id),
            PipelineLayoutKey::Unspecified | PipelineLayoutKey::Hud { .. } | PipelineLayoutKey::FullScreen { .. } | PipelineLayoutKey::DepthCopy => None,
        };
        if id.is_none() && desc.bind_group_layouts.is_empty() {
            return Ok(None);
        }
        let mut layouts = id.map(|_| lock(&self.layouts));
        if let Some(layout) = layouts.as_ref().zip(id).and_then(|(layouts, id)| layouts.get(&id)) {
            return Ok(Some(layout.clone()));
        }
        let groups: Vec<Option<&wgpu::BindGroupLayout>> = desc.bind_group_layouts.iter().map(|layout| layout.as_deref()).collect();
        let layout = create(gpu, || {
            gpu.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(desc.label.as_str()),
                bind_group_layouts: &groups,
                immediate_size: 0,
            })
        })?;
        if let Some((layouts, id)) = layouts.as_mut().zip(id) {
            layouts.insert(id, layout.clone());
        }
        Ok(Some(layout))
    }
}

/// What one tab waits for.
struct Lane {
    /// `None`: no tab's (a harness, a built-in stage), always in sight.
    owner: Option<OwnerId>,
    /// The app frame this tab was last drawn in, or loaded for.
    seen: u64,
    /// By [`Rank`], in the order they came.
    jobs: [VecDeque<Job>; 3],
}

impl Lane {
    /// The tabs of the present app frame are known only at its end: the last
    /// one counts as well.
    fn in_sight(&self, frame: u64) -> bool {
        self.owner.is_none() || self.seen + 1 >= frame
    }
}

#[derive(Default)]
struct Jobs {
    lanes: Vec<Lane>,
    /// The lane that is asked next.
    turn: usize,
    /// The app frame, by [`PipelineCache::begin_frame`].
    frame: u64,
    /// Jobs that wait for a module another worker compiles.
    aside: Vec<(ModuleKey, Job)>,
    closed: bool,
}

impl Jobs {
    fn len(&self) -> usize {
        self.aside.len() + self.lanes.iter().flat_map(|lane| &lane.jobs).map(VecDeque::len).sum::<usize>()
    }

    /// The queue for `job`: its tab's, by its rank.
    fn queue_of(&mut self, job: &Job) -> &mut VecDeque<Job> {
        let at = match self.lanes.iter().position(|lane| lane.owner == job.owner) {
            Some(at) => at,
            None => {
                self.lanes.push(Lane { owner: job.owner, seen: self.frame, jobs: Default::default() });
                self.lanes.len() - 1
            }
        };
        &mut self.lanes[at].jobs[job.rank as usize]
    }

    fn push(&mut self, job: Job) {
        self.queue_of(&job).push_back(job);
    }

    /// Before the others: it had its turn already.
    fn push_again(&mut self, job: Job) {
        self.queue_of(&job).push_front(job);
    }

    /// The tabs in sight before the others, by rank, and of one rank in turns.
    fn next(&mut self) -> Option<Job> {
        let lanes = self.lanes.len();
        for in_sight in [true, false] {
            for rank in [Rank::First, Rank::Rest, Rank::Recorded] {
                for step in 0..lanes {
                    let at = (self.turn + step) % lanes;
                    let lane = &mut self.lanes[at];
                    if lane.in_sight(self.frame) == in_sight
                        && let Some(job) = lane.jobs[rank as usize].pop_front()
                    {
                        self.turn = at + 1;
                        return Some(job);
                    }
                }
            }
        }
        None
    }

    /// `owner` waits for `key` too, which is queued already: it moves to that
    /// tab's queue where it is reached sooner there. Nothing if a worker has it.
    fn hurry(&mut self, key: &PipelineKey, generation: usize, owner: Option<OwnerId>, rank: Rank) {
        if let Some((_, job)) = self.aside.iter_mut().find(|(_, job)| job.key == *key && job.generation == generation) {
            (job.owner, job.rank) = (owner, job.rank.min(rank));
            return;
        }
        let frame = self.frame;
        let job = self.lanes.iter_mut().find_map(|lane| {
            let in_sight = lane.in_sight(frame);
            lane.jobs.iter_mut().find_map(|jobs| {
                let at = jobs.iter().position(|job| job.key == *key && job.generation == generation && (!in_sight || rank < job.rank))?;
                jobs.remove(at)
            })
        });
        let Some(mut job) = job else { return };
        (job.owner, job.rank) = (owner, job.rank.min(rank));
        self.push(job);
    }

    /// Forget the jobs of `gone`, and `owner`'s queue: what other tabs wait
    /// for in it goes on as no tab's. How many went.
    fn release(&mut self, owner: OwnerId, gone: &HashSet<PipelineKey>) -> usize {
        let before = self.len();
        self.aside.retain(|(_, job)| !gone.contains(&job.key));
        for jobs in self.lanes.iter_mut().flat_map(|lane| lane.jobs.iter_mut()) {
            jobs.retain(|job| !gone.contains(&job.key));
        }
        let went = before - self.len();
        for (_, job) in self.aside.iter_mut().filter(|(_, job)| job.owner == Some(owner)) {
            job.owner = None;
        }
        if let Some(at) = self.lanes.iter().position(|lane| lane.owner == Some(owner)) {
            for mut job in self.lanes.remove(at).jobs.into_iter().flatten() {
                job.owner = None;
                self.push(job);
            }
        }
        went
    }
}

#[derive(Default)]
struct Queue {
    jobs: Mutex<Jobs>,
    /// Signaled when a job is queued or the queue closes.
    work: Condvar,
}

impl Queue {
    fn jobs(&self) -> MutexGuard<'_, Jobs> {
        lock(&self.jobs)
    }

    /// The next job, waiting for one; `None` once closed: the cache is
    /// dropped, so each worker ends after its current job and what is still
    /// queued is never built.
    fn next(&self) -> Option<Job> {
        let mut jobs = self.jobs();
        loop {
            if jobs.closed {
                return None;
            }
            if let Some(job) = jobs.next() {
                return Some(job);
            }
            jobs = self.work.wait(jobs).unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Keep `job` until the worker that compiles `module` is through, and
    /// take another meanwhile.
    fn put_aside(&self, module: ModuleKey, job: Job, modules: &ShaderModules) {
        let mut jobs = self.jobs();
        // Asked under the lock that `module_is_done` takes after the module
        // is there: it cannot be missed.
        if modules.is_busy(module) {
            jobs.aside.push((module, job));
        } else {
            jobs.push_again(job);
        }
    }

    /// Jobs that waited for `module` go on.
    fn module_is_done(&self, module: ModuleKey) {
        let mut jobs = self.jobs();
        let (ready, waiting): (Vec<_>, Vec<_>) = std::mem::take(&mut jobs.aside).into_iter().partition(|(of, _)| *of == module);
        jobs.aside = waiting;
        let any = !ready.is_empty();
        for (_, job) in ready.into_iter().rev() {
            jobs.push_again(job);
        }
        drop(jobs);
        if any {
            self.work.notify_all();
        }
    }
}

/// Pipelines by key, built by worker threads from requests.
pub struct PipelineCache {
    gpu: Gpu,
    shared: Arc<Shared>,
    queue: Arc<Queue>,
    workers: Vec<JoinHandle<()>>,
    /// The tab drawing now ([`Self::set_owner`]).
    owner: Option<OwnerId>,
    /// Unique across caches and changed on every release, including releases
    /// that leave shared pipelines alive but remove one of their owners.
    generation: usize,
}

impl PipelineCache {
    /// Workers for this machine: its cores but two, which are the UI's and the
    /// loads', at least two and at most eight (240 passes took 31, 13 and 10 s
    /// on one, four and eight).
    pub fn threads() -> usize {
        std::thread::available_parallelism().map_or(2, |cores| cores.get().saturating_sub(2).clamp(2, 8))
    }

    pub fn new(gpu: &Gpu, threads: usize) -> Self {
        let shared = Arc::new(Shared {
            #[cfg(feature = "test-support")]
            timings: Default::default(),
            states: Mutex::default(),
            modules: ShaderModules::default(),
            layouts: Mutex::default(),
            built: Mutex::default(),
            list: OnceLock::new(),
            no_memory: AtomicBool::new(false),
            done: Condvar::new(),
            pending: AtomicUsize::new(0),
            on_done: Mutex::new(None),
        });
        let queue = Arc::new(Queue::default());
        let workers = (0..threads.max(1))
            .map(|n| {
                let (gpu, shared, queue) = (gpu.clone(), shared.clone(), queue.clone());
                std::thread::Builder::new()
                    .name(format!("pipeline worker {n}"))
                    .spawn(move || worker(&gpu, &shared, &queue))
                    .expect("a pipeline worker thread")
            })
            .collect();
        Self { gpu: gpu.clone(), shared, queue, workers, owner: None, generation: next_generation() }
    }

    /// Keep the list of pipelines drawn with in `folder`, a folder of the
    /// app's own data (never a kit), and start those of earlier runs as their
    /// stages arrive ([`Self::stage_arrived`]). Once, before the first
    /// request: it reads one file, on Vulkan two. Without it nothing is kept.
    pub fn keep_list_in(&self, folder: &Path) {
        let _ = self.shared.list.get_or_init(|| PipelineList::open(&self.gpu, folder));
    }

    /// A load has made `stage`: the pipelines earlier runs drew with it start
    /// to build once all of their stages are here, for the tab set by
    /// [`Self::set_owner`]. No view waits for one before it draws with it.
    pub fn stage_arrived(&self, stage: &Arc<ShaderStage>) {
        let Some(list) = self.shared.list.get() else { return };
        let starts = list.arrived(stage);
        if starts.is_empty() {
            return;
        }
        let mut states = self.shared.states();
        let mut jobs = self.queue.jobs();
        if jobs.closed {
            return;
        }
        for start in starts {
            let key = start.key();
            if states.contains_key(&key) {
                continue;
            }
            let mut owners = Owners::default();
            owners.note(self.owner);
            let entry = Entry {
                state: PipelineState::Pending, owners, generation: self.generation, asked: false, no_memory: false,
                replaying: true, replay_fallback: None,
            };
            states.insert(key.clone(), entry);
            self.shared.pending.fetch_add(1, Ordering::SeqCst);
            jobs.push(Job { key, generation: self.generation, owner: self.owner, rank: Rank::Recorded, recorded: true, build: Build::Recorded(start) });
        }
        drop(jobs);
        self.queue.work.notify_all();
    }

    /// Start an app frame: what the tabs drawn in this one and the last wait
    /// for is built before what hidden tabs asked for.
    pub(crate) fn begin_frame(&self) {
        self.queue.jobs().frame += 1;
    }

    /// Note what is requested or found from now on as `owner`'s (`None`: no
    /// tab's, kept), a tab in sight.
    pub fn set_owner(&mut self, owner: Option<OwnerId>) {
        self.owner = owner;
        let mut jobs = self.queue.jobs();
        let frame = jobs.frame;
        if let Some(lane) = jobs.lanes.iter_mut().find(|lane| lane.owner == owner) {
            lane.seen = frame;
        }
    }

    /// Let go of the pipelines only `owner` (a closed tab) drew with: built
    /// or failed ones are dropped, queued ones taken off the queue (never
    /// built), and one a worker is building is dropped when it lands. How
    /// many went.
    pub fn release(&mut self, owner: OwnerId) -> u64 {
        self.generation = next_generation();
        if let Some(list) = self.shared.list.get() {
            list.forget_stages();
        }
        let mut states = self.shared.states();
        let gone: HashSet<PipelineKey> =
            states.iter_mut().filter_map(|(key, entry)| entry.owners.release(owner).then(|| key.clone())).collect();
        states.retain(|key, _| !gone.contains(key));
        for entry in states.values_mut() {
            if let Some((waiting, _, _)) = &mut entry.replay_fallback
                && *waiting == Some(owner)
            {
                *waiting = None;
            }
        }
        let unqueued = self.queue.jobs().release(owner, &gone);
        self.shared.pending.fetch_sub(unqueued, Ordering::SeqCst);
        drop(states);
        lock(&self.shared.built).retain(|_, slot| Arc::strong_count(slot) > 1 || lock(slot).strong_count() > 0);
        if unqueued > 0 {
            self.shared.done.notify_all();
        }
        gone.len() as u64
    }

    /// Whether a pipeline failed for want of memory since the last
    /// [`Self::retry_without_memory`].
    pub(crate) fn lacked_memory(&self) -> bool {
        self.shared.no_memory.load(Ordering::Relaxed)
    }

    /// Forget the pipelines that found no memory: the next draw asks for them
    /// again. After a trim that gave some back.
    pub(crate) fn retry_without_memory(&mut self) {
        if self.shared.no_memory.swap(false, Ordering::Relaxed) {
            self.shared.states().retain(|_, entry| !entry.no_memory);
        }
    }

    pub(crate) fn take_ready_modules(&self) -> Vec<wgpu::ShaderModule> {
        self.shared.modules.take_ready()
    }

    /// Only called with no preview panes and after worker drain. Linked
    /// pipelines own their handles independently of these lookup tables.
    pub(crate) fn take_idle_compiler_state(&self) -> impl Send + 'static {
        let modules = self.take_ready_modules();
        let layouts = std::mem::take(&mut *lock(&self.shared.layouts));
        let replay = self.shared.list.get().map(PipelineList::take_idle_bindings);
        (modules, layouts, replay)
    }

    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn layout_stats(&self) -> [usize; 3] {
        let [reads, replay] = self.shared.list.get().map_or([0; 2], PipelineList::replay_counts);
        [lock(&self.shared.layouts).len(), reads, replay]
    }

    #[cfg(feature = "test-support")]
    pub(crate) fn worker_timings(&self) -> [u64; 4] {
        self.shared.timings.each_ref().map(|counter| counter.load(Ordering::Relaxed))
    }

    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn module_stats(&self) -> (usize, usize) {
        self.shared.modules.stats()
    }

    /// Whether `key` is held, noting no use (a test's look).
    #[cfg(test)]
    fn has(&self, key: &PipelineKey) -> bool {
        self.shared.states().contains_key(key)
    }

    /// Requests waiting for a worker, not yet started.
    #[cfg(any(test, feature = "test-support"))]
    pub fn queued(&self) -> usize {
        self.queue.jobs().len()
    }

    /// The pipeline for `key`, or `Pending` while a worker builds it from
    /// `build`. `build` runs on the worker, never here.
    pub fn get_or_request(&self, key: &PipelineKey, build: impl FnOnce() -> PipelineDesc + Send + 'static) -> PipelineState {
        self.request(key, build, Rank::Rest)
    }

    /// [`Self::get_or_request`], built before what the same tab did not ask
    /// this way: a frame's full-screen stages (its post chain and composite),
    /// so a view whose materials are still building shows what is built rather
    /// than the clear color.
    pub fn get_or_request_first(&self, key: &PipelineKey, build: impl FnOnce() -> PipelineDesc + Send + 'static) -> PipelineState {
        self.request(key, build, Rank::First)
    }

    fn request(&self, key: &PipelineKey, build: impl FnOnce() -> PipelineDesc + Send + 'static, rank: Rank) -> PipelineState {
        let mut states = self.shared.states();
        if let Some(entry) = states.get_mut(key) {
            if entry.replaying && entry.replay_fallback.is_none() {
                entry.replay_fallback = Some((self.owner, rank, Box::new(build)));
            }
            return self.use_entry(key, entry, rank);
        }
        let state = {
            let mut jobs = self.queue.jobs();
            if jobs.closed {
                PipelineState::Failed("the pipeline workers have stopped".to_owned())
            } else {
                let build = Build::Asked(Box::new(build));
                jobs.push(Job { key: key.clone(), generation: self.generation, owner: self.owner, rank, recorded: false, build });
                self.shared.pending.fetch_add(1, Ordering::SeqCst);
                PipelineState::Pending
            }
        };
        self.queue.work.notify_one();
        let mut owners = Owners::default();
        owners.note(self.owner);
        states.insert(key.clone(), Entry {
            state: state.clone(), owners, generation: self.generation, asked: true, no_memory: false,
            replaying: false, replay_fallback: None,
        });
        state
    }

    /// The state of a known `key`, noted as the drawing tab's. Still queued
    /// for another tab, or only expected, it is moved up.
    fn use_entry(&self, key: &PipelineKey, entry: &mut Entry, rank: Rank) -> PipelineState {
        let joins = !entry.asked || self.owner.is_some_and(|owner| !entry.owners.has(owner));
        entry.owners.note(self.owner);
        entry.asked = true;
        if joins && matches!(entry.state, PipelineState::Pending) {
            self.queue.jobs().hurry(key, entry.generation, self.owner, rank);
        }
        entry.state.clone()
    }

    /// Call `hook` (on a worker) each time a request finishes.
    pub fn on_done(&self, hook: DoneHook) {
        *lock(&self.shared.on_done) = Some(hook);
    }

    /// Pipelines requested so far, built, building or failed: what the
    /// cache holds.
    pub fn len(&self) -> usize {
        self.shared.states().len()
    }

    /// Whether it holds none ([`Self::len`] is zero).
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Requests not yet built.
    pub fn pending(&self) -> usize {
        self.shared.pending.load(Ordering::SeqCst)
    }

    /// The pipelines the tab drawing now uses ([`Self::set_owner`]), and how
    /// many of them are not yet built: one tab's level never waits for
    /// another tab's, nor for what is only expected. With no tab drawing, the
    /// whole cache's.
    pub fn held_and_pending(&self) -> (usize, usize) {
        let Some(owner) = self.owner else { return (self.len(), self.pending()) };
        self.shared.states().values().filter(|entry| entry.asked && entry.owners.has(owner)).fold((0, 0), |(held, pending), entry| {
            (held + 1, pending + usize::from(matches!(entry.state, PipelineState::Pending)))
        })
    }

    /// `key`'s state now, without requesting it (noted as the drawing
    /// tab's, as a request is). `None` as well for one that is only expected
    /// and not built yet: it is still to be asked for.
    pub fn peek(&self, key: &PipelineKey) -> Option<PipelineState> {
        RECENT_PIPELINES.try_with(|recent| {
            let mut recent = recent.borrow_mut();
            let slot = &mut recent[recent_pipeline_slot(key)];
            if let Some(entry) = slot
                && entry.generation == self.generation
                && entry.owner == self.owner
                && entry.key == *key
                && let Some(pipeline) = entry.pipeline.upgrade()
            {
                return Some(PipelineState::Ready(pipeline));
            }
            let state = self.peek_shared(key)?;
            if let PipelineState::Ready(pipeline) = &state {
                *slot = Some(RecentPipeline {
                    generation: self.generation,
                    owner: self.owner,
                    key: key.clone(),
                    pipeline: Arc::downgrade(pipeline),
                });
            }
            Some(state)
        }).unwrap_or_else(|_| self.peek_shared(key))
    }

    fn peek_shared(&self, key: &PipelineKey) -> Option<PipelineState> {
        let mut states = self.shared.states();
        let entry = states.get_mut(key)?;
        if !entry.asked && matches!(entry.state, PipelineState::Pending) {
            return None;
        }
        Some(self.use_entry(key, entry, Rank::Rest))
    }

    /// Request `key` and wait for its worker. Never on the UI thread: for
    /// tests, snapshots and loading jobs.
    #[cfg(any(test, feature = "test-support"))]
    pub fn get_blocking(&self, key: &PipelineKey, build: impl FnOnce() -> PipelineDesc + Send + 'static) -> PipelineState {
        let _ = self.get_or_request(key, build);
        let mut states = self.shared.states();
        loop {
            match states.get(key).map(|entry| &entry.state) {
                Some(PipelineState::Pending) => {
                    states = self.shared.done.wait(states).unwrap_or_else(PoisonError::into_inner);
                }
                Some(state) => return state.clone(),
                None => return PipelineState::Failed("the request vanished".to_owned()),
            }
        }
    }

    /// Wait until no request is pending.
    pub fn wait_idle(&self) {
        let mut states = self.shared.states();
        while self.pending() > 0 {
            states = self.shared.done.wait(states).unwrap_or_else(PoisonError::into_inner);
        }
    }
}

fn worker(gpu: &Gpu, shared: &Shared, queue: &Queue) {
    while let Some(job) = queue.next() {
        let (key, generation, recorded) = (job.key.clone(), job.generation, job.recorded);
        // A backend or translator panic must also retire its pending job,
        // otherwise no later loading gate on this device could open.
        let outcome = catch_unwind(AssertUnwindSafe(|| shared.build(gpu, queue, job)))
            .unwrap_or_else(|_| Outcome::Failed(CreateError::Invalid("the pipeline's build panicked".to_owned())));
        let no_memory = matches!(outcome, Outcome::Failed(CreateError::OutOfMemory));
        let state = match outcome {
            Outcome::Aside => continue,
            Outcome::Built(pipeline) => Some(PipelineState::Ready(pipeline)),
            // What was only expected never fails: a draw that needs it asks
            // with what it knows itself.
            Outcome::Failed(_) if recorded => None,
            Outcome::Failed(error) => Some(PipelineState::Failed(error.to_string())),
            Outcome::NotFromTheList => None,
        };
        let mut states = shared.states();
        // Its tabs can close and the same key can be requested again before
        // this build lands. Only publish to the entry that queued it.
        let ours = states.get_mut(&key).filter(|entry| entry.generation == generation);
        if let Some(entry) = ours {
            entry.replaying = false;
            let fallback = entry.replay_fallback.take();
            if let Some(state) = state {
                (entry.state, entry.no_memory) = (state, no_memory);
                if no_memory {
                    shared.no_memory.store(true, Ordering::Relaxed);
                }
            } else if let Some((owner, rank, build)) = fallback {
                queue.jobs().push(Job { key, generation, owner, rank, recorded: false, build: Build::Asked(build) });
                queue.work.notify_one();
                continue;
            } else {
                states.remove(&key);
            }
        }
        let idle = shared.pending.fetch_sub(1, Ordering::SeqCst) == 1;
        drop(states);
        shared.done.notify_all();
        let hook = lock(&shared.on_done).clone();
        if let Some(hook) = hook {
            hook();
        }
        if idle && let Some(list) = shared.list.get() {
            list.save(false);
        }
    }
}

impl Drop for PipelineCache {
    fn drop(&mut self) {
        // Closing the queue ends each worker after its current job.
        self.queue.jobs().closed = true;
        self.queue.work.notify_all();
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
        if let Some(list) = self.shared.list.get() {
            list.save(true);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every blend state round-trips through its key, and distinct states
    /// make distinct keys.
    #[test]
    fn blend_keys_round_trip() {
        let mut keys = std::collections::HashSet::new();
        let mut count = 0;
        for (i, &src) in BLEND_FACTORS.iter().enumerate() {
            for &dst in BLEND_FACTORS.iter().skip(i % 3).step_by(3) {
                for &operation in &BLEND_OPERATIONS {
                    let color = wgpu::BlendComponent { src_factor: src, dst_factor: dst, operation };
                    let alpha = wgpu::BlendComponent { src_factor: dst, dst_factor: src, operation: wgpu::BlendOperation::Max };
                    let state = wgpu::BlendState { color, alpha };
                    let key = BlendKey::new(Some(state));
                    assert_eq!(key.state(), Some(state));
                    assert!(keys.insert(key), "{state:?} collides");
                    count += 1;
                }
            }
        }
        assert!(count > 400);
        assert_eq!(BlendKey::NONE.state(), None);
        assert_ne!(BlendKey::alpha(), BlendKey::additive());
    }

    /// Stencil, compare, bias and polygon keys round-trip; their zero values
    /// mean off, the reversed test, no bias and filled triangle lists.
    #[test]
    fn state_keys_round_trip() {
        let face = wgpu::StencilFaceState {
            compare: wgpu::CompareFunction::Equal,
            fail_op: wgpu::StencilOperation::Zero,
            depth_fail_op: wgpu::StencilOperation::DecrementWrap,
            pass_op: wgpu::StencilOperation::Replace,
        };
        let state = wgpu::StencilState { front: face, back: wgpu::StencilFaceState::IGNORE, read_mask: 0x0f, write_mask: 0xf0 };
        assert_eq!(StencilKey::new(&state).state(), state);
        assert_eq!(StencilKey::NONE.state(), wgpu::StencilState::default());
        assert!(!StencilKey::NONE.state().is_enabled());

        for n in (1..=8u8).filter(|n| *n != wgpu::CompareFunction::GreaterEqual as u8) {
            let function = CompareKey(n).function();
            assert_eq!(CompareKey::new(function), CompareKey(n));
        }
        assert_eq!(CompareKey::default().function(), wgpu::CompareFunction::GreaterEqual);
        assert_eq!(CompareKey::new(wgpu::CompareFunction::GreaterEqual), CompareKey::default(), "one test, one key");

        let bias = DepthBiasKey::new(-84, 1.5).state();
        assert_eq!((bias.constant, bias.slope_scale, bias.clamp), (-84, 1.5, 0.0));
        assert!(!DepthBiasKey::NONE.state().is_enabled());

        let polygon = PolygonKey::new(wgpu::PolygonMode::Line, wgpu::PrimitiveTopology::TriangleStrip);
        assert_eq!((polygon.mode(), polygon.topology()), (wgpu::PolygonMode::Line, wgpu::PrimitiveTopology::TriangleStrip));
        assert_eq!(PolygonKey::FILL.topology(), wgpu::PrimitiveTopology::TriangleList);
        assert_eq!(PassState::opaque().primitive().strip_index_format, None);
        assert_eq!(PassState { polygon, ..PassState::opaque() }.primitive().strip_index_format, Some(wgpu::IndexFormat::Uint32));
    }

    /// The default state writes no color; the opaque one writes all of it.
    #[test]
    fn only_the_opaque_state_writes_color() {
        let format = wgpu::TextureFormat::Rgba16Float;
        assert_eq!(PassState::default().color_target(0, format).write_mask, wgpu::ColorWrites::empty());
        assert_eq!(PassState::opaque().color_target(0, format).write_mask, wgpu::ColorWrites::ALL);
        assert_eq!(PassState::opaque().color_target(7, format).write_mask, wgpu::ColorWrites::ALL);
        // An integer target drops the blend instead of failing validation.
        assert_eq!(PassState::blended(BlendKey::alpha()).color_target(0, wgpu::TextureFormat::R32Uint).blend, None);
        assert!(PassState::blended(BlendKey::alpha()).color_target(0, format).blend.is_some());
    }

    #[test]
    fn metal_depth_write_back_only_applies_to_opaque_unbiased_depth_writes() {
        let color = wgpu::TextureFormat::Rgba16Float;
        let mut desc = PipelineDesc {
            fragment: Some(ShaderStage::wgsl("test", "", "fs")),
            color_formats: vec![Some(color)],
            depth_format: Some(wgpu::TextureFormat::Depth32Float),
            state: PassState::opaque(),
            ..PipelineDesc::default()
        };
        let writes_back = |desc: &PipelineDesc| shades_its_depth(wgpu::Backend::Metal, desc);
        assert!(writes_back(&desc));
        assert!(!shades_its_depth(wgpu::Backend::Vulkan, &desc));
        desc.state.depth_write = false;
        assert!(!writes_back(&desc));
        desc.state.depth_write = true;
        desc.state.bias = DepthBiasKey::new(1, 0.0);
        assert!(!writes_back(&desc));
        desc.state.bias = DepthBiasKey::NONE;
        desc.state.blend[0] = BlendKey::alpha();
        assert!(!writes_back(&desc));
        desc.color_formats[0] = Some(wgpu::TextureFormat::R32Uint);
        assert!(writes_back(&desc));
        desc.depth_format = Some(wgpu::TextureFormat::Stencil8);
        assert!(!writes_back(&desc));
        desc.depth_format = Some(wgpu::TextureFormat::Depth32Float);
        desc.fragment = None;
        assert!(!writes_back(&desc));
    }

    fn test_key(id: u64) -> PipelineKey {
        PipelineKey {
            vertex: ShaderId(id),
            fragment: None,
            layout: VertexLayoutId(id as u32),
            bind_layout: PipelineLayoutKey::Unspecified,
            targets: TargetSetId(id as u32),
            state: PassState::opaque(),
        }
    }

    /// An object's light keeps in its alpha what the object hides, whatever the
    /// game's own blend does there.
    #[test]
    fn an_objects_light_counts_its_coverage() {
        use wgpu::BlendFactor as F;
        let part = |src_factor, dst_factor| wgpu::BlendComponent { src_factor, dst_factor, operation: wgpu::BlendOperation::Add };
        let color_only = wgpu::ColorWrites::COLOR.bits() as u8;
        let counted = |src, dst, packed| {
            let blend = BlendKey::new(Some(wgpu::BlendState { color: part(src, dst), alpha: part(src, dst) }));
            let state = PassState { blend: [blend; 4], write_mask: [color_only; 4], ..PassState::default() }.counting_coverage(packed);
            assert_eq!((state.blend[1], state.write_mask[1]), (blend, color_only), "only the light counts");
            assert_eq!(state.write_mask[0], wgpu::ColorWrites::ALL.bits() as u8);
            state.blend[0].state().expect("it still blends")
        };
        let (over, kept) = (part(F::One, F::OneMinusSrcAlpha), part(F::Zero, F::One));
        for (src, dst, alpha) in [
            (F::SrcAlpha, F::OneMinusSrcAlpha, over),
            (F::One, F::OneMinusSrcAlpha, over),
            (F::One, F::One, kept),
            (F::SrcAlpha, F::One, kept),
            (F::Dst, F::Zero, kept),
        ] {
            assert_eq!(counted(src, dst, true), wgpu::BlendState { color: part(src, dst), alpha });
        }
        // The game's packed light reads as opaque.
        assert_eq!(counted(F::DstAlpha, F::One, true).color, part(F::One, F::One));
        assert_eq!(counted(F::DstAlpha, F::One, false).color, part(F::DstAlpha, F::One));
        let unseen = PassState { write_mask: [0; 4], blend: [BlendKey::alpha(); 4], ..PassState::default() };
        assert_eq!(unseen.counting_coverage(true).write_mask, [0; 4]);
        assert_eq!(PassState::opaque().counting_coverage(true), PassState::opaque());
    }

    /// A surface that multiplies the picture multiplies what it leaves of the
    /// backdrop alike, by color; `inv_alpha_blend` by its alpha; any other
    /// leaves it to the count in the light's alpha.
    #[test]
    fn a_surface_that_multiplies_keeps_the_backdrop_by_color() {
        use wgpu::BlendFactor as F;
        let part = |src_factor, dst_factor| wgpu::BlendComponent { src_factor, dst_factor, operation: wgpu::BlendOperation::Add };
        let all = wgpu::ColorWrites::ALL.bits() as u8;
        let [color, alpha] = [wgpu::ColorWrites::COLOR, wgpu::ColorWrites::ALPHA].map(|writes| writes.bits() as u8);
        let kept = |src, dst| {
            let blend = BlendKey::new(Some(wgpu::BlendState { color: part(src, dst), alpha: part(src, dst) }));
            PassState { blend: [blend; 4], write_mask: [all; 4], depth_write: true, ..PassState::default() }.keeping_backdrop()
        };
        for (src, dst) in [(F::Dst, F::Zero), (F::Dst, F::Src)] {
            let state = kept(src, dst).expect("a multiply keeps the backdrop");
            assert_eq!(state.blend[0].state(), Some(wgpu::BlendState { color: part(src, dst), alpha: part(F::Zero, F::One) }));
            assert_eq!(state.write_mask, [color, 0, 0, 0]);
            assert!(!state.depth_write);
        }
        let inverse = kept(F::OneMinusSrcAlpha, F::SrcAlpha).expect("inv_alpha_blend keeps the backdrop");
        assert_eq!(inverse.blend[0].state().map(|blend| blend.alpha), Some(part(F::Zero, F::SrcAlpha)));
        assert_eq!(inverse.write_mask, [alpha, 0, 0, 0]);
        for (src, dst) in [(F::SrcAlpha, F::OneMinusSrcAlpha), (F::One, F::One), (F::One, F::OneMinusSrcAlpha), (F::SrcAlpha, F::One)] {
            assert_eq!(kept(src, dst), None, "{src:?} {dst:?}");
        }
        assert_eq!(PassState::opaque().keeping_backdrop(), None);
        let unseen = PassState { write_mask: [alpha; 4], ..kept(F::Dst, F::Zero).expect("a multiply") };
        assert_eq!(unseen.keeping_backdrop(), None);
    }

    /// What a pass into its targets cannot show is not in its state; what it
    /// can show stays.
    #[test]
    fn a_state_holds_nothing_its_targets_lack() {
        let hdr = wgpu::TextureFormat::Rgba16Float;
        let stencil = StencilKey::new(&wgpu::StencilState {
            front: wgpu::StencilFaceState { compare: wgpu::CompareFunction::Equal, ..wgpu::StencilFaceState::IGNORE },
            back: wgpu::StencilFaceState::IGNORE,
            read_mask: 0xff,
            write_mask: 0,
        });
        let state = PassState { depth_write: true, bias: DepthBiasKey::new(3, 1.0), stencil, ..PassState::blended(BlendKey::alpha()) };
        let (all, none, alpha) = (wgpu::ColorWrites::ALL.bits() as u8, 0, BlendKey::alpha());
        let raw = PipelineKey { state: state.clone(), ..test_key(1) };

        let one = state.for_targets(&[Some(hdr)], Some(wgpu::TextureFormat::Depth32FloatStencil8));
        assert_eq!((one.blend, one.write_mask), ([alpha, BlendKey::NONE, BlendKey::NONE, BlendKey::NONE], [all, none, none, none]));
        assert_eq!((one.depth_write, one.bias, one.stencil), (true, state.bias, stencil));

        let gap = state.for_targets(&[Some(wgpu::TextureFormat::R32Uint), None, Some(hdr)], Some(wgpu::TextureFormat::Depth32Float));
        assert_eq!((gap.blend[0], gap.blend[2], gap.write_mask), (BlendKey::NONE, alpha, [all, none, all, none]));
        assert_eq!((gap.depth_write, gap.stencil), (true, StencilKey::NONE), "no stencil in the format");

        let fifth = state.for_targets(&[None, None, None, None, Some(hdr)], None);
        assert_eq!((fifth.blend[3], fifth.write_mask), (alpha, [none, none, none, all]), "the fifth target takes the fourth's state");
        assert_eq!((fifth.depth_write, fifth.bias, fifth.stencil), (false, DepthBiasKey::NONE, StencilKey::NONE));

        let equivalent = PipelineKey { state: PassState { blend: [BlendKey::NONE; 4], stencil: StencilKey::NONE, ..state }, ..raw };
        assert_eq!(raw.for_targets(&[], None), equivalent.for_targets(&[], None));

        let masked = PassState { write_mask: [0; 4], stencil: StencilKey::new(&wgpu::StencilState::default()), ..state };
        assert_eq!(masked.for_targets(&[Some(hdr)], Some(wgpu::TextureFormat::Depth32FloatStencil8)).blend, [BlendKey::NONE; 4]);
    }

    fn job(id: u64, owner: Option<u64>, rank: Rank) -> Job {
        Job { key: test_key(id), generation: 0, owner: owner.map(OwnerId), rank, recorded: false, build: Build::Asked(Box::new(PipelineDesc::default)) }
    }

    fn order(jobs: &mut Jobs) -> Vec<u64> {
        std::iter::from_fn(|| jobs.next()).map(|job| job.key.vertex.0).collect()
    }

    /// The tabs in sight take turns, full-screen stages before the rest and
    /// what is only expected last; a tab not drawn any more comes after all of
    /// that.
    #[test]
    fn what_is_in_sight_is_built_first_and_tabs_take_turns() {
        let mut jobs = Jobs::default();
        for id in [10, 11, 12] {
            jobs.push(job(id, Some(1), Rank::Rest));
        }
        jobs.push(job(13, Some(1), Rank::Recorded));
        jobs.push(job(20, Some(2), Rank::Rest));
        jobs.push(job(21, Some(2), Rank::First));
        jobs.push(job(30, None, Rank::Rest));
        assert_eq!(order(&mut jobs), [21, 30, 10, 20, 11, 12, 13]);

        jobs.push(job(1, Some(1), Rank::First));
        jobs.push(job(2, Some(2), Rank::Recorded));
        jobs.push(job(3, None, Rank::Recorded));
        jobs.frame = 5;
        for lane in &mut jobs.lanes {
            lane.seen = if lane.owner == Some(OwnerId(2)) { 4 } else { 0 };
        }
        let order = order(&mut jobs);
        assert_eq!(order.last(), Some(&1), "tab 1 was last drawn long ago: {order:?}");
        assert_eq!(order.len(), 3);
    }

    /// A tab that needs what a hidden one asked for does not wait behind it,
    /// and a draw that needs what was only expected brings its own build.
    #[test]
    fn a_job_moves_to_the_tab_that_reaches_it_sooner() {
        let mut jobs = Jobs::default();
        jobs.push(job(1, Some(1), Rank::Rest));
        jobs.push(job(2, Some(1), Rank::Rest));
        jobs.push(job(3, Some(2), Rank::Recorded));
        let owner_of = |jobs: &Jobs, id| {
            jobs.lanes.iter().flat_map(|lane| &lane.jobs).flatten().find(|job| job.key == test_key(id)).map(|job| (job.owner, job.rank))
        };
        jobs.hurry(&test_key(1), 0, Some(OwnerId(2)), Rank::Rest);
        assert_eq!(owner_of(&jobs, 1), Some((Some(OwnerId(1)), Rank::Rest)), "its tab is in sight as well");
        jobs.frame = 9;
        jobs.lanes[1].seen = 9;
        jobs.hurry(&test_key(1), 0, Some(OwnerId(2)), Rank::Rest);
        jobs.hurry(&test_key(3), 0, Some(OwnerId(2)), Rank::First);
        jobs.hurry(&test_key(8), 0, Some(OwnerId(2)), Rank::First);
        assert_eq!(owner_of(&jobs, 1), Some((Some(OwnerId(2)), Rank::Rest)));
        assert_eq!(owner_of(&jobs, 3), Some((Some(OwnerId(2)), Rank::First)));
        assert_eq!(order(&mut jobs), [3, 1, 2]);
    }

    /// A job whose stage another worker compiles waits beside the queue, not
    /// on a thread, and goes on before the others when the stage is there.
    #[test]
    fn a_job_waits_for_a_module_beside_the_queue() {
        let (queue, modules) = (Queue::default(), ShaderModules::default());
        let stage = ShaderStage::wgsl("test", "fn a() {}", "a");
        let module = ModuleKey::new(&stage, false);
        assert!(matches!(modules.begin(module), Begin::Mine));
        queue.put_aside(module, job(1, None, Rank::Rest), &modules);
        queue.put_aside(module, job(2, None, Rank::Rest), &modules);
        queue.jobs().push(job(3, None, Rank::Rest));
        assert_eq!(queue.jobs().len(), 3);
        assert_eq!(queue.next().map(|job| job.key), Some(test_key(3)));
        assert!(queue.jobs().next().is_none());

        queue.jobs().push(job(4, None, Rank::Rest));
        modules.finish(module, 0, &Err(CreateError::Invalid("a test".to_owned())));
        queue.module_is_done(module);
        assert_eq!(order(&mut queue.jobs()), [1, 2, 4]);
        // Done between the two looks at it: the job does not wait for ever.
        queue.put_aside(module, job(5, None, Rank::Rest), &modules);
        assert_eq!(order(&mut queue.jobs()), [5]);
    }

    fn depth_only() -> PipelineDesc {
        PipelineDesc {
            vertex: ShaderStage::wgsl("test", "@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }", "vs"),
            depth_format: Some(wgpu::TextureFormat::Depth32Float),
            ..PipelineDesc::default()
        }
    }

    /// Keys that differ in nothing their targets show give one pipeline.
    #[test]
    fn equal_pipelines_are_built_once() {
        let Some(gpu) = crate::harness::device::gpu_for("equal_pipelines_are_built_once") else { return };
        let cache = PipelineCache::new(gpu, 1);
        let key = test_key(1);
        let same = PipelineKey { state: PassState { blend: [BlendKey::alpha(); 4], ..key.state }, ..key };
        let other = PipelineKey { state: PassState { cull: CullKey::NONE, ..key.state }, ..key };
        let ready = |key: &PipelineKey| match cache.get_blocking(key, depth_only) {
            PipelineState::Ready(pipeline) => pipeline,
            state => panic!("{state:?}"),
        };
        let pipeline = ready(&key);
        assert!(Arc::ptr_eq(&pipeline, &ready(&same)));
        assert!(!Arc::ptr_eq(&pipeline, &ready(&other)));
    }

    #[test]
    fn recent_pipeline_peeks_respect_key_owner_and_cache_lifetime() {
        let Some(gpu) = crate::harness::device::gpu_for("recent_pipeline_peeks_respect_key_owner_and_cache_lifetime") else { return };
        let mut cache = PipelineCache::new(gpu, 1);
        let key = test_key(1);
        cache.set_owner(Some(OwnerId(1)));
        let PipelineState::Ready(pipeline) = cache.get_blocking(&key, depth_only) else { panic!("the depth-only pipeline builds") };
        let assert_ready = |cache: &PipelineCache| {
            let Some(PipelineState::Ready(found)) = cache.peek(&key) else { panic!("the pipeline is cached") };
            assert!(Arc::ptr_eq(&found, &pipeline));
        };
        assert_ready(&cache);
        assert_ready(&cache);

        let colliding_key = PipelineKey { state: PassState { cull: CullKey::NONE, ..key.state.clone() }, ..key.clone() };
        assert_eq!(recent_pipeline_slot(&key), recent_pipeline_slot(&colliding_key));
        assert!(cache.peek(&colliding_key).is_none());
        let mut replacement = PipelineCache::new(gpu, 1);
        replacement.set_owner(Some(OwnerId(1)));
        assert!(replacement.peek(&key).is_none(), "a new cache has no old pipelines");

        cache.set_owner(Some(OwnerId(2)));
        assert_ready(&cache);
        cache.set_owner(Some(OwnerId(1)));
        assert_ready(&cache);
        assert_eq!(cache.release(OwnerId(1)), 0, "a peek recorded tab 2");
        assert_ready(&cache);
        assert_eq!(cache.release(OwnerId(2)), 0, "a peek after release recorded tab 1 again");
        assert_ready(&cache);

        std::thread::scope(|scope| {
            let (to_main, from_reader) = std::sync::mpsc::channel();
            let (to_reader, from_main) = std::sync::mpsc::channel::<PipelineCache>();
            let reader_key = &key;
            let reader = scope.spawn(move || {
                assert_ready(&cache);
                to_main.send(cache).unwrap_or_else(|_| panic!("return the cache"));
                let cache = from_main.recv().expect("resume the reader");
                assert!(cache.peek(reader_key).is_none(), "another thread's release invalidated this reader's hit");
            });
            let mut cache = from_reader.recv().expect("the reader filled its recent slot");
            assert_eq!(cache.release(OwnerId(1)), 1);
            assert!(cache.peek(&key).is_none(), "a caller still holding the pipeline cannot revive it");
            to_reader.send(cache).unwrap_or_else(|_| panic!("send the released cache back"));
            reader.join().expect("the reader saw the release");
        });
    }

    /// Releasing a closed tab drops its pipelines, built or not: a queued
    /// request leaves the queue unbuilt, and one a worker is building
    /// cannot publish over a replacement. Another tab's and one requested
    /// with no tab stay, and nothing is left pending.
    #[test]
    fn releasing_a_tab_drops_its_pipelines_and_unqueues_its_requests() {
        let Some(gpu) = crate::harness::device::gpu_for("releasing_a_tab_drops_its_pipelines_and_unqueues_its_requests") else { return };
        let mut cache = PipelineCache::new(gpu, 1);
        // The one worker is held on tab 1's first request while the rest queue.
        let (release_worker, held) = std::sync::mpsc::channel::<()>();
        let (started, worker_started) = std::sync::mpsc::channel::<()>();
        cache.set_owner(Some(OwnerId(1)));
        let _ = cache.get_or_request(&test_key(1), move || {
            let _ = started.send(());
            let _ = held.recv();
            PipelineDesc::default()
        });
        worker_started.recv().expect("the worker takes the first request");
        let _ = cache.get_or_request(&test_key(2), PipelineDesc::default);
        let _ = cache.get_or_request(&test_key(3), PipelineDesc::default);
        cache.set_owner(Some(OwnerId(2)));
        let _ = cache.get_or_request(&test_key(3), PipelineDesc::default);
        let _ = cache.get_or_request(&test_key(4), PipelineDesc::default);
        cache.set_owner(None);
        let _ = cache.get_or_request(&test_key(5), PipelineDesc::default);
        assert_eq!((cache.len(), cache.queued(), cache.pending()), (5, 4, 5));
        // What each tab waits for: its own and the shared one.
        for (owner, waits) in [(Some(1), (3, 3)), (Some(2), (2, 2)), (Some(9), (0, 0)), (None, (5, 5))] {
            cache.set_owner(owner.map(OwnerId));
            assert_eq!(cache.held_and_pending(), waits, "{owner:?}");
        }
        assert_eq!(cache.release(OwnerId(1)), 2, "tab 1's own: the one building and the one queued");
        assert_eq!(cache.queued(), 3, "the shared request stays queued for tab 2");
        assert!(!cache.has(&test_key(2)) && !cache.has(&test_key(1)));
        assert_eq!(cache.pending(), 4, "the one building still counts until it lands");

        cache.set_owner(Some(OwnerId(2)));
        let (release_replacement, replacement_held) = std::sync::mpsc::channel::<()>();
        let (replacement_started, replacement_running) = std::sync::mpsc::channel::<()>();
        let _ = cache.get_or_request_first(&test_key(1), move || {
            let _ = replacement_started.send(());
            let _ = replacement_held.recv();
            PipelineDesc::default()
        });
        release_worker.send(()).expect("the held build");
        replacement_running.recv().expect("the worker takes the replacement request");
        assert!(matches!(cache.peek(&test_key(1)), Some(PipelineState::Pending)), "the released build must not publish to the replacement");
        assert_eq!(cache.pending(), 4);
        release_replacement.send(()).expect("the held replacement");
        cache.wait_idle();
        assert_eq!(cache.len(), 4);
        assert_eq!(cache.held_and_pending(), (3, 0), "built or failed for good, tab 2 waits for none");
        assert!(matches!(cache.peek(&test_key(1)), Some(PipelineState::Failed(_))), "the replacement publishes its own result");
        assert!(cache.has(&test_key(3)) && cache.has(&test_key(4)) && cache.has(&test_key(5)));
        assert_eq!(cache.release(OwnerId(2)), 3);
        assert_eq!(cache.len(), 1, "requested with no tab: kept");
        assert_eq!(cache.pending(), 0);
    }

    /// The done hook is called once for each finished request, a built
    /// pipeline and a failed one alike; asking again for a known key calls
    /// nothing. Control: a cache without a hook builds the same.
    #[test]
    fn the_pipeline_cache_calls_its_done_hook_per_request() {
        let Some(gpu) = crate::harness::device::gpu_for("the_pipeline_cache_calls_its_done_hook_per_request") else { return };
        let cache = PipelineCache::new(gpu, 2);
        let (tx, rx) = std::sync::mpsc::channel();
        let tx = Mutex::new(tx);
        cache.on_done(Arc::new(move || {
            let _ = lock(&tx).send(());
        }));
        let _ = cache.get_or_request(&test_key(11), depth_only);
        // No vertex stage: the build fails.
        let _ = cache.get_or_request(&test_key(12), PipelineDesc::default);
        let _ = cache.get_or_request(&test_key(11), depth_only);
        for _ in 0..2 {
            rx.recv_timeout(std::time::Duration::from_secs(60)).expect("the hook is called per finished request");
        }
        assert!(rx.recv_timeout(std::time::Duration::from_millis(300)).is_err(), "one call per request, not more");
        assert!(matches!(cache.peek(&test_key(11)), Some(PipelineState::Ready(_))));
        assert!(matches!(cache.peek(&test_key(12)), Some(PipelineState::Failed(_))));

        let plain = PipelineCache::new(gpu, 2);
        assert!(matches!(plain.get_blocking(&test_key(11), depth_only), PipelineState::Ready(_)));
    }

    const INSTANCES_WGSL: &str = r"
struct Out { @builtin(position) position: vec4<f32>, @location(0) @interpolate(flat) id: u32 }
@vertex fn vs(@location(0) id: u32) -> Out {
    let x = f32(id % 512u);
    let y = f32(id / 512u);
    let ndc = vec2<f32>((x + 0.5) / 512.0 * 2.0 - 1.0, 1.0 - (y + 0.5) / 400.0 * 2.0);
    return Out(vec4<f32>(ndc, 0.5, 1.0), id);
}
@fragment fn fs(in: Out) -> @location(0) vec4<f32> {
    let id = in.id;
    return vec4<f32>(f32(id & 255u), f32((id >> 8u) & 255u), f32((id >> 16u) & 255u), 255.0) / 255.0;
}
";

    const INSTANCE_SIZE: [u32; 2] = [512, 400];

    /// Draw `ids` as one instanced point draw, each on pixel `id`.
    fn draw_instances(gpu: &Gpu, cache: &PipelineCache, ids: &[u32]) -> Vec<u8> {
        let bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
        let buffer = gpu.buffer_with_contents("instances", &bytes, wgpu::BufferUsages::VERTEX);
        let state = PassState {
            cull: CullKey::NONE,
            depth_write: false,
            polygon: PolygonKey::new(wgpu::PolygonMode::Fill, wgpu::PrimitiveTopology::PointList),
            ..PassState::opaque()
        };
        let key = PipelineKey { fragment: Some(ShaderId(401)), state, ..test_key(400) };
        let pipeline = match cache.get_blocking(&key, || PipelineDesc {
            label: "instances".into(),
            vertex: ShaderStage::wgsl("instances", INSTANCES_WGSL, "vs"),
            fragment: Some(ShaderStage::wgsl("instances", INSTANCES_WGSL, "fs")),
            buffers: vec![VertexBufferDesc {
                stride: 4,
                step: wgpu::VertexStepMode::Instance,
                attributes: wgpu::vertex_attr_array![0 => Uint32].to_vec(),
            }],
            color_formats: vec![Some(wgpu::TextureFormat::Rgba8Unorm)],
            ..PipelineDesc::default()
        }) {
            PipelineState::Ready(pipeline) => pipeline,
            other => panic!("the instance pipeline: {other:?}"),
        };
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("instances"),
            size: wgpu::Extent3d { width: INSTANCE_SIZE[0], height: INSTANCE_SIZE[1], depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("instances") });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("instances"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_vertex_buffer(0, buffer.slice(..));
            pass.draw(0..1, 0..ids.len() as u32);
        }
        gpu.queue.submit([encoder.finish()]);
        crate::rasterizer::rasterizer_readback::read_back(gpu, &texture, wgpu::TextureAspect::All, 0, 0).expect("the texture reads back")
    }

    /// Covered pixels, and covered pixels whose color isn't their own index
    /// or lie at or past `n`.
    fn instance_errors(pixels: &[u8], n: usize) -> (usize, usize) {
        let mut covered = 0;
        let mut wrong = 0;
        for (i, p) in pixels.as_chunks::<4>().0.iter().enumerate() {
            if p[3] == 0 {
                continue;
            }
            covered += 1;
            let id = usize::from(p[0]) | usize::from(p[1]) << 8 | usize::from(p[2]) << 16;
            if id != i || i >= n {
                wrong += 1;
            }
        }
        (covered, wrong)
    }

    /// 200,000 instances in one draw, each on its own pixel: exactly 200,000
    /// pixels are covered, each in its instance's color. A correctness check
    /// only, nothing is timed. Must fail: a draw one instance short, and an
    /// instance whose record was altered.
    #[test]
    fn two_hundred_thousand_instances_draw_in_one_call() {
        let Some(gpu) = crate::harness::device::gpu_for("two_hundred_thousand_instances_draw_in_one_call") else { return };
        let cache = PipelineCache::new(gpu, 1);
        let n = 200_000;
        let mut ids: Vec<u32> = (0..n as u32).collect();
        // Draw order is not pixel order.
        let mut seed = 7u64;
        for i in (1..ids.len()).rev() {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            ids.swap(i, (seed >> 33) as usize % (i + 1));
        }
        assert_eq!(instance_errors(&draw_instances(gpu, &cache, &ids), n), (n, 0));

        let short = instance_errors(&draw_instances(gpu, &cache, &ids[..n - 1]), n);
        assert_ne!(short.0, n, "a draw one instance short covered {n} pixels");
        let mut altered = ids.clone();
        altered[1234] = altered[1234].wrapping_add(n as u32);
        let altered = instance_errors(&draw_instances(gpu, &cache, &altered), n);
        assert!(altered.1 > 0 || altered.0 != n, "an altered instance went unseen");
    }
}
