//! A frame's description: its targets and stages.
//!
//! A frame is data: an ordered list of stages, each naming the targets it
//! renders to, what it clears, which drawables it selects (by tag and part
//! kind), the material entry point their passes come from, and the order
//! it draws them in. Reordering the list reorders the frame.

use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use blam_shade::stage::{ShaderId, ShaderStage};
use blam_shade::uniform_writer::UniformValue;
use blam_sim::objects::object_placement::ObjectIndex;
use blam_sim::render::render_view::View;

use crate::rasterizer::rasterizer::DeviceBound;
use crate::rasterizer::rasterizer_errors::CreateError;
use crate::rasterizer::{Gpu, GpuTexture, PassState};
use crate::render::render_frame_graph::GraphCaps;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_instance::DrawableTags;
use crate::render::render_mesh::PartKind;
use crate::render::render_visibility::VisibleSet;
use crate::render::render_visibility_reach::ReachInstanceOrder;
use crate::render::views::render_view_frame::ViewFrame;
use crate::render_methods::engine_rows::ExternTexture;
use crate::render_methods::render_method_submit::{EntryName, MaterialTexture};

/// A target a stage reads or writes: the picture's light, the finished
/// picture, the depth, or one of the frame's own ([`FrameDesc::targets`]).
/// A stage that names a target no feature declared is an error of the frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum TargetRef {
    Hdr,
    Ldr,
    Depth,
    Frame(TargetId),
}

impl TargetRef {
    /// The target's number in the key of a texture that stands for it.
    pub fn index(self) -> u32 {
        match self {
            Self::Hdr => 0,
            Self::Ldr => 1,
            Self::Depth => 2,
            Self::Frame(id) => 3 + id as u32,
        }
    }

    /// The target with this number; only [`Self::index`] makes them.
    pub fn from_index(index: u32) -> Self {
        match index {
            0 => Self::Hdr,
            1 => Self::Ldr,
            2 => Self::Depth,
            frame => Self::Frame(TargetId::ALL[(frame - 3) as usize]),
        }
    }
}

/// A target the frame makes for itself. Each is its own texture, however
/// many share its format and size.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetDesc {
    pub id: TargetId,
    /// The declared format. Halo 4's two shaft targets can resolve to
    /// 8 bits on a device that cannot render to 16-bit UNORM.
    pub format: wgpu::TextureFormat,
    /// A stage's attachments must all be one size (a shadow map of its own
    /// size takes a depth target of that size too).
    pub size: TargetSize,
}

/// How large a frame target is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TargetSize {
    /// The view's own size.
    View,
    /// `1/n` of the view each way, to the nearest pixel: `floor(side / n +
    /// 0.5)`, at least 1, always of the view's side and never of another
    /// target's (Reach sapien `0x140B82960`, Halo 3 and Halo 4 the same). 0
    /// and 1 are the view's size.
    Divided(u32),
    Fixed([u32; 2]),
    FixedMipChain { size: [u32; 2], levels: u8 },
}

impl TargetSize {
    /// The size in pixels for a view of `view` pixels.
    pub(crate) fn at(self, view: [u32; 2]) -> [u32; 2] {
        match self {
            Self::View | Self::Divided(0 | 1) => view,
            Self::Divided(n) => view.map(|side| ((f64::from(side) / f64::from(n) + 0.5).floor() as u32).max(1)),
            Self::Fixed(size) | Self::FixedMipChain { size, .. } => size,
        }
    }

    pub(crate) fn mip_levels(self) -> u32 {
        match self {
            Self::FixedMipChain { levels, .. } => u32::from(levels),
            Self::View | Self::Divided(_) | Self::Fixed(_) => 1,
        }
    }
}

impl TargetDesc {
    /// A target of the view's size.
    pub const fn full(id: TargetId, format: wgpu::TextureFormat) -> Self {
        Self { id, format, size: TargetSize::View }
    }

    /// A target of its own size, whatever the view's.
    pub const fn sized(id: TargetId, format: wgpu::TextureFormat, size: [u32; 2]) -> Self {
        Self { id, format, size: TargetSize::Fixed(size) }
    }

    /// A fixed-size color texture whose levels can each be rendered into.
    pub const fn mipmapped(id: TargetId, format: wgpu::TextureFormat, size: [u32; 2], levels: u8) -> Self {
        Self { id, format, size: TargetSize::FixedMipChain { size, levels } }
    }

    /// A target `1/divisor` of the view each way ([`TargetSize::Divided`]).
    pub const fn divided(id: TargetId, format: wgpu::TextureFormat, divisor: u32) -> Self {
        Self { id, format, size: TargetSize::Divided(divisor) }
    }
}

/// The targets one stage renders to, and those it reads (a full-screen
/// stage's inputs, bound as textures 0, 1, ... in that order).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TargetSet {
    pub color: Vec<TargetRef>,
    pub depth: Option<TargetRef>,
    pub inputs: Vec<TargetRef>,
}

/// What a stage clears its targets to; `None` keeps what is there.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ClearValues {
    pub color: Option<[f64; 4]>,
    pub depth: Option<f32>,
    pub stencil: Option<u32>,
}

/// How a stage reads a target outside [`TargetSet::inputs`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Read {
    /// A shader of ours samples it.
    Sample,
    /// Only its dimensions are asked for (`textureDimensions`).
    Size,
    /// A material of the stage samples it.
    Material,
}

/// What an attachment holds before the stage, when it does not clear.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Content {
    /// The stage needs what is there.
    #[default]
    Keep,
    /// The stage promises to write every pixel of every color target without
    /// reading it: no blend, no discard, the full target. The executor never
    /// guesses it.
    Overwrite,
}

/// Which parts a stage draws.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PassFilter {
    #[default]
    All,
    Opaque,
    Transparent,
    Only(PartKind),
}

impl PassFilter {
    pub fn admits(self, kind: PartKind) -> bool {
        match self {
            Self::All => true,
            Self::Opaque => kind == PartKind::Opaque,
            Self::Transparent => kind == PartKind::Transparent,
            Self::Only(part) => kind == part,
        }
    }

    /// Whether the level's Transparents toggle hides this stage.
    pub fn is_transparent(self) -> bool {
        matches!(self, Self::Transparent | Self::Only(PartKind::Transparent | PartKind::TransparentAsDecal | PartKind::ShadowedTransparent))
    }
}

/// What a stage draws.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Select {
    pub tags: DrawableTags,
    pub pass: PassFilter,
}

/// What a stage does.
#[derive(Debug, Clone)]
pub enum StageKind {
    /// Draw the selected parts with their materials' passes for the entry.
    Draw(DrawStage),
    /// One full-screen triangle with a fragment shader that reads the target
    /// set's inputs.
    FullScreen(FullScreenStage),
    /// Copy one target to another of the same size. Color targets copy texel
    /// for texel (`copy_texture_to_texture`, one format). Two targets that
    /// both have a depth aspect, of one format or not (`Depth32FloatStencil8`
    /// into `Depth32Float`, or into another `Depth32FloatStencil8`), are
    /// copied by render passes: the depth aspect always (written as fragment
    /// depth, exact between 32-bit float formats), the stencil aspect too
    /// where both have one (else the destination's stencil is kept). wgpu
    /// copies a depth-stencil texture only whole, between one format, and
    /// into a `COPY_DST` texture (the scene depth is not); the render copy
    /// needs the source sampleable and the destination an attachment, which
    /// every target is.
    Copy { from: TargetRef, to: TargetRef },
    /// Only clear.
    Clear,
    /// Commands the executor cannot express (flare occlusion counts, Reach's
    /// instance tests). Runs outside a pass.
    Hook(Arc<dyn FrameHook>),
}

/// A stage that draws meshes.
#[derive(Debug, Clone)]
pub struct DrawStage {
    pub select: Select,
    pub entry: EntryName,
    pub order: DrawOrder,
    /// State that replaces every pass's own (a wireframe, a prepass).
    pub state_override: Option<PassState>,
    /// Part lists by instance slot for this stage; an instance without an
    /// entry draws all of its parts.
    pub parts: Option<Arc<StageParts>>,
    /// A stencil byte per instance for stipple fades.
    pub stipple: Option<StippleDraw>,
    /// Index ranges made for this view (Halo CE's visible surfaces), in place
    /// of the mesh's own index buffer.
    pub indices: Option<Arc<ViewIndices>>,
    /// Selected parts that draw a span of their existing mesh index backing.
    pub mesh_indices: Option<Arc<StageMeshIndices>>,
    /// Instances whose vertices a compute shader of the frame made and counted.
    pub indirect: Option<Arc<StageIndirect>>,
    /// Values, textures and index ranges over what the material and the part
    /// say. They belong to the stage, never to the material: two views may
    /// share a material, and preparing one must not change what the other's
    /// queued frame binds.
    pub overrides: Option<Arc<DrawOverrides>>,
    /// Copies of the picture taken just before draws of this stage, one for
    /// each kind of copy.
    pub copy_before: Vec<CopyBefore>,
    /// Atomic nodes of the sort of Halo CE (`BackToFront`) and Halo 2
    /// (`Halo2Transparents`). The group's stages execute in order at the
    /// node's sorted position.
    pub sorted_groups: Arc<[SortedGroup]>,
    /// Effect batches contribute their own live index ranges to this sort.
    pub effects: Vec<Arc<crate::effects::effect_feed::EffectStage>>,
    /// An object page's Render Backfaces: a pass whose back-face culling is
    /// the view's own ([`MaterialPasses::culls_by_frame`]) draws both sides.
    /// A stage's [`Self::state_override`] keeps its own culling.
    ///
    /// [`MaterialPasses::culls_by_frame`]: crate::render_methods::render_method_submit::MaterialPasses::culls_by_frame
    pub back_faces: bool,
    /// An object page with its PRT switch off: a material that has the entry
    /// [`without_transfer`] gives for [`Self::entry`] draws that one, its part
    /// lit without the transfer baked into the vertices.
    ///
    /// [`without_transfer`]: crate::render_methods::gen3_entries::without_transfer
    pub without_transfer: bool,
}

#[derive(Debug, Clone)]
pub struct SortedGroup {
    pub center: [f32; 3],
    /// World units added to the group's distance, positive farther, as a
    /// material's `MaterialSort::offset`.
    pub offset: f32,
    pub stages: Vec<StageDesc>,
}

impl Default for DrawStage {
    /// Selects nothing: fill in what differs.
    fn default() -> Self {
        Self {
            select: Select::default(),
            entry: EntryName(""),
            order: DrawOrder::StateSorted,
            state_override: None,
            parts: None,
            stipple: None,
            indices: None,
            mesh_indices: None,
            indirect: None,
            overrides: None,
            copy_before: Vec::new(),
            sorted_groups: Arc::default(),
            effects: Vec::new(),
            back_faces: false,
            without_transfer: false,
        }
    }
}

/// Part lists by instance slot, sorted. An empty list draws nothing of that
/// instance.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StageParts(pub Vec<(u32, Arc<[u16]>)>);

/// Mesh-backed ranges by `(instance slot, part)`, sorted. The offsets are
/// relative to the mesh's first index and may span adjacent parts of the
/// same index backing, as for a run of structure imposters.
#[derive(Debug, Clone)]
pub struct StageMeshIndices(pub Vec<(u32, u16, Range<u32>)>);

/// The counts by instance slot, sorted. Such an instance has one part, whose
/// pass reads its vertices from a storage buffer by their number.
#[derive(Debug, Clone)]
pub struct StageIndirect(pub Vec<(u32, Arc<IndirectArgs>)>);

/// The four words of a draw without indices that a compute shader fills in:
/// vertices, instances, first vertex, first instance. All 0 until then.
#[derive(Default)]
pub struct IndirectArgs(DeviceBound<wgpu::Buffer>);

impl std::fmt::Debug for IndirectArgs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IndirectArgs").field("made", &self.0.is_made()).finish()
    }
}

impl IndirectArgs {
    const BYTES: u64 = size_of::<wgpu::util::DrawIndirectArgs>() as u64;

    /// The words on `gpu`'s device; refused where it has no indirect draws.
    pub fn buffer(&self, gpu: &Gpu) -> Result<Arc<wgpu::Buffer>, CreateError> {
        if !gpu.indirect_draws() {
            return Err(CreateError::Invalid("the device cannot take a draw's count from a buffer".to_owned()));
        }
        let mut usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST;
        if cfg!(test) {
            usage |= wgpu::BufferUsages::COPY_SRC;
        }
        Ok(self.0.get_or_make(gpu, || {
            gpu.device.create_buffer(&wgpu::BufferDescriptor { label: Some("indirect draw"), size: Self::BYTES, usage, mapped_at_creation: false })
        }))
    }
}

/// Index ranges made for one view.
#[derive(Debug, Clone, Default)]
pub struct ViewIndices {
    pub indices: Vec<u32>,
    /// Runs into `indices` by `(instance slot, part)`, sorted, in place of
    /// the parts' own ranges.
    pub runs: Vec<(u32, u16, Range<u32>)>,
    pub revision: u64,
}

/// Laid over what a material binds, for all draws of the stage (`None`) or
/// for one instance slot. A name the pass lacks is ignored. Names become
/// offsets once per pass, never per draw. Keep the same `Arc` while nothing
/// changed: with another one the stage's draws are bound again.
#[derive(Debug, Clone, Default)]
pub struct DrawOverrides {
    pub values: Vec<(Option<u32>, &'static str, OverrideValue)>,
    pub textures: Vec<(Option<u32>, TextureSlot, MaterialTexture)>,
    /// By `(instance slot, part)`, sorted: this range in place of the part's
    /// own, relative to the mesh's indices as `MeshPart::index_start` is
    /// (thinned decorators of Reach and Halo 4).
    pub indices: Vec<(u32, u16, Range<u32>)>,
    /// The object whose functions the material functions of a draw that has
    /// no object of its own read by name. Halo 4's `RenderHolograms` hands the
    /// first hologram object it gathers (or the player's, Sapien
    /// `0x140C88740`) to the submit of its combine and composite
    /// (`0x140C89B89`, `0x140C89E53`); with none, a name reads the clock.
    pub functions_of: Option<ObjectIndex>,
}

impl DrawOverrides {
    /// The instance's own entry, else the stage's.
    pub fn role(&self, which: ExternTexture, instance: u32) -> Option<&MaterialTexture> {
        let wanted = TextureSlot::Role(which);
        let entry = |of: Option<u32>| self.textures.iter().find(|(owner, slot, _)| *owner == of && *slot == wanted).map(|(_, _, texture)| texture);
        entry(Some(instance)).or_else(|| entry(None))
    }
}

/// A constant's value, kept beyond the call that made it.
#[derive(Debug, Clone, PartialEq)]
pub enum OverrideValue {
    Float(f32),
    Vec4([f32; 4]),
    Rows(Arc<[[f32; 4]]>),
    Int(i32),
    Bool(bool),
    /// Column major.
    Matrix([f32; 16]),
}

impl OverrideValue {
    /// The borrowed form a uniform writer takes.
    pub fn as_uniform(&self) -> UniformValue<'_> {
        match self {
            Self::Float(value) => UniformValue::Float(*value),
            Self::Vec4(value) => UniformValue::Vec4(*value),
            Self::Rows(rows) => UniformValue::Rows(rows),
            Self::Int(value) => UniformValue::Int(*value),
            Self::Bool(value) => UniformValue::Bool(*value),
            Self::Matrix(matrix) => UniformValue::Matrix(matrix),
        }
    }
}

/// Which texture of a pass an override names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextureSlot {
    /// The shader's own name.
    Name(&'static str),
    /// Our own WGSL: the binding order.
    Index(u32),
    /// What the engine fills in, whatever the shader calls it.
    Role(ExternTexture),
}

/// Copy `from` to `to` in the middle of a stage: the pass ends, the copy is
/// made, the pass goes on. Halo 2's ripples, camouflage and holograms need the
/// picture as it is just before they draw.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CopyBefore {
    pub from: TargetRef,
    pub to: TargetRef,
    pub when: CopyWhen,
}

/// How often a [`CopyBefore`] is made. The material's pass says which of them
/// it needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CopyWhen {
    /// Before every draw that reads the copy: particle distortion.
    EachDraw,
    /// Neighbors of one object take one copy: camouflage, holograms.
    EachGroup,
    /// Before the first draw that reads it: water refraction.
    Once,
}

/// How faded instances of a stage draw by a stipple pattern.
#[derive(Debug, Clone, PartialEq)]
pub struct StippleDraw {
    pub mode: StippleMode,
    /// By slot, sorted. The byte is the instance's fade in the game's own
    /// rounding (Reach cuts: `(fade * 255) as u8`); 0 draws nothing. See-through
    /// parts get no pattern.
    pub bytes: Arc<[(u32, u8)]>,
}

/// A game's way to fade by a pattern in the stencil.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StippleMode {
    /// A pattern over the whole screen, tested by the faded draws.
    Halo3,
    /// First a colorless draw of the part (stencil mode 21), then the part
    /// itself (mode 22), neighbors in one pass (ODST sapien `0x1408D2880`).
    OdstPairs,
    /// The instance's byte as the stencil reference against the pattern.
    /// `inverted`: the half that the other form leaves.
    Reach { inverted: bool },
    /// As Reach, with Halo 4's bits. Only the imposter of a transition
    /// inverts the comparison.
    Halo4 { inverted: bool },
}

/// A full-screen stage's shader and constants.
#[derive(Debug, Clone)]
pub struct FullScreenStage {
    pub shader: FullScreenShader,
    /// Rows of four floats, bound after the inputs: the values a pass takes
    /// anew each frame (an exposure, a place on screen), as the game's shader
    /// constants are, without a new shader each time they move.
    pub constants: Option<Arc<[[f32; 4]]>>,
}

/// Which fragment shader a full-screen stage runs.
#[derive(Debug, Clone)]
pub enum FullScreenShader {
    /// A pass built by a feature keeps its program alive even when the load
    /// queue has already drained and the feature is hidden in other views.
    Pass(Arc<ShaderStage>),
    One(ShaderId),
    /// Two compiled variants with the same bindings, chosen by the actual
    /// format of the HDR target (MCC selects the bloom curve so, even when the
    /// curve samples an intermediate RGBA texture). A pending variant cannot
    /// fall back to a pipeline made for the other format.
    ByHdr { rgba: ShaderId, packed: ShaderId, binding: FullScreenBinding },
}

/// How a full-screen stage binds the data after its input textures.
/// A device with a smaller uniform limit can draw the same block through
/// a pair of read-only storage shaders.
#[derive(Debug, Clone, Copy, Default)]
pub enum FullScreenBinding {
    #[default]
    Uniform,
    Storage,
    UniformOrStorage { rgba: ShaderId, packed: ShaderId },
}

/// The order a stage draws in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrawOrder {
    /// Grouped by pipeline, material and mesh: fewest state changes.
    StateSorted,
    /// Sort layer, then far to near. For each object, reorder its region-sorted
    /// parts within the positions they already occupy.
    BackToFront,
    /// Halo 2's transparent list
    /// ([`transparent_order`](blam_sim::render::render_primitive_halo2::transparent_order)):
    /// a part's passes stay together, and a cluster or instance part with
    /// a plane sorts by the side of it things lie on.
    Halo2Transparents,
    /// Near to far, for a depth prepass.
    FrontToBack,
    /// Halo 4-family shadowed transparency: collect structure instances,
    /// then objects, then sky, keeping each group's submission order.
    /// Stop queuing at `capacity`, before testing whether a shader can draw.
    ShadowedTransparents { capacity: u32 },
    /// The opaque passes of Halo 3, ODST and Reach (Reach sapien
    /// `0x140B64AE0`): cluster by cluster, in the order the walk reached
    /// them, a cluster's instanced geometry and then its own structure parts;
    /// everything else last. Within a group, preserve list order.
    ///
    /// The order shows where two surfaces lie at one depth: the lit pass
    /// takes equal depth, so the last one drawn stays.
    ClusterTwoPass,
    /// The order of the visible set: decals (creation order), anything the
    /// game does not sort.
    AsListed,
}

/// Another camera a stage draws from (a shadow map from the light's
/// camera, a reflection).
#[derive(Debug, Clone)]
pub struct StageView {
    /// The stage's draws, their order and their materials take it instead of
    /// the frame's view. Its `size` should be the viewport's.
    pub view: View,
    /// The instances drawn (slot and fade), the stage's selection still
    /// applied; `None` draws the frame's visible set.
    pub visible: Option<VisibleSet>,
    /// The pixel rectangle drawn into, `[x, y, width, height]`, inside the
    /// stage's targets; `None` is the whole target. A clear still clears the
    /// whole target.
    pub viewport: Option<[u32; 4]>,
}

/// One stage. Made by the constructors, which fill what a stage of that kind
/// leaves alone: `StageDesc { targets, ..StageDesc::draw(id, draw) }`.
#[derive(Debug, Clone)]
pub struct StageDesc {
    pub id: StageId,
    pub kind: StageKind,
    pub targets: TargetSet,
    /// The attached color mip. A sampled target still exposes its whole chain.
    pub color_mip: u8,
    /// Targets the stage reads outside `targets.inputs`.
    pub reads: Vec<(TargetRef, Read)>,
    pub content: Content,
    pub clear: Option<ClearValues>,
    /// Draw from another camera; `None` is the frame's view.
    pub view: Option<Arc<StageView>>,
    /// The pixels the stage draws into, `[x, y, width, height]`, top-left
    /// origin, in the stage's targets; `None` draws anywhere. Clamped to the
    /// targets and intersected with [`StageView::viewport`] where both are
    /// set; empty after that, the stage clears but draws nothing. A clear is
    /// never scissored (wgpu's load action clears the whole target), and a
    /// [`StageKind::Copy`] ignores it.
    pub scissor: Option<[u32; 4]>,
    /// Where the corners of clip space lie, `[x, y, width, height]` in pixels of
    /// the stage's targets, for a draw that shows a window of what it reads:
    /// they may lie outside. `None`: [`StageView::viewport`].
    pub corners: Option<[f32; 4]>,
    /// The blend constant (`BlendFactor::Constant`) set after the pass
    /// begins; `None` leaves wgpu's 0. A material's own replaces it for its
    /// draws.
    pub blend_constant: Option<[f64; 4]>,
    /// The stencil reference set after the pass begins; a pass state's
    /// stencil compare and replace use it.
    pub stencil_reference: u32,
    /// Attach the depth target read-only (depth and stencil), so the stage
    /// can sample it while still testing against it. Every pass then draws
    /// with depth writes and stencil writes off; a depth or stencil clear is
    /// an error of the frame.
    pub depth_read_only: bool,
    /// How a full-screen stage's triangle is blended, tested and masked
    /// (Halo 3 multiplies its ambient occlusion into the albedo). `None`: it
    /// replaces every channel and tests nothing. Draw stages have
    /// [`DrawStage::state_override`].
    pub state: Option<PassState>,
    /// The stage fills its targets whole, and they hold the same content
    /// whenever this key is the same (a shadow map: light frame, poses and
    /// choices of the casters, size and mode). If the view still has that
    /// content from an earlier frame the stage is not drawn; content that was
    /// not kept is no error, the stage is drawn then. Only for
    /// [`TargetRef::Frame`] targets. When in doubt, no key: one that misses a
    /// reason to change shows an old map.
    pub keep: Option<u64>,
}

impl StageDesc {
    fn of(id: StageId, kind: StageKind) -> Self {
        Self {
            id,
            kind,
            targets: TargetSet::default(),
            color_mip: 0,
            reads: Vec::new(),
            content: Content::Keep,
            clear: None,
            view: None,
            scissor: None,
            corners: None,
            blend_constant: None,
            stencil_reference: 0,
            depth_read_only: false,
            state: None,
            keep: None,
        }
    }

    pub fn draw(id: StageId, draw: DrawStage) -> Self {
        Self::of(id, StageKind::Draw(draw))
    }

    pub fn full_screen(id: StageId, stage: FullScreenStage) -> Self {
        Self::of(id, StageKind::FullScreen(stage))
    }

    pub fn copy(id: StageId, from: TargetRef, to: TargetRef) -> Self {
        Self::of(id, StageKind::Copy { from, to })
    }

    /// Give it `targets` and `clear`.
    pub fn clear(id: StageId) -> Self {
        Self::of(id, StageKind::Clear)
    }

    pub fn hook(id: StageId, hook: Arc<dyn FrameHook>) -> Self {
        Self::of(id, StageKind::Hook(hook))
    }
}

/// The format of the picture's light, [`TargetRef::Hdr`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum HdrFormat {
    /// No stage draws light apart from the picture, so none is allocated:
    /// Halo CE, Halo 2 and the plain look.
    #[default]
    Unused,
    /// `Rgba16Float`: [`HdrFormat::Packed`] for an object alone, which needs an
    /// alpha to count its coverage in.
    Wide,
    /// 8-bit sRGB: Halo 3's and ODST's surface 15 (Halo 3 sapien table
    /// `0x141610F20`, ODST sapien `0x1416F7790`). It holds light up to 1, and
    /// the dark target beside it holds the rest.
    Srgb8,
    /// `Rg11b10Ufloat`, else [`HdrFormat::Wide`] on a device that cannot
    /// render to it. Halo 4 and Halo 2 Anniversary keep the packed
    /// accumulation (surface 12) through static lighting, transparents and
    /// post, Reach its surface 15 (sapien `0x140B83390`, default
    /// `0x1423C6104 = 1`).
    Packed,
}

/// A frame: its targets and stages, in order.
#[derive(Debug, Clone, Default)]
pub struct FrameDesc {
    pub targets: Vec<TargetDesc>,
    pub stages: Vec<StageDesc>,
    /// Shader stages the frame's stages name by id (full-screen shaders with
    /// constants baked in).
    pub shaders: Vec<Arc<ShaderStage>>,
    pub hdr: HdrFormat,
    /// Reach: what the instance tests ask about.
    pub occlusion: Option<Arc<ReachInstanceOrder>>,
    /// An object alone, whose light counts in its alpha how much each pixel
    /// hides of the backdrop ([`PassState::counting_coverage`]).
    ///
    /// [`PassState::counting_coverage`]: crate::rasterizer::rasterizer_states::PassState::counting_coverage
    pub coverage: bool,
}

impl FrameDesc {
    /// Render Backfaces of an object page: every draw stage, those of the
    /// sorted groups among them, draws both sides of a pass that culls by the
    /// view's rule ([`DrawStage::back_faces`]).
    pub fn show_back_faces(&mut self) {
        show_back_faces(&mut self.stages);
    }
}

impl FrameDesc {
    /// The PRT switch of an object page off: every draw stage, those of the
    /// sorted groups among them, asks for the entries without transfer
    /// ([`DrawStage::without_transfer`]).
    pub fn leave_out_transfer(&mut self) {
        leave_out_transfer(&mut self.stages);
    }
}

fn leave_out_transfer(stages: &mut [StageDesc]) {
    for stage in stages {
        let StageKind::Draw(draw) = &mut stage.kind else { continue };
        draw.without_transfer = true;
        if !draw.sorted_groups.is_empty() {
            let mut groups = draw.sorted_groups.to_vec();
            for group in &mut groups {
                leave_out_transfer(&mut group.stages);
            }
            draw.sorted_groups = groups.into();
        }
    }
}

fn show_back_faces(stages: &mut [StageDesc]) {
    for stage in stages {
        let StageKind::Draw(draw) = &mut stage.kind else { continue };
        draw.back_faces = true;
        if !draw.sorted_groups.is_empty() {
            let mut groups = draw.sorted_groups.to_vec();
            for group in &mut groups {
                show_back_faces(&mut group.stages);
            }
            draw.sorted_groups = groups.into();
        }
    }
}

/// Runs between passes with its declared targets ([`StageDesc::targets`],
/// [`StageDesc::reads`]), in the encoder that holds what came before; nothing
/// is submitted for it.
pub trait FrameHook: Send + Sync + std::fmt::Debug {
    /// Prepare device pipelines without recording commands or advancing view
    /// history. `caps`: the formats of the picture's depth and light.
    fn warm(&self, _gpu: &Gpu, _caps: &GraphCaps) {}

    /// Whether it also runs when no stage reads what it writes, because
    /// something else waits for its result.
    fn runs_unread(&self) -> bool {
        false
    }

    fn record(&self, cx: &mut HookContext<'_>) -> Result<(), String>;
}

/// What a hook gets.
pub struct HookContext<'a> {
    pub gpu: &'a Gpu,
    pub encoder: &'a mut wgpu::CommandEncoder,
    pub frame: &'a ViewFrame,
    targets: &'a [(TargetRef, GpuTexture)],
    kept: &'a mut HashMap<TypeId, Box<dyn Any + Send>>,
}

impl<'a> HookContext<'a> {
    /// `targets`: those the stage declares. `kept`: one map per view.
    pub(crate) fn new(
        gpu: &'a Gpu,
        encoder: &'a mut wgpu::CommandEncoder,
        frame: &'a ViewFrame,
        targets: &'a [(TargetRef, GpuTexture)],
        kept: &'a mut HashMap<TypeId, Box<dyn Any + Send>>,
    ) -> Self {
        Self { gpu, encoder, frame, targets, kept }
    }
}

impl HookContext<'_> {
    /// One of the targets the stage declares. Asking for another is a mistake
    /// of the hook: it ends the frame, and the view reports it.
    pub fn texture(&self, target: TargetRef) -> &GpuTexture {
        match self.targets.iter().find(|(declared, _)| *declared == target) {
            Some((_, texture)) => texture,
            None => panic!("a hook asks for {target:?}, which its stage does not declare"),
        }
    }

    /// What a hook keeps in the view from frame to frame, one of each type.
    pub fn cached<T: Send + 'static>(&mut self, make: impl FnOnce(&Gpu) -> T) -> &mut T {
        let gpu = self.gpu;
        let kept = self.kept.entry(TypeId::of::<T>()).or_insert_with(|| Box::new(make(gpu)));
        match (**kept).downcast_mut::<T>() {
            Some(kept) => kept,
            None => unreachable!("the map holds each value under its own type"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn target_numbers_round_trip() {
        for target in [TargetRef::Hdr, TargetRef::Ldr, TargetRef::Depth, TargetRef::Frame(TargetId::Albedo), TargetRef::Frame(TargetId::Spare1)] {
            assert_eq!(TargetRef::from_index(target.index()), target);
        }
    }

    /// Sizes go to the nearest pixel of the view's side. Halo 3's bloom at
    /// 1080 lines: 270, 68 and 17.
    #[test]
    fn divided_targets_follow_the_view() {
        assert_eq!(TargetSize::Divided(2).at([1001, 700]), [501, 350], "500.5 rounds up");
        assert_eq!([4, 16, 64].map(|n| TargetSize::Divided(n).at([1920, 1080])[1]), [270, 68, 17]);
        assert_eq!(TargetSize::Divided(4).at([1, 1]), [1, 1], "never empty");
        assert_eq!(TargetSize::Divided(1).at([640, 360]), [640, 360]);
        assert_eq!(TargetSize::Fixed([8, 8]).at([640, 360]), [8, 8], "a fixed size ignores the view");
    }

    #[test]
    fn a_filter_admits_its_kinds() {
        assert!(PassFilter::Opaque.admits(PartKind::Opaque) && !PassFilter::Opaque.admits(PartKind::Transparent));
        assert!(PassFilter::Only(PartKind::TransparentAsDecal).is_transparent() && !PassFilter::All.is_transparent());
    }
}
