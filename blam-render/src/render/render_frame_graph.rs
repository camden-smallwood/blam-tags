//! From the stages of a frame to the passes the GPU gets.
//!
//! A frame's features only say what each stage draws into and what it reads.
//! [`FrameGraph::compile`] works out the rest: which stages this picture
//! needs, what each pass loads and keeps, which targets there have to be.
//! It makes no device call, so all of it can be tested without a GPU.
//!
//! No target's content crosses from one frame to the next, with three
//! exceptions: the LDR picture, [`TargetId::PreviousPicture`], and what a
//! stage with a [`StageDesc::keep`] drew. Everything else starts with a clear
//! or a stage that covers it whole, so textures can be shared between frames
//! and views (`render_target_pool`).
//!
//! Passes are not joined, because a tile that is stored and loaded rounds
//! its colors before the next blend and a joined pass does not: the picture
//! would depend on what happens to stand side by side. Only full-screen
//! stages that mark stencil share a pass (`can_share`).

use std::hash::{Hash, Hasher};
use std::ops::Range;

use crate::rasterizer::TargetSetId;
use crate::rasterizer::rasterizer::Gpu;
use crate::rasterizer::rasterizer_render_targets::{DEPTH_CLEAR, HDR_FORMAT, LDR_FORMAT, depth_format};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_stages::{Content, DrawStage, FrameDesc, Read, StageDesc, StageKind, TargetRef};

/// What a stage does with a target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Use {
    /// Attached and cleared whole.
    Clear,
    /// Attached; every pixel is written and none is read.
    Overwrite,
    /// Attached over what it holds.
    Attach,
    /// Depth attached for testing only.
    AttachReadOnly,
    Sample,
    /// Bound for its size: no pixel is read.
    SampleSize,
    CopyFrom,
    /// Written whole by a copy.
    CopyTo,
}

/// What the device and the view decide about a frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphCaps {
    pub backend: wgpu::Backend,
    pub hdr: wgpu::TextureFormat,
    pub depth: wgpu::TextureFormat,
    pub size: [u32; 2],
    /// 16-bit unorm targets can be drawn into and filtered.
    pub unorm16: bool,
    /// So can `Rg11b10Ufloat`.
    pub packed_hdr: bool,
    /// A target that lives inside one pass takes no memory.
    pub transient: bool,
    /// Linear and sRGB views of the same texture can be made.
    pub view_formats: bool,
    pub uniform_limit: u64,
    /// The longest side a 3D texture can have (`max_texture_dimension_3d`): a
    /// color grading volume past it is left out.
    pub max_volume: u32,
}

impl GraphCaps {
    /// `hdr`: the format the frame's HDR target has on this device.
    pub fn of(gpu: &Gpu, hdr: wgpu::TextureFormat, size: [u32; 2]) -> Self {
        Self {
            backend: gpu.info.backend,
            hdr,
            depth: depth_format(gpu),
            size: size.map(|side| side.clamp(1, gpu.limits.max_texture_dimension_2d)),
            unorm16: gpu.unorm16_targets(),
            packed_hdr: gpu.packed_hdr_targets(),
            transient: gpu.info.transient_saves_memory == Some(true),
            view_formats: gpu.view_formats(),
            uniform_limit: gpu.limits.max_uniform_buffer_binding_size,
            max_volume: gpu.limits.max_texture_dimension_3d,
        }
    }
}

/// What the frame leaves behind. LDR always; the rest only when asked for.
/// Depth and HDR are missing from [`CompiledFrame::targets`] when no stage
/// writes them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FrameOutputs {
    pub depth: bool,
    pub hdr: bool,
    pub exposure: Option<TargetId>,
}

/// One texture the frame needs. A target that several stages fill for
/// keeping has one for each, told apart by `version`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhysicalTarget {
    pub id: TargetRef,
    pub version: u16,
    pub format: wgpu::TextureFormat,
    pub size: [u32; 2],
    pub mip_levels: u32,
    pub usage: wgpu::TextureUsages,
    /// Another logical scratch format on this row's backing, if it owns one.
    pub(crate) alternate_view: Option<wgpu::TextureFormat>,
}

impl PhysicalTarget {
    /// The memory it takes: none if it never leaves the tiles.
    pub fn bytes(&self) -> u64 {
        if self.usage.contains(wgpu::TextureUsages::TRANSIENT_ATTACHMENT) {
            return 0;
        }
        (0..self.mip_levels).map(|mip| texture_bytes(self.format, self.size.map(|side| (side >> mip).max(1)))).sum()
    }
}

/// `target`: into [`CompiledFrame::targets`]. A format without stencil has no
/// stencil operations, a read-only depth has none at all; the values are then
/// to be ignored.
#[derive(Debug, Clone, PartialEq)]
pub struct DepthAttachment {
    pub target: u16,
    pub read_only: bool,
    pub depth: wgpu::Operations<f32>,
    pub stencil: wgpu::Operations<u32>,
}

/// What the draw plan knows, by stage index: the `Frame` targets the
/// materials sample (checked against [`StageDesc::reads`]) and draw stages
/// without a draw. A stage past the end of a list reads nothing and is not
/// empty.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct PlannedReads {
    pub reads: Vec<Vec<TargetRef>>,
    pub empty: Vec<bool>,
    /// The copies selected by the ordered draws, by stage. Without a mask
    /// for a stage, infer copies from its sampled targets.
    pub copy_masks: Vec<u8>,
}

pub(crate) fn declares_sample(stage: &StageDesc, id: TargetRef) -> bool {
    let mut size_only = false;
    for (_, how) in stage.reads.iter().filter(|(target, _)| *target == id) {
        match how {
            Read::Material | Read::Sample => return true,
            Read::Size => size_only = true,
        }
    }
    !size_only && stage.targets.inputs.contains(&id)
}

/// A fault of the recipe: reported, never drawn around.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphError {
    pub stage: Option<StageId>,
    pub target: Option<TargetRef>,
    pub what: &'static str,
}

/// The frame as it is recorded. Stages that no node names are not needed for
/// this picture: nothing has to be prepared for them.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledFrame {
    pub targets: Vec<PhysicalTarget>,
    pub nodes: Vec<Node>,
    /// Earlier logical rows whose scratch texture can be used again. The
    /// destination keeps its own ID and bindings throughout recording.
    pub(crate) reuse: Vec<(usize, usize)>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Node {
    Pass(PassPlan),
    Copy { stage: u16 },
    Hook { stage: u16 },
    /// An encoder may end here. Placed by the number of draw passes, since
    /// the draws are not known here: a recorder that counts them can go on in
    /// the same encoder.
    Cut,
    /// What came before is submitted before what follows.
    Submit,
}

/// One render pass.
///
/// `stages` are the stages drawn in it, in order; more than one only where
/// `can_share` allows it. A pass that only clears names the stage the clear
/// comes from, which draws nothing, or no stage at all (`start..start`).
///
/// The attachments are these, not the stage's [`TargetSet`](crate::render::render_stages::TargetSet):
/// clears of earlier stages are folded in here. A stage whose
/// [`DrawStage::copy_before`] interrupts the pass opens it with these loads
/// and closes it with these stores; at the breaks in between everything is
/// stored and loaded.
#[derive(Debug, Clone, PartialEq)]
pub struct PassPlan {
    pub stages: Range<u16>,
    pub color_mip: u8,
    pub color: Vec<Attachment>,
    pub depth: Option<DepthAttachment>,
}

/// `target`: into [`CompiledFrame::targets`].
#[derive(Debug, Clone, PartialEq)]
pub struct Attachment {
    pub target: u16,
    pub load: wgpu::LoadOp<wgpu::Color>,
    pub store: wgpu::StoreOp,
}

impl CompiledFrame {
    /// Which of [`Self::targets`] stage `stage` means by `id`, whether it
    /// draws into it, samples it or copies it: the version filled last before
    /// the stage ends. `None`: nothing in this frame needs the target, so it
    /// has no texture.
    pub fn target_at(&self, stage: u16, id: TargetRef) -> Option<usize> {
        let mut versions = self.targets.iter().enumerate().filter(|(_, target)| target.id == id).map(|(at, _)| at);
        let mut current = versions.next()?;
        // Nearly every target has one version, and then there is nothing to
        // look up.
        if versions.next().is_none() {
            return Some(current);
        }
        for node in &self.nodes {
            match node {
                Node::Pass(pass) => {
                    for target in pass.targets() {
                        if self.targets[target].id == id {
                            current = target;
                        }
                    }
                    if pass.stages.contains(&stage) {
                        break;
                    }
                }
                Node::Copy { stage: at } | Node::Hook { stage: at } => {
                    if *at == stage {
                        break;
                    }
                }
                Node::Cut | Node::Submit => {}
            }
        }
        Some(current)
    }
}

impl PassPlan {
    /// Its attachments, as places in [`CompiledFrame::targets`].
    pub fn targets(&self) -> impl Iterator<Item = usize> + '_ {
        self.color.iter().map(|color| usize::from(color.target)).chain(self.depth.iter().map(|depth| usize::from(depth.target)))
    }
}

/// The memory of one texture without mips, about.
pub(crate) fn texture_bytes(format: wgpu::TextureFormat, [width, height]: [u32; 2]) -> u64 {
    format.theoretical_memory_footprint(wgpu::Extent3d { width, height, depth_or_array_layers: 1 })
}

/// The formats a stage draws into.
pub(crate) type StageFormats = (Vec<Option<wgpu::TextureFormat>>, Option<wgpu::TextureFormat>);

/// The formats each stage draws into, by stage index. `None`: a target
/// nobody declared, which [`FrameGraph::compile`] reports.
pub(crate) fn stage_formats(frame: &FrameDesc, caps: &GraphCaps) -> Vec<StageFormats> {
    let targets = declared_targets(frame, caps);
    let format = |id: TargetRef| targets.iter().find(|target| target.id == id).map(|target| target.format);
    frame.stages.iter().map(|stage| (stage.targets.color.iter().map(|&id| format(id)).collect(), stage.targets.depth.and_then(format))).collect()
}

/// The formats each stage draws into, by stage index: what a pipeline is made for.
pub(crate) fn target_sets(frame: &FrameDesc, caps: &GraphCaps) -> Vec<TargetSetId> {
    stage_formats(frame, caps)
        .iter()
        .map(|formats| {
            let mut hasher = std::hash::DefaultHasher::new();
            formats.hash(&mut hasher);
            TargetSetId(hasher.finish() as u32)
        })
        .collect()
}

/// Makes a [`CompiledFrame`] of a frame's stages.
pub struct FrameGraph;

impl FrameGraph {
    /// Errors are the recipe's fault and are reported, never drawn around: a target nobody declared, a read of a target
    /// nothing wrote, a stage that samples what it attaches, a `Clear` of a read-only depth, two targets with one id.
    pub fn compile(frame: &FrameDesc, planned: &PlannedReads, out: &FrameOutputs, caps: &GraphCaps) -> Result<CompiledFrame, Vec<GraphError>> {
        let mut recipe = Recipe { frame, planned, targets: declared_targets(frame, caps), errors: Vec::new() };
        recipe.check_ids();
        let mut written = recipe.previous_picture();
        let mut stages = Vec::with_capacity(frame.stages.len());
        for s in 0..frame.stages.len() {
            recipe.check(s, written);
            let stage = recipe.uses(s, written);
            written |= stage.writes();
            stages.push(stage);
        }
        let outputs = recipe.outputs(*out, written);
        if !recipe.errors.is_empty() {
            return Err(recipe.errors);
        }
        let lives = lives(&recipe, &stages, outputs);
        Ok(Builder::new(&recipe, caps).build(&stages, &lives, outputs))
    }
}

/// A target by its number: HDR, LDR and depth, then the frame's own in the
/// order they are declared.
struct Declared {
    id: TargetRef,
    format: wgpu::TextureFormat,
    size: [u32; 2],
    mip_levels: u32,
}

const LDR: usize = 1;
/// How many targets every frame has.
const COMMON: usize = 3;

/// A set of target numbers.
type Targets = u128;
const _: () = assert!(TargetId::ALL.len() + COMMON <= Targets::BITS as usize);

const fn bit(target: usize) -> Targets {
    1 << target
}

/// Every target the frame may name, an id once.
fn declared_targets(frame: &FrameDesc, caps: &GraphCaps) -> Vec<Declared> {
    let mut targets = vec![
        Declared { id: TargetRef::Hdr, format: caps.hdr, size: caps.size, mip_levels: 1 },
        Declared { id: TargetRef::Ldr, format: LDR_FORMAT, size: caps.size, mip_levels: 1 },
        Declared { id: TargetRef::Depth, format: caps.depth, size: caps.size, mip_levels: 1 },
    ];
    for target in &frame.targets {
        let id = TargetRef::Frame(target.id);
        if targets.iter().all(|known| known.id != id) {
            let size = target.size.at(caps.size);
            targets.push(Declared { id, format: device_format(frame, id, target.format, size, caps), size, mip_levels: target.size.mip_levels() });
        }
    }
    targets
}

/// The format a declared target gets on this device.
fn device_format(frame: &FrameDesc, id: TargetRef, declared: wgpu::TextureFormat, size: [u32; 2], caps: &GraphCaps) -> wgpu::TextureFormat {
    use wgpu::TextureFormat as Format;
    match declared {
        // A copy needs one format on both sides, so the scene's copy has the
        // scene's. Smaller pictures and what is made by drawing keep theirs,
        // and with it their alpha.
        HDR_FORMAT | Format::Rg11b10Ufloat if size == caps.size && caps.hdr != declared && is_copied_with_hdr(frame, id) => caps.hdr,
        Format::Rgba16Unorm if !caps.unorm16 => Format::Rgba8Unorm,
        Format::Rg11b10Ufloat if !caps.packed_hdr => HDR_FORMAT,
        Format::Depth32FloatStencil8 if !caps.depth.has_stencil_aspect() => caps.depth,
        other => other,
    }
}

fn is_copied_with_hdr(frame: &FrameDesc, id: TargetRef) -> bool {
    let pair = |from: TargetRef, to: TargetRef| (from == id && to == TargetRef::Hdr) || (from == TargetRef::Hdr && to == id);
    frame.stages.iter().any(|stage| match &stage.kind {
        StageKind::Copy { from, to } => pair(*from, *to),
        StageKind::Draw(draw) => draw.copy_before.iter().any(|copy| pair(copy.from, copy.to)),
        StageKind::FullScreen(_) | StageKind::Clear | StageKind::Hook(_) => false,
    })
}

/// What becomes of a stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Role {
    /// Draws nothing and clears nothing.
    Rest,
    /// Only its clear counts; it goes into the next pass on the same targets.
    Clears,
    Draws,
    Copies,
    Hook,
}

/// `uses` in the order the stage makes them: reads, copies, attachments.
struct StageUses {
    role: Role,
    uses: Vec<(usize, Use)>,
}

impl StageUses {
    fn writes(&self) -> Targets {
        self.uses.iter().filter(|(_, what)| matches!(what, Use::Clear | Use::Overwrite | Use::Attach | Use::CopyTo)).fold(0, |set, &(t, _)| set | bit(t))
    }
}

struct Recipe<'a> {
    frame: &'a FrameDesc,
    planned: &'a PlannedReads,
    targets: Vec<Declared>,
    errors: Vec<GraphError>,
}

impl Recipe<'_> {
    fn number(&self, id: TargetRef) -> Option<usize> {
        self.targets.iter().position(|target| target.id == id)
    }

    /// Whether stage `s` is a draw stage without a draw.
    fn is_empty(&self, s: usize) -> bool {
        matches!(self.frame.stages[s].kind, StageKind::Draw(_)) && self.planned.empty.get(s).copied().unwrap_or(false)
    }

    /// What the materials of stage `s` sample in this picture.
    fn sampled(&self, s: usize) -> &[TargetRef] {
        self.planned.reads.get(s).map_or(&[], Vec::as_slice)
    }

    /// The copies stage `s` makes between its draws. Only a material that
    /// samples the copy asks for one.
    fn copies(&self, s: usize) -> Vec<(TargetRef, TargetRef)> {
        match &self.frame.stages[s].kind {
            StageKind::Draw(draw) if !self.is_empty(s) => {
                let mask = self.planned.copy_masks.get(s);
                copies_of(draw)
                    .enumerate()
                    .filter(|(at, (_, to))| mask.map_or_else(|| self.sampled(s).contains(to), |mask| *at < 8 && *mask & (1u8 << *at) != 0))
                    .map(|(_, copy)| copy)
                    .collect()
            }
            StageKind::Draw(_) | StageKind::FullScreen(_) | StageKind::Copy { .. } | StageKind::Clear | StageKind::Hook(_) => Vec::new(),
        }
    }

    /// The targets whose pixels stage `s` reads, each once, its own
    /// attachments and [`Self::copies`] apart.
    fn content_reads(&self, s: usize) -> Vec<TargetRef> {
        if self.is_empty(s) {
            return Vec::new();
        }
        let stage = &self.frame.stages[s];
        let mut found: Vec<TargetRef> = Vec::new();
        let mut add = |id: TargetRef| {
            if !found.contains(&id) {
                found.push(id);
            }
        };
        for &id in &stage.targets.inputs {
            let declared = |read: fn(&Read) -> bool| stage.reads.iter().any(|(target, how)| *target == id && read(how));
            if !declared(|how| matches!(how, Read::Size)) || declared(|how| matches!(how, Read::Sample)) {
                add(id);
            }
        }
        for (id, how) in &stage.reads {
            match how {
                Read::Sample => add(*id),
                Read::Size => {}
                // The draw plan names the frame's own targets that are in
                // use. For the common ones, and where no plan is made, the
                // declaration decides.
                Read::Material => {
                    let planned = matches!(stage.kind, StageKind::Draw(_));
                    if !planned || (!matches!(id, TargetRef::Frame(_)) && !self.is_empty(s)) {
                        add(*id);
                    }
                }
            }
        }
        if !self.is_empty(s) {
            self.sampled(s).iter().for_each(|&id| add(id));
        }
        if let StageKind::Copy { from, .. } = stage.kind {
            add(from);
        }
        found
    }

    /// The one target of the frame's own that a frame may read before it
    /// writes it.
    fn previous_picture(&self) -> Targets {
        self.number(TargetRef::Frame(TargetId::PreviousPicture)).map_or(0, bit)
    }

    /// What must hold its content when the frame is through.
    fn outputs(&mut self, out: FrameOutputs, written: Targets) -> Targets {
        let mut outputs = bit(LDR);
        for (wanted, id) in [(out.hdr, TargetRef::Hdr), (out.depth, TargetRef::Depth)] {
            if let Some(t) = self.number(id).filter(|&t| wanted && written & bit(t) != 0) {
                outputs |= bit(t);
            }
        }
        if let Some(id) = out.exposure.map(TargetRef::Frame) {
            match self.number(id) {
                Some(t) => outputs |= bit(t),
                None => self.error(None, Some(id), "the frame leaves a target nobody declared"),
            }
        }
        // The next frame reads it, whatever is in view now.
        let previous = TargetRef::Frame(TargetId::PreviousPicture);
        if self.frame.stages.iter().any(|stage| declares_sample(stage, previous)) {
            outputs |= self.previous_picture();
        }
        for t in 0..self.targets.len() {
            if outputs & bit(t) != 0 && written & bit(t) == 0 {
                let id = self.targets[t].id;
                self.error(None, Some(id), "the frame leaves a target no stage writes");
            }
        }
        outputs
    }

    fn error(&mut self, stage: Option<usize>, target: Option<TargetRef>, what: &'static str) {
        let stage = stage.map(|s| self.frame.stages[s].id);
        self.errors.push(GraphError { stage, target, what });
    }

    fn check_ids(&mut self) {
        let frame = self.frame;
        for (at, target) in frame.targets.iter().enumerate() {
            if frame.targets[..at].iter().any(|earlier| earlier.id == target.id) {
                self.error(None, Some(TargetRef::Frame(target.id)), "two targets have one id");
            }
        }
        for t in 0..self.targets.len() {
            let target = &self.targets[t];
            let maximum = u32::BITS - target.size.into_iter().max().unwrap_or(0).leading_zeros();
            if target.mip_levels == 0 || target.mip_levels > 1 && (target.mip_levels > maximum || target.format.is_depth_stencil_format()) {
                self.error(None, Some(target.id), "invalid color mip chain");
            }
        }
    }

    /// The faults of stage `s`; `written`: what the stages before it write.
    fn check(&mut self, s: usize, written: Targets) {
        let frame = self.frame;
        let stage = &frame.stages[s];
        let mut named: Vec<TargetRef> = Vec::new();
        named.extend(stage.targets.color.iter().chain(&stage.targets.depth).chain(&stage.targets.inputs));
        named.extend(stage.reads.iter().map(|(id, _)| *id));
        match &stage.kind {
            StageKind::Copy { from, to } => named.extend([*from, *to]),
            StageKind::Draw(draw) => named.extend(copies_of(draw).flat_map(|(from, to)| [from, to])),
            StageKind::FullScreen(_) | StageKind::Clear | StageKind::Hook(_) => {}
        }
        for (at, &id) in named.iter().enumerate() {
            if !named[..at].contains(&id) && self.number(id).is_none() {
                self.error(Some(s), Some(id), "a target nobody declared");
            }
        }
        for id in self.sampled(s).to_vec() {
            if !declares_sample(stage, id) {
                self.error(Some(s), Some(id), "a material samples a target the stage does not declare");
            }
        }
        let copies = self.copies(s);
        for id in self.content_reads(s).into_iter().chain(copies.iter().map(|&(from, _)| from)) {
            let made_here = copies.iter().any(|&(_, to)| to == id);
            if !made_here && self.number(id).is_some_and(|t| written & bit(t) == 0) && !stage.targets.color.contains(&id) {
                self.error(Some(s), Some(id), "a read of a target nothing wrote");
            }
            if let Some(target) = self.number(id).map(|t| &self.targets[t])
                && (2..=u32::BITS).contains(&target.mip_levels)
            {
                let mut levels = 0u64;
                for (at, previous) in frame.stages[..s].iter().enumerate() {
                    if !self.is_empty(at) && previous.targets.color.contains(&id) && previous.color_mip < u32::BITS as u8 {
                        levels |= 1u64 << previous.color_mip;
                    }
                }
                if levels & ((1u64 << target.mip_levels) - 1) != (1u64 << target.mip_levels) - 1 {
                    self.error(Some(s), Some(id), "the stage samples a color mip chain before all levels are written");
                }
            }
        }
        if stage.depth_read_only && stage.clear.is_some_and(|clear| clear.depth.is_some() || clear.stencil.is_some()) {
            self.error(Some(s), stage.targets.depth, "a clear of a read-only depth");
        }
        self.check_attachments(s, &copies);
        if let StageKind::Copy { from, to } = stage.kind {
            self.check_copy(s, from, to);
        }
        for &(from, to) in &copies {
            self.check_copy_before(s, from, to);
        }
    }

    fn check_attachments(&mut self, s: usize, copies: &[(TargetRef, TargetRef)]) {
        let frame = self.frame;
        let stage = &frame.stages[s];
        let (color, depth) = (&stage.targets.color, stage.targets.depth);
        // A hook opens passes of its own and may sample in one what it drew
        // in another.
        if !matches!(stage.kind, StageKind::Hook(_)) {
            let mut bound = self.content_reads(s);
            bound.extend(stage.reads.iter().filter(|(_, how)| matches!(how, Read::Size)).map(|(id, _)| *id));
            bound.extend(copies.iter().map(|&(_, to)| to));
            for id in bound {
                if color.contains(&id) || (depth == Some(id) && !stage.depth_read_only) {
                    self.error(Some(s), Some(id), "a stage samples what it attaches");
                }
            }
        }
        for (at, &id) in color.iter().enumerate() {
            if color[..at].contains(&id) || depth == Some(id) {
                self.error(Some(s), Some(id), "one target is attached twice");
            }
        }
        let attached: Vec<(TargetRef, bool)> = color.iter().map(|&id| (id, false)).chain(depth.map(|id| (id, true))).collect();
        let mut size = None;
        for (id, as_depth) in attached {
            let Some(target) = self.number(id).map(|t| &self.targets[t]) else { continue };
            let mip = if as_depth { 0 } else { u32::from(stage.color_mip) };
            let (format, mip_levels) = (target.format, target.mip_levels);
            let own = target.size.map(|side| side.checked_shr(mip).unwrap_or(0).max(1));
            if mip >= mip_levels {
                self.error(Some(s), Some(id), "the color attachment mip does not exist");
            }
            if mip_levels > 1 && (stage.content != Content::Overwrite || stage.keep.is_some() || stage.clear.is_some()
                || !matches!(stage.kind, StageKind::Draw(_) | StageKind::FullScreen(_))) {
                self.error(Some(s), Some(id), "a mip attachment must be overwritten by a draw");
            }
            if format.is_depth_stencil_format() != as_depth {
                self.error(Some(s), Some(id), "color and depth are attached in each other's place");
            }
            if *size.get_or_insert(own) != own {
                self.error(Some(s), Some(id), "attachments of different sizes");
            }
        }
        if let (Some([x, y, width, height]), Some(size)) = (viewport(stage), size) {
            let fits = |start: u32, length: u32, side: u32| length > 0 && u64::from(start) + u64::from(length) <= u64::from(side);
            if !fits(x, width, size[0]) || !fits(y, height, size[1]) {
                self.error(Some(s), None, "the viewport is not inside the targets");
            }
        }
    }

    fn check_copy(&mut self, s: usize, from: TargetRef, to: TargetRef) {
        let (Some(a), Some(b)) = (self.number(from), self.number(to)) else { return };
        let (a, b) = (&self.targets[a], &self.targets[b]);
        // Depth is copied by drawing, so any depth goes into any other.
        let formats = a.format == b.format || (a.format.has_depth_aspect() && b.format.has_depth_aspect());
        if from == to || a.size != b.size || !formats || a.mip_levels != 1 || b.mip_levels != 1 {
            self.error(Some(s), Some(to), "a copy between targets that differ in size or format, or are one");
        }
    }

    /// A copy before a draw may also go to a target of another size, filtered
    /// (`ScreenStages::copy_color_scaled`).
    fn check_copy_before(&mut self, s: usize, from: TargetRef, to: TargetRef) {
        let (Some(a), Some(b)) = (self.number(from), self.number(to)) else { return };
        let (a, b) = (&self.targets[a], &self.targets[b]);
        if from == to || a.format != b.format || a.format.is_depth_stencil_format() || a.mip_levels != 1 || b.mip_levels != 1 {
            self.error(Some(s), Some(to), "a copy between targets that differ in format, or are one");
        }
    }

    /// What stage `s` does in this picture; `written`: what the stages before
    /// it write.
    fn uses(&self, s: usize, written: Targets) -> StageUses {
        let stage = &self.frame.stages[s];
        let clear = stage.clear.unwrap_or_default();
        let clears = clear.color.is_some() || clear.depth.is_some() || clear.stencil.is_some();
        let only_clear = if clears { Role::Clears } else { Role::Rest };
        let role = match &stage.kind {
            StageKind::Draw(_) if self.is_empty(s) => only_clear,
            StageKind::Clear => only_clear,
            StageKind::Draw(_) | StageKind::FullScreen(_) => Role::Draws,
            StageKind::Copy { .. } => Role::Copies,
            StageKind::Hook(_) => Role::Hook,
        };
        let mut uses = Vec::new();
        let mut add = |id: TargetRef, what: Use| {
            if let Some(t) = self.number(id) {
                uses.push((t, what));
            }
        };
        // What the clear covers of the depth target: all of it, or one of
        // its two halves.
        let depth_whole = |id: TargetRef| {
            let stencil = self.number(id).is_some_and(|t| self.targets[t].format.has_stencil_aspect());
            clear.depth.is_some() && (clear.stencil.is_some() || !stencil)
        };
        let depth = stage.targets.depth;
        match role {
            Role::Rest => {}
            Role::Clears => {
                if clear.color.is_some() {
                    stage.targets.color.iter().for_each(|&id| add(id, Use::Clear));
                }
                if let Some(id) = depth.filter(|_| clear.depth.is_some() || clear.stencil.is_some()) {
                    add(id, if depth_whole(id) { Use::Clear } else { Use::Attach });
                }
            }
            Role::Copies => {
                if let StageKind::Copy { from, to } = stage.kind {
                    add(from, Use::CopyFrom);
                    add(to, Use::CopyTo);
                }
            }
            Role::Draws | Role::Hook => {
                let copies = self.copies(s);
                let reads = self.content_reads(s);
                for (id, how) in &stage.reads {
                    if matches!(how, Read::Size) && !reads.contains(id) {
                        add(*id, Use::SampleSize);
                    }
                }
                for id in reads {
                    // What the stage copies itself needs no content from
                    // before; if a stage before it wrote some, a material
                    // that asks for no copy samples that.
                    let made_here = copies.iter().any(|&(_, to)| to == id) && self.number(id).is_some_and(|t| written & bit(t) == 0);
                    if !made_here {
                        add(id, Use::Sample);
                    }
                }
                for (from, to) in copies {
                    add(from, Use::CopyFrom);
                    add(to, Use::CopyTo);
                }
                // A hook clears by itself, if at all.
                let own_clear = role == Role::Draws;
                let color = match stage.content {
                    Content::Overwrite => Use::Overwrite,
                    Content::Keep => Use::Attach,
                };
                let color = if own_clear && clear.color.is_some() { Use::Clear } else { color };
                for &id in &stage.targets.color {
                    // Overwriting one level does not overwrite the texture's
                    // other levels. They are all live until the next sample.
                    let mip_chain = self.number(id).is_some_and(|t| self.targets[t].mip_levels > 1);
                    add(id, if mip_chain { Use::Attach } else { color });
                }
                if let Some(id) = depth {
                    let what = if stage.depth_read_only {
                        Use::AttachReadOnly
                    } else if own_clear && depth_whole(id) {
                        Use::Clear
                    } else {
                        Use::Attach
                    };
                    add(id, what);
                }
            }
        }
        StageUses { role, uses }
    }
}

fn copies_of(draw: &DrawStage) -> impl Iterator<Item = (TargetRef, TargetRef)> + '_ {
    draw.copy_before.iter().map(|copy| (copy.from, copy.to))
}

fn viewport(stage: &StageDesc) -> Option<[u32; 4]> {
    stage.view.as_ref().and_then(|view| view.viewport)
}

/// What a stage's targets are worth.
struct Life {
    runs: bool,
    /// Targets whose content is read after the stage.
    live: Targets,
    /// Those, and targets that are still bound for their size: wgpu clears a
    /// texture without content when it is bound, which is a pass of its own.
    bound: Targets,
}

/// Which stages run and what is read after each, from the last to the first.
fn lives(recipe: &Recipe<'_>, stages: &[StageUses], outputs: Targets) -> Vec<Life> {
    let (mut live, mut bound) = (outputs, outputs);
    let mut lives: Vec<Life> = stages
        .iter()
        .zip(&recipe.frame.stages)
        .rev()
        .map(|(stage, desc)| {
            let writes = stage.writes();
            let runs = match stage.role {
                Role::Rest => false,
                Role::Clears | Role::Draws | Role::Copies => writes & live != 0,
                // Without a target it is there for what it does elsewhere.
                Role::Hook => writes == 0 || writes & live != 0 || matches!(&desc.kind, StageKind::Hook(hook) if hook.runs_unread()),
            };
            let life = Life { runs, live, bound };
            if runs {
                for &(t, what) in stage.uses.iter().rev() {
                    match what {
                        Use::Clear | Use::Overwrite | Use::CopyTo => {
                            live &= !bit(t);
                            bound &= !bit(t);
                        }
                        // A color is needed before if it is read after.
                        // Depth and stencil are read by the test itself.
                        Use::Attach if !recipe.targets[t].format.is_depth_stencil_format() => {}
                        // The stage copies what it has drawn itself.
                        Use::CopyFrom if stage.uses.contains(&(t, Use::Clear)) || stage.uses.contains(&(t, Use::Overwrite)) => {}
                        Use::Attach | Use::AttachReadOnly | Use::Sample | Use::CopyFrom => {
                            live |= bit(t);
                            bound |= bit(t);
                        }
                        Use::SampleSize => bound |= bit(t),
                    }
                }
            }
            life
        })
        .collect();
    lives.reverse();
    lives
}

/// Whether `next` can go on in the pass of `first`: two full-screen stages
/// that write only stencil in the same place, as the bits of a stipple
/// pattern do. Stencil has no value that storing and loading a tile could
/// round.
fn can_share(first: &StageDesc, next: &StageDesc) -> bool {
    let marks = |stage: &StageDesc| {
        matches!(stage.kind, StageKind::FullScreen(_))
            && stage.targets.color.is_empty()
            && stage.targets.depth == Some(TargetRef::Depth)
            && stage.targets.inputs.is_empty()
            && stage.reads.is_empty()
            && stage.keep.is_none()
            && stage.state.as_ref().is_some_and(|state| !state.depth_write && state.stencil.state().write_mask != 0)
    };
    marks(first) && marks(next) && next.clear.is_none() && first.depth_read_only == next.depth_read_only && first.scissor == next.scissor && viewport(first) == viewport(next)
}

/// How many versions of one target there may be, and how much all versions
/// of the frame may take. Past that a version is filled again.
const MAX_VERSIONS: usize = 8;
const MAX_VERSION_BYTES: u64 = 64 << 20;

/// Draw passes between two [`Node::Cut`]s. A level has some 50 draws in one,
/// and an encoder of about 400 is worth a worker of its own.
const PASSES_PER_CUT: u32 = 8;

/// All a target is used for. One set for all of them, so that a texture fits
/// whatever the next frame does with it.
const SHARED_USAGE: wgpu::TextureUsages =
    wgpu::TextureUsages::RENDER_ATTACHMENT.union(wgpu::TextureUsages::TEXTURE_BINDING).union(wgpu::TextureUsages::COPY_SRC).union(wgpu::TextureUsages::COPY_DST);
const TRANSIENT_USAGE: wgpu::TextureUsages = wgpu::TextureUsages::RENDER_ATTACHMENT.union(wgpu::TextureUsages::TRANSIENT_ATTACHMENT);

/// A clear that waits for the next pass on its target.
#[derive(Clone, Copy)]
struct Pending {
    stage: usize,
    color: Option<[f64; 4]>,
    depth: Option<f32>,
    stencil: Option<u32>,
}

/// A target while the frame is put together.
#[derive(Clone, Default)]
struct State {
    /// Its rows of [`CompiledFrame::targets`], by version.
    versions: Vec<u16>,
    /// The version in use, into `versions`.
    current: usize,
    /// It holds something this frame put there.
    written: bool,
    pending: Option<Pending>,
}

/// A row of [`CompiledFrame::targets`] while the frame is put together.
#[derive(Clone, Copy, Default)]
struct Row {
    filled: bool,
    /// By a stage with a [`StageDesc::keep`].
    kept: bool,
    /// Used for something else than one pass that needs nothing before or
    /// after it.
    shared: bool,
}

struct ScratchSlot {
    row: usize,
    first: usize,
    last: usize,
    /// Raw texture copies should keep the backing's format equal to the
    /// logical format. Every occupant must be copy-free to share two views.
    copy_free: bool,
}

struct Builder<'a> {
    recipe: &'a Recipe<'a>,
    caps: &'a GraphCaps,
    /// Whether this backend takes the pass's word for what it loads and
    /// discards. wgpu's D3D12 does not: a clear costs a full write there, and
    /// nothing is ever discarded.
    tells: bool,
    states: Vec<State>,
    rows: Vec<Row>,
    version_bytes: u64,
    draw_passes: u32,
    compiled: CompiledFrame,
}

impl<'a> Builder<'a> {
    fn new(recipe: &'a Recipe<'a>, caps: &'a GraphCaps) -> Self {
        let mut states = vec![State::default(); recipe.targets.len()];
        if let Some(t) = recipe.number(TargetRef::Frame(TargetId::PreviousPicture)) {
            states[t].written = true;
        }
        let tells = match caps.backend {
            wgpu::Backend::Dx12 => false,
            wgpu::Backend::Metal | wgpu::Backend::Vulkan | wgpu::Backend::Gl | wgpu::Backend::BrowserWebGpu | wgpu::Backend::Noop => true,
        };
        Self {
            recipe,
            caps,
            tells,
            states,
            rows: Vec::new(),
            version_bytes: 0,
            draw_passes: 0,
            compiled: CompiledFrame { targets: Vec::new(), nodes: Vec::new(), reuse: Vec::new() },
        }
    }

    fn build(mut self, stages: &[StageUses], lives: &[Life], outputs: Targets) -> CompiledFrame {
        for (s, (stage, life)) in stages.iter().zip(lives).enumerate() {
            if !life.runs {
                continue;
            }
            match stage.role {
                Role::Rest => {}
                Role::Clears => self.put_off(s, stage, life),
                Role::Draws => {
                    self.read(s, stage);
                    self.pass(s, stage, life);
                }
                Role::Copies => {
                    self.read(s, stage);
                    self.write_outside(stage, Use::CopyTo);
                    self.compiled.nodes.push(Node::Copy { stage: s as u16 });
                }
                Role::Hook => self.hook(s, stage),
            }
        }
        for t in 0..self.states.len() {
            if outputs & bit(t) != 0 {
                self.ensure_content(t, stages.len().saturating_sub(1));
                let row = self.row(t);
                self.rows[usize::from(row)].shared = true;
            }
        }
        self.mark_transient();
        self.plan_scratch(stages, lives, outputs);
        self.compiled
    }

    /// Reuse only frame-local color textures with compatible descriptors.
    /// A stage reading A while writing B needs two textures even if this
    /// is A's last read. Include size-only bindings and copies in the span.
    fn plan_scratch(&mut self, stages: &[StageUses], lives: &[Life], outputs: Targets) {
        if cfg!(feature = "test-support") && std::env::var_os("BLAM_DISTINCT_TARGETS").is_some() {
            return;
        }
        let mut spans = vec![(usize::MAX, 0); self.states.len()];
        let mut excluded = outputs;
        let mut copied = 0;
        for (s, (stage, life)) in stages.iter().zip(lives).enumerate() {
            if !life.runs {
                continue;
            }
            for &(t, usage) in &stage.uses {
                let (first, last) = &mut spans[t];
                if *first == usize::MAX {
                    // A conditional copy between draws may never execute.
                    let replaces = matches!(usage, Use::Clear | Use::Overwrite)
                        || (usage == Use::CopyTo && stage.role == Role::Copies);
                    if !replaces {
                        excluded |= bit(t);
                    }
                    *first = s;
                }
                *last = s;
                if matches!(usage, Use::CopyFrom | Use::CopyTo) {
                    copied |= bit(t);
                }
                if stage.role == Role::Hook || self.keeps(s) {
                    excluded |= bit(t);
                }
            }
        }
        // Each slot holds one or more disjoint intervals. Use their union's
        // bounding interval, so a third row cannot overlap either occupant.
        let mut slots: Vec<ScratchSlot> = Vec::new();
        for row in 0..self.compiled.targets.len() {
            let target = &self.compiled.targets[row];
            let TargetRef::Frame(id) = target.id else { continue };
            if matches!(id, TargetId::PreviousPicture | TargetId::Exposure)
                || target.mip_levels != 1 || target.format.is_depth_stencil_format()
                || target.usage.contains(wgpu::TextureUsages::TRANSIENT_ATTACHMENT)
                || self.rows[row].kept
            {
                continue;
            }
            let Some(t) = self.recipe.number(target.id) else { continue };
            let (first, last) = spans[t];
            if excluded & bit(t) != 0 || first == usize::MAX || self.states[t].versions.len() != 1 {
                continue;
            }
            let format = target.format;
            let copy_free = copied & bit(t) == 0;
            let available = slots.iter_mut().filter(|slot| {
                let previous = &self.compiled.targets[slot.row];
                if !(slot.last < first || last < slot.first) || target.size != previous.size || target.usage != previous.usage {
                    return false;
                }
                if format == previous.format && previous.alternate_view.is_none() {
                    return true;
                }
                self.caps.view_formats && slot.copy_free && copy_free
                    && (format == previous.format || rgba8_view_pair(format, previous.format))
            }).min_by_key(|slot| self.compiled.targets[slot.row].format != format);
            if let Some(slot) = available {
                let previous = &mut self.compiled.targets[slot.row];
                if previous.format != format {
                    previous.alternate_view = Some(format);
                }
                slot.first = slot.first.min(first);
                slot.last = slot.last.max(last);
                slot.copy_free &= copy_free;
                self.compiled.reuse.push((row, slot.row));
            } else {
                slots.push(ScratchSlot { row, first, last, copy_free });
            }
        }
    }

    fn keeps(&self, s: usize) -> bool {
        self.recipe.frame.stages[s].keep.is_some()
    }

    /// The clear of stage `s` waits for the next pass on each target.
    fn put_off(&mut self, s: usize, stage: &StageUses, life: &Life) {
        let clear = self.recipe.frame.stages[s].clear.unwrap_or_default();
        for &(t, _) in &stage.uses {
            if life.live & bit(t) == 0 {
                continue;
            }
            let pending = self.states[t].pending.get_or_insert(Pending { stage: s, color: None, depth: None, stencil: None });
            pending.stage = s;
            if self.recipe.targets[t].format.is_depth_stencil_format() {
                pending.depth = clear.depth.or(pending.depth);
                pending.stencil = clear.stencil.or(pending.stencil);
            } else {
                pending.color = clear.color;
            }
        }
    }

    /// Everything stage `s` reads holds its content before the stage starts.
    fn read(&mut self, s: usize, stage: &StageUses) {
        for &(t, what) in &stage.uses {
            let attached = stage.uses.iter().any(|&(other, how)| other == t && matches!(how, Use::Clear | Use::Overwrite | Use::Attach));
            match what {
                // Its own attachment: the pass loads or clears it.
                Use::CopyFrom if attached => {}
                Use::Sample | Use::CopyFrom | Use::AttachReadOnly => self.ensure_content(t, s),
                Use::SampleSize | Use::Clear | Use::Overwrite | Use::Attach | Use::CopyTo => continue,
            }
            if what != Use::AttachReadOnly {
                let row = self.row(t);
                self.rows[usize::from(row)].shared = true;
            }
        }
        for &(t, what) in &stage.uses {
            if what == Use::SampleSize {
                let row = self.row(t);
                self.rows[usize::from(row)].shared = true;
            }
        }
    }

    fn hook(&mut self, s: usize, stage: &StageUses) {
        self.read(s, stage);
        for &(t, what) in &stage.uses {
            if what == Use::Attach {
                self.ensure_content(t, s);
            }
        }
        self.write_outside(stage, Use::Attach);
        self.write_outside(stage, Use::Overwrite);
        // The answers of the last frame's tests are asked for as early as the
        // GPU can have them, not when the whole frame is through.
        if self.recipe.frame.stages[s].id == StageId::OcclusionPoll && !self.compiled.nodes.is_empty() {
            self.compiled.nodes.push(Node::Submit);
            self.draw_passes = 0;
        }
        self.compiled.nodes.push(Node::Hook { stage: s as u16 });
    }

    /// The targets of `stage` that it uses for `how` are written by commands
    /// that are no pass of this plan. They go into the version in use: only a
    /// pass starts another ([`CompiledFrame::target_at`]).
    fn write_outside(&mut self, stage: &StageUses, how: Use) {
        for &(t, what) in &stage.uses {
            if what == how {
                let row = usize::from(self.row(t));
                self.rows[row].shared = true;
                self.rows[row].filled = true;
                self.states[t].written = true;
                self.states[t].pending = None;
            }
        }
    }

    fn pass(&mut self, s: usize, stage: &StageUses, life: &Life) {
        let recipe = self.recipe;
        let desc = &recipe.frame.stages[s];
        if self.join(s, desc, life) {
            return;
        }
        let keep = self.keeps(s);
        let clear = desc.clear.unwrap_or_default();
        let mut color = Vec::with_capacity(desc.targets.color.len());
        for t in desc.targets.color.iter().filter_map(|&id| recipe.number(id)) {
            let pending = self.states[t].pending.take();
            let own = clear.color.or(pending.and_then(|pending| pending.color));
            let written = self.states[t].written;
            // Nothing the stage finds in the target shows anywhere.
            let worthless = desc.content == Content::Overwrite || (life.live & bit(t) == 0 && !stage.uses.contains(&(t, Use::CopyFrom)));
            let load = match own {
                Some(value) => wgpu::LoadOp::Clear(color_of(value)),
                None if worthless && !self.tells => wgpu::LoadOp::Load,
                None if worthless || !written => wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                None => wgpu::LoadOp::Load,
            };
            let chain = recipe.targets[t].mip_levels > 1;
            let row = if !chain && (own.is_some() || desc.content == Content::Overwrite || !written) { self.fresh_row(t, keep) } else { self.row(t) };
            self.states[t].written = true;
            color.push(Attachment { target: row, load, store: self.store(life, t, keep) });
        }
        let depth = desc.targets.depth.and_then(|id| recipe.number(id)).map(|t| {
            if desc.depth_read_only { self.tested(t) } else { self.depth(t, clear.depth, clear.stencil, keep, self.store(life, t, keep)) }
        });
        if stage.uses.iter().any(|&(_, what)| what == Use::CopyTo) {
            // Its pass is interrupted, so what it attaches leaves the tiles.
            for target in color.iter().map(|color| color.target).chain(depth.iter().map(|depth| depth.target)) {
                self.rows[usize::from(target)].shared = true;
            }
            self.write_outside(stage, Use::CopyTo);
        }
        self.cut_before_draws(desc);
        self.compiled.nodes.push(Node::Pass(PassPlan { stages: s as u16..s as u16 + 1, color_mip: desc.color_mip, color, depth }));
    }

    /// Stage `s` goes on in the pass before it, if it can.
    fn join(&mut self, s: usize, desc: &StageDesc, life: &Life) -> bool {
        let Some(Node::Pass(before)) = self.compiled.nodes.last() else { return false };
        if before.stages.is_empty() || usize::from(before.stages.end) != s || !can_share(&self.recipe.frame.stages[s - 1], desc) {
            return false;
        }
        let Some(t) = desc.targets.depth.and_then(|id| self.recipe.number(id)) else { return false };
        let store = self.store(life, t, false);
        if let Some(Node::Pass(before)) = self.compiled.nodes.last_mut() {
            before.stages.end += 1;
            if let Some(depth) = before.depth.as_mut().filter(|depth| !depth.read_only) {
                (depth.depth.store, depth.stencil.store) = (store, store);
            }
        }
        true
    }

    fn cut_before_draws(&mut self, desc: &StageDesc) {
        if !matches!(desc.kind, StageKind::Draw(_)) {
            return;
        }
        if self.draw_passes == PASSES_PER_CUT {
            self.compiled.nodes.push(Node::Cut);
            self.draw_passes = 0;
        }
        self.draw_passes += 1;
    }

    /// A depth target that is only tested against. Its content is there
    /// ([`Self::read`]).
    fn tested(&mut self, t: usize) -> DepthAttachment {
        let target = self.row(t);
        self.rows[usize::from(target)].shared = true;
        DepthAttachment {
            target,
            read_only: true,
            depth: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
            stencil: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
        }
    }

    /// A depth target that is written, cleared to `depth` and `stencil` or to
    /// what still waits for it. Both halves are stored or discarded together:
    /// wgpu makes a pass of its own to discard one of them.
    fn depth(&mut self, t: usize, depth: Option<f32>, stencil: Option<u32>, keep: bool, store: wgpu::StoreOp) -> DepthAttachment {
        let pending = self.states[t].pending.take();
        let depth = depth.or(pending.and_then(|pending| pending.depth));
        let stencil = stencil.or(pending.and_then(|pending| pending.stencil));
        let written = std::mem::replace(&mut self.states[t].written, true);
        let whole = depth.is_some() && (stencil.is_some() || !self.recipe.targets[t].format.has_stencil_aspect());
        let target = if whole || !written { self.fresh_row(t, keep) } else { self.row(t) };
        let depth = depth.or((!written).then_some(DEPTH_CLEAR));
        let stencil = stencil.or((!written).then_some(0));
        DepthAttachment {
            target,
            read_only: false,
            depth: wgpu::Operations { load: depth.map_or(wgpu::LoadOp::Load, wgpu::LoadOp::Clear), store },
            stencil: wgpu::Operations { load: stencil.map_or(wgpu::LoadOp::Load, wgpu::LoadOp::Clear), store },
        }
    }

    fn store(&self, life: &Life, t: usize, keep: bool) -> wgpu::StoreOp {
        // On a backend that does not discard, wgpu would still take the
        // content for lost and clear the target before the next use.
        if keep || !self.tells || life.bound & bit(t) != 0 { wgpu::StoreOp::Store } else { wgpu::StoreOp::Discard }
    }

    /// Target `t` holds what stage `s` expects to find in it: a clear that
    /// waits is made now, and what no pass of this frame has drawn into is
    /// cleared to zero instead of showing another picture's rest. That
    /// happens where the stage that would have written it has no draws.
    fn ensure_content(&mut self, t: usize, s: usize) {
        let pending = self.states[t].pending;
        if pending.is_none() && self.states[t].written {
            return;
        }
        let stages = pending.map_or(s as u16..s as u16, |pending| pending.stage as u16..pending.stage as u16 + 1);
        let keep = pending.is_some_and(|pending| self.keeps(pending.stage));
        let store = wgpu::StoreOp::Store;
        let pass = if self.recipe.targets[t].format.is_depth_stencil_format() {
            PassPlan { stages, color_mip: 0, color: Vec::new(), depth: Some(self.depth(t, None, None, keep, store)) }
        } else {
            let value = self.states[t].pending.take().and_then(|pending| pending.color).map_or(wgpu::Color::TRANSPARENT, color_of);
            let target = self.fresh_row(t, keep);
            self.states[t].written = true;
            PassPlan { stages, color_mip: 0, color: vec![Attachment { target, load: wgpu::LoadOp::Clear(value), store }], depth: None }
        };
        self.compiled.nodes.push(Node::Pass(pass));
    }

    /// The version of target `t` in use.
    fn row(&mut self, t: usize) -> u16 {
        match self.states[t].versions.get(self.states[t].current) {
            Some(&row) => row,
            None => self.add_version(t),
        }
    }

    fn add_version(&mut self, t: usize) -> u16 {
        let row = self.compiled.targets.len() as u16;
        let Declared { id, format, size, mip_levels } = self.recipe.targets[t];
        let state = &mut self.states[t];
        self.compiled.targets.push(PhysicalTarget { id, version: state.versions.len() as u16, format, size, mip_levels, usage: SHARED_USAGE, alternate_view: None });
        self.rows.push(Row::default());
        state.versions.push(row);
        state.current = state.versions.len() - 1;
        row
    }

    /// The version of target `t` that a stage fills whole. What the target
    /// held is dead then, so one version is enough, unless a stage wants its
    /// content kept for the next frames (`keep`): no other stage fills that
    /// one. When there is no room for another, the last is filled again; its
    /// readers are through, since the stages run in the order of the list,
    /// and only it loses what it kept.
    fn fresh_row(&mut self, t: usize, keep: bool) -> u16 {
        let Declared { format, size, .. } = self.recipe.targets[t];
        let bytes = texture_bytes(format, size);
        let versions = &self.states[t].versions;
        let row_of = |row: &u16| self.rows[usize::from(*row)];
        let free = versions.iter().position(|row| !row_of(row).filled || (!keep && !row_of(row).kept));
        let room = versions.is_empty() || (versions.len() < MAX_VERSIONS && self.version_bytes + bytes <= MAX_VERSION_BYTES);
        // A target nobody keeps has one version, however large.
        let counts = keep || !versions.is_empty();
        let row = match free {
            Some(at) => {
                self.states[t].current = at;
                self.states[t].versions[at]
            }
            None if room => {
                self.version_bytes += if counts { bytes } else { 0 };
                self.add_version(t)
            }
            None => {
                let at = versions.iter().position(|row| !row_of(row).kept).unwrap_or(versions.len() - 1);
                self.states[t].current = at;
                self.states[t].versions[at]
            }
        };
        let filled = &mut self.rows[usize::from(row)];
        filled.filled = true;
        filled.kept |= keep;
        row
    }

    /// A target that lives inside one pass needs no memory where the device
    /// has tiles for it.
    fn mark_transient(&mut self) {
        if !self.caps.transient {
            return;
        }
        let mut passes = vec![0_u32; self.rows.len()];
        let mut inside = vec![true; self.rows.len()];
        for node in &self.compiled.nodes {
            let Node::Pass(pass) = node else { continue };
            for color in &pass.color {
                let at = usize::from(color.target);
                passes[at] += 1;
                inside[at] &= matches!(color.load, wgpu::LoadOp::Clear(_)) && color.store == wgpu::StoreOp::Discard;
            }
            if let Some(depth) = &pass.depth {
                let at = usize::from(depth.target);
                passes[at] += 1;
                inside[at] &= !depth.read_only
                    && matches!(depth.depth.load, wgpu::LoadOp::Clear(_))
                    && matches!(depth.stencil.load, wgpu::LoadOp::Clear(_))
                    && depth.depth.store == wgpu::StoreOp::Discard;
            }
        }
        for (at, target) in self.compiled.targets.iter_mut().enumerate() {
            if passes[at] == 1 && inside[at] && !self.rows[at].shared && target.mip_levels == 1 {
                target.usage = TRANSIENT_USAGE;
            }
        }
    }
}

fn rgba8_view_pair(a: wgpu::TextureFormat, b: wgpu::TextureFormat) -> bool {
    use wgpu::TextureFormat::{Rgba8Unorm, Rgba8UnormSrgb};
    matches!((a, b), (Rgba8Unorm, Rgba8UnormSrgb) | (Rgba8UnormSrgb, Rgba8Unorm))
}

fn color_of([r, g, b, a]: [f64; 4]) -> wgpu::Color {
    wgpu::Color { r, g, b, a }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rasterizer::{PassState, StencilKey};
    use crate::render::render_stages::{ClearValues, CopyBefore, CopyWhen, FrameHook, FullScreenShader, FullScreenStage, HdrFormat, HookContext, TargetDesc, TargetSet};
    use blam_shade::stage::ShaderId;
    use std::sync::Arc;
    use wgpu::{LoadOp, StoreOp, TextureFormat};

    const BEHIND: TargetRef = TargetRef::Frame(TargetId::Behind);
    const MAP: TargetRef = TargetRef::Frame(TargetId::ShadowMap);
    const RED: [f64; 4] = [1.0, 0.0, 0.0, 1.0];

    #[derive(Debug)]
    struct Nothing;
    impl FrameHook for Nothing {
        fn record(&self, _: &mut HookContext<'_>) -> Result<(), String> {
            Ok(())
        }
    }

    fn caps() -> GraphCaps {
        GraphCaps {
            backend: wgpu::Backend::Metal,
            hdr: TextureFormat::Rgba16Float,
            depth: TextureFormat::Depth32FloatStencil8,
            size: [800, 600],
            unorm16: true,
            packed_hdr: true,
            transient: true,
            view_formats: false,
            uniform_limit: 64 << 10,
            max_volume: 2048,
        }
    }

    fn into(mut stage: StageDesc, color: &[TargetRef], depth: Option<TargetRef>) -> StageDesc {
        stage.targets = TargetSet { color: color.to_vec(), depth, inputs: Vec::new() };
        stage
    }

    fn draw(color: &[TargetRef], depth: Option<TargetRef>) -> StageDesc {
        into(StageDesc::draw(StageId::Objects, DrawStage::default()), color, depth)
    }

    fn full_screen(color: &[TargetRef], inputs: &[TargetRef]) -> StageDesc {
        let mut stage = into(StageDesc::full_screen(StageId::Composite, FullScreenStage { shader: FullScreenShader::One(ShaderId(1)), constants: None }), color, None);
        stage.targets.inputs = inputs.to_vec();
        stage
    }

    fn clear(color: &[TargetRef], depth: Option<TargetRef>) -> StageDesc {
        let mut stage = into(StageDesc::clear(StageId::Clear), color, depth);
        stage.clear = Some(all(RED));
        stage
    }

    fn all(color: [f64; 4]) -> ClearValues {
        ClearValues { color: Some(color), depth: Some(DEPTH_CLEAR), stencil: Some(0) }
    }

    fn cleared(mut stage: StageDesc) -> StageDesc {
        stage.clear = Some(all([0.0; 4]));
        stage
    }

    fn overwrites(mut stage: StageDesc) -> StageDesc {
        stage.content = Content::Overwrite;
        stage
    }

    /// The full-size target `id` in the scene's float format.
    fn whole(id: TargetId) -> TargetDesc {
        TargetDesc::full(id, TextureFormat::Rgba16Float)
    }

    /// The size of an object's shadow map, small enough for eight.
    fn map(side: u32) -> TargetDesc {
        TargetDesc::sized(TargetId::ShadowMap, TextureFormat::Rgba8Unorm, [side; 2])
    }

    fn frame(targets: Vec<TargetDesc>, stages: Vec<StageDesc>) -> FrameDesc {
        FrameDesc { targets, stages, hdr: HdrFormat::Wide, ..FrameDesc::default() }
    }

    fn compile(frame: &FrameDesc) -> CompiledFrame {
        compile_as(frame, &PlannedReads::default(), &caps())
    }

    fn compile_as(frame: &FrameDesc, planned: &PlannedReads, caps: &GraphCaps) -> CompiledFrame {
        FrameGraph::compile(frame, planned, &FrameOutputs::default(), caps).expect("a frame without faults")
    }

    fn faults(frame: &FrameDesc, planned: &PlannedReads) -> Vec<(Option<TargetRef>, &'static str)> {
        let errors = FrameGraph::compile(frame, planned, &FrameOutputs::default(), &caps()).expect_err("a frame with a fault");
        errors.into_iter().map(|error| (error.target, error.what)).collect()
    }

    fn passes(compiled: &CompiledFrame) -> Vec<&PassPlan> {
        compiled.nodes.iter().filter_map(|node| if let Node::Pass(pass) = node { Some(pass) } else { None }).collect()
    }

    fn row(compiled: &CompiledFrame, id: TargetRef) -> Option<&PhysicalTarget> {
        compiled.targets.iter().find(|target| target.id == id)
    }

    #[test]
    fn scratch_colors_reuse_only_after_the_last_reader_and_never_over_outputs() {
        let [a, b, c] = [TargetId::Spare0, TargetId::Spare1, TargetId::BloomFull];
        let [x, y, z] = [a, b, c].map(TargetRef::Frame);
        let mut chain = frame(vec![whole(a), whole(b), whole(c)], vec![
            cleared(draw(&[x], None)),
            overwrites(full_screen(&[y], &[x])),
            overwrites(full_screen(&[z], &[y])),
            overwrites(full_screen(&[TargetRef::Ldr], &[z])),
        ]);
        let compiled = compile(&chain);
        let reused: Vec<_> = compiled.reuse.iter().map(|&(new, old)| (compiled.targets[new].id, compiled.targets[old].id)).collect();
        assert_eq!(reused, [(z, x)]);
        let output = FrameOutputs { exposure: Some(a), ..Default::default() };
        assert!(FrameGraph::compile(&chain, &PlannedReads::default(), &output, &caps()).unwrap().reuse.is_empty());
        chain.stages[2].targets.inputs.push(x);
        assert!(compile(&chain).reuse.is_empty(), "reading x in the pass writing z forbids sharing");
    }

    #[test]
    fn linear_and_srgb_scratch_need_disjoint_uses_and_view_format_support() {
        let [albedo, composited] = [TargetId::Albedo, TargetId::Composited].map(TargetRef::Frame);
        let mut frame = frame(vec![
            TargetDesc::full(TargetId::Albedo, TextureFormat::Rgba8UnormSrgb),
            TargetDesc::full(TargetId::Composited, TextureFormat::Rgba8Unorm),
        ], vec![
            cleared(draw(&[albedo], None)),
            overwrites(full_screen(&[TargetRef::Hdr], &[albedo])),
            overwrites(full_screen(&[composited], &[TargetRef::Hdr])),
            overwrites(full_screen(&[TargetRef::Ldr], &[composited])),
        ]);
        let caps = GraphCaps { view_formats: true, ..caps() };
        let compile = |frame: &FrameDesc| compile_as(frame, &PlannedReads::default(), &caps);
        let compiled = compile(&frame);
        let (root, alias) = (compiled.target_at(0, albedo).unwrap(), compiled.target_at(2, composited).unwrap());
        assert_eq!(compiled.reuse, [(alias, root)]);
        assert_eq!(compiled.targets[root].format, TextureFormat::Rgba8UnormSrgb);
        assert_eq!(compiled.targets[root].alternate_view, Some(TextureFormat::Rgba8Unorm));
        assert_eq!(compiled.targets[alias].format, TextureFormat::Rgba8Unorm);
        assert_eq!(compiled.targets[alias].alternate_view, None);

        let unsupported = GraphCaps { view_formats: false, ..caps.clone() };
        assert!(compile_as(&frame, &PlannedReads::default(), &unsupported).reuse.is_empty());
        let kept = FrameOutputs { exposure: Some(TargetId::Albedo), ..FrameOutputs::default() };
        assert!(FrameGraph::compile(&frame, &PlannedReads::default(), &kept, &caps).unwrap().reuse.is_empty());

        frame.stages[3] = StageDesc::copy(StageId::FrameCopy, composited, TargetRef::Ldr);
        assert!(compile(&frame).reuse.is_empty(), "a raw copy keeps its scratch format");

        frame.stages[3] = overwrites(full_screen(&[TargetRef::Ldr], &[composited]));
        frame.stages[2].targets.inputs.push(albedo);
        assert!(compile(&frame).reuse.is_empty(), "the last read cannot share its pass's output");
    }

    fn reads(stage: usize, targets: &[TargetRef]) -> PlannedReads {
        let mut reads = vec![Vec::new(); stage + 1];
        reads[stage] = targets.to_vec();
        PlannedReads { reads, ..PlannedReads::default() }
    }

    fn empty(stages: &[usize]) -> PlannedReads {
        let mut empty = vec![false; stages.iter().max().map_or(0, |last| last + 1)];
        stages.iter().for_each(|&s| empty[s] = true);
        PlannedReads { empty, ..PlannedReads::default() }
    }

    /// Water that is not in view takes its copy of the scene and the copy's
    /// target with it; in view, all three are there.
    #[test]
    fn a_draw_stage_without_draws_reads_and_writes_nothing() {
        let mut water = draw(&[TargetRef::Ldr], Some(TargetRef::Depth));
        water.reads = vec![(BEHIND, Read::Material)];
        let level = frame(vec![TargetDesc::full(TargetId::Behind, LDR_FORMAT)], vec![
            cleared(draw(&[TargetRef::Ldr], Some(TargetRef::Depth))),
            StageDesc::copy(StageId::WaterCopy, TargetRef::Ldr, BEHIND),
            water,
        ]);
        let seen = compile_as(&level, &reads(2, &[BEHIND]), &caps());
        assert!(seen.nodes.contains(&Node::Copy { stage: 1 }));
        assert!(row(&seen, BEHIND).is_some());
        assert_eq!(passes(&seen).len(), 2);

        let away = compile_as(&level, &empty(&[2]), &caps());
        assert_eq!(passes(&away).len(), 1);
        assert_eq!(away.nodes.len(), 1);
        assert!(row(&away, BEHIND).is_none());

        // Its clear still counts, and becomes the next pass's.
        let stages = vec![cleared(draw(&[TargetRef::Ldr], None)), draw(&[TargetRef::Ldr], None)];
        let folded = compile_as(&frame(Vec::new(), stages), &empty(&[0]), &caps());
        assert_eq!(folded.nodes.len(), 1);
        assert_eq!(passes(&folded)[0].stages, 1..2);
        assert!(matches!(passes(&folded)[0].color[0].load, LoadOp::Clear(_)));
    }

    #[test]
    fn a_stage_whose_writes_nobody_reads_is_left_out() {
        let compiled = compile(&frame(vec![whole(TargetId::Behind), whole(TargetId::BloomFull)], vec![
            cleared(draw(&[TargetRef::Ldr], None)),
            overwrites(full_screen(&[BEHIND], &[TargetRef::Ldr])),
            overwrites(full_screen(&[TargetRef::Frame(TargetId::BloomFull)], &[BEHIND])),
        ]));
        assert_eq!(passes(&compiled).len(), 1);
        // A target nobody uses, or whose stages are gone, is not allocated.
        assert_eq!(compiled.targets.len(), 1);
        assert_eq!(compiled.targets[0].id, TargetRef::Ldr);
    }

    #[test]
    fn a_color_mip_chain_keeps_each_level_for_the_sample() {
        let ripples = TargetRef::Frame(TargetId::RippleSlope);
        let stages = (0..4)
            .map(|color_mip| StageDesc { color_mip, ..overwrites(draw(&[ripples], None)) })
            .chain([full_screen(&[TargetRef::Ldr], &[ripples])])
            .collect();
        let frame = frame(vec![TargetDesc::mipmapped(TargetId::RippleSlope, LDR_FORMAT, [128; 2], 4)], stages);
        let compiled = compile(&frame);
        let passes = passes(&compiled);
        assert_eq!(passes[..4].iter().map(|pass| pass.color_mip).collect::<Vec<_>>(), [0, 1, 2, 3]);
        assert!(passes[..4].iter().all(|pass| pass.color[0].target == passes[0].color[0].target && pass.color[0].store == StoreOp::Store));
        assert_eq!(row(&compiled, ripples).map(PhysicalTarget::bytes), Some((128 * 128 + 64 * 64 + 32 * 32 + 16 * 16) * 4));
        assert_eq!(faults(&frame, &empty(&[2])), [(Some(ripples), "the stage samples a color mip chain before all levels are written")]);
    }

    #[test]
    fn an_empty_draw_is_not_a_writer() {
        let frame = frame(
            vec![TargetDesc::full(TargetId::Behind, LDR_FORMAT)],
            vec![draw(&[BEHIND], None), full_screen(&[TargetRef::Ldr], &[BEHIND])],
        );
        assert_eq!(faults(&frame, &empty(&[0])), [(Some(BEHIND), "a read of a target nothing wrote")]);
    }

    #[test]
    fn planned_copy_bits_select_the_target_even_without_material_image_metadata() {
        let mut stage = draw(&[TargetRef::Ldr], None);
        let StageKind::Draw(transparents) = &mut stage.kind else { unreachable!() };
        transparents.copy_before.push(CopyBefore { from: TargetRef::Ldr, to: BEHIND, when: CopyWhen::EachDraw });
        let frame = frame(
            vec![TargetDesc::full(TargetId::Behind, LDR_FORMAT)],
            vec![cleared(draw(&[TargetRef::Ldr], None)), stage],
        );
        let planned = PlannedReads { copy_masks: vec![0, 1], ..PlannedReads::default() };
        assert!(row(&compile_as(&frame, &planned, &caps()), BEHIND).is_some());
        assert!(row(&compile(&frame), BEHIND).is_none());
    }

    /// Depth and stencil belong to every later stage that has them attached,
    /// so a prepass stays although no stage names what it writes.
    #[test]
    fn depth_counts_as_read_by_later_stages_with_the_same_depth() {
        let depth = Some(TargetRef::Depth);
        let compiled = compile(&frame(Vec::new(), vec![
            cleared(draw(&[], depth)),
            draw(&[], depth),
            cleared(draw(&[TargetRef::Ldr], None)),
            draw(&[TargetRef::Ldr], depth),
            draw(&[], depth),
        ]));
        let stages: Vec<_> = passes(&compiled).iter().map(|pass| pass.stages.start).collect();
        assert_eq!(stages, [0, 1, 2, 3], "the last stage's depth is read by nobody");
        let mut out = FrameOutputs { depth: true, ..FrameOutputs::default() };
        let frame = frame(Vec::new(), vec![cleared(draw(&[TargetRef::Ldr], depth))]);
        let kept = FrameGraph::compile(&frame, &PlannedReads::default(), &out, &caps()).expect("no fault");
        assert_eq!(passes(&kept)[0].depth.as_ref().map(|depth| depth.depth.store), Some(StoreOp::Store));
        // HDR is asked for, but this frame has none.
        out.hdr = true;
        assert_eq!(FrameGraph::compile(&frame, &PlannedReads::default(), &out, &caps()).expect("no fault"), kept);
    }

    #[test]
    fn a_clear_becomes_the_load_of_the_next_pass_on_its_target() {
        let depth = Some(TargetRef::Depth);
        let compiled = compile(&frame(Vec::new(), vec![
            clear(&[TargetRef::Ldr], depth),
            draw(&[], depth),
            draw(&[TargetRef::Ldr], depth),
        ]));
        let passes = passes(&compiled);
        assert_eq!(passes.len(), 2);
        let prepass = passes[0].depth.as_ref().expect("depth");
        assert_eq!((prepass.depth.load, prepass.stencil.load), (LoadOp::Clear(DEPTH_CLEAR), LoadOp::Clear(0)));
        assert_eq!(passes[1].color[0].load, LoadOp::Clear(color_of(RED)));
        assert_eq!(passes[1].depth.as_ref().expect("depth").depth.load, LoadOp::Load);
    }

    /// A clear that is read before anything draws over it is a pass of its
    /// own, and so is one that ends the frame.
    #[test]
    fn a_clear_that_is_read_as_it_is_gets_its_own_pass() {
        let compiled = compile(&frame(vec![whole(TargetId::Behind)], vec![
            clear(&[BEHIND], None),
            overwrites(full_screen(&[TargetRef::Ldr], &[BEHIND])),
        ]));
        assert_eq!(passes(&compiled).iter().map(|pass| pass.stages.clone()).collect::<Vec<_>>(), [0..1, 1..2]);
        assert_eq!(passes(&compiled)[0].color[0].store, StoreOp::Store);
        let only = compile(&frame(Vec::new(), vec![clear(&[TargetRef::Ldr], None)]));
        assert_eq!(passes(&only).len(), 1);
        assert_eq!(passes(&only)[0].color[0].load, LoadOp::Clear(color_of(RED)));
    }

    /// A pooled texture holds another picture's rest: the first use that
    /// neither clears nor covers it starts from zero. An empty draw keeps
    /// its explicit clear; without that clear it would have no output.
    #[test]
    fn a_first_use_without_a_clear_starts_from_zero() {
        let first = compile(&frame(Vec::new(), vec![draw(&[TargetRef::Ldr], Some(TargetRef::Depth))]));
        let pass = passes(&first)[0];
        assert_eq!(pass.color[0].load, LoadOp::Clear(wgpu::Color::TRANSPARENT));
        assert_eq!(pass.depth.as_ref().map(|depth| (depth.depth.load, depth.stencil.load)), Some((LoadOp::Clear(DEPTH_CLEAR), LoadOp::Clear(0))));

        let frame = frame(vec![whole(TargetId::Behind)], vec![cleared(draw(&[BEHIND], None)), overwrites(full_screen(&[TargetRef::Ldr], &[BEHIND]))]);
        let compiled = compile_as(&frame, &empty(&[0]), &caps());
        let passes = passes(&compiled);
        assert_eq!(passes.len(), 2);
        assert_eq!(passes[0].stages, 0..1);
        assert_eq!(passes[0].color[0].store, StoreOp::Store);
        assert_eq!(passes[0].color[0].load, LoadOp::Clear(wgpu::Color::TRANSPARENT));
    }

    #[test]
    fn a_covered_target_is_not_loaded_and_not_cleared_on_d3d12() {
        let picture = frame(vec![whole(TargetId::Behind)], vec![
            cleared(draw(&[TargetRef::Ldr], None)),
            overwrites(full_screen(&[BEHIND], &[TargetRef::Ldr])),
            overwrites(full_screen(&[TargetRef::Ldr], &[BEHIND])),
        ]);
        let tested = frame(Vec::new(), vec![cleared(draw(&[TargetRef::Ldr], Some(TargetRef::Depth)))]);
        for (backend, load, store) in [
            (wgpu::Backend::Metal, LoadOp::Clear(wgpu::Color::TRANSPARENT), StoreOp::Discard),
            (wgpu::Backend::Vulkan, LoadOp::Clear(wgpu::Color::TRANSPARENT), StoreOp::Discard),
            (wgpu::Backend::Dx12, LoadOp::Load, StoreOp::Store),
        ] {
            let compile = |frame: &FrameDesc| compile_as(frame, &PlannedReads::default(), &GraphCaps { backend, ..caps() });
            assert_eq!(passes(&compile(&picture))[2].color[0].load, load, "{backend:?}");
            assert_eq!(passes(&compile(&tested))[0].depth.as_ref().map(|depth| depth.depth.store), Some(store), "{backend:?}");
        }
    }

    #[test]
    fn content_is_discarded_after_its_last_reader_depth_and_stencil_together() {
        let depth = Some(TargetRef::Depth);
        let compiled = compile(&frame(vec![whole(TargetId::Behind)], vec![
            cleared(draw(&[TargetRef::Hdr], depth)),
            draw(&[TargetRef::Hdr], depth),
            overwrites(full_screen(&[TargetRef::Ldr], &[TargetRef::Hdr])),
        ]));
        let passes = passes(&compiled);
        let stores = |pass: &PassPlan| pass.depth.as_ref().map(|depth| (depth.depth.store, depth.stencil.store));
        assert_eq!(stores(passes[0]), Some((StoreOp::Store, StoreOp::Store)));
        assert_eq!(stores(passes[1]), Some((StoreOp::Discard, StoreOp::Discard)));
        assert_eq!(passes[1].color[0].store, StoreOp::Store, "the picture end samples it");
        assert_eq!(passes[2].color[0].store, StoreOp::Store, "the frame's own picture");
    }

    /// A target bound only for its size keeps its texture, but nothing is
    /// drawn for it.
    #[test]
    fn a_read_of_the_size_needs_the_texture_and_no_content() {
        let mut end = overwrites(full_screen(&[TargetRef::Ldr], &[TargetRef::Hdr, BEHIND]));
        end.reads = vec![(BEHIND, Read::Size)];
        let compiled = compile(&frame(vec![whole(TargetId::Behind)], vec![
            cleared(draw(&[TargetRef::Hdr], None)),
            overwrites(full_screen(&[BEHIND], &[TargetRef::Hdr])),
            end,
        ]));
        assert_eq!(passes(&compiled).len(), 2);
        assert_eq!(row(&compiled, BEHIND).map(|target| target.usage), Some(SHARED_USAGE));
    }

    #[test]
    fn a_target_of_one_pass_is_transient_where_the_device_has_tiles() {
        let depth = Some(TargetRef::Depth);
        let one = frame(Vec::new(), vec![cleared(draw(&[TargetRef::Ldr], depth))]);
        let usage = |frame: &FrameDesc, transient: bool| {
            let compiled = compile_as(frame, &PlannedReads::default(), &GraphCaps { transient, ..caps() });
            [row(&compiled, TargetRef::Depth).map(|target| target.usage), row(&compiled, TargetRef::Ldr).map(|target| target.usage)]
        };
        assert_eq!(usage(&one, true), [Some(TRANSIENT_USAGE), Some(SHARED_USAGE)]);
        assert_eq!(usage(&one, false), [Some(SHARED_USAGE); 2]);
        let two = frame(Vec::new(), vec![cleared(draw(&[TargetRef::Ldr], depth)), draw(&[TargetRef::Ldr], depth)]);
        assert_eq!(usage(&two, true), [Some(SHARED_USAGE); 2]);
        let compiled = compile(&one);
        assert_eq!(row(&compiled, TargetRef::Depth).map(PhysicalTarget::bytes), Some(0));
        assert_eq!(row(&compiled, TargetRef::Ldr).map(PhysicalTarget::bytes), Some(800 * 600 * 4));
    }

    /// `count` casters, each with a map and an apply that samples it.
    fn casters(count: usize, side: u32, key: impl Fn(usize) -> Option<u64>) -> FrameDesc {
        let mut stages = vec![cleared(draw(&[TargetRef::Ldr], None))];
        for caster in 0..count {
            let mut generate = cleared(draw(&[MAP], None));
            generate.id = StageId::ShadowMap;
            generate.keep = key(caster);
            stages.extend([generate, full_screen(&[TargetRef::Ldr], &[MAP])]);
        }
        frame(vec![map(side)], stages)
    }

    /// The version of the map each caster draws, and the one its apply reads.
    fn map_versions(compiled: &CompiledFrame, count: usize) -> Vec<(u16, u16)> {
        let version = |stage: usize| compiled.targets[compiled.target_at(stage as u16, MAP).expect("a map")].version;
        (0..count).map(|caster| (version(1 + 2 * caster), version(2 + 2 * caster))).collect()
    }

    #[test]
    fn each_kept_map_has_a_version_of_its_own_and_its_reader_sees_it() {
        let compiled = compile(&casters(3, 256, |caster| Some(caster as u64)));
        assert_eq!(map_versions(&compiled, 3), [(0, 0), (1, 1), (2, 2)]);
        for pass in passes(&compiled).iter().filter(|pass| pass.stages.start % 2 == 1) {
            assert_eq!(pass.color[0].store, StoreOp::Store, "a kept map is never discarded");
        }
        // Without a key one map does for all of them.
        let shared = compile(&casters(3, 256, |_| None));
        assert_eq!(map_versions(&shared, 3), [(0, 0); 3]);
        assert_eq!(shared.targets.len(), 2);
    }

    /// Past eight versions the last is filled again, so the first seven stay
    /// good; the ninth caster's reader sees its own map.
    #[test]
    fn there_are_eight_versions_or_64_mebibytes_of_them() {
        let versions = |count: usize, side: u32| map_versions(&compile(&casters(count, side, |caster| Some(caster as u64))), count);
        let eight: Vec<_> = (0..10).map(|caster: u16| (caster.min(7), caster.min(7))).collect();
        assert_eq!(versions(10, 256), eight);
        // 16 MiB each.
        let four: Vec<_> = (0..6).map(|caster: u16| (caster.min(3), caster.min(3))).collect();
        assert_eq!(versions(6, 2048), four);
    }

    /// A caster that is drawn every frame does not take the map of one that
    /// stands still.
    #[test]
    fn a_map_that_is_not_kept_never_replaces_a_kept_one() {
        let compiled = compile(&casters(4, 256, |caster| (caster % 2 == 0).then_some(caster as u64)));
        assert_eq!(map_versions(&compiled, 4), [(0, 0), (1, 1), (2, 2), (1, 1)]);
    }

    /// Blending twice in one pass is not the same as storing the tile in
    /// between, so color stages stay apart even when nothing else differs.
    #[test]
    fn two_color_stages_are_never_joined() {
        let frame = frame(Vec::new(), vec![cleared(full_screen(&[TargetRef::Ldr], &[])), full_screen(&[TargetRef::Ldr], &[]), draw(&[TargetRef::Ldr], None), draw(&[TargetRef::Ldr], None)]);
        assert_eq!(passes(&compile(&frame)).iter().map(|pass| pass.stages.clone()).collect::<Vec<_>>(), [0..1, 1..2, 2..3, 3..4]);
    }

    #[test]
    fn stencil_marks_share_a_pass_and_nothing_else_does() {
        let bits = wgpu::StencilFaceState { pass_op: wgpu::StencilOperation::Replace, ..wgpu::StencilFaceState::IGNORE };
        let stencil = StencilKey::new(&wgpu::StencilState { front: bits, back: bits, read_mask: 0xFF, write_mask: 0x40 });
        let mark = || {
            let mut stage = into(full_screen(&[], &[]), &[], Some(TargetRef::Depth));
            stage.state = Some(PassState { stencil, ..PassState::default() });
            stage
        };
        let end = || draw(&[TargetRef::Ldr], Some(TargetRef::Depth));
        let shapes = |stages: Vec<StageDesc>| passes(&compile(&frame(Vec::new(), stages))).iter().map(|pass| pass.stages.clone()).collect::<Vec<_>>();
        assert_eq!(shapes(vec![cleared(mark()), mark(), mark(), end()]), [0..3, 3..4]);
        // The second clears what the first marked, and only that.
        let mut again = mark();
        again.clear = Some(ClearValues { stencil: Some(0), ..ClearValues::default() });
        assert_eq!(shapes(vec![mark(), again, end()]), [0..1, 1..2, 2..3]);
        let mut writes_depth = mark();
        writes_depth.state = Some(PassState { depth_write: true, stencil, ..PassState::default() });
        assert_eq!(shapes(vec![mark(), writes_depth, end()]), [0..1, 1..2, 2..3]);
        let mut cut = mark();
        cut.scissor = Some([0, 0, 8, 8]);
        assert_eq!(shapes(vec![mark(), cut, end()]), [0..1, 1..2, 2..3]);
        // The joined pass keeps depth for what follows.
        let compiled = compile(&frame(Vec::new(), vec![cleared(mark()), mark(), end()]));
        assert_eq!(passes(&compiled)[0].depth.as_ref().map(|depth| depth.stencil.store), Some(StoreOp::Store));
    }

    /// Camouflage samples the picture under it: the stage's own copy is what
    /// it reads, and its attachments are ordinary textures.
    #[test]
    fn a_copy_between_draws_needs_its_target_only_when_it_is_sampled() {
        let mut camo = draw(&[TargetRef::Ldr], Some(TargetRef::Depth));
        camo.reads = vec![(BEHIND, Read::Material)];
        if let StageKind::Draw(draw) = &mut camo.kind {
            draw.copy_before = vec![CopyBefore { from: TargetRef::Ldr, to: BEHIND, when: CopyWhen::EachGroup }];
        }
        let frame = frame(vec![TargetDesc::full(TargetId::Behind, LDR_FORMAT)], vec![cleared(camo)]);
        let compiled = compile_as(&frame, &reads(0, &[BEHIND]), &caps());
        assert_eq!(compiled.nodes.len(), 1, "no clear of the copy before the stage fills it");
        assert!(row(&compiled, BEHIND).is_some());
        assert_eq!(row(&compiled, TargetRef::Depth).map(|target| target.usage), Some(SHARED_USAGE));
        assert!(row(&compile(&frame), BEHIND).is_none());
    }

    #[test]
    fn a_hook_runs_for_itself_or_for_a_reader() {
        let hook = |color: &[TargetRef], id| into(StageDesc::hook(id, Arc::new(Nothing)), color, None);
        let compiled = compile(&frame(vec![whole(TargetId::Behind)], vec![
            cleared(draw(&[TargetRef::Ldr], None)),
            hook(&[], StageId::OcclusionTests),
            hook(&[BEHIND], StageId::FlareCount),
            hook(&[], StageId::OcclusionPoll),
        ]));
        assert_eq!(compiled.nodes[1..], [Node::Hook { stage: 1 }, Node::Submit, Node::Hook { stage: 3 }]);
        assert!(row(&compiled, BEHIND).is_none());
    }

    #[test]
    fn a_hook_that_is_waited_for_runs_without_a_reader() {
        #[derive(Debug)]
        struct Awaited;
        impl FrameHook for Awaited {
            fn runs_unread(&self) -> bool {
                true
            }
            fn record(&self, _: &mut HookContext<'_>) -> Result<(), String> {
                Ok(())
            }
        }
        let compiled = compile(&frame(vec![whole(TargetId::Behind)], vec![
            cleared(draw(&[TargetRef::Ldr], None)),
            into(StageDesc::hook(StageId::FlareCount, Arc::new(Awaited)), &[BEHIND], None),
        ]));
        // Its target is cleared for it, as for one with a reader.
        assert!(matches!(compiled.nodes[1..], [Node::Pass(_), Node::Hook { stage: 1 }]), "{:?}", compiled.nodes);
        assert!(row(&compiled, BEHIND).is_some(), "it has its target");
    }

    #[test]
    fn an_encoder_may_end_between_passes_only() {
        let stages: Vec<_> = (0..20).map(|_| draw(&[TargetRef::Ldr], None)).collect();
        let compiled = compile(&frame(Vec::new(), stages));
        let cuts: Vec<_> = compiled.nodes.iter().enumerate().filter(|(_, node)| **node == Node::Cut).map(|(at, _)| at).collect();
        assert_eq!(cuts, [8, 17]);
        assert_eq!(passes(&compiled).len(), 20);
    }

    /// The last picture may be read before it is written, and is written for
    /// the next frame also when nothing in view reads it now.
    #[test]
    fn the_previous_picture_crosses_frames() {
        let previous = TargetRef::Frame(TargetId::PreviousPicture);
        let mut walls = cleared(draw(&[TargetRef::Ldr], None));
        walls.reads = vec![(previous, Read::Material)];
        let copy = StageDesc::copy(StageId::FrameCopy, TargetRef::Ldr, previous);
        let mut frame = frame(vec![TargetDesc::full(TargetId::PreviousPicture, LDR_FORMAT)], vec![walls, copy]);
        for planned in [reads(0, &[previous]), PlannedReads::default()] {
            let compiled = compile_as(&frame, &planned, &caps());
            assert_eq!(compiled.nodes.len(), 2);
            assert_eq!(compiled.nodes[1], Node::Copy { stage: 1 });
        }
        frame.stages[0].reads.clear();
        assert_eq!(compile(&frame).nodes.len(), 1, "no copy without a reader");
    }

    #[test]
    fn the_faults_of_a_recipe_are_reported() {
        let depth = Some(TargetRef::Depth);
        let none = PlannedReads::default();
        let picture = || cleared(draw(&[TargetRef::Ldr], depth));
        let end = |input: TargetRef| full_screen(&[TargetRef::Ldr], &[input]);

        assert_eq!(faults(&frame(Vec::new(), vec![picture(), end(BEHIND)]), &none), [(Some(BEHIND), "a target nobody declared")]);
        assert_eq!(faults(&frame(vec![whole(TargetId::Behind)], vec![picture(), end(BEHIND)]), &none), [(Some(BEHIND), "a read of a target nothing wrote")]);
        assert_eq!(faults(&frame(Vec::new(), vec![picture(), end(TargetRef::Ldr)]), &none), [(Some(TargetRef::Ldr), "a stage samples what it attaches")]);
        assert_eq!(faults(&frame(vec![whole(TargetId::Behind), whole(TargetId::Behind)], vec![picture()]), &none), [(Some(BEHIND), "two targets have one id")]);
        let mut tested = picture();
        tested.depth_read_only = true;
        assert_eq!(faults(&frame(Vec::new(), vec![picture(), tested]), &none), [(Some(TargetRef::Depth), "a clear of a read-only depth")]);
        let copied = StageDesc::copy(StageId::FrameCopy, TargetRef::Ldr, BEHIND);
        assert_eq!(
            faults(&frame(vec![whole(TargetId::Behind)], vec![picture(), copied]), &none),
            [(Some(BEHIND), "a copy between targets that differ in size or format, or are one")],
        );
        // Before a draw the picture may be copied into another size, not into
        // another format.
        let before = |to: TargetDesc| {
            let mut water = draw(&[TargetRef::Ldr], depth);
            let StageKind::Draw(stage) = &mut water.kind else { panic!("a draw") };
            stage.copy_before.push(CopyBefore { from: TargetRef::Ldr, to: TargetRef::Frame(to.id), when: CopyWhen::Once });
            frame(vec![to], vec![picture(), water])
        };
        let wanted = PlannedReads { copy_masks: vec![0, 1], ..PlannedReads::default() };
        let scaled = compile_as(&before(TargetDesc::sized(TargetId::Behind, LDR_FORMAT, [1024, 512])), &wanted, &caps());
        assert_eq!(row(&scaled, BEHIND).map(|target| target.size), Some([1024, 512]));
        assert_eq!(
            faults(&before(TargetDesc::sized(TargetId::Behind, wgpu::TextureFormat::Rgba16Float, [1024, 512])), &wanted),
            [(Some(BEHIND), "a copy between targets that differ in format, or are one")],
        );
        let undeclared = frame(vec![whole(TargetId::Behind)], vec![picture(), cleared(draw(&[BEHIND], None)), draw(&[TargetRef::Ldr], depth)]);
        assert_eq!(faults(&undeclared, &reads(2, &[BEHIND])), [(Some(BEHIND), "a material samples a target the stage does not declare")]);
        assert_eq!(faults(&frame(Vec::new(), Vec::new()), &none), [(Some(TargetRef::Ldr), "the frame leaves a target no stage writes")]);
        assert_eq!(faults(&frame(vec![map(64)], vec![picture(), draw(&[TargetRef::Ldr, MAP], None)]), &none), [(Some(MAP), "attachments of different sizes")]);
    }

    /// A stage may sample the depth it only tests against.
    #[test]
    fn a_read_only_depth_can_be_sampled() {
        let mut soft = draw(&[TargetRef::Ldr], Some(TargetRef::Depth));
        soft.depth_read_only = true;
        soft.reads = vec![(TargetRef::Depth, Read::Material)];
        let compiled = compile(&frame(Vec::new(), vec![cleared(draw(&[TargetRef::Ldr], Some(TargetRef::Depth))), soft]));
        let depth = passes(&compiled)[1].depth.clone().expect("depth");
        assert!(depth.read_only);
        assert_eq!(passes(&compiled)[0].depth.as_ref().map(|depth| depth.depth.store), Some(StoreOp::Store));
        assert_eq!(compiled.targets[usize::from(depth.target)].usage, SHARED_USAGE);
    }

    #[test]
    fn formats_follow_the_scene_and_the_device() {
        let shafts = TargetDesc::divided(TargetId::LightShafts, TextureFormat::Rgba16Unorm, 2);
        let frame = frame(vec![whole(TargetId::Behind), whole(TargetId::BloomFull), shafts], vec![
            StageDesc::copy(StageId::FrameCopy, TargetRef::Hdr, BEHIND),
            draw(&[BEHIND], None),
            draw(&[TargetRef::Frame(TargetId::BloomFull)], None),
            draw(&[TargetRef::Frame(TargetId::LightShafts)], None),
            draw(&[TargetRef::Hdr], Some(TargetRef::Depth)),
        ]);
        let packed = GraphCaps { hdr: TextureFormat::Rg11b10Ufloat, ..caps() };
        let color = |caps: &GraphCaps| stage_formats(&frame, caps)[1..].iter().map(|(color, _)| color[0]).collect::<Vec<_>>();
        let (wide, small) = (Some(TextureFormat::Rgba16Float), Some(TextureFormat::Rg11b10Ufloat));
        assert_eq!(color(&packed), [small, wide, Some(TextureFormat::Rgba16Unorm), small], "only the scene's copy follows it");
        assert_eq!(color(&GraphCaps { unorm16: false, ..caps() }), [wide, wide, Some(TextureFormat::Rgba8Unorm), wide]);
        let sets = target_sets(&frame, &packed);
        assert_eq!(sets.len(), 5);
        assert_eq!(sets[1], target_sets(&frame, &packed)[1]);
        assert_ne!(sets[1], sets[2]);
        assert_ne!(sets[1], sets[4], "a depth target makes another set");
    }
}
