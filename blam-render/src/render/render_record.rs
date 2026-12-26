//! Records a prepared frame: passes with their load and store actions, copies
//! between draws, hooks, the encoders they go into, and the timer that
//! measures the passes.
//!
//! Nothing is looked up here: what a draw binds was found by
//! [`render_prepare`](crate::render::render_prepare), what a pass attaches
//! by [`render_frame_graph`](crate::render::render_frame_graph).

use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::ops::Range;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use blam_sim::render::render_view::View;

use crate::main::load_pool::{LoadPool, panic_detail};
use crate::rasterizer::rasterizer_errors::{CreateError, create, with_error_scope};
use crate::rasterizer::{Gpu, GpuTexture};
use crate::render::render::FrameStats;
use crate::render::render_frame_graph::{CompiledFrame, Node, PassPlan, PhysicalTarget, texture_bytes};
use crate::render::render_frame_ids::StageId;
use crate::render::render_plan::{FramePlan, PlannedDraw};
use crate::render::render_prepare::{PrepareCx, PreparedDraw, PreparedDraws};
use crate::render::render_screen_stages::{PreparedScreen, ScreenStages};
use crate::render::render_stages::{FrameDesc, HookContext, StageDesc, StageKind, TargetRef};
use crate::render::render_visibility_reach::ReachInstanceOrder;
use crate::render::render_visibility_reach::occlusion::History;
use crate::render::views::render_view_frame::ViewFrame;

/// What hooks keep in a view from frame to frame.
pub(crate) type HookStore = HashMap<TypeId, Box<dyn Any + Send>>;

// ---------------------------------------------------------------- encoders

/// The encoders of a frame, in submit order. The last one is written until a
/// border closes it.
pub(crate) struct Encoders<'a> {
    gpu: &'a Gpu,
    pool: &'a LoadPool,
    list: &'a mut Vec<wgpu::CommandEncoder>,
    /// The next command starts an encoder of its own.
    closed: bool,
    single: bool,
    /// Draws of the frame before the encoder in use.
    before: u32,
}

/// Draws that make an encoder worth finishing on a thread of its own.
const WORTH_A_THREAD: u32 = 300;

impl<'a> Encoders<'a> {
    /// `list` may hold what goes before this frame; the frame then goes on in
    /// its last encoder.
    pub fn new(gpu: &'a Gpu, pool: &'a LoadPool, list: &'a mut Vec<wgpu::CommandEncoder>) -> Self {
        let closed = list.is_empty();
        Self { gpu, pool, list, closed, single: wants_one_encoder(gpu), before: 0 }
    }

    /// The encoder that takes the next command.
    pub fn open(&mut self) -> &mut wgpu::CommandEncoder {
        if self.closed || self.list.is_empty() {
            self.list.push(self.gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("view frame") }));
            self.closed = false;
        }
        let last = self.list.len() - 1;
        &mut self.list[last]
    }

    /// A border between two passes, after `draws` draws of the frame: what
    /// follows can be finished on another thread.
    pub fn cut(&mut self, draws: u32) {
        if !self.single && draws - self.before >= WORTH_A_THREAD {
            self.closed = true;
            self.before = draws;
        }
    }

    /// Hand everything recorded so far to the GPU.
    pub fn submit(&mut self, stats: &mut FrameStats) {
        let recorded = std::mem::take(self.list);
        self.closed = true;
        self.before = stats.draws;
        if recorded.is_empty() {
            return;
        }
        let (buffers, errors) = finish(self.gpu, self.pool, recorded);
        self.gpu.queue.submit(buffers);
        for why in errors {
            stats.error(why);
        }
    }
}

/// AMD's Vulkan driver on Windows takes longer to submit several command
/// buffers than several threads save by finishing them.
fn wants_one_encoder(gpu: &Gpu) -> bool {
    const AMD: u32 = 0x1002;
    cfg!(windows) && gpu.info.backend == wgpu::Backend::Vulkan && gpu.info.vendor == AMD
}

/// Close `encoders` on the pool's threads: here wgpu checks what was recorded
/// and writes it in the driver's form, which is most of what recording costs.
/// The buffers come back in the order given; one that wgpu refuses is left out
/// and its reason returned.
///
/// Error scopes belong to a thread, so each encoder is closed in a scope of
/// its own: an error on a worker would reach the uncaptured handler.
pub(crate) fn finish(gpu: &Gpu, pool: &LoadPool, encoders: Vec<wgpu::CommandEncoder>) -> (Vec<wgpu::CommandBuffer>, Vec<String>) {
    let open: Vec<Mutex<Option<wgpu::CommandEncoder>>> = encoders.into_iter().map(|encoder| Mutex::new(Some(encoder))).collect();
    let closed = pool.map(&open, |encoder| {
        let encoder = encoder.lock().unwrap_or_else(PoisonError::into_inner).take()?;
        let result = with_error_scope(gpu, || {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| encoder.finish()))
        });
        Some(result.map_err(|error| error.to_string())
            .and_then(|result| result.map_err(|panic| panic_detail(&*panic).to_string())))
    });
    let mut buffers = Vec::with_capacity(closed.len());
    let mut errors = Vec::new();
    for buffer in closed.into_iter().flatten() {
        match buffer {
            Ok(buffer) => buffers.push(buffer),
            Err(why) => errors.push(why),
        }
    }
    (buffers, errors)
}

// ---------------------------------------------------------------- recording

/// A stage's scissor clamped to its targets of `size`, met with its viewport
/// (which scissors to itself); `None` is the whole target. An empty rectangle
/// (width or height 0) draws nothing.
pub(crate) fn stage_scissor(scissor: Option<[u32; 4]>, viewport: Option<[u32; 4]>, size: [u32; 2]) -> Option<[u32; 4]> {
    let Some(scissor) = scissor else { return viewport };
    let clamped = meet(scissor, [0, 0, size[0], size[1]]);
    Some(viewport.map_or(clamped, |viewport| meet(clamped, viewport)))
}

/// What two rectangles `[x, y, width, height]` share; without a common pixel
/// its width or height is 0 and its corner still lies in `b`'s span.
fn meet(a: [u32; 4], b: [u32; 4]) -> [u32; 4] {
    let ends = |[x, y, w, h]: [u32; 4]| [x, y, x.saturating_add(w), y.saturating_add(h)];
    let ([ax0, ay0, ax1, ay1], [bx0, by0, bx1, by1]) = (ends(a), ends(b));
    let (x0, y0) = (ax0.max(bx0).min(bx1), ay0.max(by0).min(by1));
    let (x1, y1) = (ax1.min(bx1), ay1.min(by1));
    [x0, y0, x1.saturating_sub(x0), y1.saturating_sub(y0)]
}

fn color_of([r, g, b, a]: [f64; 4]) -> wgpu::Color {
    wgpu::Color { r, g, b, a }
}

/// What the open pass has set, so that nothing is set twice. A new pass starts
/// from wgpu's defaults.
struct Bound<'p> {
    viewport: [f32; 4],
    scissor: [u32; 4],
    stencil: u32,
    // wgpu requires an explicit command even for an all-zero constant.
    blend: Option<[f64; 4]>,
    pipeline: Option<&'p wgpu::RenderPipeline>,
    groups: [Option<&'p wgpu::BindGroup>; 4],
    /// Of group 3.
    offsets: &'p [u32],
    vertices: &'p [(wgpu::Buffer, Range<u64>)],
    indices: Option<&'p (wgpu::Buffer, wgpu::IndexFormat, Range<u64>)>,
}

impl<'p> Bound<'p> {
    fn new([width, height]: [u32; 2]) -> Self {
        let whole = [0, 0, width, height];
        Self {
            viewport: whole.map(|side| side as f32),
            scissor: whole,
            stencil: 0,
            blend: None,
            pipeline: None,
            groups: [None; 4],
            offsets: &[],
            vertices: &[],
            indices: None,
        }
    }

    /// Something else has bound its own pipeline and groups.
    fn forget_draw(&mut self) {
        self.pipeline = None;
        self.groups = [None; 4];
        self.offsets = &[];
    }

    fn view(&mut self, pass: &mut wgpu::RenderPass<'_>, viewport: [f32; 4]) {
        if self.viewport != viewport {
            let [x, y, w, h] = viewport;
            pass.set_viewport(x, y, w, h, 0.0, 1.0);
            self.viewport = viewport;
        }
    }

    fn state(&mut self, pass: &mut wgpu::RenderPass<'_>, scissor: [u32; 4], stencil: u32, blend: [f64; 4]) {
        if self.scissor != scissor {
            let [x, y, w, h] = scissor;
            pass.set_scissor_rect(x, y, w, h);
            self.scissor = scissor;
        }
        if self.stencil != stencil {
            pass.set_stencil_reference(stencil);
            self.stencil = stencil;
        }
        if self.blend != Some(blend) {
            pass.set_blend_constant(color_of(blend));
            self.blend = Some(blend);
        }
    }

    fn draw(&mut self, pass: &mut wgpu::RenderPass<'_>, draw: &'p PreparedDraw, vertices: &'p [(wgpu::Buffer, Range<u64>)], stats: &mut FrameStats) {
        if self.pipeline != Some(&*draw.pipeline) {
            pass.set_pipeline(&draw.pipeline);
            self.pipeline = Some(&*draw.pipeline);
            stats.pipeline_switches += 1;
        }
        // Groups stay bound across pipelines. One that fits only the other
        // pipeline's layout is not the group this draw brings.
        let offsets = &draw.offsets[..usize::from(draw.offset_count).min(draw.offsets.len())];
        for (slot, group) in draw.groups.iter().enumerate() {
            let Some(group) = group else { continue };
            let offsets = if slot == BLOCKS { offsets } else { &[] };
            if self.groups[slot] != Some(group) || (slot == BLOCKS && self.offsets != offsets) {
                pass.set_bind_group(slot as u32, group, offsets);
                self.groups[slot] = Some(group);
                if slot == BLOCKS {
                    self.offsets = offsets;
                }
            }
        }
        for (slot, bound) in vertices.iter().enumerate() {
            if self.vertices.get(slot) != Some(bound) {
                let (buffer, range) = bound;
                pass.set_vertex_buffer(slot as u32, buffer.slice(range.clone()));
            }
        }
        // A draw with fewer streams leaves the later slots bound to what an
        // earlier one set, which `vertices` then no longer names: they are set
        // again when needed.
        self.vertices = vertices;
        if let Some(counts) = &draw.indirect {
            pass.draw_indirect(counts, 0);
            stats.draws += 1;
            stats.instances += 1;
            return;
        }
        if self.indices != Some(&draw.indices) {
            let (buffer, format, range) = &draw.indices;
            pass.set_index_buffer(buffer.slice(range.clone()), *format);
            self.indices = Some(&draw.indices);
        }
        pass.draw_indexed(draw.index_range.clone(), 0, draw.instance_range.clone());
        stats.draws += 1;
        stats.instances += draw.instance_range.len() as u64;
        stats.triangles += (draw.index_range.len() / 3 * draw.instance_range.len()) as u64;
    }
}

/// The bind group of the uniform blocks, the only one with dynamic offsets.
const BLOCKS: usize = 3;

/// A draw of a stage.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Place {
    stage: usize,
    draw: usize,
}

/// Everything a frame is recorded from.
pub(crate) struct Recording<'a> {
    pub gpu: &'a Gpu,
    pub frame: &'a ViewFrame,
    pub recipe: &'a FrameDesc,
    pub plan: &'a FramePlan,
    pub compiled: &'a CompiledFrame,
    /// By index of `CompiledFrame::targets`.
    pub targets: &'a [GpuTexture],
    /// By node: its targets still hold what it would draw.
    pub held: &'a [bool],
    pub draws: &'a PreparedDraws,
    pub screens: &'a ScreenStages,
    /// By stage; `None` for stages of another kind and those left out.
    pub prepared_screens: &'a [Option<PreparedScreen>],
}

/// What recording changes.
pub(crate) struct Recorder<'a> {
    pub encoders: Encoders<'a>,
    pub hooks: &'a mut HookStore,
    pub timer: Option<&'a mut StageTimer>,
    pub tests: Option<InstanceTests<'a>>,
    pub stats: &'a mut FrameStats,
}

impl Recording<'_> {
    /// Record every node in order.
    pub fn record(&self, to: &mut Recorder<'_>) {
        for (at, node) in self.compiled.nodes.iter().enumerate() {
            if self.held.get(at) == Some(&true) {
                continue;
            }
            match node {
                Node::Pass(plan) => self.pass(plan, to),
                Node::Copy { stage } => {
                    if let Some(Some(copy)) = self.prepared_screens.get(usize::from(*stage)) {
                        self.screens.copy(to.encoders.open(), copy);
                    }
                }
                Node::Hook { stage } => self.hook(*stage, to),
                Node::Cut => to.encoders.cut(to.stats.draws),
                Node::Submit => to.encoders.submit(to.stats),
            }
        }
    }

    fn desc(&self) -> &FrameDesc {
        self.recipe
    }

    /// The texture a target's id means in stage `stage`.
    fn target_at(&self, stage: usize, id: TargetRef) -> Option<&GpuTexture> {
        self.targets.get(self.compiled.target_at(stage as u16, id)?)
    }

    /// The draws of a stage that has pixels to draw into.
    fn draws_of(&self, stage: usize, size: [u32; 2]) -> &[PreparedDraw] {
        let Some(draws) = self.draws.stages.get(stage) else { return &[] };
        let [_, _, width, height] = stage_rect(&self.desc().stages[stage], size);
        if width == 0 || height == 0 { &[] } else { draws }
    }

    /// The first draw from `from` on that wants a copy before it; `made`: the
    /// one at `from` itself was just made.
    fn next_copy(&self, stages: Range<usize>, size: [u32; 2], from: Place, made: bool) -> Option<Place> {
        (from.stage..stages.end).find_map(|stage| {
            let first = if stage == from.stage { from.draw + usize::from(made) } else { 0 };
            let draws = self.draws_of(stage, size);
            (first..draws.len()).find(|&draw| draws[draw].copy_before != 0).map(|draw| Place { stage, draw })
        })
    }

    /// A pass, in as many pieces as copies between its draws cut it into. The
    /// first piece has the plan's load actions, the last one its store actions.
    fn pass(&self, plan: &PassPlan, to: &mut Recorder<'_>) {
        // The graph refuses a frame whose stage attaches targets of different
        // sizes.
        let Some(size) = pass_size(plan, self.targets) else { return };
        let stages = stage_range(plan);
        // A copy before the first draw needs no pass before it, unless that is
        // what clears the target the copy is made from.
        let clears = plan.color.iter().any(|color| color.load != wgpu::LoadOp::Load)
            || plan.depth.as_ref().is_some_and(|depth| depth.depth.load != wgpu::LoadOp::Load || depth.stencil.load != wgpu::LoadOp::Load);
        let mut from = Place { stage: stages.start, draw: 0 };
        let mut made = false;
        let mut opened = false;
        loop {
            let stop = self.next_copy(stages.clone(), size, from, made);
            if opened || clears || stop != Some(from) {
                self.piece(plan, size, from, stop, !opened, to);
                opened = true;
            }
            let Some(stop) = stop else { return };
            self.copies_before(stop, to);
            from = stop;
            made = true;
        }
    }

    /// The copies draw `place` wants (`DrawStage::copy_before`).
    fn copies_before(&self, place: Place, to: &mut Recorder<'_>) {
        let stage = &self.desc().stages[place.stage];
        let StageKind::Draw(draw) = &stage.kind else { return };
        let wanted = self.draws.stages[place.stage][place.draw].copy_before;
        for (bit, copy) in draw.copy_before.iter().enumerate().take(8) {
            if wanted >> bit & 1 == 0 {
                continue;
            }
            match (self.target_at(place.stage, copy.from), self.target_at(place.stage, copy.to)) {
                (Some(source), Some(copied)) if source.format == copied.format && source.size == copied.size => {
                    self.screens.copy_color(to.encoders.open(), source, copied);
                }
                (Some(source), Some(copied)) if source.format == copied.format => {
                    let gpu = to.encoders.gpu;
                    self.screens.copy_color_scaled(gpu, to.encoders.open(), source, copied);
                }
                _ => to.stats.error(format!("stage {} copies between targets that differ or are missing", stage.id.name())),
            }
        }
    }

    /// One render pass: `plan`'s stages from draw `from` up to `stop`, or to
    /// the end.
    fn piece(&self, plan: &PassPlan, size: [u32; 2], from: Place, stop: Option<Place>, first: bool, to: &mut Recorder<'_>) {
        fn ops<V>(planned: wgpu::Operations<V>, first: bool, last: bool) -> wgpu::Operations<V> {
            wgpu::Operations {
                load: if first { planned.load } else { wgpu::LoadOp::Load },
                store: if last { planned.store } else { wgpu::StoreOp::Store },
            }
        }
        let last = stop.is_none();
        let mip_views: Vec<Option<wgpu::TextureView>> = plan.color.iter().map(|color| {
            let target = &self.targets[usize::from(color.target)];
            (target.mips > 1).then(|| target.texture.create_view(&wgpu::TextureViewDescriptor {
                base_mip_level: u32::from(plan.color_mip),
                mip_level_count: Some(1),
                ..Default::default()
            }))
        }).collect();
        let color: Vec<Option<wgpu::RenderPassColorAttachment<'_>>> = plan
            .color
            .iter()
            .zip(&mip_views)
            .map(|(color, mip)| {
                Some(wgpu::RenderPassColorAttachment {
                    view: mip.as_ref().unwrap_or(&self.targets[usize::from(color.target)].view),
                    depth_slice: None,
                    resolve_target: None,
                    ops: ops(wgpu::Operations { load: color.load, store: color.store }, first, last),
                })
            })
            .collect();
        // Read-only: no depth and no stencil operations, so the stage can
        // sample the target while it tests against it.
        let depth = plan.depth.as_ref().map(|depth| {
            let target = &self.targets[usize::from(depth.target)];
            wgpu::RenderPassDepthStencilAttachment {
                view: &target.view,
                depth_ops: (!depth.read_only && target.format.has_depth_aspect()).then(|| ops(depth.depth, first, last)),
                stencil_ops: (!depth.read_only && target.format.has_stencil_aspect()).then(|| ops(depth.stencil, first, last)),
            }
        });
        let stages = stage_range(plan);
        // A clear that no stage of its own asks for has none.
        let named = if stages.is_empty() { StageId::Clear } else { self.desc().stages[from.stage].id };
        let timed = to.timer.as_deref_mut().and_then(|timer| timer.next(from.stage, named));
        let mut pass = to.encoders.open().begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(named.name()),
            color_attachments: &color,
            depth_stencil_attachment: depth,
            timestamp_writes: timed.as_ref().map(|(queries, at)| wgpu::RenderPassTimestampWrites {
                query_set: queries,
                beginning_of_pass_write_index: Some(*at),
                end_of_pass_write_index: Some(at + 1),
            }),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        to.stats.passes += 1;
        let mut bound = Bound::new(size);
        let end = stop.map_or(stages.end, |stop| stop.stage + 1);
        for stage in from.stage..end {
            let begin = if stage == from.stage { from.draw } else { 0 };
            let stop = stop.filter(|stop| stop.stage == stage).map(|stop| stop.draw);
            self.stage(&mut pass, &mut bound, stage, size, begin..stop.unwrap_or(usize::MAX), to.tests.as_ref(), to.stats);
        }
    }

    /// The draws `range` of a stage, or its full-screen triangle. The whole
    /// dynamic state is the stage's own, whatever the stage before it in the
    /// pass had set.
    #[expect(clippy::too_many_arguments, reason = "the open pass and what is recorded beside it")]
    fn stage<'p>(
        &'p self,
        pass: &mut wgpu::RenderPass<'_>,
        bound: &mut Bound<'p>,
        stage: usize,
        size: [u32; 2],
        range: Range<usize>,
        tests: Option<&InstanceTests<'_>>,
        stats: &mut FrameStats,
    ) {
        let desc = &self.desc().stages[stage];
        let rect = stage_rect(desc, size);
        if rect[2] == 0 || rect[3] == 0 {
            return;
        }
        let blend = desc.blend_constant.unwrap_or([0.0; 4]);
        let viewport = || viewport_of(desc).unwrap_or([0, 0, size[0], size[1]]).map(|side| side as f32);
        bound.view(pass, desc.corners.unwrap_or_else(viewport));
        #[cfg(debug_assertions)]
        let full = rect == [0, 0, size[0], size[1]];
        if let Some(Some(screen)) = self.prepared_screens.get(stage) {
            #[cfg(debug_assertions)]
            if full && let Some(reads) = &screen.texel_reads {
                reads.check(desc.id.name(), size);
            }
            bound.state(pass, rect, desc.stencil_reference, blend);
            self.screens.draw(pass, screen);
            bound.forget_draw();
            stats.pipeline_switches += 1;
            return;
        }
        let draws = self.draws_of(stage, size);
        let late = tests.and_then(|tests| tests.late_choice(self.plan, stage, desc, &self.frame.view, draws.len()));
        for (index, draw) in draws.iter().enumerate().take(range.end).skip(range.start) {
            if late.as_ref().is_some_and(|late| !late(index)) {
                continue;
            }
            let Some(scissor) = draw_scissor(rect, draw) else { continue };
            #[cfg(debug_assertions)]
            if full && scissor == rect && self.plan.stages[stage].draws.len() == 1
                && let Some(reads) = &draw.texel_reads
            {
                reads.check(desc.id.name(), size);
            }
            bound.state(pass, scissor, draw.stencil.unwrap_or(desc.stencil_reference), draw.blend.unwrap_or(blend));
            bound.draw(pass, draw, &self.draws.vertices[draw.vertices.clone()], stats);
        }
    }

    /// Commands of a hook, or Reach's instance tests, which are the view's own.
    fn hook(&self, stage: u16, to: &mut Recorder<'_>) {
        let stage = usize::from(stage);
        let desc = &self.desc().stages[stage];
        if desc.id == StageId::OcclusionTests {
            if let (Some(tests), Some(depth)) = (&mut to.tests, self.target_at(stage, TargetRef::Depth)) {
                tests.history.record(self.gpu, to.encoders.open(), &depth.texture);
            }
            return;
        }
        if desc.id == StageId::OcclusionPoll {
            if let Some(tests) = &mut to.tests {
                tests.poll(self.gpu, &self.frame.view);
            }
            return;
        }
        let StageKind::Hook(hook) = &desc.kind else { return };
        let mut targets: Vec<(TargetRef, GpuTexture)> = Vec::new();
        for id in declared_targets(desc) {
            if targets.iter().all(|(known, _)| *known != id)
                && let Some(texture) = self.target_at(stage, id)
            {
                targets.push((id, texture.clone()));
            }
        }
        if let Err(why) = hook.record(&mut HookContext::new(self.gpu, to.encoders.open(), self.frame, &targets, to.hooks)) {
            to.stats.error(format!("{}: {why}", desc.id.name()));
        }
    }
}

/// Which prepared CE meshes reach `draw_indexed`. There is no late CE
/// occlusion pass; the graph and the recorder's scissors give the exact list.
pub(crate) fn submitted_meshes(cx: &PrepareCx<'_>, draws: &PreparedDraws, count: usize) -> Vec<bool> {
    let mut submitted = vec![false; count];
    for node in &cx.compiled.nodes {
        let Node::Pass(pass) = node else { continue };
        let Some(size) = pass_size(pass, cx.targets) else { continue };
        for index in stage_range(pass) {
            let rect = stage_rect(&cx.recipe.stages[index], size);
            for draw in &draws.stages[index] {
                if draw_scissor(rect, draw).is_some() {
                    submitted[draw.ordinal] = true;
                }
            }
        }
    }
    submitted
}

fn pass_size(plan: &PassPlan, targets: &[GpuTexture]) -> Option<[u32; 2]> {
    let [width, height, _] = targets.get(plan.targets().next()?)?.size;
    Some([width, height].map(|side| (side >> plan.color_mip).max(1)))
}

fn draw_scissor(rect: [u32; 4], draw: &PreparedDraw) -> Option<[u32; 4]> {
    let scissor = draw.scissor.map_or(rect, |scissor| meet(scissor, rect));
    (scissor[2] != 0 && scissor[3] != 0 && !draw.index_range.is_empty() && !draw.instance_range.is_empty()).then_some(scissor)
}

fn stage_range(plan: &PassPlan) -> Range<usize> {
    usize::from(plan.stages.start)..usize::from(plan.stages.end)
}

fn viewport_of(stage: &StageDesc) -> Option<[u32; 4]> {
    stage.view.as_ref().and_then(|own| own.viewport)
}

/// The pixels a stage draws into, in targets of `size`.
fn stage_rect(stage: &StageDesc, size: [u32; 2]) -> [u32; 4] {
    stage_scissor(stage.scissor, viewport_of(stage), size).unwrap_or([0, 0, size[0], size[1]])
}

fn declared_targets(stage: &StageDesc) -> impl Iterator<Item = TargetRef> + '_ {
    let set = &stage.targets;
    set.color.iter().chain(&set.depth).chain(&set.inputs).copied().chain(stage.reads.iter().map(|(target, _)| *target))
}

/// The attachments a pass writes, and whether their content outlives it.
fn written(plan: &PassPlan) -> impl Iterator<Item = (usize, bool)> + '_ {
    let color = plan.color.iter().map(|color| (usize::from(color.target), color.store == wgpu::StoreOp::Store));
    let depth = plan.depth.iter().filter(|depth| !depth.read_only);
    color.chain(depth.map(|depth| (usize::from(depth.target), depth.depth.store == wgpu::StoreOp::Store)))
}

// ---------------------------------------------------------------- Reach's instance tests

/// Reach's tests of its structure instances against the depth of the frame
/// (Reach sapien `0x140869A90`, `0x14086A4E0`, `0x140869FC0`).
pub(crate) struct InstanceTests<'a> {
    pub history: &'a mut History,
    pub order: &'a ReachInstanceOrder,
    /// Answers came after the frame was planned.
    pub polled: bool,
}

/// Whether a stage draws from the camera the tests were made for and leaves
/// out what they hide, and if so whether it is a depth prepass, which leaves
/// out more: what covers too little to be worth it.
pub(crate) fn tested_stage(stage: &StageDesc, view: &View) -> Option<bool> {
    if stage.view.as_ref().is_some_and(|own| own.view != *view) {
        return None;
    }
    let prepass = matches!(stage.id, StageId::DepthPrepass | StageId::DepthPrepassFaded);
    let drawn = matches!(
        stage.id,
        StageId::Albedo
            | StageId::AlbedoFaded
            | StageId::SinglePass
            | StageId::SinglePassFar
            | StageId::StaticLighting
            | StageId::StaticLightingFaded
            | StageId::Transparents
    );
    (prepass || drawn).then_some(prepass)
}

impl InstanceTests<'_> {
    /// Whether any instance of a draw is left.
    pub fn keeps(&self, plan: &FramePlan, draw: &PlannedDraw, prepass: bool) -> bool {
        let Range { start, end } = draw.instances;
        plan.instances[start as usize..end as usize].iter().any(|instance| self.history.keep(instance.slot, prepass))
    }

    /// Take the answers that are here by now, without waiting: a near one
    /// still counts for the lighting of this frame.
    fn poll(&mut self, gpu: &Gpu, view: &View) {
        if self.history.deferred() {
            self.history.finish_selection(gpu, self.order, view);
            self.polled = true;
        }
    }

    /// Which draws of a stage the answers of [`Self::poll`] leave, by index;
    /// `None`: all. Draws that were left out while preparing shift the
    /// indices, so such a stage is drawn whole.
    fn late_choice(&self, plan: &FramePlan, stage: usize, desc: &StageDesc, view: &View, prepared: usize) -> Option<impl Fn(usize) -> bool> {
        let prepass = tested_stage(desc, view).filter(|_| self.polled)?;
        let planned = &plan.stages.get(stage)?.draws;
        (planned.len() == prepared).then_some(move |index: usize| self.keeps(plan, &planned[index], prepass))
    }
}

// ---------------------------------------------------------------- targets with a key

/// What a target holds after a stage with a key: `StageDesc::keep`, and
/// `ViewFrame::only`, which decides what every stage draws.
#[derive(Clone, PartialEq)]
struct Content {
    stage: StageId,
    key: u64,
    only: Option<Arc<[u32]>>,
}

struct KeptTarget {
    id: TargetRef,
    version: u16,
    usage: wgpu::TextureUsages,
    texture: GpuTexture,
    holds: Option<Content>,
    app_frame: u64,
}

/// The textures that stages with a key draw into. They are the view's own and
/// not the pool's: another view could draw into those between two frames of
/// this one.
#[derive(Default)]
pub(crate) struct KeptTargets(Vec<KeptTarget>);

/// Which nodes draw nothing, and what the targets hold after the frame.
pub(crate) struct Held {
    pub nodes: Vec<bool>,
    after: Vec<Option<Content>>,
}

impl KeptTargets {
    /// App frames a texture outlives its last use, as in the target pool.
    const AGE: u64 = 60;

    /// The view's own texture for each target a stage with a key draws, by
    /// index of `CompiledFrame::targets`; `None` for all others.
    pub fn acquire(&mut self, gpu: &Gpu, compiled: &CompiledFrame, recipe: &FrameDesc, frame: &ViewFrame, app_frame: u64) -> Result<Vec<Option<GpuTexture>>, CreateError> {
        let mut own: Vec<Option<GpuTexture>> = compiled.targets.iter().map(|_| None).collect();
        for node in &compiled.nodes {
            let Node::Pass(plan) = node else { continue };
            if content_of(plan, recipe, frame).is_none() {
                continue;
            }
            for (index, _) in written(plan).filter(|(_, stored)| *stored) {
                if own[index].is_none() {
                    own[index] = Some(self.texture(gpu, &compiled.targets[index], app_frame)?);
                }
            }
        }
        Ok(own)
    }

    fn place(&self, target: &PhysicalTarget) -> Option<usize> {
        self.0.iter().position(|kept| {
            kept.id == target.id
                && kept.version == target.version
                && kept.texture.format == target.format
                && [kept.texture.size[0], kept.texture.size[1]] == target.size
                && kept.usage == target.usage
        })
    }

    fn texture(&mut self, gpu: &Gpu, target: &PhysicalTarget, app_frame: u64) -> Result<GpuTexture, CreateError> {
        if let Some(place) = self.place(target) {
            self.0[place].app_frame = app_frame;
            return Ok(self.0[place].texture.clone());
        }
        let texture = make_target(gpu, "kept target", target.format, target.size, target.usage)?;
        self.0.push(KeptTarget { id: target.id, version: target.version, usage: target.usage, texture: texture.clone(), holds: None, app_frame });
        Ok(texture)
    }

    /// Walks the frame in order: a pass whose targets hold its content already
    /// is held back, any other changes what its targets hold.
    pub fn held(&self, compiled: &CompiledFrame, recipe: &FrameDesc, frame: &ViewFrame) -> Held {
        let mut after: Vec<Option<Content>> =
            compiled.targets.iter().map(|target| self.place(target).and_then(|place| self.0[place].holds.clone())).collect();
        let mut nodes = vec![false; compiled.nodes.len()];
        let stages = &recipe.stages;
        for (node, held) in compiled.nodes.iter().zip(&mut nodes) {
            match node {
                Node::Pass(plan) => {
                    let content = content_of(plan, recipe, frame);
                    // What the pass throws away at its end nobody reads: it
                    // need not be there, and is not there after it.
                    let mut stored = written(plan).filter(|(_, stored)| *stored).peekable();
                    if content.is_some() && stored.peek().is_some() && stored.all(|(index, _)| after[index] == content) {
                        *held = true;
                        continue;
                    }
                    for (index, stored) in written(plan) {
                        after[index] = content.clone().filter(|_| stored);
                    }
                }
                Node::Copy { stage: at } | Node::Hook { stage: at } => {
                    let stage = &stages[usize::from(*at)];
                    let copied = match &stage.kind {
                        StageKind::Copy { to, .. } => Some(*to),
                        StageKind::Draw(_) | StageKind::FullScreen(_) | StageKind::Clear | StageKind::Hook(_) => None,
                    };
                    for id in stage.targets.color.iter().chain(&stage.targets.depth).copied().chain(copied) {
                        if let Some(index) = compiled.target_at(*at, id) {
                            after[index] = None;
                        }
                    }
                }
                Node::Cut | Node::Submit => {}
            }
        }
        Held { nodes, after }
    }

    /// The frame was recorded: its targets hold what `held` worked out.
    pub fn drawn(&mut self, compiled: &CompiledFrame, held: Held) {
        for (target, content) in compiled.targets.iter().zip(held.after) {
            if let Some(place) = self.place(target) {
                self.0[place].holds = content;
            }
        }
    }

    /// The textures stay, what they hold no longer counts: a mesh or a material
    /// may be another one now, which no key names.
    pub fn forget_content(&mut self) {
        for kept in &mut self.0 {
            kept.holds = None;
        }
    }

    pub fn trim(&mut self, app_frame: u64) {
        self.0.retain(|kept| app_frame.saturating_sub(kept.app_frame) <= Self::AGE);
    }

    pub fn bytes(&self) -> u64 {
        self.0.iter().map(|kept| texture_bytes(kept.texture.format, [kept.texture.size[0], kept.texture.size[1]])).sum()
    }
}

/// What a pass leaves in its targets, when its one stage beside clears has a
/// key and all it writes are the frame's own targets.
fn content_of(plan: &PassPlan, recipe: &FrameDesc, frame: &ViewFrame) -> Option<Content> {
    let stages = &recipe.stages[stage_range(plan)];
    let mut drawing = stages.iter().filter(|stage| !matches!(stage.kind, StageKind::Clear));
    let stage = drawing.next()?;
    let own = |target: &TargetRef| matches!(target, TargetRef::Frame(_));
    let alone = drawing.next().is_none() && stage.targets.color.iter().chain(&stage.targets.depth).all(own);
    let key = stage.keep.filter(|_| alone)?;
    Some(Content { stage: stage.id, key, only: frame.only.clone() })
}

/// A texture for a target of a frame.
pub(crate) fn make_target(
    gpu: &Gpu,
    label: &str,
    format: wgpu::TextureFormat,
    size: [u32; 2],
    usage: wgpu::TextureUsages,
) -> Result<GpuTexture, CreateError> {
    make_target_views(gpu, label, format, size, usage, 1, None).map(|views| views.primary)
}

/// Views with distinct logical formats of one allocated target.
#[derive(Clone)]
pub(crate) struct TargetViews {
    pub primary: GpuTexture,
    pub alternate: Option<GpuTexture>,
}

impl TargetViews {
    pub fn single(primary: GpuTexture) -> Self {
        Self { primary, alternate: None }
    }

    pub fn get(&self, format: wgpu::TextureFormat) -> Option<&GpuTexture> {
        if self.primary.format == format {
            Some(&self.primary)
        } else {
            self.alternate.as_ref().filter(|view| view.format == format)
        }
    }
}

pub(crate) fn make_target_views(
    gpu: &Gpu, label: &str, format: wgpu::TextureFormat, size: [u32; 2], usage: wgpu::TextureUsages, mip_levels: u32,
    alternate: Option<wgpu::TextureFormat>,
) -> Result<TargetViews, CreateError> {
    create(gpu, || {
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
            mip_level_count: mip_levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: alternate.as_slice(),
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let size = [size[0], size[1], 1];
        let alternate = alternate.map(|format| {
            let view = texture.create_view(&wgpu::TextureViewDescriptor { format: Some(format), ..Default::default() });
            GpuTexture { texture: texture.clone(), view, format, size, mips: mip_levels }
        });
        let primary = GpuTexture { texture, view, format, size, mips: mip_levels };
        TargetViews { primary, alternate }
    })
}

// ---------------------------------------------------------------- times

const WAITING: u8 = 0;
const DONE: u8 = 1;
const LOST: u8 = 2;

/// Says when the GPU is done with something. Dropped without having said so
/// (an encoder that was never submitted, a lost device), it says "lost".
struct Signal(Arc<AtomicU8>);

impl Signal {
    fn new() -> (Self, Arc<AtomicU8>) {
        let state = Arc::new(AtomicU8::new(WAITING));
        (Self(Arc::clone(&state)), state)
    }

    fn give(self, done: bool) {
        self.0.store(if done { DONE } else { LOST }, Ordering::Release);
    }
}

impl Drop for Signal {
    fn drop(&mut self) {
        let _ = self.0.compare_exchange(WAITING, LOST, Ordering::Release, Ordering::Relaxed);
    }
}

enum TimerStep {
    /// The next frame is measured.
    Idle,
    /// The measured passes are with the GPU.
    Passes(Arc<AtomicU8>),
    /// Their times are being mapped.
    Times(Arc<AtomicU8>),
}

/// GPU time of a view's passes: two timestamps a pass, one frame at a time.
///
/// The timestamps are resolved in a submission of their own, made once the
/// measured passes are done: on Metal a resolve that is submitted earlier
/// reads zeros for the last pass (wgpu issue 9414).
pub(crate) struct StageTimer {
    queries: wgpu::QuerySet,
    resolved: wgpu::Buffer,
    read: wgpu::Buffer,
    step: TimerStep,
    /// The stage of each pair of timestamps, in the order written.
    passes: Vec<(usize, StageId)>,
    recording: bool,
}

impl StageTimer {
    pub(crate) fn buffers(&self) -> [&wgpu::Buffer; 2] {
        [&self.resolved, &self.read]
    }

    /// Passes past this number are not measured.
    const PASSES: u32 = 1024;
    const PAIR: u64 = 2 * size_of::<u64>() as u64;

    /// `None` on a device without timestamps.
    pub fn new(gpu: &Gpu) -> Option<Self> {
        if !gpu.has(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }
        let made = create(gpu, || {
            let buffer = |label, usage| {
                gpu.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: u64::from(Self::PASSES) * Self::PAIR,
                    usage,
                    mapped_at_creation: false,
                })
            };
            Self {
                queries: gpu.device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("stage times"),
                    ty: wgpu::QueryType::Timestamp,
                    count: Self::PASSES * 2,
                }),
                resolved: buffer("stage times", wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC),
                read: buffer("stage times read back", wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST),
                step: TimerStep::Idle,
                passes: Vec::new(),
                recording: false,
            }
        });
        made.ok()
    }

    /// Go on with the frame that was measured last, without waiting. Its times
    /// in nanoseconds, stage by stage, once they are here.
    pub fn collect(&mut self, gpu: &Gpu) -> Option<Vec<(StageId, u32)>> {
        let state = match &self.step {
            TimerStep::Idle => return None,
            TimerStep::Passes(state) | TimerStep::Times(state) => {
                let _ = gpu.device.poll(wgpu::PollType::Poll);
                state.load(Ordering::Acquire)
            }
        };
        if state == WAITING {
            return None;
        }
        match std::mem::replace(&mut self.step, TimerStep::Idle) {
            TimerStep::Passes(_) if state == DONE => {
                self.resolve(gpu);
                None
            }
            TimerStep::Times(_) if state == DONE => self.times(gpu),
            TimerStep::Idle | TimerStep::Passes(_) | TimerStep::Times(_) => None,
        }
    }

    /// A frame begins; it is measured when no other is under way.
    pub fn begin(&mut self) {
        self.recording = matches!(self.step, TimerStep::Idle);
        if self.recording {
            self.passes.clear();
        }
    }

    /// The set and the first of the two timestamps of the next pass.
    fn next(&mut self, stage: usize, id: StageId) -> Option<(wgpu::QuerySet, u32)> {
        let at = self.passes.len() as u32;
        if !self.recording || at == Self::PASSES {
            return None;
        }
        self.passes.push((stage, id));
        Some((self.queries.clone(), at * 2))
    }

    /// The frame ends; `last` is its last encoder.
    pub fn end(&mut self, last: &wgpu::CommandEncoder) {
        if std::mem::take(&mut self.recording) && !self.passes.is_empty() {
            let (signal, state) = Signal::new();
            last.on_submitted_work_done(move || signal.give(true));
            self.step = TimerStep::Passes(state);
        }
    }

    fn resolve(&mut self, gpu: &Gpu) {
        let count = self.passes.len() as u32;
        let size = u64::from(count) * Self::PAIR;
        let (signal, state) = Signal::new();
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("stage times") });
        encoder.resolve_query_set(&self.queries, 0..count * 2, &self.resolved, 0);
        encoder.copy_buffer_to_buffer(&self.resolved, 0, &self.read, 0, size);
        encoder.map_buffer_on_submit(&self.read, wgpu::MapMode::Read, 0..size, move |mapped| signal.give(mapped.is_ok()));
        gpu.queue.submit([encoder.finish()]);
        self.step = TimerStep::Times(state);
    }

    fn times(&mut self, gpu: &Gpu) -> Option<Vec<(StageId, u32)>> {
        let size = self.passes.len() as u64 * Self::PAIR;
        let period = f64::from(gpu.queue.get_timestamp_period());
        // A stage cut into several passes by copies is one entry.
        let mut stages: Vec<(usize, StageId, f64)> = Vec::new();
        let mapped = self.read.slice(..size).get_mapped_range().ok();
        let pairs = mapped.iter().flat_map(|bytes| bytes.as_chunks::<8>().0.as_chunks::<2>().0);
        for (&(stage, id), pair) in self.passes.iter().zip(pairs) {
            let [begin, end] = pair.map(u64::from_le_bytes);
            let time = end.saturating_sub(begin) as f64 * period;
            match stages.last_mut() {
                Some((last, _, sum)) if *last == stage => *sum += time,
                Some(_) | None => stages.push((stage, id, time)),
            }
        }
        drop(mapped);
        self.read.unmap();
        (!stages.is_empty()).then(|| stages.into_iter().map(|(_, id, time)| (id, time as u32)).collect())
    }
}
