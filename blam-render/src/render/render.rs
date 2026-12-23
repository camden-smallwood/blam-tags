//! Draws one view's frame: what its stages draw, what that needs on the GPU,
//! and the numbers of it.
//!
//! A frame goes through a fixed order: the draw plan
//! ([`render_plan`](crate::render::render_plan)), the frame graph
//! ([`render_frame_graph`](crate::render::render_frame_graph)), the targets,
//! everything the draws bind
//! ([`render_prepare`](crate::render::render_prepare)), one upload, and the
//! commands ([`render_record`](crate::render::render_record)). Nothing waits: a
//! frame that lacks something says so and is asked for again.

use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::{Hash, Hasher};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};
use std::time::{Duration, Instant};

use blam_shade::interface::TextureKind;
use blam_tags::game::GameId;

use crate::cache::ResourceCaches;
use crate::cache::texture_cache::{Need, TextureLookup};
use crate::main::load_pool::{LoadPool, panic_detail};
pub use crate::rasterizer::rasterizer_dynamic_buffer::UploadBytes;
use crate::rasterizer::rasterizer_dynamic_buffer::{UploadCategory, UploadRing};
use crate::rasterizer::rasterizer_errors::{CreateError, create};
use crate::rasterizer::rasterizer_render_targets::hdr_target_format;
use crate::rasterizer::rasterizer_states::{PipelineLayoutKey, PipelineState};
use crate::rasterizer::{Gpu, GpuTexture, PassState, PipelineKey, StencilKey, TargetSetId};
use crate::render::render_frame_graph::{
    CompiledFrame, FrameGraph, FrameOutputs, GraphCaps, GraphError, Node, PhysicalTarget, PlannedReads, texture_bytes,
};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_plan::{FramePlan, PlannedDraw, PlannedIndices, PlannedStage, ResolvedPasses, plan_with_groups};
use crate::render::render_prepare::{DrawStore, Pending, PrepareCx, PreparedDraws};
use crate::render::render_record::{
    Encoders, HookStore, InstanceTests, KeptTargets, Recorder, Recording, StageTimer, make_target, tested_stage,
};
use crate::render::render_screen_stages::{PreparedScreen, ScreenStages};
use crate::render::render_stages::{Content, FrameDesc, StageDesc, StageKind, TargetDesc, TargetRef, TargetSet};
use crate::render::render_target_pool::TargetPool;
use crate::render::render_visibility_reach::occlusion::History;
use crate::render::render_world::{LevelAssets, WorldId};
use crate::render::views::render_view_frame::{FramePacket, PreviousView, ViewFeedback, ViewFrame, WarmFrame};
use crate::render_methods::dx9_material::CeCarryState;
use crate::render_methods::render_method_submit::{MaterialTexture, Pass, Sharing};

/// What a frame drew and what it cost.
#[derive(Debug, Clone, Default)]
pub struct FrameStats {
    /// GPU time of the stages in nanoseconds, in the order drawn, of the last
    /// frame whose times are here. Empty unless the view measures them. A pass
    /// that several stages share counts for its first.
    pub stages: Vec<(StageId, u32)>,
    /// Stages that drew nothing: nobody reads what they write, or their targets
    /// still held it.
    pub stages_skipped: u32,
    /// Render passes begun, without those of copies.
    pub passes: u32,
    /// Draws recorded.
    pub draws: u32,
    /// Instances drawn, over all draws.
    pub instances: u64,
    pub triangles: u64,
    /// Draws of the plan left out because something of theirs is pending.
    pub draws_waiting: u32,
    /// Pipelines the frame waits for ...
    pub waiting_pipelines: u32,
    /// First incomplete stage and its vertex program, for diagnosing
    /// delayed draws after the loading gate has opened.
    pub waiting_stage: Option<(StageId, &'static str)>,
    /// ... stages without meshes that wait for one or for a picture ...
    pub waiting_screens: u32,
    /// ... textures being decoded ...
    pub waiting_textures: u32,
    /// ... and meshes.
    pub waiting_meshes: u32,
    /// Something the frame needs is still loading: nothing was recorded, and
    /// the picture before it stays. What failed for good never holds a picture:
    /// it is in `errors`, and the rest is drawn.
    pub picture_held: bool,
    /// Pipeline requests of all views not yet built, after this frame.
    pub pipelines_pending: u32,
    /// Draws of the plan left out for good: their pipeline cannot be built,
    /// their mesh has no buffers, or what they bind was refused.
    pub pipelines_failed: u32,
    /// Textures that cannot be made, of all views that share the caches; drawn
    /// as the picture that is all zero.
    pub missing_textures: u32,
    /// Frame targets bound as material textures.
    pub frame_textures: u32,
    /// Pipelines set, full-screen stages included.
    pub pipeline_switches: u32,
    /// Bytes handed to the queue by this frame's upload-ring flush.
    pub bytes_uploaded: u64,
    /// Breakdown of `bytes_uploaded`, enabled by `BLAM_PROFILE_UPLOADS=1`.
    pub upload_bytes: Option<UploadBytes>,
    /// Unpadded planned bytes: view runs, effect batches, merged stage runs.
    pub index_sources: [u64; 3],
    /// CPU bytes in the draw plan's instance list.
    pub record_bytes: u64,
    /// Constant blocks written, and those that still held from an earlier frame.
    pub blocks_written: u32,
    pub blocks_kept: u32,
    /// Memory of the frame's own targets.
    pub targets_bytes: u64,
    /// Logical bytes avoided by a linear/sRGB view on earlier scratch.
    #[cfg(feature = "test-support")]
    pub dual_view_bytes: u64,
    /// CPU microseconds until the frame graph was done, for finding and
    /// writing what the draws bind, and for recording.
    pub plan_us: u32,
    pub prepare_us: u32,
    /// Elapsed through target setup and through stage preparation, both
    /// measured from the start of prepare. The remainder includes flush.
    #[cfg(feature = "test-support")]
    pub prepare_progress_us: [u32; 2],
    pub record_us: u32,
    /// Distinct failures.
    pub errors: Vec<String>,
}

impl FrameStats {
    pub(crate) fn error(&mut self, why: String) {
        if !self.errors.contains(&why) {
            self.errors.push(why);
        }
    }
}

fn profile_uploads() -> bool {
    static PROFILE: OnceLock<bool> = OnceLock::new();
    *PROFILE.get_or_init(|| std::env::var_os("BLAM_PROFILE_UPLOADS").is_some_and(|value| value == "1"))
}

/// `state` drawn against a read-only depth-stencil attachment
/// (`StageDesc::depth_read_only`): depth and stencil writes off.
pub(crate) fn read_only_state(mut state: PassState) -> PassState {
    state.depth_write = false;
    if state.stencil != StencilKey::NONE {
        let stencil = wgpu::StencilState { write_mask: 0, ..state.stencil.state() };
        state.stencil = StencilKey::new(&stencil);
    }
    state
}

/// The key of `pass` drawn into `targets`, with `state_override` (a stage's)
/// in place of the pass's own state. The bind layout is filled in when the
/// draw is prepared.
pub(crate) fn pipeline_key(pass: &Pass, targets: TargetSetId, state_override: Option<&PassState>) -> PipelineKey {
    PipelineKey {
        vertex: pass.vertex.id(),
        fragment: pass.fragment.as_ref().map(|fragment| fragment.id()),
        layout: pass.layout,
        bind_layout: PipelineLayoutKey::Unspecified,
        targets,
        state: state_override.unwrap_or(&pass.state).clone(),
    }
}

fn micros(since: Instant) -> u32 {
    u32::try_from(since.elapsed().as_micros()).unwrap_or(u32::MAX)
}

// ---------------------------------------------------------------- one view

/// What the host lends for one call.
pub(crate) struct DrawCx<'a> {
    pub gpu: &'a Gpu,
    pub caches: &'a mut ResourceCaches,
    pub targets: &'a mut TargetPool,
    pub pool: &'a LoadPool,
}

/// Where the finished picture goes: a texture that can be rendered to and
/// copied from.
pub(crate) struct ViewOutput {
    pub ldr: GpuTexture,
    pub size: [u32; 2],
}

/// What became of a frame.
pub(crate) enum FrameState {
    /// The whole picture is recorded.
    Whole,
    /// Nothing is recorded while resources are pending. Still-frame tests
    /// track the pending counts to tell whether a retry is making progress.
    Waiting(#[cfg(any(test, feature = "test-support"))] Pending),
    /// Nothing is recorded; what found no memory.
    OutOfMemory(String),
}

/// What one view keeps from frame to frame. It belongs to one world at a time:
/// another one starts it anew.
pub(crate) struct FrameStore {
    world: Option<WorldId>,
    /// Those of the last frame. An edit makes others.
    assets: Weak<LevelAssets>,
    app_frame: u64,
    passes: ResolvedPasses,
    draws: DrawStore,
    screens: ScreenStages,
    uploads: UploadRing,
    compiled: Option<Compiled>,
    kept: KeptTargets,
    /// The lock is never waited for. It is there because egui shares what a
    /// paint callback keeps between threads, which a hook's own things need not
    /// allow.
    hooks: Mutex<HookStore>,
    /// The last whole picture, while a stage reads it.
    previous: Option<GpuTexture>,
    /// The answers of Reach's instance tests.
    history: History,
    warming: Warming,
    /// The targets of the last frame recorded.
    targets: Vec<(TargetRef, GpuTexture)>,
    measure: bool,
    timer: Option<StageTimer>,
    times: Vec<(StageId, u32)>,
    wanted: Wanted,
    submission: Option<RecordedFrame>,
}

struct RecordedFrame {
    device: u64,
    feedback: Arc<ViewFeedback>,
    world: WorldId,
    camera: PreviousView,
    ce_carry: Option<(u64, CeCarryState)>,
}

/// What a caller wants beside the picture. A view of the app wants nothing.
#[derive(Default)]
struct Wanted {
    /// The caller's own textures for light and depth, which it reads after the
    /// frame. A still like this asks no instance tests: it draws everything.
    scene: Option<(GpuTexture, GpuTexture)>,
    /// A target whose content has to outlive the frame.
    target: Option<TargetId>,
}

/// A frame graph with everything it was made from.
struct Compiled {
    shape: Vec<u8>,
    planned: PlannedReads,
    caps: GraphCaps,
    outputs: FrameOutputs,
    frame: Arc<CompiledFrame>,
}

impl FrameStore {
    pub fn new() -> Self {
        Self {
            world: None,
            assets: Weak::new(),
            app_frame: 0,
            passes: ResolvedPasses::new(),
            draws: DrawStore::new(),
            screens: ScreenStages::new(),
            uploads: UploadRing::new(),
            compiled: None,
            kept: KeptTargets::default(),
            hooks: Mutex::new(HookStore::new()),
            previous: None,
            history: History::default(),
            warming: Warming { frame: Weak::new(), left: None },
            targets: Vec::new(),
            measure: false,
            timer: None,
            times: Vec::new(),
            wanted: Wanted::default(),
            submission: None,
        }
    }

    /// Before the first call of an app frame, also of one the view is not drawn
    /// in: ages what it keeps.
    pub fn begin_app_frame(&mut self, app_frame: u64) {
        self.app_frame = app_frame;
        self.uploads.begin_app_frame(app_frame);
        self.draws.trim(app_frame, &self.uploads);
        self.screens.trim(app_frame);
        self.kept.trim(app_frame);
    }

    /// Measure the GPU time of the stages from the next frame on, into
    /// `FrameStats::stages`. A device without timestamps leaves them empty.
    pub fn measure_stages(&mut self, on: bool) {
        self.measure = on;
        if !on {
            self.timer = None;
            self.times.clear();
        }
    }

    /// A target of the last frame recorded, as that frame's commands leave it.
    /// Only one that `FrameOutputs` names or a stage reads last has its content.
    pub fn target(&self, target: TargetRef) -> Option<&GpuTexture> {
        self.targets.iter().rev().find(|(id, _)| *id == target).map(|(_, texture)| texture)
    }

    /// GPU targets owned by this view, beside the pool's textures.
    pub(crate) fn target_bytes(&self) -> u64 {
        self.kept.bytes() + self.previous.as_ref().map_or(0, |previous| texture_bytes(previous.format, [previous.size[0], previous.size[1]]))
    }

    #[cfg(feature = "test-support")]
    pub(crate) fn bound_images(&self) -> impl Iterator<Item = &wgpu::Texture> {
        self.draws.bound_images()
    }

    #[cfg(feature = "test-support")]
    pub(crate) fn buffer_pressure(&self) -> ([[u64; 2]; 6], [[u64; 3]; 4], [u64; 4]) {
        (self.uploads.pressure(), self.draws.heap_pressure(), self.draws.other_pressure(&self.uploads))
    }

    /// Distinct live upload, retained draw, query and timing buffers. The
    /// same upload may be referenced by several stages' kept bind groups.
    pub(crate) fn buffer_bytes(&self) -> u64 {
        #[allow(clippy::mutable_key_type, reason = "wgpu hashes and compares buffer handles by identity, independent of mutable GPU state")]
        let mut buffers = HashSet::new();
        let warm = self.warming.left.iter().flat_map(|work| work.uploads.buffers().chain(work.draws.buffers()));
        self.uploads.buffers().chain(self.draws.buffers()).chain(self.screens.buffers())
            .chain(self.history.buffers()).chain(self.timer.iter().flat_map(StageTimer::buffers)).chain(warm)
            .filter(|buffer| buffers.insert(*buffer)).map(wgpu::Buffer::size).sum()
    }

    /// Another world starts everything anew. After an edit no target counts as
    /// drawn already: a mesh or a material may be another one now, which no key
    /// of a stage names.
    fn follow(&mut self, packet: &FramePacket) {
        let world = packet.frame.world;
        if self.world != Some(world) {
            let before = std::mem::replace(self, Self::new());
            self.world = Some(world);
            self.app_frame = before.app_frame;
            self.uploads = before.uploads;
            self.measure = before.measure;
            self.wanted = before.wanted;
        }
        if self.assets.as_ptr() != Arc::as_ptr(&packet.assets) {
            self.assets = Arc::downgrade(&packet.assets);
            self.kept.forget_content();
        }
    }

    /// Plans `frame`, finds what it needs and records it. `encoders` in submit
    /// order; what they hold already goes before this frame. The uploads are
    /// handed to the queue here, so the encoders have to be submitted after it.
    pub fn draw(
        &mut self,
        cx: &mut DrawCx<'_>,
        packet: &FramePacket,
        frame: &ViewFrame,
        out: &ViewOutput,
        encoders: &mut Vec<wgpu::CommandEncoder>,
    ) -> Result<(FrameState, FrameStats), Vec<GraphError>> {
        self.follow(packet);
        if self.submission.take().is_some() {
            self.kept.forget_content();
        }
        let mut stats = FrameStats { upload_bytes: profile_uploads().then(UploadBytes::default), ..FrameStats::default() };
        self.follow_times(cx.gpu);
        stats.stages.clone_from(&self.times);

        let started = Instant::now();
        let hdr = self.wanted.scene.as_ref().map_or_else(|| hdr_target_format(cx.gpu, frame.stages.hdr), |(hdr, _)| hdr.format);
        let caps = GraphCaps::of(cx.gpu, hdr, out.size);
        let (mut plan, expanded, sets) = plan_with_groups(packet, frame, &caps, &mut self.passes, cx.pool);
        let recipe = expanded.as_ref().unwrap_or(&frame.stages);
        let stages = &recipe.stages;
        let tests = match &recipe.occlusion {
            Some(order) if self.wanted.scene.is_none() => {
                self.history.prepare(cx.gpu, order, &packet.instances, &frame.view, &frame.visible.set);
                Some(InstanceTests { history: &mut self.history, order, polled: false })
            }
            Some(_) | None => {
                self.history.clear();
                None
            }
        };
        if let Some(tests) = &tests {
            leave_out_hidden(&mut plan, stages, frame, tests);
        }
        let labels_need_depth = packet.labels.as_ref().is_some_and(|request| !request.anchors.is_empty());
        let compiled = compile(&mut self.compiled, &self.wanted, recipe, plan.reads(recipe), caps, labels_need_depth)?;
        let ce_seed = (packet.assets.game == Some(GameId::HaloCe)).then(|| {
            *cx.gpu.ce_carry.lock().unwrap_or_else(PoisonError::into_inner)
        });
        if ce_seed.is_some() && compiled.nodes.contains(&Node::Submit) {
            return Err(vec![refused("a Halo CE frame cannot submit before its carried state is complete")]);
        }
        stats.plan_us = micros(started);

        let started = Instant::now();
        let made = targets_of(&mut self.kept, &mut self.previous, &self.wanted, self.app_frame, cx, packet, frame, recipe, &compiled, out);
        let targets = match made {
            Ok(targets) => targets,
            Err(CreateError::OutOfMemory) => return Ok((FrameState::OutOfMemory("the targets of the frame".to_owned()), stats)),
            Err(CreateError::Invalid(_)) => return Err(vec![refused("wgpu refused a target of the frame")]),
        };
        stats.targets_bytes = compiled.targets.iter().map(PhysicalTarget::bytes).sum::<u64>()
            - compiled.reuse.iter().map(|&(row, _)| compiled.targets[row].bytes()).sum::<u64>();
        #[cfg(feature = "test-support")]
        {
            stats.dual_view_bytes = compiled.reuse.iter()
                .filter(|&&(row, root)| compiled.targets[row].format != compiled.targets[root].format)
                .map(|&(row, _)| compiled.targets[row].bytes()).sum();
        }

        // Stages without a node, and those whose targets hold their content,
        // ask for nothing.
        let held = self.kept.held(&compiled, recipe, frame);
        let runs = running(&compiled, &held.nodes, stages.len());
        stats.stages_skipped = runs.iter().filter(|runs| !**runs).count() as u32;
        for (planned, runs) in plan.stages.iter_mut().zip(&runs) {
            if !runs {
                planned.draws.clear();
            }
        }

        // The load pool starts scoped threads for each group of jobs. On
        // Metal these short live batches cost more to dispatch than to run
        // inline. Keep the regular pool for warm-up, planning and recording.
        let inline = cx.gpu.info.backend == wgpu::Backend::Metal;
        #[cfg(feature = "test-support")]
        let inline = {
            static PARALLEL: OnceLock<bool> = OnceLock::new();
            inline && !*PARALLEL.get_or_init(|| std::env::var_os("BLAM_PARALLEL_PREPARE").is_some())
        };
        static INLINE: OnceLock<LoadPool> = OnceLock::new();
        let pool = if inline { INLINE.get_or_init(LoadPool::single) } else { cx.pool };
        let prepare = PrepareCx { gpu: cx.gpu, packet, frame, recipe, sets: &sets, compiled: &compiled, targets: &targets, pool, warm: false, pipeline_only: false };
        #[cfg(feature = "test-support")]
        { stats.prepare_progress_us[0] = micros(started); }
        let ready = prepare_stages(
            &mut self.draws, &mut self.screens, &mut self.uploads, cx.caches, &prepare, &plan, &runs, &mut stats,
            ce_seed.map(|seed| seed.state),
        );
        #[cfg(feature = "test-support")]
        { stats.prepare_progress_us[1] = micros(started); }
        // Also when the frame stays undrawn: what the store takes as written has
        // to be on its way.
        let prefix = self.uploads.take_prefix();
        if let Some(profile) = &mut stats.upload_bytes {
            *profile = prefix;
        }
        stats.bytes_uploaded = prefix.total() + self.uploads.flush(cx.gpu, stats.upload_bytes.as_mut());
        if !self.uploads.writes_succeeded() {
            self.draws.forget_indices();
        }
        if stats.upload_bytes.is_some() {
            stats.index_sources = plan.indices.source_bytes();
        }
        stats.prepare_us = micros(started);
        stats.pipelines_pending = cx.caches.pipelines.pending() as u32;
        stats.missing_textures = cx.caches.textures.failures().len() as u32;
        let (mut prepared, screens, pending, ce_after) = match ready {
            Ok(ready) => ready,
            Err(CreateError::OutOfMemory) => return Ok((FrameState::OutOfMemory("what the frame draws".to_owned()), stats)),
            Err(CreateError::Invalid(_)) => return Err(vec![refused("wgpu refused what the draws bind")]),
        };
        count(&mut stats, &plan, &prepared, pending);
        for why in std::mem::take(&mut prepared.problems) {
            stats.error(why);
        }
        if stats.pipelines_failed > 0 {
            for why in cx.caches.meshes.failures() {
                stats.error(why.to_string());
            }
        }
        if pending != Pending::default() {
            stats.picture_held = true;
            let state = FrameState::Waiting(
                #[cfg(any(test, feature = "test-support"))]
                pending,
            );
            return Ok((state, stats));
        }

        let started = Instant::now();
        if let Some(timer) = &mut self.timer {
            timer.begin();
        }
        let mut recorder = Recorder {
            encoders: Encoders::new(cx.gpu, cx.pool, encoders),
            hooks: self.hooks.get_mut().unwrap_or_else(PoisonError::into_inner),
            timer: self.timer.as_mut(),
            tests,
            stats: &mut stats,
        };
        let recording = Recording {
            gpu: cx.gpu,
            frame,
            recipe,
            plan: &plan,
            compiled: &compiled,
            targets: &targets,
            held: &held.nodes,
            draws: &prepared,
            screens: &self.screens,
            prepared_screens: &screens,
        };
        recording.record(&mut recorder);
        let recipe_copies_picture = compiled.nodes.iter().any(|node| {
            matches!(node, Node::Copy { stage } if matches!(stages[usize::from(*stage)].kind, StageKind::Copy { from: TargetRef::Ldr, to: PREVIOUS }))
        });
        if !recipe_copies_picture
            && let Some(previous) = compiled.targets.iter().position(|target| target.id == PREVIOUS).map(|at| &targets[at])
        {
            if previous.format == out.ldr.format && previous.size == out.ldr.size {
                self.screens.copy_color(recorder.encoders.open(), &out.ldr, previous);
            } else {
                recorder.stats.error("the last picture is kept in another format or size than the picture".to_owned());
            }
        }
        if let Some(timer) = recorder.timer.as_deref_mut() {
            timer.end(recorder.encoders.open());
        }
        self.kept.drawn(&compiled, held);
        self.targets = compiled.targets.iter().map(|target| target.id).zip(targets).filter(|(target, _)| {
            match target {
                TargetRef::Depth => labels_need_depth || self.wanted.scene.is_some(),
                TargetRef::Frame(id) => *id == TargetId::Exposure || self.wanted.target == Some(*id),
                TargetRef::Hdr | TargetRef::Ldr => false,
            }
        }).collect();
        self.submission = Some(RecordedFrame {
            device: cx.gpu.id, feedback: Arc::clone(&packet.feedback), world: frame.world, camera: PreviousView::of(frame),
            ce_carry: ce_seed.zip(ce_after).map(|(seed, after)| (seed.serial, after)),
        });
        stats.record_us = micros(started);
        Ok((FrameState::Whole, stats))
    }

    /// Finish and submit the whole frame. A validation failure or a CE frame
    /// prepared before another view updated the bank does not publish state.
    pub(crate) fn submit(
        &mut self, gpu: &Gpu, pool: &LoadPool, encoders: Vec<wgpu::CommandEncoder>,
    ) -> Result<bool, CreateError> {
        let Some(frame) = self.submission.take() else {
            return Err(CreateError::Invalid("no whole frame was recorded".to_owned()));
        };
        let sent = if frame.device == gpu.id {
            self.submit_recorded(gpu, pool, encoders, frame.ce_carry)
        } else {
            Err(CreateError::Invalid("the frame was recorded on another device".to_owned()))
        };
        if matches!(sent, Ok(true)) {
            frame.feedback.write(|report| report.completed = Some((frame.world, frame.camera)));
        } else {
            self.kept.forget_content();
            self.targets.clear();
        }
        sent
    }

    fn submit_recorded(
        &self, gpu: &Gpu, pool: &LoadPool, encoders: Vec<wgpu::CommandEncoder>, ce_carry: Option<(u64, CeCarryState)>,
    ) -> Result<bool, CreateError> {
        let (buffers, errors) = catch_unwind(AssertUnwindSafe(|| crate::render::render_record::finish(gpu, pool, encoders)))
            .map_err(|panic| CreateError::Invalid(panic_detail(&*panic).to_string()))?;
        if !errors.is_empty() {
            return Err(CreateError::Invalid(errors.join("; ")));
        }
        // Check submission itself as well as encoder finish. The previous
        // frame and the bank are published only after these scopes succeed.
        let send = || {
            create(gpu, || catch_unwind(AssertUnwindSafe(|| gpu.queue.submit(buffers))))?
                .map(|_| ())
                .map_err(|panic| CreateError::Invalid(panic_detail(&*panic).to_string()))
        };
        if let Some((serial, after)) = ce_carry {
            let mut held = gpu.ce_carry.lock().unwrap_or_else(PoisonError::into_inner);
            held.submit(serial, after, send)
        } else {
            send().map(|()| true)
        }
    }

    fn follow_times(&mut self, gpu: &Gpu) {
        if self.measure && self.timer.is_none() {
            self.timer = StageTimer::new(gpu);
        }
        if let Some(times) = self.timer.as_mut().and_then(|timer| timer.collect(gpu)) {
            self.times = times;
        }
    }

    /// Asks the caches for everything `warm` can ever draw, for about `budget`;
    /// `true` when nothing of it is pending any more. Draws nothing.
    pub fn warm(&mut self, cx: &mut DrawCx<'_>, packet: &FramePacket, warm: &WarmFrame, budget: Duration) -> bool {
        let started = Instant::now();
        self.follow(packet);
        if !std::ptr::eq(self.warming.frame.as_ptr(), warm) {
            let held = packet.warm.as_ref().filter(|held| std::ptr::eq(Arc::as_ptr(held), warm));
            self.warming = Warming { frame: held.map_or_else(Weak::new, Arc::downgrade), left: WarmWork::new(cx, packet, warm, &mut self.passes) };
        }
        if warm.frame.stages.occlusion.is_some() {
            self.history.warm(cx.gpu);
        }
        let Some(work) = &mut self.warming.left else { return true };
        let room = cx.caches.textures.reserve_targets(work.target_cost);
        let whole = work.go_on(cx, packet, warm, &mut self.screens, self.app_frame, started, budget);
        cx.caches.textures.set_room(room);
        if whole {
            self.warming.left = None;
        }
        whole
    }
}

const PREVIOUS: TargetRef = TargetRef::Frame(TargetId::PreviousPicture);

fn refused(what: &'static str) -> GraphError {
    GraphError { stage: None, target: None, what }
}

/// Draws whose instances the tests of the last frames found hidden go.
fn leave_out_hidden(plan: &mut FramePlan, stages: &[StageDesc], frame: &ViewFrame, tests: &InstanceTests<'_>) {
    for (index, stage) in stages.iter().enumerate() {
        let Some(prepass) = tested_stage(stage, &frame.view) else { continue };
        let mut draws = std::mem::take(&mut plan.stages[index].draws);
        draws.retain(|draw| tests.keeps(plan, draw, prepass));
        plan.stages[index].draws = draws;
    }
}

/// The frame graph, made again only when something it is made from changed.
fn compile(
    kept: &mut Option<Compiled>,
    wanted: &Wanted,
    frame: &FrameDesc,
    planned: PlannedReads,
    caps: GraphCaps,
    labels_need_depth: bool,
) -> Result<Arc<CompiledFrame>, Vec<GraphError>> {
    let shape = shape_of(frame);
    let scene = wanted.scene.is_some();
    // The meter reads its target after the frame.
    let left = [wanted.target, Some(TargetId::Exposure)];
    let declared = |id: &TargetId| frame.targets.iter().any(|target| target.id == *id);
    let outputs = FrameOutputs { depth: scene || labels_need_depth, hdr: scene, exposure: left.into_iter().flatten().find(declared) };
    if let Some(kept) = kept
        && kept.shape == shape
        && kept.planned == planned
        && kept.caps == caps
        && kept.outputs == outputs
    {
        return Ok(Arc::clone(&kept.frame));
    }
    let compiled = Arc::new(FrameGraph::compile(frame, &planned, &outputs, &caps)?);
    *kept = Some(Compiled { shape, planned, caps, outputs, frame: Arc::clone(&compiled) });
    Ok(compiled)
}

/// Collects what is hashed into it, byte for byte: equal bytes are equal
/// values, which no hash can promise.
#[derive(Default)]
struct Bytes(Vec<u8>);

impl Hasher for Bytes {
    fn write(&mut self, bytes: &[u8]) {
        self.0.extend_from_slice(bytes);
    }

    fn finish(&self) -> u64 {
        0
    }
}

/// Everything of a frame that its graph depends on. Constants, shaders and the
/// value of a stage's key are not in it: they move no target. Fixed-function
/// state counts only for full-screen stages, which share a pass by it.
fn shape_of(frame: &FrameDesc) -> Vec<u8> {
    let mut out = Bytes::default();
    let FrameDesc { targets, stages, shaders: _, hdr, occlusion } = frame;
    hdr.hash(&mut out);
    occlusion.is_some().hash(&mut out);
    (targets.len(), stages.len()).hash(&mut out);
    for TargetDesc { id, format, size } in targets {
        (id, format, size).hash(&mut out);
    }
    for stage in stages {
        let StageDesc {
            id,
            kind,
            targets: TargetSet { color, depth, inputs },
            color_mip,
            reads,
            content,
            clear,
            view,
            scissor,
            blend_constant: _,
            stencil_reference: _,
            depth_read_only,
            state,
            keep,
        } = stage;
        (id, color, depth, inputs, reads, color_mip).hash(&mut out);
        (matches!(content, Content::Overwrite), scissor, depth_read_only, keep.is_some()).hash(&mut out);
        view.as_ref().and_then(|own| own.viewport).hash(&mut out);
        clear.map(|clear| (clear.color.map(|color| color.map(f64::to_bits)), clear.depth.map(f32::to_bits), clear.stencil)).hash(&mut out);
        std::mem::discriminant(kind).hash(&mut out);
        match kind {
            StageKind::Draw(draw) => draw.copy_before.hash(&mut out),
            StageKind::Copy { from, to } => (from, to).hash(&mut out),
            StageKind::FullScreen(_) => state.hash(&mut out),
            StageKind::Clear | StageKind::Hook(_) => {}
        }
    }
    out.0
}

/// The texture of each target of the graph, in its order: the caller's, the
/// view's own, and the pool's for all others.
#[expect(clippy::too_many_arguments, reason = "parts of the store, borrowed apart")]
fn targets_of(
    kept: &mut KeptTargets,
    previous: &mut Option<GpuTexture>,
    wanted: &Wanted,
    app_frame: u64,
    cx: &mut DrawCx<'_>,
    packet: &FramePacket,
    frame: &ViewFrame,
    recipe: &FrameDesc,
    compiled: &CompiledFrame,
    out: &ViewOutput,
) -> Result<Vec<GpuTexture>, CreateError> {
    use crate::render::render_record::TargetViews;

    let mut own = kept.acquire(cx.gpu, compiled, recipe, frame, app_frame)?;
    let mut shared = Vec::new();
    let mut reuse = compiled.reuse.iter().copied().peekable();
    for (row, (target, own)) in compiled.targets.iter().zip(&mut own).enumerate() {
        if reuse.next_if(|&(at, _)| at == row).is_some() {
            debug_assert!(own.is_none());
            continue;
        }
        match (target.id, &wanted.scene) {
            (TargetRef::Ldr, _) => *own = Some(out.ldr.clone()),
            (TargetRef::Hdr, Some((hdr, _))) => *own = Some(hdr.clone()),
            (TargetRef::Depth, Some((_, depth))) => *own = Some(depth.clone()),
            (PREVIOUS, _) => *own = Some(previous_picture(cx.gpu, previous, target)?),
            (TargetRef::Hdr | TargetRef::Depth, None) | (TargetRef::Frame(_), _) => {}
        }
        if own.is_none() {
            shared.push(target.clone());
        }
    }
    cx.targets.note_size(packet.view, out.size);
    let mut shared = cx.targets.acquire(cx.gpu, packet.view, &shared)?.into_iter();
    let mut targets: Vec<TargetViews> = Vec::with_capacity(own.len());
    let mut reuse = compiled.reuse.iter().copied().peekable();
    for (row, own) in own.into_iter().enumerate() {
        if let Some((_, earlier)) = reuse.next_if(|&(at, _)| at == row) {
            let format = compiled.targets[row].format;
            let texture = targets[earlier].get(format).ok_or_else(|| CreateError::Invalid("a scratch target view is missing".to_owned()))?;
            targets.push(TargetViews::single(texture.clone()));
        } else {
            targets.push(own.map(TargetViews::single).or_else(|| shared.next()).ok_or_else(|| CreateError::Invalid("a target is missing".to_owned()))?);
        }
    }
    Ok(targets.into_iter().map(|views| views.primary).collect())
}

/// The last whole picture of this view. A new one is black, as wgpu clears it:
/// so is the picture before a view's first.
fn previous_picture(gpu: &Gpu, kept: &mut Option<GpuTexture>, target: &PhysicalTarget) -> Result<GpuTexture, CreateError> {
    if let Some(kept) = kept
        && kept.format == target.format
        && [kept.size[0], kept.size[1]] == target.size
        && kept.texture.usage().contains(target.usage)
    {
        return Ok(kept.clone());
    }
    let made = make_target(gpu, "previous picture", target.format, target.size, target.usage | wgpu::TextureUsages::COPY_DST)?;
    *kept = Some(made.clone());
    Ok(made)
}

/// By stage: whether a node that is not held back draws it.
fn running(compiled: &CompiledFrame, held: &[bool], stages: usize) -> Vec<bool> {
    let mut runs = vec![false; stages];
    for (node, held) in compiled.nodes.iter().zip(held) {
        let drawn = match node {
            _ if *held => 0..0,
            Node::Pass(pass) => usize::from(pass.stages.start)..usize::from(pass.stages.end),
            Node::Copy { stage } | Node::Hook { stage } => usize::from(*stage)..usize::from(*stage) + 1,
            Node::Cut | Node::Submit => 0..0,
        };
        runs[drawn].fill(true);
    }
    runs
}

type Ready = (PreparedDraws, Vec<Option<PreparedScreen>>, Pending, Option<CeCarryState>);

/// What the draws and the stages without meshes bind.
#[expect(clippy::too_many_arguments, reason = "parts of the store, borrowed apart")]
fn prepare_stages(
    draws: &mut DrawStore,
    screens: &mut ScreenStages,
    uploads: &mut UploadRing,
    caches: &mut ResourceCaches,
    prepare: &PrepareCx<'_>,
    plan: &FramePlan,
    runs: &[bool],
    stats: &mut FrameStats,
    ce_seed: Option<CeCarryState>,
) -> Result<Ready, CreateError> {
    let (prepared, ce_after) = match ce_seed {
        Some(seed) => {
            let (prepared, after) = draws.prepare_ce(prepare, plan, uploads, caches, seed)?;
            (prepared, Some(after))
        }
        None => (draws.prepare(prepare, plan, uploads, caches)?, None),
    };
    let mut pending = prepared.pending;
    let mut ready = Vec::with_capacity(runs.len());
    for (index, (stage, runs)) in prepare.recipe.stages.iter().zip(runs).enumerate() {
        if !runs || !has_no_meshes(stage) {
            ready.push(None);
            continue;
        }
        let category = stats.upload_bytes.as_ref().map(|_| UploadCategory::Screen);
        let screen = match uploads.attribute(category, |uploads| screens.prepare(prepare, index as u16, uploads, caches, &mut pending)) {
            Ok(screen) => {
                stats.waiting_screens += u32::from(screen.is_none());
                if screen.is_none() {
                    stats.waiting_stage.get_or_insert((stage.id, "screen pass"));
                }
                screen
            }
            Err(CreateError::Invalid(why)) => {
                stats.error(format!("{}: {why}", stage.id.name()));
                None
            }
            Err(CreateError::OutOfMemory) => return Err(CreateError::OutOfMemory),
        };
        ready.push(screen);
    }
    Ok((prepared, ready, pending, ce_after))
}

fn has_no_meshes(stage: &StageDesc) -> bool {
    match stage.kind {
        StageKind::FullScreen(_) | StageKind::Copy { .. } => true,
        StageKind::Draw(_) | StageKind::Clear | StageKind::Hook(_) => false,
    }
}

fn count(stats: &mut FrameStats, plan: &FramePlan, prepared: &PreparedDraws, pending: Pending) {
    let planned = plan.stages.iter().map(|stage| stage.draws.len()).sum::<usize>();
    let ready = prepared.stages.iter().map(Vec::len).sum::<usize>();
    let left_out = planned.saturating_sub(ready) as u32;
    if prepared.pending == Pending::default() {
        stats.pipelines_failed = left_out;
    } else {
        stats.draws_waiting = left_out;
        stats.waiting_stage = prepared.waiting_stage.or(stats.waiting_stage);
    }
    stats.waiting_pipelines = pending.pipelines;
    stats.waiting_textures = pending.textures;
    stats.waiting_meshes = pending.meshes;
    stats.frame_textures = plan.stages.iter().flat_map(|stage| &stage.draws).map(|draw| draw.pass.reads.len() as u32).sum();
    stats.record_bytes = size_of_val(plan.instances.as_slice()) as u64;
    stats.blocks_written = prepared.blocks_written;
    stats.blocks_kept = prepared.blocks_kept;
}

// ---------------------------------------------------------------- before the first picture

/// Asking for all that a world can draw before its first picture is shown, so
/// that nothing is missing when the camera turns.
struct Warming {
    /// The frame it is for: the same one is handed in until the view is shown.
    frame: Weak<WarmFrame>,
    /// `None`: all of it is there.
    left: Option<WarmWork>,
}

struct WarmWork {
    target_cost: u64,
    /// A warm pass can cover a larger set of images than the device budget.
    /// Once eviction starts, finish linking and defer misses to actual draws.
    initial_trims: u64,
    /// Parts of the draw plan, those not asked for yet first.
    pieces: VecDeque<(FramePlan, Vec<PipelineKey>)>,
    /// Stages without meshes, by index.
    screens: Vec<u16>,
    images: Vec<(MaterialTexture, TextureKind)>,
    sets: Vec<TargetSetId>,
    compiled: CompiledFrame,
    recipe: Option<FrameDesc>,
    /// One pixel each, to have something to bind.
    targets: Vec<GpuTexture>,
    draws: DrawStore,
    uploads: UploadRing,
}

impl WarmWork {
    /// Plans the whole frame. `None`: its graph is refused; the frame that is
    /// drawn reports the reasons.
    fn new(cx: &mut DrawCx<'_>, packet: &FramePacket, warm: &WarmFrame, passes: &mut ResolvedPasses) -> Option<Self> {
        let frame = &warm.frame;
        let caps = GraphCaps::of(cx.gpu, hdr_target_format(cx.gpu, frame.stages.hdr), frame.view.size);
        let (plan, mut recipe, sets) = plan_with_groups(packet, frame, &caps, passes, cx.pool);
        // Pipeline formats do not depend on the count of color mips. Warm
        // recipes can submit just their base level for each material variant.
        let desc = recipe.as_ref().unwrap_or(&frame.stages);
        let warms_only_base = desc.stages.iter().all(|stage| stage.color_mip == 0)
            && desc.targets.iter().any(|target| target.size.mip_levels() > 1);
        if warms_only_base {
            let mut base = recipe.take().unwrap_or_else(|| frame.stages.clone());
            for target in &mut base.targets {
                if let crate::render::render_stages::TargetSize::FixedMipChain { size, .. } = target.size {
                    target.size = crate::render::render_stages::TargetSize::Fixed(size);
                }
            }
            recipe = Some(base);
        }
        let desc = recipe.as_ref().unwrap_or(&frame.stages);
        let stages = &desc.stages;
        let compiled = FrameGraph::compile(desc, &plan.reads(desc), &FrameOutputs::default(), &caps)
            .inspect_err(|errors| eprintln!("Cannot warm the preview frame: {errors:?}")).ok()?;
        let pixel = |target: &PhysicalTarget| make_target(cx.gpu, "warm-up target", target.format, [1, 1], target.usage);
        let targets = compiled.targets.iter().map(pixel).collect::<Result<Vec<_>, _>>().ok()?;
        for stage in stages {
            if let StageKind::Hook(hook) = &stage.kind {
                hook.warm(cx.gpu, caps.depth);
            }
        }
        // Also stages the graph left out: of several variants that write one
        // target only the last is read. What such a stage samples has to be
        // there, though.
        let named = |id: &TargetRef| compiled.targets.iter().any(|target| target.id == *id);
        let bindable = |stage: &StageDesc| {
            let own = match &stage.kind {
                StageKind::FullScreen(_) => true,
                StageKind::Copy { from, to } => named(from) && named(to),
                StageKind::Draw(_) | StageKind::Clear | StageKind::Hook(_) => false,
            };
            own && stage.targets.inputs.iter().all(named)
        };
        let screens = (0u16..).zip(stages).filter(|(_, stage)| bindable(stage)).map(|(index, _)| index).collect();
        let mut images = warm.images.clone();
        // The graph already counts one LDR picture. The whole-frame gate
        // keeps its displayed predecessor during preparation of the next.
        let target_cost = compiled.targets.iter().map(PhysicalTarget::bytes).sum::<u64>()
            - compiled.reuse.iter().map(|&(row, _)| compiled.targets[row].bytes()).sum::<u64>()
            + compiled.targets.iter().find(|target| target.id == TargetRef::Ldr).map_or(0, PhysicalTarget::bytes);
        if cx.caches.textures.opening_is_tight(target_cost) && !images.is_empty() {
            let mut priorities = opening_images(packet);
            // Small feature images (flares, particle sheets and atlases)
            // may have no placed mesh to give them a distance. Rank them
            // behind nearby geometry but ahead of unranked large images.
            for (image, _) in &images {
                if image.source.backing_bytes() <= 1 << 20 {
                    priorities.entry(image.key.clone()).or_insert(1);
                }
            }
            images.sort_by_cached_key(|(texture, _)| std::cmp::Reverse(priorities.get(&texture.key).copied().unwrap_or_default()));
            cx.caches.textures.prefer_opening(priorities, &images, target_cost);
        }
        #[cfg(feature = "test-support")]
        let images = predicted_images(packet, images);
        Some(Self {
            target_cost,
            initial_trims: cx.caches.textures.trims(),
            pieces: pieces_of(plan, stages), screens, images, sets, compiled, targets, recipe,
            draws: DrawStore::new(), uploads: UploadRing::new(),
        })
    }
}

/// The opening cluster and visible neighbors may contain objects just
/// outside the frustum. Rank their material images by distance from the
/// eye to the nearest instance sphere. This never changes which draws run.
fn opening_images(packet: &FramePacket) -> HashMap<crate::cache::texture_cache::TextureKey, u32> {
    let visible = &packet.frame.visible;
    let eye = packet.frame.view.position;
    let mut materials = HashMap::new();
    let mut priorities = HashMap::new();
    let Some(start) = visible.start else { return priorities };
    // Traverse a wider portal frustum once, without advancing any live
    // trackers. This covers turns through doors at either edge of the view.
    let mut reached = vec![start];
    reached.extend_from_slice(&visible.clusters);
    if let Some(visibility) = &packet.assets.visibility {
        let mut wider = packet.frame.view;
        wider.projection[0][0] *= 0.5;
        visibility.extend_active_clusters(&wider, &mut reached);
    }
    let mut seen = HashSet::new();
    let clusters = reached.into_iter().filter(|cluster| seen.insert(*cluster));
    let nearby = clusters.flat_map(|cluster| {
        let loaded = packet.assets.clusters.of(cluster).iter().copied()
            .filter(|&slot| (slot as usize) < packet.instances.len() && packet.instances.clusters_of(slot).is_none());
        loaded.chain(packet.instances.placed_in(cluster).iter().copied())
    });
    let here = visible.set.instances.iter().map(|&(slot, _)| slot);
    for slot in here.chain(nearby).take(32768) {
        if slot as usize >= packet.instances.len() || packet.instances.resolve(packet.instances.handle(slot)).is_none() {
            continue;
        }
        let sphere = packet.instances.sphere(slot);
        let distance = sphere.center.iter().zip(eye).map(|(a, b)| (a - b).powi(2)).sum::<f32>().sqrt() - sphere.radius;
        let rank = u32::MAX - distance.max(0.0).to_bits();
        let mesh = packet.instances.get(slot).mesh;
        let Some(entry) = packet.assets.meshes.get(mesh.0 as usize) else { continue };
        for part in &entry.desc.parts {
            let best = materials.entry(part.material).or_insert(0u32);
            *best = (*best).max(rank);
        }
    }
    for (id, rank) in materials {
        let Some(material) = packet.assets.materials.get(id.0 as usize) else { continue };
        material.passes.images(&mut |texture, _| {
            if texture.frame_target().is_none() {
                let best = priorities.entry(texture.key.clone()).or_insert(0);
                *best = (*best).max(rank);
            }
        });
    }
    priorities
}

/// Measure the value of looking beyond the eye's current heading. The real
/// draw still resolves its complete list. Cluster membership here is only a
/// prefetch hint; it never changes the visibility or material of a draw.
#[cfg(feature = "test-support")]
fn predicted_images(packet: &FramePacket, mut images: Vec<(MaterialTexture, TextureKind)>) -> Vec<(MaterialTexture, TextureKind)> {
    if !crate::render_methods::material_build::camera_images_only() {
        return images;
    }
    let Some(mut room) = std::env::var("BLAM_NEAR_MIB").ok().and_then(|s| s.parse::<usize>().ok()).and_then(|n| n.checked_mul(1 << 20)) else {
        return images;
    };
    let visible = &packet.frame.visible;
    let mut materials = HashSet::new();
    let mut known: HashSet<_> = images.iter().map(|(texture, _)| texture.key.clone()).collect();
    let here = visible.set.instances.iter().map(|&(slot, _)| slot);
    let clusters = visible.start.into_iter().chain(visible.clusters.iter().copied().filter(|cluster| Some(*cluster) != visible.start));
    let nearby = clusters.flat_map(|cluster| packet.assets.clusters.of(cluster).iter().copied());
    for slot in here.chain(nearby).take(32768) {
        if room == 0 {
            break;
        }
        if slot as usize >= packet.instances.len() || packet.instances.resolve(packet.instances.handle(slot)).is_none() {
            continue;
        }
        let mesh = packet.instances.get(slot).mesh;
        let Some(entry) = packet.assets.meshes.get(mesh.0 as usize) else { continue };
        for part in &entry.desc.parts {
            if !materials.insert(part.material) {
                continue;
            }
            let Some(material) = packet.assets.materials.get(part.material.0 as usize) else { continue };
            material.passes.images(&mut |texture, kind| {
                if texture.frame_target().is_some() || !known.insert(texture.key.clone()) {
                    return;
                }
                let charge = texture.source.bytes().max(1);
                if charge <= room {
                    room -= charge;
                    images.push((texture.clone(), kind));
                }
            });
        }
    }
    images
}

/// Draws one piece asks for.
const PIECE: usize = 256;

/// The draws of a plan in pieces that are plans of their own, one draw for
/// each set of things to bind: the hundredth copy of a rock needs nothing the
/// first did not.
fn pieces_of(plan: FramePlan, stages: &[StageDesc]) -> VecDeque<(FramePlan, Vec<PipelineKey>)> {
    let FramePlan { stages: planned, instances, indices: _ } = plan;
    let count = planned.len();
    let empty = || FramePlan { stages: (0..count).map(|_| PlannedStage::default()).collect(), instances: Vec::new(), indices: Default::default() };
    let mut seen = HashSet::new();
    let mut pieces = VecDeque::new();
    let mut piece = empty();
    let mut held = 0;
    for (index, PlannedStage { draws, .. }) in planned.into_iter().enumerate() {
        let overrides = matches!(&stages[index].kind, StageKind::Draw(draw) if draw.overrides.is_some());
        for mut draw in draws {
            let Some(&placed) = instances.get(draw.instances.start as usize) else { continue };
            if !seen.insert(needs_of(&draw, placed.slot, overrides.then_some(index))) {
                continue;
            }
            let at = piece.instances.len() as u32;
            piece.instances.push(placed);
            draw.instances = at..at + 1;
            if matches!(draw.indices, PlannedIndices::Frame(_)) {
                // Warm pieces never submit geometry. Do not copy per-view
                // triangles into the queue or keep the frame backing alive.
                draw.indices = PlannedIndices::Frame(0..0);
            }
            piece.stages[index].draws.push(draw);
            held += 1;
            if held == PIECE {
                pieces.push_back((std::mem::replace(&mut piece, empty()), Vec::new()));
                held = 0;
            }
        }
    }
    if held > 0 {
        pieces.push_back((piece, Vec::new()));
    }
    pieces
}

/// Two draws with equal answers bind the same pipeline, mesh and textures:
/// pass, material, mesh, then the instance and the part as far as the pass's
/// sharing lets them matter, and the stage if it lays anything over them.
type Needs = (usize, u32, u32, Option<u32>, Option<u16>, Option<usize>);

fn needs_of(draw: &PlannedDraw, slot: u32, stage: Option<usize>) -> Needs {
    let (instance, part) = match draw.pass.facts.sharing {
        Sharing::Stage => (None, None),
        Sharing::Object => (Some(slot), None),
        Sharing::Draw => (Some(slot), Some(draw.part)),
    };
    (Arc::as_ptr(&draw.pass) as usize, draw.material.0, draw.mesh.0, instance.or(stage.map(|_| slot)), part, stage)
}

impl WarmWork {
    /// Asks for what is left until `budget` is used up; `true` when all of it is
    /// there. What is pending is asked for again in the next app frame.
    #[expect(clippy::too_many_arguments, reason = "parts of the store, borrowed apart")]
    fn go_on(
        &mut self,
        cx: &mut DrawCx<'_>,
        packet: &FramePacket,
        warm: &WarmFrame,
        screens: &mut ScreenStages,
        app_frame: u64,
        started: Instant,
        budget: Duration,
    ) -> bool {
        let pipeline_only = cx.caches.textures.trims() != self.initial_trims;
        if pipeline_only {
            // Retrying all evicted textures in every warm piece can keep
            // replacing one region with another indefinitely.
            self.images.clear();
        }
        self.images.retain(|(texture, kind)| match cx.caches.textures.get(texture, *kind, Need::Warm) {
            TextureLookup::Pending => true,
            TextureLookup::Ready(_) | TextureLookup::Deferred | TextureLookup::Failed | TextureLookup::OutOfMemory => false,
        });
        // Nothing in this plan is drawn. Keep the resolution caches between
        // attempts and discard the bytes once the bindings have been made.
        self.uploads.begin_app_frame(app_frame);
        let prepare = PrepareCx {
            warm: true,
            pipeline_only,
            gpu: cx.gpu,
            packet,
            frame: &warm.frame,
            recipe: self.recipe.as_ref().unwrap_or(&warm.frame.stages),
            sets: &self.sets,
            compiled: &self.compiled,
            targets: &self.targets,
            pool: cx.pool,
        };
        let mut full = false;
        self.screens.retain(|stage| {
            let mut pending = Pending::default();
            match screens.prepare(&prepare, *stage, &mut self.uploads, cx.caches, &mut pending) {
                Ok(_) => pending != Pending::default(),
                Err(CreateError::Invalid(_)) => false,
                Err(CreateError::OutOfMemory) => {
                    full = true;
                    false
                }
            }
        });
        for _ in 0..self.pieces.len() {
            if full || started.elapsed() >= budget {
                break;
            }
            let Some((piece, mut links)) = self.pieces.pop_front() else { break };
            // Every draw in this piece has already asked for its resources.
            // While only pipelines remain, avoid rebuilding hundreds of
            // bindings each repaint. A lost cache entry needs a fresh request.
            while let Some(key) = links.last() {
                if matches!(cx.caches.pipelines.peek(key), Some(PipelineState::Pending)) {
                    break;
                }
                links.pop();
            }
            if !links.is_empty() {
                self.pieces.push_back((piece, links));
                continue;
            }
            match self.draws.prepare(&prepare, &piece, &mut self.uploads, cx.caches) {
                Ok(prepared) if prepared.pending == Pending::default() => {}
                Ok(prepared) => self.pieces.push_back((piece, prepared.waiting_links)),
                Err(CreateError::Invalid(_)) => {}
                Err(CreateError::OutOfMemory) => full = true,
            }
        }
        self.uploads.discard_warm_writes();
        // Not everything a world has fits into this memory: the frames ask for
        // what they show.
        full || (self.images.is_empty() && self.screens.is_empty() && self.pieces.is_empty())
    }
}

// ---------------------------------------------------------------- stills

/// Draws a packet into `out` and waits until nothing of it is pending: for
/// tests and the shot harness.
#[cfg(any(test, feature = "test-support"))]
pub fn draw_until_ready(gpu: &Gpu, packet: &FramePacket, caches: &mut ResourceCaches, out: &crate::rasterizer::SceneTargets) -> FrameStats {
    draw_still(gpu, packet, caches, out, None).0
}

/// As [`draw_until_ready`], with one target of the frame as well, whether or
/// not a stage reads it. `None`: the frame has no such target.
#[cfg(any(test, feature = "test-support"))]
pub(crate) fn draw_target_until_ready(
    gpu: &Gpu,
    packet: &FramePacket,
    caches: &mut ResourceCaches,
    out: &crate::rasterizer::SceneTargets,
    target: TargetId,
) -> (FrameStats, Option<GpuTexture>) {
    draw_still(gpu, packet, caches, out, Some(target))
}

#[cfg(any(test, feature = "test-support"))]
fn draw_still(
    gpu: &Gpu,
    packet: &FramePacket,
    caches: &mut ResourceCaches,
    out: &crate::rasterizer::SceneTargets,
    target: Option<TargetId>,
) -> (FrameStats, Option<GpuTexture>) {
    /// How long nothing may move before it counts as stuck.
    const STUCK: Duration = Duration::from_secs(300);
    let pool = LoadPool::for_app();
    let mut targets = TargetPool::new();
    let mut store = FrameStore::new();
    store.wanted = Wanted { scene: Some((out.hdr.clone(), out.depth.clone())), target };
    let output = ViewOutput { ldr: out.ldr.clone(), size: out.size };
    let mut moved = Instant::now();
    let mut last = Pending::default();
    loop {
        let app_frame = next_app_frame(packet.frame.app_frame);
        caches.begin_app_frame(app_frame);
        caches.textures.upload_finished(gpu);
        targets.begin_app_frame(app_frame);
        store.begin_app_frame(app_frame);
        let mut encoders = Vec::new();
        let mut cx = DrawCx { gpu, caches: &mut *caches, targets: &mut targets, pool: &pool };
        let drawn = create(gpu, || catch_unwind(AssertUnwindSafe(|| store.draw(&mut cx, packet, &packet.frame, &output, &mut encoders))));
        let drawn = match drawn {
            Ok(Ok(drawn)) => drawn,
            Err(CreateError::OutOfMemory) => Ok((FrameState::OutOfMemory("recording the frame".to_owned()), FrameStats::default())),
            Ok(Err(panic)) => {
                let mut stats = FrameStats::default();
                stats.error(panic_detail(&*panic).to_string());
                return (stats, None);
            }
            Err(error) => {
                let mut stats = FrameStats::default();
                stats.error(error.to_string());
                return (stats, None);
            }
        };
        let mut stats = match drawn {
            Ok((FrameState::Whole, mut stats)) => {
                match store.submit(gpu, &pool, encoders) {
                    Ok(true) => {}
                    Ok(false) if moved.elapsed() < STUCK => continue,
                    Ok(false) => {
                        stats.error("the Halo CE device state changed before every submission".to_owned());
                        return (stats, None);
                    }
                    Err(error) => {
                        stats.error(error.to_string());
                        return (stats, None);
                    }
                }
                for why in caches.textures.failures().iter().map(|why| why.to_string()) {
                    stats.error(why);
                }
                let texture = target.and_then(|target| store.target(TargetRef::Frame(target)).cloned());
                return (stats, texture);
            }
            Ok((FrameState::Waiting(pending), stats)) => {
                if std::mem::replace(&mut last, pending) != pending {
                    moved = Instant::now();
                }
                stats
            }
            Ok((FrameState::OutOfMemory(what), mut stats)) => {
                if !caches.free_for_retry() {
                    stats.error(format!("out of memory: {what}"));
                    return (stats, None);
                }
                stats
            }
            Err(errors) => {
                let mut stats = FrameStats::default();
                for GraphError { stage, target, what } in errors {
                    stats.error(format!("{}, {target:?}: {what}", stage.map_or("frame", StageId::name)));
                }
                return (stats, None);
            }
        };
        if moved.elapsed() > STUCK {
            stats.error(format!("still pending: {last:?}"));
            return (stats, None);
        }
        let _ = gpu.device.poll(wgpu::PollType::Poll);
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// App frame numbers for stills: each higher than the last, whoever asks, since
/// caches count ages in them.
#[cfg(any(test, feature = "test-support"))]
fn next_app_frame(after: u64) -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static LAST: AtomicU64 = AtomicU64::new(0);
    LAST.fetch_max(after, Ordering::Relaxed);
    LAST.fetch_add(1, Ordering::Relaxed) + 1
}

#[cfg(test)]
#[path = "render_level_tests.rs"]
pub(crate) mod level_tests;

#[cfg(test)]
pub mod tests {
    use super::*;
    use blam_sim::visibility::visibility_collection::FadeRange;
    use blam_tags::math::real_math::Aabb;

    use crate::rasterizer::rasterizer_vertex_definitions::VertexLayout;
    use crate::render::render_instance::{DrawableTags, Instance, InstanceLighting, PartChoice, PickId};
    use crate::render::render_layer_filter::Layer;
    use crate::render::render_mesh::{MeshDesc, MeshEntry, MeshId, MeshPart, PartKind};
    use crate::render::render_plain::PlainMaterial;
    use crate::render::render_stages::{ClearValues, DrawStage};
    use crate::render_methods::render_method_submit::{MaterialEntry, MaterialId};

    /// A box of `size` about the origin in the plain layout, one part.
    pub fn cube(material: MaterialId, kind: PartKind, size: f32) -> MeshEntry {
        let mut vertices: Vec<u8> = Vec::new();
        let mut indices: Vec<u32> = Vec::new();
        let h = size * 0.5;
        let faces: [([f32; 3], [f32; 3], [f32; 3]); 6] = [
            ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
            ([-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]),
            ([0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
            ([0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]),
        ];
        for (n, u, v) in faces {
            let base = (vertices.len() / 32) as u32;
            for (a, b) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                let p: [f32; 3] = std::array::from_fn(|i| (n[i] + a * u[i] + b * v[i]) * h);
                let uv = [(a + 1.0) * 0.5, (b + 1.0) * 0.5];
                for value in p.iter().chain(&n).chain(&uv) {
                    vertices.extend_from_slice(&value.to_le_bytes());
                }
            }
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
        let part = MeshPart { kind, ..MeshPart::new(0, 36, material) };
        MeshEntry { desc: MeshDesc::new(VertexLayout::plain(), vertices, indices, vec![part], Aabb { min: [-h; 3], max: [h; 3] }) }
    }

    pub fn place(mesh: u32, transform: [f32; 12], index: u32) -> Instance {
        Instance {
            mesh: MeshId(mesh),
            transform,
            lighting: InstanceLighting::None,
            cubemap: None,
            fade: FadeRange::default(),
            cluster: Some((0, (index % 7) as u16)),
            tags: DrawableTags::INSTANCE,
            pick: PickId::instance(index),
            object: None,
            parts: PartChoice::All,
            layer: Layer::Instances,
        }
    }

    pub fn material(color: [f32; 4]) -> MaterialEntry {
        MaterialEntry { passes: Arc::new(PlainMaterial::new(color)), origin: None, wants_scope_camera: false }
    }

    /// What moves no target keeps the graph of the last frame; a clear, which
    /// is in the graph, and a declared target do not.
    #[test]
    fn a_frame_has_a_new_shape_exactly_when_its_graph_can_differ() {
        let frame = |clear: f64, constant: f64, key: Option<u64>| {
            let targets = TargetSet { color: vec![TargetRef::Hdr], depth: Some(TargetRef::Depth), inputs: Vec::new() };
            let clear = Some(ClearValues { color: Some([clear; 4]), depth: Some(0.0), stencil: None });
            let stage = StageDesc { targets, clear, blend_constant: Some([constant; 4]), keep: key, ..StageDesc::draw(StageId::Albedo, DrawStage::default()) };
            FrameDesc { stages: vec![stage], ..FrameDesc::default() }
        };
        let shape = shape_of(&frame(0.0, 0.0, Some(1)));
        assert_eq!(shape, shape_of(&frame(0.0, 1.0, Some(2))), "a blend constant and another key");
        assert_ne!(shape, shape_of(&frame(0.5, 0.0, Some(1))), "a clear color");
        assert_ne!(shape, shape_of(&frame(0.0, 0.0, None)), "a stage without a key");
        let mut more = frame(0.0, 0.0, Some(1));
        more.targets.push(TargetDesc::full(TargetId::Behind, wgpu::TextureFormat::Rgba16Float));
        assert_ne!(shape, shape_of(&more), "a declared target");
    }

    /// Depth and stencil still test, and write nothing.
    #[test]
    fn a_read_only_state_writes_no_depth_and_no_stencil() {
        let mark = wgpu::StencilFaceState { compare: wgpu::CompareFunction::Equal, pass_op: wgpu::StencilOperation::Replace, ..Default::default() };
        let stencil = wgpu::StencilState { front: mark, back: mark, read_mask: 0x0f, write_mask: 0xff };
        let state = read_only_state(PassState { stencil: StencilKey::new(&stencil), ..PassState::opaque() });
        assert!(!state.depth_write);
        assert_eq!((state.stencil.state().write_mask, state.stencil.state().read_mask), (0, 0x0f));
        assert_eq!(state.stencil.state().front.compare, wgpu::CompareFunction::Equal);
        assert_eq!(read_only_state(PassState::opaque()).stencil, StencilKey::NONE);
    }
}
