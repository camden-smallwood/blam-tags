//! Ares `render/views/render_view` (`c_view`), the GPU's half: every view of
//! the app, each with its own picture, over one set of caches.
//!
//! The app keeps one [`ViewportResources`] for a device. Once an app frame it
//! says which panes there are ([`ViewportResources::begin_app_frame`]); for
//! each it draws it hands over a [`FramePacket`], which a level, an object and
//! a HUD-less test all make the same way ([`ViewportResources::prepare`]); and
//! inside its own pass it lays the picture over the pane
//! ([`ViewportResources::paint`]). What a view has to say goes back through the
//! packet's [`ViewFeedback`]. HUD views are drawn into the app's pass and have
//! entry points of their own.
//!
//! A picture is shown when it is whole
//! ([`render_view_present`](crate::render::views::render_view_present)). Until
//! then the last whole one stays, also over a resize and when another world
//! comes to the pane.
//!
//! Everything a device holds is in here. Worlds, view states and packets hold
//! nothing of it, so after a lost device a new host goes on with them.

use std::collections::{HashMap, HashSet};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError, Weak};
use std::time::{Duration, Instant};

use blam_sim::render::camera_fx_settings::Measured;
use blam_sim::render::render_view::View;
use blam_tags::math::floating_point_tools::half_to_f32;

use crate::cache::cache_budget::{Budget, Released};
use crate::cache::texture_cache::TextureCache;
use crate::cache::ResourceCaches;
use crate::interface::chud::chud_rasterizer::{HudFrame, HudRenderer, HudViewReport};
use crate::main::load_pool::{LoadPool, Request, RequestQueue, RequestSink, panic_detail};
use crate::main::screenshot::SnapshotCaps;
use crate::rasterizer::rasterizer_errors::{CreateError, create};
use crate::rasterizer::rasterizer_readback::ReadbackRing;
use crate::rasterizer::rasterizer_render_targets::{LDR_FORMAT, hdr_target_format};
use crate::rasterizer::rasterizer_states::DoneHook;
use crate::rasterizer::rasterizer_wgsl::SCREEN_TRIANGLE_WGSL;
use crate::rasterizer::{Gpu, GpuTexture};
use crate::rasterizer::PipelineCache;
use crate::render::render::{DrawCx, FrameState, FrameStats, FrameStore, ViewOutput};
use crate::render::render_debug_label_occlusion::LabelProbe;
use crate::render::render_frame_graph::{GraphCaps, GraphError, texture_bytes};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_layer_filter::LevelLayers;
use crate::render::render_record::make_target;
use crate::render::render_stages::{FrameHook, HdrFormat, HookContext, TargetRef};
use crate::render::render_target_pool::TargetPool;
use crate::render::render_visibility::VisibleLevel;
use crate::render::render_world::{LevelAssets, WorldId, WorldKind};
use crate::render::views::render_view_frame::{ExposureValue, FramePacket, OwnerId, ViewFeedback, ViewFrame, ViewId, ViewProblem, ViewReport};
use crate::render::views::render_view_present::PresentGate;
use crate::render_methods::dx9_material::CeCarryState;

#[cfg(any(test, feature = "test-support"))]
pub use crate::cache::texture_cache::{TextureAllocation, TextureAllocationReport, TextureAllocationSource};

/// What a pane is to the app in one app frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViewUse {
    /// On screen in this app frame.
    Visible,
    /// Its tab is hidden or its window minimized: the targets of its frames go
    /// at once; the last whole picture, the gate, the read-backs and what is
    /// in the caches stay. Shown again it has that picture at once, then a new
    /// one.
    Hidden,
    /// Hidden for long: what only its tab used goes from the caches too; the
    /// picture stays.
    Asleep,
}

/// How a view's picture is used: drawn into, laid over the pane, kept as the
/// last picture, read back for a snapshot, written by a hook.
const PICTURE_USAGE: wgpu::TextureUsages =
    wgpu::TextureUsages::RENDER_ATTACHMENT.union(wgpu::TextureUsages::TEXTURE_BINDING).union(wgpu::TextureUsages::COPY_SRC).union(wgpu::TextureUsages::COPY_DST);

/// What asking for everything a world can draw may take of one frame while its
/// loading card is up.
const WARM_TIME: Duration = Duration::from_millis(9);

/// What the meshes a load sends ahead may take of one app frame: they are
/// written on the app's own thread.
const MESH_TIME: Duration = Duration::from_millis(4);

/// How long the exposure must have stood still before a view that meters
/// itself counts as at rest: three of its steps of 1/60 s, for a screen may
/// draw several frames between two.
const EYE_RESTS: Duration = Duration::from_millis(50);

/// Measurements that may be on their way at once. A GPU that falls behind
/// skips some.
const MEASUREMENTS: usize = 4;

/// Still frames after which Reach's instance tests and the counts of Halo 2's
/// suns have said what they have to say: their answers take up to three.
const TESTED_FRAMES: u32 = 4;

/// Frames a view goes on asking for because the answer about its labels is
/// missing.
const LABEL_PATIENCE: u32 = 240;

/// How much more than after the last trim must be held before still views are
/// drawn once more only to say what they use.
const TRIM_STEP: u64 = 64 << 20;

struct TrimPressure {
    /// Bytes held after the last trim, or the lowest usage since.
    trimmed: u64,
    /// Budget at the last pressure check.
    budget: u64,
    /// The still views were asked to draw once so they could mark their use.
    nudged: bool,
}

#[derive(Debug, PartialEq, Eq)]
enum TrimAction {
    Trim,
    Nudge,
    Wait,
}

impl TrimPressure {
    /// Notice a cut before stationary panes decide whether to draw. The
    /// following end-of-frame check consumes the request even if still over.
    fn nudge_for_budget_cut(&mut self, held: u64, budget: u64) -> bool {
        if budget >= self.budget || held <= budget {
            return false;
        }
        self.budget = budget;
        !std::mem::replace(&mut self.nudged, true)
    }

    fn action(&mut self, held: u64, budget: u64, drawn: bool) -> TrimAction {
        let reduced = budget < std::mem::replace(&mut self.budget, budget);
        self.trimmed = self.trimmed.min(held);
        let over = held > budget;
        if drawn || (over && self.nudged) {
            self.nudged = false;
            return TrimAction::Trim;
        }
        self.nudged = over && (reduced || held >= self.trimmed.saturating_add(TRIM_STEP));
        if self.nudged { TrimAction::Nudge } else { TrimAction::Wait }
    }
}

/// Exact tombstones: one mask for each occupied block of owner IDs. Gaps are
/// left clear because this viewport need not see every ID, or see them in order.
#[derive(Default)]
struct ReleasedOwners {
    blocks: HashMap<u64, u64>,
}

impl ReleasedOwners {
    fn block_and_bit(OwnerId(id): OwnerId) -> (u64, u64) {
        let width = u64::from(u64::BITS);
        (id / width, 1u64 << (id % width))
    }

    fn insert(&mut self, owner: OwnerId) {
        let (block, bit) = Self::block_and_bit(owner);
        *self.blocks.entry(block).or_default() |= bit;
    }

    fn contains(&self, owner: OwnerId) -> bool {
        let (block, bit) = Self::block_and_bit(owner);
        self.blocks.get(&block).is_some_and(|mask| mask & bit != 0)
    }
}

/// All GPU state of the previews, kept by the app beside its painter.
pub struct ViewportResources {
    gpu: Gpu,
    caches: ResourceCaches,
    targets: TargetPool,
    pool: LoadPool,
    /// Lays pictures over panes; or why it could not be made: then nothing is
    /// drawn at all and the app says why.
    blit: Result<Blit, String>,
    views: Vec<HostedView>,
    /// Made with the first HUD view.
    hud: Option<HudRenderer>,
    hud_panes: Vec<HudPane>,
    /// Closed tabs, noted from any thread.
    released: Arc<Mutex<Vec<OwnerId>>>,
    /// Closed tabs whose packets or loads may still arrive.
    gone: ReleasedOwners,
    /// Tabs of which nothing is in the caches because all their panes sleep.
    asleep: HashSet<OwnerId>,
    sink: RequestSink,
    requests: RequestQueue,
    hook: Option<DoneHook>,
    app_frame: u64,
    begun: bool,
    measure: bool,
    /// Goes up when memory may have come free.
    freed: u64,
    pressure: TrimPressure,
    snapshot_targets: u64,
    snapshot_buffers: u64,
}

/// A HUD view and its use, for the same hiding and sleeping as the others.
struct HudPane {
    id: ViewId,
    owner: Option<OwnerId>,
    seen: ViewUse,
    drawn: u64,
}

/// What a second try for memory depends on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Memory {
    budget: Budget,
    freed: u64,
}

/// A point-in-time estimate of GPU cache storage, excluding driver overhead.
/// Reclaimable entries are eligible at this instant; a later pane in the same
/// app frame can still claim them. Pooled targets are a subset of targets.
#[cfg(any(test, feature = "test-support"))]
#[derive(Debug, Default)]
pub struct Residency {
    #[cfg(feature = "test-support")]
    pub compiler_work: [u64; 4],
    /// Redraw destinations, separate from the displayed and handoff images.
    pub spare_picture_bytes: u64,
    pub compiler_tables: [usize; 3],
    pub modules: usize,
    pub module_source_bytes: usize,
    pub held: crate::cache::HeldBytes,
    pub budget: u64,
    pub pooled_targets: u64,
    pub textures: usize,
    pub textures_reclaimable: u64,
    pub textures_evicted_bytes: u64,
    pub textures_inserted: u64,
    pub textures_pending: usize,
    pub geometry_buffers: usize,
    pub geometry_reclaimable: u64,
    pub geometry_created: u64,
    pub meshes_queued: usize,
    pub pipelines: usize,
    pub pipelines_pending: usize,
    pub views: usize,
}

/// One app-frame sample. Geometry and worker fields are breakdowns of
/// existing allocations and reservations; do not add them all together.
#[cfg(feature = "test-support")]
pub struct FramePressure {
    pub frame: u64,
    pub residency: Residency,
    pub idle_scratch: u64,
    pub bound_only: u64,
    pub geometry: [u64; 4],
    pub lanes: [[u64; 2]; 6],
    pub heaps: [[u64; 3]; 4],
    pub other: [u64; 4],
    pub ranges: crate::cache::geometry_cache::RangePressure,
    pub workers: [u64; 10],
}

impl ViewportResources {
    #[cfg(feature = "test-support")]
    pub fn frame_pressure(&self) -> FramePressure {
        let images = self.views.iter().flat_map(|view| view.store.bound_images());
        let mut lanes = [[0; 2]; 6];
        let mut heaps = [[0; 3]; 4];
        let mut other = [0; 4];
        for view in &self.views {
            let (ring, draws, extras) = view.store.buffer_pressure();
            for (total, value) in lanes.iter_mut().flatten().zip(ring.into_iter().flatten())
                .chain(heaps.iter_mut().flatten().zip(draws.into_iter().flatten()))
                .chain(other.iter_mut().zip(extras))
            {
                *total += value;
            }
        }
        FramePressure {
            frame: self.app_frame,
            residency: self.residency(),
            idle_scratch: self.targets.idle_scratch_bytes(),
            bound_only: self.caches.textures.bound_only_bytes(images),
            geometry: self.caches.meshes.pressure(),
            lanes,
            heaps,
            other,
            ranges: self.caches.meshes.range_pressure(),
            workers: self.caches.textures.pressure(),
        }
    }

    /// Fixed test limit, including targets. Normal eviction and protection
    /// of resources being drawn are unchanged.
    #[cfg(any(test, feature = "test-support"))]
    pub fn fix_budget(&mut self, bytes: u64) {
        self.caches.fix_budget(bytes);
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn residency(&self) -> Residency {
        let (modules, module_source_bytes) = self.caches.pipelines.module_stats();
        let (targets, buffers) = self.frame_bytes();
        let (textures, textures_reclaimable, textures_evicted_bytes, textures_inserted) = self.caches.textures.residency();
        let (geometry_buffers, geometry_reclaimable, geometry_created) = self.caches.meshes.residency();
        Residency {
            #[cfg(feature = "test-support")]
            compiler_work: self.caches.pipelines.worker_timings(),
            spare_picture_bytes: self.views.iter().filter_map(|v| v.spare.as_ref()).map(Picture::bytes).sum(),
            compiler_tables: self.caches.pipelines.layout_stats(),
            modules, module_source_bytes,
            held: crate::cache::HeldBytes { targets, buffers, ..self.caches.held() },
            budget: self.caches.budget.limit_bytes,
            pooled_targets: self.targets.held_bytes(),
            textures, textures_reclaimable, textures_evicted_bytes, textures_inserted,
            textures_pending: self.caches.textures.pending(),
            geometry_buffers, geometry_reclaimable, geometry_created,
            meshes_queued: self.requests.pending_meshes(),
            pipelines: self.caches.pipelines.len(),
            pipelines_pending: self.caches.pipelines.pending(),
            views: self.views.len(),
        }
    }

    /// Separate the cost of reusable compiler objects from linked pipelines.
    #[cfg(any(test, feature = "test-support"))]
    pub fn trim_modules(&self) {
        drop(self.caches.pipelines.take_ready_modules());
    }

    /// The last preview has closed. Compiled modules can hold considerably
    /// more than the source text; keep the translations and pipeline recipes
    /// for reopening, but release the intermediate compiler objects.
    pub fn retire_idle_modules(&self) -> bool {
        if self.views.is_empty() && self.hud_panes.is_empty() {
            if self.caches.pipelines.pending() != 0 {
                return false;
            }
            drop_off_thread(self.caches.pipelines.take_idle_compiler_state());
        }
        true
    }

    /// Report up to `top` settled texture allocations in descending logical
    /// byte order. Shared backing counts once across keys, views and panes.
    /// Does not inspect render targets, built-in zeros, worker results awaiting
    /// insertion, or driver staging. Takes a read-only snapshot on demand.
    #[cfg(any(test, feature = "test-support"))]
    pub fn texture_allocations(&self, top: usize) -> TextureAllocationReport {
        self.caches.textures.texture_allocations(top)
    }

    /// `target_format`: that of the pass [`Self::paint`] draws into. Never
    /// panics: what wgpu refuses is in [`Self::failure`].
    pub fn new(gpu: &Gpu, target_format: wgpu::TextureFormat) -> Self {
        Self::with_texture_workers(gpu, target_format, PipelineCache::threads())
    }

    /// Use `threads` texture decoders from construction (`0` decodes on the
    /// caller). Pipeline workers keep their usual count.
    pub fn with_texture_workers(gpu: &Gpu, target_format: wgpu::TextureFormat, threads: usize) -> Self {
        let (sink, requests) = RequestSink::channel();
        let budget = Budget::of(gpu);
        Self {
            gpu: gpu.clone(),
            caches: ResourceCaches::with_texture_workers(gpu, budget, threads),
            targets: TargetPool::new(),
            pool: LoadPool::for_app(),
            blit: create(gpu, || catch_unwind(AssertUnwindSafe(|| Blit::new(gpu, target_format))))
                .map_err(|error| error.to_string())
                .and_then(|blit| blit.map_err(|panic| panic_detail(&*panic).to_owned())),
            views: Vec::new(),
            hud: None,
            hud_panes: Vec::new(),
            released: Arc::default(),
            gone: ReleasedOwners::default(),
            asleep: HashSet::new(),
            sink,
            requests,
            hook: None,
            app_frame: 0,
            begun: false,
            measure: false,
            freed: 0,
            pressure: TrimPressure { trimmed: 0, budget: budget.limit_bytes, nudged: false },
            snapshot_targets: 0,
            snapshot_buffers: 0,
        }
    }

    /// Once per app frame, before the first [`Self::prepare`], also when no
    /// preview is on screen. `app_frame` is one count for all windows, never a
    /// window's own: two windows with counts of their own would each let go of
    /// what the other draws with. A view that is not listed is let go of.
    ///
    /// Also ends the app frame before: ages what is kept, brings the caches
    /// down to the budget once for all views, takes what the GPU has answered
    /// and what running loads have sent ahead.
    pub fn begin_app_frame(&mut self, app_frame: u64, views: &[(ViewId, ViewUse)]) {
        if self.begun {
            if self.app_frame == app_frame {
                return;
            }
            self.end_app_frame();
        }
        self.begun = true;
        self.snapshot_targets = 0;
        self.snapshot_buffers = 0;
        let released = std::mem::take(&mut *self.released.lock().unwrap_or_else(PoisonError::into_inner));
        for owner in released {
            self.release_owner(owner);
        }
        self.app_frame = app_frame;
        self.follow_panes(views);
        self.put_to_sleep();

        self.targets.begin_app_frame(app_frame);
        self.caches.begin_app_frame(app_frame);
        self.caches.textures.upload_finished(&self.gpu);
        self.take_requests();
        for view in &mut self.views {
            view.store.begin_app_frame(app_frame);
            view.collect(&self.gpu);
            // Another pane can keep driving the device while this pane
            // only paints its last complete image. Age its unused redraw
            // destination with the scratch pool, never the image on screen.
            if view.last.whole && view.gate.shown()
                && app_frame.saturating_sub(view.last.app_frame) > crate::render::render_target_pool::AGE
            {
                view.spare = None;
            }
        }
        let budget = self.caches.budget.limit_bytes;
        if budget < self.pressure.budget {
            let (targets, buffers) = self.frame_bytes();
            let held = crate::cache::HeldBytes { targets, buffers, ..self.caches.held() };
            if self.pressure.nudge_for_budget_cut(held.total(), budget) {
                self.nudge_still_views();
            }
        }
    }

    /// Brings the caches down to the budget. What no view used in this app
    /// frame may go, so it has to be one in which every view on screen was
    /// drawn. The app does not draw a still view: when memory runs over
    /// meanwhile, those are asked for one frame first.
    fn end_app_frame(&mut self) {
        let now = self.app_frame;
        let (targets, buffers) = self.frame_bytes();
        let mut held = self.caches.held();
        held.targets = targets;
        held.buffers = buffers;
        let budget = self.caches.budget.limit_bytes;
        let excess = held.total().saturating_sub(budget);
        if excess > 0 {
            let views = &self.views;
            held.targets -= self.targets.reclaim_idle(excess, |id| {
                views.iter().any(|view| view.id == id && view.seen == ViewUse::Visible && view.last.app_frame != now)
            });
        }
        self.caches.note_frame_bytes(held.targets, buffers);
        let drawn = self.views.iter().all(|view| view.seen != ViewUse::Visible || view.last.app_frame == now)
            && self.hud_panes.iter().all(|pane| pane.seen != ViewUse::Visible || pane.drawn == now);
        match self.pressure.action(held.total(), budget, drawn) {
            TrimAction::Trim => {
                self.caches.trim();
                self.pressure.trimmed = self.caches.held().total();
            }
            TrimAction::Nudge => self.nudge_still_views(),
            TrimAction::Wait => {}
        }
    }

    fn nudge_still_views(&self) {
        for view in self.views.iter().filter(|view| view.seen == ViewUse::Visible && !view.gave_up()) {
            view.feedback.write(|report| report.wants_frame = true);
        }
        self.wake();
    }

    fn frame_bytes(&self) -> (u64, u64) {
        let mut targets = self.targets.held_bytes() + self.snapshot_targets;
        let mut buffers = self.snapshot_buffers + self.hud.as_ref().map_or(0, HudRenderer::buffer_bytes);
        for view in &self.views {
            let (view_targets, view_buffers) = view.frame_bytes();
            targets += view_targets;
            buffers += view_buffers;
        }
        (targets, buffers)
    }

    /// Notes what the panes are now, and takes from each what it no longer
    /// needs.
    fn follow_panes(&mut self, listed: &[(ViewId, ViewUse)]) {
        let use_of = |id: ViewId| listed.iter().find(|(pane, _)| *pane == id).map(|(_, seen)| *seen);
        let gone: Vec<HostedView> = self.views.extract_if(.., |view| use_of(view.id).is_none()).collect();
        self.let_go(gone);
        for view in &mut self.views {
            let Some(seen) = use_of(view.id) else { continue };
            let before = std::mem::replace(&mut view.seen, seen);
            if before == ViewUse::Visible && seen != ViewUse::Visible {
                self.targets.release_view(view.id);
                drop_off_thread(view.start_store(self.measure));
                view.spare = None;
                if !view.gate.shown() {
                    view.picture = None;
                }
                self.freed += 1;
            } else if before != ViewUse::Visible && seen == ViewUse::Visible && !view.gave_up() {
                view.feedback.write(|report| report.wants_frame = true);
            }
        }

        let Self { hud, hud_panes, .. } = self;
        hud_panes.retain_mut(|pane| {
            let seen = use_of(pane.id);
            let before = std::mem::replace(&mut pane.seen, seen.unwrap_or(ViewUse::Hidden));
            if before == ViewUse::Visible
                && pane.seen != ViewUse::Visible
                && let Some(hud) = hud
            {
                hud.forget_view(pane.id);
            }
            seen.is_some()
        });
    }

    fn let_go(&mut self, gone: Vec<HostedView>) {
        if gone.is_empty() {
            return;
        }
        for view in &gone {
            self.targets.release_view(view.id);
        }
        self.freed += 1;
        drop_off_thread(gone);
    }

    /// The tabs that have panes, in one order for every run, and whether all
    /// panes of each are one of `uses`.
    fn owners_all(&self, uses: &[ViewUse]) -> Vec<(OwnerId, bool)> {
        let worlds = self.views.iter().map(|view| (view.owner, view.seen));
        let huds = self.hud_panes.iter().filter_map(|pane| Some((pane.owner?, pane.seen)));
        let mut owners: Vec<(OwnerId, bool)> = Vec::new();
        for (owner, seen) in worlds.chain(huds) {
            let fits = uses.contains(&seen);
            match owners.iter_mut().find(|(known, _)| *known == owner) {
                Some((_, all)) => *all &= fits,
                None => owners.push((owner, fits)),
            }
        }
        owners
    }

    /// Takes out of the caches what only tabs use of which every pane sleeps.
    fn put_to_sleep(&mut self) {
        for (owner, sleeps) in self.owners_all(&[ViewUse::Asleep]) {
            if !sleeps {
                self.asleep.remove(&owner);
            } else if self.asleep.insert(owner) {
                self.caches.release(owner);
                self.requests.discard_meshes(Some(owner));
                self.freed += 1;
            }
        }
    }

    /// Asks the caches for what running loads have sent.
    fn take_requests(&mut self) {
        let mut started = None;
        let mut exhausted = false;
        for (owner, request) in self.requests.take() {
            if self.gone.contains(owner) || self.asleep.contains(&owner) {
                continue;
            }
            self.caches.set_owner(Some(owner));
            match request {
                Request::Texture { texture, kind } => {
                    self.caches.textures.hint(&texture, kind);
                }
                Request::Stage(stage) => self.caches.pipelines.stage_arrived(&stage),
                Request::Mesh(mesh) => {
                    let first = started.get_or_insert_with(Instant::now);
                    if matches!(self.caches.warm_mesh(&mesh, false), Err(CreateError::OutOfMemory)) {
                        exhausted = true;
                        break;
                    }
                    if first.elapsed() >= MESH_TIME {
                        break;
                    }
                }
            }
        }
        self.caches.set_owner(None);
        if exhausted {
            self.requests.discard_meshes(None);
        }
        if self.requests.pending_meshes() > 0 {
            self.wake();
        }
    }

    fn wake(&self) {
        if let Some(hook) = &self.hook {
            hook();
        }
    }

    /// Draws one view into its own picture. Its commands are submitted here:
    /// `encoder` is the painter's and takes those of all panes, and the
    /// textures behind a view's targets are the next view's too.
    ///
    /// Returns at once for a frame it has already drawn. Never panics and never
    /// waits: what goes wrong is in the packet's feedback as a [`ViewProblem`]
    /// and stops only that world in that view. The picture shown before stays
    /// until the new one is whole.
    pub fn prepare(&mut self, packet: &FramePacket, _encoder: &mut wgpu::CommandEncoder) {
        if self.gone.contains(packet.owner) {
            return;
        }
        if let Err(why) = &self.blit {
            let why = why.clone();
            packet.feedback.write(|report| {
                report.world = Some(packet.frame.world);
                report.problem = Some(ViewProblem::Fatal(why));
                report.wants_frame = false;
            });
            return;
        }
        let size = picture_size(&self.gpu, packet.frame.view.size);
        self.caches.set_owner(Some(packet.owner));
        let drawn = catch_unwind(AssertUnwindSafe(|| {
            let at = self.open(packet);
            let memory = self.memory();
            if self.views[at].takes(packet, size, self.app_frame, memory, self.pressure.nudged) {
                let mut tried = self.try_frame(at, packet, size);
                if matches!(tried, Tried::NoMemory(_)) {
                    self.free_memory(at);
                    tried = self.try_frame(at, packet, size);
                }
                self.conclude(at, packet, size, tried);
            }
        }));
        self.caches.set_owner(None);
        if let Err(panic) = drawn {
            let tried = Tried::Refused(format!("preparing the preview crashed: {}", panic_detail(&*panic)));
            if let Some(at) = self.views.iter().position(|view| view.id == packet.view) {
                self.conclude(at, packet, size, tried);
            } else if let Tried::Refused(why) = tried {
                packet.feedback.write(|report| {
                    report.world = Some(packet.frame.world);
                    report.problem = Some(ViewProblem::Fatal(why));
                    report.wants_frame = false;
                });
            }
        }
    }

    fn memory(&self) -> Memory {
        Memory { budget: self.caches.budget, freed: self.freed }
    }

    /// The view of `packet`, ready for its world; where it stands in the list.
    fn open(&mut self, packet: &FramePacket) -> usize {
        self.asleep.remove(&packet.owner);
        let at = self.views.iter().position(|view| view.id == packet.view).unwrap_or_else(|| {
            self.views.push(HostedView::new(packet));
            self.views.len() - 1
        });
        let view = &mut self.views[at];
        view.owner = packet.owner;
        view.seen = ViewUse::Visible;
        if view.world != Some(packet.frame.world) || !Arc::ptr_eq(&view.feedback, &packet.feedback) {
            // The world before gives its targets back now, not when the new one
            // is shown: two large levels may not fit side by side.
            self.targets.release_view(packet.view);
            drop_off_thread(view.start_store(self.measure));
            if view.world.is_some() {
                self.freed += 1;
            }
            let (held, pending) = self.caches.pipelines.held_and_pending();
            view.begin(packet, held, pending);
            view.store.begin_app_frame(self.app_frame);
        }
        at
    }

    /// One try at the frame, in which nothing gets past this call: no panic and
    /// no error of wgpu.
    fn try_frame(&mut self, at: usize, packet: &FramePacket, size: [u32; 2]) -> Tried {
        let Self { gpu, caches, targets, pool, blit, views, .. } = self;
        let blit = match blit {
            Ok(blit) => &*blit,
            Err(why) => return Tried::Refused(why.clone()),
        };
        let (gpu, view) = (&*gpu, &mut views[at]);
        let mut cx = DrawCx { gpu, caches, targets, pool };
        let mut encoders = Vec::new();
        let drawn = create(gpu, || catch_unwind(AssertUnwindSafe(|| view.record(&mut cx, blit, packet, size, &mut encoders))));
        match drawn {
            Ok(Ok(Tried::Whole(stats))) => match view.store.submit(gpu, pool, encoders) {
                Ok(()) => Tried::Whole(stats),
                Err(CreateError::OutOfMemory) => Tried::NoMemory("the frame submission".to_owned()),
                Err(CreateError::Invalid(why)) => Tried::Refused(why),
            },
            Ok(Ok(tried)) => tried,
            Ok(Err(panic)) => Tried::Refused(format!("drawing it crashed: {}", panic_detail(&*panic))),
            Err(CreateError::OutOfMemory) => Tried::NoMemory("the frame".to_owned()),
            Err(error @ CreateError::Invalid(_)) => Tried::Refused(error.to_string()),
        }
    }

    /// Out of memory: what is out of sight goes first, then whatever no view
    /// has used in this app frame.
    fn free_memory(&mut self, at: usize) {
        let view = &mut self.views[at];
        // The next attempt must try the real picture. Starting a new
        // all-world warm pass here would re-request what we just reclaimed.
        view.skip_warm = true;
        drop(self.caches.pipelines.take_ready_modules());
        self.targets.release_view(view.id);
        drop(view.start_store(self.measure));
        view.spare = None;
        view.store.begin_app_frame(self.app_frame);
        for (owner, hidden) in self.owners_all(&[ViewUse::Hidden, ViewUse::Asleep]) {
            if hidden {
                self.caches.release(owner);
            }
        }
        self.caches.free_for_retry();
    }

    /// Notes what became of a frame, for the view and for the app.
    fn conclude(&mut self, at: usize, packet: &FramePacket, size: [u32; 2], tried: Tried) {
        let (memory, app_frame) = (self.memory(), self.app_frame);
        let view = &mut self.views[at];
        // Gate counts freeze at first display. Avoid walking the pipeline
        // cache under the workers' lock on every subsequent camera frame.
        let (pending, decoding) = if view.gate.shown() {
            (0, 0)
        } else {
            let (held, pending) = self.caches.pipelines.held_and_pending();
            view.gate.note_shaders(held, pending);
            (pending, self.caches.textures.pending())
        };
        let settled = packet.frame.exposure.settled && !packet.frame.waits_for_flares();
        view.last = LastFrame { frame: Arc::downgrade(&packet.frame), app_frame, whole: matches!(tried, Tried::Whole(_)) };
        match tried {
            Tried::Warming => {
                view.gate.note(&FrameStats::default(), false, settled, pending, decoding);
                view.report(|report| {
                    goes_on(report);
                    report.wants_frame = true;
                });
            }
            Tried::Waiting(stats) => {
                view.short = None;
                view.gate.note(&stats, true, settled, pending, decoding);
                view.report(|report| {
                    goes_on(report);
                    report.stats = stats;
                    report.wants_frame = true;
                });
            }
            Tried::Whole(stats) => {
                view.short = None;
                std::mem::swap(&mut view.picture, &mut view.spare);
                if let Some(picture) = &mut view.picture {
                    picture.whole = true;
                }
                view.gate.note(&stats, true, settled, pending, decoding);
                if view.gate.shown() {
                    if packet.warm.is_some() {
                        self.caches.textures.opening_shown();
                    }
                    view.held = None;
                }
                if view.spare.as_ref().is_some_and(|spare| spare.size() != size) {
                    view.spare = None;
                }
                let wants_frame = view.is_restless(&packet.frame);
                view.report(|report| {
                    report.problem = left_out(&stats);
                    report.stats = stats;
                    report.wants_frame = wants_frame;
                });
            }
            Tried::NoMemory(what) => {
                let gave_up = view.short.as_ref().is_some_and(|short| short.app_frame < app_frame && short.size == size && short.memory == memory);
                view.short = Some(Short { app_frame, size, memory, gave_up });
                view.report(|report| {
                    if gave_up {
                        report.problem = Some(ViewProblem::OutOfMemory(format!("the graphics device has no memory left for {what}")));
                    }
                    report.wants_frame = !gave_up;
                });
            }
            Tried::Refused(why) => {
                // Whatever the frame left half done goes with it.
                self.targets.release_view(view.id);
                drop_off_thread(view.start_store(self.measure));
                view.spare = None;
                view.stopped = Some(Stopped { size, assets: Arc::downgrade(&packet.assets) });
                view.report(|report| {
                    report.problem = Some(ViewProblem::Fatal(why));
                    report.wants_frame = false;
                });
            }
        }
    }

    /// Lays the view's picture over the viewport of `render_pass`, pixel for
    /// pixel where the two are one size; stretched for the moments in which a
    /// pane has a size that no frame was made for yet.
    pub fn paint(&self, view: ViewId, render_pass: &mut wgpu::RenderPass<'static>) {
        let Ok(blit) = &self.blit else { return };
        let Some(picture) = self.shown(view) else { return };
        let _ = catch_unwind(AssertUnwindSafe(|| {
            render_pass.set_pipeline(&blit.pipeline);
            render_pass.set_bind_group(0, &picture.group, &[]);
            render_pass.draw(0..3, 0..1);
        }));
    }

    /// Whether [`Self::paint`] shows anything; else the app paints its loading
    /// card.
    pub fn has_picture(&self, view: ViewId) -> bool {
        self.blit.is_ok() && self.shown(view).is_some()
    }

    fn shown(&self, view: ViewId) -> Option<&Picture> {
        self.views.iter().find(|known| known.id == view)?.shown()
    }

    /// Prepares a HUD view's frame, which [`Self::paint_hud`] then draws inside
    /// the app's pass. What of it could not be made, each said once.
    pub fn prepare_hud(&mut self, frame: &HudFrame<'_>) -> Vec<String> {
        let (id, owner) = (frame.view, frame.owner);
        if owner.is_some_and(|owner| self.gone.contains(owner)) {
            return Vec::new();
        }
        let at = self.hud_panes.iter().position(|pane| pane.id == id).unwrap_or_else(|| {
            self.hud_panes.push(HudPane { id, owner, seen: ViewUse::Visible, drawn: 0 });
            self.hud_panes.len() - 1
        });
        self.hud_panes[at] = HudPane { id, owner, seen: ViewUse::Visible, drawn: self.app_frame };
        if let Some(owner) = owner {
            self.asleep.remove(&owner);
        }
        self.caches.set_owner(owner);
        let prepared = create(&self.gpu, || catch_unwind(AssertUnwindSafe(|| {
            let hud = self.hud.get_or_insert_with(|| HudRenderer::new(&self.gpu));
            hud.prepare(&self.gpu, &mut self.caches, frame);
            hud.take_notes()
        })));
        self.caches.set_owner(None);
        match prepared {
            Ok(Ok(notes)) => notes,
            Ok(Err(panic)) => vec![format!("drawing the HUD crashed: {}", panic_detail(&*panic))],
            Err(error) => vec![error.to_string()],
        }
    }

    /// Draws the HUD view, last prepared, into `render_pass`.
    pub fn paint_hud(&self, view: ViewId, render_pass: &mut wgpu::RenderPass<'_>) {
        if let Some(hud) = &self.hud {
            let _ = catch_unwind(AssertUnwindSafe(|| hud.paint(view, render_pass)));
        }
    }

    /// What was drawn for the HUD view in the app's frame `frame`.
    pub fn hud_view_report(&self, view: ViewId, frame: u64) -> Option<&HudViewReport> {
        self.hud.as_ref()?.report(view, frame)
    }

    /// Lets go of the buffers of a HUD view the app no longer draws. What it
    /// drew with stays in the caches until its tab goes, so it comes back whole
    /// on its first frame.
    pub fn forget_hud_view(&mut self, view: ViewId) {
        if let Some(hud) = &mut self.hud {
            hud.forget_view(view);
        }
        self.hud_panes.retain(|pane| pane.id != view);
    }

    /// Where a closed tab may be noted from any thread. It is let go of at the
    /// next [`Self::begin_app_frame`].
    pub fn release_queue(&self) -> Arc<Mutex<Vec<OwnerId>>> {
        Arc::clone(&self.released)
    }

    /// Lets go of what tab `owner` alone held: its views, and the textures,
    /// meshes and pipelines only it drew with. What its loads still send is
    /// thrown away.
    pub fn release_owner(&mut self, owner: OwnerId) -> Option<Released> {
        let gone: Vec<HostedView> = self.views.extract_if(.., |view| view.owner == owner).collect();
        self.let_go(gone);
        if let Some(hud) = &mut self.hud {
            hud.release(owner);
        }
        self.hud_panes.retain(|pane| pane.owner != Some(owner));
        self.requests.discard_meshes(Some(owner));
        self.asleep.remove(&owner);
        self.gone.insert(owner);
        self.freed += 1;
        Some(self.caches.release(owner))
    }

    /// Why nothing can be drawn at all: wgpu refused the pipeline that lays a
    /// picture over a pane.
    pub fn failure(&self) -> Option<&str> {
        self.blit.as_ref().err().map(String::as_str)
    }

    /// Decode textures on `threads` workers. A frame waits for its textures as
    /// it waits for its pipelines. Before the first view: what is decoded is
    /// asked for again.
    pub fn decode_textures_on_workers(&mut self, threads: usize) {
        self.caches.textures = TextureCache::new(&self.gpu, threads);
        if let Some(hook) = &self.hook {
            self.caches.textures.on_done(Arc::clone(hook));
        }
    }

    /// `hook` asks the app for a frame. It is called when a pipeline or a
    /// texture has landed, and when something sent ahead waits for the next app
    /// frame. For what is read back from the GPU a view says itself that it
    /// wants another frame (`ViewReport::wants_frame`): nothing arrives unless
    /// someone asks.
    pub fn repaint_on_pipelines(&mut self, hook: DoneHook) {
        self.caches.pipelines.on_done(Arc::clone(&hook));
        self.caches.textures.on_done(Arc::clone(&hook));
        self.hook = Some(hook);
    }

    /// Where a load running on a worker sends its textures, meshes and shader
    /// stages, so that the GPU's part starts before the load ends.
    pub fn request_sink(&self, owner: OwnerId) -> RequestSink {
        self.sink.owned_by(owner)
    }

    /// Keep the list of the pipelines drawn with in `folder`, a folder of the
    /// app's own data and never a kit: the next run builds them while a level
    /// still loads. Once, before the first load.
    pub fn keep_pipelines_in(&self, folder: &Path) {
        self.caches.pipelines.keep_list_in(folder);
    }

    pub fn hdr_format(gpu: &Gpu, wanted: HdrFormat) -> wgpu::TextureFormat {
        hdr_target_format(gpu, wanted)
    }

    /// Largest texture side for a snapshot's output controls. A snapshot can
    /// render its picture in smaller tiles even when the whole picture fits.
    pub fn snapshot_max_side(&self) -> u32 {
        self.gpu.limits.max_texture_dimension_2d
    }

    /// The same device and formats the live view draws with, and the room its
    /// current budget leaves for a snapshot. Cached meshes and textures can
    /// be evicted; the live frame surfaces and buffers cannot.
    pub fn snapshot_caps(&self, hdr: HdrFormat) -> SnapshotCaps {
        let (targets, buffers) = self.frame_bytes();
        SnapshotCaps {
            graph: GraphCaps::of(&self.gpu, Self::hdr_format(&self.gpu, hdr), [1; 2]),
            device: self.gpu.id,
            max_texture_side: self.snapshot_max_side(),
            max_buffer_bytes: self.gpu.limits.max_buffer_size,
            tile_bytes: self.caches.budget.limit_bytes.saturating_sub(targets.saturating_add(buffers)),
        }
    }

    /// Measure the GPU time of every stage from the next frame on
    /// (`FrameStats::stages`).
    pub fn measure_stages(&mut self, on: bool) {
        self.measure = on;
        for view in &mut self.views {
            view.store.measure_stages(on);
        }
    }

    /// What a snapshot draws with beside its own targets.
    /// What the shown picture of `world` left on Halo CE's device.
    pub(crate) fn ce_carry(&self, world: WorldId) -> CeCarryState {
        self.views.iter().find(|view| view.world == Some(world)).map(|view| view.store.ce_carry()).unwrap_or_default()
    }

    pub(crate) fn lend(&mut self) -> Lent<'_> {
        Lent {
            gpu: &self.gpu, caches: &mut self.caches, pool: &self.pool, app_frame: self.app_frame,
            snapshot_targets: &mut self.snapshot_targets, snapshot_buffers: &mut self.snapshot_buffers,
        }
    }
}

/// The host's device, caches and threads, for as long as someone else draws.
pub(crate) struct Lent<'a> {
    pub gpu: &'a Gpu,
    pub caches: &'a mut ResourceCaches,
    pub pool: &'a LoadPool,
    pub app_frame: u64,
    pub snapshot_targets: &'a mut u64,
    pub snapshot_buffers: &'a mut u64,
}

/// Drops what a view kept on a thread of its own: the bind groups of a large
/// level alone take longer than a frame may.
fn drop_off_thread<T: Send + 'static>(old: T) {
    let thread = std::thread::Builder::new().name("preview release".to_owned());
    // Without a thread it is dropped here, with the closure that holds it.
    drop(thread.spawn(move || drop(old)));
}

/// The size of the picture for a view of `size` pixels: what the device can
/// make.
fn picture_size(gpu: &Gpu, size: [u32; 2]) -> [u32; 2] {
    size.map(|side| side.clamp(1, gpu.limits.max_texture_dimension_2d))
}

/// A frame goes on after all: what had stopped the view is over.
fn goes_on(report: &mut ViewReport) {
    if matches!(report.problem, Some(ViewProblem::Fatal(_) | ViewProblem::OutOfMemory(_))) {
        report.problem = None;
    }
}

/// What a whole frame was drawn without.
fn left_out(stats: &FrameStats) -> Option<ViewProblem> {
    let mut parts = Vec::new();
    if stats.pipelines_failed > 0 {
        parts.push(format!("{} draws cannot be drawn", stats.pipelines_failed));
    }
    parts.extend(stats.errors.iter().cloned());
    (!parts.is_empty()).then(|| ViewProblem::Partial(parts.join("; ")))
}

pub(crate) fn graph_errors(errors: &[GraphError]) -> String {
    let lines = errors.iter().map(|GraphError { stage, target, what }| {
        let stage = stage.map_or("frame", StageId::name);
        match target {
            Some(target) => format!("{stage}, {target:?}: {what}"),
            None => format!("{stage}: {what}"),
        }
    });
    lines.collect::<Vec<_>>().join("; ")
}

/// What the exposure surface says, whose first channel is the logarithm of how
/// bright the picture is. `None`: not a number.
pub(crate) fn metered(format: wgpu::TextureFormat, texel: &[u8]) -> Option<f32> {
    use wgpu::TextureFormat as F;
    let value = match format {
        F::R16Float | F::Rg16Float | F::Rgba16Float => half_to_f32(u16::from_le_bytes(*texel.first_chunk()?)),
        F::R32Float | F::Rg32Float | F::Rgba32Float => f32::from_le_bytes(*texel.first_chunk()?),
        _ => return None,
    };
    value.is_finite().then_some(value)
}

// ---------------------------------------------------------------- one view

/// What became of one try at a frame.
enum Tried {
    /// Not everything the world can draw is there yet: nothing was drawn.
    Warming,
    /// Something this frame draws is not there yet: nothing was drawn.
    Waiting(FrameStats),
    Whole(FrameStats),
    /// What found no memory.
    NoMemory(String),
    Refused(String),
}

/// A finished or a coming picture of a view.
struct Picture {
    texture: GpuTexture,
    group: wgpu::BindGroup,
    /// It holds a whole frame of the view's world.
    whole: bool,
}

impl Picture {
    fn size(&self) -> [u32; 2] {
        [self.texture.size[0], self.texture.size[1]]
    }

    fn bytes(&self) -> u64 {
        texture_bytes(self.texture.format, self.size())
    }
}

/// The last frame that was tried.
struct LastFrame {
    /// Only compared, as an address. Holding it keeps the address from being
    /// used again.
    frame: Weak<ViewFrame>,
    app_frame: u64,
    whole: bool,
}

/// The world cannot be drawn in this size: not tried again until one of the two
/// is another.
struct Stopped {
    size: [u32; 2],
    assets: Weak<LevelAssets>,
}

/// The device had no memory for the view.
struct Short {
    app_frame: u64,
    size: [u32; 2],
    memory: Memory,
    /// Two app frames in a row, each tried twice: not tried again until the
    /// size, the budget or what others hold has changed.
    gave_up: bool,
}

/// One measurement on its way from the GPU.
struct Reading {
    /// Of the frame that was measured: another world has another one, and
    /// never hears of this.
    feedback: Arc<ViewFeedback>,
    format: wgpu::TextureFormat,
    /// The exposure the picture had.
    at: f32,
    /// Held while the picture was not the same as the one before, so the
    /// answer may move the exposure.
    moved: Option<Arc<()>>,
}

/// What two frames have in common when the later one shows nothing new. The
/// clock is not in it: the revision goes up when time changes the picture.
struct Look {
    world: WorldId,
    revision: u64,
    view: View,
    layers: LevelLayers,
    exposure: ExposureValue,
    studio_light: Option<[f32; 3]>,
    camouflaged: bool,
    only: Option<Arc<[u32]>>,
    stages: usize,
    overlay: u64,
    visible: Arc<VisibleLevel>,
}

impl Look {
    fn of(packet: &FramePacket) -> Self {
        let frame = &*packet.frame;
        Self {
            world: frame.world,
            revision: frame.revision,
            view: frame.view,
            layers: frame.layers,
            exposure: frame.exposure,
            studio_light: frame.studio_light,
            camouflaged: frame.camouflaged,
            only: frame.only.clone(),
            stages: frame.stages.stages.len(),
            overlay: packet.overlay.revision,
            visible: Arc::clone(&frame.visible),
        }
    }

    fn is_same(&self, next: &Self) -> bool {
        self.world == next.world
            && self.revision == next.revision
            && self.view == next.view
            && self.layers == next.layers
            && self.exposure == next.exposure
            && self.studio_light == next.studio_light
            && self.camouflaged == next.camouflaged
            && self.stages == next.stages
            && self.overlay == next.overlay
            && self.only == next.only
            && self.visible.set.instances == next.visible.set.instances
            && self.visible.set.parts == next.visible.set.parts
    }
}

/// One pane's view on this device.
struct HostedView {
    id: ViewId,
    owner: OwnerId,
    seen: ViewUse,
    world: Option<WorldId>,
    feedback: Arc<ViewFeedback>,
    store: FrameStore,
    gate: PresentGate,
    skip_warm: bool,
    /// Where frames are drawn.
    picture: Option<Picture>,
    /// The next frame draws into a different picture until its submission
    /// succeeds. A refused frame cannot overwrite the displayed picture.
    spare: Option<Picture>,
    /// The last picture that was shown, while the one in [`Self::picture`] is
    /// of another size or another world and not whole yet.
    held: Option<Picture>,
    last: LastFrame,
    stopped: Option<Stopped>,
    short: Option<Short>,

    look: Option<Look>,
    /// When a frame last differed from the one before, and how many since did
    /// not.
    moved: Instant,
    still: u32,

    meter: ReadbackRing<Reading>,
    /// The last frame had something to measure.
    metered: bool,
    /// Shared with the measurements whose answer can move the exposure.
    moving: Arc<()>,

    labels: LabelProbe,
    /// The labels last asked about, and for how many frames more the view waits
    /// for the answer.
    asked: Option<u64>,
    patience: u32,
}

impl HostedView {
    fn new(packet: &FramePacket) -> Self {
        Self {
            id: packet.view,
            owner: packet.owner,
            seen: ViewUse::Visible,
            world: None,
            feedback: Arc::clone(&packet.feedback),
            store: FrameStore::new(),
            gate: PresentGate::default(),
            skip_warm: false,
            picture: None,
            spare: None,
            held: None,
            last: LastFrame { frame: Weak::new(), app_frame: 0, whole: false },
            stopped: None,
            short: None,
            look: None,
            moved: Instant::now(),
            still: 0,
            meter: measurements(),
            metered: false,
            moving: Arc::new(()),
            labels: LabelProbe::default(),
            asked: None,
            patience: 0,
        }
    }

    /// Another world comes to the pane, or the same one starts again. What is
    /// shown stays until the new one's gate opens.
    fn begin(&mut self, packet: &FramePacket, held: usize, pending: usize) {
        if self.gate.shown() && self.picture.as_ref().is_some_and(|picture| picture.whole) {
            self.held = self.picture.take();
        }
        self.spare = None;
        self.picture = None;
        self.world = Some(packet.frame.world);
        self.feedback = Arc::clone(&packet.feedback);
        self.gate.begin();
        self.skip_warm = false;
        self.gate.count_shaders_from(held, pending);
        self.last = LastFrame { frame: Weak::new(), app_frame: 0, whole: false };
        self.stopped = None;
        self.short = None;
        self.meter = measurements();
        self.metered = false;
        self.moving = Arc::new(());
        self.labels = LabelProbe::default();
        self.asked = None;
        self.patience = 0;
    }

    /// Starts anew what is kept from frame to frame; the old one, to be
    /// dropped. The next frame counts as the first.
    fn start_store(&mut self, measure: bool) -> FrameStore {
        let mut store = FrameStore::new();
        store.measure_stages(measure);
        self.look = None;
        self.last.whole = false;
        std::mem::replace(&mut self.store, store)
    }

    fn frame_bytes(&self) -> (u64, u64) {
        let stored_buffers = self.store.buffer_bytes();
        let targets = self.store.target_bytes()
            + self.picture.iter().chain(&self.held).chain(&self.spare).map(Picture::bytes).sum::<u64>();
        (targets, stored_buffers + self.meter.buffer_bytes() + self.labels.buffer_bytes())
    }

    /// The picture the pane shows.
    fn shown(&self) -> Option<&Picture> {
        self.picture.as_ref().filter(|picture| picture.whole && self.gate.shown()).or(self.held.as_ref())
    }

    /// No frame of it can be drawn as things are.
    fn gave_up(&self) -> bool {
        self.stopped.is_some() || self.short.as_ref().is_some_and(|short| short.gave_up)
    }

    /// Writes the report of a frame: its world and gate, and what `write` adds.
    fn report(&self, write: impl FnOnce(&mut ViewReport)) {
        let (world, gate) = (self.world, self.gate.report());
        self.feedback.write(|report| {
            report.world = world;
            report.gate = gate;
            write(report);
        });
    }

    /// Whether the frame of `packet` is to be drawn.
    fn takes(&mut self, packet: &FramePacket, size: [u32; 2], app_frame: u64, memory: Memory, touch: bool) -> bool {
        let frame = &packet.frame;
        let again = std::ptr::eq(self.last.frame.as_ptr(), Arc::as_ptr(frame));
        let (fatal, was_shown, wants_frame) = packet.feedback.read(|report| {
            (matches!(report.problem, Some(ViewProblem::Fatal(_))), report.gate.shown, report.wants_frame)
        });
        if fatal && self.stopped.is_none() && (again || frame.stages.stages.is_empty()) {
            // The world itself is broken and has said so.
            packet.feedback.write(|report| {
                report.world = self.world;
                report.wants_frame = false;
            });
            return false;
        }
        // egui repeats a pass. Do not repeat measuring or submitting its GPU
        // work even when it asked for another app frame.
        if again && self.last.app_frame == app_frame {
            return false;
        }
        if let Some(stopped) = &self.stopped {
            if stopped.size == size && std::ptr::eq(stopped.assets.as_ptr(), Arc::as_ptr(&packet.assets)) {
                return false;
            }
            self.stopped = None;
        }
        if self.short.as_ref().is_some_and(|short| short.gave_up && short.size == size && short.memory == memory) {
            return false;
        }
        if was_shown && !self.gate.shown() && packet.warm.is_none() {
            // Shown on a device that is lost. With the gate shut the next frame
            // brings along everything the world can draw.
            self.report(|report| report.wants_frame = true);
            return false;
        }
        if again && self.last.whole && self.gate.shown() && !wants_frame && !touch {
            // This is the same immutable frame, with no new label query.
            let key = packet.labels.as_ref().filter(|request| !request.anchors.is_empty()).map(|request| request.key);
            if self.asked == key {
                return false;
            }
        }
        true
    }

    /// The texture the next frame draws into, distinct from what is shown.
    fn picture_of(&mut self, gpu: &Gpu, blit: &Blit, size: [u32; 2]) -> Result<GpuTexture, CreateError> {
        if let Some(picture) = self.spare.as_ref().filter(|picture| picture.size() == size) {
            return Ok(picture.texture.clone());
        }
        let texture = make_target(gpu, "view picture", LDR_FORMAT, size, PICTURE_USAGE)?;
        self.spare = Some(Picture { texture: texture.clone(), group: blit.group(gpu, &texture.view), whole: false });
        Ok(texture)
    }

    fn record(
        &mut self, cx: &mut DrawCx<'_>, blit: &Blit, packet: &FramePacket, size: [u32; 2], encoders: &mut Vec<wgpu::CommandEncoder>,
    ) -> Tried {
        if !self.skip_warm && !self.gate.shown()
            && let Some(warm) = &packet.warm
        {
            let ready = self.store.warm(cx, packet, warm, WARM_TIME);
            if packet.assets.kind == WorldKind::Level {
                // The first label can enter the frustum on a turn. Prepare
                // its depth probe while the other pipelines are linking.
                self.labels.prepare(cx.gpu);
            }
            if !ready { return Tried::Warming; }
        }
        let ldr = match self.picture_of(cx.gpu, blit, size) {
            Ok(ldr) => ldr,
            Err(CreateError::OutOfMemory) => return Tried::NoMemory("the picture".to_owned()),
            Err(CreateError::Invalid(why)) => return Tried::Refused(why),
        };
        let (state, mut stats) = match self.store.draw(cx, packet, &packet.frame, &ViewOutput { ldr, size }, encoders) {
            Ok(drawn) => drawn,
            Err(errors) => return Tried::Refused(graph_errors(&errors)),
        };
        match state {
            FrameState::Whole => {}
            FrameState::Waiting(..) => return Tried::Waiting(stats),
            FrameState::OutOfMemory(what) => return Tried::NoMemory(what),
        }
        if encoders.is_empty() {
            encoders.push(cx.gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("read-backs") }));
        }
        if let Some(last) = encoders.last_mut() {
            self.ask_back(cx.gpu, last, packet, &mut stats);
        }
        Tried::Whole(stats)
    }

    /// Behind a whole frame, in its last encoder: how bright it is, and which
    /// labels its depth covers.
    fn ask_back(&mut self, gpu: &Gpu, encoder: &mut wgpu::CommandEncoder, packet: &FramePacket, stats: &mut FrameStats) {
        let frame = &*packet.frame;
        let look = Look::of(packet);
        let moved = self.look.as_ref().is_none_or(|last| !last.is_same(&look));
        self.look = Some(look);
        if moved {
            self.moved = Instant::now();
            self.still = 0;
        } else {
            self.still = self.still.saturating_add(1);
        }

        let surface = self.store.target(TargetRef::Frame(TargetId::Exposure));
        self.metered = surface.is_some();
        if let Some(surface) = surface {
            let reading = Reading {
                feedback: Arc::clone(&self.feedback),
                format: surface.format,
                at: frame.exposure.stops,
                moved: moved.then(|| Arc::clone(&self.moving)),
            };
            self.meter.copy_texel(gpu, encoder, surface, reading);
        }

        let request = packet.labels.as_ref().filter(|request| !request.anchors.is_empty());
        let depth = self.store.target(TargetRef::Depth).filter(|depth| depth.texture.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING));
        self.labels.ask(request.cloned());
        let asked = request.filter(|_| depth.is_some()).map(|request| request.key);
        self.patience = match asked {
            None => 0,
            Some(_) if asked == self.asked => self.patience.saturating_sub(1),
            Some(_) => LABEL_PATIENCE,
        };
        self.asked = asked;
        if asked.is_some()
            && let Some(depth) = depth
        {
            let targets = [(TargetRef::Depth, depth.clone())];
            let recorded = self.labels.record(&mut HookContext::new(gpu, encoder, frame, &targets, &mut HashMap::new()));
            if let Err(why) = recorded {
                stats.error(format!("labels: {why}"));
            }
        }
    }

    /// Takes what the GPU has answered. Also while the view is hidden or still.
    fn collect(&mut self, gpu: &Gpu) {
        let mut news = false;
        self.meter.collect(gpu, |reading, texel| {
            news |= reading.moved.is_some();
            if let Some(intensity) = metered(reading.format, texel) {
                reading.feedback.write(|report| report.measured.push(Measured { intensity, at: reading.at }));
            }
        });
        if news {
            // The next frames may have another exposure.
            self.moved = Instant::now();
        }
        let answers = self.labels.collect(gpu);
        if !answers.is_empty() {
            if answers.iter().any(|answer| Some(answer.key) == self.asked) {
                self.patience = 0;
            }
            self.feedback.write(|report| report.labels = answers);
        }
    }

    /// Whether the view needs another frame though nothing in the world moves.
    fn is_restless(&self, frame: &ViewFrame) -> bool {
        let eye_moves = self.metered && (self.moved.elapsed() < EYE_RESTS || Arc::strong_count(&self.moving) > 1);
        let tests_answer = (frame.stages.occlusion.is_some() || !frame.flare_watches().is_empty()) && self.still < TESTED_FRAMES;
        !self.gate.shown() || !frame.exposure.settled || eye_moves || tests_answer || self.patience > 0
    }
}

fn measurements() -> ReadbackRing<Reading> {
    ReadbackRing::new("exposure read-back", MEASUREMENTS)
}

// ---------------------------------------------------------------- the pane

/// Lays a picture over a pane. Pictures hold their lowest row first and
/// sRGB-encoded bytes; a pane has its top row first, and its format says
/// whether the GPU encodes what is written.
const BLIT_WGSL: &str = r"
@group(0) @binding(0) var picture: texture_2d<f32>;
@group(0) @binding(1) var soft: sampler;

fn shown(uv: vec2<f32>) -> vec3<f32> {
    let at = vec2<f32>(uv.x, 1.0 - uv.y);
    let texel = at * vec2<f32>(textureDimensions(picture));
    let center = floor(texel) + vec2<f32>(0.5);
    // Picture and pane are one size: no filter, however exact, may touch it.
    if (all(abs(texel - center) < vec2<f32>(1.0 / 64.0))) {
        return textureLoad(picture, vec2<i32>(center), 0).rgb;
    }
    return textureSampleLevel(picture, soft, at, 0.0).rgb;
}

@fragment
fn fs_encoded(in: ScreenOut) -> @location(0) vec4<f32> {
    return vec4<f32>(shown(in.uv), 1.0);
}

@fragment
fn fs_decoded(in: ScreenOut) -> @location(0) vec4<f32> {
    let c = shown(in.uv);
    let light = select(pow((c + 0.055) / 1.055, vec3<f32>(2.4)), c / 12.92, c <= vec3<f32>(0.04045));
    return vec4<f32>(light, 1.0);
}
";

struct Blit {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
}

impl Blit {
    fn new(gpu: &Gpu, target_format: wgpu::TextureFormat) -> Self {
        let device = &gpu.device;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("view picture"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("view picture"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..wgpu::SamplerDescriptor::default()
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("view picture"),
            source: wgpu::ShaderSource::Wgsl(format!("{SCREEN_TRIANGLE_WGSL}{BLIT_WGSL}").into()),
        });
        let pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("view picture"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("view picture"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_screen"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some(if target_format.is_srgb() { "fs_decoded" } else { "fs_encoded" }),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState { format: target_format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            multiview_mask: None,
            cache: None,
        });
        Self { pipeline, layout, sampler }
    }

    fn group(&self, gpu: &Gpu, picture: &wgpu::TextureView) -> wgpu::BindGroup {
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("view picture"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(picture) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) },
            ],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn released_owners_share_blocks_without_marking_gaps() {
        let mut gone = ReleasedOwners::default();
        for id in [u64::MAX, 127, 64, 63, 0, 2, 127] {
            gone.insert(OwnerId(id));
        }
        for id in (4..63).rev().step_by(2) {
            gone.insert(OwnerId(id));
        }

        assert_eq!(gone.blocks.len(), 3);
        for id in 0..=128 {
            let released = matches!(id, 63 | 64 | 127) || (id <= 62 && id % 2 == 0);
            assert_eq!(gone.contains(OwnerId(id)), released, "owner {id}");
        }
        assert!(gone.contains(OwnerId(u64::MAX)));
        assert!(!gone.contains(OwnerId(u64::MAX - 1)));
    }

    #[test]
    fn a_lower_budget_nudges_stationary_panes_once_even_if_they_cannot_fit() {
        let held = TRIM_STEP * 4;
        let mut pressure = TrimPressure { trimmed: held, budget: held, nudged: false };
        assert_eq!(pressure.action(held, held, false), TrimAction::Wait);
        assert!(pressure.nudge_for_budget_cut(held, held - 1));
        assert!(!pressure.nudge_for_budget_cut(held, held - 1));
        assert!(pressure.nudged);
        assert_eq!(pressure.action(held, held - 1, true), TrimAction::Trim);
        assert!(!pressure.nudged);
        assert_eq!(pressure.action(held, held - 1, false), TrimAction::Wait);
        assert_eq!(pressure.action(held, held - 2, false), TrimAction::Nudge);
        assert_eq!(pressure.action(held, held - 2, false), TrimAction::Trim, "the existing fallback still trims");
        pressure.trimmed = held;
        assert_eq!(pressure.action(held, held - 2, false), TrimAction::Wait);
    }

    #[test]
    fn a_budget_cut_with_headroom_does_not_wake_stationary_panes() {
        let held = TRIM_STEP * 4;
        let mut pressure = TrimPressure { trimmed: held, budget: held + 2, nudged: false };
        assert!(!pressure.nudge_for_budget_cut(held, held + 1));
        assert_eq!(pressure.action(held, held + 1, false), TrimAction::Wait);
        assert_eq!(pressure.action(held + TRIM_STEP, held + 1, false), TrimAction::Nudge, "growth still wakes the panes");
        assert_eq!(pressure.action(held, held + 1, false), TrimAction::Wait, "pressure went away before the trim");
        assert!(!pressure.nudged);
    }

    /// What a whole frame was drawn without, in the view's report: failed
    /// pipelines and errors together; nothing for a clean frame. A frame that
    /// goes on clears a fatal problem and keeps a partial one.
    #[test]
    fn the_failure_note_reads_the_frame_stats() {
        assert_eq!(left_out(&FrameStats { draws: 4, ..FrameStats::default() }), None);
        let failed = FrameStats { pipelines_failed: 2, errors: vec!["bad".to_owned()], ..FrameStats::default() };
        assert_eq!(left_out(&failed), Some(ViewProblem::Partial("2 draws cannot be drawn; bad".to_owned())));
        let errors_only = FrameStats { errors: vec!["one".to_owned(), "two".to_owned()], ..FrameStats::default() };
        assert_eq!(left_out(&errors_only), Some(ViewProblem::Partial("one; two".to_owned())));

        let mut report = ViewReport { problem: Some(ViewProblem::Fatal("no".to_owned())), ..ViewReport::default() };
        goes_on(&mut report);
        assert_eq!(report.problem, None);
        report.problem = Some(ViewProblem::Partial("some".to_owned()));
        goes_on(&mut report);
        assert_eq!(report.problem, Some(ViewProblem::Partial("some".to_owned())));
    }
}
