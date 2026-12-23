//! What a load runs on and with: its worker threads ([`LoadPool`]), the flag
//! that stops it ([`Cancel`]), and the way its textures, meshes and shader
//! stages take to the GPU while it still runs ([`RequestSink`]).

use std::any::Any;
use std::collections::VecDeque;
use std::mem::{size_of, size_of_val};
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::thread::Scope;

use blam_shade::interface::TextureKind;
use blam_shade::stage::ShaderStage;
use blam_tags::TagView;
use blam_tags::render_geometry::{IndexRange, VertexRange};

use crate::main::preview_load::LoadError;
use crate::render::render_mesh::{MeshDesc, StreamDesc};
use crate::render::views::render_view_frame::OwnerId;
use crate::render_methods::render_method_submit::MaterialTexture;

/// A poisoned lock here only says that some worker panicked, which the load
/// reports itself: what these locks guard is whole after every statement.
pub(super) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// What a caught panic said: its `&str` or `String`, else "no message".
pub fn panic_detail(panic: &(dyn Any + Send)) -> &str {
    panic
        .downcast_ref::<&'static str>()
        .copied()
        .or_else(|| panic.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("no message")
}

/// `work`, with a panic in it as an error.
pub(super) fn guarded<T>(work: impl FnOnce() -> Result<T, LoadError>) -> Result<T, LoadError> {
    catch_unwind(AssertUnwindSafe(work)).unwrap_or_else(|panic| Err(LoadError::Failed(panic_detail(panic.as_ref()).to_owned())))
}

// ---------------------------------------------------------------------------
// Threads

/// The threads of one load; clones share them. A thread is made when there is
/// work for it and ends with that work, and at no moment do more of them run
/// than [`threads`](Self::threads) says, the caller's own included. A loop
/// inside a loop therefore never waits for a free thread: it runs on the one
/// it has and takes more as others come free.
#[derive(Clone)]
pub struct LoadPool(Arc<Threads>);

struct Threads {
    all: usize,
    /// How many more may run now. Below 0 for a moment when a waiting caller
    /// goes on while its place is still taken.
    spare: AtomicIsize,
}

/// A thread's place among the pool's, free again when dropped.
pub(super) struct Place(Arc<Threads>);

impl Drop for Place {
    fn drop(&mut self) {
        self.0.spare.fetch_add(1, Ordering::AcqRel);
    }
}

/// The caller's own place, given away while it only waits.
pub(super) struct Away(Arc<Threads>);

impl Drop for Away {
    fn drop(&mut self) {
        self.0.spare.fetch_sub(1, Ordering::AcqRel);
    }
}

impl LoadPool {
    /// All cores but one for the UI and one for the pipeline workers.
    pub fn for_app() -> Self {
        let cores = std::thread::available_parallelism().map_or(1, |cores| cores.get());
        Self::with_threads(cores.saturating_sub(2))
    }

    /// Everything on the caller's thread.
    pub fn single() -> Self {
        Self::with_threads(1)
    }

    pub(crate) fn with_threads(threads: usize) -> Self {
        let all = threads.max(1);
        Self(Arc::new(Threads { all, spare: AtomicIsize::new(all as isize - 1) }))
    }

    pub fn threads(&self) -> usize {
        self.0.all
    }

    /// A place for one more thread, if one is free.
    pub(super) fn place(&self) -> Option<Place> {
        let mut spare = self.0.spare.load(Ordering::Acquire);
        while spare > 0 {
            match self.0.spare.compare_exchange_weak(spare, spare - 1, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return Some(Place(Arc::clone(&self.0))),
                Err(now) => spare = now,
            }
        }
        None
    }

    /// The caller is about to wait for others: they may use its place.
    pub(super) fn away(&self) -> Away {
        self.0.spare.fetch_add(1, Ordering::AcqRel);
        Away(Arc::clone(&self.0))
    }

    /// `f` over `items`, results in the order of `items`. A panic in `f` goes
    /// on in the caller.
    pub(crate) fn map<I: Sync, R: Send>(&self, items: &[I], f: impl Fn(&I) -> R + Sync) -> Vec<R> {
        self.run(items.len(), |at| catch_unwind(AssertUnwindSafe(|| f(&items[at])))).unwrap_or_else(|panic| resume_unwind(panic))
    }

    /// As [`Self::map`] for work that can fail: the first failure in the order
    /// of `items` ends it, a panic is a failure, and `cancel` is asked before
    /// every item.
    pub(crate) fn try_map<I: Sync, R: Send>(
        &self,
        cancel: &Cancel,
        items: &[I],
        f: impl Fn(&I) -> Result<R, LoadError> + Sync,
    ) -> Result<Vec<R>, LoadError> {
        self.run(items.len(), |at| {
            cancel.check()?;
            guarded(|| f(&items[at]))
        })
    }

    /// Both at once if a place is free, else one after the other. A panic in
    /// either goes on in the caller.
    pub(super) fn both<A, B: Send>(&self, first: impl FnOnce() -> A, second: impl Fn() -> B + Sync) -> (A, B) {
        let second = &second;
        std::thread::scope(|scope| {
            let other = self.place().and_then(|place| {
                let work = move || {
                    let _place = place;
                    second()
                };
                std::thread::Builder::new().name("load".to_owned()).spawn_scoped(scope, work).ok()
            });
            let first = first();
            let second = match other {
                Some(other) => {
                    let _away = self.away();
                    other.join().unwrap_or_else(|panic| resume_unwind(panic))
                }
                None => second(),
            };
            (first, second)
        })
    }

    fn run<R: Send, E: Send>(&self, count: usize, work: impl Fn(usize) -> Result<R, E> + Sync) -> Result<Vec<R>, E> {
        let items = Items { pool: self, count, next: AtomicUsize::new(0), failed: AtomicBool::new(false), done: Mutex::default(), work };
        std::thread::scope(|scope| items.turn(scope));
        let mut done = items.done.into_inner().unwrap_or_else(PoisonError::into_inner);
        done.sort_unstable_by_key(|(at, _)| *at);
        done.into_iter().map(|(_, result)| result).collect()
    }
}

/// A loop that several threads share.
struct Items<'a, R, E, F> {
    pool: &'a LoadPool,
    count: usize,
    next: AtomicUsize,
    /// No further item is begun. Those before the failed one were begun before
    /// it, so the first failure in item order is among the results whatever the
    /// number of threads.
    failed: AtomicBool,
    done: Mutex<Vec<(usize, Result<R, E>)>>,
    work: F,
}

impl<R: Send, E: Send, F: Fn(usize) -> Result<R, E> + Sync> Items<'_, R, E, F> {
    /// One thread's share: item after item until none is left. Asks for another
    /// thread before each, so a loop that began alone grows when a place comes
    /// free.
    fn turn<'scope>(&'scope self, scope: &'scope Scope<'scope, '_>) {
        let mut mine = Vec::new();
        while !self.failed.load(Ordering::Relaxed) {
            let at = self.next.fetch_add(1, Ordering::Relaxed);
            if at >= self.count {
                break;
            }
            if at + 1 < self.count
                && let Some(place) = self.pool.place()
            {
                // A thread the system refuses is no error: the place comes
                // back with the closure, and the work is done by the others.
                let _ = std::thread::Builder::new().name("load".to_owned()).spawn_scoped(scope, move || {
                    let _place = place;
                    self.turn(scope);
                });
            }
            let result = (self.work)(at);
            if result.is_err() {
                self.failed.store(true, Ordering::Relaxed);
            }
            mine.push((at, result));
        }
        lock(&self.done).append(&mut mine);
    }
}

// ---------------------------------------------------------------------------
// Cancel

/// `true` once set; asked between layers and inside every loop over objects,
/// meshes or materials. Clones are one flag.
#[derive(Clone, Default)]
pub struct Cancel(Arc<CancelState>);

#[derive(Default)]
struct CancelState {
    set: AtomicBool,
    watched: Mutex<Watched>,
}

#[derive(Default)]
struct Watched {
    next: u64,
    views: Vec<(u64, TagView)>,
}

impl Cancel {
    /// Also cancels every watched view, so that a read that waits returns at
    /// once.
    pub fn set(&self) {
        let views = {
            let mut watched = lock(&self.0.watched);
            // Under the lock: a view that is just being added sees the flag.
            self.0.set.store(true, Ordering::Release);
            std::mem::take(&mut watched.views)
        };
        for (_, view) in views {
            view.cancel();
        }
    }

    pub fn is_set(&self) -> bool {
        self.0.set.load(Ordering::Acquire)
    }

    pub fn check(&self) -> Result<(), LoadError> {
        if self.is_set() { Err(LoadError::Cancelled) } else { Ok(()) }
    }

    /// Cancels `view` with this flag, now if it is set already. The view is
    /// held until the last clone of the flag goes.
    pub fn watch(&self, view: &TagView) {
        self.add(view);
    }

    /// As [`Self::watch`], until the guard goes: a view that is held keeps the
    /// open documents of its job.
    pub(crate) fn watch_while(&self, view: &TagView) -> Watching {
        Watching { cancel: self.clone(), id: self.add(view) }
    }

    fn add(&self, view: &TagView) -> Option<u64> {
        let mut watched = lock(&self.0.watched);
        if self.is_set() {
            drop(watched);
            view.cancel();
            return None;
        }
        let id = watched.next;
        watched.next += 1;
        watched.views.push((id, view.clone()));
        Some(id)
    }
}

/// A view that a [`Cancel`] watches; let go when dropped.
pub(crate) struct Watching {
    cancel: Cancel,
    id: Option<u64>,
}

impl Drop for Watching {
    fn drop(&mut self) {
        if let Some(id) = self.id {
            // Dropped after the lock: a view's end may take some time.
            let _view = {
                let mut watched = lock(&self.cancel.0.watched);
                watched.views.iter().position(|(known, _)| *known == id).map(|at| watched.views.swap_remove(at))
            };
        }
    }
}

// ---------------------------------------------------------------------------
// Requests to the GPU's caches

/// What a load asks the caches for ahead of the first frame.
pub(crate) enum Request {
    Texture { texture: MaterialTexture, kind: TextureKind },
    Mesh(MeshDesc),
    Stage(Arc<ShaderStage>),
}

/// Shared limit across producers and the viewport's pending uploads.
const MESH_HINTS: usize = 128;
const MESH_HINT_BYTES: usize = 64 << 20;

#[derive(Default)]
struct MeshHints {
    pending: VecDeque<(OwnerId, MeshDesc, usize)>,
    bytes: usize,
}

impl MeshHints {
    fn push(&mut self, owner: OwnerId, mesh: &MeshDesc) {
        if self.pending.len() >= MESH_HINTS {
            return;
        }
        // A slice keeps the entire source buffer alive. Charge its logical
        // length, conservatively counting shared backing once per reference.
        let bytes = size_of::<(OwnerId, MeshDesc, usize)>()
            .saturating_add(size_of_val(mesh.layout.attributes.as_slice()))
            .saturating_add(size_of_val(mesh.streams.as_slice()))
            .saturating_add(mesh.vertices.buffer.bytes().len())
            .saturating_add(mesh.indices.buffer.bytes().len());
        let bytes = mesh.streams.iter().fold(bytes, |bytes, stream| {
            let data = stream.data.as_ref().map_or(0, |range| range.buffer.bytes().len());
            bytes.saturating_add(size_of_val(stream.layout.attributes.as_slice())).saturating_add(data)
        });
        if bytes > MESH_HINT_BYTES - self.bytes
            || self.pending.iter().any(|(of, pending, _)| *of == owner && same_mesh_upload(pending, mesh))
        {
            return;
        }
        // These are the layout and ranges MeshCache reads. The scene owns the
        // actual draw descriptor, including all CPU-only metadata.
        let upload = MeshDesc {
            layout: mesh.layout.clone(),
            vertices: mesh.vertices.clone(),
            indices: IndexRange {
                buffer: mesh.indices.buffer.clone(),
                format: mesh.indices.format,
                first: mesh.indices.first,
                count: mesh.indices.count,
                halo2_part_lod: None,
            },
            streams: mesh.streams.iter().map(|stream| StreamDesc {
                kind: stream.kind,
                layout: stream.layout.clone(),
                data: stream.data.clone(),
                step: stream.step,
                decorator: None,
            }).collect(),
            bounds: mesh.bounds,
            parts: Vec::new(),
            nodes: Arc::default(),
            facial: None,
        };
        self.pending.push_back((owner, upload, bytes));
        self.bytes += bytes;
    }

    fn pop(&mut self) -> Option<(OwnerId, Request)> {
        let (owner, mesh, bytes) = self.pending.pop_front()?;
        self.bytes -= bytes;
        Some((owner, Request::Mesh(mesh)))
    }
}

/// Match the layout and ranges MeshCache compares, including the index type
/// and the order and step of extra streams. No payload bytes are compared.
fn same_mesh_upload(left: &MeshDesc, right: &MeshDesc) -> bool {
    let place = |range: &VertexRange| (range.buffer.id(), range.offset, range.len);
    place(&left.vertices) == place(&right.vertices)
        && left.indices.buffer.id() == right.indices.buffer.id()
        && left.indices.format == right.indices.format
        && left.indices.first == right.indices.first
        && left.indices.count == right.indices.count
        && left.layout == right.layout
        && left.streams.len() == right.streams.len()
        && left.streams.iter().zip(&right.streams).all(|(left, right)| {
            left.layout == right.layout && left.step == right.step && left.data.as_ref().map(place) == right.data.as_ref().map(place)
        })
}

/// Where the caches' owner takes requests from. Stages and textures retain
/// their send order and take precedence over speculative mesh uploads.
pub(crate) struct RequestQueue {
    from: Mutex<Receiver<(OwnerId, Request)>>,
    meshes: Arc<Mutex<MeshHints>>,
}

impl RequestQueue {
    pub(crate) fn pending_meshes(&self) -> usize {
        // A producer holding the lock also warrants another frame.
        self.meshes.try_lock().map_or(MESH_HINTS, |hints| hints.pending.len())
    }

    pub(crate) fn discard_meshes(&self, owner: Option<OwnerId>) {
        let mut hints = self.meshes.lock().unwrap_or_else(PoisonError::into_inner);
        hints.pending.retain(|(of, _, _)| owner.is_some_and(|id| id != *of));
        hints.bytes = hints.pending.iter().map(|(_, _, bytes)| bytes).sum();
    }

    /// Drain directly, without collecting a second queue. Limit the mesh
    /// handoff even if producers refill it during the drain.
    pub(crate) fn take(&mut self) -> impl Iterator<Item = (OwnerId, Request)> + '_ {
        let from = self.from.get_mut().unwrap_or_else(PoisonError::into_inner);
        let meshes = &self.meshes;
        let mut remaining = MESH_HINTS;
        std::iter::from_fn(move || {
            if let Ok(request) = from.try_recv() {
                return Some(request);
            }
            if remaining == 0 {
                return None;
            }
            let request = meshes.try_lock().ok()?.pop()?;
            remaining -= 1;
            Some(request)
        })
    }
}

/// Where a running load sends its textures, meshes and shader stages. Cheap to
/// clone, any thread. Without a device it swallows everything, and so it does
/// once the device it was made for is gone.
#[derive(Clone)]
pub struct RequestSink {
    to: Option<Sender<(OwnerId, Request)>>,
    meshes: Weak<Mutex<MeshHints>>,
    owner: OwnerId,
}

impl RequestSink {
    /// The two ends for the owner of the caches. [`Self::owned_by`] makes the
    /// sink of one tab from the first.
    pub(crate) fn channel() -> (Self, RequestQueue) {
        let (to, from) = channel();
        let meshes = Arc::new(Mutex::new(MeshHints::default()));
        let sink = Self { to: Some(to), meshes: Arc::downgrade(&meshes), owner: OwnerId(0) };
        (sink, RequestQueue { from: Mutex::new(from), meshes })
    }

    /// The same way, for `owner`.
    pub(crate) fn owned_by(&self, owner: OwnerId) -> Self {
        Self { to: self.to.clone(), meshes: self.meshes.clone(), owner }
    }

    /// Swallows everything.
    pub(crate) fn none() -> Self {
        Self { to: None, meshes: Weak::new(), owner: OwnerId(0) }
    }

    pub fn texture(&self, texture: &MaterialTexture, kind: TextureKind) {
        self.send(|| Request::Texture { texture: texture.clone(), kind });
    }

    /// Best-effort load-ahead. A frame that needs the mesh uses the scene's
    /// descriptor directly, even if this offer was skipped.
    pub fn mesh(&self, mesh: &MeshDesc) {
        if let Some(meshes) = self.meshes.upgrade()
            && let Ok(mut hints) = meshes.try_lock()
        {
            hints.push(self.owner, mesh);
        }
    }

    /// Pipelines this stage was drawn with before (the recorded list on disk)
    /// start to build as soon as all of their stages have arrived.
    pub fn stage(&self, stage: &Arc<ShaderStage>) {
        self.send(|| Request::Stage(Arc::clone(stage)));
    }

    fn send(&self, request: impl FnOnce() -> Request) {
        if let Some(to) = &self.to {
            // Nobody listens any more: the device is lost. The frames of the
            // next one ask for themselves.
            let _ = to.send((self.owner, request()));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn results_keep_the_order_of_the_items() {
        let items: Vec<u32> = (0..500).collect();
        let expected: Vec<u64> = items.iter().map(|item| u64::from(*item) * 7).collect();
        for threads in [1, 2, 8] {
            let pool = LoadPool::with_threads(threads);
            assert_eq!(pool.map(&items, |item| u64::from(*item) * 7), expected, "{threads} threads");
            // A loop in a loop shares the same threads.
            let nested = pool.map(&items[..20], |item| pool.map(&items[..30], |inner| item + inner).into_iter().sum::<u32>());
            assert_eq!(nested, items[..20].iter().map(|item| item * 30 + 435).collect::<Vec<_>>(), "{threads} threads");
            assert_eq!(pool.both(|| pool.map(&items, |item| item + 1).len(), || pool.map(&items, |item| *item)), (500, items.clone()));
            assert_eq!(pool.0.spare.load(Ordering::Relaxed), threads as isize - 1, "every place is free again");
        }
    }

    #[test]
    fn the_first_failure_by_item_is_reported() {
        let items: Vec<u32> = (0..200).collect();
        for threads in [1, 2, 8] {
            let failed = LoadPool::with_threads(threads).try_map(&Cancel::default(), &items, |item| match item {
                40 => panic!("item {item}"),
                41..=199 => Err(LoadError::Failed("later".to_owned())),
                _ => Ok(*item),
            });
            assert!(matches!(failed, Err(LoadError::Failed(why)) if why == "item 40"), "{threads} threads");
        }
    }

    #[test]
    fn a_cancelled_loop_begins_nothing_more() {
        let cancel = Cancel::default();
        let begun = AtomicUsize::new(0);
        let items = [0u8; 100];
        let result = LoadPool::single().try_map(&cancel, &items, |_| {
            if begun.fetch_add(1, Ordering::Relaxed) == 4 {
                cancel.clone().set();
            }
            Ok(())
        });
        assert!(matches!(result, Err(LoadError::Cancelled)));
        assert_eq!(begun.load(Ordering::Relaxed), 5);
    }

    #[test]
    fn a_panic_says_what_it_said() {
        let said = |work: fn()| {
            let panic = catch_unwind(work).expect_err("the work panics");
            panic_detail(panic.as_ref()).to_owned()
        };
        assert_eq!(said(|| panic!("plain")), "plain");
        assert_eq!(said(|| panic!("number {}", 3)), "number 3");
        assert_eq!(said(|| std::panic::panic_any(3u8)), "no message");
    }

    #[test]
    fn preloading_keeps_buffers_without_copying_parts_or_holding_bones() {
        use crate::rasterizer::rasterizer_vertex_definitions::StreamStep;
        use crate::render::render_mesh::MeshPart;
        use crate::render_methods::render_method_submit::MaterialId;
        let (sink, mut queue) = RequestSink::channel();
        let mut mesh = MeshDesc::new(Default::default(), vec![0u8; 24], vec![0u32, 1, 2],
            vec![MeshPart::new(0, 3, MaterialId(1))], Default::default());
        mesh.nodes = Arc::from([1, 3]);
        mesh.indices.halo2_part_lod = Some(Arc::from([(0, 3, 1.0)]));
        mesh.streams.push(StreamDesc::own(Default::default(), Some(vec![0u8; 4].into()), StreamStep::Vertex));
        sink.mesh(&mesh);
        let (_, Request::Mesh(sent)) = queue.take().next().unwrap() else { panic!("expected a mesh") };
        assert!(sent.nodes.is_empty() && sent.parts.is_empty());
        assert!(sent.indices.halo2_part_lod.is_none());
        assert_eq!(sent.vertices.buffer.id(), mesh.vertices.buffer.id());
        assert_eq!(sent.indices.buffer.id(), mesh.indices.buffer.id());
        assert!(same_mesh_upload(&sent, &mesh));
        assert_eq!(sent.layout_id(), mesh.layout_id());
    }

    #[test]
    fn discarded_meshes_release_their_charge_without_losing_other_tabs() {
        let (sink, queue) = RequestSink::channel();
        let mesh = MeshDesc::new(Default::default(), vec![0u8; 24], vec![0u32, 1, 2], vec![], Default::default());
        sink.owned_by(OwnerId(1)).mesh(&mesh);
        let charge = queue.meshes.lock().unwrap().bytes;
        sink.owned_by(OwnerId(2)).mesh(&mesh);
        queue.discard_meshes(Some(OwnerId(1)));
        assert_eq!(queue.pending_meshes(), 1);
        assert_eq!(queue.meshes.lock().unwrap().bytes, charge);
        assert_eq!(queue.meshes.lock().unwrap().pending[0].0, OwnerId(2));
        queue.discard_meshes(None);
        assert_eq!(queue.meshes.lock().unwrap().bytes, 0);
        assert_eq!(queue.pending_meshes(), 0);
    }

    #[test]
    fn duplicate_meshes_share_one_hint_per_owner_and_upload_shape() {
        use crate::rasterizer::rasterizer_vertex_definitions::StreamStep;
        let (sink, mut queue) = RequestSink::channel();
        let mut mesh = MeshDesc::new(Default::default(), vec![0u8; 24], vec![0u32, 1, 2], Vec::new(), Default::default());
        mesh.streams.push(StreamDesc::own(Default::default(), None, StreamStep::Vertex));
        sink.mesh(&mesh);
        sink.mesh(&mesh);
        sink.owned_by(OwnerId(7)).mesh(&mesh);
        mesh.streams[0].step = StreamStep::Instance;
        sink.mesh(&mesh);
        sink.mesh(&mesh);

        let mut requests = queue.take();
        assert!(matches!(requests.next(), Some((OwnerId(0), Request::Mesh(mesh))) if mesh.streams[0].step == StreamStep::Vertex));
        assert!(matches!(requests.next(), Some((OwnerId(7), Request::Mesh(mesh))) if mesh.streams[0].step == StreamStep::Vertex));
        assert!(matches!(requests.next(), Some((OwnerId(0), Request::Mesh(mesh))) if mesh.streams[0].step == StreamStep::Instance));
        assert!(requests.next().is_none());
    }

    #[test]
    fn full_mesh_ingress_leaves_stage_and_texture_work_first_and_makes_room_again() {
        use crate::cache::texture_table::TextureTable;
        use crate::rasterizer::SamplerState;
        let (sink, mut queue) = RequestSink::channel();
        let mesh = MeshDesc::new(Default::default(), vec![0u8; 24], vec![0u32, 1, 2], Vec::new(), Default::default());
        for owner in 0..=MESH_HINTS {
            sink.owned_by(OwnerId(owner as u64)).mesh(&mesh);
        }
        let stage = ShaderStage::wgsl("test", "@vertex fn vs() {}", "vs");
        let texture = TextureTable::constant(TextureKind::D2, [0; 4], SamplerState::wrap());
        sink.owned_by(OwnerId(7)).stage(&stage);
        sink.owned_by(OwnerId(8)).texture(&texture, TextureKind::D2);
        {
            let mut requests = queue.take();
            assert!(matches!(requests.next(), Some((OwnerId(7), Request::Stage(sent))) if Arc::ptr_eq(&sent, &stage)));
            assert!(matches!(requests.next(), Some((OwnerId(8), Request::Texture { texture: sent, kind: TextureKind::D2 })) if sent.key == texture.key));
            for owner in 0..MESH_HINTS {
                assert!(matches!(requests.next(), Some((OwnerId(sent), Request::Mesh(_))) if sent == owner as u64));
                sink.owned_by(OwnerId((MESH_HINTS + owner) as u64)).mesh(&mesh);
            }
            assert!(requests.next().is_none(), "refilling does not extend this drain");
        }
        assert_eq!(queue.take().count(), MESH_HINTS, "the freed slots were reusable");
        assert_eq!(lock(&queue.meshes).bytes, 0);
    }

    #[test]
    fn mesh_hints_charge_the_source_backing_and_restore_room_on_drain() {
        let (sink, mut queue) = RequestSink::channel();
        let mut mesh = MeshDesc::new(Default::default(), vec![0u8; MESH_HINT_BYTES / 2], vec![0u32, 1, 2], Vec::new(), Default::default());
        mesh.vertices.len = 4;
        sink.mesh(&mesh);
        sink.owned_by(OwnerId(7)).mesh(&mesh);
        let mut requests = queue.take();
        assert!(matches!(requests.next(), Some((OwnerId(0), Request::Mesh(_)))));
        assert!(requests.next().is_none(), "even a small view keeps its whole backing");
        drop(requests);

        sink.owned_by(OwnerId(7)).mesh(&mesh);
        assert!(matches!(queue.take().next(), Some((OwnerId(7), Request::Mesh(_)))));
        assert_eq!(lock(&queue.meshes).bytes, 0);
    }

    #[test]
    fn busy_or_disconnected_mesh_ingress_never_waits_or_keeps_the_source() {
        let (sink, mut queue) = RequestSink::channel();
        let mesh = MeshDesc::new(Default::default(), vec![0u8; 24], vec![0u32, 1, 2], Vec::new(), Default::default());
        let backing = mesh.vertices.buffer.lifetime();
        {
            let hints = lock(&queue.meshes);
            sink.mesh(&mesh);
            assert!(hints.pending.is_empty());
        }
        sink.mesh(&mesh);
        assert!(queue.take().next().is_some());
        sink.mesh(&mesh);
        drop(queue);
        sink.mesh(&mesh);
        RequestSink::none().mesh(&mesh);
        drop(mesh);
        assert!(backing.expired());
    }

    #[test]
    fn requests_arrive_under_their_owner() {
        let (sink, mut queue) = RequestSink::channel();
        let stage = ShaderStage::wgsl("test", "@vertex fn vs() {}", "vs");
        sink.owned_by(OwnerId(7)).stage(&stage);
        RequestSink::none().stage(&stage);
        let taken: Vec<_> = queue.take().collect();
        assert_eq!(taken.len(), 1);
        assert!(matches!(&taken[0], (OwnerId(7), Request::Stage(sent)) if Arc::ptr_eq(sent, &stage)));
        assert!(queue.take().next().is_none());
        // The queue is gone with its device: a late request is no error.
        drop(queue);
        sink.stage(&stage);
    }
}
