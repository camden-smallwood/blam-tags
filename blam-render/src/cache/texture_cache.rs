//! Textures on the GPU, by what they show, under the budget.
//!
//! A draw asks for a texture ([`TextureCache::get`]). One that is not there is
//! read, decoded, made and filled on a worker thread; the thread that draws
//! only takes over what is finished ([`TextureCache::upload_finished`]). A
//! texture that was evicted and is needed again comes from its source again.
//!
//! "There is no such picture" and "there was no memory for it" are two things
//! ([`TextureFault`]): the first is final, the second is tried again.

use std::collections::hash_map::Entry;
use std::collections::{HashMap, VecDeque};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::ops::{Deref, Range};
use std::panic::{AssertUnwindSafe, catch_unwind};
#[cfg(feature = "test-support")]
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::thread::JoinHandle;

use blam_shade::interface::TextureKind;
use blam_tags::bitmap::PixelId;
use blam_tags::{TagBytes, TagKey};

use crate::cache::cache_budget::{LruStore, Owners, Released};
use crate::main::load_pool::panic_detail;
use crate::rasterizer::Gpu;
use crate::rasterizer::GpuTexture;
use crate::rasterizer::create;
use crate::rasterizer::rasterizer_states::DoneHook;
use crate::rasterizer::rasterizer_textures::{create_texture, view_dimension};
use crate::render::views::render_view_frame::OwnerId;
use crate::render_methods::render_method_submit::MaterialTexture;

/// What the thread that draws takes over in one frame, past the first texture.
/// The copies of a texture run with the frame's own work on the GPU: a view
/// that needs a level's worth of them fills in over a few frames instead of
/// stalling one.
const TAKEN_PER_FRAME: u64 = 96 << 20;

/// Admission budget for the workers: estimated bytes while making a texture,
/// raised to its logical GPU size if that is bigger, until the frame takes it.
/// The driver allocates and retires its own upload staging.
const AT_WORK: u64 = 256 << 20;

/// Bound the number of results even for tiny pictures or failed reads. Warm
/// work normally fills only half of each budget, leaving room for visible requests.
const JOBS_AT_WORK: usize = 1024;

/// App frames until a texture that found no memory twice, or whose pixels had
/// changed, is asked for again.
const TRY_AGAIN: u64 = 120;

#[cfg(feature = "test-support")]
pub(super) static TRACE_IMAGES: std::sync::LazyLock<bool> =
    std::sync::LazyLock::new(|| std::env::var_os("BLAM_TRACE_WAITING_IMAGES").is_some_and(|value| value == "1"));

#[cfg(feature = "test-support")]
static TRACE_RESIDENCY: std::sync::LazyLock<bool> =
    std::sync::LazyLock::new(|| std::env::var_os("BLAM_FRAME_RESIDENCY").is_some_and(|value| value == "1"));

fn image_event(frame: u64, action: &str, key: &TextureKey, bytes: u64) {
    #[cfg(feature = "test-support")]
    if *TRACE_IMAGES {
        println!("image_event frame={frame} action={action} key={} bytes={bytes}", key.hash);
    }
    #[cfg(not(feature = "test-support"))]
    let _ = (frame, action, key, bytes);
}

/// Names what a texture shows: two textures of one key are the same picture.
///
/// A bitmap's `tag` alone does not name a texture: its pixels do
/// ([`PixelId`]). The store in the tag's key keeps two kits apart that have
/// tags of one path (Halo 3 and ODST, a kit and its mod).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextureKey {
    /// Of `names`, worked out once: a draw looks up each of its textures. It
    /// comes first, so that two keys that differ are told apart by it.
    hash: u64,
    names: Names,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Names {
    Bitmap { tag: TagKey, pixels: PixelId, image: u32, view: TextureView, packed: bool },
    Made { name: Arc<str>, number: u64 },
}

impl TextureKey {
    pub fn of_bitmap(tag: &TagKey, pixels: PixelId, image: u32, view: TextureView) -> Self {
        Self::of(Names::Bitmap { tag: tag.clone(), pixels, image, view, packed: false })
    }

    pub(super) fn packed_vertex_light(&self) -> Option<Self> {
        let Names::Bitmap { tag, pixels, image, view, packed: false } = &self.names else { return None };
        Some(Self::of(Names::Bitmap { tag: tag.clone(), pixels: *pixels, image: *image, view: *view, packed: true }))
    }

    /// A picture of ours: `name` must differ when the picture does.
    pub fn of_made(name: &str, number: u64) -> Self {
        Self::of(Names::Made { name: name.into(), number })
    }

    fn of(names: Names) -> Self {
        let mut hasher = DefaultHasher::new();
        names.hash(&mut hasher);
        Self { hash: hasher.finish(), names }
    }

    /// The bitmap whose pixels it names; `None` for a picture of ours.
    pub(crate) fn tag(&self) -> Option<&TagKey> {
        match &self.names {
            Names::Bitmap { tag, .. } => Some(tag),
            Names::Made { .. } => None,
        }
    }
}

impl Hash for TextureKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.hash);
    }
}

/// How a bitmap's image is made into a texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureView {
    /// The kind of texture that is made. A flat image as
    /// [`TextureKind::D2Array`] is an array of one layer.
    pub kind: TextureKind,
    /// The card reads the texels as signed numbers, whatever the format says.
    pub signed: bool,
    /// This face or layer alone, as a flat picture.
    pub layer: Option<u16>,
}

/// The cache key of a source that names a reported allocation.
#[cfg(any(test, feature = "test-support"))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TextureAllocationSource {
    Bitmap { tag: TagKey, pixels: PixelId, image: u32, view: TextureView },
    Made { name: Arc<str>, number: u64 },
}

/// One distinct GPU texture in the settled texture cache. Extent and format
/// describe the backing texture, including when a binding sees one layer.
#[cfg(any(test, feature = "test-support"))]
#[derive(Debug)]
pub struct TextureAllocation {
    pub bytes: u64,
    pub format: wgpu::TextureFormat,
    pub dimension: wgpu::TextureDimension,
    pub size: wgpu::Extent3d,
    pub mips: u32,
    /// True only if every cache entry sharing this backing can be evicted now.
    pub reclaimable: bool,
    /// A visible request for any of these keys since tracing began.
    pub requested: bool,
    pub sources: Vec<TextureAllocationSource>,
    pub view_kinds: Vec<TextureKind>,
}

/// Logical bytes of distinct cached textures, without driver overhead.
/// Totals cover the whole cache even when `top` is truncated.
#[cfg(any(test, feature = "test-support"))]
#[derive(Debug, Default)]
pub struct TextureAllocationReport {
    pub allocation_count: usize,
    pub total_bytes: u64,
    pub reclaimable_bytes: u64,
    pub requested_bytes: u64,
    pub top: Vec<TextureAllocation>,
}

/// How to get the pixels. Asked on the worker threads, each time the texture
/// is not on the GPU.
pub trait TextureSource: Send + Sync + std::fmt::Debug {
    fn load(&self) -> Result<TextureLevels, TextureFault>;

    /// Estimated load bytes for worker admission, before anything is read.
    fn bytes(&self) -> usize;

    /// Logical bytes of the destination, separate from decode scratch.
    /// Generated pictures default to their source estimate.
    fn backing_bytes(&self) -> u64 {
        self.bytes() as u64
    }

    /// For the note when it cannot be made: the tag's name.
    fn name(&self) -> Option<Arc<str>> {
        None
    }
}

/// A picture ready for the card. `parts[layer * mips + mip]` is that
/// subresource's place in `bytes`: stored bytes are handed on without a copy,
/// whatever their order. A cube's layers are its faces in the card's order, `+X
/// -X +Y -Y +Z -Z`.
///
/// Of a volume `layers` counts the slices of the largest level, and `parts` has
/// one entry a level with that level's slices one behind the other.
pub struct TextureLevels {
    pub format: wgpu::TextureFormat,
    pub shape: TextureShape,
    pub width: u32,
    pub height: u32,
    pub layers: u32,
    pub mips: u32,
    pub bytes: TextureBytes,
    pub parts: Vec<Range<usize>>,
}

/// The bytes of a [`TextureLevels`].
pub enum TextureBytes {
    /// Decoded or made here.
    Owned(Vec<u8>),
    /// As the tag stores them.
    Shared(TagBytes),
    /// A generated, single-level RGBA8 image already in upload order.
    Picture(Arc<blam_sim::bitmaps::bitmap_images::MadeImage>),
}

impl Deref for TextureBytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Self::Owned(bytes) => bytes,
            Self::Shared(bytes) => bytes,
            Self::Picture(image) => image.levels.first().map_or(&[], Vec::as_slice),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureShape {
    D2,
    D2Array,
    Cube,
    D3,
}

impl TextureShape {
    /// The kind of binding that holds a texture of this shape whole.
    fn kind(self) -> TextureKind {
        match self {
            Self::D2 => TextureKind::D2,
            Self::D2Array => TextureKind::D2Array,
            Self::Cube => TextureKind::Cube,
            Self::D3 => TextureKind::D3,
        }
    }

    /// The shape a binding of `kind` holds whole.
    pub(crate) fn of(kind: TextureKind) -> Self {
        match kind {
            TextureKind::D2 => Self::D2,
            TextureKind::D2Array => Self::D2Array,
            TextureKind::Cube => Self::Cube,
            TextureKind::D3 => Self::D3,
        }
    }
}

/// Why there is no texture.
#[derive(Clone, Debug, PartialEq)]
pub enum TextureFault {
    /// The bytes do not make a picture. Final for this key, and said once with
    /// the source's name ([`TextureCache::failures`]).
    Unreadable(String),
    /// The pixels are another version by now. A texture that is there stays;
    /// whoever shows it is about to be told, and asks with a new key.
    Changed,
    /// The card had no room. Tried again when the cache has let something go,
    /// in the next app frame, and then every 120.
    OutOfMemory,
    /// Whoever wanted it went away while it was read.
    Cancelled,
}

/// What a draw is told when it asks for a texture.
#[derive(Clone, Debug)]
pub enum TextureLookup {
    Ready(Arc<CachedTexture>),
    /// A speculative request did not fit. Never returned for visible work.
    Deferred,
    /// Being read, decoded or made.
    Pending,
    /// There is none, or none that a binding of this kind holds: bind the zero
    /// picture of the kind ([`TextureCache::zero_of`]).
    Failed,
    OutOfMemory,
}

/// Who a texture is for. What is drawn now goes before what may be drawn soon.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Need {
    Warm,
    Visible,
}

/// A texture on the GPU, as a binding of `kind` holds it.
#[derive(Debug)]
pub struct CachedTexture {
    pub texture: Arc<GpuTexture>,
    pub kind: TextureKind,
    /// Whether a sampler may filter it: not a 32-bit float format on a device
    /// without `FLOAT32_FILTERABLE`.
    pub filterable: bool,
    /// The same texture for a binding of another kind, made when one asks:
    /// see [`Self::bound_as`].
    other: OnceLock<Arc<CachedTexture>>,
    // An alternate view keeps the backing and original view, never the
    // parent CachedTexture (which itself owns this alternate).
    original: Option<(TextureKind, Arc<GpuTexture>)>,
}

/// Either view can outlive eviction in an already prepared bind group.
/// Both links here are weak, and the original GPU allocation is charged
/// in full even when it was recovered via a single-layer view.
struct BoundBacking {
    root: std::sync::Weak<CachedTexture>,
    alternate: std::sync::Weak<CachedTexture>,
}

impl BoundBacking {
    fn of(root: &Arc<CachedTexture>) -> Self {
        Self { root: Arc::downgrade(root), alternate: root.other.get().map(Arc::downgrade).unwrap_or_default() }
    }

    fn live(&self) -> bool {
        self.root.strong_count() != 0 || self.alternate.strong_count() != 0
    }

    fn recover(&self) -> Option<Arc<CachedTexture>> {
        if let Some(root) = self.root.upgrade() {
            return Some(root);
        }
        let alternate = self.alternate.upgrade()?;
        let (kind, texture) = alternate.original.clone()?;
        Some(Arc::new(CachedTexture {
            texture, kind, filterable: alternate.filterable, other: OnceLock::from(alternate), original: None,
        }))
    }
}

impl CachedTexture {
    pub(crate) fn uploaded(gpu: &Gpu, texture: GpuTexture, shape: TextureShape) -> Result<Self, TextureFault> {
        match texture.format.sample_type(None, Some(gpu.features)) {
            Some(wgpu::TextureSampleType::Float { filterable }) => {
                Ok(Self { texture: Arc::new(texture), kind: shape.kind(), filterable, other: OnceLock::new(), original: None })
            }
            other => Err(TextureFault::Unreadable(format!("{:?} samples as {other:?}, and shaders read floats", texture.format))),
        }
    }

    /// `self` for a binding of `kind`; `None` where it holds no such thing, and
    /// the binding reads zeros.
    ///
    /// The games bind a texture's one view to whatever the shader declares. A
    /// 2D fetch from an array reads its first slice: Halo 4 makes one
    /// `TEXTURE2DARRAY` view of an array bitmap from slice 0 (`halo4_tag_test`
    /// 0x1408D2B30), and Valhalla's launch pad streams read the four layers of
    /// `light_streaks_02` through a `texture2D`. A cube is six slices to the
    /// card, +X the first. A flat picture is an array of one.
    pub(crate) fn bound_as(self: &Arc<Self>, kind: TextureKind) -> Option<Arc<Self>> {
        if self.kind == kind {
            return Some(Arc::clone(self));
        }
        match (self.kind, kind) {
            (TextureKind::D2Array | TextureKind::Cube, TextureKind::D2) | (TextureKind::D2, TextureKind::D2Array) => {
                Some(Arc::clone(self.other.get_or_init(|| Arc::new(self.first_layer(kind)))))
            }
            _ => None,
        }
    }

    /// Layer 0 of `self` through a view of its own.
    fn first_layer(&self, kind: TextureKind) -> Self {
        let whole = &self.texture;
        let view = whole.texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("bitmap, first layer"),
            dimension: Some(view_dimension(TextureShape::of(kind))),
            base_array_layer: 0,
            array_layer_count: Some(1),
            ..Default::default()
        });
        let [width, height, _] = whole.size;
        let texture = GpuTexture { texture: whole.texture.clone(), view, format: whole.format, size: [width, height, 1], mips: whole.mips };
        Self {
            texture: Arc::new(texture), kind, filterable: self.filterable, other: OnceLock::new(),
            original: Some((self.kind, Arc::clone(whole))),
        }
    }

    fn lookup(self: &Arc<Self>, kind: TextureKind) -> TextureLookup {
        self.bound_as(kind).map_or(TextureLookup::Failed, TextureLookup::Ready)
    }
}

/// A texture's bytes on the GPU: every level of every layer.
fn gpu_bytes(texture: &GpuTexture) -> u64 {
    let dimension = texture.texture.dimension();
    texture_bytes(texture.format, texture.size, texture.mips, dimension)
}

pub(super) fn texture_bytes(format: wgpu::TextureFormat, [width, height, layers]: [u32; 3], mips: u32, dimension: wgpu::TextureDimension) -> u64 {
    let (block_width, block_height) = format.block_dimensions();
    let block = u64::from(format.block_copy_size(None).unwrap_or(4));
    let volume = dimension == wgpu::TextureDimension::D3;
    let at = |side: u32, level: u32| side.checked_shr(level).unwrap_or(0).max(1);
    (0..mips.max(1))
        .map(|level| {
            let blocks = u64::from(at(width, level).div_ceil(block_width)) * u64::from(at(height, level).div_ceil(block_height));
            let layers = if volume { at(layers, level) } else { layers.max(1) };
            blocks * block * u64::from(layers)
        })
        .sum()
}

/// Reads, decodes and makes the texture of `source`. Any thread.
fn make(gpu: &Gpu, key: &TextureKey, source: &dyn TextureSource, wanted: impl FnOnce() -> bool) -> Result<CachedTexture, TextureFault> {
    #[cfg(not(feature = "test-support"))]
    let _ = key;
    let made = catch_unwind(AssertUnwindSafe(|| -> Result<CachedTexture, TextureFault> {
        let levels = source.load()?;
        // Dropping a GPU result does not undo Queue::write_texture: wgpu can
        // retain its upload buffers until a submission runs. If the request
        // died during decode, drop the CPU levels before creating or writing it.
        if !wanted() {
            return Err(TextureFault::Cancelled);
        }
        let texture = create_texture(gpu, &levels)?;
        #[cfg(feature = "test-support")]
        if *TRACE_IMAGES {
            // Logical payload, excluding driver padding. A successful write
            // may still be cancelled or declined before cache publication.
            let [w, h, d] = texture.size;
            let layers = if levels.shape == TextureShape::D3 { 1 } else { d };
            let mut content = DefaultHasher::new();
            for range in &levels.parts {
                if let Some(bytes) = levels.bytes.get(range.clone()) {
                    bytes.hash(&mut content);
                }
            }
            let name = key.tag().map_or("generated", |tag| tag.name.as_str());
            println!(
                "image_upload key={} bytes={} format={:?} source={:?} shape={:?} size={w}x{h}x{d} mips={} parts={} content={} name={name:?}",
                key.hash, gpu_bytes(&texture), texture.format, levels.format, levels.shape, texture.mips, layers * texture.mips, content.finish(),
            );
        }
        CachedTexture::uploaded(gpu, texture, levels.shape)
    }));
    let made = made.unwrap_or_else(|panic| Err(TextureFault::Unreadable(format!("its decode panicked: {}", panic_detail(panic.as_ref())))));
    made.map_err(|fault| match fault {
        TextureFault::Unreadable(why) => TextureFault::Unreadable(match source.name() {
            Some(name) => format!("{name}: {why}"),
            None => why,
        }),
        TextureFault::Changed | TextureFault::OutOfMemory | TextureFault::Cancelled => fault,
    })
}

// ---------------------------------------------------------------------------
// Workers

/// Nothing panics while it holds one of these locks, and what they guard is
/// whole after every statement.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A texture asked for.
struct Job {
    key: TextureKey,
    /// Which request: a cancelled one must not answer a later one of the same
    /// key.
    generation: u64,
    bytes: u64,
    source: Arc<dyn TextureSource>,
}

/// A texture made, or why not.
struct Finished {
    key: TextureKey,
    generation: u64,
    /// Zero for a fault; otherwise the higher of the load estimate and the
    /// texture's logical GPU size.
    bytes: u64,
    made: Result<CachedTexture, TextureFault>,
}

struct Running {
    bytes: u64,
    need: Need,
    wanted: bool,
    /// Logical backing bytes, set by the worker as soon as it holds a GPU
    /// result, even while it is still outside the work lock.
    #[cfg(feature = "test-support")]
    completed_gpu_bytes: Option<Arc<AtomicU64>>,
}

/// One oversized job consumes the entire budget (and then some), without a
/// large estimate affecting the arithmetic when other reservations go away.
fn charge(bytes: u64) -> u64 {
    bytes.clamp(1, AT_WORK + 1)
}

#[derive(Default)]
struct Work {
    visible: VecDeque<Job>,
    warm: VecDeque<Job>,
    /// Running generations, marked false when their owner no longer needs them.
    running: HashMap<u64, Running>,
    finished_visible: VecDeque<Finished>,
    finished_warm: VecDeque<Finished>,
    /// Bytes of what is being made and of both finished queues.
    held: u64,
    closed: bool,
}

impl Work {
    /// The next job, unless it does not fit beside what is held. A job that
    /// exceeds its budget can go alone, including when it was only warmed.
    fn next_job(&mut self) -> Option<Job> {
        let (queue, need, max_bytes, max_jobs) = if self.visible.is_empty() {
            (&mut self.warm, Need::Warm, AT_WORK / 2, JOBS_AT_WORK / 2)
        } else {
            (&mut self.visible, Need::Visible, AT_WORK, JOBS_AT_WORK)
        };
        let bytes = charge(queue.front()?.bytes);
        let jobs = self.running.len() + self.finished_visible.len() + self.finished_warm.len();
        if jobs >= max_jobs || (jobs > 0 && self.held + bytes > max_bytes) {
            return None;
        }
        let job = queue.pop_front()?;
        self.held += bytes;
        self.running.insert(job.generation, Running {
            bytes: job.bytes,
            need,
            wanted: true,
            #[cfg(feature = "test-support")]
            completed_gpu_bytes: (*TRACE_RESIDENCY).then(Arc::default),
        });
        Some(job)
    }

    fn finish(&mut self, key: TextureKey, generation: u64, made: Result<CachedTexture, TextureFault>) -> bool {
        let running = self.running.remove(&generation).expect("only a running request can finish");
        self.held -= charge(running.bytes);
        if !running.wanted || self.closed {
            return false;
        }
        let bytes = made.as_ref().map_or(0, |texture| running.bytes.max(gpu_bytes(&texture.texture)));
        self.held += charge(bytes);
        let finished = match running.need {
            Need::Visible => &mut self.finished_visible,
            Need::Warm => &mut self.finished_warm,
        };
        finished.push_back(Finished { key, generation, bytes, made });
        true
    }
}

#[derive(Default)]
struct Shared {
    work: Mutex<Work>,
    /// There is a job, room for one, or an end.
    wake: Condvar,
    on_done: Mutex<Option<DoneHook>>,
}

impl Shared {
    fn done(&self) {
        // Not under the lock: the hook is the host's.
        let hook = lock(&self.on_done).clone();
        if let Some(hook) = hook {
            hook();
        }
    }

    /// A worker's life.
    fn run(&self, gpu: &Gpu) {
        loop {
            #[cfg(feature = "test-support")]
            let completed_gpu_bytes;
            let job = {
                let mut work = lock(&self.work);
                loop {
                    if work.closed {
                        return;
                    }
                    if let Some(job) = work.next_job() {
                        #[cfg(feature = "test-support")]
                        {
                            completed_gpu_bytes = if *TRACE_RESIDENCY {
                                work.running[&job.generation].completed_gpu_bytes.clone()
                            } else {
                                None
                            };
                        }
                        break job;
                    }
                    work = self.wake.wait(work).unwrap_or_else(PoisonError::into_inner);
                }
            };
            let Job { key, generation, source, .. } = job;
            let made = make(gpu, &key, &*source, || {
                let work = lock(&self.work);
                !work.closed && work.running.get(&generation).is_some_and(|running| running.wanted)
            });
            #[cfg(feature = "test-support")]
            if let (Some(bytes), Ok(texture)) = (&completed_gpu_bytes, &made) {
                bytes.store(gpu_bytes(&texture.texture), Ordering::Relaxed);
            }
            drop(source);
            let mut work = lock(&self.work);
            let held = work.held;
            let finished = work.finish(key, generation, made);
            let made_room = work.held < held;
            drop(work);
            if made_room {
                self.wake.notify_all();
            }
            if finished {
                self.done();
            }
        }
    }
}

/// The threads that make textures.
struct Workers {
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
}

impl Workers {
    /// `None`: no thread was wanted, or none started.
    fn new(gpu: &Gpu, threads: usize) -> Option<Self> {
        let shared = Arc::<Shared>::default();
        let threads: Vec<JoinHandle<()>> = (0..threads)
            .filter_map(|number| {
                let (shared, gpu) = (Arc::clone(&shared), gpu.clone());
                std::thread::Builder::new().name(format!("texture decoder {number}")).spawn(move || shared.run(&gpu)).ok()
            })
            .collect();
        (!threads.is_empty()).then_some(Self { shared, threads })
    }

    fn ask(&self, job: Job, need: Need) {
        let mut work = lock(&self.shared.work);
        match need {
            Need::Visible => work.visible.push_back(job),
            Need::Warm => work.warm.push_back(job),
        }
        drop(work);
        self.shared.wake.notify_one();
    }

    /// A warmed request is drawn by now. Keep its generation and reservation
    /// whether it is queued, running or waiting to be published.
    fn hurry(&self, generation: u64) {
        let mut work = lock(&self.shared.work);
        if let Some(running) = work.running.get_mut(&generation) {
            running.need = Need::Visible;
        } else if let Some(at) = work.finished_warm.iter().position(|done| done.generation == generation)
            && let Some(done) = work.finished_warm.remove(at)
        {
            work.finished_visible.push_back(done);
        } else if let Some(at) = work.warm.iter().position(|job| job.generation == generation)
            && let Some(job) = work.warm.remove(at)
        {
            work.visible.push_back(job);
            drop(work);
            self.shared.wake.notify_all();
        }
    }

    /// Drops the requests that `gone` names, begun or not. A worker already
    /// in an upload drops its result without waiting for another frame.
    fn cancel(&self, gone: impl Fn(u64) -> bool) {
        let mut work = lock(&self.shared.work);
        let Work { visible, warm, running, finished_visible, finished_warm, held, .. } = &mut *work;
        visible.retain(|job| !gone(job.generation));
        warm.retain(|job| !gone(job.generation));
        for (generation, running) in running {
            if gone(*generation) {
                running.wanted = false;
            }
        }
        for finished in [finished_visible, finished_warm] {
            finished.retain(|done| {
                let stays = !gone(done.generation);
                if !stays {
                    *held -= charge(done.bytes);
                }
                stays
            });
        }
        drop(work);
        self.shared.wake.notify_all();
    }

    /// What is finished, visible results first. Take the first result even if
    /// it exceeds `most`, then stop before exceeding that many bytes. The hook
    /// is called for what stays behind: a paused view may have used up the
    /// workers' own call while it still shows the picture before.
    fn take(&self, most: u64) -> Vec<Finished> {
        let mut work = lock(&self.shared.work);
        let mut taken = Vec::new();
        let mut bytes = 0u64;
        loop {
            let finished = if work.finished_visible.is_empty() { &mut work.finished_warm } else { &mut work.finished_visible };
            let Some(next) = finished.front() else { break };
            if !taken.is_empty() && bytes.saturating_add(next.bytes) > most {
                break;
            }
            let done = finished.pop_front().expect("the front result fits");
            bytes = bytes.saturating_add(done.bytes);
            work.held -= charge(done.bytes);
            taken.push(done);
        }
        let more = !work.finished_visible.is_empty() || !work.finished_warm.is_empty();
        drop(work);
        if !taken.is_empty() {
            self.shared.wake.notify_all();
        }
        if more {
            self.shared.done();
        }
        taken
    }

    /// At binding time use only spare publication capacity. Do not wait
    /// for the work lock, overtake other visible results or consume warm ones.
    fn take_visible(&self, mut remaining: u64) -> Vec<Finished> {
        let Ok(mut work) = self.shared.work.try_lock() else { return Vec::new() };
        let mut taken = Vec::new();
        while let Some(next) = work.finished_visible.front() {
            if next.bytes > remaining {
                break;
            }
            remaining -= next.bytes;
            let done = work.finished_visible.pop_front().expect("the front result fits");
            work.held -= charge(done.bytes);
            taken.push(done);
        }
        drop(work);
        if !taken.is_empty() {
            self.shared.wake.notify_all();
        }
        taken
    }
}

impl Drop for Workers {
    fn drop(&mut self) {
        lock(&self.shared.work).closed = true;
        self.shared.wake.notify_all();
        for thread in self.threads.drain(..) {
            // A decode's panic is caught where it is made; none is left here.
            drop(thread.join());
        }
    }
}

// ---------------------------------------------------------------------------
// The cache

/// A texture that was asked for and is not there, and the tabs that asked.
struct Waiting {
    state: State,
    owners: Owners,
}

enum State {
    /// With the workers. `tries`: how often it found no memory before.
    Asked { generation: u64, need: Need, tries: u32, reserved: u64 },
    /// Until app frame `again`, or until the cache has let something go since
    /// `freed`.
    NoMemory { again: u64, freed: u64, tries: u32, need: Need },
    /// Until app frame `again`, unless the new key comes first.
    Changed { again: u64 },
    /// For good.
    Failed { why: Arc<str> },
}

/// Textures on the GPU.
pub struct TextureCache {
    /// After accounting for the other caches and the views. Required
    /// requests can exceed this; speculative requests cannot.
    room: u64,
    /// Load hints arrive before the view has allocated its frame graph.
    /// A declined hint may still be needed by the first real draw.
    deferred_warm: bool,
    reserved: u128,
    reservations: usize,
    /// Unspent part of the normal publication allowance, shared by all
    /// views in this app frame. Only the regular drain can admit oversize.
    late_room: u64,
    #[cfg(feature = "test-support")]
    frame_uses: std::collections::HashSet<u64>,
    #[cfg(feature = "test-support")]
    evicted_pending: Option<Arc<AtomicU64>>,
    #[cfg(any(test, feature = "test-support"))]
    requested: Option<std::collections::HashSet<TextureKey>>,
    gpu: Gpu,
    held: LruStore<TextureKey, Arc<CachedTexture>>,
    /// Only weak references, local to the device. Material groups can
    /// outlive an LRU entry; avoid duplicating their GPU allocation.
    bound: HashMap<TextureKey, BoundBacking>,
    opening: HashMap<TextureKey, u32>,
    opening_visible: Option<u64>,
    waiting: HashMap<TextureKey, Waiting>,
    /// `None`: a texture is made where it is first asked for.
    workers: Option<Workers>,
    /// The last request's number.
    generation: u64,
    owner: Option<OwnerId>,
    app_frame: Option<u64>,
    /// Counts the times the cache let something go: memory for those that
    /// found none.
    freed: u64,
    /// Counts budget trims that reclaimed at least one entry. Closing an
    /// unrelated tab does not indicate memory pressure.
    trims: u64,
    zeros: [OnceLock<Arc<CachedTexture>>; 4],
}

impl TextureCache {
    /// A cache on `gpu` that makes textures on `workers` threads. Without any,
    /// each is made where it is first asked for.
    pub fn new(gpu: &Gpu, workers: usize) -> Self {
        Self {
            room: u64::MAX,
            deferred_warm: false,
            reserved: 0,
            reservations: 0,
            late_room: 0,
            #[cfg(feature = "test-support")]
            frame_uses: Default::default(),
            #[cfg(feature = "test-support")]
            evicted_pending: (*TRACE_RESIDENCY).then(Arc::default),
            #[cfg(any(test, feature = "test-support"))]
            requested: std::env::var_os("BABOON_RESIDENCY").map(|_| Default::default()),
            gpu: gpu.clone(),
            held: LruStore::default(),
            bound: HashMap::new(),
            opening: HashMap::new(),
            opening_visible: None,
            waiting: HashMap::new(),
            workers: Workers::new(gpu, workers),
            generation: 0,
            owner: None,
            app_frame: None,
            freed: 0,
            trims: 0,
            zeros: Default::default(),
        }
    }

    /// `hook` is called from now on by a worker that finished a texture, and by
    /// [`Self::upload_finished`] when it leaves some for the next frame: the
    /// host asks for another frame.
    pub fn on_done(&self, hook: DoneHook) {
        if let Some(workers) = &self.workers {
            *lock(&workers.shared.on_done) = Some(hook);
        }
    }

    /// Starts an app frame, one pass of the host over all its views: what is
    /// used from here on stays through it.
    pub fn begin_frame(&mut self, app_frame: u64) {
        // Said again by a second view of the frame, it must not give free what
        // the first one uses.
        if self.app_frame.replace(app_frame) != Some(app_frame) {
            self.late_room = TAKEN_PER_FRAME;
            self.held.begin_frame();
            if app_frame.is_multiple_of(32) && !self.bound.is_empty() {
                self.bound.retain(|_, backing| backing.live());
            }
            if self.opening_visible.is_some_and(|first| app_frame.saturating_sub(first) >= 120) {
                self.opening_visible = None;
                self.opening = HashMap::new();
            }
            #[cfg(feature = "test-support")]
            self.frame_uses.clear();
        }
    }

    pub(crate) fn set_room(&mut self, room: u64) {
        self.room = room;
    }

    /// During a load the target layout and camera ranking aren't known yet.
    /// Leave space for both before uploading large, unranked images. Keep
    /// small effect and animation inputs eligible for longer. No limits here
    /// apply to the warm frame's sorted list or to required draws.
    pub(crate) fn hint(&mut self, texture: &MaterialTexture, kind: TextureKind) {
        let room = self.room;
        let reserve = (room / 2).min(512 << 20);
        let small = texture.source.backing_bytes() <= 1 << 20;
        self.room -= if small { reserve / 2 } else { reserve };
        self.get(texture, kind, Need::Warm);
        self.room = room;
    }

    pub(crate) fn reserve_targets(&mut self, bytes: u64) -> u64 {
        let original = self.room;
        self.room = original.saturating_sub(bytes);
        original
    }

    fn fits(&self, bytes: u64) -> bool {
        self.reservations < JOBS_AT_WORK
            && self.reserved + u128::from(bytes) <= u128::from(self.room.saturating_sub(self.held.bytes()))
    }

    pub(crate) fn opening_is_tight(&mut self, targets: u64) -> bool {
        self.opening = HashMap::new();
        self.opening_visible = None;
        self.deferred_warm || !self.fits(targets)
    }

    /// The opening camera can influence speculative placement only.
    /// Never evict a visible or pinned image to make room for a hint.
    pub(crate) fn prefer_opening(&mut self, mut priorities: HashMap<TextureKey, u32>, images: &[(MaterialTexture, TextureKind)], targets: u64) {
        let mut allowance = self.room.saturating_sub(targets);
        let mut selected = HashMap::new();
        let mut missing = 0;
        for (image, _) in images {
            let Some(rank) = priorities.remove(&image.key) else { continue };
            let bytes = image.source.backing_bytes().max(1);
            if bytes <= allowance {
                allowance -= bytes;
                if !self.held.contains(&image.key) && !self.waiting.contains_key(&image.key) {
                    missing += bytes;
                }
                selected.insert(image.key.clone(), rank);
            }
            if selected.len() == JOBS_AT_WORK {
                break;
            }
        }
        #[cfg(feature = "test-support")]
        if *TRACE_RESIDENCY {
            for (key, rank) in &selected {
                println!("opening key={} rank={rank}", key.hash);
            }
        }
        self.opening = selected;
        if missing > 0 {
            let reserved = self.reserved.min(u128::from(self.room)) as u64;
            let limit = self.room.saturating_sub(targets).saturating_sub(reserved).saturating_sub(missing);
            self.trim_images(limit, true);
        }
    }

    fn now(&self) -> u64 {
        self.app_frame.unwrap_or(0)
    }

    /// The texture for a binding of `kind`. Asks for it if it is not there;
    /// visible needs go before warmed ones. Never waits, unless the cache has
    /// no workers.
    pub fn get(&mut self, texture: &MaterialTexture, kind: TextureKind, need: Need) -> TextureLookup {
        #[cfg(any(test, feature = "test-support"))]
        if need == Need::Visible && let Some(keys) = &mut self.requested && !keys.contains(&texture.key) {
            keys.insert(texture.key.clone());
        }
        let result = if let Some(held) = self.held.lookup(&texture.key, need == Need::Visible) {
            held.lookup(kind)
        } else if let Some(reused) = self.restore(&texture.key, kind, need) {
            reused
        } else {
            self.ask(texture, kind, need)
        };
        #[cfg(feature = "test-support")]
        if *TRACE_IMAGES && need == Need::Visible && self.frame_uses.insert(texture.key.hash) {
            image_event(self.now(), "use", &texture.key, 0);
        }
        result
    }

    fn restore(&mut self, key: &TextureKey, kind: TextureKind, need: Need) -> Option<TextureLookup> {
        let texture = self.bound.remove(key)?.recover()?;
        let bytes = gpu_bytes(&texture.texture);
        if need == Need::Warm && !self.fits(bytes) {
            self.bound.insert(key.clone(), BoundBacking::of(&texture));
            return Some(TextureLookup::Deferred);
        }
        let mut owners = Owners::default();
        owners.note(self.owner);
        image_event(self.now(), "restore", key, bytes);
        Some(self.held.admit(key.clone(), texture, bytes, owners, need == Need::Visible).lookup(kind))
    }

    #[cold]
    fn ask(&mut self, texture: &MaterialTexture, kind: TextureKind, need: Need) -> TextureLookup {
        if let Some(waiting) = self.waiting.get_mut(&texture.key) {
            waiting.owners.note(self.owner);
            if let State::Asked { generation, need: asked, .. } = &mut waiting.state {
                if need > *asked {
                    *asked = need;
                    if let Some(workers) = &self.workers {
                        workers.hurry(*generation);
                    }
                }
                return TextureLookup::Pending;
            }
        }
        let tries = match self.due(&texture.key, need) {
            Ok(tries) => tries,
            Err(until_then) => return until_then,
        };
        // Reserve once per generation, including queued and unpublished
        // work. Charge one byte even for a missing or zero-sized estimate.
        let reserved = texture.source.backing_bytes().max(1);
        if need == Need::Warm && !self.fits(reserved) {
            self.deferred_warm = true;
            image_event(self.now(), "skip", &texture.key, reserved);
            // A warm binding is never submitted. Do not create a failed
            // cache entry or an OOM retry timer for a declined hint.
            return TextureLookup::Deferred;
        }
        if self.workers.is_none() {
            let gpu = self.gpu.clone();
            return self.make_here(&gpu, texture, kind, tries, need);
        }
        let mut owners = self.forget(&texture.key);
        owners.note(self.owner);
        self.generation += 1;
        let generation = self.generation;
        if let Some(workers) = &self.workers {
            let (key, source) = (texture.key.clone(), Arc::clone(&texture.source));
            workers.ask(Job { key, generation, bytes: source.bytes() as u64, source }, need);
        }
        self.reserved += u128::from(reserved);
        self.reservations += 1;
        self.waiting.insert(texture.key.clone(), Waiting { state: State::Asked { generation, need, tries, reserved }, owners });
        TextureLookup::Pending
    }

    /// Whether a texture that is not there is to be made now, and how often it
    /// found no memory; else what is answered until then.
    fn due(&self, key: &TextureKey, need: Need) -> Result<u32, TextureLookup> {
        let now = self.now();
        match self.waiting.get(key).map(|waiting| &waiting.state) {
            None => Ok(0),
            Some(State::Asked { .. }) => Err(TextureLookup::Pending),
            // A failed speculative upload must neither trigger recovery nor
            // consume the first retry of a draw that actually needs it.
            Some(State::NoMemory { need: Need::Warm, .. }) if need == Need::Visible => Ok(0),
            Some(State::NoMemory { freed, .. }) if need == Need::Warm && *freed == self.freed => Err(TextureLookup::Deferred),
            Some(State::NoMemory { again, freed, tries, .. }) if now >= *again || *freed != self.freed => Ok(*tries),
            Some(State::NoMemory { .. }) => Err(TextureLookup::OutOfMemory),
            Some(State::Changed { again }) if now >= *again => Ok(0),
            Some(State::Changed { .. } | State::Failed { .. }) => Err(TextureLookup::Failed),
        }
    }

    /// Takes back a request, begun or not; who made it.
    fn forget(&mut self, key: &TextureKey) -> Owners {
        let Some(Waiting { state, owners }) = self.waiting.remove(key) else { return Owners::default() };
        if let (State::Asked { generation, reserved, .. }, Some(workers)) = (state, &self.workers) {
            self.reserved -= u128::from(reserved);
            self.reservations -= 1;
            workers.cancel(|asked| asked == generation);
        }
        owners
    }

    fn make_here(&mut self, gpu: &Gpu, texture: &MaterialTexture, kind: TextureKind, tries: u32, need: Need) -> TextureLookup {
        let mut owners = self.forget(&texture.key);
        owners.note(self.owner);
        let made = make(gpu, &texture.key, &*texture.source, || true);
        self.settle(texture.key.clone(), made, owners, tries, need);
        if let Some(held) = self.held.lookup(&texture.key, need == Need::Visible) {
            return held.lookup(kind);
        }
        // Nothing is noted of a cancelled one: the next draw asks again.
        self.due(&texture.key, need).err().unwrap_or(TextureLookup::Pending)
    }

    /// Notes how a request ended.
    fn settle(&mut self, key: TextureKey, made: Result<CachedTexture, TextureFault>, owners: Owners, tries: u32, need: Need) {
        let state = match made {
            Ok(texture) => {
                let bytes = gpu_bytes(&texture.texture);
                // A resize or another pane may have claimed this space
                // during decode. Never displace required work at publication.
                if need == Need::Warm && bytes > self.room.saturating_sub(self.held.bytes()) {
                    image_event(self.now(), "skip", &key, bytes);
                    self.trims += 1;
                    return;
                }
                image_event(self.now(), "publish", &key, bytes);
                self.held.admit(key, Arc::new(texture), bytes, owners, need == Need::Visible);
                return;
            }
            Err(TextureFault::Cancelled) => return,
            Err(TextureFault::Unreadable(why)) => State::Failed { why: why.into() },
            Err(TextureFault::Changed) => State::Changed { again: self.now() + TRY_AGAIN },
            Err(TextureFault::OutOfMemory) => {
                let wait = if tries == 0 { 1 } else { TRY_AGAIN };
                State::NoMemory { again: self.now() + wait, freed: self.freed, tries: tries.saturating_add(1), need }
            }
        };
        self.waiting.insert(key, Waiting { state, owners });
    }

    /// As [`Self::get`], made on this thread when it is not there, also while a
    /// worker is at it. For a HUD, whose pictures are made again as it is edited
    /// and which would blink for the frames a worker takes; for tests and shots.
    pub fn get_now(&mut self, gpu: &Gpu, texture: &MaterialTexture, kind: TextureKind) -> TextureLookup {
        #[cfg(any(test, feature = "test-support"))]
        if let Some(keys) = &mut self.requested && !keys.contains(&texture.key) {
            keys.insert(texture.key.clone());
        }
        if let Some(held) = self.held.get(&texture.key) {
            return held.lookup(kind);
        }
        if let Some(reused) = self.restore(&texture.key, kind, Need::Visible) {
            return reused;
        }
        let tries = match self.waiting.get(&texture.key).map(|waiting| &waiting.state) {
            Some(State::Asked { tries, .. }) => *tries,
            None | Some(State::NoMemory { .. } | State::Changed { .. } | State::Failed { .. }) => match self.due(&texture.key, Need::Visible) {
                Ok(tries) => tries,
                Err(until_then) => {
                    if let Some(waiting) = self.waiting.get_mut(&texture.key) {
                        waiting.owners.note(self.owner);
                    }
                    return until_then;
                }
            },
        };
        self.make_here(gpu, texture, kind, tries, Need::Visible)
    }

    /// Takes over what the workers finished, up to 96 MiB a call except that
    /// the first result always goes through. True: a texture or the end of
    /// the wait for one is new.
    pub fn upload_finished(&mut self, gpu: &Gpu) -> bool {
        debug_assert_eq!(gpu.id, self.gpu.id, "a cache belongs to the device it was made on");
        self.take_finished(TAKEN_PER_FRAME)
    }

    /// Only overlap requests with draw preparation after a real trim.
    /// On a device without workers an early lookup would block the caller.
    pub(crate) fn overlap_refills(&self) -> bool {
        (self.trims != 0 || self.deferred_warm) && self.workers.is_some() && self.late_room != 0
    }

    /// Called once the real material bindings and their overrides are known.
    /// A hit is still touched by the normal lookup. Do not replace a live
    /// weak backing with another upload.
    pub(crate) fn start_refill(&mut self, texture: &MaterialTexture, kind: TextureKind) -> bool {
        if self.held.contains(&texture.key) {
            return false;
        }
        if self.restore(&texture.key, kind, Need::Visible).is_some() {
            return false;
        }
        matches!(self.ask(texture, kind, Need::Visible), TextureLookup::Pending)
    }

    pub(crate) fn publish_refills(&mut self) {
        if let Some(workers) = &self.workers && self.late_room > 0 {
            let ready = workers.take_visible(self.late_room);
            #[cfg(feature = "test-support")]
            if *TRACE_IMAGES && !ready.is_empty() {
                println!("image_refill frame={} published={} bytes={}", self.now(), ready.len(), ready.iter().map(|done| done.bytes).sum::<u64>());
            }
            self.publish(ready);
        }
    }

    fn take_finished(&mut self, most: u64) -> bool {
        let Some(workers) = &self.workers else { return false };
        let finished = workers.take(most);
        if !finished.is_empty() && !self.opening.is_empty() {
            // Geometry and frame targets can grow while workers decode.
            // Make room once per batch, solely from unused distant hints.
            let incoming: u64 = finished.iter().filter(|job| self.opening.contains_key(&job.key))
                .filter_map(|job| job.made.as_ref().ok()).map(|image| gpu_bytes(&image.texture)).sum();
            if incoming != 0 {
                self.trim_images(self.room.saturating_sub(incoming), true);
            }
        }
        self.publish(finished)
    }

    fn publish(&mut self, finished: Vec<Finished>) -> bool {
        let mut new = false;
        for Finished { key, generation, made, bytes } in finished {
            self.late_room = self.late_room.saturating_sub(bytes);
            // Its tab may have closed, and the same key been asked for again,
            // while the worker was at it: a request takes its own answer only.
            let Entry::Occupied(waiting) = self.waiting.entry(key) else { continue };
            let State::Asked { generation: asked, tries, need, reserved } = waiting.get().state else { continue };
            if asked != generation {
                continue;
            }
            let (key, Waiting { owners, .. }) = waiting.remove_entry();
            self.reserved -= u128::from(reserved);
            self.reservations -= 1;
            new |= !matches!(made, Err(TextureFault::Cancelled));
            self.settle(key, made, owners, tries, need);
        }
        new
    }

    /// How many textures are on their way to the owner that draws now
    /// ([`Self::set_owner`]), to all of them when none does.
    pub fn pending(&self) -> usize {
        self.waiting
            .values()
            .filter(|waiting| matches!(waiting.state, State::Asked { .. }))
            .filter(|waiting| self.owner.is_none_or(|owner| waiting.owners.has(owner)))
            .count()
    }

    /// Every texture that cannot be made, by its source's name and why, sorted.
    pub fn failures(&self) -> Vec<Arc<str>> {
        let mut failures: Vec<Arc<str>> = self
            .waiting
            .values()
            .filter_map(|waiting| match &waiting.state {
                State::Failed { why } => Some(Arc::clone(why)),
                State::Asked { .. } | State::NoMemory { .. } | State::Changed { .. } => None,
            })
            .collect();
        failures.sort_unstable();
        failures.dedup();
        failures
    }

    pub fn held_bytes(&self) -> u64 {
        self.held.bytes()
    }

    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn residency(&self) -> (usize, u64, u64, u64) {
        (self.held.len(), self.held.reclaimable_bytes(), self.held.stats.evicted_bytes, self.held.stats.inserts)
    }

    /// Visible/warm reserved bytes (0–1); queued bytes/count (2–3), running
    /// bytes/count (4–5), finished bytes/count (6–7); the finished results'
    /// logical GPU backing bytes (8); and evicted bytes awaiting a queue
    /// completion callback (9). All zero unless frame residency is enabled.
    ///
    /// Reservations overlap the work stages and only cover wanted requests.
    /// Queued and running bytes are load estimates. Finished bytes are the
    /// greater of the load estimate and the backing size; faults count as
    /// finished with zero bytes. A successful result still on a worker counts
    /// as finished as soon as the worker records its backing size. Evicted
    /// bytes can overlap backings still held by material bindings.
    #[cfg(feature = "test-support")]
    pub(crate) fn pressure(&self) -> [u64; 10] {
        let mut pressure = [0u64; 10];
        let Some(evicted_pending) = &self.evicted_pending else { return pressure };
        for waiting in self.waiting.values() {
            if let State::Asked { need, reserved, .. } = waiting.state {
                let slot = match need {
                    Need::Visible => 0,
                    Need::Warm => 1,
                };
                pressure[slot] = pressure[slot].saturating_add(reserved);
            }
        }
        if let Some(workers) = &self.workers {
            let work = lock(&workers.shared.work);
            for job in work.visible.iter().chain(&work.warm) {
                pressure[2] = pressure[2].saturating_add(job.bytes);
                pressure[3] += 1;
            }
            for running in work.running.values() {
                let gpu_bytes = running.completed_gpu_bytes.as_ref().map_or(0, |bytes| bytes.load(Ordering::Relaxed));
                if gpu_bytes == 0 {
                    pressure[4] = pressure[4].saturating_add(running.bytes);
                    pressure[5] += 1;
                } else {
                    pressure[6] = pressure[6].saturating_add(running.bytes.max(gpu_bytes));
                    pressure[7] += 1;
                    pressure[8] = pressure[8].saturating_add(gpu_bytes);
                }
            }
            for done in work.finished_visible.iter().chain(&work.finished_warm) {
                pressure[6] = pressure[6].saturating_add(done.bytes);
                pressure[7] += 1;
                if let Ok(texture) = &done.made {
                    pressure[8] = pressure[8].saturating_add(gpu_bytes(&texture.texture));
                }
            }
        }
        pressure[9] = evicted_pending.load(Ordering::Relaxed);
        pressure
    }

    /// Texture backings still named by persistent material groups, but
    /// absent from this cache. Count a texture once across views and panes.
    #[cfg(feature = "test-support")]
    pub(crate) fn bound_only_bytes<'a>(&'a self, views: impl Iterator<Item = &'a wgpu::Texture>) -> u64 {
        #[allow(clippy::mutable_key_type, reason = "wgpu textures hash by handle identity")]
        let mut known: std::collections::HashSet<_> = self.held.inventory()
            .map(|(_, value, ..)| &value.texture.texture)
            .chain(self.zeros.iter().filter_map(OnceLock::get).map(|value| &value.texture.texture))
            .collect();
        views.filter(|texture| known.insert(*texture)).map(|texture| {
            let size = texture.size();
            texture_bytes(texture.format(), [size.width, size.height, size.depth_or_array_layers], texture.mip_level_count(), texture.dimension())
        }).sum()
    }

    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn texture_allocations(&self, top: usize) -> TextureAllocationReport {
        let mut entries: Vec<_> = self.held.inventory().collect();
        entries.sort_unstable_by_key(|&(_, _, made, _)| made);
        #[expect(clippy::mutable_key_type, reason = "wgpu Texture hashes the stable resource identity, independent of its mutable contents")]
        let mut allocations = HashMap::new();
        for (key, cached, made, reclaimable) in entries {
            // `wgpu::Texture` compares and hashes its underlying handle,
            // including across cloned handles wrapped in different views.
            let texture = &cached.texture.texture;
            let (_, allocation) = allocations.entry(texture).or_insert_with(|| {
                let size = texture.size();
                let format = texture.format();
                let dimension = texture.dimension();
                let mips = texture.mip_level_count();
                let bytes = texture_bytes(format, [size.width, size.height, size.depth_or_array_layers], mips, dimension);
                (made, TextureAllocation {
                    bytes, format, dimension, size, mips, reclaimable: true, requested: false, sources: Vec::new(), view_kinds: Vec::new(),
                })
            });
            allocation.reclaimable &= reclaimable;
            allocation.requested |= self.requested.as_ref().is_some_and(|keys| keys.contains(key));
            allocation.sources.push(match &key.names {
                Names::Bitmap { tag, pixels, image, view, .. } => TextureAllocationSource::Bitmap {
                    tag: tag.clone(), pixels: *pixels, image: *image, view: *view,
                },
                Names::Made { name, number } => TextureAllocationSource::Made { name: Arc::clone(name), number: *number },
            });
            for kind in [Some(cached.kind), cached.other.get().map(|view| view.kind)].into_iter().flatten() {
                if !allocation.view_kinds.contains(&kind) {
                    allocation.view_kinds.push(kind);
                }
            }
        }
        let mut allocations: Vec<_> = allocations.into_values().collect();
        allocations.sort_unstable_by_key(|(made, allocation)| (std::cmp::Reverse(allocation.bytes), *made));
        TextureAllocationReport {
            allocation_count: allocations.len(),
            total_bytes: allocations.iter().map(|(_, allocation)| allocation.bytes).sum(),
            reclaimable_bytes: allocations.iter().filter(|(_, allocation)| allocation.reclaimable).map(|(_, allocation)| allocation.bytes).sum(),
            requested_bytes: allocations.iter().filter(|(_, allocation)| allocation.requested).map(|(_, allocation)| allocation.bytes).sum(),
            top: allocations.into_iter().take(top).map(|(_, allocation)| allocation).collect(),
        }
    }

    /// Lets go of textures until at most `bytes` are held: the longest unused
    /// first, none that was used in this app frame, no more than needed. What
    /// two visible views use never goes: then more is held than the budget
    /// allows, and [`Self::held_bytes`] says so.
    pub fn free_down_to(&mut self, bytes: u64) -> Released {
        self.trim_images(bytes, false)
    }

    pub(super) fn free_unranked_down_to(&mut self, bytes: u64) -> Released {
        if self.opening.is_empty() {
            return Released::default();
        }
        self.trim_images(bytes, true)
    }

    pub(crate) fn opening_shown(&mut self) {
        if !self.opening.is_empty() && self.opening_visible.is_none() {
            self.opening_visible = Some(self.now());
        }
    }

    fn trim_images(&mut self, bytes: u64, opening_only: bool) -> Released {
        let now = self.now();
        let prefer = |key: &TextureKey, warm: bool| {
            if opening_only {
                return (warm && !self.opening.contains_key(key)).then_some(0);
            }
            Some(if warm { self.opening.get(key).copied().unwrap_or_default() } else { 0 })
        };
        let released = self.held.free_observing(bytes, prefer, |key, value, size| {
            image_event(now, "evict", &key, size);
            if self.bound.len() < JOBS_AT_WORK && (Arc::strong_count(value) > 1
                || value.other.get().is_some_and(|view| Arc::strong_count(view) > 1))
            {
                self.bound.insert(key, BoundBacking::of(value));
            }
        });
        self.trims += u64::from(released.entries != 0);
        self.note_freed(released)
    }

    pub(crate) fn trims(&self) -> u64 {
        self.trims
    }

    fn note_freed(&mut self, released: Released) -> Released {
        if released.entries > 0 {
            self.freed += 1;
            #[cfg(feature = "test-support")]
            if let Some(evicted_pending) = &self.evicted_pending {
                // Count the batch until the queue reports completion. This
                // estimates GPU retention; it does not hold texture handles
                // or measure when the driver frees an allocation.
                let evicted_pending = Arc::clone(evicted_pending);
                let bytes = released.bytes;
                evicted_pending.fetch_add(bytes, Ordering::Relaxed);
                self.gpu.queue.on_submitted_work_done(move || {
                    evicted_pending.fetch_sub(bytes, Ordering::Relaxed);
                });
            }
        }
        released
    }

    /// What is asked for from now on is `owner`'s (`None`: no tab's, and kept
    /// for good).
    pub fn set_owner(&mut self, owner: Option<OwnerId>) {
        self.owner = owner;
        self.held.set_owner(owner);
    }

    /// Lets go of what only `owner` used, a closed tab: its textures, its
    /// failures, and its requests, those not begun never read.
    pub fn release(&mut self, owner: OwnerId) -> Released {
        self.opening.clear();
        self.bound.retain(|_, backing| backing.live());
        let mut cancelled = Vec::new();
        self.waiting.retain(|_, waiting| {
            let gone = waiting.owners.release(owner);
            if let State::Asked { generation, reserved, .. } = waiting.state
                && gone
            {
                self.reserved -= u128::from(reserved);
                self.reservations -= 1;
                cancelled.push(generation);
            }
            !gone
        });
        if let Some(workers) = &self.workers
            && !cancelled.is_empty()
        {
            cancelled.sort_unstable();
            workers.cancel(|asked| cancelled.binary_search(&asked).is_ok());
        }
        let before = self.held.bytes();
        let entries = self.held.release(owner) as u32;
        if self.held.bytes() == 0 && self.waiting.is_empty() {
            self.deferred_warm = false;
        }
        self.note_freed(Released { entries, bytes: before - self.held.bytes() })
    }

    /// One texel of zero in every channel, alpha too: what a binding reads that
    /// has no texture, or one of another kind.
    ///
    /// The games bind a texture's view whatever kind the shader declares
    /// (halo3.dll 0x18028827C, atlas_tag_test 0x14090DF20). Direct3D 11 defines
    /// no result for that; it is read here like a slot with nothing bound, which
    /// gives 0 in every component. Outside the budget.
    pub fn zero_of(&self, gpu: &Gpu, kind: TextureKind) -> Arc<CachedTexture> {
        let kept = match kind {
            TextureKind::D2 => &self.zeros[0],
            TextureKind::D2Array => &self.zeros[1],
            TextureKind::Cube => &self.zeros[2],
            TextureKind::D3 => &self.zeros[3],
        };
        if let Some(zero) = kept.get() {
            return Arc::clone(zero);
        }
        let mut made = None;
        let kept_well = create(gpu, || made = Some(zero_texture(gpu, kind))).is_ok();
        // One that found no memory is a texture that cannot be drawn with, and
        // the next draw makes another.
        let zero = Arc::new(made.unwrap_or_else(|| zero_texture(gpu, kind)));
        if kept_well { Arc::clone(kept.get_or_init(|| zero)) } else { zero }
    }
}

/// wgpu fills a texture that nothing was written to with zeros.
fn zero_texture(gpu: &Gpu, kind: TextureKind) -> CachedTexture {
    let shape = TextureShape::of(kind);
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let layers = if shape == TextureShape::Cube { 6 } else { 1 };
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("zero"),
        size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: layers },
        mip_level_count: 1,
        sample_count: 1,
        dimension: if shape == TextureShape::D3 { wgpu::TextureDimension::D3 } else { wgpu::TextureDimension::D2 },
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor { label: Some("zero"), dimension: Some(view_dimension(shape)), ..Default::default() });
    let texture = GpuTexture { texture, view, format, size: [1, 1, layers], mips: 1 };
    CachedTexture { texture: Arc::new(texture), kind, filterable: true, other: OnceLock::new(), original: None }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::mpsc::{Receiver, Sender, channel};
    use std::time::Duration;

    use blam_tags::StoreId;
    use blam_tags::tag_files::TagFileName;

    use crate::harness::device::gpu_for;
    use crate::rasterizer::SamplerState;
    use crate::rasterizer::rasterizer_readback::{read_back, read_back_rgba8};

    /// A 4 × 4 picture whose layers have a color each.
    #[derive(Debug)]
    struct Layers {
        shape: TextureShape,
        colors: Vec<[u8; 4]>,
    }

    impl TextureSource for Layers {
        fn load(&self) -> Result<TextureLevels, TextureFault> {
            let layers = self.colors.len();
            // A volume's slices are one part.
            let (parts, one) = if self.shape == TextureShape::D3 { (1, layers * 64) } else { (layers, 64) };
            Ok(TextureLevels {
                format: wgpu::TextureFormat::Rgba8Unorm,
                shape: self.shape,
                width: 4,
                height: 4,
                layers: layers as u32,
                mips: 1,
                bytes: TextureBytes::Owned(self.colors.iter().flat_map(|color| color.repeat(16)).collect()),
                parts: (0..parts).map(|part| part * one..(part + 1) * one).collect(),
            })
        }

        fn bytes(&self) -> usize {
            self.colors.len() * 64
        }
    }

    const RED: [u8; 4] = [255, 0, 0, 255];
    const BLUE: [u8; 4] = [0, 0, 255, 255];

    fn texture(number: u64, source: impl TextureSource + 'static) -> MaterialTexture {
        MaterialTexture { key: TextureKey::of_made("test", number), sampler: SamplerState::wrap(), source: Arc::new(source) }
    }

    fn flat(number: u64, color: [u8; 4]) -> MaterialTexture {
        texture(number, Layers { shape: TextureShape::D2, colors: vec![color] })
    }

    fn job(generation: u64, bytes: u64) -> Job {
        let MaterialTexture { key, source, .. } = flat(generation, RED);
        Job { key, generation, bytes, source }
    }

    #[test]
    fn texture_bytes_rounds_bc_blocks_and_only_shrinks_depth_for_volumes() {
        use wgpu::{TextureDimension as D, TextureFormat as F};

        assert_eq!(texture_bytes(F::Bc1RgbaUnorm, [8, 8, 6], 4, D::D2), (32 + 8 + 8 + 8) * 6);
        assert_eq!(texture_bytes(F::R8Unorm, [4, 4, 4], 3, D::D2), 64 + 16 + 4);
        assert_eq!(texture_bytes(F::R8Unorm, [4, 4, 4], 3, D::D3), 64 + 8 + 1);
    }

    #[test]
    fn allocation_report_counts_the_full_backing_once_and_does_not_touch_the_lru() {
        let Some(gpu) = gpu_for("texture_allocation_report") else { return };
        let mut cache = TextureCache::new(gpu, 0);
        cache.requested = Some(Default::default());
        let view = TextureView { kind: TextureKind::D2Array, signed: false, layer: None };
        let store = StoreId::of(std::path::Path::new("cache-test-kit"), None, None);
        let tag = TagKey::of(store, &TagFileName::new(u32::from_be_bytes(*b"bitm"), "bitmap", "test/atlas"));
        let key = TextureKey::of_bitmap(&tag, PixelId(7), 3, view);
        let array = MaterialTexture {
            key,
            sampler: SamplerState::wrap(),
            source: Arc::new(Layers { shape: TextureShape::D2Array, colors: vec![RED, BLUE] }),
        };
        // Even through the flat binding, this allocation contains both layers.
        let TextureLookup::Ready(first_layer) = cache.get(&array, TextureKind::D2, Need::Visible) else { panic!("array missing") };
        assert_eq!(first_layer.texture.size, [4, 4, 1]);
        let alias = TextureKey::of_made("first layer alias", 0);
        cache.held.insert(alias.clone(), first_layer, 64);
        for number in [1, 2] {
            assert!(matches!(cache.get(&flat(number, RED), TextureKind::D2, Need::Visible), TextureLookup::Ready(_)));
        }
        cache.begin_frame(1);
        cache.held.pin(&alias);
        let stats = cache.held.stats;

        let report = cache.texture_allocations(2);
        assert_eq!((report.allocation_count, report.total_bytes, report.reclaimable_bytes), (3, 256, 128));
        assert_eq!(report.top.len(), 2);
        assert_eq!(report.requested_bytes, 256);
        let largest = &report.top[0];
        assert_eq!(largest.bytes, 128);
        assert_eq!(largest.format, wgpu::TextureFormat::Rgba8Unorm);
        assert_eq!(largest.dimension, wgpu::TextureDimension::D2);
        assert_eq!(largest.size, wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 2 });
        assert_eq!(largest.mips, 1);
        assert!(!largest.reclaimable);
        assert_eq!(largest.view_kinds, [TextureKind::D2Array, TextureKind::D2]);
        assert_eq!(largest.sources, [
            TextureAllocationSource::Bitmap { tag, pixels: PixelId(7), image: 3, view },
            TextureAllocationSource::Made { name: "first layer alias".into(), number: 0 },
        ]);
        assert_eq!(report.top[1].sources, [TextureAllocationSource::Made { name: "test".into(), number: 1 }]);
        assert_eq!(cache.held.stats, stats);
        let totals_only = cache.texture_allocations(0);
        assert!(totals_only.top.is_empty());
        assert_eq!(totals_only.total_bytes, 256);

        cache.held.unpin(&alias);
        assert_eq!(cache.texture_allocations(usize::MAX).reclaimable_bytes, 256);
        assert_eq!(cache.free_down_to(0).entries, 4);
        assert_eq!(cache.texture_allocations(1).allocation_count, 0);
    }

    #[test]
    fn initial_decoder_count_can_be_selected_independently() {
        use crate::cache::{Budget, ResourceCaches};
        use crate::render::views::render_view::ViewportResources;

        let Some(gpu) = gpu_for("initial_texture_worker_count") else { return };
        let mut caches = ResourceCaches::with_texture_workers(gpu, Budget::default(), 0);
        assert!(caches.textures.workers.is_none());
        assert!(matches!(caches.textures.get(&flat(1, RED), TextureKind::D2, Need::Visible), TextureLookup::Ready(_)));
        let caches = ResourceCaches::with_texture_workers(gpu, Budget::default(), 1);
        assert_eq!(caches.textures.workers.as_ref().map(|workers| workers.threads.len()), Some(1));
        let viewport = ViewportResources::with_texture_workers(gpu, wgpu::TextureFormat::Rgba8Unorm, 0);
        assert_eq!(viewport.texture_allocations(10).allocation_count, 0);
    }

    #[test]
    fn warm_jobs_leave_room_for_visible_work_and_an_oversize_job_goes_alone() {
        let workers = Workers { shared: Arc::default(), threads: Vec::new() };
        workers.ask(job(1, AT_WORK / 2), Need::Warm);
        workers.ask(job(2, 1), Need::Warm);
        let warm = lock(&workers.shared.work).next_job().unwrap();
        assert!(lock(&workers.shared.work).next_job().is_none(), "warm work cannot use the visible reserve");

        workers.ask(job(3, AT_WORK / 2), Need::Visible);
        workers.ask(job(4, u64::MAX), Need::Visible);
        let visible = lock(&workers.shared.work).next_job().unwrap();
        assert_eq!(visible.generation, 3);
        assert!(lock(&workers.shared.work).next_job().is_none(), "the oversize job waits even with warm work queued");

        workers.cancel(|generation| generation == warm.generation);
        let mut work = lock(&workers.shared.work);
        assert_eq!(work.held, AT_WORK, "cancellation does not release a running reservation early");
        assert!(!work.finish(warm.key, warm.generation, Err(TextureFault::Cancelled)));
        assert!(work.finish(visible.key, visible.generation, Err(TextureFault::OutOfMemory)));
        assert_eq!(work.held, 1, "only the result slot of the failed load remains");
        assert!(work.next_job().is_none());
        drop(work);

        assert_eq!(workers.take(0).len(), 1, "the failure is handed off even with no byte allowance");
        let mut work = lock(&workers.shared.work);
        let oversized = work.next_job().unwrap();
        assert_eq!(oversized.generation, 4);
        assert!(work.next_job().is_none());
        assert!(work.finish(oversized.key, oversized.generation, Err(TextureFault::OutOfMemory)));
        drop(work);
        workers.cancel(|generation| generation == 4);
        let mut work = lock(&workers.shared.work);
        assert_eq!(work.held, 0, "cancellation also drops a completed reservation");
        let small = work.next_job().unwrap();
        assert_eq!(small.generation, 2);
        work.warm.push_back(job(5, AT_WORK / 2 + 1));
        assert!(work.next_job().is_none());
        assert!(work.finish(small.key, small.generation, Err(TextureFault::OutOfMemory)));
        drop(work);
        assert_eq!(workers.take(0).len(), 1);
        assert_eq!(lock(&workers.shared.work).next_job().unwrap().generation, 5, "oversize warm work can also go alone");
    }

    #[test]
    fn the_job_limit_also_counts_zero_estimates_and_failed_results() {
        let mut work = Work::default();
        for generation in 0..=JOBS_AT_WORK / 2 {
            work.warm.push_back(job(generation as u64, 0));
        }
        for _ in 0..JOBS_AT_WORK / 2 {
            let warm = work.next_job().unwrap();
            assert!(work.finish(warm.key, warm.generation, Err(TextureFault::OutOfMemory)));
        }
        assert_eq!(work.held, (JOBS_AT_WORK / 2) as u64);
        assert!(work.next_job().is_none());
        for generation in (JOBS_AT_WORK / 2 + 1)..=JOBS_AT_WORK {
            work.visible.push_back(job(generation as u64, 0));
            assert!(work.next_job().is_some());
        }
        work.visible.push_back(job(JOBS_AT_WORK as u64 + 1, 0));
        assert_eq!(work.held, JOBS_AT_WORK as u64);
        assert!(work.next_job().is_none());
    }

    #[test]
    fn promoting_a_running_or_finished_texture_changes_publication_order() {
        let workers = Workers { shared: Arc::default(), threads: Vec::new() };
        for generation in 1..=5 {
            workers.ask(job(generation, 1), Need::Warm);
        }
        let mut work = lock(&workers.shared.work);
        for _ in 1..=4 {
            let started = work.next_job().unwrap();
            assert!(work.finish(started.key, started.generation, Err(TextureFault::OutOfMemory)));
        }
        let running = work.next_job().unwrap();
        assert_eq!(running.generation, 5);
        drop(work);

        workers.hurry(2);
        workers.hurry(4);
        workers.hurry(running.generation);
        let mut work = lock(&workers.shared.work);
        assert_eq!(work.held, 5, "promotion does not change reservations");
        assert!(work.finish(running.key, running.generation, Err(TextureFault::OutOfMemory)));
        drop(work);

        workers.cancel(|generation| matches!(generation, 3 | 4));
        assert_eq!(lock(&workers.shared.work).held, 3, "both finished queues release cancelled reservations");
        let order: Vec<_> = workers.take(0).into_iter().map(|done| done.generation).collect();
        assert_eq!(order, [2, 5, 1]);
        assert_eq!(lock(&workers.shared.work).held, 0);
    }

    #[test]
    fn a_ready_texture_is_charged_for_its_gpu_bytes_when_the_estimate_is_low() {
        let Some(gpu) = gpu_for("a_ready_texture_is_charged_for_its_gpu_bytes_when_the_estimate_is_low") else { return };
        let workers = Workers { shared: Arc::default(), threads: Vec::new() };
        for (generation, need) in [(1, Need::Warm), (2, Need::Visible)] {
            workers.ask(job(generation, 1), need);
            let started = lock(&workers.shared.work).next_job().unwrap();
            let made = make(gpu, &started.key, &*started.source, || true);
            assert!(made.is_ok());
            assert!(lock(&workers.shared.work).finish(started.key, started.generation, made));
        }
        assert_eq!(lock(&workers.shared.work).held, 128);
        {
            let _busy = lock(&workers.shared.work);
            assert!(workers.take_visible(128).is_empty(), "late publication cannot wait on the workers");
        }
        assert!(workers.take_visible(63).is_empty(), "the late drain has no oversized allowance");
        assert_eq!(lock(&workers.shared.work).held, 128);
        let first: Vec<_> = workers.take(1).into_iter().map(|done| done.generation).collect();
        assert_eq!(first, [2], "only the over-budget visible texture goes through");
        assert_eq!(lock(&workers.shared.work).held, 64);
        assert!(workers.take_visible(64).is_empty(), "speculation stays behind the regular gate");
        let next: Vec<_> = workers.take(64).into_iter().map(|done| done.generation).collect();
        assert_eq!(next, [1]);
        assert_eq!(lock(&workers.shared.work).held, 0);
    }

    #[test]
    fn cancelled_decodes_do_not_reach_gpu_creation() {
        let Some(gpu) = gpu_for("cancelled_decodes_do_not_reach_gpu_creation") else { return };
        let invalid = Layers { shape: TextureShape::D2, colors: vec![RED, BLUE] };
        let key = TextureKey::of_made("invalid", 0);
        assert!(matches!(make(gpu, &key, &invalid, || false), Err(TextureFault::Cancelled)));
        assert!(matches!(make(gpu, &key, &invalid, || true), Err(TextureFault::Unreadable(_))));
    }

    /// Ends every load with the same fault, and counts them.
    #[derive(Debug)]
    struct Fails(TextureFault, Arc<AtomicU32>);

    impl TextureSource for Fails {
        fn load(&self) -> Result<TextureLevels, TextureFault> {
            self.1.fetch_add(1, Ordering::Relaxed);
            Err(self.0.clone())
        }

        fn bytes(&self) -> usize {
            1
        }

        fn name(&self) -> Option<Arc<str>> {
            Some(r"a\b.bitmap".into())
        }
    }

    /// Tells that a worker is at it, and waits for its gate before it loads.
    #[derive(Debug)]
    struct Gated {
        begun: Sender<()>,
        gate: Mutex<Receiver<()>>,
        picture: Layers,
    }

    impl TextureSource for Gated {
        fn load(&self) -> Result<TextureLevels, TextureFault> {
            let _ = self.begun.send(());
            let _ = lock(&self.gate).recv_timeout(Duration::from_secs(30));
            self.picture.load()
        }

        fn bytes(&self) -> usize {
            self.picture.bytes()
        }
    }

    /// Asks `cache` for texture `number` and waits until its one worker is at
    /// it; what lets it go on, and the texture.
    fn hold_worker(cache: &mut TextureCache, number: u64, color: [u8; 4]) -> (Sender<()>, MaterialTexture) {
        let ((open, gate), (begun, at_it)) = (channel(), channel());
        let held = texture(number, Gated { begun, gate: Mutex::new(gate), picture: Layers { shape: TextureShape::D2, colors: vec![color] } });
        assert!(matches!(cache.get(&held, TextureKind::D2, Need::Visible), TextureLookup::Pending));
        hear(&at_it);
        (open, held)
    }

    /// A cache with `threads` workers, and what hears each finished texture.
    fn on_workers(gpu: &Gpu, threads: usize) -> (TextureCache, Receiver<()>) {
        let cache = TextureCache::new(gpu, threads);
        let (tell, heard) = channel();
        let tell = Mutex::new(tell);
        cache.on_done(Arc::new(move || {
            let _ = lock(&tell).send(());
        }));
        (cache, heard)
    }

    fn hear(heard: &Receiver<()>) {
        heard.recv_timeout(Duration::from_secs(30)).expect("a worker answers");
    }

    fn color(gpu: &Gpu, lookup: &TextureLookup) -> [u8; 4] {
        let TextureLookup::Ready(texture) = lookup else { panic!("{lookup:?}") };
        let bytes = read_back_rgba8(gpu, &texture.texture);
        [bytes[0], bytes[1], bytes[2], bytes[3]]
    }

    /// One content has one key and one hash, however it was come by; another
    /// version, image, view or kit has another.
    #[test]
    fn a_key_names_the_pixels() {
        let tag = |kit: &str, name: &str| TagKey::of(StoreId::of(std::path::Path::new(kit), None, None), &TagFileName::new(0, "bitmap", name));
        let view = TextureView { kind: TextureKind::D2, signed: false, layer: None };
        let key = TextureKey::of_bitmap(&tag("kit-a", r"Shaders\Test"), PixelId(1), 0, view);
        let same = TextureKey::of_bitmap(&tag("kit-a", "shaders/test"), PixelId(1), 0, view);
        assert_eq!((&key, key.hash), (&same, same.hash));
        assert_eq!(key.tag(), Some(&tag("kit-a", r"shaders\test")));
        let packed = key.packed_vertex_light().unwrap();
        assert_eq!(same.packed_vertex_light().as_ref(), Some(&packed));
        assert_eq!(packed.tag(), key.tag());
        assert!(packed.packed_vertex_light().is_none());
        let others = [
            packed,
            TextureKey::of_bitmap(&tag("kit-b", r"shaders\test"), PixelId(1), 0, view),
            TextureKey::of_bitmap(&tag("kit-a", r"shaders\test"), PixelId(2), 0, view),
            TextureKey::of_bitmap(&tag("kit-a", r"shaders\test"), PixelId(1), 1, view),
            TextureKey::of_bitmap(&tag("kit-a", r"shaders\test"), PixelId(1), 0, TextureView { signed: true, ..view }),
            TextureKey::of_bitmap(&tag("kit-a", r"shaders\test"), PixelId(1), 0, TextureView { layer: Some(0), ..view }),
            TextureKey::of_made(r"shaders\test", 1),
        ];
        assert!(others.iter().all(|other| *other != key && other.hash != key.hash));
        assert_eq!(TextureKey::of_made("a", 1), TextureKey::of_made("a", 1));
        assert_ne!(TextureKey::of_made("a", 1), TextureKey::of_made("a", 2));
    }

    /// Bytes that make no picture are not read again, and are told by name.
    #[test]
    fn an_unreadable_picture_is_final() {
        let Some(gpu) = gpu_for("an_unreadable_picture_is_final") else { return };
        let mut cache = TextureCache::new(gpu, 0);
        let loads = Arc::new(AtomicU32::new(0));
        let broken = texture(1, Fails(TextureFault::Unreadable("too short".into()), Arc::clone(&loads)));
        cache.set_owner(Some(OwnerId(1)));
        for app_frame in [1, 2, 500] {
            cache.begin_frame(app_frame);
            assert!(matches!(cache.get(&broken, TextureKind::D2, Need::Visible), TextureLookup::Failed));
            assert!(matches!(cache.get_now(gpu, &broken, TextureKind::D2), TextureLookup::Failed));
        }
        assert_eq!(loads.load(Ordering::Relaxed), 1);
        assert_eq!(cache.failures(), [Arc::<str>::from(r"a\b.bitmap: too short")]);
        cache.release(OwnerId(1));
        assert!(cache.failures().is_empty(), "it goes with the last tab that asked");
    }

    #[test]
    fn speculative_oom_defers_until_visible_without_delaying_that_draw() {
        let Some(gpu) = gpu_for("speculative_oom") else { return };
        let mut cache = TextureCache::new(gpu, 0);
        let loads = Arc::new(AtomicU32::new(0));
        let refused = texture(1, Fails(TextureFault::OutOfMemory, Arc::clone(&loads)));
        for frame in [1, 2, 200] {
            cache.begin_frame(frame);
            assert!(matches!(cache.get(&refused, TextureKind::D2, Need::Warm), TextureLookup::Deferred));
        }
        assert_eq!(loads.load(Ordering::Relaxed), 1);
        assert!(matches!(cache.get(&refused, TextureKind::D2, Need::Visible), TextureLookup::OutOfMemory));
        assert_eq!(loads.load(Ordering::Relaxed), 2);
        cache.begin_frame(201);
        assert!(matches!(cache.get_now(gpu, &refused, TextureKind::D2), TextureLookup::OutOfMemory));
        assert_eq!(loads.load(Ordering::Relaxed), 3);
    }

    /// No memory: tried again in the next app frame, then after 120, and at
    /// once when the cache let something go.
    #[test]
    fn no_memory_is_tried_again() {
        let Some(gpu) = gpu_for("no_memory_is_tried_again") else { return };
        let mut cache = TextureCache::new(gpu, 0);
        let loads = Arc::new(AtomicU32::new(0));
        let refused = texture(1, Fails(TextureFault::OutOfMemory, Arc::clone(&loads)));
        for (app_frame, tried) in [(10, 1), (10, 1), (11, 2), (12, 2), (130, 2), (131, 3), (250, 3), (251, 4)] {
            cache.begin_frame(app_frame);
            assert!(matches!(cache.get(&refused, TextureKind::D2, Need::Visible), TextureLookup::OutOfMemory));
            assert_eq!(loads.load(Ordering::Relaxed), tried, "app frame {app_frame}");
        }
        assert!(cache.failures().is_empty(), "nothing is wrong with the picture");
        assert!(matches!(cache.get(&flat(2, RED), TextureKind::D2, Need::Visible), TextureLookup::Ready(_)));
        cache.begin_frame(252);
        assert_eq!(cache.free_down_to(0).entries, 1);
        assert!(matches!(cache.get(&refused, TextureKind::D2, Need::Visible), TextureLookup::OutOfMemory));
        assert_eq!(loads.load(Ordering::Relaxed), 5);
    }

    /// Changed pixels read zeros until the new key comes, and are looked at
    /// again now and then. A cancelled load leaves nothing behind.
    #[test]
    fn a_changed_or_cancelled_load_is_no_failure() {
        let Some(gpu) = gpu_for("a_changed_or_cancelled_load_is_no_failure") else { return };
        let mut cache = TextureCache::new(gpu, 0);
        let loads = Arc::new(AtomicU32::new(0));
        let changed = texture(1, Fails(TextureFault::Changed, Arc::clone(&loads)));
        for (app_frame, tried) in [(1, 1), (2, 1), (120, 1), (121, 2)] {
            cache.begin_frame(app_frame);
            assert!(matches!(cache.get(&changed, TextureKind::D2, Need::Visible), TextureLookup::Failed));
            assert_eq!(loads.load(Ordering::Relaxed), tried, "app frame {app_frame}");
        }
        let cancelled = texture(2, Fails(TextureFault::Cancelled, Arc::clone(&loads)));
        assert!(matches!(cache.get(&cancelled, TextureKind::D2, Need::Visible), TextureLookup::Pending));
        assert!(!cache.waiting.contains_key(&cancelled.key));
        assert!(cache.failures().is_empty());
        assert_eq!(cache.pending(), 0);
    }

    /// An array or a cube bound where the shader reads a flat texture gives its
    /// first layer, a flat one is an array of one, and every other kind has
    /// none: the binding reads zeros. The view is made once, with the texture.
    #[test]
    fn a_binding_of_another_kind_reads_the_first_layer_or_zeros() {
        let Some(gpu) = gpu_for("a_binding_of_another_kind_reads_the_first_layer_or_zeros") else { return };
        let mut cache = TextureCache::new(gpu, 0);
        let array = texture(1, Layers { shape: TextureShape::D2Array, colors: vec![RED, BLUE, BLUE, BLUE] });
        let cube = texture(2, Layers { shape: TextureShape::Cube, colors: vec![RED, BLUE, BLUE, BLUE, BLUE, BLUE] });
        let volume = texture(3, Layers { shape: TextureShape::D3, colors: vec![RED, BLUE] });
        let plain = flat(4, RED);
        let mut kind_of = |texture: &MaterialTexture, kind| match cache.get(texture, kind, Need::Visible) {
            TextureLookup::Ready(held) => {
                assert!(held.kind == kind && held.filterable);
                Some((held.texture.size[2], Arc::as_ptr(&held)))
            }
            TextureLookup::Failed => None,
            other => panic!("{other:?}"),
        };
        use TextureKind::{Cube, D2, D2Array, D3};
        assert_eq!(kind_of(&array, D2Array).map(|(layers, _)| layers), Some(4));
        assert_eq!(kind_of(&cube, Cube).map(|(layers, _)| layers), Some(6));
        assert_eq!(kind_of(&volume, D3).map(|(layers, _)| layers), Some(2));
        for (texture, kind) in [(&array, D2), (&cube, D2), (&plain, D2Array)] {
            let first = kind_of(texture, kind);
            assert_eq!(first.map(|(layers, _)| layers), Some(1));
            assert_eq!(first, kind_of(texture, kind), "kept, not made for each draw");
        }
        for (texture, kind) in [(&array, Cube), (&cube, D2Array), (&volume, D2), (&plain, Cube), (&plain, D3)] {
            assert_eq!(kind_of(texture, kind), None);
        }
        for (kind, layers) in [(D2, 1), (D2Array, 1), (Cube, 6), (D3, 1)] {
            let zero = cache.zero_of(gpu, kind);
            assert_eq!((zero.kind, zero.texture.size), (kind, [1, 1, layers]));
            assert!(Arc::ptr_eq(&zero, &cache.zero_of(gpu, kind)));
        }
        let zero = cache.zero_of(gpu, D2);
        assert_eq!(read_back_rgba8(gpu, &zero.texture), [0; 4]);
    }

    #[test]
    fn an_evicted_binding_can_return_in_the_requesting_frame() {
        let Some(gpu) = gpu_for("an_evicted_binding_can_return_in_the_requesting_frame") else { return };
        let (mut cache, heard) = on_workers(gpu, 1);
        let texture = flat(42, RED);
        cache.begin_frame(1);
        assert!(!cache.overlap_refills());
        assert!(matches!(cache.get_now(gpu, &texture, TextureKind::D2), TextureLookup::Ready(_)));
        cache.begin_frame(2);
        assert_eq!(cache.free_down_to(0).entries, 1);
        assert!(cache.overlap_refills());
        assert!(cache.start_refill(&texture, TextureKind::D2));
        assert!(cache.start_refill(&texture, TextureKind::D2));
        assert_eq!(cache.pending(), 1);
        hear(&heard);
        cache.publish_refills();
        assert_eq!(cache.pending(), 0);
        assert_eq!(cache.reserved, 0);
        assert_eq!(cache.late_room, TAKEN_PER_FRAME - cache.held_bytes());
        assert!(!cache.start_refill(&texture, TextureKind::D2));
        assert!(matches!(cache.get(&texture, TextureKind::D2, Need::Visible), TextureLookup::Ready(_)));
        assert_eq!(cache.free_down_to(0).entries, 0);
    }

    /// Two workers make the texel for texel same textures as this thread does.
    /// Asked twice, a texture is read once; one frame takes over the first and
    /// leaves what is past its bytes, and asks for the next frame.
    #[test]
    fn made_on_workers_the_texture_is_the_same() {
        let Some(gpu) = gpu_for("made_on_workers_the_texture_is_the_same") else { return };
        let textures: Vec<MaterialTexture> = (0..3u8).map(|n| flat(u64::from(n), [n * 50, 7, 255 - n, 9 + n])).collect();
        let (mut workers, heard) = on_workers(gpu, 2);
        let mut here = TextureCache::new(gpu, 0);
        for texture in &textures {
            for _ in 0..2 {
                assert!(matches!(workers.get(texture, TextureKind::D2, Need::Visible), TextureLookup::Pending));
            }
        }
        assert_eq!(workers.pending(), 3);
        for _ in &textures {
            hear(&heard);
        }
        assert!(workers.take_finished(1));
        assert_eq!(workers.pending(), 2, "one a frame at the least");
        hear(&heard);
        assert!(workers.upload_finished(gpu));
        assert_eq!(workers.pending(), 0);
        assert!(!workers.upload_finished(gpu) && heard.try_recv().is_err(), "nothing is left to come back for");
        for texture in &textures {
            let (TextureLookup::Ready(a), TextureLookup::Ready(b)) =
                (workers.get(texture, TextureKind::D2, Need::Visible), here.get(texture, TextureKind::D2, Need::Visible))
            else {
                panic!("both are there")
            };
            assert_eq!((a.texture.format, a.texture.size, a.texture.mips), (b.texture.format, b.texture.size, b.texture.mips));
            let read = |held: &CachedTexture| read_back(gpu, &held.texture.texture, wgpu::TextureAspect::All, 0, 0).expect("the texture reads back");
            assert_eq!(read(&a), read(&b));
        }
        assert_eq!(workers.held_bytes(), 3 * 64);
    }

    /// What is drawn goes before what is warmed, also when it was warmed first.
    #[test]
    fn visible_textures_are_made_first() {
        let Some(gpu) = gpu_for("visible_textures_are_made_first") else { return };
        let (mut cache, heard) = on_workers(gpu, 1);
        let (open, _) = hold_worker(&mut cache, 0, BLUE);
        for (number, need) in [(1, Need::Warm), (2, Need::Warm), (3, Need::Warm), (4, Need::Visible), (3, Need::Visible)] {
            assert!(matches!(cache.get(&flat(number, RED), TextureKind::D2, need), TextureLookup::Pending));
        }
        open.send(()).expect("the worker waits");
        for _ in 0..5 {
            hear(&heard);
        }
        let workers = cache.workers.as_ref().expect("it has one");
        let order: Vec<TextureKey> = workers.take(u64::MAX).into_iter().map(|done| done.key).collect();
        assert_eq!(order, [0, 4, 3, 1, 2].map(|number| TextureKey::of_made("test", number)));
    }

    /// A tab closes while a worker reads its texture, and another asks for the
    /// same key: the first one's result does not answer the second.
    #[test]
    fn a_cancelled_request_cannot_answer_a_later_one() {
        let Some(gpu) = gpu_for("a_cancelled_request_cannot_answer_a_later_one") else { return };
        let (mut cache, heard) = on_workers(gpu, 1);
        cache.set_owner(Some(OwnerId(10)));
        let (open, old) = hold_worker(&mut cache, 1, BLUE);
        assert_eq!(cache.release(OwnerId(10)), Released::default());
        assert_eq!(cache.pending(), 0);
        cache.set_owner(Some(OwnerId(20)));
        assert!(matches!(cache.get(&flat(1, RED), TextureKind::D2, Need::Visible), TextureLookup::Pending));
        open.send(()).expect("the worker waits");
        hear(&heard);
        let workers = cache.workers.as_ref().expect("it has one");
        let work = lock(&workers.shared.work);
        assert_eq!(work.finished_visible.len() + work.finished_warm.len(), 1, "the cancelled upload was dropped on its worker");
        drop(work);
        assert!(cache.upload_finished(gpu));
        assert_eq!(color(gpu, &cache.get(&old, TextureKind::D2, Need::Visible)), RED);
        assert_eq!(cache.release(OwnerId(20)), Released { entries: 1, bytes: 64 });
    }

    #[test]
    fn hints_leave_target_room_without_preventing_visible_promotion() {
        let Some(gpu) = gpu_for("warm_target_room") else { return };
        let mut cache = TextureCache::new(gpu, 0);
        cache.set_room(256);
        cache.set_owner(Some(OwnerId(7)));
        for key in 1..=4 {
            cache.hint(&flat(key, RED), TextureKind::D2);
        }
        assert_eq!(cache.held_bytes(), 192);
        assert_eq!(cache.room, 256);
        assert!(cache.opening_is_tight(64));
        let before = cache.reserve_targets(64);
        let missing = flat(4, RED);
        assert!(matches!(cache.get(&missing, TextureKind::D2, Need::Warm), TextureLookup::Deferred));
        assert!(matches!(cache.get(&missing, TextureKind::D2, Need::Visible), TextureLookup::Ready(_)));
        cache.set_room(before);
        assert_eq!(cache.release(OwnerId(7)).bytes, 256);
        assert!(!cache.opening_is_tight(64));
    }

    #[test]
    fn opening_preference_only_displaces_unused_warm_images() {
        let Some(gpu) = gpu_for("opening_preference") else { return };
        let mut cache = TextureCache::new(gpu, 0);
        cache.set_room(128);
        let (drawn, distant, near) = (flat(1, RED), flat(2, RED), flat(3, BLUE));
        cache.begin_frame(1);
        assert!(matches!(cache.get(&drawn, TextureKind::D2, Need::Visible), TextureLookup::Ready(_)));
        assert!(matches!(cache.get(&distant, TextureKind::D2, Need::Warm), TextureLookup::Ready(_)));
        cache.begin_frame(2);
        assert!(cache.opening_is_tight(64));
        cache.prefer_opening(HashMap::from([(near.key.clone(), 1)]), &[(near.clone(), TextureKind::D2)], 64);
        assert!(cache.held.contains(&drawn.key));
        assert!(!cache.held.contains(&distant.key));
        assert!(matches!(cache.get(&near, TextureKind::D2, Need::Warm), TextureLookup::Ready(_)));
        assert_eq!(cache.free_down_to(64).bytes, 64);
        assert!(cache.held.contains(&drawn.key));
        assert!(!cache.held.contains(&near.key));
        cache.opening_shown();
        cache.begin_frame(122);
        assert!(cache.opening.is_empty());
    }

    #[test]
    fn an_alternate_view_alone_restores_the_whole_array_without_a_new_upload() {
        let Some(gpu) = gpu_for("recover_array") else { return };
        let mut cache = TextureCache::new(gpu, 0);
        let array = texture(1, Layers { shape: TextureShape::D2Array, colors: vec![RED, BLUE] });
        cache.begin_frame(1);
        let TextureLookup::Ready(first) = cache.get(&array, TextureKind::D2, Need::Visible) else { panic!("missing") };
        cache.begin_frame(2);
        assert_eq!(cache.free_down_to(0).bytes, 128);
        assert_eq!(cache.bound[&array.key].root.strong_count(), 0);
        let TextureLookup::Ready(all) = cache.get(&array, TextureKind::D2Array, Need::Visible) else { panic!("missing") };
        assert_eq!(first.texture.texture, all.texture.texture);
        assert_eq!(cache.held_bytes(), 128);
        assert_eq!(all.texture.size, [4, 4, 2]);
        assert!(Arc::ptr_eq(&first, &all.bound_as(TextureKind::D2).unwrap()));
        let weak = Arc::downgrade(&all.texture);
        drop((all, first, cache));
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn a_live_binding_can_restore_its_backing_without_reloading_or_pinning_it() {
        let Some(gpu) = gpu_for("restore_bound_image") else { return };
        let mut cache = TextureCache::new(gpu, 0);
        let texture = flat(1, RED);
        cache.begin_frame(1);
        cache.set_owner(Some(OwnerId(1)));
        let TextureLookup::Ready(bound) = cache.get(&texture, TextureKind::D2, Need::Visible) else { panic!("missing") };
        cache.begin_frame(2);
        assert_eq!(cache.free_down_to(0).bytes, 64);
        cache.set_room(0);
        assert!(matches!(cache.get(&texture, TextureKind::D2, Need::Warm), TextureLookup::Deferred));
        cache.set_owner(Some(OwnerId(2)));
        let TextureLookup::Ready(again) = cache.get(&texture, TextureKind::D2, Need::Visible) else { panic!("missing") };
        assert!(Arc::ptr_eq(&bound, &again));
        assert_eq!(cache.held_bytes(), 64);
        assert_eq!(cache.release(OwnerId(1)).bytes, 0);
        assert_eq!(cache.free_down_to(0).bytes, 0);
        cache.begin_frame(3);
        assert_eq!(cache.free_down_to(0).bytes, 64);
        assert_eq!(color(gpu, &cache.get(&flat(2, BLUE), TextureKind::D2, Need::Visible)), BLUE);
        let weak = Arc::downgrade(&bound);
        drop((bound, again));
        assert!(weak.upgrade().is_none());
        assert!(cache.restore(&texture.key, TextureKind::D2, Need::Visible).is_none());
    }

    #[test]
    fn only_speculation_is_bounded_and_shared_requests_reserve_once() {
        let Some(gpu) = gpu_for("texture_admission") else { return };
        let (mut cache, heard) = on_workers(gpu, 1);
        let (a, b) = (flat(1, RED), flat(2, BLUE));
        cache.set_room(64);
        cache.set_owner(Some(OwnerId(1)));
        assert!(matches!(cache.get(&a, TextureKind::D2, Need::Warm), TextureLookup::Pending));
        hear(&heard);
        assert!(matches!(cache.get(&b, TextureKind::D2, Need::Warm), TextureLookup::Deferred));
        assert!(!cache.waiting.contains_key(&b.key));
        cache.set_owner(Some(OwnerId(2)));
        cache.set_room(0);
        assert!(matches!(cache.get(&a, TextureKind::D2, Need::Visible), TextureLookup::Pending));
        cache.release(OwnerId(1));
        assert_eq!((cache.reservations, cache.reserved), (1, 64));
        assert!(cache.upload_finished(gpu));
        assert_eq!(color(gpu, &cache.get(&a, TextureKind::D2, Need::Visible)), RED);
        assert!(matches!(cache.get(&b, TextureKind::D2, Need::Visible), TextureLookup::Pending));
        hear(&heard);
        assert!(cache.upload_finished(gpu));
        assert_eq!(color(gpu, &cache.get(&b, TextureKind::D2, Need::Visible)), BLUE);
        assert_eq!(cache.free_down_to(0).bytes, 0);
        assert_eq!((cache.reservations, cache.reserved), (0, 0));
        cache.release(OwnerId(2));
        cache.set_room(64);
        cache.set_owner(Some(OwnerId(3)));
        assert!(matches!(cache.get(&b, TextureKind::D2, Need::Warm), TextureLookup::Pending));
        cache.release(OwnerId(3));
        assert_eq!((cache.reservations, cache.reserved), (0, 0));
    }

    /// A tab waits only for the textures it asked for, a shared one among
    /// them; with no tab drawing, all count.
    #[test]
    fn a_tab_waits_only_for_its_own_textures() {
        let Some(gpu) = gpu_for("a_tab_waits_only_for_its_own_textures") else { return };
        let (mut cache, _heard) = on_workers(gpu, 1);
        for (number, tabs) in [(0, vec![1]), (1, vec![1, 2]), (2, vec![2]), (3, vec![2])] {
            for tab in tabs {
                cache.set_owner(Some(OwnerId(tab)));
                assert!(matches!(cache.get(&flat(number, RED), TextureKind::D2, Need::Warm), TextureLookup::Pending));
            }
        }
        for (owner, waits) in [(Some(OwnerId(1)), 2), (Some(OwnerId(2)), 3), (Some(OwnerId(9)), 0), (None, 4)] {
            cache.set_owner(owner);
            assert_eq!(cache.pending(), waits, "{owner:?}");
        }
    }

    /// Two views of one app frame over a budget that holds neither keep what
    /// they use, frame after frame; what both stop using goes, the longest
    /// unused first.
    #[test]
    fn two_views_over_the_budget_keep_their_textures() {
        let Some(gpu) = gpu_for("two_views_over_the_budget_keep_their_textures") else { return };
        let mut cache = TextureCache::new(gpu, 0);
        let textures = [flat(1, RED), flat(2, BLUE)];
        let mut first = Vec::new();
        for app_frame in 1..4 {
            for texture in &textures {
                cache.begin_frame(app_frame);
                let TextureLookup::Ready(held) = cache.get(texture, TextureKind::D2, Need::Visible) else { panic!("made here") };
                first.push(Arc::as_ptr(&held));
            }
            assert_eq!(cache.free_down_to(0), Released::default());
        }
        assert_eq!((first[0], first[1]), (first[4], first[5]), "made once");
        assert_eq!(cache.trims(), 0, "an over-budget frame alone is not an eviction");
        assert_eq!(cache.held_bytes(), 128);
        cache.begin_frame(4);
        assert!(matches!(cache.get(&textures[1], TextureKind::D2, Need::Visible), TextureLookup::Ready(_)));
        assert_eq!(cache.free_down_to(0), Released { entries: 1, bytes: 64 });
        assert_eq!(cache.trims(), 1);
    }

    /// A picture asked for now is made here, though a worker was asked before.
    #[test]
    fn asked_for_now_a_texture_does_not_wait_for_a_worker() {
        let Some(gpu) = gpu_for("asked_for_now_a_texture_does_not_wait_for_a_worker") else { return };
        let (mut cache, heard) = on_workers(gpu, 1);
        let (open, _) = hold_worker(&mut cache, 0, BLUE);
        let texture = flat(1, RED);
        assert!(matches!(cache.get(&texture, TextureKind::D2, Need::Visible), TextureLookup::Pending));
        assert_eq!(color(gpu, &cache.get_now(gpu, &texture, TextureKind::D2)), RED);
        assert_eq!(cache.pending(), 1);
        open.send(()).expect("the worker waits");
        hear(&heard);
        assert!(cache.upload_finished(gpu));
        assert_eq!(cache.pending(), 0);
        assert_eq!(cache.held_bytes(), 128);
    }
}
