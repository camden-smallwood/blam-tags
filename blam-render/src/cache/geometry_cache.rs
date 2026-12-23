//! The vertices and indices of drawn meshes on the GPU, under the budget.
//!
//! A mesh is a few ranges of shared bytes ([`MeshDesc`]). Each
//! [`GeometryBuffer`] is one GPU buffer, known by its [`BufferId`], however
//! many meshes lie in it and however many scenes are built from it. A
//! [`GpuMesh`] only says where in those buffers a mesh lies.
//!
//! The cache holds no bytes of the meshes: what it let go of is written again
//! from the mesh that asks.

use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use blam_tags::render_geometry::{BufferId, GeometryBuffer, IndexFormat, IndexRange, VertexRange};
use blam_tags::render_geometry::buffer::BufferLifetime;

use crate::cache::cache_budget::{Owners, Released};
use crate::rasterizer::rasterizer_vertex_definitions::{StreamStep, VertexLayout};
use crate::rasterizer::{CreateError, Gpu, VertexLayoutId, create};
use crate::render::render_mesh::{MeshDesc, StreamDesc};
use crate::render::views::render_view_frame::OwnerId;

#[cfg(feature = "test-support")]
static TRACE_RESIDENCY: std::sync::LazyLock<bool> =
    std::sync::LazyLock::new(|| std::env::var_os("BLAM_FRAME_RESIDENCY").is_some_and(|value| value == "1"));

/// A part of a GPU buffer: `offset` for `set_vertex_buffer`, `size` bytes from
/// there. The index buffer of a mesh is bound whole.
#[derive(Clone, Debug)]
pub struct MeshBinding {
    pub buffer: Arc<wgpu::Buffer>,
    pub offset: u64,
    pub size: u64,
}

/// Where a mesh lies on the GPU.
#[derive(Debug)]
pub struct GpuMesh {
    pub vertices: MeshBinding,
    pub indices: MeshBinding,
    pub index_format: wgpu::IndexFormat,
    /// Added to the first index of every draw: parts count from the mesh's
    /// first index, and the buffer holds other meshes too.
    pub first_index: u32,
    /// In the order of [`MeshDesc::streams`]. One without data is bound to
    /// zeros.
    pub streams: Vec<MeshBinding>,
    layout: VertexLayoutId,
}

impl GpuMesh {
    /// [`MeshDesc::layout_id`], hashed once.
    pub fn layout_id(&self) -> VertexLayoutId {
        self.layout
    }
}

pub enum MeshLookup {
    Ready(Arc<GpuMesh>),
    /// The device had no memory for one of its buffers: worth another try when
    /// something was let go of.
    OutOfMemory,
}

/// Where a range of a mesh lies: buffer, first byte or index, how many.
type Place = (BufferId, u32, u32);

fn vertex_place(range: &VertexRange) -> Place {
    (range.buffer.id(), range.offset, range.len)
}

fn index_place(range: &IndexRange) -> Place {
    (range.buffer.id(), range.first, range.count)
}

fn stream_place(stream: &StreamDesc) -> Option<Place> {
    stream.data.as_ref().map(vertex_place)
}

/// What tells one mesh from another: where its bytes lie and how they are
/// read. It names buffers and does not hold them.
struct MeshPlaces {
    layout: VertexLayout,
    vertices: Place,
    indices: (Place, IndexFormat),
    streams: Vec<(VertexLayout, StreamStep, Option<Place>)>,
}

impl MeshPlaces {
    fn of(mesh: &MeshDesc) -> Self {
        Self {
            layout: mesh.layout.clone(),
            vertices: vertex_place(&mesh.vertices),
            indices: (index_place(&mesh.indices), mesh.indices.format),
            streams: mesh.streams.iter().map(|stream| (stream.layout.clone(), stream.step, stream_place(stream))).collect(),
        }
    }

    fn are_of(&self, mesh: &MeshDesc) -> bool {
        self.vertices == vertex_place(&mesh.vertices)
            && self.indices == (index_place(&mesh.indices), mesh.indices.format)
            && self.streams.len() == mesh.streams.len()
            && self
                .streams
                .iter()
                .zip(&mesh.streams)
                .all(|((layout, step, place), stream)| *place == stream_place(stream) && *step == stream.step && *layout == stream.layout)
            && self.layout == mesh.layout
    }

    fn buffers(&self) -> impl Iterator<Item = BufferId> + '_ {
        let streams = self.streams.iter().filter_map(|(_, _, place)| *place);
        [self.vertices, self.indices.0].into_iter().chain(streams).map(|(buffer, _, _)| buffer)
    }

    /// Finds the few meshes that can be `mesh`; layouts hardly ever differ
    /// where the places are the same.
    fn hash(mesh: &MeshDesc) -> u64 {
        let mut hasher = DefaultHasher::new();
        vertex_place(&mesh.vertices).hash(&mut hasher);
        index_place(&mesh.indices).hash(&mut hasher);
        for stream in &mesh.streams {
            stream_place(stream).hash(&mut hasher);
        }
        hasher.finish()
    }
}

struct HeldMesh {
    places: MeshPlaces,
    mesh: Arc<GpuMesh>,
    /// The frame and the tab its buffers are noted as used by.
    used: (u64, Option<OwnerId>),
}

struct HeldBuffer {
    source: BufferLifetime,
    /// Why wgpu refused it, if it did: then nobody asks for it again.
    buffer: Result<Arc<wgpu::Buffer>, Arc<str>>,
    /// Last required draw, if any. Speculation never updates it.
    last_used: Option<u64>,
    /// Which buffer it is of all that were made: of two unused since the same
    /// frame, the older one goes first.
    made: u64,
    owners: Owners,
}

impl HeldBuffer {
    fn bytes(&self) -> u64 {
        self.buffer.as_ref().map_or(0, |buffer| buffer.size())
    }
}

/// Source geometry requested by ready mesh lookups in the current app frame.
#[cfg(feature = "test-support")]
#[derive(Debug, Default)]
pub struct RangePressure {
    pub requested_bytes: u64,
    pub backing_bytes: u64,
    pub largest_slack_bytes: u64,
    /// (Buffer ID, distinct requested bytes, allocation bytes) for each page
    /// with over 1 MiB of slack, largest slack first.
    pub large_slack_pages: Vec<(BufferId, u64, u64)>,
    /// Half-open intervals for the optional offline vertex packing replay.
    pub large_ranges: Vec<(BufferId, Vec<(u64, u64)>)>,
}

#[cfg(feature = "test-support")]
struct RequestedPage {
    bytes: u64,
    ranges: Vec<(u64, u64)>,
}

#[cfg(feature = "test-support")]
impl RequestedPage {
    fn requested_bytes(&self) -> u64 {
        let mut ranges = self.ranges.clone();
        ranges.sort_unstable();
        let mut requested = 0;
        let mut covered_end = 0;
        for (start, end) in ranges {
            if end > covered_end {
                requested += end - start.max(covered_end);
                covered_end = end;
            }
        }
        requested
    }
}

#[derive(Default)]
struct Buffers {
    held: HashMap<BufferId, HeldBuffer>,
    /// A pressure eviction makes the backing demand-only until a live draw
    /// takes it back. Weak lifetimes keep obsolete worlds out of this table.
    evicted: HashMap<BufferId, BufferLifetime>,
    bytes: u64,
    made: u64,
    #[cfg(any(test, feature = "test-support"))]
    retired_bytes: u64,
    #[cfg(feature = "test-support")]
    requested_pages: HashMap<BufferId, RequestedPage>,
}

impl Buffers {
    /// Keeps `buffer`, unless another thread was faster.
    fn keep(&mut self, source: &GeometryBuffer, buffer: Result<Arc<wgpu::Buffer>, Arc<str>>) {
        let id = source.id();
        if self.held.contains_key(&id) {
            return;
        }
        self.made += 1;
        let held = HeldBuffer { source: source.lifetime(), buffer, last_used: None, made: self.made, owners: Owners::default() };
        self.bytes += held.bytes();
        self.held.insert(id, held);
    }

    fn used(&mut self, id: BufferId, frame: u64, owner: Option<OwnerId>) -> Option<&HeldBuffer> {
        let held = self.held.get_mut(&id)?;
        held.last_used = Some(frame);
        held.owners.note(owner);
        Some(held)
    }

    #[cfg(feature = "test-support")]
    fn note_ranges(&mut self, mesh: &MeshDesc) {
        let streams = mesh.streams.iter().filter_map(|stream| stream.data.as_ref());
        for range in std::iter::once(&mesh.vertices).chain(streams) {
            if !range.bytes().is_empty() {
                self.note_range(range.buffer.id(), u64::from(range.offset), u64::from(range.len));
            }
        }
        if fits(&mesh.indices) {
            let width = index_bytes(mesh.indices.format);
            self.note_range(mesh.indices.buffer.id(), u64::from(mesh.indices.first) * width, u64::from(mesh.indices.count) * width);
        }
    }

    #[cfg(feature = "test-support")]
    fn note_range(&mut self, id: BufferId, start: u64, len: u64) {
        if let Some(buffer) = self.held.get(&id).and_then(|held| held.buffer.as_ref().ok()) {
            self.requested_pages
                .entry(id)
                .or_insert_with(|| RequestedPage { bytes: buffer.size(), ranges: Vec::new() })
                .ranges
                .push((start, start + len));
        }
    }

    fn drop_buffer(&mut self, id: BufferId, pressure: bool) -> Released {
        let Some(gone) = self.held.remove(&id) else { return Released::default() };
        let bytes = gone.bytes();
        self.bytes -= bytes;
        if pressure {
            self.evicted.insert(id, gone.source);
        }
        Released { entries: 1, bytes }
    }

    fn warm(&mut self, gpu: &Gpu, source: &GeometryBuffer, owner: Option<OwnerId>, limit: u64) -> Result<(), CreateError> {
        let id = source.id();
        if !self.held.contains_key(&id) && !self.evicted.contains_key(&id) {
            let size = source.bytes().len() as u64;
            if size.next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT) <= limit.saturating_sub(self.bytes) {
                self.keep(source, write_buffer(gpu, source)?);
            }
        }
        if let Some(held) = self.held.get_mut(&id) {
            held.owners.note(owner);
        }
        Ok(())
    }
}

/// The meshes on the GPU. A buffer goes when it is the longest unused and the
/// budget asks for room ([`Self::free_down_to`]), or with the last tab that
/// used it ([`Self::release`]).
#[derive(Default)]
pub struct MeshCache {
    /// Behind a lock for [`Self::preload`], which runs on a worker.
    buffers: Mutex<Buffers>,
    /// By [`MeshPlaces::hash`].
    meshes: HashMap<u64, Vec<HeldMesh>>,
    /// What a stream or a range without bytes reads, one for all.
    zeros: Option<Arc<wgpu::Buffer>>,
    app_frame: Option<u64>,
    frame: u64,
    owner: Option<OwnerId>,
}

impl MeshCache {
    /// What was used before `app_frame` can be let go of until it is used
    /// again. Every view of an app frame may say so; the first one counts.
    pub fn begin_frame(&mut self, app_frame: u64) {
        if self.app_frame.replace(app_frame) != Some(app_frame) {
            self.frame += 1;
            #[cfg(feature = "test-support")]
            if *TRACE_RESIDENCY {
                self.buffers.get_mut().unwrap_or_else(PoisonError::into_inner).requested_pages.clear();
            }
            if self.frame.is_multiple_of(16) {
                self.retire_expired();
            }
        }
    }

    /// Zone changes replace the world while keeping the same tab owner.
    /// Remove only IDs that have no surviving range in any world, pending
    /// upload or frame packet. Submitted commands keep their own GPU handles.
    fn retire_expired(&mut self) {
        let buffers = self.buffers.get_mut().unwrap_or_else(PoisonError::into_inner);
        buffers.evicted.retain(|_, source| !source.expired());
        let mut released = Released::default();
        buffers.held.retain(|_, held| {
            if held.source.expired() {
                released += Released { entries: 1, bytes: held.bytes() };
                false
            } else {
                true
            }
        });
        buffers.bytes -= released.bytes;
        self.drop_meshes(released);
    }

    /// `mesh` on the GPU, writing the buffers that are not there. Meshes that
    /// share a buffer share it here too.
    pub fn get(&mut self, gpu: &Gpu, mesh: &MeshDesc) -> MeshLookup {
        let hash = MeshPlaces::hash(mesh);
        let used = (self.frame, self.owner);
        if let Some(held) = self.meshes.get_mut(&hash).and_then(|held| held.iter_mut().find(|held| held.places.are_of(mesh))) {
            if held.used != used {
                let buffers = self.buffers.get_mut().unwrap_or_else(PoisonError::into_inner);
                // A different owner in the same frame requests the same bytes.
                #[cfg(feature = "test-support")]
                if *TRACE_RESIDENCY && held.used.0 != used.0 {
                    buffers.note_ranges(mesh);
                }
                for id in held.places.buffers() {
                    buffers.used(id, used.0, used.1);
                }
                held.used = used;
            }
            return MeshLookup::Ready(Arc::clone(&held.mesh));
        }
        // What is refused for good is bound as zeros instead, so a failure
        // that is left is one of memory.
        let Ok(made) = self.make(gpu, mesh) else { return MeshLookup::OutOfMemory };
        #[cfg(feature = "test-support")]
        if *TRACE_RESIDENCY {
            self.buffers.get_mut().unwrap_or_else(PoisonError::into_inner).note_ranges(mesh);
        }
        let made = Arc::new(made);
        self.meshes.entry(hash).or_default().push(HeldMesh { places: MeshPlaces::of(mesh), mesh: Arc::clone(&made), used });
        MeshLookup::Ready(made)
    }

    /// Makes and fills the buffers of `meshes` that are not there yet, on the
    /// thread that calls. No tab's until one draws with them. Out of memory it
    /// stops; what is there stays.
    pub fn preload(&self, gpu: &Gpu, meshes: &[&MeshDesc]) -> Result<(), CreateError> {
        for mesh in meshes {
            for buffer in warm_buffers(mesh, false) {
                // Two warm-up lists can name the same page. Serialize the
                // check and upload so they cannot allocate two copies.
                let mut buffers = self.lock();
                if !buffers.held.contains_key(&buffer.id()) && !buffers.evicted.contains_key(&buffer.id()) {
                    let made = write_buffer(gpu, buffer)?;
                    buffers.keep(buffer, made);
                }
            }
        }
        Ok(())
    }

    /// Best-effort backing for a load hint or an unsubmitted frame. Do not
    /// build mesh bindings or allocate fallback zeros until a real draw.
    pub(super) fn warm(&mut self, gpu: &Gpu, mesh: &MeshDesc, vertex_only: bool, limit: u64) -> Result<(), CreateError> {
        let limit = limit.saturating_sub(self.zero_bytes());
        let buffers = self.buffers.get_mut().unwrap_or_else(PoisonError::into_inner);
        for buffer in warm_buffers(mesh, vertex_only) {
            buffers.warm(gpu, buffer, self.owner, limit)?;
        }
        Ok(())
    }

    /// Bytes on the GPU.
    pub fn held_bytes(&self) -> u64 {
        self.lock().bytes + self.zero_bytes()
    }

    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn residency(&self) -> (usize, u64, u64) {
        let buffers = self.lock();
        let unused = buffers.held.values().filter(|b| b.last_used != Some(self.frame)).map(HeldBuffer::bytes).sum();
        (buffers.held.len(), unused, buffers.made)
    }

    /// Bytes of source geometry: [protected this frame, untouched this frame,
    /// created over the cache lifetime, retired over the cache lifetime].
    /// Counts whole GPU buffers once per allocation, including re-uploads,
    /// with the same required frame stamp as eviction.
    /// The shared zero fallback is separate and excluded from all four values.
    #[cfg(any(test, feature = "test-support"))]
    pub fn pressure(&self) -> [u64; 4] {
        let buffers = self.lock();
        let untouched = buffers.held.values().filter(|b| b.last_used != Some(self.frame)).map(HeldBuffer::bytes).sum::<u64>();
        [
            buffers.bytes - untouched,
            untouched,
            buffers.bytes + buffers.retired_bytes,
            buffers.retired_bytes,
        ]
    }

    /// The union of descriptor byte ranges per touched source backing and the
    /// allocations containing them. Preloads and zero fallbacks are excluded.
    /// Empty unless `BLAM_FRAME_RESIDENCY=1`.
    #[cfg(feature = "test-support")]
    pub fn range_pressure(&self) -> RangePressure {
        let mut pressure = RangePressure::default();
        if !*TRACE_RESIDENCY {
            return pressure;
        }
        let buffers = self.lock();
        static TRACE_PAGES: std::sync::LazyLock<bool> =
            std::sync::LazyLock::new(|| std::env::var_os("BLAM_PROFILE_VERTEX_PAGES").is_some_and(|value| value == "1"));
        for (&id, page) in &buffers.requested_pages {
            let requested = page.requested_bytes();
            let slack = page.bytes - requested;
            pressure.requested_bytes += requested;
            pressure.backing_bytes += page.bytes;
            pressure.largest_slack_bytes = pressure.largest_slack_bytes.max(slack);
            if slack > 1 << 20 {
                pressure.large_slack_pages.push((id, requested, page.bytes));
            }
            if *TRACE_PAGES && page.bytes > 1 << 20 {
                let mut spans = page.ranges.clone();
                spans.sort_unstable();
                spans.dedup();
                pressure.large_ranges.push((id, spans));
            }
        }
        pressure.large_slack_pages.sort_unstable_by_key(|&(id, requested, bytes)| (std::cmp::Reverse(bytes - requested), id));
        pressure
    }

    /// Lets go of the longest unused buffers until at most `bytes` are held.
    /// Nothing the present app frame used goes: then more is held.
    pub fn free_down_to(&mut self, bytes: u64) -> Released {
        self.free(bytes, false)
    }

    /// Let speculative backing go before either cache gives up live history.
    pub(super) fn free_warm_down_to(&mut self, bytes: u64) -> Released {
        self.free(bytes, true)
    }

    fn free(&mut self, bytes: u64, warm_only: bool) -> Released {
        let mut released = Released::default();
        let (frame, zeros) = (self.frame, self.zero_bytes());
        let buffers = self.buffers.get_mut().unwrap_or_else(PoisonError::into_inner);
        if buffers.bytes + zeros <= bytes {
            return released;
        }
        let unused = buffers.held.iter()
            .filter(|(_, held)| held.last_used != Some(frame) && (!warm_only || held.last_used.is_none()));
        let mut unused: Vec<_> = unused.map(|(id, held)| ((held.last_used, held.made), *id)).collect();
        unused.sort_unstable();
        for (_, id) in unused {
            if buffers.bytes + zeros <= bytes {
                break;
            }
            released += buffers.drop_buffer(id, true);
        }
        self.drop_meshes(released);
        released
    }

    /// Notes what is asked for from now on as `owner`'s; `None`: as no tab's,
    /// kept for good.
    pub fn set_owner(&mut self, owner: Option<OwnerId>) {
        self.owner = owner;
    }

    /// Lets go of what only `owner`, a closed tab, used.
    pub fn release(&mut self, owner: OwnerId) -> Released {
        let mut released = Released::default();
        let buffers = self.buffers.get_mut().unwrap_or_else(PoisonError::into_inner);
        let gone: Vec<BufferId> = buffers.held.iter_mut().filter_map(|(id, held)| held.owners.release(owner).then_some(*id)).collect();
        for id in gone {
            released += buffers.drop_buffer(id, false);
        }
        self.drop_meshes(released);
        released
    }

    /// Why buffers could not be made, the oldest first. Their meshes draw
    /// nothing.
    pub fn failures(&self) -> Vec<Arc<str>> {
        let buffers = self.lock();
        let mut failed: Vec<(u64, Arc<str>)> =
            buffers.held.values().filter_map(|held| held.buffer.as_ref().err().map(|why| (held.made, Arc::clone(why)))).collect();
        failed.sort_unstable_by_key(|(made, _)| *made);
        failed.into_iter().map(|(_, why)| why).collect()
    }

    /// Nothing panics while it holds this lock.
    fn lock(&self) -> MutexGuard<'_, Buffers> {
        self.buffers.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn zero_bytes(&self) -> u64 {
        self.zeros.as_ref().map_or(0, |zeros| zeros.size())
    }

    /// Forgets the meshes that lie in a buffer that went with `released`.
    fn drop_meshes(&mut self, released: Released) {
        if released == Released::default() {
            return;
        }
        let buffers = self.buffers.get_mut().unwrap_or_else(PoisonError::into_inner);
        #[cfg(any(test, feature = "test-support"))]
        {
            buffers.retired_bytes += released.bytes;
        }
        self.meshes.retain(|_, meshes| {
            meshes.retain(|mesh| mesh.places.buffers().all(|id| buffers.held.contains_key(&id)));
            !meshes.is_empty()
        });
    }

    fn make(&mut self, gpu: &Gpu, mesh: &MeshDesc) -> Result<GpuMesh, CreateError> {
        let vertices = self.vertices(gpu, Some(&mesh.vertices), 0)?;
        let count = mesh.vertices.bytes().len() as u64 / u64::from(mesh.layout.stride.max(1));
        let mut streams = Vec::with_capacity(mesh.streams.len());
        for stream in &mesh.streams {
            // As many zeros as the vertices read of a stream without data.
            let elements = match stream.step {
                StreamStep::Vertex => count,
                StreamStep::Constant => 1,
                // Such a mesh draws no instance.
                StreamStep::Instance => 0,
            };
            streams.push(self.vertices(gpu, stream.data.as_ref(), elements * element_bytes(&stream.layout))?);
        }
        let (indices, first_index) = self.indices(gpu, &mesh.indices)?;
        let index_format = match mesh.indices.format {
            IndexFormat::U16 => wgpu::IndexFormat::Uint16,
            IndexFormat::U32 => wgpu::IndexFormat::Uint32,
        };
        Ok(GpuMesh { vertices, indices, index_format, first_index, streams, layout: mesh.layout_id() })
    }

    /// A single vertex stream whose draw supplies its own frame indices.
    pub(crate) fn vertex_only(&mut self, gpu: &Gpu, range: &VertexRange) -> Result<MeshBinding, CreateError> {
        let binding = self.vertices(gpu, Some(range), 0)?;
        #[cfg(feature = "test-support")]
        if *TRACE_RESIDENCY && binding.size != 0 {
            self.buffers.get_mut().unwrap_or_else(PoisonError::into_inner)
                .note_range(range.buffer.id(), binding.offset, binding.size);
        }
        Ok(binding)
    }

    /// `range`, or at least `zeros` bytes of zero where it has no bytes.
    fn vertices(&mut self, gpu: &Gpu, range: Option<&VertexRange>, zeros: u64) -> Result<MeshBinding, CreateError> {
        if let Some(range) = range.filter(|range| !range.bytes().is_empty())
            && let Some(buffer) = self.buffer(gpu, &range.buffer)?
        {
            return Ok(MeshBinding { buffer, offset: u64::from(range.offset), size: u64::from(range.len) });
        }
        self.zeros(gpu, zeros)
    }

    /// The buffer of `range` and its first index; as many zeros where the range
    /// does not lie in its buffer, since a draw past the end of an index buffer
    /// is an error that costs the whole pass.
    fn indices(&mut self, gpu: &Gpu, range: &IndexRange) -> Result<(MeshBinding, u32), CreateError> {
        if fits(range)
            && let Some(buffer) = self.buffer(gpu, &range.buffer)?
        {
            let size = buffer.size();
            return Ok((MeshBinding { buffer, offset: 0, size }, range.first));
        }
        Ok((self.zeros(gpu, u64::from(range.count) * index_bytes(range.format))?, 0))
    }

    /// `None`: wgpu refuses it.
    fn buffer(&mut self, gpu: &Gpu, from: &GeometryBuffer) -> Result<Option<Arc<wgpu::Buffer>>, CreateError> {
        let (frame, owner, id) = (self.frame, self.owner, from.id());
        let buffers = self.buffers.get_mut().unwrap_or_else(PoisonError::into_inner);
        if !buffers.held.contains_key(&id) {
            buffers.keep(from, write_buffer(gpu, from)?);
            buffers.evicted.remove(&id);
        }
        Ok(buffers.used(id, frame, owner).and_then(|held| held.buffer.as_ref().ok().cloned()))
    }

    /// At least `size` bytes of zero. Meshes that hold an older, smaller buffer
    /// keep it.
    fn zeros(&mut self, gpu: &Gpu, size: u64) -> Result<MeshBinding, CreateError> {
        let size = size.max(wgpu::COPY_BUFFER_ALIGNMENT).next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT);
        if let Some(buffer) = self.zeros.as_ref().filter(|zeros| zeros.size() >= size) {
            return Ok(MeshBinding { buffer: Arc::clone(buffer), offset: 0, size });
        }
        let grown = size.next_power_of_two().min(gpu.limits.max_buffer_size).max(size);
        // wgpu clears a buffer that nobody wrote.
        let buffer = Arc::new(create(gpu, || {
            gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("mesh zeros"),
                size: grown,
                usage: USAGE,
                mapped_at_creation: false,
            })
        })?);
        self.zeros = Some(Arc::clone(&buffer));
        Ok(MeshBinding { buffer, offset: 0, size })
    }
}

fn warm_buffers(mesh: &MeshDesc, vertex_only: bool) -> impl Iterator<Item = &GeometryBuffer> {
    let streams = mesh.streams.iter().filter_map(|stream| stream.data.as_ref()).filter(move |_| !vertex_only);
    let vertices = std::iter::once(&mesh.vertices).chain(streams).filter(|range| !range.bytes().is_empty()).map(|range| &range.buffer);
    let indices = std::iter::once(&mesh.indices).filter(move |range| !vertex_only && fits(range)).map(|range| &range.buffer);
    vertices.chain(indices)
}

/// Vertices and indices of one mesh may lie in one buffer.
const USAGE: wgpu::BufferUsages = wgpu::BufferUsages::VERTEX.union(wgpu::BufferUsages::INDEX);

/// The bytes on the GPU, or why wgpu refuses them for good. `Err`: no memory
/// now.
fn write_buffer(gpu: &Gpu, from: &GeometryBuffer) -> Result<Result<Arc<wgpu::Buffer>, Arc<str>>, CreateError> {
    // Checked before wgpu is asked, which would copy the bytes first.
    let (bytes, most) = (from.bytes(), gpu.limits.max_buffer_size);
    if bytes.len() as u64 > most {
        return Ok(Err(format!("a mesh buffer of {} bytes: the GPU takes at most {most}", bytes.len()).into()));
    }
    match create(gpu, || gpu.buffer_with_contents("mesh", bytes, USAGE)) {
        Ok(buffer) => Ok(Ok(Arc::new(buffer))),
        Err(CreateError::Invalid(why)) => Ok(Err(format!("a mesh buffer of {} bytes: {why}", bytes.len()).into())),
        Err(CreateError::OutOfMemory) => Err(CreateError::OutOfMemory),
    }
}

const fn index_bytes(format: IndexFormat) -> u64 {
    match format {
        IndexFormat::U16 => 2,
        IndexFormat::U32 => 4,
    }
}

/// Whether the indices lie in their buffer, and there are any.
fn fits(range: &IndexRange) -> bool {
    let end = (u64::from(range.first) + u64::from(range.count)) * index_bytes(range.format);
    range.count > 0 && end <= range.buffer.bytes().len() as u64
}

/// Bytes a vertex reads of a layout; a stream of one element can have a stride
/// of 0.
fn element_bytes(layout: &VertexLayout) -> u64 {
    let ends = layout.attributes.iter().map(|attribute| attribute.offset + attribute.format.size());
    u64::from(ends.max().unwrap_or(0).max(layout.stride))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::device::gpu_for;
    use crate::rasterizer::rasterizer_vertex_definitions::{VertexStream, position_layout};
    use blam_tags::math::real_math::Aabb;

    const BOUNDS: Aabb = Aabb { min: [0.0; 3], max: [1.0; 3] };

    /// `count` triangles one behind the other in the same two buffers.
    fn neighbors(count: u32) -> Vec<MeshDesc> {
        let vertices = GeometryBuffer::new(vec![7; 36 * count as usize]);
        let indices = IndexRange::new(&(0..count).flat_map(|_| [0, 1, 2]).collect::<Vec<_>>());
        (0..count)
            .map(|at| {
                let vertices = VertexRange { buffer: vertices.clone(), offset: at * 36, len: 36 };
                let indices = IndexRange { first: at * 3, count: 3, ..indices.clone() };
                MeshDesc::new(position_layout(), vertices, indices, Vec::new(), BOUNDS)
            })
            .collect()
    }

    fn ready(cache: &mut MeshCache, gpu: &Gpu, mesh: &MeshDesc) -> Arc<GpuMesh> {
        match cache.get(gpu, mesh) {
            MeshLookup::Ready(mesh) => mesh,
            MeshLookup::OutOfMemory => panic!("a few hundred bytes fit"),
        }
    }

    fn uploads(cache: &MeshCache) -> u64 {
        cache.lock().made
    }

    /// Meshes that lie in one buffer upload it once, and each is bound at its
    /// own place in it; asked for again, the same mesh comes back, also from a
    /// description that was built anew.
    #[test]
    fn meshes_share_the_buffers_they_lie_in() {
        let Some(gpu) = gpu_for("meshes_share_the_buffers_they_lie_in") else { return };
        let mut cache = MeshCache::default();
        let meshes = neighbors(3);
        let on_gpu: Vec<_> = meshes.iter().map(|mesh| ready(&mut cache, gpu, mesh)).collect();
        assert_eq!(uploads(&cache), 2, "vertices and indices, for all three");
        assert_eq!(cache.held_bytes(), 3 * 36 + 20, "nine 16-bit indices are written as five words");
        for (at, mesh) in (0u32..).zip(&on_gpu) {
            assert_eq!(mesh.vertices.buffer, on_gpu[0].vertices.buffer);
            assert_eq!((mesh.vertices.offset, mesh.vertices.size), (u64::from(at) * 36, 36));
            assert_eq!((mesh.indices.offset, mesh.indices.size, mesh.first_index), (0, 20, at * 3));
            assert_eq!((mesh.index_format, mesh.layout_id()), (wgpu::IndexFormat::Uint16, meshes[0].layout_id()));
        }
        assert!(Arc::ptr_eq(&on_gpu[1], &ready(&mut cache, gpu, &meshes[1].clone())));
        let other = &neighbors(1)[0];
        assert_ne!(ready(&mut cache, gpu, other).vertices.buffer, on_gpu[0].vertices.buffer, "equal bytes, another buffer");
        assert_eq!(uploads(&cache), 4);
    }

    #[test]
    fn replacing_worlds_under_one_tab_retires_only_unreachable_buffer_ids() {
        let Some(gpu) = gpu_for("zone_geometry_retirement") else { return };
        let mut cache = MeshCache::default();
        cache.set_owner(Some(OwnerId(1)));
        let shared = neighbors(1).remove(0);
        let shared_gpu = ready(&mut cache, gpu, &shared);
        let stable = cache.held_bytes();
        for switch in 0..10 {
            let next = neighbors(2);
            cache.preload(gpu, &[&next[0]]).unwrap();
            let submitted = ready(&mut cache, gpu, &next[1]);
            assert!(cache.held_bytes() > stable);
            drop(next);
            for tick in 0..16 {
                cache.begin_frame(switch * 16 + tick);
            }
            assert_eq!(cache.held_bytes(), stable);
            assert_eq!(cache.meshes.len(), 1);
            assert!(Arc::ptr_eq(&ready(&mut cache, gpu, &shared), &shared_gpu));
            assert!(submitted.vertices.buffer.size() > 0);
        }
        drop(shared);
        cache.retire_expired();
        assert_eq!(cache.held_bytes(), 0);
        assert!(cache.meshes.is_empty());
    }

    /// A placement with light of its own adds its stream and nothing else. A
    /// stream without data reads zeros, one element a vertex.
    #[test]
    fn a_stream_is_all_a_placement_adds() {
        let Some(gpu) = gpu_for("a_stream_is_all_a_placement_adds") else { return };
        let mut cache = MeshCache::default();
        let base = neighbors(1).remove(0);
        let place = |data: Option<VertexRange>| base.clone().with_streams(vec![StreamDesc::of(VertexStream::LightmapUv, data)]);
        let (a, b, none) = (place(Some(vec![1u8; 24].into())), place(Some(vec![2u8; 24].into())), place(None));
        let on_gpu = [&base, &a, &b, &none].map(|mesh| ready(&mut cache, gpu, mesh));
        assert_eq!(uploads(&cache), 4, "vertices, indices, two streams");
        assert!(on_gpu.iter().all(|mesh| mesh.vertices.buffer == on_gpu[0].vertices.buffer));
        assert_ne!(on_gpu[1].streams[0].buffer, on_gpu[2].streams[0].buffer);
        let element = element_bytes(&none.streams[0].layout);
        assert!(element > 0 && on_gpu[3].streams[0].size == 3 * element);
        assert_eq!(on_gpu[1].layout_id(), on_gpu[3].layout_id());
        assert_ne!(on_gpu[0].layout_id(), on_gpu[1].layout_id());
    }

    /// Ranges that are empty or lie past their buffer get something that can
    /// be bound and drawn.
    #[test]
    fn a_broken_range_reads_zeros() {
        let Some(gpu) = gpu_for("a_broken_range_reads_zeros") else { return };
        let mut cache = MeshCache::default();
        let mut mesh = neighbors(1).remove(0);
        mesh.indices.first = 90;
        mesh.indices.count = 300;
        mesh.vertices.len = 0;
        let broken = ready(&mut cache, gpu, &mesh);
        assert_eq!((broken.first_index, broken.indices.size, broken.vertices.size), (0, 600, 4));
        assert_eq!((uploads(&cache), cache.failures().len()), (0, 0));
    }

    /// The longest unused buffer goes first and takes its meshes with it; what
    /// the present app frame used stays, whichever view of it asks for room.
    #[test]
    fn the_longest_unused_goes_first() {
        let Some(gpu) = gpu_for("the_longest_unused_goes_first") else { return };
        let mut cache = MeshCache::default();
        let meshes: Vec<_> = (0..3).map(|_| neighbors(1).remove(0)).collect();
        for (app_frame, mesh) in (1..).zip(&meshes) {
            cache.begin_frame(app_frame);
            ready(&mut cache, gpu, mesh);
        }
        let one = cache.held_bytes() / 3;
        // Mesh 0 is used again, by the first of two views of frame 4.
        cache.begin_frame(4);
        ready(&mut cache, gpu, &meshes[0]);
        cache.begin_frame(4);
        assert_eq!(cache.free_down_to(2 * one), Released { entries: 2, bytes: one });
        let before = uploads(&cache);
        ready(&mut cache, gpu, &meshes[2]);
        assert_eq!(uploads(&cache), before, "mesh 1 went");
        assert_eq!(cache.free_down_to(0), Released::default(), "all that is left is in use");
        cache.begin_frame(5);
        assert_eq!(cache.free_down_to(0).bytes, 2 * one);
        assert_eq!((cache.held_bytes(), cache.meshes.len()), (0, 0));
        ready(&mut cache, gpu, &meshes[1]);
        assert_eq!(cache.held_bytes(), one, "and it comes back when asked for");
    }

    #[test]
    fn warm_meshes_leave_before_live_history_and_do_not_refill_until_drawn() {
        let Some(gpu) = gpu_for("warm_meshes_leave_before_live_history") else { return };
        let mut cache = MeshCache::default();
        let history = neighbors(1).remove(0);
        let hint = neighbors(1).remove(0);
        cache.begin_frame(1);
        let history_gpu = ready(&mut cache, gpu, &history);
        let one = cache.held_bytes();

        cache.begin_frame(2);
        cache.warm(gpu, &history, false, one).unwrap();
        cache.warm(gpu, &hint, false, one).unwrap();
        assert_eq!(uploads(&cache), 2, "a hint cannot displace resident bytes");
        cache.warm(gpu, &hint, false, 2 * one).unwrap();
        assert_eq!(cache.pressure()[..2], [0, 2 * one]);
        assert_eq!(cache.free_down_to(one), Released { entries: 2, bytes: one });

        cache.begin_frame(3);
        cache.warm(gpu, &hint, false, 2 * one).unwrap();
        assert_eq!(uploads(&cache), 4, "the evicted hint cannot refill itself");
        assert!(Arc::ptr_eq(&ready(&mut cache, gpu, &history), &history_gpu));
        ready(&mut cache, gpu, &hint);
        assert_eq!(uploads(&cache), 6, "the real draw can refill");
        assert_eq!(cache.free_down_to(0), Released::default());
    }

    #[test]
    fn a_same_frame_draw_promotes_warm_backing_without_reuploading() {
        let Some(gpu) = gpu_for("a_same_frame_draw_promotes_warm_backing") else { return };
        let mut cache = MeshCache::default();
        let mesh = neighbors(1).remove(0);
        let (one, two) = (OwnerId(1), OwnerId(2));
        cache.begin_frame(1);
        cache.set_owner(Some(one));
        cache.warm(gpu, &mesh, true, u64::MAX).unwrap();
        assert_eq!(uploads(&cache), 1, "vertex-only warm-up leaves the indices alone");
        let vertex = cache.vertex_only(gpu, &mesh.vertices).unwrap();
        cache.warm(gpu, &mesh, false, u64::MAX).unwrap();
        assert_eq!(cache.pressure()[..2], [36, 8]);

        let drawn = ready(&mut cache, gpu, &mesh);
        assert_eq!(drawn.vertices.buffer, vertex.buffer);
        assert_eq!(uploads(&cache), 2);
        assert_eq!(cache.free_down_to(0), Released::default());
        cache.set_owner(Some(two));
        cache.warm(gpu, &mesh, false, u64::MAX).unwrap();
        assert_eq!(cache.release(one), Released::default(), "the warm reference records the second owner");
        assert_eq!(cache.release(two).entries, 2);
    }

    /// Closing a tab lets go of what only it drew: a buffer that another tab
    /// uses stays, and so does one used with no tab.
    #[test]
    fn a_closed_tab_takes_only_its_own() {
        let Some(gpu) = gpu_for("a_closed_tab_takes_only_its_own") else { return };
        let mut cache = MeshCache::default();
        let [kept, own, shared] = std::array::from_fn(|_| neighbors(1).remove(0));
        let (one, two) = (OwnerId(1), OwnerId(2));
        ready(&mut cache, gpu, &kept);
        for (owner, meshes) in [(one, [&kept, &own, &shared].as_slice()), (two, [&shared].as_slice())] {
            cache.set_owner(Some(owner));
            for mesh in meshes {
                ready(&mut cache, gpu, mesh);
            }
        }
        cache.set_owner(None);
        assert_eq!((cache.release(one).entries, cache.meshes.len()), (2, 2));
        assert_eq!(cache.release(one), Released::default(), "a second time there is nothing");
        assert_eq!((cache.release(two).entries, cache.meshes.len()), (2, 1));
    }

    /// Buffers made ahead on another thread are the ones the first frame binds,
    /// and belong to the tab that draws with them.
    #[test]
    fn what_was_loaded_ahead_is_not_uploaded_again() {
        let Some(gpu) = gpu_for("what_was_loaded_ahead_is_not_uploaded_again") else { return };
        let mut cache = MeshCache::default();
        let meshes = neighbors(2);
        std::thread::scope(|threads| {
            let all: Vec<&MeshDesc> = meshes.iter().collect();
            let cache = &cache;
            threads.spawn(move || assert_eq!(cache.preload(gpu, &all).map_err(|error| error.to_string()), Ok(())));
        });
        assert_eq!(uploads(&cache), 2);
        cache.set_owner(Some(OwnerId(1)));
        for mesh in &meshes {
            ready(&mut cache, gpu, mesh);
        }
        assert_eq!(uploads(&cache), 2);
        assert_eq!(cache.release(OwnerId(1)).entries, 2);
    }
}
