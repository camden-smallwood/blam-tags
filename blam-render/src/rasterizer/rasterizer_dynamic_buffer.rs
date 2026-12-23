//! What one frame writes for the GPU: the ring of buffers its bytes go into,
//! and what a material writes a draw's bindings into.
//!
//! A `Queue::write_buffer` makes a staging buffer of its own and costs 1.3 to
//! 1.6 µs a call; one upload of 5 MB costs 0.47 ms. Neighboring writes
//! are gathered for `UploadRing::flush`. Assembled frame indices go straight
//! into queue staging, without first making a contiguous CPU copy.
//!
//! A write to a buffer takes effect before the next submission, not where the
//! commands stand. Bytes of one app frame therefore never overwrite each other,
//! however often the view is drawn in it: the ring goes on from where the last
//! picture of that app frame stopped, and starts again only with the next one.

use std::num::NonZeroU64;
use std::ops::Range;
use std::sync::Arc;

use blam_shade::interface::{BlockLifetime, TextureKind};
use blam_shade::stage::ShaderStage;

use crate::rasterizer::rasterizer::Gpu;
use crate::rasterizer::rasterizer_errors::{CreateError, create};
use crate::render_methods::render_method_submit::{MaterialTexture, StorageData};

/// Every dynamic offset is a multiple of this. WebGPU caps
/// `min_uniform_buffer_offset_alignment` and its twin for storage at 256, so it
/// suits every device.
pub const UNIFORM_ALIGNMENT: u32 = 256;

/// App frames a ring holds: what the GPU may still read while the next is
/// written.
const FRAMES: u64 = 3;

/// The least room for one app frame, in bytes.
const SMALLEST_PART: u64 = 64 * 1024;

/// After this many app frames in a row that needed less than a quarter of the
/// room, half of it is given back.
const SHRINK_AFTER: u32 = 300;

/// Bound both the number and the total capacity of retained CPU staging lists.
const SPARE_LISTS: usize = 16;
const SPARE_BYTES: usize = 2 * 1024 * 1024;

/// What bytes of the ring are bound as. Each has a buffer of its own, made when
/// it is first written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RingUse {
    Vertex,
    Index,
    /// A list of instances as a vertex stream.
    #[allow(dead_code, reason = "mesh draws read their instances from kept rows by index")]
    Instance,
    Uniform,
    Storage,
}

impl RingUse {
    const COUNT: usize = 5;

    fn category(self) -> UploadCategory {
        match self {
            Self::Vertex => UploadCategory::Vertices,
            Self::Index => UploadCategory::Indices,
            Self::Instance => UploadCategory::InstanceStream,
            Self::Uniform => UploadCategory::Uniforms,
            Self::Storage => UploadCategory::Storage,
        }
    }

    fn usage(self) -> wgpu::BufferUsages {
        match self {
            Self::Vertex | Self::Instance => wgpu::BufferUsages::VERTEX,
            Self::Index => wgpu::BufferUsages::INDEX,
            Self::Uniform => wgpu::BufferUsages::UNIFORM,
            Self::Storage => wgpu::BufferUsages::STORAGE,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Vertex => "frame vertices",
            Self::Index => "frame indices",
            Self::Instance => "frame instances",
            Self::Uniform => "frame uniforms",
            Self::Storage => "frame storage",
        }
    }

    /// Where a slice may start. Always a multiple of 4, which is what a copy
    /// into a buffer asks for.
    fn alignment(self) -> u64 {
        match self {
            Self::Vertex | Self::Index | Self::Instance => 16,
            Self::Uniform | Self::Storage => u64::from(UNIFORM_ALIGNMENT),
        }
    }
}

/// What a ring write supplies, independent of the buffer it shares.
#[derive(Clone, Copy)]
pub(crate) enum UploadCategory {
    DrawUniforms,
    ViewUniforms,
    MaterialUniforms,
    ObjectUniforms,
    InstanceRows,
    FrameIndices,
    Screen,
    Vertices,
    Indices,
    InstanceStream,
    Uniforms,
    Storage,
    #[cfg(test)]
    Kept,
}

/// Successful queue-write payload bytes for one view's flush, including
/// padding and the gaps written as part of a retained dirty range.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UploadBytes {
    pub draw_uniforms: u64,
    pub view_uniforms: u64,
    pub material_uniforms: u64,
    pub object_uniforms: u64,
    pub instance_rows: u64,
    /// Indices assembled into the draw plan.
    pub frame_indices: u64,
    /// Ring writes made by screen-stage preparation.
    pub screen: u64,
    pub vertices: u64,
    /// Other index-lane writes, such as dynamic meshes.
    pub indices: u64,
    pub instance_stream: u64,
    /// Uniform-lane writes without a more specific category.
    pub uniforms: u64,
    pub storage: u64,
    /// Retained-buffer writes without a more specific category.
    pub kept: u64,
    /// Nonempty queue writes, after adjacent writes have been coalesced.
    pub queue_writes: u64,
}

impl UploadBytes {
    /// Matches `FrameStats::bytes_uploaded` for this flush.
    pub fn total(&self) -> u64 {
        self.draw_uniforms + self.view_uniforms + self.material_uniforms + self.object_uniforms
            + self.instance_rows + self.frame_indices + self.screen + self.vertices + self.indices
            + self.instance_stream + self.uniforms + self.storage + self.kept
    }

    fn add(&mut self, category: UploadCategory, bytes: u64) {
        let total = match category {
            UploadCategory::DrawUniforms => &mut self.draw_uniforms,
            UploadCategory::ViewUniforms => &mut self.view_uniforms,
            UploadCategory::MaterialUniforms => &mut self.material_uniforms,
            UploadCategory::ObjectUniforms => &mut self.object_uniforms,
            UploadCategory::InstanceRows => &mut self.instance_rows,
            UploadCategory::FrameIndices => &mut self.frame_indices,
            UploadCategory::Screen => &mut self.screen,
            UploadCategory::Vertices => &mut self.vertices,
            UploadCategory::Indices => &mut self.indices,
            UploadCategory::InstanceStream => &mut self.instance_stream,
            UploadCategory::Uniforms => &mut self.uniforms,
            UploadCategory::Storage => &mut self.storage,
            #[cfg(test)]
            UploadCategory::Kept => &mut self.kept,
        };
        *total += bytes;
    }
}

/// Written bytes, to bind.
#[derive(Clone)]
pub(crate) struct RingSlice {
    pub buffer: wgpu::Buffer,
    pub range: Range<u64>,
}

/// Where in a buffer of [`FRAMES`] equal parts the next bytes go. Numbers
/// alone, so its rules can be tested without a device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Cursor {
    /// Bytes of one app frame's part.
    part: u64,
    /// Bytes taken from the present part.
    used: u64,
    /// Bytes this app frame took, those in a buffer it has outgrown too.
    frame: u64,
    /// App frames in a row that needed less than a quarter of a part.
    quiet: u32,
}

impl Cursor {
    const NEW: Self = Self { part: SMALLEST_PART, used: 0, frame: 0, quiet: 0 };

    /// Room for `size` bytes in the part of app frame `turn`: their offset in
    /// the buffer. `None`: the part is full.
    fn take(&mut self, turn: u64, size: u64) -> Option<u64> {
        let end = self.used.checked_add(size).filter(|end| *end <= self.part)?;
        let offset = turn % FRAMES * self.part + self.used;
        self.used = end;
        self.frame += size;
        Some(offset)
    }

    /// Keep doubling small parts. Large variable-length index lists can
    /// cross a power of two by very little; reserve in quarter steps there.
    fn grow(&mut self, size: u64) {
        let needed = self.frame + size;
        self.part = if needed > 1 << 20 {
            let target = needed.max(self.part + self.part / 4);
            target.next_multiple_of(target.next_power_of_two() / 8)
        } else {
            needed.next_power_of_two().max(self.part * 2)
        };
        self.used = 0;
    }

    /// The next app frame begins. True: the parts are smaller from now on, so
    /// the buffer has to be another one.
    fn next_frame(&mut self) -> bool {
        self.quiet = if self.frame * 4 < self.part { self.quiet + 1 } else { 0 };
        self.used = 0;
        self.frame = 0;
        if self.quiet < SHRINK_AFTER || self.part <= SMALLEST_PART {
            return false;
        }
        self.quiet = 0;
        self.part = (self.part / 2).max(SMALLEST_PART).next_multiple_of(u64::from(UNIFORM_ALIGNMENT));
        true
    }
}

/// One kind of use: its buffer and the place in it.
struct Lane {
    cursor: Cursor,
    buffer: Option<wgpu::Buffer>,
}

/// Bytes on their way into a buffer.
struct Write {
    buffer: wgpu::Buffer,
    offset: u64,
    bytes: Vec<u8>,
    category: UploadCategory,
    /// The ring's app frame they were made in.
    turn: u64,
}

/// A successful direct queue write, reported at the next flush.
struct DirectWrite {
    size: u64,
    category: UploadCategory,
}

/// Buffers for what one app frame writes: three frames of room. One per view.
///
/// When the room runs out in the middle of a frame the ring goes on in a second
/// buffer. What was handed out before stays valid: every [`RingSlice`] holds
/// the buffer it lies in.
pub(crate) struct UploadRing {
    /// Already handed to the queue while awaiting visible texture results.
    prefix: UploadBytes,
    app_frame: Option<u64>,
    /// Counts the app frames the ring has seen.
    turn: u64,
    /// By [`RingUse`].
    lanes: [Lane; RingUse::COUNT],
    writes: Vec<Write>,
    /// For buffers that are not the ring's ([`Self::write_kept_as`]).
    kept: Vec<Write>,
    direct: Vec<DirectWrite>,
    #[cfg(feature = "test-support")]
    buffered_indices: bool,
    spare: Vec<Vec<u8>>,
    spare_bytes: usize,
    /// Why the last [`Self::flush`] lost bytes, for the next caller that can
    /// hand an error on.
    failure: Option<CreateError>,
}

impl UploadRing {
    pub fn new() -> Self {
        Self {
            prefix: UploadBytes::default(),
            app_frame: None,
            turn: 0,
            lanes: std::array::from_fn(|_| Lane { cursor: Cursor::NEW, buffer: None }),
            writes: Vec::new(),
            kept: Vec::new(),
            direct: Vec::new(),
            #[cfg(feature = "test-support")]
            buffered_indices: std::env::var_os("BLAM_BUFFER_FRAME_INDICES").is_some(),
            spare: Vec::new(),
            spare_bytes: 0,
            failure: None,
        }
    }

    pub(crate) fn buffers(&self) -> impl Iterator<Item = &wgpu::Buffer> {
        self.lanes.iter().filter_map(|lane| lane.buffer.as_ref())
            .chain(self.writes.iter().chain(&self.kept).map(|write| &write.buffer))
    }

    /// Per lane: GPU allocation, aligned demand this turn. Last pair:
    /// pending and spare CPU vector capacity, outside the GPU estimate.
    #[cfg(feature = "test-support")]
    pub(crate) fn pressure(&self) -> [[u64; 2]; 6] {
        let mut out = [[0; 2]; 6];
        for (entry, lane) in out.iter_mut().zip(&self.lanes) {
            *entry = [lane.buffer.as_ref().map_or(0, wgpu::Buffer::size), lane.cursor.frame];
        }
        out[5] = [
            self.writes.iter().chain(&self.kept).map(|w| w.bytes.capacity() as u64).sum(),
            self.spare_bytes as u64,
        ];
        out
    }

    /// Called with the number of the present app frame before anything is
    /// written; again with the same number it does nothing.
    pub fn begin_app_frame(&mut self, app_frame: u64) {
        if self.app_frame == Some(app_frame) {
            return;
        }
        self.app_frame = Some(app_frame);
        self.turn += 1;
        for lane in &mut self.lanes {
            if lane.cursor.next_frame() {
                lane.buffer = None;
            }
        }
        // A frame that was never submitted leaves its writes here. Once its
        // part comes round again they would land on the bytes of a newer one.
        let turn = self.turn;
        self.writes.retain(|write| turn - write.turn < FRAMES);
    }

    /// The number of the present app frame, for [`Self::holds`].
    pub fn turn(&self) -> u64 {
        self.turn
    }

    /// Whether bytes written in app frame `turn` are still in their buffer.
    pub fn holds(&self, turn: u64) -> bool {
        self.turn - turn < FRAMES
    }

    pub fn has_index_slice(&self, turn: u64, slice: &RingSlice) -> bool {
        self.failure.is_none() && self.holds(turn)
            && self.lanes[RingUse::Index as usize].buffer.as_ref() == Some(&slice.buffer)
    }

    pub fn writes_succeeded(&self) -> bool {
        self.failure.is_none()
    }

    pub fn write(&mut self, gpu: &Gpu, what: RingUse, bytes: &[u8]) -> Result<RingSlice, CreateError> {
        self.write_as(gpu, what, what.category(), bytes)
    }

    pub fn write_as(&mut self, gpu: &Gpu, what: RingUse, category: UploadCategory, bytes: &[u8]) -> Result<RingSlice, CreateError> {
        let reserved = self.reserve_with(gpu, what, category, bytes.len() as u64, [bytes])?;
        Ok(self.write_reserved(reserved))
    }

    /// Copy each source directly into queue staging. The ring reserves a
    /// disjoint range, so it is safe to queue this before the other writes.
    pub fn frame_indices<'a>(&mut self, gpu: &Gpu, count: usize, parts: impl Iterator<Item = &'a [u32]>) -> Result<RingSlice, CreateError> {
        let size = count.checked_mul(size_of::<u32>())
            .ok_or_else(|| CreateError::Invalid("frame index byte count overflows".to_owned()))?;
        // Isolate the extra CPU copy without changing the spare-storage
        // limit, material preparation, or the timing of GPU submission.
        #[cfg(feature = "test-support")]
        if self.buffered_indices {
            let bytes = parts.map(bytemuck::cast_slice);
            let reserved = self.reserve_with(gpu, RingUse::Index, UploadCategory::FrameIndices, size as u64, bytes)?;
            return Ok(self.write_reserved(reserved));
        }
        let (slice, whole) = self.reserve_slice(gpu, RingUse::Index, size as u64)?;
        if let Some(length) = NonZeroU64::new(whole) {
            stage_write(gpu, &slice.buffer, slice.range.start, length, |view| {
                let mut at = 0;
                for part in parts {
                    let bytes: &[u8] = bytemuck::cast_slice(part);
                    if bytes.len() > size - at {
                        // Dropping the staging view still queues the copy.
                        // Initialize it, but do not hand out the invalid range.
                        view.slice(at..).fill(0);
                        return Err(CreateError::Invalid("frame index parts exceed the reserved count".to_owned()));
                    }
                    let end = at + bytes.len();
                    view.slice(at..end).copy_from_slice(bytes);
                    at = end;
                }
                view.slice(at..).fill(0);
                Ok(())
            })?;
            self.direct.push(DirectWrite { size: whole, category: UploadCategory::FrameIndices });
        }
        Ok(slice)
    }

    /// Room that workers fill, each its own part: write into `bytes_mut` of the
    /// result, then `write_reserved`. The bytes are 0 until then.
    pub fn reserve(&mut self, gpu: &Gpu, what: RingUse, size: u64) -> Result<Reserved, CreateError> {
        self.reserve_as(gpu, what, what.category(), size)
    }

    pub fn reserve_as(&mut self, gpu: &Gpu, what: RingUse, category: UploadCategory, size: u64) -> Result<Reserved, CreateError> {
        self.reserve_with(gpu, what, category, size, [])
    }

    fn reserve_with<'a>(
        &mut self, gpu: &Gpu, what: RingUse, category: UploadCategory, size: u64, initial: impl IntoIterator<Item = &'a [u8]>,
    ) -> Result<Reserved, CreateError> {
        let (slice, whole) = self.reserve_slice(gpu, what, size)?;
        let bytes = self.fill(whole as usize, initial);
        let write = Write { buffer: slice.buffer, offset: slice.range.start, bytes, category, turn: self.turn };
        Ok(Reserved { write, size: size as usize })
    }

    fn reserve_slice(&mut self, gpu: &Gpu, what: RingUse, size: u64) -> Result<(RingSlice, u64), CreateError> {
        if let Some(failure) = self.failure.take() {
            return Err(failure);
        }
        // Filled up to the next place a slice may start, so neighbors meet and
        // go to the queue as one write.
        let whole = size.checked_next_multiple_of(what.alignment())
            .ok_or_else(|| CreateError::Invalid(format!("{} exceed the buffer size limit", what.label())))?;
        let turn = self.turn;
        let lane = &mut self.lanes[what as usize];
        let room = match &lane.buffer {
            Some(buffer) => lane.cursor.take(turn, whole).map(|offset| (buffer.clone(), offset)),
            None => None,
        };
        let (buffer, offset) = match room {
            Some(room) => room,
            None => {
                if lane.buffer.take().is_some() || whole > lane.cursor.part {
                    lane.cursor.grow(whole);
                }
                let buffer = make_buffer(gpu, what, lane.cursor.part)?;
                lane.buffer = Some(buffer.clone());
                let offset = lane.cursor.take(turn, whole).ok_or(CreateError::OutOfMemory)?;
                (buffer, offset)
            }
        };
        Ok((RingSlice { buffer, range: offset..offset + size }, whole))
    }

    pub fn write_reserved(&mut self, reserved: Reserved) -> RingSlice {
        let Reserved { write, size } = reserved;
        let slice = RingSlice { buffer: write.buffer.clone(), range: write.offset..write.offset + size as u64 };
        if size != 0 {
            self.writes.push(write);
        } else {
            self.recycle(std::iter::once(write));
        }
        slice
    }

    /// Bytes for a buffer the caller keeps; offset and length are multiples of
    /// 4. They go to the queue with the frame's own, in the order they were
    /// given, and wait here until they do.
    #[cfg(test)]
    pub fn write_kept(&mut self, buffer: &wgpu::Buffer, offset: u64, bytes: &[u8]) {
        self.write_kept_as(buffer, offset, bytes, UploadCategory::Kept);
    }

    pub fn write_kept_as(&mut self, buffer: &wgpu::Buffer, offset: u64, bytes: &[u8], category: UploadCategory) {
        if !bytes.is_empty() {
            let bytes = self.fill(bytes.len(), [bytes]);
            self.kept.push(Write { buffer: buffer.clone(), offset, bytes, category, turn: self.turn });
        }
    }

    /// Use the source bytes directly as the initial data when supplied, so a
    /// slice written in full only needs its alignment padding zeroed.
    fn fill<'a>(&mut self, size: usize, initial: impl IntoIterator<Item = &'a [u8]>) -> Vec<u8> {
        let mut bytes = Vec::new();
        if size != 0 && let Some((at, _)) = self.spare.iter().enumerate()
            .filter(|(_, bytes)| bytes.capacity() >= size)
            .min_by_key(|(_, bytes)| bytes.capacity())
        {
            bytes = self.spare.swap_remove(at);
            self.spare_bytes -= bytes.capacity();
        }
        Self::filled(bytes, size, initial)
    }

    fn filled<'a>(mut bytes: Vec<u8>, size: usize, initial: impl IntoIterator<Item = &'a [u8]>) -> Vec<u8> {
        if size > bytes.capacity() && size > SMALLEST_PART as usize {
            bytes.reserve_exact(size.next_multiple_of(size.next_power_of_two() / 8));
        } else {
            bytes.reserve(size);
        }
        for part in initial {
            bytes.extend_from_slice(part);
        }
        debug_assert!(bytes.len() <= size);
        bytes.resize(size, 0);
        bytes
    }

    /// Attribute just the writes appended by a caller that only prepares data.
    pub fn attribute<T>(
        &mut self, category: Option<UploadCategory>, prepare: impl FnOnce(&mut Self) -> T,
    ) -> T {
        let Some(category) = category else { return prepare(self) };
        let (first, first_kept, first_direct) = (self.writes.len(), self.kept.len(), self.direct.len());
        let result = prepare(self);
        for write in self.writes[first..].iter_mut().chain(&mut self.kept[first_kept..]) {
            write.category = category;
        }
        for write in &mut self.direct[first_direct..] {
            write.category = category;
        }
        result
    }

    /// Warm-up reserves bindings to request pipelines, but never submits a
    /// draw that reads the bytes. Its ring and draw store are separate.
    pub(crate) fn discard_warm_writes(&mut self) {
        // Warm meshes never assemble frame indices; direct queue writes
        // cannot be withdrawn once staged.
        debug_assert!(self.direct.is_empty());
        let kept = std::mem::take(&mut self.kept);
        let writes = std::mem::take(&mut self.writes);
        self.recycle(kept);
        self.recycle(writes);
    }

    /// Flush the ready draws without ending the turn. The remaining bindings
    /// can append more writes; retain accounting until the end of the view.
    pub(crate) fn flush_prefix(&mut self, gpu: &Gpu) -> Result<(), CreateError> {
        let mut prefix = std::mem::take(&mut self.prefix);
        self.flush(gpu, Some(&mut prefix));
        self.prefix = prefix;
        match &self.failure {
            Some(error) => Err(error.clone()),
            None => Ok(()),
        }
    }

    pub(crate) fn take_prefix(&mut self) -> UploadBytes {
        std::mem::take(&mut self.prefix)
    }

    /// Queues buffered writes and reports them along with direct writes made
    /// since the last flush, before the encoders are submitted.
    pub fn flush(&mut self, gpu: &Gpu, mut breakdown: Option<&mut UploadBytes>) -> u64 {
        let mut written = 0;
        for write in self.direct.drain(..) {
            written += write.size;
            if let Some(bytes) = breakdown.as_deref_mut() {
                bytes.queue_writes += 1;
                bytes.add(write.category, write.size);
            }
        }
        let kept = std::mem::take(&mut self.kept);
        let own = std::mem::take(&mut self.writes);
        let last_kept = kept.len();
        let mut rest = kept.into_iter().chain(own).enumerate().peekable();
        let mut run = Vec::new();
        while let Some((at, first)) = rest.next() {
            let mut end = first.offset + first.bytes.len() as u64;
            run.push(first);
            while let Some((_, next)) = rest.next_if(|(_, next)| next.offset == end && next.buffer == run[0].buffer) {
                end += next.bytes.len() as u64;
                run.push(next);
            }
            let size = end - run[0].offset;
            match write_run(gpu, &run, size) {
                Ok(()) => {
                    written += size;
                    if let Some(bytes) = breakdown.as_deref_mut() {
                        bytes.queue_writes += 1;
                        for write in &run {
                            bytes.add(write.category, write.bytes.len() as u64);
                        }
                    }
                    self.recycle(run.drain(..));
                }
                Err(failure) => {
                    // The owner of a kept buffer takes its bytes as written, so
                    // they are tried again. The frame's own are made anew with
                    // the next picture.
                    if at < last_kept && failure == CreateError::OutOfMemory {
                        self.kept.append(&mut run);
                    } else {
                        self.recycle(run.drain(..));
                    }
                    self.failure = Some(failure);
                }
            }
        }
        written
    }

    fn recycle(&mut self, run: impl IntoIterator<Item = Write>) {
        for write in run {
            self.recycle_bytes(write.bytes);
        }
    }

    fn recycle_bytes(&mut self, mut bytes: Vec<u8>) {
        let capacity = bytes.capacity();
        if capacity != 0 && self.spare.len() < SPARE_LISTS && capacity <= SPARE_BYTES - self.spare_bytes {
            bytes.clear();
            self.spare.push(bytes);
            self.spare_bytes += capacity;
        }
    }
}

fn make_buffer(gpu: &Gpu, what: RingUse, part: u64) -> Result<wgpu::Buffer, CreateError> {
    let size = part * FRAMES;
    if size > gpu.limits.max_buffer_size {
        return Err(CreateError::Invalid(format!("{} take {size} bytes, the device allows {} in a buffer", what.label(), gpu.limits.max_buffer_size)));
    }
    create(gpu, || {
        gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(what.label()),
            size,
            usage: what.usage() | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    })
}

/// Neighbors in one buffer, through one staging buffer.
fn write_run(gpu: &Gpu, run: &[Write], size: u64) -> Result<(), CreateError> {
    let first = &run[0];
    let length = NonZeroU64::new(size).expect("queued writes are nonempty");
    stage_write(gpu, &first.buffer, first.offset, length, |view| {
        let mut at = 0;
        for write in run {
            view.slice(at..at + write.bytes.len()).copy_from_slice(&write.bytes);
            at += write.bytes.len();
        }
        Ok(())
    })
}

fn stage_write(
    gpu: &Gpu, buffer: &wgpu::Buffer, offset: u64, length: NonZeroU64,
    write: impl FnOnce(&mut wgpu::QueueWriteBufferView) -> Result<(), CreateError>,
) -> Result<(), CreateError> {
    create(gpu, || {
        let mut view = gpu.queue.write_buffer_with(buffer, offset, length).ok_or(CreateError::OutOfMemory)?;
        write(&mut view)
    })?
}

/// Room in the ring that is being filled.
pub(crate) struct Reserved {
    write: Write,
    size: usize,
}

impl Reserved {
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        &mut self.write.bytes[..self.size]
    }
}

/// What one call of `bind` or `bind_draw` said.
#[derive(Debug, Default)]
pub(crate) struct Bindings {
    pub probe_stage: Option<(u32, Arc<ShaderStage>)>,
    /// The `Material` block's bytes.
    pub material: Option<Vec<u8>>,
    /// The size of the `Draw` block, whether or not there was room for it.
    pub draw_size: Option<u32>,
    pub textures: Vec<Option<(MaterialTexture, TextureKind)>>,
    pub storage: Vec<Option<StorageData>>,
    pub stencil: Option<u32>,
    pub blend: Option<[f64; 4]>,
    pub scissor: Option<[u32; 4]>,
    /// What the material asked for that the executor does not do.
    pub refused: Option<&'static str>,
}

/// What a material writes a draw's bindings into. `block` takes `Material` and
/// `Draw` only (`View` and `Object` rows are the executor's) and calls `write`
/// only when the kept block is out of date.
pub struct BindingWriter<'a> {
    out: &'a mut Bindings,
    /// Where the `Draw` block goes. `None`: only its size is wanted.
    draw: Option<&'a mut [u8]>,
    /// The kept `Material` block still holds.
    material_holds: bool,
}

impl<'a> BindingWriter<'a> {
    pub(crate) fn new(out: &'a mut Bindings, draw: Option<&'a mut [u8]>) -> Self {
        Self { out, draw, material_holds: false }
    }

    /// For a `bind` whose `Material` block is kept: everything else is noted.
    pub(crate) fn keeping_material(out: &'a mut Bindings) -> Self {
        Self { out, draw: None, material_holds: true }
    }
}

impl BindingWriter<'_> {
    /// Overlay per-emitter values on the material's written Draw block.
    pub fn patch_draw(&mut self, write: &mut dyn FnMut(&mut [u8])) {
        if let Some(bytes) = self.draw.as_deref_mut() {
            write(bytes);
        }
    }

    /// `size` bytes, 0 at first, for `write` to fill. A second call for the same
    /// lifetime takes the place of the first.
    pub fn block(&mut self, lifetime: BlockLifetime, size: u32, write: &mut dyn FnMut(&mut [u8])) {
        match lifetime {
            BlockLifetime::Material if self.material_holds => {}
            BlockLifetime::Material => {
                let mut bytes = self.out.material.take().unwrap_or_default();
                bytes.clear();
                bytes.resize(size as usize, 0);
                write(&mut bytes);
                self.out.material = Some(bytes);
            }
            BlockLifetime::Draw => {
                self.out.draw_size = Some(size);
                let Some(room) = &mut self.draw else { return };
                match room.get_mut(..size as usize) {
                    Some(bytes) => {
                        bytes.fill(0);
                        write(bytes);
                    }
                    None => self.out.refused = Some("a Draw block that grew after its pass was first drawn"),
                }
            }
            BlockLifetime::View | BlockLifetime::Object => self.out.refused = Some("a View or Object block written by a material"),
        }
    }

    /// Texture `index` in binding order, bound with its sampler.
    pub fn texture(&mut self, index: u32, texture: &MaterialTexture, kind: TextureKind) {
        if self.out.probe_stage.as_ref().is_some_and(|(at, _)| *at == index) {
            self.out.probe_stage = None;
        }
        put(&mut self.out.textures, index, (texture.clone(), kind));
    }

    pub(crate) fn packed_probe(&mut self, index: u32, texture: &MaterialTexture, stage: &Arc<ShaderStage>) {
        self.texture(index, texture, TextureKind::D2Array);
        self.out.probe_stage = Some((index, stage.clone()));
    }

    /// Storage buffer `index` in binding order.
    pub fn storage(&mut self, index: u32, data: &StorageData) {
        put(&mut self.out.storage, index, data.clone());
    }

    /// In place of the stage's reference.
    pub fn stencil_reference(&mut self, value: u32) {
        self.out.stencil = Some(value);
    }

    /// In place of the stage's constant.
    pub fn blend_constant(&mut self, value: [f64; 4]) {
        self.out.blend = Some(value);
    }

    /// `[x, y, width, height]` in the target: the draw stays inside, and inside
    /// the stage's own rectangle.
    pub fn scissor(&mut self, pixels: [u32; 4]) {
        self.out.scissor = Some(pixels);
    }
}

fn put<T>(list: &mut Vec<Option<T>>, index: u32, value: T) {
    let index = index as usize;
    if list.len() <= index {
        list.resize_with(index + 1, || None);
    }
    list[index] = Some(value);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two pictures of one app frame lie behind each other; the next app frame
    /// takes the next part, and the fourth the first one's.
    #[test]
    fn one_app_frame_never_writes_a_place_twice() {
        let mut cursor = Cursor::NEW;
        assert_eq!(cursor.take(0, 512), Some(0));
        assert_eq!(cursor.take(0, 256), Some(512));
        for turn in 1..=3 {
            assert!(!cursor.next_frame());
            assert_eq!(cursor.take(turn, 256), Some(turn % 3 * SMALLEST_PART));
        }
    }

    /// A frame that does not fit goes on in a buffer with room for all of it.
    #[test]
    fn room_doubles_and_counts_what_the_frame_has_written() {
        let mut cursor = Cursor::NEW;
        assert_eq!(cursor.take(1, SMALLEST_PART - 256), Some(SMALLEST_PART));
        assert_eq!(cursor.take(1, 512), None);
        cursor.grow(512);
        assert_eq!(cursor.part, SMALLEST_PART * 2);
        assert_eq!(cursor.take(1, 512), Some(SMALLEST_PART * 2));
        cursor.grow(SMALLEST_PART * 5);
        assert_eq!(cursor.part, SMALLEST_PART * 8);
    }

    #[test]
    fn large_turns_keep_three_aligned_regions_without_a_power_of_two_jump() {
        let mut cursor = Cursor { part: 4 << 20, ..Cursor::NEW };
        cursor.grow((4 << 20) + 256);
        assert_eq!(cursor.part, 5 << 20);
        for turn in 0..FRAMES {
            assert_eq!(cursor.take(turn, 5 << 20), Some(turn * (5 << 20)));
            assert!(!cursor.next_frame());
        }
        for _ in 0..10 * SHRINK_AFTER {
            cursor.next_frame();
            assert!(cursor.part.is_multiple_of(u64::from(UNIFORM_ALIGNMENT)));
        }
        assert_eq!(cursor.part, SMALLEST_PART);
    }

    #[test]
    fn room_is_given_back_after_many_quiet_frames_only() {
        let mut cursor = Cursor { part: SMALLEST_PART * 4, ..Cursor::NEW };
        for _ in 1..SHRINK_AFTER {
            assert!(!cursor.next_frame());
        }
        // One full frame and the count begins again.
        assert!(cursor.take(0, SMALLEST_PART).is_some());
        assert!(!cursor.next_frame());
        for _ in 1..SHRINK_AFTER {
            assert!(!cursor.next_frame());
        }
        assert!(cursor.next_frame());
        assert_eq!(cursor.part, SMALLEST_PART * 2);
        let mut smallest = Cursor::NEW;
        assert!((0..SHRINK_AFTER * 2).all(|_| !smallest.next_frame()), "never below the smallest part");
    }

    #[test]
    fn recycled_upload_bytes_are_initialized_for_each_kind_of_write() {
        let mut ring = UploadRing::new();
        ring.recycle_bytes(vec![0xff; 16]);

        let bytes = ring.fill(16, [&[1, 2][..], &[3, 4][..]]);
        assert_eq!(&bytes[..4], &[1, 2, 3, 4]);
        assert_eq!(&bytes[4..], &[0; 12]);
        ring.recycle_bytes(bytes);
        assert_eq!(ring.fill(16, []), [0; 16]);
    }

    #[test]
    fn recycled_staging_is_limited_by_capacity_and_list_count() {
        let mut ring = UploadRing::new();
        ring.recycle_bytes(Vec::with_capacity(SPARE_BYTES + 1));
        assert!(ring.spare.is_empty());
        for _ in 0..3 {
            ring.recycle_bytes(Vec::with_capacity(SPARE_BYTES / 2));
        }
        assert_eq!(ring.spare_bytes, SPARE_BYTES);
        assert_eq!(ring.spare.len(), 2);

        let large = ring.fill(SPARE_BYTES / 2, []);
        assert_eq!(ring.spare_bytes, large.capacity());
        for _ in 0..SPARE_LISTS {
            ring.recycle_bytes(Vec::with_capacity(64));
        }
        assert_eq!(ring.spare.len(), SPARE_LISTS);
        let small = ring.fill(16, []);
        assert_eq!(small.capacity(), 64);
        assert_eq!(ring.spare_bytes, ring.spare.iter().map(Vec::capacity).sum::<usize>());
        assert!(ring.spare.iter().any(|bytes| bytes.capacity() == large.capacity()));
    }

    #[test]
    fn frame_indices_stage_ordered_parts_and_count_them_once() {
        let Some(gpu) = crate::harness::device::gpu_for("frame_indices_stage_ordered_parts_and_count_them_once") else { return };
        let mut ring = UploadRing::new();
        ring.begin_app_frame(1);
        let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readable frame index lane"),
            size: FRAMES * SMALLEST_PART,
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        ring.lanes[RingUse::Index as usize].buffer = Some(buffer.clone());
        let start = SMALLEST_PART;
        gpu.queue.write_buffer(&buffer, start, &[0xff; 48]);

        let first = ring.frame_indices(gpu, 3, [&[71, 9][..], &[], &[24]].into_iter()).unwrap();
        assert_eq!(first.range, start..start + 12);
        assert!(ring.writes.is_empty(), "no intermediate upload vector");
        ring.flush_prefix(gpu).unwrap();

        let other = ring.write(gpu, RingUse::Index, bytemuck::bytes_of(&17u32)).unwrap();
        assert_eq!(other.range, start + 16..start + 20);
        let last = ring.frame_indices(gpu, 1, std::iter::once(&[93][..])).unwrap();
        assert_eq!(last.range, start + 32..start + 36);
        let empty = ring.frame_indices(gpu, 0, std::iter::empty()).unwrap();
        assert_eq!(empty.range, start + 48..start + 48);

        let mut bytes = ring.take_prefix();
        assert_eq!(bytes, UploadBytes { frame_indices: 16, queue_writes: 1, ..UploadBytes::default() });
        assert_eq!(ring.flush(gpu, Some(&mut bytes)), 32);
        assert_eq!(bytes, UploadBytes { frame_indices: 32, indices: 16, queue_writes: 3, ..UploadBytes::default() });
        assert_eq!(ring.flush(gpu, None), 0);
        assert_eq!(ring.take_prefix(), UploadBytes::default());

        let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame index readback"),
            size: 48,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        encoder.copy_buffer_to_buffer(&buffer, start, &readback, 0, 48);
        encoder.map_buffer_on_submit(&readback, wgpu::MapMode::Read, .., |result| result.expect("map index bytes"));
        let submission = gpu.queue.submit([encoder.finish()]);
        gpu.device.poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: Some(std::time::Duration::from_secs(30)),
        }).unwrap();
        let mapped = readback.slice(..).get_mapped_range().unwrap();
        assert_eq!(&*mapped, bytemuck::cast_slice::<_, u8>(&[71u32, 9, 24, 0, 17, 0, 0, 0, 93, 0, 0, 0]));
        drop(mapped);
        readback.unmap();
    }

    #[test]
    fn refused_direct_write_is_not_counted_and_can_be_retried() {
        let Some(gpu) = crate::harness::device::gpu_for("refused_direct_write_is_not_counted_and_can_be_retried") else { return };
        let mut ring = UploadRing::new();
        ring.begin_app_frame(1);
        let lane = RingUse::Index as usize;
        ring.lanes[lane].buffer = Some(gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("index buffer without copy destination usage"),
            size: FRAMES * SMALLEST_PART,
            usage: wgpu::BufferUsages::INDEX,
            mapped_at_creation: false,
        }));
        let failed = ring.frame_indices(gpu, 1, std::iter::once(&[1][..]));
        assert!(matches!(failed, Err(CreateError::Invalid(_))));
        assert_eq!(ring.flush(gpu, None), 0);

        ring.lanes[lane].buffer = None;
        let retried = ring.frame_indices(gpu, 1, std::iter::once(&[1][..])).unwrap();
        assert_eq!(retried.range, SMALLEST_PART + 16..SMALLEST_PART + 20);
        assert_eq!(ring.flush(gpu, None), 16);
        assert_eq!(ring.flush(gpu, None), 0);
        gpu.queue.submit([]);
    }

    #[test]
    fn upload_categories_follow_payloads_when_neighboring_writes_share_one_queue_write() {
        let Some(gpu) = crate::harness::device::gpu_for("upload_categories_follow_payloads_when_neighboring_writes_share_one_queue_write") else { return };
        let mut ring = UploadRing::new();
        ring.begin_app_frame(1);
        let view = ring.reserve_as(gpu, RingUse::Uniform, UploadCategory::ViewUniforms, 16).unwrap();
        ring.write_reserved(view);
        ring.write_as(gpu, RingUse::Uniform, UploadCategory::DrawUniforms, &[1; 32]).unwrap();
        ring.write(gpu, RingUse::Uniform, &[]).unwrap();
        ring.attribute(Some(UploadCategory::Screen), |ring| ring.write(gpu, RingUse::Uniform, &[2; 8])).unwrap();
        let kept = make_buffer(gpu, RingUse::Storage, SMALLEST_PART).unwrap();
        ring.write_kept_as(&kept, 0, &[3; 96], UploadCategory::InstanceRows);
        ring.write_kept(&kept, 96, &[4; 8]);
        ring.write(gpu, RingUse::Index, &[5; 4]).unwrap();

        let mut bytes = UploadBytes::default();
        let total = ring.flush(gpu, Some(&mut bytes));
        let uniform = u64::from(UNIFORM_ALIGNMENT);
        assert_eq!(total, 3 * uniform + 96 + 8 + 16);
        assert_eq!(bytes.total(), total);
        assert_eq!(bytes, UploadBytes {
            view_uniforms: uniform, draw_uniforms: uniform, screen: uniform, instance_rows: 96,
            kept: 8, indices: 16, queue_writes: 3, ..UploadBytes::default()
        });

        ring.write(gpu, RingUse::Storage, &[6; 4]).unwrap();
        assert_eq!(ring.flush(gpu, None), uniform);
        assert_eq!(ring.flush(gpu, None), 0);
        gpu.queue.submit([]);
    }

    #[test]
    fn early_and_final_uploads_count_each_write_once() {
        let Some(gpu) = crate::harness::device::gpu_for("early_and_final_uploads") else { return };
        let mut ring = UploadRing::new();
        ring.begin_app_frame(1);
        ring.write(gpu, RingUse::Index, &[5; 4]).unwrap();
        ring.flush_prefix(gpu).unwrap();
        ring.write(gpu, RingUse::Storage, &[6; 4]).unwrap();
        let mut bytes = ring.take_prefix();
        let written = bytes.total() + ring.flush(gpu, Some(&mut bytes));
        assert_eq!(written, bytes.total());
        assert_eq!(bytes.indices, 16);
        assert_eq!(bytes.storage, u64::from(UNIFORM_ALIGNMENT));
        assert_eq!(bytes.queue_writes, 2);
        assert_eq!(ring.take_prefix(), UploadBytes::default());
        assert_eq!(ring.flush(gpu, None), 0);
        gpu.queue.submit([]);
    }

    #[test]
    fn refused_queue_writes_do_not_count_as_uploaded() {
        let Some(gpu) = crate::harness::device::gpu_for("refused_queue_writes_do_not_count_as_uploaded") else { return };
        let mut ring = UploadRing::new();
        let kept = make_buffer(gpu, RingUse::Storage, SMALLEST_PART).unwrap();
        ring.write_kept_as(&kept, kept.size(), &[0; 4], UploadCategory::ObjectUniforms);
        ring.write_kept_as(&kept, 0, &[1; 4], UploadCategory::MaterialUniforms);
        let mut bytes = UploadBytes::default();
        assert_eq!(ring.flush(gpu, Some(&mut bytes)), 4);
        assert_eq!(bytes, UploadBytes { material_uniforms: 4, queue_writes: 1, ..UploadBytes::default() });
        assert!(matches!(ring.failure, Some(CreateError::Invalid(_))));
        gpu.queue.submit([]);
    }

    /// A Draw block is measured without a call of `write`, then written into
    /// the room made for it, zeros first.
    #[test]
    fn a_draw_block_is_measured_then_written() {
        let mut seen = Bindings::default();
        BindingWriter::new(&mut seen, None).block(BlockLifetime::Draw, 32, &mut |_| panic!("only the size is asked for"));
        assert_eq!(seen.draw_size, Some(32));

        let mut room = [9u8; 48];
        let mut seen = Bindings::default();
        BindingWriter::new(&mut seen, Some(&mut room)).block(BlockLifetime::Draw, 32, &mut |bytes| bytes[4] = 1);
        assert_eq!((room[0], room[4], room[31], room[32]), (0, 1, 0, 9));
        assert!(seen.refused.is_none());

        let mut small = [0u8; 16];
        let mut seen = Bindings::default();
        BindingWriter::new(&mut seen, Some(&mut small)).block(BlockLifetime::Draw, 32, &mut |_| panic!("there is no room"));
        assert!(seen.refused.is_some());
    }

    /// A kept Material block is not written again; what else the material says
    /// is noted all the same.
    #[test]
    fn a_kept_block_is_not_written() {
        let mut seen = Bindings::default();
        let mut writer = BindingWriter::keeping_material(&mut seen);
        writer.block(BlockLifetime::Material, 16, &mut |_| panic!("it holds"));
        writer.stencil_reference(3);
        assert!(seen.material.is_none() && seen.refused.is_none());
        assert_eq!(seen.stencil, Some(3));
    }

    #[test]
    fn rows_of_the_executor_are_refused() {
        for lifetime in [BlockLifetime::View, BlockLifetime::Object] {
            let mut seen = Bindings::default();
            BindingWriter::new(&mut seen, None).block(lifetime, 16, &mut |_| panic!("not a material's block"));
            assert!(seen.refused.is_some() && seen.material.is_none());
        }
    }
}
