//! What one frame writes for the GPU: the ring of buffers its bytes go into,
//! and what a material writes a draw's bindings into.
//!
//! A `Queue::write_buffer` makes a staging buffer of its own and costs 1.3 to
//! 1.6 µs a call; one upload of 5 MB costs 0.47 ms. So everything a view
//! writes in a frame is gathered in memory and handed to the queue once
//! ([`UploadRing::flush`]), one write for each run of neighbors.
//!
//! A write to a buffer takes effect before the next submission, not where the
//! commands stand. Bytes of one app frame therefore never overwrite each other,
//! however often the view is drawn in it: the ring goes on from where the last
//! picture of that app frame stopped, and starts again only with the next one.

use std::num::NonZeroU64;
use std::ops::Range;

use blam_shade::interface::{BlockLifetime, TextureKind};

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

/// Emptied byte lists kept for the next frame.
const SPARE_LISTS: usize = 16;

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

    /// Parts with room for all of this app frame and `size` bytes more, at
    /// least twice as large. The caller goes on in another buffer.
    fn grow(&mut self, size: u64) {
        self.part = (self.frame + size).next_power_of_two().max(self.part * 2);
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
        self.part /= 2;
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
    /// The ring's app frame they were made in.
    turn: u64,
}

/// Buffers for what one app frame writes: three frames of room, doubled when
/// short. One per view.
///
/// When the room runs out in the middle of a frame the ring goes on in a second
/// buffer. What was handed out before stays valid: every [`RingSlice`] holds
/// the buffer it lies in.
pub(crate) struct UploadRing {
    app_frame: Option<u64>,
    /// Counts the app frames the ring has seen.
    turn: u64,
    /// By [`RingUse`].
    lanes: [Lane; RingUse::COUNT],
    writes: Vec<Write>,
    /// For buffers that are not the ring's ([`Self::write_kept`]).
    kept: Vec<Write>,
    spare: Vec<Vec<u8>>,
    /// Why the last [`Self::flush`] lost bytes, for the next caller that can
    /// hand an error on.
    failure: Option<CreateError>,
}

impl UploadRing {
    pub fn new() -> Self {
        Self {
            app_frame: None,
            turn: 0,
            lanes: std::array::from_fn(|_| Lane { cursor: Cursor::NEW, buffer: None }),
            writes: Vec::new(),
            kept: Vec::new(),
            spare: Vec::new(),
            failure: None,
        }
    }

    pub(crate) fn buffers(&self) -> impl Iterator<Item = &wgpu::Buffer> {
        self.lanes.iter().filter_map(|lane| lane.buffer.as_ref())
            .chain(self.writes.iter().chain(&self.kept).map(|write| &write.buffer))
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

    pub fn write(&mut self, gpu: &Gpu, what: RingUse, bytes: &[u8]) -> Result<RingSlice, CreateError> {
        let mut reserved = self.reserve(gpu, what, bytes.len() as u64)?;
        reserved.bytes_mut().copy_from_slice(bytes);
        Ok(self.write_reserved(reserved))
    }

    /// Room that workers fill, each its own part: write into `bytes_mut` of the
    /// result, then `write_reserved`. The bytes are 0 until then.
    pub fn reserve(&mut self, gpu: &Gpu, what: RingUse, size: u64) -> Result<Reserved, CreateError> {
        if let Some(failure) = self.failure.take() {
            return Err(failure);
        }
        // Filled up to the next place a slice may start, so neighbors meet and
        // go to the queue as one write.
        let whole = size.next_multiple_of(what.alignment());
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
        let mut bytes = self.spare.pop().unwrap_or_default();
        bytes.resize(whole as usize, 0);
        Ok(Reserved { write: Write { buffer, offset, bytes, turn }, size: size as usize })
    }

    pub fn write_reserved(&mut self, reserved: Reserved) -> RingSlice {
        let Reserved { write, size } = reserved;
        let slice = RingSlice { buffer: write.buffer.clone(), range: write.offset..write.offset + size as u64 };
        self.writes.push(write);
        slice
    }

    /// Bytes for a buffer the caller keeps; offset and length are multiples of
    /// 4. They go to the queue with the frame's own, in the order they were
    /// given, and wait here until they do.
    pub fn write_kept(&mut self, buffer: &wgpu::Buffer, offset: u64, bytes: &[u8]) {
        let mut copy = self.spare.pop().unwrap_or_default();
        copy.extend_from_slice(bytes);
        self.kept.push(Write { buffer: buffer.clone(), offset, bytes: copy, turn: self.turn });
    }

    /// Warm-up reserves bindings to request pipelines, but never submits a
    /// draw that reads the bytes. Its ring and draw store are separate.
    pub(crate) fn discard_warm_writes(&mut self) {
        let kept = std::mem::take(&mut self.kept);
        let writes = std::mem::take(&mut self.writes);
        self.recycle(kept);
        self.recycle(writes);
    }

    /// Hands everything written since the last call to the queue; once per view,
    /// before the encoders are submitted. The number of bytes, for `FrameStats`.
    pub fn flush(&mut self, gpu: &Gpu) -> u64 {
        let mut written = 0;
        let kept = std::mem::take(&mut self.kept);
        let own = std::mem::take(&mut self.writes);
        let last_kept = kept.len();
        let mut rest = kept.into_iter().chain(own).enumerate().peekable();
        while let Some((at, first)) = rest.next() {
            let buffer = first.buffer.clone();
            let mut end = first.offset + first.bytes.len() as u64;
            let mut run = vec![first];
            while let Some((_, next)) = rest.next_if(|(_, next)| next.offset == end && next.buffer == buffer) {
                end += next.bytes.len() as u64;
                run.push(next);
            }
            match write_run(gpu, &run) {
                Ok(bytes) => {
                    written += bytes;
                    self.recycle(run);
                }
                Err(failure) => {
                    // The owner of a kept buffer takes its bytes as written, so
                    // they are tried again. The frame's own are made anew with
                    // the next picture.
                    if at < last_kept && failure == CreateError::OutOfMemory {
                        self.kept.extend(run);
                    }
                    self.failure = Some(failure);
                }
            }
        }
        written
    }

    fn recycle(&mut self, run: Vec<Write>) {
        for write in run {
            if self.spare.len() == SPARE_LISTS {
                return;
            }
            let mut bytes = write.bytes;
            bytes.clear();
            self.spare.push(bytes);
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
fn write_run(gpu: &Gpu, run: &[Write]) -> Result<u64, CreateError> {
    let Some(first) = run.first() else { return Ok(0) };
    let size: u64 = run.iter().map(|write| write.bytes.len() as u64).sum();
    let Some(length) = NonZeroU64::new(size) else { return Ok(0) };
    let staged = create(gpu, || {
        let Some(mut view) = gpu.queue.write_buffer_with(&first.buffer, first.offset, length) else { return false };
        let mut at = 0;
        for write in run {
            view.slice(at..at + write.bytes.len()).copy_from_slice(&write.bytes);
            at += write.bytes.len();
        }
        true
    })?;
    if staged { Ok(size) } else { Err(CreateError::OutOfMemory) }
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
        put(&mut self.out.textures, index, (texture.clone(), kind));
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
