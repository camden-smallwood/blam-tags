//! What the mesh draws of a planned frame bind, ready to record.
//!
//! A draw binds four groups: instance rows, textures, storage buffers and
//! uniform blocks. Nearly all of it is the same as a frame ago, so a view keeps
//! it (`DrawStore`) and each frame writes what moved:
//!
//! - **Rows** of our own WGSL: one buffer, a row for each instance by slot. A
//!   second draw of an instance with another fade, or a merged draw of instances
//!   that do not follow each other, takes copies behind them.
//! - **Material blocks** in two buffers, those that stay and those that move,
//!   and **Object blocks** in a third.
//! - **View rows and Draw blocks**, vertices made on the CPU and the records of
//!   effects: written for every frame, in the view's `UploadRing`.
//! - **Bind groups** by what they hold, never by who asked. Offsets into the
//!   blocks are dynamic, so draws that differ in their values alone share them.
//!
//! The materials are asked, and rows and blocks written, on the workers of the
//! pool. Every piece of work owns the place its answer goes to, so the result
//! does not depend on which worker had it or when it was done.
//!
//! Nothing here waits. A draw whose pipeline or texture is not there yet is
//! counted and left out, and everything else is asked for all the same, so that
//! it is all on its way at once.

use std::cell::OnceCell;
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hash, Hasher};
use std::num::NonZeroU64;
use std::ops::Range;
use std::sync::{Arc, LazyLock, Mutex, PoisonError, Weak};

use blam_shade::engine_constants::{ConstantFamily, ConstantTable, EngineConstant};
use blam_shade::interface::{
    BlockLifetime, INSTANCE_GROUP, STORAGE_GROUP, TEXTURE_GROUP, TextureKind, UNIFORM_GROUP, WgpuInterface, sampler_binding, texture_binding,
};
use blam_shade::stage::{ShaderId, ShaderStage};
use blam_shade::uniform_writer::UniformWriter;
use blam_sim::render::render_view::View;
use blam_tags::render_geometry::buffer::{BufferId, VertexRange};

use crate::cache::ResourceCaches;
use crate::cache::geometry_cache::{MeshBinding, MeshLookup};
use crate::cache::texture_cache::{CachedTexture, Need, TextureCache, TextureKey, TextureLookup};
use crate::main::load_pool::LoadPool;
use crate::rasterizer::rasterizer::Gpu;
use crate::rasterizer::rasterizer_constants::{GroupLayout, PassBindings, PassLayout, PassLayouts, Sampled, StageReads, TextureUse};
use crate::rasterizer::rasterizer_dynamic_buffer::{BindingWriter, Bindings, RingSlice, RingUse, UNIFORM_ALIGNMENT, UploadCategory, UploadRing};
use crate::rasterizer::rasterizer_errors::{CreateError, create};
use crate::rasterizer::rasterizer_render_targets::HDR_FORMAT;
use crate::rasterizer::rasterizer_sampler_state_cache::{Filter, SamplerState};
use crate::rasterizer::rasterizer_states::{
    PassState, PipelineDesc, PipelineKey, PipelineLayoutKey, PipelineState, PolygonKey, StandardLayoutId, TargetSetId, VertexLayoutId,
};
use crate::rasterizer::rasterizer_stipple_odst::{STIPPLE, stipple_threshold};
use crate::rasterizer::rasterizer_textures::GpuTexture;
use crate::rasterizer::rasterizer_vertex_definitions::placeholder_layout;
use crate::render::render_frame_graph::{CompiledFrame, GraphCaps, StageFormats, stage_formats};
use crate::render::render_frame_ids::StageId;
use crate::render::render_instance::InstanceRow;
use crate::render::render_mesh::{MeshId, PartKind};
use crate::render::render_plan::{DrawInstance, EffectAt, FrameIndices, FramePlan, PlannedDraw, PlannedIndices, ResolvedPass};
#[cfg(debug_assertions)]
use crate::render::render_screen_stages::TexelReads;
use crate::render::render_stages::{DrawOverrides, DrawStage, FrameDesc, StageDesc, StageKind, TargetRef, TextureSlot, ViewIndices};
use crate::render::render_transparents::TRANSPARENT_ENTRY;
use crate::render::render_world::{DynamicMeshes, LevelAssets, WorldId, WorldRef};
use crate::render::views::render_view_frame::{FramePacket, ViewFrame};
use crate::render_methods::dressed::Dressed;
use crate::render_methods::dx9_material::{CeCarryState, CeCarryWrites};
use crate::render_methods::engine_rows::{object_row_stamp, view_variants, write_object_row, write_view_row};
use crate::render_methods::gen3_entries::{DECAL_ALBEDO_ENTRY, DECAL_BUMP_ENTRY, DECAL_LIT_ENTRY, TRANSPARENT_WITHOUT_TRANSFER};
use crate::render_methods::render_method_submit::{
    DrawContext, EntryName, MaterialPasses, MaterialTexture, ObjectRows, Pass, Sharing, StorageData, ViewVariant,
};
use crate::render_methods::shader_pass::{ShaderPass, member_range, named_texture, texture_index};

/// Draws that one worker takes at a time.
const DRAWS: usize = 256;
/// The same for work that is worth more than a draw: a material that is asked
/// what it binds, an object's row, a view's row, a shader's text.
const BINDS: usize = 64;
const OBJECTS: usize = 64;
const VIEWS: usize = 8;
static PLACEHOLDER_LAYOUT: LazyLock<VertexLayoutId> = LazyLock::new(|| placeholder_layout().id());
const TEXTS: usize = 8;

/// App frames that what nobody used is kept.
const KEPT_FRAMES: u64 = 120;
/// App frames that a group is kept that holds one of the frame's own targets or
/// a part of the ring. A view that is being resized has other targets in every
/// frame, and a group keeps the old ones in memory. The ring is back at the same
/// place after three.
const KEPT_BRIEF_FRAMES: u64 = 3;
/// App frames from one look for unused things to the next.
const SWEEP_EVERY: u64 = 16;
/// App frames in a row that a buffer is less than a quarter full before it is
/// given back.
const SHRINK_AFTER: u32 = 300;
/// A buffer of this size or less is never given back.
const SMALLEST_HEAP: u32 = 64 * 1024;
/// Changed bytes that lie no farther apart than this go up as one write: a write
/// costs as much as copying some 10 KB.
const GAP: u32 = 8 * 1024;

/// The texts about draws that could not be prepared, at most.
const MOST_PROBLEMS: usize = 16;

/// Report the first lookup of each pending image in a prepare call.
#[cfg(feature = "test-support")]
static TRACE_WAITING_IMAGES: LazyLock<bool> =
    LazyLock::new(|| std::env::var_os("BLAM_TRACE_WAITING_IMAGES").is_some_and(|value| value == "1"));

const ROW: u32 = size_of::<InstanceRow>() as u32;

pub(crate) struct PrepareCx<'a> {
    /// Unsubmitted work uses its own store and never needs draw uploads.
    pub warm: bool,
    /// Only for unsubmitted warm work after cache pressure.
    pub pipeline_only: bool,
    pub gpu: &'a Gpu,
    pub packet: &'a FramePacket,
    pub frame: &'a ViewFrame,
    pub recipe: &'a FrameDesc,
    pub sets: &'a [TargetSetId],
    pub compiled: &'a CompiledFrame,
    /// By index of [`CompiledFrame::targets`].
    pub targets: &'a [GpuTexture],
    pub pool: &'a LoadPool,
}

/// Things a frame still waits for, each counted once.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Pending {
    pub pipelines: u32,
    pub textures: u32,
    pub meshes: u32,
}

pub(crate) struct PreparedDraws {
    /// Packed once per resolved mesh, shared by all draws in this frame.
    pub vertices: Vec<(wgpu::Buffer, Range<u64>)>,
    /// By stage index, in the plan's order. One draw for each planned one, but
    /// for those that are left out.
    pub stages: Vec<Vec<PreparedDraw>>,
    pub pending: Pending,
    /// Only for warm-up: retry the piece once its outstanding links finish.
    pub waiting_links: Vec<PipelineKey>,
    pub waiting_stage: Option<(StageId, &'static str)>,
    pub blocks_written: u32,
    pub blocks_kept: u32,
    /// Why draws are missing for good, in the order of the plan.
    pub problems: Vec<String>,
}

/// Ready to record: nothing in it is looked up again.
pub(crate) struct PreparedDraw {
    pub pipeline: Arc<wgpu::RenderPipeline>,
    /// Rows, textures, storage, blocks. `offsets[..offset_count]` belong to
    /// group 3.
    pub groups: [Option<wgpu::BindGroup>; 4],
    pub offsets: [u32; 4],
    pub offset_count: u8,
    /// Slot 0 the vertices, then the mesh's further streams.
    pub vertices: Range<usize>,
    pub indices: (wgpu::Buffer, wgpu::IndexFormat, Range<u64>),
    pub index_range: Range<u32>,
    /// The rows of the instances, which the shaders read by `instance_index`;
    /// for a mesh with a stream of its own instances, elements of that.
    pub instance_range: Range<u32>,
    /// The counts of [`DrawStage::indirect`], in place of both ranges.
    pub indirect: Option<Arc<wgpu::Buffer>>,
    /// `None`: the stage's own.
    pub stencil: Option<u32>,
    pub blend: Option<[f64; 4]>,
    pub scissor: Option<[u32; 4]>,
    /// As [`PlannedDraw::copy_before`].
    pub copy_before: u8,
    pub(crate) ordinal: usize,
    #[cfg(debug_assertions)]
    pub texel_reads: Option<Arc<TexelReads>>,
}

// ---------------------------------------------------------------- tables

/// For keys made of our own numbers and addresses, of which a frame looks up
/// thousands. Nothing out of a file is hashed with it.
#[derive(Default)]
struct QuickHasher(u64);

impl Hasher for QuickHasher {
    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut word = [0; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            self.write_u64(u64::from_le_bytes(word));
        }
    }

    fn write_u8(&mut self, value: u8) {
        self.write_u64(u64::from(value));
    }

    fn write_u16(&mut self, value: u16) {
        self.write_u64(u64::from(value));
    }

    fn write_u32(&mut self, value: u32) {
        self.write_u64(u64::from(value));
    }

    fn write_u64(&mut self, value: u64) {
        self.0 = (self.0.rotate_left(5) ^ value).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    fn write_usize(&mut self, value: usize) {
        self.write_u64(value as u64);
    }

    fn finish(&self) -> u64 {
        // The high bits are the well mixed ones, a table takes the low ones.
        self.0.rotate_left(26)
    }
}

type Quick = BuildHasherDefault<QuickHasher>;

/// Kept things by key. A thing's number holds until the next [`Self::sweep`].
struct Table<K, V> {
    places: HashMap<K, u32, Quick>,
    rows: Vec<Kept<K, V>>,
}

struct Kept<K, V> {
    key: K,
    value: V,
    /// The app frame it was last asked for.
    used: u64,
}

impl<K: Clone + Eq + Hash, V> Table<K, V> {
    fn new() -> Self {
        Self { places: HashMap::default(), rows: Vec::new() }
    }

    /// The number of `key`, which is now in use.
    fn find(&mut self, key: &K, now: u64) -> Option<u32> {
        let at = *self.places.get(key)?;
        self.rows[at as usize].used = now;
        Some(at)
    }

    fn add(&mut self, key: K, value: V, now: u64) -> u32 {
        let at = self.rows.len() as u32;
        self.places.insert(key.clone(), at);
        self.rows.push(Kept { key, value, used: now });
        at
    }

    fn get(&self, at: u32) -> &V {
        &self.rows[at as usize].value
    }

    fn get_mut(&mut self, at: u32) -> &mut V {
        &mut self.rows[at as usize].value
    }

    fn values_mut(&mut self) -> impl Iterator<Item = &mut V> {
        self.rows.iter_mut().map(|row| &mut row.value)
    }

    /// Everything last used before app frame `since` goes to `gone`; the rest
    /// gets new numbers.
    fn sweep(&mut self, since: u64, mut gone: impl FnMut(V)) {
        if self.rows.iter().all(|row| row.used >= since) {
            return;
        }
        self.places.clear();
        for row in std::mem::take(&mut self.rows) {
            if row.used >= since {
                self.places.insert(row.key.clone(), self.rows.len() as u32);
                self.rows.push(row);
            } else {
                gone(row.value);
            }
        }
    }

    fn clear(&mut self) {
        self.places.clear();
        self.rows.clear();
    }
}

/// The last answer of a table: draws come in runs that ask the same.
struct Memo<K>(Option<(K, u32)>);

impl<K: PartialEq> Memo<K> {
    fn get(&self, key: &K) -> Option<u32> {
        self.0.as_ref().filter(|(last, _)| last == key).map(|(_, at)| *at)
    }

    fn set(&mut self, key: K, at: u32) -> u32 {
        self.0 = Some((key, at));
        at
    }
}

/// Runs `work` over `items` on the pool, `chunk` of them at a time. Each item is
/// all that its call may change, so the outcome is that of a plain loop.
fn in_chunks<T: Send>(pool: &LoadPool, chunk: usize, items: &mut [T], work: impl Fn(&mut T) + Sync) {
    if items.len() <= chunk || pool.threads() == 1 {
        items.iter_mut().for_each(work);
        return;
    }
    // Each chunk is taken out of its lock by the one worker that gets it.
    let chunks: Vec<Mutex<Option<&mut [T]>>> = items.chunks_mut(chunk).map(|chunk| Mutex::new(Some(chunk))).collect();
    pool.map(&chunks, |chunk| {
        let taken = chunk.lock().unwrap_or_else(PoisonError::into_inner).take();
        taken.into_iter().flatten().for_each(&work);
    });
}

/// Live inline preparation consumes the slices as they are split. Only
/// parallel work needs a list of disjoint borrows to hand to the workers.
fn write_jobs<T: Send>(pool: &LoadPool, chunk: usize, jobs: impl Iterator<Item = T>, write: impl Fn(&mut T) + Sync) {
    if pool.threads() == 1 || jobs.size_hint().1.is_some_and(|count| count <= chunk) {
        for mut job in jobs {
            write(&mut job);
        }
    } else {
        let mut jobs: Vec<_> = jobs.collect();
        in_chunks(pool, chunk, &mut jobs, write);
    }
}

/// Take the next block from a reservation while building worker jobs.
fn take_piece<'a>(rest: &mut &'a mut [u8], size: u32) -> &'a mut [u8] {
    let (piece, after) = std::mem::take(rest).split_at_mut(size as usize);
    *rest = after;
    piece
}

/// Joins ranges that touch or lie at most `gap` apart. Takes them in any order,
/// gives them back in theirs.
fn joined(ranges: &mut Vec<Range<u32>>, gap: u32) -> std::vec::Drain<'_, Range<u32>> {
    ranges.sort_unstable_by_key(|range| range.start);
    ranges.dedup_by(|range, last| {
        if range.start <= last.end.saturating_add(gap) {
            last.end = last.end.max(range.end);
            true
        } else {
            false
        }
    });
    ranges.drain(..)
}

fn within(range: &Range<u32>) -> Range<usize> {
    range.start as usize..range.end as usize
}

// ---------------------------------------------------------------- blocks

/// Where a block lies. `size` is what is bound of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Place {
    at: u32,
    size: u32,
}

/// The size a block of `size` bytes is given. Blocks of few different sizes
/// share their bind groups. `None`: the device cannot bind that much.
fn class_of(size: u32, limit: u32) -> Option<u32> {
    let limit = limit & !(UNIFORM_ALIGNMENT - 1);
    (size <= limit).then(|| size.max(UNIFORM_ALIGNMENT).checked_next_power_of_two().map_or(limit, |class| class.min(limit)))
}

/// Retained object and material rows are repeated thousands of times.
/// Subdivide large classes while keeping every dynamic offset aligned.
fn retained_class(size: u32, limit: u32) -> Option<u32> {
    let upper = class_of(size, limit)?;
    let step = (upper.next_power_of_two() / 8).max(UNIFORM_ALIGNMENT);
    Some(size.max(1).next_multiple_of(step).min(upper))
}

/// Four growth steps per doubling above 1 MiB. The contents of a growing
/// heap must be re-uploaded, so don't grow by just one row at a time.
fn heap_capacity(size: u64, limit: u64) -> u64 {
    let upper = size.next_power_of_two();
    let room = if size > 1 << 20 { size.next_multiple_of(upper / 8) } else { upper };
    room.min(limit & !3).max(size)
}

/// Uniform blocks that outlive a frame, in one buffer, with a copy of what the
/// buffer holds.
struct Blocks {
    label: &'static str,
    bytes: Vec<u8>,
    buffer: Option<wgpu::Buffer>,
    /// Places given back, by size.
    free: Vec<(u32, Vec<u32>)>,
    /// Bytes in use.
    live: u32,
    /// Changed since the last upload.
    dirty: Vec<Range<u32>>,
    /// App frames in a row that it was mostly empty.
    quiet: u32,
}

impl Blocks {
    fn new(label: &'static str) -> Self {
        Self { label, bytes: Vec::new(), buffer: None, free: Vec::new(), live: 0, dirty: Vec::new(), quiet: 0 }
    }

    /// A place for a block of `size` bytes, a result of [`class_of`]. What it
    /// holds is left from before.
    fn take(&mut self, size: u32) -> Place {
        self.live += size;
        let free = self.free.iter_mut().find(|(of, _)| *of == size).and_then(|(_, places)| places.pop());
        let at = free.unwrap_or_else(|| {
            let at = self.bytes.len();
            self.bytes.resize(at + size as usize, 0);
            at as u32
        });
        Place { at, size }
    }

    fn give_back(&mut self, place: Place) {
        self.live -= place.size;
        match self.free.iter_mut().find(|(of, _)| *of == place.size) {
            Some((_, places)) => places.push(place.at),
            None => self.free.push((place.size, vec![place.at])),
        }
    }

    /// `bytes` at the start of `place`. False: they are there already.
    fn write(&mut self, place: Place, bytes: &[u8]) -> bool {
        let start = place.at as usize;
        let held = &mut self.bytes[start..start + bytes.len()];
        if held == bytes {
            return false;
        }
        held.copy_from_slice(bytes);
        self.dirty.push(place.at..place.at + (bytes.len() as u32).next_multiple_of(4));
        true
    }

    /// The bytes of `places`, which are in the order they lie in, to be written.
    fn open(&mut self, places: impl Iterator<Item = Place>) -> impl Iterator<Item = &mut [u8]> {
        let mut rest = self.bytes.as_mut_slice();
        let dirty = &mut self.dirty;
        let mut passed = 0;
        places
            .map(move |place| {
                dirty.push(place.at..place.at + place.size);
                let (_, from) = std::mem::take(&mut rest).split_at_mut((place.at - passed) as usize);
                let (own, after) = from.split_at_mut(place.size as usize);
                rest = after;
                passed = place.at + place.size;
                own
            })
    }

    /// Hands what changed to `uploads`: the buffer, `None` before the first
    /// block.
    fn upload(&mut self, gpu: &Gpu, uploads: &mut UploadRing, category: UploadCategory) -> Result<Option<wgpu::Buffer>, CreateError> {
        if self.bytes.is_empty() {
            return Ok(None);
        }
        let needed = self.bytes.len() as u64;
        let buffer = match &self.buffer {
            Some(buffer) if buffer.size() >= needed => buffer.clone(),
            _ => {
                let buffer = kept_buffer(gpu, self.label, needed.max(u64::from(SMALLEST_HEAP)), wgpu::BufferUsages::UNIFORM, gpu.limits.max_buffer_size)?;
                self.dirty.clear();
                self.dirty.push(0..self.bytes.len() as u32);
                self.buffer.insert(buffer).clone()
            }
        };
        for range in joined(&mut self.dirty, GAP) {
            uploads.write_kept_as(&buffer, u64::from(range.start), &self.bytes[within(&range)], category);
        }
        Ok(Some(buffer))
    }

    /// One app frame more. True: it has been mostly empty for long, and its
    /// owner may as well begin anew.
    fn rest(&mut self) -> bool {
        let held = self.bytes.len() as u32;
        self.quiet = if held > SMALLEST_HEAP && self.live < held / 4 { self.quiet + 1 } else { 0 };
        self.quiet >= SHRINK_AFTER
    }

    fn clear(&mut self) {
        *self = Self::new(self.label);
    }
}

/// A buffer with room for at least `size` bytes, and for some growth as far as
/// `limit` allows it.
fn kept_buffer(gpu: &Gpu, label: &'static str, size: u64, usage: wgpu::BufferUsages, limit: u64) -> Result<wgpu::Buffer, CreateError> {
    if size > limit {
        return Err(CreateError::Invalid(format!("{label} take {size} bytes, the device allows {limit}")));
    }
    let descriptor = wgpu::BufferDescriptor {
        label: Some(label),
        size: heap_capacity(size, limit),
        usage: usage | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    };
    create(gpu, || gpu.device.create_buffer(&descriptor))
}

// ---------------------------------------------------------------- instance rows

/// The rows our own WGSL reads its instances from, with a copy of what the
/// buffer holds.
struct Rows {
    held: Vec<InstanceRow>,
    buffer: Option<wgpu::Buffer>,
    /// Rows of the instances themselves, by slot; behind them the copies.
    slots: u32,
    /// By slot: the call whose draws use the row, and whether one of them reads
    /// the material in it.
    taken: Vec<(u64, bool)>,
    /// Rows behind the slots that this call uses.
    copies: u32,
    /// The copies of single instances by slot, fade and material.
    copied: HashMap<(u32, u32, Option<u32>), u32, Quick>,
    dirty: Vec<Range<u32>>,
    quiet: u32,
}

/// Slots are added in steps, so that the copies seldom move.
const SLOT_STEP: u32 = 1024;

impl Rows {
    fn new() -> Self {
        Self { held: Vec::new(), buffer: None, slots: 0, taken: Vec::new(), copies: 0, copied: HashMap::default(), dirty: Vec::new(), quiet: 0 }
    }

    /// A call begins, with `instances` slots in its world.
    fn begin(&mut self, instances: u32) {
        self.copies = 0;
        self.copied.clear();
        if instances > self.slots {
            self.slots = instances.next_multiple_of(SLOT_STEP);
        }
        self.reserve(self.slots);
        self.taken.resize(self.slots as usize, (0, false));
    }

    fn reserve(&mut self, rows: u32) {
        if self.held.len() < rows as usize {
            self.held.resize(rows as usize, bytemuck::Zeroable::zeroed());
        }
    }

    /// Consecutive rows for `placed`. `material`: what the pass reads there,
    /// `None` if it does not look. `row` makes the row of a slot, without fade
    /// and material.
    fn place(&mut self, call: u64, placed: &[DrawInstance], material: Option<u32>, row: impl Fn(u32) -> InstanceRow) -> Range<u32> {
        let Some(first) = placed.first().map(|placed| placed.slot) else { return 0..0 };
        let count = placed.len() as u32;
        let in_order = (first..).zip(placed).all(|(slot, placed)| placed.slot == slot);
        if in_order && placed.iter().copied().all(|placed| self.fits(call, placed, material)) {
            for &placed in placed {
                self.take(call, placed, material, &row);
            }
            return first..first + count;
        }
        let single = (first, placed[0].fade.to_bits(), material);
        if count == 1
            && let Some(&at) = self.copied.get(&single)
        {
            return at..at + 1;
        }
        let start = self.slots + self.copies;
        self.copies += count;
        self.reserve(start + count);
        for (at, placed) in (start..).zip(placed) {
            self.put(at, InstanceRow { fade: placed.fade, material: material.unwrap_or_default(), ..row(placed.slot) });
        }
        if count == 1 {
            self.copied.insert(single, start);
        }
        start..start + count
    }

    /// Whether the instance's own row can hold what this draw wants in it.
    fn fits(&self, call: u64, placed: DrawInstance, material: Option<u32>) -> bool {
        let (taken, named) = self.taken[placed.slot as usize];
        let row = &self.held[placed.slot as usize];
        taken != call || (row.fade.to_bits() == placed.fade.to_bits() && material.is_none_or(|material| !named || row.material == material))
    }

    fn take(&mut self, call: u64, placed: DrawInstance, material: Option<u32>, row: &impl Fn(u32) -> InstanceRow) {
        let slot = placed.slot as usize;
        let (taken, named) = self.taken[slot];
        let held = self.held[slot];
        if taken != call {
            self.put(placed.slot, InstanceRow { fade: placed.fade, material: material.unwrap_or(held.material), ..row(placed.slot) });
        } else if let Some(material) = material.filter(|_| !named) {
            self.put(placed.slot, InstanceRow { material, ..held });
        }
        self.taken[slot] = (call, (taken == call && named) || material.is_some());
    }

    fn put(&mut self, at: u32, row: InstanceRow) {
        let held = &mut self.held[at as usize];
        if bytemuck::bytes_of(held) != bytemuck::bytes_of(&row) {
            *held = row;
            self.dirty.push(at..at + 1);
        }
    }

    /// Hands what changed to `uploads`: the buffer.
    fn upload(&mut self, gpu: &Gpu, uploads: &mut UploadRing) -> Result<wgpu::Buffer, CreateError> {
        // All rows, those of an earlier call too: `held` says the buffer has them.
        let needed = self.held.len().max(1) as u64 * u64::from(ROW);
        let buffer = match &self.buffer {
            Some(buffer) if buffer.size() >= needed => buffer.clone(),
            _ => {
                let limit = gpu.limits.max_storage_buffer_binding_size.min(gpu.limits.max_buffer_size);
                let buffer = kept_buffer(gpu, "instance rows", needed, wgpu::BufferUsages::STORAGE, limit)?;
                self.dirty.clear();
                self.dirty.push(0..self.held.len() as u32);
                self.buffer.insert(buffer).clone()
            }
        };
        for range in joined(&mut self.dirty, GAP / ROW) {
            uploads.write_kept_as(&buffer, u64::from(range.start) * u64::from(ROW), bytemuck::cast_slice(&self.held[within(&range)]), UploadCategory::InstanceRows);
        }
        Ok(buffer)
    }

    /// One app frame more. A buffer that was far too large for long is given
    /// back.
    fn rest(&mut self) {
        let room = self.buffer.as_ref().map_or(0, wgpu::Buffer::size);
        // Rows behind the slots that no frame needs any more count as empty.
        let used = u64::from(self.slots + self.copies) * u64::from(ROW);
        self.quiet = if room > u64::from(SMALLEST_HEAP) && used < room / 4 { self.quiet + 1 } else { 0 };
        if self.quiet >= SHRINK_AFTER {
            *self = Self::new();
        }
    }
}

// ---------------------------------------------------------------- one call

/// What one call of [`DrawStore::prepare`] works on.
#[derive(Clone, Copy)]
struct Work<'a> {
    world: WorldRef<'a>,
    dynamic: &'a DynamicMeshes,
    frame: &'a ViewFrame,
    stages: &'a [StageDesc],
    plan: &'a FramePlan,
    /// The slots of [`FramePlan::instances`].
    slots: &'a [u32],
    /// A number for each call: what another one looked up is asked for again.
    call: u64,
    /// The app frame.
    now: u64,
}

impl<'a> Work<'a> {
    /// Every planned draw with its stage.
    fn draws(self) -> impl Iterator<Item = (u16, &'a PlannedDraw)> {
        (0u16..).zip(&self.plan.stages).flat_map(|(stage, planned)| planned.draws.iter().map(move |draw| (stage, draw)))
    }

    fn stage(self, stage: u16) -> &'a StageDesc {
        &self.stages[usize::from(stage)]
    }

    /// `None` for a stage without meshes.
    fn draw_stage(self, stage: u16) -> Option<&'a DrawStage> {
        match &self.stage(stage).kind {
            StageKind::Draw(draw) => Some(draw),
            StageKind::FullScreen(_) | StageKind::Copy { .. } | StageKind::Clear | StageKind::Hook(_) => None,
        }
    }

    fn view(self, stage: u16) -> &'a View {
        self.stage(stage).view.as_ref().map_or(&self.frame.view, |own| &own.view)
    }

    fn overrides(self, stage: u16) -> Option<&'a Arc<DrawOverrides>> {
        self.draw_stage(stage)?.overrides.as_ref()
    }

    fn material(self, planned: &PlannedDraw) -> &'a dyn MaterialPasses {
        &*self.world.material(planned.material).passes
    }

    fn placed(self, planned: &PlannedDraw) -> &'a [DrawInstance] {
        self.plan.instances.get(within(&planned.instances)).unwrap_or_default()
    }

    fn context(self, stage: u16, planned: &'a PlannedDraw) -> DrawContext<'a> {
        let instances = self.slots.get(within(&planned.instances)).unwrap_or_default();
        let effect = planned.effect.and_then(|at| at.get(self.draw_stage(stage)?));
        DrawContext {
            stage: self.stage(stage).id,
            view: self.view(stage),
            world: self.world,
            frame: self.frame,
            instance: instances.first().copied().unwrap_or_default(),
            instances,
            mesh: planned.mesh,
            part: u32::from(planned.part),
            pass: &planned.pass.pass,
            overrides: self.overrides(stage).map(|overrides| &**overrides),
            effect: effect.map(|(batch, _)| batch),
            effect_draw: effect.map(|(_, draw)| draw),
            ce_carry: None,
        }
    }

    /// The row of an instance, without fade and material.
    fn row(self, slot: u32) -> InstanceRow {
        let instance = self.world.instance(slot);
        // Vertices made on the CPU are where the instance's own transform puts
        // them, whatever object they were made for.
        let t = match self.world.object_of(slot) {
            Some(object) if self.dynamic.get(instance.mesh).is_none() => &object.transform,
            _ => &instance.transform,
        };
        InstanceRow {
            transform: [t[0], t[3], t[6], t[9], t[1], t[4], t[7], t[10], t[2], t[5], t[8], t[11]],
            fade: 1.0,
            pad: [0; 3],
            material: 0,
            cluster: instance.cluster.map_or(!0, |(bsp, cluster)| u32::from(bsp) << 16 | u32::from(cluster)),
            instance: slot,
            pick: instance.pick.0,
        }
    }
}

/// Texts about draws that cannot be prepared.
#[derive(Default)]
struct Problems(Vec<String>);

impl Problems {
    fn add(&mut self, work: Work<'_>, stage: u16, planned: &PlannedDraw, why: &str) {
        if self.0.len() >= MOST_PROBLEMS {
            return;
        }
        let PlannedDraw { mesh, part, material, .. } = planned;
        let label = planned.pass.pass.vertex.label();
        let text = format!("{}: {label}, material {} on mesh {} part {part}: {why}", work.stage(stage).id.name(), material.0, mesh.0);
        if !self.0.contains(&text) {
            self.0.push(text);
        }
    }
}

// ---------------------------------------------------------------- passes

/// What the texts of a pass's stages say.
struct Shape {
    bindings: PassBindings,
    /// The material's number in the instance row is read.
    names_material: bool,
}

/// What each stage reads, by its id: a text is read once in the process,
/// whichever view draws with it first.
static STAGE_READS: LazyLock<Mutex<HashMap<ShaderId, Arc<StageReads>>>> = LazyLock::new(Mutex::default);

/// Stages kept in [`STAGE_READS`], a few hundred bytes each: more than the
/// shaders of any level.
const MOST_READS: usize = 16 * 1024;

/// Reads the texts of those of `stages` that nobody has read yet.
fn read_texts<'a>(stages: impl Iterator<Item = &'a Arc<ShaderStage>>, pool: &LoadPool) -> HashMap<ShaderId, Arc<StageReads>, Quick> {
    let mut found = HashMap::default();
    let mut unread: Vec<&Arc<ShaderStage>> = Vec::new();
    {
        let known = STAGE_READS.lock().unwrap_or_else(PoisonError::into_inner);
        let mut seen: HashSet<ShaderId, Quick> = HashSet::default();
        for stage in stages.filter(|stage| seen.insert(stage.id())) {
            match known.get(&stage.id()) {
                Some(reads) => {
                    found.insert(stage.id(), Arc::clone(reads));
                }
                None => unread.push(stage),
            }
        }
    }
    if unread.is_empty() {
        return found;
    }
    let mut texts: Vec<(&Arc<ShaderStage>, Option<Arc<StageReads>>)> = unread.into_iter().map(|stage| (stage, None)).collect();
    in_chunks(pool, TEXTS, &mut texts, |(stage, reads)| *reads = Some(Arc::new(StageReads::of(stage))));
    let mut known = STAGE_READS.lock().unwrap_or_else(PoisonError::into_inner);
    if known.len() + texts.len() > MOST_READS {
        known.clear();
    }
    for (stage, reads) in texts {
        if let Some(reads) = reads {
            known.insert(stage.id(), Arc::clone(&reads));
            found.insert(stage.id(), reads);
        }
    }
    found
}

/// Two passes with the same address but of different materials are two: what
/// binds differs.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct PassKey {
    /// Of the [`ResolvedPass`], which [`PassInfo`] keeps alive.
    pass: usize,
    material: u64,
}

/// A pass of one material as one kind of stage draws it.
struct PassInfo {
    resolved: Arc<ResolvedPass>,
    /// No other pass of this store ever has it.
    number: u64,
    /// What the material calls the pass.
    entry: EntryName,
    reads_ce_vertex_bank: bool,
    ce_stage0_sampler: Option<u32>,
    shape: Arc<Shape>,
    /// What the `Draw` block takes in the ring; 0 without one.
    draw_size: u32,
    /// Some materials still emit state when there is no Draw block.
    draw_callback: bool,
    /// Where in the `Draw` block the fade of the instance goes, and the
    /// threshold of ODST's pattern.
    fade: Option<u32>,
    threshold: Option<u32>,
    /// Drawn on this device not at all, and nobody is to be told.
    unsupported: bool,
    problem: Option<String>,
    /// By layout, with the call that asked last.
    pipelines: Vec<((StandardLayoutId, ShaderId), u64, PipelineState)>,
}

/// The planner supplies the bits tested by a fade. The material still owns
/// the flags written by the part (e.g. bit 5 of a queued Halo 4/H2A object).
fn stencil_reference(entry: EntryName, read_mask: u32, planned: Option<u32>, part: Option<u32>) -> Option<u32> {
    match (planned, part) {
        // ODST's first draw stamps its own mark rather than a part reference.
        (Some(fade), Some(flags)) if entry != STIPPLE && read_mask != 0 => Some((flags & !read_mask) | (fade & read_mask)),
        (Some(reference), _) | (None, Some(reference)) => Some(reference),
        (None, None) => None,
    }
}

impl PassInfo {
    fn reads(&self, lifetime: BlockLifetime) -> bool {
        self.shape.bindings.reads(lifetime)
    }

    /// The block's size by the interface.
    fn block(&self, lifetime: BlockLifetime) -> u32 {
        self.resolved.blocks[lifetime as usize].unwrap_or(0)
    }
}

/// The names in a pass. Our own WGSL has no interface; who built it knows them.
fn names_of(material: &dyn MaterialPasses, pass: &Pass) -> Option<Arc<WgpuInterface>> {
    if let Some(interface) = &pass.interface {
        return Some(Arc::clone(interface));
    }
    let material: &dyn std::any::Any = material;
    if let Some(own) = material.downcast_ref::<ShaderPass>() {
        return own.interface().cloned();
    }
    material.downcast_ref::<Dressed>().and_then(|dressed| names_of(&*dressed.inner, pass))
}

// ---------------------------------------------------------------- overrides

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct LaidKey {
    pass: u64,
    /// Of the [`DrawOverrides`], which [`Laid`] keeps alive.
    overrides: usize,
}

/// A stage's [`DrawOverrides`] at the offsets and numbers of one pass. What
/// holds for all instances comes first, then one instance after the other.
struct Laid {
    overrides: Arc<DrawOverrides>,
    values: Vec<(Option<u32>, Patch)>,
    textures: Vec<(Option<u32>, (u32, MaterialTexture))>,
    /// By [`BlockLifetime`]: a value goes into this block.
    touches: [bool; 4],
    /// The material may be told of a texture by its role.
    roles: bool,
    /// Instances with something of their own that the material binds, sorted.
    owners: Vec<u32>,
}

struct Patch {
    lifetime: BlockLifetime,
    at: Range<usize>,
    bytes: Box<[u8]>,
}

/// What a sorted list has for all instances, then what it has for `slot`.
fn entries_for<T>(list: &[(Option<u32>, T)], slot: u32) -> impl Iterator<Item = &T> {
    let (shared, own) = list.split_at(list.partition_point(|(owner, _)| owner.is_none()));
    let from = own.partition_point(|(owner, _)| *owner < Some(slot));
    shared.iter().chain(own[from..].iter().take_while(move |(owner, _)| *owner == Some(slot))).map(|(_, entry)| entry)
}

impl Laid {
    fn of(names: Option<&WgpuInterface>, overrides: &Arc<DrawOverrides>) -> Self {
        let mut laid =
            Self { overrides: Arc::clone(overrides), values: Vec::new(), textures: Vec::new(), touches: [false; 4], roles: false, owners: Vec::new() };
        for (owner, name, value) in &overrides.values {
            let Some(names) = names else { break };
            let Some((lifetime, member)) = names.members().find(|(_, member)| member.name == *name) else { continue };
            let Some(block) = names.block(lifetime) else { continue };
            let mut bytes = vec![0; block.size as usize];
            UniformWriter::new(block, &mut bytes).write(member, value.as_uniform());
            let at = member_range(member);
            let Some(bytes) = bytes.get(at.clone()) else { continue };
            laid.touches[lifetime as usize] = true;
            if lifetime == BlockLifetime::Material {
                laid.owners.extend(owner);
            }
            laid.values.push((*owner, Patch { lifetime, at, bytes: bytes.into() }));
        }
        for (owner, slot, texture) in &overrides.textures {
            let index = match slot {
                TextureSlot::Name(name) => match names.and_then(|names| named_texture(names, name)) {
                    Some(binding) => texture_index(binding),
                    None => continue,
                },
                TextureSlot::Index(index) => *index,
                TextureSlot::Role(_) => {
                    laid.roles = true;
                    laid.owners.extend(owner);
                    continue;
                }
            };
            laid.owners.extend(owner);
            laid.textures.push((*owner, (index, texture.clone())));
        }
        laid.values.sort_by_key(|(owner, _)| *owner);
        laid.textures.sort_by_key(|(owner, _)| *owner);
        laid.owners.sort_unstable();
        laid.owners.dedup();
        laid
    }

    /// It changes nothing about the pass.
    fn is_empty(&self) -> bool {
        self.values.is_empty() && self.textures.is_empty() && !self.roles
    }

    fn touches(&self, lifetime: BlockLifetime) -> bool {
        self.touches[lifetime as usize]
    }

    /// Lays the values of `slot` over a block of `lifetime`.
    fn write(&self, lifetime: BlockLifetime, slot: u32, block: &mut [u8]) {
        for patch in entries_for(&self.values, slot).filter(|patch| patch.lifetime == lifetime) {
            if let Some(member) = block.get_mut(patch.at.clone()) {
                member.copy_from_slice(&patch.bytes);
            }
        }
    }

    fn texture(&self, index: u32, slot: u32) -> Option<&MaterialTexture> {
        entries_for(&self.textures, slot).filter(|(at, _)| *at == index).last().map(|(_, texture)| texture)
    }
}

/// Whether what was laid over a block then is what is laid over it now.
fn same_list(then: Option<&Arc<DrawOverrides>>, now: Option<&Laid>) -> bool {
    match (then, now) {
        (None, None) => true,
        (Some(then), Some(now)) => Arc::ptr_eq(then, &now.overrides),
        (Some(_), None) | (None, Some(_)) => false,
    }
}

// ---------------------------------------------------------------- what a material binds

/// How far one answer of `bind` holds ([`Sharing`]).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Scope {
    Stage,
    Object(u32),
    Draw { slot: u32, mesh: u32, part: u16 },
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct BoundKey {
    pass: u64,
    /// Where the stage matters: it lays something over the draw, or every draw
    /// binds its own.
    stage: Option<u16>,
    scope: Scope,
    effect: Option<EffectAt>,
    ce_cap: Option<u8>,
    ce_bank_draw: Option<usize>,
}

/// What the kept `Material` block was written from, besides the material: the
/// object's values and the instance's row, as far as they matter.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Stamp {
    object: u64,
    row: u64,
    /// On an object page whose light is set: the light and the eye's forward,
    /// which a Halo 4 hologram's rig turns by (`studio_turned_node`).
    studio: Option<[u32; 6]>,
}

/// What a texture place shows.
enum Picture {
    /// Nobody gave one: it reads zeros.
    Nothing,
    Image(MaterialTexture),
    /// One of the frame's own targets.
    Target(TargetRef, SamplerState),
}

impl Picture {
    fn sampler(&self) -> SamplerState {
        match self {
            Self::Nothing => SamplerState::wrap(),
            Self::Image(texture) => texture.sampler,
            Self::Target(_, sampler) => *sampler,
        }
    }
}

/// What a material binds in one [`Scope`].
struct Bound {
    probe_stage: Option<Arc<ShaderStage>>,
    /// The call that asked last.
    call: u64,
    /// This call requested a worker refill. Bind it after the ready draws.
    refill: bool,
    /// The values lie among those that change.
    moves: bool,
    place: Option<Place>,
    /// What the block holds; `None`: nothing yet.
    stamp: Option<Stamp>,
    /// The list that was laid over it.
    overrides: Option<Arc<DrawOverrides>>,
    /// In the order of [`PassBindings::textures`].
    pictures: Vec<Picture>,
    /// One of them is a target of the frame.
    of_targets: bool,
    storage: Vec<Option<StorageData>>,
    /// They are others than a call ago: records written for each frame, which go
    /// into the ring instead of a buffer of their own.
    streams: bool,
    stencil: Option<u32>,
    blend: Option<[f64; 4]>,
    scissor: Option<[u32; 4]>,
    refused: Option<String>,
    /// The layouts, with the textures that cannot be filtered.
    layout: Option<(u128, Arc<PassLayout>)>,
    storage_group: Option<wgpu::BindGroup>,
    /// The group of the last frame with its layout and what it holds: mostly it
    /// is this frame's as well. None with a target of the frame in it.
    texture_group: Option<(u64, Vec<Part>, wgpu::BindGroup)>,
    /// The call, the stage if a target of the frame is bound, and the number of
    /// the answer.
    answer: Option<(u64, Option<u16>, usize)>,
}

impl Bound {
    /// Nobody was asked yet.
    fn new(moves: bool) -> Self {
        Self {
            probe_stage: None,
            call: 0,
            refill: false,
            moves,
            place: None,
            stamp: None,
            overrides: None,
            pictures: Vec::new(),
            of_targets: false,
            storage: Vec::new(),
            streams: false,
            stencil: None,
            blend: None,
            scissor: None,
            refused: None,
            layout: None,
            storage_group: None,
            texture_group: None,
            answer: None,
        }
    }
}

/// A material that is asked what it binds.
struct BindJob<'a> {
    bound: u32,
    pass: u32,
    stage: u16,
    planned: &'a PlannedDraw,
    laid: Option<u32>,
    slot: u32,
    stamp: Stamp,
    /// The kept block still holds.
    keeps: bool,
    said: Said,
    ce_carry: Option<&'a CeCarryState>,
}

#[derive(Default)]
struct Said {
    probe_stage: Option<Arc<ShaderStage>>,
    material: Option<Vec<u8>>,
    pictures: Vec<Picture>,
    storage: Vec<Option<StorageData>>,
    stencil: Option<u32>,
    blend: Option<[f64; 4]>,
    scissor: Option<[u32; 4]>,
    refused: Option<&'static str>,
}

impl BindJob<'_> {
    fn ask(&mut self, work: Work<'_>, pass: &PassInfo, laid: Option<&Laid>) {
        let mut bound = Bindings::default();
        let mut writer = if self.keeps { BindingWriter::keeping_material(&mut bound) } else { BindingWriter::new(&mut bound, None) };
        let context = DrawContext { ce_carry: self.ce_carry, ..work.context(self.stage, self.planned) };
        work.material(self.planned).bind(pass.entry, &context, &mut writer);
        let material = (!self.keeps && pass.reads(BlockLifetime::Material)).then(|| {
            let mut bytes = bound.material.take().unwrap_or_default();
            bytes.resize(bytes.len().max(pass.block(BlockLifetime::Material) as usize), 0);
            if let Some(laid) = laid {
                laid.write(BlockLifetime::Material, self.slot, &mut bytes);
            }
            bytes
        });
        let picture = |of: &TextureUse| {
            let own = || bound.textures.get(of.index as usize)?.as_ref().map(|(texture, _)| texture);
            match laid.and_then(|laid| laid.texture(of.index, self.slot)).or_else(own) {
                None => Picture::Nothing,
                Some(texture) => match texture.frame_target() {
                    Some(target) => Picture::Target(target, texture.sampler),
                    None => Picture::Image(texture.clone()),
                },
            }
        };
        let pictures = pass.shape.bindings.textures.iter().map(picture).collect();
        self.said = Said {
            // A named or indexed stage override replaced the packed image.
            // Its bytes must still go through the ordinary shader.
            probe_stage: bound.probe_stage.and_then(|(index, stage)| {
                laid.and_then(|laid| laid.texture(index, self.slot)).is_none().then_some(stage)
            }),
            material,
            pictures,
            storage: bound.storage,
            stencil: bound.stencil,
            blend: bound.blend,
            scissor: bound.scissor,
            refused: bound.refused,
        };
    }
}

// ---------------------------------------------------------------- object and view rows

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct ObjectKey {
    slot: u32,
    mesh: MeshId,
    family: ConstantFamily,
    rows: ObjectRows,
    /// Of the block: passes may declare more or less of the row.
    size: u32,
    /// The stage, if it lays values over the row.
    stage: Option<u16>,
    /// Only Reach's blended surface draw takes additional inline lights.
    reach_inline: bool,
}

/// What [`write_object_row`] fills: all nodes for a skinned mesh, the one matrix
/// a rigid mesh hangs on.
fn object_row_size(family: ConstantFamily, rows: ObjectRows) -> u32 {
    let table = ConstantTable::of(family);
    match rows {
        ObjectRows::None => 0,
        ObjectRows::Rigid => table.object_size + 48,
        ObjectRows::Skinned => table.object_size_with_nodes,
    }
}

struct ObjectBlock {
    place: Place,
    call: u64,
    /// As [`object_row_stamp`] gives it; `None`: nothing written yet.
    stamp: Option<u64>,
    overrides: Option<Arc<DrawOverrides>>,
}

/// An object's row that is written anew.
struct ObjectJob {
    block: u32,
    place: Place,
    key: ObjectKey,
    laid: Option<u32>,
    stamp: u64,
}

impl ObjectJob {
    fn write(&self, work: Work<'_>, laid: Option<&Laid>, block: &mut [u8]) {
        let ObjectKey { slot, mesh, family, rows, reach_inline, .. } = self.key;
        block.fill(0);
        let nodes = &work.world.mesh(mesh).desc.nodes;
        write_object_row(family, rows, slot, nodes, work.world, work.frame, reach_inline, &mut block[..object_row_size(family, rows) as usize]);
        if let Some(laid) = laid {
            laid.write(BlockLifetime::Object, slot, block);
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct ViewKey {
    view: usize,
    family: ConstantFamily,
    variant: ViewVariant,
    size: u32,
    /// The pass and the stage, if the stage lays values over the row.
    laid: Option<u32>,
}

/// One View row of this frame. `place` counts from the first one's start.
struct ViewJob<'a> {
    view: &'a View,
    key: ViewKey,
    place: Place,
}

impl ViewJob<'_> {
    fn write(&self, work: Work<'_>, laid: Option<&Laid>, block: &mut [u8]) {
        let row = ConstantTable::of(self.key.family).view_size as usize;
        write_view_row(self.key.family, self.key.variant, self.view, work.frame, &mut block[..row]);
        if let Some(laid) = laid {
            // A row is shared by every instance the stage draws.
            for (_, patch) in laid.values.iter().take_while(|(owner, _)| owner.is_none()).filter(|(_, patch)| patch.lifetime == BlockLifetime::View) {
                if let Some(member) = block.get_mut(patch.at.clone()) {
                    member.copy_from_slice(&patch.bytes);
                }
            }
        }
    }
}

// ---------------------------------------------------------------- draws

/// A planned draw with what it binds, by number.
struct Drawn<'a> {
    planned: &'a PlannedDraw,
    ordinal: usize,
    ce_carry: Option<&'a CeCarryState>,
    stage: u16,
    pass: u32,
    laid: Option<u32>,
    slot: u32,
    fade: f32,
    bound: u32,
    object: Option<Place>,
    /// Counted from the frame's first View row.
    view: Option<Place>,
    /// Counted from the frame's first Draw block.
    block: Option<Place>,
    instances: Range<u32>,
    /// What `bind_draw` said besides its block.
    stencil: Option<u32>,
    blend: Option<[f64; 4]>,
    scissor: Option<[u32; 4]>,
    refused: Option<&'static str>,
}

impl Drawn<'_> {
    fn ask(&mut self, work: Work<'_>, pass: &PassInfo, laid: Option<&Laid>, block: &mut [u8]) {
        let mut said = Bindings::default();
        let room = if block.is_empty() { None } else { Some(&mut *block) };
        let context = DrawContext { ce_carry: self.ce_carry, ..work.context(self.stage, self.planned) };
        work.material(self.planned).bind_draw(pass.entry, &context, &mut BindingWriter::new(&mut said, room));
        if !block.is_empty() {
            if let Some(laid) = laid {
                laid.write(BlockLifetime::Draw, self.slot, block);
            }
            if let Some(at) = pass.fade {
                put_float(block, at, self.fade);
            }
            if let Some(at) = pass.threshold {
                put_float(block, at, stipple_threshold(self.fade_byte(work)));
            }
        }
        Bindings { stencil: self.stencil, blend: self.blend, scissor: self.scissor, refused: self.refused, .. } = said;
    }

    /// The instance's fade as the stage counts it, else cut to a byte as the
    /// games store it (Reach 0x140A54EA0).
    fn fade_byte(&self, work: Work<'_>) -> u8 {
        let listed = work.draw_stage(self.stage).and_then(|draw| draw.stipple.as_ref()).and_then(|stipple| {
            let at = stipple.bytes.binary_search_by_key(&self.slot, |(slot, _)| *slot).ok()?;
            Some(stipple.bytes[at].1)
        });
        listed.unwrap_or((self.fade.clamp(0.0, 1.0) * 255.0) as u8)
    }
}

fn put_float(block: &mut [u8], at: u32, value: f32) {
    if let Some(member) = block.get_mut(at as usize..at as usize + 4) {
        member.copy_from_slice(&value.to_le_bytes());
    }
}

/// Everything a call has to write, and for whom.
#[derive(Default)]
struct Gathered<'a> {
    refills: bool,
    draws: Vec<Drawn<'a>>,
    binds: Vec<BindJob<'a>>,
    objects: Vec<ObjectJob>,
    views: Vec<ViewJob<'a>>,
    view_bytes: u32,
    draw_bytes: u32,
    /// `Material` and `Object` blocks that the draws bind.
    blocks: u32,
    /// A pass reads the instance rows.
    rows: bool,
    written: Written,
}

/// The buffers that hold a call's blocks and rows, once they are written, with
/// the offset that places in them count from.
#[derive(Default)]
struct Written {
    rows: Option<wgpu::Buffer>,
    still: Option<(wgpu::Buffer, u32)>,
    moving: Option<(wgpu::Buffer, u32)>,
    objects: Option<(wgpu::Buffer, u32)>,
    /// The frame's own.
    views: Option<(wgpu::Buffer, u32)>,
    draws: Option<(wgpu::Buffer, u32)>,
    blocks_written: u32,
    blocks_kept: u32,
}

// ---------------------------------------------------------------- bind groups

/// Keep the cache handle in place of a cloned raw view for images. The
/// cache can then find this exact backing again while a group still uses it.
#[derive(Clone)]
enum BoundView {
    Image(Arc<CachedTexture>),
    Graph(wgpu::TextureView),
}

impl std::ops::Deref for BoundView {
    type Target = wgpu::TextureView;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Image(image) => &image.texture.view,
            Self::Graph(view) => view,
        }
    }
}

impl PartialEq for BoundView {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl Eq for BoundView {}

impl Hash for BoundView {
    fn hash<H: Hasher>(&self, state: &mut H) {
        (**self).hash(state);
    }
}

/// What stands at one binding.
#[derive(Clone, PartialEq, Eq, Hash)]
enum Part {
    /// The first byte and the size; `None`: all of it.
    Buffer(wgpu::Buffer, u64, Option<NonZeroU64>),
    View(BoundView),
    Sampler(wgpu::Sampler),
}

/// The layout says which part stands at which binding: they are in its order.
#[derive(Clone, PartialEq, Eq, Hash)]
struct GroupKey {
    layout: u64,
    parts: Vec<Part>,
}

/// A group, or why wgpu refuses it: it is not asked for in vain at every draw.
type MadeGroup = Result<wgpu::BindGroup, String>;

/// The bind groups of a view by what they hold.
struct Groups {
    kept: Table<GroupKey, MadeGroup>,
    /// Uniform groups can refer to several heaps at once. Once a heap or
    /// ring is replaced, those bindings cannot be reused by a later frame.
    uniforms: Table<GroupKey, MadeGroup>,
    uniform_sizes: [u64; 5],
    /// Those that hold a target of the frame or a part of the ring.
    brief: Table<GroupKey, MadeGroup>,
    /// The depth of a target without its stencil, or the stencil alone.
    aspects: Table<(wgpu::Texture, wgpu::TextureAspect), wgpu::TextureView>,
}

impl Groups {
    fn new() -> Self {
        Self { kept: Table::new(), uniforms: Table::new(), uniform_sizes: [0; 5], brief: Table::new(), aspects: Table::new() }
    }

    fn follow_uniforms(&mut self, written: &Written) {
        let active = [&written.views, &written.draws, &written.still, &written.moving, &written.objects];
        let sizes = active.map(|slot| slot.as_ref().map_or(0, |(buffer, _)| buffer.size()));
        if self.uniform_sizes == sizes {
            return;
        }
        self.uniform_sizes = sizes;
        // This table is separate from textures and storage, so growth
        // touches only the comparatively few uniform layouts. Prepared
        // frames and submitted commands keep their own group handles.
        for row in &mut self.uniforms.rows {
            if row.key.parts.iter().any(|part| matches!(part, Part::Buffer(buffer, ..)
                if !active.iter().any(|slot| slot.as_ref().is_some_and(|(current, _)| current == buffer))))
            {
                row.used = 0;
            }
        }
        self.uniforms.sweep(1, drop);
    }

    /// `bindings` are those of `parts`. `brief`: they are of this frame, or of
    /// one of the next few.
    fn get(&mut self, gpu: &Gpu, layout: &GroupLayout, bindings: &[u32], parts: Vec<Part>, brief: bool, now: u64) -> Result<wgpu::BindGroup, CreateError> {
        let table = if brief { &mut self.brief } else { &mut self.kept };
        Self::get_in(table, gpu, layout, bindings, parts, now)
    }

    fn get_in(
        table: &mut Table<GroupKey, MadeGroup>, gpu: &Gpu, layout: &GroupLayout, bindings: &[u32], parts: Vec<Part>, now: u64,
    ) -> Result<wgpu::BindGroup, CreateError> {
        let key = GroupKey { layout: layout.id, parts };
        let at = match table.find(&key, now) {
            Some(at) => at,
            None => {
                let made = match make_group(gpu, layout, bindings, &key.parts) {
                    Ok(group) => Ok(group),
                    Err(CreateError::Invalid(why)) => Err(why),
                    Err(CreateError::OutOfMemory) => return Err(CreateError::OutOfMemory),
                };
                table.add(key, made, now)
            }
        };
        table.get(at).clone().map_err(CreateError::Invalid)
    }

    fn aspect_of(&mut self, target: &GpuTexture, aspect: wgpu::TextureAspect, now: u64) -> wgpu::TextureView {
        let key = (target.texture.clone(), aspect);
        let at = self.aspects.find(&key, now).unwrap_or_else(|| {
            let view = target.texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some("frame depth or stencil"),
                aspect,
                ..Default::default()
            });
            self.aspects.add(key, view, now)
        });
        self.aspects.get(at).clone()
    }
}

fn make_group(gpu: &Gpu, layout: &GroupLayout, bindings: &[u32], parts: &[Part]) -> Result<wgpu::BindGroup, CreateError> {
    let entries: Vec<wgpu::BindGroupEntry<'_>> = bindings
        .iter()
        .zip(parts)
        .map(|(binding, part)| wgpu::BindGroupEntry {
            binding: *binding,
            resource: match part {
                Part::Buffer(buffer, offset, size) => wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer, offset: *offset, size: *size }),
                Part::View(view) => wgpu::BindingResource::TextureView(view),
                Part::Sampler(sampler) => wgpu::BindingResource::Sampler(sampler),
            },
        })
        .collect();
    create(gpu, || {
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("draw"), layout: &layout.layout, entries: &entries })
    })
}

// ---------------------------------------------------------------- the store

/// Vertices made on the CPU, in the view's ring.
struct DynamicSlice {
    revision: u64,
    /// The ring's app frame they were written in.
    turn: u64,
    vertices: RingSlice,
    /// With their number.
    indices: Option<(RingSlice, u32)>,
}

struct CachedIndices {
    source: Weak<ViewIndices>,
    turn: u64,
    slice: RingSlice,
}

#[derive(Default)]
struct IndexBindings {
    streamed: Option<RingSlice>,
    reused: Option<(Range<u32>, RingSlice)>,
}

impl IndexBindings {
    fn upload(
        gpu: &Gpu, uploads: &mut UploadRing, indices: &FrameIndices, cache: &mut Option<CachedIndices>,
    ) -> Result<Self, CreateError> {
        let candidate = indices.largest_view();
        if let Some((at, range, source)) = &candidate
            && let Some(kept) = cache.as_ref()
            && std::ptr::eq(kept.source.as_ptr(), Arc::as_ptr(source))
            && uploads.has_index_slice(kept.turn, &kept.slice)
        {
            let count = indices.len() - range.len();
            let parts = indices.parts().enumerate().filter_map(|(i, part)| (i != *at).then_some(part));
            let streamed = if count == 0 { None } else { Some(uploads.frame_indices(gpu, count, parts)?) };
            return Ok(Self { streamed, reused: Some((range.clone(), kept.slice.clone())) });
        }
        *cache = None;
        if indices.len() == 0 {
            return Ok(Self::default());
        }
        let all = uploads.frame_indices(gpu, indices.len(), indices.parts())?;
        if let Some((_, range, source)) = candidate {
            let offset = |i: u32| all.range.start + u64::from(i) * 4;
            *cache = Some(CachedIndices {
                source: Arc::downgrade(source), turn: uploads.turn(),
                slice: RingSlice { buffer: all.buffer.clone(), range: offset(range.start)..offset(range.end) },
            });
        }
        Ok(Self { streamed: Some(all), reused: None })
    }

    fn get(&self, range: &Range<u32>) -> Option<(&RingSlice, Range<u32>)> {
        if let Some((old, slice)) = &self.reused {
            if old.start <= range.start && range.end <= old.end {
                return Some((slice, range.start - old.start..range.end - old.start));
            }
            if range.start >= old.end {
                let shift = old.end - old.start;
                return Some((self.streamed.as_ref()?, range.start - shift..range.end - shift));
            }
            if range.end > old.start {
                return None;
            }
        }
        Some((self.streamed.as_ref()?, range.clone()))
    }
}

/// What a view keeps for its draws: rows, blocks and bind groups with their
/// keys. One per [`FrameStore`](crate::render::render::FrameStore).
pub(crate) struct DrawStore {
    world: Option<WorldId>,
    /// Those of the last call. An edit makes others.
    assets: Weak<LevelAssets>,
    app_frame: u64,
    next_sweep: u64,
    /// Counts the calls of [`Self::prepare`].
    calls: u64,
    /// Counts the passes met.
    numbers: u64,
    passes: Table<PassKey, PassInfo>,
    shapes: HashMap<(ShaderId, Option<ShaderId>), Arc<Shape>, Quick>,
    laid: Table<LaidKey, Laid>,
    bounds: Table<BoundKey, Bound>,
    objects: Table<ObjectKey, ObjectBlock>,
    /// The `Material` blocks that stay as they are.
    still: Blocks,
    /// Those that change from frame to frame, together, so that they go up as
    /// one.
    moving: Blocks,
    /// The `Object` blocks.
    placed: Blocks,
    rows: Rows,
    dynamic: HashMap<MeshId, DynamicSlice, Quick>,
    index_cache: Option<CachedIndices>,
    layouts: PassLayouts,
    groups: Groups,
}

impl DrawStore {
    /// GPU capacity, addressable span and live bytes for each block heap,
    /// followed by the instance rows. Excludes retired buffers in groups.
    #[cfg(feature = "test-support")]
    pub(crate) fn heap_pressure(&self) -> [[u64; 3]; 4] {
        let block = |heap: &Blocks| [
            heap.buffer.as_ref().map_or(0, wgpu::Buffer::size), heap.bytes.len() as u64, u64::from(heap.live),
        ];
        let rows = [
            self.rows.buffer.as_ref().map_or(0, wgpu::Buffer::size),
            self.rows.held.len() as u64 * u64::from(ROW),
            u64::from(self.rows.slots + self.rows.copies) * u64::from(ROW),
        ];
        [block(&self.still), block(&self.moving), block(&self.placed), rows]
    }

    /// Additional draw backings beyond the current ring and heap handles,
    /// by vertex, index, uniform and storage usage (including static storage).
    #[cfg(feature = "test-support")]
    pub(crate) fn other_pressure(&self, uploads: &UploadRing) -> [u64; 4] {
        #[allow(clippy::mutable_key_type, reason = "wgpu buffers compare by stable handle")]
        let mut seen: HashSet<_> = uploads.buffers().collect();
        seen.extend([&self.still.buffer, &self.moving.buffer, &self.placed.buffer, &self.rows.buffer].into_iter().flatten());
        let mut totals = [0; 4];
        for buffer in self.buffers().filter(|b| seen.insert(*b)) {
            let flags = buffer.usage();
            let at = if flags.contains(wgpu::BufferUsages::VERTEX) { 0 }
                else if flags.contains(wgpu::BufferUsages::INDEX) { 1 }
                else if flags.contains(wgpu::BufferUsages::UNIFORM) { 2 }
                else { 3 };
            totals[at] += buffer.size();
        }
        totals
    }

    /// Persistent material groups only. Brief groups can also contain graph
    /// targets, which are accounted separately by the view and target pool.
    #[cfg(feature = "test-support")]
    pub(crate) fn bound_images(&self) -> impl Iterator<Item = &wgpu::Texture> {
        let groups = self.groups.kept.rows.iter().flat_map(|row| &row.key.parts);
        let bounds = self.bounds.rows.iter().filter_map(|row| row.value.texture_group.as_ref()).flat_map(|(_, parts, _)| parts);
        groups.chain(bounds).filter_map(|part| match part {
            Part::View(view) => Some(view.texture()),
            _ => None,
        })
    }

    pub(crate) fn buffers(&self) -> impl Iterator<Item = &wgpu::Buffer> {
        let heaps = [&self.still.buffer, &self.moving.buffer, &self.placed.buffer, &self.rows.buffer].into_iter().filter_map(Option::as_ref);
        let dynamic = self.dynamic.values().flat_map(|slice| {
            std::iter::once(&slice.vertices.buffer).chain(slice.indices.iter().map(|(indices, _)| &indices.buffer))
        });
        let groups = self.groups.kept.rows.iter().chain(&self.groups.uniforms.rows).chain(&self.groups.brief.rows).flat_map(|row| &row.key.parts)
            .filter_map(|part| if let Part::Buffer(buffer, ..) = part { Some(buffer) } else { None });
        heaps.chain(dynamic).chain(groups).chain(self.index_cache.iter().map(|kept| &kept.slice.buffer))
    }

    pub(crate) fn forget_indices(&mut self) {
        self.index_cache = None;
    }

    pub fn new() -> Self {
        Self {
            world: None,
            assets: Weak::new(),
            app_frame: 0,
            next_sweep: 0,
            calls: 0,
            numbers: 0,
            passes: Table::new(),
            shapes: HashMap::default(),
            laid: Table::new(),
            bounds: Table::new(),
            objects: Table::new(),
            still: Blocks::new("material blocks"),
            moving: Blocks::new("moving material blocks"),
            placed: Blocks::new("object blocks"),
            rows: Rows::new(),
            dynamic: HashMap::default(),
            index_cache: None,
            layouts: PassLayouts::default(),
            groups: Groups::new(),
        }
    }

    /// Everything the mesh draws of `plan` bind, and their uploads. Never
    /// waits: a draw whose pipeline, texture or mesh is not there yet is left
    /// out and counted.
    pub fn prepare(&mut self, cx: &PrepareCx<'_>, plan: &FramePlan, uploads: &mut UploadRing, caches: &mut ResourceCaches) -> Result<PreparedDraws, CreateError> {
        let slots: Vec<u32> = plan.instances.iter().map(|placed| placed.slot).collect();
        self.prepare_attempt(cx, plan, &slots, None, uploads, caches)
    }

    /// Only the live frame asks what its CE draws write. Prepare optimistically,
    /// then check the final submission list for writes from refused or clipped
    /// draws. Rebind only when such a write changed a surviving draw's snapshot.
    pub fn prepare_ce(
        &mut self, cx: &PrepareCx<'_>, plan: &FramePlan, uploads: &mut UploadRing, caches: &mut ResourceCaches, seed: CeCarryState,
    ) -> Result<(PreparedDraws, CeCarryState), CreateError> {
        let slots: Vec<u32> = plan.instances.iter().map(|placed| placed.slot).collect();
        let work = self.work(cx, plan, &slots);
        let writes: Vec<_> = work.draws().map(|(stage, draw)| {
            ce_writes(work.material(draw), draw.pass.entry, || work.context(stage, draw))
        }).collect();
        let has_writers = writes.iter().any(Option::is_some);
        let (mut snapshots, mut after) = carry_snapshots(seed, &writes, std::iter::repeat(true));
        let mut problems = Vec::new();
        loop {
            let mut prepared = self.prepare_attempt(cx, plan, &slots, Some(&snapshots), uploads, caches)?;
            if !has_writers || prepared.pending != Pending::default() {
                problems.append(&mut prepared.problems);
                prepared.problems = problems;
                return Ok((prepared, seed));
            }
            let submitted = super::render_record::submitted_meshes(cx, &prepared, writes.len());
            problems.append(&mut prepared.problems);
            if snapshots.iter().zip(&submitted).all(|(before, &sent)| before.is_some() == sent) {
                prepared.problems = problems;
                return Ok((prepared, after));
            }
            let (actual, end) = carry_snapshots(seed, &writes, submitted.into_iter());
            let stale = snapshots.iter().zip(&actual).any(|(tentative, actual)| {
                actual.is_some_and(|actual| tentative.is_none_or(|tentative| !actual.same_bits(tentative)))
            });
            if !stale {
                prepared.problems = problems;
                return Ok((prepared, end));
            }
            // The next attempt draws only this subset; a rejected write
            // cannot return partway through preparing the same frame.
            snapshots = actual;
            after = end;
        }
    }

    fn work<'a>(&self, cx: &PrepareCx<'a>, plan: &'a FramePlan, slots: &'a [u32]) -> Work<'a> {
        let packet = cx.packet;
        Work {
            world: WorldRef { assets: &packet.assets, instances: &packet.instances, objects: &packet.objects },
            dynamic: &packet.dynamic,
            frame: cx.frame,
            stages: &cx.recipe.stages,
            plan,
            slots,
            call: self.calls,
            now: self.app_frame,
        }
    }

    fn prepare_attempt(
        &mut self, cx: &PrepareCx<'_>, plan: &FramePlan, slots: &[u32], carry: Option<&[Option<CeCarryState>]>,
        uploads: &mut UploadRing, caches: &mut ResourceCaches,
    ) -> Result<PreparedDraws, CreateError> {
        self.follow(cx.frame.world, &cx.packet.assets);
        self.calls += 1;
        let work = self.work(cx, plan, slots);
        let mut problems = Problems::default();
        let numbers = self.pass_numbers(work, cx);
        let warm = cx.warm;
        let mut gathered = self.gather(work, cx.gpu, &numbers, carry, &mut problems, warm);
        if warm {
            // Only the resolved images and their filterability affect
            // warm-up. The live frame owns a separate DrawStore, so no
            // object, draw or uniform bytes written here would survive.
            in_chunks(cx.pool, BINDS, &mut gathered.binds, |job| {
                job.ask(work, self.passes.get(job.pass), job.laid.map(|at| self.laid.get(at)));
            });
            for job in std::mem::take(&mut gathered.binds) {
                let bound = self.bounds.get_mut(job.bound);
                bound.probe_stage = job.said.probe_stage;
                bound.of_targets = job.said.pictures.iter().any(|picture| matches!(picture, Picture::Target(..)));
                bound.pictures = job.said.pictures;
            }
        } else {
            self.write(work, cx, &mut gathered, uploads, &mut caches.textures)?;
        }
        self.bind(work, cx, gathered, uploads, caches, problems)
    }

    /// Bind groups nobody used for 120 app frames go.
    pub fn trim(&mut self, app_frame: u64, uploads: &UploadRing) {
        self.app_frame = app_frame;
        if self.index_cache.as_ref().is_some_and(|cached| !uploads.has_index_slice(cached.turn, &cached.slice)) {
            self.index_cache = None;
        }
        let since = app_frame.saturating_sub(KEPT_BRIEF_FRAMES);
        self.groups.brief.sweep(since, drop);
        self.groups.aspects.sweep(since, drop);
        // Every block is made again from what it shows, so a buffer that is
        // mostly holes is not mended but begun anew.
        if self.still.rest() | self.moving.rest() {
            self.bounds.clear();
            self.still.clear();
            self.moving.clear();
        }
        if self.placed.rest() {
            self.objects.clear();
            self.placed.clear();
        }
        self.rows.rest();
        if app_frame < self.next_sweep {
            return;
        }
        self.next_sweep = app_frame + SWEEP_EVERY;
        self.dynamic.retain(|_, entry| uploads.holds(entry.turn));
        // Many of these are made for one frame alone.
        self.laid.sweep(since, drop);
        let since = app_frame.saturating_sub(KEPT_FRAMES);
        self.passes.sweep(since, drop);
        let (still, moving) = (&mut self.still, &mut self.moving);
        self.bounds.sweep(since, |bound| {
            if let Some(place) = bound.place {
                if bound.moves { moving.give_back(place) } else { still.give_back(place) }
            }
        });
        self.objects.sweep(since, |block| self.placed.give_back(block.place));
        self.groups.kept.sweep(since, drop);
        self.groups.uniforms.sweep(since, drop);
    }

    /// Another world starts anew. After an edit a mesh may hang on other nodes,
    /// which no stamp of an object's row says.
    fn follow(&mut self, world: WorldId, assets: &Arc<LevelAssets>) {
        if self.world != Some(world) {
            *self = Self { world: Some(world), app_frame: self.app_frame, calls: self.calls, ..Self::new() };
        }
        if self.assets.as_ptr() != Arc::as_ptr(assets) {
            self.assets = Arc::downgrade(assets);
            for block in self.objects.values_mut() {
                block.stamp = None;
            }
        }
    }

    /// The number of each draw's pass, in the order of [`Work::draws`].
    fn pass_numbers(&mut self, work: Work<'_>, cx: &PrepareCx<'_>) -> Vec<u32> {
        let key_of = |planned: &PlannedDraw| PassKey { pass: Arc::as_ptr(&planned.pass) as usize, material: work.material(planned).revision() };
        let mut fresh: Vec<(PassKey, u16, &PlannedDraw)> = Vec::new();
        let mut seen: HashSet<PassKey, Quick> = HashSet::default();
        let mut memo = Memo(None);
        let mut numbers = Vec::with_capacity(work.plan.stages.iter().map(|stage| stage.draws.len()).sum());
        let mut missing = Vec::new();
        for (stage, planned) in work.draws() {
            let key = key_of(planned);
            if let Some(at) = memo.get(&key) {
                numbers.push(at);
            } else if let Some(at) = self.passes.find(&key, work.now) {
                numbers.push(memo.set(key, at));
            } else {
                if seen.insert(key) {
                    fresh.push((key, stage, planned));
                }
                missing.push((numbers.len(), key));
                numbers.push(0);
            }
        }
        if !fresh.is_empty() {
            self.meet(work, cx, fresh);
            for (index, key) in missing {
                numbers[index] = self.passes.places[&key];
            }
        }
        numbers
    }

    /// Reads up on passes drawn for the first time.
    fn meet(&mut self, work: Work<'_>, cx: &PrepareCx<'_>, fresh: Vec<(PassKey, u16, &PlannedDraw)>) {
        let shape_of = |pass: &Pass| (pass.vertex.id(), pass.fragment.as_ref().map(|stage| stage.id()));
        let unknown: Vec<&Pass> = fresh.iter().map(|(_, _, planned)| &*planned.pass.pass).filter(|pass| !self.shapes.contains_key(&shape_of(pass))).collect();
        let reads = read_texts(unknown.iter().flat_map(|pass| [Some(&pass.vertex), pass.fragment.as_ref()]).flatten(), cx.pool);
        for pass in unknown {
            let Some(vertex) = reads.get(&pass.vertex.id()) else { continue };
            let fragment = pass.fragment.as_ref().and_then(|stage| reads.get(&stage.id()));
            self.shapes.entry(shape_of(pass)).or_insert_with(|| {
                let names_material = |stage: &Arc<ShaderStage>| stage.source().text().contains(".material");
                Arc::new(Shape {
                    bindings: PassBindings::new(vertex, fragment.map(|reads| &**reads), pass.interface.as_deref()),
                    names_material: names_material(&pass.vertex) || pass.fragment.as_ref().is_some_and(names_material),
                })
            });
        }
        for (key, stage, planned) in fresh {
            let shape = Arc::clone(&self.shapes[&shape_of(&planned.pass.pass)]);
            self.numbers += 1;
            let info = pass_info(work, cx.gpu, stage, planned, shape, self.numbers);
            self.passes.add(key, info, work.now);
        }
    }
}

fn ce_writes<'a>(
    material: &dyn MaterialPasses, entry: EntryName, context: impl FnOnce() -> DrawContext<'a>,
) -> Option<CeCarryWrites> {
    material.may_write_ce_carry(entry).then(|| material.ce_carry_writes(entry, &context()))
}

/// Each present draw sees the state after its own writes; an absent draw
/// contributes no writes, even if it was previously prepared.
fn carry_snapshots(
    mut state: CeCarryState, writes: &[Option<CeCarryWrites>], submitted: impl Iterator<Item = bool>,
) -> (Vec<Option<CeCarryState>>, CeCarryState) {
    let snapshots = writes.iter().zip(submitted).map(|(&writes, submitted)| {
        submitted.then(|| {
            if let Some(writes) = writes {
                state.apply(writes);
            }
            state
        })
    }).collect();
    (snapshots, state)
}

/// `pass` as the stage and the material of its first draw have it.
fn pass_info(work: Work<'_>, gpu: &Gpu, stage: u16, planned: &PlannedDraw, shape: Arc<Shape>, number: u64) -> PassInfo {
    let resolved = &planned.pass;
    let pass = &*resolved.pass;
    let material = work.material(planned);
    let entry = resolved.entry;
    let block = pass.interface.as_deref().and_then(|names| names.block(BlockLifetime::Draw));
    let mut problem = None;
    let mut draw_size = 0;
    if shape.bindings.reads(BlockLifetime::Draw) {
        let size = block.map(|block| block.size).or_else(|| {
            // Our own WGSL has no interface: the block's size comes with it.
            let mut said = Bindings::default();
            material.bind_draw(entry, &work.context(stage, planned), &mut BindingWriter::new(&mut said, None));
            said.draw_size
        });
        match size.map(|size| (size, class_of(size, uniform_limit(gpu)))) {
            Some((_, Some(class))) => draw_size = class,
            Some((size, None)) => problem = Some(too_large(size, gpu)),
            None => problem = Some("nobody writes the Draw block it reads".to_owned()),
        }
    }
    if shape.bindings.reads(BlockLifetime::Object) && pass.rows.object == ObjectRows::None {
        problem = Some("it reads an Object block and says it has none".to_owned());
    }
    if shape.bindings.textures.iter().any(|texture| texture.index >= u128::BITS) {
        problem = Some(format!("it reads more than {} textures", u128::BITS));
    }
    let table = ConstantTable::of(pass.rows.family);
    let member = |constant| {
        let names = table.row(constant)?.names;
        let member = block?.members.iter().find(|member| names.contains(&member.name.as_str()))?;
        Some(member.offset)
    };
    PassInfo {
        resolved: Arc::clone(resolved),
        number,
        entry,
        reads_ce_vertex_bank: material.reads_ce_vertex_bank(entry),
        ce_stage0_sampler: material.ce_stage0_sampler(entry),
        draw_size,
        draw_callback: draw_size != 0 || !material.draw_callback_is_noop(entry, &resolved.pass),
        // A decal takes the fade of its distance as it is, not cut to a byte,
        // even one that multiplies (Reach MCC 0x18015F6D4, 0x18022CF30). Its
        // shader knows which channels fade, and into what.
        fade: if matches!(entry, DECAL_ALBEDO_ENTRY | DECAL_BUMP_ENTRY | DECAL_LIT_ENTRY) { member(EngineConstant::Fade) } else { None },
        threshold: member(EngineConstant::StippleThreshold),
        unsupported: resolved.key.state.polygon == PolygonKey::LINE && !gpu.has(wgpu::Features::POLYGON_MODE_LINE),
        problem,
        shape,
        pipelines: Vec::new(),
    }
}

fn uniform_limit(gpu: &Gpu) -> u32 {
    // Far more than any block, and a sum of a few still fits.
    gpu.limits.max_uniform_buffer_binding_size.min(1 << 24) as u32
}

fn too_large(size: u32, gpu: &Gpu) -> String {
    format!("a uniform block of {size} bytes, the device allows {}", uniform_limit(gpu))
}

impl DrawStore {
    /// Which rows, blocks and answers each draw needs, and which of them have to
    /// be made.
    fn gather<'a>(
        &mut self, work: Work<'a>, gpu: &Gpu, numbers: &[u32], carry: Option<&'a [Option<CeCarryState>]>, problems: &mut Problems, warm: bool,
    ) -> Gathered<'a> {
        let limit = uniform_limit(gpu);
        let mut out = Gathered { draws: Vec::with_capacity(numbers.len()), ..Gathered::default() };
        if !warm {
            self.rows.begin(work.world.instances.len() as u32);
        }
        let mut views: HashMap<ViewKey, Place, Quick> = HashMap::default();
        let mut variants: Vec<(ConstantFamily, u16)> = Vec::new();
        let (mut last_laid, mut last_bound, mut last_object) = (Memo(None), Memo(None), Memo(None));

        for (ordinal, ((stage, planned), &number)) in work.draws().zip(numbers).enumerate() {
            let ce_carry = match carry {
                Some(snapshots) => {
                    let Some(state) = snapshots[ordinal].as_ref() else { continue };
                    Some(state)
                }
                None => None,
            };
            let pass = self.passes.get(number);
            if pass.unsupported {
                continue;
            }
            if let Some(problem) = &pass.problem {
                problems.add(work, stage, planned, problem);
                continue;
            }
            let placed = work.placed(planned);
            let Some(&DrawInstance { slot, fade }) = placed.first() else { continue };
            let desc = &work.world.mesh(planned.mesh).desc;

            // What the stage lays over the pass.
            let laid = work.overrides(stage).map(|overrides| {
                let key = LaidKey { pass: pass.number, overrides: Arc::as_ptr(overrides) as usize };
                if let Some(at) = last_laid.get(&key) {
                    return at;
                }
                let at = self.laid.find(&key, work.now).unwrap_or_else(|| {
                    let names = names_of(work.material(planned), &pass.resolved.pass);
                    self.laid.add(key, Laid::of(names.as_deref(), overrides), work.now)
                });
                last_laid.set(key, at)
            });
            let laid = laid.filter(|&at| !self.laid.get(at).is_empty());
            let over = laid.map(|at| self.laid.get(at));
            let touched = |lifetime| over.filter(|laid| laid.touches(lifetime));

            // The instances, or the elements of the mesh's own stream of them.
            let stream = planned.stream.clone().or_else(|| desc.stream_instances().map(|count| 0..count));
            let instances = match stream {
                Some(range) if range.is_empty() => continue,
                Some(range) => range,
                None if warm || pass.shape.bindings.rows.is_empty() => 0..placed.len() as u32,
                None => {
                    let material = pass.shape.names_material.then_some(planned.material.0);
                    self.rows.place(work.call, placed, material, |slot| work.row(slot))
                }
            };
            out.rows |= !pass.shape.bindings.rows.is_empty();

            // What the material binds.
            let facts = &pass.resolved.facts;
            let own = over.is_some_and(|laid| laid.owners.binary_search(&slot).is_ok());
            let scope = match facts.sharing {
                Sharing::Draw => Scope::Draw { slot, mesh: planned.mesh.0, part: planned.part },
                Sharing::Object => Scope::Object(slot),
                Sharing::Stage if own => Scope::Object(slot),
                Sharing::Stage => Scope::Stage,
            };
            let ce_bank_draw = (ce_carry.is_some() && pass.reads_ce_vertex_bank).then_some(ordinal);
            let key = BoundKey {
                pass: pass.number, stage: (laid.is_some() || facts.sharing == Sharing::Draw || planned.effect.is_some()).then_some(stage),
                scope, effect: planned.effect,
                ce_cap: pass.ce_stage0_sampler.and_then(|_| ce_carry.and_then(|state| state.stage0_max_lod)),
                ce_bank_draw,
            };
            let bound = last_bound.get(&key).unwrap_or_else(|| {
                let at = self.bounds.find(&key, work.now).unwrap_or_else(|| {
                    let moves = facts.animates || laid.is_some() || scope != Scope::Stage || planned.effect.is_some() || ce_bank_draw.is_some();
                    self.bounds.add(key, Bound::new(moves), work.now)
                });
                last_bound.set(key, at)
            });
            let kept = self.bounds.get_mut(bound);
            if kept.call != work.call {
                kept.call = work.call;
                let stamp = match scope {
                    Scope::Stage => Stamp { object: 0, row: 0, studio: None },
                    Scope::Object(_) | Scope::Draw { .. } => {
                        let object = work.world.instance(slot).object.filter(|object| object.at() < work.world.objects.len());
                        let studio = work.frame.studio_light.map(|[x, y, z]| {
                            let [a, b, c] = work.frame.view.forward;
                            [x, y, z, a, b, c].map(f32::to_bits)
                        });
                        Stamp { object: object.map_or(0, |object| work.world.objects.revision(object)), row: work.world.instances.row_revision(slot), studio }
                    }
                };
                let keeps = ce_bank_draw.is_none() && planned.effect.is_none() && !facts.animates && facts.sharing != Sharing::Draw
                    && kept.stamp == Some(stamp) && same_list(kept.overrides.as_ref(), over);
                out.blocks += u32::from(pass.reads(BlockLifetime::Material));
                out.binds.push(BindJob { bound, pass: number, stage, planned, laid, slot, stamp, keeps: warm || keeps, said: Said::default(), ce_carry });
            }

            // The row of the object.
            let mut object = None;
            if !warm && pass.reads(BlockLifetime::Object) {
                let over = touched(BlockLifetime::Object);
                let rows = pass.resolved.pass.rows;
                let size = object_row_size(rows.family, rows.object).max(pass.block(BlockLifetime::Object));
                let Some(size) = retained_class(size, limit) else {
                    problems.add(work, stage, planned, &too_large(size, gpu));
                    continue;
                };
                let reach_inline = rows.family == ConstantFamily::Reach && [TRANSPARENT_ENTRY, TRANSPARENT_WITHOUT_TRANSFER].contains(&pass.entry)
                    && desc.parts.get(usize::from(planned.part)).is_some_and(|part| part.kind == PartKind::Transparent);
                let key = ObjectKey { slot, mesh: planned.mesh, family: rows.family, rows: rows.object, size, stage: over.map(|_| stage), reach_inline };
                let at = last_object.get(&key).unwrap_or_else(|| {
                    let at = self.objects.find(&key, work.now).unwrap_or_else(|| {
                        let place = self.placed.take(size);
                        self.objects.add(key, ObjectBlock { place, call: 0, stamp: None, overrides: None }, work.now)
                    });
                    last_object.set(key, at)
                });
                let block = self.objects.get_mut(at);
                if block.call != work.call {
                    block.call = work.call;
                    out.blocks += 1;
                    let stamp = object_row_stamp(rows.family, slot, work.world, work.frame, reach_inline);
                    if block.stamp != Some(stamp) || !same_list(block.overrides.as_ref(), over) {
                        out.objects.push(ObjectJob { block: at, place: block.place, key, laid: over.and(laid), stamp });
                    }
                }
                object = Some(block.place);
            }

            // The row of the view.
            let mut view = None;
            if !warm && pass.reads(BlockLifetime::View) {
                let family = pass.resolved.pass.rows.family;
                let known = variants.iter().find(|(of, _)| *of == family).map(|(_, count)| *count);
                let count = known.unwrap_or_else(|| {
                    let count = view_variants(family, work.frame);
                    variants.push((family, count));
                    count
                });
                // A custom setting that is not there is the view's own.
                let variant = if facts.variant.0 < count { facts.variant } else { ViewVariant::default() };
                let size = ConstantTable::of(family).view_size.max(pass.block(BlockLifetime::View));
                let Some(class) = class_of(size, limit) else {
                    problems.add(work, stage, planned, &too_large(size, gpu));
                    continue;
                };
                let of = work.view(stage);
                let key = ViewKey { view: std::ptr::from_ref(of) as usize, family, variant, size: class, laid: touched(BlockLifetime::View).and(laid) };
                view = Some(*views.entry(key).or_insert_with(|| {
                    let place = Place { at: out.view_bytes, size: class };
                    out.view_bytes += class;
                    out.views.push(ViewJob { view: of, key, place });
                    place
                }));
            }

            let block = (!warm && pass.draw_size > 0).then(|| {
                let place = Place { at: out.draw_bytes, size: pass.draw_size };
                out.draw_bytes += pass.draw_size;
                place
            });
            out.draws.push(Drawn {
                planned,
                ordinal,
                ce_carry,
                stage,
                pass: number,
                laid,
                slot,
                fade,
                bound,
                object,
                view,
                block,
                instances,
                stencil: None,
                blend: None,
                scissor: None,
                refused: None,
            });
        }
        out
    }
}

impl DrawStore {
    /// Asks the materials and writes the rows and blocks of `gathered`, on the
    /// workers.
    fn write(&mut self, work: Work<'_>, cx: &PrepareCx<'_>, gathered: &mut Gathered<'_>, uploads: &mut UploadRing, textures: &mut TextureCache) -> Result<(), CreateError> {
        let gpu = cx.gpu;
        let mut views = uploads.reserve_as(gpu, RingUse::Uniform, UploadCategory::ViewUniforms, u64::from(gathered.view_bytes))?;
        let mut draws = uploads.reserve_as(gpu, RingUse::Uniform, UploadCategory::DrawUniforms, u64::from(gathered.draw_bytes))?;
        let (passes, lists) = (&self.passes, &self.laid);
        let laid = |at: Option<u32>| at.map(|at| lists.get(at));

        in_chunks(cx.pool, BINDS, &mut gathered.binds, |job| {
            let (pass, over) = (passes.get(job.pass), laid(job.laid));
            job.ask(work, pass, over);
        });

        // Use the actual resolved pictures. Issuing requests here overlaps
        // worker reads and uploads with the object, view and draw block writes.
        if textures.overlap_refills() {
            for job in &gathered.binds {
                let mut refill = false;
                let bindings = &passes.get(job.pass).shape.bindings;
                for (picture, slot) in job.said.pictures.iter().zip(&bindings.textures) {
                    if let Picture::Image(texture) = picture {
                        refill |= textures.start_refill(texture, slot.kind);
                    }
                }
                self.bounds.get_mut(job.bound).refill = refill;
                gathered.refills |= refill;
            }
        }

        gathered.objects.sort_unstable_by_key(|job| job.place.at);
        let places = gathered.objects.iter().map(|job| job.place);
        let objects = gathered.objects.iter().zip(self.placed.open(places));
        write_jobs(cx.pool, OBJECTS, objects, |(job, block)| job.write(work, laid(job.laid), block));

        let mut rest = views.bytes_mut();
        let rows = gathered.views.iter().map(|job| (job, take_piece(&mut rest, job.place.size)));
        write_jobs(cx.pool, VIEWS, rows, |(job, block)| job.write(work, laid(job.key.laid), block));

        let mut rest = draws.bytes_mut();
        let mut own = gathered.views.len();
        let blocks = gathered.draws.iter_mut().filter_map(|drawn| {
            let pass = passes.get(drawn.pass);
            if !pass.draw_callback {
                return None;
            }
            let size = drawn.block.map_or(0, |block| block.size);
            own += usize::from(size > 0);
            Some((drawn, pass, take_piece(&mut rest, size)))
        });
        write_jobs(cx.pool, DRAWS, blocks, |(drawn, pass, block)| {
            drawn.ask(work, pass, laid(drawn.laid), block);
        });

        // From here on everything is in the order of the plan again.
        let mut changed = gathered.objects.len() as u32;
        for job in &gathered.objects {
            let block = self.objects.get_mut(job.block);
            block.stamp = Some(job.stamp);
            block.overrides = job.laid.map(|at| Arc::clone(&self.laid.get(at).overrides));
        }
        for job in std::mem::take(&mut gathered.binds) {
            changed += u32::from(self.keep(job, gpu));
        }
        let first = |slice: RingSlice| (slice.buffer, slice.range.start as u32);
        gathered.written = Written {
            views: Some(first(uploads.write_reserved(views))),
            draws: Some(first(uploads.write_reserved(draws))),
            still: self.still.upload(gpu, uploads, UploadCategory::MaterialUniforms)?.map(|buffer| (buffer, 0)),
            moving: self.moving.upload(gpu, uploads, UploadCategory::MaterialUniforms)?.map(|buffer| (buffer, 0)),
            objects: self.placed.upload(gpu, uploads, UploadCategory::ObjectUniforms)?.map(|buffer| (buffer, 0)),
            rows: if gathered.rows { Some(self.rows.upload(gpu, uploads)?) } else { None },
            blocks_written: changed + own as u32,
            blocks_kept: gathered.blocks.saturating_sub(changed),
        };
        Ok(())
    }

    /// Takes over what a material said. True: its block has other bytes now.
    fn keep(&mut self, job: BindJob<'_>, gpu: &Gpu) -> bool {
        let Said { material, pictures, storage, stencil, blend, scissor, refused, probe_stage } = job.said;
        let bound = self.bounds.get_mut(job.bound);
        bound.probe_stage = probe_stage;
        let buffer = |data: &Option<StorageData>| data.as_ref().map(StorageData::allocation_id);
        let same = bound.storage.iter().map(buffer).eq(storage.iter().map(buffer));
        if !same || bound.streams {
            bound.storage_group = None;
        }
        bound.streams = job.planned.effect.is_some() || !same && !bound.storage.is_empty();
        bound.of_targets = pictures.iter().any(|picture| matches!(picture, Picture::Target(..)));
        bound.pictures = pictures;
        bound.storage = storage;
        (bound.stencil, bound.blend, bound.scissor) = (stencil, blend, scissor);
        bound.refused = refused.map(str::to_owned);
        let Some(bytes) = material else { return false };
        bound.stamp = None;
        if bytes.is_empty() {
            bound.refused = Some("nobody writes the Material block it reads".to_owned());
            return false;
        }
        let size = bytes.len() as u32;
        let Some(class) = retained_class(size, uniform_limit(gpu)) else {
            bound.refused = Some(too_large(size, gpu));
            return false;
        };
        let blocks = if bound.moves { &mut self.moving } else { &mut self.still };
        if let Some(place) = bound.place.take_if(|place| place.size != class) {
            blocks.give_back(place);
        }
        let place = *bound.place.get_or_insert_with(|| blocks.take(class));
        bound.stamp = Some(job.stamp);
        bound.overrides = job.laid.map(|at| Arc::clone(&self.laid.get(at).overrides));
        blocks.write(place, &bytes)
    }

    /// Finds the pipeline, textures, buffers and bind groups of every draw.
    fn bind(
        &mut self,
        work: Work<'_>,
        cx: &PrepareCx<'_>,
        gathered: Gathered<'_>,
        uploads: &mut UploadRing,
        caches: &mut ResourceCaches,
        mut problems: Problems,
    ) -> Result<PreparedDraws, CreateError> {
        let Gathered { draws, written, refills, .. } = gathered;
        let (blocks_written, blocks_kept) = (written.blocks_written, written.blocks_kept);
        let warms = cx.warm;
        if !warms {
            self.groups.follow_uniforms(&written);
        }
        let indices = if warms {
            IndexBindings::default()
        } else {
            IndexBindings::upload(cx.gpu, uploads, &work.plan.indices, &mut self.index_cache)?
        };
        // What may be drawn soon waits behind what is drawn now.
        let mut binder = Binder {
            work,
            gpu: cx.gpu,
            compiled: cx.compiled,
            recipe: cx.recipe,
            targets: cx.targets,
            need: if warms { Need::Warm } else { Need::Visible },
            pipeline_only: cx.pipeline_only,
            uploads,
            caches,
            passes: &mut self.passes,
            bounds: &mut self.bounds,
            dynamic: &mut self.dynamic,
            layouts: &mut self.layouts,
            groups: &mut self.groups,
            written,
            indices,
            meshes: Vec::new(),
            vertices: Vec::new(),
            mesh_places: HashMap::default(),
            vertex_only: VertexOnly::default(),
            answers: Vec::new(),
            row_group: None,
            block_groups: HashMap::default(),
            formats: OnceCell::new(),
            streamed: HashMap::default(),
            waiting_textures: HashSet::default(),
            waiting_pipelines: HashSet::default(),
            waiting_stage: None,
            pending: Pending::default(),
        };
        let mut stages: Vec<Vec<PreparedDraw>> = if warms {
            Vec::new()
        } else {
            work.plan.stages.iter().map(|stage| Vec::with_capacity(stage.draws.len())).collect()
        };
        let mut delayed = Vec::new();
        for drawn in &draws {
            if refills && binder.bounds.get(drawn.bound).refill {
                delayed.push(drawn);
            } else {
                binder.append(drawn, &mut stages, &mut problems)?;
            }
        }
        if !delayed.is_empty() {
            // These rows and indices must be written even if the picture is
            // held. Give the workers that time before checking their results.
            binder.uploads.flush_prefix(cx.gpu)?;
            // One nonblocking publication opportunity. Each draw binds once.
            // A still-missing texture goes through the ordinary picture gate.
            binder.caches.textures.publish_refills();
            for drawn in delayed {
                binder.append(drawn, &mut stages, &mut problems)?;
            }
            // Only preparation order changed. Restore the plan's exact order
            // before recording, including transparent draws and frame copies.
            for stage in &mut stages {
                if !stage.is_sorted_by_key(|draw| draw.ordinal) {
                    stage.sort_unstable_by_key(|draw| draw.ordinal);
                }
            }
        }
        let pending = binder.pending;
        let waiting_stage = binder.waiting_stage;
        let waiting_links = if warms && pending.textures == 0 && pending.meshes == 0 {
            binder.waiting_pipelines.into_iter().collect()
        } else {
            Vec::new()
        };
        Ok(PreparedDraws { stages, vertices: binder.vertices, pending, waiting_links, waiting_stage, blocks_written, blocks_kept, problems: problems.0 })
    }
}

// ---------------------------------------------------------------- binding

fn resolved_target(target: TargetRef, draw: &PlannedDraw) -> TargetRef {
    if target == TargetRef::Frame(crate::render::render_frame_ids::TargetId::Behind) {
        draw.pass.frame_copy.unwrap_or(target)
    } else {
        target
    }
}

fn target_filters(gpu: &Gpu, held: &GpuTexture) -> bool {
    held.format.sample_type(Some(wgpu::TextureAspect::DepthOnly), Some(gpu.features))
        == Some(wgpu::TextureSampleType::Float { filterable: true })
}

/// What a mesh is drawn from.
struct MeshBuffers {
    /// Empty: the mesh has no vertices now.
    vertices: Range<usize>,
    indices: (wgpu::Buffer, wgpu::IndexFormat, Range<u64>),
    /// Added to the indices of a draw.
    first: u32,
    /// Indices there are from `first` on.
    count: u32,
}

/// In one prepare call, several imposter leaders can bind the same BSP
/// vertex range while drawing different frame index ranges.
#[derive(Default)]
struct VertexOnly {
    places: HashMap<(BufferId, u32, u32), Range<usize>, Quick>,
}

impl VertexOnly {
    fn get(
        &mut self, vertices: &mut Vec<(wgpu::Buffer, Range<u64>)>, range: &VertexRange,
        load: impl FnOnce() -> Result<MeshBinding, CreateError>,
    ) -> Result<Range<usize>, CreateError> {
        let key = (range.buffer.id(), range.offset, range.len);
        if let Some(known) = self.places.get(&key) {
            return Ok(known.clone());
        }
        let binding = load()?;
        let at = vertices.len();
        if binding.size != 0 {
            vertices.push((binding.buffer.as_ref().clone(), binding.offset..binding.offset + binding.size));
        }
        let place = at..vertices.len();
        self.places.insert(key, place.clone());
        Ok(place)
    }
}

/// The groups of a material that do not change from draw to draw.
struct Answer {
    layout: Arc<PassLayout>,
    textures: Option<wgpu::BindGroup>,
    storage: Option<wgpu::BindGroup>,
    /// A texture is not there yet.
    waits: bool,
    #[cfg(debug_assertions)]
    texel_reads: Option<Arc<TexelReads>>,
}

/// The vertices a mesh is bound with.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Face {
    /// Its own, for whichever instance.
    Still,
    /// Its own and the shapes of this instance's face behind them, for a pass
    /// of the game.
    Streamed(u32),
    /// Those of this instance's face, already moved, for a shader of ours.
    Moved(u32),
}

/// The block group of draws: its layout, what is bound of each block, and
/// whether the material's lies among those that move.
type BlocksKey = (u64, [u32; 4], bool);

/// The last part of a call: everything that has a place by now is looked up in
/// the caches, on one thread.
struct Binder<'a> {
    work: Work<'a>,
    gpu: &'a Gpu,
    compiled: &'a CompiledFrame,
    recipe: &'a FrameDesc,
    targets: &'a [GpuTexture],
    need: Need,
    pipeline_only: bool,
    uploads: &'a mut UploadRing,
    caches: &'a mut ResourceCaches,
    passes: &'a mut Table<PassKey, PassInfo>,
    bounds: &'a mut Table<BoundKey, Bound>,
    dynamic: &'a mut HashMap<MeshId, DynamicSlice, Quick>,
    layouts: &'a mut PassLayouts,
    groups: &'a mut Groups,
    written: Written,
    /// [`FramePlan::indices`].
    indices: IndexBindings,
    meshes: Vec<MeshBuffers>,
    vertices: Vec<(wgpu::Buffer, Range<u64>)>,
    mesh_places: HashMap<(MeshId, Face), usize, Quick>,
    vertex_only: VertexOnly,
    /// By [`Bound::answer`]; an error is a text about the draws.
    answers: Vec<Result<Answer, String>>,
    /// With its layout.
    row_group: Option<(u64, wgpu::BindGroup)>,
    block_groups: HashMap<BlocksKey, wgpu::BindGroup, Quick>,
    /// By stage, once a pipeline is asked for.
    formats: OnceCell<Vec<StageFormats>>,
    /// Records of this frame alone, by [`StorageData::allocation_id`].
    streamed: HashMap<usize, RingSlice, Quick>,
    waiting_textures: HashSet<TextureKey, Quick>,
    waiting_pipelines: HashSet<PipelineKey, Quick>,
    waiting_stage: Option<(StageId, &'static str)>,
    pending: Pending,
}

impl Binder<'_> {
    fn append(&mut self, drawn: &Drawn<'_>, stages: &mut [Vec<PreparedDraw>], problems: &mut Problems) -> Result<(), CreateError> {
        match self.draw(drawn) {
            Ok(Some(draw)) => stages[usize::from(drawn.stage)].push(draw),
            Ok(None) => {}
            Err(CreateError::Invalid(why)) => problems.add(self.work, drawn.stage, drawn.planned, &why),
            Err(CreateError::OutOfMemory) => return Err(CreateError::OutOfMemory),
        }
        Ok(())
    }

    fn note_wait(&mut self, drawn: &Drawn<'_>) {
        self.waiting_stage.get_or_insert_with(|| (self.work.stage(drawn.stage).id, drawn.planned.pass.pass.vertex.label()));
    }

    /// `None`: something is still on its way, or the draw shows nothing.
    fn draw(&mut self, drawn: &Drawn<'_>) -> Result<Option<PreparedDraw>, CreateError> {
        if self.pipeline_only {
            // Resolve the same sampler layout as the live frame without
            // re-requesting evicted images. In particular, a translated
            // float binding may actually sample unfilterable frame depth.
            debug_assert_eq!(self.need, Need::Warm);
            let bindings = &self.passes.get(drawn.pass).shape.bindings;
            let pictures = &self.bounds.get(drawn.bound).pictures;
            let mut unfilterable = 0u128;
            for (slot, picture) in bindings.textures.iter().zip(pictures) {
                let filters = match picture {
                    Picture::Target(target, _) => {
                        let target = resolved_target(*target, drawn.planned);
                        self.compiled.target_at(drawn.stage, target)
                            .and_then(|at| self.targets.get(at))
                            .map_or(slot.sampled != Sampled::Depth, |held| target_filters(self.gpu, held))
                    }
                    Picture::Image(_) | Picture::Nothing => slot.sampled != Sampled::Depth,
                };
                if !filters {
                    unfilterable |= 1u128 << slot.index;
                }
            }
            let layout = self.layouts.get(self.gpu, bindings, |index| unfilterable & (1u128 << index) != 0)?;
            if self.pipeline(drawn, &layout)?.is_none() {
                self.note_wait(drawn);
            }
            return Ok(None);
        }
        // All three are asked for before one of them may end the draw, so that
        // whatever is missing is on its way at once.
        let meshless = drawn.planned.effect.is_some()
            && drawn.planned.pass.pass.layout == *PLACEHOLDER_LAYOUT;
        // Only the instance-imposter pass in the Halo 4 family streams
        // every index run. Leave mesh indices available to other passes,
        // picking and tools, and fall back to the normal path on any
        // nonstandard layout or a real resident-index draw.
        let id = drawn.planned.mesh;
        let vertex_only = !meshless && self.work.stage(drawn.stage).id == StageId::Imposters
            && matches!(self.work.world.assets.game, Some(blam_tags::game::GameId::Halo4 | blam_tags::game::GameId::Halo2Amp))
            && (self.need == Need::Warm || matches!(drawn.planned.indices, PlannedIndices::Frame(_)))
            && self.work.dynamic.get(id).is_none()
            && self.work.world.mesh(id).desc.streams.is_empty()
            && self.work.world.mesh(id).desc.facial.is_none();
        if self.need == Need::Warm {
            // Keep shared static geometry ready for camera turns. Dynamic
            // streams and bind groups belong only to a submitted frame.
            if !meshless && !self.mesh_places.contains_key(&(id, Face::Still)) {
                let desc = &self.work.world.mesh(id).desc;
                let streamed = self.work.dynamic.get(id).is_some_and(|made| made.indices.is_some()) && desc.streams.is_empty();
                if vertex_only || !streamed {
                    self.caches.warm_mesh(desc, vertex_only)?;
                }
                self.mesh_places.insert((id, Face::Still), 0);
            }
            let at = self.answer(drawn)?;
            let Ok(answer) = &self.answers[at] else { return Ok(None) };
            let layout = Arc::clone(&answer.layout);
            let waits = answer.waits;
            if self.pipeline(drawn, &layout)?.is_none() || waits {
                self.note_wait(drawn);
            }
            return Ok(None);
        }
        // Touch the live backing even on an attempt awaiting a texture.
        let vertex = if vertex_only {
            let range = &self.work.world.mesh(id).desc.vertices;
            Some(self.vertex_only.get(&mut self.vertices, range, || self.caches.meshes.vertex_only(self.gpu, range))?)
        } else {
            None
        };
        let mesh = if meshless || vertex_only { None } else { Some(self.mesh(id, drawn.slot, drawn.planned.pass.pass.layout)?) };
        let at = self.answer(drawn)?;
        let Ok(answer) = &self.answers[at] else { return Ok(None) };
        let (layout, waits) = (Arc::clone(&answer.layout), answer.waits);
        let (textures, storage) = (answer.textures.clone(), answer.storage.clone());
        let pipeline = match self.pipeline(drawn, &layout)? {
            Some(pipeline) if !waits => pipeline,
            _ => {
                self.note_wait(drawn);
                return Ok(None);
            }
        };

        let bound = self.bounds.get(drawn.bound);
        if let Some(why) = drawn.refused.or(bound.refused.as_deref()) {
            return Err(CreateError::Invalid(why.to_owned()));
        }
        let stencil = stencil_reference(
            drawn.planned.pass.entry,
            drawn.planned.pass.key.state.stencil.state().read_mask,
            drawn.planned.stencil,
            drawn.stencil.or(bound.stencil),
        );
        let blend = drawn.blend.or(bound.blend);
        let scissor = drawn.scissor.or(bound.scissor);
        let mesh = mesh.map(|at| &self.meshes[at]);
        if mesh.is_some_and(|mesh| mesh.vertices.is_empty()) || scissor.is_some_and(|[_, _, width, height]| width == 0 || height == 0) {
            return Ok(None);
        }
        let (indices, index_range) = match (&drawn.planned.indices, &self.indices) {
            (PlannedIndices::Mesh(range) | PlannedIndices::Frame(range), _) if range.is_empty() => return Ok(None),
            (PlannedIndices::Mesh(range), _) => {
                let Some(mesh) = mesh else { return Err(CreateError::Invalid("a live effect has no frame index range".to_owned())) };
                if range.end > mesh.count {
                    return Err(CreateError::Invalid(format!("it draws the indices {range:?} of {}", mesh.count)));
                }
                (mesh.indices.clone(), mesh.first + range.start..mesh.first + range.end)
            }
            (PlannedIndices::Frame(range), bindings) if range.end as usize <= self.work.plan.indices.len() => {
                let (own, local) = bindings.get(range).ok_or_else(|| CreateError::Invalid("frame indices cross upload ranges".to_owned()))?;
                ((own.buffer.clone(), wgpu::IndexFormat::Uint32, own.range.clone()), local)
            }
            (PlannedIndices::Frame(range), _) => {
                return Err(CreateError::Invalid(format!("it draws the indices {range:?} of the frame's {}", self.work.plan.indices.len())));
            }
        };
        let vertices = if let Some(vertex) = vertex {
            if vertex.is_empty() {
                return Ok(None);
            }
            vertex
        } else {
            mesh.map_or(0..0, |mesh| mesh.vertices.clone())
        };

        let indirect = self.indirect(drawn)?;
        let rows = self.rows(&layout)?;
        let (blocks, offsets, offset_count) = self.blocks(drawn, &layout)?;
        Ok(Some(PreparedDraw {
            pipeline,
            groups: [rows, textures, storage, blocks],
            offsets,
            offset_count,
            vertices,
            indices,
            index_range,
            instance_range: drawn.instances.clone(),
            indirect,
            stencil,
            blend,
            scissor,
            copy_before: drawn.planned.copy_before,
            ordinal: drawn.ordinal,
            #[cfg(debug_assertions)]
            texel_reads: self.answers[at].as_ref().ok().and_then(|answer| answer.texel_reads.clone()),
        }))
    }

    /// The buffer that says how much this draw draws, where its stage has one
    /// for the instance.
    fn indirect(&self, drawn: &Drawn<'_>) -> Result<Option<Arc<wgpu::Buffer>>, CreateError> {
        let Some(counted) = self.work.draw_stage(drawn.stage).and_then(|draw| draw.indirect.as_deref()) else { return Ok(None) };
        let Ok(at) = counted.0.binary_search_by_key(&drawn.slot, |(slot, _)| *slot) else { return Ok(None) };
        // The shader that counts writes no first instance: it is 0.
        if drawn.instances != (0..1) {
            return Err(CreateError::Invalid("an indirect draw has no row of its instance".to_owned()));
        }
        counted.0[at].1.buffer(self.gpu).map(Some)
    }

    /// The number of the mesh's buffers for a pass that reads `layout`.
    fn mesh(&mut self, id: MeshId, slot: u32, layout: VertexLayoutId) -> Result<usize, CreateError> {
        let desc = &self.work.world.mesh(id).desc;
        let made = self.work.dynamic.get(id);
        let facial = if made.is_none() { super::render_facial::sample(self.work.world, desc, slot) } else { None };
        let face = match facial {
            None => Face::Still,
            Some(_) if desc.blendshaped_layout_id() == Some(layout) => Face::Streamed(slot),
            Some(_) => Face::Moved(slot),
        };
        let key = (id, face);
        if let Some(&at) = self.mesh_places.get(&key) {
            return Ok(at);
        }
        let held = if made.is_some_and(|made| made.indices.is_some()) && desc.streams.is_empty() {
            None
        } else {
            match self.caches.meshes.get(self.gpu, desc) {
                MeshLookup::Ready(mesh) => Some(mesh),
                MeshLookup::OutOfMemory => return Err(CreateError::OutOfMemory),
            }
        };
        let own = match made {
            None => None,
            Some(made) => {
                let turn = self.uploads.turn();
                let kept = self.dynamic.get(&id).filter(|kept| kept.revision == made.revision && self.uploads.holds(kept.turn));
                Some(match kept {
                    Some(kept) => (kept.vertices.clone(), kept.indices.clone()),
                    None => {
                        let vertices = self.uploads.write(self.gpu, RingUse::Vertex, &made.vertices)?;
                        let indices = match &made.indices {
                            Some(indices) => Some((self.uploads.write(self.gpu, RingUse::Index, bytemuck::cast_slice(indices))?, indices.len() as u32)),
                            None => None,
                        };
                        self.dynamic.insert(id, DynamicSlice { revision: made.revision, turn, vertices: vertices.clone(), indices: indices.clone() });
                        (vertices, indices)
                    }
                })
            }
        };

        let part = |binding: &MeshBinding| (wgpu::Buffer::clone(&binding.buffer), binding.offset..binding.offset + binding.size);
        let (mut own_vertices, own_indices) = own.unzip();
        let mut shapes = None;
        match (face, facial) {
            (Face::Moved(_), Some(sample)) => {
                if let Some(bytes) = super::render_facial::vertices(desc, sample) {
                    own_vertices = Some(self.uploads.write(self.gpu, RingUse::Vertex, &bytes)?);
                }
            }
            (Face::Streamed(_), Some(sample)) => {
                let bytes = super::render_facial::stream(desc, sample)
                    .ok_or_else(|| CreateError::Invalid("its face has no shape for one of its vertices".to_owned()))?;
                shapes = Some(self.uploads.write(self.gpu, RingUse::Vertex, &bytes)?);
            }
            (Face::Still | Face::Moved(_) | Face::Streamed(_), _) => {}
        }
        let (indices, first, count) = match (own_indices.flatten(), &held) {
            (Some((slice, count)), _) => ((slice.buffer, wgpu::IndexFormat::Uint32, slice.range), 0, count),
            (None, Some(mesh)) => {
                let (buffer, range) = part(&mesh.indices);
                let count = (mesh.indices.size / u64::from(mesh.index_format.byte_size())) as u32;
                ((buffer, mesh.index_format, range), mesh.first_index, count.saturating_sub(mesh.first_index))
            }
            (None, None) => return Err(CreateError::Invalid("its mesh has no indices".to_owned())),
        };
        let first_stream = own_vertices.map(|slice| (slice.buffer, slice.range)).or_else(|| held.as_ref().map(|mesh| part(&mesh.vertices)));
        let start = self.vertices.len();
        self.vertices.extend(first_stream.into_iter().chain(held.iter().flat_map(|mesh| mesh.streams.iter().map(part))));
        self.vertices.extend(shapes.map(|slice| (slice.buffer, slice.range)));
        if self.vertices[start..].iter().any(|(_, range)| range.is_empty()) {
            self.vertices.truncate(start);
        }
        let vertices = start..self.vertices.len();
        let at = self.meshes.len();
        self.meshes.push(MeshBuffers { vertices, indices, first, count });
        self.mesh_places.insert(key, at);
        Ok(at)
    }

    /// The number of what the draw's material binds, looked up once a call: for
    /// a target of the frame once a stage, since the next may mean another
    /// version of it.
    fn answer(&mut self, drawn: &Drawn<'_>) -> Result<usize, CreateError> {
        let call = self.work.call;
        let bound = self.bounds.get_mut(drawn.bound);
        let stage = bound.of_targets.then_some(drawn.stage);
        let at = match bound.answer {
            Some((of, known, at)) if of == call && known == stage => at,
            _ => {
                let pictures = std::mem::take(&mut bound.pictures);
                let made = match self.look_up(drawn, &pictures) {
                    Ok(answer) => Ok(answer),
                    Err(CreateError::Invalid(why)) => Err(why),
                    Err(CreateError::OutOfMemory) => return Err(CreateError::OutOfMemory),
                };
                let at = self.answers.len();
                self.answers.push(made);
                let bound = self.bounds.get_mut(drawn.bound);
                bound.pictures = pictures;
                bound.answer = Some((call, stage, at));
                at
            }
        };
        match &self.answers[at] {
            Ok(_) => Ok(at),
            Err(why) => Err(CreateError::Invalid(why.clone())),
        }
    }

    fn look_up(&mut self, drawn: &Drawn<'_>, pictures: &[Picture]) -> Result<Answer, CreateError> {
        let pass = self.passes.get(drawn.pass);
        let shape = Arc::clone(&pass.shape);
        let ce_stage0_sampler = pass.ce_stage0_sampler;
        let bindings = &shape.bindings;
        let mut parts = Vec::with_capacity(bindings.textures.len() + bindings.samplers.len());
        let mut unfilterable = 0u128;
        let mut waits = false;
        #[cfg(debug_assertions)]
        let mut sizes = Vec::new();
        #[cfg(debug_assertions)]
        let program = drawn.planned.pass.pass.fragment.as_ref().zip(drawn.planned.pass.pass.interface.as_ref())
            .filter(|(fragment, _)| matches!(fragment.source(), blam_shade::stage::StageSource::Glsl { fragment: true, .. }))
            .filter(|_| self.work.stage(drawn.stage).content == crate::render::render_stages::Content::Overwrite);
        for (of, picture) in bindings.textures.iter().zip(pictures) {
            let of_cache = |held: Arc<CachedTexture>| {
                let filters = held.filterable;
                (BoundView::Image(held), filters)
            };
            #[cfg(debug_assertions)]
            let mut actual = true;
            let (view, filters) = match picture {
                Picture::Nothing => {
                    #[cfg(debug_assertions)]
                    { actual = false; }
                    of_cache(self.caches.textures.zero_of(self.gpu, of.kind))
                }
                // In the camera-demand experiment this binder is used only
                // to link pipelines. Warm pieces are never submitted and use
                // their own DrawStore. Real draws still require real images.
                #[cfg(feature = "test-support")]
                Picture::Image(_) if self.need == Need::Warm && crate::render_methods::material_build::camera_images_only() => {
                    #[cfg(debug_assertions)]
                    { actual = false; }
                    of_cache(self.caches.textures.zero_of(self.gpu, of.kind))
                }
                Picture::Image(texture) => match self.caches.textures.get(texture, of.kind, self.need) {
                    TextureLookup::Ready(held) => of_cache(held),
                    // The cache says once why; the draw reads zeros.
                    TextureLookup::Deferred => {
                        // Only unsubmitted warm pieces may omit a binding.
                        assert_eq!(self.need, Need::Warm);
                        #[cfg(debug_assertions)]
                        { actual = false; }
                        of_cache(self.caches.textures.zero_of(self.gpu, of.kind))
                    }
                    TextureLookup::Failed => {
                        #[cfg(debug_assertions)]
                        { actual = false; }
                        of_cache(self.caches.textures.zero_of(self.gpu, of.kind))
                    }
                    TextureLookup::Pending => {
                        waits = true;
                        if self.waiting_textures.insert(texture.key.clone()) {
                            self.pending.textures += 1;
                            #[cfg(feature = "test-support")]
                            if *TRACE_WAITING_IMAGES {
                                let stage = self.work.stage(drawn.stage).id;
                                println!("waiting image: frame {} {:?} {}: {:?}", self.work.now, self.need, stage.name(), texture.key);
                            }
                        }
                        continue;
                    }
                    TextureLookup::OutOfMemory => return Err(CreateError::OutOfMemory),
                },
                Picture::Target(target, _) => {
                    let target = resolved_target(*target, drawn.planned);
                    let (view, filters) = self.target(drawn.stage, target, of)?;
                    (BoundView::Graph(view), filters)
                }
            };
            #[cfg(debug_assertions)]
            if actual && of.kind == TextureKind::D2
                && let Some((_, interface)) = program
                && let Some(binding) = interface.textures.iter().find(|binding| binding.binding == texture_binding(of.index))
            {
                let size = view.texture().size();
                sizes.push((binding.name.as_str().into(), [size.width, size.height]));
            }
            if !filters {
                unfilterable |= 1u128 << of.index;
            }
            parts.push(Part::View(view));
        }
        let cannot_filter = |index: u32| (unfilterable >> index) & 1 != 0;

        // Also while a texture is on its way, as if it could be filtered, which
        // nearly every one can: its pipeline is then built in the meantime.
        let bound = self.bounds.get_mut(drawn.bound);
        let layout = match &bound.layout {
            Some((of, layout)) if *of == unfilterable => Arc::clone(layout),
            _ => {
                let layout = self.layouts.get(self.gpu, bindings, cannot_filter)?;
                bound.layout = Some((unfilterable, Arc::clone(&layout)));
                layout
            }
        };
        if waits || self.need == Need::Warm {
            return Ok(Answer {
                layout, textures: None, storage: None, waits,
                #[cfg(debug_assertions)]
                texel_reads: None,
            });
        }

        let textures = match &layout.groups[TEXTURE_GROUP as usize] {
            None => None,
            Some(group) => {
                for (slot, _) in &bindings.samplers {
                    let source = bindings.sampler_source(*slot, cannot_filter);
                    let picture = bindings.textures.iter().zip(pictures).find(|(of, _)| Some(of.index) == source).map(|(_, picture)| picture);
                    let state = picture.map_or(SamplerState::wrap(), Picture::sampler);
                    let state = match drawn.ce_carry {
                        Some(carry) if ce_stage0_sampler == Some(*slot) => carry.stage0_sampler(state),
                        _ => state,
                    };
                    let state = if bindings.filters(*slot, cannot_filter) { state } else { SamplerState { filter: Filter::Point, anisotropy: 1, ..state } };
                    parts.push(Part::Sampler(wgpu::Sampler::clone(&self.caches.samplers.get(self.gpu, state))));
                }
                let places = bindings.textures.iter().map(|of| texture_binding(of.index));
                let places: Vec<u32> = places.chain(bindings.samplers.iter().map(|(slot, _)| sampler_binding(*slot))).collect();
                Some(self.texture_group(drawn.bound, group, &places, parts)?)
            }
        };
        let storage = match &layout.groups[STORAGE_GROUP as usize] {
            None => None,
            Some(group) => Some(self.storage_group(drawn.bound, group, bindings)?),
        };
        Ok(Answer {
            layout, textures, storage, waits,
            #[cfg(debug_assertions)]
            texel_reads: program.filter(|_| !sizes.is_empty()).map(|(fragment, _)| Arc::new(TexelReads { fragment: Arc::clone(fragment), sizes })),
        })
    }

    /// A target of the frame as the stage's draws read it, and whether it can
    /// be filtered.
    fn target(&mut self, stage: u16, target: TargetRef, of: &TextureUse) -> Result<(wgpu::TextureView, bool), CreateError> {
        let desc = self.work.stage(stage);
        let refuse = |why: &str| Err(CreateError::Invalid(format!("it reads the target {target:?}, {why}")));
        if of.kind != TextureKind::D2 {
            return refuse("but not as a flat picture");
        }
        if desc.targets.color.contains(&target) || (desc.targets.depth == Some(target) && !desc.depth_read_only) {
            return refuse("which the stage draws into");
        }
        if !desc.targets.inputs.contains(&target) && !desc.reads.iter().any(|(id, _)| *id == target) {
            return refuse("which the stage does not declare");
        }
        let targets = self.targets;
        let Some(held) = self.compiled.target_at(stage, target).and_then(|at| targets.get(at)) else {
            return refuse("which the frame does not have");
        };
        let view = if of.sampled == Sampled::Uint && held.format.is_depth_stencil_format() {
            if !held.format.has_stencil_aspect() {
                return refuse("whose format has no stencil");
            }
            self.groups.aspect_of(held, wgpu::TextureAspect::StencilOnly, self.work.now)
        } else if held.format.has_depth_aspect() {
            self.groups.aspect_of(held, wgpu::TextureAspect::DepthOnly, self.work.now)
        } else {
            held.view.clone()
        };
        Ok((view, target_filters(self.gpu, held)))
    }

    fn texture_group(&mut self, bound: u32, layout: &GroupLayout, places: &[u32], parts: Vec<Part>) -> Result<wgpu::BindGroup, CreateError> {
        let bound = self.bounds.get_mut(bound);
        if let Some((id, held, group)) = &bound.texture_group
            && *id == layout.id
            && *held == parts
        {
            return Ok(group.clone());
        }
        if bound.of_targets {
            bound.texture_group = None;
            return self.groups.get(self.gpu, layout, places, parts, true, self.work.now);
        }
        let group = self.groups.get(self.gpu, layout, places, parts.clone(), false, self.work.now)?;
        bound.texture_group = Some((layout.id, parts, group.clone()));
        Ok(group)
    }

    fn storage_group(&mut self, bound: u32, layout: &GroupLayout, bindings: &PassBindings) -> Result<wgpu::BindGroup, CreateError> {
        let bound = self.bounds.get_mut(bound);
        if let Some(group) = &bound.storage_group {
            return Ok(group.clone());
        }
        let mut places = Vec::with_capacity(bindings.storage.len());
        let mut parts = Vec::with_capacity(bindings.storage.len());
        for (binding, _) in &bindings.storage {
            let Some(data) = bound.storage.get(*binding as usize).and_then(Option::as_ref) else {
                return Err(CreateError::Invalid(format!("it reads the storage buffer {binding}, which nobody gave")));
            };
            places.push(*binding);
            if !bound.streams || data.is_filled_by_a_shader() {
                parts.push(Part::Buffer(wgpu::Buffer::clone(&data.buffer(self.gpu)), 0, None));
                continue;
            }
            // Several materials may draw out of one list of records.
            let slice = match self.streamed.get(&data.allocation_id()) {
                Some(slice) => slice.clone(),
                None => {
                    // Whole words, and at least one: nothing smaller is bound.
                    let size = (data.bytes.len() as u64).next_multiple_of(4).max(4);
                    let mut room = self.uploads.reserve(self.gpu, RingUse::Storage, size)?;
                    room.bytes_mut()[..data.bytes.len()].copy_from_slice(&data.bytes);
                    let slice = self.uploads.write_reserved(room);
                    self.streamed.insert(data.allocation_id(), slice.clone());
                    slice
                }
            };
            parts.push(Part::Buffer(slice.buffer, slice.range.start, NonZeroU64::new(slice.range.end - slice.range.start)));
        }
        let group = self.groups.get(self.gpu, layout, &places, parts, bound.streams, self.work.now)?;
        bound.storage_group = Some(group.clone());
        Ok(group)
    }

    /// `None`: a worker builds it.
    fn pipeline(&mut self, drawn: &Drawn<'_>, layout: &PassLayout) -> Result<Option<Arc<wgpu::RenderPipeline>>, CreateError> {
        let call = self.work.call;
        let pass = self.passes.get_mut(drawn.pass);
        let vertex = self.bounds.get(drawn.bound).probe_stage.as_ref().unwrap_or(&pass.resolved.pass.vertex);
        let variant = (layout.id, vertex.id());
        let known = pass.pipelines.iter().position(|(id, ..)| *id == variant);
        let at = match known {
            Some(at) if pass.pipelines[at].1 == call || matches!(pass.pipelines[at].2, PipelineState::Ready(_)) => at,
            _ => {
                let key = PipelineKey { vertex: vertex.id(), bind_layout: PipelineLayoutKey::Standard { id: layout.id }, ..pass.resolved.key.clone() };
                let state = match self.caches.pipelines.peek(&key) {
                    Some(state) => state,
                    None => {
                        let formats = self.formats.get_or_init(|| formats_of(self.gpu, self.compiled, self.recipe, self.work.frame.view.size));
                        let (color_formats, depth_format) = formats.get(usize::from(drawn.stage)).cloned().unwrap_or_default();
                        let own = &pass.resolved.pass;
                        let (vertex, fragment) = (Arc::clone(vertex), own.fragment.clone());
                        let buffers = if own.layout == *PLACEHOLDER_LAYOUT {
                            Vec::new()
                        } else {
                            let desc = &self.work.world.mesh(drawn.planned.mesh).desc;
                            if desc.blendshaped_layout_id() == Some(own.layout) { desc.blendshaped_buffer_descs() } else { desc.buffer_descs() }
                        };
                        let bind_group_layouts = layout.bind_group_layouts();
                        let stage = self.work.stage(drawn.stage).id;
                        self.caches.pipelines.get_or_request(&key, move || PipelineDesc {
                            label: format!("{}: {}", stage.name(), vertex.label()),
                            vertex,
                            fragment,
                            buffers,
                            bind_group_layouts,
                            color_formats,
                            depth_format,
                            // The key's is taken.
                            state: PassState::default(),
                            sample_count: 1,
                        })
                    }
                };
                if matches!(state, PipelineState::Pending) && self.waiting_pipelines.insert(key) {
                    self.pending.pipelines += 1;
                    #[cfg(feature = "test-support")]
                    if *TRACE_WAITING_IMAGES && self.need == Need::Visible {
                        println!("waiting pipeline: frame {} {} {:?} {:?} {:?} {:?}",
                            self.work.now, self.work.stage(drawn.stage).id.name(), pass.entry, vertex.id(),
                            pass.resolved.pass.fragment.as_ref().map(|shader| shader.id()), layout.id);
                    }
                }
                let asked = (variant, call, state);
                match known {
                    Some(at) => {
                        pass.pipelines[at] = asked;
                        at
                    }
                    None => {
                        pass.pipelines.push(asked);
                        pass.pipelines.len() - 1
                    }
                }
            }
        };
        match &pass.pipelines[at].2 {
            PipelineState::Ready(pipeline) => Ok(Some(Arc::clone(pipeline))),
            PipelineState::Pending => Ok(None),
            PipelineState::Failed(why) => Err(CreateError::Invalid(why.clone())),
        }
    }

    /// The group of the instance rows, one for all draws.
    fn rows(&mut self, layout: &PassLayout) -> Result<Option<wgpu::BindGroup>, CreateError> {
        let (Some(layout), Some(rows)) = (&layout.groups[INSTANCE_GROUP as usize], &self.written.rows) else { return Ok(None) };
        if let Some((id, group)) = &self.row_group
            && *id == layout.id
        {
            return Ok(Some(group.clone()));
        }
        let group = self.groups.get(self.gpu, layout, &[0], vec![Part::Buffer(rows.clone(), 0, None)], false, self.work.now)?;
        self.row_group = Some((layout.id, group.clone()));
        Ok(Some(group))
    }

    /// The group of the draw's uniform blocks, and where in the buffers its own
    /// lie.
    fn blocks(&mut self, drawn: &Drawn<'_>, layout: &PassLayout) -> Result<(Option<wgpu::BindGroup>, [u32; 4], u8), CreateError> {
        let Some(layout) = &layout.groups[UNIFORM_GROUP as usize] else { return Ok((None, [0; 4], 0)) };
        let bound = self.bounds.get(drawn.bound);
        let written = &self.written;
        let pass = self.passes.get(drawn.pass);
        let mut sizes = [0; 4];
        let mut offsets = [0; 4];
        let mut buffers: [Option<(BlockLifetime, &wgpu::Buffer)>; 4] = [None; 4];
        let mut count = 0;
        for lifetime in BlockLifetime::ALL.into_iter().filter(|lifetime| pass.reads(*lifetime)) {
            let (own, place) = match lifetime {
                BlockLifetime::View => (&written.views, drawn.view),
                BlockLifetime::Material => (if bound.moves { &written.moving } else { &written.still }, bound.place),
                BlockLifetime::Object => (&written.objects, drawn.object),
                BlockLifetime::Draw => (&written.draws, drawn.block),
            };
            let (Some((buffer, first)), Some(place)) = (own, place) else {
                return Err(CreateError::Invalid(format!("its {lifetime:?} block was not written")));
            };
            sizes[lifetime as usize] = place.size;
            offsets[count] = first + place.at;
            buffers[count] = Some((lifetime, buffer));
            count += 1;
        }
        let key = (layout.id, sizes, bound.moves);
        let group = match self.block_groups.get(&key) {
            Some(group) => group.clone(),
            None => {
                let bound_blocks = || buffers.iter().flatten();
                let places: Vec<u32> = bound_blocks().map(|(lifetime, _)| lifetime.binding()).collect();
                let part = |(lifetime, buffer): &(BlockLifetime, &wgpu::Buffer)| {
                    Part::Buffer(wgpu::Buffer::clone(buffer), 0, NonZeroU64::new(u64::from(sizes[*lifetime as usize])))
                };
                let parts = bound_blocks().map(part).collect();
                let group = Groups::get_in(&mut self.groups.uniforms, self.gpu, layout, &places, parts, self.work.now)?;
                self.block_groups.insert(key, group.clone());
                group
            }
        };
        Ok((Some(group), offsets, count as u8))
    }
}

/// The formats that each stage draws into, also those of stages that the graph
/// left out: before the first picture their pipelines are asked for too.
fn formats_of(gpu: &Gpu, compiled: &CompiledFrame, recipe: &FrameDesc, view_size: [u32; 2]) -> Vec<StageFormats> {
    let target = |id: TargetRef| compiled.targets.iter().find(|target| target.id == id);
    let hdr = target(TargetRef::Hdr).map_or(HDR_FORMAT, |target| target.format);
    let size = target(TargetRef::Ldr).map_or(view_size, |target| target.size);
    stage_formats(recipe, &GraphCaps::of(gpu, hdr, size))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_groups_follow_the_current_heaps_even_when_only_one_grows() {
        let Some(gpu) = crate::harness::device::gpu_for("uniform_groups_follow_the_current_heaps") else { return };
        let make = |bytes| kept_buffer(gpu, "uniform", bytes, wgpu::BufferUsages::UNIFORM, 4096).unwrap();
        let first = make(256);
        let stable = make(512);
        let mut written = Written { still: Some((first.clone(), 0)), moving: Some((stable.clone(), 0)), ..Written::default() };
        let mut groups = Groups::new();
        groups.follow_uniforms(&written);
        let key = |buffer: &wgpu::Buffer| GroupKey { layout: 1, parts: vec![Part::Buffer(buffer.clone(), 0, NonZeroU64::new(256))] };
        groups.uniforms.add(key(&first), Err("old".into()), 1);
        groups.uniforms.add(key(&stable), Err("unchanged".into()), 1);
        written.still = Some((make(1024), 0));
        groups.follow_uniforms(&written);
        assert!(groups.uniforms.find(&key(&first), 2).is_none());
        assert_eq!(groups.uniforms.find(&key(&stable), 2), Some(0));
    }

    #[test]
    fn ce_snapshots_ignore_refused_writes_and_keep_untouched_registers() {
        let mut seed = CeCarryState { stage0_max_lod: Some(3), ..CeCarryState::default() };
        seed.vertex_c15_c25[6] = [0.5; 4];
        let mut partial = CeCarryWrites::default();
        partial.vertex_c15_c25[1] = Some([0.125; 4]);
        let mut refused = CeCarryWrites { stage0_max_lod: Some(0), ..CeCarryWrites::default() };
        refused.vertex_c15_c25[6] = Some([1.0; 4]);
        let writes = [Some(partial), Some(refused), None];

        let (tentative, _) = carry_snapshots(seed, &writes, [true, true, true].into_iter());
        let (submitted, after) = carry_snapshots(seed, &writes, [true, false, true].into_iter());
        assert!(!tentative[2].unwrap().same_bits(submitted[2].unwrap()));
        assert_eq!(submitted[1], None);
        assert_eq!(submitted[2], Some(after));
        assert_eq!(after.stage0_max_lod, Some(3));
        assert_eq!(after.vertex_c15_c25[1], [0.125; 4]);
        assert_eq!(after.vertex_c15_c25[6], [0.5; 4]);
    }

    #[test]
    fn ce_nonwriters_do_not_need_a_draw_context() {
        let material = crate::render_methods::shader_pass::tests::own_pass();
        assert!(ce_writes(&material, EntryName("unused"), || panic!("non-writer asked for a draw context")).is_none());
    }

    #[test]
    fn vertex_only_memo_reuses_exact_ranges_and_retries_a_failed_lookup() {
        let Some(gpu) = crate::harness::device::gpu_for("vertex_only_memo") else { return };
        let buffer = Arc::new(kept_buffer(gpu, "vertex only memo", 64, wgpu::BufferUsages::VERTEX, 4096).unwrap());
        let mut memo = VertexOnly::default();
        let mut vertices = Vec::new();
        let whole = VertexRange::from(vec![0u8; 64]);
        let first = VertexRange { len: 16, ..whole.clone() };
        let second = VertexRange { offset: 16, len: 16, ..whole };
        let load = |range: &VertexRange| Ok(MeshBinding { buffer: Arc::clone(&buffer), offset: u64::from(range.offset), size: u64::from(range.len) });

        assert!(matches!(memo.get(&mut vertices, &first, || Err(CreateError::OutOfMemory)), Err(CreateError::OutOfMemory)));
        assert!(vertices.is_empty());
        assert_eq!(memo.get(&mut vertices, &first, || load(&first)).unwrap(), 0..1);
        assert_eq!(memo.get(&mut vertices, &first.clone(), || panic!("range was already bound")).unwrap(), 0..1);
        assert_eq!(memo.get(&mut vertices, &second, || load(&second)).unwrap(), 1..2);
        let other = VertexRange::from(vec![0u8; 16]);
        assert_eq!(memo.get(&mut vertices, &other, || load(&other)).unwrap(), 2..3);
        let ranges: Vec<_> = vertices.iter().map(|(_, range)| range.clone()).collect();
        assert_eq!(ranges, [0..16, 16..32, 0..16]);
        assert_eq!(VertexOnly::default().get(&mut Vec::new(), &first, || load(&first)).unwrap(), 0..1);
    }

    #[test]
    fn a_fade_replaces_the_pattern_bits_of_a_queued_part_only() {
        let albedo = EntryName("albedo");
        assert_eq!(stencil_reference(albedo, 0x0F, Some(0x06), Some(0x2F)), Some(0x26));
        assert_eq!(stencil_reference(albedo, 0x0F, None, Some(0x2F)), Some(0x2F));
        assert_eq!(stencil_reference(albedo, 0x0F, Some(0xA6), None), Some(0xA6));
        assert_eq!(stencil_reference(STIPPLE, 0, Some(1), Some(0x20)), Some(1));
    }

    /// Workers change who does the work, never what comes of it.
    #[test]
    fn chunks_give_the_same_result_on_any_number_of_workers() {
        let expected: Vec<u32> = (0..1000).map(|value| value * 3 + 1).collect();
        for workers in [1, 2, 8] {
            let mut items: Vec<u32> = (0..1000).collect();
            in_chunks(&LoadPool::with_threads(workers), 256, &mut items, |item| *item = *item * 3 + 1);
            assert_eq!(items, expected, "{workers} workers");
            let mut target = vec![0; items.len()];
            write_jobs(&LoadPool::with_threads(workers), 256, items.iter().zip(&mut target), |(src, dst)| **dst = **src);
            assert_eq!(target, expected, "{workers} workers");
        }
    }

    #[test]
    fn a_thing_keeps_its_number_until_the_sweep_takes_the_old_ones() {
        let mut table: Table<&str, u32> = Table::new();
        let first = table.add("first", 1, 10);
        let second = table.add("second", 2, 10);
        assert_eq!((table.find(&"second", 40), table.find(&"third", 40)), (Some(second), None));
        assert_eq!(*table.get(first), 1);
        let mut gone = Vec::new();
        table.sweep(20, |value| gone.push(value));
        assert_eq!(gone, [1]);
        assert_eq!(table.find(&"first", 41), None);
        let second = table.find(&"second", 41);
        assert_eq!(second.map(|at| *table.get(at)), Some(2));
    }

    #[test]
    fn frame_index_reuse_requires_the_same_live_list_and_an_unexpired_ring_turn() {
        let Some(gpu) = crate::harness::device::gpu_for("frame_index_reuse") else { return };
        let make = || Arc::new(ViewIndices { indices: (0..16384).collect(), ..Default::default() });
        let plan = |view: &Arc<ViewIndices>| {
            let mut indices = FrameIndices::default();
            indices.extend_from_slice(&[10, 11, 12]);
            assert_eq!(indices.view(view), 3);
            indices.extend_from_slice(&[20, 21, 22]);
            indices
        };
        let mut ring = UploadRing::new();
        let mut cache = None;
        let view = make();
        for (turn, reuse) in [(1, false), (2, true), (3, true), (4, false)] {
            ring.begin_app_frame(turn);
            let bindings = IndexBindings::upload(gpu, &mut ring, &plan(&view), &mut cache).unwrap();
            assert_eq!(bindings.reused.is_some(), reuse);
            assert_eq!(bindings.get(&(0..3)).unwrap().1, 0..3);
            if reuse {
                assert_eq!(bindings.get(&(3..6)).unwrap().1, 0..3);
                assert_eq!(bindings.get(&(16387..16390)).unwrap().1, 3..6);
                assert!(bindings.get(&(2..4)).is_none());
            }
            assert_eq!(ring.flush(gpu, None), if reuse { 32 } else { 65536 + 32 });
            gpu.queue.submit([]);
        }
        ring.begin_app_frame(5);
        let replacement = make();
        assert_eq!(view.revision, replacement.revision);
        assert!(IndexBindings::upload(gpu, &mut ring, &plan(&replacement), &mut cache).unwrap().reused.is_none());
    }

    #[test]
    fn ranges_join_across_small_gaps_only() {
        let mut ranges = vec![40..48, 0..8, 8..12, 20..30, 21..22];
        let allocation = ranges.as_ptr();
        assert!(joined(&mut ranges, 8).eq([0..30, 40..48]));
        assert!(ranges.is_empty());
        assert_eq!(allocation, ranges.as_ptr());
        assert_eq!(joined(&mut ranges, 8).count(), 0);
    }

    /// Few sizes, each a multiple of the offsets' alignment and none above what
    /// the device binds.
    #[test]
    fn retained_rows_and_heaps_leave_bounded_alignment_slack() {
        for limit in [16_384, 50_000, 65_536] {
            for size in 0..=limit + 1 {
                let old = class_of(size, limit);
                let new = retained_class(size, limit);
                assert_eq!(old.is_some(), new.is_some());
                if let Some(class) = new {
                    assert!(class >= size && class <= old.unwrap());
                    assert!(class.is_multiple_of(UNIFORM_ALIGNMENT));
                }
            }
        }
        assert_eq!(retained_class(1280, 65536), Some(1280));
        assert_eq!(heap_capacity(2_120_448, 1 << 30), 5 << 19);
        assert_eq!(heap_capacity(6_201_344, 1 << 30), 6 << 20);
        assert_eq!(heap_capacity(6_201_344, 6_201_348), 6_201_348);
    }

    #[test]
    fn blocks_come_in_powers_of_two_up_to_the_limit() {
        let limit = 65_536;
        assert_eq!([16, 256, 257, 5000, 65_536].map(|size| class_of(size, limit)), [Some(256), Some(256), Some(512), Some(8192), Some(65_536)]);
        assert_eq!(class_of(65_537, limit), None);
        assert_eq!(class_of(40_000, 50_000), Some(49_920));
    }

    /// Equal bytes are not written again, and a place given back is the next
    /// one of its size.
    #[test]
    fn blocks_know_what_changed() {
        let mut blocks = Blocks::new("test blocks");
        let (a, b, c) = (blocks.take(256), blocks.take(512), blocks.take(256));
        assert_eq!([a.at, b.at, c.at], [0, 256, 768]);
        assert!(blocks.write(b, &[1; 20]));
        assert!(!blocks.write(b, &[1; 20]));
        assert_eq!((blocks.dirty.len(), blocks.dirty[0].clone()), (1, 256..276));

        let mut opened: Vec<_> = blocks.open([a, c].into_iter()).collect();
        assert_eq!(opened.iter().map(|bytes| bytes.len()).collect::<Vec<_>>(), [256, 256]);
        opened[1][0] = 9;
        assert_eq!((blocks.bytes[768], blocks.bytes[256]), (9, 1));

        blocks.give_back(a);
        assert_eq!(blocks.take(512).at, 1024, "a place of another size does not do");
        assert_eq!(blocks.take(256), a);
        assert_eq!(blocks.live, 256 + 512 + 256 + 512);
    }

    /// A buffer that stays mostly empty asks to be begun anew, one that is in
    /// use never does.
    #[test]
    fn a_mostly_empty_buffer_is_given_back_after_many_frames() {
        let mut blocks = Blocks::new("test blocks");
        let places: Vec<Place> = (0..1024).map(|_| blocks.take(256)).collect();
        assert!((0..SHRINK_AFTER * 2).all(|_| !blocks.rest()));
        for place in &places[100..] {
            blocks.give_back(*place);
        }
        assert!((1..SHRINK_AFTER).all(|_| !blocks.rest()));
        assert!(blocks.rest());
    }

    fn row(slot: u32) -> InstanceRow {
        InstanceRow { transform: [slot as f32; 12], fade: 1.0, pad: [0; 3], material: 0, cluster: !0, instance: slot, pick: slot }
    }

    fn placed(slots: &[(u32, f32)]) -> Vec<DrawInstance> {
        slots.iter().map(|&(slot, fade)| DrawInstance { slot, fade }).collect()
    }

    /// An instance's own row serves every draw that wants the same in it. Other
    /// draws get copies, and a merged draw always gets rows in a row.
    #[test]
    fn rows_are_copied_only_where_draws_differ() {
        let mut rows = Rows::new();
        rows.begin(10);
        let copies = SLOT_STEP;
        assert_eq!(rows.place(1, &placed(&[(3, 1.0)]), None, row), 3..4);
        assert_eq!(rows.place(1, &placed(&[(3, 1.0)]), Some(7), row), 3..4, "nobody had looked at the material");
        assert_eq!(rows.held[3].material, 7);
        assert_eq!(rows.place(1, &placed(&[(3, 1.0)]), Some(8), row), copies..copies + 1);
        assert_eq!(rows.place(1, &placed(&[(3, 0.5)]), None, row), copies + 1..copies + 2);
        assert_eq!(rows.place(1, &placed(&[(3, 0.5)]), None, row), copies + 1..copies + 2, "a copy serves the next draw too");
        assert_eq!(rows.place(1, &placed(&[(4, 1.0), (5, 0.25)]), None, row), 4..6);
        let merged = rows.place(1, &placed(&[(8, 1.0), (6, 1.0)]), None, row);
        assert_eq!(merged, copies + 2..copies + 4);
        assert_eq!(merged.map(|at| rows.held[at as usize].instance).collect::<Vec<_>>(), [8, 6]);
    }

    /// The next call writes nothing if it draws the same.
    #[test]
    fn rows_that_stay_are_not_written_again() {
        let mut rows = Rows::new();
        for call in 1..3 {
            rows.begin(10);
            rows.dirty.clear();
            let _ = rows.place(call, &placed(&[(1, 1.0), (2, 0.5)]), Some(4), row);
            let _ = rows.place(call, &placed(&[(1, 0.5)]), Some(4), row);
            assert_eq!(rows.dirty.len(), if call == 1 { 3 } else { 0 });
        }
    }

    /// What holds for one instance goes over what holds for all.
    #[test]
    fn entries_of_an_instance_come_last() {
        let list = [(None, 'a'), (None, 'b'), (Some(2), 'c'), (Some(5), 'd'), (Some(5), 'e')];
        let of = |slot| entries_for(&list, slot).copied().collect::<String>();
        assert_eq!([of(2), of(3), of(5)], ["abc", "ab", "abde"]);
    }
}
