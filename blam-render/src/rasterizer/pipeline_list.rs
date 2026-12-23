//! Mesh, fullscreen and depth-copy pipelines earlier runs drew with, on disk.
//!
//! A cold pipeline costs about 124 ms, and a draw asks for its own only when
//! its level is there. With this list a load starts them as soon as their
//! stages are made ([`PipelineCache::stage_arrived`]), before the first
//! picture. A line that fits nothing any more costs nothing: it goes by the
//! hash of its stages' text, and a stage that never comes starts nothing.
//!
//! The list records the mesh layout ID or the shape of a screen pass.
//! A mesh layout is worked out again from the stages; where it comes out different (a
//! pass that reads a texture the device cannot filter) the draw that needs the
//! pipeline asks for it as if there were no list.
//!
//! One file for each adapter, driver and build of the app (which has one wgpu
//! in it). On Vulkan what the driver compiled lies beside it; Metal keeps that
//! itself, and Direct3D 12 offers wgpu nothing to keep.
//!
//! [`PipelineCache::stage_arrived`]: crate::rasterizer::PipelineCache::stage_arrived

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::time::{Duration, Instant, SystemTime};

use blam_shade::stage::{ShaderId, ShaderStage};
use serde::{Deserialize, Serialize};

use crate::rasterizer::rasterizer::Gpu;
use crate::rasterizer::rasterizer_constants::{PassBindings, PassLayout, PassLayouts, StageReads};
use crate::rasterizer::rasterizer_errors::create;
use crate::rasterizer::rasterizer_states::{
    BlendKey, CompareKey, CullKey, DepthBiasKey, PassState, PipelineDesc, PipelineKey, PipelineLayoutKey, PolygonKey, StandardLayoutId, StencilKey,
    TargetSetId, VertexBufferDesc, VertexLayoutId,
};

/// What a file of ours begins with. Nothing else in the folder is touched.
const PREFIX: &str = "pipelines-";

/// Pipelines kept at most; the ones longest known go first. A pipeline that
/// went and is drawn with again comes back as a new one.
const MOST: usize = 8192;

/// A malformed list must not cause an unbounded read on viewport creation.
/// Allow 2 KiB per entry on average, including vertex descriptions.
const LIST_BYTES: u64 = MOST as u64 * 2048;

/// Between two writes while the app runs.
const SAVE_EVERY: Duration = Duration::from_secs(10);

/// A file of another build, adapter or driver is deleted when nothing wrote to
/// it for this long. Not at once: two builds, or two adapters, may be in use.
const FORGET_AFTER: Duration = Duration::from_secs(30 * 24 * 60 * 60);

/// Attachment formats, by the number a file has for them. wgpu gives them no
/// number of its own; this one holds for a build, as the file does.
const TARGET_FORMATS: [wgpu::TextureFormat; 45] = {
    use wgpu::TextureFormat as F;
    [
        F::R8Unorm,
        F::R8Snorm,
        F::R8Uint,
        F::R8Sint,
        F::R16Uint,
        F::R16Sint,
        F::R16Unorm,
        F::R16Snorm,
        F::R16Float,
        F::Rg8Unorm,
        F::Rg8Snorm,
        F::Rg8Uint,
        F::Rg8Sint,
        F::R32Uint,
        F::R32Sint,
        F::R32Float,
        F::Rg16Uint,
        F::Rg16Sint,
        F::Rg16Unorm,
        F::Rg16Snorm,
        F::Rg16Float,
        F::Rgba8Unorm,
        F::Rgba8UnormSrgb,
        F::Rgba8Snorm,
        F::Rgba8Uint,
        F::Rgba8Sint,
        F::Bgra8Unorm,
        F::Bgra8UnormSrgb,
        F::Rgb10a2Uint,
        F::Rgb10a2Unorm,
        F::Rg11b10Ufloat,
        F::Rg32Uint,
        F::Rg32Sint,
        F::Rg32Float,
        F::Rgba16Uint,
        F::Rgba16Unorm,
        F::Rgba16Snorm,
        F::Rgba16Float,
        F::Rgba32Float,
        F::Depth16Unorm,
        F::Depth24PlusStencil8,
        F::Depth32Float,
        F::Depth32FloatStencil8,
        F::Depth24Plus,
        F::Stencil8,
    ]
};

/// Vertex formats, likewise: those of the tags' vertices
/// ([`wgpu_format`](crate::rasterizer::rasterizer_vertex_definitions::wgpu_format)).
const VERTEX_FORMATS: [wgpu::VertexFormat; 15] = {
    use wgpu::VertexFormat as F;
    [
        F::Float32,
        F::Float32x2,
        F::Float32x3,
        F::Float32x4,
        F::Float16x2,
        F::Float16x4,
        F::Unorm8x4,
        F::Snorm8x4,
        F::Snorm16x2,
        F::Snorm16x4,
        F::Unorm16x2,
        F::Unorm16x4,
        F::Uint8x4,
        F::Uint16x4,
        F::Uint32,
    ]
};

fn number_of<T: PartialEq>(table: &[T], value: &T) -> Option<u8> {
    table.iter().position(|entry| entry == value).and_then(|at| u8::try_from(at).ok())
}

/// One pipeline of the list: its key, and what its description has besides the
/// stages and the layout.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
struct Recorded {
    vertex: ShaderId,
    fragment: Option<ShaderId>,
    vertex_layout: u32,
    layout: RecordedLayout,
    targets: u32,
    state: RecordedState,
    buffers: Vec<RecordedBuffer>,
    /// Numbers of [`TARGET_FORMATS`].
    colors: Vec<Option<u8>>,
    depth: Option<u8>,
    samples: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
enum RecordedLayout {
    Standard(u64),
    Screen { inputs: u8, constants: Option<ScreenConstants> },
    DepthCopy,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
enum ScreenConstants {
    Uniform,
    Storage,
}

/// A [`PassState`], as the numbers in it.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
struct RecordedState {
    blend: [u32; 4],
    depth_write: bool,
    depth_compare: u8,
    stencil: u64,
    cull: u8,
    bias: u64,
    polygon: u8,
    write_mask: [u8; 4],
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
struct RecordedBuffer {
    stride: u64,
    by_instance: bool,
    /// Number of [`VERTEX_FORMATS`], byte offset, shader location.
    attributes: Vec<(u8, u64, u32)>,
}

impl Recorded {
    fn stages(&self) -> impl Iterator<Item = ShaderId> {
        std::iter::once(self.vertex).chain(self.fragment.filter(|&id| id != self.vertex))
    }

    /// Skip layouts we cannot reconstruct and formats without a number.
    fn new(key: &PipelineKey, desc: &PipelineDesc) -> Option<Self> {
        // PipelineKey does not distinguish sample counts. Only the normal
        // single-sample path can safely use a recipe. Zero defaults to one.
        if desc.sample_count > 1 {
            return None;
        }
        let layout = match key.bind_layout {
            PipelineLayoutKey::Standard { id } => RecordedLayout::Standard(id.0),
            PipelineLayoutKey::FullScreen { inputs, constants } => RecordedLayout::Screen {
                inputs: u8::try_from(inputs).ok()?,
                constants: match constants {
                    None => None,
                    Some(wgpu::BufferBindingType::Uniform) => Some(ScreenConstants::Uniform),
                    Some(wgpu::BufferBindingType::Storage { read_only: true }) => Some(ScreenConstants::Storage),
                    Some(wgpu::BufferBindingType::Storage { read_only: false }) => return None,
                },
            },
            PipelineLayoutKey::DepthCopy => RecordedLayout::DepthCopy,
            PipelineLayoutKey::Unspecified | PipelineLayoutKey::Hud { .. } => return None,
        };
        let PassState { blend, depth_write, depth_compare, stencil, cull, bias, polygon, write_mask } = &key.state;
        let state = RecordedState {
            blend: blend.map(|blend| blend.0),
            depth_write: *depth_write,
            depth_compare: depth_compare.0,
            stencil: stencil.0,
            cull: cull.0,
            bias: bias.0,
            polygon: polygon.0,
            write_mask: *write_mask,
        };
        let buffer = |buffer: &VertexBufferDesc| {
            let attribute = |a: &wgpu::VertexAttribute| Some((number_of(&VERTEX_FORMATS, &a.format)?, a.offset, a.shader_location));
            Some(RecordedBuffer {
                stride: buffer.stride,
                by_instance: buffer.step == wgpu::VertexStepMode::Instance,
                attributes: buffer.attributes.iter().map(attribute).collect::<Option<_>>()?,
            })
        };
        let format = |format: wgpu::TextureFormat| number_of(&TARGET_FORMATS, &format);
        Some(Self {
            vertex: key.vertex,
            fragment: key.fragment,
            vertex_layout: key.layout.0,
            layout,
            targets: key.targets.0,
            state,
            buffers: desc.buffers.iter().map(buffer).collect::<Option<_>>()?,
            colors: desc
                .color_formats
                .iter()
                .map(|color| match color {
                    Some(color) => format(*color).map(Some),
                    None => Some(None),
                })
                .collect::<Option<_>>()?,
            depth: match desc.depth_format {
                Some(depth) => Some(format(depth)?),
                None => None,
            },
            samples: desc.sample_count,
        })
    }

    fn key(&self) -> PipelineKey {
        let RecordedState { blend, depth_write, depth_compare, stencil, cull, bias, polygon, write_mask } = &self.state;
        PipelineKey {
            vertex: self.vertex,
            fragment: self.fragment,
            layout: VertexLayoutId(self.vertex_layout),
            bind_layout: match self.layout {
                RecordedLayout::Standard(layout) => PipelineLayoutKey::Standard { id: StandardLayoutId(layout) },
                RecordedLayout::Screen { inputs, constants } => PipelineLayoutKey::FullScreen {
                    inputs: usize::from(inputs),
                    constants: constants.map(|kind| match kind {
                        ScreenConstants::Uniform => wgpu::BufferBindingType::Uniform,
                        ScreenConstants::Storage => wgpu::BufferBindingType::Storage { read_only: true },
                    }),
                },
                RecordedLayout::DepthCopy => PipelineLayoutKey::DepthCopy,
            },
            targets: TargetSetId(self.targets),
            state: PassState {
                blend: blend.map(BlendKey),
                depth_write: *depth_write,
                depth_compare: CompareKey(*depth_compare),
                stencil: StencilKey(*stencil),
                cull: CullKey(*cull),
                bias: DepthBiasKey(*bias),
                polygon: PolygonKey(*polygon),
                write_mask: *write_mask,
            },
        }
    }

    /// The description but for its stages and its layout. `None`: a number
    /// that no table has.
    fn describe(&self) -> Option<PipelineDesc> {
        if self.samples > 1 {
            return None;
        }
        let buffer = |buffer: &RecordedBuffer| {
            let attribute = |&(format, offset, shader_location): &(u8, u64, u32)| {
                Some(wgpu::VertexAttribute { format: *VERTEX_FORMATS.get(usize::from(format))?, offset, shader_location })
            };
            Some(VertexBufferDesc {
                stride: buffer.stride,
                step: if buffer.by_instance { wgpu::VertexStepMode::Instance } else { wgpu::VertexStepMode::Vertex },
                attributes: buffer.attributes.iter().map(attribute).collect::<Option<_>>()?,
            })
        };
        let format = |number: u8| TARGET_FORMATS.get(usize::from(number)).copied();
        Some(PipelineDesc {
            buffers: self.buffers.iter().map(buffer).collect::<Option<_>>()?,
            color_formats: self
                .colors
                .iter()
                .map(|color| match color {
                    Some(color) => format(*color).map(Some),
                    None => Some(None),
                })
                .collect::<Option<_>>()?,
            depth_format: match self.depth {
                Some(depth) => Some(format(depth)?),
                None => None,
            },
            sample_count: self.samples,
            ..PipelineDesc::default()
        })
    }
}

/// A pipeline of the list with its stages, all here.
pub(crate) struct Start {
    recorded: Arc<Recorded>,
    vertex: Arc<ShaderStage>,
    fragment: Option<Arc<ShaderStage>>,
}

impl Start {
    /// The key a draw asks for it by.
    pub(crate) fn key(&self) -> PipelineKey {
        self.recorded.key()
    }
}

/// The list in memory.
#[derive(Default)]
struct Entries {
    /// In the order they were first drawn with.
    list: VecDeque<Arc<Recorded>>,
    known: HashSet<Arc<Recorded>>,
    by_stage: HashMap<ShaderId, Vec<Arc<Recorded>>>,
    /// Stages that arrived, for as long as something else keeps them.
    stages: HashMap<ShaderId, Weak<ShaderStage>>,
    /// Something is not on disk yet.
    changed: bool,
    saved: Option<Instant>,
}

impl Entries {
    /// False: it is there already.
    fn add(&mut self, recorded: Recorded) -> bool {
        if self.known.contains(&recorded) {
            return false;
        }
        let recorded = Arc::new(recorded);
        for stage in recorded.stages() {
            self.by_stage.entry(stage).or_default().push(Arc::clone(&recorded));
        }
        self.known.insert(Arc::clone(&recorded));
        self.list.push_back(recorded);
        if self.list.len() > MOST && let Some(oldest) = self.list.pop_front() {
            self.known.remove(&oldest);
            for stage in oldest.stages() {
                if let std::collections::hash_map::Entry::Occupied(mut entry) = self.by_stage.entry(stage) {
                    entry.get_mut().retain(|recorded| !Arc::ptr_eq(recorded, &oldest));
                    if entry.get().is_empty() {
                        entry.remove();
                        self.stages.remove(&stage);
                    }
                }
            }
        }
        true
    }

    /// The pipelines whose last stage `stage` is. Nothing for one that is here
    /// already: they were started when it came.
    fn arrived(&mut self, stage: &Arc<ShaderStage>) -> Vec<Start> {
        let Some(with_it) = self.by_stage.get(&stage.id()) else { return Vec::new() };
        if self.stages.get(&stage.id()).is_some_and(|known| known.strong_count() > 0) {
            return Vec::new();
        }
        self.stages.insert(stage.id(), Arc::downgrade(stage));
        let here = |id: ShaderId| self.stages.get(&id).and_then(Weak::upgrade);
        with_it
            .iter()
            .filter_map(|recorded| {
                let vertex = here(recorded.vertex)?;
                let fragment = match recorded.fragment {
                    Some(id) => Some(here(id)?),
                    None => None,
                };
                Some(Start { recorded: Arc::clone(recorded), vertex, fragment })
            })
            .collect()
    }

    /// What goes to disk now, if anything has to.
    fn due(&mut self, last: bool) -> Option<Vec<Arc<Recorded>>> {
        if !self.changed || !(last || self.saved.is_none_or(|at| at.elapsed() >= SAVE_EVERY)) {
            return None;
        }
        self.changed = false;
        self.saved = Some(Instant::now());
        Some(self.list.iter().cloned().collect())
    }
}

#[derive(Default)]
struct ReplayLayouts {
    layouts: PassLayouts,
    /// Replay derives its layouts from the two stages alone. Many fixed-function
    /// variants use the same stages and need the same binding description.
    by_stages: HashMap<(ShaderId, Option<ShaderId>), Arc<PassLayout>>,
}

/// The pipelines of earlier runs and of this one, with the files they are kept
/// in. Any thread.
pub(crate) struct PipelineList {
    path: PathBuf,
    entries: Mutex<Entries>,
    /// What each stage of the list reads.
    reads: Mutex<HashMap<ShaderId, Arc<StageReads>>>,
    layouts: Mutex<ReplayLayouts>,
    /// Serialize writes by the pipeline workers so an older snapshot cannot
    /// replace a newer one.
    saving: Mutex<()>,
    /// Vulkan: what the driver compiled.
    driver: Option<wgpu::PipelineCache>,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl PipelineList {
    /// The list of this adapter, driver and build in `folder`, empty if there
    /// is none. Reads its files.
    pub(crate) fn open(gpu: &Gpu, folder: &Path) -> Self {
        let mut hasher = DefaultHasher::new();
        // The adapter with its driver and backend.
        gpu.info.hash(&mut hasher);
        build_stamp().hash(&mut hasher);
        let path = folder.join(format!("{PREFIX}{:016x}.json", hasher.finish()));
        forget_old_files(folder, &path);

        let mut entries = Entries::default();
        for recorded in read_list(&path) {
            entries.add(recorded);
        }
        let driver = gpu.features.contains(wgpu::Features::PIPELINE_CACHE).then(|| {
            let data = fs::read(driver_path(&path)).ok();
            create(gpu, || {
                let descriptor = wgpu::PipelineCacheDescriptor { label: Some("pipelines of earlier runs"), data: data.as_deref(), fallback: true };
                // SAFETY: a file of this name holds what `get_data` gave on
                // this adapter and driver, whole, as only `save` writes it;
                // what does not fit all the same starts empty (`fallback`).
                unsafe { gpu.device.create_pipeline_cache(&descriptor) }
            })
            .ok()
        });
        Self { path, entries: Mutex::new(entries), reads: Mutex::default(), layouts: Mutex::default(), saving: Mutex::default(), driver: driver.flatten() }
    }

    /// The driver's own cache, for wgpu to compile with.
    pub(crate) fn driver(&self) -> Option<&wgpu::PipelineCache> {
        self.driver.as_ref()
    }

    /// `stage` was made: the pipelines that have all of their stages now.
    pub(crate) fn arrived(&self, stage: &Arc<ShaderStage>) -> Vec<Start> {
        lock(&self.entries).arrived(stage)
    }

    /// A tab closed, and its pipelines with it: a stage that arrives again
    /// starts them again.
    pub(crate) fn forget_stages(&self) {
        lock(&self.entries).stages.clear();
        lock(&self.reads).clear();
        lock(&self.layouts).by_stages.clear();
    }

    /// The last worker has finished. Preserve the disk recipes and detach
    /// only derived bindings, including those made after a tab was closed.
    pub(crate) fn take_idle_bindings(&self) -> impl Send + 'static {
        let reads = std::mem::take(&mut *lock(&self.reads));
        let layouts = std::mem::take(&mut *lock(&self.layouts));
        (reads, layouts)
    }

    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn replay_counts(&self) -> [usize; 2] {
        let reads = lock(&self.reads).len();
        [reads, lock(&self.layouts).layouts.count()]
    }

    /// What `start`'s pipeline is made from. `None`: this build lays it out
    /// otherwise, or a number of it is unknown. Goes through the stages' text:
    /// on a worker.
    pub(crate) fn describe(&self, gpu: &Gpu, start: &Start) -> Option<PipelineDesc> {
        let desc = start.recorded.describe()?;
        let bind_group_layouts = match start.recorded.layout {
            RecordedLayout::Standard(id) => {
                let layout = self.mesh_layout(gpu, start)?;
                if layout.id != StandardLayoutId(id) { return None; }
                layout.bind_group_layouts()
            }
            RecordedLayout::Screen { .. } | RecordedLayout::DepthCopy => {
                vec![Some(crate::render::render_screen_stages::replay_layout(gpu, &start.key())?)]
            }
        };
        Some(PipelineDesc {
            label: start.fragment.as_ref().unwrap_or(&start.vertex).label().to_owned(),
            vertex: Arc::clone(&start.vertex),
            fragment: start.fragment.clone(),
            bind_group_layouts,
            ..desc
        })
    }

    fn mesh_layout(&self, gpu: &Gpu, start: &Start) -> Option<Arc<PassLayout>> {
        let stages = (start.vertex.id(), start.fragment.as_ref().map(|stage| stage.id()));
        if let Some(layout) = lock(&self.layouts).by_stages.get(&stages) {
            return Some(Arc::clone(layout));
        }

        // Reading shader text can take a while. Do it outside the layout lock,
        // then check for a worker that filled the same pair meanwhile.
        let vertex = self.reads(&start.vertex);
        let fragment = start.fragment.as_ref().map(|stage| self.reads(stage));
        let mut replay = lock(&self.layouts);
        if let Some(layout) = replay.by_stages.get(&stages) {
            return Some(Arc::clone(layout));
        }
        let bindings = PassBindings::new(&vertex, fragment.as_deref(), None);
        let layout = replay.layouts.get(gpu, &bindings, |_| false).ok()?;
        if replay.by_stages.len() < MOST {
            replay.by_stages.insert(stages, Arc::clone(&layout));
        }
        Some(layout)
    }

    fn reads(&self, stage: &ShaderStage) -> Arc<StageReads> {
        if let Some(reads) = lock(&self.reads).get(&stage.id()) {
            return Arc::clone(reads);
        }
        // Two workers may read one text at once; both find the same.
        let reads = Arc::new(StageReads::of(stage));
        lock(&self.reads).insert(stage.id(), Arc::clone(&reads));
        reads
    }

    /// `key`'s pipeline was built from `desc`: the next run starts it early.
    pub(crate) fn note(&self, key: &PipelineKey, desc: &PipelineDesc) {
        if let Some(recorded) = Recorded::new(key, desc) {
            let mut entries = lock(&self.entries);
            let new = entries.add(recorded);
            entries.changed |= new;
        }
    }

    /// Write what is new to disk, not more often than every ten seconds unless
    /// it is the `last` time. A list that cannot be written is no error: the
    /// next run compiles as this one did. Writes files: on a worker, or when
    /// the device goes.
    pub(crate) fn save(&self, last: bool) {
        let _saving = lock(&self.saving);
        let Some(list) = lock(&self.entries).due(last) else { return };
        write_list(&self.path, &list);
        if let Some(data) = self.driver.as_ref().and_then(wgpu::PipelineCache::get_data) {
            write_whole(&driver_path(&self.path), |file| file.write_all(&data));
        }
    }
}

/// Another build has other shaders and other numbers. The program file says
/// which one this is: its size and when it was made.
fn build_stamp() -> Option<(u64, Option<SystemTime>)> {
    let program = std::env::current_exe().ok()?.metadata().ok()?;
    Some((program.len(), program.modified().ok()))
}

fn driver_path(list: &Path) -> PathBuf {
    list.with_extension("driver")
}

/// Read from a single handle so concurrent atomic replacement cannot
/// change the file between the length check and the read.
fn read_list(path: &Path) -> Vec<Recorded> {
    let Ok(file) = fs::File::open(path) else { return Vec::new() };
    let Ok(meta) = file.metadata() else { return Vec::new() };
    if !meta.is_file() || meta.len() > LIST_BYTES {
        return Vec::new();
    }
    let mut bytes = Vec::with_capacity(meta.len() as usize);
    if file.take(LIST_BYTES + 1).read_to_end(&mut bytes).is_err() || bytes.len() as u64 > LIST_BYTES {
        return Vec::new();
    }
    // Do not unlink a file another process may already have replaced.
    serde_json::from_slice::<Vec<Recorded>>(&bytes).ok().filter(|rows| rows.len() <= MOST).unwrap_or_default()
}

fn write_list(path: &Path, list: &[Arc<Recorded>]) {
    if list.len() > MOST {
        return;
    }
    write_whole(path, |file| {
        let mut out = io::BufWriter::new(&mut *file);
        let mut serializer = serde_json::Serializer::new(&mut out);
        serde::Serializer::collect_seq(&mut serializer, list.iter().map(Arc::as_ref))?;
        out.flush()?;
        drop(out);
        if file.metadata()?.len() > LIST_BYTES {
            return Err(io::Error::other("pipeline list exceeds cache limit"));
        }
        Ok(())
    });
}

/// Write `path` in one step: another run of the app finds the old file or the
/// new one, never a part.
fn write_whole(path: &Path, write: impl FnOnce(&mut fs::File) -> io::Result<()>) {
    static NEXT_WRITE: AtomicU64 = AtomicU64::new(0);
    let number = NEXT_WRITE.fetch_add(1, Ordering::Relaxed);
    let part = path.with_extension(format!("{}.{number}.part", std::process::id()));
    let Ok(mut file) = path.parent().map_or(Ok(()), fs::create_dir_all).and_then(|()| fs::File::create_new(&part)) else { return };
    let result = write(&mut file);
    drop(file);
    let written = result.and_then(|()| fs::rename(&part, path));
    if written.is_err() {
        let _ = fs::remove_file(&part);
    }
}

/// Delete our files in `folder` that nothing wrote to for a month, but for
/// those of `present`.
fn forget_old_files(folder: &Path, present: &Path) {
    let Ok(files) = fs::read_dir(folder) else { return };
    for file in files.flatten() {
        let path = file.path();
        let ours = file.file_name().to_str().is_some_and(|name| name.starts_with(PREFIX)) && path.file_stem() != present.file_stem();
        let old = || file.metadata().and_then(|data| data.modified()).is_ok_and(|at| at.elapsed().is_ok_and(|age| age > FORGET_AFTER));
        if ours && old() {
            let _ = fs::remove_file(path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rasterizer::{PipelineCache, PipelineState};

    /// A folder of its own for one test, gone with it.
    struct Folder(PathBuf);

    impl Folder {
        fn new(name: &str) -> Self {
            let folder = std::env::temp_dir().join(format!("blam-render-{name}-{}", std::process::id()));
            fs::create_dir_all(&folder).expect("a folder in the system's temporary one");
            Self(folder)
        }

        fn files(&self) -> Vec<PathBuf> {
            fs::read_dir(&self.0).expect("the test's folder").flatten().map(|file| file.path()).collect()
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn stage(text: &str) -> Arc<ShaderStage> {
        ShaderStage::wgsl("test", text, "main")
    }

    fn pass(vertex: &ShaderStage, fragment: Option<&ShaderStage>) -> (PipelineKey, PipelineDesc) {
        let key = PipelineKey {
            vertex: vertex.id(),
            fragment: fragment.map(ShaderStage::id),
            layout: VertexLayoutId(7),
            bind_layout: PipelineLayoutKey::Standard { id: StandardLayoutId(u64::MAX - 1) },
            targets: TargetSetId(9),
            state: PassState { bias: DepthBiasKey::new(-3, 1.5), ..PassState::blended(BlendKey::alpha()) },
        };
        let attribute = |format, offset, shader_location| wgpu::VertexAttribute { format, offset, shader_location };
        let desc = PipelineDesc {
            buffers: vec![
                VertexBufferDesc {
                    stride: 20,
                    step: wgpu::VertexStepMode::Vertex,
                    attributes: vec![attribute(wgpu::VertexFormat::Float32x3, 0, 0), attribute(wgpu::VertexFormat::Snorm16x4, 12, 4)],
                },
                VertexBufferDesc { stride: 4, step: wgpu::VertexStepMode::Instance, attributes: vec![attribute(wgpu::VertexFormat::Uint32, 0, 9)] },
            ],
            color_formats: vec![Some(wgpu::TextureFormat::Rgba16Float), None, Some(wgpu::TextureFormat::Rg11b10Ufloat)],
            depth_format: Some(wgpu::TextureFormat::Depth32FloatStencil8),
            sample_count: 1,
            ..PipelineDesc::default()
        };
        (key, desc)
    }

    /// A pipeline comes back from disk with its own key, buffers and formats.
    #[test]
    fn a_pipeline_comes_back_as_it_was_written() {
        let folder = Folder::new("list-round-trip");
        let (vertex, fragment) = (stage("a"), stage("b"));
        let (key, desc) = pass(&vertex, Some(&fragment));
        let recorded = Arc::new(Recorded::new(&key, &desc).expect("a mesh pass with known formats"));
        let path = folder.0.join("pipelines-test.json");
        write_list(&path, std::slice::from_ref(&recorded));
        let read = read_list(&path);
        assert_eq!(read, [(*recorded).clone()]);
        assert_eq!(read[0].key(), key);
        let again = read[0].describe().expect("every number is known");
        assert_eq!(Recorded::new(&key, &again).as_ref(), Some(&*recorded));
        assert_eq!((again.color_formats, again.depth_format), (desc.color_formats, desc.depth_format));
        assert_eq!(folder.files(), [path], "no part of a file stays behind");
    }

    /// Screen layout recipes preserve their distinct constant types.
    #[test]
    fn what_cannot_be_told_again_is_not_recorded() {
        let vertex = stage("a");
        let (key, desc) = pass(&vertex, None);
        for constants in [None, Some(wgpu::BufferBindingType::Uniform), Some(wgpu::BufferBindingType::Storage { read_only: true })] {
            let screen = PipelineKey { bind_layout: PipelineLayoutKey::FullScreen { inputs: 1, constants }, ..key.clone() };
            assert_eq!(Recorded::new(&screen, &desc).unwrap().key(), screen);
        }
        let copy = PipelineKey { bind_layout: PipelineLayoutKey::DepthCopy, ..key.clone() };
        assert_eq!(Recorded::new(&copy, &desc).unwrap().key(), copy);
        let unknown_layout = PipelineKey { bind_layout: PipelineLayoutKey::Unspecified, ..key.clone() };
        assert_eq!(Recorded::new(&unknown_layout, &desc), None);
        let unknown = PipelineDesc { color_formats: vec![Some(wgpu::TextureFormat::Bc1RgbaUnorm)], ..PipelineDesc::default() };
        assert_eq!(Recorded::new(&key, &unknown), None);
        let mut other_build = Recorded::new(&key, &desc).expect("a mesh pass with known formats");
        other_build.depth = Some(200);
        assert!(other_build.describe().is_none());
    }

    #[test]
    fn a_broken_or_oversized_list_is_a_miss_and_can_be_replaced() {
        let folder = Folder::new("list-broken");
        let path = folder.0.join("pipelines-test.json");
        assert!(read_list(&path).is_empty(), "none yet");
        fs::write(&path, b"[{\"vertex\": 1").expect("the test's own file");
        assert!(read_list(&path).is_empty());
        fs::File::create(&path).unwrap().set_len(LIST_BYTES + 1).unwrap();
        assert!(read_list(&path).is_empty());
        write_list(&path, &[]);
        assert_eq!(fs::read(&path).unwrap(), b"[]");
        write_whole(&path, |file| {
            file.write_all(b"partial")?;
            Err(io::Error::other("out of space"))
        });
        assert_eq!(fs::read(&path).unwrap(), b"[]");
        assert_eq!(folder.files(), [path]);
    }

    #[test]
    fn a_multisample_recipe_cannot_claim_a_single_sample_key() {
        let (key, mut desc) = pass(&stage("a"), None);
        let mut old = Recorded::new(&key, &desc).unwrap();
        old.samples = 4;
        assert!(old.describe().is_none());
        desc.sample_count = 4;
        assert!(Recorded::new(&key, &desc).is_none());
    }

    /// A pipeline starts with the last of its stages, once, and again after a
    /// tab that closed took it along.
    #[test]
    fn a_pipeline_starts_when_its_last_stage_is_here() {
        let (vertex, one, two) = (stage("a"), stage("b"), stage("c"));
        let mut entries = Entries::default();
        for fragment in [Some(&*one), Some(&*two), None] {
            let (key, desc) = pass(&vertex, fragment);
            assert!(entries.add(Recorded::new(&key, &desc).expect("a mesh pass with known formats")));
            assert!(!entries.add(Recorded::new(&key, &desc).expect("a mesh pass with known formats")), "known already");
        }
        let mut arrive = |stage: &Arc<ShaderStage>| entries.arrived(stage).iter().map(|start| start.key().fragment).collect::<Vec<_>>();
        assert!(arrive(&stage("not in the list")).is_empty());
        assert!(arrive(&one).is_empty());
        assert_eq!(arrive(&vertex), [Some(one.id()), None]);
        assert!(arrive(&vertex).is_empty());
        assert_eq!(arrive(&two), [Some(two.id())]);
        entries.stages.clear();
        assert_eq!(entries.arrived(&vertex).len(), 1, "the one without a fragment stage");
    }

    /// New pipelines are written at once the first time, then at intervals,
    /// and always at the end; without one nothing is.
    #[test]
    fn a_list_is_written_when_it_has_something_new() {
        let vertex = stage("a");
        let mut entries = Entries::default();
        assert!(entries.due(true).is_none());
        let (key, desc) = pass(&vertex, None);
        entries.changed = entries.add(Recorded::new(&key, &desc).expect("a mesh pass with known formats"));
        assert_eq!(entries.due(false).map(|list| list.len()), Some(1));
        assert!(entries.due(true).is_none());
        entries.changed = true;
        assert!(entries.due(false).is_none(), "written a moment ago");
        assert!(entries.due(true).is_some());
    }

    #[test]
    fn replay_variants_share_the_layout_but_check_each_recorded_id() {
        let Some(gpu) = crate::harness::device::gpu_for("replay_variants_share_the_layout_but_check_each_recorded_id") else { return };
        let folder = Folder::new("list-replay-layout");
        let list = PipelineList::open(gpu, &folder.0);
        let vertex = stage("@vertex fn main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }");
        let fragment = stage("@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }");
        let bindings = PassBindings::new(&StageReads::of(&vertex), Some(&StageReads::of(&fragment)), None);
        let layout = PassLayouts::default().get(gpu, &bindings, |_| false).expect("a layout of nothing");
        let (mut key, desc) = pass(&vertex, Some(&fragment));
        let replay = |key: &PipelineKey| {
            let recorded = Arc::new(Recorded::new(key, &desc).expect("a replayable recipe"));
            list.describe(gpu, &Start { recorded, vertex: Arc::clone(&vertex), fragment: Some(Arc::clone(&fragment)) })
        };
        key.bind_layout = PipelineLayoutKey::Standard { id: layout.id };
        assert!(replay(&key).is_some());
        assert_eq!(lock(&list.reads).len(), 2);

        lock(&list.reads).clear();
        key.state.depth_write = !key.state.depth_write;
        assert!(replay(&key).is_some());
        key.bind_layout = PipelineLayoutKey::Standard { id: StandardLayoutId(layout.id.0 ^ 1) };
        assert!(replay(&key).is_none());
        assert!(lock(&list.reads).is_empty(), "neither variant needed to reconstruct bindings");

        list.forget_stages();
        assert!(lock(&list.layouts).by_stages.is_empty());
        assert_eq!(list.replay_counts(), [0, 1]);
        drop(list.take_idle_bindings());
        assert_eq!(list.replay_counts(), [0, 0]);
        key.bind_layout = PipelineLayoutKey::Standard { id: layout.id };
        assert!(replay(&key).is_some(), "idle retirement must not invalidate the layout ID");
        assert_eq!(list.replay_counts(), [2, 1]);
    }

    #[test]
    fn fullscreen_pipeline_replays_when_the_fragment_arrives() {
        let Some(gpu) = crate::harness::device::gpu_for("fullscreen_pipeline_replays_when_the_fragment_arrives") else { return };
        let folder = Folder::new("list-fullscreen");
        let vertex = ShaderStage::wgsl("full screen", crate::rasterizer::rasterizer_wgsl::SCREEN_TRIANGLE_WGSL, "vs_screen");
        let fragment = stage("
            @group(0) @binding(0) var picture: texture_2d<f32>;
            @group(0) @binding(1) var<uniform> tint: vec4<f32>;
            @fragment fn main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
                return textureLoad(picture, vec2<i32>(uv), 0) * tint;
            }");
        let key = PipelineKey {
            vertex: vertex.id(), fragment: Some(fragment.id()), layout: VertexLayoutId(0),
            bind_layout: PipelineLayoutKey::FullScreen { inputs: 1, constants: Some(wgpu::BufferBindingType::Uniform) },
            targets: TargetSetId(0), state: PassState::default(),
        };
        let layout = crate::render::render_screen_stages::replay_layout(gpu, &key).unwrap();
        let desc = PipelineDesc {
            vertex: Arc::clone(&vertex), fragment: Some(Arc::clone(&fragment)),
            bind_group_layouts: vec![Some(layout)], color_formats: vec![Some(wgpu::TextureFormat::Rgba8Unorm)],
            ..PipelineDesc::default()
        };
        let first = PipelineCache::new(gpu, 1);
        first.keep_list_in(&folder.0);
        let built = first.get_blocking(&key, move || desc);
        assert!(matches!(built, PipelineState::Ready(_)), "{built:?}");
        drop(first);
        let second = PipelineCache::new(gpu, 1);
        second.keep_list_in(&folder.0);
        second.stage_arrived(&vertex);
        assert!(second.peek(&key).is_none());
        second.stage_arrived(&fragment);
        second.wait_idle();
        assert!(matches!(second.peek(&key), Some(PipelineState::Ready(_))));
    }

    /// Two runs on one device: what the first drew with, the second builds
    /// when the stage arrives. No view waits for it before it asks, and then
    /// it is there without a build of its own. A pipeline whose layout does
    /// not come out of its stage is left to the draw.
    #[test]
    fn a_second_run_builds_what_the_first_drew_with() {
        let Some(gpu) = crate::harness::device::gpu_for("a_second_run_builds_what_the_first_drew_with") else { return };
        let folder = Folder::new("list-two-runs");
        let vertex = stage("@vertex fn main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }");
        let bindings = PassBindings::new(&StageReads::of(&vertex), None, None);
        let layout = PassLayouts::default().get(gpu, &bindings, |_| false).expect("a layout of nothing");
        let key = |id| PipelineKey {
            vertex: vertex.id(),
            fragment: None,
            layout: VertexLayoutId(0),
            bind_layout: PipelineLayoutKey::Standard { id },
            targets: TargetSetId(0),
            state: PassState::depth_only(),
        };
        let (known, otherwise) = (key(layout.id), key(StandardLayoutId(layout.id.0 ^ 1)));
        let desc = {
            let vertex = Arc::clone(&vertex);
            move || PipelineDesc { vertex, depth_format: Some(wgpu::TextureFormat::Depth32Float), ..PipelineDesc::default() }
        };

        let first = PipelineCache::new(gpu, 1);
        first.keep_list_in(&folder.0);
        first.stage_arrived(&vertex);
        assert_eq!(first.len(), 0, "no run before it");
        for key in [&known, &otherwise] {
            assert!(matches!(first.get_blocking(key, desc.clone()), PipelineState::Ready(_)));
        }
        drop(first);

        let second = PipelineCache::new(gpu, 1);
        second.keep_list_in(&folder.0);
        second.stage_arrived(&vertex);
        second.wait_idle();
        assert_eq!(second.len(), 1);
        assert!(second.peek(&otherwise).is_none());
        let asked = second.get_or_request(&known, || panic!("it is built already"));
        assert!(matches!(asked, PipelineState::Ready(_)), "{asked:?}");

        // Force a live request to join the replay of a recipe whose layout
        // cannot be reconstructed. The request's own descriptor must still build.
        drop(second);
        let third = PipelineCache::new(gpu, 1);
        third.keep_list_in(&folder.0);
        let (started, wait_for_start) = std::sync::mpsc::channel();
        let (release, wait_for_release) = std::sync::mpsc::channel();
        let hold = PipelineKey { bind_layout: PipelineLayoutKey::Unspecified, ..known };
        let _ = third.get_or_request(&hold, move || {
            started.send(()).expect("the test is waiting for the worker");
            wait_for_release.recv().expect("the test released the worker");
            PipelineDesc::default()
        });
        wait_for_start.recv().expect("the worker took the first request");
        third.stage_arrived(&vertex);
        let pending = third.get_or_request(&otherwise, desc);
        release.send(()).expect("the worker is waiting for the test");
        assert!(matches!(pending, PipelineState::Pending));
        third.wait_idle();
        assert!(matches!(third.peek(&otherwise), Some(PipelineState::Ready(_))));
    }
}
