//! Textures by tag and image, under the budget. A texture evicted and then
//! needed again is loaded again from its source. Owned by B-2.

use std::collections::HashMap;
use std::sync::Arc;

use blam_tags::bitmap::{BitmapFormat, SubresourceOrder};

use crate::cache::cache_budget::LruStore;
use crate::cache::cache_budget::Owners;
use crate::rasterizer::Gpu;
use crate::rasterizer::GpuTexture;
use crate::rasterizer::TextureKind;
use crate::rasterizer::TextureUpload;
use crate::rasterizer::upload_texture;
use crate::rasterizer::rasterizer_textures::upload_raw;
use crate::render_methods::render_method_submit::MaterialTexture;

/// A texture: a bitmap tag and its image index, and the tags it was read
/// from (`scope`): one cache serves every kit open, and two kits have tags
/// of one path (Halo 3 and ODST, a kit and its mod, two games' `shaders\`
/// and `effects\`) whose pixels differ.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TextureKey {
    pub tag: Arc<str>,
    pub image: u32,
    /// A hash of the tags root the path is read under; 0 for a key that is
    /// not a path (an address, a constant), which no two kits share.
    pub scope: u64,
}

impl TextureKey {
    pub fn new(tag: &str, image: u32) -> Self {
        Self { tag: Arc::from(tag), image, scope: 0 }
    }

    /// Image `image` of the tag `tag` read from the tags under `root`.
    pub fn in_source(root: &std::path::Path, tag: &str, image: u32) -> Self {
        use std::hash::{Hash as _, Hasher as _};
        let mut hasher = std::hash::DefaultHasher::new();
        root.hash(&mut hasher);
        Self { tag: Arc::from(tag), image, scope: hasher.finish() | 1 }
    }
}

/// A texture's pixels as loaded.
pub enum OwnedTexture {
    /// A bitmap image as stored ([`upload_texture`]).
    Bitmap {
        format: BitmapFormat,
        kind: TextureKind,
        width: u32,
        height: u32,
        mips: u32,
        srgb: bool,
        order: SubresourceOrder,
        bytes: Vec<u8>,
    },
    /// Bytes already in a wgpu format (`upload_raw`).
    Raw {
        format: wgpu::TextureFormat,
        kind: TextureKind,
        width: u32,
        height: u32,
        mips: u32,
        order: SubresourceOrder,
        bytes: Vec<u8>,
    },
}

/// Where a texture's pixels come from, whenever the cache needs them.
pub trait TextureSource: Send + Sync {
    fn load(&self) -> Result<OwnedTexture, String>;

    /// What the texture is, for a report that names it (a game bitmap's
    /// tag path and image); `None` where its key says it already.
    fn describe(&self) -> Option<String> {
        None
    }
}

/// What [`TextureCache::get_or_upload_noting`] bound in place of the whole
/// texture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BindNote {
    pub text: String,
    /// The game binds the same: a texture array's layer 0 read through a 2D
    /// declaration (MCC binds the array's one `TEXTURE2DARRAY` view, first
    /// slice 0, to the shader's `texture2D`), not a failure to report.
    pub as_the_game: bool,
}

/// A texture's bytes on the GPU: every level of every layer.
pub fn texture_bytes(texture: &GpuTexture) -> u64 {
    let format = texture.format;
    let (bw, bh) = format.block_dimensions();
    let block = u64::from(format.block_copy_size(None).unwrap_or(4));
    let [width, height, layers] = texture.size;
    (0..texture.mips.max(1))
        .map(|level| {
            let w = (width >> level).max(1).div_ceil(bw);
            let h = (height >> level).max(1).div_ceil(bh);
            u64::from(w) * u64::from(h) * block
        })
        .sum::<u64>()
        * u64::from(layers.max(1))
}

/// A texture on the GPU, with its shape and the source it was loaded from.
///
/// The source is held while the texture is cached: many keys name a
/// decoded image by its address (`<halo2 image {address}>`, `<ce image
/// ..>`, `<fx image ..>`), and once that image is freed (a level or BSP
/// unloaded) another image can be made at the same address. Holding the
/// source keeps the address taken, so a key never names two images while
/// it is cached; evicted, the source goes with it.
pub struct CachedTexture {
    pub texture: Arc<GpuTexture>,
    pub kind: TextureKind,
    sample_types: SampleTypes,
    _source: Arc<dyn TextureSource>,
}

/// The only feature that affects how these bindings sample a format is
/// FLOAT32_FILTERABLE. Keep both answers so the lookup uses the caller's
/// feature set, even when it differs from the one used at upload.
type SampleTypes = [Option<wgpu::TextureSampleType>; 2];
type ShapedTexture = (Arc<GpuTexture>, TextureKind, SampleTypes);

fn sample_types(format: wgpu::TextureFormat) -> SampleTypes {
    [wgpu::Features::empty(), wgpu::Features::FLOAT32_FILTERABLE].map(|features| format.sample_type(None, Some(features)))
}

impl CachedTexture {
    fn shaped(&self) -> ShapedTexture {
        (self.texture.clone(), self.kind, self.sample_types)
    }
}

/// Why `TextureCache::get_or_upload_as` gives no texture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Refusal {
    /// It could not be made (the reason is in [`TextureCache::failed`]).
    Failed,
    /// It was made, but a binding of this kind cannot hold it (its shape or
    /// its format's sample type is another): why.
    Mismatch(String),
    /// It is being decoded on a worker ([`TextureCache::decode_on_workers`]):
    /// the draw waits for it, as it waits for a pipeline being built.
    Pending,
}

/// A decode asked for and not yet uploaded.
struct DecodeJob {
    key: TextureKey,
    generation: u64,
    source: Arc<dyn TextureSource>,
}

type Decoded = (DecodeJob, Result<OwnedTexture, String>);

struct PendingDecode {
    generation: u64,
    owners: Owners,
}

/// Decodes textures on worker threads (LOAD-PERF H): a level's first frame
/// and every view that reveals new surfaces decoded each texture on the UI
/// thread, all at once (z11_valhalla's first frame stalled 1.3 s).
struct Decoder {
    jobs: Arc<(std::sync::Mutex<DecodeJobs>, std::sync::Condvar)>,
    /// The bitmap tags this run of decodes has read (TAG-LOAD W1): shared by
    /// the workers until the queue runs dry.
    #[cfg_attr(not(any(test, feature = "test-support")), allow(dead_code, reason = "read only by the test-support `burst_tag_reads`; the workers hold their own clones"))]
    burst: Arc<crate::cache::texture_cache_burst_tags::BurstTags>,
    done: Arc<std::sync::Mutex<Vec<Decoded>>>,
    repaint: Option<crate::rasterizer::rasterizer_states::DoneHook>,
    workers: Vec<std::thread::JoinHandle<()>>,
}

#[derive(Default)]
struct DecodeJobs {
    queue: std::collections::VecDeque<DecodeJob>,
    closed: bool,
    /// Workers decoding now.
    busy: usize,
}

impl Decoder {
    fn new(threads: usize, hook: Option<&crate::rasterizer::rasterizer_states::DoneHook>, host: Option<crate::host::Host>) -> Self {
        let jobs: Arc<(std::sync::Mutex<DecodeJobs>, std::sync::Condvar)> = Arc::default();
        let done: Arc<std::sync::Mutex<Vec<Decoded>>> = Arc::default();
        let burst = Arc::new(crate::cache::texture_cache_burst_tags::BurstTags::reading_through(host));
        let workers = (0..threads.max(1))
            .map(|n| {
                let (jobs, done, hook, burst) = (Arc::clone(&jobs), Arc::clone(&done), hook.cloned(), Arc::clone(&burst));
                std::thread::Builder::new()
                    .name(format!("texture decoder {n}"))
                    .spawn(move || {
                        loop {
                            let job = {
                                let (lock, work) = &*jobs;
                                let mut held = lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                                loop {
                                    if held.closed {
                                        return;
                                    }
                                    if let Some(job) = held.queue.pop_front() {
                                        held.busy += 1;
                                        break job;
                                    }
                                    // Nothing queued and nothing decoding: the
                                    // burst is over, and the tags it read go.
                                    if held.busy == 0 {
                                        burst.clear();
                                    }
                                    held = work.wait(held).unwrap_or_else(std::sync::PoisonError::into_inner);
                                }
                            };
                            let loaded = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| crate::cache::texture_cache_burst_tags::within(&burst, || job.source.load())))
                                .unwrap_or_else(|_| Err("the texture's decode panicked".to_owned()));
                            done.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push((job, loaded));
                            jobs.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner).busy -= 1;
                            if let Some(hook) = &hook {
                                hook();
                            }
                        }
                    })
                    .expect("a texture decoder thread")
            })
            .collect();
        Self { jobs, burst, done, repaint: hook.cloned(), workers }
    }

    fn ask(&self, job: DecodeJob) {
        let (lock, work) = &*self.jobs;
        lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner).queue.push_back(job);
        work.notify_one();
    }

    /// Take `keys`' decodes off the queue (and any already done): a closed
    /// tab's, which nothing will draw. One a worker is decoding finishes,
    /// and [`TextureCache::upload_decoded`] drops it.
    fn cancel(&self, keys: &std::collections::HashSet<TextureKey>) {
        let (lock, _) = &*self.jobs;
        lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner).queue.retain(|job| !keys.contains(&job.key));
        self.done.lock().unwrap_or_else(std::sync::PoisonError::into_inner).retain(|(job, _)| !keys.contains(&job.key));
    }

}

impl Drop for Decoder {
    fn drop(&mut self) {
        let (lock, work) = &*self.jobs;
        lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner).closed = true;
        work.notify_all();
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

/// The most decoded bytes [`TextureCache::upload_decoded`] uploads in one
/// frame, past the first texture: a view that needs a level's worth of
/// textures fills in over a few frames instead of stalling one.
pub const UPLOAD_BYTES_PER_FRAME: u64 = 96 << 20;

/// How many texture decoders the app runs: half the machine's threads,
/// 3 to 6 (POP-IN). A view is shown only once every texture it can draw is
/// decoded, so decoding is most of the wait on a level with many textures
/// (Halo 2's 03a_oldmombasa: 950 for every cluster).
pub fn app_decoders() -> usize {
    std::thread::available_parallelism().map_or(3, |n| n.get() / 2).clamp(3, 6)
}

/// Whether a texture of shape `kind` binds where `declared` is declared.
pub fn fits(kind: TextureKind, declared: blam_shade::interface::TextureKind) -> bool {
    use blam_shade::interface::TextureKind as Declared;
    matches!(
        (kind, declared),
        (TextureKind::D2, Declared::D2) | (TextureKind::D2Array(_), Declared::D2Array) | (TextureKind::Cube, Declared::Cube) | (TextureKind::D3(_), Declared::D3)
    )
}

/// Textures on the GPU.
#[derive(Default)]
pub struct TextureCache {
    pub store: LruStore<TextureKey, CachedTexture>,
    /// Why a texture could not be made; not tried again.
    pub failed: HashMap<TextureKey, String>,
    /// The sources of [`Self::failed`], held for the reason
    /// [`CachedTexture`] holds its own (a failure must not outlive its
    /// image's address and refuse another image made there).
    failed_sources: HashMap<TextureKey, Arc<dyn TextureSource>>,
    /// The tabs that asked for each of [`Self::failed`].
    failed_owners: HashMap<TextureKey, Owners>,
    /// The tab drawing now (`ResourceCaches::set_owner`).
    owner: Option<u64>,
    /// Uploads made, re-uploads after an eviction included.
    pub uploads: u64,
    /// Pending images provisionally request a filterable pipeline. Only a
    /// non-filterable upload can require a second layout for that draw.
    pub(crate) unfilterable_uploads: u64,
    white: Option<Arc<GpuTexture>>,
    /// 1×1 white stand-ins of the other kinds: array, cube, volume.
    whites: HashMap<blam_shade::interface::TextureKind, Arc<GpuTexture>>,
    /// 1×1 stand-ins of zero, one per binding kind: what a texture of
    /// another shape than its binding reads ([`Self::zero_of`]).
    zeros: HashMap<blam_shade::interface::TextureKind, Arc<GpuTexture>>,
    /// Decodes on workers when set ([`Self::decode_on_workers`]); else each
    /// texture decodes where it is first asked for.
    decoder: Option<Decoder>,
    /// Textures asked of the decoder and not yet uploaded, and the tabs
    /// that asked: a decode only closed tabs asked for is cancelled.
    pending: HashMap<TextureKey, PendingDecode>,
    /// Distinguishes a cancelled decode from a later request for the same key.
    decode_generation: u64,
    /// Decoded textures waiting for a frame's upload budget.
    decoded: std::collections::VecDeque<Decoded>,
    /// With no decoder, the bitmap tags this frame's loads have read
    /// (TAG-LOAD W1), let go at the next frame's start.
    burst: Arc<crate::cache::texture_cache_burst_tags::BurstTags>,
    /// Layer 0 of an array or cube bound where a 2D texture is declared
    /// ([`Self::get_or_upload_noting`]), by key, with the texture it views.
    layer_views: HashMap<TextureKey, (Arc<GpuTexture>, Arc<GpuTexture>)>,
}

impl TextureCache {
    /// Decode textures on `threads` workers from now on, `hook` called as
    /// each finishes and when decoded uploads spill into the next frame
    /// (the app asks egui for a repaint): a texture not yet
    /// decoded is [`Refusal::Pending`], and its draw waits. Decoded
    /// textures upload at the start of a frame ([`Self::upload_decoded`]).
    pub fn decode_on_workers(&mut self, threads: usize, hook: Option<&crate::rasterizer::rasterizer_states::DoneHook>) {
        self.decoder = Some(Decoder::new(threads, hook, self.burst.host().cloned()));
    }

    /// Read the bitmap tags of this cache's texture loads through `host`'s
    /// shared read ([`crate::host::RenderHost::read_shared_tag`]) rather
    /// than each source's backend: the app passes its own, as it passes it
    /// to its loads. Call before [`Self::decode_on_workers`], whose workers
    /// take the host this cache has then.
    pub fn read_tags_through(&mut self, host: crate::host::Host) {
        self.burst = Arc::new(crate::cache::texture_cache_burst_tags::BurstTags::reading_through(Some(host)));
    }

    /// Textures being decoded or waiting for their upload.
    pub fn pending(&self) -> usize {
        self.pending.len()
    }

    /// [`Self::pending`], of what the tab drawing now asked for
    /// ([`Self::set_owner`]); every tab's when none is drawing.
    pub fn pending_here(&self) -> usize {
        let Some(owner) = self.owner else { return self.pending() };
        self.pending.values().filter(|request| request.owners.has(owner)).count()
    }

    /// Bitmap tags read for texture loads through this cache's bursts
    /// (TAG-LOAD W1): the decoder's, else this cache's own.
    #[cfg(any(test, feature = "test-support"))]
    pub fn burst_tag_reads(&self) -> usize {
        self.decoder.as_ref().map_or(&self.burst, |decoder| &decoder.burst).reads()
    }

    /// Note what is asked for from now on as `owner`'s (a tab's token;
    /// `None`: no tab's, kept).
    pub fn set_owner(&mut self, owner: Option<u64>) {
        self.owner = owner;
        self.store.set_owner(owner);
    }

    /// Let go of what only `owner` (a closed tab) asked for: its textures,
    /// its failures (and the sources they hold) and its decodes not yet
    /// uploaded, those still queued never started. How many textures went.
    pub fn release(&mut self, owner: u64) -> u64 {
        let evicted = self.store.release(owner);
        let failed: Vec<TextureKey> = self.failed_owners.iter_mut().filter_map(|(key, owners)| owners.release(owner).then(|| key.clone())).collect();
        for key in &failed {
            self.failed.remove(key);
            self.failed_sources.remove(key);
            self.failed_owners.remove(key);
        }
        let cancelled: std::collections::HashSet<TextureKey> =
            self.pending.iter_mut().filter_map(|(key, request)| request.owners.release(owner).then(|| key.clone())).collect();
        if !cancelled.is_empty() {
            self.pending.retain(|key, _| !cancelled.contains(key));
            self.decoded.retain(|(job, _)| !cancelled.contains(&job.key));
            if let Some(decoder) = &self.decoder {
                decoder.cancel(&cancelled);
            }
        }
        evicted
    }

    /// Upload what the workers have decoded: at least one texture, then
    /// until `budget` bytes of decoded texels have gone up this frame (the
    /// rest wait for the next).
    pub fn upload_decoded(&mut self, gpu: &Gpu, budget: u64) {
        let Some(decoder) = &self.decoder else {
            // A frame starts: the last frame's loads are done with their tags.
            self.burst.clear();
            return;
        };
        self.decoded.extend(decoder.done.lock().unwrap_or_else(std::sync::PoisonError::into_inner).drain(..));
        let mut sent = 0u64;
        while sent < budget.max(1) {
            let Some(((job, loaded), owners)) = self.next_decoded() else { break };
            sent += loaded.as_ref().map_or(0, |owned| match owned {
                OwnedTexture::Bitmap { bytes, .. } | OwnedTexture::Raw { bytes, .. } => bytes.len() as u64,
            });
            // Kept, or its failure kept: the next ask answers either way;
            // either is the asking tabs'.
            let _ = self.keep(gpu, job.key, job.source, loaded, owners);
        }
        // A paused viewport may have consumed the last worker notification
        // while still holding the previous picture. Continue only while
        // decoded textures are ready to upload.
        if !self.decoded.is_empty() && let Some(repaint) = self.decoder.as_ref().and_then(|d| d.repaint.as_ref()) {
            repaint();
        }
    }

    fn next_decoded(&mut self) -> Option<(Decoded, Owners)> {
        while let Some(decoded) = self.decoded.pop_front() {
            let job = &decoded.0;
            // Its tab may have closed and the same key been requested again
            // while the worker was decoding. Only consume its own request.
            if let std::collections::hash_map::Entry::Occupied(request) = self.pending.entry(job.key.clone())
                && request.get().generation == job.generation
            {
                return Some((decoded, request.remove().owners));
            }
        }
        None
    }

    /// Get the resident texture or upload it, with the metadata needed for binding.
    fn get_or_upload_shaped(&mut self, gpu: &Gpu, texture: &MaterialTexture) -> Result<ShapedTexture, Refusal> {
        if let Some(found) = self.store.get(&texture.key) {
            return Ok(found.shaped());
        }
        self.upload_missing(gpu, texture)
    }

    #[cold]
    fn upload_missing(&mut self, gpu: &Gpu, texture: &MaterialTexture) -> Result<ShapedTexture, Refusal> {
        if self.failed.contains_key(&texture.key) {
            self.failed_owners.entry(texture.key.clone()).or_default().note(self.owner);
            return Err(Refusal::Failed);
        }
        if let Some(decoder) = &self.decoder {
            match self.pending.get_mut(&texture.key) {
                Some(request) => request.owners.note(self.owner),
                None => {
                    self.decode_generation = self.decode_generation.checked_add(1).expect("texture decode generations exhausted");
                    let generation = self.decode_generation;
                    let mut owners = Owners::default();
                    owners.note(self.owner);
                    self.pending.insert(texture.key.clone(), PendingDecode { generation, owners });
                    decoder.ask(DecodeJob { key: texture.key.clone(), generation, source: texture.source.clone() });
                }
            }
            return Err(Refusal::Pending);
        }
        let loaded = crate::cache::texture_cache_burst_tags::within(&self.burst, || texture.source.load());
        let mut owners = Owners::default();
        owners.note(self.owner);
        self.keep(gpu, texture.key.clone(), texture.source.clone(), loaded, owners).map(CachedTexture::shaped)
    }

    /// `loaded` (`key`'s pixels from `source`) uploaded and kept, or its
    /// failure kept, either as `owners`' (the tabs that asked for it, not
    /// the tab drawing when a worker's decode lands).
    fn keep(&mut self, gpu: &Gpu, key: TextureKey, source: Arc<dyn TextureSource>, loaded: Result<OwnedTexture, String>, owners: Owners) -> Result<&CachedTexture, Refusal> {
        let made = loaded.and_then(|owned| {
            let kind = match &owned {
                OwnedTexture::Bitmap { kind, .. } | OwnedTexture::Raw { kind, .. } => *kind,
            };
            upload(gpu, &owned).map(|made| (made, kind)).map_err(|error| error.to_string())
        });
        match made {
            Ok((made, kind)) => {
                self.uploads += 1;
                let bytes = texture_bytes(&made);
                let sample_types = sample_types(made.format);
                if sample_types[usize::from(gpu.has(wgpu::Features::FLOAT32_FILTERABLE))]
                    == Some(wgpu::TextureSampleType::Float { filterable: false })
                {
                    self.unfilterable_uploads += 1;
                }
                let cached = CachedTexture { texture: Arc::new(made), kind, sample_types, _source: source };
                Ok(self.store.insert_owned(key, cached, bytes, owners))
            }
            Err(why) => {
                self.failed.insert(key.clone(), why);
                self.failed_owners.insert(key.clone(), owners);
                self.failed_sources.insert(key, source);
                Err(Refusal::Failed)
            }
        }
    }

    /// `texture` on the GPU for a binding declared `declared`, and whether
    /// it can be filtered: refused where it cannot be made, or where its
    /// shape (a cube on a 2D binding, ...) or its format's sample type (an
    /// integer or depth format) is not what a float binding of that kind
    /// holds. A bind group made with it would be invalid.
    #[cfg(any(test, feature = "test-support"))]
    pub fn get_or_upload_as(
        &mut self,
        gpu: &Gpu,
        texture: &MaterialTexture,
        declared: blam_shade::interface::TextureKind,
    ) -> Result<(Arc<GpuTexture>, bool), Refusal> {
        self.get_or_upload_noting(gpu, texture, declared).map(|(made, filterable, _)| (made, filterable))
    }

    /// [`Self::get_or_upload_noting`], loaded here rather than on a worker:
    /// for a HUD, whose bitmaps and text are made again as it is edited, and
    /// which would blink out for the frames a worker took.
    pub fn get_or_upload_now(
        &mut self,
        gpu: &Gpu,
        texture: &MaterialTexture,
        declared: blam_shade::interface::TextureKind,
    ) -> Result<(Arc<GpuTexture>, bool, Option<BindNote>), Refusal> {
        let decoder = self.decoder.take();
        let made = self.get_or_upload_noting(gpu, texture, declared);
        self.decoder = decoder;
        made
    }

    /// `Self::get_or_upload_as`, with a note of what the binding was
    /// given in place of the whole texture. A texture array or cube bound
    /// where a 2D texture is declared binds its layer 0 (a cube's face +X)
    /// as a 2D view. For an array that is the game's binding
    /// ([`BindNote::as_the_game`]): Halo 4 MCC makes one shader resource
    /// view of an array bitmap, `D3D11_SRV_DIMENSION_TEXTURE2DARRAY` from
    /// slice 0 over every slice (`rasterizer_d3d_allocations.cpp`'s array
    /// texture creation, `halo4_tag_test` 0x1408D2B30), and binds it to
    /// whatever the shader declares, so a `texture2D` (`DECLARE_SAMPLER`,
    /// `texture_sampler_2d` under DX 11) reads its first slice: Valhalla's
    /// launch pad streams (`launchpad_tech_streams_02/03.particle`) give
    /// the 4-layer Palettized Texture Array `light_streaks_02` to
    /// `particle_scrolling_with_alpha_map`'s 2D `basemap`, which
    /// `sample2DGamma` reads with a 2D texcoord, no layer. A cube's face 0
    /// for a 2D slot (Halo 3's `BitmapSource` alike) stays reported. Any
    /// other shape (a 2D texture on a cube binding, a volume on a 2D one,
    /// ...) binds the zero stand-in of the binding's kind
    /// ([`Self::zero_of`]), noted.
    pub fn get_or_upload_noting(
        &mut self,
        gpu: &Gpu,
        texture: &MaterialTexture,
        declared: blam_shade::interface::TextureKind,
    ) -> Result<(Arc<GpuTexture>, bool, Option<BindNote>), Refusal> {
        let (made, kind, sample_types) = self.get_or_upload_shaped(gpu, texture)?;
        let name = || match texture.source.describe() {
            Some(what) => format!("texture {what} ({} #{})", texture.key.tag, texture.key.image),
            None => format!("texture {} #{}", texture.key.tag, texture.key.image),
        };
        let (made, note, samples) = if fits(kind, declared) {
            (made, None, Some(sample_types))
        } else if declared == blam_shade::interface::TextureKind::D2 && matches!(kind, TextureKind::D2Array(_) | TextureKind::Cube) {
            let view = self.layer_view(&texture.key, &made);
            let text = format!("{} is a {kind:?} texture; its binding samples a D2: its layer 0 is bound as a 2D view", name());
            (view, Some(BindNote { text, as_the_game: matches!(kind, TextureKind::D2Array(_)) }), Some(sample_types))
        } else {
            let why = format!("{} is a {kind:?} texture; its binding samples a {declared:?}", name());
            match self.zero_of(gpu, declared) {
                Some(zero) => (zero, Some(BindNote { text: format!("{why}: it reads zero"), as_the_game: false }), None),
                None => return Err(Refusal::Mismatch(why)),
            }
        };
        let float32_filterable = gpu.has(wgpu::Features::FLOAT32_FILTERABLE);
        let sample_type = match samples {
            Some(samples) if !crate::render::render::frame_caches_off("campaign_texture") => samples[usize::from(float32_filterable)],
            _ => {
                let features = if float32_filterable { wgpu::Features::FLOAT32_FILTERABLE } else { wgpu::Features::empty() };
                made.format.sample_type(None, Some(features))
            }
        };
        match sample_type {
            Some(wgpu::TextureSampleType::Float { filterable }) => Ok((made, filterable, note)),
            other => Err(Refusal::Mismatch(format!("{} is {:?} (samples as {other:?}); its binding samples floats", name(), made.format))),
        }
    }

    /// `made`'s layer 0 as a 2D view, kept while `made` is what `key` holds.
    fn layer_view(&mut self, key: &TextureKey, made: &Arc<GpuTexture>) -> Arc<GpuTexture> {
        if let Some((of, view)) = self.layer_views.get(key)
            && Arc::ptr_eq(of, made)
        {
            return view.clone();
        }
        if self.layer_views.len() >= 64 {
            self.layer_views.clear();
        }
        let view = made.texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("layer 0 as 2D"),
            format: Some(made.format),
            dimension: Some(wgpu::TextureViewDimension::D2),
            base_array_layer: 0,
            array_layer_count: Some(1),
            ..Default::default()
        });
        let layer = Arc::new(GpuTexture { texture: made.texture.clone(), view, format: made.format, size: [made.size[0], made.size[1], 1], mips: made.mips });
        self.layer_views.insert(key.clone(), (made.clone(), layer.clone()));
        layer
    }

    /// A 1×1 opaque white texture: what a missing texture samples. Outside
    /// the budget.
    pub fn white(&mut self, gpu: &Gpu) -> Option<Arc<GpuTexture>> {
        if self.white.is_none() {
            self.white = upload_raw(
                gpu,
                wgpu::TextureFormat::Rgba8Unorm,
                TextureKind::D2,
                1,
                1,
                1,
                SubresourceOrder::ChainMajor,
                &[255; 4],
            )
            .ok()
            .map(Arc::new);
        }
        self.white.clone()
    }

    /// A 1×1 texture of zero (black, alpha 0) of the kind a binding
    /// declares: what a texture of another shape than its binding reads.
    /// MCC binds such a texture's view unchanged (`render_method_submit_
    /// set_texture` → `c_rasterizer::set_sampler_texture`, no kind check, no
    /// default: halo3.dll 0x18028827C, atlas_tag_test 0x14090DF20); D3D11
    /// gives a view of another dimension than the shader declares no result
    /// (the debug layer calls it invalid), read here as an empty slot reads,
    /// 0 in every component \[inferred\]. The one exception, an array or cube
    /// on a 2D binding, binds its layer 0 ([`Self::get_or_upload_noting`]).
    /// Same rule as `games::halo3::level_frame::MISMATCH_RGBA`. Outside the
    /// budget.
    pub fn zero_of(&mut self, gpu: &Gpu, kind: blam_shade::interface::TextureKind) -> Option<Arc<GpuTexture>> {
        if let Some(found) = self.zeros.get(&kind) {
            return Some(found.clone());
        }
        let shape = crate::render::views::render_player_view::texture_kind(kind);
        let bytes = vec![0; 4 * shape.layers() as usize];
        let made = upload_raw(gpu, wgpu::TextureFormat::Rgba8Unorm, shape, 1, 1, 1, SubresourceOrder::ChainMajor, &bytes).ok().map(Arc::new)?;
        self.zeros.insert(kind, made.clone());
        Some(made)
    }

    /// A 1×1 opaque white texture of the kind a binding declares: what a
    /// missing texture samples (a 2D stand-in on a cube, array or volume
    /// binding fails bind group validation). Outside the budget.
    pub fn white_of(&mut self, gpu: &Gpu, kind: blam_shade::interface::TextureKind) -> Option<Arc<GpuTexture>> {
        use blam_shade::interface::TextureKind as Declared;
        let shape = match kind {
            Declared::D2 => return self.white(gpu),
            Declared::D2Array => TextureKind::D2Array(1),
            Declared::Cube => TextureKind::Cube,
            Declared::D3 => TextureKind::D3(1),
        };
        if let Some(found) = self.whites.get(&kind) {
            return Some(found.clone());
        }
        let bytes = vec![255; 4 * shape.layers() as usize];
        let made = upload_raw(gpu, wgpu::TextureFormat::Rgba8Unorm, shape, 1, 1, 1, SubresourceOrder::ChainMajor, &bytes).ok().map(Arc::new)?;
        self.whites.insert(kind, made.clone());
        Some(made)
    }
}

fn upload(gpu: &Gpu, owned: &OwnedTexture) -> Result<GpuTexture, crate::rasterizer::UploadError> {
    match owned {
        OwnedTexture::Bitmap { format, kind, width, height, mips, srgb, order, bytes } => upload_texture(
            gpu,
            &TextureUpload {
                format: *format,
                kind: *kind,
                width: *width,
                height: *height,
                mips: *mips,
                srgb: *srgb,
                order: *order,
                bytes,
            },
        ),
        OwnedTexture::Raw { format, kind, width, height, mips, order, bytes } => {
            upload_raw(gpu, *format, *kind, *width, *height, *mips, *order, bytes)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rasterizer::SamplerState;
    use blam_shade::interface::TextureKind as Declared;

    /// A 4 × 4 texture of one shape from shared pixels, as a decoded image
    /// is shared: its key names the pixels by their address.
    struct Shared {
        pixels: Arc<Vec<u8>>,
        kind: TextureKind,
    }

    impl TextureSource for Shared {
        fn load(&self) -> Result<OwnedTexture, String> {
            let bytes = self.pixels.repeat(self.kind.layers() as usize);
            Ok(OwnedTexture::Raw { format: wgpu::TextureFormat::Rgba8Unorm, kind: self.kind, width: 4, height: 4, mips: 1, order: SubresourceOrder::ChainMajor, bytes })
        }
    }

    fn by_address(pixels: &Arc<Vec<u8>>, kind: TextureKind) -> MaterialTexture {
        MaterialTexture {
            key: TextureKey::new(&format!("<test image {:x}>", Arc::as_ptr(pixels) as usize), 0),
            sampler: SamplerState::wrap(),
            source: Arc::new(Shared { pixels: pixels.clone(), kind }),
        }
    }

    /// A texture keyed by its pixels' address keeps them alive while it is
    /// cached, so no other image can be made at that address and take its
    /// key (a BSP switch did, binding a cube where a 2D image was declared);
    /// evicted, it lets them go. The control: the pixels go with their last
    /// holder outside the cache once the entry is evicted.
    #[test]
    fn a_cached_texture_holds_the_address_its_key_names() {
        let Ok(gpu) = Gpu::windowless() else {
            println!("SKIPPED: no windowless adapter");
            return;
        };
        let mut cache = TextureCache::default();
        let pixels = Arc::new(vec![200u8; 4 * 4 * 4]);
        let texture = by_address(&pixels, TextureKind::D2);
        let weak = Arc::downgrade(&pixels);
        assert!(cache.get_or_upload_as(&gpu, &texture, Declared::D2).is_ok());
        drop((texture, pixels));
        assert!(weak.upgrade().is_some(), "cached: the address stays taken");
        cache.store.begin_frame();
        assert_eq!(cache.store.trim(0), 1, "unused this frame: evicted");
        assert!(weak.upgrade().is_none(), "evicted: the pixels are freed");
    }

    #[test]
    fn cached_float32_sample_types_keep_both_feature_cases() {
        use wgpu::TextureSampleType::Float;
        assert_eq!(sample_types(wgpu::TextureFormat::R32Float), [Some(Float { filterable: false }), Some(Float { filterable: true })]);
        assert_eq!(sample_types(wgpu::TextureFormat::Rgba8Unorm), [Some(Float { filterable: true }); 2]);
        assert_eq!(sample_types(wgpu::TextureFormat::Rgba8Uint), [Some(wgpu::TextureSampleType::Uint); 2]);
        assert_eq!(sample_types(wgpu::TextureFormat::Depth24PlusStencil8), [None; 2]);
    }

    #[test]
    fn cached_bindings_keep_texture_identity_and_lru_accounting() {
        use crate::render::render::FRAME_PART_OFF;

        let Ok(gpu) = Gpu::windowless() else {
            println!("SKIPPED: no windowless adapter");
            return;
        };
        let mut cache = TextureCache::default();
        let tags = std::path::Path::new("kit-a");
        let texture = |root, image| MaterialTexture {
            key: TextureKey::in_source(root, "shaders\\test", image),
            sampler: SamplerState::wrap(),
            source: Arc::new(Shared { pixels: Arc::new(vec![255; 4 * 4 * 4]), kind: TextureKind::D2 }),
        };
        let original = texture(tags, 0);
        let same = texture(tags, 0);
        let another_image = texture(tags, 1);
        let another_kit = texture(std::path::Path::new("kit-b"), 0);

        cache.set_owner(Some(10));
        let (view, _) = cache.get_or_upload_as(&gpu, &original, Declared::D2).unwrap();
        for other in [&another_image, &another_kit] {
            let (other_view, _) = cache.get_or_upload_as(&gpu, other, Declared::D2).unwrap();
            assert!(!Arc::ptr_eq(&view, &other_view));
        }

        cache.store.begin_frame();
        cache.set_owner(Some(20));
        let (fast, fast_filterable, fast_note) = cache.get_or_upload_noting(&gpu, &same, Declared::D2).unwrap();
        assert_eq!(cache.store.trim(0), 2, "the cached binding marks the original used this frame");

        cache.store.begin_frame();
        let before = FRAME_PART_OFF.replace(Some("campaign_texture"));
        let slow = cache.get_or_upload_noting(&gpu, &same, Declared::D2);
        FRAME_PART_OFF.set(before);
        let (slow, slow_filterable, slow_note) = slow.unwrap();
        assert!(Arc::ptr_eq(&view, &fast) && Arc::ptr_eq(&fast, &slow));
        assert_eq!((fast_filterable, fast_note), (slow_filterable, slow_note));
        assert_eq!((cache.store.stats.hits, cache.store.stats.misses, cache.uploads), (2, 3, 3));
        assert_eq!(cache.store.trim(0), 0, "the control also marks the original used this frame");
        assert_eq!(cache.release(10), 0, "the other owner keeps it");
        assert_eq!(cache.release(20), 1);
    }

    /// A texture of another shape than its binding never makes an invalid
    /// bind group: an array or cube on a 2D binding binds its layer 0, any
    /// other shape the binding kind's zero stand-in, noted; the control,
    /// the same texture on its own kind, binds itself with no note.
    #[test]
    fn a_texture_of_another_shape_than_its_binding_is_refused() {
        let Ok(gpu) = Gpu::windowless() else {
            println!("SKIPPED: no windowless adapter");
            return;
        };
        let mut cache = TextureCache::default();
        let pixels = Arc::new(vec![255u8; 4 * 4 * 4]);
        let cube = by_address(&pixels, TextureKind::Cube);
        assert!(matches!(cache.get_or_upload_as(&gpu, &cube, Declared::Cube), Ok((_, true))), "control: a cube on a cube binding");
        // A cube on a 2D binding binds its face +X as a 2D view, noted.
        match cache.get_or_upload_noting(&gpu, &cube, Declared::D2) {
            Ok((view, _, Some(note))) => assert!(note.text.contains("Cube") && note.text.contains("layer 0") && !note.as_the_game && view.size[2] == 1, "{note:?}"),
            other => panic!("a cube on a 2D binding: {:?}", other.map(|(_, f, n)| (f, n))),
        }
        // Any other shape binds the zero stand-in of the binding's kind,
        // noted: a volume on a 2D binding, a 2D texture on a cube binding
        // (ODST `hub_panels`' `environment_map`).
        let volume = by_address(&Arc::new(vec![255u8; 4 * 4 * 4]), TextureKind::D3(2));
        match cache.get_or_upload_noting(&gpu, &volume, Declared::D2) {
            Ok((zero, _, Some(note))) => assert!(note.text.contains("D3") && note.text.contains("D2") && note.text.contains("zero") && !note.as_the_game && zero.size[..2] == [1, 1], "{note:?}"),
            other => panic!("a volume on a 2D binding: {:?}", other.map(|(_, f, n)| (f, n))),
        }
        let flat = by_address(&Arc::new(vec![255u8; 4 * 4 * 4]), TextureKind::D2);
        match cache.get_or_upload_noting(&gpu, &flat, Declared::Cube) {
            Ok((zero, _, Some(note))) => {
                assert!(note.text.contains("D2") && note.text.contains("Cube") && note.text.contains("zero") && !note.as_the_game, "{note:?}");
                assert!(Arc::ptr_eq(&zero, &cache.zero_of(&gpu, Declared::Cube).expect("the zero cube")), "the zero cube stand-in");
            }
            other => panic!("a 2D texture on a cube binding: {:?}", other.map(|(_, f, n)| (f, n))),
        }
        assert!(matches!(cache.get_or_upload_noting(&gpu, &flat, Declared::D2), Ok((_, true, None))), "control: the 2D texture on a 2D binding");
        assert!(fits(TextureKind::D2Array(1), Declared::D2Array) && !fits(TextureKind::D2Array(1), Declared::D2));
        assert!(fits(TextureKind::D3(4), Declared::D3) && !fits(TextureKind::D3(4), Declared::Cube));
    }

    /// Layers of different colours: layer 0 red, every other blue.
    struct Layered;

    impl TextureSource for Layered {
        fn load(&self) -> Result<OwnedTexture, String> {
            let layer = |rgba: [u8; 4]| rgba.repeat(4 * 4);
            let bytes = [layer([255, 0, 0, 255]), layer([0, 0, 255, 255]), layer([0, 0, 255, 255]), layer([0, 0, 255, 255])].concat();
            Ok(OwnedTexture::Raw { format: wgpu::TextureFormat::Rgba8Unorm, kind: TextureKind::D2Array(4), width: 4, height: 4, mips: 1, order: SubresourceOrder::ChainMajor, bytes })
        }
    }

    /// The texel at (0, 0) of `view` as a 2D binding reads it: drawn into a
    /// 1×1 target through a pass declaring `texture_2d<f32>`.
    fn read_through_2d(gpu: &Gpu, view: &wgpu::TextureView) -> [u8; 4] {
        let device = &gpu.device;
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("2D read"),
            source: wgpu::ShaderSource::Wgsl(
                "@group(0) @binding(0) var t: texture_2d<f32>;\n\
                 @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {\n\
                     let p = array(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));\n\
                     return vec4(p[i], 0.0, 1.0);\n\
                 }\n\
                 @fragment fn fs() -> @location(0) vec4<f32> { return textureLoad(t, vec2(0i, 0i), 0); }\n"
                    .into(),
            ),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                count: None,
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("2D read"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8Unorm, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &layout, entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(view) }] });
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("2D read target"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let target_view = target.create_view(&Default::default());
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.draw(0..3, 0..1);
        }
        gpu.queue.submit([encoder.finish()]);
        let bytes = crate::rasterizer::rasterizer_readback::read_back(gpu, &target, wgpu::TextureAspect::All, 0, 0).expect("the texture reads back");
        [bytes[0], bytes[1], bytes[2], bytes[3]]
    }

    /// A texture array bound where a 2D texture is declared (Valhalla's
    /// launch pad streams: the 4-layer `light_streaks_02` as
    /// `particle_scrolling`'s 2D `basemap`) reads its layer 0, as drivers
    /// commonly read a D3D11 view of another dimension, with a note. The
    /// control: the white stand-in such a binding took before reads white.
    #[test]
    fn an_array_on_a_2d_binding_reads_its_layer_0() {
        let Ok(gpu) = Gpu::windowless() else {
            println!("SKIPPED: no windowless adapter");
            return;
        };
        let mut cache = TextureCache::default();
        let streaks = MaterialTexture { key: TextureKey::new("<test layered>", 0), sampler: SamplerState::wrap(), source: Arc::new(Layered) };
        let (view, _, note) = cache.get_or_upload_noting(&gpu, &streaks, Declared::D2).expect("the array binds as 2D");
        assert!(note.is_some_and(|n| n.text.contains("D2Array(4)") && n.text.contains("layer 0") && n.as_the_game), "the mismatch is still reported, as the game's binding");
        assert_eq!(read_through_2d(&gpu, &view.view), [255, 0, 0, 255], "layer 0's red");
        let white = cache.white_of(&gpu, Declared::D2).expect("a white stand-in");
        assert_eq!(read_through_2d(&gpu, &white.view), [255, 255, 255, 255], "the control: the stand-in reads white");
        let (again, _, _) = cache.get_or_upload_noting(&gpu, &streaks, Declared::D2).expect("again");
        assert!(Arc::ptr_eq(&view, &again), "the view is kept, not made per draw");
    }

    /// TAG-LOAD W1: a level's lightmap pages, asked for in one frame, read
    /// their bitmap tag once, on the spot and on workers, and upload the
    /// same textures; the control: a page first asked in a later frame (the
    /// burst over) reads it again. Prints each way's time.
    #[test]
    fn a_frames_lightmap_pages_read_their_bitmap_once() {
        use crate::render::render_structure_halo2::lightmap_texture;
        use blam_tags::game::GameId;
        let Ok(gpu) = Gpu::windowless() else {
            println!("SKIPPED: no windowless adapter");
            return;
        };
        let lightmap = "scenarios\\solo\\03a_oldmombasa\\03a_oldmombasa_earthcity_1_lightmap_bitmaps";
        let tags = blam_tags::test_kits::game_kit_tags(GameId::Halo2).unwrap_or_default();
        let file = tags.join(format!("{}.bitmap", lightmap.replace('\\', "/")));
        if !file.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_H2EK", &file);
            return;
        }
        let source = blam_tags::tag_file_backends::TagSource::LooseFolder { root: tags, game: Some(GameId::Halo2), definitions_root: blam_tags::test_kits::definitions_root() };
        let pages: Vec<MaterialTexture> = (0..12).map(|image| lightmap_texture(&source, lightmap, image)).collect();
        let mut plain = TextureCache::default();
        plain.upload_decoded(&gpu, u64::MAX);
        let start = std::time::Instant::now();
        for page in &pages[..11] {
            plain.get_or_upload_as(&gpu, page, Declared::D2).expect("a page uploads");
        }
        let on_the_spot = start.elapsed();
        assert_eq!(plain.burst_tag_reads(), 1, "eleven pages in one frame, one read");
        plain.upload_decoded(&gpu, u64::MAX);
        plain.get_or_upload_as(&gpu, &pages[11], Declared::D2).expect("a page uploads");
        assert_eq!(plain.burst_tag_reads(), 2, "control: the next frame reads it again");

        let (hooked, heard) = std::sync::mpsc::channel::<()>();
        let hooked = std::sync::Mutex::new(hooked);
        let mut workers = TextureCache::default();
        let hook: crate::rasterizer::rasterizer_states::DoneHook = Arc::new(move || {
            let _ = hooked.lock().unwrap().send(());
        });
        workers.decode_on_workers(3, Some(&hook));
        let start = std::time::Instant::now();
        for page in &pages {
            assert_eq!(workers.get_or_upload_as(&gpu, page, Declared::D2).err(), Some(Refusal::Pending));
        }
        for _ in &pages {
            heard.recv_timeout(std::time::Duration::from_secs(60)).expect("the hook hears each decode");
        }
        let on_workers = start.elapsed();
        assert_eq!(workers.burst_tag_reads(), 1, "twelve pages on three workers, one read");
        workers.upload_decoded(&gpu, u64::MAX);
        for page in &pages {
            let (a, _) = workers.get_or_upload_as(&gpu, page, Declared::D2).expect("uploaded");
            let (b, _) = plain.get_or_upload_as(&gpu, page, Declared::D2).expect("uploaded");
            assert_eq!((a.format, a.size, a.mips), (b.format, b.size, b.mips));
        }
        println!("12 lightmap pages: on the spot {on_the_spot:?} (11 pages), on 3 workers {on_workers:?}");
    }

    #[test]
    fn a_cancelled_decode_cannot_complete_a_replacement_request() {
        let key = TextureKey::new("test\\reopened_bitmap", 0);
        let mut cache = TextureCache::default();
        let owners = |owner| {
            let mut owners = Owners::default();
            owners.note(Some(owner));
            owners
        };
        let source = |pixel| -> Arc<dyn TextureSource> {
            Arc::new(Shared { pixels: Arc::new(vec![pixel; 4 * 4 * 4]), kind: TextureKind::D2 })
        };
        let job = |generation, source| DecodeJob { key: key.clone(), generation, source };

        cache.pending.insert(key.clone(), PendingDecode { generation: 1, owners: owners(10) });
        let old = job(1, source(7));
        cache.release(10);
        assert_eq!(cache.pending(), 0);
        cache.pending.insert(key.clone(), PendingDecode { generation: 2, owners: owners(20) });

        // The worker publishes the old result after the new request is queued.
        let loaded = old.source.load();
        cache.decoded.push_back((old, loaded));
        assert!(cache.next_decoded().is_none());
        assert_eq!(cache.pending(), 1, "the replacement is still waiting for its own pixels");

        let replacement = job(2, source(13));
        let loaded = replacement.source.load();
        cache.decoded.push_back((replacement, loaded));
        let ((finished, loaded), owners) = cache.next_decoded().expect("the new request completes");
        assert_eq!(finished.key, key);
        assert!(matches!(loaded, Ok(OwnedTexture::Raw { bytes, .. }) if bytes == vec![13; 4 * 4 * 4]));
        assert!(owners.has(20) && !owners.has(10));
        assert_eq!(cache.pending(), 0);
    }

    /// A tab waits only for the textures it asked for, a shared one
    /// included. The control: with no tab drawing, for all of them.
    #[test]
    fn a_tab_waits_only_for_its_own_textures() {
        let mut cache = TextureCache::default();
        for (image, tabs) in [(0, vec![1]), (1, vec![1, 2]), (2, vec![2]), (3, vec![2])] {
            let mut owners = Owners::default();
            for tab in tabs {
                owners.note(Some(tab));
            }
            cache.pending.insert(TextureKey::new("test\\shared_bitmap", image), PendingDecode { generation: 1, owners });
        }
        for (owner, waits) in [(Some(1), 2), (Some(2), 3), (Some(9), 0), (None, 4)] {
            cache.set_owner(owner);
            assert_eq!(cache.pending_here(), waits, "{owner:?}");
        }
    }

    /// LOAD-PERF H: with decode workers, a texture's first ask is pending
    /// (asked of the decoder once however often it is asked), the hook
    /// fires when it is decoded, and the next frame's upload makes the
    /// texture the cache decoding on the spot makes, texel for texel.
    /// Control: a budget-limited frame uploads one and leaves the rest.
    #[test]
    fn decoded_on_workers_the_texture_is_the_same() {
        let Ok(gpu) = Gpu::windowless() else {
            println!("SKIPPED: no windowless adapter");
            return;
        };
        let pixels: Vec<Arc<Vec<u8>>> = (0..3u8).map(|n| Arc::new((0..64u8).map(|i| i.wrapping_mul(7).wrapping_add(n * 50)).collect())).collect();
        let textures: Vec<MaterialTexture> = pixels.iter().map(|p| by_address(p, TextureKind::D2)).collect();
        let mut plain = TextureCache::default();
        let (hooked, heard) = std::sync::mpsc::channel::<()>();
        let hooked = std::sync::Mutex::new(hooked);
        let mut workers = TextureCache::default();
        let hook: crate::rasterizer::rasterizer_states::DoneHook = Arc::new(move || {
            let _ = hooked.lock().unwrap().send(());
        });
        workers.decode_on_workers(2, Some(&hook));
        for texture in &textures {
            assert_eq!(workers.get_or_upload_as(&gpu, texture, Declared::D2).err(), Some(Refusal::Pending));
            assert_eq!(workers.get_or_upload_as(&gpu, texture, Declared::D2).err(), Some(Refusal::Pending), "asked again: still pending");
        }
        assert_eq!(workers.pending(), 3);
        for _ in 0..3 {
            heard.recv_timeout(std::time::Duration::from_secs(30)).expect("the hook hears each decode");
        }
        // A one-byte budget uploads one texture this frame, the rest after.
        workers.upload_decoded(&gpu, 1);
        assert_eq!((workers.uploads, workers.pending()), (1, 2), "control: the budget holds the rest back");
        heard.try_recv().expect("request a frame for the remaining uploads even when animation is paused");
        workers.upload_decoded(&gpu, u64::MAX);
        assert_eq!((workers.uploads, workers.pending()), (3, 0));
        assert!(heard.try_recv().is_err(), "no repaint once the upload queue is empty");
        for texture in &textures {
            let (a, _) = workers.get_or_upload_as(&gpu, texture, Declared::D2).expect("uploaded");
            let (b, _) = plain.get_or_upload_as(&gpu, texture, Declared::D2).expect("decoded on the spot");
            assert_eq!((a.format, a.size, a.mips), (b.format, b.size, b.mips));
            let read = |t: &GpuTexture| crate::rasterizer::rasterizer_readback::read_back(&gpu, &t.texture, wgpu::TextureAspect::All, 0, 0).expect("the texture reads back");
            assert_eq!(read(&a), read(&b), "the same texels");
        }
    }
}
