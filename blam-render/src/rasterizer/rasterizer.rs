//! The device: windowless for tests, or the host's (the app's, from egui)
//! when hosted.
//!
//! Adapter selection asks wgpu for the high-performance adapter with no
//! surface (`request_adapter` ranks discrete, integrated, other, virtual,
//! CPU). The device gets [`Gpu::WANTED`] as far as the adapter has it and
//! the adapter's own limits, which lifts the WebGPU defaults the renderer
//! outgrows (16 sampled textures a stage, 128 MiB storage bindings).

use std::future::Future;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::task::{Context, Poll, Waker};

#[cfg(any(test, feature = "test-support"))]
use crate::rasterizer::rasterizer_errors::GpuError;
use crate::render_methods::dx9_material::CeCarryState;

/// Whether a device with `features` on `adapter` lets Rgba16Unorm be a
/// render attachment that is also sampled with filtering (a frame target
/// the next pass reads bilinearly). The device validates against the
/// adapter's own format features only with
/// `TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES`, else against the format's
/// guaranteed ones (which, with `TEXTURE_FORMAT_16BIT_NORM` alone, leave out
/// the attachment).
pub fn unorm16_renderable(adapter: &wgpu::Adapter, features: wgpu::Features) -> bool {
    if !features.contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM) {
        return false;
    }
    let format = if features.contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES) {
        adapter.get_texture_format_features(wgpu::TextureFormat::Rgba16Unorm)
    } else {
        wgpu::TextureFormat::Rgba16Unorm.guaranteed_format_features(features)
    };
    let usages = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING
        | wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST;
    format.allowed_usages.contains(usages) && format.flags.contains(wgpu::TextureFormatFeatureFlags::FILTERABLE)
}

fn packed_hdr_renderable(adapter: &wgpu::Adapter, features: wgpu::Features) -> bool {
    if !features.contains(wgpu::Features::RG11B10UFLOAT_RENDERABLE) {
        return false;
    }
    let packed = wgpu::TextureFormat::Rg11b10Ufloat;
    // Match wgpu's usage validation: downlevel devices also use the
    // adapter's format contract even without the adapter-specific feature.
    let downlevel = !adapter.get_downlevel_capabilities().flags.contains(wgpu::DownlevelFlags::WEBGPU_TEXTURE_FORMAT_SUPPORT);
    let format = if downlevel || features.contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES) {
        adapter.get_texture_format_features(packed)
    } else {
        packed.guaranteed_format_features(features)
    };
    let usages = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING
        | wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST;
    let flags = wgpu::TextureFormatFeatureFlags::FILTERABLE | wgpu::TextureFormatFeatureFlags::BLENDABLE;
    format.allowed_usages.contains(usages) && format.flags.contains(flags)
}

/// The next [`Gpu::id`].
static NEXT_GPU_ID: AtomicU64 = AtomicU64::new(1);

/// A wgpu device and queue with what the adapter gave.
#[derive(Clone)]
pub struct Gpu {
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,
    pub info: wgpu::AdapterInfo,
    pub features: wgpu::Features,
    pub limits: wgpu::Limits,
    unorm16_targets: bool,
    packed_hdr_targets: bool,
    view_formats: bool,
    /// What the device was made on, for driver memory queries.
    #[cfg_attr(not(windows), expect(dead_code, reason = "only Direct3D 12 asks the adapter"))]
    adapter: wgpu::Adapter,
    /// The limit [`crate::cache::Budget::of`] last gave for this device, 0
    /// before the first: caches made under it follow the driver.
    pub(crate) driver_budget: Arc<AtomicU64>,
    /// The CE device state is shared by every view and by clones of this GPU.
    pub(crate) ce_carry: Arc<Mutex<CeDeviceCarry>>,
    /// Which device this is: a new number for each device made into a
    /// `Gpu`, shared by its clones. A host that loses its device (the app's
    /// GPU reset after sleep) makes a new `Gpu` on the new device, and what
    /// was made on the old one is told apart by this ([`DeviceBound`]), not
    /// by comparing `wgpu::Device`s, which is not reliable across instances.
    pub id: u64,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct CeDeviceCarry {
    pub serial: u64,
    pub state: CeCarryState,
}

impl CeDeviceCarry {
    /// A frame recorded against an older bank must be prepared again. Hold
    /// the device lock across `submit` so another view can't pass the same
    /// check and submit out of order.
    pub(crate) fn submit<E>(&mut self, serial: u64, state: CeCarryState, submit: impl FnOnce() -> Result<(), E>) -> Result<bool, E> {
        if serial != self.serial {
            return Ok(false);
        }
        submit()?;
        self.state = state;
        self.serial = self.serial.wrapping_add(1);
        Ok(true)
    }
}

#[cfg(test)]
mod ce_device_carry_tests {
    use super::*;

    #[test]
    fn a_refused_or_stale_submission_cannot_publish_ce_state() {
        let mut bank = CeDeviceCarry::default();
        let mut pending = CeCarryState { stage0_max_lod: Some(3), ..CeCarryState::default() };
        pending.vertex_c15_c25[0] = [0.5; 4];

        assert_eq!(bank.submit(0, pending, || Err("refused")), Err("refused"));
        assert_eq!(bank.serial, 0);
        assert_eq!(bank.state, CeCarryState::default());

        assert_eq!(bank.submit(0, pending, || Ok::<_, &str>(())), Ok(true));
        assert_eq!(bank.serial, 1);
        assert_eq!(bank.state, pending);

        let mut sent = false;
        let stale = bank.submit(0, CeCarryState::default(), || {
            sent = true;
            Ok::<_, &str>(())
        });
        assert_eq!(stale, Ok(false));
        assert!(!sent);
        assert_eq!(bank.state, pending);
    }
}

impl Gpu {
    pub(crate) fn view_formats(&self) -> bool {
        self.view_formats
    }

    /// The features the renderer asks for, where the adapter has them.
    ///
    /// Among them `ADDRESS_MODE_CLAMP_TO_BORDER` and, for an adapter without
    /// it, `ADDRESS_MODE_CLAMP_TO_ZERO` (the bitmap address modes include
    /// border, [`crate::rasterizer::rasterizer_sampler_state_cache`]);
    /// `TEXTURE_COMPRESSION_BC_SLICED_3D` (block-compressed volumes upload
    /// natively where the adapter has it, [`crate::rasterizer::rasterizer_textures`]);
    /// and `PIPELINE_CACHE`, which only Vulkan has: what the driver compiled
    /// is kept from run to run ([`crate::rasterizer::pipeline_list`]).
    pub const WANTED: wgpu::Features = wgpu::Features::TEXTURE_COMPRESSION_BC
        .union(wgpu::Features::POLYGON_MODE_LINE)
        .union(wgpu::Features::DEPTH32FLOAT_STENCIL8)
        .union(wgpu::Features::RG11B10UFLOAT_RENDERABLE)
        .union(wgpu::Features::FLOAT32_FILTERABLE)
        .union(wgpu::Features::TIMESTAMP_QUERY)
        .union(wgpu::Features::DEPTH_CLIP_CONTROL)
        .union(wgpu::Features::INDIRECT_FIRST_INSTANCE)
        .union(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM)
        .union(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES)
        .union(wgpu::Features::ADDRESS_MODE_CLAMP_TO_BORDER)
        .union(wgpu::Features::ADDRESS_MODE_CLAMP_TO_ZERO)
        .union(wgpu::Features::TEXTURE_COMPRESSION_BC_SLICED_3D)
        .union(wgpu::Features::PIPELINE_CACHE);

    /// The blocks Direct3D 12 and Vulkan memory is taken in. The first one
    /// of a kind is small, so an app that shows one picture does not hold
    /// 128 MiB for it, and a level's many textures still come out of few
    /// large ones.
    const MEMORY_BLOCKS: std::ops::Range<u64> = (32 << 20)..(256 << 20);

    /// A device with no surface (`compatible_surface: None`), for tests and
    /// snapshots. Reads no environment (`new_without_display_handle`), so the
    /// adapter a test gets doesn't depend on `WGPU_BACKEND`.
    #[cfg(any(test, feature = "test-support"))]
    pub fn windowless() -> Result<Gpu, GpuError> {
        Self::windowless_with_features(Self::WANTED)
    }

    /// Restrict a test device to a subset of the supported features so
    /// recovery can exercise the actual fallback adapter contract.
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn windowless_with_features(allowed: wgpu::Features) -> Result<Gpu, GpuError> {
        // CI skips the GPU tests (`gpu_tests_skipped`): its runners have
        // a software or virtual adapter at best, so they take the no-adapter
        // path Linux's runner already takes.
        #[cfg(any(test, feature = "test-support"))]
        if gpu_tests_skipped() {
            return Err(GpuError::NoAdapter);
        }
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            // Keep the adapter's real limits: the device asks for them all.
            apply_limit_buckets: false,
        }))
        .map_err(|_| GpuError::NoAdapter)?;
        let mut descriptor = Self::device_descriptor(&adapter);
        descriptor.required_features &= allowed;
        // `BABOON_GPU_LIMITS=gtx860m-vulkan`: the device asks for no more
        // than that adapter's limits, so wgpu refuses here what it refuses
        // there (issue 18).
        if std::env::var("BABOON_GPU_LIMITS").is_ok_and(|v| v == "gtx860m-vulkan") {
            descriptor.required_limits = gtx_860m_vulkan_limits(&descriptor.required_limits);
        }
        let (device, queue) =
            block_on(adapter.request_device(&descriptor)).map_err(|error| GpuError::Device(error.to_string()))?;
        Ok(Self::from_parts(device, queue, &adapter))
    }

    /// The host's device, queue and adapter, when the host made them (the
    /// app's, from egui's render state). Made from
    /// [`Self::device_descriptor`], so the features read back here are what
    /// was granted.
    pub fn from_host(device: wgpu::Device, queue: wgpu::Queue, adapter: &wgpu::Adapter) -> Gpu {
        Self::from_parts(device, queue, adapter)
    }

    /// [`Self::WANTED`] as far as `adapter` has it, with the adapter's limits.
    pub fn device_descriptor(adapter: &wgpu::Adapter) -> wgpu::DeviceDescriptor<'static> {
        let mut required_features = Self::WANTED & adapter.features();
        // The feature alone only permits sampling the normalized format.
        // Request the adapter-specific contract when it enables the two
        // Halo 4 shaft attachments, then recheck the granted device below.
        if !unorm16_renderable(adapter, required_features) {
            required_features.remove(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES);
        }
        wgpu::DeviceDescriptor {
            label: Some("scenario preview"),
            required_features,
            required_limits: adapter.limits(),
            experimental_features: wgpu::ExperimentalFeatures::default(),
            memory_hints: wgpu::MemoryHints::Manual { suballocated_device_memory_block_size: Self::MEMORY_BLOCKS },
            trace: wgpu::Trace::Off,
        }
    }

    fn from_parts(device: wgpu::Device, queue: wgpu::Queue, adapter: &wgpu::Adapter) -> Gpu {
        let info = adapter.get_info();
        let features = device.features();
        let unorm16_targets = unorm16_renderable(adapter, features);
        let packed_hdr_targets = packed_hdr_renderable(adapter, features);
        let limits = device.limits();
        let id = NEXT_GPU_ID.fetch_add(1, Ordering::Relaxed);
        #[cfg(target_os = "macos")]
        compile_on_every_core(&device);
        Gpu {
            device: Arc::new(device),
            queue: Arc::new(queue),
            info,
            features,
            limits,
            unorm16_targets,
            packed_hdr_targets,
            view_formats: adapter.get_downlevel_capabilities().flags.contains(wgpu::DownlevelFlags::VIEW_FORMATS),
            adapter: adapter.clone(),
            driver_budget: Arc::default(),
            ce_carry: Arc::default(),
            id,
        }
    }

    /// The graphics memory the driver gives this process now, in bytes;
    /// `None` where it does not say. It changes while other programs come
    /// and go (Direct3D 12, Vulkan).
    pub(crate) fn driver_memory(&self) -> Option<u64> {
        match self.info.backend {
            #[cfg(target_os = "macos")]
            wgpu::Backend::Metal => metal_memory(&self.device),
            #[cfg(windows)]
            wgpu::Backend::Dx12 => dx12_memory(&self.adapter),
            #[cfg(any(windows, target_os = "linux"))]
            wgpu::Backend::Vulkan => vulkan_memory(&self.device),
            _ => None,
        }
    }

    /// Current Metal resource allocation on this device, independent of
    /// the renderer's logical cache accounting and the system's budget.
    #[cfg(all(target_os = "macos", feature = "test-support"))]
    pub fn metal_allocated(&self) -> Option<usize> {
        use objc2_metal::MTLDevice as _;
        // SAFETY: only query an allocation counter while holding the guard.
        let device = unsafe { self.device.as_hal::<wgpu::hal::api::Metal>() }?;
        Some(device.raw_device().currentAllocatedSize())
    }

    /// A buffer holding `contents` (padded with zeros to whole words), for
    /// `usage` and `COPY_DST`: made unmapped and written through the queue,
    /// so the contents reach it before the next submission.
    ///
    /// Not `create_buffer_init`, which panics once the device is lost (its
    /// buffer is then invalid, and its mapped range is unwrapped): a device
    /// can be lost at any moment, and a frame drawn after must not panic.
    /// On a lost device this makes an invalid buffer and the write is an
    /// error the host's handler hears and lets go of while it makes a new
    /// device.
    pub fn buffer_with_contents(&self, label: &str, contents: &[u8], usage: wgpu::BufferUsages) -> wgpu::Buffer {
        let size = (contents.len() as u64).next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT);
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if size as usize == contents.len() {
            if !contents.is_empty() {
                self.queue.write_buffer(&buffer, 0, contents);
            }
        } else {
            let mut padded = contents.to_vec();
            padded.resize(size as usize, 0);
            self.queue.write_buffer(&buffer, 0, &padded);
        }
        buffer
    }

    /// Whether this device can draw into, sample and filter Rgba16Unorm.
    /// Resolve frame targets with the device that will actually submit them.
    pub fn unorm16_targets(&self) -> bool {
        self.unorm16_targets
    }

    /// Whether this device can render, blend, filter and copy packed HDR.
    pub fn packed_hdr_targets(&self) -> bool {
        self.packed_hdr_targets
    }

    /// Whether the device has every feature in `features`.
    pub fn has(&self, features: wgpu::Features) -> bool {
        self.features.contains(features)
    }

    /// The adapter as a file-name-safe key: its name and backend
    /// (`apple-m2-max-metal`). Goldens are kept per adapter under this name.
    #[cfg(any(test, feature = "test-support"))]
    pub fn adapter_key(&self) -> String {
        adapter_key(&self.info.name, self.info.backend)
    }

    /// Block until the GPU has finished all submitted work.
    #[cfg(any(test, feature = "test-support"))]
    pub fn wait_idle(&self) {
        let _ = self
            .device
            .poll(wgpu::PollType::Wait { submission_index: None, timeout: Some(std::time::Duration::from_secs(30)) });
    }
}

/// Metal's `recommendedMaxWorkingSetSize`: what a process can use before
/// its work slows down.
#[cfg(target_os = "macos")]
fn metal_memory(device: &wgpu::Device) -> Option<u64> {
    use objc2_metal::MTLDevice as _;
    // SAFETY: the Metal device is only asked for a number.
    let device = unsafe { device.as_hal::<wgpu::hal::api::Metal>() }?;
    Some(device.raw_device().recommendedMaxWorkingSetSize()).filter(|bytes| *bytes > 0)
}

/// Let Metal's compiler use every core: without it the system's compile
/// service keeps to a few of them, however many pipelines wait. A property
/// of the whole device, so the app's own pipelines gain from it too.
#[cfg(target_os = "macos")]
fn compile_on_every_core(device: &wgpu::Device) {
    use objc2_metal::MTLDevice as _;
    // Since macOS 13.3; a device before it does not know the property.
    if macos_version().is_none_or(|version| version < (13, 3)) {
        return;
    }
    // SAFETY: the property may be set at any time, from any thread.
    if let Some(device) = unsafe { device.as_hal::<wgpu::hal::api::Metal>() } {
        device.raw_device().setShouldMaximizeConcurrentCompilation(true);
    }
}

/// The version of macOS, major and minor.
#[cfg(target_os = "macos")]
fn macos_version() -> Option<(u32, u32)> {
    use std::ffi::{CStr, c_char, c_int, c_void};
    unsafe extern "C" {
        fn sysctlbyname(name: *const c_char, old: *mut c_void, old_len: *mut usize, new: *mut c_void, new_len: usize) -> c_int;
    }
    let mut text = [0u8; 32];
    let mut len = text.len();
    // SAFETY: writes at most `len` bytes into `text`, which has as many.
    let status = unsafe { sysctlbyname(c"kern.osproductversion".as_ptr(), text.as_mut_ptr().cast(), &raw mut len, std::ptr::null_mut(), 0) };
    if status != 0 {
        return None;
    }
    let text = CStr::from_bytes_until_nul(&text).ok()?.to_str().ok()?;
    let mut parts = text.split('.').map(|part| part.parse::<u32>().ok());
    Some((parts.next()??, parts.next().flatten().unwrap_or(0)))
}

/// Direct3D 12's `QueryVideoMemoryInfo`: the budget of this process in the
/// memory next to the GPU, what it already uses included.
#[cfg(windows)]
fn dx12_memory(adapter: &wgpu::Adapter) -> Option<u64> {
    use windows::Win32::Graphics::Dxgi::{DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_QUERY_VIDEO_MEMORY_INFO};
    // SAFETY: the adapter is only asked for a number.
    let adapter = unsafe { adapter.as_hal::<wgpu::hal::api::Dx12>() }?;
    let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
    // SAFETY: `info` outlives the call that fills it.
    unsafe { adapter.as_raw().QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &raw mut info) }.ok()?;
    Some(info.Budget).filter(|bytes| *bytes > 0)
}

/// Vulkan's `VK_EXT_memory_budget`: the budget of this process in the
/// largest heap next to the GPU, what it already uses included. `None`
/// where the driver has no such answer.
#[cfg(any(windows, target_os = "linux"))]
fn vulkan_memory(device: &wgpu::Device) -> Option<u64> {
    use ash::vk;

    // SAFETY: the device is only asked for numbers.
    let device = unsafe { device.as_hal::<wgpu::hal::api::Vulkan>() }?;
    let instance = device.shared_instance();
    if instance.instance_api_version() < vk::API_VERSION_1_1 || !device.enabled_device_extensions().contains(&ash::ext::memory_budget::NAME) {
        return None;
    }
    let ask = instance.raw_instance();
    let mut memory = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let mut heaps = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut memory);
    // SAFETY: the device and instance belong together, the extension is
    // enabled and both output structures live until the query returns.
    unsafe { ask.get_physical_device_memory_properties2(device.raw_physical_device(), &mut heaps) };
    let properties = heaps.memory_properties;
    properties.memory_heaps_as_slice().iter().zip(memory.heap_budget)
        .filter_map(|(heap, budget)| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL).then_some(budget))
        .max().filter(|bytes| *bytes > 0)
}

/// `limits` no better than an NVIDIA GeForce GTX 860M's (Maxwell) on Vulkan
/// as wgpu-hal reports them (`vulkan/adapter.rs` `to_wgpu_limits`): the
/// device limits a user's Windows machine had (issue 18). Above all
/// `maxUniformBufferRange`, 64 KiB on every NVIDIA Vulkan driver, where
/// Metal reports its largest buffer.
#[cfg(any(test, feature = "test-support"))]
pub fn gtx_860m_vulkan_limits(limits: &wgpu::Limits) -> wgpu::Limits {
    wgpu::Limits {
        max_texture_dimension_1d: limits.max_texture_dimension_1d.min(16384),
        max_texture_dimension_2d: limits.max_texture_dimension_2d.min(16384),
        max_texture_array_layers: limits.max_texture_array_layers.min(2048),
        max_uniform_buffer_binding_size: limits.max_uniform_buffer_binding_size.min(64 << 10),
        max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size.min(i32::MAX as u64),
        max_dynamic_uniform_buffers_per_pipeline_layout: limits.max_dynamic_uniform_buffers_per_pipeline_layout.min(15),
        max_dynamic_storage_buffers_per_pipeline_layout: limits.max_dynamic_storage_buffers_per_pipeline_layout.min(16),
        max_vertex_buffers: limits.max_vertex_buffers.min(32),
        max_vertex_attributes: limits.max_vertex_attributes.min(32),
        max_inter_stage_shader_variables: limits.max_inter_stage_shader_variables.min(31),
        max_color_attachments: limits.max_color_attachments.min(8),
        min_uniform_buffer_offset_alignment: limits.min_uniform_buffer_offset_alignment.max(256),
        min_storage_buffer_offset_alignment: limits.min_storage_buffer_offset_alignment.max(32),
        ..*limits
    }
}

/// [`Gpu::adapter_key`] from an adapter's name and backend.
#[cfg(any(test, feature = "test-support"))]
pub fn adapter_key(name: &str, backend: wgpu::Backend) -> String {
    let backend = format!("{backend:?}").to_ascii_lowercase();
    let mut key = String::with_capacity(name.len() + backend.len() + 1);
    let mut dash = false;
    for c in name.chars().chain(std::iter::once(' ')).chain(backend.chars()) {
        if c.is_ascii_alphanumeric() {
            key.push(c.to_ascii_lowercase());
            dash = false;
        } else if !dash && !key.is_empty() {
            key.push('-');
            dash = true;
        }
    }
    key.trim_end_matches('-').to_owned()
}

/// A GPU object made the first time it is asked for, on the device that
/// asks, and made again when a different device asks: a cache kept outside
/// the host's per-device resources (in a scene's materials, say) that
/// outlives a lost device and must not hand the new device the old one's
/// objects. Devices are told apart by [`Gpu::id`].
pub struct DeviceBound<T> {
    made: Mutex<Option<(u64, Arc<T>)>>,
}

impl<T> Default for DeviceBound<T> {
    fn default() -> Self {
        Self { made: Mutex::new(None) }
    }
}

impl<T> DeviceBound<T> {
    /// The object made for `gpu`'s device, made by `make` if there is none
    /// yet or it was made for another device (which is let go of).
    pub fn get_or_make(&self, gpu: &Gpu, make: impl FnOnce() -> T) -> Arc<T> {
        let mut made = self.made.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((id, value)) = made.as_ref()
            && *id == gpu.id
        {
            return Arc::clone(value);
        }
        let value = Arc::new(make());
        *made = Some((gpu.id, Arc::clone(&value)));
        value
    }

    /// Whether it holds an object, for any device.
    pub fn is_made(&self) -> bool {
        self.made.lock().unwrap_or_else(PoisonError::into_inner).is_some()
    }
}

/// Run a wgpu future to completion on this thread. On native back ends
/// wgpu's futures (adapter and device requests, error-scope pops) are ready
/// when first polled; this keeps polling without an executor dependency.
pub fn block_on<F: Future>(future: F) -> F::Output {
    let mut future = std::pin::pin!(future);
    let mut cx = Context::from_waker(Waker::noop());
    loop {
        if let Poll::Ready(value) = future.as_mut().poll(&mut cx) {
            return value;
        }
        std::thread::yield_now();
    }
}

/// Whether the tests are told to run without a GPU (`BLAM_SKIP_GPU_TESTS`,
/// set by the engine's CI, or the old `BABOON_SKIP_GPU_TESTS`, set by
/// Baboon's): every GPU test then takes the no-adapter path and skips.
#[cfg(any(test, feature = "test-support"))]
pub fn gpu_tests_skipped() -> bool {
    ["BLAM_SKIP_GPU_TESTS", "BABOON_SKIP_GPU_TESTS"].into_iter().any(|var| std::env::var_os(var).is_some_and(|value| !value.is_empty()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The system says what this device may use, and how old it is: numbers
    /// a Mac can have.
    #[cfg(target_os = "macos")]
    #[test]
    fn metal_says_how_much_memory_a_process_has() {
        assert!(macos_version().is_some_and(|version| version >= (10, 15)), "{:?}", macos_version());
        let Some(gpu) = crate::harness::device::gpu_for("metal_says_how_much_memory_a_process_has") else { return };
        let bytes = gpu.driver_memory().expect("Metal's working set size");
        assert!(bytes > 256 << 20, "{bytes}");
    }

    /// The key keeps letters and digits, lower-cased, with single dashes.
    #[test]
    fn an_adapter_key_is_file_name_safe() {
        assert_eq!(adapter_key("Apple M2 Max (GPU)", wgpu::Backend::Metal), "apple-m2-max-gpu-metal");
        assert_eq!(adapter_key("  Microsoft Basic Render Driver", wgpu::Backend::Dx12), "microsoft-basic-render-driver-dx12");
    }

    /// `buffer`'s bytes, mapped (it was made with `MAP_READ`).
    fn mapped(gpu: &Gpu, buffer: &wgpu::Buffer) -> Vec<u8> {
        gpu.queue.submit([]);
        buffer.slice(..).map_async(wgpu::MapMode::Read, |result| result.expect("the buffer maps"));
        gpu.wait_idle();
        let bytes = buffer.slice(..).get_mapped_range().expect("the mapped range").to_vec();
        buffer.unmap();
        bytes
    }

    /// The contents reach the buffer at the next submission, padded with
    /// zeros to whole words; whole words are not padded; nothing makes an
    /// empty buffer, as `create_buffer_init` makes it.
    #[test]
    fn a_buffer_with_contents_holds_them_padded_to_words() {
        let Some(gpu) = crate::harness::device::gpu_for("a_buffer_with_contents_holds_them_padded_to_words") else { return };
        let odd = gpu.buffer_with_contents("odd", &[1, 2, 3, 4, 5], wgpu::BufferUsages::MAP_READ);
        assert_eq!(odd.size(), 8);
        assert_eq!(mapped(gpu, &odd), [1, 2, 3, 4, 5, 0, 0, 0]);
        let whole = gpu.buffer_with_contents("whole", &[9, 8, 7, 6], wgpu::BufferUsages::MAP_READ);
        assert_eq!(mapped(gpu, &whole), [9, 8, 7, 6]);
        assert_eq!(gpu.buffer_with_contents("empty", &[], wgpu::BufferUsages::UNIFORM).size(), 0);
    }

    /// After the device is lost, `buffer_with_contents` makes its (invalid)
    /// buffer without a panic, the error it raises heard and let go of; on
    /// the same lost device `create_buffer_init`, what the renderer used,
    /// panics (the control: the loss is real and the old way fails).
    #[test]
    #[expect(clippy::disallowed_methods, reason = "the control shows create_buffer_init panics on a lost device")]
    fn a_lost_device_makes_buffers_without_a_panic() {
        let Some(gpu) = crate::harness::device::own_gpu_for("a_lost_device_makes_buffers_without_a_panic") else { return };
        let heard = crate::harness::device::lose_device(&gpu);
        let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            gpu.buffer_with_contents("after the loss", &[1, 2, 3], wgpu::BufferUsages::UNIFORM);
            gpu.buffer_with_contents("after the loss, whole", &[0; 64], wgpu::BufferUsages::VERTEX);
        }));
        assert!(made.is_ok(), "buffer_with_contents panicked on a lost device");
        println!("errors heard after the loss: {}", heard.uncaptured.load(Ordering::Relaxed));
        let old = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            use wgpu::util::DeviceExt as _;
            gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("old way"), contents: &[1, 2, 3, 4], usage: wgpu::BufferUsages::UNIFORM });
        }));
        assert!(old.is_err(), "control: create_buffer_init panics on a lost device");
    }

    /// One object per device: made once for a device and its clones, made
    /// again for another device, and again on going back (it keeps the last
    /// device's only).
    #[test]
    fn a_device_bound_object_is_made_again_for_another_device() {
        let Some(a) = crate::harness::device::gpu_for("a_device_bound_object_is_made_again_for_another_device") else { return };
        let Some(b) = crate::harness::device::own_gpu_for("a_device_bound_object_is_made_again_for_another_device") else { return };
        assert_ne!(a.id, b.id, "two devices, two ids");
        let bound = DeviceBound::default();
        assert!(!bound.is_made());
        let made = std::sync::atomic::AtomicU32::new(0);
        let get = |gpu: &Gpu| *bound.get_or_make(gpu, || (gpu.id, made.fetch_add(1, Ordering::Relaxed)));
        assert_eq!(get(a), (a.id, 0));
        assert_eq!(get(&a.clone()), (a.id, 0), "a clone of the same device keeps it");
        assert_eq!(get(&b), (b.id, 1), "another device makes its own");
        assert_eq!(get(&b), (b.id, 1));
        assert_eq!(get(a), (a.id, 2), "back on the first device it is made again");
        assert!(bound.is_made());
    }

    /// The device asks for the adapter's own limits, and they cover what the
    /// shader interface uses: 30 vertex attribute locations and 24 varyings
    /// (`blam_shade::hlsl::wgpu_layout`'s `ATTRIBUTES` and `VARYINGS`), more
    /// than WebGPU's 16 sampled textures a stage, and 16 samplers
    /// (`blam_shade::interface::MAX_SAMPLERS`).
    #[test]
    fn the_device_has_the_limits_the_shader_interface_needs() {
        let Some(gpu) = crate::harness::device::gpu_for("the_device_has_the_limits_the_shader_interface_needs") else { return };
        let limits = &gpu.limits;
        assert!(limits.max_vertex_attributes >= 30, "{}", limits.max_vertex_attributes);
        assert!(limits.max_inter_stage_shader_variables >= 24, "{}", limits.max_inter_stage_shader_variables);
        assert!(limits.max_sampled_textures_per_shader_stage > 16, "{}", limits.max_sampled_textures_per_shader_stage);
        assert!(limits.max_samplers_per_shader_stage >= blam_shade::interface::MAX_SAMPLERS, "{}", limits.max_samplers_per_shader_stage);
    }
}
