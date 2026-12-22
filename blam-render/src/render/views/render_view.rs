//! Ares `render/views/render_view` (`c_view`), GPU half: a view's own targets, the viewport's pipelines, the
//! per-view prepare (level, object, synthetic scene) and the blit into a host's pass. The host (Baboon) wraps
//! [`ViewCallback`] in its egui paint callback; this crate has no egui.
//!
//! Route A (design §2.5): a host paint callback whose `prepare`
//! renders the view into its own targets on egui's encoder (HDR colour and
//! reversed depth, then a tone map into an sRGB-encoded LDR target), and
//! whose `paint` draws one triangle sampling the LDR target into egui's pass.
//! The targets are the view's own, so nothing here depends on egui's depth
//! buffer or sample count: egui's pass has no depth (`depth_buffer: 0`) and
//! one sample, and only the last pipeline is built against it.
//!
//! A view draws a loaded level's debug frame when it is given one
//! ([`LevelFrame`]: B-2's `run_frame` over the level's scene and culled set,
//! into the same targets, its own last stage writing LDR), and otherwise a synthetic scene made in the vertex shader:
//! a ground slab and a 5×5 grid of boxes, one of them emissive well above
//! 1.0 so the tone map has something to do. The panel shows the synthetic
//! scene while a level loads or when it could not.
//!
//! egui's surface is `Bgra8Unorm`, a gamma-space target, so the LDR target
//! already holds sRGB-encoded values and the last pass copies them; on an
//! sRGB surface it decodes them first (`target_format.is_srgb()`).
//!
//! An object view (SW-1, `object_view`) draws through the same targets with
//! its own callback, `ObjectCallback`: `prepare_object` runs its draws (the
//! per-game object frames) in order, and `paint` blits as for a level.
//!
//! Route B (snapshots through a registered native texture) is not built yet.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Weak};

use crate::interface::chud::chud_rasterizer::{HudFrame, HudRenderer, HudViewReport};
use crate::rasterizer::rasterizer_render_targets::DEPTH_CLEAR;
use crate::rasterizer::rasterizer_render_targets::DEPTH_COMPARE;
use crate::rasterizer::rasterizer_render_targets::DEPTH_FORMAT;
use crate::rasterizer::rasterizer::Gpu;
use crate::rasterizer::rasterizer_textures::GpuTexture;
use crate::rasterizer::rasterizer_render_targets::SceneTargets;
use crate::rasterizer::rasterizer_errors::with_error_scope;
use crate::cache::cache_budget::Budget;
use crate::cache::ResourceCaches;
use blam_sim::camera::flying_camera::FlyingCamera;
use crate::render::render::scene_at;
use crate::render::render_structure::LevelScene;
use crate::render::render_scene::Scene;
use crate::render::render_visibility::VisibleSet;
use crate::render::views::render_view_present::WarmLevel;
use crate::render::render_stages::FrameDesc;
use crate::render::render::FrameStats;
use crate::render::views::render_object_view::ObjectFrame;
use crate::render::views::render_object_view::draw_object;
use crate::render::screen_postprocess::{HeldPicture, SCREEN_WGSL};

/// The HDR target format for synthetic and object views.
pub const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// The LDR target's format: sRGB-encoded by the tone map, not an `*Srgb`
/// format, so read-back and the last pass see the encoded bytes.
pub const LDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

const COLOR_TARGET_USAGE: wgpu::TextureUsages =
    wgpu::TextureUsages::RENDER_ATTACHMENT.union(wgpu::TextureUsages::TEXTURE_BINDING).union(wgpu::TextureUsages::COPY_SRC);

/// Frames a view's targets are kept after it was last drawn or asked to be
/// kept ([`ViewportResources::keep_view`]).
pub const VIEW_KEEP_FRAMES: u64 = 120;

/// The bytes of [`SceneUniforms`]: a 4×4 matrix and two vectors.
const SCENE_UNIFORM_BYTES: u64 = 96;

/// What the scene pass reads: the camera and the light.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SceneUniforms {
    /// Column-major view-projection, reversed depth (GL clip orientation).
    pub view_proj: [f32; 16],
    /// The camera's position (w unused).
    pub eye: [f32; 4],
    /// Towards the light, normalized (w: ambient).
    pub light: [f32; 4],
}

impl SceneUniforms {
    fn bytes(&self) -> Vec<u8> {
        self.view_proj
            .iter()
            .chain(&self.eye)
            .chain(&self.light)
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }
}

/// One view's frame: which view, its size in pixels, and its uniforms.
pub struct ViewCallback {
    /// Which view's targets to draw into; one per panel on screen.
    pub view: u64,
    pub size_px: [u32; 2],
    pub uniforms: SceneUniforms,
    /// egui's frame number, to let go of views no longer drawn.
    pub frame_nr: u64,
    /// A level to draw in place of the synthetic scene.
    pub level: Option<LevelFrame>,
    /// The tab it is drawn for (`state::tab_owner`): what its frame takes
    /// from the shared caches is noted as that tab's, and let go of when
    /// the tab closes. `None`: no tab's (a harness, a shot), kept.
    pub owner: Option<u64>,
}

/// What went wrong drawing a level in a view.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LevelProblem {
    /// The frame drew without something: a failed pipeline, an omitted
    /// lookup. The level can still be shown.
    Partial(String),
    /// Nothing of the level can be drawn: its frame was refused, or the
    /// view has no pipelines or targets.
    Fatal(String),
}

impl LevelProblem {
    fn fatal(why: &str) -> Self {
        Self::Fatal(format!("the level could not be drawn: {why}"))
    }

    pub fn text(&self) -> &str {
        match self {
            Self::Partial(text) | Self::Fatal(text) => text,
        }
    }

    pub fn is_fatal(&self) -> bool {
        matches!(self, Self::Fatal(_))
    }
}

/// A level's frame for one view: its scene, the frame as data, what the
/// camera sees, the camera (viewed at the view's target size) and the
/// moment drawn.
pub struct LevelFrame {
    /// Only the live, ordinary Reach game camera uses temporal visibility.
    pub instance_queries: bool,
    pub scene: Arc<LevelScene>,
    pub frame: FrameDesc,
    pub visible: VisibleSet,
    pub camera: FlyingCamera,
    /// The level's time, seconds (the live view's clock,
    /// `debug_frame::LevelClock`; a still's fixed moment): the scene's view
    /// time the executor draws with ([`timed_scene`]).
    pub time: f32,
    /// The editor's overlay (selection boxes), drawn after the frame (`stages::overlay`).
    pub overlay: std::sync::Arc<crate::render::render_debug::OverlayInput>,
    /// A structure colouring's remapped scene (`overlay::structure::colouring_scene_for`), drawn in
    /// place of the level's own; `None`: the level's scene at its moment.
    pub scene_override: Option<Arc<Scene>>,
    /// The labels' anchors to test against the frame's depth
    /// (`overlay::occlusion`); `None` while see-through overlays are on.
    pub label_probe: Option<Arc<crate::render::render_debug_label_occlusion::ProbeRequest>>,
    /// The level walked with every cluster and layer, drawn first while the
    /// view waits to be shown so everything it can draw is asked for
    /// (POP-IN, `present`); `None`: the frame's own set alone.
    pub warm: Option<Arc<WarmLevel>>,
    /// Where the view's gate is written for the panel's loading card
    /// (`present::GateReport`). One view's own: it closes again when the
    /// view lets go of its picture.
    pub gate: Option<Arc<std::sync::Mutex<crate::render::views::render_view_present::GateReport>>>,
    /// Where the paint callback writes what went wrong drawing the level,
    /// for the panel's status strip and log; `None` once a frame drew
    /// cleanly.
    pub problems: Option<Arc<std::sync::Mutex<Option<LevelProblem>>>>,
}

/// The host's copy of a view's gate. A view that is let go of has no
/// picture left, so its host must show the loading card again rather than
/// count it as shown.
struct HostGate(Arc<std::sync::Mutex<crate::render::views::render_view_present::GateReport>>);

impl HostGate {
    fn write(&self, report: crate::render::views::render_view_present::GateReport) {
        *self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = report;
    }
}

impl Drop for HostGate {
    fn drop(&mut self) {
        self.write(Default::default());
    }
}

/// The scene `level` draws at its moment: the level's own while its time is
/// the moment's, else `held`, the view's copy of it ([`scene_at`], made once
/// per level, its meshes and materials shared), its view time set.
fn timed_scene<'a>(held: &'a mut Option<(Arc<LevelScene>, Scene)>, level: &'a LevelFrame) -> &'a Scene {
    let own = &level.scene.scene;
    if own.constants.view.time == level.time {
        return own;
    }
    match held {
        Some((scene, copy)) if Arc::ptr_eq(scene, &level.scene) => copy.constants.view.time = level.time,
        _ => *held = Some((Arc::clone(&level.scene), scene_at(own, level.time))),
    }
    let held: &'a Option<(Arc<LevelScene>, Scene)> = held;
    held.as_ref().map_or(own, |(_, copy)| copy)
}

/// `scene` (a level's override) at `time`: itself while its time is the moment's, else `held`, a copy
/// made once per override (meshes and materials shared) with its view time set.
fn timed_override<'a>(held: &'a mut Option<(Arc<Scene>, Scene)>, scene: &'a Arc<Scene>, time: f32) -> &'a Scene {
    if scene.constants.view.time == time {
        return scene;
    }
    match held {
        Some((own, copy)) if Arc::ptr_eq(own, scene) => copy.constants.view.time = time,
        _ => *held = Some((Arc::clone(scene), scene_at(scene, time))),
    }
    let held: &'a Option<(Arc<Scene>, Scene)> = held;
    held.as_ref().map_or(scene.as_ref(), |(_, copy)| copy)
}

/// A view's targets and the bind groups that read them.
struct ViewTargets {
    targets: SceneTargets,
    uniforms: wgpu::Buffer,
    scene_group: wgpu::BindGroup,
    tonemap_group: wgpu::BindGroup,
    blit_group: wgpu::BindGroup,
    last_frame: u64,
    /// Pins the scene's address for the presentation gate without keeping
    /// a closed level alive. A time-zero scene need not have a timed copy.
    level: Weak<LevelScene>,
    /// A validation failure stops just this scene on these attachments.
    level_failure: Option<String>,
    /// The level it last drew and its copy at a moment ([`timed_scene`]).
    timed: Option<(Arc<LevelScene>, Scene)>,
    /// The override scene it last drew and its copy at a moment ([`timed_override`]).
    timed_override: Option<(Arc<Scene>, Scene)>,
    /// The tab it was last drawn for: closing the tab drops it.
    owner: Option<u64>,
    /// Halo 3's exposure surface read back for this view's meter, a few
    /// frames late (`games::halo3::exposure`): the view's own, so another
    /// view's surface never meters its level.
    exposure: crate::render::camera_fx_settings::ExposureReadback,
    /// The labels' depth test for this view, made the first time its level
    /// asks for one: the view's own read-back buffers.
    label_probe: Option<crate::render::render_debug_label_occlusion::LabelProbe>,
    instance_queries: crate::render::render_visibility_reach::occlusion::History,
    /// Whether its level is shown yet (POP-IN, `present`).
    gate: crate::render::views::render_view_present::PresentGate,
    /// Where the host reads that gate, once a level's frame gave a place.
    host_gate: Option<HostGate>,
    /// Whether `paint` shows its picture: a level's once its gate opened;
    /// any other view's always.
    shown: bool,
    /// Where a waiting level's warm-up draws (`present::gated_warm_frame`).
    warm: Option<SceneTargets>,
    /// Whether a level's picture has been shown in these targets.
    pictured: bool,
    /// The last picture of the level shown before another level came to
    /// this view (a reload: an edit the scene could not patch, another zone
    /// set), painted in place of the loading card until the new level's
    /// gate opens, so a reload never flashes the card (round 16b).
    held: Option<HeldPicture>,
    /// Object previews submit a frame in segments. Keep the last complete
    /// LDR until every segment (including overlays) has finished.
    object_spare: Option<HeldPicture>,
}

impl ViewTargets {
    fn swap_object_picture(&mut self) {
        if let Some(spare) = &mut self.object_spare {
            std::mem::swap(&mut self.targets.ldr, &mut spare.texture);
            std::mem::swap(&mut self.blit_group, &mut spare.group);
        }
    }

    /// Start a fresh meter and gate on a different level. In-flight reads
    /// describe the old scene, even if both levels use the same format.
    fn switch_level(&mut self, scene: Option<&Arc<LevelScene>>) {
        let next = scene.map(Arc::downgrade).unwrap_or_default();
        if !self.level.ptr_eq(&next) {
            self.level = next;
            self.level_failure = None;
            self.timed = None;
            self.timed_override = None;
            self.exposure = Default::default();
            self.label_probe = None;
            self.instance_queries = Default::default();
            self.gate = Default::default();
            self.shown = scene.is_none();
            self.pictured = false;
            self.object_spare = None;
            // The same CPU scene can arrive on a new GPU. Discard the
            // old convergence bracket and history with its read-backs:
            // an empty batch would otherwise report "settled" immediately.
            if let Some(scene) = scene {
                if let Some(halo3) = &scene.halo3 {
                    halo3.state.reset_exposure_meter();
                }
                if let Some(reach) = &scene.reach {
                    *reach.exposure.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
                }
                if let Some(halo4) = &scene.halo4 {
                    *halo4.exposure_meter.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
                }
            }
        }
    }
}

/// The viewport's shaders, layouts and pipelines.
struct Pipelines {
    scene_layout: wgpu::BindGroupLayout,
    hdr_layout: wgpu::BindGroupLayout,
    ldr_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    scene: wgpu::RenderPipeline,
    tonemap: wgpu::RenderPipeline,
    blit: wgpu::RenderPipeline,
}

/// The viewport's GPU state, kept by the host (Baboon: in egui-wgpu's `CallbackResources`).
pub struct ViewportResources {
    gpu: Gpu,
    depth_format: wgpu::TextureFormat,
    /// The pipelines, or the validation error that stopped them: then
    /// nothing is drawn and the panel says why.
    pipelines: Result<Pipelines, String>,
    views: HashMap<u64, ViewTargets>,
    /// A validation error making a view's targets; nothing is drawn after.
    target_failure: Option<String>,
    /// B-2's caches, made the first time a level is drawn.
    caches: Option<ResourceCaches>,
    /// What the last level frame did (draws, instances, draws waiting on a
    /// pipeline still being built).
    last_stats: Option<FrameStats>,
    /// Which level view the stats describe. A ready draw may still be
    /// behind the first-frame exposure gate.
    last_level_view: Option<u64>,
    /// The view time the last level frame drew its scene at.
    last_level_time: Option<f32>,
    /// The object views' draws whose stages are registered (SW-1).
    registered_draws: HashSet<u64>,
    /// Object draws that met a validation error or panicked, and what went
    /// wrong: they draw no more.
    failed_draws: HashMap<u64, String>,
    /// What each object view's last frame did, by view.
    object_stats: HashMap<u64, FrameStats>,
    /// The editor overlay's renderer, made the first time a level draws one.
    overlay: Option<crate::render::render_debug::OverlayRenderer>,
    /// The HUD views' renderer, made the first time one is drawn.
    hud: Option<HudRenderer>,
    /// Asks for a repaint when a pipeline lands ([`Self::repaint_on_pipelines`]).
    repaint: Option<crate::rasterizer::rasterizer_states::DoneHook>,
    /// Texture decoders, when textures decode off the UI thread
    /// ([`Self::decode_textures_on_workers`]).
    decoders: usize,
    /// Whose shared read the caches' texture loads read bitmap tags through
    /// ([`Self::read_tags_through`]).
    tag_host: Option<crate::host::Host>,
    /// Tabs closed whose views and cache entries are still to be let go
    /// of ([`Self::release_queue`]): taken at the next prepare, or at once
    /// by the host when it can reach the renderer.
    released: Arc<std::sync::Mutex<Vec<u64>>>,
}

/// The synthetic scene's WGSL: a ground slab and a 5×5 grid of boxes made in the vertex shader, drawn while a
/// level loads or when it could not (the tone map and blit are [`SCREEN_WGSL`]).
pub const SYNTHETIC_WGSL: &str = r"
struct Scene {
    view_proj: mat4x4<f32>,
    eye: vec4<f32>,
    light: vec4<f32>,
};
@group(0) @binding(0) var<uniform> scene: Scene;

struct Box {
    center: vec3<f32>,
    half: vec3<f32>,
    color: vec3<f32>,
};

fn hue(h: f32) -> vec3<f32> {
    let k = vec3<f32>(0.0, 2.0 / 3.0, 1.0 / 3.0);
    return clamp(abs(fract(vec3<f32>(h) + k) * 6.0 - 3.0) - 1.0, vec3<f32>(0.0), vec3<f32>(1.0));
}

// Instance 0 is the ground slab; 1..=25 a 5x5 grid of boxes, Z up. The
// middle box is emissive, well above 1.0.
fn instance_box(i: u32) -> Box {
    var b: Box;
    if i == 0u {
        b.center = vec3<f32>(0.0, 0.0, -0.1);
        b.half = vec3<f32>(6.0, 6.0, 0.1);
        b.color = vec3<f32>(0.32, 0.33, 0.35);
        return b;
    }
    let n = i - 1u;
    let x = f32(n % 5u) - 2.0;
    let y = f32(n / 5u) - 2.0;
    let height = 0.3 + 0.25 * f32((n * 7u) % 5u);
    b.center = vec3<f32>(x * 2.0, y * 2.0, height);
    b.half = vec3<f32>(0.6, 0.6, height);
    b.color = hue(f32(n) / 25.0) * 0.8 + vec3<f32>(0.1);
    if n == 12u {
        b.color = vec3<f32>(6.0, 4.5, 2.0);
    }
    return b;
}

fn axis(a: u32) -> vec3<f32> {
    var v = vec3<f32>(0.0);
    v[a] = 1.0;
    return v;
}

struct SceneOut {
    @builtin(position) position: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) color: vec3<f32>,
    @location(2) @interpolate(flat) emissive: u32,
};

@vertex
fn vs_scene(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> SceneOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0),
    );
    let face = v / 6u;
    let a = face / 2u;
    let sign = select(-1.0, 1.0, face % 2u == 0u);
    let n = axis(a) * sign;
    let t = axis((a + 1u) % 3u);
    let bt = axis((a + 2u) % 3u);
    let c = corners[v % 6u];
    let b = instance_box(i);
    let local = n + t * c.x + bt * c.y;
    let world = b.center + local * b.half;
    var out: SceneOut;
    out.position = scene.view_proj * vec4<f32>(world, 1.0);
    out.normal = n;
    out.color = b.color;
    out.emissive = select(0u, 1u, i == 13u);
    return out;
}

@fragment
fn fs_scene(in: SceneOut) -> @location(0) vec4<f32> {
    if in.emissive == 1u {
        return vec4<f32>(in.color, 1.0);
    }
    let lambert = max(dot(normalize(in.normal), scene.light.xyz), 0.0);
    let lit = in.color * (scene.light.w + lambert * 1.6);
    return vec4<f32>(lit, 1.0);
}
";

/// The boxes the synthetic scene draws: the ground and a 5×5 grid.
const SCENE_INSTANCES: u32 = 26;

fn texture_entry(binding: u32, filterable: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            multisampled: false,
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

fn color_target(format: wgpu::TextureFormat) -> [Option<wgpu::ColorTargetState>; 1] {
    [Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })]
}

impl ViewportResources {
    /// Drops the level caches, as a fresh viewport has none (a test's step).
    #[cfg(any(test, feature = "test-support"))]
    pub fn drop_level_caches(&mut self) {
        self.caches = None;
    }

    /// The viewport's shaders, layouts and pipelines on `gpu`, the last one
    /// for egui's `target_format`. A validation error is caught (inside
    /// winit it would abort) and kept as [`Self::failure`].
    pub fn new(gpu: &Gpu, target_format: wgpu::TextureFormat) -> Self {
        let depth_format = if gpu.features.contains(wgpu::Features::DEPTH32FLOAT_STENCIL8) {
            DEPTH_FORMAT
        } else {
            wgpu::TextureFormat::Depth32Float
        };
        let pipelines = with_error_scope(gpu, || Pipelines::make(gpu, target_format, depth_format))
            .map_err(|error| error.to_string());
        Self {
            gpu: gpu.clone(),
            depth_format,
            pipelines,
            views: HashMap::new(),
            target_failure: None,
            caches: None,
            last_stats: None,
            last_level_view: None,
            last_level_time: None,
            registered_draws: HashSet::new(),
            failed_draws: HashMap::new(),
            object_stats: HashMap::new(),
            overlay: None,
            hud: None,
            repaint: None,
            decoders: 0,
            tag_host: None,
            released: Arc::default(),
        }
    }

    /// Where a closed tab's token is put for these resources to let go of
    /// its views and cache entries ([`Self::release_queued`]).
    pub fn release_queue(&self) -> Arc<std::sync::Mutex<Vec<u64>>> {
        Arc::clone(&self.released)
    }

    /// Let go of every closed tab's views and cache entries queued so far.
    pub fn release_queued(&mut self) {
        let owners = std::mem::take(&mut *self.released.lock().unwrap_or_else(std::sync::PoisonError::into_inner));
        for owner in owners {
            self.release_owner(owner);
        }
    }

    /// Let go of what tab `owner` alone held: its views' targets (and the
    /// level scene each holds a timed copy of), their stats, and the
    /// textures, meshes, shader stages and pipelines only it drew with.
    pub fn release_owner(&mut self, owner: u64) -> Option<crate::cache::cache_budget::Released> {
        self.views.retain(|_, view| view.owner != Some(owner));
        self.forget_gone_views();
        if let Some(hud) = &mut self.hud {
            hud.release(owner);
        }
        self.caches.as_mut().map(|caches| caches.release(owner))
    }

    /// Let go of what is kept by view for views whose targets are gone:
    /// their stats and full-screen slots.
    fn forget_gone_views(&mut self) {
        let alive = &self.views;
        self.object_stats.retain(|view, _| alive.contains_key(view));
        if let Some(caches) = &mut self.caches {
            caches.shaders.retain_views(|view| alive.contains_key(&view));
        }
    }

    /// How many entries each shared cache holds (`None` before the first
    /// level or object frame made them).
    #[cfg(any(test, feature = "test-support"))]
    #[cfg_attr(target_os = "linux", allow(dead_code, reason = "used only by the macOS and Windows tests"))]
    pub fn cache_sizes(&self) -> Option<crate::cache::cache_budget::CacheSizes> {
        self.caches.as_ref().map(ResourceCaches::sizes)
    }

    /// The views drawn for tab `owner`.
    #[cfg(any(test, feature = "test-support"))]
    #[cfg_attr(target_os = "linux", allow(dead_code, reason = "used only by the macOS and Windows tests"))]
    pub fn views_of(&self, owner: u64) -> usize {
        self.views.values().filter(|view| view.owner == Some(owner)).count()
    }

    /// Decode textures on `threads` workers rather than on the UI thread
    /// as a frame first needs them (LOAD-PERF H): the app's. A draw waits
    /// for its textures as it waits for its pipeline, and each decode
    /// landing repaints ([`Self::repaint_on_pipelines`]'s hook).
    pub fn decode_textures_on_workers(&mut self, threads: usize) {
        self.decoders = threads;
        if let Some(caches) = &mut self.caches {
            caches.textures.decode_on_workers(threads, self.repaint.as_ref());
        }
    }

    /// Read the caches' bitmap tags through `host`'s shared read
    /// ([`crate::cache::texture_cache::TextureCache::read_tags_through`]):
    /// the app's. Call before [`Self::decode_textures_on_workers`].
    pub fn read_tags_through(&mut self, host: crate::host::Host) {
        if let Some(caches) = &mut self.caches {
            caches.textures.read_tags_through(host.clone());
        }
        self.tag_host = Some(host);
    }

    /// Call `hook` whenever one of the caches' pipelines finishes building
    /// (the app's asks egui to repaint): a view drawn while its pipelines
    /// build is drawn again as each lands, rather than staying as the clear
    /// colour until the camera moves.
    pub fn repaint_on_pipelines(&mut self, hook: crate::rasterizer::rasterizer_states::DoneHook) {
        if let Some(caches) = &self.caches {
            caches.pipelines.on_done(Arc::clone(&hook));
        }
        self.repaint = Some(hook);
    }
}

/// New caches on `gpu`, their pipeline workers calling `repaint` as each
/// pipeline lands, their bitmap tags read through `tag_host`.
fn new_caches(gpu: &Gpu, repaint: Option<&crate::rasterizer::rasterizer_states::DoneHook>, decoders: usize, tag_host: Option<&crate::host::Host>) -> ResourceCaches {
    let mut caches = ResourceCaches::new(gpu, Budget::default());
    if let Some(host) = tag_host {
        caches.textures.read_tags_through(host.clone());
    }
    if let Some(hook) = repaint {
        caches.pipelines.on_done(Arc::clone(hook));
    }
    if decoders > 0 {
        caches.textures.decode_on_workers(decoders, repaint);
    }
    caches
}

impl Pipelines {
    fn make(gpu: &Gpu, target_format: wgpu::TextureFormat, depth_format: wgpu::TextureFormat) -> Self {
        let device = &gpu.device;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("next host viewport"),
            source: wgpu::ShaderSource::Wgsl(format!("{SYNTHETIC_WGSL}{SCREEN_WGSL}").into()),
        });
        let scene_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("next host scene"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(SCENE_UNIFORM_BYTES),
                },
                count: None,
            }],
        });
        let hdr_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("next host hdr"),
            entries: &[texture_entry(0, false)],
        });
        let ldr_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("next host ldr"),
            entries: &[
                texture_entry(0, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("next host ldr"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let layout = |label, group: &wgpu::BindGroupLayout| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(group)],
                immediate_size: 0,
            })
        };
        let pipeline = |label,
                        layout: &wgpu::PipelineLayout,
                        vertex: &str,
                        fragment: &str,
                        format: wgpu::TextureFormat,
                        depth: Option<wgpu::DepthStencilState>| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some(vertex),
                    buffers: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    // The OpenGL clip orientation the renderer keeps
                    // (design §2.2); nothing is culled here.
                    front_face: wgpu::FrontFace::Cw,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: depth,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(fragment),
                    targets: &color_target(format),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let scene_pipeline = pipeline(
            "next host scene",
            &layout("next host scene", &scene_layout),
            "vs_scene",
            "fs_scene",
            HDR_FORMAT,
            Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(true),
                depth_compare: Some(DEPTH_COMPARE),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
        );
        let tonemap_pipeline = pipeline(
            "next host tone map",
            &layout("next host tone map", &hdr_layout),
            "vs_screen",
            "fs_tonemap",
            LDR_FORMAT,
            None,
        );
        let blit_pipeline = pipeline(
            "next host blit",
            &layout("next host blit", &ldr_layout),
            "vs_screen",
            if target_format.is_srgb() { "fs_blit_linear" } else { "fs_blit_gamma" },
            target_format,
            None,
        );
        Self {
            scene_layout,
            hdr_layout,
            ldr_layout,
            sampler,
            scene: scene_pipeline,
            tonemap: tonemap_pipeline,
            blit: blit_pipeline,
        }
    }
}

impl ViewportResources {
    /// Why nothing can be drawn, if so.
    pub fn failure(&self) -> Option<&str> {
        self.pipelines.as_ref().err().or(self.target_failure.as_ref()).map(String::as_str)
    }

    /// Pipelines B-2's caches are still building (a level draw skips what
    /// waits on one).
    #[cfg(any(test, feature = "test-support"))]
    pub fn pipelines_pending(&self) -> usize {
        self.caches.as_ref().map_or(0, |caches| caches.pipelines.pending())
    }

    /// What the last level frame did.
    #[cfg(any(test, feature = "test-support"))]
    pub fn last_stats(&self) -> Option<&FrameStats> {
        self.last_stats.as_ref()
    }

    /// Whether the last level frame drew everything it meant to, finished
    /// its initial metering and reached the viewport.
    #[cfg(any(test, feature = "test-support"))]
    pub fn level_settled(&self) -> bool {
        self.pipelines_pending() == 0
            && self.last_stats.as_ref().is_some_and(|stats| !stats.picture_held && stats.draws_waiting == 0)
            && self.last_level_view.and_then(|id| self.views.get(&id)).is_some_and(|view| view.shown && view.pictured)
    }

    /// The view time (`ViewConstants::time`) the last level frame drew its
    /// scene at: the moment the panel's clock handed it.
    #[cfg(any(test, feature = "test-support"))]
    #[cfg_attr(target_os = "linux", allow(dead_code, reason = "used only by the macOS and Windows tests"))]
    pub fn last_level_time(&self) -> Option<f32> {
        self.last_level_time
    }

    /// Why a level could not be drawn in some view, if so.
    #[cfg(any(test, feature = "test-support"))]
    pub fn level_failure(&self) -> Option<&str> {
        self.views.values().find_map(|view| view.level_failure.as_deref())
    }

    /// Why view `view`'s level could not be drawn, if so.
    #[cfg(any(test, feature = "test-support"))]
    pub fn level_failure_of(&self, view: u64) -> Option<&str> {
        self.views.get(&view)?.level_failure.as_deref()
    }

    /// Views with targets alive.
    #[cfg(any(test, feature = "test-support"))]
    #[cfg_attr(target_os = "linux", allow(dead_code, reason = "used only by the macOS and Windows tests"))]
    pub fn view_count(&self) -> usize {
        self.views.len()
    }

    /// A view's targets, for read-back in tests.
    #[cfg(any(test, feature = "test-support"))]
    pub fn targets(&self, view: u64) -> Option<&SceneTargets> {
        self.views.get(&view).map(|view| &view.targets)
    }

    fn texture(&self, label: &str, size: [u32; 2], format: wgpu::TextureFormat, usage: wgpu::TextureUsages) -> GpuTexture {
        let texture = self.gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        GpuTexture { texture, view, format, size: [size[0], size[1], 1], mips: 1 }
    }

    fn make_view(&self, pipelines: &Pipelines, size: [u32; 2], hdr_format: wgpu::TextureFormat) -> ViewTargets {
        let hdr = self.texture("next host hdr", size, hdr_format, COLOR_TARGET_USAGE);
        let depth = self.texture(
            "next host depth",
            size,
            self.depth_format,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let ldr = self.texture("next host ldr", size, LDR_FORMAT, COLOR_TARGET_USAGE);
        let device = &self.gpu.device;
        let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("next host scene"),
            size: SCENE_UNIFORM_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let scene_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("next host scene"),
            layout: &pipelines.scene_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: uniforms.as_entire_binding() }],
        });
        let tonemap_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("next host tone map"),
            layout: &pipelines.hdr_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&hdr.view) }],
        });
        let blit_group = self.blit_group(pipelines, &ldr);
        ViewTargets {
            targets: SceneTargets { size, hdr, depth, ldr },
            uniforms,
            scene_group,
            tonemap_group,
            blit_group,
            last_frame: 0,
            level: Weak::new(),
            level_failure: None,
            timed: None,
            timed_override: None,
            owner: None,
            exposure: Default::default(),
            label_probe: None,
            instance_queries: Default::default(),
            gate: Default::default(),
            host_gate: None,
            shown: true,
            warm: None,
            pictured: false,
            held: None,
            object_spare: None,
        }
    }

    fn blit_group(&self, pipelines: &Pipelines, ldr: &GpuTexture) -> wgpu::BindGroup {
        self.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("next host blit"),
            layout: &pipelines.ldr_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&ldr.view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&pipelines.sampler) },
            ],
        })
    }

    /// A copy of `ldr` (a view's picture as its last frame left it), made on
    /// `encoder` before this frame's draws, to blit while the next level waits.
    fn hold_picture(&self, pipelines: &Pipelines, ldr: &GpuTexture, encoder: &mut wgpu::CommandEncoder) -> HeldPicture {
        let size = [ldr.size[0], ldr.size[1]];
        let texture = self.texture("next host held picture", size, ldr.format, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
        encoder.copy_texture_to_texture(
            ldr.texture.as_image_copy(),
            texture.texture.as_image_copy(),
            wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
        );
        let group = self.blit_group(pipelines, &texture);
        HeldPicture { texture, group }
    }

    /// Render `call`'s view into its targets on `encoder`: the scene into
    /// HDR and depth, then the tone map into LDR.
    pub fn prepare(&mut self, call: &ViewCallback, encoder: &mut wgpu::CommandEncoder) {
        self.release_queued();
        let report = |problem: Option<LevelProblem>| {
            if let Some(problems) = call.level.as_ref().and_then(|level| level.problems.as_ref()) {
                *problems.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = problem;
            }
        };
        let hdr_format = call.level.as_ref().map_or(HDR_FORMAT, |level| level.frame.hdr_format(&self.gpu));
        if !self.ensure_view(call.view, call.size_px, call.frame_nr, call.owner, hdr_format) {
            report(Some(LevelProblem::fatal(self.failure().unwrap_or("the view's targets could not be made"))));
            return;
        }
        // The synthetic scene is whole every frame (POP-IN's gate is a level's).
        if call.level.is_none()
            && let Some(view) = self.views.get_mut(&call.view)
        {
            view.switch_level(None);
            view.shown = true;
            view.pictured = false;
            view.held = None;
            view.object_spare = None;
            view.gate = Default::default();
            view.host_gate = None;
        }
        // A level's warm-up targets: small, the view's formats.
        if call.level.is_some() && self.views.get(&call.view).is_some_and(|view| view.warm.is_none()) {
            let size = crate::render::views::render_view_present::WARM_SIZE;
            let warm = SceneTargets {
                size,
                hdr: self.texture("next host warm hdr", size, hdr_format, COLOR_TARGET_USAGE),
                depth: self.texture("next host warm depth", size, self.depth_format, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING),
                ldr: self.texture("next host warm ldr", size, LDR_FORMAT, COLOR_TARGET_USAGE),
            };
            if let Some(view) = self.views.get_mut(&call.view) {
                view.warm = Some(warm);
            }
        }
        let (Ok(pipelines), Some(view)) = (&self.pipelines, self.views.get(&call.view)) else {
            return;
        };
        self.gpu.queue.write_buffer(&view.uniforms, 0, &call.uniforms.bytes());
        // A level: B-2's executor draws the frame, its last stage the LDR.
        if let Some(level) = &call.level {
            // Another level than the one shown: its picture is held until
            // the new one's gate opens (a second reload in that time keeps
            // the first hold, the last picture shown).
            if view.level.as_ptr() != Arc::as_ptr(&level.scene) && view.pictured && view.shown {
                let held = self.hold_picture(pipelines, &view.targets.ldr, encoder);
                if let Some(view) = self.views.get_mut(&call.view) {
                    view.held = Some(held);
                }
            }
            let other_queries = if level.instance_queries {
                self.views.iter().filter(|(id, _)| **id != call.view).map(|(_, v)| v.instance_queries.len()).sum::<usize>()
            } else { 0 };
            let available = crate::render::render_visibility_reach::MAX_QUERIES.saturating_sub(other_queries);
            let Some(view) = self.views.get_mut(&call.view) else {
                return;
            };
            view.switch_level(Some(&level.scene));
            if let Some(failure) = &view.level_failure {
                report(Some(LevelProblem::fatal(failure)));
                return;
            }
            let overlay = &mut self.overlay;
            let gpu = &self.gpu;
            let caches = self.caches.get_or_insert_with(|| new_caches(gpu, self.repaint.as_ref(), self.decoders, self.tag_host.as_ref()));
            caches.set_owner(call.owner);
            caches.set_view(Some(call.view));
            let camera_view = level.camera.view(view.targets.size);
            let scene = match &level.scene_override {
                Some(scene) => timed_override(&mut view.timed_override, scene, level.time),
                None => timed_scene(&mut view.timed, level),
            };
            let drawn_at = scene.constants.view.time;
            let targets = &view.targets;
            let exposure = &mut view.exposure;
            let label_probe = &mut view.label_probe;
            let queries = &mut view.instance_queries;
            let gate = &mut view.gate;
            let was_shown = view.shown;
            let warm_targets = view.warm.as_ref();
            let drawn = with_error_scope(gpu, || {
                // The frame writes the uniform ring and the instance records
                // from offset 0 with `Queue::write_buffer`, which lands at
                // the next submit, before any of its commands: two views on
                // one encoder (a split) would both draw with the last one's.
                // So what the encoder holds is submitted before this view's
                // frame and its frame after (`object_view::submit_through`).
                let _prefix = crate::render::views::render_object_view::submit_measured(gpu, encoder);
                // The placed cloth as `advance_level` stepped it, over its
                // meshes where the drawn scene holds them (`effects::cloth`:
                // an edit's patched scene shares the loaded meshes).
                level.scene.cloth.write(gpu, &mut caches.meshes, scene);
                // Halo 3's auto exposure: what has come back of earlier
                // frames' exposure surfaces steps the meter, then this
                // frame's surface is copied for a later frame.
                // Until the view is first shown (FIRST-FRAME), the meter
                // snaps to the converged exposure instead, and the view
                // waits for it: a still camera's first frame shows the
                // settled exposure, not a ramp.
                // Debug frames with no exposure pass cannot supply a meter
                // reading. An edited scene also uses scene_override, and
                // still has the complete game frame including the meter.
                let meter = level.frame.target_named(crate::render::views::render_player_view::EXPOSURE_TARGET_NAME).is_some();
                let halo3 = level.scene.halo3.as_ref().filter(|_| meter);
                let mut exposure_settled = true;
                if let Some(halo3) = halo3 {
                    let measured = exposure.collect(gpu);
                    if was_shown {
                        halo3.state.meter_exposure(&measured);
                    } else {
                        exposure_settled = halo3.state.snap_exposure(&measured);
                    }
                }
                // Reach's, the same meter over its own exposure surface
                // (`reach::level_frame::exposure_shader`).
                let reach = level.scene.reach.as_ref().filter(|_| meter);
                if let Some(reach) = reach {
                    let measured = exposure.collect(gpu);
                    if was_shown {
                        reach.meter_exposure(&measured);
                    } else {
                        exposure_settled = reach.snap_exposure(&measured);
                        // Reach distributes its current exposure to the
                        // materials at frame construction, before prepare.
                        // Apply this snap before recording its measurement.
                        reach.view_camera_fx();
                    }
                }
                // Halo 4's and H2AMP's (H4-EXPOSURE), over their own surface
                // and `calculate_new_value` (`games::halo4::exposure`).
                let halo4 = level.scene.halo4.as_ref().filter(|_| meter);
                if let Some(halo4) = halo4 {
                    let measured = exposure.collect(gpu);
                    if was_shown {
                        halo4.meter_exposure(&measured);
                    } else {
                        exposure_settled = halo4.snap_exposure(&measured);
                    }
                }
                // Shown only once a frame leaves nothing out (POP-IN): until
                // then each frame also asks for every cluster's draws.
                let order = level.scene.reach.as_ref().and_then(|r| r.instance_order.as_deref());
                if !was_shown && level.instance_queries && order.is_some() {
                    // Build the optional pipeline under the loading card.
                    queries.initialize(gpu, targets);
                }
                let stats = if was_shown && gate.shown() && level.instance_queries && level.scene_override.is_none()
                    && !crate::render::render::frame_caches_off("occlusion")
                    && let Some(order) = order
                    && queries.prepare(gpu, targets, order, &camera_view, &level.visible, available)
                {
                    let mut frame = level.frame.clone();
                    let mut visible = if queries.rejects_meshes() { level.visible.clone() } else { VisibleSet::default() };
                    queries.filter(&mut frame, &mut visible, order, &camera_view);
                    let selected = if queries.rejects_meshes() { &visible } else { &level.visible };
                    use crate::render::render::{ReachFrame, run_frame_with_reach};
                    run_frame_with_reach(gpu, &frame, scene, selected, caches, &camera_view, encoder, targets, Some(ReachFrame::Queries(queries, order)))
                } else {
                    queries.clear();
                    crate::render::views::render_view_present::gated_warm_frame(
                        gpu,
                        &level.frame,
                        scene,
                        &level.visible,
                        level.warm.as_deref(),
                        Some(&level.scene),
                        caches,
                        &camera_view,
                        encoder,
                        targets,
                        warm_targets.unwrap_or(targets),
                        Arc::as_ptr(&level.scene) as usize,
                        gate,
                        crate::render::views::render_object_view::submit_through,
                    )
                };
                if stats.picture_held {
                    // No pass ran. The scratch meter and depth can still
                    // belong to another view. Keep the previous picture
                    // intact, including its overlays.
                    return (stats, was_shown && view.pictured);
                }
                // During pipeline compilation a partially drawn view can
                // have a valid exposure surface containing only its sky.
                // Start the meter with complete scene measurements.
                if stats.draws_waiting == 0
                    && (halo3.is_some() || reach.is_some() || halo4.is_some_and(|h| h.exposure_stages.is_some()))
                    && let Some(texture) = crate::render::camera_fx_settings::exposure_texture(gpu, caches, &level.frame, targets)
                {
                    exposure.copy(gpu, encoder, &texture);
                }
                if !level.overlay.lines.is_empty() {
                    overlay
                        .get_or_insert_with(|| crate::render::render_debug::OverlayRenderer::new(gpu, targets.depth.format))
                        .draw(gpu, encoder, targets, &camera_view, &level.overlay);
                }
                // The labels' depth test: earlier frames' answers go to their
                // views, then this frame's is recorded.
                if let Some(probe) = label_probe.as_mut() {
                    probe.collect(gpu);
                }
                if let Some(request) = &level.label_probe {
                    label_probe
                        .get_or_insert_with(|| crate::render::render_debug_label_occlusion::LabelProbe::new(gpu))
                        .probe(gpu, encoder, targets, &camera_view, request);
                }
                let _submission = crate::render::views::render_object_view::submit_measured(gpu, encoder);
                #[cfg(any(test, feature = "test-support"))]
                let stats = FrameStats {
                    viewport_finish_us: stats.viewport_finish_us + _submission[0],
                    viewport_submit_us: stats.viewport_submit_us + _submission[1],
                    submissions: [_prefix, stats.submissions[1], _submission],
                    ..stats
                };
                (stats, gate.shown() && (was_shown || exposure_settled))
            });
            caches.set_owner(None);
            caches.set_view(None);
            match drawn {
                Ok((stats, shown)) => {
                    view.shown = shown;
                    if shown {
                        view.pictured = true;
                        view.held = None;
                    }
                    if let Some(place) = &level.gate {
                        // A whole draw can precede the first settled meter
                        // reading. The host must keep repainting until blit.
                        let mut current = gate.report();
                        current.shown = shown;
                        if view.host_gate.as_ref().is_none_or(|held| !Arc::ptr_eq(&held.0, place)) {
                            view.host_gate = Some(HostGate(Arc::clone(place)));
                        }
                        if let Some(host) = &view.host_gate {
                            host.write(current);
                        }
                    }
                    caches.end_frame();
                    report(crate::render::views::render_object_view::frame_problems(&stats).map(LevelProblem::Partial));
                    if !stats.picture_held {
                        self.last_level_time = Some(drawn_at);
                    }
                    self.last_stats = Some(stats);
                    self.last_level_view = Some(call.view);
                }
                Err(error) => {
                    if view.held.is_some() {
                        view.shown = false;
                    }
                    let error = error.to_string();
                    report(Some(LevelProblem::fatal(&error)));
                    view.level_failure = Some(error);
                }
            }
            return;
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("next host scene"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view.targets.hdr.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.05, g: 0.06, b: 0.08, a: 1.0 }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &view.targets.depth.view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(DEPTH_CLEAR),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: self.depth_format.has_stencil_aspect().then_some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0),
                        store: wgpu::StoreOp::Discard,
                    }),
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipelines.scene);
            pass.set_bind_group(0, &view.scene_group, &[]);
            pass.draw(0..36, 0..SCENE_INSTANCES);
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("next host tone map"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view.targets.ldr.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipelines.tonemap);
            pass.set_bind_group(0, &view.tonemap_group, &[]);
            pass.draw(0..3, 0..1);
        }
    }

    /// Keep view `id`'s targets and picture as if it were drawn in
    /// `frame_nr`: a level held under another one's loading card is not
    /// drawn, and must come back at once when that load is given up.
    pub fn keep_view(&mut self, id: u64, frame_nr: u64) {
        if let Some(view) = self.views.get_mut(&id) {
            view.last_frame = frame_nr;
        }
    }

    /// Make sure view `id` has targets of `size_px` (clamped to the device) and `hdr_format`,
    /// letting go of views not drawn for a while, and mark it drawn in
    /// `frame_nr`. False when nothing can be drawn: the pipelines or a
    /// view's targets failed.
    fn ensure_view(&mut self, id: u64, size_px: [u32; 2], frame_nr: u64, owner: Option<u64>, hdr_format: wgpu::TextureFormat) -> bool {
        if self.pipelines.is_err() || self.target_failure.is_some() {
            return false;
        }
        // Views not drawn for a while let go of their targets. This one is
        // wanted again: mark it first, or it goes with them.
        self.keep_view(id, frame_nr);
        self.views.retain(|_, view| view.last_frame + VIEW_KEEP_FRAMES >= frame_nr);
        self.forget_gone_views();
        let (Ok(pipelines), None) = (&self.pipelines, &self.target_failure) else {
            return false;
        };
        let max = self.gpu.limits.max_texture_dimension_2d.max(1);
        let size = [size_px[0].clamp(1, max), size_px[1].clamp(1, max)];
        if self.views.get(&id).is_none_or(|view| view.targets.size != size || view.targets.hdr.format != hdr_format) {
            match with_error_scope(&self.gpu, || self.make_view(pipelines, size, hdr_format)) {
                Ok(mut view) => {
                    if let Some(old) = self.views.remove(&id) {
                        // Keep the read-backs for a resize of the same
                        // scene. A format change starts a fresh meter.
                        if old.targets.hdr.format == hdr_format {
                            view.level = old.level;
                            view.exposure = old.exposure;
                            view.label_probe = old.label_probe;
                            view.shown = old.shown;
                            // What a level warmed up does not depend on the
                            // view's size. An object view has no hold here:
                            // its gate starts again, so its new target is
                            // not shown before it is drawn.
                            if view.level.strong_count() > 0 {
                                view.gate = old.gate;
                                view.warm = old.warm;
                            }
                        }
                        view.host_gate = old.host_gate;
                        // The normalized blit scales the previous LDR to
                        // any new size. A second resize during warm-up must
                        // carry the original hold, never an empty target.
                        view.held = if old.pictured && old.shown {
                            Some(HeldPicture { texture: old.targets.ldr, group: old.blit_group })
                        } else {
                            old.held
                        };
                    }
                    self.views.insert(id, view);
                }
                Err(error) => {
                    self.target_failure = Some(error.to_string());
                    self.views.clear();
                    return false;
                }
            }
        }
        match self.views.get_mut(&id) {
            Some(view) => {
                view.last_frame = frame_nr;
                view.owner = owner;
                true
            }
            None => false,
        }
    }

    /// Render an object view's draws (SW-1, `object_view`) into view
    /// `view`'s targets on `encoder`, each draw's stages registered the first
    /// time it draws, and write what the frame did to the object's report.
    /// A draw that met a validation error draws no more; another model's
    /// draws are not stopped by it.
    pub fn prepare_object(&mut self, object: &ObjectFrame, view: u64, size_px: [u32; 2], frame_nr: u64, owner: Option<u64>, encoder: &mut wgpu::CommandEncoder) {
        self.release_queued();
        if !self.ensure_view(view, size_px, frame_nr, owner, HDR_FORMAT) {
            object.set_report(None, Some(self.failure().unwrap_or("the view's targets could not be made").to_owned()), 0);
            return;
        }
        if let Some(failure) = self.failed_draws.get(&object.draws_id) {
            object.set_report(None, Some(failure.clone()), 0);
            return;
        }
        let gpu = &self.gpu;
        let Some(targets) = self.views.get_mut(&view) else { return };
        targets.switch_level(None);
        targets.pictured = false;
        targets.held = None;
        let model = object.frame.geometry_id as usize;
        let preserve = targets.gate.is_for(model) && targets.gate.shown();
        if preserve && targets.object_spare.is_none() {
            let size = targets.targets.size;
            let Ok(pipelines) = &self.pipelines else { return };
            let spare = with_error_scope(gpu, || {
                let texture = self.texture("object preview spare", size, LDR_FORMAT, COLOR_TARGET_USAGE);
                let group = self.blit_group(pipelines, &texture);
                HeldPicture { texture, group }
            });
            match spare {
                Ok(picture) => self.views.get_mut(&view).expect("the view exists").object_spare = Some(picture),
                Err(error) => {
                    object.set_report(None, Some(error.to_string()), 0);
                    return;
                }
            }
        }
        let caches = self.caches.get_or_insert_with(|| new_caches(gpu, self.repaint.as_ref(), self.decoders, self.tag_host.as_ref()));
        // Its stages are the tab's, as what its frame takes is.
        caches.set_owner(owner);
        if self.registered_draws.insert(object.draws_id) {
            for draw in object.draws.iter() {
                draw.register(&mut caches.shaders);
            }
        }
        // The loading card counts the model's shaders from what the cache
        // held before its first frame (`present`).
        if let Some(targets) = self.views.get_mut(&view) {
            if preserve {
                targets.swap_object_picture();
            } else {
                targets.shown = false;
                targets.gate.count_shaders_from(model, caches.pipelines.held_and_pending().0);
            }
        }
        let Some(targets) = self.views.get(&view).map(|view| &view.targets) else {
            caches.set_owner(None);
            return;
        };
        caches.set_view(Some(view));
        // A draw that panics is caught, as the GL preview caught one
        // (`model_gl_failure`): unwinding through egui's paint would take
        // the app down. Its error scopes pop as they unwind; what it
        // recorded on egui's encoder is dropped unsubmitted, a fresh
        // encoder in its place; and its draws draw no more.
        let drawn = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| with_error_scope(gpu, || draw_object(gpu, object, caches, encoder, targets))));
        let drawn = match drawn {
            Ok(drawn) => drawn.map_err(|error| error.to_string()),
            Err(panic) => {
                *encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("object view") });
                Err(format!("drawing this panicked: {}", panic_detail(panic.as_ref())))
            }
        };
        caches.set_view(None);
        // What this tab waits for, never another's.
        let (held, pending) = caches.pipelines.held_and_pending();
        let textures = caches.textures.pending_here();
        caches.set_owner(None);
        // Shown once a frame of these draws leaves nothing out (POP-IN):
        // until then the view's loading card.
        if let Some(targets) = self.views.get_mut(&view) {
            if preserve && !drawn.as_ref().is_ok_and(|stats| !stats.picture_held) {
                targets.swap_object_picture();
            }
            if let Ok(stats) = &drawn && !targets.gate.shown() {
                targets.gate.note_shaders(held, pending);
                targets.gate.note(model, stats, None, true, pending, textures);
                targets.shown = targets.gate.shown();
            }
        }
        match drawn {
            Ok(stats) => {
                caches.end_frame();
                object.set_report(Some(stats.clone()), None, pending);
                object.set_shown(self.views.get(&view).is_some_and(|v| v.shown));
                if let Some(v) = self.views.get(&view) {
                    object.set_shaders(v.gate.report().shaders);
                }
                self.object_stats.insert(view, stats);
            }
            Err(failure) => {
                object.set_report(None, Some(failure.clone()), 0);
                self.failed_draws.insert(object.draws_id, failure);
            }
        }
    }

    /// Prepare a HUD view's frame, drawn inside the host's own pass by
    /// [`Self::paint_hud`]; what of it couldn't be made, each said once.
    pub fn prepare_hud(&mut self, frame: &HudFrame<'_>) -> Vec<String> {
        self.release_queued();
        let gpu = &self.gpu;
        let caches = self.caches.get_or_insert_with(|| new_caches(gpu, self.repaint.as_ref(), self.decoders, self.tag_host.as_ref()));
        let hud = self.hud.get_or_insert_with(|| HudRenderer::new(gpu));
        caches.begin_frame();
        caches.set_owner(frame.owner);
        hud.prepare(gpu, caches, frame);
        caches.set_owner(None);
        caches.end_frame();
        hud.take_notes()
    }

    /// Whether every retained HUD view drew everything it meant to. A
    /// capture of particular views should check their frame reports instead.
    #[cfg(any(test, feature = "test-support"))]
    pub fn hud_settled(&self) -> bool {
        self.hud.as_ref().is_none_or(HudRenderer::settled)
    }

    /// The report for this HUD callback's view and window frame.
    pub fn hud_view_report(&self, view: u64, frame: u64) -> Option<&HudViewReport> {
        self.hud.as_ref()?.report(view, frame)
    }

    /// Let go of the buffers of a HUD view the host no longer submits: its
    /// tab is hidden, or its pane moved to another window (view IDs must
    /// distinguish windows). Its owner keeps what it drew with in the shared
    /// caches, so a hidden HUD comes back whole on its first frame. Those go
    /// with the owner ([`Self::release_owner`]).
    pub fn forget_hud_view(&mut self, view: u64) {
        if let Some(hud) = &mut self.hud {
            hud.forget_view(view);
        }
    }

    /// Draw the HUD view `view`, last prepared, into `render_pass`.
    pub fn paint_hud(&self, view: u64, render_pass: &mut wgpu::RenderPass<'_>) {
        if let Some(hud) = &self.hud {
            hud.paint(view, render_pass);
        }
    }

    /// The views with targets alive.
    #[cfg(any(test, feature = "test-support"))]
    pub fn view_ids(&self) -> Vec<u64> {
        self.views.keys().copied().collect()
    }

    /// Whether the pipelines the caches were asked for are all built.
    #[cfg(any(test, feature = "test-support"))]
    pub fn pipelines_idle(&self) -> bool {
        self.pipelines_pending() == 0
    }

    /// Draw `view`'s LDR target into egui's pass, over the viewport egui set
    /// for the callback.
    pub fn paint(&self, view: u64, render_pass: &mut wgpu::RenderPass<'static>) {
        let (Ok(pipelines), None) = (&self.pipelines, &self.target_failure) else {
            return;
        };
        let Some(view) = self.views.get(&view) else {
            return;
        };
        // A level still building shows nothing of itself (POP-IN): the
        // picture held from the level before it, else the panel's loading
        // card, painted under the view.
        let group = match (&view.held, view.shown) {
            (_, true) => &view.blit_group,
            (Some(held), false) => &held.group,
            (None, false) => return,
        };
        render_pass.set_pipeline(&pipelines.blit);
        render_pass.set_bind_group(0, group, &[]);
        render_pass.draw(0..3, 0..1);
    }
}

/// A panic's message, for the view's failure note.
fn panic_detail(panic: &(dyn std::any::Any + Send)) -> &str {
    panic.downcast_ref::<String>().map(String::as_str).or_else(|| panic.downcast_ref::<&'static str>().copied()).unwrap_or("no message")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rasterizer::rasterizer_errors::GpuError;
    use crate::rasterizer::rasterizer_readback::read_back_rgba8;
    use crate::rasterizer::rasterizer_shader_definitions::{ShaderStage, StageSource};
    use crate::render::render_stages::{ClearValues, StageDesc, StageKind, TargetRef, TargetSet};
    use crate::render::views::render_player_view_halo4::STATIC_LIGHTING;
    use wgpu::TextureFormat::{Rg11b10Ufloat, Rgba16Float};

    fn clear_frame(packed_preference: bool, color: [f64; 4]) -> ViewCallback {
        let mut level = frame_at(&level(0.0), 0.0);
        level.frame = FrameDesc::default();
        let clear = |target| StageDesc {
            targets: TargetSet { color: vec![target], ..Default::default() },
            clear: Some(ClearValues { color: Some(color), depth: None, stencil: None }),
            ..Default::default()
        };
        let mut hdr = clear(TargetRef::Hdr);
        if packed_preference {
            hdr.kind = StageKind::Draw;
            hdr.entry = STATIC_LIGHTING;
        }
        level.frame.stages = vec![hdr, clear(TargetRef::Ldr)];
        level.warm = Some(Arc::new(WarmLevel { visible: VisibleSet::default(), frame: level.frame.clone() }));
        ViewCallback {
            view: 1,
            size_px: [8, 4],
            uniforms: SceneUniforms { view_proj: [0.0; 16], eye: [0.0; 4], light: [0.0; 4] },
            frame_nr: 1,
            level: Some(level),
            owner: None,
        }
    }

    fn prepare_frame(viewport: &mut ViewportResources, call: &ViewCallback) {
        let gpu = viewport.gpu.clone();
        with_error_scope(&gpu, || {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            viewport.prepare(call, &mut encoder);
            gpu.queue.submit([encoder.finish()]);
        }).expect("hosted frame validates");
        assert_eq!(viewport.failure(), None);
        assert_eq!(viewport.level_failure_of(call.view), None);
    }

    fn paint_frame(viewport: &ViewportResources, call: &ViewCallback) -> Vec<u8> {
        let gpu = &viewport.gpu;
        let output = with_error_scope(gpu, || {
            let output = viewport.texture("hosted test picture", call.size_px, LDR_FORMAT, COLOR_TARGET_USAGE);
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &output.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::GREEN), store: wgpu::StoreOp::Store },
                })],
                ..Default::default()
            }).forget_lifetime();
            viewport.paint(call.view, &mut pass);
            drop(pass);
            gpu.queue.submit([encoder.finish()]);
            output
        }).expect("hosted blit validates");
        read_back_rgba8(gpu, &output)
    }

    #[test]
    fn a_resize_holds_the_last_picture_while_the_next_lookup_decodes() {
        use blam_sim::bitmaps::bitmap_images::Image;
        use crate::render::color_grading_halo4::GradingLookup;
        use crate::render::render_instance::DrawableTags;
        use crate::render::render_mesh::{MeshEntry, MeshId};
        use crate::render::screen_postprocess_halo2::{screen_instance, screen_quad};
        use crate::render::screen_postprocess_halo4::BloomGrading;
        use crate::render::views::object_view_halo4::{COMPOSITE, H4Composite, H4CompositeSettings, grading_texture, set_level_composite};
        use crate::render_methods::render_method_submit::{MaterialEntry, MaterialId};

        let Some(gpu) = crate::harness::device::gpu_for("resize during grading upload") else { return };
        let mut viewport = ViewportResources::new(gpu, LDR_FORMAT);
        let mut call = clear_frame(false, [1.0, 0.0, 0.0, 1.0]);
        let level = call.level.as_mut().unwrap();
        level.warm = None;
        let settings = H4CompositeSettings::new(&Default::default(), None);
        let scene = &mut Arc::get_mut(&mut level.scene).expect("unique scene").scene;
        scene.meshes.push(MeshEntry { desc: screen_quad(&[MaterialId(0)]) });
        scene.instances.push(screen_instance(MeshId(0)));
        scene.materials.push(MaterialEntry { passes: Arc::new(H4Composite::for_level(&settings, None, None, false)) });
        level.visible.instances.push((0, 1.0));
        prepare_frame(&mut viewport, &call);
        let red = [255, 0, 0, 255];
        assert_eq!(paint_frame(&viewport, &call), red.repeat(32));
        let old_picture = viewport.views[&call.view].targets.ldr.texture.clone();

        let (done, ready) = std::sync::mpsc::channel();
        viewport.repaint_on_pipelines(Arc::new(move || { let _ = done.send(()); }));
        viewport.decode_textures_on_workers(1);
        let blue = [0, 0, 255, 255];
        let lookup = GradingLookup {
            texture: grading_texture(Some(Arc::new(Image::volume_of(1, 1, 1, blue.to_vec())))),
            bloom: BloomGrading::from_rgba([1; 3], &blue, [0.0; 3], [0.5; 3]),
        };
        let stage = &mut call.level.as_mut().unwrap().frame.stages[1];
        stage.entry = COMPOSITE;
        stage.select.tags = DrawableTags::SCREEN;
        set_level_composite(stage, settings.filmic, &[(&lookup, 1.0)], &Default::default(), None);
        call.size_px = [13, 7];
        call.frame_nr += 1;
        prepare_frame(&mut viewport, &call);
        let waiting = viewport.last_stats().unwrap();
        assert!(waiting.picture_held && waiting.waiting_textures > 0, "{waiting:?}");
        assert_eq!(paint_frame(&viewport, &call), red.repeat(13 * 7));
        assert_eq!(viewport.views[&call.view].held.as_ref().unwrap().texture.texture, old_picture);
        // A second resize while waiting must not replace the original hold
        // with the unwritten LDR of the intermediate size.
        call.size_px = [5, 3];
        assert!(viewport.ensure_view(call.view, call.size_px, call.frame_nr, call.owner, HDR_FORMAT));
        assert_eq!(paint_frame(&viewport, &call), red.repeat(15));
        ready.recv_timeout(std::time::Duration::from_secs(30)).expect("a pipeline or the lookup landed");
        for _ in 0..12 {
            call.frame_nr += 1;
            prepare_frame(&mut viewport, &call);
            if viewport.views[&call.view].shown {
                break;
            }
            viewport.caches.as_ref().unwrap().pipelines.wait_idle();
            if viewport.caches.as_ref().unwrap().textures.pending() != 0 {
                ready.recv_timeout(std::time::Duration::from_secs(30)).expect("the lookup decoded");
            }
        }
        assert!(viewport.views[&call.view].held.is_none());
        assert_eq!(paint_frame(&viewport, &call), blue.repeat(15));
    }

    /// `call`'s frame with one more full-screen stage, whose shader a fresh
    /// viewport has yet to build; `listed`: whether the frame names it.
    fn with_screen_shader(mut call: ViewCallback, listed: bool) -> ViewCallback {
        let frame = &mut call.level.as_mut().expect("a level's frame").frame;
        let shader = ShaderStage {
            label: "hosted resize test",
            source: StageSource::Wgsl("@fragment fn fs() -> @location(0) vec4f { return vec4f(0.0, 1.0, 0.0, 1.0); }".into()),
            entry: "fs".into(),
        };
        frame.stages.push(StageDesc {
            name: "hosted resize test",
            kind: StageKind::FullScreen(shader.id()),
            targets: TargetSet { color: vec![TargetRef::Hdr], ..Default::default() },
            ..Default::default()
        });
        if listed {
            frame.shaders.push(shader);
        }
        call
    }

    /// A level's warm-up goes on through a resize, and a level already
    /// shown draws at its new size at once. An object view keeps no picture
    /// over a resize, so its gate closes with the old target.
    #[test]
    fn a_resize_keeps_a_levels_warm_up_and_closes_an_objects_gate() {
        let Some(gpu) = crate::harness::device::gpu_for("a resize during the warm-up") else { return };
        let mut viewport = ViewportResources::new(gpu, LDR_FORMAT);
        let blue = [0, 0, 255, 255];
        let mut call = with_screen_shader(clear_frame(false, [0.0, 0.0, 1.0, 1.0]), true);
        prepare_frame(&mut viewport, &call);
        let waiting = &viewport.views[&call.view];
        assert!(!waiting.shown && !waiting.gate.shown(), "the first request for a pipeline waits");
        let gate = waiting.gate;
        assert_ne!(gate, crate::render::views::render_view_present::PresentGate::default());
        let warm = waiting.warm.as_ref().unwrap().hdr.texture.clone();
        assert!(viewport.ensure_view(call.view, [13, 7], call.frame_nr, call.owner, HDR_FORMAT));
        let resized = &viewport.views[&call.view];
        assert_eq!(resized.targets.size, [13, 7]);
        assert_eq!(resized.gate, gate, "the warm-up goes on where it was");
        assert_eq!(resized.warm.as_ref().unwrap().hdr.texture, warm);

        viewport.caches.as_ref().unwrap().pipelines.wait_idle();
        for size in [[13, 7], [5, 3], [8, 4]] {
            call.size_px = size;
            call.frame_nr += 1;
            prepare_frame(&mut viewport, &call);
            let view = &viewport.views[&call.view];
            assert!(view.shown && view.pictured && view.held.is_none(), "{size:?} draws whole at once");
            assert_eq!(paint_frame(&viewport, &call), blue.repeat((size[0] * size[1]) as usize));
        }

        let object = 2;
        assert!(viewport.ensure_view(object, [8, 4], call.frame_nr, None, HDR_FORMAT));
        let view = viewport.views.get_mut(&object).unwrap();
        view.gate.note(7, &FrameStats::default(), None, true, 0, 0);
        assert!(view.gate.shown());
        assert!(viewport.ensure_view(object, [4, 4], call.frame_nr, None, HDR_FORMAT));
        assert!(!viewport.views[&object].gate.shown());
    }

    /// A view let go of closes the gate its host reads, so the host shows
    /// its loading card over the view made in its place. A view kept, or
    /// the one being drawn, is not let go of.
    #[test]
    fn a_view_let_go_of_closes_its_hosts_gate_and_a_kept_one_stays() {
        let Some(gpu) = crate::harness::device::gpu_for("a held view during a switch") else { return };
        let mut viewport = ViewportResources::new(gpu, LDR_FORMAT);
        let mut held = clear_frame(false, [1.0, 0.0, 0.0, 1.0]);
        let gate: Arc<std::sync::Mutex<crate::render::views::render_view_present::GateReport>> = Arc::default();
        held.level.as_mut().unwrap().gate = Some(Arc::clone(&gate));
        let shown = || gate.lock().unwrap().shown;
        prepare_frame(&mut viewport, &held);
        assert!(shown());
        let picture = viewport.views[&held.view].targets.ldr.texture.clone();

        // Another view draws for longer than an undrawn view is kept.
        let mut other = clear_frame(false, [0.0, 0.0, 1.0, 1.0]);
        other.view = 2;
        for frame_nr in [100, 200, 300] {
            viewport.keep_view(held.view, frame_nr);
            other.frame_nr = frame_nr;
            prepare_frame(&mut viewport, &other);
        }
        assert!(shown());
        assert_eq!(paint_frame(&viewport, &held), [255, 0, 0, 255].repeat(32));

        // Long undrawn, but drawn before anything else is: only the other
        // view goes.
        held.frame_nr = other.frame_nr + VIEW_KEEP_FRAMES + 1;
        prepare_frame(&mut viewport, &held);
        assert_eq!(viewport.views[&held.view].targets.ldr.texture, picture);
        assert!(shown() && !viewport.views.contains_key(&other.view));

        // Nothing kept it: its picture goes, and its host's gate with it.
        other.frame_nr = held.frame_nr + VIEW_KEEP_FRAMES + 1;
        prepare_frame(&mut viewport, &other);
        assert!(!viewport.views.contains_key(&held.view));
        assert!(!shown());
        held.frame_nr = other.frame_nr;
        prepare_frame(&mut viewport, &held);
        assert!(shown());
    }

    /// An omission is told from a level that cannot be drawn: only the
    /// second stops a host that waits to show it.
    #[test]
    fn a_level_problem_says_whether_the_level_can_still_be_shown() {
        let Some(gpu) = crate::harness::device::gpu_for("a level's problems") else { return };
        let mut viewport = ViewportResources::new(gpu, LDR_FORMAT);
        let problems: Arc<std::sync::Mutex<Option<LevelProblem>>> = Arc::default();
        let said = || problems.lock().unwrap().clone();
        let prepare = |viewport: &mut ViewportResources, call: &ViewCallback| {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            viewport.prepare(call, &mut encoder);
            gpu.queue.submit([encoder.finish()]);
        };
        let mut whole = clear_frame(false, [0.0, 0.0, 1.0, 1.0]);
        whole.level.as_mut().unwrap().problems = Some(Arc::clone(&problems));
        prepare(&mut viewport, &whole);
        assert_eq!(said(), None);

        // A stage whose shader the frame does not list is left out.
        let mut omitted = with_screen_shader(clear_frame(false, [0.0, 0.0, 1.0, 1.0]), false);
        omitted.level.as_mut().unwrap().problems = Some(Arc::clone(&problems));
        prepare(&mut viewport, &omitted);
        let problem = said().expect("the omission is reported");
        assert!(!problem.is_fatal() && problem.text().contains("hosted resize test"), "{problem:?}");
        assert!(viewport.views[&omitted.view].shown, "the rest of the level is shown");

        viewport.views.get_mut(&omitted.view).unwrap().level_failure = Some("frame refused".into());
        prepare(&mut viewport, &omitted);
        assert_eq!(said(), Some(LevelProblem::fatal("frame refused")));

        prepare(&mut viewport, &whole);
        assert_eq!(said(), None, "another level draws again");
        viewport.target_failure = Some("no memory".into());
        prepare(&mut viewport, &whole);
        let problem = said().expect("the missing targets are reported");
        assert!(problem.is_fatal() && problem.text().contains("no memory"), "{problem:?}");
    }

    #[test]
    fn a_recovered_auto_level_measures_the_new_view_before_showing() {
        use crate::main::main_game::{LevelRequest, LoadedLevel, load_level};
        use crate::render::render::{LevelMoment, advance_level};
        use crate::render::render_debug_structure::DebugColour;
        use crate::render::render_layer_filter::{LevelLayers, layered_frame, visible_level_layered};
        use blam_sim::structures::cluster_partitions::engine_point;
        use blam_tags::game::GameId;

        let game = GameId::Halo4;
        let tags = crate::render::render::level_tests::kit_tags(game);
        let file = tags.join("levels/multi/ca_gore_valley/ca_gore_valley.scenario");
        if !file.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_H4EK", &file);
            return;
        }
        let Some(original) = crate::harness::device::gpu_for("recovered auto exposure") else { return };
        let replacement = Gpu::windowless_with_features(Gpu::WANTED - wgpu::Features::RG11B10UFLOAT_RENDERABLE).expect("a replacement GPU");
        assert_ne!(replacement.id, original.id);
        let load = || load_level(LevelRequest {
            host: crate::host::test_host(),
            tags_root: tags.clone(),
            kit_root: None,
            game,
            definitions_root: blam_tags::test_kits::definitions_root(),
            scenario: r"levels\multi\ca_gore_valley\ca_gore_valley".into(),
            document: None,
            selection: None,
        }).expect("Gore Valley loads");
        let first_picture = |gpu: &Gpu, loaded: &LoadedLevel, camera: FlyingCamera, size, patched: bool| {
            let mut viewport = ViewportResources::new(gpu, LDR_FORMAT);
            let mut call = clear_frame(false, [0.0; 4]);
            let visible = visible_level_layered(&loaded.level, &loaded.scene, &camera, size, false, &mut Default::default(), LevelLayers::ALL_ON);
            advance_level(&loaded.scene, &camera, size, LevelMoment::still(0.0));
            let mut level = frame_at(&loaded.scene, 0.0);
            level.camera = camera;
            level.visible = visible.visible;
            // The editor supplies a scene override after a live transform edit.
            // Here all the transforms are identical, so every pixel must match.
            level.scene_override = patched.then(|| Arc::new(scene_at(&loaded.scene.scene, 0.0)));
            let report = Arc::default();
            level.gate = Some(Arc::clone(&report));
            call.size_px = size;
            call.level = Some(level);
            let part = loaded.scene.halo4.as_ref().unwrap();
            assert!(part.camera_fx.as_ref().unwrap().values(None).exposure.auto && part.exposure_stages.is_some());
            let mut complete = 0;
            for frame_nr in 1..=128 {
                call.frame_nr = frame_nr;
                call.level.as_mut().unwrap().frame = layered_frame(&loaded.scene, DebugColour::Game, LevelLayers::ALL_ON);
                prepare_frame(&mut viewport, &call);
                gpu.wait_idle();
                let stats = viewport.last_stats().unwrap();
                let shown = report.lock().unwrap().shown;
                assert_eq!(shown, viewport.views[&call.view].shown);
                if !stats.picture_held && stats.draws_waiting == 0 {
                    complete += 1;
                    if complete == 1 {
                        assert!(!shown, "a complete draw precedes the first exposure read-back");
                    }
                }
                if shown {
                    let meter = part.exposure_meter.lock().unwrap();
                    let meter = meter.as_ref().expect("the view metered its own scene");
                    assert!(meter.settled && complete > 1);
                    eprintln!("Gore Valley {size:?} at {:?}: {} stops, {complete} complete frames, patched {patched}", camera.position, meter.exposure);
                    return (meter.exposure, paint_frame(&viewport, &call));
                }
                viewport.caches.as_ref().unwrap().pipelines.wait_idle();
            }
            panic!("the hosted exposure never settled: {:?}", viewport.last_stats());
        };
        let bright = FlyingCamera { position: engine_point([-29.86, -2.83, -2.1]), yaw: 0.0, pitch: 0.0, fov_y: 1.0, speed: 1.0 };
        let dark = FlyingCamera { position: engine_point([-20.0, 19.0, -1.0]), yaw: std::f32::consts::PI, ..bright };
        let scene = load();
        let reference = load();
        for size in [[640, 360], [480, 270]] {
            let (snow, _) = first_picture(original, &scene, bright, size, false);
            let (resumed, picture) = first_picture(&replacement, &scene, dark, size, false);
            let (edited, edit_picture) = first_picture(&replacement, &scene, dark, size, true);
            // A synchronous settle at the same resolution provides the
            // reference independently of the hosted read-back queue. The
            // two sizes have different /64 bloom and meter inputs.
            let visible = visible_level_layered(&reference.level, &reference.scene, &dark, size, false, &mut Default::default(), LevelLayers::ALL_ON);
            advance_level(&reference.scene, &dark, size, LevelMoment::still(0.0));
            let part = reference.scene.halo4.as_ref().unwrap();
            *part.exposure_meter.lock().unwrap() = None;
            let mut caches = ResourceCaches::new(&replacement, Budget::default());
            let targets = SceneTargets::new(&replacement, size);
            let expected = part.settle_exposure(|_| {
                let frame = layered_frame(&reference.scene, DebugColour::Game, LevelLayers::ALL_ON);
                crate::render::render::draw_until_ready(&replacement, &frame, &reference.scene.scene, &visible.visible, &mut caches, &dark.view(size), &targets);
                crate::render::camera_fx_settings::read_exposure(&replacement, &mut caches, &frame, &targets)
            }).expect("the still view meters");
            *part.exposure_meter.lock().unwrap() = None;
            let (fresh, control) = first_picture(&replacement, &reference, dark, size, false);
            assert_eq!(fresh, expected, "the hosted view agrees with synchronous metering at {size:?}");
            assert_eq!(snow, -0.5);
            assert!(fresh > snow, "the two views require different exposures: {fresh}, {snow}");
            if size == [640, 360] {
                // The brightening measured by Baboon's 640×360 interior fixture.
                assert!(fresh > 0.1, "{fresh}");
            }
            for (stops, image) in [(resumed, picture), (edited, edit_picture)] {
                assert_eq!(stops, fresh);
                assert_eq!(image.len(), control.len());
                assert_eq!(image.iter().zip(&control).filter(|(left, right)| left != right).count(), 0);
            }
        }
    }

    #[test]
    fn hosted_same_size_hdr_switch_holds_picture_and_reuses_new_targets() {
        let Some(gpu) = crate::harness::device::gpu_for("hosted_same_size_hdr_switch_holds_picture_and_reuses_new_targets") else { return };
        if !gpu.packed_hdr_targets() {
            eprintln!("skipped: the device cannot render packed HDR");
            return;
        }
        let mut viewport = ViewportResources::new(gpu, LDR_FORMAT);
        let legacy = clear_frame(false, [1.0, 0.0, 0.0, 1.0]);
        let red = [255, 0, 0, 255].repeat(32);
        let blue = [0, 0, 255, 255].repeat(32);
        prepare_frame(&mut viewport, &legacy);
        let old = &viewport.views[&legacy.view];
        assert!(old.shown);
        assert_eq!(old.targets.hdr.format, Rgba16Float);
        assert_eq!(old.warm.as_ref().unwrap().hdr.format, Rgba16Float);
        assert_eq!(paint_frame(&viewport, &legacy), red);
        let old_picture = old.targets.ldr.texture.clone();

        let mut packed = clear_frame(true, [0.0, 0.0, 1.0, 1.0]);
        packed.frame_nr += 1;
        let frame = &mut packed.level.as_mut().unwrap().frame;
        let shader = ShaderStage {
            label: "hosted HDR switch test",
            source: StageSource::Wgsl("@fragment fn fs() -> @location(0) vec4f { return vec4f(0.0, 0.0, 1.0, 1.0); }".into()),
            entry: "fs".into(),
        };
        // The warm-up's first request always returns Pending, even if its
        // worker finishes before the foreground frame requests it again.
        frame.stages.push(StageDesc {
            name: "hosted HDR switch test",
            kind: StageKind::FullScreen(shader.id()),
            targets: TargetSet { color: vec![TargetRef::Hdr], ..Default::default() },
            ..Default::default()
        });
        frame.shaders.push(shader);
        viewport.views.get_mut(&legacy.view).unwrap().level_failure = Some("old frame failed".into());
        prepare_frame(&mut viewport, &packed);
        let waiting = &viewport.views[&packed.view];
        assert_eq!(waiting.targets.size, legacy.size_px);
        assert_eq!(waiting.targets.hdr.format, Rg11b10Ufloat);
        assert_ne!(waiting.targets.ldr.texture, old_picture);
        assert_eq!(waiting.warm.as_ref().unwrap().hdr.format, Rg11b10Ufloat);
        assert!(!waiting.shown);
        assert_eq!(waiting.held.as_ref().unwrap().texture.texture, old_picture);
        assert_eq!(paint_frame(&viewport, &packed), red);
        let packed_hdr = waiting.targets.hdr.texture.clone();
        let packed_warm_hdr = waiting.warm.as_ref().unwrap().hdr.texture.clone();

        viewport.caches.as_ref().unwrap().pipelines.wait_idle();
        packed.frame_nr += 1;
        prepare_frame(&mut viewport, &packed);
        let shown = &viewport.views[&packed.view];
        assert!(shown.shown);
        assert!(shown.held.is_none());
        assert_eq!(shown.targets.hdr.texture, packed_hdr);
        assert_eq!(shown.warm.as_ref().unwrap().hdr.texture, packed_warm_hdr);
        assert_eq!(viewport.last_stats().unwrap().pipelines_failed, 0);
        assert_eq!(paint_frame(&viewport, &packed), blue);

        packed.level = None;
        packed.frame_nr += 1;
        prepare_frame(&mut viewport, &packed);
        let synthetic = &viewport.views[&packed.view];
        assert!(synthetic.shown && synthetic.held.is_none());
        assert_eq!(synthetic.targets.hdr.format, Rgba16Float);
    }

    #[test]
    fn a_level_failure_stops_only_that_scene_on_those_attachments() {
        let Some(gpu) = crate::harness::device::gpu_for("a_level_failure_stops_only_that_scene_on_those_attachments") else { return };
        let mut viewport = ViewportResources::new(gpu, LDR_FORMAT);
        let mut old = clear_frame(true, [1.0, 0.0, 0.0, 1.0]);
        prepare_frame(&mut viewport, &old);
        let view = viewport.views.get_mut(&old.view).unwrap();
        let original = view.targets.hdr.texture.clone();
        view.level_failure = Some("failed scene".into());
        old.frame_nr += 1;
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        viewport.prepare(&old, &mut encoder);
        gpu.queue.submit([encoder.finish()]);
        assert_eq!(viewport.level_failure_of(old.view), Some("failed scene"));
        assert_eq!(paint_frame(&viewport, &old), [255, 0, 0, 255].repeat(32));

        let mut next = clear_frame(true, [0.0, 0.0, 1.0, 1.0]);
        next.frame_nr = old.frame_nr + 1;
        prepare_frame(&mut viewport, &next);
        assert_eq!(viewport.views[&next.view].targets.hdr.texture, original);
        assert_eq!(paint_frame(&viewport, &next), [0, 0, 255, 255].repeat(32));

        viewport.views.get_mut(&next.view).unwrap().level_failure = Some("failed size".into());
        next.size_px = [4, 4];
        next.frame_nr += 1;
        prepare_frame(&mut viewport, &next);
        assert_ne!(viewport.views[&next.view].targets.hdr.texture, original);
        assert_eq!(paint_frame(&viewport, &next), [0, 0, 255, 255].repeat(16));
    }

    #[test]
    fn hosted_packed_preference_falls_back_on_a_replacement_without_the_feature() {
        let gpu = match Gpu::windowless_with_features(Gpu::WANTED - wgpu::Features::RG11B10UFLOAT_RENDERABLE) {
            Ok(gpu) => gpu,
            Err(GpuError::NoAdapter) => {
                eprintln!("skipped: no wgpu adapter");
                return;
            }
            Err(error) => panic!("the replacement device should open: {error}"),
        };
        assert!(!gpu.packed_hdr_targets());
        let requested = clear_frame(true, [0.0, 0.0, 1.0, 1.0]);
        let frame = &requested.level.as_ref().unwrap().frame;
        if let Some(original) = crate::harness::device::gpu().filter(|gpu| gpu.packed_hdr_targets()) {
            assert_ne!(gpu.id, original.id);
            assert_eq!(frame.hdr_format(original), Rg11b10Ufloat);
        }
        let mut viewport = ViewportResources::new(&gpu, LDR_FORMAT);
        prepare_frame(&mut viewport, &requested);
        let view = &viewport.views[&requested.view];
        assert_eq!(view.targets.hdr.format, Rgba16Float);
        assert_eq!(view.warm.as_ref().unwrap().hdr.format, Rgba16Float);
        assert!(view.shown);
        assert_eq!(paint_frame(&viewport, &requested), [0, 0, 255, 255].repeat(32));
    }

    #[test]
    fn scene_uniforms_are_the_size_the_layout_declares() {
        let uniforms = SceneUniforms { view_proj: [0.0; 16], eye: [0.0; 4], light: [0.0; 4] };
        assert_eq!(uniforms.bytes().len() as u64, SCENE_UNIFORM_BYTES);
    }

    fn level(time: f32) -> Arc<LevelScene> {
        use crate::render::render_visibility::LevelWalk;
        let mut scene = Scene::default();
        scene.constants.view.time = time;
        Arc::new(LevelScene {
            scene,
            meshes: Vec::new(),
            origins: Vec::new(),
            material_base: Vec::new(),
            cluster_counts: Vec::new(),
            bucket_instances: Default::default(),
            halo3: None,
            reach: None,
            halo4: None,
            halo2: None,
            ce: None,
            walk: LevelWalk::default(),
            cloth: Default::default(),
        })
    }

    fn frame_at(scene: &Arc<LevelScene>, time: f32) -> LevelFrame {
        LevelFrame {
            instance_queries: false,
            scene: Arc::clone(scene),
            frame: crate::render::render_debug_structure::debug_frame(Default::default()),
            visible: VisibleSet::default(),
            camera: FlyingCamera::default(),
            time,
            overlay: Default::default(),
            scene_override: None,
            label_probe: None,
            warm: None,
            gate: None,
            problems: None,
        }
    }

    /// The level's own scene draws at its own time (no copy); another time
    /// draws the view's copy with that time, kept and retimed while the
    /// level stays, made again for a new level.
    #[test]
    fn a_level_draws_at_its_moment() {
        let first = level(0.0);
        let mut held = None;
        let own = frame_at(&first, 0.0);
        assert!(std::ptr::eq(timed_scene(&mut held, &own), &first.scene), "time 0: the level's own scene");
        assert!(held.is_none(), "no copy at the level's own time");
        let later = frame_at(&first, 2.5);
        assert_eq!(timed_scene(&mut held, &later).constants.view.time, 2.5);
        let copy = held.as_ref().map(|(_, s)| s as *const Scene).expect("a copy");
        assert_eq!(first.scene.constants.view.time, 0.0, "the level itself is untouched");
        let again = frame_at(&first, 4.0);
        let drawn = timed_scene(&mut held, &again);
        assert_eq!(drawn.constants.view.time, 4.0);
        assert!(std::ptr::eq(drawn, copy), "the same level keeps its copy");
        // Control: a new level makes a new copy at its own moment.
        let second = level(0.0);
        let other = frame_at(&second, 4.0);
        assert_eq!(timed_scene(&mut held, &other).constants.view.time, 4.0);
        assert!(held.as_ref().is_some_and(|(scene, _)| Arc::ptr_eq(scene, &second)));
    }

    #[test]
    fn the_viewport_shader_validates() {
        let module = naga::front::wgsl::parse_str(&format!("{SYNTHETIC_WGSL}{SCREEN_WGSL}")).expect("the viewport's WGSL parses");
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
            .validate(&module)
            .expect("the viewport's WGSL validates");
    }
}
