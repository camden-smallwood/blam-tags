//! [`WorldShot`]: a level or an object that is loaded, stepped and drawn as the
//! app does it, without a window.
//!
//! - **Load.** [`PreviewLoad`] over the game's editing kit, through the same
//!   `TagKit` as the app.
//! - **Clock.** The world goes in steps of 1/60 s, so that a moment is the same
//!   world however it was reached.
//! - **View.** Every picture opens its view anew: no fog, exposure or fade of
//!   the picture before reaches it, and one input drawn twice gives the same
//!   bytes.
//!
//! Everything read back has its lowest row first.

use std::sync::{Arc, OnceLock};

use blam_shade::shader_library::{ShaderLibrary, ShaderLibraryConfig};
use blam_sim::camera::flying_camera::FlyingCamera;
use blam_sim::decorators::decorator_placement_reach::Layout;
use blam_sim::game::game_rules::GameRules;
use blam_sim::game::world_clock::WorldClock;
use blam_sim::objects::object_placement::CreationOptions;
use blam_sim::render::camera_fx_settings::Measured;
use blam_sim::render::render_view::View;
use blam_sim::scenario::scenario_zone_sets::BspSelection;
use blam_sim::tag_files::object_load::ObjectLoadSettings;
use blam_sim::tag_files::test_kits::kit;
use blam_tags::game::GameId;
use blam_tags::math::floating_point_tools::half_to_f32;
use blam_tags::{TagKey, TagReadList};

use crate::cache::{Budget, ResourceCaches};
use crate::harness::{device, gates};
use crate::main::load_pool::{Cancel, LoadPool};
use crate::main::preview_load::{LevelRequest, LoadError, LoadOptions, LoadServices, LoadedPreview, ObjectRequest, PreviewLoad};
use crate::rasterizer::rasterizer_readback::{read_back, read_back_depth, unpack_rgba8_srgb};
use crate::rasterizer::rasterizer_render_targets::hdr_target_format;
use crate::rasterizer::{Gpu, GpuTexture, SceneTargets, read_back_hdr, read_back_rgba8, unpack_rg11b10};
use crate::render::render::{FrameStats, draw_target_until_ready, draw_until_ready};
use crate::render::render_frame_graph::{GraphCaps, target_sets};
use crate::render::render_frame_ids::TargetId;
use crate::render::render_layer_filter::LevelLayers;
use crate::render::render_plan::{FramePlan, ResolvedPasses, plan};
use crate::render::render_rules::RenderRules;
use crate::render::render_stages::{FrameDesc, HdrFormat, TargetRef};
use crate::render::render_structure::{level_camera, starting_camera};
use crate::render::render_studio::{Backdrop, DecoratorPage, RenderMode, ShownModel, StudioExposure, StudioInput, StudioLight, StudioSwitches};
use crate::render::render_world::{RenderWorld, WorldKind, WorldMoment};
use crate::render::views::render_view_frame::{FramePacket, OwnerId, ViewFrame, ViewId, ViewInput, ViewProblem, ViewState};

const STEPS_A_SECOND: f64 = 60.0;

/// Pictures a view may take until its exposure stands still. The rules jump to
/// where they come to rest, which takes a few.
const SETTLE_ROUNDS: u64 = 64;

/// The app frame of a shot's first picture. Rounds of one shot count on.
const APP_FRAME: u64 = 1;

/// A loaded world with a clock, drawn without a window.
pub struct WorldShot {
    pub preview: LoadedPreview,
    clock: WorldClock,
    /// Steps of 1/60 s so far.
    steps: u64,
    /// The camera of the last picture: what a game starts or culls by camera
    /// while time goes on.
    eye: Option<View>,
    /// `None` until the first picture: a frame that is only described needs no
    /// device.
    caches: Option<ResourceCaches>,
}

/// A finished picture. Rows from the lowest up.
pub struct Picture {
    pub size: [u32; 2],
    /// RGBA8, sRGB-encoded.
    pub ldr: Vec<u8>,
    /// Linear RGBA. `None`: the frame has no such target (Halo CE, Halo 2, the
    /// plain look).
    pub hdr: Option<Vec<f32>>,
    /// Reversed: 1 at the near plane.
    pub depth: Vec<f32>,
    pub stats: FrameStats,
    pub frame: Arc<ViewFrame>,
}

impl WorldShot {
    /// The level `scenario` (`\`-separated, without extension) of the game's
    /// editing kit. `None` (with a printed reason) when the kit or the GPU is
    /// missing; a kit that lacks the scenario or cannot load it fails the test.
    pub fn level(game: GameId, scenario: &str, selection: Option<BspSelection>) -> Option<Self> {
        Self::loaded(game, (b"scnr", scenario), |load, _| {
            load.level(LevelRequest {
                scenario: scenario.into(),
                selection,
                creation: CreationOptions::default(),
                previous: None,
                options: LoadOptions::default(),
            })
        })
    }

    /// One object of the kit on a page of its own; `None` as [`Self::level`].
    pub fn object(game: GameId, tag: (&[u8; 4], &str)) -> Option<Self> {
        Self::loaded(game, tag, |load, tag| {
            load.object(ObjectRequest {
                tag,
                settings: ObjectLoadSettings::default(),
                decorators: Layout::default(),
                options: LoadOptions::default(),
                foreign: None,
            })
        })
    }

    fn loaded(game: GameId, tag: (&[u8; 4], &str), load: impl FnOnce(PreviewLoad, TagKey) -> Result<LoadedPreview, LoadError>) -> Option<Self> {
        let _ = gates::kit_required(game);
        let Some(kit) = kit(game) else {
            gates::skip(game, "no editing kit");
            return None;
        };
        if device::gpu().is_none() {
            gates::skip(game, "no adapter");
            return None;
        }
        let name = tag.1;
        let tags = kit.tags();
        assert!(tags.exists(tag), "{game}: the kit has no {name}");
        let key = tags.key(tag).unwrap_or_else(|why| panic!("{game}: {name}: {why}"));
        let services = LoadServices {
            kit,
            shaders: shader_library(),
            sink: None,
            cancel: Cancel::default(),
            progress: Arc::default(),
            pool: LoadPool::for_app(),
        };
        let preview = load(PreviewLoad::new(services), key).unwrap_or_else(|why| panic!("{game}: {name}: {why}"));
        Some(Self::with_preview(preview))
    }

    /// A world made by the test.
    pub fn of(world: RenderWorld) -> Self {
        Self::with_preview(LoadedPreview {
            world,
            level: None,
            object: None,
            index: None,
            complete: true,
            reads: TagReadList::default(),
            steps: Vec::new(),
            notes: Vec::new(),
        })
    }

    fn with_preview(preview: LoadedPreview) -> Self {
        let clock = preview.world.assets.game.map_or_else(WorldClock::default, WorldClock::for_game);
        Self { preview, clock, steps: 0, eye: None, caches: None }
    }

    /// All layers, no overlay; an object on the page the app opens it with.
    pub fn input(&self, view: View) -> ViewInput {
        let studio = match self.preview.world.assets.kind {
            WorldKind::Level => None,
            WorldKind::Object => Some(Arc::new(object_page())),
        };
        everything_of(view, studio)
    }

    /// The camera the app opens this world with.
    pub fn opening_camera(&self) -> FlyingCamera {
        let assets = &self.preview.world.assets;
        match assets.kind {
            WorldKind::Level => self.preview.level.as_ref().map_or_else(
                || starting_camera(None, &assets.bounds), |level| level_camera(level, &assets.bounds),
            ),
            WorldKind::Object => FlyingCamera::framing(&assets.bounds, GameRules::of(assets.game).camera),
        }
    }

    /// Step the clock in 1/60 s steps to `time`. The world only goes forward.
    pub fn advance_to(&mut self, time: f64) {
        let steps = (time * STEPS_A_SECOND).round().max(0.0) as u64;
        assert!(steps >= self.steps, "the world is at {} s and does not go back to {time} s", self.time());
        let eye = self.eye.unwrap_or_else(|| self.opening_camera().view(GameRules::of(self.preview.world.assets.game).camera, [1280, 720]));
        while self.steps < steps {
            self.step(eye);
        }
    }

    fn time(&self) -> f64 {
        self.steps as f64 / STEPS_A_SECOND
    }

    fn step(&mut self, eye: View) {
        self.steps += 1;
        let elapsed = 1.0 / STEPS_A_SECOND;
        let step = self.clock.accept(elapsed, elapsed);
        let moment = WorldMoment { time: self.time(), dt: elapsed as f32, step };
        self.preview.world.step(&moment, &[eye]);
    }

    /// The app steps a world before it draws it for the first time.
    fn look_from(&mut self, eye: View) {
        self.eye = Some(eye);
        if self.steps == 0 {
            self.step(eye);
        }
    }

    /// The frame and nothing drawn: stage lists, visible sets, constants. Works
    /// without a GPU. It is the first of its view: a game that meters its
    /// exposure has not measured yet.
    pub fn frame(&mut self, input: &ViewInput) -> Arc<ViewFrame> {
        self.look_from(input.view);
        let world = &self.preview.world;
        view_frame(world, &mut new_view(world), input, &graph_caps(world, input.view.size))
    }

    /// Draws until no pipeline and texture is pending and exposure has settled.
    pub fn draw(&mut self, input: &ViewInput) -> Picture {
        self.draw_changed(input, |_| {})
    }

    /// Between completed stills all textures are eligible for eviction.
    #[cfg(test)]
    pub(crate) fn evict_images(&mut self) -> u64 {
        let caches = self.caches.as_mut().expect("draw the first picture before eviction");
        caches.textures.begin_frame(0);
        caches.textures.free_down_to(0).bytes
    }

    /// [`Self::draw`] of a frame that `change` had its way with: what a stage
    /// adds to the picture shows by leaving it out.
    pub fn draw_changed(&mut self, input: &ViewInput, change: impl FnOnce(&mut ViewFrame)) -> Picture {
        let gpu = drawing_gpu();
        let (mut state, frame) = self.settled(gpu, input);
        let mut frame = taken(&mut state, frame);
        change(&mut frame);

        let frame = Arc::new(frame);
        let out = SceneTargets::for_frame(gpu, frame.view.size, &frame.stages);
        let packet = self.preview.world.packet(Arc::clone(&frame), None, &state);
        let stats = draw_until_ready(gpu, &packet, opened(&mut self.caches, gpu), &out);
        let hdr = match frame.stages.hdr {
            HdrFormat::Unused => None,
            HdrFormat::Wide | HdrFormat::Srgb8 | HdrFormat::Packed => Some(read_back_hdr(gpu, &out.hdr).into_iter().map(half_to_f32).collect()),
        };
        Picture { size: out.size, ldr: read_back_rgba8(gpu, &out.ldr), hdr, depth: read_back_depth(gpu, &out.depth), stats, frame }
    }

    /// Any target of the frame instead of the picture, by id, whether or not a
    /// stage reads it: as many numbers a texel as its format has channels, as a
    /// shader reads them.
    pub fn target(&mut self, input: &ViewInput, target: TargetId) -> Vec<f32> {
        let gpu = drawing_gpu();
        let (state, frame) = self.settled(gpu, input);
        let out = SceneTargets::for_frame(gpu, frame.view.size, &frame.stages);
        let packet = self.preview.world.packet(frame, None, &state);
        let (stats, texture) = draw_target_until_ready(gpu, &packet, opened(&mut self.caches, gpu), &out, target);
        let Some(texture) = texture else {
            assert!(stats.errors.is_empty(), "drawing {}: {}", target.name(), stats.errors.join("\n"));
            panic!("the frame has no target {}", target.name());
        };
        for why in &stats.errors {
            eprintln!("{}: {why}", target.name());
        }
        texels(gpu, &texture)
    }

    /// A new view of the world whose exposure has come to rest, and its frame.
    fn settled(&mut self, gpu: &Gpu, input: &ViewInput) -> (ViewState, Arc<ViewFrame>) {
        self.look_from(input.view);
        let world = &self.preview.world;
        let caps = graph_caps(world, input.view.size);
        let mut state = new_view(world);
        let mut readings = Vec::new();
        for round in 0..SETTLE_ROUNDS {
            let frame = view_frame(world, &mut state, &at_app_frame(input, input.app_frame + round), &caps);
            if frame.exposure.settled {
                return (state, frame);
            }
            let at = frame.exposure.stops;
            let has_meter = frame.stages.targets.iter().any(|target| target.id == TargetId::Exposure);
            let out = SceneTargets::for_frame(gpu, frame.view.size, &frame.stages);
            let packet = world.packet(frame, None, &state);
            let (stats, meter) = draw_target_until_ready(gpu, &packet, opened(&mut self.caches, gpu), &out, TargetId::Exposure);
            assert!(stats.errors.is_empty(), "drawing exposure at {at} stops (round {}): {}", round + 1, stats.errors.join("\n"));
            let Some(meter) = meter else {
                assert!(!has_meter, "the frame declares an exposure target but did not draw it at {at} stops");
                // Fixed exposure needs the first frame's camera effects, but
                // has no meter to read.
                readings.push((at, None));
                continue;
            };
            let intensity = texels(gpu, &meter).first().copied().expect("the exposure target has no texels");
            assert!(intensity.is_finite(), "the exposure target read {intensity} at {at} stops (round {})", round + 1);
            readings.push((at, Some(intensity)));
            state.feedback.write(|report| report.measured.push(Measured { intensity, at }));
        }
        panic!("the exposure does not come to rest (stops, intensity): {readings:?}");
    }

    /// The frames of one new view whose light meter reads each of `measured` in
    /// turn, one frame before it has read any.
    pub fn metered(&mut self, input: &ViewInput, measured: &[f32]) -> Vec<Arc<ViewFrame>> {
        self.look_from(input.view);
        let world = &self.preview.world;
        let caps = graph_caps(world, input.view.size);
        let mut state = new_view(world);
        let mut frames = vec![view_frame(world, &mut state, input, &caps)];
        for (round, &intensity) in measured.iter().enumerate() {
            let at = frames[round].exposure.stops;
            state.feedback.write(|report| report.measured.push(Measured { intensity, at }));
            frames.push(view_frame(world, &mut state, &at_app_frame(input, input.app_frame + 1 + round as u64), &caps));
        }
        frames
    }

    /// The draws of `frame`, stage by stage.
    pub(crate) fn planned(&self, frame: &Arc<ViewFrame>) -> FramePlan {
        let world = &self.preview.world;
        let packet = world.packet(Arc::clone(frame), None, &new_view(world));
        let sets = target_sets(&frame.stages, &graph_caps_for(frame.stages.hdr, frame.view.size));
        plan(&packet, frame, &sets, &mut ResolvedPasses::new(), &LoadPool::for_app())
    }

    /// Each stage of `frame` as one line: its id, how many draws it plans and
    /// what it draws into. For the list that stands beside a recorded picture.
    pub fn stage_lines(&self, frame: &Arc<ViewFrame>) -> Vec<String> {
        let plan = self.planned(frame);
        let lines = frame.stages.stages.iter().zip(&plan.stages).map(|(stage, planned)| {
            let targets: Vec<&str> = stage.targets.color.iter().chain(&stage.targets.depth).map(|&target| target_name(target)).collect();
            format!("{} {} {}", stage.id.name(), planned.draws.len(), targets.join("+"))
        });
        lines.collect()
    }

    /// The GPU's side of this world, for [`Self::with_caches`] of the next: the
    /// app shows one level after another out of one set of caches.
    pub fn into_caches(self) -> Option<ResourceCaches> {
        self.caches
    }

    pub fn with_caches(self, caches: Option<ResourceCaches>) -> Self {
        Self { caches, ..self }
    }
}

/// One library for all tests of a process, as the app has one.
fn shader_library() -> ShaderLibrary {
    static LIBRARY: OnceLock<ShaderLibrary> = OnceLock::new();
    LIBRARY.get_or_init(|| ShaderLibrary::new(ShaderLibraryConfig::default())).clone()
}

/// The switches of an object page as the app opens it.
fn object_page() -> StudioInput {
    StudioInput {
        backdrop: Backdrop::Theme([0.1, 0.1, 0.12]),
        exposure: StudioExposure::Default,
        light: StudioLight::Camera,
        switches: StudioSwitches { shield: true, prt: true, bloom: true, lights: true, effects: true, ..StudioSwitches::default() },
        mode: RenderMode::Textured,
        slots: false,
        shown: ShownModel::ByDistance,
        decorators: DecoratorPage { fade: 1.0, sway: 0.0, level: None },
    }
}

fn drawing_gpu() -> &'static Gpu {
    device::gpu().unwrap_or_else(|| panic!("a picture needs a GPU"))
}

fn opened<'a>(caches: &'a mut Option<ResourceCaches>, gpu: &Gpu) -> &'a mut ResourceCaches {
    caches.get_or_insert_with(|| ResourceCaches::new(gpu, Budget::UNLIMITED))
}

pub(crate) fn new_view(world: &RenderWorld) -> ViewState {
    ViewState::new(ViewId(1), OwnerId(1), world)
}

/// All layers of `view` at the first app frame, no overlay.
fn everything_of(view: View, studio: Option<Arc<StudioInput>>) -> ViewInput {
    ViewInput {
        view,
        layers: LevelLayers::ALL_ON,
        color: None,
        all_clusters: false,
        app_frame: APP_FRAME,
        overlay: Arc::default(),
        labels: None,
        hidden: Arc::default(),
        only: None,
        studio,
    }
}

/// The frame `state` made last, to change it. No frame comes after it.
fn taken(state: &mut ViewState, frame: Arc<ViewFrame>) -> ViewFrame {
    state.last = None;
    let Some(frame) = Arc::into_inner(frame) else { unreachable!("only its view holds a frame that is not being drawn") };
    frame
}

/// `world` from `view` with the stages of a test in place of the game's.
pub(super) fn described(world: &RenderWorld, stages: &FrameDesc, view: &View) -> FramePacket {
    let mut state = new_view(world);
    let frame = view_frame(world, &mut state, &everything_of(*view, None), &graph_caps(world, view.size));
    let mut frame = taken(&mut state, frame);
    frame.stages = stages.clone();
    world.packet(Arc::new(frame), None, &state)
}

/// What the app tells the game's frame of this device; without one, of a device
/// that can do only what every device can.
pub(crate) fn graph_caps(world: &RenderWorld, size: [u32; 2]) -> GraphCaps {
    graph_caps_for(RenderRules::of(world.assets.game).hdr, size)
}

fn graph_caps_for(hdr: HdrFormat, size: [u32; 2]) -> GraphCaps {
    match device::gpu() {
        Some(gpu) => GraphCaps::of(gpu, hdr_target_format(gpu, hdr), size),
        None => GraphCaps {
            backend: wgpu::Backend::Noop,
            hdr: wgpu::TextureFormat::Rgba16Float,
            depth: wgpu::TextureFormat::Depth32FloatStencil8,
            size,
            unorm16: false,
            packed_hdr: false,
            transient: false,
            view_formats: false,
            uniform_limit: 1 << 16,
        },
    }
}

fn at_app_frame(input: &ViewInput, app_frame: u64) -> ViewInput {
    ViewInput {
        view: input.view,
        layers: input.layers,
        color: input.color,
        all_clusters: input.all_clusters,
        app_frame,
        overlay: Arc::clone(&input.overlay),
        labels: input.labels.clone(),
        hidden: Arc::clone(&input.hidden),
        only: input.only.clone(),
        studio: input.studio.clone(),
    }
}

/// A world that panics while it makes a frame reports it and shows the frame of
/// before; a test must not take that for a picture.
fn view_frame(world: &RenderWorld, state: &mut ViewState, input: &ViewInput, caps: &GraphCaps) -> Arc<ViewFrame> {
    let frame = world.view_frame(state, input, caps);
    match state.feedback.read(|report| report.problem.clone()) {
        Some(ViewProblem::Fatal(why) | ViewProblem::OutOfMemory(why)) => panic!("the world makes no frame: {why}"),
        Some(ViewProblem::Partial(_)) | None => frame,
    }
}

fn target_name(target: TargetRef) -> &'static str {
    match target {
        TargetRef::Hdr => "Hdr",
        TargetRef::Ldr => "Ldr",
        TargetRef::Depth => "Depth",
        TargetRef::Frame(target) => target.name(),
    }
}

/// A texture's texels as a shader reads them, one number a channel.
fn texels(gpu: &Gpu, texture: &GpuTexture) -> Vec<f32> {
    use wgpu::TextureFormat as F;
    if texture.format.has_depth_aspect() {
        return read_back_depth(gpu, texture);
    }
    let bytes = read_back(gpu, &texture.texture, wgpu::TextureAspect::All, 0, 0).unwrap_or_else(|why| panic!("{why}"));
    match texture.format {
        F::R8Unorm | F::Rg8Unorm | F::Rgba8Unorm => bytes.iter().map(|&byte| f32::from(byte) / 255.0).collect(),
        F::Rgba8UnormSrgb => bytes.as_chunks::<4>().0.iter().flat_map(|&texel| unpack_rgba8_srgb(texel)).map(half_to_f32).collect(),
        F::R8Snorm | F::Rg8Snorm | F::Rgba8Snorm => bytes.iter().map(|&byte| (f32::from(byte as i8) / 127.0).max(-1.0)).collect(),
        F::R16Unorm | F::Rg16Unorm | F::Rgba16Unorm => halves(&bytes).map(|half| f32::from(half) / 65535.0).collect(),
        F::R16Float | F::Rg16Float | F::Rgba16Float => halves(&bytes).map(half_to_f32).collect(),
        F::R32Float | F::Rg32Float | F::Rgba32Float => words(&bytes).map(f32::from_bits).collect(),
        F::Rgb10a2Unorm => words(&bytes).flat_map(unpack_rgb10a2).collect(),
        F::Rg11b10Ufloat => words(&bytes).flat_map(|word| unpack_rg11b10(word).into_iter().take(3)).map(half_to_f32).collect(),
        other => panic!("no frame target is {other:?}"),
    }
}

fn halves(bytes: &[u8]) -> impl Iterator<Item = u16> + '_ {
    bytes.as_chunks::<2>().0.iter().map(|&half| u16::from_le_bytes(half))
}

fn words(bytes: &[u8]) -> impl Iterator<Item = u32> + '_ {
    bytes.as_chunks::<4>().0.iter().map(|&word| u32::from_le_bytes(word))
}

fn unpack_rgb10a2(word: u32) -> [f32; 4] {
    let ten = |shift: u32| ((word >> shift) & 0x3ff) as f32 / 1023.0;
    [ten(0), ten(10), ten(20), (word >> 30) as f32 / 3.0]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::render_scene::Scene;

    fn empty() -> WorldShot {
        WorldShot::of(RenderWorld::of_scene(GameId::Halo3, Scene::default()))
    }

    /// Two ways to one moment give one clock, and the first frame is at the
    /// world's first step, as in the app.
    #[test]
    fn the_clock_goes_in_sixtieths() {
        let clock = |times: &[f64]| {
            let mut shot = empty();
            for &time in times {
                shot.advance_to(time);
            }
            let input = shot.input(View::default());
            shot.frame(&input).clock
        };
        assert_eq!(clock(&[]), 1.0 / 60.0);
        assert_eq!(clock(&[2.0]), 2.0);
        assert_eq!(clock(&[0.35, 0.7, 2.0]), clock(&[2.0]));
    }

    #[test]
    #[should_panic(expected = "does not go back")]
    fn the_clock_does_not_go_back() {
        let mut shot = empty();
        shot.advance_to(1.0);
        shot.advance_to(0.5);
    }

    #[test]
    fn ten_bit_channels_start_at_the_low_end() {
        assert_eq!(unpack_rgb10a2(0x3ff), [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(unpack_rgb10a2(0xc000_0000 | 0x3ff << 20), [0.0, 0.0, 1.0, 1.0]);
    }
}
