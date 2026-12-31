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

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use blam_shade::shader_library::{ShaderLibrary, ShaderLibraryConfig};
use blam_sim::camera::flying_camera::FlyingCamera;
use blam_sim::decorators::decorator_placement_reach::Layout;
use blam_sim::game::game_rules::GameRules;
use blam_sim::game::world_clock::WorldClock;
use blam_sim::objects::object_placement::{CreationOptions, ObjectPicks};
use blam_sim::render::camera_fx_settings::Measured;
use blam_sim::render::render_view::View;
use blam_sim::scenario::scenario_zone_sets::BspSelection;
use blam_sim::tag_files::object_load::ObjectLoadSettings;
use blam_sim::tag_files::test_kits::{kit, kit_without};
use blam_sim::tag_files::{TagKit, Tags};
use blam_tags::game::GameId;
use blam_tags::math::floating_point_tools::half_to_f32;
use blam_tags::{OpenTag, OpenTags, TagFieldData, TagFile, TagKey, TagReadList, TagReferenceData, TagStore, TagVersion};
use blam_tags_definitions::runtime::TagReference;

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
        Self::level_created(game, scenario, selection, CreationOptions::default())
    }

    /// [`Self::level`] with Sapien's creation options `creation`: with
    /// `not_automatically`, the placements a script would make are made too.
    pub fn level_created(game: GameId, scenario: &str, selection: Option<BspSelection>, creation: CreationOptions) -> Option<Self> {
        Self::loaded(game, (b"scnr", scenario), |load, _| {
            load.level(LevelRequest { scenario: scenario.into(), selection, creation, previous: None, options: LoadOptions::default() })
        })
    }

    /// One object of the kit on a page of its own; `None` as [`Self::level`].
    pub fn object(game: GameId, tag: (&[u8; 4], &str)) -> Option<Self> {
        Self::object_with(game, tag, LoadOptions::default())
    }

    /// [`Self::object`] loaded with `options`: without `game_shaders`, the
    /// plain look the app's Game Shaders switch gives.
    pub fn object_with(game: GameId, tag: (&[u8; 4], &str), options: LoadOptions) -> Option<Self> {
        Self::loaded(game, tag, |load, tag| {
            load.object(ObjectRequest {
                tag,
                settings: ObjectLoadSettings::default(),
                decorators: Layout::default(),
                options,
                foreign: None,
            })
        })
    }

    /// [`Self::object`] with `documents`, as [`Self::level_with`].
    pub fn object_edited(game: GameId, tag: (&[u8; 4], &str), documents: impl FnOnce(&Tags) -> Vec<(TagKey, TagFile)>) -> Option<Self> {
        Self::loaded_with(game, tag, documents, |load, tag| {
            load.object(ObjectRequest {
                tag, settings: ObjectLoadSettings::default(), decorators: Layout::default(), options: LoadOptions::default(), foreign: None,
            })
        })
    }

    /// [`Self::object`] of a unit that holds `weapon` in its right hand.
    pub fn armed_unit(game: GameId, unit: (&[u8; 4], &str), weapon: (&[u8; 4], &str)) -> Option<Self> {
        let primary = TagReference { group: Some(u32::from_be_bytes(*weapon.0)), path: weapon.1.to_owned() };
        let picks = ObjectPicks { primary: Some(primary), ..ObjectPicks::default() };
        Self::loaded(game, unit, |load, tag| {
            load.object(ObjectRequest {
                tag,
                settings: ObjectLoadSettings { picks, ..ObjectLoadSettings::default() },
                decorators: Layout::default(),
                options: LoadOptions::default(),
                foreign: None,
            })
        })
    }

    /// [`Self::level`] as seen from far: the throttles the level draws with,
    /// opened as an unsaved document of a name no file has, have their first
    /// set's `structure instance lod modifier` at `modifier`. It scales every
    /// instance's transition distance (Reach Sapien 0x140B3E980, the same
    /// factor for a piece and its imposter), so a small one draws the stand-ins
    /// in the place of the instances they stand for. The throttles are the
    /// scenario's own, else the rasterizer globals' default.
    pub fn level_far(game: GameId, scenario: &str, selection: Option<BspSelection>, modifier: f32) -> Option<Self> {
        const THROTTLES: &str = r"levels\preview_only\far_throttles";
        let documents = |tags: &Tags| {
            let raw = |group: &[u8; 4], name: &str| tags.raw((group, name)).ok().map(|tag| TagFile::clone(&tag));
            let mut level = raw(b"scnr", scenario).unwrap_or_else(|| panic!("{game}: the kit has no {scenario}"));
            let own = level.root().read_tag_ref_path("performance throttles").filter(|path| !path.is_empty());
            let named = own.or_else(|| {
                let rasterizer = raw(b"matg", r"globals\globals")?.root().read_tag_ref_path("rasterizer_globals_ref")?;
                raw(b"rasg", &rasterizer)?.root().read_tag_ref_path("default performance throttles")
            });
            let mut throttles = named.as_deref().and_then(|path| raw(b"perf", path)).unwrap_or_else(|| panic!("{game}: {scenario} draws with no throttles"));
            let reference = TagReferenceData { group_tag_and_name: Some((u32::from_be_bytes(*b"perf"), THROTTLES.to_owned())) };
            level.root_mut().field_mut("performance throttles").expect("the scenario's throttles").set(TagFieldData::TagReference(reference)).expect("a reference");
            {
                let mut root = throttles.root_mut();
                let mut sets = root.field_path_mut("Performance Throttles").expect("the sets");
                let mut block = sets.as_block_mut().expect("a block");
                if block.is_empty() {
                    block.add_element();
                }
            }
            {
                let mut root = throttles.root_mut();
                let mut lod = root.field_path_mut("Performance Throttles[0]/structure instance lod modifier").expect("the instance lod modifier");
                lod.set(TagFieldData::Real(modifier)).expect("a real");
            }
            let key = |group: &[u8; 4], name: &str| tags.key((group, name)).unwrap_or_else(|why| panic!("{name}: {why}"));
            vec![(key(b"scnr", scenario), level), (key(b"perf", THROTTLES), throttles)]
        };
        Self::loaded_with(game, (b"scnr", scenario), documents, |load, _| {
            load.level(LevelRequest {
                scenario: scenario.into(),
                selection,
                creation: CreationOptions::default(),
                previous: None,
                options: LoadOptions::default(),
            })
        })
    }

    /// [`Self::level`] with `documents` opened over the kit's files as unsaved
    /// documents: a test's edit of the kit, for a case no kit tag has.
    pub fn level_with(game: GameId, scenario: &str, selection: Option<BspSelection>, documents: impl FnOnce(&Tags) -> Vec<(TagKey, TagFile)>) -> Option<Self> {
        Self::loaded_with(game, (b"scnr", scenario), documents, |load, _| {
            load.level(LevelRequest {
                scenario: scenario.into(),
                selection,
                creation: CreationOptions::default(),
                previous: None,
                options: LoadOptions::default(),
            })
        })
    }

    /// [`Self::level`] of a kit without the files and folders `missing`, by
    /// their paths under the kit folder ([`kit_without`]).
    pub fn level_missing(game: GameId, scenario: &str, missing: &[&str]) -> Option<Self> {
        Self::loaded_from(game, kit_without(game, missing), (b"scnr", scenario), |_| Vec::new(), |load, _| {
            load.level(LevelRequest {
                scenario: scenario.into(),
                selection: None,
                creation: CreationOptions::default(),
                previous: None,
                options: LoadOptions::default(),
            })
        })
    }

    fn loaded(game: GameId, tag: (&[u8; 4], &str), load: impl FnOnce(PreviewLoad, TagKey) -> Result<LoadedPreview, LoadError>) -> Option<Self> {
        Self::loaded_with(game, tag, |_| Vec::new(), load)
    }

    /// `documents`: tags opened over the kit's files as unsaved documents.
    fn loaded_with(
        game: GameId,
        tag: (&[u8; 4], &str),
        documents: impl FnOnce(&Tags) -> Vec<(TagKey, TagFile)>,
        load: impl FnOnce(PreviewLoad, TagKey) -> Result<LoadedPreview, LoadError>,
    ) -> Option<Self> {
        Self::loaded_from(game, kit(game), tag, documents, load)
    }

    /// `kit`: `None` where the game's kit is not set up.
    fn loaded_from(
        game: GameId,
        kit: Option<TagKit>,
        tag: (&[u8; 4], &str),
        documents: impl FnOnce(&Tags) -> Vec<(TagKey, TagFile)>,
        load: impl FnOnce(PreviewLoad, TagKey) -> Result<LoadedPreview, LoadError>,
    ) -> Option<Self> {
        static OPENED: AtomicU64 = AtomicU64::new(1);
        let _ = gates::kit_required(game);
        let Some(kit) = kit else {
            gates::skip(game, "no editing kit");
            return None;
        };
        if device::gpu().is_none() {
            gates::skip(game, "no adapter");
            return None;
        }
        let opened = documents(&kit.tags());
        let kit = if opened.is_empty() {
            kit
        } else {
            let open = OpenTags::default();
            for (key, tag) in opened {
                let version = TagVersion::Document { id: OPENED.fetch_add(1, Ordering::Relaxed), revision: 0 };
                open.set(key, OpenTag { tag: Arc::new(tag), version });
            }
            let store = TagStore::new(Arc::clone(kit.store().backend()), kit.store().instances().clone(), open);
            TagKit::new(store, kit.definitions_root().into(), kit.forms().clone())
        };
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

    /// One step of `sixtieths` / 60 s under `view`. `watched`: as the app steps
    /// it; else [`RenderWorld::step_unwatched`].
    #[cfg(test)]
    pub(crate) fn step_under(&mut self, view: View, sixtieths: u64, watched: bool) {
        self.steps += sixtieths;
        self.eye = Some(view);
        let elapsed = sixtieths as f64 / STEPS_A_SECOND;
        let step = self.clock.accept(elapsed, elapsed);
        let moment = WorldMoment { time: self.time(), dt: elapsed as f32, step };
        if watched {
            self.preview.world.step(&moment, &[view]);
        } else {
            self.preview.world.step_unwatched(&moment, &[view]);
        }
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

    /// [`Self::target`] of a frame that `change` had its way with: a target
    /// that later stages write again is read as an earlier stage left it once
    /// `change` takes them out.
    pub fn target_changed(&mut self, input: &ViewInput, target: TargetId, change: impl FnOnce(&mut ViewFrame)) -> Vec<f32> {
        let gpu = drawing_gpu();
        let (mut state, frame) = self.settled(gpu, input);
        let mut frame = taken(&mut state, frame);
        change(&mut frame);

        let frame = Arc::new(frame);
        let out = SceneTargets::for_frame(gpu, frame.view.size, &frame.stages);
        let packet = self.preview.world.packet(frame, None, &state);
        let (stats, texture) = draw_target_until_ready(gpu, &packet, opened(&mut self.caches, gpu), &out, target);
        assert!(stats.errors.is_empty(), "drawing {}: {}", target.name(), stats.errors.join("\n"));
        let Some(texture) = texture else { panic!("the frame has no target {}", target.name()) };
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
                if !frame.waits_for_flares() {
                    return (state, frame);
                }
                // The view opens anew with the counts this frame asks for.
                let out = SceneTargets::for_frame(gpu, frame.view.size, &frame.stages);
                let packet = world.packet(Arc::clone(&frame), None, &state);
                let (stats, counts) = draw_target_until_ready(gpu, &packet, opened(&mut self.caches, gpu), &out, TargetId::FlareCounts);
                assert!(stats.errors.is_empty(), "counting the flares: {}", stats.errors.join("\n"));
                let counts = texels(gpu, &counts.expect("the frame counts its flares"));
                for watch in frame.flare_watches() {
                    watch.answer.give(counts[watch.patch as usize]);
                }
                let mut known = new_view(world);
                known.exposure = state.exposure.held();
                known.hold_suns_of(&state);
                state = known;
                continue;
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
        left_out: Arc::default(),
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
            max_volume: 2048,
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
        left_out: Arc::clone(&input.left_out),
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

    /// One picture of [`object_shot`]:
    /// `<game id>|<group>|<tag path>|<out file>[|<yaw>|<pitch>|<seconds>|<shaders 0/1>|<lights 0/1>]`.
    #[derive(Debug, PartialEq)]
    struct ShotSpec {
        game: GameId,
        group: [u8; 4],
        tag: String,
        out: std::path::PathBuf,
        /// Radians the camera turns about the object from the one it opens with.
        yaw: f32,
        pitch: f32,
        /// How long the world runs before the picture.
        seconds: f64,
        /// The page's Game Shaders switch (on unless given): off, the plain look.
        shaders: bool,
        /// Its Default Lights switch (off unless given): Halo 2's alone, and
        /// only with Game Shaders, as the page offers it.
        lights: bool,
    }

    fn parse_shot(spec: &str) -> Result<ShotSpec, String> {
        let fields: Vec<&str> = spec.split('|').map(str::trim).collect();
        let [game, group, tag, out, rest @ ..] = fields.as_slice() else {
            return Err(format!("{spec}: expected <game id>|<group>|<tag path>|<out file>[|<yaw>|<pitch>|<seconds>|<shaders 0/1>|<lights 0/1>]"));
        };
        if rest.len() > 5 {
            return Err(format!("{spec}: more than nine fields"));
        }
        let game = GameId::from_id(game).ok_or_else(|| format!("{spec}: no game is called {game}"))?;
        let group: [u8; 4] = group.as_bytes().try_into().map_err(|_| format!("{spec}: a group has four letters, not {group}"))?;
        let given = |at: usize| rest.get(at).copied().filter(|field| !field.is_empty());
        let number = |at: usize| match given(at) {
            Some(field) => field.parse::<f64>().map_err(|why| format!("{spec}: {field}: {why}")),
            None => Ok(0.0),
        };
        let switch = |at: usize, default: bool| match given(at) {
            None => Ok(default),
            Some("1") => Ok(true),
            Some("0") => Ok(false),
            Some(field) => Err(format!("{spec}: a switch is 0 or 1, not {field}")),
        };
        let (shaders, lights) = (switch(3, true)?, switch(4, false)?);
        if lights && game != GameId::Halo2 {
            return Err(format!("{spec}: Default Lights is Halo 2's alone"));
        }
        if lights && !shaders {
            return Err(format!("{spec}: Default Lights needs Game Shaders"));
        }
        Ok(ShotSpec {
            game,
            group,
            tag: (*tag).to_owned(),
            out: (*out).into(),
            yaw: number(0)? as f32,
            pitch: number(1)? as f32,
            seconds: number(2)?,
            shaders,
            lights,
        })
    }

    /// `<width>x<height>`.
    fn parse_size(text: &str) -> Result<[u32; 2], String> {
        let (width, height) = text.trim().split_once('x').ok_or_else(|| format!("{text}: expected <width>x<height>"))?;
        let side = |side: &str| side.parse::<u32>().ok().filter(|&side| side > 0).ok_or_else(|| format!("{text}: {side} is no size"));
        Ok([side(width)?, side(height)?])
    }

    /// The shot tool: any object of a kit by name, on its page as the app
    /// opens it. `BLAM_RENDER_SHOT` holds the pictures, separated by `;`, each
    /// `<game id>|<group>|<tag path>|<out file>[|<yaw>|<pitch>|<seconds>|<shaders 0/1>|<lights 0/1>]`:
    /// the camera turned by `yaw` and `pitch` radians about the object from the
    /// opening one, the world run `seconds` first, the page's Game Shaders
    /// (on unless given) and Halo 2's Default Lights (off unless given)
    /// switches as given. `BLAM_RENDER_SHOT_SIZE`
    /// (`1280x720`) sets the size. Each picture is written upright as a PNG.
    /// The kits are the `BLAM_TEST_*` ones; without the variable it draws
    /// nothing.
    #[test]
    fn object_shot() {
        let Ok(shots) = std::env::var("BLAM_RENDER_SHOT") else { return };
        let size = std::env::var("BLAM_RENDER_SHOT_SIZE").map_or(Ok([1280, 720]), |text| parse_size(&text)).unwrap_or_else(|why| panic!("{why}"));
        for spec in shots.split(';').filter(|spec| !spec.trim().is_empty()) {
            let spec = parse_shot(spec).unwrap_or_else(|why| panic!("{why}"));
            let options = LoadOptions { game_shaders: spec.shaders, ..LoadOptions::default() };
            let Some(mut shot) = WorldShot::object_with(spec.game, (&spec.group, spec.tag.as_str()), options) else { continue };
            shot.advance_to(spec.seconds);
            let rules = GameRules::of(shot.preview.world.assets.game).camera;
            let mut camera = shot.opening_camera();
            camera.orbit(shot.preview.world.assets.bounds.center(), spec.yaw, spec.pitch, std::f32::consts::FRAC_PI_2);
            let input = shot_input(shot.input(camera.view(rules, size)), &spec);
            let picture = shot.draw(&input);
            for why in &picture.stats.errors {
                eprintln!("{}: {why}", spec.tag);
            }
            let [width, height] = picture.size;
            let upright: Vec<u8> = picture.ldr.chunks_exact(width as usize * 4).rev().flatten().copied().collect();
            image::save_buffer(&spec.out, &upright, width, height, image::ExtendedColorType::Rgba8)
                .unwrap_or_else(|why| panic!("{}: {why}", spec.out.display()));
            eprintln!("{}: {}", spec.tag, spec.out.display());
        }
    }

    /// The page's input with the shot's Default Lights switch.
    fn shot_input(mut input: ViewInput, spec: &ShotSpec) -> ViewInput {
        if let Some(studio) = &mut input.studio {
            Arc::make_mut(studio).switches.default_lights = spec.lights;
        }
        input
    }

    /// The shot tool's switches: Game Shaders on and Default Lights off unless
    /// given; Default Lights only for Halo 2 and with Game Shaders, as the
    /// page offers it; and it reaches the page's switches.
    #[test]
    fn the_shot_tool_takes_the_pages_switches() {
        let plain = parse_shot(r"halo2_mcc|bipd|objects\characters\masterchief\masterchief|m.png").unwrap();
        assert_eq!((plain.shaders, plain.lights), (true, false));
        let lit = parse_shot(r"halo2_mcc|bipd|objects\characters\masterchief\masterchief|m.png|0|0|0|1|1").unwrap();
        assert_eq!((lit.shaders, lit.lights), (true, true));
        let unshaded = parse_shot(r"halo3_mcc|vehi|objects\vehicles\warthog\warthog|w.png|||1|0").unwrap();
        assert_eq!((unshaded.seconds, unshaded.shaders, unshaded.lights), (1.0, false, false));
        assert!(parse_shot(r"halo3_mcc|vehi|warthog|w.png|0|0|0|1|1").is_err(), "Default Lights is Halo 2's");
        assert!(parse_shot(r"halo2_mcc|bipd|masterchief|m.png|0|0|0|0|1").is_err(), "Default Lights needs Game Shaders");
        assert!(parse_shot(r"halo2_mcc|bipd|masterchief|m.png|0|0|0|yes").is_err(), "a switch is 0 or 1");
        let page = |spec: &ShotSpec| shot_input(everything_of(View::default(), Some(Arc::new(object_page()))), spec).studio.map(|studio| studio.switches.default_lights);
        assert_eq!(page(&lit), Some(true));
        assert_eq!(page(&plain), Some(false), "control: off unless given");
    }

    #[test]
    fn the_shot_tool_reads_its_shots() {
        let spec = parse_shot(r"halo4_mcc|bipd|objects\characters\storm_cortana\storm_cortana|/tmp/cortana.png|0.5|-0.25|2").unwrap();
        assert_eq!(spec, ShotSpec {
            game: GameId::Halo4,
            group: *b"bipd",
            tag: r"objects\characters\storm_cortana\storm_cortana".to_owned(),
            out: "/tmp/cortana.png".into(),
            yaw: 0.5,
            pitch: -0.25,
            seconds: 2.0,
            shaders: true,
            lights: false,
        });
        let plain = parse_shot(r"halo3_mcc|vehi|objects\vehicles\warthog\warthog|w.png").unwrap();
        assert_eq!((plain.yaw, plain.pitch, plain.seconds), (0.0, 0.0, 0.0));
        assert!(parse_shot("halo3_mcc|vehi|warthog").is_err(), "no out file");
        assert!(parse_shot("halo3|vehi|warthog|w.png").is_err(), "no such game");
        assert!(parse_shot("halo3_mcc|vehicle|warthog|w.png").is_err(), "a group of four letters");
        assert!(parse_shot("halo3_mcc|vehi|warthog|w.png|x").is_err(), "a yaw that is no number");
        assert_eq!(parse_size("640x360"), Ok([640, 360]));
        assert!(parse_size("640").is_err() && parse_size("0x360").is_err());
    }
}
