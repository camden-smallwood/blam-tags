//! POP-IN: a view is shown only once its picture is whole.
//!
//! Pipelines build on workers and textures decode on workers, so a frame
//! drawn before they land leaves out the draws that wait on them (and a
//! full-screen stage draws with the pipeline it last had). The app showed
//! those frames: the level appeared layer by layer, material by material,
//! over seconds. Sapien and the game show nothing of a level until it is
//! loaded, then the whole of it; the view does the same here. Until a
//! frame leaves nothing out the view shows its loading card (what is still
//! building), and its first picture is the one drawn with everything
//! built.
//!
//! While a level waits, each frame also asks for what its every cluster
//! draws ([`gated_level_frame`]'s `warm` set: the level walked with All
//! clusters, drawn into small targets of its own), so turning or walking
//! after it is shown reveals nothing that
//! still has to build. A new level (another zone set or BSP is another
//! load) waits again.
//!
//! The loading card itself (what the host shows while the gate is shut) is the host's.

use crate::cache::ResourceCaches;
use blam_sim::render::render_view::View;
use crate::rasterizer::rasterizer::Gpu;
use crate::rasterizer::rasterizer_render_targets::SceneTargets;
use crate::render::render_scene::Scene;
use crate::render::render_visibility::VisibleSet;
use crate::render::render_stages::FrameDesc;
use crate::render::render::FrameStats;
use crate::render::render::run_frame;


/// The warm-up's target size: small (it is drawn over nothing anyone
/// sees), its own so its frame targets are not the view's.
pub const WARM_SIZE: [u32; 2] = [256, 144];

/// How a gated view stands after its last frame: the panel's loading card
/// reads it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GateReport {
    /// The view's picture is shown: a frame of its level left nothing out.
    pub shown: bool,
    /// Frames drawn while it waited.
    pub frames: u32,
    /// What the last waiting frame (and its warm-up) left out: draws and
    /// copies on their pipelines, full-screen stages on theirs, draws on
    /// their textures.
    pub pipelines: u32,
    pub screens: u32,
    pub textures: u32,
    /// Pipeline requests not yet built, textures not yet decoded, over the
    /// whole cache.
    pub pipelines_pending: u32,
    pub textures_pending: u32,
    /// The shaders (pipelines) this level asked for, and how many of them
    /// are built ([`PresentGate::note_shaders`]).
    pub shaders: Count,
}

impl GateReport {
    /// What the loading card counts. Textures are left out: no level
    /// was ever seen waiting on one (the user, 2026-12-12).
    pub fn progress(&self) -> LoadingProgress {
        LoadingProgress { predicted_tags: None, shaders: Some(self.shaders) }
    }
}


/// So many of so many.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Count {
    pub done: u32,
    pub total: u32,
}

/// What a loading card counts under its rings: each count that is there is
/// a line.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LoadingProgress {
    /// Tags read of those the level is predicted to need. Nothing predicts
    /// them yet, so nothing fills this; a loader that predicts its tags
    /// fills it, and the card shows it.
    pub predicted_tags: Option<Count>,
    /// Shaders (pipelines) built of those the view asked for while it
    /// waits.
    pub shaders: Option<Count>,
}

impl LoadingProgress {
    /// The card's lines under its title.
    pub fn lines(&self) -> Vec<String> {
        let mut lines = Vec::new();
        if let Some(Count { done, total }) = self.predicted_tags {
            lines.push(format!("Tags {done} / {total}"));
        }
        if let Some(Count { done, total }) = self.shaders.filter(|count| count.total > 0) {
            lines.push(format!("Shaders {done} / {total}"));
        }
        lines
    }
}


/// A view's gate: which level it is for and whether it is shown.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PresentGate {
    /// The level (its scene's address) the gate is for; another level
    /// starts it again.
    level: usize,
    report: GateReport,
    /// Whether a warm-up was drawn for this level: the first asks for
    /// everything; another is drawn only once nothing is pending, to see
    /// that it left nothing out.
    warm_asked: bool,
    /// The pipelines the cache held before this level's first frame: not
    /// this level's to count.
    pipelines_before: Option<u32>,
}
impl PresentGate {
    /// Whether the view's picture is shown.
    pub fn shown(&self) -> bool {
        self.report.shown
    }

    pub fn report(&self) -> GateReport {
        self.report
    }

    /// Whether the gate is `level`'s (its scene's address): another level's
    /// first frame starts it again.
    pub fn is_for(&self, level: usize) -> bool {
        self.level == level
    }

    /// Start `level`'s frame: another level than the last starts the gate
    /// again.
    fn begin(&mut self, level: usize) {
        if self.level != level {
            *self = Self { level, ..Self::default() };
        }
    }

    /// Note a frame of `level` that left out what `stats` say, its warm-up
    /// (if drawn) what `warm` says, `warm_whole` whether the warm-up is
    /// satisfied (none wanted, or one drawn this frame left nothing out),
    /// with `pipelines_pending` and `textures_pending` still building: once
    /// a frame leaves nothing out, the view is shown, and stays shown until
    /// another level is drawn.
    pub fn note(&mut self, level: usize, stats: &FrameStats, warm: Option<&FrameStats>, warm_whole: bool, pipelines_pending: usize, textures_pending: usize) -> GateReport {
        self.begin(level);
        if self.report.shown {
            return self.report;
        }
        let whole = !stats.picture_held && stats.draws_waiting == 0 && warm_whole;
        let sum = |f: fn(&FrameStats) -> u32| f(stats) + warm.map_or(0, f);
        self.report = GateReport {
            shown: whole,
            frames: self.report.frames + u32::from(!whole),
            pipelines: sum(|s| s.waiting_pipelines),
            screens: sum(|s| s.waiting_screens),
            textures: sum(|s| s.waiting_textures),
            pipelines_pending: pipelines_pending as u32,
            textures_pending: textures_pending as u32,
            shaders: self.report.shaders,
        };
        self.report
    }

    /// Start counting `level`'s shaders from the `held` pipelines the
    /// cache holds before its first frame (once a level; another level
    /// starts the gate again).
    pub fn count_shaders_from(&mut self, level: usize, held: usize) {
        self.begin(level);
        self.pipelines_before.get_or_insert(held as u32);
    }

    /// Count this level's shaders: the cache now holds `held` pipelines,
    /// `pending` of them not yet built. Held once shown.
    pub fn note_shaders(&mut self, held: usize, pending: usize) {
        if self.report.shown {
            return;
        }
        let before = *self.pipelines_before.get_or_insert(0);
        let total = (held as u32).saturating_sub(before);
        self.report.shaders = Count { done: total.saturating_sub(pending as u32), total };
    }
}

/// Draw a level's frame for a gated view: while the gate waits, first the
/// `warm` set (every cluster's), which asks for everything the level draws
/// into `warm_targets` (small, the view's formats: its own frame targets
/// too, so a warm-up never touches what the view's frames keep from one to
/// the next, such as Halo 3's exposure history); then the frame. `between` runs
/// after the warm-up (the viewport submits it: each frame writes the shared
/// uniform ring and instance records from offset 0, landing at the next
/// submit). Notes both in `gate` and returns the frame's stats.
#[allow(clippy::too_many_arguments, reason = "run_frame's inputs and the gate")]
pub fn gated_level_frame(
    gpu: &Gpu,
    frame: &FrameDesc,
    scene: &Scene,
    visible: &VisibleSet,
    warm: Option<&VisibleSet>,
    caches: &mut ResourceCaches,
    view: &View,
    encoder: &mut wgpu::CommandEncoder,
    targets: &SceneTargets,
    warm_targets: &SceneTargets,
    level: usize,
    gate: &mut PresentGate,
    between: impl FnOnce(&Gpu, &mut wgpu::CommandEncoder),
) -> FrameStats {
    gate.count_shaders_from(level, caches.pipelines.len());
    // The first warm-up asks for everything every cluster draws; later
    // frames draw the view alone (a warm-up of a big level costs as much
    // as the rest of the frame) until nothing is pending, then one more
    // warm-up sees whether it left anything out.
    let idle = caches.pipelines.pending() == 0 && caches.textures.pending() == 0;
    let warm_now = warm.filter(|_| !gate.shown() && (!gate.warm_asked || idle));
    let warm_stats = warm_now.map(|warm| {
        let stats = run_frame(gpu, frame, scene, warm, caches, view, encoder, warm_targets);
        between(gpu, encoder);
        stats
    });
    if warm_stats.is_some() {
        gate.warm_asked = true;
    }
    let stats = run_frame(gpu, frame, scene, visible, caches, view, encoder, targets);
    let warm_whole = warm.is_none() || warm_stats.as_ref().is_some_and(|w| !w.picture_held && w.draws_waiting == 0);
    // `note` freezes the count on the first complete draw. Include the
    // shaders that landed on that draw, even while the meter is settling.
    let pending = caches.pipelines.pending();
    gate.note_shaders(caches.pipelines.len(), pending);
    gate.note(level, &stats, warm_stats.as_ref(), warm_whole, pending, caches.textures.pending());
    stats
}

#[cfg(test)]
mod tests {
    use super::*;

    fn waiting(pipelines: u32, screens: u32, textures: u32) -> FrameStats {
        FrameStats {
            draws_waiting: pipelines + screens + textures,
            waiting_pipelines: pipelines,
            waiting_screens: screens,
            waiting_textures: textures,
            ..FrameStats::default()
        }
    }

    /// The gate opens on the first frame that leaves nothing out, its
    /// warm-up included, stays open for that level, and closes for the
    /// next. Controls: a frame waiting on any one kind keeps it shut.
    #[test]
    fn the_gate_opens_on_the_first_whole_frame_of_each_level() {
        let mut gate = PresentGate::default();
        for (p, s, t) in [(3, 0, 0), (0, 1, 0), (0, 0, 2)] {
            assert!(!gate.note(1, &waiting(p, s, t), None, true, 4, 2).shown, "waiting on {p} pipelines, {s} screens, {t} textures");
        }
        assert!(!gate.note(1, &waiting(0, 0, 0), Some(&waiting(1, 0, 0)), false, 1, 0).shown, "the warm-up still waits");
        assert!(!gate.note(1, &waiting(0, 0, 0), None, false, 1, 0).shown, "no warm-up drawn this frame: not yet seen whole");
        let opened = gate.note(1, &waiting(0, 0, 0), Some(&waiting(0, 0, 0)), true, 0, 0);
        assert!(opened.shown);
        assert_eq!(opened.frames, 5, "five frames waited");
        assert!(gate.note(1, &waiting(5, 0, 0), None, true, 5, 0).shown, "shown, it stays shown");
        assert!(!gate.note(2, &waiting(0, 0, 1), None, true, 0, 1).shown, "another level waits again");
        assert!(gate.note(2, &waiting(0, 0, 0), None, true, 0, 0).shown);
    }

    /// The card counts this level's shaders as they build, from those the
    /// cache held before its first frame; textures waiting are never said.
    /// Controls: the report holds the textures (so leaving them out is the
    /// card's doing), and a count of none says nothing.
    #[test]
    fn the_card_counts_shaders_as_they_build_and_never_textures() {
        let mut gate = PresentGate::default();
        // Another view's 4 pipelines are held before this level's first frame.
        gate.count_shaders_from(7, 4);
        gate.note(7, &waiting(10, 2, 5), None, true, 12, 5);
        gate.note_shaders(16, 12);
        let report = gate.report();
        assert_eq!(report.shaders, Count { done: 0, total: 12 });
        assert_eq!(report.textures_pending, 5, "control: the report holds the textures waiting");
        assert_eq!(report.progress().lines(), ["Shaders 0 / 12"]);
        gate.note(7, &waiting(3, 0, 5), None, true, 3, 5);
        gate.note_shaders(16, 3);
        let lines = gate.report().progress().lines();
        assert_eq!(lines, ["Shaders 9 / 12"], "the count moves as they build");
        assert!(lines.iter().all(|line| !line.to_lowercase().contains("texture")));
        // Control: nothing asked yet, nothing said.
        assert!(LoadingProgress::default().lines().is_empty());
        // Another level counts from what the cache holds at its first frame.
        gate.count_shaders_from(8, 16);
        gate.note(8, &waiting(1, 0, 0), None, true, 1, 0);
        gate.note_shaders(17, 1);
        assert_eq!(gate.report().shaders, Count { done: 0, total: 1 });
    }

    /// The hook for a predicted tag count: shown, before the shaders, only
    /// when a loader fills it (none does yet).
    #[test]
    fn a_predicted_tag_count_is_a_line_only_when_there_is_one() {
        let shaders = Some(Count { done: 3, total: 9 });
        assert_eq!(LoadingProgress { predicted_tags: None, shaders }.lines(), ["Shaders 3 / 9"]);
        assert_eq!(
            LoadingProgress { predicted_tags: Some(Count { done: 12, total: 80 }), shaders }.lines(),
            ["Tags 12 / 80", "Shaders 3 / 9"]
        );
    }
}

/// POP-IN: how long a live view takes, from the level's first frame, until
/// its picture is whole, what its frames wait on meanwhile, and the gate
/// that shows nothing of it before then ([`super::gated_level_frame`]).
///
/// The level shot draws a frame, waits for every pipeline, and draws again:
/// it never sees what the app's view shows while things build. The
/// measurement here draws as the panel does, a frame at the app's cadence
/// from the first, metering Halo 3's exposure from each frame's read-back,
/// and logs per frame what each frame left out and why.
#[cfg(all(test, target_os = "macos"))]
mod pop_in_tests {
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
    use crate::rasterizer::rasterizer_shader_definitions::StageSource;
    use crate::cache::cache_budget::Budget;
    use crate::cache::ResourceCaches;
    use crate::render::camera_fx_settings::ExposureReadback;
    use crate::render::camera_fx_settings::exposure_texture;
    use crate::rasterizer::rasterizer::Gpu;
    use crate::rasterizer::rasterizer_render_targets::SceneTargets;
    use crate::rasterizer::rasterizer_readback::read_back_rgba8;
    use crate::render::render_layer_filter::LevelLayers;
    use crate::render::render_layer_filter::layered_frame;
    use crate::render::render_layer_filter::visible_level_layered;
    use crate::render::views::render_view_present::PresentGate;
    use crate::render::views::render_view_present::WARM_SIZE;
    use crate::render::views::render_view_present::gated_level_frame;
    use crate::render::render_debug_structure::DebugColour;
    use crate::render::render::LevelClock;
    use crate::render::render::LevelMoment;
    use crate::render::render::advance_level;
    use crate::render::render::draw_until_ready;
    use crate::render::render::scene_at;
    use crate::main::main_game::LevelRequest;
    use crate::main::main_game::LoadedLevel;
    use crate::main::main_game::load_level;
    use crate::render::render_visibility::VisibleSet;
    use crate::render::render::OLD_TEXTURE_WAIT;
    use crate::render::render_stages::FrameDesc;
    use crate::render::render_stages::StageKind;
    use crate::render::render::run_frame;
    use blam_sim::visibility::visibility_collection::CameraClusterState;
    use blam_tags::game::GameId;

    /// The build f15-2129's post chain: every full-screen stage's constants
    /// written into its source, so each value a stage takes is another
    /// shader (and another pipeline to build). The control's frame.
    fn bake_constants(frame: &mut FrameDesc) {
        let mut baked = Vec::new();
        for stage in &mut frame.stages {
            let StageKind::FullScreenWith { fragment, constants } = &stage.kind else { continue };
            let Some(shader) = frame.shaders.iter().find(|s| s.id() == *fragment) else { continue };
            let StageSource::Wgsl(source) = &shader.source else { continue };
            let bits: Vec<u32> = constants.iter().flatten().map(|v| v.to_bits()).collect();
            let shader = ShaderStage { label: shader.label, source: StageSource::Wgsl(format!("{source}\n// baked {bits:?}\n").into()), entry: shader.entry.clone() };
            stage.kind = StageKind::FullScreenWith { fragment: shader.id(), constants: constants.clone() };
            baked.push(shader);
        }
        frame.shaders.extend(baked);
    }

    /// What the encoder holds submitted and a fresh one in its place (the
    /// viewport's `submit_through`).
    fn submit_through(gpu: &Gpu, encoder: &mut wgpu::CommandEncoder) {
        let fresh = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("pop-in") });
        gpu.queue.submit([std::mem::replace(encoder, fresh).finish()]);
    }

    fn load(game: GameId, scenario: &str, selection: Option<blam_sim::scenario::scenario_zone_sets::BspSelection>) -> Arc<LoadedLevel> {
        load_level(LevelRequest { host: crate::host::test_host(),
            tags_root: crate::render::render::level_tests::kit_tags(game),
            kit_root: None,
            game,
            definitions_root: blam_tags::test_kits::definitions_root(),
            scenario: scenario.to_owned(),
            document: None,
            selection,
        })
        .expect("the level loads")
    }

    /// The app's caches: textures decoded on its workers
    /// (`BABOON_POPIN_DECODERS` overrides the count).
    fn app_caches(gpu: &Gpu) -> ResourceCaches {
        let mut caches = ResourceCaches::new(gpu, Budget::default());
        let decoders = std::env::var("BABOON_POPIN_DECODERS").ok().and_then(|n| n.parse().ok()).unwrap_or_else(crate::cache::texture_cache::app_decoders);
        caches.textures.decode_on_workers(decoders, None);
        caches
    }

    /// The start camera's walk and the every-cluster walk (the gate's warm set).
    fn walks(loaded: &LoadedLevel, size: [u32; 2]) -> (VisibleSet, Arc<VisibleSet>) {
        let camera = loaded.start_camera();
        let mut walk = CameraClusterState::default();
        let visible = visible_level_layered(&loaded.level, &loaded.scene, &camera, size, false, &mut walk, LevelLayers::ALL_ON);
        let mut all = CameraClusterState::default();
        let warm = visible_level_layered(&loaded.level, &loaded.scene, &camera, size, true, &mut all, LevelLayers::ALL_ON);
        (visible.visible, Arc::new(warm.visible))
    }

    /// `BABOON_POPIN=<game>:<scenario>[@<bsp>]` (riverworld with `1`): the
    /// level loaded, then drawn live at 60 frames a second from its start
    /// camera until a frame leaves nothing out and nothing builds, at most
    /// `BABOON_POPIN_SECONDS` (60). `BABOON_POPIN_BAKE=1`: f15-2129's post
    /// chain (constants in the source); `BABOON_POPIN_OLD=1`: the old
    /// texture wait; `BABOON_POPIN_GATE=1`: the app's gate (every cluster's
    /// draws asked for while it waits). Prints the waits per frame and the
    /// totals.
    #[test]
    fn level_pop_in() {
        let Ok(wanted) = std::env::var("BABOON_POPIN") else {
            eprintln!("skip: BABOON_POPIN not set");
            return;
        };
        let wanted = if wanted == "1" { "Halo3:levels\\multi\\riverworld\\riverworld".to_owned() } else { wanted };
        let (game, scenario) = wanted.split_once(':').expect("<game id>:<scenario path>");
        let (scenario, selection) = match scenario.split_once('@') {
            Some((s, bsp)) => (s, Some(blam_sim::scenario::scenario_zone_sets::BspSelection::SingleBsp(bsp.parse().expect("a BSP index")))),
            None => (scenario, None),
        };
        let game = GameId::ALL.iter().copied().find(|g| format!("{g:?}") == game).expect("a game id");
        let flag = |name: &str| std::env::var(name).is_ok_and(|v| v == "1");
        let (bake, old, gated) = (flag("BABOON_POPIN_BAKE"), flag("BABOON_POPIN_OLD"), flag("BABOON_POPIN_GATE"));
        OLD_TEXTURE_WAIT.set(old);
        let limit = std::env::var("BABOON_POPIN_SECONDS").ok().and_then(|s| s.parse().ok()).unwrap_or(60.0f64);
        let size = [1280, 720];
        let Some(gpu) = crate::harness::device::gpu_for("level_pop_in") else { return };
        let opened = Instant::now();
        let loaded = load(game, scenario, selection);
        let loaded_at = opened.elapsed().as_secs_f64();
        println!("pop-in: {wanted}: loaded in {loaded_at:.2} s (bake {bake}, old {old}, gate {gated}); steps {:?}", loaded.steps);
        let mut caches = app_caches(gpu);
        let targets = SceneTargets::new(gpu, size);
        let warm_targets = SceneTargets::new(gpu, WARM_SIZE);
        let camera = loaded.start_camera();
        let (visible, warm) = walks(&loaded, size);
        println!("pop-in: {} instances in view, {} in every cluster", visible.instances.len(), warm.instances.len());
        let view = camera.view(size);
        let mut clock = LevelClock::default();
        let mut exposure = ExposureReadback::default();
        let mut gate = PresentGate::default();
        let start = Instant::now();
        let mut screens = std::collections::HashSet::new();
        let (mut stable_at, mut first_whole) = (None, None);
        let mut frames = 0u32;
        while start.elapsed().as_secs_f64() < limit {
            let now = start.elapsed().as_secs_f64();
            let moment = clock.tick(now, true);
            advance_level(&loaded.scene, &camera, size, moment);
            let timed = scene_at(&loaded.scene.scene, moment.time);
            let mut frame = layered_frame(&loaded.scene, DebugColour::Game, LevelLayers::ALL_ON);
            if bake {
                bake_constants(&mut frame);
            }
            for stage in &frame.stages {
                if let StageKind::FullScreen(id) | StageKind::FullScreenWith { fragment: id, .. } = &stage.kind {
                    screens.insert(*id);
                }
            }
            let halo3 = loaded.scene.halo3.as_ref();
            if let Some(halo3) = halo3 {
                halo3.state.meter_exposure(&exposure.collect(gpu));
            }
            let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("pop-in") });
            let stats = if gated {
                gated_level_frame(gpu, &frame, &timed, &visible, Some(&warm), &mut caches, &view, &mut encoder, &targets, &warm_targets, 1, &mut gate, submit_through)
            } else {
                run_frame(gpu, &frame, &timed, &visible, &mut caches, &view, &mut encoder, &targets)
            };
            if halo3.is_some()
                && let Some(texture) = exposure_texture(gpu, &mut caches, &frame, &targets)
            {
                exposure.copy(gpu, &mut encoder, &texture);
            }
            gpu.queue.submit([encoder.finish()]);
            caches.end_frame();
            frames += 1;
            let (pending, queued, textures) = (caches.pipelines.pending(), caches.pipelines.queued(), caches.textures.pending());
            if frames <= 5 || frames.is_multiple_of(30) || stats.draws_waiting == 0 {
                println!(
                    "pop-in frame {frames} t {now:.2}: {} draws; waiting {} (pipelines {}, screens {}, textures {}); pipelines held {} pending {pending} queued {queued}; textures pending {textures}",
                    stats.draws, stats.draws_waiting, stats.waiting_pipelines, stats.waiting_screens, stats.waiting_textures, caches.pipelines.len(),
                );
            }
            if stats.draws_waiting == 0 && first_whole.is_none() {
                first_whole = Some((frames, now));
            }
            if stats.draws_waiting == 0 && pending == 0 && textures == 0 && (!gated || gate.shown()) {
                stable_at = Some((frames, now));
                break;
            }
            let next = Duration::from_secs_f64(f64::from(frames) / 60.0);
            if let Some(rest) = next.checked_sub(start.elapsed()) {
                std::thread::sleep(rest);
            }
        }
        OLD_TEXTURE_WAIT.set(false);
        println!(
            "pop-in summary {wanted} bake {bake} old {old} gate {gated}: loaded {loaded_at:.2} s; first whole frame {first_whole:?}; stable (frame, s) {stable_at:?}; {frames} frames; {} pipelines, {} textures held, {} full-screen shaders seen",
            caches.pipelines.len(),
            caches.textures.store.len(),
            screens.len()
        );
    }

    /// Pixels of `a` and `b` (RGBA8) that differ by more than 2 in a channel.
    fn differing(a: &[u8], b: &[u8]) -> usize {
        a.chunks(4).zip(b.chunks(4)).filter(|(x, y)| x.iter().zip(*y).any(|(p, q)| p.abs_diff(*q) > 2)).count()
    }

    /// One level through the gate as the app draws it: its first shown
    /// picture, then the same view drawn until built.
    ///
    /// - The first shown frame is the built frame (pixel for pixel).
    /// - The gate's first frame asks for every pipeline the view ever uses
    ///   (none is asked for after it), its textures pending or not.
    /// - Controls: the first frame, had it been shown, differs from the
    ///   built one; and with the old texture wait the first frame asks for
    ///   fewer pipelines (a draw meeting a pending texture asked for nothing
    ///   more until it landed).
    fn gate_level(game: GameId, var: &str, scenario: &str, file: &str) {
        let tags = crate::render::render::level_tests::kit_tags(game);
        if !tags.join(file).exists() {
            blam_tags::test_kits::skip_missing(var, &tags.join(file));
            return;
        }
        let Some(gpu) = crate::harness::device::gpu_for("the_first_shown_frame_is_the_built_frame") else { return };
        const SIZE: [u32; 2] = [640, 360];
        let loaded = load(game, scenario, None);
        let (visible, warm) = walks(&loaded, SIZE);
        let camera = loaded.start_camera();
        let view = camera.view(SIZE);
        advance_level(&loaded.scene, &camera, SIZE, LevelMoment::still(0.0));
        let timed = scene_at(&loaded.scene.scene, 0.0);
        let frame = layered_frame(&loaded.scene, DebugColour::Game, LevelLayers::ALL_ON);
        let targets = SceneTargets::for_frame(gpu, SIZE, &frame);
        let warm_targets = SceneTargets::for_frame(gpu, WARM_SIZE, &frame);

        // The control ordering's first frame: what it asks for.
        let old_asked = {
            let mut caches = app_caches(gpu);
            OLD_TEXTURE_WAIT.set(true);
            let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("old first") });
            let mut gate = PresentGate::default();
            gated_level_frame(gpu, &frame, &timed, &visible, Some(&warm), &mut caches, &view, &mut encoder, &targets, &warm_targets, 1, &mut gate, submit_through);
            OLD_TEXTURE_WAIT.set(false);
            gpu.queue.submit([encoder.finish()]);
            // A frame drawn before anything was built: the control picture.
            let blank = read_back_rgba8(gpu, &targets.ldr);
            caches.pipelines.wait_idle();
            (caches.pipelines.len(), blank)
        };
        let (old_asked, blank) = old_asked;

        let mut caches = app_caches(gpu);
        let mut gate = PresentGate::default();
        let (mut early, mut shown, mut first_asked, mut first_waiting) = (None, None, 0, 0u32);
        let started = Instant::now();
        let mut frames = 0;
        while started.elapsed() < Duration::from_secs(300) {
            let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("gated") });
            let stats = gated_level_frame(gpu, &frame, &timed, &visible, Some(&warm), &mut caches, &view, &mut encoder, &targets, &warm_targets, 1, &mut gate, submit_through);
            gpu.queue.submit([encoder.finish()]);
            caches.end_frame();
            frames += 1;
            if frames == 1 {
                first_waiting = stats.draws_waiting;
                first_asked = caches.pipelines.len();
                early = Some(read_back_rgba8(gpu, &targets.ldr));
            }
            if gate.shown() {
                shown = Some(read_back_rgba8(gpu, &targets.ldr));
                break;
            }
            std::thread::sleep(Duration::from_millis(16));
        }
        let shown_after = started.elapsed().as_secs_f64();
        let shown = shown.expect("the gate opened");
        let early = early.expect("a first frame");
        let report = gate.report();
        let built_stats = draw_until_ready(gpu, &frame, &timed, &visible, &mut caches, &view, &targets);
        let built = read_back_rgba8(gpu, &targets.ldr);
        let asked = caches.pipelines.len();
        let (stale, early_off) = (differing(&shown, &built), differing(&early, &built));
        println!(
            "gate {game:?} {scenario}: loaded in {:.2} s, shown after {frames} frames ({shown_after:.2} s); pipelines asked: first frame {first_asked}, old ordering's first {old_asked}, in all {asked}; shown vs built {stale} px, first frame ({first_waiting} waiting) vs built {early_off} px; built {} draws, {} waiting; report {report:?}",
            loaded.elapsed.as_secs_f64(),
            built_stats.draws,
            built_stats.draws_waiting,
        );
        assert!(built_stats.draws > 0, "the view draws");
        assert_eq!(stale, 0, "the first shown frame is the built frame");
        assert_eq!(first_asked, asked, "the first frame asked for every pipeline the view uses");
        assert_eq!(report.shaders.total as usize, asked);
        assert_eq!(report.shaders.done, report.shaders.total.saturating_sub(report.pipelines_pending), "the last progress report includes the final builds");
        // Controls: a frame drawn before anything was built (fresh caches,
        // every pipeline and texture pending) differs from the built one, so
        // the comparison sees a picture that is not whole. The gate's own
        // first frame is only reported: it can leave out draws that add
        // nothing from this view (a30 left 3 out under a cold shader cache
        // and still matched the built picture), and with a warm cache it can
        // be whole.
        let blank_off = differing(&blank, &built);
        println!("gate {game:?}: a frame before anything was built differs from the built one at {blank_off} px");
        assert!(blank_off > 0, "control: a frame drawn before anything was built differs from the built one");
        assert!(frames == 1 || old_asked < first_asked, "control: the old texture wait asks for fewer pipelines in its first frame");
    }

    #[test]
    fn the_first_shown_frame_is_the_built_frame_halo1() {
        gate_level(GameId::HaloCe, "BLAM_TEST_HCEEK", "levels\\a30\\a30", "levels/a30/a30.scenario");
    }

    #[test]
    fn the_first_shown_frame_is_the_built_frame_halo2() {
        gate_level(GameId::Halo2, "BLAM_TEST_H2EK", "scenarios\\solo\\03a_oldmombasa\\03a_oldmombasa", "scenarios/solo/03a_oldmombasa/03a_oldmombasa.scenario");
    }

    #[test]
    fn the_first_shown_frame_is_the_built_frame_halo3() {
        gate_level(GameId::Halo3, "BLAM_TEST_H3EK", "levels\\multi\\riverworld\\riverworld", "levels/multi/riverworld/riverworld.scenario");
    }

    #[test]
    fn the_first_shown_frame_is_the_built_frame_odst() {
        gate_level(GameId::Halo3Odst, "BLAM_TEST_ODSTEK", "levels\\atlas\\sc100\\sc100", "levels/atlas/sc100/sc100.scenario");
    }

    #[test]
    fn the_first_shown_frame_is_the_built_frame_reach() {
        gate_level(GameId::HaloReach, "BLAM_TEST_HREK", "levels\\multi\\30_settlement\\30_settlement", "levels/multi/30_settlement/30_settlement.scenario");
    }

    #[test]
    fn the_first_shown_frame_is_the_built_frame_halo4() {
        gate_level(GameId::Halo4, "BLAM_TEST_H4EK", "levels\\multi\\z11_valhalla\\z11_valhalla", "levels/multi/z11_valhalla/z11_valhalla.scenario");
    }

    #[test]
    fn the_first_shown_frame_is_the_built_frame_h2amp() {
        gate_level(GameId::Halo2Amp, "BLAM_TEST_H2AEK", r"levels\sway\ca_zanzibar\ca_zanzibar", "levels/sway/ca_zanzibar/ca_zanzibar.scenario");
    }
}

/// POP-IN: Halo 3's exposure meter in a still view, its surfaces read back
/// in bursts as the GPU returns them (every 6 frames, 6 at a time).
#[cfg(test)]
mod meter {
    use blam_sim::render::camera_fx_settings::{Exposure, ExposureMeter};

    fn exposure() -> Exposure {
        Exposure { auto: true, stops: 0.0, min: -10.0, max: 10.0, brightness: 0.0, blend_speed: 0.1, delay: 0.33 }
    }

    /// The still view: each frame drawn at the meter's exposure `e` gives
    /// the surface `L + e` (L = −2: the view settles at 2 stops), read back
    /// six frames at a time. `per_surface`: the meter takes one update per
    /// surface ([`ExposureMeter::step`]); else the old one update a frame,
    /// reusing the queue while nothing comes back. Returns the exposure per
    /// frame and, per frame, whether a surface came back.
    fn still_view(per_surface: bool, frames: usize) -> (Vec<f32>, Vec<bool>) {
        let x = exposure();
        let mut meter = ExposureMeter::default();
        let (mut drawn, mut out, mut arrived) = (Vec::new(), Vec::with_capacity(frames), Vec::with_capacity(frames));
        for frame in 0..frames {
            drawn.push(-2.0 + meter.exposure);
            let back: Vec<f32> = if frame % 6 == 5 { std::mem::take(&mut drawn) } else { Vec::new() };
            arrived.push(!back.is_empty());
            if per_surface {
                meter.step(&x, &back);
            } else {
                for &m in &back {
                    meter.sampled(m);
                }
                meter.update(&x);
            }
            out.push(meter.exposure);
        }
        (out, arrived)
    }

    /// One update per surface: the exposure changes only on frames a
    /// surface came back, rises to the view's 2 stops without swinging past,
    /// and comes to rest (the same value, bit for bit, ever after: its last
    /// steps fall under a float's step, as the game's do). Control: one
    /// update a frame moves the exposure on frames no surface came back.
    #[test]
    fn a_still_views_meter_comes_to_rest_and_steps_only_on_its_surfaces() {
        const FRAMES: usize = 400_000;
        let (exposure, arrived) = still_view(true, FRAMES);
        let moved_without = (1..FRAMES).filter(|&k| !arrived[k] && exposure[k] != exposure[k - 1]).count();
        let last_change = (1..FRAMES).rev().find(|&k| exposure[k] != exposure[k - 1]).unwrap_or(0);
        let peak = exposure.iter().copied().fold(f32::MIN, f32::max);
        let rest = exposure[FRAMES - 1];
        println!("per surface: rests at {rest} stops from frame {last_change}, peak {peak}");
        assert_eq!(moved_without, 0, "no surface, no step");
        assert!(last_change < FRAMES - 10_000, "the meter comes to rest (last change at frame {last_change})");
        assert!((rest - 2.0).abs() < 0.01 && peak <= 2.01, "it settles at the view's 2 stops, not swinging past them ({rest}, peak {peak})");

        let (old, old_arrived) = still_view(false, 10_000);
        let old_moved_without = (1..10_000).filter(|&k| !old_arrived[k] && old[k] != old[k - 1]).count();
        println!("control, one update a frame: {old_moved_without} frames moved with no surface back");
        assert!(old_moved_without > 0, "control: one update a frame steps on stale surfaces");
    }
}
