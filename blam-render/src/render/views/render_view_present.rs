//! When a view shows a world: only once its picture is whole.
//!
//! Pipelines build and textures decode on workers, so a frame drawn before
//! they land would leave out the draws that wait on them, and a level would
//! appear layer by layer over seconds. Sapien and the games show nothing of a
//! level until it is loaded, then the whole of it. So a view keeps its last
//! picture, or the app its loading card, until one frame left nothing out,
//! everything the world can draw from any heading is there, and the exposure
//! has come to rest (`PresentGate`).
//!
//! The card itself is the app's; what it counts is in [`GateReport`].

use crate::render::render::FrameStats;

/// How a view stands after its last frame: the app's loading card reads it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GateReport {
    /// The view's picture is shown: a frame of its world left nothing out.
    pub shown: bool,
    /// Frames asked for while it waited.
    pub frames: u32,
    /// The renderer has finished preparing the world's other viewpoints.
    pub warmed: bool,
    /// The current camera has a stable exposure reading.
    pub settled: bool,
    /// What the last waiting frame left out: draws and copies on their
    /// pipelines, full-screen stages on theirs, draws on their textures.
    pub pipelines: u32,
    pub screens: u32,
    pub textures: u32,
    /// This tab's pipeline requests not yet built and textures not yet
    /// decoded. Another tab's never keep it waiting.
    pub pipelines_pending: u32,
    pub textures_pending: u32,
    /// The shaders (pipelines) this world asked for, and how many of them are
    /// built. They stand still once the picture is shown.
    pub shaders: Count,
}

impl GateReport {
    /// What the loading card counts. Textures are left out: they land long
    /// before the last shader does.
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

/// What a loading card counts under its rings: each count that is there is a
/// line.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LoadingProgress {
    /// Tags read of those the level is predicted to need, from a loader that
    /// predicts them.
    pub predicted_tags: Option<Count>,
    /// Shaders (pipelines) built of those the view asked for while it waits.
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

/// Whether a view shows the world it is given. One for each world in each
/// view: another world starts it again ([`Self::begin`]), a resize does not.
#[derive(Debug, Default)]
pub(super) struct PresentGate {
    report: GateReport,
    /// The finished pipelines the tab held before this world's first frame:
    /// not this world's to count.
    pipelines_before: Option<u32>,
}

impl PresentGate {
    pub fn shown(&self) -> bool {
        self.report.shown
    }

    pub fn report(&self) -> GateReport {
        self.report
    }

    /// Another world comes to the view.
    pub fn begin(&mut self) {
        *self = Self::default();
    }

    /// Note a frame that left out what `stats` say. `warmed`: the speculative
    /// pass has finished within its budget. `settled`: the exposure has
    /// come to rest and the counts the frame goes by have come back. The first
    /// frame that leaves nothing out with both true shows the world, and it
    /// stays shown until [`Self::begin`].
    pub fn note(&mut self, stats: &FrameStats, warmed: bool, settled: bool, pipelines_pending: usize, textures_pending: usize) {
        if self.report.shown {
            return;
        }
        let whole = !stats.picture_held && stats.draws_waiting == 0;
        let shown = whole && warmed && settled;
        self.report = GateReport {
            shown,
            warmed,
            settled,
            frames: self.report.frames.saturating_add(u32::from(!shown)),
            pipelines: stats.waiting_pipelines,
            screens: stats.waiting_screens,
            textures: stats.waiting_textures,
            pipelines_pending: pipelines_pending as u32,
            textures_pending: textures_pending as u32,
            shaders: self.report.shaders,
        };
    }

    /// Start counting this world's shaders, once: the tab holds `held`
    /// pipelines, `pending` of them not built. Those that are building
    /// already were sent ahead by the world's load, so they count.
    pub fn count_shaders_from(&mut self, held: usize, pending: usize) {
        self.pipelines_before.get_or_insert(held.saturating_sub(pending) as u32);
    }

    /// Count this world's shaders: the tab now holds `held` pipelines,
    /// `pending` of them not yet built. They stand still once shown.
    pub fn note_shaders(&mut self, held: usize, pending: usize) {
        if self.report.shown {
            return;
        }
        let total = (held as u32).saturating_sub(self.pipelines_before.unwrap_or(0));
        self.report.shaders = Count { done: total.saturating_sub(pending as u32), total };
    }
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
            picture_held: pipelines + screens + textures > 0,
            ..FrameStats::default()
        }
    }

    /// The gate opens on the first frame that leaves nothing out once the
    /// warm-up and the exposure are done, stays open while the world lives,
    /// and starts again with another one.
    #[test]
    fn the_gate_opens_on_the_first_whole_frame_of_each_level() {
        let mut gate = PresentGate::default();
        gate.note(&waiting(3, 1, 2), false, true, 7, 4);
        let report = gate.report();
        assert!(!report.shown);
        assert_eq!((report.frames, report.pipelines, report.screens, report.textures), (1, 3, 1, 2));
        assert_eq!((report.pipelines_pending, report.textures_pending), (7, 4));
        gate.note(&waiting(0, 0, 0), false, true, 2, 0);
        assert!(!gate.shown(), "the other headings are still loading");
        gate.note(&waiting(0, 0, 0), true, false, 0, 0);
        assert!(!gate.shown(), "the exposure still moves");
        gate.note(&waiting(0, 0, 0), true, true, 0, 0);
        assert!(gate.shown());
        assert_eq!(gate.report().frames, 3, "the shown frame did not wait");
        gate.note(&waiting(5, 0, 0), true, false, 5, 0);
        assert!(gate.shown(), "a shown world stays shown");
        gate.begin();
        gate.note(&waiting(1, 0, 0), true, true, 1, 0);
        assert!(!gate.shown(), "another world waits for its own whole frame");
        assert_eq!(gate.report().frames, 1);
    }

    /// The card counts the shaders this world asked for: those the tab had
    /// built before are not among them, those the load sent ahead are.
    /// Textures are never a line, and a card with nothing to count has none.
    #[test]
    fn the_card_counts_shaders_as_they_build_and_never_textures() {
        let mut gate = PresentGate::default();
        gate.count_shaders_from(44, 4);
        gate.note(&FrameStats::default(), false, false, 4, 9);
        assert_eq!(gate.report().progress().lines(), Vec::<String>::new());
        gate.note_shaders(52, 12);
        assert_eq!(gate.report().progress().lines(), ["Shaders 0 / 12"]);
        // Asked again: the count starts once.
        gate.count_shaders_from(52, 0);
        gate.note_shaders(60, 5);
        assert_eq!(gate.report().shaders, Count { done: 15, total: 20 });
        gate.note_shaders(60, 0);
        gate.note(&waiting(0, 0, 0), true, true, 0, 0);
        gate.note_shaders(90, 3);
        assert_eq!(gate.report().shaders, Count { done: 20, total: 20 }, "a shown world counts no more");
        gate.begin();
        gate.count_shaders_from(90, 0);
        gate.note_shaders(91, 1);
        assert_eq!(gate.report().shaders, Count { done: 0, total: 1 }, "another world counts its own");
    }

    #[test]
    fn a_predicted_tag_count_is_a_line_only_when_there_is_one() {
        assert_eq!(LoadingProgress::default().lines(), Vec::<String>::new());
        assert_eq!(LoadingProgress { predicted_tags: None, shaders: Some(Count::default()) }.lines(), Vec::<String>::new());
        assert_eq!(
            LoadingProgress { predicted_tags: Some(Count { done: 12, total: 80 }), shaders: Some(Count { done: 3, total: 9 }) }.lines(),
            ["Tags 12 / 80", "Shaders 3 / 9"]
        );
    }
}

/// The first picture of a level of each game, drawn through the host as the
/// app draws it.
#[cfg(all(test, target_os = "macos"))]
mod first_picture {
    use std::time::{Duration, Instant};

    use blam_sim::game::game_rules::GameRules;
    use blam_tags::game::GameId;

    use super::GateReport;
    use crate::harness::device::gpu_for;
    use crate::harness::world_shot::WorldShot;
    use crate::rasterizer::Gpu;
    use crate::rasterizer::rasterizer_readback::read_back_rgba8;
    use crate::rasterizer::rasterizer_render_targets::{LDR_FORMAT, hdr_target_format};
    use crate::render::render::FrameStats;
    use crate::render::render_frame_graph::GraphCaps;
    use crate::render::render_record::make_target;
    use crate::render::render_rules::RenderRules;
    use crate::render::views::render_view::{ViewUse, ViewportResources};
    use crate::render::views::render_view_frame::{OwnerId, ViewId, ViewInput, ViewProblem, ViewState};

    const SIZE: [u32; 2] = [640, 360];
    const VIEW: ViewId = ViewId(1);

    /// A pane of the app: its host and what it keeps of the view.
    struct Pane {
        gpu: &'static Gpu,
        host: ViewportResources,
        state: ViewState,
        caps: GraphCaps,
        app_frame: u64,
    }

    impl Pane {
        /// One app frame.
        fn draw(&mut self, shot: &WorldShot, input: &mut ViewInput) -> (GateReport, FrameStats) {
            self.app_frame += 1;
            input.app_frame = self.app_frame;
            self.host.begin_app_frame(self.app_frame, &[(VIEW, ViewUse::Visible)]);
            let world = &shot.preview.world;
            let frame = world.view_frame(&mut self.state, input, &self.caps);
            let warm = world.warm_frame(&mut self.state, input, &self.caps);
            let packet = world.packet(frame, warm, &self.state);
            let mut encoder = self.gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("first picture") });
            self.host.prepare(&packet, &mut encoder);
            self.gpu.queue.submit([encoder.finish()]);
            self.state.feedback.read(|report| {
                match &report.problem {
                    Some(ViewProblem::Fatal(why) | ViewProblem::OutOfMemory(why)) => panic!("the level is not drawn: {why}"),
                    Some(ViewProblem::Partial(why)) => eprintln!("drawn without something: {why}"),
                    None => {}
                }
                (report.gate, report.stats.clone())
            })
        }

        /// What the pane shows.
        fn picture(&self) -> Vec<u8> {
            let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC;
            let target = make_target(self.gpu, "first picture", LDR_FORMAT, SIZE, usage).expect("a target");
            let mut encoder = self.gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("first picture") });
            let mut pass = encoder
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("first picture"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &target.view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::GREEN), store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                })
                .forget_lifetime();
            self.host.paint(VIEW, &mut pass);
            drop(pass);
            self.gpu.queue.submit([encoder.finish()]);
            read_back_rgba8(self.gpu, &target)
        }
    }

    /// Pixels of `a` and `b` (RGBA8) that differ by more than 2 in a channel.
    fn differing(a: &[u8], b: &[u8]) -> usize {
        a.chunks(4).zip(b.chunks(4)).filter(|(x, y)| x.iter().zip(*y).any(|(p, q)| p.abs_diff(*q) > 2)).count()
    }

    /// The level's first shown picture is the one it has once nothing builds
    /// any more, and what lies behind the camera is there when it turns.
    fn the_first_shown_frame_is_the_built_frame(game: GameId, scenario: &str) {
        let Some(mut shot) = WorldShot::level(game, scenario, None) else { return };
        let gpu = gpu_for("the_first_shown_frame_is_the_built_frame").expect("WorldShot already acquired the adapter");
        // The app steps a world before it draws it for the first time.
        shot.advance_to(1.0 / 60.0);
        let world = &shot.preview.world;
        let rules = GameRules::of(Some(game)).camera;
        let mut camera = shot.opening_camera();
        let mut input = shot.input(camera.view(rules, SIZE));
        let mut host = ViewportResources::new(gpu, LDR_FORMAT);
        host.decode_textures_on_workers(4);
        let hdr = hdr_target_format(gpu, RenderRules::of(world.assets.game).hdr);
        let mut pane = Pane { gpu, host, state: ViewState::new(VIEW, OwnerId(1), world), caps: GraphCaps::of(gpu, hdr, SIZE), app_frame: 0 };

        let started = Instant::now();
        let (gate, stats) = loop {
            let (gate, stats) = pane.draw(&shot, &mut input);
            assert_eq!(gate.shown, pane.host.has_picture(VIEW), "a picture is shown exactly when the gate is open");
            if gate.shown {
                break (gate, stats);
            }
            assert!(started.elapsed() < Duration::from_secs(600), "the gate never opened: {gate:?}, {stats:?}");
            std::thread::sleep(Duration::from_millis(16));
        };
        let first = pane.picture();
        println!("{game:?} {scenario}: shown after {} frames, {:.2} s; {gate:?}", gate.frames, started.elapsed().as_secs_f64());
        assert!(stats.draws > 0, "the view draws");
        assert_eq!((gate.pipelines_pending, gate.textures_pending), (0, 0));
        assert_eq!(gate.shaders.done, gate.shaders.total, "the last count includes the last builds");

        let (_, built) = pane.draw(&shot, &mut input);
        assert!(!built.picture_held && built.draws_waiting == 0);
        assert_eq!(differing(&first, &pane.picture()), 0, "the first shown frame is the built frame");

        camera.yaw += std::f32::consts::PI;
        input.view = camera.view(rules, SIZE);
        let (_, turned) = pane.draw(&shot, &mut input);
        assert!(!turned.picture_held, "what lies behind the camera was loaded before the level was shown: {turned:?}");

        let parked = pane.picture();
        let spare = pane.host.residency().spare_picture_bytes;
        assert!(spare > 0);
        for _ in 0..crate::render::render_target_pool::AGE {
            pane.app_frame += 1;
            pane.host.begin_app_frame(pane.app_frame, &[(VIEW, ViewUse::Visible)]);
        }
        assert_eq!(pane.host.residency().spare_picture_bytes, spare);
        pane.app_frame += 1;
        pane.host.begin_app_frame(pane.app_frame, &[(VIEW, ViewUse::Visible)]);
        assert_eq!(pane.host.residency().spare_picture_bytes, 0);
        assert_eq!(pane.picture(), parked);
        camera.yaw -= std::f32::consts::PI;
        input.view = camera.view(rules, SIZE);
        let (_, resumed) = pane.draw(&shot, &mut input);
        assert!(!resumed.picture_held && resumed.errors.is_empty(), "{resumed:?}");
        assert_eq!(pane.host.residency().spare_picture_bytes, spare);

        pane.app_frame += 1;
        pane.host.begin_app_frame(pane.app_frame, &[(VIEW, ViewUse::Hidden)]);
        assert!(pane.host.has_picture(VIEW), "hiding releases the targets, not the last picture");
        pane.app_frame += 1;
        pane.host.begin_app_frame(pane.app_frame, &[(VIEW, ViewUse::Asleep)]);
        assert!(pane.host.has_picture(VIEW), "a sleeping pane still has its last picture");
        pane.app_frame += 1;
        pane.host.begin_app_frame(pane.app_frame, &[]);
        assert!(!pane.host.has_picture(VIEW), "a closed pane has no picture to paint");
    }

    #[test]
    fn the_first_shown_frame_is_the_built_frame_halo1() {
        the_first_shown_frame_is_the_built_frame(GameId::HaloCe, r"levels\a30\a30");
    }

    #[test]
    fn the_first_shown_frame_is_the_built_frame_halo2() {
        the_first_shown_frame_is_the_built_frame(GameId::Halo2, r"scenarios\solo\03a_oldmombasa\03a_oldmombasa");
    }

    #[test]
    fn the_first_shown_frame_is_the_built_frame_halo3() {
        the_first_shown_frame_is_the_built_frame(GameId::Halo3, r"levels\multi\riverworld\riverworld");
    }

    #[test]
    fn the_first_shown_frame_is_the_built_frame_odst() {
        the_first_shown_frame_is_the_built_frame(GameId::Halo3Odst, r"levels\atlas\sc100\sc100");
    }

    #[test]
    fn the_first_shown_frame_is_the_built_frame_reach() {
        the_first_shown_frame_is_the_built_frame(GameId::HaloReach, r"levels\multi\30_settlement\30_settlement");
    }

    #[test]
    fn the_first_shown_frame_is_the_built_frame_halo4() {
        the_first_shown_frame_is_the_built_frame(GameId::Halo4, r"levels\multi\z11_valhalla\z11_valhalla");
    }

    #[test]
    fn the_first_shown_frame_is_the_built_frame_h2amp() {
        the_first_shown_frame_is_the_built_frame(GameId::Halo2Amp, r"levels\sway\ca_zanzibar\ca_zanzibar");
    }

    /// A reloaded level (another load of the same scenario, a new world in
    /// the same pane) keeps the last picture the pane showed until its own
    /// gate opens: never the loading card, never a half-built frame.
    /// Control: the first world of a fresh pane has nothing to hold.
    #[test]
    fn a_reloaded_level_keeps_the_last_picture_till_it_is_whole() {
        const SCENARIO: &str = r"levels\multi\riverworld\riverworld";
        let Some(mut shot) = WorldShot::level(GameId::Halo3, SCENARIO, None) else { return };
        let gpu = gpu_for("a_reloaded_level_keeps_the_last_picture_till_it_is_whole").expect("WorldShot already acquired the adapter");
        shot.advance_to(1.0 / 60.0);
        let rules = GameRules::of(Some(GameId::Halo3)).camera;
        let camera = shot.opening_camera();
        let mut input = shot.input(camera.view(rules, SIZE));
        let mut host = ViewportResources::new(gpu, LDR_FORMAT);
        host.decode_textures_on_workers(4);
        let hdr = hdr_target_format(gpu, RenderRules::of(shot.preview.world.assets.game).hdr);
        let state = ViewState::new(VIEW, OwnerId(1), &shot.preview.world);
        let mut pane = Pane { gpu, host, state, caps: GraphCaps::of(gpu, hdr, SIZE), app_frame: 0 };

        let (gate, _) = pane.draw(&shot, &mut input);
        assert!(!gate.shown && !pane.host.has_picture(VIEW), "control: a fresh pane's first frame has nothing to show");
        let started = Instant::now();
        while !pane.draw(&shot, &mut input).0.shown {
            assert!(started.elapsed() < Duration::from_secs(600), "the first level never opened its gate");
            std::thread::sleep(Duration::from_millis(16));
        }
        let held = pane.picture();

        let Some(mut reloaded) = WorldShot::level(GameId::Halo3, SCENARIO, None) else { return };
        reloaded.advance_to(1.0 / 60.0);
        pane.state = ViewState::new(VIEW, OwnerId(1), &reloaded.preview.world);
        let mut input = reloaded.input(camera.view(rules, SIZE));
        let started = Instant::now();
        let mut waited = 0;
        loop {
            let (gate, _) = pane.draw(&reloaded, &mut input);
            if gate.shown {
                break;
            }
            waited += 1;
            assert!(pane.host.has_picture(VIEW), "pass {waited} of the reload shows the card");
            assert_eq!(differing(&held, &pane.picture()), 0, "pass {waited} of the reload is not the held picture");
            assert!(started.elapsed() < Duration::from_secs(600), "the reloaded level never opened its gate");
            std::thread::sleep(Duration::from_millis(16));
        }
        println!("riverworld: the reloaded level waited {waited} passes behind the held picture");
        assert!(waited > 0, "the reload's gate opened at once: nothing was held, the case is not tested");
    }
}

/// Halo 3's exposure meter in a still view whose surfaces come back in
/// bursts, as a GPU returns them (every 6 frames, 6 at a time).
#[cfg(test)]
mod meter {
    use blam_sim::render::camera_fx_settings::{Exposure, ExposureMeter, ExposureRules, Measured};

    /// Each frame drawn at the exposure `e` gives the surface `L + e`, `L`
    /// being -2: the view settles at 2 stops. The meter rises to it, never
    /// swings past it, and comes to rest: the same value, bit for bit, ever
    /// after (its last steps fall under a float's step, as the game's do).
    #[test]
    fn a_still_views_meter_comes_to_rest_however_its_surfaces_arrive() {
        const FRAMES: usize = 200_000;
        const LIGHT: f32 = -2.0;
        let settings = Exposure { auto: true, stops: 0.0, min: -10.0, max: 10.0, brightness: 0.0, blend_speed: 0.1, delay: 0.33 };
        let mut meter = ExposureMeter::new(ExposureRules::HALO3);
        let (mut drawn, mut last, mut last_change, mut peak) = (Vec::new(), 0.0f32, 0, f32::MIN);
        for frame in 0..FRAMES {
            drawn.push(Measured { intensity: LIGHT + last, at: last });
            let arrived = if frame % 6 == 5 { std::mem::take(&mut drawn) } else { Vec::new() };
            let stops = meter.update(&settings, &arrived);
            if stops != last {
                last_change = frame;
            }
            peak = peak.max(stops);
            last = stops;
        }
        assert!(last_change < FRAMES / 4 * 3, "the meter comes to rest (last change at frame {last_change})");
        assert!((last - 2.0).abs() < 0.01 && peak <= 2.01, "it settles at the view's 2 stops, not swinging past them ({last}, peak {peak})");
    }
}
