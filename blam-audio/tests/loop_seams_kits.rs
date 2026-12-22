//! Loop seams on a real kit: forge_halo's ambience at the user's camera
//! (2026-12-16 report: "a minuscule gap between looping"), rendered
//! offline for 90 s and scanned for dropouts. The cause was the loop queue
//! counting the playing piece as its own coverage, so the next piece was
//! drawn only after the voice ran dry (blam-sim `queued_coverage_ms`).

use std::sync::Arc;

use blam_audio::media::{LibraryConfig, MediaLibrary, MediaService};
use blam_audio::session::{AudioSession, SessionConfig};
use blam_sim::game::world_clock::{StepEvents, WorldClock};
use blam_sim::objects::object_placement::{CreationOptions, ObjectInputs, level_objects};
use blam_sim::scenario::scenario_zone_state::{Level, LevelInputs};
use blam_sim::sound::sound_commands::{ListenerState, PlaybackFeedback, SoundOp, SoundSettings};
use blam_sim::sound::sound_environment_definitions::listener_cluster;
use blam_sim::sound::sound_ids::WorldId;
use blam_sim::sound::sound_scene::{SceneInput, prepare_sound_scene};
use blam_sim::sound::sound_world::{SoundStep, SoundWorld};
use blam_sim::tag_files::test_kits::kit;
use blam_tags::game::GameId;

#[test]
#[ignore = "needs the Reach kit; set BLAM_TEST_HREK"]
fn reach_forge_halo_ambience_loops_without_gaps() {
    let game = GameId::HaloReach;
    let Some(kit) = kit(game) else { return };
    let tags = kit.tags();
    let scenario = "levels\\multi\\forge_halo\\forge_halo";
    let inputs = LevelInputs { scenario, selection: None, creation: CreationOptions::default(), previous: None, threads: 0 };
    let level = Level::load(&tags, &inputs).expect("loads");
    let objects = level_objects(&level, &ObjectInputs { cubemaps: &[], held_weapons: true }, &tags);
    let scene = SceneInput { lineage: 1, objects: &objects, placed: &[], level: Some(&level), water: None };
    let plan = prepare_sound_scene(&tags, &scene, &SoundSettings::default(), None).expect("plan");
    let at = [-66.86f32, -178.24, 7.56];
    let listener = ListenerState { position: at, ..ListenerState::default() };
    let cluster = listener_cluster(&level, at);
    let mut world = SoundWorld::new(WorldId { slot: 1, generation: 0 }, Arc::clone(&plan));
    let mut session = AudioSession::new(SessionConfig::default(), MediaService::new(MediaLibrary::new(LibraryConfig::default())));
    let mut clock = WorldClock::for_game(game);
    let events = StepEvents::default();
    let channels = session.output_layout().channels();
    let block = blam_audio::BLOCK_FRAMES;
    let rate = blam_audio::MIX_RATE as usize;
    let mut buffer = vec![0.0f32; block * channels];
    let mut mono: Vec<f32> = Vec::new();
    let mut feedback = Vec::new();
    let mut piece_starts: Vec<(u64, String)> = Vec::new();
    let ticks_per_block = (f64::from(clock.tick_rate()) * block as f64 / rate as f64).max(1.0) as u64;
    let seconds: usize = 90;
    let blocks = seconds * rate / block;
    for b in 0..blocks as u64 {
        let step = clock.advance_ticks(ticks_per_block);
        let input = SoundStep { plan: plan.id, step, listener, listener_teleported: false, listener_cluster: cluster, owners: &[], absent: &[], skipped: &[], events: &events, colliders: None, rain: 0.0, raining: None, underwater: None };
        let batch = world.advance(&input);
        for op in &batch.ops {
            match op {
                SoundOp::Start { request, pieces, .. } => piece_starts.push((b * block as u64, format!("start r{} {:?}", request.serial, pieces.iter().map(|p| (p.kind, p.media.0)).collect::<Vec<_>>()))),
                SoundOp::Queue { request, pieces, .. } => piece_starts.push((b * block as u64, format!("queue r{} {:?}", request.serial, pieces.iter().map(|p| (p.kind, p.media.0)).collect::<Vec<_>>()))),
                _ => {}
            }
        }
        session.submit(batch).expect("batch");
        if b < 60 {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        session.service(b * 1000 * block as u64 / rate as u64);
        session.render_into(&mut buffer);
        for f in buffer.chunks(channels) {
            mono.push(f.iter().map(|s| s.abs()).fold(0.0, f32::max));
        }
        feedback.clear();
        session.drain_feedback(&mut feedback);
        for f in &feedback {
            if let PlaybackFeedback::PieceStarted { request, seq, frame, .. } = f {
                piece_starts.push((*frame, format!("PieceStarted r{} seq {seq}", request.serial)));
            }
            if let PlaybackFeedback::PieceConsumed { request, seq, frame, .. } = f {
                piece_starts.push((*frame, format!("PieceConsumed r{} seq {seq}", request.serial)));
            }
            if let PlaybackFeedback::Starved { .. } = f {
                piece_starts.push((b * block as u64, format!("{f:?}")));
            }
        }
        let reply = world.feedback(&feedback);
        if !reply.is_empty() {
            session.submit(reply).expect("reply");
        }
    }
    // Dropouts: 2.5 ms windows whose peak is 18 dB under the median of the
    // surrounding 200 ms, after the first 2 s.
    let win = rate / 400;
    let peaks: Vec<f32> = mono.chunks(win).map(|w| w.iter().copied().fold(0.0, f32::max)).collect();
    let ctx = 80;
    let mut gaps = Vec::new();
    for i in (2 * 400)..peaks.len().saturating_sub(ctx) {
        let mut around: Vec<f32> = peaks[i - ctx..i + ctx].to_vec();
        around.sort_by(f32::total_cmp);
        let median = around[around.len() / 2];
        if median > 1e-4 && peaks[i] < median * 0.125 {
            gaps.push((i * win, peaks[i], median));
        }
    }
    eprintln!("{} windows, {} dropout windows", peaks.len(), gaps.len());
    let mut last = 0usize;
    for (frame, p, m) in gaps.iter().take(40) {
        if *frame < last + 4 * win && last != 0 {
            last = *frame;
            continue;
        }
        last = *frame;
        let t = *frame as f64 / rate as f64;
        let near: Vec<&String> = piece_starts.iter().filter(|(f, _)| (*f as i64 - *frame as i64).abs() < (rate / 10) as i64).map(|(_, s)| s).collect();
        eprintln!("gap at {t:.3}s peak {p:.5} median {m:.5} near {near:?}");
    }
    assert!(gaps.is_empty(), "{} dropout windows at loop seams", gaps.len());
}
