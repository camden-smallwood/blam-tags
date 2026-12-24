//! End to end on real kits: a level's sound plan, the sound world and the
//! playback session, run offline for a few seconds from a listener standing
//! at a sound scenery placement. Each game's test skips without its kit
//! (`BLAM_TEST_*EK`).
//!
//! What it checks: the plan has owners and recordings, the session starts
//! pieces (Wwise voices for Halo 4 and H2AMP), the rendered output is
//! audible ([`AUDIBLE_DBFS`]), and no recording fails for a reason other
//! than a missing bank or medium (which a kit may lack).

use std::sync::Arc;

use blam_audio::media::MediaService;
use blam_audio::session::{AudioSession, SessionConfig};
use blam_sim::game::world_clock::{StepEvents, WorldClock};
use blam_sim::objects::object_placement::{CreationOptions, ObjectInputs, level_objects};
use blam_sim::scenario::scenario_zone_state::{Level, LevelInputs};
use blam_sim::sound::sound_commands::{ListenerState, PlaybackFeedback, SilenceReason, SoundSettings};
use blam_sim::sound::sound_environment_definitions::listener_cluster;
use blam_sim::sound::sound_ids::WorldId;
use blam_sim::sound::sound_scene::{SceneInput, prepare_sound_scene};
use blam_sim::sound::sound_world::{SoundStep, SoundWorld};
use blam_sim::tag_files::test_kits::kit;
use blam_tags::game::GameId;

/// What one run saw.
#[derive(Debug, Default)]
struct Run {
    owners: usize,
    media: usize,
    starts: usize,
    /// Distinct Wwise starts observed over the run. Recent reports rotate.
    wwise_voices: usize,
    peak: f32,
    rms: f32,
    failures: Vec<(SilenceReason, String)>,
}

fn run(game: GameId, scenario: &str, seconds: u64) -> Option<Run> {
    let tags = kit(game)?.tags();
    let inputs = LevelInputs { scenario, selection: None, creation: CreationOptions::default(), previous: None, threads: 0 };
    let level = Level::load(&tags, &inputs).unwrap_or_else(|e| panic!("{scenario}: {e}"));
    let objects = level_objects(&level, &ObjectInputs { cubemaps: &[], held_weapons: true }, &tags);
    let scene = SceneInput { lineage: 1, objects: &objects, placed: &[], level: Some(&level), water: None };
    let plan = prepare_sound_scene(&tags, &scene, &SoundSettings::default(), None).unwrap_or_else(|e| panic!("{scenario}: {e}"));
    let mut out = Run { owners: plan.owners.len(), media: plan.media.len(), ..Run::default() };
    // Stand at the first owner with a loop (a sound scenery placement)
    // whose listener point lies inside a cluster, as a player always does:
    // Halo 2 refreshes nothing for a listener outside every cluster
    // (`0x451950` / `0x44F550`).
    let points: Vec<[f32; 3]> = plan.owners.iter().filter(|o| !o.attachments.is_empty()).map(|o| [o.transform[9], o.transform[10], o.transform[11] + 0.5]).collect();
    let at = points.iter().copied().find(|p| listener_cluster(&level, *p).bsp_cluster.is_some()).or_else(|| points.first().copied()).unwrap_or([0.0; 3]);
    if std::env::var_os("SCENE_KITS_DEBUG").is_some() {
        eprintln!("{scenario}: listener at {at:?} (first loop owner {:?}, cluster {:?})", points.first(), listener_cluster(&level, at).bsp_cluster);
    }
    let listener = ListenerState { position: at, ..ListenerState::default() };
    let cluster = listener_cluster(&level, at);
    let mut world = SoundWorld::new(WorldId { slot: 1, generation: 0 }, Arc::clone(&plan));
    // Media decode synchronously (`MediaService::deterministic`, as an
    // offline render does) and service time is the mix frame's: the run is
    // the same on every machine. With decode workers, a run that mixes
    // faster than real time hands the media service less time than the mix
    // covers, and what is heard depends on how fast the disk and decoders
    // are.
    let mut session = AudioSession::new(SessionConfig::default(), MediaService::deterministic());
    let mut clock = WorldClock::for_game(game);
    let events = StepEvents::default();
    let channels = session.output_layout().channels();
    let block = blam_audio::BLOCK_FRAMES;
    let mut buffer = vec![0.0f32; block * channels];
    let mut feedback = Vec::new();
    let mut voices = std::collections::HashSet::new();
    let mut unsupported = std::collections::HashSet::new();
    let (mut sum, mut count) = (0.0f64, 0u64);
    let ticks_per_block = (f64::from(clock.tick_rate()) * block as f64 / f64::from(blam_audio::MIX_RATE)).max(1.0) as u64;
    let blocks = seconds * u64::from(blam_audio::MIX_RATE) / block as u64;
    for b in 0..blocks {
        let step = clock.advance_ticks(ticks_per_block);
        let input = SoundStep { plan: plan.id, step, listener, listener_teleported: false, listener_cluster: cluster, owners: &[], absent: &[], skipped: &[], events: &events, colliders: None, rain: 0.0, raining: None, underwater: None };
        let batch = world.advance(&input);
        if std::env::var_os("SCENE_KITS_DEBUG").is_some() && b < 3 {
            for op in &batch.ops {
                match op {
                    blam_sim::sound::sound_commands::SoundOp::Start { voice, pieces, .. } => eprintln!("  start gain {:.4} dist {:.2} pieces {:?}", voice.spatial.gain, voice.spatial.distance, pieces.iter().map(|p| (p.kind, p.gain_db)).collect::<Vec<_>>()),
                    blam_sim::sound::sound_commands::SoundOp::SetSpatial { spatial, .. } if b == 2 => eprintln!("  spatial gain {:.4} dist {:.2}", spatial.gain, spatial.distance),
                    blam_sim::sound::sound_commands::SoundOp::SetGain { gain_db, .. } => eprintln!("  set gain {gain_db}"),
                    _ => {}
                }
            }
        }
        session.submit(batch).unwrap_or_else(|_| panic!("{scenario}: the session refused a batch"));
        session.service(session.frame() * 1000 / u64::from(blam_audio::MIX_RATE));
        session.render_into(&mut buffer);
        // Repeated posts can displace the reports of voices that started
        // earlier and are still audible, particularly on H2A Relic.
        if matches!(game, GameId::Halo4 | GameId::Halo2Amp) {
            for report in session.wwise_reports(world.id()) {
                voices.extend(report.voices.iter().map(|&(voice, _, _)| (report.playing, voice)));
                if report.ended == Some(SilenceReason::UnsupportedCodec) {
                    unsupported.insert(report.event_name);
                }
            }
        }
        for s in &buffer {
            out.peak = out.peak.max(s.abs());
            sum += f64::from(*s) * f64::from(*s);
            count += 1;
        }
        feedback.clear();
        session.drain_feedback(&mut feedback);
        for f in &feedback {
            match f {
                PlaybackFeedback::PieceStarted { .. } => out.starts += 1,
                PlaybackFeedback::MediaFailed { reason, detail, .. } => out.failures.push((*reason, detail.clone())),
                _ => {}
            }
        }
        let reply = world.feedback(&feedback);
        if !reply.is_empty() {
            session.submit(reply).unwrap_or_else(|_| panic!("{scenario}: the session refused a feedback batch"));
        }
    }
    out.rms = (sum / count.max(1) as f64).sqrt() as f32;
    out.wwise_voices = voices.len();
    if !unsupported.is_empty() {
        eprintln!("{scenario}: unsupported Wwise post sources: {unsupported:?}");
    }
    if out.starts == 0 && out.wwise_voices == 0 {
        // Why nothing played: the world's latest recorded outcomes.
        for o in world.snapshot().recent.iter().rev().take(12) {
            eprintln!("  {scenario}: {:?}: {}", o.reason, o.detail);
        }
    }
    eprintln!("{scenario}: {} owners, {} recordings, {} pieces started, {} Wwise voices, peak {:.4}, rms {:.5}, {} failures {:?}", out.owners, out.media, out.starts, out.wwise_voices, out.peak, out.rms, out.failures.len(), out.failures.iter().take(3).collect::<Vec<_>>());
    Some(out)
}

/// The floor every title's scene must pass, peak dBFS. The listener
/// stands at a looping sound scenery placement, inside that loop's minimum
/// distance, where the game plays it at its authored level with no
/// distance attenuation; level ambience beds there are plainly audible on
/// ordinary playback, which −40 dBFS stands for. It is a statement of what
/// the game makes heard at that spot, not a value read off these runs: a
/// scene whose beds never start (banks or media lost, streams ended early)
/// renders silence, far below it.
const AUDIBLE_DBFS: f32 = -40.0;

/// The scene is audible: its peak passes [`AUDIBLE_DBFS`].
fn check_audible(run: &Run, scenario: &str) {
    let floor = 10f32.powf(AUDIBLE_DBFS / 20.0);
    let peak_db = 20.0 * run.peak.max(1e-12).log10();
    assert!(run.peak > floor, "{scenario}: peak {peak_db:.1} dBFS is below the audible floor {AUDIBLE_DBFS} dBFS");
}

/// No recording is corrupt or unsupported.
fn check_no_bad_media(run: &Run, scenario: &str) {
    let bad: Vec<_> = run.failures.iter().filter(|(r, _)| matches!(r, SilenceReason::CorruptData | SilenceReason::UnsupportedCodec)).collect();
    assert!(bad.is_empty(), "{scenario}: {bad:?}");
}

/// A classic title's level sounds: something starts, the mix is audible
/// and no recording is corrupt or unsupported.
fn check_classic(run: &Run, scenario: &str) {
    assert!(run.owners > 0 && run.media > 0, "{scenario}: no owners or recordings in the plan");
    assert!(run.starts > 0, "{scenario}: nothing started");
    check_audible(run, scenario);
    check_no_bad_media(run, scenario);
}

/// A Wwise title's level sounds (Halo 4, H2AMP): its posts start voices
/// inside the session (no world pieces, no plan recordings), the mix is
/// audible and no recording is corrupt or unsupported.
fn check_wwise(run: &Run, scenario: &str) {
    assert!(run.owners > 0, "{scenario}: no owners");
    assert!(run.wwise_voices > 0, "{scenario}: no Wwise voice started");
    check_audible(run, scenario);
    check_no_bad_media(run, scenario);
}

#[test]
#[ignore = "needs the Halo CE kit; set BLAM_TEST_HCEEK"]
fn halo_ce_a10_sounds() {
    if let Some(run) = run(GameId::HaloCe, "levels\\a10\\a10", 6) {
        check_classic(&run, "a10");
    }
}

#[test]
#[ignore = "needs the Halo 2 kit; set BLAM_TEST_H2EK"]
fn halo_2_elongation_sounds() {
    if let Some(run) = run(GameId::Halo2, "scenarios\\multi\\elongation\\elongation", 6) {
        check_classic(&run, "elongation");
    }
}

#[test]
#[ignore = "needs the Halo 3 kit; set BLAM_TEST_H3EK"]
fn halo_3_guardian_sounds() {
    if let Some(run) = run(GameId::Halo3, "levels\\multi\\guardian\\guardian", 6) {
        check_classic(&run, "guardian");
    }
}

#[test]
#[ignore = "needs the ODST kit; set BLAM_TEST_ODSTEK"]
fn odst_sc100_sounds() {
    if let Some(run) = run(GameId::Halo3Odst, "levels\\atlas\\sc100\\sc100", 6) {
        check_classic(&run, "sc100");
    }
}

#[test]
#[ignore = "needs the Reach kit; set BLAM_TEST_HREK"]
fn reach_forge_halo_sounds() {
    if let Some(run) = run(GameId::HaloReach, "levels\\multi\\forge_halo\\forge_halo", 6) {
        check_classic(&run, "forge_halo");
    }
}

#[test]
#[ignore = "needs the Halo 4 kit; set BLAM_TEST_H4EK"]
fn halo_4_valhalla_sounds() {
    if let Some(run) = run(GameId::Halo4, "levels\\firefight\\ff92_valhalla\\ff92_valhalla", 8) {
        check_wwise(&run, "ff92_valhalla");
    }
}

#[test]
#[ignore = "needs the Halo 2 Anniversary multiplayer kit with its sound packages; set BLAM_TEST_H2AEK"]
fn halo_2_anniversary_relic_sounds() {
    if let Some(run) = run(GameId::Halo2Amp, "levels\\sway\\ca_relic\\ca_relic", 8) {
        check_wwise(&run, "ca_relic");
    }
}

/// Post a Warthog's engine start event on its own emitter, play two seconds,
/// post its stop event and play three more, through the kit's PC Wwise
/// packages. The start must run its authored Play on the loop target and
/// sound; the stop must reach that loop's live voices, and the engine must
/// die away after it. What the posts are and which target they act on is
/// the bank's, not ours.
fn check_engine_start_and_stop(game: GameId, start_event: &str, stop_event: &str, loop_target: u32) {
    use blam_audio::offline::render_offline;
    use blam_audio::wwise::ActionOutcome;
    use blam_sim::game::world_clock::{Tick, TickTime};
    use blam_sim::sound::sound_banks::{BankRequest, BankScope};
    use blam_sim::sound::sound_commands::{SoundBatch, SoundOp, VoiceParams};
    use blam_sim::sound::sound_ids::{OwnerId, ProducerKind, RequestId, RoleId};
    use blam_sim::sound::sound_media::{wwise_package_dir, wwise_short_id};

    let Some(root) = blam_sim::tag_files::test_kits::kit_root(game) else { return };
    let packages = wwise_package_dir(&root);
    if !packages.join("sfxbank.pck").is_file() {
        eprintln!("skip: {game:?} has no Wwise event bank package in {}", packages.display());
        return;
    }
    let banks = Arc::new(BankRequest { packages: Arc::from(packages.as_path()), language: Some(Arc::from("english(us)")), scope: BankScope::All, packs: None });
    let world = WorldId { slot: 1, generation: 0 };
    let owner = OwnerId { world, slot: 1, generation: 0 };
    let role = RoleId { owner, producer: ProducerKind::Attachment, ordinal: 12, part: 0 };
    let (start, stop) = (RequestId { world, serial: 1 }, RequestId { world, serial: 2 });
    let mut session = AudioSession::new(SessionConfig::default(), MediaService::deterministic());
    session.set_world_game(world, game);
    let post = |request, event: &str, at: u64| SoundOp::PostEvent {
        request,
        role,
        at: TickTime::at(Tick(at)),
        event_id: wwise_short_id(event),
        event_name: event.to_owned(),
        voice: VoiceParams::default(),
        external: None,
    };
    // The RMS of the last half second of `seconds` rendered.
    let rms = |session: &mut AudioSession, seconds: u64| {
        let pcm = render_offline(session, seconds * u64::from(blam_audio::MIX_RATE), blam_audio::BLOCK_FRAMES);
        assert!(pcm.iter().all(|sample| sample.is_finite()), "{game:?}: non-finite Warthog PCM");
        let tail = &pcm[pcm.len() - pcm.len() / (2 * seconds as usize)..];
        (tail.iter().map(|s| f64::from(*s).powi(2)).sum::<f64>() / tail.len().max(1) as f64).sqrt()
    };

    let mut first = SoundBatch::new(world);
    first.sequence = 1;
    first.to = Tick(1);
    first.push(SoundOp::LoadBanks(Arc::clone(&banks)));
    first.push(post(start, start_event, 0));
    assert!(session.submit(first).is_ok());
    let playing = rms(&mut session, 2);

    let mut second = SoundBatch::new(world);
    second.sequence = 2;
    second.from = Tick(120);
    second.to = Tick(121);
    second.push(post(stop, stop_event, 120));
    assert!(session.submit(second).is_ok());
    let released = rms(&mut session, 3);

    let reports = session.wwise_reports(world);
    let report = |request| reports.iter().find(|report| report.playing == request).unwrap_or_else(|| panic!("{game:?}: no Wwise report for {request:?}: {reports:#?}"));
    let started = report(start);
    assert!(
        !started.voices.is_empty()
            && started.actions.iter().any(|action| action.kind == "Play" && action.target == loop_target && action.outcome == ActionOutcome::Executed),
        "{game:?}: {start_event} did not start its authored loop: {started:#?}"
    );
    let stopped = report(stop);
    assert!(
        stopped.actions.iter().any(|action| {
            action.kind == "Stop"
                && action.target == loop_target
                && action.outcome == ActionOutcome::Executed
                && action.detail.split_once(" voices,").is_some_and(|(count, _)| count.parse::<usize>().is_ok_and(|count| count > 0))
        }),
        "{game:?}: {stop_event} did not reach a live voice under the loop target: {stopped:#?}"
    );
    eprintln!("{game:?} Warthog engine RMS playing {playing:.7}, after the stop {released:.7}");
    assert!(playing > 1e-4 && playing > 2.0 * released, "{game:?}: RMS playing {playing:.6}, after the stop {released:.6}");
}

#[test]
fn halo4_warthog_engine_offline_playback() {
    check_engine_start_and_stop(GameId::Halo4, "play_vehicles_storm_warthog_nonplayer_engine_mikecav", "play_vehicles_storm_warthog_nonplayer_engine_out_mikecav", 930_525_504);
}

#[test]
fn h2amp_warthog_engine_offline_playback() {
    check_engine_start_and_stop(GameId::Halo2Amp, "ca_vhcle_warthog_engine_lp_start_nonplayer", "ca_vhcle_warthog_engine_lp_stop_nonplayer", 177_979_573);
}
