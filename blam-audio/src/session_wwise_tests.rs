//! The Wwise bus mixers in a session (`World::wwise_sync_mixers`,
//! `wwise_mixer_route`, `wwise_mixers`): a voice's output chain makes a
//! mixer for each bus with effect slots, the master bus's chain runs on the
//! world's mix, and each preset is noted once.

use std::path::PathBuf;
use std::sync::Arc;

use blam_sim::game::world_clock::Tick;
use blam_sim::sound::sound_ids::OwnerId;
use blam_tags::audio::wwise::hirc_records::{FxObject, FxSlot, HircObject, NodeFx, fx_plugin};

use super::*;
use crate::MIX_CHANNELS;
use crate::diagnostics::CoverageStatus;
use crate::wwise::test_graph::{bus, event_object, play, sound};

const W1: WorldId = WorldId { slot: 1, generation: 0 };

fn fx_chain(fx_id: u32, bypass_bits: u8) -> NodeFx {
    NodeFx { override_parent: false, bypass_bits, effects: vec![FxSlot { index: 0, fx_id, is_share_set: false, is_rendered: false }] }
}

fn fx(id: u32, plugin_id: u32, floats: &[f32], tail: &[u8]) -> HircObject {
    let mut params: Vec<u8> = floats.iter().flat_map(|f| f.to_le_bytes()).collect();
    params.extend_from_slice(tail);
    HircObject::FxCustom(FxObject { id, plugin_id, params, media: Vec::new(), rtpcs: Vec::new() })
}

/// Master bus 1 carries the H4 ML1 (slot 0) and a FutzBox (slot 1,
/// bypassed by `0x02`); the voice's bus 900 carries a Convolution Reverb.
/// After a post: the master chain is in place, bus 900 has a mixer feeding
/// the pre-master mix, and the coverage lists ML1 (approximation) and the
/// Convolution (passed through), each noted once.
#[test]
fn a_posted_voice_builds_its_bus_mixers_and_the_master_chain() {
    let packages = PathBuf::from("/nonexistent/blam-audio-test/sound/pc");
    let mut graph = WwiseGraph::new(packages.clone(), None);
    let mut master = bus(1, 0, -4.0);
    master.fx = NodeFx {
        override_parent: false,
        bypass_bits: 0x02,
        effects: vec![FxSlot { index: 0, fx_id: 77, is_share_set: false, is_rendered: false }, FxSlot { index: 1, fx_id: 78, is_share_set: false, is_rendered: false }],
    };
    let mut child = bus(900, 1, 0.0);
    child.fx = fx_chain(79, 0);
    let mut s100 = sound(100, 5, 0, &[]);
    s100.base.override_bus_id = 900;
    let mut ml1_tail = Vec::new();
    ml1_tail.extend_from_slice(&3u32.to_le_bytes());
    for o in [
        HircObject::Bus(master),
        HircObject::Bus(child),
        fx(77, fx_plugin::MCDSP_ML1, &[-0.1, 0.0, 30.0, 80.0], &ml1_tail),
        fx(78, fx_plugin::MCDSP_FUTZBOX, &[], &[0; 139]),
        fx(79, fx_plugin::CONVOLUTION_REVERB, &[0.0; 11], &[0; 4]),
        HircObject::Sound(s100),
        play(50, 100, 0, 0),
        event_object(1, &[50]),
    ] {
        graph.insert(9, o);
    }
    graph.add_streamed(5);
    let mut s = AudioSession::new(SessionConfig::default(), MediaService::deterministic());
    s.install_wwise_graph(packages.clone(), None, Arc::new(graph));
    let owner = OwnerId { world: W1, slot: 1, generation: 0 };
    let role = RoleId { owner, producer: ProducerKind::Attachment, ordinal: 0, part: 0 };
    let post = SoundOp::PostEvent { request: RequestId { world: W1, serial: 1 }, role, at: TickTime::at(Tick(0)), event_id: 1, event_name: String::new(), voice: VoiceParams { persistent: true, ..VoiceParams::default() }, external: None };
    let ops = vec![SoundOp::LoadBanks { packages, language: None, scenario: None, sounds: Vec::new(), zone_set: None }, post];
    let batch = SoundBatch { world: W1, epoch: 0, sequence: 1, from: Tick(0), to: Tick(1), tick_rate: 60.0, discontinuity: None, scope: BatchScope::Delta, ops };
    assert!(s.submit(batch).is_ok());
    let mut out = vec![0.0f32; BLOCK_FRAMES * MIX_CHANNELS];
    for _ in 0..4 {
        let ms = s.frame() * 1000 / u64::from(MIX_RATE);
        s.service(ms);
        s.render_into(&mut out);
    }
    let w = s.worlds.get(&W1).expect("world");
    let (master_bus, master_chain) = w.mix.inserts.master().expect("master chain");
    assert_eq!(*master_bus, 1);
    assert_eq!(master_chain.slots().len(), 2);
    assert!(master_chain.is_bypassed(1) && !master_chain.is_bypassed(0), "FutzBox bypassed by the authored 0x02");
    let node = w.mix.inserts.find(900).expect("bus 900 mixer");
    assert_eq!(w.mix.inserts.nodes()[node].parent, None, "the next mixer up is the master stage");
    let rows = w.mix.inserts.coverage();
    assert!(rows.iter().any(|r| r.stage == "McDSP ML1" && r.status == CoverageStatus::MeasuredApproximation));
    assert!(rows.iter().any(|r| r.stage == "Convolution Reverb" && r.status == CoverageStatus::Bypassed));
    assert_eq!(w.wwise.noted_fx.len(), 3, "each preset noted once");
}

/// Without mixers a voice keeps its whole bus chain: nothing is left to a
/// mixer stage.
#[test]
fn without_mixers_a_voice_keeps_its_whole_chain() {
    let runtime = WwiseRuntime::new(WwiseConfig::default());
    let inserts = crate::mix::inserts::InsertGraph::default();
    assert_eq!(World::wwise_mixer_db(&runtime, &inserts, None), (0.0, 0.0));
    assert_eq!(World::wwise_mixer_db(&runtime, &inserts, Some(3)), (0.0, 0.0));
}

/// meter-ducking.md §2: a present Meter keeps its parameter; once its mixer
/// is gone the parameter takes −48 dB once and is forgotten, so a duck it
/// drove releases.
#[test]
fn a_removed_meter_publishes_its_floor_once() {
    use blam_tags::audio::wwise::hirc_records::MeterParams;

    use crate::mix::inserts::{Effect, InsertChain, InsertGraph, InsertSlot, Meter};
    const P: u32 = 3_900_692_991;
    let meter = || Effect::Meter(Box::new(Meter::new(MeterParams { attack_s: 0.02, release_s: 0.3, min_db: -48.0, max_db: 0.0, hold_s: 0.3, mode: 1, game_parameter: P })));
    let mut w = World::new();
    w.mix.inserts.add(5, InsertChain::new(vec![InsertSlot::new(0, 9, fx_plugin::METER, meter(), Vec::new())], 0), None);
    w.wwise_mixers();
    assert!(w.wwise.meters.contains_key(&P), "a present Meter writes its reading");
    assert!(w.mix.inserts.meter_parameters().contains(&P));
    // The route torn down: the floor once, then nothing.
    w.mix.inserts = InsertGraph::default();
    w.wwise_mixers();
    assert!(w.wwise.meters.is_empty());
    assert_eq!(w.wwise.runtime.global_parameter(P), Some(METER_REMOVED_DB));
    assert_eq!(METER_REMOVED_DB, -48.0);
}

// ---- Emitter send refresh (h2amp-relic-emitter-refresh.md) ----

/// The relic probe's two buses: hallway (sector 1, palette 2) and cave
/// (sector 0, palette 1), each with wet 1.0 and two-second fades.
const HALLWAY: u32 = 4_078_223_070;
const CAVE: u32 = 419_791_304;

/// One event (1) playing one streamed Sound on master bus 1.
fn one_sound_graph() -> Arc<WwiseGraph> {
    let packages = PathBuf::from("/nonexistent/blam-audio-test/sound/pc");
    let mut graph = WwiseGraph::new(packages, None);
    let mut s100 = sound(100, 5, 0, &[]);
    s100.base.override_bus_id = 1;
    for o in [HircObject::Bus(bus(1, 0, 0.0)), HircObject::Sound(s100), play(50, 100, 0, 0), event_object(1, &[50])] {
        graph.insert(9, o);
    }
    graph.add_streamed(5);
    Arc::new(graph)
}

fn emitter_id(slot: u32) -> OwnerId {
    OwnerId { world: W1, slot, generation: 0 }
}

fn post_on(rt: &mut WwiseRuntime, serial: u64, emitter: OwnerId, out: &mut Vec<WwiseOutput>) -> wwise::VoiceKey {
    let before = out.len();
    rt.post(RequestId { world: W1, serial }, emitter, 1, "play", None, 0, out);
    out[before..].iter().find_map(|o| if let WwiseOutput::Start(s) = o { Some(s.voice) } else { None }).expect("the post starts a voice")
}

/// h2amp-relic-emitter-refresh.md (H2AMP `0x1403473ba`): each publication
/// of the shared list refreshes only the emitters whose play count is
/// above 0. The probe's handoff: hallway fully faded in on both emitters;
/// the player emitter goes dormant for the first two half-second cave
/// updates and keeps hallway `1.0` while the ordinary one reaches cave
/// `0.5` / hallway `0.5`; a post that wakes it plays on the stale rows; the
/// next update gives both cave `0.75` / hallway `0.25`; the dry point
/// empties both lists.
#[test]
fn a_dormant_emitter_keeps_its_rows_until_it_plays_again() {
    let mut rt = WwiseRuntime::new(WwiseConfig::default());
    rt.set_game(GameId::Halo2Amp);
    let mut out = Vec::new();
    rt.set_graph(one_sound_graph(), 0, &mut out);
    let (ordinary, player) = (emitter_id(1), emitter_id(2));
    rt.set_emitter_player(player, true);
    let _ = post_on(&mut rt, 1, ordinary, &mut out);
    let player_voice = post_on(&mut rt, 2, player, &mut out);
    assert!(rt.emitter_playing(ordinary) && rt.emitter_playing(player));
    // Hallway fully faded in.
    rt.set_aux_sends(None, vec![(HALLWAY, 1.0)]);
    assert_eq!(rt.emitter_aux_levels(ordinary), vec![(HALLWAY, 1.0)]);
    assert_eq!(rt.emitter_aux_levels(player), vec![(HALLWAY, 1.0)]);
    // The player emitter's count drops to 0.
    rt.voice_ended(player_voice, SilenceReason::NaturalEnd, 0, &mut out);
    assert!(!rt.emitter_playing(player), "its only post ended");
    // Two half-second cave updates (two-second fades): slot order, the
    // hallway slot first.
    rt.set_aux_sends(None, vec![(HALLWAY, 0.75), (CAVE, 0.25)]);
    rt.set_aux_sends(None, vec![(HALLWAY, 0.5), (CAVE, 0.5)]);
    assert_eq!(rt.emitter_aux_levels(ordinary), vec![(HALLWAY, 0.5), (CAVE, 0.5)]);
    assert_eq!(rt.emitter_aux_levels(player), vec![(HALLWAY, 1.0)], "dormant: the stale hallway row");
    // A dormant emitter's stale rows hold no room; the live ones do.
    assert_eq!(rt.aux_rooms(), vec![(CAVE, 0.5), (HALLWAY, 0.5)]);
    // The player emitter wakes: its post plays on the stale rows until the
    // next refresh.
    let _ = post_on(&mut rt, 3, player, &mut out);
    assert_eq!(rt.emitter_aux_levels(player), vec![(HALLWAY, 1.0)]);
    rt.set_aux_sends(None, vec![(HALLWAY, 0.25), (CAVE, 0.75)]);
    assert_eq!(rt.emitter_aux_levels(ordinary), vec![(HALLWAY, 0.25), (CAVE, 0.75)]);
    assert_eq!(rt.emitter_aux_levels(player), vec![(HALLWAY, 0.25), (CAVE, 0.75)], "refreshed at the next update");
    // Dry, after the outgoing gains reach zero: both lists are empty; the
    // callback's player scalar lives apart (`SetPlayerWetScalar`).
    rt.set_aux_sends(None, Vec::new());
    assert!(rt.emitter_aux_levels(ordinary).is_empty());
    assert!(rt.emitter_aux_levels(player).is_empty());
    assert!(rt.aux_rooms().is_empty());
}

/// An emitter that never registered rows sends on the shared list
/// (`[inferred]`: what a fresh emitter's record holds before its first
/// refresh was not traced); one registered dry stays dry.
#[test]
fn an_emitter_without_rows_reads_the_shared_list() {
    let mut rt = WwiseRuntime::new(WwiseConfig::default());
    let mut out = Vec::new();
    rt.set_graph(one_sound_graph(), 0, &mut out);
    rt.set_aux_sends(None, vec![(HALLWAY, 1.0)]);
    assert_eq!(rt.emitter_aux_levels(emitter_id(9)), vec![(HALLWAY, 1.0)], "nothing played on it: the shared list");
    rt.set_aux_sends(Some(emitter_id(9)), Vec::new());
    assert!(rt.emitter_aux_levels(emitter_id(9)).is_empty(), "registered dry");
}

/// Each voice's game-aux send follows its own emitter's rows into the
/// shared rooms: the rooms are the reverb's, the levels the voice's
/// (`WwiseVoice::aux`). The relic handoff in the session: a voice that
/// wakes the dormant player emitter sends hallway `1.0` while the ordinary
/// emitter's voice sends hallway `0.5` / cave `0.5`; the next publication
/// moves both to hallway `0.25` / cave `0.75` over one block.
#[test]
fn each_voice_sends_at_its_own_emitters_levels() {
    let mut media = MediaService::deterministic();
    let mut feedback = Vec::new();
    let mut log = crate::diagnostics::EventLog::new(64);
    let mut cx = Cx { media: &mut media, feedback: &mut feedback, log: &mut log, world: W1, now_ms: 0 };
    let mut w = World::new();
    w.wwise.runtime.set_game(GameId::Halo2Amp);
    let mut out = Vec::new();
    w.wwise.runtime.set_graph(one_sound_graph(), 0, &mut out);
    let (ordinary, player) = (emitter_id(1), emitter_id(2));
    let mut outs = Vec::new();
    let ordinary_voice = post_on(&mut w.wwise.runtime, 1, ordinary, &mut outs);
    let player_voice = post_on(&mut w.wwise.runtime, 2, player, &mut outs);
    w.apply_wwise(&mut cx, outs, 0);
    let targets = |w: &World, voice: wwise::VoiceKey| w.wwise.voices.get(&voice).map(|v| v.aux.iter().map(|(bus, r)| (*bus, r.target())).collect::<Vec<_>>()).unwrap_or_default();
    w.wwise_set_aux_sends(&mut cx, None, vec![(HALLWAY, 1.0)], 0);
    assert_eq!(targets(&w, ordinary_voice), vec![(HALLWAY, 1.0)]);
    assert_eq!(targets(&w, player_voice), vec![(HALLWAY, 1.0)]);
    // The player emitter goes dormant.
    w.wwise.voices.remove(&player_voice);
    let mut ended = Vec::new();
    w.wwise.runtime.voice_ended(player_voice, SilenceReason::NaturalEnd, 0, &mut ended);
    w.wwise_set_aux_sends(&mut cx, None, vec![(HALLWAY, 0.75), (CAVE, 0.25)], 0);
    w.wwise_set_aux_sends(&mut cx, None, vec![(HALLWAY, 0.5), (CAVE, 0.5)], 0);
    // It wakes: its new voice starts on the stale row at once.
    let mut outs = Vec::new();
    let woken = post_on(&mut w.wwise.runtime, 3, player, &mut outs);
    w.apply_wwise(&mut cx, outs, 0);
    let now = |w: &World, voice: wwise::VoiceKey| w.wwise.voices.get(&voice).map(|v| v.aux.iter().map(|(bus, r)| (*bus, r.value())).collect::<Vec<_>>()).unwrap_or_default();
    assert_eq!(now(&w, woken), vec![(HALLWAY, 1.0)], "the stale rows, from its first frame");
    assert_eq!(targets(&w, ordinary_voice), vec![(HALLWAY, 0.5), (CAVE, 0.5)]);
    // The next update refreshes it; each level moves over one block.
    w.wwise_set_aux_sends(&mut cx, None, vec![(HALLWAY, 0.25), (CAVE, 0.75)], 0);
    let ramp_frames = |w: &World, voice: wwise::VoiceKey| w.wwise.voices.get(&voice).map(|v| v.aux.iter().map(|(_, r)| r.remaining()).collect::<Vec<_>>()).unwrap_or_default();
    assert_eq!(targets(&w, woken), vec![(HALLWAY, 0.25), (CAVE, 0.75)]);
    assert_eq!(ramp_frames(&w, woken), vec![BLOCK_FRAMES as u64; 2]);
    assert_eq!(targets(&w, ordinary_voice), vec![(HALLWAY, 0.25), (CAVE, 0.75)]);
}

/// h2amp-motion-impulses.md #2 (H2AMP `0x141419d30`): a spatial change to a
/// live Wwise post (`SoundOp::SetSpatial`, here the listener's 180° turn:
/// the direction reversed) is not applied at once: the voice takes it at
/// the next control tick and ramps from the old controls to the new across
/// exactly that 1,024-frame block, reaching the new value at its end.
#[test]
fn a_spatial_change_to_a_wwise_post_ramps_across_one_block() {
    use blam_sim::sound::sound_media::{MediaRef, WemLocation};

    let packages = PathBuf::from("/nonexistent/blam-audio-test/spatial/sound/pc");
    let mut graph = WwiseGraph::new(packages.clone(), None);
    use blam_tags::audio::wwise::hirc_records::{Positioning, Positioning3d, Positioning3dMode};
    // A 3D, game-positioned sound with no attenuation: the panner sees the
    // direction.
    let mut positioned = sound(100, 5, 0, &[]);
    positioned.base.positioning_bits = 1;
    positioned.base.positioning = Some(Positioning { panner_2d: Some(false), three_d: Some(Positioning3d { positioning_type: 1, attenuation_id: 0, spatialized: true, mode: Positioning3dMode::GameDefined { dynamic: true } }) });
    for o in [HircObject::Sound(positioned), play(50, 100, 0, 0), event_object(1, &[50])] {
        graph.insert(9, o);
    }
    graph.add_streamed(5);
    let mut s = AudioSession::new(SessionConfig::default(), MediaService::deterministic());
    s.install_wwise_graph(packages.clone(), None, Arc::new(graph));
    let id = crate::wwise::wem_media(&packages, None, 5, None, WemLocation::Streamed, false).id;
    let media = SoundOp::RegisterMedia(Arc::new(MediaRef { id, ..MediaRef::synthetic("tone", 480_000, 1, MIX_RATE, 220.0) }));
    let owner = OwnerId { world: W1, slot: 1, generation: 0 };
    let role = RoleId { owner, producer: ProducerKind::Attachment, ordinal: 0, part: 0 };
    let request = RequestId { world: W1, serial: 1 };
    let left = VoiceSpatial { direction: [std::f32::consts::FRAC_1_SQRT_2, std::f32::consts::FRAC_1_SQRT_2, 0.0], distance: 4.0, spatialized: true, ..VoiceSpatial::default() };
    let post = SoundOp::PostEvent { request, role, at: TickTime::at(Tick(0)), event_id: 1, event_name: String::new(), voice: VoiceParams { persistent: true, spatial: left, ..VoiceParams::default() }, external: None };
    let ops = vec![media, SoundOp::LoadBanks { packages, language: None, scenario: None, sounds: Vec::new(), zone_set: None }, post];
    let batch = |sequence: u64, ops: Vec<SoundOp>| SoundBatch { world: W1, epoch: 0, sequence, from: Tick(sequence - 1), to: Tick(sequence), tick_rate: 60.0, discontinuity: None, scope: BatchScope::Delta, ops };
    assert!(s.submit(batch(1, ops)).is_ok());
    let block = |s: &mut AudioSession| {
        let mut out = vec![0.0f32; BLOCK_FRAMES * MIX_CHANNELS];
        let ms = s.frame() * 1000 / u64::from(MIX_RATE);
        s.service(ms);
        s.render_into(&mut out);
        out
    };
    for _ in 0..6 {
        block(&mut s);
    }
    let voice = |s: &AudioSession| {
        let w = s.worlds.get(&W1).expect("world");
        let v = w.wwise.voices.values().next().expect("the post's voice");
        (v.request.any_started, v.request.spatial_from, v.request.spatial_to, v.request.spatial_len, v.request.spatial_done)
    };
    let (started, _, before, _, _) = voice(&s);
    assert!(started, "the voice plays");
    // The turn: the source's direction reversed.
    let right = VoiceSpatial { direction: [-left.direction[0], -left.direction[1], 0.0], ..left };
    assert!(s.submit(batch(2, vec![SoundOp::SetSpatial { request, spatial: right }])).is_ok());
    // It reaches the voice at a control tick (the batch's time, then the
    // next block's start): until then nothing moves; the block it lands in
    // ramps it fully.
    let mut blocks = 0;
    let (from, to, len, done, ramped) = loop {
        let out = block(&mut s);
        blocks += 1;
        let (_, from, to, len, done) = voice(&s);
        if to.direction != before.direction {
            break (from, to, len, done, out);
        }
        assert!(blocks < 16, "the change never reached the voice");
    };
    assert_eq!(from.direction, before.direction, "the ramp starts at the old controls");
    // The panner's gains at the ramp's two ends: the research's swap.
    let gains = |spatial: &VoiceSpatial| crate::mix::pan::matrix(1, spatial);
    let (a, b) = (gains(&from), gains(&to));
    assert!((a[0] - 0.923_880).abs() < 1e-5 && (a[1] - 0.382_683).abs() < 1e-5, "{a:?}");
    assert!((b[0] - 0.382_683).abs() < 1e-5 && (b[1] - 0.923_880).abs() < 1e-5, "{b:?}");
    // In the block's samples: each frame's left/right pair keeps the ratio
    // of gains moving linearly from the old pair to the new (the native's
    // scalar per-frame ramp), from the first frame to the last.
    let mut checked = 0;
    for i in 0..BLOCK_FRAMES {
        let (l, r) = (ramped[i * MIX_CHANNELS], ramped[i * MIX_CHANNELS + 1]);
        if l.abs().max(r.abs()) < 1e-3 {
            continue;
        }
        let t = i as f32 / BLOCK_FRAMES as f32;
        let (gl, gr) = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t);
        assert!((l * gr - r * gl).abs() <= 1e-4 * l.abs().max(r.abs()), "frame {i}: {l} / {r} against {gl} / {gr}");
        checked += 1;
    }
    assert!(checked > BLOCK_FRAMES / 2, "{checked} frames carried signal");
    assert_ne!(to.direction, before.direction, "and goes to the new");
    assert_eq!((len, done), (BLOCK_FRAMES as u64, BLOCK_FRAMES as u64), "one 1,024-frame block, consumed by it");
    // Mid-block the controls are between the two; at its end the new.
    let w = s.worlds.get(&W1).expect("world");
    let r = &w.wwise.voices.values().next().expect("voice").request;
    assert_eq!(r.spatial_alpha(0), 1.0);
    let half = Controls::lerp(&Controls { gain: 0.0, spatial: from, rear_gain: 1.0 }, &Controls { gain: 0.0, spatial: to, rear_gain: 1.0 }, 0.25);
    assert!(half.spatial.direction != from.direction && half.spatial.direction != to.direction, "{half:?}");
    assert_eq!(r.controls_at(0).spatial.direction, to.direction);
    // The next block holds it: no new ramp.
    block(&mut s);
    let (_, from, _, len, _) = voice(&s);
    assert_eq!((from.direction, len), (to.direction, BLOCK_FRAMES as u64));
}

/// marked-seeks.md "Authored cues" (audit group 5 streaming #3): a Seek
/// action to a nonzero position of a recording with no Vorbis seek table
/// fails with code 12 (`SeekFailed`) before any reposition, with no
/// fallback to the start: the voice plays on from where it was.
#[test]
fn a_seek_without_a_seek_table_fails_and_the_voice_plays_on() {
    use blam_sim::sound::sound_media::{MediaRef, WemLocation};
    use blam_tags::audio::wwise::hirc_records::ActionParams;

    let packages = PathBuf::from("/nonexistent/blam-audio-test/seek/sound/pc");
    let mut graph = WwiseGraph::new(packages.clone(), None);
    // Event 2 seeks sound 100 to 500 ms (`ActionKind::Seek` 0x1E, every
    // emitter's voices).
    let seek = ActionParams::Seek { relative_to_duration: false, base: 500.0, min: 0.0, max: 0.0, snap_to_nearest_marker: false, exceptions: Vec::new() };
    for o in [HircObject::Sound(sound(100, 5, 0, &[])), play(50, 100, 0, 0), event_object(1, &[50]), crate::wwise::test_graph::action(60, 0x1E, 0x02, 100, &[], seek), event_object(2, &[60])] {
        graph.insert(9, o);
    }
    graph.add_streamed(5);
    let mut s = AudioSession::new(SessionConfig::default(), MediaService::deterministic());
    s.install_wwise_graph(packages.clone(), None, Arc::new(graph));
    // A synthetic recording decodes with no seek table, as a Vorbis file
    // without one does.
    let id = crate::wwise::wem_media(&packages, None, 5, None, WemLocation::Streamed, false).id;
    let media = SoundOp::RegisterMedia(Arc::new(MediaRef { id, ..MediaRef::synthetic("tone", 480_000, 1, MIX_RATE, 220.0) }));
    let owner = OwnerId { world: W1, slot: 1, generation: 0 };
    let role = RoleId { owner, producer: ProducerKind::Attachment, ordinal: 0, part: 0 };
    let post = |serial: u64, event_id: u32| SoundOp::PostEvent { request: RequestId { world: W1, serial }, role, at: TickTime::at(Tick(0)), event_id, event_name: String::new(), voice: VoiceParams { persistent: true, ..VoiceParams::default() }, external: None };
    let batch = |sequence: u64, ops: Vec<SoundOp>| SoundBatch { world: W1, epoch: 0, sequence, from: Tick(sequence - 1), to: Tick(sequence), tick_rate: 60.0, discontinuity: None, scope: BatchScope::Delta, ops };
    assert!(s.submit(batch(1, vec![media, SoundOp::LoadBanks { packages, language: None, scenario: None, sounds: Vec::new(), zone_set: None }, post(1, 1)])).is_ok());
    let mut out = vec![0.0f32; BLOCK_FRAMES * MIX_CHANNELS];
    let mut block = |s: &mut AudioSession| {
        let ms = s.frame() * 1000 / u64::from(MIX_RATE);
        s.service(ms);
        s.render_into(&mut out);
    };
    for _ in 0..8 {
        block(&mut s);
    }
    let position = |s: &AudioSession| {
        let w = s.worlds.get(&W1).expect("world");
        let v = w.wwise.voices.values().next().expect("the voice");
        v.request.current.as_ref().map(|voice| voice.source_position()).expect("playing")
    };
    let failed = |s: &AudioSession| s.log().iter().filter(|e| e.reason == Some(SilenceReason::SeekFailed)).count();
    assert_eq!(failed(&s), 0);
    let before = position(&s);
    assert!(before > 0, "the voice has played");
    assert!(s.submit(batch(2, vec![post(2, 2)])).is_ok());
    for _ in 0..8 {
        block(&mut s);
    }
    assert_eq!(failed(&s), 1, "one failed seek, noted as code 12");
    assert!(s.log().iter().any(|e| e.reason == Some(SilenceReason::SeekFailed) && e.decision.contains("code 12")));
    // No reposition and no fallback to the start: it played on.
    let after = position(&s);
    assert_eq!(after - before, 8 * BLOCK_FRAMES as u64, "eight blocks on from {before}, not at the 500 ms target (24,000)");
}

// ---- Effect RTPCs on the aux rooms (wwise-dsp.md §2 "Parameter changes") ----

/// Halo 4's RoomVerb share set `3358449491` (its block as the bank holds
/// it, `wwise/reverb_tests.rs`), its ids 61 and 62 (early and late level)
/// bound to game parameter `1528623533` with scaling 2 (dB), on aux bus 7;
/// the same block with no binding on aux bus 8.
fn rtpc_room_graph(p: u32) -> Arc<WwiseGraph> {
    use blam_tags::audio::wwise::hirc_records::{CurveScaling, CurveShape, GraphPoint, Rtpc, RtpcParameter};
    const BLOCK: &str = "0000003f000010400000c84200000000000020410000fa4300002041000060c10000fa450000a0400000a0c000401c460000803f0000000000000000000000009a99c0c200000000000020c10000c8c1011e0000000000c041000020410000204100004842000000000800000001030000000100000003000000010000000300000001000000000000009a99c0c2000000410000484200000040cdcccc3dcdcc4c3f00008442000070410000a040000020420000c84200004842";
    let block: Vec<u8> = (0..BLOCK.len()).step_by(2).map(|i| u8::from_str_radix(&BLOCK[i..i + 2], 16).expect("hex")).collect();
    let lin = |from: f32, to: f32| GraphPoint { from, to, interpolation: CurveShape::Linear };
    let binding = |id: u32, points: Vec<GraphPoint>| Rtpc { game_parameter_id: p, parameter: RtpcParameter(id), curve_id: id, scaling: CurveScaling::Db, points };
    let rtpcs = vec![binding(61, vec![lin(0.0, -0.5), lin(100.0, 0.0)]), binding(62, vec![lin(0.0, 0.0), lin(100.0, -0.75)])];
    let mut graph = WwiseGraph::new(PathBuf::from("/nonexistent/blam-audio-test/sound/pc"), None);
    let share = |fx_id: u32| NodeFx { override_parent: false, bypass_bits: 0, effects: vec![FxSlot { index: 0, fx_id, is_share_set: true, is_rendered: false }] };
    let mut driven = bus(7, 0, 0.0);
    driven.fx = share(3_358_449_491);
    let mut plain = bus(8, 0, 0.0);
    plain.fx = share(9_001);
    for o in [
        HircObject::Bus(driven),
        HircObject::Bus(plain),
        HircObject::FxShareSet(FxObject { id: 3_358_449_491, plugin_id: fx_plugin::ROOMVERB, params: block.clone(), media: Vec::new(), rtpcs }),
        HircObject::FxShareSet(FxObject { id: 9_001, plugin_id: fx_plugin::ROOMVERB, params: block, media: Vec::new(), rtpcs: Vec::new() }),
    ] {
        graph.insert(9, o);
    }
    Arc::new(graph)
}

/// A game-parameter change moves the RoomVerb's early (61) and late (62)
/// levels along their curves, written into the running instance when the
/// value changes (`World::wwise_aux_fx_rtpcs`): 0 → early 20·log10(0.5),
/// late 0 dB; 100 → early 0 dB, late 20·log10(0.25). The room with no
/// binding takes no write, and an unset parameter (no Init default) writes
/// nothing.
#[test]
fn a_game_parameter_moves_the_roomverb_levels_through_its_rtpcs() {
    const P: u32 = 1_528_623_533;
    let mut media = MediaService::deterministic();
    let mut feedback = Vec::new();
    let mut log = crate::diagnostics::EventLog::new(64);
    let mut cx = Cx { media: &mut media, feedback: &mut feedback, log: &mut log, world: W1, now_ms: 0 };
    let graph = rtpc_room_graph(P);
    let (driven, plain) = (graph.aux_bus_room(7).expect("RoomVerb room"), graph.aux_bus_room(8).expect("RoomVerb room"));
    assert_eq!(driven.rtpcs.len(), 2);
    assert!(plain.rtpcs.is_empty());
    let mut w = World::new();
    let mut out = Vec::new();
    w.wwise.runtime.set_graph(graph, 0, &mut out);
    w.wwise_set_aux_sends(&mut cx, None, vec![(7, 1.0), (8, 0.5)], 0);
    assert!(w.mix.reverb.slot_holding(&driven.room.environment).is_some() && w.mix.reverb.slot_holding(&plain.room.environment).is_some());
    let written = |w: &World, env: &str, id: u16| w.wwise.aux_fx_written.get(&(env.to_owned(), id)).copied();
    // Unset, no default: the block's levels stand.
    w.wwise_aux_fx_rtpcs();
    assert!(w.wwise.aux_fx_written.is_empty());
    w.wwise.runtime.set_game_parameter(None, P, 0.0, 0.0);
    w.wwise_aux_fx_rtpcs();
    let near = |a: Option<f32>, b: f32| a.is_some_and(|a| (a - b).abs() < 1e-4);
    assert!(near(written(&w, &driven.room.environment, 61), 20.0 * 0.5f32.log10()), "{:?}", written(&w, &driven.room.environment, 61));
    assert!(near(written(&w, &driven.room.environment, 62), 0.0));
    w.wwise.runtime.set_game_parameter(None, P, 100.0, 0.0);
    w.wwise_aux_fx_rtpcs();
    assert!(near(written(&w, &driven.room.environment, 61), 0.0));
    assert!(near(written(&w, &driven.room.environment, 62), 20.0 * 0.25f32.log10()));
    // An emitter's own value does not reach the bus's effect.
    w.wwise.runtime.set_game_parameter(Some(emitter_id(1)), P, 0.0, 0.0);
    w.wwise_aux_fx_rtpcs();
    assert!(near(written(&w, &driven.room.environment, 61), 0.0));
    // No binding: no write.
    assert!(w.wwise.aux_fx_written.keys().all(|(env, _)| env == &driven.room.environment));
    // Handing the rooms over again (a fresh instance may load the block)
    // writes the values again at the next tick.
    w.wwise_set_aux_sends(&mut cx, None, vec![(7, 0.5), (8, 1.0)], 0);
    assert!(w.wwise.aux_fx_written.is_empty());
    w.wwise_aux_fx_rtpcs();
    assert!(near(written(&w, &driven.room.environment, 62), 20.0 * 0.25f32.log10()));
}
