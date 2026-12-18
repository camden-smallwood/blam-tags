//! The Wwise runtime's positioning, loops, Init defaults, state
//! transitions, limits, buses and music against synthetic graphs (no kit).

use std::path::PathBuf;
use std::sync::Arc;

use blam_sim::sound::sound_commands::SilenceReason;
use blam_sim::sound::sound_ids::{OwnerId, RequestId, WorldId};
use blam_sim::sound::sound_media::MediaSource;
use blam_tags::audio::wwise::bnk::{GlobalSettings, StateGroupSettings};
use blam_tags::audio::wwise::hirc_records::{
    ActionParams, Attenuation, BelowThresholdBehavior, CurveScaling, CurveShape, Duck, EntryType, GraphPoint, HircObject, LoopCount, Meter, MusicFade, MusicMarker,
    MusicNodeParams, MusicPlaylistItem, MusicPlaylistType, MusicRandomSequence, MusicSegment, MusicTrack, MusicTrackType, Positioning, Positioning3d, Positioning3dMode, PropId,
    PropValue, Props, Rtpc, RtpcParameter, ScaledCurve, StateAssignment, StateGroupChunk, StateObject, Stinger, SyncType, TrackClip, TransitionRule, VirtualQueueBehavior,
};
use blam_tags::audio::wwise::hirc_records::{DecisionNode, DecisionTarget, MusicSwitch, SwitchArgument, SwitchGroupType, TransitionObject};
use blam_tags::audio::wwise::hirc_records::{FxObject, FxSlot, NodeFx, OnSwitchMode, PlayMode, SwitchChildParams, TransitionMode};

use super::graph::WwiseGraph;
use super::runtime::{SPEAKER_REAR_SCALE, VirtualReturn, VoiceKey, WwiseConfig, WwiseOutput, WwiseRuntime, radio_combo_fade};
use super::test_graph::*;

const W: WorldId = WorldId { slot: 2, generation: 0 };

fn emitter(slot: u32) -> OwnerId {
    OwnerId { world: W, slot, generation: 0 }
}

fn rid(serial: u64) -> RequestId {
    RequestId { world: W, serial }
}

fn lin(from: f32, to: f32) -> GraphPoint {
    GraphPoint { from, to, interpolation: CurveShape::Linear }
}

fn build(objects: Vec<HircObject>, streamed: &[u32], settings: Option<GlobalSettings>) -> Arc<WwiseGraph> {
    let mut g = WwiseGraph::new(PathBuf::from("/kit/sound/pc"), None);
    for o in objects {
        g.insert(7, o);
    }
    for &s in streamed {
        g.add_streamed(s);
    }
    g.settings = settings;
    Arc::new(g)
}

fn runtime(g: Arc<WwiseGraph>) -> WwiseRuntime {
    let mut rt = WwiseRuntime::new(WwiseConfig::default());
    let mut out = Vec::new();
    rt.set_graph(g, 0, &mut out);
    rt
}

fn started(out: &[WwiseOutput]) -> Vec<(VoiceKey, u32)> {
    out.iter().filter_map(|o| if let WwiseOutput::Start(s) = o { Some((s.voice, s.node)) } else { None }).collect()
}

fn positioned(attenuation: u32) -> Positioning {
    Positioning { panner_2d: Some(false), three_d: Some(Positioning3d { positioning_type: 1, attenuation_id: attenuation, spatialized: true, mode: Positioning3dMode::GameDefined { dynamic: true } }) }
}

/// FIXES.md #8 (wwise-runtime.md §5, m10-graph.md): a 3D voice takes its
/// attenuation's dry and game-aux outputs at the emitter's distance, through
/// positioning inherited from its parent; a 2D voice is neither attenuated
/// nor panned; the game send needs a registered aux send.
#[test]
fn positioning_and_attenuation_follow_the_bank() {
    let att = Attenuation {
        id: 600,
        cone: None,
        curve_to_use: [0, 1, -1, -1, -1],
        curves: vec![ScaledCurve { scaling: CurveScaling::Db, points: vec![lin(0.0, 0.0), lin(10.0, -1.0)] }, ScaledCurve { scaling: CurveScaling::None, points: vec![lin(0.0, -18.0), lin(10.0, -18.0)] }],
        rtpcs: Vec::new(),
    };
    let mut parent = mixer_object(50, 0, &[101]);
    if let HircObject::ActorMixer(m) = &mut parent {
        m.base.positioning_bits = 1;
        m.base.positioning = Some(positioned(600));
        m.base.aux.override_game_aux_sends = true;
        m.base.aux.use_game_aux_sends = true;
    }
    let g = build(vec![HircObject::Attenuation(att), parent, sound_object(101, 1, 50, &[]), sound_object(102, 2, 0, &[]), play(10, 101, 0, 0), play(11, 102, 0, 0), event_object(1, &[10]), event_object(2, &[11])], &[1, 2], None);
    let mut rt = runtime(g);
    let mut out = Vec::new();
    rt.post(rid(1), emitter(1), 1, "3d", None, 0, &mut out);
    rt.post(rid(2), emitter(1), 2, "2d", None, 0, &mut out);
    let s = started(&out);
    let (three, two) = (s[0].0, s[1].0);
    let near = rt.voice_spatial(three, 0.0, None);
    assert!(near.three_d && near.spatialized);
    assert_eq!(near.attenuation_id, Some(600), "inherited from the parent");
    assert!((near.attenuation.dry - 1.0).abs() < 1e-6);
    assert_eq!(near.wet, 0.0, "no aux send registered");
    let mid = rt.voice_spatial(three, 5.0, None);
    assert!((mid.attenuation.dry - 0.5).abs() < 1e-6);
    let far = rt.voice_spatial(three, 100.0, None);
    assert_eq!(far.attenuation.dry, 0.0, "3D sounds no longer play at full level everywhere");
    rt.set_aux_sends(Some(emitter(1)), vec![(632_662_379, 0.5)]);
    let wet = rt.voice_spatial(three, 0.0, None).wet;
    // The bus's level is its room's weight (`aux_rooms`); the voice sends
    // relative to the strongest room, here its own. The −18 dB table
    // converts exactly (m10-graph.md: `.12589252`); the 0 dB send volume
    // through the engine's fast conversion (m10-routes.md: the game send's
    // `0.999039`).
    assert!((wet - 0.125_893 * crate::wwise::dsp::db_to_amplitude(0.0)).abs() < 1e-6, "{wet}");
    assert_eq!(rt.dominant_aux_bus(), Some((632_662_379, 0.5)));
    assert_eq!(rt.aux_rooms(), vec![(632_662_379, 0.5)]);
    // The listener's two rows feed two rooms (h2amp-transitions.md);
    // rows naming one bus add.
    rt.set_aux_sends(None, vec![(2, 0.25), (1, 0.5), (1, 0.25)]);
    assert_eq!(rt.aux_rooms(), vec![(1, 0.75), (2, 0.25)]);
    let flat = rt.voice_spatial(two, 100.0, None);
    assert!(!flat.three_d && !flat.spatialized);
    assert_eq!(flat.attenuation.dry, 1.0, "2D sounds do not attenuate");
}

/// FIXES.md #12 (marked-seeks.md #5): a finite loop gets the loop body and
/// the whole recording for its last lap; a one-shot is never trimmed; an
/// unbounded loop wraps the body.
#[test]
fn finite_loops_keep_their_outro() {
    let g = build(
        vec![
            sound_object(101, 1, 0, &[(PropId::LOOP, PropValue::Int(3))]),
            sound_object(102, 2, 0, &[]),
            sound_object(103, 3, 0, &[(PropId::LOOP, PropValue::Int(0))]),
            play(10, 101, 0, 0),
            play(11, 102, 0, 0),
            play(12, 103, 0, 0),
            event_object(1, &[10, 11, 12]),
        ],
        &[1, 2, 3],
        None,
    );
    let mut rt = runtime(g);
    let mut out = Vec::new();
    rt.post(rid(1), emitter(1), 1, "loops", None, 0, &mut out);
    let looping = |m: &blam_sim::sound::sound_media::MediaRef| matches!(m.source, MediaSource::Wem { looping: true, .. });
    let starts: Vec<_> = out.iter().filter_map(|o| if let WwiseOutput::Start(s) = o { Some(s.clone()) } else { None }).collect();
    let finite = &starts[0];
    assert_eq!(finite.loops, LoopCount::Plays(3));
    assert!(looping(&finite.media));
    assert!(finite.outro.as_ref().is_some_and(|o| !looping(o)), "the last lap plays to the end");
    let once = &starts[1];
    assert!(!looping(&once.media) && once.outro.is_none(), "a one-shot is not trimmed");
    let forever = &starts[2];
    assert!(looping(&forever.media) && forever.outro.is_none());
}

/// controls.md: an unset parameter takes its Init default; a bus's RTPC
/// reads the global value, never the emitter's override; a reset returns
/// to the default.
#[test]
fn init_defaults_and_bus_scope() {
    let parameter = 2_115_185_289;
    let curve = vec![lin(0.0, -96.0), lin(1.0, 0.0)];
    let mut b = bus(900, 0, 0.0);
    b.rtpcs.push(Rtpc { game_parameter_id: parameter, parameter: RtpcParameter::BUS_VOLUME, curve_id: 1, scaling: CurveScaling::None, points: curve });
    let mut s = sound(101, 1, 0, &[]);
    s.base.override_bus_id = 900;
    let settings = GlobalSettings { volume_threshold_db: -55.0, max_voices: 512, state_groups: Vec::new(), parameter_defaults: vec![(parameter, 0.5)] };
    let reset = action(20, 0x14, 0x02, parameter, &[], ActionParams::SetValue { fade_curve: CurveShape::Linear, value_meaning: blam_tags::audio::wwise::hirc_records::ValueMeaning::Default, base: 0.0, min: 0.0, max: 0.0, exceptions: Vec::new() });
    let g = build(vec![HircObject::Bus(b), HircObject::Sound(s), play(10, 101, 0, 0), event_object(1, &[10]), reset, event_object(2, &[20])], &[1], Some(settings));
    let mut rt = runtime(g);
    let mut out = Vec::new();
    rt.post(rid(1), emitter(1), 1, "play", None, 0, &mut out);
    let v = started(&out)[0].0;
    assert!((rt.voice_mix(v).volume_db + 48.0).abs() < 1e-3, "the default 0.5 applies: {}", rt.voice_mix(v).volume_db);
    rt.set_game_parameter(Some(emitter(1)), parameter, 0.0, 0.0);
    assert!((rt.voice_mix(v).volume_db + 48.0).abs() < 1e-3, "the bus ignores the emitter's override");
    rt.set_game_parameter(None, parameter, 1.0, 0.0);
    assert!(rt.voice_mix(v).volume_db.abs() < 1e-3);
    rt.post(rid(2), emitter(1), 2, "reset", None, 0, &mut out);
    assert!((rt.voice_mix(v).volume_db + 48.0).abs() < 1e-3, "a reset returns to the default");
}

/// controls.md "State transitions": the STMG time (a directed pair before
/// the default), gain interpolated in amplitude (the midpoint toward −96.3
/// dB is about −6 dB, not −48), on a bus. The gain ends at the fast
/// conversions' −96.309258, not the authored −96.3 (`verify_controls.py`:
/// "the endpoint differences from nominal are measured"), and stays there.
#[test]
fn state_changes_take_their_stmg_time() {
    let (group, quiet) = (1_907_436_739u32, 2_317_135_833u32);
    let mut b = bus(900, 0, 0.0);
    b.state_groups.push(StateGroupChunk { group_id: group, sync_type: 0, states: vec![StateAssignment { state_id: quiet, state_instance_id: 70 }] });
    let state = HircObject::State(StateObject { id: 70, props: Props { values: vec![(PropId::VOLUME, PropValue::Float(-96.3))], ranges: Vec::new() } });
    let mut s = sound(101, 1, 0, &[]);
    s.base.override_bus_id = 900;
    let settings = GlobalSettings { volume_threshold_db: -200.0, max_voices: 512, state_groups: vec![StateGroupSettings { group_id: group, default_transition_ms: 500, transitions: vec![(0, quiet, 1008)] }], parameter_defaults: Vec::new() };
    let g = build(vec![HircObject::Bus(b), state, HircObject::Sound(s), play(10, 101, 0, 0), event_object(1, &[10])], &[1], Some(settings));
    let mut rt = runtime(g);
    let mut out = Vec::new();
    rt.post(rid(1), emitter(1), 1, "play", None, 0, &mut out);
    let v = started(&out)[0].0;
    let ms = rt.set_state(group, quiet, 0, &mut out);
    assert_eq!(ms, 1008, "the directed pair wins over the default");
    assert!(rt.voice_mix(v).volume_db.abs() < 1e-3, "nothing moves before the first tick");
    for i in 0..24 {
        rt.advance_block(1024 * (i + 1));
    }
    let mid = rt.voice_mix(v).volume_db;
    assert!((mid + 6.02).abs() < 0.1, "amplitude midpoint: {mid}");
    for i in 24..48 {
        rt.advance_block(1024 * (i + 1));
    }
    assert!((rt.voice_mix(v).volume_db + 96.309_26).abs() < 1e-4, "{}", rt.voice_mix(v).volume_db);
    rt.advance_block(1024 * 49);
    assert!((rt.voice_mix(v).volume_db + 96.309_26).abs() < 1e-4, "the converted end stays");
    // An unknown group is accepted and noted.
    rt.set_state(0xfade_dace, 1, 0, &mut out);
    assert!(rt.notices().any(|n| n.contains(&0xfade_daceu32.to_string())));
}

/// wwise-runtime.md §6: with virtual behavior on, a continue-to-play
/// incumbent is not a candidate (the newcomer is discarded); a virtual one
/// relinquishes its slot with its queue behavior.
#[test]
fn the_limiter_skips_continue_only_incumbents() {
    let limited = |behavior: BelowThresholdBehavior| {
        let mut s = sound(101, 1, 0, &[]);
        s.base.advanced.max_instances = 1;
        s.base.advanced.max_instances_override_parent = true;
        s.base.advanced.use_virtual_behavior = true;
        s.base.advanced.below_threshold_behavior = behavior;
        s.base.advanced.virtual_queue_behavior = VirtualQueueBehavior::FromBeginning;
        build(vec![HircObject::Sound(s), play(10, 101, 0, 0), event_object(1, &[10])], &[1], None)
    };
    let mut rt = runtime(limited(BelowThresholdBehavior::ContinueToPlay));
    let mut out = Vec::new();
    rt.post(rid(1), emitter(1), 1, "a", None, 0, &mut out);
    out.clear();
    rt.post(rid(2), emitter(1), 1, "b", None, 0, &mut out);
    assert!(started(&out).is_empty());
    assert!(!out.iter().any(|o| matches!(o, WwiseOutput::Stop { .. })), "the incumbent is not killed");
    assert!(out.iter().any(|o| matches!(o, WwiseOutput::Ended { reason: SilenceReason::GameLimit, .. })));

    let mut rt = runtime(limited(BelowThresholdBehavior::SetAsVirtualVoice));
    let mut out = Vec::new();
    rt.post(rid(1), emitter(1), 1, "a", None, 0, &mut out);
    let first = started(&out)[0].0;
    out.clear();
    rt.post(rid(2), emitter(1), 1, "b", None, 0, &mut out);
    assert_eq!(started(&out).len(), 1);
    assert!(out.iter().any(|o| matches!(o, WwiseOutput::Virtual { voice, virtual_: true, mode: VirtualReturn::Beginning } if *voice == first)));
}

/// meter-ducking.md §3: an active voice on a source bus ducks its target
/// over the row's fade-out; after the source goes quiet it recovers over
/// the fade-in. Set BusVolume moves a bus.
#[test]
fn ducks_and_bus_volume_reach_their_targets() {
    let mut source = bus(800, 0, 0.0);
    source.ducks.push(Duck { target_bus_id: 900, volume_db: -8.0, fade_out_ms: 105, fade_in_ms: 105, fade_curve: CurveShape::Linear, target_prop: PropId::BUS_VOLUME });
    let target = bus(900, 0, 0.0);
    let mut a = sound(101, 1, 0, &[]);
    a.base.override_bus_id = 800;
    let mut b = sound(102, 2, 0, &[(PropId::LOOP, PropValue::Int(0))]);
    b.base.override_bus_id = 900;
    let set_bus = {
        let mut o = action(30, 0x0C, 0x02, 900, &[], ActionParams::SetValue { fade_curve: CurveShape::Linear, value_meaning: blam_tags::audio::wwise::hirc_records::ValueMeaning::Default, base: -6.0, min: 0.0, max: 0.0, exceptions: Vec::new() });
        if let HircObject::Action(a) = &mut o {
            a.target_is_bus = true;
        }
        o
    };
    let g = build(vec![HircObject::Bus(source), HircObject::Bus(target), HircObject::Sound(a), HircObject::Sound(b), play(10, 101, 0, 0), play(11, 102, 0, 0), event_object(1, &[10]), event_object(2, &[11]), set_bus, event_object(3, &[30])], &[1, 2], None);
    let mut rt = runtime(g);
    let mut out = Vec::new();
    rt.post(rid(2), emitter(1), 2, "bed", None, 0, &mut out);
    let bed = started(&out)[0].0;
    out.clear();
    rt.post(rid(1), emitter(1), 1, "voice", None, 0, &mut out);
    let voice = started(&out)[0].0;
    for i in 1..=5 {
        rt.advance_block(1024 * i);
    }
    let ducked = rt.voice_mix(bed).volume_db;
    assert!((ducked + 8.0).abs() < 0.05, "{ducked}");
    rt.voice_ended(voice, SilenceReason::NaturalEnd, 6 * 1024, &mut out);
    for i in 6..=12 {
        rt.advance_block(1024 * i);
    }
    assert!(rt.voice_mix(bed).volume_db.abs() < 1e-3, "recovered: {}", rt.voice_mix(bed).volume_db);
    rt.post(rid(3), emitter(1), 3, "bus", None, 0, &mut out);
    assert!((rt.voice_mix(bed).volume_db + 6.0).abs() < 1e-3);
}

/// h2amp-mount.md #6: with a demanded bank missing, an event the loaded
/// banks do not index ends `BankUnavailable`, naming the bank.
#[test]
fn a_missing_demanded_bank_is_named() {
    let mut g = WwiseGraph::new(PathBuf::from("/kit/sound/pc"), None);
    g.insert(7, sound_object(101, 1, 0, &[]));
    g.missing = vec!["bank `m10_scenario` (1) is in none of soundbank.pck".to_owned()];
    let mut rt = runtime(Arc::new(g));
    let mut out = Vec::new();
    rt.post(rid(1), emitter(1), 99, "absent", None, 0, &mut out);
    assert!(out.iter().any(|o| matches!(o, WwiseOutput::Ended { reason: SilenceReason::BankUnavailable, .. })));
    let report = rt.reports().last().expect("report");
    assert!(report.actions.iter().any(|a| a.detail.contains("m10_scenario")));
}

fn music_params(parent: u32, children: &[u32], stingers: Vec<Stinger>) -> MusicNodeParams {
    MusicNodeParams { base: base(parent, &[]), children: children.to_vec(), meter: Meter { grid_period_ms: 1000.0, grid_offset_ms: 0.0, tempo_bpm: 120.0, beats_per_bar: 4, beat_unit: 4, override_parent: true }, stingers }
}

/// A segment entered at 1,000 ms, exited at 3,000 ms, 4,000 ms long, with
/// one clip from 0 (1,000 ms of pickup) on track `track`.
fn segment(id: u32, parent: u32, track: u32, source: u32, stingers: Vec<Stinger>) -> Vec<HircObject> {
    let seg = MusicSegment {
        id,
        node: music_params(parent, &[track], stingers),
        duration_ms: 4000.0,
        markers: vec![MusicMarker { id: 43_573_010, position_ms: 1000.0, name: "entry".into() }, MusicMarker { id: 1_539_036_744, position_ms: 3000.0, name: "exit".into() }],
    };
    let mut src = sound(0, source, 0, &[]).source;
    src.source_id = source;
    let track = MusicTrack {
        id: track,
        sources: vec![src],
        clips: vec![TrackClip { subtrack: 0, source_id: source, play_at_ms: 0.0, begin_trim_ms: 0.0, end_trim_ms: 0.0, source_duration_ms: 4000.0 }],
        subtrack_count: Some(1),
        automation: Vec::new(),
        base: base(id, &[]),
        track_type: MusicTrackType::Normal,
        lookahead_ms: 0,
    };
    vec![HircObject::MusicSegment(seg), HircObject::MusicTrack(track)]
}

fn rule(pre_entry: bool) -> TransitionRule {
    let fade = MusicFade { time_ms: 0, curve: CurveShape::Linear, offset_ms: 0 };
    TransitionRule {
        source_ids: vec![u32::MAX],
        destination_ids: vec![u32::MAX],
        source_fade: fade,
        sync: SyncType::ExitMarker,
        source_cue_filter_hash: 0,
        play_post_exit: true,
        destination_fade: fade,
        destination_cue_filter_hash: 0,
        jump_to_id: 0,
        entry: EntryType::EntryMarker,
        play_pre_entry: pre_entry,
        match_source_cue_name: false,
        transition_object: None,
    }
}

/// music-runtime.md "Playlist seams", stingers-automation.md: a rule
/// permitting pre-entry starts the pickup before the entry (start command
/// now, entry a second later); the next segment's pickup starts a second
/// before the first one's exit; a trigger books its stinger with its own
/// pickup and suppresses a repeat.
#[test]
fn music_plays_pickups_and_stingers() {
    let playlist = MusicRandomSequence {
        id: 800,
        node: music_params(0, &[900], Vec::new()),
        rules: vec![rule(true)],
        playlist: vec![
            MusicPlaylistItem { segment_id: 0, item_id: 1, child_count: 1, playlist_type: MusicPlaylistType::ContinuousSequence, loop_count: 2, weight: 50_000, avoid_repeat_count: 0, is_using_weight: false, is_shuffle: false },
            MusicPlaylistItem { segment_id: 900, item_id: 2, child_count: 0, playlist_type: MusicPlaylistType::ContinuousSequence, loop_count: 1, weight: 50_000, avoid_repeat_count: 0, is_using_weight: false, is_shuffle: false },
        ],
    };
    let stinger = Stinger { trigger_id: 77, segment_id: 910, sync_play_at: SyncType::Immediate, cue_filter_hash: 0, dont_repeat_ms: 0, segment_lookahead: 1 };
    let mut objects = vec![HircObject::MusicRandomSequence(playlist), play(10, 800, 0, 0), event_object(1, &[10]), action(20, 0x1D, 0x02, 77, &[], ActionParams::None), event_object(2, &[20])];
    objects.extend(segment(900, 800, 901, 5, vec![stinger]));
    objects.extend(segment(910, 0, 911, 6, Vec::new()));
    let g = build(objects, &[5, 6], None);
    let mut rt = runtime(g);
    let mut out = Vec::new();
    rt.post(rid(1), emitter(1), 1, "music", None, 0, &mut out);
    rt.advance(0, &mut out);
    let first: Vec<_> = out.iter().filter_map(|o| if let WwiseOutput::Start(s) = o { Some(s.clone()) } else { None }).collect();
    assert_eq!(first.len(), 1, "{:#?}", rt.reports().collect::<Vec<_>>());
    assert_eq!(first[0].at_frame, 0, "the pickup starts with the command");
    assert_eq!(first[0].source_start_ms, 0.0, "from the clip's start, before the entry");
    // The second pass's pickup starts at exit − 1 s: entry 48,000 + active
    // 96,000 − lead 48,000.
    assert_eq!(rt.next_due(), Some(96_000));
    out.clear();
    rt.post(rid(2), emitter(1), 2, "trigger", None, 10_000, &mut out);
    rt.advance(10_000, &mut out);
    let stingers: Vec<_> = out.iter().filter_map(|o| if let WwiseOutput::Start(s) = o { Some(s.clone()) } else { None }).collect();
    assert_eq!(stingers.len(), 1, "{:#?}", rt.reports().collect::<Vec<_>>());
    assert_eq!(stingers[0].node, 911);
    assert_eq!(stingers[0].at_frame, 10_000);
    out.clear();
    rt.post(rid(3), emitter(1), 2, "trigger", None, 10_000, &mut out);
    rt.advance(10_000, &mut out);
    assert!(started(&out).is_empty(), "a repeat at or before the pending sync is suppressed");
}

fn leaf(segment_id: u32, item_id: u32, loop_count: i16) -> MusicPlaylistItem {
    MusicPlaylistItem { segment_id, item_id, child_count: 0, playlist_type: MusicPlaylistType::ContinuousSequence, loop_count, weight: 50_000, avoid_repeat_count: 0, is_using_weight: false, is_shuffle: false }
}

fn starts(out: &[WwiseOutput]) -> Vec<(u32, u64)> {
    out.iter().filter_map(|o| if let WwiseOutput::Start(s) = o { Some((s.node, s.at_frame)) } else { None }).collect()
}

/// music-runtime.md "Intermediate segment" (`0x14138B850`): a rule with a
/// bridge segment expands into two legs; the bridge enters at the source's
/// exit and the destination at the bridge's exit (active 96,000 frames).
#[test]
fn a_bridge_segment_plays_between_source_and_destination() {
    let mut r = rule(false);
    let fade = MusicFade { time_ms: 0, curve: CurveShape::Linear, offset_ms: 0 };
    r.transition_object = Some(TransitionObject { segment_id: 930, fade_in: fade, fade_out: fade, play_pre_entry: false, play_post_exit: true });
    let playlist = MusicRandomSequence {
        id: 800,
        node: music_params(0, &[900, 920], Vec::new()),
        rules: vec![r],
        playlist: vec![
            MusicPlaylistItem { segment_id: 0, item_id: 1, child_count: 2, playlist_type: MusicPlaylistType::ContinuousSequence, loop_count: 1, weight: 50_000, avoid_repeat_count: 0, is_using_weight: false, is_shuffle: false },
            leaf(900, 2, 1),
            leaf(920, 3, 1),
        ],
    };
    let mut objects = vec![HircObject::MusicRandomSequence(playlist), play(10, 800, 0, 0), event_object(1, &[10])];
    objects.extend(segment(900, 800, 901, 5, Vec::new()));
    objects.extend(segment(920, 800, 921, 6, Vec::new()));
    objects.extend(segment(930, 0, 931, 7, Vec::new()));
    let mut rt = runtime(build(objects, &[5, 6, 7], None));
    let mut out = Vec::new();
    rt.post(rid(1), emitter(1), 1, "music", None, 0, &mut out);
    let mut t = 0u64;
    while t < 800_000 {
        rt.advance(t, &mut out);
        t += 1024;
    }
    let s = starts(&out);
    let nodes: Vec<u32> = s.iter().map(|&(n, _)| n).collect();
    assert_eq!(nodes, vec![901, 931, 921], "{:#?}", rt.reports().collect::<Vec<_>>());
    assert_eq!(s[1].1 - s[0].1, 96_000, "the bridge enters at the source's exit");
    assert_eq!(s[2].1 - s[1].1, 96_000, "the destination enters at the bridge's exit");
}

/// music-runtime.md "A rule can match without a usable sync point": the
/// planner releases a switch whose rule's sync point the playing segment
/// cannot supply, advances the window and tries again. Segment 900 loops
/// with one user marker 500 ms after its entry; a switch 1 s into it (past
/// the marker) is taken at the marker of the next occurrence, not at the
/// playing segment's exit.
#[test]
fn a_switch_without_a_sync_point_waits_for_the_next_window() {
    let mut to_user_marker = rule(false);
    to_user_marker.sync = SyncType::NextUserMarker;
    let playlist = MusicRandomSequence {
        id: 800,
        node: music_params(700, &[900], Vec::new()),
        rules: vec![rule(false)],
        playlist: vec![MusicPlaylistItem { segment_id: 0, item_id: 1, child_count: 1, playlist_type: MusicPlaylistType::ContinuousSequence, loop_count: 0, weight: 50_000, avoid_repeat_count: 0, is_using_weight: false, is_shuffle: false }, leaf(900, 2, 0)],
    };
    let switch = MusicSwitch {
        id: 700,
        node: music_params(0, &[800, 920], Vec::new()),
        rules: vec![to_user_marker],
        continue_playback: false,
        arguments: vec![SwitchArgument { group_id: 50, group_type: SwitchGroupType::State }],
        tree_mode: 0,
        tree: vec![
            DecisionNode { key: 0, weight: 50, probability: 100, target: DecisionTarget::Children { first: 1, count: 2 } },
            DecisionNode { key: 0, weight: 50, probability: 100, target: DecisionTarget::AudioNode(800) },
            DecisionNode { key: 5, weight: 50, probability: 100, target: DecisionTarget::AudioNode(920) },
        ],
    };
    let mut objects = vec![HircObject::MusicSwitch(switch), HircObject::MusicRandomSequence(playlist), play(10, 700, 0, 0), event_object(1, &[10])];
    let mut looped = segment(900, 800, 901, 5, Vec::new());
    if let Some(HircObject::MusicSegment(seg)) = looped.first_mut() {
        seg.markers.insert(1, MusicMarker { id: 99, position_ms: 1500.0, name: "user".into() });
    }
    objects.extend(looped);
    objects.extend(segment(920, 700, 921, 6, Vec::new()));
    let mut rt = runtime(build(objects, &[5, 6], None));
    let mut out = Vec::new();
    rt.post(rid(1), emitter(1), 1, "music", None, 0, &mut out);
    rt.advance(0, &mut out);
    let origin = starts(&out).first().map(|&(_, f)| f).expect("the first segment starts");
    let switch_at = origin + 48_000;
    let mut t = 0u64;
    while t < switch_at {
        rt.advance(t, &mut out);
        t += 1024;
    }
    rt.advance(switch_at, &mut out);
    rt.set_state(50, 5, switch_at, &mut out);
    t = switch_at;
    while t < origin + 400_000 {
        rt.advance(t, &mut out);
        t += 1024;
    }
    let destination = starts(&out).into_iter().find(|&(n, _)| n == 921).map(|(_, f)| f);
    assert_eq!(destination, Some(origin + 96_000 + 24_000), "{:#?}", rt.reports().collect::<Vec<_>>());
}

/// acoustic-dsp.md §4 (`0x1413EEFB0` environmental branch): a 3D voice's
/// direct path takes both ENVS volume factors, its auxiliary path the
/// occlusion factor alone; occlusion's LPF merges with the attenuation's,
/// obstruction's stays apart; a 2D voice and a cleared emitter are
/// untouched.
#[test]
fn obstruction_and_occlusion_follow_the_envs_curves() {
    let att = Attenuation {
        id: 600,
        cone: None,
        curve_to_use: [0, 1, -1, -1, -1],
        curves: vec![ScaledCurve { scaling: CurveScaling::Db, points: vec![lin(0.0, 0.0), lin(10.0, -1.0)] }, ScaledCurve { scaling: CurveScaling::Db, points: vec![lin(0.0, 0.0), lin(10.0, 0.0)] }],
        rtpcs: Vec::new(),
    };
    let mut parent = mixer_object(50, 0, &[101]);
    if let HircObject::ActorMixer(m) = &mut parent {
        m.base.positioning_bits = 1;
        m.base.positioning = Some(positioned(600));
        m.base.aux.override_game_aux_sends = true;
        m.base.aux.use_game_aux_sends = true;
    }
    let g = build(vec![HircObject::Attenuation(att), parent, sound_object(101, 1, 50, &[]), sound_object(102, 2, 0, &[]), play(10, 101, 0, 0), play(11, 102, 0, 0), event_object(1, &[10]), event_object(2, &[11])], &[1, 2], None);
    let mut rt = runtime(g);
    let mut out = Vec::new();
    rt.post(rid(1), emitter(1), 1, "3d", None, 0, &mut out);
    rt.post(rid(2), emitter(1), 2, "2d", None, 0, &mut out);
    let s = started(&out);
    let (three, two) = (s[0].0, s[1].0);
    rt.set_aux_sends(Some(emitter(1)), vec![(632_662_379, 1.0)]);
    let clear = rt.voice_spatial(three, 0.0, None);
    rt.set_emitter_obstruction(emitter(1), 1.0, 1.0);
    let blocked = rt.voice_spatial(three, 0.0, None);
    assert!((blocked.attenuation.dry / clear.attenuation.dry - 0.480_292).abs() < 1e-4, "{}", blocked.attenuation.dry);
    // The occlusion volume scales both aux outputs; then the game's
    // speaker-matrix callback scales the game-defined one by
    // `1 − max(obstruction, occlusion)` = 0 (H4 `0x14034C500`, g0:44),
    // leaving the user-defined one at the occlusion volume.
    assert!((blocked.attenuation.user_wet / clear.attenuation.user_wet - 0.676_329).abs() < 1e-4, "{}", blocked.attenuation.user_wet);
    assert_eq!(blocked.attenuation.game_wet, 0.0);
    assert_eq!(blocked.wet, 0.0);
    assert!((blocked.attenuation.lpf - 24.154_59).abs() < 1e-3);
    assert!((blocked.obstruction_lpf - 31.0).abs() < 1e-3);
    let flat = rt.voice_spatial(two, 0.0, None);
    assert_eq!(flat.attenuation.dry, 1.0, "2D voices are not obstructed");
    assert_eq!(flat.obstruction_lpf, 0.0);
    rt.set_emitter_obstruction(emitter(1), 0.0, 0.0);
    assert_eq!(rt.voice_spatial(three, 0.0, None), clear);
}

/// controls.md "scale 2" / control-pcm.md: the master bus (the root the
/// other buses route to, `WwiseGraph::master_bus`) is the world's master
/// stage. Its static −4 dB and its RTPC on `2115185289` leave every
/// voice's mix and come out of `master_volume_db`: 0.5 → −10.02 dB,
/// 0.25 → −16.04 dB, 1 → −4 dB; the child bus's own RTPC stays with the
/// voice (inherited −6.02 / −12.04 / 0 dB).
#[test]
fn the_master_bus_is_a_stage_not_a_voice_gain() {
    let (master_parameter, child_parameter) = (2_115_185_289u32, 3_175_919_316u32);
    let curve = vec![lin(0.0, -1.0), lin(1.0, 0.0)];
    let mut master = bus(1, 0, -4.0);
    master.rtpcs.push(Rtpc { game_parameter_id: master_parameter, parameter: RtpcParameter::BUS_VOLUME, curve_id: 1, scaling: CurveScaling::Db, points: curve.clone() });
    let mut child = bus(900, 1, 0.0);
    child.rtpcs.push(Rtpc { game_parameter_id: child_parameter, parameter: RtpcParameter::BUS_VOLUME, curve_id: 2, scaling: CurveScaling::Db, points: curve });
    // A lone root (a motion bus) is not the master.
    let lone = bus(5, 0, -20.0);
    let mut s = sound(101, 1, 0, &[]);
    s.base.override_bus_id = 900;
    let g = build(vec![HircObject::Bus(master), HircObject::Bus(child), HircObject::Bus(lone), HircObject::Sound(s), play(10, 101, 0, 0), event_object(1, &[10])], &[1], None);
    assert_eq!(g.master_bus(), Some(1));
    let mut rt = runtime(g);
    assert_eq!(rt.master_bus(), Some(1));
    let mut out = Vec::new();
    rt.post(rid(1), emitter(1), 1, "play", None, 0, &mut out);
    let v = started(&out)[0].0;
    for (x, master_db, inherited_db) in [(0.5f32, -10.02047f32, -6.02047f32), (0.25, -16.040_8, -12.040_8), (1.0, -4.0, 0.0)] {
        rt.set_game_parameter(None, master_parameter, x, 0.0);
        rt.set_game_parameter(None, child_parameter, x, 0.0);
        assert!((rt.master_volume_db() - master_db).abs() < 1e-3, "master at {x}: {}", rt.master_volume_db());
        assert!((rt.voice_mix(v).volume_db - inherited_db).abs() < 1e-3, "inherited at {x}: {}", rt.voice_mix(v).volume_db);
    }
}

/// virtual-banks.md "Disk fields and inheritance": the pair comes from the
/// nearest override (itself first), else the root; an override stops the
/// walk even above a missing parent; a chain that reaches an absent parent
/// first (H4's `286917234`, `926902467`) is unresolved.
#[test]
fn virtual_policy_owners_resolve_or_are_unresolved() {
    let mut own = sound(101, 1, 286_917_234, &[]);
    own.base.advanced.virtual_voice_override_parent = true;
    let orphan = sound(102, 2, 926_902_467, &[]);
    let rooted = sound(103, 3, 60, &[]);
    let g = build(vec![HircObject::Sound(own), HircObject::Sound(orphan), HircObject::Sound(rooted), mixer_object(60, 0, &[103])], &[1, 2, 3], None);
    assert_eq!(g.virtual_owner(101).map(|n| n.parent_id), Some(286_917_234), "its own override, above a missing parent");
    assert!(g.virtual_owner(102).is_none(), "an absent parent leaves it unresolved");
    assert_eq!(g.virtual_owner(103).map(|n| n.parent_id), Some(0), "the root's pair");
}

/// surround.md "Event and bypass routes", measured on bus `4220180592`
/// (default `0x06`, EQ / Peak Limiter / Flanger): a BypassFx changes only
/// its masked bits, ResetBypassFx restores them from the bank default
/// (`665400470` clear `0x04` → `0x02`; `255827480` set `0x04` → `0x06`;
/// `253089196` reset `0xff` then `548108862` set `0x04` → `0x06`); RTPC
/// property 28 sets bypass-all while nonzero. effect-chains.md #2: the
/// slots keep their indices and resolve by share-set flag.
#[test]
fn bypass_actions_change_only_their_masked_bits() {
    let regen = 4_220_180_592u32;
    let mut b = bus(regen, 0, 0.0);
    b.fx = NodeFx { override_parent: false, bypass_bits: 0x06, effects: (0..3u8).map(|i| FxSlot { index: i, fx_id: 500 + u32::from(i), is_share_set: true, is_rendered: false }).collect() };
    b.rtpcs.push(Rtpc { game_parameter_id: 77, parameter: RtpcParameter(28), curve_id: 2, scaling: CurveScaling::None, points: vec![lin(0.0, 0.0), lin(1.0, 1.0)] });
    let bypass = |id: u32, kind: u8, on: bool, mask: u8| {
        let mut o = action(id, kind, 0x02, regen, &[], ActionParams::BypassFx { bypass: on, target_mask: mask, exceptions: Vec::new() });
        if let HircObject::Action(a) = &mut o {
            a.target_is_bus = true;
        }
        o
    };
    let flanger = HircObject::FxShareSet(FxObject { id: 501, plugin_id: 0x0081_0003, params: Vec::new(), media: Vec::new(), rtpcs: Vec::new() });
    let g = build(
        vec![
            HircObject::Bus(b),
            flanger,
            bypass(30, 0x1A, false, 0x04),
            event_object(1, &[30]),
            bypass(31, 0x1A, true, 0x04),
            event_object(2, &[31]),
            bypass(32, 0x1B, false, 0xff),
            bypass(33, 0x1A, true, 0x04),
            event_object(3, &[32, 33]),
            bypass(34, 0x1A, true, 0x01),
            event_object(4, &[34]),
        ],
        &[],
        None,
    );
    let slots = g.effect_slots(regen);
    assert_eq!(slots.iter().map(|s| (s.index, s.plugin_id)).collect::<Vec<_>>(), vec![(0, None), (1, Some(0x0081_0003)), (2, None)]);
    assert_eq!(g.default_bypass(regen), 0x06);
    let mut rt = runtime(g);
    let mut out = Vec::new();
    assert_eq!(rt.bypass_mask(regen), 0x06, "the bank default");
    rt.post(rid(1), emitter(1), 1, "regen in", None, 0, &mut out);
    assert_eq!(rt.bypass_mask(regen), 0x02, "flanger active");
    rt.post(rid(2), emitter(1), 2, "regen out", None, 0, &mut out);
    assert_eq!(rt.bypass_mask(regen), 0x06, "flanger bypassed");
    rt.post(rid(4), emitter(1), 4, "eq off", None, 0, &mut out);
    assert_eq!(rt.bypass_mask(regen), 0x07, "only the masked bit changes");
    rt.post(rid(3), emitter(1), 3, "restore", None, 0, &mut out);
    assert_eq!(rt.bypass_mask(regen), 0x06, "reset 0xff restores the default, then 0x04 is set");
    rt.set_game_parameter(None, 77, 1.0, 0.0);
    assert_eq!(rt.bypass_mask(regen), 0x16, "RTPC 28 nonzero sets bypass-all");
    rt.set_game_parameter(None, 77, 0.0, 0.0);
    assert_eq!(rt.bypass_mask(regen), 0x06, "zero clears it");
}

/// virtual-banks.md #1: a limit's virtual pair resolves like
/// `virtual_owner`; a chain that reaches an absent parent first is
/// unresolved (continue to play), not the last node reached.
#[test]
fn a_limit_above_a_missing_parent_keeps_playing() {
    let mut s = sound(101, 1, 286_917_234, &[]);
    s.base.advanced.max_instances = 1;
    s.base.advanced.max_instances_override_parent = true;
    s.base.advanced.use_virtual_behavior = true;
    s.base.advanced.below_threshold_behavior = BelowThresholdBehavior::SetAsVirtualVoice;
    s.base.advanced.virtual_queue_behavior = VirtualQueueBehavior::FromBeginning;
    let g = build(vec![HircObject::Sound(s.clone())], &[1], None);
    let rule = g.limit(101).expect("a cap");
    assert_eq!((rule.below_threshold, rule.queue_behavior), (BelowThresholdBehavior::ContinueToPlay, VirtualQueueBehavior::FromElapsedTime));
    s.base.advanced.virtual_voice_override_parent = true;
    let g = build(vec![HircObject::Sound(s)], &[1], None);
    let rule = g.limit(101).expect("a cap");
    assert_eq!((rule.below_threshold, rule.queue_behavior), (BelowThresholdBehavior::SetAsVirtualVoice, VirtualQueueBehavior::FromBeginning));
}

/// startup.md #1: a missing Init shows as absent settings and buses the
/// loaded records name but no bank holds.
#[test]
fn missing_init_dependencies_are_reported() {
    let mut s = sound(101, 1, 0, &[]);
    s.base.override_bus_id = 900;
    let g = build(vec![HircObject::Sound(s), HircObject::Bus(bus(901, 902, 0.0))], &[1], None);
    let lines = g.missing_dependencies();
    assert_eq!(lines.len(), 3, "{lines:?}");
    assert!(lines[0].contains("STMG"));
    assert!(lines.iter().any(|l| l.contains("bus 901") && l.contains("902")));
    assert!(lines.iter().any(|l| l.contains("node 101") && l.contains("900")));
}

fn continuous_sequence(mode: TransitionMode, time_ms: f32, loop_count: u16) -> Vec<HircObject> {
    let mut c = random_container(400, 0, &[101, 102]);
    c.continuous = true;
    c.mode = PlayMode::Sequence;
    c.transition_mode = mode;
    c.transition_time_ms = time_ms;
    c.loop_count = loop_count;
    vec![HircObject::RandomSequence(c), sound_object(101, 1, 400, &[]), sound_object(102, 2, 400, &[]), play(10, 400, 0, 0), event_object(1, &[10])]
}

/// wwise-runtime.md §2 (`0x1414112D0`): trigger rate starts the next child
/// from the onset of the current one, overlapping it; a crossfade starts it
/// at `estimate − min(estimate/2, interval)` and fades the outgoing child
/// over the overlap.
#[test]
fn continuous_transition_modes_overlap_their_children() {
    // Trigger rate, 500 ms.
    let mut rt = runtime(build(continuous_sequence(TransitionMode::TriggerRate, 500.0, 1), &[1, 2], None));
    let mut out = Vec::new();
    rt.post(rid(1), emitter(1), 1, "seq", None, 0, &mut out);
    let first = started(&out)[0];
    assert_eq!(first.1, 101);
    out.clear();
    rt.advance(23_999, &mut out);
    assert!(started(&out).is_empty());
    rt.advance(24_000, &mut out);
    assert_eq!(started(&out).iter().map(|s| s.1).collect::<Vec<_>>(), vec![102], "from the onset, overlapping");
    assert!(!out.iter().any(|o| matches!(o, WwiseOutput::Stop { .. })));
    out.clear();
    rt.voice_ended(first.0, SilenceReason::NaturalEnd, 30_000, &mut out);
    assert!(started(&out).is_empty(), "the handed-over child's end does not continue again");

    // Amplitude crossfade, 1000 ms interval, 2 s child.
    let mut rt = runtime(build(continuous_sequence(TransitionMode::CrossFadeAmplitude, 1000.0, 1), &[1, 2], None));
    let mut out = Vec::new();
    rt.post(rid(1), emitter(1), 1, "seq", None, 0, &mut out);
    let first = started(&out)[0].0;
    out.clear();
    rt.voice_duration(first, 96_000, 0);
    rt.advance(47_999, &mut out);
    assert!(out.is_empty());
    rt.advance(48_000, &mut out);
    let next = out.iter().find_map(|o| if let WwiseOutput::Start(s) = o { Some(s.clone()) } else { None }).expect("the next child");
    assert_eq!((next.node, next.at_frame, next.fade_in_ms), (102, 48_000, 1000.0));
    assert!(out.iter().any(|o| matches!(o, WwiseOutput::Stop { voice, fade_ms, .. } if *voice == first && *fade_ms == 1000.0)), "{out:?}");
    out.clear();
    rt.voice_ended(first, SilenceReason::Cancelled, 96_000, &mut out);
    assert!(!out.iter().any(|o| matches!(o, WwiseOutput::Ended { .. })), "the container goes on");
}

/// wwise-runtime.md §3 (`0x1413FFFD0`): a continuous switch change cancels
/// the outgoing child's pending work; a play-to-end child plays out
/// without continuing its container.
#[test]
fn a_switch_change_releases_the_outgoing_continuation() {
    let mut sw = switch_container(300, 0, 5, 0, &[(1, &[400]), (2, &[102])]);
    sw.continuous_validation = true;
    sw.child_params = vec![SwitchChildParams { node_id: 400, first_only: false, continue_playback: false, on_switch_mode: OnSwitchMode::PlayToEnd, fade_out_ms: 0, fade_in_ms: 0 }];
    let mut c = random_container(400, 300, &[101]);
    c.continuous = true;
    c.mode = PlayMode::Sequence;
    c.transition_mode = TransitionMode::Delay;
    c.loop_count = 0;
    let g = build(vec![HircObject::Switch(sw), HircObject::RandomSequence(c), sound_object(101, 1, 400, &[]), sound_object(102, 2, 300, &[]), play(10, 300, 0, 0), event_object(1, &[10])], &[1, 2], None);
    let mut rt = runtime(g);
    let mut out = Vec::new();
    rt.set_switch(None, 5, 1, 0, &mut out);
    rt.post(rid(1), emitter(1), 1, "switch", None, 0, &mut out);
    let first = started(&out)[0];
    assert_eq!(first.1, 101);
    out.clear();
    rt.set_switch(None, 5, 2, 100, &mut out);
    assert_eq!(started(&out).iter().map(|s| s.1).collect::<Vec<_>>(), vec![102]);
    assert!(!out.iter().any(|o| matches!(o, WwiseOutput::Stop { .. })), "play to end");
    out.clear();
    rt.voice_ended(first.0, SilenceReason::NaturalEnd, 1000, &mut out);
    rt.advance(2000, &mut out);
    assert!(started(&out).is_empty(), "the released container does not repeat its child");
}

/// retirement.md #1 / streaming.md #5: retired banks leave lookups first
/// (a new post waits for the replacement), while a playing voice keeps its
/// mix until it ends.
#[test]
fn retired_banks_leave_lookups_first() {
    let g = build(vec![sound_object(101, 1, 0, &[(PropId::VOLUME, PropValue::Float(-6.0))]), play(10, 101, 0, 0), event_object(1, &[10])], &[1], None);
    let mut rt = runtime(g);
    let mut out = Vec::new();
    rt.post(rid(1), emitter(1), 1, "a", None, 0, &mut out);
    let v = started(&out)[0].0;
    rt.unload_banks();
    assert!(rt.graph().is_none());
    assert!((rt.voice_mix(v).volume_db + 6.0).abs() < 1e-3, "the voice keeps the retiring graph");
    out.clear();
    rt.post(rid(2), emitter(1), 1, "b", None, 0, &mut out);
    assert!(started(&out).is_empty());
    assert_eq!(rt.waiting_posts(), 1);
    rt.voice_ended(v, SilenceReason::NaturalEnd, 10, &mut out);
    assert_eq!(rt.voice_mix(v), super::runtime::VoiceMix::default());
}

/// The 3D/2D game-aux graph of the obstruction test: an attenuation whose
/// dry curve falls 1 dB over 10 units and whose game-aux curve is flat at
/// 0 dB, a positioned parent using game-defined sends, and events 1 (3D)
/// and 2 (2D).
fn callback_graph() -> Arc<WwiseGraph> {
    let att = Attenuation {
        id: 600,
        cone: None,
        curve_to_use: [0, 1, -1, -1, -1],
        curves: vec![ScaledCurve { scaling: CurveScaling::Db, points: vec![lin(0.0, 0.0), lin(10.0, -1.0)] }, ScaledCurve { scaling: CurveScaling::Db, points: vec![lin(0.0, 0.0), lin(10.0, 0.0)] }],
        rtpcs: Vec::new(),
    };
    let mut parent = mixer_object(50, 0, &[101]);
    if let HircObject::ActorMixer(m) = &mut parent {
        m.base.positioning_bits = 1;
        m.base.positioning = Some(positioned(600));
        m.base.aux.override_game_aux_sends = true;
        m.base.aux.use_game_aux_sends = true;
    }
    build(vec![HircObject::Attenuation(att), parent, sound_object(101, 1, 50, &[]), play(10, 101, 0, 0), event_object(1, &[10])], &[1], None)
}

/// Research wave 9, g0:44 (H4 `0x14034C500`): the speaker-matrix callback
/// runs only once the sends were set (`0x400`); it scales the game-aux
/// level by `1 − max(obstruction, occlusion)` once the emitter has
/// obstruction/occlusion (`0x40`, sticky), times the player wet scalar for
/// a player emitter (`0x2`, the `player_type` switch); the dry level and the
/// user-aux level are untouched on H4.
#[test]
fn the_speaker_matrix_callback_scales_the_game_aux_send() {
    let mut rt = runtime(callback_graph());
    let mut out = Vec::new();
    rt.post(rid(1), emitter(1), 1, "3d", None, 0, &mut out);
    let voice = started(&out)[0].0;
    let plain = rt.voice_spatial(voice, 0.0, None);
    assert_eq!(plain.rear_gain, 1.0, "no sends set yet: the callback does nothing");
    // Obstruction before any sends: no `0x400`, so no callback factor.
    rt.set_emitter_obstruction(emitter(1), 0.5, 0.25);
    let before = rt.voice_spatial(voice, 0.0, None);
    rt.set_aux_sends(None, vec![(632_662_379, 1.0)]);
    let after = rt.voice_spatial(voice, 0.0, None);
    assert!((after.attenuation.game_wet / before.attenuation.game_wet - 0.5).abs() < 1e-6, "1 − max(0.5, 0.25)");
    assert_eq!(after.attenuation.dry, before.attenuation.dry, "the dry level is not the callback's");
    assert_eq!(after.attenuation.user_wet, before.attenuation.user_wet, "H4 leaves the user-defined aux");
    assert!((after.rear_gain - SPEAKER_REAR_SCALE).abs() < 1e-6);
    // Cleared controls keep `0x40`: the factor is 1 − 0.
    rt.set_emitter_obstruction(emitter(1), 0.0, 0.0);
    assert_eq!(rt.voice_spatial(voice, 0.0, None).attenuation.game_wet, plain.attenuation.game_wet);
    // The player flag follows the `player_type` switch; the scalar
    // multiplies the player's game-aux level only.
    rt.set_player_wet_scalar(0.3);
    assert_eq!(rt.voice_spatial(voice, 0.0, None).attenuation.game_wet, plain.attenuation.game_wet, "not a player");
    rt.set_switch(Some(emitter(1)), blam_tags::audio::wwise::hash_name("player_type"), blam_tags::audio::wwise::hash_name("player"), 0, &mut out);
    let player = rt.voice_spatial(voice, 0.0, None);
    assert!((player.attenuation.game_wet / plain.attenuation.game_wet - 0.3).abs() < 1e-6);
    rt.set_switch(Some(emitter(1)), blam_tags::audio::wwise::hash_name("player_type"), blam_tags::audio::wwise::hash_name("non_player"), 0, &mut out);
    assert_eq!(rt.voice_spatial(voice, 0.0, None).attenuation.game_wet, plain.attenuation.game_wet);
    // A scalar that is not above 0 is 1 (`player > 0 ? player : 1`).
    rt.set_player_wet_scalar(0.0);
    assert_eq!(rt.player_wet_scalar(), 1.0);
}

/// Research wave 9, g0:44: H2AMP's callback (`0x1403496A0`) scales the
/// user-defined aux level by the same factor as the game-defined one.
#[test]
fn h2amp_scales_the_user_aux_send_too() {
    let mut rt = runtime(callback_graph());
    rt.set_game(blam_tags::game::GameId::Halo2Amp);
    let mut out = Vec::new();
    rt.post(rid(1), emitter(1), 1, "3d", None, 0, &mut out);
    let voice = started(&out)[0].0;
    rt.set_aux_sends(None, vec![(632_662_379, 1.0)]);
    let clear = rt.voice_spatial(voice, 0.0, None);
    rt.set_emitter_player(emitter(1), true);
    rt.set_player_wet_scalar(0.5);
    let player = rt.voice_spatial(voice, 0.0, None);
    assert!((player.attenuation.game_wet / clear.attenuation.game_wet - 0.5).abs() < 1e-6);
    assert!((player.attenuation.user_wet / clear.attenuation.user_wet - 0.5).abs() < 1e-6);
}

/// Research wave 9, g0:44: a radio-combo emitter's rear speakers take
/// `0.7 × fade`, the fade 1 below 30 units, linear to 0 at 40.
#[test]
fn the_radio_combo_fade_scales_the_rear_pair() {
    assert_eq!(radio_combo_fade(0.0), 1.0);
    assert_eq!(radio_combo_fade(29.9), 1.0);
    assert!((radio_combo_fade(35.0) - 0.5).abs() < 1e-6);
    assert_eq!(radio_combo_fade(40.0), 0.0);
    assert_eq!(radio_combo_fade(400.0), 0.0);
    let mut rt = runtime(callback_graph());
    let mut out = Vec::new();
    rt.post(rid(1), emitter(1), 1, "3d", None, 0, &mut out);
    let voice = started(&out)[0].0;
    rt.set_aux_sends(None, Vec::new());
    assert!((rt.voice_spatial(voice, 35.0, None).rear_gain - SPEAKER_REAR_SCALE).abs() < 1e-6, "an empty list still sets `0x400`");
    rt.set_emitter_radio_combo(emitter(1), true);
    assert!((rt.voice_spatial(voice, 35.0, None).rear_gain - SPEAKER_REAR_SCALE * 0.5).abs() < 1e-6);
    assert_eq!(rt.voice_spatial(voice, 45.0, None).rear_gain, 0.0);
}

/// Research wave 9, g0:78: every emitter takes the one shared list, each
/// row its own send; two rows naming one bus send to it twice. The voice's
/// send is its full game-aux output, the room slot carrying the summed
/// row level (not relative to the strongest row).
#[test]
fn shared_rows_are_sends_of_their_own() {
    let mut rt = runtime(callback_graph());
    let mut out = Vec::new();
    rt.post(rid(1), emitter(1), 1, "3d", None, 0, &mut out);
    let voice = started(&out)[0].0;
    rt.set_aux_sends(None, vec![(7, 0.5), (7, 0.5)]);
    assert_eq!(rt.aux_rooms(), vec![(7, 1.0)]);
    let place = rt.voice_spatial(voice, 0.0, None);
    // `× db_to_amplitude(0)`, H4's 0 dB (0.99904).
    assert!((place.wet / place.attenuation.game_wet - 0.999_04).abs() < 1e-4, "{} {}", place.wet, place.attenuation.game_wet);
}

/// wwise-dsp.md §2 "Parameter changes"; `0x1413E18D0`, `0x14137F8C0`
/// (`WwiseRuntime::effect_rtpc_values`): an effect's binding hands the
/// plug-in its curve at the game parameter's global value, scaling 2 as dB
/// (Halo 4's RoomVerb share sets drive ids 61 and 62 from `1528623533`); an
/// emitter's own value does not reach a bus effect; an unset parameter with
/// no default writes nothing; a target past a plug-in id is left out.
#[test]
fn effect_rtpcs_take_the_global_value_through_their_scaled_curve() {
    let parameter = 1_528_623_533;
    let curve = vec![lin(0.0, -0.5), lin(100.0, 0.0)];
    let binding = |id: u32| Rtpc { game_parameter_id: parameter, parameter: RtpcParameter(id), curve_id: id, scaling: CurveScaling::Db, points: curve.clone() };
    let rtpcs = vec![binding(61), binding(62), binding(0x1_0000)];
    let mut rt = WwiseRuntime::new(WwiseConfig::default());
    assert!(rt.effect_rtpc_values(&rtpcs).is_empty(), "no value, no Init default: nothing written");
    rt.set_game_parameter(None, parameter, 0.0, 0.0);
    let at = |rt: &WwiseRuntime| rt.effect_rtpc_values(&rtpcs);
    let v = at(&rt);
    assert_eq!(v.iter().map(|&(id, _)| id).collect::<Vec<_>>(), vec![61, 62]);
    // y = −0.5 → 20·log10(0.5) dB.
    assert!(v.iter().all(|&(_, db)| (db - 20.0 * 0.5f32.log10()).abs() < 1e-4), "{v:?}");
    rt.set_game_parameter(None, parameter, 30.0, 0.0);
    // y = −0.35 → 20·log10(0.65) dB.
    assert!(at(&rt).iter().all(|&(_, db)| (db - 20.0 * 0.65f32.log10()).abs() < 1e-4), "{:?}", at(&rt));
    rt.set_game_parameter(Some(emitter(1)), parameter, 100.0, 0.0);
    assert!(at(&rt).iter().all(|&(_, db)| (db - 20.0 * 0.65f32.log10()).abs() < 1e-4), "an emitter's value does not reach a bus effect");
    rt.set_game_parameter(None, parameter, 100.0, 0.0);
    assert!(at(&rt).iter().all(|&(_, db)| db.abs() < 1e-6));
    assert!(rt.effect_rtpc_values(&[]).is_empty());
}
