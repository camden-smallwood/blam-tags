//! The Wwise runtime against synthetic graphs (no kit), and the Valhalla AC
//! fixture against the Halo 4 kit (`BLAM_TEST_H4EK`).

use std::path::PathBuf;
use std::sync::Arc;

use blam_sim::sound::sound_banks::BankScope;
use blam_sim::sound::sound_commands::SilenceReason;
use blam_sim::sound::sound_ids::{OwnerId, RequestId, WorldId};
use blam_sim::sound::sound_media::{MediaSource, WemLocation};
use blam_tags::audio::wwise::hirc_records::{CurveScaling, CurveShape, GraphPoint, HircObject, PlayMode, PropId, PropValue, Rtpc, RtpcParameter};

use super::graph::WwiseGraph;
use super::runtime::{VoiceKey, WwiseConfig, WwiseOutput, WwiseRuntime};
use super::test_graph::*;

const W: WorldId = WorldId { slot: 1, generation: 0 };

fn emitter(slot: u32) -> OwnerId {
    OwnerId { world: W, slot, generation: 0 }
}

fn rid(serial: u64) -> RequestId {
    RequestId { world: W, serial }
}

fn graph(objects: Vec<HircObject>, streamed: &[u32]) -> Arc<WwiseGraph> {
    let mut g = WwiseGraph::new(PathBuf::from("/kit/sound/pc"), None);
    for o in objects {
        g.insert(7, o);
    }
    for &s in streamed {
        g.add_streamed(s);
    }
    Arc::new(g)
}

/// The banks of these names, with Init.
fn demand(banks: &[&str]) -> BankScope {
    BankScope::Demand { banks: banks.iter().map(|&bank| Arc::from(bank)).collect(), unresolved: Vec::new() }
}

fn runtime(g: Arc<WwiseGraph>) -> WwiseRuntime {
    let mut rt = WwiseRuntime::new(WwiseConfig::default());
    let mut out = Vec::new();
    rt.set_graph(g, 0, &mut out);
    assert!(out.is_empty());
    rt
}

fn starts(out: &[WwiseOutput]) -> Vec<(VoiceKey, RequestId, OwnerId, u32)> {
    out.iter().filter_map(|o| if let WwiseOutput::Start(s) = o { Some((s.voice, s.playing, s.emitter, s.node)) } else { None }).collect()
}

fn stops(out: &[WwiseOutput]) -> Vec<(VoiceKey, f32)> {
    out.iter().filter_map(|o| if let WwiseOutput::Stop { voice, fade_ms, .. } = o { Some((*voice, *fade_ms)) } else { None }).collect()
}

fn ended(out: &[WwiseOutput]) -> Vec<(RequestId, SilenceReason)> {
    out.iter().filter_map(|o| if let WwiseOutput::Ended { playing, reason } = o { Some((*playing, *reason)) } else { None }).collect()
}

/// valhalla-scope.md, synthetically: one Play event and one Stop event in
/// emitter scope (`0x0103`) on the same Sound; two emitters; the Stop on A
/// reaches A's voice only and completes at dispatch; A's post ends when its
/// voice is gone; B keeps playing.
#[test]
fn a_scoped_stop_reaches_only_its_emitter() {
    let g = graph(vec![sound_object(100, 828_956_482, 0, &[(PropId::LOOP, PropValue::Int(0))]), play(50, 100, 800, 0), stop(60, 100, 1200, true), event_object(1, &[50]), event_object(2, &[60])], &[828_956_482]);
    let mut rt = runtime(g);
    let mut out = Vec::new();
    rt.post(rid(1), emitter(1), 1, "play", None, 0, &mut out);
    rt.post(rid(2), emitter(2), 1, "play", None, 0, &mut out);
    let started = starts(&out);
    assert_eq!(started.len(), 2);
    let (a, b) = (started[0].0, started[1].0);
    assert_ne!(a, b);
    let first = out.iter().find_map(|output| match output {
        WwiseOutput::Start(voice) => Some(voice),
        _ => None,
    }).expect("start");
    assert_eq!(first.fade_in_ms, 800.0);
    assert!(matches!(first.media.source, MediaSource::Wem { file_id: 828_956_482, location: WemLocation::Streamed, looping: true, .. }));
    assert_eq!(first.loops, blam_tags::audio::wwise::hirc_records::LoopCount::Infinite);

    out.clear();
    rt.post(rid(3), emitter(1), 2, "stop", Some(0), 100, &mut out);
    assert_eq!(stops(&out), vec![(a, 1200.0)]);
    assert_eq!(ended(&out), vec![(rid(3), SilenceReason::NaturalEnd)], "the Stop event completes at dispatch");

    out.clear();
    rt.voice_ended(a, SilenceReason::Cancelled, 3_000, &mut out);
    assert_eq!(ended(&out), vec![(rid(1), SilenceReason::Cancelled)]);
    assert_eq!(rt.live_voices(), 1);
    assert!(rt.is_post(rid(2)));
}

#[test]
fn a_global_stop_reaches_every_emitter() {
    let g = graph(vec![sound_object(100, 5, 0, &[]), play(50, 100, 0, 0), stop(60, 100, 0, false), event_object(1, &[50]), event_object(2, &[60])], &[5]);
    let mut rt = runtime(g);
    let mut out = Vec::new();
    rt.post(rid(1), emitter(1), 1, "play", None, 0, &mut out);
    rt.post(rid(2), emitter(2), 1, "play", None, 0, &mut out);
    out.clear();
    rt.post(rid(3), emitter(1), 2, "stop", None, 0, &mut out);
    assert_eq!(stops(&out).len(), 2);
}

#[test]
fn empty_unknown_and_unloaded_events_end_at_once() {
    let g = graph(vec![event_object(1, &[])], &[]);
    let mut rt = runtime(g);
    let mut out = Vec::new();
    rt.post(rid(1), emitter(1), 1, "empty", None, 0, &mut out);
    rt.post(rid(2), emitter(1), 99, "unknown", None, 0, &mut out);
    assert_eq!(ended(&out), vec![(rid(1), SilenceReason::EmptyEvent), (rid(2), SilenceReason::UnknownEvent)]);

    let mut cold = WwiseRuntime::new(WwiseConfig::default());
    let mut out = Vec::new();
    cold.post(rid(3), emitter(1), 1, "x", None, 0, &mut out);
    assert_eq!(ended(&out), vec![(rid(3), SilenceReason::BankUnavailable)]);

    // Posts wait while the banks load, and run when they arrive.
    let mut warm = WwiseRuntime::new(WwiseConfig::default());
    warm.banks_loading();
    let mut out = Vec::new();
    warm.post(rid(4), emitter(1), 1, "x", Some(10_000), 0, &mut out);
    assert!(out.is_empty());
    assert_eq!(warm.waiting_posts(), 1);
    warm.set_graph(graph(vec![event_object(1, &[])], &[]), 50, &mut out);
    assert_eq!(ended(&out), vec![(rid(4), SilenceReason::EmptyEvent)]);

    // A one-shot that waits past its lateness expires.
    let mut slow = WwiseRuntime::new(WwiseConfig::default());
    slow.banks_loading();
    let mut out = Vec::new();
    slow.post(rid(5), emitter(1), 1, "x", Some(100), 0, &mut out);
    slow.expire_waiting(99, &mut out);
    assert!(out.is_empty());
    slow.expire_waiting(100, &mut out);
    assert_eq!(ended(&out), vec![(rid(5), SilenceReason::Expired)]);
}

/// A delayed Play is pending (h4-sprint.md: 500 ms is 24,000 frames at
/// 48 kHz); a playing-id stop before it is due cancels it and the post ends
/// without a voice.
#[test]
fn a_delayed_play_is_cancelled_by_a_stop() {
    let g = graph(vec![sound_object(100, 5, 0, &[]), play(50, 100, 0, 500), event_object(1, &[50])], &[5]);
    let mut rt = runtime(g);
    let mut out = Vec::new();
    rt.post(rid(1), emitter(1), 1, "play", None, 0, &mut out);
    assert_eq!(out, vec![WwiseOutput::Posted { playing: rid(1) }]);
    assert_eq!(rt.next_due(), Some(24_000));
    rt.stop_playing(rid(1), 0.0, 1_000, &mut out);
    assert!(starts(&out).is_empty());
    assert_eq!(ended(&out), vec![(rid(1), SilenceReason::Cancelled)]);
    rt.advance(30_000, &mut out);
    assert!(starts(&out).is_empty(), "a cancelled action never runs");

    // Another post's scoped Stop on the target cancels it too.
    let g = graph(vec![sound_object(100, 5, 0, &[]), play(50, 100, 0, 500), stop(60, 100, 0, true), event_object(1, &[50]), event_object(2, &[60])], &[5]);
    let mut rt = runtime(g);
    let mut out = Vec::new();
    rt.post(rid(1), emitter(1), 1, "play", None, 0, &mut out);
    rt.post(rid(2), emitter(2), 1, "play", None, 0, &mut out);
    rt.post(rid(3), emitter(1), 2, "stop", None, 10, &mut out);
    rt.advance(24_000, &mut out);
    let started = starts(&out);
    assert_eq!(started.len(), 1);
    assert_eq!(started[0].2, emitter(2), "only the other emitter's delayed play runs");
    assert!(ended(&out).contains(&(rid(1), SilenceReason::Cancelled)));
}

#[test]
fn random_containers_avoid_repeats_per_their_window() {
    let mut c = random_container(200, 0, &[101, 102, 103]);
    c.avoid_repeat_count = 1;
    let g = graph(
        vec![HircObject::RandomSequence(c), sound_object(101, 1, 200, &[]), sound_object(102, 2, 200, &[]), sound_object(103, 3, 200, &[]), play(50, 200, 0, 0), event_object(1, &[50])],
        &[1, 2, 3],
    );
    let mut rt = runtime(g);
    let mut last = None;
    for i in 0..32u64 {
        let mut out = Vec::new();
        rt.post(rid(i + 1), emitter(1), 1, "play", None, 0, &mut out);
        let started = starts(&out);
        assert_eq!(started.len(), 1);
        assert_ne!(Some(started[0].3), last, "post {i} repeated");
        last = Some(started[0].3);
        rt.voice_ended(started[0].0, SilenceReason::NaturalEnd, 0, &mut out);
    }
}

/// h4-repeat.md: global playlist history is shared by emitters.
#[test]
fn global_history_is_shared_across_emitters() {
    let mut c = random_container(200, 0, &[101, 102]);
    c.avoid_repeat_count = 1;
    c.global = true;
    let g = graph(vec![HircObject::RandomSequence(c), sound_object(101, 1, 200, &[]), sound_object(102, 2, 200, &[]), play(50, 200, 0, 0), event_object(1, &[50])], &[1, 2]);
    let mut rt = runtime(g);
    let mut out = Vec::new();
    rt.post(rid(1), emitter(1), 1, "play", None, 0, &mut out);
    rt.post(rid(2), emitter(2), 1, "play", None, 0, &mut out);
    let started = starts(&out);
    assert_eq!(started.len(), 2);
    assert_ne!(started[0].3, started[1].3, "the second emitter avoids the first's pick");
}

#[test]
fn sequences_continue_between_posts() {
    let mut c = random_container(200, 0, &[101, 102, 103]);
    c.mode = PlayMode::Sequence;
    let g = graph(
        vec![HircObject::RandomSequence(c), sound_object(101, 1, 200, &[]), sound_object(102, 2, 200, &[]), sound_object(103, 3, 200, &[]), play(50, 200, 0, 0), event_object(1, &[50])],
        &[1, 2, 3],
    );
    let mut rt = runtime(g);
    let mut order = Vec::new();
    for i in 0..4u64 {
        let mut out = Vec::new();
        rt.post(rid(i + 1), emitter(1), 1, "play", None, 0, &mut out);
        order.extend(starts(&out).iter().map(|s| s.3));
    }
    assert_eq!(order, vec![101, 102, 103, 101]);
}

/// A sequence slot whose child is missing keeps its ordinal and plays
/// nothing (no substitution).
#[test]
fn a_missing_sequence_child_keeps_its_ordinal() {
    let mut c = random_container(200, 0, &[101, 999, 103]);
    c.mode = PlayMode::Sequence;
    let g = graph(vec![HircObject::RandomSequence(c), sound_object(101, 1, 200, &[]), sound_object(103, 3, 200, &[]), play(50, 200, 0, 0), event_object(1, &[50])], &[1, 3]);
    let mut rt = runtime(g);
    let mut order = Vec::new();
    let mut reasons = Vec::new();
    for i in 0..3u64 {
        let mut out = Vec::new();
        rt.post(rid(i + 1), emitter(1), 1, "play", None, 0, &mut out);
        order.extend(starts(&out).iter().map(|s| s.3));
        reasons.extend(ended(&out));
    }
    assert_eq!(order, vec![101, 103]);
    assert_eq!(reasons, vec![(rid(2), SilenceReason::MissingTarget)]);
}

#[test]
fn switches_follow_the_emitter_then_the_default() {
    let group = 84_004_216;
    let (male, female, other) = (3_111_576_190, 2_204_441_813, 42);
    let sw = switch_container(300, 0, group, male, &[(male, &[101]), (female, &[102]), (7, &[])]);
    let g = graph(vec![HircObject::Switch(sw), sound_object(101, 1, 300, &[]), sound_object(102, 2, 300, &[]), play(50, 300, 0, 0), event_object(1, &[50])], &[1, 2]);
    let mut rt = runtime(g);
    let post = |rt: &mut WwiseRuntime, serial: u64, slot: u32| {
        let mut out = Vec::new();
        rt.post(rid(serial), emitter(slot), 1, "play", None, 0, &mut out);
        (starts(&out).iter().map(|s| s.3).collect::<Vec<u32>>(), ended(&out))
    };
    assert_eq!(post(&mut rt, 1, 1).0, vec![101], "unset: the default package");
    let mut out = Vec::new();
    rt.set_switch(Some(emitter(1)), group, female, 0, &mut out);
    assert_eq!(post(&mut rt, 2, 1).0, vec![102]);
    assert_eq!(post(&mut rt, 3, 2).0, vec![101], "another emitter keeps the default");
    rt.set_switch(Some(emitter(1)), group, other, 0, &mut out);
    assert_eq!(post(&mut rt, 4, 1).0, vec![101], "no package: the default");
    rt.set_switch(Some(emitter(1)), group, 7, 0, &mut out);
    let (started, ends) = post(&mut rt, 5, 1);
    assert!(started.is_empty(), "an empty package is silence");
    assert_eq!(ends, vec![(rid(5), SilenceReason::NaturalEnd)]);
}

#[test]
fn layers_start_every_child() {
    let g = graph(vec![layer_object(400, 0, &[101, 102]), sound_object(101, 1, 400, &[]), sound_object(102, 2, 400, &[]), play(50, 400, 0, 0), event_object(1, &[50])], &[1, 2]);
    let mut rt = runtime(g);
    let mut out = Vec::new();
    rt.post(rid(1), emitter(1), 1, "play", None, 0, &mut out);
    let mut nodes: Vec<u32> = starts(&out).iter().map(|s| s.3).collect();
    nodes.sort_unstable();
    assert_eq!(nodes, vec![101, 102]);
}

/// h4-repeat.md: a cap of one per emitter replaces the incumbent at equal
/// priority on the same emitter; another emitter plays concurrently.
#[test]
fn a_per_emitter_limit_kills_the_oldest() {
    let mut s = sound(101, 1, 0, &[]);
    s.base.advanced.max_instances = 1;
    s.base.advanced.max_instances_override_parent = true;
    let g = graph(vec![HircObject::Sound(s), play(50, 101, 0, 0), event_object(1, &[50])], &[1]);
    let mut rt = runtime(g);
    let mut out = Vec::new();
    rt.post(rid(1), emitter(1), 1, "play", None, 0, &mut out);
    let first = starts(&out)[0].0;
    out.clear();
    rt.post(rid(2), emitter(1), 1, "play", None, 10, &mut out);
    assert_eq!(stops(&out), vec![(first, 0.0)]);
    assert_eq!(starts(&out).len(), 1);
    out.clear();
    rt.post(rid(3), emitter(2), 1, "play", None, 20, &mut out);
    assert!(stops(&out).is_empty());
    assert_eq!(starts(&out).len(), 1);

    // Kill-newest discards the newcomer instead.
    let mut s = sound(101, 1, 0, &[]);
    s.base.advanced.max_instances = 1;
    s.base.advanced.max_instances_override_parent = true;
    s.base.advanced.kill_newest = true;
    let g = graph(vec![HircObject::Sound(s), play(50, 101, 0, 0), event_object(1, &[50])], &[1]);
    let mut rt = runtime(g);
    let mut out = Vec::new();
    rt.post(rid(1), emitter(1), 1, "play", None, 0, &mut out);
    out.clear();
    rt.post(rid(2), emitter(1), 1, "play", None, 0, &mut out);
    assert!(starts(&out).is_empty());
    assert!(stops(&out).is_empty());
    assert_eq!(ended(&out), vec![(rid(2), SilenceReason::GameLimit)]);
}

/// controls.md: an object value overrides the global one; an RTPC curve on
/// the Sound adds to its volume.
#[test]
fn rtpc_curves_follow_object_then_global_values() {
    let parameter = 3_175_919_316;
    let mut s = sound(101, 1, 0, &[(PropId::VOLUME, PropValue::Float(-3.0))]);
    s.base.rtpcs.push(Rtpc {
        game_parameter_id: parameter,
        parameter: RtpcParameter::VOLUME,
        curve_id: 1,
        scaling: CurveScaling::None,
        points: vec![GraphPoint { from: 0.0, to: -96.0, interpolation: CurveShape::Linear }, GraphPoint { from: 1.0, to: 0.0, interpolation: CurveShape::Linear }],
    });
    let g = graph(vec![HircObject::Sound(s), play(50, 101, 0, 0), event_object(1, &[50])], &[1]);
    let mut rt = runtime(g);
    let mut out = Vec::new();
    rt.post(rid(1), emitter(1), 1, "play", None, 0, &mut out);
    rt.post(rid(2), emitter(2), 1, "play", None, 0, &mut out);
    let started = starts(&out);
    let (a, b) = (started[0].0, started[1].0);
    // Unset: the curve contributes nothing.
    assert!((rt.voice_mix(a).volume_db + 3.0).abs() < 1e-4);
    rt.set_game_parameter(None, parameter, 0.5, 0.0);
    assert!((rt.voice_mix(a).volume_db + 51.0).abs() < 1e-3);
    rt.set_game_parameter(Some(emitter(1)), parameter, 1.0, 0.0);
    assert!((rt.voice_mix(a).volume_db + 3.0).abs() < 1e-3);
    assert!((rt.voice_mix(b).volume_db + 51.0).abs() < 1e-3, "the other emitter keeps the global value");
    // A ramp moves one control tick per block, from the current value.
    rt.set_game_parameter(None, parameter, 1.0, 105.0);
    let before = rt.voice_mix(b).volume_db;
    rt.advance_block(1024);
    let after = rt.voice_mix(b).volume_db;
    assert!(after > before && after < -3.0, "{before} → {after}");
}

/// The Valhalla AC fixture (readiness-wwise.md "H4: typed start and
/// release"; valhalla-scope.md): Play event 1846835625 on two emitters
/// starts Sound 512434505's streamed WEM 828956482 twice; Stop event
/// 3318122759 on one reaches only that emitter's voice with its 1,200 ms
/// linear fade.
#[test]
#[ignore = "needs the Halo 4 kit; set BLAM_TEST_H4EK"]
fn valhalla_ac_play_and_scoped_stop() {
    const VALHALLA_BANK: u32 = 3_470_426_615;
    let Some(tags) = blam_tags::test_kits::kit_tags("BLAM_TEST_H4EK") else { return };
    let packages = tags.parent().unwrap_or(&tags).join("sound").join("pc");
    let mut rt = runtime(kit_bank(&packages, VALHALLA_BANK));
    let mut out = Vec::new();
    rt.post(rid(1), emitter(712), 1_846_835_625, "play_amb_valhalla_ac_int", None, 0, &mut out);
    rt.post(rid(2), emitter(713), 1_846_835_625, "play_amb_valhalla_ac_int", None, 0, &mut out);
    let started = starts(&out);
    assert_eq!(started.len(), 2, "{:#?}", rt.reports().collect::<Vec<_>>());
    for s in &started {
        assert_eq!(s.3, 512_434_505);
    }
    for o in &out {
        if let WwiseOutput::Start(s) = o {
            assert!(matches!(s.media.source, MediaSource::Wem { file_id: 828_956_482, location: WemLocation::Streamed, .. }), "{:?}", s.media.source);
            assert_eq!(s.fade_in_ms, 800.0);
            assert_eq!(s.fade_curve, CurveShape::Log1);
        }
    }
    out.clear();
    rt.post(rid(3), emitter(712), 3_318_122_759, "stop_amb_valhalla_ac_int", None, 46 * 1024, &mut out);
    assert_eq!(stops(&out), vec![(started[0].0, 1200.0)]);
    assert!(out.iter().any(|o| matches!(o, WwiseOutput::Stop { curve: CurveShape::Linear, .. })));
    assert_eq!(ended(&out), vec![(rid(3), SilenceReason::NaturalEnd)]);
    assert!(rt.is_post(rid(1)) && rt.is_post(rid(2)));
}

/// streaming.md #1 / external-tags.md #4: an external Sound (codec plug-in
/// `0x00080001`, placeholder source `FNV1_32("external_voice")`) binds to
/// the post's descriptor when the cookie matches and the file id is
/// nonzero: the voice plays `%u.wem` from the external table. With no
/// descriptor, a wrong cookie or file id 0 the post ends
/// `MissingExternalSource` (native monitor code 63; streaming.md #3: its own
/// diagnostic).
#[test]
fn an_external_source_plays_the_bound_file() {
    use blam_sim::sound::sound_commands::ExternalSourceBinding;
    use blam_tags::audio::wwise::hirc_records::StreamType;
    const EXTERNAL_VOICE: u32 = 4_101_615_991;
    let mut voice = sound(100, EXTERNAL_VOICE, 0, &[]);
    voice.source.plugin_id = 0x0008_0001;
    voice.source.stream_type = StreamType::Embedded;
    let g = graph(vec![HircObject::Sound(voice), play(50, 100, 0, 0), event_object(1, &[50])], &[]);
    let binding = |cookie: u32, file_id: u32| ExternalSourceBinding { cookie, codec: 4, file_id, variant: 0, voice_path: "combat\\masterchief\\default\\09_involuntary\\ass_grabbed\\master_chief_ass_grabber01.wav".to_owned() };

    let mut rt = runtime(Arc::clone(&g));
    let mut out = Vec::new();
    rt.post_external(rid(1), emitter(1), 1, "play_external_voice_3d", Some(binding(EXTERNAL_VOICE, 3_999_326_682)), None, 0, &mut out);
    let start = out.iter().find_map(|o| if let WwiseOutput::Start(s) = o { Some(s.clone()) } else { None }).expect("the bound voice starts");
    assert!(matches!(start.media.source, MediaSource::Wem { file_id: 3_999_326_682, location: WemLocation::External, bank_id: None, .. }), "{:?}", start.media.source);

    for (serial, external) in [(2, None), (3, Some(binding(12345, 3_999_326_682))), (4, Some(binding(EXTERNAL_VOICE, 0)))] {
        let mut rt = runtime(Arc::clone(&g));
        let mut out = Vec::new();
        rt.post_external(rid(serial), emitter(1), 1, "play_external_voice_3d", external, None, 0, &mut out);
        assert!(starts(&out).is_empty());
        assert_eq!(ended(&out), vec![(rid(serial), SilenceReason::MissingExternalSource)], "post {serial}");
    }
}

#[test]
fn an_external_voice_requires_its_event_to_be_registered_at_post_time() {
    use blam_sim::sound::sound_commands::ExternalSourceBinding;
    let binding = ExternalSourceBinding {
        cookie: 4_101_615_991, codec: 4, file_id: 3_999_326_682, variant: 0, voice_path: "voice.wav".to_owned(),
    };
    let mut rt = WwiseRuntime::new(WwiseConfig::default());
    let mut out = Vec::new();
    rt.banks_loading();
    rt.post_external(rid(1), emitter(1), 1, "voice", Some(binding.clone()), Some(48_000), 0, &mut out);
    rt.post(rid(2), emitter(1), 2, "ordinary", Some(48_000), 0, &mut out);
    assert_eq!(ended(&out), vec![(rid(1), SilenceReason::UnknownEvent)]);
    assert_eq!(rt.waiting_posts(), 1);
    let mut voice = sound(100, binding.cookie, 0, &[]);
    voice.source.plugin_id = 0x0008_0001;
    let partial = graph(vec![HircObject::Sound(voice), play(50, 100, 0, 0), event_object(1, &[50])], &[]);
    out.clear();
    rt.set_partial_graph(partial, 10, &mut out);
    assert!(starts(&out).is_empty(), "late registration must not resurrect the failed post");
    rt.post_external(rid(3), emitter(1), 1, "voice", Some(binding.clone()), None, 11, &mut out);
    rt.post_external(rid(4), emitter(1), 3, "absent", Some(binding), None, 12, &mut out);
    assert_eq!(starts(&out).iter().map(|s| s.1).collect::<Vec<_>>(), vec![rid(3)]);
    assert_eq!(ended(&out), vec![(rid(4), SilenceReason::UnknownEvent)]);
    assert_eq!(rt.waiting_posts(), 1);
}

/// h2amp-ready.md #1 / h2amp-registration.md #1: readiness per bank. While
/// the demanded set loads, a post whose event and Play target are in the
/// banks registered so far runs at once; a post whose event is not indexed
/// yet keeps waiting (an empty index is not a miss) and runs when the
/// complete set arrives.
#[test]
fn a_post_waits_only_for_the_banks_its_event_needs() {
    let mut rt = WwiseRuntime::new(WwiseConfig::default());
    rt.banks_loading();
    let mut out = Vec::new();
    rt.post(rid(1), emitter(1), 1, "first", Some(48_000), 0, &mut out);
    rt.post(rid(2), emitter(1), 2, "second", Some(48_000), 0, &mut out);
    assert!(out.is_empty());
    assert_eq!(rt.waiting_posts(), 2);
    // The first bank in: event 1 and its Sound; event 2 is in a bank still
    // loading.
    let mut first = WwiseGraph::new(PathBuf::from("/kit/sound/pc"), None);
    for o in [sound_object(100, 5, 0, &[]), play(50, 100, 0, 0), event_object(1, &[50])] {
        first.insert(7, o);
    }
    first.add_streamed(5);
    first.pending = vec![8];
    let first = Arc::new(first);
    rt.set_partial_graph(Arc::clone(&first), 10, &mut out);
    assert!(!rt.banks_complete());
    assert_eq!(starts(&out).iter().map(|s| (s.1, s.3)).collect::<Vec<_>>(), vec![(rid(1), 100)]);
    assert!(ended(&out).is_empty(), "the unindexed event is not unknown yet");
    assert_eq!(rt.waiting_posts(), 1);
    // A new post on a registered bank runs at once; one on a pending bank
    // waits.
    out.clear();
    rt.post(rid(3), emitter(2), 1, "first again", Some(48_000), 20, &mut out);
    rt.post(rid(4), emitter(2), 2, "second again", Some(48_000), 20, &mut out);
    assert_eq!(starts(&out).iter().map(|s| s.1).collect::<Vec<_>>(), vec![rid(3)]);
    assert_eq!(rt.waiting_posts(), 2);
    // The complete set: the waiting posts run in post order.
    out.clear();
    let mut whole = (*first).clone();
    for o in [sound_object(200, 6, 0, &[]), play(60, 200, 0, 0), event_object(2, &[60])] {
        whole.insert(8, o);
    }
    whole.add_streamed(6);
    whole.pending.clear();
    rt.set_graph(Arc::new(whole), 30, &mut out);
    assert!(rt.banks_complete());
    assert_eq!(starts(&out).iter().map(|s| (s.1, s.3)).collect::<Vec<_>>(), vec![(rid(2), 200), (rid(4), 200)]);
    assert_eq!(rt.waiting_posts(), 0);
}

/// A partial graph never replaces a complete one, nor a graph retiring
/// under playing voices (the replacement is applied whole); a failure
/// after a partial ends the waiting posts and keeps the partial for the
/// voices it started.
#[test]
fn partial_graphs_respect_complete_and_retiring_sets() {
    let whole = graph(vec![sound_object(100, 5, 0, &[(PropId::VOLUME, PropValue::Float(-6.0))]), play(50, 100, 0, 0), event_object(1, &[50])], &[5]);
    let mut rt = runtime(Arc::clone(&whole));
    let mut out = Vec::new();
    rt.set_partial_graph(graph(vec![event_object(9, &[])], &[]), 0, &mut out);
    assert!(rt.banks_complete() && rt.graph().is_some_and(|g| Arc::ptr_eq(g, &whole)));
    // A voice plays, the set changes: the old graph retires, a partial of
    // the new set is not applied.
    rt.post(rid(1), emitter(1), 1, "a", None, 0, &mut out);
    assert_eq!(starts(&out).len(), 1);
    rt.unload_banks();
    rt.set_partial_graph(graph(vec![event_object(1, &[])], &[]), 10, &mut out);
    assert!(rt.graph().is_none(), "the retiring graph keeps serving the voice");
    // Fresh runtime: a partial starts a voice, then the load fails.
    let mut rt = WwiseRuntime::new(WwiseConfig::default());
    rt.banks_loading();
    let mut out = Vec::new();
    rt.post(rid(2), emitter(1), 2, "pending", Some(48_000), 0, &mut out);
    rt.set_partial_graph(Arc::clone(&whole), 0, &mut out);
    rt.post(rid(3), emitter(1), 1, "now", Some(48_000), 0, &mut out);
    let v = starts(&out)[0].0;
    out.clear();
    rt.bank_failed(SilenceReason::BankUnavailable, "the rest failed", &mut out);
    assert_eq!(ended(&out), vec![(rid(2), SilenceReason::BankUnavailable)]);
    assert!(rt.graph().is_none());
    assert!((rt.voice_mix(v).volume_db + 6.0).abs() < 1e-3, "the started voice keeps its graph");
}

/// The Halo 4 kit's `sound/pc` folder, or `None` with a note.
fn h4_packages() -> Option<PathBuf> {
    let tags = blam_tags::test_kits::kit_tags("BLAM_TEST_H4EK")?;
    let dir = tags.parent().unwrap_or(&tags).join("sound").join("pc");
    if dir.is_dir() {
        Some(dir)
    } else {
        blam_tags::test_kits::skip_missing("BLAM_TEST_H4EK", &dir);
        None
    }
}

/// controls.md "Global and object controls" (audit item 3, the scale-2
/// reading) against the Halo 4 kit: with Init and `m10_cinematic_dialogue`
/// loaded and `play_c_m10_00101` (2910296227) playing on object 712, the
/// master starts at −4 dB; setting the master parameter `2115185289` and
/// the dialogue parameter `3175919316` to 0.5 (two commands) reads master
/// −10.02047 dB and moves the cinematic voice's inherited BusVolume by
/// −6.02047 dB; 0.25 reads −16.04080 / −12.04080; 1 restores −4 / 0. The
/// voice's own gain is the baseline at 1, so only the inherited change is
/// compared.
#[test]
#[ignore = "needs the Halo 4 kit; set BLAM_TEST_H4EK"]
fn m10_scale_2_controls_move_the_master_and_the_inherited_bus_volume() {
    const MASTER_PARAMETER: u32 = 2_115_185_289;
    const DIALOGUE_PARAMETER: u32 = 3_175_919_316;
    let Some(dir) = h4_packages() else { return };
    let mut rt = runtime(kit_graph(&dir, None, demand(&["m10_cinematic_dialogue"])));
    let mut out = Vec::new();
    rt.post(rid(1), emitter(712), 2_910_296_227, "play_c_m10_00101", None, 0, &mut out);
    let started = starts(&out);
    assert_eq!(started.len(), 1, "{:#?}", rt.reports().collect::<Vec<_>>());
    let v = started[0].0;
    assert!(rt.master_bus().is_some(), "the kit's master bus is found");
    rt.set_game_parameter(None, MASTER_PARAMETER, 1.0, 0.0);
    rt.set_game_parameter(None, DIALOGUE_PARAMETER, 1.0, 0.0);
    assert!((rt.master_volume_db() + 4.0).abs() < 1e-3, "the master starts at -4 dB: {}", rt.master_volume_db());
    let baseline = rt.voice_mix(v).volume_db;
    for (x, master_db, inherited_db) in [(0.5f32, -10.02047f32, -6.02047f32), (0.25, -16.040_8, -12.040_8), (1.0, -4.0, 0.0)] {
        rt.set_game_parameter(None, MASTER_PARAMETER, x, 0.0);
        rt.set_game_parameter(None, DIALOGUE_PARAMETER, x, 0.0);
        let master = rt.master_volume_db();
        let inherited = rt.voice_mix(v).volume_db - baseline;
        assert!((master - master_db).abs() < 1e-3, "master at {x}: {master}");
        assert!((inherited - inherited_db).abs() < 1e-3, "inherited at {x}: {inherited}");
    }
}

/// h4-sprint.md (audit item 7) against the Halo 4 kit: `sprint_in`
/// (1590577977, bank 2120215929 in `sfxbank.pck`) with switch group
/// 84004216 unset takes the `male` package, playlist 49830680, which
/// authors Pitch −50 cents. The started voice is one of the male slots and
/// its pitch is the inherited sum including that −50 (the playlist adds
/// exactly −50 over the Sound's own value).
#[test]
#[ignore = "needs the Halo 4 kit; set BLAM_TEST_H4EK"]
fn the_male_sprint_playlist_applies_its_minus_50_cents() {
    const SPRINT_BANK: u32 = 2_120_215_929;
    const MALE_PLAYLIST: u32 = 49_830_680;
    let Some(dir) = h4_packages() else { return };
    let g = kit_bank(&dir, SPRINT_BANK);
    assert_eq!(g.props(MALE_PLAYLIST).and_then(|p| p.float(PropId::PITCH)), Some(-50.0));
    assert!(g.props(MALE_PLAYLIST).is_some_and(|p| p.range(PropId::PITCH).is_none()), "no random pitch on the playlist");
    let mut rt = runtime(Arc::clone(&g));
    let mut out = Vec::new();
    rt.post(rid(1), emitter(1), 1_590_577_977, "sprint_in", None, 0, &mut out);
    let started = starts(&out);
    assert_eq!(started.len(), 1, "{:#?}", rt.reports().collect::<Vec<_>>());
    let (v, node) = (started[0].0, started[0].3);
    assert!([435_118_648, 676_435_029, 39_034_622].contains(&node), "a male slot (the missing slot 3 retries slot 0): {node}");
    assert!(g.parent_chain(node).contains(&MALE_PLAYLIST));
    let own = g.props(node).and_then(|p| p.float(PropId::PITCH)).unwrap_or(0.0);
    let inherited = g.additive(node, PropId::PITCH);
    assert!((inherited - own + 50.0).abs() < 1e-3, "the playlist adds -50 cents: {inherited} over {own}");
    let pitch = rt.voice_mix(v).pitch_cents;
    assert!((pitch - inherited).abs() < 1e-3, "the voice plays at {pitch} cents, authored {inherited}");
}

/// h2amp-emp.md against the H2AMP kit and its own Wwise packages
/// (`<kit>/sound/pc`): Coagulation's `h2a_emp_device` and
/// `h2a_emp_device_red` open into `h2a_coag_emp_activate(_red).effect`,
/// both `run events in parallel`, two events (0 `activate`, 1 `burst`)
/// whose part 2 is the sound: `ca_coa_fx_emp_activate_blue` →
/// `ca_coa_fx_emp_detonate_blue` with the part flag `offset origin away
/// from geometry (lights)` (world space, `0x14020d460`), and
/// `ca_coa_fx_emp_activate_red` → `ca_coa_fx_emp_detonate_red` without it
/// (attached, `0x140208ed0`).
///
/// With 0.125 s updates the activation starts at initialization, the burst
/// at update 16 (its own 2.0 s delay; 2.25 s is the activation's end, not
/// the burst's onset) and the run ends at update 18; in one 2.5 s update the
/// burst is in update 1. A stop after update 0, 1, 2 or 15 leaves the
/// activation as the only request; after 16 or 17 both were issued. Each
/// request is posted to the Wwise runtime with the packages the Coagulation
/// mount demands (h2amp-mount.md step 3: `init`, then `testfull`,
/// `weapon_sync`, `ca`, `ca_h_coagulation`, `wargame_scenario`,
/// `wargame_dialogue`, `mp_global`): the activation plays, and the detonation
/// reaches the runtime only when the run was not stopped before the burst.
/// Whether a stop cuts an already-issued voice is not what the research
/// measured, so it is not asserted.
///
/// The 1/30 s and 1/60 s rows (burst on update 61 / 121) come from the
/// native single-precision clock summing 60 × 1/30 to 1.999999404 s; the
/// research says not to encode that extra tick, so those rows are left out.
#[test]
#[ignore = "needs the H2AMP kit with its Wwise packages; set BLAM_TEST_H2AEK"]
fn coagulation_emp_stop_before_the_burst_posts_no_detonation() {
    use blam_sim::effects::effects::definition::EffectDefinition;
    use blam_sim::effects::effects::times::EffectTimes;
    use blam_sim::sound::game_sound::effect_sounds;
    use blam_sim::sound::sound_definitions::{SoundDefinition, SoundParams};
    use blam_sim::sound::sound_media::wwise_short_id;
    use blam_sim::tag_files::TagKit;
    use blam_tags::game::GameId;
    use blam_tags::tag_file_backends::TagSource;

    const FRAMES_PER_MS: u64 = 48;
    /// Seconds.
    const UPDATE: f64 = 0.125;
    const DEVICE: &str = "levels\\sway\\ca_coagulation\\objects\\h2a_emp_device\\";
    let Some(tags_root) = blam_tags::test_kits::kit_tags("BLAM_TEST_H2AEK") else { return };
    let packages = tags_root.parent().unwrap_or(&tags_root).join("sound").join("pc");
    if !packages.is_dir() {
        blam_tags::test_kits::skip_missing("BLAM_TEST_H2AEK", &packages);
        return;
    }
    let definitions = blam_tags::test_kits::definitions_root();
    let source = TagSource::LooseFolder { root: tags_root, game: Some(GameId::Halo2Amp), definitions_root: definitions.clone() };
    let tags = TagKit::of_source(&source, &definitions).tags();
    let g = kit_graph(&packages, Some("english(us)"), demand(&["testfull", "weapon_sync", "ca", "ca_h_coagulation", "wargame_scenario", "wargame_dialogue", "mp_global"]));

    for (variant, activate, burst, world_space) in [
        ("h2a_coag_emp_activate", "ca_coa_fx_emp_activate_blue", "ca_coa_fx_emp_detonate_blue", true),
        ("h2a_coag_emp_activate_red", "ca_coa_fx_emp_activate_red", "ca_coa_fx_emp_detonate_red", false),
    ] {
        let path = format!("{DEVICE}{variant}");
        let effect = tags.runtime::<EffectDefinition>((b"effe", path.as_str()), &()).unwrap_or_else(|error| panic!("{path}: {error}"));
        assert!(effect.flags.parallel_events, "{variant}: `run events in parallel`");
        assert_eq!(effect.events.len(), 2, "{variant}: activate and burst");
        // Each event's sound (part 2), and its Wwise event.
        let (sounds, notes) = effect_sounds(&effect.tag, &tags);
        let mut wwise_events = Vec::new();
        for (event, name) in (0u16..).zip([activate, burst]) {
            let row = sounds.iter().find(|row| row.via.is_empty() && !row.looping && (row.event, row.part) == (event, 2)).unwrap_or_else(|| panic!("{variant} event {event}: part 2 is a sound ({notes:?})"));
            assert!(row.sound.path.to_ascii_lowercase().ends_with(name), "{variant} event {event}: `{}`, want `{name}`", row.sound.path);
            assert_eq!(row.world_space, world_space, "{variant} event {event}: world space is {world_space}");
            let sound = tags.runtime::<SoundDefinition>(&row.sound, &SoundParams::default()).unwrap_or_else(|error| panic!("{}: {error}", row.sound.path));
            wwise_events.push(sound.events.event.clone().filter(|e| !e.is_empty()).unwrap_or_else(|| panic!("{}: no Wwise event ({:?})", row.sound.path, sound.notes)));
        }

        // The update each event begins in, at the research's update sizes.
        let times = EffectTimes::of(&effect, 1);
        let onset = |event: usize, update: f64| {
            let begins = times.begins_at(event).unwrap_or_else(|| panic!("{variant} event {event} never begins"));
            (f64::from(begins) / update).ceil() as u64
        };
        assert_eq!((onset(0, UPDATE), onset(1, UPDATE)), (0, 16), "{variant}: 0.125 s updates");
        assert_eq!((onset(0, 2.5), onset(1, 2.5)), (0, 1), "{variant}: one 2.5 s update");
        assert!(!times.is_over(17.0 * UPDATE) && times.is_over(18.0 * UPDATE + 0.001), "{variant}: the run ends at update 18");

        // Stops, each posted to the runtime as the onsets come.
        for stop_after in [0u64, 1, 2, 15, 16, 17] {
            let mut rt = runtime(Arc::clone(&g));
            let mut out = Vec::new();
            let mut posted = Vec::new();
            for (event, (serial, name)) in (1u64..).zip(&wwise_events).enumerate() {
                let update = onset(event, UPDATE);
                if update > stop_after {
                    continue;
                }
                let now = update * 125 * FRAMES_PER_MS;
                rt.advance(now, &mut out);
                rt.post(rid(serial), emitter(1), wwise_short_id(name), name, None, now, &mut out);
                posted.push(rid(serial));
            }
            rt.advance(24 * 125 * FRAMES_PER_MS, &mut out);
            assert_eq!(posted.len(), if stop_after < 16 { 1 } else { 2 }, "{variant}: stopped after update {stop_after}");
            let started = starts(&out);
            for (playing, name) in posted.iter().zip(&wwise_events) {
                assert!(started.iter().any(|s| s.1 == *playing), "{variant}: `{name}` plays: {:#?}", rt.reports().collect::<Vec<_>>());
            }
            assert!(started.iter().all(|s| posted.contains(&s.1)), "{variant}: stopped after {stop_after}, nothing else reaches the runtime");
        }
    }
}
