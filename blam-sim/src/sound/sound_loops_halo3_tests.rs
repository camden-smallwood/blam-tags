//! The Halo 3 / ODST running-loop tracker rules
//! ([`super::loop_sound_tracked`], [`super::tracker_miss`],
//! [`super::running_sound_audible`], the playback controller
//! [`super::PlaybackController`] / [`super::SynchronizedSounds`], ODST's
//! class gate [`super::odst_class_admits`]).

use super::*;

#[test]
fn a_tracks_primary_sound_that_fails_its_tracker_stops_and_is_recreated() {
    // Ares sound_track_and_update: a loop-type sound's tracker miss stops it.
    assert_eq!(tracker_miss(LoopVoiceKind::TrackMain, false), TrackerMiss::StopAndRecreate);
}

#[test]
fn a_loops_impulse_that_fails_its_tracker_takes_the_inaudible_fade() {
    // An `_sound_impulse` keeps playing untracked into refresh_sounds' 2 s fade.
    assert_eq!(tracker_miss(LoopVoiceKind::TrackImpulse, false), TrackerMiss::InaudibleFade);
}

#[test]
fn the_tracker_tests_the_silence_distance_every_update() {
    let mut sound = SoundDefinition::empty("s", GameId::Halo3);
    sound.playback.envelope.dont_play = 2.0;
    // The listener walked inside the silence distance: the tracker fails.
    assert!(!loop_sound_tracked(GameId::Halo3, &sound, None, Some(1.0), Some((0.0, 10.0)), true, ClusterPath::Open, None));
    assert!(loop_sound_tracked(GameId::Halo3, &sound, None, Some(3.0), Some((0.0, 10.0)), true, ClusterPath::Open, None));
    // Beyond the maximum (the source's override) it fails too.
    assert!(!loop_sound_tracked(GameId::Halo3Odst, &sound, None, Some(10.5), Some((0.0, 10.0)), true, ClusterPath::Open, None));
}

#[test]
fn the_tracker_takes_the_cluster_test_even_for_a_never_obstruct_sound() {
    let mut sound = SoundDefinition::empty("s", GameId::Halo3);
    sound.flags.never_obstruct = true;
    // track_loop_track_sound tests the loop's source, which never_obstruct
    // does not mark: the cluster test applies.
    assert!(!loop_sound_tracked(GameId::Halo3, &sound, None, Some(5.0), Some((0.0, 10.0)), true, ClusterPath::Closed, None));
    assert!(!loop_sound_tracked(GameId::Halo3Odst, &sound, None, Some(5.0), Some((0.0, 10.0)), true, ClusterPath::Path(600.0), None));
    assert!(loop_sound_tracked(GameId::Halo3, &sound, None, Some(5.0), Some((0.0, 10.0)), true, ClusterPath::Path(400.0), None));
}

#[test]
fn the_inaudible_fade_test_has_no_silence_distance_and_spares_never_obstruct() {
    // refresh_sounds: source_audible_internal with silence zero.
    assert!(running_sound_audible(Some(0.0), 10.0, ClusterPath::Open, false));
    assert!(!running_sound_audible(Some(10.5), 10.0, ClusterPath::Open, false));
    // The cluster test, which never_obstruct (don't obstruct) skips.
    assert!(!running_sound_audible(Some(5.0), 10.0, ClusterPath::Closed, false));
    assert!(running_sound_audible(Some(5.0), 10.0, ClusterPath::Closed, true));
    assert!(!running_sound_audible(Some(5.0), 10.0, ClusterPath::Path(600.0), false));
    assert!(running_sound_audible(Some(5.0), 10.0, ClusterPath::Path(600.0), true));
}

#[test]
fn a_sound_the_tracker_keeps_also_passes_the_inaudible_fade_test() {
    // So a Halo 3 track's primary sound never reaches the 2 s fade.
    let mut sound = SoundDefinition::empty("s", GameId::Halo3);
    sound.playback.envelope.dont_play = 1.0;
    for never_obstruct in [false, true] {
        sound.flags.never_obstruct = never_obstruct;
        for distance in [0.5_f32, 1.0, 4.0, 9.99, 10.0, 10.01] {
            for cluster in [ClusterPath::Open, ClusterPath::Closed, ClusterPath::Path(100.0), ClusterPath::Path(600.0)] {
                if loop_sound_tracked(GameId::Halo3, &sound, None, Some(distance), Some((0.0, 10.0)), true, cluster, None) {
                    assert!(running_sound_audible(Some(distance), 10.0, cluster, never_obstruct), "{distance} {cluster:?} {never_obstruct}");
                }
            }
        }
    }
}

#[test]
fn an_impulse_whose_class_stops_when_attached_stops_instead_of_fading() {
    // Ares sound_track_and_update: `!stops_when_attached_to_object()` is
    // part of continue_playing; ODST 0x140335D70 the same (`& 0xA`, `& 0x800`).
    assert_eq!(tracker_miss(LoopVoiceKind::TrackImpulse, true), TrackerMiss::Stop);
    // A loop type stops and is recreated whatever its class.
    assert_eq!(tracker_miss(LoopVoiceKind::TrackMain, true), TrackerMiss::StopAndRecreate);
    assert!(stops_when_attached_to_object(true, false, false));
    assert!(stops_when_attached_to_object(false, true, false));
    assert!(stops_when_attached_to_object(false, false, true));
    assert!(!stops_when_attached_to_object(false, false, false));
    let mut class = SoundClass::unlimited(0, "c", 1.0, 10.0);
    assert!(!class_stops_when_attached_to_object(Some(&class)));
    class.stop_when_object_dies = true;
    assert!(class_stops_when_attached_to_object(Some(&class)));
    class.stop_when_object_dies = false;
    class.is_speech = true;
    assert!(class_stops_when_attached_to_object(Some(&class)));
    assert!(!class_stops_when_attached_to_object(None));
}

#[test]
fn a_class_with_stops_with_object_stops_an_attached_impulse() {
    // Ares sound_classes.inl:141: is_speech || stops_with_object ||
    // stop_when_object_dies; ODST 0x140335D70 internal flags `& 0xA`.
    let mut class = SoundClass::unlimited(0, "c", 1.0, 10.0);
    assert!(!class.stops_with_object);
    assert!(!class_stops_when_attached_to_object(Some(&class)));
    class.stops_with_object = true;
    assert!(class_stops_when_attached_to_object(Some(&class)));
}

#[test]
fn an_unlimited_class_has_an_open_odst_gate() {
    let class = SoundClass::unlimited(0, "c", 1.0, 10.0);
    assert_eq!(class.odst_gate, OdstClassGate::default());
    assert!(odst_class_admits(&class.odst_gate, true, None));
    assert!(odst_class_admits(&class.odst_gate, false, None));
}

#[test]
fn odsts_listener_acoustics_is_the_nearest_palettes_reverb_type() {
    // atlas_tag_test 0x1404B63B0 → 0x1406F5960: the first (nearest) palette's
    // row +20, the `reverb` `type` (outside 0, inside 1); NONE without one.
    let types = [Some(0u8), Some(1u8), None];
    let lookup = |p: u16| types.get(usize::from(p)).copied().flatten();
    assert_eq!(odst_listener_acoustics(Some(1), lookup), Some(1));
    assert_eq!(odst_listener_acoustics(Some(0), lookup), Some(0));
    assert_eq!(odst_listener_acoustics(Some(2), lookup), None);
    assert_eq!(odst_listener_acoustics(Some(9), lookup), None);
    assert_eq!(odst_listener_acoustics(None, lookup), None);
    // An `inside`-bound class is heard only from an `inside` palette.
    let inside = OdstClassGate { bind_inside: true, ..OdstClassGate::default() };
    assert!(odst_class_admits(&inside, true, odst_listener_acoustics(Some(1), lookup)));
    assert!(!odst_class_admits(&inside, true, odst_listener_acoustics(Some(0), lookup)));
}

#[test]
fn a_new_playback_controller_admits_and_one_that_never_synchronized_keeps_admitting() {
    let mut c = PlaybackController::new();
    assert!(c.tracker_admits());
    // First batch: one queued, one still waiting for a channel. Not yet
    // synchronized, but it never has been: the tracker passes.
    c.add_sound();
    c.add_sound();
    c.sound_ready();
    c.synch_playback();
    assert!(c.tracker_admits());
    // The second queues: the batch starts together.
    c.sound_ready();
    c.synch_playback();
    assert!(c.tracker_admits());
}

#[test]
fn a_resynchronizing_controller_fails_its_loops_trackers_until_the_batch_starts() {
    // looping_sound_manager.cpp:1980: `started_synchronized_sounds() ||
    // !ever_started_synchronized_sounds()`.
    let mut c = PlaybackController::new();
    c.add_sound();
    c.sound_ready();
    c.synch_playback();
    assert!(c.tracker_admits(), "started together once");
    // Two new track sounds; one queues, one waits: the update ends between
    // the queue and the start.
    c.add_sound();
    c.add_sound();
    c.sound_ready();
    c.synch_playback();
    assert!(!c.tracker_admits());
    // The waiting one is deleted unqueued (sound_delete / looping_sound_stop
    // call synchronized_sound_ready): nothing is left, the synch runs.
    c.sound_ready();
    c.synch_playback();
    assert!(c.tracker_admits());
    // A single new sound queued in its own update starts at that update's
    // end: the tracker never sees the gap.
    c.add_sound();
    c.sound_ready();
    c.synch_playback();
    assert!(c.tracker_admits());
}

#[test]
fn the_synchronized_sounds_count_each_request_once() {
    use crate::sound::sound_ids::WorldId;
    let id = |serial| RequestId { world: WorldId::default(), serial };
    let mut s = SynchronizedSounds::default();
    s.end_update(&[(id(1), true), (id(2), true)]);
    assert!(s.tracker_admits());
    // Track 2's sound is replaced: the new one is held without a channel,
    // track 3's queues.
    s.end_update(&[(id(1), true), (id(3), false), (id(4), true)]);
    assert!(!s.tracker_admits(), "a queued sound waits for an unqueued one");
    assert!(!loop_sound_tracked(GameId::Halo3, &SoundDefinition::empty("s", GameId::Halo3), None, Some(1.0), Some((0.0, 10.0)), true, ClusterPath::Open, Some(&s.controller)));
    // Still held next update: nothing changes.
    s.end_update(&[(id(1), true), (id(3), false), (id(4), true)]);
    assert!(!s.tracker_admits());
    // It gets its channel: queued, nothing left, the batch starts.
    s.end_update(&[(id(1), true), (id(3), true), (id(4), true)]);
    assert!(s.tracker_admits());
}

#[test]
fn the_tracker_fails_every_loop_sound_while_its_controller_waits() {
    let sound = SoundDefinition::empty("s", GameId::Halo3);
    let mut c = PlaybackController::new();
    c.add_sound();
    c.sound_ready();
    c.synch_playback();
    c.add_sound();
    c.add_sound();
    c.sound_ready();
    c.synch_playback();
    assert!(!loop_sound_tracked(GameId::Halo3, &sound, None, Some(1.0), Some((0.0, 10.0)), true, ClusterPath::Open, Some(&c)));
    assert!(!loop_sound_tracked(GameId::Halo3Odst, &sound, None, Some(1.0), Some((0.0, 10.0)), true, ClusterPath::Open, Some(&c)));
    // A loop without a controller is not affected.
    assert!(loop_sound_tracked(GameId::Halo3, &sound, None, Some(1.0), Some((0.0, 10.0)), true, ClusterPath::Open, None));
}

#[test]
fn a_loop_has_a_controller_when_it_synchronizes_tracks_or_playback_on_an_object() {
    assert!(has_playback_controller(false, true, false));
    assert!(has_playback_controller(false, true, true));
    assert!(has_playback_controller(true, false, true));
    assert!(!has_playback_controller(true, false, false));
    assert!(!has_playback_controller(false, false, true));
}

#[test]
fn odsts_class_gate_suppresses_by_spatialization_and_binds_to_acoustics() {
    // ODST 0x140337F00.
    let open = OdstClassGate::default();
    assert!(odst_class_admits(&open, true, None));
    assert!(odst_class_admits(&open, false, None));
    let first = OdstClassGate { suppress_first_person: true, ..OdstClassGate::default() };
    assert!(!odst_class_admits(&first, false, Some(0)));
    assert!(odst_class_admits(&first, true, Some(0)));
    let third = OdstClassGate { suppress_third_person: true, ..OdstClassGate::default() };
    assert!(!odst_class_admits(&third, true, Some(0)));
    assert!(odst_class_admits(&third, false, Some(0)));
    // 0x14055E800: a bound class needs a valid listener index whose bit is set.
    let inside = OdstClassGate { bind_inside: true, ..OdstClassGate::default() };
    assert!(odst_class_admits(&inside, true, Some(1)));
    assert!(!odst_class_admits(&inside, true, Some(0)));
    assert!(!odst_class_admits(&inside, true, None));
    let both = OdstClassGate { bind_outside: true, bind_inside: true, ..OdstClassGate::default() };
    assert!(odst_class_admits(&both, true, Some(0)) && odst_class_admits(&both, true, Some(1)));
}
