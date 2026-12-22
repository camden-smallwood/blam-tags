//! The world's use of [`crate::sound::sound_range_halo2`]: the Halo 2
//! record walk's connected-to-map gate on an owner's root, and the
//! inaudible fade of playing one-shots with the stop point taken from the
//! voice's own gain. Synthetic plans; no kit.

use std::sync::Arc;

use blam_tags::TagName;
use blam_tags::game::GameId;
use blam_tags::math::real_math::BoundingSphere;
use blam_tags_definitions::runtime::TagReference;

use super::*;
use crate::game::world_clock::{Tick, TickTime, WorldClock};
use crate::objects::object_functions::names::FunctionName;
use crate::objects::object_placement::{ObjectIndex, ObjectOrigin, ObjectType};
use crate::sound::object_sounds::ObjectSounds;
use crate::sound::looping_sound_definitions::{LoopFlags, LoopTrack, LoopingSoundDefinition};
use crate::sound::sound_commands::SoundOp;
use crate::sound::sound_definitions::{SkipFraction, SoundPermutation, SoundPitchRange};
use crate::sound::sound_media::MediaRef;
use crate::sound::sound_scene::{PlannedAttachment, PlannedOwner, SoundPlan, SourceOwner};

const GAME: GameId = GameId::Halo2;

fn sound(path: &str, maximum: f32) -> Arc<SoundDefinition> {
    let mut def = SoundDefinition::empty(path, GAME);
    let media = Arc::new(MediaRef::synthetic(&format!("{path}#0"), 4800, 1, 48_000, 440.0));
    let permutations = vec![SoundPermutation { name: "p0".to_owned(), skip: SkipFraction::Fixed(0.0), gain_db: 0.0, media: Some(media.id), next_piece: None, sample_count: Some(4800), language_sample_counts: Vec::new() }];
    def.media.push(media);
    def.pitch_ranges.push(SoundPitchRange {
        name: String::new(),
        natural_pitch: 0.0,
        bend_bounds: (0.0, 0.0),
        max_gain_pitch_bounds: (0.0, 0.0),
        playback_bend_bounds: (0.0, 0.0),
        actual_permutation_count: 1,
        permutations,
    });
    def.playback.minimum_distance = Some(1.0);
    def.playback.maximum_distance = Some(maximum);
    Arc::new(def)
}

fn looping() -> Arc<LoopingSoundDefinition> {
    Arc::new(LoopingSoundDefinition {
        path: "sound\\ac_loop".to_owned(),
        game: GAME,
        flags: LoopFlags::default(),
        music_time_s: 0.0,
        distance_bounds: (0.0, 0.0),
        sound_class: None,
        tracks: vec![LoopTrack { name: "track".to_owned(), r#loop: Some("sound\\ac_body".to_owned()), ..LoopTrack::default() }],
        details: Vec::new(),
        remastered: None,
        wwise: false,
        maximum_radius: 0.0,
        notes: Vec::new(),
    })
}

fn tag(path: &str) -> TagReference {
    TagReference { group: None, path: path.to_owned() }
}

fn add_sound(plan: &mut SoundPlan, sound: Arc<SoundDefinition>) {
    plan.sounds.insert(TagName::new(&sound.path), sound);
}

fn add_loop(plan: &mut SoundPlan, looping: Arc<LoopingSoundDefinition>) {
    plan.loops.insert(TagName::new(&looping.path), looping);
}

fn object(index: u32) -> SourceOwner {
    SourceOwner::Object(ObjectIndex(index))
}

fn attachment() -> PlannedAttachment {
    PlannedAttachment { ordinal: 0, looping: tag("sound\\ac_loop"), marker: None, primary: None, secondary: None }
}

/// Object `index` at `at`, placed by the scenario, with one loop.
fn owner(index: u32, at: [f32; 3]) -> PlannedOwner {
    PlannedOwner {
        owner: object(index),
        origin: Some(ObjectOrigin::Placed { created: index, placement: index }),
        kind: Some(ObjectType::Scenery),
        definition: Some(tag("sound\\ac")),
        parent: None,
        held: None,
        name: None,
        variant: None,
        model: None,
        transform: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, at[0], at[1], at[2]],
        markers: Vec::new(),
        functions: Vec::new(),
        attachments: vec![attachment()],
        sounds: Arc::new(ObjectSounds::default()),
        rtpcs: Vec::new(),
        sweeteners: Vec::new(),
        sound_scenery: None,
        effects: Vec::new(),
    }
}

/// [`owner`] made by a model variant of object `parent`.
fn child(index: u32, parent: u32, at: [f32; 3]) -> PlannedOwner {
    PlannedOwner { origin: Some(ObjectOrigin::VariantChild { element: 0 }), parent: Some(ObjectIndex(parent)), ..owner(index, at) }
}

/// [`owner`] 0 at the origin, its loop scaled by the function `power`.
fn powered_owner() -> PlannedOwner {
    let mut o = owner(0, [0.0; 3]);
    o.functions = vec![FunctionName::of("power")];
    o.attachments[0].primary = Some(0);
    o
}

/// Object 0 at the origin with `power` at `value` (NaN: off).
fn powered_pose(value: f32) -> OwnerPose {
    OwnerPose {
        owner: object(0),
        transform: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        sphere: BoundingSphere { center: [0.0; 3], radius: 0.0 },
        markers: Vec::new(),
        functions: vec![(0, value)],
        velocity: [0.0; 3],
        speed: None,
        device: None,
        scripted: false,
    }
}

fn world() -> SoundWorld {
    let mut plan = SoundPlan::empty(GAME);
    add_sound(&mut plan, sound("sound\\ac_body", 50.0));
    add_sound(&mut plan, sound("sound\\shot", 20.0));
    add_loop(&mut plan, looping());
    SoundWorld::new(WorldId { slot: 1, generation: 0 }, Arc::new(plan))
}

/// One game update (6 ticks) with the listener at `at`.
fn step(w: &mut SoundWorld, clock: &mut WorldClock, at: [f32; 3], owners: &[OwnerPose], skipped: &[SourceOwner]) -> SoundBatch {
    let events = StepEvents::default();
    let input = SoundStep {
        plan: w.plan.id,
        step: clock.advance_ticks(6),
        listener: ListenerState { position: at, ..ListenerState::default() },
        listener_teleported: true,
        listener_cluster: ListenerCluster::default(),
        owners,
        absent: &[],
        skipped,
        events: &events,
        colliders: None,
        rain: 0.0,
        raining: None,
        underwater: None,
    };
    w.advance(&input)
}

/// `0x451950` → `0x870390` (`object_is_connected_to_map` of the ultimate
/// parent, `0x86FB50`): a child's record is refreshed while its root is in
/// the world, skipped once the root is gone; a root itself is connected
/// while present.
#[test]
fn a_halo2_childs_loop_is_refreshed_only_while_its_root_is_connected() {
    let mut w = world();
    let root = w.create_owner(Arc::new(owner(0, [5.0, 0.0, 0.0])));
    let child = w.create_owner(Arc::new(child(1, 0, [5.0, 0.0, 0.0])));
    let l = looping();
    assert!(w.h2_attachment_refreshes(root, &attachment(), &l), "a present root is connected");
    assert!(w.h2_attachment_refreshes(child, &attachment(), &l), "the child follows its connected root");
    // Deleted.
    w.owners[root].present = false;
    w.positions.remove(&object(0));
    w.absent = vec![object(0)];
    assert!(!w.h2_attachment_refreshes(child, &attachment(), &l), "no root in the world: not connected, the record is skipped");
}

/// A root that makes no sound is no owner; it is in the world all the same,
/// so its child is connected.
#[test]
fn a_halo2_child_of_a_silent_object_is_refreshed() {
    let mut w = world();
    let child = w.create_owner(Arc::new(child(1, 7, [5.0, 0.0, 0.0])));
    assert!(w.h2_attachment_refreshes(child, &attachment(), &looping()));
}

/// A playing detached one-shot at the origin, with `gain_db` as its own
/// gain.
fn playing_shot(w: &mut SoundWorld, gain_db: f32, started: bool) -> RequestId {
    let id = w.requests.allocate();
    let role = w.role(w.environment_owner, ProducerKind::Attachment, 0, 0);
    let s = w.sound_for("sound\\shot").expect("the shot");
    let mut live = LiveRequest::new(RequestKind::Impulse { owner: None, marker: None }, role, s, None, [0.0; 3], false);
    live.started = started;
    live.source_gain_db = gain_db;
    w.live.insert(id, live);
    id
}

fn gains(batch: &SoundBatch, request: RequestId) -> Vec<(f32, f32, Option<FadeCurve>)> {
    batch.ops.iter().filter_map(|op| if let SoundOp::SetGain { request: r, gain_db, ramp_ms, curve } = op { (*r == request).then_some((*gain_db, *ramp_ms, *curve)) } else { None }).collect()
}

fn cancels(batch: &SoundBatch, request: RequestId) -> bool {
    batch.ops.iter().any(|op| matches!(op, SoundOp::Cancel { request: r, .. } if *r == request))
}

fn fades_at(w: &mut SoundWorld, tick: u64, listener: [f32; 3]) -> SoundBatch {
    w.now = TickTime::at(Tick(tick));
    w.listener.position = listener;
    let mut batch = w.batch();
    w.update_inaudible_fades(&mut batch);
    batch
}

/// `0x42D6A0` visits every playing sound: a one-shot whose listener leaves
/// its 20-unit maximum fades out over 2 s (linear), and fades back in over
/// 0.5 s when the listener returns before the floor.
#[test]
fn a_halo2_one_shot_out_of_range_fades_out_and_back_in() {
    let mut w = world();
    let shot = playing_shot(&mut w, 0.0, true);
    assert!(gains(&fades_at(&mut w, 0, [5.0, 0.0, 0.0]), shot).is_empty(), "in range: untouched");
    let out = fades_at(&mut w, 6, [50.0, 0.0, 0.0]);
    assert_eq!(gains(&out, shot), vec![(SILENT_DB, 2001.0, Some(FadeCurve::FloorLinear))]);
    let back = fades_at(&mut w, 12, [5.0, 0.0, 0.0]);
    assert_eq!(gains(&back, shot), vec![(0.0, 501.0, Some(FadeCurve::FloorLinear))]);
    assert!(!cancels(&back, shot));
}

/// A one-shot still waiting to play (its travel delay, its recording) is
/// not a playing sound: no fade.
#[test]
fn an_unstarted_one_shot_is_not_faded() {
    let mut w = world();
    let shot = playing_shot(&mut w, 0.0, false);
    assert!(gains(&fades_at(&mut w, 6, [50.0, 0.0, 0.0]), shot).is_empty());
}

/// `0x4342C0`: stopped once `sound gain + fade ≤ −64` while fading out. At
/// 0 dB that is the fade's end (2,001 ms: tick 121 at 60 Hz, not 120); at
/// −6 dB earlier (≈ 1,999.7 ms: tick 120).
#[test]
fn the_stop_point_follows_the_voices_own_gain() {
    for (gain, stop_tick) in [(0.0f32, 121u64), (-6.0, 120)] {
        let mut w = world();
        let shot = playing_shot(&mut w, gain, true);
        let _ = fades_at(&mut w, 0, [50.0, 0.0, 0.0]);
        assert!(!cancels(&fades_at(&mut w, stop_tick - 1, [50.0, 0.0, 0.0]), shot), "{gain} dB: still fading at tick {}", stop_tick - 1);
        let stop = fades_at(&mut w, stop_tick, [50.0, 0.0, 0.0]);
        assert!(cancels(&stop, shot), "{gain} dB: stopped at tick {stop_tick}: {:?}", stop.ops);
        assert!(w.live.get(&shot).is_some_and(|r| r.retired), "{gain} dB: retired, waiting for its end");
    }
}

/// A one-shot louder than unity never reaches −64 dB: it holds at the
/// floor and is not stopped by the fade.
#[test]
fn a_louder_than_unity_one_shot_is_not_stopped_by_the_fade() {
    let mut w = world();
    let shot = playing_shot(&mut w, 3.0, true);
    let _ = fades_at(&mut w, 0, [50.0, 0.0, 0.0]);
    assert!(!cancels(&fades_at(&mut w, 600, [50.0, 0.0, 0.0]), shot));
}

/// `0x4342C0` adds `sound +32` to the fade, and sound creation
/// (`0x42FBA0`) copies the request's source there from `+24`: `+32` is the
/// source's gain (`s_sound_source +8`), the producer's, not the
/// permutation's gain or the random draw (those sum into `+156`). A
/// one-shot whose permutation is at −6 dB, started with a producer gain
/// of −3 dB, keeps −3 dB as its source gain.
#[test]
fn a_halo2_one_shots_source_gain_is_the_producers_not_its_permutations() {
    let mut plan = SoundPlan::empty(GAME);
    let mut quiet = (*sound("sound\\quiet", 20.0)).clone();
    quiet.pitch_ranges[0].permutations[0].gain_db = -6.0;
    add_sound(&mut plan, Arc::new(quiet));
    let mut w = SoundWorld::new(WorldId { slot: 1, generation: 0 }, Arc::new(plan));
    let o = w.create_owner(Arc::new(owner(0, [5.0, 0.0, 0.0])));
    w.listener.position = [0.0; 3];
    let role = w.role(w.owners[o].id, ProducerKind::Attachment, 9, 0);
    let mut batch = w.batch();
    let id = w.impulse_from(o, "sound\\quiet", None, TickTime::at(Tick(0)), role, -3.0, ImpulseSource::default(), &mut batch).expect("the one-shot starts");
    let gain = w.live.get(&id).map(|r| r.source_gain_db).or_else(|| w.held.iter().find(|h| h.request == id).map(|h| h.live.source_gain_db));
    assert_eq!(gain, Some(-3.0), "the producer's gain, not the permutation's −6 dB");
}

/// The same with no producer gain: the source gain is 0 dB whatever the
/// permutation's (`0x457C20` writes 0 to the source's gain), so the
/// inaudible fade stops it at the fade's end (tick 121), not earlier.
#[test]
fn a_halo2_quiet_permutation_does_not_move_the_stop_point() {
    let mut plan = SoundPlan::empty(GAME);
    let mut quiet = (*sound("sound\\quiet", 20.0)).clone();
    quiet.pitch_ranges[0].permutations[0].gain_db = -6.0;
    add_sound(&mut plan, Arc::new(quiet));
    let mut w = SoundWorld::new(WorldId { slot: 1, generation: 0 }, Arc::new(plan));
    let o = w.create_owner(Arc::new(owner(0, [5.0, 0.0, 0.0])));
    w.listener.position = [0.0; 3];
    let role = w.role(w.owners[o].id, ProducerKind::Attachment, 9, 0);
    let mut batch = w.batch();
    let id = w.impulse_from(o, "sound\\quiet", None, TickTime::at(Tick(0)), role, 0.0, ImpulseSource::default(), &mut batch).expect("the one-shot starts");
    let r = w.live.get_mut(&id).expect("started at once: its recording is ready");
    r.started = true;
    let _ = fades_at(&mut w, 0, [50.0, 0.0, 0.0]);
    assert!(!cancels(&fades_at(&mut w, 120, [50.0, 0.0, 0.0]), id), "a −6 dB permutation does not stop it early");
    assert!(cancels(&fades_at(&mut w, 121, [50.0, 0.0, 0.0]), id), "stopped at the fade's end");
}

/// The source gain a loop's sounds carry into the inaudible fade's stop
/// test ([`loop_sound_source_gain_db`]). Halo 2: 0 for a track and a
/// detail alike (`0x44FBC0`: 0 for record types 1–3, a type-0 record's
/// `+24` created at 0 by `0x44F8D0`; `0x4F1440` copies the loop's source
/// into a detail unchanged), whatever gain the start carries (a track's
/// gain or the edition mute is the sound's own gain, not its source's).
#[test]
fn a_halo2_loops_sounds_have_a_source_gain_of_zero() {
    assert_eq!(loop_sound_source_gain_db(GameId::Halo2, false, -6.0), 0.0, "a track: its track gain is not the source's");
    assert_eq!(loop_sound_source_gain_db(GameId::Halo2, false, SILENT_DB), 0.0, "the edition mute is not the source's");
    assert_eq!(loop_sound_source_gain_db(GameId::Halo2, true, -6.0), 0.0, "a detail copies the loop's source unchanged (0x4F1440)");
}

/// Halo 3 / ODST: a track sound copies the loop's source (0 dB for an
/// object's loop: `get_additional_gain_db` is `k_maximum_sound_gain_db`
/// unless unattached; Ares `looping_sound_manager.cpp:1836`), and a
/// detail adds its own gain to it (Ares `looping_sound_manager.cpp:2222`;
/// ODST `0x1405700A0`). A −12 dB detail therefore stops early in its
/// inaudible fade; a track at −12 dB track gain does not.
#[test]
fn a_halo3_detail_carries_its_gain_into_its_source_and_a_track_does_not() {
    for game in [GameId::Halo3, GameId::Halo3Odst] {
        assert_eq!(loop_sound_source_gain_db(game, false, -12.0), 0.0, "{game:?}: a track's gain is `sound->gain_db`, not the source's");
        assert_eq!(loop_sound_source_gain_db(game, true, -12.0), -12.0, "{game:?}: the detail's gain is added to the loop's source");
        assert_eq!(loop_sound_source_gain_db(game, true, 0.0), 0.0);
        let early = crate::sound::sound_range_halo2::inaudible_floor_offset_ms(loop_sound_source_gain_db(game, true, -12.0)).expect("reaches the floor");
        let full = crate::sound::sound_range_halo2::inaudible_floor_offset_ms(loop_sound_source_gain_db(game, false, -12.0)).expect("reaches the floor");
        assert!(early < full, "{game:?}: the quieter detail source stops before the fade's end ({early} vs {full})");
    }
    assert_eq!(loop_sound_source_gain_db(GameId::HaloReach, true, -12.0), 0.0, "no inaudible fade on Reach");
}

/// A world of one owner at the origin whose attachment's loop has an `in`
/// (`sound\\intro`) and a 50-unit body, scaled by the function `power`.
fn powered_world() -> (SoundWorld, WorldClock) {
    powered_world_for(GAME)
}

/// One game update (6 ticks) with the listener at `at`, posing `power`
/// when given (a non-finite value withdraws it: inactive).
fn powered_step(w: &mut SoundWorld, clock: &mut WorldClock, at: [f32; 3], power: Option<f32>) -> SoundBatch {
    let poses: Vec<OwnerPose> = power.map(powered_pose).into_iter().collect();
    step(w, clock, at, &poses, &[])
}

/// The first piece kinds of the voices a batch starts.
fn first_pieces(batch: &SoundBatch) -> Vec<crate::sound::sound_commands::PieceKind> {
    batch.ops.iter().filter_map(|op| if let SoundOp::Start { pieces, .. } = op { pieces.first().map(|p| p.kind) } else { None }).collect()
}

/// `sound_range_halo2` §4 through the world: a record that ran and went
/// out of range keeps `+2` (0/1) and returns under the loop command (no
/// `in`); one that also went inactive while out of range (`0x100` cleared
/// by the range failure, so `0x457FB0` sets 3) returns as a start, its
/// `in` played, though its loop was running when it left.
#[test]
fn a_halo2_record_that_went_inactive_out_of_range_returns_with_its_in() {
    use crate::sound::sound_commands::PieceKind;
    for went_inactive in [false, true] {
        let (mut w, mut clock) = powered_world();
        let first = first_pieces(&powered_step(&mut w, &mut clock, [5.0, 0.0, 0.0], Some(1.0)));
        assert_eq!(first, vec![PieceKind::In], "a new record starts with `in`");
        powered_step(&mut w, &mut clock, [200.0, 0.0, 0.0], None);
        assert_eq!(w.owners[0].out_of_range.get(&0), Some(&true), "it ran and left");
        if went_inactive {
            powered_step(&mut w, &mut clock, [200.0, 0.0, 0.0], Some(f32::NAN));
            assert_eq!(w.owners[0].h2_records.attachments.get(&0).map(|s| s.state), Some(3), "inactive with 0x100 clear: +2 = 3");
            powered_step(&mut w, &mut clock, [200.0, 0.0, 0.0], Some(1.0));
        }
        let back = first_pieces(&powered_step(&mut w, &mut clock, [5.0, 0.0, 0.0], None));
        assert_eq!(back.len(), 1, "went inactive: {went_inactive}");
        if went_inactive {
            assert_eq!(back[0], PieceKind::In, "a record at 3 returns as a start");
        } else {
            assert_eq!(back[0], PieceKind::Loop, "a record at 0/1 returns under the loop command");
        }
    }
}

/// A record inactive when its listener returns stays at 3 and its loop
/// waits on its activity gate; when it is active again it starts with `in`.
#[test]
fn a_halo2_record_inactive_on_return_starts_with_its_in_when_active() {
    use crate::sound::sound_commands::PieceKind;
    let (mut w, mut clock) = powered_world();
    powered_step(&mut w, &mut clock, [5.0, 0.0, 0.0], Some(1.0));
    powered_step(&mut w, &mut clock, [200.0, 0.0, 0.0], None);
    powered_step(&mut w, &mut clock, [200.0, 0.0, 0.0], Some(f32::NAN));
    assert!(first_pieces(&powered_step(&mut w, &mut clock, [5.0, 0.0, 0.0], None)).is_empty(), "inactive: its loop waits");
    let on = first_pieces(&powered_step(&mut w, &mut clock, [5.0, 0.0, 0.0], Some(1.0)));
    assert_eq!(on, vec![PieceKind::In]);
}

/// [`powered_world`] on `game`.
fn powered_world_for(game: GameId) -> (SoundWorld, WorldClock) {
    let on = |path: &str| {
        let mut d = (*sound(path, 50.0)).clone();
        d.game = game;
        Arc::new(d)
    };
    let mut plan = SoundPlan::empty(game);
    add_sound(&mut plan, on("sound\\ac_body"));
    add_sound(&mut plan, on("sound\\intro"));
    let mut l = (*looping()).clone();
    l.game = game;
    l.tracks[0].r#in = Some("sound\\intro".to_owned());
    add_loop(&mut plan, Arc::new(l));
    plan.owners = vec![Arc::new(powered_owner())];
    (SoundWorld::new(WorldId { slot: 1, generation: 0 }, Arc::new(plan)), WorldClock::new(60.0))
}

/// Whether owner 0's attachment 0 has a running (started, not stopping)
/// loop slot, and whether it has one stopping.
fn attachment_slots(w: &SoundWorld) -> (bool, bool) {
    let own = w.owners[0].loops.iter().flatten().filter(|l| l.producer == ProducerKind::Attachment && l.ordinal == 0 && l.effect.is_none());
    let (mut running, mut stopping) = (false, false);
    for l in own {
        if l.stopping {
            stopping = true;
        } else if l.waiting.is_none() {
            running = true;
        }
    }
    (running, stopping)
}

/// `sound_range_halo2` §4 "The stop refresh" through the world: a running
/// loop whose record goes inactive while the listener is within range
/// takes `0x4F3B30` state 2, its definition's stop (`0x457FB0` passes a
/// forced-stop time of 0 for an attachment's record), not a silent run
/// at scale 0; the record holds 2 while the loop plays out, and its
/// return, active again, is a start with `in`.
#[test]
fn a_halo2_running_loop_whose_record_goes_inactive_in_range_stops_and_returns_with_its_in() {
    use crate::sound::sound_commands::PieceKind;
    let (mut w, mut clock) = powered_world();
    assert_eq!(first_pieces(&powered_step(&mut w, &mut clock, [5.0, 0.0, 0.0], Some(1.0))), vec![PieceKind::In]);
    assert_eq!(attachment_slots(&w), (true, false));
    powered_step(&mut w, &mut clock, [5.0, 0.0, 0.0], Some(f32::NAN));
    assert!(!attachment_slots(&w).0, "the running loop took its stop");
    assert!(w.owners[0].activity_stopped.contains(&0));
    let s = w.owners[0].h2_records.attachments[&0];
    assert!(s.refreshed && matches!(s.state, 2 | 3), "the stop refresh: +2 = 2 (loop live) or 3 (drained), 0x100 set: {s:?}");
    // Still inactive: the stop refresh repeats and creates nothing.
    assert!(first_pieces(&powered_step(&mut w, &mut clock, [5.0, 0.0, 0.0], None)).is_empty());
    let back = first_pieces(&powered_step(&mut w, &mut clock, [5.0, 0.0, 0.0], Some(1.0)));
    assert_eq!(back, vec![PieceKind::In], "active again: a start, `in` played");
    assert!(!w.owners[0].activity_stopped.contains(&0));
}

/// Reach (`reach_tag_test` `0x1401fb550`: the inactive branch's stop
/// refresh, `0x140273020(…, 2, …)`; reach-expiry.md) and Halo 3 / ODST
/// (Ares `game_sound.cpp:4296–4325`, `_looping_sound_refresh_stop`; ODST
/// `0x1404BBE70`): the same stop of a running loop whose activity is
/// withdrawn in range, and a start with `in` when it is active again.
#[test]
fn reach_halo3_and_odst_stop_a_running_loop_whose_activity_is_withdrawn_and_restart_it_with_in() {
    use crate::sound::sound_commands::PieceKind;
    for game in [GameId::HaloReach, GameId::Halo3, GameId::Halo3Odst] {
        let (mut w, mut clock) = powered_world_for(game);
        assert_eq!(first_pieces(&powered_step(&mut w, &mut clock, [5.0, 0.0, 0.0], Some(1.0))), vec![PieceKind::In], "{game:?}");
        powered_step(&mut w, &mut clock, [5.0, 0.0, 0.0], Some(f32::NAN));
        assert!(!attachment_slots(&w).0, "{game:?}: the running loop took its stop");
        assert!(w.owners[0].activity_stopped.contains(&0), "{game:?}");
        assert!(first_pieces(&powered_step(&mut w, &mut clock, [5.0, 0.0, 0.0], None)).is_empty(), "{game:?}: still inactive");
        let back = first_pieces(&powered_step(&mut w, &mut clock, [5.0, 0.0, 0.0], Some(1.0)));
        assert_eq!(back, vec![PieceKind::In], "{game:?}: a start, `in` played");
    }
}

/// Reach / Halo 3 / ODST: a loop that was running when it went out of
/// range and then went inactive there falls to "not running" (Reach:
/// inactive with `0x200` clear → `+2 = 3`; Halo 3: inactive and not
/// audible last frame → `inactive`), so its return is a start, not the
/// re-entry continue.
#[test]
fn reach_and_halo3_a_loop_that_went_inactive_out_of_range_returns_as_a_start() {
    for game in [GameId::HaloReach, GameId::Halo3] {
        let (mut w, mut clock) = powered_world_for(game);
        powered_step(&mut w, &mut clock, [5.0, 0.0, 0.0], Some(1.0));
        powered_step(&mut w, &mut clock, [200.0, 0.0, 0.0], None);
        assert_eq!(w.owners[0].out_of_range.get(&0), Some(&true), "{game:?}: it ran and left");
        powered_step(&mut w, &mut clock, [200.0, 0.0, 0.0], Some(f32::NAN));
        assert_eq!(w.owners[0].out_of_range.get(&0), Some(&false), "{game:?}: inactive out of range: not running");
    }
}

/// A world of `count` owners on one `combine all 3d playback` loop, each
/// at `(5, 0, 0)` with the listener at the origin, their records created.
fn combined_world(count: u32) -> SoundWorld {
    let mut plan = SoundPlan::empty(GAME);
    add_sound(&mut plan, sound("sound\\ac_body", 50.0));
    let mut l = (*looping()).clone();
    l.flags.combine_all_3d_playback = true;
    add_loop(&mut plan, Arc::new(l));
    let mut w = SoundWorld::new(WorldId { slot: 1, generation: 0 }, Arc::new(plan));
    for i in 0..count {
        let index = w.create_owner(Arc::new(owner(i, [5.0, 0.0, 0.0])));
        w.h2_create_attachment_records(index);
    }
    w
}

/// `datum_new` (Ares `data.cpp:374`): a new record takes the lowest free
/// pool index, so the pool order is creation order with a freed index
/// reused by the next record made.
#[test]
fn halo2_records_take_the_lowest_free_pool_index() {
    let mut w = combined_world(2);
    assert_eq!(w.owners[0].h2_records.pool.get(&0), Some(&0));
    assert_eq!(w.owners[1].h2_records.pool.get(&0), Some(&1));
    w.owners[0].present = false;
    let third = w.create_owner(Arc::new(owner(9, [5.0, 0.0, 0.0])));
    w.h2_create_attachment_records(third);
    assert_eq!(w.owners[third].h2_records.pool.get(&0), Some(&0), "the freed index is reused");
}

/// `0x4F3B30` keys a `combine all 3d playback` loop by its definition and
/// creates it on the first state-0/1 refresh of the walk, which
/// `0x451950` makes in pool order: that record's state decides `in`
/// (start) or the loop command (continue), whatever the owners' order.
#[test]
fn a_halo2_shared_loop_returns_by_the_first_record_in_pool_order() {
    use crate::sound::sound_range_halo2::H2RecordState;
    let l = {
        let mut l = (*looping()).clone();
        l.flags.combine_all_3d_playback = true;
        l
    };
    for (first_is_continuing, expected) in [(false, false), (true, true)] {
        let mut w = combined_world(2);
        // Owner 0's record never ran (3: a start); owner 1's ran (1: a
        // continue).
        w.owners[0].h2_records.attachments.insert(0, H2RecordState::NEW);
        w.owners[1].h2_records.attachments.insert(0, H2RecordState { state: 1, refreshed: true });
        // The pool order puts owner 1 first when its continue is to decide.
        let (p0, p1) = if first_is_continuing { (5, 2) } else { (2, 5) };
        w.owners[0].h2_records.pool.insert(0, p0);
        w.owners[1].h2_records.pool.insert(0, p1);
        assert_eq!(w.h2_shared_return_continues(&l), Some(expected), "pool-first continuing: {first_is_continuing}");
    }
}

/// One Halo CE step with power `power` on owner 0; `skipped`: the host's
/// walk skipped the owner this update.
fn ce_step(w: &mut SoundWorld, clock: &mut WorldClock, power: Option<f32>, skipped: bool) -> SoundBatch {
    let poses: Vec<OwnerPose> = power.map(powered_pose).into_iter().collect();
    let host = [object(0)];
    let skip = if skipped { &host[..] } else { &[] };
    step(w, clock, [5.0, 0.0, 0.0], &poses, skip)
}

/// Halo CE (`haloce_mcc_tag_test` `0x87B0C0` → `0x884620`): a running
/// loop whose record goes inactive while the walk reaches it takes the
/// stop refresh (state 2, forced fade 0 for an attachment's record, `+3 =
/// 0` from `0x879C00`): its definition's stop; repeated, nothing more; the
/// next active refresh (`+2` 1 or 2, walked last update) is a start with
/// its `start`.
#[test]
fn halo_ce_stops_a_running_loop_whose_record_goes_inactive_and_restarts_it_with_its_start() {
    use crate::sound::sound_commands::PieceKind;
    let (mut w, mut clock) = powered_world_for(GameId::HaloCe);
    assert_eq!(first_pieces(&ce_step(&mut w, &mut clock, Some(1.0), false)), vec![PieceKind::In], "a new record (+2 = 2, stamp NONE) starts");
    assert_eq!(attachment_slots(&w), (true, false));
    ce_step(&mut w, &mut clock, Some(f32::NAN), false);
    assert!(!attachment_slots(&w).0, "the running loop took its stop");
    assert!(w.owners[0].activity_stopped.contains(&0));
    assert!(recorded_details(&w).iter().any(|d| d.contains("0x87B0C0")), "{:?}", recorded_details(&w));
    assert!(first_pieces(&ce_step(&mut w, &mut clock, None, false)).is_empty(), "still inactive: nothing created");
    let back = first_pieces(&ce_step(&mut w, &mut clock, Some(1.0), false));
    assert_eq!(back, vec![PieceKind::In], "active again and walked: a start, `start` played");
    assert!(!w.owners[0].activity_stopped.contains(&0));
}

/// Halo CE: the output's active flag decides, not its value: an output at 0
/// keeps the loop, an inactive one stops it until it is active again.
#[test]
fn halo_ce_a_loop_follows_its_outputs_active_flag_not_its_value() {
    let (mut world, mut clock) = powered_world_for(GameId::HaloCe);
    assert_eq!(first_pieces(&ce_step(&mut world, &mut clock, Some(0.0), false)).len(), 1);
    ce_step(&mut world, &mut clock, Some(f32::NAN), false);
    assert!(!attachment_slots(&world).0);
    assert!(first_pieces(&ce_step(&mut world, &mut clock, None, false)).is_empty());
    assert_eq!(first_pieces(&ce_step(&mut world, &mut clock, Some(0.0), false)).len(), 1);
}

/// Halo CE: a record the walk skipped is not refreshed (its `+16` stamp
/// goes stale), so it takes no stop while skipped, and its next active
/// refresh is the loop command (`0x87B0C0`: refresh state 1 when not
/// walked last update): no `start`, the `loop` fading in over 2.0 s
/// (`0x884620`: `0x885EB0(0, 2.0, sound, NONE)`).
#[test]
fn halo_ce_a_record_returning_from_a_missed_walk_takes_the_loop_command() {
    use crate::sound::sound_commands::PieceKind;
    let (mut w, mut clock) = powered_world_for(GameId::HaloCe);
    ce_step(&mut w, &mut clock, Some(1.0), false);
    ce_step(&mut w, &mut clock, Some(f32::NAN), false);
    assert!(w.owners[0].activity_stopped.contains(&0));
    // Skipped: not walked, nothing starts though the record is active.
    assert!(first_pieces(&ce_step(&mut w, &mut clock, Some(1.0), true)).is_empty());
    assert_eq!(w.owners[0].out_of_range.get(&0), Some(&false), "the stamp went stale");
    let batch = ce_step(&mut w, &mut clock, Some(1.0), false);
    let started: Vec<(PieceKind, f32)> = batch.ops.iter().filter_map(|op| if let SoundOp::Start { pieces, .. } = op { pieces.first().map(|p| (p.kind, p.fade_in_ms)) } else { None }).collect();
    assert_eq!(started, vec![(PieceKind::Loop, crate::sound::looping_sound_manager::HALO1_LOOP_COMMAND_FADE_IN_MS)]);
    // A running loop whose record goes inactive while skipped takes no
    // stop refresh, but its loop is not refreshed either: the loop update
    // deletes it (`0x881F60`) and its sounds are cut with no fade
    // (`0x8829A0` → `0x886030`). Inactive on its return (`+2 = 2`):
    // nothing; active and walked again: a start, `start` played.
    let (mut w, mut clock) = powered_world_for(GameId::HaloCe);
    let first = ce_step(&mut w, &mut clock, Some(1.0), false);
    let body = first.ops.iter().find_map(|op| if let SoundOp::Start { request, .. } = op { Some(*request) } else { None }).expect("the loop's voice");
    let cut = ce_step(&mut w, &mut clock, Some(f32::NAN), true);
    assert!(cut.ops.iter().any(|op| matches!(op, SoundOp::Cancel { request, fade_ms } if *request == body && *fade_ms == 0.0)), "skipped: the loop is deleted, cut with no fade: {:?}", cut.ops);
    assert!(!attachment_slots(&w).0);
    assert!(recorded_details(&w).iter().any(|d| d.contains("0x881F60")), "{:?}", recorded_details(&w));
    assert!(first_pieces(&ce_step(&mut w, &mut clock, Some(f32::NAN), false)).is_empty(), "inactive on its return: nothing");
    assert!(first_pieces(&ce_step(&mut w, &mut clock, Some(f32::NAN), false)).is_empty());
    assert_eq!(first_pieces(&ce_step(&mut w, &mut clock, Some(1.0), false)), vec![PieceKind::In], "active, walked last update: a start");
}

/// Halo CE: a running loop whose record the walk skips while active is
/// deleted (its parity stale at `0x881F60`, its sounds cut by `0x886030`),
/// and the record's next refresh, active but not walked last update, is
/// the loop command: a new loop, no `start`, the `loop` fading in over
/// 2.0 s.
#[test]
fn halo_ce_a_skipped_records_loop_is_deleted_and_returns_under_the_loop_command() {
    use crate::sound::sound_commands::PieceKind;
    let (mut w, mut clock) = powered_world_for(GameId::HaloCe);
    let first = ce_step(&mut w, &mut clock, Some(1.0), false);
    let body = first.ops.iter().find_map(|op| if let SoundOp::Start { request, .. } = op { Some(*request) } else { None }).expect("the loop's voice");
    let cut = ce_step(&mut w, &mut clock, Some(1.0), true);
    assert!(cancels(&cut, body), "{:?}", cut.ops);
    assert!(first_pieces(&cut).is_empty(), "nothing new while skipped");
    assert!(!attachment_slots(&w).0);
    let back = ce_step(&mut w, &mut clock, Some(1.0), false);
    let started: Vec<(PieceKind, f32)> = back.ops.iter().filter_map(|op| if let SoundOp::Start { pieces, .. } = op { pieces.first().map(|p| (p.kind, p.fade_in_ms)) } else { None }).collect();
    assert_eq!(started, vec![(PieceKind::Loop, crate::sound::looping_sound_manager::HALO1_LOOP_COMMAND_FADE_IN_MS)]);
    assert!(!back.ops.iter().any(|op| matches!(op, SoundOp::Start { request, .. } if *request == body)), "a new loop, not the old voice");
}

fn recorded_details(w: &SoundWorld) -> Vec<String> {
    w.snapshot().recent.into_iter().map(|o| o.detail).collect()
}

/// A Halo 2 world of `count` owners at `(5, 0, 0)` sharing one `combine
/// all 3d playback` loop whose track has an `in`, placed by the plan (so
/// the world makes their records and starts them).
fn shared_intro_world(count: u32) -> (SoundWorld, WorldClock) {
    let mut plan = SoundPlan::empty(GAME);
    add_sound(&mut plan, sound("sound\\ac_body", 50.0));
    add_sound(&mut plan, sound("sound\\intro", 50.0));
    let mut l = (*looping()).clone();
    l.flags.combine_all_3d_playback = true;
    l.tracks[0].r#in = Some("sound\\intro".to_owned());
    add_loop(&mut plan, Arc::new(l));
    plan.owners = (0..count).map(|i| Arc::new(owner(i, [5.0, 0.0, 0.0]))).collect();
    (SoundWorld::new(WorldId { slot: 1, generation: 0 }, Arc::new(plan)), WorldClock::new(60.0))
}

/// `halo2_tag_test` `0x4F3B30` under refresh state 0 finds the shared loop
/// running (keyed by the definition) and still plays each track's `in`
/// (`!refresh_state && track +32 != NONE`): every new record joining a
/// running `combine all 3d playback` loop adds one `in`; the body is not
/// started again.
#[test]
fn halo2_each_new_record_of_a_running_shared_loop_replays_its_in() {
    use crate::sound::sound_commands::PieceKind;
    for count in [1u32, 2, 3] {
        let (mut w, mut clock) = shared_intro_world(count);
        let first = first_pieces(&powered_step(&mut w, &mut clock, [0.0; 3], None));
        assert_eq!(first.iter().filter(|k| **k == PieceKind::In).count(), count as usize, "{count} records: one `in` each: {first:?}");
        let hosts = w.owners.iter().flat_map(|o| o.loops.iter().flatten()).filter(|l| l.combined == Combined::Host).count();
        assert_eq!(hosts, 1, "one shared loop");
    }
}

/// Effect records (`0x44F760`) and background records (`0x451D10`) take
/// their pool indices through the same allocator as attachment records
/// (`datum_new`: the lowest free index), so the pool order is creation
/// order across record kinds, freed indices reused.
#[test]
fn halo2_effect_and_background_records_share_the_pool_in_creation_order() {
    let mut w = combined_world(1);
    assert_eq!(w.owners[0].h2_records.pool.get(&0), Some(&0), "the attachment record");
    let effect = EffectSlot { instance: 1, slot: 0, event: u16::MAX };
    let mut batch = SoundBatch::default();
    w.start_effect_loop(0, effect, "sound\\ac_loop", None, &mut batch);
    let family = (0u32, effect);
    assert_eq!(w.owners[0].h2_records.effect_pool.get(&family).map(|v| v.iter().map(|(_, n)| *n).collect::<Vec<_>>()), Some(vec![1]), "the effect record next");
    let l = w.plan.loops.get(&TagName::new("sound\\ac_loop")).cloned().expect("the loop");
    w.h2_allocate_background_record_slots(40, &l);
    assert_eq!(w.environment.h2_background_pool.get(&40), Some(&2), "the background record next");
    let second = w.create_owner(Arc::new(owner(1, [5.0, 0.0, 0.0])));
    w.h2_create_attachment_records(second);
    assert_eq!(w.owners[second].h2_records.pool.get(&0), Some(&3));
    // The effect's loop stops: its record goes with it, index 1 is free.
    for l in w.owners[0].loops.iter_mut().flatten() {
        if l.effect.is_some() {
            l.stopping = true;
        }
    }
    let third = w.create_owner(Arc::new(owner(2, [5.0, 0.0, 0.0])));
    w.h2_create_attachment_records(third);
    assert_eq!(w.owners[third].h2_records.pool.get(&0), Some(&1), "the freed effect index is reused");
    assert!(w.owners[0].h2_records.effect_pool.is_empty(), "the dead family is forgotten");
    // The background handle stops: index 2 is free.
    w.h2_free_background_record_slots(40);
    let fourth = w.create_owner(Arc::new(owner(3, [5.0, 0.0, 0.0])));
    w.h2_create_attachment_records(fourth);
    assert_eq!(w.owners[fourth].h2_records.pool.get(&0), Some(&2), "the freed background index is reused");
}

/// A held effect record of a `combine all 3d playback` definition is a
/// candidate of the walk's pool order too: when it comes first its state
/// decides (never ran: a start, `in`), else the attachment record's.
#[test]
fn a_halo2_shared_loop_return_counts_held_effect_records_in_pool_order() {
    use crate::sound::sound_range_halo2::H2RecordState;
    let l = w_loop();
    for (effect_first, expected) in [(true, false), (false, true)] {
        let mut w = combined_world(1);
        // The attachment record ran: a continue.
        w.owners[0].h2_records.attachments.insert(0, H2RecordState { state: 1, refreshed: true });
        let effect = EffectSlot { instance: 2, slot: 1, event: u16::MAX };
        let mut batch = SoundBatch::default();
        w.start_effect_loop(0, effect, "sound\\ac_loop", None, &mut batch);
        for s in w.owners[0].loops.iter_mut().flatten() {
            if s.effect == Some(effect) {
                s.waiting = Some(SilenceReason::Retired);
            }
        }
        let family = (1u32, effect);
        let (attachment_index, effect_index) = if effect_first { (5, 2) } else { (2, 5) };
        w.owners[0].h2_records.pool.insert(0, attachment_index);
        w.owners[0].h2_records.effect_pool.get_mut(&family).expect("the effect record")[0].1 = effect_index;
        w.owners[0].h2_records.effects_ran.clear();
        assert_eq!(w.h2_shared_return_continues(&l), Some(expected), "effect first: {effect_first}");
    }
}

fn w_loop() -> LoopingSoundDefinition {
    let mut l = (*looping()).clone();
    l.flags.combine_all_3d_playback = true;
    l
}

/// `0x44F760` makes an effect's record and, in remastered mode, its peer
/// record right after (`0x455790`), each at the lowest free pool index,
/// whether or not the original starts: so the peer's index is taken at
/// creation (an original held out of range included), and the next record
/// made takes the index after both.
#[test]
fn halo2_an_effect_records_peer_takes_its_pool_index_at_creation() {
    let mut plan = SoundPlan::empty(GAME);
    add_sound(&mut plan, sound("sound\\ac_body", 50.0));
    let mut classic = (*looping()).clone();
    classic.remastered = Some("sound\\ac_loop_r".to_owned());
    add_loop(&mut plan, Arc::new(classic));
    let mut peer = (*looping()).clone();
    peer.path = "sound\\ac_loop_r".to_owned();
    add_loop(&mut plan, Arc::new(peer));
    plan.settings.h2_remastered = true;
    let mut w = SoundWorld::new(WorldId { slot: 1, generation: 0 }, Arc::new(plan));
    // Far beyond the body's 50 wu: the original may be held at creation.
    // No attachment: the effect's records are the first made.
    let mut far = owner(0, [5000.0, 0.0, 0.0]);
    far.attachments.clear();
    let index = w.create_owner(Arc::new(far));
    let effect = EffectSlot { instance: 1, slot: 0, event: u16::MAX };
    let mut batch = SoundBatch::default();
    w.start_effect_loop(index, effect, "sound\\ac_loop", None, &mut batch);
    let family = (0u32, effect);
    let records: Vec<(String, u32)> = w.owners[index].h2_records.effect_pool.get(&family).cloned().unwrap_or_default();
    assert_eq!(records, vec![("sound\\ac_loop".to_owned(), 0), ("sound\\ac_loop_r".to_owned(), 1)], "the original, then its peer, at creation");
    let second = w.create_owner(Arc::new(owner(1, [5.0, 0.0, 0.0])));
    w.h2_create_attachment_records(second);
    assert_eq!(w.owners[second].h2_records.pool.get(&0), Some(&2), "the next record after both");
}
