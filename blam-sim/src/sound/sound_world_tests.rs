//! The sound world's contract (spec §11 "First pull request"): two owners
//! of one loop and their independent requests, a move that only re-places,
//! a removal that stops only its owner, stale feedback ignored, and a
//! retirement that cancels what is live. Synthetic plans; no kit.

use std::sync::Arc;

use blam_tags::game::GameId;

use super::*;
use crate::game::world_clock::{Step, Tick, WorldClock};
use crate::sound::looping_sound_definitions::{LoopFlags, LoopTrack, LoopingSoundDefinition};
use crate::sound::sound_commands::{PieceKind, PlaybackFeedback, SoundOp};
use crate::sound::sound_definitions::{SoundPermutation, SoundPitchRange};
use crate::sound::sound_media::MediaRef;
use crate::sound::sound_scene::{OwnerLocator, PlannedAttachment, PlannedOwner, SoundPlan};

const GAME: GameId = GameId::Halo3;

fn sound(path: &str, count: u16) -> Arc<SoundDefinition> {
    let mut def = SoundDefinition::empty(path, GAME);
    let mut permutations = Vec::new();
    for i in 0..count {
        let media = Arc::new(MediaRef::synthetic(&format!("{path}#{i}"), 4800, 1, 48_000, 440.0 + f32::from(i)));
        permutations.push(SoundPermutation { name: format!("p{i}"), skip_fraction: 0.0, gain_db: 0.0, media: Some(media.id), next_piece: None, sample_count: Some(4800), language_sample_counts: Vec::new() });
        def.media.push(media);
    }
    def.pitch_ranges.push(SoundPitchRange {
        name: String::new(),
        natural_pitch: 0.0,
        bend_bounds: (0.0, 0.0),
        max_gain_pitch_bounds: (0.0, 0.0),
        playback_bend_bounds: (0.0, 0.0),
        actual_permutation_count: count,
        permutations,
    });
    def.playback.minimum_distance = Some(1.0);
    def.playback.maximum_distance = Some(50.0);
    Arc::new(def)
}

fn looping(path: &str, body: &str) -> Arc<LoopingSoundDefinition> {
    Arc::new(LoopingSoundDefinition {
        path: path.to_owned(),
        game: GAME,
        flags: LoopFlags::default(),
        music_time_s: 0.0,
        distance_bounds: (0.0, 0.0),
        sound_class: None,
        tracks: vec![LoopTrack { name: "track".to_owned(), r#loop: Some(body.to_owned()), ..LoopTrack::default() }],
        details: Vec::new(),
        remastered: None,
        wwise: false,
        maximum_radius: None,
        notes: Vec::new(),
    })
}

fn owner(block_index: u32, at: [f32; 3]) -> PlannedOwner {
    PlannedOwner {
        locator: OwnerLocator::Placement { source: "levels\\test\\test".to_owned(), kind: crate::sound::sound_scene::ObjectTypeKey(9), block_index },
        definition: Some("sound\\ac".to_owned()),
        kind: None,
        name: None,
        level_object: Some(block_index),
        transform: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, at[0], at[1], at[2]],
        attachments: vec![PlannedAttachment { ordinal: 0, looping: "sound\\ac_loop".to_owned(), marker: None, primary_scale: None, alternate_function: None, primary_rest: None, alternate_rest: None, turn_off_with: None }],
        sound_scenery: None,
        animation_graph: None,
        effects: Vec::new(),
        device: None,
        markers: Vec::new(),
        markers_known: false,
        node_zero: None,
        parent_marker: None,
        model: None,
        variant: None,
        material_effects: None,
        top_level_for_aoe_damage: false,
        held: None,
    }
}

fn plan(owners: Vec<PlannedOwner>) -> Arc<SoundPlan> {
    let mut plan = SoundPlan::empty(GAME);
    plan.insert_sound(sound("sound\\ac_body", 3));
    plan.insert_looping(looping("sound\\ac_loop", "sound\\ac_body"));
    plan.owners = owners;
    Arc::new(plan)
}

fn world_id() -> WorldId {
    WorldId { slot: 1, generation: 0 }
}

fn step(clock: &mut WorldClock, ticks: u64) -> Step {
    clock.advance_ticks(ticks)
}

fn advance(world: &mut SoundWorld, clock: &mut WorldClock, owners: &[OwnerPose], removed: &[OwnerRef]) -> SoundBatch {
    let events = StepEvents::default();
    let input = SoundStep { step: step(clock, 6), listener: ListenerState::default(), listener_teleported: false, listener_cluster: ListenerCluster::default(), owners, removed, events: &events, weather: None, raining: None, underwater: None, skipped: &[] };
    world.advance(&input)
}

fn starts(batch: &SoundBatch) -> Vec<(RequestId, RoleId)> {
    batch.ops.iter().filter_map(|op| if let SoundOp::Start { request, role, .. } = op { Some((*request, *role)) } else { None }).collect()
}

#[test]
fn two_owners_of_one_loop_get_two_independent_requests() {
    let mut world = SoundWorld::new(world_id(), plan(vec![owner(0, [5.0, 0.0, 0.0]), owner(1, [-5.0, 0.0, 0.0])]));
    let mut clock = WorldClock::new(60.0);
    let batch = advance(&mut world, &mut clock, &[], &[]);
    let registered = batch.ops.iter().filter(|op| matches!(op, SoundOp::RegisterMedia(_))).count();
    assert_eq!(registered, 3, "each recording is registered once");
    let started = starts(&batch);
    assert_eq!(started.len(), 2, "one track request per owner: {started:?}");
    assert_ne!(started[0].0, started[1].0);
    assert_ne!(started[0].1.owner, started[1].1.owner);
    // A second update starts nothing new.
    let again = advance(&mut world, &mut clock, &[], &[]);
    assert!(starts(&again).is_empty());
}

#[test]
fn moving_an_owner_only_replaces_its_voice() {
    let mut world = SoundWorld::new(world_id(), plan(vec![owner(0, [5.0, 0.0, 0.0]), owner(1, [-5.0, 0.0, 0.0])]));
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    let moved = OwnerPose { owner: OwnerRef::LevelObject(0), transform: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 20.0, 0.0, 0.0], markers: Vec::new(), functions: Vec::new(), node_zero: None, teleported: false, speed: None };
    let batch = advance(&mut world, &mut clock, &[moved], &[]);
    assert!(starts(&batch).is_empty(), "a move never restarts");
    assert!(!batch.ops.iter().any(|op| matches!(op, SoundOp::Cancel { .. } | SoundOp::Release { .. } | SoundOp::StopOwner { .. })));
    assert!(batch.ops.iter().any(|op| matches!(op, SoundOp::SetSpatial { .. })));
}

#[test]
fn removing_an_owner_stops_only_that_owner() {
    let mut world = SoundWorld::new(world_id(), plan(vec![owner(0, [5.0, 0.0, 0.0]), owner(1, [-5.0, 0.0, 0.0])]));
    let mut clock = WorldClock::new(60.0);
    let first = advance(&mut world, &mut clock, &[], &[]);
    let started = starts(&first);
    let a_owner = started.iter().find(|(_, r)| world.owners[0].id == r.owner).map(|(_, r)| r.owner);
    let batch = advance(&mut world, &mut clock, &[], &[OwnerRef::LevelObject(0)]);
    // Classic titles stop the lost source's own requests (its loop at once,
    // `SOURCE_LOSS_STOP`); `StopOwner` is only the Wwise titles'
    // emitter unregister after their posts drain (see
    // `a_removed_wwise_owner_drains_its_one_shots_before_unregistering`).
    type Started<'a> = Vec<&'a (RequestId, RoleId)>;
    let (mine, others): (Started<'_>, Started<'_>) = started.iter().partition(|(_, r)| Some(r.owner) == a_owner);
    assert_eq!(mine.len(), 1);
    assert!(batch.ops.iter().any(|op| stops(op, mine[0].0)), "{:?}", batch.ops);
    for &(request, _) in others {
        assert!(!batch.ops.iter().any(|op| stops(op, request)), "the other owner keeps playing");
    }
    // A classic title stops the lost source's own requests and never sends
    // `StopOwner` (the Wwise titles' drained-emitter unregister).
    assert!(!batch.ops.iter().any(|op| matches!(op, SoundOp::StopOwner { .. })));
}

#[test]
fn feedback_for_an_unknown_request_is_ignored() {
    let mut world = SoundWorld::new(world_id(), plan(vec![owner(0, [5.0, 0.0, 0.0])]));
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    let stale = RequestId { world: world_id(), serial: 9_999 };
    let other_world = RequestId { world: WorldId { slot: 7, generation: 3 }, serial: 1 };
    let batch = world.feedback(&[
        PlaybackFeedback::Ended { request: stale, reason: SilenceReason::NaturalEnd, frame: 0 },
        PlaybackFeedback::PieceConsumed { request: other_world, generation: QueueGeneration(0), seq: 0, frame: 0 },
    ]);
    assert!(batch.ops.is_empty());
    assert_eq!(world.snapshot().ignored_feedback, 2);
}

#[test]
fn retiring_cancels_every_live_request() {
    let mut world = SoundWorld::new(world_id(), plan(vec![owner(0, [5.0, 0.0, 0.0]), owner(1, [-5.0, 0.0, 0.0])]));
    let mut clock = WorldClock::new(60.0);
    let first = advance(&mut world, &mut clock, &[], &[]);
    let live: Vec<RequestId> = starts(&first).into_iter().map(|(r, _)| r).collect();
    let batch = world.retire();
    for request in live {
        assert!(batch.ops.iter().any(|op| matches!(op, SoundOp::Cancel { request: r, .. } if *r == request)), "{request} cancelled");
    }
    // Nothing is published after retirement.
    let after = advance(&mut world, &mut clock, &[], &[]);
    assert!(after.ops.is_empty());
    let _ = Tick(0);
}

/// Halo 4: a Wwise loop posts its first track's `in` event on its owner,
/// after the bank load and the owner's `player_type` switch; an event the
/// session reports unknown is retried with the sound's fallback event once
/// (wwise-execution.md W1, native.md §2).
#[test]
fn a_wwise_loop_posts_its_in_event_and_retries_the_fallback_once() {
    use crate::sound::sound_definitions::SoundEvents;
    use crate::sound::sound_media::wwise_short_id;

    let game = GameId::Halo4;
    let mut plan = SoundPlan::empty(game);
    plan.tags_root = std::path::PathBuf::from("/kit/tags");
    let mut start = SoundDefinition::empty("sound\\ac_in", game);
    start.events = SoundEvents { event: Some("play_ac".to_owned()), player_event: None, fallback_event: Some("play_ac_fallback".to_owned()), ..SoundEvents::default() };
    plan.insert_sound(Arc::new(start));
    let mut l = (*looping("sound\\ac_loop", "sound\\ac_body")).clone();
    l.game = game;
    l.wwise = true;
    if let Some(track) = l.tracks.first_mut() {
        track.r#in = Some("sound\\ac_in".to_owned());
    }
    plan.insert_looping(Arc::new(l));
    plan.owners = vec![owner(0, [5.0, 0.0, 0.0])];
    let mut world = SoundWorld::new(world_id(), Arc::new(plan));
    let mut clock = WorldClock::new(60.0);
    let batch = advance(&mut world, &mut clock, &[], &[]);

    let load = batch.ops.iter().position(|op| matches!(op, SoundOp::LoadBanks { packages, .. } if packages == &std::path::PathBuf::from("/kit/sound/pc")));
    let switch = batch.ops.iter().position(|op| matches!(op, SoundOp::SetSwitch { group, value, .. } if *group == wwise_short_id("player_type") && *value == wwise_short_id("non_player")));
    let posts: Vec<(usize, RequestId, u32)> = batch
        .ops
        .iter()
        .enumerate()
        .filter_map(|(i, op)| if let SoundOp::PostEvent { request, event_id, voice, .. } = op { voice.persistent.then_some((i, *request, *event_id)) } else { None })
        .collect();
    assert!(starts(&batch).is_empty(), "the classic controller plays nothing");
    let (Some(load), Some(switch), [(post_at, request, event_id)]) = (load, switch, posts.as_slice()) else { panic!("load, switch and one post: {:?}", batch.ops) };
    assert!(load < switch && switch < *post_at);
    assert_eq!(*event_id, wwise_short_id("play_ac"));

    let retry = world.feedback(&[PlaybackFeedback::Ended { request: *request, reason: SilenceReason::UnknownEvent, frame: 0 }]);
    let retried: Vec<(RequestId, u32)> = retry.ops.iter().filter_map(|op| if let SoundOp::PostEvent { request, event_id, .. } = op { Some((*request, *event_id)) } else { None }).collect();
    assert_eq!(retried.len(), 1);
    assert_eq!(retried[0].1, wwise_short_id("play_ac_fallback"));
    let again = world.feedback(&[PlaybackFeedback::Ended { request: retried[0].0, reason: SilenceReason::UnknownEvent, frame: 0 }]);
    assert!(!again.ops.iter().any(|op| matches!(op, SoundOp::PostEvent { .. })), "the fallback is tried once");
}

// ---- Fixes from the research audit (2026-12-16) ----

use crate::game::world_clock::{StepEvent, TickTime};
use crate::sound::game_sound::EffectSound;
use crate::sound::sound_classes::{CacheMissMode, SoundClass, SoundClasses};

fn sound_in(game: GameId, path: &str, count: u16, class: Option<u16>) -> Arc<SoundDefinition> {
    let mut def = (*sound(path, count)).clone();
    def.game = game;
    def.class = class;
    Arc::new(def)
}

fn looping_in(game: GameId, path: &str, body: &str) -> Arc<LoopingSoundDefinition> {
    let mut l = (*looping(path, body)).clone();
    l.game = game;
    Arc::new(l)
}

/// An owner with no attachments at `at`.
fn bare_owner(block_index: u32, at: [f32; 3]) -> PlannedOwner {
    PlannedOwner { attachments: Vec::new(), ..owner(block_index, at) }
}

fn effect_part(effect: &str, event: u16, part: u16, sound: &str, looping: bool) -> EffectSound {
    EffectSound { effect: effect.to_owned(), event, part, sound: sound.to_owned(), looping, location: None, delay_s: (1.0, 1.0), via: Vec::new(), world_space: false, type_scales: [false; 2] }
}

fn event(owner: u32, tick: u64, kind: StepEventKind) -> StepEvent {
    StepEvent { owner, child: Vec::new(), at: TickTime::at(Tick(tick)), kind }
}

fn entered(effect: &str, event: u16, instance: u32) -> StepEventKind {
    StepEventKind::EffectEventEntered { effect: effect.to_owned(), event, instance }
}

/// One step of `ticks` with `events` placed at the step's start tick.
fn advance_events(world: &mut SoundWorld, clock: &mut WorldClock, ticks: u64, owners: &[OwnerPose], removed: &[OwnerRef], kinds: Vec<(u32, StepEventKind)>) -> SoundBatch {
    let step = clock.advance_ticks(ticks);
    let mut events = StepEvents::default();
    for (owner, kind) in kinds {
        events.push(event(owner, step.from.0, kind));
    }
    let input = SoundStep { step, listener: ListenerState::default(), listener_teleported: false, listener_cluster: ListenerCluster::default(), owners, removed, events: &events, weather: None, raining: None, underwater: None, skipped: &[] };
    world.advance(&input)
}

fn start_ops(batch: &SoundBatch) -> Vec<(RequestId, RoleId, TickTime, VoiceParams)> {
    batch.ops.iter().filter_map(|op| if let SoundOp::Start { request, role, at, voice, .. } = op { Some((*request, *role, *at, voice.clone())) } else { None }).collect()
}

fn cancelled(batch: &SoundBatch) -> Vec<RequestId> {
    batch.ops.iter().filter_map(|op| if let SoundOp::Cancel { request, .. } = op { Some(*request) } else { None }).collect()
}

/// Whether an op ends `request`.
fn stops(op: &SoundOp, request: RequestId) -> bool {
    matches!(op, SoundOp::Release { request: r, .. } | SoundOp::Cancel { request: r, .. } if *r == request)
}

/// The owners the world removed, in order (their `Retired` records).
fn removed_owners(world: &SoundWorld) -> Vec<String> {
    recorded(world, SilenceReason::Retired).into_iter().filter_map(|d| d.strip_prefix("owner ").and_then(|d| d.strip_suffix(" removed")).map(str::to_owned)).collect()
}

fn recorded(world: &SoundWorld, reason: SilenceReason) -> Vec<String> {
    world.snapshot().recent.into_iter().filter(|o| o.reason == reason).map(|o| o.detail).collect()
}

fn effect_plan(game: GameId, parts: Vec<EffectSound>, owners: Vec<PlannedOwner>, classes: Vec<SoundClass>) -> Arc<SoundPlan> {
    let mut plan = SoundPlan::empty(game);
    plan.insert_sound(sound_in(game, "sound\\fx_body", 3, classes.first().map(|c| c.index)));
    plan.insert_sound(sound_in(game, "sound\\ac_body", 3, None));
    plan.insert_looping(looping_in(game, "sound\\ac_loop", "sound\\ac_body"));
    plan.effect_sounds.insert("fx\\a".to_owned(), Arc::new(parts));
    plan.classes = Arc::new(SoundClasses { game, classes, source: String::new(), notes: Vec::new() });
    plan.owners = owners;
    Arc::new(plan)
}

/// FIXES #1: an effect part starts at its event's onset; the onset already
/// includes the event's delay (effect-cadence.md).
#[test]
fn an_effect_one_shot_starts_at_its_onset_without_the_delay_again() {
    let plan = effect_plan(GAME, vec![effect_part("fx\\a", 0, 0, "sound\\fx_body", false)], vec![bare_owner(0, [0.0; 3])], Vec::new());
    let mut world = SoundWorld::new(world_id(), plan);
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    let batch = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, entered("fx\\a", 0, 0))]);
    let started = start_ops(&batch);
    assert_eq!(started.len(), 1, "{:?}", batch.ops);
    assert_eq!(started[0].2, TickTime::at(Tick(6)), "the 1 s event delay is not added to the onset");
}

/// FIXES #2: one loop per effect run and slot; a repeated onset starts no
/// second copy; the run's end stops only its own loop.
#[test]
fn a_looping_effect_keeps_one_loop_per_run_and_stops_it_by_instance() {
    let plan = effect_plan(GAME, vec![effect_part("fx\\a", 0, 0, "sound\\ac_loop", true)], vec![bare_owner(0, [0.0; 3])], Vec::new());
    let mut world = SoundWorld::new(world_id(), plan);
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    let first = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, entered("fx\\a", 0, 0))]);
    let a: Vec<RequestId> = start_ops(&first).into_iter().map(|s| s.0).collect();
    assert_eq!(a.len(), 1);
    for _ in 0..3 {
        let again = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, entered("fx\\a", 0, 0))]);
        assert!(start_ops(&again).is_empty(), "a later cycle starts no second loop");
    }
    // A second run of the same effect on the same owner has its own loop.
    let second = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, entered("fx\\a", 0, 1))]);
    let b: Vec<RequestId> = start_ops(&second).into_iter().map(|s| s.0).collect();
    assert_eq!(b.len(), 1);
    let end = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, StepEventKind::EffectEnded { effect: "fx\\a".to_owned(), cancelled: false, instance: 0 })]);
    assert!(end.ops.iter().any(|op| stops(op, a[0])), "run 0's loop stops: {:?}", end.ops);
    assert!(!end.ops.iter().any(|op| stops(op, b[0])), "run 1's loop plays on");
}

/// effect-producers.md #8, live: a run's `EffectScaled` moves its
/// event-bound loop slot's fixed A scale (the game reads `effect->scale_a`
/// each update); another run's loop keeps its own.
#[test]
fn an_effect_scaled_event_moves_the_runs_bound_loop() {
    let plan = effect_plan(GAME, vec![effect_part("fx\\a", 0, 0, "sound\\ac_loop", true)], vec![bare_owner(0, [0.0; 3])], Vec::new());
    let mut world = SoundWorld::new(world_id(), plan);
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    let started = |instance: u32| StepEventKind::EffectStarted { effect: "fx\\a".to_owned(), event: 0, part: 0, instance, scale: Some(0.375), power: None, marker: None };
    advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, started(0)), (0, entered("fx\\a", 0, 0)), (0, started(1)), (0, entered("fx\\a", 0, 1))]);
    let fixed = |world: &SoundWorld, instance: u32| world.owners[0].loops.iter().flatten().find(|l| l.effect.is_some_and(|e| e.instance == instance)).and_then(|l| l.fixed_scale);
    assert_eq!((fixed(&world, 0), fixed(&world, 1)), (Some(0.375), Some(0.375)));
    advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, StepEventKind::EffectScaled { effect: "fx\\a".to_owned(), instance: 0, scale: 0.8 })]);
    assert_eq!((fixed(&world, 0), fixed(&world, 1)), (Some(0.8), Some(0.375)));
    assert_eq!(world.effect_scales.get(&EffectKey { owner: 0, instance: 0 }), Some(&0.8));
    let o = &world.owners[0];
    let l = o.loops.iter().flatten().find(|l| l.effect.is_some_and(|e| e.instance == 0)).expect("run 0's loop");
    assert_eq!(SoundWorld::loop_inputs(o, l).scale, 0.8);
}

/// FIXES #3: a named scale function the host has not supplied is inactive at
/// rest: the loop waits silently, then starts when the value arrives.
#[test]
fn an_unsupplied_scale_function_holds_the_loop_until_it_is_supplied() {
    let mut planned = owner(0, [5.0, 0.0, 0.0]);
    planned.attachments[0].primary_scale = Some("engine_power".to_owned());
    let mut world = SoundWorld::new(world_id(), plan(vec![planned]));
    let mut clock = WorldClock::new(60.0);
    let first = advance(&mut world, &mut clock, &[], &[]);
    assert!(starts(&first).is_empty(), "no driver: the engine loop is silent");
    assert_eq!(recorded(&world, SilenceReason::InputUnavailable).len(), 1);
    let quiet = advance(&mut world, &mut clock, &[], &[]);
    assert!(starts(&quiet).is_empty());
    assert_eq!(recorded(&world, SilenceReason::InputUnavailable).len(), 1, "recorded once");
    let pose = OwnerPose { owner: OwnerRef::LevelObject(0), transform: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 5.0, 0.0, 0.0], markers: Vec::new(), functions: vec![("engine_power".to_owned(), 0.5)], node_zero: None, teleported: false, speed: None };
    let supplied = advance(&mut world, &mut clock, &[pose], &[]);
    assert_eq!(starts(&supplied).len(), 1, "the supplied value opens the gate");
}

/// FIXES #4: removing an owner and seeking cancel one-shots that were
/// scheduled but have not started.
#[test]
fn removal_and_seek_cancel_unstarted_one_shots() {
    let plan = effect_plan(GAME, vec![effect_part("fx\\a", 0, 0, "sound\\fx_body", false)], vec![bare_owner(0, [0.0; 3]), bare_owner(1, [1.0, 0.0, 0.0])], Vec::new());
    let mut world = SoundWorld::new(world_id(), plan);
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    let batch = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, entered("fx\\a", 0, 0)), (1, entered("fx\\a", 0, 1))]);
    let ids: Vec<RequestId> = start_ops(&batch).into_iter().map(|s| s.0).collect();
    assert_eq!(ids.len(), 2);
    let removed = advance_events(&mut world, &mut clock, 6, &[], &[OwnerRef::LevelObject(0)], Vec::new());
    assert_eq!(cancelled(&removed), vec![ids[0]], "only the removed owner's pending start");
    clock.seek(Tick(600));
    let seek = advance_events(&mut world, &mut clock, 1, &[], &[], Vec::new());
    assert_eq!(seek.discontinuity, Some(Discontinuity::Seek));
    assert_eq!(cancelled(&seek), vec![ids[1]], "a seek drops the old timeline's pending start");
}

/// FIXES #14: a one-shot's lateness follows its class's cache-miss mode.
#[test]
fn one_shot_lateness_follows_the_cache_miss_mode() {
    for (mode, want) in [(CacheMissMode::Postpone, f32::INFINITY), (CacheMissMode::Discard, 250.0)] {
        let mut class = SoundClass::unlimited(0, "ambient_nature", 1.0, 50.0);
        class.cache_miss_mode = mode;
        let plan = effect_plan(GAME, vec![effect_part("fx\\a", 0, 0, "sound\\fx_body", false)], vec![bare_owner(0, [0.0; 3])], vec![class]);
        let mut world = SoundWorld::new(world_id(), plan);
        let mut clock = WorldClock::new(60.0);
        advance(&mut world, &mut clock, &[], &[]);
        let batch = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, entered("fx\\a", 0, 0))]);
        let started = start_ops(&batch);
        assert_eq!(started.len(), 1);
        assert_eq!(started[0].3.max_lateness_ms, want, "{mode:?}");
    }
}

/// Tier 2 class limits (h3-channels.md, reach-impulses.md): a duplicate at
/// the same moment is refused; a full per-object limit refuses a newcomer
/// before the preemption time and replaces the oldest at it.
#[test]
fn class_limits_refuse_then_preempt_by_age() {
    let mut class = SoundClass::unlimited(0, "object_impacts", 1.0, 50.0);
    class.max_sounds_per_object = 1;
    class.preemption_time_ms = 100;
    class.priority = 3;
    let plan = effect_plan(GAME, vec![effect_part("fx\\a", 0, 0, "sound\\fx_body", false)], vec![bare_owner(0, [0.0; 3])], vec![class]);
    let mut world = SoundWorld::new(world_id(), plan);
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    // Two at the same moment: the second is a duplicate.
    let batch = advance_events(&mut world, &mut clock, 3, &[], &[], vec![(0, entered("fx\\a", 0, 0)), (0, entered("fx\\a", 0, 1))]);
    let first = start_ops(&batch);
    assert_eq!(first.len(), 1, "{:?}", batch.ops);
    // Distance 0 promotes priority 3 by 2.
    assert_eq!(first[0].3.priority, 5);
    // 50 ms later: refused (younger than 100 ms).
    let refused = advance_events(&mut world, &mut clock, 9, &[], &[], vec![(0, entered("fx\\a", 0, 0))]);
    assert!(start_ops(&refused).is_empty());
    // 200 ms after the first: the incumbent is replaced.
    let replaced = advance_events(&mut world, &mut clock, 3, &[], &[], vec![(0, entered("fx\\a", 0, 0))]);
    assert_eq!(start_ops(&replaced).len(), 1);
    assert_eq!(cancelled(&replaced), vec![first[0].0]);
    assert!(recorded(&world, SilenceReason::GameLimit).len() >= 3);
}

/// h3-channels.md "What eviction releases" / h3-capacity.md #2: Halo 3's
/// platform stop (`0x1801d1488`) releases a running voice (its source's
/// running flag, set only after `Start`) over 55 ms and stops one that never
/// started at once; a paused scene's voices are stopped, so they cut too.
/// Reach's platform stop (tag test `0x1405b9ef0`, flag `+124` value 8) is
/// the same. Halo 2's (`0x5d38d0`, `AIL_end_sample`) and ODST's
/// (`0x140783a90`, `Stop(XAUDIO2_PLAY_TAILS)` + `FlushSourceBuffers`) stop
/// at once whether the voice runs or not.
#[test]
fn halo3_and_reach_release_a_running_displaced_voice_over_55_ms() {
    let run = |game: GameId, started: bool, paused: bool| -> Vec<f32> {
        let mut class = SoundClass::unlimited(0, "object_impacts", 1.0, 50.0);
        class.max_sounds_per_object = 1;
        class.preemption_time_ms = 100;
        let plan = effect_plan(game, vec![effect_part("fx\\a", 0, 0, "sound\\fx_body", false)], vec![bare_owner(0, [0.0; 3])], vec![class]);
        let mut world = SoundWorld::new(world_id(), plan);
        let mut clock = WorldClock::new(60.0);
        advance(&mut world, &mut clock, &[], &[]);
        let first = advance_events(&mut world, &mut clock, 3, &[], &[], vec![(0, entered("fx\\a", 0, 0))]);
        let Some(incumbent) = start_ops(&first).first().map(|s| s.0) else { panic!("{game:?}: {:?}", first.ops) };
        if started {
            let _ = world.feedback(&[PlaybackFeedback::PieceStarted { request: incumbent, generation: QueueGeneration(0), seq: 0, frame: 0 }]);
        }
        if paused {
            let _ = world.set_paused(true);
        }
        // 200 ms after the first (events land at a step's first tick, so
        // the clock runs on before the entry): the incumbent is replaced by
        // age.
        advance_events(&mut world, &mut clock, 9, &[], &[], Vec::new());
        let replaced = advance_events(&mut world, &mut clock, 3, &[], &[], vec![(0, entered("fx\\a", 0, 0))]);
        replaced.ops.iter().filter_map(|op| if let SoundOp::Cancel { request, fade_ms } = op { (*request == incumbent).then_some(*fade_ms) } else { None }).collect()
    };
    assert_eq!(run(GameId::Halo3, true, false), vec![RUNNING_VOICE_RELEASE_MS], "a running voice releases over 55 ms");
    assert_eq!(RUNNING_VOICE_RELEASE_MS, 55.0);
    assert_eq!(run(GameId::Halo3, false, false), vec![0.0], "a voice that never started stops at once");
    assert_eq!(run(GameId::Halo3, true, true), vec![0.0], "a paused voice was stopped: no release");
    for game in [GameId::Halo2, GameId::Halo3Odst] {
        assert_eq!(run(game, true, false), vec![0.0], "{game:?}: a running voice stops at once");
        let world = SoundWorld::new(world_id(), Arc::new(SoundPlan::empty(game)));
        for started in [false, true] {
            assert_eq!(world.preemption_fade_ms(StopReason::PerObject, started), 0.0, "{game:?} started={started}: immediate stop");
        }
    }
    // Reach (the effect fixture above plays no Reach effect part, so the
    // rule is checked directly): a running voice releases over 55 ms, one
    // that never started or is paused stops at once, and a replaced speech
    // line keeps its own 300 ms stop.
    let mut reach = SoundWorld::new(world_id(), Arc::new(SoundPlan::empty(GameId::HaloReach)));
    assert_eq!(reach.preemption_fade_ms(StopReason::PerObject, true), RUNNING_VOICE_RELEASE_MS, "Reach: a running voice releases over 55 ms");
    assert_eq!(reach.preemption_fade_ms(StopReason::PerObject, false), 0.0, "Reach: a voice that never started stops at once");
    assert_eq!(reach.preemption_fade_ms(StopReason::Speech, false), REACH_SPEECH_STOP_FADE_MS);
    let _ = reach.set_paused(true);
    assert_eq!(reach.preemption_fade_ms(StopReason::PerObject, true), 0.0, "Reach: a paused voice was stopped: no release");
}

#[test]
fn proximity_promotion_matches_the_measured_table() {
    let mut class = SoundClass::unlimited(13, "object_impacts", 1.0, 50.0);
    class.priority = 3;
    let rules = |c: &SoundClass| ClassRules::from_class(c, !c.no_proximity_promotion, c.is_speech, c.max_sounds_per_class);
    let r = rules(&class);
    let at = |d2: f32| promoted_priority(GameId::Halo3, &r, d2.sqrt());
    assert_eq!([at(0.0), at(3.0), at(4.0), at(99.0), at(100.0)], [5, 5, 4, 4, 3]);
    class.priority = 7;
    let r = rules(&class);
    let at = |d2: f32| promoted_priority(GameId::Halo3, &r, d2.sqrt());
    assert_eq!([at(0.0), at(3.0), at(4.0), at(99.0), at(100.0)], [8, 8, 8, 8, 7]);
    class.priority = 9;
    assert_eq!(promoted_priority(GameId::Halo3, &rules(&class), 0.0), 9, "authored above 8 stays");
    // The class flag 0x2000 turns the promotion off; Halo 2 never promotes.
    class.priority = 3;
    class.no_proximity_promotion = true;
    assert_eq!(promoted_priority(GameId::Halo3, &rules(&class), 0.0), 3);
    class.no_proximity_promotion = false;
    assert_eq!(promoted_priority(GameId::Halo2, &rules(&class), 0.0), 3);
}

/// Tier 2 (reach-competition.md): Reach keeps the per-tag limit's nearest
/// loops; a loser's voice is retired (its loop owner kept), and it comes
/// back with a new voice and the 500 ms re-entry fade once it ranks inside
/// the cutoff, while the survivors keep their voices.
#[test]
fn reach_culls_loops_beyond_the_per_tag_limit() {
    let game = GameId::HaloReach;
    let mut class = SoundClass::unlimited(0, "ambient_nature", 1.0, 50.0);
    class.max_sounds_per_tag = 2;
    let mut p = SoundPlan::empty(game);
    p.insert_sound(sound_in(game, "sound\\ac_body", 3, Some(0)));
    p.insert_looping(looping_in(game, "sound\\ac_loop", "sound\\ac_body"));
    p.classes = Arc::new(SoundClasses { game, classes: vec![class], source: String::new(), notes: Vec::new() });
    p.owners = vec![owner(0, [1.0, 0.0, 0.0]), owner(1, [2.0, 0.0, 0.0]), owner(2, [3.0, 0.0, 0.0])];
    let mut world = SoundWorld::new(world_id(), Arc::new(p));
    let mut clock = WorldClock::new(60.0);
    let batch = advance(&mut world, &mut clock, &[], &[]);
    let started = starts(&batch);
    assert_eq!(started.len(), 3, "every loop starts");
    let farthest = started.iter().find(|(_, role)| role.owner == world.owners[2].id).map(|(r, _)| *r).expect("owner 2's loop");
    let nearest = started.iter().find(|(_, role)| role.owner == world.owners[0].id).map(|(r, _)| *r).expect("owner 0's loop");
    assert_eq!(cancelled(&batch), vec![farthest], "the loser's voice retires");
    assert!(!world.live.contains_key(&farthest));
    assert!(world.owners[2].loops.iter().flatten().any(|l| !l.controller.culled_tracks().is_empty()), "its loop is kept, culled");
    assert_eq!(recorded(&world, SilenceReason::GameLimit).len(), 1);
    // Unchanged listener: it stays culled, nothing restarts.
    let same = advance(&mut world, &mut clock, &[], &[]);
    assert!(starts(&same).is_empty());
    // Owner 0 moves away: owner 2 ranks inside and returns with a new voice
    // and the re-entry fade; owner 1 keeps its voice.
    let away = OwnerPose { owner: OwnerRef::LevelObject(0), transform: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 9.0, 0.0, 0.0], markers: Vec::new(), functions: Vec::new(), node_zero: None, teleported: true, speed: None };
    let moved = advance(&mut world, &mut clock, &[away], &[]);
    assert_eq!(cancelled(&moved), vec![nearest], "owner 0 now loses");
    let back: Vec<_> = start_ops(&moved).into_iter().filter(|(_, role, _, _)| role.owner == world.owners[2].id).collect();
    assert_eq!(back.len(), 1, "a new voice for owner 2");
    assert_ne!(back[0].0, farthest);
    let fade = moved.ops.iter().find_map(|op| if let SoundOp::Start { request, pieces, .. } = op { (*request == back[0].0).then(|| pieces[0].fade_in_ms) } else { None });
    assert_eq!(fade, Some(crate::sound::looping_sound_manager::REACH_REENTRY_FADE_MS));
}

/// FIXES #16: only the controlled unit is a player; the switch is re-sent
/// to live emitters when the toggle changes.
#[test]
fn the_player_switch_follows_the_toggle_and_only_the_controlled_unit() {
    use crate::sound::sound_media::wwise_short_id;
    let game = GameId::Halo4;
    let mut p = SoundPlan::empty(game);
    let mut root = bare_owner(0, [0.0; 3]);
    root.locator = OwnerLocator::Standalone { path: "objects\\characters\\spartan\\spartan".to_owned() };
    root.level_object = None;
    root.kind = Some(ObjectTypeKey::from(ObjectType::Biped));
    let mut child = bare_owner(1, [0.0; 3]);
    child.locator = OwnerLocator::Child { parent: Box::new(root.locator.clone()), slot: 0 };
    child.level_object = None;
    child.kind = Some(ObjectTypeKey::from(ObjectType::Weapon));
    p.owners = vec![root, child];
    let mut world = SoundWorld::new(world_id(), Arc::new(p));
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    let mut settings = world.settings().clone();
    settings.player_controlled = true;
    world.set_settings(settings);
    let batch = advance(&mut world, &mut clock, &[], &[]);
    let switches: Vec<(OwnerId, u32)> = batch.ops.iter().filter_map(|op| if let SoundOp::SetSwitch { owner, value, .. } = op { Some((*owner, *value)) } else { None }).collect();
    assert_eq!(switches, vec![(world.owners[0].id, wwise_short_id("player")), (world.owners[1].id, wwise_short_id("non_player"))]);
}

/// FIXES #17: deleting row 0 shifts its same-definition peer into row 0;
/// the peer keeps its identity and the deleted owner is the one removed.
#[test]
fn reconcile_keeps_a_shifted_peer_and_removes_the_deleted_owner() {
    let mut world = SoundWorld::new(world_id(), plan(vec![owner(0, [5.0, 0.0, 0.0]), owner(1, [-5.0, 0.0, 0.0])]));
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    let (a, b) = (world.owners[0].id, world.owners[1].id);
    let batch = world.reconcile(plan(vec![owner(0, [-5.0, 0.0, 0.0])]));
    assert_eq!(removed_owners(&world), vec![a.to_string()], "the deleted owner goes");
    assert!(starts(&batch).is_empty(), "the peer keeps its phase");
    let snapshot = world.snapshot();
    assert_eq!(snapshot.owners.len(), 1);
    assert_eq!(snapshot.owners[0].owner, b);
    // An edit in place (a new transform, the same row) keeps the owner and
    // moves it.
    let moved = world.reconcile(plan(vec![owner(0, [-7.0, 0.0, 0.0])]));
    assert!(!moved.ops.iter().any(|op| matches!(op, SoundOp::StopOwner { .. } | SoundOp::Cancel { .. } | SoundOp::Release { .. })));
    assert_eq!(removed_owners(&world), vec![a.to_string()], "nothing else removed");
    assert_eq!(world.snapshot().owners[0].owner, b);
    assert_eq!(world.snapshot().owners[0].position, [-7.0, 0.0, 0.0]);
}

/// Tier 2 markers: re-posed every update from the planned object-space
/// frames when the host sends none; the cone faces along the marker.
#[test]
fn markers_follow_the_owner_and_turn_the_cone() {
    let mut planned = owner(0, [0.0; 3]);
    // A marker 1 unit forward, turned to face +y.
    planned.markers = vec![("Muzzle".to_owned(), [0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0])];
    let mut world = SoundWorld::new(world_id(), plan(vec![planned]));
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    let id = world.owners[0].id;
    assert_eq!(world.owner_marker_point(id, Some("muzzle")), Some([1.0, 0.0, 0.0]));
    let pose = OwnerPose { owner: OwnerRef::LevelObject(0), transform: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 10.0, 0.0, 0.0], markers: Vec::new(), functions: Vec::new(), node_zero: None, teleported: false, speed: None };
    advance(&mut world, &mut clock, &[pose], &[]);
    assert_eq!(world.owner_marker_point(id, Some("muzzle")), Some([11.0, 0.0, 0.0]), "the marker moved with its owner");
    let emitter = SoundWorld::owner_emitter(&world.owners[0], [11.0, 0.0, 0.0], Some("muzzle"));
    assert_eq!(emitter.forward, [0.0, 1.0, 0.0]);
    let plain = SoundWorld::owner_emitter(&world.owners[0], [10.0, 0.0, 0.0], None);
    assert_eq!(plain.forward, [1.0, 0.0, 0.0]);
}

/// Tier 2: Halo 2 shares the played mask across emitters and keeps each
/// selector's previous choice its own (h2-shared.md).
#[test]
fn halo2_shares_the_played_mask_and_keeps_the_previous_choice() {
    let mut shared = SharedHistories::default();
    let mut a = PermutationHistory { previous: vec![Some(1)], ..PermutationHistory::default() };
    let mut b = PermutationHistory { previous: vec![Some(4)], ..PermutationHistory::default() };
    shared.with_shared("sound\\Loop", &mut a, |h| h.played = vec![vec![0b0110]]);
    let seen = shared.with_shared("sound\\loop", &mut b, |h| h.played.clone());
    assert_eq!(seen, vec![vec![0b0110]], "the second emitter sees the first's mask");
    assert_eq!(b.previous, vec![Some(4)]);
    assert_eq!(shared.mask("sound\\loop", 0), &vec![0b0110]);
    // h2-shared.md: a fresh voice starts from the range's previous choice
    // (the last any emitter made: here `b`'s 4).
    let mut fresh = PermutationHistory::default();
    let started_from = shared.with_shared("sound\\loop", &mut fresh, |h| h.previous.clone());
    assert_eq!(started_from, vec![Some(4)]);
    let mut h3 = SoundWorld::new(world_id(), plan(Vec::new()));
    assert!(h3.shared_history("sound\\loop", 0).is_none(), "Halo 3 keeps histories per scope");
    let mut h2 = SoundWorld::new(world_id(), Arc::new(SoundPlan::empty(GameId::Halo2)));
    assert!(h2.shared_history("sound\\loop", 0).is_some());
}

// ---- Wave 2 (2026-12-16) ----

/// F1a: an event-bound effect loop stops when its event exits; a slot held
/// for the effect's life plays on until the effect ends.
#[test]
fn an_event_bound_effect_loop_stops_when_its_event_exits() {
    let parts = vec![effect_part("fx\\a", 1, 0, "sound\\ac_loop", true), effect_part("fx\\a", u16::MAX, 1, "sound\\ac_loop", true)];
    let plan = effect_plan(GAME, parts, vec![bare_owner(0, [0.0; 3])], Vec::new());
    let mut world = SoundWorld::new(world_id(), plan);
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    let created = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, StepEventKind::EffectStarted { effect: "fx\\a".to_owned(), event: 0, part: 0, instance: 0, scale: None, power: None, marker: None })]);
    let life: Vec<RequestId> = start_ops(&created).into_iter().map(|s| s.0).collect();
    assert_eq!(life.len(), 1, "the effect's creation starts its unbound slot");
    let entered_batch = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, entered("fx\\a", 1, 0))]);
    let bound: Vec<RequestId> = start_ops(&entered_batch).into_iter().map(|s| s.0).collect();
    assert_eq!(bound.len(), 1, "event 1's onset starts its bound slot");
    let exited = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, StepEventKind::EffectEventExited { effect: "fx\\a".to_owned(), event: 1, instance: 0 })]);
    assert!(exited.ops.iter().any(|op| stops(op, bound[0])), "the bound loop stops: {:?}", exited.ops);
    assert!(!exited.ops.iter().any(|op| stops(op, life[0])), "the effect-life loop plays on");
    // Another run's exit of the same event stops nothing of this run.
    let other = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, StepEventKind::EffectEventExited { effect: "fx\\a".to_owned(), event: 1, instance: 7 })]);
    assert!(!other.ops.iter().any(|op| stops(op, life[0])));
}

/// One loop on each of `owners`, in `game`'s own form: a Wwise `in` event in
/// Halo 4 and H2AMP, a body sound before them.
fn one_loop_plan(game: GameId, owners: Vec<PlannedOwner>) -> Arc<SoundPlan> {
    use crate::sound::sound_definitions::SoundEvents;
    let mut plan = SoundPlan::empty(game);
    let mut l = (*looping_in(game, "sound\\ac_loop", "sound\\ac_body")).clone();
    if matches!(game, GameId::Halo4 | GameId::Halo2Amp) {
        plan.tags_root = std::path::PathBuf::from("/kit/tags");
        let mut start = SoundDefinition::empty("sound\\ac_in", game);
        start.events = SoundEvents { event: Some("play_ac".to_owned()), ..SoundEvents::default() };
        plan.insert_sound(Arc::new(start));
        l.wwise = true;
        l.tracks[0].r#in = Some("sound\\ac_in".to_owned());
    } else {
        plan.insert_sound(sound_in(game, "sound\\ac_body", 3, None));
    }
    plan.insert_looping(Arc::new(l));
    plan.owners = owners;
    Arc::new(plan)
}

/// Whether owner `index` has a loop that plays: neither held by its gate nor
/// stopping.
fn loop_runs(world: &SoundWorld, index: usize) -> bool {
    let o = &world.owners[index];
    o.loops.iter().flatten().any(|l| l.waiting.is_none() && !l.stopping) || o.wwise_loops.iter().flatten().any(|l| !l.waiting && !l.stopping)
}

/// In every title a loop record's activity is its scale function's active
/// bit alone (`SoundWorld::activity_unavailable`): the function's `turn off
/// with` is already in that bit, so no owner, placed, standalone or a
/// variant child, needs the gate supplied, and none is closed by it.
#[test]
fn a_gated_loop_reads_only_its_scale_functions_activity() {
    let placed = owner(0, [5.0, 0.0, 0.0]);
    let standalone = PlannedOwner { locator: OwnerLocator::Standalone { path: "objects\\a\\a".to_owned() }, level_object: None, ..placed.clone() };
    let child_locator = OwnerLocator::Child { parent: Box::new(placed.locator.clone()), slot: 0 };
    let child = PlannedOwner { locator: child_locator.clone(), level_object: None, ..placed.clone() };
    let views: [(&str, OwnerRef, Vec<PlannedOwner>); 3] = [
        ("placed", OwnerRef::LevelObject(0), vec![placed]),
        ("standalone", OwnerRef::Root, vec![standalone]),
        ("variant child", OwnerRef::Locator(child_locator), vec![bare_owner(0, [5.0, 0.0, 0.0]), child]),
    ];
    for game in [GameId::HaloCe, GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp] {
        for (view, target, owners) in &views {
            let index = owners.len() - 1;
            // `rest`: the scale's value when it is active at rest, its gate
            // included.
            let world_with = |rest: Option<f32>| {
                let mut owners = owners.clone();
                let a = &mut owners[index].attachments[0];
                a.primary_scale = Some("audio".to_owned());
                a.primary_rest = rest;
                a.turn_off_with = Some("alive".to_owned());
                SoundWorld::new(world_id(), one_loop_plan(game, owners))
            };
            let pose = |name: &str, value: f32| OwnerPose { owner: target.clone(), transform: translation(5.0, 0.0, 0.0), markers: Vec::new(), functions: vec![(name.to_owned(), value)], node_zero: None, teleported: false, speed: None };

            let mut world = world_with(Some(0.5));
            let mut clock = WorldClock::new(60.0);
            advance(&mut world, &mut clock, &[], &[]);
            assert!(loop_runs(&world, index), "{game:?} {view}: active at rest, with no gate supplied");
            advance(&mut world, &mut clock, &[pose("audio", f32::NAN)], &[]);
            assert!(!loop_runs(&world, index), "{game:?} {view}: an inactive scale wins over the rest value");
            advance(&mut world, &mut clock, &[pose("audio", 0.0)], &[]);
            assert!(loop_runs(&world, index), "{game:?} {view}: active at zero");

            let mut world = world_with(None);
            let mut clock = WorldClock::new(60.0);
            advance(&mut world, &mut clock, &[pose("alive", 1.0)], &[]);
            assert!(!loop_runs(&world, index), "{game:?} {view}: the gate's own value opens nothing");
            advance(&mut world, &mut clock, &[pose("audio", 0.25)], &[]);
            assert!(loop_runs(&world, index), "{game:?} {view}: the scale's does");
        }
    }
}

/// In every title an inactive function an ancestor answers for closes the
/// child's loop too, though it runs at rest: whether the ancestor is an
/// owner of its own or a silent one the host supplies by locator.
#[test]
fn an_inactive_ancestor_function_wins_over_the_childs_rest_value() {
    let vehicle = bare_owner(0, [5.0, 0.0, 0.0]);
    let turret = OwnerLocator::Child { parent: Box::new(vehicle.locator.clone()), slot: 0 };
    let light = OwnerLocator::Child { parent: Box::new(turret.clone()), slot: 0 };
    let mut child = PlannedOwner { locator: light.clone(), level_object: None, ..owner(1, [5.0, 0.0, 0.0]) };
    child.attachments[0].primary_scale = Some("audio".to_owned());
    child.attachments[0].primary_rest = Some(0.5);
    for game in [GameId::HaloCe, GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp] {
        for silent in [false, true] {
            let mut p = (*one_loop_plan(game, vec![vehicle.clone(), child.clone()])).clone();
            let ancestor = if silent { &turret } else { &vehicle.locator };
            p.function_sources.insert(light.clone(), vec![("audio".to_owned(), ancestor.clone())]);
            let mut world = SoundWorld::new(world_id(), Arc::new(p));
            let mut clock = WorldClock::new(60.0);
            advance(&mut world, &mut clock, &[], &[]);
            assert!(loop_runs(&world, 1), "{game:?} silent {silent}: active at rest");
            for (value, runs) in [(f32::NAN, false), (0.25, true)] {
                let functions = vec![("audio".to_owned(), value)];
                let mut poses = Vec::new();
                if silent {
                    world.set_object_functions(&turret, &functions);
                } else {
                    poses.push(OwnerPose { owner: OwnerRef::LevelObject(0), transform: translation(5.0, 0.0, 0.0), markers: Vec::new(), functions, node_zero: None, teleported: false, speed: None });
                }
                advance(&mut world, &mut clock, &poses, &[]);
                assert_eq!(loop_runs(&world, 1), runs, "{game:?} silent {silent}: {value}");
            }
        }
    }
}

/// In every title a variant child's and a held weapon's loop follows the
/// live value of its own function, off as well as on, while its root's pose
/// carries none of it. Control: the root's function of the same name does
/// not reach it.
#[test]
fn a_nested_objects_own_function_opens_and_closes_its_loop() {
    let vehicle = bare_owner(0, [5.0, 0.0, 0.0]);
    for slot in [0, crate::sound::sound_scene::held_weapon_slot(crate::sound::sound_scene::HeldHand::Primary)] {
        let locator = OwnerLocator::Child { parent: Box::new(vehicle.locator.clone()), slot };
        let mut child = PlannedOwner { locator: locator.clone(), level_object: None, ..owner(1, [5.0, 0.0, 0.0]) };
        child.attachments[0].primary_scale = Some("audio".to_owned());
        child.attachments[0].primary_rest = Some(0.5);
        for game in [GameId::HaloCe, GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp] {
            let mut world = SoundWorld::new(world_id(), one_loop_plan(game, vec![vehicle.clone(), child.clone()]));
            let mut clock = WorldClock::new(60.0);
            let root = |value: f32| OwnerPose { owner: OwnerRef::LevelObject(0), transform: translation(5.0, 0.0, 0.0), markers: Vec::new(), functions: vec![("audio".to_owned(), value)], node_zero: None, teleported: false, speed: None };
            advance(&mut world, &mut clock, &[root(f32::NAN)], &[]);
            assert!(loop_runs(&world, 1), "{game:?} slot {slot}: its rest value, whatever the root's is");
            for (value, runs) in [(f32::NAN, false), (0.25, true)] {
                world.set_object_functions(&locator, &[("Audio".to_owned(), value)]);
                advance(&mut world, &mut clock, &[root(if runs { f32::NAN } else { 1.0 })], &[]);
                assert_eq!(loop_runs(&world, 1), runs, "{game:?} slot {slot}: {value}");
            }
        }
    }
}

/// F1a: an unsupplied scale function evaluates to the attachment's authored
/// rest result when the plan has one; with its `turn off with` off it has
/// none, and the loop waits for the scale.
#[test]
fn rest_values_and_turn_off_with_gate_the_loop() {
    let mut rested = owner(0, [5.0, 0.0, 0.0]);
    rested.attachments[0].primary_scale = Some("engine_power".to_owned());
    rested.attachments[0].primary_rest = Some(0.25);
    let mut world = SoundWorld::new(world_id(), plan(vec![rested]));
    let mut clock = WorldClock::new(60.0);
    let first = advance(&mut world, &mut clock, &[], &[]);
    assert_eq!(starts(&first).len(), 1, "the authored rest value is active");
    let owner0 = &world.owners[0];
    let l = owner0.loops[0].as_ref().expect("the loop");
    assert_eq!(SoundWorld::loop_inputs(owner0, l).scale, 0.25);

    let mut seated = owner(0, [5.0, 0.0, 0.0]);
    seated.attachments[0].primary_scale = Some("engine_power".to_owned());
    seated.attachments[0].turn_off_with = Some("driver_seat_occupied".to_owned());
    let mut world = SoundWorld::new(world_id(), plan(vec![seated]));
    let mut clock = WorldClock::new(60.0);
    let empty = advance(&mut world, &mut clock, &[], &[]);
    assert!(starts(&empty).is_empty(), "an empty seat keeps the engine silent");
    assert!(recorded(&world, SilenceReason::InputUnavailable).iter().any(|d| d.contains("turn off with")));
    let pose = OwnerPose { owner: OwnerRef::LevelObject(0), transform: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 5.0, 0.0, 0.0], markers: Vec::new(), functions: vec![("engine_power".to_owned(), 0.0)], node_zero: None, teleported: false, speed: None };
    let occupied = advance(&mut world, &mut clock, &[pose], &[]);
    assert_eq!(starts(&occupied).len(), 1, "an occupied seat at zero is active");
}

/// F1a: loop contexts get the shared masks only where the title shares them.
#[test]
fn shared_histories_are_lent_only_to_halo_2() {
    let mut shared = SharedHistories::default();
    assert!(SharedHistories::lend(GameId::Halo2, &mut shared).is_some());
    assert!(SharedHistories::lend(GameId::Halo3, &mut shared).is_none());
}

/// F4: the world hands the controller the original Halo 2 loop; the
/// controller makes the remastered peer itself.
#[test]
fn looping_for_keeps_the_original_halo_2_loop() {
    let game = GameId::Halo2;
    let mut p = SoundPlan::empty(game);
    let mut legacy = (*looping_in(game, "sound\\legacy", "sound\\ac_body")).clone();
    legacy.remastered = Some("sound\\legacy_r".to_owned());
    p.insert_looping(Arc::new(legacy));
    p.insert_looping(looping_in(game, "sound\\legacy_r", "sound\\ac_body"));
    p.settings.h2_remastered = true;
    let world = SoundWorld::new(world_id(), Arc::new(p));
    assert_eq!(world.looping_for("sound\\legacy").map(|l| l.path.clone()).as_deref(), Some("sound\\legacy"));
}

/// F4: a sound scenery cylinder or pill is heard from its axis
/// (spatial.md "Shapes").
#[test]
fn sound_scenery_volumes_place_the_voice_on_their_axis() {
    use crate::sound::sound_scenery::SoundVolume;
    for (volume, above_audible) in [(SoundVolume::Cylinder { height: 2.0 }, false), (SoundVolume::Pill { height: 2.0 }, true)] {
        let mut scenery = bare_owner(0, [0.0; 3]);
        scenery.sound_scenery = Some((volume, None));
        let mut world = SoundWorld::new(world_id(), plan(vec![scenery]));
        let mut clock = WorldClock::new(60.0);
        advance(&mut world, &mut clock, &[], &[]);
        let body = world.plan.sound("sound\\ac_body").expect("body");
        let kind = RequestKind::Loop { owner: 0, slot: 0 };
        world.listener.position = [3.0, 0.0, 1.0];
        let (beside, audible) = world.place(&body, [0.0; 3], &kind, None, None);
        assert!(audible);
        assert!((beside.distance - 3.0).abs() < 1e-5, "{volume:?}: measured to the axis, {}", beside.distance);
        world.listener.position = [0.0, 0.0, 5.0];
        let (above, audible) = world.place(&body, [0.0; 3], &kind, None, None);
        assert_eq!(audible, above_audible, "{volume:?}");
        if above_audible {
            assert!((above.distance - 3.0).abs() < 1e-5, "a pill measures to its cap");
        } else {
            assert_eq!(above.gain, 0.0, "beyond a flat cylinder's end: out of reach");
        }
    }
}

/// Contract 2: the emitter's facing reaches the session in listener space.
#[test]
fn place_reports_the_emitter_facing_in_listener_space() {
    let mut turned = bare_owner(0, [0.0; 3]);
    // Forward +y (the listener's left), left −x, up +z.
    turned.transform = [0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 5.0, 0.0, 0.0];
    let mut world = SoundWorld::new(world_id(), plan(vec![turned]));
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    let body = world.plan.sound("sound\\ac_body").expect("body");
    let (spatial, _) = world.place(&body, [5.0, 0.0, 0.0], &RequestKind::Impulse { owner: Some(0), marker: None }, None, None);
    assert!((spatial.facing[0]).abs() < 1e-6 && (spatial.facing[1] - 1.0).abs() < 1e-6 && spatial.facing[2].abs() < 1e-6, "{:?}", spatial.facing);
    assert_eq!(spatial.obstruction, 0.0, "no obstruction world: unobstructed");
}

fn cue_plan(game: GameId, flags: &[&str], player: bool) -> Arc<SoundPlan> {
    use crate::sound::game_sound::{AnimationSoundCue, AnimationSounds};
    let mut p = SoundPlan::empty(game);
    p.insert_sound(sound_in(game, "sound\\fx_body", 3, None));
    let cue = AnimationSoundCue {
        graph: "g".to_owned(),
        animation: 0,
        animation_name: "a".to_owned(),
        frame: 10,
        sound: "sound\\fx_body".to_owned(),
        marker: None,
        ordinal: 0,
        source: "graph",
        flags: flags.iter().map(|f| (*f).to_owned()).collect(),
        footstep: false,
    };
    p.animation_sounds.insert("g".to_owned(), Arc::new(AnimationSounds { cues: vec![cue], ..AnimationSounds::default() }));
    let mut root = bare_owner(0, [0.0; 3]);
    root.locator = OwnerLocator::Standalone { path: "objects\\characters\\masterchief\\masterchief".to_owned() };
    root.level_object = None;
    root.kind = Some(ObjectTypeKey::from(ObjectType::Biped));
    p.owners = vec![root];
    p.settings.player_controlled = player;
    Arc::new(p)
}

/// F4: an animation cue passes its permission checks before it plays: a
/// player's unit needs `allow on player` (object-cues.md).
#[test]
fn animation_cues_pass_their_permission_checks() {
    let cue = || StepEventKind::AnimationCue { graph: "g".to_owned(), animation: 0, frame: 10, table: crate::game::world_clock::AnimationCueTable::Sound, index: 0, reverse: false };
    for (flags, player, plays) in [(&[][..], true, false), (&["allow on player"][..], true, true), (&[][..], false, true)] {
        let mut world = SoundWorld::new(world_id(), cue_plan(GameId::Halo2, flags, player));
        let mut clock = WorldClock::new(60.0);
        advance(&mut world, &mut clock, &[], &[]);
        let batch = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, cue())]);
        assert_eq!(start_ops(&batch).len(), usize::from(plays), "{flags:?} player {player}: {:?}", batch.ops);
        assert_eq!(recorded(&world, SilenceReason::Disabled).iter().any(|d| d.contains("allow on player")), !plays);
    }
}

/// F4: a footstep takes the owner's own table first; Halo CE and Halo 2
/// (`0x8B22F0`: the biped's table alone) have no global fallback.
#[test]
fn footsteps_prefer_the_owners_own_table() {
    let one = |tag: &str| vec![FootstepPart { slot: 0, effect: false, tag: tag.to_owned() }];
    let first = |parts: Vec<FootstepPart>| parts.first().map(|p| p.tag.clone());
    for game in [GameId::Halo3, GameId::HaloCe, GameId::Halo2] {
        let mut p = SoundPlan::empty(game);
        p.footsteps.insert(("dirt".to_owned(), 0), one("sound\\global_dirt"));
        p.owner_footsteps.insert(("sound\\ac".to_owned(), "dirt".to_owned(), 0), one("sound\\own_dirt"));
        p.owner_footsteps.insert(("sound\\ac".to_owned(), "dirt".to_owned(), 1), one("sound\\own_dirt_run"));
        let mut other = bare_owner(1, [0.0; 3]);
        other.definition = Some("objects\\other".to_owned());
        p.owners = vec![bare_owner(0, [0.0; 3]), other];
        let mut world = SoundWorld::new(world_id(), Arc::new(p));
        let mut clock = WorldClock::new(60.0);
        advance(&mut world, &mut clock, &[], &[]);
        assert_eq!(first(world.footstep_for(0, "Dirt", 0)).as_deref(), Some("sound\\own_dirt"));
        assert_eq!(first(world.footstep_for(0, "Dirt", 1)).as_deref(), Some("sound\\own_dirt_run"), "the run row");
        assert!(world.footstep_for(1, "dirt", 1).is_empty(), "a missing gait does not fall back to walk");
        let fallback = first(world.footstep_for(1, "dirt", 0));
        if matches!(game, GameId::HaloCe | GameId::Halo2) {
            assert_eq!(fallback, None, "{game:?}: no table, no footstep");
        } else {
            assert_eq!(fallback.as_deref(), Some("sound\\global_dirt"));
        }
    }
}

/// footfalls.md "ODST": while it rains (atmosphere flag 0x8) concrete takes
/// its wet substitute; dry, or with no substitute, it stays.
#[test]
fn odst_footsteps_take_the_rain_material_while_it_rains() {
    let one = |tag: &str| vec![FootstepPart { slot: 0, effect: false, tag: tag.to_owned() }];
    let first = |parts: Vec<FootstepPart>| parts.first().map(|p| p.tag.clone());
    let mut p = SoundPlan::empty(GameId::Halo3Odst);
    p.footsteps.insert(("hard_terrain_concrete".to_owned(), 0), one("sound\\concrete"));
    p.footsteps.insert(("wet_concrete".to_owned(), 0), one("sound\\wet"));
    p.footsteps.insert(("dirt".to_owned(), 0), one("sound\\dirt"));
    p.rain_materials.insert("hard_terrain_concrete".to_owned(), "wet_concrete".to_owned());
    p.owners = vec![bare_owner(0, [0.0; 3])];
    let mut world = SoundWorld::new(world_id(), Arc::new(p));
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    assert_eq!(first(world.footstep_for(0, "hard_terrain_concrete", 0)).as_deref(), Some("sound\\concrete"), "dry");
    world.raining = true;
    assert_eq!(first(world.footstep_for(0, "Hard_Terrain_Concrete", 0)).as_deref(), Some("sound\\wet"), "raining");
    assert_eq!(first(world.footstep_for(0, "dirt", 0)).as_deref(), Some("sound\\dirt"), "no substitute");
}

/// footfalls.md (audit group 0 footfalls #11): a foot contact submits every
/// slot on its own: the sounds post (primary and the secondary movement
/// foley: two starts), the effects block's slot goes to the host's effect
/// path.
#[test]
fn a_footstep_submits_every_slot() {
    let mut p = SoundPlan::empty(GAME);
    p.insert_sound(sound("sound\\step", 1));
    p.insert_sound(sound("sound\\foley", 1));
    let effect = crate::sound::game_sound::EffectSound {
        effect: "fx\\dust".to_owned(),
        event: 0,
        part: 0,
        sound: "sound\\step".to_owned(),
        looping: false,
        location: None,
        delay_s: (0.0, 0.0),
        via: Vec::new(),
        world_space: false,
        type_scales: [false; 2],
    };
    p.effect_sounds.insert("fx\\dust".to_owned(), Arc::new(vec![effect]));
    p.owner_footsteps.insert(
        ("sound\\ac".to_owned(), "dirt".to_owned(), 0),
        vec![
            FootstepPart { slot: 0, effect: false, tag: "sound\\step".to_owned() },
            FootstepPart { slot: 2, effect: false, tag: "sound\\foley".to_owned() },
            FootstepPart { slot: 0, effect: true, tag: "fx\\dust".to_owned() },
        ],
    );
    let mut sounds = crate::sound::game_sound::AnimationSounds::default();
    sounds.cues.push(crate::sound::game_sound::AnimationSoundCue {
        graph: "g".to_owned(),
        animation: 0,
        animation_name: "combat:walk".to_owned(),
        frame: 10,
        sound: String::new(),
        marker: None,
        ordinal: 0,
        source: "graph",
        flags: vec!["left foot".to_owned()],
        footstep: true,
    });
    p.animation_sounds.insert("g".to_owned(), Arc::new(sounds));
    let mut o = bare_owner(0, [0.0; 3]);
    o.animation_graph = Some("g".to_owned());
    p.owners = vec![o];
    p.settings.footstep_material = Some("dirt".to_owned());
    let mut world = SoundWorld::new(world_id(), Arc::new(p));
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    let cue = StepEventKind::AnimationCue { graph: "g".to_owned(), animation: 0, frame: 10, table: crate::game::world_clock::AnimationCueTable::Sound, index: 0, reverse: false };
    let batch = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, cue)]);
    assert_eq!(start_ops(&batch).len(), 2, "the primary and the foley: {:?}", batch.ops);
    let effects = world.take_device_effects();
    assert_eq!(effects.len(), 1, "{effects:?}");
    assert_eq!((effects[0].effect.as_str(), effects[0].edge.as_str()), ("fx\\dust", FOOTSTEP_EFFECT_EDGE));
}

/// W6: an animation's effect cue (`AnimationCueTable::Effect`) passes the
/// cue permissions and hands its effect to the host at the cue's marker;
/// once the host runs it on the effect clock, its sound part plays on the
/// owner at that marker. One crossing, one run.
#[test]
fn an_animation_effect_cue_runs_its_effect_once_and_its_sound_plays() {
    use crate::effects::effect_step_events::EffectClock;
    use crate::effects::effects::times::EffectTimes;
    use crate::game::world_clock::AnimationCueTable;
    let mut p = SoundPlan::empty(GAME);
    p.insert_sound(sound("sound\\shot", 1));
    let part = crate::sound::game_sound::EffectSound {
        effect: "fx\\muzzle".to_owned(),
        event: 0,
        part: 0,
        sound: "sound\\shot".to_owned(),
        looping: false,
        location: None,
        delay_s: (0.0, 0.0),
        via: Vec::new(),
        world_space: false,
        type_scales: [false; 2],
    };
    p.effect_sounds.insert("fx\\muzzle".to_owned(), Arc::new(vec![part]));
    let mut sounds = crate::sound::game_sound::AnimationSounds::default();
    sounds.effect_cues.push(crate::sound::game_sound::AnimationSoundCue {
        graph: "g".to_owned(),
        animation: 0,
        animation_name: "fire".to_owned(),
        frame: 4,
        sound: "fx\\muzzle".to_owned(),
        marker: Some("muzzle".to_owned()),
        ordinal: 0,
        source: "graph",
        flags: Vec::new(),
        footstep: false,
    });
    p.animation_sounds.insert("g".to_owned(), Arc::new(sounds));
    let mut o = bare_owner(0, [0.0; 3]);
    o.animation_graph = Some("g".to_owned());
    o.markers = vec![("muzzle".to_owned(), [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0])];
    o.markers_known = true;
    p.owners = vec![o];
    let mut world = SoundWorld::new(world_id(), Arc::new(p));
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    let cue = StepEventKind::AnimationCue { graph: "g".to_owned(), animation: 0, frame: 4, table: AnimationCueTable::Effect, index: 0, reverse: false };
    let crossed = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, cue)]);
    assert!(start_ops(&crossed).is_empty(), "the cue itself plays nothing: its effect does");
    let requests = world.take_device_effects();
    assert_eq!(requests.len(), 1, "one crossing, one run: {requests:?}");
    let request = requests[0].clone();
    assert_eq!((request.effect.as_str(), request.edge.as_str(), request.marker.as_deref()), ("fx\\muzzle", ANIMATION_EFFECT_EDGE, Some("muzzle")));
    // The host runs it once on the effect clock from the cue's tick.
    let mut effects = EffectClock::default();
    effects.start_effect_scaled(request.owner, request.child, &request.effect, EffectTimes::of_events(&[([0.0, 0.0], [0.5, 0.5])], false), request.at, 60.0, request.position, request.marker);
    let step = clock.advance_ticks(6);
    let mut events = StepEvents::default();
    effects.events(&step, &mut events);
    let input = SoundStep { step, listener: ListenerState::default(), listener_teleported: false, listener_cluster: ListenerCluster::default(), owners: &[], removed: &[], events: &events, weather: None, raining: None, underwater: None, skipped: &[] };
    let batch = world.advance(&input);
    let starts = start_ops(&batch);
    assert_eq!(starts.len(), 1, "{:?}", batch.ops);
    // The onset is the run's start: the step after the cue (the host
    // starts the run from the request the cue's step made).
    assert_eq!(starts[0].2.tick, step.from);
    assert!(world.take_device_effects().is_empty());
}

/// effect-producers.md #8: an effect run's event-bound loop slot plays at
/// the run's A scale; an unbound slot at 1.
#[test]
fn bound_effect_loops_take_the_runs_a_scale() {
    let l = |event: u16, scale: Option<f32>| OwnerLoop {
        ordinal: 0,
        producer: ProducerKind::Effect,
        looping: looping("sound\\ac_loop", "sound\\ac_body"),
        controller: LoopingSoundController::new(looping("sound\\ac_loop", "sound\\ac_body"), 1),
        marker: None,
        primary_scale: None,
        alternate_function: None,
        primary_rest: None,
        alternate_rest: None,
        effect: Some(EffectSlot { instance: 0, slot: 0, event }),
        fixed_scale: scale,
        stopping: false,
        waiting: None,
        combined: Combined::No,
    };
    let mut world = SoundWorld::new(world_id(), plan(vec![bare_owner(0, [0.0; 3])]));
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    let o = &world.owners[0];
    assert_eq!(SoundWorld::loop_inputs(o, &l(0, Some(0.375))).scale, 0.375);
    assert_eq!(SoundWorld::loop_inputs(o, &l(u16::MAX, Some(1.0))).scale, 1.0);
    assert_eq!(SoundWorld::loop_inputs(o, &l(0, None)).scale, 1.0);
    // The world keeps the run's scale from its `EffectStarted` and forgets
    // it at the run's end.
    let started = StepEventKind::EffectStarted { effect: "fx\\a".to_owned(), event: 0, part: 0, instance: 4, scale: Some(0.375), power: None, marker: None };
    let _ = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, started)]);
    assert_eq!(world.effect_scales.get(&EffectKey { owner: 0, instance: 4 }), Some(&0.375));
    let ended = StepEventKind::EffectEnded { effect: "fx\\a".to_owned(), cancelled: false, instance: 4 };
    let _ = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, ended)]);
    assert!(world.effect_scales.is_empty());
}

/// An attachment's loop plays its alternate while its alternate function is
/// above 0.5 (Reach Sapien `0x1411A1320`), and only then: an inactive
/// function reads 0, one the host never sent its rest value, and a loop
/// with no such function always plays its normal loop.
#[test]
fn an_attachments_alternate_function_switches_above_a_half() {
    let mut attached = owner(0, [5.0, 0.0, 0.0]);
    attached.attachments[0].alternate_function = Some("Abs_Throttle".to_owned());
    let alternate = |attached: &PlannedOwner, functions: &[(&str, f32)]| {
        let mut world = SoundWorld::new(world_id(), plan(vec![attached.clone()]));
        let mut clock = WorldClock::new(60.0);
        let pose = OwnerPose {
            owner: OwnerRef::LevelObject(0),
            transform: attached.transform,
            markers: Vec::new(),
            functions: functions.iter().map(|(name, value)| ((*name).to_owned(), *value)).collect(),
            node_zero: None,
            teleported: false,
            speed: None,
        };
        advance(&mut world, &mut clock, &[pose], &[]);
        let o = &world.owners[0];
        let l = o.loops.iter().flatten().next().expect("the attachment's loop runs");
        SoundWorld::loop_inputs(o, l).alternate
    };
    for (value, expected) in [(0.0, false), (0.5, false), (0.51, true), (1.0, true), (f32::NAN, false)] {
        assert_eq!(alternate(&attached, &[("abs_throttle", value)]), expected, "{value}");
    }
    assert!(!alternate(&attached, &[]), "nothing answers the name");
    attached.attachments[0].alternate_rest = Some(1.0);
    assert!(alternate(&attached, &[]), "the authored rest value");
    attached.attachments[0].alternate_function = None;
    assert!(!alternate(&attached, &[("abs_throttle", 1.0)]));
}

/// ce-listener-velocity.md: the snapshot keeps each live voice's pitch
/// terms apart.
#[test]
fn the_snapshot_traces_each_voices_pitch_terms() {
    let mut world = SoundWorld::new(world_id(), plan(vec![owner(0, [10.0, 0.0, 0.0])]));
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    advance(&mut world, &mut clock, &[], &[]);
    let snapshot = world.snapshot();
    assert!(!snapshot.voices.is_empty(), "{snapshot:?}");
    assert!(snapshot.voices.iter().all(|v| v.doppler.distance_factor == crate::sound::game_sound_spatialization::METERS_PER_WORLD_UNIT && v.doppler.doppler_factor == 1.0));
}

/// Audit group 0 coverage #2: an owner whose definition has contact, AI or
/// seat producers records once that no simulation drives them.
#[test]
fn unsimulated_producers_are_recorded_once_per_owner() {
    let mut unit = bare_owner(0, [0.0; 3]);
    unit.kind = Some(crate::sound::sound_scene::ObjectTypeKey::from(crate::objects::object_placement::ObjectType::Biped));
    unit.material_effects = Some("fx\\material_effects\\biped".to_owned());
    let mut world = SoundWorld::new(world_id(), plan(vec![unit, bare_owner(1, [0.0; 3])]));
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    advance(&mut world, &mut clock, &[], &[]);
    let unavailable = recorded(&world, SilenceReason::InputUnavailable);
    let count = |needle: &str| unavailable.iter().filter(|d| d.contains(needle)).count();
    assert_eq!(count("contact"), 1, "{unavailable:?}");
    assert_eq!(count("AI and dialogue"), 1, "{unavailable:?}");
    assert_eq!(count("seat"), 1, "{unavailable:?}");
}

fn wwise_plan() -> SoundPlan {
    use crate::sound::sound_definitions::SoundEvents;
    let game = GameId::Halo4;
    let mut plan = SoundPlan::empty(game);
    plan.tags_root = std::path::PathBuf::from("/kit/tags");
    let mut start = SoundDefinition::empty("sound\\ac_in", game);
    start.events = SoundEvents { event: Some("play_ac".to_owned()), player_event: None, fallback_event: None, ..SoundEvents::default() };
    plan.insert_sound(Arc::new(start));
    let mut l = (*looping("sound\\ac_loop", "sound\\ac_body")).clone();
    l.game = game;
    l.wwise = true;
    if let Some(track) = l.tracks.first_mut() {
        track.r#in = Some("sound\\ac_in".to_owned());
    }
    plan.insert_looping(Arc::new(l));
    plan
}

/// F3: the step sends a Wwise loop's parameters after the controllers, and
/// the bank load names the level's scenario (contract 1).
#[test]
fn the_step_updates_wwise_loops_and_loads_the_scenarios_banks() {
    use crate::sound::sound_media::wwise_short_id;
    let mut plan = wwise_plan();
    plan.scenario = Some("levels\\a\\a".to_owned());
    let mut powered = owner(0, [5.0, 0.0, 0.0]);
    powered.attachments[0].primary_scale = Some("power".to_owned());
    plan.owners = vec![powered];
    let mut world = SoundWorld::new(world_id(), Arc::new(plan));
    let mut clock = WorldClock::new(60.0);
    let first = advance(&mut world, &mut clock, &[], &[]);
    assert!(first.ops.iter().any(|op| matches!(op, SoundOp::LoadBanks { scenario: Some(s), .. } if s == "levels\\a\\a")));
    // Contract 3: every postable Wwise sound, and the active zone set.
    assert!(first.ops.iter().any(|op| matches!(op, SoundOp::LoadBanks { sounds, zone_set: None, .. } if sounds == &vec!["sound\\ac_in".to_owned()])), "{:?}", first.ops);
    let pose = OwnerPose { owner: OwnerRef::LevelObject(0), transform: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 5.0, 0.0, 0.0], markers: Vec::new(), functions: vec![("power".to_owned(), 0.5)], node_zero: None, teleported: false, speed: None };
    let batch = advance(&mut world, &mut clock, &[pose], &[]);
    assert!(
        batch.ops.iter().any(|op| matches!(op, SoundOp::SetGameParameter { parameter, value, .. } if *parameter == wwise_short_id("looping_scale") && *value == 0.5)),
        "{:?}",
        batch.ops
    );
}

/// g0:44 / g0:78 (b): the player wet scalar is published as its own op
/// (the runtime applies it to player emitters' game-aux output); no
/// emitter gets rows of its own, scaled or not.
#[test]
fn the_player_wet_scalar_is_published_not_folded_into_sends() {
    use crate::sound::sound_environment_state::{RoomPreset, RoomTarget};
    let mut plan = wwise_plan();
    let mut root = bare_owner(0, [0.0; 3]);
    root.locator = OwnerLocator::Standalone { path: "objects\\characters\\spartan\\spartan".to_owned() };
    root.level_object = None;
    root.kind = Some(ObjectTypeKey::from(ObjectType::Biped));
    plan.owners = vec![root];
    plan.settings.player_controlled = true;
    let mut world = SoundWorld::new(world_id(), Arc::new(plan));
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    let hallway = RoomTarget { preset: RoomPreset::Aux { bus: 7, wet: 1.0, player_wet: 0.3, environment: "env\\hallway".into() }, interpolation_s: 1.0, arc: None, image: None, ce: None };
    world.environment.rooms.update(GameId::Halo4, &[hallway], 10.0);
    let scalars = |batch: &SoundBatch| batch.ops.iter().filter_map(|op| if let SoundOp::SetPlayerWetScalar { scalar } = op { Some(*scalar) } else { None }).collect::<Vec<_>>();
    let own_rows = |batch: &SoundBatch| batch.ops.iter().any(|op| matches!(op, SoundOp::SetAuxSends { owner: Some(_), .. }));
    let mut batch = SoundBatch::new(world_id());
    world.publish_player_sends(true, &mut batch);
    assert_eq!(scalars(&batch), vec![0.3]);
    assert!(!own_rows(&batch), "{:?}", batch.ops);
    let mut same = SoundBatch::new(world_id());
    world.publish_player_sends(false, &mut same);
    assert!(scalars(&same).is_empty(), "unchanged: nothing republished");
}

/// g0:44: an emitter playing a `radio combo voice` sound is marked once.
#[test]
fn a_radio_combo_sound_marks_its_emitter_once() {
    let mut plan = wwise_plan();
    plan.owners = vec![bare_owner(0, [0.0; 3])];
    let mut world = SoundWorld::new(world_id(), Arc::new(plan));
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    let id = world.owners[0].id;
    let mut sound = SoundDefinition::empty("radio", GameId::Halo4);
    sound.flags.radio_combo_voice = true;
    let role = RoleId { owner: id, producer: ProducerKind::Animation, ordinal: 0, part: 0 };
    let request = world.requests.allocate();
    world.live.insert(request, LiveRequest::new(RequestKind::Impulse { owner: Some(0), marker: None }, role, Arc::new(sound), None, [0.0; 3], false));
    let marks = |batch: &SoundBatch| batch.ops.iter().filter_map(|op| if let SoundOp::SetRadioCombo { owner, on } = op { Some((*owner, *on)) } else { None }).collect::<Vec<_>>();
    let mut batch = SoundBatch::new(world_id());
    world.publish_player_sends(false, &mut batch);
    assert_eq!(marks(&batch), vec![(id, true)]);
    let mut again = SoundBatch::new(world_id());
    world.publish_player_sends(false, &mut again);
    assert!(marks(&again).is_empty());
}

// ---- Wave 3 (2026-12-16) ----

fn starts_with_voice(batch: &SoundBatch) -> Vec<(RequestId, VoiceParams)> {
    start_ops(batch).into_iter().map(|(r, _, _, v)| (r, v)).collect()
}

fn ended(request: RequestId) -> PlaybackFeedback {
    PlaybackFeedback::Ended { request, reason: SilenceReason::NaturalEnd, frame: 0 }
}

/// Admission (sound_admission): a speaker's new line takes the channel of
/// its old one on the same owner (Halo 3 stop reason 13), recorded with the
/// incumbent and the rule.
#[test]
fn a_speakers_new_line_displaces_the_old_one() {
    let mut class = SoundClass::unlimited(0, "unit_dialog", 1.0, 50.0);
    class.is_speech = true;
    let plan = effect_plan(GAME, vec![effect_part("fx\\a", 0, 0, "sound\\fx_body", false)], vec![bare_owner(0, [0.0; 3])], vec![class]);
    let mut world = SoundWorld::new(world_id(), plan);
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    let first = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, entered("fx\\a", 0, 0))]);
    let line = start_ops(&first)[0].0;
    let second = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, entered("fx\\a", 0, 1))]);
    assert_eq!(start_ops(&second).len(), 1);
    assert_eq!(cancelled(&second), vec![line], "the old line stops");
    assert!(recorded(&world, SilenceReason::GameLimit).iter().any(|d| d.contains("speaker") && d.contains("13")), "{:?}", recorded(&world, SilenceReason::GameLimit));
}

/// Admission: an ended request gives its channel back (released on
/// `Ended`), so a full per-tag limit admits the next one at once.
#[test]
fn an_ended_one_shot_frees_its_limit() {
    let mut class = SoundClass::unlimited(0, "object_impacts", 1.0, 50.0);
    class.max_sounds_per_tag = 1;
    class.preemption_time_ms = 60_000;
    let plan = effect_plan(GAME, vec![effect_part("fx\\a", 0, 0, "sound\\fx_body", false)], vec![bare_owner(0, [0.0; 3]), bare_owner(1, [1.0, 0.0, 0.0])], vec![class]);
    let mut world = SoundWorld::new(world_id(), plan);
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    let first = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, entered("fx\\a", 0, 0))]);
    let request = start_ops(&first)[0].0;
    let refused = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(1, entered("fx\\a", 0, 1))]);
    assert!(start_ops(&refused).is_empty(), "the tag is full and its incumbent young");
    world.feedback(&[ended(request)]);
    let after = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(1, entered("fx\\a", 0, 2))]);
    assert_eq!(start_ops(&after).len(), 1, "the ended incumbent freed the tag");
    assert!(cancelled(&after).is_empty());
}

/// Readiness before admission (reach-impulses.md #1 and #6,
/// reach-channels.md #2): a request the session reports pending gives its
/// channel back; a new one-shot of a pending recording is held with no
/// channel and evicts nothing; when the recording is ready each asks
/// admission then, in request order.
#[test]
fn a_pending_recording_waits_outside_admission() {
    let mut class = SoundClass::unlimited(0, "object_impacts", 1.0, 50.0);
    class.max_sounds_per_tag = 1;
    class.preemption_time_ms = 60_000;
    let plan = effect_plan(GAME, vec![effect_part("fx\\a", 0, 0, "sound\\fx_body", false)], vec![bare_owner(0, [0.0; 3]), bare_owner(1, [1.0, 0.0, 0.0])], vec![class]);
    let media: Vec<MediaId> = plan.sounds["sound\\fx_body"].media.iter().map(|m| m.id).collect();
    let mut world = SoundWorld::new(world_id(), plan);
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    let first = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, entered("fx\\a", 0, 0))]);
    let request = start_ops(&first)[0].0;
    let own = first.ops.iter().find_map(|op| if let SoundOp::Start { request: r, pieces, .. } = op { (*r == request).then(|| pieces[0].media) } else { None }).expect("its piece");
    // The session misses its recording; the sound's others are pending too
    // (as if other requests had reported them).
    world.feedback(&[PlaybackFeedback::Pending { request, media: own }]);
    world.media_pending.extend(media.iter().copied());
    assert!(!world.live[&request].channel, "a pending request holds no channel");
    // The tag's one place is free, but the recording is pending: held.
    let held = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(1, entered("fx\\a", 0, 1))]);
    assert!(start_ops(&held).is_empty(), "held until ready");
    assert!(held.ops.iter().any(|op| matches!(op, SoundOp::Prefetch { .. })));
    assert!(cancelled(&held).is_empty(), "nothing evicted");
    assert_eq!(world.held.len(), 1);
    // Ready: the earlier request takes the place, the held one is refused.
    let mut started = 0;
    let mut refused_before = recorded(&world, SilenceReason::GameLimit).len();
    let order: Vec<MediaId> = std::iter::once(own).chain(media.iter().copied().filter(|&m| m != own)).collect();
    for &m in &order {
        let ready = world.feedback(&[PlaybackFeedback::MediaReady { media: m, frames: 4800, channels: 1, sample_rate: 48_000 }]);
        started += start_ops(&ready).len();
        assert!(!cancelled(&ready).contains(&request), "the first keeps its start");
        refused_before = refused_before.max(recorded(&world, SilenceReason::GameLimit).len());
    }
    assert!(world.live[&request].channel, "readmitted when ready");
    assert_eq!(started, 0, "the held one-shot is refused: the tag is full");
    assert!(world.held.is_empty());
    assert!(refused_before >= 1);
}

/// Admission: a loop that loses its channel to a stronger one-shot gives
/// its session voice up (the games delete a preempted sound; it is not kept
/// as a silent physical source), and its track starts a new sound that is
/// held without a session voice until a channel frees, then fades back in
/// from a new body sound (Ares `looping_sound_manager.cpp:720–812`). ODST:
/// it keeps a refused sound eligible (`refused_loop_sound_is_lost`; Halo 3
/// deletes it, `a_refused_loop_sound_is_deleted_and_its_track_asks_again`).
#[test]
fn a_displaced_loop_stops_its_voice_and_restarts_when_a_channel_frees() {
    let mut class = SoundClass::unlimited(0, "weapon_fire", 1.0, 50.0);
    class.priority = 5;
    // ODST (Halo 3's pools): 38 logical mono channels, every one a loop.
    let owners: Vec<PlannedOwner> = (0..38u32).map(|i| owner(i, [1.0 + i as f32, 0.0, 0.0])).collect();
    let plan = effect_plan(GameId::Halo3Odst, vec![effect_part("fx\\a", 0, 0, "sound\\fx_body", false)], owners, vec![class]);
    let mut world = SoundWorld::new(world_id(), plan);
    let mut clock = WorldClock::new(60.0);
    let install = advance(&mut world, &mut clock, &[], &[]);
    let loops = starts(&install);
    assert_eq!(loops.len(), 38);
    let far_owner = world.owners[37].id;
    let farthest = loops.iter().find(|(_, role)| role.owner == far_owner).map(|(r, _)| *r).expect("owner 37's loop");
    let shot = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, entered("fx\\a", 0, 0))]);
    let impulse = start_ops(&shot).iter().map(|(r, ..)| *r).find(|r| !loops.iter().any(|(l, _)| l == r)).expect("the impulse");
    assert!(cancelled(&shot).contains(&farthest), "the displaced loop's voice is stopped");
    assert!(!world.live.contains_key(&farthest), "the world forgets the stopped voice");
    assert!(recorded(&world, SilenceReason::GameLimit).iter().any(|d| d.contains("voice stopped")));
    // Its track starts a new sound, refused while the channel is taken: it
    // is held, with nothing sent to the session.
    let waiting = advance(&mut world, &mut clock, &[], &[]);
    let held = world.live.iter().find(|(_, r)| r.held.is_some() && r.role.owner == far_owner).map(|(id, _)| *id).expect("the track's new sound is held");
    assert_ne!(held, farthest);
    assert!(!waiting.ops.iter().any(|op| matches!(op, SoundOp::Start { request, .. } | SoundOp::SetSpatial { request, .. } if *request == held)), "{:?}", waiting.ops);
    // The impulse ends: the held sound takes the freed channel and fades in.
    world.feedback(&[ended(impulse)]);
    let back = advance(&mut world, &mut clock, &[], &[]);
    let fade = back.ops.iter().find_map(|op| if let SoundOp::Start { request, pieces, .. } = op { (*request == held).then(|| pieces[0].fade_in_ms) } else { None });
    assert_eq!(fade, Some(crate::sound::looping_sound_manager::LOOP_COMPONENT_FADE_BACK_IN_MS), "the held start goes out on admission");
    assert!(world.live[&held].channel && world.live[&held].held.is_none());
}

/// A loop refused a channel at its start asks the session for nothing (a
/// silent start would hold a physical source); its start goes out when a
/// channel frees, at that update's placement. ODST, which keeps a refused
/// sound eligible (`refused_loop_sound_is_lost`).
#[test]
fn a_loop_without_a_channel_holds_its_start_until_admitted() {
    let mut class = SoundClass::unlimited(0, "ambient_machinery", 1.0, 50.0);
    class.priority = 5;
    // ODST (Halo 3's pools): 38 logical mono channels; a 39th loop finds none.
    let owners: Vec<PlannedOwner> = (0..39u32).map(|i| owner(i, [1.0 + i as f32, 0.0, 0.0])).collect();
    let plan = effect_plan(GameId::Halo3Odst, vec![effect_part("fx\\a", 0, 0, "sound\\fx_body", false)], owners, vec![class]);
    let mut world = SoundWorld::new(world_id(), plan);
    let mut clock = WorldClock::new(60.0);
    let install = advance(&mut world, &mut clock, &[], &[]);
    let loops = starts(&install);
    assert_eq!(loops.len(), 38, "the 39th start is held");
    let held = world.live.iter().find(|(_, r)| r.held.is_some()).map(|(id, _)| *id).expect("one held loop");
    assert!(!install.ops.iter().any(|op| matches!(op, SoundOp::SetSpatial { request, .. } if *request == held)), "nothing is sent for it");
    // Free a channel: owner 0 goes, and its voice ends.
    let gone = loops.iter().find(|(_, role)| role.owner == world.owners[0].id).map(|(r, _)| *r).expect("owner 0's loop");
    advance(&mut world, &mut clock, &[], &[OwnerRef::LevelObject(0)]);
    world.feedback(&[ended(gone)]);
    let back = advance(&mut world, &mut clock, &[], &[]);
    let started = start_ops(&back);
    let (_, _, _, voice) = started.iter().find(|(r, ..)| *r == held).expect("the held loop starts on admission");
    assert!(voice.spatial.gain > 0.0, "{voice:?}");
    assert!(world.live[&held].held.is_none() && world.live[&held].channel);
}

/// A held loop that is stopped before it is admitted is sent as a start
/// and a cancel together, so the session ends it unstarted and its one
/// `Ended` reaches the controller.
#[test]
fn a_held_loop_stopped_before_admission_starts_and_cancels_together() {
    let mut class = SoundClass::unlimited(0, "ambient_machinery", 1.0, 50.0);
    class.priority = 5;
    let owners: Vec<PlannedOwner> = (0..39u32).map(|i| owner(i, [1.0 + i as f32, 0.0, 0.0])).collect();
    let plan = effect_plan(GameId::Halo3Odst, vec![effect_part("fx\\a", 0, 0, "sound\\fx_body", false)], owners, vec![class]);
    let mut world = SoundWorld::new(world_id(), plan);
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    let held = world.live.iter().find(|(_, r)| r.held.is_some()).map(|(id, _)| *id).expect("one held loop");
    let mut batch = SoundBatch::new(world_id());
    world.route(SoundOp::Queue { request: held, generation: QueueGeneration(1), mode: QueueMode::Append, pieces: Vec::new() }, &mut batch);
    world.route(SoundOp::SetGain { request: held, gain_db: -6.0, ramp_ms: 10.0, curve: None }, &mut batch);
    assert!(batch.ops.is_empty(), "folded into the held start");
    assert_eq!(world.live[&held].held.as_ref().map(|h| (h.generation, h.gain_db)), Some((QueueGeneration(1), Some(-6.0))));
    world.route(SoundOp::Release { request: held, at: world.now, fade_ms: 0.0 }, &mut batch);
    assert!(matches!(batch.ops.as_slice(), [SoundOp::Start { request: a, .. }, SoundOp::Cancel { request: b, fade_ms }] if *a == held && *b == held && *fade_ms == 0.0), "{:?}", batch.ops);
}

/// Halo CE, Halo 2, Halo 3 and Reach delete a track sound admission
/// refuses (`refused_loop_sound_is_lost`: CE `0x881B80` → `0x886030`; H2
/// `0x42C5E0` → `0x4326E0` reason 7; Ares `sound_manager.cpp:3483`; Reach
/// `reach_tag_test` `0x1400c6430` → `0x1400cf7d0` → `0x1400cfcd0`, the
/// loop tracker's `0x14026ed50` clearing the primary): no virtual loop is
/// kept and nothing reaches the session. The track asks again with a new
/// sound at each update, and once a channel frees its body starts with
/// the title's restart fade (CE 2.0 s, `0x884620` at `0x885069`; Halo 3
/// 0.5 s; Reach 0.5 s, `0x140273020` → `0x1400cf660(1, 2, 0.5, …)`).
#[test]
fn a_refused_loop_sound_is_deleted_and_its_track_asks_again() {
    use crate::sound::looping_sound_manager::{HALO1_LOOP_COMMAND_FADE_IN_MS, LOOP_COMPONENT_FADE_BACK_IN_MS, REACH_REENTRY_FADE_MS};
    // Each title's logical mono pool for 3D sounds (`sound_admission`).
    for (game, pool, fade) in [(GameId::Halo3, 38u32, LOOP_COMPONENT_FADE_BACK_IN_MS), (GameId::HaloCe, 26u32, HALO1_LOOP_COMMAND_FADE_IN_MS), (GameId::HaloReach, 36u32, REACH_REENTRY_FADE_MS)] {
        let mut class = SoundClass::unlimited(0, "ambient_machinery", 1.0, 50.0);
        class.priority = 5;
        let owners: Vec<PlannedOwner> = (0..=pool).map(|i| owner(i, [1.0 + i as f32, 0.0, 0.0])).collect();
        let plan = effect_plan(game, vec![effect_part("fx\\a", 0, 0, "sound\\fx_body", false)], owners, vec![class]);
        let mut world = SoundWorld::new(world_id(), plan);
        let mut clock = WorldClock::new(60.0);
        let install = advance(&mut world, &mut clock, &[], &[]);
        let loops = starts(&install);
        assert_eq!(loops.len(), pool as usize, "{game:?}: the last loop finds no channel");
        assert!(world.live.values().all(|r| r.held.is_none()), "{game:?}: no virtual loop");
        assert!(recorded(&world, SilenceReason::GameLimit).iter().any(|d| d.contains("deleted; its track starts a new sound")), "{game:?}");
        let far = world.owners[pool as usize].id;
        assert!(!world.live.values().any(|r| r.role.owner == far), "{game:?}: the refused sound is forgotten");
        // Each update its track asks again, and is refused again.
        let again = advance(&mut world, &mut clock, &[], &[]);
        assert!(start_ops(&again).iter().all(|(_, role, ..)| role.owner != far), "{game:?}: {:?}", again.ops);
        assert!(world.live.values().all(|r| r.held.is_none()), "{game:?}");
        // Free a channel: owner 0 goes, and its voice ends.
        let gone = loops.iter().find(|(_, role)| role.owner == world.owners[0].id).map(|(r, _)| *r).expect("owner 0's loop");
        let removal = advance(&mut world, &mut clock, &[], &[OwnerRef::LevelObject(0)]);
        world.feedback(&[ended(gone)]);
        let following = advance(&mut world, &mut clock, &[], &[]);
        // CE 0x885907–0x885916: a failed tracker clears its channel
        // (0x88607A) before 0x881B80 allocates this scan's new sounds.
        // The later Ended callback must not start a duplicate.
        let (back, other) = if game == GameId::HaloCe { (&removal, &following) } else { (&following, &removal) };
        assert!(!starts(other).iter().any(|(_, role)| role.owner == far));
        let started: Vec<_> = back.ops.iter().filter_map(|op| match op {
            SoundOp::Start { role, pieces, .. } if role.owner == far => Some(pieces.clone()),
            _ => None,
        }).collect();
        assert_eq!(started.len(), 1, "{game:?}: the track's new sound takes the freed channel: {:?}", back.ops);
        assert_eq!(started[0][0].fade_in_ms, fade, "{game:?}: the title's restart fade");
        assert!(started[0].iter().all(|p| p.kind != PieceKind::In), "{game:?}: the body, not `in`");
    }
}

/// Which titles delete a loop's track sound admission refuses
/// ([`refused_loop_sound_is_lost`]): Halo CE, Halo 2, Halo 3 and Reach
/// (`reach_tag_test` `0x1400c6430` → `0x1400cf7d0`); ODST keeps it
/// eligible (voice-onset.md "Exhaustion differs"); Halo 4 and H2AMP admit
/// inside Wwise.
#[test]
fn refused_loop_sound_is_lost_by_title() {
    for game in [GameId::HaloCe, GameId::Halo2, GameId::Halo3, GameId::HaloReach] {
        assert!(refused_loop_sound_is_lost(game), "{game:?}");
    }
    for game in [GameId::Halo3Odst, GameId::Halo4, GameId::Halo2Amp] {
        assert!(!refused_loop_sound_is_lost(game), "{game:?}");
    }
}

/// Halo 2's uncombined fire loops over the per-tag limit (the
/// 01b_spacestation fires): a refused track sound is deleted, not kept
/// virtual (`0x42C5E0` → `0x4326E0` reason 7; `0x4F0F40` clears the
/// track's primary), and the loop creates it again at its next refresh
/// (`0x4F3B30`), so no request ever waits without a session voice.
#[test]
fn halo2_refused_fire_loop_sounds_are_deleted_not_held() {
    let mut world = SoundWorld::new(world_id(), halo2_fire_plan(6, false));
    let mut clock = WorldClock::new(60.0);
    for _ in 0..30 {
        advance(&mut world, &mut clock, &[], &[]);
        assert!(world.live.values().all(|r| r.held.is_none()), "no virtual loop");
    }
    assert!(recorded(&world, SilenceReason::GameLimit).iter().any(|d| d.contains("deleted; its track starts a new sound")));
}

/// Halo 2 deletes a loop the record walk did not refresh (`0x4F2830`); the
/// sound update then finds its tracker failing (`0x4F0C10`) and
/// `0x42D490` stops its track sounds (kind 1–4) but leaves a track impulse
/// (kind 0: here a `fade in at start` track's `in`) playing untracked
/// where it is, its class not stopping with its object.
#[test]
fn halo2_a_deleted_loops_track_impulse_plays_on_untracked() {
    let game = GameId::Halo2;
    let mut p = SoundPlan::empty(game);
    p.insert_sound(sound_in(game, "sound\\ac_body", 3, None));
    p.insert_sound(sound_in(game, "sound\\ac_in", 3, None));
    let mut l = (*looping_in(game, "sound\\ac_loop", "sound\\ac_body")).clone();
    l.tracks[0].r#in = Some("sound\\ac_in".to_owned());
    l.tracks[0].flags.fade_in_at_start = true;
    l.tracks[0].fade_in_s = 2.0;
    p.insert_looping(Arc::new(l));
    p.owners = vec![owner(0, [2.0, 0.0, 0.0])];
    let mut world = SoundWorld::new(world_id(), Arc::new(p));
    let mut clock = WorldClock::new(60.0);
    let first = advance(&mut world, &mut clock, &[], &[]);
    let impulse = world.live.iter().find(|(_, r)| r.track_impulse).map(|(id, _)| *id).expect("the `in` impulse");
    let main = world.live.iter().find(|(_, r)| r.persistent).map(|(id, _)| *id).expect("the body");
    assert!(start_ops(&first).len() >= 2);
    // The listener leaves the loop's range: the walk stops refreshing it.
    let far = advance_listener_at(&mut world, &mut clock, 6, [10_000.0, 0.0, 0.0]);
    assert!(far.ops.iter().any(|op| stops(op, main)), "the body stops: {:?}", far.ops);
    assert!(!far.ops.iter().any(|op| stops(op, impulse)), "the impulse plays on: {:?}", far.ops);
    assert!(world.live.get(&impulse).is_some_and(|r| r.untracked.is_some()), "untracked where it is");
    assert!(recorded(&world, SilenceReason::GameLimit).iter().any(|d| d.contains("track impulse plays on untracked")));
}

/// Halo 2: the record goes inactive (the stop refresh: the loop plays its
/// `out`) and is active again while the loop still stops; the start
/// refresh finds the stopping loop (`0x4F3B30` state 0, then `+82 = 0`)
/// and runs it again instead of creating a second loop.
#[test]
fn halo2_an_active_record_resumes_its_stopping_loop() {
    let game = GameId::Halo2;
    let mut p = SoundPlan::empty(game);
    p.insert_sound(sound_in(game, "sound\\ac_body", 3, None));
    p.insert_sound(sound_in(game, "sound\\ac_in", 3, None));
    p.insert_sound(sound_in(game, "sound\\ac_out", 3, None));
    let mut l = (*looping_in(game, "sound\\ac_loop", "sound\\ac_body")).clone();
    l.tracks[0].r#in = Some("sound\\ac_in".to_owned());
    l.tracks[0].out = Some("sound\\ac_out".to_owned());
    p.insert_looping(Arc::new(l));
    let mut o = owner(0, [2.0, 0.0, 0.0]);
    o.attachments[0].primary_scale = Some("power".to_owned());
    p.owners = vec![o];
    let mut world = SoundWorld::new(world_id(), Arc::new(p));
    let mut clock = WorldClock::new(60.0);
    let pose = |power: f32| OwnerPose {
        owner: OwnerRef::LevelObject(0),
        transform: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0],
        markers: Vec::new(),
        functions: vec![("power".to_owned(), power)],
        node_zero: None,
        teleported: false,
        speed: None,
    };
    let attachment_loops = |world: &SoundWorld| world.owners[0].loops.iter().flatten().filter(|l| l.producer == ProducerKind::Attachment && l.effect.is_none()).map(|l| l.stopping).collect::<Vec<bool>>();
    let first = advance(&mut world, &mut clock, &[pose(1.0)], &[]);
    let (body, _) = starts(&first).first().copied().expect("the loop starts");
    // Inactive: the stop refresh queues the `out` behind the body.
    advance(&mut world, &mut clock, &[pose(f32::NAN)], &[]);
    assert_eq!(attachment_loops(&world), vec![true], "the loop plays its stop");
    // Active again while it still plays: a start refresh of the same loop.
    let back = advance(&mut world, &mut clock, &[pose(1.0)], &[]);
    assert_eq!(attachment_loops(&world), vec![false], "the stopping loop runs again, no second loop");
    assert!(!back.ops.iter().any(|op| stops(op, body)), "the old voice finishes its `out`: {:?}", back.ops);
    let new_main: Vec<Vec<PieceKind>> = back.ops.iter().filter_map(|op| match op {
        SoundOp::Start { request, pieces, .. } if *request != body => Some(pieces.iter().map(|p| p.kind).collect()),
        _ => None,
    }).collect();
    assert!(new_main.iter().any(|k| k.first() == Some(&PieceKind::In)), "the track's `in` is its primary again: {new_main:?}");
    assert!(recorded(&world, SilenceReason::InputUnavailable).iter().any(|d| d.contains("runs it again")));
}

/// Two placements of a Halo 2 `combine all 3d playback` loop (one datum,
/// keyed by the definition, `0x4F3B30`) whose activity is the `power`
/// function, with an `in` and an `out`.
fn halo2_combined_power_world() -> SoundWorld {
    let game = GameId::Halo2;
    let mut p = SoundPlan::empty(game);
    p.insert_sound(sound_in(game, "sound\\ac_body", 3, None));
    p.insert_sound(sound_in(game, "sound\\ac_in", 3, None));
    p.insert_sound(sound_in(game, "sound\\ac_out", 3, None));
    let mut l = (*looping_in(game, "sound\\ac_loop", "sound\\ac_body")).clone();
    l.tracks[0].r#in = Some("sound\\ac_in".to_owned());
    l.tracks[0].out = Some("sound\\ac_out".to_owned());
    l.flags.combine_all_3d_playback = true;
    p.insert_looping(Arc::new(l));
    p.owners = (0..2u32)
        .map(|i| {
            let mut o = owner(i, [2.0 + i as f32, 0.0, 0.0]);
            o.attachments[0].primary_scale = Some("power".to_owned());
            o
        })
        .collect();
    SoundWorld::new(world_id(), Arc::new(p))
}

/// The `power` poses of [`halo2_combined_power_world`]'s two owners.
fn halo2_combined_poses(powers: [f32; 2]) -> Vec<OwnerPose> {
    (0..2u32)
        .map(|i| OwnerPose {
            owner: OwnerRef::LevelObject(i),
            transform: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 2.0 + i as f32, 0.0, 0.0],
            markers: Vec::new(),
            functions: vec![("power".to_owned(), powers[i as usize])],
            node_zero: None,
            teleported: false,
            speed: None,
        })
        .collect()
}

/// Each owner's attachment loop slots as (combined role, stopping).
fn halo2_combined_slots(world: &SoundWorld) -> Vec<Vec<(Combined, bool)>> {
    world.owners.iter().map(|o| o.loops.iter().flatten().filter(|l| l.producer == ProducerKind::Attachment && l.effect.is_none()).map(|l| (l.combined, l.stopping)).collect()).collect()
}

/// Halo 2, `combine all 3d playback`: after every record walk the shared
/// loop's source, and so its host, is the record the walk refreshed last
/// (`0x451950` walks the pool in index order; `0x4F3B30` copies each
/// refresh's source over the loop's), here owner 1's. Owner 0's record goes
/// inactive: its stop refresh (state 2) stops the one shared datum, and
/// owner 1's record, later in the same walk, refreshes it under state 1:
/// the stop branch is state 2's only, so the datum runs again with no `in`
/// (then `+82 = 1`): no new host and no second loop. Owner 0's record stays
/// (`+2 = 2`, its slot a stopping member while the loop lives) and, active
/// again, rejoins the running loop.
#[test]
fn halo2_a_combined_members_continue_runs_the_stopping_shared_loop_again() {
    let mut world = halo2_combined_power_world();
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &halo2_combined_poses([1.0, 1.0]), &[]);
    assert_eq!(halo2_combined_slots(&world), vec![vec![(Combined::Member, false)], vec![(Combined::Host, false)]], "the walk's last refreshed record hosts");
    advance(&mut world, &mut clock, &halo2_combined_poses([f32::NAN, 1.0]), &[]);
    let slots = halo2_combined_slots(&world);
    assert_eq!(slots, vec![vec![(Combined::Member, true)], vec![(Combined::Host, false)]], "the later record runs the datum again; the stopped record's slot is kept: {slots:?}");
    assert!(recorded(&world, SilenceReason::GameLimit).iter().any(|d| d.contains("later in the walk, refreshes it under state 1")));
    let next = advance(&mut world, &mut clock, &halo2_combined_poses([f32::NAN, 1.0]), &[]);
    let slots = halo2_combined_slots(&world);
    assert_eq!(slots[1], vec![(Combined::Host, false)], "the running record keeps the loop: {slots:?}");
    assert_eq!(slots.iter().flatten().filter(|(c, _)| *c == Combined::Host).count(), 1, "one datum: {slots:?}");
    assert!(
        !next.ops.iter().any(|op| matches!(op, SoundOp::Start { pieces, .. } if pieces.first().is_some_and(|p| p.kind == PieceKind::In))),
        "a continue plays no `in`: {:?}",
        next.ops
    );
    advance(&mut world, &mut clock, &halo2_combined_poses([1.0, 1.0]), &[]);
    let slots = halo2_combined_slots(&world);
    assert_eq!(slots.iter().flatten().filter(|(c, _)| *c == Combined::Host).count(), 1, "still one datum: {slots:?}");
    assert_eq!(slots[0], vec![(Combined::Member, false)], "the returning record is a running member again: {slots:?}");
}

/// Halo 2, `combine all 3d playback`: the host's own record (the walk's
/// last refreshed) goes inactive while an earlier record stays active.
/// The running member's next refresh (state 1) finds the datum stopping and
/// runs it again (`SoundWorld::drive_member`); the loop then passes to that
/// member, now the last record the walk refreshes as running (the inactive
/// record at `+2 = 2` refreshes nothing), and the old host's slot is a
/// stopping member, kept while the loop lives.
#[test]
fn halo2_an_inactive_host_record_passes_the_shared_loop_to_the_running_one() {
    let mut world = halo2_combined_power_world();
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &halo2_combined_poses([1.0, 1.0]), &[]);
    assert_eq!(halo2_combined_slots(&world), vec![vec![(Combined::Member, false)], vec![(Combined::Host, false)]]);
    for _ in 0..3 {
        advance(&mut world, &mut clock, &halo2_combined_poses([1.0, f32::NAN]), &[]);
    }
    let slots = halo2_combined_slots(&world);
    assert_eq!(slots, vec![vec![(Combined::Host, false)], vec![(Combined::Member, true)]], "{slots:?}");
}

/// Halo 2, `combine all 3d playback`: the host's record goes inactive (its
/// stop refresh stops the shared datum) and returns the next update, after
/// the earlier member's continue refresh has already run the datum again in
/// that walk. The returning record's slot is then the running host, and
/// its start refresh still plays each track's `in` on the existing loop
/// (`0x4F3B30`: `!refresh_state && track +32 != NONE`).
#[test]
fn halo2_a_returning_host_record_replays_in_on_the_resumed_shared_loop() {
    let mut world = halo2_combined_power_world();
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &halo2_combined_poses([1.0, 1.0]), &[]);
    assert_eq!(halo2_combined_slots(&world), vec![vec![(Combined::Member, false)], vec![(Combined::Host, false)]]);
    advance(&mut world, &mut clock, &halo2_combined_poses([1.0, f32::NAN]), &[]);
    assert_eq!(halo2_combined_slots(&world)[1], vec![(Combined::Host, true)], "the host's stop refresh stops the datum");
    let back = advance(&mut world, &mut clock, &halo2_combined_poses([1.0, 1.0]), &[]);
    let slots = halo2_combined_slots(&world);
    assert_eq!(slots.iter().flatten().filter(|(c, _)| *c == Combined::Host).count(), 1, "one datum: {slots:?}");
    assert!(slots.iter().flatten().all(|(_, stopping)| !stopping), "both records run: {slots:?}");
    assert!(
        back.ops.iter().any(|op| matches!(op, SoundOp::Start { pieces, .. } if pieces.first().is_some_and(|p| p.kind == PieceKind::In))),
        "the returning record's start refresh plays the `in`: {:?}",
        back.ops
    );
    assert!(recorded(&world, SilenceReason::GameLimit).iter().any(|d| d.contains("this record returns (a start refresh)")));
}

/// Halo 2, `combine all 3d playback`: a member's stop refresh leaves its
/// record at `+2 = 2` while the shared datum still has component sounds
/// (`0x457FB0` → `0x4F3B30` state 2 returns 0; `sound_range_halo2` §4 "The
/// stop refresh"), so the member's slot is not pruned after one update: it
/// is kept while the shared loop plays its stop, and goes when that stop
/// ends (here a forced stop: the datum is gone).
#[test]
fn halo2_a_stopping_member_is_kept_until_the_shared_stop_ends() {
    let mut world = halo2_combined_power_world();
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &halo2_combined_poses([1.0, 1.0]), &[]);
    for _ in 0..3 {
        advance(&mut world, &mut clock, &halo2_combined_poses([f32::NAN, f32::NAN]), &[]);
    }
    let slots = halo2_combined_slots(&world);
    assert_eq!(slots[0], vec![(Combined::Member, true)], "the member's record outlives its stop refresh: {slots:?}");
    let (host, host_slot) = world.h2_combined_stopping_host("sound\\ac_loop").expect("the shared loop plays its stop");
    let mut batch = SoundBatch::new(world_id());
    world.drive_loop(host, host_slot, LoopDrive::Stop(LoopStop::Immediate), &mut batch);
    advance(&mut world, &mut clock, &halo2_combined_poses([f32::NAN, f32::NAN]), &[]);
    let slots = halo2_combined_slots(&world);
    assert!(slots[0].is_empty(), "the shared stop ended: the member goes: {slots:?}");
}

/// Halo 2: a kept stopping member goes with its record: deleting its
/// object deletes the record (`0x86E010` → `0x44F9A0`) though the shared
/// loop plays on.
#[test]
fn halo2_a_stopping_member_goes_when_its_record_is_deleted() {
    let mut world = halo2_combined_power_world();
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &halo2_combined_poses([1.0, 1.0]), &[]);
    advance(&mut world, &mut clock, &halo2_combined_poses([f32::NAN, 1.0]), &[]);
    assert_eq!(halo2_combined_slots(&world)[0], vec![(Combined::Member, true)]);
    advance(&mut world, &mut clock, &halo2_combined_poses([1.0, 1.0])[1..], &[OwnerRef::LevelObject(0)]);
    let slots = halo2_combined_slots(&world);
    assert!(slots[0].is_empty(), "the deleted record's slot is pruned: {slots:?}");
    assert_eq!(slots[1], vec![(Combined::Host, false)], "the shared loop plays on: {slots:?}");
}

/// Halo 2, `combine all 3d playback`: both records go inactive (the
/// shared loop takes its stop) and come back while it still plays it.
/// The host's start refresh runs the stopping datum again (`0x4F3B30`
/// state 0, then `+82 = 0`); the member's start refresh then finds it
/// running and replays its `in` on it, as a member: one datum throughout.
#[test]
fn halo2_combined_records_returning_run_the_stopping_shared_loop_again() {
    let mut world = halo2_combined_power_world();
    let mut clock = WorldClock::new(60.0);
    let first = advance(&mut world, &mut clock, &halo2_combined_poses([1.0, 1.0]), &[]);
    let (body, _) = starts(&first).first().copied().expect("the shared loop starts");
    advance(&mut world, &mut clock, &halo2_combined_poses([f32::NAN, f32::NAN]), &[]);
    let slots = halo2_combined_slots(&world);
    assert!(slots.iter().flatten().all(|(_, stopping)| *stopping), "the shared loop plays its stop: {slots:?}");
    let back = advance(&mut world, &mut clock, &halo2_combined_poses([1.0, 1.0]), &[]);
    let slots = halo2_combined_slots(&world);
    // The host stays the walk's last refreshed record (owner 1, the higher
    // pool index: `0x451950` pool order, `0x4F3B30` copies its source).
    assert_eq!(slots, vec![vec![(Combined::Member, false)], vec![(Combined::Host, false)]], "the same datum runs again");
    assert!(!back.ops.iter().any(|op| stops(op, body)), "the old voice finishes its `out`: {:?}", back.ops);
    assert!(recorded(&world, SilenceReason::InputUnavailable).iter().any(|d| d.contains("runs it again")));
}

/// Halo 2: deleting the object deletes its looping-sound records
/// (`0x86E130` → `0x86E010` → `0x44F9A0`), and the loop no record refreshes
/// is deleted (`0x4F2830`): its track impulse (a `fade in at start`
/// track's `in`) plays on untracked (`0x42D490`, sound kind 0), while its
/// body stops at once (reason 3, `SOURCE_LOSS_STOP`).
#[test]
fn halo2_owner_removal_leaves_a_track_impulse_playing_untracked() {
    let game = GameId::Halo2;
    let mut p = SoundPlan::empty(game);
    p.insert_sound(sound_in(game, "sound\\ac_body", 3, None));
    p.insert_sound(sound_in(game, "sound\\ac_in", 3, None));
    let mut l = (*looping_in(game, "sound\\ac_loop", "sound\\ac_body")).clone();
    l.tracks[0].r#in = Some("sound\\ac_in".to_owned());
    l.tracks[0].flags.fade_in_at_start = true;
    l.tracks[0].fade_in_s = 2.0;
    p.insert_looping(Arc::new(l));
    p.owners = vec![owner(0, [2.0, 0.0, 0.0])];
    let mut world = SoundWorld::new(world_id(), Arc::new(p));
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    let impulse = world.live.iter().find(|(_, r)| r.track_impulse).map(|(id, _)| *id).expect("the `in` impulse");
    let main = world.live.iter().find(|(_, r)| r.persistent).map(|(id, _)| *id).expect("the body");
    let removed = advance(&mut world, &mut clock, &[], &[OwnerRef::LevelObject(0)]);
    assert!(removed.ops.iter().any(|op| matches!(op, SoundOp::Cancel { request, fade_ms } if *request == main && *fade_ms == 0.0)), "the body stops at once: {:?}", removed.ops);
    assert!(!removed.ops.iter().any(|op| stops(op, impulse)), "the impulse plays on: {:?}", removed.ops);
    assert!(world.live.get(&impulse).is_some_and(|r| r.untracked.is_some()), "untracked where it is");
}

/// Every classic title cuts a deleted owner's loop at once, with no fade
/// (`SOURCE_LOSS_STOP`): Halo CE `0x879B60` → `0x881F60` → `0x886030`;
/// Halo 2 `0x4F2830` → `0x42D490` (reason 3); Halo 3 / ODST
/// `refresh_sounds` → `sound_stop(…, _sound_stopped_refresh_stopped)` →
/// `stop_immediately` (Ares `sound_manager.cpp:3386`, ODST `0x140335FA0`);
/// Reach `0x1400C7A10` → `0x1400CF7D0(sound, 3)` (a loop source's stop-fade
/// time `+136` is zero).
#[test]
fn every_classic_title_cuts_a_removed_owners_loop_at_once() {
    for game in [GameId::HaloCe, GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach] {
        let mut p = SoundPlan::empty(game);
        p.insert_sound(sound_in(game, "sound\\ac_body", 3, None));
        p.insert_looping(looping_in(game, "sound\\ac_loop", "sound\\ac_body"));
        p.owners = vec![owner(0, [2.0, 0.0, 0.0])];
        let mut world = SoundWorld::new(world_id(), Arc::new(p));
        let mut clock = WorldClock::new(60.0);
        advance(&mut world, &mut clock, &[], &[]);
        let main = world.live.iter().find(|(_, r)| r.persistent).map(|(id, _)| *id).unwrap_or_else(|| panic!("{game:?}: the body"));
        let removed = advance(&mut world, &mut clock, &[], &[OwnerRef::LevelObject(0)]);
        assert!(removed.ops.iter().any(|op| matches!(op, SoundOp::Cancel { request, fade_ms } if *request == main && *fade_ms == 0.0)), "{game:?}: the body is cut: {:?}", removed.ops);
        assert!(!removed.ops.iter().any(|op| matches!(op, SoundOp::SetGain { request, .. } | SoundOp::Release { request, .. } if *request == main)), "{game:?}: no fade: {:?}", removed.ops);
    }
}

/// Halo 2, `combine all 3d playback`: deleting a member's object deletes
/// its record only (`0x44F9A0`); the other records go on refreshing the
/// one datum, so the shared voice plays on.
#[test]
fn halo2_removing_a_combined_member_leaves_the_shared_loop_playing() {
    let mut world = halo2_combined_power_world();
    let mut clock = WorldClock::new(60.0);
    let first = advance(&mut world, &mut clock, &halo2_combined_poses([1.0, 1.0]), &[]);
    let (voice, _) = starts(&first).first().copied().expect("the shared loop starts");
    // The walk's last refreshed record (owner 1) hosts; owner 0 is the member.
    assert_eq!(halo2_combined_slots(&world)[0], vec![(Combined::Member, false)]);
    let removed = advance(&mut world, &mut clock, &halo2_combined_poses([1.0, 1.0])[1..], &[OwnerRef::LevelObject(0)]);
    assert!(!removed.ops.iter().any(|op| stops(op, voice)), "the shared voice plays on: {:?}", removed.ops);
    let slots = halo2_combined_slots(&world);
    assert_eq!(slots[1], vec![(Combined::Host, false)], "{slots:?}");
}

/// A Halo 2 loop a forced stop ended is no stop refresh's: nothing resumes
/// it ([`LoopingSoundController::resumable_from_stop`]).
#[test]
fn halo2_a_forced_stop_is_not_resumable() {
    let mut world = halo2_combined_power_world();
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &halo2_combined_poses([1.0, 1.0]), &[]);
    let (index, slot) = world.combined_host("sound\\ac_loop").expect("a host");
    let mut batch = SoundBatch::new(world_id());
    world.drive_loop(index, slot, LoopDrive::Stop(LoopStop::Fade(60.0)), &mut batch);
    let l = world.owners[index].loops[slot].as_ref().expect("the host slot");
    assert!(!l.controller.resumable_from_stop());
    assert_eq!(world.h2_combined_stopping_host("sound\\ac_loop"), None);
}

/// Admission: Halo CE plays no mono 44 kHz recording (no channel type takes
/// it, `0x8868F0`).
#[test]
fn halo_ce_refuses_a_mono_44_khz_recording() {
    let game = GameId::HaloCe;
    let mut p = SoundPlan::empty(game);
    let mut def = (*sound_in(game, "sound\\fx_body", 3, None)).clone();
    def.ce_44khz = true;
    p.insert_sound(Arc::new(def));
    p.effect_sounds.insert("fx\\a".to_owned(), Arc::new(vec![effect_part("fx\\a", 0, 0, "sound\\fx_body", false)]));
    p.owners = vec![bare_owner(0, [0.0; 3])];
    let mut world = SoundWorld::new(world_id(), Arc::new(p));
    let mut clock = WorldClock::new(30.0);
    advance(&mut world, &mut clock, &[], &[]);
    let batch = advance_events(&mut world, &mut clock, 3, &[], &[], vec![(0, entered("fx\\a", 0, 0))]);
    assert!(start_ops(&batch).is_empty());
    assert!(recorded(&world, SilenceReason::GameLimit).iter().any(|d| d.contains("no channel type")));
}

/// A loop flagged `synchronize tracks` starts its tracks in one sync
/// group; a classic loop's tracks fade by the class's loop fade mode, its
/// impulses by the title's shape.
#[test]
fn loops_carry_their_sync_group_and_loop_fade() {
    let game = GameId::HaloReach;
    let mut class = SoundClass::unlimited(0, "ambient_machinery", 1.0, 50.0);
    class.loop_fade_out_is_linear = true;
    let mut p = SoundPlan::empty(game);
    p.insert_sound(sound_in(game, "sound\\ac_body", 3, Some(0)));
    let mut l = (*looping_in(game, "sound\\ac_loop", "sound\\ac_body")).clone();
    l.flags.synchronize_tracks = true;
    l.tracks.push(l.tracks[0].clone());
    p.insert_looping(Arc::new(l));
    p.classes = Arc::new(SoundClasses { game, classes: vec![class], source: String::new(), notes: Vec::new() });
    p.owners = vec![owner(0, [2.0, 0.0, 0.0])];
    let mut world = SoundWorld::new(world_id(), Arc::new(p));
    let mut clock = WorldClock::new(60.0);
    let batch = advance(&mut world, &mut clock, &[], &[]);
    let voices = starts_with_voice(&batch);
    assert_eq!(voices.len(), 2, "{:?}", batch.ops);
    let group = voices[0].1.sync_group;
    assert!(group.is_some() && voices.iter().all(|(_, v)| v.sync_group == group), "{voices:?}");
    assert!(voices.iter().all(|(_, v)| v.fade_curve == FadeCurve::FloorLinear), "the class's linear loop fade");
}

/// Contract 1: the clip's direction reaches the cue's `forward only` /
/// `reverse only` checks; contract 2: the owner's model filters a cue
/// naming another model.
#[test]
fn cues_follow_the_clip_direction_and_the_owners_model() {
    let cue = |reverse: bool| StepEventKind::AnimationCue { graph: "g".to_owned(), animation: 0, frame: 10, table: crate::game::world_clock::AnimationCueTable::Sound, index: 0, reverse };
    for (reverse, plays) in [(true, true), (false, false)] {
        let mut world = SoundWorld::new(world_id(), cue_plan(GameId::Halo3, &["reverse only"], false));
        let mut clock = WorldClock::new(60.0);
        advance(&mut world, &mut clock, &[], &[]);
        let batch = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, cue(reverse))]);
        assert_eq!(start_ops(&batch).len(), usize::from(plays), "reverse {reverse}");
    }
    for (model, plays) in [("objects\\characters\\elite\\elite", false), ("objects\\characters\\masterchief\\masterchief", true)] {
        let mut p = (*cue_plan(GameId::Halo4, &["model objects\\characters\\masterchief\\masterchief"], false)).clone();
        p.owners[0].model = Some(model.to_owned());
        let mut world = SoundWorld::new(world_id(), Arc::new(p));
        let mut clock = WorldClock::new(60.0);
        advance(&mut world, &mut clock, &[], &[]);
        let batch = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, cue(false))]);
        let refused = recorded(&world, SilenceReason::Disabled).iter().any(|d| d.contains("another model"));
        assert_eq!(refused, !plays, "{model}: {:?}", batch.ops);
    }
}

/// Contract 3: the bank load names the active zone set; a reconcile that
/// changes the postable sounds loads again.
#[test]
fn the_bank_load_names_the_zone_set_and_follows_the_sounds() {
    use crate::sound::sound_definitions::SoundEvents;
    let mut plan = wwise_plan();
    plan.zone_set = Some(3);
    plan.owners = vec![owner(0, [5.0, 0.0, 0.0])];
    let mut world = SoundWorld::new(world_id(), Arc::new(plan.clone()));
    let mut clock = WorldClock::new(60.0);
    let first = advance(&mut world, &mut clock, &[], &[]);
    assert!(first.ops.iter().any(|op| matches!(op, SoundOp::LoadBanks { zone_set: Some(3), .. })));
    let same = world.reconcile(Arc::new(plan.clone()));
    assert!(!same.ops.iter().any(|op| matches!(op, SoundOp::LoadBanks { .. })), "nothing changed");
    let mut more = SoundDefinition::empty("sound\\Bark", GameId::Halo4);
    more.events = SoundEvents { event: Some("play_bark".to_owned()), player_event: None, fallback_event: None, ..SoundEvents::default() };
    plan.insert_sound(Arc::new(more));
    let grown = world.reconcile(Arc::new(plan));
    assert!(grown.ops.iter().any(|op| matches!(op, SoundOp::LoadBanks { sounds, .. } if sounds.len() == 2)), "{:?}", grown.ops);
}

/// A language change replaces the bank demand without restarting a live
/// loop (retirement.md §1). A combined edit must publish the new inputs
/// together, even when the previous language has already been changed once.
#[test]
fn wwise_reconcile_loads_the_new_language_without_reposting_a_live_loop() {
    let mut plan = wwise_plan();
    plan.settings.language = Some("english(us)".to_owned());
    plan.zone_set = Some(3);
    plan.owners = vec![owner(0, [5.0, 0.0, 0.0])];
    let mut world = SoundWorld::new(world_id(), Arc::new(plan.clone()));
    let mut clock = WorldClock::new(60.0);
    let installed = advance(&mut world, &mut clock, &[], &[]);
    let request = posted(&installed, "play_ac")[0];
    world.feedback(&[PlaybackFeedback::WwisePosted { request, frame: 0 }]);

    for (language, zone) in [(Some("german"), 3), (Some("french(france)"), 4), (None, 4)] {
        plan.settings.language = language.map(str::to_owned);
        plan.zone_set = Some(zone);
        let changed = world.reconcile(Arc::new(plan.clone()));
        let loads: Vec<_> = changed.ops.iter().filter_map(|op| match op {
            SoundOp::LoadBanks { language, zone_set, .. } => Some((language.as_deref(), *zone_set)),
            _ => None,
        }).collect();
        assert_eq!(loads, vec![(language, Some(zone))], "{:?}", changed.ops);
        assert!(post_names(&changed).is_empty(), "the live loop must not restart");
        assert!(changed.ops.iter().all(|op| !stops(op, request)), "the live post must not stop");
        assert!(world.live.contains_key(&request));
        let unchanged = world.reconcile(Arc::new(plan.clone()));
        assert!(!unchanged.ops.iter().any(|op| matches!(op, SoundOp::LoadBanks { .. })));
    }
}

fn device_plan() -> Arc<SoundPlan> {
    use crate::sound::game_sound::DeviceSounds;
    let mut p = SoundPlan::empty(GAME);
    p.insert_sound(sound_in(GAME, "sound\\fx_body", 3, None));
    p.effect_sounds.insert("fx\\door_open".to_owned(), Arc::new(vec![effect_part("fx\\door_open", 0, 0, "sound\\fx_body", false)]));
    let mut door = bare_owner(4, [0.0; 3]);
    door.device = Some(DeviceSounds {
        effects: vec![("open".to_owned(), "fx\\door_open".to_owned()), ("close".to_owned(), "fx\\gone".to_owned())],
        delay: Some("sound\\fx_body".to_owned()),
        ..DeviceSounds::default()
    });
    p.owners = vec![door];
    Arc::new(p)
}

/// Device effects (audit group 0 device #5/#10): an edge naming an effect
/// hands it to the host with the device's current position; an effect the
/// plan lacks is recorded apart from a missing sound. The delay sound plays
/// at the delay's start.
#[test]
fn device_edges_start_their_effects_and_the_delay_sound() {
    let mut world = SoundWorld::new(world_id(), device_plan());
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    let delay = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(4, StepEventKind::DeviceDelayStarted)]);
    assert_eq!(start_ops(&delay).len(), 1, "the delay sound");
    advance_events(&mut world, &mut clock, 6, &[], &[], vec![(4, StepEventKind::DeviceEdge { group: None, position: 1.0, direction: 1 })]);
    let effects = world.take_device_effects();
    assert_eq!(effects.len(), 1);
    assert_eq!((effects[0].owner, effects[0].effect.as_str(), effects[0].edge.as_str(), effects[0].position), (4, "fx\\door_open", "open", Some(1.0)));
    assert!(world.take_device_effects().is_empty(), "taken once");
    advance_events(&mut world, &mut clock, 6, &[], &[], vec![(4, StepEventKind::DeviceEdge { group: None, position: 0.0, direction: -1 })]);
    assert!(world.take_device_effects().is_empty());
    assert!(recorded(&world, SilenceReason::MissingTag).iter().any(|d| d.contains("fx\\gone")));
}

/// device-edges.md "H4 and H2AMP" (audit group 0 device-edges #6): every
/// edge's effect gets the device's **current** position (A) and power (B).
/// A power edge before any motion has no position; after a motion edge it
/// takes that edge's position; the delay effect takes both.
#[test]
fn power_and_delay_edge_effects_take_the_current_position_and_power() {
    let mut p = (*device_plan()).clone();
    if let Some(device) = p.owners[0].device.as_mut() {
        device.effects = vec![
            ("open".to_owned(), "fx\\door_open".to_owned()),
            ("activated".to_owned(), "fx\\door_open".to_owned()),
            ("delay".to_owned(), "fx\\door_open".to_owned()),
        ];
    }
    let mut world = SoundWorld::new(world_id(), Arc::new(p));
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    let inputs = |world: &mut SoundWorld| world.take_device_effects().into_iter().map(|e| (e.edge, e.position, e.power)).collect::<Vec<_>>();
    advance_events(&mut world, &mut clock, 6, &[], &[], vec![(4, StepEventKind::DevicePower { power: 0.5 })]);
    assert_eq!(inputs(&mut world), vec![("activated".to_owned(), None, Some(0.5))], "no motion yet: no position");
    advance_events(&mut world, &mut clock, 6, &[], &[], vec![(4, StepEventKind::DeviceEdge { group: None, position: 1.0, direction: 1 })]);
    assert_eq!(inputs(&mut world), vec![("open".to_owned(), Some(1.0), Some(0.5))]);
    advance_events(&mut world, &mut clock, 6, &[], &[], vec![(4, StepEventKind::DevicePower { power: 0.75 })]);
    assert_eq!(inputs(&mut world), vec![("activated".to_owned(), Some(1.0), Some(0.75))], "the position of the last motion edge");
    advance_events(&mut world, &mut clock, 6, &[], &[], vec![(4, StepEventKind::DeviceDelayStarted)]);
    assert_eq!(inputs(&mut world), vec![("delay".to_owned(), Some(1.0), Some(0.75))]);
}

/// An effect run's B input (its `EffectStarted` power) reaches its one-shot
/// parts whose `B scales values` take `type-specific scale` as the request
/// scale (Ares `effect_update` `type_scale`), here through the sound's
/// skip-by-scale: at B = 0 the skip is 0 and it plays, at B = 1 the skip
/// is 1 and it is skipped. A part that B does not scale plays either way,
/// and the run's B is forgotten at its end.
#[test]
fn effect_parts_take_the_runs_b_input_where_b_scales_them() {
    let skipped_at_full = |path: &str| {
        let mut def = (*sound(path, 1)).clone();
        def.playback.skip_fraction_modifier = 1.0;
        def.scale.present = true;
        def.scale.skip_fraction_modifier = (0.0, 1.0);
        Arc::new(def)
    };
    for (b_scales, power, plays) in [(true, 0.0, true), (true, 1.0, false), (false, 1.0, false), (false, 0.0, false)] {
        let mut p = SoundPlan::empty(GAME);
        p.insert_sound(skipped_at_full("sound\\hum"));
        let mut part = effect_part("fx\\tower", 0, 0, "sound\\hum", false);
        part.type_scales = [false, b_scales];
        p.effect_sounds.insert("fx\\tower".to_owned(), Arc::new(vec![part]));
        p.owners = vec![bare_owner(0, [0.0; 3])];
        let mut world = SoundWorld::new(world_id(), Arc::new(p));
        let mut clock = WorldClock::new(60.0);
        advance(&mut world, &mut clock, &[], &[]);
        let started = StepEventKind::EffectStarted { effect: "fx\\tower".to_owned(), event: 0, part: 0, instance: 2, scale: Some(0.5), power: Some(power), marker: None };
        let entered = StepEventKind::EffectEventEntered { effect: "fx\\tower".to_owned(), event: 0, instance: 2 };
        let batch = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, started), (0, entered)]);
        // Unscaled (no flag): no request scale, so the base skip 1 holds.
        assert_eq!(!start_ops(&batch).is_empty(), plays, "B scales {b_scales}, power {power}: {:?}", batch.ops);
        assert_eq!(world.effect_powers.get(&EffectKey { owner: 0, instance: 2 }), Some(&power));
        let ended = StepEventKind::EffectEnded { effect: "fx\\tower".to_owned(), cancelled: false, instance: 2 };
        let _ = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, ended)]);
        assert!(world.effect_powers.is_empty());
    }
}

/// Row identity (host-owners.md #1): two placements with one transform are
/// ambiguous by pose; the known deletion of row 0 keeps the peer that
/// shifted into it, and a known replacement starts its row fresh.
#[test]
fn known_row_edits_decide_owner_identity() {
    let source = "levels\\test\\test".to_owned();
    let kind = crate::sound::sound_scene::ObjectTypeKey(9);
    let mut world = SoundWorld::new(world_id(), plan(vec![owner(0, [5.0, 0.0, 0.0]), owner(1, [5.0, 0.0, 0.0])]));
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    let (a, b) = (world.owners[0].id, world.owners[1].id);
    let deleted = world.reconcile_with_edits(plan(vec![owner(0, [5.0, 0.0, 0.0])]), &[RowEdit::Deleted { source: source.clone(), kind, block_index: 0 }]);
    assert_eq!(removed_owners(&world), vec![a.to_string()], "the deleted row's owner goes, not the shifted peer");
    assert_eq!(world.snapshot().owners.iter().map(|o| o.owner).collect::<Vec<_>>(), vec![b]);
    assert!(starts(&deleted).is_empty(), "the peer keeps its phase");
    let replaced = world.reconcile_with_edits(plan(vec![owner(0, [5.0, 0.0, 0.0])]), &[RowEdit::Replaced { source, kind, block_index: 0 }]);
    assert_eq!(removed_owners(&world), vec![a.to_string(), b.to_string()], "the replaced row's owner goes");
    assert_eq!(starts(&replaced).len(), 1, "the replacement starts fresh");
    assert_ne!(world.snapshot().owners[0].owner, b);
}

#[test]
fn row_edits_remap_locators() {
    let kind = crate::sound::sound_scene::ObjectTypeKey(9);
    let at = |row: u32| OwnerLocator::Placement { source: "s".to_owned(), kind, block_index: row };
    let edits = [RowEdit::Deleted { source: "S".to_owned(), kind, block_index: 1 }, RowEdit::Inserted { source: "s".to_owned(), kind, block_index: 0 }];
    assert_eq!(remap_locator(&at(0), &edits), Some(at(1)));
    assert_eq!(remap_locator(&at(1), &edits), None);
    assert_eq!(remap_locator(&at(2), &edits), Some(at(2)));
    let other = OwnerLocator::Placement { source: "s".to_owned(), kind: crate::sound::sound_scene::ObjectTypeKey(1), block_index: 2 };
    assert_eq!(remap_locator(&other, &edits), Some(other.clone()), "another block is untouched");
}

// ---- Fix wave (2026-12-16) ----

/// The world takes each start's sync group from the loop controller
/// (`LoopingSoundController::sync_group`): an unsynchronized loop's tracks
/// carry none.
#[test]
fn an_unsynchronized_loop_carries_no_sync_group() {
    let game = GameId::HaloReach;
    let mut p = SoundPlan::empty(game);
    p.insert_sound(sound_in(game, "sound\\ac_body", 3, None));
    let mut l = (*looping_in(game, "sound\\ac_loop", "sound\\ac_body")).clone();
    l.tracks.push(l.tracks[0].clone());
    p.insert_looping(Arc::new(l));
    p.owners = vec![owner(0, [2.0, 0.0, 0.0])];
    let mut world = SoundWorld::new(world_id(), Arc::new(p));
    let mut clock = WorldClock::new(60.0);
    let batch = advance(&mut world, &mut clock, &[], &[]);
    let voices = starts_with_voice(&batch);
    assert_eq!(voices.len(), 2, "{:?}", batch.ops);
    assert!(voices.iter().all(|(_, v)| v.sync_group.is_none()), "{voices:?}");
}

/// reach-speech.md: a Reach speaker's new line replaces the old one
/// (reason 16) with the inverse-power 300 ms stop; Halo 3's stays
/// immediate.
#[test]
fn a_reach_speech_replacement_fades_over_300_ms() {
    for (game, fade) in [(GameId::HaloReach, REACH_SPEECH_STOP_FADE_MS), (GameId::Halo3, 0.0)] {
        let mut class = SoundClass::unlimited(0, "unit_dialog", 1.0, 50.0);
        class.is_speech = true;
        // Authored counts (the tag's range is [1, 16]): Reach's stored 0
        // is always full (reach-impulses.md "Authored limits"), so an
        // unlimited class would refuse the first line.
        class.max_sounds_per_tag = 4;
        class.max_sounds_per_object = 4;
        let mut p = (*effect_plan(game, vec![effect_part("fx\\a", 0, 0, "sound\\fx_body", false)], vec![bare_owner(0, [0.0; 3])], vec![class])).clone();
        p.insert_sound(sound_in(game, "sound\\fx_body", 3, Some(0)));
        let mut world = SoundWorld::new(world_id(), Arc::new(p));
        let mut clock = WorldClock::new(60.0);
        advance(&mut world, &mut clock, &[], &[]);
        let first = advance_events(&mut world, &mut clock, 12, &[], &[], vec![(0, entered("fx\\a", 0, 0))]);
        let Some(line) = start_ops(&first).first().map(|s| s.0) else { panic!("{game:?}: {:?}", first.ops) };
        let second = advance_events(&mut world, &mut clock, 12, &[], &[], vec![(0, entered("fx\\a", 0, 1))]);
        let fades: Vec<f32> = second.ops.iter().filter_map(|op| if let SoundOp::Cancel { request, fade_ms } = op { (*request == line).then_some(*fade_ms) } else { None }).collect();
        assert_eq!(fades, vec![fade], "{game:?}: {:?}", second.ops);
    }
}

fn wwise_sound(path: &str, events: crate::sound::sound_definitions::SoundEvents) -> Arc<SoundDefinition> {
    let mut def = SoundDefinition::empty(path, GameId::Halo4);
    def.events = events;
    Arc::new(def)
}

/// wwise-routing.md: a sound with a 10 s don't-play time posts once and
/// is blocked until the interval has passed. Its last post starts at 0
/// with the map (H4 360 `game_sound_initialize_for_new_map` clears the
/// table, `0x82F80B50`), so its first 10 s of game time are blocked too.
#[test]
fn a_wwise_cooldown_blocks_reposts_within_its_interval() {
    use crate::sound::sound_definitions::SoundEvents;
    let mut p = wwise_plan();
    p.insert_sound(wwise_sound("sound\\fx_body", SoundEvents { event: Some("play_hit".into()), max_radius: 20.0, dont_play_time_s: 10.0, cooldown: true, ..SoundEvents::default() }));
    p.effect_sounds.insert("fx\\a".to_owned(), Arc::new(vec![effect_part("fx\\a", 0, 0, "sound\\fx_body", false)]));
    p.owners = vec![bare_owner(0, [0.0; 3])];
    let mut world = SoundWorld::new(world_id(), Arc::new(p));
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    let posts = |batch: &SoundBatch| batch.ops.iter().filter(|op| matches!(op, SoundOp::PostEvent { event_name, .. } if event_name == "play_hit")).count();
    let early = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, entered("fx\\a", 0, 9))]);
    assert_eq!(posts(&early), 0, "within the map's first 10 s");
    // Past 10 s of game time (tick 612 of 60 Hz).
    advance_events(&mut world, &mut clock, 600, &[], &[], Vec::new());
    let first = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, entered("fx\\a", 0, 0))]);
    assert_eq!(posts(&first), 1);
    let blocked = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, entered("fx\\a", 0, 1))]);
    assert_eq!(posts(&blocked), 0);
    assert!(recorded(&world, SilenceReason::GameLimit).iter().any(|d| d.contains("don't play time")));
    advance_events(&mut world, &mut clock, 660, &[], &[], Vec::new());
    let after = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, entered("fx\\a", 0, 2))]);
    assert_eq!(posts(&after), 1, "past the interval");
}

#[test]
fn wwise_cooldowns_reserve_one_hundred_slots_in_instance_order_before_posts() {
    for game in [GameId::Halo4, GameId::Halo2Amp] {
        let mut plan = SoundPlan::empty(game);
        let definition = |i: u32| {
            let mut sound = SoundDefinition::empty(&format!(r"sound\effect_{i:03}"), game);
            sound.events.cooldown = true;
            sound.events.dont_play_time_s = 2.0;
            Arc::new(sound)
        };
        // Reverse lexical order. Neither unflagged tags nor registering an
        // existing instance twice can take a slot away from the last sound.
        plan.insert_sound(Arc::new(SoundDefinition::empty("sound\\unlimited", game)));
        for id in (0..=100).rev() {
            plan.insert_sound(definition(id));
        }
        plan.insert_sound(definition(80));
        let mut world = SoundWorld::new(world_id(), Arc::new(plan.clone()));
        assert_eq!(world.event_slots.len(), 100);
        let early = TickTime::at(Tick(1));
        assert!(world.event_cooldown_post(&definition(0), early), "the first post is for the overflow tag");
        assert!(world.event_cooldown_post(&definition(0), early));
        assert!(!world.event_cooldown_post(&definition(1), early));
        assert!(!world.event_cooldown_post(&definition(100), early));
        assert!(world.event_last_post.is_empty());
        assert!(world.event_cooldown_post(&definition(1), TickTime::at(Tick(180))));
        assert!(!world.event_cooldown_post(&definition(1), TickTime::at(Tick(181))));
        // A synchronized tag order can differ from the initial load.
        plan.wwise_cooldown_order.reverse();
        world.reconcile(Arc::new(plan));
        assert!(world.event_cooldown_post(&definition(100), early));
        assert!(!world.event_cooldown_post(&definition(0), early));
        assert!(!world.event_cooldown_post(&definition(1), TickTime::at(Tick(182))));
    }
}

#[test]
fn wwise_environment_cues_do_not_invent_an_external_voice_selection() {
    use crate::sound::sound_definitions::ExternalVoiceVariant;
    for game in [GameId::Halo4, GameId::Halo2Amp] {
        let mut plan = SoundPlan::empty(game);
        for (name, external, has_row) in [("ordinary", false, false), ("empty", true, false), ("voice", true, true)] {
            let mut sound = SoundDefinition::empty(name, game);
            sound.events.event = Some("enter".into());
            sound.events.external_source = external;
            sound.events.override_external_event = has_row;
            if has_row {
                sound.events.voice_variants.push(ExternalVoiceVariant {
                    flags: 0, voice_path: "voice.wav".into(), file_id: 47, duration_s: 1.0, skip_fraction: 0.0,
                });
            }
            plan.insert_sound(Arc::new(sound));
        }
        let mut world = SoundWorld::new(world_id(), Arc::new(plan));
        let mut batch = world.batch();
        for entry in [true, false] {
            for name in ["empty", "voice", "ordinary"] {
                world.environment_cue(name, 0, entry, &mut batch);
            }
        }
        assert_eq!(post_names(&batch), ["enter", "enter"]);
        assert_eq!(recorded(&world, SilenceReason::MissingMedia).len(), 1);
        assert_eq!(recorded(&world, SilenceReason::InputUnavailable).len(), 1);
        assert!(world.delayed_posts.is_empty());
    }
}

#[test]
fn an_indexed_wwise_cooldown_does_not_need_a_playable_scene_definition() {
    for game in [GameId::Halo4, GameId::Halo2Amp] {
        let mut plan = SoundPlan::empty(game);
        let mut sound = SoundDefinition::empty("sound\\used", game);
        sound.events.cooldown = true;
        sound.events.dont_play_time_s = 1.0;
        plan.insert_sound(Arc::new(sound.clone()));
        let early = TickTime::at(Tick(1));
        let mut world = SoundWorld::new(world_id(), Arc::new(plan.clone()));
        assert!(!world.event_cooldown_post(&sound, early));
        // A supplied native index also counts the hundred flagged sounds
        // before the one this level requests. No need to load their banks.
        plan.wwise_cooldown_order = (0..100).map(|i| format!("sound\\other_{i}")).chain([sound.path.clone()]).collect();
        world.reconcile(Arc::new(plan));
        assert_eq!(world.event_slots.len(), 100);
        assert_eq!(world.plan.sounds.len(), 1);
        assert!(world.event_cooldown_post(&sound, early));
    }
}

#[test]
fn h2amp_late_cooldown_registration_claims_a_free_slot_before_testing_time() {
    let game = GameId::Halo2Amp;
    let mut plan = SoundPlan::empty(game);
    let definition = |i| {
        let mut sound = SoundDefinition::empty(&format!(r"sound\late_{i}"), game);
        sound.events.cooldown = true;
        sound.events.dont_play_time_s = 1.0;
        Arc::new(sound)
    };
    for i in 0..99 {
        plan.insert_sound(definition(i));
    }
    let mut world = SoundWorld::new(world_id(), Arc::new(plan));
    let start = TickTime::at(Tick(0));
    assert!(!world.event_cooldown_post(&definition(99), start));
    assert!(world.event_cooldown_post(&definition(100), start));
    assert!(!world.event_cooldown_post(&definition(99), start));
    assert_eq!(world.event_slots.len(), 100);
    assert!(world.event_last_post.is_empty());
}

/// external-tags.md §2–§4: an `is external source` sound posts the
/// generic 3D voice event (or, with the override, its primary event, never
/// the player event) and binds a variant's file id to the
/// `external_voice` cookie, codec 4.
#[test]
fn external_voices_post_their_event_and_bind_a_variant() {
    use crate::sound::sound_definitions::{ExternalVoiceVariant, SoundEvents, external_voice_file_id};
    assert_eq!(crate::sound::sound_media::wwise_short_id("external_voice"), EXTERNAL_VOICE_COOKIE);
    let path = "combat\\masterchief\\default\\09_involuntary\\ass_grabbed\\master_chief_ass_grabber01.wav";
    let variant = ExternalVoiceVariant { flags: 0, voice_path: path.to_owned(), file_id: external_voice_file_id(path), duration_s: 0.418, skip_fraction: 0.0 };
    for (override_event, world_space, expected) in [(true, false, "play_euv61_masterchief3d"), (false, false, "play_external_voice_3D"), (false, true, "play_external_voice_2D")] {
        let events = SoundEvents {
            event: Some("play_euv61_masterchief3d".into()),
            player_event: Some("play_player_line".into()),
            max_radius: 20.0,
            external_source: true,
            override_external_event: override_event,
            voice_variants: vec![variant.clone()],
            ..SoundEvents::default()
        };
        let mut p = wwise_plan();
        p.insert_sound(wwise_sound("sound\\fx_body", events));
        let mut part = effect_part("fx\\a", 0, 0, "sound\\fx_body", false);
        part.world_space = world_space;
        p.effect_sounds.insert("fx\\a".to_owned(), Arc::new(vec![part]));
        let mut owner = bare_owner(0, [0.0; 3]);
        owner.kind = Some(ObjectTypeKey::from(ObjectType::Scenery));
        p.owners = vec![owner];
        let mut world = SoundWorld::new(world_id(), Arc::new(p));
        let mut clock = WorldClock::new(60.0);
        advance(&mut world, &mut clock, &[], &[]);
        let batch = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, entered("fx\\a", 0, 0))]);
        let Some((request, name)) = batch.ops.iter().find_map(|op| if let SoundOp::PostEvent { request, event_name, .. } = op { Some((*request, event_name.clone())) } else { None }) else { panic!("{:?}", batch.ops) };
        assert_eq!(name, expected);
        assert_eq!(
            world.external_source(request),
            Some(&ExternalSourceBinding { cookie: 4_101_615_991, codec: 4, file_id: 3_999_326_682, variant: 0, voice_path: path.to_owned() }),
            "external-tags.md: variant 0 is 3999326682.wem"
        );
    }
}

/// H4 `0x140209B70` / H2AMP `0x140205800`: an impulse without a selection
/// carries variant 0. An unusable first descriptor is silent
/// (`MissingMedia`) even if a later row names a file.
#[test]
fn external_voices_bind_variant_zero_without_a_selection() {
    use crate::sound::sound_definitions::{ExternalVoiceVariant, SoundEvents, external_voice_file_id};
    let path = |n: u32| format!("combat\\masterchief\\default\\09_involuntary\\ass_grabbed\\master_chief_ass_grabber0{n}.wav");
    let row = |p: String| ExternalVoiceVariant { flags: 0, file_id: if p.is_empty() { 0 } else { external_voice_file_id(&p) }, voice_path: p, duration_s: 0.5, skip_fraction: 0.0 };
    let post = |rows: Vec<ExternalVoiceVariant>, owners: u32| {
        let events = SoundEvents {
            event: Some("play_override".into()),
            fallback_event: Some("play_fallback".into()),
            max_radius: 20.0,
            dont_play_time_s: 10.0,
            cooldown: true,
            delay_if_bank_missing: true,
            external_source: true,
            override_external_event: true,
            voice_variants: rows,
            ..SoundEvents::default()
        };
        let mut p = wwise_plan();
        p.insert_sound(wwise_sound("sound\\fx_body", events));
        p.effect_sounds.insert("fx\\a".to_owned(), Arc::new(vec![effect_part("fx\\a", 0, 0, "sound\\fx_body", false)]));
        p.owners = (0..owners)
            .map(|i| {
                let mut owner = bare_owner(i, [i as f32, 0.0, 0.0]);
                owner.kind = Some(ObjectTypeKey::from(ObjectType::Scenery));
                owner
            })
            .collect();
        let mut world = SoundWorld::new(world_id(), Arc::new(p));
        let mut clock = WorldClock::new(60.0);
        advance(&mut world, &mut clock, &[], &[]);
        let batch = advance_events(&mut world, &mut clock, 6, &[], &[], (0..owners).map(|i| (i, entered("fx\\a", 0, 0))).collect());
        let requests: Vec<RequestId> = batch.ops.iter().filter_map(|op| if let SoundOp::PostEvent { request, .. } = op { Some(*request) } else { None }).collect();
        assert!(recorded(&world, SilenceReason::GameLimit).is_empty());
        assert!(world.event_last_post.is_empty());
        assert!(world.delayed_posts.is_empty());
        let bound: Vec<_> = requests.into_iter().map(|r| {
            let b = world.external_source(r).expect("every external post has a descriptor");
            (b.variant, b.file_id)
        }).collect();
        (bound, recorded(&world, SilenceReason::MissingMedia))
    };
    let mut invalid = row(path(1));
    invalid.file_id = 0;
    for rows in [vec![], vec![row(String::new()), row(path(2))], vec![invalid, row(path(2))]] {
        let (bound, missing) = post(rows, 1);
        assert!(bound.is_empty(), "an absent or unusable row 0 must not post");
        assert!(missing.iter().any(|d| d.contains("variant 0")), "{missing:?}");
    }
    let (bound, _) = post(vec![row(path(1)), row(path(2)), row(path(3))], 4);
    assert_eq!(bound, vec![(0, external_voice_file_id(&path(1))); 4]);
}

#[test]
fn external_impulses_skip_cooldown_and_do_not_fallback_or_queue() {
    use crate::sound::sound_definitions::{ExternalVoiceVariant, SoundEvents, external_voice_file_id};
    let path = "sound\\line";
    let ordinary_path = "sound\\ordinary";
    let voice_path = "dialogue\\line.wav";
    let variant = ExternalVoiceVariant { flags: 0, voice_path: voice_path.into(), file_id: external_voice_file_id(voice_path), duration_s: 0.5, skip_fraction: 0.0 };
    for game in [GameId::Halo4, GameId::Halo2Amp] {
        for delay_if_bank_missing in [false, true] {
            let events = SoundEvents {
                player_event: Some("play_player".into()),
                fallback_event: Some("play_fallback".into()),
                external_source: true,
                // A zero override ID uses the generic external event.
                override_external_event: true,
                voice_variants: vec![variant.clone()],
                dont_play_time_s: 10.0,
                cooldown: true,
                delay_if_bank_missing,
                ..SoundEvents::default()
            };
            let mut plan = SoundPlan::empty(game);
            let mut root = bare_owner(0, [0.0; 3]);
            root.locator = OwnerLocator::Standalone { path: "objects\\biped".into() };
            root.level_object = None;
            root.kind = Some(ObjectTypeKey::from(ObjectType::Biped));
            plan.owners = vec![root];
            plan.settings.player_controlled = true;
            let mut sound = SoundDefinition::empty(path, game);
            sound.events = events;
            plan.insert_sound(Arc::new(sound));
            let mut ordinary = SoundDefinition::empty(ordinary_path, game);
            ordinary.events = SoundEvents {
                event: Some("play_ordinary".into()),
                override_external_event: true,
                dont_play_time_s: 10.0,
                cooldown: true,
                ..SoundEvents::default()
            };
            plan.insert_sound(Arc::new(ordinary));
            let mut world = SoundWorld::new(world_id(), Arc::new(plan));
            let mut clock = WorldClock::new(60.0);
            advance(&mut world, &mut clock, &[], &[]);
            assert!(world.is_player(0));

            let role = world.role(world.owners[0].id, ProducerKind::Effect, 0, 0);
            let impulse = ImpulseSource { object_impulse: Some(ObjectImpulse { combiner: false, origin_point: false, entry_world_point: false }), ..ImpulseSource::default() };
            let mut batch = SoundBatch::new(world.id);
            let emitter = world.impulse_from(0, path, None, TickTime::at(Tick(6)), role, 0.0, ImpulseSource::default(), &mut batch);
            assert!(emitter.is_none(), "{game:?}: the same tag on a direct emitter has a cooldown");
            let ordinary = world.impulse_from(0, ordinary_path, None, TickTime::at(Tick(6)), role, 0.0, impulse, &mut batch);
            assert!(ordinary.is_none(), "{game:?}: the override flag alone does not exempt an impulse");
            let mut failures = Vec::new();
            for (tick, reason) in [(6, SilenceReason::UnknownEvent), (7, SilenceReason::BankUnavailable)] {
                let request = world.impulse_from(0, path, None, TickTime::at(Tick(tick)), role, 0.0, impulse, &mut batch).expect("queued external impulse");
                failures.push(PlaybackFeedback::Ended { request, reason, frame: 0 });
            }
            assert_eq!(posted(&batch, "play_external_voice_3D").len(), 2, "{game:?}: {:?}", batch.ops);
            assert!(posted(&batch, "play_player").is_empty());
            assert!(world.event_last_post.is_empty(), "external attempts never stamp the timer");

            let failed = world.feedback(&failures);
            assert!(!failed.ops.iter().any(|op| matches!(op, SoundOp::PostEvent { .. })));
            assert!(world.delayed_posts.is_empty());

            let mut emitter_batch = SoundBatch::new(world.id);
            let at = TickTime::at(Tick(660));
            let direct = world.impulse_from(0, path, None, at, role, 0.0, ImpulseSource::default(), &mut emitter_batch).expect("direct emitter past cooldown");
            assert_eq!(posted(&emitter_batch, "play_player"), vec![direct]);
            assert!(world.external_source(direct).is_none());
            let ordinary = world.impulse_from(0, ordinary_path, None, at, role, 0.0, impulse, &mut emitter_batch).expect("ordinary impulse past cooldown");
            assert_eq!(posted(&emitter_batch, "play_ordinary"), vec![ordinary]);
            assert!(world.external_source(ordinary).is_none());

            let retry = world.feedback(&[PlaybackFeedback::Ended { request: direct, reason: SilenceReason::UnknownEvent, frame: 0 }]);
            assert_eq!(world.delayed_posts.is_empty(), !delay_if_bank_missing);
            assert_eq!(posted(&retry, "play_fallback").is_empty(), delay_if_bank_missing);
        }
    }
}

#[test]
fn external_flagged_loop_starts_use_the_normal_event_and_cooldown() {
    use crate::sound::sound_definitions::SoundEvents;
    let mut plan = wwise_plan();
    plan.insert_sound(wwise_sound("sound\\ac_in", SoundEvents {
        event: Some("play_ac".into()),
        external_source: true,
        dont_play_time_s: 1.0,
        cooldown: true,
        ..SoundEvents::default()
    }));
    plan.owners = vec![owner(0, [5.0, 0.0, 0.0])];
    let mut world = SoundWorld::new(world_id(), Arc::new(plan));
    let mut clock = WorldClock::new(60.0);
    let first = advance(&mut world, &mut clock, &[], &[]);
    assert!(!first.ops.iter().any(|op| matches!(op, SoundOp::PostEvent { .. })));
    assert!(recorded(&world, SilenceReason::GameLimit).iter().any(|detail| detail.contains("don't play time")));
    let (after, _) = updates_until_reposted(&mut world, &mut clock, "play_ac");
    assert_eq!(after, 110);
    assert!(world.external_sources.is_empty());
    assert!(recorded(&world, SilenceReason::MissingMedia).is_empty());
}

/// Reach layer tracks and marker waits have no producer in the preview:
/// recorded once as `InputUnavailable`.
#[test]
fn reach_layers_without_a_producer_are_reported() {
    let game = GameId::HaloReach;
    let mut p = SoundPlan::empty(game);
    p.insert_sound(sound_in(game, "sound\\ac_body", 3, None));
    let mut l = (*looping_in(game, "sound\\ac_loop", "sound\\ac_body")).clone();
    let mut layered = l.tracks[0].clone();
    layered.layer = Some(2);
    layered.flags.layer_wait_for_marker = true;
    l.tracks.push(layered);
    p.insert_looping(Arc::new(l));
    p.owners = vec![owner(0, [2.0, 0.0, 0.0])];
    let mut world = SoundWorld::new(world_id(), Arc::new(p));
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    advance(&mut world, &mut clock, &[], &[]);
    let notes = recorded(&world, SilenceReason::InputUnavailable);
    assert_eq!(notes.iter().filter(|d| d.contains("layer tracks [2]")).count(), 1, "{notes:?}");
    assert_eq!(notes.iter().filter(|d| d.contains("marker waits")).count(), 1, "{notes:?}");
}

/// device-edges.md (audit group 0 device #9): repower fires on every rise
/// of the requested power (clamped to 1), not on an unchanged power or a
/// fall to a positive value; a fall to zero depowers.
#[test]
fn device_repower_fires_only_when_the_power_rises() {
    use crate::sound::game_sound::DeviceSounds;
    let mut p = (*device_plan()).clone();
    p.owners[0].device = Some(DeviceSounds { activated: Some("sound\\fx_body".to_owned()), deactivated: Some("sound\\fx_body".to_owned()), ..DeviceSounds::default() });
    let mut world = SoundWorld::new(world_id(), Arc::new(p));
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    let mut plays = Vec::new();
    for power in [0.25, 0.75, 0.75, 1.5, 1.0, 0.5, 0.0] {
        let batch = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(4, StepEventKind::DevicePower { power })]);
        plays.push(start_ops(&batch).len());
    }
    assert_eq!(plays, vec![1, 1, 0, 1, 0, 0, 1]);
}

// ---- Wave 5 (2026-12-16): occurrences, children, revisions, edges ----

fn cue_at(graph: &str, animation: u16) -> StepEventKind {
    StepEventKind::AnimationCue { graph: graph.to_owned(), animation, frame: 10, table: crate::game::world_clock::AnimationCueTable::Sound, index: 0, reverse: false }
}

#[test]
fn wwise_animation_fallback_keeps_the_occurrence_and_can_be_interrupted() {
    for kind in [ObjectType::Biped, ObjectType::Scenery] {
        let mut plan = (*cue_plan(GameId::Halo4, &[], false)).clone();
        plan.owners[0] = bare_owner(0, [0.0; 3]);
        plan.owners[0].kind = Some(kind.into());
        plan.insert_sound(wwise_sound("sound\\fx_body", SoundEvents {
            event: Some("play_cue".into()),
            fallback_event: Some("play_cue_fallback".into()),
            ..SoundEvents::default()
        }));
        let mut world = SoundWorld::new(world_id(), Arc::new(plan));
        let mut clock = WorldClock::new(60.0);
        advance(&mut world, &mut clock, &[], &[]);
        let first = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, cue_at("g", 0))]);
        let primary = posted(&first, "play_cue")[0];
        let occurrence = world.occurrence(primary).expect("a cue occurrence");
        let failed = world.feedback(&[PlaybackFeedback::Ended { request: primary, reason: SilenceReason::UnknownEvent, frame: 0 }]);
        let fallback = posted(&failed, "play_cue_fallback")[0];
        assert_eq!(world.occurrence(fallback), Some(occurrence));
        let interrupted = world.interrupt_placed_animations([occurrence.role.owner]);
        assert!(interrupted.ops.iter().any(|op| matches!(op, SoundOp::CancelUnstarted { request } if *request == fallback)));
    }
}

#[test]
fn wwise_animation_interrupt_discards_delayed_posts_and_cancels_an_in_flight_retry() {
    for retry_in_flight in [false, true] {
        let mut plan = (*cue_plan(GameId::Halo4, &[], false)).clone();
        plan.owners[0] = bare_owner(0, [0.0; 3]);
        plan.owners[0].kind = Some(ObjectType::Biped.into());
        plan.insert_sound(wwise_sound("sound\\fx_body", SoundEvents {
            event: Some("play_cue".into()),
            fallback_event: Some("play_cue_fallback".into()),
            delay_if_bank_missing: true,
            ..SoundEvents::default()
        }));
        let mut world = SoundWorld::new(world_id(), Arc::new(plan));
        let mut clock = WorldClock::new(60.0);
        advance(&mut world, &mut clock, &[], &[]);
        let first = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, cue_at("g", 0))]);
        let primary = posted(&first, "play_cue")[0];
        let occurrence = world.occurrence(primary).expect("a cue occurrence");
        let unavailable = |request| PlaybackFeedback::Ended { request, reason: SilenceReason::BankUnavailable, frame: 0 };
        assert!(post_names(&world.feedback(&[unavailable(primary)])).is_empty());
        assert_eq!(world.delayed_posts.len(), 1);
        let retry = if retry_in_flight {
            let batch = advance_events(&mut world, &mut clock, 10, &[], &[], Vec::new());
            let request = posted(&batch, "play_cue")[0];
            assert_eq!(world.occurrence(request), Some(occurrence));
            Some(request)
        } else {
            None
        };
        let interrupted = world.interrupt_placed_animations([occurrence.role.owner]);
        assert!(world.delayed_posts.is_empty());
        if let Some(retry) = retry {
            assert!(interrupted.ops.iter().any(|op| matches!(op, SoundOp::CancelUnstarted { request } if *request == retry)));
            assert!(post_names(&world.feedback(&[unavailable(retry)])).is_empty());
        }
        let after = advance_events(&mut world, &mut clock, 60, &[], &[], Vec::new());
        assert!(post_names(&after).is_empty(), "neither a retry nor the expiry fallback survives the interruption");
    }
}

/// `cue_plan`'s clip `a` (graph `g`), a second clip `b` of the same graph,
/// and an inherited parent graph's clip with the same local index, row and
/// frame as `a`. The owner plays graph `g`, as a planned owner carries the
/// graph whose table the plan holds (`PlannedOwner::animation_graph`): an
/// event naming the inherited graph finds the owner's table by it.
fn two_clip_plan() -> Arc<SoundPlan> {
    let mut p = (*cue_plan(GameId::Halo3, &[], false)).clone();
    p.owners[0].animation_graph = Some("g".to_owned());
    let mut sounds = (*p.animation_sounds["g"]).clone();
    let mut second = sounds.cues[0].clone();
    second.animation = 1;
    second.animation_name = "b".to_owned();
    sounds.cues.push(second);
    let mut inherited = sounds.cues[0].clone();
    inherited.graph = "parent".to_owned();
    inherited.sound = "sound\\parent_body".to_owned();
    sounds.cues.push(inherited);
    p.insert_sound(sound_in(GameId::Halo3, "sound\\parent_body", 2, None));
    p.animation_sounds.insert("g".to_owned(), Arc::new(sounds));
    Arc::new(p)
}

/// animation-sync.md "Terminal and loop behavior", host-owners.md #9: the
/// same row on two laps is two occurrences; a replaced clip starts a new
/// generation and its predecessor's unstarted one-shots are rejected.
#[test]
fn cue_occurrences_count_laps_and_reject_a_replaced_clip() {
    let mut world = SoundWorld::new(world_id(), two_clip_plan());
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    let first = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, cue_at("g", 0))]);
    let second = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, cue_at("g", 0))]);
    let a = start_ops(&first)[0].0;
    let b = start_ops(&second)[0].0;
    let (oa, ob) = (world.occurrence(a).expect("a cue occurrence"), world.occurrence(b).expect("a cue occurrence"));
    assert_eq!(oa.role, ob.role, "one authored row");
    assert_eq!((oa.generation, oa.lap), (0, 0));
    assert_eq!((ob.generation, ob.lap), (0, 1), "the row again is the next lap");
    let replaced = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, cue_at("g", 1))]);
    let dropped: Vec<_> = replaced.ops.iter().filter_map(|op| match op {
        SoundOp::CancelUnstarted { request } => Some(*request),
        _ => None,
    }).collect();
    assert_eq!(dropped, vec![a, b], "the old clip's pending one-shots are rejected");
    assert!(cancelled(&replaced).is_empty(), "a cue already playing on the renderer must not be cut");
    world.feedback(&[ended(a), ended(b)]);
    let c = start_ops(&replaced)[0].0;
    assert_eq!(world.occurrence(c).map(|o| (o.generation, o.lap)), Some((1, 0)));
    // A seek is a new generation too.
    clock.seek(Tick(1200));
    advance_events(&mut world, &mut clock, 1, &[], &[], Vec::new());
    let after = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, cue_at("g", 1))]);
    let d = start_ops(&after)[0].0;
    assert_eq!(world.occurrence(d).map(|o| (o.generation, o.lap)), Some((2, 0)));
}

#[test]
fn halo2_audition_interrupt_cancels_held_and_scheduled_cues_without_cutting_voices() {
    let mut plan = (*cue_plan(GameId::Halo2, &[], false)).clone();
    // Halo 2 drops a discard-class miss at the first pending scan. A
    // postponing class keeps the cue held until playback or interruption.
    let mut class = SoundClass::unlimited(0, "unit_dialog", 1.0, 50.0);
    class.cache_miss_mode = CacheMissMode::Postpone;
    Arc::make_mut(&mut plan.classes).classes = vec![class];
    plan.insert_sound(sound_in(GameId::Halo2, "sound\\fx_body", 3, Some(0)));
    plan.owners = vec![bare_owner(0, [5.0, 0.0, 0.0]), bare_owner(1, [6.0, 0.0, 0.0])];
    let media: Vec<_> = plan.media.iter().map(|media| media.id).collect();
    assert!(!media.is_empty());
    let mut world = SoundWorld::new(world_id(), Arc::new(plan));
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    let owner = world.placed_owner_ids().find(|(index, _)| *index == 0).unwrap().1;

    let first = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, cue_at("g", 0))]);
    let playing = start_ops(&first)[0].0;
    let started = |request| PlaybackFeedback::PieceStarted { request, generation: QueueGeneration(0), seq: 0, frame: 0 };
    world.feedback(&[started(playing)]);
    let next = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, cue_at("g", 0))]);
    let scheduled = start_ops(&next)[0].0;
    let previous_generation = world.occurrence(scheduled).unwrap().generation;

    world.media_pending.extend(media.iter().copied());
    let waiting = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, cue_at("g", 0)), (1, cue_at("g", 0))]);
    assert!(start_ops(&waiting).is_empty());
    assert_eq!(world.held.len(), 2, "both owners wait for pending media");
    let held = world.held.iter().find(|h| h.role.owner == owner).unwrap().request;
    let peer = world.held.iter().find(|h| h.role.owner != owner).unwrap().request;

    let stop = world.interrupt_placed_animations([owner]);
    assert!(matches!(stop.ops.as_slice(), [SoundOp::CancelUnstarted { request }] if *request == scheduled));
    assert!(!world.held.iter().any(|h| h.request == held));
    assert!(world.live[&playing].started);
    // The renderer can report a start that won the race with cancellation.
    world.feedback(&[started(scheduled)]);
    assert!(world.live[&scheduled].started);
    let mut newly_ready = Vec::new();
    for media in media {
        let ready = world.feedback(&[PlaybackFeedback::MediaReady { media, frames: 4800, channels: 1, sample_rate: 48_000 }]);
        newly_ready.extend(starts(&ready).into_iter().map(|(request, _)| request));
    }
    assert_eq!(newly_ready, [peer], "only the other owner's held cue can start");

    let replay = world.interrupt_placed_animations([owner]);
    assert!(replay.ops.is_empty(), "the two voices that began are left running");
    let same_clip = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, cue_at("g", 0))]);
    let successor = start_ops(&same_clip)[0].0;
    let occurrence = world.occurrence(successor).unwrap();
    assert_eq!((occurrence.generation, occurrence.lap), (previous_generation + 2, 0));
    world.feedback(&[ended(scheduled)]);
    assert!(world.live.contains_key(&successor), "old feedback cannot retire the new cue");
}

#[test]
fn halo2_capped_audition_replay_resolves_scheduled_cue_before_admission() {
    // A young incumbent blocks admission; an eligible incumbent would be
    // evicted. Neither decision is final while cancellation is in flight.
    for (preemption_ms, start_wins, wait_for_media) in [(60_000, false, false), (60_000, true, false), (1, false, true)] {
        let mut plan = (*cue_plan(GameId::Halo2, &[], false)).clone();
        let mut class = SoundClass::unlimited(0, "unit_dialog", 1.0, 50.0);
        class.max_sounds_per_object = 1;
        class.preemption_time_ms = preemption_ms;
        class.cache_miss_mode = if wait_for_media { CacheMissMode::Postpone } else { CacheMissMode::Discard };
        Arc::make_mut(&mut plan.classes).classes = vec![class];
        let sound = sound_in(GameId::Halo2, "sound\\fx_body", 3, Some(0));
        let media: Vec<_> = sound.media.iter().map(|media| media.id).collect();
        plan.insert_sound(sound);
        plan.owners = vec![bare_owner(0, [5.0, 0.0, 0.0]), bare_owner(1, [6.0, 0.0, 0.0])];

        let mut world = SoundWorld::new(world_id(), Arc::new(plan));
        let mut clock = WorldClock::new(60.0);
        advance(&mut world, &mut clock, &[], &[]);
        let owner = world.placed_owner_ids().find(|(index, _)| *index == 0).unwrap().1;
        let first = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, cue_at("g", 0))]);
        let scheduled = start_ops(&first)[0].0;
        let generation = world.occurrence(scheduled).unwrap().generation;
        let stop = world.interrupt_placed_animations([owner]);
        assert!(matches!(stop.ops.as_slice(), [SoundOp::CancelUnstarted { request }] if *request == scheduled));

        if wait_for_media {
            world.media_pending.extend(media.iter().copied());
        }
        let events = if wait_for_media { vec![(0, cue_at("g", 0))] } else { vec![(0, cue_at("g", 0)), (1, cue_at("g", 0))] };
        let replay = advance_events(&mut world, &mut clock, 6, &[], &[], events);
        let other_starts = starts(&replay);
        assert_eq!(other_starts.len(), usize::from(!wait_for_media));
        assert!(other_starts.iter().all(|(_, role)| role.owner != owner), "another owner's admission is independent");
        assert!(cancelled(&replay).is_empty());
        assert_eq!(world.held.len(), 1);
        let successor = world.held[0].request;
        if wait_for_media {
            for media in media {
                let ready = world.feedback(&[PlaybackFeedback::MediaReady { media, frames: 4800, channels: 1, sample_rate: 48_000 }]);
                assert!(starts(&ready).is_empty());
                assert!(cancelled(&ready).is_empty(), "media readiness cannot cause an unconditional cancel");
            }
        } else {
            let waiting = advance_events(&mut world, &mut clock, 6, &[], &[], Vec::new());
            assert!(starts(&waiting).is_empty());
            assert!(cancelled(&waiting).is_empty());
            assert!(recorded(&world, SilenceReason::Expired).is_empty(), "a renderer acknowledgement is not a cache miss");
        }
        assert!(world.held[0].cancel_wait);
        assert!(world.admission.channel_of(scheduled.serial).is_some());
        assert!(world.admission.channel_of(successor.serial).is_none());
        assert!(recorded(&world, SilenceReason::GameLimit).is_empty(), "no final refusal while the race is unresolved");

        let result = if start_wins {
            PlaybackFeedback::PieceStarted { request: scheduled, generation: QueueGeneration(0), seq: 0, frame: 0 }
        } else {
            PlaybackFeedback::Ended { request: scheduled, reason: SilenceReason::Cancelled, frame: 0 }
        };
        let settled = world.feedback(&[result]);
        assert!(cancelled(&settled).is_empty());
        assert!(world.held.is_empty());
        if start_wins {
            assert!(starts(&settled).is_empty(), "the playing cue still occupies the capped slot");
            assert!(world.live[&scheduled].started);
            assert!(world.admission.channel_of(scheduled.serial).is_some());
            assert_eq!(recorded(&world, SilenceReason::GameLimit).len(), 1);
        } else {
            let successor_starts = start_ops(&settled);
            assert_eq!(successor_starts.len(), 1);
            assert_eq!(successor_starts[0].0, successor);
            assert!(successor_starts[0].2 >= world.now);
            assert_eq!(world.occurrence(successor).map(|o| (o.generation, o.lap)), Some((generation + 1, 0)));
            assert!(!world.live.contains_key(&scheduled));
            assert!(world.admission.channel_of(successor.serial).is_some());
            let late = world.feedback(&[ended(scheduled)]);
            assert!(starts(&late).is_empty());
            assert!(world.admission.channel_of(successor.serial).is_some());
        }
    }
}

/// inherited-audio.md #3: a cue is matched by its supplying graph and clip;
/// one that names only the owner's graph is ambiguous when two graphs
/// supply such a row.
#[test]
fn cues_match_their_supplying_graph() {
    let mut world = SoundWorld::new(world_id(), two_clip_plan());
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    let parent = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, cue_at("Parent", 0))]);
    let p = start_ops(&parent)[0].0;
    assert_eq!(world.live[&p].sound.path, "sound\\parent_body");
    let own = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, cue_at("g", 0))]);
    let o = start_ops(&own)[0].0;
    assert_eq!(world.live[&o].sound.path, "sound\\fx_body");

    // The owner's table holds the row from two other graphs only.
    let mut plan = (*two_clip_plan()).clone();
    let mut sounds = (*plan.animation_sounds["g"]).clone();
    sounds.cues[0].graph = "other".to_owned();
    plan.animation_sounds.insert("g".to_owned(), Arc::new(sounds));
    let mut world = SoundWorld::new(world_id(), Arc::new(plan));
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    let ambiguous = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, cue_at("g", 0))]);
    assert!(start_ops(&ambiguous).is_empty(), "{:?}", ambiguous.ops);
    assert!(recorded(&world, SilenceReason::NoTrigger).iter().any(|d| d.contains("supplying graph")));
    let named = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, cue_at("other", 0))]);
    assert_eq!(start_ops(&named).len(), 1);
}

fn translation(x: f32, y: f32, z: f32) -> [f32; 12] {
    [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, x, y, z]
}

/// child-lifetime.md #3: a child the host does not pose follows its
/// parent's mount marker (the planned one under the parent's pose, or the
/// posed one).
#[test]
fn children_follow_their_parents_mount_marker() {
    let mut parent = bare_owner(0, [0.0; 3]);
    parent.markers = vec![("Hand".to_owned(), translation(1.0, 0.0, 0.0))];
    let mut child = bare_owner(0, [1.0, 0.0, 0.0]);
    child.locator = OwnerLocator::Child { parent: Box::new(parent.locator.clone()), slot: 0 };
    child.level_object = None;
    child.parent_marker = Some("hand".to_owned());
    let mut p = SoundPlan::empty(GAME);
    p.owners = vec![parent, child];
    let mut world = SoundWorld::new(world_id(), Arc::new(p));
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    let at = |world: &SoundWorld| [world.owners[1].transform[9], world.owners[1].transform[10], world.owners[1].transform[11]];
    assert_eq!(at(&world), [1.0, 0.0, 0.0]);
    let moved = OwnerPose { owner: OwnerRef::LevelObject(0), transform: translation(10.0, 0.0, 0.0), markers: Vec::new(), functions: Vec::new(), node_zero: None, teleported: false, speed: None };
    advance(&mut world, &mut clock, &[moved], &[]);
    assert_eq!(at(&world), [11.0, 0.0, 0.0], "carried by the parent's pose");
    let posed = OwnerPose { owner: OwnerRef::LevelObject(0), transform: translation(10.0, 0.0, 0.0), markers: vec![("hand".to_owned(), translation(10.0, 5.0, 0.0))], functions: Vec::new(), node_zero: None, teleported: false, speed: None };
    advance(&mut world, &mut clock, &[posed], &[]);
    assert_eq!(at(&world), [10.0, 5.0, 0.0], "follows the posed node");
    // A pose the host gives the child itself wins.
    let own = OwnerPose { owner: OwnerRef::Locator(world.owners[1].planned.locator.clone()), transform: translation(-3.0, 0.0, 0.0), markers: Vec::new(), functions: Vec::new(), node_zero: None, teleported: false, speed: None };
    let parent_again = OwnerPose { owner: OwnerRef::LevelObject(0), transform: translation(20.0, 0.0, 0.0), markers: Vec::new(), functions: Vec::new(), node_zero: None, teleported: false, speed: None };
    advance(&mut world, &mut clock, &[parent_again, own], &[]);
    assert_eq!(at(&world), [-3.0, 0.0, 0.0]);
}

/// Spec §3.3 "Shared tag edit", audit group 3 kits #3: a revised `.sound`
/// replaces the loops that play it; the other owner's voice is untouched.
#[test]
fn a_changed_sound_replaces_only_the_loops_that_play_it() {
    let a = owner(0, [5.0, 0.0, 0.0]);
    let mut b = owner(1, [-5.0, 0.0, 0.0]);
    b.attachments[0].looping = "sound\\b_loop".to_owned();
    let build = |b_count: u16| {
        let mut p = SoundPlan::empty(GAME);
        p.insert_sound(sound("sound\\ac_body", 3));
        p.insert_sound(sound("sound\\b_body", b_count));
        p.insert_looping(looping("sound\\ac_loop", "sound\\ac_body"));
        p.insert_looping(looping("sound\\b_loop", "sound\\b_body"));
        p.owners = vec![a.clone(), b.clone()];
        Arc::new(p)
    };
    let mut world = SoundWorld::new(world_id(), build(3));
    let mut clock = WorldClock::new(60.0);
    let first = advance(&mut world, &mut clock, &[], &[]);
    let before = starts(&first);
    let (a_id, b_id) = (world.owners[0].id, world.owners[1].id);
    let a_req = before.iter().find(|(_, r)| r.owner == a_id).map(|(q, _)| *q).expect("a's loop");
    let b_req = before.iter().find(|(_, r)| r.owner == b_id).map(|(q, _)| *q).expect("b's loop");
    let batch = world.reconcile(build(4));
    let restarted = starts(&batch);
    assert!(!restarted.is_empty() && restarted.iter().all(|(_, r)| r.owner == b_id), "{restarted:?}");
    assert!(batch.ops.iter().any(|op| stops(op, b_req)));
    assert!(!batch.ops.iter().any(|op| stops(op, a_req)));
    let same = world.reconcile(build(4));
    assert!(starts(&same).is_empty(), "an equal re-read restarts nothing");
}

/// Audit group 0 classic #25: `instant sound propagation` has no travel
/// delay.
#[test]
fn instant_propagation_skips_the_travel_delay() {
    for instant in [false, true] {
        let mut def = (*sound_in(GAME, "sound\\fx_body", 2, None)).clone();
        def.playback.maximum_distance = Some(1000.0);
        def.flags.instant_propagation = instant;
        let mut p = (*effect_plan(GAME, vec![effect_part("fx\\a", 0, 0, "sound\\fx_body", false)], vec![bare_owner(0, [200.0, 0.0, 0.0])], Vec::new())).clone();
        p.insert_sound(Arc::new(def));
        let mut world = SoundWorld::new(world_id(), Arc::new(p));
        let mut clock = WorldClock::new(60.0);
        advance(&mut world, &mut clock, &[], &[]);
        let batch = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, entered("fx\\a", 0, 0))]);
        let (_, _, at, _) = start_ops(&batch)[0].clone();
        let delay = at.as_ticks() - batch.from.0 as f64;
        if instant {
            assert_eq!(delay, 0.0);
        } else {
            // trunc(200 · 8.96470642) = 1,792 ms: 107.5 ticks at 60 Hz.
            assert!((delay - 107.52).abs() < 0.01, "{delay}");
        }
    }
}

/// device-edges.md #2, producer-state.md #6: an explicit motion edge picks
/// the start or arrival cue; a mid-travel arrival is a completion.
#[test]
fn device_motion_edges_pick_start_and_arrival_cues() {
    use crate::game::world_clock::DeviceMotionEdge;
    use crate::sound::game_sound::DeviceSounds;
    let mut p = (*device_plan()).clone();
    let body = || Some("sound\\fx_body".to_owned());
    p.owners[0].device = Some(DeviceSounds { opening: body(), closing: body(), open: body(), close: body(), effects: vec![("open".to_owned(), "fx\\door_open".to_owned())], ..DeviceSounds::default() });
    let mut world = SoundWorld::new(world_id(), Arc::new(p));
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    let mut ordinals = Vec::new();
    for (edge, position) in [(DeviceMotionEdge::OpeningStarted, 0.0), (DeviceMotionEdge::ArrivedOpen, 0.5), (DeviceMotionEdge::ClosingStarted, 0.5), (DeviceMotionEdge::ArrivedClosed, 0.0)] {
        let batch = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(4, StepEventKind::DeviceMotion { group: None, edge, position })]);
        ordinals.extend(start_ops(&batch).into_iter().map(|(_, role, _, _)| role.ordinal));
    }
    assert_eq!(ordinals, vec![1, 5, 0, 6]);
    let effects = world.take_device_effects();
    assert_eq!(effects.len(), 1);
    assert_eq!((effects[0].edge.as_str(), effects[0].position), ("open", Some(0.5)), "the arrival at a middle position completes");
}

fn palette_row(name: &str, entry: Option<&str>, exit: Option<&str>) -> crate::sound::sound_environment_definitions::BackgroundSound {
    crate::sound::sound_environment_definitions::BackgroundSound {
        name: name.to_owned(),
        looping: None,
        inside: None,
        cutoff_distance: 0.0,
        interpolation_speed: 0.0,
        scale_with_distance: false,
        scales: None,
        scale_with_weather: false,
        adjacent_scales: [false; 2],
        weather_sound: None,
        entry: entry.map(str::to_owned),
        exit: exit.map(str::to_owned),
    }
}

/// environment-producers.md "Listener history": a change of palette row
/// plays the new row's entry before the old row's exit; a repeated row
/// plays nothing; Reach cues only between two rows, Halo 4 also from and to
/// none.
#[test]
fn palette_changes_play_the_new_entry_then_the_old_exit() {
    use crate::sound::sound_definitions::SoundEvents;
    let game = GameId::HaloReach;
    let mut p = SoundPlan::empty(game);
    for path in ["sound\\enter_a", "sound\\exit_a", "sound\\enter_b", "sound\\exit_b"] {
        p.insert_sound(sound_in(game, path, 1, None));
    }
    let mut world = SoundWorld::new(world_id(), Arc::new(p));
    let a = (0u16, palette_row("a", Some("sound\\enter_a"), Some("sound\\exit_a")));
    let b = (2u16, palette_row("b", Some("sound\\enter_b"), Some("sound\\exit_b")));
    let roles = |batch: &SoundBatch| start_ops(batch).into_iter().map(|(_, r, _, _)| (r.ordinal, r.part)).collect::<Vec<_>>();
    let mut batch = SoundBatch::new(world_id());
    world.palette_cues(Some(a.clone()), &mut batch);
    assert!(roles(&batch).is_empty(), "Reach: nothing entering from none");
    let mut batch = SoundBatch::new(world_id());
    world.palette_cues(Some(b.clone()), &mut batch);
    assert_eq!(roles(&batch), vec![(2, 0), (0, 1)], "entry B, then exit A");
    let mut batch = SoundBatch::new(world_id());
    world.palette_cues(Some(b), &mut batch);
    assert!(batch.ops.is_empty(), "a repeated row plays nothing");

    let mut h4 = SoundPlan::empty(GameId::Halo4);
    h4.insert_sound(wwise_sound("sound\\enter_a", SoundEvents { event: Some("play_enter_a".into()), ..SoundEvents::default() }));
    h4.insert_sound(wwise_sound("sound\\exit_a", SoundEvents { event: Some("play_exit_a".into()), ..SoundEvents::default() }));
    let mut world = SoundWorld::new(world_id(), Arc::new(h4));
    let posts = |batch: &SoundBatch| batch.ops.iter().filter_map(|op| if let SoundOp::PostEvent { event_name, .. } = op { Some(event_name.clone()) } else { None }).collect::<Vec<_>>();
    let mut batch = SoundBatch::new(world_id());
    world.palette_cues(Some(a), &mut batch);
    assert_eq!(posts(&batch), vec!["play_enter_a".to_owned()]);
    let mut batch = SoundBatch::new(world_id());
    world.palette_cues(None, &mut batch);
    assert_eq!(posts(&batch), vec!["play_exit_a".to_owned()]);
}

/// h2amp-emp.md #3: a world-space effect part stays where it fired while
/// its owner moves; an attached one follows.
#[test]
fn world_space_effect_parts_stay_where_they_fired() {
    let mut detached = effect_part("fx\\a", 0, 0, "sound\\fx_body", false);
    detached.world_space = true;
    let attached = effect_part("fx\\a", 0, 1, "sound\\ac_body", false);
    let plan = effect_plan(GAME, vec![detached, attached], vec![bare_owner(0, [5.0, 0.0, 0.0])], Vec::new());
    let mut world = SoundWorld::new(world_id(), plan);
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    let fired = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, entered("fx\\a", 0, 0))]);
    let by_part = |part: u32| start_ops(&fired).into_iter().find(|(_, r, _, _)| r.part == part).map(|(q, _, _, _)| q).expect("a part's start");
    let (d, a) = (by_part(0), by_part(1));
    let pose = OwnerPose { owner: OwnerRef::LevelObject(0), transform: translation(20.0, 0.0, 0.0), markers: Vec::new(), functions: Vec::new(), node_zero: None, teleported: false, speed: None };
    let moved = advance(&mut world, &mut clock, &[pose], &[]);
    let distance = |request: RequestId| moved.ops.iter().find_map(|op| if let SoundOp::SetSpatial { request: r, spatial } = op { (*r == request).then_some(spatial.distance) } else { None });
    assert_eq!(distance(d), Some(5.0));
    assert_eq!(distance(a), Some(20.0));
    assert_eq!(world.occurrence(d).map(|o| (o.generation, o.lap)), Some((0, 0)));
}

#[test]
fn wwise_world_space_effect_fallback_keeps_its_onset_marker_while_attached_parts_follow() {
    let mut plan = SoundPlan::empty(GameId::Halo4);
    let mut root = bare_owner(0, [3.0, 0.0, 0.0]);
    root.locator = OwnerLocator::Standalone { path: "objects\\biped".into() };
    root.level_object = None;
    root.kind = Some(ObjectType::Biped.into());
    plan.owners = vec![root];
    plan.settings.player_controlled = true;
    let mut parts = Vec::new();
    for (part, detached, path, event, player) in [
        (0, true, "sound\\detached", "play_detached", "play_player_detached"),
        (1, false, "sound\\attached", "play_attached", "play_player_attached"),
    ] {
        plan.insert_sound(wwise_sound(path, SoundEvents {
            event: Some(event.into()),
            player_event: Some(player.into()),
            fallback_event: detached.then(|| "play_detached_fallback".into()),
            max_radius: 50.0,
            dont_play_time_s: 0.5,
            cooldown: true,
            ..SoundEvents::default()
        }));
        let mut sound_part = effect_part("fx\\a", 0, part, path, false);
        sound_part.location = Some("muzzle".into());
        sound_part.world_space = detached;
        parts.push(sound_part);
    }
    plan.effect_sounds.insert("fx\\a".into(), Arc::new(parts));

    let mut world = SoundWorld::new(world_id(), Arc::new(plan));
    let mut clock = WorldClock::new(60.0);
    let pose = |origin, marker| OwnerPose {
        owner: OwnerRef::Root,
        transform: translation(origin, 0.0, 0.0),
        markers: vec![("muzzle".into(), translation(marker, 0.0, 0.0))],
        functions: Vec::new(),
        node_zero: None,
        teleported: false,
        speed: None,
    };
    advance_events(&mut world, &mut clock, 60, &[], &[], Vec::new());
    let fired = advance_events(&mut world, &mut clock, 6, &[pose(3.0, 5.0)], &[], vec![(0, entered("fx\\a", 0, 7))]);
    let detached = posted(&fired, "play_player_detached")[0];
    let attached = posted(&fired, "play_player_attached")[0];
    let occurrence = world.occurrence(detached).expect("an effect occurrence");
    assert_eq!(occurrence.role.owner, world.owners[0].id);
    assert_eq!(occurrence.role.producer, ProducerKind::Effect);
    assert_eq!(occurrence.generation, 7);

    let moved = advance_events(&mut world, &mut clock, 6, &[pose(20.0, 25.0)], &[], vec![(0, entered("fx\\a", 0, 8))]);
    assert!(post_names(&moved).is_empty(), "both ordinary effect posts are still in cooldown");
    let distance = |request| moved.ops.iter().find_map(|op| match op {
        SoundOp::SetSpatial { request: updated, spatial } if *updated == request => Some(spatial.distance),
        _ => None,
    });
    assert_eq!(distance(detached), Some(5.0));
    assert_eq!(distance(attached), Some(25.0));

    let failed = world.feedback(&[PlaybackFeedback::Ended { request: detached, reason: SilenceReason::UnknownEvent, frame: 0 }]);
    let fallback = posted(&failed, "play_detached_fallback")[0];
    assert_eq!(world.occurrence(fallback), Some(occurrence));
    assert!(failed.ops.iter().any(|op| matches!(op, SoundOp::PostEvent { request, voice, .. } if *request == fallback && voice.spatial.distance == 5.0)));
    let moved = advance(&mut world, &mut clock, &[pose(30.0, 35.0)], &[]);
    assert!(moved.ops.iter().any(|op| matches!(op, SoundOp::SetSpatial { request, spatial } if *request == fallback && spatial.distance == 5.0)));
}

/// effect-cadence.md #7, effect-producers.md #10: an effect loop slot is
/// eligible only while its location resolves (Halo 2 on).
#[test]
fn effect_loop_slots_follow_their_location() {
    let mut part = effect_part("fx\\a", u16::MAX, 0, "sound\\ac_loop", true);
    part.location = Some("muzzle".to_owned());
    let mut o = bare_owner(0, [0.0; 3]);
    o.markers_known = true;
    let plan = effect_plan(GAME, vec![part], vec![o], Vec::new());
    let mut world = SoundWorld::new(world_id(), plan);
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    let created = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, StepEventKind::EffectStarted { effect: "fx\\a".to_owned(), event: 0, part: 0, instance: 0, scale: None, power: None, marker: None })]);
    assert!(start_ops(&created).is_empty(), "no location, no loop");
    assert!(recorded(&world, SilenceReason::MissingMarker).iter().any(|d| d.contains("muzzle")));
    let with = |found: bool| OwnerPose {
        owner: OwnerRef::LevelObject(0),
        transform: translation(0.0, 0.0, 0.0),
        markers: vec![(if found { "muzzle" } else { "other" }.to_owned(), translation(1.0, 0.0, 0.0))],
        functions: Vec::new(),
        node_zero: None,
        teleported: false,
        speed: None,
    };
    let found = advance(&mut world, &mut clock, &[with(true)], &[]);
    let first = start_ops(&found);
    assert_eq!(first.len(), 1);
    let lost = advance(&mut world, &mut clock, &[with(false)], &[]);
    assert!(lost.ops.iter().any(|op| stops(op, first[0].0)), "{:?}", lost.ops);
    assert!(start_ops(&lost).is_empty());
    let back = advance(&mut world, &mut clock, &[with(true)], &[]);
    assert_eq!(start_ops(&back).len(), 1, "eligible again");
}

/// reach-expiry.md "Return": a loop started again while its previous copy
/// is still stopping replaces it; Reach retires the stopping copy at once.
#[test]
fn a_loop_restarted_while_stopping_replaces_the_stopping_copy() {
    let game = GameId::HaloReach;
    let mut l = (*looping_in(game, "sound\\ac_loop", "sound\\ac_body")).clone();
    l.tracks[0].fade_out_s = 2.0;
    l.tracks[0].flags.fade_out_at_stop = true;
    let mut p = (*effect_plan(game, vec![effect_part("fx\\a", 0, 0, "sound\\ac_loop", true)], vec![bare_owner(0, [0.0; 3])], Vec::new())).clone();
    p.insert_looping(Arc::new(l));
    let mut world = SoundWorld::new(world_id(), Arc::new(p));
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    let on = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, entered("fx\\a", 0, 0))]);
    let first = start_ops(&on)[0].0;
    let off = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, StepEventKind::EffectEventExited { effect: "fx\\a".to_owned(), event: 0, instance: 0 })]);
    assert!(off.ops.iter().any(|op| matches!(op, SoundOp::Release { request, fade_ms, .. } if *request == first && *fade_ms > 0.0)), "{:?}", off.ops);
    let again = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, entered("fx\\a", 0, 0))]);
    assert_eq!(start_ops(&again).len(), 1);
    assert!(again.ops.iter().any(|op| matches!(op, SoundOp::Cancel { request, fade_ms } if *request == first && *fade_ms == 0.0)), "{:?}", again.ops);
}

/// reach-expiry.md "Retire", h2amp-passenger-release.md #3: a lost source's
/// loop retires at once (`SOURCE_LOSS_STOP`); a
/// one-shot of a `stop when object dies` class stops, another finishes
/// where the owner was.
#[test]
fn source_loss_follows_the_class() {
    let game = GameId::HaloReach;
    // Reach reads stored zero counts as full (reach-impulses.md "Authored
    // limits"); these classes carry real counts, as the tags' 1–16 range does.
    let counted = |mut c: SoundClass| {
        c.max_sounds_per_tag = 4;
        c.max_sounds_per_object = 4;
        c
    };
    let mut dies = counted(SoundClass::unlimited(0, "dies", 1.0, 50.0));
    dies.stop_when_object_dies = true;
    let lives = counted(SoundClass::unlimited(1, "lives", 1.0, 50.0));
    let parts = vec![effect_part("fx\\a", 0, 0, "sound\\fx_body", false), effect_part("fx\\a", 0, 1, "sound\\other_body", false)];
    let mut p = (*effect_plan(game, parts, vec![owner(0, [3.0, 0.0, 0.0])], vec![dies, lives])).clone();
    p.insert_sound(sound_in(game, "sound\\other_body", 2, Some(1)));
    let mut world = SoundWorld::new(world_id(), Arc::new(p));
    let mut clock = WorldClock::new(60.0);
    let first = advance(&mut world, &mut clock, &[], &[]);
    let looped = starts(&first)[0].0;
    let fired = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, entered("fx\\a", 0, 0))]);
    let by_part = |part: u32| start_ops(&fired).into_iter().find(|(_, r, _, _)| r.part == part).map(|(q, _, _, _)| q).expect("a part's start");
    let (stops_with_it, plays_on) = (by_part(0), by_part(1));
    world.feedback(&[
        PlaybackFeedback::PieceStarted { request: stops_with_it, generation: QueueGeneration(0), seq: 0, frame: 0 },
        PlaybackFeedback::PieceStarted { request: plays_on, generation: QueueGeneration(0), seq: 0, frame: 0 },
    ]);
    let removed = advance(&mut world, &mut clock, &[], &[OwnerRef::LevelObject(0)]);
    assert!(removed.ops.iter().any(|op| matches!(op, SoundOp::Cancel { request, fade_ms } if *request == looped && *fade_ms == 0.0)), "{:?}", removed.ops);
    assert!(removed.ops.iter().any(|op| matches!(op, SoundOp::Cancel { request, fade_ms } if *request == stops_with_it && *fade_ms == 0.0)), "stops at once: {:?}", removed.ops);
    assert!(!removed.ops.iter().any(|op| stops(op, plays_on)));
    assert!(matches!(world.live[&plays_on].kind, RequestKind::Impulse { owner: None, .. }), "detached");
    assert!(!removed.ops.iter().any(|op| matches!(op, SoundOp::StopOwner { .. })));
}

/// Halo 3, ODST and Reach stop a deleted object's playing one-shot when its
/// class is speech, `stops with object` or `stop when object dies` (Ares
/// `sound_track_and_update`, `sound_manager.cpp:1717`; ODST `0x140335D70`;
/// Reach `0x1400C7800`): a `stops with object` class without `stop when
/// object dies` is cut at once.
#[test]
fn a_stops_with_object_class_cuts_a_deleted_owners_one_shot() {
    for game in [GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach] {
        let counted = |mut c: SoundClass| {
            c.max_sounds_per_tag = 4;
            c.max_sounds_per_object = 4;
            c
        };
        let mut with_object = counted(SoundClass::unlimited(0, "with_object", 1.0, 50.0));
        with_object.stops_with_object = true;
        assert!(!with_object.stop_when_object_dies);
        let parts = vec![effect_part("fx\\a", 0, 0, "sound\\fx_body", false)];
        let p = (*effect_plan(game, parts, vec![owner(0, [3.0, 0.0, 0.0])], vec![with_object])).clone();
        let mut world = SoundWorld::new(world_id(), Arc::new(p));
        let mut clock = WorldClock::new(60.0);
        advance(&mut world, &mut clock, &[], &[]);
        let fired = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, entered("fx\\a", 0, 0))]);
        let shot = start_ops(&fired).into_iter().map(|(q, _, _, _)| q).find(|q| world.live.get(q).is_some_and(|r| !r.persistent)).unwrap_or_else(|| panic!("{game:?}: the one-shot"));
        world.feedback(&[PlaybackFeedback::PieceStarted { request: shot, generation: QueueGeneration(0), seq: 0, frame: 0 }]);
        let removed = advance(&mut world, &mut clock, &[], &[OwnerRef::LevelObject(0)]);
        assert!(removed.ops.iter().any(|op| matches!(op, SoundOp::Cancel { request, fade_ms } if *request == shot && *fade_ms == 0.0)), "{game:?}: cut at once: {:?}", removed.ops);
    }
}

/// Halo CE stops a deleted object's playing one-shot when its class's
/// speech byte is set (`haloce_mcc_tag_test` `0x8829A0`: the object impulse
/// tracker `0x87AD60` fails, class table `0xC5BF88` byte `+8`, deletion by
/// `0x886030`), and lets any other play on untracked; a sound whose travel
/// set the delayed bit (`0x883D20`, more than 250 ms) never consults its
/// tracker, so it plays on whatever its class.
#[test]
fn halo_ce_cuts_a_deleted_owners_speech_one_shot() {
    let game = GameId::HaloCe;
    let counted = |mut c: SoundClass| {
        c.max_sounds_per_tag = 4;
        c.max_sounds_per_object = 4;
        c
    };
    let mut speech = counted(SoundClass::unlimited(0, "unit_dialog", 1.0, 50.0));
    speech.is_speech = true;
    // Not Halo CE's rule: its table has no such field.
    let mut other = counted(SoundClass::unlimited(1, "weapon_fire", 1.0, 50.0));
    other.stop_when_object_dies = true;
    // Near: 3 units travel 26 ms, under the gate. Far: 40 units, 358 ms.
    for (at, delayed) in [([3.0, 0.0, 0.0], false), ([40.0, 0.0, 0.0], true)] {
        let parts = vec![effect_part("fx\\a", 0, 0, "sound\\fx_body", false), effect_part("fx\\a", 0, 1, "sound\\other_body", false)];
        let mut p = (*effect_plan(game, parts, vec![owner(0, at)], vec![speech.clone(), other.clone()])).clone();
        p.insert_sound(sound_in(game, "sound\\other_body", 2, Some(1)));
        let mut world = SoundWorld::new(world_id(), Arc::new(p));
        let mut clock = WorldClock::new(60.0);
        advance(&mut world, &mut clock, &[], &[]);
        let fired = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, entered("fx\\a", 0, 0))]);
        let by_part = |part: u32| start_ops(&fired).into_iter().find(|(_, r, _, _)| r.part == part).map(|(q, _, _, _)| q).unwrap_or_else(|| panic!("part {part}'s start: {:?}", fired.ops));
        let (spoken, plays_on) = (by_part(0), by_part(1));
        world.feedback(&[
            PlaybackFeedback::PieceStarted { request: spoken, generation: QueueGeneration(0), seq: 0, frame: 0 },
            PlaybackFeedback::PieceStarted { request: plays_on, generation: QueueGeneration(0), seq: 0, frame: 0 },
        ]);
        let removed = advance(&mut world, &mut clock, &[], &[OwnerRef::LevelObject(0)]);
        assert!(!removed.ops.iter().any(|op| stops(op, plays_on)), "delayed {delayed}: the other class plays on: {:?}", removed.ops);
        assert!(matches!(world.live[&plays_on].kind, RequestKind::Impulse { owner: None, .. }), "delayed {delayed}: detached");
        if delayed {
            assert!(!removed.ops.iter().any(|op| stops(op, spoken)), "the delayed bit keeps the tracker from failing: {:?}", removed.ops);
            assert!(matches!(world.live[&spoken].kind, RequestKind::Impulse { owner: None, .. }));
        } else {
            assert!(removed.ops.iter().any(|op| matches!(op, SoundOp::Cancel { request, fade_ms } if *request == spoken && *fade_ms == 0.0)), "speech stops at once: {:?}", removed.ops);
        }
    }
}

/// Halo 2's failed impulse tracker (`halo2_tag_test` `0x42D490`) stops the
/// one-shot when its class's internal flags hold `is speech` or `stops
/// with object` (`& 0xA`) or its flags `stop when object dies` (`& 0x800`):
/// a speech class and a `stops with object` class without `stop when
/// object dies` are cut at once; a class with none plays on detached.
#[test]
fn halo2_a_speech_or_stops_with_object_class_cuts_a_deleted_owners_one_shot() {
    let game = GameId::Halo2;
    let run = |mut class: SoundClass| {
        class.max_sounds_per_tag = 4;
        class.max_sounds_per_object = 4;
        let parts = vec![effect_part("fx\\a", 0, 0, "sound\\fx_body", false)];
        let p = (*effect_plan(game, parts, vec![owner(0, [3.0, 0.0, 0.0])], vec![class])).clone();
        let mut world = SoundWorld::new(world_id(), Arc::new(p));
        let mut clock = WorldClock::new(60.0);
        advance(&mut world, &mut clock, &[], &[]);
        let fired = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, entered("fx\\a", 0, 0))]);
        let shot = start_ops(&fired).into_iter().map(|(q, _, _, _)| q).find(|q| world.live.get(q).is_some_and(|r| !r.persistent)).expect("the one-shot");
        world.feedback(&[PlaybackFeedback::PieceStarted { request: shot, generation: QueueGeneration(0), seq: 0, frame: 0 }]);
        let removed = advance(&mut world, &mut clock, &[], &[OwnerRef::LevelObject(0)]);
        removed.ops.iter().any(|op| matches!(op, SoundOp::Cancel { request, fade_ms } if *request == shot && *fade_ms == 0.0))
    };
    let mut speech = SoundClass::unlimited(0, "speech", 1.0, 50.0);
    speech.is_speech = true;
    let mut with_object = SoundClass::unlimited(0, "with_object", 1.0, 50.0);
    with_object.stops_with_object = true;
    assert!(run(speech), "speech: cut at once");
    assert!(run(with_object), "stops with object: cut at once");
    assert!(!run(SoundClass::unlimited(0, "plain", 1.0, 50.0)), "plays on detached");
}

/// A class with room for the tests' one-shots (counts 4 / 4).
fn counted_class(index: u16, name: &str, speech: bool) -> SoundClass {
    let mut class = SoundClass::unlimited(index, name, 1.0, 50.0);
    class.max_sounds_per_tag = 4;
    class.max_sounds_per_object = 4;
    class.is_speech = speech;
    class
}

/// One step of 6 ticks with the listener at `listener` and `kinds` at the
/// step's start tick.
fn advance_heard_events(world: &mut SoundWorld, clock: &mut WorldClock, listener: [f32; 3], owners: &[OwnerPose], removed: &[OwnerRef], kinds: Vec<(u32, StepEventKind)>) -> SoundBatch {
    let step = clock.advance_ticks(6);
    let mut events = StepEvents::default();
    for (owner, kind) in kinds {
        events.push(event(owner, step.from.0, kind));
    }
    let listener = ListenerState { position: listener, ..ListenerState::default() };
    let input = SoundStep { step, listener, listener_teleported: false, listener_cluster: ListenerCluster::default(), owners, removed, events: &events, weather: None, raining: None, underwater: None, skipped: &[] };
    world.advance(&input)
}

/// `haloce_mcc_tag_test` `0x8829A0` / `0x883D20`: Halo CE has no "cancel
/// what has not started". A one-shot not yet playing when its object is
/// deleted is already in the sound list, so its tracker fails as a
/// playing one's does: a speech class deletes it, any other plays on
/// detached where the object was.
#[test]
fn halo_ce_an_unstarted_one_shot_goes_by_its_class_when_its_owner_is_deleted() {
    let game = GameId::HaloCe;
    let parts = vec![effect_part("fx\\a", 0, 0, "sound\\fx_body", false), effect_part("fx\\a", 0, 1, "sound\\other_body", false)];
    let mut p = (*effect_plan(game, parts, vec![bare_owner(0, [3.0, 0.0, 0.0])], vec![counted_class(0, "unit_dialog", true), counted_class(1, "weapon_fire", false)])).clone();
    p.insert_sound(sound_in(game, "sound\\other_body", 2, Some(1)));
    let mut world = SoundWorld::new(world_id(), Arc::new(p));
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    let fired = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, entered("fx\\a", 0, 0))]);
    let by_part = |part: u32| start_ops(&fired).into_iter().find(|(_, r, _, _)| r.part == part).map(|(q, _, _, _)| q).unwrap_or_else(|| panic!("part {part}'s start: {:?}", fired.ops));
    let (spoken, plays_on) = (by_part(0), by_part(1));
    // Neither has started playing.
    let removed = advance(&mut world, &mut clock, &[], &[OwnerRef::LevelObject(0)]);
    assert!(removed.ops.iter().any(|op| matches!(op, SoundOp::Cancel { request, fade_ms } if *request == spoken && *fade_ms == 0.0)), "speech is deleted: {:?}", removed.ops);
    assert!(!removed.ops.iter().any(|op| stops(op, plays_on)), "the other class is not cancelled: {:?}", removed.ops);
    let r = &world.live[&plays_on];
    assert!(matches!(r.kind, RequestKind::Impulse { owner: None, .. }), "detached");
    assert_eq!(r.position, [3.0, 0.0, 0.0], "where its object was");
}

/// `haloce_mcc_tag_test` `0x883D20`: a travel past 250 ms sets the delayed
/// bit, and `0x8829A0` never calls the tracker of such a sound, so it stays
/// at the source its start copied: it does not follow its object.
#[test]
fn halo_ce_a_delayed_one_shot_stays_where_it_started() {
    let game = GameId::HaloCe;
    let parts = vec![effect_part("fx\\a", 0, 0, "sound\\fx_body", false)];
    let p = (*effect_plan(game, parts, vec![bare_owner(0, [40.0, 0.0, 0.0])], vec![counted_class(0, "weapon_fire", false)])).clone();
    let mut world = SoundWorld::new(world_id(), Arc::new(p));
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    let fired = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, entered("fx\\a", 0, 0))]);
    let shot = start_ops(&fired).into_iter().map(|(q, _, _, _)| q).find(|q| world.live.get(q).is_some_and(|r| !r.persistent)).expect("the one-shot");
    // 40 units: trunc(40 · 8.9647064) = 358 ms, past the gate.
    assert!(matches!(world.live[&shot].kind, RequestKind::Impulse { owner: None, .. }), "never tracked");
    assert_eq!(world.live[&shot].position, [40.0, 0.0, 0.0]);
    let moved = OwnerPose { owner: OwnerRef::LevelObject(0), transform: translation(45.0, 0.0, 0.0), markers: Vec::new(), functions: Vec::new(), node_zero: None, teleported: false, speed: None };
    advance(&mut world, &mut clock, &[moved], &[]);
    assert_eq!(world.live[&shot].position, [40.0, 0.0, 0.0], "its object moved; it did not");
}

/// `haloce_mcc_tag_test` `0x881F60` → `0x883D20`, `0x8829A0`: a loop's
/// detail is an impulse, so a travel past 250 ms sets its delayed bit and
/// its tracker (`0x886B30`) is never called: it stays where it started and
/// plays on when its loop is deleted, even in a speech class. A detail
/// that did not travel is tracked, and its speech class deletes it with
/// its loop.
#[test]
fn halo_ce_a_delayed_detail_is_never_tracked() {
    use crate::sound::looping_sound_definitions::LoopDetail;
    let game = GameId::HaloCe;
    let run = |instant: bool| -> (bool, Option<[f32; 3]>, Option<[f32; 3]>) {
        let mut l = (*looping_in(game, "sound\\ac_loop", "sound\\ac_body")).clone();
        l.details = vec![LoopDetail { name: "d".into(), sound: Some("sound\\det".into()), period_bounds: (0.05, 0.05), ..LoopDetail::default() }];
        let mut det = (*far_sound(game, "sound\\det")).clone();
        det.flags.instant_propagation = instant;
        det.class = Some(0);
        let mut speech = counted_class(0, "unit_dialog", true);
        speech.default_maximum_distance = 1000.0;
        let mut p = SoundPlan::empty(game);
        p.insert_sound(far_sound(game, "sound\\ac_body"));
        p.insert_sound(Arc::new(det));
        p.insert_looping(Arc::new(l));
        p.classes = Arc::new(SoundClasses { game, classes: vec![speech], source: String::new(), notes: Vec::new() });
        p.owners = vec![owner(0, [200.0, 0.0, 0.0])];
        let mut world = SoundWorld::new(world_id(), Arc::new(p));
        let mut clock = WorldClock::new(60.0);
        let detail = (0..20)
            .find_map(|_| start_ops(&advance(&mut world, &mut clock, &[], &[])).into_iter().find(|(_, role, _, _)| role.part & 0x2_0000 != 0).map(|(q, _, _, _)| q))
            .unwrap_or_else(|| panic!("instant {instant}: no detail started"));
        let fixed = |world: &SoundWorld| world.live.get(&detail).and_then(|r| r.untracked).map(|source| source.position);
        let at_start = fixed(&world);
        let removed = advance(&mut world, &mut clock, &[], &[OwnerRef::LevelObject(0)]);
        let cut = removed.ops.iter().any(|op| matches!(op, SoundOp::Cancel { request, fade_ms } if *request == detail && *fade_ms == 0.0));
        (cut, at_start, fixed(&world))
    };
    // 200 units: 1,792 ms of travel.
    let (cut, at_start, after) = run(false);
    assert!(at_start.is_some(), "placed once, at its start");
    assert!(!cut, "its loop's deletion never reaches it");
    assert_eq!(after, at_start, "it plays on where it started");
    let (cut, at_start, _) = run(true);
    assert!(at_start.is_none(), "no travel: tracked");
    assert!(cut, "tracked: its speech class deletes it with its loop");
}

#[test]
fn halo_ce_refused_detail_retries_without_spatial_updates_while_waiting_for_feedback() {
    use crate::sound::looping_sound_definitions::LoopDetail;

    let game = GameId::HaloCe;
    let mut looping = (*looping_in(game, "sound\\ac_loop", "sound\\ac_body")).clone();
    looping.details = vec![LoopDetail {
        name: "d".into(),
        sound: Some("sound\\det".into()),
        period_bounds: (2.0, 2.0),
        ..LoopDetail::default()
    }];
    let mut detail = (*sound_in(game, "sound\\det", 1, None)).clone();
    detail.encoding = Some(0);
    detail.ce_44khz = true; // CE has no compatible logical channel.
    let mut plan = SoundPlan::empty(game);
    plan.insert_sound(far_sound(game, "sound\\ac_body"));
    plan.insert_sound(Arc::new(detail));
    plan.insert_looping(Arc::new(looping));
    plan.owners = vec![owner(0, [200.0, 0.0, 0.0])];
    let mut world = SoundWorld::new(world_id(), Arc::new(plan));
    let mut clock = WorldClock::new(60.0);

    let refused_start = |batch: &SoundBatch| {
        let (index, request, at) = batch.ops.iter().enumerate().find_map(|(index, op)| match op {
            SoundOp::Start { request, role, at, .. } if role.part & 0x2_0000 != 0 => Some((index, *request, *at)),
            _ => None,
        })?;
        assert!(at.as_ticks() > batch.to.0 as f64, "the start carries the detail's travel delay");
        assert!(matches!(batch.ops.get(index + 1), Some(SoundOp::Cancel { request: cancelled, fade_ms }) if *cancelled == request && *fade_ms == 0.0));
        Some(request)
    };
    let first = (0..30)
        .find_map(|_| {
            let batch = advance(&mut world, &mut clock, &[], &[]);
            let request = refused_start(&batch)?;
            assert!(!batch.ops.iter().any(|op| matches!(op, SoundOp::SetSpatial { request: id, .. } if *id == request)));
            Some(request)
        })
        .expect("the first refused detail is submitted");

    // Advance only 100 ms and withhold Ended. A fresh request proves the
    // deadline is still overdue; the two-second period was not committed.
    let retry = advance(&mut world, &mut clock, &[], &[]);
    let second = refused_start(&retry).expect("the detail retries on the next update");
    assert_ne!(first, second);
    assert!([first, second].iter().all(|id| world.live.contains_key(id) && !world.doppler.contains_key(id)));
    assert!(!retry.ops.iter().any(|op| matches!(op, SoundOp::SetSpatial { request, .. } if *request == first || *request == second)));
    assert!(retry.ops.iter().any(|op| matches!(op, SoundOp::SetSpatial { request, .. } if world.live[request].persistent)));

    let feedback = world.feedback(&[PlaybackFeedback::Ended { request: first, reason: SilenceReason::Cancelled, frame: 0 }]);
    assert!(!world.live.contains_key(&first));
    assert!(world.live.contains_key(&second));
    assert!(feedback.ops.is_empty());
}

/// Halo CE to Reach: an object impulse's tracker (`impulse_tracker`) fails
/// for a root in no cluster. The game calls it before it makes the sound,
/// which then never starts, and at each update after: a sound already
/// playing is deleted when its class stops with its object, and any other
/// stays where it was last placed. A root that leaves every cluster keeps
/// the one it had, so that takes a change of structure BSPs.
#[test]
fn a_root_in_no_cluster_fails_its_object_impulses_tracker() {
    use crate::sound::sound_scene::Halo2RootSphere;
    let listener = [0.0, 0.0, 5.0];
    let pose = |z: f32| OwnerPose { owner: OwnerRef::LevelObject(0), transform: translation(0.0, 0.0, z), markers: Vec::new(), functions: Vec::new(), node_zero: None, teleported: false, speed: None };
    for (game, speech) in [GameId::HaloCe, GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach].into_iter().flat_map(|game| [(game, true), (game, false)]) {
        // A world whose root was created at `z`; the slab (z in ±1) is
        // outside every cluster.
        let make = |z: f32| {
            let o = bare_owner(0, [0.0, 0.0, z]);
            let parts = vec![effect_part("fx\\a", 0, 0, "sound\\fx_body", false)];
            let mut p = (*effect_plan(game, parts, vec![o.clone()], vec![counted_class(0, "c", speech)])).clone();
            p.obstruction = Some(Arc::new(crate::sound::sound_obstruction::tests::world(-1.0, 1.0, 100.0)));
            p.halo2_root_spheres = [(o.locator.clone(), Halo2RootSphere { transform: o.transform, node_zero: None, offset: [0.0; 3], shift: [0.0; 3], radius: 0.0 })].into_iter().collect();
            let mut world = SoundWorld::new(world_id(), Arc::new(p));
            let mut clock = WorldClock::new(60.0);
            advance_heard_events(&mut world, &mut clock, listener, &[], &[], Vec::new());
            (world, clock)
        };
        let fire = |world: &mut SoundWorld, clock: &mut WorldClock| {
            let fired = advance_heard_events(world, clock, listener, &[], &[], vec![(0, entered("fx\\a", 0, 0))]);
            start_ops(&fired).into_iter().map(|(q, _, _, _)| q).find(|q| world.live.get(q).is_some_and(|r| !r.persistent))
        };

        let (mut world, mut clock) = make(0.0);
        assert_eq!(fire(&mut world, &mut clock), None, "{game:?}: a root never in a cluster");
        assert!(recorded(&world, SilenceReason::GameLimit).iter().any(|d| d.contains("it never starts")), "{game:?}");

        let (mut world, mut clock) = make(5.0);
        let shot = fire(&mut world, &mut clock).unwrap_or_else(|| panic!("{game:?}: the one-shot"));
        world.feedback(&[PlaybackFeedback::PieceStarted { request: shot, generation: QueueGeneration(0), seq: 0, frame: 0 }]);
        let moved = advance_heard_events(&mut world, &mut clock, listener, &[pose(0.5)], &[], Vec::new());
        assert!(!moved.ops.iter().any(|op| stops(op, shot)), "{game:?}: the root keeps its cluster in the slab");
        assert!(matches!(world.live[&shot].kind, RequestKind::Impulse { owner: Some(0), .. }), "{game:?}: and the sound its tracker");

        // Other structure BSPs: every root connects again.
        world.root_connections.clear();
        let next = advance_heard_events(&mut world, &mut clock, listener, &[pose(0.0)], &[], Vec::new());
        let cut = next.ops.iter().any(|op| matches!(op, SoundOp::Cancel { request, fade_ms } if *request == shot && *fade_ms == 0.0));
        assert_eq!(cut, speech, "{game:?}: speech is deleted, any other plays on");
        if !speech {
            let r = &world.live[&shot];
            assert!(matches!(r.kind, RequestKind::Impulse { owner: None, .. }), "{game:?}");
            assert_eq!(r.untracked, Some(FixedSource { position: [0.0, 0.0, 0.5], location: Some(ClusterReference { bsp: 0, cluster: 0 }) }), "{game:?}: the source its tracker wrote last");
        }
    }
}

/// `halo2_tag_test` `0x44C530`: an object impulse's source takes its
/// root's location (the root's map connection), not a point of its own.
#[test]
fn halo2_object_impulses_take_their_roots_location() {
    use crate::sound::sound_scene::Halo2RootSphere;
    let game = GameId::Halo2;
    let listener = [0.0, 0.0, 5.0];
    // The owner stands in the slab (no cluster); its root sphere's center
    // is `center_z` up from its origin.
    let run = |center_z: f32| {
        let o = bare_owner(0, [0.0; 3]);
        let parts = vec![effect_part("fx\\a", 0, 0, "sound\\fx_body", false)];
        let mut p = (*effect_plan(game, parts, vec![o.clone()], vec![counted_class(0, "c", true)])).clone();
        p.obstruction = Some(Arc::new(two_cluster_world(255)));
        p.halo2_root_spheres = [(o.locator.clone(), Halo2RootSphere { transform: o.transform, node_zero: None, offset: [0.0, 0.0, center_z], shift: [0.0; 3], radius: 0.0 })].into_iter().collect();
        let mut world = SoundWorld::new(world_id(), Arc::new(p));
        let mut clock = WorldClock::new(60.0);
        advance_heard_events(&mut world, &mut clock, listener, &[], &[], Vec::new());
        let fired = advance_heard_events(&mut world, &mut clock, listener, &[], &[], vec![(0, entered("fx\\a", 0, 0))]);
        let shot = start_ops(&fired).into_iter().map(|(q, _, _, _)| q).find(|q| world.live.get(q).is_some_and(|r| !r.persistent))?;
        world.feedback(&[PlaybackFeedback::PieceStarted { request: shot, generation: QueueGeneration(0), seq: 0, frame: 0 }]);
        let next = advance_heard_events(&mut world, &mut clock, listener, &[], &[], Vec::new());
        assert!(!next.ops.iter().any(|op| stops(op, shot)));
        let r = &world.live[&shot];
        assert!(matches!(r.kind, RequestKind::Impulse { owner: Some(0), .. }));
        Some(r.inaudible_until_ms.is_some())
    };
    // The root's center is in the listener's cluster: tracked and heard,
    // though the owner's own origin is in no cluster.
    assert_eq!(run(5.0), Some(false));
    // The root is in no cluster: the tracker refuses the sound.
    assert_eq!(run(0.0), None);
}

/// The unit, its sound point and the listener can be in different
/// clusters. Changing only the animation state must change audibility;
/// the tracker itself fails only when the root has no cluster.
#[test]
fn halo2_user_animation_locates_the_impulse_at_its_marker_after_root_validation() {
    use crate::sound::sound_scene::Halo2RootSphere;

    let above = [0.0, 0.0, 5.0];
    let below = [0.0, 0.0, -5.0];
    let mut plan = SoundPlan::empty(GameId::Halo2);
    plan.obstruction = Some(Arc::new(two_cluster_world(255)));
    for (index, kind) in [ObjectType::Biped, ObjectType::Vehicle, ObjectType::Scenery].into_iter().enumerate() {
        let mut o = bare_owner(index as u32, below);
        o.kind = Some(kind.into());
        o.markers.push(("head".to_owned(), translation(0.0, 0.0, 10.0)));
        let sphere = Halo2RootSphere { transform: o.transform, node_zero: None, offset: [0.0; 3], shift: [0.0; 3], radius: 0.0 };
        plan.halo2_root_spheres.insert(o.locator.clone(), sphere);
        plan.owners.push(o);
    }
    let mut world = SoundWorld::new(world_id(), Arc::new(plan));
    let mut clock = WorldClock::new(60.0);
    advance_heard_events(&mut world, &mut clock, above, &[], &[], Vec::new());
    let gate = |w: &SoundWorld, i: usize| {
        let owner = &w.owners[i];
        let point = SoundWorld::owner_point(owner, Some("head"));
        assert_eq!(point, above);
        w.h2_cluster_gate(w.impulse_source_cluster(owner, point))
    };
    assert!(matches!(gate(&world, 0), ClusterGate::Path(256.0)));
    world.set_placed_user_animations([0, 1, 2]);
    assert!(matches!(gate(&world, 0), ClusterGate::Open));
    assert!(matches!(gate(&world, 1), ClusterGate::Open));
    assert!(matches!(gate(&world, 2), ClusterGate::Path(256.0)), "scenery is not a unit");
    assert!(matches!(world.h2_cluster_gate(world.attachment_cluster(&world.owners[0])), ClusterGate::Path(256.0)));
    assert!(matches!(world.h2_cluster_gate(world.impulse_source_cluster(&world.owners[0], [0.0; 3])), ClusterGate::Closed));
    assert!(matches!(world.root_location(&world.owners[0]), Some(Some(_))));
    world.set_placed_user_animations([]);
    assert!(matches!(gate(&world, 0), ClusterGate::Path(256.0)), "stop without a pose change");

    world.set_placed_user_animations([0]);
    let locator = world.owners[0].planned.locator.clone();
    let unconnected = unconnected_root(&world);
    world.root_connections.insert(locator, unconnected);
    assert_eq!(world.impulse_location(&world.owners[0], above), Some(None), "the marker cannot rescue a disconnected root");
}

/// A root created in the slab, its origin there too: in no cluster.
fn unconnected_root(world: &SoundWorld) -> RootConnection {
    let sphere = RootSphere { centre: [0.0; 3], radius: 0.0, body: [0.0; 3], origin: [0.0; 3] };
    RootConnection::update(world.plan.game, None, sphere, world.plan.obstruction.as_ref().expect("the level's geometry"))
}

/// The callback takes its node from before the animation update. Multiple
/// cue frames in one update share it; placement then reads the new pose.
#[test]
fn halo2_scripted_cues_share_the_pre_advance_pose_then_follow_the_owner() {
    let mut plan = (*cue_plan(GameId::Halo2, &[], false)).clone();
    let mut unit = bare_owner(0, [1.0, 0.0, 0.0]);
    unit.kind = Some(ObjectType::Biped.into());
    unit.animation_graph = Some("g".to_owned());
    let transform = unit.transform;
    plan.owners = vec![unit];
    // The two rows name distinct sounds. H2's same-moment check
    // (0x42F400) refuses a second copy of one sound on this owner.
    plan.insert_sound(sound_in(GameId::Halo2, "sound\\step", 1, None));
    let cues = &mut Arc::make_mut(plan.animation_sounds.get_mut("g").unwrap()).cues;
    cues[0].marker = Some("hand".into());
    cues.push(crate::sound::game_sound::AnimationSoundCue {
        frame: 11, ordinal: 1, sound: "sound\\step".into(), marker: Some("absent".into()), ..cues[0].clone()
    });
    let mut world = SoundWorld::new(world_id(), Arc::new(plan));
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    world.set_placed_user_animations([0]);
    let at = |x| translation(x, 0.0, 0.0);
    world.set_placed_animation_cue_pose(0, vec![("Hand".into(), at(2.0)), ("hand".into(), at(7.0))], Some(at(3.0)));
    let after = OwnerPose {
        owner: OwnerRef::LevelObject(0), transform, markers: vec![("hand".into(), at(4.0))],
        functions: Vec::new(), node_zero: Some(at(5.0)), teleported: false, speed: None,
    };
    let later = StepEventKind::AnimationCue {
        graph: "g".to_owned(), animation: 0, frame: 11, table: crate::game::world_clock::AnimationCueTable::Sound, index: 1, reverse: false,
    };
    let batch = advance_heard_events(&mut world, &mut clock, [0.0; 3], &[after], &[], vec![(0, cue_at("g", 0)), (0, later)]);
    let starts = start_ops(&batch);
    assert_eq!(starts.len(), 2, "one start for each cue: {:?}", world.recent);
    for (i, (request, _, _, voice)) in starts.iter().enumerate() {
        assert_eq!(voice.spatial.distance, 2.0 + i as f32);
        assert!(batch.ops.iter().any(|op|
            matches!(op, SoundOp::SetSpatial { request: id, spatial } if id == request && spatial.distance == 4.0 + i as f32)
        ));
    }
    let next = advance_heard_events(&mut world, &mut clock, [0.0; 3], &[], &[], vec![(0, cue_at("g", 0))]);
    assert_eq!(start_ops(&next)[0].3.spatial.distance, 4.0, "the callback pose lasts only one advance");
}

/// The tracker can keep a playing voice attached to a connected root even
/// while its marker passes through a gap between clusters. The range gate
/// must react to the marker, including going back to the root on Stop.
#[test]
fn halo2_scripted_marker_crosses_a_cluster_boundary_on_a_playing_impulse() {
    use crate::sound::sound_scene::Halo2RootSphere;

    let mut plan = (*cue_plan(GameId::Halo2, &[], false)).clone();
    let mut unit = bare_owner(0, [0.0, 0.0, -5.0]);
    unit.kind = Some(ObjectType::Biped.into());
    unit.animation_graph = Some("g".to_owned());
    unit.markers.push(("head".into(), translation(0.0, 0.0, 10.0)));
    let transform = unit.transform;
    let sphere = Halo2RootSphere { transform, node_zero: None, offset: [0.0; 3], shift: [0.0; 3], radius: 0.0 };
    plan.halo2_root_spheres.insert(unit.locator.clone(), sphere);
    plan.owners = vec![unit];
    plan.obstruction = Some(Arc::new(two_cluster_world(255)));
    Arc::make_mut(plan.animation_sounds.get_mut("g").unwrap()).cues[0].marker = Some("head".into());
    let mut world = SoundWorld::new(world_id(), Arc::new(plan));
    let mut clock = WorldClock::new(60.0);
    let listener = [2.0, 0.0, 5.0];
    advance_heard_events(&mut world, &mut clock, listener, &[], &[], vec![]);
    world.set_placed_user_animations([0]);
    let posted = advance_heard_events(&mut world, &mut clock, listener, &[], &[], vec![(0, cue_at("g", 0))]);
    let request = start_ops(&posted).first().expect("the cue posted an impulse").0;
    world.feedback(&[PlaybackFeedback::PieceStarted { request, generation: QueueGeneration(0), seq: 0, frame: 0 }]);
    let check = |world: &SoundWorld, heard| {
        let live = &world.live[&request];
        assert!(matches!(&live.kind, RequestKind::Impulse { owner: Some(0), marker: Some(name) } if name == "head"));
        assert_eq!(world.one_shot_audible(live), Some(heard));
        assert_eq!(live.inaudible_until_ms.is_none(), heard);
        assert_eq!(world.placed_transform(0), Some(transform));
    };
    check(&world, true);
    for z in [0.0, 5.0, 0.0] {
        let pose = OwnerPose {
            owner: OwnerRef::LevelObject(0), transform, markers: vec![("head".into(), translation(0.0, 0.0, z))],
            functions: Vec::new(), node_zero: Some(transform), teleported: false, speed: None,
        };
        let batch = advance_heard_events(&mut world, &mut clock, listener, &[pose], &[], vec![]);
        assert!(!batch.ops.iter().any(|op| matches!(op, SoundOp::Cancel { request: id, .. } if *id == request)));
        check(&world, z > 0.0);
    }
    world.set_placed_user_animations([]);
    advance_heard_events(&mut world, &mut clock, listener, &[], &[], vec![]);
    check(&world, true);
}

#[test]
fn halo2_reconcile_reconnects_remapped_and_replaced_roots_and_drops_old_geometry() {
    use crate::sound::sound_scene::Halo2RootSphere;

    let mut plan = SoundPlan::empty(GameId::Halo2);
    plan.obstruction = Some(Arc::new(two_cluster_world(255)));
    let make_owner = |row, z| {
        let mut owner = bare_owner(row, [0.0, 0.0, z]);
        owner.kind = Some(ObjectType::Biped.into());
        owner.locator = OwnerLocator::Placement { source: "scenario".to_owned(), kind: ObjectType::Biped.into(), block_index: row };
        owner
    };
    let spheres = |owners: &[PlannedOwner]| owners.iter().map(|o| {
        let sphere = Halo2RootSphere { transform: o.transform, node_zero: None, offset: [0.0; 3], shift: [0.0; 3], radius: 0.0 };
        (o.locator.clone(), sphere)
    }).collect();
    plan.owners = (0..4).map(|row| make_owner(row, 5.0)).collect();
    plan.halo2_root_spheres = spheres(&plan.owners);
    let mut world = SoundWorld::new(world_id(), Arc::new(plan.clone()));
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    let old_ids: HashMap<_, _> = world.placed_owner_ids().collect();
    assert_eq!(world.root_connections.values().filter(|c| c.location.is_some()).count(), 4);

    let kind = ObjectType::Biped.into();
    let edits = [
        RowEdit::Deleted { source: "scenario".to_owned(), kind, block_index: 0 },
        RowEdit::Inserted { source: "scenario".to_owned(), kind, block_index: 1 },
        RowEdit::Replaced { source: "scenario".to_owned(), kind, block_index: 3 },
    ];
    plan.owners = (0..4).map(|row| make_owner(row, 0.0)).collect();
    plan.halo2_root_spheres = spheres(&plan.owners);
    plan.obstruction = Some(Arc::new(two_cluster_world(255)));
    world.reconcile_with_edits(Arc::new(plan.clone()), &edits);
    let new_ids: HashMap<_, _> = world.placed_owner_ids().collect();
    assert_eq!(new_ids[&0], old_ids[&1], "the shifted owner keeps its sound identity");
    assert_eq!(new_ids[&2], old_ids[&2]);
    assert_ne!(new_ids[&3], old_ids[&3]);
    world.set_placed_user_animations([0, 1, 2, 3]);
    advance(&mut world, &mut clock, &[], &[]);
    let location = |world: &SoundWorld, object| {
        let index = world.find_owner(&OwnerRef::LevelObject(object)).unwrap();
        world.impulse_location(&world.owners[index], [0.0, 0.0, 5.0])
    };
    for object in [0, 1, 3] {
        assert_eq!(location(&world, object), Some(None), "object {object} must connect as a new root");
    }
    assert_eq!(location(&world, 2), Some(Some(ClusterReference { bsp: 0, cluster: 0 })), "same root and spatial geometry retain the last valid connection");

    let mut changed = two_cluster_world(255);
    changed.bsps[0].leaf_clusters.swap(0, 1);
    plan.obstruction = Some(Arc::new(changed));
    world.reconcile(Arc::new(plan));
    advance(&mut world, &mut clock, &[], &[]);
    assert_eq!(location(&world, 2), Some(None), "a connection is invalid after its BSP's leaf-to-cluster map changes");
}

#[test]
fn halo2_machine_impulses_take_the_door_portal_side_after_root_validation() {
    use crate::sound::sound_obstruction::{ObstructionQuery, tests::h2_door_test_world};
    use crate::sound::sound_scene::Halo2RootSphere;

    let game = GameId::Halo2;
    let mut door = bare_owner(0, [0.0, 0.0, -5.0]);
    door.kind = Some(ObjectType::Machine.into());
    let ordinary = bare_owner(1, [0.0, 0.0, -5.0]);
    let mut plan = SoundPlan::empty(game);
    plan.obstruction = Some(Arc::new(h2_door_test_world()));
    for owner in [&door, &ordinary] {
        let sphere = Halo2RootSphere { transform: owner.transform, node_zero: None, offset: [0.0; 3], shift: [0.0; 3], radius: 0.0 };
        plan.halo2_root_spheres.insert(owner.locator.clone(), sphere);
    }
    plan.owners = vec![door, ordinary];
    let mut world = SoundWorld::new(world_id(), Arc::new(plan));
    let above = [0.0, 0.0, 5.0];
    let below = [0.0, 0.0, -5.0];
    let mut clock = WorldClock::new(60.0);
    advance_heard_events(&mut world, &mut clock, above, &[], &[], Vec::new());
    let cluster = |cluster| ClusterReference { bsp: 0, cluster };
    assert_eq!(world.impulse_location(&world.owners[0], below), Some(Some(cluster(0))));
    assert_eq!(world.impulse_location(&world.owners[1], below), Some(Some(cluster(1))));
    assert!(matches!(world.h2_cluster_gate(world.impulse_source_cluster(&world.owners[0], below)), ClusterGate::Open));
    assert!(matches!(world.h2_cluster_gate(world.impulse_source_cluster(&world.owners[1], below)), ClusterGate::Path(256.0)));
    let obstruction = world.plan.obstruction.as_ref().unwrap();
    let ordinary_query = ObstructionQuery { huge_transmission: true, ..Default::default() };
    assert!(obstruction.obstruct_query(game, above, below, &ordinary_query).detail.obstruction > 0.0);
    let door_query = ObstructionQuery { source_cluster: Some(cluster(0)), ..ordinary_query };
    assert_eq!(obstruction.obstruct_query(game, above, below, &door_query).detail.obstruction, 0.0, "same positions, door source is in the listener's cluster");
    let ray = ObstructionQuery { huge_transmission: false, ..door_query };
    assert!(obstruction.obstruct_query(game, above, below, &ray).detail.obstruction > 0.0, "a small source still casts its obstruction ray");

    advance_heard_events(&mut world, &mut clock, below, &[], &[], Vec::new());
    assert_eq!(world.impulse_location(&world.owners[0], below), Some(Some(cluster(1))));
    world.listener.position = above;
    let locator = world.owners[0].planned.locator.clone();
    let unconnected = unconnected_root(&world);
    world.root_connections.insert(locator, unconnected);
    assert_eq!(world.impulse_location(&world.owners[0], below), Some(None), "a door mapping cannot rescue a root that never connected");
}

#[test]
fn removing_a_silent_halo2_door_does_not_promote_its_competitor_until_bsp_activation() {
    use crate::sound::sound_obstruction::tests::{h2_door_test_world, h2_door_test_world_with_machines};
    use crate::sound::sound_scene::Halo2RootSphere;

    let listener = [0.0, 0.0, 5.0];
    let point = [0.0, 0.0, -5.0];
    let mut door = bare_owner(2, point);
    door.kind = Some(ObjectType::Machine.into());
    let mut plan = SoundPlan::empty(GameId::Halo2);
    plan.obstruction = Some(Arc::new(h2_door_test_world()));
    plan.halo2_root_spheres.insert(door.locator.clone(), Halo2RootSphere {
        transform: door.transform, node_zero: None, offset: [0.0; 3], shift: [0.0; 3], radius: 0.0,
    });
    plan.owners.push(door);
    let mut world = SoundWorld::new(world_id(), Arc::new(plan.clone()));
    let mut clock = WorldClock::new(60.0);
    let side = |world: &SoundWorld| world.impulse_location(&world.owners[0], point).flatten().unwrap().cluster;
    advance_heard_events(&mut world, &mut clock, listener, &[], &[], vec![]);
    assert_eq!(side(&world), 1, "object 0 owns the portal so object 2 uses the root");
    assert_eq!(world.find_owner(&OwnerRef::LevelObject(0)), None);
    advance_heard_events(&mut world, &mut clock, listener, &[], &[OwnerRef::LevelObject(0)], vec![]);
    assert_eq!(side(&world), 1, "the surviving door still uses its own root after live removal");
    world.reconcile(Arc::new(plan.clone()));
    assert_eq!(side(&world), 1, "an unrelated settings edit retains live removals");
    plan.obstruction = Some(Arc::new(h2_door_test_world_with_machines(&[(2, 20, 2)])));
    world.reconcile(Arc::new(plan.clone()));
    assert_eq!(side(&world), 1, "a fresh plan for the same BSP must not install its new winner");
    let mut next_bsp = h2_door_test_world_with_machines(&[(2, 20, 2)]);
    next_bsp.classic_active_structures[0].1.as_mut().unwrap().path = "next_bsp".to_owned();
    plan.obstruction = Some(Arc::new(next_bsp));
    world.reconcile(Arc::new(plan));
    assert_eq!(side(&world), 0, "a different active structure set installs the new BSP's winner");
}

#[test]
fn halo2_door_reconcile_keeps_only_the_same_live_datum_across_moves_and_row_edits() {
    use crate::sound::sound_obstruction::tests::h2_door_test_world_with_machines;
    use crate::structures::structure_bsp_constants::ClusterReference;

    let kind = ObjectType::Machine.into();
    let listener = ClusterReference { bsp: 0, cluster: 1 };
    let portal_side = Some(ClusterReference { bsp: 0, cluster: 1 });
    let mut plan = SoundPlan::empty(GameId::Halo2);
    let mut door = bare_owner(1, [0.0, 0.0, -5.0]);
    door.kind = Some(kind);
    door.locator = OwnerLocator::Placement { source: "scenario".to_owned(), kind, block_index: 1 };
    door.level_object = Some(4);
    plan.owners.push(door);
    plan.obstruction = Some(Arc::new(h2_door_test_world_with_machines(&[(4, 10, 1), (6, 20, 2)])));
    let mut world = SoundWorld::new(world_id(), Arc::new(plan.clone()));
    let side = |world: &SoundWorld, object| {
        let obstruction = world.plan.obstruction.as_deref().unwrap();
        match &world.h2_doors {
            Some(active) => active.source_cluster(obstruction, object, listener),
            None => obstruction.h2_door_source_cluster(object, listener),
        }
    };
    assert_eq!(side(&world, 4), portal_side);
    assert_eq!(side(&world, 6), None);

    plan.owners[0].transform[11] = -6.0;
    plan.owners[0].level_object = Some(3);
    plan.owners[0].locator = OwnerLocator::Placement { source: "scenario".to_owned(), kind, block_index: 0 };
    plan.obstruction = Some(Arc::new(h2_door_test_world_with_machines(&[(5, 20, 1), (3, 10, 0)])));
    world.reconcile_with_edits(Arc::new(plan.clone()), &[RowEdit::Deleted { source: "scenario".to_owned(), kind, block_index: 0 }]);
    assert_eq!(side(&world, 3), portal_side, "a shifted and moved machine keeps its activated range");
    assert_eq!(side(&world, 4), None, "the old preview object index has no assignment");
    assert_eq!(side(&world, 5), None, "the closer silent machine does not gain an assignment");

    world.reconcile_with_edits(Arc::new(plan), &[RowEdit::Replaced { source: "scenario".to_owned(), kind, block_index: 0 }]);
    assert_eq!(side(&world, 3), None, "a known replacement cannot inherit even the same index and object ID");
    assert_eq!(side(&world, 5), None, "retiring an assignment leaves the silent competitor unmapped");
}

fn post_names(batch: &SoundBatch) -> Vec<String> {
    batch.ops.iter().filter_map(|op| if let SoundOp::PostEvent { event_name, .. } = op { Some(event_name.clone()) } else { None }).collect()
}

/// producer-state.md "H4 and H2AMP": an empty vehicle posts nothing, an
/// occupied one its `in`, emptied again its `out`, and occupied again `in`.
#[test]
fn a_wwise_vehicle_loop_follows_its_seat() {
    use crate::sound::sound_definitions::SoundEvents;
    let mut p = wwise_plan();
    p.insert_sound(wwise_sound("sound\\ac_out", SoundEvents { event: Some("stop_ac".into()), ..SoundEvents::default() }));
    let mut l = (*p.looping("sound\\ac_loop").expect("the loop")).clone();
    l.tracks[0].out = Some("sound\\ac_out".to_owned());
    p.insert_looping(Arc::new(l));
    let mut vehicle = owner(0, [5.0, 0.0, 0.0]);
    vehicle.attachments[0].primary_scale = Some("engine".to_owned());
    vehicle.attachments[0].turn_off_with = Some("driver_seat_occupied".to_owned());
    p.owners = vec![vehicle];
    let mut world = SoundWorld::new(world_id(), Arc::new(p));
    let mut clock = WorldClock::new(60.0);
    let first = advance(&mut world, &mut clock, &[], &[]);
    assert!(post_names(&first).is_empty(), "empty: no event");
    let seat = |occupied: bool| OwnerPose {
        owner: OwnerRef::LevelObject(0),
        transform: translation(5.0, 0.0, 0.0),
        markers: Vec::new(),
        // The host's `engine` carries its gate: inactive in an empty seat.
        functions: vec![("engine".to_owned(), if occupied { 0.0 } else { f32::NAN })],
        node_zero: None,
        teleported: false,
        speed: None,
    };
    let on = advance(&mut world, &mut clock, &[seat(true)], &[]);
    assert_eq!(post_names(&on), vec!["play_ac".to_owned()]);
    let off = advance(&mut world, &mut clock, &[seat(false)], &[]);
    assert_eq!(post_names(&off), vec!["stop_ac".to_owned()]);
    let back = advance(&mut world, &mut clock, &[seat(true)], &[]);
    assert_eq!(post_names(&back), vec!["play_ac".to_owned()]);
}

/// H4 `0x140212350` / H2AMP `0x14020E020` case 4: a record that goes
/// inactive while its loop plays, with no `out`, stops its start at once
/// (`StopPlayingID` on a shared game object, `0x14034C380` /
/// `0x140349530`; `StopAll` on its own, `0x14034C1F0` / `0x1403493A0`; no
/// transition), not over the track's fade-out; active again, it posts its
/// start again.
#[test]
fn a_wwise_loop_without_an_out_is_cut_when_its_record_goes_inactive() {
    let mut p = wwise_plan();
    let mut l = (*p.looping("sound\\ac_loop").expect("the loop")).clone();
    l.tracks[0].out = None;
    l.tracks[0].fade_out_s = 0.5;
    p.insert_looping(Arc::new(l));
    let mut vehicle = owner(0, [5.0, 0.0, 0.0]);
    vehicle.attachments[0].primary_scale = Some("engine".to_owned());
    p.owners = vec![vehicle];
    let mut world = SoundWorld::new(world_id(), Arc::new(p));
    let mut clock = WorldClock::new(60.0);
    let seat = |occupied: bool| OwnerPose {
        owner: OwnerRef::LevelObject(0),
        transform: translation(5.0, 0.0, 0.0),
        markers: Vec::new(),
        functions: vec![("engine".to_owned(), if occupied { 1.0 } else { f32::NAN })],
        node_zero: None,
        teleported: false,
        speed: None,
    };
    let on = advance(&mut world, &mut clock, &[seat(true)], &[]);
    let start = on.ops.iter().find_map(|op| if let SoundOp::PostEvent { request, .. } = op { Some(*request) } else { None }).expect("the start posts");
    let off = advance(&mut world, &mut clock, &[seat(false)], &[]);
    assert!(post_names(&off).is_empty(), "no `out` to post");
    assert!(off.ops.iter().any(|op| matches!(op, SoundOp::Cancel { request, fade_ms } if *request == start && *fade_ms == 0.0)), "cut with no transition: {:?}", off.ops);
    let back = advance(&mut world, &mut clock, &[seat(true)], &[]);
    assert_eq!(post_names(&back).len(), 1, "the start posts again");
}

/// wwise.md "Dispatch" 2–3 (H2AMP `0x1403455F0` / `0x1403471F0`): a failed
/// start with `delay start if sound bank not loaded` retries every 10
/// updates and posts its fallback after 60; a retry the session takes ends
/// the countdown. A loop's start queues its entry too, and its record also
/// retries on its own (H4 360 `SoundPostEvent` `0x82F816F8` returns 0 after
/// `AddDelayedSound`; `update_potentially_audible_looping_sound`
/// `0x82F88998` then goes to state 6): two updates on the record posts, at
/// the tenth the entry does.
#[test]
fn a_delayed_wwise_start_retries_and_then_falls_back() {
    use crate::sound::sound_definitions::SoundEvents;
    let build = || {
        let mut p = wwise_plan();
        let mut start = SoundDefinition::empty("sound\\ac_in", GameId::Halo4);
        start.events = SoundEvents { event: Some("play_ac".into()), fallback_event: Some("play_ac_fallback".into()), delay_if_bank_missing: true, ..SoundEvents::default() };
        p.insert_sound(Arc::new(start));
        p.effect_sounds.insert("fx\\a".to_owned(), Arc::new(vec![effect_part("fx\\a", 0, 0, "sound\\ac_in", false)]));
        p.owners = vec![bare_owner(0, [5.0, 0.0, 0.0])];
        p
    };
    let post_of = |batch: &SoundBatch| batch.ops.iter().find_map(|op| if let SoundOp::PostEvent { request, .. } = op { Some(*request) } else { None }).expect("a post");
    let unknown = |request: RequestId| PlaybackFeedback::Ended { request, reason: SilenceReason::UnknownEvent, frame: 0 };
    let fire = |world: &mut SoundWorld, clock: &mut WorldClock| {
        advance(world, clock, &[], &[]);
        advance_events(world, clock, 6, &[], &[], vec![(0, entered("fx\\a", 0, 0))])
    };

    let mut world = SoundWorld::new(world_id(), Arc::new(build()));
    let mut clock = WorldClock::new(60.0);
    let first = fire(&mut world, &mut clock);
    let primary = post_of(&first);
    let occurrence = world.occurrence(primary).expect("an effect occurrence");
    let failed = world.feedback(&[unknown(primary)]);
    assert!(post_names(&failed).is_empty(), "no fallback at once");
    let retry = advance_events(&mut world, &mut clock, 10, &[], &[], Vec::new());
    assert_eq!(post_names(&retry), vec!["play_ac".to_owned()]);
    world.feedback(&[unknown(post_of(&retry))]);
    let rest = advance_events(&mut world, &mut clock, 60, &[], &[], Vec::new());
    assert_eq!(post_names(&rest), vec!["play_ac".to_owned(), "play_ac_fallback".to_owned()]);
    let fallback = posted(&rest, "play_ac_fallback")[0];
    assert_eq!(world.occurrence(fallback), Some(occurrence));
    let after = advance_events(&mut world, &mut clock, 60, &[], &[], Vec::new());
    assert!(post_names(&after).is_empty(), "the entry is gone");

    let mut world = SoundWorld::new(world_id(), Arc::new(build()));
    let mut clock = WorldClock::new(60.0);
    let first = fire(&mut world, &mut clock);
    world.feedback(&[unknown(post_of(&first))]);
    let retry = advance_events(&mut world, &mut clock, 10, &[], &[], Vec::new());
    let request = post_of(&retry);
    world.feedback(&[
        PlaybackFeedback::Admitted { request, frame: 0 },
        PlaybackFeedback::WwisePosted { request, frame: 0 },
    ]);
    let rest = advance_events(&mut world, &mut clock, 120, &[], &[], Vec::new());
    assert!(post_names(&rest).is_empty(), "a taken retry ends the countdown");

    // A loop's start.
    let mut p = build();
    p.owners = vec![owner(0, [5.0, 0.0, 0.0])];
    let mut world = SoundWorld::new(world_id(), Arc::new(p));
    let mut clock = WorldClock::new(60.0);
    let first = advance(&mut world, &mut clock, &[], &[]);
    assert_eq!(post_names(&first), vec!["play_ac".to_owned()]);
    world.feedback(&[unknown(post_of(&first))]);
    let names: Vec<Vec<String>> = (0..10).map(|_| post_names(&advance_events(&mut world, &mut clock, 1, &[], &[], Vec::new()))).collect();
    for (update, posts) in names.iter().enumerate() {
        let expected: Vec<String> = if update == 1 || update == 9 { vec!["play_ac".to_owned()] } else { Vec::new() };
        assert_eq!(posts, &expected, "update {}", update + 1);
    }
}

// ---- Fixes from the research audit, wave 4 ----

/// One step of `ticks` whose host skipped `skipped`'s refresh.
fn advance_skipping(world: &mut SoundWorld, clock: &mut WorldClock, ticks: u64, skipped: &[OwnerRef]) -> SoundBatch {
    let step = clock.advance_ticks(ticks);
    let events = StepEvents::default();
    let input = SoundStep { step, listener: ListenerState::default(), listener_teleported: false, listener_cluster: ListenerCluster::default(), owners: &[], removed: &[], events: &events, weather: None, raining: None, underwater: None, skipped };
    world.advance(&input)
}

#[test]
fn skipped_placements_resolve_like_individual_owner_lookups() {
    let mut plan = SoundPlan::empty(GameId::HaloReach);
    plan.owners = vec![owner(0, [0.0; 3]), owner(1, [1.0; 3])];
    let locator = plan.owners[1].locator.clone();
    let mut world = SoundWorld::new(world_id(), Arc::new(plan));
    advance_skipping(&mut world, &mut WorldClock::new(60.0), 1, &[]);
    let skipped = [OwnerRef::LevelObject(0), OwnerRef::Locator(locator), OwnerRef::LevelObject(0), OwnerRef::LevelObject(5000), OwnerRef::Root];
    let expected = skipped.iter().filter_map(|r| world.find_owner(r)).collect::<std::collections::HashSet<_>>();
    assert_eq!(expected.len(), 2);
    assert_eq!(world.skipped_owners(&skipped), expected);
}

/// reach-expiry.md: a Reach loop expires on the first missed game refresh
/// (a render-only pass is no refresh) and comes back on the next refresh
/// as a new voice with the 500 ms re-entry fade.
#[test]
fn a_reach_loop_expires_on_a_missed_refresh_and_reenters() {
    let game = GameId::HaloReach;
    let mut p = SoundPlan::empty(game);
    p.insert_sound(sound_in(game, "sound\\ac_body", 3, None));
    p.insert_looping(looping_in(game, "sound\\ac_loop", "sound\\ac_body"));
    p.owners = vec![owner(0, [5.0, 0.0, 0.0])];
    let mut world = SoundWorld::new(world_id(), Arc::new(p));
    let mut clock = WorldClock::new(60.0);
    let first = advance_skipping(&mut world, &mut clock, 6, &[]);
    let started = starts(&first);
    assert_eq!(started.len(), 1, "{:?}", first.ops);
    let request = started[0].0;
    let skipped = [OwnerRef::LevelObject(0)];
    // Render-only: no tick, no refresh, nothing expires.
    let render = advance_skipping(&mut world, &mut clock, 0, &skipped);
    assert!(!render.ops.iter().any(|op| stops(op, request)), "{:?}", render.ops);
    // The first missed game refresh expires it.
    let missed = advance_skipping(&mut world, &mut clock, 1, &skipped);
    assert!(missed.ops.iter().any(|op| stops(op, request)), "{:?}", missed.ops);
    let again = advance_skipping(&mut world, &mut clock, 1, &skipped);
    assert!(starts(&again).is_empty(), "no new loop while skipped");
    // The next refresh recreates it, fading in over 500 ms.
    let back = advance_skipping(&mut world, &mut clock, 1, &[]);
    let pieces: Vec<&Vec<crate::sound::sound_commands::Piece>> = back.ops.iter().filter_map(|op| if let SoundOp::Start { pieces, .. } = op { Some(pieces) } else { None }).collect();
    assert_eq!(pieces.len(), 1, "{:?}", back.ops);
    assert_ne!(starts(&back)[0].0, request, "a new incarnation");
    assert_eq!(pieces[0].first().map(|p| p.fade_in_ms), Some(crate::sound::looping_sound_manager::REACH_REENTRY_FADE_MS));
}

/// Halo 2's walk was not measured against the host's skip (its own cluster
/// and range gates decide, `h2_attachment_refreshes`): a skipped owner
/// keeps its loop. Halo 3 skips the refresh of an object neither active nor
/// in a listener's PVS (Ares `game_sound.cpp:2826–2866`, the host's
/// `skipped`; `sound_loops_halo3::owner_refreshes`), and
/// `process_looping_sounds` deletes the unrefreshed loop on that update
/// (`looping_sound_manager.cpp:1126–1133`), so its voice stops.
#[test]
fn a_skipped_owner_keeps_its_loop_outside_reach() {
    for (game, keeps) in [(GameId::Halo2, true), (GameId::Halo3, false)] {
        let mut p = SoundPlan::empty(game);
        p.insert_sound(sound_in(game, "sound\\ac_body", 3, None));
        p.insert_looping(looping_in(game, "sound\\ac_loop", "sound\\ac_body"));
        p.owners = vec![owner(0, [5.0, 0.0, 0.0])];
        let mut world = SoundWorld::new(world_id(), Arc::new(p));
        let mut clock = WorldClock::new(60.0);
        let first = advance_skipping(&mut world, &mut clock, 6, &[]);
        let request = starts(&first)[0].0;
        let missed = advance_skipping(&mut world, &mut clock, 6, &[OwnerRef::LevelObject(0)]);
        assert_eq!(!missed.ops.iter().any(|op| stops(op, request)), keeps, "{game:?}: {:?}", missed.ops);
    }
}

/// An animation effect cue inside a step: with the host's effect clock in
/// the loop (`advance_with`), its undelayed sound starts at the cue's own
/// tick in the same step, not at the next step's start.
#[test]
fn an_animation_effect_cue_sounds_at_its_tick_within_the_step() {
    use crate::effects::effect_step_events::EffectClock;
    use crate::effects::effects::times::EffectTimes;
    use crate::game::world_clock::AnimationCueTable;
    let mut p = SoundPlan::empty(GAME);
    p.insert_sound(sound("sound\\shot", 1));
    let part = crate::sound::game_sound::EffectSound { effect: "fx\\muzzle".to_owned(), event: 0, part: 0, sound: "sound\\shot".to_owned(), looping: false, location: None, delay_s: (0.0, 0.0), via: Vec::new(), world_space: false, type_scales: [false; 2] };
    p.effect_sounds.insert("fx\\muzzle".to_owned(), Arc::new(vec![part]));
    let mut sounds = crate::sound::game_sound::AnimationSounds::default();
    sounds.effect_cues.push(crate::sound::game_sound::AnimationSoundCue {
        graph: "g".to_owned(),
        animation: 0,
        animation_name: "fire".to_owned(),
        frame: 4,
        sound: "fx\\muzzle".to_owned(),
        marker: None,
        ordinal: 0,
        source: "graph",
        flags: Vec::new(),
        footstep: false,
    });
    p.animation_sounds.insert("g".to_owned(), Arc::new(sounds));
    let mut o = bare_owner(0, [0.0; 3]);
    o.animation_graph = Some("g".to_owned());
    p.owners = vec![o];
    let mut world = SoundWorld::new(world_id(), Arc::new(p));
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    let step = clock.advance_ticks(6);
    let cue_tick = step.from.0 + 3;
    let mut events = StepEvents::default();
    events.push(event(0, cue_tick, StepEventKind::AnimationCue { graph: "g".to_owned(), animation: 0, frame: 4, table: AnimationCueTable::Effect, index: 0, reverse: false }));
    let input = SoundStep { step, listener: ListenerState::default(), listener_teleported: false, listener_cluster: ListenerCluster::default(), owners: &[], removed: &[], events: &events, weather: None, raining: None, underwater: None, skipped: &[] };
    let mut effects = EffectClock::default();
    let batch = world.advance_with(&input, &mut |requests| {
        let mut out = StepEvents::default();
        for r in requests {
            effects.start_effect_in_step(r.owner, r.child, &r.effect, EffectTimes::of_events(&[([0.0, 0.0], [0.5, 0.5])], false), r.at, &step, r.position, r.marker, &mut out);
        }
        out
    });
    let started = start_ops(&batch);
    assert_eq!(started.len(), 1, "{:?}", batch.ops);
    assert_eq!(started[0].2.tick.0, cue_tick, "at the cue's tick, in the cue's step");
    assert!(world.take_device_effects().is_empty(), "the host took the run");
    // The next step does not play it again.
    let mut next = StepEvents::default();
    let step = clock.advance_ticks(6);
    effects.events(&step, &mut next);
    let input = SoundStep { step, listener: ListenerState::default(), listener_teleported: false, listener_cluster: ListenerCluster::default(), owners: &[], removed: &[], events: &next, weather: None, raining: None, underwater: None, skipped: &[] };
    assert!(start_ops(&world.advance(&input)).is_empty());
}

/// wwise.md "Dispatch" 2: a start that fails because its bank is not
/// loaded, without `delay start if sound bank not loaded`, posts its
/// fallback at once (`0x40`), as an unknown event does.
#[test]
fn a_bank_failure_without_the_delay_flag_posts_the_fallback_at_once() {
    use crate::sound::sound_definitions::SoundEvents;
    let mut p = wwise_plan();
    let mut start = SoundDefinition::empty("sound\\ac_in", GameId::Halo4);
    start.events = SoundEvents { event: Some("play_ac".into()), fallback_event: Some("play_ac_fallback".into()), ..SoundEvents::default() };
    p.insert_sound(Arc::new(start));
    p.owners = vec![owner(0, [5.0, 0.0, 0.0])];
    let mut world = SoundWorld::new(world_id(), Arc::new(p));
    let mut clock = WorldClock::new(60.0);
    let first = advance(&mut world, &mut clock, &[], &[]);
    let request = first.ops.iter().find_map(|op| if let SoundOp::PostEvent { request, .. } = op { Some(*request) } else { None }).expect("a post");
    let failed = world.feedback(&[PlaybackFeedback::Ended { request, reason: SilenceReason::BankUnavailable, frame: 0 }]);
    assert_eq!(post_names(&failed), vec!["play_ac_fallback".to_owned()]);
}

/// `halo2_tag_test` `0x450F10`: legacy mode refuses a remastered-only
/// sound, except the one `0x4D1A50` names (globals `custom references[1]`).
#[test]
fn halo2_legacy_mode_plays_only_the_exempt_remastered_only_sound() {
    let run = |exempt: Option<&str>| {
        let game = GameId::Halo2;
        let mut p = (*effect_plan(game, vec![effect_part("fx\\a", 0, 0, "sound\\fx_body", false)], vec![bare_owner(0, [0.0; 3])], Vec::new())).clone();
        let mut body = (*p.sounds["sound\\fx_body"]).clone();
        body.flags.remastered_only = true;
        p.sounds.insert("sound\\fx_body".to_owned(), Arc::new(body));
        p.halo2_legacy_exempt = exempt.map(str::to_owned);
        let mut world = SoundWorld::new(world_id(), Arc::new(p));
        let mut clock = WorldClock::new(30.0);
        advance(&mut world, &mut clock, &[], &[]);
        start_ops(&advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, entered("fx\\a", 0, 0))])).len()
    };
    assert_eq!(run(None), 0);
    assert_eq!(run(Some("sound\\other")), 0);
    assert_eq!(run(Some("Sound\\FX_Body")), 1);
}

/// A Reach plan with one owner of the test loop (an unlimited class).
fn reach_loop_plan() -> Arc<SoundPlan> {
    let game = GameId::HaloReach;
    let mut p = SoundPlan::empty(game);
    p.insert_sound(sound_in(game, "sound\\ac_body", 3, Some(0)));
    p.insert_looping(looping_in(game, "sound\\ac_loop", "sound\\ac_body"));
    p.classes = Arc::new(SoundClasses { game, classes: vec![SoundClass::unlimited(0, "ambient_nature", 1.0, 50.0)], source: String::new(), notes: Vec::new() });
    p.owners = vec![owner(0, [1.0, 0.0, 0.0])];
    Arc::new(p)
}

/// loop-scheduler.md "Reach master tracks, marker windows and empty
/// layers": the counter moves once per sound update (`0x1400D0140`) and a
/// retired marker chunk (`ChunkMarker`, `0x1405B8D40`) stamps the track
/// whose voice played it; the gate (`0x1405B97C0`) passes this update and
/// the next, then closes.
#[test]
fn a_chunk_marker_opens_the_loop_tracks_marker_gate_for_two_updates() {
    let mut world = SoundWorld::new(world_id(), reach_loop_plan());
    let mut clock = WorldClock::new(60.0);
    let batch = advance(&mut world, &mut clock, &[], &[]);
    let (request, _) = starts(&batch)[0];
    let gate = |world: &SoundWorld| world.owners[0].loops[0].as_ref().is_some_and(|l| l.controller.marker_gate_open(0));
    assert!(!gate(&world), "no marker chunk yet");
    let counter = world.marker_counter;
    world.feedback(&[PlaybackFeedback::ChunkMarker { request, generation: QueueGeneration(0), seq: 0, chunk: 0, frame: 10 }]);
    assert!(gate(&world), "stamped at the update count now");
    assert_eq!(world.owners[0].loops[0].as_ref().map(|l| l.controller.marker_counter()), Some(counter));
    advance(&mut world, &mut clock, &[], &[]);
    assert!(gate(&world), "age 1");
    advance(&mut world, &mut clock, &[], &[]);
    assert!(!gate(&world), "age 2 closes it");
}

/// FIXES g0 #4: a failed recording names the roles that used it (the
/// requests that waited on it, and those whose sound holds it), each once.
#[test]
fn a_media_failure_is_recorded_against_the_roles_that_used_it() {
    let mut world = SoundWorld::new(world_id(), plan(vec![owner(0, [5.0, 0.0, 0.0]), owner(1, [-5.0, 0.0, 0.0])]));
    let mut clock = WorldClock::new(60.0);
    let batch = advance(&mut world, &mut clock, &[], &[]);
    let started = starts(&batch);
    assert_eq!(started.len(), 2);
    let media = world.plan.sound("sound\\ac_body").expect("body").media[0].id;
    world.feedback(&[
        PlaybackFeedback::Pending { request: started[0].0, media },
        PlaybackFeedback::MediaFailed { media, reason: SilenceReason::CorruptData, detail: "bad header".to_owned() },
    ]);
    let failures: Vec<Outcome> = world.snapshot().recent.into_iter().filter(|o| o.reason == SilenceReason::CorruptData).collect();
    let mut roles: Vec<RoleId> = failures.iter().filter_map(|o| o.role).collect();
    roles.sort();
    let mut expected: Vec<RoleId> = started.iter().map(|(_, role)| *role).collect();
    expected.sort();
    assert_eq!(roles, expected, "both owners' loops play the failed body: {failures:?}");
    assert!(failures.iter().all(|o| o.detail.contains("bad header") && o.detail.contains("sound\\ac_body")));

    // A recording nobody uses is recorded without a role, as before.
    let unused = MediaId(0xdead_beef);
    world.feedback(&[PlaybackFeedback::MediaFailed { media: unused, reason: SilenceReason::ShortRead, detail: String::new() }]);
    assert!(world.snapshot().recent.iter().any(|o| o.reason == SilenceReason::ShortRead && o.role.is_none()));
}

/// `halo2_tag_test` `0x4537A0`: with the observer's cluster NONE the slot
/// advance `0x430E40` does not run, so Halo 2's reverb slots hold their
/// weight: they neither fade out nor keep rising. Back in a cluster, they
/// move on from where they were. The observer keeps its last cluster while
/// the listener is outside the map (`0x4433E0`), so leaving a cluster alone
/// does not hold them.
#[test]
fn halo2_reverb_slots_hold_while_the_observer_has_no_cluster() {
    use crate::sound::sound_commands::RoomParams;
    use crate::sound::sound_environment_definitions::{EnvironmentEntry, EnvironmentPlan};
    let room = RoomParams {
        environment: "env\\hall".into(),
        room_db: 0.0,
        room_hf_db: 0.0,
        decay_time_s: 1.0,
        decay_hf_ratio: 1.0,
        reflections_db: 0.0,
        reflections_delay_s: 0.0,
        reverb_db: 0.0,
        reverb_delay_s: 0.0,
        diffusion: 1.0,
        density: 1.0,
        hf_reference_hz: 5000.0,
        transition_ms: 1000.0,
    };
    // One second to full weight.
    let entry = EnvironmentEntry { name: "hall".into(), environment: Some("env\\hall".into()), room: Some(room), aux: None, cutoff_distance: 0.0, interpolation_speed: 1.0, ce: None, forced_lowpass: None };
    let mut p = SoundPlan::empty(GameId::Halo2);
    p.environment = Some(Arc::new(EnvironmentPlan { game: Some(GameId::Halo2), environments: vec![entry], clusters: vec![(0, vec![(None, Some(0))])], ..EnvironmentPlan::default() }));
    let mut world = SoundWorld::new(world_id(), Arc::new(p));
    let mut clock = WorldClock::new(60.0);
    let events = StepEvents::default();
    let mut run = |world: &mut SoundWorld, at: ListenerCluster| {
        let input = SoundStep { step: step(&mut clock, 6), listener: ListenerState::default(), listener_teleported: false, listener_cluster: at, owners: &[], removed: &[], events: &events, weather: None, raining: None, underwater: None, skipped: &[] };
        world.advance(&input);
        world.environment.rooms.slots.iter().map(|s| s.gain).fold(0.0_f32, f32::max)
    };
    let inside = ListenerCluster { bsp_cluster: Some((0, 0)), resolved: true };
    let outside = ListenerCluster { bsp_cluster: None, resolved: true };
    let near = |a: f32, b: f32| (a - b).abs() < 1e-4;
    let rising = run(&mut world, inside);
    assert!(near(rising, 0.1), "{rising}");
    let left = run(&mut world, outside);
    assert!(near(left, 0.2), "outside the map: the last cluster's room keeps rising ({left})");
    let left = run(&mut world, ListenerCluster::default());
    assert!(near(left, 0.3), "no lookup: the same ({left})");
    // A new structure BSP starts the observer again.
    world.observer = ListenerCluster::default();
    let held = run(&mut world, outside);
    assert!(near(held, 0.3), "no cluster: held, not fading ({held})");
    let held = run(&mut world, ListenerCluster::default());
    assert!(near(held, 0.3), "no lookup either: held, not rising ({held})");
    let back = run(&mut world, inside);
    assert!(near(back, 0.4), "{back}");
}

/// reach-reverb-device.md #5: Reach publishes its slewed transmission
/// filter pairs on its first update and again only when they move; the
/// other titles never send them.
#[test]
fn reach_publishes_its_transmission_filters_when_they_change() {
    use crate::sound::sound_environment_definitions::{EnvironmentPlan, FilterPairs};
    let filters = |batch: &SoundBatch| batch.ops.iter().filter_map(|op| if let SoundOp::SetTransmissionFilters { filters } = op { Some(*filters) } else { None }).collect::<Vec<_>>();
    let mut p = (*reach_loop_plan()).clone();
    p.environment = Some(Arc::new(EnvironmentPlan { game: Some(GameId::HaloReach), ..EnvironmentPlan::default() }));
    let mut world = SoundWorld::new(world_id(), Arc::new(p));
    let mut clock = WorldClock::new(60.0);
    let first = advance(&mut world, &mut clock, &[], &[]);
    assert_eq!(filters(&first), vec![FilterPairs::FALLBACK]);
    assert_eq!(world.transmission_filters(), Some(FilterPairs::FALLBACK));
    let second = advance(&mut world, &mut clock, &[], &[]);
    assert!(filters(&second).is_empty(), "unchanged: not resent");

    let mut h3 = (*plan(vec![owner(0, [5.0, 0.0, 0.0])])).clone();
    h3.environment = Some(Arc::new(EnvironmentPlan { game: Some(GAME), ..EnvironmentPlan::default() }));
    let mut world = SoundWorld::new(world_id(), Arc::new(h3));
    let batch = advance(&mut world, &mut clock, &[], &[]);
    assert!(filters(&batch).is_empty());
}

/// family-lifetimes.md: Halo 2, Halo 3 and ODST place a named marker that
/// misses at node zero (not assumed to be the object's point); Reach on
/// keep the object's point; with no node zero posted the object's point
/// stands in.
#[test]
fn a_missed_marker_falls_back_to_node_zero_where_the_title_does() {
    let at = |x: f32| [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, x, 0.0, 0.0];
    let pose = |node_zero: Option<[f32; 12]>| OwnerPose { owner: OwnerRef::LevelObject(0), transform: at(10.0), markers: Vec::new(), functions: Vec::new(), node_zero, teleported: false, speed: None };
    let mut world = SoundWorld::new(world_id(), plan(vec![owner(0, [5.0, 0.0, 0.0])]));
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[pose(Some(at(12.0)))], &[]);
    let id = world.owners[0].id;
    assert_eq!(world.owner_marker_point(id, Some("missing")), Some([12.0, 0.0, 0.0]), "Halo 3: node zero");
    assert_eq!(world.owner_marker_point(id, None), Some([10.0, 0.0, 0.0]), "no marker: the object's point");
    advance(&mut world, &mut clock, &[pose(None)], &[]);
    assert_eq!(world.owner_marker_point(id, Some("missing")), Some([10.0, 0.0, 0.0]), "no node zero posted");

    let mut world = SoundWorld::new(world_id(), reach_loop_plan());
    advance(&mut world, &mut clock, &[pose(Some(at(12.0)))], &[]);
    let id = world.owners[0].id;
    assert_eq!(world.owner_marker_point(id, Some("missing")), Some([10.0, 0.0, 0.0]), "Reach: the object point");
}

/// Audit g0 bank replacement #7 (classic-language.md; spec §3.3): a
/// language change reprepares the plan; a loop whose recordings changed
/// language is replaced and rebinds to the new recordings, while a loop
/// whose recordings did not change keeps its request and phase.
#[test]
fn a_language_change_rebinds_affected_loops_and_keeps_the_rest() {
    // `sound(...)` stamps its media by label; a language is a new stamp,
    // so new ids, as `MediaRef::id_of` makes them.
    let localized = |language: &str| {
        let mut def = (*sound("sound\\ac_body", 3)).clone();
        def.media.clear();
        for (i, permutation) in def.pitch_ranges[0].permutations.iter_mut().enumerate() {
            let media = Arc::new(MediaRef::synthetic(&format!("sound\\ac_body#{i}@{language}"), 4800, 1, 48_000, 440.0));
            permutation.media = Some(media.id);
            def.media.push(media);
        }
        Arc::new(def)
    };
    let sfx_owner = PlannedOwner {
        attachments: vec![PlannedAttachment { ordinal: 0, looping: "sound\\sfx_loop".to_owned(), marker: None, primary_scale: None, alternate_function: None, primary_rest: None, alternate_rest: None, turn_off_with: None }],
        ..owner(1, [-5.0, 0.0, 0.0])
    };
    let build = |language: &str, sfx: &Arc<SoundDefinition>| {
        let mut p = SoundPlan::empty(GAME);
        p.insert_sound(localized(language));
        p.insert_sound(Arc::clone(sfx));
        p.insert_looping(looping("sound\\ac_loop", "sound\\ac_body"));
        p.insert_looping(looping("sound\\sfx_loop", "sound\\sfx_body"));
        p.owners = vec![owner(0, [5.0, 0.0, 0.0]), sfx_owner.clone()];
        Arc::new(p)
    };
    let sfx = sound("sound\\sfx_body", 2);
    let english = build("english", &sfx);
    let mut world = SoundWorld::new(world_id(), Arc::clone(&english));
    let mut clock = WorldClock::new(60.0);
    let first = advance(&mut world, &mut clock, &[], &[]);
    let started = starts(&first);
    assert_eq!(started.len(), 2);
    let request_of = |owner: usize, started: &[(RequestId, RoleId)], world: &SoundWorld| started.iter().find(|(_, role)| role.owner == world.owners[owner].id).map(|(r, _)| *r);
    let localized_request = request_of(0, &started, &world).expect("localized loop");
    let sfx_request = request_of(1, &started, &world).expect("sfx loop");

    let french = build("french", &sfx);
    let batch = world.reconcile(french.clone());
    // The localized loop is replaced; its new start plays French media.
    assert!(batch.ops.iter().any(|op| stops(op, localized_request)), "{:?}", batch.ops);
    let french_ids: Vec<MediaId> = french.sound("sound\\ac_body").expect("body").media.iter().map(|m| m.id).collect();
    let restarted: Vec<Vec<MediaId>> = batch.ops.iter().filter_map(|op| if let SoundOp::Start { pieces, .. } = op { Some(pieces.iter().map(|p| p.media).collect()) } else { None }).collect();
    assert_eq!(restarted.len(), 1, "one new start: {restarted:?}");
    assert!(restarted[0].iter().all(|m| french_ids.contains(m)), "rebound to the French recordings");
    assert!(batch.ops.iter().any(|op| matches!(op, SoundOp::RegisterMedia(m) if french_ids.contains(&m.id))));
    // The unaffected loop keeps playing: no stop, still live.
    assert!(!batch.ops.iter().any(|op| stops(op, sfx_request)));
    assert!(world.live.contains_key(&sfx_request));
}

/// Ares `sound_manager.cpp:3246`: the listener is underwater inside a water
/// volume, unless the host says otherwise; titles without a listener
/// medium are always dry.
#[test]
fn the_listener_is_underwater_in_a_water_volume_or_when_told() {
    use crate::physics::water_physics::{WaterVolume, WaterVolumes};
    // A unit box of water around the origin: the top's normal points up.
    let planes = vec![[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, -1.0, 1.0], [1.0, 0.0, 0.0, 1.0], [-1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0], [0.0, -1.0, 0.0, 1.0]];
    let water = WaterVolumes { instances: vec![WaterVolume { planes, ..WaterVolume::default() }], ..WaterVolumes::default() };
    assert!(listener_underwater(GameId::Halo3, None, Some(&water), [0.0, 0.0, 0.0]));
    assert!(!listener_underwater(GameId::Halo3, None, Some(&water), [0.0, 0.0, 5.0]), "above the surface");
    assert!(!listener_underwater(GameId::Halo3, None, None, [0.0; 3]), "no water: dry");
    assert!(listener_underwater(GameId::HaloReach, Some(true), None, [0.0; 3]), "the host's override");
    assert!(!listener_underwater(GameId::Halo3Odst, Some(false), Some(&water), [0.0; 3]), "an override wins over the water");
    assert!(!listener_underwater(GameId::HaloCe, Some(true), Some(&water), [0.0; 3]), "Halo CE's water is its fog's");
    assert!(!listener_underwater(GameId::Halo3, None, Some(&water), [f32::NAN; 3]));
}

/// Ares `game_sound.cpp:4667-4686`: entering water plays the propagation's
/// entry one-shot once, leaving it the exit one-shot once; staying put
/// plays nothing.
#[test]
fn an_underwater_listener_hears_the_propagation_entry_and_exit_once() {
    let mut plan = SoundPlan::empty(GAME);
    plan.insert_sound(sound("sound\\enterwater", 1));
    plan.insert_sound(sound("sound\\exitwater", 1));
    let underwater = Some(crate::sound::sound_classes::UnderwaterPropagation { entry_sound: Some("sound\\enterwater".into()), exit_sound: Some("sound\\exitwater".into()), ..Default::default() });
    plan.sound_globals = Arc::new(crate::sound::sound_classes::SoundGlobals { underwater, ..Default::default() });
    let mut world = SoundWorld::new(world_id(), Arc::new(plan));
    let mut clock = WorldClock::new(60.0);
    fn run(world: &mut SoundWorld, clock: &mut WorldClock, underwater: Option<bool>) -> usize {
        let events = StepEvents::default();
        let input = SoundStep { step: step(clock, 6), listener: ListenerState::default(), listener_teleported: false, listener_cluster: ListenerCluster::default(), owners: &[], removed: &[], events: &events, weather: None, raining: None, underwater, skipped: &[] };
        let batch = world.advance(&input);
        batch.ops.iter().filter(|op| matches!(op, SoundOp::Start { .. })).count()
    }
    assert_eq!(run(&mut world, &mut clock, None), 0, "dry from the start: nothing");
    assert_eq!(run(&mut world, &mut clock, Some(true)), 1, "entering: the entry sound");
    assert!(world.listener_is_underwater());
    assert_eq!(run(&mut world, &mut clock, Some(true)), 0, "staying: nothing");
    assert_eq!(run(&mut world, &mut clock, Some(false)), 1, "leaving: the exit sound");
    assert_eq!(run(&mut world, &mut clock, Some(false)), 0);
}

// ---- Re-check fixes (2026-12-16) ----

fn posted(batch: &SoundBatch, name: &str) -> Vec<RequestId> {
    batch.ops.iter().filter_map(|op| if let SoundOp::PostEvent { request, event_name, .. } = op { (event_name == name).then_some(*request) } else { None }).collect()
}

/// A Halo 4 attachment loop flagged `combine all 3d playback` plays on its
/// owner's game object (record flag `0x2000`); deleting the owner deletes
/// the record, whose stop is `StopPlayingID` on the start's playing id
/// (H4 `0x140206400` → `0x14034C380`: `StopPlayingID(id, 600 / interval,
/// 4)`, the interval 1), not `StopAll`.
#[test]
fn a_removed_wwise_owners_shared_loop_stops_its_playing_id_over_600_ms() {
    let mut p = wwise_plan();
    let mut l = (*p.looping("sound\\ac_loop").expect("loop")).clone();
    l.flags.combine_all_3d_playback = true;
    p.insert_looping(Arc::new(l));
    p.owners = vec![owner(0, [5.0, 0.0, 0.0])];
    let mut world = SoundWorld::new(world_id(), Arc::new(p));
    let mut clock = WorldClock::new(60.0);
    let first = advance(&mut world, &mut clock, &[], &[]);
    let looped = posted(&first, "play_ac");
    assert_eq!(looped.len(), 1, "{:?}", first.ops);
    world.feedback(&[PlaybackFeedback::PieceStarted { request: looped[0], generation: QueueGeneration(0), seq: 0, frame: 0 }]);
    assert!(world.wwise_emitters.posted_on(looped[0]).is_none(), "on its owner's game object");
    let removed = advance(&mut world, &mut clock, &[], &[OwnerRef::LevelObject(0)]);
    assert!(removed.ops.iter().any(|op| matches!(op, SoundOp::Cancel { request, fade_ms } if *request == looped[0] && *fade_ms == WWISE_STOP_PLAYING_ID_MS)), "StopPlayingID over 600 ms: {:?}", removed.ops);
    assert_eq!(WWISE_STOP_PLAYING_ID_MS, 600.0);
}

/// h2amp-completion.md, h2amp-passenger-release.md (owner's decision
/// 2026-12-16: follow the game): removing a Halo 4 / H2AMP owner stops its
/// loop's start post, lets its one-shot post finish where the owner was,
/// and unregisters the emitter (`StopOwner`, no fade) only on the seventh
/// idle pass after its last post ended.
#[test]
fn a_removed_wwise_owner_drains_its_one_shots_before_unregistering() {
    use crate::sound::sound_definitions::SoundEvents;
    let mut p = wwise_plan();
    p.insert_sound(wwise_sound("sound\\fx_body", SoundEvents { event: Some("play_hit".into()), ..SoundEvents::default() }));
    p.effect_sounds.insert("fx\\a".to_owned(), Arc::new(vec![effect_part("fx\\a", 0, 0, "sound\\fx_body", false)]));
    p.owners = vec![owner(0, [5.0, 0.0, 0.0])];
    let mut world = SoundWorld::new(world_id(), Arc::new(p));
    let mut clock = WorldClock::new(60.0);
    let first = advance(&mut world, &mut clock, &[], &[]);
    let looped = posted(&first, "play_ac");
    assert_eq!(looped.len(), 1, "{:?}", first.ops);
    let fired = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, entered("fx\\a", 0, 0))]);
    let shot = posted(&fired, "play_hit");
    assert_eq!(shot.len(), 1, "{:?}", fired.ops);
    let id = world.owners[0].id;
    // Both posts are playing (the session reports a Wwise voice's first
    // render as `PieceStarted`); one not yet started would be cancelled.
    world.feedback(&[
        PlaybackFeedback::PieceStarted { request: looped[0], generation: QueueGeneration(0), seq: 0, frame: 0 },
        PlaybackFeedback::PieceStarted { request: shot[0], generation: QueueGeneration(0), seq: 0, frame: 0 },
    ]);

    // The attachment loop holds its own game object (not `combine all 3d
    // playback`): its record's deletion is `StopAll`, no transition (H4
    // `0x140206400` → `0x14034C1F0`).
    assert!(world.wwise_emitters.posted_on(looped[0]).is_some(), "the loop is on its own game object");
    let removed = advance(&mut world, &mut clock, &[], &[OwnerRef::LevelObject(0)]);
    assert!(removed.ops.iter().any(|op| matches!(op, SoundOp::Cancel { request, fade_ms } if *request == looped[0] && *fade_ms == 0.0)), "the loop is cut: {:?}", removed.ops);
    assert!(!removed.ops.iter().any(|op| stops(op, shot[0])), "the one-shot drains: {:?} shot {:?}", removed.ops, shot);
    assert!(!removed.ops.iter().any(|op| matches!(op, SoundOp::StopOwner { .. })), "no unregister while posts live");
    assert!(posted(&removed, "stop_ac").is_empty(), "no `out` event for a removed owner");
    assert!(matches!(world.live[&shot[0]].kind, RequestKind::Impulse { owner: None, .. }), "detached where the owner was");

    // Still playing: the active passes keep the emitter.
    let playing = advance_events(&mut world, &mut clock, 60, &[], &[], Vec::new());
    assert!(!playing.ops.iter().any(|op| matches!(op, SoundOp::StopOwner { .. })));
    world.feedback(&[PlaybackFeedback::Ended { request: looped[0], reason: SilenceReason::Cancelled, frame: 0 }, ended(shot[0])]);
    // Count zero: six idle passes keep it, the seventh unregisters it.
    for pass in 1..=6 {
        let idle = advance_events(&mut world, &mut clock, 1, &[], &[], Vec::new());
        assert!(!idle.ops.iter().any(|op| matches!(op, SoundOp::StopOwner { .. })), "idle pass {pass}");
    }
    let seventh = advance_events(&mut world, &mut clock, 1, &[], &[], Vec::new());
    // The owner's emitter, and the attachment loop's own game object (an
    // attachment loop not `combine all 3d playback` gets one, H4
    // `0x140212350`, `sound_wwise_emitters::has_own_emitter`), released with
    // the deleted record and drained by the same rule.
    let unregisters: Vec<(OwnerId, f32)> = seventh.ops.iter().filter_map(|op| if let SoundOp::StopOwner { owner, fade_ms } = op { Some((*owner, *fade_ms)) } else { None }).collect();
    assert_eq!(unregisters.len(), 2, "{:?}", seventh.ops);
    assert_eq!(unregisters.iter().filter(|(owner, fade)| *owner == id && *fade == 0.0).count(), 1, "{unregisters:?}");
    assert_eq!(unregisters.iter().filter(|(owner, fade)| *owner != id && *fade == 0.0).count(), 1, "the loop's own emitter: {unregisters:?}");
    let later = advance_events(&mut world, &mut clock, 6, &[], &[], Vec::new());
    assert!(!later.ops.iter().any(|op| matches!(op, SoundOp::StopOwner { .. })), "once");
}

/// h2amp-passenger-release.md: an emitter with no playing record is
/// reclaimed on its first idle pass.
#[test]
fn a_removed_wwise_owner_with_nothing_playing_unregisters_on_the_first_idle_pass() {
    let mut p = wwise_plan();
    p.owners = vec![bare_owner(0, [5.0, 0.0, 0.0])];
    let mut world = SoundWorld::new(world_id(), Arc::new(p));
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    let id = world.owners[0].id;
    let removed = advance_events(&mut world, &mut clock, 1, &[], &[OwnerRef::LevelObject(0)], Vec::new());
    assert!(removed.ops.iter().any(|op| matches!(op, SoundOp::StopOwner { owner, fade_ms } if *owner == id && *fade_ms == 0.0)), "{:?}", removed.ops);
}

/// Updates (one per step) until a Wwise loop posts `event` again, its
/// request; an ended one-shot (`play_hit`) is never posted again meanwhile.
fn updates_until_reposted(world: &mut SoundWorld, clock: &mut WorldClock, event: &str) -> (u32, RequestId) {
    for update in 1..=400 {
        let batch = advance_events(world, clock, 1, &[], &[], Vec::new());
        assert!(posted(&batch, "play_hit").is_empty(), "the one-shot is not replayed (valhalla-package.md #3)");
        match posted(&batch, event).as_slice() {
            [] => {}
            [again] => return (update, *again),
            more => panic!("one repost at a time: {more:?}"),
        }
    }
    panic!("`{event}` was never posted again");
}

/// H4 360 `update_potentially_audible_looping_sound` `0x82F88998` (H4
/// `0x140212350`, H2AMP `0x14020E020`): a Wwise loop whose start post failed
/// posts it again on its own, with no host change, `2 + n³` updates later
/// (`n` its failures before this one: state 6, the game object deleted,
/// the wait, then a new post); one that posted and later went inactive
/// while wanted posts again three updates on (state 4 → 5 → 2), its
/// failures back at zero. An ended one-shot is never replayed
/// (valhalla-package.md #3).
#[test]
fn a_wwise_loop_retries_a_failed_start_after_its_backoff() {
    use crate::sound::sound_definitions::SoundEvents;
    let mut p = wwise_plan();
    p.insert_sound(wwise_sound("sound\\fx_body", SoundEvents { event: Some("play_hit".into()), ..SoundEvents::default() }));
    p.effect_sounds.insert("fx\\a".to_owned(), Arc::new(vec![effect_part("fx\\a", 0, 0, "sound\\fx_body", false)]));
    p.owners = vec![owner(0, [5.0, 0.0, 0.0])];
    let mut world = SoundWorld::new(world_id(), Arc::new(p));
    let mut clock = WorldClock::new(60.0);
    let first = advance(&mut world, &mut clock, &[], &[]);
    let looped = posted(&first, "play_ac");
    assert_eq!(looped.len(), 1);
    let fired = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, entered("fx\\a", 0, 0))]);
    let shot = posted(&fired, "play_hit");
    assert_eq!(shot.len(), 1);
    let unavailable = |request: RequestId| PlaybackFeedback::Ended { request, reason: SilenceReason::BankUnavailable, frame: 0 };
    world.feedback(&[unavailable(looped[0]), unavailable(shot[0])]);
    // Failures 0, 1, 2, 3 before it: waits 0, 1, 8, 27.
    let mut request = looped[0];
    for expected in [2, 3, 10, 29] {
        let (after, again) = updates_until_reposted(&mut world, &mut clock, "play_ac");
        assert_eq!(after, expected, "the retry's update");
        assert_ne!(again, request, "a new post from the start");
        world.feedback(&[unavailable(again)]);
        request = again;
    }
    let (after, again) = updates_until_reposted(&mut world, &mut clock, "play_ac");
    assert_eq!(after, 66, "failure 4: a wait of 64");
    assert_eq!(world.owners[0].wwise_loops.iter().flatten().next().map(|l| l.failures), Some(5));
    // It posts and plays, then ends on its own while still wanted.
    world.feedback(&[PlaybackFeedback::PieceStarted { request: again, generation: QueueGeneration(0), seq: 0, frame: 0 }, ended(again)]);
    let (after, again) = updates_until_reposted(&mut world, &mut clock, "play_ac");
    assert_eq!(after, 3, "inactive, state 5, state 2, then the post");
    // Its failures start again from zero.
    world.feedback(&[unavailable(again)]);
    assert_eq!(updates_until_reposted(&mut world, &mut clock, "play_ac").0, 2);
}

/// `don't delay retries!` (looping sound flag `0x800`): the record's wait
/// is not counted down (H4 360 `0x82F88998`, H4 `0x140212350`, H2AMP
/// `0x14020E020`), so every failed start posts again two updates on.
#[test]
fn a_wwise_loop_that_does_not_delay_retries_posts_again_two_updates_on() {
    let mut p = wwise_plan();
    let mut l = (*p.looping("sound\\ac_loop").expect("the loop")).clone();
    l.flags.dont_delay_retries = true;
    p.insert_looping(Arc::new(l));
    p.owners = vec![owner(0, [5.0, 0.0, 0.0])];
    let mut world = SoundWorld::new(world_id(), Arc::new(p));
    let mut clock = WorldClock::new(60.0);
    let first = advance(&mut world, &mut clock, &[], &[]);
    let mut request = posted(&first, "play_ac")[0];
    for failure in 0..6 {
        world.feedback(&[PlaybackFeedback::Ended { request, reason: SilenceReason::UnknownEvent, frame: 0 }]);
        let (after, again) = updates_until_reposted(&mut world, &mut clock, "play_ac");
        assert_eq!(after, 2, "failure {failure}");
        request = again;
    }
}

/// The record's wait after a failed start is `n³` in its signed 16-bit
/// words, at most 300 (H4 360 `0x82F88998`, H4 `0x1402127CC`, H2AMP
/// `0x14020E49C`): it wraps, and a negative wait is no wait.
#[test]
fn the_loop_retry_wait_is_the_cube_of_the_failures_in_sixteen_bits() {
    let waits: Vec<i16> = (0..8).map(loop_retry_wait).collect();
    assert_eq!(waits, vec![0, 1, 8, 27, 64, 125, 216, 300]);
    assert_eq!(loop_retry_wait(31), 300);
    assert_eq!(loop_retry_wait(32), i16::MIN, "32³ wraps negative");
    assert_eq!(loop_retry_wait(41), 300, "41³ wraps positive again (3385)");
}

/// voice-onset.md "Exhaustion differs": with every mono channel taken, an
/// ODST one-shot is held eligible and starts when a channel frees; Halo 3
/// stops it (not played).
#[test]
fn odst_holds_a_one_shot_that_found_no_channel() {
    for game in [GameId::Halo3Odst, GameId::Halo3] {
        let owners: Vec<PlannedOwner> = (0..39).map(|i| bare_owner(i, [0.5 * i as f32, 0.0, 0.0])).collect();
        let classes = vec![SoundClass::unlimited(0, "fx", 1.0, 50.0)];
        let plan = effect_plan(game, vec![effect_part("fx\\a", 0, 0, "sound\\fx_body", false)], owners, classes);
        let mut world = SoundWorld::new(world_id(), plan);
        let mut clock = WorldClock::new(60.0);
        advance(&mut world, &mut clock, &[], &[]);
        let fired = advance_events(&mut world, &mut clock, 6, &[], &[], (0..39).map(|i| (i, entered("fx\\a", 0, 0))).collect());
        let started = start_ops(&fired);
        assert_eq!(started.len(), 38, "{game:?}: 38 mono channels");
        let waiting = world.held.iter().filter(|h| h.channel_wait).count();
        assert_eq!(waiting, if game == GameId::Halo3Odst { 1 } else { 0 }, "{game:?}");
        world.feedback(&[ended(started[0].0)]);
        let next = advance_events(&mut world, &mut clock, 1, &[], &[], Vec::new());
        assert_eq!(start_ops(&next).len(), usize::from(game == GameId::Halo3Odst), "{game:?}: {:?}", next.ops);
    }
}

/// ODST keeps a one-shot that found no channel on its logical channel with
/// no time bound (`atlas_tag_test` `0x1403341F0` returns false without a
/// stop; `0x140334E70` times only a permutation that is not ready): one
/// that has waited far past the 250 ms discard window still starts when a
/// channel frees, at that moment rather than at its original time.
#[test]
fn odst_channel_waits_outlast_the_discard_window() {
    let owners: Vec<PlannedOwner> = (0..39).map(|i| bare_owner(i, [0.5 * i as f32, 0.0, 0.0])).collect();
    let classes = vec![SoundClass::unlimited(0, "fx", 1.0, 50.0)];
    let plan = effect_plan(GameId::Halo3Odst, vec![effect_part("fx\\a", 0, 0, "sound\\fx_body", false)], owners, classes);
    let mut world = SoundWorld::new(world_id(), plan);
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    let fired = advance_events(&mut world, &mut clock, 6, &[], &[], (0..39).map(|i| (i, entered("fx\\a", 0, 0))).collect());
    let started = start_ops(&fired);
    assert_eq!(started.len(), 38, "38 mono channels");
    // 60 updates of 100 ms: six seconds with every channel still taken.
    for _ in 0..60 {
        let b = advance_events(&mut world, &mut clock, 6, &[], &[], Vec::new());
        assert!(start_ops(&b).is_empty(), "{:?}", b.ops);
    }
    assert_eq!(world.held.iter().filter(|h| h.channel_wait).count(), 1, "still waiting for a channel");
    world.feedback(&[ended(started[0].0)]);
    let next = advance_events(&mut world, &mut clock, 1, &[], &[], Vec::new());
    let late = start_ops(&next);
    assert_eq!(late.len(), 1, "{:?}", next.ops);
    assert!(late[0].2.as_ticks() >= next.from.0 as f64, "it starts now, not at its original time: {:?}", late[0].2);
}

/// Halo 3 / ODST: the first-person view's own loop has an unspatialized
/// source (Ares `game_sound.cpp:3154`, `update_spatialization_if_first_
/// person`), which `source_audible_internal` admits when the silence
/// distance is at most `k_valid_real_epsilon` (`sound_manager.cpp:1559`;
/// ODST `0x14033D300`: `a2 > 0.001` refuses): 0.0005 plays, 0.5 does not.
#[test]
fn a_first_person_loop_is_heard_up_to_the_valid_real_epsilon() {
    for game in [GameId::Halo3, GameId::Halo3Odst] {
        for (silence, plays) in [(0.0005, true), (0.5, false)] {
            let mut p = SoundPlan::empty(game);
            let mut body = (*sound_in(game, "sound\\ac_body", 3, None)).clone();
            body.playback.envelope.dont_play = silence;
            p.insert_sound(Arc::new(body));
            p.insert_looping(looping_in(game, "sound\\ac_loop", "sound\\ac_body"));
            let mut root = owner(0, [5.0, 0.0, 0.0]);
            root.locator = OwnerLocator::Standalone { path: "objects\\root\\root".to_owned() };
            root.level_object = None;
            p.owners = vec![root];
            let mut world = SoundWorld::new(world_id(), Arc::new(p));
            with_first_person(&mut world, true);
            let mut clock = WorldClock::new(60.0);
            let started = (0..3).map(|_| starts(&advance(&mut world, &mut clock, &[], &[])).len()).sum::<usize>();
            assert_eq!(started > 0, plays, "{game:?}: silence distance {silence}");
        }
    }
}

/// A sound reachable at 1,000 world units, for the travel tests.
fn far_sound(game: GameId, path: &str) -> Arc<SoundDefinition> {
    let mut def = (*sound_in(game, path, 1, None)).clone();
    def.playback.maximum_distance = Some(1000.0);
    Arc::new(def)
}

/// The delay of the first detail start in `batch`, ticks after the
/// batch's first tick.
fn detail_delay(batch: &SoundBatch) -> Option<f64> {
    start_ops(batch).into_iter().find(|(_, role, _, _)| role.part & 0x2_0000 != 0).map(|(_, _, at, _)| at.as_ticks() - batch.from.0 as f64)
}

/// Audit group 0 classic #25: a detail of an object's loop travels to the
/// listener like any impulse (Ares `detail_sound_build_impulse_definition`
/// leaves `_sound_impulse_valid_ignore_speed_of_sound_bit` clear on the
/// absolute path; Reach `0x14026F6A0` mask `47`; Halo 2 `0x4F1440`; CE
/// `0x881F60`), unless its sound propagates instantly.
#[test]
fn an_object_loops_detail_travels_to_the_listener() {
    use crate::sound::looping_sound_definitions::LoopDetail;
    for game in [GameId::HaloCe, GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach] {
        let delay = |instant: bool| {
            let mut l = (*looping_in(game, "sound\\ac_loop", "sound\\ac_body")).clone();
            l.details = vec![LoopDetail { name: "d".into(), sound: Some("sound\\det".into()), period_bounds: (0.05, 0.05), ..LoopDetail::default() }];
            let mut det = (*far_sound(game, "sound\\det")).clone();
            det.flags.instant_propagation = instant;
            let mut p = SoundPlan::empty(game);
            p.insert_sound(far_sound(game, "sound\\ac_body"));
            p.insert_sound(Arc::new(det));
            p.insert_looping(Arc::new(l));
            p.owners = vec![owner(0, [200.0, 0.0, 0.0])];
            let mut world = SoundWorld::new(world_id(), Arc::new(p));
            let mut clock = WorldClock::new(60.0);
            (0..20).find_map(|_| detail_delay(&advance(&mut world, &mut clock, &[], &[]))).unwrap_or_else(|| panic!("{game:?}: no detail started"))
        };
        // The detail is at its loop's point (a zero distance bound):
        // trunc(200 · 8.96470642) = 1,792 ms, past every title's gate, on
        // top of the detail's own time (the same draws either way).
        let travel = delay(false) - delay(true);
        assert!((travel - 1792.0 / 1000.0 * 60.0).abs() < 0.01, "{game:?}: {travel}");
    }
}

/// Audit group 0 classic #25: a listener-relative loop's detail (the
/// background bed's) is flagged to ignore the speed of sound in Halo 3,
/// ODST and Reach (Ares `looping_sound_manager.cpp:2267`; Reach mask
/// `0x402F`), and travels its offset's distance in Halo 2 and Halo CE.
#[test]
fn a_background_detail_ignores_travel_where_the_title_flags_it() {
    use crate::sound::looping_sound_manager::LoopEmit;
    use crate::sound::sound_commands::{Piece, PieceChoice, PieceKind};
    for (game, delayed) in [(GameId::HaloCe, true), (GameId::Halo2, true), (GameId::Halo3, false), (GameId::Halo3Odst, false), (GameId::HaloReach, false)] {
        let det = far_sound(game, "sound\\det");
        let mut p = SoundPlan::empty(game);
        p.insert_sound(Arc::clone(&det));
        let mut world = SoundWorld::new(world_id(), Arc::new(p));
        let mut clock = WorldClock::new(60.0);
        let first = advance(&mut world, &mut clock, &[], &[]);
        let request = world.requests.allocate();
        let at = TickTime::at(first.from);
        let piece = Piece { seq: 0, media: det.media[0].id, kind: PieceKind::Detail, gain_db: 0.0, pitch_cents: 0.0, fade_in_ms: 0.0, overlap_ms: 0.0, start_frame: 0, choice: PieceChoice::default() };
        let emit = LoopEmit::Start { request, part: LoopPart::Detail(0), sound: det, at, generation: QueueGeneration::default(), pieces: vec![piece], persistent: false, offset: Some([0.0, 0.0, 200.0]), gain_db: 0.0, promotion_rule: -1 };
        let mut batch = SoundBatch::default();
        let env = world.environment_owner;
        world.apply_emit(emit, RequestKind::Background, env, ProducerKind::Background, 0, None, &mut batch);
        let (_, _, started, _) = start_ops(&batch).into_iter().next().unwrap_or_else(|| panic!("{game:?}: {:?}", batch.ops));
        let delay = started.as_ticks() - at.as_ticks();
        let expected = if delayed { 1792.0 / 1000.0 * 60.0 } else { 0.0 };
        assert!((delay - expected).abs() < 0.01, "{game:?}: {delay}");
    }
}

#[test]
fn detail_travel_is_ignored_only_for_listener_relative_loops_of_the_flagging_titles() {
    use crate::sound::game_sound_spatialization::detail_ignores_travel;
    for game in [GameId::HaloCe, GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach] {
        assert!(!detail_ignores_travel(game, false), "{game:?}: an absolute loop's detail travels");
    }
    assert!(!detail_ignores_travel(GameId::HaloCe, true));
    assert!(!detail_ignores_travel(GameId::Halo2, true));
    assert!(detail_ignores_travel(GameId::Halo3, true));
    assert!(detail_ignores_travel(GameId::Halo3Odst, true));
    assert!(detail_ignores_travel(GameId::HaloReach, true));
}

/// One step with the listener at `at`.
fn advance_listener_at(world: &mut SoundWorld, clock: &mut WorldClock, ticks: u64, at: [f32; 3]) -> SoundBatch {
    let step = clock.advance_ticks(ticks);
    let events = StepEvents::default();
    let listener = ListenerState { position: at, ..ListenerState::default() };
    let input = SoundStep { step, listener, listener_teleported: false, listener_cluster: ListenerCluster::default(), owners: &[], removed: &[], events: &events, weather: None, raining: None, underwater: None, skipped: &[] };
    world.advance(&input)
}

/// A world of one owner at `x` whose loop's body reaches 20 world units.
fn ranged_world(game: GameId, x: f32, fake_spatialization: bool) -> SoundWorld {
    let mut body = (*sound_in(game, "sound\\ac_body", 3, None)).clone();
    body.playback.maximum_distance = Some(20.0);
    let mut l = (*looping_in(game, "sound\\ac_loop", "sound\\ac_body")).clone();
    l.flags.fake_spatialization_with_distance = fake_spatialization;
    let mut p = SoundPlan::empty(game);
    p.insert_sound(Arc::new(body));
    p.insert_looping(Arc::new(l));
    p.owners = vec![owner(0, [x, 0.0, 0.0])];
    SoundWorld::new(world_id(), Arc::new(p))
}

fn first_fade_in(batch: &SoundBatch) -> Option<f32> {
    batch.ops.iter().find_map(|op| if let SoundOp::Start { pieces, .. } = op { pieces.first().map(|p| p.fade_in_ms) } else { None })
}

/// reach-expiry #1: Reach's emitter walk skips the refresh of an
/// attachment no listener is within the maximum distance of
/// (`reach_tag_test` `0x1401fb550`), so the loop expires on that game
/// update; back in range it re-enters as a new loop over the 500 ms
/// re-entry fade.
#[test]
fn a_reach_loop_out_of_the_listeners_range_expires_and_reenters() {
    let mut world = ranged_world(GameId::HaloReach, 5.0, false);
    let mut clock = WorldClock::new(60.0);
    let first = advance_listener_at(&mut world, &mut clock, 6, [0.0; 3]);
    let request = starts(&first)[0].0;
    // At 15 units it is still within 20.
    let near = advance_listener_at(&mut world, &mut clock, 6, [-10.0, 0.0, 0.0]);
    assert!(!near.ops.iter().any(|op| stops(op, request)), "{:?}", near.ops);
    // At 25 units it is out of range: no refresh, so it expires.
    let far = advance_listener_at(&mut world, &mut clock, 1, [-20.0, 0.0, 0.0]);
    assert!(far.ops.iter().any(|op| stops(op, request)), "{:?}", far.ops);
    assert!(world.recent.iter().any(|o| o.reason == SilenceReason::Retired && o.detail.contains("no listener within its maximum distance")));
    let still = advance_listener_at(&mut world, &mut clock, 6, [-20.0, 0.0, 0.0]);
    assert!(starts(&still).is_empty(), "no new loop while out of range");
    // Back within range: a new loop with the re-entry fade.
    let back = advance_listener_at(&mut world, &mut clock, 1, [0.0; 3]);
    assert_eq!(starts(&back).len(), 1, "{:?}", back.ops);
    assert_ne!(starts(&back)[0].0, request, "a new incarnation");
    assert_eq!(first_fade_in(&back), Some(crate::sound::looping_sound_manager::REACH_REENTRY_FADE_MS));
}

/// An attachment out of range from the start is never refreshed, so it
/// does not start until the listener reaches it; then it starts as a
/// first start (no re-entry fade).
#[test]
fn a_reach_loop_out_of_range_from_the_start_waits_for_the_listener() {
    let mut world = ranged_world(GameId::HaloReach, 100.0, false);
    let mut clock = WorldClock::new(60.0);
    let first = advance_listener_at(&mut world, &mut clock, 6, [0.0; 3]);
    assert!(starts(&first).is_empty(), "{:?}", first.ops);
    let near = advance_listener_at(&mut world, &mut clock, 1, [90.0, 0.0, 0.0]);
    assert_eq!(starts(&near).len(), 1, "{:?}", near.ops);
    assert_ne!(first_fade_in(&near), Some(crate::sound::looping_sound_manager::REACH_REENTRY_FADE_MS));
}

/// The range gate skips loops flagged `fake spatialization with distance`
/// (`0x1401fb550` tests loop flag `0x40`): a Reach loop so flagged is not
/// stopped out of range. Halo 3 has the gate too (Ares
/// `update_potentially_audible_looping_sound`, `game_sound.cpp:4208`:
/// `audible_to_any_listener` for a 3D loop not fake-spatialized), and
/// `process_looping_sounds` deletes the loop the walk did not refresh
/// (`looping_sound_manager.cpp:1126–1133`): its loop, started with the
/// listener 10 units away, stops when the listener leaves range.
#[test]
fn the_range_gate_spares_fake_spatialized_loops_and_other_titles() {
    for (game, fake, listener, stopped) in [(GameId::HaloReach, true, [0.0; 3], false), (GameId::Halo3, false, [90.0, 0.0, 0.0], true)] {
        let mut world = ranged_world(game, 100.0, fake);
        let mut clock = WorldClock::new(60.0);
        let first = advance_listener_at(&mut world, &mut clock, 6, listener);
        assert_eq!(starts(&first).len(), 1, "{game:?}: {:?}", first.ops);
        let request = starts(&first)[0].0;
        let later = advance_listener_at(&mut world, &mut clock, 6, [-100.0, 0.0, 0.0]);
        assert_eq!(later.ops.iter().any(|op| stops(op, request)), stopped, "{game:?}: {:?}", later.ops);
    }
}

/// A Halo 2 plan of `count` owners of one loop, `combine` setting its
/// `combine all 3d playback` flag, under a class of `max sounds per tag`
/// 2, one per object and a 100 ms preemption time (the 01b_spacestation
/// `object_looping` class has 4 / 1 / 100 ms).
fn halo2_fire_plan(count: u32, combine: bool) -> Arc<SoundPlan> {
    let game = GameId::Halo2;
    let mut class = SoundClass::unlimited(0, "object_looping", 1.0, 50.0);
    class.max_sounds_per_tag = 2;
    class.max_sounds_per_object = 1;
    class.preemption_time_ms = 100;
    class.priority = 3;
    let mut l = (*looping_in(game, "sound\\fire_loop", "sound\\fire_body")).clone();
    l.flags.combine_all_3d_playback = combine;
    let mut p = SoundPlan::empty(game);
    p.insert_sound(sound_in(game, "sound\\fire_body", 3, Some(0)));
    p.insert_looping(Arc::new(l));
    p.classes = Arc::new(SoundClasses { game, classes: vec![class], source: String::new(), notes: Vec::new() });
    p.owners = (0..count)
        .map(|i| {
            let angle = i as f32 * 1.1;
            let r = 2.0 + 2.0 * i as f32;
            let mut o = owner(i, [r * angle.cos(), r * angle.sin(), 0.0]);
            o.attachments[0].looping = "sound\\fire_loop".to_owned();
            o
        })
        .collect();
    Arc::new(p)
}

/// The fire loop's track starts and cancels over `updates` updates.
fn fire_churn(world: &mut SoundWorld, clock: &mut WorldClock, updates: usize) -> (usize, usize, Vec<SoundBatch>) {
    let (mut started, mut cancels) = (0, 0);
    let mut batches = Vec::new();
    for _ in 0..updates {
        let batch = advance(world, clock, &[], &[]);
        started += start_ops(&batch).len();
        cancels += cancelled(&batch).len();
        batches.push(batch);
    }
    (started, cancels, batches)
}

/// Halo 2 keys a `combine all 3d playback` loop by its definition when its
/// source is 3D (`halo2_tag_test` `0x4F3B30`; the 01b_spacestation
/// gasoline fires): six instances over a per-tag limit of two play one
/// voice, unspatialized, whose four speaker levels are the sum of every
/// instance's `0x4F3B30` contribution, and nothing stops or restarts while
/// the listener stays.
#[test]
fn halo2_combined_loop_instances_share_one_voice_that_never_restarts() {
    use crate::sound::game_sound_spatialization::{decibels_to_gain, gain_to_decibels, halo2_combined_contribution, listener_direction, loop_distance_bounds};
    let plan = halo2_fire_plan(6, true);
    let mut world = SoundWorld::new(world_id(), Arc::clone(&plan));
    let mut clock = WorldClock::new(60.0);
    // 60 updates of 6 ticks at 60 Hz: six seconds, 60 preemption times.
    let (started, cancels, batches) = fire_churn(&mut world, &mut clock, 60);
    assert_eq!(started, 1, "one voice for every instance");
    assert_eq!(cancels, 0, "never stopped");
    // The joins (`join_combined`); the walk's re-hosting of the loop to
    // its last refreshed record (`h2_rehost_shared_loops`, `0x451950` pool
    // order) is recorded apart.
    let members = recorded(&world, SilenceReason::GameLimit).into_iter().filter(|d| d.contains("combine all 3d playback") && d.contains("this instance shares the loop")).count();
    assert_eq!(members, 5, "the other five join the first instance's loop");
    // Its speaker levels: the sum over the six instances.
    let looping = plan.looping("sound\\fire_loop").expect("loop");
    let bounds = loop_distance_bounds(GameId::Halo2, &looping, &|p| plan.sound(p), &|c| plan.classes.class(c).cloned()).expect("bounds");
    let listener = ListenerState::default();
    let mut sum = [0.0f32; 4];
    for o in &plan.owners {
        let (direction, distance) = listener_direction(&listener, [o.transform[9], o.transform[10], o.transform[11]]);
        if let Some(add) = halo2_combined_contribution(direction, distance, bounds.minimum, bounds.maximum) {
            for (s, a) in sum.iter_mut().zip(add) {
                *s += a;
            }
        }
    }
    let want = sum.map(|g| decibels_to_gain(gain_to_decibels(g)));
    let last = batches.last().expect("a batch");
    let spatial = last.ops.iter().find_map(|op| if let SoundOp::SetSpatial { spatial, .. } = op { Some(*spatial) } else { None }).expect("the voice is placed");
    assert!(!spatial.spatialized);
    let got = spatial.speakers.expect("its own speaker levels");
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() < 1e-6, "{got:?} vs {want:?}");
    }
}

/// The control: without the flag Halo 2 gives each instance its own loop,
/// and a loop track is limited like any sound (`0x42F400` → `0x42F800`:
/// the oldest like-definition voice at least the preemption time old is
/// stopped with reason 6, and a refused new track sound with reason 7;
/// the loop recreates its track at the next refresh, `0x4F3B30`). With more
/// instances than the per-tag limit the voices keep being replaced: the
/// game's rule, not the combined loop's.
#[test]
fn halo2_uncombined_loops_over_the_per_tag_limit_are_replaced_by_age() {
    let mut world = SoundWorld::new(world_id(), halo2_fire_plan(6, false));
    let mut clock = WorldClock::new(60.0);
    let (started, cancels, _) = fire_churn(&mut world, &mut clock, 60);
    assert!(started > 6 && cancels > 0, "starts {started}, cancels {cancels}");
}

/// Halo 2 creates a loop's track sound only when a listener is within the
/// sound's maximum distance (`0x4F2010` → `0x433370`; Halo 3 the same,
/// Ares `looping_sound_new_sound` → `source_really_audible`): same-tag
/// loops all beyond it create nothing, so none takes a channel and none is
/// preempted (the 01b_spacestation computer loops). The track tries again
/// each update, and starts once the listener is in range.
#[test]
fn loops_beyond_their_maximum_distance_create_no_track_sound() {
    for game in [GameId::Halo2, GameId::Halo3] {
        let fire = halo2_fire_plan(6, false);
        let mut p = (*fire).clone();
        p.game = game;
        // Every owner beyond the body's 50-unit maximum.
        for (i, o) in p.owners.iter_mut().enumerate() {
            o.transform[9] = 60.0 + 10.0 * i as f32;
            o.transform[10] = 0.0;
        }
        let mut world = SoundWorld::new(world_id(), Arc::new(p));
        let mut clock = WorldClock::new(60.0);
        let (started, cancels, _) = fire_churn(&mut world, &mut clock, 60);
        assert_eq!((started, cancels), (0, 0), "{game:?}: nothing is created out of range");
        assert!(world.live.is_empty(), "{game:?}: no request, held or live");
        // The record walk does not even refresh them (Halo 2 `0x457FB0`:
        // beyond the loop's maximum; Halo 3 `audible_to_any_listener`,
        // Ares `game_sound.cpp:4208`), so no loop exists.
        let walk = if game == GameId::Halo2 { "0x457FB0" } else { "game_sound.cpp:2826, 4208" };
        assert!(recorded(&world, SilenceReason::Retired).iter().any(|d| d.contains(walk)), "{game:?}");
        assert!(world.owners.iter().all(|o| o.loops.iter().flatten().count() == 0), "{game:?}: no loop is created");
        // One owner comes within range: its track starts, nothing stops.
        let near = OwnerPose { owner: OwnerRef::LevelObject(0), transform: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 5.0, 0.0, 0.0], markers: Vec::new(), functions: Vec::new(), node_zero: None, teleported: true, speed: None };
        let batch = advance(&mut world, &mut clock, &[near], &[]);
        assert_eq!(start_ops(&batch).len(), 1, "{game:?}: the owner in range starts its track");
        let (more, cancels, _) = fire_churn(&mut world, &mut clock, 30);
        assert_eq!((more, cancels), (0, 0), "{game:?}");
    }
    // ODST the same (`0x1404BBE70`, `0x140571250`; `sound_loops_halo3`).
    let mut p = (*halo2_fire_plan(1, false)).clone();
    p.game = GameId::Halo3Odst;
    p.owners[0].transform[9] = 80.0;
    let mut world = SoundWorld::new(world_id(), Arc::new(p));
    let mut clock = WorldClock::new(60.0);
    assert_eq!(start_ops(&advance(&mut world, &mut clock, &[], &[])).len(), 0);
}

/// A combined loop whose host's owner is removed: the game's loop datum is
/// keyed by the definition (`halo2_tag_test` `0x4F3B30`) and deleted only
/// when no record refreshed it (`0x4F2830`), so the other records keep it:
/// the running voice is not stopped and nothing restarts. It passes to the
/// remaining record whose pool index is highest (the last refresh of the
/// walk, whose source the loop copies), which becomes the host.
#[test]
fn halo2_combined_loop_moves_to_a_member_when_its_host_leaves() {
    let mut world = SoundWorld::new(world_id(), halo2_fire_plan(3, true));
    let mut clock = WorldClock::new(60.0);
    let first = advance(&mut world, &mut clock, &[], &[]);
    let voice = start_ops(&first);
    assert_eq!(voice.len(), 1);
    // The host after the walk is the record it refreshed last, not the
    // owner that started the loop (`0x451950` pool order).
    let (index, _) = world.combined_host("sound\\fire_loop").expect("host");
    let removed = advance(&mut world, &mut clock, &[], &[OwnerRef::LevelObject(index as u32)]);
    assert!(!removed.ops.iter().any(|op| stops(op, voice[0].0)), "the shared voice plays on: {:?}", removed.ops);
    assert!(start_ops(&removed).is_empty(), "nothing restarts");
    let r = world.live.get(&voice[0].0).expect("the voice is still live");
    let RequestKind::Loop { owner: heir, slot } = r.kind else { panic!("a loop voice") };
    assert_ne!(heir, index, "the voice is now a remaining record's");
    assert!(world.owners[heir].present);
    assert_eq!(world.owners[heir].loops[slot].as_ref().map(|l| l.combined), Some(Combined::Host), "the heir hosts the loop");
    assert_eq!(r.role.owner, world.owners[heir].id);
    let others: Vec<usize> = (0..world.owners.len()).filter(|&i| i != index && world.owners[i].present).collect();
    assert_eq!(others.len(), 2);
    assert_eq!(heir, *others.last().expect("two members"), "the last record of the pool walk");
    let (more, cancels, _) = fire_churn(&mut world, &mut clock, 20);
    assert_eq!((more, cancels), (0, 0), "one voice throughout");
    assert!(recorded(&world, SilenceReason::GameLimit).iter().any(|d| d.contains("record was deleted; the shared loop plays on")));
}

/// The heir of a removed host is the remaining record the walk refreshes
/// last (`0x451950` walks the record pool in index order and each
/// `0x4F3B30` refresh copies its record's source over the loop's), not the
/// last owner: with the pool reordered the middle owner takes the loop.
#[test]
fn halo2_combined_loop_passes_to_the_last_record_in_pool_order() {
    let mut world = SoundWorld::new(world_id(), halo2_fire_plan(3, true));
    let mut clock = WorldClock::new(60.0);
    let voice = start_ops(&advance(&mut world, &mut clock, &[], &[]));
    assert_eq!(voice.len(), 1);
    let (index, _) = world.combined_host("sound\\fire_loop").expect("host");
    let others: Vec<usize> = (0..world.owners.len()).filter(|&i| i != index).collect();
    // The first remaining owner's record walks last.
    for (n, &i) in others.iter().enumerate() {
        let ordinal = world.owners[i].loops.iter().flatten().next().expect("a member").ordinal;
        world.owners[i].h2_records.pool.insert(ordinal, if n == 0 { 40 } else { 10 });
    }
    let removed = advance(&mut world, &mut clock, &[], &[OwnerRef::LevelObject(index as u32)]);
    assert!(!removed.ops.iter().any(|op| stops(op, voice[0].0)));
    let RequestKind::Loop { owner: heir, .. } = world.live.get(&voice[0].0).expect("live").kind else { panic!("a loop voice") };
    assert_eq!(heir, others[0], "the highest pool index");
}

/// A combined loop whose host's own record the walk skips (its object
/// moved beyond the loop's maximum) while the other records are refreshed:
/// `0x4F2830` deletes only a loop no record stamped, and each refresh
/// copies its record's source over the loop's (`0x4F3B30`), so the loop
/// plays on, unstopped and not restarted, from the record the walk
/// refreshed last (the highest pool index, `0x451950`). The old host's
/// slot stays a running member: its record lives.
#[test]
fn halo2_combined_loop_follows_the_last_refreshed_record_when_its_host_leaves_range() {
    let mut world = SoundWorld::new(world_id(), halo2_fire_plan(3, true));
    let mut clock = WorldClock::new(60.0);
    let voice = start_ops(&advance(&mut world, &mut clock, &[], &[]));
    assert_eq!(voice.len(), 1);
    let (index, _) = world.combined_host("sound\\fire_loop").expect("host");
    let far = OwnerPose { owner: OwnerRef::LevelObject(index as u32), transform: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 80.0, 0.0, 0.0], markers: Vec::new(), functions: Vec::new(), node_zero: None, teleported: true, speed: None };
    let moved = advance(&mut world, &mut clock, std::slice::from_ref(&far), &[]);
    assert!(!moved.ops.iter().any(|op| stops(op, voice[0].0)), "the shared voice plays on: {:?}", moved.ops);
    assert!(start_ops(&moved).is_empty(), "nothing restarts");
    let RequestKind::Loop { owner: heir, slot } = world.live.get(&voice[0].0).expect("live").kind else { panic!("a loop voice") };
    assert_ne!(heir, index, "the loop's source is another record's");
    assert_eq!(world.owners[heir].loops[slot].as_ref().map(|l| l.combined), Some(Combined::Host));
    let pool = |i: usize| world.owners[i].h2_records.pool.values().copied().max();
    let others: Vec<usize> = (0..world.owners.len()).filter(|&i| i != index).collect();
    assert_eq!(pool(heir), others.iter().map(|&i| pool(i)).max().flatten(), "the record the walk refreshed last");
    let old = world.owners[index].loops.iter().flatten().next().expect("the old host's slot");
    assert_eq!((old.combined, old.stopping), (Combined::Member, false), "a running member");
    assert!(recorded(&world, SilenceReason::GameLimit).iter().any(|d| d.contains("was not refreshed this update; the shared loop plays on")));
    let (more, cancels, _) = fire_churn(&mut world, &mut clock, 10);
    assert_eq!((more, cancels), (0, 0), "one voice throughout");
}

/// A combined loop playing its stop when its host's owner is removed: the
/// datum is the definition's (`0x4F3B30`) and only `0x4F2830` deletes an
/// unrefreshed one, so it passes to a remaining record, and a running
/// record's refresh (state 1) runs the stopping loop again. The voice is
/// neither stopped by the removal nor restarted.
#[test]
fn halo2_combined_loop_playing_its_stop_passes_on_when_its_host_leaves() {
    let mut world = SoundWorld::new(world_id(), halo2_fire_plan(3, true));
    let mut clock = WorldClock::new(60.0);
    let voice = start_ops(&advance(&mut world, &mut clock, &[], &[]));
    assert_eq!(voice.len(), 1);
    let (index, slot) = world.combined_host("sound\\fire_loop").expect("a host");
    let mut batch = SoundBatch::new(world_id());
    world.drive_loop(index, slot, LoopDrive::Stop(LoopStop::Normal), &mut batch);
    assert!(world.owners[index].loops[slot].as_ref().is_some_and(|l| l.stopping));
    let removed = advance(&mut world, &mut clock, &[], &[OwnerRef::LevelObject(index as u32)]);
    assert!(!removed.ops.iter().any(|op| stops(op, voice[0].0)), "not stopped by the removal: {:?}", removed.ops);
    assert!(start_ops(&removed).is_empty(), "nothing restarts: {:?}", removed.ops);
    let (heir, heir_slot) = world.combined_host("sound\\fire_loop").expect("a running host again");
    assert_ne!(heir, index);
    assert!(world.owners[heir].present);
    assert!(world.owners[heir].loops[heir_slot].as_ref().is_some_and(|l| l.controller.owns(voice[0].0)), "the same loop");
}

/// Every record that can join a shared loop holds a pool index once it
/// joins (`datum_new` gives one to each record it makes), even one whose
/// index the world had lost: the heir is chosen by index alone.
#[test]
fn halo2_a_combined_member_always_has_a_pool_index() {
    let mut world = SoundWorld::new(world_id(), halo2_fire_plan(3, true));
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    for i in 0..world.owners.len() {
        for slot in 0..world.owners[i].loops.len() {
            if world.owners[i].loops[slot].as_ref().is_some_and(|l| l.combined != Combined::No) {
                assert!(world.h2_ensure_record_index(i, slot).is_some(), "owner {i} slot {slot}");
            }
        }
    }
    // An index forgotten is given again, the lowest free one.
    let (member, member_slot) = (0..world.owners.len())
        .find_map(|i| world.owners[i].loops.iter().position(|l| l.as_ref().is_some_and(|l| l.combined == Combined::Member)).map(|s| (i, s)))
        .expect("a member");
    let held: Vec<u32> = world.owners.iter().flat_map(|o| o.h2_records.pool.values().copied()).collect();
    world.owners[member].h2_records.pool.clear();
    let given = world.h2_ensure_record_index(member, member_slot).expect("an index");
    assert!(!world.owners.iter().enumerate().filter(|&(i, _)| i != member).any(|(_, o)| o.h2_records.pool.values().any(|&n| n == given)), "a free index");
    assert!(given <= held.iter().copied().max().unwrap_or(0), "the lowest free one");
}

/// Halo 2 creates a loop detail's sound before it seeks a channel
/// (`0x42F9E0` returns the sound; `0x42C5E0` → `0x42F400` refuses it
/// later with reason 7), so `0x4F2830` has already drawn the next period:
/// a detail refused a channel waits for its next play and does not ask
/// again every update. A detail no listener can hear is not created
/// (`0x42E9F0` status 4) and keeps its expired deadline.
#[test]
fn halo2_details_refused_a_channel_wait_for_their_next_period() {
    use crate::sound::looping_sound_definitions::LoopDetail;
    let game = GameId::Halo2;
    let mut class = SoundClass::unlimited(0, "ambient_machinery", 1.0, 50.0);
    class.max_sounds_per_tag = 1;
    class.preemption_time_ms = 60_000;
    let mut l = (*looping_in(game, "sound\\ac_loop", "sound\\ac_body")).clone();
    l.details = vec![LoopDetail { name: "d".into(), sound: Some("sound\\det".into()), period_bounds: (2.0, 2.0), ..LoopDetail::default() }];
    let mut det = (*sound_in(game, "sound\\det", 1, Some(0))).clone();
    det.flags.instant_propagation = true;
    let mut p = SoundPlan::empty(game);
    p.insert_sound(sound_in(game, "sound\\ac_body", 3, None));
    p.insert_sound(Arc::new(det));
    p.insert_looping(Arc::new(l));
    p.classes = Arc::new(SoundClasses { game, classes: vec![class], source: String::new(), notes: Vec::new() });
    p.owners = vec![owner(0, [2.0, 0.0, 0.0]), owner(1, [3.0, 0.0, 0.0])];
    let mut world = SoundWorld::new(world_id(), Arc::new(p));
    let mut clock = WorldClock::new(60.0);
    let is_detail = |role: &RoleId| role.part & 0x2_0000 != 0;
    let mut per_update = Vec::new();
    for _ in 0..30 {
        let batch = advance(&mut world, &mut clock, &[], &[]);
        per_update.push(start_ops(&batch).iter().filter(|(_, role, _, _)| is_detail(role)).count());
    }
    // Two details play at most once per 2 s period each (one refused):
    // over three seconds, no update after the first re-asks.
    let total: usize = per_update.iter().sum();
    assert!(total <= 4, "{per_update:?}");
    assert!(per_update[1..10].iter().all(|&n| n == 0), "a refused detail does not ask again each update: {per_update:?}");

    // Beyond every listener: nothing is created, and the overdue detail
    // plays at the first update it can be heard.
    let mut far = SoundPlan::empty(game);
    let mut l = (*looping_in(game, "sound\\ac_loop", "sound\\ac_body")).clone();
    l.details = vec![LoopDetail { name: "d".into(), sound: Some("sound\\det".into()), period_bounds: (0.05, 0.05), ..LoopDetail::default() }];
    let mut det = (*sound_in(game, "sound\\det", 1, None)).clone();
    det.flags.instant_propagation = true;
    far.insert_sound(sound_in(game, "sound\\ac_body", 3, None));
    far.insert_sound(Arc::new(det));
    far.insert_looping(Arc::new(l));
    far.owners = vec![owner(0, [200.0, 0.0, 0.0])];
    let mut world = SoundWorld::new(world_id(), Arc::new(far));
    let mut clock = WorldClock::new(60.0);
    for _ in 0..5 {
        let batch = advance(&mut world, &mut clock, &[], &[]);
        assert!(!start_ops(&batch).iter().any(|(_, role, _, _)| is_detail(role)), "an inaudible detail makes no request");
    }
    let near = OwnerPose { owner: OwnerRef::LevelObject(0), transform: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 3.0, 0.0, 0.0], markers: Vec::new(), functions: Vec::new(), node_zero: None, teleported: true, speed: None };
    let batch = advance(&mut world, &mut clock, &[near], &[]);
    assert_eq!(start_ops(&batch).iter().filter(|(_, role, _, _)| is_detail(role)).count(), 1, "the overdue detail plays once it can be heard");
}

/// One update of 6 ticks (100 ms at 60 Hz) with the listener at `at`.
fn advance_heard(world: &mut SoundWorld, clock: &mut WorldClock, at: [f32; 3]) -> SoundBatch {
    let events = StepEvents::default();
    let listener = ListenerState { position: at, ..ListenerState::default() };
    let input = SoundStep { step: step(clock, 6), listener, listener_teleported: true, listener_cluster: ListenerCluster::default(), owners: &[], removed: &[], events: &events, weather: None, raining: None, underwater: None, skipped: &[] };
    world.advance(&input)
}

/// A loop of `game` with one track per `(body, maximum distance)` (track
/// `t`'s body `sound\\body{t}`), with an `in` on track 0 when `intro`.
fn ranged_plan(game: GameId, tracks: &[f32], intro: bool, owners: Vec<PlannedOwner>) -> SoundPlan {
    let mut p = SoundPlan::empty(game);
    let mut l = (*looping_in(game, "sound\\ac_loop", "sound\\body0")).clone();
    l.tracks = Vec::new();
    for (t, maximum) in tracks.iter().enumerate() {
        let path = format!("sound\\body{t}");
        let mut body = (*sound_in(game, &path, 3, None)).clone();
        body.playback.maximum_distance = Some(*maximum);
        p.insert_sound(Arc::new(body));
        let r#in = (intro && t == 0).then(|| "sound\\intro".to_owned());
        l.tracks.push(LoopTrack { name: format!("t{t}"), r#in, r#loop: Some(path), ..LoopTrack::default() });
    }
    if intro {
        p.insert_sound(sound_in(game, "sound\\intro", 1, None));
    }
    p.insert_looping(Arc::new(l));
    p.owners = owners;
    p
}

/// The requests a batch starts, each with its first piece's kind and
/// fade-in.
fn started_pieces(batch: &SoundBatch) -> Vec<(RequestId, Vec<PieceKind>, f32)> {
    batch
        .ops
        .iter()
        .filter_map(|op| match op {
            SoundOp::Start { request, pieces, .. } => Some((*request, pieces.iter().map(|p| p.kind).collect(), pieces.first().map_or(0.0, |p| p.fade_in_ms))),
            _ => None,
        })
        .collect()
}

/// The `SetGain`s a batch sends `request`.
fn gains_of(batch: &SoundBatch, request: RequestId) -> Vec<(f32, f32, Option<FadeCurve>)> {
    batch
        .ops
        .iter()
        .filter_map(|op| match op {
            SoundOp::SetGain { request: r, gain_db, ramp_ms, curve } if *r == request => Some((*gain_db, *ramp_ms, *curve)),
            _ => None,
        })
        .collect()
}

#[test]
fn a_tracks_authored_gain_applies_once_to_every_queue_refill() {
    for game in [GameId::HaloCe, GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach] {
        let mut plan = ranged_plan(game, &[50.0], false, vec![owner(0, [2.0, 0.0, 0.0])]);
        let mut definition = (*plan.looping("sound\\ac_loop").unwrap()).clone();
        definition.tracks[0].gain_db = -10.0;
        plan.insert_looping(Arc::new(definition));
        let mut body = (*plan.sound("sound\\body0").unwrap()).clone();
        for permutation in &mut body.pitch_ranges[0].permutations {
            permutation.gain_db = -3.0;
        }
        plan.insert_sound(Arc::new(body));
        let mut world = SoundWorld::new(world_id(), Arc::new(plan));
        let mut clock = WorldClock::for_game(game);
        let start = advance(&mut world, &mut clock, &[], &[]);
        let (request, generation, pieces) = start.ops.iter().find_map(|op| match op {
            SoundOp::Start { request, generation, pieces, .. } => Some((*request, *generation, pieces)),
            _ => None,
        }).expect("the track starts");
        assert!(pieces.iter().all(|p| p.gain_db == -13.0), "{game:?}: initial pieces");
        let mut refills = 0;
        for seq in 0..6 {
            let batch = world.feedback(&[
                PlaybackFeedback::PieceStarted { request, generation, seq, frame: 0 },
                PlaybackFeedback::PieceConsumed { request, generation, seq, frame: 1 },
            ]);
            for op in batch.ops {
                if let SoundOp::Queue { pieces, .. } = op {
                    assert!(pieces.iter().all(|p| p.gain_db == -13.0), "{game:?}: refill {seq} lost the track gain");
                    refills += pieces.len();
                }
            }
        }
        assert!(refills >= 2, "{game:?}: multiple refills exercised");
    }
}

#[test]
fn halo_ce_driving_keeps_an_overlapping_range_and_crossfades_only_after_leaving_it() {
    let game = GameId::HaloCe;
    let mut car = owner(0, [1.0, 0.0, 0.0]);
    car.attachments[0].primary_scale = Some("c out".to_owned());
    let mut plan = ranged_plan(game, &[15.0], false, vec![car]);
    let mut engine = (*plan.sound("sound\\body0").unwrap()).clone();
    let range = |lo: f32, hi: f32| SoundPitchRange {
        bend_bounds: (1200.0 * lo.log2(), 1200.0 * hi.log2()),
        natural_pitch: 1200.0 * hi.log2(),
        ..engine.pitch_ranges[0].clone()
    };
    engine.pitch_ranges = vec![range(1.4, 1.75), range(1.0, 1.5), range(1.65, 2.0)];
    engine.scale.present = true;
    engine.scale.pitch_modifier_ratio = Some((1.0, 2.0));
    plan.insert_sound(Arc::new(engine));
    let mut world = SoundWorld::new(world_id(), Arc::new(plan));
    let mut clock = WorldClock::for_game(game);
    let mut drive = |world: &mut SoundWorld, input| {
        let pose = OwnerPose {
            owner: OwnerRef::LevelObject(0), transform: translation(1.0, 0.0, 0.0), markers: vec![],
            functions: vec![("c out".to_owned(), input)], node_zero: None, teleported: false, speed: None,
        };
        advance(world, &mut clock, &[pose], &[])
    };
    let bind = |world: &mut SoundWorld, batch: &SoundBatch, expected| {
        let (request, generation, piece) = batch.ops.iter().find_map(|op| match op {
            SoundOp::Start { request, generation, pieces, .. } => Some((*request, *generation, &pieces[0])),
            _ => None,
        }).expect("the new body");
        assert_eq!(piece.choice.pitch_range, expected);
        world.feedback(&[PlaybackFeedback::PieceStarted { request, generation, seq: piece.seq, frame: 0 }]);
        request
    };
    let start = drive(&mut world, 0.25);
    let low = bind(&mut world, &start, 1);
    assert!(starts(&drive(&mut world, 0.5)).is_empty(), "inclusive upper bound keeps low");
    let change = drive(&mut world, 0.6);
    let medium = bind(&mut world, &change, 0);
    assert!(change.ops.contains(&SoundOp::CrossfadeHaloCePitch { request: medium, outgoing: low }));
    assert!(starts(&drive(&mut world, 0.5)).is_empty(), "the same control value now keeps medium");
    let again = drive(&mut world, 0.95);
    let high = bind(&mut world, &again, 2);
    assert!(again.ops.contains(&SoundOp::CrossfadeHaloCePitch { request: high, outgoing: medium }));
    world.feedback(&[ended(low), ended(medium)]);
    assert!(world.live.contains_key(&high));
    assert!(starts(&drive(&mut world, 0.95)).is_empty());
}

/// From Halo 2 on a loop's pitch moving into another pitch range starts a
/// voice of that range beside the one playing. The two cross over 0.75 s
/// with equal power, both bent to the loop's pitch, and the old one ends.
#[test]
fn a_running_loop_crossfades_to_the_range_its_pitch_moves_into() {
    use crate::sound::sound_classes::LoopFadeCurve;
    for game in [GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach] {
        let mut car = owner(0, [2.0, 0.0, 0.0]);
        car.attachments[0].primary_scale = Some("power".to_owned());
        let mut plan = ranged_plan(game, &[50.0], false, vec![car]);
        let mut engine = (*plan.sound("sound\\body0").unwrap()).clone();
        let range = |low: f32, high: f32| SoundPitchRange { bend_bounds: (low, high), natural_pitch: low, ..engine.pitch_ranges[0].clone() };
        engine.pitch_ranges = vec![range(0.0, 600.0), range(600.0, 1200.0)];
        engine.scale.present = true;
        engine.scale.pitch_modifier_cents = (0, 1200);
        plan.insert_sound(Arc::new(engine));
        let mut world = SoundWorld::new(world_id(), Arc::new(plan));
        let mut clock = WorldClock::for_game(game);
        let mut drive = |world: &mut SoundWorld, power: f32| {
            let pose = OwnerPose {
                owner: OwnerRef::LevelObject(0), transform: translation(2.0, 0.0, 0.0), markers: vec![],
                functions: vec![("power".to_owned(), power)], node_zero: None, teleported: false, speed: None,
            };
            advance(world, &mut clock, &[pose], &[])
        };
        let started = starts(&drive(&mut world, 0.25));
        assert_eq!(started.len(), 1, "{game:?}: {started:?}");
        let low = started[0].0;
        assert!(starts(&drive(&mut world, 0.45)).is_empty(), "{game:?}: still in its range");

        let change = drive(&mut world, 0.75);
        let started = starts(&change);
        assert_eq!(started.len(), 1, "{game:?}: {started:?}");
        let (high, role) = started[0];
        assert_eq!(role.part, 0x3_0000, "{game:?}");
        let curve = Some(FadeCurve::loop_fade(game, LoopFadeCurve::SquareRoot));
        assert_eq!(gains_of(&change, high), [(SILENT_DB, 0.0, curve), (0.0, 751.0, curve)], "{game:?}");
        assert_eq!(gains_of(&change, low), [(SILENT_DB, 751.0, curve)], "{game:?}");
        for request in [low, high] {
            let pitch = change.ops.iter().rev().find_map(|op| match op {
                SoundOp::SetSpatial { request: r, spatial } if *r == request => Some(spatial.pitch_cents),
                _ => None,
            });
            assert!(pitch.is_some_and(|cents| (cents - 900.0).abs() < 0.1), "{game:?}: {request:?} at {pitch:?}");
        }

        let mut ended = Vec::new();
        for _ in 0..20 {
            ended.extend(drive(&mut world, 0.75).ops.into_iter().filter_map(|op| match op {
                SoundOp::Cancel { request, .. } => Some(request),
                _ => None,
            }));
        }
        assert_eq!(ended, [low], "{game:?}: it ends once, with its fade");
    }
}

#[test]
fn halo_ce_observer_retains_its_cluster_until_the_structure_changes() {
    let make_plan = |bsp| {
        let mut geometry = crate::sound::sound_obstruction::tests::world(-0.1, 0.1, 10.0);
        geometry.bsps[0].index = bsp;
        geometry.bsps[0].sound_pas = Some(vec![127]);
        let mut plan = ranged_plan(GameId::HaloCe, &[75.0], true, vec![owner(0, [0.0, 0.0, 2.0])]);
        plan.obstruction = Some(Arc::new(geometry));
        Arc::new(plan)
    };
    let mut world = SoundWorld::new(world_id(), make_plan(0));
    let mut clock = WorldClock::for_game(GameId::HaloCe);
    let mut at = |world: &mut SoundWorld, height, bsp_cluster| {
        world.advance(&SoundStep {
            step: clock.advance_ticks(1),
            listener: ListenerState { position: [0.0, 0.0, height], ..ListenerState::default() },
            listener_teleported: false,
            listener_cluster: ListenerCluster { bsp_cluster, resolved: true },
            owners: &[], removed: &[], skipped: &[], events: &StepEvents::default(), weather: None, raining: None, underwater: None,
        })
    };
    // In the solid slab, no previous cluster. The first walk that reaches
    // the attachment plays its intro.
    assert!(starts(&at(&mut world, 0.0, None)).is_empty());
    let first = started_pieces(&at(&mut world, 3.0, Some((0, 0))));
    assert_eq!(first[0].1[0], PieceKind::In);
    let request = first[0].0;
    world.reconcile(make_plan(0));
    let outside = at(&mut world, 0.0, None);
    assert_eq!(world.observer.bsp_cluster, Some((0, 0)));
    assert!(outside.ops.iter().any(|op| matches!(
        op, SoundOp::SetSpatial { request: r, spatial } if *r == request && spatial.distance == 2.0 && spatial.gain > 0.0
    )));
    assert!(gains_of(&outside, request).is_empty());
    world.reconcile(make_plan(1));
    let outside = at(&mut world, 0.0, None);
    assert_eq!(world.observer.bsp_cluster, None);
    assert!(cancelled(&outside).contains(&request));
}

/// Every title's observer keeps the last cluster the listener was in while
/// the listener is in none, and a new set of structure BSPs starts it again
/// ([`ListenerCluster::observe`]).
#[test]
fn every_titles_listener_keeps_its_cluster_outside_the_map() {
    for game in [GameId::HaloCe, GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp] {
        let make_plan = |bsp| {
            let mut geometry = two_cluster_world(255);
            geometry.bsps[0].index = bsp;
            let mut plan = SoundPlan::empty(game);
            plan.obstruction = Some(Arc::new(geometry));
            Arc::new(plan)
        };
        let mut world = SoundWorld::new(world_id(), make_plan(0));
        let mut clock = WorldClock::for_game(game);
        let mut at = |world: &mut SoundWorld, height, bsp_cluster| {
            world.advance(&SoundStep {
                step: clock.advance_ticks(1),
                listener: ListenerState { position: [0.0, 0.0, height], ..ListenerState::default() },
                listener_teleported: false,
                listener_cluster: ListenerCluster { bsp_cluster, resolved: true },
                owners: &[], removed: &[], skipped: &[], events: &StepEvents::default(), weather: None, raining: None, underwater: None,
            });
            world.listener_location()
        };
        let cluster = |bsp, cluster| Some(ClusterReference { bsp, cluster });
        assert_eq!(at(&mut world, 0.0, None), None, "{game:?}: never in a cluster");
        assert_eq!(at(&mut world, 3.0, Some((0, 0))), cluster(0, 0), "{game:?}");
        assert_eq!(at(&mut world, 0.0, None), cluster(0, 0), "{game:?}: held outside");
        assert_eq!(at(&mut world, -3.0, Some((0, 1))), cluster(0, 1), "{game:?}: the next cluster replaces it");
        world.reconcile(make_plan(0));
        assert_eq!(at(&mut world, 0.0, None), cluster(0, 1), "{game:?}: an edit on the same BSPs keeps it");
        world.reconcile(make_plan(1));
        assert_eq!(at(&mut world, 0.0, None), None, "{game:?}: other BSPs do not");
    }
}

#[test]
fn halo_ce_cluster_loss_cuts_the_record_even_inside_the_distance_limit() {
    use crate::sound::sound_scene::Halo2RootSphere;

    for byte in [None, Some(0x7e), Some(0xfe), Some(0x7f), Some(0xff)] {
        let mut geometry = crate::sound::sound_obstruction::tests::world(-0.1, 0.1, 10.0);
        geometry.bsps[0].sound_pas = byte.map(|b| vec![b]);
        let game = GameId::HaloCe;
        let mut plan = ranged_plan(game, &[75.0], false, vec![owner(0, [0.0, 0.0, 2.0])]);
        let source = &plan.owners[0];
        plan.halo2_root_spheres.insert(source.locator.clone(), Halo2RootSphere {
            transform: source.transform, node_zero: None, offset: [0.0; 3], shift: [0.0; 3], radius: 0.0,
        });
        plan.obstruction = Some(Arc::new(geometry));
        let mut world = SoundWorld::new(world_id(), Arc::new(plan));
        let mut clock = WorldClock::for_game(game);
        let mut at = |height, cluster| {
            world.advance(&SoundStep {
                step: clock.advance_ticks(1),
                listener: ListenerState { position: [0.0, 0.0, height], ..ListenerState::default() },
                listener_teleported: true,
                listener_cluster: ListenerCluster { bsp_cluster: Some((0, cluster)), resolved: true },
                owners: &[], removed: &[], skipped: &[], events: &StepEvents::default(), weather: None, raining: None, underwater: None,
            })
        };
        let request = started_pieces(&at(3.0, 0))[0].0;
        let other = at(-2.0, 1);
        let lost = matches!(byte, Some(0x7f | 0xff));
        assert_eq!(cancelled(&other).contains(&request), lost, "PAS {byte:?}");
        let returned = started_pieces(&at(3.0, 0));
        if lost {
            assert_eq!(returned.len(), 1);
            assert_ne!(returned[0].0, request);
            assert_eq!(returned[0].2, 2000.0);
        } else {
            assert!(returned.is_empty(), "the original track survives PAS {byte:?}");
        }
    }
}

#[test]
fn halo_ce_teleporter_loop_admits_in_range_and_fades_on_listener_loss() {
    // Blood Gulch's teleporter sound is mono, class 50, with 0.5/2.5 wu
    // bounds. The one track has no in, out, alternates, or details.
    let game = GameId::HaloCe;
    let mut plan = ranged_plan(game, &[2.5], false, vec![owner(0, [0.0; 3])]);
    let mut body = (*plan.sound("sound\\body0").unwrap()).clone();
    body.playback.minimum_distance = Some(0.5);
    body.encoding = Some(0);
    body.class = Some(50);
    plan.insert_sound(Arc::new(body));
    let mut world = SoundWorld::new(world_id(), Arc::new(plan));
    let mut clock = WorldClock::new(30.0);

    let far = [80.0, 0.0, 0.0];
    assert!(starts(&advance_listener_at(&mut world, &mut clock, 1, far)).is_empty());
    let at_limit = advance_listener_at(&mut world, &mut clock, 1, [2.5, 0.0, 0.0]);
    let started = starts_with_voice(&at_limit);
    assert_eq!(started.len(), 1, "{:?}", at_limit.ops);
    let (request, ref voice) = started[0];
    assert!(voice.spatial.spatialized && voice.spatial.gain > 0.0);

    let outside = advance_listener_at(&mut world, &mut clock, 1, [2.51, 0.0, 0.0]);
    assert_eq!(gains_of(&outside, request), vec![(SILENT_DB, 2_000.0, Some(FadeCurve::Linear))]);
    assert!(!cancelled(&outside).contains(&request));

    let quick_return = advance_listener_at(&mut world, &mut clock, 1, [0.5, 0.0, 0.0]);
    assert_eq!(gains_of(&quick_return, request), vec![(0.0, 500.0, Some(FadeCurve::Linear))]);
    assert!(starts(&quick_return).is_empty(), "the same channel fades back in");

    let outside = advance_listener_at(&mut world, &mut clock, 1, far);
    let tail = outside.ops.iter().find_map(|op| match op {
        SoundOp::SetSpatial { request: id, spatial } if *id == request => Some(spatial.gain),
        _ => None,
    }).unwrap();
    assert!(tail > 0.0 && tail < voice.spatial.gain / 10.0, "the moving 3D tail keeps attenuating beyond its admission range");
    let before_end = advance_listener_at(&mut world, &mut clock, 59, far);
    assert!(!cancelled(&before_end).contains(&request));
    assert!(gains_of(&before_end, request).is_empty(), "no repeated fade arm");
    let expired = advance_listener_at(&mut world, &mut clock, 2, far);
    assert!(cancelled(&expired).contains(&request), "{:?}", expired.ops);
    assert!(world.live[&request].retired);
    assert!(starts(&advance_listener_at(&mut world, &mut clock, 1, far)).is_empty());

    let back = advance_listener_at(&mut world, &mut clock, 1, [0.5, 0.0, 0.0]);
    let started = starts_with_voice(&back);
    assert_eq!(started.len(), 1, "{:?}", back.ops);
    assert_ne!(started[0].0, request);
    assert!(started[0].1.spatial.gain > voice.spatial.gain);
    let _ = world.feedback(&[ended(request)]);
    assert!(!world.live.contains_key(&request));
    assert!(world.live.contains_key(&started[0].0), "the old completion cannot retire the replacement");
}

#[test]
fn halo_ce_stereo_end_component_keeps_its_image_and_uses_its_own_range() {
    let game = GameId::HaloCe;
    let mut plan = ranged_plan(game, &[100.0], false, vec![owner(0, [0.0; 3])]);
    let mut body = (*plan.sound("sound\\body0").unwrap()).clone();
    body.encoding = Some(1);
    plan.insert_sound(Arc::new(body));
    let mut end = (*sound_in(game, "sound\\ce_end", 1, None)).clone();
    end.encoding = Some(1);
    end.playback.maximum_distance = Some(5.0);
    plan.insert_sound(Arc::new(end));
    let mut definition = (*plan.looping("sound\\ac_loop").unwrap()).clone();
    definition.tracks[0].out = Some("sound\\ce_end".to_owned());
    plan.insert_looping(Arc::new(definition));

    let mut world = SoundWorld::new(world_id(), Arc::new(plan));
    let mut clock = WorldClock::new(30.0);
    let start = advance_listener_at(&mut world, &mut clock, 1, [3.0, 0.0, 0.0]);
    let (request, ref voice) = starts_with_voice(&start)[0];
    assert!(!voice.spatial.spatialized);
    assert!((voice.spatial.gain - (1.0 - 2.0 / 99.0)).abs() < 1e-6);

    let mut stop = SoundBatch::new(world_id());
    world.drive_loop(0, 0, LoopDrive::Stop(LoopStop::Normal), &mut stop);
    let (generation, seq) = stop.ops.iter().find_map(|op| match op {
        SoundOp::Queue { request: id, generation, pieces, .. } if *id == request => Some((*generation, pieces.first()?.seq)),
        _ => None,
    }).expect("the end joins the body's channel");
    let _ = world.feedback(&[PlaybackFeedback::PieceStarted { request, generation, seq, frame: 0 }]);

    let moved = advance_listener_at(&mut world, &mut clock, 1, [6.0, 0.0, 0.0]);
    assert_eq!(gains_of(&moved, request), vec![(SILENT_DB, 2_000.0, Some(FadeCurve::Linear))]);
    assert!(moved.ops.iter().any(|op| matches!(op, SoundOp::SetSpatial { request: id, spatial } if *id == request && spatial.gain == 0.0)));
    let expired = advance_listener_at(&mut world, &mut clock, 61, [6.0, 0.0, 0.0]);
    assert!(cancelled(&expired).contains(&request));
    assert!(world.live[&request].retired, "a stopping track still owes its completion");
    let _ = world.feedback(&[ended(request)]);
    assert!(!world.live.contains_key(&request));
}

/// In every classic title the voice's sound becomes the queued component's
/// as it starts (Halo 2 Sapien `0x596910`; Ares
/// `sound_set_playing_permutation`; ODST tag_test `0x14033BE50`; Reach Sapien
/// `0x140429550`), so a body after an intro is placed by its own distances.
#[test]
fn a_queued_component_takes_over_its_voices_definition() {
    for game in [GameId::HaloCe, GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach] {
        // The intro's maximum is 50 units, the body's 20.
        let mut world = SoundWorld::new(world_id(), Arc::new(ranged_plan(game, &[20.0], true, vec![owner(0, [2.0, 0.0, 0.0])])));
        let mut clock = WorldClock::for_game(game);
        let start = advance(&mut world, &mut clock, &[], &[]);
        let (request, generation, mut queued) = start.ops.iter().find_map(|op| match op {
            SoundOp::Start { request, generation, pieces, .. } => Some((*request, *generation, pieces.clone())),
            _ => None,
        }).expect("the track starts");
        assert_eq!(queued[0].kind, PieceKind::In, "{game:?}");
        assert_eq!(world.live[&request].sound.path, "sound\\intro", "{game:?}");
        let playing = world.feedback(&[PlaybackFeedback::PieceStarted { request, generation, seq: queued[0].seq, frame: 0 }]);
        assert_eq!(world.live[&request].sound.path, "sound\\intro", "{game:?}: the intro plays");
        for op in playing.ops.iter().chain(&start.ops) {
            if let SoundOp::Queue { request: r, pieces, .. } = op && *r == request {
                queued.extend(pieces.iter().cloned());
            }
        }
        let body = queued.iter().find(|p| p.kind == PieceKind::Loop).expect("the body is queued behind the intro");
        let _ = world.feedback(&[PlaybackFeedback::PieceStarted { request, generation, seq: body.seq, frame: 0 }]);
        let live = &world.live[&request];
        assert_eq!(live.sound.path, "sound\\body0", "{game:?}: the body plays");
        assert_eq!(live.sound.playback.maximum_distance, Some(20.0), "{game:?}");
        assert_eq!(live.pitch_range, Some(usize::from(body.choice.pitch_range)), "{game:?}");
    }
}

#[test]
fn halo_ce_detached_impulse_retires_without_replaying_when_the_listener_returns() {
    let game = GameId::HaloCe;
    let mut plan = SoundPlan::empty(game);
    plan.owners = vec![bare_owner(0, [0.0; 3])];
    plan.insert_sound(sound_in(game, "sound\\ce_impulse", 1, None));
    let mut world = SoundWorld::new(world_id(), Arc::new(plan));
    let mut clock = WorldClock::new(30.0);
    let _ = advance_listener_at(&mut world, &mut clock, 1, [3.0, 0.0, 0.0]);
    let request = world.requests.allocate();
    let role = world.role(world.owners[0].id, ProducerKind::Effect, 0, 0);
    let sound = world.plan.sound("sound\\ce_impulse").unwrap();
    let kind = RequestKind::Impulse { owner: None, marker: None };
    let mut live = LiveRequest::new(kind, role, sound, None, [0.0; 3], false);
    live.started = true;
    world.live.insert(request, live);

    let outside = advance_listener_at(&mut world, &mut clock, 1, [80.0, 0.0, 0.0]);
    assert_eq!(gains_of(&outside, request), vec![(SILENT_DB, 2_000.0, Some(FadeCurve::Linear))]);
    let expired = advance_listener_at(&mut world, &mut clock, 61, [80.0, 0.0, 0.0]);
    assert!(cancelled(&expired).contains(&request));

    let returned = advance_listener_at(&mut world, &mut clock, 1, [3.0, 0.0, 0.0]);
    assert!(gains_of(&returned, request).is_empty());
    assert!(starts(&returned).is_empty());
    assert!(world.live[&request].retired);
    let _ = world.feedback(&[ended(request)]);
    assert!(!world.live.contains_key(&request));
}

#[test]
fn halo_ce_background_detail_has_a_head_relative_squared_range_gate() {
    let game = GameId::HaloCe;
    let mut sound = (*sound_in(game, "sound\\ce_detail", 1, None)).clone();
    sound.playback.maximum_distance = Some(25.0);
    let mut world = SoundWorld::new(world_id(), Arc::new(SoundPlan::empty(game)));
    world.listener.position = [100.0, 200.0, 300.0];
    let place = |position| world.place_traced(&sound, position, &RequestKind::Background, None, None, VoiceHint { detail: true, ..VoiceHint::default() });

    let (inside, audible, _) = place([0.0, 4.0, 0.0]);
    assert!(audible && inside.spatialized);
    assert_eq!(inside.distance, 4.0);
    let (boundary, audible, _) = place([0.0, 5.0, 0.0]);
    assert!(!audible, "relative CE sources require distance squared strictly less than the maximum");
    assert_eq!(boundary.distance, 5.0);
}

/// A background loop's detail takes a point in the world from where the
/// listener is at its start, and stays there, panned and falling off as the
/// listener leaves ([`SoundWorld::background_detail_has_a_point`]). With
/// Reach's `don't apply random spatialization to details` it plays at the
/// listener like the bed, and Halo CE's keeps its offset from the listener's
/// head.
#[test]
fn a_background_detail_stays_in_the_world_where_it_started() {
    use crate::sound::looping_sound_definitions::LoopDetail;
    let start = [100.0, 50.0, 5.0];
    // The detail starts 10 units along x: this is 26 from it.
    let moved = [100.0, 50.0, 29.0];
    for (game, flagged, panned, distance) in [
        (GameId::HaloCe, false, true, 10.0),
        (GameId::Halo2, false, true, 26.0),
        (GameId::Halo3, false, true, 26.0),
        (GameId::Halo3Odst, false, true, 26.0),
        (GameId::HaloReach, false, true, 26.0),
        (GameId::HaloReach, true, false, 0.0),
    ] {
        let play = |maximum: f32| {
            let mut l = (*looping_in(game, "sound\\bed", "sound\\bed_body")).clone();
            l.flags.dont_apply_random_spatialization_to_details = flagged;
            l.details = vec![LoopDetail { name: "d".into(), sound: Some("sound\\det".into()), period_bounds: (0.05, 0.05), distance_bounds: (10.0, 10.0), ..LoopDetail::default() }];
            let mut detail = (*sound_in(game, "sound\\det", 1, None)).clone();
            detail.playback.maximum_distance = Some(maximum);
            let mut p = SoundPlan::empty(game);
            p.insert_sound(sound_in(game, "sound\\bed_body", 1, None));
            p.insert_sound(Arc::new(detail));
            p.insert_looping(Arc::new(l));
            let mut world = SoundWorld::new(world_id(), Arc::new(p));
            let mut clock = WorldClock::new(60.0);
            let _ = advance_listener_at(&mut world, &mut clock, 6, start);
            let mut batch = SoundBatch::new(world_id());
            start_background(&mut world, 0, "sound\\bed", false, &mut batch);
            let started = (0..20).find_map(|_| {
                let batch = advance_listener_at(&mut world, &mut clock, 6, start);
                batch.ops.iter().find_map(|op| match op {
                    SoundOp::Start { request, role, voice, generation, pieces, .. } if role.part & 0x2_0000 != 0 => Some((*request, *generation, pieces[0].seq, voice.spatial)),
                    _ => None,
                })
            });
            (world, clock, started)
        };
        let what = format!("{game:?}, flagged {flagged}");
        let (mut world, mut clock, started) = play(200.0);
        let (request, generation, seq, first) = started.unwrap_or_else(|| panic!("{what}: no detail started"));
        assert_eq!(first.spatialized, panned, "{what}");
        let offset: f32 = if panned { 10.0 } else { 0.0 };
        assert!((first.distance - offset).abs() < 1e-3, "{what}: {}", first.distance);
        let _ = world.feedback(&[PlaybackFeedback::PieceStarted { request, generation, seq, frame: 0 }]);
        let left = advance_listener_at(&mut world, &mut clock, 6, moved);
        let after = left.ops.iter().find_map(|op| match op {
            SoundOp::SetSpatial { request: r, spatial } if *r == request => Some(*spatial),
            _ => None,
        });
        let after = after.unwrap_or_else(|| panic!("{what}: not placed again"));
        assert_eq!(after.spatialized, panned, "{what}");
        assert!((after.distance - distance).abs() < 1e-3, "{what}: {}", after.distance);

        // Halo 2 to ODST: beyond its maximum it fades out like any playing
        // sound, and none starts where the listener could not hear it.
        let fades = matches!(game, GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst);
        let gone = advance_listener_at(&mut world, &mut clock, 6, [100.0, 50.0, 400.0]);
        assert_eq!(gains_of(&gone, request), if fades { vec![(SILENT_DB, 2001.0, Some(FadeCurve::FloorLinear))] } else { Vec::new() }, "{what}");
        if fades {
            assert!(play(5.0).2.is_none(), "{what}: started out of its own range");
        }
    }
}

/// ODST's class gate visits every playing sound (`atlas_tag_test`
/// `0x140335FA0` → `0x140337F00`), the background bed included: one bound to
/// the `inside` acoustics fades out over 2 s where the listener's room is an
/// outside one, returns over 0.5 s to its ambience handle's gain, and is
/// stopped once the fade and that gain together reach −64 dB.
#[test]
fn an_odst_bed_follows_its_classs_acoustics() {
    use crate::sound::sound_environment_definitions::{EnvironmentEntry, EnvironmentPlan};
    use crate::sound::sound_environment_state::gain_to_db;
    use crate::sound::sound_loops_halo3::OdstClassGate;
    let game = GameId::Halo3Odst;
    let mut p = SoundPlan::empty(game);
    p.insert_sound(sound_in(game, "sound\\bed_body", 1, Some(0)));
    p.insert_looping(looping_in(game, "sound\\bed", "sound\\bed_body"));
    let class = SoundClass { odst_gate: OdstClassGate { bind_inside: true, ..OdstClassGate::default() }, ..SoundClass::unlimited(0, "ambient_nature", 1.0, 50.0) };
    p.classes = Arc::new(SoundClasses { game, classes: vec![class], source: String::new(), notes: Vec::new() });
    // One bed at half gain in both clusters; cluster 0's room is an inside
    // one, cluster 1's an outside one.
    let bed = crate::sound::sound_environment_definitions::BackgroundSound { looping: Some("sound\\bed".to_owned()), scales: Some([0.5; 3]), ..palette_row("bed", None, None) };
    let room = |name: &str| EnvironmentEntry { name: name.to_owned(), environment: None, room: None, aux: None, cutoff_distance: 0.0, interpolation_speed: 0.0, ce: None, forced_lowpass: None };
    p.environment = Some(Arc::new(EnvironmentPlan {
        game: Some(game),
        backgrounds: vec![bed],
        environments: vec![room("in"), room("out")],
        clusters: vec![(0, vec![(Some(0), Some(0)), (Some(0), Some(1))])],
        acoustics_types: vec![Some(1), Some(0)],
        ..EnvironmentPlan::default()
    }));
    let mut world = SoundWorld::new(world_id(), Arc::new(p));
    let mut clock = WorldClock::new(60.0);
    let events = StepEvents::default();
    let mut run = |world: &mut SoundWorld, cluster: u16| {
        let listener_cluster = ListenerCluster { bsp_cluster: Some((0, cluster)), resolved: true };
        world.advance(&SoundStep { step: step(&mut clock, 6), listener: ListenerState::default(), listener_teleported: false, listener_cluster, owners: &[], removed: &[], events: &events, weather: None, raining: None, underwater: None, skipped: &[] })
    };
    let bed = starts(&run(&mut world, 0)).first().expect("the bed starts").0;
    // Long enough for the ambience to rise to its half.
    for _ in 0..60 {
        let _ = run(&mut world, 0);
    }
    let gain = world.environment.ambience.handles().map(|(_, _, gain)| gain).next().expect("the bed's handle");
    assert!((gain - 0.5).abs() < 1e-6, "{gain}");
    let half = gain_to_db(gain);

    assert_eq!(gains_of(&run(&mut world, 1), bed), vec![(SILENT_DB, 2001.0, Some(FadeCurve::FloorLinear))]);
    assert_eq!(gains_of(&run(&mut world, 0), bed), vec![(half, 501.0, Some(FadeCurve::FloorLinear))], "back to the handle's gain");
    // The floor is 1,999.7 ms on at half gain, not the fade's 2,001.
    let stopped = (0..25).find(|_| cancelled(&run(&mut world, 1)).contains(&bed));
    assert_eq!(stopped, Some(20));
}

/// Halo 2 fades a running loop voice no listener is within the maximum of
/// out over 2 s and stops it at the −64 dB floor (`halo2_tag_test`
/// `0x42D6A0` → `0x432530(linear, 2.0)`, `0x4342C0` reason 4); one heard
/// again before the floor fades back in over 0.5 s; a stopped track starts
/// a new sound (the body, fading in over 0.5 s) once the listener is in
/// range. The loop's other track, still heard, is untouched. Both fades are
/// the linear mode, whatever the class's loop mode.
///
/// Halo 3 never reaches that fade for a loop's track sound: its tracker
/// (`track_loop_track_sound`, Ares `looping_sound_manager.cpp:1967`) tests
/// `source_really_audible` against the sound's own maximum first, and a
/// failed tracker stops a looping sound at once (`refresh_sounds`
/// `sound_stop`; `sound_loops_halo3::loop_sound_tracked`). The other track
/// is untouched, nothing new is made out of range (`looping_sound_new_sound`
/// → `source_really_audible`), and the track makes a new sound of its body
/// once the listener is back.
#[test]
fn running_loop_voices_beyond_their_range_fade_out_and_stop() {
    {
        let game = GameId::Halo3;
        let mut world = SoundWorld::new(world_id(), Arc::new(ranged_plan(game, &[20.0, 100.0], false, vec![owner(0, [0.0; 3])])));
        let mut clock = WorldClock::new(60.0);
        let started = started_pieces(&advance_heard(&mut world, &mut clock, [5.0, 0.0, 0.0]));
        assert_eq!(started.len(), 2, "both tracks start in range");
        let (near, far) = (started[0].0, started[1].0);
        let out = advance_heard(&mut world, &mut clock, [50.0, 0.0, 0.0]);
        assert!(out.ops.iter().any(|op| matches!(op, SoundOp::Cancel { request, fade_ms } if *request == near && *fade_ms == 0.0)), "the failed tracker stops it at once: {:?}", out.ops);
        assert!(gains_of(&out, near).is_empty(), "no inaudible fade");
        assert!(!out.ops.iter().any(|op| stops(op, far)) && gains_of(&out, far).is_empty(), "the heard track is untouched");
        assert!(recorded(&world, SilenceReason::Retired).iter().any(|d| d.contains("track_loop_track_sound")) || world.snapshot().recent.iter().any(|o| o.detail.contains("track_loop_track_sound")));
        for _ in 0..25 {
            let batch = advance_heard(&mut world, &mut clock, [50.0, 0.0, 0.0]);
            assert!(started_pieces(&batch).is_empty(), "no new sound out of range");
            assert!(!batch.ops.iter().any(|op| stops(op, far)));
        }
        let again = started_pieces(&advance_heard(&mut world, &mut clock, [5.0, 0.0, 0.0]));
        assert_eq!(again.len(), 1);
        assert_ne!(again[0].0, near, "a new request");
        assert!(again[0].1.iter().all(|k| *k == PieceKind::Loop), "{:?}", again[0].1);
    }
    for game in [GameId::Halo2] {
        let mut world = SoundWorld::new(world_id(), Arc::new(ranged_plan(game, &[20.0, 100.0], false, vec![owner(0, [0.0; 3])])));
        let mut clock = WorldClock::new(60.0);
        let first = advance_heard(&mut world, &mut clock, [5.0, 0.0, 0.0]);
        let started = started_pieces(&first);
        assert_eq!(started.len(), 2, "{game:?}: both tracks start in range");
        let (near, far) = (started[0].0, started[1].0);

        // Beyond track 0's 20 units (within track 1's 100).
        let out = advance_heard(&mut world, &mut clock, [50.0, 0.0, 0.0]);
        assert_eq!(gains_of(&out, near), vec![(SILENT_DB, 2001.0, Some(FadeCurve::FloorLinear))], "{game:?}");
        assert!(gains_of(&out, far).is_empty(), "{game:?}: the heard track is untouched");
        // Back before the floor: the fade reverses over 0.5 s.
        let back = advance_heard(&mut world, &mut clock, [5.0, 0.0, 0.0]);
        assert_eq!(gains_of(&back, near), vec![(0.0, 501.0, Some(FadeCurve::FloorLinear))], "{game:?}");
        assert!(!back.ops.iter().any(|op| stops(op, near)), "{game:?}");

        // Out again, and kept out past the floor (2,001 ms: 21 updates).
        let mut stopped = None;
        for i in 0..25 {
            let batch = advance_heard(&mut world, &mut clock, [50.0, 0.0, 0.0]);
            if batch.ops.iter().any(|op| stops(op, near)) {
                stopped = Some(i);
            }
            assert!(started_pieces(&batch).is_empty(), "{game:?}: no new sound out of range");
            assert!(!batch.ops.iter().any(|op| stops(op, far)), "{game:?}");
        }
        assert_eq!(stopped, Some(21), "{game:?}: stopped at the first update at or past the floor (armed at the first update, floor at +2,001 ms)");
        assert!(recorded(&world, SilenceReason::Retired).iter().any(|d| d.contains("−64 dB floor")), "{game:?}");
        assert!(!world.live.contains_key(&near), "{game:?}: the track forgot its voice");

        // In range again: a new sound of the body, fading in over 0.5 s.
        let again = started_pieces(&advance_heard(&mut world, &mut clock, [5.0, 0.0, 0.0]));
        assert_eq!(again.len(), 1, "{game:?}");
        assert_ne!(again[0].0, near, "{game:?}: a new request");
        assert!(again[0].1.iter().all(|k| *k == PieceKind::Loop), "{game:?}: {:?}", again[0].1);
        assert_eq!(again[0].2, crate::sound::looping_sound_manager::LOOP_COMPONENT_FADE_BACK_IN_MS, "{game:?}");
    }
    // ODST's tracker is Halo 3's (`0x14056F8A0`): nothing fades.
    let mut world = SoundWorld::new(world_id(), Arc::new(ranged_plan(GameId::Halo3Odst, &[20.0, 100.0], false, vec![owner(0, [0.0; 3])])));
    let mut clock = WorldClock::new(60.0);
    let near = started_pieces(&advance_heard(&mut world, &mut clock, [5.0, 0.0, 0.0]))[0].0;
    assert!(gains_of(&advance_heard(&mut world, &mut clock, [50.0, 0.0, 0.0]), near).is_empty());
}

/// Halo 2's minimum for the running check is the sound's inner silence
/// distance, else its class's (`0x4E8030`): a listener nearer than it is no
/// candidate, so the voice fades as if out of range. Halo 3 passes zero.
#[test]
fn halo2_inner_silence_distance_takes_the_listener_out_of_candidacy() {
    for (game, fades) in [(GameId::Halo2, true), (GameId::Halo3, false)] {
        let mut p = ranged_plan(game, &[100.0], false, vec![owner(0, [0.0; 3])]);
        let mut body = (*p.sound("sound\\body0").expect("body")).clone();
        body.class = Some(0);
        p.insert_sound(Arc::new(body));
        let mut class = SoundClass::unlimited(0, "ambient", 1.0, 100.0);
        class.inner_silence_distance = 10.0;
        p.classes = Arc::new(SoundClasses { game, classes: vec![class], source: String::new(), notes: Vec::new() });
        let mut world = SoundWorld::new(world_id(), Arc::new(p));
        let mut clock = WorldClock::new(60.0);
        let voice = started_pieces(&advance_heard(&mut world, &mut clock, [50.0, 0.0, 0.0]))[0].0;
        let near = advance_heard(&mut world, &mut clock, [5.0, 0.0, 0.0]);
        assert_eq!(!gains_of(&near, voice).is_empty(), fades, "{game:?}");
    }
}

/// Halo 2's record walk refreshes an object's loop only while a listener
/// is within the loop's maximum (`0x457FB0`, unless the loop is flagged
/// `fake spatialization with distance`); a loop no refresh reached is
/// deleted on the next update (`0x4F2830`) and its voices stop. The record
/// refreshed again continues: a new loop whose track plays its body (no
/// `in`), fading in over 0.5 s. A record never refreshed starts normally
/// when the listener arrives.
#[test]
fn halo2_loops_out_of_their_range_are_not_refreshed_and_expire() {
    let game = GameId::Halo2;
    let mut world = SoundWorld::new(world_id(), Arc::new(ranged_plan(game, &[50.0], true, vec![owner(0, [0.0; 3])])));
    let mut clock = WorldClock::new(60.0);
    let first = started_pieces(&advance_heard(&mut world, &mut clock, [5.0, 0.0, 0.0]));
    assert_eq!(first.len(), 1);
    assert_eq!(first[0].1.first(), Some(&PieceKind::In), "a start plays `in`");
    let voice = first[0].0;

    let gone = advance_heard(&mut world, &mut clock, [80.0, 0.0, 0.0]);
    assert!(gone.ops.iter().any(|op| stops(op, voice)), "the expired loop's voice stops");
    assert!(recorded(&world, SilenceReason::Retired).iter().any(|d| d.contains("0x457FB0")));
    assert_eq!(world.owners[0].out_of_range.get(&0), Some(&true));
    for _ in 0..5 {
        let b = advance_heard(&mut world, &mut clock, [80.0, 0.0, 0.0]);
        assert!(started_pieces(&b).is_empty(), "not refreshed out of range: {:?} {:?}", b.ops, world.snapshot().recent);
    }
    let back = started_pieces(&advance_heard(&mut world, &mut clock, [5.0, 0.0, 0.0]));
    assert_eq!(back.len(), 1);
    assert!(back[0].1.iter().all(|k| *k == PieceKind::Loop), "a continuing refresh plays no `in`: {:?}", back[0].1);
    assert_eq!(back[0].2, crate::sound::looping_sound_manager::LOOP_COMPONENT_FADE_BACK_IN_MS);

    // Never refreshed: it starts normally on arrival.
    let mut world = SoundWorld::new(world_id(), Arc::new(ranged_plan(game, &[50.0], true, vec![owner(0, [0.0; 3])])));
    let mut clock = WorldClock::new(60.0);
    assert!(started_pieces(&advance_heard(&mut world, &mut clock, [80.0, 0.0, 0.0])).is_empty());
    assert_eq!(world.owners[0].out_of_range.get(&0), Some(&false));
    let arrived = started_pieces(&advance_heard(&mut world, &mut clock, [5.0, 0.0, 0.0]));
    assert_eq!(arrived[0].1.first(), Some(&PieceKind::In));

    // `fake spatialization with distance` skips the range gate: the loop
    // stays (its voice is the per-sound check's).
    let mut p = ranged_plan(game, &[50.0], false, vec![owner(0, [0.0; 3])]);
    let mut l = (*p.looping("sound\\ac_loop").expect("loop")).clone();
    l.flags.fake_spatialization_with_distance = true;
    p.insert_looping(Arc::new(l));
    let mut world = SoundWorld::new(world_id(), Arc::new(p));
    let mut clock = WorldClock::new(60.0);
    advance_heard(&mut world, &mut clock, [5.0, 0.0, 0.0]);
    advance_heard(&mut world, &mut clock, [80.0, 0.0, 0.0]);
    assert!(world.owners[0].out_of_range.is_empty());
    assert_eq!(world.owners[0].loops.iter().flatten().filter(|l| !l.stopping).count(), 1);

    // Halo 3 has the same walk gate (`update_potentially_audible_looping_
    // sound`: no refresh without `audible_to_any_listener`, Ares
    // `game_sound.cpp:4208`), and `process_looping_sounds` deletes the
    // unrefreshed loop (`looping_sound_manager.cpp:1126–1133`).
    let mut world = SoundWorld::new(world_id(), Arc::new(ranged_plan(GameId::Halo3, &[50.0], true, vec![owner(0, [0.0; 3])])));
    let mut clock = WorldClock::new(60.0);
    let voice = started_pieces(&advance_heard(&mut world, &mut clock, [5.0, 0.0, 0.0]))[0].0;
    let gone = advance_heard(&mut world, &mut clock, [80.0, 0.0, 0.0]);
    assert!(gone.ops.iter().any(|op| stops(op, voice)), "{:?}", gone.ops);
    assert_eq!(world.owners[0].out_of_range.get(&0), Some(&true));
}

/// A Halo 2 level with two clusters (above and below a slab) and the BSP's
/// cluster distance `path` between them.
fn two_cluster_world(path_code: u8) -> crate::sound::sound_obstruction::ObstructionWorld {
    let mut w = crate::sound::sound_obstruction::tests::world(-0.1, 0.1, 100.0);
    // Codes: 0 → 0, 255 → 256, else (code − 1) / 253 · (hi − lo) + lo.
    w.bsps[0].h2_cluster_distances = Some(crate::sound::sound_obstruction::H2ClusterDistances::Audibility { cluster_count: 2, bounds: (0.0, 253.0), codes: vec![path_code] });
    w.invalidate();
    w
}

/// Halo 2's cluster gates (`0x451950` with the audible-cluster set of
/// `0x44F550`; `0x4F0AE0` inside `0x433370`): an object in a cluster at a
/// cluster distance of 256 or more from the listener's is not refreshed,
/// one below it is; a listener or a source outside every cluster is
/// inaudible; one cluster always passes. Without Halo 2 cluster distances
/// the preview does not test.
#[test]
fn halo2_cluster_gates_follow_the_cluster_distance() {
    let game = GameId::Halo2;
    let below = owner(0, [0.0, 0.0, -5.0]);
    let run = |path_code: Option<u8>, listener: [f32; 3]| {
        let mut p = ranged_plan(game, &[50.0], false, vec![below.clone()]);
        if let Some(code) = path_code {
            p.obstruction = Some(Arc::new(two_cluster_world(code)));
        }
        let mut world = SoundWorld::new(world_id(), Arc::new(p));
        let mut clock = WorldClock::new(60.0);
        let started = started_pieces(&advance_heard(&mut world, &mut clock, listener)).len();
        (started, world)
    };
    // Another cluster at 100: audible; at 256 (code 255): not refreshed.
    assert_eq!(run(Some(101), [0.0, 0.0, 5.0]).0, 1);
    let (started, world) = run(Some(255), [0.0, 0.0, 5.0]);
    assert_eq!(started, 0);
    assert_eq!(world.owners[0].out_of_range.get(&0), Some(&false));
    // The same cluster passes whatever the distances.
    assert_eq!(run(Some(255), [0.0, 0.0, -6.0]).0, 1);
    // No distances: no test.
    assert_eq!(run(None, [0.0, 0.0, 5.0]).0, 1);

    // `0x4F0AE0`'s term: path · (nearest / maximum) < 256.
    assert!(!ClusterGate::Path(255.0).occludes(50.0, 50.0));
    assert!(ClusterGate::Path(300.0).occludes(50.0, 50.0));
    assert!(!ClusterGate::Path(300.0).occludes(40.0, 50.0), "240 < 256");
    assert!(ClusterGate::Path(10.0).occludes(1.0, 0.0), "a zero maximum fails, as the game's division does");
    assert!(ClusterGate::Closed.occludes(0.0, 50.0));
    assert!(!ClusterGate::Open.occludes(1.0e9, 50.0));
}

/// Halo 2's loop source takes its root object's location (`0x44FBC0` →
/// `0x86F580`), the cluster the root's bounding-sphere centre is in
/// (`0x869DB0`, `0x8733E0`), not the owner's origin: a root standing below
/// the slab whose sphere centre is above it is heard from above through a
/// cluster distance of 256, and so is a child of it standing below.
#[test]
fn halo2_loop_sources_take_their_roots_sphere_cluster() {
    use crate::sound::sound_scene::Halo2RootSphere;
    let game = GameId::Halo2;
    let listener = [0.0, 0.0, 5.0];
    let root = owner(0, [0.0, 0.0, -5.0]);
    let sphere = |o: &PlannedOwner| Halo2RootSphere { transform: o.transform, node_zero: None, offset: [0.0, 0.0, 10.0], shift: [0.0; 3], radius: 1.0 };
    let run = |owners: Vec<PlannedOwner>, spheres: Vec<(OwnerLocator, Halo2RootSphere)>| {
        let mut p = ranged_plan(game, &[50.0], false, owners);
        p.obstruction = Some(Arc::new(two_cluster_world(255)));
        p.halo2_root_spheres = spheres.into_iter().collect();
        let mut world = SoundWorld::new(world_id(), Arc::new(p));
        let mut clock = WorldClock::new(60.0);
        started_pieces(&advance_heard(&mut world, &mut clock, listener)).len()
    };
    // Its origin's cluster is 256 from the listener's: not refreshed.
    assert_eq!(run(vec![root.clone()], Vec::new()), 0);
    // Its sphere's centre shares the listener's cluster.
    assert_eq!(run(vec![root.clone()], vec![(root.locator.clone(), sphere(&root))]), 1);
    // A child below takes the root's cluster.
    let parent = PlannedOwner { attachments: Vec::new(), ..root.clone() };
    let child = PlannedOwner { locator: OwnerLocator::Child { parent: Box::new(root.locator), slot: 0 }, level_object: None, ..owner(1, [0.0, 0.0, -6.0]) };
    assert_eq!(run(vec![parent.clone(), child.clone()], Vec::new()), 0);
    assert_eq!(run(vec![parent.clone(), child], vec![(parent.locator.clone(), sphere(&parent))]), 1);
}

/// `halo2_tag_test` `0x869DB0`: a root's connection stays while its sphere
/// centre moves at most 0.1 with the same radius; a larger move
/// reconnects it without the sphere step (the centre's cluster, else the
/// origin's), and a reconnect finding no cluster keeps the old one.
#[test]
fn halo2_roots_reconnect_after_moving_more_than_a_tenth() {
    let w = two_cluster_world(255);
    let c = |cluster: u16| Some(ClusterReference { bsp: 0, cluster });
    let above = [0.0, 0.0, 5.0];
    let update = |previous, centre, radius, origin| RootConnection::update(GameId::Halo2, previous, RootSphere { centre, radius, body: centre, origin }, &w);
    // Created in the slab: the sphere's first leaf, the lower one.
    let created = update(None, [0.0; 3], 0.5, above);
    assert_eq!(created.location, c(1));
    // Within 0.1, the same radius: no reconnect.
    assert_eq!(update(Some(created), [0.0, 0.0, 0.09], 0.5, above), created);
    // A changed radius reconnects in place: no sphere step, so the origin.
    assert_eq!(update(Some(created), [0.0; 3], 0.6, above).location, c(0));
    // Moved below the slab: its centre's cluster.
    let moved = update(Some(created), [0.0, 0.0, -3.0], 0.5, above);
    assert_eq!((moved.sphere.centre, moved.location), ([0.0, 0.0, -3.0], c(1)));
    // Centre and origin both in the slab: the old location stays.
    assert_eq!(update(Some(moved), [0.0; 3], 0.5, [0.0; 3]).location, c(1));
}

/// Halo CE looks a root up again after any move (`haloce_mcc_tag_test`
/// `0x8059F0`): the centre's cluster, else the origin's.
#[test]
fn halo_ce_roots_reconnect_after_any_move() {
    let w = two_cluster_world(255);
    let c = |cluster: u16| Some(ClusterReference { bsp: 0, cluster });
    let update = |previous, centre, origin| RootConnection::update(GameId::HaloCe, previous, RootSphere { centre, radius: 0.5, body: centre, origin }, &w);
    let created = update(None, [0.0; 3], [0.0; 3]);
    assert_eq!(created.location, None, "in the slab, and no sphere step");
    let entered = update(Some(created), [0.0, 0.0, 0.11], [0.0; 3]);
    assert_eq!(entered.location, c(0));
    assert_eq!(update(Some(entered), [0.0, 0.0, 0.09], [0.0, 0.0, -5.0]).location, c(1), "a move of 0.02: the origin's");
    assert_eq!(update(Some(entered), [0.0; 3], [0.0; 3]).location, c(0), "in no cluster: the old one stays");
}

/// Halo 3 to Reach (Ares `object_reconnect_to_map`): a root reconnects once
/// its centre's distance plus its radius's change passes 0.1, by its centre
/// of mass or the point 0.2 above it, never by its origin; a centre of mass
/// outside the attached sphere gives way to the sphere's centre, with no
/// second look.
#[test]
fn gen3_roots_reconnect_by_their_centre_of_mass() {
    let w = two_cluster_world(255);
    let c = |cluster: u16| Some(ClusterReference { bsp: 0, cluster });
    let above = [0.0, 0.0, 5.0];
    for game in [GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach] {
        let update = |previous, centre, radius, body, origin| RootConnection::update(game, previous, RootSphere { centre, radius, body, origin }, &w);
        let low = [0.0, 0.0, -3.0];
        let created = update(None, low, 0.5, low, above);
        assert_eq!(created.location, c(1), "{game:?}");
        assert_eq!(update(Some(created), [0.0, 0.0, -2.95], 0.54, low, above), created, "{game:?}: 0.05 and 0.04 are within 0.1");
        assert_ne!(update(Some(created), [0.0, 0.0, -2.95], 0.56, low, above), created, "{game:?}: 0.05 and 0.06 are not");
        // The slab's middle: 0.2 above it is over the top.
        assert_eq!(update(Some(created), [0.0; 3], 0.5, [0.0; 3], low).location, c(0), "{game:?}: the point above, not the origin");
        // The dynamic light sphere's centre is off the body's.
        assert_eq!(update(Some(created), [0.0, 0.0, -0.3], 0.5, [0.0, 0.0, 0.15], low).location, c(0), "{game:?}: the body, inside the sphere");
        assert_eq!(update(Some(created), [0.0, 0.0, 3.0], 0.5, low, low).location, c(0), "{game:?}: the sphere, clear of the body");
        assert_eq!(update(Some(created), [0.0; 3], 0.5, above, above).location, c(1), "{game:?}: the sphere's centre is in no cluster, so the old one stays");
    }
}

/// Every classic title locates an attached loop's source, and an object
/// impulse's, by the cluster of the object's ultimate parent, while the
/// sound plays from its own point ([`SoundWorld::attachment_cluster`],
/// [`SoundWorld::impulse_location`]). An effect's loop is located by its own
/// point.
#[test]
fn every_classic_titles_object_sounds_are_located_by_their_root() {
    use crate::sound::sound_scene::Halo2RootSphere;
    let cluster = |cluster| Some(ClusterReference { bsp: 0, cluster });
    let below = [0.0, 0.0, -6.0];
    for game in [GameId::HaloCe, GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach] {
        // The root's origin and its child are below the slab, the centre of
        // the root's sphere above it with the listener.
        let root = bare_owner(0, [0.0, 0.0, -5.0]);
        let child = PlannedOwner { locator: OwnerLocator::Child { parent: Box::new(root.locator.clone()), slot: 0 }, level_object: None, ..owner(1, below) };
        let sphere = Halo2RootSphere { transform: root.transform, node_zero: None, offset: [0.0, 0.0, 10.0], shift: [0.0; 3], radius: 1.0 };
        let mut p = ranged_plan(game, &[50.0], false, vec![root.clone(), child]);
        p.obstruction = Some(Arc::new(two_cluster_world(0)));
        p.halo2_root_spheres = [(root.locator, sphere)].into_iter().collect();
        let mut world = SoundWorld::new(world_id(), Arc::new(p));
        let mut clock = WorldClock::new(60.0);
        advance_heard(&mut world, &mut clock, [0.0, 0.0, 5.0]);

        let attached = RequestKind::Loop { owner: 1, slot: 0 };
        let tracked = RequestKind::Impulse { owner: Some(1), marker: None };
        assert_eq!(world.loop_source_cluster(&world.owners[1], world.owners[1].loops[0].as_ref().expect("the child's loop")), cluster(0), "{game:?}: a loop");
        for (what, kind) in [("a loop's sounds", &attached), ("a tracked one-shot", &tracked)] {
            assert_eq!(world.fixed_source(kind, below), FixedSource { position: below, location: cluster(0) }, "{game:?}: {what}");
        }
        assert_eq!(world.fixed_source(&RequestKind::Impulse { owner: None, marker: None }, below).location, cluster(1), "{game:?}: a one-shot on no object");

        world.owners[1].loops[0].as_mut().expect("the child's loop").producer = ProducerKind::Effect;
        assert_eq!(world.loop_source_cluster(&world.owners[1], world.owners[1].loops[0].as_ref().expect("the child's loop")), cluster(1), "{game:?}: an effect's loop");
        assert_eq!(world.fixed_source(&attached, below).location, cluster(1), "{game:?}: an effect's sounds");
    }
}

/// Halo 3 to Reach: a door machine's own impulse plays from the cluster
/// next to its portal on the listener's side
/// ([`crate::sound::sound_obstruction::ObstructionWorld::door_source_cluster`]),
/// another object's from its root's.
#[test]
fn gen3_door_impulses_play_from_the_listeners_side() {
    use crate::sound::sound_obstruction::{DoorDevice, DoorOccluder};
    use crate::sound::sound_scene::Halo2RootSphere;
    let side = |cluster| ClusterReference { bsp: 0, cluster };
    let at = [0.0, 0.0, -5.0];
    for game in [GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach] {
        let mut door = bare_owner(0, at);
        door.kind = Some(ObjectType::Machine.into());
        let ordinary = bare_owner(1, at);
        let mut geometry = two_cluster_world(0);
        geometry.doors = vec![DoorOccluder { bsp: 0, game_portal: 3, sides: [vec![side(0)], vec![side(1)]], candidates: Vec::new(), near_clusters: Some([side(0), side(1)]) }];
        geometry.devices = vec![DoorDevice { unique_id: 1, created: door.level_object, bsp: 0, game_portals: 3..4, occlusion_bounds: (0.0, 1.0) }];
        let mut p = SoundPlan::empty(game);
        p.obstruction = Some(Arc::new(geometry));
        p.halo2_root_spheres = [&door, &ordinary].map(|o| (o.locator.clone(), Halo2RootSphere { transform: o.transform, node_zero: None, offset: [0.0; 3], shift: [0.0; 3], radius: 1.0 })).into_iter().collect();
        p.owners = vec![door, ordinary];
        let mut world = SoundWorld::new(world_id(), Arc::new(p));
        let mut clock = WorldClock::new(60.0);
        advance_heard(&mut world, &mut clock, [0.0, 0.0, 5.0]);
        assert_eq!(world.impulse_location(&world.owners[0], at), Some(Some(side(0))), "{game:?}: the door, heard from above");
        assert_eq!(world.impulse_location(&world.owners[1], at), Some(Some(side(1))), "{game:?}: another object");
        advance_heard(&mut world, &mut clock, at);
        assert_eq!(world.impulse_location(&world.owners[0], at), Some(Some(side(1))), "{game:?}: the door, heard from below");
    }
}

/// A combined (`combine all 3d playback`) loop's new track sound is tested
/// from each refreshing instance's own source (`0x4F3B30` copies the
/// refreshing instance's source before it walks the tracks and calls
/// `0x4F2010`): a track starts while any instance is within its sound's
/// maximum and not while none is, though the shared loop is refreshed.
#[test]
fn halo2_combined_track_sounds_are_gated_on_every_instance_source() {
    let game = GameId::Halo2;
    let make = || {
        let mut p = ranged_plan(game, &[20.0, 100.0], false, vec![owner(0, [0.0; 3]), owner(1, [60.0, 0.0, 0.0])]);
        let mut l = (*p.looping("sound\\ac_loop").expect("loop")).clone();
        l.flags.combine_all_3d_playback = true;
        p.insert_looping(Arc::new(l));
        SoundWorld::new(world_id(), Arc::new(p))
    };
    // Track starts over a few updates (a track refused before the member
    // joined tries again at the next one).
    let track_starts = |world: &mut SoundWorld, at: [f32; 3]| -> usize {
        let mut clock = WorldClock::new(60.0);
        (0..4).map(|_| started_pieces(&advance_heard(world, &mut clock, at)).len()).sum()
    };
    // Owner 0 is 70 from the listener, owner 1 10: both
    // tracks start.
    let mut world = make();
    assert_eq!(track_starts(&mut world, [70.0, 0.0, 0.0]), 2);
    // Both records are refreshed; the loop's host is the walk's last
    // (owner 1, the higher pool index: `0x451950` pool order).
    assert!(world.owners[1].loops.iter().flatten().any(|l| l.combined == Combined::Host));
    // Member 90 away, host 150: the shared loop is refreshed (the member is
    // within the loop's 100) and track 1 starts; no source is within
    // track 0's 20, so it does not.
    let mut world = make();
    assert_eq!(track_starts(&mut world, [150.0, 0.0, 0.0]), 1);
    assert!(world.owners.iter().all(|o| o.out_of_range.is_empty()), "the shared loop is refreshed through its member");
}

// ---- Halo 4 / H2AMP object impulse placement (sound_combiners) ----

/// A standalone root of `root_kind` with a child of `child_kind` under it,
/// and a placed object of `placed_kind` apart from both.
fn impulse_world(game: GameId, root_kind: ObjectType, child_kind: ObjectType, placed_kind: ObjectType) -> SoundWorld {
    use crate::sound::sound_definitions::SoundEvents;
    let mut p = SoundPlan::empty(game);
    let mut root = bare_owner(0, [1.0, 2.0, 3.0]);
    root.locator = OwnerLocator::Standalone { path: "objects\\root\\root".to_owned() };
    root.level_object = None;
    root.kind = Some(ObjectTypeKey::from(root_kind));
    let mut child = bare_owner(1, [1.0, 2.0, 3.0]);
    child.locator = OwnerLocator::Child { parent: Box::new(root.locator.clone()), slot: 0 };
    child.level_object = None;
    child.kind = Some(ObjectTypeKey::from(child_kind));
    let mut placed = bare_owner(2, [10.0, 0.0, 0.0]);
    placed.kind = Some(ObjectTypeKey::from(placed_kind));
    p.owners = vec![root, child, placed];
    let mut plain = SoundDefinition::empty("sound\\plain", game);
    plain.events = SoundEvents { event: Some("play_plain".into()), max_radius: 20.0, ..SoundEvents::default() };
    p.insert_sound(Arc::new(plain));
    let mut ignoring = SoundDefinition::empty("sound\\ignoring", game);
    ignoring.events = SoundEvents { event: Some("play_ignoring".into()), max_radius: 20.0, ..SoundEvents::default() };
    ignoring.flags.ignore_node_transform = true;
    p.insert_sound(Arc::new(ignoring));
    let mut world = SoundWorld::new(world_id(), Arc::new(p));
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    world
}

fn with_first_person(world: &mut SoundWorld, on: bool) {
    let mut settings = world.settings().clone();
    settings.first_person = on;
    world.set_settings(settings);
}

fn with_player_controlled(world: &mut SoundWorld, on: bool) {
    let mut settings = world.settings().clone();
    settings.player_controlled = on;
    world.set_settings(settings);
}

/// H4 `0x140204BC0(object, 1)` / H2AMP `0x140200800`: under the "Player
/// controlled" toggle the root biped (the local player's unit) and the
/// weapon under it answer 1 (`0x140E464D0` either way round), a placed
/// object 0; a combiner's pick is always 0; the "First person" camera
/// alone makes nothing related to a player's unit.
#[test]
fn object_impulse_first_person_follows_the_playerness_query() {
    for game in [GameId::Halo4, GameId::Halo2Amp] {
        let mut world = impulse_world(game, ObjectType::Biped, ObjectType::Weapon, ObjectType::Biped);
        with_player_controlled(&mut world, true);
        assert!(world.impulse_first_person_of(0, false), "{game:?}: the root");
        assert!(world.impulse_first_person_of(1, false), "{game:?}: a child of the root");
        assert!(!world.impulse_first_person_of(2, false), "{game:?}: a placed object");
        assert!(!world.impulse_first_person_of(0, true), "{game:?}: a combiner's pick");
        with_player_controlled(&mut world, false);
        with_first_person(&mut world, true);
        assert!((0..3).all(|i| !world.impulse_first_person_of(i, false)), "{game:?}: the camera is no player");
    }
}

/// A root vehicle under "Player controlled" stands for a driver seated in
/// it: the driver's only kin among the owners is the vehicle (its
/// ancestor), so a scenery child of the vehicle is not related to the
/// player's unit (`0x140E464D0` either way round), and a root scenery is
/// no unit and so no player.
#[test]
fn a_driven_vehicles_children_are_not_the_drivers_kin() {
    for game in [GameId::Halo4, GameId::Halo2Amp] {
        let mut world = impulse_world(game, ObjectType::Vehicle, ObjectType::Scenery, ObjectType::Biped);
        with_player_controlled(&mut world, true);
        assert!(world.related_to_local_player_unit(0), "{game:?}: the vehicle is the driver's ancestor");
        assert!(!world.related_to_local_player_unit(1), "{game:?}: the driver's sibling");
        assert!(!world.impulse_first_person_of(1, false), "{game:?}");
        assert!(!world.related_to_local_player_unit(2), "{game:?}");
        let mut scenery = impulse_world(game, ObjectType::Scenery, ObjectType::Scenery, ObjectType::Biped);
        with_player_controlled(&mut scenery, true);
        assert!((0..3).all(|i| !scenery.related_to_local_player_unit(i)), "{game:?}: no unit, no player");
    }
}

/// A vehicle answers only through its vehicle parent's seat query (H4
/// `0x140F20770` `isPlayerInVehicle`): the root vehicle itself is 0 for an
/// impulse, a turret vehicle under it 1 while a local player sits in the
/// root (the "player controlled" override), whatever the camera; the
/// first-person view alone seats nobody.
#[test]
fn a_vehicles_impulse_asks_its_vehicle_parent() {
    for game in [GameId::Halo4, GameId::Halo2Amp] {
        let mut world = impulse_world(game, ObjectType::Vehicle, ObjectType::Vehicle, ObjectType::Vehicle);
        with_first_person(&mut world, true);
        assert!(!world.impulse_first_person_of(1, false), "{game:?}: the first-person view seats no player");
        let mut settings = world.settings().clone();
        settings.player_controlled = true;
        world.set_settings(settings);
        assert!(!world.impulse_first_person_of(0, false), "{game:?}: no vehicle parent");
        assert!(world.impulse_first_person_of(1, false), "{game:?}: a local player sits in the parent vehicle");
        assert!(!world.impulse_first_person_of(2, false), "{game:?}");
        assert!(!world.impulse_first_person_of(1, true), "{game:?}: a combiner's pick");
        with_first_person(&mut world, false);
        assert!(world.impulse_first_person_of(1, false), "{game:?}: the seat query reads no camera");
        assert!(world.local_player_seated_in(0) && !world.local_player_seated_in(2), "{game:?}");
        // The turret is its root's model variant child, so it has
        // `_object_created_with_parent_bit` (H4 `0x140E489A7`): the walk
        // climbs from it to the root vehicle, where the driver sits.
        assert!(world.local_player_seated_in(1), "{game:?}: the linked turret climbs to the driven root");
    }
}

/// The emitter of every type (H4 `0x140203EA0`'s allocations;
/// `sound_combiners::object_has_emitter`): the player-driven root vehicle
/// has one (anybody seated), a placed empty one none; a living biped one;
/// a weapon only while readied (the preview's first-person standalone
/// weapon); equipment, scenery and the rest never.
#[test]
fn every_owner_answers_whether_it_has_an_emitter() {
    for game in [GameId::Halo4, GameId::Halo2Amp] {
        let mut vehicles = impulse_world(game, ObjectType::Vehicle, ObjectType::Vehicle, ObjectType::Vehicle);
        assert_eq!(vehicles.owner_has_emitter(0), Some(false), "{game:?}: nobody drives the root");
        assert_eq!(vehicles.owner_has_emitter(1), Some(false), "{game:?}: nobody in the turret nor the root");
        with_player_controlled(&mut vehicles, true);
        assert_eq!(vehicles.owner_has_emitter(0), Some(true), "{game:?}: the player drives the root");
        assert_eq!(vehicles.owner_has_emitter(1), Some(true), "{game:?}: the turret's walk climbs to the root's driver");
        assert_eq!(vehicles.owner_has_emitter(2), Some(false), "{game:?}: an empty placed vehicle");
        let mut weapons = impulse_world(game, ObjectType::Weapon, ObjectType::Weapon, ObjectType::Biped);
        assert_eq!(weapons.owner_has_emitter(0), Some(false), "{game:?}: a weapon lying in the world");
        with_first_person(&mut weapons, true);
        assert_eq!(weapons.owner_has_emitter(0), Some(true), "{game:?}: the first-person weapon is held readied");
        assert_eq!(weapons.owner_has_emitter(1), Some(false), "{game:?}: a variant child is not readied");
        assert_eq!(weapons.owner_has_emitter(2), Some(true), "{game:?}: a living biped");
        for kind in [ObjectType::Equipment, ObjectType::Scenery, ObjectType::Crate, ObjectType::Machine, ObjectType::Giant] {
            let world = impulse_world(game, kind, kind, kind);
            assert!((0..3).all(|i| world.owner_has_emitter(i) == Some(false)), "{game:?}: {kind:?}");
        }
    }
}

/// `weapon_ready` (H4 `0x140EA8880`, H2AMP `0x140EA72E0`) readies only the
/// weapon in a unit's hands (its callers `0x140F444B0` and `0x140F189B0`):
/// a weapon the host names as held by a present unit has an emitter; one
/// held by a non-unit, or no longer held, has none; a variant child weapon
/// none; the standalone weapon only under its first-person view (the
/// preview's stand-in for the local player's readied weapon).
#[test]
fn a_weapon_in_a_units_hands_has_an_emitter() {
    for game in [GameId::Halo4, GameId::Halo2Amp] {
        // 0 a root biped; 1 its variant child weapon; 2 a placed weapon.
        let mut world = impulse_world(game, ObjectType::Biped, ObjectType::Weapon, ObjectType::Weapon);
        assert_eq!(world.owner_has_emitter(1), Some(false), "{game:?}: a variant child is not readied");
        assert_eq!(world.owner_has_emitter(2), Some(false), "{game:?}: a weapon lying in the world");
        world.set_weapon_holder(&OwnerRef::LevelObject(2), Some(OwnerRef::Root));
        assert_eq!(world.owner_has_emitter(2), Some(true), "{game:?}: held readied by the root biped");
        world.set_weapon_holder(&OwnerRef::LevelObject(2), None);
        assert_eq!(world.owner_has_emitter(2), Some(false), "{game:?}: put away");
        // A holder that is no unit readies nothing.
        let mut scenery = impulse_world(game, ObjectType::Scenery, ObjectType::Weapon, ObjectType::Weapon);
        scenery.set_weapon_holder(&OwnerRef::LevelObject(2), Some(OwnerRef::Root));
        assert_eq!(scenery.owner_has_emitter(2), Some(false), "{game:?}: a scenery holds no weapon readied");
        // A holder that is not an owner readies nothing either.
        scenery.set_weapon_holder(&OwnerRef::LevelObject(2), Some(OwnerRef::LevelObject(9)));
        assert_eq!(scenery.owner_has_emitter(2), Some(false), "{game:?}: an absent holder");
        // The standalone weapon: lying in the world, unless seen first person.
        let mut standalone = impulse_world(game, ObjectType::Weapon, ObjectType::Weapon, ObjectType::Biped);
        assert_eq!(standalone.owner_has_emitter(0), Some(false), "{game:?}: a dropped weapon");
        with_first_person(&mut standalone, true);
        assert_eq!(standalone.owner_has_emitter(0), Some(true), "{game:?}: the first-person view stands for the player's readied weapon");
    }
}

/// A dual wielder's left-hand weapon is readied as its right-hand one:
/// H2AMP's unit readying `0x140F44130` calls `weapon_ready` `0x140EA72E0`
/// (at `0x140F44614`) for whichever hand it readies (Ares
/// `unit_action_weapon_ready`, `primary_weapon` false for the secondary),
/// so a held secondary (`HeldHand::Secondary`) its unit holds has an
/// emitter, and loses it when put away.
#[test]
fn a_dual_wielded_left_hand_weapon_has_an_emitter() {
    use crate::sound::sound_scene::HeldHand;
    // 0 a root biped; 1 its left-hand weapon; 2 its right-hand weapon.
    let mut world = impulse_world(GameId::Halo2Amp, ObjectType::Biped, ObjectType::Weapon, ObjectType::Weapon);
    world.owners[1].planned.held = Some(HeldHand::Secondary);
    world.owners[2].planned.held = Some(HeldHand::Primary);
    assert_eq!(world.owner_has_emitter(1), Some(false), "not readied until its holder is named");
    let left = OwnerRef::Locator(world.owners[1].planned.locator.clone());
    world.set_weapon_holder(&left, Some(OwnerRef::Root));
    world.set_weapon_holder(&OwnerRef::LevelObject(2), Some(OwnerRef::Root));
    assert_eq!(world.owner_has_emitter(1), Some(true), "the left hand's weapon is readied");
    assert_eq!(world.owner_has_emitter(2), Some(true), "the right hand's weapon is readied");
    world.set_weapon_holder(&left, None);
    assert_eq!(world.owner_has_emitter(1), Some(false), "put away");
    assert_eq!(world.owner_has_emitter(2), Some(true), "the other hand keeps its own");
}

/// The seat walk's link bit is `_object_created_with_parent_bit` (H4 flag
/// dump `0x1406AFE20`; set by object creation for a model variant child,
/// `0x140E489A7`): every present child owner carries it, no root or placed
/// owner does; so a turret under a placed (undriven) vehicle finds nobody,
/// and under the driven root it finds the driver.
#[test]
fn the_seat_link_is_the_created_with_parent_bit() {
    for game in [GameId::Halo4, GameId::Halo2Amp] {
        let mut world = impulse_world(game, ObjectType::Vehicle, ObjectType::Vehicle, ObjectType::Vehicle);
        let nodes = world.seat_nodes();
        assert!(!nodes[0].seat_link && nodes[1].seat_link && !nodes[2].seat_link, "{game:?}: {nodes:?}");
        assert!(nodes.iter().all(|n| !n.has_actor && !n.top_level_for_aoe_damage), "{game:?}: no AI; no owner's unit definition has `top level for AOE damage`");
        assert_eq!(nodes[1].parent, Some(0), "{game:?}");
        assert_eq!(nodes.len(), 3, "{game:?}: nobody drives");
        with_player_controlled(&mut world, true);
        let nodes = world.seat_nodes();
        assert_eq!(nodes.len(), 4, "{game:?}: the driver the toggle stands for");
        assert!(nodes[3].has_player && nodes[3].local_player && nodes[3].parent == Some(0) && !nodes[3].seat_link, "{game:?}");
        let turret = world.seat_query(1);
        assert!(turret.anybody && turret.player, "{game:?}: the turret climbs to the driven root");
    }
}

/// `top level for AOE damage` on the climbing unit's own definition stops
/// the seat walk's climb (H4 `0x140E6B550`, flags read at `0x140E6B584`;
/// `sound_combiners` module note): the plan carries it per owner
/// (`PlannedOwner::top_level_for_aoe_damage`), so a turret variant child
/// whose unit has it no longer climbs to the driven root and finds nobody.
#[test]
fn a_top_level_for_aoe_damage_unit_stops_the_seat_climb() {
    for game in [GameId::Halo4, GameId::Halo2Amp] {
        let mut world = impulse_world(game, ObjectType::Vehicle, ObjectType::Vehicle, ObjectType::Vehicle);
        with_player_controlled(&mut world, true);
        assert!(world.seat_query(1).anybody, "{game:?}: without the flag the turret climbs to the driven root");
        world.owners[1].planned.top_level_for_aoe_damage = true;
        let nodes = world.seat_nodes();
        assert!(nodes[1].top_level_for_aoe_damage && !nodes[0].top_level_for_aoe_damage, "{game:?}: {nodes:?}");
        let turret = world.seat_query(1);
        assert!(!turret.anybody && !turret.player, "{game:?}: the climb stops at the turret, which seats nobody");
        // The root's own query is unchanged: its driver is its child.
        assert!(world.seat_query(0).anybody, "{game:?}: the driven root");
    }
}

/// A held weapon (`PlannedOwner::held`) is a child owner the unit's
/// inventory made and attached, not a model variant child, so it lacks
/// `_object_created_with_parent_bit` (`0x140E489A7` sets it only for
/// `_object_source_parent`): no seat link.
#[test]
fn a_held_weapon_has_no_seat_link() {
    let mut world = impulse_world(GameId::Halo4, ObjectType::Biped, ObjectType::Weapon, ObjectType::Vehicle);
    assert!(world.seat_nodes()[1].seat_link, "a variant child weapon carries the bit");
    world.owners[1].planned.held = Some(crate::sound::sound_scene::HeldHand::Primary);
    assert!(!world.seat_nodes()[1].seat_link, "a held weapon does not");
    assert_eq!(world.seat_nodes()[1].parent, Some(0), "it still hangs under its unit");
}

/// The placement (H4 `0x14020D140` → `0x1402036D0`): location bit 0 with
/// the sweetener producers' point keeps the post at the world origin; a
/// combiner is located by entry 0, not by the posted sound; a biped's point
/// is raised by 0.4; a marker-relative producer with the bit is recorded
/// and stays on its marker; other titles take the default.
#[test]
fn object_impulse_placement_follows_the_location_and_slot_zero() {
    let mut world = impulse_world(GameId::Halo4, ObjectType::Biped, ObjectType::Weapon, ObjectType::Vehicle);
    let role = world.role(world.owners[2].id, ProducerKind::Unit, crate::sound::sound_object_sweeteners::SWEETENER_ROLE_BASE, 0);
    let plain = world.sound_for("sound\\plain").expect("plain");
    let ignoring = world.sound_for("sound\\ignoring").expect("ignoring");
    let sweetener = ObjectImpulse { combiner: false, origin_point: true, entry_world_point: false };
    // A vehicle's plain sound: on its owner, no raise; first-person 0.
    assert_eq!(world.object_impulse_placement(2, &plain, sweetener, role), ImpulsePlacement { world_point: None, raise: [0.0; 3], first_person: Some(false) });
    // `ignore node transform` on the posted sound: the world origin.
    assert_eq!(world.object_impulse_placement(2, &ignoring, sweetener, role).world_point, Some([0.0; 3]));
    // A combiner: entry 0 decides, whatever the posted sound says.
    let combiner = ObjectImpulse { combiner: true, origin_point: true, entry_world_point: false };
    assert_eq!(world.object_impulse_placement(2, &ignoring, combiner, role).world_point, None);
    let located = ObjectImpulse { entry_world_point: true, ..combiner };
    assert_eq!(world.object_impulse_placement(2, &plain, located, role).world_point, Some([0.0; 3]));
    // A biped: raised by 0.4 along +z.
    assert_eq!(world.object_impulse_placement(0, &plain, sweetener, role).raise, [0.0, 0.0, 0.4]);
    // A cue's marker point with the bit: recorded, left on the marker.
    let cue = ObjectImpulse { origin_point: false, ..sweetener };
    assert_eq!(world.object_impulse_placement(2, &ignoring, cue, role).world_point, None);
    assert!(recorded(&world, SilenceReason::UnsupportedVersion).iter().any(|d| d.contains("node-local point")));
    // Reach: not this impulse.
    let mut reach = impulse_world(GameId::HaloReach, ObjectType::Biped, ObjectType::Weapon, ObjectType::Vehicle);
    let reach_role = reach.role(reach.owners[0].id, ProducerKind::Unit, 0, 0);
    let reach_sound = Arc::new(SoundDefinition::empty("sound\\plain", GameId::HaloReach));
    assert_eq!(reach.object_impulse_placement(0, &reach_sound, sweetener, reach_role), ImpulsePlacement::default());
}

/// H4 `0x140F2BE40` / H2AMP `0x140F2B350`: a device's sound is an object
/// impulse with marker `NONE` and the point `(0, 0, 0)` whatever its
/// emitter: an `ignore node transform` sound stays at the world origin, a
/// plain one on the device with the impulse's first-person bit; other
/// titles keep the plain post.
#[test]
fn device_sounds_are_object_impulses_at_the_origin_point() {
    assert_eq!(device_object_impulse(GameId::Halo4), Some(ObjectImpulse { combiner: false, origin_point: true, entry_world_point: false }));
    assert_eq!(device_object_impulse(GameId::Halo2Amp), device_object_impulse(GameId::Halo4));
    assert_eq!(device_object_impulse(GameId::HaloReach), None);
    let mut world = impulse_world(GameId::Halo4, ObjectType::Biped, ObjectType::Weapon, ObjectType::Machine);
    let mut batch = SoundBatch::new(world.id);
    let at = TickTime::at(Tick(6));
    let role = |world: &mut SoundWorld, ordinal: u32| world.role(world.owners[2].id, ProducerKind::Device, ordinal, 0);
    let plain_role = role(&mut world, 1);
    world.device_impulse(2, "sound\\plain", at, plain_role, &mut batch);
    let ignoring_role = role(&mut world, 0);
    world.device_impulse(2, "sound\\ignoring", at, ignoring_role, &mut batch);
    let on_device = world.live.values().find(|l| l.role == plain_role).expect("posted");
    assert_eq!((on_device.position, on_device.first_person, on_device.impulse_raise), ([10.0, 0.0, 0.0], Some(false), [0.0; 3]));
    let detached = world.live.values().find(|l| l.role == ignoring_role).expect("posted");
    assert!(matches!(detached.kind, RequestKind::Impulse { owner: None, .. }));
    assert_eq!(detached.position, [0.0; 3]);
}

/// `event_generate_part` (H4 `0x14037A7B0`, H2AMP `0x140377950`): a
/// one-shot part on an object without an emitter takes the object impulse
/// (marker point, not the origin): a vehicle nobody drives, a weapon that
/// is not readied, any other type; on an emitter, in world space, or
/// outside H4 / H2AMP it does not.
#[test]
fn effect_parts_take_the_object_impulse_only_without_an_emitter() {
    for game in [GameId::Halo4, GameId::Halo2Amp] {
        let world = impulse_world(game, ObjectType::Biped, ObjectType::Weapon, ObjectType::Vehicle);
        let marker = Some(ObjectImpulse { combiner: false, origin_point: false, entry_world_point: false });
        assert_eq!(world.effect_part_object_impulse(2, false), marker, "{game:?}: a vehicle with no player has no emitter");
        assert_eq!(world.effect_part_object_impulse(2, true), None, "{game:?}: a world-space part");
        assert_eq!(world.effect_part_object_impulse(0, false), None, "{game:?}: a living biped's emitter");
        assert_eq!(world.effect_part_object_impulse(1, false), marker, "{game:?}: a weapon that is not readied has no emitter");
        let scenery = impulse_world(game, ObjectType::Scenery, ObjectType::Equipment, ObjectType::Crate);
        assert!((0..3).all(|i| scenery.effect_part_object_impulse(i, false) == marker), "{game:?}: no other type has an emitter");
    }
    let reach = impulse_world(GameId::HaloReach, ObjectType::Biped, ObjectType::Weapon, ObjectType::Vehicle);
    assert_eq!(reach.effect_part_object_impulse(2, false), None);
}

/// The post itself: a biped's object impulse is placed 0.4 above its
/// point and carries its first-person bit; a world-origin post is detached
/// at the origin (raised on a biped); an impulse with no object-impulse
/// producer keeps the owner's point.
#[test]
fn object_impulse_posts_are_placed_by_their_placement() {
    let mut world = impulse_world(GameId::Halo4, ObjectType::Biped, ObjectType::Weapon, ObjectType::Vehicle);
    let mut batch = SoundBatch::new(world.id);
    let at = TickTime::at(Tick(6));
    let sweetener = ObjectImpulse { combiner: false, origin_point: true, entry_world_point: false };
    let post = |world: &mut SoundWorld, index: usize, path: &str, ordinal: u32, object_impulse: Option<ObjectImpulse>, batch: &mut SoundBatch| {
        let role = world.role(world.owners[index].id, ProducerKind::Unit, crate::sound::sound_object_sweeteners::SWEETENER_ROLE_BASE + ordinal, 0);
        world.impulse_from(index, path, None, at, role, 0.0, ImpulseSource { object_impulse, ..ImpulseSource::default() }, batch).expect("posted")
    };
    let raised = post(&mut world, 0, "sound\\plain", 0, Some(sweetener), &mut batch);
    let live = &world.live[&raised];
    assert_eq!(live.position, [1.0, 2.0, 3.4]);
    assert_eq!(live.impulse_raise, [0.0, 0.0, 0.4]);
    assert_eq!(live.first_person, Some(false));
    let origin = post(&mut world, 0, "sound\\ignoring", 1, Some(sweetener), &mut batch);
    let live = &world.live[&origin];
    assert!(matches!(live.kind, RequestKind::Impulse { owner: None, .. }));
    assert_eq!(live.position, [0.0, 0.0, 0.4]);
    let vehicle = post(&mut world, 2, "sound\\ignoring", 2, Some(sweetener), &mut batch);
    assert_eq!(world.live[&vehicle].position, [0.0; 3]);
    let plain = post(&mut world, 0, "sound\\plain", 3, None, &mut batch);
    let live = &world.live[&plain];
    assert_eq!((live.position, live.impulse_raise, live.first_person), ([1.0, 2.0, 3.0], [0.0; 3], None));
    // The post's own voice was placed at the raised point.
    let voice_at = batch.ops.iter().find_map(|op| if let SoundOp::PostEvent { request, voice, .. } = op { (*request == raised).then_some(voice.spatial.distance) } else { None });
    assert!(voice_at.is_some(), "{:?}", batch.ops);
}

// ---- Effects outliving their removed owner ----

/// Halo 3 (`effect_handle_deleted_object` 0x1802FDAF0, `effect_update_time`
/// 0x180309870; ODST and Reach the same): the update after the owner's
/// removal runs the effect's events once more, at its frozen world
/// location. Those onsets name the removed owner: they play there, in
/// world space, and the run's end finds it too; nothing is refused as
/// `InvalidOwner`. Halo 2 (`0x86E010` → `0x514920`) stops the effect with
/// its object: an onset after names no owner.
#[test]
fn a_removed_owners_last_update_onsets_play_where_it_was() {
    for (game, plays) in [(GameId::Halo3, true), (GameId::Halo3Odst, true), (GameId::HaloReach, true), (GameId::Halo2, false)] {
        let plan = effect_plan(game, vec![effect_part("fx\\a", 1, 0, "sound\\fx_body", false)], vec![bare_owner(0, [5.0, 0.0, 0.0])], Vec::new());
        let mut world = SoundWorld::new(world_id(), plan);
        let mut clock = WorldClock::new(60.0);
        advance(&mut world, &mut clock, &[], &[]);
        // Run 7 reaches the owner (event 0 has no part).
        let before = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, entered("fx\\a", 0, 7))]);
        assert!(start_ops(&before).is_empty(), "{game:?}");
        let end = StepEventKind::EffectEnded { effect: "fx\\a".to_owned(), cancelled: true, instance: 7 };
        let last = advance_events(&mut world, &mut clock, 6, &[], &[OwnerRef::LevelObject(0)], vec![(0, entered("fx\\a", 1, 7)), (0, end)]);
        let started = start_ops(&last);
        let refused = recorded(&world, SilenceReason::InvalidOwner);
        if plays {
            assert_eq!(started.len(), 1, "{game:?}: {:?}", last.ops);
            assert!(refused.is_empty(), "{game:?}: {refused:?}");
            let live = &world.live[&started[0].0];
            assert!(matches!(live.kind, RequestKind::Impulse { owner: None, .. }), "{game:?}: world space");
            assert_eq!(live.position, [5.0, 0.0, 0.0], "{game:?}: where the owner was");
            assert!(world.owners.iter().all(|o| o.detached_effects.is_empty() && o.effect_runs.is_empty()), "{game:?}: the end found the owner");
        } else {
            assert!(started.is_empty(), "{game:?}");
            assert!(!refused.is_empty(), "{game:?}");
        }
    }
}

/// Halo 3 / ODST / Reach: deleting the object does not stop its attached
/// effect's loop. `effect_handle_deleted_object` (Ares `0x1802FDAF0`, ODST
/// `0x140490290`, Reach `0x14036B010`) only marks the effect object deleted;
/// the next effect update (Ares `0x180309870`, ODST `0x140494160`, Reach
/// `0x14036F080`) runs its events and deletes it, whose loop stop (Ares
/// `effect_looping_sound_stop` `0x18030E5F0`, ODST `0x1404B1C70`, Reach
/// `0x14036EFF0`) is the loop's ordinary stop. So the loop plays on, not
/// stopping, after the removal and stops at the run's `EffectEnded`.
#[test]
fn a_removed_owners_effect_loop_plays_until_its_last_update_ends_the_run() {
    for game in [GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach] {
        let plan = effect_plan(game, vec![effect_part("fx\\a", u16::MAX, 0, "sound\\ac_loop", true)], vec![bare_owner(0, [5.0, 0.0, 0.0])], Vec::new());
        let mut world = SoundWorld::new(world_id(), plan);
        let mut clock = WorldClock::new(60.0);
        advance(&mut world, &mut clock, &[], &[]);
        let created = StepEventKind::EffectStarted { effect: "fx\\a".to_owned(), event: 0, part: 0, instance: 7, scale: None, power: None, marker: None };
        let first = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, created)]);
        let started: Vec<RequestId> = start_ops(&first).into_iter().map(|s| s.0).collect();
        assert_eq!(started.len(), 1, "{game:?}: {:?}", first.ops);
        // The removal: the loop is kept for the run's last update.
        let removed = advance_events(&mut world, &mut clock, 6, &[], &[OwnerRef::LevelObject(0)], Vec::new());
        assert!(!removed.ops.iter().any(|op| stops(op, started[0])), "{game:?}: not stopped with its object: {:?}", removed.ops);
        let o = &world.owners[0];
        assert!(!o.present, "{game:?}");
        assert!(o.detached_effects.contains(&7), "{game:?}");
        let l = o.loops.iter().flatten().find(|l| l.effect.is_some_and(|e| e.instance == 7)).expect("the run's loop");
        assert!(!l.stopping, "{game:?}: plays on");
        assert!(world.live.contains_key(&started[0]), "{game:?}");
        // The last update's end stops it (the ordinary stop) and finds the
        // removed owner.
        let end = StepEventKind::EffectEnded { effect: "fx\\a".to_owned(), cancelled: true, instance: 7 };
        let ended = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, end)]);
        let o = &world.owners[0];
        assert!(o.loops.iter().flatten().filter(|l| l.effect.is_some_and(|e| e.instance == 7)).all(|l| l.stopping), "{game:?}: {:?}", ended.ops);
        assert!(o.detached_effects.is_empty() && o.effect_runs.is_empty(), "{game:?}");
        assert!(recorded(&world, SilenceReason::InvalidOwner).is_empty(), "{game:?}");
    }
}

/// The host's usual order: the clock's `remove_owner` and the step that
/// carries the run's last update come together, so the removal and the
/// `EffectEnded` arrive in one step (removals first): the loop takes the
/// end's ordinary stop, not the removal fade.
#[test]
fn a_removed_owners_effect_loop_takes_the_runs_end_in_the_same_step() {
    for game in [GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach] {
        let plan = effect_plan(game, vec![effect_part("fx\\a", u16::MAX, 0, "sound\\ac_loop", true)], vec![bare_owner(0, [5.0, 0.0, 0.0])], Vec::new());
        let mut world = SoundWorld::new(world_id(), plan);
        let mut clock = WorldClock::new(60.0);
        advance(&mut world, &mut clock, &[], &[]);
        let created = StepEventKind::EffectStarted { effect: "fx\\a".to_owned(), event: 0, part: 0, instance: 3, scale: None, power: None, marker: None };
        advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, created)]);
        let end = StepEventKind::EffectEnded { effect: "fx\\a".to_owned(), cancelled: true, instance: 3 };
        let batch = advance_events(&mut world, &mut clock, 6, &[], &[OwnerRef::LevelObject(0)], vec![(0, end)]);
        let o = &world.owners[0];
        assert!(!o.present, "{game:?}");
        assert!(o.loops.iter().flatten().filter(|l| l.effect.is_some_and(|e| e.instance == 3)).all(|l| l.stopping), "{game:?}: {:?}", batch.ops);
        assert!(o.detached_effects.is_empty() && o.effect_runs.is_empty(), "{game:?}");
    }
}

/// Whether owner `index` still has a loop (classic or Wwise) of effect run
/// `instance` that is not stopping.
fn plays_run(world: &SoundWorld, index: usize, instance: u32) -> bool {
    let o = &world.owners[index];
    let mine = |e: &Option<EffectSlot>| e.is_some_and(|e| e.instance == instance);
    o.loops.iter().flatten().any(|l| mine(&l.effect) && !l.stopping) || o.wwise_loops.iter().flatten().any(|l| mine(&l.effect) && !l.stopping)
}

/// The robustness gap behind `SoundWorld::forget_effect_runs`: a plan
/// reconcile removes an owner whose effect run's loop the title runs on
/// detached (Halo 3 / ODST / Reach `OwnerRemoval::LastUpdate`) while the
/// host's clock was never told, so no `EffectEnded` will come. The host
/// declares the run gone: its loop takes the ordinary stop and the owner
/// keeps no detached run; nothing plays on.
#[test]
fn a_reconcile_removal_whose_run_the_clock_will_not_end_leaves_no_detached_loop() {
    for game in [GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach] {
        let parts = vec![effect_part("fx\\a", u16::MAX, 0, "sound\\ac_loop", true)];
        let plan = effect_plan(game, parts.clone(), vec![bare_owner(0, [5.0, 0.0, 0.0])], Vec::new());
        let mut world = SoundWorld::new(world_id(), plan);
        let mut clock = WorldClock::new(60.0);
        advance(&mut world, &mut clock, &[], &[]);
        let created = StepEventKind::EffectStarted { effect: "fx\\a".to_owned(), event: 0, part: 0, instance: 7, scale: None, power: None, marker: None };
        let first = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, created)]);
        let started: Vec<RequestId> = start_ops(&first).into_iter().map(|s| s.0).collect();
        assert_eq!(started.len(), 1, "{game:?}: {:?}", first.ops);
        // The plan drops the owner: the game rule keeps the run's loop for
        // an end that this host's clock will never report.
        world.reconcile(effect_plan(game, parts, Vec::new(), Vec::new()));
        assert!(!world.owners[0].present, "{game:?}");
        assert!(world.owners[0].detached_effects.contains(&7), "{game:?}");
        assert!(plays_run(&world, 0, 7), "{game:?}: kept for its end");
        let forgotten = world.forget_effect_runs(|_| false);
        assert!(!plays_run(&world, 0, 7), "{game:?}: {:?}", forgotten.ops);
        assert!(world.owners[0].detached_effects.is_empty() && world.owners[0].effect_runs.is_empty(), "{game:?}");
        // Steps later, with no end ever reported, nothing of it plays on.
        for _ in 0..4 {
            advance(&mut world, &mut clock, &[], &[]);
        }
        assert!(!plays_run(&world, 0, 7), "{game:?}");
    }
}

/// The normal flow is untouched: a detached run the host still answers
/// for (its clock holds it detached, `EffectClock::is_detached`) keeps its
/// loop playing through `forget_effect_runs` until its `EffectEnded`.
#[test]
fn forget_effect_runs_keeps_the_runs_the_clock_still_ends() {
    for game in [GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach] {
        let plan = effect_plan(game, vec![effect_part("fx\\a", u16::MAX, 0, "sound\\ac_loop", true)], vec![bare_owner(0, [5.0, 0.0, 0.0])], Vec::new());
        let mut world = SoundWorld::new(world_id(), plan);
        let mut clock = WorldClock::new(60.0);
        advance(&mut world, &mut clock, &[], &[]);
        let created = StepEventKind::EffectStarted { effect: "fx\\a".to_owned(), event: 0, part: 0, instance: 7, scale: None, power: None, marker: None };
        advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, created)]);
        advance_events(&mut world, &mut clock, 6, &[], &[OwnerRef::LevelObject(0)], Vec::new());
        world.forget_effect_runs(|instance| instance == 7);
        assert!(plays_run(&world, 0, 7), "{game:?}: answered for, plays on");
        assert!(world.owners[0].detached_effects.contains(&7), "{game:?}");
        let end = StepEventKind::EffectEnded { effect: "fx\\a".to_owned(), cancelled: true, instance: 7 };
        advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, end)]);
        assert!(!plays_run(&world, 0, 7), "{game:?}");
        assert!(world.owners[0].detached_effects.is_empty(), "{game:?}");
    }
}

/// Halo 4 (`OwnerRemoval::Detach`, H4 `0x140370D10`): a Wwise effect loop
/// detached from an owner a reconcile removed, whose end the host's clock
/// will not report, takes its stop (`stop_wwise_loop`, the effect's stop
/// intent) when the host declares the run gone.
#[test]
fn a_reconcile_removal_stops_a_detached_wwise_effect_loop_the_clock_will_not_end() {
    let mut plan = wwise_plan();
    plan.effect_sounds.insert("fx\\a".to_owned(), Arc::new(vec![effect_part("fx\\a", u16::MAX, 0, "sound\\ac_loop", true)]));
    plan.owners = vec![bare_owner(0, [5.0, 0.0, 0.0])];
    let mut world = SoundWorld::new(world_id(), Arc::new(plan.clone()));
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    let created = StepEventKind::EffectStarted { effect: "fx\\a".to_owned(), event: 0, part: 0, instance: 2, scale: None, power: None, marker: None };
    advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, created)]);
    assert!(plays_run(&world, 0, 2), "the run's Wwise loop");
    plan.owners = Vec::new();
    world.reconcile(Arc::new(plan));
    assert!(!world.owners[0].present);
    assert!(plays_run(&world, 0, 2), "detached: plays on for its end");
    world.forget_effect_runs(|_| false);
    assert!(!plays_run(&world, 0, 2));
    assert!(world.owners[0].detached_effects.is_empty());
}

/// H4 `0x140212350` case 4 → 5 (H2AMP `0x14020E020`; `sound_wwise_emitters`
/// module doc, "Playerness change"): a vehicle's loop that is no longer a
/// player posts its `out` on its game object; that game object is released
/// the update after (case 5), and the update after that a new one takes
/// the start again.
#[test]
fn a_playerness_restart_releases_its_game_object_the_update_after_the_out() {
    use crate::sound::sound_wwise_emitters::ATTACHMENT_RUN;
    let mut plan = wwise_plan();
    let mut root = owner(0, [5.0, 0.0, 0.0]);
    root.locator = OwnerLocator::Standalone { path: "objects\\vehicles\\warthog\\warthog".to_owned() };
    root.level_object = None;
    root.kind = Some(ObjectTypeKey::from(ObjectType::Vehicle));
    plan.owners = vec![root];
    plan.settings.player_controlled = true;
    let mut world = SoundWorld::new(world_id(), Arc::new(plan));
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    let id = world.owners[0].id;
    let emitter = |world: &SoundWorld| world.wwise_emitters.emitter(id, ProducerKind::Attachment, 0, ATTACHMENT_RUN);
    let first = emitter(&world).expect("the loop's own game object");
    assert_eq!(world.wwise_emitters.registered_player(first), Some(true));
    let mut settings = world.settings().clone();
    settings.player_controlled = false;
    world.set_settings(settings);
    // The `out`'s update: the game object is still bound.
    advance_events(&mut world, &mut clock, 1, &[], &[], Vec::new());
    assert_eq!(emitter(&world), Some(first), "released only at case 5, the next update");
    // Case 5: released.
    advance_events(&mut world, &mut clock, 1, &[], &[], Vec::new());
    assert_eq!(emitter(&world), None);
    // The update after: a new game object, not a player.
    advance_events(&mut world, &mut clock, 1, &[], &[], Vec::new());
    let second = emitter(&world).expect("a new game object");
    assert_ne!(second, first);
    assert_eq!(world.wwise_emitters.registered_player(second), Some(false));
}

/// H4 `0x140212350` / H2AMP `0x14020E020` case 4: an effect loop's stop
/// intent (its event's exit, message 32 `0x140205FD0`) with no `out` takes
/// the same stop as a record gone inactive: `StopPlayingID` / `StopAll`,
/// no transition, so its start post is cut at once, not over the track's
/// fade-out.
#[test]
fn a_wwise_effect_loop_without_an_out_is_cut_at_its_stop_intent() {
    let mut p = wwise_plan();
    let mut l = (*p.looping("sound\\ac_loop").expect("the loop")).clone();
    l.tracks[0].out = None;
    l.tracks[0].fade_out_s = 0.5;
    p.insert_looping(Arc::new(l));
    p.effect_sounds.insert("fx\\a".to_owned(), Arc::new(vec![effect_part("fx\\a", 0, 0, "sound\\ac_loop", true)]));
    p.owners = vec![bare_owner(0, [5.0, 0.0, 0.0])];
    let mut world = SoundWorld::new(world_id(), Arc::new(p));
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    let on = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, entered("fx\\a", 0, 0))]);
    let start = posted(&on, "play_ac");
    assert_eq!(start.len(), 1, "{:?}", on.ops);
    let exited = StepEventKind::EffectEventExited { effect: "fx\\a".to_owned(), event: 0, instance: 0 };
    let off = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, exited)]);
    assert!(off.ops.iter().any(|op| matches!(op, SoundOp::Cancel { request, fade_ms } if *request == start[0] && *fade_ms == 0.0)), "cut with no transition: {:?}", off.ops);
    assert!(recorded(&world, SilenceReason::Cancelled).iter().any(|d| d.contains("0x140212350")));
}

/// H4 `0x140212350` case 4: the playerness restart's stop with no `out`
/// is the case-4 stop too: the start post is cut with no transition.
#[test]
fn a_wwise_playerness_restart_without_an_out_cuts_its_start() {
    let mut plan = wwise_plan();
    let mut l = (*plan.looping("sound\\ac_loop").expect("the loop")).clone();
    l.tracks[0].out = None;
    l.tracks[0].fade_out_s = 0.5;
    plan.insert_looping(Arc::new(l));
    let mut root = owner(0, [5.0, 0.0, 0.0]);
    root.locator = OwnerLocator::Standalone { path: "objects\\vehicles\\warthog\\warthog".to_owned() };
    root.level_object = None;
    root.kind = Some(ObjectTypeKey::from(ObjectType::Vehicle));
    plan.owners = vec![root];
    plan.settings.player_controlled = true;
    let mut world = SoundWorld::new(world_id(), Arc::new(plan));
    let mut clock = WorldClock::new(60.0);
    let first = advance(&mut world, &mut clock, &[], &[]);
    let start = posted(&first, "play_ac");
    assert_eq!(start.len(), 1, "{:?}", first.ops);
    let mut settings = world.settings().clone();
    settings.player_controlled = false;
    world.set_settings(settings);
    let out = advance_events(&mut world, &mut clock, 1, &[], &[], Vec::new());
    assert!(out.ops.iter().any(|op| matches!(op, SoundOp::Cancel { request, fade_ms } if *request == start[0] && *fade_ms == 0.0)), "cut with no transition: {:?}", out.ops);
}

/// A model variant child reads a function its own definition does not
/// answer from the ancestor that does (`SoundPlan::function_sources`;
/// `object_get_function_value`, Ares `objects.cpp:4076`; Halo 2
/// `0x86F2F0`, Reach `0x140D47160`, H4 `0x140E43910`, H2AMP
/// `0x140E429E0`): the vehicle's supplied value opens the turret's loop;
/// a value the host put on the child itself is never read; withdrawing the
/// vehicle's closes it again.
#[test]
fn a_variant_child_reads_its_parents_live_function() {
    let vehicle = owner(0, [5.0, 0.0, 0.0]);
    let child_locator = OwnerLocator::Child { parent: Box::new(vehicle.locator.clone()), slot: 0 };
    let mut turret = PlannedOwner { locator: child_locator.clone(), level_object: None, ..owner(1, [5.0, 0.0, 1.0]) };
    turret.attachments[0].primary_scale = Some("engine_power".to_owned());
    let mut p = (*plan(vec![vehicle.clone(), turret])).clone();
    p.function_sources.insert(child_locator.clone(), vec![("engine_power".to_owned(), vehicle.locator)]);
    let mut world = SoundWorld::new(world_id(), Arc::new(p));
    let mut clock = WorldClock::new(60.0);
    let pose = |owner: OwnerRef, functions: Vec<(String, f32)>| OwnerPose { owner, transform: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 5.0, 0.0, 0.0], markers: Vec::new(), functions, node_zero: None, teleported: false, speed: None };
    let first = advance(&mut world, &mut clock, &[], &[]);
    assert_eq!(starts(&first).len(), 1, "the vehicle's own unscaled loop only");
    let on_child = advance(&mut world, &mut clock, &[pose(OwnerRef::Locator(child_locator), vec![("engine_power".to_owned(), 0.5)])], &[]);
    assert!(starts(&on_child).is_empty(), "the child's own copy of a name it does not answer is not read");
    let on_vehicle = advance(&mut world, &mut clock, &[pose(OwnerRef::LevelObject(0), vec![("engine_power".to_owned(), 0.5)])], &[]);
    assert_eq!(starts(&on_vehicle).len(), 1, "the vehicle's value opens the turret's loop");
}

/// A silent intermediate variant child answers its own child's name
/// (`object_get_function_value` stops the parent walk at the first ancestor
/// whose definition answers: Ares `objects.cpp:4076`, H2AMP
/// `0x140E429E0`), though it makes no sound and so is no owner: the host
/// supplies its value by locator (`SoundWorld::set_object_functions`), and
/// the grandchild's loop opens on it. A value supplied on the root for the
/// same name is not read (the root does not answer for the grandchild).
#[test]
fn a_silent_intermediate_ancestor_answers_by_locator() {
    let vehicle = owner(0, [5.0, 0.0, 0.0]);
    let turret_locator = OwnerLocator::Child { parent: Box::new(vehicle.locator.clone()), slot: 0 };
    let light_locator = OwnerLocator::Child { parent: Box::new(turret_locator.clone()), slot: 1 };
    let mut light = PlannedOwner { locator: light_locator.clone(), level_object: None, ..owner(1, [5.0, 0.0, 1.0]) };
    light.attachments[0].primary_scale = Some("spin".to_owned());
    // The turret is not planned: it makes no sound.
    let mut p = (*plan(vec![vehicle, light])).clone();
    p.function_sources.insert(light_locator, vec![("spin".to_owned(), turret_locator.clone())]);
    let mut world = SoundWorld::new(world_id(), Arc::new(p));
    let mut clock = WorldClock::new(60.0);
    let pose = |owner: OwnerRef, functions: Vec<(String, f32)>| OwnerPose { owner, transform: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 5.0, 0.0, 0.0], markers: Vec::new(), functions, node_zero: None, teleported: false, speed: None };
    let first = advance(&mut world, &mut clock, &[], &[]);
    assert_eq!(starts(&first).len(), 1, "the vehicle's own unscaled loop only");
    let on_root = advance(&mut world, &mut clock, &[pose(OwnerRef::LevelObject(0), vec![("spin".to_owned(), 0.5)])], &[]);
    assert!(starts(&on_root).is_empty(), "the root does not answer for the grandchild");
    world.set_object_functions(&turret_locator, &[("Spin".to_owned(), 0.5)]);
    let on_turret = advance(&mut world, &mut clock, &[], &[]);
    assert_eq!(starts(&on_turret).len(), 1, "the silent turret's supplied value opens the light's loop");
}

// ---- Wave 4 (2026-12-18): the Wwise post's cooldown and delayed entries ----

/// H4 360 `SoundPostEvent` `0x82F816F8` (H4 MCC `0x140204DF0`, H2AMP
/// `0x140200A30`) applies the definition's cooldown to a loop's start as to
/// any post: blocked, it returns 0, and the loop record takes its
/// failed-start retry (`0x82F88998` state 6, `2 + n³` updates). The table
/// starts at 0 with the map, so a 1 s cooldown blocks the start at 0 s,
/// then at updates 2, 5, 15 and 44 (0.13 s, 0.18 s, 0.35 s, 0.83 s of game
/// time after the first 6-tick step), and the start posts at update 110
/// (1.93 s).
#[test]
fn a_wwise_loop_start_the_cooldown_blocks_takes_the_failed_start_retry() {
    use crate::sound::sound_definitions::SoundEvents;
    let mut p = wwise_plan();
    p.insert_sound(wwise_sound("sound\\ac_in", SoundEvents { event: Some("play_ac".into()), dont_play_time_s: 1.0, cooldown: true, ..SoundEvents::default() }));
    p.owners = vec![owner(0, [5.0, 0.0, 0.0])];
    let mut world = SoundWorld::new(world_id(), Arc::new(p));
    let mut clock = WorldClock::new(60.0);
    let first = advance(&mut world, &mut clock, &[], &[]);
    assert!(posted(&first, "play_ac").is_empty(), "blocked at the map's start: {:?}", first.ops);
    assert!(recorded(&world, SilenceReason::GameLimit).iter().any(|d| d.contains("don't play time")));
    let (after, _) = updates_until_reposted(&mut world, &mut clock, "play_ac");
    assert_eq!(after, 110, "failures 0 to 4 wait 0, 1, 8, 27 and 64");
    assert_eq!(world.owners[0].wwise_loops.iter().flatten().next().map(|l| l.failures), Some(5));
}

/// H4 360 `Sound::AddDelayedSound` `0x82F5F100` keeps the emitter handle
/// the failed start was posted on; `update_potentially_audible_looping_sound`
/// `0x82F88998` case 6 deletes that game object and posts its next start on
/// a new one; `UpdateDelayedSounds` `0x82F5EF20` retries the entry on the
/// old one (keeping it alive), and neither the loop's stop nor its record's
/// delete (`game_looping_sound_delete_internal` `0x82F89A38`) touches the
/// entry: so after the owner goes, the entry still retries and posts its
/// fallback on the old game object.
#[test]
fn a_loops_delayed_entry_stays_on_the_old_game_object_and_outlives_the_loop() {
    use crate::sound::sound_definitions::SoundEvents;
    let mut p = wwise_plan();
    let mut start = SoundDefinition::empty("sound\\ac_in", GameId::Halo4);
    start.events = SoundEvents { event: Some("play_ac".into()), fallback_event: Some("play_ac_fallback".into()), delay_if_bank_missing: true, ..SoundEvents::default() };
    p.insert_sound(Arc::new(start));
    p.owners = vec![owner(0, [5.0, 0.0, 0.0])];
    let mut world = SoundWorld::new(world_id(), Arc::new(p));
    let mut clock = WorldClock::new(60.0);
    let first = advance(&mut world, &mut clock, &[], &[]);
    let owner_id = world.owners[0].id;
    let (request, old) = first.ops.iter().find_map(|op| if let SoundOp::PostEvent { request, role, event_name, .. } = op { (event_name == "play_ac").then_some((*request, role.owner)) } else { None }).expect("the start");
    assert_ne!(old, owner_id, "the attachment loop's own game object");
    let unknown = |request: RequestId| PlaybackFeedback::Ended { request, reason: SilenceReason::UnknownEvent, frame: 0 };
    world.feedback(&[unknown(request)]);
    let mut on: Vec<(u32, String, OwnerId)> = Vec::new();
    for update in 1..=60u32 {
        let removed = if update == 11 { vec![OwnerRef::LevelObject(0)] } else { Vec::new() };
        let batch = advance_events(&mut world, &mut clock, 1, &[], &removed, Vec::new());
        for op in &batch.ops {
            if let SoundOp::PostEvent { request, role, event_name, .. } = op {
                on.push((update, event_name.clone(), role.owner));
                if update > 2 {
                    world.feedback(&[unknown(*request)]);
                }
            }
        }
    }
    let record = on.iter().find(|(u, _, _)| *u == 2).map(|(_, _, e)| *e).expect("the record's retry at update 2");
    assert_ne!(record, old, "the record's retry is on a new game object");
    let entry: Vec<(u32, &str, OwnerId)> = on.iter().filter(|(u, _, _)| *u != 2).map(|(u, n, e)| (*u, n.as_str(), *e)).collect();
    let expected: Vec<(u32, &str, OwnerId)> = vec![(10, "play_ac", old), (20, "play_ac", old), (30, "play_ac", old), (40, "play_ac", old), (50, "play_ac", old), (60, "play_ac_fallback", old)];
    assert_eq!(entry, expected, "the entry's retries and fallback, on the old game object, past the owner's removal at update 11");
}

/// H4 360 `UpdateDelayedSounds` `0x82F5EF20` (MCC `0x14034A050`) posts the
/// expired entry's fallback with the raw `Sound::PostEvent`, which never
/// queues: a fallback that fails is not queued again.
#[test]
fn a_delayed_entrys_expiry_fallback_is_never_queued_again() {
    use crate::sound::sound_definitions::SoundEvents;
    let mut p = wwise_plan();
    let mut start = SoundDefinition::empty("sound\\ac_in", GameId::Halo4);
    start.events = SoundEvents { event: Some("play_ac".into()), fallback_event: Some("play_ac_fallback".into()), delay_if_bank_missing: true, ..SoundEvents::default() };
    p.insert_sound(Arc::new(start));
    p.effect_sounds.insert("fx\\a".to_owned(), Arc::new(vec![effect_part("fx\\a", 0, 0, "sound\\ac_in", false)]));
    p.owners = vec![bare_owner(0, [5.0, 0.0, 0.0])];
    let mut world = SoundWorld::new(world_id(), Arc::new(p));
    let mut clock = WorldClock::new(60.0);
    advance(&mut world, &mut clock, &[], &[]);
    let fired = advance_events(&mut world, &mut clock, 6, &[], &[], vec![(0, entered("fx\\a", 0, 0))]);
    let unknown = |request: RequestId| PlaybackFeedback::Ended { request, reason: SilenceReason::UnknownEvent, frame: 0 };
    let all = |batch: &SoundBatch| batch.ops.iter().filter_map(|op| if let SoundOp::PostEvent { request, event_name, .. } = op { Some((*request, event_name.clone())) } else { None }).collect::<Vec<_>>();
    world.feedback(&[unknown(all(&fired)[0].0)]);
    let mut fallback = None;
    for _ in 0..60 {
        for (request, name) in all(&advance_events(&mut world, &mut clock, 1, &[], &[], Vec::new())) {
            if name == "play_ac_fallback" {
                fallback = Some(request);
            }
            world.feedback(&[unknown(request)]);
        }
    }
    assert!(fallback.is_some(), "the expiry posts the fallback");
    let later: Vec<String> = (0..120).flat_map(|_| all(&advance_events(&mut world, &mut clock, 1, &[], &[], Vec::new()))).map(|(_, n)| n).collect();
    assert!(later.is_empty(), "nothing is queued again: {later:?}");
}
