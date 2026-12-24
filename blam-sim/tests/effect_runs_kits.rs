//! What starts, stops and plays the effects of an object opened alone, read
//! from the kits:
//!
//! - an attached effect runs while its scale is on, from each time it comes on
//!   (Halo 3's teleporter), and one `force always on` still stops while its
//!   scale reads 0 (Reach's Forge teleporter);
//! - Halo CE: a weapon's firing effect runs once on the held weapon, a played
//!   effect that loops its event does not loop, a hidden vehicle gun fires at
//!   the vehicle's markers, and an event's parts keep the tag's order;
//! - Halo 3's effect parts that name an effect play nothing;
//! - a shield's play makes its effect's particles.
//!
//! Kits from `BLAM_TEST_*`; a test without its kit passes over.

mod visibility_common;

use std::sync::Arc;

use blam_sim::animations::clip_poses::ObjectClips;
use blam_sim::effects::effect_world::EffectWorld;
use blam_sim::effects::effects::definition::{EffectDefinition, EffectPartKind, EffectTrigger};
use blam_sim::effects::effects::started::{EffectHost, PlacedEffect, StartedEffect, StartedEffects};
use blam_sim::effects::particles::collision_heap::ParticleHeap;
use blam_sim::effects::surroundings::GridSurroundings;
use blam_sim::game::world_clock::WorldClock;
use blam_sim::objects::carried::carried;
use blam_sim::objects::object_attachments::{CarriedThings, Scales};
use blam_sim::objects::object_functions::names::FunctionName;
use blam_sim::objects::object_functions::shield::{ShieldEvent, ShieldPlay};
use blam_sim::objects::object_markers::{Follow, MarkerAt};
use blam_sim::objects::object_placement::{LevelObjects, ObjectIndex, ObjectPicks, ObjectType, opened_object};
use blam_sim::objects::object_states::{ObjectMoment, ObjectStates};
use blam_sim::tag_files::{TagKit, Tags};
use blam_tags::game::GameId;
use blam_tags_definitions::runtime::TagReference;
use visibility_common::kit;

const IDENTITY: [f32; 12] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];

fn reference(group: [u8; 4], path: &str) -> TagReference {
    let group = &group;
    TagReference { group: Some(u32::from_be_bytes(*group)), path: path.to_owned() }
}

/// An object opened alone in a world of its effects, stepped by ticks.
struct Opened {
    _kit: TagKit,
    tags: Tags,
    objects: Arc<LevelObjects>,
    states: ObjectStates,
    world: EffectWorld,
    clock: WorldClock,
    heap: ParticleHeap,
}

impl Opened {
    fn new(game: GameId, group: [u8; 4], path: &str, picks: &ObjectPicks) -> Option<Self> {
        let group = &group;
        let kit = kit(game)?;
        let tags = kit.tags();
        let objects = Arc::new(opened_object(&reference(*group, path), picks, &tags).unwrap_or_else(|error| panic!("{path}: {error}")));
        let things = carried(&objects, &tags);
        let world = EffectWorld::new(&objects, things, &[], Arc::new(GridSurroundings::default()), &tags);
        let states = ObjectStates::new(Arc::clone(&objects), &ObjectClips::new(&tags));
        let mut opened = Self { _kit: kit, tags, objects, states, world, clock: WorldClock::for_game(game), heap: ParticleHeap::default() };
        opened.step(1);
        Some(opened)
    }

    /// `ticks` steps of a tick each; the time it stands at.
    fn step(&mut self, ticks: u32) -> f64 {
        for _ in 0..ticks {
            let step = self.clock.advance_ticks(1);
            let moment = ObjectMoment { time: self.clock.seconds(), dt: step.seconds() as f32, step, eyes: &[] };
            self.states.step(&moment);
            self.world.step(&self.states, &mut self.heap, &moment);
        }
        self.clock.seconds()
    }

    fn now(&self) -> f64 {
        self.clock.seconds()
    }

    /// The first object of `kind`.
    fn first(&self, kind: ObjectType) -> ObjectIndex {
        self.objects.iter().find(|(_, object)| object.kind == kind).map(|(index, _)| index).unwrap_or_else(|| panic!("no {kind:?}"))
    }

    /// The runs of the effect at `path`.
    fn runs(&self, path: &str) -> Vec<&StartedEffect> {
        self.world.started.iter().filter(|run| run.definition.tag.path.eq_ignore_ascii_case(path)).collect()
    }

    /// The runs of the effect at `path` that have not ended by now.
    fn live(&self, path: &str) -> Vec<(u32, f64)> {
        let now = self.now();
        self.runs(path).iter().filter(|run| run.ended.is_none_or(|ended| ended > now)).map(|run| (run.id.0, run.began)).collect()
    }

    /// How many particles every running system has.
    fn particles(&self) -> usize {
        let particles = &self.world.particles;
        particles.parts().map(|part| particles.count(part.key)).sum()
    }
}

const TELEPORTER_H3: &str = r"objects\levels\dlc\chillout\teleporter_sender\teleporter_sender";
const TELEPORTER_H3_FX: &str = r"objects\levels\dlc\chillout\teleporter_sender\fx\teleporter";

/// With `BLAM_TEST_H3EK`: the teleporter's attached effect is scaled by
/// `teleporter_active`. With nothing setting it, it does not run; set on, one
/// run begins in that step and goes on; set off, it ends; set on again, a new
/// run begins at that time.
#[test]
fn an_effect_runs_while_its_scale_is_on() {
    let Some(mut opened) = Opened::new(GameId::Halo3, *b"bloc", TELEPORTER_H3, &ObjectPicks::default()) else { return };
    let active = FunctionName::of("teleporter_active");
    let root = ObjectIndex(0);
    opened.step(30);
    assert!(opened.live(TELEPORTER_H3_FX).is_empty(), "off, it does not run");

    let before = opened.now();
    opened.states.set_input(root, active, Some(1.0));
    let after = opened.step(1);
    let first = opened.live(TELEPORTER_H3_FX);
    assert_eq!(first.len(), 1, "{first:?}");
    assert!(before - 1e-6 <= first[0].1 && first[0].1 <= after + 1e-6, "began at {} in {before}..{after}", first[0].1);
    opened.step(30);
    assert_eq!(opened.live(TELEPORTER_H3_FX), first, "the same run goes on");

    opened.states.set_input(root, active, None);
    let off = opened.step(1);
    assert!(opened.live(TELEPORTER_H3_FX).is_empty(), "it stops with its scale");
    let ended = opened.runs(TELEPORTER_H3_FX).iter().find(|run| run.id.0 == first[0].0).and_then(|run| run.ended);
    assert!(ended.is_some_and(|ended| ended <= off + 1e-6), "{ended:?}");
    opened.step(30);
    assert!(opened.live(TELEPORTER_H3_FX).is_empty());
}

/// With `BLAM_TEST_H3EK`: each time the scale comes on, the effect starts
/// again, from that time.
#[test]
fn effects_start_and_stop_with_their_scales() {
    let Some(mut opened) = Opened::new(GameId::Halo3, *b"bloc", TELEPORTER_H3, &ObjectPicks::default()) else { return };
    let active = FunctionName::of("teleporter_active");
    let root = ObjectIndex(0);
    let mut seen = Vec::new();
    for _ in 0..3 {
        let before = opened.now();
        opened.states.set_input(root, active, Some(1.0));
        let after = opened.step(1);
        let live = opened.live(TELEPORTER_H3_FX);
        assert_eq!(live.len(), 1, "{live:?}");
        assert!(before - 1e-6 <= live[0].1 && live[0].1 <= after + 1e-6, "began at {} in {before}..{after}", live[0].1);
        seen.push(live[0].0);
        opened.step(20);
        opened.states.set_input(root, active, None);
        opened.step(20);
        assert!(opened.live(TELEPORTER_H3_FX).is_empty());
    }
    seen.dedup();
    assert_eq!(seen.len(), 3, "a new run each time it comes on: {seen:?}");
}

/// With `BLAM_TEST_HREK`: the Forge teleporter's effect attachment is `force
/// always on`, scaled by `teleporter_active`, a Forge import the preview sets
/// only by hand. Forced, it still does not run while its scale reads 0, and
/// runs with it at 1 (the control).
#[test]
fn kit_reach_forced_effect_attachments_still_stop_with_their_scale() {
    let path = r"objects\levels\forge\ff_teleporter_sender\ff_teleporter_sender";
    let effect = r"objects\levels\forge\ff_teleporter_sender\fx\teleporter";
    let Some(mut opened) = Opened::new(GameId::HaloReach, *b"bloc", path, &ObjectPicks::default()) else { return };
    opened.step(30);
    assert!(opened.live(effect).is_empty(), "stopped while its scale reads 0, forced or not");
    opened.states.set_input(ObjectIndex(0), FunctionName::of("teleporter_active"), Some(1.0));
    opened.step(2);
    assert_eq!(opened.live(effect).len(), 1, "the control: on by its scale");
}

/// The runs a weapon's trigger started.
fn fired(opened: &Opened) -> Vec<&StartedEffect> {
    opened.world.started.iter().filter(|run| matches!(run.trigger, EffectTrigger::Fire { .. })).collect()
}

/// With `BLAM_TEST_HCEEK`: the cyborg's held rifle makes nothing until it
/// fires; a shot's firing effect runs once on the rifle and ends, as one
/// `effect_new_from_object` makes is never looped.
#[test]
fn a_played_firing_effect_runs_once_on_the_held_weapon() {
    let picks = ObjectPicks { primary: Some(reference(*b"weap", r"weapons\assault rifle\assault rifle")), ..ObjectPicks::default() };
    let Some(mut opened) = Opened::new(GameId::HaloCe, *b"bipd", r"characters\cyborg\cyborg", &picks) else { return };
    let rifle = opened.first(ObjectType::Weapon);
    opened.step(60);
    assert!(fired(&opened).is_empty(), "unfired, it makes nothing");
    opened.states.fire(rifle, 0, 1.0);
    opened.step(1);
    opened.states.stop_fire(rifle);
    opened.step(1);
    let shots = fired(&opened);
    assert!(!shots.is_empty(), "the shot starts its firing effect");
    assert!(shots.iter().all(|run| run.owner == Some(rifle)), "on the rifle");
    opened.step(30 * 10);
    let shots = fired(&opened);
    assert!(shots.iter().all(|run| run.ended.is_some() && run.first_pass), "each runs through once and ends");
}

/// With `BLAM_TEST_HCEEK`: the plasma rifle's `overheated` loops its one event
/// as an attachment would, but a play of it is not looping (`effect_update`
/// loops back only for `effect_new_looping`'s flag): it runs through once and
/// ends.
#[test]
fn a_played_event_effect_does_not_loop() {
    let rifle = r"weapons\plasma rifle\plasma rifle";
    let Some(mut opened) = Opened::new(GameId::HaloCe, *b"weap", rifle, &ObjectPicks::default()) else { return };
    let path = r"weapons\plasma rifle\effects\overheated";
    let definition = opened.tags.runtime::<EffectDefinition>((b"effe", path), &()).unwrap_or_else(|error| panic!("{path}: {error}"));
    assert!(definition.flags.loops, "its tag loops its event");
    let host = EffectHost::Object(MarkerAt { object: ObjectIndex(0), marker: None, node: 0, local: IDENTITY, follow: Follow::Node });
    let scales = Scales { primary: FunctionName::NONE, secondary: FunctionName::NONE };
    let at = opened.now();
    opened.world.started.play(&reference(*b"effe", path), host, EffectTrigger::Named, scales, at).expect("the rifle's effect is opened");
    // A run that ended is kept 10 seconds and then forgotten, so look each
    // tick, for a minute at most, and stop once it has ended.
    for _ in 0..30 * 60 {
        opened.step(1);
        let now = opened.now();
        if opened.runs(path).iter().any(|run| run.ended.is_some_and(|ended| ended <= now)) {
            break;
        }
    }
    let now = opened.now();
    let runs = opened.runs(path);
    assert_eq!(runs.len(), 1);
    assert!(runs[0].ended.is_some_and(|ended| ended <= now), "it has ended by {now}: {:?}", runs[0].ended);
    assert!(runs[0].ended.is_some() && runs[0].first_pass, "played, it runs through once: {:?} {}", runs[0].ended, runs[0].first_pass);
}

/// With `BLAM_TEST_HCEEK`: the Scorpion's cannon has no model, so it stays
/// hidden in the tank and its firing plays on the tank, though the trigger is
/// the cannon's. The effect is made on the object, as `effect_new_from_object`
/// makes a shot's, and its own location `primary trigger` (`scorpion cannon
/// fire`) is the tank's marker.
#[test]
fn a_hidden_vehicle_gun_fires_at_the_vehicles_markers() {
    let Some(mut opened) = Opened::new(GameId::HaloCe, *b"vehi", r"vehicles\scorpion\scorpion", &ObjectPicks::default()) else { return };
    let tank = ObjectIndex(0);
    let cannon = opened.first(ObjectType::Weapon);
    assert_ne!(cannon, tank);
    opened.states.fire(cannon, 0, 1.0);
    opened.step(1);
    opened.states.stop_fire(cannon);
    opened.step(1);
    let shots = fired(&opened);
    let shot = shots.first().expect("the cannon's firing effect starts");
    assert_eq!(shot.owner, Some(cannon));
    let EffectHost::Object(at) = &shot.host else { panic!("not on an object: {:?}", shot.host) };
    assert_eq!(at.object, tank, "on the tank, not the hidden cannon");
    let location = shot.definition.locations.iter().position(|location| location.marker.eq_ignore_ascii_case("primary trigger"))
        .expect("the effect's `primary trigger` location");
    let placed = opened.world.started.location_markers(shot.id, location as u16);
    assert!(!placed.is_empty() && placed.iter().all(|place| place.object == tank), "placed on the tank: {placed:?}");
    let model = opened.objects.model_of(tank).expect("the tank's model");
    let marker = placed[0].marker.and_then(|marker| model.markers.get(usize::from(marker))).expect("at one of the tank's markers");
    assert_eq!(marker.group.as_str(), "primary trigger");
}

/// With `BLAM_TEST_HCEEK`: an event's parts run in the tag's order
/// (`effect_generate_parts`, MCC tag_test `sub_526210`): the frag grenade's
/// explosion keeps its parts as the tag lists them. The control: that order is
/// not the kind-by-kind one (lights, systems, decals).
#[test]
fn an_events_parts_run_in_the_tags_order() {
    let Some(kit) = kit(GameId::HaloCe) else { return };
    let tags = kit.tags();
    let path = r"weapons\frag grenade\effects\explosion";
    let definition = tags.runtime::<EffectDefinition>((b"effe", path), &()).unwrap_or_else(|error| panic!("{path}: {error}"));
    let tag = tags.tag((b"effe", path)).unwrap_or_else(|error| panic!("{path}: {error}"));
    let kind_of_group = |group: u32| match &group.to_be_bytes() {
        b"ligh" => Some("light"),
        b"pctl" => Some("system"),
        b"deca" => Some("decal"),
        _ => None,
    };
    let mut differs = false;
    for (event, read) in tag.root().elements("events").iter().zip(&definition.events) {
        let listed: Vec<&str> = event
            .elements("parts")
            .iter()
            .filter_map(|part| part.reference("type").filter(|tag| !tag.name.is_empty()).and_then(|tag| kind_of_group(tag.group)))
            .collect();
        let ours: Vec<&str> = read
            .parts
            .iter()
            .filter_map(|part| match &part.kind {
                EffectPartKind::Light(_) => Some("light"),
                EffectPartKind::CeSystem(_) => Some("system"),
                EffectPartKind::Decal(_) => Some("decal"),
                _ => None,
            })
            .collect();
        assert_eq!(ours, listed, "the parts in the tag's order");
        let indices: Vec<u16> = read.parts.iter().map(|part| part.index).collect();
        assert!(indices.windows(2).all(|pair| pair[0] < pair[1]), "{indices:?}");
        let mut grouped = ours.clone();
        grouped.sort_by_key(|kind| match *kind {
            "light" => 0,
            "system" => 1,
            _ => 2,
        });
        differs |= grouped != ours;
    }
    assert!(differs, "control: the tag's order is not the kind-by-kind one");
}

/// With `BLAM_TEST_H3EK`: the duct's destruction effect has parts that name
/// effects, and in Halo 3 they play nothing (`EffectRules::parts_play_effects`,
/// halo3.dll 0x180154288): only the placed effect itself ever runs.
#[test]
fn kit_halo3_effect_parts_naming_effects_play_nothing() {
    let Some(kit) = kit(GameId::Halo3) else { return };
    let tags = kit.tags();
    let path = r"objects\levels\solo\020_base\duct_sections\fx\duct_sections_destruction";
    let definition = tags.runtime::<EffectDefinition>((b"effe", path), &()).unwrap_or_else(|error| panic!("{path}: {error}"));
    let named = definition.events.iter().flat_map(|event| &event.parts).filter(|part| matches!(part.kind, EffectPartKind::Effect(_))).count();
    assert!(named > 0, "its parts name effects");
    let objects = LevelObjects { game: GameId::Halo3, ..LevelObjects::default() };
    let placed = PlacedEffect { effect: reference(*b"effe", path), frame: IDENTITY, cluster: None, placement: 0 };
    let mut started = StartedEffects::new(&objects, &CarriedThings::default(), &[placed], &tags);
    let states = ObjectStates::new(Arc::new(objects), &ObjectClips::new(&tags));
    let mut clock = WorldClock::for_game(GameId::Halo3);
    for _ in 0..60 * 10 {
        let step = clock.advance_ticks(1);
        let moment = ObjectMoment { time: clock.seconds(), dt: step.seconds() as f32, step, eyes: &[] };
        started.step(&states, &moment);
        let others: Vec<&str> = started.iter().map(|run| run.definition.tag.path.as_str()).filter(|run| !run.eq_ignore_ascii_case(path)).collect();
        assert!(others.is_empty(), "{others:?} at {}", clock.seconds());
    }
    assert!(started.iter().count() > 0, "the placed effect runs");
}

/// A shield's collapse played on each game's Spartan starts its shield
/// effect, which makes particles, where the same steps without the play (the
/// control) make none of it.
#[test]
fn an_effects_card_play_draws_its_particles_in_each_game() {
    let cases: [(GameId, &[u8; 4], &str, Option<&str>); 4] = [
        (GameId::Halo2, b"bipd", r"objects\characters\masterchief\masterchief", None),
        (GameId::Halo3, b"bipd", r"objects\characters\masterchief\masterchief", None),
        (GameId::HaloReach, b"bipd", r"objects\characters\spartans\spartans", None),
        (GameId::Halo4, b"bipd", r"objects\characters\storm_masterchief\storm_masterchief", Some("chief")),
    ];
    for (game, group, path, variant) in cases {
        let picks = ObjectPicks { variant: variant.map(str::to_owned), ..ObjectPicks::default() };
        let run = |play: bool| -> Option<(usize, usize)> {
            let mut opened = Opened::new(game, *group, path, &picks)?;
            opened.step(60);
            if play {
                let at = opened.now();
                opened.states.play_shield(ObjectIndex(0), ShieldPlay { kind: ShieldEvent::Depleted, at });
            }
            opened.step(opened.clock.tick_rate() as u32 / 4);
            let shield = opened.world.started.iter().filter(|run| matches!(run.trigger, EffectTrigger::Shield(_))).count();
            Some((shield, opened.particles()))
        };
        let (Some((_, before)), Some((shield, after))) = (run(false), run(true)) else { continue };
        assert!(shield > 0, "{game:?}: the play starts a shield effect");
        assert!(after > before, "{game:?}: its particles: {before} without, {after} with");
    }
}

/// With `BLAM_TEST_HCEEK`: a play stepped to a moment shows there. The
/// cyborg's rifle fired 0.05 s before makes its firing effect's parts by then,
/// at Halo CE's next 30 Hz tick (`effects_update` in `game_tick`); the same
/// steps without the shot (the control) make none.
#[test]
fn the_shot_tool_plays_an_event_to_the_shot() {
    let picks = ObjectPicks { primary: Some(reference(*b"weap", r"weapons\assault rifle\assault rifle")), ..ObjectPicks::default() };
    let made = |fire: bool| -> Option<usize> {
        let mut opened = Opened::new(GameId::HaloCe, *b"bipd", r"characters\cyborg\cyborg", &picks)?;
        let rifle = opened.first(ObjectType::Weapon);
        opened.step(60);
        if fire {
            opened.states.fire(rifle, 0, 1.0);
        }
        let mut parts = 0;
        // 0.05 s: a tick and a half.
        for _ in 0..2 {
            opened.step(1);
            let shots: Vec<u32> = fired(&opened).iter().map(|run| run.id.0).collect();
            parts += opened
                .world
                .started
                .events()
                .iter()
                .filter(|event| {
                    matches!(&event.kind, blam_sim::game::world_clock::StepEventKind::EffectStarted { part, instance, .. }
                        if *part != u16::MAX && shots.contains(instance))
                })
                .count();
        }
        Some(parts)
    };
    let (Some(unplayed), Some(played)) = (made(false), made(true)) else { return };
    assert_eq!(unplayed, 0, "the control: nothing is made");
    assert!(played > 0, "the shot's parts are made by 0.05 s");
}
