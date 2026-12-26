//! What the world submits each frame, against Reach MCC Sapien's `add_emitter`
//! (0x1405B9E20): the Manhattan distance from the eye (0x1405B9E76..
//! 0x1405B9EC6) fades the scale, nothing at no scale is added (0x1405B9EE5),
//! and past 200 emitters a frame (`cmp eax, 0C8h` at 0x1405B9EF2) the rest are
//! dropped with "too many cheap particle emitters".

use std::sync::Arc;

use blam_tags::game::GameId;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use blam_tags::tag_function::FunctionType;

use super::*;
use crate::animations::clip_poses::ObjectClips;
use crate::effects::effects::started::StartedEffects;
use crate::effects::effects::started::tests::started_in_view;
use crate::effects::particles::collision_heap::ParticleHeap;
use crate::effects::surroundings::GridSurroundings;
use crate::game::world_clock::WorldClock;
use crate::math::function_definitions::clamped_function;
use crate::objects::object_attachments::Scales;
use crate::objects::object_definitions::AttachmentPolicy;
use crate::objects::object_functions::names::FunctionName;
use crate::objects::object_markers::{Follow, MarkerAt};
use crate::objects::object_placement::{LevelObjects, test_placed_object};
use crate::objects::object_states::ObjectMoment;
use crate::render::rasterizer_performance_throttles::LevelThrottles;
use crate::render::render_view::View;
use crate::tag_files::test_kits::documents;

fn texels(texels: Vec<[f32; 4]>) -> Arc<CheapTexels> {
    Arc::new(CheapTexels { width: texels.len(), height: 1, texels })
}

/// One still type.
fn library() -> CheapLibrary {
    let mut rows = [[0.0; 4]; 5];
    rows[COLOR0] = [1.0; 4];
    rows[FADE] = [0.0, 0.0, 0.0, 1.0];
    rows[RENDER] = [0.5, 1.0, 0.0, -1.0];
    CheapLibrary {
        names: vec!["type0".into()],
        types: vec![CheapType { rows }],
        random: texels(vec![[0.5; 4]]),
        turbulence: vec![[0.0; 4]],
        turbulence_map: CheapTurbulenceMap::One(texels(vec![[0.0; 4]])),
        render: None,
        turbulence_per_type: false,
        type_offset: 0,
    }
}

/// Sixty a second, faded from 5 to 10 away: scale −1/5 and bias 2.
fn definition() -> CheapEmitterDefinition {
    CheapEmitterDefinition {
        correlate: true,
        position_local: false,
        velocity_local: false,
        normalize: false,
        rotate_up: false,
        spawn_rate: Arc::new(clamped_function(FunctionType::Constant, 60.0).expect("a constant")),
        input: FunctionName::NONE,
        range: FunctionName::NONE,
        lod: [-0.2, 2.0],
        parameters: [[0.0, 0.0, 0.0, 254.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0; 4], [0.0; 4]],
        lifetime: 1.0,
        lighting: [1.0, 0.0, -11.0, 11.0],
        position: texels(vec![[0.0; 4]]),
        velocity: texels(vec![[0.0, 0.0, 1.0, 0.0]]),
    }
}

/// An object's own emitter at `place`, at `scale`.
fn attached(definition: &CheapEmitterDefinition, place: [f32; 3], scale: f32) -> Emitter<'_> {
    let mut frame = IDENTITY_TRANSFORM;
    frame[9..12].copy_from_slice(&place);
    Emitter {
        key: PartKey { run: ATTACHMENTS, slot: 0 },
        definition,
        part: None,
        frame,
        functions: None,
        scale,
        intensity: 1.0,
        random: Random(1),
        owner: None,
    }
}

/// An emitter is submitted at its effect's scale by the distance fade, which
/// reads the Manhattan distance from the eye; at no scale, or past the fade,
/// it is not submitted.
///
/// The part's own rules (an event of no length never emits in Reach,
/// `cheap_needs_event_duration`, and the type-specific A and B scales) are
/// worked out from a running effect's [`PartAt`], which only the started
/// effects make; they are not checked here.
#[test]
fn only_an_event_with_a_duration_submits_and_scales_as_asked() {
    let definition = definition();
    let eye = [0.0; 3];
    let near = attached(&definition, [1.0, 1.0, 1.0], 0.5).submission(&[eye], 0.0, true).expect("near, whole");
    assert_eq!(near.scale, 0.5, "the effect's scale, unfaded");
    assert_eq!((near.position, near.forward, near.up), ([1.0, 1.0, 1.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]));
    let faded = attached(&definition, [3.0, -4.0, 0.0], 1.0).submission(&[eye], 0.0, true).expect("in the fade");
    assert!((faded.scale - 0.6).abs() < 1e-6, "7 away by Manhattan distance, not 5: {}", faded.scale);
    assert!(attached(&definition, [6.0, 6.0, 0.0], 1.0).submission(&[eye], 0.0, true).is_none(), "12 away, past the fade");
    assert!(attached(&definition, [1.0, 1.0, 1.0], 0.0).submission(&[eye], 0.0, true).is_none(), "its effect is off");
}

/// With several panes an emitter runs by the nearest camera, whichever pane has
/// the focus; the controls: far from the one there is, and with no view.
#[test]
fn an_emitter_near_any_pane_is_submitted() {
    let definition = definition();
    let emitter = attached(&definition, [1.0, 1.0, 1.0], 1.0);
    let (near, far) = ([0.0; 3], [500.0, 0.0, 0.0]);
    let scale = |eyes: &[[f32; 3]]| emitter.submission(eyes, 0.0, true).map(|at| at.scale);
    assert_eq!(scale(&[far, near]), Some(1.0), "the focused pane is far away");
    assert_eq!(scale(&[near, far]), Some(1.0));
    assert_eq!(scale(&[far]), None);
    assert_eq!(scale(&[]), None);
}

/// What `step` submitted from `count` emitters on one object at the eye, each
/// of its own attachment.
fn submitted(count: usize) -> usize {
    let world = stepped(count, &LevelThrottles::default());
    assert!(!world.pool.is_empty(), "the submitted emitters spawned");
    world.submitted.len()
}

/// A world of `count` such emitters after one step.
fn stepped(count: usize, throttles: &LevelThrottles) -> CheapParticleWorld {
    stepped_seen(count, throttles, None)
}

/// [`stepped`], the views having collected `seen`.
fn stepped_seen(count: usize, throttles: &LevelThrottles, seen: Option<Vec<ObjectIndex>>) -> CheapParticleWorld {
    let definition = Arc::new(definition());
    let carried = (0..count)
        .map(|index| Carried {
            definition: Arc::clone(&definition),
            at: MarkerAt { object: ObjectIndex(0), marker: None, node: 0, local: IDENTITY_TRANSFORM, follow: Follow::Node },
            scales: Scales { primary: FunctionName::NONE, secondary: FunctionName::NONE },
            change_color: None,
            source: CarriedSource::Attachment { index: index as u16 },
            policy: AttachmentPolicy::default(),
        })
        .collect();
    let mut world = CheapParticleWorld { library: Some(Arc::new(library())), carried, seen, ..CheapParticleWorld::default() };
    let kit = documents(GameId::HaloReach, Vec::new());
    let objects = LevelObjects { game: GameId::HaloReach, objects: vec![test_placed_object(0, "", IDENTITY_TRANSFORM)], ..LevelObjects::default() };
    let states = ObjectStates::new(Arc::new(objects), &ObjectClips::new(&kit.tags()));
    let eyes = [View::default()];
    let moment = ObjectMoment { time: 1.0, dt: 1.0 / 60.0, step: WorldClock::new(30.0).advance_ticks(0), eyes: &eyes };
    world.step(&WorldStep {
        states: &states,
        started: &StartedEffects::default(),
        around: &GridSurroundings { floor: -1.0e6 },
        moment,
        throttles,
        heap: &ParticleHeap::default(),
    });
    world
}

/// The emitter of an effect that no view's PVS has is not submitted (Halo 4
/// Sapien 0x140648D50, 0x140653A90).
#[test]
fn a_hidden_halo_4_effect_submits_no_emitter() {
    for game in [GameId::Halo4, GameId::Halo2Amp] {
        let submitted = |in_view| {
            let kind = EffectPartKind::CheapEmitter(Arc::new(definition()));
            let (started, time) = crate::effects::effects::started::tests::part_in_view(game, kind, in_view);
            let mut world = CheapParticleWorld { library: Some(Arc::new(library())), ..CheapParticleWorld::default() };
            let objects = LevelObjects { game, ..LevelObjects::default() };
            let eyes = [View::default()];
            world.step(&WorldStep {
                states: &ObjectStates::new(Arc::new(objects), &ObjectClips::new(&documents(game, Vec::new()).tags())),
                started: &started,
                around: &GridSurroundings { floor: -1.0e6 },
                moment: ObjectMoment { time, dt: 1.0 / 60.0, step: WorldClock::new(60.0).advance_ticks(0), eyes: &eyes },
                throttles: &LevelThrottles::default(),
                heap: &ParticleHeap::default(),
            });
            world.submitted.len()
        };
        assert_eq!((submitted(true), submitted(false)), (1, 0), "{game}");
    }
}

/// The level's `disable cheap particles`: nothing spawns, runs or draws.
#[test]
fn a_throttled_level_has_no_cheap_particles() {
    let mut throttles = LevelThrottles::default();
    throttles.set.flags.disable_cheap_particles = true;
    let world = stepped(3, &throttles);
    assert!(world.steps().is_empty() && world.slots_shown(&|_| true).is_empty() && !world.moves());
}

/// The game drops what is past 200 emitters a frame, the room of an array
/// (Reach MCC 0x1403E7E10); here they all spawn.
#[test]
fn every_emitter_spawns_a_frame() {
    assert_eq!(submitted(3), 3);
    assert_eq!(submitted(250), 250);
}

/// What no view collected submits nothing.
#[test]
fn an_object_no_view_collected_submits_no_emitter() {
    let submitted = |seen| stepped_seen(3, &LevelThrottles::default(), seen).submitted.len();
    assert_eq!(submitted(Some(vec![ObjectIndex(0)])), 3);
    assert_eq!(submitted(Some(Vec::new())), 0);
    assert_eq!(submitted(Some(vec![ObjectIndex(1)])), 0, "another object");
    assert_eq!(submitted(None), 3, "a preview has no walk");
}

/// `effects_submit_cheap_attachments` passes over an effect that no view's PVS
/// has (Reach Sapien 0x1405C84B0).
#[test]
fn an_effect_out_of_view_submits_no_emitter() {
    let submitted = |in_view| {
        let (started, time) = started_in_view(EffectPartKind::CheapEmitter(Arc::new(definition())), in_view);
        let mut world = CheapParticleWorld { library: Some(Arc::new(library())), ..CheapParticleWorld::default() };
        let objects = LevelObjects { game: GameId::HaloReach, ..LevelObjects::default() };
        let eyes = [View::default()];
        world.step(&WorldStep {
            states: &ObjectStates::new(Arc::new(objects), &ObjectClips::new(&documents(GameId::HaloReach, Vec::new()).tags())),
            started: &started,
            around: &GridSurroundings { floor: -1.0e6 },
            moment: ObjectMoment { time, dt: 1.0 / 60.0, step: WorldClock::new(60.0).advance_ticks(0), eyes: &eyes },
            throttles: &LevelThrottles::default(),
            heap: &ParticleHeap::default(),
        });
        world.submitted.len()
    };
    assert_eq!((submitted(true), submitted(false)), (1, 0));
}

/// An object's own emitter is submitted at intensity 1 whatever its object's
/// light (`c_object_renderer::render_object_attachments`: Reach Sapien
/// 0x140BDCA0B, Halo 4 0x140C9B157, Halo 2 Anniversary 0x140C9E3D7); only an
/// effect's lightprobe gives another. Control: Halo 4's default sample is not 1.
#[test]
fn an_objects_own_emitter_is_lit_at_one() {
    for game in [GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp] {
        let definition = Arc::new(definition());
        let carried = vec![Carried {
            definition,
            at: MarkerAt { object: ObjectIndex(0), marker: None, node: 0, local: IDENTITY_TRANSFORM, follow: Follow::Node },
            scales: Scales { primary: FunctionName::NONE, secondary: FunctionName::NONE },
            change_color: None,
            source: CarriedSource::Attachment { index: 0 },
            policy: AttachmentPolicy::default(),
        }];
        let mut world = CheapParticleWorld { library: Some(Arc::new(library())), carried, ..CheapParticleWorld::default() };
        let kit = documents(game, Vec::new());
        let objects = LevelObjects { game, objects: vec![test_placed_object(0, "", IDENTITY_TRANSFORM)], ..LevelObjects::default() };
        let mut states = ObjectStates::new(Arc::new(objects), &ObjectClips::new(&kit.tags()));
        states.set_light(ObjectIndex(0), crate::render::render_objects_static_lighting::studio_light(game, 0.0));
        let eyes = [View::default()];
        let moment = ObjectMoment { time: 1.0, dt: 1.0 / 60.0, step: WorldClock::new(30.0).advance_ticks(0), eyes: &eyes };
        world.step(&WorldStep {
            states: &states,
            started: &StartedEffects::default(),
            around: &GridSurroundings { floor: -1.0e6 },
            moment,
            throttles: &LevelThrottles::default(),
            heap: &ParticleHeap::default(),
        });
        let intensities: Vec<f32> = world.submitted.iter().map(|(_, at)| at.intensity).collect();
        assert_eq!(intensities, vec![1.0], "{game:?}");
    }
    assert_ne!(crate::render::render_exposure::effect_probe_intensity(None), 1.0);
}
