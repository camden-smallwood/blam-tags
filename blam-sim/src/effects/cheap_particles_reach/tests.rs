//! What the world submits each frame, against Reach MCC Sapien's `add_emitter`
//! (0x1405B9E20): the Manhattan distance from the eye (0x1405B9E76..
//! 0x1405B9EC6) fades the scale, nothing at no scale is added (0x1405B9EE5),
//! and past 200 emitters a frame (`cmp eax, 0C8h` at 0x1405B9EF2) the rest are
//! dropped with "too many cheap particle emitters".

use std::sync::Arc;

use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use blam_tags::tag_function::FunctionType;

use super::*;
use crate::animations::clip_poses::ObjectClips;
use crate::effects::effects::started::StartedEffects;
use crate::effects::particles::collision_heap::ParticleHeap;
use crate::effects::surroundings::GridSurroundings;
use crate::game::world_clock::WorldClock;
use crate::math::function_definitions::clamped_function;
use crate::objects::object_attachments::Scales;
use crate::objects::object_definitions::AttachmentPolicy;
use crate::objects::object_functions::names::FunctionName;
use crate::objects::object_markers::{Follow, MarkerAt};
use crate::objects::object_placement::{LevelObjects, test_placed_object};
use crate::objects::object_states::{ObjectMoment, ObjectStates};
use crate::render::rasterizer_performance_throttles::LevelThrottles;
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
        types: vec![CheapType { rows, texture: 0 }],
        random: texels(vec![[0.5; 4]]),
        turbulence: vec![CheapTurbulence { texels: texels(vec![[0.0; 4]]), rates: [0.0; 4], centered: false }],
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
    let near = attached(&definition, [1.0, 1.0, 1.0], 0.5).submission(eye, 0.0, true).expect("near, whole");
    assert_eq!(near.scale, 0.5, "the effect's scale, unfaded");
    assert_eq!((near.position, near.forward, near.up), ([1.0, 1.0, 1.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]));
    let faded = attached(&definition, [3.0, -4.0, 0.0], 1.0).submission(eye, 0.0, true).expect("in the fade");
    assert!((faded.scale - 0.6).abs() < 1e-6, "7 away by Manhattan distance, not 5: {}", faded.scale);
    assert!(attached(&definition, [6.0, 6.0, 0.0], 1.0).submission(eye, 0.0, true).is_none(), "12 away, past the fade");
    assert!(attached(&definition, [1.0, 1.0, 1.0], 0.0).submission(eye, 0.0, true).is_none(), "its effect is off");
}

/// What `step` submitted from `count` emitters on one object at the eye, each
/// of its own attachment.
fn submitted(count: usize) -> usize {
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
    let mut world = CheapParticleWorld { library: Some(Arc::new(library())), carried, ..CheapParticleWorld::default() };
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
        throttles: &LevelThrottles::default(),
        heap: &ParticleHeap::default(),
    });
    assert!(!world.field.is_empty(), "the submitted emitters spawned");
    world.submitted.len()
}

/// At most 200 emitters a frame are submitted; the rest are dropped.
#[test]
fn no_more_than_200_emitters_spawn_a_frame() {
    assert_eq!(submitted(3), 3);
    assert_eq!(submitted(MOST_EMITTERS), 200);
    assert_eq!(submitted(250), 200);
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
