use std::sync::Arc;

use blam_tags::tag_function::FunctionType;

use super::*;
use crate::effects::cheap_particles_reach::{CheapTexels, CheapTurbulence, CheapType};
use crate::effects::surroundings::GridSurroundings;
use crate::math::function_definitions::clamped_function;
use crate::objects::object_functions::names::FunctionName;

const VIEW: ViewFrame = ViewFrame {
    eye: [1.0, 2.0, 3.0],
    forward: [1.0, 0.0, 0.0],
    right: [0.0, 1.0, 0.0],
    up: [0.0, 0.0, 1.0],
};

/// A floor no particle of these tests falls to.
const DEEP: GridSurroundings = GridSurroundings { floor: -1.0e6 };

fn library(halo4: bool) -> CheapLibrary {
    let texels = Arc::new(CheapTexels {
        width: 2,
        height: 2,
        texels: vec![
            [0.25, 0.5, 0.75, 1.0],
            [0.5, 0.75, 1.0, 0.25],
            [0.75, 1.0, 0.25, 0.5],
            [1.0, 0.25, 0.5, 0.75],
        ],
    });
    CheapLibrary {
        names: vec!["test".into()],
        types: vec![CheapType {
            rows: [
                [0.125, 0.5, 0.75, 0.0625],
                [0.0; 4],
                [0.5, 0.25, 0.75, 1.0],
                [0.25, 1.5, 0.0, 2.0],
                [0.5, 0.75, 1.0, -1.0],
            ],
            texture: 3,
        }],
        random: Arc::clone(&texels),
        turbulence: vec![CheapTurbulence { texels, rates: [0.125, -0.75, 0.125, -0.21875], centered: halo4 }],
        render: None,
        turbulence_per_type: halo4,
        type_offset: if halo4 { 128 } else { 0 },
    }
}

fn emitter(library: &CheapLibrary) -> CheapEmitterDefinition {
    CheapEmitterDefinition {
        correlate: false,
        position_local: true,
        velocity_local: true,
        normalize: false,
        rotate_up: false,
        spawn_rate: Arc::new(clamped_function(FunctionType::Constant, 1.0).expect("a constant")),
        input: FunctionName::NONE,
        range: FunctionName::NONE,
        lod: [0.0, 1.0],
        parameters: [
            [1.0, 0.25, 0.5, 63.0],
            [0.25, 0.5, 1.0, 2.0],
            [0.25, 0.5, 16.0, 4.0],
            [0.0; 4],
            [-(library.type_offset as f32), 0.0, 0.0, 0.0],
        ],
        lighting: [1.0, 0.0, -11.0, 11.0],
        position: Arc::clone(&library.random),
        velocity: Arc::clone(&library.random),
    }
}

const AT: CheapSubmission =
    CheapSubmission { position: [3.0, -4.0, 2.0], forward: [1.0, 0.0, 0.0], up: [0.0, 0.0, 1.0], scale: 1.0, intensity: 1.0 };

/// A field with its slots.
fn field() -> CheapField {
    CheapField { particles: vec![EMPTY; MOST_PARTICLES], ..CheapField::default() }
}

fn put(field: &mut CheapField, slot: usize, particle: CheapParticle) {
    field.particles[slot] = particle;
    field.slots.write(slot, particle.age);
}

fn bits(particle: &CheapParticle) -> ([u32; 3], u32, [u32; 3], u32, [i8; 4]) {
    let float = |value: f32| if value.is_nan() { f32::NAN.to_bits() } else { value.to_bits() };
    (particle.position.map(float), float(particle.age), particle.velocity.map(float), float(particle.delta_age), particle.parameters)
}

/// One update that looks at every slot, as the card's does, with the
/// transforms the field worked out for the same step.
fn update_all(particles: &mut [CheapParticle], transforms: &[[f32; 4]], library: &CheapLibrary, dt: f32) {
    for (index, particle) in particles.iter_mut().enumerate() {
        if particle.age.abs() < 1.0 {
            update_particle(particle, index, library, transforms, &DEEP, None, dt.min(MOST_SHADER_STEP));
        }
    }
}

fn assert_same(field: &CheapField, every: &[CheapParticle], library: &CheapLibrary) {
    for (index, (one, other)) in field.particles.iter().zip(every).enumerate() {
        assert_eq!(bits(one), bits(other), "ring slot {index}");
    }
    let drawn: Vec<usize> = every.iter().enumerate().filter(|(_, particle)| particle.age.is_nan() || particle.age.abs() <= 1.0).map(|(slot, _)| slot).collect();
    assert_eq!(field.slots.draw.iter().collect::<Vec<_>>(), drawn);
    let mut vertices = Vec::new();
    field.vertices(library, &VIEW, &mut vertices);
    assert_eq!(vertices.len(), drawn.len() * 6);
}

/// The slots looked at are the ones that live: ages at both bounds and those
/// that are no number are drawn and never moved.
#[test]
fn only_the_slots_that_live_are_looked_at() {
    let library = library(true);
    let mut field = field();
    let slots = [
        (0, 0.5, 1.0),
        (1, -0.5, 1.0),
        (63, 1.0, 5.0),
        (64, -1.0, 5.0),
        (65, f32::NAN, 5.0),
        (4095, 0.25, f32::NAN),
        (4096, 0.75, 1.0),
        (4097, -0.75, 1.0),
        (6000, f32::INFINITY, 5.0),
        (MOST_PARTICLES - 1, -0.0, 1.0),
    ];
    for (slot, age, delta_age) in slots {
        let particle = CheapParticle { position: [slot as f32, 0.0, 0.0], age, delta_age, parameters: [i8::MIN, 1, 63, 0], ..EMPTY };
        put(&mut field, slot, particle);
    }
    let mut every = field.particles.clone();
    assert_same(&field, &every, &library);
    for dt in [2.0, -0.125, f32::NAN] {
        field.update(&library, &DEEP, None, dt);
        update_all(&mut every, &field.transforms, &library, dt);
        assert_same(&field, &every, &library);
        assert_eq!(field.slots.draw.iter().collect::<Vec<_>>(), [0, 1, 63, 64, 65, 4095, MOST_PARTICLES - 1]);
        assert_eq!((field.particles[0].age, field.particles[1].age), (1.0, -1.0));
        assert!(field.particles[4095].age.is_nan());
    }
}

/// The ring goes round and writes over whatever is there, what lived its time
/// is gone from the picture, and a cleared field has nothing.
#[test]
fn the_ring_goes_round_and_what_is_dead_goes() {
    const DT: f32 = 1.0 / 64.0;
    const EACH: usize = 48;
    for halo4 in [false, true] {
        let library = library(halo4);
        let emitter = emitter(&library);
        let mut field = CheapField::default();
        assert!(field.is_empty());
        let mut random = Random(977);
        for _ in 0..200 {
            field.update(&library, &DEEP, None, DT);
            field.spawn(&library, &emitter, &AT, EACH, DT, &mut random);
            let every = field.particles.clone();
            assert_same(&field, &every, &library);
        }
        assert_eq!(field.cursor, 200 * EACH % MOST_PARTICLES);
        let (mut every, mut steps) = (field.particles.clone(), 0);
        while !field.is_empty() {
            field.update(&library, &DEEP, None, DT);
            update_all(&mut every, &field.transforms, &library, DT);
            assert_same(&field, &every, &library);
            steps += 1;
        }
        // Each lives a 17th to a 20th of a second.
        assert!((3..=5).contains(&steps), "{steps} steps");
        field.spawn(&library, &emitter, &AT, 1, DT, &mut random);
        assert!(!field.is_empty());
        field.clear();
        assert!(field.is_empty() && field.cursor == 0);
    }
}

/// A particle that falls on the floor bounces, or rests on it and stays there,
/// and one whose type has no `depth_range` falls through.
#[test]
fn a_particle_lands_on_the_floor() {
    const {
        assert!(COLLISION_TEST.structure);
        assert!(!COLLISION_TEST.media);
    }
    assert_eq!(COLLISION_TEST.objects, ObjectKinds::NONE, "the emitting object cannot catch its own particles");
    let floor = GridSurroundings::default();
    let falling = |range: f32, elasticity: f32| {
        let mut library = library(true);
        library.turbulence.clear();
        library.types[0].rows[PHYSICS] = [0.0; 4];
        library.types[0].rows[COLLISION] = [range, elasticity, 0.0, 0.0];
        let mut field = field();
        let particle = CheapParticle { position: [0.0, 0.0, 0.01], age: 0.01, velocity: [0.0, 0.0, -1.0], delta_age: 0.5, parameters: [i8::MIN, 0, 63, 0] };
        put(&mut field, 0, particle);
        for _ in 0..3 {
            field.update(&library, &floor, None, 1.0 / 60.0);
        }
        field.particles[0]
    };
    let bounced = falling(1.0, 0.5);
    assert!(bounced.velocity[2] > 0.0 && bounced.position[2] > 0.0 && bounced.age > 0.0, "{bounced:?}");
    let rests = falling(1.0, 0.0);
    assert!(rests.age < 0.0 && rests.position[2].abs() < 1e-5, "{rests:?}");
    let through = falling(0.0, 0.5);
    assert!(through.position[2] < 0.0 && through.velocity[2] == -1.0, "{through:?}");
}

#[test]
fn a_rendered_surface_bounces_kills_and_wakes_cheap_particles() {
    use crate::camera::camera_rules::CameraRules;
    use crate::camera::flying_camera::FlyingCamera;
    use super::super::CheapCollisionSurface;

    let view = FlyingCamera::default().view(&CameraRules::HALO4, [1, 1]);
    let place = |distance| plus(view.position, scaled(view.forward, distance));
    let [_, _, z, w] = view.clip(place(2.0));
    let mut texel = [0; 8];
    texel[..4].copy_from_slice(&(z / w).to_ne_bytes());
    // Encoded [0, 0, 1] in the camera basis points back toward the camera.
    texel[4..].copy_from_slice(&(512u32 | (512 << 10)).to_ne_bytes());
    let source = CheapCollisionSurface::default();
    source.publish(source.generation(), 4, 7, view, [1, 1], &texel);
    let surface = source.for_view(&view, 5).expect("a completed and matching capture");
    assert!(source.for_view(&view, 8).is_none());

    let mut library = library(true);
    library.turbulence.clear();
    library.types[0].rows[PHYSICS] = [0.0; 4];
    library.types[0].rows[COLLISION] = [0.1, 0.5, 0.0, 1.0];
    let particle = |distance, age, speed| CheapParticle {
        position: place(distance),
        age,
        velocity: scaled(view.forward, speed),
        delta_age: 0.5,
        parameters: [i8::MIN, 0, 63, 0],
    };

    // The fallback has no surface here: only the captured depth can bounce it.
    let mut field = field();
    put(&mut field, 0, particle(2.10, 0.2, 1.0));
    put(&mut field, 1, particle(2.10, 0.2, -1.0));
    put(&mut field, 2, particle(2.25, 0.2, 1.0));
    put(&mut field, 3, particle(1.96, -0.2, 0.0));
    field.update(&library, &DEEP, Some(&surface), 0.01);
    let [bounced, leaving, behind, resting] = &field.particles[..4] else { panic!("four occupied slots") };
    assert!(dot(bounced.velocity, view.forward) < -0.49);
    assert!(view.depth_of(bounced.position) < 2.0);
    assert_eq!(bounced.parameters[0], i8::MIN + 1);
    assert_eq!(leaving.age, 2.0);
    assert_eq!(behind.velocity, view.forward);
    assert!(resting.age > 0.0);

    let generation = source.generation();
    source.invalidate();
    source.publish(generation, 5, 8, view, [1, 1], &texel);
    assert!(source.for_view(&view, 5).is_none());
}

#[test]
fn an_oversized_submission_advances_the_shared_ring_only_by_its_remainder() {
    let library = Arc::new(library(true));
    let emitter = emitter(&library);
    let mut world = super::super::CheapParticleWorld {
        library: Some(Arc::clone(&library)),
        ..Default::default()
    };
    let mut random = Random(39);
    let mut vertices = Vec::new();
    let view = super::super::View::default();
    world.vertices(&view, &mut vertices);
    assert!(vertices.is_empty());

    world.field.spawn(&library, &emitter, &AT, MOST_PARTICLES * 2 + 3, 1.0 / 60.0, &mut random);
    let next = CheapSubmission { position: [30.0, 40.0, 20.0], ..AT };
    world.field.spawn(&library, &emitter, &next, 1, 1.0 / 60.0, &mut random);
    assert_eq!(world.field.cursor, 4);
    assert!(world.field.particles[3].position[0] > 20.0);
    assert!(world.field.particles[4].position[0] < 10.0);
    world.vertices(&view, &mut vertices);
    assert_eq!(vertices.len(), MOST_PARTICLES * 6);
}

/// The pool is shared by every view: a view that hides an object's type
/// leaves out what that object's emitters spawned, and keeps the rest and
/// what no object spawned. Control: shown, all are drawn.
#[test]
fn a_hidden_objects_cheap_particles_leave_that_views_quads() {
    let library = library(false);
    let emitter = emitter(&library);
    let mut random = Random::seeded(&[7]);
    let mut field = field();
    for owner in [Some(ObjectIndex(1)), Some(ObjectIndex(2)), None] {
        field.owner = owner;
        field.spawn(&library, &emitter, &AT, 2, 1.0 / 60.0, &mut random);
    }
    let quads = |shown: &dyn Fn(ObjectIndex) -> bool| {
        let mut out = Vec::new();
        field.vertices_where(&library, &VIEW, shown, &mut out);
        out.len() / 6
    };
    let all = quads(&|_| true);
    assert!(all > 0);
    let mut control = Vec::new();
    field.vertices(&library, &VIEW, &mut control);
    assert_eq!(control.len() / 6, all, "control: everything");
    let without_one = quads(&|object| object != ObjectIndex(1));
    assert!(without_one < all && without_one > 0, "{without_one} of {all}");
    assert!(quads(&|_| false) < without_one, "only what no object spawned stays");
}
