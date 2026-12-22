use super::*;
use crate::effects::cheap_particles_reach::{
    CheapEmitterDefinition, CheapTexels, CheapTurbulence, CheapType,
};
use crate::effects::effects::{EffectTimes, EventTime};
use blam_tags::BlobFunction;

const VIEW: ViewFrame = ViewFrame {
    eye: [1.0, 2.0, 3.0],
    forward: [1.0, 0.0, 0.0],
    right: [0.0, 1.0, 0.0],
    up: [0.0, 0.0, 1.0],
};

fn library(halo4: bool) -> CheapLibrary {
    let texels = CheapTexels {
        width: 2,
        height: 2,
        texels: vec![
            [0.25, 0.5, 0.75, 1.0],
            [0.5, 0.75, 1.0, 0.25],
            [0.75, 1.0, 0.25, 0.5],
            [1.0, 0.25, 0.5, 0.75],
        ],
    };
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
        random: texels.clone(),
        turbulence: vec![CheapTurbulence {
            texels,
            rates: [0.125, -0.75, 0.125, -0.21875],
            centered: halo4,
        }],
        render: None,
        turbulence_per_type: halo4,
        type_offset: if halo4 { 128 } else { 0 },
    }
}

fn emitter(library: Arc<CheapLibrary>) -> CheapEmitterAt {
    let texels = Arc::new(library.random.clone());
    CheapEmitterAt {
        object: 0,
        node: 0,
        position: [3.0, -4.0, 2.0],
        forward: [1.0, 0.0, 0.0],
        up: [0.0, 0.0, 1.0],
        only_under: None,
        scale_by: String::new(),
        secondary_by: String::new(),
        scaled: false,
        b_scaled: false,
        times: Arc::new(EffectTimes {
            events: vec![EventTime::of([0.0; 2], [4.0; 2])],
            loop_start: 0,
            parallel: true,
            once: false,
            offset: 0.0,
            rolls: None,
        }),
        event: 0,
        definition: Arc::new(CheapEmitterDefinition {
            correlate: false,
            position_local: true,
            velocity_local: true,
            normalize: false,
            rotate_up: true,
            spawn_rate: Arc::new(BlobFunction::new_constant(3104.0).into()),
            input: String::new(),
            range: String::new(),
            lod: [0.0, 1.0],
            parameters: [
                [1.0, 0.25, 0.5, 63.0],
                [0.25, 0.5, 1.0, 2.0],
                [0.25, 0.5, 16.0, 4.0],
                [0.0; 4],
                [-(library.type_offset as f32), 0.0, 0.0, 0.0],
            ],
            lighting: [1.0, 0.0, -11.0, 11.0],
            position: Arc::clone(&texels),
            velocity: texels,
            library,
        }),
        follow: Default::default(),
        intensity: 1.0,
        needs_duration: true,
        objectless: false,
    }
}

fn float_bits(value: f32) -> u32 {
    if value.is_nan() { f32::NAN.to_bits() } else { value.to_bits() }
}

fn draw_slots(field: &CheapField) -> Vec<usize> {
    let mut slots = Vec::new();
    field.each_draw_particle(|index, _| slots.push(index));
    slots
}

fn assert_same(dense: &CheapField, sparse: &CheapField, library: &CheapLibrary) {
    assert_eq!(dense.clock, sparse.clock);
    assert_eq!(dense.cursor, sparse.cursor);
    assert_eq!(dense.phases.len(), sparse.phases.len());
    for (a, b) in dense.phases.iter().zip(&sparse.phases) {
        assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
    }
    assert_eq!(dense.random, sparse.random);
    assert_eq!(dense.particles.len(), sparse.particles.len());
    let particle_bits = |p: CheapParticle| {
        (p.position.map(float_bits), float_bits(p.age), p.velocity.map(float_bits),
         float_bits(p.delta_age), p.parameters)
    };
    for (index, (&dense, &sparse)) in dense.particles.iter().zip(&sparse.particles).enumerate() {
        assert_eq!(particle_bits(dense), particle_bits(sparse), "ring slot {index}");
    }
    assert_eq!(draw_slots(dense), draw_slots(sparse));
    let vertex_bits = |vertex: CheapVertex| {
        (vertex.place.map(float_bits), vertex.texcoord.map(float_bits), vertex.color.map(float_bits))
    };
    assert!(dense.vertices(library, &VIEW).into_iter().map(vertex_bits)
        .eq(sparse.vertices(library, &VIEW).into_iter().map(vertex_bits)));
}

#[test]
fn sparse_age_tests_and_manual_edits_match_dense() {
    let library = library(true);
    let seed_field = || {
        let mut field = CheapField::fresh(0);
        for (slot, age, delta_age) in [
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
        ] {
            field.particles[slot] = CheapParticle {
                position: [slot as f32, 0.0, 0.0],
                age,
                delta_age,
                parameters: [i8::MIN, 1, 63, 0],
                ..EMPTY
            };
        }
        field
    };
    let mut dense = seed_field();
    let mut sparse = seed_field().into_sparse();
    assert_same(&dense, &sparse, &library);
    for dt in [2.0, -0.125, f32::NAN] {
        dense.update(&library, dt);
        sparse.0.update(&library, dt);
        assert_same(&dense, &sparse, &library);
        assert_eq!(draw_slots(&sparse), [0, 1, 63, 64, 65, 4095, MOST_PARTICLES - 1]);
        assert_eq!(sparse.vertices(&library, &VIEW).len(), 7 * 6);
        assert_eq!(sparse.particles[0].age, 1.0);
        assert_eq!(sparse.particles[1].age, -1.0);
        assert!(sparse.particles[4095].age.is_nan());
    }

    let mut edited = sparse.into_dense();
    edited.particles.swap(0, 4096);
    edited.particles[0].age = 0.125;
    edited.particles[64] = EMPTY;
    dense.particles.clone_from(&edited.particles);
    let mut sparse = edited.into_sparse();
    dense.update(&library, 0.25);
    sparse.0.update(&library, 0.25);
    assert_same(&dense, &sparse, &library);
    assert_eq!(draw_slots(&sparse), [0, 1, 63, 65, 4095, 4096, MOST_PARTICLES - 1]);

    let mut edited = sparse.into_dense();
    edited.particles.push(edited.particles[0]);
    dense.particles.clone_from(&edited.particles);
    let mut sparse = edited.into_sparse();
    dense.update(&library, 0.125);
    sparse.0.update(&library, 0.125);
    assert_same(&dense, &sparse, &library);
    assert_eq!(draw_slots(&sparse).last(), Some(&MOST_PARTICLES));
}

#[test]
fn sparse_advance_matches_dense_through_wrap_expiry_and_resets() {
    for halo4 in [false, true] {
        let library = Arc::new(library(halo4));
        let emitters = [emitter(Arc::clone(&library))];
        let start = || {
            let mut field = CheapField::fresh(1);
            field.clock = SimClock::starting_at(0.0, 1);
            field.cursor = MOST_PARTICLES - 2;
            field.particles[MOST_PARTICLES - 1] = CheapParticle {
                age: 1.0,
                parameters: [(-library.type_offset) as i8, 1, 63, 0],
                ..EMPTY
            };
            field
        };
        let mut dense = start();
        let mut sparse = start().into_sparse();
        let (mut dense_onsets, mut sparse_onsets) = (EffectOnsets::default(), EffectOnsets::default());
        let mut advance = |time, load, shown| {
            let frame = SimFrame { bones: None, eye: VIEW.eye, time, load };
            dense.advance(&emitters, &[shown], |_| None, &mut dense_onsets, frame);
            sparse.advance(&emitters, &[shown], |_| None, &mut sparse_onsets, frame);
            assert_same(&dense, &sparse, &library);
            (sparse.cursor, draw_slots(&sparse).len())
        };
        let (first_cursor, first_live) = advance(1.0 / 64.0, 1, true);
        assert!((46..=47).contains(&first_cursor));
        assert_eq!(first_live, first_cursor + 2);
        // Continue long enough to overwrite every slot, with varying view dt.
        for step in 2..=180 {
            let offset = if step % 2 == 0 { 0.25 } else { 0.0 };
            advance((step as f32 + offset) / 64.0, 1, true);
        }
        let (cursor, live) = advance(3.0, 1, false);
        assert!((400..first_cursor + 600).contains(&cursor), "second wrap");
        assert_eq!(live, 0, "expired particles disappear after hiding the emitter");
        assert!(advance(1.0, 1, true).1 > 0, "rewind and pre-roll");
        assert_eq!(advance(1.0, 2, false), (0, 0), "a different load clears the field");
        assert!(advance(1.03125, 2, true).1 > 0);
    }
}
