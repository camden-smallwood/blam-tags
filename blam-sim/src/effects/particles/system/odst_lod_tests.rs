use super::*;
use crate::effects::effects::{EffectOnsets, object_effects};
use crate::effects::particles::{ParticleDraw, ParticleField, ParticleInput, ParticleState, ParticleThrottle, SEEDS, SimFrame};
use crate::objects::object_functions::FunctionValues;
use crate::tag_files::test_kits::{kit_loader, kit_source};
use blam_tags::game::GameId;

fn system_from_effect(reader: &TagLoader, path: &str, index: usize) -> ParticleSystem {
    let effect = reader.load(path, "effect", *b"effe").expect("load ODST effect");
    let event = elements(effect.root(), "events")[0];
    let system = elements(event, "particle systems")[index];
    let parts = read_system_parts(reader, system, effect_size_scale(effect.root())).expect("load particle system");
    // Keep the real particle properties; run the isolated system at the
    // origin in a long event so the samples don't depend on the level clock.
    let mut placed = ParticleSystem::placed(
        parts,
        (&MarkerFrame::ORIGIN, 0, &RenderModelPreviewMarker::default()),
        0,
        (Arc::new(EffectTimes::of_events(&[([0.0; 2], [100.0; 2])], true)), 0),
        0.0,
    );
    placed.child = false;
    placed
}

#[test]
fn odst_sc100_escape_pod_smoke_draw_uses_the_stepped_lod_for_alpha() {
    let Some(source) = kit_source(GameId::Halo3Odst) else { return };
    // sc100 / set_050 effect scenery[0], attachment's event 0/system 0/emitter 0.
    let path = r"levels\atlas\sc100\fx\dare_pod_smoke_main";
    let reader = kit_loader(&source);
    let scenery = reader.load(path, "effect_scenery", *b"efsc").expect("load the escape pod smoke object");
    let attachment = object_effects(&reader, &scenery).into_iter().find(|effect| effect.path == path).expect("find the smoke attachment");
    let mut smoke = system_from_effect(&reader, &attachment.path, 0);
    smoke.emitters.truncate(1);
    let alpha = &smoke.emitters[0].alpha;
    assert_eq!((alpha.input, alpha.range, alpha.modifier, alpha.adds),
        (ParticleInput::Age, ParticleInput::EffectA, ParticleInput::Lod, Some(false)));
    // The age curve has a plateau of 0.35 and a second curve of zero.
    // The attachment's `on` is the range variable between the two.
    assert_eq!(attachment.scale_by, "on");
    smoke.scale_by = attachment.scale_by;
    smoke.secondary_by = attachment.secondary_by;
    let values = FunctionValues::from([("on".into(), 0.5)]);
    let smoke = Arc::new(smoke);
    let mut field = ParticleField::default();
    field.throttle = ParticleThrottle::of(0.5, false);
    let view = ViewFrame { eye: [-20.0, 0.0, 0.0], forward: [1.0, 0.0, 0.0], right: [0.0, 1.0, 0.0], up: [0.0, 0.0, 1.0] };
    let time = 2.0;
    field.advance(std::slice::from_ref(&smoke), |_| Some(&values), &mut EffectOnsets::default(), SimFrame { bones: None, eye: view.eye, time, load: 1 }, 0.0);
    assert!((field.stepped_lod(0) - 0.5).abs() < 1e-6);

    let location = smoke.location_state(([0.0; 3], None), Some(&values), view.eye, time, 0.0);
    let reference = ParticleState { age: 0.5, seeds: [0.5; SEEDS], ..location };
    let alpha_at_mid_seed = smoke.emitters[0].alpha.scalar(&reference);
    assert!((alpha_at_mid_seed - 0.175).abs() < 1e-6, "authored alpha on the plateau: {alpha_at_mid_seed} at {reference:?}");
    let count = field.particle_count(0);
    assert!(count > 0, "the smoke must have live particles at {time}s, effect A {}", location.effect_a);
    let draw = ParticleDraw { values: Some(&values), bones: None, view: &view, lighting: &[[0.0; 4]; 10], time, onset: 0.0, stops: 0.0, diffuse: [1.0; 3] };
    let scaled = field.vertices(0, &smoke, draw);
    // Same particles and view, with the old raw-distance draw as control.
    let unscaled = ParticleSystem { lod_scaling: LodScaling::Distance, ..(*smoke).clone() };
    let control = field.vertices(0, &unscaled, draw);
    assert!(
        control.iter().any(|vertex| vertex.color[3] > 0.0) && scaled.iter().any(|vertex| vertex.color[3] > 0.0),
        "no visible smoke at {time}s: {count} particles, corners scaled/control {}/{}, near [{}, {}], edge {:?}; first particle {:?}",
        scaled.len(), control.len(), smoke.near_range, smoke.near_cutoff, smoke.look.edge_fade,
        field.running[0][0].particles.first().map(|particle| {
            let state = particle.state(location);
            let emitter = &smoke.emitters[0];
            (
                particle.age,
                particle.position,
                particle.sheltered,
                emitter.size.scalar(&state) * emitter.scale.scalar(&state),
                emitter.alpha.scalar(&state),
                smoke.look.alpha.scalar(&state),
            )
        }),
    );
    assert_eq!(scaled.len(), control.len());
    for (vertex, control) in scaled.iter().zip(control) {
        assert!((vertex.color[3] - 0.5 * control.color[3]).abs() < 1e-6,
            "smoke alpha {} vs control {}", vertex.color[3], control.color[3]);
    }
}

#[test]
fn odst_lockout_smokestack_and_020_base_falling_stream_use_the_authored_lod_gates() {
    let Some(source) = kit_source(GameId::Halo3Odst) else { return };
    let reader = kit_loader(&source);
    let stepped_lod = |system, distance: f32| {
        let mut field = ParticleField::default();
        field.throttle = ParticleThrottle::of(0.5, false);
        field.advance(&[Arc::new(system)], |_| None, &mut EffectOnsets::default(), SimFrame { bones: None, eye: [-distance, 0.0, 0.0], time: 0.0, load: 1 }, 0.0);
        field.stepped_lod(0)
    };
    // Lockout effect scenery[2], event 0 systems 0 and 1.
    for index in 0..2 {
        let smoke = system_from_effect(&reader, r"levels\dlc\lockout\fx\smokestack\smokestack", index);
        let [_, far, _, far_feather] = smoke.lod_band().unwrap();
        assert_eq!((far, far_feather, smoke.offscreen.lod_unscaled), (75.0, 25.0, true));
        assert!((stepped_lod(smoke.clone(), 32.0) - 0.44).abs() < 1e-6);
        assert_eq!(stepped_lod(smoke, 38.0), 0.0);
    }
    // 020_base / zone 000 effect scenery[6], event 0 system 0.
    let stream = system_from_effect(&reader, r"levels\solo\020_base\fx\cascading_stream_falling\cascading_stream_falling", 0);
    let [near, _, near_feather, _] = stream.lod_band().unwrap();
    assert_eq!((near, near_feather), (0.1, 1.0));
    let halo3 = ParticleSystem { lod_scaling: LodScaling::Band, ..stream.clone() };
    assert_eq!(stepped_lod(halo3, 0.075), 0.0);
    assert!((stepped_lod(stream, 0.075) - 0.05).abs() < 1e-6);
}
