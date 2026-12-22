use super::*;
use crate::effects::effect_world::PartKey;
use crate::effects::particles::property::ParticleProperty;
use crate::effects::particles::rules::ParticlePool;
use crate::effects::particles::sim::ParticleWorld;
use crate::tag_files::test_kits::kit;
use blam_tags::game::GameId;

fn eye_at(x: f32, observer_scale: f32) -> View {
    View { position: [x, 0.0, 0.0], forward: [1.0, 0.0, 0.0], observer_scale, ..View::default() }
}

/// A system's properties read the level of detail of the last step, and a view
/// asks its own only whether it draws the system at all.
#[test]
fn a_view_draws_with_the_stepped_level_of_detail_and_gates_by_its_own() {
    let emitter = || Emitter { lifespan: ParticleProperty::fixed(3.0).expect("a constant"), ..Emitter::for_test() };
    let system = || ParticleSystemDefinition { lod: Some([4.0, 24.0, 4.0, 8.0]), ..ParticleSystemDefinition::for_test(&ParticleRules::ODST, vec![emitter()]) };
    let mut world = ParticleWorld::of_systems(ParticlePool::BY_EMITTER, vec![(system(), [0.0; 3]), (system(), [-3.75, 0.0, 0.0])]);
    // The observer's scale and the throttle's: a unit counts as four.
    world.step_alone(&[eye_at(-5.0, 2.0)], 0.0, 2.0);
    let drawn = |run: u32, view: &View| world.emitters(PartKey { run, slot: 0 }, view).next().map(|now| now.state.lod);

    let near = eye_at(-4.0, 2.0);
    assert_eq!(drawn(0, &near), Some(0.5), "stepped from 20 away, though 16 is 1");
    assert_eq!(drawn(1, &near), None, "nearer than its LOD in");
    assert_eq!(drawn(1, &eye_at(-6.75, 2.0)), Some(0.25), "stepped from 5 away, though 12 is 1");
}

#[test]
fn odst_live_fade_passes_the_reciprocal_range_at_view_scale() {
    let system = ParticleSystemDefinition {
        near_range: 0.25,
        near_cutoff: 0.5,
        ..ParticleSystemDefinition::for_test(&ParticleRules::ODST, vec![Emitter::for_test()])
    };
    let eye = eye_at(-5.0, 2.0);
    let mut world = ParticleWorld::of_systems(ParticlePool::BY_EMITTER, vec![(system, [0.0; 3])]);
    world.step_alone(&[eye], 0.0, 1.0);
    let mut live = Vec::new();
    world.live(PartKey { run: 0, slot: 0 }, &eye, &mut live);
    assert_eq!(live.first().map(|emitter| emitter.near), Some([0.125, 0.25]));
}

/// Effects of ODST's kit under a throttle that halves every distance: the whole
/// distance is scaled, `lod same in splitscreen` or not.
#[test]
fn the_kits_effects_fade_where_their_tags_say() {
    let Some(kit) = kit(GameId::Halo3Odst) else { return };
    let tags = kit.tags();
    let read = |effect: &str, index: usize| {
        let tag = tags.tag((b"effe", effect)).expect("an effect of the kit");
        let event = tag.root().elements("events")[0];
        let system = event.elements("particle systems")[index];
        ParticleSystemDefinition::read(system, event, 1.0, &tags).expect("a particle system that reads")
    };
    let lod = |system: &ParticleSystemDefinition, distance: f32| system.lod_from([0.0; 3], &eye_at(-distance, 1.0), 2.0);

    // The escape pod of sc100, set_050.
    let pod = read(r"levels\atlas\sc100\fx\dare_pod_smoke_main", 0);
    assert!((lod(&pod, 20.0) - 0.5).abs() < 1e-6);

    // Lockout's chimney.
    for index in 0..2 {
        let smoke = read(r"levels\dlc\lockout\fx\smokestack\smokestack", index);
        let [_, far, _, feather_out] = smoke.lod.expect("a level of detail");
        assert_eq!((far, feather_out, smoke.offscreen.lod_unscaled), (75.0, 25.0, true));
        assert!((lod(&smoke, 32.0) - 0.44).abs() < 1e-6);
        assert_eq!(lod(&smoke, 38.0), 0.0);
    }

    // 020_base, whose stream begins to show close by.
    let stream = read(r"levels\solo\020_base\fx\cascading_stream_falling\cascading_stream_falling", 0);
    let [near, _, feather_in, _] = stream.lod.expect("a level of detail");
    assert_eq!((near, feather_in), (0.1, 1.0));
    assert!((lod(&stream, 0.075) - 0.05).abs() < 1e-6);
    // Halo 3's `LOD in` stays where it is.
    let halo3 = ParticleSystemDefinition { lod_scaling: LodScaling::Band, ..stream };
    assert_eq!(lod(&halo3, 0.075), 0.0);
}
