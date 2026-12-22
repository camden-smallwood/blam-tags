//! Halo 2's lights, read from the kit:
//!
//! - `sphere_blue`, a lamp of the scenario's palette, as its load step leaves it;
//! - midship's `light volumes`, which the scenario places whatever functions
//!   their tags name;
//! - the light the banshee's boost turns on, in the running world of a preview:
//!   dark at rest, as its lower color is black, and shining while it boosts.
//!
//! Kit from `BLAM_TEST_H2EK`; without it the tests pass over.

mod visibility_common;

use blam_sim::animations::clip_poses::ObjectClips;
use blam_sim::effects::effect_world::EffectWorld;
use blam_sim::effects::particles::collision_heap::ParticleHeap;
use blam_sim::effects::surroundings::GridSurroundings;
use blam_sim::game::world_clock::WorldClock;
use blam_sim::objects::carried::carried;
use blam_sim::objects::light_definitions::{LightDefinition, LitLight};
use blam_sim::objects::lights_halo2::light::H2LitLight;
use blam_sim::objects::object_functions::names::FunctionName;
use blam_sim::objects::object_placement::{ObjectIndex, ObjectPicks, opened_object};
use blam_sim::objects::object_states::{ObjectMoment, ObjectStates};
use blam_sim::scenario::scenario_level_assembly::LevelLightDefinition;
use blam_sim::scenario::scenario_lights::LightShape;
use blam_sim::tag_files::Tags;
use blam_tags::game::GameId;
use blam_tags_definitions::runtime::TagReference;
use std::sync::Arc;
use visibility_common::{kit, loaded_level};

const BOOST_LIGHT: &str = r"effects\objects\vehicles\banshee\banshee_plasma_vent_boost";

fn light(tags: &Tags, path: &str) -> Arc<LightDefinition> {
    tags.runtime::<LightDefinition>((b"ligh", path), &()).unwrap_or_else(|error| panic!("{path}: {error}"))
}

#[test]
fn a_lamp_reads_as_its_load_step_leaves_it() {
    let Some(kit) = kit(GameId::Halo2) else { return };
    let tags = kit.tags();
    let lamp = light(&tags, r"scenarios\objects\lights\generic\sphere_blue");
    let LightDefinition::Halo2(lamp) = &*lamp else { panic!("a light of another game") };
    assert!(lamp.sphere && lamp.lights_model && lamp.frustum.is_none());
    assert_eq!((lamp.radius, lamp.specular_radius, lamp.size), (8.0, 8.0, [1.0, 1.0]));
    // Doubled, the brightness it shines with.
    assert!((lamp.brightness[1] * 2.0 - 1.6).abs() < 1e-5, "{:?}", lamp.brightness);
    assert!((lamp.diffuse[1][2] - 0.772_549).abs() < 1e-5, "{:?}", lamp.diffuse);
    assert!(tags.runtime::<LightDefinition>((b"ligh", r"scenarios\objects\lights\generic\no_such_light"), &()).is_err());
}

#[test]
fn a_level_lights_its_light_volumes() {
    let Some(kit) = kit(GameId::Halo2) else { return };
    let tags = kit.tags();
    let level = loaded_level(&tags, r"scenarios\multi\midship\midship", None);
    let placed = &level.assembly.lights.lights;
    let mut spheres = 0;
    for placed in placed {
        let LevelLightDefinition::Tag(tag) = &placed.definition else { panic!("a light of no tag") };
        let forward = placed.forward;
        assert!((forward.iter().map(|axis| axis * axis).sum::<f32>().sqrt() - 1.0).abs() < 1e-4, "{}: {forward:?}", tag.path);
        let definition = light(&tags, &tag.path);
        let LightDefinition::Halo2(definition) = &*definition else { panic!("a light of another game") };
        let Some(lit) = definition.lit_in_level(placed, 0.0) else { continue };
        let sphere = matches!(placed.shape, LightShape::Sphere { .. });
        assert_eq!(lit.gel.is_none(), sphere, "{}", tag.path);
        assert_eq!(definition.fade(&lit, lit.size_sphere.center), 1.0, "{}: whole from inside", tag.path);
        spheres += usize::from(sphere);
    }
    eprintln!("midship: {} light volumes, {} placed, {spheres} shining spheres", level.scenario.light_volumes.len(), placed.len());
    assert!(placed.len() >= 10, "midship's 13 light volumes");
    assert!(spheres > 0, "a sphere shines");
}

#[test]
fn a_banshees_vent_shines_while_it_boosts() {
    let Some(kit) = kit(GameId::Halo2) else { return };
    let tags = kit.tags();
    let banshee = TagReference { group: Some(u32::from_be_bytes(*b"vehi")), path: r"objects\vehicles\banshee\banshee".to_owned() };
    let objects = Arc::new(opened_object(&banshee, &ObjectPicks::default(), &tags).unwrap_or_else(|error| panic!("{error}")));
    let things = carried(&objects, &tags);
    let of_the_vent = |light: &LightDefinition| matches!(light, LightDefinition::Halo2(light) if light.tag.path.eq_ignore_ascii_case(BOOST_LIGHT));
    let hung = things.lights.iter().find(|light| of_the_vent(&light.definition)).expect("the light of the vent");
    let model = objects.model_of(hung.at.object).expect("the banshee's model");
    let marker = hung.at.marker.and_then(|marker| model.markers.get(usize::from(marker))).expect("its marker");
    assert_eq!((hung.at.object, marker.group.as_str(), hung.scales.primary.as_str(), hung.change_color), (ObjectIndex(0), "driver_enter", "boost", None));

    let mut states = ObjectStates::new(Arc::clone(&objects), &ObjectClips::new(&tags));
    let mut world = EffectWorld::new(&objects, things, &[], Arc::new(GridSurroundings::default()), &tags);
    let (mut clock, mut heap) = (WorldClock::for_game(GameId::Halo2), ParticleHeap::default());
    let mut lit_at = |boost: f32| -> Option<H2LitLight> {
        states.set_input(ObjectIndex(0), FunctionName::of("boost"), Some(boost));
        let step = clock.advance_ticks(1);
        let moment = ObjectMoment { time: clock.seconds(), dt: step.seconds() as f32, step, eyes: &[] };
        states.step(&moment);
        world.step(&states, &mut heap, &moment);
        let row = world.lights.iter().find(|light| light.tag.path.eq_ignore_ascii_case(BOOST_LIGHT)).expect("it keeps its place in the list");
        row.lit.as_ref().map(|lit| {
            let LitLight::Halo2(lit) = lit else { panic!("a light of another game") };
            lit.clone()
        })
    };
    assert!(lit_at(0.0).is_none(), "at rest the black lower color is dark");
    let lit = lit_at(1.0).expect("it shines while it boosts");
    assert!((lit.light.radius - 1.5).abs() < 1e-6 && lit.light.color[2] > 1.9, "{lit:?}");
    assert!(lit_at(0.0).is_none(), "and goes out with it");
}
