//! Halo 2's lights, read from the kit:
//!
//! - `sphere_blue`, a lamp of the scenario's palette, as its load step leaves it;
//! - 03a's `light volumes`, which the scenario places whatever functions their
//!   tags name, all but those for the lightmap alone;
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

/// Old Mombasa places 53 light volumes, 41 of them `lightmaps only` with no lens
/// flare: Sapien makes no light for those (`0x9F6E20` returns before the light
/// when the placement's `lightmap type` at +0x40 is 3 and the tag has no flare,
/// for every light `0x9F93B0` walks). The other twelve, six fluorescent
/// frustums and six fire spheres, stand in the level. (midship, the level this
/// was first read on, places only lightmap lights without flares: none of its
/// 13 is made.)
#[test]
fn a_level_lights_its_light_volumes() {
    let Some(kit) = kit(GameId::Halo2) else { return };
    let tags = kit.tags();
    let level = loaded_level(&tags, r"scenarios\solo\03a_oldmombasa\03a_oldmombasa", None);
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
    let volumes = &level.scenario.light_volumes;
    let made = volumes.iter().filter(|volume| !volume.data.lightmap_only).count();
    eprintln!("03a: {} light volumes, {made} not for the lightmap alone, {} placed, {spheres} shining spheres", volumes.len(), placed.len());
    assert!(made < volumes.len(), "the control: some are for the lightmap alone");
    assert_eq!(placed.len(), made, "a light for each volume that is not for the lightmap alone");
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

/// 06a: the sentinel conduits' light volumes, attachments of scenery placed at
/// load, run as parts of the level's effect world once it steps. A conduit
/// (scenery 344, `conduit_long`, placed at (-422.3052, 95.10681, 15.25)) hangs
/// its `conduit` light volume on its `beam` marker (2.04 units along node 1's
/// -y), so its part is found by its object, not by the placement's point; it
/// draws from a view 12 units along -x of the part, level with it. The
/// control: before the first step there is no part.
#[test]
fn halo2_level_objects_draw_their_light_volumes() {
    use blam_sim::effects::light_volumes::VolumeQuad;
    use blam_sim::objects::object_placement::ObjectType;
    use blam_sim::render::render_view::{View, look_along};

    let Some(kit) = kit(GameId::Halo2) else { return };
    let tags = kit.tags();
    let level = loaded_level(&tags, r"scenarios\solo\06a_sentinelwalls\06a_sentinelwalls", None);
    let conduit = [-422.3052, 95.10681, 15.25];
    let near = |at: [f32; 3]| (0..3).all(|axis| (at[axis] - conduit[axis]).abs() < 0.01);
    let placement = level
        .scenario
        .placements
        .living()
        .find(|(_, placement)| {
            let named = placement.definition.as_ref().is_some_and(|tag| tag.path.ends_with(r"\conduit_long"));
            placement.kind == ObjectType::Scenery && named && near(placement.position.to_array())
        })
        .map(|(slot, _)| slot.at() as u32)
        .expect("06a places the conduit");
    let object = level.objects.of_placement(placement).expect("the conduit is made at load");
    let objects = Arc::clone(&level.objects);
    let things = carried(&objects, &tags);
    let mut states = ObjectStates::new(Arc::clone(&objects), &ObjectClips::new(&tags));
    let mut world = EffectWorld::new(&objects, things, &[], Arc::new(GridSurroundings::default()), &tags);
    assert_eq!(world.volumes.parts().count(), 0, "the control: nothing runs before the world steps");
    let (mut clock, mut heap) = (WorldClock::for_game(GameId::Halo2), ParticleHeap::default());
    let step = clock.advance_ticks(1);
    let moment = ObjectMoment { time: clock.seconds(), dt: step.seconds() as f32, step, eyes: &[] };
    states.step(&moment);
    world.step(&states, &mut heap, &moment);
    let parts: Vec<_> = world.volumes.parts().map(|part| (part.key, part.now.object, part.bounds.center)).collect();
    eprintln!("06a: {} light volume parts", parts.len());
    let (key, _, origin) = *parts.iter().find(|(_, owner, _)| *owner == Some(object)).expect("the conduit's volume is a part");
    let eye = [origin[0] - 12.0, origin[1], origin[2]];
    let view = View { position: eye, view: look_along(eye, [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]), forward: [1.0, 0.0, 0.0], ..View::default() };
    let mut quads: Vec<VolumeQuad> = Vec::new();
    world.volumes.quads(key, &view, 0.0, &mut quads);
    eprintln!("conduit: {} quads", quads.len());
    assert!(!quads.is_empty(), "the conduit's volume draws from beside it");
}

/// Coagulation (the user's blown-out bases and caves) places most of its light
/// volumes `lightmaps only`: no dynamic light comes from them, as their light is
/// in the lightmap already (`light_new_from_scenario`, Halo 2 `0x8EB8E0`); one
/// with a flare stays only for the flare. The control: each of those
/// placements' lights would light the level were the placement not `lightmaps
/// only`, so the placement alone drops it. (Ported from Baboon
/// `next/level/halo2_compose.rs`.)
#[test]
fn coagulation_lightmaps_only_volumes_make_no_dynamic_light() {
    use blam_sim::objects::lights::LightSource;
    use blam_sim::scenario::scenario_level_assembly::LevelLightKind;
    let Some(kit) = kit(GameId::Halo2) else { return };
    let tags = kit.tags();
    let level = loaded_level(&tags, r"scenarios\multi\halo\coagulation\coagulation", None);
    let volumes = &level.scenario.light_volumes;
    let baked: Vec<u32> = (0u32..).zip(volumes.iter()).filter(|(_, volume)| volume.data.lightmap_only).map(|(index, _)| index).collect();
    eprintln!("coagulation: {} light volumes, {} lightmaps only", volumes.len(), baked.len());
    assert!(!baked.is_empty(), "coagulation places volumes for the lightmap alone");
    for &index in &baked {
        let Some(tag) = &volumes[index as usize].definition else { continue };
        let definition = light(&tags, &tag.path);
        let LightDefinition::Halo2(definition) = &*definition else { panic!("a light of another game") };
        assert!(definition.lights_model, "control: volume {index} would light the level but for its placement");
    }
    let dynamic: Vec<u32> = level
        .assembly
        .lights
        .lights
        .iter()
        .filter(|light| light.kind == LevelLightKind::Placed)
        .filter_map(|light| match light.source {
            LightSource::Scenario(index) if baked.contains(&index) => Some(index),
            _ => None,
        })
        .collect();
    assert!(dynamic.is_empty(), "lightmaps-only volumes made dynamic lights: {dynamic:?}");
}
