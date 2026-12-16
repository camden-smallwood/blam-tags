//! W9d's dynamic light gates (`object_attachments_halo2`):
//!
//! - kit `sphere_blue.light`: a sphere, radius 8, brightness 0.8 → 1.6;
//!   at the scenario light's value 1 its diffuse is the upper bound × 1.6
//!   and it draws no specular (a sphere outside a cinematic);
//! - kit midship: its `light volumes` place lights whose tags read, some of
//!   them sphere lights that shine (the control: a missing tag reads none);
//! - kit banshee: attachment 3 is `banshee_plasma_vent_boost.light` at
//!   `driver_enter`, scaled by `boost`; at rest (boost 0) its black lower
//!   bound leaves it out, at boost 1 it shines (the must-disagree pair).
//!
//! Kit from `BLAM_TEST_H2EK` (root) through `blam_tags::test_kits`. Release
//! only.

use blam_sim::objects::object_attachments_halo2::{Halo2LightType, halo2_attachments_read, halo2_light_load, halo2_object_attachments, halo2_scenario_lights};
use blam_sim::objects::object_placement::CreationOptions;
use blam_sim::scenario::scenario_zone_state::level_load;
use blam_sim::tag_files::BackendTags;
use blam_tags_definitions::runtime::TagReference;
use blam_tags::game::GameId;
use blam_tags::test_kits::{definitions_root, kit_tags};

#[test]
fn kit_sphere_blue_reads_and_shines() {
    let Some(tags) = kit_tags("BLAM_TEST_H2EK") else { return };
    let kit = BackendTags::kit_folder(GameId::Halo2, tags, definitions_root());
    let mut warnings = Vec::new();
    let tag = TagReference { group: Some(u32::from_be_bytes(*b"ligh")), path: "scenarios\\objects\\lights\\generic\\sphere_blue".to_owned() };
    let light = halo2_light_load(&kit, &tag, &mut warnings).expect("sphere_blue");
    eprintln!("sphere_blue: {light:?}");
    assert_eq!(light.kind, Halo2LightType::Sphere);
    assert_eq!((light.radius, light.specular_radius, light.size), (8.0, 8.0, [1.0, 1.0]));
    let shine = light.shine(1.0).expect("lit at value 1");
    assert!((shine.brightness - 1.6).abs() < 1e-5, "{shine:?}");
    assert!((shine.diffuse[2] - 0.772_549 * 1.6).abs() < 1e-4, "{shine:?}");
    assert!(!light.draws_specular(&shine));
    // The control: a missing tag reads none.
    let missing = TagReference { group: Some(u32::from_be_bytes(*b"ligh")), path: "scenarios\\objects\\lights\\generic\\no_such_light".to_owned() };
    assert!(halo2_light_load(&kit, &missing, &mut warnings).is_none());
}

#[test]
fn kit_midship_places_its_sphere_lights() {
    let Some(tags) = kit_tags("BLAM_TEST_H2EK") else { return };
    let kit = BackendTags::kit_folder(GameId::Halo2, tags, definitions_root());
    let path = "scenarios\\multi\\midship\\midship";
    let level = level_load(&kit, path, None, &CreationOptions::default()).unwrap_or_else(|e| panic!("{path}: {e:?}"));
    let placed = halo2_scenario_lights(&level);
    let mut warnings = Vec::new();
    let mut spheres = 0;
    for light in &placed {
        let Some(definition) = halo2_light_load(&kit, &light.tag, &mut warnings) else { continue };
        if definition.kind == Halo2LightType::Sphere && definition.scenario_light_created(false) && definition.shine(1.0).is_some() {
            spheres += 1;
        }
        let f = light.forward;
        assert!(((f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt() - 1.0).abs() < 1e-4, "a unit forward");
    }
    eprintln!("midship: {} light volumes, {} placed, {spheres} shining spheres, warnings {warnings:?}", level.scenario.light_volumes.len(), placed.len());
    assert!(placed.len() >= 10, "midship's 13 light volumes");
    assert!(spheres > 0, "a sphere light shines");
}

#[test]
fn kit_banshee_boost_light_follows_its_function() {
    let Some(tags) = kit_tags("BLAM_TEST_H2EK") else { return };
    let kit = BackendTags::kit_folder(GameId::Halo2, tags, definitions_root());
    let banshee = kit.read_tag("vehicle", "objects\\vehicles\\banshee\\banshee").expect("the banshee");
    let object = blam_sim::geometry::geometry_sampling::object_struct(banshee.root(), 0).expect("its object struct");
    let attachments = halo2_attachments_read(&object);
    eprintln!("banshee attachments: {attachments:?}");
    let light = attachments.iter().find(|a| a.tag.group == Some(u32::from_be_bytes(*b"ligh"))).expect("a light attachment");
    assert!(light.tag.path.eq_ignore_ascii_case("effects\\objects\\vehicles\\banshee\\banshee_plasma_vent_boost"));
    assert_eq!((light.marker.as_str(), light.primary_scale.as_deref(), light.change_color), ("driver_enter", Some("boost"), None));
    let mut warnings = Vec::new();
    let definition = halo2_light_load(&kit, &light.tag, &mut warnings).expect("the boost light");
    assert_eq!(definition.object_light_created(), Some(true));
    assert!(definition.shine(0.0).is_none(), "at rest the black lower bound is out");
    let lit = definition.shine(1.0).expect("boosting, it shines");
    assert!((lit.radius - 1.5).abs() < 1e-6 && lit.diffuse[2] > 1.9, "{lit:?}");
    // Per object: a level whose objects read attachments (ascension) gives
    // one list per object.
    let path = "scenarios\\multi\\ascension\\ascension";
    let level = level_load(&kit, path, None, &CreationOptions::default()).unwrap_or_else(|e| panic!("{path}: {e:?}"));
    let per_object = halo2_object_attachments(&level, &kit, &mut warnings);
    assert_eq!(per_object.len(), level.objects.len());
}
