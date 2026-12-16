//! G-H2b's lightmap shadow gates (`render_lightmap_shadows_halo2`):
//!
//! - kit warthog: a vehicle whose `lightmap shadow mode` is `default`
//!   casts; its definition's `bounding radius` is 0, so the object
//!   postprocess's model `model object data` radius stands (above 0.5); the
//!   control: a scenery of mode `default` does not cast, and a missing tag
//!   reads none;
//! - kit 06a: the created objects' casters (units of mode `default` or
//!   anything of mode `always`) are at least one, each with a light whose
//!   map puts its own centre in the middle (the must-disagree pair: a point
//!   a radius and a half across falls off the map).
//!
//! Kit from `BLAM_TEST_H2EK` (root) through `blam_tags::test_kits`. Release
//! only.

use blam_sim::objects::object_placement::CreationOptions;
use blam_sim::render::render_lightmap_shadows_halo2::{Halo2LightmapShadow, LightmapShadowMode, bounding_sphere, casts_by_default, halo2_shadow_casting_read, halo2_shadow_castings_load};
use blam_sim::scenario::scenario_zone_state::level_load;
use blam_sim::tag_files::BackendTags;
use blam_tags_definitions::runtime::TagReference;
use blam_tags::game::GameId;
use blam_tags::test_kits::{definitions_root, kit_tags};

#[test]
fn kit_warthog_casts_by_its_model_radius() {
    let Some(tags) = kit_tags("BLAM_TEST_H2EK") else { return };
    let kit = BackendTags::kit_folder(GameId::Halo2, tags, definitions_root());
    let mut warnings = Vec::new();
    let warthog = TagReference { group: Some(u32::from_be_bytes(*b"vehi")), path: "objects\\vehicles\\warthog\\warthog".to_owned() };
    let casting = halo2_shadow_casting_read(&kit, &warthog, &mut warnings).expect("the warthog");
    eprintln!("warthog: {casting:?}, warnings {warnings:?}");
    assert_eq!(casting.mode, LightmapShadowMode::Default);
    assert!(casting.mode.casts(casts_by_default(warthog.group), false));
    assert!(casting.bounding_radius > 0.5, "the model's radius stands in for the definition's 0");
    assert!(casting.shadow_fade_distance <= 5);
    // The controls: a scenery of mode `default` casts nothing; a missing tag
    // reads none.
    assert!(!LightmapShadowMode::Default.casts(casts_by_default(Some(u32::from_be_bytes(*b"scen"))), false));
    let missing = TagReference { group: Some(u32::from_be_bytes(*b"vehi")), path: "objects\\vehicles\\no_such_vehicle\\no_such_vehicle".to_owned() };
    assert!(halo2_shadow_casting_read(&kit, &missing, &mut warnings).is_none());
}

#[test]
fn kit_sentinelwalls_places_casters() {
    let Some(tags) = kit_tags("BLAM_TEST_H2EK") else { return };
    let kit = BackendTags::kit_folder(GameId::Halo2, tags, definitions_root());
    let path = "scenarios\\solo\\06a_sentinelwalls\\06a_sentinelwalls";
    let level = level_load(&kit, path, None, &CreationOptions::default()).unwrap_or_else(|e| panic!("{path}: {e:?}"));
    let mut warnings = Vec::new();
    let castings = halo2_shadow_castings_load(&kit, &level, &mut warnings);
    assert_eq!(castings.len(), level.objects.len());
    let mut casters = 0;
    for (object, casting) in level.objects.iter().zip(&castings) {
        let Some(casting) = casting else { continue };
        let Some(placement) = level.scenario.placements.get(object.placement as usize) else { continue };
        let Some(definition) = placement.definition.as_ref() else { continue };
        if !casting.mode.casts(casts_by_default(definition.group), placement.parent.is_some()) {
            continue;
        }
        casters += 1;
        let p = placement.position;
        let (center, radius) = bounding_sphere(casting, [p.x, p.y, p.z], placement.rotation, placement.scale_or_one());
        let light = Halo2LightmapShadow::new(center, radius, radius, [0.2, 0.1, -1.0]).expect("a light");
        let [u, v] = light.map_coordinates(center);
        assert!((u - 0.5).abs() < 1e-3 && (v - 0.5).abs() < 1e-3, "{}: the centre maps to ({u}, {v})", definition.path);
        let off: [f32; 3] = std::array::from_fn(|k| center[k] + light.left[k] * light.lateral_radius * 1.5);
        let [u_off, _] = light.map_coordinates(off);
        assert!(!(0.0..=1.0).contains(&u_off), "{}: the control, 1.5 R across, maps inside ({u_off})", definition.path);
    }
    eprintln!("06a: {} objects, {casters} casters, warnings {}", level.objects.len(), warnings.len());
    assert!(casters > 0, "06a's units cast");
}
