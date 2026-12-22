//! Halo 2's projected shadow rules through the editing kit's load path.

use blam_sim::objects::object_definitions::{LightmapShadowMode, ObjectDefinition, ShadowKind};
use blam_sim::objects::object_placement::{CreationOptions, ObjectInputs, ObjectType, level_objects};
use blam_sim::objects::placed_state::Life;
use blam_sim::render::render_lightmap_shadows::shadow_radii;
use blam_sim::render::render_lightmap_shadows_halo2::{Halo2LightmapShadow, object_shadow_fade};
use blam_sim::scenario::scenario_zone_state::{Level, LevelInputs};
use blam_sim::tag_files::test_kits;
use blam_tags::game::GameId;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use blam_tags::math::real_math::BoundingSphere;

#[test]
fn kit_warthog_uses_its_finished_model_bound_and_shadow_mode() {
    let Some(kit) = test_kits::kit(GameId::Halo2) else { return };
    let tags = kit.tags();
    let warthog = tags.runtime::<ObjectDefinition>((b"vehi", "objects\\vehicles\\warthog\\warthog"), &()).expect("kit warthog");
    assert_eq!(warthog.shadow.mode, LightmapShadowMode::Default);
    assert_eq!(warthog.shadow.kind(ObjectType::Vehicle, false, Life::Alive, GameId::Halo2), ShadowKind::Map);
    assert_eq!(warthog.shadow.kind(ObjectType::Scenery, false, Life::Alive, GameId::Halo2), ShadowKind::None);
    assert!(warthog.cull_bounds.world(&IDENTITY_TRANSFORM).radius > 0.5);
}

#[test]
fn kit_sentinelwalls_places_eligible_shadow_casters() {
    let Some(kit) = test_kits::kit(GameId::Halo2) else { return };
    let tags = kit.tags();
    let scenario = "scenarios\\solo\\06a_sentinelwalls\\06a_sentinelwalls";
    let inputs = LevelInputs { scenario, selection: None, creation: CreationOptions::default(), previous: None, threads: 1 };
    let level = Level::load(&tags, &inputs).unwrap_or_else(|error| panic!("{scenario}: {error:?}"));
    let mut casters = 0;
    let objects = level_objects(&level, &ObjectInputs { cubemaps: &[], held_weapons: false }, &tags);
    for (object, row) in objects.iter() {
        let Some(definition) = objects.definition_of(object) else { continue };
        let kind = definition.shadow.kind(row.kind, row.parent.is_some(), row.placed.life, GameId::Halo2);
        if kind != ShadowKind::Map || !row.casts_shadow {
            continue;
        }
        assert!(!definition.shadow.does_not_cast && definition.shadow.mode != LightmapShadowMode::Never);
        assert!(row.parent.is_none());
        let center = row.sphere.center;
        let radius = row.sphere.radius;
        let light = Halo2LightmapShadow::new(center, radius, radius, [0.2, 0.1, -1.0]).expect("a shadow projection");
        let [u, v] = light.map_coordinates(center);
        assert!((u - 0.5).abs() < 1e-3 && (v - 0.5).abs() < 1e-3);
        let off = std::array::from_fn(|axis| center[axis] + light.left[axis] * light.lateral_radius * 1.5);
        assert!(!(0.0..=1.0).contains(&light.map_coordinates(off)[0]));
        casters += 1;
    }
    assert!(casters > 0, "06a has objects that cast lightmap shadows");
}

#[test]
fn an_attachment_grows_the_shadow_box_and_preserves_fade_reach() {
    let center = [0.0; 3];
    let light = [0.0, 0.0, -1.0];
    let turret = BoundingSphere { center: [2.0, 0.0, 1.5], radius: 0.5 };
    let (across, along) = shadow_radii(center, light, 1.0, &[turret]);
    assert_eq!((across, along), (2.5, 2.0));
    assert_eq!(object_shadow_fade(3.0, 1.0, 11.0), 0.0);
    assert!(object_shadow_fade(3.0, 3.0, 11.0) > 0.5);
}
