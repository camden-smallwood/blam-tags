//! Halo 2's effect decals in a level: a decal part's cast along its velocity
//! meets the level and builds a decal there.
//!
//! Kit from `BLAM_TEST_H2EK`; without it the test passes over.

mod visibility_common;

use blam_sim::structures::structure_runtime_decals_halo1::DecalRandom;
use blam_sim::structures::structure_runtime_decals_halo2::{
    Halo2DecalRecent, Halo2EffectDecalRequest, halo2_decal_definitions_load, halo2_effect_decal_new, structure_bsp_build_runtime_decals_halo2,
};
use blam_tags::game::GameId;
use visibility_common::{kit, level};

/// `decal_new` for an effect's part on elongation: a cast from a scenario
/// decal's place along its direction, half a unit (a decal part's default
/// reach), meets the surface and builds the decal; the same cast turned away
/// meets nothing (the control).
#[test]
fn a_halo2_effect_decal_part_meets_the_level_along_its_velocity() {
    let Some(kit) = kit(GameId::Halo2) else { return };
    let tags = kit.tags();
    let level = level(&tags, r"scenarios\multi\elongation\elongation", None);
    let mut warnings = Vec::new();
    let definitions = halo2_decal_definitions_load(&tags, &level, &mut warnings);
    let bsp = level.bsps.first().expect("a BSP").index;
    let decals = structure_bsp_build_runtime_decals_halo2(&level, bsp);
    eprintln!("elongation: {} scenario decals, {} runtime decals in BSP {bsp:?}, {} definitions", level.scenario.decals.len(), decals.len(), definitions.len());
    let mut tried = 0;
    for decal in decals.iter().take(50) {
        tried += 1;
        let origin = [decal.position.x, decal.position.y, decal.position.z];
        let request = |velocity: [f32; 3]| Halo2EffectDecalRequest { definition: decal.definition.clone(), origin, velocity, radius_modifier: 1.0, time: 0.0 };
        let along = decal.direction.map(|axis| axis * 0.5);
        let made = halo2_effect_decal_new(&level, &definitions, &request(along), &mut DecalRandom(1), &mut Halo2DecalRecent::default());
        if made.is_empty() {
            continue;
        }
        assert!(!made[0].triangles.is_empty());
        assert_eq!(made[0].scenario_decal, u32::MAX, "an effect's, not the scenario's");
        let away = halo2_effect_decal_new(&level, &definitions, &request(along.map(|axis| -axis)), &mut DecalRandom(1), &mut Halo2DecalRecent::default());
        assert!(away.is_empty(), "turned away it meets nothing within half a unit");
        return;
    }
    panic!("none of elongation's first {tried} runtime decals took an effect decal");
}
