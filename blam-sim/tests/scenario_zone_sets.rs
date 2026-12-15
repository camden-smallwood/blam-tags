//! Zone sets and Sapien's first selection against the kits, and object
//! creation for that selection.
//!
//! Kits as in `scenario_load.rs`. Release only.

use blam_sim::objects::object_placement::{CreationOptions, objects_create_from_scenario};
use blam_sim::physics::collisions::BspPointQuery;
use blam_sim::scenario::scenario::scenario_load;
use blam_sim::scenario::scenario_constants::{BspIndex, BspMask};
use blam_sim::scenario::scenario_zone_sets::{BspSelection, ZoneSetMode, active_bsps, sapien_initial_selection, scenario_postprocess_zone_sets};
use blam_sim::tag_files::BackendTags;
use blam_tags::game::GameId;
use blam_tags::math::RealPoint3d;
use blam_tags::test_kits::{definitions_root, kit_tags};

fn kit(var: &str, game: GameId) -> Option<BackendTags> {
    kit_tags(var).map(|tags| BackendTags::kit_folder(game, tags, definitions_root()))
}

/// A stand-in for the level's collision until E-C's lands: every point is in
/// the lowest active BSP.
struct LowestActive;
impl BspPointQuery for LowestActive {
    fn bsps_touching_sphere(&self, active: BspMask, _c: RealPoint3d, _r: f32) -> BspMask {
        active.iter().next().map_or(BspMask::EMPTY, BspMask::single)
    }
    fn bsp_containing(&self, active: BspMask, _p: RealPoint3d) -> Option<BspIndex> {
        active.iter().next()
    }
}

/// No point is in any BSP.
struct Outside;
impl BspPointQuery for Outside {
    fn bsps_touching_sphere(&self, _active: BspMask, _c: RealPoint3d, _r: f32) -> BspMask {
        BspMask::EMPTY
    }
    fn bsp_containing(&self, _active: BspMask, _p: RealPoint3d) -> Option<BspIndex> {
        None
    }
}

#[test]
fn halo3_voi_opens_on_intro_with_bsp_000_only() {
    let Some(mut k) = kit("BLAM_TEST_H3EK", GameId::Halo3) else { return };
    let mut m = scenario_load(&mut k, "levels\\solo\\040_voi\\040_voi").unwrap();
    let stored = m.zone_sets.len();
    let mut cache = m.clone();
    scenario_postprocess_zone_sets(&mut m, ZoneSetMode::Editor);
    scenario_postprocess_zone_sets(&mut cache, ZoneSetMode::Cache);
    eprintln!(
        "040_voi: {stored} zone sets stored, {} after the editor pass, {} after the cache pass; editor: {:?}",
        m.zone_sets.len(),
        cache.zone_sets.len(),
        m.zone_sets.iter().map(|z| (&z.name, z.bsps.0)).collect::<Vec<_>>()
    );
    let sel = sapien_initial_selection(&m);
    assert_eq!(sel, BspSelection::ZoneSet(0));
    assert_eq!(m.zone_sets[0].name, "intro");
    assert_eq!(active_bsps(&m, sel), BspMask::single(0));
    // The disagreeing case: the cache pass drops the debug and `all` sets the
    // editor keeps.
    assert!(cache.zone_sets.len() < m.zone_sets.len());
    assert!(m.zone_sets.iter().any(|z| z.name.eq_ignore_ascii_case("all")));
    assert!(!cache.zone_sets.iter().any(|z| z.name.eq_ignore_ascii_case("all")));

    // Objects for the intro set.
    let o = CreationOptions::default();
    let active = active_bsps(&m, sel);
    let made = objects_create_from_scenario(&m, active, &o, &LowestActive);
    let with_option = objects_create_from_scenario(&m, active, &CreationOptions { not_automatically: true, game_mode: None }, &LowestActive);
    let outside = objects_create_from_scenario(&m, active, &o, &Outside);
    eprintln!(
        "040_voi intro: {} objects of {} placements; {} with `not automatically`; {} with every point outside",
        made.len(),
        m.placements.len(),
        with_option.len(),
        outside.len()
    );
    assert!(with_option.len() > made.len());
    assert!(outside.len() < made.len());
    assert!(made.iter().all(|c| c.bsps.0 & !active.0 == 0));
}

#[test]
fn a_scenario_with_no_valid_set_gets_one_per_bsp() {
    let Some(mut k) = kit("BLAM_TEST_H3EK", GameId::Halo3) else { return };
    let mut m = scenario_load(&mut k, "levels\\solo\\040_voi\\040_voi").unwrap();
    // Every set names only BSPs past the scenario's: all are dropped.
    for z in &mut m.zone_sets {
        z.bsps = BspMask(1 << 31);
    }
    scenario_postprocess_zone_sets(&mut m, ZoneSetMode::Editor);
    eprintln!("040_voi with no valid set: {:?}", m.zone_sets.iter().map(|z| (&z.name, z.bsps.0)).collect::<Vec<_>>());
    assert_eq!(m.zone_sets.len(), m.bsps.len());
    assert!(m.zone_sets.iter().enumerate().all(|(i, z)| z.internal && z.bsps == BspMask::single(i as u8)));
    assert_eq!(m.zone_sets[0].name, "040_bsp_000");
    // A second pass drops the generated sets and makes them again.
    scenario_postprocess_zone_sets(&mut m, ZoneSetMode::Editor);
    assert_eq!(m.zone_sets.len(), m.bsps.len());
}

#[test]
fn single_set_multiplayer_maps_open_on_their_set() {
    for (var, game, path) in [
        ("BLAM_TEST_H3EK", GameId::Halo3, "levels\\multi\\guardian\\guardian"),
        ("BLAM_TEST_ODSTEK", GameId::Halo3Odst, "levels\\multi\\guardian\\guardian"),
        ("BLAM_TEST_HREK", GameId::HaloReach, "levels\\multi\\52_ivory_tower\\52_ivory_tower"),
        ("BLAM_TEST_H4EK", GameId::Halo4, "levels\\multi\\wraparound\\wraparound"),
    ] {
        let Some(mut k) = kit(var, game) else { continue };
        let mut m = scenario_load(&mut k, path).unwrap();
        scenario_postprocess_zone_sets(&mut m, ZoneSetMode::Editor);
        let sel = sapien_initial_selection(&m);
        let active = active_bsps(&m, sel);
        let made = objects_create_from_scenario(&m, active, &CreationOptions::default(), &LowestActive);
        eprintln!("{path} ({game:?}): {} zone sets, {sel:?} = bsps {:#x}, {} objects of {} placements", m.zone_sets.len(), active.0, made.len(), m.placements.len());
        assert_eq!(m.zone_sets.len(), 1);
        assert_eq!(sel, BspSelection::ZoneSet(0));
        assert!(!active.is_empty());
    }
}

#[test]
fn classic_games_open_on_bsp_0() {
    for (var, game, path) in [
        ("BLAM_TEST_HCEEK", GameId::HaloCe, "levels\\a10\\a10"),
        ("BLAM_TEST_H2EK", GameId::Halo2, "scenarios\\solo\\07a_highcharity\\07a_highcharity"),
    ] {
        let Some(mut k) = kit(var, game) else { continue };
        let mut m = scenario_load(&mut k, path).unwrap();
        scenario_postprocess_zone_sets(&mut m, ZoneSetMode::Editor);
        let sel = sapien_initial_selection(&m);
        assert_eq!(sel, BspSelection::SingleBsp(0));
        assert!(m.zone_sets.is_empty(), "{path}: classic games have no zone sets");
        let active = active_bsps(&m, sel);
        assert_eq!(active, BspMask::single(0));
        let made = objects_create_from_scenario(&m, active, &CreationOptions::default(), &LowestActive);
        let not_auto = m.placements.iter().filter(|p| p.flags.not_automatically).count();
        eprintln!("{path}: BSP 0, {} objects of {} placements ({not_auto} not automatically)", made.len(), m.placements.len());
        if game == GameId::HaloCe {
            // Halo CE's Sapien creates every placement with a palette tag, its
            // flags untested.
            let with_tag = m.placements.iter().filter(|p| p.definition.is_some()).count();
            assert_eq!(made.len(), with_tag);
            assert!(not_auto > 0);
        } else {
            // Halo 2 hides `not automatically` placements by default.
            assert!(made.iter().all(|c| !m.placements[c.placement as usize].flags.not_automatically));
            assert!(not_auto > 0);
        }
    }
}
