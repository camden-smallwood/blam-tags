//! Game-mode objects as Sapien creates them, and as a game of a mode does
//! (module "Game-mode objects" of `object_placement`).
//!
//! - Relic (H2AMP): the five Ricochet goals (`storm_mp_circle.crate`,
//!   labelled `rico_ballspawn`, `hide unless megalo required`) exist in
//!   Sapien, which does not ask the megalo question in the editor; a custom
//!   game that asks for no label creates none.
//! - Ascension (H2AMP) and 20_sword_slayer (Reach): Sapien's campaign
//!   variant is symmetric, so the `asymmetric` placements are not created
//!   and the `symmetric` ones are.
//!
//! Kits from `BLAM_TEST_H2AEK` and `BLAM_TEST_HREK`. Release only.

mod visibility_common;

use std::sync::Arc;

use blam_sim::devices::devices::{device_position, placed_device_rest};
use blam_sim::objects::object_definitions::{ObjectDefinition, ObjectRole};
use blam_sim::objects::object_placement::{CreationOptions, GameEngine, GameModeFilter};
use blam_sim::scenario::scenario::{Placement, ScenarioModel, Symmetry};
use blam_sim::scenario::scenario_zone_state::{Level, LevelInputs};
use blam_sim::tag_files::Tags;
use blam_tags::game::GameId;
use visibility_common::{inputs, kit};

fn load(tags: &Tags, path: &str, o: &CreationOptions) -> Level {
    Level::load(tags, &LevelInputs { creation: o.clone(), ..inputs(path, None) }).unwrap_or_else(|e| panic!("{path}: {e}"))
}

/// The placements `level` created, by placement index.
fn created(level: &Level) -> Vec<u32> {
    level.objects.iter().map(|c| c.placement).collect()
}

/// The placements that `is` holds for.
fn placements_where(level: &Level, is: impl Fn(&Placement) -> bool) -> Vec<u32> {
    level.scenario.placements.living().filter(|(_, p)| is(p)).map(|(slot, _)| slot.0).collect()
}

/// The placements whose definition's path (no extension) ends in `suffix`.
fn placements_of(level: &Level, suffix: &str) -> Vec<u32> {
    let suffix = suffix.to_ascii_lowercase();
    placements_where(level, |p| p.definition.as_ref().is_some_and(|d| d.path.to_ascii_lowercase().ends_with(&suffix)))
}

/// The placements with `symmetry`.
fn with_symmetry(level: &Level, symmetry: Symmetry) -> Vec<u32> {
    placements_where(level, |p| p.definition.is_some() && p.multiplayer.as_ref().is_some_and(|mp| mp.symmetry == symmetry))
}

/// A custom game whose script asks for no label.
const CUSTOM_GAME: GameModeFilter = GameModeFilter { engine: GameEngine::Megalo, symmetric: false, show_megalo_props: false };

#[test]
fn relic_ricochet_goals_exist_in_sapien_not_in_a_game_that_does_not_ask() {
    let Some(kit) = kit(GameId::Halo2Amp) else { return };
    let k = kit.tags();
    const RELIC: &str = "levels\\sway\\ca_relic\\ca_relic";
    let sapien = load(&k, RELIC, &CreationOptions::default());
    let goals = placements_of(&sapien, "objects\\multi\\models\\storm_mp_circle\\storm_mp_circle");
    assert_eq!(goals.len(), 5, "Relic places five Ricochet goals");
    for &i in &goals {
        let mp = sapien.scenario.placements[i as usize].multiplayer.as_ref().expect("a goal has multiplayer data");
        assert!(mp.hide_unless_megalo_required, "goal {i} is a megalo prop");
        assert_eq!(mp.megalo_labels.first().map(String::as_str), Some("rico_ballspawn"), "goal {i}'s label");
    }
    let made = created(&sapien);
    assert!(goals.iter().all(|i| made.contains(i)), "Sapien creates every goal");

    let game = load(&k, RELIC, &CreationOptions { game_mode: Some(CUSTOM_GAME), ..CreationOptions::default() });
    let made = created(&game);
    assert!(goals.iter().all(|i| !made.contains(i)), "a game that asks for no label creates no goal");
    let props = game.objects.iter().filter(|c| game.scenario.placements[c.placement as usize].multiplayer.as_ref().is_some_and(|mp| mp.hide_unless_megalo_required)).count();
    assert_eq!(props, 0, "nor any other megalo prop");
    eprintln!("Relic: Sapien {} objects, the custom game {}", sapien.objects.len(), game.objects.len());
}

/// Sapien's symmetric campaign game: `asymmetric` placements absent,
/// `symmetric` ones present (those created at all: compared with a load
/// that keeps both).
fn sapien_keeps_the_symmetric_placements(k: &Tags, path: &str) {
    let sapien = load(k, path, &CreationOptions::default());
    let both = load(k, path, &CreationOptions { game_mode: Some(GameModeFilter { engine: GameEngine::Forge, symmetric: false, show_megalo_props: true }), ..CreationOptions::default() });
    let (made, made_both) = (created(&sapien), created(&both));
    let asymmetric = with_symmetry(&sapien, Symmetry::Asymmetric);
    let symmetric = with_symmetry(&sapien, Symmetry::Symmetric);
    eprintln!("{path}: {} asymmetric, {} symmetric placements; Sapien {} objects, sandbox {}", asymmetric.len(), symmetric.len(), made.len(), made_both.len());
    assert!(!asymmetric.is_empty(), "{path} has asymmetric placements");
    let asym_in_sandbox: Vec<u32> = asymmetric.iter().copied().filter(|i| made_both.contains(i)).collect();
    assert!(!asym_in_sandbox.is_empty(), "{path}: a sandbox game, which ignores symmetry, creates some");
    for i in &asymmetric {
        assert!(!made.contains(i), "{path}: Sapien does not create asymmetric placement {i}");
    }
    for i in symmetric.iter().filter(|i| made_both.contains(i)) {
        assert!(made.contains(i), "{path}: Sapien creates symmetric placement {i}");
    }
}

#[test]
fn h2amp_sapien_drops_asymmetric_placements() {
    let Some(kit) = kit(GameId::Halo2Amp) else { return };
    let k = kit.tags();
    sapien_keeps_the_symmetric_placements(&k, "levels\\sway\\ca_ascension\\ca_ascension");
}

/// The beam is equipment. Its multiplayer spawn flag does not suppress it
/// on editor load. The tower starts on private groups, including when the
/// otherwise unused single-player group fields name valid groups.
#[test]
fn ascension_editor_creates_the_shield_and_gives_the_tower_private_groups() {
    let Some(kit) = kit(GameId::Halo2Amp) else { return };
    let tags = kit.tags();
    let level = load(&tags, r"levels\sway\ca_ascension\ca_ascension", &CreationOptions::default());
    let shield = placements_of(&level, "mp_ca_ascension_dome_shield");
    let tower = placements_of(&level, "mp_ca_sway_center_tower_device");
    let ([shield], [tower]) = (shield.as_slice(), tower.as_slice()) else { panic!("expected one shield and one tower") };
    assert!(level.scenario.placements[*shield as usize].multiplayer.as_ref().unwrap().not_initially_placed);
    assert!(created(&level).contains(shield));
    assert!(created(&level).contains(tower));
    let mut scenario = ScenarioModel::clone(&level.scenario);
    let mut machine = scenario.placements[*tower as usize].clone();
    let definition = tags.runtime::<ObjectDefinition>(machine.definition.as_ref().unwrap(), &()).expect("the tower reads");
    let ObjectRole::Device(device) = &definition.role else { panic!("the tower is a device") };
    let initial = placed_device_rest(&scenario, &machine, device).unwrap();
    assert_eq!((initial.power, initial.position), (1.0, 0.0));

    // The kit ships both indices unset. Give the same placement explicit
    // groups whose values disagree with its flags, entirely in memory.
    let placed = machine.device.as_mut().unwrap();
    placed.power_group = Some(0);
    placed.position_group = Some(1);
    let groups = Arc::make_mut(&mut scenario.device_groups);
    groups[0].initial_value = 0.0;
    groups[1].initial_value = 0.75;
    assert_eq!(device_position(&scenario, &machine), Some(0.0));
    assert_eq!(placed_device_rest(&scenario, &machine, device), Some(initial));
    scenario.game = GameId::Halo4;
    let grouped = placed_device_rest(&scenario, &machine, device).unwrap();
    assert_eq!((grouped.power, grouped.position), (0.0, 0.75), "Halo 4 uses the placement's groups");
}

#[test]
fn reach_sapien_keeps_megalo_props_and_drops_asymmetric_placements() {
    let Some(kit) = kit(GameId::HaloReach) else { return };
    let k = kit.tags();
    const SWORD: &str = "levels\\multi\\20_sword_slayer\\20_sword_slayer";
    sapien_keeps_the_symmetric_placements(&k, SWORD);

    // The campaign engine answers the megalo question yes in the editor.
    let sapien = load(&k, SWORD, &CreationOptions::default());
    let is_prop = |level: &Level, i: u32| level.scenario.placements[i as usize].multiplayer.as_ref().is_some_and(|mp| mp.hide_unless_megalo_required);
    let props = created(&sapien).into_iter().filter(|&i| is_prop(&sapien, i)).count();
    let game = load(&k, SWORD, &CreationOptions { game_mode: Some(CUSTOM_GAME), ..CreationOptions::default() });
    let game_props = created(&game).into_iter().filter(|&i| is_prop(&game, i)).count();
    eprintln!("20_sword_slayer: Sapien creates {props} megalo props, the custom game {game_props}");
    assert!(props > 0, "Sapien creates 20_sword_slayer's megalo props");
    assert_eq!(game_props, 0, "a game that asks for no label creates none");
}
