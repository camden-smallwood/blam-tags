//! Halo 4's patchy fog and light shafts (`sky_atm::patchy_fog`,
//! `sky_atm::patchy_fog_halo4`, `sky_atm::light_shafts_halo4`) on kit levels.
//!
//! - `ca_gore_valley`, `ca_blood_crash`, `ca_redoubt` (each sets `Patchy Fog
//!   Enabled` in its `fogg`): the scenario's `atmosphere globals` name a fog
//!   bitmap, some setting keeps a sheet density after its load step, a view at
//!   the first cluster draws patchy fog and its first sheet lies past the near
//!   plane. The control: the same settings with the patchy flag cleared draw
//!   none.
//! - `ca_redoubt` (light shaft intensity above 0): the shafts have a source
//!   (the fog light or a baked sun). The control: the blend with no shaft
//!   intensity has none.
//!
//! Kit from `BLAM_TEST_H4EK` (root). Counts print.

mod visibility_common;

use blam_sim::game::game_rules::GameRules;
use blam_sim::scenario::scenario_level_assembly_halo4::Halo4LevelAssembly;
use blam_sim::scenario::scenario_zone_state::LoadedLevel;
use blam_sim::sky_atm::atmosphere::setting_weights;
use blam_sim::sky_atm::light_shafts_halo4::halo4_light_shaft_source;
use blam_sim::sky_atm::patchy_fog::{PatchyCamera, PatchyFogState, PatchyFogWeighted, SHEETS, patchy_constants};
use blam_sim::sky_atm::patchy_fog_halo4::{Halo4FogExtrasBlend, Halo4PatchyFogLevel, halo4_fog_extras_postprocess};
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_tags::game::GameId;
use visibility_common::{center_of, kit, loaded_level};

const GORE_VALLEY: &str = "levels\\multi\\ca_gore_valley\\ca_gore_valley";
const BLOOD_CRASH: &str = "levels\\multi\\ca_blood_crash\\ca_blood_crash";
const REDOUBT: &str = "levels\\multi\\ca_redoubt\\ca_redoubt";

fn load(scenario: &str) -> Option<LoadedLevel> {
    Some(loaded_level(&kit(GameId::Halo4)?.tags(), scenario, None))
}

fn own(level: &LoadedLevel) -> &Halo4LevelAssembly {
    level.assembly.halo4().expect("Halo 4's part of the assembly")
}

/// The first active BSP's first cluster and its middle.
fn first_cluster(level: &LoadedLevel) -> (ClusterReference, [f32; 3]) {
    let bsp = level.level.bsps.first().expect("an active BSP");
    let center = center_of(bsp.structure.clusters.first().expect("a cluster").bounds).expect("bounds");
    (ClusterReference { bsp: bsp.index, cluster: 0 }, [center.x, center.y, center.z])
}

/// The extras of `patchy` for a view in the middle of the first cluster.
fn sample(level: &LoadedLevel, patchy: &Halo4PatchyFogLevel) -> Halo4FogExtrasBlend {
    let (cluster, at) = first_cluster(level);
    let weights = setting_weights(level, at, Some(cluster));
    patchy.sample(&own(level).atmosphere, &weights.atmosphere, own(level).sun(cluster.bsp))
}

/// The patchy fog of `scenario` from a view at its first cluster's center,
/// moved to the full-intensity height so that the height leaves all of it.
fn patchy_draws(scenario: &str) {
    let Some(level) = load(scenario) else { return };
    let patchy = &own(&level).patchy;
    let atmosphere = &own(&level).atmosphere;
    let enabled = patchy.extras.iter().filter(|extras| extras.patchy.sheet_density > 0.0).count();
    let globals = patchy.globals.as_ref().expect("the scenario names atmosphere globals");
    eprintln!(
        "{scenario}: fog bitmap {:?}, repeat {}, sheets {} apart, depth fade {}, wind strength {}, {} settings ({enabled} with patchy density), palette {}, dumplings {}",
        globals.fog_bitmap.as_ref().map(|bitmap| bitmap.path.as_str()),
        globals.texture_repeat_rate,
        globals.distance_between_sheets,
        globals.depth_fade_factor,
        globals.wind_strength.is_some(),
        patchy.extras.len(),
        atmosphere.palette.len(),
        atmosphere.dumplings.len(),
    );
    assert!(globals.fog_bitmap.is_some(), "atgf names no fog bitmap");
    assert!(enabled > 0, "no setting keeps a sheet density after its load step");

    let (_, center) = first_cluster(&level);
    let blend = sample(&level, patchy);
    let weighted = PatchyFogWeighted::from(&blend.patchy);
    eprintln!("  view at {center:?}: {weighted:?}");
    assert!(weighted.draws(globals), "the view draws patchy fog");
    let full_height = weighted.reference_datum_plane + weighted.full_intensity_height;
    let camera = PatchyCamera {
        eye: [center[0], center[1], full_height + globals.distance_between_sheets * SHEETS as f32],
        forward: [1.0, 0.0, 0.0],
        up: [0.0, 0.0, 1.0],
        near: 0.0625,
        tan: [1.333, 0.75],
    };
    let mut state = PatchyFogState::default();
    state.advance(globals, &weighted, &camera, 0.0, true);
    let rules = GameRules::of(Some(GameId::Halo4)).sky;
    let constants = patchy_constants(rules, globals, &weighted, &state, &camera).expect("not attenuated at the full-intensity height");
    let first = constants.sheet_depths[0][0];
    eprintln!("  first sheet {first} wu, fades {:?}, tint {:?}", constants.sheet_fade_factors, constants.tint_color);
    assert!(first >= camera.near - 1e-3 && first <= camera.near + globals.distance_between_sheets + 1e-3);
    assert!(constants.optical_depth_scale[0] < 0.0, "the optical depth falls with density");

    // The control: the patchy flag cleared on every setting.
    let mut cleared = patchy.clone();
    for extras in &mut cleared.extras {
        extras.patchy.sheet_density = 1.0;
        halo4_fog_extras_postprocess(extras, false, true);
    }
    let bare = PatchyFogWeighted::from(&sample(&level, &cleared).patchy);
    assert!(!bare.draws(globals), "without the flag no sheet density survives");
}

#[test]
fn gore_valley_draws_patchy_fog() {
    patchy_draws(GORE_VALLEY);
}

#[test]
fn blood_crash_draws_patchy_fog() {
    patchy_draws(BLOOD_CRASH);
}

#[test]
fn redoubt_draws_patchy_fog() {
    patchy_draws(REDOUBT);
}

#[test]
fn redoubt_has_a_shaft_source() {
    let Some(level) = load(REDOUBT) else { return };
    let suns: Vec<_> = level.level.bsps.iter().filter_map(|bsp| own(&level).sun(bsp.index)).collect();
    let blend = sample(&level, &own(&level).patchy);
    eprintln!("ca_redoubt shafts: {:?}, fog light weight {}, {} suns", blend.shaft, blend.fog_light_weight, suns.len());
    let source = halo4_light_shaft_source(&blend, &suns).expect("ca_redoubt's shafts have a source");
    eprintln!("  source {source:?}");
    let mut dark = blend;
    dark.shaft.intensity = 0.0;
    assert!(halo4_light_shaft_source(&dark, &suns).is_none(), "the control: no shaft weight, no source");
}
