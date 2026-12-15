//! W1c's kit gates for Halo 4's patchy fog and light shafts
//! (`sky_atm::patchy_fog_halo4`, `sky_atm::light_shafts_halo4`).
//!
//! - `ca_gore_valley`, `ca_blood_crash`, `ca_redoubt` (each sets `Patchy
//!   Fog Enabled` in its `fogg`, the census of 2026-12-10): the scenario's
//!   `atmosphere_globals` names a fog bitmap, some setting keeps a sheet
//!   density after the tag load, a view at the first cluster draws patchy
//!   fog and its first sheet lies past the near plane. The control: the same
//!   settings with the patchy flag cleared draw none.
//! - `ca_redoubt` (light shaft intensity above 0): the shafts have a source
//!   (the fog light or a baked sun). The control: the blend with every
//!   setting's shaft intensity at 0 has none.
//!
//! Kit from `BLAM_TEST_H4EK` through `blam_tags::test_kits`. Release only.
//! Not run by its author (no build this round): every count prints.

use blam_sim::objects::object_placement::CreationOptions;
use blam_sim::scenario::scenario_level_assembly_halo4::{Halo4AssemblyOptions, halo4_level_assembly_with};
use blam_sim::scenario::scenario_zone_state::level_load;
use blam_sim::sky_atm::light_shafts_halo4::halo4_light_shaft_source;
use blam_sim::sky_atm::patchy_fog_halo4::{Halo4FogExtras, Halo4PatchyFogState, Halo4PatchyView, halo4_fog_extras_postprocess, halo4_patchy_fog_load};
use blam_sim::tag_files::BackendTags;
use blam_tags::game::GameId;
use blam_tags::math::RealPoint3d;
use blam_tags::test_kits::{definitions_root, kit_tags};

const GORE_VALLEY: &str = "levels\\multi\\ca_gore_valley\\ca_gore_valley";
const BLOOD_CRASH: &str = "levels\\multi\\ca_blood_crash\\ca_blood_crash";
const REDOUBT: &str = "levels\\multi\\ca_redoubt\\ca_redoubt";

fn kit() -> Option<BackendTags> {
    let tags = kit_tags("BLAM_TEST_H4EK")?;
    Some(BackendTags::kit_folder(GameId::Halo4, tags, definitions_root()))
}

/// The patchy fog of `scenario` from a view at its first cluster's centre,
/// lowered to the full-intensity height so the height attenuation keeps it.
fn patchy_draws(scenario: &str) {
    let Some(mut k) = kit() else {
        eprintln!("patchy_fog_halo4_kits: BLAM_TEST_H4EK unset, {scenario} skipped");
        return;
    };
    let level = level_load(&mut k, scenario, None, &CreationOptions::default()).unwrap_or_else(|e| panic!("{scenario}: {e:?}"));
    let a = halo4_level_assembly_with(&level, &mut k, &Halo4AssemblyOptions { object_lighting: false, decorators: false, light_decorators: false });
    let patchy = halo4_patchy_fog_load(&mut k, &a.atmosphere);
    let enabled = patchy.extras.iter().filter(|e| e.patchy.sheet_density > 0.0).count();
    eprintln!(
        "{scenario}: atgf {:?}, {} settings ({enabled} with patchy density), palette {}, dumplings {}, warnings {:?}",
        patchy.globals.as_ref().map(|g| (g.fog_bitmap.as_ref().map(|r| r.path.clone()), g.texture_repeat_rate, g.distance_between_sheets, g.depth_fade_factor, g.wind_strength.is_some())),
        patchy.extras.len(),
        a.atmosphere.palette.len(),
        a.atmosphere.dumplings.len(),
        patchy.warnings
    );
    let globals = patchy.globals.as_ref().expect("the scenario names atmosphere globals");
    assert!(globals.fog_bitmap.is_some(), "atgf names no fog bitmap");
    assert!(enabled > 0, "no setting keeps a sheet density after the tag load");
    let lb = level.bsps.first().expect("an active BSP");
    let b = a.bsp(lb.index).expect("the BSP assembled");
    let c = lb.structure.clusters.first().expect("a cluster");
    let centre = RealPoint3d { x: (c.bounds[0].lower + c.bounds[0].upper) / 2.0, y: (c.bounds[1].lower + c.bounds[1].upper) / 2.0, z: (c.bounds[2].lower + c.bounds[2].upper) / 2.0 };
    let cluster = b.atmosphere.first().copied().flatten();
    let blend = patchy.sample(&a.atmosphere, cluster, centre, a.sun(lb.index));
    eprintln!("  view at {centre:?} (cluster atmosphere {cluster:?}): patchy {:?}", blend.patchy);
    let p = patchy.parameters(&blend).expect("the view draws patchy fog");
    let eye = [centre.x, centre.y, p.full_height + p.distance_between_sheets * p.sheets as f32];
    let view = Halo4PatchyView {
        eye,
        forward: [1.0, 0.0, 0.0],
        up: [0.0, 0.0, 1.0],
        near: 0.0625,
        scale: [0.75, 1.333],
        off_centre: [0.0; 2],
        inverse_z: [0.0, 16.0, -1.0, 0.0],
        window: [0, 0, 1280, 720],
    };
    let mut state = Halo4PatchyFogState::default();
    let constants = state.evaluate(&p, &view, 0.0).expect("not attenuated at the full-intensity height");
    eprintln!("  first sheet {} wu, fades {:?}, tint {:?}", constants.sheet_depths[0][0], constants.sheet_fade_factors, constants.tint_color);
    assert!(constants.sheet_depths[0][0] >= view.near && constants.sheet_depths[0][0] <= view.near + p.distance_between_sheets);
    assert!(constants.optical_depth_scale[0] < 0.0, "the optical depth falls with density");
    // The control: the patchy flag cleared on every setting.
    let mut cleared = patchy.clone();
    for e in &mut cleared.extras {
        let mut raw: Halo4FogExtras = *e;
        raw.patchy.sheet_density = 1.0;
        halo4_fog_extras_postprocess(&mut raw, false, true);
        e.patchy.sheet_density = raw.patchy.sheet_density;
    }
    let bare = cleared.sample(&a.atmosphere, cluster, centre, a.sun(lb.index));
    assert!(cleared.parameters(&bare).is_none(), "without the flag no sheet density survives");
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
    let Some(mut k) = kit() else {
        eprintln!("redoubt_has_a_shaft_source: BLAM_TEST_H4EK unset, skipped");
        return;
    };
    let level = level_load(&mut k, REDOUBT, None, &CreationOptions::default()).unwrap_or_else(|e| panic!("{REDOUBT}: {e:?}"));
    let a = halo4_level_assembly_with(&level, &mut k, &Halo4AssemblyOptions { object_lighting: false, decorators: false, light_decorators: false });
    let patchy = halo4_patchy_fog_load(&mut k, &a.atmosphere);
    let lb = level.bsps.first().expect("an active BSP");
    let b = a.bsp(lb.index).expect("the BSP assembled");
    let c = lb.structure.clusters.first().expect("a cluster");
    let centre = RealPoint3d { x: (c.bounds[0].lower + c.bounds[0].upper) / 2.0, y: (c.bounds[1].lower + c.bounds[1].upper) / 2.0, z: (c.bounds[2].lower + c.bounds[2].upper) / 2.0 };
    let suns: Vec<_> = level.bsps.iter().filter_map(|x| a.sun(x.index)).collect();
    let blend = patchy.sample(&a.atmosphere, b.atmosphere.first().copied().flatten(), centre, a.sun(lb.index));
    eprintln!("ca_redoubt shafts: {:?}, fog light weight {}, {} suns", blend.shaft, blend.fog_light_weight, suns.len());
    let source = halo4_light_shaft_source(&blend, &suns).expect("ca_redoubt's shafts have a source");
    eprintln!("  source {source:?}");
    let mut dark = blend;
    dark.shaft.intensity = 0.0;
    assert!(halo4_light_shaft_source(&dark, &suns).is_none(), "the control: no shaft weight, no source");
}
