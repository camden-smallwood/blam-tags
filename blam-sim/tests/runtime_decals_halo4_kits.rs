//! W1c's kit gates for Halo 4's scenario decals
//! (`structure_runtime_decals_halo4`): placed at load, projected onto the
//! level's triangles, clipped to their boxes.
//!
//! - `ca_warhouse` (112 decals, all in `ca_warhouse_enviro_decals`) and
//!   `z11_valhalla` (124): every placement is read with its extras; most hit
//!   the level within the 1 wu ray; every mesh lies inside its decal's box
//!   about its hit, with UVs in the unit square. The control: the same
//!   placements lifted 1,000 wu above the level hit nothing.
//! - `ca_blood_crash` has no decal: nothing is placed (the control for the
//!   counts).
//!
//! Kits from `BLAM_TEST_H4EK` (root) through `blam_tags::test_kits`.
//! Release only. Counts print.

use blam_sim::objects::object_placement::CreationOptions;
use blam_sim::scenario::scenario_zone_state::{Level, level_load};
use blam_sim::structures::structure_runtime_decals_halo4::{Halo4DecalInputs, Halo4Decals, halo4_decal_inputs_load, halo4_decals};
use blam_sim::tag_files::KitFolder;
use blam_tags::game::GameId;
use blam_tags::test_kits::{definitions_root, kit_tags};

const WARHOUSE: &str = "levels\\multi\\ca_warhouse\\ca_warhouse";
const VALHALLA: &str = "levels\\multi\\z11_valhalla\\z11_valhalla";
const BLOOD_CRASH: &str = "levels\\multi\\ca_blood_crash\\ca_blood_crash";

fn load(path: &str) -> Option<(KitFolder, Level)> {
    let Some(tags) = kit_tags("BLAM_TEST_H4EK") else {
        eprintln!("kit skipped: BLAM_TEST_H4EK unset");
        return None;
    };
    let mut kit = KitFolder::new(GameId::Halo4, tags, definitions_root());
    let level = level_load(&mut kit, path, None, &CreationOptions::default()).unwrap_or_else(|e| panic!("{path}: {e:?}"));
    Some((kit, level))
}

fn print(name: &str, inputs: &Halo4DecalInputs, decals: &Halo4Decals) {
    eprintln!(
        "{name}: {} scenario decals, {} placed, {} systems, override {}, counts {:?}",
        inputs.decals.len() + inputs.gated_out + inputs.unplaceable,
        inputs.decals.len(),
        inputs.systems.len(),
        inputs.depth_bias_override,
        decals.counts
    );
    for w in decals.warnings.iter().take(10) {
        eprintln!("  warning: {w}");
    }
}

/// Every mesh's vertices inside its box about its hit (the half-extents and
/// the depth half-size `min(ex, ey)`: a clipped corner lies at all three,
/// plus 0.1 for the bias), its UVs in the unit square, its hit within the
/// ray's reach of its placement.
fn check_meshes(name: &str, inputs: &Halo4DecalInputs, decals: &Halo4Decals) {
    for mesh in &decals.meshes {
        let [ex, ey] = mesh.extents;
        let depth = ex.min(ey);
        let reach = (ex * ex + ey * ey + depth * depth).sqrt() + 0.1;
        for v in &mesh.vertices {
            let d = (0..3).map(|k| (v.position[k] - mesh.hit_point[k]).powi(2)).sum::<f32>().sqrt();
            assert!(d <= reach, "{name}: decal {} vertex {:?} is {d} from its hit (reach {reach})", mesh.scenario_decal, v.position);
            assert!(v.texcoord.iter().all(|t| (0.0..=1.0).contains(t)), "{name}: UV {:?}", v.texcoord);
        }
        let input = inputs.decals.iter().find(|i| i.scenario_decal == mesh.scenario_decal).expect("a mesh of a placed decal");
        let d = (0..3).map(|k| (input.origin[k] - mesh.hit_point[k]).powi(2)).sum::<f32>().sqrt();
        assert!(d <= 1.0 + 1e-3, "{name}: decal {} hit {d} wu from its origin", mesh.scenario_decal);
    }
}

fn gate(path: &str, name: &str, at_least: usize) {
    let Some((mut kit, level)) = load(path) else { return };
    let inputs = halo4_decal_inputs_load(&mut kit, &level);
    let decals = halo4_decals(&level, &inputs);
    print(name, &inputs, &decals);
    assert!(inputs.decals.len() >= at_least, "{name}: {} placements read", inputs.decals.len());
    assert!(!inputs.systems.is_empty(), "{name}: no decal system read");
    assert!(!inputs.warnings.iter().any(|w| w.starts_with("decal extras")), "{name}: the extras did not line up with the scenario decals");
    let hit = inputs.decals.len() - decals.counts.no_hit - decals.counts.no_system;
    assert!(hit * 2 >= inputs.decals.len(), "{name}: only {hit} of {} decals hit the level", inputs.decals.len());
    assert!(decals.counts.triangles > 0 && !decals.meshes.is_empty());
    check_meshes(name, &inputs, &decals);
    // The control: lifted far above the level, nothing is in reach.
    let mut lifted = inputs.clone();
    for input in &mut lifted.decals {
        input.origin[2] += 1000.0;
    }
    let none = halo4_decals(&level, &lifted);
    eprintln!("{name} lifted 1000 wu: {:?}", none.counts);
    assert!(none.meshes.is_empty() && none.counts.no_hit == lifted.decals.len() - none.counts.no_system, "the control: lifted decals hit something");
}

#[test]
fn warhouse_decals_project_onto_the_level() {
    gate(WARHOUSE, "ca_warhouse", 100);
}

#[test]
fn valhalla_decals_project_onto_the_level() {
    gate(VALHALLA, "z11_valhalla", 100);
}

#[test]
fn blood_crash_has_no_decals() {
    let Some((mut kit, level)) = load(BLOOD_CRASH) else { return };
    let inputs = halo4_decal_inputs_load(&mut kit, &level);
    let decals = halo4_decals(&level, &inputs);
    print("ca_blood_crash", &inputs, &decals);
    assert!(inputs.decals.is_empty() && decals.meshes.is_empty());
}
