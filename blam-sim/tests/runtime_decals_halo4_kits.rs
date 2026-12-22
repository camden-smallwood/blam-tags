//! Halo 4's scenario decals (`structure_runtime_decals::decals_place`): placed
//! at load, projected onto the level's triangles, clipped to their boxes.
//!
//! - `ca_warhouse` (112 decals, all in `ca_warhouse_enviro_decals`) and
//!   `z11_valhalla` (124): every placement is read; most hit the level within
//!   the 1 wu ray; every piece on a cluster's own surface lies inside its
//!   decal's box, with UVs in the unit square. The control: the same
//!   placements lifted 1,000 wu above the level hit nothing.
//! - `ca_blood_crash` has no decal: nothing is placed (the control for the
//!   counts).
//!
//! Kit from `BLAM_TEST_H4EK` (root). Counts print.

mod visibility_common;

use std::collections::BTreeSet;
use std::sync::Arc;

use blam_sim::structures::structure_runtime_decals::{PlacedDecals, decals_place};
use blam_tags::game::GameId;
use visibility_common::{check_decals, kit, level};

const WARHOUSE: &str = "levels\\multi\\ca_warhouse\\ca_warhouse";
const VALHALLA: &str = "levels\\multi\\z11_valhalla\\z11_valhalla";
const BLOOD_CRASH: &str = "levels\\multi\\ca_blood_crash\\ca_blood_crash";

/// The vertices of every piece on a cluster's surface inside its decal's box
/// about its center (the half-extents and the depth half-size `min(ex, ey)`: a
/// clipped corner lies at all three, plus 0.1 for the bias), and every UV in
/// the unit square. A piece on an instance is in the instance's space.
fn check_boxes(name: &str, decals: &PlacedDecals) {
    let mut on_clusters = 0;
    for mesh in &decals.meshes {
        let [ex, ey] = mesh.extents;
        let depth = ex.min(ey);
        let reach = (ex * ex + ey * ey + depth * depth).sqrt() + 0.1;
        on_clusters += usize::from(mesh.instance.is_none());
        for v in &mesh.vertices {
            assert!(v.texcoord.iter().all(|t| (0.0..=1.0).contains(t)), "{name}: UV {:?}", v.texcoord);
            if mesh.instance.is_none() {
                let position = v.position.to_array();
                let d = (0..3).map(|k| (position[k] - mesh.center[k]).powi(2)).sum::<f32>().sqrt();
                assert!(d <= reach, "{name}: decal {} vertex {position:?} is {d} from its center (reach {reach})", mesh.scenario_decal);
            }
        }
    }
    eprintln!("{name}: {on_clusters} pieces on clusters, {} on instances", decals.meshes.len() - on_clusters);
}

fn project(path: &str, name: &str, at_least: usize) {
    let Some(kit) = kit(GameId::Halo4) else { return };
    let tags = kit.tags();
    let mut level = level(&tags, path, None);
    let placements = level.scenario.decals.len();
    let decals = decals_place(&level, &tags, 4).unwrap_or_else(|error| panic!("{name}: {error}"));
    let placed: BTreeSet<u32> = decals.meshes.iter().map(|mesh| mesh.scenario_decal).collect();
    eprintln!("{name}: {placements} scenario decals, {} placed in {} pieces, {} systems", placed.len(), decals.meshes.len(), decals.systems.len());
    assert!(placements >= at_least, "{name}: {placements} placements read");
    assert!(decals.systems.iter().any(|(_, system)| system.is_some()), "{name}: no decal system read");
    assert!(placed.len() * 2 >= placements, "{name}: only {} of {placements} decals hit the level", placed.len());
    check_decals(name, &level, &decals);
    check_boxes(name, &decals);
    // The control: lifted far above the level, nothing is in reach.
    for decal in Arc::make_mut(&mut Arc::make_mut(&mut level.scenario).decals) {
        decal.position.z += 1000.0;
    }
    let none = decals_place(&level, &tags, 4).unwrap_or_else(|error| panic!("{name}: {error}"));
    assert!(none.meshes.is_empty(), "the control: {} pieces of lifted decals", none.meshes.len());
}

#[test]
fn warhouse_decals_project_onto_the_level() {
    project(WARHOUSE, "ca_warhouse", 100);
}

#[test]
fn valhalla_decals_project_onto_the_level() {
    project(VALHALLA, "z11_valhalla", 100);
}

#[test]
fn blood_crash_has_no_decals() {
    let Some(kit) = kit(GameId::Halo4) else { return };
    let tags = kit.tags();
    let level = level(&tags, BLOOD_CRASH, None);
    let decals = decals_place(&level, &tags, 4).unwrap_or_else(|error| panic!("{error}"));
    assert!(level.scenario.decals.is_empty() && decals.meshes.is_empty());
}
