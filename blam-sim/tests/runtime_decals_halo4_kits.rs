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
use blam_sim::tag_files::BackendTags;
use blam_tags::game::GameId;
use blam_tags::test_kits::{definitions_root, kit_tags};

const WARHOUSE: &str = "levels\\multi\\ca_warhouse\\ca_warhouse";
const VALHALLA: &str = "levels\\multi\\z11_valhalla\\z11_valhalla";
const BLOOD_CRASH: &str = "levels\\multi\\ca_blood_crash\\ca_blood_crash";

fn load(path: &str) -> Option<(BackendTags, Level)> {
    let Some(tags) = kit_tags("BLAM_TEST_H4EK") else {
        eprintln!("kit skipped: BLAM_TEST_H4EK unset");
        return None;
    };
    let mut kit = BackendTags::kit_folder(GameId::Halo4, tags, definitions_root());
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
    let mut lifted = inputs;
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

/// Every `ca_warhouse` decal mesh carries the cluster it is seen from
/// (`decal_hit_cluster`: 5 cm off its hit along the normal), which the
/// renderer's cluster walk draws it with; a mesh with none is never drawn.
/// Printed beside it: how many hits answer a cluster on the surface itself,
/// and how many of those differ from the facing side's (the cluster behind
/// the wall). The control: the point 5 cm behind the surface answers a
/// different cluster or none for at least one mesh.
#[test]
fn warhouse_decals_take_the_cluster_they_face() {
    use blam_sim::physics::collisions::LeafLocator;
    use blam_sim::structures::structure_runtime_decals_halo4::{HIT_CLUSTER_OFFSET, decal_hit_cluster};
    use blam_tags::math::RealPoint3d;
    let Some((mut kit, level)) = load(WARHOUSE) else { return };
    let inputs = halo4_decal_inputs_load(&mut kit, &level);
    let decals = halo4_decals(&level, &inputs);
    let at = |p: [f32; 3]| level.collision.cluster_at(level.active, RealPoint3d { x: p[0], y: p[1], z: p[2] }).map(|c| (c.bsp, c.cluster));
    let off = |m: &blam_sim::structures::structure_runtime_decals_halo4::Halo4DecalMesh, k: f32| std::array::from_fn::<f32, 3, _>(|i| m.hit_point[i] + m.hit_normal[i] * k);
    let (mut missing, mut on_surface, mut surface_differs, mut behind_differs) = (0, 0, 0, 0);
    for mesh in &decals.meshes {
        assert_eq!(mesh.hit_cluster, decal_hit_cluster(&level, mesh.hit_point, mesh.hit_normal), "decal {}: the mesh keeps the lookup's cluster", mesh.scenario_decal);
        missing += usize::from(mesh.hit_cluster.is_none());
        let surface = at(mesh.hit_point);
        on_surface += usize::from(surface.is_some());
        surface_differs += usize::from(surface != at(off(mesh, HIT_CLUSTER_OFFSET)));
        behind_differs += usize::from(at(off(mesh, -HIT_CLUSTER_OFFSET)) != at(off(mesh, HIT_CLUSTER_OFFSET)));
    }
    eprintln!(
        "ca_warhouse: {} meshes, {missing} with no cluster; on the surface {on_surface} answer one, {surface_differs} differ from the facing side; behind it {behind_differs} differ",
        decals.meshes.len()
    );
    assert!(!decals.meshes.is_empty());
    assert_eq!(missing, 0, "decal meshes with no cluster are never drawn by a cluster walk");
    assert!(behind_differs > 0, "the control: no decal's two sides differ, so the side would not matter");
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
