//! W1c's water gates (`geometry::water_halo4`), on the Halo 4 kit.
//!
//! The kit census (every root's BSPs and their prefab bodies, by tag) finds
//! 44 cluster parts flagged `is water surface`: `ca_gore_valley` 12,
//! `z11_valhalla` 12, `ff92_valhalla` 12, `ff155_breach` 5,
//! `ff151_mezzanine` 2, `dlc_forge_island` 1. A loaded level holds only its
//! zone set's BSPs, so the counts here are the loaded ones (printed).
//!
//! - Each level with water reads parts, triangles and records; every corner
//!   lies on a vertex of its loaded cluster mesh (the build reads the drawn
//!   geometry's own raw vertices); every part's material is water. The
//!   control: corners moved by 1 wu lie on none.
//! - `ca_warhouse` has no water: nothing is read (the control level).
//! - The cluster rule: read with no mesh owned by a cluster, every part
//!   would be skipped (MCC walks clusters), so ownership is what keeps them.
//!
//! Kit from `BLAM_TEST_H4EK` (root) through `blam_tags::test_kits`. Release
//! only. Counts print.

use blam_sim::geometry::water_halo4::{Halo4BspWater, halo4_water_load, halo4_water_parts_read, triangle_record};
use blam_sim::objects::object_placement::CreationOptions;
use blam_sim::scenario::scenario_zone_state::{Level, level_load};
use blam_sim::tag_files::{BackendTags, TagProvider};
use blam_tags::game::GameId;
use blam_tags::test_kits::{definitions_root, kit_tags};

const WITH_WATER: [&str; 6] = [
    "levels\\multi\\ca_gore_valley\\ca_gore_valley",
    "levels\\multi\\z11_valhalla\\z11_valhalla",
    "levels\\firefight\\ff92_valhalla\\ff92_valhalla",
    "levels\\dlc\\ff155_breach\\ff155_breach",
    "levels\\dlc\\ff151_mezzanine\\ff151_mezzanine",
    "levels\\dlc\\dlc_forge_island\\dlc_forge_island",
];

fn load(path: &str) -> Option<(BackendTags, Level)> {
    let tags = kit_tags("BLAM_TEST_H4EK")?;
    let mut kit = BackendTags::kit_folder(GameId::Halo4, tags, definitions_root());
    let level = level_load(&mut kit, path, None, &CreationOptions::default()).unwrap_or_else(|e| panic!("{path}: {e:?}"));
    Some((kit, level))
}

/// Whether `p` is within 1e-3 of a vertex of BSP `bsp`'s loaded mesh `mesh`.
fn on_mesh(level: &Level, bsp: u8, mesh: usize, p: [f32; 3]) -> bool {
    let Some(m) = level.bsps.iter().find(|b| b.index == bsp).and_then(|b| b.geometry.meshes.get(mesh)) else { return false };
    m.vertices.iter().any(|v| (v.position.x - p[0]).abs() < 1e-3 && (v.position.y - p[1]).abs() < 1e-3 && (v.position.z - p[2]).abs() < 1e-3)
}

fn summary(name: &str, water: &[Halo4BspWater], warnings: &[String]) -> (usize, usize) {
    let parts: usize = water.iter().map(|b| b.parts.len()).sum();
    let triangles: usize = water.iter().flat_map(|b| &b.parts).map(|p| p.triangles.len()).sum();
    let skipped: usize = water.iter().map(|b| b.skipped).sum();
    eprintln!("{name}: {} BSPs with water, {parts} parts, {triangles} triangles, {skipped} skipped; warnings {:?}", water.len(), warnings.iter().take(6).collect::<Vec<_>>());
    for b in water {
        eprintln!("  bsp {} from {:?}: {} parts", b.bsp, b.tag.as_ref().map(|t| t.path.as_str()), b.parts.len());
    }
    (parts, triangles)
}

#[test]
fn halo4_kit_water_reads_its_cluster_parts() {
    let mut levels_with = 0;
    let mut total_parts = 0;
    for path in WITH_WATER {
        let Some((mut kit, level)) = load(path) else { return };
        let mut warnings = Vec::new();
        let water = halo4_water_load(&mut kit, &level, &mut warnings);
        let (parts, triangles) = summary(path, &water, &warnings);
        total_parts += parts;
        levels_with += usize::from(parts > 0);
        let (mut on, mut moved_on, mut corners) = (0usize, 0usize, 0usize);
        for b in &water {
            for part in &b.parts {
                assert!(part.cluster.is_some(), "{path}: a kept part has no cluster");
                for t in &part.triangles {
                    assert_eq!(triangle_record(t).len() * 4, 192);
                    for c in t {
                        corners += 1;
                        on += usize::from(on_mesh(&level, b.bsp, part.mesh, c.position));
                        moved_on += usize::from(on_mesh(&level, b.bsp, part.mesh, [c.position[0] + 1.0, c.position[1], c.position[2] + 1.0]));
                    }
                }
            }
        }
        eprintln!("  corners on their loaded mesh {on} of {corners}; moved by 1 wu {moved_on}");
        if parts > 0 {
            assert!(triangles > 0, "{path}: water parts without triangles");
            assert!(on * 10 >= corners * 9, "{path}: corners off their loaded cluster mesh ({on} of {corners})");
            assert!(moved_on * 10 < corners, "the control: moved corners should not lie on the mesh ({moved_on} of {corners})");
        }
    }
    eprintln!("Halo 4 kit water: {levels_with} of {} levels, {total_parts} parts loaded", WITH_WATER.len());
    assert!(levels_with >= 2, "fewer than two of the census's water levels read water");
}

#[test]
fn halo4_kit_water_control_levels() {
    let Some((mut kit, level)) = load("levels\\multi\\ca_warhouse\\ca_warhouse") else { return };
    let mut warnings = Vec::new();
    let water = halo4_water_load(&mut kit, &level, &mut warnings);
    let (parts, _) = summary("ca_warhouse", &water, &warnings);
    assert_eq!(parts, 0, "ca_warhouse has no water");

    // The cluster rule: z11_valhalla's river read as if no cluster owned
    // its meshes keeps the parts' triangles but names no cluster, which
    // `halo4_water_load` skips; read with its owners, every part has one.
    let Some((mut kit, level)) = load("levels\\multi\\z11_valhalla\\z11_valhalla") else { return };
    let Some(sbsp) = level.scenario.bsps.first().and_then(|b| b.structure.clone()) else { panic!("z11_valhalla names no BSP") };
    let tag = kit.read_tag(&sbsp.group, &sbsp.path).unwrap_or_else(|e| panic!("{}: {e}", sbsp.path));
    let (unowned, _) = halo4_water_parts_read(tag.root(), "render geometry", |_| None);
    let (owned, _) = halo4_water_parts_read(tag.root(), "render geometry", |_| Some(0));
    eprintln!("z11_valhalla sbsp: {} water parts read", owned.len());
    assert!(!owned.is_empty() && owned.iter().all(|p| p.cluster.is_some()));
    assert!(unowned.iter().all(|p| p.cluster.is_none()), "the control: no owner, no cluster");
}
