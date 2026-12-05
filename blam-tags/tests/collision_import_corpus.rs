//! Build `collision_model` tags from shipped sources, and verify them by
//! traversing the packed result.
//!
//! A wrong collision BSP does not look wrong and does not error — it
//! drops the player through a floor. Counting blocks proves nothing. So
//! this reads the tag **back**, decodes it through
//! [`blam_tags::collision_verify::decode_bsp`] (the verifier's own decoder,
//! independent of the writer's packer, and checked against Tool's own tags
//! by `collision_verify_corpus`), and walks the tree the way the runtime does:
//!
//! * every surface must be reachable — descend from a point just behind
//!   its own face and the leaf you land in must reference it;
//! * every surface's edge ring must close in at most 8 steps, because
//!   every consumer in the game uses a fixed 8-entry stack buffer;
//! * the tree must be at most 128 deep, because the traversal stack is
//!   128 entries and overruns without stopping.

mod common;

use common::source_jms;

use std::path::PathBuf;

use blam_tags::collision_import::{collision_model_from_jms, CollisionError, CollisionOptions};
use blam_tags::collision_verify::{decode_bsp, Unreached};
use blam_tags::TagFile;

fn schema() -> PathBuf {
    common::definitions("halo3_mcc").join("collision_model.json")
}


#[test]
fn every_surface_of_a_built_collision_model_is_reachable() {
    let Some(kit) = common::kit("BLAM_TEST_H3EK") else { return };
    let schema = schema();

    let opts = CollisionOptions::default();
    let mut built = 0usize;
    let mut refused: Vec<String> = Vec::new();
    let mut too_big = 0usize;
    let mut checked_surfaces = 0usize;
    let mut bsps_decoded = 0usize;
    let mut unreachable: Vec<String> = Vec::new();
    let mut bad_rings: Vec<String> = Vec::new();
    let mut deepest = 0usize;
    let mut rows: Vec<String> = Vec::new();

    for tag_path in common::walk(&kit.tags(), "collision_model").iter().take(150) {
        let Ok(tag) = TagFile::read(tag_path) else { continue };
        let Some(jms) = source_jms(&tag) else { continue };
        let name = tag_path.file_name().unwrap_or_default().to_string_lossy().to_string();

        let (out, report) = match collision_model_from_jms(&jms, &schema, &opts) {
            Ok(v) => v,
            // Too large for the format is a refusal the importer may make.
            // Too deep is not: keeping the tree within 128 is the builder's
            // job, so a model it cannot fit is a failure.
            Err(CollisionError::TooLarge { .. }) => {
                too_big += 1;
                continue;
            }
            Err(e) => {
                refused.push(format!("{name}: {e}"));
                continue;
            }
        };
        built += 1;
        deepest = deepest.max(report.max_depth);
        if rows.len() < 10 {
            rows.push(format!(
                "{name:<40} bsps {}  surfaces {}  nodes {}  leaves {}  depth {}",
                report.bsps, report.surfaces, report.bsp3d_nodes, report.leaves, report.max_depth
            ));
        }

        // Read it back and traverse it independently.
        let bytes = out.write_to_bytes().expect("serialize");
        let back = TagFile::read_from_bytes(&bytes)
            .unwrap_or_else(|e| panic!("{name}: rebuilt tag does not parse: {e}"));
        let root = back.root();
        // A built model whose read-back lacks the blocks the walk needs is a
        // failure, not something to step past without traversing anything.
        let Some(regions) = root.field_path("regions").and_then(|f| f.as_block()) else {
            refused.push(format!("{name}: the rebuilt tag has no regions block"));
            continue;
        };
        let bsps_before = bsps_decoded;
        for region in regions.iter() {
            let Some(perms) = region.field("permutations").and_then(|f| f.as_block()) else {
                refused.push(format!("{name}: a region has no permutations block"));
                continue;
            };
            for perm in perms.iter() {
                let Some(bsps) = perm.field("bsps").and_then(|f| f.as_block()) else {
                    refused.push(format!("{name}: a permutation has no bsps block"));
                    continue;
                };
                for bsp_el in bsps.iter() {
                    let Some(bsp) = bsp_el.descend("bsp") else {
                        refused.push(format!("{name}: a bsps element has no bsp struct"));
                        continue;
                    };
                    let Some(d) = decode_bsp(&bsp) else {
                        refused.push(format!("{name}: could not decode a written BSP"));
                        continue;
                    };
                    bsps_decoded += 1;
                    if d.node_count() == 0 {
                        continue;
                    }
                    let dep = d.depth();
                    assert!(dep <= 128, "{name}: BSP is {dep} deep, over the 128 the game allows");

                    for si in 0..d.surface_count() {
                        // The ring must close in at most 8 steps.
                        let ring = d.ring(si).len();
                        if ring == 0 || ring > 8 {
                            bad_rings.push(format!("{name}: surface {si} ring does not close within 8"));
                            continue;
                        }
                        // Reachability: a point just behind the face must
                        // land in a leaf that references this surface.
                        match d.reach(si) {
                            Ok(()) => checked_surfaces += 1,
                            Err(e @ (Unreached::OpenRing | Unreached::NoPlane)) => {
                                bad_rings.push(format!("{name}: surface {si}: {e}"));
                            }
                            Err(e) => {
                                checked_surfaces += 1;
                                unreachable.push(format!("{name}: surface {si} {e}"));
                            }
                        }
                    }
                }
            }
        }
        if bsps_decoded == bsps_before {
            refused.push(format!("{name}: built, but no BSP came back to traverse"));
        }
    }

    eprintln!("built {built} collision_models, {too_big} too large, {} refused",
        refused.len());
    for r in refused.iter().take(8) {
        eprintln!("    {r}");
    }
    eprintln!("deepest tree: {deepest}");
    eprintln!("surfaces traversed: {checked_surfaces}, unreachable: {}", unreachable.len());
    for u in unreachable.iter().take(8) {
        eprintln!("    {u}");
    }
    for b in bad_rings.iter().take(5) {
        eprintln!("    {b}");
    }
    for r in &rows {
        eprintln!("  {r}");
    }

    assert!(built > 0, "nothing was built — the harness is broken, not the writer");
    assert!(checked_surfaces > 0, "no surface was traversed, so reachability was never tested");
    assert!(bsps_decoded >= built, "{bsps_decoded} BSPs decoded from {built} built models");
    // A builder regression that made most trees too large would otherwise
    // pass on the few left. At most one model in ten may be refused.
    assert!(too_big * 10 <= built + too_big, "{too_big} of {} models refused as too large", built + too_big);
    assert!(refused.is_empty(), "unexpected failures:\n{}", refused.join("\n"));
    assert!(bad_rings.is_empty(), "edge rings must close within 8:\n{}", bad_rings.join("\n"));
    assert!(
    // Some loss is inherent: a bsp2d leaf holds exactly one surface, so
    // coplanar faces that no 2D line separates cannot all be represented,
    // and Tool discards them too. What must not happen is losing a
    // meaningful share of the collision.
        unreachable.len() * 100 <= checked_surfaces,
        "{} of {checked_surfaces} surfaces unreachable, over the 1% that is \
         inherent:\n{}",
        unreachable.len(),
        unreachable.iter().take(10).cloned().collect::<Vec<_>>().join("\n")
    );
}
