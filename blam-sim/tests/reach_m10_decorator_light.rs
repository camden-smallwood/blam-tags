//! m10's sunk cliff rocks: decorator set `tree_m10_cliffs`, placements
//! 4827, 4829 and 4830 (type 2, the rock), which sit partly inside the
//! cliff near (181.34, 31.33, −8.78). In the level shot from (189.43, 37.28,
//! −1.79) two are lit and 4829 is flat dark.
//!
//! - Ownership is the game's rule. `structure_bsp_build_decorators_from_scenario`
//!   (X `0x82FECD90`, `reach_tag_test` `0x140125FD0`) runs per BSP as each
//!   connects; `find_decorator_cluster` (X `0x82FF0450`) takes the point's
//!   leaf in *that* BSP's collision (four 0.05 nudges along the rotated up),
//!   then its `leaves` cluster; a placement whose `bsp index` (+72, u16) is
//!   already another BSP's is dropped unless `cloned bsp flags` name it.
//!   `scenario_decorator_block_postprocess` (X `0x83443DB0`) resets +72..+77
//!   to NONE at load, so the first BSP in connect order to find a leaf owns
//!   it. The tag keeps the claim of the editor's last build (+72 is the low
//!   half of the `bsp index` long): 0 for all three, `m10_000`.
//! - The light does not depend on the owner beyond `lit`
//!   (`lightmaps_available(bsp) && light_decorators`, X `0x82797938`):
//!   `c_geometry_sampler::sample` (X `0x82F49A08`) tests every loaded BSP
//!   (`collision_test_vector_attached` with BSP −1) and reads the lightmap of
//!   the BSP it hits.
//!
//! - The cause of the dark rock: the sampler met instances on their
//!   `collision info` shell. The game's rays (`geometry_test_vector` X
//!   `0x82F43E00`, flags `0x4811` | bit 3) set bit 4, the render-only BSPs,
//!   so an instance is met on its `render bsp`. On the shell three of
//!   4829's ten rays met `m10_000` instance 351 from behind, 6–7 wu below
//!   the rock (its normals facing down, DC ≈ 0.005–0.05), and its light came
//!   out a twentieth of its neighbours'.
//!
//! Kit from `BLAM_TEST_HREK`. Release only. The census prints each
//! placement's owner, cluster, light bytes and every ray's sample, for the
//! cause of the dark rock.

use blam_sim::decorators::decorator_bake_reach::{ReachDecoratorLighting, dual_vmf_to_sh9, placement_rays, reach_decorator_bake, reach_decorator_inputs_load};
use blam_sim::geometry::geometry_sampling::{SamplingOptions, level_sampling_load};
use blam_sim::geometry::geometry_sampling_reach::{reach_sample, reach_sampling_load};
use blam_sim::objects::object_placement::CreationOptions;
use blam_sim::scenario::scenario_zone_state::level_load;
use blam_sim::tag_files::BackendTags;
use blam_tags::TagFile;
use blam_tags::game::GameId;
use blam_tags::math::{RealPoint3d, RealVector3d};
use blam_tags::test_kits::{definitions_root, kit_tags};

const M10: &str = "levels\\solo\\m10\\m10";
const CLIFFS: &str = "levels\\shared\\decorators\\tree_m10_cliffs\\tree_m10_cliffs";
const ROCKS: [usize; 3] = [4827, 4829, 4830];

/// The colour the shader reads from bytes 12–15: `rgb/255 · 2^(a/4 − 31.75)`.
fn decode_light(b: &[u8]) -> [f32; 3] {
    [0, 1, 2].map(|c| f32::from(b[12 + c]) / 255.0 * 2f32.powf(f32::from(b[15]) / 4.0 - 31.75))
}

fn luminance(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

#[test]
fn m10_sunk_rocks_are_owned_as_the_game_owns_them() {
    let Some(tags) = kit_tags("BLAM_TEST_HREK") else { return };
    let kit = BackendTags::kit_folder(GameId::HaloReach, tags.clone(), definitions_root());
    let level = level_load(&kit, M10, None, &CreationOptions::default()).unwrap_or_else(|e| panic!("{M10}: {e:?}"));
    eprintln!("m10: {:?}, active {:#x}, bsps {:?}", level.selection, level.active.0, level.bsps.iter().map(|b| (b.index, b.lightmap.is_some())).collect::<Vec<_>>());
    let inputs = reach_decorator_inputs_load(&kit, &level);
    let set = inputs.sets.iter().position(|s| s.set.as_ref().is_some_and(|r| r.path.eq_ignore_ascii_case(CLIFFS))).expect("m10 places tree_m10_cliffs");
    let def = inputs.sets[set].definition.clone().expect("tree_m10_cliffs loads");

    // The editor's last claim, as the tag keeps it: +72, the low half of
    // the `bsp index` long (the tag is little-endian).
    let scenario = TagFile::read(tags.join("levels/solo/m10/m10.scenario")).expect("m10.scenario");
    let root = scenario.root();
    let stored = |placement: usize| -> Option<u16> {
        let sets = root.field("decorators")?.as_block()?.element(0)?.field("sets")?.as_block()?;
        let p = sets.element(set)?.field("placements")?.as_block()?.element(placement)?;
        let claim = p.read_int_any("bsp index")? as i32 as u32 as u16;
        (claim != 0xFFFF).then_some(claim)
    };

    let mappings = level_sampling_load(&kit, &level, SamplingOptions::default());
    let sampling = reach_sampling_load(&kit, &level);
    let lighting = ReachDecoratorLighting { mappings: &mappings, sampling: &sampling, light: true };
    let baked = reach_decorator_bake(&level, &inputs, Some(&lighting));

    // Every placement of the set within 8 wu of the rocks, for the outlier
    // census.
    let near = |p: usize| inputs.sets[set].placements[p].position;
    let hit = RealPoint3d { x: 181.34, y: 31.33, z: -8.78 };
    for (pi, p) in inputs.sets[set].placements.iter().enumerate() {
        if p.position.distance_to(hit) > 8.0 {
            continue;
        }
        let owners: Vec<_> = baked.bsps.iter().flat_map(|b| b.slots.iter().filter(move |s| s.set == set && s.placement == pi).map(move |s| (b, *s))).collect();
        for (b, s) in &owners {
            let bytes = &b.buffers[s.buffer][s.byte..s.byte + 16];
            let c = decode_light(bytes);
            eprintln!(
                "  placement {pi} type {} at {:?}: bsp {} cluster {} block {} stored claim {:?}; light bytes {:?} sun {} → {c:?} (luminance {:.4})",
                p.type_index,
                near(pi),
                b.bsp,
                s.cluster,
                s.block,
                stored(pi),
                &bytes[12..16],
                bytes[4],
                luminance(c)
            );
        }
        if owners.is_empty() {
            eprintln!("  placement {pi} type {} at {:?}: not built; stored claim {:?}", p.type_index, near(pi), stored(pi));
        }
    }

    let mut lit = Vec::new();
    for rock in ROCKS {
        let owners: Vec<_> = baked.bsps.iter().flat_map(|b| b.slots.iter().filter(move |s| s.set == set && s.placement == rock).map(move |s| (b, *s))).collect();
        assert_eq!(owners.len(), 1, "placement {rock} is built by exactly one BSP");
        let (b, slot) = owners[0];
        // The independent witness: the editor's own build claimed it for
        // the same BSP.
        assert_eq!(stored(rock), Some(u16::from(b.bsp)), "placement {rock}: the bake's owner is the editor's");
        let bytes: &[u8; 16] = b.buffers[slot.buffer][slot.byte..slot.byte + 16].try_into().expect("16 bytes");
        let block = &b.clusters[slot.cluster][slot.block];
        let frame = placement_rays(&def, bytes, block.bounds_min, block.bounds_size);
        let at = |q: [f32; 3]| RealPoint3d { x: q[0], y: q[1], z: q[2] };
        eprintln!(
            "placement {rock}: bsp {} cluster {}; packed position {:?}, centre {:?} (in bsp {:?}); light bytes {:?}",
            b.bsp,
            slot.cluster,
            frame.position,
            frame.centre,
            level.collision.leaf_at(level.active, at(frame.centre)),
            &bytes[12..16]
        );
        lit.push(luminance(decode_light(bytes)));
        for (i, (origin, v)) in frame.rays.iter().enumerate() {
            let (outcome, s) = reach_sample(&level, &mappings, &sampling, at(*origin), RealVector3d { i: v[0], j: v[1], k: v[2] });
            match s {
                Some(s) => {
                    let sh = dual_vmf_to_sh9(&s.terms);
                    eprintln!(
                        "  ray {i} from {origin:?} along {v:?}: {outcome:?} bsp {} cluster {:?} instance {:?} at {:?} normal {:?} albedo {:?} DC {:?} terms {:?}",
                        s.bsp,
                        s.cluster,
                        s.instance,
                        s.point,
                        s.normal,
                        s.albedo,
                        [sh[0][0], sh[1][0], sh[2][0]],
                        s.terms
                    );
                    // The sampler meets front faces only, an instance's on
                    // its render bsp (`geometry_test_vector` X `0x82F43E00`:
                    // bits 4, 11 and 14): on the collision shell 4829's
                    // rays met instance 351 from behind.
                    let facing = s.normal[0] * v[0] + s.normal[1] * v[1] + s.normal[2] * v[2];
                    assert!(facing < 0.0, "placement {rock} ray {i}: the hit faces away from the ray ({facing})");
                }
                None => eprintln!("  ray {i} from {origin:?} along {v:?}: {outcome:?}"),
            }
        }
    }
    // 4829 lit as its neighbours are, within a factor of two (it was a
    // twentieth of them, 0.0032 against 0.065 and 0.069, lit from the shell's
    // back faces below the cliff).
    eprintln!("luminance: 4827 {:.4}, 4829 {:.4}, 4830 {:.4}", lit[0], lit[1], lit[2]);
    assert!(lit[1] * 2.0 > lit[0].min(lit[2]), "placement 4829 is dark beside its neighbours ({lit:?})");
}
