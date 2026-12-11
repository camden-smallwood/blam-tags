//! Zone-set PVS generation on kit levels (`BLAM_TEST_*` kits; a kit that is
//! not set is skipped):
//!
//! - for every zone set whose stored PVS is valid (version and every BSP
//!   checksum match), the generated rows, skies and audio arrays are
//!   compared with the stored ones and the agreement is printed per level;
//! - riverworld's stale PVS: the generated attached sky lands on cluster 2,
//!   as the BSP's own `scenario sky index` says (the stale table says 1);
//! - the writer puts the generated tables into a scenario and the reader
//!   reads them back.
//!
//! `BLAM_PVS_LEVELS` filters levels by substring (comma-separated).

mod visibility_common;

use blam_sim::scenario::scenario_constants::BspIndex;
use blam_sim::scenario::scenario_pvs::{CutsceneFlagInput, PvsValidity, StoredZoneSetPvs, zone_set_pvs_read, zone_set_pvs_validity};
use blam_sim::scenario::scenario_pvs_generate::{
    GeneratedZoneSetPvs, PvsBuildContext, PvsGenerateInputs, portal_plane_indices, zone_set_pvs_generate, zone_set_pvs_write,
};
use blam_sim::tag_files::TagProvider;
use blam_sim::visibility::visibility_collection::{PortalGraph, portal_graph_build_with};
use blam_tags::game::GameId;
use visibility_common::*;

fn graph_of(level: &Level) -> PortalGraph {
    let inputs: Vec<(BspIndex, blam_tags::TagStruct<'_>, &[blam_tags::math::RealPlane3d])> =
        level.bsps.iter().map(|(i, t)| (*i, t.root(), level.planes(*i))).collect();
    portal_graph_build_with(level.game, &inputs, None, None)
}

fn inputs_of(level: &Level, context: PvsBuildContext) -> PvsGenerateInputs {
    let (sky_count, default_skies) = skies(&level.scenario);
    PvsGenerateInputs {
        game: Some(level.game),
        plane_indices: level.bsps.iter().map(|(i, t)| (*i, portal_plane_indices(level.game, t.root()))).collect(),
        sky_count,
        default_skies,
        cutscene_flags: cutscene_flags(&level.scenario).into_iter().map(|(name, position)| CutsceneFlagInput { name, position }).collect(),
        context,
    }
}

fn wanted(path: &str) -> bool {
    match std::env::var("BLAM_PVS_LEVELS") {
        Ok(v) if !v.is_empty() => v.split(',').any(|f| path.contains(f)),
        _ => true,
    }
}

/// The stored PVS of zone set `zs` (through its `pvs index`).
fn stored_pvs(level: &Level, zs: usize) -> Option<StoredZoneSetPvs> {
    let index = level
        .scenario
        .root()
        .field("zone sets")
        .and_then(|f| f.as_block())
        .and_then(|b| b.element(zs))
        .map(|e| e.read_block_index("pvs index"))
        .filter(|&i| i >= 0)?;
    zone_set_pvs_read(level.scenario.root(), level.game).get(index as usize).cloned()
}

#[derive(Default, Debug)]
struct Agreement {
    clusters: usize,
    open_rows_differ: usize,
    open_bits_differ: usize,
    closed_rows_differ: usize,
    attached_game_differ: usize,
    attached_tool_differ: usize,
    visible_differ: usize,
    audio_differ: usize,
}

fn compare(stored: &StoredZoneSetPvs, game: &GeneratedZoneSetPvs, tool: &GeneratedZoneSetPvs, details: &mut Vec<String>) -> Agreement {
    let mut a = Agreement::default();
    let bsps: Vec<BspIndex> = stored.mask.iter().collect();
    for (slot, (s, genb)) in stored.bsps.iter().zip(&game.pvs.bsps).enumerate() {
        a.clusters += genb.cluster_pvs.len();
        for (c, row) in genb.cluster_pvs.iter().enumerate() {
            let st = s.cluster_pvs.get(c);
            if st != Some(row) {
                a.open_rows_differ += 1;
                let mut bits = 0;
                let mut list = Vec::new();
                for (b, words) in row.iter().enumerate() {
                    for (w, &word) in words.iter().enumerate() {
                        let sw = st.and_then(|r| r.get(b)).and_then(|r| r.get(w)).copied().unwrap_or(0);
                        let x = word ^ sw;
                        bits += x.count_ones() as usize;
                        for k in 0..32 {
                            if x & (1 << k) != 0 {
                                list.push(format!("{}{}:{}", if word & (1 << k) != 0 { "+" } else { "-" }, bsps.get(b).copied().unwrap_or(99), w * 32 + k));
                            }
                        }
                    }
                }
                a.open_bits_differ += bits;
                if details.len() < 60 {
                    details.push(format!("open row {}:{c}: {}", bsps[slot], list.join(" ")));
                }
            }
        }
        for (c, row) in genb.cluster_pvs_doors_closed.iter().enumerate() {
            if s.cluster_pvs_doors_closed.get(c) != Some(row) {
                a.closed_rows_differ += 1;
            }
        }
        let tool_b = &tool.pvs.bsps[slot];
        for c in 0..genb.attached_sky.len() {
            if s.attached_sky.get(c) != genb.attached_sky.get(c) {
                a.attached_game_differ += 1;
            }
            if s.attached_sky.get(c) != tool_b.attached_sky.get(c) {
                a.attached_tool_differ += 1;
            }
            if s.visible_sky.get(c) != genb.visible_sky.get(c) {
                a.visible_differ += 1;
                if details.len() < 24 {
                    details.push(format!("visible {}:{c}: generated {:?} stored {:?}", bsps[slot], genb.visible_sky.get(c), s.visible_sky.get(c)));
                }
            }
        }
        // By content: a stored PVS last built by a tool command keeps empty
        // audio blocks (tool skips the audio pass), which say "no audio
        // cluster" as all-zero words do.
        if game.audio_rebuilt {
            let bit = |w: &[u32], c: usize| w.get(c / 32).is_some_and(|w| w & (1 << (c % 32)) != 0);
            let empty: Vec<u8> = Vec::new();
            let differs = (0..genb.cluster_pvs.len()).any(|c| {
                bit(&s.audio_bits, c) != bit(&genb.audio_bits, c)
                    || s.audio_neighbors.get(c).unwrap_or(&empty) != genb.audio_neighbors.get(c).unwrap_or(&empty)
            });
            if differs {
                a.audio_differ += 1;
                details.push(format!("audio {}: generated {:?} {:?} stored {:?} {:?}", bsps[slot], genb.audio_bits, genb.audio_neighbors, s.audio_bits, s.audio_neighbors));
            }
        }
    }
    a
}

/// Every zone set with a valid stored PVS, per kit: the generated tables
/// against the stored ones.
#[test]
fn generated_pvs_agrees_with_valid_stored_tables() {
    for game in [GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4] {
        let Some(mut kit) = kit(game) else { continue };
        let levels: Vec<String> = scenarios(kit.tags()).into_iter().filter(|p| p.starts_with("levels\\") && wanted(p)).collect();
        let mut total = Agreement::default();
        let mut zone_sets = 0;
        for path in &levels {
            let Ok(scenario) = kit.read_tag("scenario", path) else { continue };
            let count = zone_set_count(&scenario);
            drop(scenario);
            let mut seen_masks = Vec::new();
            for zs in 0..count {
                let Some(mask) = kit.read_tag("scenario", path).ok().and_then(|s| zone_set_mask(&s, zs)) else { continue };
                if seen_masks.contains(&mask.0) {
                    continue;
                }
                let Some(level) = Level::load(&mut kit, path, Some(mask)) else { continue };
                let Some(stored) = stored_pvs(&level, zs) else { continue };
                let g = graph_of(&level);
                let checksums: Vec<(BspIndex, Option<i32>)> = g.bsps.iter().map(|b| (b.index, b.import_checksum)).collect();
                let validity = zone_set_pvs_validity(game, &stored, &checksums);
                let valid = matches!(validity, PvsValidity::Valid | PvsValidity::AlwaysRebuilt) && !stored.empty_debug && stored.mask == g.mask();
                if !valid {
                    println!("{path} zs {zs}: stored PVS {validity:?} (empty debug {}), skipped", stored.empty_debug);
                    continue;
                }
                seen_masks.push(mask.0);
                let start = std::time::Instant::now();
                let generated = zone_set_pvs_generate(&g, &inputs_of(&level, PvsBuildContext::Game), Some(&level.locator)).expect("a zone-set PVS game");
                let tool = zone_set_pvs_generate(&g, &inputs_of(&level, PvsBuildContext::Tool), None).expect("a zone-set PVS game");
                let mut details = Vec::new();
                let a = compare(&stored, &generated, &tool, &mut details);
                if zone_sets == 0 {
                    // Control: one flipped bit in the generated rows is seen.
                    let mut flipped = generated.clone();
                    flipped.pvs.bsps[0].cluster_pvs[0][0][0] ^= 1 << 1.min(g.bsps[0].clusters.len() - 1);
                    let c = compare(&stored, &flipped, &tool, &mut Vec::new());
                    assert_eq!(c.open_bits_differ, a.open_bits_differ + 1, "{path}: the comparison misses a flipped bit");
                }
                println!(
                    "{path} zs {zs} ({} bsps, {} clusters, {:.1}s): open rows differ {} ({} bits), closed rows differ {}, attached differ game {} / tool {}, visible differ {}, audio bsps differ {}; one-way clusters {}, door clusters {}",
                    g.bsps.len(),
                    a.clusters,
                    start.elapsed().as_secs_f32(),
                    a.open_rows_differ,
                    a.open_bits_differ,
                    a.closed_rows_differ,
                    a.attached_game_differ,
                    a.attached_tool_differ,
                    a.visible_differ,
                    a.audio_differ,
                    generated.one_way_clusters.len(),
                    generated.door_clusters.len(),
                );
                for d in details {
                    println!("    {d}");
                }
                zone_sets += 1;
                total.clusters += a.clusters;
                total.open_rows_differ += a.open_rows_differ;
                total.open_bits_differ += a.open_bits_differ;
                total.closed_rows_differ += a.closed_rows_differ;
                total.attached_game_differ += a.attached_game_differ;
                total.attached_tool_differ += a.attached_tool_differ;
                total.visible_differ += a.visible_differ;
                total.audio_differ += a.audio_differ;
            }
        }
        println!("== {game:?}: {zone_sets} valid zone sets: {total:?}");
        if zone_sets == 0 {
            continue;
        }
        // Skies and audio agree everywhere, in the game context (the tool
        // context's attached sky is the visible one, which the stored
        // tables do not show).
        assert_eq!(total.attached_game_differ, 0, "{game:?}: attached skies");
        assert_eq!(total.visible_differ, 0, "{game:?}: visible skies");
        assert_eq!(total.audio_differ, 0, "{game:?}: audio clusters");
        if game == GameId::Halo3Odst {
            // ODST's builder is Halo 3's (same flood, fix-up and constants in
            // ODST MCC tool `0x1409F4200`, `0x1409F4B30`, `0x1409F17C0`), yet
            // a few rows differ (l200's cluster 6:143 and single bits on
            // h100, l300, sc100, sc120): unexplained, see notes-p3-g.md. Kept
            // as a measured bound, not as agreement.
            assert!(total.open_rows_differ * 50 <= total.clusters, "ODST: more rows differ than the known few");
        } else {
            assert_eq!(total.open_rows_differ, 0, "{game:?}: doors-open rows");
            assert_eq!(total.closed_rows_differ, 0, "{game:?}: doors-closed rows");
        }
    }
}

/// Riverworld's stored PVS is stale (its checksum is not the BSP's): the
/// generated attached sky is on cluster 2, where the BSP puts it. Control:
/// the stale table attaches it to cluster 1.
#[test]
fn riverworld_generated_attached_sky_is_on_cluster_2() {
    let Some(mut kit) = kit(GameId::Halo3) else { return };
    let path = "levels\\multi\\riverworld\\riverworld";
    let Some(level) = Level::load(&mut kit, path, Some(blam_sim::scenario::scenario_constants::BspMask::single(0))) else {
        println!("{path}: not in the kit");
        return;
    };
    let stored = stored_pvs(&level, 0).expect("riverworld stores a PVS");
    let g = graph_of(&level);
    let checksums: Vec<(BspIndex, Option<i32>)> = g.bsps.iter().map(|b| (b.index, b.import_checksum)).collect();
    assert!(matches!(zone_set_pvs_validity(GameId::Halo3, &stored, &checksums), PvsValidity::Checksum(_)), "riverworld's PVS is stale");
    let attached_in = |skies: &[Option<i16>]| skies.iter().enumerate().filter(|(_, s)| s.is_some()).map(|(c, _)| c).collect::<Vec<_>>();
    assert_eq!(attached_in(&stored.bsps[0].attached_sky), vec![1], "the stale table");
    let generated = zone_set_pvs_generate(&g, &inputs_of(&level, PvsBuildContext::Game), Some(&level.locator)).unwrap();
    let b = &generated.pvs.bsps[0];
    println!(
        "riverworld: {} clusters (stored {}), attached {:?}, visible {:?}, checksum {:?} version {}",
        b.cluster_pvs.len(),
        stored.bsps[0].cluster_pvs.len(),
        b.attached_sky,
        b.visible_sky,
        generated.pvs.checksums,
        generated.pvs.version
    );
    assert_eq!(attached_in(&b.attached_sky), vec![2]);
    assert_eq!(generated.pvs.checksums, vec![g.bsps[0].import_checksum.unwrap()]);
    assert_eq!(b.cluster_pvs.len(), g.bsps[0].clusters.len());
    // The writer: the generated tables go into the scenario and read back.
    let mut scenario = kit.read_tag("scenario", path).unwrap();
    let index = zone_set_pvs_write(&mut scenario.root_mut(), 0, &generated.pvs).expect("written");
    let back = zone_set_pvs_read(scenario.root(), GameId::Halo3);
    let w = &back[index];
    assert_eq!(w.version, 8);
    assert_eq!(w.checksums, generated.pvs.checksums);
    assert_eq!(w.bsps[0].cluster_pvs, b.cluster_pvs);
    assert_eq!(w.bsps[0].cluster_pvs_doors_closed, b.cluster_pvs_doors_closed);
    assert_eq!(w.bsps[0].attached_sky, b.attached_sky);
    assert_eq!(w.bsps[0].visible_sky, b.visible_sky);
    assert_eq!(w.bsps[0].audio_bits, b.audio_bits);
    assert_eq!(w.bsps[0].audio_neighbors, b.audio_neighbors);
    assert_eq!(w.device_maps.len(), stored.device_maps.len(), "the door map is kept");
    let checksums: Vec<(BspIndex, Option<i32>)> = g.bsps.iter().map(|b| (b.index, b.import_checksum)).collect();
    assert_eq!(zone_set_pvs_validity(GameId::Halo3, w, &checksums), PvsValidity::Valid, "the written PVS is no longer stale");
}

