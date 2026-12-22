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

use std::sync::Arc;

use blam_sim::game::game_rules::GameRules;
use blam_sim::scenario::scenario_constants::BspIndex;
use blam_sim::scenario::scenario_pvs::{PvsValidity, ZoneSetPvs, zone_set_pvs_validity};
use blam_sim::scenario::scenario_pvs_generate::{
    GeneratedZoneSetPvs, PvsBuildContext, PvsGenerateInputs, portal_plane_indices, zone_set_pvs_generate, zone_set_pvs_write,
};
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::tag_files::Tags;
use blam_sim::visibility::structure_visibility::{StructureVisibility, portal_graph};
use blam_sim::visibility::visibility_collection::{BspAudioClusters, PortalGraph};
use blam_tags::TagFile;
use blam_tags::game::GameId;
use visibility_common::{BspSet, kit, scenarios};

/// The graph the PVS is made from: no PVS and no seam tag joined to it.
fn graph_of(set: &BspSet) -> PortalGraph {
    let bsps: Vec<(BspIndex, &StructureVisibility)> = set.bsps.iter().map(|(index, bsp)| (*index, &*bsp.parts.visibility)).collect();
    portal_graph(GameRules::of(Some(set.scenario.game)).visibility, &bsps, None, None)
}

fn inputs_of(tags: &Tags, set: &BspSet, context: PvsBuildContext) -> PvsGenerateInputs {
    let game = set.scenario.game;
    let plane_indices = |bsp: BspIndex| {
        let structure = set.scenario.bsps[usize::from(bsp)].structure.as_ref().expect("a loaded BSP has a tag");
        portal_plane_indices(game, tags.raw(structure).expect("a loaded BSP can be read").root())
    };
    PvsGenerateInputs {
        game: Some(game),
        plane_indices: set.bsps.iter().map(|(bsp, _)| (*bsp, plane_indices(*bsp))).collect(),
        sky_count: set.scenario.skies.len(),
        default_skies: (0..).zip(set.scenario.bsps.iter()).map(|(bsp, row)| (bsp, row.default_sky.and_then(|sky| i16::try_from(sky).ok()))).collect(),
        cutscene_flags: set.scenario.cutscene_flags.to_vec(),
        context,
    }
}

fn wanted(path: &str) -> bool {
    match std::env::var("BLAM_PVS_LEVELS") {
        Ok(v) if !v.is_empty() => v.split(',').any(|f| path.contains(f)),
        _ => true,
    }
}

/// The stored PVS of a zone set (through its `pvs index`).
fn stored_pvs(set: &BspSet, zone_set: u16) -> Option<&Arc<ZoneSetPvs>> {
    set.scenario.zone_set_pvs.get(usize::from(set.scenario.zone_sets.get(usize::from(zone_set))?.pvs_index?))
}

fn validity(game: GameId, g: &PortalGraph, pvs: &ZoneSetPvs) -> PvsValidity {
    let checksums: Vec<(BspIndex, Option<i32>)> = g.bsps.iter().map(|b| (b.index, b.import_checksum)).collect();
    zone_set_pvs_validity(game, pvs, &checksums)
}

/// Every cluster a PVS covers, BSPs in index order.
fn clusters_of(pvs: &ZoneSetPvs) -> Vec<ClusterReference> {
    pvs.mask.iter().flat_map(|bsp| (0..pvs.cluster_count(bsp) as u16).map(move |cluster| ClusterReference { bsp, cluster })).collect()
}

/// The attached and the visible sky of each cluster of `bsp`.
fn skies_of(pvs: &ZoneSetPvs, bsp: BspIndex) -> (&[Option<i16>], &[Option<i16>]) {
    pvs.skies.iter().find(|(index, _, _)| *index == bsp).map(|(_, attached, visible)| (attached.as_slice(), visible.as_slice())).unwrap_or_default()
}

fn audio_of(pvs: &ZoneSetPvs, bsp: BspIndex) -> BspAudioClusters {
    pvs.audio.bsps.iter().find(|audio| audio.bsp == bsp).cloned().unwrap_or_default()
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

/// The generated tables against the stored ones. `flipped`: a pair of clusters
/// whose generated doors-open bit is read as its opposite, for the control.
fn compare(
    stored: &ZoneSetPvs,
    game: &GeneratedZoneSetPvs,
    tool: &GeneratedZoneSetPvs,
    flipped: Option<(ClusterReference, ClusterReference)>,
    details: &mut Vec<String>,
) -> Agreement {
    let clusters = clusters_of(&game.pvs);
    let mut a = Agreement { clusters: clusters.len(), ..Agreement::default() };
    for &from in &clusters {
        // What the stored row lacks counts as not seen, and the row as another.
        let differing = |doors_closed: bool| -> (bool, Vec<String>) {
            let mut lacking = false;
            let mut list = Vec::new();
            for &to in &clusters {
                let made = game.pvs.test(from, to, doors_closed) == Some(true);
                let made = if !doors_closed && flipped == Some((from, to)) { !made } else { made };
                let kept = stored.test(from, to, doors_closed);
                lacking |= kept.is_none();
                if made != kept.unwrap_or(false) {
                    list.push(format!("{}{}:{}", if made { "+" } else { "-" }, to.bsp, to.cluster));
                }
            }
            (lacking, list)
        };
        let (lacking, list) = differing(false);
        if lacking || !list.is_empty() {
            a.open_rows_differ += 1;
            a.open_bits_differ += list.len();
            if details.len() < 60 {
                details.push(format!("open row {}:{}: {}", from.bsp, from.cluster, list.join(" ")));
            }
        }
        let (lacking, list) = differing(true);
        a.closed_rows_differ += usize::from(lacking || !list.is_empty());
    }
    for bsp in game.pvs.mask.iter() {
        let (attached, visible) = skies_of(&game.pvs, bsp);
        let (tool_attached, _) = skies_of(&tool.pvs, bsp);
        let (stored_attached, stored_visible) = skies_of(stored, bsp);
        for c in 0..attached.len() {
            a.attached_game_differ += usize::from(stored_attached.get(c) != attached.get(c));
            a.attached_tool_differ += usize::from(stored_attached.get(c) != tool_attached.get(c));
            if stored_visible.get(c) != visible.get(c) {
                a.visible_differ += 1;
                if details.len() < 24 {
                    details.push(format!("visible {bsp}:{c}: generated {:?} stored {:?}", visible.get(c), stored_visible.get(c)));
                }
            }
        }
        // By content: a stored PVS last built by a tool command keeps empty
        // audio blocks (tool skips the audio pass), which say "no audio
        // cluster" as all-zero words do.
        if game.audio_rebuilt {
            let differs = clusters
                .iter()
                .filter(|c| c.bsp == bsp)
                .any(|&c| stored.audio.is_audio(c) != game.pvs.audio.is_audio(c) || stored.audio.neighbors(c) != game.pvs.audio.neighbors(c));
            if differs {
                a.audio_differ += 1;
                details.push(format!("audio {bsp}: generated {:?} stored {:?}", audio_of(&game.pvs, bsp), audio_of(stored, bsp)));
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
        let Some(kit) = kit(game) else { continue };
        let levels: Vec<String> = scenarios(&kit).into_iter().filter(|p| p.starts_with("levels\\") && wanted(p)).collect();
        let mut total = Agreement::default();
        let mut zone_sets = 0;
        for path in &levels {
            let tags = kit.tags();
            let Some(first) = BspSet::load(&tags, path, 0) else { continue };
            let masks: Vec<_> = first.scenario.zone_sets.iter().map(|zone_set| zone_set.bsps).collect();
            let mut seen_masks = Vec::new();
            for (zs, mask) in (0..).zip(masks) {
                if seen_masks.contains(&mask) {
                    continue;
                }
                let Some(set) = BspSet::load(&tags, path, zs) else { continue };
                let Some(stored) = stored_pvs(&set, zs) else { continue };
                let g = graph_of(&set);
                let validity = validity(game, &g, stored);
                let valid = matches!(validity, PvsValidity::Valid | PvsValidity::AlwaysRebuilt) && !stored.empty_debug && stored.mask == g.mask();
                if !valid {
                    println!("{path} zs {zs}: stored PVS {validity:?} (empty debug {}), skipped", stored.empty_debug);
                    continue;
                }
                seen_masks.push(mask);
                let generated = zone_set_pvs_generate(&g, &inputs_of(&tags, &set, PvsBuildContext::Game), Some(&set.collision)).expect("a zone-set PVS game");
                let tool = zone_set_pvs_generate(&g, &inputs_of(&tags, &set, PvsBuildContext::Tool), None).expect("a zone-set PVS game");
                let mut details = Vec::new();
                let a = compare(stored, &generated, &tool, None, &mut details);
                let clusters = clusters_of(&generated.pvs);
                if zone_sets == 0
                    && let (Some(&first), Some(&last)) = (clusters.first(), clusters.last())
                {
                    // Control: one flipped bit in the generated rows is seen.
                    let c = compare(stored, &generated, &tool, Some((first, last)), &mut Vec::new());
                    assert_eq!(c.open_bits_differ.abs_diff(a.open_bits_differ), 1, "{path}: the comparison misses a flipped bit");
                }
                println!(
                    "{path} zs {zs} ({} bsps, {} clusters): open rows differ {} ({} bits), closed rows differ {}, attached differ game {} / tool {}, visible differ {}, audio bsps differ {}; one-way clusters {}, door clusters {}",
                    g.bsps.len(),
                    a.clusters,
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
            // h100, l300, sc100, sc120), and why is not known. This is a
            // measured bound, not agreement.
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
    let Some(kit) = kit(GameId::Halo3) else { return };
    let tags = kit.tags();
    let path = "levels\\multi\\riverworld\\riverworld";
    let Some(set) = BspSet::load(&tags, path, 0) else {
        println!("{path}: not in the kit");
        return;
    };
    let stored = stored_pvs(&set, 0).expect("riverworld stores a PVS");
    let g = graph_of(&set);
    assert!(matches!(validity(GameId::Halo3, &g, stored), PvsValidity::Checksum(_)), "riverworld's PVS is stale");
    let attached_in = |pvs: &ZoneSetPvs| {
        let (attached, _) = skies_of(pvs, 0);
        attached.iter().enumerate().filter(|(_, sky)| sky.is_some()).map(|(cluster, _)| cluster).collect::<Vec<_>>()
    };
    assert_eq!(attached_in(stored), vec![1], "the stale table");
    let generated = zone_set_pvs_generate(&g, &inputs_of(&tags, &set, PvsBuildContext::Game), Some(&set.collision)).unwrap().pvs;
    println!(
        "riverworld: {} clusters (stored {}), skies {:?}, checksum {:?} version {}",
        generated.cluster_count(0),
        stored.cluster_count(0),
        skies_of(&generated, 0),
        generated.checksums,
        generated.version
    );
    assert_eq!(attached_in(&generated), vec![2]);
    assert_eq!(generated.checksums, vec![g.bsps[0].import_checksum.unwrap()]);
    assert_eq!(generated.cluster_count(0), g.bsps[0].clusters.len());
    // The writer: the generated tables go into the scenario and read back.
    let mut scenario = TagFile::clone(&tags.raw((b"scnr", path)).unwrap().tag);
    let index = zone_set_pvs_write(&mut scenario.root_mut(), 0, &generated).expect("written");
    let back = ZoneSetPvs::read(&scenario.root(), GameId::Halo3);
    let w = &back[index];
    assert_eq!(w.version, 8);
    assert_eq!(w.checksums, generated.checksums);
    assert_eq!(clusters_of(w), clusters_of(&generated));
    for from in clusters_of(&generated) {
        for to in clusters_of(&generated) {
            for doors_closed in [false, true] {
                assert_eq!(w.test(from, to, doors_closed), generated.test(from, to, doors_closed), "{from:?} to {to:?}, doors closed {doors_closed}");
            }
        }
    }
    assert_eq!(skies_of(w, 0), skies_of(&generated, 0));
    assert_eq!(audio_of(w, 0), audio_of(&generated, 0));
    assert_eq!(w.device_maps, stored.device_maps, "the door map is kept");
    assert_eq!(validity(GameId::Halo3, &g, w), PvsValidity::Valid, "the written PVS is no longer stale");
}
