//! The scenario model against the seven kits: placement counts per type after
//! the resource and child merges, printed beside a census of the kits (the
//! elements in the tags' own blocks), the indices every merge remaps landing
//! in range, and the copies that must disagree when the merge is wrong.
//!
//! Kits from `BLAM_TEST_HCEEK`, `BLAM_TEST_H2EK`, `BLAM_TEST_H3EK`,
//! `BLAM_TEST_ODSTEK`, `BLAM_TEST_HREK`, `BLAM_TEST_H4EK`, `BLAM_TEST_H2AEK`
//! (kit roots); a kit that is not set is passed over.

mod visibility_common;

use std::collections::{BTreeMap, BTreeSet};

use blam_sim::objects::object_placement::ObjectType;
use blam_sim::scenario::scenario::{ObjectIdSource, Placement, PlacementSource, ScenarioModel};
use blam_sim::scenario::scenario_layers::LayerKind;
use blam_sim::tag_files::TagKit;
use blam_tags::game::{GameFamily, GameId};
use visibility_common::{KITS, kit, scenarios};

/// Whether the load copied a placement from a BSP's own tag (Halo 2's
/// environment objects, Halo 4's `structure_meta`): it is numbered past every
/// block, and the kit census does not count it.
fn is_copied(p: &Placement) -> bool {
    p.block_index >= 1 << 16
}

/// The tags laid over the scenario.
fn merged_layers(m: &ScenarioModel) -> usize {
    m.layers.iter().filter(|layer| layer.kind != LayerKind::Scenario).count()
}

/// Placement counts per type as the resource or child merge leaves them
/// without the copied placements ([`is_copied`]), light volumes under
/// their own key.
fn counts(m: &ScenarioModel) -> BTreeMap<String, usize> {
    let mut out = BTreeMap::new();
    for (_, p) in m.placements.living().filter(|(_, p)| !is_copied(p)) {
        *out.entry(type_key(p.kind).to_owned()).or_default() += 1;
    }
    if !m.light_volumes.is_empty() {
        out.insert("light volumes".to_owned(), m.light_volumes.len());
    }
    out
}

fn type_key(k: ObjectType) -> &'static str {
    match k {
        ObjectType::Biped => "bipeds",
        ObjectType::Vehicle => "vehicles",
        ObjectType::Weapon => "weapons",
        ObjectType::Equipment => "equipment",
        ObjectType::Scenery => "scenery",
        ObjectType::Machine => "machines",
        ObjectType::Control => "controls",
        ObjectType::Terminal => "terminals",
        ObjectType::SoundScenery => "sound scenery",
        ObjectType::Crate => "crates",
        ObjectType::Creature => "creatures",
        ObjectType::Giant => "giants",
        ObjectType::EffectScenery => "effect scenery",
        ObjectType::LightFixture => "light fixtures",
        ObjectType::ArgDevice => "arg devices",
        ObjectType::Dispenser => "dispensers",
        ObjectType::Spawner => "spawners",
        ObjectType::Garbage => "garbage",
        ObjectType::Projectile => "projectiles",
        ObjectType::Placeholder => "placeholders",
    }
}

/// Every index the merges remap is in range of the merged blocks.
fn assert_indices_in_range(m: &ScenarioModel) {
    let bsps = m.bsps.len();
    let valid = if bsps >= 32 { u32::MAX } else { (1u32 << bsps) - 1 };
    for (slot, p) in m.placements.living() {
        let at = || format!("{} placement {} ({:?} #{})", m.path, slot.0, p.kind, p.block_index);
        if let Some(n) = p.name {
            assert!((n as usize) < m.object_names.len(), "{}: name {n} of {}", at(), m.object_names.len());
        }
        if let Some(f) = p.editor_folder {
            assert!((f as usize) < m.editor_folders.len(), "{}: folder {f} of {}", at(), m.editor_folders.len());
        }
        // A child scenario read on its own has no BSPs: its BSP indices are
        // in its root's space.
        if let Some(b) = p.origin_bsp.filter(|_| bsps > 0) {
            assert!((b as usize) < bsps, "{}: origin bsp {b} of {bsps}", at());
        }
        if bsps == 0 {
            continue;
        }
        assert_eq!(p.manual_bsps.0 & !valid, 0, "{}: manual bsps {:#x}", at(), p.manual_bsps.0);
        assert_eq!(p.stored_can_attach.0 & !valid, 0, "{}: can attach {:#x}", at(), p.stored_can_attach.0);
        if let Some(d) = &p.device {
            for g in [d.power_group, d.position_group].into_iter().flatten() {
                assert!((g as usize) < m.device_groups.len(), "{}: device group {g} of {}", at(), m.device_groups.len());
            }
        }
        if let Some(r) = &p.parent {
            assert!((r.name as usize) < m.object_names.len(), "{}: parent {}", at(), r.name);
        }
    }
    // Halo 2's clusters name an atmospheric fog.
    let palettes = &m.cluster_palettes;
    let atmospheres = if m.family == GameFamily::Halo2 { palettes.fog.len() } else { palettes.atmosphere.len() };
    for c in m.cluster_data.iter() {
        assert!(c.atmosphere.iter().flatten().all(|&i| (i as usize) < atmospheres), "{}: atmosphere index", m.path);
        assert!(c.camera_fx.iter().flatten().all(|&i| (i as usize) < palettes.camera_fx.len()), "{}: camera fx index", m.path);
        assert!(c.weather.iter().flatten().all(|&i| (i as usize) < palettes.weather.len()), "{}: weather index", m.path);
    }
    for s in m.skies.iter() {
        if let Some(n) = s.name {
            assert!((n as usize) < m.object_names.len(), "{}: sky name {n}", m.path);
        }
    }
    for f in m.editor_folders.iter() {
        if let Some(p) = f.parent {
            assert!((p as usize) < m.editor_folders.len(), "{}: folder parent {p}", m.path);
        }
    }
    for (i, n) in m.object_names.iter().enumerate() {
        if let Some(p) = n.placement {
            assert_eq!(m.placements[p as usize].name, Some(i as u16), "{}: name {i}'s placement", m.path);
        }
    }
}

/// Load `path`, print its counts beside the census, and return the model.
fn check_level(kit: &TagKit, path: &str, census: &[(&str, usize)]) -> ScenarioModel {
    let tags = kit.tags();
    let m = ScenarioModel::load(&tags, path).unwrap_or_else(|e| panic!("{path}: {e:?}"));
    let notes = tags.report().notes();
    let got = counts(&m);
    let mut want: BTreeMap<String, usize> = census.iter().map(|(k, v)| ((*k).to_owned(), *v)).collect();
    want.retain(|_, v| *v > 0);
    eprintln!(
        "{path}: {} placements (+{} light volumes), {} names, {} folders, {} device groups, {} bsps, {} zone sets, {} merged tags, {} notes",
        m.placements.living_count(),
        m.light_volumes.len(),
        m.object_names.len(),
        m.editor_folders.len(),
        m.device_groups.len(),
        m.bsps.len(),
        m.zone_sets.len(),
        merged_layers(&m),
        notes.len(),
    );
    for key in got.keys().chain(want.keys()).collect::<BTreeSet<_>>() {
        let (g, w) = (got.get(key).copied().unwrap_or(0), want.get(key).copied().unwrap_or(0));
        eprintln!("    {key:<16} {g:>6}  census {w:>6}{}", if g == w { "" } else { "  <- differs" });
    }
    for note in &notes {
        eprintln!("    {note}");
    }
    assert_indices_in_range(&m);
    m
}

fn assert_counts(m: &ScenarioModel, census: &[(&str, usize)]) {
    let got = counts(m);
    let want: BTreeMap<String, usize> = census.iter().filter(|(_, v)| *v > 0).map(|(k, v)| ((*k).to_owned(), *v)).collect();
    assert_eq!(got, want, "{}", m.path);
}

/// Halo CE levels load as Sapien opens them: the scenario's own blocks, its
/// child scenarios not merged (Sapien's scenario postprocess `0x53F2B0` has
/// no merge; the counts are each tag's own blocks).
#[test]
fn halo1_levels_load_their_own_placements() {
    let Some(kit) = kit(GameId::HaloCe) else { return };
    let beavercreek = [("scenery", 30), ("sound scenery", 8)];
    let m = check_level(&kit, "levels\\test\\beavercreek\\beavercreek", &beavercreek);
    assert_counts(&m, &beavercreek);

    // The disagreeing case: with its four children merged (the tag build's
    // level) a10 has 788 placements; Sapien shows its own 602.
    let a10 = [("scenery", 224), ("bipeds", 42), ("vehicles", 12), ("equipment", 32), ("weapons", 29), ("machines", 224), ("sound scenery", 39)];
    let m = check_level(&kit, "levels\\a10\\a10", &a10);
    assert_counts(&m, &a10);
    assert!(m.placements.living().all(|(_, p)| p.source == PlacementSource::Scenario));
    assert_eq!(merged_layers(&m), 0);

    let c10 = [
        ("scenery", 1501),
        ("bipeds", 70),
        ("vehicles", 6),
        ("equipment", 47),
        ("weapons", 41),
        ("machines", 138),
        ("controls", 13),
        ("light fixtures", 165),
        ("sound scenery", 51),
    ];
    let m = check_level(&kit, "levels\\c10\\c10", &c10);
    assert_counts(&m, &c10);
}

#[test]
fn halo2_resources_merge_to_the_census_counts() {
    let Some(kit) = kit(GameId::Halo2) else { return };
    let lockout = [("scenery", 5), ("sound scenery", 4), ("light volumes", 1), ("crates", 15)];
    let m = check_level(&kit, "scenarios\\multi\\lockout\\lockout", &lockout);
    assert_counts(&m, &lockout);

    let h07a = [
        ("scenery", 537),
        ("bipeds", 40),
        ("vehicles", 7),
        ("equipment", 99),
        ("weapons", 15),
        ("machines", 206),
        ("controls", 1),
        ("sound scenery", 43),
        ("light volumes", 8),
        ("crates", 240),
    ];
    let m = check_level(&kit, "scenarios\\solo\\07a_highcharity\\07a_highcharity", &h07a);
    assert_counts(&m, &h07a);
    // Every placement block came from a resource: the scenario's inline
    // copies are discarded.
    let inline = m.placements.living().filter(|(_, p)| p.source == PlacementSource::Scenario && !is_copied(p)).count();
    eprintln!("07a: {inline} inline placements, {} resources", merged_layers(&m));
    assert_eq!(inline, 0);

    let coagulation = [("scenery", 11), ("sound scenery", 22), ("light volumes", 21), ("crates", 2)];
    let m = check_level(&kit, "scenarios\\multi\\halo\\coagulation\\coagulation", &coagulation);
    assert_counts(&m, &coagulation);
}

#[test]
fn halo3_resources_merge_to_the_census_counts() {
    let Some(kit) = kit(GameId::Halo3) else { return };
    let guardian = [("scenery", 76), ("equipment", 12), ("weapons", 20), ("effect scenery", 3), ("crates", 83)];
    let m = check_level(&kit, "levels\\multi\\guardian\\guardian", &guardian);
    assert_counts(&m, &guardian);
    // The disagreeing case: guardian's cluster data differs between its two
    // copies. The resource's is current (26 clusters, the sbsp's checksum
    // 302781714); the inline copy has 25 and 269486594.
    let c = &m.cluster_data[0];
    eprintln!("guardian cluster data: {} centroids, checksum {}", c.centroids.len(), c.bsp_checksum);
    assert_eq!((c.centroids.len(), c.bsp_checksum), (26, 302781714));

    let voi = [
        ("scenery", 203),
        ("bipeds", 63),
        ("vehicles", 8),
        ("equipment", 70),
        ("weapons", 38),
        ("machines", 70),
        ("controls", 18),
        ("sound scenery", 177),
        ("giants", 1),
        ("effect scenery", 38),
        ("light volumes", 4),
        ("crates", 1029),
    ];
    let m = check_level(&kit, "levels\\solo\\040_voi\\040_voi", &voi);
    assert_counts(&m, &voi);

    // The census counted riverworld's inline copy (scenery 143, crates 82);
    // the scenery resource holds 142 and 102, and the resource wins. The
    // census numbers are the disagreeing case.
    let census = [("scenery", 143), ("vehicles", 12), ("equipment", 32), ("weapons", 42), ("sound scenery", 77), ("crates", 82)];
    let riverworld = [("scenery", 142), ("vehicles", 12), ("equipment", 32), ("weapons", 42), ("sound scenery", 77), ("crates", 102)];
    let m = check_level(&kit, "levels\\multi\\riverworld\\riverworld", &census);
    assert_counts(&m, &riverworld);
}

#[test]
fn odst_resources_merge_to_the_census_counts() {
    let Some(kit) = kit(GameId::Halo3Odst) else { return };
    let h100 = [
        ("scenery", 1618),
        ("bipeds", 76),
        ("vehicles", 39),
        ("equipment", 111),
        ("weapons", 52),
        ("machines", 594),
        ("terminals", 6),
        ("arg devices", 31),
        ("controls", 30),
        ("sound scenery", 13),
        ("effect scenery", 161),
        ("crates", 1203),
    ];
    let m = check_level(&kit, "levels\\atlas\\h100\\h100", &h100);
    assert_counts(&m, &h100);
    // 266 of 3,934 are automatic; 7 of 1,618 scenery.
    let automatic = m.placements.living().filter(|(_, p)| !p.flags.not_automatically).count();
    let scenery = m.placements.living().filter(|(_, p)| p.kind == ObjectType::Scenery && !p.flags.not_automatically).count();
    eprintln!("h100: {automatic} of {} automatic, {scenery} scenery", m.placements.living_count());
    assert_eq!((automatic, scenery), (266, 7));
    // The per-BSP decorator layers append to set 0: 95,819 placements.
    eprintln!("h100 decorator sets: {:?}", m.decorators.iter().map(|d| d.count).collect::<Vec<_>>());
    assert_eq!(m.decorators.first().map(|d| d.count), Some(95_819));

    let guardian = [("scenery", 76), ("equipment", 12), ("weapons", 20), ("effect scenery", 3), ("crates", 83)];
    let m = check_level(&kit, "levels\\multi\\guardian\\guardian", &guardian);
    assert_counts(&m, &guardian);

    let l200 = [
        ("scenery", 153),
        ("bipeds", 49),
        ("vehicles", 4),
        ("equipment", 9),
        ("weapons", 18),
        ("machines", 359),
        ("arg devices", 1),
        ("controls", 34),
        ("sound scenery", 379),
        ("effect scenery", 39),
        ("light volumes", 20),
        ("crates", 570),
    ];
    let m = check_level(&kit, "levels\\atlas\\l200\\l200", &l200);
    assert_counts(&m, &l200);
}

#[test]
fn reach_resources_merge_to_the_census_counts() {
    let Some(kit) = kit(GameId::HaloReach) else { return };
    let ivory = [("scenery", 258), ("equipment", 10), ("weapons", 17), ("machines", 1), ("controls", 3), ("sound scenery", 122), ("effect scenery", 3), ("crates", 98)];
    let m = check_level(&kit, "levels\\multi\\52_ivory_tower\\52_ivory_tower", &ivory);
    assert_counts(&m, &ivory);

    let m50 = [
        ("scenery", 407),
        ("bipeds", 24),
        ("vehicles", 5),
        ("equipment", 45),
        ("weapons", 43),
        ("machines", 87),
        ("terminals", 2),
        ("controls", 37),
        ("sound scenery", 166),
        ("effect scenery", 94),
        ("crates", 196),
    ];
    let m = check_level(&kit, "levels\\solo\\m50\\m50", &m50);
    assert_counts(&m, &m50);

    let forge = [("scenery", 19), ("sound scenery", 19), ("effect scenery", 30)];
    let m = check_level(&kit, "levels\\multi\\forge_halo\\forge_halo", &forge);
    assert_counts(&m, &forge);

    // 20_sword_slayer: 159 of the 389 placements with multiplayer data are
    // mode props (`hide unless megalo required`: scenery 91, crates 68).
    let m = ScenarioModel::load(&kit.tags(), "levels\\multi\\20_sword_slayer\\20_sword_slayer").unwrap();
    let with_mp: Vec<_> = m.placements.living().map(|(_, p)| p).filter(|p| p.multiplayer.is_some()).collect();
    let hidden = with_mp.iter().filter(|p| p.multiplayer.as_ref().unwrap().hide_unless_megalo_required).count();
    let hidden_scenery = with_mp.iter().filter(|p| p.kind == ObjectType::Scenery && p.multiplayer.as_ref().unwrap().hide_unless_megalo_required).count();
    eprintln!("20_sword_slayer: {hidden} of {} with multiplayer data hidden ({hidden_scenery} scenery)", with_mp.len());
    assert_eq!(hidden, 159);
    assert_eq!(hidden_scenery, 91);
}

#[test]
fn halo4_children_merge_to_the_census_counts() {
    let Some(kit) = kit(GameId::Halo4) else { return };
    let wraparound = [("scenery", 230), ("machines", 25), ("sound scenery", 28), ("crates", 29)];
    let m = check_level(&kit, "levels\\multi\\wraparound\\wraparound", &wraparound);
    assert_counts(&m, &wraparound);
    // The disagreeing case: the root's own tag holds 1 of 230 scenery and 2 of
    // 29 crates; the children hold the rest.
    let root_scenery = m.placements.living().filter(|(_, p)| p.kind == ObjectType::Scenery && p.source == PlacementSource::Scenario && !is_copied(p)).count();
    assert_eq!(root_scenery, 1);

    let m60 = [
        ("scenery", 52),
        ("bipeds", 26),
        ("vehicles", 29),
        ("equipment", 38),
        ("weapons", 47),
        ("machines", 5),
        ("terminals", 2),
        ("controls", 22),
        ("sound scenery", 512),
        ("crates", 289),
        ("spawners", 9),
    ];
    let m = check_level(&kit, "environments\\solo\\m60_rescue\\m60_rescue", &m60);
    assert_counts(&m, &m60);
    // Children's palettes are child-local: the root's atmosphere palette is
    // empty and `m60_art` holds 32 entries.
    let children = m.layers.iter().filter(|layer| layer.kind == LayerKind::Child).count();
    eprintln!("m60: atmosphere palette {}, {children} children merged", m.cluster_palettes.atmosphere.len());
    assert_eq!(m.cluster_palettes.atmosphere.len(), 32);
    assert_eq!(children, 11);

    // Then the `structure_meta` merge: m60's smet tags hold 9
    // machines (doors, the elevator, the rock fall, the tank lift) and 4
    // effect scenery (dust), read from the tags.
    let mut added: BTreeMap<String, usize> = BTreeMap::new();
    for (_, p) in m.placements.living().filter(|(_, p)| is_copied(p)) {
        *added.entry(type_key(p.kind).to_owned()).or_default() += 1;
        assert_eq!(p.id_source, Some(ObjectIdSource::Structure));
    }
    let want: BTreeMap<String, usize> = [("machines", 9), ("effect scenery", 4)].iter().map(|(k, v)| ((*k).to_owned(), *v)).collect();
    eprintln!("m60 structure_meta placements: {added:?}");
    assert_eq!(added, want);
    assert_eq!(m.structure_meta.as_ref().map(|s| s.placements_added), Some(13));
    // The disagreeing case: counting every placement, structure ones
    // included, no longer gives the census (machines 14, effect scenery 4).
    let all = m.placements.living().filter(|(_, p)| p.kind == ObjectType::Machine).count();
    assert_eq!(all, 5 + 9);

    let ff84 = [
        ("scenery", 240),
        ("vehicles", 20),
        ("equipment", 25),
        ("weapons", 7),
        ("machines", 65),
        ("controls", 14),
        ("sound scenery", 114),
        ("crates", 258),
        ("spawners", 1),
    ];
    let m = check_level(&kit, "levels\\firefight\\ff84_temple\\ff84_temple", &ff84);
    assert_counts(&m, &ff84);
}

/// Every scenario of every kit loads, and its remapped indices are in range.
#[test]
fn every_kit_scenario_loads_with_indices_in_range() {
    for game in KITS.into_iter().chain([GameId::Halo2Amp]) {
        let Some(kit) = kit(game) else { continue };
        let paths = scenarios(&kit);
        let (mut loaded, mut placements, mut notes) = (0, 0, 0);
        let mut failed = Vec::new();
        for path in &paths {
            let tags = kit.tags();
            match ScenarioModel::load(&tags, path) {
                Ok(m) => {
                    assert_indices_in_range(&m);
                    loaded += 1;
                    placements += m.placements.living_count();
                    notes += tags.report().notes().len();
                }
                Err(e) => failed.push(format!("{path}: {e:?}")),
            }
        }
        eprintln!("{game:?}: {loaded} of {} scenarios, {placements} placements, {notes} notes", paths.len());
        for f in &failed {
            eprintln!("    failed {f}");
        }
        assert!(loaded > 0, "{game:?}: no scenario read");
        assert!(failed.is_empty(), "{game:?}: {} failed", failed.len());
    }
}
