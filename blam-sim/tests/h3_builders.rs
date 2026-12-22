//! Tool's Halo 3 and ODST builders on the kits.
//!
//! Each test checks a builder against what tool's rule must give on the kit's
//! tags (`040_voi`, `guardian`, whose own cluster data is stale beside its
//! resource's) and carries a case that must disagree. Counts are printed so a
//! run that read nothing shows it.
//!
//! Kits from `BLAM_TEST_H3EK` and `BLAM_TEST_ODSTEK` (roots).

mod visibility_common;

use blam_sim::cubemaps::cubemap::{ClusterCubemaps, CubemapSources, ImageRule};
use blam_sim::render::camera_fx_settings::{CameraFxSettings, camera_fx_settings_postprocess, camera_fx_settings_postprocess_with, parameter_flag};
use blam_sim::scenario::scenario_constants::BspIndex;
use blam_sim::scenario::scenario_object_names::scenario_object_names_fill;
use blam_sim::sky_atm::atmosphere::{SkyAtmParameters, scattering_curves, sky_atm_parameters_postprocess, sky_atm_parameters_postprocess_with};
use blam_sim::structures::structure_cluster_palettes::{ClusterPalettes, cluster_data_source, cluster_palettes};
use blam_tags::game::GameId;
use blam_tags_definitions::runtime::TagStructDecode;
use blam_tags_definitions::scenario::scenario_definitions::Scenario;
use std::sync::Arc;
use visibility_common::{BspSet, kit, tags_of};

const GAMES: [GameId; 2] = [GameId::Halo3, GameId::Halo3Odst];

// ---------------------------------------------------------------- cfxs

fn brightness(c: &CameraFxSettings) -> f32 {
    c.exposure.auto_exposure_screen_brightness
}

#[test]
fn camera_fx_settings_postprocess_follows_tool() {
    let mut read_any = false;
    for game in GAMES {
        let Some(kit) = kit(game) else { continue };
        read_any = true;
        let tags = kit.tags();
        let paths = tags_of(&kit, "camera_fx_settings");
        let load = |path: &str| CameraFxSettings::decode_root(tags.raw(("camera_fx_settings", path)).unwrap().root(), game).0;
        let mut fills: std::collections::BTreeMap<&str, usize> = Default::default();
        for p in &paths {
            let mut c = load(p);
            let done = camera_fx_settings_postprocess(&mut c);
            for f in done.filled {
                *fills.entry(f).or_default() += 1;
            }
            assert!(brightness(&c).is_finite(), "{p}");
            assert!(c.exposure.auto_exposure_delay >= 1.0 / 60.0, "{p}");
            if game == GameId::Halo3Odst {
                assert!(c.ssao.is_none() && c.lightshafts.is_none() && c.color_grading.is_none(), "{p}: ODST has no SSAO");
            }
        }
        println!("{game:?}: {} cfxs tags; filled per struct: {fills:?}", paths.len());
        assert!(!paths.is_empty());
        if game != GameId::Halo3 {
            continue;
        }
        // globals\default carries no brightness (`fixed!` clear): 0.035 →
        // log2 = −4.8365, the value the March 2007 cache holds.
        let mut d = load("globals\\default");
        let raw = brightness(&d);
        camera_fx_settings_postprocess(&mut d);
        assert!((brightness(&d) - 0.035f32.log2()).abs() < 1e-5, "{}", brightness(&d));
        assert!((brightness(&d) + 4.8365).abs() < 1e-3);
        // Control: without the fill the loose value (0, raised to 1e-5) gives
        // another number.
        assert!((raw.max(1e-5).log2() - brightness(&d)).abs() > 1.0);
        assert_eq!(d.self_illum_scale.exposure_change, 0.3);
        assert_eq!(d.bloom_large_color.large_color.red, 1.0);
        assert!(parameter_flag(&d.bloom_large_color.flags, "use default (ignore these values)") && parameter_flag(&d.bloom_large_color.flags, "fixed!"));
        let ssao = d.ssao.as_ref().unwrap();
        assert!(parameter_flag(&ssao.m_flags, "enable") && ssao.m_radius == 0.75);
        // The main menu's 0.05 has `fixed!` set: kept, log2 = −4.3219 as in
        // the 2007 cache.
        let mut m = load("levels\\ui\\mainmenu\\sky\\menu");
        camera_fx_settings_postprocess(&mut m);
        assert!((brightness(&m) + 4.3219).abs() < 1e-3, "{}", brightness(&m));
        // guardian keeps its authored 0.045; editing keeps it linear (the
        // case that must disagree with the cache build).
        let g0 = load("levels\\multi\\guardian\\guardian");
        let mut g = g0.clone();
        camera_fx_settings_postprocess(&mut g);
        let mut ge = g0;
        camera_fx_settings_postprocess_with(&mut ge, true, 60);
        assert!((brightness(&g) - 0.045f32.log2()).abs() < 1e-5);
        assert!((brightness(&ge) - 0.045).abs() < 1e-7);
        println!("default {:.4}, menu {:.4}, guardian {:.4} (editing {:.4})", brightness(&d), brightness(&m), brightness(&g), brightness(&ge));
    }
    if !read_any {
        eprintln!("no kit read");
    }
}

// ---------------------------------------------------------------- skya

#[test]
fn sky_atm_postprocess_bakes_the_beta_vectors() {
    for game in GAMES {
        let Some(kit) = kit(game) else { continue };
        let tags = kit.tags();
        let load = |path: &str| SkyAtmParameters::decode_root(tags.raw(("sky_atm_parameters", path)).unwrap().root(), game).0;
        let paths = tags_of(&kit, "sky_atm_parameters");
        let (mut settings, mut zero_before, mut max_fog_filled, mut clamped_height) = (0, 0, 0, 0);
        for p in &paths {
            let raw = load(p);
            let mut s = raw.clone();
            sky_atm_parameters_postprocess(&mut s);
            for (a, b) in raw.atmosphere_settings.iter().zip(&s.atmosphere_settings) {
                settings += 1;
                if a.beta_m.is_none_or(|v| v.i == 0.0 && v.j == 0.0 && v.k == 0.0) {
                    zero_before += 1;
                }
                if a.max_fog_thickness.unwrap_or(0.0).abs() < 0.001 {
                    max_fog_filled += 1;
                    assert_eq!(b.max_fog_thickness, Some(65535.0), "{p}");
                }
                if a.rayleign_height_scale.unwrap_or(0.0) < 0.01 {
                    clamped_height += 1;
                    assert_eq!(b.rayleign_height_scale, Some(0.01), "{p}");
                }
                let m = b.beta_m.unwrap();
                let pm = b.beta_p.unwrap();
                for v in [m.i, m.j, m.k, pm.i, pm.j, pm.k] {
                    assert!(v.is_finite() && v >= 0.0, "{p}");
                }
                if b.rayleigh_multiplier.unwrap() > 0.0 && b.de_saturation < 1.0 {
                    // Rayleigh scatters blue most.
                    assert!(m.k > m.i, "{p}: {m:?}");
                }
                assert!(b.sun_phase_function.unwrap() <= 0.95);
            }
        }
        println!(
            "{game:?}: {} skya tags, {settings} settings, {zero_before} with zero β before, {max_fog_filled} max fog thickness filled, {clamped_height} Rayleigh height scales raised to 0.01",
            paths.len()
        );
        assert!(settings > 0);
        if game != GameId::Halo3 {
            continue;
        }
        assert_eq!(zero_before, settings, "the kit's β vectors are all zero on disk");
        // guardian forest_base: Kr 0.08, Km 2.5, De-saturation 1 → every
        // channel the mean of the curves × multiplier × 1000.
        let raw = load("levels\\multi\\guardian\\sky\\guardian");
        let mut g = raw.clone();
        sky_atm_parameters_postprocess(&mut g);
        let c = scattering_curves();
        let mean = |v: [f32; 3]| (v[0] + v[1] + v[2]) / 3.0;
        let s = &g.atmosphere_settings[0];
        let (m, p) = (s.beta_m.unwrap(), s.beta_p.unwrap());
        let want_m = mean(c.beta_m) * 0.08 * 1000.0;
        let want_p = mean(c.beta_p) * 2.5 * 1000.0;
        assert!((m.i - want_m).abs() < 1e-6 && (m.k - want_m).abs() < 1e-6, "{m:?} vs {want_m}");
        assert!((p.j - want_p).abs() < 1e-5, "{p:?} vs {want_p}");
        // Reference port (multipliers 1): mean β_m = 0.012371; × 0.08.
        assert!((m.i - 0.012_371 * 0.08).abs() < 2e-6, "{}", m.i);
        // Control: editing leaves the β vectors as the tag holds them (0).
        let mut e = raw;
        sky_atm_parameters_postprocess_with(&mut e, true);
        assert_eq!(e.atmosphere_settings[0].beta_m.unwrap().i, 0.0);
        println!("guardian forest_base β_m {:?} β_p {:?}", m, p);
    }
}

// ------------------------------------------------- cluster palettes

/// How many clusters take each atmosphere setting; -1 counts those with none.
fn histogram(p: &ClusterPalettes) -> std::collections::BTreeMap<i32, usize> {
    let mut h = std::collections::BTreeMap::new();
    for c in &p.clusters {
        *h.entry(c.atmosphere.map_or(-1, i32::from)).or_default() += 1;
    }
    h
}

/// Each BSP of the level that has a record of its clusters, by its tag path.
fn palettes(set: &BspSet) -> Vec<(&str, ClusterPalettes)> {
    let mut found = Vec::new();
    for (index, bsp) in &set.bsps {
        let structure = set.scenario.bsps[usize::from(*index)].structure.as_ref();
        if let (Some(structure), Some(_)) = (structure, cluster_data_source(&set.scenario, *index)) {
            found.push((structure.path.as_str(), cluster_palettes(&set.scenario, *index, &bsp.parts.palettes)));
        }
    }
    found
}

#[test]
fn cluster_palettes_follow_tool() {
    let Some(kit) = kit(GameId::Halo3) else { return };
    let tags = kit.tags();
    // guardian: the cluster data resource's record was saved for this BSP (26
    // clusters, its checksum), so each cluster takes its own element. The
    // scenario's own block has 25 and is not the one in use.
    let mut set = BspSet::whole(&tags, "levels\\multi\\guardian\\guardian").expect("guardian");
    let (_, current) = palettes(&set).remove(0);
    assert!(!current.stale);
    assert_eq!(current.clusters.len(), 26);
    assert!(current.clusters.iter().enumerate().all(|(i, c)| c.source == Some(i as u32)));
    // guardian's atmosphere palette is empty: every cluster NONE (setting 0).
    assert!(current.clusters.iter().all(|c| c.atmosphere.is_none()));
    // The control: without its last centroid the record is stale, whatever its
    // checksum, and the last cluster takes the element of a neighbor.
    let checksum = set.bsps[0].1.parts.palettes.import_checksum;
    let record = &mut Arc::make_mut(&mut set.scenario.cluster_data)[0];
    assert_eq!(record.bsp_checksum, checksum, "the record in use is the resource's");
    record.centroids.pop();
    let (_, stale) = palettes(&set).remove(0);
    assert!(stale.stale, "25 centroids for 26 clusters");
    assert!(stale.clusters[25].source.is_some_and(|source| source < 25), "{:?}", stale.clusters[25]);
    let moved = stale.clusters.iter().enumerate().filter(|(i, c)| c.source != Some(*i as u32)).count();
    println!("guardian: 25 centroids match {moved} of 26 clusters to another element");

    // 040_voi: every BSP with data; print staleness.
    let set = BspSet::whole(&tags, "levels\\solo\\040_voi\\040_voi").expect("040_voi");
    let line: Vec<String> = palettes(&set)
        .iter()
        .map(|(path, p)| format!("{path}: {}{} none {}", p.clusters.len(), if p.stale { "s" } else { "" }, p.clusters.iter().filter(|c| c.source.is_none()).count()))
        .collect();
    println!("040_voi clusters per BSP (s = stale): {}", line.join(", "));

    // 010_jungle: every BSP's cluster data is stale (checksums differ), so
    // each cluster takes the element whose centroid is nearest its bounds'
    // center. The resolved atmosphere selections reproduce the scenario's
    // per-BSP counts of each setting, except that a cluster with open bounds
    // (all `f32::MAX`, e.g. bsp_015's cluster 5) takes NONE, as tool gives it:
    // each setting may come up short, and the shortfall is exactly the NONE
    // count.
    let set = BspSet::whole(&tags, "levels\\solo\\010_jungle\\010_jungle").expect("010_jungle");
    let want: &[(&str, &[(i32, usize)])] =
        &[("bsp_000", &[(0, 7), (1, 2), (5, 2)]), ("bsp_010", &[(1, 14), (5, 3)]), ("bsp_015", &[(1, 1), (2, 7), (3, 1)]), ("bsp_020", &[(2, 2), (3, 8)]), ("bsp_025", &[(2, 13), (3, 1)])];
    let mut compared = 0;
    for (path, p) in palettes(&set) {
        let h = histogram(&p);
        println!("010_jungle {path}: stale {} {h:?}", p.stale);
        if let Some((_, w)) = want.iter().find(|(n, _)| path.ends_with(n)) {
            let none = h.get(&-1).copied().unwrap_or(0);
            let mut shortfall = 0;
            for &(t, n) in w.iter() {
                let got = h.get(&t).copied().unwrap_or(0);
                assert!(got <= n, "{path}: setting {t}: {got} > {n}");
                shortfall += n - got;
            }
            assert!(h.keys().all(|t| *t == -1 || w.iter().any(|(k, _)| k == t)), "{path}: {h:?}");
            assert_eq!(shortfall, none, "{path}");
            compared += 1;
        }
    }
    assert_eq!(compared, want.len());
}

// ------------------------------------------------------- cubemaps

/// The cubemap lists of the clusters of the set's `at`th BSP, with the
/// clusters of BSP `queried` found at the cubemaps' positions, and how many
/// cubemaps they took.
fn cubemaps(set: &BspSet, at: usize, queried: BspIndex) -> (ClusterCubemaps, usize) {
    let (index, bsp) = &set.bsps[at];
    let sources = CubemapSources {
        bsp: *index,
        cubemaps: &set.scenario.cubemaps,
        registrations: None,
        sole_image_is_shared: false,
        bounds: &bsp.parts.palettes.bounds,
        cluster_at: &|point| set.cluster_in(queried, point),
    };
    let lists = ClusterCubemaps::build(&sources, ImageRule::RunningCount).expect("the scenario has cubemaps");
    let assigned = lists.assigned.iter().flatten().count();
    (lists, assigned)
}

#[test]
fn cluster_cubemaps_match_the_cubemap_bitmaps() {
    let Some(kit) = kit(GameId::Halo3) else { return };
    let tags = kit.tags();
    let mut checked = 0;
    for scenario in ["levels\\multi\\guardian\\guardian", "levels\\solo\\040_voi\\040_voi", "levels\\solo\\020_base\\020_base"] {
        let set = BspSet::whole(&tags, scenario).unwrap_or_else(|| panic!("{scenario}"));
        let total = set.scenario.cubemaps.len();
        let first = set.bsps.first().unwrap_or_else(|| panic!("{scenario}: no BSP")).0;
        let mut per_bsp = Vec::new();
        let mut wrong = 0;
        for (at, (index, _)) in set.bsps.iter().enumerate() {
            let bitmap = set.scenario.bsps[usize::from(*index)].cubemap_bitmaps.as_ref();
            let images = bitmap.and_then(|bitmap| tags.noted(tags.tag(bitmap))).map(|bitmap| bitmap.root().elements("bitmaps").len());
            let (lists, assigned) = cubemaps(&set, at, *index);
            let empty = lists.clusters.iter().filter(|list| list.is_empty()).count();
            println!("{scenario} BSP {index}: {assigned} of {total} cubemaps assigned, {} dropped, bitmap images {images:?}, {empty} clusters without a list", lists.dropped);
            if let Some(images) = images {
                assert_eq!(assigned, images, "{scenario} BSP {index}: tool's cubemap bitmap has one image per cubemap that falls in the BSP");
                checked += 1;
                wrong += usize::from(cubemaps(&set, at, first).1 != images);
            }
            if assigned > 0 {
                assert_eq!(empty, 0);
            }
            per_bsp.push(assigned);
        }
        // The control: the first BSP's clusters for every BSP must disagree
        // with some BSP's bitmap.
        if set.bsps.len() > 1 {
            println!("{scenario}: control (the first BSP's clusters everywhere) mismatches {wrong} BSPs");
            assert!(wrong > 0, "the wrong query must disagree somewhere");
        }
        // Every cubemap lands in at most one BSP, or in several where BSPs
        // overlap; print the total against the cubemap count.
        println!("{scenario}: per BSP assigned {per_bsp:?}, sum {} of {total}", per_bsp.iter().sum::<usize>());
    }
    assert!(checked > 0);
}

// ------------------------------------------------------- object names

#[test]
fn object_names_fill_reproduces_stored_owners() {
    let Some(kit) = kit(GameId::Halo3) else { return };
    let tags = kit.tags();
    for scenario in ["levels\\solo\\020_base\\020_base", "levels\\multi\\guardian\\guardian"] {
        let (s, _) = Scenario::decode_root(tags.raw((b"scnr", scenario)).unwrap().root(), GameId::Halo3);
        macro_rules! names {
            ($v:expr) => {
                $v.iter().map(|p| p.name.index.map(|i| i as u16)).collect::<Vec<_>>()
            };
        }
        // Halo 3's object types in order (biped 0 … effect scenery 13;
        // projectile 5 has no block).
        let placements: Vec<(u16, Vec<Option<u16>>)> = vec![
            (0, names!(s.bipeds)),
            (1, names!(s.vehicles)),
            (2, names!(s.weapons)),
            (3, names!(s.equipment)),
            (4, names!(s.terminals.as_deref().unwrap_or_default())),
            (6, names!(s.scenery)),
            (7, names!(s.machines)),
            (8, names!(s.controls)),
            (9, names!(s.sound_scenery)),
            (10, names!(s.crates.as_deref().unwrap_or_default())),
            (11, names!(s.creatures.as_deref().unwrap_or_default())),
            (12, names!(s.giants.as_deref().unwrap_or_default())),
            (13, names!(s.effect_scenery.as_deref().unwrap_or_default())),
        ];
        let fill = scenario_object_names_fill(s.object_names.len(), &placements);
        let stored: Vec<Option<(u16, u16)>> = s
            .object_names
            .iter()
            .map(|n| {
                let t = n.runtime_object_type.and_then(|t| t.index);
                let d = n.runtime_scenario_datum_index.and_then(|d| d.index);
                t.zip(d).map(|(t, d)| (t as u16, d as u16))
            })
            .collect();
        let filled: Vec<Option<(u16, u16)>> = fill.owners.iter().map(|o| o.map(|o| (o.object_type, o.datum))).collect();
        let owned = filled.iter().filter(|o| o.is_some()).count();
        let stored_set = stored.iter().filter(|o| o.is_some()).count();
        let agree = filled.iter().zip(&stored).filter(|(a, b)| a == b).count();
        println!("{scenario}: {} names, {owned} owned by the fill, {stored_set} stored, {agree} agree, {} cleared", s.object_names.len(), fill.cleared.len());
        if stored_set > 0 {
            assert_eq!(filled, stored, "{scenario}: the fill reproduces tool's stored owners");
        } else {
            // guardian stores none: the fill must disagree with the loose
            // state (the control), and owns names.
            assert!(owned > 0 && agree < s.object_names.len());
        }
    }
}

