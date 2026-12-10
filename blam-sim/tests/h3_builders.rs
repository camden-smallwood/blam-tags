//! E-F's kit gates: tool's Halo 3 / ODST builders against the kits.
//!
//! Each gate checks a builder against what tool's rule must give on the
//! kit's tags (`040_voi`, `guardian` with its stale inline cluster data) and
//! carries a case that must disagree. Counts are printed so a run that read
//! nothing shows it.

use std::path::{Path, PathBuf};

use blam_sim::cubemaps::cubemap::structure_bsp_build_cubemaps_from_scenario;
use blam_sim::render::camera_fx_settings::{CameraFxSettings, camera_fx_settings_postprocess, camera_fx_settings_postprocess_with, parameter_flag};
use blam_sim::scenario::scenario_object_names::scenario_object_names_fill;
use blam_sim::sky_atm::atmosphere::{SkyAtmParameters, scattering_curves, sky_atm_parameters_postprocess, sky_atm_parameters_postprocess_with};
use blam_sim::structures::structure_cluster_palettes::{ClusterPalettes, cluster_palettes_build, read_cluster_bounds, read_cluster_data};
use blam_sim::tag_files::TagCache;
use blam_tags::TagFile;
use blam_tags::fields::TagFieldData;
use blam_tags::game::GameId;
use blam_tags::math::RealPoint3d;
use blam_tags::{TagStruct, collision_codec};

// TEMPORARY (until P0's `test-kits` feature): `blam_tags::test_kits::kit_tags`.
fn kit_tags(var: &str) -> Option<PathBuf> {
    let Some(root) = std::env::var_os(var).map(PathBuf::from) else {
        eprintln!("skipping: set {var}");
        return None;
    };
    Some(if root.join("tags").is_dir() { root.join("tags") } else { root })
}

fn definitions() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("definitions")
}

fn tag_path(tags: &Path, path: &str, group: &str) -> PathBuf {
    tags.join(path.replace('\\', "/")).with_extension(group)
}

fn read(tags: &Path, path: &str, group: &str) -> TagFile {
    let file = tag_path(tags, path, group);
    TagFile::read_from_bytes(&std::fs::read(&file).unwrap_or_else(|e| panic!("{}: {e}", file.display()))).unwrap()
}

/// Every tag of `extension` under `tags`, as tag paths.
fn walk(tags: &Path, extension: &str) -> Vec<String> {
    fn go(dir: &Path, ext: &str, out: &mut Vec<PathBuf>) {
        let Ok(rd) = std::fs::read_dir(dir) else { return };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                go(&p, ext, out);
            } else if p.extension().is_some_and(|x| x == ext) {
                out.push(p);
            }
        }
    }
    let mut files = Vec::new();
    go(tags, extension, &mut files);
    files.sort();
    files
        .iter()
        .map(|f| f.strip_prefix(tags).unwrap().with_extension("").to_string_lossy().replace('/', "\\"))
        .collect()
}

fn reference(s: TagStruct<'_>, path: &str) -> Option<String> {
    match s.field_path(path)?.value()? {
        TagFieldData::TagReference(r) => r.group_tag_and_name.map(|(_, p)| p).filter(|p| !p.is_empty()),
        _ => None,
    }
}

// ---------------------------------------------------------------- cfxs

fn brightness(c: &CameraFxSettings) -> f32 {
    c.exposure.auto_exposure_screen_brightness
}

#[test]
fn camera_fx_settings_postprocess_follows_tool() {
    let mut read_any = false;
    for (var, game) in [("BLAM_TEST_H3EK", GameId::Halo3), ("BLAM_TEST_ODSTEK", GameId::Halo3Odst)] {
        let Some(tags) = kit_tags(var) else { continue };
        read_any = true;
        let mut cache = TagCache::new(game, &tags, definitions()).unwrap();
        let paths = walk(&tags, "camera_fx_settings");
        let mut fills: std::collections::BTreeMap<&str, usize> = Default::default();
        for p in &paths {
            let t = cache.load("camera_fx_settings", p).unwrap();
            let mut c: CameraFxSettings = t.get::<CameraFxSettings>().unwrap().clone();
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
        let load = |cache: &mut TagCache, p: &str| cache.load("camera_fx_settings", p).unwrap().get::<CameraFxSettings>().unwrap().clone();
        let mut d = load(&mut cache, "globals\\default");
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
        let mut m = load(&mut cache, "levels\\ui\\mainmenu\\sky\\menu");
        camera_fx_settings_postprocess(&mut m);
        assert!((brightness(&m) + 4.3219).abs() < 1e-3, "{}", brightness(&m));
        // guardian keeps its authored 0.045; editing keeps it linear (the
        // case that must disagree with the cache build).
        let g0 = load(&mut cache, "levels\\multi\\guardian\\guardian");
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
    for (var, game) in [("BLAM_TEST_H3EK", GameId::Halo3), ("BLAM_TEST_ODSTEK", GameId::Halo3Odst)] {
        let Some(tags) = kit_tags(var) else { continue };
        let mut cache = TagCache::new(game, &tags, definitions()).unwrap();
        let paths = walk(&tags, "sky_atm_parameters");
        let (mut settings, mut zero_before, mut max_fog_filled, mut clamped_height) = (0, 0, 0, 0);
        for p in &paths {
            let t = cache.load("sky_atm_parameters", p).unwrap();
            let raw: SkyAtmParameters = t.get::<SkyAtmParameters>().unwrap().clone();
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
        let raw = cache.load("sky_atm_parameters", "levels\\multi\\guardian\\sky\\guardian").unwrap().get::<SkyAtmParameters>().unwrap().clone();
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

/// The scenario's structure BSP paths and each one's cubemap bitmap.
fn structure_bsps(scenario: TagStruct<'_>) -> Vec<(String, Option<String>)> {
    let b = scenario.field_path("structure bsps").and_then(|f| f.as_block()).unwrap();
    b.iter().map(|e| (reference(e, "structure bsp").unwrap(), reference(e, "cubemap bitmap group reference"))).collect()
}

fn split_resource(scenario: TagStruct<'_>, field: &str) -> Option<String> {
    reference(scenario, &format!("scenario resources[0]/new split resources[0]/{field}"))
}

fn palettes(tags: &Path, scenario: &TagFile, bsp: usize, sbsp_path: &str, use_resource: bool, game: GameId) -> Option<ClusterPalettes> {
    let resource_file = if use_resource { split_resource(scenario.root(), "cluster data resource").map(|r| read(tags, &r, "scenario_cluster_data_resource")) } else { None };
    let (data, _) = read_cluster_data(scenario.root(), resource_file.as_ref().map(|f| f.root()), game);
    let sbsp = read(tags, sbsp_path, "scenario_structure_bsp");
    let (checksum, bounds, _) = read_cluster_bounds(sbsp.root(), game);
    cluster_palettes_build(data.get(bsp), checksum, &bounds)
}

fn histogram(p: &ClusterPalettes) -> std::collections::BTreeMap<i32, usize> {
    let mut h = std::collections::BTreeMap::new();
    for c in &p.clusters {
        *h.entry(c.atmosphere.map_or(-1, i32::from)).or_default() += 1;
    }
    h
}

#[test]
fn cluster_palettes_follow_tool() {
    let Some(tags) = kit_tags("BLAM_TEST_H3EK") else { return };
    let game = GameId::Halo3;
    // guardian: the resource is current (26, checksum = sbsp) → direct; the
    // inline block is stale (25 entries) → nearest centroid.
    let scen = read(&tags, "levels\\multi\\guardian\\guardian", "scenario");
    let bsps = structure_bsps(scen.root());
    let current = palettes(&tags, &scen, 0, &bsps[0].0, true, game).unwrap();
    let stale = palettes(&tags, &scen, 0, &bsps[0].0, false, game).unwrap();
    assert!(!current.stale && stale.stale);
    assert_eq!(current.clusters.len(), 26);
    assert!(current.clusters.iter().enumerate().all(|(i, c)| c.source == Some(i as u32)));
    // guardian's atmosphere palette is empty: every cluster NONE (setting 0).
    assert!(current.clusters.iter().all(|c| c.atmosphere.is_none()));
    let agree = current.clusters.iter().zip(&stale.clusters).filter(|(a, b)| (a.acoustics, a.camera_fx) == (b.acoustics, b.camera_fx)).count();
    let moved = stale.clusters.iter().enumerate().filter(|(i, c)| c.source != Some(*i as u32)).count();
    println!("guardian: stale inline matched {moved} of 26 clusters to another element; acoustics + camera fx agree with the resource on {agree} of 26");
    // Control: the stale data indexed directly (as if current) leaves the
    // 26th cluster without an element: it must differ from the rule's result.
    let (inline, _) = read_cluster_data(scen.root(), None, game);
    let sbsp = read(&tags, &bsps[0].0, "scenario_structure_bsp");
    let (checksum, bounds, _) = read_cluster_bounds(sbsp.root(), game);
    let mut forced = inline[0].clone();
    forced.bsp_checksum = checksum;
    let direct = cluster_palettes_build(Some(&forced), checksum, &bounds).unwrap();
    assert!(direct.stale, "25 centroids for 26 clusters stays stale whatever the checksum");
    forced.centroids.push(RealPoint3d { x: 1e20, y: 1e20, z: 1e20 });
    let direct = cluster_palettes_build(Some(&forced), checksum, &bounds).unwrap();
    assert!(!direct.stale);
    assert_ne!(direct.clusters, stale.clusters, "direct indexing of stale data must disagree with nearest centroid");

    // 040_voi: every BSP with data; print staleness.
    let scen = read(&tags, "levels\\solo\\040_voi\\040_voi", "scenario");
    let bsps = structure_bsps(scen.root());
    let mut line = Vec::new();
    for (i, (path, _)) in bsps.iter().enumerate() {
        let p = palettes(&tags, &scen, i, path, true, game);
        line.push(match &p {
            Some(p) => format!("{i}:{}{} none {}", p.clusters.len(), if p.stale { "s" } else { "" }, p.clusters.iter().filter(|c| c.source.is_none()).count()),
            None => format!("{i}:-"),
        });
    }
    println!("040_voi clusters per bsp (s = stale): {}", line.join(" "));

    // 010_jungle: every BSP's cluster data is stale (checksums differ), so
    // each cluster takes the element whose centroid is nearest its bounds'
    // centre. The resolved atmosphere selections reproduce the scenario's
    // per-BSP type histograms (1-h3 D.1.4), except that a cluster with open
    // bounds (all `f32::MAX`, e.g. bsp_015's cluster 5) takes NONE, as tool
    // gives it: each type may come up short, and the shortfall is exactly
    // the NONE count.
    let scen = read(&tags, "levels\\solo\\010_jungle\\010_jungle", "scenario");
    let bsps = structure_bsps(scen.root());
    let want: &[(&str, &[(i32, usize)])] =
        &[("bsp_000", &[(0, 7), (1, 2), (5, 2)]), ("bsp_010", &[(1, 14), (5, 3)]), ("bsp_015", &[(1, 1), (2, 7), (3, 1)]), ("bsp_020", &[(2, 2), (3, 8)]), ("bsp_025", &[(2, 13), (3, 1)])];
    let mut compared = 0;
    for (i, (path, _)) in bsps.iter().enumerate() {
        let Some(p) = palettes(&tags, &scen, i, path, true, game) else { continue };
        let h = histogram(&p);
        println!("010_jungle {path}: stale {} {h:?}", p.stale);
        if let Some((_, w)) = want.iter().find(|(n, _)| path.ends_with(n)) {
            let none = h.get(&-1).copied().unwrap_or(0);
            let mut shortfall = 0;
            for &(t, n) in w.iter() {
                let got = h.get(&t).copied().unwrap_or(0);
                assert!(got <= n, "{path}: type {t}: {got} > {n}");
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

/// A test stand-in for E-C's point query: `bsp3d_test_point` (Ares
/// `physics/bsp3d.cpp`) over the gen3 packed nodes of the sbsp's collision
/// BSP, then `leaves[leaf]` → cluster.
struct PointQuery {
    nodes: Vec<i64>,
    planes: Vec<[f32; 4]>,
    leaf_cluster: Vec<u8>,
}

impl PointQuery {
    fn new(sbsp: TagStruct<'_>) -> PointQuery {
        let bsp = sbsp.descend("resource interface/raw_resources[0]/raw_items/collision bsp[0]").expect("collision bsp");
        let block = |name: &str| bsp.field_path(name).and_then(|f| f.as_block()).unwrap();
        let nodes = block("bsp3d nodes")
            .iter()
            .map(|e| match e.field_path("node data designator").and_then(|f| f.value()) {
                Some(TagFieldData::Int64Integer(v)) => v,
                other => panic!("{other:?}"),
            })
            .collect();
        let planes = block("planes")
            .iter()
            .map(|e| match e.field_path("plane").and_then(|f| f.value()) {
                Some(TagFieldData::RealPlane3d(p)) => [p.i, p.j, p.k, p.d],
                other => panic!("{other:?}"),
            })
            .collect();
        let leaf_cluster = sbsp.field_path("leaves").and_then(|f| f.as_block()).unwrap().iter().map(|e| match e.field_path("cluster").and_then(|f| f.value()) {
            Some(TagFieldData::CharInteger(c)) => c as u8,
            other => panic!("{other:?}"),
        }).collect();
        PointQuery { nodes, planes, leaf_cluster }
    }

    fn cluster_at(&self, p: RealPoint3d) -> Option<u16> {
        let mut node: i32 = 0;
        loop {
            let (plane, back, front) = collision_codec::unpack_node3d(self.nodes[node as usize]);
            let pl = self.planes[plane as usize];
            let d = pl[0] * p.x + pl[1] * p.y + pl[2] * p.z - pl[3];
            node = if d >= 0.0 { front } else { back };
            if node < 0 {
                break;
            }
        }
        if node == collision_codec::NONE {
            return None;
        }
        let leaf = (node as u32 & 0x7FFF_FFFF) as usize;
        self.leaf_cluster.get(leaf).map(|&c| u16::from(c))
    }
}

fn cubemap_positions(tags: &Path, scenario: &TagFile, game: GameId) -> Vec<RealPoint3d> {
    let _ = game;
    let file = split_resource(scenario.root(), "cubemap reference resource").map(|r| read(tags, &r, "scenario_cubemap_resource"));
    let root = file.as_ref().map_or(scenario.root(), |f| f.root());
    let b = root.field_path("cubemaps").and_then(|f| f.as_block()).unwrap();
    b.iter()
        .map(|e| match e.field_path("cubemap position").and_then(|f| f.value()) {
            Some(TagFieldData::RealPoint3d(p)) => RealPoint3d { x: p.x, y: p.y, z: p.z },
            other => panic!("{other:?}"),
        })
        .collect()
}

fn bitmap_images(tags: &Path, path: &Option<String>) -> Option<usize> {
    let p = path.as_ref()?;
    let file = tag_path(tags, p, "bitmap");
    if !file.exists() {
        return None;
    }
    let t = read(tags, p, "bitmap");
    t.root().field_path("bitmaps").and_then(|f| f.as_block()).map(|b| b.len())
}

#[test]
fn cluster_cubemaps_match_the_cubemap_bitmaps() {
    let Some(tags) = kit_tags("BLAM_TEST_H3EK") else { return };
    let game = GameId::Halo3;
    let mut checked = 0;
    for scenario in ["levels\\multi\\guardian\\guardian", "levels\\solo\\040_voi\\040_voi", "levels\\solo\\020_base\\020_base"] {
        let scen = read(&tags, scenario, "scenario");
        let positions = cubemap_positions(&tags, &scen, game);
        let bsps = structure_bsps(scen.root());
        let mut assigned = Vec::new();
        let mut queries = Vec::new();
        for (i, (path, bitmap)) in bsps.iter().enumerate() {
            let sbsp = read(&tags, path, "scenario_structure_bsp");
            let q = PointQuery::new(sbsp.root());
            let (_, bounds, _) = read_cluster_bounds(sbsp.root(), game);
            let lists = structure_bsp_build_cubemaps_from_scenario(&positions, &bounds, &|p| q.cluster_at(p)).unwrap();
            let images = bitmap_images(&tags, bitmap);
            let empty = lists.clusters.iter().filter(|l| l.is_empty()).count();
            println!(
                "{scenario} bsp {i}: {} of {} cubemaps assigned, {} dropped, bitmap images {images:?}, {empty} clusters without a list",
                lists.assigned_count(),
                positions.len(),
                lists.dropped
            );
            if let Some(n) = images {
                assert_eq!(lists.assigned_count(), n, "{scenario} bsp {i}: tool's cubemap bitmap has one image per cubemap that falls in the BSP");
                checked += 1;
            }
            if lists.assigned_count() > 0 {
                assert_eq!(empty, 0);
            }
            assigned.push(lists.assigned_count());
            queries.push((q, bounds, images));
        }
        // Control: BSP 0's point query for every BSP must disagree with some
        // BSP's bitmap.
        if queries.len() > 1 {
            let wrong = queries
                .iter()
                .filter(|(_, bounds, images)| {
                    let l = structure_bsp_build_cubemaps_from_scenario(&positions, bounds, &|p| queries[0].0.cluster_at(p).filter(|&c| usize::from(c) < bounds.len())).unwrap();
                    images.is_some_and(|n| n != l.assigned_count())
                })
                .count();
            println!("{scenario}: control (BSP 0's query everywhere) mismatches {wrong} BSPs");
            assert!(wrong > 0, "the wrong query must disagree somewhere");
        }
        // Every cubemap lands in at most one BSP... or several where BSPs
        // overlap; print the total against the cubemap count.
        println!("{scenario}: per-BSP assigned {assigned:?}, sum {} of {}", assigned.iter().sum::<usize>(), positions.len());
    }
    assert!(checked > 0);
}

// ------------------------------------------------------- object names

#[test]
fn object_names_fill_reproduces_stored_owners() {
    let Some(tags) = kit_tags("BLAM_TEST_H3EK") else { return };
    let mut cache = TagCache::new(GameId::Halo3, &tags, definitions()).unwrap();
    use blam_tags_definitions::scenario::scenario_definitions::Scenario;
    for scenario in ["levels\\solo\\020_base\\020_base", "levels\\multi\\guardian\\guardian"] {
        let t = cache.load("scenario", scenario).unwrap();
        let s = t.get::<Scenario>().unwrap();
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

