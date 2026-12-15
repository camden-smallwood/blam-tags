//! E-H's kit gates: the Halo 3 level assembly over a loaded level.
//!
//! - `040_voi` intro (zone set 0, BSP 000): each cluster's atmosphere setting
//!   is the resource's `atmospheric properties[c].type` → `atmosphere
//!   palette[type].Atmosphere Setting Index` (rain → setting 3); taking the
//!   palette index as the setting disagrees. The β vectors are baked where
//!   the loose tag holds zero. The default camera effects carry the 2007
//!   cache's −4.8365; the raw tag does not. A cluster's palette entry
//!   overrides the exposure bounds. The cubemap lists, built through the
//!   level's own collision, give one cubemap per image of the BSP's cubemap
//!   bitmap; the same positions lifted out of the level give none.
//! - `guardian`: empty palettes, so every cluster takes setting 0; camera
//!   effects choose the scenario's exposure (its `use default` is clear) and
//!   the default's bloom colour (filled `use default | fixed`); objects with
//!   a stored probe take it; decals and decorators are laid out in range.
//! - ODST `sc100`: printed, with the layout invariants and unlit decorators.
//!
//! Kits from `BLAM_TEST_H3EK` / `BLAM_TEST_ODSTEK` (roots) through
//! `blam_tags::test_kits`. Release only.

use std::collections::BTreeMap;

use blam_sim::cubemaps::cubemap::structure_bsp_build_cubemaps_from_scenario;
use blam_sim::objects::object_placement::CreationOptions;
use blam_sim::render::camera_fx_settings::{CameraFxSettings, parameter_flag};
use blam_sim::render::render_objects_static_lighting::{LightingSource, stored_object_probe};
use blam_sim::scenario::scenario_level_assembly::{CameraFxLevel, Halo3LevelAssembly, halo3_level_assembly};
use blam_sim::scenario::scenario_zone_sets::BspSelection;
use blam_sim::scenario::scenario_zone_state::{Level, level_load};
use blam_sim::sky_atm::atmosphere::SkyAtmParameters;
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::structures::structure_cluster_palettes::ClusterBounds;
use blam_sim::tag_files::{BackendTags, TagProvider};
use blam_tags::game::GameId;
use blam_tags::math::RealPoint3d;
use blam_tags::test_kits::{definitions_root, kit_tags};
use blam_tags_definitions::runtime::TagStructDecode;

const VOI: &str = "levels\\solo\\040_voi\\040_voi";
const VOI_CLUSTER_DATA: &str = "levels\\solo\\040_voi\\resources\\040_voi";
const GUARDIAN: &str = "levels\\multi\\guardian\\guardian";
const USE_DEFAULT: &str = "use default (ignore these values)";

fn load(var: &str, game: GameId, path: &str) -> Option<(BackendTags, Level)> {
    let tags = kit_tags(var)?;
    let mut kit = BackendTags::kit_folder(game, tags, definitions_root());
    let level = level_load(&mut kit, path, None, &CreationOptions::default()).unwrap_or_else(|e| panic!("{path}: {e:?}"));
    Some((kit, level))
}

fn print(name: &str, level: &Level, a: &Halo3LevelAssembly) {
    eprintln!("{name}: {:?}, bsps {:#x}, {} objects", level.selection, level.active.0, level.objects.len());
    for b in &a.bsps {
        eprintln!(
            "  bsp {}: {} clusters (stale {}), cubemaps {:?} of bitmap {:?}, atmosphere {:?}, camera fx {:?}, decals per cluster {:?}",
            b.index,
            b.palettes.clusters.len(),
            b.palettes.stale,
            b.cubemaps.as_ref().map(|c| (c.assigned_count(), c.dropped)),
            b.cubemap_bitmap.as_ref().map(|r| r.path.as_str()),
            b.atmosphere_settings,
            b.camera_fx,
            b.decals.iter().map(Vec::len).collect::<Vec<_>>(),
        );
    }
    eprintln!(
        "  atmosphere {:?} with {} settings; palette {:?}",
        a.atmosphere.as_ref().map(|x| x.tag.path.as_str()),
        a.atmosphere.as_ref().map_or(0, |x| x.parameters.atmosphere_settings.len()),
        a.atmosphere_palette
    );
    for (i, t) in a.camera_fx.tags.iter().enumerate() {
        eprintln!("  camera fx [{i}] {} filled {:?}, brightness {:.4}", t.tag.path, t.filled, t.settings.exposure.auto_exposure_screen_brightness);
    }
    eprintln!("  camera fx scenario {:?} default {:?} palette {:?}", a.camera_fx.scenario, a.camera_fx.default, a.camera_fx.palette);
    let mut sources: BTreeMap<String, usize> = BTreeMap::new();
    for l in &a.object_lights {
        *sources.entry(format!("{:?}", l.source)).or_default() += 1;
    }
    let groups: usize = a.decorators.bsps.iter().flat_map(|b| &b.clusters).map(Vec::len).sum();
    let instances: usize = a.decorators.bsps.iter().flat_map(|b| &b.clusters).flatten().map(|g| usize::from(g.count)).sum();
    let lit: usize = a.decorators.bsps.iter().map(|b| b.lit).sum();
    eprintln!(
        "  object lights {sources:?}; {} decal meshes; decorators: {groups} groups, {instances} instances, {lit} lit",
        a.decals.len()
    );
    eprintln!("  steps {:?}", a.steps);
    for w in &a.warnings {
        eprintln!("    warning: {w}");
    }
}

/// What every assembly must satisfy: one entry per BSP, cluster, object;
/// decals and decorator groups inside what they index.
fn invariants(name: &str, level: &Level, a: &Halo3LevelAssembly) {
    assert_eq!(a.bsps.len(), level.bsps.len(), "{name}");
    for (b, loaded) in a.bsps.iter().zip(&level.bsps) {
        let n = loaded.structure.clusters.len();
        assert_eq!(b.index, loaded.index, "{name}");
        assert_eq!(b.palettes.clusters.len(), n, "{name} bsp {}", b.index);
        assert_eq!(b.atmosphere_settings.len(), n, "{name} bsp {}", b.index);
        assert_eq!(b.camera_fx.len(), n, "{name} bsp {}", b.index);
        assert_eq!(b.decals.len(), n, "{name} bsp {}", b.index);
        if let Some(c) = &b.cubemaps {
            assert_eq!(c.clusters.len(), n, "{name} bsp {}", b.index);
        }
    }
    assert_eq!(a.object_lights.len(), level.objects.len(), "{name}: one light per object");
    let grouped: usize = a.bsps.iter().flat_map(|b| &b.decals).map(Vec::len).sum();
    assert_eq!(grouped, a.decals.len(), "{name}: every decal mesh in its cluster's list");
    for d in &a.decals {
        assert!(level.active.contains(d.bsp), "{name}: decal in an inactive bsp");
        assert!(d.indices.iter().all(|&i| usize::from(i) < d.vertices.len()), "{name}: decal index past its vertices");
    }
    for b in &a.decorators.bsps {
        let n = level.bsps.iter().find(|x| x.index == b.bsp).map_or(0, |x| x.structure.clusters.len());
        assert_eq!(b.clusters.len(), n, "{name}: decorator groups per cluster");
        for g in b.clusters.iter().flatten() {
            assert!(usize::from(g.set) < b.sets.len(), "{name}: group set");
            let buffer = b.buffers.get(usize::from(g.buffer)).unwrap_or_else(|| panic!("{name}: group buffer"));
            assert!(g.byte_offset >= 0 && g.byte_offset as usize + 16 * usize::from(g.count) <= buffer.len(), "{name}: group bytes");
        }
    }
}

fn block_len(kit: &mut BackendTags, group: &str, path: &str, block: &str) -> Option<usize> {
    let t = kit.read_tag(group, path).ok()?;
    t.root().field_path(block).and_then(|f| f.as_block()).map(|b| b.len())
}

fn bounds(level: &Level, bsp: usize) -> Vec<ClusterBounds> {
    level.bsps[bsp]
        .structure
        .clusters
        .iter()
        .map(|c| ClusterBounds { x: (c.bounds[0].lower, c.bounds[0].upper), y: (c.bounds[1].lower, c.bounds[1].upper), z: (c.bounds[2].lower, c.bounds[2].upper) })
        .collect()
}

/// The cubemap lists' gate for every BSP: as many assigned as the BSP's
/// cubemap bitmap has images; the positions lifted 10,000 wu out of the
/// level assign none (the disagreeing case). Returns the BSPs checked.
fn cubemaps_match_bitmaps(name: &str, kit: &mut BackendTags, level: &Level, a: &Halo3LevelAssembly) -> usize {
    let mut checked = 0;
    for (i, b) in a.bsps.iter().enumerate() {
        let Some(r) = &b.cubemap_bitmap else { continue };
        let Some(images) = block_len(kit, &r.group, &r.path, "bitmaps") else { continue };
        let lists = b.cubemaps.as_ref().unwrap_or_else(|| panic!("{name} bsp {}: the scenario has cubemaps", b.index));
        eprintln!("{name} bsp {}: {} cubemaps assigned, bitmap {} has {images} images", b.index, lists.assigned_count(), r.path);
        assert_eq!(lists.assigned_count(), images, "{name} bsp {}", b.index);
        let collision = level.collision.bsp(b.index).unwrap();
        let lifted: Vec<RealPoint3d> = level.scenario.cubemaps.iter().map(|c| RealPoint3d { z: c.position.z + 10_000.0, ..c.position }).collect();
        let at = |p: RealPoint3d| collision.structure.bsp3d_test_point(p).and_then(|leaf| collision.cluster_of_leaf(leaf));
        let control = structure_bsp_build_cubemaps_from_scenario(&lifted, &bounds(level, i), &at).unwrap();
        assert_ne!(control.assigned_count(), images, "{name} bsp {}: lifted cubemaps must not land", b.index);
        checked += 1;
    }
    checked
}

/// Objects with a stored probe whose rule took it carry exactly it; returns
/// how many. The lights are not all one value (the disagreeing case).
fn stored_probes_reproduce(name: &str, level: &Level, a: &Halo3LevelAssembly) -> usize {
    let mut taken = 0;
    for (o, l) in level.objects.iter().zip(&a.object_lights) {
        if matches!(l.source, LightingSource::SceneryProbe | LightingSource::MachineProbe) {
            let stored = stored_object_probe(level, o).unwrap_or_else(|| panic!("{name}: a probe rule without a stored probe"));
            assert_eq!(l.light, stored, "{name}: placement {}", o.placement);
            taken += 1;
        }
    }
    let mut distinct: Vec<u32> = a.object_lights.iter().filter(|l| l.source != LightingSource::Default).map(|l| l.light.luminance0().to_bits()).collect();
    distinct.sort_unstable();
    distinct.dedup();
    eprintln!("{name}: {taken} objects took their stored probe; {} distinct term-0 luminances", distinct.len());
    if a.object_lights.iter().filter(|l| l.source != LightingSource::Default).count() > 1 {
        assert!(distinct.len() > 1, "{name}: every object lit alike");
    }
    taken
}

#[test]
fn voi_intro_assembles() {
    let Some((mut kit, level)) = load("BLAM_TEST_H3EK", GameId::Halo3, VOI) else { return };
    assert_eq!(level.selection, BspSelection::ZoneSet(0));
    assert_eq!(level.active.0, 1, "040_voi intro is BSP 000 only");
    let a = halo3_level_assembly(&level, &mut kit);
    print("040_voi intro", &level, &a);
    invariants("040_voi intro", &level, &a);
    let b = a.bsp(0).unwrap();
    assert!(!b.palettes.stale, "040_voi BSP 000's cluster data is current");

    // Atmosphere: the resource's per-cluster types through its palette.
    let resource = kit.read_tag("scenario_cluster_data_resource", VOI_CLUSTER_DATA).unwrap();
    let root = resource.root();
    let types: Vec<Option<u16>> = root
        .field_path("cluster data[0]/atmospheric properties")
        .and_then(|f| f.as_block())
        .unwrap()
        .iter()
        .map(|e| e.read_int_any("type").and_then(|v| u16::try_from(v).ok()))
        .collect();
    let palette: Vec<Option<u16>> =
        root.field_path("atmosphere palette").and_then(|f| f.as_block()).unwrap().iter().map(|e| e.read_int_any("Atmosphere Setting Index").and_then(|v| u16::try_from(v).ok())).collect();
    let fx_types: Vec<Option<u16>> = root
        .field_path("cluster data[0]/camera fx properties")
        .and_then(|f| f.as_block())
        .unwrap()
        .iter()
        .map(|e| e.read_int_any("type").and_then(|v| u16::try_from(v).ok()))
        .collect();
    drop(resource);
    let settings = a.atmosphere.as_ref().expect("040_voi names voi_atmosphere").parameters.atmosphere_settings.len();
    let want: Vec<Option<u16>> =
        types.iter().map(|t| match t { None => Some(0), Some(t) => palette[usize::from(*t)].filter(|&k| usize::from(k) < settings) }).collect();
    eprintln!("040_voi intro: types {types:?}, palette {palette:?}, {settings} settings → {want:?}");
    assert_eq!(b.atmosphere_settings, want);
    assert!(want.contains(&Some(3)) && want.contains(&Some(0)), "the intro uses rain (3) and basic_haze (0)");
    assert_ne!(types, want, "the palette index taken as the setting must disagree");
    assert!(a.atmosphere_setting(ClusterReference { bsp: 0, cluster: 0 }).is_some());

    // The β vectors: baked where the loose tag holds zero.
    let atm = a.atmosphere.as_ref().unwrap();
    let raw = kit.read_tag(&atm.tag.group, &atm.tag.path).unwrap();
    let (raw, _) = SkyAtmParameters::decode_root(raw.root(), GameId::Halo3);
    for (i, (s, r)) in atm.parameters.atmosphere_settings.iter().zip(&raw.atmosphere_settings).enumerate() {
        let m = s.beta_m.unwrap();
        if s.rayleigh_multiplier.unwrap_or(0.0) > 0.0 {
            assert!(m.i > 0.0 && m.j > 0.0 && m.k > 0.0, "setting {i}: {m:?}");
            assert!(r.beta_m.is_none_or(|v| v.i == 0.0), "setting {i}: the loose tag holds zero β");
        }
    }

    // Camera effects: the default is the 2007 cache's; the raw tag is not.
    let default = &a.camera_fx.tags[a.camera_fx.default.expect("globals names a default")];
    assert!(default.tag.path.eq_ignore_ascii_case("globals\\default"));
    let brightness = default.settings.exposure.auto_exposure_screen_brightness;
    assert!((brightness + 4.8365).abs() < 1e-3, "{brightness}");
    let raw = kit.read_tag("camera_fx_settings", "globals\\default").unwrap();
    let (raw, _) = CameraFxSettings::decode_root(raw.root(), GameId::Halo3);
    assert!((raw.exposure.auto_exposure_screen_brightness.max(1e-5).log2() - brightness).abs() > 1.0);
    let scenario = a.camera_fx.scenario.expect("040_voi names voi_camera");
    assert!(a.camera_fx.tags[scenario].tag.path.eq_ignore_ascii_case("levels\\solo\\040_voi\\sky\\voi_camera"));
    // Both palette entries name voi_camera: read once.
    assert_eq!(a.camera_fx.palette.len(), 2);
    assert!(a.camera_fx.palette.iter().all(|e| e.settings == Some(scenario)));
    let outside = &a.camera_fx.palette[1];
    assert_eq!(outside.name.as_deref(), Some("outside"));
    assert!(outside.override_exposure_bounds && !outside.force_exposure && !outside.force_auto_exposure);
    assert_eq!(outside.exposure_bounds, (0.5, 3.5));
    let fx_want: Vec<Option<u16>> = fx_types.iter().map(|t| t.filter(|&i| usize::from(i) < 2)).collect();
    assert_eq!(b.camera_fx, fx_want);
    // Cluster 0 is `outside`: its tag's exposure (use default clear) wins at
    // the cluster; its bloom colour (filled use default) falls to the default.
    let chain = a.camera_fx_chain(Some(ClusterReference { bsp: 0, cluster: 0 }));
    assert_eq!(chain.palette_entry.and_then(|e| e.name.as_deref()), Some("outside"));
    let exposure = chain.choose(|s| &s.exposure, |e| parameter_flag(&e.flags, USE_DEFAULT)).unwrap();
    let bloom = chain.choose(|s| &s.bloom_large_color, |e| parameter_flag(&e.flags, USE_DEFAULT)).unwrap();
    eprintln!("040_voi cluster 0: exposure from {:?}, bloom large colour from {:?}", exposure.0, bloom.0);
    assert_eq!(exposure.0, CameraFxLevel::Cluster);
    assert_eq!(bloom.0, CameraFxLevel::Default);

    // Cubemaps through the level's collision.
    assert_eq!(cubemaps_match_bitmaps("040_voi intro", &mut kit, &level, &a), 1);
    stored_probes_reproduce("040_voi intro", &level, &a);
}

#[test]
fn guardian_assembles() {
    let Some((mut kit, level)) = load("BLAM_TEST_H3EK", GameId::Halo3, GUARDIAN) else { return };
    let a = halo3_level_assembly(&level, &mut kit);
    print("guardian", &level, &a);
    invariants("guardian", &level, &a);
    let b = a.bsp(0).unwrap();
    // The cluster data resource is current (the inline copy is stale).
    assert!(!b.palettes.stale);
    assert_eq!(b.palettes.clusters.len(), 26);

    // Empty atmosphere palette: every cluster NONE → setting 0, forest_base.
    assert!(a.atmosphere_palette.is_empty());
    assert_eq!(a.atmosphere.as_ref().unwrap().parameters.atmosphere_settings.len(), 1);
    assert!(b.atmosphere_settings.iter().all(|s| *s == Some(0)), "{:?}", b.atmosphere_settings);

    // Camera effects: no palette, so the scenario's exposure (flags 0x14,
    // use default clear) and the default's bloom colour (0x11).
    assert!(a.camera_fx.palette.is_empty() && b.camera_fx.iter().all(Option::is_none));
    let chain = a.camera_fx_chain(Some(ClusterReference { bsp: 0, cluster: 0 }));
    assert!(chain.palette_entry.is_none() && chain.cluster.is_none());
    let exposure = chain.choose(|s| &s.exposure, |e| parameter_flag(&e.flags, USE_DEFAULT)).unwrap();
    let bloom = chain.choose(|s| &s.bloom_large_color, |e| parameter_flag(&e.flags, USE_DEFAULT)).unwrap();
    assert_eq!(exposure.0, CameraFxLevel::Scenario);
    assert_eq!(bloom.0, CameraFxLevel::Default);
    // guardian keeps its authored 0.045, as log2.
    let scenario = &a.camera_fx.tags[a.camera_fx.scenario.unwrap()];
    assert!((scenario.settings.exposure.auto_exposure_screen_brightness - 0.045f32.log2()).abs() < 1e-5);

    assert_eq!(cubemaps_match_bitmaps("guardian", &mut kit, &level, &a), 1);
    let taken = stored_probes_reproduce("guardian", &level, &a);
    assert!(taken > 0, "guardian's probed scenery takes its probes");
    // Decals and decorators exist and spread over the clusters.
    assert!(!a.decals.is_empty(), "guardian's decals bake");
    assert!(b.decals.iter().filter(|l| !l.is_empty()).count() > 1, "decals in more than one cluster");
    let instances: usize = a.decorators.bsps.iter().flat_map(|x| &x.clusters).flatten().map(|g| usize::from(g.count)).sum();
    assert!(instances > 0, "guardian's decorators bake");
    assert!(a.decorators.bsps.iter().map(|x| x.lit).sum::<usize>() > 0, "Halo 3 lights its decorators");
}

#[test]
fn odst_sc100_assembles() {
    let Some((mut kit, level)) = load("BLAM_TEST_ODSTEK", GameId::Halo3Odst, "levels\\atlas\\sc100\\sc100") else { return };
    let a = halo3_level_assembly(&level, &mut kit);
    print("sc100", &level, &a);
    invariants("sc100", &level, &a);
    // ODST bakes no light into decorators (2-odst §6).
    assert_eq!(a.decorators.bsps.iter().map(|x| x.lit).sum::<usize>(), 0);
    // ODST's cfxs have no SSAO, grading or lightshafts.
    assert!(a.camera_fx.tags.iter().all(|t| t.settings.ssao.is_none() && t.settings.lightshafts.is_none()));
}
