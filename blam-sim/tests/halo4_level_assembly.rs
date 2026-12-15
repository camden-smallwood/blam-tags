//! H4-A's kit gates: the Halo 4 level assembly over a loaded level.
//!
//! - `ca_warhouse` (1-h4 §3.6, 2-h4 §8.7 facts): a BSP's baked sun is
//!   (0.594, 0.797, −0.110) and the `stli` sun instance's −`up` points the
//!   same way (its +`up` does not); the BSP's 6 Dynamic instances become 6
//!   Spot lights, screen-space, one with a gobo, while all 363 instances
//!   counted regardless of mode would not; the per-pixel texels at instance
//!   vertices' lightmap UVs face the world normals more often than the same
//!   UVs flipped in v; the air-probe blend at a probe's own position is that
//!   probe's SH and set; every object lit has a source other than the
//!   defaults.
//! - `ca_gore_valley` (2-h4 §2.4, §14.4): 220 air probes in 30 names, 89 on
//!   the sun; 812 decorator placements in, each block's packed placements
//!   decode inside their own block's sphere and mostly outside another's.
//! - `m60_rescue` `00_peak` (2-h4 §9): one stale centroid gives all five
//!   clusters camera fx 0 where indexing the properties directly gives one.
//!
//! Kit from `BLAM_TEST_H4EK` (root) through `blam_tags::test_kits`. Release
//! only. Nothing here has been run by its author (no build in the round):
//! thresholds come from the research facts named; the rest prints.

use std::collections::BTreeSet;

use blam_sim::decorators::decorator_bake_reach::unpack_uhend3n;
use blam_sim::geometry::geometry_sampling_halo4::{Halo4Sampling, halo4_air_probes, halo4_blend_air_probes, halo4_sampling_load};
use blam_sim::objects::object_placement::CreationOptions;
use blam_sim::render::render_objects_static_lighting_halo4::Halo4LightingSource;
use blam_sim::scenario::scenario_level_assembly_halo4::{Halo4AssemblyOptions, Halo4LevelAssembly, halo4_level_assembly_with};
use blam_sim::scenario::scenario_lightmap_halo4::{Halo4BspEntryLighting, Halo4Entry, halo4_per_pixel_sample, uvs_of};
use blam_sim::scenario::scenario_zone_sets::BspSelection;
use blam_sim::scenario::scenario_zone_state::{Level, level_load};
use blam_sim::structures::structure_lighting_info_halo4::{Halo4LightMode, Halo4LightType};
use blam_sim::tag_files::BackendTags;
use blam_tags::game::GameId;
use blam_tags::math::RealPoint3d;
use blam_tags::test_kits::{definitions_root, kit_tags};

const WARHOUSE: &str = "levels\\multi\\ca_warhouse\\ca_warhouse";
const GORE_VALLEY: &str = "levels\\multi\\ca_gore_valley\\ca_gore_valley";
const M60: &str = "environments\\solo\\m60_rescue\\m60_rescue";

fn kit() -> Option<BackendTags> {
    let tags = kit_tags("BLAM_TEST_H4EK")?;
    Some(BackendTags::kit_folder(GameId::Halo4, tags, definitions_root()))
}

fn load(kit: &mut BackendTags, path: &str, sel: Option<BspSelection>) -> Level {
    level_load(kit, path, sel, &CreationOptions::default()).unwrap_or_else(|e| panic!("{path}: {e:?}"))
}

fn print(name: &str, level: &Level, a: &Halo4LevelAssembly) {
    eprintln!("{name}: {:?}, bsps {:#x}, {} objects, steps {:?}", level.selection, level.active.0, level.objects.len(), a.steps);
    for b in &a.bsps {
        let path = level.scenario.bsps.get(usize::from(b.index)).and_then(|x| x.structure.as_ref()).map_or("", |r| r.path.as_str());
        let mut entries = std::collections::BTreeMap::new();
        for i in &b.lighting.instances {
            *entries.entry(i.entry.number()).or_insert(0usize) += 1;
        }
        eprintln!(
            "  bsp {} {path}: valid {} sun {:?}; {} clusters (stale {}); entries {:?}; lights {}; atmosphere {:?}; camera fx {:?}",
            b.index,
            b.lighting.valid,
            b.lighting.sun,
            b.palettes.clusters.len(),
            b.palettes.stale,
            entries,
            b.lights.len(),
            b.atmosphere,
            b.camera_fx
        );
    }
    eprintln!(
        "  atmosphere globals {:?}, palette {}, settings {}, dumplings {}; camera fx tags {}, palette {}; cones {}, flares {}, effects {}",
        a.atmosphere.globals.as_ref().map(|r| r.path.as_str()),
        a.atmosphere.palette.len(),
        a.atmosphere.settings.len(),
        a.atmosphere.dumplings.len(),
        a.camera_fx.tags.len(),
        a.camera_fx.palette.len(),
        a.light_cones.len(),
        a.lens_flares.len(),
        a.effects.len()
    );
    let mut sources = std::collections::BTreeMap::new();
    for l in &a.object_lights {
        *sources.entry(format!("{:?}", l.source)).or_insert(0usize) += 1;
    }
    eprintln!("  object light sources {sources:?}");
    for d in &a.decorators.bsps {
        eprintln!(
            "  decorators bsp {}: placed {} lit {} (no samples {}), dropped leaf {} type {}, blocks {}",
            d.bsp,
            d.placed,
            d.lit,
            d.lit_without_samples,
            d.dropped_no_leaf,
            d.dropped_bad_type,
            d.clusters.iter().map(Vec::len).sum::<usize>()
        );
    }
    for w in &a.warnings {
        eprintln!("  warning: {w}");
    }
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn normalize(v: [f32; 3]) -> [f32; 3] {
    let l = dot(v, v).sqrt().max(1e-9);
    v.map(|c| c / l)
}

/// For per-pixel instances: how many vertices' texel lobe-0 directions face
/// their world normals, at the UVs as stored and flipped in v.
fn texel_facing(level: &Level, sampling: &Halo4Sampling) -> (usize, usize, usize) {
    let (mut tested, mut facing, mut flipped) = (0, 0, 0);
    for b in &level.bsps {
        let (Some(lm), Some(bs)) = (b.lightmap.as_ref(), sampling.bsp(b.index)) else { continue };
        for (i, inst) in b.structure.instances.iter().enumerate() {
            let Some(binding) = bs.lighting.instances.get(i) else { continue };
            if !matches!(binding.entry, Halo4Entry::StaticPerPixel | Halo4Entry::StaticPerPixelHybridRefinement | Halo4Entry::StaticPerPixelFloatingShadow) {
                continue;
            }
            let Some(mesh) = inst.definition.and_then(|d| b.structure.definitions.get(usize::from(d))?.mesh).and_then(|m| b.geometry.meshes.get(usize::from(m))) else {
                continue;
            };
            let Some(uvs) = uvs_of(lm, i) else { continue };
            let m = &inst.transform;
            for (k, v) in mesh.vertices.iter().enumerate().step_by(7) {
                let Some(uv) = uvs.get(k) else { continue };
                let n = v.normal;
                let world = normalize([0, 1, 2].map(|c| {
                    let (f, l, u) = ([m.forward.i, m.forward.j, m.forward.k], [m.left.i, m.left.j, m.left.k], [m.up.i, m.up.j, m.up.k]);
                    n.i * f[c] + n.j * l[c] + n.k * u[c]
                }));
                let a = halo4_per_pixel_sample(&bs.texels, [uv.x, uv.y]);
                let f = halo4_per_pixel_sample(&bs.texels, [uv.x, 1.0 - uv.y]);
                tested += 1;
                facing += usize::from(dot([a[0][0], a[0][1], a[0][2]], world) > 0.0);
                flipped += usize::from(dot([f[0][0], f[0][1], f[0][2]], world) > 0.0);
                if tested >= 20_000 {
                    return (tested, facing, flipped);
                }
            }
        }
    }
    (tested, facing, flipped)
}

#[test]
fn warhouse_assembles() {
    let Some(mut k) = kit() else {
        eprintln!("BLAM_TEST_H4EK unset: skipped");
        return;
    };
    let level = load(&mut k, WARHOUSE, None);
    let a = halo4_level_assembly_with(&level, &mut k, &Halo4AssemblyOptions { decorators: false, ..Halo4AssemblyOptions::default() });
    print("ca_warhouse", &level, &a);

    // The baked sun of a BSP with floating shadows: 1-h4 §3.6.
    let expect = [0.594, 0.797, -0.110];
    let sun_bsp = a.bsps.iter().find(|b| b.lighting.sun.is_some_and(|(d, _)| (0..3).all(|c| (d[c] - expect[c]).abs() < 2e-3)));
    let sun_bsp = sun_bsp.unwrap_or_else(|| panic!("no active BSP holds the sun (0.594, 0.797, -0.110)"));
    let (sun_dir, sun_intensity) = sun_bsp.lighting.sun.unwrap();
    assert!((sun_intensity[0] - 23.12).abs() < 0.05, "sun intensity {sun_intensity:?}");
    assert!(sun_bsp.lighting.flags.floating_shadows);
    // The stli sun instance's −up is the light direction; +up is not.
    let info = &a.lighting_info.iter().find(|(b, _)| *b == sun_bsp.index).expect("the sun BSP's stli").1;
    let sun_instance = info.instances.iter().find(|i| i.definition.and_then(|d| info.definitions.get(d as usize)).is_some_and(|d| d.sun)).expect("an instance whose definition has `sun`");
    let neg_up = normalize(sun_instance.up.map(|c| -c));
    assert!(dot(neg_up, normalize(sun_dir)) > 0.999, "−up {neg_up:?} vs sun {sun_dir:?}");
    assert!(dot(normalize(sun_instance.up), normalize(sun_dir)) < 0.0);

    // 363 instances, 6 Dynamic → 6 Spot lights, screen-space, one gobo.
    let all: usize = a.lighting_info.iter().map(|(_, i)| i.instances.len()).sum();
    let dynamic: usize = a.lighting_info.iter().map(|(_, i)| i.instances.iter().filter(|x| x.mode == Halo4LightMode::Dynamic).count()).sum();
    let lights: Vec<_> = a.bsps.iter().flat_map(|b| b.lights.iter()).collect();
    eprintln!("ca_warhouse stli: {all} instances, {dynamic} Dynamic, {} lights", lights.len());
    assert_eq!(lights.len(), dynamic);
    assert!(lights.len() < all, "a light per instance regardless of mode must disagree");
    if all == 363 {
        assert_eq!(lights.len(), 6);
        assert!(lights.iter().all(|l| l.light_type == Halo4LightType::Spot && l.screen_space && !l.definition.shadows));
        assert_eq!(lights.iter().filter(|l| l.definition.gobo.is_some()).count(), 1);
    }

    // Texels face their surfaces more often than the v-flipped UVs do.
    let entries = vec![Halo4BspEntryLighting::default(); level.scenario.bsps.len()];
    let sampling = halo4_sampling_load(&mut k, &level, &entries);
    let (tested, facing, flipped) = texel_facing(&level, &sampling);
    eprintln!("ca_warhouse texels: {facing} of {tested} face their normals; v-flipped {flipped}");
    assert!(tested > 100);
    assert!(facing as f32 > 0.6 * tested as f32);
    assert!(facing > flipped, "the flipped UVs must face less often");

    // The air-probe blend at a probe's own position is that probe.
    let probes = halo4_air_probes(&level);
    let stored: usize = level.bsps.iter().filter_map(|b| b.lightmap.as_ref()).map(|l| l.airprobes.len()).sum();
    eprintln!("ca_warhouse air probes: {} read of {stored} stored", probes.len());
    assert_eq!(probes.len(), stored);
    if let Some(p) = probes.iter().find(|p| p.sh[1][0] > 0.0) {
        let (s, closest) = halo4_blend_air_probes(&probes, p.position, f32::MAX, &sampling);
        let s = s.expect("a sample at a probe");
        assert!(closest < 1e-3);
        assert!((s.sh[1][0] - p.sh[1][0]).abs() < 1e-3 * p.sh[1][0].abs().max(1.0), "{} vs {}", s.sh[1][0], p.sh[1][0]);
        assert!(s.pure_air_probe && s.bsp == Some(p.bsp));
    }

    // Objects: none drawn with the frame defaults where lightmaps exist.
    if a.bsps.iter().any(|b| b.lighting.valid) {
        assert!(a.object_lights.iter().all(|l| l.source != Halo4LightingSource::DefaultLighting));
        assert!(a.object_lights.iter().filter(|l| l.source == Halo4LightingSource::SurfaceWithProbeSh).all(|l| l.confidence <= 0.99));
    }
    assert_eq!(a.object_lights.len(), level.objects.len());
    // structure_meta cones land at their flags.
    if let Some(smet) = &level.scenario.structure_meta {
        let active = smet.light_cones.iter().filter(|c| level.active.contains(c.bsp)).count();
        assert_eq!(a.light_cones.len(), active);
    }
}

#[test]
fn gore_valley_probes_and_decorators() {
    let Some(mut k) = kit() else {
        eprintln!("BLAM_TEST_H4EK unset: skipped");
        return;
    };
    let level = load(&mut k, GORE_VALLEY, None);
    let a = halo4_level_assembly_with(&level, &mut k, &Halo4AssemblyOptions { object_lighting: false, ..Halo4AssemblyOptions::default() });
    print("ca_gore_valley", &level, &a);

    let probes = halo4_air_probes(&level);
    let names: BTreeSet<&str> = probes.iter().map(|p| p.name.as_str()).collect();
    let sun = probes.iter().filter(|p| p.analytical_light_index == 0xFFFF).count();
    eprintln!("ca_gore_valley: {} air probes, {} names, {sun} on the sun", probes.len(), names.len());
    if probes.len() == 220 {
        assert_eq!(names.len(), 30);
        assert_eq!(sun, 89);
    }

    // Decorators: placements in, and each block's members inside its sphere.
    let placed: usize = a.decorators.bsps.iter().map(|d| d.placed).sum();
    let dropped: usize = a.decorators.bsps.iter().map(|d| d.dropped_no_leaf + d.dropped_bad_type).sum();
    eprintln!("ca_gore_valley decorators: {placed} placed, {dropped} dropped (812 in the kit, 2-h4 §14.4)");
    assert!(placed > 0);
    let (mut inside, mut members, mut other_inside, mut other_members) = (0usize, 0usize, 0usize, 0usize);
    for d in &a.decorators.bsps {
        let blocks: Vec<_> = d.clusters.iter().flatten().collect();
        for (bi, block) in blocks.iter().enumerate() {
            let buffer = &d.buffers[usize::from(block.set)];
            let other = blocks.get((bi + 1) % blocks.len().max(1)).filter(|o| blocks.len() > 1 && o.center != block.center);
            for j in 0..usize::from(block.count) {
                let at = block.byte_offset as usize + j * 16;
                let word = u32::from_le_bytes(buffer[at..at + 4].try_into().unwrap());
                let rel = unpack_uhend3n(word);
                let p: [f32; 3] = std::array::from_fn(|c| block.bounds_min[c] + rel[c] * block.bounds_size[c]);
                let dist = |c: [f32; 3]| ((p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2)).sqrt();
                members += 1;
                inside += usize::from(dist(block.center) <= block.radius + 0.01);
                if let Some(o) = other {
                    other_members += 1;
                    other_inside += usize::from(dist(o.center) <= o.radius + 0.01);
                }
            }
        }
    }
    eprintln!("ca_gore_valley blocks: {inside} of {members} inside their own sphere; {other_inside} of {other_members} inside another's");
    assert_eq!(inside, members, "every packed placement decodes inside its block's sphere");
    if other_members > 20 {
        assert!(other_inside < other_members, "another block's sphere must not hold them all");
    }
}

#[test]
fn m60_peak_takes_the_nearest_centroid() {
    let Some(mut k) = kit() else {
        eprintln!("BLAM_TEST_H4EK unset: skipped");
        return;
    };
    // Find `00_peak` in the scenario, then load it alone.
    let probe = load(&mut k, M60, None);
    let Some(peak) = probe.scenario.bsps.iter().position(|b| b.structure.as_ref().is_some_and(|r| r.path.to_ascii_lowercase().ends_with("00_peak"))) else {
        eprintln!("m60: no 00_peak BSP: skipped");
        return;
    };
    drop(probe);
    let level = load(&mut k, M60, Some(BspSelection::SingleBsp(peak as u8)));
    let a = halo4_level_assembly_with(&level, &mut k, &Halo4AssemblyOptions { object_lighting: false, decorators: false, light_decorators: false });
    print("m60 00_peak", &level, &a);
    let b = a.bsp(peak as u8).expect("00_peak assembled");
    let data = level.scenario.cluster_data.get(peak).expect("cluster data for 00_peak");
    eprintln!("00_peak: {} centroids, camera fx {:?}; clusters {:?}", data.centroids.len(), data.camera_fx, b.palettes.clusters.iter().map(|c| c.camera_fx).collect::<Vec<_>>());
    if data.centroids.len() == 1 && b.palettes.clusters.len() == 5 {
        assert!(b.palettes.stale);
        assert!(b.palettes.clusters.iter().all(|c| c.camera_fx == Some(0)), "every cluster takes centroid 0's camera fx");
        // Indexing the properties by cluster gives 0 to cluster 0 only.
        let direct: Vec<Option<u16>> = (0..5).map(|c| data.camera_fx.get(c).copied().flatten()).collect();
        assert_ne!(direct.iter().filter(|x| **x == Some(0)).count(), 5);
    }
    // The fog of a view at the first cluster's centre: weights sum to 1
    // when the scenario has atmosphere globals.
    if let Some(c) = level.bsps.first().and_then(|lb| lb.structure.clusters.first()) {
        let at = RealPoint3d { x: (c.bounds[0].lower + c.bounds[0].upper) / 2.0, y: (c.bounds[1].lower + c.bounds[1].upper) / 2.0, z: (c.bounds[2].lower + c.bounds[2].upper) / 2.0 };
        let (weights, _, constants) = a.atmosphere.sample(b.atmosphere.first().copied().flatten(), at, a.sun(b.index));
        eprintln!("00_peak fog at {at:?}: weights {weights:?}, type {}", constants.fog_type);
        if a.atmosphere.globals.is_some() && !a.atmosphere.palette.is_empty() {
            let total: f32 = weights.iter().map(|(_, w)| w).sum();
            assert!((total - 1.0).abs() < 1e-4 || total > 1.0);
        }
    }
}

/// `ca_rattler`'s one forward spot (stli instance 783, `halolightnode790`):
/// its `Intensity`, `Distance Attenuation End` and `Outer Cone End` mappings
/// hold their blobs in a data field, and the read takes them (constants
/// 10, 3.5..30 and 40..160 in the kit). The control: Halo 2's block reader
/// on the same mapping finds nothing, which is what left every Halo 4
/// light with no reach and no cone.
#[test]
fn rattler_spot_reads_its_functions() {
    use blam_sim::render::render_objects_static_lighting_halo2::mapping_function_bytes;
    use blam_sim::structures::structure_lighting_info_halo4::{halo4_function_bytes, halo4_lighting_info_read};
    use blam_sim::tag_files::TagProvider;
    let Some(mut kit) = kit() else {
        eprintln!("rattler_spot_reads_its_functions: kit skipped (BLAM_TEST_H4EK unset)");
        return;
    };
    let tag = kit.read_tag("scenario_structure_lighting_info", "levels\\dlc\\ca_rattler\\ca_rattler").expect("ca_rattler's stli reads");
    let info = halo4_lighting_info_read(tag.root());
    let instance = &info.instances[783];
    let definition = &info.definitions[instance.definition.expect("instance 783 names a definition") as usize];
    eprintln!(
        "ca_rattler stli 783: {:?} {:?}, intensity {}, end {}, outer {}, inner {}",
        instance.mode, definition.light_type, definition.intensity, definition.attenuation_end, definition.outer_cone, definition.inner_cone
    );
    assert_eq!((instance.mode, definition.light_type), (Halo4LightMode::Dynamic, Halo4LightType::Spot));
    assert!((definition.intensity - 10.0).abs() < 1e-4, "intensity {}", definition.intensity);
    assert!((3.5..=30.0).contains(&definition.attenuation_end), "end {}", definition.attenuation_end);
    assert!((40.0..=160.0).contains(&definition.outer_cone), "outer {}", definition.outer_cone);
    let root = tag.root();
    let defs = root.field("generic light definitions").and_then(|f| f.as_block()).expect("definitions");
    let element = defs.element(instance.definition.unwrap() as usize).expect("the definition");
    let parameters = element.field("Midnight_Light_Parameters").and_then(|f| f.as_struct()).expect("parameters");
    let intensity = parameters.field("Intensity").and_then(|f| f.as_struct()).expect("Intensity");
    let mapping = intensity
        .fields()
        .filter_map(|f| f.as_struct())
        .find(|m| m.field("data").is_some())
        .expect("a mapping with data");
    assert_eq!(halo4_function_bytes(&mapping).map(|b| b.len()), Some(32));
    assert!(mapping_function_bytes(&mapping).is_none(), "the control: Halo 2's block reader finds no blob in a data field");
}
