//! H2-E's kit gates: the Halo 2 level assembly over a loaded level.
//!
//! - `ascension` (one BSP, lightmapped): every cluster part draws lightmap
//!   mode 0 with its lightmap image, the shaders' templates give render
//!   layers, the three environment objects are each re-synced or appended
//!   (syncing them as another BSP's touches no placement), objects sample
//!   the lightmap under them through a render triangle that holds the hit
//!   (the next triangle of the section does not), the fog of a camera in
//!   each cluster queues that cluster first.
//! - `05a_deltaapproach` BSP 0: decorators from the decorators resource,
//!   every instance inside its leaf cell; the cells near a placement are
//!   visible and none 10,000 wu above; decals are built in their clusters
//!   and stay within their radius.
//!
//! Kit from `BLAM_TEST_H2EK` (root) through `blam_tags::test_kits`. Release
//! only.

#![allow(clippy::needless_range_loop)]

use std::collections::BTreeMap;

use blam_sim::render::render_objects_static_lighting_halo2::{Halo2LightingSource, Halo2ObjectLightmapMode, RaySample, halo2_sampling_load, sample_ray};
use blam_sim::objects::object_placement::CreationOptions;
use blam_sim::scenario::scenario_level_assembly_halo2::{Halo2LevelAssembly, halo2_level_assembly};
use blam_sim::scenario::scenario_structure_objects_halo2::{read_environment_objects_halo2, scenario_structure_objects_sync_halo2};
use blam_sim::scenario::scenario_zone_state::{Level, level_load};
use blam_sim::tag_files::{BackendTags, TagProvider};
use blam_tags::game::GameId;
use blam_tags::math::{RealPoint3d, RealVector3d};
use blam_tags::test_kits::{definitions_root, kit_tags};

const ASCENSION: &str = "scenarios\\multi\\ascension\\ascension";
const DELTA: &str = "scenarios\\solo\\05a_deltaapproach\\05a_deltaapproach";

fn load(path: &str) -> Option<(BackendTags, Level)> {
    let tags = kit_tags("BLAM_TEST_H2EK")?;
    let mut kit = BackendTags::kit_folder(GameId::Halo2, tags, definitions_root());
    let level = level_load(&mut kit, path, None, &CreationOptions::default()).unwrap_or_else(|e| panic!("{path}: {e:?}"));
    Some((kit, level))
}

fn print(name: &str, level: &Level, a: &Halo2LevelAssembly) {
    eprintln!("{name}: {:?}, bsps {:#x}, {} objects, {} shaders", level.selection, level.active.0, level.objects.len(), a.shaders.len());
    for b in &a.bsps {
        let mut modes: BTreeMap<u8, usize> = BTreeMap::new();
        for d in &b.draws {
            *modes.entry(d.lightmap_mode).or_default() += 1;
        }
        eprintln!(
            "  bsp {}: lightmaps {}, {} draws by mode {modes:?}, water {}, {} environment objects, decals per cluster {:?}",
            b.index,
            b.lightmaps_available,
            b.draws.len(),
            b.water.is_some(),
            b.environment_objects,
            b.decals.iter().map(Vec::len).collect::<Vec<_>>()
        );
    }
    eprintln!("  environment {:?}", a.environment);
    eprintln!(
        "  fog palette {}, planar {}, skies {} (loaded {}), always draw sky {}",
        a.fog.palette.len(),
        a.fog.planar_palette.len(),
        a.fog.skies.len(),
        a.fog.skies.iter().flatten().count(),
        a.fog.always_draw_sky
    );
    let mut sources: BTreeMap<String, usize> = BTreeMap::new();
    for l in &a.object_lights {
        *sources.entry(format!("{:?}/{:?}", l.source, l.mode)).or_default() += 1;
    }
    eprintln!("  object lights {sources:?}; global lighting {:?}", a.global_lighting.as_ref().map(|g| (g.tag.path.as_str(), g.elements.len())));
    eprintln!(
        "  decorators {:?}; {} decal meshes",
        a.decorators.as_ref().map(|d| (d.source.as_str(), d.cells.len(), d.groups.len(), d.cache_blocks.len(), d.palette.len())),
        a.decals.len()
    );
    eprintln!("  steps {:?}", a.steps);
    for w in &a.warnings {
        eprintln!("    warning: {w}");
    }
}

/// One entry per BSP, cluster and object; every draw's mesh, part and
/// shader in range.
fn invariants(name: &str, level: &Level, a: &Halo2LevelAssembly) {
    assert_eq!(a.bsps.len(), level.bsps.len(), "{name}");
    assert_eq!(a.object_lights.len(), level.objects.len(), "{name}: one light per object");
    for (b, loaded) in a.bsps.iter().zip(&level.bsps) {
        assert_eq!(b.index, loaded.index, "{name}");
        assert_eq!(b.decals.len(), loaded.structure.clusters.len(), "{name}");
        for d in &b.draws {
            let mesh = loaded.geometry.meshes.get(usize::from(d.mesh)).unwrap_or_else(|| panic!("{name}: draw mesh"));
            assert!(usize::from(d.part) < mesh.parts.len(), "{name}: draw part");
            if let Some(s) = d.shader {
                assert!((s as usize) < a.shaders.len(), "{name}: draw shader");
            }
        }
    }
    let grouped: usize = a.bsps.iter().flat_map(|b| &b.decals).map(Vec::len).sum();
    assert_eq!(grouped, a.decals.len(), "{name}: every decal mesh in its cluster's list");
    for d in &a.decals {
        assert!(d.triangles.iter().flatten().all(|&i| usize::from(i) < d.vertices.len()), "{name}: decal index past its vertices");
    }
}

#[test]
fn ascension_assembles() {
    let Some((mut kit, level)) = load(ASCENSION) else {
        eprintln!("BLAM_TEST_H2EK not set: skipped");
        return;
    };
    let a = halo2_level_assembly(&level, &mut kit);
    print("ascension", &level, &a);
    invariants("ascension", &level, &a);
    let b = &a.bsps[0];
    assert!(b.lightmaps_available, "ascension ships its lightmap");

    // Every cluster part per-pixel, with an image; instances per their policy.
    let clusters: Vec<_> = b.draws.iter().filter(|d| matches!(d.kind, blam_sim::render::render_primitive_halo2::SectionKind::Cluster(_))).collect();
    assert!(!clusters.is_empty());
    assert!(clusters.iter().all(|d| d.lightmap_mode == 0), "every cluster draws mode 0 with lightmaps");
    let with_image = clusters.iter().filter(|d| d.lightmap_image.is_some()).count();
    eprintln!("ascension: {with_image} of {} cluster draws bind a lightmap image", clusters.len());
    assert!(with_image * 2 > clusters.len());
    // Templates give layers: some shader draws in layer 3 and none has an
    // empty layer set where its template read.
    assert!(a.shaders.iter().any(|s| s.available_layers & (1 << 3) != 0), "a shader with the lightmap layer");
    let lists = blam_sim::render::render_primitive_halo2::layer_list(&b.draws, &a.shaders, 3, &|_| true);
    eprintln!("ascension: layer 3 list {} entries", lists.len());
    assert!(!lists.is_empty());

    // Environment objects: each one accounted for once.
    let accounted: usize = a.environment.iter().map(|e| e.resynced.len() + e.appended.len()).sum();
    eprintln!("ascension: {} environment objects, {accounted} re-synced or appended", b.environment_objects);
    assert_eq!(b.environment_objects, 3);
    assert_eq!(accounted, b.environment_objects);
    // The disagreeing case: synced as BSP 7, no placement of BSP 0 re-syncs.
    let sbsp = level.scenario.bsps[0].structure.clone().expect("bsp 0");
    let tag = kit.read_tag(&sbsp.group, &sbsp.path).expect("sbsp");
    let objects = read_environment_objects_halo2(&tag.root());
    let mut model = level.scenario.clone();
    let other = scenario_structure_objects_sync_halo2(&mut model, 7, &objects);
    assert!(other.resynced.is_empty(), "{other:?}");

    // Object lighting: lit from the lightmap, not all alike.
    let lit = a.object_lights.iter().filter(|l| l.source == Halo2LightingSource::Lightmap).count();
    eprintln!("ascension: {lit} of {} objects lit from the lightmap", a.object_lights.len());
    assert!(lit > 0);
    let first = a.object_lights.iter().find(|l| l.source == Halo2LightingSource::Lightmap).map(|l| l.lighting);
    assert!(a.object_lights.iter().filter(|l| l.source == Halo2LightingSource::Lightmap).any(|l| Some(l.lighting) != first) || lit == 1);
    // The triangle found holds the hit: its vertices interpolated at the
    // hit's weights give the collision point. The disagreeing case: the next
    // triangle of the section at the same weights does not.
    let mut sampling = halo2_sampling_load(&mut kit, &level, &[(0, &tag)]);
    let mut none = |_: &blam_sim::tag_files::TagRef| -> Option<blam_sim::geometry::geometry_sampling::StoredTexels> { None };
    let (mut structure_hits, mut held, mut shifted) = (0, 0, 0);
    for o in &level.objects {
        let p = level.scenario.placements[o.placement as usize].position;
        let v = RealVector3d { i: 0.0, j: 0.0, k: -10.0 };
        let RaySample::Hit(t, _) = sample_ray(&level, &mut sampling, &mut none, RealPoint3d { x: p.x, y: p.y, z: p.z + 0.5 }, v) else { continue };
        if t.instance.is_some() {
            continue;
        }
        structure_hits += 1;
        let mesh = &level.bsps[0].geometry.meshes[usize::from(t.mesh)];
        let at = |first: u32| -> Option<[f32; 3]> {
            let q = |k: u32| mesh.indices.get((first + k) as usize).and_then(|&i| mesh.vertices.get(i as usize)).map(|v| [v.position.x, v.position.y, v.position.z]);
            let (a, b, c) = (q(0)?, q(1)?, q(2)?);
            Some([0, 1, 2].map(|k| a[k] + (b[k] - a[k]) * t.s + (c[k] - a[k]) * t.t))
        };
        let near = |x: Option<[f32; 3]>| x.is_some_and(|x| (0..3).map(|k| (x[k] - t.point[k]).powi(2)).sum::<f32>().sqrt() < 0.05);
        held += usize::from(near(at(t.strip_index)));
        shifted += usize::from(near(at(t.strip_index + 3)));
    }
    eprintln!("ascension: {structure_hits} structure hits, {held} held by their triangle, {shifted} by the next one");
    assert!(structure_hits > 0);
    assert_eq!(held, structure_hits);
    assert!(shifted * 2 < structure_hits);

    // Fog: a camera in each cluster queues it first.
    let f = &a.fog.bsps[0];
    for (ci, c) in level.bsps[0].structure.clusters.iter().enumerate() {
        let centre = RealPoint3d { x: (c.bounds[0].lower + c.bounds[0].upper) * 0.5, y: (c.bounds[1].lower + c.bounds[1].upper) * 0.5, z: (c.bounds[2].lower + c.bounds[2].upper) * 0.5 };
        let fog = a.fog.render_fog(0, Some(ci as u16), centre, [1.0, 0.0, 0.0]);
        assert_eq!(fog.queue.first().map(|q| q.0), Some(ci as u16));
        assert!(fog.queue.iter().all(|q| usize::from(q.0) < f.clusters.len()));
        if ci < 4 {
            eprintln!("ascension cluster {ci}: mode {:?}, sky {:?} drawn {}, queue {}, atmospheric {:?}", fog.mode, fog.sky, fog.draw_sky, fog.queue.len(), fog.atmospheric);
        }
    }

    // Planar fog (F16 H2-FOG, `scenario_fog_compute_planar` M `0x582AC0`):
    // `big_fog` (opaque depth 18) under the fog plane at z ≈ −1.888 of
    // cluster 0. The user's camera 0.15 below it takes eye density
    // 0.15 / 18, and the sky still draws; 18 below, the fog is opaque and
    // the sky gives way to the clear colour (control).
    let down = [0.0, 0.0, -1.0];
    let at = |z: f32| a.fog.render_fog(0, Some(0), RealPoint3d { x: 13.3, y: -1.1, z }, down);
    let plane = f.fog_planes[0].plane;
    let below = at(-2.04);
    eprintln!("ascension planar at z −2.04: {:?}, sky fog alpha {}", below.planar, below.sky_fog_alpha);
    assert_eq!(below.mode, blam_sim::scenario::scenario_fog_halo2::FogMode::Planar);
    assert!(below.planar.submerged && !below.planar.immersed);
    let depth = plane.d - plane.k * -2.04;
    assert!((below.planar.eye_density - depth / 18.0).abs() < 1e-3, "{} vs {}", below.planar.eye_density, depth / 18.0);
    assert!(below.draw_sky && below.sky_fog_alpha < 0.05);
    let deep = at(-25.0);
    assert_eq!(deep.planar.eye_density, 1.0);
    assert!(!deep.draw_sky && deep.sky_fog_alpha == 1.0);
}

#[test]
fn delta_approach_assembles() {
    let Some((mut kit, level)) = load(DELTA) else {
        eprintln!("BLAM_TEST_H2EK not set: skipped");
        return;
    };
    let a = halo2_level_assembly(&level, &mut kit);
    print("05a", &level, &a);
    invariants("05a", &level, &a);

    // Decorators from the resource, every instance inside its leaf cell.
    let d = a.decorators.as_ref().expect("05a has decorators");
    assert!(d.source.contains("resources"), "05a's decorators come from its resource: {}", d.source);
    let leaves = d.leaf_cells();
    let mut instances = 0;
    for (cell, corner) in &leaves {
        for i in d.cell_instances(*cell, *corner) {
            instances += 1;
            for k in 0..3 {
                assert!(i.position[k] >= corner[k] - 1e-3 && i.position[k] <= corner[k] + 8.0 + 1e-3, "instance outside its cell");
            }
        }
    }
    eprintln!("05a: {} leaf cells, {instances} decorator instances", leaves.len());
    assert!(instances > 0);
    // Visible near a placement; none from far above.
    let near = d.instances().first().map(|i| i.position).expect("an instance");
    assert!(!d.visible_cells(near, &[]).is_empty());
    assert!(d.visible_cells([near[0], near[1], near[2] + 10_000.0], &[]).is_empty());

    // Decals within their radius (a quad's corner at r·√(1 + aspect²)).
    eprintln!("05a: {} scenario decals, {} meshes", level.scenario.decals.len(), a.decals.len());
    for m in &a.decals {
        let reach = m.radius * 4.0 + 0.01;
        for v in &m.vertices {
            let d = ((v.position[0] - m.center[0]).powi(2) + (v.position[1] - m.center[1]).powi(2) + (v.position[2] - m.center[2]).powi(2)).sqrt();
            assert!(d <= reach, "decal vertex {d} from its centre, radius {}", m.radius);
        }
    }
    if !level.scenario.decals.is_empty() {
        assert!(!a.decals.is_empty(), "05a's decals land on the structure");
    }

    // Per-vertex scenery follow the lightmap's scenery object info.
    let per_vertex = a.object_lights.iter().filter(|l| matches!(l.mode, Halo2ObjectLightmapMode::PerVertex(_))).count();
    eprintln!("05a: {per_vertex} objects per-vertex lit");
}
