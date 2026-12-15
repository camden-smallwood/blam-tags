//! CE-E's kit gates: the Halo CE level assembly.
//!
//! - Runtime decals (`bloodgulch`, `a30` BSP `a30_a`): the list rebuilt from
//!   the scenario decals equals the loose sbsp's own `runtime decals` (both
//!   are the tools' rule, 3-ce §F.1.5: bit-identical in 97% of current
//!   entries); the same points pushed 0.1 forward instead of back must not.
//! - Decal geometry: most runtime decals build a mesh, every uv lies in
//!   `[0, 1)`, every vertex stays near its decal; the same rays cast the
//!   other way must mostly miss.
//! - Object lighting (`bloodgulch`, `a30_a`): the lightmapper stored each
//!   lit material's lighting by sampling at its centroid (2-ce §2.9); the
//!   sampler at those centroids must give the stored lighting, and the
//!   stored lighting paired with another material's sample must not.
//! - Fog (`a30_a`): `levels\a30\valley`'s screen as the kit survey reads it
//!   (3-ce §A.1.1), its colour from the second `color` field; a camera one
//!   unit under a fog plane sees the screen, ten units over it does not.
//! - Detail objects (`a30_a`): 282 cells, 89,233 instances (2-ce §4.4);
//!   instances sit on the ground; placed at their cells' z alone they
//!   mostly do not.
//! - Mirrors (`b30` BSP `b30a`): one cluster holds the eight glass floor
//!   mirrors at z = 9.95 (3-ce §D.5.5), its shader a mirror.
//! - Weather (`b40` BSP `b40_a`): `levels\b40\snow` through the clusters'
//!   weather; 364 flakes; each polyhedron's centre is inside its own planes,
//!   and inside none of them with the planes negated.
//! - Sky (`bloodgulch`): one light along yaw 0.175, pitch 0.698.
//!
//! Kit root from `BLAM_TEST_HCEEK` through `blam_tags::test_kits`. Release
//! only. Counts are the research's (named above); the rest prints.

use std::collections::BTreeMap;

use blam_sim::objects::object_placement::CreationOptions;
use blam_sim::physics::collision_bsp::CollisionTestFlags;
use blam_sim::render::render_fog_halo1::{fog_screen_active, fog_screen_eye_density};
use blam_sim::render::render_objects_static_lighting_halo1::{Halo1LightingSource, RenderLighting, lights_distant_lighting_at_point};
use blam_sim::scenario::scenario_level_assembly_halo1::{Halo1ClusterFog, Halo1LevelAssembly, halo1_level_assembly};
use blam_sim::scenario::scenario_zone_sets::BspSelection;
use blam_sim::scenario::scenario_zone_state::{Level, level_load};
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::structures::structure_runtime_decals_halo1::{
    Halo1RuntimeDecal, halo1_decal_direction, halo1_decal_inputs_load, halo1_decal_new, structure_bsp_build_runtime_decals_halo1,
};
use blam_sim::tag_files::{BackendTags, TagProvider};
use blam_tags::game::GameId;
use blam_tags::math::{RealPoint3d, RealVector3d};
use blam_tags::test_kits::{definitions_root, kit_tags};

const BLOODGULCH: &str = "levels\\test\\bloodgulch\\bloodgulch";
const A30: &str = "levels\\a30\\a30";
const B30: &str = "levels\\b30\\b30";
const B40: &str = "levels\\b40\\b40";

fn kit() -> Option<BackendTags> {
    let tags = kit_tags("BLAM_TEST_HCEEK")?;
    Some(BackendTags::kit_folder(GameId::HaloCe, tags, definitions_root()))
}

/// The level with the BSP whose path ends with `bsp` loaded (BSP 0 when
/// `None`).
fn load(kit: &mut BackendTags, path: &str, bsp: Option<&str>) -> Level {
    let level = level_load(kit, path, None, &CreationOptions::default()).unwrap_or_else(|e| panic!("{path}: {e:?}"));
    let Some(name) = bsp else { return level };
    let index = level
        .scenario
        .bsps
        .iter()
        .position(|b| b.structure.as_ref().is_some_and(|r| r.path.to_ascii_lowercase().ends_with(name)))
        .unwrap_or_else(|| panic!("{path}: no bsp {name}"));
    if level.active.contains(index as u8) {
        return level;
    }
    level_load(kit, path, Some(BspSelection::SingleBsp(index as u8)), &CreationOptions::default()).unwrap_or_else(|e| panic!("{path}: {e:?}"))
}

fn print(name: &str, level: &Level, a: &Halo1LevelAssembly) {
    eprintln!("{name}: bsps {:#x}, {} objects, steps {:?}", level.active.0, level.objects.len(), a.steps);
    for b in &a.bsps {
        let fogged = b.clusters.iter().filter(|c| c.fog != Halo1ClusterFog::None).count();
        let mirrors: usize = b.clusters.iter().map(|c| c.mirrors.len()).sum();
        eprintln!(
            "  bsp {} {:?}: {} materials ({} transparent, {} decal, {} mirror), {} clusters ({fogged} fogged, {mirrors} mirrors), fog planes {}, regions {}, \
             palette {:?}, weather palette {}, polyhedra {}, lens flares {}, markers {}, detail cells {} instances {}, default lighting {}",
            b.index,
            b.sbsp.as_ref().map(|r| r.path.as_str()),
            b.materials.len(),
            b.materials.iter().filter(|m| m.shader_facts.shader_type.is_transparent()).count(),
            b.materials.iter().filter(|m| m.shader_facts.decal).count(),
            b.materials.iter().filter(|m| m.shader_facts.mirror).count(),
            b.clusters.len(),
            b.fog_planes.len(),
            b.fog_regions.len(),
            b.fog_palette,
            b.weather_palette.len(),
            b.weather_polyhedra.len(),
            b.lens_flares.len(),
            b.lens_flare_markers.len(),
            b.detail_objects.cells,
            b.detail_objects.instances.len(),
            b.default_lighting.is_some(),
        );
    }
    eprintln!(
        "  skies {:?}, fogs {:?}, weather {:?}, lights {} ({} dynamic), detail collections {}, colour correction {}",
        a.skies.iter().map(|s| s.as_ref().map(|s| (s.tag.path.as_str(), s.lights.len()))).collect::<Vec<_>>(),
        a.fogs.iter().map(|f| (f.tag.path.as_str(), f.screen.layer_count)).collect::<Vec<_>>(),
        a.weather_systems.iter().map(|w| (w.tag.path.as_str(), w.types.len())).collect::<Vec<_>>(),
        a.lights.len(),
        a.lights.iter().filter(|l| l.dynamic).count(),
        a.detail_collections.iter().flatten().count(),
        a.color_correction,
    );
    let mut sources: BTreeMap<String, usize> = BTreeMap::new();
    for l in &a.object_lights {
        *sources.entry(format!("{:?}", l.source)).or_default() += 1;
    }
    eprintln!(
        "  object light sources {sources:?}; shadow casters {}; decals runtime {} meshes {} misses {:?}",
        a.object_lights.iter().filter(|l| l.casts_shadow).count(),
        a.decals.runtime.len(),
        a.decals.meshes.len(),
        a.decals.misses
    );
    for w in a.warnings.iter().take(20) {
        eprintln!("    warning: {w}");
    }
}

/// The loose sbsp's `runtime decals`: `(position, yaw, pitch)` from their 16
/// little-endian bytes.
fn loose_runtime_decals(kit: &mut BackendTags, level: &Level, bsp: u8) -> Vec<([f32; 3], i8, i8)> {
    let r = level.scenario.bsps[usize::from(bsp)].structure.clone().unwrap();
    let tag = kit.read_tag(&r.group, &r.path).unwrap();
    let root = tag.root();
    let Some(block) = root.field("runtime decals").and_then(|f| f.as_block()) else { return Vec::new() };
    block
        .iter()
        .filter_map(|e| {
            let raw = e.raw();
            let f = |at: usize| raw.get(at..at + 4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
            Some(([f(0)?, f(4)?, f(8)?], *raw.get(14)? as i8, *raw.get(15)? as i8))
        })
        .collect()
}

/// How many loose entries a list of points matches bit for bit (position,
/// yaw and pitch).
fn bit_matches(loose: &[([f32; 3], i8, i8)], ours: &[([f32; 3], i8, i8)]) -> usize {
    let key = |(p, y, q): &([f32; 3], i8, i8)| (p.map(f32::to_bits), *y, *q);
    let mut pool: Vec<_> = ours.iter().map(key).collect();
    loose
        .iter()
        .filter(|l| {
            let k = key(l);
            match pool.iter().position(|x| *x == k) {
                Some(i) => {
                    pool.swap_remove(i);
                    true
                }
                None => false,
            }
        })
        .count()
}

fn decal_list_gate(kit: &mut BackendTags, name: &str, level: &Level) {
    let bsp = level.bsps[0].index;
    let ours = structure_bsp_build_runtime_decals_halo1(level, bsp);
    let loose = loose_runtime_decals(kit, level, bsp);
    let as_keys: Vec<_> = ours.iter().map(|d| (d.position, d.yaw, d.pitch)).collect();
    let matched = bit_matches(&loose, &as_keys);
    // The disagreeing case: pushed forward instead of back.
    let forward: Vec<_> = level
        .scenario
        .decals
        .iter()
        .filter_map(|d| {
            let (yaw, pitch) = d.yaw_pitch?;
            let dir = halo1_decal_direction(yaw, pitch);
            Some(([d.position.x + dir[0] * 0.1, d.position.y + dir[1] * 0.1, d.position.z + dir[2] * 0.1], yaw, pitch))
        })
        .collect();
    let forward_matched = bit_matches(&loose, &forward);
    eprintln!(
        "{name}: {} scenario decals, {} runtime rebuilt, {} loose; {matched} bit-identical, {forward_matched} when pushed forward",
        level.scenario.decals.len(),
        ours.len(),
        loose.len()
    );
    assert!(!loose.is_empty(), "{name}: the loose sbsp has runtime decals");
    assert_eq!(ours.len(), loose.len(), "{name}: one runtime decal per loose entry");
    assert!(matched * 10 >= loose.len() * 9, "{name}: {matched} of {} bit-identical", loose.len());
    assert!(forward_matched * 4 < matched, "{name}: pushing forward still matched {forward_matched}");
    // Sorted by cluster.
    assert!(ours.windows(2).all(|w| w[0].cluster <= w[1].cluster));
}

fn decal_mesh_gate(kit: &mut BackendTags, name: &str, level: &Level, a: &Halo1LevelAssembly) {
    let runtime = a.decals.runtime.len();
    let built: std::collections::HashSet<u32> = a.decals.meshes.iter().map(|m| m.runtime_decal).collect();
    eprintln!("{name}: {} of {runtime} runtime decals built ({} meshes), misses {:?}", built.len(), a.decals.meshes.len(), a.decals.misses);
    assert!(built.len() * 10 >= runtime * 8, "{name}: only {} of {runtime} decals built", built.len());
    let mut wrapped = 0;
    let (mut faced, mut opposed, mut failed_convexity) = (0usize, 0usize, 0usize);
    for m in &a.decals.meshes {
        let rd = &a.decals.runtime[m.runtime_decal as usize];
        assert!(!m.vertices.is_empty() && m.indices.len() % 3 == 0, "{name}: decal {} has a mesh", m.runtime_decal);
        assert!(m.indices.iter().all(|&i| (i as usize) < m.vertices.len()));
        for v in &m.vertices {
            assert!(v.texcoord.iter().all(|&t| (0.0..1.0).contains(&t)), "{name}: uv {:?}", v.texcoord);
            let d = [0, 1, 2].map(|k| v.position[k] - rd.position[k]);
            let dist = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            assert!(dist <= 3.0 * m.radius + 1.1, "{name}: decal {} vertex {dist} from its point (radius {})", m.runtime_decal, m.radius);
        }
        wrapped += usize::from(m.wrapped_polygons > 0);
        if m.against_polygon > 0 {
            failed_convexity += 1;
            eprintln!(
                "{name}: decal {} has {} triangles wound against their polygon ({} wrapped polygons, {} triangles)",
                m.runtime_decal,
                m.against_polygon,
                m.wrapped_polygons,
                m.indices.len() / 3
            );
        }
        // Every triangle faces as its surface (counter-clockwise front, the
        // structure's). The game's own fan order fails this on every polygon
        // (LV-C measured −0.702 on bloodgulch before the engine reversed it).
        assert_eq!(m.triangle_planes.len() * 3, m.indices.len());
        for (tri, plane) in m.indices.as_chunks::<3>().0.iter().zip(&m.triangle_planes) {
            let p = |i: u32| m.vertices[i as usize].position;
            let (a, b, c) = (p(tri[0]), p(tri[1]), p(tri[2]));
            let sub = |u: [f32; 3], v: [f32; 3]| [u[0] - v[0], u[1] - v[1], u[2] - v[2]];
            let length = |u: [f32; 3]| (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
            let (e0, e1) = (sub(b, a), sub(c, a));
            let x = [e0[1] * e1[2] - e0[2] * e1[1], e0[2] * e1[0] - e0[0] * e1[2], e0[0] * e1[1] - e0[1] * e1[0]];
            let area = length(x) * 0.5;
            if area < 1e-9 {
                continue; // the fan's closing degenerate triangle
            }
            let facing = (x[0] * plane[0] + x[1] * plane[1] + x[2] * plane[2]) / (2.0 * area);
            if facing > 0.0 {
                faced += 1;
                continue;
            }
            let edges = [length(e0), length(e1), length(sub(c, b))];
            let longest = edges.iter().copied().fold(0.0f32, f32::max);
            let shortest = edges.iter().copied().fold(f32::INFINITY, f32::min);
            let height = |v: [f32; 3]| v[0] * plane[0] + v[1] * plane[1] + v[2] * plane[2] - plane[3];
            // Sliver bound: vertices sit 0 to 2/256 wu off the plane (1/256
            // lift off-edge, plus the mesh's uniform 1/256 offset), so a
            // triangle can only turn over when its altitude across the
            // longest edge is below that spread: 2·area/longest ≤ 2/256.
            let sliver = 2.0 * area / longest <= 2.0 / 256.0;
            eprintln!(
                "{name}: decal {} triangle faces {facing}: area {area}, shortest edge {shortest}, longest {longest}, vertex heights {:?}, sliver {sliver}",
                m.runtime_decal,
                [height(a), height(b), height(c)]
            );
            assert!(
                sliver,
                "{name}: decal {} triangle faces {facing} against its surface and is no sliver: area {area}, shortest {shortest}, longest {longest}, heights {:?}",
                m.runtime_decal,
                [height(a), height(b), height(c)]
            );
            opposed += 1;
        }
    }
    eprintln!("{name}: {wrapped} meshes used the wrap pass; {faced} triangles face their surfaces, {opposed} oppose them");
    assert!(faced > 0, "{name}: no decal triangle checked");
    // A convex clip of a convex quad against convex surfaces fans with every
    // triangle wound as its polygon.
    assert_eq!(failed_convexity, 0, "{name}: {failed_convexity} decals hold a polygon that is not convex");
    // Before the engine flipped the game's clockwise fans every triangle
    // opposed its surface (LV-C, bloodgulch −0.702).
    assert!(opposed * 50 <= faced, "{name}: {opposed} decal triangles oppose their surfaces against {faced}");
    // The disagreeing case: the rays cast the other way.
    let inputs = halo1_decal_inputs_load(kit, level);
    let collision = level.collision.bsp(level.bsps[0].index).unwrap();
    let reversed = a
        .decals
        .runtime
        .iter()
        .enumerate()
        .filter(|(i, rd)| {
            let back = Halo1RuntimeDecal { direction: rd.direction.map(|c| -c), ..(*rd).clone() };
            halo1_decal_new(collision, &inputs, &back, *i as u32).is_ok()
        })
        .count();
    eprintln!("{name}: {reversed} decals build with their rays reversed");
    assert!(reversed * 2 < built.len().max(1), "{name}: reversed rays built {reversed}");
}

/// Sample at each lit material's centroid and compare with the stored block.
fn lighting_gate(name: &str, level: &Level, a: &Halo1LevelAssembly) {
    let b = &a.bsps[0];
    let collision = level.collision.bsp(b.index).unwrap();
    let near = |x: &RenderLighting, y: &RenderLighting| {
        let close = |p: [f32; 3], q: [f32; 3]| p.iter().zip(q).all(|(a, b)| (a - b).abs() <= 0.01);
        close(x.ambient, y.ambient) && close(x.distant[0].color, y.distant[0].color) && close(x.distant[1].color, y.distant[1].color)
    };
    let candidates: Vec<(usize, RenderLighting)> = b
        .materials
        .iter()
        .enumerate()
        .filter(|(_, m)| m.lightmap_bitmap.is_some() && m.lighting.ambient.iter().any(|&c| c != 0.0) && m.centroid.iter().any(|&c| c != 0.0))
        .map(|(i, m)| (i, lights_distant_lighting_at_point(&b.lighting, collision, 2, m.centroid).1))
        .collect();
    let matched = candidates.iter().filter(|(i, s)| near(&b.materials[*i].lighting, s)).count();
    // The disagreeing case: each stored block against the next material's
    // sample.
    let shuffled = candidates.iter().enumerate().filter(|(k, (i, _))| near(&b.materials[*i].lighting, &candidates[(k + 1) % candidates.len()].1)).count();
    eprintln!("{name}: {} lit materials with stored lighting; {matched} match their centroid sample, {shuffled} the next one's", candidates.len());
    let sampled = a.object_lights.iter().filter(|l| matches!(l.source, Halo1LightingSource::Sampled(_))).count();
    eprintln!("{name}: {sampled} of {} objects sampled the lightmap", a.object_lights.len());
    assert!(sampled > 0, "{name}: no object sampled the lightmap");
    // Every sampled shadow is at least 45° steep (`build_distant_lights`).
    assert!(a.object_lights.iter().filter(|l| matches!(l.source, Halo1LightingSource::Sampled(_))).all(|l| l.lighting.shadow_vector[2] <= -0.7));
    if candidates.len() >= 10 {
        assert!(matched * 10 >= candidates.len() * 6, "{name}: {matched} of {} centroid samples match", candidates.len());
        assert!(shuffled * 2 < matched, "{name}: shuffled pairs matched {shuffled}");
    }
}

#[test]
fn bloodgulch_assembles() {
    let Some(mut kit) = kit() else { return };
    let level = load(&mut kit, BLOODGULCH, None);
    let a = halo1_level_assembly(&level, &mut kit);
    print("bloodgulch", &level, &a);
    assert_eq!(a.object_lights.len(), level.objects.len());
    assert_eq!(a.object_attached_lights.len(), level.objects.len());
    decal_list_gate(&mut kit, "bloodgulch", &level);
    decal_mesh_gate(&mut kit, "bloodgulch", &level, &a);
    lighting_gate("bloodgulch", &level, &a);

    // The sky's one light (2-ce §6.4).
    let sky = a.skies.first().and_then(Option::as_ref).expect("bloodgulch sky 0");
    eprintln!("bloodgulch sky {}: lights {:?}", sky.tag.path, sky.lights.iter().map(|l| l.direction).collect::<Vec<_>>());
    let (yaw, pitch) = (0.175f32, 0.698f32);
    let want = [yaw.cos() * pitch.cos(), yaw.sin() * pitch.cos(), pitch.sin()];
    let swapped = [pitch.cos() * yaw.cos(), pitch.sin() * yaw.cos(), yaw.sin()];
    let close = |d: [f32; 3], w: [f32; 3]| d.iter().zip(w).all(|(a, b)| (a - b).abs() < 2e-3);
    assert!(sky.lights.iter().any(|l| close(l.direction, want)), "bloodgulch: no sky light along yaw 0.175 pitch 0.698");
    assert!(!sky.lights.iter().any(|l| close(l.direction, swapped)));
}

#[test]
fn a30_a_assembles() {
    let Some(mut kit) = kit() else { return };
    let level = load(&mut kit, A30, Some("a30_a"));
    let a = halo1_level_assembly(&level, &mut kit);
    print("a30_a", &level, &a);
    decal_list_gate(&mut kit, "a30_a", &level);
    decal_mesh_gate(&mut kit, "a30_a", &level, &a);
    lighting_gate("a30_a", &level, &a);
    let b = &a.bsps[0];

    // Detail objects (2-ce §4.4).
    let d = &b.detail_objects;
    eprintln!("a30_a: detail cells {}, instances {}, bad runs {}, refused {}", d.cells, d.instances.len(), d.bad_runs, d.refused);
    assert_eq!(d.cells, 282);
    assert_eq!(d.instances.len(), 89_233);
    assert_eq!(d.bad_runs, 0);
    let collision = level.collision.bsp(b.index).unwrap();
    let grounded = |z_of: &dyn Fn(usize) -> f32| {
        let sample: Vec<usize> = (0..d.instances.len()).step_by(97).collect();
        let hits = sample
            .iter()
            .filter(|&&i| {
                let p = d.instances[i].position;
                let z = z_of(i);
                collision
                    .structure
                    .test_vector(RealPoint3d { x: p[0], y: p[1], z: z + 2.0 }, RealVector3d { i: 0.0, j: 0.0, k: -4.0 }, 1.0, CollisionTestFlags::front_facing())
                    .is_some_and(|h| (h.point.z - z).abs() <= 0.5)
            })
            .count();
        (hits, sample.len())
    };
    let (on, of) = grounded(&|i: usize| d.instances[i].position[2]);
    // The disagreeing case: each instance at its cell's z alone.
    let (flat, _) = grounded(&|i: usize| 8.0 * f32::from(d.instances[i].cell[2]));
    eprintln!("a30_a: {on} of {of} sampled detail objects on the ground; {flat} at their cells' z");
    assert!(on * 10 >= of * 8, "a30_a: {on} of {of} detail objects grounded");
    assert!(flat * 2 < on, "a30_a: cell z alone grounded {flat}");

    // The valley fog's screen (3-ce §A.1.1).
    let valley = a.fogs.iter().find(|f| f.tag.path.to_ascii_lowercase().ends_with("a30\\valley")).expect("a30_a: levels\\a30\\valley");
    let s = &valley.screen;
    eprintln!("a30_a valley: {valley:?}");
    assert_eq!(s.layer_count, 4);
    assert_eq!(s.distance, (4.0, 7.0));
    assert!((s.density.0 - 0.1).abs() < 1e-4 && (s.density.1 - 0.25).abs() < 1e-4);
    assert!((s.start_distance_from_fog_plane - 0.25).abs() < 1e-6);
    let want = [0x45 as f32 / 255.0, 0x45 as f32 / 255.0, 0x5F as f32 / 255.0];
    let screen_color = s.color.expect("a30_a: valley screen colour");
    assert!(screen_color.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-3), "{screen_color:?}");
    // The disagreeing case: the first `color` (the planar fog's) is another.
    assert!(valley.color.iter().zip(want).any(|(a, b)| (a - b).abs() > 1e-3), "planar colour {:?}", valley.color);

    // A camera under a fog plane sees the screen; over it, not.
    let (ci, plane) = b
        .clusters
        .iter()
        .enumerate()
        .find_map(|(i, c)| match c.fog {
            Halo1ClusterFog::Plane(p) => b.fog_planes.get(usize::from(p)).filter(|f| f.front_region.is_some()).map(|f| (i, f.plane)),
            _ => None,
        })
        .expect("a30_a: a cluster under a fog plane");
    let c = ClusterReference { bsp: b.index, cluster: ci as u16 };
    let n = [plane[0], plane[1], plane[2]];
    let at = |h: f32| n.map(|k| k * (plane[3] + h));
    let (screen, external) = a.fog_screen(Some(c)).expect("a30_a: the cluster's fog screen");
    let under = a.view_fog(Some(c), at(-1.0), [1.0, 0.0, 0.0], 0.0625, 1024.0);
    let over = a.view_fog(Some(c), at(10.0), [1.0, 0.0, 0.0], 0.0625, 1024.0);
    let (du, dov) = (fog_screen_eye_density(&under, screen, external), fog_screen_eye_density(&over, screen, external));
    eprintln!("a30_a cluster {ci}: eye density {du} under, {dov} over; vertex constants under {:?}", under.vertex_constants());
    assert_eq!(under.planar.mode, 1);
    assert!(under.vertex_constants().c9[1] > 0.0);
    assert!(fog_screen_active(screen, du) || screen.layer_count == 0);
    assert!(!fog_screen_active(screen, dov));
}

#[test]
fn b30a_has_its_glass_floor_mirrors() {
    let Some(mut kit) = kit() else { return };
    let level = load(&mut kit, B30, Some("b30a"));
    let a = halo1_level_assembly(&level, &mut kit);
    print("b30a", &level, &a);
    let b = &a.bsps[0];
    let with: Vec<(usize, usize)> = b.clusters.iter().enumerate().filter(|(_, c)| !c.mirrors.is_empty()).map(|(i, c)| (i, c.mirrors.len())).collect();
    eprintln!("b30a: mirrors per cluster {with:?}");
    assert_eq!(with, [(48, 8)]);
    for m in &b.clusters[48].mirrors {
        assert!((m.plane[2].abs() - 1.0).abs() < 1e-4 && (m.plane[3].abs() - 9.95).abs() < 1e-2, "{:?}", m.plane);
        assert_eq!(m.shader.as_ref().map(|s| s.group.as_str()), Some("shader_transparent_glass"));
        assert!(m.vertices.len() >= 3);
    }
    // The glass floor's material is a mirror shader; most materials are not.
    let mirrors = b.materials.iter().filter(|m| m.shader_facts.mirror).count();
    assert!(mirrors > 0 && mirrors < b.materials.len());
}

#[test]
fn b40_a_snows_where_the_clusters_say() {
    let Some(mut kit) = kit() else { return };
    let level = load(&mut kit, B40, Some("b40_a"));
    let a = halo1_level_assembly(&level, &mut kit);
    print("b40_a", &level, &a);
    let b = &a.bsps[0];
    let snowy = b.clusters.iter().filter(|c| c.weather == Some(0)).count();
    eprintln!("b40_a: {snowy} of {} clusters on weather 0; palette {:?}", b.clusters.len(), b.weather_palette);
    assert_eq!((snowy, b.clusters.len()), (30, 65));
    let system = b.weather_systems.first().copied().flatten().map(|i| &a.weather_systems[i]).expect("b40_a: weather 0 has a system");
    assert!(system.tag.path.to_ascii_lowercase().ends_with("b40\\snow"));
    let population = blam_sim::effects::weather_halo1::weather_still_population(system, 0.0, 1);
    eprintln!("b40_a: snow types {:?}", population.iter().map(|p| (p.density, p.box_width, p.particles.len())).collect::<Vec<_>>());
    assert_eq!(population[0].particles.len(), 364);
    // The palette choice from a snowy cluster.
    // b40_a's snowy clusters all carry fog (`b40_snowyfog`), so the choice
    // depends on it (3-ce §D.1.2): over a fog plane, or with no fog, the
    // cluster's weather; inside a region, the region's palette entry if any.
    let mut checked = 0;
    for (ci, c) in b.clusters.iter().enumerate().filter(|(_, c)| c.weather == Some(0)) {
        let cr = ClusterReference { bsp: b.index, cluster: ci as u16 };
        let (camera, want) = match c.fog {
            Halo1ClusterFog::None => ([0.0; 3], Some(0)),
            Halo1ClusterFog::Plane(p) => {
                let q = b.fog_planes[usize::from(p)].plane;
                ([q[0] * (q[3] + 10.0), q[1] * (q[3] + 10.0), q[2] * (q[3] + 10.0)], Some(0))
            }
            Halo1ClusterFog::Region(r) => ([0.0; 3], b.fog_regions[usize::from(r)].weather_palette.or(Some(0))),
        };
        assert_eq!(a.weather_palette_for_view(cr, camera).0, want, "b40_a cluster {ci} fog {:?}", c.fog);
        checked += 1;
    }
    assert_eq!(checked, 30);
    // Polyhedra (3-ce §D.1.7): each centre inside its own planes.
    assert_eq!(b.weather_polyhedra.len(), 11);
    assert!(b.weather_polyhedra.iter().all(|p| p.contains(p.center)));
    let negated = b.weather_polyhedra.iter().filter(|p| {
        let flipped = blam_sim::effects::weather_halo1::WeatherPolyhedron { planes: p.planes.iter().map(|q| q.map(|c| -c)).collect(), ..(*p).clone() };
        flipped.contains(p.center)
    });
    assert_eq!(negated.count(), 0);
}
