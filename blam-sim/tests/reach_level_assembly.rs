//! R-E's kit gates: the Reach level assembly over a loaded level.
//!
//! - `forge_halo` (3-reach §1.1, §6 facts): the 25 scenario cubemaps find 25
//!   images by checksum, each once; the same positions moved half a unit find
//!   almost none. On `forge_halo_shared` the 58 instances are per vertex with
//!   sky 0's analytical light; their packed probes, unpacked through the
//!   direction LUT's words (3, 2, 1), face their world normals, and the LUT
//!   read as words (1, 2, 3) does not. The per-pixel cluster's texels at its
//!   vertices' lightmap UVs face the normals; the UVs flipped in v do not.
//!   The one-entry fog palette blends to entry 0 alone.
//! - `m35_080` `stli`: 35 instances, 19 with a flare reference; after the
//!   group postprocess 19 carry `has lens flare`, as stored none.
//! - `m35` (zone set 0): cubemap images are used at most once per BSP; every
//!   decorator instance decodes inside its block's sphere and against
//!   another block's bounds mostly does not; ray light ranks scenery like
//!   their stored probes, above a shuffled pairing.
//!
//! Kit from `BLAM_TEST_HREK` (root) through `blam_tags::test_kits`. Release
//! only. Thresholds are from the research facts named; the rest prints.

use std::collections::{BTreeMap, HashSet};

use blam_sim::cubemaps::cubemap_reach::{cubemap_position_checksum, registration_point};
use blam_sim::decorators::decorator_bake_reach::unpack_uhend3n;
use blam_sim::geometry::geometry_sampling::{SamplingOptions, level_sampling_load};
use blam_sim::geometry::geometry_sampling_reach::{ReachSampleOutcome, reach_sample, reach_sampling_load};
use blam_sim::objects::object_placement::{CreationOptions, ObjectType};
use blam_sim::render::render_objects_static_lighting::euler_basis;
use blam_sim::render::render_objects_static_lighting_reach::{ReachDefinitionLighting, reach_object_rays};
use blam_sim::scenario::scenario_level_assembly_reach::{ReachLevelAssembly, reach_level_assembly};
use blam_sim::scenario::scenario_lightmap_reach::{
    ReachInstanceLighting, SKY_ANALYTICAL_LIGHT, VmfTerms, decode_dual_vmf_texel, decompress_per_vertex, fetch_per_vertex_bytes, reach_probe,
};
use blam_sim::scenario::scenario_zone_state::{Level, level_load};
use blam_sim::structures::structure_lighting_info_reach::structure_lighting_info_read;
use blam_sim::tag_files::{KitFolder, TagProvider};
use blam_tags::game::GameId;
use blam_tags::math::{RealPoint3d, RealVector3d};
use blam_tags::test_kits::{definitions_root, kit_tags};

const FORGE_HALO: &str = "levels\\multi\\forge_halo\\forge_halo";
const M35: &str = "levels\\solo\\m35\\m35";
const M35_080_STLI: &str = "levels\\solo\\m35\\m35_080";

fn kit() -> Option<KitFolder> {
    let tags = kit_tags("BLAM_TEST_HREK")?;
    Some(KitFolder::new(GameId::HaloReach, tags, definitions_root()))
}

fn load(kit: &mut KitFolder, path: &str) -> Level {
    level_load(kit, path, None, &CreationOptions::default()).unwrap_or_else(|e| panic!("{path}: {e:?}"))
}

fn print(name: &str, level: &Level, a: &ReachLevelAssembly) {
    eprintln!("{name}: {:?}, bsps {:#x}, {} objects, steps {:?}", level.selection, level.active.0, level.objects.len(), a.steps);
    for b in &a.bsps {
        let path = level.scenario.bsps.get(usize::from(b.index)).and_then(|x| x.structure.as_ref()).map_or("", |r| r.path.as_str());
        eprintln!(
            "  bsp {} {path}: {} clusters; cubemaps placed {} unmatched {} fallback {} (bitmap {:?}); instances [pv, probe, pp, default] {:?}; lights {}; water parts {}; decals per cluster {:?}",
            b.index,
            b.palettes.clusters.len(),
            b.cubemaps.placed_count(),
            b.cubemaps.unmatched,
            b.cubemaps.fallback_clusters,
            b.cubemap_bitmap.as_ref().map(|r| r.path.as_str()),
            b.lighting.instance_counts(),
            b.lights.len(),
            b.water.len(),
            b.decals.iter().map(Vec::len).collect::<Vec<_>>(),
        );
        eprintln!("    atmosphere {:?} camera fx {:?}", b.atmosphere, b.camera_fx);
    }
    eprintln!(
        "  atmosphere globals {:?}, palette {:?}, {} settings, {} dumplings",
        a.atmosphere.globals.as_ref().map(|r| r.path.as_str()),
        a.atmosphere.palette.iter().map(|p| (p.name.clone(), p.setting)).collect::<Vec<_>>(),
        a.atmosphere.settings.len(),
        a.atmosphere.dumplings.len()
    );
    eprintln!("  camera fx tags {}, scenario {:?}, default {:?}, palette {}", a.camera_fx.tags.len(), a.camera_fx.scenario, a.camera_fx.default, a.camera_fx.palette.len());
    let mut sources: BTreeMap<String, usize> = BTreeMap::new();
    for l in &a.object_lights {
        *sources.entry(format!("{:?}", l.source)).or_default() += 1;
    }
    eprintln!("  object light sources {sources:?}; decals {}; skies with dual vMF {}", a.decals.len(), a.skies.iter().filter(|s| s.dual_vmf.is_some()).count());
    for d in &a.decorators.bsps {
        eprintln!(
            "  decorators bsp {}: sets {:?}, placed {}, lit {} (sky {}), dropped leaf {} type {} owned {}, blocks {}",
            d.bsp,
            d.sets,
            d.placed,
            d.lit,
            d.lit_from_sky,
            d.dropped_no_leaf,
            d.dropped_bad_type,
            d.dropped_owned,
            d.clusters.iter().map(Vec::len).sum::<usize>()
        );
    }
    for w in a.warnings.iter().take(40) {
        eprintln!("  warning: {w}");
    }
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn normalize(v: [f32; 3]) -> [f32; 3] {
    let l = dot(v, v).sqrt();
    if l > 0.0 { v.map(|c| c / l) } else { v }
}

fn mean(v: &[f32]) -> f32 {
    if v.is_empty() { 0.0 } else { v.iter().sum::<f32>() / v.len() as f32 }
}

#[test]
fn forge_halo_assembles() {
    let Some(mut kit) = kit() else { return };
    let level = load(&mut kit, FORGE_HALO);
    let a = reach_level_assembly(&level, &mut kit);
    print("forge_halo", &level, &a);

    // Cubemaps by checksum: 25 of 25, each image once (3-reach §1.1).
    let bsp0 = a.bsp(0).expect("forge_halo BSP 0 active");
    let images: Vec<u16> = bsp0.cubemaps.images.iter().flatten().copied().collect();
    let distinct: HashSet<u16> = images.iter().copied().collect();
    eprintln!("forge_halo cubemaps: {} scenario, {} images matched ({} distinct), {} unmatched", level.scenario.cubemaps.len(), images.len(), distinct.len(), bsp0.cubemaps.unmatched);
    assert_eq!(level.scenario.cubemaps.len(), 25);
    assert_eq!(images.len(), 25);
    assert_eq!(distinct.len(), 25);
    // Disagreeing: half a unit off, the checksum names other points.
    if let Some(bitmap) = &bsp0.cubemap_bitmap {
        let t = kit.read_tag(&bitmap.group, &bitmap.path).expect("cubemap bitmap");
        let regs: HashSet<(i16, i16)> = t
            .root()
            .field("bitmaps")
            .and_then(|f| f.as_block())
            .map(|b| {
                b.iter()
                    .filter_map(|e| match e.field("registration point").and_then(|f| f.value()) {
                        Some(blam_tags::fields::TagFieldData::Point2d(q)) => Some((q.x, q.y)),
                        _ => None,
                    })
                    .collect()
            })
            .unwrap_or_default();
        let moved = level
            .scenario
            .cubemaps
            .iter()
            .map(|c| RealPoint3d { x: c.position.x + 0.5, ..c.position })
            .filter(|q| regs.contains(&registration_point(cubemap_position_checksum(*q))))
            .count();
        eprintln!("forge_halo cubemaps moved 0.5 wu: {moved} still match");
        assert!(moved <= 2);
    }

    // forge_halo_shared: 58 per-vertex instances on sky 0 (3-reach §6.3).
    let (shared, shared_level) = a
        .bsps
        .iter()
        .zip(&level.bsps)
        .find(|(_, b)| level.scenario.bsps[usize::from(b.index)].structure.as_ref().is_some_and(|r| r.path.ends_with("forge_halo_shared")))
        .expect("forge_halo_shared active in zone set 0");
    let counts = shared.lighting.instance_counts();
    eprintln!("forge_halo_shared instances [pv, probe, pp, default] {counts:?}");
    // 3-reach §6.3 counted 58 instances; the game's order (a built
    // per-vertex buffer first, then a probe, then per-instance UVs) makes
    // per vertex exactly those whose block has `converted lightprobe` data:
    // 56 in the kit, the other 2 per pixel through their texcoords.
    assert_eq!(shared_level.structure.instances.len(), 58);
    let lm = shared_level.lightmap.as_ref().expect("forge_halo_shared lightmap");
    let built = |i: usize| {
        lm.instances
            .get(i)
            .and_then(|r| r.pervertex_block)
            .and_then(|b| shared.lighting.per_vertex.get(usize::from(b)))
            .is_some_and(Option::is_some)
    };
    for (i, (l, _)) in shared.lighting.instances.iter().enumerate() {
        assert_eq!(matches!(l, ReachInstanceLighting::PerVertex { .. }), built(i), "instance {i}");
    }
    assert_eq!(counts[0] + counts[1] + counts[2], 58);
    assert!(counts[0] >= 50);
    // Analytical lights: 3-reach §6.3 says all 58 carry 0xFFBEEF00, but the
    // kit tag stores 0xFFBEEF00 on 51 and 0 (no analytical light, 1-reach
    // §3.6) on 7 (read with blam-tag-shell). The records must carry what is
    // stored: sky 0 or none, and both occur.
    let mut seen: BTreeMap<i32, usize> = BTreeMap::new();
    for (_, x) in &shared.lighting.instances {
        *seen.entry(*x).or_default() += 1;
    }
    eprintln!("forge_halo_shared analytical light indices {seen:?}");
    assert!(seen.keys().all(|&x| x == 0 || x == SKY_ANALYTICAL_LIGHT));
    assert_eq!(seen.get(&SKY_ANALYTICAL_LIGHT).copied(), Some(51));
    assert_eq!(a.direction_lut.len(), 92);

    // The packed probes face their vertices' world normals; the LUT read
    // the other way round does not.
    let lut = &a.direction_lut;
    let wrong: Vec<[f32; 3]> = lut.iter().map(|d| [d[2], d[1], d[0]]).collect();
    let (mut right_dots, mut wrong_dots) = (Vec::new(), Vec::new());
    let sbsp = &shared_level.structure;
    for (i, (l, _)) in shared.lighting.instances.iter().enumerate() {
        let ReachInstanceLighting::PerVertex { block, .. } = *l else { continue };
        let Some(buffer) = shared.lighting.per_vertex[usize::from(block)].as_ref() else { continue };
        let inst = &sbsp.instances[i];
        let Some(mesh) = inst.definition.and_then(|d| sbsp.definitions[usize::from(d)].mesh).and_then(|m| shared_level.geometry.meshes.get(usize::from(m))) else { continue };
        let m = &inst.transform;
        for (j, v) in mesh.vertices.iter().enumerate() {
            let Some(bytes) = fetch_per_vertex_bytes(&buffer.bytes, j) else { continue };
            if j >= buffer.probes {
                continue;
            }
            let n = normalize([0, 1, 2].map(|k| {
                let (f, l, u) = ([m.forward.i, m.forward.j, m.forward.k], [m.left.i, m.left.j, m.left.k], [m.up.i, m.up.j, m.up.k]);
                v.normal.i * f[k] + v.normal.j * l[k] + v.normal.k * u[k]
            }));
            let t = decompress_per_vertex(bytes, lut, buffer.hdr_scale);
            let w = decompress_per_vertex(bytes, &wrong, buffer.hdr_scale);
            right_dots.push(dot([t[0][0], t[0][1], t[0][2]], n));
            wrong_dots.push(dot([w[0][0], w[0][1], w[0][2]], n));
        }
    }
    let (r, w) = (mean(&right_dots), mean(&wrong_dots));
    eprintln!("forge_halo_shared per-vertex: {} vertices, mean dot(dir, N) {r:.3}; LUT words (1,2,3) {w:.3}", right_dots.len());
    assert!(right_dots.len() > 1000);
    assert!(r > 0.6 && r > w + 0.3);

    // The per-pixel cluster's texels face its vertices' normals; flipped in
    // v they land elsewhere.
    let sampling = reach_sampling_load(&mut kit, &level);
    let bs = sampling.bsp(shared.index).expect("sampling of forge_halo_shared");
    if let (Some(d), Some(n)) = (bs.direction.as_ref(), bs.intensity.as_ref()) {
        let terms = |uv: [f32; 2]| -> Option<VmfTerms> {
            let tex = [n.texel_at(0, uv, false)?, n.texel_at(1, uv, false)?, n.texel_at(2, uv, false)?];
            Some(decode_dual_vmf_texel(d.texel_at(0, uv, false)?, tex, bs.scale))
        };
        let (mut right, mut flipped) = (Vec::new(), Vec::new());
        for c in &sbsp.clusters {
            let Some(mesh) = c.mesh.and_then(|m| shared_level.geometry.meshes.get(usize::from(m))) else { continue };
            if mesh.parts.iter().all(|p| p.part_flags.per_vertex_lightmap_part) {
                continue;
            }
            for v in &mesh.vertices {
                let nrm = normalize([v.normal.i, v.normal.j, v.normal.k]);
                let uv = [v.lightmap_texcoord.x, v.lightmap_texcoord.y];
                if let (Some(t), Some(f)) = (terms(uv), terms([uv[0], 1.0 - uv[1]])) {
                    right.push(dot([t[0][0], t[0][1], t[0][2]], nrm));
                    flipped.push(dot([f[0][0], f[0][1], f[0][2]], nrm));
                }
            }
        }
        let (r, f) = (mean(&right), mean(&flipped));
        eprintln!("forge_halo_shared per-pixel: {} vertices, mean dot(dir, N) {r:.3}; v flipped {f:.3}", right.len());
        assert!(right.len() > 1000);
        assert!(r > 0.8 && r > f + 0.3);
    } else {
        panic!("forge_halo_shared per-pixel bitmaps did not decode: {:?}", sampling.warnings);
    }

    // One fog palette entry: entry 0 alone (1-reach §5.1).
    if a.atmosphere.globals.is_some() && a.atmosphere.palette.len() == 1 {
        let (weights, _, constants) = a.atmosphere.sample(Some(-1), RealPoint3d { x: 0.0, y: 0.0, z: 0.0 }).expect("fog sample");
        eprintln!("forge_halo fog weights {weights:?}, type {}, vectors {:?}", constants.fog_type, constants.vectors);
        assert_eq!(weights, vec![(0, 1.0)]);
    }

    // Water: one record per triangle of each water part.
    for (b, lb) in a.bsps.iter().zip(&level.bsps) {
        for w in &b.water {
            let part = &lb.geometry.meshes[w.mesh].parts[w.part];
            assert_eq!(w.triangles.len() * 3, part.index_count as usize, "bsp {} mesh {} part {}", b.index, w.mesh, w.part);
            assert_eq!(w.base_texcoords.len(), w.triangles.len());
        }
    }
}

#[test]
fn m35_080_lights_take_their_flares() {
    let Some(mut kit) = kit() else { return };
    let t = kit.read_tag("scenario_structure_lighting_info", M35_080_STLI).expect("m35_080 stli");
    let info = structure_lighting_info_read(t.root(), false);
    let flares = info.instances.iter().filter(|i| i.lens_flare_reference.is_some()).count();
    let flagged = info.instances.iter().filter(|i| i.flags.has_lens_flare).count();
    // As stored: flags 0x2 on every instance (`version 1 instances`).
    let stored = t
        .root()
        .field("generic light instances")
        .and_then(|f| f.as_block())
        .map(|b| b.iter().filter(|e| e.read_flag_names("screen space specular").unwrap_or_default().iter().any(|(_, n)| n == "has lens flare")).count())
        .unwrap_or(0);
    eprintln!("m35_080: {} instances, {flares} with a flare, {flagged} flagged after the postprocess, {stored} as stored", info.instances.len());
    assert_eq!(info.instances.len(), 35);
    assert_eq!(flares, 19);
    assert_eq!(flagged, 19);
    assert_eq!(stored, 0);
}

/// Spearman's rank correlation.
fn spearman(a: &[f32], b: &[f32]) -> f32 {
    let rank = |v: &[f32]| {
        let mut idx: Vec<usize> = (0..v.len()).collect();
        idx.sort_by(|&x, &y| v[x].total_cmp(&v[y]));
        let mut r = vec![0.0f32; v.len()];
        for (k, &i) in idx.iter().enumerate() {
            r[i] = k as f32;
        }
        r
    };
    let (ra, rb) = (rank(a), rank(b));
    let n = a.len() as f32;
    let (ma, mb) = (mean(&ra), mean(&rb));
    let cov: f32 = ra.iter().zip(&rb).map(|(x, y)| (x - ma) * (y - mb)).sum();
    let va: f32 = ra.iter().map(|x| (x - ma) * (x - ma)).sum();
    let vb: f32 = rb.iter().map(|y| (y - mb) * (y - mb)).sum();
    if va * vb <= 0.0 || n < 2.0 { 0.0 } else { cov / (va * vb).sqrt() }
}

fn brightness(t: &VmfTerms) -> f32 {
    t[1][0] + t[1][1] + t[1][2] + t[3][0] + t[3][1] + t[3][2]
}

#[test]
fn m35_assembles() {
    let Some(mut kit) = kit() else { return };
    let level = load(&mut kit, M35);
    let a = reach_level_assembly(&level, &mut kit);
    print("m35", &level, &a);

    // An image is never used by two scenario cubemaps in one BSP.
    for b in &a.bsps {
        let images: Vec<u16> = b.cubemaps.images.iter().flatten().copied().collect();
        let distinct: HashSet<u16> = images.iter().copied().collect();
        assert_eq!(images.len(), distinct.len(), "bsp {}", b.index);
    }

    // Decorators: every instance inside its block's sphere; against the
    // next block's bounds most are not.
    let (mut inside, mut total, mut compared, mut elsewhere) = (0usize, 0usize, 0usize, 0usize);
    for d in &a.decorators.bsps {
        let mut counted = 0usize;
        for blocks in &d.clusters {
            for (bi, block) in blocks.iter().enumerate() {
                counted += usize::from(block.count);
                let buffer = &d.buffers[usize::from(block.buffer)];
                let other = blocks.get((bi + 1) % blocks.len()).filter(|_| blocks.len() > 1);
                for k in 0..usize::from(block.count) {
                    let at = block.byte_offset as usize + 16 * k;
                    let packed = u32::from_le_bytes([buffer[at], buffer[at + 1], buffer[at + 2], buffer[at + 3]]);
                    let t = unpack_uhend3n(packed);
                    let decode = |min: [f32; 3], size: [f32; 3]| [0, 1, 2].map(|c| min[c] + size[c] * t[c]);
                    let dist = |p: [f32; 3], c: [f32; 3]| dot([p[0] - c[0], p[1] - c[1], p[2] - c[2]], [p[0] - c[0], p[1] - c[1], p[2] - c[2]]).sqrt();
                    total += 1;
                    // The 11/11/10-bit position is within a cell of the
                    // placement: size/1023 at most.
                    let tolerance = 1e-2 + block.bounds_size.iter().fold(0.0f32, |m, &s| m.max(s)) / 1000.0;
                    if dist(decode(block.bounds_min, block.bounds_size), block.center) <= block.radius + tolerance {
                        inside += 1;
                    }
                    if let Some(o) = other {
                        compared += 1;
                        if dist(decode(o.bounds_min, o.bounds_size), block.center) > block.radius + 1e-2 {
                            elsewhere += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(counted, d.placed, "bsp {}", d.bsp);
    }
    eprintln!("m35 decorators: {inside} of {total} decode inside their block's sphere; {elsewhere} of {compared} fall outside it against the next block's bounds");
    assert_eq!(inside, total);
    if compared > 0 {
        assert!(elsewhere * 2 > compared);
    }

    // Ray light ranks probed scenery as their stored probes do.
    let mappings = level_sampling_load(&mut kit, &level, SamplingOptions { albedo: false });
    let sampling = reach_sampling_load(&mut kit, &level);
    let (mut rays, mut stored) = (Vec::new(), Vec::new());
    for o in &level.objects {
        let p = &level.scenario.placements[o.placement as usize];
        if p.kind != ObjectType::Scenery {
            continue;
        }
        let Some((probe, _)) = level
            .bsps
            .iter()
            .filter(|b| o.bsps.contains(b.index))
            .filter_map(|b| b.lightmap.as_ref())
            .find_map(|lm| lm.scenery_probes.iter().find(|s| s.unique_id as u32 == p.unique_id).and_then(|s| s.probe.as_ref()).and_then(reach_probe))
        else {
            continue;
        };
        let up = euler_basis(p.rotation)[2];
        let radius = p.bounds.map_or(0.0, |(_, r)| r * p.scale_or_one());
        for (offset, v) in reach_object_rays(p.kind, &ReachDefinitionLighting::default(), up, radius, false) {
            let start = RealPoint3d { x: p.position.x + offset[0], y: p.position.y + offset[1], z: p.position.z + offset[2] };
            if let (ReachSampleOutcome::Success, Some(s)) = reach_sample(&level, &mappings, &sampling, start, RealVector3d { i: v[0], j: v[1], k: v[2] }) {
                rays.push(brightness(&s.terms));
                stored.push(brightness(&probe));
                break;
            }
        }
    }
    let rho = spearman(&rays, &stored);
    let mut shuffled = stored.clone();
    shuffled.rotate_left(stored.len() / 2);
    let rho_shuffled = spearman(&rays, &shuffled);
    eprintln!("m35 probed scenery with a ray sample: {}; rank correlation {rho:.3}, shuffled {rho_shuffled:.3}", rays.len());
    if rays.len() >= 10 {
        assert!(rho >= 0.5 && rho >= rho_shuffled + 0.3);
    }
}

/// R-DECO diagnostic: forge_halo's decorator light bytes as the shader reads
/// them (`rgb/255 · 2^(a/4 − 31.75)`) and the sun byte, per set.
#[test]
#[ignore]
fn forge_halo_decorator_light_census() {
    let Some(mut kit) = kit() else { return };
    let level = load(&mut kit, FORGE_HALO);
    let a = reach_level_assembly(&level, &mut kit);
    print("forge_halo", &level, &a);
    for (i, d) in a.decorators.definitions.iter().enumerate() {
        if let Some(d) = d {
            eprintln!("set {i}: shader {} flags {} max lod {} lods {:?} cull {} base {:?} lod models {:?} texture {:?} contrast {:?} wave {:?} translucency {:?}", d.render_shader, d.render_flags, d.max_valid_lod, d.lods, d.cull_block_size, d.render_model.as_ref().map(|r| r.path.clone()), d.lod_models.iter().map(|m| m.as_ref().map(|r| r.path.clone())).collect::<Vec<_>>(), d.texture.as_ref().map(|r| r.path.clone()), d.contrast, d.wave_flow, d.translucency_constant());
        }
    }
    for d in &a.decorators.bsps {
        for (si, buffer) in d.buffers.iter().enumerate() {
            let n = buffer.len() / 16;
            let mut lum = Vec::new();
            let mut sun = Vec::new();
            let mut exps = Vec::new();
            for k in 0..n {
                let b = &buffer[16 * k..16 * k + 16];
                let e = 2f32.powf(f32::from(b[15]) / 4.0 - 31.75);
                lum.push([b[12], b[13], b[14]].map(|c| f32::from(c) / 255.0 * e));
                sun.push(b[4]);
                exps.push(b[15]);
            }
            lum.sort_by(|x, y| x[1].partial_cmp(&y[1]).unwrap());
            let pick = |q: f32| lum.get(((lum.len() as f32 - 1.0) * q) as usize).copied();
            sun.sort();
            exps.sort();
            eprintln!(
                "bsp {} set {} (scenario {}): {n} instances; light p10 {:?} p50 {:?} p90 {:?}; sun p10 {:?} p50 {:?} p90 {:?}; exp p50 {:?}; first {:?}",
                d.bsp,
                si,
                d.sets.get(si).copied().unwrap_or(usize::MAX),
                pick(0.1),
                pick(0.5),
                pick(0.9),
                sun.get(n / 10),
                sun.get(n / 2),
                sun.get(n * 9 / 10),
                exps.get(n / 2),
                buffer.get(0..16)
            );
        }
    }
}

/// forge_halo's decorators light from the ground under them: the
/// placements' rays meet the structure and read its lightmap, as
/// `light_placement` does (the surface-to-triangle mappings unpacked from
/// Reach's dword); under 1% fall back to the sky. The control: every
/// placement lit by the sky (the old reading, which found no triangle) is
/// about four times brighter at the median than the ground's light.
#[test]
fn forge_halo_decorators_light_from_the_ground() {
    let Some(mut kit) = kit() else { return };
    let level = load(&mut kit, FORGE_HALO);
    let a = reach_level_assembly(&level, &mut kit);
    let (placed, from_sky): (usize, usize) = a.decorators.bsps.iter().fold((0, 0), |(p, s), d| (p + d.lit, s + d.lit_from_sky));
    eprintln!("forge_halo decorators: {placed} lit, {from_sky} from the sky");
    assert!(placed > 100_000);
    assert!(from_sky * 100 < placed, "{from_sky} of {placed} fell back to the sky");
    // The control: the sky's light at normal up against the placements'.
    let d = &a.decorators.bsps[0];
    let mut green: Vec<f32> = d.buffers.iter().flat_map(|b| b.chunks(16).map(|x| f32::from(x[13]) / 255.0 * 2f32.powf(f32::from(x[15]) / 4.0 - 31.75)).collect::<Vec<_>>()).collect();
    green.sort_by(f32::total_cmp);
    let median = green[green.len() / 2];
    eprintln!("median decoded green light {median}");
    assert!(median < 0.6, "the ground's light, not the sky's (about 1.1 at the median when every placement took the sky)");
}

/// The Reach sampler reads the hit material's albedo, which the decorators'
/// light takes as their ground colour (`light_placement`, X `0x82797D00`):
/// downward rays from forge_halo's decorator placements find a non-zero
/// albedo on the terrain. The control: the same rays with the sampling
/// loaded without albedo give zero, the colour the bake used to stand in
/// with 0.3 grey.
#[test]
fn forge_halo_decorator_rays_read_the_ground_albedo() {
    use blam_sim::decorators::decorator_bake_reach::reach_decorator_inputs_load;
    let Some(mut kit) = kit() else { return };
    let level = load(&mut kit, FORGE_HALO);
    let with = level_sampling_load(&mut kit, &level, SamplingOptions { albedo: true });
    let without = level_sampling_load(&mut kit, &level, SamplingOptions { albedo: false });
    let sampling = reach_sampling_load(&mut kit, &level);
    let inputs = reach_decorator_inputs_load(&mut kit, &level);
    let (mut hits, mut coloured, mut control) = (0usize, 0usize, 0usize);
    let mut sum = [0.0f32; 3];
    let tinted = inputs.sets.iter().flat_map(|s| &s.placements).filter(|p| p.ground_tint > 0).count();
    for set in &inputs.sets {
        for p in set.placements.iter().step_by(97).take(60) {
            let start = RealPoint3d { x: p.position.x, y: p.position.y, z: p.position.z + 0.5 };
            let down = RealVector3d { i: 0.0, j: 0.0, k: -3.0 };
            if let (ReachSampleOutcome::Success, Some(s)) = reach_sample(&level, &with, &sampling, start, down) {
                hits += 1;
                if s.albedo.iter().any(|&c| c > 0.0) {
                    coloured += 1;
                    (0..3).for_each(|k| sum[k] += s.albedo[k]);
                }
            }
            if let (ReachSampleOutcome::Success, Some(s)) = reach_sample(&level, &without, &sampling, start, down) {
                control += usize::from(s.albedo.iter().any(|&c| c > 0.0));
            }
        }
    }
    let mean = sum.map(|c| c / coloured.max(1) as f32);
    eprintln!("forge_halo: {hits} ground hits, {coloured} with an albedo (mean {mean:?}); {tinted} placements carry a ground tint; control {control}");
    assert!(hits > 100 && coloured * 10 > hits * 9, "{coloured} of {hits}");
    assert_eq!(control, 0, "no albedo loaded, none read");
}

/// R-DECO diagnostic: m10's far rocks (BSP 0 instances 294, 279): their
/// imposter transition, group and fades from the user's cameras.
#[test]
#[ignore]
fn m10_far_rocks_census() {
    use blam_sim::structures::structure_instance_imposters_reach::{group_draws_as_imposter, imposter_alpha, instance_imposters_load};
    use blam_sim::visibility::visibility_collection::instance_fade_by_distance;
    let Some(mut kit) = kit() else { return };
    let level = load(&mut kit, "levels\\solo\\m10\\m10");
    let found = instance_imposters_load(&mut kit, &level);
    let cams = [[171.54f32, 71.80, -0.24], [187.70, 52.00, -2.20], [198.40, 39.10, -3.40], [204.35, 34.03, -3.44]];
    for b in &level.bsps {
        eprintln!("bsp {} instances {}", b.index, b.structure.instances.len());
    }
    let loaded = level.bsps.iter().find(|b| b.index == 0).unwrap();
    let built = found.bsp(0).map(|b| &b.build);
    // Every BSP instance within 8° of the first camera's view towards the rocks.
    let dir = { let d = [2306.0f32 - 171.54, -3723.0 - 71.80, 145.0 + 0.24]; let l = (d[0]*d[0]+d[1]*d[1]+d[2]*d[2]).sqrt(); [d[0]/l, d[1]/l, d[2]/l] };
    let mut picked = Vec::new();
    for b in &level.bsps {
        for (i, info) in b.structure.instances.iter().enumerate() {
            let c = info.world_sphere_center;
            let v = [c.x - cams[0][0], c.y - cams[0][1], c.z - cams[0][2]];
            let l = (v[0]*v[0]+v[1]*v[1]+v[2]*v[2]).sqrt();
            let cos = (v[0]*dir[0]+v[1]*dir[1]+v[2]*dir[2]) / l;
            if b.index == 0 && (i == 0 || info.name.contains("rock") || info.name.contains("float") || (cos > 0.97)) {
                picked.push((b.index, i));
                eprintln!("near: bsp {} inst {i} {:?} r {:.1} d {:.0} transition {} policy {:?} center {:?} pos {:?} scale {}", b.index, info.name, info.world_sphere_radius, l, info.imposter_transition_distance, found.bsp(b.index).and_then(|x| x.build.policies.get(i).copied().flatten()), c, info.transform.position, info.transform.scale);
            }
        }
    }
    let _ = picked;
    for b in &found.bsps {
        for imp in &b.build.imposters {
            let c = imp.world_center;
            let v = [c[0] - cams[0][0], c[1] - cams[0][1], c[2] - cams[0][2]];
            let l = (v[0]*v[0]+v[1]*v[1]+v[2]*v[2]).sqrt();
            let cos = (v[0]*dir[0]+v[1]*dir[1]+v[2]*dir[2]) / l;
            if cos > 0.9 {
                let g = b.build.groups.get(usize::from(imp.group));
                let info = level.bsps.iter().find(|x| x.index == b.bsp).and_then(|x| x.structure.instances.get(usize::from(imp.instance)));
                let fades: Vec<String> = cams.iter().map(|c| {
                    let d = ((c[0] - imp.world_center[0]).powi(2) + (c[1] - imp.world_center[1]).powi(2) + (c[2] - imp.world_center[2]).powi(2)).sqrt();
                    format!("d {d:.0} inst {:.2} imp {:.2} whole {:?}", instance_fade_by_distance(d, imp.transition_distance, 1.0), imposter_alpha(imp, g, *c, 1.0), g.map(|g| group_draws_as_imposter(g, *c, 1.0)))
                }).collect();
                let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
                for v in &imp.vertices { for k in 0..3 { lo[k] = lo[k].min(v.position[k]); hi[k] = hi[k].max(v.position[k]); } }
                eprintln!("  verts {} bbox {lo:?}..{hi:?} center {:?}", imp.vertices.len(), imp.world_center);
                eprintln!("imposter: bsp {} inst {} {:?} kind {:?} policy {} transition {:.0} r {:.0} group {} max {:?} centrifugal {:?} sphere {:?}: {fades:?}", b.bsp, imp.instance, info.map(|i| i.name.clone()), imp.kind, imp.policy, imp.transition_distance, imp.world_radius, imp.group, g.map(|g| g.maximum_imposter_distance), g.map(|g| g.minimum_centrifugal_distance), info.map(|i| i.world_sphere_center));
            }
        }
    }
    for &i in &[294usize, 279] {
        let info = &loaded.structure.instances[i];
        let td = built.and_then(|b| b.transition_distances.get(i).copied().flatten());
        let pol = built.and_then(|b| b.policies.get(i).copied().flatten());
        eprintln!("instance {i}: stored transition {} build {td:?} policy {pol:?} info {:?}", info.imposter_transition_distance, info);
        if let Some(b) = built {
            for imp in b.imposters.iter().filter(|m| usize::from(m.instance) == i) {
                let g = b.groups.get(usize::from(imp.group));
                eprintln!("  imposter kind {:?} group {} transition {} center {:?} r {} group max {:?} centrifugal {:?}", imp.kind, imp.group, imp.transition_distance, imp.world_center, imp.world_radius, g.map(|g| g.maximum_imposter_distance), g.map(|g| g.minimum_centrifugal_distance));
                for c in &cams {
                    let d = ((c[0] - imp.world_center[0]).powi(2) + (c[1] - imp.world_center[1]).powi(2) + (c[2] - imp.world_center[2]).powi(2)).sqrt();
                    eprintln!("    cam {c:?}: d {d:.1} inst fade {:.3} imposter {:.3} group whole {:?}", instance_fade_by_distance(d, td.unwrap_or(info.imposter_transition_distance), 1.0), imposter_alpha(imp, g, *c, 1.0), g.map(|g| group_draws_as_imposter(g, *c, 1.0)));
                }
            }
        }
    }
}
