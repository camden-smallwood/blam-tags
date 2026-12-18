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

use blam_tags::math::real_math::{dot, unit_or_unchanged};
use std::collections::{BTreeMap, HashSet};

use blam_sim::cubemaps::cubemap_reach::{cubemap_position_checksum, registration_point};
use blam_tags::math::unit_vector_quantization::unpack_uhend3n;
use blam_sim::geometry::geometry_sampling::{SamplingOptions, level_sampling_load};
use blam_sim::geometry::geometry_sampling_reach::{ReachSampleOutcome, reach_sample, reach_sampling_load};
use blam_sim::objects::object_placement::{CreationOptions, ObjectType};
use blam_tags::math::matrix_math::euler_basis;
use blam_sim::render::render_objects_static_lighting_reach::{ReachDefinitionLighting, reach_object_rays};
use blam_sim::scenario::scenario_level_assembly_reach::{ReachLevelAssembly, reach_level_assembly};
use blam_sim::scenario::scenario_lightmap_reach::{ReachInstanceLighting, SKY_ANALYTICAL_LIGHT, VmfTerms, decode_dual_vmf_texel, decompress_per_vertex, fetch_per_vertex_bytes, reach_probe};
use blam_sim::scenario::scenario_zone_state::{Level, level_load};
use blam_sim::structures::structure_lighting_info_reach::structure_lighting_info_read;
use blam_sim::tag_files::BackendTags;
use blam_tags::game::GameId;
use blam_tags::math::{RealPoint3d, RealVector3d};
use blam_tags::test_kits::{definitions_root, kit_tags};

const FORGE_HALO: &str = "levels\\multi\\forge_halo\\forge_halo";
const M35: &str = "levels\\solo\\m35\\m35";
const BONEYARD: &str = "levels\\multi\\70_boneyard\\70_boneyard";
const M35_080_STLI: &str = "levels\\solo\\m35\\m35_080";

fn kit() -> Option<BackendTags> {
    let tags = kit_tags("BLAM_TEST_HREK")?;
    Some(BackendTags::kit_folder(GameId::HaloReach, tags, definitions_root()))
}

fn load(kit: &mut BackendTags, path: &str) -> Level {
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


fn mean(v: &[f32]) -> f32 {
    if v.is_empty() { 0.0 } else { v.iter().sum::<f32>() / v.len() as f32 }
}

#[test]
fn forge_halo_assembles() {
    let Some(mut kit) = kit() else { return };
    let level = load(&mut kit, FORGE_HALO);
    let a = reach_level_assembly(&level, &kit);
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
        let t = kit.read_reference(bitmap).expect("cubemap bitmap");
        let regs: HashSet<(i16, i16)> = t
            .root()
            .field("bitmaps")
            .and_then(|f| f.as_block())
            .map(|b| {
                b.iter()
                    .filter_map(|e| match e.field("registration point").and_then(|f| f.value()) {
                        Some(blam_tags::tag_files::tag_fields::TagFieldData::Point2d(q)) => Some((q.x, q.y)),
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
            let n = unit_or_unchanged([0, 1, 2].map(|k| {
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
    let sampling = reach_sampling_load(&kit, &level);
    let bs = sampling.bsp(shared.index).expect("sampling of forge_halo_shared");
    if let (Some(d), Some(n)) = (bs.direction.as_ref(), bs.intensity.as_ref()) {
        let terms = |uv: [f32; 2]| -> Option<VmfTerms> {
            let tex = [n.texel_at(0, uv, false)?, n.texel_at(1, uv, false)?, n.texel_at(2, uv, false)?];
            Some(decode_dual_vmf_texel(d.texel_at(0, uv, false)?, tex, bs.scale))
        };
        let (mut right, mut flipped) = (Vec::new(), Vec::new());
        for c in &sbsp.clusters {
            let Some(mesh) = c.mesh.and_then(|m| shared_level.geometry.meshes.get(usize::from(m))) else { continue };
            if mesh.parts.iter().all(|p| p.flags.per_vertex_lightmap_part) {
                continue;
            }
            for v in &mesh.vertices {
                let nrm = unit_or_unchanged([v.normal.i, v.normal.j, v.normal.k]);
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
    let Some(kit) = kit() else { return };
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

/// m10's lamps put their flares where the game does (reach_tag_test):
/// `sub_140D61250` creates a lighting-info light's flare at the light's
/// origin (datum `+124`, set from the instance's `origin` by
/// `sub_140D608F0`), moved for a spot (definition `type` 1) along the
/// light's forward (datum `+164`, the instance's −`up`,
/// `lights_add_max_light_in_lighting_info` 0x140D620E0) by the definition's
/// `+0x24`, `near attenuation bounds` lower, whatever `use near attenuation`
/// says; the definition postprocess (0x1402A6920, not for the editor) has
/// scaled both attenuation bounds by 0.01 (centimetres) at load. So the farm
/// lamps' 7.83 as stored (`m10_030` definition 37) moves their flares 0.078
/// wu, not 7.8: every m10 flare sits within a tenth of a unit of its lamp.
#[test]
fn m10_lamp_flares_sit_at_their_lamps() {
    use blam_sim::structures::structure_lighting_info_reach::{GenericLightType, lights_add_max_light_in_lighting_info};
    let Some(kit) = kit() else { return };
    let t = kit.read_tag("scenario_structure_lighting_info", "levels\\solo\\m10\\m10_030").expect("m10_030 stli");
    let raw = t.root().field("generic light definitions").and_then(|f| f.as_block()).and_then(|b| b.iter().nth(37)).map(|e| e.read_real_bounds("near attenuation bounds")).expect("definition 37");
    let info = structure_lighting_info_read(t.root(), false);
    eprintln!("m10_030 definition 37: near attenuation lower {} as stored, {} loaded", raw.lower, info.definitions[37].near_attenuation_bounds.lower);
    assert!((raw.lower - 7.828_56).abs() < 1e-3, "control: the stored bound is the 7.83 the tag shows");
    assert!((info.definitions[37].near_attenuation_bounds.lower - raw.lower * 0.01).abs() < 1e-6, "loaded in world units (×0.01)");
    let mut spots = 0;
    for bsp in ["000", "009", "020", "030", "040", "050", "070", "080", "085"] {
        let Ok(t) = kit.read_tag("scenario_structure_lighting_info", &format!("levels\\solo\\m10\\m10_{bsp}")) else { continue };
        let info = structure_lighting_info_read(t.root(), false);
        for l in lights_add_max_light_in_lighting_info(0, &info).iter().filter(|l| l.lens_flare.is_some()) {
            let i = &info.instances[l.instance as usize];
            let d = &info.definitions[i.definition_index as usize];
            let near = if d.light_type == GenericLightType::Spot { d.near_attenuation_bounds.lower } else { 0.0 };
            spots += usize::from(d.light_type == GenericLightType::Spot);
            let (o, f, at) = (l.origin, l.forward, l.lens_flare_position);
            let want = [o.x + f.i * near, o.y + f.j * near, o.z + f.k * near];
            let off = ((at.x - o.x).powi(2) + (at.y - o.y).powi(2) + (at.z - o.z).powi(2)).sqrt();
            if ((o.x - 149.05).powi(2) + (o.y - 56.43).powi(2) + (o.z - 2.63).powi(2)).sqrt() < 40.0 {
                eprintln!("  m10_{bsp} light {} (definition {}, {:?}, near {near}): origin ({:.2}, {:.2}, {:.2}) forward ({:.2}, {:.2}, {:.2}), flare {off:.3} wu along it, {}", l.instance, i.definition_index, d.light_type, o.x, o.y, o.z, f.i, f.j, f.k, l.lens_flare.as_ref().map_or("", |r| r.path.as_str()));
            }
            assert!((at.x - want[0]).abs() < 1e-4 && (at.y - want[1]).abs() < 1e-4 && (at.z - want[2]).abs() < 1e-4, "m10_{bsp} light {}: {at:?}, want {want:?}", l.instance);
            assert!(off < 0.1, "m10_{bsp} light {}: the flare {off} wu from its lamp", l.instance);
        }
    }
    assert!(spots > 0, "control: some m10 flares ride spots");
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
    let a = reach_level_assembly(&level, &kit);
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
                    use blam_tags::math::real_math::distance as dist;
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

    // Stored scenery probes are checked by
    // `boneyard_probed_scenery_take_their_stored_probe`: m35's
    // zone set 0 BSPs store no scenery probes (`scenery probes` is empty in
    // m35_000, m35_050 and m35_001), so the check never ran here.
}

/// R-DECO diagnostic: forge_halo's decorator light bytes as the shader reads
/// them (`rgb/255 · 2^(a/4 − 31.75)`) and the sun byte, per set.
#[test]
#[ignore]
fn forge_halo_decorator_light_census() {
    let Some(mut kit) = kit() else { return };
    let level = load(&mut kit, FORGE_HALO);
    let a = reach_level_assembly(&level, &kit);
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
    let a = reach_level_assembly(&level, &kit);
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
    let with = level_sampling_load(&kit, &level, SamplingOptions { albedo: true });
    let without = level_sampling_load(&kit, &level, SamplingOptions { albedo: false });
    let sampling = reach_sampling_load(&kit, &level);
    let inputs = reach_decorator_inputs_load(&kit, &level);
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
    let found = instance_imposters_load(&kit, &level);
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

/// DECO-FIX identity gate for the speed work on forge_halo: the instance
/// broad phase ([`InstancedGeometry::test_vector`]) answers every ray as the
/// scan of every instance does, bit for bit (instance, surface, t, point,
/// normal), over 40,000 rays from the decorator placements in ten
/// directions and across the BSP; and the decorator bake on one thread and
/// on all of them writes the same bytes. Control: the rays do hit instances
/// (else the first half proves nothing).
#[test]
fn forge_halo_decorator_speed_work_changes_no_result() {
    use blam_sim::decorators::decorator_bake_reach::{ReachDecoratorLighting, reach_decorator_bake_threads, reach_decorator_inputs_load};
    use blam_sim::physics::collision_bsp::CollisionTestFlags;
    let Some(mut kit) = kit() else { return };
    let level = load(&mut kit, FORGE_HALO);
    let inputs = reach_decorator_inputs_load(&kit, &level);
    let flags = CollisionTestFlags::new(CollisionTestFlags::FRONT_FACING | CollisionTestFlags::IGNORE_INVISIBLE);
    let dirs: [[f32; 3]; 10] = [[0.0, 0.0, -3.0], [0.0, 0.0, 3.0], [3.0, 0.0, 0.0], [-3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, -3.0, 0.0], [2.0, 2.0, -1.0], [-40.0, 7.0, -2.0], [9.0, -60.0, 1.0], [0.3, 0.2, -90.0]];
    let (mut rays, mut instance_hits) = (0usize, 0usize);
    for b in level.bsps.iter().filter_map(|b| level.collision.bsp(b.index)) {
        for p in inputs.sets.iter().flat_map(|s| s.placements.iter().step_by(31)).take(4000) {
            for d in dirs {
                let start = RealPoint3d { x: p.position.x, y: p.position.y, z: p.position.z + 0.5 };
                let v = RealVector3d { i: d[0], j: d[1], k: d[2] };
                for max_t in [1.0f32, 0.37] {
                    let fast = b.instances.test_vector(start, v, max_t, flags);
                    let scan = b.instances.test_vector_scan(start, v, max_t, flags);
                    let key = |h: Option<blam_sim::physics::collision_instanced_geometry::InstanceHit>| {
                        h.map(|h| (h.instance, h.local.surface, h.local.t.to_bits(), [h.point.x, h.point.y, h.point.z, h.normal.i, h.normal.j, h.normal.k].map(f32::to_bits)))
                    };
                    assert_eq!(key(fast), key(scan), "bsp {} ray from {start:?} along {d:?} to {max_t}", b.index);
                    rays += 1;
                    instance_hits += usize::from(scan.is_some());
                }
            }
        }
    }
    eprintln!("forge_halo: {rays} rays agree, {instance_hits} hit an instance");
    assert!(instance_hits > 500, "the rays reach instances ({instance_hits})");
    let mappings = level_sampling_load(&kit, &level, SamplingOptions::default());
    let sampling = reach_sampling_load(&kit, &level);
    let lighting = ReachDecoratorLighting { mappings: &mappings, sampling: &sampling, light: true };
    let many = reach_decorator_bake_threads(&level, &inputs, Some(&lighting), 0);
    let one = reach_decorator_bake_threads(&level, &inputs, Some(&lighting), 1);
    let bytes = |d: &blam_sim::decorators::decorator_bake_reach::ReachDecorators| d.bsps.iter().map(|b| (b.buffers.clone(), b.lit, b.lit_from_sky)).collect::<Vec<_>>();
    assert_eq!(bytes(&many), bytes(&one), "one thread and many light the same bytes");
    assert!(many.bsps.iter().map(|b| b.lit).sum::<usize>() > 100_000);
}

/// DECO-FIX: forge_halo with `light_decorators` off takes the game's unlit
/// path (Sapien `0x140B1A8C0`): each colour decodes to `(tint·(1−g) +
/// 0.3·g) × sky 0's ambient` (`0x140B7A350`) within the encoding's quarter
/// stop, and the sun byte is the sky's `a[11]·255`. Control: the bytes the
/// bake used to leave (the gamma tint and ground bytes read as RGBE) are
/// not those colours.
#[test]
fn forge_halo_unlit_decorators_take_the_sky_ambient() {
    use blam_sim::decorators::decorator_bake_reach::{ReachDecoratorLighting, reach_decorator_bake, reach_decorator_inputs_load, tint_byte};
    let Some(mut kit) = kit() else { return };
    let level = load(&mut kit, FORGE_HALO);
    let inputs = reach_decorator_inputs_load(&kit, &level);
    let mappings = level_sampling_load(&kit, &level, SamplingOptions { albedo: false });
    let sampling = reach_sampling_load(&kit, &level);
    let sky = sampling.skies.first().copied().expect("forge_halo has a sky");
    let t = sky.dual_vmf.expect("its default dual vMF");
    let sun = sky.sun.map_or([0.0; 3], |s| s.1);
    let ambient = [0, 1, 2].map(|c| ((t[1][3] * t[1][c] + t[3][c]) + t[2][3] * t[2][3] * sun[c]) * 0.318_309_87);
    let lighting = ReachDecoratorLighting { mappings: &mappings, sampling: &sampling, light: false };
    let d = reach_decorator_bake(&level, &inputs, Some(&lighting));
    let decode = |b: &[u8]| [0, 1, 2].map(|c| f32::from(b[12 + c]) / 255.0 * 2f32.powf(f32::from(b[15]) / 4.0 - 31.75));
    let (mut n, mut matched, mut worst, mut control) = (0usize, 0usize, 0.0f32, f32::MAX);
    for (bsp, b) in d.bsps.iter().enumerate() {
        for (k, buffer) in b.buffers.iter().enumerate() {
            let set = &inputs.sets[b.sets[k]];
            // Placement order is lost in the blocks: each instance is
            // checked against the nearest colour any of the set's
            // placements should take.
            let expected: Vec<[f32; 3]> = set
                .placements
                .iter()
                .map(|p| {
                    let g = f32::from(p.ground_tint) / 255.0;
                    let tint = p.tint.map(|c| (f32::from(tint_byte(c)) / 255.0).powf(2.2));
                    [0, 1, 2].map(|c| ((tint[c] * (1.0 - g) + 0.3 * g) * ambient[c]).to_bits())
                })
                .collect::<std::collections::BTreeSet<[u32; 3]>>()
                .into_iter()
                .map(|e| e.map(f32::from_bits))
                .collect();
            for (i, inst) in buffer.chunks(16).enumerate() {
                let got = decode(inst);
                // Tinted is in [0, 1]: no channel above the ambient, and lit.
                assert!((0..3).all(|c| got[c] <= ambient[c] * 1.02) && got.iter().any(|&c| c > 1e-3), "bsp {bsp} set {k} instance {i}: {got:?}");
                n += 1;
                if expected.len() > 5000 {
                    continue;
                }
                matched += 1;
                let nearest = |got: [f32; 3]| expected.iter().map(|e| { let m = e[0].max(e[1]).max(e[2]).max(1e-6); (0..3).map(|c| (got[c] - e[c]).abs() / m).fold(0.0f32, f32::max) }).fold(f32::MAX, f32::min);
                if i < 50 {
                    let p0 = &set.placements[i % set.placements.len()];
                    let old = [tint_byte(p0.tint[0]), tint_byte(p0.tint[1]), tint_byte(p0.tint[2]), p0.ground_tint];
                    control = control.min(nearest(decode(&[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, old[0], old[1], old[2], old[3]])));
                }
                let best = expected.iter().map(|e| { let m = e[0].max(e[1]).max(e[2]).max(1e-6); (0..3).map(|c| (got[c] - e[c]).abs() / m).fold(0.0f32, f32::max) }).fold(f32::MAX, f32::min);
                worst = worst.max(best);
                assert_eq!(inst[4], (t[2][3] * 255.0) as i32 as u8, "bsp {bsp} set {k} instance {i}: the sun byte is the sky's");
            }
        }
    }
    eprintln!("forge_halo unlit: {n} instances ({matched} matched against their set's colours), ambient {ambient:?}, worst relative error {worst}; old raw bytes miss every expected colour by at least {control}");
    assert!(n > 100_000, "every placed instance is checked ({n})");
    assert!(matched > 5000, "enough instances are matched to a colour ({matched})");
    assert!(worst < 0.05, "every instance is its tinted colour × the sky's ambient within a quarter stop");
    assert!(control > 0.5, "the old raw bytes, read as RGBE, are not the unlit colour");
}

/// Probed scenery take their stored probe (MCC rule order: the object's
/// stored `scenery probes` entry, by object unique id in the BSPs it
/// touches, before any ray; see the module notes and
/// `render_objects_static_lighting_reach`). On 70_boneyard (409 stored
/// scenery probes), every scenery placement with a stored probe and none of
/// the earlier rules (a parent, `model use sky lighting`, a named airprobe,
/// `model use airprobe lighting first`) is lit by that probe, terms equal.
/// Control: scenery without a stored probe never takes the `SceneryProbe`
/// source. (This replaces a ranking of ray light against stored probes,
/// which compares different quantities: see
/// `boneyard_probe_ranking_diagnostic`.)
#[test]
fn boneyard_probed_scenery_take_their_stored_probe() {
    use blam_sim::render::render_objects_static_lighting_reach::{ReachLightingSource, reach_object_lighting, reach_object_lighting_inputs_load};
    let Some(mut kit) = kit() else { return };
    let level = load(&mut kit, BONEYARD);
    let mappings = level_sampling_load(&kit, &level, SamplingOptions { albedo: false });
    let sampling = reach_sampling_load(&kit, &level);
    let inputs = reach_object_lighting_inputs_load(&kit, &level);
    let (mut probed, mut took, mut unprobed, mut unprobed_wrong) = (0usize, 0usize, 0usize, 0usize);
    for o in &level.objects {
        let p = &level.scenario.placements[o.placement as usize];
        if p.kind != ObjectType::Scenery {
            continue;
        }
        let d = inputs.definitions.get(o.placement as usize).copied().flatten().unwrap_or_default();
        let named = inputs.airprobe_names.get(o.placement as usize).cloned().flatten().is_some();
        if p.parent.is_some() || d.use_sky_lighting || named || d.use_airprobe_lighting_first {
            continue;
        }
        let stored = level
            .bsps
            .iter()
            .filter(|b| o.bsps.contains(b.index))
            .filter_map(|b| b.lightmap.as_ref())
            .find_map(|lm| lm.scenery_probes.iter().find(|s| s.unique_id as u32 == p.unique_id).and_then(|s| s.probe.as_ref()).and_then(reach_probe));
        let lit = reach_object_lighting(&level, &mappings, &sampling, &inputs, o);
        match stored {
            Some((terms, analytical)) => {
                probed += 1;
                if lit.source == ReachLightingSource::SceneryProbe && lit.terms == terms && lit.analytical_light_index == analytical {
                    took += 1;
                }
            }
            None => {
                unprobed += 1;
                unprobed_wrong += usize::from(lit.source == ReachLightingSource::SceneryProbe);
            }
        }
    }
    eprintln!("70_boneyard: {took} of {probed} probed scenery take their stored probe; {unprobed} unprobed, {unprobed_wrong} of them on a scenery probe");
    assert!(probed >= 100, "boneyard has probed scenery ({probed})");
    assert_eq!(took, probed, "every probed scenery takes its stored probe");
    assert_eq!(unprobed_wrong, 0, "the control: no unprobed scenery takes a scenery probe");
}

/// DECO-FIX: m35_070's per-vertex clusters (zone set 13, BSP 3) read their
/// probes as the game does, vertex less the cluster's `pervertex block
/// offset` (MCC `0x1406B8540`): every vertex of a per-vertex part lands
/// inside its block, from 0. Clusters 0 and 1 carry offsets 4462 and 6264.
/// Control: the old reading (vertex + offset) runs past the block on every
/// cluster with an offset, while an offset-0 cluster reads the same either
/// way.
#[test]
fn m35_070_cluster_probes_subtract_the_offset() {
    use blam_sim::geometry::geometry_sampling_reach::cluster_probe_index;
    use blam_sim::scenario::scenario_lightmap_reach::reach_bsp_lighting;
    use blam_sim::scenario::scenario_zone_sets::BspSelection;
    let Some(kit) = kit() else { return };
    let level = level_load(&kit, M35, Some(BspSelection::ZoneSet(13)), &CreationOptions::default()).unwrap_or_else(|e| panic!("{M35}: {e:?}"));
    let loaded = level.bsps.iter().find(|b| b.index == 3).expect("m35_070 is BSP 3");
    let lighting = reach_bsp_lighting(loaded.index, loaded.lightmap.as_ref(), loaded.structure.instances.len());
    let (mut offset_clusters, mut zero_clusters) = (0usize, 0usize);
    for (c, binding) in lighting.clusters.iter().enumerate() {
        let Some(binding) = binding else { continue };
        let Some(buffer) = lighting.per_vertex.get(usize::from(binding.block)).and_then(Option::as_ref) else { continue };
        let Some(mesh) = loaded.structure.clusters.get(c).and_then(|x| x.mesh).and_then(|m| loaded.geometry.meshes.get(usize::from(m))) else { continue };
        let vertices: Vec<usize> = mesh
            .parts
            .iter()
            .filter(|p| p.flags.per_vertex_lightmap_part)
            .flat_map(|p| mesh.indices[p.index_start as usize..(p.index_start + p.index_count) as usize].iter().map(|&i| i as usize))
            .collect();
        if vertices.is_empty() {
            continue;
        }
        let (lo, hi) = (vertices.iter().min().copied().unwrap(), vertices.iter().max().copied().unwrap());
        eprintln!("m35_070 cluster {c}: block {} of {} probes, offset {}, per-vertex vertices {lo}..={hi}", binding.block, buffer.probes, binding.offset);
        let game: Vec<Option<usize>> = vertices.iter().map(|&v| cluster_probe_index(v, binding.offset)).collect();
        assert!(game.iter().all(|p| p.is_some_and(|p| p < buffer.probes)), "cluster {c}: every vertex less the offset is a probe of the block");
        if binding.offset > 0 {
            offset_clusters += 1;
            assert!(hi + binding.offset as usize >= buffer.probes, "cluster {c}: the old vertex + offset runs past the block");
        } else {
            zero_clusters += 1;
            assert!(vertices.iter().all(|&v| cluster_probe_index(v, 0) == Some(v)), "cluster {c}: offset 0 reads the vertex");
        }
    }
    assert!(offset_clusters >= 2, "clusters 0 and 1 carry offsets ({offset_clusters})");
    eprintln!("m35_070: {offset_clusters} clusters with an offset, {zero_clusters} without");
}

/// Why ray light is not expected to rank like the stored scenery probes:
/// the lightmapper places each scenery probe at the object's bounding centre
/// (the definition's centre through model node 0 and the placement, MCC
/// Reach tool `faux_scenario_load`, "center_relative_to_root_node" →
/// "center_in_world_space") and gathers it over points of the object's own
/// model (`faux_model_get_points`): light around the object. A scenery ray
/// starts at the object's origin and reads the ground lightmap under it. On
/// 70_boneyard (2026-12-12) the stored probes rank against the bake's own
/// airprobe blend at only 0.058 and against our rays at 0.126, with equal
/// units (median 2.22 vs 2.23).
///
/// DECO-FIX diagnostic for the boneyard ranking: per probed scenery
/// placement, the stored probe (S), the first successful object ray (R) with
/// what it hit (cluster per-pixel, cluster per-vertex, instance, sky
/// stand-in) and how far, and the airprobe blend at the origin (A, another
/// bake of the same solve). Prints the rank correlations S~R by hit kind,
/// S~A, and the S/R and S/A median ratios (units).
#[test]
#[ignore]
fn boneyard_probe_ranking_diagnostic() {
    use blam_sim::geometry::geometry_sampling_reach::reach_sample_air_probes;
    let Some(mut kit) = kit() else { return };
    let level = load(&mut kit, BONEYARD);
    let mappings = level_sampling_load(&kit, &level, SamplingOptions { albedo: false });
    let sampling = reach_sampling_load(&kit, &level);
    // (stored, ray, air, kind, distance)
    let mut rows: Vec<(f32, f32, Option<f32>, &'static str, f32)> = Vec::new();
    let mut hits: Vec<(f32, RealPoint3d, Option<u16>)> = Vec::new();
    // (stored terms, ray terms)
    let mut pairs: Vec<(VmfTerms, VmfTerms)> = Vec::new();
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
        let air = reach_sample_air_probes(&level, o.bsps, p.position).map(|(t, _)| brightness(&t));
        let up = euler_basis(p.rotation)[2];
        let radius = p.bounds.map_or(0.0, |(_, r)| r * p.scale_or_one());
        for (offset, v) in reach_object_rays(p.kind, &ReachDefinitionLighting::default(), up, radius, false) {
            let start = RealPoint3d { x: p.position.x + offset[0], y: p.position.y + offset[1], z: p.position.z + offset[2] };
            if let (ReachSampleOutcome::Success, Some(s)) = reach_sample(&level, &mappings, &sampling, start, RealVector3d { i: v[0], j: v[1], k: v[2] }) {
                let kind = match (s.instance, s.cluster) {
                    (Some(_), _) if s.analytical_light_index == 0 && s.albedo == [1.0; 3] => "instance, no data (sky)",
                    (Some(_), _) => "instance",
                    (None, Some(_)) if s.terms[2][2] == 1.0 => "cluster per-vertex",
                    (None, Some(_)) => "cluster per-pixel",
                    _ => "other",
                };
                let d = ((s.point.x - start.x).powi(2) + (s.point.y - start.y).powi(2) + (s.point.z - start.z).powi(2)).sqrt();
                rows.push((brightness(&probe), brightness(&s.terms), air, kind, d));
                pairs.push((probe, s.terms));
                hits.push((brightness(&s.terms), s.point, s.cluster));
                break;
            }
        }
    }
    type Row = (f32, f32, Option<f32>, &'static str, f32);
    let col = |f: &dyn Fn(&Row) -> Option<(f32, f32)>| {
        let (a, b): (Vec<f32>, Vec<f32>) = rows.iter().filter_map(f).unzip();
        (spearman(&a, &b), a.len())
    };
    let median = |mut v: Vec<f32>| {
        v.sort_by(f32::total_cmp);
        v.get(v.len() / 2).copied().unwrap_or(0.0)
    };
    eprintln!("boneyard: {} probed scenery with a ray sample", rows.len());
    eprintln!("  S~R all: {:?}", col(&|r| Some((r.0, r.1))));
    for kind in ["cluster per-pixel", "cluster per-vertex", "instance", "instance, no data (sky)", "other"] {
        eprintln!("  S~R {kind}: {:?}", col(&|r| (r.3 == kind).then_some((r.0, r.1))));
    }
    eprintln!("  S~R hit within 1 wu: {:?}; beyond: {:?}", col(&|r| (r.4 <= 1.0).then_some((r.0, r.1))), col(&|r| (r.4 > 1.0).then_some((r.0, r.1))));
    eprintln!("  S~A: {:?}; R~A: {:?}", col(&|r| r.2.map(|a| (r.0, a))), col(&|r| r.2.map(|a| (r.1, a))));
    eprintln!(
        "  median S {}, R {}, A {}; median S/R {}, S/A {}",
        median(rows.iter().map(|r| r.0).collect()),
        median(rows.iter().map(|r| r.1).collect()),
        median(rows.iter().filter_map(|r| r.2).collect()),
        median(rows.iter().map(|r| r.0 / r.1.max(1e-6)).collect()),
        median(rows.iter().filter_map(|r| r.2.map(|a| r.0 / a.max(1e-6))).collect())
    );
    for r in rows.iter().take(25) {
        eprintln!("  S {:.3} R {:.3} A {:?} {} d {:.2}", r.0, r.1, r.2, r.3, r.4);
    }
    // The sun: each side's sun mask (terms[0][3]) and the light with the
    // sky's sun added through it.
    let sun = sampling.skies.first().and_then(|k| k.sun).map_or(0.0, |(_, i)| i[0] + i[1] + i[2]);
    let agree = pairs.iter().filter(|(a, b)| (a[0][3] > 0.5) == (b[0][3] > 0.5)).count();
    let lit_s = pairs.iter().filter(|(a, _)| a[0][3] > 0.5).count();
    let lit_r = pairs.iter().filter(|(_, b)| b[0][3] > 0.5).count();
    let total = |t: &VmfTerms| brightness(t) + t[0][3] * sun;
    let (ts, tr): (Vec<f32>, Vec<f32>) = pairs.iter().map(|(a, b)| (total(a), total(b))).unzip();
    let (ms, mr): (Vec<f32>, Vec<f32>) = pairs.iter().map(|(a, b)| (a[0][3], b[0][3])).unzip();
    eprintln!("  sun sum {sun}; mask agree {agree}/{}; stored in sun {lit_s}, ray in sun {lit_r}; S~R with sun {:.3}; mask~mask {:.3}", pairs.len(), spearman(&ts, &tr), spearman(&ms, &mr));
    let mut counts: std::collections::BTreeMap<u32, usize> = std::collections::BTreeMap::new();
    for r in rows.iter().filter(|r| r.3 == "cluster per-pixel") {
        *counts.entry(r.1.to_bits()).or_default() += 1;
    }
    let mut top: Vec<(usize, f32)> = counts.iter().map(|(b, n)| (*n, f32::from_bits(*b))).collect();
    top.sort_by_key(|t| std::cmp::Reverse(t.0));
    if let Some(&(_, v)) = top.first() {
        for h in hits.iter().filter(|h| h.0 == v) {
            eprintln!("    value {v} at {:?} cluster {:?}", h.1, h.2);
        }
    }
    eprintln!("  per-pixel ray values: {} distinct of {}; most repeated {:?}", counts.len(), rows.iter().filter(|r| r.3 == "cluster per-pixel").count(), &top[..top.len().min(6)]);
    // The key: placement ids against the stored probes' object ids.
    let probes: Vec<_> = level.bsps.iter().filter_map(|b| b.lightmap.as_ref()).flat_map(|l| l.scenery_probes.iter()).collect();
    let ids: Vec<u32> = level.scenario.placements.iter().map(|p| p.unique_id).collect();
    let mut dup = ids.clone();
    dup.sort_unstable();
    dup.dedup();
    eprintln!("  {} placements, {} distinct ids; {} scenery probes", ids.len(), dup.len(), probes.len());
    for pr in probes.iter().take(8) {
        let owners: Vec<(u32, String)> = level.scenario.placements.iter().enumerate().filter(|(_, p)| p.unique_id == pr.unique_id as u32).map(|(i, p)| (i as u32, format!("{:?} origin {:?}", p.kind, p.origin_bsp))).collect();
        eprintln!("  probe id {:#x} type {:?} origin {:?}: placements {owners:?}", pr.unique_id, pr.object_type, pr.origin_bsp);
    }
    for pr in probes.iter().take(4) {
        eprintln!("  probe terms {:?}", pr.probe.as_ref().and_then(reach_probe));
    }
    for a in level.bsps.iter().filter_map(|b| b.lightmap.as_ref()).flat_map(|l| l.airprobes.iter()).take(3) {
        eprintln!("  airprobe terms {:?}", a.probe.as_ref().and_then(reach_probe));
    }
    for p in level.scenario.placements.iter().filter(|p| p.kind == ObjectType::Scenery).take(5) {
        eprintln!("  scenery placement id {:#x} origin {:?} name {:?}", p.unique_id, p.origin_bsp, p.name);
    }
}
