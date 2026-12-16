//! E-G's kit gates: Halo 3's collision-based builders against the kit's data.
//!
//! - Object lighting: objects with a stored probe take it (rule 4); the rays
//!   and one lightmap texel, asked instead, land nearer the stored probes than
//!   a shuffled pairing does. The surface-to-triangle mapping finds the
//!   triangle holding the hit; read as triangle numbers it does not.
//! - Decorators: every packed instance decodes back to a placement's position
//!   and scale (2-h3 §5.2); Baboon's old quaternion packing does not; lit
//!   colours differ from the unlit ones.
//! - Decals: each runtime decal is its authored point + 0.1 × up in the leaf's
//!   cluster; the meshes lie on surfaces; the same check on lifted vertices
//!   fails.
//!
//! `levels\multi\guardian` (one BSP, a valid lightmap, 76 probed scenery,
//! 237 decals, four decorator sets). Kit from `BLAM_TEST_H3EK` (root) through
//! `blam_tags::test_kits`. Release only.

use blam_sim::decorators::decorator_bake::{DecoratorBakeOptions, DecoratorGroups, decode_position, decode_quaternion, decode_scale, decorator_bake, decorator_bake_inputs_load};
use blam_sim::geometry::geometry_sampling::{LevelSampling, SamplingOptions, TestOutcome, geometry_test_vector, level_sampling_load};
use blam_tags::math::matrix_math::quaternion_basis;
use blam_sim::objects::object_placement::{CreationOptions, ObjectType};
use blam_sim::physics::collision_bsp::CollisionTestFlags;
use blam_sim::physics::collisions::LeafLocator;
use blam_sim::render::render_objects_static_lighting::{LightingSource, ObjectLightingOptions, object_light_rays, object_lighting_inputs_load, object_lighting_traced, placement_bounding_sphere, stored_object_probe};
use blam_sim::scenario::scenario_zone_state::{Level, level_load};
use blam_sim::structures::structure_runtime_decals::{
    RuntimeDecal, decal_meshes, runtime_decal_inputs_load, runtime_decal_test_point, runtime_decals, structure_bsp_build_runtime_decals,
};
use blam_sim::tag_files::BackendTags;
use blam_tags::game::GameId;
use blam_tags::math::{RealPoint3d, RealVector3d};
use blam_tags::test_kits::{definitions_root, kit_tags};

const GUARDIAN: &str = "levels\\multi\\guardian\\guardian";

fn guardian() -> Option<(BackendTags, Level)> {
    let tags = kit_tags("BLAM_TEST_H3EK")?;
    let kit = BackendTags::kit_folder(GameId::Halo3, tags, definitions_root());
    let level = level_load(&kit, GUARDIAN, None, &CreationOptions::default()).unwrap_or_else(|e| panic!("{GUARDIAN}: {e:?}"));
    eprintln!(
        "guardian: {} bsps ({} lit), {} objects of {} placements, {} decals, {} decorator sets",
        level.bsps.len(),
        level.bsps.iter().filter(|b| b.lightmap.is_some()).count(),
        level.objects.len(),
        level.scenario.placements.len(),
        level.scenario.decals.len(),
        level.scenario.decorators.len()
    );
    Some((kit, level))
}

fn sampling(kit: &mut BackendTags, level: &Level, options: SamplingOptions) -> LevelSampling {
    let s = level_sampling_load(kit, level, options);
    eprintln!(
        "sampling: {} bsps, {} skies ({} with probes), {} albedo maps, lightmap texels {:?}, {} warnings",
        s.bsps.len(),
        s.skies.len(),
        s.skies.iter().filter(|k| k.probe.is_some()).count(),
        s.textures.len(),
        s.bsps.iter().map(|b| (b.lightprobe.as_ref().map(|t| (t.width, t.height, t.layers)), b.intensity.as_ref().map(|t| t.layers))).collect::<Vec<_>>(),
        s.warnings.len()
    );
    for w in s.warnings.iter().take(10) {
        eprintln!("    warning: {w}");
    }
    s
}

fn median(mut v: Vec<f32>) -> f32 {
    if v.is_empty() {
        return f32::NAN;
    }
    v.sort_by(f32::total_cmp);
    v[v.len() / 2]
}

// ---------------------------------------------------------------- object lighting

#[test]
fn object_lighting_takes_stored_probes_and_the_rays_land_near_them() {
    let Some((mut kit, level)) = guardian() else { return };
    let sampling = sampling(&mut kit, &level, SamplingOptions::default());
    let mut inputs = object_lighting_inputs_load(&kit, &level);
    let mut sources: std::collections::BTreeMap<String, usize> = Default::default();
    // Rule 4: a probed object without model flags or an air probe name takes
    // its stored probe exactly.
    let (mut probed, mut reproduced) = (0, 0);
    let mut pairs: Vec<(usize, f32)> = Vec::new(); // (object, stored L0)
    for (oi, o) in level.objects.iter().enumerate() {
        let (light, source) = object_lighting_traced(&level, &sampling, &inputs, o);
        *sources.entry(format!("{source:?}")).or_default() += 1;
        let p = &level.scenario.placements[o.placement as usize];
        let flags = inputs.definitions[o.placement as usize].unwrap_or_default();
        let plain = !flags.use_sky_lighting && !flags.use_airprobe_lighting && inputs.airprobe_names[o.placement as usize].is_none();
        if let Some(stored) = stored_object_probe(&level, o)
            && plain
            && p.parent.is_none()
        {
            probed += 1;
            if light == stored && matches!(source, LightingSource::SceneryProbe | LightingSource::MachineProbe) {
                reproduced += 1;
            }
            pairs.push((oi, stored.luminance0()));
        }
    }
    eprintln!("object lighting sources: {sources:?}; {reproduced} of {probed} probed objects take their stored probe");
    assert!(probed > 0, "guardian has probed scenery");
    assert_eq!(reproduced, probed, "every plain probed object takes its stored probe");

    // The rays, asked instead of the stored probes. An object whose rays find
    // no texel must fail as the game's rule fails (every ray hits nothing, or
    // an instance with no lighting samples for its policy: Ares `:559`, MCC
    // `0x180228CD0`); a structure hit that fails would be a sampler bug.
    inputs.options = ObjectLightingOptions { stored_probes: false, air_probes: false };
    let mut sampled: Vec<(f32, f32)> = Vec::new(); // (ray L0, stored L0)
    let (mut no_hit, mut unlit_instance, mut unexplained) = (0, 0, 0);
    for &(oi, stored) in &pairs {
        let o = &level.objects[oi];
        let (light, source) = object_lighting_traced(&level, &sampling, &inputs, o);
        if source == LightingSource::Ray {
            sampled.push((light.luminance0(), stored));
            continue;
        }
        let outcomes: Vec<String> = object_light_rays(&level, &inputs, o)
            .into_iter()
            .map(|(p, v)| match geometry_test_vector(&level, &sampling, p, v, false) {
                TestOutcome::HitNothing => "nothing".to_owned(),
                TestOutcome::HitInstanceButFailed(h) => {
                    let b = level.bsps.iter().find(|b| b.index == h.bsp).unwrap();
                    let i = h.instance.unwrap() as usize;
                    let record = b.lightmap.as_ref().and_then(|l| l.instances.get(i)).map(|r| (r.lightprobe_texture_array_index, r.pervertex_block, r.probe_block));
                    format!("instance {i} {:?} {record:?}", b.structure.instances[i].lightmapping_policy)
                }
                TestOutcome::HitBspButFailed(h) => format!("STRUCTURE FAILED surface {}", h.surface),
                TestOutcome::Success(r) => format!("SUCCESS bsp {} instance {:?} cluster {:?}", r.bsp, r.instance, r.cluster),
            })
            .collect();
        if outcomes.iter().any(|o| o.starts_with("STRUCTURE") || o.starts_with("SUCCESS")) {
            unexplained += 1;
        } else if outcomes.iter().all(|o| o == "nothing") {
            no_hit += 1;
        } else {
            unlit_instance += 1;
        }
        eprintln!("    object {oi} ({source:?}): {outcomes:?}");
    }
    let n = pairs.len();
    eprintln!(
        "rays: {} of {n} probed objects sampled a texel; the rest: {no_hit} hit nothing, {unlit_instance} hit only unlit instances, {unexplained} unexplained",
        sampled.len()
    );
    assert_eq!(unexplained, 0, "an object whose rays hit lit structure samples it");
    // The ray samples the ground's lightmap plus a bounce while the probe was
    // baked at the object, so a scale between them is expected; their order
    // must agree. The disagreeing case pairs each sample with another
    // object's probe.
    let k = sampled.len();
    let ranks = |v: Vec<f32>| {
        let mut idx: Vec<usize> = (0..v.len()).collect();
        idx.sort_by(|&a, &b| v[a].total_cmp(&v[b]));
        let mut r = vec![0.0f32; v.len()];
        for (rank, &i) in idx.iter().enumerate() {
            r[i] = rank as f32;
        }
        r
    };
    let spearman = |a: Vec<f32>, b: Vec<f32>| {
        let (ra, rb) = (ranks(a), ranks(b));
        let n = ra.len() as f32;
        let d2: f32 = ra.iter().zip(&rb).map(|(x, y)| (x - y) * (x - y)).sum();
        1.0 - 6.0 * d2 / (n * (n * n - 1.0))
    };
    let rays: Vec<f32> = sampled.iter().map(|s| s.0).collect();
    let own: Vec<f32> = sampled.iter().map(|s| s.1).collect();
    let other: Vec<f32> = (0..k).map(|i| sampled[(i + k / 2) % k.max(1)].1).collect();
    let (m, sh) = (spearman(rays.clone(), own), spearman(rays, other));
    let ratio = median(sampled.iter().map(|s| s.0 / s.1.max(1e-3)).collect());
    eprintln!("term-0 luminance, ray against stored: rank correlation {m:.3} (shuffled {sh:.3}); median ratio {ratio:.3}");
    assert!(k >= 10, "enough probed objects sample a texel to compare");
    assert!(m >= 0.5 && m > sh + 0.3, "the rays order the objects as their stored probes do");
}

#[test]
fn the_surface_mapping_finds_the_triangle_under_the_hit() {
    let Some((mut kit, level)) = guardian() else { return };
    let mut sampling = sampling(&mut kit, &level, SamplingOptions { albedo: false });
    let rays: Vec<(RealPoint3d, RealVector3d)> = level
        .objects
        .iter()
        .map(|o| {
            let (c, r) = placement_bounding_sphere(&level.scenario.placements[o.placement as usize]);
            (RealPoint3d { x: c.x, y: c.y, z: c.z + r.max(0.05) }, RealVector3d { i: 0.0, j: 0.0, k: -(10.0 * r.max(0.4)) })
        })
        .collect();
    let inside = |sampling: &LevelSampling| {
        let (mut structure, mut found) = (0, 0);
        for (p, v) in &rays {
            match geometry_test_vector(&level, sampling, *p, *v, true) {
                TestOutcome::Success(r) => {
                    structure += 1;
                    found += usize::from(r.epsilon > -1e-3);
                }
                TestOutcome::HitBspButFailed(_) | TestOutcome::HitInstanceButFailed(_) => structure += 1,
                TestOutcome::HitNothing => {}
            }
        }
        (structure, found)
    };
    let (hits, good) = inside(&sampling);
    // The disagreeing case: the mapping's first field read as a triangle
    // number (last index 3t + 2).
    for b in &mut sampling.bsps {
        for m in &mut b.structure.mappings {
            m.0 = m.0.saturating_mul(3).saturating_add(2);
        }
        for d in &mut b.definitions {
            for m in &mut d.mapping.mappings {
                m.0 = m.0.saturating_mul(3).saturating_add(2);
            }
        }
    }
    let (_, bad) = inside(&sampling);
    eprintln!("surface mapping: {hits} rays hit; the hit lies in its triangle for {good} as last indices, {bad} as triangle numbers");
    assert!(hits > 0);
    assert!(good * 10 >= hits * 9, "the mapped triangle holds the hit for 90% of the hits");
    assert!(bad * 2 < good, "read as triangle numbers the mapping finds far fewer");
}

// ---------------------------------------------------------------- decorators

fn bake(kit: &mut BackendTags, level: &Level, sampling: &LevelSampling, light: bool) -> (blam_sim::decorators::decorator_bake::DecoratorBakeInputs, DecoratorGroups) {
    let inputs = decorator_bake_inputs_load(kit, level);
    let groups = decorator_bake(level, sampling, &inputs, DecoratorBakeOptions { light });
    (inputs, groups)
}

#[test]
fn decorator_instances_decode_back_to_their_placements() {
    let Some((mut kit, level)) = guardian() else { return };
    let sampling = sampling(&mut kit, &level, SamplingOptions::default());
    let (inputs, lit) = bake(&mut kit, &level, &sampling, true);
    let placements: usize = inputs.sets.iter().map(|s| s.placements.len()).sum();
    eprintln!(
        "decorators: {} sets ({} defined), {placements} placements, {} layers; warnings {:?}",
        inputs.sets.len(),
        inputs.sets.iter().filter(|s| s.definition.is_some()).count(),
        inputs.layers.len(),
        inputs.warnings.iter().take(5).collect::<Vec<_>>()
    );
    assert!(placements > 0, "guardian has decorator placements");
    let (_, unlit) = bake(&mut kit, &level, &sampling, false);

    let (mut instances, mut matched, mut scale_ok, mut old_scale_ok, mut colour_differs) = (0usize, 0usize, 0usize, 0usize, 0usize);
    for (b, u) in lit.bsps.iter().zip(&unlit.bsps) {
        let groups: usize = b.clusters.iter().map(Vec::len).sum();
        let packed: usize = b.clusters.iter().flatten().map(|g| g.count as usize).sum();
        eprintln!(
            "bsp {}: {} sets, {groups} groups, {packed} instances; lit {}, removed {}; dropped: no leaf {}, bad type {}, owned {}, group limit {}",
            b.bsp, b.sets.len(), b.lit, b.unlit_removed, b.dropped_no_leaf, b.dropped_bad_type, b.dropped_owned, b.dropped_group_limit
        );
        // Every placement is packed or accounted for.
        let set_placements: usize = inputs.sets.iter().filter(|s| s.definition.is_some()).map(|s| s.placements.len()).sum();
        assert_eq!(packed + b.unlit_removed + b.dropped_no_leaf + b.dropped_bad_type + b.dropped_owned + b.dropped_group_limit, set_placements);
        for (cluster, (gs, us)) in b.clusters.iter().zip(&u.clusters).enumerate() {
            for g in gs {
                let set = &inputs.sets[b.sets[g.set as usize]];
                let def = set.definition.as_ref().unwrap();
                let buffer = &b.buffers[g.buffer as usize];
                // Model start indices rise and stay within the group.
                assert!(g.model_start_index.windows(2).all(|w| w[0] <= w[1]), "bsp {} cluster {cluster}", b.bsp);
                assert!(g.model_start_index.iter().all(|&i| i <= g.count));
                // The placements' transformed positions and scales, to find
                // each instance's own.
                let targets: Vec<([f32; 3], f32)> = set
                    .placements
                    .iter()
                    .filter_map(|pl| {
                        let m = *def.type_meshes.get(pl.type_index as usize)?;
                        let ip = def.instance_placements.get(usize::try_from(m).ok()?)?;
                        let [f, l, u] = quaternion_basis(pl.rotation);
                        let lp = ip.position;
                        let p = [0, 1, 2].map(|k| [pl.position.x, pl.position.y, pl.position.z][k] + lp[0] * f[k] + lp[1] * l[k] + lp[2] * u[k]);
                        Some((p, (pl.scale * ip.scale).clamp(0.001, 2.0)))
                    })
                    .collect();
                for k in 0..g.count as usize {
                    let at = g.byte_offset as usize + 16 * k;
                    let bytes: [u8; 16] = buffer[at..at + 16].try_into().unwrap();
                    instances += 1;
                    assert!((bytes[7] as usize) < def.instance_placements.len(), "byte 7 is an instance placement");
                    let p = decode_position(&bytes, g);
                    let tolerance = g.bounds_scale.iter().fold(0.0f32, |a, &s| a.max(s)) * 2.0 + 1e-4;
                    let near = targets.iter().find(|(t, _)| (0..3).all(|i| (t[i] - p[i]).abs() <= tolerance));
                    if let Some((_, s)) = near {
                        matched += 1;
                        scale_ok += usize::from((decode_scale(&bytes) - s).abs() < 0.05);
                        // The disagreeing case: Baboon's old packing,
                        // `round((c + 1)·127.5)` of the unit quaternion,
                        // carries no scale.
                        let q = decode_quaternion([bytes[8], bytes[9], bytes[10], bytes[11]]);
                        let len = q.iter().map(|c| c * c).sum::<f32>().sqrt();
                        if len > 0.0 {
                            let mut old = bytes;
                            for (i, c) in q.iter().enumerate() {
                                old[8 + i] = ((c / len + 1.0) * 127.5).round() as u8;
                            }
                            old_scale_ok += usize::from((decode_scale(&old) - s).abs() < 0.05);
                        }
                    }
                    // Lit colours are not the unlit bytes.
                    if let Some(ug) = us.iter().find(|x| x.byte_offset == g.byte_offset && x.count == g.count) {
                        let ub = &u.buffers[ug.buffer as usize][at..at + 16];
                        colour_differs += usize::from(ub[12..16] != bytes[12..16]);
                    }
                }
            }
        }
    }
    eprintln!(
        "decorator instances: {instances}; {matched} decode onto a placement, {scale_ok} with its scale; the old unit packing would agree on {old_scale_ok}; \
         lit colour differs from unlit on {colour_differs}"
    );
    assert!(instances > 0);
    assert!(matched * 100 >= instances * 99, "99% of instances decode onto a placement's position");
    assert!(scale_ok * 100 >= matched * 99, "and carry its scale in the quaternion");
    assert!(old_scale_ok * 10 < matched, "the old unit packing would carry no scale");
    if level.bsps.iter().any(|b| b.lightmap.is_some()) {
        assert!(lit.bsps.iter().map(|b| b.lit).sum::<usize>() > 0, "a lit BSP lights its decorators");
        assert!(colour_differs * 2 > instances, "lit colours replace the unlit bytes");
    }
}

/// DECO-FIX identity gate for the speed work on guardian: the instance
/// broad phase answers every ray as the scan of every instance does, bit for
/// bit, over rays from the decorator placements in ten directions; the bake
/// on one thread and on all of them writes the same bytes. Control: the rays
/// do hit instances.
#[test]
fn decorator_speed_work_changes_no_result() {
    use blam_sim::decorators::decorator_bake::decorator_bake_threads;
    let Some((mut kit, level)) = guardian() else { return };
    let sampling = sampling(&mut kit, &level, SamplingOptions::default());
    let inputs = decorator_bake_inputs_load(&kit, &level);
    let flags = CollisionTestFlags::new(CollisionTestFlags::FRONT_FACING | CollisionTestFlags::IGNORE_INVISIBLE);
    let dirs: [[f32; 3]; 10] = [[0.0, 0.0, -3.0], [0.0, 0.0, 3.0], [3.0, 0.0, 0.0], [-3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, -3.0, 0.0], [2.0, 2.0, -1.0], [-40.0, 7.0, -2.0], [9.0, -60.0, 1.0], [0.3, 0.2, -90.0]];
    let (mut rays, mut instance_hits) = (0usize, 0usize);
    for b in level.bsps.iter().filter_map(|b| level.collision.bsp(b.index)) {
        for p in inputs.sets.iter().flat_map(|s| s.placements.iter().step_by(3)).take(6000) {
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
    eprintln!("guardian: {rays} rays agree, {instance_hits} hit an instance");
    assert!(instance_hits > 200, "the rays reach instances ({instance_hits})");
    let many = decorator_bake_threads(&level, &sampling, &inputs, DecoratorBakeOptions { light: true }, 0);
    let one = decorator_bake_threads(&level, &sampling, &inputs, DecoratorBakeOptions { light: true }, 1);
    let bytes = |d: &DecoratorGroups| d.bsps.iter().map(|b| (b.buffers.clone(), b.lit, b.unlit_removed)).collect::<Vec<_>>();
    assert_eq!(bytes(&many), bytes(&one), "one thread and many light the same bytes");
}

/// DECO-FIX: unlit (`light_decorators` off) Halo 3 instances carry the tint
/// × 1, RGBE-encoded, as the tool's and Sapien's unlit path writes it (T
/// `0x140C4AF00`, Sapien `0x1407F1290`): each instance, matched to its own
/// placement by its decoded position, decodes to that placement's linear
/// tint within the encoding's step. Control: the bytes the bake used to
/// leave (the placement's sRGB tint bytes and its ground byte, read as
/// RGBE) against the same placement's tint at the same bar meet it on under
/// 1% (an offline count over guardian's 6,548 placements found none; the
/// earlier control matched against any placement of the set, where a
/// bright, pale tint with a ground byte near 127 (an RGBE scale near 1)
/// reads back as its sRGB value, which lands on another placement's
/// lighter tint).
#[test]
fn unlit_decorators_carry_the_tint_as_rgbe() {
    use blam_tags::math::floating_point_tools::decode_rgbe;
    use blam_tags::math::color_math::{linear_to_srgb, srgb_to_linear};
    let Some((mut kit, level)) = guardian() else { return };
    let sampling = sampling(&mut kit, &level, SamplingOptions { albedo: false });
    let (inputs, unlit) = bake(&mut kit, &level, &sampling, false);
    let err = |got: [f32; 3], t: [f32; 3]| {
        let m = t[0].max(t[1]).max(t[2]).max(1e-6);
        (0..3).map(|c| (got[c] - t[c]).abs() / m).fold(0.0f32, f32::max)
    };
    let (mut n, mut matched, mut worst, mut old_close) = (0usize, 0usize, 0.0f32, 0usize);
    for b in &unlit.bsps {
        for g in b.clusters.iter().flatten() {
            let set = &inputs.sets[b.sets[g.set as usize]];
            let def = set.definition.as_ref().unwrap();
            // Each placement's transformed position, linear tint (through
            // its packed byte) and old bytes read as RGBE.
            let targets: Vec<([f32; 3], [f32; 3], [f32; 3])> = set
                .placements
                .iter()
                .filter_map(|pl| {
                    let m = *def.type_meshes.get(pl.type_index as usize)?;
                    let ip = def.instance_placements.get(usize::try_from(m).ok()?)?;
                    let [f, l, u] = quaternion_basis(pl.rotation);
                    let lp = ip.position;
                    let p = [0, 1, 2].map(|k| [pl.position.x, pl.position.y, pl.position.z][k] + lp[0] * f[k] + lp[1] * l[k] + lp[2] * u[k]);
                    let raw = pl.tint.map(|c| (linear_to_srgb(c) * 255.0) as u8);
                    let tint = raw.map(|r| srgb_to_linear(f32::from(r) / 255.0));
                    Some((p, tint, decode_rgbe([raw[0], raw[1], raw[2], pl.ground_tint])))
                })
                .collect();
            let buffer = &b.buffers[g.buffer as usize];
            let tolerance = g.bounds_scale.iter().fold(0.0f32, |a, &s| a.max(s)) * 2.0 + 1e-4;
            for k in 0..g.count as usize {
                let at = g.byte_offset as usize + 16 * k;
                let bytes: [u8; 16] = buffer[at..at + 16].try_into().unwrap();
                n += 1;
                let p = decode_position(&bytes, g);
                let own: Vec<&([f32; 3], [f32; 3], [f32; 3])> = targets.iter().filter(|(t, _, _)| (0..3).all(|i| (t[i] - p[i]).abs() <= tolerance)).collect();
                if own.is_empty() {
                    continue;
                }
                matched += 1;
                let got = decode_rgbe(bytes[12..16].try_into().unwrap());
                worst = worst.max(own.iter().map(|(_, t, _)| err(got, *t)).fold(f32::MAX, f32::min));
                old_close += usize::from(own.iter().map(|(_, t, old)| err(*old, *t)).fold(f32::MAX, f32::min) < 0.02);
            }
        }
    }
    eprintln!("guardian unlit: {n} instances, {matched} matched to their placement, worst relative error {worst}; the old raw bytes meet the same bar on {old_close}");
    assert!(matched * 100 >= n * 99, "99% of instances find their placement");
    assert!(worst < 0.02, "each instance is its placement's tint");
    assert!(old_close * 100 < matched, "the raw bytes read as RGBE are not the tint ({old_close} of {matched} meet the bar)");
}

// ---------------------------------------------------------------- decals

#[test]
fn runtime_decals_take_the_offset_point_and_land_on_surfaces() {
    let Some((mut kit, level)) = guardian() else { return };
    let sampling = sampling(&mut kit, &level, SamplingOptions { albedo: false });
    let inputs = runtime_decal_inputs_load(&kit, &level);
    eprintln!("decal systems: {}; warnings {:?}", inputs.systems.len(), inputs.warnings.iter().take(5).collect::<Vec<_>>());

    // The bake: test point and cluster.
    let mut baked = 0;
    for b in level.active.iter() {
        for rd in structure_bsp_build_runtime_decals(&level, b) {
            baked += 1;
            let d = &level.scenario.decals[rd.scenario_decal as usize];
            let rotation = d.rotation.unwrap();
            assert_eq!(rd.position, runtime_decal_test_point(d.position, rotation));
            let up = quaternion_basis(rotation)[2];
            let moved = ((rd.position.x - d.position.x - 0.1 * up[0]).abs() + (rd.position.y - d.position.y - 0.1 * up[1]).abs() + (rd.position.z - d.position.z - 0.1 * up[2]).abs()) < 1e-5;
            assert!(moved, "the point is 0.1 along up");
            let c = level.collision.cluster_at(blam_sim::scenario::scenario_constants::BspMask::single(b), rd.position).map(|c| c.cluster);
            assert_eq!(c, Some(rd.cluster));
        }
    }

    let meshes = runtime_decals(&level, &sampling, &inputs);
    let decals_with_mesh: std::collections::BTreeSet<u32> = meshes.iter().map(|m| m.scenario_decal).collect();
    let floating = meshes.iter().filter(|m| m.floating).count();
    let surfaces: usize = meshes.iter().map(|m| m.surfaces).sum();
    eprintln!(
        "decals: {} scenario, {baked} baked, {} meshes for {} decals ({floating} floating quads, {surfaces} polygons walked)",
        level.scenario.decals.len(),
        meshes.len(),
        decals_with_mesh.len()
    );
    assert!(baked > 0);
    assert!(decals_with_mesh.len() * 10 >= baked * 8, "80% of baked decals hit a decalable surface");

    // The mesh lies on surfaces. Every walked vertex is a collision-polygon
    // corner (`build_mesh_fragment_recursive` emits whole polygons, Ares
    // `decals.cpp:3480`), so a ray aimed at a vertex grazes an edge; the test
    // takes each strip triangle's centroid, inside its polygon: a short ray
    // from just above it, down its face normal, hits; lifted half a unit, it
    // doesn't. The vertex count is printed beside it.
    let flags = CollisionTestFlags::new(CollisionTestFlags::FRONT_FACING | CollisionTestFlags::IGNORE_INVISIBLE);
    let probe = |p: [f32; 3], n: [f32; 3], lift: f32| {
        let start = RealPoint3d { x: p[0] + n[0] * (0.05 + lift), y: p[1] + n[1] * (0.05 + lift), z: p[2] + n[2] * (0.05 + lift) };
        let ray = RealVector3d { i: -n[0] * 0.1, j: -n[1] * 0.1, k: -n[2] * 0.1 };
        level.collision.test_vector(level.active, start, ray, flags).is_some()
    };
    let on_surface = |lift: f32| {
        let (mut total, mut hit) = (0, 0);
        for m in &meshes {
            for w in m.indices.windows(3) {
                if w[0] == w[1] || w[1] == w[2] || w[0] == w[2] {
                    continue;
                }
                let v = [w[0], w[1], w[2]].map(|i| m.vertices[i as usize]);
                let p = v.map(|x| [x.position.x, x.position.y, x.position.z]);
                let e0 = [p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]];
                let e1 = [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]];
                let mut n = [e0[1] * e1[2] - e0[2] * e1[1], e0[2] * e1[0] - e0[0] * e1[2], e0[0] * e1[1] - e0[1] * e1[0]];
                let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                if len < 1e-6 {
                    continue;
                }
                // Face the vertex normals (the strip alternates winding).
                let vn = [0, 1, 2].map(|k| v[0].normal[k] + v[1].normal[k] + v[2].normal[k]);
                let sign = if n[0] * vn[0] + n[1] * vn[1] + n[2] * vn[2] < 0.0 { -1.0 } else { 1.0 };
                n = n.map(|c| c * sign / len);
                let c = [0, 1, 2].map(|k| (p[0][k] + p[1][k] + p[2][k]) / 3.0);
                total += 1;
                hit += usize::from(probe(c, n, lift));
            }
        }
        (total, hit)
    };
    let vertices: usize = meshes.iter().map(|m| m.vertices.len()).sum();
    let vertices_hit = meshes.iter().flat_map(|m| &m.vertices).filter(|v| probe([v.position.x, v.position.y, v.position.z], v.normal, 0.0)).count();
    let (total, hit) = on_surface(0.0);
    let (_, lifted) = on_surface(0.5);
    eprintln!("decal triangles: {total}; centroid on a surface {hit}; lifted 0.5, {lifted}; (vertices {vertices}, aimed at directly {vertices_hit})");
    assert!(total > 0);
    assert!(hit * 100 >= total * 95, "95% of decal triangles lie on a surface");
    assert!(lifted * 10 < total, "the disagreeing case: lifted triangles are not on a surface");

    // Without the 0.1 offset, from the authored point.
    let mut with_offset = 0;
    let mut without = 0;
    for b in level.active.iter() {
        for rd in structure_bsp_build_runtime_decals(&level, b) {
            let Some(system) = inputs.system(&rd.definition) else { continue };
            with_offset += usize::from(!decal_meshes(&level, &sampling, system, &rd, &[]).is_empty());
            let authored = RuntimeDecal { position: level.scenario.decals[rd.scenario_decal as usize].position, ..rd.clone() };
            without += usize::from(!decal_meshes(&level, &sampling, system, &authored, &[]).is_empty());
        }
    }
    eprintln!("decals placed with the +0.1 offset: {with_offset}; from the authored point: {without}");
    assert!(with_offset >= without, "the offset loses no decal the authored point keeps");
}

#[test]
fn guardian_objects_include_probed_scenery() {
    // The counts the gates above rely on, printed for the record.
    let Some((_, level)) = guardian() else { return };
    let scenery = level.objects.iter().filter(|o| level.scenario.placements[o.placement as usize].kind == ObjectType::Scenery).count();
    let probes: usize = level.bsps.iter().filter_map(|b| b.lightmap.as_ref()).map(|l| l.scenery_probes.len()).sum();
    eprintln!("guardian: {scenery} scenery objects; {probes} scenery probes in its lightmaps");
    assert!(scenery > 0 && probes > 0);
}
