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

use blam_sim::decorators::decorator_bake::{
    DecoratorBakeOptions, DecoratorGroups, decode_position, decode_quaternion, decode_scale, decorator_bake, decorator_bake_inputs_load,
};
use blam_sim::geometry::geometry_sampling::{LevelSampling, SamplingOptions, TestOutcome, geometry_test_vector, level_sampling_load, quaternion_basis};
use blam_sim::objects::object_placement::{CreationOptions, ObjectType};
use blam_sim::physics::collision_bsp::CollisionTestFlags;
use blam_sim::physics::collisions::LeafLocator;
use blam_sim::render::render_objects_static_lighting::{
    LightingSource, ObjectLightingOptions, object_lighting_inputs_load, object_lighting_traced, placement_bounding_sphere, stored_object_probe,
};
use blam_sim::scenario::scenario_zone_state::{Level, level_load};
use blam_sim::structures::structure_runtime_decals::{
    RuntimeDecal, decal_meshes, runtime_decal_inputs_load, runtime_decal_test_point, runtime_decals, structure_bsp_build_runtime_decals,
};
use blam_sim::tag_files::KitFolder;
use blam_tags::game::GameId;
use blam_tags::math::{RealPoint3d, RealVector3d};
use blam_tags::test_kits::{definitions_root, kit_tags};

const GUARDIAN: &str = "levels\\multi\\guardian\\guardian";

fn guardian() -> Option<(KitFolder, Level)> {
    let tags = kit_tags("BLAM_TEST_H3EK")?;
    let mut kit = KitFolder::new(GameId::Halo3, tags, definitions_root());
    let level = level_load(&mut kit, GUARDIAN, None, &CreationOptions::default()).unwrap_or_else(|e| panic!("{GUARDIAN}: {e:?}"));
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

fn sampling(kit: &mut KitFolder, level: &Level, options: SamplingOptions) -> LevelSampling {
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

/// `|a − b| / max(|b|, 1e-3)` of the term-0 luminance.
fn l0_error(a: f32, b: f32) -> f32 {
    (a - b).abs() / b.abs().max(1e-3)
}

// ---------------------------------------------------------------- object lighting

#[test]
fn object_lighting_takes_stored_probes_and_the_rays_land_near_them() {
    let Some((mut kit, level)) = guardian() else { return };
    let sampling = sampling(&mut kit, &level, SamplingOptions::default());
    let mut inputs = object_lighting_inputs_load(&mut kit, &level);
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

    // The rays, asked instead of the stored probes.
    inputs.options = ObjectLightingOptions { stored_probes: false, air_probes: false };
    let mut ray_l0 = Vec::new();
    let mut rays = 0;
    for &(oi, _) in &pairs {
        let (light, source) = object_lighting_traced(&level, &sampling, &inputs, &level.objects[oi]);
        rays += usize::from(source == LightingSource::Ray);
        ray_l0.push(light.luminance0());
    }
    let n = pairs.len();
    let matched: Vec<f32> = (0..n).map(|i| l0_error(ray_l0[i], pairs[i].1)).collect();
    // The disagreeing case: each ray sample against another object's probe.
    let shuffled: Vec<f32> = (0..n).map(|i| l0_error(ray_l0[i], pairs[(i + n / 2) % n].1)).collect();
    let (m, s) = (median(matched), median(shuffled));
    eprintln!("rays: {rays} of {n} probed objects sampled a texel; term-0 luminance error, median: matched {m:.3}, shuffled {s:.3}");
    assert!(rays * 10 >= n * 8, "at least 80% of the probed objects find a lightmap texel below them");
    assert!(m < s, "the rays land nearer their own stored probes ({m}) than a shuffled pairing ({s})");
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

fn bake(kit: &mut KitFolder, level: &Level, sampling: &LevelSampling, light: bool) -> (blam_sim::decorators::decorator_bake::DecoratorBakeInputs, DecoratorGroups) {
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

// ---------------------------------------------------------------- decals

#[test]
fn runtime_decals_take_the_offset_point_and_land_on_surfaces() {
    let Some((mut kit, level)) = guardian() else { return };
    let sampling = sampling(&mut kit, &level, SamplingOptions { albedo: false });
    let inputs = runtime_decal_inputs_load(&mut kit, &level);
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

    // The vertices lie on surfaces: a short ray from just above each, down
    // its normal, hits; lifted half a unit, it doesn't.
    let flags = CollisionTestFlags::new(CollisionTestFlags::FRONT_FACING | CollisionTestFlags::IGNORE_INVISIBLE);
    let on_surface = |lift: f32| {
        let (mut total, mut hit) = (0, 0);
        for m in &meshes {
            for v in &m.vertices {
                total += 1;
                let n = v.normal;
                let start = RealPoint3d { x: v.position.x + n[0] * (0.05 + lift), y: v.position.y + n[1] * (0.05 + lift), z: v.position.z + n[2] * (0.05 + lift) };
                let ray = RealVector3d { i: -n[0] * 0.1, j: -n[1] * 0.1, k: -n[2] * 0.1 };
                hit += usize::from(level.collision.test_vector(level.active, start, ray, flags).is_some());
            }
        }
        (total, hit)
    };
    let (total, hit) = on_surface(0.0);
    let (_, lifted) = on_surface(0.5);
    eprintln!("decal vertices: {total}; on a surface {hit}; lifted 0.5, {lifted}");
    assert!(total > 0);
    assert!(hit * 10 >= total * 9, "90% of decal vertices lie on a surface");
    assert!(lifted * 10 < total, "the disagreeing case: lifted vertices are not on a surface");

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
