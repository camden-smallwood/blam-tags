//! H4-DECO-LIGHT's kit gates for Halo 4's Havok environment
//! (`physics::havok_environment_halo4`) on `z11_valhalla`:
//!
//! 1. every Havok blob of the BSP and its prefabs decodes, and the prefab
//!    references are placed;
//! 2. a ray down from each of the first 2,000 decorator placements meets
//!    an instance within 0.1 wu of the placement. Control: the same rays
//!    without a Havok layer (the structure collision BSP alone) meet the
//!    ground metres below, or nothing. The albedo at those hits varies and
//!    reads warm (desert);
//! 3. the decorator bake: the share of lit placements with a sample rises
//!    from about 0% (control: no Havok filter, so the rays reach only the
//!    structure) to near 100%, and the colours are no longer red only;
//! 4. object lighting: fewer objects fall back to `AirProbesAfterRays`
//!    than with the control.
//!
//! Kits from `BLAM_TEST_H4EK`. Release only. Counts print.

use blam_sim::decorators::decorator_bake_halo4::{halo4_adjust_placement, halo4_decorator_inputs_load};
use blam_sim::geometry::geometry_sampling::{SamplingOptions, level_sampling_load};
use blam_sim::geometry::geometry_sampling_halo4::{halo4_sample, halo4_sampling_load};
use blam_sim::geometry::material_albedo_halo4::halo4_albedo_load;
use blam_sim::objects::object_placement::CreationOptions;
use blam_sim::scenario::scenario_lightmap_halo4::Halo4BspEntryLighting;
use blam_sim::physics::collision_bsp::CollisionTestFlags;
use blam_sim::physics::havok_environment_halo4::{LAYER_DECAL, LAYER_PARTICLE};
use blam_sim::render::render_objects_static_lighting_halo4::Halo4LightingSource;
use blam_sim::scenario::scenario_level_assembly_halo4::{Halo4AssemblyOptions, Halo4LevelAssembly, halo4_level_assembly_with, scenario_layers};
use blam_sim::scenario::scenario_zone_state::{Level, level_load};
use blam_sim::tag_files::BackendTags;
use blam_tags::game::GameId;
use blam_tags::math::{RealPoint3d, RealVector3d};
use blam_tags::test_kits::{definitions_root, kit_tags};

/// How near the placement a hit must be to count as its ground.
const TOLERANCE: f32 = 0.1;

const VALHALLA: &str = "levels\\multi\\z11_valhalla\\z11_valhalla";

fn load() -> Option<(BackendTags, Level)> {
    let Some(tags) = kit_tags("BLAM_TEST_H4EK") else {
        eprintln!("kit skipped: BLAM_TEST_H4EK unset");
        return None;
    };
    let mut kit = BackendTags::kit_folder(GameId::Halo4, tags, definitions_root());
    let level = level_load(&mut kit, VALHALLA, None, &CreationOptions::default()).unwrap_or_else(|e| panic!("{VALHALLA}: {e:?}"));
    Some((kit, level))
}

fn summary(name: &str, a: &Halo4LevelAssembly) -> (usize, usize, usize, usize, usize) {
    let (mut lit, mut without, mut placed) = (0, 0, 0);
    for b in &a.decorators.bsps {
        lit += b.lit;
        without += b.lit_without_samples;
        placed += b.placed;
    }
    // Colour bytes 12–14 of each 16-byte placement.
    let (mut records, mut red_only) = (0, 0);
    for b in &a.decorators.bsps {
        for buffer in &b.buffers {
            for r in buffer.as_chunks::<16>().0 {
                records += 1;
                if r[13] == 0 && r[14] == 0 {
                    red_only += 1;
                }
            }
        }
    }
    let air = a.object_lights.iter().filter(|l| l.source == Halo4LightingSource::AirProbesAfterRays).count();
    eprintln!(
        "{name}: {placed} placed, {lit} lit, {without} without a sample; {red_only}/{records} red-only colours; {air}/{} objects on AirProbesAfterRays",
        a.object_lights.len()
    );
    (lit, without, red_only, records, air)
}

#[test]
fn valhalla_havok_environment() {
    let Some((mut kit, mut level)) = load() else { return };
    for w in level.warnings.iter().filter(|w| w.contains("havok") || w.contains("Havok")) {
        eprintln!("  warning: {w}");
    }

    // 1. The decode.
    let bsp = &level.collision.bsps[0];
    let env = &bsp.instances.havok;
    assert!(bsp.instances.havok_error.is_none(), "{:?}", bsp.instances.havok_error);
    let instances: usize = env.compounds.iter().map(|c| c.instances.len()).sum();
    let triangles: usize = env.compounds.iter().flat_map(|c| c.meshes.iter()).map(|m| m.triangles.len()).sum();
    eprintln!(
        "valhalla havok: {} compounds, {instances} instances, {triangles} triangles; {} prefab BSPs, {} placements",
        env.compounds.len(),
        env.prefabs.len(),
        env.placements.len()
    );
    assert_eq!(env.compounds.len(), 4);
    assert_eq!(instances, 16 + 2 + 237 + 579);
    assert!(!env.placements.is_empty() && !env.prefabs.is_empty(), "no prefab placed");
    assert!(level.collision.havok_filter.is_some());

    // 2. Rays down from the decorator placements.
    let layers = scenario_layers(&mut kit, &level, &mut Vec::new());
    let inputs = halo4_decorator_inputs_load(&mut kit, &layers);
    let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let axes = if inputs.axes.iter().any(|a| a.iter().all(|c| *c == 0.0)) { identity } else { inputs.axes };
    let flags = CollisionTestFlags::new(CollisionTestFlags::FRONT_FACING | CollisionTestFlags::IGNORE_INVISIBLE);
    let (mut tried, mut near, mut control_near) = (0usize, 0usize, 0usize);
    let mut example: Option<(f32, f32, Option<f32>)> = None;
    let (mut dz, mut cdz): (Vec<f32>, Vec<f32>) = (Vec::new(), Vec::new());
    let mut placements: Vec<([f32; 3], ())> = Vec::new();
    'sets: for set in &inputs.sets {
        let Some(def) = set.definition.as_ref() else { continue };
        for p in &set.placements {
            let Some(&(scale, ipos)) = def.type_meshes.get(usize::from(p.type_index)).and_then(|&m| usize::try_from(m).ok()).and_then(|m| def.instance_placements.get(m)) else {
                continue;
            };
            let (pos, _) = halo4_adjust_placement(p, scale, ipos, inputs.offset, axes);
            placements.push((pos, ()));
            let start = RealPoint3d { x: pos[0], y: pos[1], z: pos[2] + 1.0 };
            let v = RealVector3d { i: 0.0, j: 0.0, k: -2.0 };
            let hit = level.collision.test_vector_layer(level.active, start, v, flags, Some(LAYER_DECAL));
            let control = level.collision.test_vector(level.active, start, RealVector3d { i: 0.0, j: 0.0, k: -40.0 }, flags);
            tried += 1;
            dz.push(hit.map_or(f32::MAX, |h| (h.point.z - pos[2]).abs()));
            cdz.push(control.map_or(f32::MAX, |h| (h.point.z - pos[2]).abs()));
            if let Some(h) = hit
                && (h.point.z - pos[2]).abs() < TOLERANCE
            {
                near += 1;
                assert!(h.havok.is_some() && h.instance.is_some(), "a Havok hit carries its instance");
                if example.is_none() {
                    example = Some((pos[2], h.point.z, control.map(|c| c.point.z)));
                }
            }
            if control.is_some_and(|c| (c.point.z - pos[2]).abs() < TOLERANCE) {
                control_near += 1;
            }
            if tried >= 2000 {
                break 'sets;
            }
        }
    }
    let pct = |v: &mut Vec<f32>, q: f32| {
        v.sort_by(f32::total_cmp);
        v[((v.len() - 1) as f32 * q) as usize]
    };
    eprintln!(
        "rays down: {near}/{tried} meet an instance within {TOLERANCE} wu (control, structure only: {control_near}); |dz| p50 {} p90 {} (control p50 {} p90 {}); first: {example:?}",
        pct(&mut dz, 0.5),
        pct(&mut dz, 0.9),
        pct(&mut cdz, 0.5),
        pct(&mut cdz, 0.9)
    );
    // Particles (layer 2) meet the play-collision shell: most of the same
    // rays hit within half a unit.
    let particle_near = placements
        .iter()
        .filter(|(pos, _)| {
            let start = RealPoint3d { x: pos[0], y: pos[1], z: pos[2] + 1.0 };
            level
                .collision
                .test_vector_layer(level.active, start, RealVector3d { i: 0.0, j: 0.0, k: -2.0 }, flags, Some(LAYER_PARTICLE))
                .is_some_and(|h| h.havok.is_some() && (h.point.z - pos[2]).abs() < 0.5)
        })
        .count();
    eprintln!("particle rays: {particle_near}/{} meet the play collision within 0.5 wu", placements.len());
    assert!(particle_near * 100 >= placements.len() * 80, "particle rays: {particle_near}");
    assert!(tried >= 1000);
    assert!(near * 100 >= tried * 90, "only {near} of {tried} rays met the ground at the placement");
    assert!(control_near * 100 <= tried * 50, "the structure-only control met {control_near} of {tried}");

    // 2b. The albedo at those hits (`sample_diffuse_textures`): the
    // materials load, the hits' albedo varies and the desert reads warm
    // (mean red above mean blue). Control: the white fallback a material
    // without a `color_map` gets would give red = blue.
    let albedo = halo4_albedo_load(&mut kit, &level);
    let materials = albedo.bsps.iter().flat_map(|(_, v)| v.iter()).count();
    let loaded = albedo.bsps.iter().flat_map(|(_, v)| v.iter()).filter(|m| m.is_some()).count();
    let with_colour = albedo.bsps.iter().flat_map(|(_, v)| v.iter()).flatten().filter(|m| m.properties[0].is_some() || m.properties[2].is_some()).count();
    eprintln!("albedo: {loaded}/{materials} materials loaded, {with_colour} with a colour or blend map, {} bitmaps; warnings {:?}", albedo.textures.len(), albedo.warnings.iter().take(5).collect::<Vec<_>>());
    assert!(loaded * 10 >= materials * 9, "{loaded} of {materials} materials loaded");
    let mut sampling = halo4_sampling_load(&mut kit, &level, &[Halo4BspEntryLighting::default()]);
    sampling.albedo = Some(albedo);
    let mappings = level_sampling_load(&mut kit, &level, SamplingOptions { albedo: false });
    let (mut n, mut sum, mut distinct) = (0usize, [0.0f64; 3], Vec::<[u8; 3]>::new());
    for (pos, _) in placements.iter().take(500) {
        let start = RealPoint3d { x: pos[0], y: pos[1], z: pos[2] + 1.0 };
        let (_, sample) = halo4_sample(&level, &mappings, &sampling, start, RealVector3d { i: 0.0, j: 0.0, k: -2.0 });
        let Some(s) = sample.filter(|s| s.material.is_some()) else { continue };
        n += 1;
        for k in 0..3 {
            sum[k] += f64::from(s.albedo[k]);
            assert!((0.0..=1.0).contains(&s.albedo[k]), "albedo {:?}", s.albedo);
        }
        let q = s.albedo.map(|c| (c * 16.0) as u8);
        if !distinct.contains(&q) {
            distinct.push(q);
        }
    }
    let mean = sum.map(|v| v / n.max(1) as f64);
    eprintln!("albedo at {n} hits: mean {mean:?}, {} distinct (1/16 steps)", distinct.len());
    assert!(n >= 400 && distinct.len() >= 10 && mean[0] > mean[2], "albedo did not vary or is not warm");

    // 3 and 4. The bake and object lighting, then the control without the
    // Havok filter (rays fall back to the structure BSP).
    let options = Halo4AssemblyOptions::default();
    let with = halo4_level_assembly_with(&level, &mut kit, &options);
    let (lit, without, red_only, records, air) = summary("havok", &with);
    let filter = level.collision.havok_filter.take();
    let control = halo4_level_assembly_with(&level, &mut kit, &options);
    let (c_lit, c_without, c_red_only, c_records, c_air) = summary("control", &control);
    level.collision.havok_filter = filter;
    assert!(lit > 20_000 && c_lit > 20_000);
    assert!(c_without * 100 >= c_lit * 95, "the control should miss: {c_without}/{c_lit}");
    assert!(without * 100 <= lit * 5, "{without} of {lit} lit placements still have no sample");
    assert!(c_red_only * 100 >= c_records * 95, "the control should be red only: {c_red_only}/{c_records}");
    assert!(red_only * 100 <= records * 5, "{red_only} of {records} colours are red only");
    assert!(air < c_air, "AirProbesAfterRays: {air} with Havok, {c_air} without");
}
