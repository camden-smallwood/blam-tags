//! O-E's kit gates: ODST's level assembly.
//!
//! - `sc100` decorators: every BSP's packed + dropped equals the placements
//!   it examined; every instance decodes onto a placement of its set (its
//!   transformed position within the group's quantisation, its mesh byte
//!   the type's mesh, its scale from ODST's signed quaternion); reading the
//!   same bytes as Halo 3's unsigned `+127` quaternion must disagree; every
//!   instance lies inside its group's sphere, and half that radius must
//!   leave some out; nothing is lit.
//! - `sc100` object lighting: every object that does not search sideways
//!   gets exactly Halo 3's light (the order is the same); the sideways rays
//!   of every searching object whose radius is not 1 differ from Halo 3's.
//! - `sc100` assembly: one light and one VISR class per object, the vision
//!   mode from the rasterizer globals with its overlay post-processed, no
//!   SSAO.
//! - `l200` vision mode: the scenario's override wins.
//! - `h100` hub: the scripts name `sc_bsp_050`; the placements they create
//!   for the default zone set are added, all `not automatically` and in a
//!   script folder or name; with no script facts nothing is added.
//!
//! Kit root from `BLAM_TEST_ODSTEK` through `blam_tags::test_kits`. Release
//! only.

use std::collections::{BTreeMap, HashMap, HashSet};

use blam_sim::decorators::decorator_bake::decode_scale;
use blam_sim::decorators::decorator_build_odst::{
    odst_decode_position, odst_decode_quaternion, odst_decorator_build, odst_decorator_inputs_load, odst_placement_transform,
};
use blam_sim::geometry::geometry_sampling::{SamplingOptions, level_sampling_load};
use blam_sim::objects::object_placement::CreationOptions;
use blam_sim::render::render_objects_static_lighting::{object_light_rays, object_lighting_inputs_load, object_lighting_traced, placement_bounding_sphere};
use blam_sim::render::render_objects_static_lighting_odst::{odst_object_light_rays, odst_object_lighting_traced};
use blam_sim::scenario::scenario_level_assembly_odst::{
    ScriptFacts, odst_add_script_placed_objects, odst_level_assembly, odst_script_facts_load, odst_vision_mode_load,
};
use blam_sim::scenario::scenario_zone_state::{Level, level_load};
use blam_sim::tag_files::KitFolder;
use blam_tags::game::GameId;
use blam_tags::test_kits::{definitions_root, kit_tags};

const SC100: &str = "levels\\atlas\\sc100\\sc100";
const H100: &str = "levels\\atlas\\h100\\h100";
const L200: &str = "levels\\atlas\\l200\\l200";

fn kit() -> Option<KitFolder> {
    Some(KitFolder::new(GameId::Halo3Odst, kit_tags("BLAM_TEST_ODSTEK")?, definitions_root()))
}

fn load(path: &str) -> Option<(KitFolder, Level)> {
    let mut kit = kit()?;
    let level = level_load(&mut kit, path, None, &CreationOptions::default()).unwrap_or_else(|e| panic!("{path}: {e:?}"));
    eprintln!("{path}: {:?}, bsps {:#x}, {} objects of {} placements", level.selection, level.active.0, level.objects.len(), level.scenario.placements.len());
    Some((kit, level))
}

/// One set's transformed positions, scales and 1-wu grid.
type TransformedSet = (Vec<[f32; 3]>, Vec<f32>, HashMap<(i32, i32, i32), Vec<usize>>);

fn dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

#[test]
fn sc100_decorators_decode_back_to_their_placements() {
    let Some((mut kit, level)) = load(SC100) else { return };
    let inputs = odst_decorator_inputs_load(&mut kit, &level);
    let groups = odst_decorator_build(&level, &inputs);
    let examined: usize = inputs.sets.iter().filter(|s| s.definition.is_some()).map(|s| s.placements.len()).sum();
    let all: usize = inputs.sets.iter().map(|s| s.placements.len()).sum();
    eprintln!("  {} sets, {all} placements ({examined} with a definition), transform {:?}", inputs.sets.len(), inputs.transform);
    for w in &inputs.warnings {
        eprintln!("    warning: {w}");
    }
    assert!(examined > 0, "sc100 has decorator placements");

    // Each set's transformed positions on a 1-wu grid.
    let transformed: Vec<Option<TransformedSet>> = inputs
        .sets
        .iter()
        .map(|s| {
            let def = s.definition.as_ref()?;
            let mut pos = Vec::new();
            let mut scale = Vec::new();
            let mut grid: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::new();
            for (i, pl) in s.placements.iter().enumerate() {
                let mesh = def.type_meshes.get(usize::from(pl.type_index)).copied().unwrap_or(-1);
                let ip = usize::try_from(mesh).ok().and_then(|m| def.instance_placements.get(m)).copied().unwrap_or_default();
                let (p, sc) = odst_placement_transform(pl, &ip, &inputs.transform);
                grid.entry((p[0].floor() as i32, p[1].floor() as i32, p[2].floor() as i32)).or_default().push(i);
                pos.push(p);
                scale.push(sc);
            }
            Some((pos, scale, grid))
        })
        .collect();

    let (mut instances, mut matched, mut mesh_ok, mut scale_ok, mut scale_h3, mut in_sphere, mut out_half) = (0usize, 0, 0, 0, 0, 0, 0);
    for b in &groups.bsps {
        let packed: usize = b.clusters.iter().flatten().map(|g| usize::from(g.count)).sum();
        eprintln!(
            "  bsp {}: {} sets, {} groups, {packed} instances; dropped no leaf {}, bad type {}, owned {}",
            b.bsp,
            b.sets.len(),
            b.clusters.iter().map(Vec::len).sum::<usize>(),
            b.dropped_no_leaf,
            b.dropped_bad_type,
            b.dropped_owned
        );
        assert_eq!(packed + b.dropped_no_leaf + b.dropped_bad_type + b.dropped_owned, examined, "bsp {}: every placement accounted for", b.bsp);
        assert_eq!(b.lit, 0, "ODST lights no decorator");
        assert_eq!(b.buffers.len(), b.sets.len());
        for g in b.clusters.iter().flatten() {
            assert!(g.model_start_index.is_empty(), "ODST's build writes no per-mesh starts");
            let si = b.sets[usize::from(g.set)];
            let set = &inputs.sets[si];
            let def = set.definition.as_ref().expect("a packed set has a definition");
            let (pos, scale, grid) = transformed[si].as_ref().expect("transformed");
            let buffer = &b.buffers[usize::from(g.buffer)];
            let tolerance = g.bounds_scale.iter().fold(0.0f32, |a, &s| a.max(s)) * 2.0 + 1e-4;
            for k in 0..usize::from(g.count) {
                let at = g.byte_offset as usize + 16 * k;
                let bytes: [u8; 16] = buffer[at..at + 16].try_into().expect("16 bytes");
                instances += 1;
                let p = odst_decode_position(&bytes, g);
                if dist(p, g.center) <= g.radius + 1e-3 {
                    in_sphere += 1;
                }
                if dist(p, g.center) > g.radius * 0.5 {
                    out_half += 1;
                }
                let cell = (p[0].floor() as i32, p[1].floor() as i32, p[2].floor() as i32);
                let mut best: Option<(usize, f32)> = None;
                for dx in -1..=1 {
                    for dy in -1..=1 {
                        for dz in -1..=1 {
                            for &i in grid.get(&(cell.0 + dx, cell.1 + dy, cell.2 + dz)).into_iter().flatten() {
                                let d = dist(p, pos[i]);
                                if best.is_none_or(|(_, bd)| d < bd) {
                                    best = Some((i, d));
                                }
                            }
                        }
                    }
                }
                let Some((i, _)) = best.filter(|&(_, d)| d <= tolerance) else { continue };
                matched += 1;
                let pl = &set.placements[i];
                if def.type_meshes.get(usize::from(pl.type_index)).is_some_and(|&m| m as u8 == bytes[7]) {
                    mesh_ok += 1;
                }
                let q = odst_decode_quaternion(&bytes);
                let s = 2.0 * q.iter().map(|c| c * c).sum::<f32>();
                if (s - scale[i]).abs() <= 0.06 {
                    scale_ok += 1;
                }
                if (decode_scale(&bytes) - scale[i]).abs() <= 0.06 {
                    scale_h3 += 1;
                }
            }
        }
    }
    eprintln!(
        "  {instances} instances: {matched} onto a placement, mesh {mesh_ok}, scale {scale_ok} (Halo 3's reading {scale_h3}), in sphere {in_sphere}, outside half {out_half}"
    );
    assert!(instances > 0);
    assert!(matched * 100 >= instances * 99, "instances decode onto placements");
    assert_eq!(mesh_ok, matched, "the mesh byte is the type's mesh");
    assert!(scale_ok * 100 >= matched * 99, "the signed quaternion carries the scale");
    assert!(scale_h3 * 10 < matched, "Halo 3's unsigned reading must disagree");
    assert_eq!(in_sphere, instances, "every instance inside its group's sphere");
    assert!(out_half > 0, "half the radius must leave instances out");
}

#[test]
fn sc100_object_lighting_differs_from_halo3_only_in_the_sideways_rays() {
    let Some((mut kit, level)) = load(SC100) else { return };
    let sampling = level_sampling_load(&mut kit, &level, SamplingOptions::default());
    let inputs = object_lighting_inputs_load(&mut kit, &level);
    let (mut plain, mut sideways, mut scaled, mut rays_differ, mut light_differs) = (0usize, 0usize, 0usize, 0usize, 0usize);
    let mut sources: BTreeMap<String, usize> = BTreeMap::new();
    for o in &level.objects {
        let def = inputs.definitions.get(o.placement as usize).copied().flatten().unwrap_or_default();
        let odst = odst_object_lighting_traced(&level, &sampling, &inputs, o);
        *sources.entry(format!("{:?}", odst.1)).or_default() += 1;
        let h3 = object_lighting_traced(&level, &sampling, &inputs, o);
        if !def.search_cardinal_on_failure {
            plain += 1;
            assert_eq!(odst, h3, "placement {}: ODST matches Halo 3 without sideways rays", o.placement);
            continue;
        }
        sideways += 1;
        let (_, radius) = placement_bounding_sphere(&level.scenario.placements[o.placement as usize]);
        if (radius - 1.0).abs() > 1e-3 && radius > 0.05 {
            scaled += 1;
            if odst_object_light_rays(&level, &inputs, o) != object_light_rays(&level, &inputs, o) {
                rays_differ += 1;
            }
        }
        if odst != h3 {
            light_differs += 1;
        }
    }
    eprintln!("  {plain} plain objects equal to Halo 3; {sideways} search sideways, {scaled} of radius ≠ 1 ({rays_differ} rays differ, {light_differs} lights differ); sources {sources:?}");
    assert!(plain > 0);
    assert_eq!(rays_differ, scaled, "ODST scales the sideways rays by the radius");
}

#[test]
fn sc100_assembles() {
    let Some((mut kit, level)) = load(SC100) else { return };
    let a = odst_level_assembly(&level, &mut kit);
    assert_eq!(a.assembly.object_lights.len(), level.objects.len());
    assert_eq!(a.visr_classes.len(), level.objects.len());
    assert_eq!(a.assembly.decorators.bsps.iter().map(|b| b.lit).sum::<usize>(), 0);
    assert!(a.assembly.camera_fx.tags.iter().all(|t| t.settings.ssao.is_none() && t.settings.lightshafts.is_none()));
    let mut classes: BTreeMap<String, usize> = BTreeMap::new();
    for c in &a.visr_classes {
        *classes.entry(format!("{c:?}")).or_default() += 1;
    }
    let vm = a.vision_mode.as_ref().expect("sc100 has a vision mode through the rasterizer globals");
    eprintln!(
        "  vision mode {} (scenario {}), overlay {:?}, mask {:?}, alphas {:?}; classes {classes:?}; steps {:?}",
        vm.tag.path,
        vm.from_scenario,
        vm.camera_fx_overlay.as_ref().map(|o| (o.tag.path.as_str(), &o.filled)),
        vm.settings.mask_bitmap.as_ref().map(|r| r.path.as_str()),
        vm.settings.classes.iter().map(|c| c.alpha).collect::<Vec<_>>(),
        a.assembly.steps
    );
    for w in &a.assembly.warnings {
        eprintln!("    warning: {w}");
    }
    assert!(!vm.from_scenario, "sc100 has no override");
    assert!(vm.tag.path.eq_ignore_ascii_case("globals\\default_vision_mode"), "{}", vm.tag.path);
}

#[test]
fn l200_vision_mode_is_the_scenario_override() {
    let Some(mut kit) = kit() else { return };
    let mut warnings = Vec::new();
    let vm = odst_vision_mode_load(&mut kit, L200, GameId::Halo3Odst, &mut warnings).expect("l200 vision mode");
    eprintln!("  l200: {} (scenario {}), overlay {:?}; {warnings:?}", vm.tag.path, vm.from_scenario, vm.camera_fx_overlay.as_ref().map(|o| o.tag.path.as_str()));
    assert!(vm.from_scenario);
    assert!(vm.tag.path.eq_ignore_ascii_case("fx\\screen_fx\\vision_mode\\vision_mode_l200"), "{}", vm.tag.path);
}

#[test]
fn h100_hub_gets_its_script_placed_objects() {
    let Some((mut kit, mut level)) = load(H100) else { return };
    let mut warnings = Vec::new();
    let facts = odst_script_facts_load(&mut kit, H100, &mut warnings);
    eprintln!(
        "  {} sources: {} folders, {} names, allegiances {:?}; {warnings:?}",
        facts.sources,
        facts.created_folders.len(),
        facts.created_names.len(),
        facts.allegiances
    );
    assert!(facts.created_folders.iter().any(|f| f.eq_ignore_ascii_case("sc_bsp_050")), "the hub scripts create sc_bsp_050");
    let automatic = level.objects.len();

    // The disagreeing case: no script facts, nothing added.
    let none = odst_add_script_placed_objects(&mut level, &ScriptFacts::default());
    assert_eq!((none.candidates, none.added, level.objects.len()), (0, 0, automatic));

    let r = odst_add_script_placed_objects(&mut level, &facts);
    eprintln!(
        "  automatic {automatic}; script folders {} (missing {:?}), names {}; {} candidates, {} added → {} objects",
        r.folders.len(),
        r.missing_folders,
        r.names.len(),
        r.candidates,
        r.added,
        level.objects.len()
    );
    assert!(r.added > 0, "the default zone set gets script-placed objects");
    assert_eq!(level.objects.len(), automatic + r.added);
    let folders: HashSet<u16> = r.folders.iter().copied().collect();
    let names: HashSet<u16> = r.names.iter().copied().collect();
    let mut seen = HashSet::new();
    for o in &level.objects {
        assert!(seen.insert(o.placement), "placement {} created twice", o.placement);
    }
    let added = level.objects.iter().filter(|o| level.scenario.placements[o.placement as usize].flags.not_automatically).count();
    assert_eq!(added, r.added, "only not-automatically placements were added");
    for o in &level.objects {
        let p = &level.scenario.placements[o.placement as usize];
        if p.flags.not_automatically {
            assert!(p.editor_folder.is_some_and(|f| folders.contains(&f)) || p.name.is_some_and(|n| names.contains(&n)));
        }
    }
    assert!(level.objects.windows(2).all(|w| w[0].placement < w[1].placement), "objects stay in placement order");
}
