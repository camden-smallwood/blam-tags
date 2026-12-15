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
//! - `h100` hub: no scripts run, so only automatic placements are created
//!   (the hub holds `not automatically` ones that must stay out).
//!
//! Kit root from `BLAM_TEST_ODSTEK` through `blam_tags::test_kits`. Release
//! only.

use std::collections::{BTreeMap, HashMap};

use blam_sim::decorators::decorator_bake::decode_scale;
use blam_sim::decorators::decorator_build_odst::{
    odst_decode_position, odst_decode_quaternion, odst_decorator_build, odst_decorator_inputs_load, odst_placement_transform,
};
use blam_sim::geometry::geometry_sampling::{SamplingOptions, level_sampling_load};
use blam_sim::objects::object_placement::CreationOptions;
use blam_sim::render::render_objects_static_lighting::{object_light_rays, object_lighting_inputs_load, object_lighting_traced, placement_bounding_sphere};
use blam_sim::render::render_objects_static_lighting_odst::{odst_object_light_rays, odst_object_lighting_traced};
use blam_sim::scenario::scenario_level_assembly::AssemblyOptions;
use blam_sim::scenario::scenario_level_assembly_odst::{odst_level_assembly, odst_level_assembly_with, odst_vision_mode_load};
use blam_sim::scenario::scenario_zone_state::{Level, level_load};
use blam_sim::tag_files::BackendTags;
use blam_tags::game::GameId;
use blam_tags::test_kits::{definitions_root, kit_tags};

const SC100: &str = "levels\\atlas\\sc100\\sc100";
const H100: &str = "levels\\atlas\\h100\\h100";
const L200: &str = "levels\\atlas\\l200\\l200";

fn kit() -> Option<BackendTags> {
    Some(BackendTags::kit_folder(GameId::Halo3Odst, kit_tags("BLAM_TEST_ODSTEK")?, definitions_root()))
}

fn load(path: &str) -> Option<(BackendTags, Level)> {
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
    // The decorators light where the BSP has a lightmap and
    // `light_decorators` is on (`odst_decorators_light`, the game's
    // `structure_bsp_light_decorators_from_scenario` `0x14092CAA0`).
    // Control: with `light_decorators` off none is lit.
    let lit: usize = a.assembly.decorators.bsps.iter().map(|b| b.lit).sum();
    eprintln!("  decorators lit {lit}");
    if level.bsps.iter().any(|b| b.lightmap.is_some()) {
        assert!(lit > 0, "a lightmapped BSP lights its decorators");
        let off = AssemblyOptions { object_lighting: false, decals: false, light_decorators: false, ..AssemblyOptions::default() };
        let unlit = odst_level_assembly_with(&level, &mut kit, &off);
        assert_eq!(unlit.assembly.decorators.bsps.iter().map(|b| b.lit).sum::<usize>(), 0, "light_decorators off lights none");
        let placed = |d: &blam_sim::decorators::decorator_bake::DecoratorGroups| d.bsps.iter().flat_map(|b| &b.clusters).flatten().map(|g| usize::from(g.count)).sum::<usize>();
        assert!(placed(&unlit.assembly.decorators) > 0, "unlit, the decorators are still placed");
    }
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
fn h100_hub_opens_with_its_automatic_placements_alone() {
    // No scripts run (the owner's decision): the hub holds what its
    // scenario places automatically, nothing a script would create.
    let Some((_kit, level)) = load(H100) else { return };
    let scripted = level.objects.iter().filter(|o| level.scenario.placements[o.placement as usize].flags.not_automatically).count();
    let held = level.scenario.placements.iter().filter(|p| p.flags.not_automatically).count();
    eprintln!("  h100: {} objects created, {scripted} of them `not automatically`; {held} such placements left out", level.objects.len());
    assert!(!level.objects.is_empty(), "the hub has automatic placements");
    assert!(held > 0, "the hub holds placements only a script would create (the case that must stay out)");
    assert_eq!(scripted, 0, "no `not automatically` placement is created");
}

/// `h100`'s decorators lit as ODST lights them on the lightmap's
/// activation (`structure_bsp_light_decorators_from_scenario`
/// `0x14092CAA0`). Before it, bytes 12–15 hold the sRGB tint and the
/// ground tint, which the shader reads as RGBE (`rgb/255 · 2^(a/4 −
/// 31.75)`): the hub's floor litter (`hub_garbage_bits`, ground tint 138)
/// read 2^2.75 ≈ 6.7 × its tint, the user's glowing white cards. Lit, the
/// same instances read their lightmap's light × albedo: the night hub's
/// litter is dim. The control is the unlit build read the same way. Unlit
/// (`light_decorators` off) each instance's colour is its linear tint.
#[test]
fn h100_decorators_are_lit_before_they_draw() {
    use blam_sim::decorators::decorator_bake::{decode_rgbe, srgb_to_linear};
    use blam_sim::decorators::decorator_build_odst::odst_decorators_light;
    let Some((mut kit, level)) = load(H100) else { return };
    let sampling = level_sampling_load(&mut kit, &level, SamplingOptions::default());
    let inputs = odst_decorator_inputs_load(&mut kit, &level);
    let built = odst_decorator_build(&level, &inputs);
    let mut lit = built.clone();
    odst_decorators_light(&level, &sampling, &inputs, &mut lit, true);
    let mut unlit = built.clone();
    odst_decorators_light(&level, &sampling, &inputs, &mut unlit, false);

    let is_litter = |si: usize| inputs.sets[si].set.as_ref().is_some_and(|r| r.path.ends_with("hub_garbage_bits"));
    let brightest = |c: [f32; 3]| c[0].max(c[1]).max(c[2]);
    let median = |mut v: Vec<f32>| {
        v.sort_by(f32::total_cmp);
        v.get(v.len() / 2).copied().unwrap_or(f32::NAN)
    };
    let (mut before, mut after) = (Vec::new(), Vec::new());
    let (mut total_lit, mut removed, mut sorted_groups) = (0usize, 0usize, 0usize);
    for (b, l) in built.bsps.iter().zip(&lit.bsps) {
        let has_lightmap = level.bsps.iter().any(|x| x.index == b.bsp && x.lightmap.is_some());
        let n_built: usize = b.clusters.iter().flatten().map(|g| usize::from(g.count)).sum();
        let n_lit: usize = l.clusters.iter().flatten().map(|g| usize::from(g.count)).sum();
        eprintln!("  bsp {}: lightmap {has_lightmap}, built {n_built}, kept {n_lit}, lit {}, removed {}", b.bsp, l.lit, l.unlit_removed);
        assert_eq!(n_lit + l.unlit_removed, n_built, "bsp {}: every instance kept or removed", b.bsp);
        if has_lightmap {
            assert_eq!(l.lit, n_lit, "bsp {}: every kept instance lit", b.bsp);
        }
        total_lit += l.lit;
        removed += l.unlit_removed;
        for (gb, gl) in b.clusters.iter().flatten().zip(l.clusters.iter().flatten()) {
            let si = b.sets[usize::from(gb.set)];
            let def = inputs.sets[si].definition.as_ref().expect("a definition");
            let at = |buf: &[u8], k: usize| -> [u8; 16] { buf[gb.byte_offset as usize + 16 * k..][..16].try_into().unwrap() };
            let lbuf = &l.buffers[usize::from(gl.buffer)];
            if def.valid_count > 1 && gl.count > 0 {
                sorted_groups += 1;
                assert_eq!(gl.model_start_index.len(), def.valid_count - 1);
                let meshes: Vec<u8> = (0..usize::from(gl.count)).map(|k| at(lbuf, k)[7]).collect();
                assert!(meshes.windows(2).all(|w| w[0] <= w[1]), "sorted by mesh");
                for (j, &start) in gl.model_start_index.iter().enumerate() {
                    assert_eq!(usize::from(start), meshes.iter().position(|&m| usize::from(m) > j).unwrap_or(meshes.len()));
                }
            }
            if is_litter(si) && has_lightmap {
                let bbuf = &b.buffers[usize::from(gb.buffer)];
                before.extend((0..usize::from(gb.count)).map(|k| brightest(decode_rgbe(at(bbuf, k)[12..16].try_into().unwrap()))));
                after.extend((0..usize::from(gl.count)).map(|k| brightest(decode_rgbe(at(lbuf, k)[12..16].try_into().unwrap()))));
            }
        }
        // Unlit: the linear tint, packed.
        for (gb, gu) in b.clusters.iter().flatten().zip(unlit.bsps.iter().find(|u| u.bsp == b.bsp).unwrap().clusters.iter().flatten()) {
            assert_eq!(gb.count, gu.count, "unlit removes nothing");
            let ub = &unlit.bsps.iter().find(|u| u.bsp == b.bsp).unwrap().buffers[usize::from(gu.buffer)];
            let bb = &b.buffers[usize::from(gb.buffer)];
            for k in 0..usize::from(gu.count).min(8) {
                // Sorting moves instances; compare the first group member's
                // tint by matching its position words.
                let u: [u8; 16] = ub[gu.byte_offset as usize + 16 * k..][..16].try_into().unwrap();
                let Some(o) = (0..usize::from(gb.count)).map(|j| -> [u8; 16] { bb[gb.byte_offset as usize + 16 * j..][..16].try_into().unwrap() }).find(|o| o[..6] == u[..6] && o[8..12] == u[8..12]) else {
                    continue;
                };
                let got = decode_rgbe(u[12..16].try_into().unwrap());
                for c in 0..3 {
                    let want = srgb_to_linear(f32::from(o[12 + c]) / 255.0);
                    assert!((got[c] - want).abs() <= want.max(1.0 / 255.0) * 0.02 + 1.0 / 255.0, "unlit colour {got:?} is the linear tint of {:?}", &o[12..15]);
                }
            }
        }
    }
    let (mb, ma) = (median(before.clone()), median(after.clone()));
    eprintln!("  lit {total_lit}, removed {removed}, {sorted_groups} groups sorted; litter brightest channel median: built {mb:.3} ({} instances), lit {ma:.3} ({})", before.len(), after.len());
    assert!(total_lit > 0, "the hub's decorators are lit");
    assert!(!after.is_empty(), "the hub's litter is lit");
    assert!(mb >= 4.0, "the control: the unlit bytes read as RGBE glow ({mb})");
    assert!(ma < 1.0, "lit, the night hub's litter is dim ({ma})");
}
