//! Halo 4's merges against the kit: the prefab merge (each merged instance
//! against the lightmap tag's record at the same index, the lightmap's
//! validity before and after), the instance-group rebuild (the prefab-free
//! level BSPs get their stored groups back), and the `structure_meta`
//! merge (m80's structure objects become placements, its markers flags).
//! Each gate has a case that must disagree.
//!
//! Kit root from `BLAM_TEST_H4EK`, through `blam_tags::test_kits::kit_tags`.
//! Release only.

use std::path::{Path, PathBuf};

use blam_sim::objects::object_placement::ObjectType;
use blam_sim::scenario::scenario::{ObjectIdSource, ScenarioModel};
use blam_sim::scenario::scenario_constants::PlacementSlot;
use blam_sim::scenario::scenario_lightmap::{LightmapBsp, lightmap_bsp_validity};
use blam_sim::structures::structure_instance_groups_halo4::{InstanceGroups, structure_instance_groups_build_halo4};
use blam_sim::structures::structure_prefabs_halo4::{PrefabReferenceOutcome, structure_prefab_merge_halo4};
use blam_sim::structures::structures::StructureBspModel;
use blam_sim::tag_files::{TagKit, TagLoadError};
use blam_tags::game::GameId;
use blam_tags::math::RealQuaternion;
use blam_tags::math::matrix_math::quaternion_basis;
use blam_tags::math::matrix_math::quaternion_to_euler_angles;
use blam_tags::math::matrix_math::rotation_to_angles;
use blam_tags::tag_file_backends::TagSource;
use blam_tags::test_kits::{definitions_root, kit_tags};

/// The kit, and its `tags` folder.
fn kit() -> Option<(TagKit, PathBuf)> {
    let root = kit_tags("BLAM_TEST_H4EK")?;
    let definitions_root = definitions_root();
    let source = TagSource::LooseFolder { root: root.clone(), game: Some(GameId::Halo4), definitions_root: definitions_root.clone() };
    Some((TagKit::of_source(&source, &definitions_root), root))
}

/// Every level BSP of the kit as a tag path (`\`, no extension): every
/// `.scenario_structure_bsp` without a `.prefab` of the same stem (a prefab
/// body), sorted.
fn level_bsps(tags: &Path) -> Vec<String> {
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
        let Ok(entries) = std::fs::read_dir(dir) else { return };
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir() {
                walk(&p, out);
            } else if p.extension().is_some_and(|x| x == "scenario_structure_bsp") && !p.with_extension("prefab").exists() {
                out.push(p);
            }
        }
    }
    let mut files = Vec::new();
    walk(tags, &mut files);
    let mut out: Vec<String> = files
        .iter()
        .filter_map(|f| f.strip_prefix(tags).ok())
        .map(|r| r.with_extension("").to_string_lossy().replace('/', "\\"))
        .collect();
    out.sort();
    out
}

/// The groups of `a` and `b` agree: the same members in the same order, the
/// same clusters, and spheres within `tol` (relative past 1).
fn groups_agree(a: &InstanceGroups, b: &InstanceGroups, tol: f32) -> Result<f32, String> {
    if a.groups.len() != b.groups.len() {
        return Err(format!("{} groups against {}", a.groups.len(), b.groups.len()));
    }
    let mut worst = 0f32;
    for (g, (x, y)) in a.groups.iter().zip(&b.groups).enumerate() {
        if x.instances != y.instances {
            return Err(format!("group {g}: members {:?} against {:?}", x.instances, y.instances));
        }
        if x.cluster_count != y.cluster_count || x.decorator_type != y.decorator_type {
            return Err(format!("group {g}: clusters/decorator {}/{} against {}/{}", x.cluster_count, x.decorator_type, y.cluster_count, y.decorator_type));
        }
        for (u, v) in [
            (x.center.x, y.center.x),
            (x.center.y, y.center.y),
            (x.center.z, y.center.z),
            (x.radius, y.radius),
            (x.minimum_centrifugal_distance, y.minimum_centrifugal_distance),
        ] {
            let d = (u - v).abs() / u.abs().max(1.0);
            worst = worst.max(d);
            if d > tol {
                return Err(format!("group {g}: sphere value {u} against {v}"));
            }
        }
    }
    // Stored cluster lists exist for every cluster; compare those with groups.
    for (c, (x, y)) in a.cluster_groups.iter().zip(&b.cluster_groups).enumerate() {
        if x != y {
            return Err(format!("cluster {c}: groups {x:?} against {y:?}"));
        }
    }
    Ok(worst)
}

fn grouped_instances(groups: &InstanceGroups) -> usize {
    groups.groups.iter().map(|group| group.instances.len()).sum()
}

/// The prefab merge against the lightmap records, and the group rebuild
/// against the stored groups of prefab-free BSPs, over every level BSP.
#[test]
fn halo4_level_bsps_merge_prefabs_and_rebuild_instance_groups() {
    let Some((kit, folder)) = kit() else { return };
    let bsps = level_bsps(&folder);
    eprintln!("{} level bsps", bsps.len());

    let (mut merged_bsps, mut merged_match, mut instances, mut instances_match) = (0, 0, 0usize, 0usize);
    let (mut valid_before, mut valid_after, mut checksum_ok) = (0, 0, 0);
    let (mut free_bsps, mut free_match) = (0, 0);
    let mut free_failures = Vec::new();
    let mut merge_failures = Vec::new();
    let mut stale_seen = false;
    let mut shuffled_disagreed = false;
    let mut worst_sphere = 0f32;
    let mut dangling = 0usize;
    let mut cinema_only = Vec::new();

    for path in &bsps {
        // A job for each BSP: its prefabs' tags go with it.
        let tags = kit.tags();
        let unmerged = match tags.runtime::<StructureBspModel>(("scenario_structure_bsp", path.as_str()), &()) {
            Ok(structure) => structure,
            Err(error @ TagLoadError::NotUsable { .. }) => {
                merge_failures.push(error.to_string());
                continue;
            }
            Err(_) => continue,
        };
        let Some((mut model, merge)) = structure_prefab_merge_halo4(&tags, &unmerged, &unmerged.parts.collision) else {
            merge_failures.push(format!("{path}: no prefab merge for Halo 4"));
            continue;
        };
        if !merge.ran {
            continue;
        }
        let missing = InstanceGroups::default();
        let stored = unmerged.instance_groups.as_deref().unwrap_or(&missing);
        dangling += merge.references.iter().filter(|r| matches!(r.outcome, PrefabReferenceOutcome::NoPrefab | PrefabReferenceOutcome::NoBsp)).count();
        cinema_only.extend(model.instances.iter().filter(|i| i.flags.cinema_only).map(|i| format!("{path}: {}", i.name)));

        if merge.own.external_references > 0 {
            // The merged instances against the lightmap's records.
            let lbsp = ("scenario_lightmap_bsp_data", path.as_str());
            let (Ok(tag), Ok(lbsp)) = (tags.raw(lbsp), tags.runtime::<LightmapBsp>(lbsp, &())) else { continue };
            merged_bsps += 1;
            let records: Vec<(i64, [f32; 3])> = tag
                .root()
                .elements("instances")
                .iter()
                .map(|r| {
                    let p = r.read_point3d("instance world-space position");
                    (r.int_or("mesh index", -1), [p.x, p.y, p.z])
                })
                .collect();
            let mut ok = records.len() == model.instances.len();
            let mut first_bad = None;
            for (i, (inst, (mesh, at))) in model.instances.iter().zip(&records).enumerate() {
                instances += 1;
                let c = inst.world_sphere_center;
                let near = (c.x - at[0]).abs() <= 1e-3 && (c.y - at[1]).abs() <= 1e-3 && (c.z - at[2]).abs() <= 1e-3;
                let same_mesh = inst.mesh.map(i64::from) == Some(*mesh);
                if near && same_mesh {
                    instances_match += 1;
                } else {
                    ok = false;
                    first_bad.get_or_insert(format!("instance {i}: mesh {:?} at {c:?} against {mesh} at {at:?}", inst.mesh));
                }
            }
            if ok {
                merged_match += 1;
            } else {
                merge_failures.push(format!(
                    "{path}: {} merged instances against {} records; {}",
                    model.instances.len(),
                    records.len(),
                    first_bad.unwrap_or_default()
                ));
            }
            // Validity: never before the merge, after it wherever the checksum
            // holds.
            let before = lightmap_bsp_validity(&unmerged, &lbsp);
            let after = lightmap_bsp_validity(&model, &lbsp);
            valid_before += usize::from(before.per_pixel_valid(GameId::Halo4));
            if after.checksum {
                checksum_ok += 1;
                if after.mesh_count && after.instance_count && after.compression_count && after.material_count {
                    valid_after += 1;
                } else {
                    merge_failures.push(format!("{path}: after the merge {after:?}"));
                }
            }
            // The stored groups are stale once prefabs merge: they name none
            // of the prefab instances.
            let rebuilt = structure_instance_groups_build_halo4(&mut model, &merge);
            if grouped_instances(&rebuilt) > grouped_instances(stored) {
                stale_seen = true;
            }
        } else {
            // A prefab-free BSP: the rebuild must give the stored groups back.
            free_bsps += 1;
            let rebuilt = structure_instance_groups_build_halo4(&mut model, &merge);
            match groups_agree(&rebuilt, stored, 1e-3) {
                Ok(w) => {
                    free_match += 1;
                    worst_sphere = worst_sphere.max(w);
                }
                Err(e) => free_failures.push(format!("{path}: {e}")),
            }
            // The disagreeing case: two instances in different groups swap
            // sphere centres; the rebuild must change.
            if !shuffled_disagreed && rebuilt.groups.len() >= 2 {
                let (a, b) = (rebuilt.groups[0].instances[0] as usize, rebuilt.groups[rebuilt.groups.len() - 1].instances[0] as usize);
                let mut shuffled = StructureBspModel::clone(&unmerged);
                let ca = shuffled.instances[a].world_sphere_center;
                shuffled.instances[a].world_sphere_center = shuffled.instances[b].world_sphere_center;
                shuffled.instances[b].world_sphere_center = ca;
                let regrouped = structure_instance_groups_build_halo4(&mut shuffled, &merge);
                if groups_agree(&regrouped, stored, 1e-3).is_err() {
                    shuffled_disagreed = true;
                }
            }
        }
    }

    eprintln!(
        "prefab merge: {merged_match} of {merged_bsps} bsps, {instances_match} of {instances} instances match the lightmap records \
         (research: 217 of 217, 186,198 of 186,198); {dangling} references dangle (research: 139)"
    );
    eprintln!("lightmap validity: {valid_before} valid before the merge; {valid_after} of {checksum_ok} with a matching checksum valid after");
    eprintln!("instance groups: {free_match} of {free_bsps} prefab-free bsps rebuild their stored groups; worst sphere difference {worst_sphere:e}");
    eprintln!("cinema only: {cinema_only:?}");
    for f in merge_failures.iter().chain(&free_failures).take(20) {
        eprintln!("  {f}");
    }
    assert!(merged_bsps > 0 && free_bsps > 0, "no H4 level bsps read");
    assert!(merge_failures.is_empty(), "{} merge failures", merge_failures.len());
    assert!(free_failures.is_empty(), "{} group failures", free_failures.len());
    assert_eq!(valid_before, 0, "a lightmap valid before its prefabs merged");
    assert!(stale_seen, "no BSP's stored groups were stale after the merge");
    assert!(shuffled_disagreed, "swapping two instances' spheres left the groups as stored");
    // The one piece of the kit that only a cinematic shows gets the flag from
    // its reference.
    assert!(cinema_only.iter().any(|piece| piece.contains("infinity_unsc_terminal_0021")), "a prefab's piece lost `cinema only`");
}

/// m80's structure objects, markers and cones reach the scenario
/// (`ScenarioModel::load` runs the merge for Halo 4).
#[test]
fn halo4_structure_meta_merges_objects_markers_and_cones() {
    let Some((kit, _)) = kit() else { return };
    let tags = kit.tags();
    let path = "environments\\solo\\m80_delta\\m80_delta";
    let m = ScenarioModel::load(&tags, path).unwrap_or_else(|e| panic!("{path}: {e:?}"));
    let merge = m.structure_meta.as_deref().expect("a Halo 4 scenario has its structure_meta merge");
    let door = "door_airlock_one_enter_maya";
    // The disagreeing case: the loose tags themselves (every placement the
    // merge did not add) hold no structure placement and do not place the
    // door.
    let loose: Vec<PlacementSlot> =
        m.placements.living().filter(|(_, p)| p.id_source != Some(ObjectIdSource::Structure)).map(|(slot, _)| slot).collect();
    assert_eq!(m.placements.living_count() - loose.len(), merge.placements_added, "structure placements not from the merge");
    assert!(
        !loose.iter().any(|&slot| m.placements[slot].name.is_some_and(|n| m.object_names[usize::from(n)].name == door)),
        "{door} placed by the loose tags"
    );
    let flags_before = m.cutscene_flags.len() - merge.flags_added;

    // What the smet tags hold, read directly.
    let (mut objects, mut markers, mut cones) = (0usize, 0usize, 0usize);
    for metadata in m.bsps.iter().filter_map(|bsp| bsp.structure_metadata.as_ref()) {
        let Ok(tag) = tags.raw(metadata) else { continue };
        let root = tag.root();
        objects += root.elements("Objects").len();
        markers += root.elements("Effects markers").len();
        cones += root.elements("Light Cones").len();
    }

    eprintln!(
        "m80: {} smet tags; {} placements added ({objects} objects), {} names, {} duplicate; {} flags ({markers} markers, {cones} cones): \
         {} effects, {} lens flares, {} bare; {} light cones; {} airprobes; warnings {:?}",
        merge.tags_read,
        merge.placements_added,
        merge.names_added,
        merge.duplicate_names,
        merge.flags_added,
        merge.attached_effects.len(),
        merge.attached_lens_flares.len(),
        merge.bare_markers,
        merge.light_cones.len(),
        merge.airprobes.len(),
        merge.warnings
    );
    assert!(objects > 0, "m80's smet tags hold no objects");
    assert_eq!(merge.placements_added, objects);
    assert_eq!(merge.flags_added, markers + cones);
    assert_eq!(merge.attached_effects.len() + merge.attached_lens_flares.len() + merge.bare_markers, markers);
    assert_eq!(merge.light_cones.len(), cones);

    // The placements stay in creation order, and every name points back.
    let order = ObjectType::creation_order(m.game);
    let ranks: Vec<usize> = m.placements.living().map(|(_, p)| order.iter().position(|&o| o == p.kind).unwrap_or(order.len())).collect();
    assert!(ranks.windows(2).all(|w| w[0] <= w[1]), "placements out of creation order");
    for (slot, p) in m.placements.living() {
        if let Some(n) = p.name {
            let name = &m.object_names[usize::from(n)];
            assert_eq!(name.placement, Some(slot.0), "name {} of {slot:?}", name.name);
        }
    }
    let named = m.object_names.iter().find(|n| n.name == door).unwrap_or_else(|| panic!("{door} not named"));
    let p = &m.placements[PlacementSlot(named.placement.expect("the door's placement"))];
    assert_eq!(p.kind, ObjectType::Machine);
    assert_eq!(p.id_source, Some(ObjectIdSource::Structure));
    let airlock = m.bsps.iter().position(|b| b.structure.as_ref().is_some_and(|r| r.path.ends_with("12_airlock_one")));
    assert_eq!(p.origin_bsp.map(usize::from), airlock);
    assert!(p.flags.lock_transform_to_env_object);
    // Every flag an attached block names is one the merge added.
    assert!(merge.attached_effects.iter().chain(&merge.attached_lens_flares).all(|a| (a.flag as usize) >= flags_before && (a.flag as usize) < m.cutscene_flags.len()));
}

/// The cutscene-flag facing (`quaternion_to_euler_angles`) against the
/// placement rotation (quaternion → matrix → angles): one rotation about a
/// single axis gives the same angles, and in general the facing is the
/// matrix path's angles of the conjugate, negated (both functions read from
/// the binary; they order the rotations differently). The disagreeing case:
/// the matrix path of the quaternion itself differs.
#[test]
fn halo4_quaternion_angles_agree() {
    let wrap = |x: f32| {
        let t = x.rem_euclid(std::f32::consts::TAU);
        t.min(std::f32::consts::TAU - t)
    };
    let diff = |a: blam_tags::math::RealEulerAngles3d, b: blam_tags::math::RealEulerAngles3d| wrap(a.yaw - b.yaw).max(wrap(a.pitch - b.pitch)).max(wrap(a.roll - b.roll));
    // A yaw of 0.7 about z.
    let (s, c) = (0.35f32.sin(), 0.35f32.cos());
    let yaw = quaternion_to_euler_angles(RealQuaternion { i: 0.0, j: 0.0, k: s, w: c });
    assert!((yaw.yaw - 0.7).abs() < 1e-5 && yaw.pitch.abs() < 1e-6 && yaw.roll.abs() < 1e-6, "{yaw:?}");

    let (mut worst, mut direct_differs) = (0f32, 0);
    let mut seed = 12345u32;
    let mut next = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
    };
    for _ in 0..1000 {
        let (i, j, k, w) = (next(), next(), next(), next());
        let n = (i * i + j * j + k * k + w * w).sqrt();
        if n < 0.1 {
            continue;
        }
        let q = RealQuaternion { i: i / n, j: j / n, k: k / n, w: w / n };
        let a = quaternion_to_euler_angles(q);
        if a.pitch.abs() > 1.3 {
            continue;
        }
        let b = rotation_to_angles(quaternion_basis(RealQuaternion { i: -q.i, j: -q.j, k: -q.k, w: q.w }));
        let negated = blam_tags::math::RealEulerAngles3d { yaw: -b.yaw, pitch: -b.pitch, roll: -b.roll };
        worst = worst.max(diff(a, negated));
        if diff(a, rotation_to_angles(quaternion_basis(q))) > 1e-2 {
            direct_differs += 1;
        }
    }
    eprintln!("quaternion angles: worst {worst:e}; the direct matrix path differs {direct_differs} times");
    assert!(worst < 1e-3, "the two paths disagree by {worst}");
    assert!(direct_differs > 0);
}

// ---------------------------------------------------------------------------
// The effects `structure_meta` starts at its flags, run in the effect world.
// (Ported from Baboon `next/games/halo4/attached_lights.rs` and
// `level_cheap.rs`.)

const GRAV_LIFT: &str = "levels\\multi\\ca_warhouse\\fx\\ca_gravlift_warhouse_01a";
const BURNER: &str = "levels\\multi\\ca_warhouse\\fx\\ca_burner_01a";
const SPARK_BURST: &str = "levels\\multi\\z05_cliffside\\fx\\sparks\\spark_burst";
const LAUNCH_PAD: &str = "levels\\firefight\\ff92_valhalla\\fx\\energy\\valhalla_launchpad_energy_rt";

/// The effect world of a Halo 4 level without objects whose `structure_meta`
/// hangs `effects` on flags (path, position, facing), a second into its run.
fn flag_effects(tags: &blam_sim::tag_files::Tags, effects: &[(&str, [f32; 3], [f32; 3])]) -> blam_sim::effects::effect_world::EffectWorld {
    use std::sync::Arc;

    use blam_sim::animations::clip_poses::ObjectClips;
    use blam_sim::effects::effect_world::EffectWorld;
    use blam_sim::effects::effects::started::PlacedEffect;
    use blam_sim::effects::particles::collision_heap::ParticleHeap;
    use blam_sim::effects::surroundings::GridSurroundings;
    use blam_sim::game::world_clock::WorldClock;
    use blam_sim::objects::carried::carried;
    use blam_sim::objects::object_placement::LevelObjects;
    use blam_sim::objects::object_states::{ObjectMoment, ObjectStates};
    use blam_sim::scenario::structure_meta_halo4::flag_transform;
    use blam_tags_definitions::runtime::TagReference;

    let objects = Arc::new(LevelObjects { game: GameId::Halo4, ..LevelObjects::default() });
    let placed: Vec<PlacedEffect> = (0u32..)
        .zip(effects)
        .map(|(placement, (path, position, facing))| PlacedEffect {
            effect: TagReference { group: Some(u32::from_be_bytes(*b"effe")), path: (*path).to_owned() },
            frame: flag_transform(*position, *facing),
            cluster: None,
            placement,
        })
        .collect();
    let mut states = ObjectStates::new(Arc::clone(&objects), &ObjectClips::new(tags));
    let mut world = EffectWorld::new(&objects, carried(&objects, tags), &placed, Arc::new(GridSurroundings::default()), tags);
    let (mut clock, mut heap) = (WorldClock::for_game(GameId::Halo4), ParticleHeap::default());
    for _ in 0..30 {
        let step = clock.advance_ticks(1);
        let moment = ObjectMoment { time: clock.seconds(), dt: step.seconds() as f32, step, eyes: &[] };
        states.step(&moment);
        world.step(&states, &mut heap, &moment);
    }
    world
}

/// A light an effect made, as it shines.
#[derive(Debug)]
struct Shine {
    cheap: bool,
    /// Where it was listed.
    point: [f32; 3],
    position: [f32; 3],
    forward: [f32; 3],
    color: [f32; 3],
    end: f32,
}

/// The lit lights that effects made on no object.
fn made_lights(world: &blam_sim::effects::effect_world::EffectWorld) -> Vec<Shine> {
    use blam_sim::objects::light_definitions::LitLight;
    world
        .lights
        .iter()
        .filter(|light| light.made_by_effect && light.object.is_none())
        .filter_map(|light| {
            let (position, forward, color, end) = match light.lit.as_ref()? {
                LitLight::Halo4(lit) => (lit.position, lit.forward, lit.color, lit.end),
                LitLight::Reach(lit) => (lit.position, lit.forward, lit.color, lit.range[0]),
                _ => return None,
            };
            Some(Shine { cheap: light.cheap, point: light.search.point, position, forward, color, end })
        })
        .collect()
}

fn far(a: [f32; 3], b: [f32; 3]) -> f32 {
    (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f32>().sqrt()
}

/// ca_warhouse's grav lift effect adds its cheap light at its flag, lit, and
/// the light follows the flag. The controls: the valhalla launch pad effect
/// (particles only) and no effect add none.
#[test]
fn warhouse_grav_lift_effect_adds_its_cheap_light() {
    let Some((kit, _)) = kit() else { return };
    let tags = kit.tags();
    let at = [10.0, 20.0, 3.0];
    let lights: Vec<_> = made_lights(&flag_effects(&tags, &[(GRAV_LIFT, at, [0.0; 3])])).into_iter().filter(|light| light.cheap).collect();
    eprintln!("grav lift cheap lights: {lights:?}");
    assert!(!lights.is_empty(), "the grav lift's cheap light is not added");
    for light in &lights {
        assert!(light.color.iter().any(|c| *c > 0.0) && light.end > 0.0, "{light:?}");
        assert!(far(light.point, at) < 10.0, "far from its flag: {light:?}");
    }
    let moved: Vec<_> = made_lights(&flag_effects(&tags, &[(GRAV_LIFT, [110.0, 20.0, 3.0], [0.0; 3])])).into_iter().filter(|light| light.cheap).collect();
    assert_eq!(moved.len(), lights.len());
    assert!((moved[0].position[0] - lights[0].position[0] - 100.0).abs() < 1e-3, "the light follows its flag");
    assert!(made_lights(&flag_effects(&tags, &[(LAUNCH_PAD, [0.0; 3], [0.0; 3])])).is_empty(), "the control: a particles-only effect adds none");
    assert!(made_lights(&flag_effects(&tags, &[])).is_empty(), "the control: nothing started, nothing lit");
}

/// ca_warhouse's burner effect adds its `light` at its flag, lit; moving the
/// flag moves it, and a quarter turn of the flag about up turns its forward
/// with it. The controls: the grav lift (a cheap light only) adds no `light`,
/// and no effect adds none.
#[test]
fn warhouse_burner_effect_adds_its_marker_light() {
    use blam_sim::scenario::structure_meta_halo4::flag_transform;
    use blam_tags::math::matrix_math::transform_vector;
    let Some((kit, _)) = kit() else { return };
    let tags = kit.tags();
    let at = [10.0, 20.0, 3.0];
    let marker_lights = |position: [f32; 3], facing: [f32; 3], path: &str| -> Vec<_> {
        made_lights(&flag_effects(&tags, &[(path, position, facing)])).into_iter().filter(|light| !light.cheap).collect()
    };
    let lights = marker_lights(at, [0.0; 3], BURNER);
    eprintln!("burner lights: {lights:?}");
    assert!(!lights.is_empty(), "the burner's light is not added");
    for light in &lights {
        assert!(light.color.iter().any(|c| *c > 0.0) && light.end > 0.0, "{light:?}");
        assert!(far(light.point, at) < 10.0, "far from its flag: {light:?}");
    }
    let moved = marker_lights([110.0, 20.0, 3.0], [0.0; 3], BURNER);
    assert_eq!(moved.len(), lights.len());
    assert!((moved[0].position[0] - lights[0].position[0] - 100.0).abs() < 1e-3, "the light follows its flag");
    let quarter = [std::f32::consts::FRAC_PI_2, 0.0, 0.0];
    let turned = marker_lights(at, quarter, BURNER);
    let (turned, rest) = (&turned[0], &lights[0]);
    // The part's own forward: the unturned flag's columns undone.
    let unturned = flag_transform(at, [0.0; 3]);
    let local: [f32; 3] = std::array::from_fn(|c| (0..3).map(|i| unturned[3 * c + i] * rest.forward[i]).sum());
    let expected = transform_vector(&flag_transform(at, quarter), local);
    assert!((0..3).any(|k| (expected[k] - rest.forward[k]).abs() > 1e-2), "the control: the quarter turn moves this forward");
    assert!((0..3).all(|k| (turned.forward[k] - expected[k]).abs() < 1e-3), "the light turns with its flag: {:?} vs {expected:?}", turned.forward);
    assert!(marker_lights([0.0; 3], [0.0; 3], GRAV_LIFT).is_empty(), "the control: a cheap light is not a `light`");
    assert!(made_lights(&flag_effects(&tags, &[])).is_empty(), "the control: nothing started, nothing lit");
}

/// z05_cliffside's spark burst, an effect at a `structure_meta` flag, starts
/// with its cheap particle emitters, and the world takes up the type library
/// they run by. The controls: the warhouse grav lift (a cheap light, no
/// emitter) and no effect start none and take no library.
#[test]
fn cliffside_spark_burst_flag_emits_cheap_particles() {
    use blam_sim::effects::effects::definition::{EffectDefinition, EffectPartKind};
    let Some((kit, _)) = kit() else { return };
    let tags = kit.tags();
    let emitters = |path: &str| -> usize {
        let effect = tags.runtime::<EffectDefinition>((b"effe", path), &()).unwrap_or_else(|error| panic!("{path}: {error}"));
        effect.events.iter().flat_map(|event| &event.parts).filter(|part| matches!(part.kind, EffectPartKind::CheapEmitter(_))).count()
    };
    let sparks = flag_effects(&tags, &[(SPARK_BURST, [1.0, 2.0, 3.0], [0.0; 3])]);
    eprintln!("spark burst: {} cheap emitters, notes {:?}", emitters(SPARK_BURST), tags.report().notes());
    assert!(emitters(SPARK_BURST) >= 1, "its cheap emitter part is read");
    assert!(sparks.cheap.library().is_some(), "the world runs its emitters");
    let lift = flag_effects(&tags, &[(GRAV_LIFT, [1.0, 2.0, 3.0], [0.0; 3])]);
    assert_eq!(emitters(GRAV_LIFT), 0, "the control: no emitter in the grav lift");
    assert!(lift.cheap.library().is_none(), "the control: no emitter, no cheap particles");
    assert!(flag_effects(&tags, &[]).cheap.library().is_none(), "the control: nothing started");
}
