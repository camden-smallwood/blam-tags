//! `Level::load` for Sapien's first selection of one level per game: every
//! active BSP read (structure, geometry, lightmap, collision), the portal
//! graph with the zone set's PVS, and the objects created with real BSP
//! membership; and a switch of zone sets, which takes over what both share.
//!
//! Kits from `BLAM_TEST_HCEEK`, `BLAM_TEST_H2EK`, `BLAM_TEST_H3EK`,
//! `BLAM_TEST_ODSTEK`, `BLAM_TEST_HREK`, `BLAM_TEST_H4EK` (kit roots); a kit
//! that is not set is passed over.

mod visibility_common;

use std::collections::HashSet;
use std::sync::Arc;

use blam_sim::game::game_rules::GameRules;
use blam_sim::objects::object_placement::{CreationOptions, ObjectType, object_placement_attach, objects_create_from_scenario};
use blam_sim::physics::collision_bsp::CollisionTestFlags;
use blam_sim::physics::collisions::BspPointQuery;
use blam_sim::scenario::scenario::{ObjectIdSource, Placement, Placements, ScenarioModel};
use blam_sim::scenario::scenario_constants::{BspIndex, BspMask, PlacementSlot};
use blam_sim::scenario::scenario_lightmap::{LightmapBsp, lightmap_bsp_validity, scenario_lightmap_read};
use blam_sim::scenario::scenario_zone_sets::BspSelection;
use blam_sim::scenario::scenario_zone_state::{Level, LevelInputs, LoadedLevel};
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::structures::structures::StructureBspModel;
use blam_sim::tag_files::Tags;
use blam_sim::visibility::visibility_doors_level::level_doors;
use blam_sim::visibility::visibility_portal_traversal::visibility_build_region;
use blam_sim::visibility::visibility_projections_and_volumes::VisibilityProjection;
use blam_tags::game::GameId;
use blam_tags::math::{RealPoint3d, RealVector3d};
use visibility_common::{inputs, kit, level, loaded_level, point};

/// Load, print, and check what every level must satisfy.
fn load(tags: &Tags, path: &str, sel: Option<BspSelection>) -> Level {
    let level = level(tags, path, sel);
    let meshes: usize = level.bsps.iter().map(|b| b.geometry.len()).sum();
    let parts: usize = level.bsps.iter().flat_map(|b| (0..b.geometry.len()).filter_map(|mesh| b.geometry.mesh(mesh))).flat_map(|mesh| mesh.pieces.iter()).map(|piece| piece.parts.len()).sum();
    let lit = level.bsps.iter().filter(|b| b.lightmap.is_some()).count();
    eprintln!(
        "{path}: {:?} = bsps {:#x}; {} bsps read ({lit} lit), {meshes} meshes, {parts} parts, {} collision bsps, {} portals, {} doors, \
         stored pvs {}, {} objects of {} placements",
        level.selection,
        level.active.0,
        level.bsps.len(),
        level.collision.bsps.len(),
        level.portals.portal_count(),
        level.portals.doors.len(),
        level.portals.zone_set_pvs.is_some(),
        level.objects.len(),
        level.scenario.placements.living_count(),
    );
    for note in tags.report().notes() {
        eprintln!("    note: {note}");
    }
    // Every active BSP is read and has collision.
    assert_eq!(level.bsps.len(), level.active.iter().count(), "{path}: every active bsp read");
    assert_eq!(level.collision.bsps.len(), level.bsps.len(), "{path}: every bsp has collision");
    assert_eq!(level.portals.bsps.len(), level.bsps.len(), "{path}: every bsp in the portal graph");
    // Objects belong only to active BSPs.
    assert!(level.objects.iter().all(|c| c.bsps.0 & !level.active.0 == 0), "{path}: object outside the active bsps");
    level
}

/// Placements stand on the level. Tested are the created objects whose
/// position the level's point test puts in an active BSP's leaves
/// (`object_placement_find_initial_location_bsp_mask`'s
/// leaf test, Reach X `0x82BDA030`): an object inside the structure has
/// structure below it. Objects created through stored or manual attach flags
/// with their position outside every leaf (sky props, objects past the
/// shell) are excluded and listed; sound and effect scenery have no body.
///
/// Returns `(hit, tested, hit_when_lifted)`: rays from 1 wu above straight
/// down 100 wu, and the same rays lifted 5,000 wu, above the level, which
/// must hit almost nothing (the disagreeing case).
fn grounded(level: &Level) -> (usize, usize, usize) {
    let (mut hit, mut tested, mut lifted) = (0, 0, 0);
    let (mut bodiless, mut outside) = (0, 0);
    let down = RealVector3d { i: 0.0, j: 0.0, k: -100.0 };
    let flags = CollisionTestFlags::front_facing();
    for c in level.objects.iter() {
        let p = &level.scenario.placements[c.placement as usize];
        let name = p.definition.as_ref().map_or("", |d| d.path.as_str());
        if matches!(p.kind, ObjectType::SoundScenery | ObjectType::EffectScenery) {
            bodiless += 1;
            continue;
        }
        if level.collision.bsp_containing(level.active, p.position).is_none() {
            outside += 1;
            eprintln!(
                "    excluded (position in no active bsp leaf; created through attach {:#x}): {:?} {name} at ({:.1}, {:.1}, {:.1})",
                p.stored_can_attach.0, p.kind, p.position.x, p.position.y, p.position.z
            );
            continue;
        }
        tested += 1;
        let from = RealPoint3d { x: p.position.x, y: p.position.y, z: p.position.z + 1.0 };
        if level.collision.test_vector(level.active, from, down, flags).is_some() {
            hit += 1;
        } else {
            eprintln!("    no structure below {:?} {name} at ({:.2}, {:.2}, {:.2})", p.kind, p.position.x, p.position.y, p.position.z);
        }
        let high = RealPoint3d { x: from.x, y: from.y, z: from.z + 5000.0 };
        if level.collision.test_vector(level.active, high, down, flags).is_some() {
            lifted += 1;
        }
    }
    eprintln!("    grounded: {hit} of {tested} tested; excluded {bodiless} sound/effect scenery, {outside} outside every active leaf; {lifted} hit when lifted");
    (hit, tested, lifted)
}

/// How many placements' positions the level's collision puts in an active
/// BSP: the geometric half of the attach pass.
fn positions_inside(level: &Level) -> usize {
    level.scenario.placements.living().filter(|(_, p)| level.collision.bsp_containing(level.active, p.position).is_some()).count()
}

#[test]
fn every_game_loads_its_first_selection() {
    if let Some(kit) = kit(GameId::HaloCe) {
        let tags = kit.tags();
        let level = load(&tags, "levels\\a10\\a10", None);
        let (hit, tested, lifted) = grounded(&level);
        eprintln!("a10: {hit} of {tested} objects have structure below; {lifted} hit when lifted (printed only)");
        assert_eq!(level.selection, BspSelection::SingleBsp(0));
        // Halo CE creates every placement with a palette tag.
        let with_tag = level.scenario.placements.living().filter(|(_, p)| p.definition.is_some()).count();
        assert_eq!(level.objects.len(), with_tag);
        // Membership is real: objects in BSP 0's leaves, not every object.
        let in_bsp = level.objects.iter().filter(|c| !c.bsps.is_empty()).count();
        eprintln!("a10: {in_bsp} of {} objects inside bsp 0", level.objects.len());
        assert!(in_bsp > 0 && in_bsp < level.objects.len());
    }

    if let Some(kit) = kit(GameId::Halo2) {
        let tags = kit.tags();
        let level = load(&tags, "scenarios\\solo\\07a_highcharity\\07a_highcharity", None);
        let (hit, tested, lifted) = grounded(&level);
        eprintln!("07a: {hit} of {tested} objects have structure below; {lifted} hit when lifted (printed only)");
        assert_eq!(level.selection, BspSelection::SingleBsp(0));
        // The disagreeing case: BSP 1 makes another object set.
        let other = load(&tags, "scenarios\\solo\\07a_highcharity\\07a_highcharity", Some(BspSelection::SingleBsp(1)));
        assert_ne!(level.objects.len(), other.objects.len());
    }

    if let Some(kit) = kit(GameId::Halo3) {
        let tags = kit.tags();
        let level = load(&tags, "levels\\solo\\040_voi\\040_voi", None);
        assert_eq!(level.selection, BspSelection::ZoneSet(0));
        eprintln!("040_voi: {} of {} placement positions inside an active bsp", positions_inside(&level), level.scenario.placements.living_count());
        assert_eq!(level.active.0, 1, "040_voi intro is BSP 000 only");
        assert!(level.portals.zone_set_pvs.is_some(), "040_voi intro has a stored PVS");
        assert!(!level.portals.doors.is_empty(), "040_voi's portal=>device map");
        let (hit, tested, lifted) = grounded(&level);
        eprintln!("040_voi intro: {hit} of {tested} objects have structure below");
        assert!(tested > 0 && hit * 2 > tested);
        assert!(lifted * 10 < tested.max(1), "rays from above the level must miss");
        // Skies: the intro BSP's clusters name the sky, so the attach pass
        // gives the sky BSP 000.
        let sky_on = level.scenario.skies.iter().any(|s| s.active_on_bsps.contains(0));
        eprintln!("040_voi skies: {:?}", level.scenario.skies.iter().map(|s| s.active_on_bsps.0).collect::<Vec<_>>());
        assert!(sky_on);
        // The disagreeing case: with every stored sky mask cleared, the attach
        // pass must set BSP 000 again from the clusters alone, and only on the
        // skies a cluster names.
        let mut cleared = ScenarioModel::clone(&level.scenario);
        for s in Arc::make_mut(&mut cleared.skies) {
            s.active_on_bsps = BspMask::EMPTY;
        }
        let cluster_skies: Vec<_> = level.bsps.iter().map(|b| (b.index, b.structure.clusters.iter().map(|c| c.sky).collect::<Vec<_>>())).collect();
        object_placement_attach(&mut cleared, level.active, &cluster_skies, &*level.collision);
        for (k, s) in cleared.skies.iter().enumerate() {
            let named = cluster_skies.iter().any(|(_, c)| c.contains(&Some(k as i16)));
            eprintln!("040_voi sky {k}: named by an intro cluster {named}, recomputed {:#x}", s.active_on_bsps.0);
            assert_eq!(s.active_on_bsps.contains(0), named);
        }
        assert!(cleared.skies.iter().any(|s| s.active_on_bsps.contains(0)));
        // The disagreeing case: real membership. The intro creates far fewer
        // objects than the `all` set, and with `not automatically` more.
        let all = level.scenario.zone_sets.iter().position(|z| z.name.eq_ignore_ascii_case("all")).expect("040_voi has an `all` set");
        let whole = load(&tags, "levels\\solo\\040_voi\\040_voi", Some(BspSelection::ZoneSet(all as u16)));
        eprintln!("040_voi all: {} objects against the intro's {}", whole.objects.len(), level.objects.len());
        assert!(whole.objects.len() > level.objects.len());
        let creation = CreationOptions { not_automatically: true, game_mode: None };
        let more = Level::load(&tags, &LevelInputs { creation, ..inputs("levels\\solo\\040_voi\\040_voi", None) }).unwrap();
        assert!(more.objects.len() > level.objects.len());
    }

    if let Some(kit) = kit(GameId::Halo3Odst) {
        let tags = kit.tags();
        let level = load(&tags, "levels\\atlas\\h100\\h100", None);
        let (hit, tested, lifted) = grounded(&level);
        eprintln!("h100: {hit} of {tested} objects have structure below; {lifted} hit when lifted (printed only)");
        assert_eq!(level.selection, BspSelection::ZoneSet(0));
        // `set_l100` = `h100_050` + `h100_shared`; of h100's
        // 266 automatic placements only those of these BSPs are created.
        eprintln!("h100: {} objects", level.objects.len());
        assert!(level.objects.len() <= 266);
        assert!(level.objects.iter().all(|c| !level.scenario.placements[c.placement as usize].flags.not_automatically));
    }

    if let Some(kit) = kit(GameId::HaloReach) {
        let tags = kit.tags();
        let level = load(&tags, "levels\\solo\\m50\\m50", None);
        assert_eq!(level.selection, BspSelection::ZoneSet(0));
        // The geometric membership the attach pass relies on: placements whose
        // position the collision puts in an active BSP.
        eprintln!("m50: {} of {} placement positions inside an active bsp", positions_inside(&level), level.scenario.placements.living_count());
        let (hit, tested, lifted) = grounded(&level);
        // Printed, not asserted: "structure below" is a sanity check, not a
        // game rule, and m50's vista holds sky props (corvettes, an invisible
        // box) inside active leaves. Only 040_voi's intro asserts it.
        eprintln!("m50 {}: {hit} of {tested} objects have structure below; {lifted} hit when lifted", level.scenario.zone_sets[0].name);
        // `never placed` is skipped by Reach's shared code.
        assert!(level.objects.iter().all(|c| !level.scenario.placements[c.placement as usize].flags.never_placed));
    }

    if let Some(kit) = kit(GameId::Halo4) {
        let tags = kit.tags();
        let level = load(&tags, "environments\\solo\\m60_rescue\\m60_rescue", None);
        let (hit, tested, lifted) = grounded(&level);
        eprintln!("m60: {hit} of {tested} objects have structure below; {lifted} hit when lifted (printed only)");
        assert_eq!(level.selection, BspSelection::ZoneSet(0));
        eprintln!("m60 {}: bsps {:#x}", level.scenario.zone_sets[0].name, level.active.0);
        // Loose Halo 4 tags store `can attach to bsp flags` 0 everywhere:
        // every object created had them computed.
        assert!(level.objects.iter().all(|c| {
            let p = &level.scenario.placements[c.placement as usize];
            p.flags.startup || p.stored_can_attach.0 & level.active.0 != 0
        }));
        assert!(!level.objects.is_empty());
        halo4_merges_in_the_level(&tags, &level);
    }
}

/// Halo 4's merges as the load runs them on m60: every active BSP with
/// prefabs has them merged and its lightmap valid wherever the lightmap's
/// checksum matches (never before the merge); m60's `structure_meta` doors
/// are placements (the loose tags place none of them).
fn halo4_merges_in_the_level(tags: &Tags, level: &Level) {
    let m = &level.scenario;
    let lightmaps = m.settings.lightmap.as_ref().and_then(|r| tags.tag(r).ok()).map(|t| scenario_lightmap_read(&t, GameId::Halo4)).unwrap_or_default();
    let (mut with_prefabs, mut lit, mut stale, mut unmerged_valid) = (0, 0, 0, 0);
    for b in &level.bsps {
        let Some(merge) = b.prefabs.as_ref().filter(|merge| merge.own.external_references > 0) else { continue };
        with_prefabs += 1;
        assert!(merge.ran, "bsp {}: prefab merge did not run", b.index);
        assert!(b.structure.instances.len() > merge.own.instances, "bsp {}: no prefab instance merged", b.index);
        assert_eq!(b.structure.instance_geometry_tag_instance_count, Some(b.structure.instances.len() as i32));
        assert!(b.instance_groups.is_some(), "bsp {}: instance groups not rebuilt", b.index);
        let lbsp = lightmaps.per_pixel.get(usize::from(b.index)).and_then(Option::as_ref);
        let Some(lbsp) = lbsp.and_then(|r| tags.runtime::<LightmapBsp>(r, &()).ok()) else { continue };
        if !lightmap_bsp_validity(&b.structure, &lbsp).checksum {
            stale += 1;
            continue;
        }
        assert!(b.lightmap.is_some(), "bsp {}: lightmap not valid after the merge", b.index);
        lit += 1;
        // The disagreeing case: the same structure read without the merge.
        let r = m.bsps[usize::from(b.index)].structure.as_ref().expect("bsp reference");
        let raw = tags.runtime::<StructureBspModel>(r, &()).expect("structure");
        unmerged_valid += usize::from(lightmap_bsp_validity(&raw, &lbsp).per_pixel_valid(GameId::Halo4));
    }
    eprintln!("m60 prefabs: {with_prefabs} active bsps with prefabs, {lit} lit after the merge, {stale} with a stale lightmap checksum");
    assert!(with_prefabs > 0 && lit > 0, "no m60 bsp with prefabs came out lit");
    assert_eq!(unmerged_valid, 0, "a lightmap was valid for an unmerged structure");

    let smet = m.structure_meta.as_ref().expect("Halo 4 scenarios carry their structure_meta merge");
    let (structure, loose): (Vec<PlacementSlot>, Vec<PlacementSlot>) =
        m.placements.living().map(|(slot, _)| slot).partition(|&slot| m.placements[slot].id_source == Some(ObjectIdSource::Structure));
    eprintln!("m60 structure_meta: {} placements, {} names, {} flags, {} light cones", smet.placements_added, smet.names_added, smet.flags_added, smet.light_cones.len());
    assert_eq!(structure.len(), smet.placements_added);
    let door = "infinity_airlock_door_entry";
    let named = |slot: PlacementSlot| m.placements[slot].name.is_some_and(|n| m.object_names[n as usize].name == door);
    let at = structure.iter().copied().find(|&slot| named(slot)).unwrap_or_else(|| panic!("{door} is not a structure placement"));
    assert_eq!(m.placements[at].kind, ObjectType::Machine);
    // The disagreeing case: no placement the loose tags hold is the door.
    assert!(!loose.into_iter().any(named), "the loose tags place {door}");
}

/// Deadlock's second chain-link gate leaf (`deadlock_chainlinkgate_ii`,
/// the scenery resource's `crates[171]`) has its origin, the hinge, inside
/// the rock. Its crate stores `bounding radius` 0; Halo 3's object
/// postprocess (Sapien `0x1409AB180`) gives it the model's `model object
/// data[0]` sphere, whose center lies in the open, so the editor's BSP test
/// (`scenario_object_in_active_bsp_mcc`, `0x1409618B0`) passes and the leaf
/// is created. The disagreeing case: with the stored radius-0 sphere the
/// same rule rejects it.
#[test]
fn deadlock_creates_both_chain_link_gate_leaves() {
    let Some(kit) = kit(GameId::Halo3) else { return };
    let level = level(&kit.tags(), "levels\\multi\\deadlock\\deadlock", None);
    let m = &level.scenario;
    let is_leaf = |p: &Placement| p.definition.as_ref().is_some_and(|d| d.path.ends_with("deadlock_chainlinkgate_ii"));
    let leaves: Vec<PlacementSlot> = m.placements.living().filter(|(_, p)| is_leaf(p)).map(|(slot, _)| slot).collect();
    assert_eq!(leaves.len(), 1, "one second leaf");
    let leaf = leaves[0];
    let (offset, radius) = m.placements[leaf].bounds.expect("the definition's sphere was read");
    assert!((radius - 1.093).abs() < 1e-3 && (offset.x + 0.81).abs() < 1e-2 && (offset.z - 0.705).abs() < 1e-2, "model object data's sphere: {offset:?} {radius}");
    assert!(level.objects.iter().any(|o| o.placement == leaf.0), "the second leaf is created");

    let mut rows: Vec<Placement> = (0..m.placements.slots()).map(|slot| m.placements[slot].clone()).collect();
    rows[leaf.at()].bounds = Some((point(0.0, 0.0, 0.0), 0.0));
    let mut stored = ScenarioModel::clone(m);
    stored.placements = Placements::new(rows);
    let created = objects_create_from_scenario(&stored, level.active, &CreationOptions::default(), &*level.collision);
    assert!(!created.iter().any(|o| o.placement == leaf.0), "the hinge alone lies in no BSP");
}

/// Halo 2 draws an instanced-geometry instance when a visible cluster lists
/// it in `instanced geometry indices` (Sapien `0x671BE0`). 03a_oldmombasa's
/// alley doorway door (`door_inseta08`, instance 193) is listed by cluster
/// 33, the corridor behind the doorway; looking east down the alley the
/// walk reaches cluster 33 through the doorway's portals, so the door is
/// drawn. Every one of BSP 0's instances is listed by some cluster. The
/// controls: looking west the walk does not reach cluster 33, and no other
/// cluster lists the door.
#[test]
fn halo2_clusters_list_their_instances() {
    let Some(kit) = kit(GameId::Halo2) else { return };
    let tags = kit.tags();
    let mombasa = level(&tags, "scenarios\\solo\\03a_oldmombasa\\03a_oldmombasa", None);
    let s = &mombasa.bsps[0].structure;
    let listing = |i: u16| -> Vec<u16> {
        s.clusters.iter().enumerate().filter(|(_, c)| c.instance_buckets.iter().any(|b| b.instances.contains(&i))).map(|(c, _)| c as u16).collect()
    };
    assert!((0..s.instances.len() as u16).all(|i| !listing(i).is_empty()), "every instance is listed by a cluster");
    // deltatap (one BSP, 78 instances) lists every instance too.
    let dtap = level(&tags, "scenarios\\multi\\deltatap\\deltatap", None);
    let d = &dtap.bsps[0].structure;
    let listed: HashSet<u16> = d.clusters.iter().flat_map(|c| c.instance_buckets.iter().flat_map(|b| b.instances.iter().copied())).collect();
    assert_eq!((d.instances.len(), listed.len()), (78, 78), "deltatap: every instance is listed by a cluster");
    let door = s.instances.iter().position(|i| i.name == "door_inseta08").expect("the doorway's door") as u16;
    assert_eq!(listing(door), [33], "cluster 33 alone lists the door");
    let center = s.instances[usize::from(door)].world_sphere_center;
    assert!((center.x + 580.64).abs() < 0.05 && (center.y + 625.94).abs() < 0.05, "the definition's sphere through the instance: {center:?}");
    let doors = level_doors(&mombasa, &tags);
    let rules = GameRules::of(Some(GameId::Halo2)).visibility;
    let looking = |i: f32| VisibilityProjection {
        position: point(-592.0, -626.3, 2.6),
        forward: RealVector3d { i, j: 0.0, k: 0.0 },
        up: RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
        tan_half: [0.7, 0.45],
        z_near: 0.05,
        z_far: None,
    };
    let start = ClusterReference { bsp: 0, cluster: 32 };
    let reached = |i: f32| visibility_build_region(&mombasa.portals, rules, &looking(i), start, &doors.activity).clusters.iter().any(|c| c.cluster.cluster == 33);
    assert!(reached(1.0), "looking east the walk reaches the door's cluster");
    assert!(!reached(-1.0), "control: looking west it does not");
}

/// 040_voi's `all` set holds the intro's BSP: a switch there and back takes it
/// over as it is, with its geometry and its lightmap, and leaves the level that
/// a fresh load of the intro gives. The skies' BSPs are of the set on show, not
/// of the one before.
#[test]
fn a_zone_switch_takes_over_the_bsps_both_sets_hold() {
    let Some(kit) = kit(GameId::Halo3) else { return };
    let path = "levels\\solo\\040_voi\\040_voi";
    let switch = |previous: &LoadedLevel, to: u16| {
        let selection = Some(BspSelection::ZoneSet(to));
        LoadedLevel::load(&kit.tags(), &LevelInputs { previous: Some(previous), ..inputs(path, selection) })
            .unwrap_or_else(|error| panic!("{path}: switching to zone set {to}: {error}"))
    };
    let intro = loaded_level(&kit.tags(), path, Some(BspSelection::ZoneSet(0)));
    let all = intro.scenario.zone_sets.iter().position(|set| set.name.eq_ignore_ascii_case("all")).expect("040_voi has an `all` set");
    let whole = switch(&intro, all as u16);
    assert!(whole.bsps.len() > intro.bsps.len());
    let shared = |before: &LoadedLevel, after: &LoadedLevel| -> usize {
        after.bsps.iter().filter(|bsp| before.bsp(bsp.index).is_some_and(|other| Arc::ptr_eq(other, bsp))).count()
    };
    assert_eq!(shared(&intro, &whole), intro.bsps.len(), "every BSP of the intro is taken over");
    let back = switch(&whole, 0);
    assert_eq!(shared(&whole, &back), back.bsps.len(), "the way back reads no BSP");
    assert_eq!(shared(&intro, &back), intro.bsps.len(), "the round trip retains the original BSPs");
    assert!(Arc::ptr_eq(&back.scenario.subjects, &intro.scenario.subjects), "the scenario is read once");
    assert!(Arc::ptr_eq(&back.scenario.layers, &intro.scenario.layers), "the scenario retains the original layer versions");

    let fresh = loaded_level(&kit.tags(), path, Some(BspSelection::ZoneSet(0)));
    assert_eq!(shared(&fresh, &back), 0, "control: a load without the level before makes its own");
    assert_eq!(back.active, fresh.active);
    let created = |level: &LoadedLevel| -> Vec<(u32, BspMask)> { level.level.objects.iter().map(|object| (object.placement, object.bsps)).collect() };
    let skies = |level: &LoadedLevel| -> Vec<BspMask> { level.scenario.skies.iter().map(|sky| sky.active_on_bsps).collect() };
    assert_eq!(created(&back), created(&fresh));
    assert_eq!(skies(&back), skies(&fresh));
    assert_ne!(created(&whole), created(&fresh), "control: the whole level creates others");
}

/// Guardian's flocks read and place their boids, each a creature from the
/// creature palette, and the level creates its effect scenery as effect
/// scenery objects. The counts print. (Ported from Baboon
/// `next/games/halo3/effects.rs`, whose attachment half is not kept: the
/// level does not list effect scenery attachments of its own.)
#[test]
fn guardian_effect_scenery_and_flocks_read() {
    use blam_sim::ai::ai_flocks::place_flocks;
    let Some(kit) = kit(GameId::Halo3) else { return };
    let tags = kit.tags();
    let loaded = loaded_level(&tags, "levels\\multi\\guardian\\guardian", None);
    let level = &loaded.level;
    let flocks = &level.scenario.flocks;
    let boids = place_flocks(level, &loaded.objects, 1);
    let effect_scenery = level.objects.iter().filter(|object| level.scenario.placements[PlacementSlot(object.placement)].kind == ObjectType::EffectScenery).count();
    eprintln!("guardian: {} flocks, {} boids, {effect_scenery} effect scenery objects", flocks.len(), boids.len());
    assert!(!flocks.is_empty() && !boids.is_empty(), "guardian has flocks");
    assert!(boids.iter().all(|boid| boid.definition.group == Some(u32::from_be_bytes(*b"crea"))), "boid creatures come from the creature palette");
    assert!(effect_scenery > 0, "guardian creates effect scenery");
}

/// The shield parts of the effects a level's objects run at rest, on their
/// objects, after the world's first tick: each part's tag. A world starts
/// nothing until it steps (`StartedEffects::step` begins the hung effects).
fn shields_at_rest(loaded: &LoadedLevel, tags: &Tags) -> Vec<String> {
    use blam_sim::animations::clip_poses::ObjectClips;
    use blam_sim::effects::effect_world::EffectWorld;
    use blam_sim::effects::effects::definition::EffectPartKind;
    use blam_sim::effects::effects::started::EffectHost;
    use blam_sim::effects::particles::collision_heap::ParticleHeap;
    use blam_sim::effects::surroundings::GridSurroundings;
    use blam_sim::game::world_clock::WorldClock;
    use blam_sim::objects::carried::carried;
    use blam_sim::objects::object_states::{ObjectMoment, ObjectStates};
    let objects = Arc::clone(&loaded.objects);
    let mut states = ObjectStates::new(Arc::clone(&objects), &ObjectClips::new(tags));
    let mut world = EffectWorld::new(&objects, carried(&objects, tags), &[], Arc::new(GridSurroundings::default()), tags);
    let (mut clock, mut heap) = (WorldClock::for_game(objects.game), ParticleHeap::default());
    let step = clock.advance_ticks(1);
    let moment = ObjectMoment { time: clock.seconds(), dt: step.seconds() as f32, step, eyes: &[] };
    states.step(&moment);
    world.step(&states, &mut heap, &moment);
    world
        .started
        .iter()
        .filter(|run| run.ended.is_none() && matches!(run.host, EffectHost::Object(_)))
        .flat_map(|run| &run.definition.events)
        .flat_map(|event| &event.parts)
        .filter_map(|part| match &part.kind {
            EffectPartKind::Shield(impact) => Some(impact.tag.path.clone()),
            _ => None,
        })
        .collect()
}

/// ODST h100's seam 15 closes both `h100_050` and `h100_shared` at z 15.10. A
/// ray straight down crosses it while both are active (zone set 0) and stops
/// at it with `h100_shared` alone, whichever of the two was loaded before.
#[test]
fn a_ray_crosses_h100s_seam_only_while_its_neighbor_is_loaded() {
    const H100: &str = "levels\\atlas\\h100\\h100";
    const SEAM_Z: f32 = 15.1;
    const SHARED: BspIndex = 8;
    let Some(kit) = kit(GameId::Halo3Odst) else { return };
    let tags = kit.tags();
    let down = |level: &LoadedLevel| {
        let from = point(-33.96, -26.58, 17.0);
        level.collision.test_vector(level.active, from, RealVector3d { i: 0.0, j: 0.0, k: -17.0 }, CollisionTestFlags::front_facing())
    };
    let load = |selection: BspSelection, previous: Option<&LoadedLevel>| {
        let inputs = LevelInputs { previous, ..inputs(H100, Some(selection)) };
        LoadedLevel::load(&tags, &inputs).unwrap_or_else(|error| panic!("{H100}: {error}"))
    };
    let both = load(BspSelection::ZoneSet(0), None);
    let named = both.scenario.bsps[usize::from(SHARED)].structure.as_ref().expect("bsp reference");
    assert!(named.path.ends_with("h100_shared"), "{}", named.path);
    let alone = load(BspSelection::SingleBsp(SHARED), Some(&both));
    let again = load(BspSelection::ZoneSet(0), Some(&alone));
    for level in [&both, &again] {
        let hit = down(level).expect("the floor under the seam");
        eprintln!("h100 zone set 0: bsp {} at z {}", hit.bsp, hit.point.z);
        assert!(hit.point.z < 15.0, "stopped at z {}", hit.point.z);
    }
    let hit = down(&alone).expect("the closed seam");
    assert_eq!(hit.bsp, SHARED);
    assert!((hit.point.z - SEAM_Z).abs() < 0.05, "stopped at z {}", hit.point.z);
}

/// Reach's m52 (with Sapien's `not automatically` option): the club hologram
/// runs its effect at rest, and the effect's shield part is drawn over it
/// (`effects_submit_cheap_attachments`; its vitality is the draw's rule). The
/// control: Halo 4's ca_warhouse starts no shield part at rest. (Ported from
/// Baboon `next/games/halo4/level_shield.rs`.) The hologram (scenery 5, `not
/// automatically`) stands in BSP 3, `m52_020`, which the first zone set
/// (`m52_intro_cinematic`: `m52_000` and `m52_001`) does not load; zone set
/// 10, `020_night_club`, loads it.
#[test]
fn effect_shields_carry_their_effects_scale() {
    if let Some(kit) = kit(GameId::HaloReach) {
        let tags = kit.tags();
        let creation = CreationOptions { not_automatically: true, ..CreationOptions::default() };
        let inputs = LevelInputs { creation, ..inputs("levels\\solo\\m52\\m52", Some(BspSelection::ZoneSet(10))) };
        let loaded = LoadedLevel::load(&tags, &inputs).unwrap_or_else(|error| panic!("m52: {error}"));
        assert_eq!(loaded.selection.name(&loaded.scenario), Some("020_night_club"));
        let found = shields_at_rest(&loaded, &tags);
        eprintln!("m52 shields at rest: {found:?}");
        assert!(!found.is_empty(), "the club hologram starts its shield");
        assert!(found.iter().all(|path| path.ends_with("m52_club_holo_shield1")), "{found:?}");
    }
    if let Some(kit) = kit(GameId::Halo4) {
        let tags = kit.tags();
        let warhouse = loaded_level(&tags, "levels\\multi\\ca_warhouse\\ca_warhouse", None);
        let found = shields_at_rest(&warhouse, &tags);
        assert!(found.is_empty(), "control: ca_warhouse starts no shield part at rest: {found:?}");
    }
}
