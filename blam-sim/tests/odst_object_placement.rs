//! ODST's Sapien placement passes through real scenario tags and BSP collision.

use blam_sim::objects::object_placement::{CreatedObject, CreationOptions, ObjectType, object_placement_attach, objects_create_from_scenario};
use blam_sim::physics::collisions::BspPointQuery;
use blam_sim::scenario::scenario::{BspPolicy, ObjectName, Placement, PlacementSource, ScenarioModel};
use blam_sim::scenario::scenario_constants::BspMask;
use blam_sim::scenario::scenario_edit::{PlacementPaths, TagRole, placement_paths};
use blam_sim::scenario::scenario_edit_sync::{OdstPlacementRefresh, PatchKind, creation_change, plan_sync, plan_sync_from, read_document_model};
use blam_sim::scenario::scenario_subjects::SubjectRef;
use blam_sim::scenario::scenario_zone_sets::BspSelection;
use blam_sim::scenario::scenario_zone_state::{Level, level_load};
use blam_sim::tag_files::BackendTags;
use blam_tags::game::GameId;
use blam_tags::math::RealPoint3d;
use blam_tags::test_kits::{definitions_root, kit_tags};
use blam_tags::{TagFieldData, TagFile};

fn kit(game: GameId, var: &str) -> Option<BackendTags> {
    Some(BackendTags::kit_folder(game, kit_tags(var)?, definitions_root()))
}

fn load(kit: &BackendTags, path: &str, zone: u16, options: &CreationOptions) -> Level {
    level_load(kit, path, Some(BspSelection::ZoneSet(zone)), options).unwrap_or_else(|error| panic!("{path}, zone {zone}: {error:?}"))
}

fn placement(level: &Level, kind: ObjectType, row: u32) -> (u32, &Placement) {
    let scenario = &level.scenario;
    let group = match kind {
        ObjectType::Scenery => "scenario_scenery_resource",
        ObjectType::Machine => "scenario_devices_resource",
        ObjectType::EffectScenery => "scenario_effect_scenery_resource",
        _ => panic!("no fixture resource group for {kind:?}"),
    };
    let (directory, name) = scenario.path.rsplit_once('\\').expect("scenario path includes a directory");
    let resource_path = format!(r"{directory}\resources\{name}");
    let source = scenario
        .merges
        .sources
        .iter()
        .position(|source| source.group == group && source.path == resource_path)
        .unwrap_or_else(|| {
            panic!(
                "{:?} {:?}: missing {resource_path}.{group} for {kind:?}[{row}]; merged: {:?}; failed reads: {:?}",
                scenario.game, level.selection, scenario.merges.sources, scenario.merges.missing
            )
        });
    let source = PlacementSource::Merged(u16::try_from(source).expect("resource index fits PlacementSource"));
    let mut matches = scenario
        .placements
        .iter()
        .enumerate()
        .filter(|(_, p)| p.source == source && p.kind == kind && p.block_index == row);
    let (index, placement) = matches.next().unwrap_or_else(|| {
        let rows: Vec<_> = scenario.placements.iter().filter(|p| p.kind == kind).map(|p| (p.source, p.block_index)).collect();
        panic!("{:?} {:?}: missing {resource_path}.{group} {kind:?}[{row}] ({source:?}); loaded rows: {rows:?}", scenario.game, level.selection);
    });
    assert!(matches.next().is_none(), "{resource_path}.{group} {kind:?}[{row}] is not unique");
    (index as u32, placement)
}

fn placement_context(level: &Level, index: u32, p: &Placement) -> String {
    let source = match p.source {
        PlacementSource::Scenario => None,
        PlacementSource::Merged(i) => level.scenario.merges.sources.get(usize::from(i)).map(|source| (&source.path, &source.group)),
    };
    format!(
        "{:?} {} {:?} active {:#x}: {source:?} {:?}[{}] (placement {index}), definition {:?}, at {:?}, flags {:?}, attach {:#x}, manual {:#x}",
        level.scenario.game,
        level.scenario.path,
        level.selection,
        level.active.0,
        p.kind,
        p.block_index,
        p.definition.as_ref().map(|tag| tag.path.as_str()),
        p.position,
        p.flags,
        p.stored_can_attach.0,
        p.manual_bsps.0
    )
}

fn created(level: &Level, index: u32) -> Option<&CreatedObject> {
    level.objects.iter().find(|object| object.placement == index)
}

#[test]
fn riverworld_never_placed_is_an_odst_creation_gate() {
    let path = r"levels\multi\riverworld\riverworld";
    let default = CreationOptions::default();
    let include_manual = CreationOptions { not_automatically: true, ..CreationOptions::default() };
    for (game, var) in [(GameId::Halo3Odst, "BLAM_TEST_ODSTEK"), (GameId::Halo3, "BLAM_TEST_H3EK")] {
        let Some(kit) = kit(game, var) else { continue };
        let level = load(&kit, path, 0, &default);
        assert_eq!(level.active, BspMask::single(0));
        let (ordinary, ordinary_placement) = placement(&level, ObjectType::Scenery, 105);
        let (never, never_placement) = placement(&level, ObjectType::Scenery, 106);
        let ordinary_context = placement_context(&level, ordinary, ordinary_placement);
        let never_context = placement_context(&level, never, never_placement);
        assert_eq!(ordinary_placement.definition, never_placement.definition, "{ordinary_context}; {never_context}");
        assert!(never_placement.definition.as_ref().is_some_and(|tag| tag.path.ends_with("territories_initial_spawn_point")), "{never_context}");
        assert!(!ordinary_placement.flags.never_placed, "{ordinary_context}");
        assert!(never_placement.flags.never_placed && !never_placement.flags.not_automatically, "{never_context}");
        assert_eq!(ordinary_placement.stored_can_attach, level.active, "{ordinary_context}");
        assert_eq!(never_placement.stored_can_attach, level.active, "{never_context}");
        // Both origins are outside, unlike the stale inline copy of row
        // 106. H3 also tests the transformed bounding sphere for contact.
        assert_eq!(level.collision.bsp_containing(level.active, ordinary_placement.position), None, "{ordinary_context}");
        assert_eq!(level.collision.bsp_containing(level.active, never_placement.position), None, "{never_context}");
        assert_eq!(created(&level, ordinary).map(|object| object.bsps), Some(level.active), "{ordinary_context}");
        if game == GameId::Halo3 {
            let touches = |p: &Placement| {
                use blam_sim::objects::object_placement::placement_transform;
                use blam_sim::structures::cluster_partitions::engine_point;
                use blam_tags::math::matrix_math::transform_point;
                let (offset, radius) = p.bounds.expect("marker bounds");
                let center = engine_point(transform_point(&placement_transform(p), offset.to_array()));
                level.collision.bsp_containing(level.active, center).is_some()
                    || !level.collision.bsps_touching_sphere(level.active, center, radius * p.scale_or_one()).is_empty()
            };
            assert!(touches(ordinary_placement), "H3 must establish sphere contact: {ordinary_context}");
            assert_eq!(created(&level, never).is_some(), touches(never_placement), "{never_context}");
        } else {
            assert!(created(&level, never).is_none(), "{never_context}");
        }

        // Put both loaded markers at the neighboring tower pulse's inside
        // position. With the location gate held constant, row 106 now
        // discriminates the never-placed rule between ODST and H3.
        let (pulse, pulse_placement) = placement(&level, ObjectType::Scenery, 107);
        let pulse_context = placement_context(&level, pulse, pulse_placement);
        assert!(pulse_placement.definition.as_ref().is_some_and(|tag| tag.path.ends_with(r"tower_pulse\tower_pulse")), "{pulse_context}");
        assert_eq!(level.collision.bsp_containing(level.active, pulse_placement.position), Some(0), "{pulse_context}");
        let mut inside = level.scenario.clone();
        for index in [ordinary, never] {
            inside.placements[index as usize].position = pulse_placement.position;
        }
        let skies: Vec<_> = level.bsps.iter().map(|bsp| (bsp.index, bsp.structure.clusters.iter().map(|cluster| cluster.sky).collect())).collect();
        object_placement_attach(&mut inside, level.active, &skies, &level.collision);
        for options in [&default, &include_manual] {
            let objects = objects_create_from_scenario(&inside, level.active, options, &level.collision);
            assert!(objects.iter().any(|object| object.placement == ordinary), "{ordinary_context}; moved to {:?}", pulse_placement.position);
            assert_eq!(
                objects.iter().any(|object| object.placement == never),
                game == GameId::Halo3,
                "{never_context}; moved to {:?}; not automatically option = {}",
                pulse_placement.position,
                options.not_automatically
            );
        }
        if game == GameId::Halo3Odst {
            // Editing the next row cannot refresh the existing out-of-BSP row 105.
            assert!(created(&level, pulse).is_some(), "{pulse_context}");
            let mut document = read_document_model(&kit, path).expect("read Riverworld scenario");
            let edited = &mut document.placements[pulse as usize];
            assert_eq!(SubjectRef::of_placement(edited), SubjectRef::of_placement(pulse_placement), "{pulse_context}");
            edited.position = RealPoint3d { x: 100_000.0, y: 100_000.0, z: 100_000.0 };
            let plan = plan_sync(&level, &document, &default);
            assert!(plan.reload.is_none(), "{:?}", plan.reload);
            let changes: Vec<_> = plan.changes.iter().map(|change| (change.placement, change.kind)).collect();
            assert_eq!(changes, [(pulse, PatchKind::Retire)], "{pulse_context}");
            assert_eq!(plan.created.iter().find(|object| object.placement == ordinary), created(&level, ordinary), "{ordinary_context}");
        }
    }
}

#[test]
fn sc130_starts_the_waterfalls_and_gates_ground_smoke_and_elevator_by_bsp() {
    let Some(kit) = kit(GameId::Halo3Odst, "BLAM_TEST_ODSTEK") else { return };
    let path = r"levels\atlas\sc130\sc130";
    // set_000_005: smoke's BSP. set_000_010_020: the inner elevator's BSP.
    for (zone, mask, smoke, elevator) in [(0, BspMask(0x9), true, false), (3, BspMask(0x7), false, true)] {
        let level = load(&kit, path, zone, &CreationOptions::default());
        assert_eq!(level.active, mask);
        for (row, suffix) in [(0, "waterfall_top"), (1, "waterfall_bottom")] {
            let (index, p) = placement(&level, ObjectType::EffectScenery, row);
            let context = placement_context(&level, index, p);
            assert!(p.definition.as_ref().is_some_and(|tag| tag.path.ends_with(suffix)), "{context}");
            assert!(p.flags.startup && p.flags.pvs_bound, "{context}");
            let expected = if elevator { BspMask::single(2) } else { BspMask::EMPTY };
            assert_eq!(created(&level, index).map(|object| object.bsps), Some(expected), "{context}: waterfall must start in both zone sets");
        }
        for row in [2, 3] {
            let (index, p) = placement(&level, ObjectType::EffectScenery, row);
            let context = placement_context(&level, index, p);
            assert!(p.definition.as_ref().is_some_and(|tag| tag.path.ends_with("ground_smoke")), "{context}");
            assert!(!p.flags.startup && p.flags.pvs_bound, "{context}");
            // The effect resource's local bit 1 refers to scenario BSP 3.
            assert_eq!(p.manual_bsps, BspMask::single(3), "{context}");
            assert_eq!(created(&level, index).map(|object| object.bsps), smoke.then_some(BspMask::single(3)), "{context}");
        }
        let (parent, parent_placement) = placement(&level, ObjectType::Machine, 0);
        let (door, door_placement) = placement(&level, ObjectType::Machine, 6);
        let door_context = placement_context(&level, door, door_placement);
        let parent_link = door_placement.parent.as_ref().unwrap_or_else(|| panic!("{door_context}: inner elevator door has no parent"));
        assert_eq!(Some(parent_link.name), parent_placement.name, "{door_context}");
        assert_eq!(parent_link.parent_marker, "elevator_doors", "{door_context}");
        for (index, p, name) in [(parent, parent_placement, "dm_elev_01"), (door, door_placement, "dm_elev_inner_door_01")] {
            let context = placement_context(&level, index, p);
            assert_eq!(p.name.map(|name| level.scenario.object_names[usize::from(name)].name.as_str()), Some(name), "{context}");
            assert_eq!(created(&level, index).map(|object| object.bsps), elevator.then_some(BspMask::single(2)), "{context}");
        }
    }
}

#[test]
fn sc100_creates_the_manual_rack_only_with_the_editor_option() {
    let Some(kit) = kit(GameId::Halo3Odst, "BLAM_TEST_ODSTEK") else { return };
    let path = r"levels\atlas\sc100\sc100";
    for not_automatically in [false, true] {
        // set_050 contains the rack and the automatic escape-pod smoke.
        let options = CreationOptions { not_automatically, ..CreationOptions::default() };
        let level = load(&kit, path, 3, &options);
        assert_eq!(level.active, BspMask(0x9));
        let (rack, p) = placement(&level, ObjectType::Scenery, 4);
        let context = placement_context(&level, rack, p);
        assert!(p.flags.not_automatically, "{context}");
        assert_eq!(p.name.map(|name| level.scenario.object_names[usize::from(name)].name.as_str()), Some("sc_rack_01"), "{context}");
        assert_eq!(level.collision.bsp_containing(level.active, p.position), Some(0), "{context}");
        assert_eq!(created(&level, rack).is_some(), not_automatically, "{context}; not automatically option = {not_automatically}");
        let (smoke, p) = placement(&level, ObjectType::EffectScenery, 0);
        let context = placement_context(&level, smoke, p);
        assert!(p.definition.as_ref().is_some_and(|tag| tag.path.ends_with("dare_pod_smoke_main")), "{context}");
        assert!(created(&level, smoke).is_some(), "{context}");
    }
}

#[test]
fn sc130_refresh_retires_only_the_edited_automatic_placement_outside_the_bsp() {
    let Some(kit) = kit(GameId::Halo3Odst, "BLAM_TEST_ODSTEK") else { return };
    let path = r"levels\atlas\sc130\sc130";
    let options = CreationOptions::default();
    let level = load(&kit, path, 0, &options);
    let (smoke, p) = placement(&level, ObjectType::EffectScenery, 2);
    let (_, neighbor) = placement(&level, ObjectType::EffectScenery, 3);
    let context = placement_context(&level, smoke, p);
    assert!(!p.flags.not_automatically && !p.flags.startup, "{context}");
    assert_eq!(level.collision.bsp_containing(level.active, p.position), Some(3), "{context}");
    assert_eq!(created(&level, smoke).map(|object| object.bsps), Some(BspMask::single(3)), "{context}: zone pass must create the smoke");
    let mut document = read_document_model(&kit, path).expect("read sc130 scenario");
    assert_eq!(SubjectRef::of_placement(&document.placements[smoke as usize]), SubjectRef::of_placement(p), "{context}");
    let outside = RealPoint3d { x: 100_000.0, y: 100_000.0, z: 100_000.0 };
    assert_eq!(level.collision.bsp_containing(level.active, outside), None);
    assert_eq!(level.collision.bsp_containing(level.active, neighbor.position), Some(3));

    for (position, expected) in [(neighbor.position, PatchKind::Transform), (outside, PatchKind::Retire)] {
        document.placements[smoke as usize].position = position;
        let plan = plan_sync(&level, &document, &options);
        assert!(plan.reload.is_none(), "{context}; moved to {position:?}: {:?}", plan.reload);
        let changes: Vec<_> = plan.changes.iter().map(|change| (change.placement, change.kind)).collect();
        assert_eq!(changes, [(smoke, expected)], "{context}; moved to {position:?}");
        let retained: Vec<_> = level.objects.iter().copied().filter(|object| expected != PatchKind::Retire || object.placement != smoke).collect();
        assert_eq!(plan.created, retained, "the startup waterfalls and other placements keep their original records");
    }
}

const SC130: &str = r"levels\atlas\sc130\sc130";
const EFFECTS_PATH: &str = r"levels\atlas\sc130\resources\sc130";
const EFFECTS_GROUP: &str = "scenario_effect_scenery_resource";
const OUTSIDE: RealPoint3d = RealPoint3d { x: 100_000.0, y: 100_000.0, z: 100_000.0 };

fn sc130_effects(kit: &BackendTags) -> (TagFile, PlacementPaths) {
    let resource = kit.read_tag(EFFECTS_GROUP, EFFECTS_PATH).expect("sc130 effect scenery resource");
    let paths = placement_paths(resource.root().definition(), GameId::Halo3Odst, ObjectType::EffectScenery, TagRole::Resource(EFFECTS_GROUP))
        .expect("effect scenery resource paths");
    (resource, paths)
}

fn edit_effect_position(resource: &mut TagFile, paths: &PlacementPaths, row: u32, position: RealPoint3d) {
    resource.root_mut().field_path_mut(&paths.field_path(row, paths.position)).unwrap().set(TagFieldData::RealPoint3d(position)).unwrap();
}

#[test]
fn odst_edit_reload_preserves_the_unmodified_placement_table() {
    let Some(kit) = kit(GameId::Halo3Odst, "BLAM_TEST_ODSTEK") else { return };
    let options = CreationOptions { not_automatically: true, ..CreationOptions::default() };
    let path = r"levels\multi\riverworld\riverworld";
    let level = load(&kit, path, 0, &options);
    let (outside, p) = placement(&level, ObjectType::Scenery, 105);
    assert_eq!(level.collision.bsp_containing(level.active, p.position), None);
    assert!(created(&level, outside).is_some());
    let refresh = OdstPlacementRefresh::capture(&level, None).expect("ODST refresh");
    let mut reloaded = load(&kit, path, 0, &options);
    refresh.apply(&mut reloaded, &options).expect("apply unchanged refresh");
    assert_eq!(reloaded.objects, level.objects);
    let document = read_document_model(&kit, path).unwrap();
    let plan = plan_sync(&reloaded, &document, &options);
    assert!(plan.reload.is_none() && plan.changes.is_empty(), "{plan:?}");
}

#[test]
fn odst_edit_reload_moves_smoke_and_keeps_the_live_pose_of_a_rejected_startup_edit() {
    let Some(kit) = kit(GameId::Halo3Odst, "BLAM_TEST_ODSTEK") else { return };
    let options = CreationOptions::default();
    let level = load(&kit, SC130, 0, &options);
    let (waterfall, startup) = placement(&level, ObjectType::EffectScenery, 0);
    let (smoke, _) = placement(&level, ObjectType::EffectScenery, 2);
    let (neighbor, beside) = placement(&level, ObjectType::EffectScenery, 3);
    let refresh = OdstPlacementRefresh::capture(&level, None).unwrap();
    let (mut resource, paths) = sc130_effects(&kit);
    edit_effect_position(&mut resource, &paths, 0, OUTSIDE);
    edit_effect_position(&mut resource, &paths, 2, beside.position);
    let provider = kit.with_document(EFFECTS_GROUP, EFFECTS_PATH, resource.clone());
    let document = read_document_model(&provider, SC130).unwrap();
    let plan = plan_sync(&level, &document, &options);
    assert!(plan.reload.is_none(), "{plan:?}");
    assert_eq!(plan.changes.iter().map(|c| (c.placement, c.kind)).collect::<Vec<_>>(), [(smoke, PatchKind::Transform)]);

    let mut reloaded = load(&provider, SC130, 0, &options);
    assert_eq!(reloaded.scenario.placements[waterfall as usize].position, OUTSIDE);
    refresh.apply(&mut reloaded, &options).unwrap();
    assert_eq!(reloaded.objects, plan.created);
    assert_eq!(reloaded.scenario.placements[waterfall as usize].position, startup.position);
    assert_eq!(reloaded.scenario.placements[smoke as usize].position, beside.position);

    edit_effect_position(&mut resource, &paths, 3, OUTSIDE);
    let provider = provider.with_document(EFFECTS_GROUP, EFFECTS_PATH, resource);
    let document = read_document_model(&provider, SC130).unwrap();
    let next = plan_sync(&reloaded, &document, &options);
    assert!(next.reload.is_none(), "{next:?}");
    assert_eq!(next.changes.iter().map(|c| (c.placement, c.kind)).collect::<Vec<_>>(), [(neighbor, PatchKind::Retire)]);
    assert_eq!(next.created.iter().find(|object| object.placement == waterfall), created(&level, waterfall));
}

#[test]
fn odst_edit_reload_adds_rows_in_placement_order_without_reviving_a_shifted_retirement() {
    let Some(kit) = kit(GameId::Halo3Odst, "BLAM_TEST_ODSTEK") else { return };
    let options = CreationOptions::default();
    let level = load(&kit, SC130, 0, &options);
    let (smoke, _) = placement(&level, ObjectType::EffectScenery, 2);
    let (_, neighbor) = placement(&level, ObjectType::EffectScenery, 3);
    let inside = neighbor.position;
    let (mut resource, paths) = sc130_effects(&kit);
    edit_effect_position(&mut resource, &paths, 2, OUTSIDE);
    let provider = kit.with_document(EFFECTS_GROUP, EFFECTS_PATH, resource.clone());
    let document = read_document_model(&provider, SC130).unwrap();
    let plan = plan_sync(&level, &document, &options);
    assert!(plan.reload.is_none(), "{plan:?}");
    assert_eq!(plan.changes.iter().map(|c| (c.placement, c.kind)).collect::<Vec<_>>(), [(smoke, PatchKind::Retire)]);
    let refresh = OdstPlacementRefresh::capture(&level, Some((&document.placements, &[smoke]))).unwrap();

    let [added, outside] = [0x0080_1101, 0x0080_1102];
    assert!(!document.placements.iter().any(|p| [added, outside].contains(&p.unique_id)));
    {
        let mut root = resource.root_mut();
        let mut field = root.field_path_mut(paths.block).unwrap();
        let mut block = field.as_block_mut().unwrap();
        let copy = block.duplicate_element(3).unwrap();
        block.move_element(copy, 2).unwrap();
        assert_eq!(block.duplicate_element(3).unwrap(), 4);
    }
    for (row, id) in [(2, added), (4, outside)] {
        resource.root_mut().field_path_mut(&paths.field_path(row, paths.unique_id.unwrap())).unwrap().set(TagFieldData::LongInteger(id as i32)).unwrap();
        resource.root_mut().field_path_mut(&paths.field_path(row, paths.name)).unwrap().set(TagFieldData::ShortBlockIndex(-1)).unwrap();
    }
    let provider = provider.with_document(EFFECTS_GROUP, EFFECTS_PATH, resource.clone());
    let mut reloaded = load(&provider, SC130, 0, &options);
    let (added_row, added_placement) = placement(&reloaded, ObjectType::EffectScenery, 2);
    let (retired, _) = placement(&reloaded, ObjectType::EffectScenery, 3);
    let (outside_row, outside_placement) = placement(&reloaded, ObjectType::EffectScenery, 4);
    assert_eq!(smoke, added_row, "the inserted object now occupies the old retirement index");
    assert_eq!(added_placement.unique_id, added);
    assert_eq!(outside_placement.unique_id, outside);
    assert!(created(&reloaded, retired).is_some() && created(&reloaded, outside_row).is_some(), "initial zone creation would keep both outside rows");
    refresh.apply(&mut reloaded, &options).unwrap();
    assert!(created(&reloaded, added_row).is_some());
    assert!(created(&reloaded, retired).is_none() && created(&reloaded, outside_row).is_none());
    assert!(reloaded.objects.windows(2).all(|pair| pair[0].placement < pair[1].placement));

    edit_effect_position(&mut resource, &paths, 3, inside);
    let provider = provider.with_document(EFFECTS_GROUP, EFFECTS_PATH, resource);
    let document = read_document_model(&provider, SC130).unwrap();
    let next = plan_sync(&reloaded, &document, &options);
    assert!(next.reload.as_deref().is_some_and(|why| why.contains("is now created")), "{next:?}");
    let refresh = OdstPlacementRefresh::capture(&reloaded, None).unwrap();
    let mut next_load = load(&provider, SC130, 0, &options);
    refresh.apply(&mut next_load, &options).unwrap();
    assert!(created(&next_load, added_row).is_some() && created(&next_load, retired).is_some());
    assert!(created(&next_load, outside_row).is_none(), "an unrelated edit does not recreate an earlier rejected addition");
}

#[test]
fn odst_refresh_does_not_give_two_live_rows_the_same_name() {
    let Some(kit) = kit(GameId::Halo3Odst, "BLAM_TEST_ODSTEK") else { return };
    let options = CreationOptions::default();
    let mut level = load(&kit, SC130, 0, &options);
    let (owner, _) = placement(&level, ObjectType::EffectScenery, 2);
    let (edited, _) = placement(&level, ObjectType::EffectScenery, 3);
    let name = level.scenario.object_names.len() as u16;
    for (index, text) in [(owner, "first smoke"), (edited, "second smoke")] {
        level.scenario.placements[index as usize].name = Some(level.scenario.object_names.len() as u16);
        level.scenario.object_names.push(ObjectName { name: text.to_owned(), placement: Some(index) });
    }
    assert!(created(&level, owner).is_some() && created(&level, edited).is_some());
    let mut document = level.scenario.clone();
    document.placements[edited as usize].name = Some(name);
    let (objects, retired) = creation_change(&level, &document, &options).unwrap();
    assert_eq!(retired, [edited]);
    assert!(objects.iter().any(|object| object.placement == owner));
}

fn install_rows(level: &mut Level, document: &ScenarioModel, options: &CreationOptions) {
    level.scenario = document.clone();
    let skies: Vec<_> = level.bsps.iter().map(|bsp| (bsp.index, bsp.structure.clusters.iter().map(|cluster| cluster.sky).collect())).collect();
    object_placement_attach(&mut level.scenario, level.active, &skies, &level.collision);
    level.objects = objects_create_from_scenario(&level.scenario, level.active, options, &level.collision);
}

fn two_bsp_rows(level: &Level) -> ScenarioModel {
    let mut document = level.scenario.clone();
    let (_, smoke) = placement(level, ObjectType::EffectScenery, 2);
    let (_, other_definition) = placement(level, ObjectType::EffectScenery, 0);
    let mut rows = [smoke.clone(), other_definition.clone()];
    for (i, (row, bsp)) in rows.iter_mut().zip([0, 3]).enumerate() {
        let other = BspMask(level.active.0 & !BspMask::single(bsp).0);
        let position = level.scenario.placements.iter().map(|p| p.position)
            .find(|&p| level.collision.bsp_containing(level.active, p) == Some(bsp)
                && level.collision.bsp_containing(other, p).is_none()
                && level.collision.bsps_touching_sphere(other, p, 0.0).is_empty())
            .expect("an authored point only in the fixture BSP");
        row.source = PlacementSource::Scenario;
        row.block_index = i as u32;
        row.unique_id = i as u32 + 1;
        row.position = position;
        row.parent = None;
        row.name = None;
        row.editor_folder = None;
        row.flags = Default::default();
        row.bsp_policy = BspPolicy::AlwaysPlaced;
        row.manual_bsps = BspMask::EMPTY;
        row.stored_can_attach = BspMask::EMPTY;
        row.bounds = Some((RealPoint3d::default(), 0.0));
    }
    document.placements = rows.into();
    document.object_names.clear();
    document
}

#[test]
fn odst_retype_then_invalid_startup_move_keeps_the_accepted_definition_and_pose() {
    let Some(kit) = kit(GameId::Halo3Odst, "BLAM_TEST_ODSTEK") else { return };
    let options = CreationOptions::default();
    let mut base = load(&kit, SC130, 0, &options);
    let mut document = two_bsp_rows(&base);
    document.placements[0].flags.startup = true;
    install_rows(&mut base, &document, &options);
    let accepted_pose = document.placements[1].position;
    let accepted_definition = document.placements[1].definition.clone();
    assert_ne!(document.placements[0].position, accepted_pose);
    assert_ne!(document.placements[0].definition, accepted_definition);

    document.placements[0].position = accepted_pose;
    document.placements[0].definition = accepted_definition.clone();
    let retyped = plan_sync(&base, &document, &options);
    assert!(retyped.reload.is_none(), "{:?}", retyped.reload);
    assert_eq!(retyped.changes[0].kind, PatchKind::Rebuild);
    let live = retyped.odst_state.as_ref().unwrap();

    document.placements[0].position = OUTSIDE;
    let rejected = plan_sync_from(&base, &document, &options, Some(live), None);
    assert!(rejected.reload.is_none(), "{:?}", rejected.reload);
    assert_eq!(rejected.kept_startup, [0]);
    assert_eq!(rejected.created, retyped.created);
    assert_eq!(rejected.changes[0].kind, PatchKind::Rebuild);
    assert_eq!(rejected.changes[0].document.position, accepted_pose);

    document.object_names.push(ObjectName { name: "unrelated".into(), placement: None });
    let mut reloaded = load(&kit, SC130, 0, &options);
    install_rows(&mut reloaded, &document, &options);
    rejected.odst_state.unwrap().apply(&mut reloaded, &options).unwrap();
    assert_eq!(reloaded.objects, retyped.created);
    assert_eq!(reloaded.scenario.placements[0].position, accepted_pose);
    assert_eq!(reloaded.scenario.placements[0].definition, accepted_definition);
    let next = OdstPlacementRefresh::capture_document(&reloaded, &document).unwrap();
    let unchanged = plan_sync_from(&reloaded, &document, &options, Some(&next), None);
    assert!(unchanged.changes.is_empty() && unchanged.kept_startup.is_empty());
}

#[test]
fn odst_edit_reload_preserves_the_record_of_a_cross_bsp_rebuild() {
    let Some(kit) = kit(GameId::Halo3Odst, "BLAM_TEST_ODSTEK") else { return };
    let options = CreationOptions::default();
    let mut base = load(&kit, SC130, 0, &options);
    let mut document = two_bsp_rows(&base);
    install_rows(&mut base, &document, &options);
    assert_eq!(created(&base, 0).map(|object| object.bsps), Some(BspMask::single(0)));

    document.placements[0].position = document.placements[1].position;
    document.placements[0].flags.dead = true;
    let moved = plan_sync(&base, &document, &options);
    assert!(moved.reload.is_none(), "{:?}", moved.reload);
    assert_eq!(moved.changes[0].kind, PatchKind::Rebuild);
    assert_eq!(moved.created[0].bsps, BspMask::single(3));

    document.placements[0].editor_folder = Some(0);
    let metadata = plan_sync_from(&base, &document, &options, moved.odst_state.as_ref(), None);
    assert_eq!(metadata.created, moved.created);
    document.object_names.push(ObjectName { name: "unrelated".into(), placement: None });
    let mut reloaded = load(&kit, SC130, 0, &options);
    install_rows(&mut reloaded, &document, &options);
    metadata.odst_state.unwrap().apply(&mut reloaded, &options).unwrap();
    assert_eq!(created(&reloaded, 0), Some(&moved.created[0]));
}

#[test]
fn odst_undo_to_an_outside_zone_load_pose_does_not_revive_a_retired_row() {
    let Some(kit) = kit(GameId::Halo3Odst, "BLAM_TEST_ODSTEK") else { return };
    let options = CreationOptions::default();
    let mut base = load(&kit, SC130, 0, &options);
    let mut document = two_bsp_rows(&base);
    document.placements[0].position = OUTSIDE;
    document.placements[0].stored_can_attach = BspMask::single(3);
    install_rows(&mut base, &document, &options);
    assert!(created(&base, 0).is_some(), "the zone pass uses the stored attachment bit");

    document.placements[1].editor_folder = Some(0);
    let metadata = plan_sync(&base, &document, &options);
    assert!(metadata.changes.is_empty() && metadata.odst_state.is_some());
    document.placements[0].position.x += 10.0;
    let retired = plan_sync_from(&base, &document, &options, metadata.odst_state.as_ref(), None);
    assert_eq!(retired.changes[0].kind, PatchKind::Retire);
    document.placements[0].position = OUTSIDE;
    let undo = plan_sync_from(&base, &document, &options, retired.odst_state.as_ref(), None);
    assert_eq!(undo.changes[0].kind, PatchKind::Retire);
    assert!(undo.created.iter().all(|object| object.placement != 0));
}

#[test]
fn odst_reorder_and_invalid_moves_use_unique_names_or_refuse_ambiguous_datum_transfer() {
    let Some(kit) = kit(GameId::Halo3Odst, "BLAM_TEST_ODSTEK") else { return };
    let options = CreationOptions::default();
    let mut level = load(&kit, SC130, 0, &options);
    for named in [true, false] {
        let mut document = two_bsp_rows(&level);
        document.placements[1].definition = document.placements[0].definition.clone();
        let first = document.placements[0].position;
        let second = document.placements[1].position;
        for (i, p) in document.placements.iter_mut().enumerate() {
            p.flags.startup = true;
            p.unique_id = 0;
            if named {
                p.name = Some(i as u16);
                document.object_names.push(ObjectName { name: format!("object {i}"), placement: Some(i as u32) });
            }
        }
        install_rows(&mut level, &document, &options);
        let refresh = OdstPlacementRefresh::capture_document(&level, &document).unwrap();
        document.placements.swap(0, 1);
        for (i, p) in document.placements.iter_mut().enumerate() {
            p.block_index = i as u32;
            p.position = RealPoint3d { x: OUTSIDE.x + i as f32, ..OUTSIDE };
        }
        install_rows(&mut level, &document, &options);
        refresh.apply(&mut level, &options).unwrap();
        if named {
            assert_eq!(level.objects.len(), 2);
            assert_eq!(level.scenario.placements[0].position, second);
            assert_eq!(level.scenario.placements[1].position, first);
        } else {
            assert!(level.objects.is_empty(), "neither unkeyed row may inherit an old startup datum");
        }
        // Restore the real fixture for the next case's collision and rows.
        level = load(&kit, SC130, 0, &options);
    }
}
