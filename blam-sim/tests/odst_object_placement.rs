//! ODST's Sapien placement passes through real scenario tags and BSP
//! collision: what a load creates, and what an edited row does to the objects
//! that stand.
//!
//! Kits from `BLAM_TEST_ODSTEK` and `BLAM_TEST_H3EK` (the control); a kit that
//! is not set is passed over.

mod visibility_common;

use blam_sim::objects::object_placement::{
    CreatedObject, CreationOptions, ObjectType, object_placement_attach, objects_create_from_scenario, placement_transform,
};
use blam_sim::physics::collisions::BspPointQuery;
use blam_sim::scenario::level_edit::{LevelUpdate, PlacedKind, ScenarioChange};
use blam_sim::scenario::scenario::{Placement, PlacementSource, Placements, ScenarioModel};
use blam_sim::scenario::scenario_constants::{BspMask, PlacementSlot};
use blam_sim::scenario::scenario_edit::{PlacementPaths, TagRole, placement_paths};
use blam_sim::scenario::scenario_zone_sets::BspSelection;
use blam_sim::scenario::scenario_zone_state::{Level, LevelInputs, LoadedLevel};
use blam_sim::structures::cluster_partitions::engine_point;
use blam_sim::tag_files::Tags;
use blam_tags::game::GameId;
use blam_tags::math::RealPoint3d;
use blam_tags::math::matrix_math::transform_point;
use blam_tags::{TagChange, TagFieldData, TagFile, TagKey};
use visibility_common::{Documents, kit, loaded_level};

const RIVERWORLD: &str = r"levels\multi\riverworld\riverworld";
const SC130: &str = r"levels\atlas\sc130\sc130";
const OUTSIDE: RealPoint3d = RealPoint3d { x: 100_000.0, y: 100_000.0, z: 100_000.0 };

fn load(tags: &Tags, path: &str, zone: u16, creation: &CreationOptions) -> Level {
    let inputs = LevelInputs { scenario: path, selection: Some(BspSelection::ZoneSet(zone)), creation: creation.clone(), previous: None, threads: 4 };
    Level::load(tags, &inputs).unwrap_or_else(|error| panic!("{path}, zone {zone}: {error}"))
}

/// The group of the resource that holds placements of `kind`.
fn resource_group(kind: ObjectType) -> &'static str {
    match kind {
        ObjectType::Scenery => "scenario_scenery_resource",
        ObjectType::Machine => "scenario_devices_resource",
        ObjectType::EffectScenery => "scenario_effect_scenery_resource",
        _ => panic!("no fixture resource group for {kind:?}"),
    }
}

/// The scenario's own resource of `kind` (`resources\` beside it), and which
/// tag of the scenario it is.
fn resource(tags: &Tags, scenario: &ScenarioModel, kind: ObjectType) -> (PlacementSource, TagKey) {
    let (directory, name) = scenario.path.rsplit_once('\\').expect("scenario path includes a directory");
    let path = format!(r"{directory}\resources\{name}");
    let layer = scenario
        .layers
        .iter()
        .find(|layer| tags.group_name(layer.key.group).as_deref() == Some(resource_group(kind)) && layer.key.name.as_str().eq_ignore_ascii_case(&path))
        .unwrap_or_else(|| panic!("{:?} {}: missing {path}.{}", scenario.game, scenario.path, resource_group(kind)));
    (layer.source, layer.key.clone())
}

/// Element `row` of the scenario's own resource of `kind`.
fn placement<'l>(tags: &Tags, level: &'l Level, kind: ObjectType, row: usize) -> (PlacementSlot, &'l Placement) {
    let scenario = &level.scenario;
    let (source, key) = resource(tags, scenario, kind);
    let slot = scenario
        .placements
        .at(source, kind, row)
        .unwrap_or_else(|| panic!("{:?} {}: missing {} {kind:?}[{row}]", scenario.game, scenario.path, key.name.as_str()));
    (slot, &scenario.placements[slot])
}

fn placement_context(level: &Level, slot: PlacementSlot, p: &Placement) -> String {
    format!(
        "{:?} {} {:?} active {:#x}: {:?} {:?}[{}] (placement {}), definition {:?}, at {:?}, flags {:?}, attach {:#x}, manual {:#x}",
        level.scenario.game,
        level.scenario.path,
        level.selection,
        level.active.0,
        p.source,
        p.kind,
        p.block_index,
        slot.0,
        p.definition.as_ref().map(|tag| tag.path.as_str()),
        p.position,
        p.flags,
        p.stored_can_attach.0,
        p.manual_bsps.0
    )
}

/// The object that stands for `slot`.
fn created(level: &Level, slot: PlacementSlot) -> Option<&CreatedObject> {
    level.objects.iter().find(|object| object.placement == slot.0 && !object.gone)
}

/// `scenario` with its placements as `edit` leaves them.
fn with_rows(scenario: &ScenarioModel, edit: impl FnOnce(&mut Vec<Placement>)) -> ScenarioModel {
    let mut rows: Vec<Placement> = (0..scenario.placements.slots()).map(|slot| scenario.placements[slot].clone()).collect();
    edit(&mut rows);
    ScenarioModel { placements: Placements::new(rows), ..scenario.clone() }
}

#[test]
fn riverworld_never_placed_is_an_odst_creation_gate() {
    let default = CreationOptions::default();
    let include_manual = CreationOptions { not_automatically: true, ..CreationOptions::default() };
    for game in [GameId::Halo3Odst, GameId::Halo3] {
        let Some(kit) = kit(game) else { continue };
        let tags = kit.tags();
        let level = load(&tags, RIVERWORLD, 0, &default);
        assert_eq!(level.active, BspMask::single(0));
        let (ordinary, ordinary_placement) = placement(&tags, &level, ObjectType::Scenery, 105);
        let (never, never_placement) = placement(&tags, &level, ObjectType::Scenery, 106);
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
        let (pulse, pulse_placement) = placement(&tags, &level, ObjectType::Scenery, 107);
        let pulse_context = placement_context(&level, pulse, pulse_placement);
        assert!(pulse_placement.definition.as_ref().is_some_and(|tag| tag.path.ends_with(r"tower_pulse\tower_pulse")), "{pulse_context}");
        assert_eq!(level.collision.bsp_containing(level.active, pulse_placement.position), Some(0), "{pulse_context}");
        let mut inside = with_rows(&level.scenario, |rows| {
            for slot in [ordinary, never] {
                rows[slot.at()].position = pulse_placement.position;
            }
        });
        let skies: Vec<_> = level.bsps.iter().map(|bsp| (bsp.index, bsp.structure.clusters.iter().map(|cluster| cluster.sky).collect())).collect();
        object_placement_attach(&mut inside, level.active, &skies, &*level.collision);
        for options in [&default, &include_manual] {
            let objects = objects_create_from_scenario(&inside, level.active, options, &*level.collision);
            assert!(objects.iter().any(|object| object.placement == ordinary.0), "{ordinary_context}; moved to {:?}", pulse_placement.position);
            assert_eq!(
                objects.iter().any(|object| object.placement == never.0),
                game == GameId::Halo3,
                "{never_context}; moved to {:?}; not automatically option = {}",
                pulse_placement.position,
                options.not_automatically
            );
        }
    }
}

#[test]
fn sc130_starts_the_waterfalls_and_gates_ground_smoke_and_elevator_by_bsp() {
    let Some(kit) = kit(GameId::Halo3Odst) else { return };
    let tags = kit.tags();
    // set_000_005: smoke's BSP. set_000_010_020: the inner elevator's BSP.
    for (zone, mask, smoke, elevator) in [(0, BspMask(0x9), true, false), (3, BspMask(0x7), false, true)] {
        let level = load(&tags, SC130, zone, &CreationOptions::default());
        assert_eq!(level.active, mask);
        for (row, suffix) in [(0, "waterfall_top"), (1, "waterfall_bottom")] {
            let (slot, p) = placement(&tags, &level, ObjectType::EffectScenery, row);
            let context = placement_context(&level, slot, p);
            assert!(p.definition.as_ref().is_some_and(|tag| tag.path.ends_with(suffix)), "{context}");
            assert!(p.flags.startup && p.flags.pvs_bound, "{context}");
            let expected = if elevator { BspMask::single(2) } else { BspMask::EMPTY };
            assert_eq!(created(&level, slot).map(|object| object.bsps), Some(expected), "{context}: waterfall must start in both zone sets");
        }
        for row in [2, 3] {
            let (slot, p) = placement(&tags, &level, ObjectType::EffectScenery, row);
            let context = placement_context(&level, slot, p);
            assert!(p.definition.as_ref().is_some_and(|tag| tag.path.ends_with("ground_smoke")), "{context}");
            assert!(!p.flags.startup && p.flags.pvs_bound, "{context}");
            // The effect resource's local bit 1 refers to scenario BSP 3.
            assert_eq!(p.manual_bsps, BspMask::single(3), "{context}");
            assert_eq!(created(&level, slot).map(|object| object.bsps), smoke.then_some(BspMask::single(3)), "{context}");
        }
        let (parent, parent_placement) = placement(&tags, &level, ObjectType::Machine, 0);
        let (door, door_placement) = placement(&tags, &level, ObjectType::Machine, 6);
        let door_context = placement_context(&level, door, door_placement);
        let parent_link = door_placement.parent.as_ref().unwrap_or_else(|| panic!("{door_context}: inner elevator door has no parent"));
        assert_eq!(Some(parent_link.name), parent_placement.name, "{door_context}");
        assert_eq!(parent_link.parent_marker, "elevator_doors", "{door_context}");
        for (slot, p, name) in [(parent, parent_placement, "dm_elev_01"), (door, door_placement, "dm_elev_inner_door_01")] {
            let context = placement_context(&level, slot, p);
            assert_eq!(p.name.map(|name| level.scenario.object_names[usize::from(name)].name.as_str()), Some(name), "{context}");
            assert_eq!(created(&level, slot).map(|object| object.bsps), elevator.then_some(BspMask::single(2)), "{context}");
        }
    }
}

#[test]
fn sc100_creates_the_manual_rack_only_with_the_editor_option() {
    let Some(kit) = kit(GameId::Halo3Odst) else { return };
    let tags = kit.tags();
    for not_automatically in [false, true] {
        // set_050 contains the rack and the automatic escape-pod smoke.
        let options = CreationOptions { not_automatically, ..CreationOptions::default() };
        let level = load(&tags, r"levels\atlas\sc100\sc100", 3, &options);
        assert_eq!(level.active, BspMask(0x9));
        let (rack, p) = placement(&tags, &level, ObjectType::Scenery, 4);
        let context = placement_context(&level, rack, p);
        assert!(p.flags.not_automatically, "{context}");
        assert_eq!(p.name.map(|name| level.scenario.object_names[usize::from(name)].name.as_str()), Some("sc_rack_01"), "{context}");
        assert_eq!(level.collision.bsp_containing(level.active, p.position), Some(0), "{context}");
        assert_eq!(created(&level, rack).is_some(), not_automatically, "{context}; not automatically option = {not_automatically}");
        let (smoke, p) = placement(&tags, &level, ObjectType::EffectScenery, 0);
        let context = placement_context(&level, smoke, p);
        assert!(p.definition.as_ref().is_some_and(|tag| tag.path.ends_with("dare_pod_smoke_main")), "{context}");
        assert!(created(&level, smoke).is_some(), "{context}");
    }
}

/// A level over documents, and the resource whose rows a test edits.
struct Edited {
    documents: Documents,
    key: TagKey,
    paths: PlacementPaths,
    level: LoadedLevel,
}

impl Edited {
    fn open(path: &str, kind: ObjectType) -> Option<Self> {
        let documents = Documents::over_kit(GameId::Halo3Odst)?;
        let tags = documents.kit.tags();
        let level = loaded_level(&tags, path, Some(BspSelection::ZoneSet(0)));
        let (_, key) = resource(&tags, &level.level.scenario, kind);
        let paths = placement_paths(documents.now(&key).root().definition(), GameId::Halo3Odst, kind, TagRole::Resource(resource_group(kind)))
            .unwrap_or_else(|error| panic!("{path}: {error:?}"));
        Some(Self { documents, key, paths, level })
    }

    fn placement(&self, kind: ObjectType, row: usize) -> (PlacementSlot, Placement) {
        let (slot, p) = placement(&self.documents.kit.tags(), &self.level.level, kind, row);
        (slot, p.clone())
    }

    /// Row `row` stands at `position` from now on; what that does to the level.
    fn move_row(&mut self, row: u32, position: RealPoint3d) -> ScenarioChange {
        let path = self.paths.field_path(row, self.paths.position);
        self.edit(|tag| tag.root_mut().field_path_mut(&path).unwrap().set(TagFieldData::RealPoint3d(position)).unwrap())
    }

    /// The level goes on as the edit leaves it.
    fn edit(&mut self, edit: impl FnOnce(&mut TagFile)) -> ScenarioChange {
        let change: TagChange = self.documents.edit(&self.key, edit);
        let after = self.level.edited(&self.documents.kit.tags(), &[change], 4).unwrap_or_else(|error| panic!("{error}"));
        assert!(!matches!(after.update, LevelUpdate::Reload(_)), "{:?}", after.update);
        self.level = LoadedLevel::clone(&after.level);
        after
    }

    fn objects(&self) -> Vec<CreatedObject> {
        self.level.level.objects.to_vec()
    }
}

fn kinds(change: &ScenarioChange) -> Vec<(PlacementSlot, PlacedKind)> {
    change.placements.iter().map(|change| (change.slot, change.kind)).collect()
}

/// Only the edited row is asked where it stands (`0x1409FC4B0`): its neighbor
/// that the zone load made outside of every BSP stays.
#[test]
fn an_edit_does_not_refresh_a_neighbor_outside_the_bsps() {
    let Some(mut riverworld) = Edited::open(RIVERWORLD, ObjectType::Scenery) else { return };
    let (outside, p) = riverworld.placement(ObjectType::Scenery, 105);
    let (pulse, _) = riverworld.placement(ObjectType::Scenery, 107);
    let before = riverworld.objects();
    let context = placement_context(&riverworld.level.level, outside, &p);
    assert_eq!(riverworld.level.level.collision.bsp_containing(riverworld.level.level.active, p.position), None, "{context}");
    assert!(created(&riverworld.level.level, outside).is_some(), "{context}");

    let change = riverworld.move_row(107, OUTSIDE);
    assert_eq!(kinds(&change), [(pulse, PlacedKind::Gone)]);
    let expected: Vec<_> = before.iter().map(|object| CreatedObject { gone: object.gone || object.placement == pulse.0, ..*object }).collect();
    assert_eq!(riverworld.objects(), expected, "every other object keeps its row");

    // The location test (ODST 0x1409FE5B0) at the row's own place: its
    // position and its bounding center are in no BSP (seen), so the third
    // step decides, the definition's sphere against each BSP's collision
    // (0x1409FB400).
    let touching = {
        use blam_sim::objects::object_placement::ObjectOrigin;
        let objects = &riverworld.level.objects;
        let level = &riverworld.level.level;
        let (object, row) = objects.iter()
            .find(|(_, row)| matches!(row.origin, ObjectOrigin::Placed { placement, .. } if placement == outside.0))
            .unwrap_or_else(|| panic!("{context}: the zone load made it"));
        let sphere = objects.definition_of(object).expect("a definition").cull_bounds.world(&row.transform);
        let center = RealPoint3d { x: sphere.center[0], y: sphere.center[1], z: sphere.center[2] };
        assert_eq!(level.collision.bsp_containing(level.active, center), None, "{context}");
        !level.collision.bsps_touching_sphere(level.active, center, sphere.radius).is_empty()
    };
    // Edited itself it is asked: far away it is in no BSP and is gone unless
    // made at startup; back at its own place it is there again exactly when
    // its sphere touches a BSP, as the game's refresh (0x1409FC4B0) decides.
    riverworld.move_row(105, RealPoint3d { x: p.position.x + 10.0, ..OUTSIDE });
    assert_eq!(created(&riverworld.level.level, outside).is_some(), p.flags.startup, "{context}; moved away");
    riverworld.move_row(105, p.position);
    assert_eq!(created(&riverworld.level.level, outside).is_some(), p.flags.startup || touching, "{context}; moved back, sphere touching {touching}");
}

#[test]
fn a_moved_smoke_follows_its_row_and_goes_outside_the_bsps() {
    let Some(mut sc130) = Edited::open(SC130, ObjectType::EffectScenery) else { return };
    let (waterfall, top) = sc130.placement(ObjectType::EffectScenery, 0);
    let (smoke, _) = sc130.placement(ObjectType::EffectScenery, 2);
    let (_, neighbor) = sc130.placement(ObjectType::EffectScenery, 3);
    let before = sc130.objects();
    let index = |objects: &[CreatedObject], slot: PlacementSlot| objects.iter().position(|object| object.placement == slot.0);

    let moved = sc130.move_row(2, neighbor.position);
    assert_eq!(kinds(&moved).iter().map(|(slot, _)| *slot).collect::<Vec<_>>(), [smoke]);
    assert!(!matches!(moved.placements[0].kind, PlacedKind::Gone | PlacedKind::Data), "{:?}", moved.placements);
    assert_eq!(index(&sc130.objects(), smoke), index(&before, smoke));

    let gone = sc130.move_row(2, OUTSIDE);
    assert_eq!(kinds(&gone), [(smoke, PlacedKind::Gone)]);
    assert!(created(&sc130.level.level, smoke).is_none());

    // Back inside it takes the row it had.
    let back = sc130.move_row(2, neighbor.position);
    assert_eq!(kinds(&back), [(smoke, PlacedKind::Added)]);
    assert_eq!(index(&sc130.objects(), smoke), index(&before, smoke));

    // A startup object whose new place is in no BSP stays as it stands
    // (`0x1409FD8E0`).
    let standing = created(&sc130.level.level, waterfall).copied();
    assert!(top.flags.startup && standing.is_some());
    let kept = sc130.move_row(0, OUTSIDE);
    assert_eq!(kinds(&kept), [(waterfall, PlacedKind::Data)]);
    assert_eq!(created(&sc130.level.level, waterfall).copied(), standing);
}

/// New rows inside and outside of the BSPs: only the first has an object, at
/// the end of the table.
#[test]
fn an_added_row_is_asked_where_it_stands() {
    let Some(mut sc130) = Edited::open(SC130, ObjectType::EffectScenery) else { return };
    let before = sc130.objects();
    let (_, smoke) = sc130.placement(ObjectType::EffectScenery, 3);
    let [inside, outside] = [0x0080_1101, 0x0080_1102];
    let is_new = |p: &Placement| [inside, outside].contains(&p.unique_id);
    assert!(!sc130.level.level.scenario.placements.living().any(|(_, p)| is_new(p)));
    let paths = sc130.paths.clone();
    sc130.edit(|tag| {
        for (id, position) in [(inside, smoke.position), (outside, OUTSIDE)] {
            let row = {
                let mut root = tag.root_mut();
                let mut field = root.field_path_mut(paths.block).unwrap();
                field.as_block_mut().unwrap().duplicate_element(3).unwrap() as u32
            };
            for (field, value) in [
                (paths.unique_id.unwrap(), TagFieldData::LongInteger(id as i32)),
                (paths.name, TagFieldData::ShortBlockIndex(-1)),
                (paths.position, TagFieldData::RealPoint3d(position)),
            ] {
                tag.root_mut().field_path_mut(&paths.field_path(row, field)).unwrap().set(value).unwrap();
            }
        }
    });
    let level = &sc130.level.level;
    let standing: Vec<u32> = level.objects.iter().filter(|object| !object.gone).map(|object| level.scenario.placements[object.placement as usize].unique_id).collect();
    assert!(standing.contains(&inside) && !standing.contains(&outside));
    assert_eq!(level.objects[..before.len()], before, "no object that stood moves its row");
    assert_eq!(level.objects.len(), before.len() + 1);
}

/// Sapien never loads the level again for an edit: what its refreshes left
/// stands after the editor's reload too. The startup waterfall moved out of
/// every BSP stays where it stood, the smoke moved out stays gone.
#[test]
fn a_reload_keeps_what_the_edits_left() {
    let Some(mut sc130) = Edited::open(SC130, ObjectType::EffectScenery) else { return };
    let (waterfall, top) = sc130.placement(ObjectType::EffectScenery, 0);
    let (smoke, _) = sc130.placement(ObjectType::EffectScenery, 2);
    let standing = created(&sc130.level.level, waterfall).copied();
    assert!(top.flags.startup && standing.is_some());
    sc130.move_row(0, OUTSIDE);
    sc130.move_row(2, OUTSIDE);
    assert!(created(&sc130.level.level, smoke).is_none());

    let tags = sc130.documents.kit.tags();
    let inputs = LevelInputs {
        scenario: SC130, selection: Some(BspSelection::ZoneSet(0)), creation: CreationOptions::default(), previous: Some(&sc130.level), threads: 4,
    };
    let reloaded = LoadedLevel::load(&tags, &inputs).unwrap_or_else(|error| panic!("{error}"));
    let level = &reloaded.level;
    assert_eq!(created(level, waterfall).copied(), standing, "the waterfall stands as it stood");
    assert_eq!(level.scenario.placements[waterfall].position, top.position, "where it stood");
    assert!(created(level, smoke).is_none(), "the smoke stays gone");
    assert_eq!(level.objects.as_slice(), sc130.level.level.objects.as_slice());
}
