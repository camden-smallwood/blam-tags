//! `LoadedLevel::edited` on one level of each game: a row that moves, grows,
//! goes, comes back, is added, copied or reordered. After every edit the level
//! is the one a load of the edited scenario gives, and everything the edit does
//! not reach is the same memory as before: no BSP is read again.
//!
//! The scenario is edited as an open document over the kit's files, which stay
//! as they are. Kits from `BLAM_TEST_HCEEK`, `BLAM_TEST_H2EK`,
//! `BLAM_TEST_H3EK`, `BLAM_TEST_ODSTEK`, `BLAM_TEST_HREK`, `BLAM_TEST_H4EK`,
//! `BLAM_TEST_H2AEK` (roots); a kit that is not set is passed over.

mod visibility_common;

use std::collections::BTreeMap;
use std::sync::Arc;

use blam_sim::objects::object_placement::{CreatedObject, ObjectType};
use blam_sim::scenario::level_edit::{LevelUpdate, PlacedKind, ScenarioChange};
use blam_sim::scenario::scenario::{Placement, PlacementSource};
use blam_sim::scenario::scenario_constants::PlacementSlot;
use blam_sim::scenario::scenario_edit::{
    NewPlacement, PlacementAddress, PlacementPaths, TagRole, address_of, join_block_rows, new_placement_element, placement_paths,
    read_placement_transform, role_of, target_of, write_placement_transform,
};
use blam_sim::scenario::scenario_subjects::SubjectBlockId;
use blam_sim::scenario::scenario_zone_state::{Level, LevelInputs, LoadedLevel};
use blam_tags::game::GameId;
use blam_tags::{ChangeCause, ChangedParts, TagBlockElement, TagBlockMut, TagChange, TagFieldData, TagFile, TagKey, TagReferenceData};
use visibility_common::{Documents, inputs, loaded_level};

const GUARDIAN: &str = "levels\\multi\\guardian\\guardian";

/// A level whose scenario is edited.
struct Editing {
    documents: Documents,
    game: GameId,
    path: &'static str,
    level: Arc<LoadedLevel>,
}

/// The row under edit: where it stands in its tag, and that tag's field names.
struct Row {
    slot: PlacementSlot,
    kind: ObjectType,
    key: TagKey,
    role: TagRole,
    address: PlacementAddress,
    paths: PlacementPaths,
}

impl Editing {
    fn start(game: GameId, path: &'static str) -> Option<Self> {
        let documents = Documents::over_kit(game)?;
        let level = Arc::new(loaded_level(&documents.kit.tags(), path, None));
        Some(Self { documents, game, path, level })
    }

    /// The first scenery or crate that stands in the level, hangs on nothing
    /// and has no name another row could go by.
    fn free_row(&self) -> Row {
        let scenario = &self.level.scenario;
        let unique_ids = self.documents.kit.rules().scenario.unique_ids;
        let is_free = |placement: &Placement| {
            matches!(placement.kind, ObjectType::Scenery | ObjectType::Crate)
                && placement.parent.is_none()
                && placement.name.is_none()
                && placement.palette.is_some()
                && address_of(placement, scenario).is_some()
                && (!unique_ids || scenario.placements.living()
                    .filter(|(_, row)| row.source == placement.source && row.kind == placement.kind && row.unique_id == placement.unique_id)
                    .take(2)
                    .count() == 1)
        };
        let stands = |slot: PlacementSlot| self.level.level.objects.iter().any(|object| object.placement == slot.0);
        let (slot, placement) =
            scenario.placements.living().find(|(slot, placement)| is_free(placement) && stands(*slot)).unwrap_or_else(|| panic!("{}: no free row", self.path));
        let address = address_of(placement, scenario).expect("a row of a tag");
        let role = role_of(&address.tag).expect("a tag of a scenario");
        let key = scenario.layers[placement.source.layer()].key.clone();
        let subject = scenario.subject_of(slot);
        let owner = target_of(scenario, &subject).expect("an editable subject");
        assert_eq!((owner.key, owner.source, owner.role), (key.clone(), placement.source, role));
        let paths = placement_paths(self.documents.now(&key).definitions().root_struct(), self.game, placement.kind, role).expect("the fields of a row");
        Row { slot, kind: placement.kind, key, role, address, paths }
    }

    /// The level after `edit` in the tag `key`.
    fn edit(&mut self, key: &TagKey, edit: impl FnOnce(&mut TagFile)) -> ScenarioChange {
        let change = self.documents.edit(key, edit);
        self.take(change)
    }

    /// The level after `change`, which has to come without a load.
    fn take(&mut self, change: TagChange) -> ScenarioChange {
        let after = self.level.edited(&self.documents.kit.tags(), &[change], 4).unwrap_or_else(|error| panic!("{}: {error}", self.path));
        assert!(!matches!(after.update, LevelUpdate::Reload(_)), "{}: {:?}", self.path, after.update);
        keeps_the_load(&self.level, &after.level);
        self.level = Arc::clone(&after.level);
        after
    }

    fn at(&self, slot: PlacementSlot) -> Option<usize> {
        self.level.level.objects.iter().position(|object| object.placement == slot.0 && !object.gone)
    }

    /// The level is the one a load of the documents as they are now gives.
    fn is_a_fresh_load(&self, what: &str) -> LoadedLevel {
        let what = format!("{} after {what}", self.path);
        let fresh = loaded_level(&self.documents.kit.tags(), self.path, None);
        let (ours, theirs) = (rows(&self.level), rows(&fresh));
        assert_eq!(ours.iter().map(|(row, _)| *row).collect::<Vec<_>>(), theirs.iter().map(|(row, _)| *row).collect::<Vec<_>>(), "{what}: the rows");
        for ((row, ours), (_, theirs)) in ours.iter().zip(&theirs) {
            let (ours, theirs) = (&self.level.scenario.placements[*ours], &fresh.scenario.placements[*theirs]);
            assert!(ours.same_content(theirs), "{what}: {row:?}: {ours:?}, a load gives {theirs:?}");
        }
        let (ours, theirs) = (standing(&self.level), standing(&fresh));
        assert_eq!(ours.len(), theirs.len(), "{what}: how many objects stand");
        for (row, ours) in &ours {
            let theirs = theirs.get(row).unwrap_or_else(|| panic!("{what}: {row:?} stands, and not after a load"));
            assert_eq!((ours.bsps, ours.device_position), (theirs.bsps, theirs.device_position), "{what}: {row:?}");
            assert_eq!(look(&self.level, ours), look(&fresh, theirs), "{what}: {row:?}");
        }
        fresh
    }
}

/// The tag, the block and the number a row stands at.
type Place = (PlacementSource, ObjectType, u32);

fn place(placement: &Placement) -> Place {
    (placement.source, placement.kind, placement.block_index)
}

/// The rows that exist, in the order the game creates them.
fn rows(level: &Level) -> Vec<(Place, PlacementSlot)> {
    level.scenario.placements.living().map(|(slot, placement)| (place(placement), slot)).collect()
}

/// The objects that stand in the level, by their rows.
fn standing(level: &Level) -> BTreeMap<Place, CreatedObject> {
    let mut standing = BTreeMap::new();
    for object in level.objects.iter().filter(|object| !object.gone) {
        let row = &level.scenario.placements[PlacementSlot(object.placement)];
        assert!(!row.gone, "a deleted placement has a living object");
        assert!(standing.insert(place(row), *object).is_none(), "two objects for one placement");
    }
    standing
}

/// What an object looks like: its definition, its variant, whether it hangs on
/// another, and the permutations and colors it rolled. The place is not in it:
/// a move leaves the object's rows as they were made. `None`: it draws nothing.
fn look(level: &LoadedLevel, created: &CreatedObject) -> Option<(String, String, bool, Option<Rolled>)> {
    let index = level.objects.of_placement(created.placement)?;
    let object = level.objects.get(index)?;
    let definition = level.objects.definition_of(index)?.tag.path.to_ascii_lowercase();
    let rolled = || Rolled { permutations: object.permutations.to_vec(), colors: object.change_colors.map(|color| color.map(f32::to_bits)) };
    Some((definition, object.variant.clone(), object.parent.is_some(), rolls_by_unique_id(level.scenario.game).then(rolled)))
}

#[derive(Debug, PartialEq)]
struct Rolled {
    permutations: Vec<Option<u16>>,
    colors: [[u32; 3]; 4],
}

/// Halo CE rolls by the number of the row at the load, and Halo 2 again at
/// every edit: a load does not give the same.
fn rolls_by_unique_id(game: GameId) -> bool {
    match game {
        GameId::HaloCe | GameId::Halo2 => false,
        GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => true,
    }
}

/// An edit of rows keeps all that was loaded once: the BSPs with their meshes
/// and lightmaps, the assembly, the water, the light samples.
fn keeps_the_load(before: &LoadedLevel, after: &LoadedLevel) {
    assert_eq!(before.bsps.len(), after.bsps.len());
    assert!(before.bsps.iter().zip(&after.bsps).all(|(before, after)| Arc::ptr_eq(before, after)), "a BSP was read again");
    assert!(Arc::ptr_eq(&before.collision, &after.collision));
    assert!(Arc::ptr_eq(&before.assembly, &after.assembly));
    assert!(Arc::ptr_eq(&before.water, &after.water));
    assert!(Arc::ptr_eq(&before.lighter, &after.lighter));
    assert!(Arc::ptr_eq(&before.throttles, &after.throttles));
}

/// What happened to `slot`.
fn kind_of(change: &ScenarioChange, slot: PlacementSlot) -> Option<PlacedKind> {
    change.placements.iter().find(|placed| placed.slot == slot).map(|placed| placed.kind)
}

/// Nothing but `slot` looks different.
fn reaches_only(change: &ScenarioChange, slot: PlacementSlot) {
    assert!(change.placements.iter().all(|placed| placed.slot == slot || placed.kind == PlacedKind::Data), "{:?}", change.placements);
}

fn in_block<T>(tag: &mut TagFile, block: &str, edit: impl FnOnce(&mut TagBlockMut<'_>) -> T) -> T {
    let mut root = tag.root_mut();
    let mut field = root.field_path_mut(block).unwrap_or_else(|| panic!("{block}"));
    let mut rows = field.as_block_mut().unwrap_or_else(|| panic!("{block}"));
    edit(&mut rows)
}

fn append(tag: &mut TagFile, block: &str, element: &TagBlockElement) {
    in_block(tag, block, |rows| rows.paste_element(rows.len(), element).unwrap_or_else(|error| panic!("{block}: {error:?}")));
}

/// Reopen the identical document with an unknown change. Both models must
/// compare the entire layer against their saved prints, then retain their parts.
fn check_prints(editing: &mut Editing, fresh: &LoadedLevel, key: &TagKey) {
    let document = editing.documents.now(key);
    let mut change = editing.documents.replace(key, document, ChangeCause::Disk);
    change.parts = ChangedParts::Whole;
    let tags = editing.documents.kit.tags();
    let updated = |level: &LoadedLevel| {
        let after = level.edited(&tags, std::slice::from_ref(&change), 4)
            .unwrap_or_else(|error| panic!("{}: reopening {}: {error}", editing.path, key.name.as_str()));
        assert_eq!(after.update, LevelUpdate::Nothing);
        assert!(after.parts.is_empty() && after.placements.is_empty());
        let version = &after.level.scenario.layer_of(key).expect("the changed layer").version;
        assert!(version.same(&change.to), "expected version {:?}, got {version:?}", change.to);
        assert!(Arc::ptr_eq(&level.scenario.subjects, &after.level.scenario.subjects));
        assert!(Arc::ptr_eq(&level.level.objects, &after.level.level.objects));
        keeps_the_load(level, &after.level);
        after.level
    };
    updated(fresh);
    let after = updated(&editing.level);
    editing.level = after;
}

/// A unique id no row of the level has.
fn unused_id(level: &Level) -> i32 {
    let taken = |id: i32| level.scenario.placements.living().any(|(_, placement)| placement.unique_id == id as u32);
    (0x0100_0001..).find(|id| !taken(*id)).expect("a free id")
}

fn each_edit_gives_what_a_load_gives(game: GameId, path: &'static str) {
    let Some(mut editing) = Editing::start(game, path) else { return };
    let row = editing.free_row();
    let index = row.address.index;
    let first = Arc::clone(&editing.level);
    let stored = editing.documents.now(&row.key);
    let created = editing.at(row.slot).expect("it stands");
    eprintln!("{path}: row {index} of {} in {}, object {created} of {}", row.paths.block, row.key.name.as_str(), first.level.objects.len());

    let change = editing.edit(&row.key, |_| {});
    assert_eq!((&change.update, change.placements.len()), (&LevelUpdate::Nothing, 0), "{path}: the same content");

    // Moved. The others are not touched, and no object is made anew for them.
    let put = |tag: &mut TagFile, edit: &dyn Fn(&mut [f32; 3], &mut Option<f32>)| {
        let mut transform = read_placement_transform(tag.root(), &row.paths, index).expect("a transform");
        let mut position = transform.position.to_array();
        edit(&mut position, &mut transform.scale);
        [transform.position.x, transform.position.y, transform.position.z] = position;
        write_placement_transform(&mut tag.root_mut(), &row.paths, &row.address, &transform).expect("a new transform");
    };
    let change = editing.edit(&row.key, |tag| put(tag, &|position, _| position[2] += 0.01));
    assert_eq!(change.update, LevelUpdate::Edit, "{path}: a move");
    assert!(matches!(kind_of(&change, row.slot), Some(PlacedKind::Moved | PlacedKind::Rebuilt(_))), "{path}: {:?}", change.placements);
    reaches_only(&change, row.slot);
    assert_eq!(editing.at(row.slot), Some(created), "{path}: it keeps its index");
    editing.is_a_fresh_load("a move");

    if row.paths.scale.is_some() {
        let change = editing.edit(&row.key, |tag| {
            put(tag, &|_, scale| *scale = scale.map(|scale| if scale > 0.0 { scale * 2.0 } else { 2.0 }));
        });
        let expected = if game == GameId::Halo2 { PlacedKind::Rebuilt("scale") } else { PlacedKind::Scaled };
        let kind = kind_of(&change, row.slot);
        assert!(kind == Some(expected) || kind == Some(PlacedKind::Rebuilt("change colors")), "{path}: {:?}", change.placements);
        reaches_only(&change, row.slot);
        editing.is_a_fresh_load("a new scale");
    }

    // Deleted: its place stays empty, and the rows behind it only get other
    // numbers.
    let before_delete = Arc::clone(&editing.level);
    let before_subject = before_delete.scenario.subject_of(row.slot);
    let undeleted = editing.documents.now(&row.key);
    let change = editing.edit(&row.key, |tag| in_block(tag, row.paths.block, |rows| rows.delete_element(index as usize).expect("the row")));
    assert_eq!(kind_of(&change, row.slot), Some(PlacedKind::Gone), "{path}");
    if rolls_by_unique_id(game) {
        reaches_only(&change, row.slot);
    }
    assert!(editing.level.level.objects[created].gone && editing.at(row.slot).is_none(), "{path}");
    assert_eq!(editing.level.scenario.follow(&before_delete.scenario, before_subject), None, "{path}");
    assert_eq!(editing.level.level.objects.len(), before_delete.level.objects.len(), "{path}: no index moves");
    editing.is_a_fresh_load("a delete");

    // Undone: the same slot and the same index.
    let change = editing.documents.replace(&row.key, undeleted, ChangeCause::Undo);
    let change = editing.take(change);
    assert_eq!(kind_of(&change, row.slot), Some(PlacedKind::Added), "{path}");
    assert_eq!(editing.level.level.objects, before_delete.level.objects, "{path}: every object is back at its index");
    assert_eq!(editing.level.scenario.slot_of(&before_subject), Some(row.slot), "{path}");
    editing.is_a_fresh_load("an undo");

    // Added: a row like the first one half a unit above it, at the end of the
    // block, and its object behind all others.
    let placement = &editing.level.scenario.placements[row.slot];
    let tag = editing.documents.now(&row.key);
    let mut transform = read_placement_transform(tag.root(), &row.paths, index).expect("a transform");
    transform.position.z += 0.5;
    let new = NewPlacement {
        kind: row.kind,
        palette_index: placement.palette.expect("a definition"),
        transform,
        unique_id: Some(unused_id(&editing.level)),
        origin_bsp: placement.origin_bsp.and_then(|bsp| editing.level.scenario.layer(placement.source).own_bsp(bsp)),
    };
    let element = new_placement_element(&tag, game, row.role, &new).unwrap_or_else(|error| panic!("{path}: {error}"));
    let objects = editing.level.level.objects.len();
    let change = editing.edit(&row.key, |tag| append(tag, row.paths.block, &element));
    let added = arrivals(&change);
    assert_eq!(added.len(), 1, "{path}: {:?}", change.placements);
    assert!(editing.at(added[0]).is_none_or(|at| at == objects), "{path}: a new object goes to the end");
    editing.is_a_fresh_load("an added row");

    // Copied, with an id of its own.
    let objects = editing.level.level.objects.len();
    let tag = editing.documents.now(&row.key);
    let id = unused_id(&editing.level);
    let joined = join_block_rows(&tag, &tag, game, SubjectBlockId::Object(row.kind), &[index], false).unwrap_or_else(|error| panic!("{path}: {error}"));
    let change = editing.edit(&row.key, |tag| {
        for row in &joined.added {
            append(tag, row.block, &row.element);
        }
        let copy = in_block(tag, row.paths.block, |rows| rows.len() - 1);
        if let Some(field) = row.paths.unique_id {
            let path = row.paths.field_path(copy as u32, field);
            tag.root_mut().field_path_mut(&path).expect("a unique id").set(TagFieldData::LongInteger(id)).expect("a new id");
        }
    });
    let copied = arrivals(&change);
    assert_eq!(copied.len(), 1, "{path}: {:?}", change.placements);
    assert_eq!(editing.at(copied[0]), Some(objects), "{path}: the copied object goes to the end");
    editing.is_a_fresh_load("a copy");

    // Another order. Halo CE's rows have no id to be known by.
    let before_order = Arc::clone(&editing.level);
    let before_subject = before_order.scenario.subject_of(row.slot);
    let change = editing.edit(&row.key, |tag| {
        in_block(tag, row.paths.block, |rows| {
            let last = rows.len() - 1;
            rows.move_element(index as usize, last).expect("the row");
        });
    });
    if row.paths.unique_id.is_some() {
        assert_eq!(change.update, LevelUpdate::Data, "{path}: another order of the rows is not another picture");
        assert_eq!(editing.level.level.objects, before_order.level.objects, "{path}");
        let scenario = &editing.level.scenario;
        let subject = scenario.follow(&before_order.scenario, before_subject).expect("the reordered row");
        assert_ne!(subject, before_subject, "{path}: the row has a new address");
        assert_eq!(scenario.slot_of(&subject), Some(row.slot), "{path}: the row retains its slot");
    }
    let fresh = editing.is_a_fresh_load("another order");
    check_prints(&mut editing, &fresh, &row.key);
    drop(fresh);

    // Back to the file. What the edits added leaves empty places at the end.
    let change = editing.documents.replace(&row.key, stored, ChangeCause::Undo);
    editing.take(change);
    editing.is_a_fresh_load("all undone");
    if row.paths.unique_id.is_some() {
        let (known, added) = editing.level.level.objects.split_at(first.level.objects.len());
        assert_eq!(known, &first.level.objects[..], "{path}");
        assert!(added.iter().all(|object| object.gone), "{path}: {added:?}");
    }
}

/// The rows a change brought.
fn arrivals(change: &ScenarioChange) -> Vec<PlacementSlot> {
    change.placements.iter().filter(|placed| placed.kind == PlacedKind::Added).map(|placed| placed.slot).collect()
}

#[test]
fn halo_ce_rows() {
    each_edit_gives_what_a_load_gives(GameId::HaloCe, "levels\\test\\bloodgulch\\bloodgulch");
}

#[test]
fn halo_2_rows() {
    each_edit_gives_what_a_load_gives(GameId::Halo2, "scenarios\\multi\\ascension\\ascension");
}

#[test]
fn halo_3_rows() {
    each_edit_gives_what_a_load_gives(GameId::Halo3, GUARDIAN);
}

#[test]
fn odst_rows() {
    each_edit_gives_what_a_load_gives(GameId::Halo3Odst, "levels\\atlas\\sc100\\sc100");
}

#[test]
fn reach_rows() {
    each_edit_gives_what_a_load_gives(GameId::HaloReach, "levels\\multi\\20_sword_slayer\\20_sword_slayer");
}

#[test]
fn halo_4_rows() {
    each_edit_gives_what_a_load_gives(GameId::Halo4, "levels\\multi\\ca_warhouse\\ca_warhouse");
}

#[test]
fn halo_2_anniversary_rows() {
    each_edit_gives_what_a_load_gives(GameId::Halo2Amp, "levels\\sway\\ca_zanzibar\\ca_zanzibar");
}

/// Plants taken out of one decorator set of guardian: that set alone is baked
/// again, as a load bakes it.
#[test]
fn a_changed_decorator_set_is_baked_alone() {
    let Some(documents) = Documents::over_kit(GameId::Halo3) else { return };
    let before = loaded_level(&documents.kit.tags(), GUARDIAN, None);
    let planted = |level: &LoadedLevel, set: u16| -> usize {
        level.assembly.decorators.bsps.iter().flat_map(|bsp| &bsp.sets).filter(|placed| placed.set == set).map(|placed| placed.instances.len()).sum()
    };
    let set = (0..before.scenario.decorators.len() as u16).max_by_key(|set| planted(&before, *set)).expect("a decorator set");
    let entry = &before.scenario.decorators[usize::from(set)];
    let key = before.scenario.layers[entry.source.layer()].key.clone();
    let placements = format!("decorators[0]/sets[{}]/placements", entry.block_index);
    let change = documents.edit(&key, |tag| in_block(tag, &placements, |plants| plants.resize(plants.len() / 2)));
    let after = before.edited(&documents.kit.tags(), &[change], 4).unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(after.update, LevelUpdate::Edit);
    assert!(!after.decorator_sets.is_empty() && after.decorator_sets.iter().all(|(_, changed)| *changed == set), "{:?}", after.decorator_sets);
    assert!(after.placements.is_empty(), "{:?}", after.placements);
    assert!(before.bsps.iter().zip(&after.level.bsps).all(|(before, after)| Arc::ptr_eq(before, after)), "a BSP was read again");
    eprintln!("guardian set {set}: {} bytes of plants, {} after", planted(&before, set), planted(&after.level, set));
    assert!(planted(&after.level, set) < planted(&before, set));

    let fresh = loaded_level(&documents.kit.tags(), GUARDIAN, None);
    let (ours, theirs) = (&after.level.assembly.decorators.bsps, &fresh.assembly.decorators.bsps);
    assert_eq!(ours.len(), theirs.len());
    for (ours, theirs) in ours.iter().zip(theirs) {
        assert_eq!(ours.bsp, theirs.bsp);
        assert_eq!(ours.sets.iter().map(|set| set.set).collect::<Vec<_>>(), theirs.sets.iter().map(|set| set.set).collect::<Vec<_>>());
        for (ours, theirs) in ours.sets.iter().zip(&theirs.sets) {
            assert!(ours.instances == theirs.instances, "set {}: other plants than a load bakes", ours.set);
            assert_eq!(ours.blocks.iter().map(|block| (block.first, block.count)).collect::<Vec<_>>(), theirs.blocks.iter().map(|block| (block.first, block.count)).collect::<Vec<_>>());
        }
    }
}

/// Guardian without its cluster data resource: another set of tags to read. The
/// level on show stays until the load, which takes its BSPs over.
#[test]
fn a_resource_that_goes_asks_for_a_load() {
    let Some(documents) = Documents::over_kit(GameId::Halo3) else { return };
    let before = loaded_level(&documents.kit.tags(), GUARDIAN, None);
    let key = before.scenario.layers[0].key.clone();
    let change = documents.edit(&key, |tag| {
        let field = "scenario resources[0]/new split resources[0]/cluster data resource";
        let none = TagFieldData::TagReference(TagReferenceData { group_tag_and_name: None });
        tag.root_mut().field_path_mut(field).expect(field).set(none).expect(field);
    });
    let after = before.edited(&documents.kit.tags(), &[change], 4).unwrap_or_else(|error| panic!("{error}"));
    assert!(matches!(after.update, LevelUpdate::Reload(_)), "{:?}", after.update);
    assert!(Arc::ptr_eq(&after.level.scenario, &before.scenario), "the level before stays");

    let next = LoadedLevel::load(&documents.kit.tags(), &LevelInputs { previous: Some(&before), ..inputs(GUARDIAN, None) }).unwrap_or_else(|error| panic!("{error}"));
    assert!(next.scenario.layers.len() < before.scenario.layers.len(), "one layer less");
    assert!(before.bsps.iter().zip(&next.bsps).all(|(before, after)| Arc::ptr_eq(before, after)), "a BSP was read again");
}
