//! A settled placement edit through the engine preview path, with a full load
//! of the same open document as the reference. The kit is read-only input.

use std::sync::Arc;

use blam_shade::shader_library::{ShaderLibrary, ShaderLibraryConfig};
use blam_sim::objects::object_placement::{CreationOptions, ObjectOrigin};
use blam_sim::objects::object_states::ObjectLight;
use blam_sim::scenario::scenario_constants::PlacementSlot;
use blam_sim::scenario::scenario_edit::{address_of, placement_paths, role_of};
use blam_sim::scenario::scenario_subjects::SubjectRef;
use blam_sim::tag_files::runtime_tag::RuntimeTags;
use blam_sim::tag_files::test_kits::{definitions_root, kit_source};
use blam_sim::tag_files::TagKit;
use blam_tags::game::GameId;
use blam_tags::math::{RealPoint3d, real_math::Aabb};
use blam_tags::tag_file_backends::TagSource;
use blam_tags::tag_files::tag_fields::TagFieldData;
use blam_tags::{ChangeCause, ChangedParts, OpenTag, OpenTags, TagChange, TagInstances, TagInstancesPolicy, TagKey, TagStore, TagVersion};

use super::{LSB, Picture, WorldShot, assert_close, compare, device, draw, gates, view_at};
use crate::main::load_pool::{Cancel, LoadPool};
use crate::main::preview_load::{LevelRequest, LoadOptions, LoadServices, LoadedPreview, PreviewLoad, Refresh};
use crate::render::render_world::{RenderWorld, WorldRef};

const GAME: GameId = GameId::Halo3;
const GUARDIAN: &str = r"levels\multi\guardian\guardian";
const TOLERANCE: f32 = 0.0001;

fn kit(source: &TagSource, documents: &OpenTags) -> TagKit {
    const KEPT_BYTES: usize = 256 << 20;
    let instances = TagInstances::new(TagInstancesPolicy { kept_bytes: KEPT_BYTES });
    let store = TagStore::new(Arc::new(source.clone()), instances, documents.clone());
    TagKit::new(store, definitions_root().into(), RuntimeTags::new(KEPT_BYTES))
}

fn loader(kit: &TagKit, shaders: &ShaderLibrary) -> PreviewLoad {
    PreviewLoad::new(LoadServices {
        kit: kit.clone(),
        shaders: shaders.clone(),
        sink: None,
        cancel: Cancel::default(),
        progress: Arc::default(),
        pool: LoadPool::for_app(),
    })
}

fn load_guardian(load: PreviewLoad) -> WorldShot {
    let preview = load.level(LevelRequest {
        scenario: GUARDIAN.into(),
        selection: None,
        creation: CreationOptions::default(),
        previous: None,
        options: LoadOptions::default(),
    }).expect("load Guardian");
    let mut shot = WorldShot::of(preview.world);
    shot.preview.level = preview.level;
    shot.preview.index = preview.index;
    shot.preview.reads = preview.reads;
    shot
}

fn world_ref(world: &RenderWorld) -> WorldRef<'_> {
    WorldRef { assets: &world.assets, instances: &world.instances, objects: &world.objects }
}

fn refresh_move(preview: &mut LoadedPreview, load: PreviewLoad, change: &TagChange, placement: PlacementSlot, subject: &SubjectRef) {
    let base = preview.refresh_base();
    let refresh = load.refresh(&base, std::slice::from_ref(change)).expect("refresh Guardian");
    drop(base);
    let (edits, level, reads) = match refresh {
        Refresh::Edits { edits, level: Some(level), reads, .. } => (edits, level, reads),
        Refresh::Edits { .. } => panic!("the move did not publish the edited level"),
        Refresh::Nothing { .. } => panic!("the move did not edit the world"),
        Refresh::Reload { why } => panic!("the move requested a full level load: {why}"),
    };
    let world = &mut preview.world;
    let id = world.id;
    let assets = Arc::clone(&world.assets);
    let index = Arc::make_mut(preview.index.as_mut().expect("live placement index"));
    assert_eq!(edits.len(), 1, "one placement edit");
    for edit in edits {
        let report = world.edit(edit).expect("apply the world edit");
        assert_eq!(report.placements, [placement], "only the doorway placement should change");
        assert!(report.added.is_empty() && report.retired.is_empty() && report.materials.is_empty(), "{report:?}");
        index.follow(world_ref(world), &report);
        assert!(!report.rows.is_empty(), "the move changed no instance rows");
        assert!(report.rows.iter().all(|&row| index.subject_of_instance(row).as_ref() == Some(subject)), "{report:?}");
        eprintln!("{:?}: {} object rows, {} instance rows changed", change.cause, report.objects.len(), report.rows.len());
    }
    assert_eq!(world.id, id);
    assert!(Arc::ptr_eq(&world.assets, &assets), "the move replaced the immutable level assets");
    preview.level = Some(level);
    preview.reads = reads;
}

fn subject_box(preview: &LoadedPreview, picture: &Picture, subject: &SubjectRef) -> Aabb {
    let index = preview.index.as_ref().expect("placement index");
    assert!(picture.frame.visible.set.instances.iter().any(|&(slot, _)| {
        index.subject_of_instance(slot).as_ref() == Some(subject)
    }), "the doorway placement is not visible in the settled frame");
    index.world_box(world_ref(&preview.world), subject).expect("doorway placement bounds")
}

fn assert_numbers_match(a: &[f32], b: &[f32], label: &str) {
    let diff = gates::compare_f32(a, b, 1, TOLERANCE);
    assert_eq!(diff.differing, 0, "{label}: {diff:?}");
}

fn assert_pictures_match(a: &Picture, b: &Picture) {
    assert_close(&a.ldr, &b.ldr, LSB, 0);
    assert_numbers_match(&a.depth, &b.depth, "depth");
}

#[test]
#[ignore = "requires BLAM_TEST_H3EK and a windowless GPU; reads the Guardian kit without writing files"]
fn guardian_move_and_undo_match_fresh_load() {
    assert!(std::env::var_os("BABOON_SHADER_DUMP").is_none(), "unset BABOON_SHADER_DUMP for this read-only fixture");
    let source = kit_source(GAME).expect("set BLAM_TEST_H3EK to the Halo 3 editing kit or its tags folder");
    device::gpu().expect("Guardian edit parity needs a windowless GPU");
    let shaders = ShaderLibrary::new(ShaderLibraryConfig { folder: None, ..ShaderLibraryConfig::default() });
    let documents = OpenTags::default();
    let live_kit = kit(&source, &documents);
    let mut live = load_guardian(loader(&live_kit, &shaders));

    // Same placement and doorway view as the existing Guardian visibility gate.
    let objects = live.preview.world.objects.objects();
    let placement = objects.iter().find_map(|(id, row)| {
        let ObjectOrigin::Placed { placement, .. } = row.origin else { return None };
        ((row.transform[9] + 10.41732).abs() < 0.01 && (row.transform[10] + 7.41219).abs() < 0.01
            && objects.definition_of(id).is_some_and(|def| def.tag.path.ends_with(r"\respawn_point")))
            .then_some(PlacementSlot(placement))
    }).expect("Guardian doorway respawn point");
    let scenario = &live.preview.level.as_ref().expect("Guardian level").scenario;
    let placed = scenario.placements.get(placement.at()).expect("doorway scenario row");
    let subject = scenario.subject_of(placement);
    let address = address_of(placed, scenario).expect("the doorway placement has an editable owner");
    let role = role_of(&address.tag).expect("the placement owner has a known layout");
    let key = scenario.layer(placed.source).key.clone();
    let original = live_kit.tags().raw(&key).expect("read the placement's original tag");
    let paths = placement_paths(original.root().definition(), GAME, address.kind, role).expect("placement fields");
    let position_path = paths.positional_path(original.root(), address.index, paths.position).expect("exact position field");
    let old_position = placed.position;
    let new_position = RealPoint3d { z: old_position.z + 0.5, ..old_position };
    let mut moved = (*original.tag).clone();
    moved.root_mut().field_path_mut(&position_path).expect("stored position")
        .set(TagFieldData::RealPoint3d(new_position)).expect("change just the stored position");
    let moved = Arc::new(moved);

    let input = live.input(view_at(GAME, [-7.95, -9.23, 18.95], 2.15, -0.39, [2460, 1568]));
    let baseline = draw(&mut live, &input, "before edit");
    assert_eq!(baseline.frame.visible.start.map(|at| at.cluster), Some(17));
    let starting_box = subject_box(&live.preview, &baseline, &subject);
    assert_pictures_match(&baseline, &draw(&mut live, &input, "untouched repeat"));

    let mut previous = Arc::clone(&original.tag);
    for (revision, cause, document, position) in [
        (1, ChangeCause::Edit, moved, new_position),
        (2, ChangeCause::Undo, original.tag, old_position),
    ] {
        let parts = ChangedParts::between(&previous, &document, 2);
        assert!(matches!(&parts, ChangedParts::Fields(paths) if paths.len() == 1));
        let version = TagVersion::Document { id: 1, revision };
        let open = OpenTag { tag: Arc::clone(&document), version: version.clone() };
        let change = TagChange {
            tag: key.clone(), from: read_version(&live.preview, &key).clone(),
            to: version.clone(), parts, cause, settled: true,
        };
        documents.set(key.clone(), open.clone());
        eprintln!("{cause:?}: refresh the shown world");
        refresh_move(&mut live.preview, loader(&live_kit, &shaders), &change, placement, &subject);

        // A separate raw/runtime store and no previous world, over precisely
        // the same revision under the placement's original tag identity.
        let fresh_documents = OpenTags::default();
        fresh_documents.set(key.clone(), open);
        eprintln!("{cause:?}: fresh reference load");
        let mut fresh = load_guardian(loader(&kit(&source, &fresh_documents), &shaders));
        assert_ne!(live.preview.world.id, fresh.preview.world.id);
        let edited = draw(&mut live, &input, "live");
        let control = draw(&mut fresh, &input, "fresh");
        for preview in [&live.preview, &fresh.preview] {
            assert!(read_version(preview, &key).same(&version), "{cause:?}: did not consume the document revision");
            let scenario = &preview.level.as_ref().unwrap().scenario;
            assert_eq!(scenario.subject_of(placement), subject);
            assert_eq!(scenario.placements.get(placement.at()).unwrap().position, position);
        }
        let live_box = subject_box(&live.preview, &edited, &subject);
        let fresh_box = subject_box(&fresh.preview, &control, &subject);
        assert_numbers_match(&live_box.min, &fresh_box.min, "placement lower bounds");
        assert_numbers_match(&live_box.max, &fresh_box.max, "placement upper bounds");
        assert_placement_state(&live.preview, &fresh.preview, placement);
        assert_pictures_match(&edited, &control);
        eprintln!("{cause:?}: live/fresh read-list entries {}/{}; settled frame upload-ring bytes {}/{}",
            live.preview.reads.len(), fresh.preview.reads.len(), edited.stats.bytes_uploaded, control.stats.bytes_uploaded);

        if cause == ChangeCause::Edit {
            assert!(live_box.min[2] > starting_box.min[2] + TOLERANCE, "the drawn bounds did not move up");
            assert!(compare(&baseline.ldr, &edited.ldr, LSB).differing > 0
                || gates::compare_f32(&baseline.depth, &edited.depth, 1, TOLERANCE).differing > 0, "the edit did not affect the picture");
        } else {
            assert_numbers_match(&starting_box.min, &live_box.min, "restored placement lower bounds");
            assert_numbers_match(&starting_box.max, &live_box.max, "restored placement upper bounds");
            assert_pictures_match(&baseline, &edited);
        }
        previous = document;
    }
}

fn read_version<'a>(preview: &'a LoadedPreview, key: &TagKey) -> &'a TagVersion {
    preview.reads.get(key).expect("preview tracked the placement's tag")
}

fn assert_placement_state(live: &LoadedPreview, fresh: &LoadedPreview, placement: PlacementSlot) {
    let object = |preview: &LoadedPreview| preview.world.objects.objects().of_placement(placement.0)
        .expect("the placement is instantiated");
    let (live_object, fresh_object) = (object(live), object(fresh));
    let (live, fresh) = (&live.world.objects, &fresh.world.objects);
    assert_eq!(
        live.objects().definition_of(live_object).map(|definition| &definition.tag),
        fresh.objects().definition_of(fresh_object).map(|definition| &definition.tag),
        "placed object definition reference",
    );
    let (live, fresh) = (live.row(live_object), fresh.row(fresh_object));
    assert_numbers_match(&live.transform, &fresh.transform, "object transform");
    assert_eq!(live.cluster, fresh.cluster, "object cluster");
    match (&live.light, &fresh.light) {
        (ObjectLight::Halo3(live), ObjectLight::Halo3(fresh)) => {
            assert_numbers_match(live.constants.as_flattened(), fresh.constants.as_flattened(), "object lighting");
            assert_numbers_match(&live.shadow_direction, &fresh.shadow_direction, "object shadow direction");
        }
        (ObjectLight::None, ObjectLight::None) => {}
        (live, fresh) => panic!("lighting sources disagree: {live:?} vs {fresh:?}"),
    }
}

/// With `BLAM_TEST_H3EK`: deleting a placement in its document takes the
/// object it made out of the view (its state is no longer shown, and none of
/// its instances is drawn), whatever its type; another placed object stays.
#[test]
fn a_deleted_placement_hides_what_it_made() {
    use blam_sim::objects::object_placement::ObjectIndex;
    use blam_sim::scenario::scenario_edit::PlacementPaths;

    let Some(source) = kit_source(GAME) else { return };
    if device::gpu().is_none() {
        return;
    }
    let shaders = ShaderLibrary::new(ShaderLibraryConfig { folder: None, ..ShaderLibraryConfig::default() });
    let documents = OpenTags::default();
    let live_kit = kit(&source, &documents);
    let mut live = load_guardian(loader(&live_kit, &shaders));
    let mut input = live.input(view_at(GAME, [-7.95, -9.23, 18.95], 2.15, -0.39, [640, 360]));
    input.all_clusters = true;

    let drawn_objects = |shot: &mut WorldShot, input: &crate::render::views::render_view_frame::ViewInput| -> std::collections::BTreeSet<ObjectIndex> {
        let frame = shot.frame(input);
        let instances = &shot.preview.world.instances;
        frame.visible.set.instances.iter().filter_map(|&(slot, _)| instances.get(slot).object).collect()
    };
    let before = drawn_objects(&mut live, &input);
    // Two drawn objects of placements that the document holds as rows.
    let scenario = &live.preview.level.as_ref().expect("Guardian level").scenario;
    let objects = live.preview.world.objects.objects();
    let placed: Vec<(ObjectIndex, PlacementSlot)> = objects
        .iter()
        .filter_map(|(id, row)| {
            let ObjectOrigin::Placed { placement, .. } = row.origin else { return None };
            let slot = PlacementSlot(placement);
            let editable = scenario.placements.get(slot.at()).and_then(|placed| address_of(placed, scenario)).is_some();
            (editable && before.contains(&id)).then_some((id, slot))
        })
        .take(2)
        .collect();
    let [(deleted, placement), (kept, _)] = placed[..] else { panic!("two drawn placed objects: {placed:?}") };

    let placed = scenario.placements.get(placement.at()).expect("the placement's row");
    let address = address_of(placed, scenario).expect("an editable owner");
    let role = role_of(&address.tag).expect("the owner's layout");
    let key = scenario.layer(placed.source).key.clone();
    let original = live_kit.tags().raw(&key).expect("read the placement's tag");
    let paths: PlacementPaths = placement_paths(original.root().definition(), GAME, address.kind, role).expect("placement fields");
    let mut without = (*original.tag).clone();
    {
        let mut root = without.root_mut();
        let mut field = root.field_path_mut(paths.block).unwrap_or_else(|| panic!("{}", paths.block));
        let mut rows = field.as_block_mut().unwrap_or_else(|| panic!("{}", paths.block));
        rows.delete_element(address.index as usize).expect("the placement's row");
    }
    let without = Arc::new(without);
    let version = TagVersion::Document { id: 1, revision: 1 };
    let change = TagChange {
        tag: key.clone(),
        from: read_version(&live.preview, &key).clone(),
        to: version.clone(),
        parts: ChangedParts::between(&original.tag, &without, 2),
        cause: ChangeCause::Edit,
        settled: true,
    };
    documents.set(key, OpenTag { tag: without, version });

    let base = live.preview.refresh_base();
    let refresh = loader(&live_kit, &shaders).refresh(&base, std::slice::from_ref(&change)).expect("refresh Guardian");
    drop(base);
    let Refresh::Edits { edits, level, reads, .. } = refresh else { panic!("the delete did not edit the world") };
    for edit in edits {
        live.preview.world.edit(edit).expect("apply the world edit");
    }
    if let Some(level) = level {
        live.preview.level = Some(level);
    }
    live.preview.reads = reads;

    assert!(!live.preview.world.objects.row(deleted).shown, "the deleted placement's object still shows");
    let after = drawn_objects(&mut live, &input);
    assert!(!after.contains(&deleted), "an instance of the deleted placement's object is still drawn");
    assert!(after.contains(&kept), "control: another placement's object went with it");
}

/// `change` to the open document, through the preview's own refresh, applied to
/// its world.
fn refresh_with(preview: &mut LoadedPreview, load: PreviewLoad, change: &TagChange) {
    let base = preview.refresh_base();
    let refresh = load.refresh(&base, std::slice::from_ref(change)).expect("refresh the level");
    drop(base);
    let Refresh::Edits { edits, level, reads, .. } = refresh else { panic!("the change did not edit the world") };
    for edit in edits {
        preview.world.edit(edit).expect("apply the world edit");
    }
    if let Some(level) = level {
        preview.level = Some(level);
    }
    preview.reads = reads;
}

/// What the world draws of `object`: each live row's mesh and look, in slot
/// order.
fn object_rows(world: &RenderWorld, object: blam_sim::objects::object_placement::ObjectIndex) -> Vec<String> {
    let instances = &world.instances;
    instances
        .iter()
        .filter(|(slot, row)| row.object == Some(object) && instances.resolve(instances.handle(*slot)).is_some())
        .map(|(_, row)| {
            let mesh = &world.assets.meshes[row.mesh.0 as usize].desc;
            let parts: Vec<_> = mesh.parts.iter().map(|part| (part.index_start, part.index_count, part.kind)).collect();
            format!(
                "{:?} {:?} {:?} {:?} {:?} {:?} {} {}",
                row.transform, row.tags, row.pick, row.layer, row.parts, parts, mesh.vertices.bytes().len(), mesh.indices.count
            )
        })
        .collect()
}

/// With `BLAM_TEST_HCEEK`: an a10 object built alone by the editor (its
/// placement deleted, then put back by the undo, which makes it again by
/// itself) draws as the level's load built it: the same meshes, places and
/// looks. Control: another placement's object draws differently.
#[test]
fn one_object_built_alone_matches_the_level_build() {
    use blam_sim::objects::object_placement::ObjectIndex;

    const A10: &str = r"levels\a10\a10";
    let game = GameId::HaloCe;
    let Some(source) = kit_source(game) else { return };
    if device::gpu().is_none() {
        return;
    }
    let shaders = ShaderLibrary::new(ShaderLibraryConfig { folder: None, ..ShaderLibraryConfig::default() });
    let documents = OpenTags::default();
    let live_kit = kit(&source, &documents);
    let preview = loader(&live_kit, &shaders)
        .level(LevelRequest { scenario: A10.into(), selection: None, creation: CreationOptions::default(), previous: None, options: LoadOptions::default() })
        .expect("load a10");
    let mut live = WorldShot::of(preview.world);
    live.preview.level = preview.level;
    live.preview.index = preview.index;
    live.preview.reads = preview.reads;

    // Two drawn objects of editable placements at different places.
    let scenario = &live.preview.level.as_ref().expect("a10").scenario;
    let objects = live.preview.world.objects.objects();
    let placed: Vec<(ObjectIndex, PlacementSlot)> = objects
        .iter()
        .filter_map(|(id, row)| {
            let ObjectOrigin::Placed { placement, .. } = row.origin else { return None };
            let slot = PlacementSlot(placement);
            let editable = scenario.placements.get(slot.at()).and_then(|placed| address_of(placed, scenario)).is_some();
            (editable && !object_rows(&live.preview.world, id).is_empty()).then_some((id, slot))
        })
        .take(2)
        .collect();
    let [(object, placement), (other, _)] = placed[..] else { panic!("two drawn placed objects: {placed:?}") };
    let loaded = object_rows(&live.preview.world, object);
    assert_ne!(loaded, object_rows(&live.preview.world, other), "control: two placements draw alike");

    let placed = scenario.placements.get(placement.at()).expect("the placement's row");
    let address = address_of(placed, scenario).expect("an editable owner");
    let role = role_of(&address.tag).expect("the owner's layout");
    let key = scenario.layer(placed.source).key.clone();
    let original = live_kit.tags().raw(&key).expect("read the placement's tag");
    let paths = placement_paths(original.root().definition(), game, address.kind, role).expect("placement fields");
    let mut without = (*original.tag).clone();
    {
        let mut root = without.root_mut();
        let mut field = root.field_path_mut(paths.block).unwrap_or_else(|| panic!("{}", paths.block));
        let mut rows = field.as_block_mut().unwrap_or_else(|| panic!("{}", paths.block));
        rows.delete_element(address.index as usize).expect("the placement's row");
    }
    let without = Arc::new(without);
    let mut previous = Arc::clone(&original.tag);
    for (revision, cause, document) in [(1, ChangeCause::Edit, without), (2, ChangeCause::Undo, Arc::clone(&original.tag))] {
        let version = TagVersion::Document { id: 1, revision };
        let change = TagChange {
            tag: key.clone(),
            from: read_version(&live.preview, &key).clone(),
            to: version.clone(),
            parts: ChangedParts::between(&previous, &document, 2),
            cause,
            settled: true,
        };
        documents.set(key.clone(), OpenTag { tag: Arc::clone(&document), version });
        refresh_with(&mut live.preview, loader(&live_kit, &shaders), &change);
        previous = document;
    }
    let level = live.preview.level.as_ref().expect("a10");
    let rebuilt = level.objects.of_placement(placement.0).expect("the undo makes the object again");
    assert!(live.preview.world.objects.row(rebuilt).shown);
    assert_eq!(object_rows(&live.preview.world, rebuilt), loaded, "built alone, the object draws otherwise than the level's load built it");
}

/// A Halo 2 level open for live edits, as the app edits one: placements moved
/// in their open document, the shown world refreshed from it and stepped on.
/// Frames only; nothing is drawn.
struct Halo2Edits {
    shaders: ShaderLibrary,
    documents: OpenTags,
    kit: TagKit,
    shot: WorldShot,
    revision: u64,
    time: f64,
}

/// What a Halo 2 view of the edit tests is: big enough to hold an object and
/// what stands next to it.
const HALO2_VIEW: [u32; 2] = [640, 360];

impl Halo2Edits {
    /// `scenario` of the Halo 2 kit, or `None` without `BLAM_TEST_H2EK` or a
    /// GPU.
    fn open(scenario: &str) -> Option<Self> {
        let source = kit_source(GameId::Halo2)?;
        device::gpu()?;
        let shaders = ShaderLibrary::new(ShaderLibraryConfig { folder: None, ..ShaderLibraryConfig::default() });
        let documents = OpenTags::default();
        let kit = kit(&source, &documents);
        let preview = loader(&kit, &shaders)
            .level(LevelRequest { scenario: scenario.into(), selection: None, creation: CreationOptions::default(), previous: None, options: LoadOptions::default() })
            .unwrap_or_else(|why| panic!("load {scenario}: {why}"));
        let mut shot = WorldShot::of(preview.world);
        shot.preview.level = preview.level;
        shot.preview.index = preview.index;
        shot.preview.reads = preview.reads;
        let mut level = Self { shaders, documents, kit, shot, revision: 0, time: 0.0 };
        level.step();
        Some(level)
    }

    /// A quarter of a second on: the lights and shadows follow what moved.
    fn step(&mut self) {
        self.time += 0.25;
        self.shot.advance_to(self.time);
    }

    fn objects(&self) -> &blam_sim::objects::object_placement::LevelObjects {
        self.shot.preview.world.objects.objects()
    }

    /// A placed object whose placement its document holds as a row.
    fn editable(&self, object: blam_sim::objects::object_placement::ObjectIndex) -> Option<PlacementSlot> {
        let ObjectOrigin::Placed { placement, .. } = self.objects().get(object)?.origin else { return None };
        let slot = PlacementSlot(placement);
        let scenario = &self.shot.preview.level.as_ref()?.scenario;
        address_of(scenario.placements.get(slot.at())?, scenario).map(|_| slot)
    }

    fn object_of(&self, placement: PlacementSlot) -> blam_sim::objects::object_placement::ObjectIndex {
        self.objects().of_placement(placement.0).expect("the placement is instantiated")
    }

    fn sphere(&self, placement: PlacementSlot) -> blam_tags::math::real_math::BoundingSphere {
        self.shot.preview.world.objects.row(self.object_of(placement)).sphere
    }

    /// The instance slots that draw the placement's object.
    fn slots(&self, placement: PlacementSlot) -> Vec<u32> {
        let object = self.object_of(placement);
        let instances = &self.shot.preview.world.instances;
        instances.iter()
            .filter(|(slot, row)| row.object == Some(object) && instances.resolve(instances.handle(*slot)).is_some())
            .map(|(slot, _)| slot)
            .collect()
    }

    /// The light the placement's object carries, as it is lit now: of several,
    /// always the same one (the least key), whatever order the world lists
    /// them in after an edit.
    fn light(&self, placement: PlacementSlot) -> Option<blam_sim::objects::lights_halo2::H2LitLight> {
        use blam_sim::objects::light_definitions::LitLight;
        let object = self.object_of(placement);
        self.shot.preview.world.sim.effects.lights.iter()
            .filter(|row| row.object == Some(object) && !row.made_by_effect && !row.policy.first_person_only)
            .filter_map(|row| match &row.lit {
                Some(LitLight::Halo2(lit)) => Some((row.key, lit)),
                _ => None,
            })
            .min_by_key(|(key, _)| *key)
            .map(|(_, lit)| lit.clone())
    }

    /// Moves the placement by `by` in its open document, refreshes the shown
    /// world from it and steps it on.
    fn move_by(&mut self, placement: PlacementSlot, by: [f32; 3]) {
        let (key, address, position) = {
            let scenario = &self.shot.preview.level.as_ref().expect("a level").scenario;
            let placed = scenario.placements.get(placement.at()).expect("the placement's row");
            let address = address_of(placed, scenario).expect("an editable owner");
            (scenario.layer(placed.source).key.clone(), address, placed.position)
        };
        let current = self.kit.tags().raw(&key).expect("read the placement's tag");
        let role = role_of(&address.tag).expect("the owner's layout");
        let paths = placement_paths(current.root().definition(), GameId::Halo2, address.kind, role).expect("placement fields");
        let path = paths.positional_path(current.root(), address.index, paths.position).expect("the stored position");
        let moved_to = RealPoint3d { x: position.x + by[0], y: position.y + by[1], z: position.z + by[2] };
        let mut moved = (*current.tag).clone();
        moved.root_mut().field_path_mut(&path).expect("the stored position")
            .set(TagFieldData::RealPoint3d(moved_to)).expect("change the stored position");
        let moved = Arc::new(moved);
        self.revision += 1;
        let version = TagVersion::Document { id: 1, revision: self.revision };
        let change = TagChange {
            tag: key.clone(),
            from: read_version(&self.shot.preview, &key).clone(),
            to: version.clone(),
            parts: ChangedParts::between(&current.tag, &moved, 2),
            cause: ChangeCause::Edit,
            settled: true,
        };
        self.documents.set(key, OpenTag { tag: moved, version });
        refresh_with(&mut self.shot.preview, loader(&self.kit, &self.shaders), &change);
        let scenario = &self.shot.preview.level.as_ref().expect("a level").scenario;
        assert_eq!(scenario.placements.get(placement.at()).expect("the placement's row").position, moved_to, "the refresh took the move");
        self.step();
    }

    /// Moves the placement so that the center of its object's sphere lands at
    /// `to`.
    fn move_center_to(&mut self, placement: PlacementSlot, to: [f32; 3]) {
        let from = self.sphere(placement).center;
        self.move_by(placement, std::array::from_fn(|axis| to[axis] - from[axis]));
    }

    /// The frame of a view 4 units off `target` and 2 above it, looking at it,
    /// every cluster shown.
    fn frame_at(&mut self, target: [f32; 3]) -> Arc<crate::render::views::render_view_frame::ViewFrame> {
        let eye = [target[0] - 4.0, target[1], target[2] + 2.0];
        let view = super::view_at(GameId::Halo2, eye, 0.0, (-2.0_f32).atan2(4.0), HALO2_VIEW);
        let mut input = self.shot.input(view);
        input.all_clusters = true;
        self.shot.frame(&input)
    }
}

/// The slots the light standing at `at` draws again in `frame`; none where
/// the view does not admit it.
fn lit_by(frame: &crate::render::views::render_view_frame::ViewFrame, at: [f32; 3]) -> Vec<u32> {
    let lights = &frame.game.halo2().expect("a Halo 2 view").lights;
    lights.rerender.iter()
        .filter(|light| (0..3).all(|axis| (light.constants[4][axis] - at[axis]).abs() < 1e-3))
        .flat_map(|light| light.receivers.instances.iter().map(|&(slot, _)| slot))
        .collect()
}

/// The slots that some object shadow of `frame` falls on.
fn shaded_in(frame: &crate::render::views::render_view_frame::ViewFrame) -> Vec<u32> {
    use crate::render::render_frame_ids::StageId;
    frame.stages.stages.iter()
        .filter(|stage| stage.id == StageId::ShadowApply)
        .filter_map(|stage| stage.view.as_ref()?.visible.as_ref())
        .flat_map(|visible| visible.instances.iter().map(|&(slot, _)| slot))
        .collect()
}

fn touches(found: &[u32], slots: &[u32]) -> bool {
    slots.iter().any(|slot| found.contains(slot))
}

/// The kit's Halo 2 levels whose placed objects carry lights.
const HALO2_LIT_LEVELS: [&str; 3] = [r"scenarios\multi\lockout\lockout", r"scenarios\multi\turf\turf", r"scenarios\multi\cyclotron\cyclotron"];

/// A Halo 2 level open for live edits, with an editable placed object that
/// carries a lit light (`lamp`), one that casts an object shadow
/// (`caster`), and a drawn third (`target`) that neither reaches.
struct Halo2Lit {
    level: Halo2Edits,
    lamp: PlacementSlot,
    caster: PlacementSlot,
    target: PlacementSlot,
}

impl Halo2Lit {
    fn open() -> Option<Self> {
        kit_source(GameId::Halo2)?;
        device::gpu()?;
        for scenario in HALO2_LIT_LEVELS {
            let mut level = Halo2Edits::open(scenario)?;
            let objects: Vec<_> = level.objects().iter().map(|(id, _)| id).collect();
            let placed: Vec<PlacementSlot> = objects.iter().filter_map(|&object| level.editable(object)).collect();
            let Some(lamp) = placed.iter().copied().find(|&placement| level.light(placement).is_some()) else { continue };
            let lamp_sphere = level.light(lamp).expect("lit").size_sphere;
            let far = |level: &Halo2Edits, placement: PlacementSlot| {
                let sphere = level.sphere(placement);
                let apart = blam_tags::math::real_math::distance(sphere.center, lamp_sphere.center);
                apart > sphere.radius + lamp_sphere.radius + 2.0 && !level.slots(placement).is_empty()
            };
            // A caster: one the view near it shadows.
            let mut caster = None;
            let candidates: Vec<PlacementSlot> = placed.iter().copied().filter(|&placement| placement != lamp && far(&level, placement)).take(64).collect();
            for placement in candidates {
                let object = level.object_of(placement);
                let center = level.sphere(placement).center;
                let frame = level.frame_at(center);
                let draws = &frame.game.halo2().expect("a Halo 2 view").shadows.draws;
                if draws.iter().any(|draw| draw.object == Some(object)) {
                    caster = Some(placement);
                    break;
                }
            }
            let Some(caster) = caster else { continue };
            let caster_sphere = level.sphere(caster);
            // A target that neither the light nor any shadow reaches now.
            let mut target = None;
            let candidates: Vec<PlacementSlot> =
                placed.iter().copied().filter(|&placement| placement != lamp && placement != caster && far(&level, placement)).take(64).collect();
            for placement in candidates {
                let sphere = level.sphere(placement);
                if blam_tags::math::real_math::distance(sphere.center, caster_sphere.center) < sphere.radius + caster_sphere.radius + 4.0 {
                    continue;
                }
                let frame = level.frame_at(sphere.center);
                let slots = level.slots(placement);
                let lamp_at = level.light(lamp).expect("lit").light.position;
                if !touches(&shaded_in(&frame), &slots) && !touches(&lit_by(&frame, lamp_at), &slots) {
                    target = Some(placement);
                    break;
                }
            }
            let Some(target) = target else { continue };
            return Some(Self { level, lamp, caster, target });
        }
        panic!("no Halo 2 level of {HALO2_LIT_LEVELS:?} has a placed object with a lit light, a placed shadow caster and a third object apart from both");
    }

    /// Whether the lamp's light and some object shadow reach the target, seen
    /// from next to the target.
    fn reached(&mut self) -> (bool, bool) {
        let level = &mut self.level;
        let center = level.sphere(self.target).center;
        let frame = level.frame_at(center);
        let slots = level.slots(self.target);
        let lamp = level.light(self.lamp).expect("the lamp stays lit").light.position;
        (touches(&lit_by(&frame, lamp), &slots), touches(&shaded_in(&frame), &slots))
    }

    /// Where the caster stands right over the target.
    fn over_target(&self) -> [f32; 3] {
        let target = self.level.sphere(self.target);
        let caster = self.level.sphere(self.caster);
        [target.center[0], target.center[1], target.center[2] + target.radius + caster.radius + 0.05]
    }
}

/// With `BLAM_TEST_H2EK`: a moved object takes its light and its shadow along.
/// Brought to another object, the light reaches it and the shadow falls on it;
/// taken away again, neither does. The light and the shadow come from the
/// world each frame (`Halo2Lights::view`, `Halo2Shadows::view`), not from
/// tables made at the load.
#[test]
fn a_moved_object_lights_and_shades_what_it_was_brought_to() {
    let Some(mut lit) = Halo2Lit::open() else { return };
    assert_eq!(lit.reached(), (false, false), "at rest");

    let lamp_home = lit.level.sphere(lit.lamp).center;
    let light = lit.level.light(lit.lamp).expect("lit").size_sphere.center;
    let target = lit.level.sphere(lit.target).center;
    let lamp_at = lit.level.light(lit.lamp).expect("lit").light.position;
    let offset: [f32; 3] = std::array::from_fn(|axis| target[axis] - light[axis]);
    lit.level.move_by(lit.lamp, offset);
    // The light stands where its object took it. Its size sphere is not
    // checked against the target: the game's sphere round a frustum's corners
    // (MCC Sapien 0xB5EC00) is centered between the first farthest pair, and a
    // square frustum's diagonals tie, so rounding at another place may pick
    // another diagonal (seen: 0.826 apart along x on lockout's lamp).
    let moved = lit.level.light(lit.lamp).expect("the moved lamp stays lit").light.position;
    let wanted: [f32; 3] = std::array::from_fn(|axis| lamp_at[axis] + offset[axis]);
    assert!(blam_tags::math::real_math::distance(moved, wanted) < 0.01, "the light went with its object: {moved:?} for {wanted:?}");
    assert!(lit.reached().0, "the moved light reaches what it was brought to");

    let caster_home = lit.level.sphere(lit.caster).center;
    let over = lit.over_target();
    lit.level.move_center_to(lit.caster, over);
    assert_eq!(lit.reached(), (true, true), "the moved shadow falls on what it was brought to");

    lit.level.move_center_to(lit.lamp, lamp_home);
    lit.level.move_center_to(lit.caster, caster_home);
    assert_eq!(lit.reached(), (false, false), "taken away, neither reaches it");
}

/// With `BLAM_TEST_H2EK`: an object moved into another's light and under its
/// shadow takes both, and moved out again loses both; the lamp and the caster
/// stay where they are.
#[test]
fn a_light_and_a_shadow_reach_what_is_moved_into_them() {
    let Some(mut lit) = Halo2Lit::open() else { return };
    assert_eq!(lit.reached(), (false, false), "at rest");
    let (lamp, caster) = (lit.level.sphere(lit.lamp).center, lit.level.sphere(lit.caster).center);
    let home = lit.level.sphere(lit.target).center;

    let light = lit.level.light(lit.lamp).expect("lit").size_sphere.center;
    lit.level.move_center_to(lit.target, light);
    assert!(lit.reached().0, "moved into the light");

    let caster_sphere = lit.level.sphere(lit.caster);
    let radius = lit.level.sphere(lit.target).radius;
    let under = [caster_sphere.center[0], caster_sphere.center[1], caster_sphere.center[2] - caster_sphere.radius - radius - 0.05];
    lit.level.move_center_to(lit.target, under);
    assert!(lit.reached().1, "moved under the shadow");

    lit.level.move_center_to(lit.target, home);
    assert_eq!(lit.reached(), (false, false), "moved away, it loses both");
    let stayed = |placement: PlacementSlot, home: [f32; 3]| blam_tags::math::real_math::distance(lit.level.sphere(placement).center, home) < 1e-4;
    assert!(stayed(lit.lamp, lamp) && stayed(lit.caster, caster), "the lamp and the caster stayed");
}

/// What stands in the shadow maps for `object`'s live rows: each stand-in's
/// parts (start, count, and whether it is drawn with its row's own material or
/// the shared solid pass) beside the parts of the row it stands for, sorted.
fn stand_ins_of(world: &RenderWorld, object: blam_sim::objects::object_placement::ObjectIndex) -> Vec<String> {
    use crate::render::render_instance::DrawableTags;
    use crate::render::render_picking::Picked;

    let instances = &world.instances;
    let mut found: Vec<String> = instances
        .iter()
        .filter(|(_, row)| row.object == Some(object) && row.tags.intersects(DrawableTags::SHADOW_CASTER))
        .filter_map(|(_, row)| {
            let Picked::Other(_, source) = row.pick.decode() else { return None };
            let of = instances.get(source);
            if of.object != Some(object) || instances.resolve(instances.handle(source)).is_none() {
                return None;
            }
            let own = &world.assets.meshes[of.mesh.0 as usize].desc;
            let drawn = &world.assets.meshes[row.mesh.0 as usize].desc;
            let own_parts: Vec<_> = own.parts.iter().map(|part| (part.index_start, part.index_count, part.kind)).collect();
            let drawn_parts: Vec<_> = drawn.parts.iter().zip(&own.parts)
                .map(|(part, own)| (part.index_start, part.index_count, part.material == own.material))
                .collect();
            let solid = drawn_parts.iter().any(|&(_, count, own)| count > 0 && !own);
            Some(format!("{} {:?} {:?} {:?} -> {:?}", if solid { "solid" } else { "cutout" }, of.tags, of.transform, own_parts, drawn_parts))
        })
        .collect();
    found.sort_unstable();
    found
}

/// With `BLAM_TEST_H3EK`: a Guardian object made again by the editor (its
/// placement deleted, then put back by the undo) casts at once as the level's
/// load made it cast: the same stand-ins, its solid parts under the shared
/// solid pass. Without them its solid parts cast nothing until a reload, since
/// a Halo 3 object material has a caster entry only for its holes.
#[test]
fn an_object_made_by_an_edit_casts_as_the_load_made_it() {
    use blam_sim::objects::object_placement::ObjectIndex;

    let Some(source) = kit_source(GAME) else { return };
    if device::gpu().is_none() {
        return;
    }
    let shaders = ShaderLibrary::new(ShaderLibraryConfig { folder: None, ..ShaderLibraryConfig::default() });
    let documents = OpenTags::default();
    let live_kit = kit(&source, &documents);
    let mut live = load_guardian(loader(&live_kit, &shaders));

    // A placed object with a solid part in its shadow.
    let scenario = &live.preview.level.as_ref().expect("Guardian level").scenario;
    let objects = live.preview.world.objects.objects();
    let solid = |shown: &[String]| shown.iter().any(|stand_in| stand_in.starts_with("solid"));
    let (object, placement) = objects
        .iter()
        .find_map(|(id, row)| {
            let ObjectOrigin::Placed { placement, .. } = row.origin else { return None };
            let slot = PlacementSlot(placement);
            let editable = scenario.placements.get(slot.at()).and_then(|placed| address_of(placed, scenario)).is_some();
            (editable && solid(&stand_ins_of(&live.preview.world, id))).then_some((id, slot))
        })
        .expect("a placed Guardian object with a solid caster part");
    let loaded = stand_ins_of(&live.preview.world, object);

    let placed = scenario.placements.get(placement.at()).expect("the placement's row");
    let address = address_of(placed, scenario).expect("an editable owner");
    let role = role_of(&address.tag).expect("the owner's layout");
    let key = scenario.layer(placed.source).key.clone();
    let original = live_kit.tags().raw(&key).expect("read the placement's tag");
    let paths = placement_paths(original.root().definition(), GAME, address.kind, role).expect("placement fields");
    let mut without = (*original.tag).clone();
    {
        let mut root = without.root_mut();
        let mut field = root.field_path_mut(paths.block).unwrap_or_else(|| panic!("{}", paths.block));
        let mut rows = field.as_block_mut().unwrap_or_else(|| panic!("{}", paths.block));
        rows.delete_element(address.index as usize).expect("the placement's row");
    }
    let without = Arc::new(without);
    let mut previous = Arc::clone(&original.tag);
    for (revision, cause, document) in [(1, ChangeCause::Edit, without), (2, ChangeCause::Undo, Arc::clone(&original.tag))] {
        let version = TagVersion::Document { id: 1, revision };
        let change = TagChange {
            tag: key.clone(),
            from: read_version(&live.preview, &key).clone(),
            to: version.clone(),
            parts: ChangedParts::between(&previous, &document, 2),
            cause,
            settled: true,
        };
        documents.set(key.clone(), OpenTag { tag: Arc::clone(&document), version });
        refresh_with(&mut live.preview, loader(&live_kit, &shaders), &change);
        previous = document;
    }
    let level = live.preview.level.as_ref().expect("Guardian level");
    let rebuilt: ObjectIndex = level.objects.of_placement(placement.0).expect("the undo makes the object again");
    assert!(live.preview.world.objects.row(rebuilt).shown);
    assert_eq!(stand_ins_of(&live.preview.world, rebuilt), loaded, "made by the edit, the object casts otherwise than the load made it cast");
}
