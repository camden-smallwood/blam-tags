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
