//! Split scenarios: the layer owner selects a file; the local BSP table
//! remaps fields inside it. Fixtures are in memory, including the bad refs.

use blam_sim::decorators::decorator_bake::{decorator_bake_inputs_load, decorator_draw_inputs_load};
use blam_sim::decorators::decorator_build_odst::odst_decorator_inputs_load;
use blam_sim::objects::object_placement::ObjectType;
use blam_sim::scenario::scenario::{PlacementSource, ScenarioModel, scenario_load};
use blam_sim::scenario::scenario_edit_sync::level_data_change;
use blam_sim::scenario::scenario_resources::resource_references;
use blam_sim::scenario::scenario_subjects::{SubjectBlockId, read_subjects_merged};
use blam_sim::scenario::scenario_zone_state::level_load;
use blam_sim::tag_files::{BackendTags, TagLoadError};
use blam_tags::game::GameId;
use blam_tags::math::{RealPoint3d, RealVector3d};
use blam_tags::test_kits::{definitions_root, kit_tags, kit_var};
use blam_tags::{TagFieldData, TagFile, TagReferenceData};

const SPLIT: &str = "scenario resources[0]/new split resources";
const SCENERY: &str = "scenario_scenery_resource";
const DECORATORS: &str = "scenario_decorators_resource";
const GEN3: [GameId; 2] = [GameId::Halo3, GameId::Halo3Odst];

fn empty(game: GameId, group: &str) -> TagFile {
    TagFile::new(definitions_root().join(game.as_str()).join(format!("{group}.json"))).unwrap()
}

fn add(tag: &mut TagFile, block: &str) -> usize {
    tag.root_mut().field_path_mut(block).unwrap_or_else(|| panic!("{block}")).as_block_mut().unwrap().add_element()
}

fn set(tag: &mut TagFile, path: &str, value: TagFieldData) {
    tag.root_mut().field_path_mut(path).unwrap_or_else(|| panic!("{path}")).set(value).unwrap();
}

fn reference(tag: &mut TagFile, path: &str, group: [u8; 4], name: &str) {
    let value = TagReferenceData { group_tag_and_name: Some((u32::from_be_bytes(group), name.into())) };
    set(tag, path, TagFieldData::TagReference(value));
}

#[test]
fn halo4_lighting_reference_changes_follow_the_first_supplying_layer() {
    for game in [GameId::Halo4, GameId::Halo2Amp] {
        for (field, group) in [("atmosphere globals", *b"atgf"), ("camera effects", *b"cfxs")] {
            let load = |parent: Option<&str>, child: &str| {
                let mut root = empty(game, "scenario");
                if let Some(name) = parent {
                    reference(&mut root, field, group, name);
                }
                add(&mut root, "child scenarios");
                reference(&mut root, "child scenarios[0]/tag", *b"scnr", "layer");
                let mut layer = empty(game, "scenario");
                reference(&mut layer, field, group, child);
                let provider = BackendTags::documents_only(game)
                    .with_document("scenario", "root", root)
                    .with_document("scenario", "layer", layer);
                scenario_load(&provider, "root").unwrap()
            };
            assert_eq!(level_data_change(&load(None, "first"), &load(None, "second")), Some(field));
            assert_eq!(level_data_change(&load(Some("top"), "first"), &load(Some("top"), "second")), None);
        }
    }
}

fn bsp(tag: &mut TagFile, block: &str, name: &str) {
    let i = add(tag, block);
    reference(tag, &format!("{block}[{i}]/structure bsp"), *b"sbsp", name);
}

fn scenario(game: GameId, bsps: &[&str]) -> TagFile {
    let mut root = empty(game, "scenario");
    for name in bsps {
        bsp(&mut root, "structure bsps", name);
    }
    add(&mut root, "scenario resources");
    if game != GameId::Halo2 {
        add(&mut root, SPLIT);
    }
    root
}

fn layer(root: &mut TagFile, slot: &str, group: [u8; 4], path: &str) {
    let block = format!("{SPLIT}[0]/{slot} per-bsp resources");
    let i = add(root, &block);
    reference(root, &format!("{block}[{i}]/reference"), group, path);
}

fn scenery(game: GameId, id: i32) -> TagFile {
    let mut t = empty(game, SCENERY);
    add(&mut t, "scenerys");
    set(&mut t, "scenerys[0]/object data/object id/unique id", TagFieldData::LongInteger(id));
    set(&mut t, "scenerys[0]/object data/object id/origin bsp index", TagFieldData::ShortBlockIndex(1));
    set(&mut t, "scenerys[0]/object data/manual bsp flags", TagFieldData::WordBlockFlags(2));
    if game != GameId::Halo2 {
        set(&mut t, "scenerys[0]/object data/can attach to bsp flags", TagFieldData::WordBlockFlags(3));
    }
    t
}

fn load_scenery(game: GameId, bsps: &[&str], tag: TagFile) -> ScenarioModel {
    let mut root = scenario(game, bsps);
    if game == GameId::Halo2 {
        add(&mut root, "scenario resources[0]/references");
        reference(&mut root, "scenario resources[0]/references[0]/reference", *b"*cen", "objects");
    } else {
        reference(&mut root, &format!("{SPLIT}[0]/scenery resource"), *b"*cen", "objects");
    }
    let p = BackendTags::documents_only(game).with_document("scenario", "map", root).with_document(SCENERY, "objects", tag);
    let m = scenario_load(&p, "map").unwrap();
    assert_eq!(m.placements.len(), 1);
    assert_eq!(m.placements[0].source, PlacementSource::Merged(0));
    assert_eq!(m.placements[0].unique_id, 73);
    m
}

fn fields(m: &ScenarioModel) -> (Option<u8>, u32, u32, usize) {
    let p = &m.placements[0];
    (p.origin_bsp, p.manual_bsps.0, p.stored_can_attach.0, m.merges.unmapped_bsp_indices)
}

#[test]
fn only_reach_keeps_stored_bsp_fields_for_an_empty_palette_and_nonempty_root() {
    for game in [GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach] {
        let mut tag = scenery(game, 73);
        let populated = load_scenery(game, &["a", "b"], tag.clone());
        let expected = if game == GameId::HaloReach { (Some(1), 2, 3, 0) } else { (None, 0, 0, 1) };
        assert_eq!(fields(&populated), expected, "{game:?}");
        assert_eq!(fields(&load_scenery(game, &[], tag.clone())), (None, 0, 0, 1), "{game:?}");
        bsp(&mut tag, "structure references", "b");
        assert_eq!(fields(&load_scenery(game, &[], tag.clone())), (None, 0, 0, 1), "{game:?}");
        // Local bit 0 survives; origin and bit 1 are past the local table.
        let attach = if game == GameId::Halo2 { 0 } else { 2 };
        assert_eq!(fields(&load_scenery(game, &["a", "b"], tag)), (None, 0, attach, 1), "{game:?}");
    }
}

#[test]
fn bsp_fixup_requires_the_group_and_full_interned_path() {
    for game in [GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach] {
        let root = ["a\\west", "a\\east", "a\\west"];
        let mut tag = scenery(game, 73);
        bsp(&mut tag, "structure references", "b\\east");
        bsp(&mut tag, "structure references", "A\\WEST");
        let attach = u32::from(game != GameId::Halo2);
        assert_eq!(fields(&load_scenery(game, &root, tag.clone())), (Some(0), 1, attach, 0), "{game:?}");
        reference(&mut tag, "structure references[1]/structure bsp", *b"scnr", "a\\west");
        assert_eq!(fields(&load_scenery(game, &root, tag)), (None, 0, 0, 1), "{game:?}");
    }
}

#[test]
fn swapping_an_identical_primary_still_changes_the_edit_owner() {
    for game in [GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach] {
        let mut root = scenario(game, &[]);
        let slot = if game == GameId::Halo2 {
            add(&mut root, "scenario resources[0]/references");
            "scenario resources[0]/references[0]/reference".to_owned()
        } else {
            format!("{SPLIT}[0]/scenery resource")
        };
        let mut load = |path: &str| {
            reference(&mut root, &slot, *b"*cen", path);
            let p = BackendTags::documents_only(game).with_document("scenario", "map", root.clone())
                .with_document(SCENERY, path, scenery(game, 73));
            scenario_load(&p, "map").unwrap()
        };
        let old = load("layers\\old");
        let new = load("layers\\new");
        assert_eq!(old.placements.len(), 1);
        assert_eq!(new.placements.len(), 1);
        assert_eq!(old.placements[0].source, new.placements[0].source);
        assert_eq!(level_data_change(&old, &old), None, "{game:?}");
        assert_eq!(level_data_change(&old, &new), Some("resource layers"), "{game:?}");
    }
}

#[test]
fn layer_owner_selects_the_last_loaded_tag_per_bsp_before_index_remapping() {
    for game in GEN3 {
        let mut root = scenario(game, &["map\\a", "map\\b", "map\\c"]);
        add(&mut root, "scenery");
        reference(&mut root, &format!("{SPLIT}[0]/scenery resource"), *b"*cen", "missing-primary");
        let mut p = BackendTags::documents_only(game);
        for (path, owner, id) in [("last", "map\\c", 11), ("old", "map\\a", 12), ("outside", "other\\b", 13), ("winner", "MAP\\A", 14)] {
            layer(&mut root, "scenery", *b"*cen", path);
            let mut tag = scenery(game, id);
            reference(&mut tag, "layer identifier/bsp layer reference", *b"sbsp", owner);
            bsp(&mut tag, "structure references", "map\\c");
            bsp(&mut tag, "structure references", "map\\b");
            p = p.with_document(SCENERY, path, tag);
        }
        layer(&mut root, "scenery", *b"*cen", "missing-layer");
        let p = p.with_document("scenario", "map", root);
        let m = scenario_load(&p, "map").unwrap();
        assert_eq!(m.merges.missing.iter().map(|x| x.1.as_str()).collect::<Vec<_>>(), ["missing-primary", "missing-layer"]);
        assert_eq!(m.merges.sources.iter().map(|x| x.path.as_str()).collect::<Vec<_>>(), ["winner", "last"], "{game:?}");
        let watched = m.merges.unmerged_resources.iter().map(|r| r.path.as_str()).collect::<Vec<_>>();
        assert_eq!(watched, ["missing-primary", "old", "outside", "missing-layer"]);
        assert_eq!(m.placements.len(), 3);
        assert_eq!(m.placements[0].source, PlacementSource::Scenario);
        for (i, id) in [14, 11].into_iter().enumerate() {
            let row = &m.placements[i + 1];
            assert_eq!((row.unique_id, row.block_index, row.source), (id, 0, PlacementSource::Merged(i as u16)));
            assert_eq!((row.origin_bsp, row.manual_bsps.0, row.stored_can_attach.0), (Some(1), 2, 6));
        }
        let table = read_subjects_merged(&p, "map").unwrap();
        assert_eq!(table.count(SubjectBlockId::Object(ObjectType::Scenery)), 3);
        assert_eq!(table.merges.sources.iter().map(|x| x.path.as_str()).collect::<Vec<_>>(), ["winner", "last"]);
        let mut moved = p.read_tag(SCENERY, "winner").unwrap();
        reference(&mut moved, "layer identifier/bsp layer reference", *b"sbsp", "other\\a");
        let p = p.with_document(SCENERY, "winner", moved);
        let next = scenario_load(&p, "map").unwrap();
        assert_eq!(next.placements.len(), m.placements.len());
        assert_eq!(next.placements[1].source, m.placements[1].source);
        assert_eq!(next.merges.sources[0].path, "old");
        assert_eq!(level_data_change(&m, &next), Some("resource layers"));
    }
}

#[test]
fn a_wrong_group_in_a_scenery_slot_cannot_replace_or_append_bipeds() {
    for game in GEN3 {
        let mut root = scenario(game, &["map\\a"]);
        add(&mut root, "scenery");
        add(&mut root, "bipeds");
        reference(&mut root, &format!("{SPLIT}[0]/scenery resource"), *b"*ipd", "wrong-primary");
        layer(&mut root, "scenery", *b"*cen", "valid");
        layer(&mut root, "scenery", *b"*ipd", "wrong-layer");
        let group = "scenario_bipeds_resource";
        let mut wrong = empty(game, group);
        add(&mut wrong, "bipeds");
        let mut valid = scenery(game, 17);
        for tag in [&mut wrong, &mut valid] {
            reference(tag, "layer identifier/bsp layer reference", *b"sbsp", "map\\a");
        }
        let p = BackendTags::documents_only(game).with_document("scenario", "map", root)
            .with_document(group, "wrong-primary", wrong.clone()).with_document(group, "wrong-layer", wrong)
            .with_document(SCENERY, "valid", valid);
        let m = scenario_load(&p, "map").unwrap();
        assert_eq!(m.merges.sources.iter().map(|s| s.path.as_str()).collect::<Vec<_>>(), ["valid"]);
        assert_eq!(m.merges.missing.len(), 2);
        assert!(m.merges.missing.iter().all(|(g, _, why)| g == group && why.contains(SCENERY)));
        assert_eq!(m.placements.len(), 3);
        assert_eq!(m.placements.iter().filter(|p| p.source == PlacementSource::Scenario).count(), 2);
        assert!(m.placements.iter().any(|p| p.unique_id == 17 && p.source == PlacementSource::Merged(0)));
    }
}

fn decorator(tag: &mut TagFile, name: &str, x: f32) {
    let sets = "decorators[0]/sets";
    let i = add(tag, sets);
    reference(tag, &format!("{sets}[{i}]/decorator set"), *b"dctr", name);
    add(tag, &format!("{sets}[{i}]/placements"));
    let point = RealPoint3d { x, y: 0.0, z: 0.0 };
    set(tag, &format!("{sets}[{i}]/placements[0]/position"), TagFieldData::RealPoint3d(point));
}

fn container(tag: &mut TagFile, offset: f32) {
    add(tag, "decorators");
    set(tag, "decorators[0]/global offset", TagFieldData::RealVector3d(RealVector3d { i: offset, j: 0.0, k: 0.0 }));
}

#[test]
fn decorator_layers_use_existing_sets_and_the_primary_or_inline_transform() {
    for game in GEN3 {
        let mut root = scenario(game, &["map\\a"]);
        container(&mut root, 1.0);
        decorator(&mut root, "inline", 10.0);
        reference(&mut root, &format!("{SPLIT}[0]/decorator resource"), *b"dc*s", "base");
        layer(&mut root, "decorator", *b"dc*s", "layer");
        let mut tag = empty(game, DECORATORS);
        reference(&mut tag, "layer identifier/bsp layer reference", *b"sbsp", "map\\a");
        container(&mut tag, 99.0);
        decorator(&mut tag, "extra", 100.0);
        decorator(&mut tag, "INLINE", 11.0);
        decorator(&mut tag, "primary", 21.0);
        let mut p = BackendTags::documents_only(game).with_document("scenario", "map", root).with_document(DECORATORS, "layer", tag);
        for (name, offset, first, row) in [("inline", 1.0, 10.0, 1), ("primary", 2.0, 20.0, 2)] {
            if name == "primary" {
                let mut base = empty(game, DECORATORS);
                container(&mut base, offset);
                decorator(&mut base, name, first);
                p = p.with_document(DECORATORS, "base", base);
            }
            let level = level_load(&p, "map", None, &Default::default()).unwrap();
            let sets = &level.scenario.decorators;
            assert_eq!(sets.len(), 1, "{game:?} {name}");
            assert_eq!(sets[0].placements, 2);
            assert!(sets[0].set.as_ref().unwrap().path.eq_ignore_ascii_case(name));
            let table = read_subjects_merged(&p, "map").unwrap();
            let rows = &table.block(SubjectBlockId::DecoratorPlacement).unwrap().elements;
            assert_eq!(rows.len(), 2);
            assert_eq!(rows[1].index.as_slice(), &[0, row, 0]);
            assert_eq!(rows[1].source, PlacementSource::Merged(u16::from(name == "primary")));
            let expected = [first, first + 1.0];
            assert_eq!(rows.iter().map(|r| r.position.x).collect::<Vec<_>>(), expected);
            // The shared draw path reads these sets even for ODST.
            let draw = decorator_bake_inputs_load(&p, &level);
            assert_eq!(draw.sets.len(), 1);
            assert_eq!(draw.sets[0].placements.iter().map(|v| v.position.x).collect::<Vec<_>>(), expected);
            assert!(draw.sets[0].placements.iter().all(|v| draw.layers[v.layer as usize].offset[0] == offset));
            if game == GameId::Halo3Odst {
                let build = odst_decorator_inputs_load(&p, &level);
                assert_eq!(build.sets.len(), 1);
                assert_eq!(build.sets[0].set, draw.sets[0].set);
                assert_eq!(build.sets[0].placements.iter().map(|v| v.position.x).collect::<Vec<_>>(), expected);
                assert_eq!(build.transform.offset[0], offset);
            }
        }
        let p = p.with_document(DECORATORS, "base", empty(game, DECORATORS));
        let m = scenario_load(&p, "map").unwrap();
        assert!(m.decorators.is_empty(), "a loaded empty primary clears the inline sets");
        assert_eq!(read_subjects_merged(&p, "map").unwrap().count(SubjectBlockId::DecoratorPlacement), 0);
    }
}

#[test]
fn decorator_subjects_traverse_merged_sets_with_source_local_addresses() {
    for game in GEN3 {
        let mut root = scenario(game, &["map\\a"]);
        container(&mut root, 1.0);
        decorator(&mut root, "leaves", 1.0);
        decorator(&mut root, "rocks", 2.0);
        layer(&mut root, "decorator", *b"dc*s", "layer");
        let mut tag = empty(game, DECORATORS);
        reference(&mut tag, "layer identifier/bsp layer reference", *b"sbsp", "map\\a");
        container(&mut tag, 8.0);
        decorator(&mut tag, "rocks", 3.0);
        decorator(&mut tag, "leaves", 4.0);
        let p = BackendTags::documents_only(game).with_document("scenario", "map", root).with_document(DECORATORS, "layer", tag);
        let table = read_subjects_merged(&p, "map").unwrap();
        let rows = &table.block(SubjectBlockId::DecoratorPlacement).unwrap().elements;
        assert_eq!(rows.iter().map(|s| s.position.x).collect::<Vec<_>>(), [1.0, 4.0, 2.0, 3.0]);
        let source = PlacementSource::Merged(0);
        assert_eq!((rows[1].source, rows[1].index.as_slice()), (source, [0, 1, 0].as_slice()));
        assert_eq!((rows[3].source, rows[3].index.as_slice()), (source, [0, 0, 0].as_slice()));
    }
}

#[test]
fn a_changed_decorator_resource_cannot_feed_another_sets_slot() {
    let game = GameId::Halo3Odst;
    let mut root = scenario(game, &["map\\a"]);
    reference(&mut root, &format!("{SPLIT}[0]/decorator resource"), *b"dc*s", "base");
    layer(&mut root, "decorator", *b"dc*s", "layer");
    let mut base = empty(game, DECORATORS);
    container(&mut base, 1.0);
    decorator(&mut base, "leaves", 1.0);
    decorator(&mut base, "rocks", 2.0);
    let mut tag = empty(game, DECORATORS);
    reference(&mut tag, "layer identifier/bsp layer reference", *b"sbsp", "map\\a");
    container(&mut tag, 3.0);
    decorator(&mut tag, "leaves", 3.0);
    let p = BackendTags::documents_only(game).with_document("scenario", "map", root)
        .with_document(DECORATORS, "base", base).with_document(DECORATORS, "layer", tag.clone());
    let level = level_load(&p, "map", None, &Default::default()).unwrap();
    let before = odst_decorator_inputs_load(&p, &level);
    assert_eq!(before.sets[0].placements.len(), 2);
    let draw_tags = BackendTags::documents_only(game);
    let draw = decorator_draw_inputs_load(&draw_tags, &level);
    assert_eq!(draw.sets.iter().map(|s| &s.set).collect::<Vec<_>>(), before.sets.iter().map(|s| &s.set).collect::<Vec<_>>());
    assert_eq!(draw_tags.reads(), ["decorator_set:leaves", "decorator_set:rocks"]);
    assert!(draw.sets.iter().all(|s| s.placements.is_empty() && s.definition.is_none()));
    reference(&mut tag, "decorators[0]/sets[0]/decorator set", *b"dctr", "rocks");
    let p = p.with_document(DECORATORS, "layer", tag);
    let after = odst_decorator_inputs_load(&p, &level);
    assert_eq!(after.sets.iter().map(|s| s.placements.len()).collect::<Vec<_>>(), [1, 1]);
    assert!(after.warnings.iter().any(|s| s.contains("layer") && s.contains("changed")));
    let p = p.with_read_failure(DECORATORS, "base", TagLoadError::NotFound("base".into()));
    let missing = decorator_bake_inputs_load(&p, &level);
    assert_eq!(missing.sets.len(), 2);
    assert!(missing.sets.iter().all(|s| s.placements.is_empty()));
    assert!(missing.warnings.iter().any(|s| s.contains("base") && s.contains("no such tag")));
}

#[test]
fn reach_merges_sound_scenery_after_cluster_data() {
    let game = GameId::HaloReach;
    let mut root = scenario(game, &[]);
    reference(&mut root, &format!("{SPLIT}[0]/sound scenery resource"), *b"*sce", "sounds");
    reference(&mut root, &format!("{SPLIT}[0]/effect scenery"), *b"*fsc", "effects");
    reference(&mut root, &format!("{SPLIT}[0]/cluster data resource"), *b"clu*", "clusters");
    let refs = resource_references(root.root(), game);
    assert_eq!(refs.iter().map(|(r, _)| r.path.as_str()).collect::<Vec<_>>(), ["effects", "clusters", "sounds"]);
}

fn kit(game: GameId) -> Option<BackendTags> {
    kit_tags(kit_var(game).unwrap()).map(|tags| BackendTags::kit_folder(game, tags, definitions_root()))
}

#[test]
fn salvation_and_snowbound_name_absent_decorator_primaries() {
    for game in GEN3 {
        let Some(k) = kit(game) else { continue };
        for name in ["salvation", "snowbound"] {
            let path = format!("levels\\multi\\{name}\\{name}");
            let primary = format!("levels\\multi\\{name}\\resources\\{name}");
            let root = k.read_tag("scenario", &path).unwrap();
            let slot = root.root().descend(&format!("{SPLIT}[0]")).unwrap();
            assert_eq!(slot.read_tag_ref_with_group("decorator resource"), Some((u32::from_be_bytes(*b"dc*s"), primary.clone())));
            let file = k.tags().join(primary.replace('\\', "/")).with_extension(DECORATORS);
            assert!(!file.exists(), "expected the stock {game:?} files: {}", file.display());
            assert!(matches!(k.read_tag(DECORATORS, &primary), Err(TagLoadError::NotFound(p)) if p == file));
            let m = scenario_load(&k, &path).unwrap();
            assert_eq!(m.merges.missing.len(), 1);
            assert_eq!((&*m.merges.missing[0].0, &*m.merges.missing[0].1), (DECORATORS, primary.as_str()));
            assert_eq!(m.merges.unmapped_bsp_indices, 0);
            eprintln!("{game:?} {path}: missing {primary}.{DECORATORS}");
        }
    }
}

#[test]
fn odst_shared_cache_excludes_atlas_layers_but_keeps_the_primary() {
    let Some(k) = kit(GameId::Halo3Odst) else { return };
    for (path, expected, layers, missing, unmapped) in [
        ("levels\\shared\\cache\\h100_for_shared", 892, 0, 44, 2310),
        ("levels\\atlas\\h100\\h100", 270_504, 11, 0, 0),
    ] {
        let m = scenario_load(&k, path).unwrap();
        let decorators: usize = m.decorators.iter().map(|s| s.placements).sum();
        let sources = m.merges.sources.iter().filter(|s| s.group == DECORATORS).count();
        assert_eq!(m.merges.unmerged_resources.len(), if missing == 0 { 0 } else { 55 });
        eprintln!("{path}: {decorators} decorators, {sources} source tag(s); {} missing files; {} unmatched origins", m.merges.missing.len(), m.merges.unmapped_bsp_indices);
        assert_eq!((decorators, sources), (expected, layers + 1));
        assert_eq!((m.merges.missing.len(), m.merges.unmapped_bsp_indices), (missing, unmapped));
        for (group, name, _) in &m.merges.missing {
            let file = k.tags().join(name.replace('\\', "/")).with_extension(group);
            assert!(matches!(k.read_tag(group, name), Err(TagLoadError::NotFound(p)) if p == file && !p.exists()));
        }
        let table = read_subjects_merged(&k, path).unwrap();
        assert_eq!(table.count(SubjectBlockId::DecoratorPlacement), expected);
        let sound = m.placements.iter().find(|p| p.kind == ObjectType::SoundScenery && p.block_index == 0).unwrap();
        assert_eq!(sound.origin_bsp, (unmapped == 0).then_some(3));
    }
}

#[test]
fn odst_rebound_cluster_rows_cannot_sample_atlas_centroids_in_the_shared_cache() {
    use blam_sim::scenario::scenario_zone_sets::BspSelection;
    use blam_sim::sound::sound_environment_definitions::EnvironmentPlan;
    use blam_sim::structures::structure_cluster_palettes::{ClusterPaletteEntry, ClusterPaletteTable, cluster_palettes};
    let Some(k) = kit(GameId::Halo3Odst) else { return };
    let mut primary = None;
    for (path, cache) in [("levels\\atlas\\h100\\h100", false), ("levels\\shared\\cache\\h100_for_shared", true)] {
        let level = level_load(&k, path, Some(BspSelection::SingleBsp(2)), &Default::default()).unwrap();
        let m = &level.scenario;
        let source = &m.merges.sources.iter().find(|s| s.group == "scenario_cluster_data_resource").unwrap().path;
        assert_eq!(primary.get_or_insert_with(|| source.clone()), source);
        let data = &m.cluster_data[2];
        let bsp = &level.bsps.iter().find(|b| b.index == 2).unwrap().structure;
        let built = cluster_palettes(m, bsp);
        let table = ClusterPaletteTable::read(&level, Some(&k));
        let rows = table.bsps.iter().find(|b| b.bsp == 2).unwrap();
        let audio = EnvironmentPlan::read(&level, &k);
        let labels = &audio.clusters.iter().find(|(i, _)| *i == 2).unwrap().1;
        let painted = rows.clusters.iter().filter(|row| row.iter().any(Option::is_some)).count();
        let selected = labels.iter().filter(|&&(a, b)| a.is_some() || b.is_some()).count();
        eprintln!("{path}: BSP 2 {:?}, checksum {} vs {}, {} centroids, {} clusters, {painted} painted, {selected} acoustic labels",
            data.bsp.as_ref().map(|r| &r.path), data.bsp_checksum, bsp.import_checksum, data.centroids.len(), built.clusters.len());
        assert_eq!(m.cluster_data.len(), m.bsps.len());
        assert!(m.cluster_data.iter().zip(&m.bsps).all(|(d, b)| d.bsp == b.structure));
        assert_eq!(data.bsp_checksum, 420419592);
        assert!(!built.clusters.is_empty());
        assert_eq!(rows.clusters.len(), built.clusters.len());
        assert_eq!(labels.len(), built.clusters.len());
        if cache {
            assert_eq!(bsp.import_checksum, 487333634);
            assert!(m.cluster_data.iter().all(|d| d.centroids.is_empty()));
            assert!(built.stale && rows.stale);
            assert!(built.clusters.iter().all(|c| *c == ClusterPaletteEntry::default()));
            assert_eq!((painted, selected), (0, 0));
        } else {
            assert!(!data.centroids.is_empty());
            assert!(built.clusters.iter().any(|c| c.source.is_some()));
            assert!(painted > 0);
        }
    }
}

#[test]
fn cluster_rows_reserve_exact_matches_before_rebinding_spares() {
    for game in [GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp] {
        let mut root = empty(game, "scenario");
        for path in ["map\\a", "map\\b", "map\\c"] {
            bsp(&mut root, "structure bsps", path);
        }
        if !GEN3.contains(&game) {
            // A local reference alone does not activate local content.
            reference(&mut root, "structure bsps[0]/local structure bsp", *b"sbsp", "foreign\\a");
            add(&mut root, "acoustics palette");
        }
        for (name, checksum) in [("foreign\\a", 14), ("MAP\\C", 32), ("foreign\\b", 15), ("map\\a", 31)] {
            let index = add(&mut root, "scenario cluster data");
            let row = format!("scenario cluster data[{index}]");
            reference(&mut root, &format!("{row}/bsp"), *b"sbsp", name);
            set(&mut root, &format!("{row}/bsp checksum"), TagFieldData::LongInteger(checksum));
            add(&mut root, &format!("{row}/cluster centroids"));
            add(&mut root, &format!("{row}/camera fx properties"));
            add(&mut root, &format!("{row}/weather properties"));
            add(&mut root, &format!("{row}/acoustics"));
            if !GEN3.contains(&game) && checksum == 14 {
                set(&mut root, &format!("{row}/default acoustic palette"), TagFieldData::LongBlockIndex(0));
            }
        }
        let p = BackendTags::documents_only(game).with_document("scenario", "map", root);
        let m = scenario_load(&p, "map").unwrap();
        let rows = m.cluster_data.iter().map(|d| (d.bsp_checksum, d.centroids.len(), d.camera_fx.len())).collect::<Vec<_>>();
        assert_eq!(rows, [(31, 1, 1), (14, 0, 0), (32, 1, 1)], "{game:?}");
        let rebound = &m.cluster_data[1];
        assert_eq!(rebound.bsp, m.bsps[1].structure);
        if GEN3.contains(&game) {
            assert_eq!((rebound.acoustics.len(), rebound.weather.len(), rebound.default_acoustic_palette), (1, 0, None));
        } else {
            assert_eq!((rebound.acoustics.len(), rebound.weather.len(), rebound.default_acoustic_palette), (0, 1, Some(0)));
        }
    }
}

#[test]
fn cluster_rows_handle_repeated_or_unset_references_and_grow_short_blocks() {
    for game in [GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp] {
        let mut root = empty(game, "scenario");
        for path in ["a", "b", "a", "c"] {
            bsp(&mut root, "structure bsps", path);
        }
        add(&mut root, "structure bsps");
        for (name, id) in [(Some("a"), 1), (None, 2), (Some("a"), 3), (Some("a"), 4)] {
            let index = add(&mut root, "scenario cluster data");
            let row = format!("scenario cluster data[{index}]");
            if let Some(name) = name {
                reference(&mut root, &format!("{row}/bsp"), *b"sbsp", name);
            }
            set(&mut root, &format!("{row}/bsp checksum"), TagFieldData::LongInteger(id));
            add(&mut root, &format!("{row}/cluster centroids"));
        }
        let p = BackendTags::documents_only(game).with_document("scenario", "map", root);
        let m = scenario_load(&p, "map").unwrap();
        let rows = m.cluster_data.iter().map(|d| (d.bsp_checksum, d.centroids.len())).collect::<Vec<_>>();
        assert_eq!(rows, [(1, 1), (4, 0), (3, 1), (0, 0), (2, 1)], "{game:?}");
        assert!(m.cluster_data.iter().zip(&m.bsps).all(|(d, b)| d.bsp == b.structure));
        assert_eq!(m.cluster_data[3].default_acoustic_palette, None);
    }
}

#[test]
fn the_default_acoustic_palette_survives_a_rebind_and_reaches_the_listener() {
    use blam_sim::sound::sound_environment_definitions::EnvironmentPlan;
    use blam_sim::structures::structure_cluster_palettes::{ClusterPaletteEntry, ClusterPaletteTable, ClusterPaletteKind, cluster_palettes};
    for (game, bsp_path) in [
        (GameId::HaloReach, "levels\\multi\\forge_halo\\forge_halo"),
        (GameId::Halo4, "levels\\firefight\\ff92_valhalla\\ff92_valhalla_bsp01"),
        (GameId::Halo2Amp, "levels\\sway\\ca_zanzibar\\ca_zanzibar_bsp01"),
    ] {
        let Some(k) = kit(game) else { continue };
        let mut root = empty(game, "scenario");
        bsp(&mut root, "structure bsps", bsp_path);
        add(&mut root, "acoustics palette");
        add(&mut root, "acoustics palette");
        add(&mut root, "scenario cluster data");
        reference(&mut root, "scenario cluster data[0]/bsp", *b"sbsp", "different");
        set(&mut root, "scenario cluster data[0]/default acoustic palette", TagFieldData::LongBlockIndex(1));
        add(&mut root, "scenario cluster data[0]/cluster centroids");
        let p = k.with_document("scenario", "test", root);
        let level = level_load(&p, "test", None, &Default::default()).unwrap();
        let bsp = level.bsps.first().expect("the real BSP is loaded");
        let built = cluster_palettes(&level.scenario, &bsp.structure);
        let table = ClusterPaletteTable::read(&level, Some(&p));
        let sound = EnvironmentPlan::read(&level, &p);
        assert!(built.stale && !built.clusters.is_empty());
        assert_eq!(built.clusters, vec![ClusterPaletteEntry { acoustics: Some(1), ..Default::default() }; bsp.structure.clusters.len()]);
        assert!(table.clusters().all(|(_, row)| row[ClusterPaletteKind::Acoustics.slot()] == Some(1)));
        assert_eq!(sound.clusters[0].1, vec![(Some(1), Some(1)); built.clusters.len()], "{game:?}");
    }
}

#[test]
fn odst_bake_and_draw_share_the_selected_decorator_sets() {
    let Some(k) = kit(GameId::Halo3Odst) else { return };
    for (path, sets, rows) in [
        ("levels\\shared\\cache\\h100_for_shared", 46, 892),
        ("levels\\atlas\\h100\\h100", 46, 270_504),
        ("levels\\atlas\\sc100\\sc100", 51, 27_900),
        ("levels\\atlas\\sc120\\sc120", 46, 101_230),
    ] {
        let level = level_load(&k, path, None, &Default::default()).unwrap();
        let bake = odst_decorator_inputs_load(&k, &level);
        k.take_reads();
        let draw = decorator_draw_inputs_load(&k, &level);
        assert!(!k.take_reads().iter().any(|r| r.starts_with("scenario:") || r.starts_with("scenario_decorators_resource:")));
        assert_eq!((bake.sets.len(), draw.sets.len()), (sets, sets));
        let count = bake.sets.iter().map(|s| s.placements.len()).sum::<usize>();
        assert_eq!(count, rows);
        for ((a, b), model) in bake.sets.iter().zip(&draw.sets).zip(&level.scenario.decorators) {
            assert_eq!(a.set, model.set);
            assert_eq!(b.set, model.set);
            assert_eq!(a.placements.len(), model.placements);
            assert_eq!(a.definition.as_ref().unwrap().render_model, b.definition.as_ref().unwrap().render_model);
        }
        eprintln!("{path}: {sets} matching set and model references, {count} bake inputs");
    }
}

#[test]
fn odst_duplicate_primary_sets_append_to_the_first_matching_slot() {
    let Some(k) = kit(GameId::Halo3Odst) else { return };
    for (map, first, second, counts) in [("020_base", 20, 27, [4, 135]), ("030_outskirts", 9, 14, [2635, 478])] {
        let m = scenario_load(&k, &format!("levels\\solo\\{map}\\{map}")).unwrap();
        let src = m.merges.sources.iter().find(|s| s.group == DECORATORS).unwrap();
        let base = k.read_tag(DECORATORS, &src.path).unwrap();
        let sets = base.root().field_path("decorators[0]/sets").unwrap().as_block().unwrap();
        let rows = [first, second].map(|i| sets.element(i).unwrap());
        let key = rows[0].read_tag_ref_with_group("decorator set").unwrap();
        assert_eq!(rows[1].read_tag_ref_with_group("decorator set").unwrap(), key);
        assert_eq!(rows.map(|s| s.field("placements").unwrap().as_block().unwrap().len()), counts);
        assert_eq!(m.decorators.len() + 1, sets.len());
        assert_eq!(m.decorators[first].placements, counts.iter().sum::<usize>());
        assert_eq!(m.decorators[first].set.as_ref().unwrap().path, key.1);
        eprintln!("{map}: {first} and {second} -> {first}, {} rows", m.decorators[first].placements);
    }
}

#[test]
fn reach_shared_campaign_origins_and_masks_resolve_independently() {
    let Some(k) = kit(GameId::HaloReach) else { return };
    let m = scenario_load(&k, "levels\\firefight\\ff10_prototype\\ff10_prototype").unwrap();
    assert_eq!(m.merges.unmapped_bsp_indices, 258);
    for (kind, index, expected) in [
        (ObjectType::EffectScenery, 22, (None, 2, 2)),
        (ObjectType::SoundScenery, 139, (None, 0, 1)),
        (ObjectType::SoundScenery, 2, (Some(1), 0, 2)),
    ] {
        let p = m.placements.iter().find(|p| p.kind == kind && p.block_index == index).unwrap();
        assert!(matches!(p.source, PlacementSource::Merged(_)));
        assert_eq!((p.origin_bsp, p.manual_bsps.0, p.stored_can_attach.0), expected);
    }
    let m = scenario_load(&k, "levels\\multi\\20_sword_slayer\\20_sword_slayer").unwrap();
    let sounds: Vec<_> = m.placements.iter().filter(|p| p.kind == ObjectType::SoundScenery).collect();
    assert_eq!((sounds.len(), m.merges.unmapped_bsp_indices), (363, 7));
    assert!(sounds[356..].iter().all(|p| p.origin_bsp.is_none() && p.stored_can_attach.is_empty()));
}
