//! Split scenarios: the layer owner selects a file; the local BSP table
//! remaps fields inside it. Fixtures are in memory, including the bad refs;
//! the kits (`BLAM_TEST_*`) add the levels that have such files.

mod visibility_common;

use blam_sim::decorators::decorator_bake::decorators_bake;
use blam_sim::game::game_rules::GameRules;
use blam_sim::objects::object_placement::ObjectType;
use blam_sim::scenario::scenario::{PlacementSource, ScenarioModel};
use blam_sim::scenario::scenario_layers::{Category, LayerKind, ScenarioLayers};
use blam_sim::scenario::scenario_subjects::SubjectBlockId;
use blam_sim::scenario::scenario_zone_sets::BspSelection;
use blam_sim::sky_atm::atmosphere_fog_halo4::halo4_atmosphere_load;
use blam_sim::sound::sound_environment_definitions::EnvironmentPlan;
use blam_sim::structures::structure_cluster_palettes::{ClusterPaletteEntry, ClusterPaletteKind, ClusterPaletteTable, cluster_palettes};
use blam_tags::game::GameId;
use blam_tags::math::{RealPoint3d, RealVector3d};
use blam_tags::test_kits::definitions_root;
use blam_tags::{TagFieldData, TagFile, TagReferenceData};
use visibility_common::{Documents, kit, level};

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

fn load(documents: &Documents) -> ScenarioModel {
    ScenarioModel::load(&documents.kit.tags(), "map").unwrap()
}

/// The names of the tags laid over the scenario, in merge order.
fn layers(m: &ScenarioModel) -> Vec<&str> {
    m.layers.iter().skip(1).map(|layer| layer.key.name.as_str()).collect()
}

/// The tag an element of `category` without a BSP belongs to.
fn owner(m: &ScenarioModel, category: Category) -> &str {
    m.owner(category, None, PlacementSource::Scenario).key.name.as_str()
}

#[test]
fn halo4_lighting_references_are_the_first_supplying_layers() {
    for game in [GameId::Halo4, GameId::Halo2Amp] {
        let settings = |field: &str, group: [u8; 4], named: [Option<&str>; 3]| {
            let [mut root, first, second] = named.map(|name| {
                let mut tag = empty(game, "scenario");
                if let Some(name) = name {
                    reference(&mut tag, field, group, name);
                }
                tag
            });
            for child in ["first", "second"] {
                let i = add(&mut root, "child scenarios");
                reference(&mut root, &format!("child scenarios[{i}]/tag"), *b"scnr", child);
            }
            let documents = Documents::alone(game);
            documents.open(*b"scnr", "map", root);
            documents.open(*b"scnr", "first", first);
            documents.open(*b"scnr", "second", second);
            load(&documents).settings
        };
        for (named, expected) in [([None, Some("a"), Some("b")], "a"), ([None, None, Some("b")], "b"), ([Some("top"), Some("a"), None], "top")] {
            let globals = settings("atmosphere globals", *b"atgf", named);
            assert_eq!(globals.atmosphere_globals.as_ref().map(|tag| tag.path.as_str()), Some(expected), "{game:?} {named:?}");
            let camera = settings("camera effects", *b"cfxs", named);
            assert_eq!(camera.camera_effects.as_ref().map(|tag| tag.path.as_str()), Some(expected), "{game:?} {named:?}");
        }
    }
}

#[test]
fn fog_volumes_from_two_children_use_their_own_palette_and_finished_bounds() {
    for game in [GameId::Halo4, GameId::Halo2Amp] {
        let documents = Documents::alone(game);
        let mut root = empty(game, "scenario");
        add(&mut root, "atmosphere");
        reference(&mut root, "atmosphere[0]/atmosphere", *b"fogg", "root-fog");
        for (child, x) in [("first", 10.0), ("second", 20.0)] {
            let i = add(&mut root, "child scenarios");
            reference(&mut root, &format!("child scenarios[{i}]/tag"), *b"scnr", child);

            let mut layer = empty(game, "scenario");
            add(&mut layer, "atmosphere");
            reference(&mut layer, "atmosphere[0]/atmosphere", *b"fogg", child);
            add(&mut layer, "atmosphere dumplings");
            set(&mut layer, "atmosphere dumplings[0]/atmosphere", TagFieldData::ShortBlockIndex(0));
            let dumpling = "atmosphere dumplings[0]/dumpling";
            set(&mut layer, &format!("{dumpling}/height"), TagFieldData::Real(3.0));
            set(&mut layer, &format!("{dumpling}/sink"), TagFieldData::Real(2.0));
            let points = format!("{dumpling}/outer points");
            for (dx, dy) in [(-1.0, -2.0), (1.0, -2.0), (1.0, 2.0), (-1.0, 2.0)] {
                let i = add(&mut layer, &points);
                let position = RealPoint3d { x: x + dx, y: dy, z: 4.0 };
                set(&mut layer, &format!("{points}[{i}]/position"), TagFieldData::RealPoint3d(position));
            }
            documents.open(*b"scnr", child, layer);
        }
        documents.open(*b"scnr", "map", root);
        let tags = documents.kit.tags();
        let level = level(&tags, "map", None);
        let atmosphere = halo4_atmosphere_load(&tags, &level);
        let palette = &level.scenario.cluster_palettes.atmosphere;
        assert_eq!(atmosphere.dumplings.len(), 2, "{game:?}");
        for (volume, (row, path, x)) in atmosphere.dumplings.iter().zip([(1, "first", 10.0), (2, "second", 20.0)]) {
            assert_eq!(volume.entry, Some(row), "{game:?}: {path}");
            assert_eq!(palette[usize::from(row)].tag.as_ref().map(|tag| tag.path.as_str()), Some(path));
            // Halo 4 0x14051C690, H2A 0x14051A820: mean of the outer points,
            // and height squared plus the furthest point's squared xy distance.
            assert_eq!(volume.center, RealPoint3d { x, y: 0.0, z: 4.0 });
            assert_eq!(volume.trivial_cull_radius_squared, 14.0);
        }
    }
}

/// A child's `structure bsps` stand behind the scenario's, a BSP listed again
/// too (`ff154_hillside_e9_m3`), and its placements' BSP numbers go with them.
/// A child that lists none counts the scenario's.
#[test]
fn a_childs_bsps_are_appended_and_its_numbers_follow() {
    for game in [GameId::Halo4, GameId::Halo2Amp] {
        let mut root = empty(game, "scenario");
        let documents = Documents::alone(game);
        for name in ["one", "two"] {
            bsp(&mut root, "structure bsps", name);
        }
        for (child, own) in [("plain", None), ("first", Some("one")), ("second", Some("three"))] {
            let i = add(&mut root, "child scenarios");
            reference(&mut root, &format!("child scenarios[{i}]/tag"), *b"scnr", child);
            let mut tag = empty(game, "scenario");
            if let Some(own) = own {
                bsp(&mut tag, "structure bsps", own);
            }
            add(&mut tag, "scenery");
            set(&mut tag, "scenery[0]/object data/object id/origin bsp index", TagFieldData::ShortBlockIndex(0));
            documents.open(*b"scnr", child, tag);
        }
        documents.open(*b"scnr", "map", root);
        let model = load(&documents);
        let bsps: Vec<_> = model.bsps.iter().filter_map(|bsp| bsp.structure.as_ref()).map(|tag| tag.path.as_str()).collect();
        assert_eq!(bsps, ["one", "two", "one", "three"], "{game:?}");
        let origins: Vec<_> = model.placements.living().map(|(_, placement)| placement.origin_bsp).collect();
        assert_eq!(origins, [Some(0), Some(2), Some(3)], "{game:?}");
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
    let documents = Documents::alone(game);
    documents.open(*b"scnr", "map", root);
    documents.open(*b"*cen", "objects", tag);
    let m = load(&documents);
    assert_eq!(m.placements.living_count(), 1);
    assert_eq!(m.placements[0].source, PlacementSource::Merged(0));
    assert_eq!(m.placements[0].unique_id, 73);
    m
}

fn fields(m: &ScenarioModel) -> (Option<u8>, u32, u32) {
    let p = &m.placements[0];
    (p.origin_bsp, p.manual_bsps.0, p.stored_can_attach.0)
}

#[test]
fn only_reach_keeps_stored_bsp_fields_for_an_empty_palette_and_nonempty_root() {
    for game in [GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach] {
        let mut tag = scenery(game, 73);
        let populated = load_scenery(game, &["a", "b"], tag.clone());
        let expected = if game == GameId::HaloReach { (Some(1), 2, 3) } else { (None, 0, 0) };
        assert_eq!(fields(&populated), expected, "{game:?}");
        assert_eq!(fields(&load_scenery(game, &[], tag.clone())), (None, 0, 0), "{game:?}");
        bsp(&mut tag, "structure references", "b");
        assert_eq!(fields(&load_scenery(game, &[], tag.clone())), (None, 0, 0), "{game:?}");
        // Local bit 0 survives; origin and bit 1 are past the local table.
        let attach = if game == GameId::Halo2 { 0 } else { 2 };
        assert_eq!(fields(&load_scenery(game, &["a", "b"], tag)), (None, 0, attach), "{game:?}");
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
        assert_eq!(fields(&load_scenery(game, &root, tag.clone())), (Some(0), 1, attach), "{game:?}");
        reference(&mut tag, "structure references[1]/structure bsp", *b"scnr", "a\\west");
        assert_eq!(fields(&load_scenery(game, &root, tag)), (None, 0, 0), "{game:?}");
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
        let mut named = |path: &str| {
            reference(&mut root, &slot, *b"*cen", path);
            let documents = Documents::alone(game);
            documents.open(*b"scnr", "map", root.clone());
            documents.open(*b"*cen", path, scenery(game, 73));
            load(&documents)
        };
        let old = named("layers\\old");
        let new = named("layers\\new");
        assert_eq!(old.placements.living_count(), 1);
        assert_eq!(new.placements.living_count(), 1);
        assert!(old.placements[0].same_content(&new.placements[0]), "{game:?}");
        assert_eq!(old.placements[0].source, new.placements[0].source);
        assert_eq!((owner(&old, Category::Scenery), owner(&new, Category::Scenery)), ("layers\\old", "layers\\new"), "{game:?}");
        // The kinds of that resource alone: the scenario keeps the others.
        assert_eq!(owner(&new, Category::Bipeds), "map", "{game:?}");
    }
}

#[test]
fn layer_owner_selects_the_last_loaded_tag_per_bsp_before_index_remapping() {
    for game in GEN3 {
        // The scenario's own scenery stands beside the layers while no primary
        // is named; one that is named owns the kind, whether it loads or not.
        for (primary, own, first) in [(None, "map", vec![9]), (Some("primary"), "primary", vec![10]), (Some("missing-primary"), "map", vec![])] {
            let mut root = scenario(game, &["map\\a", "map\\b", "map\\c"]);
            add(&mut root, "scenery");
            set(&mut root, "scenery[0]/object data/object id/unique id", TagFieldData::LongInteger(9));
            if let Some(primary) = primary {
                reference(&mut root, &format!("{SPLIT}[0]/scenery resource"), *b"*cen", primary);
            }
            let documents = Documents::alone(game);
            documents.open(*b"*cen", "primary", scenery(game, 10));
            for (path, owner, id) in [("last", "map\\c", 11), ("old", "map\\a", 12), ("outside", "other\\b", 13), ("winner", "MAP\\A", 14)] {
                layer(&mut root, "scenery", *b"*cen", path);
                let mut tag = scenery(game, id);
                reference(&mut tag, "layer identifier/bsp layer reference", *b"sbsp", owner);
                bsp(&mut tag, "structure references", "map\\c");
                bsp(&mut tag, "structure references", "map\\b");
                documents.open(*b"*cen", path, tag);
            }
            layer(&mut root, "scenery", *b"*cen", "missing-layer");
            documents.open(*b"scnr", "map", root);
            let what = format!("{game:?}, primary {primary:?}");

            let tags = documents.kit.tags();
            let m = ScenarioModel::load(&tags, "map").unwrap();
            let ids = |m: &ScenarioModel| m.placements.living().map(|(_, p)| p.unique_id as i32).collect::<Vec<_>>();
            if primary == Some("missing-primary") {
                assert_eq!((ids(&m), layers(&m)), (first, vec![]), "{what}: the kind has no owner");
                assert!(tags.report().notes().iter().any(|note| note.contains("missing-primary")), "{what}");
                continue;
            }
            assert!(tags.report().notes().iter().any(|note| note.contains("missing-layer")), "{what}");
            let before = usize::from(primary.is_some());
            assert_eq!(layers(&m)[before..], ["winner", "last"], "{what}");
            let kinds: Vec<LayerKind> = m.layers.iter().skip(1 + before).map(|layer| layer.kind).collect();
            assert_eq!(kinds, [LayerKind::BspLayer(0), LayerKind::BspLayer(2)], "{what}");
            assert_eq!(ids(&m), [first[0], 14, 11], "{what}");
            assert_eq!(owner(&m, Category::Scenery), own, "{what}");
            assert_eq!(m.owner(Category::Scenery, Some(2), PlacementSource::Scenario).key.name.as_str(), "last", "{what}");
            for (i, (_, row)) in m.placements.living().skip(1).enumerate() {
                assert_eq!((row.block_index, row.source), (0, PlacementSource::Merged((before + i) as u16)), "{what}");
                assert_eq!((row.origin_bsp, row.manual_bsps.0, row.stored_can_attach.0), (Some(1), 2, 6), "{what}");
            }
            assert_eq!(m.subjects.count(SubjectBlockId::Object(ObjectType::Scenery)), 3, "{what}");

            let mut moved = documents.now(&documents.key(*b"*cen", "winner"));
            reference(&mut moved, "layer identifier/bsp layer reference", *b"sbsp", "other\\a");
            documents.open(*b"*cen", "winner", moved);
            let next = load(&documents);
            assert_eq!(layers(&next)[before..], ["old", "last"], "{what}");
            assert_eq!(ids(&next), [first[0], 12, 11], "{what}");
        }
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
        let mut wrong = empty(game, "scenario_bipeds_resource");
        add(&mut wrong, "bipeds");
        let mut valid = scenery(game, 17);
        for tag in [&mut wrong, &mut valid] {
            reference(tag, "layer identifier/bsp layer reference", *b"sbsp", "map\\a");
        }
        let documents = Documents::alone(game);
        documents.open(*b"scnr", "map", root);
        documents.open(*b"*ipd", "wrong-primary", wrong.clone());
        documents.open(*b"*ipd", "wrong-layer", wrong);
        documents.open(*b"*cen", "valid", valid);
        let tags = documents.kit.tags();
        let m = ScenarioModel::load(&tags, "map").unwrap();
        assert_eq!(layers(&m), ["valid"]);
        let notes = tags.report().notes();
        for refused in ["wrong-primary", "wrong-layer"] {
            assert!(notes.iter().any(|note| note.contains(refused) && note.contains(SCENERY)), "{game:?}: {notes:?}");
        }
        assert_eq!(m.placements.living_count(), 3);
        assert_eq!(m.placements.living().filter(|(_, p)| p.source == PlacementSource::Scenario).count(), 2);
        assert!(m.placements.living().any(|(_, p)| p.unique_id == 17 && p.source == PlacementSource::Merged(0)));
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

/// The merged sets: tag, plants, and where the element lies.
fn sets(m: &ScenarioModel) -> Vec<(String, usize, PlacementSource, u16)> {
    m.decorators.iter().map(|set| (set.set.as_ref().map_or(String::new(), |tag| tag.path.clone()), set.count, set.source, set.block_index)).collect()
}

/// A layer of one BSP plants into the sets of the primary, or of the scenario
/// where no primary is named, by the set's tag and not by its place; a set only
/// the layer names is left out. The first `decorators` element gives the
/// transform of all plants.
#[test]
fn decorator_layers_use_existing_sets_and_the_primary_or_inline_transform() {
    for game in GEN3 {
        let mut root = scenario(game, &["map\\a"]);
        container(&mut root, 1.0);
        decorator(&mut root, "inline", 10.0);
        decorator(&mut root, "both", 12.0);
        layer(&mut root, "decorator", *b"dc*s", "layer");
        let mut tag = empty(game, DECORATORS);
        reference(&mut tag, "layer identifier/bsp layer reference", *b"sbsp", "map\\a");
        container(&mut tag, 99.0);
        decorator(&mut tag, "extra", 100.0);
        decorator(&mut tag, "BOTH", 13.0);
        decorator(&mut tag, "INLINE", 11.0);
        decorator(&mut tag, "primary", 21.0);
        let documents = Documents::alone(game);
        documents.open(*b"dc*s", "layer", tag.clone());
        documents.open(*b"scnr", "map", root.clone());

        let own = PlacementSource::Scenario;
        assert_eq!(sets(&load(&documents)), [("inline".to_owned(), 2, own, 0), ("both".to_owned(), 2, own, 1)], "{game:?}");

        // The layer's set of another name plants elsewhere at the next load.
        reference(&mut tag, "decorators[0]/sets[1]/decorator set", *b"dctr", "inline");
        documents.open(*b"dc*s", "layer", tag);
        assert_eq!(sets(&load(&documents)), [("inline".to_owned(), 3, own, 0), ("both".to_owned(), 1, own, 1)], "{game:?}");

        reference(&mut root, &format!("{SPLIT}[0]/decorator resource"), *b"dc*s", "base");
        documents.open(*b"scnr", "map", root);
        let mut base = empty(game, DECORATORS);
        container(&mut base, 2.0);
        decorator(&mut base, "primary", 20.0);
        documents.open(*b"dc*s", "base", base);
        let m = load(&documents);
        assert_eq!(sets(&m), [("primary".to_owned(), 2, PlacementSource::Merged(0), 0)], "{game:?}");
        assert_eq!(owner(&m, Category::Decorators), "base");
        let opened = ScenarioLayers::open(&documents.kit.tags(), "map").unwrap();
        let offsets: Vec<f32> =
            opened.sources(Category::Decorators).map(|layer| layer.tag.root().descend("decorators[0]").unwrap().read_vec3("global offset").i).collect();
        assert_eq!(offsets, [2.0, 99.0], "{game:?}: the primary comes first, the scenario's own is stale");
        // Nothing selects one plant among hundreds of thousands.
        assert_eq!(m.subjects.count(SubjectBlockId::DecoratorPlacement), 0);

        documents.open(*b"dc*s", "base", empty(game, DECORATORS));
        assert!(load(&documents).decorators.is_empty(), "a loaded empty primary clears the inline sets");
    }
}

/// The resource these two maps name for their decorators is in no kit. The
/// scenario's own sets are a stale copy then, which nothing reads.
#[test]
fn salvation_and_snowbound_name_absent_decorator_primaries() {
    for game in GEN3 {
        let Some(kit) = kit(game) else { continue };
        for name in ["salvation", "snowbound"] {
            let path = format!("levels\\multi\\{name}\\{name}");
            let primary = format!("levels\\multi\\{name}\\resources\\{name}");
            let tags = kit.tags();
            let root = tags.raw((b"scnr", path.as_str())).unwrap().tag;
            let slot = root.root().descend(&format!("{SPLIT}[0]")).unwrap();
            assert_eq!(slot.read_tag_ref_with_group("decorator resource"), Some((u32::from_be_bytes(*b"dc*s"), primary.clone())));
            assert!(tags.raw((b"dc*s", primary.as_str())).is_err(), "expected the stock {game:?} files: {primary}");
            let m = ScenarioModel::load(&tags, &path).unwrap();
            assert!(tags.report().notes().iter().any(|note| note.contains(&primary)));
            assert!(m.decorators.is_empty());
            assert!(!m.layers.iter().any(|layer| layer.categories.contains(&Category::Decorators)), "{path}: no tag gives decorators");
            eprintln!("{game:?} {path}: missing {primary}.{DECORATORS}");
        }
    }
}

/// `h100_for_shared` takes h100's resources, whose BSPs it does not have: the
/// layers of those BSPs are left out, and an origin among them is no BSP.
#[test]
fn odst_shared_cache_excludes_atlas_layers_but_keeps_the_primary() {
    let Some(kit) = kit(GameId::Halo3Odst) else { return };
    for (path, expected, bsp_layers, origin) in [
        ("levels\\shared\\cache\\h100_for_shared", 892, 0, None),
        ("levels\\atlas\\h100\\h100", 270_504, 11, Some(3)),
    ] {
        let m = ScenarioModel::load(&kit.tags(), path).unwrap();
        let decorators: usize = m.decorators.iter().map(|set| set.count).sum();
        let kinds: Vec<LayerKind> = m.layers.iter().filter(|layer| layer.categories.contains(&Category::Decorators)).map(|layer| layer.kind).collect();
        eprintln!("{path}: {decorators} decorators of {kinds:?}");
        assert_eq!(decorators, expected);
        assert_eq!(kinds.iter().filter(|kind| **kind == LayerKind::Resource).count(), 1);
        assert_eq!(kinds.iter().filter(|kind| matches!(kind, LayerKind::BspLayer(_))).count(), bsp_layers);
        assert_eq!(kinds.len(), 1 + bsp_layers);
        let sound = m.placements.living().map(|(_, p)| p).find(|p| p.kind == ObjectType::SoundScenery && p.block_index == 0).unwrap();
        assert_eq!(sound.origin_bsp, origin);
    }
}

#[test]
fn odst_rebound_cluster_rows_cannot_sample_atlas_centroids_in_the_shared_cache() {
    let Some(kit) = kit(GameId::Halo3Odst) else { return };
    let mut primary = None;
    for (path, cache) in [("levels\\atlas\\h100\\h100", false), ("levels\\shared\\cache\\h100_for_shared", true)] {
        let tags = kit.tags();
        let level = level(&tags, path, Some(BspSelection::SingleBsp(2)));
        let m = &level.scenario;
        let source = owner(m, Category::ClusterData).to_owned();
        assert_eq!(primary.get_or_insert_with(|| source.clone()), &source);
        let data = &m.cluster_data[2];
        let bsp = &level.bsp(2).unwrap().structure;
        let built = cluster_palettes(m, 2, &bsp.parts.palettes);
        let table = ClusterPaletteTable::of(&level);
        let rows = table.bsps.iter().find(|b| b.bsp == 2).unwrap();
        let audio = EnvironmentPlan::read(&level, &tags, None);
        let labels = &audio.clusters.iter().find(|(i, _)| *i == 2).unwrap().1;
        let painted = rows.clusters.iter().filter(|row| row.iter().any(Option::is_some)).count();
        let selected = labels.iter().filter(|&&(a, b)| a.is_some() || b.is_some()).count();
        eprintln!("{path}: BSP 2 {:?}, checksum {} vs {}, {} centroids, {} clusters, {painted} painted, {selected} acoustic labels",
            data.bsp.as_ref().map(|r| &r.path), data.bsp_checksum, bsp.import_checksum, data.centroids.len(), built.clusters.len());
        assert_eq!(m.cluster_data.len(), m.bsps.len());
        assert!(m.cluster_data.iter().zip(m.bsps.iter()).all(|(d, b)| d.bsp == b.structure));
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
        let documents = Documents::alone(game);
        documents.open(*b"scnr", "map", root);
        let m = load(&documents);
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
        let documents = Documents::alone(game);
        documents.open(*b"scnr", "map", root);
        let m = load(&documents);
        let rows = m.cluster_data.iter().map(|d| (d.bsp_checksum, d.centroids.len())).collect::<Vec<_>>();
        assert_eq!(rows, [(1, 1), (4, 0), (3, 1), (0, 0), (2, 1)], "{game:?}");
        assert!(m.cluster_data.iter().zip(m.bsps.iter()).all(|(d, b)| d.bsp == b.structure));
        assert_eq!(m.cluster_data[3].default_acoustic_palette, None);
    }
}

#[test]
fn the_default_acoustic_palette_survives_a_rebind_and_reaches_the_listener() {
    for (game, bsp_path) in [
        (GameId::HaloReach, "levels\\multi\\forge_halo\\forge_halo"),
        (GameId::Halo4, "levels\\firefight\\ff92_valhalla\\ff92_valhalla_bsp01"),
        (GameId::Halo2Amp, "levels\\sway\\ca_zanzibar\\ca_zanzibar_bsp01"),
    ] {
        let Some(documents) = Documents::over_kit(game) else { continue };
        let mut root = empty(game, "scenario");
        bsp(&mut root, "structure bsps", bsp_path);
        add(&mut root, "acoustics palette");
        add(&mut root, "acoustics palette");
        add(&mut root, "scenario cluster data");
        reference(&mut root, "scenario cluster data[0]/bsp", *b"sbsp", "different");
        set(&mut root, "scenario cluster data[0]/default acoustic palette", TagFieldData::LongBlockIndex(1));
        add(&mut root, "scenario cluster data[0]/cluster centroids");
        documents.open(*b"scnr", "map", root);
        let tags = documents.kit.tags();
        let level = level(&tags, "map", None);
        let bsp = level.bsps.first().expect("the real BSP is loaded");
        let built = cluster_palettes(&level.scenario, bsp.index, &bsp.structure.parts.palettes);
        let table = ClusterPaletteTable::of(&level);
        let sound = EnvironmentPlan::read(&level, &tags, None);
        assert!(built.stale && !built.clusters.is_empty());
        assert_eq!(built.clusters, vec![ClusterPaletteEntry { acoustics: Some(1), ..Default::default() }; bsp.structure.clusters.len()]);
        assert!(table.clusters().all(|(_, row)| row[ClusterPaletteKind::Acoustics.slot()] == Some(1)));
        assert_eq!(sound.clusters[0].1, vec![(Some(1), Some(1)); built.clusters.len()], "{game:?}");
    }
}

#[test]
fn odst_plants_stand_under_the_sets_the_model_lists() {
    let Some(kit) = kit(GameId::Halo3Odst) else { return };
    let rules = GameRules::of(Some(GameId::Halo3Odst)).decorators;
    for (path, sets, plants) in [
        ("levels\\shared\\cache\\h100_for_shared", 46, 892),
        ("levels\\atlas\\h100\\h100", 46, 270_504),
        ("levels\\atlas\\sc100\\sc100", 51, 27_900),
        ("levels\\atlas\\sc120\\sc120", 46, 101_230),
    ] {
        let tags = kit.tags();
        let level = level(&tags, path, None);
        let model = &level.scenario.decorators;
        assert_eq!((model.len(), model.iter().map(|set| set.count).sum::<usize>()), (sets, plants), "{path}");
        let placed = decorators_bake(&level, rules, None, &tags, 4).unwrap();
        assert_eq!(placed.sets.len(), sets, "{path}");
        assert!(placed.sets.iter().zip(model.iter()).all(|(set, entry)| set.tag == entry.set && set.definition.is_some()), "{path}");
        let mut standing = vec![0; sets];
        for set in placed.bsps.iter().flat_map(|bsp| &bsp.sets) {
            standing[usize::from(set.set)] += set.instances.len() / 16;
        }
        assert!(standing.iter().zip(model.iter()).all(|(&standing, entry)| standing <= entry.count), "{path}: a set holds more plants than its placements");
        eprintln!("{path}: {} of {plants} plants stand in the BSPs on show", standing.iter().sum::<usize>());
    }
}

#[test]
fn odst_duplicate_primary_sets_append_to_the_first_matching_slot() {
    let Some(kit) = kit(GameId::Halo3Odst) else { return };
    for (map, first, second, counts) in [("020_base", 20, 27, [4, 135]), ("030_outskirts", 9, 14, [2635, 478])] {
        let tags = kit.tags();
        let m = ScenarioModel::load(&tags, &format!("levels\\solo\\{map}\\{map}")).unwrap();
        let base = tags.raw(&m.owner(Category::Decorators, None, PlacementSource::Scenario).key).unwrap().tag;
        let sets = base.root().field_path("decorators[0]/sets").unwrap().as_block().unwrap();
        let rows = [first, second].map(|i| sets.element(i).unwrap());
        let key = rows[0].read_tag_ref_with_group("decorator set").unwrap();
        assert_eq!(rows[1].read_tag_ref_with_group("decorator set").unwrap(), key);
        assert_eq!(rows.map(|s| s.field("placements").unwrap().as_block().unwrap().len()), counts);
        assert_eq!(m.decorators.len() + 1, sets.len());
        assert_eq!(m.decorators[first].count, counts.iter().sum::<usize>());
        assert_eq!(m.decorators[first].set.as_ref().unwrap().path, key.1);
        eprintln!("{map}: {first} and {second} -> {first}, {} rows", m.decorators[first].count);
    }
}

#[test]
fn reach_shared_campaign_origins_and_masks_resolve_independently() {
    let Some(kit) = kit(GameId::HaloReach) else { return };
    let m = ScenarioModel::load(&kit.tags(), "levels\\firefight\\ff10_prototype\\ff10_prototype").unwrap();
    for (kind, index, expected) in [
        (ObjectType::EffectScenery, 22, (None, 2, 2)),
        (ObjectType::SoundScenery, 139, (None, 0, 1)),
        (ObjectType::SoundScenery, 2, (Some(1), 0, 2)),
    ] {
        let p = m.placements.living().map(|(_, p)| p).find(|p| p.kind == kind && p.block_index == index).unwrap();
        assert!(matches!(p.source, PlacementSource::Merged(_)));
        assert_eq!((p.origin_bsp, p.manual_bsps.0, p.stored_can_attach.0), expected);
    }
    let m = ScenarioModel::load(&kit.tags(), "levels\\multi\\20_sword_slayer\\20_sword_slayer").unwrap();
    let sounds: Vec<_> = m.placements.living().map(|(_, p)| p).filter(|p| p.kind == ObjectType::SoundScenery).collect();
    assert_eq!(sounds.len(), 363);
    assert!(sounds[356..].iter().all(|p| p.origin_bsp.is_none() && p.stored_can_attach.is_empty()));
}
