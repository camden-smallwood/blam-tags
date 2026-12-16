//! The engine loads objects and decides effects without a renderer: this
//! crate does not depend on blam-render, so everything here runs through
//! blam-sim's own host ([`SourceHost`]: the kit's files, its game's
//! simulation rules, the engine's object load) and its tag seam
//! ([`BackendTags`], [`TagLoader`]).
//!
//! A Halo 3 kit object (the Master Chief biped) loads with its model, its
//! materials described; and a level's placed objects (Riverworld) load the
//! same way, with the effects their attachments start decided.
//!
//! Kit from `BLAM_TEST_H3EK` through `blam_tags::test_kits`; skips without it.
//!
//! [`TagLoader`]: blam_sim::tag_files::tag_loader::TagLoader

use std::collections::HashSet;

use blam_sim::effects::effect_scenery::{EffectScenery, SceneryObjects};
use blam_sim::objects::object_types::object_group_tag;
use blam_sim::game::game_time::STILL_TIME;
use blam_sim::objects::object_placement::CreationOptions;
use blam_sim::render_methods::material_resolve::resolve::{DescriptionCaches, MaterialDescription, describe_material};
use blam_sim::scenario::scenario_zone_state::level_load;
use blam_sim::tag_files::BackendTags;
use blam_sim::tag_files::object_load::{ObjectHost, ObjectLoadSettings, SourceHost};
use blam_sim::tag_files::tag_reads::TagReads;
use blam_tags::game::GameId;
use blam_tags::tag_file_backends::{TagEntry, TagEntryLocation, TagSource, intern_group_name};
use blam_tags::test_kits::{definitions_root, kit_tags, kit_var, skip_missing};

/// The Halo 3 kit's tags folder and its loose-folder source, or `None`
/// (skipped) without the kit or without `path` in it.
fn halo3_kit(path: &str) -> Option<(std::path::PathBuf, TagSource)> {
    let var = kit_var(GameId::Halo3)?;
    let tags = kit_tags(var)?;
    let file = tags.join(path.replace('\\', "/"));
    if !file.exists() {
        skip_missing(var, &file);
        return None;
    }
    let source = TagSource::LooseFolder { root: tags.clone(), game: Some(GameId::Halo3), definitions_root: definitions_root() };
    Some((tags, source))
}

/// The list entry of `path` (no extension) of `group` in the loose kit at `tags`.
fn entry(tags: &std::path::Path, path: &str, group: &str) -> TagEntry {
    let group_tag = object_group_tag(GameId::Halo3, group).map_or(u32::from_be_bytes(*b"bipd"), u32::from_be_bytes);
    let key = format!("{path}.{group}");
    TagEntry {
        display_path: key.clone(),
        group_tag,
        group_name: Some(intern_group_name(group)),
        location: TagEntryLocation::LooseFile(tags.join(key.replace('\\', "/"))),
        key,
    }
}

#[test]
fn a_kit_object_loads_and_describes_its_materials_without_a_renderer() {
    let path = "objects\\characters\\masterchief\\masterchief";
    let Some((tags, source)) = halo3_kit(&format!("{path}.biped")) else { return };
    let names = blam_tags::tag_file_backends::single_tag_file_backend::game_group_names(&definitions_root(), GameId::Halo3)
        .expect("the Halo 3 definitions name their groups");
    let host = SourceHost;
    let tag = host.read_tag(&source, path, "biped", *b"bipd").expect("the biped reads");
    let loaded = host
        .load_object(&tag, &entry(&tags, path, "biped"), &names, &source, &ObjectLoadSettings::default())
        .expect("the biped loads");
    let object = loaded.object();
    assert!(!object.model.batches.is_empty(), "the biped's model has batches");
    assert!(!object.model.nodes.is_empty(), "the biped's model has its skeleton");
    assert!(!object.model.materials.is_empty(), "the biped's model names its materials");

    // Its materials described as a renderer would compile them: at least
    // one render method binds a base map.
    let loader = host.loader(&source, true);
    let mut caches = DescriptionCaches::for_source(&source);
    let mut with_slots = 0;
    for material in &object.model.materials {
        if let MaterialDescription::RenderMethod { description, .. } = describe_material(&host, &loader, &source, material, &mut caches) {
            with_slots += usize::from(description.textures.slots.iter().any(Option::is_some));
        }
    }
    assert!(with_slots > 0, "some of the biped's render methods bind their maps");
}

#[test]
fn a_levels_placed_objects_load_and_decide_their_effects_without_a_renderer() {
    let scenario = "levels\\multi\\riverworld\\riverworld";
    let Some((tags, source)) = halo3_kit(&format!("{scenario}.scenario")) else { return };
    let provider = BackendTags::kit_folder(GameId::Halo3, &tags, definitions_root());
    let level = level_load(&provider, scenario, None, &CreationOptions::default()).expect("the level loads");
    assert!(!level.objects.is_empty(), "the level creates objects");

    // Every distinct definition a created object names, loaded as the
    // object view loads it.
    let names = blam_tags::tag_file_backends::single_tag_file_backend::game_group_names(&definitions_root(), GameId::Halo3)
        .expect("the Halo 3 definitions name their groups");
    let host = SourceHost;
    let mut seen = HashSet::new();
    let (mut loaded, mut failed) = (0, Vec::new());
    for object in &level.objects {
        let Some(definition) = level.scenario.placements.get(object.placement as usize).and_then(|p| p.definition.as_ref()) else { continue };
        let group_name = blam_sim::tag_files::reference_group_name(definition);
        let Some(group) = object_group_tag(GameId::Halo3, group_name) else { continue };
        if definition.path.is_empty() || !seen.insert((definition.path.to_ascii_lowercase(), definition.group)) {
            continue;
        }
        let result = host
            .read_tag(&source, &definition.path, group_name, group)
            .map_err(|error| error.to_string())
            .and_then(|tag| host.load_object(&tag, &entry(&tags, &definition.path, group_name), &names, &source, &ObjectLoadSettings::default()));
        match result {
            Ok(_) => loaded += 1,
            Err(error) => failed.push(format!("{}.{group_name}: {error}", definition.path)),
        }
    }
    assert!(loaded > 0, "the level's object definitions load: {failed:?}");
    assert!(failed.len() * 4 < loaded, "most definitions load ({loaded} loaded): {failed:?}");

    // The effects the placed objects start at rest, decided by the engine.
    let mut effects = EffectScenery::new(&source, GameId::Halo3);
    effects.objects = SceneryObjects::Attached;
    let placed = effects.placed(&host, &level, STILL_TIME, None);
    let started = placed.iter().filter(|placed| !placed.loaded.systems.is_empty()).count();
    assert!(started > 0, "some placed objects start particle systems at rest: {:?}", effects.notes);
}
