//! The engine loads objects and decides what they carry without a renderer:
//! this crate does not depend on blam-render, so everything here runs through
//! blam-sim's own tag seam ([`Tags`](blam_sim::tag_files::Tags)).
//!
//! A Halo 3 kit object (the Master Chief biped) loads with its model and the
//! shaders of its materials; and a level's placed objects (Riverworld) are one
//! table over the same shared definitions, with the effects their attachments
//! start.
//!
//! Kit from `BLAM_TEST_H3EK` through `blam_tags::test_kits`; skips without it.

mod visibility_common;

use std::collections::BTreeSet;
use std::sync::Arc;

use blam_sim::objects::carried::carried;
use blam_sim::objects::object_definitions::ObjectDefinition;
use blam_sim::objects::object_placement::{ObjectIndex, ObjectOrigin, ObjectType};
use blam_sim::render_methods::surface_shader::surface_shader;
use blam_sim::tag_files::object_load::{ObjectLoadSettings, load_object};
use blam_tags::game::GameId;
use blam_tags_definitions::runtime::TagReference;
use visibility_common::{kit, loaded_level};

#[test]
fn a_kit_object_loads_with_its_shaders_without_a_renderer() {
    let Some(kit) = kit(GameId::Halo3) else { return };
    let tags = kit.tags();
    let chief = TagReference { group: Some(u32::from_be_bytes(*b"bipd")), path: r"objects\characters\masterchief\masterchief".to_owned() };
    let loaded = load_object(&chief, &ObjectLoadSettings { game_shaders: true, ..ObjectLoadSettings::default() }, &tags).expect("the biped loads");
    let root = loaded.objects.get(ObjectIndex(0)).expect("the opened object is the first row");
    assert_eq!((root.origin, root.kind, root.root), (ObjectOrigin::Opened, ObjectType::Biped, ObjectIndex(0)));
    let model = loaded.objects.model_of(ObjectIndex(0)).expect("the biped has a model");
    assert!(!model.nodes.is_empty(), "the biped's model has its skeleton");
    assert_eq!(root.permutations.len(), model.regions.len(), "one choice a region");
    assert!(root.permutations.iter().any(Option::is_some), "it draws something");

    // What the tag names for its hands hangs on the biped's own nodes.
    for (index, held) in loaded.objects.iter().filter(|(_, object)| matches!(object.origin, ObjectOrigin::Held { .. })) {
        assert_eq!((held.parent, held.root), (Some(ObjectIndex(0)), ObjectIndex(0)), "{index:?}");
        assert!(held.attach.is_some_and(|attach| usize::from(attach.node) < model.nodes.len()), "{index:?}: {:?}", held.attach);
    }

    // The shaders of its materials: at least one binds a map.
    let render_model = tags.tag(&model.render_model).expect("the biped's render model reads");
    let materials = render_model.root().elements("materials");
    assert!(!materials.is_empty(), "the biped's model names its materials");
    let with_maps = materials.iter().filter(|material| surface_shader(&tags, material.reference("render method")).slots().slots.iter().any(Option::is_some)).count();
    assert!(with_maps > 0, "some of the biped's render methods bind their maps");
}

#[test]
fn a_levels_objects_share_their_definitions_and_carry_their_effects_without_a_renderer() {
    let Some(kit) = kit(GameId::Halo3) else { return };
    let tags = kit.tags();
    let level = loaded_level(&tags, r"levels\multi\riverworld\riverworld", None);
    let objects = &level.objects;

    // The created objects come first, in their order, each under its own index.
    let standing: Vec<_> = level.level.objects.iter().enumerate().filter(|(_, object)| !object.gone).map(|(created, object)| (created as u32, object.placement)).collect();
    assert!(!standing.is_empty(), "the level creates objects");
    let placed: Vec<_> = objects
        .iter()
        .filter_map(|(_, object)| match object.origin {
            ObjectOrigin::Placed { created, placement } => Some((created, placement)),
            _ => None,
        })
        .collect();
    assert_eq!(placed, standing);

    // Two copies of one tag are one definition, and it is the kit's own.
    let named = |index: usize| level.level.scenario.placements.get(standing[index].1 as usize).and_then(|row| row.definition.clone());
    let distinct: BTreeSet<_> = (0..standing.len()).filter_map(named).map(|tag| (tag.group, tag.path.to_ascii_lowercase())).collect();
    let mut failed = Vec::new();
    for (index, object) in objects.iter().take(standing.len()) {
        let Some(tag) = named(index.at()) else { continue };
        let Some(definition) = objects.definition_of(index) else {
            failed.push(tag.path);
            continue;
        };
        assert_eq!(definition.kind, object.kind, "{}", tag.path);
        let shared = tags.runtime::<ObjectDefinition>(&tag, &()).expect("a definition that was read is read again");
        assert!(Arc::ptr_eq(definition, &shared), "{}: a copy of its own", tag.path);
    }
    assert!(failed.len() * 4 < standing.len(), "most definitions load: {failed:?}");
    assert!(objects.definitions.len() >= distinct.len().saturating_sub(failed.len()), "{} definitions of {}", objects.definitions.len(), distinct.len());

    // What hangs on an object is in its family; a root is its own.
    for (index, object) in objects.iter() {
        assert_eq!(object.parent.is_none(), object.root == index, "{index:?}");
        if let Some(parent) = object.parent {
            assert!(objects.family(parent).contains(&index), "{index:?} hangs on {parent:?}");
        }
    }

    let things = carried(objects, &tags);
    assert!(!things.effects.is_empty(), "some placed objects start effects");
}
