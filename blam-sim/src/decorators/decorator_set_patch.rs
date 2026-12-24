//! A decorator set opened on its own: its types stood on a patch of ground
//! by the brush's layout, for the game's draw as the level's bake packs them
//! ([`decorator_patch`]), for the plain one as one model. No Ares counterpart
//! (Sapien shows a set only placed in a level); the set's form, layout and
//! bakes are the engine's (`decorator_tag_definitions`,
//! `decorator_placement_reach`, `decorator_bake`, `decorator_set_model`, and
//! Halo 2's and Halo CE's beside them).

use blam_tags::TagFile;
use blam_tags::game::Game;
use blam_tags_definitions::runtime::TagReference;

use super::decorator_bake::{PlacedDecorators, PlacedSet, baked_light, decorator_patch_bake};
use super::decorator_placement_reach::{Layout, shown_placements};
use super::decorator_set_model::bake_placements;
use super::decorator_tag_definitions::DecoratorSetDefinition;
use super::decorator_tag_definitions_halo2::Halo2Set;
use super::decorators_halo2::geometry::bake_halo_2;
use super::decorators_halo2::placement::scatter_halo_2;
use crate::models::models::{LoadedObject, LoadedRenderModel, RenderModelMaterial};
use crate::structures::detail_object_definitions_halo1::HaloCeCollection;
use crate::structures::detail_object_tool_handler_halo1::scatter_halo_ce;
use crate::structures::structure_detail_objects_halo1::bake_halo_ce;
use crate::tag_files::{TagLoadError, Tags};

/// The group a decorator set is drawn as its own material by: its `texture`
/// is the only one it has.
pub const DECORATOR_SET_GROUP: [u8; 4] = *b"dctr";

/// Halo CE's detail object collection, drawn as its own material by: its
/// sprite plate is the only one it has.
pub const DETAIL_OBJECT_COLLECTION_GROUP: [u8; 4] = *b"dobc";

/// Halo 2's decorator set, whose permutations draw through `shad`s of its own.
pub const HALO_2_DECORATOR_SET_GROUP: [u8; 4] = *b"DECR";

/// The set `tag` stood by `layout`, as the level's bake packs a set's plants:
/// one BSP, one cluster. Every level of the set stays, as a level or none is
/// chosen while drawing. A set that does not read leaves a note and draws
/// nothing.
pub fn decorator_patch(tag: &TagReference, layout: Layout, tags: &Tags) -> PlacedDecorators {
    let definition = tags.noted(tags.runtime::<DecoratorSetDefinition>(tag, &()));
    let placements = definition.as_deref().map(|set| shown_placements(set, layout)).unwrap_or_default();
    let light = baked_light().map(|channel| channel * layout.light);
    decorator_patch_bake(PlacedSet { tag: Some(tag.clone()), definition }, &placements, tags.rules().decorators, light)
}

/// A `.decorator_set` at `path` (`reference` as another tag names it, which
/// its material names), laid out by `layout`: its plain model.
pub fn decorator_set_object(tag: &TagFile, path: &str, reference: &str, tags: &Tags, layout: Layout) -> Result<LoadedObject, String> {
    let plain = || {
        let set = tags.runtime::<DecoratorSetDefinition>((&DECORATOR_SET_GROUP, path), &())?;
        let level = layout.level.min(set.levels.len().saturating_sub(1));
        bake_placements(&set, &shown_placements(&set, layout), level, own_material(reference, DECORATOR_SET_GROUP), tags)
    };
    object(tag, (&DECORATOR_SET_GROUP, path), plain(), "This decorator set's types have no geometry to draw.", tags)
}

/// A Halo 2 `.decorator_set` at `path`, laid out by `layout`.
pub fn halo_2_decorator_set_object(tag: &TagFile, path: &str, tags: &Tags, layout: Layout) -> Result<LoadedObject, String> {
    let plain = tags.runtime::<Halo2Set>((&HALO_2_DECORATOR_SET_GROUP, path), &()).map(|set| {
        let records = scatter_halo_2(&set, layout);
        bake_halo_2(&Halo2Set { records, ..(*set).clone() }, layout.light)
    });
    object(tag, (&HALO_2_DECORATOR_SET_GROUP, path), plain, "This decorator set's permutations have nothing to draw.", tags)
}

/// A Halo CE `.detail_object_collection` at `path` (`reference` as another
/// tag names it, which its material names), laid out by `layout`.
pub fn detail_object_collection_object(
    tag: &TagFile,
    path: &str,
    reference: &str,
    tags: &Tags,
    layout: Layout,
) -> Result<LoadedObject, String> {
    let plain = tags.runtime::<HaloCeCollection>((&DETAIL_OBJECT_COLLECTION_GROUP, path), &()).map(|collection| {
        let instances = scatter_halo_ce(&collection, layout);
        let stood = HaloCeCollection { instances, ..(*collection).clone() };
        bake_halo_ce(&stood, own_material(reference, DETAIL_OBJECT_COLLECTION_GROUP))
    });
    object(tag, (&DETAIL_OBJECT_COLLECTION_GROUP, path), plain, "This detail object collection's types have no sprites to draw.", tags)
}

/// The material of growth that is drawn with the one texture its tag names.
fn own_material(reference: &str, group: [u8; 4]) -> RenderModelMaterial {
    RenderModelMaterial { shader_path: reference.to_owned(), shader_group: u32::from_be_bytes(group), ..Default::default() }
}

/// The object `plain` is, for the opened tag at `address`; `nothing` is said of
/// a model without a batch.
fn object(
    tag: &TagFile,
    address: (&[u8; 4], &str),
    plain: Result<LoadedRenderModel, TagLoadError>,
    nothing: &str,
    tags: &Tags,
) -> Result<LoadedObject, String> {
    let plain = plain.map_err(|error| error.to_string())?;
    if plain.batches.is_empty() {
        return Err(nothing.to_owned());
    }
    let key = tags.key(address).map_err(|error| error.to_string())?;
    let model = LoadedRenderModel { game: tags.game(), generation: Some(Game::of(tag)), ..plain };
    Ok(LoadedObject::of_mesh(&key, model))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::decorators::decorator_bake::InstancePlacement;
    use crate::decorators::decorator_placement_reach::{TypeSet, scatter};
    use crate::decorators::decorator_rules::DecoratorRules;
    use crate::decorators::decorator_tag_definitions::DecoratorType;

    #[test]
    fn an_open_set_packs_the_resolved_mesh_and_omits_missing_types() {
        let mut set = DecoratorSetDefinition::of_types(vec![DecoratorType::default(); 2]);
        set.type_meshes = vec![1, -1];
        set.instance_placements = vec![InstancePlacement { position: [0.0; 3], scale: 1.0 }; 2];
        let definition = Arc::new(set);
        let layout = Layout { count: 12, size: 0.0, ..Layout::default() };
        let plants = scatter(&definition, layout);
        let count = plants.iter().filter(|plant| plant.type_index == 0).count();
        assert!(count > 0 && count < plants.len());
        let patch = decorator_patch_bake(
            PlacedSet { tag: None, definition: Some(definition.clone()) },
            &plants,
            &DecoratorRules::HALO3,
            [1.0; 3],
        );
        assert!(Arc::ptr_eq(patch.sets[0].definition.as_ref().expect("set form"), &definition));
        assert_eq!(patch.bsps.len(), 1);
        let baked = &patch.bsps[0].sets[0];
        assert_eq!(baked.blocks.len(), 1);
        assert_eq!(baked.blocks[0].mesh_starts, [0, 0]);
        assert_eq!(baked.instances.len(), count * 16);
        let (instances, _) = baked.instances.as_chunks::<16>();
        assert!(instances.iter().all(|plant| plant[7] == 1));
    }

    /// A type hidden on the Types card is not packed with Game Shaders on:
    /// only the shown type's mesh is in the patch's instances. The control:
    /// with nothing hidden both meshes are packed.
    #[test]
    fn a_hidden_type_is_left_out_of_the_packing() {
        let mut set = DecoratorSetDefinition::of_types(vec![DecoratorType::default(); 2]);
        set.type_meshes = vec![0, 1];
        set.instance_placements = vec![InstancePlacement { position: [0.0; 3], scale: 1.0 }; 2];
        let definition = Arc::new(set);
        let layout = Layout { count: 40, size: 0.0, ..Layout::default() };
        let packed = |layout: Layout| {
            let plants = shown_placements(&definition, layout);
            let patch = decorator_patch_bake(PlacedSet { tag: None, definition: Some(definition.clone()) }, &plants, &DecoratorRules::HALO3, [1.0; 3]);
            let meshes: Vec<u8> = patch.bsps[0].sets.iter().flat_map(|set| set.instances.as_chunks::<16>().0.iter().map(|plant| plant[7])).collect();
            meshes
        };
        let all = packed(layout);
        assert!(all.contains(&0) && all.contains(&1), "control: {all:?}");
        let mut hidden = TypeSet::default();
        hidden.insert(1);
        let shown = packed(Layout { hidden, ..layout });
        assert!(!shown.is_empty() && shown.iter().all(|&mesh| mesh == 0), "{shown:?}");
        assert_eq!(shown.len(), all.iter().filter(|&&mesh| mesh == 0).count());
    }

    /// A kit set opened on its own stands its plants on the patch: blocks in
    /// one BSP, every plant packed, and no note. (Ported from Baboon
    /// `next/games/halo3/object_decorators.rs` and
    /// `next/games/halo4/object_decorators.rs`, whose GPU draw half stays with
    /// the host.)
    fn kit_set_stands_on_its_patch(game: blam_tags::game::GameId, path: &str) {
        let Some(kit) = crate::tag_files::test_kits::kit(game) else { return };
        let tags = kit.tags();
        let tag = TagReference { group: Some(u32::from_be_bytes(DECORATOR_SET_GROUP)), path: path.to_owned() };
        let patch = decorator_patch(&tag, Layout::default(), &tags);
        let notes = tags.report().notes();
        assert!(patch.sets.first().is_some_and(|set| set.definition.is_some()), "{path}: the set reads: {notes:?}");
        assert_eq!(patch.bsps.len(), 1, "{path}");
        let plants: usize = patch.bsps[0].sets.iter().map(|set| set.instances.len() / 16).sum();
        let blocks: usize = patch.bsps[0].sets.iter().map(|set| set.blocks.len()).sum();
        eprintln!("{path}: {plants} plants in {blocks} blocks, notes {notes:?}");
        assert!(plants > 0 && blocks > 0, "{path}: nothing stands: {notes:?}");
        assert!(notes.is_empty(), "{path}: {notes:?}");
    }

    #[test]
    fn a_kit_halo3_set_builds_its_object_draw() {
        kit_set_stands_on_its_patch(blam_tags::game::GameId::Halo3, "levels\\shared\\decorators\\outskirts_tall_grass\\isolation_deadgrass");
    }

    #[test]
    fn a_kit_halo4_set_builds_its_object_draw() {
        kit_set_stands_on_its_patch(
            blam_tags::game::GameId::Halo4,
            "levels\\multi\\ca_gore_valley\\decorators\\ca_longbow_juniper_bush\\ca_longbow_juniper_bush",
        );
    }
}
