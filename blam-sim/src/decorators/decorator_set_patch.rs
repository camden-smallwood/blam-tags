//! A decorator set opened on its own: its types stood on a patch of ground
//! by the brush's layout, baked as one model. No Ares counterpart (Sapien
//! shows a set only placed in a level); the set's reading, layout and bake
//! are the engine's (`decorator_tag_definitions`, `decorator_placement_reach`,
//! `decorator_set_model`, and Halo 2's and Halo CE's beside them).

use std::sync::Arc;

use blam_tags::TagFile;

use crate::decorators::decorator_placement_reach::{Layout, scatter};
use crate::decorators::decorator_set_model::bake_placements;
use crate::decorators::decorator_tag_definitions::{DecoratorSet, DecoratorType, read_decorator_set};
use crate::decorators::decorator_tag_definitions_halo2::read_halo_2_set;
use crate::decorators::decorators_halo2::geometry::{bake_halo_2, halo_2_type_name};
use crate::decorators::decorators_halo2::placement::scatter_halo_2;
use crate::models::models::{LoadedObject, RenderModelMaterial};
use crate::structures::detail_object_definitions_halo1::read_halo_ce_collection;
use crate::structures::detail_object_tool_handler_halo1::scatter_halo_ce;
use crate::structures::structure_detail_objects_halo1::bake_halo_ce;
use crate::tag_files::tag_loader::TagLoader;

/// The group a decorator set is drawn as its own material by: its `texture`
/// is the only one it has.
pub const DECORATOR_SET_GROUP: [u8; 4] = *b"dctr";

/// Halo CE's detail object collection, drawn as its own material by: its
/// sprite plate is the only one it has.
pub const DETAIL_OBJECT_COLLECTION_GROUP: [u8; 4] = *b"dobc";

/// Halo 2's decorator set, whose permutations draw through `shad`s of its own.
pub const HALO_2_DECORATOR_SET_GROUP: [u8; 4] = *b"DECR";

/// A `.decorator_set` at `path` (`reference` as another tag names it, which
/// its material names), laid out by `layout`.
pub fn decorator_set_object(
    tag: &TagFile,
    path: &str,
    reference: &str,
    reader: Option<&TagLoader>,
    layout: Layout,
) -> Result<LoadedObject, String> {
    let mut notes = Vec::new();
    let mut set = read_decorator_set(tag, reader, &mut notes)?;
    set.layout = layout;
    set.placements = scatter(&set, layout);
    let material = RenderModelMaterial {
        shader_path: reference.to_owned(),
        shader_group: u32::from_be_bytes(DECORATOR_SET_GROUP),
        ..Default::default()
    };
    let mut model = bake_placements(&set, material);
    if model.batches.is_empty() {
        return Err("This decorator set's types have no geometry to draw.".to_owned());
    }
    model.decorators = Some(Arc::new(set));
    let mut object = LoadedObject::new(path.to_owned(), model, Vec::new());
    object.notes = notes;
    Ok(object)
}

/// A Halo 2 `.decorator_set` at `path`, laid out by `layout`.
pub fn halo_2_decorator_set_object(
    tag: &TagFile,
    path: &str,
    reader: Option<&TagLoader>,
    layout: Layout,
) -> Result<LoadedObject, String> {
    let mut notes = Vec::new();
    let mut halo2 = read_halo_2_set(tag, reader, &mut notes)?;
    halo2.records = scatter_halo_2(&halo2, layout);
    let types = halo2
        .types()
        .map(|(class, permutation)| DecoratorType {
            mesh_name: halo_2_type_name(&halo2, class, permutation),
            placement_weight: Some(halo2.classes[class].permutations[permutation].distribution_weight),
            ..Default::default()
        })
        .collect();
    let mut model = bake_halo_2(&halo2, layout.light);
    if model.batches.is_empty() {
        return Err("This decorator set's permutations have nothing to draw.".to_owned());
    }
    model.decorators = Some(Arc::new(DecoratorSet {
        types,
        layout,
        halo2: Some(Arc::new(halo2)),
        ..Default::default()
    }));
    let mut object = LoadedObject::new(path.to_owned(), model, Vec::new());
    object.notes = notes;
    Ok(object)
}

/// A Halo CE `.detail_object_collection` at `path` (`reference` as another
/// tag names it, which its material names), laid out by `layout`.
pub fn detail_object_collection_object(
    tag: &TagFile,
    path: &str,
    reference: &str,
    reader: Option<&TagLoader>,
    layout: Layout,
) -> Result<LoadedObject, String> {
    let mut collection = read_halo_ce_collection(tag, reader)?;
    collection.instances = scatter_halo_ce(&collection, layout);
    let material = RenderModelMaterial {
        shader_path: reference.to_owned(),
        shader_group: u32::from_be_bytes(DETAIL_OBJECT_COLLECTION_GROUP),
        ..Default::default()
    };
    let types = collection
        .types
        .iter()
        .map(|kind| DecoratorType { mesh_name: kind.name.clone(), ..Default::default() })
        .collect();
    let mut model = bake_halo_ce(&collection, material);
    if model.batches.is_empty() {
        return Err("This detail object collection's types have no sprites to draw.".to_owned());
    }
    model.decorators = Some(Arc::new(DecoratorSet {
        types,
        layout,
        halo_ce: Some(Arc::new(collection)),
        ..Default::default()
    }));
    Ok(LoadedObject::new(path.to_owned(), model, Vec::new()))
}
