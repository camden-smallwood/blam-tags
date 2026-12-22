//! Merging one loaded model into another: overlays into a model, BSPs into
//! a scenario, and attached objects into their parent.

use crate::models::models::LoadedRenderModel;
use crate::models::models::{ModelVariant, RenderModelBatch};
use crate::models::render_models::{Overflow, VertexBase, expand_preview_bounds_local};
use crate::objects::object_markers::MarkerFrame;
use crate::objects::object_markers::attach_point;
use crate::objects::object_markers::attach_vector;

/// Append every region of `src` into `dst`, offsetting vertex, index, and
/// material references. Regions with a name `dst` already lists are merged
/// into the existing entry.
pub fn merge_model_append(
    dst: &mut LoadedRenderModel,
    src: &LoadedRenderModel,
) {
    let Some(vertex_base) = VertexBase::of(
        dst.vertices.len(),
        src.vertices.len(),
        Overflow::RefusesAppend,
    ) else {
        return;
    };
    let Some(material_base) = material_base(dst.materials.len(), src.materials.len()) else {
        return;
    };
    dst.materials.extend(src.materials.iter().cloned());
    dst.errors.extend(src.errors.iter().cloned());
    for vertex in &src.vertices {
        expand_preview_bounds_local(&mut dst.bounds_min, &mut dst.bounds_max, vertex.position);
        dst.vertices.push(*vertex);
    }
    // The per-vertex streams stay parallel to the vertices: `src`'s own
    // where it has them (a stand-in is a whole render model, PRT and all),
    // else padding, as overlays have none.
    for stream in crate::models::render_models::vertex_streams() {
        stream.append_attached(dst, src, src.vertices.len());
    }
    for (source_index, batch) in src.batches.iter().enumerate() {
        let start = batch.index_start as usize;
        let end = start
            .saturating_add(batch.index_count as usize)
            .min(src.indices.len());
        if start >= end {
            continue;
        }
        let index_start = dst.indices.len() as u32;
        // An instance batch keeps its placement number, so the model's own
        // instance mask chooses it by position. That is how Halo 3 draws a
        // stand-in's instances: at low detail the object's instance bits are
        // computed against the main model and `submit_object_instances`
        // applies them to the lod render model's placements by index
        // (visibility_render_objects_find_geometry, halo3.dll 0x180575F70;
        // Ares visibility/visibility_render_objects.cpp:660-690). Without
        // the key the batch has no region either, so it never drew.
        if let Some(&placement) = src.instances.batches.get(&source_index) {
            dst.instances.batches.insert(dst.batches.len(), placement);
        }
        if let Some(&cull) = src.detail_culls.get(&source_index) {
            dst.detail_culls.insert(dst.batches.len(), cull);
        }
        if src.dof_depth_batches.contains(&source_index) {
            dst.dof_depth_batches.insert(dst.batches.len());
        }
        dst.indices.extend(
            src.indices[start..end]
                .iter()
                .map(|&index| vertex_base.offset(index)),
        );
        dst.batches.push(RenderModelBatch {
            region_name: batch.region_name.clone(),
            permutation_name: batch.permutation_name.clone(),
            material_index: batch.material_index.saturating_add(material_base),
            index_start,
            index_count: (end - start) as u32,
            flat_color: batch.flat_color,
            layer: batch.layer,
            outline: batch.outline,
            sort_position: batch.sort_position,
        });
    }
    // A region `dst` has keeps its own permutations: an overlay's names would
    // show as choices that hide the render geometry, and its batches fall back
    // to their first permutation when the chosen one is not theirs.
    for region in &src.regions {
        if !dst
            .regions
            .iter()
            .any(|existing| existing.name == region.name)
        {
            dst.regions.push(region.clone());
        }
    }
}

/// Where `adding` materials start when appended to `existing`, or `None`
/// when the last of them would not fit the batches' 16-bit material index:
/// a merge refuses rather than point batches at the wrong material.
fn material_base(existing: usize, adding: usize) -> Option<u16> {
    let base = u16::try_from(existing).ok()?;
    u16::try_from(existing + adding.saturating_sub(1)).ok()?;
    Some(base)
}

/// The variant an attached object is made as, which chooses its instance
/// placements once, when it joins its parent.
pub struct AttachedVariant {
    /// The variant, if its model has the one asked for (or a fallback).
    pub variant: Option<ModelVariant>,
    /// What that variant's instance group chooses of the placements.
    pub instances: u128,
    /// Halo 2: how that variant orders its regions among the transparents.
    pub region_sort_orders: crate::models::model_definitions_halo2::RegionSortOrders,
}

impl AttachedVariant {
    /// `model`'s variant `variant` (an object's choice, resolved by the
    /// caller), with what its instance group chooses of `placements`; a NONE
    /// group takes them all where `takes_all`
    /// (`LoadRules::none_instance_takes_all`).
    pub fn read(
        model: &blam_tags::TagFile,
        variant: &str,
        placements: &[String],
        takes_all: bool,
    ) -> Self {
        // Both lists keep the tag's indices, a placeholder standing in for
        // an element that will not read.
        let variants = crate::models::models::read_model_variants(model);
        let index = variants.iter().position(|found| found.name == variant);
        let instances = index
            .and_then(|index| {
                crate::models::models::read_variant_instances(model, placements, takes_all)
                    .get(index)
                    .copied()
            })
            .unwrap_or(0);
        let sort_orders = crate::models::model_definitions_halo2::region_sort_orders(model);
        Self {
            variant: index.map(|index| variants[index].clone()),
            instances,
            region_sort_orders: index.and_then(|index| sort_orders.get(index).cloned()).unwrap_or_default(),
        }
    }

    /// Each placement it shows, with the region and permutation that allow
    /// it: `model_compute_instance_bitfield_visible` (the variant's choice
    /// within the masks of the permutations it shows) over the object's
    /// own regions, each placement under the first region allowing it.
    fn shown_placements(&self, other: &LoadedRenderModel) -> Vec<Option<(String, String)>> {
        let selections = crate::models::models::selection_of(other, self.variant.as_ref());
        let mut shown = vec![None; other.instances.names.len().min(128)];
        for region in &other.regions {
            let Some(selection) = selections.get(&region.name).filter(|found| found.enabled)
            else {
                continue;
            };
            let allowed = other
                .instances
                .masks
                .get(&region.name)
                .and_then(|masks| masks.get(&selection.permutation))
                .copied()
                .unwrap_or(0)
                & self.instances;
            for (placement, owner) in shown.iter_mut().enumerate() {
                if owner.is_none() && allowed >> placement & 1 != 0 {
                    *owner = Some((region.name.clone(), selection.permutation.clone()));
                }
            }
        }
        shown
    }
}

/// Add `other` to `preview`, moved onto `parent` and owned by object `owner`.
///
/// Its instance placements are chosen here, by `variant`: the parent's
/// instance mask numbers the parent's placements, so an attached batch
/// cannot keep a placement key. A chosen placement's batches draw with the
/// region and permutation that allow it; the rest, and all of them with no
/// `variant`, are left out.
pub fn merge_attached(
    preview: &mut LoadedRenderModel,
    mut other: LoadedRenderModel,
    parent: MarkerFrame,
    child: MarkerFrame,
    owner: u8,
    name: &str,
    variant: Option<&AttachedVariant>,
) {
    let Some(vertex_base) = VertexBase::of(
        preview.vertices.len(),
        other.vertices.len(),
        Overflow::RefusesAppend,
    ) else {
        return;
    };
    let Some(material_base) = material_base(preview.materials.len(), other.materials.len()) else {
        return;
    };
    // The per-vertex streams stay parallel: the attached object's own where
    // its game keeps them per object, else none. Appended here, past the
    // refusals, so a caller cannot forget them or add them for vertices
    // that never arrive.
    for stream in crate::models::render_models::vertex_streams() {
        stream.append_attached(preview, &other, other.vertices.len());
    }
    let index_base = preview.indices.len() as u32;
    let bound = [f32::from(parent.node), 0.0, 0.0, 0.0];
    for vertex in &mut other.vertices {
        vertex.position = attach_point(&parent, &child, vertex.position);
        vertex.normal = attach_vector(&parent, &child, vertex.normal);
        vertex.tangent = attach_vector(&parent, &child, vertex.tangent);
        vertex.binormal = attach_vector(&parent, &child, vertex.binormal);
        vertex.node_indices = bound;
        vertex.node_weights = [1.0, 0.0, 0.0, 0.0];
        expand_preview_bounds_local(
            &mut preview.bounds_min,
            &mut preview.bounds_max,
            vertex.position,
        );
    }
    preview.vertices.append(&mut other.vertices);
    preview
        .indices
        .extend(other.indices.iter().map(|&index| vertex_base.offset(index)));
    for material in &mut other.materials {
        material.object = owner;
    }
    preview.materials.append(&mut other.materials);
    let label = |region: &str| format!("{name}: {region}");
    let node = usize::try_from(parent.node).unwrap_or(0);
    let shown = variant.map(|variant| variant.shown_placements(&other));
    for (index, mut batch) in std::mem::take(&mut other.batches).into_iter().enumerate() {
        if let Some(&placement) = other.instances.batches.get(&index) {
            let owner = shown
                .as_ref()
                .and_then(|shown| shown.get(placement)?.clone());
            let Some((region, permutation)) = owner else {
                continue;
            };
            batch.region_name = region;
            batch.permutation_name = permutation;
        }
        batch.index_start += index_base;
        batch.material_index = batch.material_index.saturating_add(material_base);
        // Moved and bound as its vertices are, and ordered by its own variant.
        if let Some(sort) = &mut batch.sort_position {
            sort.point = attach_point(&parent, &child, sort.point);
            sort.node = node;
            let order = variant.and_then(|variant| variant.region_sort_orders.get(&batch.region_name));
            sort.farther += order.copied().unwrap_or(0.0);
        }
        batch.region_name = label(&batch.region_name);
        preview.batches.push(batch);
    }
    for mut region in other.regions {
        region.name = label(&region.name);
        preview.regions.push(region);
    }
}

#[cfg(test)]
mod tests {
    use crate::models::models::{BatchSortPosition, RenderModelMaterial};
    use crate::models::render_model_markers::RenderModelPreviewRegion;
    use crate::models::models::RenderModelVertex;
    use super::*;

    #[test]
    fn a_merged_model_keeps_its_own_indices_materials_and_owner() {
        let mut preview = LoadedRenderModel {
            vertices: vec![RenderModelVertex::default(); 3],
            indices: vec![0, 1, 2],
            materials: vec![RenderModelMaterial::default()],
            ..Default::default()
        };
        let other = LoadedRenderModel {
            vertices: vec![RenderModelVertex::default(); 3],
            indices: vec![0, 2, 1],
            materials: vec![RenderModelMaterial::default()],
            regions: vec![RenderModelPreviewRegion {
                name: "body".to_owned(),
                permutations: Vec::new(),
            }],
            batches: vec![RenderModelBatch {
                region_name: "body".to_owned(),
                index_count: 3,
                ..Default::default()
            }],
            ..Default::default()
        };
        merge_attached(&mut preview, other, MarkerFrame::TURNED_FOR_TEST, MarkerFrame::ORIGIN, 1, "gun", None);
        assert_eq!(preview.indices, [0, 1, 2, 3, 5, 4]);
        let batch = &preview.batches[0];
        assert_eq!((batch.index_start, batch.material_index), (3, 1));
        assert_eq!(batch.region_name, "gun: body");
        assert_eq!(preview.regions[0].name, "gun: body");
        assert_eq!(preview.materials[1].object, 1);
        assert_eq!(preview.vertices[3].node_indices[0], 3.0);
        assert_eq!(preview.vertices[3].node_weights, [1.0, 0.0, 0.0, 0.0]);
    }

    /// An attached object's parts sort where its marker puts it, on the node
    /// that carries it, in the order its own variant gives its regions.
    #[test]
    fn an_attached_parts_sort_point_moves_to_its_parent() {
        let sort = |farther| Some(BatchSortPosition { point: [1.0, 0.0, 0.0], node: 7, farther });
        let batch = |region: &str| RenderModelBatch { region_name: region.to_owned(), sort_position: sort(0.1), ..Default::default() };
        let other = LoadedRenderModel { batches: vec![batch("body"), batch("glass")], ..Default::default() };
        let chosen = AttachedVariant {
            variant: None,
            instances: 0,
            region_sort_orders: [("glass".to_owned(), 0.5)].into(),
        };
        let mut preview = LoadedRenderModel::default();
        merge_attached(&mut preview, other, MarkerFrame::TURNED_FOR_TEST, MarkerFrame::ORIGIN, 1, "gun", Some(&chosen));
        let sorts: Vec<_> = preview.batches.iter().map(|batch| batch.sort_position).collect();
        let at = |farther| Some(BatchSortPosition { point: [2.0, 1.0, 0.0], node: 3, farther });
        assert_eq!(sorts, [at(0.1), at(0.1 + 0.5)]);
    }
}
