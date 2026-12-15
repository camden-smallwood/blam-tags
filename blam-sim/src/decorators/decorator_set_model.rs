//! A decorator set's placements as one model: every placement's mesh copied
//! in, a region and batch per type, for a draw with no instancing (the game
//! draws them instanced). No Ares counterpart: the game never builds one.

use crate::models::render_models::{Overflow, VertexBase, expand_preview_bounds_local};
use crate::models::models::LoadedRenderModel;
use crate::models::models::RenderModelBatch;
use crate::models::models::RenderModelMaterial;
use crate::models::render_model_markers::RenderModelPreviewRegion;
use crate::models::models::RenderModelVertex;
use super::decorator_tag_definitions::DecoratorSet;
use super::decorator_placement_reach::rotate;

/// Each type's one permutation: a type is a region of its own, so every type
/// shows at once, as a model shows a permutation of each region.
pub const PERMUTATION: &str = "default";

/// `set`'s placements as a model: a region and batch per type, drawn with the set's
/// texture (`material`). A two-sided set also draws each triangle's back,
/// facing the other way, since the preview culls by its view settings
/// rather than by material.
pub fn bake_placements(
    set: &DecoratorSet,
    material: RenderModelMaterial,
) -> LoadedRenderModel {
    let mut preview = LoadedRenderModel {
        bounds_min: [f32::INFINITY; 3],
        bounds_max: [f32::NEG_INFINITY; 3],
        materials: vec![material],
        ..Default::default()
    };
    let meshes = set.level_meshes(set.shown_level()).unwrap_or(&set.meshes);
    for (type_index, (kind, mesh)) in set.types.iter().zip(meshes).enumerate() {
        let name = type_name(type_index, &kind.mesh_name);
        preview.regions.push(RenderModelPreviewRegion {
            name: name.clone(),
            permutations: vec![PERMUTATION.to_owned()],
        });
        let index_start = preview.indices.len() as u32;
        for placement in set
            .placements
            .iter()
            .filter(|placement| placement.type_index == type_index)
        {
            let Some(base) = VertexBase::of(
                preview.vertices.len(),
                mesh.positions.len() * 2,
                Overflow::RefusesAppend,
            ) else {
                break;
            };
            let sides: &[f32] = if set.two_sided { &[1.0, -1.0] } else { &[1.0] };
            for (side, facing) in sides.iter().enumerate() {
                let first = (side * mesh.positions.len()) as u32;
                for ((position, normal), texcoord) in mesh
                    .positions
                    .iter()
                    .zip(&mesh.normals)
                    .zip(&mesh.texcoords)
                {
                    let turned = rotate(
                        placement.rotation,
                        position.map(|value| value * placement.scale),
                    );
                    let position: [f32; 3] =
                        std::array::from_fn(|axis| placement.position[axis] + turned[axis]);
                    expand_preview_bounds_local(
                        &mut preview.bounds_min,
                        &mut preview.bounds_max,
                        position,
                    );
                    preview.vertices.push(RenderModelVertex {
                        position,
                        normal: rotate(placement.rotation, *normal).map(|value| value * facing),
                        texcoord: *texcoord,
                        ..Default::default()
                    });
                }
                for triangle in mesh.indices.as_chunks::<3>().0.iter() {
                    let corners = triangle.iter().map(|&index| base.offset(first + index));
                    if *facing > 0.0 {
                        preview.indices.extend(corners);
                    } else {
                        preview.indices.extend(corners.rev());
                    }
                }
            }
        }
        let index_count = preview.indices.len() as u32 - index_start;
        if index_count > 0 {
            preview.batches.push(RenderModelBatch {
                region_name: name,
                permutation_name: PERMUTATION.to_owned(),
                material_index: 0,
                index_start,
                index_count,
                ..Default::default()
            });
        }
    }
    preview
}

/// A type as the sidebar lists it: its mesh's name, numbered, as two types
/// may draw the same mesh.
pub fn type_name(type_index: usize, mesh_name: &str) -> String {
    if mesh_name.is_empty() {
        format!("{type_index}")
    } else {
        format!("{type_index}: {mesh_name}")
    }
}

