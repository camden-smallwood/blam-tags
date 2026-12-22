//! A decorator set's placements as one model: every placement's mesh copied
//! in, a region and batch per type, for a draw with no instancing (the game
//! draws them instanced). No Ares counterpart: the game never builds one.

use std::collections::BTreeMap;
use std::sync::Arc;

use blam_tags::render_geometry::{GeometryMeshes, GeometryParams, GeometryPiece, RenderGeometry};

use super::decorator_placement::Placement;
use super::decorator_placement_reach::rotate;
use super::decorator_tag_definitions::DecoratorSetDefinition;
use crate::models::models::{LoadedRenderModel, RenderModelBatch, RenderModelMaterial, RenderModelVertex};
use crate::models::render_model_markers::RenderModelPreviewRegion;
use crate::models::render_models::PlainMesh;
use crate::tag_files::{TagLoadError, Tags};

/// Each type's one permutation: a type is a region of its own, so every type
/// shows at once, as a model shows a permutation of each region.
pub const PERMUTATION: &str = "default";

/// `placements` as a model, each plant the mesh its type has at `level`
/// (counted in the set's levels): a region per type, a batch for each that
/// has a plant, drawn with the set's texture (`material`). A two-sided set also
/// draws each triangle's back, facing the other way, since the preview culls
/// by its view settings rather than by material.
pub fn bake_placements(
    set: &DecoratorSetDefinition,
    placements: &[Placement],
    level: usize,
    material: RenderModelMaterial,
    tags: &Tags,
) -> Result<LoadedRenderModel, TagLoadError> {
    let model = set.levels.get(level).and_then(|level| set.level_model(level)).ok_or(TagLoadError::NoReference)?;
    // A decorator model has one mesh, a subpart for each plant.
    let params = GeometryParams { meshes: GeometryMeshes::Of(Arc::from([0u16])), node_slots: u8::MAX, unweighted_slot: false };
    let geometry = tags.runtime::<RenderGeometry>(model, &params)?;
    let piece = geometry.mesh(0).and_then(|mesh| mesh.pieces.first());

    let mut plain = PlainMesh::new(LoadedRenderModel { materials: vec![material], ..Default::default() });
    let sides: &[f32] = if set.two_sided { &[1.0, -1.0] } else { &[1.0] };
    for (type_index, kind) in set.types.iter().enumerate() {
        let name = type_name(type_index, &kind.mesh_name);
        plain.model.regions.push(RenderModelPreviewRegion { name: name.clone(), permutations: vec![PERMUTATION.to_owned()] });
        let Some(instance) = set.mesh(0, type_index).and_then(|mesh| set.instance_placements.get(mesh)) else { continue };
        let Some(subpart) = set.mesh(level, type_index) else { continue };
        let Some(mesh) = piece.and_then(|piece| SubpartMesh::of(piece, subpart)) else { continue };
        let mut plants = SubpartMesh::default();
        for placement in placements.iter().filter(|placement| placement.type_index == type_index) {
            // As the level's bake stands a plant (`decorator_bake`).
            let scale = tags.rules().decorators.scale(placement.scale, instance.scale);
            let place = rotate(placement.rotation, instance.position);
            for &facing in sides {
                plants.append(&mesh, facing < 0.0, |vertex| {
                    let turned = rotate(placement.rotation, vertex.position.map(|value| value * scale));
                    RenderModelVertex {
                        position: std::array::from_fn(|axis| placement.position[axis] + place[axis] + turned[axis]),
                        normal: rotate(placement.rotation, vertex.normal).map(|value| value * facing),
                        ..*vertex
                    }
                });
            }
        }
        let batch = RenderModelBatch { region_name: name, permutation_name: PERMUTATION.to_owned(), ..Default::default() };
        if let Some(base) = plain.push_vertices(plants.vertices.into_iter()) {
            plain.push_batch(base, plants.triangles.into_iter(), batch);
        }
    }
    Ok(plain.finish())
}

/// A piece of geometry with vertices of its own.
#[derive(Default)]
struct SubpartMesh {
    vertices: Vec<RenderModelVertex>,
    /// Each three of `vertices`.
    triangles: Vec<[u32; 3]>,
}

impl SubpartMesh {
    /// Subpart `subpart` of `piece`, with the vertices it uses. `None`: the
    /// piece has no such subpart.
    fn of(piece: &GeometryPiece, subpart: usize) -> Option<Self> {
        let subpart = piece.subparts.get(subpart)?;
        let view = piece.view();
        let mut mesh = Self::default();
        let mut places: BTreeMap<u32, u32> = BTreeMap::new();
        for triangle in 0..subpart.index_count / 3 {
            let stored = [0, 1, 2].map(|corner| piece.indices.get(subpart.index_start + triangle * 3 + corner));
            let [Some(a), Some(b), Some(c)] = stored else { break };
            if a.max(b).max(c) >= piece.vertex_count {
                continue;
            }
            let corners = [a, b, c].map(|vertex| {
                *places.entry(vertex).or_insert_with(|| {
                    mesh.vertices.push(RenderModelVertex {
                        position: view.position(vertex),
                        normal: view.normal(vertex),
                        texcoord: view.texcoord(vertex),
                        ..Default::default()
                    });
                    (mesh.vertices.len() - 1) as u32
                })
            });
            mesh.triangles.push(corners);
        }
        Some(mesh)
    }

    /// Adds `mesh`, each vertex as `placed` makes it, its triangles wound the
    /// other way if `reversed`.
    fn append(&mut self, mesh: &Self, reversed: bool, placed: impl Fn(&RenderModelVertex) -> RenderModelVertex) {
        let base = self.vertices.len() as u32;
        self.vertices.extend(mesh.vertices.iter().map(placed));
        self.triangles.extend(mesh.triangles.iter().map(|&[a, b, c]| {
            let corners = if reversed { [c, b, a] } else { [a, b, c] };
            corners.map(|corner| base + corner)
        }));
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A plant's back has the same corners the other way round, and each copy
    /// counts from its own vertices.
    #[test]
    fn a_copy_counts_from_its_own_vertices() {
        let mesh = SubpartMesh { vertices: vec![RenderModelVertex::default(); 3], triangles: vec![[0, 1, 2]] };
        let mut plants = SubpartMesh::default();
        plants.append(&mesh, false, |vertex| *vertex);
        plants.append(&mesh, true, |vertex| *vertex);
        assert_eq!(plants.vertices.len(), 6);
        assert_eq!(plants.triangles, [[0, 1, 2], [5, 4, 3]]);
    }
}
