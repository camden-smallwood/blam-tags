//! At-rest and posed vertices use the same two-sided sheet order.

use super::{ClothDefinition, ClothWorld};
use super::rules::ClothSheetBasis;

#[derive(Debug, Clone, Default)]
pub struct ClothSheet {
    pub vertices: Vec<ClothVertex>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ClothVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub tangent: [f32; 3],
}

impl ClothWorld {
    pub fn sheet(definition: &ClothDefinition) -> ClothSheet {
        let mut vertices = Vec::with_capacity(definition.places.len() * 2);
        write_sides(definition, definition.places.iter().map(|&position| ClothVertex {
            position, normal: [0.0, 1.0, 0.0], tangent: [1.0, 0.0, 0.0],
        }), &mut vertices);
        let mut uvs = definition.uvs.clone();
        uvs.extend_from_within(..);
        let count = definition.places.len() as u32;
        let mut indices = definition.indices.clone();
        // The Halo CE flag shader controls back-face culling. Submitting a
        // second set of flag triangles would double blend a two-sided shader.
        if definition.flag.is_none() {
            let (faces, _) = definition.indices.as_chunks::<3>();
            indices.extend(faces.iter().rev().flat_map(|face| {
                [face[2] + count, face[1] + count, face[0] + count]
            }));
        }
        ClothSheet { vertices, uvs, indices }
    }
}

pub(super) fn write_sides(definition: &ClothDefinition, front: impl Iterator<Item = ClothVertex>, out: &mut Vec<ClothVertex>) {
    out.clear();
    out.extend(front);
    let count = out.len();
    out.extend_from_within(..);
    let rules = definition.rules;
    for vertex in &mut out[count..] {
        vertex.normal = vertex.normal.map(|axis| axis * rules.back_normal_sign);
        if rules.sheet_basis == ClothSheetBasis::TurnsOver {
            vertex.tangent = vertex.tangent.map(|axis| -axis);
        }
    }
}
