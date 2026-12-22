//! A CE cluster can contain thousands of separately drawn material ranges.
//! Test the triangles of each opaque range once for the view, then reuse
//! that decision across the lightmap, diffuse, reflection and fog passes.

use blam_sim::render::render_view::{DepthConvention, Mat4, View, mat_vec};
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;

use super::{DIFFUSE, FOG, LIGHTMAP, MIRROR, REFLECTION, REFLECTION_MASK, STRUCTURE_STRIDE, record_position};
use crate::render::render_mesh::{MeshDesc, MeshId, PartKind};
use crate::render::render_scene::Scene;
use crate::render::render_lights_halo1::{LIGHT_DIFFUSE, specular::LIGHT_SPECULAR};
use crate::render_methods::render_method_submit::EntryName;

pub(crate) fn opaque(entry: EntryName) -> bool {
    matches!(entry, LIGHTMAP | DIFFUSE | REFLECTION_MASK | REFLECTION | MIRROR | FOG)
}

#[derive(Default)]
pub(crate) struct PartClip {
    matrix: Option<Mat4>,
    meshes: Vec<Option<Vec<bool>>>,
    codes: std::collections::HashMap<*const u8, Vec<Option<u8>>>,
}

impl PartClip {
    pub(crate) fn for_stage(&mut self, entry: EntryName, view: &View, scene: &Scene) -> Option<&mut Self> {
        if !(opaque(entry) || matches!(entry, LIGHT_DIFFUSE | LIGHT_SPECULAR))
            || view.depth != DepthConvention::Direct || crate::render::render::frame_caches_off("ce_parts") {
            return None;
        }
        let matrix = view.view_projection();
        if self.matrix != Some(matrix) {
            self.matrix = Some(matrix);
            self.codes.clear();
            self.meshes.clear();
            self.meshes.resize_with(scene.meshes.len(), || None);
        }
        Some(self)
    }

    pub(crate) fn excludes(&mut self, scene: &Scene, instance: u32, mesh: MeshId, part: u32) -> bool {
        if scene.instances[instance as usize].transform != IDENTITY_TRANSFORM || scene.moving.contains_key(&instance) {
            return false;
        }
        let desc = &scene.meshes[mesh.0 as usize].desc;
        let Some(matrix) = &self.matrix else { return false };
        let hidden = self.meshes[mesh.0 as usize].get_or_insert_with(|| {
            let codes = self.codes.entry(desc.vertices.as_ptr()).or_insert_with(|| vec![None; desc.vertices.len() / STRUCTURE_STRIDE as usize]);
            clipped_parts(desc, matrix, codes)
        });
        hidden.get(part as usize).copied().unwrap_or(false)
    }
}

// Homogeneous side-plane outcodes. A triangle is invisible only if all
// three vertices miss the same side. Keep uncertain boundary vertices:
// include both the eye translation and the vertex terms in the error bound.
fn outcode(matrix: &Mat4, point: [f32; 3]) -> u8 {
    let [x, y, z] = point;
    let [u, v, _, w] = mat_vec(matrix, [x, y, z, 1.0]);
    let magnitude = |i: usize| (matrix[0][i] * x).abs() + (matrix[1][i] * y).abs() + (matrix[2][i] * z).abs() + matrix[3][i].abs();
    let limit = w + 32.0 * f32::EPSILON * (magnitude(3) + magnitude(0).max(magnitude(1)));
    u8::from(u > limit) | (u8::from(-u > limit) << 1) | (u8::from(v > limit) << 2) | (u8::from(-v > limit) << 3)
}

fn clipped_parts(mesh: &MeshDesc, matrix: &Mat4, codes: &mut [Option<u8>]) -> Vec<bool> {
    if mesh.layout.stride != STRUCTURE_STRIDE || !mesh.streams.is_empty() {
        return Vec::new();
    }
    let mut code = |i: u32| {
        let Some(slot) = codes.get_mut(i as usize) else { return 0 };
        *slot.get_or_insert_with(|| record_position(&mesh.vertices, i).map_or(0, |p| outcode(matrix, p)))
    };
    mesh.parts.iter().map(|part| {
        if part.kind != PartKind::Opaque || part.index_count == 0 || !part.index_count.is_multiple_of(3) {
            return false;
        }
        let start = part.index_start as usize;
        let Some(indices) = mesh.indices.get(start..start + part.index_count as usize) else { return false };
        indices.as_chunks::<3>().0.iter().all(|&[a, b, c]| code(a) & code(b) & code(c) != 0)
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_triangle_crossing_the_view_survives_even_when_every_corner_is_outside() {
        let matrix = std::array::from_fn(|i| std::array::from_fn(|j| if i == j { 1.0 } else { 0.0 }));
        let code = |x, y| outcode(&matrix, [x, y, 0.5]);
        assert_ne!(code(2.0, 3.0) & code(2.0, -3.0) & code(4.0, 0.0), 0);
        assert_eq!(code(-2.0, -2.0) & code(2.0, -2.0) & code(0.0, 3.0), 0);
        assert_eq!(code(1.0 + f32::EPSILON, 0.0), 0);
    }
}
