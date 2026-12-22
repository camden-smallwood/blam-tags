//! Position helpers for CE surface runs.

use std::collections::HashMap;

use blam_tags::render_geometry::GeometryPiece;

use crate::render::render_mesh::MeshDesc;

pub(super) fn position(mesh: &MeshDesc, index: u32) -> Option<[f32; 3]> {
    let stride = mesh.layout.stride as usize;
    let first = (index as usize).checked_mul(stride)?;
    let bytes = mesh.vertices.bytes().get(first..first.checked_add(12)?)?;
    let component = |at| f32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
    Some([component(0), component(4), component(8)])
}

/// The fallback if there is no material centroid, as in an old BSP.
pub(super) fn centroid(piece: &GeometryPiece, first: u32, count: u32) -> [f32; 3] {
    let view = piece.view();
    let mut sum = [0.0f64; 3];
    for vertex in (first..first.saturating_add(count)).filter_map(|at| piece.indices.get(at)) {
        for (sum, component) in sum.iter_mut().zip(view.position(vertex)) {
            *sum += f64::from(component);
        }
    }
    sum.map(|sum| (sum / f64::from(count.max(1))) as f32)
}

/// Metal can round the depth planes of coincident water triangles differently
/// when their winding differs. Keep both faces and their vertex attributes,
/// but order their positions identically so both contribute at equal depth.
pub(super) fn align_water<T>(triangles: &mut [T], position: impl Fn(u32) -> Option<[f32; 3]>, indices: impl Fn(&mut T) -> &mut [u32; 3]) {
    let mut orders = HashMap::new();
    for triangle in triangles {
        let triangle = indices(triangle);
        let [Some(a), Some(b), Some(c)] = triangle.map(&position) else { continue };
        let keys = [a, b, c].map(|p| p.map(f32::to_bits));
        let mut sorted = keys;
        sorted.sort_unstable();
        if sorted[0] == sorted[1] || sorted[1] == sorted[2] {
            continue;
        }
        let order = orders.entry(sorted).or_insert(keys);
        let old = *triangle;
        for (index, point) in triangle.iter_mut().zip(order.iter()) {
            if let Some(at) = keys.iter().position(|key| key == point) {
                *index = old[at];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coincident_water_keeps_both_faces_and_their_vertex_attributes() {
        let mut triangles = [[0, 1, 2], [3, 4, 5], [0, 1, 6]];
        let x = [0.0, 1.0, 2.0, 2.0, 1.0, 0.0, 2.0001];
        align_water(&mut triangles, |i| Some([x[i as usize], 0.0, 0.0]), |triangle| triangle);
        assert_eq!(triangles, [[0, 1, 2], [5, 4, 3], [0, 1, 6]]);
    }
}
