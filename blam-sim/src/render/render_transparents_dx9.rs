//! Where a dx9 model's parts sort from: each part's point at rest and the
//! node that carries it.

use blam_tags::render_geometry::{GeometryPiece, RenderGeometry};
use blam_tags::render_model::RenderMeshPart;

/// Where a part sorts from, in the rest pose, and the node that carries it:
/// a rigid part (every vertex on one node, unblended) from its corners'
/// center, carried by that node as the model animates; a skinned part from
/// the whole model's center, carried by none, so skinned parts all share one
/// point and keep their order among themselves (the sort is stable).
///
/// One entry a part, in the order of `geometry`'s meshes, their pieces and
/// the parts of those.
pub fn sort_points(geometry: &RenderGeometry) -> Vec<([f32; 3], Option<usize>)> {
    let pieces = move || geometry.meshes.iter().flat_map(|mesh| mesh.pieces.iter());
    let everywhere = pieces().flat_map(|piece| (0..piece.vertex_count).map(move |vertex| piece.view().position(vertex)));
    let center = mean(everywhere).unwrap_or([0.0; 3]);
    let part_point = |piece: &GeometryPiece, part: &RenderMeshPart| match rigid_part(piece, part) {
        Some((point, node)) => (point, Some(node)),
        None => (center, None),
    };
    pieces().flat_map(|piece| piece.parts.iter().map(move |part| (piece, part))).map(|(piece, part)| part_point(piece, part)).collect()
}

/// The mean of `part`'s corners and the one node they are all on; `None` for
/// a part that is blended, on more than one node, or empty.
fn rigid_part(piece: &GeometryPiece, part: &RenderMeshPart) -> Option<([f32; 3], usize)> {
    let view = piece.view();
    let end = part.index_start.saturating_add(part.index_count);
    let corners =
        move || (part.index_start..end).map_while(move |at| piece.indices.get(at)).filter(move |&vertex| vertex < piece.vertex_count);
    // A vertex on no node stays with the first, as the shaders have it.
    let node_of = |vertex: u32| -> Option<u16> {
        let mut influences = view.influences(vertex);
        let node = influences.next().map_or(0, |(node, _)| node);
        influences.next().is_none().then_some(node)
    };
    let node = node_of(corners().next()?)?;
    if !corners().all(|vertex| node_of(vertex) == Some(node)) {
        return None;
    }
    Some((mean(corners().map(|vertex| view.position(vertex)))?, usize::from(node)))
}

/// The mean of `points`; `None` without any.
fn mean(points: impl Iterator<Item = [f32; 3]>) -> Option<[f32; 3]> {
    let (sum, count) = points.fold(([0.0f32; 3], 0u32), |(sum, count), point| {
        (std::array::from_fn(|axis| sum[axis] + point[axis]), count + 1)
    });
    (count > 0).then(|| sum.map(|sum| sum / count as f32))
}
