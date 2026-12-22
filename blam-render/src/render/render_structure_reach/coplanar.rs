//! Resolve depth ties between opaque parts of one Reach structure instance.
//! `m10_050`'s Kiva lays a metal trim over the siding in one plane, by other
//! triangles. The two match to about 1e-7, below a float step at the placed
//! coordinates, so each triangle's winner is chance and turns with the
//! camera. Sapien shows the trim whole.
//!
//! This is a stand-in for whatever settles it there, which isn't known. The
//! game draws parts in order (Sapien 0x140B63F70) on a 32-bit float depth
//! (`_surface_depth_stencil`, 0x1423D2990) with reversed GreaterEqual and no
//! bias (0x140B409B0), so an exact tie goes to the later part. Raising the
//! later part by a few float steps gives it the near ties too.
//!
//! The order is the lightmap tag's: its copy of the mesh is the one drawn,
//! with the siding first. The structure tag's copy has the trim first.

use std::collections::HashMap;
use std::sync::Arc;

use blam_tags::math::matrix_math::max_axis_scale;
use blam_tags::math::real_math::{Aabb, cross, dot, minus, normalize3d, plus, scaled};

use super::{LEVEL_STRIDE, StructureMaterial};
use crate::render::render_instance::{DrawableTags, Instance};
use crate::render::render_mesh::{MeshDesc, MeshEntry, PartKind};
use crate::render::render_structure::{MeshOrigin, mesh_vertex_position};
use crate::render::views::render_player_view_reach::Z_PREPASS;
use crate::render_methods::render_method_submit::{MaterialPasses, VertexKind};

type Point = [f32; 3];

struct Face {
    part: usize,
    indices: [u32; 3],
    points: [Point; 3],
    normal: Point,
    bounds: Aabb,
}

impl Face {
    /// Separating axes of the two triangles in their common plane. A shared
    /// edge or corner has zero overlap, so ordinary seams never qualify.
    fn separated(&self, other: &Self, tolerance: f32) -> bool {
        (0..3).any(|i| {
            let a = self.points[i];
            let edge = minus(self.points[(i + 1) % 3], a);
            let inward = cross(self.normal, edge);
            let epsilon = tolerance * blam_tags::math::real_math::length(inward);
            other.points.iter().all(|&p| dot(inward, minus(p, a)) <= epsilon)
        })
    }

    fn overlaps(&self, other: &Self, tolerance: f32) -> bool {
        if (0..3).any(|i| self.bounds.max[i] + tolerance < other.bounds.min[i] || other.bounds.max[i] + tolerance < self.bounds.min[i])
            || dot(self.normal, other.normal) < 0.999999
        {
            return false;
        }
        let on_plane = |a: &Self, b: &Self| b.points.iter().all(|&p| dot(a.normal, minus(p, a.points[0])).abs() <= tolerance);
        on_plane(self, other) && on_plane(other, self)
            && !self.separated(other, tolerance) && !other.separated(self, tolerance)
    }
}

/// The two-pass iterator walks a mesh in imported part order with reversed
/// GreaterEqual depth. On a tie the later part supplies the visible surface.
/// Identify only the vertices of those later, overlapping triangles, each
/// with how many layers lie under it: a third sheet goes above the second.
fn overlays(mesh: &MeshDesc, solid: &[bool]) -> Vec<(usize, Point, f32)> {
    let eligible = |p: &crate::render::render_mesh::MeshPart| {
        p.kind == PartKind::Opaque && solid.get(p.material.0 as usize).copied().unwrap_or(false)
    };
    if mesh.parts.iter().filter(|p| eligible(p)).take(2).count() < 2 { return Vec::new(); }
    let tolerance = 8.0 * f32::EPSILON * mesh.bounds.radius().max(1.0);
    let mut faces = Vec::new();
    for (part, p) in mesh.parts.iter().enumerate().filter(|(_, p)| eligible(p)) {
        let first = p.index_start as usize;
        let Some(indices) = mesh.indices.get(first..first + p.index_count as usize) else { continue };
        for &indices in indices.as_chunks::<3>().0 {
            let points = indices.map(|i| mesh_vertex_position(mesh, i as usize));
            let (normal, area) = normalize3d(cross(minus(points[1], points[0]), minus(points[2], points[0])));
            if area < 0.0001 { continue; }
            faces.push(Face { part, indices, points, normal, bounds: Aabb::from_points(points) });
        }
    }
    let axis = (0..3).max_by(|&i, &j| (mesh.bounds.max[i] - mesh.bounds.min[i]).total_cmp(&(mesh.bounds.max[j] - mesh.bounds.min[j]))).unwrap();
    faces.sort_unstable_by(|a, b| a.bounds.min[axis].total_cmp(&b.bounds.min[axis]));
    // Each tie as (the later face, the earlier one).
    let mut ties = Vec::new();
    for (i, face) in faces.iter().enumerate() {
        for (j, other) in faces.iter().enumerate().skip(i + 1) {
            if other.bounds.min[axis] > face.bounds.max[axis] + tolerance { break; }
            if mesh.parts[face.part].material == mesh.parts[other.part].material || !face.overlaps(other, tolerance) { continue; }
            ties.push(if face.part > other.part { (i, j) } else { (j, i) });
        }
    }
    // By the later face's part, so every layer under a face is settled first.
    ties.sort_unstable_by_key(|&(later, _)| faces[later].part);
    let mut layers = vec![0u16; faces.len()];
    for &(later, earlier) in &ties {
        layers[later] = layers[later].max(layers[earlier] + 1);
    }
    let mut selected = HashMap::new();
    for (face, &layer) in faces.iter().zip(&layers).filter(|&(_, &layer)| layer > 0) {
        for index in face.indices {
            let entry = selected.entry(index).or_insert((face.part, face.normal, layer));
            entry.2 = entry.2.max(layer);
        }
    }
    if !selected.is_empty() {
        // A shared vertex would also move the supporting face.
        for (part, p) in mesh.parts.iter().enumerate() {
            let first = p.index_start as usize;
            if let Some(indices) = mesh.indices.get(first..first + p.index_count as usize) {
                for i in indices {
                    if selected.get(i).is_some_and(|(owner, ..)| *owner != part) { selected.remove(i); }
                }
            }
        }
    }
    selected.into_iter().map(|(index, (_, normal, layer))| (index as usize, normal, f32::from(layer))).collect()
}

/// Work once per unique mesh, before any buffer uploads. Use a few float
/// steps at the placement to separate the render vertices. The source BSP,
/// collision, other instances' shared bytes and material states stay intact.
pub(crate) fn separate(instances: &[Instance], meshes: &mut [MeshEntry], origins: &[MeshOrigin], materials: &[StructureMaterial]) {
    let solid: Vec<_> = materials.iter().map(|m| m.pass(Z_PREPASS, VertexKind::Rigid).is_some()).collect();
    let mut by_mesh = HashMap::new();
    for instance in instances.iter().filter(|i| i.tags.intersects(DrawableTags::INSTANCE)) {
        let index = instance.mesh.0 as usize;
        let (Some(mesh), Some(origin)) = (meshes.get_mut(index), origins.get(index)) else { continue };
        let desc = &mut mesh.desc;
        if desc.parts.len() < 2 || desc.layout.stride as usize != LEVEL_STRIDE { continue; }
        let selected = by_mesh.entry((origin.bsp, origin.mesh)).or_insert_with(|| overlays(desc, &solid));
        if selected.is_empty() { continue; }
        let scale = max_axis_scale(&instance.transform);
        if scale <= 0.0 { continue; }
        let extent = instance.transform[9..].iter().map(|v| v.abs()).fold(0.0, f32::max) / scale;
        let separation = (2.0 * f32::EPSILON * extent.max(desc.bounds.radius())).min(1.0 / 8192.0);
        let bytes = Arc::make_mut(&mut desc.vertices);
        for &(i, normal, layer) in selected.iter() {
            let Some(record) = bytes.get_mut(i * LEVEL_STRIDE..i * LEVEL_STRIDE + 12) else { continue };
            let point = std::array::from_fn(|k| f32::from_le_bytes(record[k * 4..k * 4 + 4].try_into().unwrap()));
            let position = plus(point, scaled(normal, separation * layer));
            desc.bounds = desc.bounds.with_point(position);
            for (dst, value) in record.as_chunks_mut::<4>().0.iter_mut().zip(position) {
                *dst = value.to_le_bytes();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn face(p: [Point; 3]) -> Face {
        let (normal, _) = normalize3d(cross(minus(p[1], p[0]), minus(p[2], p[0])));
        Face { part: 0, indices: [0, 1, 2], points: p, normal, bounds: Aabb::from_points(p) }
    }

    #[test]
    fn only_overlapping_same_facing_coplanar_triangles_tie() {
        let (x, y, o) = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0; 3]);
        let base = face([o, x, y]);
        let tie = |points| base.overlaps(&face(points), 0.000001);
        assert!(tie([[0.1, 0.1, 0.0], [1.2, 0.2, 0.0], [0.2, 0.8, 0.0]]));
        assert!(!tie([x, [1.0, 1.0, 0.0], y]), "shared edge");
        assert!(!tie([x, [2.0, 0.0, 0.0], [1.0, 1.0, 0.0]]), "shared corner");
        assert!(!tie([o, y, x]), "opposite side");
        assert!(!tie([o, x, [0.0, 1.0, 0.002]]), "intersecting planes");
        assert!(!tie([o, x, y].map(|p| plus(p, [0.0, 0.0, 0.00001]))), "intentional gap");
    }

    /// Three sheets in one plane, one part each: the second goes one step up
    /// and the third two. The control: a sheet beside them stays.
    #[test]
    fn a_third_sheet_goes_above_the_second() {
        use crate::render::render_mesh::MeshPart;
        use crate::render_methods::render_method_submit::MaterialId;
        let sheet = |x: f32| [[x, 0.0, 0.0], [x + 1.0, 0.0, 0.0], [x, 1.0, 0.0]];
        let points: Vec<Point> = [0.0, 0.1, 0.2, 5.0].into_iter().flat_map(sheet).collect();
        let mesh = MeshDesc {
            layout: crate::rasterizer::rasterizer_vertex_definitions::position_layout(),
            vertices: points.iter().flatten().flat_map(|v| v.to_le_bytes()).collect(),
            indices: (0..12).collect(),
            parts: (0..4)
                .map(|part| MeshPart { index_start: part * 3, index_count: 3, material: MaterialId(part), kind: PartKind::Opaque, sort: None })
                .collect(),
            streams: Vec::new(),
            bounds: Aabb::from_points(points),
        };
        let mut layers = [0.0; 12];
        for (vertex, normal, layer) in overlays(&mesh, &[true; 4]) {
            assert_eq!(normal, [0.0, 0.0, 1.0]);
            layers[vertex] = layer;
        }
        assert_eq!(layers, [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 0.0, 0.0, 0.0]);
    }
}
