//! Resolve depth ties between opaque parts of one Reach structure instance.
//! `m10_050`'s Kiva lays a metal trim over the siding in one plane, by other
//! triangles. The two match to about 1e-7, below a float step at the placed
//! coordinates, so each triangle's winner is chance and turns with the
//! camera. Sapien shows the trim whole.
//!
//! This is a stand-in for whatever settles it there, which isn't known. The
//! game draws parts in order (Sapien 0x140B63F70) on a 32-bit float depth
//! (`_surface_depth_stencil`, 0x1423D2990) with reversed GreaterEqual and no
//! bias (0x140B409B0), so an exact tie goes to the later part. A small bias on
//! the later part gives it the near ties too. The vertices stay as they are:
//! every placement of the mesh keeps sharing them.
//!
//! The order is the lightmap tag's: its copy of the mesh is the one drawn,
//! with the siding first. The structure tag's copy has the trim first.

use blam_tags::math::real_math::{Aabb, cross, dot, length, minus, normalize3d};

use crate::rasterizer::rasterizer_states::{DepthBiasKey, PassState};
use crate::render::render_mesh::{MeshDesc, MeshPart, PartKind};
use crate::render_methods::render_method_submit::EntryName;

type Point = [f32; 3];

struct Face {
    /// Its part in the mesh.
    part: usize,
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
            let epsilon = tolerance * length(inward);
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

/// By part of the mesh: how many sheets lie under it in its plane, for the
/// parts the two-pass iterator draws. That walks a mesh in imported part order,
/// so on a tie the later part supplies the visible surface, and a third sheet
/// goes above the second. Empty when no part lies on another.
///
/// `solid`: whether the part writes depth ahead of the picture.
pub(super) fn part_layers(mesh: &MeshDesc, solid: impl Fn(&MeshPart) -> bool) -> Vec<u8> {
    let eligible: Vec<bool> = mesh.parts.iter().map(|part| part.kind == PartKind::Opaque && solid(part)).collect();
    if eligible.iter().filter(|eligible| **eligible).count() < 2 {
        return Vec::new();
    }
    let mut faces = Vec::new();
    for (part, range) in mesh.parts.iter().enumerate().filter(|(part, _)| eligible[*part]) {
        for triangle in 0..range.index_count / 3 {
            let corner = |k: u32| position(mesh, mesh.indices.get(range.index_start + 3 * triangle + k)?);
            let (Some(a), Some(b), Some(c)) = (corner(0), corner(1), corner(2)) else { continue };
            let points = [a, b, c];
            let (normal, area) = normalize3d(cross(minus(b, a), minus(c, a)));
            if area >= 0.0001 {
                faces.push(Face { part, points, normal, bounds: Aabb::from_points(points) });
            }
        }
    }
    let ties = ties(mesh, faces);
    if ties.is_empty() {
        return Vec::new();
    }
    // By the later part, so every sheet under a part is settled first.
    let mut layers = vec![0u8; mesh.parts.len()];
    for (later, earlier) in ties {
        layers[later] = layers[later].max(layers[earlier].saturating_add(1));
    }
    layers
}

/// Each pair of parts that tie somewhere, `(later, earlier)`, ascending.
fn ties(mesh: &MeshDesc, mut faces: Vec<Face>) -> Vec<(usize, usize)> {
    let tolerance = 8.0 * f32::EPSILON * mesh.bounds.radius().max(1.0);
    let extent: Point = std::array::from_fn(|i| mesh.bounds.max[i] - mesh.bounds.min[i]);
    let axis = if extent[0] >= extent[1].max(extent[2]) { 0 } else if extent[1] >= extent[2] { 1 } else { 2 };
    faces.sort_by(|a, b| a.bounds.min[axis].total_cmp(&b.bounds.min[axis]));
    let mut ties = Vec::new();
    for (at, face) in faces.iter().enumerate() {
        for other in &faces[at + 1..] {
            if other.bounds.min[axis] > face.bounds.max[axis] + tolerance {
                break;
            }
            if mesh.parts[face.part].material == mesh.parts[other.part].material || !face.overlaps(other, tolerance) {
                continue;
            }
            ties.push((face.part.max(other.part), face.part.min(other.part)));
        }
    }
    ties.sort_unstable();
    ties.dedup();
    ties
}

/// Every level layout begins with the position, three reals as the tag has
/// them.
fn position(mesh: &MeshDesc, vertex: u32) -> Option<Point> {
    let start = vertex as usize * mesh.layout.stride as usize;
    let (reals, _) = mesh.vertices.bytes().get(start..start + 12)?.as_chunks::<4>();
    Some([f32::from_le_bytes(reals[0]), f32::from_le_bytes(reals[1]), f32::from_le_bytes(reals[2])])
}

/// What a sheet is raised by, in float steps of the depth. The placed
/// positions of two sheets differ by a step of their coordinates, 0.00006 at
/// 500 units; seen from one unit that is 500 steps, from farther fewer.
const STEPS: i32 = 1024;
/// The same for a plane seen at a flat angle, where that difference moves the
/// depth along the plane's slope.
const SLOPE: f32 = 1.0 / 16.0;

/// The change of state that raises a part by `layer` sheets, for every entry of
/// its material: the lit pass compares with the depth that the first pass
/// wrote. From the fourth sheet on they share a step.
pub(super) fn raised_by(layer: u8) -> fn(EntryName, PassState) -> PassState {
    match layer {
        0 | 1 => raised::<1>,
        2 => raised::<2>,
        3 => raised::<3>,
        _ => raised::<4>,
    }
}

/// A pass with a bias of its own (shadow maps) keeps it.
fn raised<const LAYER: i32>(_entry: EntryName, state: PassState) -> PassState {
    if state.bias == DepthBiasKey::NONE {
        PassState { bias: DepthBiasKey::new(STEPS * LAYER, SLOPE * LAYER as f32), ..state }
    } else {
        state
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn face(p: [Point; 3]) -> Face {
        let (normal, _) = normalize3d(cross(minus(p[1], p[0]), minus(p[2], p[0])));
        Face { part: 0, points: p, normal, bounds: Aabb::from_points(p) }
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
        assert!(!tie([o, x, y].map(|[x, y, z]| [x, y, z + 0.00001])), "intentional gap");
    }

    /// Three sheets in one plane, one part each: the second goes one step up
    /// and the third two. The control: a sheet beside them stays, and sheets of
    /// one material are one sheet.
    #[test]
    fn a_third_sheet_goes_above_the_second() {
        use crate::render_methods::render_method_submit::MaterialId;
        let sheet = |x: f32| [[x, 0.0, 0.0], [x + 1.0, 0.0, 0.0], [x, 1.0, 0.0]];
        let points: Vec<Point> = [0.0, 0.1, 0.2, 5.0].into_iter().flat_map(sheet).collect();
        let vertices: Vec<u8> = points.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
        let layers = |materials: [u32; 4]| {
            let parts = (0..).zip(materials).map(|(part, material)| MeshPart::new(part * 3, 3, MaterialId(material))).collect();
            let layout = crate::rasterizer::rasterizer_vertex_definitions::position_layout();
            let indices: Vec<u32> = (0..12).collect();
            part_layers(&MeshDesc::new(layout, vertices.clone(), indices, parts, Aabb::from_points(points.iter().copied())), |_| true)
        };
        assert_eq!(layers([0, 1, 2, 3]), [0, 1, 2, 0]);
        assert_eq!(layers([0, 0, 1, 2]), [0, 0, 1, 0]);
        assert!(layers([0, 0, 0, 1]).is_empty());
    }

    /// Reversed depth: nearer is larger. A shadow pass keeps its own bias.
    #[test]
    fn a_higher_sheet_is_nearer() {
        let bias = |layer, state| raised_by(layer)(EntryName("albedo"), state).bias;
        let steps = |layer| bias(layer, PassState::opaque()).state().constant;
        assert!(0 < steps(1) && steps(1) < steps(2));
        let own = DepthBiasKey::new(-7, 2.0);
        assert_eq!(bias(1, PassState { bias: own, ..PassState::opaque() }), own);
    }
}
