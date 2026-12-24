//! Physics models as display geometry: each shape tessellated and placed by its parent bone.

use std::collections::HashMap;

use blam_tags::jms::physics_jms_for_game;
use blam_tags::math::RealQuaternion;
use blam_tags::math::real_math::{cross, dot, length, minus};
use blam_tags::{JmsBox, JmsCapsule, JmsConvex, JmsFile, JmsNode, TagFile};

use super::{
    Corner, DEFAULT_PERMUTATION, MeshBuilder, PHYSICS_COLOR, PHYSICS_REGION, SKINNING_NODE_LIMIT, face_normal, place, point, rotate, to_world,
};
use crate::models::models::{BatchOutline, LoadedRenderModel, RenderModelBatch, RenderModelLayer, RenderModelMaterial, RenderModelVertex};

/// A physics tag (`phmo`) tessellated shape by shape. The tag stores
/// parametric primitives — spheres, boxes, pills, convex polyhedra — with no
/// mesh anywhere, so the mesh is generated here.
pub fn physics_model_geometry(tag: &TagFile, skeleton: Option<&[JmsNode]>) -> Result<LoadedRenderModel, String> {
    let jms = physics_jms_for_game(tag, skeleton).map_err(|error| error.to_string())?;
    // Each shape's faces, and its outline as the game's debug view draws
    // it: rings and arcs round a sphere or pill, a box's or hull's corners.
    let mut vertices = Vec::new();
    let mut lines = Vec::new();
    let mut place = |triples: &[_], outline: &[_], parent| {
        append_physics_shape(&mut vertices, triples, parent, &jms, skeleton);
        append_physics_shape(&mut lines, outline, parent, &jms, skeleton);
    };
    for sphere in &jms.spheres {
        let (mut triples, mut outline) = (Vec::new(), Vec::new());
        let center = point(&sphere.translation);
        push_sphere(&mut triples, &sphere.rotation, center, sphere.radius);
        push_sphere_outline(&mut outline, &sphere.rotation, center, sphere.radius);
        place(&triples, &outline, sphere.parent);
    }
    for shape in &jms.boxes {
        let mut triples = Vec::new();
        push_box(&mut triples, shape);
        place(&triples, &crease_lines(&triples), shape.parent);
    }
    for capsule in &jms.capsules {
        let (mut triples, mut outline) = (Vec::new(), Vec::new());
        push_capsule(&mut triples, capsule);
        push_capsule_outline(&mut outline, capsule);
        place(&triples, &outline, capsule.parent);
    }
    for convex in &jms.convex_shapes {
        let mut triples = Vec::new();
        push_convex(&mut triples, convex);
        place(&triples, &crease_lines(&triples), convex.parent);
    }
    let mut mesh = MeshBuilder::new();
    push_physics_batches(&mut mesh, vertices, lines);
    mesh.finish("physics model")
}

/// Appends a shape's `triples` moved by the bone it hangs on, and weighted to
/// that bone by its name in `skeleton`.
fn append_physics_shape(output: &mut Vec<RenderModelVertex>, triples: &[Corner], parent: i32, jms: &JmsFile, skeleton: Option<&[JmsNode]>) {
    let source_node = usize::try_from(parent)
        .ok()
        .and_then(|index| jms.nodes.get(index));
    let target_node = source_node.and_then(|source| {
        skeleton.and_then(|nodes| nodes.iter().position(|node| node.name == source.name))
    });
    for &(mut position, mut normal) in triples {
        if let Some(node) = source_node {
            position = place(&node.rotation, to_world(point(&node.translation)), position);
            normal = rotate(&node.rotation, normal);
        }
        let (node_indices, node_weights) = target_node
            .filter(|&index| index < SKINNING_NODE_LIMIT)
            .map(|index| ([index as f32, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]))
            .unwrap_or_default();
        output.push(RenderModelVertex {
            position,
            normal,
            node_indices,
            node_weights,
            ..Default::default()
        });
    }
}

/// The shapes' `faces` and the `lines` (point pairs) that outline them, as
/// two batches sharing one material.
fn push_physics_batches(mesh: &mut MeshBuilder, faces: Vec<RenderModelVertex>, lines: Vec<RenderModelVertex>) {
    if faces.is_empty() && lines.is_empty() {
        return;
    }
    let material_index = mesh.material(RenderModelMaterial::default());
    for (vertices, outline) in [(faces, BatchOutline::Hidden), (lines, BatchOutline::Lines)] {
        let count = vertices.len() as u32;
        let Some(first) = mesh.append(vertices.into_iter()) else { continue };
        let start = mesh.indices.len();
        mesh.indices.extend(first..first + count);
        mesh.batch(
            start,
            RenderModelBatch {
                region_name: PHYSICS_REGION.to_owned(),
                permutation_name: DEFAULT_PERMUTATION.to_owned(),
                material_index,
                flat_color: Some(PHYSICS_COLOR),
                layer: RenderModelLayer::Physics,
                outline,
                ..Default::default()
            },
        );
    }
}

/// Points round each outline circle or arc's full turn.
const OUTLINE_SEGMENTS: usize = 32;

/// Line pairs along `points`, a point after point, scaled into world units.
fn push_polyline(lines: &mut Vec<Corner>, points: &[[f32; 3]]) {
    for pair in points.windows(2) {
        lines.push((to_world(pair[0]), [0.0, 0.0, 1.0]));
        lines.push((to_world(pair[1]), [0.0, 0.0, 1.0]));
    }
}

/// `fraction` of a turn round an arc from `start` radians, `point` placing
/// each angle.
fn arc(start: f32, fraction: f32, point: impl Fn(f32) -> [f32; 3]) -> Vec<[f32; 3]> {
    let steps = ((OUTLINE_SEGMENTS as f32 * fraction).ceil() as usize).max(1);
    (0..=steps)
        .map(|step| point(start + std::f32::consts::TAU * fraction * step as f32 / steps as f32))
        .collect()
}

/// A sphere's outline: its three great circles on its own axes, as the
/// object's bounding sphere is drawn.
fn push_sphere_outline(lines: &mut Vec<Corner>, rotation: &RealQuaternion, center: [f32; 3], radius: f32) {
    if !(radius.is_finite() && radius > 0.0) {
        return;
    }
    let place = |local: [f32; 3]| place(rotation, center, local);
    let (s, c) = (|a: f32| radius * a.sin(), |a: f32| radius * a.cos());
    push_polyline(lines, &arc(0.0, 1.0, |a| place([c(a), s(a), 0.0])));
    push_polyline(lines, &arc(0.0, 1.0, |a| place([c(a), 0.0, s(a)])));
    push_polyline(lines, &arc(0.0, 1.0, |a| place([0.0, c(a), s(a)])));
}

/// A pill's outline: a ring round each end of its body, four lines down
/// its sides, and over each end a cross of half circles.
fn push_capsule_outline(lines: &mut Vec<Corner>, capsule: &JmsCapsule) {
    let radius = capsule.radius;
    if !(radius.is_finite() && radius > 0.0 && capsule.height.is_finite()) {
        return;
    }
    let center = point(&capsule.translation);
    let height = capsule.height.max(0.0);
    // Local +Z is the pill's axis, its body from 0 to `height`, as
    // `push_capsule` lays it.
    let place = |local: [f32; 3]| place(&capsule.rotation, center, local);
    let (s, c) = (|a: f32| radius * a.sin(), |a: f32| radius * a.cos());
    for z in [0.0, height] {
        push_polyline(lines, &arc(0.0, 1.0, |a| place([c(a), s(a), z])));
    }
    for quarter in 0..4 {
        let a = std::f32::consts::FRAC_PI_2 * quarter as f32;
        push_polyline(lines, &[place([c(a), s(a), 0.0]), place([c(a), s(a), height])]);
    }
    // Half circles from one side of the ring, over the end, to the other.
    for (z, over) in [(height, 1.0), (0.0, -1.0)] {
        push_polyline(lines, &arc(0.0, 0.5, |a| place([c(a), 0.0, z + over * s(a)])));
        push_polyline(lines, &arc(0.0, 0.5, |a| place([0.0, c(a), z + over * s(a)])));
    }
}

/// The edges of `triples` (flat-shaded triangles) where their faces meet at
/// an angle, as line pairs: a box's twelve, not the diagonals that split its
/// sides.
fn crease_lines(triples: &[Corner]) -> Vec<Corner> {
    // Positions to a micrometer, so shared corners meet as one key.
    let key = |p: [f32; 3]| p.map(|v| (v * 1.0e6).round() as i64);
    // By edge (its two keyed ends), the normal of each face beside it.
    type FacesByEdge = HashMap<([i64; 3], [i64; 3]), Vec<[f32; 3]>>;
    let mut faces: FacesByEdge = HashMap::new();
    let mut order = Vec::new();
    for triangle in triples.as_chunks::<3>().0.iter() {
        let normal = triangle[0].1;
        for (from, to) in [(0, 1), (1, 2), (2, 0)] {
            let (a, b) = (triangle[from].0, triangle[to].0);
            let (ka, kb) = (key(a), key(b));
            let edge = if ka <= kb { (ka, kb) } else { (kb, ka) };
            let normals = faces.entry(edge).or_default();
            if normals.is_empty() {
                order.push((edge, a, b));
            }
            normals.push(normal);
        }
    }
    let mut lines = Vec::new();
    for (edge, a, b) in order {
        // Flat where every face beside the edge faces one way: a convex
        // hull gives a face of n coplanar corners every triangle across it,
        // so a chord of a pentagon lies in three, not two.
        let normals = &faces[&edge];
        let flat = normals.len() >= 2
            && normals.iter().all(|&normal| dot(normals[0], normal) > 0.999);
        if !flat {
            lines.push((a, [0.0, 0.0, 1.0]));
            lines.push((b, [0.0, 0.0, 1.0]));
        }
    }
    lines
}

/// Emit one triangle with its flat face normal, ÷100 into world units.
fn emit_cm_triangle(triples: &mut Vec<Corner>, a: [f32; 3], b: [f32; 3], c: [f32; 3]) {
    let (a, b, c) = (to_world(a), to_world(b), to_world(c));
    let normal = face_normal(a, b, c);
    triples.push((a, normal));
    triples.push((b, normal));
    triples.push((c, normal));
}

const SPHERE_RINGS: usize = 8;

const SPHERE_SEGMENTS: usize = 14;

fn push_sphere(triples: &mut Vec<Corner>, rotation: &RealQuaternion, center: [f32; 3], radius: f32) {
    if !(radius.is_finite() && radius > 0.0) {
        return;
    }
    let place = |ring: usize, segment: usize| -> [f32; 3] {
        let theta = std::f32::consts::PI * ring as f32 / SPHERE_RINGS as f32;
        let phi = std::f32::consts::TAU * segment as f32 / SPHERE_SEGMENTS as f32;
        let local = [
            radius * theta.sin() * phi.cos(),
            radius * theta.sin() * phi.sin(),
            radius * theta.cos(),
        ];
        place(rotation, center, local)
    };
    for ring in 0..SPHERE_RINGS {
        for segment in 0..SPHERE_SEGMENTS {
            let (a, b) = (place(ring, segment), place(ring, segment + 1));
            let (c, d) = (place(ring + 1, segment), place(ring + 1, segment + 1));
            if ring > 0 {
                emit_cm_triangle(triples, a, b, c);
            }
            if ring + 1 < SPHERE_RINGS {
                emit_cm_triangle(triples, b, d, c);
            }
        }
    }
}

fn push_box(triples: &mut Vec<Corner>, shape: &JmsBox) {
    let half = [
        (shape.width * 0.5).abs(),
        (shape.length * 0.5).abs(),
        (shape.height * 0.5).abs(),
    ];
    if !half.iter().all(|extent| extent.is_finite()) {
        return;
    }
    let center = point(&shape.translation);
    let corner = |x: f32, y: f32, z: f32| -> [f32; 3] {
        let local = [x * half[0], y * half[1], z * half[2]];
        place(&shape.rotation, center, local)
    };
    // Six faces, two triangles each, wound outward.
    let faces: [[[f32; 3]; 4]; 6] = [
        [[-1., -1., 1.], [1., -1., 1.], [1., 1., 1.], [-1., 1., 1.]], // +z
        [
            [-1., 1., -1.],
            [1., 1., -1.],
            [1., -1., -1.],
            [-1., -1., -1.],
        ], // -z
        [[1., -1., -1.], [1., 1., -1.], [1., 1., 1.], [1., -1., 1.]], // +x
        [
            [-1., -1., 1.],
            [-1., 1., 1.],
            [-1., 1., -1.],
            [-1., -1., -1.],
        ], // -x
        [[-1., 1., -1.], [-1., 1., 1.], [1., 1., 1.], [1., 1., -1.]], // +y
        [
            [1., -1., -1.],
            [1., -1., 1.],
            [-1., -1., 1.],
            [-1., -1., -1.],
        ], // -y
    ];
    for face in faces {
        let quad = face.map(|[x, y, z]| corner(x, y, z));
        emit_cm_triangle(triples, quad[0], quad[1], quad[2]);
        emit_cm_triangle(triples, quad[0], quad[2], quad[3]);
    }
}

fn push_capsule(triples: &mut Vec<Corner>, capsule: &JmsCapsule) {
    if !(capsule.radius.is_finite() && capsule.radius > 0.0 && capsule.height.is_finite()) {
        return;
    }
    let center = point(&capsule.translation);
    // Local +Z is the pill axis; the capsule is anchored at the bottom-cap
    // center, so the cylinder spans z ∈ [0, height] with hemispheres beyond.
    let place = |z: f32, ring_radius: f32, segment: usize, z_offset: f32| -> [f32; 3] {
        let phi = std::f32::consts::TAU * segment as f32 / SPHERE_SEGMENTS as f32;
        let local = [
            ring_radius * phi.cos(),
            ring_radius * phi.sin(),
            z + z_offset,
        ];
        place(&capsule.rotation, center, local)
    };
    let height = capsule.height.max(0.0);
    // Cylinder wall.
    for segment in 0..SPHERE_SEGMENTS {
        let a = place(0.0, capsule.radius, segment, 0.0);
        let b = place(0.0, capsule.radius, segment + 1, 0.0);
        let c = place(height, capsule.radius, segment, 0.0);
        let d = place(height, capsule.radius, segment + 1, 0.0);
        emit_cm_triangle(triples, a, b, d);
        emit_cm_triangle(triples, a, d, c);
    }
    // Hemisphere caps: quarter-rings from the equator to each pole.
    let cap_rings = SPHERE_RINGS / 2;
    for (pole_z, direction) in [(height, 1.0f32), (0.0, -1.0f32)] {
        for ring in 0..cap_rings {
            let theta0 = std::f32::consts::FRAC_PI_2 * ring as f32 / cap_rings as f32;
            let theta1 = std::f32::consts::FRAC_PI_2 * (ring + 1) as f32 / cap_rings as f32;
            let (r0, z0) = (capsule.radius * theta0.cos(), capsule.radius * theta0.sin());
            let (r1, z1) = (capsule.radius * theta1.cos(), capsule.radius * theta1.sin());
            for segment in 0..SPHERE_SEGMENTS {
                let a = place(pole_z, r0, segment, z0 * direction);
                let b = place(pole_z, r0, segment + 1, z0 * direction);
                let c = place(pole_z, r1, segment, z1 * direction);
                let d = place(pole_z, r1, segment + 1, z1 * direction);
                if direction > 0.0 {
                    emit_cm_triangle(triples, a, b, d);
                    emit_cm_triangle(triples, a, d, c);
                } else {
                    emit_cm_triangle(triples, a, d, b);
                    emit_cm_triangle(triples, a, c, d);
                }
            }
        }
    }
}

/// Largest convex shape the brute-force hull below will attempt. Halo
/// polyhedra are small (usually well under 32 vertices); anything bigger is
/// malformed data not worth O(n⁴) over.
const MAX_CONVEX_VERTICES: usize = 96;

fn push_convex(triples: &mut Vec<Corner>, convex: &JmsConvex) {
    let count = convex.vertices.len();
    if !(4..=MAX_CONVEX_VERTICES).contains(&count) {
        return;
    }
    let center = point(&convex.translation);
    let points: Vec<[f32; 3]> = convex
        .vertices
        .iter()
        .map(|vertex| place(&convex.rotation, center, point(vertex)))
        .collect();
    if points.iter().flatten().any(|value| !value.is_finite()) {
        return;
    }
    // Brute-force hull: a triple is a hull face when every other point lies on
    // one side of its plane. Coplanar sets emit overlapping triangles, which
    // draw identically; the shapes are far too small for the O(n⁴) to matter.
    let extent = points
        .iter()
        .flatten()
        .fold(0.0f32, |all, value| all.max(value.abs()));
    let eps = (extent * 1e-4).max(1e-6);
    for i in 0..count {
        for j in (i + 1)..count {
            for k in (j + 1)..count {
                let normal = {
                    let (a, b, c) = (points[i], points[j], points[k]);
                    cross(minus(b, a), minus(c, a))
                };
                let length = length(normal);
                if length <= f32::EPSILON {
                    continue;
                }
                let side = |p: [f32; 3]| dot(minus(p, points[i]), normal);
                let mut above = false;
                let mut below = false;
                for (index, p) in points.iter().enumerate() {
                    if index == i || index == j || index == k {
                        continue;
                    }
                    let s = side(*p);
                    above |= s > eps * length;
                    below |= s < -eps * length;
                    if above && below {
                        break;
                    }
                }
                if above && below {
                    continue;
                }
                if !above {
                    // All other points below the plane: normal faces outward.
                    emit_cm_triangle(triples, points[i], points[j], points[k]);
                } else {
                    emit_cm_triangle(triples, points[i], points[k], points[j]);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::math::RealPoint3d;

    fn capsule() -> JmsCapsule {
        JmsCapsule {
            name: String::new(),
            parent: -1,
            material: 0,
            rotation: RealQuaternion::IDENTITY,
            translation: RealPoint3d::ZERO,
            height: 100.0,
            radius: 25.0,
        }
    }

    /// Two meters by one by a half.
    fn box_triples() -> Vec<Corner> {
        let shape = JmsBox {
            name: String::new(),
            parent: -1,
            material: 0,
            rotation: RealQuaternion::IDENTITY,
            translation: RealPoint3d::ZERO,
            width: 200.0,
            length: 100.0,
            height: 50.0,
        };
        let mut triples = Vec::new();
        push_box(&mut triples, &shape);
        triples
    }

    fn convex_triples(vertices: Vec<RealPoint3d>) -> Vec<Corner> {
        let convex = JmsConvex {
            name: String::new(),
            parent: -1,
            material: 0,
            rotation: RealQuaternion::IDENTITY,
            translation: RealPoint3d::ZERO,
            vertices,
        };
        let mut triples = Vec::new();
        push_convex(&mut triples, &convex);
        triples
    }

    fn z_range(corners: &[Corner]) -> (f32, f32) {
        corners.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(min, max), (p, _)| (min.min(p[2]), max.max(p[2])))
    }

    #[test]
    fn shapes_are_placed_and_weighted_by_their_parent_bone() {
        let node = |name: &str| JmsNode {
            name: name.to_owned(),
            parent: -1,
            rotation: RealQuaternion::IDENTITY,
            translation: RealPoint3d { x: 100.0, y: 0.0, z: 0.0 },
        };
        let jms = JmsFile { nodes: vec![node("spine")], ..Default::default() };
        let mut vertices = Vec::new();
        let shape = [([0.25, 0.0, 0.0], [0.0, 0.0, 1.0])];
        append_physics_shape(&mut vertices, &shape, 0, &jms, Some(&[node("pelvis"), node("spine")]));
        assert_eq!(vertices[0].position, [1.25, 0.0, 0.0]);
        assert_eq!(vertices[0].node_indices[0], 1.0);
        assert_eq!(vertices[0].node_weights[0], 1.0);
    }

    #[test]
    fn a_sphere_tessellates_onto_its_own_surface() {
        let mut triples = Vec::new();
        push_sphere(&mut triples, &RealQuaternion::IDENTITY, [100.0, 0.0, 0.0], 50.0);
        assert!(!triples.is_empty());
        for &(position, normal) in &triples {
            let from_center = length(minus(position, [1.0, 0.0, 0.0]));
            assert!((from_center - 0.5).abs() < 0.01, "off the sphere: {position:?}");
            assert!((length(normal) - 1.0).abs() < 0.01, "non-unit normal");
        }
    }

    #[test]
    fn a_box_tessellates_to_its_full_extents() {
        let triples = box_triples();
        assert_eq!(triples.len(), 36, "6 faces, 2 triangles, 3 vertices");
        for (axis, half) in [1.0, 0.5, 0.25].into_iter().enumerate() {
            let reach = triples.iter().fold(0.0f32, |reach, (p, _)| reach.max(p[axis].abs()));
            assert!((reach - half).abs() < 1e-4, "axis {axis}: {reach}");
        }
    }

    /// Anchored at the bottom cap's center: the caps reach a radius past each
    /// end of the body.
    #[test]
    fn a_capsule_spans_bottom_cap_to_top_cap() {
        let mut triples = Vec::new();
        push_capsule(&mut triples, &capsule());
        let (min, max) = z_range(&triples);
        assert!((min + 0.25).abs() < 0.01 && (max - 1.25).abs() < 0.01, "{min} to {max}");
    }

    /// An inside-out hull culls to nothing and reads as no physics at all.
    #[test]
    fn a_convex_hull_winds_every_face_outward() {
        let sides = [-100.0, 100.0];
        let corners = sides.into_iter().flat_map(|x| sides.into_iter().flat_map(move |y| sides.into_iter().map(move |z| RealPoint3d { x, y, z })));
        let triples = convex_triples(corners.collect());
        assert!(!triples.is_empty(), "a cube's corners must produce a hull");
        for &(position, normal) in &triples {
            // Round the origin: outward is away from it.
            assert!(dot(position, normal) > 0.0, "wound inward: {position:?} {normal:?}");
        }
    }

    /// A pentagonal prism outlines its fifteen edges: its end caps' chords lie
    /// in three of the hull's coplanar triangles and stay hidden.
    #[test]
    fn a_pentagonal_prism_outlines_its_edges_alone() {
        let corner = |step: usize, z: f32| {
            let angle = step as f32 * std::f32::consts::TAU / 5.0;
            RealPoint3d { x: 100.0 * angle.cos(), y: 100.0 * angle.sin(), z }
        };
        let corners = (0..10).map(|index| corner(index % 5, if index < 5 { -50.0 } else { 50.0 }));
        assert_eq!(crease_lines(&convex_triples(corners.collect())).len(), 30, "15 edges, 2 points");
    }

    /// A box outlines its twelve edges, not the diagonals that split its sides.
    #[test]
    fn a_box_outlines_its_edges_alone() {
        let lines = crease_lines(&box_triples());
        assert_eq!(lines.len(), 24, "12 edges, 2 points");
        for pair in lines.as_chunks::<2>().0 {
            let differing = (0..3).filter(|&axis| (pair[0].0[axis] - pair[1].0[axis]).abs() > 1e-4).count();
            assert_eq!(differing, 1, "along one axis: {pair:?}");
        }
    }

    /// Every point of a pill's outline is a radius from its axis, and its ends
    /// reach a radius past the body.
    #[test]
    fn a_capsule_outline_lies_on_the_pill() {
        let mut lines = Vec::new();
        push_capsule_outline(&mut lines, &capsule());
        assert!(!lines.is_empty() && lines.len() % 2 == 0);
        for &(point, _) in &lines {
            let distance = length(minus(point, [0.0, 0.0, point[2].clamp(0.0, 1.0)]));
            assert!((distance - 0.25).abs() < 1e-4, "{point:?} is {distance} from the axis");
        }
        let (min, max) = z_range(&lines);
        assert!((min + 0.25).abs() < 1e-4 && (max - 1.25).abs() < 1e-4);
    }

    /// A shipped Halo 2 physics model, read by Halo 2's own definitions,
    /// builds its shapes.
    #[test]
    fn shipped_h2_physics_model_builds_with_the_shared_error_schema() {
        use blam_tags::game::GameId;
        use blam_tags_definitions::runtime::TagReference;
        let Some(kit) = crate::tag_files::test_kits::kit(GameId::Halo2) else { return };
        let tags = kit.tags();
        let tag = TagReference { group: Some(u32::from_be_bytes(*b"phmo")), path: r"objects\characters\brute\brute".to_owned() };
        if !tags.exists(&tag) {
            eprintln!("skipping: the Halo 2 kit has no {}", tag.path);
            return;
        }
        let raw = tags.raw(&tag).unwrap_or_else(|error| panic!("{error}"));
        let model = physics_model_geometry(&raw, None).unwrap_or_else(|error| panic!("{error}"));
        assert!(!model.batches.is_empty() && !model.vertices.is_empty());
    }
}
