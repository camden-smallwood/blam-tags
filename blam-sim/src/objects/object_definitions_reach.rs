//! Reach's object definition bounding sphere as the tag loader fills it.
//!
//! Every kit biped and vehicle (spartans, elite, warthog) stores `bounding
//! radius` 0. At load `object_postprocess` (X `0x82CADB08`, M `0x140D88C20`;
//! `objects/object_definitions.cpp`, run when the postprocess is not the
//! cache-sync pass) replaces a radius `<= 0` with the model's runtime
//! bounding sphere, which `model_postprocess_bounding_sphere` (X
//! `0x831F0530`, M `0x140284710`, called first by `model_postprocess`) builds:
//!
//! - radius 0 and centre the origin, then, with a render model, the sphere of
//!   its first `render geometry/compression info` position bounds
//!   (`rectangle3d_bounding_sphere`, X `0x831F0C28`: centre, then distance
//!   to the `(x1, y1, z1)` corner; no padding), the centre moved by the
//!   render model's first node's inverse bind matrix (node +40, a
//!   `real_matrix4x3`), the radius not scaled;
//! - a model with only a collision model keeps radius 0 (the game logs
//!   "objects: object '%s' has a collision model but no bounding radius").
//!
//! Both the radius and the offset are overwritten, the offset even when the
//! model's radius is 0 (with the origin); a negative result is clamped to 0.
//! An object with a stored radius above 0, or with no model, keeps its own.
//! (Ares has neither postprocess: the tag tools' code is not in the runtime
//! it decompiles.)
//!
//! Tag layout notes (both mislabelled in the Reach definitions): the bounds'
//! `position bounds 0` holds `x0 x1 y0` and `position bounds 1` `y1 z0 z1`;
//! a node's thirteen floats from `inverse forward` through `inverse scale`
//! are the engine's `scale, forward, left, up, position` in that order.

use blam_tags::TagStruct;
use blam_tags::math::{RealMatrix4x3, RealPoint3d, RealRectangle3d, RealVector3d};

use crate::geometry::geometry_sampling::object_struct;
use crate::structures::structures::tag_ref_field;
use crate::tag_files::TagProvider;

/// `rectangle3d_bounding_sphere`: the box's centre and the distance from it
/// to the `(x1, y1, z1)` corner, in the game's operation order (M
/// `0x140284710`, inlined).
pub fn rectangle3d_bounding_sphere(r: &RealRectangle3d) -> (RealPoint3d, f32) {
    let c = RealPoint3d { x: (r.x1 + r.x0) * 0.5, y: (r.y0 + r.y1) * 0.5, z: (r.z0 + r.z1) * 0.5 };
    let (dx, dy, dz) = (r.x1 - c.x, r.y1 - c.y, r.z1 - c.z);
    (c, (dy * dy + dx * dx + dz * dz).sqrt())
}

/// `matrix4x3_transform_point` (Ares `math/matrix_math.cpp:574`).
pub fn matrix4x3_transform_point(m: &RealMatrix4x3, p: RealPoint3d) -> RealPoint3d {
    let (x, y, z) = (m.scale * p.x, m.scale * p.y, m.scale * p.z);
    RealPoint3d {
        x: x * m.forward.i + y * m.left.i + z * m.up.i + m.position.x,
        y: x * m.forward.j + y * m.left.j + z * m.up.j + m.position.y,
        z: x * m.forward.k + y * m.left.k + z * m.up.k + m.position.z,
    }
}

/// `model_postprocess_bounding_sphere`: `(centre, radius)` from the render
/// model's first compression bounds and first node's inverse matrix; the
/// origin and 0 without bounds.
pub fn model_bounding_sphere(bounds: Option<&RealRectangle3d>, node0_inverse: Option<&RealMatrix4x3>) -> (RealPoint3d, f32) {
    let Some(bounds) = bounds else { return (RealPoint3d::ZERO, 0.0) };
    let (centre, radius) = rectangle3d_bounding_sphere(bounds);
    (node0_inverse.map_or(centre, |m| matrix4x3_transform_point(m, centre)), radius)
}

/// `object_postprocess`'s bounding rule: the stored `(offset, radius)`, or
/// where the radius is `<= 0` and the object has a model, the model's sphere
/// (`model`: `None` for no model); never below 0.
pub fn object_bounding_sphere(stored_offset: RealPoint3d, stored_radius: f32, model: Option<(RealPoint3d, f32)>) -> (RealPoint3d, f32) {
    let (offset, radius) = match model {
        Some(sphere) if stored_radius <= 0.0 => sphere,
        _ => (stored_offset, stored_radius),
    };
    (offset, if radius <= 0.0 { 0.0 } else { radius })
}

/// A render model's first `render geometry/compression info` position
/// bounds as the rectangle the engine reads (see the module's layout note).
pub fn render_model_compression_bounds(render_model: &TagStruct<'_>) -> Option<RealRectangle3d> {
    let geometry = render_model.field("render geometry")?.as_struct()?;
    let info = geometry.field("compression info")?.as_block()?.iter().next()?;
    let (a, b) = (info.read_point3d("position bounds 0"), info.read_point3d("position bounds 1"));
    Some(RealRectangle3d { x0: a.x, x1: a.y, y0: a.z, y1: b.x, z0: b.y, z1: b.z })
}

/// A render model's first node's inverse bind matrix (node +40) as the
/// engine reads it (see the module's layout note).
pub fn render_model_node0_inverse(render_model: &TagStruct<'_>) -> Option<RealMatrix4x3> {
    let node = render_model.field("nodes")?.as_block()?.iter().next()?;
    let (f, l, u) = (node.read_vec3("inverse forward"), node.read_vec3("inverse left"), node.read_vec3("inverse up"));
    let (p, s) = (node.read_point3d("inverse position"), node.read_real("inverse scale").unwrap_or(0.0));
    let v = [f.i, f.j, f.k, l.i, l.j, l.k, u.i, u.j, u.k, p.x, p.y, p.z, s];
    let vector = |i: usize| RealVector3d { i: v[i], j: v[i + 1], k: v[i + 2] };
    Some(RealMatrix4x3 { scale: v[0], forward: vector(1), left: vector(4), up: vector(7), position: RealPoint3d { x: v[10], y: v[11], z: v[12] } })
}

/// The model's runtime bounding sphere (`model_postprocess_bounding_sphere`)
/// for the `model` tag at `model_path`: the origin and 0 when it has no
/// render model or the render model does not read.
pub fn model_runtime_bounding_sphere(p: &mut dyn TagProvider, model_path: &str) -> (RealPoint3d, f32) {
    let render = match p.read_tag_shared("model", model_path) {
        Ok(tag) => tag_ref_field(&tag.root(), "render model"),
        Err(_) => None,
    };
    let Some(render) = render else { return (RealPoint3d::ZERO, 0.0) };
    let Ok(tag) = p.read_tag_shared(&render.group, &render.path) else { return (RealPoint3d::ZERO, 0.0) };
    let root = tag.root();
    model_bounding_sphere(render_model_compression_bounds(&root).as_ref(), render_model_node0_inverse(&root).as_ref())
}

/// An object definition's `(bounding offset, bounding radius)` after
/// `object_postprocess`. `object`: the definition's object struct (any
/// struct above it: the object struct is found as
/// [`object_struct`] finds it).
pub fn object_postprocess_bounding_sphere(p: &mut dyn TagProvider, object: &TagStruct<'_>) -> (RealPoint3d, f32) {
    let Some(object) = object_struct(*object, 0) else { return (RealPoint3d::ZERO, 0.0) };
    let (offset, radius) = (object.read_point3d("bounding offset"), object.read_real("bounding radius").unwrap_or(0.0));
    let model = if radius <= 0.0 { tag_ref_field(&object, "model").map(|m| model_runtime_bounding_sphere(p, &m.path)) } else { None };
    object_bounding_sphere(offset, radius, model)
}

/// Where a Reach object's bounding radius comes from, read for a definition
/// tag: `(stored radius, offset, radius)`; `None` when the tag does not read.
pub fn object_definition_bounding_sphere(p: &mut dyn TagProvider, group: &str, path: &str) -> Option<(f32, RealPoint3d, f32)> {
    let tag = p.read_tag_shared(group, path).ok()?;
    let root = tag.root();
    let stored = object_struct(root, 0)?.read_real("bounding radius").unwrap_or(0.0);
    let (offset, radius) = object_postprocess_bounding_sphere(p, &root);
    Some((stored, offset, radius))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(x: f32, y: f32, z: f32) -> RealPoint3d {
        RealPoint3d { x, y, z }
    }

    fn identity() -> RealMatrix4x3 {
        RealMatrix4x3 {
            scale: 1.0,
            forward: RealVector3d { i: 1.0, j: 0.0, k: 0.0 },
            left: RealVector3d { i: 0.0, j: 1.0, k: 0.0 },
            up: RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
            position: RealPoint3d::ZERO,
        }
    }

    #[test]
    fn the_box_sphere_reaches_the_max_corner_and_the_node_moves_the_centre() {
        let r = RealRectangle3d { x0: -1.0, x1: 3.0, y0: -2.0, y1: 2.0, z0: 0.0, z1: 2.0 };
        let (c, radius) = rectangle3d_bounding_sphere(&r);
        assert_eq!(c, p(1.0, 0.0, 1.0));
        assert!((radius - 3.0).abs() < 1e-6, "sqrt(4 + 4 + 1) = 3: {radius}");
        // A node that turns +x to +y, doubles and moves by (0, 0, 5): the
        // centre moves, the radius does not scale.
        let m = RealMatrix4x3 {
            scale: 2.0,
            forward: RealVector3d { i: 0.0, j: 1.0, k: 0.0 },
            left: RealVector3d { i: -1.0, j: 0.0, k: 0.0 },
            up: RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
            position: p(0.0, 0.0, 5.0),
        };
        let (moved, same) = model_bounding_sphere(Some(&r), Some(&m));
        assert_eq!(moved, p(0.0, 2.0, 7.0));
        assert_eq!(same, radius);
        assert_eq!(model_bounding_sphere(Some(&r), Some(&identity())).0, c, "control: identity keeps it");
        assert_eq!(model_bounding_sphere(None, Some(&m)), (RealPoint3d::ZERO, 0.0), "no render model: origin, 0");
    }

    #[test]
    fn only_a_radius_at_or_under_zero_takes_the_models_sphere() {
        let model = Some((p(0.0, 0.0, 0.4), 0.45));
        assert_eq!(object_bounding_sphere(p(1.0, 1.0, 1.0), 0.0, model), (p(0.0, 0.0, 0.4), 0.45));
        assert_eq!(object_bounding_sphere(p(1.0, 1.0, 1.0), -2.0, model), (p(0.0, 0.0, 0.4), 0.45));
        assert_eq!(object_bounding_sphere(p(1.0, 1.0, 1.0), 0.3, model), (p(1.0, 1.0, 1.0), 0.3), "control: a stored radius stays");
        assert_eq!(object_bounding_sphere(p(1.0, 1.0, 1.0), -2.0, None), (p(1.0, 1.0, 1.0), 0.0), "no model: clamped, offset kept");
        // A collision-only model: radius 0, the offset overwritten with the origin.
        assert_eq!(object_bounding_sphere(p(1.0, 1.0, 1.0), 0.0, Some((RealPoint3d::ZERO, 0.0))), (RealPoint3d::ZERO, 0.0));
    }

    /// Kit: spartans, elite and warthog store radius 0 (the control); the
    /// loader's rule gives the sphere of each render model's compression
    /// bounds (expected values computed outside the crate, in Python over the
    /// same tags with the engine's formula; node 0 is identity in all three).
    #[test]
    fn kit_bipeds_and_vehicles_get_their_render_models_sphere() {
        use crate::tag_files::BackendTags;
        let Some(tags) = blam_tags::test_kits::kit_tags("BLAM_TEST_HREK") else { return };
        let mut kit = BackendTags::kit_folder(blam_tags::game::GameId::HaloReach, tags, blam_tags::test_kits::definitions_root());
        let cases = [
            ("biped", "objects\\characters\\spartans\\spartans", 0.449_023, [0.013_519, 0.000_053, 0.380_728]),
            ("biped", "objects\\characters\\elite\\elite", 0.599_527, [0.044_366, 0.000_021, 0.416_214]),
            ("vehicle", "objects\\vehicles\\human\\warthog\\warthog", 1.183_607, [-0.046_977, -0.001_589, 0.379_574]),
        ];
        for (group, path, radius, offset) in cases {
            let (stored, o, r) = object_definition_bounding_sphere(&mut kit, group, path).unwrap_or_else(|| panic!("{path} reads"));
            println!("{path}: stored {stored}, offset {o:?}, radius {r}");
            assert_eq!(stored, 0.0, "{path}: the tag stores 0");
            assert!((r - radius).abs() < 1e-5, "{path}: {r} vs {radius}");
            for (a, b) in [o.x, o.y, o.z].into_iter().zip(offset) {
                assert!((a - b).abs() < 1e-5, "{path}: offset {o:?} vs {offset:?}");
            }
        }
    }
}
