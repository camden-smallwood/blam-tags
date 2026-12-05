//! physics_model walkers: the Havok shapes, their parent nodes, and the ragdoll and hinge constraints.

use crate::api::TagStruct;
use crate::file::TagFile;
use crate::geometry::SCALE;
use crate::math::{RealPoint3d, RealQuaternion, RealVector3d};

use super::{
    overlay_skeleton, read_phmo_nodes, JmsBox, JmsCapsule, JmsConvex, JmsError, JmsFile,
    JmsHinge, JmsMaterial, JmsNode, JmsRagdoll, JmsSphere,
};

fn read_phmo_materials(root: &TagStruct<'_>) -> Result<Vec<JmsMaterial>, JmsError> {
    let block = root.field_path("materials").and_then(|f| f.as_block())
        .ok_or(JmsError::MissingField("materials"))?;
    let mut out = Vec::with_capacity(block.len());
    for i in 0..block.len() {
        let m = block.element(i).unwrap();
        let name = m.read_string_id("name").unwrap_or_default();
        // physics_model materials carry a separate `global material
        // name` but the JMS material_name slot is the same name,
        // matching TagTool's 1:1 copy.
        out.push(JmsMaterial {
            name: name.clone(),
            material_name: name,
        });
    }
    Ok(out)
}

/// Each rigid_body references one shape via `(shape_type, shape)`.
/// Build a map keyed by (shape_type_value, shape_index) → node_index
/// so the per-shape walks can attach each shape to the right node.
/// Shape-type enum values verified by inspecting H3 phmo tags:
/// 0=sphere, 1=pill (=capsule), 2=box, 3=triangle, 4=polyhedron,
/// 14=list, 15=mopp. See `SHAPE_TYPE_*` constants below.
///
/// A rigid body may name a **container** rather than a leaf: a `list`
/// directly, or a `mopp` (Havok's compiled bounding-volume tree) that
/// wraps one. The leaves inside it belong to that body's node just as a
/// directly-named shape would, so containers are expanded here — without
/// it, every shape reachable only through a list came out unparented
/// (`parent = -1`). That is the common case, not an edge: the Pelican's
/// whole hull is 38 polyhedra behind one mopp, and across Halo Reach
/// 4039 of 5022 polyhedra sit behind a list.
pub(super) fn build_phmo_parent_lookup(root: &TagStruct<'_>) -> std::collections::HashMap<(i64, i64), i32> {
    let mut out = std::collections::HashMap::new();
    let Some(rbs) = root.field_path("rigid bodies").and_then(|f| f.as_block()) else { return out; };

    // `list shapes` is one flat block that every list slices in order —
    // there is no start index on a list, only a child count, so a list's
    // slice starts at the running sum of the counts before it. Verified
    // across Halo Reach and Halo 3: of the 37 and 31 physics models with
    // more than one list, none fails to tile the block this way.
    let lists = root.field_path("lists").and_then(|f| f.as_block());
    let mut list_slices: Vec<(usize, usize)> = Vec::new();
    if let Some(lists) = lists.as_ref() {
        let mut start = 0usize;
        for i in 0..lists.len() {
            let count = lists
                .element(i)
                .and_then(|e| e.read_int_any("child shapes size"))
                .unwrap_or(0)
                .max(0) as usize;
            list_slices.push((start, count));
            start += count;
        }
    }
    let mopp_list: Vec<i32> = match root.field_path("mopps").and_then(|f| f.as_block()) {
        Some(mopps) => (0..mopps.len())
            .map(|i| {
                mopps
                    .element(i)
                    .map(|e| e.read_block_index("list") as i32)
                    .unwrap_or(-1)
            })
            .collect(),
        None => Vec::new(),
    };
    let list_shapes = root.field_path("list shapes").and_then(|f| f.as_block());

    for i in 0..rbs.len() {
        let rb = rbs.element(i).unwrap();
        let node_idx = rb.read_int_any("node").map(|v| v as i32).unwrap_or(-1);
        let Some(sr) = rb.field("shape reference").and_then(|f| f.as_struct()) else { continue; };
        let Some(shape_type) = shape_type_key(&sr) else { continue; };
        let Some(shape_idx) = sr.read_int_any("shape") else { continue; };

        // Breadth-first through containers. `seen` guards a malformed tag
        // whose lists cycle; real ones nest at most one level deep.
        let mut seen = std::collections::HashSet::new();
        let mut pending = vec![(shape_type, shape_idx as i64)];
        while let Some((ty, idx)) = pending.pop() {
            if !seen.insert((ty, idx)) {
                continue;
            }
            out.insert((ty, idx), node_idx);
            let list = match ty {
                SHAPE_TYPE_LIST => idx,
                // A negative mopp index names no mopp; clamping it to 0 would
                // hang another body's children here.
                SHAPE_TYPE_MOPP => usize::try_from(idx)
                    .ok()
                    .and_then(|i| mopp_list.get(i))
                    .copied()
                    .unwrap_or(-1) as i64,
                _ => continue,
            };
            if list < 0 {
                continue;
            }
            let Some((start, count)) = list_slices.get(list as usize).copied() else { continue };
            let Some(shapes) = list_shapes.as_ref() else { continue };
            for k in start..(start + count).min(shapes.len()) {
                let Some(child) = shapes
                    .element(k)
                    .and_then(|e| e.field("shape reference").and_then(|f| f.as_struct()))
                else {
                    continue;
                };
                let (Some(cty), Some(cidx)) = (shape_type_key(&child), child.read_int_any("shape"))
                else {
                    continue;
                };
                pending.push((cty, cidx as i64));
            }
        }
    }
    out
}

fn parent_for(parent_lookup: &std::collections::HashMap<(i64, i64), i32>, shape_type: i64, idx: usize) -> i32 {
    parent_lookup.get(&(shape_type, idx as i64)).copied().unwrap_or(-1)
}

const SHAPE_TYPE_SPHERE: i64 = 0;

const SHAPE_TYPE_PILL: i64 = 1;

const SHAPE_TYPE_BOX: i64 = 2;

pub(super) const SHAPE_TYPE_POLYHEDRON: i64 = 4;

/// Havok `hkpListShape` — a bag of child shapes, sliced out of the flat
/// `list shapes` block.
pub(super) const SHAPE_TYPE_LIST: i64 = 14;

/// Havok `hkpMoppBvTreeShape` — a compiled BV tree wrapping a list.
const SHAPE_TYPE_MOPP: i64 = 15;

/// A gen3 shape reference's `shape type`, resolved by option name, as the
/// key the shape walks use. The keys stay the stored values because Halo 2's
/// rigid bodies carry their shape reference in bytes the schema does not
/// name, so its walk can only read the number. A type no walk reads
/// (triangle, multi sphere) is `None`.
fn shape_type_key(shape_reference: &TagStruct<'_>) -> Option<i64> {
    Some(match shape_reference.read_enum_option("shape type")?.as_str() {
        "sphere" => SHAPE_TYPE_SPHERE,
        "pill" => SHAPE_TYPE_PILL,
        "box" => SHAPE_TYPE_BOX,
        "polyhedron" => SHAPE_TYPE_POLYHEDRON,
        "list" => SHAPE_TYPE_LIST,
        "mopp" => SHAPE_TYPE_MOPP,
        _ => return None,
    })
}

pub(super) fn read_phmo_spheres(root: &TagStruct<'_>, parents: &std::collections::HashMap<(i64, i64), i32>) -> Vec<JmsSphere> {
    let Some(block) = root.field_path("spheres").and_then(|f| f.as_block()) else { return Vec::new(); };
    let mut out = Vec::with_capacity(block.len());
    for i in 0..block.len() {
        let s = block.element(i).unwrap();
        let base = match s.field("base").and_then(|f| f.as_struct()) { Some(b) => b, None => continue };
        // Neither the radius nor the centre is on the sphere element itself.
        // `spheres_block_struct` is `base`, then `sphere shape` (a
        // `havok_convex_shape_struct`, which holds `radius`), then `translate
        // shape`, which holds `translation`. `TagStruct::field` does not descend
        // into a sub-struct, so reading `radius` off the element found nothing and
        // defaulted: every gen3 physics sphere exported with radius 0 at the node
        // origin, and a tag with a hundred spheres exported a hundred points. The
        // comment here used to name a path that does not exist (`sphere/radius`).
        // Pills (`capsule shape/radius`) and boxes (`box shape/radius`) already
        // reach through their own sub-structs; the H2 reader is correct because H2
        // stores its spheres flat.
        //
        // There is still no per-shape rotation: `translate shape` carries a
        // translation and nothing else, so identity is the right answer, not a
        // placeholder.
        let radius = s
            .field("sphere shape")
            .and_then(|shape| shape.as_struct())
            .and_then(|shape| shape.read_real("radius"))
            .unwrap_or(0.0)
            * SCALE;
        let translation = s
            .field("translate shape")
            .and_then(|shape| shape.as_struct())
            .map(|shape| shape.read_vec3("translation").as_point() * SCALE)
            .unwrap_or(RealPoint3d::ZERO);
        out.push(JmsSphere {
            name: base.read_string_id("name").unwrap_or_default(),
            parent: parent_for(parents, SHAPE_TYPE_SPHERE, i),
            material: base.read_int_any("material").map(|v| v as i32).unwrap_or(0),
            rotation: RealQuaternion::IDENTITY,
            translation,
            radius,
        });
    }
    out
}

fn read_phmo_boxes(root: &TagStruct<'_>, parents: &std::collections::HashMap<(i64, i64), i32>) -> Vec<JmsBox> {
    let Some(block) = root.field_path("boxes").and_then(|f| f.as_block()) else { return Vec::new(); };
    let mut out = Vec::with_capacity(block.len());
    for i in 0..block.len() {
        let b = block.element(i).unwrap();
        let base = match b.field("base").and_then(|f| f.as_struct()) { Some(s) => s, None => continue };
        let cts = match b.field("convex transform shape").and_then(|f| f.as_struct()) { Some(c) => c, None => continue };
        // The box-specific half_extents lives at top-level on the
        // box block (sibling to `box shape`), as `half extents` —
        // 3-vec3 in world units. The Havok convex skin-width radius
        // is at `box shape/radius`. H3's Tool takes that radius off each
        // half of the JMS box before storing it, so the shell Havok adds
        // back lands on the authored faces (`tool.exe` `sub_1400CEA40`:
        // `half = max(half − radius, radius)`), and the side is recovered
        // by adding it again (typically 0.0164 wu = 1.64cm, the standard
        // Halo convex radius). JMS dimension formula:
        //   side = (half_extent + radius) × 2 × 100
        let half = b.read_vec3("half extents");
        let convex_radius = b.field("box shape").and_then(|f| f.as_struct())
            .and_then(|bs| bs.read_real("radius"))
            .unwrap_or(0.0);
        out.push(JmsBox {
            name: base.read_string_id("name").unwrap_or_default(),
            parent: parent_for(parents, SHAPE_TYPE_BOX, i),
            material: base.read_int_any("material").map(|v| v as i32).unwrap_or(0),
            rotation: rotation_from_basis(&cts),
            translation: cts.read_vec3("translation").as_point() * SCALE,
            width:  (half.i + convex_radius) * 2.0 * SCALE,
            length: (half.j + convex_radius) * 2.0 * SCALE,
            height: (half.k + convex_radius) * 2.0 * SCALE,
        });
    }
    out
}

fn read_phmo_pills(root: &TagStruct<'_>, parents: &std::collections::HashMap<(i64, i64), i32>) -> Vec<JmsCapsule> {
    let Some(block) = root.field_path("pills").and_then(|f| f.as_block()) else { return Vec::new(); };
    let mut out = Vec::with_capacity(block.len());
    for i in 0..block.len() {
        let p = block.element(i).unwrap();
        let base = match p.field("base").and_then(|f| f.as_struct()) { Some(s) => s, None => continue };
        // Pill radius lives at `capsule shape/radius` (sibling to
        // `capsule shape/base`, which is a generic Havok shape base).
        let radius = p.field("capsule shape").and_then(|f| f.as_struct())
            .and_then(|cs| cs.read_real("radius"))
            .unwrap_or(0.0);
        let bottom = p.read_vec3("bottom");
        let top = p.read_vec3("top");
        // A pill is stored as its two end centres. JMS gives it an origin and an
        // orientation instead: the origin is the tip of the bottom cap, one
        // radius beyond `bottom` along the axis, and the body runs from there
        // for `height + 2 * radius`.
        let anchor = pill_anchor(bottom, top, radius);
        let height = (top - bottom).length() * SCALE;
        // The consumer builds the pill along its own local +Z from that origin
        // — both the Blender toolset and Foundry create a depth-2 cylinder,
        // push it to z = 0..2, and scale z by `radius + height / 2`. So the
        // rotation has to carry local +Z onto `top - bottom`. Carrying -Z onto
        // it instead (which is what reading TagTool's `QuaternionFromVector`
        // as a +Z alignment amounts to) points every pill backwards out of its
        // own anchor, displacing it by its full length: the flood tank's legs
        // and lower arm ended up below the floor and its upper arm out beside
        // the body.
        let axis = top - bottom;
        let rot = RealQuaternion::shortest_arc(
            RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
            axis,
        );
        out.push(JmsCapsule {
            name: base.read_string_id("name").unwrap_or_default(),
            parent: parent_for(parents, SHAPE_TYPE_PILL, i),
            material: base.read_int_any("material").map(|v| v as i32).unwrap_or(0),
            rotation: rot,
            translation: anchor.as_point() * SCALE,
            height,
            radius: radius * SCALE,
        });
    }
    out
}

/// How many `polyhedron four vectors` elements a polyhedron owns,
/// starting at `offset` in a block of `available` elements. The size is
/// read from the tag, so a negative one counts as none and one running
/// past the block stops at its end: either would otherwise loop for
/// close to `usize::MAX` iterations or overflow the running offset.
pub(super) fn four_vector_run(size: Option<i128>, offset: usize, available: usize) -> usize {
    let size = size.unwrap_or(0).max(0);
    let size = usize::try_from(size).unwrap_or(usize::MAX);
    size.min(available.saturating_sub(offset))
}

fn read_phmo_polyhedra(root: &TagStruct<'_>, parents: &std::collections::HashMap<(i64, i64), i32>) -> Vec<JmsConvex> {
    let Some(block) = root.field_path("polyhedra").and_then(|f| f.as_block()) else { return Vec::new(); };
    let four_vectors = root.field_path("polyhedron four vectors").and_then(|f| f.as_block());
    let mut out = Vec::with_capacity(block.len());
    let mut fv_offset: usize = 0;
    for i in 0..block.len() {
        let p = block.element(i).unwrap();
        // `four vectors size` is at the polyhedron top level, not
        // inside `polyhedron shape` (which only carries base + radius).
        let fv_size = four_vector_run(
            p.read_int_any("four vectors size"),
            fv_offset,
            four_vectors.as_ref().map_or(0, |b| b.len()),
        );
        // A polyhedron that is skipped still owns its run of four-vectors,
        // so the offset moves past it before anything can skip.
        let run_start = fv_offset;
        fv_offset += fv_size;
        let Some(base) = p.field("base").and_then(|f| f.as_struct()) else { continue };
        let fv_offset = run_start;
        let mut verts: Vec<RealPoint3d> = Vec::new();
        if let Some(fvb) = &four_vectors {
            for k in 0..fv_size {
                let Some(fv) = fvb.element(fv_offset + k) else { continue };
                let xv = fv.read_vec3("four vectors x");
                let yv = fv.read_vec3("four vectors y");
                let zv = fv.read_vec3("four vectors z");
                let xw = fv.read_real("havok w four vectors x").unwrap_or(0.0);
                let yw = fv.read_real("havok w four vectors y").unwrap_or(0.0);
                let zw = fv.read_real("havok w four vectors z").unwrap_or(0.0);
                // 4 vertices packed: (x.i, y.i, z.i), (x.j, y.j, z.j),
                // (x.k, y.k, z.k), (x_w, y_w, z_w)
                verts.push(RealPoint3d { x: xv.i, y: yv.i, z: zv.i } * SCALE);
                verts.push(RealPoint3d { x: xv.j, y: yv.j, z: zv.j } * SCALE);
                verts.push(RealPoint3d { x: xv.k, y: yv.k, z: zv.k } * SCALE);
                verts.push(RealPoint3d { x: xw, y: yw, z: zw } * SCALE);
            }
        }
        // Dedupe duplicates (the 4-vector packing left padding when
        // the actual vertex count isn't a multiple of 4).
        let mut seen = std::collections::HashSet::new();
        verts.retain(|v| {
            let key = (v.x.to_bits(), v.y.to_bits(), v.z.to_bits());
            seen.insert(key)
        });
        // Polyhedron transform is identity — vertices are absolute.
        out.push(JmsConvex {
            name: base.read_string_id("name").unwrap_or_default(),
            parent: parent_for(parents, SHAPE_TYPE_POLYHEDRON, i),
            material: base.read_int_any("material").map(|v| v as i32).unwrap_or(0),
            rotation: RealQuaternion::IDENTITY,
            translation: RealPoint3d::ZERO,
            vertices: verts,
        });
    }
    out
}

/// A JMS pill's origin: the tip of its bottom cap, one radius beyond
/// `bottom` away from `top`. A pill whose ends coincide is a sphere with no
/// axis; its rotation comes out as the identity, so the body runs up local
/// +Z and the tip is one radius below `bottom`. Without that the origin
/// stayed at the cap's centre and the sphere sat a radius too high.
pub(super) fn pill_anchor(bottom: RealVector3d, top: RealVector3d, radius: f32) -> RealVector3d {
    let dir = bottom - top;
    let unit = if dir.length_squared() > 0.0 {
        dir.normalized()
    } else {
        RealVector3d { i: 0.0, j: 0.0, k: -1.0 }
    };
    bottom + unit * radius
}

/// Build the `(shape_type, shape_index) → node` map from the H2
/// `rigid bodies` block. Each rigid body carries its node index plus a
/// shape reference our generated def exposes only as an unnamed pointer
/// field — read it straight from the element bytes: `shape_type` is the
/// i16 at +56 and `shape_index` the i16 at +58 (the v1/144-byte rigid
/// body layout). Skips bodies whose element is too short (older v0).
/// Returns `(map, default_node)`. `default_node` is the lone rigid
/// body's node when there is exactly one — for scenery whose shapes are
/// wrapped in a list/mopp (type 14/15), the child shapes are runtime
/// havok pointers not modeled on disk, so the shape-ref map can't reach
/// them; but a single-rigid-body model's shapes all belong to that one
/// node, so it's the correct fallback. Multi-body models leave it `-1`.
fn build_h2_shape_parent_map(root: &TagStruct<'_>) -> (std::collections::HashMap<(i64, i64), i32>, i32) {
    let mut out = std::collections::HashMap::new();
    let Some(rbs) = root.field_path("rigid bodies").and_then(|f| f.as_block()) else { return (out, -1); };
    let mut nodes_seen: std::collections::HashSet<i32> = std::collections::HashSet::new();
    for i in 0..rbs.len() {
        let rb = rbs.element(i).unwrap();
        let node = rb.read_int_any("node").map(|v| v as i32).unwrap_or(-1);
        nodes_seen.insert(node);
        let raw = rb.raw();
        if raw.len() < 60 { continue; }
        let shape_type = i16::from_le_bytes([raw[56], raw[57]]) as i64;
        let shape_index = i16::from_le_bytes([raw[58], raw[59]]) as i64;
        if shape_index >= 0 {
            out.insert((shape_type, shape_index), node);
        }
    }
    let default_node = if nodes_seen.len() == 1 { *nodes_seen.iter().next().unwrap() } else { -1 };
    (out, default_node)
}

/// Parent-node index + name for a Halo 2 shape: prefer the rigid-body
/// shape reference (`(shape_type, index) → node`); fall back to matching
/// the shape's `name` string_id against the node names (works for
/// character ragdolls whose shapes carry bone names).
fn h2_shape_parent(
    s: &TagStruct<'_>,
    shape_type: i64,
    index: usize,
    parent_map: &std::collections::HashMap<(i64, i64), i32>,
    name_to_node: &std::collections::HashMap<String, i32>,
    default_node: i32,
) -> (String, i32) {
    let name = s.read_string_id("name").unwrap_or_default();
    let parent = parent_map.get(&(shape_type, index as i64)).copied()
        .or_else(|| name_to_node.get(&name).copied())
        .unwrap_or(default_node);
    (name, parent)
}

fn read_phmo_h2_spheres(root: &TagStruct<'_>, parent_map: &std::collections::HashMap<(i64, i64), i32>, name_to_node: &std::collections::HashMap<String, i32>, default_node: i32) -> Vec<JmsSphere> {
    let Some(block) = root.field_path("spheres").and_then(|f| f.as_block()) else { return Vec::new(); };
    let mut out = Vec::with_capacity(block.len());
    for i in 0..block.len() {
        let s = block.element(i).unwrap();
        let (name, parent) = h2_shape_parent(&s, SHAPE_TYPE_SPHERE, i, parent_map, name_to_node, default_node);
        out.push(JmsSphere {
            name,
            parent,
            material: s.read_int_any("material").map(|v| v as i32).unwrap_or(0),
            rotation: rotation_from_basis(&s),
            translation: s.read_vec3("translation").as_point() * SCALE,
            radius: s.read_real("radius").unwrap_or(0.0) * SCALE,
        });
    }
    out
}

pub(super) fn read_phmo_h2_boxes(root: &TagStruct<'_>, parent_map: &std::collections::HashMap<(i64, i64), i32>, name_to_node: &std::collections::HashMap<String, i32>, default_node: i32) -> Vec<JmsBox> {
    let Some(block) = root.field_path("boxes").and_then(|f| f.as_block()) else { return Vec::new(); };
    let mut out = Vec::with_capacity(block.len());
    for i in 0..block.len() {
        let b = block.element(i).unwrap();
        let (name, parent) = h2_shape_parent(&b, SHAPE_TYPE_BOX, i, parent_map, name_to_node, default_node);
        // Flat layout: `half extents` + convex skin `radius` + the
        // `rotation i/j/k` + `translation` are all on the box block.
        //
        // Unlike H3, H2's Tool does not take the convex radius off the
        // box: its box import (`halo2_mcc_tool.exe` `sub_45E271`) builds
        // the `hkBoxShape` straight from half the JMS dimensions. So the
        // side is the stored half extent doubled, with no radius added
        // back. The shipped elevator_lockout box is 120 × 160 × 20 in its
        // source JMS and stores half extents 0.6, 0.8, 0.1.
        let half = b.read_vec3("half extents");
        out.push(JmsBox {
            name,
            parent,
            material: b.read_int_any("material").map(|v| v as i32).unwrap_or(0),
            rotation: rotation_from_basis(&b),
            translation: b.read_vec3("translation").as_point() * SCALE,
            width:  half.i * 2.0 * SCALE,
            length: half.j * 2.0 * SCALE,
            height: half.k * 2.0 * SCALE,
        });
    }
    out
}

fn read_phmo_h2_pills(root: &TagStruct<'_>, parent_map: &std::collections::HashMap<(i64, i64), i32>, name_to_node: &std::collections::HashMap<String, i32>, default_node: i32) -> Vec<JmsCapsule> {
    let Some(block) = root.field_path("pills").and_then(|f| f.as_block()) else { return Vec::new(); };
    let mut out = Vec::with_capacity(block.len());
    for i in 0..block.len() {
        let p = block.element(i).unwrap();
        let (name, parent) = h2_shape_parent(&p, SHAPE_TYPE_PILL, i, parent_map, name_to_node, default_node);
        let radius = p.read_real("radius").unwrap_or(0.0);
        let bottom = p.read_vec3("bottom");
        let top = p.read_vec3("top");
        // Same anchor/orientation math as the H3 pill reader — local +Z runs
        // from the bottom cap's tip toward `top`.
        let anchor = pill_anchor(bottom, top, radius);
        let height = (top - bottom).length() * SCALE;
        let rot = RealQuaternion::shortest_arc(
            RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
            top - bottom,
        );
        out.push(JmsCapsule {
            name,
            parent,
            material: p.read_int_any("material").map(|v| v as i32).unwrap_or(0),
            rotation: rot,
            translation: anchor.as_point() * SCALE,
            height,
            radius: radius * SCALE,
        });
    }
    out
}

fn read_phmo_h2_polyhedra(root: &TagStruct<'_>, parent_map: &std::collections::HashMap<(i64, i64), i32>, name_to_node: &std::collections::HashMap<String, i32>, default_node: i32) -> Vec<JmsConvex> {
    let Some(block) = root.field_path("polyhedra").and_then(|f| f.as_block()) else { return Vec::new(); };
    // H2 keeps the packed Havok four-vectors in the top-level
    // `polyhedron four vectors` block (like H3), each polyhedron's
    // `four vectors size` advancing a running offset. NOTE: H2 only
    // names the x/y/z vec3 of each four-vector group — the 4th packed
    // vertex (the Havok `w` lane) sits in unnamed skip bytes, so we
    // recover 3 of every 4 hull vertices. Polyhedra are rare in phmo
    // (most shapes are sphere/pill/box); the convex hull is slightly
    // under-sampled but positioned correctly.
    let four_vectors = root.field_path("polyhedron four vectors").and_then(|f| f.as_block());
    let mut out = Vec::with_capacity(block.len());
    let mut fv_offset: usize = 0;
    for i in 0..block.len() {
        let p = block.element(i).unwrap();
        let (name, parent) = h2_shape_parent(&p, SHAPE_TYPE_POLYHEDRON, i, parent_map, name_to_node, default_node);
        let fv_size = four_vector_run(
            p.read_int_any("four vectors size"),
            fv_offset,
            four_vectors.as_ref().map_or(0, |b| b.len()),
        );
        let mut verts: Vec<RealPoint3d> = Vec::new();
        if let Some(fvb) = &four_vectors {
            for k in 0..fv_size {
                let Some(fv) = fvb.element(fv_offset + k) else { continue };
                let xv = fv.read_vec3("four vectors x");
                let yv = fv.read_vec3("four vectors y");
                let zv = fv.read_vec3("four vectors z");
                verts.push(RealPoint3d { x: xv.i, y: yv.i, z: zv.i } * SCALE);
                verts.push(RealPoint3d { x: xv.j, y: yv.j, z: zv.j } * SCALE);
                verts.push(RealPoint3d { x: xv.k, y: yv.k, z: zv.k } * SCALE);
            }
        }
        let mut seen = std::collections::HashSet::new();
        verts.retain(|v| seen.insert((v.x.to_bits(), v.y.to_bits(), v.z.to_bits())));
        out.push(JmsConvex {
            name,
            parent,
            material: p.read_int_any("material").map(|v| v as i32).unwrap_or(0),
            rotation: RealQuaternion::IDENTITY,
            translation: RealPoint3d::ZERO,
            vertices: verts,
        });
        fv_offset += fv_size;
    }
    out
}

fn read_phmo_ragdolls(root: &TagStruct<'_>) -> Vec<JmsRagdoll> {
    let Some(block) = root.field_path("ragdoll constraints").and_then(|f| f.as_block()) else { return Vec::new(); };
    let mut out = Vec::with_capacity(block.len());
    for i in 0..block.len() {
        let r = block.element(i).unwrap();
        let bodies = match r.field("constraint bodies").and_then(|f| f.as_struct()) { Some(b) => b, None => continue };
        let (a_rot, a_trans) = constraint_frame(&bodies, "a");
        let (b_rot, b_trans) = constraint_frame(&bodies, "b");
        out.push(JmsRagdoll {
            name: bodies.read_string_id("name").unwrap_or_default(),
            attached: bodies.read_int_any("node a").map(|v| v as i32).unwrap_or(-1),
            referenced: bodies.read_int_any("node b").map(|v| v as i32).unwrap_or(-1),
            // TagTool negates the ragdoll-derived quat — verified
            // against the masterchief embedded source: e.g. b_head's
            // tag matrix gives q=(0.6995, 0.1043, 0.1043, 0.6995),
            // source has (-0.6995, -0.1043, -0.1043, -0.6995).
            attached_rotation: -a_rot,
            attached_translation: a_trans,
            referenced_rotation: -b_rot,
            referenced_translation: b_trans,
            min_twist: r.read_real("min twist").unwrap_or(0.0),
            max_twist: r.read_real("max twist").unwrap_or(0.0),
            min_cone: r.read_real("min cone").unwrap_or(0.0),
            max_cone: r.read_real("max cone").unwrap_or(0.0),
            min_plane: r.read_real("min plane").unwrap_or(0.0),
            max_plane: r.read_real("max plane").unwrap_or(0.0),
            // The schema field carries a typo in MCC — `max friciton torque`.
            friction_limit: r.read_real("max friciton torque")
                .or_else(|| r.read_real("max friction torque"))
                .unwrap_or(0.0),
        });
    }
    out
}

fn read_phmo_hinges(root: &TagStruct<'_>, limited: bool) -> Vec<JmsHinge> {
    let block_name = if limited { "limited hinge constraints" } else { "hinge constraints" };
    let Some(block) = root.field_path(block_name).and_then(|f| f.as_block()) else { return Vec::new(); };
    let mut out = Vec::with_capacity(block.len());
    for i in 0..block.len() {
        let h = block.element(i).unwrap();
        let bodies = match h.field("constraint bodies").and_then(|f| f.as_struct()) { Some(b) => b, None => continue };
        let (a_rot, a_trans) = constraint_frame(&bodies, "a");
        let (b_rot, b_trans) = constraint_frame(&bodies, "b");
        out.push(JmsHinge {
            name: bodies.read_string_id("name").unwrap_or_default(),
            body_a: bodies.read_int_any("node a").map(|v| v as i32).unwrap_or(-1),
            body_b: bodies.read_int_any("node b").map(|v| v as i32).unwrap_or(-1),
            // Hinges (per TagTool) are NOT negated — only ragdolls.
            a_rotation: a_rot,
            a_translation: a_trans,
            b_rotation: b_rot,
            b_translation: b_trans,
            is_limited: if limited { 1 } else { 0 },
            friction_limit: h.read_real("limit friction").unwrap_or(0.0),
            min_angle: h.read_real("limit min angle").unwrap_or(0.0),
            max_angle: h.read_real("limit max angle").unwrap_or(0.0),
        });
    }
    out
}

/// Build (rotation_quat, translation) from a constraint frame's
/// `<side> forward / left / up / position` vectors. Side is `"a"` or
/// `"b"`. Matches Foundry's column-major construction
/// (connected_geometry.py:689-694): forward in column 0, left in
/// column 1, up in column 2.
fn constraint_frame(bodies: &TagStruct<'_>, side: &str) -> (RealQuaternion, RealPoint3d) {
    // Schema: forward/left/up are `real_vector_3d`, position is `real_point_3d`.
    let f = bodies.read_vec3(&format!("{side} forward"));
    let l = bodies.read_vec3(&format!("{side} left"));
    let u = bodies.read_vec3(&format!("{side} up"));
    let p = bodies.read_point3d(&format!("{side} position"));
    let rot = RealQuaternion::from_basis_columns(f, l, u);
    (rot, p * SCALE)
}

/// Build a quaternion from a shape's `rotation i/j/k`, which are the
/// rotation matrix's three *columns*: forward, left and up.
///
/// That is what Tool stores. Its box import turns the JMS quaternion into
/// a `real_matrix4x3` whose forward is column 0 of the quaternion's
/// matrix (H3 `tool.exe` `sub_14090F760`), then copies forward, left and
/// up into the `hkTransform`'s three rotation vectors in that order
/// (`sub_14091AEB0`, H2 `sub_6ED270` likewise); Havok's `hkRotation` is
/// column-major. The importer writes the same columns
/// (`RealQuaternion::to_basis_columns`). Reading them as rows, as this
/// once did, handed back every rotated box with its rotation inverted.
fn rotation_from_basis(cts: &TagStruct<'_>) -> RealQuaternion {
    RealQuaternion::from_basis_columns(
        cts.read_vec3("rotation i"),
        cts.read_vec3("rotation j"),
        cts.read_vec3("rotation k"),
    )
}

impl JmsFile {
    /// Walk a parsed `physics_model` tag and reconstruct the JMS
    /// scene from its Havok shape primitives + ragdoll/hinge
    /// constraints. Without a skeleton, the emitted nodes carry
    /// only names + tree links (identity transforms) — pass a
    /// render_model-derived skeleton via
    /// [`Self::from_physics_model_with_skeleton`] to populate
    /// world-space bind-pose transforms for the JMS importer.
    pub fn from_physics_model(tag: &TagFile) -> Result<Self, JmsError> {
        Self::build_physics_model(tag, None)
    }

    /// Same as [`Self::from_physics_model`] but layers the supplied
    /// skeleton's world-space transforms onto the phmo's nodes,
    /// matched by name. Bones not found in the skeleton stay at
    /// identity. Use the skeleton from a sibling `render_model`
    /// (via `JmsFile::from_render_model`).
    pub fn from_physics_model_with_skeleton(
        tag: &TagFile,
        skeleton: &[JmsNode],
    ) -> Result<Self, JmsError> {
        Self::build_physics_model(tag, Some(skeleton))
    }

    fn build_physics_model(tag: &TagFile, skeleton: Option<&[JmsNode]>) -> Result<Self, JmsError> {
        let root = tag.root();
        let mut nodes = read_phmo_nodes(&root)?;
        if let Some(skel) = skeleton {
            overlay_skeleton(&mut nodes, skel);
        }
        let materials = read_phmo_materials(&root)?;
        let parent_lookup = build_phmo_parent_lookup(&root);
        let spheres = read_phmo_spheres(&root, &parent_lookup);
        let boxes = read_phmo_boxes(&root, &parent_lookup);
        let capsules = read_phmo_pills(&root, &parent_lookup);
        let convex_shapes = read_phmo_polyhedra(&root, &parent_lookup);
        let ragdolls = read_phmo_ragdolls(&root);
        let mut hinges = read_phmo_hinges(&root, false);
        hinges.extend(read_phmo_hinges(&root, true));
        Ok(Self {
            nodes,
            materials,
            spheres,
            boxes,
            capsules,
            convex_shapes,
            ragdolls,
            hinges,
            ..Default::default()
        })
    }

    /// Reconstruct the JMS from a Halo 2 `physics_model`. Same shape
    /// set as H3 (spheres / pills / boxes / polyhedra + ragdoll/hinge
    /// constraints) but H2 stores each shape FLAT (name / material /
    /// radius / transform directly on the shape block, with no `base` /
    /// `box shape` / `capsule shape` substructs) and references nodes by
    /// the shape's `name` string_id matching a node name (its rigid
    /// bodies carry no shape reference). Constraints, nodes and
    /// materials reuse the shared phmo readers.
    pub fn from_physics_model_h2(tag: &TagFile) -> Result<Self, JmsError> {
        Self::build_physics_model_h2(tag, None)
    }

    /// Same as [`Self::from_physics_model_h2`] but overlays the supplied
    /// skeleton's world-space transforms onto the phmo nodes (matched by
    /// name), exactly like [`Self::from_physics_model_with_skeleton`].
    pub fn from_physics_model_h2_with_skeleton(
        tag: &TagFile,
        skeleton: &[JmsNode],
    ) -> Result<Self, JmsError> {
        Self::build_physics_model_h2(tag, Some(skeleton))
    }

    fn build_physics_model_h2(tag: &TagFile, skeleton: Option<&[JmsNode]>) -> Result<Self, JmsError> {
        let root = tag.root();
        let mut nodes = read_phmo_nodes(&root)?;
        if let Some(skel) = skeleton {
            overlay_skeleton(&mut nodes, skel);
        }
        let materials = read_phmo_materials(&root)?;
        // Primary parenting: each H2 rigid_body carries node + a
        // (shape_type, shape_index) reference — the same scheme the H3
        // reader uses. Our generated def leaves that 4-byte reference as
        // an unnamed pointer field, so read it from the element bytes
        // (shape_type @ +56, shape_index @ +58 in the v1/144-byte rigid
        // body; verified against masterchief). Map (type, index) → node.
        // Falls back to name-matching (shape name == bone name) when the
        // reference is unavailable (e.g. an older v0 rigid-body layout).
        let (parent_map, default_node) = build_h2_shape_parent_map(&root);
        let name_to_node: std::collections::HashMap<String, i32> = nodes.iter()
            .enumerate().map(|(i, n)| (n.name.clone(), i as i32)).collect();
        let spheres = read_phmo_h2_spheres(&root, &parent_map, &name_to_node, default_node);
        let boxes = read_phmo_h2_boxes(&root, &parent_map, &name_to_node, default_node);
        let capsules = read_phmo_h2_pills(&root, &parent_map, &name_to_node, default_node);
        let convex_shapes = read_phmo_h2_polyhedra(&root, &parent_map, &name_to_node, default_node);
        let ragdolls = read_phmo_ragdolls(&root);
        let mut hinges = read_phmo_hinges(&root, false);
        hinges.extend(read_phmo_hinges(&root, true));
        Ok(Self {
            nodes,
            materials,
            spheres,
            boxes,
            capsules,
            convex_shapes,
            ragdolls,
            hinges,
            ..Default::default()
        })
    }
}
