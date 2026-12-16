//! The Unreal-to-classic bake both Campaign Evolved exporters share.
//!
//! [`crate::JmsFile::from_ue_meshes`] and
//! [`crate::render_model::RenderModel::from_ue_meshes`] place the same three
//! kinds of Unreal mesh on a classic `skeleton_model`: skinned skeletal meshes
//! re-targeted from their own bind pose onto the tag skeleton, rigid static
//! pieces riding a bone, and MetaHuman face meshes posed on a foreign rig.
//! [`bake_ue_parts`] does that once, in whatever unit the caller's skeleton is
//! in (JMS units or world units), and returns each part's placed vertices and
//! its sections; each exporter then writes its own format from them.
//!
//! The Unreal-to-classic space conversion lives here too: Unreal is
//! centimetres and left-handed (Y right), the classic pipeline right-handed
//! (Y left), so positions are scaled and mirrored across Y and normals
//! mirrored.

use std::collections::HashMap;

use crate::iostore::asset::skeletal_mesh::SkelBone;
use crate::iostore::object::unversioned::MeshTransform;
use crate::jms::{UeMeshPart, UeStaticPart, UeWorldPart, ue_bind_world};
use crate::math::matrix_math::Matrix4;
use crate::math::{RealPoint3d, RealQuaternion, RealVector3d};

/// Unreal centimetres to JMS units: a JMS unit is 1/100 of a world unit, and a
/// world unit is ten feet (304.8 cm).
pub(crate) const UE_CM_TO_JMS: f32 = 100.0 / 304.8;

/// Unreal centimetres to world units (ten feet, 304.8 cm).
pub(crate) const UE_CM_TO_WORLD: f32 = 1.0 / 304.8;

/// Whether a triangle repeats a corner, so it has no area and draws nothing.
///
/// Unreal index buffers carry occasional collapsed triangles. Every Unreal mesh
/// writer drops them: emitted, a zero-area face sharing vertices with real
/// faces corrupts Blender's custom-normal encoder.
pub(crate) fn is_degenerate_triangle(triangle: &[u32; 3]) -> bool {
    triangle[0] == triangle[1] || triangle[1] == triangle[2] || triangle[0] == triangle[2]
}

/// An Unreal position in classic space at `unit` per centimetre: scaled and
/// mirrored across Y.
#[inline]
pub(crate) fn ue_point_scaled(position: [f32; 3], unit: f32) -> [f32; 3] {
    [position[0] * unit, -position[1] * unit, position[2] * unit]
}

/// An Unreal position in JMS space: scaled by [`UE_CM_TO_JMS`] and mirrored
/// across Y.
pub(crate) fn ue_point_to_jms(position: [f32; 3]) -> RealPoint3d {
    let [x, y, z] = ue_point_scaled(position, UE_CM_TO_JMS);
    RealPoint3d { x, y, z }
}

/// An Unreal normal in classic space: mirrored across Y like the positions.
pub(crate) fn ue_normal_to_jms(normal: [f32; 3]) -> RealVector3d {
    RealVector3d { i: normal[0], j: -normal[1], k: normal[2] }
}

/// [`ue_point_scaled`] as a matrix, so it composes with bone transforms.
fn ue_to_classic(unit: f32) -> Matrix4 {
    Matrix4 {
        m: [
            [unit, 0.0, 0.0, 0.0],
            [0.0, -unit, 0.0, 0.0],
            [0.0, 0.0, unit, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    }
}

/// Apply a component-relative [`MeshTransform`] to a local-space (UE cm)
/// position: `scale`, then `rotate`, then `translate`. Identity → unchanged.
pub(crate) fn apply_rel_transform(t: &MeshTransform, p: [f32; 3]) -> [f32; 3] {
    let scaled = RealVector3d { i: p[0] * t.scale[0], j: p[1] * t.scale[1], k: p[2] * t.scale[2] };
    let q = RealQuaternion { i: t.rotation[0], j: t.rotation[1], k: t.rotation[2], w: t.rotation[3] };
    let r = q.rotate(scaled);
    [r.i + t.translation[0], r.j + t.translation[1], r.k + t.translation[2]]
}

/// The bake transform for a MetaHuman `Face`/hair mesh (component space). The
/// game poses the face onto a skeleton aligned with the body (`BPC_MetaHumanCreator`
/// snap-attaches via sockets; there is **no** hardcoded rotation in its bytecode
/// — verified by disassembly). The equivalent for extraction is to align the
/// MetaHuman rig to the classic skeleton by a shared anatomical landmark: the
/// **shoulder line**. Both rigs stand upright (spine ≈ +Z), so the only real
/// difference is a yaw about the vertical — the MetaHuman rig's shoulders run one
/// way, the Halo skeleton's another. This derives that yaw from the two shoulder
/// lines (no magic angle): after `x` (UE→tag, cm-scale + Y-negate) converts the
/// face rig's `clavicle_l→r` into tag space, rotate about Z to line it up with
/// the classic `Shoulder_L→R`. Falls back to plain `x` if either shoulder pair is
/// unavailable. (For CE humans this derives ~+90°, matching every character.)
pub(crate) fn metahuman_face_transform(
    face_bones: &[SkelBone],
    classic_shoulder_l: Option<[f32; 3]>,
    classic_shoulder_r: Option<[f32; 3]>,
    x: &Matrix4,
) -> Matrix4 {
    let bone = |n: &str| face_bones.iter().position(|b| b.name.eq_ignore_ascii_case(n));
    let (Some(cl), Some(cr), Some(sl), Some(sr)) =
        (bone("clavicle_l"), bone("clavicle_r"), classic_shoulder_l, classic_shoulder_r)
    else {
        return *x;
    };
    let w = ue_bind_world(face_bones);
    let (fl, fr) = (w[cl].translation(), w[cr].translation());
    // Face shoulder line (UE) → tag space via `x`; classic shoulder line is
    // already tag space. Compare only their horizontal (XY) components.
    let rf = x.transform_dir([fr[0] - fl[0], fr[1] - fl[1], fr[2] - fl[2]]);
    let rc = [sr[0] - sl[0], sr[1] - sl[1], sr[2] - sl[2]];
    let n2 = |a: f32, b: f32| {
        let l = (a * a + b * b).sqrt().max(1e-8);
        (a / l, b / l)
    };
    let (fx, fy) = n2(rf[0], rf[1]);
    let (cx, cy) = n2(rc[0], rc[1]);
    // Signed yaw rotating the face line onto the classic line (about +Z).
    let yaw = (fx * cy - fy * cx).atan2(fx * cx + fy * cy);
    let (s, c) = ((yaw * 0.5).sin(), (yaw * 0.5).cos());
    let rz = Matrix4::from_loc_rot_scale(
        RealPoint3d { x: 0.0, y: 0.0, z: 0.0 },
        RealQuaternion { i: 0.0, j: 0.0, k: s, w: c },
        1.0,
    );
    rz * *x
}

/// The classic skeleton a bake places parts on, in the caller's unit.
pub(crate) struct BakeSkeleton {
    /// Each node's lower-cased name to its index (the last node of a name wins).
    node_index: HashMap<String, usize>,
    /// Each node's object-space rest rotation and position.
    world: Vec<(RealQuaternion, RealVector3d)>,
    /// The `shoulder_l` and `shoulder_r` positions the MetaHuman face's yaw
    /// lines up with, as the caller finds them; `None` without them.
    pub shoulders: [Option<[f32; 3]>; 2],
}

impl BakeSkeleton {
    /// A skeleton of nodes named `names` with object-space rest transforms
    /// `world`, one per name, and no shoulders.
    pub(crate) fn new<'n>(names: impl IntoIterator<Item = &'n str>, world: Vec<(RealQuaternion, RealVector3d)>) -> Self {
        let node_index = names.into_iter().enumerate().map(|(i, name)| (name.to_ascii_lowercase(), i)).collect();
        Self { node_index, world, shoulders: [None; 2] }
    }

    /// The node named `name` (case-insensitive).
    pub(crate) fn find(&self, name: &str) -> Option<usize> {
        self.node_index.get(&name.to_ascii_lowercase()).copied()
    }

    /// The node named `name` (case-insensitive), or node 0 when there is none.
    pub(crate) fn node(&self, name: &str) -> usize {
        self.find(name).unwrap_or(0)
    }

    /// Node `index`'s object-space rest rotation and position.
    pub(crate) fn world(&self, index: usize) -> Option<(RealQuaternion, RealVector3d)> {
        self.world.get(index).copied()
    }
}

/// What a baked part is bound to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BakedBinding {
    /// Skinned: each vertex carries its own influences.
    Skinned,
    /// A rigid static piece riding one node.
    Static(usize),
    /// A MetaHuman world-space piece bound rigidly to one node.
    World(usize),
}

/// One placed vertex, in the bake's unit and classic space. The UV is
/// Unreal's, not flipped.
pub(crate) struct BakedVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    /// `(node, weight)` in the source's order: every influence of a skinned
    /// vertex, mapped to the classic node of its bone; the one node of a
    /// rigid one, at weight 1.
    pub influences: Vec<(usize, f32)>,
}

/// Which of a part's indices a section draws.
#[derive(Debug, Clone, Copy)]
pub(crate) enum BakedRange {
    /// A skeletal mesh section's run, as the package gives it (unchecked).
    Section { base_index: u32, num_triangles: u32 },
    /// The whole index buffer (a static piece).
    Whole,
}

/// One section of a baked part: the material it draws with and its indices.
pub(crate) struct BakedSection {
    pub material: String,
    pub range: BakedRange,
}

/// One Unreal mesh, placed on the classic skeleton.
pub(crate) struct BakedPart<'a> {
    pub binding: BakedBinding,
    /// The source part's asset name, region and permutation.
    pub name: &'a str,
    pub region: &'a str,
    pub permutation: &'a str,
    pub vertices: Vec<BakedVertex>,
    /// The source mesh's index buffer, into [`Self::vertices`].
    pub indices: &'a [u32],
    pub sections: Vec<BakedSection>,
}

/// A static piece names a bone of a skeleton with no nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct NoNodes;

/// The name of section material `index`, or `material_<index>`.
fn section_material(material_names: &[String], index: u16) -> String {
    material_names.get(index as usize).cloned().unwrap_or_else(|| format!("material_{index}"))
}

fn length(v: [f32; 3]) -> f32 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-8)
}

/// Place every part on `skeleton` at `unit` per Unreal centimetre, in the
/// order given: the skinned `parts`, then `static_parts`, then `world_parts`.
///
/// - A skinned vertex is linear-blend skinned by per-bone matrices
///   `skeletonWorld[node] · X · inverse(ueBindWorld[bone])`, which re-target
///   the mesh's own bind pose onto the tag skeleton (`X` is the space
///   conversion). When a mesh's bind matches the tag skeleton the two cancel
///   and this is `X`; when it does not (a `*ShieldMesh` whose root is turned
///   180°) it places the vertices where the game draws them instead of at the
///   raw bind-pose positions. An unweighted vertex gets plain `X`.
/// - A static piece is converted to classic space (after its component
///   transform) and baked at its bone's rest transform: the Unreal skeleton
///   is the tag skeleton mirrored, so no Unreal bind pose is needed. A
///   world-anchored one (a MetaHuman hat) is placed at the node's position by
///   the face transform instead, so its brim lines up with the face.
/// - A world part (a MetaHuman face) is placed as
///   `nodePosition + face · (v − headAnchor)`: the face transform (see
///   [`metahuman_face_transform`]) fixes the orientation, and anchoring the
///   rig's own `head` bone on the node's position fixes the height. Only the
///   node's position is used; its Halo-style orientation would tip the face.
///
/// Skinned and world normals come out normalized; static ones as rotated.
pub(crate) fn bake_ue_parts<'a>(
    parts: &'a [UeMeshPart<'a>],
    static_parts: &'a [UeStaticPart<'a>],
    world_parts: &'a [UeWorldPart<'a>],
    skeleton: &BakeSkeleton,
    unit: f32,
) -> Result<Vec<BakedPart<'a>>, NoNodes> {
    let x = ue_to_classic(unit);
    let skeleton_world: Vec<Matrix4> = skeleton
        .world
        .iter()
        .map(|(q, t)| Matrix4::from_loc_rot_scale(RealPoint3d { x: t.i, y: t.j, z: t.k }, *q, 1.0))
        .collect();
    // The MetaHuman head pieces (world parts and world-anchored statics)
    // share one landmark-derived retarget, from the first world part's rig
    // (every head piece shares the character's rig); plain `x` without one.
    let [shoulder_l, shoulder_r] = skeleton.shoulders;
    let face = world_parts
        .first()
        .map(|p| metahuman_face_transform(&p.mesh.bones, shoulder_l, shoulder_r, &x))
        .unwrap_or(x);

    let mut out = Vec::with_capacity(parts.len() + static_parts.len() + world_parts.len());

    for part in parts {
        let bone_node: Vec<usize> = part.mesh.bones.iter().map(|b| skeleton.node(&b.name)).collect();
        let ue_bind = ue_bind_world(&part.mesh.bones);
        let skin: Vec<Matrix4> = (0..part.mesh.bones.len())
            .map(|b| {
                let node = bone_node.get(b).copied().unwrap_or(0);
                let tw = skeleton_world.get(node).copied().unwrap_or(Matrix4::IDENTITY);
                tw * x * ue_bind[b].inverse()
            })
            .collect();
        let vertices = part
            .mesh
            .vertices
            .iter()
            .map(|v| {
                let influences =
                    v.influences.iter().map(|i| (bone_node.get(i.bone as usize).copied().unwrap_or(0), i.weight)).collect();
                let (mut p, mut n, mut wsum) = ([0.0f32; 3], [0.0f32; 3], 0.0f32);
                for inf in &v.influences {
                    let m = skin.get(inf.bone as usize).copied().unwrap_or(x);
                    let w = inf.weight;
                    wsum += w;
                    let pp = m.transform_point(v.position);
                    let nn = m.transform_dir(v.normal);
                    for k in 0..3 {
                        p[k] += w * pp[k];
                        n[k] += w * nn[k];
                    }
                }
                if wsum < 1e-6 {
                    p = x.transform_point(v.position);
                    n = x.transform_dir(v.normal);
                }
                let nl = length(n);
                BakedVertex { position: p, normal: [n[0] / nl, n[1] / nl, n[2] / nl], uv: v.uv, influences }
            })
            .collect();
        let sections = part
            .mesh
            .sections
            .iter()
            .map(|sec| BakedSection {
                material: section_material(&part.material_names, sec.material_index),
                range: BakedRange::Section { base_index: sec.base_index, num_triangles: sec.num_triangles },
            })
            .collect();
        out.push(BakedPart {
            binding: BakedBinding::Skinned,
            name: &part.name,
            region: &part.region,
            permutation: &part.permutation,
            vertices,
            indices: &part.mesh.indices,
            sections,
        });
    }

    for part in static_parts {
        let bone = skeleton.node(&part.bone_name);
        let (brot, bpos) = skeleton.world(bone).ok_or(NoNodes)?;
        let rt = &part.rel_transform;
        let rq = RealQuaternion { i: rt.rotation[0], j: rt.rotation[1], k: rt.rotation[2], w: rt.rotation[3] };
        let vertices = part
            .mesh
            .vertices
            .iter()
            .map(|v| {
                let (obj, n) = if part.world_anchor.is_some() {
                    let fv = face.transform_point(v.position);
                    let n = face.transform_dir(v.normal);
                    (RealVector3d { i: bpos.i + fv[0], j: bpos.j + fv[1], k: bpos.k + fv[2] }, n)
                } else {
                    // The component transform in Unreal space, then classic
                    // space, then the bone; the normal in the same order.
                    let [i, j, k] = ue_point_scaled(apply_rel_transform(rt, v.position), unit);
                    let obj = bpos + brot.rotate(RealVector3d { i, j, k });
                    let ln = rq.rotate(RealVector3d { i: v.normal[0], j: v.normal[1], k: v.normal[2] });
                    let n = brot.rotate(ue_normal_to_jms([ln.i, ln.j, ln.k]));
                    (obj, [n.i, n.j, n.k])
                };
                BakedVertex { position: [obj.i, obj.j, obj.k], normal: n, uv: v.uv, influences: vec![(bone, 1.0)] }
            })
            .collect();
        let material = part.material_names.first().cloned().unwrap_or_else(|| format!("static_{}", part.name));
        out.push(BakedPart {
            binding: BakedBinding::Static(bone),
            name: &part.name,
            region: &part.region,
            permutation: &part.permutation,
            vertices,
            indices: &part.mesh.indices,
            sections: vec![BakedSection { material, range: BakedRange::Whole }],
        });
    }

    for part in world_parts {
        let node = skeleton.node(&part.node_name);
        let node_pos = skeleton_world.get(node).map(Matrix4::translation).unwrap_or([0.0; 3]);
        let anchor = face.transform_point(part.head_anchor);
        let vertices = part
            .mesh
            .vertices
            .iter()
            .map(|v| {
                let fv = face.transform_point(v.position);
                let p = [node_pos[0] + fv[0] - anchor[0], node_pos[1] + fv[1] - anchor[1], node_pos[2] + fv[2] - anchor[2]];
                let n = face.transform_dir(v.normal);
                let nl = length(n);
                BakedVertex { position: p, normal: [n[0] / nl, n[1] / nl, n[2] / nl], uv: v.uv, influences: vec![(node, 1.0)] }
            })
            .collect();
        let sections = part
            .mesh
            .sections
            .iter()
            .map(|sec| BakedSection {
                material: section_material(&part.material_names, sec.material_index),
                range: BakedRange::Section { base_index: sec.base_index, num_triangles: sec.num_triangles },
            })
            .collect();
        out.push(BakedPart {
            binding: BakedBinding::World(node),
            name: &part.name,
            region: &part.region,
            permutation: &part.permutation,
            vertices,
            indices: &part.mesh.indices,
            sections,
        });
    }

    Ok(out)
}
