//! Node lists: reading them from tags, chaining local to world, overlaying a skeleton, and the Campaign Evolved reorientation.

use crate::api::TagStruct;
use crate::file::TagFile;
use crate::geometry::SCALE;
use crate::math::{RealPoint3d, RealQuaternion};
#[cfg(feature = "iostore")]
use crate::math::Matrix4;

use super::{read_point_or_vec, JmsError, JmsFile, JmsNode};

/// Derive the (first-child, next-sibling) index pair for each node from
/// the flat parent links — the form the old 8197 JMS node section uses.
/// `-1` where there is no child / sibling.
pub(super) fn derive_child_sibling(nodes: &[JmsNode]) -> (Vec<i32>, Vec<i32>) {
    let n = nodes.len();
    let mut child = vec![-1i32; n];
    let mut sibling = vec![-1i32; n];
    for i in 0..n {
        // First child: the first node whose parent is `i`.
        // `j` is the child recorded, not just an element.
        #[allow(clippy::needless_range_loop)]
        for j in 0..n {
            if nodes[j].parent as i32 == i as i32 {
                child[i] = j as i32;
                break;
            }
        }
        // Next sibling: the next node after `i` sharing its parent.
        let p = nodes[i].parent;
        // `j` is the sibling recorded, not just an element.
        #[allow(clippy::needless_range_loop)]
        for j in (i + 1)..n {
            if nodes[j].parent == p {
                sibling[i] = j as i32;
                break;
            }
        }
    }
    (child, sibling)
}

pub(super) fn read_nodes(root: &TagStruct<'_>) -> Result<Vec<JmsNode>, JmsError> {
    let block = root.field_path("nodes").and_then(|f| f.as_block())
        .ok_or(JmsError::MissingField("nodes"))?;
    let mut out = Vec::with_capacity(block.len());
    for i in 0..block.len() {
        let n = block.element(i).unwrap();
        out.push(JmsNode {
            // H2/H3 store the node name as a string_id; Halo CE uses a
            // 32-byte inline `string` — accept either.
            name: n.read_string_id("name").or_else(|| n.read_string("name")).unwrap_or_default(),
            // Halo CE's gbxmodel names it `parent node index`.
            parent: n.field("parent node").or_else(|| n.field("parent node index"))
                .and_then(|f| f.value()).and_then(|v| v.int_any()).map_or(-1, |v| v as i16),
            rotation: n.read_quat("default rotation"),
            // H2/H3 declare `default translation` as real_point_3d; Halo CE
            // as real_vector_3d — accept either.
            translation: read_point_or_vec(&n, "default translation") * SCALE,
        });
    }
    Ok(out)
}

/// Rebuild the world-space rest skeleton for JMS emission into a clean Halo-style
/// armature — every bone pointing down local +X at its child — from Campaign
/// Evolved's UE-derived rig, matching the JMA. The per-bone correction comes from
/// [`crate::extract::animation::halo_bone_reorientation`] (computed on the same
/// skeleton the JMA uses, so the two share it) and is applied as
/// `world'ᵢ = worldᵢ · Cᵢ` — world-preserving (positions unchanged), so geometry
/// baked against the ORIGINAL world nodes still skins correctly.
pub(super) fn ce_reorient_rest(
    local_nodes: &[JmsNode],
    world_nodes: &[JmsNode],
    skeleton_model: &TagFile,
) -> Vec<JmsNode> {
    use crate::animation::pose::{NodeTransform, Skeleton};
    let skeleton = Skeleton::from_tag(skeleton_model);
    let rest: Vec<NodeTransform> = local_nodes
        .iter()
        .map(|n| NodeTransform { rotation: n.rotation, translation: n.translation, scale: 1.0 })
        .collect();
    match crate::extract::animation::halo_bone_reorientation(&skeleton, &rest) {
        Some(corr) if corr.len() == world_nodes.len() => world_nodes
            .iter()
            .enumerate()
            .map(|(i, n)| JmsNode {
                name: n.name.clone(),
                parent: n.parent,
                rotation: (n.rotation * corr[i]).normalized(),
                translation: n.translation,
            })
            .collect(),
        _ => world_nodes.to_vec(),
    }
}

/// Transform a point by a 4×4 affine matrix (`m · [p, 1]`).
#[cfg(feature = "iostore")]
pub(crate) fn xform_point(m: &Matrix4, p: [f32; 3]) -> [f32; 3] {
    [
        m.m[0][0] * p[0] + m.m[0][1] * p[1] + m.m[0][2] * p[2] + m.m[0][3],
        m.m[1][0] * p[0] + m.m[1][1] * p[1] + m.m[1][2] * p[2] + m.m[1][3],
        m.m[2][0] * p[0] + m.m[2][1] * p[1] + m.m[2][2] * p[2] + m.m[2][3],
    ]
}

/// Transform a direction by a 4×4 matrix's upper-left 3×3 (`m · [d, 0]`); the
/// caller renormalizes, so the uniform scale in `X` washes out.
#[cfg(feature = "iostore")]
pub(crate) fn xform_dir(m: &Matrix4, d: [f32; 3]) -> [f32; 3] {
    [
        m.m[0][0] * d[0] + m.m[0][1] * d[1] + m.m[0][2] * d[2],
        m.m[1][0] * d[0] + m.m[1][1] * d[1] + m.m[1][2] * d[2],
        m.m[2][0] * d[0] + m.m[2][1] * d[1] + m.m[2][2] * d[2],
    ]
}

/// Node `index` of a world-space node list, in its parent's space:
/// `inverse(parent) * node`. A root (or a parent that is not earlier in the
/// list, which [`chain_local_to_world`] also treats as world) is unchanged.
pub(super) fn parent_relative_node(nodes: &[JmsNode], index: usize) -> (RealQuaternion, RealPoint3d) {
    let node = &nodes[index];
    if node.parent < 0 || node.parent as usize >= index {
        return (node.rotation, node.translation);
    }
    let parent = &nodes[node.parent as usize];
    let inverse = parent.rotation.conjugate();
    let offset = inverse.rotate(node.translation - parent.translation);
    (inverse * node.rotation, RealPoint3d { x: offset.i, y: offset.j, z: offset.k })
}

/// Convert per-node local transforms (parent-relative, as the tag
/// stores them) to world transforms (root-relative, as JMS expects).
/// Forward-iteration works because the tag stores nodes
/// parent-before-child. Mirrors Foundry's
/// `RenderArmature.{create_bone, parent_bone}` matrix chain in
/// `connected_geometry.py:621-645`, just expressed with quaternions
/// directly instead of via 4×4 matrices: same composition rule
/// `world = parent_world * local`.
pub(super) fn chain_local_to_world(local: &[JmsNode]) -> Vec<JmsNode> {
    let mut out: Vec<JmsNode> = Vec::with_capacity(local.len());
    for (i, n) in local.iter().enumerate() {
        let world = if n.parent < 0 || (n.parent as usize) >= i {
            // Root or forward reference (shouldn't happen in
            // well-formed tags) — treat as already-world.
            n.clone()
        } else {
            let parent = &out[n.parent as usize];
            JmsNode {
                name: n.name.clone(),
                parent: n.parent,
                rotation: parent.rotation * n.rotation,
                translation: parent.translation + parent.rotation * n.translation.as_vector(),
            }
        };
        out.push(world);
    }
    out
}

/// Give a phmo/coll node list the rest-pose transforms it does not store,
/// matched by bone name. Bones absent from the skeleton keep identity, so a
/// collision tag shared with a differently-rigged model degrades to unposed
/// rather than to wrong.
pub(super) fn overlay_skeleton(nodes: &mut [JmsNode], skeleton: &[JmsNode]) {
    let by_name: std::collections::HashMap<&str, &JmsNode> =
        skeleton.iter().map(|n| (n.name.as_str(), n)).collect();
    for node in nodes.iter_mut() {
        if let Some(src) = by_name.get(node.name.as_str()) {
            node.rotation = src.rotation;
            node.translation = src.translation;
        }
    }
}

/// Read the node list a `physics_model` or `collision_model` carries.
///
/// The two groups spell the parent link differently — a physics node calls it
/// `parent`, a collision node `parent node` — in every game from Halo 2 to
/// Campaign Evolved. Reading only `parent` gave every collision node the
/// missing-field default of -1, so the emitted armature was a flat pile of
/// root bones with no hierarchy at all. Neither group stores transforms; a
/// caller with a skeleton overlays them by name.
pub(super) fn read_phmo_nodes(root: &TagStruct<'_>) -> Result<Vec<JmsNode>, JmsError> {
    let block = root.field_path("nodes").and_then(|f| f.as_block())
        .ok_or(JmsError::MissingField("nodes"))?;
    let mut out = Vec::with_capacity(block.len());
    for i in 0..block.len() {
        let n = block.element(i).unwrap();
        let parent = if n.field("parent").is_some() {
            n.read_block_index("parent")
        } else {
            n.read_block_index("parent node")
        };
        out.push(JmsNode {
            name: n.read_string_id("name").unwrap_or_default(),
            parent,
            rotation: RealQuaternion::IDENTITY,
            translation: RealPoint3d::ZERO,
        });
    }
    Ok(out)
}

impl JmsFile {
    /// The world-space rest pose held in a model's `nodes` block —
    /// `render_model`, or Campaign Evolved's `skeleton_model`, which stores
    /// the same node layout without the geometry.
    ///
    /// This is the skeleton `from_collision_model_with_skeleton` and
    /// `from_physics_model_with_skeleton` expect: the transforms collision
    /// vertices and physics shapes are stored relative to. It is deliberately
    /// **not** the armature the Campaign Evolved render JMS emits — that one is
    /// reoriented so each bone points down local +X, which preserves bone
    /// positions but changes 123 of 131 rotations on a character. Composing
    /// geometry against those rotations would twist every hull off its limb.
    /// Apply the reorientation afterwards with
    /// [`Self::reorient_for_campaign_evolved`] instead.
    pub fn skeleton_rest_pose(model: &TagFile) -> Result<Vec<JmsNode>, JmsError> {
        let root = model.root();
        Ok(chain_local_to_world(&read_nodes(&root)?))
    }

    /// Swap the emitted armature for the Halo-style one the Campaign Evolved
    /// render JMS and JMA use (every bone down local +X), preserving where
    /// everything sits.
    ///
    /// Collision vertices are absolute, so they need no adjustment. Physics
    /// shapes are node-local, so each is counter-rotated by the same per-bone
    /// correction: with `node' = node · C`, a shape holds still at
    /// `shape' = C⁻¹ · shape`. Call this after building from a CE tag with
    /// [`Self::skeleton_rest_pose`]; on a model whose skeleton does not match,
    /// it leaves the file alone.
    pub fn reorient_for_campaign_evolved(&mut self, skeleton_model: &TagFile) {
        let root = skeleton_model.root();
        let Ok(local) = read_nodes(&root) else { return };
        // The file's skeleton has to be this one, node for node: matching
        // only by name would move the bones the two happen to share and
        // leave the rest, which is not leaving the file alone.
        let same_skeleton = self.nodes.len() == local.len()
            && self.nodes.iter().zip(&local).all(|(a, b)| a.name.eq_ignore_ascii_case(&b.name));
        if !same_skeleton {
            return;
        }
        let world = chain_local_to_world(&local);
        let reoriented = ce_reorient_rest(&local, &world, skeleton_model);
        if reoriented.len() != world.len() {
            return;
        }
        // Per bone name: its reoriented world transform, and the correction
        // that gets there from the rest pose.
        let mut by_name: std::collections::HashMap<&str, (&JmsNode, RealQuaternion)> =
            std::collections::HashMap::new();
        for (rest, new) in world.iter().zip(reoriented.iter()) {
            let correction = (rest.rotation.conjugate() * new.rotation).normalized();
            by_name.insert(rest.name.as_str(), (new, correction));
        }

        // Each emitted node's correction, by its own index, so shapes can look
        // theirs up by parent.
        let corrections: Vec<Option<RealQuaternion>> = self
            .nodes
            .iter()
            .map(|n| by_name.get(n.name.as_str()).map(|(_, c)| *c))
            .collect();
        for node in self.nodes.iter_mut() {
            if let Some((new, _)) = by_name.get(node.name.as_str()) {
                node.rotation = new.rotation;
                node.translation = new.translation;
            }
        }

        let undo = |parent: i32| -> Option<RealQuaternion> {
            corrections
                .get(usize::try_from(parent).ok()?)
                .copied()
                .flatten()
                .map(|c| c.conjugate())
        };
        for s in self.spheres.iter_mut() {
            if let Some(c) = undo(s.parent) {
                s.rotation = (c * s.rotation).normalized();
                s.translation = RealPoint3d::ZERO + c * s.translation.as_vector();
            }
        }
        for b in self.boxes.iter_mut() {
            if let Some(c) = undo(b.parent) {
                b.rotation = (c * b.rotation).normalized();
                b.translation = RealPoint3d::ZERO + c * b.translation.as_vector();
            }
        }
        for cap in self.capsules.iter_mut() {
            if let Some(c) = undo(cap.parent) {
                cap.rotation = (c * cap.rotation).normalized();
                cap.translation = RealPoint3d::ZERO + c * cap.translation.as_vector();
            }
        }
        // A hull's rotation and translation are applied to its vertices
        // (`R·v + t`, as the physics importer places them), so correcting
        // the transform is enough. Rotating the vertices as well counter-
        // rotated every hull twice about its bone.
        for hull in self.convex_shapes.iter_mut() {
            if let Some(c) = undo(hull.parent) {
                hull.rotation = (c * hull.rotation).normalized();
                hull.translation = RealPoint3d::ZERO + c * hull.translation.as_vector();
            }
        }
    }
}
