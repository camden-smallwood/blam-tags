//! Building a JMS from Campaign Evolved Unreal meshes fused with a classic `skeleton_model`.

#[cfg(feature = "iostore")]
use crate::file::TagFile;
#[cfg(feature = "iostore")]
use crate::math::{Matrix4, RealPoint3d, RealQuaternion, RealVector3d};

use super::JmsFile;
#[cfg(feature = "iostore")]
use super::{
    ce_reorient_rest, chain_local_to_world, read_markers, read_nodes, JmsError, JmsMaterial,
    JmsNode, JmsTriangle, JmsVertex, UeMeshPart, UeStaticPart, UeWorldPart,
};

/// The tag-space position of a classic skeleton node by name (case-insensitive),
/// for landmark alignment.
#[cfg(feature = "iostore")]
fn classic_node_pos(world_nodes: &[JmsNode], name: &str) -> Option<[f32; 3]> {
    world_nodes
        .iter()
        .find(|n| n.name.eq_ignore_ascii_case(name))
        .map(|n| [n.translation.x, n.translation.y, n.translation.z])
}

/// Chain a UE skeletal mesh's reference-skeleton bind pose (parent-local `rest`
/// transforms) to world, in UE space (cm, left-handed). Used to re-target a
/// mesh's skinned vertices from its own bind pose onto the tag skeleton.
#[cfg(feature = "iostore")]
pub fn ue_bind_world(bones: &[crate::iostore::skeletal_mesh::SkelBone]) -> Vec<Matrix4> {
    let mut out: Vec<Matrix4> = Vec::with_capacity(bones.len());
    for b in bones {
        let local = Matrix4::from_loc_rot_scale(
            RealPoint3d { x: b.rest_translation[0], y: b.rest_translation[1], z: b.rest_translation[2] },
            RealQuaternion {
                i: b.rest_rotation[0],
                j: b.rest_rotation[1],
                k: b.rest_rotation[2],
                w: b.rest_rotation[3],
            },
            1.0,
        );
        let world = if b.parent >= 0 && (b.parent as usize) < out.len() {
            out[b.parent as usize] * local
        } else {
            local
        };
        out.push(world);
    }
    out
}

/// The index-buffer run a UE mesh section draws. `base_index` and the
/// triangle count come from the package unchecked, so a section that
/// starts past the buffer draws nothing (slicing it would panic) and one
/// that runs past the end stops there.
#[cfg_attr(not(feature = "iostore"), allow(dead_code))]
pub(super) fn section_indices(indices: &[u32], base_index: u32, num_triangles: u32) -> &[u32] {
    let start = base_index as usize;
    let end = start.saturating_add((num_triangles as usize).saturating_mul(3)).min(indices.len());
    indices.get(start..end).unwrap_or(&[])
}

impl JmsFile {
    /// Combine several UE5 `USkeletalMesh`es — a character's body/head/armor
    /// pieces for one variant — into a single multi-region JMS sharing the
    /// `skeleton_model` skeleton. Region/permutation is encoded in each
    /// material slot name as `(<permutation> <region>)<material>`, the modern
    /// JMS convention that tool.exe / the H3 exporter use.
    #[cfg(feature = "iostore")]
    pub fn from_ue_skeletal_meshes(
        parts: &[UeMeshPart<'_>],
        skeleton_model: &TagFile,
    ) -> Result<Self, JmsError> {
        Self::from_ue_meshes(parts, &[], &[], skeleton_model)
    }

    /// As [`Self::from_ue_skeletal_meshes`], but also fuses rigid `UStaticMesh`
    /// pieces (`static_parts`) — CE vehicle/weapon parts attached to a bone.
    /// Each piece is baked to object space at its bone's world rest transform
    /// (in world units, exactly like
    /// [`crate::render_model::RenderModel::from_ue_meshes`]) and bound rigidly
    /// to that bone (weight 1). The static geometry is the full-resolution
    /// Nanite mesh when the caller loads it via
    /// [`crate::iostore::static_mesh::StaticMesh::from_package_preferring_nanite`].
    #[cfg(feature = "iostore")]
    pub fn from_ue_meshes(
        parts: &[UeMeshPart<'_>],
        static_parts: &[UeStaticPart<'_>],
        world_parts: &[UeWorldPart<'_>],
        skeleton_model: &TagFile,
    ) -> Result<Self, JmsError> {
        use crate::iostore::bake::{BakeSkeleton, BakedRange, UE_CM_TO_JMS, bake_ue_parts};
        use std::collections::HashMap;
        let root = skeleton_model.root();
        let local_nodes = read_nodes(&root)?;
        let world_nodes = chain_local_to_world(&local_nodes);
        let markers = read_markers(&root)?;

        // The bake runs in JMS units on the tag skeleton's world rest pose;
        // the face's shoulder landmarks are the first nodes of those names.
        let mut skeleton = BakeSkeleton::new(
            local_nodes.iter().map(|n| n.name.as_str()),
            world_nodes.iter().map(|n| (n.rotation, n.translation.as_vector())).collect(),
        );
        skeleton.shoulders = ["shoulder_l", "shoulder_r"].map(|name| classic_node_pos(&world_nodes, name));
        let baked = bake_ue_parts(parts, static_parts, world_parts, &skeleton, UE_CM_TO_JMS)
            .map_err(|_| JmsError::MissingField("nodes"))?;

        let mut materials: Vec<JmsMaterial> = Vec::new();
        let mut material_slot: HashMap<String, i32> = HashMap::new();
        let mut vertices: Vec<JmsVertex> = Vec::new();
        let mut triangles: Vec<JmsTriangle> = Vec::new();
        for part in &baked {
            let vbase = vertices.len() as u32;
            vertices.extend(part.vertices.iter().map(|v| JmsVertex {
                position: RealPoint3d { x: v.position[0], y: v.position[1], z: v.position[2] },
                normal: RealVector3d { i: v.normal[0], j: v.normal[1], k: v.normal[2] },
                tangent: None,
                binormal: None,
                node_sets: v.influences.iter().map(|&(node, weight)| (node as i16, weight)).collect(),
                uvs: smallvec::smallvec![crate::math::RealPoint2d { x: v.uv[0], y: 1.0 - v.uv[1] }],
                color: None,
            }));
            // Modern JMS convention (matches `from_h2_render_model`): line 1
            // is the shader/material basename, line 2 is `(<1-based slot>)
            // <permutation> <region>` — which is how tool.exe assigns
            // region/permutation. Line 2 must be non-empty or the importer
            // (which skips blank lines) desyncs.
            let cell_label = format!("{} {}", part.permutation, part.region);
            for section in &part.sections {
                let slot = *material_slot
                    .entry(format!("{}\u{1}{cell_label}", section.material))
                    .or_insert_with(|| {
                        let slot_num = materials.len() + 1;
                        materials.push(JmsMaterial {
                            name: section.material.clone(),
                            material_name: format!("({slot_num}) {cell_label}"),
                        });
                        (materials.len() - 1) as i32
                    });
                let indices = match section.range {
                    BakedRange::Section { base_index, num_triangles } => {
                        section_indices(part.indices, base_index, num_triangles)
                    }
                    BakedRange::Whole => part.indices,
                };
                for t in indices.as_chunks::<3>().0 {
                    // UE index buffers carry occasional degenerate (collapsed)
                    // triangles; emitting them corrupts Blender's custom-normal
                    // encoder (a zero-area face sharing verts with real faces →
                    // out-of-bounds write → crash). Drop them — they contribute
                    // no surface anyway.
                    if t[0] == t[1] || t[1] == t[2] || t[0] == t[2] {
                        continue;
                    }
                    triangles.push(JmsTriangle {
                        material: slot,
                        v: [t[0] + vbase, t[1] + vbase, t[2] + vbase],
                        region: 0,
                    });
                }
            }
        }

        // Rebuild the EMITTED rest skeleton so each bone points down local +X at
        // its child (see `ce_reorient_rest` / `halo_bone_reorientation`), giving a
        // clean Halo-style armature from CE's UE-derived rig, and matching the JMA
        // (`jmad` extraction applies the identical per-bone correction). The
        // geometry above is baked with the ORIGINAL `world_nodes`, so it still
        // skins to the correct place at rest and animates correctly under the
        // identically-reoriented JMA — only how the bones DRAW changes.
        // `from_ue_meshes` is CE-only, so this is inherently gated to CE content.
        let nodes = ce_reorient_rest(&local_nodes, &world_nodes, skeleton_model);

        Ok(Self { nodes, materials, markers, vertices, triangles, ..Default::default() })
    }
}
